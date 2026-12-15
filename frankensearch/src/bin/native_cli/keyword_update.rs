//! Build a successor of a receipt-selected keyword index from its authenticated
//! documents. The predecessor stays readable throughout the update.

use std::borrow::Cow;

use super::{Edits, remove_omitted_source, update_checkpoint, validate_final_source};
use crate::{
    ArtifactGenerationIdentityV1, Cx, IndexableDocument, Path, Result, Selection, bad, lexical,
    new_generation,
};

pub(super) async fn apply(
    cx: &Cx,
    previous: &Selection,
    directory: &Path,
    mut edits: Edits,
    replace_source: bool,
) -> Result<(usize, Selection)> {
    let documents = lexical::verified_documents(cx, previous).await?;
    if replace_source {
        remove_omitted_source(cx, &documents, &mut edits)?;
    }
    validate_final_source(cx, &documents, &edits)?;
    let sequence = previous
        .generation
        .sequence
        .checked_add(1)
        .ok_or_else(|| bad("generation sequence exhausted"))?;
    let generation = new_generation(sequence)?;
    let edited_ids = edits.len();
    let selection = build_successor(
        cx,
        directory,
        generation,
        documents.into_iter().map(Cow::Owned),
        edits,
    )
    .await?;
    Ok((edited_ids, selection))
}

pub(crate) async fn build_successor<'a>(
    cx: &Cx,
    directory: &Path,
    generation: ArtifactGenerationIdentityV1,
    previous: impl Iterator<Item = Cow<'a, IndexableDocument>>,
    edits: Edits,
) -> Result<Selection> {
    // One-shot updates transfer their source bodies. Warm updates copy only
    // unchanged rows so the live predecessor remains intact on every failure.
    let mut documents = Vec::new();
    for document in previous {
        update_checkpoint(cx)?;
        if !edits.contains_key(&document.id) {
            documents.push(document.into_owned());
        }
    }
    documents.extend(edits.into_values().flatten());
    update_checkpoint(cx)?;
    lexical::build(cx, directory, generation, documents).await
}

#[cfg(all(test, any(target_os = "linux", target_os = "macos")))]
mod tests {
    use std::fs;

    use asupersync::test_utils::run_test_with_cx;

    use super::super::execute_with_loader;
    use super::*;
    use crate::{IndexableDocument, Options, save_selection};

    async fn predecessor(cx: &Cx, root: &Path) -> Selection {
        let mut untouched = IndexableDocument::new("untouched", "original café");
        untouched.title = Some("Original title".to_owned());
        untouched
            .metadata
            .insert("language".to_owned(), "fr".to_owned());
        let selection = lexical::build(
            cx,
            &root.join("original"),
            new_generation(5).unwrap(),
            vec![
                untouched,
                IndexableDocument::new("changed", "old term"),
                IndexableDocument::new("deleted", "gone"),
            ],
        )
        .await
        .unwrap();
        save_selection(&selection, &root.join("original.json")).unwrap();
        selection
    }

    fn options(root: &Path, name: &str, controls: &[&str]) -> Options {
        let mut args = vec![
            "update".to_owned(),
            "--receipt".to_owned(),
            root.join("original.json").display().to_string(),
            "--index-dir".to_owned(),
            root.join(name).display().to_string(),
            "--new-receipt".to_owned(),
            root.join(format!("{name}.json")).display().to_string(),
            "--input".to_owned(),
            root.join(format!("{name}.jsonl")).display().to_string(),
        ];
        args.extend(controls.iter().map(|flag| (*flag).to_owned()));
        Options::parse(args).unwrap().unwrap()
    }

    async fn update(cx: &Cx, options: &Options) -> Result<serde_json::Value> {
        let mut output = Vec::new();
        execute_with_loader(cx, options, &mut output, |_, _| {
            panic!("a keyword predecessor must never load a model")
        })
        .await?;
        Ok(serde_json::from_slice(&output)?)
    }

    async fn keyword_hits(cx: &Cx, receipt: &Path, query: &str) -> Vec<String> {
        let options = Options::parse([
            "search".to_owned(),
            "--lexical-only".to_owned(),
            "--receipt".to_owned(),
            receipt.display().to_string(),
            "--query".to_owned(),
            query.to_owned(),
        ])
        .unwrap()
        .unwrap();
        let mut output = Vec::new();
        lexical::execute(cx, &options, &mut output).await.unwrap();
        let page: serde_json::Value = serde_json::from_slice(&output).unwrap();
        page["results"]
            .as_array()
            .unwrap()
            .iter()
            .map(|hit| hit["doc_id"].as_str().unwrap().to_owned())
            .collect()
    }

    #[test]
    fn keyword_mutations_preserve_source_fields_and_the_selected_predecessor() {
        run_test_with_cx(|cx| async move {
            let dir = tempfile::tempdir().unwrap();
            let root = dir.path();
            let old = predecessor(&cx, root).await;
            let original_receipt = root.join("original.json");
            let receipt_bytes = fs::read(&original_receipt).unwrap();
            let original = lexical::verified_documents(&cx, &old).await.unwrap();
            fs::write(root.join("mutated.jsonl"), concat!(
                "{\"op\":\"upsert\",\"id\":\"changed\",\"content\":\"superseded\"}\n",
                "{\"op\":\"upsert\",\"id\":\"changed\",\"content\":\"new term\",\"title\":\"Updated\",\"metadata\":{\"version\":\"two\"}}\n",
                "{\"op\":\"delete\",\"id\":\"deleted\"}\n",
                "{\"op\":\"upsert\",\"id\":\"added\",\"content\":\"brand new\"}\n",
                "{\"op\":\"delete\",\"id\":\"already-absent\"}\n",
            )).unwrap();
            let event = update(&cx, &options(root, "mutated", &["--lexical-only"]))
                .await
                .unwrap();
            assert_eq!(event["event"], "updated");
            assert_eq!(event["edited_ids"], 4);
            let successor_path = root.join("mutated.json");
            let successor = Selection::read(&successor_path).unwrap();
            assert_eq!(successor.schema, crate::KEYWORD_SELECTION_SCHEMA);
            assert_eq!(successor.generation.sequence, old.generation.sequence + 1);
            assert_eq!(successor.documents, 3);
            assert!(successor.fast_producer.is_empty());
            assert!(successor.quality_producer.is_none());
            assert_eq!(keyword_hits(&cx, &successor_path, "brand").await, ["added"]);
            assert!(keyword_hits(&cx, &successor_path, "gone").await.is_empty());
            assert_eq!(
                keyword_hits(&cx, &original_receipt, "gone").await,
                ["deleted"]
            );
            let rows = lexical::verified_documents(&cx, &successor).await.unwrap();
            assert_eq!(
                rows.iter().map(|row| row.id.as_str()).collect::<Vec<_>>(),
                ["added", "changed", "untouched"]
            );
            assert_eq!(rows[1].content, "new term");
            assert_eq!(rows[1].title.as_deref(), Some("Updated"));
            assert_eq!(rows[1].metadata["version"], "two");
            assert_eq!(rows[2].content, "original café");
            assert_eq!(rows[2].title.as_deref(), Some("Original title"));
            assert_eq!(rows[2].metadata["language"], "fr");
            assert_eq!(fs::read(original_receipt).unwrap(), receipt_bytes);
            let unchanged = lexical::verified_documents(&cx, &old).await.unwrap();
            assert_eq!(
                serde_json::to_value(unchanged).unwrap(),
                serde_json::to_value(original).unwrap()
            );
        });
    }

    #[test]
    fn keyword_replacement_covers_omissions_and_empty_inventory() {
        run_test_with_cx(|cx| async move {
            let dir = tempfile::tempdir().unwrap();
            let root = dir.path();
            let old = predecessor(&cx, root).await;
            for (name, input, ids) in [
                (
                    "replaced",
                    r#"{"id":"changed","content":"complete inventory"}"#,
                    vec!["changed"],
                ),
                ("empty", "", vec![]),
            ] {
                fs::write(root.join(format!("{name}.jsonl")), input).unwrap();
                let flags = ["--lexical-only", "--replace-source"];
                let event = update(&cx, &options(root, name, &flags)).await.unwrap();
                assert_eq!(event["edited_ids"], 3);
                let receipt = Selection::read(&root.join(format!("{name}.json"))).unwrap();
                let docs = lexical::verified_documents(&cx, &receipt).await.unwrap();
                assert_eq!(
                    docs.iter().map(|row| row.id.as_str()).collect::<Vec<_>>(),
                    ids
                );
                if let Some(row) = docs.first() {
                    assert_eq!(row.content, "complete inventory");
                }
            }
            assert_eq!(
                lexical::verified_documents(&cx, &old).await.unwrap().len(),
                3
            );
        });
    }

    #[test]
    fn rejected_keyword_updates_publish_no_successor() {
        run_test_with_cx(|cx| async move {
            let dir = tempfile::tempdir().unwrap();
            let root = dir.path();
            let old = predecessor(&cx, root).await;
            let wrong_mode = options(root, "wrong-mode", &[]);
            let error = update(&cx, &wrong_mode).await.unwrap_err();
            assert!(error.to_string().contains("--lexical-only"), "{error}");
            assert!(!root.join("wrong-mode").exists());
            assert!(!root.join("wrong-mode.json").exists());
            for (name, input, flags) in [
                (
                    "invalid",
                    r#"{"op":"upsert","id":" ","content":"invalid"}"#,
                    vec!["--lexical-only"],
                ),
                (
                    "duplicate",
                    "{\"id\":\"same\",\"content\":\"one\"}\n{\"id\":\"same\",\"content\":\"two\"}",
                    vec!["--lexical-only", "--replace-source"],
                ),
            ] {
                fs::write(root.join(format!("{name}.jsonl")), input).unwrap();
                assert!(update(&cx, &options(root, name, &flags)).await.is_err());
                assert!(!root.join(name).exists());
                assert!(!root.join(format!("{name}.json")).exists());
            }
            fs::remove_dir_all(old.directory.join("lexical")).unwrap();
            fs::write(root.join("corrupt.jsonl"), "").unwrap();
            assert!(
                update(
                    &cx,
                    &options(root, "corrupt", &["--lexical-only", "--replace-source"])
                )
                .await
                .is_err()
            );
            assert!(!root.join("corrupt").exists());
            assert!(!root.join("corrupt.json").exists());
        });
    }
}
