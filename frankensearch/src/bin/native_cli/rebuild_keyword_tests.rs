//! Rebuild a searchable Quill generation from retained fields after derived files are lost.
use super::*;
use crate::{ArtifactGenerationIdentityV1, PathBuf, lexical};
use asupersync::test_utils::run_test_with_cx;
use frankensearch::native_ann::builder::NativeBuiltIndex;

fn vector_files(index: &NativeBuiltIndex) -> Vec<PathBuf> {
    let mut files = Vec::new();
    for tier in std::iter::once(index.fast()).chain(index.quality()) {
        files.push(tier.vector_path().to_path_buf());
        if let Some(graph) = tier.graph_path() {
            files.push(graph.to_path_buf());
            let mut receipt = graph.as_os_str().to_os_string();
            receipt.push(".receipt");
            files.push(PathBuf::from(receipt));
        }
    }
    files
}

fn options(root: &Path, previous: &Path, name: &str) -> Options {
    Options::parse([
        "rebuild".to_owned(),
        "--lexical-only".to_owned(),
        "--receipt".to_owned(),
        previous.display().to_string(),
        "--index-dir".to_owned(),
        root.join(name).display().to_string(),
        "--new-receipt".to_owned(),
        root.join(format!("{name}.json")).display().to_string(),
    ])
    .unwrap()
    .unwrap()
}

#[test]
fn keyword_rebuild_recovers_every_source_layout_without_a_model_or_derived_index() {
    run_test_with_cx(|cx| async move {
        let sharded_tests::Fixture {
            root,
            index,
            selection: sharded,
            fast,
            quality,
        } = sharded_tests::fixture(&cx, true, true).await;
        let documents = selected_source(&cx, &sharded).unwrap();
        let expected = serde_json::to_value(&documents).unwrap();
        let single = index
            .begin_update(
                &cx,
                root.path().join("single"),
                ArtifactGenerationIdentityV1::new(2, [57; 16]).unwrap(),
            )
            .unwrap()
            .build_hybrid(&cx)
            .await
            .unwrap();
        let single_files = vector_files(single.vectors());
        let single_selection = seal_selection(&cx, (&single).into()).unwrap();
        let shard_files = index
            .vectors()
            .partitions()
            .iter()
            .flat_map(vector_files)
            .collect();
        drop((single, index, fast, quality));
        let keyword = lexical::build(
            &cx,
            &root.path().join("keyword"),
            ArtifactGenerationIdentityV1::new(3, [59; 16]).unwrap(),
            documents,
        )
        .await
        .unwrap();

        for (name, previous, files, source) in [
            ("keyword", keyword, Vec::new(), "native.source.jsonl"),
            (
                "single",
                single_selection,
                single_files,
                "native.source.jsonl",
            ),
            (
                "sharded",
                sharded,
                shard_files,
                "shard-000000/native.source.jsonl",
            ),
        ] {
            let previous_path = root.path().join(format!("{name}-source.json"));
            save_selection(&previous, &previous_path).unwrap();
            let original_receipt = fs::read(&previous_path).unwrap();
            for file in files {
                fs::remove_file(file).unwrap();
            }
            fs::remove_dir_all(previous.directory.join("lexical")).unwrap();
            assert!(lexical::verified_documents(&cx, &previous).await.is_err());

            let request = options(root.path(), &previous_path, &format!("{name}-recovered"));
            let mut output = Vec::new();
            rebuild_with_loader(&cx, &request, &mut output, |_, _| {
                panic!("a keyword rebuild must not request an embedder")
            })
            .await
            .unwrap();
            let rebuilt = Selection::read(request.new_receipt.as_ref().unwrap()).unwrap();
            assert_eq!(rebuilt.schema, crate::KEYWORD_SELECTION_SCHEMA);
            assert_eq!(
                rebuilt.generation.sequence,
                previous.generation.sequence + 1
            );
            assert!(rebuilt.fast_producer.is_empty());
            assert!(rebuilt.quality_producer.is_none());
            let frame: serde_json::Value = serde_json::from_slice(&output).unwrap();
            assert_eq!(frame["event"], "rebuilt");
            assert_eq!(frame["vectors_reused"], false);
            let reopened = lexical::verified_documents(&cx, &rebuilt).await.unwrap();
            assert_eq!(serde_json::to_value(reopened).unwrap(), expected);
            let search = Options::parse([
                "search".to_owned(),
                "--lexical-only".to_owned(),
                "--receipt".to_owned(),
                request.new_receipt.as_ref().unwrap().display().to_string(),
                "--query".to_owned(),
                "obsolete".to_owned(),
            ])
            .unwrap()
            .unwrap();
            output.clear();
            lexical::execute(&cx, &search, &mut output).await.unwrap();
            let hits: serde_json::Value = serde_json::from_slice(&output).unwrap();
            assert_eq!(hits["results"][0]["doc_id"], "c");
            assert_eq!(fs::read(&previous_path).unwrap(), original_receipt);
            assert!(!previous.directory.join("lexical").exists());

            let source_path = previous.directory.join(source);
            let mut bytes = fs::read(&source_path).unwrap();
            bytes[0] ^= 1;
            fs::write(source_path, bytes).unwrap();
            let rejected = options(root.path(), &previous_path, &format!("{name}-invalid"));
            output.clear();
            assert!(
                rebuild_with_loader(&cx, &rejected, &mut output, |_, _| {
                    panic!("source refusal must precede model access")
                })
                .await
                .is_err()
            );
            assert!(output.is_empty());
            assert!(!rejected.directory.unwrap().exists());
            assert!(!rejected.new_receipt.unwrap().exists());
        }
    });
}
