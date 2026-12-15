//! Trusted keyword transactions through the production stdio request loop.
use super::*;

fn update(
    root: &Path,
    name: &str,
    generation: ArtifactGenerationIdentityV1,
    mut input: serde_json::Value,
) -> serde_json::Value {
    let mut request = serde_json::json!({
        "op":"update", "id":name, "index_dir":root.join(name),
        "new_receipt":root.join(format!("{name}.json")), "expected_generation":generation,
    });
    request
        .as_object_mut()
        .unwrap()
        .append(input.as_object_mut().unwrap());
    request
}

async fn session(
    cx: &Cx,
    index: &mut Opened,
    updates: bool,
    messages: &[serde_json::Value],
) -> Vec<serde_json::Value> {
    let mut output = Vec::new();
    run_opened(
        cx,
        index,
        serve::Controls {
            activation: false,
            updates,
        },
        &mut keyword_input(messages),
        &mut output,
        10,
        None,
        &query::Policy::default(),
    )
    .await
    .unwrap();
    frames(&output)
}

async fn initial(cx: &Cx, root: &Path) -> Selection {
    build(
        cx,
        &root.join("initial"),
        ArtifactGenerationIdentityV1::new(7, [51; 16]).unwrap(),
        vec![
            IndexableDocument::new("kept", "original").with_metadata("version", "retained"),
            IndexableDocument::new("changed", "former"),
            IndexableDocument::new("deleted", "obsolete"),
        ],
    )
    .await
    .unwrap()
}

#[test]
fn keyword_updates_pin_source_publish_and_serve_edits_and_replacement() {
    run_test_with_cx(|cx| async move {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        let old = initial(&cx, root).await;
        let mut index = Opened::open(&cx, &old).await.unwrap();
        let request = update(
            root,
            "first",
            old.generation,
            serde_json::json!({"changes":[
                {"op":"upsert","id":"changed","content":"discarded"},
                {"op":"upsert","id":"changed","content":"fresh","title":"Revised"},
                {"op":"upsert","id":"created","content":"fresh"},
                {"op":"delete","id":"deleted"},
            ]}),
        );
        // The sealed predecessor can be archived once this reader is admitted.
        fs::rename(root.join("initial"), root.join("archived")).unwrap();
        let rows = session(
            &cx,
            &mut index,
            true,
            &[
                request.clone(),
                request,
                serde_json::json!({"query":"fresh"}),
            ],
        )
        .await;
        assert_eq!(rows[0]["updates_enabled"], true);
        assert_eq!(rows[0]["activation_enabled"], false);
        assert_eq!(rows[1]["stage"], "installed");
        assert_eq!(rows[1]["receipt_state"], "durable");
        assert_eq!(rows[1]["edited_ids"], 3);
        assert_eq!(rows[2]["ok"], false);
        assert!(
            rows[2]["error"]
                .as_str()
                .unwrap()
                .contains("expected_generation")
        );
        assert_eq!(rows[2]["receipt_state"], "not_started");
        assert_eq!(rows[4]["results"].as_array().unwrap().len(), 2);
        let selected = Selection::read(&root.join("first.json")).unwrap();
        assert_eq!(selected.generation.sequence, old.generation.sequence + 1);
        assert_eq!(selected.generation, index.generation);
        assert_eq!(
            serde_json::to_value(index.generation).unwrap(),
            rows[4]["generation"]
        );
        assert_eq!(
            index.document("kept").unwrap().metadata["version"],
            "retained"
        );
        assert_eq!(
            index.document("changed").unwrap().title.as_deref(),
            Some("Revised")
        );
        assert!(index.document("deleted").is_none());
        let reopened = Opened::open(&cx, &selected).await.unwrap();
        assert_eq!(reopened.document("changed").unwrap().content, "fresh");

        let request = update(
            root,
            "empty",
            index.generation,
            serde_json::json!({"documents":[]}),
        );
        let rows = session(
            &cx,
            &mut index,
            true,
            &[request, serde_json::json!({"op":"status"})],
        )
        .await;
        assert_eq!(rows[1]["edited_ids"], 3);
        assert_eq!(rows[2]["documents"], 0);
        assert_eq!(index.documents.len(), 0);
        let empty = Selection::read(&root.join("empty.json")).unwrap();
        assert_eq!(empty.generation.sequence, old.generation.sequence + 2);
        assert!(
            Opened::open(&cx, &empty)
                .await
                .unwrap()
                .documents
                .is_empty()
        );
        assert_eq!(reopened.documents.len(), 3);
    });
}

#[test]
fn keyword_writes_require_a_grant_exact_predecessor_standalone_layout_and_new_destinations() {
    run_test_with_cx(|cx| async move {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        let old = initial(&cx, root).await;
        let old_receipt = root.join("initial.json");
        save_selection(&old, &old_receipt).unwrap();
        let parse = Options::parse(
            [
                "serve",
                "--lexical-only",
                "--allow-updates",
                "--receipt",
                old_receipt.to_str().unwrap(),
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .unwrap()
        .unwrap();
        assert!(parse.allow_updates);
        assert_eq!(parse.activation, serve::ActivationPermission::Disabled);
        let wrong = ArtifactGenerationIdentityV1::new(old.generation.sequence, [18; 16]).unwrap();
        let mut index = Opened::open(&cx, &old).await.unwrap();
        let base = serde_json::json!({"documents":[]});
        let request = update(root, "denied", wrong, base.clone());
        let rows = session(&cx, &mut index, false, std::slice::from_ref(&request)).await;
        assert!(rows[1]["error"].as_str().unwrap().contains("disabled"));
        let mut occupied = update(root, "occupied", old.generation, base.clone());
        occupied["new_receipt"] = serde_json::json!(old_receipt);
        let mut overlap = update(root, "overlap", old.generation, base.clone());
        overlap["index_dir"] = overlap["new_receipt"].clone();
        let duplicate = update(
            root,
            "duplicate",
            old.generation,
            serde_json::json!({"documents":[{"id":"x","content":"one"},{"id":"x","content":"two"}]}),
        );
        let rows = session(
            &cx,
            &mut index,
            true,
            &[request, occupied, overlap, duplicate],
        )
        .await;
        assert!(
            rows[1]["error"]
                .as_str()
                .unwrap()
                .contains("expected_generation")
        );
        for row in &rows[1..] {
            assert_eq!(row["ok"], false);
            assert_eq!(row["selection_changed"], false);
            assert_eq!(row["receipt_state"], "not_started");
            assert_eq!(
                row["generation"],
                serde_json::to_value(old.generation).unwrap()
            );
        }
        for name in ["denied", "occupied", "overlap", "duplicate"] {
            assert!(!root.join(name).exists());
            assert!(!root.join(format!("{name}.json")).exists());
        }
        assert_eq!(
            Selection::read(&old_receipt).unwrap().generation,
            old.generation
        );

        let hybrid = fixture(&cx, true, false).await;
        hide_semantic_files(&hybrid);
        let mut projection = Opened::open(&cx, &hybrid.selection).await.unwrap();
        let request = update(root, "projected", projection.generation, base);
        let rows = session(&cx, &mut projection, true, &[request]).await;
        assert_eq!(rows[0]["updates_granted"], true);
        assert_eq!(rows[0]["updates_enabled"], false);
        assert!(
            rows[1]["error"]
                .as_str()
                .unwrap()
                .contains("standalone keyword receipt")
        );
        assert!(!root.join("projected").exists());
    });
}

#[test]
fn lost_warm_update_acknowledgement_leaves_reopenable_installed_receipt() {
    struct LoseUpdateAck(usize);
    impl Write for LoseUpdateAck {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            self.0 += 1;
            if self.0 == 2 {
                Err(std::io::Error::other("lost update acknowledgement"))
            } else {
                Ok(())
            }
        }
    }

    run_test_with_cx(|cx| async move {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        let old = initial(&cx, root).await;
        let mut index = Opened::open(&cx, &old).await.unwrap();
        let request = update(
            root,
            "recover",
            old.generation,
            serde_json::json!({"documents":[{"id":"only","content":"recoverable"}]}),
        );
        let length = keyword_input(std::slice::from_ref(&request))
            .into_inner()
            .len();
        let mut input = keyword_input(&[request, serde_json::json!({"query":"later"})]);
        let mut output = LoseUpdateAck(0);
        let result = run_opened(
            &cx,
            &mut index,
            serve::Controls {
                activation: false,
                updates: true,
            },
            &mut input,
            &mut output,
            10,
            None,
            &query::Policy::default(),
        )
        .await;
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("lost update acknowledgement")
        );
        assert_eq!(input.position(), length as u64);
        assert_eq!(output.0, 2);
        let saved = Selection::read(&root.join("recover.json")).unwrap();
        assert_eq!(saved.generation, index.generation);
        let restarted = Opened::open(&cx, &saved).await.unwrap();
        assert_eq!(restarted.documents.len(), 1);
        assert_eq!(restarted.document("only").unwrap().content, "recoverable");
    });
}
