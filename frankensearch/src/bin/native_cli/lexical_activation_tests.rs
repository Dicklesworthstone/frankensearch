//! Live receipt changes through the same stdio protocol as semantic serving.
use super::*;

fn activate(id: &str, receipt: &Path, expected: ArtifactGenerationIdentityV1) -> serde_json::Value {
    serde_json::json!({"op": "activate", "id": id, "receipt": receipt, "expected_generation": expected})
}

fn fetch(id: &str, expected: ArtifactGenerationIdentityV1) -> serde_json::Value {
    serde_json::json!({
        "op":"fetch", "id":id, "expected_generation":expected,
        "documents":[{"doc_id":"c", "include_metadata":true}, {"doc_id":"private"}],
    })
}

#[test]
fn live_keyword_activation_serves_the_admitted_reader_and_source_across_layouts() {
    run_test_with_cx(|cx| async move {
        let sharded = fixture(&cx, true, true).await;
        let single = fixture(&cx, false, true).await;
        hide_semantic_files(&sharded);
        hide_semantic_files(&single);
        let generation = ArtifactGenerationIdentityV1::new(3, [81; 16]).unwrap();
        let keyword = build(
            &cx,
            &single.root.path().join("standalone"),
            generation,
            vec![
                IndexableDocument::new("c", "successor common").with_metadata("version", "new"),
                IndexableDocument::new("private", "successor common SECRET_CONTENT"),
            ],
        )
        .await
        .unwrap();
        let receipt = single.root.path().join("standalone.json");
        save_selection(&keyword, &receipt).unwrap();
        let options = Options::parse(
            [
                "serve",
                "--lexical-only",
                "--allow-activation",
                "--receipt",
                sharded.receipt.to_str().unwrap(),
                "--filter",
                r#"{"ids":["c"]}"#,
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .unwrap()
        .unwrap();
        let mut output = Vec::new();
        let mut input = keyword_input(&[
            fetch("first", sharded.selection.generation),
            activate("single", &single.receipt, sharded.selection.generation),
            activate("keyword", &receipt, single.selection.generation),
            serde_json::json!({"query":"successor","id":"search"}),
            fetch("fresh", generation),
            fetch("stale", single.selection.generation),
            serde_json::json!({"op":"status","id":"status"}),
        ]);
        serve_with_io(&cx, &options, &mut input, &mut output)
            .await
            .unwrap();
        let rows = frames(&output);
        assert_eq!(rows[0]["selection_policy"], "explicit_activation");
        assert_eq!(rows[0]["activation_enabled"], true);
        assert_eq!(rows[0]["updates_enabled"], false);
        assert_eq!(rows[0]["source_layout"], "sharded");
        assert_eq!(rows[1]["documents"][0]["metadata"]["version"], "old");
        for (row, name, expected, installed) in [
            (
                &rows[2],
                "single",
                sharded.selection.generation,
                single.selection.generation,
            ),
            (&rows[3], "keyword", single.selection.generation, generation),
        ] {
            assert_eq!(row["operation"], "activate");
            assert_eq!(row["source_layout"], name);
            assert_eq!(
                row["previous_generation"],
                serde_json::to_value(expected).unwrap()
            );
            assert_eq!(row["generation"], serde_json::to_value(installed).unwrap());
            assert_eq!(row["selection_changed"], true);
            assert_eq!(row["semantic_components_verified"], false);
        }
        assert_eq!(rows[5]["results"].as_array().unwrap().len(), 1);
        assert_eq!(rows[5]["results"][0]["doc_id"], "c");
        assert_eq!(rows[7]["documents"][0]["content"], "successor common");
        assert_eq!(rows[7]["documents"][1]["status"], "unavailable");
        assert_eq!(rows[8]["ok"], false);
        assert!(rows[8].get("documents").is_none());
        assert_eq!(rows[9]["operation"], "status");
        assert_eq!(rows[9]["activation_enabled"], true);
        assert_eq!(rows[9]["selection_changed"], false);
        for row in &rows[4..] {
            assert_eq!(row["generation"], serde_json::to_value(generation).unwrap());
        }
        assert!(!String::from_utf8_lossy(&output).contains("SECRET_CONTENT"));
    });
}

#[test]
fn refused_activations_preserve_the_reader_and_stale_requests_never_read_a_path() {
    run_test_with_cx(|cx| async move {
        let root = tempfile::tempdir().unwrap();
        let old = ArtifactGenerationIdentityV1::new(4, [17; 16]).unwrap();
        let earlier = ArtifactGenerationIdentityV1::new(3, [19; 16]).unwrap();
        let newer = ArtifactGenerationIdentityV1::new(5, [23; 16]).unwrap();
        let wrong_nonce = ArtifactGenerationIdentityV1::new(4, [47; 16]).unwrap();
        for (name, generation) in [("old", old), ("earlier", earlier), ("new", newer)] {
            let selection = build(
                &cx,
                &root.path().join(name),
                generation,
                vec![IndexableDocument::new("c", name)],
            )
            .await
            .unwrap();
            save_selection(&selection, &root.path().join(format!("{name}.json"))).unwrap();
        }
        let old_receipt = root.path().join("old.json");
        let new_receipt = root.path().join("new.json");
        // Corrupt the candidate's derived publication while its receipt and source are intact.
        fs::rename(root.path().join("new/lexical"), root.path().join("saved")).unwrap();
        let mut options = server_options(&old_receipt);
        let mut output = Vec::new();
        serve_with_io(
            &cx,
            &options,
            &mut keyword_input(&[activate("denied", Path::new("relative-invalid-path"), old)]),
            &mut output,
        )
        .await
        .unwrap();
        assert!(
            frames(&output)[1]["error"]
                .as_str()
                .unwrap()
                .contains("disabled")
        );

        options.activation = serve::ActivationPermission::Enabled;
        output.clear();
        let mut input = keyword_input(&[
            activate("stale", Path::new("relative-invalid-path"), wrong_nonce),
            activate("bad-path", Path::new("relative-invalid-path"), old),
            activate("replay", &old_receipt, old),
            activate("rollback", &root.path().join("earlier.json"), old),
            activate("damaged", &new_receipt, old),
            fetch("still-old", old),
        ]);
        serve_with_io(&cx, &options, &mut input, &mut output)
            .await
            .unwrap();
        let rows = frames(&output);
        for row in &rows[1..6] {
            assert_eq!(row["ok"], false);
            assert_eq!(row["selection_changed"], false);
            assert_eq!(row["generation"], serde_json::to_value(old).unwrap());
        }
        assert!(
            rows[1]["error"]
                .as_str()
                .unwrap()
                .contains("expected_generation")
        );
        assert!(rows[2]["error"].as_str().unwrap().contains("absolute"));
        for row in &rows[3..=4] {
            assert!(row["error"].as_str().unwrap().contains("strictly newer"));
        }
        assert_eq!(rows[6]["documents"][0]["content"], "old");
    });
}

#[test]
fn cancellation_refuses_activation_and_a_lost_acknowledgement_keeps_the_installed_generation() {
    struct LoseAck(usize);
    impl Write for LoseAck {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            self.0 += 1;
            if self.0 == 2 {
                return Err(std::io::Error::other("lost activation acknowledgement"));
            }
            Ok(())
        }
    }

    run_test_with_cx(|cx| async move {
        let root = tempfile::tempdir().unwrap();
        let old = ArtifactGenerationIdentityV1::new(10, [31; 16]).unwrap();
        let new = ArtifactGenerationIdentityV1::new(11, [37; 16]).unwrap();
        let mut index = Opened::open(
            &cx,
            &build(
                &cx,
                &root.path().join("old"),
                old,
                vec![IndexableDocument::new("c", "old")],
            )
            .await
            .unwrap(),
        )
        .await
        .unwrap();
        let selection = build(
            &cx,
            &root.path().join("new"),
            new,
            vec![IndexableDocument::new("c", "new")],
        )
        .await
        .unwrap();
        let receipt = root.path().join("new.json");
        save_selection(&selection, &receipt).unwrap();
        let request = activate("switch", &receipt, old);
        let control: Control = serde_json::from_value(request.clone()).unwrap();
        cx.set_cancel_requested(true);
        let cancelled = index.apply_control(&cx, &control, true).await;
        cx.set_cancel_requested(false);
        assert!(cancelled.is_err());
        assert_eq!(index.generation, old);

        let first_record_len = keyword_input(std::slice::from_ref(&request))
            .into_inner()
            .len() as u64;
        let mut input = keyword_input(&[request, serde_json::json!({"query":"after"})]);
        let mut output = LoseAck(0);
        let result = run_opened(
            &cx,
            &mut index,
            serve::Controls {
                activation: true,
                updates: false,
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
                .contains("lost activation acknowledgement")
        );
        assert_eq!(input.position(), first_record_len);
        assert_eq!(output.0, 2);
        assert_eq!(index.generation, new);
        assert_eq!(index.document("c").unwrap().content, "new");
    });
}
