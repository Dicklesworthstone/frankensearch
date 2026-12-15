//! Diagnose actual published components and source without using model or
//! mutable-store state. Share the real-publication fixture with search tests.

use std::collections::BTreeMap;
use std::os::unix::fs::PermissionsExt as _;

use frankensearch::native_ann::NativeSourceWindow;
use frankensearch_core::generation::GenerationComponentRole;
use frankensearch_index::generation_root::generation_reader::component_object_name_v1;
use frankensearch_index::native_hnsw::HnswParams;

use super::*;
use crate::runtime::sha256_digest_hex;

fn diagnostic_runtime(fixture: &Fixture, command: CliCommand) -> FsfsRuntime {
    let mut runtime = fixture.runtime(None, "unused", 10);
    runtime.cli_input.command = command;
    runtime.cli_input.query = None;
    // These paths cannot supply a model or legacy catalog. Neither the normal
    // diagnostic resolver nor search's configured-model admission may run.
    runtime.config.indexing.fast_model = "unavailable-fast-producer".into();
    runtime.config.indexing.quality_model = "unavailable-quality-producer".into();
    runtime.config.indexing.model_dir = fixture
        .parent
        .path()
        .join("absent-models")
        .display()
        .to_string();
    runtime.config.storage.db_path = fixture
        .parent
        .path()
        .join("absent-catalog")
        .display()
        .to_string();
    runtime.config.search.rerank = true;
    runtime.config.search.ranking_priors = true;
    runtime
}

fn file_bytes(root: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    fn visit(root: &Path, directory: &Path, files: &mut BTreeMap<PathBuf, Vec<u8>>) {
        for entry in fs::read_dir(directory).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                visit(root, &path, files);
            } else {
                files.insert(
                    path.strip_prefix(root).unwrap().to_path_buf(),
                    fs::read(path).unwrap(),
                );
            }
        }
    }
    let mut files = BTreeMap::new();
    visit(root, root, &mut files);
    files
}

#[test]
fn authority_diagnostics_report_all_topologies_without_models_or_writes() {
    run_test_with_cx(|cx| async move {
        for (topology, name, fast_count, quality_count) in [
            (Topology::Fast, "fast_only", Some(4), None),
            (Topology::Quality, "quality_only", None, Some(4)),
            (Topology::Full, "full_progressive", Some(4), Some(4)),
            (Topology::Partial, "partial_quality", Some(4), Some(1)),
        ] {
            let fixture = Fixture::new(&cx, topology).await;
            let before = file_bytes(&fixture.root_path);
            for command in [CliCommand::Status, CliCommand::Doctor] {
                let runtime = diagnostic_runtime(&fixture, command);
                let mut output = Vec::new();
                runtime
                    .run_authority_diagnostics_with_writer(&cx, &mut output)
                    .await
                    .unwrap();
                let data = payload(&output);
                assert_eq!(data["schema"], "fsfs.native-authority-diagnostics.v1");
                assert_eq!(data["topology"], name);
                assert_eq!(data["selection_kind"], "current");
                assert_eq!(data["total_documents"], 4);
                assert_eq!(
                    data["generation"],
                    serde_json::json!(fixture.receipt.generation)
                );
                assert_eq!(
                    data["authority"],
                    serde_json::json!(fixture.receipt.authority)
                );
                assert_eq!(
                    data["source_checkpoint"],
                    serde_json::json!({"low": 1, "high": 5})
                );
                assert_eq!(data["component_integrity"], "verified");
                assert_eq!(data["model_execution"], "not_checked");
                assert_eq!(data["components"].as_array().unwrap().len(), 3);
                assert!(data["retained_image_bytes"].as_u64().unwrap() > 0);
                let tiers = data["tiers"].as_array().unwrap();
                let count = |tier: &str| {
                    tiers
                        .iter()
                        .find(|entry| entry["tier"] == tier)
                        .map(|entry| entry["documents"].as_u64().unwrap())
                };
                assert_eq!(count("fast"), fast_count);
                assert_eq!(count("quality"), quality_count);
                for tier in tiers {
                    assert_eq!(tier["physical_records"], tier["documents"]);
                    assert_eq!(tier["retrieval"], "exact");
                    for key in [
                        "identity_sha256",
                        "space_sha256",
                        "producer_sha256",
                        "input_sha256",
                        "storage_sha256",
                    ] {
                        assert_eq!(tier[key].as_str().unwrap().len(), 64);
                    }
                }
                if command == CliCommand::Doctor {
                    assert_eq!(data["operation"], "doctor");
                    assert_eq!(data["source_integrity"], "verified");
                    assert_eq!(data["source_documents_verified"], 4);
                } else {
                    assert_eq!(data["operation"], "status");
                    assert_eq!(data["source_integrity"], "not_decoded");
                    assert!(data.get("source_documents_verified").is_none());
                }
                let text = String::from_utf8(output).unwrap();
                for absent in [
                    "fast-leader",
                    "retry guidance",
                    "retained fast-leader",
                    "unavailable-fast-producer",
                ] {
                    assert!(
                        !text.contains(absent),
                        "diagnostics leaked source/model text: {absent}"
                    );
                }
                assert!(!text.contains(fixture.root_path.to_str().unwrap()));
                assert_eq!((fixture.fast.calls(), fixture.quality.calls()), (0, 0));
                assert!(!fixture.parent.path().join("absent-models").exists());
                assert!(!fixture.parent.path().join("absent-catalog").exists());
                assert_eq!(file_bytes(&fixture.root_path), before);
            }
        }
    });
}

#[test]
fn authority_diagnostics_distinguish_live_coverage_from_tombstoned_vector_records() {
    run_test_with_cx(|cx| async move {
        for topology in [
            Topology::Fast,
            Topology::Quality,
            Topology::Full,
            Topology::Partial,
        ] {
            let fixture = Fixture::new(&cx, topology).await;
            let previous = fixture.receipt.open(&cx, IMAGE_BUDGET).unwrap();
            let built = previous
                .begin_deletion(
                    &cx,
                    fixture.parent.path().join("deletion-work"),
                    ArtifactGenerationIdentityV1::new(2, [2; 16]).unwrap(),
                    IMAGE_BUDGET,
                )
                .unwrap()
                .delete_document("ordinary")
                .build(&cx, CommitRange { low: 1, high: 6 }, IMAGE_BUDGET)
                .await
                .unwrap();
            let receipt_path = fixture.parent.path().join("deleted.json");
            publish(
                &cx,
                &fixture.root,
                &fixture.root_path,
                &receipt_path,
                &built,
                topology,
                Some(&previous),
                0x73,
            );
            let before = file_bytes(&fixture.root_path);
            for command in [CliCommand::Status, CliCommand::Doctor] {
                let mut runtime = diagnostic_runtime(&fixture, command);
                runtime.cli_input.authority_receipt = Some(receipt_path.clone());
                let mut output = Vec::new();
                runtime
                    .run_authority_diagnostics_with_writer(&cx, &mut output)
                    .await
                    .unwrap();
                let data = payload(&output);
                assert_eq!(data["total_documents"], 3);
                for tier in data["tiers"].as_array().unwrap() {
                    if matches!(topology, Topology::Partial) && tier["tier"] == "quality" {
                        assert_eq!(tier["documents"], 1);
                        assert_eq!(tier["physical_records"], 1);
                    } else {
                        assert_eq!(tier["documents"], 3);
                        assert_eq!(tier["physical_records"], 4);
                    }
                }
                if command == CliCommand::Doctor {
                    assert_eq!(data["source_documents_verified"], 3);
                }
                runtime.cli_input.format = OutputFormat::Table;
                let mut table = Vec::new();
                runtime
                    .run_authority_diagnostics_with_writer(&cx, &mut table)
                    .await
                    .unwrap();
                let table = String::from_utf8(table).unwrap();
                assert!(table.contains("3/3 documents"));
                assert!(table.contains("4 physical records"));
                assert!(!table.contains("4/3 documents"));
            }
            assert_eq!(
                previous.source_documents(&cx, IMAGE_BUDGET).unwrap().len(),
                4
            );
            assert_eq!((fixture.fast.calls(), fixture.quality.calls()), (0, 0));
            assert_eq!(file_bytes(&fixture.root_path), before);
        }
    });
}

#[test]
fn authority_diagnostics_use_exact_history_and_total_image_budget() {
    run_test_with_cx(|cx| async move {
        let fixture = Fixture::new(&cx, Topology::Full).await;
        let mut selected = fixture.receipt.open(&cx, IMAGE_BUDGET).unwrap();
        for (sequence, kind) in [(2, "retained_predecessor"), (3, "retained_ancestor")] {
            let built = build(
                &cx,
                &fixture.parent.path().join(format!("next-{sequence}")),
                Topology::Fast,
                sequence,
                (&fixture.fast, &fixture.quality),
                vec![IndexableDocument::new("current-only", "current source")],
            )
            .await;
            let head_path = fixture.parent.path().join(format!("head-{sequence}.json"));
            let head = publish(
                &cx,
                &fixture.root,
                &fixture.root_path,
                &head_path,
                &built,
                Topology::Fast,
                Some(&selected),
                0x70 + sequence,
            );
            selected = head.open(&cx, IMAGE_BUDGET).unwrap();
            let before = file_bytes(&fixture.root_path);
            for command in [CliCommand::Status, CliCommand::Doctor] {
                let mut runtime = diagnostic_runtime(&fixture, command);
                let mut output = Vec::new();
                assert!(
                    runtime
                        .run_authority_diagnostics_with_writer(&cx, &mut output)
                        .await
                        .is_err()
                );
                assert!(
                    output.is_empty(),
                    "stale receipt cannot silently follow the current head"
                );
                runtime.cli_input.authority_current_receipt = Some(head_path.clone());
                runtime
                    .run_authority_diagnostics_with_writer(&cx, &mut output)
                    .await
                    .unwrap();
                let data = payload(&output);
                assert_eq!(data["selection_kind"], kind);
                assert_eq!(
                    data["selected_history_of"],
                    serde_json::json!(head.authority)
                );
                assert_eq!(
                    data["authority"],
                    serde_json::json!(fixture.receipt.authority)
                );
                assert_eq!(data["topology"], "full_progressive");
                assert_eq!(data["total_documents"], 4);
                if command == CliCommand::Doctor {
                    assert_eq!(data["source_documents_verified"], 4);
                }
                runtime.cli_input.authority_max_image_bytes = Some(
                    usize::try_from(selected.retained_snapshot().retained_image_bytes().unwrap())
                        .unwrap(),
                );
                let mut rejected = Vec::new();
                assert!(
                    runtime
                        .run_authority_diagnostics_with_writer(&cx, &mut rejected)
                        .await
                        .is_err()
                );
                assert!(
                    rejected.is_empty(),
                    "the history anchor is charged to the aggregate budget"
                );
            }
            let mut export = diagnostic_runtime(&fixture, CliCommand::Export);
            export.cli_input.overrides.limit = Some(1);
            export.cli_input.authority_export_after_id = Some("quality-leadeq".into());
            let mut page = Vec::new();
            assert!(
                export
                    .run_authority_export_with_writer(&cx, &mut page)
                    .await
                    .is_err()
            );
            assert!(page.is_empty());
            export.cli_input.authority_current_receipt = Some(head_path.clone());
            export
                .run_authority_export_with_writer(&cx, &mut page)
                .await
                .unwrap();
            let original: serde_json::Value = serde_json::from_slice(&page).unwrap();
            assert_eq!(original["id"], "quality-leader");
            assert_eq!(original["metadata"]["version"], "original");
            let mut fetch = diagnostic_runtime(&fixture, CliCommand::Fetch);
            fetch.cli_input.authority_fetch =
                Some(NativeSourceWindow::new("quality-leader".to_owned(), 0, 64, true).unwrap());
            let mut output = Vec::new();
            assert!(
                fetch
                    .run_authority_fetch_with_writer(&cx, &mut output)
                    .await
                    .is_err()
            );
            assert!(output.is_empty());
            fetch.cli_input.authority_current_receipt = Some(head_path.clone());
            fetch
                .run_authority_fetch_with_writer(&cx, &mut output)
                .await
                .unwrap();
            let data = payload(&output);
            assert_eq!(
                data["generation"],
                serde_json::json!(fixture.receipt.generation)
            );
            assert_eq!(
                data["selected_history_of_sha256"],
                sha256_digest_hex(head.authority().unwrap().fingerprint())
            );
            assert_eq!(data["document"]["doc_id"], "quality-leader");
            assert_eq!(data["document"]["metadata"]["version"], "original");
            assert_eq!(file_bytes(&fixture.root_path), before);
        }
    });
}

#[test]
fn authority_fetch_reads_one_utf8_window_without_loading_a_corpus_or_models() {
    run_test_with_cx(|cx| async move {
        let fixture = Fixture::with_documents(
            &cx,
            Topology::Fast,
            vec![
                IndexableDocument::new("./literal/id", "abcé🙂tail")
                    .with_title("Saved title")
                    .with_metadata("edition", "original"),
                IndexableDocument::new("large-unrelated", "unrelated token ".repeat(512)),
            ],
        )
        .await;
        let before = file_bytes(&fixture.root_path);
        let mut fetch = diagnostic_runtime(&fixture, CliCommand::Fetch);
        fetch.cli_input.authority_max_source_bytes = Some(96);
        let mut output = Vec::new();
        for (offset, metadata, content, end) in
            [(0, false, "abc", 3), (3, true, "é", 5), (5, false, "🙂", 9)]
        {
            fetch.cli_input.authority_fetch = Some(
                NativeSourceWindow::new("./literal/id".to_owned(), offset, 4, metadata).unwrap(),
            );
            output.clear();
            fetch
                .run_authority_fetch_with_writer(&cx, &mut output)
                .await
                .unwrap();
            let data = payload(&output);
            assert_eq!(data["source"], "retained_snapshot");
            let document = &data["document"];
            assert_eq!(document["status"], "found");
            assert_eq!(document["content"], content);
            assert_eq!(document["offset_bytes"], offset);
            assert_eq!(document["end_offset_bytes"], end);
            assert_eq!(document["next_offset_bytes"], end);
            if metadata {
                assert_eq!(document["title"], "Saved title");
                assert_eq!(document["metadata"]["edition"], "original");
            } else {
                assert!(document.get("title").is_none());
                assert!(document.get("metadata").is_none());
            }
        }
        for (id, offset) in [("./literal/id", 4), ("large-unrelated", 0)] {
            fetch.cli_input.authority_fetch =
                Some(NativeSourceWindow::new(id.to_owned(), offset, 4, false).unwrap());
            output.clear();
            assert!(
                fetch
                    .run_authority_fetch_with_writer(&cx, &mut output)
                    .await
                    .is_err()
            );
            assert!(output.is_empty());
        }
        fetch.cli_input.authority_fetch =
            Some(NativeSourceWindow::new("missing".to_owned(), 0, 4, true).unwrap());
        fetch.cli_input.authority_max_source_bytes = Some(1);
        fetch
            .run_authority_fetch_with_writer(&cx, &mut output)
            .await
            .unwrap();
        assert_eq!(
            payload(&output)["document"],
            serde_json::json!({"status":"unavailable","doc_id":"missing"})
        );
        assert_eq!(file_bytes(&fixture.root_path), before);
        assert_eq!((fixture.fast.calls(), fixture.quality.calls()), (0, 0));
    });
}

#[test]
fn authority_diagnostics_refuse_invalid_inputs_corruption_and_cancellation_without_output() {
    run_test_with_cx(|cx| async move {
        let fixture = Fixture::new(&cx, Topology::Partial).await;
        let before = file_bytes(&fixture.root_path);
        for command in [CliCommand::Status, CliCommand::Doctor] {
            let runtime = diagnostic_runtime(&fixture, command);
            let mut output = Vec::new();
            let mut bounded = runtime.clone();
            bounded.cli_input.authority_max_image_bytes = Some(1);
            assert!(
                bounded
                    .run_authority_diagnostics_with_writer(&cx, &mut output)
                    .await
                    .is_err()
            );
            assert!(output.is_empty());
            let mut wrong = fixture.receipt.clone();
            wrong.documents += 1;
            let wrong_path = fixture.parent.path().join("wrong-count.json");
            fs::write(&wrong_path, serde_json::to_vec(&wrong).unwrap()).unwrap();
            let mut mismatched = runtime.clone();
            mismatched.cli_input.authority_receipt = Some(wrong_path);
            assert!(
                mismatched
                    .run_authority_diagnostics_with_writer(&cx, &mut output)
                    .await
                    .is_err()
            );
            assert!(output.is_empty());
            cx.set_cancel_requested(true);
            let cancelled = runtime
                .run_authority_diagnostics_with_writer(&cx, &mut output)
                .await;
            cx.set_cancel_requested(false);
            assert!(matches!(cancelled, Err(SearchError::Cancelled { .. })));
            assert!(output.is_empty());
        }
        let mut doctor = diagnostic_runtime(&fixture, CliCommand::Doctor);
        doctor.cli_input.authority_max_source_bytes = Some(1);
        let mut output = Vec::new();
        assert!(
            doctor
                .run_authority_diagnostics_with_writer(&cx, &mut output)
                .await
                .is_err()
        );
        assert!(output.is_empty());
        assert_eq!(file_bytes(&fixture.root_path), before);

        let snapshot = fixture.receipt.open(&cx, IMAGE_BUDGET).unwrap();
        let expected_documents = snapshot.source_documents(&cx, IMAGE_BUDGET).unwrap();
        let vector_receipt = snapshot
            .retained_snapshot()
            .manifest()
            .components()
            .iter()
            .find(|(role, _)| *role == GenerationComponentRole::Vector)
            .unwrap()
            .1;
        let vector_path = fixture.root_path.join(component_object_name_v1(
            GenerationComponentRole::Vector,
            vector_receipt.sha256,
        ));
        let mut damaged = fs::read(&vector_path).unwrap();
        *damaged.last_mut().unwrap() ^= 1;
        fs::set_permissions(&vector_path, fs::Permissions::from_mode(0o600)).unwrap();
        fs::write(&vector_path, damaged).unwrap();
        fs::set_permissions(&vector_path, fs::Permissions::from_mode(0o400)).unwrap();
        let corrupt = file_bytes(&fixture.root_path);
        for command in [CliCommand::Status, CliCommand::Doctor] {
            let runtime = diagnostic_runtime(&fixture, command);
            assert!(
                runtime
                    .run_authority_diagnostics_with_writer(&cx, &mut output)
                    .await
                    .is_err()
            );
            assert!(output.is_empty());
        }
        assert_eq!(
            file_bytes(&fixture.root_path),
            corrupt,
            "diagnostics cannot repair or publish"
        );

        let export = diagnostic_runtime(&fixture, CliCommand::Export);
        export
            .run_authority_export_with_writer(&cx, &mut output)
            .await
            .unwrap();
        let exported: Vec<serde_json::Value> = serde_json::Deserializer::from_slice(&output)
            .into_iter()
            .collect::<Result<_, _>>()
            .unwrap();
        assert_eq!(
            serde_json::json!(exported),
            serde_json::json!(expected_documents)
        );
        assert_eq!(file_bytes(&fixture.root_path), corrupt);

        // Recover the same originals in resumable ID order with the derived
        // vector damaged. Each request can afford only its own encoded row.
        let mut ordered = expected_documents.iter().collect::<Vec<_>>();
        ordered.sort_by(|left, right| left.id.cmp(&right.id));
        let mut paged = export.clone();
        paged.cli_input.overrides.limit = Some(1);
        for document in ordered {
            let row = serde_json::to_vec(document).unwrap();
            paged.cli_input.authority_max_source_bytes = Some(row.len() + 1);
            output.clear();
            paged
                .run_authority_export_with_writer(&cx, &mut output)
                .await
                .unwrap();
            assert_eq!(
                serde_json::from_slice::<serde_json::Value>(&output).unwrap(),
                serde_json::json!(document)
            );
            paged.cli_input.authority_export_after_id = Some(document.id.clone());
        }
        output.clear();
        paged
            .run_authority_export_with_writer(&cx, &mut output)
            .await
            .unwrap();
        assert!(output.is_empty());

        let expected = expected_documents
            .iter()
            .find(|document| document.id == "quality-leader")
            .unwrap();
        let mut fetch = diagnostic_runtime(&fixture, CliCommand::Fetch);
        fetch.cli_input.authority_fetch =
            Some(NativeSourceWindow::new(expected.id.clone(), 0, 4, true).unwrap());
        fetch.cli_input.authority_max_source_bytes = Some(
            expected.id.len()
                + expected.content.len()
                + expected.title.as_deref().unwrap_or_default().len()
                + serde_json::to_vec(&expected.metadata).unwrap().len(),
        );
        output.clear();
        fetch
            .run_authority_fetch_with_writer(&cx, &mut output)
            .await
            .unwrap();
        let data = payload(&output);
        assert_eq!(data["document"]["doc_id"], expected.id);
        let end = usize::try_from(data["document"]["end_offset_bytes"].as_u64().unwrap()).unwrap();
        assert_eq!(data["document"]["content"], &expected.content[..end]);
        assert_eq!(
            data["document"]["metadata"],
            serde_json::json!(expected.metadata)
        );
        assert_eq!(file_bytes(&fixture.root_path), corrupt);

        output.clear();
        let mut bounded = fetch.clone();
        bounded.cli_input.authority_max_image_bytes = Some(1);
        assert!(
            bounded
                .run_authority_fetch_with_writer(&cx, &mut output)
                .await
                .is_err()
        );
        assert!(output.is_empty());
        cx.set_cancel_requested(true);
        let cancelled = fetch
            .run_authority_fetch_with_writer(&cx, &mut output)
            .await;
        cx.set_cancel_requested(false);
        assert!(matches!(cancelled, Err(SearchError::Cancelled { .. })));
        assert!(output.is_empty());

        let lexical_receipt = snapshot
            .retained_snapshot()
            .manifest()
            .components()
            .iter()
            .find(|(role, _)| *role == GenerationComponentRole::Lexical)
            .unwrap()
            .1;
        let lexical_path = fixture.root_path.join(component_object_name_v1(
            GenerationComponentRole::Lexical,
            lexical_receipt.sha256,
        ));
        let mut damaged = fs::read(&lexical_path).unwrap();
        *damaged.last_mut().unwrap() ^= 1;
        fs::set_permissions(&lexical_path, fs::Permissions::from_mode(0o600)).unwrap();
        fs::write(&lexical_path, damaged).unwrap();
        fs::set_permissions(&lexical_path, fs::Permissions::from_mode(0o400)).unwrap();
        let unreadable_source = file_bytes(&fixture.root_path);
        output.clear();
        assert!(
            export
                .run_authority_export_with_writer(&cx, &mut output)
                .await
                .is_err()
        );
        assert!(output.is_empty());
        assert!(
            fetch
                .run_authority_fetch_with_writer(&cx, &mut output)
                .await
                .is_err()
        );
        assert!(output.is_empty());
        assert_eq!(file_bytes(&fixture.root_path), unreadable_source);
        assert_eq!((fixture.fast.calls(), fixture.quality.calls()), (0, 0));
    });
}

#[test]
fn authority_diagnostics_render_native_retrieval_and_human_integrity_scope() {
    run_test_with_cx(|cx| async move {
        let fixture = Fixture::new(&cx, Topology::Fast).await;
        let previous = fixture.receipt.open(&cx, IMAGE_BUDGET).unwrap();
        let built = NativeIndexBuilder::new(
            fixture.parent.path().join("native-work"),
            ArtifactGenerationIdentityV1::new(2, [2; 16]).unwrap(),
            fixture.fast.clone(),
        )
        .unwrap()
        .with_fast_storage(
            NativeBuildPrecision::F32,
            NativeBuildRetrieval::Hnsw {
                params: HnswParams::default(),
                seed: 71,
            },
        )
        .add_documents(documents("native"))
        .build_exact_generation(
            &cx,
            EmbedderTierTag::Fast,
            CommitRange { low: 1, high: 6 },
            IMAGE_BUDGET,
        )
        .await
        .unwrap();
        let receipt_path = fixture.parent.path().join("native.json");
        publish(
            &cx,
            &fixture.root,
            &fixture.root_path,
            &receipt_path,
            &built,
            Topology::Fast,
            Some(&previous),
            0x72,
        );
        fixture.fast.reset();
        let before = file_bytes(&fixture.root_path);
        for command in [CliCommand::Status, CliCommand::Doctor] {
            let mut runtime = diagnostic_runtime(&fixture, command);
            runtime.cli_input.authority_receipt = Some(receipt_path.clone());
            let mut output = Vec::new();
            runtime
                .run_authority_diagnostics_with_writer(&cx, &mut output)
                .await
                .unwrap();
            let data = payload(&output);
            assert_eq!(data["tiers"][0]["retrieval"], "native_hnsw");
            assert!(
                data["components"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|component| component["role"] == "ann")
            );
            runtime.cli_input.format = OutputFormat::Table;
            let mut table = Vec::new();
            runtime
                .run_authority_diagnostics_with_writer(&cx, &mut table)
                .await
                .unwrap();
            let table = String::from_utf8(table).unwrap();
            assert!(table.contains("fast tier: 4/4 documents, 2 dimensions, native_hnsw"));
            assert!(table.contains("Component integrity: verified"));
            assert!(table.contains("Model availability and numerical execution: not checked"));
            if command == CliCommand::Doctor {
                assert!(table.contains("Retained source integrity: verified (4 documents)"));
            } else {
                assert!(table.contains("Retained source fields: not decoded"));
            }
        }
        assert_eq!((fixture.fast.calls(), fixture.quality.calls()), (0, 0));
        assert_eq!(file_bytes(&fixture.root_path), before);
    });
}
