//! Exercise native authority deletion over real published immutable components.

use std::collections::BTreeMap;
use std::io;

use frankensearch::native_ann::{
    NativeGenerationPublication, NativeGenerationTopology, publish_native_generation,
};
use frankensearch_index::native_hnsw::HnswParams;

use crate::config::DegradationOverrideMode;
use crate::output_schema::output_error_from;

use super::*;

fn deletion_runtime(fixture: &Fixture, name: &str, ids: &[&str]) -> FsfsRuntime {
    let mut runtime = fixture.runtime(None, "unused", 10);
    runtime.cli_input = CliInput {
        command: CliCommand::Delete,
        authority_receipt: Some(fixture.receipt_path.clone()),
        authority_output_receipt: Some(fixture.parent.path().join(format!("{name}.json"))),
        authority_work_dir: Some(fixture.parent.path().join(format!("{name}-work"))),
        authority_source_high: Some(9),
        delete_ids: ids.iter().map(|id| (*id).to_owned()).collect(),
        format: OutputFormat::Json,
        ..CliInput::default()
    };
    runtime.config.indexing.fast_model = "unavailable-fast".to_owned();
    runtime.config.indexing.quality_model = "unavailable-quality".to_owned();
    runtime.config.indexing.model_dir = fixture
        .parent
        .path()
        .join("no-models")
        .display()
        .to_string();
    runtime.config.storage.db_path = fixture
        .parent
        .path()
        .join("no-catalog")
        .display()
        .to_string();
    runtime
}

fn root_files(root: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    // Production activation and component names are direct children of the root.
    fs::read_dir(root)
        .unwrap()
        .map(|entry| {
            let path = entry.unwrap().path();
            (path.clone(), fs::read(path).unwrap())
        })
        .collect()
}

fn assert_old_components_unchanged(before: &BTreeMap<PathBuf, Vec<u8>>) {
    for (path, bytes) in before {
        if !matches!(
            path.file_name().and_then(|name| name.to_str()),
            Some("AUTHORITY" | "LOCK")
        ) {
            assert_eq!(fs::read(path).unwrap(), *bytes, "{}", path.display());
        }
    }
}

struct BrokenOutput;

impl io::Write for BrokenOutput {
    fn write(&mut self, _: &[u8]) -> io::Result<usize> {
        Err(io::Error::new(
            io::ErrorKind::BrokenPipe,
            "private-output-transport-detail",
        ))
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[test]
fn authority_delete_preserves_all_topologies_and_retained_readers_without_models() {
    run_test_with_cx(|cx| async move {
        for topology in [
            Topology::Fast,
            Topology::Quality,
            Topology::Full,
            Topology::Partial,
        ] {
            let fixture = Fixture::new(&cx, topology).await;
            let retained = fixture.receipt.open(&cx, IMAGE_BUDGET).unwrap();
            let old_source = retained.source_documents(&cx, IMAGE_BUDGET).unwrap();
            let receipt_bytes = fs::read(&fixture.receipt_path).unwrap();
            let before = root_files(&fixture.root_path);
            fs::rename(
                fixture.parent.path().join("work"),
                fixture.parent.path().join("moved-work"),
            )
            .unwrap();
            let runtime = deletion_runtime(&fixture, "deleted", &["garden", "garden", "absent"]);
            let mut output = Vec::new();
            runtime
                .run_authority_delete_with_writer(&cx, &mut output)
                .await
                .unwrap();
            let data = payload(&output);
            assert_eq!(data["deleted"], 1);
            assert_eq!(data["remaining"], 3);
            assert_eq!(data["publication"], "committed");
            assert_eq!(data["generation_changed"], true);
            assert_eq!(data["output_receipt_written"], true);
            assert_eq!(data["model_inference"], false);
            assert_eq!(data["topology"], fixture.receipt.topology_name());
            assert_eq!(data["topology_before"], fixture.receipt.topology_name());
            assert_eq!(
                data["source_checkpoint"],
                serde_json::json!({"low": 1, "high": 9})
            );
            let next = NativeGenerationReceipt::read(
                runtime.cli_input.authority_output_receipt.as_ref().unwrap(),
            )
            .unwrap();
            let reopened = next.open(&cx, IMAGE_BUDGET).unwrap();
            assert_eq!(next.identity, fixture.receipt.identity);
            assert_eq!(next.quality_identity, fixture.receipt.quality_identity);
            assert_eq!(next.quality_documents, fixture.receipt.quality_documents);
            assert_eq!(
                next.generation.sequence,
                fixture.receipt.generation.sequence + 1
            );
            assert_eq!(
                reopened.retrieval_configuration(),
                retained.retrieval_configuration()
            );
            assert_eq!(
                reopened.quality_retrieval_configuration(),
                retained.quality_retrieval_configuration()
            );
            let expected: Vec<_> = old_source
                .iter()
                .filter(|document| document.id != "garden")
                .collect();
            assert_eq!(
                serde_json::to_value(reopened.source_documents(&cx, IMAGE_BUDGET).unwrap())
                    .unwrap(),
                serde_json::to_value(expected).unwrap(),
            );
            assert!(
                reopened
                    .search_lexical_text(&cx, "flower", 10)
                    .await
                    .unwrap()
                    .is_empty()
            );
            assert_eq!(
                retained
                    .search_lexical_text(&cx, "flower", 10)
                    .await
                    .unwrap()[0]
                    .doc_id,
                "garden"
            );
            assert_eq!(
                serde_json::to_value(retained.source_documents(&cx, IMAGE_BUDGET).unwrap())
                    .unwrap(),
                serde_json::to_value(&old_source).unwrap(),
            );
            assert_eq!(fs::read(&fixture.receipt_path).unwrap(), receipt_bytes);
            assert_old_components_unchanged(&before);
            assert_eq!((fixture.fast.calls(), fixture.quality.calls()), (0, 0));
            assert!(!fixture.parent.path().join("no-catalog").exists());
            assert!(!fixture.parent.path().join("no-models").exists());
        }
    });
}

#[test]
fn authority_delete_partial_hnsw_counts_live_quality_rows_after_covered_deletion() {
    run_test_with_cx(|cx| async move {
        let mut fixture = Fixture::new(&cx, Topology::Partial).await;
        let previous = fixture.receipt.open(&cx, IMAGE_BUDGET).unwrap();
        let retrieval = NativeBuildRetrieval::Hnsw {
            params: HnswParams::default(),
            seed: 73,
        };
        let built = NativeIndexBuilder::new(
            fixture.parent.path().join("graph-work"),
            ArtifactGenerationIdentityV1::new(2, [2; 16]).unwrap(),
            fixture.fast.clone(),
        )
        .unwrap()
        .with_fast_storage(NativeBuildPrecision::F32, retrieval)
        .with_quality_embedder(fixture.quality.clone())
        .unwrap()
        .with_quality_storage(NativeBuildPrecision::F32, retrieval)
        .unwrap()
        .add_documents(documents("original"))
        .build_partial_quality_generation(
            &cx,
            CommitRange { low: 1, high: 6 },
            ["garden".to_owned(), "quality-leader".to_owned()],
            IMAGE_BUDGET,
        )
        .await
        .unwrap();
        fixture.receipt_path = fixture.parent.path().join("partial-graph.json");
        // This fixture's common publisher assumes one quality row. The shared
        // production publisher derives the actual two-row receipt from the images.
        let candidate = built
            .candidate(
                [0x73; 16],
                Some(previous.authority()),
                GenerationAuthorityActionV1::Activate,
                [0x73; 32],
            )
            .unwrap();
        let published = publish_native_generation(
            &cx,
            &NativeGenerationPublication {
                root: &fixture.root,
                root_path: &fixture.root_path,
                receipt_path: &fixture.receipt_path,
                built: &built,
                candidate: &candidate,
                root_id: ROOT_ID,
                expected: previous.retained_snapshot().authority_pair(),
                writer_id: [0x73; 16],
                attempt_id: [0x74; 16],
                idempotency_key: [0x75; 16],
                max_image_bytes: IMAGE_BUDGET,
                reconcile_unknown: true,
            },
        )
        .unwrap();
        fixture.receipt = published.receipt;
        let retained = fixture.receipt.open(&cx, IMAGE_BUDGET).unwrap();
        fixture.fast.reset();
        fixture.quality.reset();
        let runtime = deletion_runtime(&fixture, "covered-deleted", &["garden"]);
        let mut output = Vec::new();
        runtime
            .run_authority_delete_with_writer(&cx, &mut output)
            .await
            .unwrap();
        let next = NativeGenerationReceipt::read(
            runtime.cli_input.authority_output_receipt.as_ref().unwrap(),
        )
        .unwrap();
        let reopened = next.open(&cx, IMAGE_BUDGET).unwrap();
        assert_eq!(next.quality_documents, Some(1));
        assert_eq!(
            reopened.partial_quality_document_ids(&cx).unwrap(),
            ["quality-leader"]
        );
        assert_eq!(reopened.retrieval_configuration(), retrieval);
        assert_eq!(reopened.quality_retrieval_configuration(), Some(retrieval));
        assert_eq!(
            reopened.metadata().vector_artifacts[1].vector_count,
            2,
            "the removed quality vector remains a physical tombstone"
        );
        assert_eq!(payload(&output)["quality_documents"], 1);
        assert_eq!(
            retained.source_documents(&cx, IMAGE_BUDGET).unwrap().len(),
            4
        );
        assert_eq!(retained.partial_quality_document_ids(&cx).unwrap().len(), 2);
        assert_eq!((fixture.fast.calls(), fixture.quality.calls()), (0, 0));
    });
}

#[test]
fn authority_delete_coverage_transitions_are_explicit_and_truthful() {
    run_test_with_cx(|cx| async move {
        for (ids, topology) in [
            (vec!["quality-leader"], NativeGenerationTopology::FastOnly),
            (
                vec!["fast-leader", "ordinary", "garden"],
                NativeGenerationTopology::FullProgressive,
            ),
            (
                vec!["fast-leader", "ordinary", "garden", "quality-leader"],
                NativeGenerationTopology::FastOnly,
            ),
        ] {
            let fixture = Fixture::new(&cx, Topology::Partial).await;
            let mut runtime = deletion_runtime(&fixture, "transition", &ids);
            let before = root_files(&fixture.root_path);
            let mut output = Vec::new();
            let error = runtime
                .run_authority_delete_with_writer(&cx, &mut output)
                .await
                .unwrap_err();
            assert!(matches!(
                error,
                SearchError::InvalidConfig { field, .. } if field == "delete.authority_coverage"
            ));
            assert!(output.is_empty());
            assert_eq!(root_files(&fixture.root_path), before);
            assert!(
                !runtime
                    .cli_input
                    .authority_work_dir
                    .as_ref()
                    .unwrap()
                    .exists()
            );
            assert!(
                !runtime
                    .cli_input
                    .authority_output_receipt
                    .as_ref()
                    .unwrap()
                    .exists()
            );
            runtime.cli_input.authority_allow_coverage_transition = true;
            runtime
                .run_authority_delete_with_writer(&cx, &mut output)
                .await
                .unwrap();
            let next = NativeGenerationReceipt::read(
                runtime.cli_input.authority_output_receipt.as_ref().unwrap(),
            )
            .unwrap();
            assert_eq!(next.topology(), topology);
            assert_eq!(next.open(&cx, IMAGE_BUDGET).unwrap().topology(), topology);
            assert_eq!(next.documents, 4 - u64::try_from(ids.len()).unwrap());
            assert_eq!(next.quality_documents, None);
            assert_eq!(
                next.quality_identity.is_some(),
                topology == NativeGenerationTopology::FullProgressive
            );
            assert_eq!((fixture.fast.calls(), fixture.quality.calls()), (0, 0));
        }
    });
}

#[test]
fn authority_delete_prefix_duplicate_and_noop_selectors_use_literal_retained_ids() {
    run_test_with_cx(|cx| async move {
        let fixture = Fixture::with_documents(
            &cx,
            Topology::Fast,
            vec![
                IndexableDocument::new("src/one.rs", "retained first"),
                IndexableDocument::new("src/two.rs", "retained second"),
                IndexableDocument::new("src-old/keep.rs", "retained neighbor"),
                IndexableDocument::new("/opaque/source", "retained opaque"),
            ],
        )
        .await;
        let before = root_files(&fixture.root_path);
        let missing = deletion_runtime(&fixture, "missing", &["src/"]);
        let mut output = Vec::new();
        missing
            .run_authority_delete_with_writer(&cx, &mut output)
            .await
            .unwrap();
        let unchanged = payload(&output);
        assert_eq!(unchanged["deleted"], 0);
        assert_eq!(unchanged["publication"], "unchanged");
        assert_eq!(unchanged["generation_changed"], false);
        assert_eq!(unchanged["output_receipt_written"], false);
        assert_eq!(
            unchanged["source_checkpoint"],
            serde_json::json!({"low": 1, "high": 5})
        );
        assert!(
            !missing
                .cli_input
                .authority_work_dir
                .as_ref()
                .unwrap()
                .exists()
        );
        assert!(
            !missing
                .cli_input
                .authority_output_receipt
                .as_ref()
                .unwrap()
                .exists()
        );
        assert_eq!(root_files(&fixture.root_path), before);
        let mut prefix = deletion_runtime(&fixture, "prefix", &["src/", "src/one", "src/"]);
        prefix.cli_input.delete_prefix = true;
        output.clear();
        prefix
            .run_authority_delete_with_writer(&cx, &mut output)
            .await
            .unwrap();
        assert_eq!(payload(&output)["deleted"], 2);
        assert_eq!(payload(&output)["remaining"], 2);
        let next = NativeGenerationReceipt::read(
            prefix.cli_input.authority_output_receipt.as_ref().unwrap(),
        )
        .unwrap();
        let mut survivors: Vec<_> = next
            .open(&cx, IMAGE_BUDGET)
            .unwrap()
            .source_documents(&cx, IMAGE_BUDGET)
            .unwrap()
            .into_iter()
            .map(|document| document.id)
            .collect();
        survivors.sort_unstable();
        assert_eq!(survivors, ["/opaque/source", "src-old/keep.rs"]);
        assert_eq!((fixture.fast.calls(), fixture.quality.calls()), (0, 0));
    });
}

#[test]
fn authority_delete_preflight_cancel_and_stale_receipts_leave_selection_intact() {
    run_test_with_cx(|cx| async move {
        let fixture = Fixture::new(&cx, Topology::Full).await;
        let before = root_files(&fixture.root_path);
        let occupied = fixture.parent.path().join("occupied");
        fs::create_dir(&occupied).unwrap();
        fs::write(occupied.join("keep"), b"existing work survives").unwrap();
        for case in [
            "source-high",
            "source-budget",
            "image-budget",
            "existing-receipt",
            "existing-work",
            "root-work",
            "root-receipt",
            "same-destination",
            "empty-work",
            "history",
            "empty-id",
            "nul-id",
            "coverage",
            "paused",
        ] {
            let mut runtime = deletion_runtime(&fixture, case, &["garden"]);
            match case {
                "source-high" => runtime.cli_input.authority_source_high = Some(4),
                "source-budget" => runtime.cli_input.authority_max_source_bytes = Some(1),
                "image-budget" => runtime.cli_input.authority_max_image_bytes = Some(1),
                "existing-receipt" => {
                    runtime.cli_input.authority_output_receipt = Some(fixture.receipt_path.clone());
                }
                "existing-work" => runtime.cli_input.authority_work_dir = Some(occupied.clone()),
                "root-work" => {
                    runtime.cli_input.authority_work_dir = Some(fixture.root_path.join("new-work"));
                }
                "root-receipt" => {
                    runtime.cli_input.authority_output_receipt =
                        Some(fixture.root_path.join("new-selection.json"));
                }
                "same-destination" => {
                    runtime.cli_input.authority_output_receipt =
                        runtime.cli_input.authority_work_dir.clone();
                }
                "empty-work" => runtime.cli_input.authority_work_dir = Some(PathBuf::new()),
                "history" => {
                    runtime.cli_input.authority_current_receipt =
                        Some(fixture.receipt_path.clone());
                }
                "empty-id" => runtime.cli_input.delete_ids = vec![String::new()],
                "nul-id" => runtime.cli_input.delete_ids = vec!["garden\0suffix".to_owned()],
                "coverage" => runtime.cli_input.authority_allow_coverage_transition = true,
                "paused" => {
                    runtime.config.pressure.degradation_override =
                        DegradationOverrideMode::ForcePaused;
                }
                _ => unreachable!(),
            }
            let work = runtime.cli_input.authority_work_dir.as_ref().unwrap();
            let receipt = runtime.cli_input.authority_output_receipt.as_ref().unwrap();
            let work_existed = work.exists();
            let receipt_before = fs::read(receipt).ok();
            let mut output = Vec::new();
            let error = runtime
                .run_authority_delete_with_writer(&cx, &mut output)
                .await
                .unwrap_err();
            assert!(output.is_empty(), "{case}");
            assert!(
                output_error_from(&error).authority_publication.is_none(),
                "{case}"
            );
            assert_eq!(root_files(&fixture.root_path), before, "{case}");
            assert_eq!(work.exists(), work_existed, "{case}");
            assert_eq!(fs::read(receipt).ok(), receipt_before, "{case}");
            assert_eq!(
                fs::read(occupied.join("keep")).unwrap(),
                b"existing work survives"
            );
        }
        let cancelled = deletion_runtime(&fixture, "cancelled", &["garden"]);
        let mut cancelled_output = Vec::new();
        cx.set_cancel_requested(true);
        let error = cancelled
            .run_authority_delete_with_writer(&cx, &mut cancelled_output)
            .await;
        cx.set_cancel_requested(false);
        assert!(matches!(error, Err(SearchError::Cancelled { .. })));
        assert!(cancelled_output.is_empty());
        assert_eq!(root_files(&fixture.root_path), before);
        assert!(
            !cancelled
                .cli_input
                .authority_work_dir
                .as_ref()
                .unwrap()
                .exists()
        );
        assert!(
            !cancelled
                .cli_input
                .authority_output_receipt
                .as_ref()
                .unwrap()
                .exists()
        );

        let winner = deletion_runtime(&fixture, "winner", &["garden"]);
        let mut winner_output = Vec::new();
        winner
            .run_authority_delete_with_writer(&cx, &mut winner_output)
            .await
            .unwrap();
        let selected = root_files(&fixture.root_path);
        let stale = deletion_runtime(&fixture, "stale", &["ordinary"]);
        let mut stale_output = Vec::new();
        let error = stale
            .run_authority_delete_with_writer(&cx, &mut stale_output)
            .await
            .unwrap_err();
        assert!(stale_output.is_empty());
        assert!(output_error_from(&error).authority_publication.is_none());
        assert!(
            !stale
                .cli_input
                .authority_work_dir
                .as_ref()
                .unwrap()
                .exists()
        );
        assert!(
            !stale
                .cli_input
                .authority_output_receipt
                .as_ref()
                .unwrap()
                .exists()
        );
        assert_eq!(root_files(&fixture.root_path), selected);
        assert_eq!((fixture.fast.calls(), fixture.quality.calls()), (0, 0));
    });
}

#[test]
fn authority_delete_broken_output_preserves_committed_publication_and_reopenable_receipt() {
    run_test_with_cx(|cx| async move {
        let fixture = Fixture::new(&cx, Topology::Quality).await;
        let runtime = deletion_runtime(&fixture, "committed", &["garden"]);
        let error = runtime
            .run_authority_delete_with_writer(&cx, &mut BrokenOutput)
            .await
            .unwrap_err();
        let output = output_error_from(&error);
        let publication = output
            .authority_publication
            .as_ref()
            .expect("commit knowledge");
        assert_eq!(publication["publication"], "committed");
        assert_eq!(publication["serving"], "activated");
        assert_eq!(publication["reason"], "result_delivery_failed");
        let path = runtime.cli_input.authority_output_receipt.as_ref().unwrap();
        assert_eq!(publication["receipt"], serde_json::json!(path));
        let next = NativeGenerationReceipt::read(path).unwrap();
        assert_eq!(
            publication["generation"],
            serde_json::json!(next.generation)
        );
        assert_eq!(publication["authority_sha256"].as_str().unwrap().len(), 64);
        assert_eq!(
            next.open(&cx, IMAGE_BUDGET)
                .unwrap()
                .metadata()
                .total_documents,
            3
        );
        assert!(
            fixture.receipt.open(&cx, IMAGE_BUDGET).is_err(),
            "an old receipt cannot apply the mutation twice"
        );
        assert!(
            !serde_json::to_string(&output)
                .unwrap()
                .contains("private-output-transport-detail")
        );
        assert_eq!((fixture.fast.calls(), fixture.quality.calls()), (0, 0));
    });
}

#[test]
fn authority_delete_unchanged_delivery_failure_does_not_claim_a_publication() {
    run_test_with_cx(|cx| async move {
        let fixture = Fixture::new(&cx, Topology::Fast).await;
        let before = root_files(&fixture.root_path);
        let runtime = deletion_runtime(&fixture, "not-published", &["absent"]);
        let error = runtime
            .run_authority_delete_with_writer(&cx, &mut BrokenOutput)
            .await
            .unwrap_err();
        assert!(output_error_from(&error).authority_publication.is_none());
        assert!(
            !runtime
                .cli_input
                .authority_work_dir
                .as_ref()
                .unwrap()
                .exists()
        );
        assert!(
            !runtime
                .cli_input
                .authority_output_receipt
                .as_ref()
                .unwrap()
                .exists()
        );
        assert_eq!(root_files(&fixture.root_path), before);
        assert_eq!(
            fixture
                .receipt
                .open(&cx, IMAGE_BUDGET)
                .unwrap()
                .metadata()
                .total_documents,
            4
        );
        assert_eq!((fixture.fast.calls(), fixture.quality.calls()), (0, 0));
    });
}

#[test]
fn authority_delete_stale_publication_retains_typed_failure_and_durable_recovery_receipt() {
    run_test_with_cx(|cx| async move {
        let fixture = Fixture::new(&cx, Topology::Fast).await;
        let retained = fixture.receipt.open(&cx, IMAGE_BUDGET).unwrap();
        let built = retained
            .begin_deletion(
                &cx,
                fixture.parent.path().join("loser-work"),
                ArtifactGenerationIdentityV1::new(2, [0x76; 16]).unwrap(),
                IMAGE_BUDGET,
            )
            .unwrap()
            .delete_document("ordinary")
            .build(&cx, CommitRange { low: 1, high: 9 }, IMAGE_BUDGET)
            .await
            .unwrap();
        let candidate = built
            .candidate(
                [0x77; 16],
                Some(retained.authority()),
                GenerationAuthorityActionV1::Activate,
                [0x78; 32],
            )
            .unwrap();
        let winner = deletion_runtime(&fixture, "race-winner", &["garden"]);
        let mut winner_output = Vec::new();
        winner
            .run_authority_delete_with_writer(&cx, &mut winner_output)
            .await
            .unwrap();
        let selected = root_files(&fixture.root_path);
        let authority = fs::read(fixture.root_path.join("AUTHORITY")).unwrap();
        let lock = fs::read(fixture.root_path.join("LOCK")).unwrap();
        let receipt_path = fixture.parent.path().join("loser.json");
        // Preparing this original expected pair does not reserve the head. The
        // durable attempt is saved before the publisher observes the winner.
        let failure = match publish_native_generation(
            &cx,
            &NativeGenerationPublication {
                root: &fixture.root,
                root_path: &fixture.root_path,
                receipt_path: &receipt_path,
                built: &built,
                candidate: &candidate,
                root_id: ROOT_ID,
                expected: retained.retained_snapshot().authority_pair(),
                writer_id: [0x79; 16],
                attempt_id: [0x7a; 16],
                idempotency_key: [0x7b; 16],
                max_image_bytes: IMAGE_BUDGET,
                reconcile_unknown: true,
            },
        ) {
            Ok(_) => panic!("a stale expected authority pair cannot replace the winner"),
            Err(error) => error,
        };
        assert_eq!(failure.publication(), "not_committed");
        assert_eq!(failure.serving(), "not_activated");
        assert_eq!(failure.recovery_receipt(), Some(receipt_path.as_path()));
        let report = failure.report();
        let error = SearchError::SubsystemError {
            subsystem: "fsfs_authority_publication",
            source: Box::new(failure),
        };
        let public = output_error_from(&error);
        let publication = public
            .authority_publication
            .expect("native publication outcome");
        assert_eq!(publication, report);
        assert_eq!(publication["publication"], "not_committed");
        assert_eq!(publication["serving"], "not_activated");
        assert_eq!(publication["receipt"], serde_json::json!(receipt_path));
        let losing = NativeGenerationReceipt::read(&receipt_path).unwrap();
        assert!(losing.open(&cx, IMAGE_BUDGET).is_err());
        assert_eq!(
            fs::read(fixture.root_path.join("AUTHORITY")).unwrap(),
            authority
        );
        assert_eq!(fs::read(fixture.root_path.join("LOCK")).unwrap(), lock);
        assert_old_components_unchanged(&selected);
        let winning = NativeGenerationReceipt::read(
            winner.cli_input.authority_output_receipt.as_ref().unwrap(),
        )
        .unwrap();
        let surviving = winning
            .open(&cx, IMAGE_BUDGET)
            .unwrap()
            .source_documents(&cx, IMAGE_BUDGET)
            .unwrap();
        assert_eq!(surviving.len(), 3);
        assert!(surviving.iter().any(|document| document.id == "ordinary"));
        assert!(!surviving.iter().any(|document| document.id == "garden"));
        assert_eq!(
            retained.source_documents(&cx, IMAGE_BUDGET).unwrap().len(),
            4
        );
        assert_eq!((fixture.fast.calls(), fixture.quality.calls()), (0, 0));
    });
}
