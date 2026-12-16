//! Reconcile saved publication permits and repair damaged derived images while
//! preserving immutable evidence, exact authority and retained readers.

use std::collections::BTreeMap;
use std::io;
use std::os::unix::fs::PermissionsExt as _;
use std::sync::atomic::AtomicBool;

use frankensearch_core::generation::{
    ActivationManifest, GenerationComponentRole, SourceCheckpointV1,
};
use frankensearch_index::generation_root::generation_reader::component_object_name_v1;
use frankensearch_index::native_hnsw::HnswParams;
use frankensearch_index::vector_cohort::{ExactVectorCohortV1, VectorCohortCoverage};
use frankensearch_index::{Quantization, ValidatedFsviBytes};

use crate::config::DegradationOverrideMode;
use crate::output_schema::output_error_from;

use super::*;

fn recovery_runtime(fixture: &Fixture, receipt: &Path) -> FsfsRuntime {
    let mut runtime = fixture.runtime(None, "unused", 10);
    runtime.cli_input = CliInput {
        command: CliCommand::Recover,
        authority_receipt: Some(receipt.to_path_buf()),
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
    // The qualified root's fixed anchors and native immutable objects are flat.
    fs::read_dir(root)
        .unwrap()
        .map(|entry| {
            let path = entry.unwrap().path();
            (path.clone(), fs::read(path).unwrap())
        })
        .collect()
}

fn assert_model_free(fixture: &Fixture) {
    assert_eq!((fixture.fast.calls(), fixture.quality.calls()), (0, 0));
    assert!(!fixture.parent.path().join("no-models").exists());
    assert!(!fixture.parent.path().join("no-catalog").exists());
}

fn assert_exact_attempt(data: &serde_json::Value, receipt: &NativeGenerationReceipt) {
    let permit = receipt.recovery_attempt().unwrap();
    assert_eq!(data["authority"], serde_json::json!(receipt.authority));
    assert_eq!(data["root_id"], serde_json::json!(receipt.root_id));
    assert_eq!(
        data["attempt"]["writer_id"],
        serde_json::json!(permit.writer_id)
    );
    assert_eq!(
        data["attempt"]["attempt_id"],
        serde_json::json!(permit.attempt_id)
    );
    assert_eq!(
        data["attempt"]["candidate"],
        serde_json::json!(permit.candidate.canonical_bytes().as_slice())
    );
    assert_eq!(
        data["attempt"]["idempotency_key"],
        serde_json::json!(permit.idempotency_key)
    );
    assert_eq!(
        data["attempt"]["expected_first"],
        serde_json::json!(
            permit
                .expected
                .first
                .map(|slot| slot.authority.canonical_bytes().to_vec())
        )
    );
    assert_eq!(
        data["attempt"]["expected_second"],
        serde_json::json!(
            permit
                .expected
                .second
                .map(|slot| slot.authority.canonical_bytes().to_vec())
        )
    );
}

async fn prepare_without_publishing(cx: &Cx, fixture: &Fixture) -> NativeGenerationReceipt {
    let previous = fixture.receipt.open(cx, IMAGE_BUDGET).unwrap();
    let built = build(
        cx,
        &fixture.parent.path().join("prepared-work"),
        Topology::Fast,
        2,
        (&fixture.fast, &fixture.quality),
        documents("never-published"),
    )
    .await;
    let candidate = built
        .candidate(
            [0x72; 16],
            Some(previous.authority()),
            GenerationAuthorityActionV1::Activate,
            [0x72; 32],
        )
        .unwrap();
    built.validate_candidate(cx, &candidate).unwrap();
    // Fully staged objects do not establish that the authority write occurred.
    for (role, receipt) in candidate.manifest().components().iter() {
        fixture
            .root
            .stage_immutable_file(
                &component_object_path_v1(role, receipt.sha256).unwrap(),
                &built.component_bytes(role).unwrap(),
            )
            .unwrap();
    }
    fixture
        .root
        .stage_immutable_file(
            &activation_manifest_path_v1(candidate.authority().object_id).unwrap(),
            candidate.manifest_bytes(),
        )
        .unwrap();
    let publisher =
        GenerationPublisherV1::new(&fixture.root, ROOT_ID, [0x72; 16], PROFILE).unwrap();
    let permit = publisher
        .prepare_attempt(
            &candidate,
            previous.retained_snapshot().authority_pair(),
            [0x73; 16],
            [0x74; 16],
        )
        .unwrap();
    let receipt = NativeGenerationReceipt {
        authority: candidate.authority().canonical_bytes().to_vec(),
        generation: built.binding().generation(),
        identity: built.binding().frozen_identity().clone(),
        documents: built.metadata().total_documents,
        attempt: Some(NativeGenerationSavedAttempt::from_permit(&permit, false)),
        ..fixture.receipt.clone()
    };
    receipt
        .write_new(&fixture.parent.path().join("prepared.json"))
        .unwrap();
    fixture.fast.reset();
    fixture.quality.reset();
    receipt
}

async fn publish_successor(cx: &Cx, fixture: &Fixture) -> NativeGenerationReceipt {
    let previous = fixture.receipt.open(cx, IMAGE_BUDGET).unwrap();
    let built = build(
        cx,
        &fixture.parent.path().join("successor-work"),
        Topology::Fast,
        2,
        (&fixture.fast, &fixture.quality),
        documents("successor"),
    )
    .await;
    let receipt = publish(
        cx,
        &fixture.root,
        &fixture.root_path,
        &fixture.parent.path().join("successor.json"),
        &built,
        Topology::Fast,
        Some(&previous),
        0x75,
    );
    fixture.fast.reset();
    fixture.quality.reset();
    receipt
}

struct BrokenOutput;

impl io::Write for BrokenOutput {
    fn write(&mut self, _: &[u8]) -> io::Result<usize> {
        Err(io::Error::new(
            io::ErrorKind::BrokenPipe,
            "private-recovery-output-transport-detail",
        ))
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn assert_failed_delivery(
    cx: &Cx,
    fixture: &Fixture,
    path: &Path,
    receipt: &NativeGenerationReceipt,
    states: (&str, &str, &str),
) -> serde_json::Value {
    let before = root_files(&fixture.root_path);
    let bytes = fs::read(path).unwrap();
    let error = recovery_runtime(fixture, path)
        .run_authority_recover_with_writer(cx, &mut BrokenOutput)
        .unwrap_err();
    let rendered = output_error_from(&error);
    let knowledge = rendered.authority_publication.as_ref().unwrap();
    assert_eq!(knowledge["publication"], states.0);
    assert_eq!(knowledge["reconciliation"], states.1);
    assert_eq!(knowledge["serving"], states.2);
    assert_eq!(knowledge["reason"], "result_delivery_failed");
    assert_eq!(knowledge["receipt"], serde_json::json!(path));
    assert_exact_attempt(knowledge, receipt);
    assert!(
        !serde_json::to_string(&rendered)
            .unwrap()
            .contains("private-recovery-output-transport-detail")
    );
    assert_eq!(root_files(&fixture.root_path), before);
    assert_eq!(fs::read(path).unwrap(), bytes);
    knowledge.clone()
}

#[test]
fn authority_recovery_admits_the_exact_committed_generation_without_models() {
    run_test_with_cx(|cx| async move {
        for topology in [
            Topology::Fast,
            Topology::Quality,
            Topology::Full,
            Topology::Partial,
        ] {
            let fixture = Fixture::new(&cx, topology).await;
            let original = fixture.receipt.open(&cx, IMAGE_BUDGET).unwrap();
            let source = original.source_documents(&cx, IMAGE_BUDGET).unwrap();
            let receipt_bytes = fs::read(&fixture.receipt_path).unwrap();
            let before = root_files(&fixture.root_path);
            fs::rename(
                fixture.parent.path().join("work"),
                fixture.parent.path().join("retired-work"),
            )
            .unwrap();
            let runtime = recovery_runtime(&fixture, &fixture.receipt_path);
            // Reconciliation is repeatable and must not create a new attempt.
            for _ in 0..2 {
                let mut output = Vec::new();
                runtime
                    .run_authority_recover_with_writer(&cx, &mut output)
                    .unwrap();
                let data = payload(&output);
                assert_eq!(data["publication"], "committed");
                assert_eq!(data["reconciliation"], "committed");
                assert_eq!(data["serving"], "activated");
                assert_eq!(data["generation_changed"], false);
                assert_eq!(data["model_inference"], false);
                assert_exact_attempt(&data, &fixture.receipt);
                assert_eq!(root_files(&fixture.root_path), before);
                assert_eq!(fs::read(&fixture.receipt_path).unwrap(), receipt_bytes);
            }
            let reopened = NativeGenerationReceipt::read(&fixture.receipt_path)
                .unwrap()
                .open(&cx, IMAGE_BUDGET)
                .unwrap();
            assert_eq!(reopened.authority(), original.authority());
            assert_eq!(reopened.topology(), original.topology());
            assert_eq!(
                serde_json::to_value(reopened.source_documents(&cx, IMAGE_BUDGET).unwrap())
                    .unwrap(),
                serde_json::to_value(source).unwrap()
            );
            assert_model_free(&fixture);
        }
    });
}

#[test]
fn authority_recovery_reports_a_committed_predecessor_without_activating_the_successor() {
    run_test_with_cx(|cx| async move {
        let fixture = Fixture::new(&cx, Topology::Fast).await;
        let retained = fixture.receipt.open(&cx, IMAGE_BUDGET).unwrap();
        let successor = publish_successor(&cx, &fixture).await;
        let before = root_files(&fixture.root_path);
        let original_bytes = fs::read(&fixture.receipt_path).unwrap();
        let successor_path = fixture.parent.path().join("successor.json");
        let successor_bytes = fs::read(&successor_path).unwrap();
        let mut runtime = recovery_runtime(&fixture, &fixture.receipt_path);
        // A superseded attempt is resolved from the slots; neither generation
        // may be opened through this insufficient component-admission budget.
        runtime.cli_input.authority_max_image_bytes = Some(1);
        let mut output = Vec::new();
        runtime
            .run_authority_recover_with_writer(&cx, &mut output)
            .unwrap();
        let data = payload(&output);
        assert_eq!(data["publication"], "committed");
        assert_eq!(data["reconciliation"], "committed_then_superseded");
        assert_eq!(data["serving"], "superseded");
        assert_exact_attempt(&data, &fixture.receipt);
        assert_eq!(
            data["current_authority"],
            serde_json::json!(successor.authority)
        );
        assert_eq!(root_files(&fixture.root_path), before);
        assert_eq!(fs::read(&fixture.receipt_path).unwrap(), original_bytes);
        assert_eq!(fs::read(&successor_path).unwrap(), successor_bytes);
        assert!(fixture.receipt.open(&cx, IMAGE_BUDGET).is_err());
        let current = successor.open(&cx, IMAGE_BUDGET).unwrap();
        assert_eq!(current.authority(), successor.authority().unwrap());
        for document in retained.source_documents(&cx, IMAGE_BUDGET).unwrap() {
            assert_eq!(document.metadata["version"], "original");
        }
        for document in current.source_documents(&cx, IMAGE_BUDGET).unwrap() {
            assert_eq!(document.metadata["version"], "successor");
        }
        assert_model_free(&fixture);
    });
}

#[test]
fn authority_recovery_proves_a_prepared_attempt_did_not_commit_without_publishing_it() {
    run_test_with_cx(|cx| async move {
        let fixture = Fixture::new(&cx, Topology::Fast).await;
        let prepared = prepare_without_publishing(&cx, &fixture).await;
        let path = fixture.parent.path().join("prepared.json");
        let receipt_bytes = fs::read(&path).unwrap();
        let before = root_files(&fixture.root_path);
        let mut runtime = recovery_runtime(&fixture, &path);
        runtime.cli_input.authority_max_image_bytes = Some(1);
        let mut output = Vec::new();
        runtime
            .run_authority_recover_with_writer(&cx, &mut output)
            .unwrap();
        let data = payload(&output);
        assert_eq!(data["publication"], "not_committed");
        assert_eq!(data["reconciliation"], "not_committed");
        assert_eq!(data["serving"], "not_activated");
        assert_exact_attempt(&data, &prepared);
        assert_eq!(root_files(&fixture.root_path), before);
        assert_eq!(fs::read(&path).unwrap(), receipt_bytes);
        assert!(prepared.open(&cx, IMAGE_BUDGET).is_err());
        assert_eq!(
            fixture.receipt.open(&cx, IMAGE_BUDGET).unwrap().authority(),
            fixture.receipt.authority().unwrap()
        );
        assert_model_free(&fixture);
    });
}

#[test]
fn authority_recovery_preserves_commit_knowledge_when_reader_admission_is_refused() {
    run_test_with_cx(|cx| async move {
        let fixture = Fixture::new(&cx, Topology::Partial).await;
        let selected = fixture.receipt.open(&cx, IMAGE_BUDGET).unwrap();
        let receipt_bytes = fs::read(&fixture.receipt_path).unwrap();
        for corrupt in [false, true] {
            let mut runtime = recovery_runtime(&fixture, &fixture.receipt_path);
            if corrupt {
                let vector = selected
                    .retained_snapshot()
                    .manifest()
                    .components()
                    .iter()
                    .find(|(role, _)| *role == GenerationComponentRole::Vector)
                    .unwrap()
                    .1;
                let path = fixture.root_path.join(component_object_name_v1(
                    GenerationComponentRole::Vector,
                    vector.sha256,
                ));
                let mut bytes = fs::read(&path).unwrap();
                *bytes.last_mut().unwrap() ^= 1;
                fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).unwrap();
                fs::write(&path, bytes).unwrap();
                fs::set_permissions(&path, fs::Permissions::from_mode(0o400)).unwrap();
            } else {
                runtime.cli_input.authority_max_image_bytes = Some(1);
            }
            let before = root_files(&fixture.root_path);
            let mut output = Vec::new();
            let error = runtime
                .run_authority_recover_with_writer(&cx, &mut output)
                .unwrap_err();
            assert!(output.is_empty());
            let rendered = output_error_from(&error);
            let knowledge = rendered.authority_publication.as_ref().unwrap();
            assert_eq!(knowledge["publication"], "committed");
            assert_eq!(knowledge["reconciliation"], "committed");
            assert_eq!(knowledge["serving"], "not_activated");
            assert_eq!(
                knowledge["reason"],
                "snapshot_activation_deferred_or_refused"
            );
            assert_eq!(
                knowledge["receipt"],
                serde_json::json!(fixture.receipt_path)
            );
            assert_exact_attempt(knowledge, &fixture.receipt);
            assert_eq!(root_files(&fixture.root_path), before);
            assert_eq!(fs::read(&fixture.receipt_path).unwrap(), receipt_bytes);
        }
        assert_model_free(&fixture);
    });
}

#[test]
fn authority_recovery_refuses_precancellation_and_invalid_attempts_without_mutation() {
    run_test_with_cx(|cx| async move {
        let fixture = Fixture::new(&cx, Topology::Fast).await;
        let before = root_files(&fixture.root_path);
        let original_bytes = fs::read(&fixture.receipt_path).unwrap();
        let runtime = recovery_runtime(&fixture, &fixture.receipt_path);
        let mut output = Vec::new();
        cx.set_cancel_requested(true);
        let error = runtime.run_authority_recover_with_writer(&cx, &mut output);
        cx.set_cancel_requested(false);
        assert!(matches!(error, Err(SearchError::Cancelled { .. })));
        assert!(output.is_empty());
        let mut paused = recovery_runtime(&fixture, &fixture.receipt_path);
        paused.config.pressure.degradation_override = DegradationOverrideMode::ForcePaused;
        assert!(
            paused
                .run_authority_recover_with_writer(&cx, &mut output)
                .is_err()
        );
        assert!(output.is_empty());
        assert_eq!(root_files(&fixture.root_path), before);
        for case in ["selection-only", "reserved-attempt", "external-floor"] {
            let mut receipt = fixture.receipt.clone();
            match case {
                "selection-only" => {
                    receipt.schema = NativeGenerationReceipt::SELECTION_ONLY_SCHEMA.to_owned();
                    receipt.attempt = None;
                    receipt.validate().unwrap();
                }
                "reserved-attempt" => receipt.attempt.as_mut().unwrap().attempt_id = [0; 16],
                "external-floor" => receipt.attempt.as_mut().unwrap().requires_floor = true,
                _ => unreachable!(),
            }
            let path = fixture.parent.path().join(format!("{case}.json"));
            let bytes = serde_json::to_vec(&receipt).unwrap();
            fs::write(&path, &bytes).unwrap();
            let rejected = recovery_runtime(&fixture, &path);
            assert!(
                rejected
                    .run_authority_recover_with_writer(&cx, &mut output)
                    .is_err(),
                "{case}"
            );
            assert!(output.is_empty(), "{case}");
            assert_eq!(root_files(&fixture.root_path), before, "{case}");
            assert_eq!(fs::read(&path).unwrap(), bytes, "{case}");
        }
        assert_eq!(fs::read(&fixture.receipt_path).unwrap(), original_bytes);
        assert_model_free(&fixture);
    });
}

#[test]
fn authority_recovery_delivery_failure_preserves_each_proven_outcome_without_transport_details() {
    run_test_with_cx(|cx| async move {
        let fixture = Fixture::new(&cx, Topology::Fast).await;
        let prepared = prepare_without_publishing(&cx, &fixture).await;
        assert_failed_delivery(
            &cx,
            &fixture,
            &fixture.receipt_path,
            &fixture.receipt,
            ("committed", "committed", "activated"),
        );
        assert_failed_delivery(
            &cx,
            &fixture,
            &fixture.parent.path().join("prepared.json"),
            &prepared,
            ("not_committed", "not_committed", "not_activated"),
        );
        let successor = publish_successor(&cx, &fixture).await;
        let knowledge = assert_failed_delivery(
            &cx,
            &fixture,
            &fixture.receipt_path,
            &fixture.receipt,
            ("committed", "committed_then_superseded", "superseded"),
        );
        assert_eq!(
            knowledge["current_authority"],
            serde_json::json!(successor.authority)
        );
        assert_model_free(&fixture);
    });
}

fn repair_runtime(fixture: &Fixture, label: &str) -> FsfsRuntime {
    let mut runtime = recovery_runtime(fixture, &fixture.receipt_path);
    runtime.cli_input = CliInput {
        command: CliCommand::Repair,
        authority_receipt: Some(fixture.receipt_path.clone()),
        authority_work_dir: Some(fixture.parent.path().join(format!("{label}-work"))),
        authority_output_receipt: Some(fixture.parent.path().join(format!("{label}.json"))),
        authority_repair_retrieval: Some("hnsw".to_owned()),
        authority_repair_hnsw_seed: Some(137),
        format: OutputFormat::Json,
        ..CliInput::default()
    };
    runtime.config.discovery.roots = vec![
        fixture
            .parent
            .path()
            .join("missing-original-source")
            .display()
            .to_string(),
    ];
    runtime
}

async fn repair_fixture(cx: &Cx, topology: Topology, precision: NativeBuildPrecision) -> Fixture {
    let mut fixture = Fixture::new(cx, topology).await;
    let previous = fixture.receipt.open(cx, IMAGE_BUDGET).unwrap();
    let primary: Arc<dyn Embedder> = if matches!(topology, Topology::Quality) {
        fixture.quality.clone()
    } else {
        fixture.fast.clone()
    };
    let retrieval = NativeBuildRetrieval::Hnsw {
        params: HnswParams::default(),
        seed: 97,
    };
    let mut builder = NativeIndexBuilder::new(
        fixture.parent.path().join("repair-original-work"),
        ArtifactGenerationIdentityV1::new(2, [2; 16]).unwrap(),
        primary,
    )
    .unwrap()
    .with_fast_storage(precision, retrieval)
    .add_documents(documents("original"));
    if matches!(topology, Topology::Full | Topology::Partial) {
        builder = builder
            .with_quality_embedder(fixture.quality.clone())
            .unwrap()
            .with_quality_storage(precision, retrieval)
            .unwrap();
    }
    let checkpoint = previous.metadata().commit_range.clone();
    let built = match topology {
        Topology::Fast | Topology::Quality => {
            builder
                .build_exact_generation(
                    cx,
                    if matches!(topology, Topology::Quality) {
                        EmbedderTierTag::Quality
                    } else {
                        EmbedderTierTag::Fast
                    },
                    checkpoint,
                    IMAGE_BUDGET,
                )
                .await
        }
        Topology::Full => {
            builder
                .build_progressive_generation(cx, checkpoint, IMAGE_BUDGET)
                .await
        }
        Topology::Partial => {
            builder
                .build_partial_quality_generation(
                    cx,
                    checkpoint,
                    ["quality-leader".to_owned()],
                    IMAGE_BUDGET,
                )
                .await
        }
    }
    .unwrap();
    fixture.receipt_path = fixture.parent.path().join("repair-original.json");
    fixture.receipt = publish(
        cx,
        &fixture.root,
        &fixture.root_path,
        &fixture.receipt_path,
        &built,
        topology,
        Some(&previous),
        0x94,
    );
    // Neither the original producer work tree nor source files are a repair input.
    fs::rename(
        fixture.parent.path().join("repair-original-work"),
        fixture.parent.path().join("retired-repair-work"),
    )
    .unwrap();
    fixture.fast.reset();
    fixture.quality.reset();
    fixture
}

fn damage_repair_component(
    fixture: &Fixture,
    retained: &NativeGenerationSnapshot,
    role: GenerationComponentRole,
    missing: bool,
) -> PathBuf {
    let receipt = retained
        .retained_snapshot()
        .manifest()
        .components()
        .iter()
        .find_map(|(candidate, receipt)| (candidate == role).then_some(receipt))
        .unwrap();
    let path = fixture
        .root_path
        .join(component_object_name_v1(role, receipt.sha256));
    // Retain the original inode as evidence instead of deleting or truncating it.
    fs::rename(
        &path,
        fixture.parent.path().join(format!("undamaged-{role:?}")),
    )
    .unwrap();
    if !missing {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o400)
            .open(&path)
            .unwrap();
        file.write_all(b"damaged-repair-component-evidence")
            .unwrap();
        file.sync_all().unwrap();
    }
    path
}

fn repair_vector_owners(
    cx: &Cx,
    receipt: &NativeGenerationReceipt,
    retained: &NativeGenerationSnapshot,
) -> Vec<Arc<ValidatedFsviBytes>> {
    let bytes = retained
        .retained_snapshot()
        .closure()
        .bytes(GenerationComponentRole::Vector)
        .unwrap();
    let primary = receipt.binding().unwrap();
    if let Some(quality) = receipt.quality_binding().unwrap() {
        let cohort = ExactVectorCohortV1::admit_with_coverage(
            cx,
            bytes,
            &primary,
            &quality,
            SourceCheckpointV1::derive(&retained.metadata().commit_range),
            if receipt.quality_documents.is_some() {
                VectorCohortCoverage::PartialQuality
            } else {
                VectorCohortCoverage::Complete
            },
            IMAGE_BUDGET,
        )
        .unwrap();
        vec![Arc::clone(cohort.fast()), Arc::clone(cohort.quality())]
    } else {
        vec![Arc::new(
            ValidatedFsviBytes::from_arc(bytes, &primary).unwrap(),
        )]
    }
}

async fn repair_search_results(
    cx: &Cx,
    fixture: &Fixture,
    retained: &NativeGenerationSnapshot,
    topology: Topology,
) -> serde_json::Value {
    let results = match topology {
        Topology::Fast => {
            retained
                .search_text(cx, fixture.fast.as_ref(), "semantic-query", 4)
                .await
        }
        Topology::Quality => {
            retained
                .search_quality_text(cx, fixture.quality.as_ref(), "semantic-query", 4)
                .await
        }
        Topology::Full => {
            retained
                .search_refined_text(
                    cx,
                    fixture.fast.as_ref(),
                    fixture.quality.as_ref(),
                    "semantic-query",
                    4,
                )
                .await
        }
        Topology::Partial => {
            assert!(
                retained
                    .search_progressive_with_quality(
                        cx,
                        fixture.fast.as_ref(),
                        fixture.quality.as_ref(),
                        "semantic-query",
                        4,
                    )
                    .is_err()
            );
            retained
                .search_progressive_with_partial_quality(
                    cx,
                    fixture.fast.as_ref(),
                    fixture.quality.as_ref(),
                    "semantic-query",
                    4,
                )
                .unwrap()
                .collect()
                .await
        }
    }
    .unwrap();
    assert_eq!(results.len(), 4);
    if matches!(topology, Topology::Partial) {
        for hit in &results {
            assert_eq!(hit.quality_score.is_some(), hit.doc_id == "quality-leader");
        }
    }
    serde_json::to_value(results).unwrap()
}

#[test]
fn authority_repair_rebuilds_graphs_without_models_and_preserves_every_retained_topology() {
    run_test_with_cx(|cx| async move {
        for (topology, missing) in [
            (Topology::Fast, false),
            (Topology::Quality, true),
            (Topology::Full, false),
            (Topology::Partial, true),
        ] {
            let fixture = repair_fixture(&cx, topology, NativeBuildPrecision::F16).await;
            let retained = fixture.receipt.open(&cx, IMAGE_BUDGET).unwrap();
            let before_rows = repair_vector_owners(&cx, &fixture.receipt, &retained);
            let source =
                serde_json::to_value(retained.source_documents(&cx, IMAGE_BUDGET).unwrap())
                    .unwrap();
            let expected_hits = repair_search_results(&cx, &fixture, &retained, topology).await;
            fixture.fast.reset();
            fixture.quality.reset();
            let receipt_bytes = fs::read(&fixture.receipt_path).unwrap();
            let damaged =
                damage_repair_component(&fixture, &retained, GenerationComponentRole::Ann, missing);
            assert!(fixture.receipt.open(&cx, IMAGE_BUDGET).is_err());
            let before = root_files(&fixture.root_path);
            let mut runtime = repair_runtime(&fixture, "repaired");
            runtime.config.search.fast_only = true;
            runtime.config.pressure.quality_circuit_open = true;
            runtime.config.pressure.degradation_override =
                DegradationOverrideMode::ForceEmbedDeferred;
            let mut output = Vec::new();
            runtime
                .run_authority_repair_with_writer(&cx, &mut output)
                .await
                .unwrap();
            assert_model_free(&fixture);
            let data = payload(&output);
            assert_eq!(data["operation"], "repair");
            assert_eq!(data["publication"], "committed");
            assert_eq!(data["serving"], "activated");
            assert_eq!(data["source"], "authenticated_retained_vectors");
            assert_eq!(data["vectors_reused"], true);
            assert_eq!(data["model_inference"], false);
            assert_eq!(data["output_receipt_written"], true);
            let next = NativeGenerationReceipt::read(
                runtime.cli_input.authority_output_receipt.as_ref().unwrap(),
            )
            .unwrap();
            let repaired = next.open(&cx, IMAGE_BUDGET).unwrap();
            assert_eq!(repaired.topology(), retained.topology());
            assert_eq!(next.identity, fixture.receipt.identity);
            assert_eq!(next.quality_identity, fixture.receipt.quality_identity);
            assert_eq!(next.quality_documents, fixture.receipt.quality_documents);
            assert_eq!(next.documents, fixture.receipt.documents);
            assert_eq!(
                next.generation.sequence,
                fixture.receipt.generation.sequence + 1
            );
            assert_eq!(
                next.authority().unwrap().sequence,
                fixture.receipt.authority().unwrap().sequence + 1
            );
            assert_eq!(
                next.recovery_attempt().unwrap().expected,
                retained.retained_snapshot().authority_pair()
            );
            assert_eq!(
                repaired.metadata().commit_range,
                retained.metadata().commit_range
            );
            let manifest = repaired.retained_snapshot().manifest();
            let original = retained.retained_snapshot().manifest();
            assert_eq!(
                manifest.predecessor(),
                Some(fixture.receipt.authority().unwrap())
            );
            assert_eq!(
                manifest.document_set_sha256(),
                original.document_set_sha256()
            );
            assert_eq!(
                manifest.source_checkpoint_sha256(),
                original.source_checkpoint_sha256()
            );
            assert_eq!(manifest.components().lexical, original.components().lexical);
            assert_ne!(manifest.components().ann, original.components().ann);
            let action = match manifest {
                ActivationManifest::V1(manifest) => manifest.action,
                ActivationManifest::V2(manifest) => manifest.action,
            };
            assert_eq!(action, GenerationAuthorityActionV1::Repair);
            assert_eq!(
                serde_json::to_value(repaired.source_documents(&cx, IMAGE_BUDGET).unwrap())
                    .unwrap(),
                source
            );
            let after_rows = repair_vector_owners(&cx, &next, &repaired);
            assert_eq!(after_rows.len(), before_rows.len());
            for (old, new) in before_rows.iter().zip(&after_rows) {
                assert_eq!(old.quantization(), Quantization::F16);
                assert_eq!(old.quantization(), new.quantization());
                assert_eq!(old.record_count(), new.record_count());
                for physical in 0..old.record_count() {
                    let old = old.row(physical).unwrap();
                    let new = new.row(physical).unwrap();
                    assert_eq!(old.doc_id(), new.doc_id());
                    assert_eq!(old.flags(), new.flags());
                    assert_eq!(old.vector_bytes(), new.vector_bytes());
                }
            }
            for (path, bytes) in before {
                if path.file_name().unwrap() != "AUTHORITY" && path.file_name().unwrap() != "LOCK" {
                    assert_eq!(fs::read(path).unwrap(), bytes);
                }
            }
            assert_eq!(fs::read(&fixture.receipt_path).unwrap(), receipt_bytes);
            if missing {
                assert!(!damaged.exists());
            } else {
                assert_eq!(
                    fs::read(damaged).unwrap(),
                    b"damaged-repair-component-evidence"
                );
            }
            assert_eq!(
                repair_search_results(&cx, &fixture, &repaired, topology).await,
                expected_hits
            );
            assert_eq!(
                repair_search_results(&cx, &fixture, &retained, topology).await,
                expected_hits
            );
        }
    });
}

#[test]
fn authority_repair_applies_independent_exact_and_hnsw_policies_to_retained_tiers() {
    run_test_with_cx(|cx| async move {
        for (topology, primary_graph, quality_graph) in [
            (Topology::Fast, false, None),
            (Topology::Quality, false, None),
            (Topology::Full, false, Some(true)),
            (Topology::Partial, true, Some(false)),
        ] {
            let fixture = repair_fixture(&cx, topology, NativeBuildPrecision::F32).await;
            let retained = fixture.receipt.open(&cx, IMAGE_BUDGET).unwrap();
            damage_repair_component(&fixture, &retained, GenerationComponentRole::Ann, false);
            let mut runtime = repair_runtime(&fixture, "mixed-repair");
            runtime.cli_input.authority_repair_retrieval =
                Some(if primary_graph { "hnsw" } else { "exact" }.to_owned());
            runtime.cli_input.authority_repair_hnsw_seed = primary_graph.then_some(137);
            runtime.cli_input.authority_repair_quality_retrieval =
                quality_graph.map(|graph| if graph { "hnsw" } else { "exact" }.to_owned());
            runtime.cli_input.authority_repair_quality_hnsw_seed =
                quality_graph.filter(|graph| *graph).map(|_| 139);
            let mut output = Vec::new();
            runtime
                .run_authority_repair_with_writer(&cx, &mut output)
                .await
                .unwrap();
            assert_model_free(&fixture);
            let next = NativeGenerationReceipt::read(
                runtime.cli_input.authority_output_receipt.as_ref().unwrap(),
            )
            .unwrap();
            let repaired = next.open(&cx, IMAGE_BUDGET).unwrap();
            assert_eq!(repaired.topology(), retained.topology());
            let policy = |graph, seed| {
                if graph {
                    NativeBuildRetrieval::Hnsw {
                        params: HnswParams::default(),
                        seed,
                    }
                } else {
                    NativeBuildRetrieval::Exact
                }
            };
            assert_eq!(
                repaired.retrieval_configuration(),
                policy(primary_graph, 137)
            );
            assert_eq!(
                repaired.quality_retrieval_configuration(),
                quality_graph.map(|graph| policy(graph, 139)),
            );
            repair_search_results(&cx, &fixture, &repaired, topology).await;
        }
    });
}

fn assert_no_repair_outputs(runtime: &FsfsRuntime) {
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
}

#[test]
fn authority_repair_refuses_bounds_pause_and_cancellation_without_publishing() {
    run_test_with_cx(|cx| async move {
        let fixture = repair_fixture(&cx, Topology::Fast, NativeBuildPrecision::F32).await;
        let retained = fixture.receipt.open(&cx, IMAGE_BUDGET).unwrap();
        damage_repair_component(&fixture, &retained, GenerationComponentRole::Ann, false);
        let before = root_files(&fixture.root_path);
        for case in ["image-budget", "cancelled", "paused", "hard-pause"] {
            let mut runtime = repair_runtime(&fixture, case);
            match case {
                "image-budget" => runtime.cli_input.authority_max_image_bytes = Some(1),
                "cancelled" => cx.set_cancel_requested(true),
                "paused" => {
                    runtime.config.pressure.degradation_override =
                        DegradationOverrideMode::ForcePaused;
                }
                "hard-pause" => runtime.config.pressure.hard_pause_requested = true,
                _ => unreachable!(),
            }
            let mut output = Vec::new();
            let result = runtime
                .run_authority_repair_with_writer(&cx, &mut output)
                .await;
            cx.set_cancel_requested(false);
            if case == "cancelled" {
                assert!(matches!(result, Err(SearchError::Cancelled { .. })));
            } else {
                assert!(result.is_err(), "{case}");
            }
            assert!(output.is_empty(), "{case}");
            assert_no_repair_outputs(&runtime);
            assert_eq!(root_files(&fixture.root_path), before, "{case}");
            assert_model_free(&fixture);
        }
    });
}

#[test]
fn authority_repair_cannot_adopt_the_same_damaged_graph_object() {
    run_test_with_cx(|cx| async move {
        let fixture = repair_fixture(&cx, Topology::Full, NativeBuildPrecision::F16).await;
        let retained = fixture.receipt.open(&cx, IMAGE_BUDGET).unwrap();
        let damaged =
            damage_repair_component(&fixture, &retained, GenerationComponentRole::Ann, false);
        let before = root_files(&fixture.root_path);
        let mut runtime = repair_runtime(&fixture, "same-address");
        runtime.cli_input.authority_repair_hnsw_seed = Some(97);
        let mut output = Vec::new();
        assert!(
            runtime
                .run_authority_repair_with_writer(&cx, &mut output)
                .await
                .is_err()
        );
        assert!(output.is_empty());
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
            fs::read(damaged).unwrap(),
            b"damaged-repair-component-evidence"
        );
        assert_model_free(&fixture);
    });
}

#[test]
fn authority_repair_refuses_damaged_vectors_or_source_without_model_fallback() {
    run_test_with_cx(|cx| async move {
        for role in [
            GenerationComponentRole::Vector,
            GenerationComponentRole::Lexical,
            GenerationComponentRole::Metadata,
        ] {
            let fixture = repair_fixture(&cx, Topology::Partial, NativeBuildPrecision::F16).await;
            let retained = fixture.receipt.open(&cx, IMAGE_BUDGET).unwrap();
            damage_repair_component(&fixture, &retained, GenerationComponentRole::Ann, false);
            damage_repair_component(&fixture, &retained, role, false);
            let before = root_files(&fixture.root_path);
            let runtime = repair_runtime(&fixture, "damaged-input");
            let mut output = Vec::new();
            assert!(
                runtime
                    .run_authority_repair_with_writer(&cx, &mut output)
                    .await
                    .is_err()
            );
            assert!(output.is_empty());
            assert_no_repair_outputs(&runtime);
            assert_eq!(root_files(&fixture.root_path), before);
            assert_model_free(&fixture);
        }
    });
}

#[test]
fn authority_repair_never_rebases_a_stale_receipt_onto_a_new_authority() {
    run_test_with_cx(|cx| async move {
        let fixture = Fixture::new(&cx, Topology::Fast).await;
        let original = fs::read(&fixture.receipt_path).unwrap();
        let successor = publish_successor(&cx, &fixture).await;
        let before = root_files(&fixture.root_path);
        let runtime = repair_runtime(&fixture, "stale-repair");
        let mut output = Vec::new();
        assert!(
            runtime
                .run_authority_repair_with_writer(&cx, &mut output)
                .await
                .is_err()
        );
        assert!(output.is_empty());
        assert_no_repair_outputs(&runtime);
        assert_eq!(root_files(&fixture.root_path), before);
        assert_eq!(fs::read(&fixture.receipt_path).unwrap(), original);
        let current = successor.open(&cx, IMAGE_BUDGET).unwrap();
        for document in current.source_documents(&cx, IMAGE_BUDGET).unwrap() {
            assert_eq!(document.metadata["version"], "successor");
        }
        assert_model_free(&fixture);
    });
}

#[test]
fn authority_repair_lost_delivery_keeps_the_committed_attempt_recoverable() {
    run_test_with_cx(|cx| async move {
        let fixture = repair_fixture(&cx, Topology::Partial, NativeBuildPrecision::F16).await;
        let retained = fixture.receipt.open(&cx, IMAGE_BUDGET).unwrap();
        damage_repair_component(&fixture, &retained, GenerationComponentRole::Ann, false);
        let runtime = repair_runtime(&fixture, "delivery-lost");
        let error = runtime
            .run_authority_repair_with_writer(&cx, &mut BrokenOutput)
            .await
            .unwrap_err();
        let rendered = output_error_from(&error);
        let knowledge = rendered.authority_publication.as_ref().unwrap();
        assert_eq!(knowledge["operation"], "repair");
        assert_eq!(knowledge["publication"], "committed");
        assert_eq!(knowledge["serving"], "activated");
        assert_eq!(knowledge["reason"], "result_delivery_failed");
        let path = runtime.cli_input.authority_output_receipt.as_ref().unwrap();
        assert_eq!(knowledge["receipt"], serde_json::json!(path));
        let next = NativeGenerationReceipt::read(path).unwrap();
        next.open(&cx, IMAGE_BUDGET).unwrap();
        assert_eq!(knowledge["authority"], serde_json::json!(next.authority));
        assert!(
            !serde_json::to_string(&rendered)
                .unwrap()
                .contains("private-recovery-output-transport-detail")
        );
        let before = root_files(&fixture.root_path);
        let saved = fs::read(path).unwrap();
        let mut output = Vec::new();
        recovery_runtime(&fixture, path)
            .run_authority_recover_with_writer(&cx, &mut output)
            .unwrap();
        let recovered = payload(&output);
        assert_eq!(recovered["publication"], "committed");
        assert_eq!(recovered["serving"], "activated");
        assert_exact_attempt(&recovered, &next);
        assert_eq!(root_files(&fixture.root_path), before);
        assert_eq!(fs::read(path).unwrap(), saved);
        assert_model_free(&fixture);
    });
}

fn source_repair_runtime(fixture: &Fixture, label: &str) -> FsfsRuntime {
    let mut runtime = repair_runtime(fixture, label);
    runtime.cli_input.authority_repair_from_source = true;
    runtime.config.indexing.embedding_batch_size = 1;
    runtime
}

// Publish a consistently authenticated source selection in a new root. Missing
// historical membership and malformed declared membership are different cases;
// neither is represented by simply corrupting a metadata file in place.
fn with_repair_source_membership(
    cx: &Cx,
    mut fixture: Fixture,
    membership: Option<&str>,
) -> Fixture {
    use frankensearch::GenerationCandidateV1;
    use frankensearch_core::generation::{
        CanonicalDocsetV1, ExactComponentReceiptV1, ExactGenerationComponentsV1,
        compute_manifest_hash,
    };

    let retained = fixture.receipt.open(cx, IMAGE_BUDGET).unwrap();
    let mut metadata = retained.metadata().clone();
    assert!(
        metadata
            .metadata
            .remove("native_quality_document_ids_v1")
            .is_some()
    );
    if let Some(encoded) = membership {
        metadata.metadata.insert(
            "native_quality_document_ids_v1".to_owned(),
            encoded.to_owned(),
        );
    }
    metadata.manifest_hash = compute_manifest_hash(&metadata).unwrap();
    let metadata_bytes: Arc<[u8]> = serde_json::to_vec(&metadata).unwrap().into();
    let source = retained.source_documents(cx, IMAGE_BUDGET).unwrap();
    let documents = CanonicalDocsetV1::from_ordered_live_documents(
        source.iter().map(|document| document.id.as_str()),
    )
    .unwrap();
    let manifest = retained.retained_snapshot().manifest();
    assert_eq!(documents.digest(), manifest.document_set_sha256());
    let retained_receipt = |role| {
        let bytes = manifest
            .components()
            .iter()
            .find_map(|(candidate, receipt)| (candidate == role).then_some(receipt))
            .unwrap();
        ExactComponentReceiptV1 {
            role,
            bytes,
            docset_digest: documents.digest(),
            live_document_count: metadata.total_documents,
            source_checkpoint: manifest.source_checkpoint_sha256(),
        }
    };
    let components = ExactGenerationComponentsV1::admit(
        retained_receipt(GenerationComponentRole::Vector),
        retained_receipt(GenerationComponentRole::Lexical),
        manifest
            .components()
            .ann
            .map(|_| retained_receipt(GenerationComponentRole::Ann)),
        ExactComponentReceiptV1::for_metadata_manifest(&metadata, &metadata_bytes, &documents)
            .unwrap(),
    )
    .unwrap();
    let candidate = GenerationCandidateV1::new(
        [0xa5; 16],
        None,
        GenerationAuthorityActionV1::Activate,
        fixture.receipt.generation,
        [0xa5; 32],
        &components,
    )
    .unwrap();
    let root_path = fixture.parent.path().join("source-membership-root");
    let root = create_root(&root_path);
    for (role, component) in candidate.manifest().components().iter() {
        let bytes = if role == GenerationComponentRole::Metadata {
            Arc::clone(&metadata_bytes)
        } else {
            retained.retained_snapshot().closure().bytes(role).unwrap()
        };
        root.stage_immutable_file(
            &component_object_path_v1(role, component.sha256).unwrap(),
            &bytes,
        )
        .unwrap();
    }
    root.stage_immutable_file(
        &activation_manifest_path_v1(candidate.authority().object_id).unwrap(),
        candidate.manifest_bytes(),
    )
    .unwrap();
    let mut publisher = GenerationPublisherV1::new(&root, ROOT_ID, [0xa5; 16], PROFILE).unwrap();
    let attempt = publisher
        .prepare_attempt(
            &candidate,
            ExpectedAuthorityPairV1::default(),
            [0xa6; 16],
            [0xa7; 16],
        )
        .unwrap();
    let receipt_path = fixture
        .parent
        .path()
        .join("source-membership-selected.json");
    let mut receipt = fixture.receipt.clone();
    receipt.root = root_path.clone();
    receipt.root_id = ROOT_ID;
    receipt.authority = candidate.authority().canonical_bytes().to_vec();
    receipt.image_bytes = candidate.owned_image_bytes();
    receipt.attempt = Some(NativeGenerationSavedAttempt {
        writer_id: attempt.writer_id,
        attempt_id: attempt.attempt_id,
        expected_first: attempt
            .expected
            .first
            .map(|slot| slot.authority.canonical_bytes().to_vec()),
        expected_second: attempt
            .expected
            .second
            .map(|slot| slot.authority.canonical_bytes().to_vec()),
        idempotency_key: attempt.idempotency_key,
        requires_floor: false,
    });
    receipt.write_new(&receipt_path).unwrap();
    let result = publisher
        .publish_prepared(
            cx,
            &candidate,
            &attempt,
            None,
            u64::try_from(IMAGE_BUDGET).unwrap(),
        )
        .unwrap();
    assert!(matches!(
        result.publication,
        PublicationOutcomeV1::Committed { .. }
    ));
    assert!(matches!(
        result.activation,
        Some(GenerationActivationV1::Installed(_))
    ));
    // Specialized admission belongs to each test. A malformed declared
    // membership is authenticated here, but must still be refused.
    fixture.root = root;
    fixture.root_path = root_path;
    fixture.receipt_path = receipt_path;
    fixture.receipt = receipt;
    fixture
}

async fn repair_from_source<W: io::Write>(
    cx: &Cx,
    runtime: &FsfsRuntime,
    fixture: &Fixture,
    output: &mut W,
) -> (SearchResult<()>, Vec<EmbedderTierTag>) {
    let mut loads = Vec::new();
    let repair = runtime.run_authority_repair_with_writer_and_loader(cx, output, |tier| {
        loads.push(tier);
        let provider: Arc<dyn Embedder> = match tier {
            EmbedderTierTag::Fast => fixture.fast.clone(),
            EmbedderTierTag::Quality => fixture.quality.clone(),
        };
        ready(Ok(provider))
    });
    let result = Box::pin(repair).await;
    (result, loads)
}

#[test]
fn authority_repair_from_source_regenerates_selected_tiers_and_preserves_authenticated_source() {
    run_test_with_cx(|cx| async move {
        for (topology, missing, expected_loads, expected_calls) in [
            (Topology::Fast, true, vec![EmbedderTierTag::Fast], (4, 0)),
            (
                Topology::Quality,
                false,
                vec![EmbedderTierTag::Quality],
                (0, 4),
            ),
            (
                Topology::Full,
                true,
                vec![EmbedderTierTag::Fast, EmbedderTierTag::Quality],
                (4, 4),
            ),
            (
                Topology::Partial,
                false,
                vec![EmbedderTierTag::Fast, EmbedderTierTag::Quality],
                (4, 1),
            ),
        ] {
            let fixture = repair_fixture(&cx, topology, NativeBuildPrecision::F16).await;
            let retained = fixture.receipt.open(&cx, IMAGE_BUDGET).unwrap();
            let original_source =
                serde_json::to_value(retained.source_documents(&cx, IMAGE_BUDGET).unwrap())
                    .unwrap();
            let original_hits = repair_search_results(&cx, &fixture, &retained, topology).await;
            fixture.fast.reset();
            fixture.quality.reset();
            let damaged_vector = damage_repair_component(
                &fixture,
                &retained,
                GenerationComponentRole::Vector,
                missing,
            );
            let damaged_ann = damage_repair_component(
                &fixture,
                &retained,
                GenerationComponentRole::Ann,
                !missing,
            );
            assert!(fixture.receipt.open(&cx, IMAGE_BUDGET).is_err());
            let immutable_before = root_files(&fixture.root_path);
            let input_receipt = fs::read(&fixture.receipt_path).unwrap();
            let mut runtime = source_repair_runtime(&fixture, "source-repaired");
            if matches!(topology, Topology::Fast) {
                // A quality deferral must not block a fast-only source repair.
                runtime.config.pressure.degradation_override =
                    DegradationOverrideMode::ForceEmbedDeferred;
                runtime.config.pressure.quality_circuit_open = true;
                runtime.config.search.fast_only = true;
            }
            let mut output = Vec::new();
            let (result, loads) = repair_from_source(&cx, &runtime, &fixture, &mut output).await;
            result.unwrap();
            assert_eq!(loads, expected_loads);
            assert_eq!(
                (fixture.fast.calls(), fixture.quality.calls()),
                expected_calls
            );
            assert!(!fixture.parent.path().join("no-models").exists());
            assert!(!fixture.parent.path().join("no-catalog").exists());
            let data = payload(&output);
            assert_eq!(data["source"], "authenticated_retained_source");
            assert_eq!(data["vectors_reused"], false);
            assert_eq!(data["model_inference"], true);
            assert_eq!(data["publication"], "committed");
            assert_eq!(data["serving"], "activated");
            let next = NativeGenerationReceipt::read(
                runtime.cli_input.authority_output_receipt.as_ref().unwrap(),
            )
            .unwrap();
            let repaired = next.open(&cx, IMAGE_BUDGET).unwrap();
            assert_eq!(repaired.topology(), retained.topology());
            assert_eq!(next.tier, fixture.receipt.tier);
            assert_eq!(next.identity, fixture.receipt.identity);
            assert_eq!(next.quality_identity, fixture.receipt.quality_identity);
            assert_eq!(next.quality_documents, fixture.receipt.quality_documents);
            assert_eq!(next.documents, fixture.receipt.documents);
            assert_eq!(
                next.generation.sequence,
                fixture.receipt.generation.sequence + 1
            );
            assert_eq!(
                next.authority().unwrap().sequence,
                fixture.receipt.authority().unwrap().sequence + 1
            );
            assert_eq!(
                next.recovery_attempt().unwrap().expected,
                retained.retained_snapshot().authority_pair()
            );
            assert_eq!(
                repaired.metadata().commit_range,
                retained.metadata().commit_range
            );
            assert_eq!(
                serde_json::to_value(repaired.source_documents(&cx, IMAGE_BUDGET).unwrap())
                    .unwrap(),
                original_source
            );
            let manifest = repaired.retained_snapshot().manifest();
            assert_eq!(
                manifest.predecessor(),
                Some(fixture.receipt.authority().unwrap())
            );
            let action = match manifest {
                ActivationManifest::V1(manifest) => manifest.action,
                ActivationManifest::V2(manifest) => manifest.action,
            };
            assert_eq!(action, GenerationAuthorityActionV1::Repair);
            let old_owners = repair_vector_owners(&cx, &fixture.receipt, &retained);
            let new_owners = repair_vector_owners(&cx, &next, &repaired);
            assert_eq!(old_owners.len(), new_owners.len());
            for (old, new) in old_owners.iter().zip(&new_owners) {
                assert_eq!(old.quantization(), Quantization::F16);
                assert_eq!(new.quantization(), Quantization::F16);
                assert_eq!(old.record_count(), new.record_count());
                assert_eq!(
                    old.identity_binding().frozen_identity(),
                    new.identity_binding().frozen_identity()
                );
                let ids = |owner: &ValidatedFsviBytes| {
                    let mut ids: Vec<_> = (0..owner.record_count())
                        .map(|row| owner.row(row).unwrap().doc_id().to_owned())
                        .collect();
                    ids.sort_unstable();
                    ids
                };
                assert_eq!(ids(old), ids(new));
            }
            for (path, bytes) in immutable_before {
                if path.file_name().unwrap() != "AUTHORITY" && path.file_name().unwrap() != "LOCK" {
                    assert_eq!(fs::read(path).unwrap(), bytes);
                }
            }
            assert_eq!(fs::read(&fixture.receipt_path).unwrap(), input_receipt);
            for (path, missing) in [(damaged_vector, missing), (damaged_ann, !missing)] {
                if missing {
                    assert!(!path.exists());
                } else {
                    assert_eq!(
                        fs::read(path).unwrap(),
                        b"damaged-repair-component-evidence"
                    );
                }
            }
            assert_eq!(
                repair_search_results(&cx, &fixture, &repaired, topology).await,
                original_hits
            );
            assert_eq!(
                repair_search_results(&cx, &fixture, &retained, topology).await,
                original_hits
            );
        }
    });
}

#[test]
fn authority_source_repair_completes_damaged_partial_quality_from_retained_inputs() {
    run_test_with_cx(|cx| async move {
        for source_membership in [true, false] {
            let fixture = repair_fixture(&cx, Topology::Partial, NativeBuildPrecision::F16).await;
            let fixture = if source_membership {
                fixture
            } else {
                with_repair_source_membership(&cx, fixture, None)
            };
            let retained = fixture.receipt.open(&cx, IMAGE_BUDGET).unwrap();
            let original_source =
                serde_json::to_value(retained.source_documents(&cx, IMAGE_BUDGET).unwrap())
                    .unwrap();
            let original_hits =
                repair_search_results(&cx, &fixture, &retained, Topology::Partial).await;
            fixture.fast.reset();
            fixture.quality.reset();
            let damaged_vector = damage_repair_component(
                &fixture,
                &retained,
                GenerationComponentRole::Vector,
                source_membership,
            );
            let damaged_ann = damage_repair_component(
                &fixture,
                &retained,
                GenerationComponentRole::Ann,
                !source_membership,
            );
            assert!(fixture.receipt.open(&cx, IMAGE_BUDGET).is_err());
            let before = root_files(&fixture.root_path);
            let input_receipt = fs::read(&fixture.receipt_path).unwrap();
            if !source_membership {
                // Source repair may not infer historical membership from the
                // physical row count or silently expand it without consent.
                let preserve = source_repair_runtime(&fixture, "missing-membership-preserve");
                let (result, loads) =
                    repair_from_source(&cx, &preserve, &fixture, &mut Vec::new()).await;
                assert!(result.is_err());
                assert!(loads.is_empty());
                assert_no_repair_outputs(&preserve);
                assert_eq!(root_files(&fixture.root_path), before);
            }
            let mut runtime = source_repair_runtime(&fixture, "quality-completed-repair");
            runtime.cli_input.complete_quality = true;
            runtime.cli_input.overrides.fast_only = Some(false);
            runtime.config.search.fast_only = true;
            if source_membership {
                runtime.cli_input.authority_repair_retrieval = Some("exact".to_owned());
                runtime.cli_input.authority_repair_hnsw_seed = None;
            }
            let mut output = Vec::new();
            let (result, loads) = repair_from_source(&cx, &runtime, &fixture, &mut output).await;
            result.unwrap();
            assert_eq!(loads, [EmbedderTierTag::Fast, EmbedderTierTag::Quality]);
            assert_eq!((fixture.fast.calls(), fixture.quality.calls()), (4, 4));
            let data = payload(&output);
            assert_eq!(data["source"], "authenticated_retained_source");
            assert_eq!(data["vectors_reused"], false);
            assert_eq!(data["quality_completed"], true);
            assert_eq!(data["model_inference"], true);
            assert_eq!(data["publication"], "committed");
            assert_eq!(data["serving"], "activated");
            assert_eq!(data["topology_before"], "partial_quality");
            assert_eq!(data["topology"], "full_progressive");
            assert_eq!(data["quality_documents"], 4);
            let policy = if source_membership { "exact" } else { "hnsw" };
            assert_eq!(data["primary_retrieval"], policy);
            assert_eq!(data["quality_retrieval"], policy);
            let next = NativeGenerationReceipt::read(
                runtime.cli_input.authority_output_receipt.as_ref().unwrap(),
            )
            .unwrap();
            assert_eq!(next.documents, fixture.receipt.documents);
            assert_eq!(next.tier, EmbedderTierTag::Fast);
            assert_eq!(next.identity, fixture.receipt.identity);
            assert_eq!(next.quality_identity, fixture.receipt.quality_identity);
            assert_eq!(next.quality_documents, None);
            assert_eq!(
                next.generation.sequence,
                fixture.receipt.generation.sequence + 1
            );
            assert_eq!(
                next.authority().unwrap().sequence,
                fixture.receipt.authority().unwrap().sequence + 1
            );
            assert_eq!(
                next.recovery_attempt().unwrap().expected,
                retained.retained_snapshot().authority_pair()
            );
            let repaired = next.open(&cx, IMAGE_BUDGET).unwrap();
            assert_eq!(
                repaired.metadata().commit_range,
                retained.metadata().commit_range
            );
            assert_eq!(
                serde_json::to_value(repaired.source_documents(&cx, IMAGE_BUDGET).unwrap())
                    .unwrap(),
                original_source
            );
            let manifest = repaired.retained_snapshot().manifest();
            assert_eq!(
                manifest.predecessor(),
                Some(fixture.receipt.authority().unwrap())
            );
            let action = match manifest {
                ActivationManifest::V1(manifest) => manifest.action,
                ActivationManifest::V2(manifest) => manifest.action,
            };
            assert_eq!(action, GenerationAuthorityActionV1::Repair);
            let owners = repair_vector_owners(&cx, &next, &repaired);
            assert_eq!(owners.len(), 2);
            for owner in owners {
                assert_eq!(owner.quantization(), Quantization::F16);
                assert_eq!(owner.record_count(), 4);
            }
            let hits = repair_search_results(&cx, &fixture, &repaired, Topology::Full).await;
            assert!(
                hits.as_array()
                    .unwrap()
                    .iter()
                    .all(|hit| hit["quality_score"].is_number())
            );
            assert_eq!(
                repair_search_results(&cx, &fixture, &retained, Topology::Partial).await,
                original_hits
            );
            for (path, bytes) in before {
                if path.file_name().unwrap() != "AUTHORITY" && path.file_name().unwrap() != "LOCK" {
                    assert_eq!(fs::read(path).unwrap(), bytes);
                }
            }
            for (path, missing) in [
                (damaged_vector, source_membership),
                (damaged_ann, !source_membership),
            ] {
                if missing {
                    assert!(!path.exists());
                } else {
                    assert_eq!(
                        fs::read(path).unwrap(),
                        b"damaged-repair-component-evidence"
                    );
                }
            }
            assert_eq!(fs::read(&fixture.receipt_path).unwrap(), input_receipt);
            assert!(!fixture.parent.path().join("no-models").exists());
            assert!(!fixture.parent.path().join("no-catalog").exists());
        }
    });
}

#[test]
fn authority_quality_completing_repair_refuses_wrong_topology_or_untrusted_source() {
    run_test_with_cx(|cx| async move {
        for (case, topology) in [
            ("fast-only", Topology::Fast),
            ("quality-only", Topology::Quality),
            ("already-full", Topology::Full),
            ("missing-consent", Topology::Partial),
            ("document-count", Topology::Partial),
            ("malformed-membership", Topology::Partial),
            ("foreign-membership", Topology::Partial),
            ("duplicate-membership", Topology::Partial),
            ("damaged-lexical", Topology::Partial),
        ] {
            let fixture = repair_fixture(&cx, topology, NativeBuildPrecision::F16).await;
            let retained = fixture.receipt.open(&cx, IMAGE_BUDGET).unwrap();
            let fixture = match case {
                "malformed-membership" => {
                    with_repair_source_membership(&cx, fixture, Some("not-json"))
                }
                "foreign-membership" => {
                    with_repair_source_membership(&cx, fixture, Some(r#"["foreign-id"]"#))
                }
                "duplicate-membership" => with_repair_source_membership(
                    &cx,
                    fixture,
                    Some(r#"["quality-leader","quality-leader"]"#),
                ),
                _ => fixture,
            };
            damage_repair_component(&fixture, &retained, GenerationComponentRole::Vector, true);
            damage_repair_component(&fixture, &retained, GenerationComponentRole::Ann, false);
            if case == "damaged-lexical" {
                damage_repair_component(
                    &fixture,
                    &retained,
                    GenerationComponentRole::Lexical,
                    false,
                );
            }
            let mut runtime = source_repair_runtime(&fixture, case);
            runtime.cli_input.complete_quality = true;
            if case == "missing-consent" {
                runtime.cli_input.authority_repair_from_source = false;
            }
            if case == "document-count" {
                let mut forged = fixture.receipt.clone();
                forged.documents += 1;
                let path = fixture.parent.path().join("wrong-document-count.json");
                forged.write_new(&path).unwrap();
                runtime.cli_input.authority_receipt = Some(path);
            }
            let before = root_files(&fixture.root_path);
            let mut output = Vec::new();
            let (result, loads) = repair_from_source(&cx, &runtime, &fixture, &mut output).await;
            assert!(result.is_err(), "{case}");
            assert!(loads.is_empty(), "{case}");
            assert!(output.is_empty(), "{case}");
            assert_no_repair_outputs(&runtime);
            assert_eq!(root_files(&fixture.root_path), before, "{case}");
            assert_model_free(&fixture);
        }
    });
}

#[test]
fn authority_repair_from_source_refuses_bounds_and_policy_before_loading_or_staging() {
    run_test_with_cx(|cx| async move {
        let fixture = repair_fixture(&cx, Topology::Partial, NativeBuildPrecision::F16).await;
        let retained = fixture.receipt.open(&cx, IMAGE_BUDGET).unwrap();
        damage_repair_component(&fixture, &retained, GenerationComponentRole::Vector, false);
        damage_repair_component(&fixture, &retained, GenerationComponentRole::Ann, false);
        // Both receipt I/O paths enforce the count before authenticating the
        // retained source. Only an external input can exceed the writer limit.
        let mut oversized = fixture.receipt.clone();
        oversized.documents = 100_000;
        oversized.validate().unwrap();
        oversized.documents = 100_001;
        let oversized_path = fixture.parent.path().join("oversized-count.json");
        assert!(matches!(
            oversized.write_new(&oversized_path),
            Err(SearchError::InvalidConfig { ref value, ref reason, .. })
                if value == "documents" && reason.contains("100000")
        ));
        assert!(!oversized_path.exists());
        serde_json::to_writer(fs::File::create_new(&oversized_path).unwrap(), &oversized).unwrap();
        let before = root_files(&fixture.root_path);
        for complete_quality in [false, true] {
            for case in [
                "source-budget",
                "image-budget",
                "zero-batch",
                "oversized-batch",
                "document-count",
                "cancelled",
                "paused",
                "hard-pause",
                "metadata-only",
                "lexical-only",
                "quality-deferred",
                "fast-only",
                "quality-profile",
                "quality-circuit",
            ] {
                let mut runtime =
                    source_repair_runtime(&fixture, &format!("{case}-{complete_quality}"));
                runtime.cli_input.complete_quality = complete_quality;
                match case {
                    "source-budget" => runtime.cli_input.authority_max_source_bytes = Some(1),
                    "image-budget" => runtime.cli_input.authority_max_image_bytes = Some(1),
                    "zero-batch" => runtime.config.indexing.embedding_batch_size = 0,
                    "oversized-batch" => runtime.config.indexing.embedding_batch_size = 100_001,
                    "document-count" => {
                        runtime.cli_input.authority_receipt = Some(oversized_path.clone());
                    }
                    "cancelled" => cx.set_cancel_requested(true),
                    "paused" => {
                        runtime.config.pressure.degradation_override =
                            DegradationOverrideMode::ForcePaused;
                    }
                    "hard-pause" => runtime.config.pressure.hard_pause_requested = true,
                    "metadata-only" => {
                        runtime.config.pressure.degradation_override =
                            DegradationOverrideMode::ForceMetadataOnly;
                    }
                    "lexical-only" => {
                        runtime.config.pressure.degradation_override =
                            DegradationOverrideMode::ForceLexicalOnly;
                    }
                    "quality-deferred" => {
                        runtime.config.pressure.degradation_override =
                            DegradationOverrideMode::ForceEmbedDeferred;
                    }
                    "fast-only" => runtime.config.search.fast_only = true,
                    "quality-profile" => {
                        runtime.config.pressure.profile = crate::config::PressureProfile::Degraded;
                    }
                    "quality-circuit" => runtime.config.pressure.quality_circuit_open = true,
                    _ => unreachable!(),
                }
                let mut output = Vec::new();
                let (result, loads) =
                    repair_from_source(&cx, &runtime, &fixture, &mut output).await;
                cx.set_cancel_requested(false);
                if case == "cancelled" {
                    assert!(matches!(result, Err(SearchError::Cancelled { .. })));
                } else if case == "document-count" {
                    assert!(
                        matches!(result, Err(SearchError::InvalidConfig { ref reason, .. }) if reason.contains("100000"))
                    );
                } else {
                    assert!(result.is_err(), "{case}");
                }
                assert!(loads.is_empty(), "{case}");
                assert!(output.is_empty(), "{case}");
                assert_no_repair_outputs(&runtime);
                assert_eq!(root_files(&fixture.root_path), before, "{case}");
                assert_model_free(&fixture);
            }
        }
    });
}

#[derive(Clone, Copy)]
enum SourceRepairFault {
    None,
    Drift,
    Inference,
    Cancel,
}

struct SourceRepairProvider {
    inner: Arc<Producer>,
    foreign: EmbeddingIdentityBundleV1,
    drifted: AtomicBool,
    fault: SourceRepairFault,
}

impl SourceRepairProvider {
    fn new(inner: Arc<Producer>, fault: SourceRepairFault) -> Self {
        let mut foreign = inner.identity.clone();
        foreign
            .producer
            .implementation_revision
            .push_str("-changed");
        foreign.validate().unwrap();
        Self {
            inner,
            foreign,
            drifted: AtomicBool::new(false),
            fault,
        }
    }
}

impl Embedder for SourceRepairProvider {
    fn identity(&self) -> SearchResult<&EmbeddingIdentityBundleV1> {
        if self.drifted.load(Ordering::SeqCst) {
            Ok(&self.foreign)
        } else {
            self.inner.identity()
        }
    }

    fn embed<'a>(&'a self, cx: &'a Cx, text: &'a str) -> SearchFuture<'a, Vec<f32>> {
        Box::pin(async move {
            let vector = self.inner.embed(cx, text).await?;
            match self.fault {
                SourceRepairFault::None => {}
                SourceRepairFault::Drift => self.drifted.store(true, Ordering::SeqCst),
                SourceRepairFault::Inference => {
                    return Err(SearchError::SubsystemError {
                        subsystem: "test_source_repair",
                        source: Box::new(io::Error::other("source repair inference failed")),
                    });
                }
                SourceRepairFault::Cancel => cx.set_cancel_requested(true),
            }
            // Cancellation deliberately returns a valid embedding. The route
            // must observe it before publishing, independently of model errors.
            Ok(vector)
        })
    }

    fn dimension(&self) -> usize {
        self.inner.dimension()
    }

    fn id(&self) -> &str {
        self.inner.id()
    }

    fn model_name(&self) -> &str {
        self.inner.model_name()
    }

    fn is_semantic(&self) -> bool {
        true
    }

    fn category(&self) -> ModelCategory {
        self.inner.category()
    }
}

#[test]
fn authority_repair_from_source_never_publishes_mismatched_drifting_or_failed_producers() {
    run_test_with_cx(|cx| async move {
        for (topology, complete_quality) in [(Topology::Full, false), (Topology::Partial, true)] {
            let fixture = repair_fixture(&cx, topology, NativeBuildPrecision::F16).await;
            let retained = fixture.receipt.open(&cx, IMAGE_BUDGET).unwrap();
            damage_repair_component(&fixture, &retained, GenerationComponentRole::Vector, false);
            damage_repair_component(&fixture, &retained, GenerationComponentRole::Ann, false);
            let before = root_files(&fixture.root_path);
            for case in [
                "mismatch",
                "quality-mismatch",
                "loader-drift",
                "inference-drift",
                "quality-inference-drift",
                "inference-failed",
                "cancelled-inference",
            ] {
                fixture.fast.reset();
                fixture.quality.reset();
                let fault = match case {
                    "inference-drift" => SourceRepairFault::Drift,
                    "inference-failed" => SourceRepairFault::Inference,
                    "cancelled-inference" => SourceRepairFault::Cancel,
                    _ => SourceRepairFault::None,
                };
                let primary = Arc::new(SourceRepairProvider::new(fixture.fast.clone(), fault));
                primary.drifted.store(case == "mismatch", Ordering::SeqCst);
                let quality = Arc::new(SourceRepairProvider::new(
                    fixture.quality.clone(),
                    if case == "quality-inference-drift" {
                        SourceRepairFault::Drift
                    } else {
                        SourceRepairFault::None
                    },
                ));
                quality
                    .drifted
                    .store(case == "quality-mismatch", Ordering::SeqCst);
                let mut runtime = source_repair_runtime(&fixture, case);
                runtime.cli_input.complete_quality = complete_quality;
                let mut output = Vec::new();
                let repair =
                    runtime.run_authority_repair_with_writer_and_loader(&cx, &mut output, |tier| {
                        let provider: Arc<dyn Embedder> = match tier {
                            EmbedderTierTag::Fast => primary.clone(),
                            EmbedderTierTag::Quality => {
                                // Loading the second producer invalidates the
                                // first producer before the builder sees it.
                                if case == "loader-drift" {
                                    primary.drifted.store(true, Ordering::SeqCst);
                                }
                                quality.clone()
                            }
                        };
                        ready(Ok(provider))
                    });
                let result = Box::pin(repair).await;
                cx.set_cancel_requested(false);
                assert!(result.is_err(), "{case}");
                if case == "cancelled-inference" {
                    assert!(matches!(result, Err(SearchError::Cancelled { .. })));
                }
                assert!(output.is_empty(), "{case}");
                assert!(
                    !runtime
                        .cli_input
                        .authority_output_receipt
                        .as_ref()
                        .unwrap()
                        .exists()
                );
                if matches!(case, "mismatch" | "quality-mismatch" | "loader-drift") {
                    assert_no_repair_outputs(&runtime);
                    assert_eq!((fixture.fast.calls(), fixture.quality.calls()), (0, 0));
                } else {
                    assert!(fixture.fast.calls() > 0, "{case}");
                }
                assert_eq!(root_files(&fixture.root_path), before, "{case}");
                assert!(!fixture.parent.path().join("no-models").exists());
                assert!(!fixture.parent.path().join("no-catalog").exists());
            }
        }
    });
}

#[test]
fn authority_repair_from_source_keeps_its_original_parent_when_publication_races_inference() {
    run_test_with_cx(|cx| async move {
        for (topology, complete_quality) in [(Topology::Full, false), (Topology::Partial, true)] {
            let fixture = repair_fixture(&cx, topology, NativeBuildPrecision::F16).await;
            let retained = fixture.receipt.open(&cx, IMAGE_BUDGET).unwrap();
            let winner = build(
                &cx,
                &fixture.parent.path().join("winner-work"),
                Topology::Full,
                3,
                (&fixture.fast, &fixture.quality),
                documents("concurrent-winner"),
            )
            .await;
            fixture.fast.reset();
            fixture.quality.reset();
            damage_repair_component(&fixture, &retained, GenerationComponentRole::Vector, false);
            damage_repair_component(&fixture, &retained, GenerationComponentRole::Ann, false);
            let mut runtime = source_repair_runtime(&fixture, "losing-source-repair");
            runtime.cli_input.complete_quality = complete_quality;
            let winner_path = fixture.parent.path().join("winner.json");
            let mut published = None;
            let mut output = Vec::new();
            let repair =
                runtime.run_authority_repair_with_writer_and_loader(&cx, &mut output, |tier| {
                    if published.is_none() {
                        published = Some(publish(
                            &cx,
                            &fixture.root,
                            &fixture.root_path,
                            &winner_path,
                            &winner,
                            Topology::Full,
                            Some(&retained),
                            0x95,
                        ));
                    }
                    let provider: Arc<dyn Embedder> = match tier {
                        EmbedderTierTag::Fast => fixture.fast.clone(),
                        EmbedderTierTag::Quality => fixture.quality.clone(),
                    };
                    ready(Ok(provider))
                });
            let error = Box::pin(repair).await.unwrap_err();
            assert!(output.is_empty());
            let rendered = output_error_from(&error);
            let knowledge = rendered.authority_publication.as_ref().unwrap();
            assert_eq!(knowledge["publication"], "not_committed");
            let loser_path = runtime.cli_input.authority_output_receipt.as_ref().unwrap();
            assert_eq!(knowledge["receipt"], serde_json::json!(loser_path));
            let loser = NativeGenerationReceipt::read(loser_path).unwrap();
            assert_eq!(
                loser.recovery_attempt().unwrap().expected,
                retained.retained_snapshot().authority_pair()
            );
            let winner = published.expect("the source was admitted before model loading");
            assert_ne!(loser.authority, winner.authority);
            assert!(loser.open(&cx, IMAGE_BUDGET).is_err());
            let current = winner.open(&cx, IMAGE_BUDGET).unwrap();
            for document in current.source_documents(&cx, IMAGE_BUDGET).unwrap() {
                assert_eq!(document.metadata["version"], "concurrent-winner");
            }
            fixture.fast.reset();
            fixture.quality.reset();
            let before = root_files(&fixture.root_path);
            let mut retry = source_repair_runtime(&fixture, "stale-source-retry");
            retry.cli_input.complete_quality = complete_quality;
            let (result, loads) = repair_from_source(&cx, &retry, &fixture, &mut output).await;
            assert!(result.is_err());
            assert!(loads.is_empty());
            assert!(output.is_empty());
            assert_no_repair_outputs(&retry);
            assert_eq!(root_files(&fixture.root_path), before);
            assert_model_free(&fixture);
        }
    });
}

#[test]
fn authority_repair_from_source_quality_selection_does_not_use_an_unavailable_fast_model() {
    run_test_with_cx(|cx| async move {
        let fixture = repair_fixture(&cx, Topology::Quality, NativeBuildPrecision::F32).await;
        let retained = fixture.receipt.open(&cx, IMAGE_BUDGET).unwrap();
        damage_repair_component(&fixture, &retained, GenerationComponentRole::Vector, false);
        let before = root_files(&fixture.root_path);
        let runtime = source_repair_runtime(&fixture, "missing-quality-producer");
        let mut output = Vec::new();
        let result = runtime
            .run_authority_repair_with_writer(&cx, &mut output)
            .await;
        assert!(matches!(
            result,
            Err(SearchError::InvalidConfig { ref field, ref value, .. })
                if field == "indexing.quality_model" && value == "unavailable-quality"
        ));
        assert!(output.is_empty());
        assert_no_repair_outputs(&runtime);
        assert_eq!(root_files(&fixture.root_path), before);
        assert_model_free(&fixture);
    });
}
