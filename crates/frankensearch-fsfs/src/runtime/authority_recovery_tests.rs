//! Recover genuine saved publication permits without publishing another
//! generation, loading models, or substituting a subsequently observed head.

use std::collections::BTreeMap;
use std::io;
use std::os::unix::fs::PermissionsExt as _;

use frankensearch_core::generation::GenerationComponentRole;
use frankensearch_index::generation_root::generation_reader::component_object_name_v1;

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
