//! Restore real authenticated ancestors under fresh authority sequences while
//! retaining their original components, producers, source and retrieval policy.

use std::collections::BTreeMap;
use std::io;
use std::os::unix::fs::PermissionsExt as _;

use frankensearch_core::generation::{ActivationManifest, GenerationComponentRole};
use frankensearch_index::generation_root::generation_reader::{
    activation_manifest_name_v1, component_object_name_v1,
};
use frankensearch_index::native_hnsw::HnswParams;

use crate::config::DegradationOverrideMode;
use crate::output_schema::output_error_from;

use super::*;

fn rollback_runtime(fixture: &Fixture, current: &Path, target: &Path, output: &str) -> FsfsRuntime {
    let mut runtime = fixture.runtime(None, "unused", 10);
    runtime.cli_input = CliInput {
        command: CliCommand::Rollback,
        authority_receipt: Some(current.to_path_buf()),
        authority_target_receipt: Some(target.to_path_buf()),
        authority_output_receipt: Some(fixture.parent.path().join(output)),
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

fn changed_producers() -> (Arc<Producer>, Arc<Producer>) {
    let mut fast = Producer::new(EmbedderTierTag::Fast);
    fast.identity.producer.implementation_revision = "rollback-current-fast".to_owned();
    fast.identity.validate().unwrap();
    let mut quality = Producer::new(EmbedderTierTag::Quality);
    quality.identity.producer.implementation_revision = "rollback-current-quality".to_owned();
    quality.identity.validate().unwrap();
    (Arc::new(fast), Arc::new(quality))
}

async fn publish_current(
    cx: &Cx,
    fixture: &Fixture,
    topology: Topology,
    producers: (&Arc<Producer>, &Arc<Producer>),
) -> NativeGenerationReceipt {
    let previous = fixture.receipt.open(cx, IMAGE_BUDGET).unwrap();
    let primary: Arc<dyn Embedder> = if matches!(topology, Topology::Quality) {
        producers.1.clone()
    } else {
        producers.0.clone()
    };
    let retrieval = NativeBuildRetrieval::Hnsw {
        params: HnswParams {
            ef_search: 24,
            ..HnswParams::default()
        },
        seed: 91,
    };
    let mut builder = NativeIndexBuilder::new(
        fixture.parent.path().join("current-work"),
        ArtifactGenerationIdentityV1::new(2, [2; 16]).unwrap(),
        primary,
    )
    .unwrap()
    .with_fast_storage(NativeBuildPrecision::F32, retrieval)
    .add_documents(documents("current"));
    if matches!(topology, Topology::Full | Topology::Partial) {
        builder = builder
            .with_quality_embedder(producers.1.clone())
            .unwrap()
            .with_quality_storage(
                NativeBuildPrecision::F32,
                NativeBuildRetrieval::Hnsw {
                    params: HnswParams::default(),
                    seed: 93,
                },
            )
            .unwrap();
    }
    let checkpoint = CommitRange { low: 1, high: 6 };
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
    let receipt = publish(
        cx,
        &fixture.root,
        &fixture.root_path,
        &fixture.parent.path().join("current.json"),
        &built,
        topology,
        Some(&previous),
        0x81,
    );
    producers.0.reset();
    producers.1.reset();
    receipt
}

fn root_files(root: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    fs::read_dir(root)
        .unwrap()
        .map(|entry| {
            let path = entry.unwrap().path();
            (path.clone(), fs::read(path).unwrap())
        })
        .collect()
}

fn assert_old_components(before: &BTreeMap<PathBuf, Vec<u8>>) {
    for (path, bytes) in before {
        if !matches!(
            path.file_name().and_then(|name| name.to_str()),
            Some("AUTHORITY" | "LOCK")
        ) {
            assert_eq!(fs::read(path).unwrap(), *bytes, "{}", path.display());
        }
    }
}

fn assert_no_models(fixture: &Fixture, producers: (&Arc<Producer>, &Arc<Producer>)) {
    assert_eq!((fixture.fast.calls(), fixture.quality.calls()), (0, 0));
    assert_eq!((producers.0.calls(), producers.1.calls()), (0, 0));
    assert!(!fixture.parent.path().join("no-models").exists());
    assert!(!fixture.parent.path().join("no-catalog").exists());
}

fn assert_same_components(
    cx: &Cx,
    restored: &NativeGenerationSnapshot,
    target: &NativeGenerationSnapshot,
) {
    assert_eq!(
        restored.retained_snapshot().manifest().components(),
        target.retained_snapshot().manifest().components()
    );
    assert_eq!(
        restored.metadata().commit_range,
        target.metadata().commit_range
    );
    assert_eq!(restored.topology(), target.topology());
    assert_eq!(
        restored.retrieval_configuration(),
        target.retrieval_configuration()
    );
    assert_eq!(
        restored.quality_retrieval_configuration(),
        target.quality_retrieval_configuration()
    );
    assert_eq!(
        serde_json::to_value(restored.source_documents(cx, IMAGE_BUDGET).unwrap()).unwrap(),
        serde_json::to_value(target.source_documents(cx, IMAGE_BUDGET).unwrap()).unwrap()
    );
}

fn corrupt_immutable(path: &Path) -> Vec<u8> {
    let mut bytes = fs::read(path).unwrap();
    *bytes.last_mut().unwrap() ^= 1;
    fs::set_permissions(path, fs::Permissions::from_mode(0o600)).unwrap();
    fs::write(path, &bytes).unwrap();
    fs::set_permissions(path, fs::Permissions::from_mode(0o400)).unwrap();
    bytes
}

async fn stage_nonancestor(cx: &Cx, fixture: &Fixture) -> PathBuf {
    let built = build(
        cx,
        &fixture.parent.path().join("branch-work"),
        Topology::Fast,
        1,
        (&fixture.fast, &fixture.quality),
        documents("unselected-branch"),
    )
    .await;
    let candidate = built
        .candidate(
            [0x82; 16],
            None,
            GenerationAuthorityActionV1::Activate,
            [0x82; 32],
        )
        .unwrap();
    built.validate_candidate(cx, &candidate).unwrap();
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
        GenerationPublisherV1::new(&fixture.root, ROOT_ID, [0x82; 16], PROFILE).unwrap();
    let permit = publisher
        .prepare_attempt(
            &candidate,
            ExpectedAuthorityPairV1::default(),
            [0x83; 16],
            [0x84; 16],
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
    let path = fixture.parent.path().join("nonancestor.json");
    receipt.write_new(&path).unwrap();
    fixture.fast.reset();
    fixture.quality.reset();
    path
}

struct BrokenOutput;

impl io::Write for BrokenOutput {
    fn write(&mut self, _: &[u8]) -> io::Result<usize> {
        Err(io::Error::new(
            io::ErrorKind::BrokenPipe,
            "private-rollback-output-transport-detail",
        ))
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[test]
fn authority_rollback_restores_all_topologies_and_independent_producers_and_retrieval() {
    run_test_with_cx(|cx| async move {
        for topology in [
            Topology::Fast,
            Topology::Quality,
            Topology::Full,
            Topology::Partial,
        ] {
            let fixture = Fixture::new(&cx, topology).await;
            let original = fixture.receipt.open(&cx, IMAGE_BUDGET).unwrap();
            let providers = changed_producers();
            let current =
                publish_current(&cx, &fixture, topology, (&providers.0, &providers.1)).await;
            let current_reader = current.open(&cx, IMAGE_BUDGET).unwrap();
            let current_path = fixture.parent.path().join("current.json");
            let original_bytes = fs::read(&fixture.receipt_path).unwrap();
            let current_bytes = fs::read(&current_path).unwrap();
            assert_ne!(current.identity, fixture.receipt.identity);
            assert_ne!(
                current_reader.retrieval_configuration(),
                original.retrieval_configuration()
            );
            if current.quality_identity.is_some() {
                assert_ne!(current.quality_identity, fixture.receipt.quality_identity);
                assert_ne!(
                    current_reader.quality_retrieval_configuration(),
                    original.quality_retrieval_configuration()
                );
            }
            let before = root_files(&fixture.root_path);
            let runtime = rollback_runtime(
                &fixture,
                &current_path,
                &fixture.receipt_path,
                "restored.json",
            );
            let mut output = Vec::new();
            runtime
                .run_authority_rollback_with_writer(&cx, &mut output)
                .unwrap();
            let data = payload(&output);
            assert_eq!(data["publication"], "committed");
            assert_eq!(data["serving"], "activated");
            assert_eq!(data["authority_changed"], true);
            assert_eq!(data["model_inference"], false);
            assert_eq!(data["current_admission"], "complete_generation");
            assert_eq!(data["replaces"], serde_json::json!(current.authority));
            assert_eq!(
                data["restores"],
                serde_json::json!(fixture.receipt.authority)
            );
            assert_eq!(
                data["generation"],
                serde_json::json!(fixture.receipt.generation)
            );
            assert_eq!(
                data["source_checkpoint"],
                serde_json::json!(original.metadata().commit_range)
            );
            let path = runtime.cli_input.authority_output_receipt.as_ref().unwrap();
            let restored = NativeGenerationReceipt::read(path).unwrap();
            assert_eq!(
                restored.authority().unwrap().sequence,
                current.authority().unwrap().sequence + 1
            );
            assert_eq!(restored.generation, fixture.receipt.generation);
            assert_eq!(restored.identity, fixture.receipt.identity);
            assert_eq!(restored.quality_identity, fixture.receipt.quality_identity);
            assert_eq!(
                restored.quality_documents,
                fixture.receipt.quality_documents
            );
            assert_eq!(
                restored.recovery_attempt().unwrap().expected,
                current_reader.retained_snapshot().authority_pair()
            );
            let restored_reader = restored.open(&cx, IMAGE_BUDGET).unwrap();
            assert_same_components(&cx, &restored_reader, &original);
            assert_eq!(
                restored_reader.retained_snapshot().manifest().predecessor(),
                Some(current.authority().unwrap())
            );
            match restored_reader.retained_snapshot().manifest() {
                ActivationManifest::V1(manifest) => {
                    assert_eq!(manifest.action, GenerationAuthorityActionV1::Rollback);
                }
                ActivationManifest::V2(manifest) => {
                    assert_eq!(manifest.action, GenerationAuthorityActionV1::Rollback);
                }
            }
            assert_old_components(&before);
            assert_eq!(root_files(&fixture.root_path).len(), before.len() + 1);

            // Restore the graph-bearing generation through its old receipt.
            // Its artifact identity is retained even as authority advances again.
            let graph_runtime =
                rollback_runtime(&fixture, path, &current_path, "restored-graph.json");
            graph_runtime
                .run_authority_rollback_with_writer(&cx, &mut Vec::new())
                .unwrap();
            let graph = NativeGenerationReceipt::read(
                graph_runtime
                    .cli_input
                    .authority_output_receipt
                    .as_ref()
                    .unwrap(),
            )
            .unwrap();
            assert_eq!(
                graph.authority().unwrap().sequence,
                restored.authority().unwrap().sequence + 1
            );
            assert_eq!(graph.generation, current.generation);
            assert_eq!(graph.identity, current.identity);
            assert_eq!(graph.quality_identity, current.quality_identity);
            assert_same_components(
                &cx,
                &graph.open(&cx, IMAGE_BUDGET).unwrap(),
                &current_reader,
            );
            // Both old handles still own their exact original source images.
            assert_same_components(&cx, &restored_reader, &original);
            for document in current_reader.source_documents(&cx, IMAGE_BUDGET).unwrap() {
                assert_eq!(document.metadata["version"], "current");
            }
            assert_eq!(fs::read(&fixture.receipt_path).unwrap(), original_bytes);
            assert_eq!(fs::read(&current_path).unwrap(), current_bytes);
            assert_old_components(&before);
            assert_no_models(&fixture, (&providers.0, &providers.1));
        }
    });
}

#[test]
fn authority_rollback_refuses_foreign_nonancestor_overwrite_and_aggregate_budget_requests() {
    run_test_with_cx(|cx| async move {
        let fixture = Fixture::new(&cx, Topology::Fast).await;
        let original = fixture.receipt.open(&cx, IMAGE_BUDGET).unwrap();
        let branch_path = stage_nonancestor(&cx, &fixture).await;
        let providers = changed_producers();
        let current =
            publish_current(&cx, &fixture, Topology::Fast, (&providers.0, &providers.1)).await;
        let current_reader = current.open(&cx, IMAGE_BUDGET).unwrap();
        let current_path = fixture.parent.path().join("current.json");
        let foreign = Fixture::new(&cx, Topology::Fast).await;
        let before = root_files(&fixture.root_path);
        let foreign_before = root_files(&foreign.root_path);
        let original_bytes = fs::read(&fixture.receipt_path).unwrap();
        let current_bytes = fs::read(&current_path).unwrap();
        let occupied = fixture.parent.path().join("occupied.json");
        fs::write(&occupied, b"existing operator receipt").unwrap();
        let current_bytes_used = current_reader
            .retained_snapshot()
            .retained_image_bytes()
            .unwrap();
        let target_bytes_used = original.retained_snapshot().retained_image_bytes().unwrap();
        let individual_budget = current_bytes_used.max(target_bytes_used);
        assert!(individual_budget < current_bytes_used + target_bytes_used);
        for case in [
            "foreign-root",
            "nonancestor",
            "same-head",
            "aggregate-budget",
            "existing-output",
            "paused",
        ] {
            let mut runtime = rollback_runtime(
                &fixture,
                &current_path,
                &fixture.receipt_path,
                &format!("{case}.json"),
            );
            match case {
                "foreign-root" => {
                    runtime.cli_input.authority_target_receipt = Some(foreign.receipt_path.clone());
                }
                "nonancestor" => {
                    runtime.cli_input.authority_target_receipt = Some(branch_path.clone());
                }
                "same-head" => {
                    runtime.cli_input.authority_target_receipt = Some(current_path.clone());
                }
                "aggregate-budget" => {
                    // Either complete image fits individually; their required
                    // joint admission cannot fit this cap.
                    runtime.cli_input.authority_max_image_bytes =
                        Some(usize::try_from(individual_budget).unwrap());
                }
                "existing-output" => {
                    runtime.cli_input.authority_output_receipt = Some(occupied.clone());
                }
                "paused" => {
                    runtime.config.pressure.degradation_override =
                        DegradationOverrideMode::ForcePaused;
                }
                _ => unreachable!(),
            }
            let output_path = runtime.cli_input.authority_output_receipt.as_ref().unwrap();
            let output_before = fs::read(output_path).ok();
            let mut output = Vec::new();
            assert!(
                runtime
                    .run_authority_rollback_with_writer(&cx, &mut output)
                    .is_err(),
                "{case}"
            );
            assert!(output.is_empty(), "{case}");
            assert_eq!(fs::read(output_path).ok(), output_before, "{case}");
            assert_eq!(root_files(&fixture.root_path), before, "{case}");
            assert_eq!(root_files(&foreign.root_path), foreign_before, "{case}");
        }
        let cancelled = rollback_runtime(
            &fixture,
            &current_path,
            &fixture.receipt_path,
            "cancelled.json",
        );
        let mut output = Vec::new();
        cx.set_cancel_requested(true);
        let result = cancelled.run_authority_rollback_with_writer(&cx, &mut output);
        cx.set_cancel_requested(false);
        assert!(matches!(result, Err(SearchError::Cancelled { .. })));
        assert!(output.is_empty());
        assert!(
            !cancelled
                .cli_input
                .authority_output_receipt
                .as_ref()
                .unwrap()
                .exists()
        );
        assert_eq!(root_files(&fixture.root_path), before);
        assert_eq!(fs::read(&fixture.receipt_path).unwrap(), original_bytes);
        assert_eq!(fs::read(&current_path).unwrap(), current_bytes);
        assert_no_models(&fixture, (&providers.0, &providers.1));
    });
}

#[test]
fn authority_rollback_requires_explicit_damaged_current_permission_and_preserves_damaged_bytes() {
    run_test_with_cx(|cx| async move {
        let fixture = Fixture::new(&cx, Topology::Full).await;
        let original = fixture.receipt.open(&cx, IMAGE_BUDGET).unwrap();
        let providers = changed_producers();
        let current =
            publish_current(&cx, &fixture, Topology::Full, (&providers.0, &providers.1)).await;
        let current_reader = current.open(&cx, IMAGE_BUDGET).unwrap();
        let current_path = fixture.parent.path().join("current.json");
        let vector = current_reader
            .retained_snapshot()
            .manifest()
            .components()
            .iter()
            .find(|(role, _)| *role == GenerationComponentRole::Vector)
            .unwrap()
            .1;
        let damaged_path = fixture.root_path.join(component_object_name_v1(
            GenerationComponentRole::Vector,
            vector.sha256,
        ));
        let damaged_bytes = corrupt_immutable(&damaged_path);
        let before = root_files(&fixture.root_path);
        let mut runtime = rollback_runtime(
            &fixture,
            &current_path,
            &fixture.receipt_path,
            "repaired-selection.json",
        );
        let mut output = Vec::new();
        assert!(
            runtime
                .run_authority_rollback_with_writer(&cx, &mut output)
                .is_err()
        );
        assert!(output.is_empty());
        assert_eq!(root_files(&fixture.root_path), before);
        assert!(
            !runtime
                .cli_input
                .authority_output_receipt
                .as_ref()
                .unwrap()
                .exists()
        );
        runtime.cli_input.authority_allow_damaged_current = true;
        runtime
            .run_authority_rollback_with_writer(&cx, &mut output)
            .unwrap();
        let data = payload(&output);
        assert_eq!(data["publication"], "committed");
        assert_eq!(data["current_admission"], "control_manifest_only");
        assert_eq!(
            data["generation"],
            serde_json::json!(fixture.receipt.generation)
        );
        let restored = NativeGenerationReceipt::read(
            runtime.cli_input.authority_output_receipt.as_ref().unwrap(),
        )
        .unwrap();
        assert_eq!(
            restored.authority().unwrap().sequence,
            current.authority().unwrap().sequence + 1
        );
        assert_same_components(&cx, &restored.open(&cx, IMAGE_BUDGET).unwrap(), &original);
        assert_eq!(fs::read(&damaged_path).unwrap(), damaged_bytes);
        assert_old_components(&before);
        for document in current_reader.source_documents(&cx, IMAGE_BUDGET).unwrap() {
            assert_eq!(document.metadata["version"], "current");
        }
        assert_no_models(&fixture, (&providers.0, &providers.1));
    });
}

#[test]
fn authority_rollback_damaged_current_permission_never_bypasses_control_authentication() {
    run_test_with_cx(|cx| async move {
        let fixture = Fixture::new(&cx, Topology::Fast).await;
        let providers = changed_producers();
        let current =
            publish_current(&cx, &fixture, Topology::Fast, (&providers.0, &providers.1)).await;
        let current_path = fixture.parent.path().join("current.json");
        let manifest_path = fixture.root_path.join(activation_manifest_name_v1(
            current.authority().unwrap().object_id,
        ));
        corrupt_immutable(&manifest_path);
        let before = root_files(&fixture.root_path);
        let mut runtime = rollback_runtime(
            &fixture,
            &current_path,
            &fixture.receipt_path,
            "must-not-publish.json",
        );
        runtime.cli_input.authority_allow_damaged_current = true;
        let mut output = Vec::new();
        assert!(
            runtime
                .run_authority_rollback_with_writer(&cx, &mut output)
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
        assert_no_models(&fixture, (&providers.0, &providers.1));
    });
}

#[test]
fn authority_rollback_broken_output_retains_committed_receipt_and_stale_input_cannot_repeat() {
    run_test_with_cx(|cx| async move {
        let fixture = Fixture::new(&cx, Topology::Partial).await;
        let original = fixture.receipt.open(&cx, IMAGE_BUDGET).unwrap();
        let providers = changed_producers();
        let current = publish_current(
            &cx,
            &fixture,
            Topology::Partial,
            (&providers.0, &providers.1),
        )
        .await;
        let current_path = fixture.parent.path().join("current.json");
        let mut runtime = rollback_runtime(
            &fixture,
            &current_path,
            &fixture.receipt_path,
            "committed.json",
        );
        let error = runtime
            .run_authority_rollback_with_writer(&cx, &mut BrokenOutput)
            .unwrap_err();
        let rendered = output_error_from(&error);
        let knowledge = rendered.authority_publication.as_ref().unwrap();
        assert_eq!(knowledge["publication"], "committed");
        assert_eq!(knowledge["serving"], "activated");
        assert_eq!(knowledge["reason"], "result_delivery_failed");
        assert_eq!(
            knowledge["generation"],
            serde_json::json!(fixture.receipt.generation)
        );
        let path = runtime.cli_input.authority_output_receipt.as_ref().unwrap();
        assert_eq!(knowledge["receipt"], serde_json::json!(path));
        let restored = NativeGenerationReceipt::read(path).unwrap();
        assert_eq!(
            knowledge["authority"],
            serde_json::json!(restored.authority)
        );
        assert_eq!(
            knowledge["authority_sequence"],
            current.authority().unwrap().sequence + 1
        );
        assert_same_components(&cx, &restored.open(&cx, IMAGE_BUDGET).unwrap(), &original);
        assert!(
            !serde_json::to_string(&rendered)
                .unwrap()
                .contains("private-rollback-output-transport-detail")
        );
        let before = root_files(&fixture.root_path);
        let receipt_bytes = fs::read(path).unwrap();
        let repeated_path = fixture.parent.path().join("stale-repeat.json");
        runtime.cli_input.authority_output_receipt = Some(repeated_path.clone());
        let mut output = Vec::new();
        assert!(
            runtime
                .run_authority_rollback_with_writer(&cx, &mut output)
                .is_err()
        );
        assert!(output.is_empty());
        assert!(!repeated_path.exists());
        assert_eq!(root_files(&fixture.root_path), before);
        assert_eq!(
            fs::read(fixture.parent.path().join("committed.json")).unwrap(),
            receipt_bytes
        );
        assert_no_models(&fixture, (&providers.0, &providers.1));
    });
}
