//! Exercise receipt-selected native appends through real immutable publications,
//! including per-tier reuse, bounded source input, and retained readers.

use std::collections::BTreeMap;
use std::io;

use frankensearch_index::native_hnsw::HnswParams;

use crate::config::DegradationOverrideMode;
use crate::output_schema::output_error_from;

use super::*;

pub(super) async fn append_fixture(cx: &Cx, topology: Topology, graph: bool) -> Fixture {
    let mut fixture = Fixture::new(cx, topology).await;
    if !graph {
        return fixture;
    }
    let original = fixture.receipt.open(cx, IMAGE_BUDGET).unwrap();
    let primary: Arc<dyn Embedder> = if matches!(topology, Topology::Quality) {
        fixture.quality.clone()
    } else {
        fixture.fast.clone()
    };
    let mut builder = NativeIndexBuilder::new(
        fixture.parent.path().join("graph-work"),
        ArtifactGenerationIdentityV1::new(2, [2; 16]).unwrap(),
        primary,
    )
    .unwrap()
    .with_fast_storage(
        NativeBuildPrecision::F32,
        NativeBuildRetrieval::Hnsw {
            params: HnswParams {
                ef_search: 24,
                ..HnswParams::default()
            },
            seed: 91,
        },
    )
    .add_documents(documents("original"));
    if matches!(topology, Topology::Full | Topology::Partial) {
        builder = builder
            .with_quality_embedder(fixture.quality.clone())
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
    fixture.receipt_path = fixture.parent.path().join("graph.json");
    fixture.receipt = publish(
        cx,
        &fixture.root,
        &fixture.root_path,
        &fixture.receipt_path,
        &built,
        topology,
        Some(&original),
        0x91,
    );
    fixture.fast.reset();
    fixture.quality.reset();
    fixture
}

fn append_runtime(fixture: &Fixture, label: &str, input: &Path) -> FsfsRuntime {
    let mut runtime = fixture.runtime(None, "unused", 10);
    runtime.cli_input = CliInput {
        command: CliCommand::AppendBatch,
        authority_receipt: Some(fixture.receipt_path.clone()),
        authority_work_dir: Some(fixture.parent.path().join(format!("{label}-work"))),
        authority_output_receipt: Some(fixture.parent.path().join(format!("{label}.json"))),
        authority_source_high: Some(20),
        input_file: Some(input.to_path_buf()),
        format: OutputFormat::Json,
        ..CliInput::default()
    };
    runtime.config.indexing.fast_model = "unavailable-configured-fast".to_owned();
    runtime.config.indexing.quality_model = "unavailable-configured-quality".to_owned();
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

async fn run_append<W: io::Write>(
    cx: &Cx,
    runtime: &FsfsRuntime,
    fixture: &Fixture,
    output: &mut W,
) -> (SearchResult<()>, Vec<EmbedderTierTag>) {
    let mut loads = Vec::new();
    let append = runtime.run_authority_append_with_writer_and_loader(cx, output, |tier| {
        loads.push(tier);
        let provider: Arc<dyn Embedder> = match tier {
            EmbedderTierTag::Fast => fixture.fast.clone(),
            EmbedderTierTag::Quality => fixture.quality.clone(),
        };
        ready(Ok(provider))
    });
    let result = Box::pin(append).await;
    (result, loads)
}

fn write_rows(path: &Path, rows: &[serde_json::Value]) {
    let mut bytes = Vec::new();
    for row in rows {
        serde_json::to_writer(&mut bytes, row).unwrap();
        bytes.push(b'\n');
    }
    fs::write(path, bytes).unwrap();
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

fn assert_no_new_outputs(runtime: &FsfsRuntime) {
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

fn assert_no_legacy_files(fixture: &Fixture) {
    assert!(!fixture.parent.path().join("no-models").exists());
    assert!(!fixture.parent.path().join("no-catalog").exists());
}

struct BrokenOutput;

impl io::Write for BrokenOutput {
    fn write(&mut self, _: &[u8]) -> io::Result<usize> {
        Err(io::Error::new(
            io::ErrorKind::BrokenPipe,
            "private-append-output-transport-detail",
        ))
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[test]
fn authority_append_preserves_all_topologies_retrieval_and_exact_source_with_per_tier_reuse() {
    run_test_with_cx(|cx| async move {
        for topology in [
            Topology::Fast,
            Topology::Quality,
            Topology::Full,
            Topology::Partial,
        ] {
            for graph in [false, true] {
                let fixture = append_fixture(&cx, topology, graph).await;
                let retained = fixture.receipt.open(&cx, IMAGE_BUDGET).unwrap();
                let old_source = retained.source_documents(&cx, IMAGE_BUDGET).unwrap();
                let old_receipt = fs::read(&fixture.receipt_path).unwrap();
                let before = root_files(&fixture.root_path);
                let raw_text = format!(
                    "{}尾巴 Å e\u{301} <literal-tag> uniquefinaltoken",
                    "raw introduction ".repeat(700)
                );
                let garden = old_source.iter().find(|row| row.id == "garden").unwrap();
                let input = fixture.parent.path().join("input.jsonl");
                write_rows(
                    &input,
                    &[
                        serde_json::json!({
                            "id": "ordinary", "text": "discarded duplicate input"
                        }),
                        serde_json::json!({
                            "id": "fast-leader",
                            "content": "fast-anchor retry guidance",
                            "title": "Updated source title",
                            "metadata": {"edition": "new"}
                        }),
                        serde_json::json!({
                            "id": "ordinary", "content": "ordinary-anchor revised source"
                        }),
                        serde_json::json!({
                            "id": "quality-leader", "content": "quality-anchor revised source"
                        }),
                        serde_json::json!({"id": "fresh", "text": raw_text}),
                        serde_json::to_value(garden).unwrap(),
                    ],
                );
                let runtime = append_runtime(&fixture, "updated", &input);
                let mut output = Vec::new();
                let (result, loads) = run_append(&cx, &runtime, &fixture, &mut output).await;
                result.unwrap();
                let expected_loads = match topology {
                    Topology::Fast => vec![EmbedderTierTag::Fast],
                    Topology::Quality => vec![EmbedderTierTag::Quality],
                    Topology::Full | Topology::Partial => {
                        vec![EmbedderTierTag::Fast, EmbedderTierTag::Quality]
                    }
                };
                assert_eq!(loads, expected_loads);
                let expected_inferences = match topology {
                    Topology::Fast => (3, 0),
                    Topology::Quality => (0, 3),
                    Topology::Full => (3, 3),
                    Topology::Partial => (3, 1),
                };
                assert_eq!(
                    (fixture.fast.calls(), fixture.quality.calls()),
                    expected_inferences,
                    "only final changed content is inferred, independently in covered tiers"
                );
                let data = payload(&output);
                assert_eq!(data["publication"], "committed");
                assert_eq!(data["serving"], "activated");
                assert_eq!(data["appended"], 1);
                assert_eq!(data["updated"], 4);
                assert_eq!(data["edited_ids"], 5);
                assert_eq!(data["documents"], 5);
                assert_eq!(data["model_execution"], "admitted");
                assert_eq!(data["output_receipt_written"], true);
                assert_eq!(data["topology"], fixture.receipt.topology_name());
                let next = NativeGenerationReceipt::read(
                    runtime.cli_input.authority_output_receipt.as_ref().unwrap(),
                )
                .unwrap();
                assert_eq!(next.identity, fixture.receipt.identity);
                assert_eq!(next.quality_identity, fixture.receipt.quality_identity);
                assert_eq!(next.quality_documents, fixture.receipt.quality_documents);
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
                let reopened = next.open(&cx, IMAGE_BUDGET).unwrap();
                assert_eq!(next.topology_name(), fixture.receipt.topology_name());
                assert_eq!(
                    reopened.retrieval_configuration(),
                    retained.retrieval_configuration()
                );
                assert_eq!(
                    reopened.quality_retrieval_configuration(),
                    retained.quality_retrieval_configuration()
                );
                assert_eq!(
                    reopened.metadata().commit_range,
                    CommitRange {
                        low: retained.metadata().commit_range.low,
                        high: 20
                    }
                );
                let sources = reopened.source_documents(&cx, IMAGE_BUDGET).unwrap();
                let fresh = sources
                    .iter()
                    .find(|document| document.id == "fresh")
                    .unwrap();
                assert_eq!(fresh.content, raw_text);
                let metadata = sources
                    .iter()
                    .find(|document| document.id == "fast-leader")
                    .unwrap();
                assert_eq!(metadata.title.as_deref(), Some("Updated source title"));
                assert_eq!(
                    metadata.metadata.get("edition").map(String::as_str),
                    Some("new")
                );
                assert!(!metadata.metadata.contains_key("version"));
                let ordinary = sources
                    .iter()
                    .find(|document| document.id == "ordinary")
                    .unwrap();
                assert_eq!(ordinary.content, "ordinary-anchor revised source");
                assert!(ordinary.title.is_none());
                assert!(ordinary.metadata.is_empty());
                assert_eq!(
                    reopened
                        .search_lexical_text(&cx, "uniquefinaltoken", 10)
                        .await
                        .unwrap()[0]
                        .doc_id,
                    "fresh"
                );
                assert!(
                    retained
                        .search_lexical_text(&cx, "uniquefinaltoken", 10)
                        .await
                        .unwrap()
                        .is_empty()
                );
                if matches!(topology, Topology::Partial) {
                    assert_eq!(
                        reopened.partial_quality_document_ids(&cx).unwrap(),
                        ["quality-leader"]
                    );
                    assert_eq!(data["quality_documents"], 1);
                }
                assert_eq!(
                    serde_json::to_value(retained.source_documents(&cx, IMAGE_BUDGET).unwrap())
                        .unwrap(),
                    serde_json::to_value(old_source).unwrap()
                );
                assert_eq!(fs::read(&fixture.receipt_path).unwrap(), old_receipt);
                assert_old_components(&before);
                assert_no_legacy_files(&fixture);
            }
        }
    });
}

#[test]
fn mixed_authority_mutations_publish_one_successor_from_the_final_operation_per_id() {
    run_test_with_cx(|cx| async move {
        for topology in [Topology::Full, Topology::Partial] {
            let fixture = append_fixture(&cx, topology, true).await;
            let retained = fixture.receipt.open(&cx, IMAGE_BUDGET).unwrap();
            let input = fixture.parent.path().join("changes.jsonl");
            write_rows(
                &input,
                &[
                    serde_json::json!({"op":"upsert","id":"garden","content":"superseded"}),
                    serde_json::json!({"op":"delete","id":"garden"}),
                    serde_json::json!({"op":"delete","id":"absent"}),
                    serde_json::json!({"op":"delete","id":"quality-leader"}),
                    serde_json::json!({"op":"upsert","id":"quality-leader","content":"quality-anchor retry resilience","title":"Moved"}),
                    serde_json::json!({"op":"upsert","id":"garden-renamed","text":"renamed flower cultivation"}),
                ],
            );
            let mut runtime = append_runtime(&fixture, "mixed", &input);
            runtime.cli_input.authority_mutations = true;
            let mut output = Vec::new();
            let (result, _) = run_append(&cx, &runtime, &fixture, &mut output).await;
            result.unwrap();
            let data = payload(&output);
            assert_eq!(data["appended"], 1);
            assert_eq!(data["updated"], 1);
            assert_eq!(data["deleted"], 1);
            assert_eq!(data["edited_ids"], 3);
            let next = NativeGenerationReceipt::read(
                runtime.cli_input.authority_output_receipt.as_ref().unwrap(),
            )
            .unwrap();
            assert_eq!(
                next.authority().unwrap().sequence,
                retained.authority().sequence + 1
            );
            assert_eq!(
                next.recovery_attempt().unwrap().expected,
                retained.retained_snapshot().authority_pair()
            );
            let active = next.open(&cx, IMAGE_BUDGET).unwrap();
            assert_eq!(active.metadata().total_documents, 4);
            assert_eq!(
                active.retrieval_configuration(),
                retained.retrieval_configuration()
            );
            assert!(
                active
                    .source_document(&cx, "garden", IMAGE_BUDGET)
                    .unwrap()
                    .is_none()
            );
            assert_eq!(
                active
                    .search_lexical_text(&cx, "cultivation", 10)
                    .await
                    .unwrap()
                    .iter()
                    .map(|hit| hit.doc_id.as_str())
                    .collect::<Vec<_>>(),
                ["garden-renamed"]
            );
            assert_eq!(
                active
                    .source_document(&cx, "quality-leader", IMAGE_BUDGET)
                    .unwrap()
                    .unwrap()
                    .title
                    .as_deref(),
                Some("Moved")
            );
            if matches!(topology, Topology::Partial) {
                assert_eq!(
                    active.partial_quality_document_ids(&cx).unwrap(),
                    ["quality-leader"]
                );
            }
            assert!(
                retained
                    .source_document(&cx, "garden-renamed", IMAGE_BUDGET)
                    .unwrap()
                    .is_none()
            );
            assert!(
                retained
                    .source_document(&cx, "garden", IMAGE_BUDGET)
                    .unwrap()
                    .is_some()
            );
            assert_no_legacy_files(&fixture);
        }
    });
}

#[test]
fn mixed_authority_mutations_apply_metadata_and_explicit_coverage_transitions_without_models() {
    run_test_with_cx(|cx| async move {
        let fixture = Fixture::new(&cx, Topology::Partial).await;
        let input = fixture.parent.path().join("prune.jsonl");
        write_rows(
            &input,
            &[
                serde_json::json!({"op":"upsert","id":"quality-leader","content":"discarded changed body"}),
                serde_json::json!({"op":"delete","id":"quality-leader"}),
                serde_json::json!({"op":"upsert","id":"garden","content":"garden flower cultivation","metadata":{"editable":"yes"}}),
            ],
        );
        let mut runtime = append_runtime(&fixture, "pruned", &input);
        runtime.cli_input.authority_mutations = true;
        let before = root_files(&fixture.root_path);
        let mut output = Vec::new();
        let (denied, loads) = run_append(&cx, &runtime, &fixture, &mut output).await;
        assert!(
            matches!(denied, Err(SearchError::InvalidConfig { field, .. }) if field == "append_batch.authority_coverage")
        );
        assert!(loads.is_empty());
        assert!(output.is_empty());
        assert_no_new_outputs(&runtime);
        assert_eq!(before, root_files(&fixture.root_path));

        runtime.cli_input.authority_allow_coverage_transition = true;
        let (result, loads) = run_append(&cx, &runtime, &fixture, &mut output).await;
        result.unwrap();
        assert!(loads.is_empty());
        let data = payload(&output);
        assert_eq!(data["deleted"], 1);
        assert_eq!(data["updated"], 1);
        let next = NativeGenerationReceipt::read(
            runtime.cli_input.authority_output_receipt.as_ref().unwrap(),
        )
        .unwrap();
        assert_eq!(
            next.topology(),
            frankensearch::native_ann::NativeGenerationTopology::FastOnly
        );
        let active = next.open(&cx, IMAGE_BUDGET).unwrap();
        assert_eq!(active.metadata().total_documents, 3);
        let garden = active
            .source_document(&cx, "garden", IMAGE_BUDGET)
            .unwrap()
            .unwrap();
        assert_eq!(garden.metadata["editable"], "yes");
        assert!(
            active
                .source_document(&cx, "quality-leader", IMAGE_BUDGET)
                .unwrap()
                .is_none()
        );
    });
}

#[test]
fn authority_mutation_feeds_publish_the_checkpoint_for_empty_and_absent_only_batches() {
    run_test_with_cx(|cx| async move {
        for input_bytes in ["", "{\"op\":\"delete\",\"id\":\"absent\"}\n"] {
            let fixture = Fixture::new(&cx, Topology::Fast).await;
            let input = fixture.parent.path().join("watermark.jsonl");
            fs::write(&input, input_bytes).unwrap();
            let mut runtime = append_runtime(&fixture, "watermark", &input);
            runtime.cli_input.authority_mutations = true;
            let mut output = Vec::new();
            let (result, loads) = run_append(&cx, &runtime, &fixture, &mut output).await;
            result.unwrap();
            assert!(loads.is_empty());
            let data = payload(&output);
            assert_eq!(data["publication"], "committed");
            assert_eq!(data["edited_ids"], 0);
            let next = NativeGenerationReceipt::read(
                runtime.cli_input.authority_output_receipt.as_ref().unwrap(),
            )
            .unwrap();
            let active = next.open(&cx, IMAGE_BUDGET).unwrap();
            assert_eq!(active.metadata().commit_range.high, 20);
            assert_eq!(active.metadata().total_documents, 4);
        }
    });
}

#[test]
fn authority_append_empty_input_preserves_the_original_receipt_without_loading_or_staging() {
    run_test_with_cx(|cx| async move {
        let fixture = Fixture::new(&cx, Topology::Full).await;
        let input = fixture.parent.path().join("empty.jsonl");
        fs::write(&input, b"\n \t\n").unwrap();
        let runtime = append_runtime(&fixture, "empty", &input);
        let before = root_files(&fixture.root_path);
        let receipt_bytes = fs::read(&fixture.receipt_path).unwrap();
        let mut output = Vec::new();
        let (result, loads) = run_append(&cx, &runtime, &fixture, &mut output).await;
        result.unwrap();
        let data = payload(&output);
        assert_eq!(data["publication"], "unchanged");
        assert_eq!(data["generation_changed"], false);
        assert_eq!(data["output_receipt_written"], false);
        assert_eq!(data["model_execution"], "not_required");
        assert_eq!(data["appended"], 0);
        assert_eq!(data["updated"], 0);
        assert_eq!(data["edited_ids"], 0);
        assert_eq!(data["receipt"], serde_json::json!(fixture.receipt_path));
        assert!(loads.is_empty());
        assert_eq!((fixture.fast.calls(), fixture.quality.calls()), (0, 0));
        assert_no_new_outputs(&runtime);
        assert_eq!(root_files(&fixture.root_path), before);
        assert_eq!(fs::read(&fixture.receipt_path).unwrap(), receipt_bytes);
        assert_no_legacy_files(&fixture);
    });
}

#[test]
fn authority_append_refuses_invalid_input_limits_and_pause_before_models_or_staging() {
    run_test_with_cx(|cx| async move {
        let fixture = Fixture::new(&cx, Topology::Full).await;
        let selected = fixture.receipt.open(&cx, IMAGE_BUDGET).unwrap();
        let stored = selected.source_documents(&cx, IMAGE_BUDGET).unwrap();
        let retained_bytes: usize = stored
            .iter()
            .map(|document| {
                document.id.len()
                    + document.content.len()
                    + document.title.as_ref().map_or(0, String::len)
                    + serde_json::to_vec(&document.metadata).unwrap().len()
            })
            .sum();
        let before = root_files(&fixture.root_path);
        let receipt_bytes = fs::read(&fixture.receipt_path).unwrap();
        for case in [
            "invalid-overwritten",
            "both-aliases",
            "blank-id",
            "nul-id",
            "unknown-field",
            "source-budget",
            "final-source-budget",
            "image-budget",
            "backward",
            "paused",
            "metadata-only",
            "lexical-only",
            "embed-deferred",
            "configured-fast-only",
        ] {
            let input = fixture.parent.path().join(format!("{case}.jsonl"));
            let row = match case {
                "both-aliases" => serde_json::json!({"id":"new", "text":"one", "content":"two"}),
                "blank-id" => serde_json::json!({"id":" \t ", "content":"source"}),
                "nul-id" => serde_json::json!({"id":"bad\0id", "content":"source"}),
                "unknown-field" => {
                    serde_json::json!({"id":"new", "content":"source", "unexpected":true})
                }
                "final-source-budget" => {
                    serde_json::json!({"id":"new", "content":"source ".repeat(1024)})
                }
                _ => serde_json::json!({"id":"new", "content":"new bounded source"}),
            };
            if case == "invalid-overwritten" {
                fs::write(
                    &input,
                    "{\"id\":\"new\",\"content\":7}\n{\"id\":\"new\",\"content\":\"valid final record\"}\n",
                ).unwrap();
            } else {
                write_rows(&input, &[row]);
            }
            let mut runtime = append_runtime(&fixture, case, &input);
            match case {
                "source-budget" => runtime.cli_input.authority_max_source_bytes = Some(1),
                "final-source-budget" => {
                    runtime.cli_input.authority_max_source_bytes = Some(retained_bytes + 32);
                }
                "image-budget" => runtime.cli_input.authority_max_image_bytes = Some(1),
                "backward" => {
                    runtime.cli_input.authority_source_high =
                        Some(selected.metadata().commit_range.high - 1);
                }
                "paused" => {
                    runtime.config.pressure.degradation_override =
                        DegradationOverrideMode::ForcePaused;
                }
                "metadata-only" => {
                    runtime.config.pressure.degradation_override =
                        DegradationOverrideMode::ForceMetadataOnly;
                }
                "lexical-only" => {
                    runtime.config.pressure.degradation_override =
                        DegradationOverrideMode::ForceLexicalOnly;
                }
                "embed-deferred" => {
                    runtime.config.pressure.degradation_override =
                        DegradationOverrideMode::ForceEmbedDeferred;
                }
                "configured-fast-only" => runtime.config.search.fast_only = true,
                _ => {}
            }
            let policy_refusal = matches!(
                case,
                "paused"
                    | "metadata-only"
                    | "lexical-only"
                    | "embed-deferred"
                    | "configured-fast-only"
            );
            if matches!(case, "paused" | "metadata-only" | "lexical-only") {
                // These policies forbid the entire operation before input. A
                // deferred producer is needed only for a new or changed body.
                runtime.cli_input.input_file =
                    Some(fixture.parent.path().join("must-not-read.jsonl"));
            }
            let mut output = Vec::new();
            let (result, loads) = run_append(&cx, &runtime, &fixture, &mut output).await;
            let error = result.expect_err(case);
            if policy_refusal {
                assert!(
                    matches!(error, SearchError::InvalidConfig { ref field, .. } if field == "append_batch.authority_policy"),
                    "{case}: {error}"
                );
            }
            assert!(loads.is_empty(), "{case}");
            assert!(output.is_empty(), "{case}");
            assert_eq!(
                (fixture.fast.calls(), fixture.quality.calls()),
                (0, 0),
                "{case}"
            );
            assert_no_new_outputs(&runtime);
            assert_eq!(root_files(&fixture.root_path), before, "{case}");
            assert_eq!(
                fs::read(&fixture.receipt_path).unwrap(),
                receipt_bytes,
                "{case}"
            );
        }
        let input = fixture.parent.path().join("cancelled.jsonl");
        write_rows(
            &input,
            &[serde_json::json!({"id":"new", "content":"new source"})],
        );
        let runtime = append_runtime(&fixture, "cancelled", &input);
        let mut output = Vec::new();
        cx.set_cancel_requested(true);
        let (result, loads) = run_append(&cx, &runtime, &fixture, &mut output).await;
        cx.set_cancel_requested(false);
        assert!(matches!(result, Err(SearchError::Cancelled { .. })));
        assert!(loads.is_empty());
        assert!(output.is_empty());
        assert_no_new_outputs(&runtime);
        assert_eq!(root_files(&fixture.root_path), before);
        assert_no_legacy_files(&fixture);
    });
}

#[test]
fn authority_append_refuses_either_drifted_producer_before_any_inference_or_work() {
    run_test_with_cx(|cx| async move {
        let fixture = Fixture::new(&cx, Topology::Full).await;
        let input = fixture.parent.path().join("new.jsonl");
        write_rows(
            &input,
            &[serde_json::json!({"id":"new", "content":"new source"})],
        );
        let before = root_files(&fixture.root_path);
        for bad_tier in [EmbedderTierTag::Fast, EmbedderTierTag::Quality] {
            let mut changed = Producer::new(bad_tier);
            changed.identity.producer.implementation_revision =
                "incompatible-current-producer".to_owned();
            changed.identity.validate().unwrap();
            let changed = Arc::new(changed);
            let runtime = append_runtime(
                &fixture,
                if bad_tier == EmbedderTierTag::Fast {
                    "wrong-fast"
                } else {
                    "wrong-quality"
                },
                &input,
            );
            let mut loads = Vec::new();
            let mut output = Vec::new();
            let append =
                runtime.run_authority_append_with_writer_and_loader(&cx, &mut output, |tier| {
                    loads.push(tier);
                    let provider: Arc<dyn Embedder> = if tier == bad_tier {
                        changed.clone()
                    } else if tier == EmbedderTierTag::Quality {
                        fixture.quality.clone()
                    } else {
                        fixture.fast.clone()
                    };
                    ready(Ok(provider))
                });
            let result = Box::pin(append).await;
            assert!(result.is_err());
            assert!(loads.contains(&bad_tier));
            assert_eq!(changed.calls(), 0);
            assert_eq!((fixture.fast.calls(), fixture.quality.calls()), (0, 0));
            assert!(output.is_empty());
            assert_no_new_outputs(&runtime);
            assert_eq!(root_files(&fixture.root_path), before);
        }
        assert_no_legacy_files(&fixture);
    });
}

#[test]
fn authority_append_preserves_existing_destinations_and_refuses_stale_receipts_before_loading() {
    run_test_with_cx(|cx| async move {
        let fixture = Fixture::new(&cx, Topology::Fast).await;
        let input = fixture.parent.path().join("new.jsonl");
        write_rows(
            &input,
            &[serde_json::json!({"id":"new", "content":"new source"})],
        );
        let before = root_files(&fixture.root_path);
        for occupied_work in [false, true] {
            let mut runtime = append_runtime(
                &fixture,
                if occupied_work {
                    "work-occupied"
                } else {
                    "receipt-occupied"
                },
                &input,
            );
            let occupied = fixture.parent.path().join(if occupied_work {
                "occupied-work"
            } else {
                "occupied-receipt.json"
            });
            let sentinel = if occupied_work {
                fs::create_dir(&occupied).unwrap();
                runtime.cli_input.authority_work_dir = Some(occupied.clone());
                occupied.join("keep")
            } else {
                runtime.cli_input.authority_output_receipt = Some(occupied.clone());
                occupied.clone()
            };
            fs::write(&sentinel, b"operator-owned bytes").unwrap();
            let mut output = Vec::new();
            let (result, loads) = run_append(&cx, &runtime, &fixture, &mut output).await;
            assert!(result.is_err());
            assert!(loads.is_empty());
            assert!(output.is_empty());
            assert_eq!(fs::read(&sentinel).unwrap(), b"operator-owned bytes");
            assert_eq!(root_files(&fixture.root_path), before);
            if occupied_work {
                assert!(
                    !runtime
                        .cli_input
                        .authority_output_receipt
                        .as_ref()
                        .unwrap()
                        .exists()
                );
            } else {
                assert!(
                    !runtime
                        .cli_input
                        .authority_work_dir
                        .as_ref()
                        .unwrap()
                        .exists()
                );
            }
        }
        let winner = append_runtime(&fixture, "winner", &input);
        run_append(&cx, &winner, &fixture, &mut Vec::new())
            .await
            .0
            .unwrap();
        fixture.fast.reset();
        fixture.quality.reset();
        let selected = root_files(&fixture.root_path);
        let stale = append_runtime(&fixture, "stale", &input);
        let mut output = Vec::new();
        let (result, loads) = run_append(&cx, &stale, &fixture, &mut output).await;
        assert!(result.is_err());
        assert!(loads.is_empty());
        assert!(output.is_empty());
        assert_no_new_outputs(&stale);
        assert_eq!(root_files(&fixture.root_path), selected);
        assert_eq!((fixture.fast.calls(), fixture.quality.calls()), (0, 0));
        assert_no_legacy_files(&fixture);
    });
}

#[test]
fn authority_append_does_not_follow_a_winner_published_during_model_loading() {
    run_test_with_cx(|cx| async move {
        let fixture = Fixture::new(&cx, Topology::Fast).await;
        let original = fixture.receipt.open(&cx, IMAGE_BUDGET).unwrap();
        let expected = original.retained_snapshot().authority_pair();
        let built = build(
            &cx,
            &fixture.parent.path().join("winner-work"),
            Topology::Fast,
            2,
            (&fixture.fast, &fixture.quality),
            documents("concurrent-winner"),
        )
        .await;
        fixture.fast.reset();
        let winner_path = fixture.parent.path().join("winner.json");
        let input = fixture.parent.path().join("loser.jsonl");
        write_rows(
            &input,
            &[serde_json::json!({"id":"loser", "content":"losing source"})],
        );
        let runtime = append_runtime(&fixture, "loser", &input);
        let mut published = None;
        let mut output = Vec::new();
        let append = runtime.run_authority_append_with_writer_and_loader(&cx, &mut output, |_| {
            assert!(published.is_none());
            published = Some(publish(
                &cx,
                &fixture.root,
                &fixture.root_path,
                &winner_path,
                &built,
                Topology::Fast,
                Some(&original),
                0x94,
            ));
            ready(Ok(fixture.fast.clone() as Arc<dyn Embedder>))
        });
        let result = Box::pin(append).await;
        let error = result.unwrap_err();
        assert!(output.is_empty());
        let winner = published.expect("loader ran after original selection admission");
        let current = winner.open(&cx, IMAGE_BUDGET).unwrap();
        assert!(
            current
                .source_documents(&cx, IMAGE_BUDGET)
                .unwrap()
                .iter()
                .all(|document| document.id != "loser"
                    && document.metadata["version"] == "concurrent-winner")
        );
        assert!(
            original
                .source_documents(&cx, IMAGE_BUDGET)
                .unwrap()
                .iter()
                .all(|document| document.metadata["version"] == "original")
        );
        let rendered = output_error_from(&error);
        let knowledge = rendered
            .authority_publication
            .expect("losing publication knowledge");
        assert_eq!(knowledge["publication"], "not_committed");
        let loser_path = runtime.cli_input.authority_output_receipt.as_ref().unwrap();
        // Preparation validates the old declaration without reading the head.
        // The shared publisher durably saves it before the expected-pair fence
        // observes this winner, so even this losing attempt has an exact receipt.
        assert_eq!(knowledge["receipt"], serde_json::json!(loser_path));
        let loser = NativeGenerationReceipt::read(loser_path).unwrap();
        assert_eq!(loser.recovery_attempt().unwrap().expected, expected);
        assert_ne!(loser.authority, winner.authority);
        assert_no_legacy_files(&fixture);
    });
}

#[test]
fn authority_append_broken_output_keeps_a_committed_and_reopenable_receipt() {
    run_test_with_cx(|cx| async move {
        let fixture = Fixture::new(&cx, Topology::Partial).await;
        let retained = fixture.receipt.open(&cx, IMAGE_BUDGET).unwrap();
        let old_receipt = fs::read(&fixture.receipt_path).unwrap();
        let input = fixture.parent.path().join("new.jsonl");
        write_rows(
            &input,
            &[serde_json::json!({
                "id":"fresh", "content":"retry newly committed source",
                "title":"Saved source", "metadata":{"origin":"operator"}
            })],
        );
        let runtime = append_runtime(&fixture, "committed", &input);
        let (result, _) = run_append(&cx, &runtime, &fixture, &mut BrokenOutput).await;
        let rendered = output_error_from(&result.unwrap_err());
        let knowledge = rendered.authority_publication.as_ref().unwrap();
        assert_eq!(knowledge["publication"], "committed");
        assert_eq!(knowledge["serving"], "activated");
        assert_eq!(knowledge["reason"], "result_delivery_failed");
        let path = runtime.cli_input.authority_output_receipt.as_ref().unwrap();
        assert_eq!(knowledge["receipt"], serde_json::json!(path));
        let next = NativeGenerationReceipt::read(path).unwrap();
        assert_eq!(knowledge["generation"], serde_json::json!(next.generation));
        assert_eq!(
            next.authority().unwrap().sequence,
            fixture.receipt.authority().unwrap().sequence + 1
        );
        let reopened = next.open(&cx, IMAGE_BUDGET).unwrap();
        assert_eq!(reopened.metadata().total_documents, 5);
        assert_eq!(
            reopened.partial_quality_document_ids(&cx).unwrap(),
            ["quality-leader"]
        );
        assert_eq!(
            reopened
                .source_document(&cx, "fresh", IMAGE_BUDGET)
                .unwrap()
                .unwrap()
                .title
                .as_deref(),
            Some("Saved source")
        );
        assert_eq!(retained.metadata().total_documents, 4);
        assert!(
            retained
                .source_document(&cx, "fresh", IMAGE_BUDGET)
                .unwrap()
                .is_none()
        );
        assert_eq!(fs::read(&fixture.receipt_path).unwrap(), old_receipt);
        assert!(
            !serde_json::to_string(&rendered)
                .unwrap()
                .contains("private-append-output-transport-detail")
        );
        assert_no_legacy_files(&fixture);
    });
}

#[test]
fn authority_append_cancels_pending_primary_and_quality_loaders_before_staging() {
    struct PendingLifetime<'a>(&'a AtomicUsize);

    impl Drop for PendingLifetime<'_> {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    run_test_with_cx(|cx| async move {
        let fixture = Fixture::new(&cx, Topology::Full).await;
        let input = fixture.parent.path().join("pending-load.jsonl");
        write_rows(
            &input,
            &[serde_json::json!({"id":"new", "content":"new pending source"})],
        );
        let before = root_files(&fixture.root_path);
        let receipt_bytes = fs::read(&fixture.receipt_path).unwrap();
        for pending_tier in [EmbedderTierTag::Fast, EmbedderTierTag::Quality] {
            let request = Cx::for_testing();
            let mut runtime = append_runtime(
                &fixture,
                if pending_tier == EmbedderTierTag::Fast {
                    "pending-primary"
                } else {
                    "pending-quality"
                },
                &input,
            );
            runtime.config.pressure.degradation_override = DegradationOverrideMode::ForceFull;
            let pending_polls = AtomicUsize::new(0);
            let pending_drops = AtomicUsize::new(0);
            let mut loads = Vec::new();
            let mut output = Vec::new();
            let mut append = Box::pin(runtime.run_authority_append_with_writer_and_loader(
                &request,
                &mut output,
                |tier| {
                    loads.push(tier);
                    let polls = &pending_polls;
                    let drops = &pending_drops;
                    let provider: Arc<dyn Embedder> = match tier {
                        EmbedderTierTag::Fast => fixture.fast.clone(),
                        EmbedderTierTag::Quality => fixture.quality.clone(),
                    };
                    async move {
                        if tier == pending_tier {
                            let _lifetime = PendingLifetime(drops);
                            std::future::poll_fn(|_| {
                                polls.fetch_add(1, Ordering::SeqCst);
                                Poll::<SearchResult<Arc<dyn Embedder>>>::Pending
                            })
                            .await
                        } else {
                            Ok(provider)
                        }
                    }
                },
            ));
            // File admission is genuinely asynchronous. Drive it with the
            // runtime's waker until the selected loader has actually suspended.
            std::future::poll_fn(|task| {
                assert!(append.as_mut().poll(task).is_pending());
                if pending_polls.load(Ordering::SeqCst) > 0 {
                    Poll::Ready(())
                } else {
                    Poll::Pending
                }
            })
            .await;
            let polls_before_cancel = pending_polls.load(Ordering::SeqCst);
            assert_eq!(pending_drops.load(Ordering::SeqCst), 0);
            request.set_cancel_requested(true);
            let mut task = Context::from_waker(Waker::noop());
            let Poll::Ready(Err(error)) = append.as_mut().poll(&mut task) else {
                panic!("cancellation must finish a request with a suspended model loader");
            };
            assert!(matches!(error, SearchError::Cancelled { .. }));
            assert_eq!(pending_polls.load(Ordering::SeqCst), polls_before_cancel);
            assert_eq!(pending_drops.load(Ordering::SeqCst), 1);
            drop(append);
            assert_eq!(
                loads,
                if pending_tier == EmbedderTierTag::Fast {
                    vec![EmbedderTierTag::Fast]
                } else {
                    vec![EmbedderTierTag::Fast, EmbedderTierTag::Quality]
                }
            );
            assert!(output.is_empty());
            assert_eq!((fixture.fast.calls(), fixture.quality.calls()), (0, 0));
            assert_no_new_outputs(&runtime);
            assert_eq!(root_files(&fixture.root_path), before);
            assert_eq!(fs::read(&fixture.receipt_path).unwrap(), receipt_bytes);
        }
        assert_no_legacy_files(&fixture);
    });
}

#[test]
fn authority_source_replacement_deletes_omitted_ids_and_reuses_each_tier_in_all_topologies() {
    run_test_with_cx(|cx| async move {
        for topology in [
            Topology::Fast,
            Topology::Quality,
            Topology::Full,
            Topology::Partial,
        ] {
            for graph in [false, true] {
                let fixture = append_fixture(&cx, topology, graph).await;
                let retained = fixture.receipt.open(&cx, IMAGE_BUDGET).unwrap();
                let old_source = retained.source_documents(&cx, IMAGE_BUDGET).unwrap();
                let original_bytes = fs::read(&fixture.receipt_path).unwrap();
                let before = root_files(&fixture.root_path);
                let ordinary = old_source.iter().find(|row| row.id == "ordinary").unwrap();
                let input = fixture.parent.path().join("inventory.jsonl");
                write_rows(
                    &input,
                    &[
                        serde_json::json!({
                            "id":"fast-leader", "content":"fast-anchor retry guidance",
                            "title":"Inventory title", "metadata":{"inventory":"replacement"}
                        }),
                        serde_json::json!({
                            "id":"quality-leader", "text":"quality-anchor replacement content"
                        }),
                        serde_json::json!({"id":"fresh", "content":"new inventory source"}),
                        serde_json::to_value(ordinary).unwrap(),
                    ],
                );
                let mut runtime = append_runtime(&fixture, "replacement", &input);
                runtime.cli_input.authority_replace_source = true;
                let mut output = Vec::new();
                let (result, loads) = run_append(&cx, &runtime, &fixture, &mut output).await;
                result.unwrap();
                assert_eq!(
                    loads,
                    match topology {
                        Topology::Fast => vec![EmbedderTierTag::Fast],
                        Topology::Quality => vec![EmbedderTierTag::Quality],
                        Topology::Full | Topology::Partial =>
                            vec![EmbedderTierTag::Fast, EmbedderTierTag::Quality],
                    }
                );
                assert_eq!(
                    (fixture.fast.calls(), fixture.quality.calls()),
                    match topology {
                        Topology::Fast => (2, 0),
                        Topology::Quality => (0, 2),
                        Topology::Full => (2, 2),
                        Topology::Partial => (2, 1),
                    }
                );
                let data = payload(&output);
                assert_eq!(data["publication"], "committed");
                assert_eq!(data["source_replaced"], true);
                assert_eq!(data["deleted"], 1);
                assert_eq!(data["appended"], 1);
                assert_eq!(data["updated"], 2);
                assert_eq!(data["edited_ids"], 4);
                assert_eq!(data["documents"], 4);
                assert_eq!(data["model_execution"], "admitted");
                let next = NativeGenerationReceipt::read(
                    runtime.cli_input.authority_output_receipt.as_ref().unwrap(),
                )
                .unwrap();
                assert_eq!(next.identity, fixture.receipt.identity);
                assert_eq!(next.quality_identity, fixture.receipt.quality_identity);
                assert_eq!(next.quality_documents, fixture.receipt.quality_documents);
                assert_eq!(next.topology_name(), fixture.receipt.topology_name());
                assert_eq!(
                    next.recovery_attempt().unwrap().expected,
                    retained.retained_snapshot().authority_pair()
                );
                let snapshot = next.open(&cx, IMAGE_BUDGET).unwrap();
                assert_eq!(
                    snapshot.retrieval_configuration(),
                    retained.retrieval_configuration()
                );
                assert_eq!(
                    snapshot.quality_retrieval_configuration(),
                    retained.quality_retrieval_configuration()
                );
                let sources: BTreeMap<_, _> = snapshot
                    .source_documents(&cx, IMAGE_BUDGET)
                    .unwrap()
                    .into_iter()
                    .map(|document| (document.id.clone(), document))
                    .collect();
                assert_eq!(
                    sources.keys().map(String::as_str).collect::<Vec<_>>(),
                    ["fast-leader", "fresh", "ordinary", "quality-leader"]
                );
                assert_eq!(
                    serde_json::to_value(&sources["ordinary"]).unwrap(),
                    serde_json::to_value(ordinary).unwrap()
                );
                assert_eq!(sources["fast-leader"].content, "fast-anchor retry guidance");
                assert_eq!(
                    sources["fast-leader"].title.as_deref(),
                    Some("Inventory title")
                );
                assert_eq!(
                    sources["fast-leader"]
                        .metadata
                        .get("inventory")
                        .map(String::as_str),
                    Some("replacement")
                );
                assert!(!sources["fast-leader"].metadata.contains_key("version"));
                assert_eq!(
                    sources["quality-leader"].content,
                    "quality-anchor replacement content"
                );
                assert!(
                    snapshot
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
                if matches!(topology, Topology::Partial) {
                    assert_eq!(
                        snapshot.partial_quality_document_ids(&cx).unwrap(),
                        ["quality-leader"]
                    );
                    assert_eq!(data["quality_documents"], 1);
                }
                assert_eq!(
                    serde_json::to_value(retained.source_documents(&cx, IMAGE_BUDGET).unwrap())
                        .unwrap(),
                    serde_json::to_value(old_source).unwrap()
                );
                assert_eq!(fs::read(&fixture.receipt_path).unwrap(), original_bytes);
                assert_old_components(&before);
                assert_no_legacy_files(&fixture);
            }
        }
    });
}

#[test]
fn authority_source_replacement_can_remove_omitted_documents_without_loading_models() {
    run_test_with_cx(|cx| async move {
        for (topology, graph) in [
            (Topology::Fast, false),
            (Topology::Quality, true),
            (Topology::Full, true),
            (Topology::Partial, true),
        ] {
            let fixture = append_fixture(&cx, topology, graph).await;
            let retained = fixture.receipt.open(&cx, IMAGE_BUDGET).unwrap();
            let inventory: Vec<_> = retained
                .source_documents(&cx, IMAGE_BUDGET)
                .unwrap()
                .into_iter()
                .filter(|document| matches!(document.id.as_str(), "fast-leader" | "quality-leader"))
                .map(|document| serde_json::to_value(document).unwrap())
                .collect();
            assert_eq!(inventory.len(), 2);
            let input = fixture.parent.path().join("retained-inventory.jsonl");
            write_rows(&input, &inventory);
            let mut runtime = append_runtime(&fixture, "retain-subset", &input);
            runtime.cli_input.authority_replace_source = true;

            let mut output = Vec::new();
            let append =
                runtime.run_authority_append_with_writer_and_loader(&cx, &mut output, |_| {
                    ready(Err(SearchError::EmbedderUnavailable {
                        model: "uninstalled".to_owned(),
                        reason: "the retained inventory can be reduced without a producer"
                            .to_owned(),
                    }))
                });
            Box::pin(append)
                .await
                .expect("publish an unchanged subset without installed models");

            let data = payload(&output);
            assert_eq!(data["publication"], "committed");
            assert_eq!(data["source_replaced"], true);
            assert_eq!(data["deleted"], 2);
            assert_eq!(data["edited_ids"], 2);
            assert_eq!(data["appended"], 0);
            assert_eq!(data["updated"], 0);
            assert_eq!(data["documents"], 2);
            assert_eq!(data["model_execution"], "not_required");
            let next = NativeGenerationReceipt::read(
                runtime.cli_input.authority_output_receipt.as_ref().unwrap(),
            )
            .unwrap();
            let snapshot = next.open(&cx, IMAGE_BUDGET).unwrap();
            assert_eq!(next.identity, fixture.receipt.identity);
            assert_eq!(next.quality_identity, fixture.receipt.quality_identity);
            let expected_topology = if matches!(topology, Topology::Partial) {
                assert_eq!(
                    snapshot.partial_quality_document_ids(&cx).unwrap(),
                    ["quality-leader"]
                );
                frankensearch::native_ann::NativeGenerationTopology::PartialQuality {
                    quality_documents: 1,
                    total_documents: 2,
                    coverage_ppm: 500_000,
                }
            } else {
                retained.topology()
            };
            assert_eq!(snapshot.topology(), expected_topology);
            assert_eq!(
                snapshot.retrieval_configuration(),
                retained.retrieval_configuration()
            );
            assert_eq!(
                snapshot.quality_retrieval_configuration(),
                retained.quality_retrieval_configuration()
            );
            assert_eq!(
                snapshot.metadata().commit_range,
                CommitRange { low: 1, high: 20 }
            );
            let reopened: Vec<_> = snapshot
                .source_documents(&cx, IMAGE_BUDGET)
                .unwrap()
                .into_iter()
                .map(|document| serde_json::to_value(document).unwrap())
                .collect();
            assert_eq!(reopened, inventory);
            assert_eq!(
                retained.source_documents(&cx, IMAGE_BUDGET).unwrap().len(),
                4
            );
            assert_no_legacy_files(&fixture);
        }
    });
}

#[test]
fn authority_source_replacement_edits_single_tier_fields_without_producer_or_deletion() {
    run_test_with_cx(|cx| async move {
        for topology in [Topology::Fast, Topology::Quality] {
            let fixture = append_fixture(&cx, topology, true).await;
            let retained = fixture.receipt.open(&cx, IMAGE_BUDGET).unwrap();
            let source = retained.source_documents(&cx, IMAGE_BUDGET).unwrap();
            let original = serde_json::to_value(&source).unwrap();
            let mut inventory = source;
            let document = inventory
                .iter_mut()
                .find(|document| document.id == "fast-leader")
                .unwrap();
            assert!(document.title.take().is_some());
            document.metadata.clear();
            let inventory: Vec<_> = inventory
                .into_iter()
                .map(|document| serde_json::to_value(document).unwrap())
                .collect();
            let input = fixture.parent.path().join("field-update.jsonl");
            write_rows(&input, &inventory);
            let mut runtime = append_runtime(&fixture, "field-update", &input);
            runtime.cli_input.authority_replace_source = true;
            let mut output = Vec::new();
            let (result, loads) = run_append(&cx, &runtime, &fixture, &mut output).await;
            result.unwrap();
            assert!(loads.is_empty());
            let data = payload(&output);
            assert_eq!(data["updated"], 1);
            assert_eq!(data["deleted"], 0);
            assert_eq!(data["model_execution"], "not_required");
            let next = NativeGenerationReceipt::read(
                runtime.cli_input.authority_output_receipt.as_ref().unwrap(),
            )
            .unwrap();
            let snapshot = next.open(&cx, IMAGE_BUDGET).unwrap();
            assert_eq!(next.identity, fixture.receipt.identity);
            assert_eq!(snapshot.topology(), retained.topology());
            assert_eq!(
                serde_json::to_value(snapshot.source_documents(&cx, IMAGE_BUDGET).unwrap())
                    .unwrap(),
                serde_json::json!(inventory)
            );
            assert_eq!(
                serde_json::to_value(retained.source_documents(&cx, IMAGE_BUDGET).unwrap())
                    .unwrap(),
                original
            );
            assert_no_legacy_files(&fixture);
        }
    });
}

#[test]
fn authority_field_edits_preserve_deferred_quality_for_sparse_and_complete_inputs() {
    run_test_with_cx(|cx| async move {
        for (policy, fast_only, replace_source) in [
            (DegradationOverrideMode::ForceEmbedDeferred, false, true),
            (DegradationOverrideMode::ForceEmbedDeferred, false, false),
            (DegradationOverrideMode::Auto, true, true),
            (DegradationOverrideMode::Auto, true, false),
        ] {
            let fixture = Fixture::new(&cx, Topology::Full).await;
            let retained = fixture.receipt.open(&cx, IMAGE_BUDGET).unwrap();
            let document = retained
                .source_documents(&cx, IMAGE_BUDGET)
                .unwrap()
                .into_iter()
                .next()
                .unwrap();
            let unchanged = serde_json::to_value(document).unwrap();
            let mut edited = unchanged.clone();
            edited["content"] = serde_json::json!("changed source requires new embeddings");
            let input = fixture.parent.path().join("deferred-inventory.jsonl");
            write_rows(&input, &[edited]);

            let mut runtime = append_runtime(&fixture, "deferred-prune", &input);
            runtime.cli_input.authority_replace_source = replace_source;
            runtime.config.pressure.degradation_override = policy;
            runtime.config.search.fast_only = fast_only;
            let before = root_files(&fixture.root_path);
            let mut output = Vec::new();
            let (result, loads) = run_append(&cx, &runtime, &fixture, &mut output).await;
            assert!(matches!(
                result,
                Err(SearchError::InvalidConfig { ref field, .. })
                    if field == "append_batch.authority_policy"
            ));
            assert!(loads.is_empty());
            assert!(output.is_empty());
            assert_no_new_outputs(&runtime);
            assert_eq!(root_files(&fixture.root_path), before);

            let mut fields_only = unchanged.clone();
            fields_only["title"] = serde_json::json!("Zircontrace revised title");
            fields_only["metadata"] = serde_json::json!({"edition": "revised"});
            write_rows(&input, std::slice::from_ref(&fields_only));
            let (result, loads) = run_append(&cx, &runtime, &fixture, &mut output).await;
            result.expect("quality deferral permits copying vectors for source field edits");
            assert!(loads.is_empty());
            assert_eq!((fixture.fast.calls(), fixture.quality.calls()), (0, 0));
            let data = payload(&output);
            assert_eq!(data["publication"], "committed");
            assert_eq!(data["model_execution"], "not_required");
            assert_eq!(data["deleted"], if replace_source { 3 } else { 0 });
            assert_eq!(data["updated"], 1);
            assert_eq!(data["appended"], 0);
            assert_eq!(data["edited_ids"], if replace_source { 4 } else { 1 });
            assert_eq!(
                data["quality_documents"],
                if replace_source { 1 } else { 4 }
            );

            let next = NativeGenerationReceipt::read(
                runtime.cli_input.authority_output_receipt.as_ref().unwrap(),
            )
            .unwrap();
            let snapshot = next.open(&cx, IMAGE_BUDGET).unwrap();
            assert_eq!(snapshot.topology(), retained.topology());
            assert_eq!(next.quality_identity, fixture.receipt.quality_identity);
            let mut actual = snapshot.source_documents(&cx, IMAGE_BUDGET).unwrap();
            let mut original = retained.source_documents(&cx, IMAGE_BUDGET).unwrap();
            actual.sort_unstable_by(|left, right| left.id.cmp(&right.id));
            original.sort_unstable_by(|left, right| left.id.cmp(&right.id));
            let expected: Vec<_> = original
                .iter()
                .filter_map(|document| {
                    let row = serde_json::to_value(document).unwrap();
                    if row["id"] == fields_only["id"] {
                        Some(fields_only.clone())
                    } else {
                        (!replace_source).then_some(row)
                    }
                })
                .collect();
            assert_eq!(
                serde_json::to_value(actual).unwrap(),
                serde_json::json!(expected)
            );
            assert_eq!(
                retained.source_documents(&cx, IMAGE_BUDGET).unwrap().len(),
                4
            );
            assert_no_legacy_files(&fixture);
        }
    });
}

#[test]
fn authority_export_round_trips_source_and_refuses_before_writing_partial_jsonl() {
    run_test_with_cx(|cx| async move {
        let fixture = Fixture::new(&cx, Topology::Full).await;
        let mut export = fixture.runtime(None, "unused", 10);
        export.cli_input = CliInput {
            command: CliCommand::Export,
            authority_receipt: Some(fixture.receipt_path.clone()),
            format: OutputFormat::Jsonl,
            ..CliInput::default()
        };
        let mut initial = Vec::new();
        export
            .run_authority_export_with_writer(&cx, &mut initial)
            .await
            .unwrap();
        let rows: Vec<serde_json::Value> = serde_json::Deserializer::from_slice(&initial)
            .into_iter()
            .collect::<Result<_, _>>()
            .unwrap();
        assert_eq!(rows.len(), 4);
        assert_eq!(initial.last(), Some(&b'\n'));

        export.cli_input.authority_max_source_bytes = Some(initial.len() - 1);
        let mut output = Vec::new();
        let error = export
            .run_authority_export_with_writer(&cx, &mut output)
            .await
            .unwrap_err();
        assert!(error.to_string().contains("encoded inventory byte limit"));
        assert!(output.is_empty());
        export.cli_input.authority_max_source_bytes = Some(initial.len());

        let retained = rows
            .iter()
            .find(|row| row["id"] == "quality-leader")
            .unwrap();
        let mut edited = retained.clone();
        edited["title"] = serde_json::json!("Reviewed export title");
        edited["metadata"] = serde_json::json!({"source": "reviewed export"});
        let input = fixture.parent.path().join("export-edited.jsonl");
        write_rows(&input, std::slice::from_ref(&edited));
        let mut append = append_runtime(&fixture, "export-successor", &input);
        append.cli_input.authority_replace_source = true;
        let (result, loads) = run_append(&cx, &append, &fixture, &mut output).await;
        result.unwrap();
        assert!(loads.is_empty());
        assert_eq!((fixture.fast.calls(), fixture.quality.calls()), (0, 0));

        output.clear();
        assert!(
            export
                .run_authority_export_with_writer(&cx, &mut output)
                .await
                .is_err()
        );
        assert!(output.is_empty());
        export.cli_input.authority_current_receipt =
            append.cli_input.authority_output_receipt.clone();
        export
            .run_authority_export_with_writer(&cx, &mut output)
            .await
            .unwrap();
        let history: Vec<serde_json::Value> = serde_json::Deserializer::from_slice(&output)
            .into_iter()
            .collect::<Result<_, _>>()
            .unwrap();
        assert_eq!(history, rows);

        output.clear();
        export.cli_input.authority_receipt = export.cli_input.authority_current_receipt.take();
        export
            .run_authority_export_with_writer(&cx, &mut output)
            .await
            .unwrap();
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&output).unwrap(),
            edited
        );
        assert_no_legacy_files(&fixture);
    });
}

#[test]
fn authority_source_replacement_empty_inventory_clears_without_models_then_can_repopulate() {
    run_test_with_cx(|cx| async move {
        for topology in [
            Topology::Fast,
            Topology::Quality,
            Topology::Full,
            Topology::Partial,
        ] {
            let fixture = Fixture::new(&cx, topology).await;
            let retained = fixture.receipt.open(&cx, IMAGE_BUDGET).unwrap();
            let input = fixture.parent.path().join("empty-inventory.jsonl");
            fs::write(&input, b"\n \t\n").unwrap();
            let mut runtime = append_runtime(&fixture, "cleared", &input);
            runtime.cli_input.authority_replace_source = true;
            let before = root_files(&fixture.root_path);
            let mut output = Vec::new();
            if matches!(topology, Topology::Partial) {
                let (result, loads) = run_append(&cx, &runtime, &fixture, &mut output).await;
                assert!(result.is_err());
                assert!(loads.is_empty());
                assert!(output.is_empty());
                assert_no_new_outputs(&runtime);
                assert_eq!(root_files(&fixture.root_path), before);
                runtime.cli_input.authority_allow_coverage_transition = true;
            }
            let (result, loads) = run_append(&cx, &runtime, &fixture, &mut output).await;
            result.unwrap();
            let data = payload(&output);
            assert_eq!(data["publication"], "committed");
            assert_eq!(data["source_replaced"], true);
            assert_eq!(data["generation_changed"], true);
            assert_eq!(data["output_receipt_written"], true);
            assert_eq!(data["deleted"], 4);
            assert_eq!(data["appended"], 0);
            assert_eq!(data["updated"], 0);
            assert_eq!(data["edited_ids"], 4);
            assert_eq!(data["documents"], 0);
            assert_eq!(data["model_execution"], "not_required");
            assert!(loads.is_empty());
            assert_eq!((fixture.fast.calls(), fixture.quality.calls()), (0, 0));
            let path = runtime.cli_input.authority_output_receipt.as_ref().unwrap();
            let cleared = NativeGenerationReceipt::read(path).unwrap();
            let empty = cleared.open(&cx, IMAGE_BUDGET).unwrap();
            assert!(
                empty
                    .source_documents(&cx, IMAGE_BUDGET)
                    .unwrap()
                    .is_empty()
            );
            assert_eq!(cleared.identity, fixture.receipt.identity);
            assert_eq!(
                cleared.authority().unwrap().sequence,
                fixture.receipt.authority().unwrap().sequence + 1
            );
            if matches!(topology, Topology::Partial) {
                assert_eq!(
                    empty.topology(),
                    frankensearch::native_ann::NativeGenerationTopology::FastOnly
                );
                assert!(cleared.quality_identity.is_none());
                assert!(cleared.quality_documents.is_none());
            } else {
                assert_eq!(cleared.topology_name(), fixture.receipt.topology_name());
                assert_eq!(cleared.quality_identity, fixture.receipt.quality_identity);
                assert_eq!(
                    empty.quality_retrieval_configuration(),
                    retained.quality_retrieval_configuration()
                );
            }
            assert_old_components(&before);
            let repopulate_input = fixture.parent.path().join("repopulate.jsonl");
            write_rows(
                &repopulate_input,
                &[serde_json::json!({"id":"returned", "content":"new source after clearing"})],
            );
            let mut repopulate = append_runtime(&fixture, "repopulated", &repopulate_input);
            repopulate.cli_input.authority_receipt = Some(path.clone());
            repopulate.cli_input.authority_source_high = Some(21);
            let (result, _) = run_append(&cx, &repopulate, &fixture, &mut Vec::new()).await;
            result.unwrap();
            let next = NativeGenerationReceipt::read(
                repopulate
                    .cli_input
                    .authority_output_receipt
                    .as_ref()
                    .unwrap(),
            )
            .unwrap();
            assert_eq!(next.identity, cleared.identity);
            assert_eq!(next.quality_identity, cleared.quality_identity);
            assert_eq!(
                next.authority().unwrap().sequence,
                cleared.authority().unwrap().sequence + 1
            );
            assert_eq!(next.documents, 1);
            let resumed = next.open(&cx, IMAGE_BUDGET).unwrap();
            assert_eq!(
                resumed.source_documents(&cx, IMAGE_BUDGET).unwrap()[0].id,
                "returned"
            );
            assert_eq!(
                (fixture.fast.calls(), fixture.quality.calls()),
                match topology {
                    Topology::Fast | Topology::Partial => (1, 0),
                    Topology::Quality => (0, 1),
                    Topology::Full => (1, 1),
                }
            );
            assert!(
                empty
                    .source_documents(&cx, IMAGE_BUDGET)
                    .unwrap()
                    .is_empty()
            );
            assert_eq!(
                retained.source_documents(&cx, IMAGE_BUDGET).unwrap().len(),
                4
            );
            assert_no_legacy_files(&fixture);
        }
    });
}

#[test]
fn authority_source_replacement_partial_boundaries_require_consent_and_retain_surviving_vectors() {
    run_test_with_cx(|cx| async move {
        for covered in [false, true] {
            let fixture = append_fixture(&cx, Topology::Partial, true).await;
            let retained = fixture.receipt.open(&cx, IMAGE_BUDGET).unwrap();
            let id = if covered {
                "quality-leader"
            } else {
                "fast-leader"
            };
            let mut replacement = retained
                .source_documents(&cx, IMAGE_BUDGET)
                .unwrap()
                .into_iter()
                .find(|document| document.id == id)
                .unwrap();
            if covered {
                replacement.title = Some("Replacement source".to_owned());
            } else {
                replacement
                    .metadata
                    .insert("replacement".to_owned(), "source".to_owned());
            }
            let replacement = serde_json::to_value(replacement).unwrap();
            let input = fixture.parent.path().join("boundary.jsonl");
            write_rows(&input, std::slice::from_ref(&replacement));
            let mut runtime = append_runtime(&fixture, "boundary", &input);
            runtime.cli_input.authority_replace_source = true;
            let before = root_files(&fixture.root_path);
            let mut output = Vec::new();
            let (result, loads) = run_append(&cx, &runtime, &fixture, &mut output).await;
            assert!(result.is_err());
            assert!(loads.is_empty());
            assert!(output.is_empty());
            assert_no_new_outputs(&runtime);
            assert_eq!(root_files(&fixture.root_path), before);
            runtime.cli_input.authority_allow_coverage_transition = true;
            let (result, loads) = run_append(&cx, &runtime, &fixture, &mut output).await;
            result.unwrap();
            assert!(loads.is_empty());
            assert_eq!((fixture.fast.calls(), fixture.quality.calls()), (0, 0));
            let data = payload(&output);
            assert_eq!(data["source_replaced"], true);
            assert_eq!(data["deleted"], 3);
            assert_eq!(data["updated"], 1);
            assert_eq!(data["appended"], 0);
            assert_eq!(data["edited_ids"], 4);
            assert_eq!(data["documents"], 1);
            assert_eq!(data["model_execution"], "not_required");
            let next = NativeGenerationReceipt::read(
                runtime.cli_input.authority_output_receipt.as_ref().unwrap(),
            )
            .unwrap();
            let snapshot = next.open(&cx, IMAGE_BUDGET).unwrap();
            assert_eq!(next.identity, fixture.receipt.identity);
            assert!(next.quality_documents.is_none());
            assert_eq!(
                snapshot.retrieval_configuration(),
                retained.retrieval_configuration()
            );
            if covered {
                assert_eq!(
                    snapshot.topology(),
                    frankensearch::native_ann::NativeGenerationTopology::FullProgressive
                );
                assert_eq!(next.quality_identity, fixture.receipt.quality_identity);
                assert_eq!(
                    snapshot.quality_retrieval_configuration(),
                    retained.quality_retrieval_configuration()
                );
                assert_eq!(data["quality_documents"], 1);
            } else {
                assert_eq!(
                    snapshot.topology(),
                    frankensearch::native_ann::NativeGenerationTopology::FastOnly
                );
                assert!(next.quality_identity.is_none());
                assert!(snapshot.quality_retrieval_configuration().is_none());
                assert_eq!(data["quality_documents"], 0);
            }
            let actual = snapshot.source_documents(&cx, IMAGE_BUDGET).unwrap();
            assert_eq!(actual.len(), 1);
            assert_eq!(serde_json::to_value(&actual[0]).unwrap(), replacement);
            assert_eq!(
                retained.source_documents(&cx, IMAGE_BUDGET).unwrap().len(),
                4
            );
            assert_old_components(&before);
            assert_no_legacy_files(&fixture);
        }
    });
}

#[test]
fn authority_source_replacement_refuses_duplicate_ids_and_budgets_only_the_final_inventory() {
    run_test_with_cx(|cx| async move {
        let fixture = Fixture::new(&cx, Topology::Fast).await;
        let retained = fixture.receipt.open(&cx, IMAGE_BUDGET).unwrap();
        let stored = retained.source_documents(&cx, IMAGE_BUDGET).unwrap();
        let retained_bytes: usize = stored
            .iter()
            .map(|document| {
                document.id.len()
                    + document.content.len()
                    + document.title.as_ref().map_or(0, String::len)
                    + serde_json::to_vec(&document.metadata).unwrap().len()
            })
            .sum();
        let before = root_files(&fixture.root_path);
        for identical in [false, true] {
            let input = fixture
                .parent
                .path()
                .join(format!("duplicate-{identical}.jsonl"));
            write_rows(
                &input,
                &[
                    serde_json::json!({"id":"fresh", "content":"first complete record"}),
                    serde_json::json!({
                        "id":"fresh",
                        "content":if identical { "first complete record" } else { "last complete record" }
                    }),
                ],
            );
            let mut runtime = append_runtime(&fixture, &format!("duplicate-{identical}"), &input);
            runtime.cli_input.authority_replace_source = true;
            let mut output = Vec::new();
            let (result, loads) = run_append(&cx, &runtime, &fixture, &mut output).await;
            assert!(result.is_err());
            assert!(loads.is_empty());
            assert!(output.is_empty());
            assert_no_new_outputs(&runtime);
            assert_eq!(root_files(&fixture.root_path), before);
        }
        let input = fixture.parent.path().join("over-budget-inventory.jsonl");
        write_rows(
            &input,
            &[serde_json::json!({"id":"fresh", "content":"x".repeat(retained_bytes * 4)})],
        );
        let mut refused = append_runtime(&fixture, "over-budget", &input);
        refused.cli_input.authority_replace_source = true;
        refused.cli_input.authority_max_source_bytes = Some(retained_bytes + 32);
        let mut output = Vec::new();
        let (result, loads) = run_append(&cx, &refused, &fixture, &mut output).await;
        assert!(result.is_err());
        assert!(loads.is_empty());
        assert!(output.is_empty());
        assert_no_new_outputs(&refused);
        assert_eq!(root_files(&fixture.root_path), before);
        assert_eq!((fixture.fast.calls(), fixture.quality.calls()), (0, 0));
        let input = fixture.parent.path().join("fits-after-deletions.jsonl");
        let text = "x".repeat(retained_bytes);
        write_rows(&input, &[serde_json::json!({"id":"fresh", "content":text})]);
        let mut fits = append_runtime(&fixture, "fits-after-deletions", &input);
        fits.cli_input.authority_replace_source = true;
        fits.cli_input.authority_max_source_bytes = Some(retained_bytes + 32);
        let (result, loads) = run_append(&cx, &fits, &fixture, &mut output).await;
        result.unwrap();
        assert_eq!(loads, [EmbedderTierTag::Fast]);
        assert_eq!(fixture.fast.calls(), 1);
        let data = payload(&output);
        assert_eq!(data["deleted"], 4);
        assert_eq!(data["appended"], 1);
        assert_eq!(data["updated"], 0);
        assert_eq!(data["edited_ids"], 5);
        assert_eq!(data["documents"], 1);
        let receipt = NativeGenerationReceipt::read(
            fits.cli_input.authority_output_receipt.as_ref().unwrap(),
        )
        .unwrap();
        assert_eq!(
            receipt
                .open(&cx, IMAGE_BUDGET)
                .unwrap()
                .source_documents(&cx, IMAGE_BUDGET)
                .unwrap()[0]
                .content,
            text
        );
        assert_eq!(
            retained.source_documents(&cx, IMAGE_BUDGET).unwrap().len(),
            4
        );
        assert_no_legacy_files(&fixture);
    });
}

#[test]
fn authority_source_replacement_empty_inventory_delivery_failure_preserves_the_committed_clear() {
    run_test_with_cx(|cx| async move {
        let fixture = Fixture::new(&cx, Topology::Full).await;
        let retained = fixture.receipt.open(&cx, IMAGE_BUDGET).unwrap();
        let input = fixture.parent.path().join("clear.jsonl");
        fs::write(&input, b"").unwrap();
        let mut runtime = append_runtime(&fixture, "committed-clear", &input);
        runtime.cli_input.authority_replace_source = true;
        let (result, loads) = run_append(&cx, &runtime, &fixture, &mut BrokenOutput).await;
        let rendered = output_error_from(&result.unwrap_err());
        let knowledge = rendered.authority_publication.as_ref().unwrap();
        assert_eq!(knowledge["publication"], "committed");
        assert_eq!(knowledge["serving"], "activated");
        assert_eq!(knowledge["reason"], "result_delivery_failed");
        assert_eq!(knowledge["source_replaced"], true);
        assert_eq!(knowledge["deleted"], 4);
        assert_eq!(knowledge["documents"], 0);
        assert_eq!(knowledge["model_execution"], "not_required");
        let path = runtime.cli_input.authority_output_receipt.as_ref().unwrap();
        assert_eq!(knowledge["receipt"], serde_json::json!(path));
        let cleared = NativeGenerationReceipt::read(path).unwrap();
        assert_eq!(
            knowledge["generation"],
            serde_json::json!(cleared.generation)
        );
        assert_eq!(cleared.documents, 0);
        assert_eq!(cleared.quality_identity, fixture.receipt.quality_identity);
        assert!(
            cleared
                .open(&cx, IMAGE_BUDGET)
                .unwrap()
                .source_documents(&cx, IMAGE_BUDGET)
                .unwrap()
                .is_empty()
        );
        assert!(loads.is_empty());
        assert_eq!((fixture.fast.calls(), fixture.quality.calls()), (0, 0));
        assert_eq!(
            retained.source_documents(&cx, IMAGE_BUDGET).unwrap().len(),
            4
        );
        assert!(
            !serde_json::to_string(&rendered)
                .unwrap()
                .contains("private-append-output-transport-detail")
        );
        assert_no_legacy_files(&fixture);
    });
}
