//! Complete quality through the fsfs route against real retained generations.

use std::collections::{BTreeMap, BTreeSet};
use std::io;

use crate::config::DegradationOverrideMode;
use crate::output_schema::output_error_from;

use super::*;

fn completion_runtime(fixture: &Fixture, label: &str) -> FsfsRuntime {
    let mut runtime = fixture.runtime(None, "unused", 4);
    runtime.cli_input = CliInput {
        command: CliCommand::Index,
        complete_quality: true,
        authority_receipt: Some(fixture.receipt_path.clone()),
        authority_work_dir: Some(fixture.parent.path().join(format!("{label}-work"))),
        authority_output_receipt: Some(fixture.parent.path().join(format!("{label}.json"))),
        format: OutputFormat::Json,
        ..CliInput::default()
    };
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

async fn complete<W: io::Write>(
    cx: &Cx,
    runtime: &FsfsRuntime,
    fixture: &Fixture,
    output: &mut W,
) -> (SearchResult<()>, Vec<EmbedderTierTag>) {
    let mut loads = Vec::new();
    let result = runtime
        .run_authority_quality_completion_with_writer_and_loader(cx, output, |tier| {
            loads.push(tier);
            let provider: Arc<dyn Embedder> = match tier {
                EmbedderTierTag::Fast => fixture.fast.clone(),
                EmbedderTierTag::Quality => fixture.quality.clone(),
            };
            ready(Ok(provider))
        })
        .await;
    (result, loads)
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

fn assert_no_outputs(runtime: &FsfsRuntime) {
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
fn authority_quality_completion_preserves_source_fast_vectors_and_retained_readers() {
    run_test_with_cx(|cx| async move {
        for topology in [Topology::Fast, Topology::Partial] {
            for graph in [false, true] {
                let fixture = append_tests::append_fixture(&cx, topology, graph).await;
                let retained = fixture.receipt.open(&cx, IMAGE_BUDGET).unwrap();
                let source =
                    serde_json::to_value(retained.source_documents(&cx, IMAGE_BUDGET).unwrap())
                        .unwrap();
                let original_receipt = fs::read(&fixture.receipt_path).unwrap();
                let old_components = root_files(&fixture.root_path);
                let previous_quality = u64::from(matches!(topology, Topology::Partial));
                let runtime = completion_runtime(&fixture, "completed");
                let mut output = Vec::new();
                let (result, loads) = complete(&cx, &runtime, &fixture, &mut output).await;
                result.unwrap();
                assert_eq!(loads, [EmbedderTierTag::Fast, EmbedderTierTag::Quality]);
                assert_eq!(
                    fixture.fast.calls(),
                    0,
                    "retained fast vectors must not be inferred again"
                );
                assert_eq!(
                    fixture.quality.calls(),
                    4 - usize::try_from(previous_quality).unwrap()
                );
                let data = payload(&output);
                assert_eq!(data["operation"], "complete-quality");
                assert_eq!(data["publication"], "committed");
                assert_eq!(data["serving"], "activated");
                assert_eq!(data["topology"], "full_progressive");
                assert_eq!(data["topology_before"], fixture.receipt.topology_name());
                assert_eq!(data["quality_documents_before"], previous_quality);
                assert_eq!(data["quality_documents_added"], 4 - previous_quality);
                assert_eq!(data["quality_documents"], 4);
                assert_eq!(data["quality_documents_remaining"], 0);
                assert_eq!(data["quality_complete"], true);
                assert_eq!(data["fast_vectors_reused"], 4);
                assert_eq!(data["output_receipt_written"], true);
                let next = NativeGenerationReceipt::read(
                    runtime.cli_input.authority_output_receipt.as_ref().unwrap(),
                )
                .unwrap();
                let reopened = next.open(&cx, IMAGE_BUDGET).unwrap();
                assert_eq!(next.identity, fixture.receipt.identity);
                if previous_quality != 0 {
                    assert_eq!(next.quality_identity, fixture.receipt.quality_identity);
                    assert_eq!(
                        reopened.quality_retrieval_configuration(),
                        retained.quality_retrieval_configuration()
                    );
                    assert_eq!(
                        retained.partial_quality_document_ids(&cx).unwrap(),
                        ["quality-leader"]
                    );
                }
                assert_eq!(
                    reopened.retrieval_configuration(),
                    retained.retrieval_configuration()
                );
                assert_eq!(
                    reopened.metadata().commit_range,
                    retained.metadata().commit_range
                );
                assert_eq!(
                    reopened
                        .retained_snapshot()
                        .manifest()
                        .document_set_sha256(),
                    retained
                        .retained_snapshot()
                        .manifest()
                        .document_set_sha256()
                );
                assert_eq!(
                    reopened.retained_snapshot().manifest().components().lexical,
                    retained.retained_snapshot().manifest().components().lexical
                );
                assert_eq!(
                    serde_json::to_value(reopened.source_documents(&cx, IMAGE_BUDGET).unwrap())
                        .unwrap(),
                    source
                );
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
                // These fixture queries produce orthogonal quality vectors.
                // The raw quality score measures the vector match before rank fusion.
                let topology_name = fixture.receipt.topology_name();
                for (query, ordinary, leader) in
                    [("garden", 1.0_f32, 0.0_f32), ("semantic-query", 0.0, 1.0)]
                {
                    let hits = reopened
                        .search_quality_text(&cx, fixture.quality.as_ref(), query, 4)
                        .await
                        .unwrap();
                    for (id, expected) in [("ordinary", ordinary), ("quality-leader", leader)] {
                        let hit = hits.iter().find(|hit| hit.doc_id == id).unwrap_or_else(|| {
                            panic!("{topology_name} graph={graph} query={query}: missing {id}")
                        });
                        assert_eq!(
                            hit.quality_score.map(f32::to_bits),
                            Some(expected.to_bits()),
                            "{topology_name} graph={graph} query={query}: wrong score for {id}"
                        );
                        assert!(hit.fast_score.is_none());
                    }
                }
                assert_eq!(
                    retained
                        .search_lexical_text(&cx, "guidance", 4)
                        .await
                        .unwrap()[0]
                        .doc_id,
                    "fast-leader"
                );
                assert_eq!(
                    serde_json::to_value(retained.source_documents(&cx, IMAGE_BUDGET).unwrap())
                        .unwrap(),
                    source
                );
                assert_eq!(fs::read(&fixture.receipt_path).unwrap(), original_receipt);
                for (path, bytes) in old_components {
                    if !matches!(
                        path.file_name().and_then(|name| name.to_str()),
                        Some("AUTHORITY" | "LOCK")
                    ) {
                        assert_eq!(fs::read(&path).unwrap(), bytes);
                    }
                }
                assert!(!fixture.parent.path().join("no-models").exists());
                assert!(!fixture.parent.path().join("no-catalog").exists());
            }
        }
    });
}

#[test]
fn authority_quality_completion_batches_resume_and_serve_retained_coverage() {
    run_test_with_cx(|cx| async move {
        for topology in [Topology::Fast, Topology::Partial] {
            for graph in [false, true] {
                let fixture = append_tests::append_fixture(&cx, topology, graph).await;
                let original = fixture.receipt.open(&cx, IMAGE_BUDGET).unwrap();
                let documents = original.source_documents(&cx, IMAGE_BUDGET).unwrap();
                let source = serde_json::to_value(&documents).unwrap();
                let source_ids: BTreeSet<_> = documents.iter().map(|doc| doc.id.clone()).collect();
                let mut covered: BTreeSet<_> = if matches!(topology, Topology::Partial) {
                    original
                        .partial_quality_document_ids(&cx)
                        .unwrap()
                        .into_iter()
                        .collect()
                } else {
                    BTreeSet::new()
                };
                let mut receipt = fixture.receipt.clone();
                let mut receipt_path = fixture.receipt_path.clone();
                let mut retained = Vec::new();
                for (batch, limit) in [1, 1, 2].into_iter().enumerate() {
                    let previous = receipt.open(&cx, IMAGE_BUDGET).unwrap();
                    let before = covered.len();
                    let added: Vec<_> = source_ids
                        .difference(&covered)
                        .take(limit)
                        .cloned()
                        .collect();
                    covered.extend(added.iter().cloned());
                    let complete_coverage = covered == source_ids;
                    let mut runtime = completion_runtime(&fixture, &format!("batch-{batch}"));
                    runtime.cli_input.authority_receipt = Some(receipt_path.clone());
                    runtime.cli_input.authority_max_new_quality_documents = Some(limit);
                    // The inference request size is independent of the total new-row limit.
                    runtime.config.indexing.embedding_batch_size = 1;
                    let mut output = Vec::new();
                    fixture.fast.reset();
                    fixture.quality.reset();
                    let (result, loads) = complete(&cx, &runtime, &fixture, &mut output).await;
                    result.unwrap();
                    assert_eq!(loads, [EmbedderTierTag::Fast, EmbedderTierTag::Quality]);
                    assert_eq!(fixture.fast.calls(), 0);
                    assert_eq!(fixture.quality.calls(), added.len());
                    let data = payload(&output);
                    assert_eq!(data["quality_documents_before"], before);
                    assert_eq!(data["quality_documents_added"], added.len());
                    assert_eq!(data["quality_documents"], covered.len());
                    assert_eq!(
                        data["quality_documents_remaining"],
                        source_ids.len() - covered.len()
                    );
                    assert_eq!(data["quality_complete"], complete_coverage);
                    assert_eq!(data["fast_vectors_reused"], source_ids.len());
                    assert_eq!(data["topology_before"], receipt.topology_name());
                    receipt_path = runtime.cli_input.authority_output_receipt.clone().unwrap();
                    let next = NativeGenerationReceipt::read(&receipt_path).unwrap();
                    let reopened = next.open(&cx, IMAGE_BUDGET).unwrap();
                    assert_eq!(next.generation.sequence, receipt.generation.sequence + 1);
                    assert_eq!(
                        next.authority().unwrap().sequence,
                        receipt.authority().unwrap().sequence + 1
                    );
                    assert_eq!(
                        next.recovery_attempt().unwrap().expected,
                        previous.retained_snapshot().authority_pair()
                    );
                    assert_eq!(next.identity, receipt.identity);
                    if receipt.quality_identity.is_some() {
                        assert_eq!(next.quality_identity, receipt.quality_identity);
                        assert_eq!(
                            reopened.quality_retrieval_configuration(),
                            previous.quality_retrieval_configuration()
                        );
                    }
                    assert_eq!(
                        reopened.retrieval_configuration(),
                        previous.retrieval_configuration()
                    );
                    assert_eq!(
                        reopened.metadata().commit_range,
                        previous.metadata().commit_range
                    );
                    assert_eq!(
                        reopened.retained_snapshot().manifest().components().lexical,
                        previous.retained_snapshot().manifest().components().lexical
                    );
                    assert_eq!(
                        serde_json::to_value(reopened.source_documents(&cx, IMAGE_BUDGET).unwrap())
                            .unwrap(),
                        source
                    );
                    if complete_coverage {
                        assert_eq!(next.topology_name(), "full_progressive");
                        assert!(next.quality_documents.is_none());
                    } else {
                        assert_eq!(next.topology_name(), "partial_quality");
                        assert_eq!(
                            next.quality_documents,
                            Some(u64::try_from(covered.len()).unwrap())
                        );
                        let ids = reopened.partial_quality_document_ids(&cx).unwrap();
                        assert_eq!(ids, covered.iter().cloned().collect::<Vec<_>>());
                        retained.push((reopened, ids));
                    }

                    let mut search = fixture.runtime(None, "semantic-query", 1);
                    search.cli_input.authority_receipt = Some(receipt_path.clone());
                    search.cli_input.filter = Some("path:fast".to_owned());
                    let mut search_output = Vec::new();
                    search
                        .run_authority_search_with_writer_and_loader(
                            &cx,
                            &mut search_output,
                            |tier| {
                                if !complete_coverage {
                                    assert_eq!(tier, EmbedderTierTag::Fast);
                                }
                                let provider: Arc<dyn Embedder> = match tier {
                                    EmbedderTierTag::Fast => fixture.fast.clone(),
                                    EmbedderTierTag::Quality => fixture.quality.clone(),
                                };
                                ready(Ok(provider))
                            },
                        )
                        .await
                        .unwrap();
                    let page = payload(&search_output);
                    assert_eq!(
                        page["mode"],
                        if complete_coverage { "full" } else { "fast" }
                    );
                    assert_eq!(page["results"][0]["doc_id"], "fast-leader");
                    if !complete_coverage {
                        search.cli_input.authority_mode = Some("partial".to_owned());
                        search_output.clear();
                        search
                            .run_authority_search_with_writer_and_loader(
                                &cx,
                                &mut search_output,
                                |tier| {
                                    let provider: Arc<dyn Embedder> = match tier {
                                        EmbedderTierTag::Fast => fixture.fast.clone(),
                                        EmbedderTierTag::Quality => fixture.quality.clone(),
                                    };
                                    ready(Ok(provider))
                                },
                            )
                            .await
                            .unwrap();
                        let page = payload(&search_output);
                        assert_eq!(page["mode"], "partial");
                        assert_eq!(page["phase"], "refined");
                        assert_eq!(page["quality_coverage"]["quality_documents"], covered.len());
                        assert_eq!(page["results"][0]["doc_id"], "fast-leader");
                        assert_eq!(page["results"][0]["quality_score"], 0.0);
                    } else {
                        assert_eq!(page["phase"], "refined");
                        assert_eq!(page["results"][0]["quality_score"], 0.0);
                    }
                    receipt = next;
                }
                assert_eq!(covered, source_ids);
                for (snapshot, ids) in retained {
                    assert_eq!(snapshot.partial_quality_document_ids(&cx).unwrap(), ids);
                    assert_eq!(
                        serde_json::to_value(snapshot.source_documents(&cx, IMAGE_BUDGET).unwrap())
                            .unwrap(),
                        source
                    );
                }
                assert_eq!(
                    original
                        .search_lexical_text(&cx, "guidance", 4)
                        .await
                        .unwrap()[0]
                        .doc_id,
                    "fast-leader"
                );
                fixture.fast.reset();
                fixture.quality.reset();
                let mut stale = completion_runtime(&fixture, "stale-batch");
                stale.cli_input.authority_max_new_quality_documents = Some(1);
                let before = root_files(&fixture.root_path);
                let (result, loads) = complete(&cx, &stale, &fixture, &mut Vec::new()).await;
                assert!(result.is_err());
                assert!(loads.is_empty());
                assert_no_outputs(&stale);
                assert_eq!(root_files(&fixture.root_path), before);
                assert_eq!((fixture.fast.calls(), fixture.quality.calls()), (0, 0));
            }
        }
    });
}

#[test]
fn authority_quality_completion_refuses_incompatible_topology_before_loading() {
    run_test_with_cx(|cx| async move {
        for topology in [Topology::Quality, Topology::Full] {
            let fixture = Fixture::new(&cx, topology).await;
            let before = root_files(&fixture.root_path);
            let runtime = completion_runtime(&fixture, "refused");
            let mut output = Vec::new();
            let (result, loads) = complete(&cx, &runtime, &fixture, &mut output).await;
            assert!(
                matches!(result, Err(SearchError::InvalidConfig { ref field, .. }) if field == "index.authority_quality_topology")
            );
            assert!(loads.is_empty());
            assert!(output.is_empty());
            assert_no_outputs(&runtime);
            assert_eq!(root_files(&fixture.root_path), before);
        }
    });
}

#[test]
fn authority_quality_completion_batches_preserve_retained_quality_precision() {
    run_test_with_cx(|cx| async move {
        let mut fixture = Fixture::new(&cx, Topology::Fast).await;
        let previous = fixture.receipt.open(&cx, IMAGE_BUDGET).unwrap();
        let built = NativeIndexBuilder::new(
            fixture.parent.path().join("f16-work"),
            ArtifactGenerationIdentityV1::new(2, [2; 16]).unwrap(),
            fixture.fast.clone(),
        )
        .unwrap()
        .with_fast_storage(NativeBuildPrecision::F32, NativeBuildRetrieval::Exact)
        .with_quality_embedder(fixture.quality.clone())
        .unwrap()
        .with_quality_storage(NativeBuildPrecision::F16, NativeBuildRetrieval::Exact)
        .unwrap()
        .add_documents(documents("original"))
        .build_partial_quality_generation(
            &cx,
            previous.metadata().commit_range.clone(),
            ["quality-leader".to_owned()],
            IMAGE_BUDGET,
        )
        .await
        .unwrap();
        fixture.receipt_path = fixture.parent.path().join("f16.json");
        fixture.receipt = publish(
            &cx,
            &fixture.root,
            &fixture.root_path,
            &fixture.receipt_path,
            &built,
            Topology::Partial,
            Some(&previous),
            0x92,
        );
        let original_identity = fixture.receipt.quality_identity.clone();
        for (limit, added, remaining) in [(1, 1, 2), (8, 2, 0)] {
            fixture.fast.reset();
            fixture.quality.reset();
            let mut runtime = completion_runtime(&fixture, &format!("f16-batch-{limit}"));
            runtime.cli_input.authority_max_new_quality_documents = Some(limit);
            let mut output = Vec::new();
            complete(&cx, &runtime, &fixture, &mut output)
                .await
                .0
                .unwrap();
            assert_eq!((fixture.fast.calls(), fixture.quality.calls()), (0, added));
            let data = payload(&output);
            assert_eq!(data["quality_documents_remaining"], remaining);
            assert_eq!(data["quality_complete"], remaining == 0);
            fixture.receipt_path = runtime.cli_input.authority_output_receipt.unwrap();
            fixture.receipt = NativeGenerationReceipt::read(&fixture.receipt_path).unwrap();
            assert_eq!(fixture.receipt.quality_identity, original_identity);
            fixture.receipt.open(&cx, IMAGE_BUDGET).unwrap();
        }
        assert_eq!(fixture.receipt.topology_name(), "full_progressive");
    });
}

#[test]
fn authority_quality_completion_failed_batch_keeps_authority_and_can_retry() {
    struct FailingQuality {
        inner: Arc<Producer>,
        calls: AtomicUsize,
    }

    impl Embedder for FailingQuality {
        fn identity(&self) -> SearchResult<&EmbeddingIdentityBundleV1> {
            self.inner.identity()
        }

        fn embed<'a>(&'a self, cx: &'a Cx, text: &'a str) -> SearchFuture<'a, Vec<f32>> {
            if self.calls.fetch_add(1, Ordering::SeqCst) == 1 {
                Box::pin(async {
                    Err(SearchError::SubsystemError {
                        subsystem: "test_quality_batch",
                        source: Box::new(io::Error::other("quality inference failed")),
                    })
                })
            } else {
                self.inner.embed(cx, text)
            }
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

    run_test_with_cx(|cx| async move {
        let fixture = Fixture::new(&cx, Topology::Partial).await;
        let before = root_files(&fixture.root_path);
        let quality = Arc::new(FailingQuality {
            inner: fixture.quality.clone(),
            calls: AtomicUsize::new(0),
        });
        let mut runtime = completion_runtime(&fixture, "failed-batch");
        runtime.cli_input.authority_max_new_quality_documents = Some(2);
        runtime.config.indexing.embedding_batch_size = 1;
        let mut output = Vec::new();
        let result = runtime
            .run_authority_quality_completion_with_writer_and_loader(&cx, &mut output, |tier| {
                let provider: Arc<dyn Embedder> = match tier {
                    EmbedderTierTag::Fast => fixture.fast.clone(),
                    EmbedderTierTag::Quality => quality.clone(),
                };
                ready(Ok(provider))
            })
            .await;
        assert!(result.is_err());
        assert_eq!(quality.calls.load(Ordering::SeqCst), 2);
        assert_eq!((fixture.fast.calls(), fixture.quality.calls()), (0, 1));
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
            fixture
                .receipt
                .open(&cx, IMAGE_BUDGET)
                .unwrap()
                .partial_quality_document_ids(&cx)
                .unwrap(),
            ["quality-leader"]
        );

        fixture.quality.reset();
        let mut retry = completion_runtime(&fixture, "retry-batch");
        retry.cli_input.authority_max_new_quality_documents = Some(2);
        complete(&cx, &retry, &fixture, &mut output)
            .await
            .0
            .unwrap();
        assert_eq!((fixture.fast.calls(), fixture.quality.calls()), (0, 2));
        let data = payload(&output);
        assert_eq!(data["quality_documents_before"], 1);
        assert_eq!(data["quality_documents_added"], 2);
        assert_eq!(data["quality_documents_remaining"], 1);
        assert_eq!(data["quality_complete"], false);
    });
}

#[test]
fn authority_quality_completion_preflight_enforces_limits_policy_and_cancellation() {
    run_test_with_cx(|cx| async move {
        let fixture = Fixture::new(&cx, Topology::Partial).await;
        let before = root_files(&fixture.root_path);
        for case in [
            "source-budget",
            "image-budget",
            "zero-batch",
            "oversized-batch",
            "zero-new-documents",
            "oversized-new-documents",
            "fast-only",
            "paused",
            "deferred",
            "metadata",
            "lexical",
            "hard-pause",
            "quality-circuit",
        ] {
            let mut runtime = completion_runtime(&fixture, case);
            match case {
                "source-budget" => runtime.cli_input.authority_max_source_bytes = Some(1),
                "image-budget" => runtime.cli_input.authority_max_image_bytes = Some(1),
                "zero-batch" => runtime.config.indexing.embedding_batch_size = 0,
                "oversized-batch" => runtime.config.indexing.embedding_batch_size = 100_001,
                "zero-new-documents" => {
                    runtime.cli_input.authority_max_new_quality_documents = Some(0);
                }
                "oversized-new-documents" => {
                    runtime.cli_input.authority_max_new_quality_documents = Some(100_001);
                }
                "fast-only" => runtime.config.search.fast_only = true,
                "paused" => {
                    runtime.config.pressure.degradation_override =
                        DegradationOverrideMode::ForcePaused;
                }
                "deferred" => {
                    runtime.config.pressure.degradation_override =
                        DegradationOverrideMode::ForceEmbedDeferred;
                }
                "metadata" => {
                    runtime.config.pressure.degradation_override =
                        DegradationOverrideMode::ForceMetadataOnly;
                }
                "lexical" => {
                    runtime.config.pressure.degradation_override =
                        DegradationOverrideMode::ForceLexicalOnly;
                }
                "hard-pause" => runtime.config.pressure.hard_pause_requested = true,
                "quality-circuit" => runtime.config.pressure.quality_circuit_open = true,
                _ => unreachable!(),
            }
            let mut output = Vec::new();
            let (result, loads) = complete(&cx, &runtime, &fixture, &mut output).await;
            assert!(result.is_err(), "{case}");
            assert!(loads.is_empty(), "{case}");
            assert!(output.is_empty(), "{case}");
            assert_no_outputs(&runtime);
            assert_eq!(root_files(&fixture.root_path), before, "{case}");
        }
        let runtime = completion_runtime(&fixture, "cancelled");
        cx.set_cancel_requested(true);
        let (result, loads) = complete(&cx, &runtime, &fixture, &mut Vec::new()).await;
        cx.set_cancel_requested(false);
        assert!(matches!(result, Err(SearchError::Cancelled { .. })));
        assert!(loads.is_empty());
        assert_no_outputs(&runtime);
        assert_eq!((fixture.fast.calls(), fixture.quality.calls()), (0, 0));
        assert_eq!(root_files(&fixture.root_path), before);
    });
}

#[test]
fn authority_quality_completion_refuses_drift_before_inference_and_preserves_current_authority() {
    run_test_with_cx(|cx| async move {
        let fixture = Fixture::new(&cx, Topology::Partial).await;
        let before = root_files(&fixture.root_path);
        for bad_tier in [EmbedderTierTag::Fast, EmbedderTierTag::Quality] {
            let mut changed = Producer::new(bad_tier);
            changed.identity.producer.implementation_revision =
                "incompatible-completion-provider".into();
            changed.identity.validate().unwrap();
            let changed = Arc::new(changed);
            let runtime = completion_runtime(
                &fixture,
                if bad_tier == EmbedderTierTag::Fast {
                    "wrong-fast"
                } else {
                    "wrong-quality"
                },
            );
            let mut output = Vec::new();
            let result = runtime
                .run_authority_quality_completion_with_writer_and_loader(&cx, &mut output, |tier| {
                    let provider: Arc<dyn Embedder> = if tier == bad_tier {
                        changed.clone()
                    } else if tier == EmbedderTierTag::Fast {
                        fixture.fast.clone()
                    } else {
                        fixture.quality.clone()
                    };
                    ready(Ok(provider))
                })
                .await;
            assert!(result.is_err());
            assert_eq!(changed.calls(), 0);
            assert_eq!((fixture.fast.calls(), fixture.quality.calls()), (0, 0));
            assert!(output.is_empty());
            assert_no_outputs(&runtime);
            assert_eq!(root_files(&fixture.root_path), before);
        }
    });
}

#[test]
fn authority_quality_completion_preserves_occupied_destinations_and_rejects_stale_receipt() {
    run_test_with_cx(|cx| async move {
        let fixture = Fixture::new(&cx, Topology::Fast).await;
        let before = root_files(&fixture.root_path);
        for occupied_work in [false, true] {
            let mut runtime = completion_runtime(
                &fixture,
                if occupied_work {
                    "work-occupied"
                } else {
                    "receipt-occupied"
                },
            );
            let occupied = fixture.parent.path().join(if occupied_work {
                "occupied-work"
            } else {
                "occupied-receipt"
            });
            let sentinel = if occupied_work {
                fs::create_dir(&occupied).unwrap();
                runtime.cli_input.authority_work_dir = Some(occupied.clone());
                occupied.join("keep")
            } else {
                runtime.cli_input.authority_output_receipt = Some(occupied.clone());
                occupied
            };
            fs::write(&sentinel, b"operator-owned bytes").unwrap();
            let (result, loads) = complete(&cx, &runtime, &fixture, &mut Vec::new()).await;
            assert!(result.is_err());
            assert!(loads.is_empty());
            assert_eq!(fs::read(sentinel).unwrap(), b"operator-owned bytes");
            assert_eq!(root_files(&fixture.root_path), before);
        }
        let winner = completion_runtime(&fixture, "winner");
        complete(&cx, &winner, &fixture, &mut Vec::new())
            .await
            .0
            .unwrap();
        fixture.fast.reset();
        fixture.quality.reset();
        let selected = root_files(&fixture.root_path);
        let stale = completion_runtime(&fixture, "stale");
        let (result, loads) = complete(&cx, &stale, &fixture, &mut Vec::new()).await;
        assert!(result.is_err());
        assert!(loads.is_empty());
        assert_no_outputs(&stale);
        assert_eq!((fixture.fast.calls(), fixture.quality.calls()), (0, 0));
        assert_eq!(root_files(&fixture.root_path), selected);
    });
}

#[test]
fn authority_quality_completion_reports_committed_publication_after_output_failure() {
    struct BrokenOutput;

    impl io::Write for BrokenOutput {
        fn write(&mut self, _: &[u8]) -> io::Result<usize> {
            Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "private-quality-output-detail",
            ))
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    run_test_with_cx(|cx| async move {
        let fixture = Fixture::new(&cx, Topology::Partial).await;
        let runtime = completion_runtime(&fixture, "committed");
        let (result, _) = complete(&cx, &runtime, &fixture, &mut BrokenOutput).await;
        let error = output_error_from(&result.unwrap_err());
        let knowledge = error.authority_publication.as_ref().unwrap();
        assert_eq!(knowledge["publication"], "committed");
        assert_eq!(knowledge["serving"], "activated");
        assert_eq!(knowledge["reason"], "result_delivery_failed");
        let path = runtime.cli_input.authority_output_receipt.as_ref().unwrap();
        assert_eq!(knowledge["receipt"], serde_json::json!(path));
        let selected = NativeGenerationReceipt::read(path).unwrap();
        assert_eq!(
            knowledge["generation"],
            serde_json::json!(selected.generation)
        );
        assert_eq!(selected.topology_name(), "full_progressive");
        assert_eq!(
            selected
                .open(&cx, IMAGE_BUDGET)
                .unwrap()
                .metadata()
                .total_documents,
            4
        );
        assert!(
            !serde_json::to_string(&error)
                .unwrap()
                .contains("private-quality-output-detail")
        );
    });
}

#[test]
fn authority_quality_completion_cancels_suspended_loaders_without_staging() {
    struct PendingLifetime<'a>(&'a AtomicUsize);

    impl Drop for PendingLifetime<'_> {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    run_test_with_cx(|cx| async move {
        let fixture = Fixture::new(&cx, Topology::Partial).await;
        let before = root_files(&fixture.root_path);
        for pending_tier in [EmbedderTierTag::Fast, EmbedderTierTag::Quality] {
            let request = Cx::for_testing();
            let mut runtime = completion_runtime(
                &fixture,
                if pending_tier == EmbedderTierTag::Fast {
                    "pending-fast"
                } else {
                    "pending-quality"
                },
            );
            runtime.cli_input.authority_max_new_quality_documents = Some(1);
            runtime.config.pressure.degradation_override = DegradationOverrideMode::ForceFull;
            let pending_polls = AtomicUsize::new(0);
            let pending_drops = AtomicUsize::new(0);
            let mut output = Vec::new();
            let mut completion = Box::pin(
                runtime.run_authority_quality_completion_with_writer_and_loader(
                    &request,
                    &mut output,
                    |tier| {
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
                ),
            );
            std::future::poll_fn(|task| {
                assert!(completion.as_mut().poll(task).is_pending());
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
            let Poll::Ready(Err(error)) = completion.as_mut().poll(&mut task) else {
                panic!("cancellation must finish completion with a suspended loader");
            };
            assert!(matches!(error, SearchError::Cancelled { .. }));
            assert_eq!(pending_polls.load(Ordering::SeqCst), polls_before_cancel);
            assert_eq!(pending_drops.load(Ordering::SeqCst), 1);
            drop(completion);
            assert!(output.is_empty());
            assert_no_outputs(&runtime);
            assert_eq!(root_files(&fixture.root_path), before);
            assert_eq!((fixture.fast.calls(), fixture.quality.calls()), (0, 0));
        }
    });
}

#[test]
fn authority_quality_completion_never_rebases_onto_a_concurrent_publisher() {
    run_test_with_cx(|cx| async move {
        let fixture = Fixture::new(&cx, Topology::Fast).await;
        let retained = fixture.receipt.open(&cx, IMAGE_BUDGET).unwrap();
        let expected = retained.retained_snapshot().authority_pair();
        let winner = build(
            &cx,
            &fixture.parent.path().join("winner-work"),
            Topology::Fast,
            2,
            (&fixture.fast, &fixture.quality),
            documents("winner"),
        )
        .await;
        fixture.fast.reset();
        fixture.quality.reset();
        let winner_path = fixture.parent.path().join("winner.json");
        let mut runtime = completion_runtime(&fixture, "loser");
        runtime.cli_input.authority_max_new_quality_documents = Some(1);
        let mut published = None;
        let mut output = Vec::new();
        let result = runtime
            .run_authority_quality_completion_with_writer_and_loader(&cx, &mut output, |tier| {
                if published.is_none() {
                    published = Some(publish(
                        &cx,
                        &fixture.root,
                        &fixture.root_path,
                        &winner_path,
                        &winner,
                        Topology::Fast,
                        Some(&retained),
                        0x96,
                    ));
                }
                let provider: Arc<dyn Embedder> = match tier {
                    EmbedderTierTag::Fast => fixture.fast.clone(),
                    EmbedderTierTag::Quality => fixture.quality.clone(),
                };
                ready(Ok(provider))
            })
            .await;
        let error = output_error_from(&result.unwrap_err());
        assert!(output.is_empty());
        let knowledge = error
            .authority_publication
            .expect("saved losing publication attempt");
        assert_eq!(knowledge["publication"], "not_committed");
        let loser_path = runtime.cli_input.authority_output_receipt.as_ref().unwrap();
        assert_eq!(knowledge["receipt"], serde_json::json!(loser_path));
        let loser = NativeGenerationReceipt::read(loser_path).unwrap();
        assert_eq!(loser.recovery_attempt().unwrap().expected, expected);
        let winner = published.unwrap();
        assert_ne!(winner.authority, loser.authority);
        let selected = winner.open(&cx, IMAGE_BUDGET).unwrap();
        assert!(
            selected
                .source_documents(&cx, IMAGE_BUDGET)
                .unwrap()
                .iter()
                .all(|document| document.metadata["version"] == "winner")
        );
        assert!(
            retained
                .source_documents(&cx, IMAGE_BUDGET)
                .unwrap()
                .iter()
                .all(|document| document.metadata["version"] == "original")
        );
        assert_eq!(fixture.fast.calls(), 0);
    });
}

#[test]
fn authority_quality_completion_empty_source_binds_both_tiers_without_inference() {
    run_test_with_cx(|cx| async move {
        let fixture = Fixture::with_documents(&cx, Topology::Fast, Vec::new()).await;
        let retained = fixture.receipt.open(&cx, IMAGE_BUDGET).unwrap();
        let mut bounded = completion_runtime(&fixture, "empty-batch");
        bounded.cli_input.authority_max_new_quality_documents = Some(1);
        let before = root_files(&fixture.root_path);
        let (result, loads) = complete(&cx, &bounded, &fixture, &mut Vec::new()).await;
        assert!(
            matches!(result, Err(SearchError::InvalidConfig { ref field, .. }) if field == "index.authority_quality_source")
        );
        assert!(loads.is_empty());
        assert_no_outputs(&bounded);
        assert_eq!(root_files(&fixture.root_path), before);
        let runtime = completion_runtime(&fixture, "empty");
        let mut output = Vec::new();
        complete(&cx, &runtime, &fixture, &mut output)
            .await
            .0
            .unwrap();
        assert_eq!((fixture.fast.calls(), fixture.quality.calls()), (0, 0));
        let data = payload(&output);
        assert_eq!(data["documents"], 0);
        assert_eq!(data["quality_documents_added"], 0);
        assert_eq!(data["quality_documents_remaining"], 0);
        assert_eq!(data["quality_complete"], true);
        assert_eq!(data["topology"], "full_progressive");
        let next = NativeGenerationReceipt::read(
            runtime.cli_input.authority_output_receipt.as_ref().unwrap(),
        )
        .unwrap();
        let reopened = next.open(&cx, IMAGE_BUDGET).unwrap();
        assert_eq!(
            reopened.metadata().commit_range,
            retained.metadata().commit_range
        );
        assert_eq!(
            reopened.retained_snapshot().manifest().components().lexical,
            retained.retained_snapshot().manifest().components().lexical
        );
        assert!(
            reopened
                .source_documents(&cx, IMAGE_BUDGET)
                .unwrap()
                .is_empty()
        );
    });
}
