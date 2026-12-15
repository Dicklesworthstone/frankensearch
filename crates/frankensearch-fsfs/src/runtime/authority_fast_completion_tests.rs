//! Upgrade real retained quality-only authorities through the fsfs route.

use std::collections::BTreeMap;
use std::io;

use frankensearch_index::native_hnsw::HnswParams;

use crate::config::DegradationOverrideMode;
use crate::output_schema::output_error_from;

use super::*;

fn completion_runtime(fixture: &Fixture, label: &str) -> FsfsRuntime {
    let mut runtime = fixture.runtime(None, "unused", 4);
    runtime.cli_input = CliInput {
        command: CliCommand::Index,
        complete_fast: true,
        authority_receipt: Some(fixture.receipt_path.clone()),
        authority_work_dir: Some(fixture.parent.path().join(format!("{label}-work"))),
        authority_output_receipt: Some(fixture.parent.path().join(format!("{label}.json"))),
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
        .run_authority_fast_completion_with_writer_and_loader(cx, output, |tier| {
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

async fn quality_fixture(cx: &Cx, precision: NativeBuildPrecision, graph: bool) -> Fixture {
    let mut fixture = Fixture::new(cx, Topology::Quality).await;
    let previous = fixture.receipt.open(cx, IMAGE_BUDGET).unwrap();
    let retrieval = if graph {
        NativeBuildRetrieval::Hnsw {
            params: HnswParams {
                ef_search: 24,
                ..HnswParams::default()
            },
            seed: 97,
        }
    } else {
        NativeBuildRetrieval::Exact
    };
    let built = NativeIndexBuilder::new(
        fixture.parent.path().join("quality-storage-work"),
        ArtifactGenerationIdentityV1::new(2, [2; 16]).unwrap(),
        fixture.quality.clone(),
    )
    .unwrap()
    .with_fast_storage(precision, retrieval)
    .add_documents(documents("original"))
    .build_exact_generation(
        cx,
        EmbedderTierTag::Quality,
        previous.metadata().commit_range.clone(),
        IMAGE_BUDGET,
    )
    .await
    .unwrap();
    fixture.receipt_path = fixture.parent.path().join("quality-storage.json");
    fixture.receipt = publish(
        cx,
        &fixture.root,
        &fixture.root_path,
        &fixture.receipt_path,
        &built,
        Topology::Quality,
        Some(&previous),
        0x93,
    );
    fixture.fast.reset();
    fixture.quality.reset();
    fixture
}

#[test]
fn authority_fast_completion_preserves_quality_source_and_retained_readers() {
    run_test_with_cx(|cx| async move {
        for precision in [NativeBuildPrecision::F32, NativeBuildPrecision::F16] {
            for graph in [false, true] {
                let fixture = quality_fixture(&cx, precision, graph).await;
                let retained = fixture.receipt.open(&cx, IMAGE_BUDGET).unwrap();
                let source =
                    serde_json::to_value(retained.source_documents(&cx, IMAGE_BUDGET).unwrap())
                        .unwrap();
                let quality_before = retained
                    .search_quality_text(&cx, fixture.quality.as_ref(), "semantic-query", 4)
                    .await
                    .unwrap();
                let original_receipt = fs::read(&fixture.receipt_path).unwrap();
                let old_components = root_files(&fixture.root_path);
                fixture.quality.reset();
                let mut runtime = completion_runtime(&fixture, "completed");
                runtime.config.indexing.embedding_batch_size = 1;
                let mut output = Vec::new();
                let (result, loads) = complete(&cx, &runtime, &fixture, &mut output).await;
                result.unwrap();
                assert_eq!(loads, [EmbedderTierTag::Fast, EmbedderTierTag::Quality]);
                assert_eq!((fixture.fast.calls(), fixture.quality.calls()), (4, 0));
                let data = payload(&output);
                assert_eq!(data["operation"], "complete-fast");
                assert_eq!(data["publication"], "committed");
                assert_eq!(data["serving"], "activated");
                assert_eq!(data["topology_before"], "quality_only");
                assert_eq!(data["topology"], "full_progressive");
                assert_eq!(data["fast_documents_added"], 4);
                assert_eq!(data["quality_vectors_reused"], 4);
                assert_eq!(data["output_receipt_written"], true);
                let next_path = runtime.cli_input.authority_output_receipt.as_ref().unwrap();
                let next = NativeGenerationReceipt::read(next_path).unwrap();
                let reopened = next.open(&cx, IMAGE_BUDGET).unwrap();
                assert_eq!(next.tier, EmbedderTierTag::Fast);
                assert_eq!(
                    next.quality_identity.as_ref(),
                    Some(&fixture.receipt.identity)
                );
                assert!(next.quality_documents.is_none());
                assert_eq!(
                    reopened.quality_retrieval_configuration(),
                    Some(retained.retrieval_configuration())
                );
                assert_eq!(
                    reopened.retrieval_configuration(),
                    NativeBuildRetrieval::Exact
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
                let quality_after = reopened
                    .search_quality_text(&cx, fixture.quality.as_ref(), "semantic-query", 4)
                    .await
                    .unwrap();
                assert_eq!(
                    serde_json::to_value(&quality_after).unwrap(),
                    serde_json::to_value(&quality_before).unwrap()
                );
                assert_eq!(
                    serde_json::to_value(
                        retained
                            .search_quality_text(&cx, fixture.quality.as_ref(), "semantic-query", 4)
                            .await
                            .unwrap()
                    )
                    .unwrap(),
                    serde_json::to_value(&quality_before).unwrap()
                );
                for mode in [Some("fast"), None] {
                    let mut search = fixture.runtime(mode, "semantic-query", 1);
                    search.cli_input.authority_receipt = Some(next_path.clone());
                    let mut result = Vec::new();
                    search
                        .run_authority_search_with_writer_and_loader(&cx, &mut result, |tier| {
                            let provider: Arc<dyn Embedder> = match tier {
                                EmbedderTierTag::Fast => fixture.fast.clone(),
                                EmbedderTierTag::Quality => fixture.quality.clone(),
                            };
                            ready(Ok(provider))
                        })
                        .await
                        .unwrap();
                    let page = payload(&result);
                    assert_eq!(page["mode"], mode.unwrap_or("full"));
                    assert_eq!(
                        page["phase"],
                        if mode.is_some() { "initial" } else { "refined" }
                    );
                    assert_eq!(
                        page["results"][0]["doc_id"],
                        if mode.is_some() {
                            "fast-leader"
                        } else {
                            "quality-leader"
                        }
                    );
                }
                assert_eq!(fs::read(&fixture.receipt_path).unwrap(), original_receipt);
                for (path, bytes) in old_components {
                    if !matches!(
                        path.file_name().and_then(|name| name.to_str()),
                        Some("AUTHORITY" | "LOCK")
                    ) {
                        assert_eq!(fs::read(&path).unwrap(), bytes);
                    }
                }
                for unused in ["missing-original-source", "no-models", "no-catalog"] {
                    assert!(!fixture.parent.path().join(unused).exists());
                }
            }
        }
    });
}

#[test]
fn authority_fast_completion_preflight_refuses_before_loading_or_staging() {
    run_test_with_cx(|cx| async move {
        for topology in [Topology::Fast, Topology::Partial, Topology::Full] {
            let fixture = Fixture::new(&cx, topology).await;
            let before = root_files(&fixture.root_path);
            let runtime = completion_runtime(&fixture, "wrong-topology");
            let mut output = Vec::new();
            let (result, loads) = complete(&cx, &runtime, &fixture, &mut output).await;
            assert!(
                matches!(result, Err(SearchError::InvalidConfig { ref field, .. }) if field == "index.authority_fast_topology")
            );
            assert!(loads.is_empty());
            assert!(output.is_empty());
            assert_no_outputs(&runtime);
            assert_eq!(root_files(&fixture.root_path), before);
        }
        let fixture = Fixture::new(&cx, Topology::Quality).await;
        let before = root_files(&fixture.root_path);
        for case in [
            "source-budget",
            "image-budget",
            "zero-batch",
            "oversized-batch",
            "fast-only",
            "deferred",
            "paused",
            "profile",
            "hard-pause",
            "quality-circuit",
        ] {
            let mut runtime = completion_runtime(&fixture, case);
            match case {
                "source-budget" => runtime.cli_input.authority_max_source_bytes = Some(1),
                "image-budget" => runtime.cli_input.authority_max_image_bytes = Some(1),
                "zero-batch" => runtime.config.indexing.embedding_batch_size = 0,
                "oversized-batch" => runtime.config.indexing.embedding_batch_size = 100_001,
                "fast-only" => runtime.config.search.fast_only = true,
                "deferred" => {
                    runtime.config.pressure.degradation_override =
                        DegradationOverrideMode::ForceEmbedDeferred;
                }
                "paused" => {
                    runtime.config.pressure.degradation_override =
                        DegradationOverrideMode::ForcePaused;
                }
                "profile" => {
                    runtime.config.pressure.profile = crate::config::PressureProfile::Degraded;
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
fn authority_fast_completion_refuses_changed_quality_and_incompatible_fast_input() {
    run_test_with_cx(|cx| async move {
        let fixture = Fixture::new(&cx, Topology::Quality).await;
        let before = root_files(&fixture.root_path);
        for case in ["quality", "input", "kind"] {
            let bad_tier = if case == "quality" {
                EmbedderTierTag::Quality
            } else {
                EmbedderTierTag::Fast
            };
            let mut changed = Producer::new(bad_tier);
            match case {
                "quality" => changed
                    .identity
                    .producer
                    .implementation_revision
                    .push_str("-changed"),
                "input" => {
                    changed.identity.input.canonicalization.push_str("-changed");
                    changed.identity.space.input_contract_fingerprint =
                        changed.identity.input.fingerprint();
                    changed.identity.producer.space_fingerprint =
                        changed.identity.space.fingerprint();
                }
                "kind" => {
                    changed.identity =
                        EmbeddingIdentityBundleV1::explicit_test_model("nonsemantic-fast", 2);
                }
                _ => unreachable!(),
            }
            changed.identity.validate().unwrap();
            let changed = Arc::new(changed);
            let runtime = completion_runtime(&fixture, case);
            let mut output = Vec::new();
            let result = runtime
                .run_authority_fast_completion_with_writer_and_loader(&cx, &mut output, |tier| {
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
            assert!(result.is_err(), "{case}");
            assert_eq!(changed.calls(), 0);
            assert_eq!((fixture.fast.calls(), fixture.quality.calls()), (0, 0));
            assert!(output.is_empty());
            assert_no_outputs(&runtime);
            assert_eq!(root_files(&fixture.root_path), before);
        }
    });
}

#[test]
fn authority_fast_completion_preserves_occupied_destinations_and_rejects_stale_receipt() {
    run_test_with_cx(|cx| async move {
        let fixture = Fixture::new(&cx, Topology::Quality).await;
        let before = root_files(&fixture.root_path);
        for work in [false, true] {
            let mut runtime = completion_runtime(
                &fixture,
                if work {
                    "work-occupied"
                } else {
                    "receipt-occupied"
                },
            );
            let occupied = fixture.parent.path().join(if work {
                "occupied-work"
            } else {
                "occupied-receipt"
            });
            let sentinel = if work {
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
        complete(
            &cx,
            &completion_runtime(&fixture, "winner"),
            &fixture,
            &mut Vec::new(),
        )
        .await
        .0
        .unwrap();
        fixture.fast.reset();
        fixture.quality.reset();
        let before = root_files(&fixture.root_path);
        let stale = completion_runtime(&fixture, "stale");
        let (result, loads) = complete(&cx, &stale, &fixture, &mut Vec::new()).await;
        assert!(result.is_err());
        assert!(loads.is_empty());
        assert_no_outputs(&stale);
        assert_eq!((fixture.fast.calls(), fixture.quality.calls()), (0, 0));
        assert_eq!(root_files(&fixture.root_path), before);
    });
}

#[test]
fn authority_fast_completion_inference_failure_or_cancellation_preserves_quality() {
    struct FailingFast {
        inner: Arc<Producer>,
        calls: AtomicUsize,
        cancel: bool,
    }

    impl Embedder for FailingFast {
        fn identity(&self) -> SearchResult<&EmbeddingIdentityBundleV1> {
            self.inner.identity()
        }
        fn embed<'a>(&'a self, cx: &'a Cx, text: &'a str) -> SearchFuture<'a, Vec<f32>> {
            if self.calls.fetch_add(1, Ordering::SeqCst) == 1 {
                Box::pin(async move {
                    if self.cancel {
                        cx.set_cancel_requested(true);
                        // Return a valid embedding: the completion path must
                        // observe cancellation before publishing the result.
                        self.inner.embed(cx, text).await
                    } else {
                        Err(SearchError::SubsystemError {
                            subsystem: "test_fast_completion",
                            source: Box::new(io::Error::other("fast inference failed")),
                        })
                    }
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
        let fixture = Fixture::new(&cx, Topology::Quality).await;
        let before = root_files(&fixture.root_path);
        for cancel in [false, true] {
            fixture.fast.reset();
            let fast = Arc::new(FailingFast {
                inner: fixture.fast.clone(),
                calls: AtomicUsize::new(0),
                cancel,
            });
            let mut runtime = completion_runtime(
                &fixture,
                if cancel {
                    "cancelled-inference"
                } else {
                    "failed-inference"
                },
            );
            runtime.config.indexing.embedding_batch_size = 1;
            let mut output = Vec::new();
            let result = runtime
                .run_authority_fast_completion_with_writer_and_loader(&cx, &mut output, |tier| {
                    let provider: Arc<dyn Embedder> = match tier {
                        EmbedderTierTag::Fast => fast.clone(),
                        EmbedderTierTag::Quality => fixture.quality.clone(),
                    };
                    ready(Ok(provider))
                })
                .await;
            cx.set_cancel_requested(false);
            assert!(result.is_err());
            if cancel {
                assert!(matches!(result, Err(SearchError::Cancelled { .. })));
            }
            assert_eq!(fast.calls.load(Ordering::SeqCst), 2);
            assert_eq!(
                (fixture.fast.calls(), fixture.quality.calls()),
                (if cancel { 2 } else { 1 }, 0)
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
            fixture.receipt.open(&cx, IMAGE_BUDGET).unwrap();
        }
        fixture.fast.reset();
        let runtime = completion_runtime(&fixture, "retry");
        complete(&cx, &runtime, &fixture, &mut Vec::new())
            .await
            .0
            .unwrap();
        assert_eq!((fixture.fast.calls(), fixture.quality.calls()), (4, 0));
    });
}

#[test]
fn authority_fast_completion_never_rebases_onto_a_concurrent_publisher() {
    run_test_with_cx(|cx| async move {
        let fixture = Fixture::new(&cx, Topology::Quality).await;
        let retained = fixture.receipt.open(&cx, IMAGE_BUDGET).unwrap();
        let expected = retained.retained_snapshot().authority_pair();
        let winner = build(
            &cx,
            &fixture.parent.path().join("winner-work"),
            Topology::Quality,
            2,
            (&fixture.fast, &fixture.quality),
            documents("winner"),
        )
        .await;
        fixture.fast.reset();
        fixture.quality.reset();
        let winner_path = fixture.parent.path().join("winner.json");
        let runtime = completion_runtime(&fixture, "loser");
        let mut published = None;
        let mut output = Vec::new();
        let result = runtime
            .run_authority_fast_completion_with_writer_and_loader(&cx, &mut output, |tier| {
                if published.is_none() {
                    published = Some(publish(
                        &cx,
                        &fixture.root,
                        &fixture.root_path,
                        &winner_path,
                        &winner,
                        Topology::Quality,
                        Some(&retained),
                        0x94,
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
        let knowledge = error.authority_publication.unwrap();
        assert_eq!(knowledge["publication"], "not_committed");
        let loser_path = runtime.cli_input.authority_output_receipt.as_ref().unwrap();
        assert_eq!(knowledge["receipt"], serde_json::json!(loser_path));
        let loser = NativeGenerationReceipt::read(loser_path).unwrap();
        assert_eq!(loser.recovery_attempt().unwrap().expected, expected);
        let selected = published.unwrap().open(&cx, IMAGE_BUDGET).unwrap();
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
        assert_eq!(fixture.quality.calls(), 0);
    });
}

#[test]
fn authority_fast_completion_preserves_committed_receipt_after_output_failure() {
    struct BrokenOutput;
    impl io::Write for BrokenOutput {
        fn write(&mut self, _: &[u8]) -> io::Result<usize> {
            Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "private-fast-output-detail",
            ))
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    run_test_with_cx(|cx| async move {
        let fixture = Fixture::new(&cx, Topology::Quality).await;
        let runtime = completion_runtime(&fixture, "committed");
        let (result, _) = complete(&cx, &runtime, &fixture, &mut BrokenOutput).await;
        let error = output_error_from(&result.unwrap_err());
        let knowledge = error.authority_publication.as_ref().unwrap();
        assert_eq!(knowledge["publication"], "committed");
        assert_eq!(knowledge["operation"], "complete-fast");
        assert_eq!(knowledge["reason"], "result_delivery_failed");
        assert_eq!(knowledge["quality_vectors_reused"], 4);
        let path = runtime.cli_input.authority_output_receipt.as_ref().unwrap();
        assert_eq!(knowledge["receipt"], serde_json::json!(path));
        let selected = NativeGenerationReceipt::read(path).unwrap();
        assert_eq!(selected.topology_name(), "full_progressive");
        selected.open(&cx, IMAGE_BUDGET).unwrap();
        assert_eq!((fixture.fast.calls(), fixture.quality.calls()), (4, 0));
        assert!(
            !serde_json::to_string(&error)
                .unwrap()
                .contains("private-fast-output-detail")
        );
    });
}

#[test]
fn authority_fast_completion_empty_source_binds_both_tiers_without_inference() {
    run_test_with_cx(|cx| async move {
        let fixture = Fixture::with_documents(&cx, Topology::Quality, Vec::new()).await;
        let retained = fixture.receipt.open(&cx, IMAGE_BUDGET).unwrap();
        let runtime = completion_runtime(&fixture, "empty");
        let mut output = Vec::new();
        complete(&cx, &runtime, &fixture, &mut output)
            .await
            .0
            .unwrap();
        assert_eq!((fixture.fast.calls(), fixture.quality.calls()), (0, 0));
        let data = payload(&output);
        assert_eq!(data["documents"], 0);
        assert_eq!(data["fast_documents_added"], 0);
        assert_eq!(data["quality_vectors_reused"], 0);
        assert_eq!(data["topology"], "full_progressive");
        let next = NativeGenerationReceipt::read(
            runtime.cli_input.authority_output_receipt.as_ref().unwrap(),
        )
        .unwrap();
        assert_eq!(
            next.quality_identity.as_ref(),
            Some(&fixture.receipt.identity)
        );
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
