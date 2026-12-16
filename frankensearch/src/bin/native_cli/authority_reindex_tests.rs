use super::*;
use asupersync::time::{TimerDriverHandle, VirtualClock};
use frankensearch::{RerankDocument, RerankScore, Reranker};
use std::sync::Mutex;

const REINDEX_QUERY: &str = "retry private-reindex-query";
const REINDEX_TUNING: &str = r#"{"candidate_multiplier":5,"fast_ef":16,"quality_ef":17,"rrf_k":0,"lexical_weight":2,"semantic_weight":3,"quality_weight":0.2}"#;
const PARTIAL_REINDEX_TOPOLOGY: NativeGenerationTopology =
    NativeGenerationTopology::PartialQuality {
        quality_documents: 1,
        total_documents: 3,
        coverage_ppm: 333_333,
    };

type RerankObservation = (String, Vec<(String, String)>);

struct ReindexReranker {
    calls: AtomicUsize,
    fail_call: usize,
    advance_ns: [u64; 2],
    clock: Arc<VirtualClock>,
    observed: Mutex<Vec<RerankObservation>>,
}

impl Reranker for ReindexReranker {
    fn id(&self) -> &'static str {
        "bound-reindex-reranker"
    }

    fn model_name(&self) -> &str {
        self.id()
    }

    fn rerank<'a>(
        &'a self,
        _: &'a Cx,
        query: &'a str,
        documents: &'a [RerankDocument],
    ) -> SearchFuture<'a, Vec<RerankScore>> {
        Box::pin(async move {
            let call = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
            self.observed.lock().unwrap().push((
                query.to_owned(),
                documents
                    .iter()
                    .map(|document| (document.doc_id.clone(), document.text.clone()))
                    .collect(),
            ));
            self.clock
                .advance(self.advance_ns.get(call - 1).copied().unwrap_or(0));
            if call == self.fail_call {
                return Err(SearchError::RerankFailed {
                    model: self.id().to_owned(),
                    source: "private-reindex-rerank-failure".into(),
                });
            }
            Ok(documents
                .iter()
                .enumerate()
                .map(|(original_rank, document)| RerankScore {
                    doc_id: document.doc_id.clone(),
                    original_rank,
                    score: if document.doc_id == "selected-garden" {
                        1.0
                    } else {
                        0.0
                    },
                    raw_logit: None,
                })
                .collect())
        })
    }
}

fn tuned_reindex_policy(
    cx: &Cx,
    options: &mut Options,
    fail_call: usize,
    advance_ns: [u64; 2],
) -> (query::Policy, Arc<ReindexReranker>) {
    options.timeout_ms = Some(10);
    options.full_query = Some(query::FullQuery::parse(REINDEX_TUNING).unwrap());
    options.reranker = Some(query::RerankerSource::Custom(
        "private-reindex-reranker-source".into(),
    ));
    options.rerank_window = 2;
    let clock = Arc::new(VirtualClock::new());
    let scorer = Arc::new(ReindexReranker {
        calls: AtomicUsize::new(0),
        fail_call,
        advance_ns,
        clock: Arc::clone(&clock),
        observed: Mutex::new(Vec::new()),
    });
    let mut policy = query::Policy::new(cx, options.timeout_ms).unwrap();
    policy.timer = Some(TimerDriverHandle::with_virtual_clock(clock));
    policy.full_query.clone_from(&options.full_query);
    policy.rerank = Some(query::Rerank::new(scorer.clone(), options.rerank_window).unwrap());
    (policy, scorer)
}

struct ReindexProvider {
    inner: Provider,
    queries: AtomicUsize,
    fail_query: AtomicUsize,
    cancel_query: AtomicUsize,
    typed_cancel_query: AtomicUsize,
}

impl Embedder for ReindexProvider {
    fn identity(&self) -> SearchResult<&EmbeddingIdentityBundleV1> {
        self.inner.identity()
    }

    fn embed<'a>(&'a self, cx: &'a Cx, text: &'a str) -> SearchFuture<'a, Vec<f32>> {
        Box::pin(async move {
            if text == REINDEX_QUERY {
                let query = self.queries.fetch_add(1, Ordering::SeqCst) + 1;
                if self.cancel_query.load(Ordering::SeqCst) == query {
                    cx.set_cancel_requested(true);
                    return Err(SearchError::SubsystemError {
                        subsystem: "reindex_test",
                        source: "private cancellation fixture".into(),
                    });
                }
                if self.typed_cancel_query.load(Ordering::SeqCst) == query {
                    return Err(SearchError::Cancelled {
                        phase: "private-reindex-fixture".to_owned(),
                        reason: "provider cancellation without cancelling its caller".to_owned(),
                    });
                }
                if self.fail_query.load(Ordering::SeqCst) == query {
                    return Err(SearchError::SubsystemError {
                        subsystem: "reindex_test",
                        source: "private inference failure must not enter recovery output".into(),
                    });
                }
            }
            self.inner.embed(cx, text).await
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

fn reindex_provider(revision: &str) -> Arc<ReindexProvider> {
    let mut identity = provider_identity();
    identity.producer.implementation_revision = revision.to_owned();
    identity.validate().unwrap();
    Arc::new(ReindexProvider {
        inner: Provider {
            identity,
            calls: AtomicUsize::new(0),
        },
        queries: AtomicUsize::new(0),
        fail_query: AtomicUsize::new(0),
        cancel_query: AtomicUsize::new(0),
        typed_cancel_query: AtomicUsize::new(0),
    })
}

fn reindex_models(
    primary: &Arc<ReindexProvider>,
    quality: Option<&Arc<ReindexProvider>>,
) -> Models {
    Models {
        fast: primary.clone(),
        quality: quality.map(|model| model.clone() as Arc<dyn Embedder>),
    }
}

fn reindex_documents() -> Vec<IndexableDocument> {
    vec![
        IndexableDocument::new("excluded-retry", "retry retry retry network requests")
            .with_metadata("tenant", "excluded"),
        IndexableDocument::new("selected-retry", "retry network requests")
            .with_metadata("tenant", "selected"),
        IndexableDocument::new("selected-garden", "garden flowers")
            .with_metadata("tenant", "selected"),
    ]
}

async fn reindex_build(
    cx: &Cx,
    parent: &Path,
    label: &str,
    sequence: u64,
    topology: NativeGenerationTopology,
    models: &Models,
    ann: bool,
) -> NativeBuiltExactGeneration {
    let retrieval = if ann {
        NativeBuildRetrieval::Hnsw {
            params: HnswParams::default(),
            seed: 47,
        }
    } else {
        NativeBuildRetrieval::Exact
    };
    let mut builder = NativeIndexBuilder::new(
        parent.join(format!("{label}-work")),
        new_generation(sequence).unwrap(),
        Arc::clone(&models.fast),
    )
    .unwrap()
    .with_fast_storage(NativeBuildPrecision::F32, retrieval)
    .add_documents(reindex_documents());
    if let Some(quality) = &models.quality {
        builder = builder
            .with_quality_embedder(Arc::clone(quality))
            .unwrap()
            .with_quality_storage(NativeBuildPrecision::F32, retrieval)
            .unwrap();
    }
    let source = CommitRange { low: 1, high: 5 };
    if topology == NativeGenerationTopology::FullProgressive {
        builder
            .build_progressive_generation(cx, source, DEFAULT_IMAGE_BYTES)
            .await
            .unwrap()
    } else if matches!(topology, NativeGenerationTopology::PartialQuality { .. }) {
        builder
            .build_partial_quality_generation(
                cx,
                source,
                ["selected-retry".to_owned()],
                DEFAULT_IMAGE_BYTES,
            )
            .await
            .unwrap()
    } else {
        builder
            .build_exact_generation(
                cx,
                if topology == NativeGenerationTopology::QualityOnly {
                    EmbedderTierTag::Quality
                } else {
                    EmbedderTierTag::Fast
                },
                source,
                DEFAULT_IMAGE_BYTES,
            )
            .await
            .unwrap()
    }
}

struct ReindexFixture {
    parent: PathBuf,
    root: QualifiedGenerationRoot,
    selected: Receipt,
    previous: NativeGenerationSnapshot,
    primary: Arc<ReindexProvider>,
    quality: Option<Arc<ReindexProvider>>,
}

impl ReindexFixture {
    async fn new(cx: &Cx, topology: NativeGenerationTopology, ann: bool) -> Self {
        let parent = private_parent("bound-reindex");
        let primary = reindex_provider("original-primary");
        let quality = matches!(
            topology,
            NativeGenerationTopology::FullProgressive
                | NativeGenerationTopology::PartialQuality { .. }
        )
        .then(|| reindex_provider("original-quality"));
        let models = reindex_models(&primary, quality.as_ref());
        let built = reindex_build(cx, &parent, "before", 1, topology, &models, ann).await;
        let root_path = parent.join("root");
        let initial_root = create_root(&root_path).expect("qualified Linux root is required");
        let published = stage_and_publish(
            cx,
            &initial_root,
            &root_path,
            &parent.join("before.json"),
            &built,
            None,
            PublicationOptions::unscoped(DEFAULT_IMAGE_BYTES),
        )
        .unwrap();
        // Independent admission observes fresh atime/directory metadata while
        // retaining the same root/LOCK/AUTHORITY security identities.
        let root = admit_root(&root_path).unwrap();
        let previous = published
            .receipt
            .open_on_root(cx, &initial_root, DEFAULT_IMAGE_BYTES)
            .unwrap();
        Self {
            parent,
            root,
            selected: published.receipt,
            previous,
            primary,
            quality,
        }
    }

    fn options(&self) -> Options {
        let mut arguments = retained_rebuild_arguments();
        arguments.extend([
            "--migrate-model",
            "--query",
            REINDEX_QUERY,
            "--rollback-receipt",
            "rollback.json",
            "--limit",
            "2",
            "--filter",
            r#"{"metadata":{"tenant":"selected"}}"#,
        ]);
        if self.selected.quality_documents.is_some() {
            arguments.extend(["--mode", "partial"]);
        }
        let mut options = parse(&arguments).unwrap().unwrap();
        options.from_receipt = Some(self.parent.join("before.json"));
        options.receipt = self.parent.join("after.json");
        options.rollback_receipt = Some(self.parent.join("rollback.json"));
        options.work = Some(self.parent.join("unused-options-work"));
        options
    }

    fn migration_options(&self) -> Options {
        let mut arguments = retained_rebuild_arguments();
        arguments.push("--migrate-model");
        let mut options = parse(&arguments).unwrap().unwrap();
        options.from_receipt = Some(self.parent.join("before.json"));
        options.receipt = self.parent.join("after.json");
        options.work = Some(self.parent.join("migration-work"));
        options
    }

    fn replacements(&self) -> (Arc<ReindexProvider>, Option<Arc<ReindexProvider>>, Models) {
        let primary = reindex_provider("replacement-primary");
        let quality = self
            .quality
            .as_ref()
            .map(|_| reindex_provider("replacement-quality"));
        let models = reindex_models(&primary, quality.as_ref());
        (primary, quality, models)
    }

    async fn build(&self, cx: &Cx, models: &Models, ann: bool) -> NativeBuiltExactGeneration {
        if matches!(
            self.previous.topology(),
            NativeGenerationTopology::PartialQuality { .. }
        ) {
            let retrieval = if ann {
                NativeBuildRetrieval::Hnsw {
                    params: HnswParams::default(),
                    seed: 47,
                }
            } else {
                NativeBuildRetrieval::Exact
            };
            // Keep the original lexical image, including its freshness witness.
            // A fresh Quill build can differ even with identical source text.
            return self
                .previous
                .begin_partial_quality_model_migration(
                    cx,
                    self.parent.join("after-work"),
                    new_generation(2).unwrap(),
                    Arc::clone(&models.fast),
                    Arc::clone(models.quality.as_ref().unwrap()),
                    MAX_INPUT_BYTES,
                )
                .unwrap()
                .with_fast_storage(NativeBuildPrecision::F32, retrieval)
                .with_quality_storage(NativeBuildPrecision::F32, retrieval)
                .unwrap()
                .build(
                    cx,
                    self.previous.metadata().commit_range.clone(),
                    DEFAULT_IMAGE_BYTES,
                )
                .await
                .unwrap();
        }
        reindex_build(
            cx,
            &self.parent,
            "after",
            2,
            self.previous.topology(),
            models,
            ann,
        )
        .await
    }
}

#[test]
fn bound_partial_reindex_preserves_covered_ids_and_truthful_recovery_after_filtered_replay() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        for ann in [false, true] {
            for stream in [false, true] {
                let fixture = ReindexFixture::new(&cx, PARTIAL_REINDEX_TOPOLOGY, ann).await;
                let (primary, quality, loaded) = fixture.replacements();
                let quality = quality.unwrap();
                let old_receipt = fs::read(fixture.parent.join("before.json")).unwrap();
                let mut options = fixture.options();
                options.stream = stream;
                let mut loaded = Some(loaded);
                let mut requested = Vec::new();
                let mut output = Vec::new();
                Box::pin(rebuild_with_loader(&cx, &options, &mut output, |mode| {
                    requested.push(mode);
                    Ok(loaded.take().expect("replacement models load only once"))
                }))
                .await
                .unwrap();
                assert_eq!(requested, [QueryMode::Full]);
                assert_eq!(primary.queries.load(Ordering::SeqCst), 2);
                assert_eq!(quality.queries.load(Ordering::SeqCst), 2);
                assert_eq!(primary.inner.calls.load(Ordering::SeqCst), 5);
                assert_eq!(quality.inner.calls.load(Ordering::SeqCst), 3);
                let after = Receipt::read(&options.receipt).unwrap();
                assert_eq!(after.schema, PARTIAL_QUALITY_RECEIPT_SCHEMA);
                assert_eq!(after.quality_documents, Some(1));
                assert_eq!(after.documents, 3);
                let active = after
                    .open_on_root(&cx, &fixture.root, DEFAULT_IMAGE_BYTES)
                    .unwrap();
                assert_eq!(active.topology(), PARTIAL_REINDEX_TOPOLOGY);
                assert_eq!(active.authority().sequence, 2);
                assert_eq!(
                    active.partial_quality_document_ids(&cx).unwrap(),
                    ["selected-retry"]
                );
                assert_eq!(
                    active.metadata().commit_range,
                    fixture.previous.metadata().commit_range
                );
                assert_eq!(
                    active.retrieval_configuration(),
                    fixture.previous.retrieval_configuration()
                );
                assert_eq!(
                    active.quality_retrieval_configuration(),
                    fixture.previous.quality_retrieval_configuration()
                );
                assert_eq!(
                    active.retained_snapshot().manifest().components().lexical,
                    fixture
                        .previous
                        .retained_snapshot()
                        .manifest()
                        .components()
                        .lexical
                );
                assert_eq!(
                    serde_json::to_value(active.source_documents(&cx, MAX_INPUT_BYTES).unwrap())
                        .unwrap(),
                    serde_json::to_value(
                        fixture
                            .previous
                            .source_documents(&cx, MAX_INPUT_BYTES)
                            .unwrap()
                    )
                    .unwrap()
                );
                let covered =
                    frankensearch_core::generation::CanonicalDocsetV1::from_ordered_live_documents(
                        ["selected-retry"],
                    )
                    .unwrap()
                    .digest();
                let responses = frames(&output);
                assert_eq!(responses.len(), if stream { 2 } else { 1 });
                assert_eq!(responses.last().unwrap()["phase"], "refined");
                if stream {
                    assert_eq!(responses[0]["phase"], "initial");
                }
                for response in &responses {
                    assert_eq!(response["mode"], "partial");
                    assert_eq!(response["publication"], "committed");
                    assert_eq!(response["replay"], "complete");
                    assert_eq!(
                        response["recovery"]["plan"]["state"]["state"],
                        "identity_mismatch"
                    );
                    assert_eq!(
                        response["recovery"]["binding"]["partial_quality"]["documents"],
                        1
                    );
                    assert_eq!(
                        response["recovery"]["binding"]["partial_quality"]["document_set_sha256"],
                        serde_json::json!(covered)
                    );
                    assert_eq!(
                        response["recovery_result"]["state"]["state"],
                        "partial_quality_coverage"
                    );
                    assert_eq!(
                        response["recovery_result"]["state"]["detail"]["coverage_ppm"],
                        333_333
                    );
                    assert_eq!(response["scope"]["eligible_documents"], 2);
                    assert!(
                        response["results"].as_array().unwrap().iter().all(|hit| {
                            hit["doc_id"].as_str().unwrap().starts_with("selected-")
                        })
                    );
                }
                assert!(!String::from_utf8(output).unwrap().contains(REINDEX_QUERY));
                assert!(!options.rollback_receipt.as_ref().unwrap().exists());
                assert_eq!(
                    fs::read(fixture.parent.join("before.json")).unwrap(),
                    old_receipt
                );
                assert_eq!(fixture.primary.queries.load(Ordering::SeqCst), 0);
                assert_eq!(
                    fixture
                        .quality
                        .as_ref()
                        .unwrap()
                        .queries
                        .load(Ordering::SeqCst),
                    0
                );
            }
        }
    });
}

#[test]
fn bound_partial_reindex_preview_and_replay_failures_preserve_exact_partial_authority() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        for fail_query in [1, 2] {
            let fixture = ReindexFixture::new(&cx, PARTIAL_REINDEX_TOPOLOGY, false).await;
            let (primary, quality, loaded) = fixture.replacements();
            let quality = quality.unwrap();
            quality.fail_query.store(fail_query, Ordering::SeqCst);
            let built = fixture.build(&cx, &loaded, false).await;
            let options = fixture.options();
            let authority = fs::read(fixture.selected.root.join("AUTHORITY")).unwrap();
            let old_receipt = fs::read(fixture.parent.join("before.json")).unwrap();
            let mut output = Vec::new();
            let error = reindex::execute(
                &cx,
                &options,
                &fixture.root,
                &fixture.selected,
                &fixture.previous,
                &built,
                &loaded,
                &mut output,
            )
            .await
            .unwrap_err();
            let report = publication_failure(error.as_ref()).unwrap();
            assert!(output.is_empty());
            assert!(
                !serde_json::to_string(&report)
                    .unwrap()
                    .contains("private inference failure")
            );
            assert_eq!(primary.queries.load(Ordering::SeqCst), fail_query);
            assert_eq!(quality.queries.load(Ordering::SeqCst), fail_query);
            assert_eq!(
                fs::read(fixture.parent.join("before.json")).unwrap(),
                old_receipt
            );
            if fail_query == 1 {
                assert_eq!(report["publication"], "not_attempted");
                assert_eq!(report["reason"], "preview_refused");
                assert!(!options.receipt.exists());
                assert!(!options.rollback_receipt.as_ref().unwrap().exists());
                assert_eq!(
                    fs::read(fixture.selected.root.join("AUTHORITY")).unwrap(),
                    authority
                );
            } else {
                assert_eq!(report["publication"], "committed");
                assert_eq!(report["replay"], "failed");
                assert_eq!(report["rollback"]["status"], "committed");
                let failed = Receipt::read(&options.receipt).unwrap();
                let restored = Receipt::read(options.rollback_receipt.as_ref().unwrap()).unwrap();
                assert_eq!(failed.authority().unwrap().sequence, 2);
                assert_eq!(restored.authority().unwrap().sequence, 3);
                assert_eq!(restored.schema, PARTIAL_QUALITY_RECEIPT_SCHEMA);
                assert_eq!(restored.quality_documents, Some(1));
                assert_eq!(restored.generation, fixture.selected.generation);
                assert_eq!(restored.identity, fixture.selected.identity);
                assert_eq!(restored.quality_identity, fixture.selected.quality_identity);
                let active = restored
                    .open_on_root(&cx, &fixture.root, DEFAULT_IMAGE_BYTES)
                    .unwrap();
                assert_eq!(active.topology(), PARTIAL_REINDEX_TOPOLOGY);
                assert_eq!(active.metadata(), fixture.previous.metadata());
                assert_eq!(
                    active.partial_quality_document_ids(&cx).unwrap(),
                    ["selected-retry"]
                );
                assert!(
                    failed
                        .open_on_root(&cx, &fixture.root, DEFAULT_IMAGE_BYTES)
                        .is_err()
                );
            }
        }
    });
}

#[test]
fn bound_partial_reindex_requires_explicit_partial_mode_and_retained_source_before_loading_models()
{
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        let fixture = ReindexFixture::new(&cx, PARTIAL_REINDEX_TOPOLOGY, false).await;
        let authority = fs::read(fixture.selected.root.join("AUTHORITY")).unwrap();
        for (mode, retained_source) in [
            (None, true),
            (Some(QueryMode::Full), true),
            (Some(QueryMode::Partial), false),
        ] {
            let mut options = fixture.options();
            options.mode = mode;
            options.retained_source = retained_source;
            let mut loads = 0;
            let mut output = Vec::new();
            assert!(
                Box::pin(rebuild_with_loader(&cx, &options, &mut output, |_| {
                    loads += 1;
                    Err(bad("invalid partial recovery must not load models"))
                }))
                .await
                .is_err()
            );
            assert_eq!(loads, 0);
            assert!(output.is_empty());
            assert!(!options.work.as_ref().unwrap().exists());
            assert!(!options.receipt.exists());
            assert!(!options.rollback_receipt.as_ref().unwrap().exists());
            assert_eq!(
                fs::read(fixture.selected.root.join("AUTHORITY")).unwrap(),
                authority
            );
        }
    });
}

#[test]
fn bound_partial_reindex_refuses_same_count_quality_membership_substitution_before_queries() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        let seed = ReindexFixture::new(&cx, NativeGenerationTopology::FastOnly, false).await;
        let quality = reindex_provider("replacement-quality");
        let loaded = reindex_models(&seed.primary, Some(&quality));
        // Both candidates retain one seed's exact lexical image. Independent
        // Quill builds would carry different wall-clock freshness witnesses.
        let built = seed
            .previous
            .begin_quality_completion(
                &cx,
                seed.parent.join("substituted-work"),
                new_generation(3).unwrap(),
                seed.primary.clone(),
                quality.clone(),
                MAX_INPUT_BYTES,
            )
            .unwrap()
            .build_partial(&cx, ["selected-garden".to_owned()], DEFAULT_IMAGE_BYTES)
            .await
            .unwrap();
        let original = seed
            .previous
            .begin_quality_completion(
                &cx,
                seed.parent.join("selected-partial-work"),
                new_generation(2).unwrap(),
                seed.primary.clone(),
                reindex_provider("original-quality"),
                MAX_INPUT_BYTES,
            )
            .unwrap()
            .build_partial(&cx, ["selected-retry".to_owned()], DEFAULT_IMAGE_BYTES)
            .await
            .unwrap();
        let prepared =
            prepare_partial_quality_completion(&cx, &original, &seed.previous, DEFAULT_IMAGE_BYTES)
                .unwrap();
        let root = admit_root(&seed.selected.root).unwrap();
        let selected_path = seed.parent.join("selected-partial.json");
        let selected = stage_prepared_and_publish(
            &cx,
            &root,
            &seed.selected.root,
            &selected_path,
            &original,
            prepared,
            PublicationOptions::unscoped(DEFAULT_IMAGE_BYTES),
        )
        .unwrap();
        let lexical = frankensearch_core::generation::GenerationComponentRole::Lexical;
        assert_eq!(
            built.component_bytes(lexical),
            selected
                .snapshot
                .retained_snapshot()
                .closure()
                .bytes(lexical),
        );
        let authority = fs::read(seed.selected.root.join("AUTHORITY")).unwrap();
        let mut options = seed.options();
        options.from_receipt = Some(selected_path);
        options.mode = Some(QueryMode::Partial);
        let mut output = Vec::new();
        let error = reindex::execute(
            &cx,
            &options,
            &root,
            &selected.receipt,
            &selected.snapshot,
            &built,
            &loaded,
            &mut output,
        )
        .await
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("partial_quality_rebuild_coverage_mismatch")
        );
        assert!(output.is_empty());
        assert_eq!(seed.primary.queries.load(Ordering::SeqCst), 0);
        assert_eq!(quality.queries.load(Ordering::SeqCst), 0);
        assert!(!options.receipt.exists());
        assert!(!options.rollback_receipt.as_ref().unwrap().exists());
        assert_eq!(
            fs::read(seed.selected.root.join("AUTHORITY")).unwrap(),
            authority
        );
    });
}

#[test]
fn bound_partial_reindex_preserves_tuning_and_reranking_and_reports_partial_coverage() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        let fixture = ReindexFixture::new(&cx, PARTIAL_REINDEX_TOPOLOGY, false).await;
        let (primary, quality, loaded) = fixture.replacements();
        let built = fixture.build(&cx, &loaded, false).await;
        let mut options = fixture.options();
        options.stream = true;
        let (policy, reranker) = tuned_reindex_policy(&cx, &mut options, 0, [4_000_000; 2]);
        let mut output = Vec::new();
        reindex::execute_with_policy(
            &cx,
            &options,
            &fixture.root,
            &fixture.selected,
            &fixture.previous,
            &built,
            &loaded,
            &policy,
            &mut output,
        )
        .await
        .unwrap();
        let response = frames(&output);
        assert_eq!(response.len(), 3);
        assert_eq!(response[0]["phase"], "initial");
        assert_eq!(response[1]["phase"], "refined");
        assert_eq!(response[2]["phase"], "reranked");
        assert_eq!(response[2]["results"][0]["doc_id"], "selected-garden");
        assert_eq!(
            response[2]["recovery_result"]["state"]["state"],
            "partial_quality_coverage"
        );
        assert_eq!(reranker.calls.load(Ordering::SeqCst), 2);
        assert_eq!(primary.queries.load(Ordering::SeqCst), 2);
        assert_eq!(quality.unwrap().queries.load(Ordering::SeqCst), 2);
        assert!(!options.rollback_receipt.as_ref().unwrap().exists());
    });
}

#[test]
fn retained_model_migration_reembeds_only_the_changed_tier_before_bound_replay() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        for change_primary in [false, true] {
            for ann in [false, true] {
                let fixture =
                    ReindexFixture::new(&cx, NativeGenerationTopology::FullProgressive, ann).await;
                // Both providers share their ID, dimension and output vectors.
                // Only complete producer identity can decide inference reuse.
                let primary = reindex_provider(if change_primary {
                    "replacement-primary"
                } else {
                    "original-primary"
                });
                let quality = reindex_provider(if change_primary {
                    "original-quality"
                } else {
                    "replacement-quality"
                });
                let mut loaded = Some(reindex_models(&primary, Some(&quality)));
                let options = fixture.options();
                let mut output = Vec::new();
                Box::pin(rebuild_with_loader(&cx, &options, &mut output, |mode| {
                    assert_eq!(mode, QueryMode::Full);
                    Ok(loaded.take().expect("migration models load only once"))
                }))
                .await
                .unwrap();
                assert_eq!(primary.queries.load(Ordering::SeqCst), 2);
                assert_eq!(quality.queries.load(Ordering::SeqCst), 2);
                assert_eq!(
                    primary.inner.calls.load(Ordering::SeqCst),
                    if change_primary { 5 } else { 2 },
                    "only a changed primary embeds the three retained documents"
                );
                assert_eq!(
                    quality.inner.calls.load(Ordering::SeqCst),
                    if change_primary { 2 } else { 5 },
                    "only a changed quality model embeds the three retained documents"
                );
                let after = Receipt::read(&options.receipt).unwrap();
                assert_eq!(after.identity == fixture.selected.identity, !change_primary);
                assert_eq!(
                    after.quality_identity == fixture.selected.quality_identity,
                    change_primary
                );
                let active = after
                    .open_on_root(&cx, &fixture.root, DEFAULT_IMAGE_BYTES)
                    .unwrap();
                assert_eq!(active.topology(), NativeGenerationTopology::FullProgressive);
                assert_eq!(
                    active.retrieval_configuration(),
                    fixture.previous.retrieval_configuration()
                );
                assert_eq!(
                    active.quality_retrieval_configuration(),
                    fixture.previous.quality_retrieval_configuration()
                );
                assert_eq!(
                    active.metadata().commit_range,
                    fixture.previous.metadata().commit_range
                );
                assert_eq!(
                    serde_json::to_value(active.source_documents(&cx, MAX_INPUT_BYTES).unwrap())
                        .unwrap(),
                    serde_json::to_value(
                        fixture
                            .previous
                            .source_documents(&cx, MAX_INPUT_BYTES)
                            .unwrap()
                    )
                    .unwrap()
                );
                let responses = frames(&output);
                assert_eq!(responses.len(), 1);
                assert_eq!(responses[0]["publication"], "committed");
                assert_eq!(responses[0]["replay"], "complete");
                assert_eq!(responses[0]["scope"]["eligible_documents"], 2);
                assert!(!options.rollback_receipt.as_ref().unwrap().exists());
                assert_eq!(fixture.primary.inner.calls.load(Ordering::SeqCst), 3);
                assert_eq!(
                    fixture
                        .quality
                        .as_ref()
                        .unwrap()
                        .inner
                        .calls
                        .load(Ordering::SeqCst),
                    3
                );
            }
        }
    });
}

#[test]
fn retained_model_migration_with_unchanged_models_publishes_without_inference() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        for topology in [
            NativeGenerationTopology::FastOnly,
            NativeGenerationTopology::QualityOnly,
            NativeGenerationTopology::FullProgressive,
        ] {
            for ann in [false, true] {
                let fixture = ReindexFixture::new(&cx, topology, ann).await;
                let primary = reindex_provider("original-primary");
                let quality = fixture
                    .quality
                    .as_ref()
                    .map(|_| reindex_provider("original-quality"));
                let mut loaded = Some(reindex_models(&primary, quality.as_ref()));
                let options = fixture.migration_options();
                let mut output = Vec::new();
                Box::pin(rebuild_with_loader(&cx, &options, &mut output, |mode| {
                    assert_eq!(mode, fixture.selected.query_mode(None).unwrap());
                    Ok(loaded.take().expect("migration models load only once"))
                }))
                .await
                .unwrap();
                assert_eq!(primary.inner.calls.load(Ordering::SeqCst), 0);
                assert_eq!(primary.queries.load(Ordering::SeqCst), 0);
                if let Some(quality) = &quality {
                    assert_eq!(quality.inner.calls.load(Ordering::SeqCst), 0);
                    assert_eq!(quality.queries.load(Ordering::SeqCst), 0);
                }
                let after = Receipt::read(&options.receipt).unwrap();
                assert_eq!(after.identity, fixture.selected.identity);
                assert_eq!(after.quality_identity, fixture.selected.quality_identity);
                assert_eq!(
                    after.generation.sequence,
                    fixture.selected.generation.sequence + 1
                );
                let active = after
                    .open_on_root(&cx, &fixture.root, DEFAULT_IMAGE_BYTES)
                    .unwrap();
                assert_eq!(active.topology(), topology);
                assert_eq!(
                    active.retrieval_configuration(),
                    fixture.previous.retrieval_configuration()
                );
                assert_eq!(
                    active.quality_retrieval_configuration(),
                    fixture.previous.quality_retrieval_configuration()
                );
                assert_eq!(
                    active.source_documents(&cx, MAX_INPUT_BYTES).unwrap().len(),
                    3
                );
                let responses = frames(&output);
                assert_eq!(responses.len(), 1);
                assert_eq!(responses[0]["event"], "rebuilt");
                assert_eq!(responses[0]["publication"], "committed");
                assert_eq!(responses[0]["model_migrated"], false);
            }
        }
    });
}

#[test]
fn retained_model_migration_refuses_unauthorized_topology_and_input_changes_before_inference() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        let fixture =
            ReindexFixture::new(&cx, NativeGenerationTopology::FullProgressive, true).await;
        let before = fs::read(fixture.selected.root.join("AUTHORITY")).unwrap();
        for refusal in [
            "authorization",
            "topology",
            "primary-input",
            "quality-input",
        ] {
            let mut primary = reindex_provider("original-primary");
            let mut quality = reindex_provider("replacement-quality");
            let mut options = fixture.migration_options();
            options.work = Some(fixture.parent.join(format!("refused-{refusal}-work")));
            options.receipt = fixture.parent.join(format!("refused-{refusal}.json"));
            let reason = match refusal {
                "authorization" => {
                    options.migrate_model = false;
                    "requires --migrate-model"
                }
                "topology" => "providers do not match the selected topology",
                _ => {
                    let provider = if refusal == "primary-input" {
                        &mut primary
                    } else {
                        &mut quality
                    };
                    let identity = &mut Arc::get_mut(provider).unwrap().inner.identity;
                    identity
                        .input
                        .canonicalization
                        .push_str("-different-preparation");
                    identity.space.input_contract_fingerprint = identity.input.fingerprint();
                    identity.producer.space_fingerprint = identity.space.fingerprint();
                    identity.validate().unwrap();
                    "retained source cannot migrate its prepared-input contract"
                }
            };
            let mut loaded = Some(reindex_models(
                &primary,
                (refusal != "topology").then_some(&quality),
            ));
            let mut output = Vec::new();
            let error = Box::pin(rebuild_with_loader(&cx, &options, &mut output, |_| {
                Ok(loaded.take().expect("migration models load only once"))
            }))
            .await
            .unwrap_err();
            assert!(error.to_string().contains(reason), "{refusal}: {error}");
            assert_eq!(primary.inner.calls.load(Ordering::SeqCst), 0);
            assert_eq!(quality.inner.calls.load(Ordering::SeqCst), 0);
            assert!(output.is_empty());
            assert!(!options.work.as_ref().unwrap().exists());
            assert!(!options.receipt.exists());
            assert_eq!(
                fs::read(fixture.selected.root.join("AUTHORITY")).unwrap(),
                before
            );
        }
    });
}

#[test]
fn bound_reindex_previews_publishes_and_replays_every_complete_topology_and_filter() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        for topology in [
            NativeGenerationTopology::FastOnly,
            NativeGenerationTopology::QualityOnly,
            NativeGenerationTopology::FullProgressive,
        ] {
            for ann in [false, true] {
                let fixture = ReindexFixture::new(&cx, topology, ann).await;
                let (primary, quality, loaded) = fixture.replacements();
                let mut options = fixture.options();
                options.stream = topology == NativeGenerationTopology::FullProgressive && !ann;
                let replacement_retrieval = if ann {
                    NativeBuildRetrieval::Exact
                } else {
                    NativeBuildRetrieval::Hnsw {
                        params: HnswParams::default(),
                        seed: 47,
                    }
                };
                options.retrieval = Some(replacement_retrieval);
                let mut loaded = Some(loaded);
                let mut requested = Vec::new();
                let mut output = Vec::new();
                Box::pin(rebuild_with_loader(&cx, &options, &mut output, |mode| {
                    requested.push(mode);
                    Ok(loaded.take().expect("replacement models load only once"))
                }))
                .await
                .unwrap();
                assert_eq!(requested, [fixture.selected.query_mode(None).unwrap()]);
                let responses = frames(&output);
                assert_eq!(responses.len(), if options.stream { 2 } else { 1 });
                assert_eq!(primary.queries.load(Ordering::SeqCst), 2);
                if let Some(quality) = quality {
                    assert_eq!(quality.queries.load(Ordering::SeqCst), 2);
                }
                let after = Receipt::read(&options.receipt).unwrap();
                let active = after
                    .open_on_root(&cx, &fixture.root, DEFAULT_IMAGE_BYTES)
                    .unwrap();
                assert_eq!(
                    active.authority().sequence,
                    fixture.previous.authority().sequence + 1
                );
                assert_eq!(active.topology(), topology);
                assert_eq!(
                    active.metadata().commit_range,
                    fixture.previous.metadata().commit_range
                );
                assert_eq!(
                    after.generation.sequence,
                    fixture.selected.generation.sequence + 1
                );
                assert_eq!(active.retrieval_configuration(), replacement_retrieval);
                assert_eq!(
                    active.quality_retrieval_configuration(),
                    (topology == NativeGenerationTopology::FullProgressive)
                        .then_some(replacement_retrieval)
                );
                for response in &responses {
                    assert_eq!(response["operation"], "reindex");
                    assert_eq!(response["publication"], "committed");
                    assert_eq!(response["replay"], "complete");
                    assert_eq!(
                        response["recovery"]["plan"]["state"]["state"],
                        "identity_mismatch"
                    );
                    assert_eq!(response["recovery_result"]["state"]["state"], "ready");
                    assert_eq!(
                        response["recovery"]["binding"]["candidate_authority"],
                        serde_json::json!(after.authority)
                    );
                    assert_eq!(
                        response["recovery"]["binding"]["expected_authority"],
                        serde_json::json!(fixture.selected.authority)
                    );
                    assert_eq!(response["scope"]["eligible_documents"], 2);
                    assert!(
                        response["results"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .all(|hit| hit["doc_id"].as_str().unwrap().starts_with("selected-"))
                    );
                }
                let text = String::from_utf8(output).unwrap();
                assert!(!text.contains(REINDEX_QUERY));
                assert!(!options.rollback_receipt.as_ref().unwrap().exists());
                let original = fixture
                    .previous
                    .source_documents(&cx, MAX_INPUT_BYTES)
                    .unwrap();
                assert_eq!(original.len(), 3);
                assert_eq!(fixture.primary.queries.load(Ordering::SeqCst), 0);
                if let Some(quality) = fixture.quality {
                    assert_eq!(quality.queries.load(Ordering::SeqCst), 0);
                }
            }
        }
    });
}

#[test]
fn bound_reindex_preserves_semantic_reranking_and_gives_each_query_its_original_budget() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        for topology in [
            NativeGenerationTopology::FastOnly,
            NativeGenerationTopology::QualityOnly,
            NativeGenerationTopology::FullProgressive,
        ] {
            for ann in [false, true] {
                for stream in [false, true] {
                    let fixture = ReindexFixture::new(&cx, topology, ann).await;
                    let (primary, quality, loaded) = fixture.replacements();
                    let built = fixture.build(&cx, &loaded, ann).await;
                    let mut options = fixture.options();
                    options.stream = stream;
                    // Each complete query spends seven of its ten milliseconds.
                    // Reusing the preview's absolute deadline would reject replay.
                    let (mut policy, scorer) =
                        tuned_reindex_policy(&cx, &mut options, 0, [7_000_000, 7_000_000]);
                    if topology != NativeGenerationTopology::FullProgressive {
                        options.full_query = None;
                        policy.full_query = None;
                    }
                    let mut output = Vec::new();
                    reindex::execute_with_policy(
                        &cx,
                        &options,
                        &fixture.root,
                        &fixture.selected,
                        &fixture.previous,
                        &built,
                        &loaded,
                        &policy,
                        &mut output,
                    )
                    .await
                    .unwrap();
                    assert_eq!(primary.queries.load(Ordering::SeqCst), 2);
                    if let Some(quality) = quality {
                        assert_eq!(quality.queries.load(Ordering::SeqCst), 2);
                    }
                    assert_eq!(scorer.calls.load(Ordering::SeqCst), 2);
                    assert!(policy.timer.as_ref().unwrap().is_empty());
                    {
                        let observed = scorer.observed.lock().unwrap();
                        assert_eq!(observed.len(), 2);
                        assert_eq!(observed[0], observed[1]);
                        assert_eq!(observed[0].0, REINDEX_QUERY);
                        assert_eq!(observed[0].1.len(), 2);
                        assert!(
                            observed[0].1.iter().all(|(id, text)| {
                                id.starts_with("selected-") && !text.is_empty()
                            })
                        );
                        drop(observed);
                    }
                    let responses = frames(&output);
                    assert_eq!(
                        responses.len(),
                        if stream {
                            if topology == NativeGenerationTopology::FullProgressive {
                                3
                            } else {
                                2
                            }
                        } else {
                            1
                        }
                    );
                    let last = responses.last().unwrap();
                    assert_eq!(last["phase"], "reranked");
                    assert_eq!(last["results"][0]["doc_id"], "selected-garden");
                    assert_eq!(last["reranker"], scorer.id());
                    assert_eq!(last["rerank_window"], 2);
                    assert_eq!(last["timeout_ms"], 10);
                    if topology == NativeGenerationTopology::QualityOnly {
                        assert!(
                            last["results"]
                                .as_array()
                                .unwrap()
                                .iter()
                                .all(|hit| hit["fast_score"].is_null()
                                    && hit["quality_score"].is_number())
                        );
                    }
                    assert!(!options.rollback_receipt.as_ref().unwrap().exists());

                    // Compare the complete recovery replay with the ordinary
                    // retained query executor over the same admitted publication.
                    let receipt = Receipt::read(&options.receipt).unwrap();
                    let active = Arc::new(
                        receipt
                            .open_on_root(&cx, &fixture.root, DEFAULT_IMAGE_BYTES)
                            .unwrap(),
                    );
                    let scope = prepare_scope(
                        &cx,
                        &active,
                        options.filter.as_ref(),
                        options.max_source_bytes,
                    )
                    .unwrap();
                    let mut ordinary = Vec::new();
                    query_admitted(
                        &cx,
                        &active,
                        scope.as_ref(),
                        &loaded,
                        QueryPlan {
                            text: REINDEX_QUERY,
                            limit: options.limit,
                            mode: receipt.query_mode(None).unwrap(),
                            stream: true,
                            deadline: None,
                            policy: Some(&policy),
                            max_source_bytes: options.max_source_bytes,
                        },
                        |phase, results| {
                            ordinary.push((phase, serde_json::to_value(results).unwrap()));
                            Ok(())
                        },
                    )
                    .await
                    .unwrap();
                    for response in &responses {
                        let phase = response["phase"].as_str().unwrap();
                        let (_, results) = ordinary
                            .iter()
                            .find(|(ordinary_phase, _)| *ordinary_phase == phase)
                            .unwrap();
                        // Compare both complete pages as a JSONL consumer sees
                        // them. Parsing a decimal score can change the last
                        // bit of its in-memory f64 representation.
                        let bytes = serde_json::to_vec(results).unwrap();
                        let expected: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
                        assert_eq!(response["results"], expected);
                    }
                    // A default query is a negative control: losing the configured
                    // fusion policy must change the actual Initial scores.
                    let mut defaults = Vec::new();
                    query_admitted(
                        &cx,
                        &active,
                        scope.as_ref(),
                        &loaded,
                        QueryPlan {
                            text: REINDEX_QUERY,
                            limit: options.limit,
                            mode: receipt.query_mode(None).unwrap(),
                            stream: true,
                            deadline: None,
                            policy: None,
                            max_source_bytes: options.max_source_bytes,
                        },
                        |phase, results| {
                            defaults.push((phase, serde_json::to_value(results).unwrap()));
                            Ok(())
                        },
                    )
                    .await
                    .unwrap();
                    if topology == NativeGenerationTopology::FullProgressive {
                        assert_ne!(ordinary[0].1, defaults[0].1);
                    } else {
                        assert_eq!(ordinary.len(), 2);
                        assert_eq!(defaults.len(), 1);
                        assert_ne!(
                            ordinary[1].1, defaults[0].1,
                            "single-tier recovery must preserve the requested final ranking"
                        );
                    }
                    let report = String::from_utf8(output).unwrap();
                    assert!(!report.contains(REINDEX_QUERY));
                    assert!(!report.contains("private-reindex-reranker-source"));
                }
            }
        }
    });
}

#[test]
fn bound_reindex_query_timeout_and_reranker_failure_preserve_exact_publication_outcomes() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        for topology in [
            NativeGenerationTopology::FastOnly,
            NativeGenerationTopology::QualityOnly,
            NativeGenerationTopology::FullProgressive,
        ] {
            for (fail_call, advance_ns, reason, published) in [
                (1, [0, 0], "preview_refused", false),
                (2, [0, 0], "replay_refused", true),
                (0, [11_000_000, 0], "preview_timed_out", false),
                (0, [0, 11_000_000], "replay_timed_out", true),
            ] {
                let fixture = ReindexFixture::new(&cx, topology, false).await;
                let (_, _, loaded) = fixture.replacements();
                let built = fixture.build(&cx, &loaded, false).await;
                let mut options = fixture.options();
                options.stream = true;
                let (mut policy, scorer) =
                    tuned_reindex_policy(&cx, &mut options, fail_call, advance_ns);
                if topology != NativeGenerationTopology::FullProgressive {
                    options.full_query = None;
                    policy.full_query = None;
                }
                let authority_before = fs::read(fixture.selected.root.join("AUTHORITY")).unwrap();
                let mut output = Vec::new();
                let error = reindex::execute_with_policy(
                    &cx,
                    &options,
                    &fixture.root,
                    &fixture.selected,
                    &fixture.previous,
                    &built,
                    &loaded,
                    &policy,
                    &mut output,
                )
                .await
                .unwrap_err();
                let report = publication_failure(error.as_ref()).unwrap();
                assert_eq!(report["reason"], reason);
                assert!(output.is_empty(), "partial recovery results cannot escape");
                assert!(
                    !cx.is_cancel_requested(),
                    "query expiry must not cancel rollback"
                );
                assert!(policy.timer.as_ref().unwrap().is_empty());
                assert_eq!(
                    scorer.calls.load(Ordering::SeqCst),
                    if published { 2 } else { 1 }
                );
                let rollback_path = options.rollback_receipt.as_ref().unwrap();
                if published {
                    assert_eq!(report["publication"], "committed");
                    assert_eq!(report["replay"], "failed");
                    assert_eq!(report["rollback"]["status"], "committed");
                    let replacement = Receipt::read(&options.receipt).unwrap();
                    let restored = Receipt::read(rollback_path).unwrap();
                    assert_eq!(
                        restored.authority().unwrap().sequence,
                        replacement.authority().unwrap().sequence + 1,
                    );
                    assert_eq!(restored.generation, fixture.selected.generation);
                    assert_eq!(
                        restored
                            .open_on_root(&cx, &fixture.root, DEFAULT_IMAGE_BYTES)
                            .unwrap()
                            .metadata(),
                        fixture.previous.metadata(),
                    );
                } else {
                    assert_eq!(report["publication"], "not_attempted");
                    assert!(!options.receipt.exists());
                    assert!(!rollback_path.exists());
                    assert_eq!(
                        fs::read(fixture.selected.root.join("AUTHORITY")).unwrap(),
                        authority_before,
                    );
                }
                let report = serde_json::to_string(&report).unwrap();
                assert!(!report.contains("private-reindex-rerank-failure"));
                assert!(!report.contains("private-reindex-reranker-source"));
                assert!(!report.contains(REINDEX_QUERY));
            }
        }
    });
}

#[test]
fn bound_reindex_refuses_query_policy_substitution_before_preview_or_publication() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        let fixture =
            ReindexFixture::new(&cx, NativeGenerationTopology::FullProgressive, false).await;
        let (primary, quality, loaded) = fixture.replacements();
        let built = fixture.build(&cx, &loaded, false).await;
        let authority_before = fs::read(fixture.selected.root.join("AUTHORITY")).unwrap();
        for changed in ["timeout", "fusion", "reranker", "verification", "window"] {
            let mut options = fixture.options();
            let (policy, scorer) = tuned_reindex_policy(&cx, &mut options, 0, [0, 0]);
            match changed {
                "timeout" => options.timeout_ms = Some(11),
                "fusion" => options.full_query = Some(query::FullQuery::parse("{}").unwrap()),
                "reranker" => options.reranker = None,
                "verification" => {
                    options.reranker = Some(query::RerankerSource::Registered(
                        "private-reindex-reranker-source".into(),
                    ));
                }
                "window" => options.rerank_window = 3,
                _ => unreachable!("fixture mode"),
            }
            let mut output = Vec::new();
            let error = reindex::execute_with_policy(
                &cx,
                &options,
                &fixture.root,
                &fixture.selected,
                &fixture.previous,
                &built,
                &loaded,
                &policy,
                &mut output,
            )
            .await
            .expect_err("the loaded query policy must match the authorized request");
            assert!(
                error.to_string().contains("query policy differs"),
                "{changed}"
            );
            assert!(output.is_empty());
            assert_eq!(scorer.calls.load(Ordering::SeqCst), 0);
            assert!(!options.receipt.exists());
            assert!(!options.rollback_receipt.as_ref().unwrap().exists());
            assert_eq!(
                fs::read(fixture.selected.root.join("AUTHORITY")).unwrap(),
                authority_before,
            );
        }
        assert_eq!(primary.queries.load(Ordering::SeqCst), 0);
        assert_eq!(quality.unwrap().queries.load(Ordering::SeqCst), 0);
    });
}

#[test]
fn bound_reindex_full_query_policy_refuses_single_tier_before_loading_models() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        for topology in [
            NativeGenerationTopology::FastOnly,
            NativeGenerationTopology::QualityOnly,
        ] {
            let fixture = ReindexFixture::new(&cx, topology, false).await;
            let authority_before = fs::read(fixture.selected.root.join("AUTHORITY")).unwrap();
            let mut options = fixture.options();
            options.full_query = Some(query::FullQuery::parse(REINDEX_TUNING).unwrap());
            let mut output = Vec::new();
            let error = rebuild_with_loader(&cx, &options, &mut output, |_| {
                panic!("single-tier query policy must refuse before model loading");
            })
            .await
            .expect_err("full query policy requires both stored tiers");
            assert!(error.to_string().contains("requires two-tier search"));
            assert!(output.is_empty());
            assert!(!options.work.as_ref().unwrap().exists());
            assert!(!options.receipt.exists());
            assert_eq!(
                fs::read(fixture.selected.root.join("AUTHORITY")).unwrap(),
                authority_before,
            );
        }
    });
}

#[test]
fn bound_reindex_preview_failure_never_selects_or_saves_an_attempt() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        for topology in [
            NativeGenerationTopology::FastOnly,
            NativeGenerationTopology::QualityOnly,
            NativeGenerationTopology::FullProgressive,
        ] {
            let fixture = ReindexFixture::new(&cx, topology, false).await;
            let (primary, quality, loaded) = fixture.replacements();
            quality
                .as_ref()
                .unwrap_or(&primary)
                .fail_query
                .store(1, Ordering::SeqCst);
            let built = fixture.build(&cx, &loaded, false).await;
            let options = fixture.options();
            let before = fs::read(fixture.selected.root.join("AUTHORITY")).unwrap();
            let old_receipt = fs::read(fixture.parent.join("before.json")).unwrap();
            let mut output = Vec::new();
            let error = reindex::execute(
                &cx,
                &options,
                &fixture.root,
                &fixture.selected,
                &fixture.previous,
                &built,
                &loaded,
                &mut output,
            )
            .await
            .unwrap_err();
            let report = publication_failure(error.as_ref()).unwrap();
            assert_eq!(report["publication"], "not_attempted");
            assert_eq!(report["reason"], "preview_refused");
            assert!(
                !serde_json::to_string(&report)
                    .unwrap()
                    .contains("private inference failure")
            );
            assert!(output.is_empty());
            assert!(!options.receipt.exists());
            assert!(!options.rollback_receipt.as_ref().unwrap().exists());
            assert_eq!(
                fs::read(fixture.selected.root.join("AUTHORITY")).unwrap(),
                before
            );
            assert_eq!(
                fs::read(fixture.parent.join("before.json")).unwrap(),
                old_receipt
            );
        }
    });
}

#[test]
fn bound_reindex_refuses_empty_scope_no_change_and_bypassed_authorization() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        let fixture = ReindexFixture::new(&cx, NativeGenerationTopology::FastOnly, false).await;
        let (primary, _, loaded) = fixture.replacements();
        let built = fixture.build(&cx, &loaded, false).await;
        let before = fs::read(fixture.selected.root.join("AUTHORITY")).unwrap();
        for refusal in 0..5 {
            let mut options = fixture.options();
            match refusal {
                0 => options.filter = Some(Filter::parse(r#"{"ids":[]}"#).unwrap()),
                1 => options.migrate_model = false,
                2 => options.limit = 0,
                3 => options.query = Some("  ".to_owned()),
                _ => options.mode = Some(QueryMode::Fast),
            }
            let mut output = Vec::new();
            assert!(
                reindex::execute(
                    &cx,
                    &options,
                    &fixture.root,
                    &fixture.selected,
                    &fixture.previous,
                    &built,
                    &loaded,
                    &mut output
                )
                .await
                .is_err()
            );
            assert!(output.is_empty());
            assert!(!options.receipt.exists());
            assert!(!options.rollback_receipt.as_ref().unwrap().exists());
            assert_eq!(
                fs::read(fixture.selected.root.join("AUTHORITY")).unwrap(),
                before
            );
        }
        assert_eq!(primary.queries.load(Ordering::SeqCst), 0);
        let unchanged = reindex_models(&fixture.primary, None);
        let same = reindex_build(
            &cx,
            &fixture.parent,
            "unchanged",
            2,
            fixture.previous.topology(),
            &unchanged,
            false,
        )
        .await;
        let options = fixture.options();
        assert!(
            reindex::execute(
                &cx,
                &options,
                &fixture.root,
                &fixture.selected,
                &fixture.previous,
                &same,
                &unchanged,
                &mut Vec::new()
            )
            .await
            .is_err()
        );
        assert_eq!(fixture.primary.queries.load(Ordering::SeqCst), 0);
        assert!(!options.receipt.exists());
        assert_eq!(
            fs::read(fixture.selected.root.join("AUTHORITY")).unwrap(),
            before
        );
    });
}

#[test]
fn bound_reindex_replay_failure_rolls_back_once_with_the_new_exact_pair() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        for topology in [
            NativeGenerationTopology::FastOnly,
            NativeGenerationTopology::QualityOnly,
            NativeGenerationTopology::FullProgressive,
        ] {
            let fixture = ReindexFixture::new(&cx, topology, true).await;
            let (primary, quality, loaded) = fixture.replacements();
            quality
                .as_ref()
                .unwrap_or(&primary)
                .fail_query
                .store(2, Ordering::SeqCst);
            let built = fixture.build(&cx, &loaded, false).await;
            let options = fixture.options();
            let original_receipt = fs::read(fixture.parent.join("before.json")).unwrap();
            let mut output = Vec::new();
            let error = reindex::execute(
                &cx,
                &options,
                &fixture.root,
                &fixture.selected,
                &fixture.previous,
                &built,
                &loaded,
                &mut output,
            )
            .await
            .unwrap_err();
            let report = publication_failure(error.as_ref()).unwrap();
            assert_eq!(report["publication"], "committed");
            assert_eq!(report["replay"], "failed");
            assert_eq!(report["rollback"]["status"], "committed");
            assert!(
                !serde_json::to_string(&report)
                    .unwrap()
                    .contains("private inference failure")
            );
            assert!(output.is_empty());
            assert_eq!(primary.queries.load(Ordering::SeqCst), 2);
            if let Some(quality) = &quality {
                assert_eq!(quality.queries.load(Ordering::SeqCst), 2);
            }
            let failed = Receipt::read(&options.receipt).unwrap();
            let restored = Receipt::read(options.rollback_receipt.as_ref().unwrap()).unwrap();
            assert_eq!(failed.authority().unwrap().sequence, 2);
            assert_eq!(restored.authority().unwrap().sequence, 3);
            assert_eq!(restored.generation, fixture.selected.generation);
            assert_eq!(restored.identity, fixture.selected.identity);
            assert_eq!(restored.quality_identity, fixture.selected.quality_identity);
            let expected = restored.recovery_attempt().unwrap().expected;
            assert!(
                [expected.first, expected.second]
                    .into_iter()
                    .flatten()
                    .any(|slot| slot.authority == failed.authority().unwrap())
            );
            assert_ne!(
                expected,
                fixture.previous.retained_snapshot().authority_pair()
            );
            let active = restored
                .open_on_root(&cx, &fixture.root, DEFAULT_IMAGE_BYTES)
                .unwrap();
            assert_eq!(active.authority(), restored.authority().unwrap());
            assert_eq!(active.metadata(), fixture.previous.metadata());
            assert_eq!(
                fs::read(fixture.parent.join("before.json")).unwrap(),
                original_receipt
            );
            assert!(
                failed
                    .open_on_root(&cx, &fixture.root, DEFAULT_IMAGE_BYTES)
                    .is_err()
            );
        }
    });
}

#[test]
fn bound_reindex_cancellation_after_commit_keeps_exact_receipts_and_defers_rollback() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        let fixture = ReindexFixture::new(&cx, NativeGenerationTopology::FastOnly, false).await;
        let (primary, _, loaded) = fixture.replacements();
        primary.cancel_query.store(2, Ordering::SeqCst);
        let built = fixture.build(&cx, &loaded, false).await;
        let options = fixture.options();
        let mut output = Vec::new();
        let error = reindex::execute(
            &cx,
            &options,
            &fixture.root,
            &fixture.selected,
            &fixture.previous,
            &built,
            &loaded,
            &mut output,
        )
        .await
        .unwrap_err();
        assert!(
            cx.is_cancel_requested(),
            "executor must not clear caller cancellation"
        );
        let report = publication_failure(error.as_ref()).unwrap();
        assert_eq!(report["publication"], "committed");
        assert_eq!(report["reason"], "replay_cancelled");
        assert_eq!(report["rollback"]["status"], "deferred");
        assert_eq!(report["rollback"]["reason"], "caller_cancelled");
        assert!(output.is_empty());
        assert!(options.receipt.exists());
        assert!(!options.rollback_receipt.as_ref().unwrap().exists());
        // Reset only in the test harness, after proving the executor preserved
        // cancellation, to inspect the durable state without another mutation.
        cx.set_cancel_requested(false);
        let after = Receipt::read(&options.receipt).unwrap();
        assert_eq!(
            after
                .open_on_root(&cx, &fixture.root, DEFAULT_IMAGE_BYTES)
                .unwrap()
                .authority()
                .sequence,
            2
        );
        assert_eq!(fixture.previous.authority().sequence, 1);
        assert_eq!(primary.queries.load(Ordering::SeqCst), 2);
    });
}

#[test]
fn bound_reindex_stale_compare_and_swap_does_not_rebase_replay_or_rollback() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        let fixture =
            ReindexFixture::new(&cx, NativeGenerationTopology::FullProgressive, false).await;
        let (primary, quality, loaded) = fixture.replacements();
        let built = fixture.build(&cx, &loaded, false).await;
        let original = reindex_models(&fixture.primary, fixture.quality.as_ref());
        let competitor = reindex_build(
            &cx,
            &fixture.parent,
            "competitor",
            2,
            fixture.previous.topology(),
            &original,
            false,
        )
        .await;
        let winning = stage_and_publish(
            &cx,
            &fixture.root,
            &fixture.selected.root,
            &fixture.parent.join("winner.json"),
            &competitor,
            Some(&fixture.previous),
            PublicationOptions::unscoped(DEFAULT_IMAGE_BYTES),
        )
        .unwrap();
        let authority = fs::read(fixture.selected.root.join("AUTHORITY")).unwrap();
        let options = fixture.options();
        let mut output = Vec::new();
        let error = reindex::execute(
            &cx,
            &options,
            &fixture.root,
            &fixture.selected,
            &fixture.previous,
            &built,
            &loaded,
            &mut output,
        )
        .await
        .unwrap_err();
        let report = publication_failure(error.as_ref()).unwrap();
        assert_eq!(report["publication"], "not_committed");
        assert_eq!(report["replay"], "not_attempted");
        assert_eq!(report["rollback"]["status"], "not_required");
        assert_eq!(primary.queries.load(Ordering::SeqCst), 1);
        assert_eq!(quality.unwrap().queries.load(Ordering::SeqCst), 1);
        assert!(output.is_empty());
        assert!(!options.rollback_receipt.as_ref().unwrap().exists());
        assert_eq!(
            fs::read(fixture.selected.root.join("AUTHORITY")).unwrap(),
            authority
        );
        assert_eq!(
            winning
                .receipt
                .open_on_root(&cx, &fixture.root, DEFAULT_IMAGE_BYTES)
                .unwrap()
                .authority(),
            winning.snapshot.authority()
        );
        let refused = Receipt::read(&options.receipt).unwrap();
        assert_eq!(
            refused.recovery_attempt().unwrap().expected,
            fixture.previous.retained_snapshot().authority_pair()
        );
        assert_ne!(refused.authority().unwrap(), winning.snapshot.authority());
    });
}

#[test]
fn bound_reindex_distinguishes_preview_cancellation_and_provider_replay_cancellation() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        for cancel_during_preview in [true, false] {
            let fixture =
                ReindexFixture::new(&cx, NativeGenerationTopology::FullProgressive, false).await;
            let (primary, quality, loaded) = fixture.replacements();
            let quality = quality.unwrap();
            if cancel_during_preview {
                quality.cancel_query.store(1, Ordering::SeqCst);
            } else {
                quality.typed_cancel_query.store(2, Ordering::SeqCst);
            }
            let built = fixture.build(&cx, &loaded, false).await;
            let options = fixture.options();
            let mut output = Vec::new();
            let error = reindex::execute(
                &cx,
                &options,
                &fixture.root,
                &fixture.selected,
                &fixture.previous,
                &built,
                &loaded,
                &mut output,
            )
            .await
            .unwrap_err();
            let report = publication_failure(error.as_ref()).unwrap();
            assert!(output.is_empty());
            if cancel_during_preview {
                assert_eq!(report["reason"], "preview_cancelled");
                assert_eq!(report["publication"], "not_attempted");
                assert!(!options.receipt.exists());
                assert!(!options.rollback_receipt.as_ref().unwrap().exists());
                assert!(cx.is_cancel_requested());
                cx.set_cancel_requested(false);
                assert_eq!(
                    fixture
                        .selected
                        .open_on_root(&cx, &fixture.root, DEFAULT_IMAGE_BYTES)
                        .unwrap()
                        .authority()
                        .sequence,
                    1
                );
            } else {
                assert_eq!(report["reason"], "replay_cancelled");
                assert_eq!(report["publication"], "committed");
                assert_eq!(report["rollback"]["status"], "committed");
                assert!(!cx.is_cancel_requested());
                let restored = Receipt::read(options.rollback_receipt.as_ref().unwrap()).unwrap();
                assert_eq!(
                    restored
                        .open_on_root(&cx, &fixture.root, DEFAULT_IMAGE_BYTES)
                        .unwrap()
                        .authority()
                        .sequence,
                    3
                );
            }
            let expected_queries = if cancel_during_preview { 1 } else { 2 };
            assert_eq!(primary.queries.load(Ordering::SeqCst), expected_queries);
            assert_eq!(quality.queries.load(Ordering::SeqCst), expected_queries);
            assert!(
                !serde_json::to_string(&report)
                    .unwrap()
                    .contains("private-reindex-fixture")
            );
        }
    });
}

#[test]
fn bound_reindex_result_delivery_failure_preserves_successful_selection() {
    struct BrokenOutput;
    impl Write for BrokenOutput {
        fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
            Err(std::io::Error::new(
                std::io::ErrorKind::BrokenPipe,
                "closed fixture",
            ))
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        let fixture =
            ReindexFixture::new(&cx, NativeGenerationTopology::FullProgressive, false).await;
        let (primary, quality, loaded) = fixture.replacements();
        let built = fixture.build(&cx, &loaded, false).await;
        let mut options = fixture.options();
        options.stream = true;
        let error = reindex::execute(
            &cx,
            &options,
            &fixture.root,
            &fixture.selected,
            &fixture.previous,
            &built,
            &loaded,
            &mut BrokenOutput,
        )
        .await
        .unwrap_err();
        let report = publication_failure(error.as_ref()).unwrap();
        assert_eq!(report["publication"], "committed");
        assert_eq!(report["serving"], "activated");
        assert_eq!(report["replay"], "complete");
        assert_eq!(report["reason"], "result_delivery_failed");
        assert_eq!(primary.queries.load(Ordering::SeqCst), 2);
        assert_eq!(quality.unwrap().queries.load(Ordering::SeqCst), 2);
        let after = Receipt::read(&options.receipt).unwrap();
        assert_eq!(
            after
                .open_on_root(&cx, &fixture.root, DEFAULT_IMAGE_BYTES)
                .unwrap()
                .authority()
                .sequence,
            2
        );
        assert!(!options.rollback_receipt.as_ref().unwrap().exists());
    });
}
