use super::*;
use std::collections::BTreeSet;
use std::future::Future as _;
use std::sync::atomic::AtomicBool;
use std::task::{Context, Poll, Wake, Waker};

use crate::native_ann::NativeSearchPhase;
use crate::native_ann::builder::{
    NativeVisibilityRevision, NativeVisibilityRevisionProvider, NativeVisibilityScope,
    NativeVisibilitySearch,
};

mod source_tests {
    include!("visibility_source_tests.rs");
}

const REVISION: NativeVisibilityRevision = NativeVisibilityRevision::new([0x71; 32]);

#[derive(Default)]
struct VisibilityRights {
    // 0: current, 1: revoked, 2: unavailable, 3: parked lookup.
    mode: AtomicUsize,
    parked_drops: AtomicUsize,
}

struct ParkedLookup<'a>(&'a AtomicUsize);

impl Drop for ParkedLookup<'_> {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }
}

impl NativeVisibilityRevisionProvider for VisibilityRights {
    fn current_revision<'a>(&'a self, _: &'a Cx) -> SearchFuture<'a, NativeVisibilityRevision> {
        Box::pin(async move {
            match self.mode.load(Ordering::SeqCst) {
                0 => Ok(REVISION),
                1 => Ok(NativeVisibilityRevision::new([0x72; 32])),
                2 => Err(invalid(
                    "visibility-test.secret",
                    "authorization-secret",
                    "private backend error",
                )),
                _ => {
                    let _lookup = ParkedLookup(&self.parked_drops);
                    std::future::pending().await
                }
            }
        })
    }
}

struct RevokingLookup(AtomicUsize);

impl NativeVisibilityRevisionProvider for RevokingLookup {
    fn current_revision<'a>(&'a self, _: &'a Cx) -> SearchFuture<'a, NativeVisibilityRevision> {
        Box::pin(async move {
            Ok(if self.0.fetch_add(1, Ordering::SeqCst) == 0 {
                REVISION
            } else {
                NativeVisibilityRevision::new([0x72; 32])
            })
        })
    }
}

struct VisibilityEmbedder {
    inner: ProgressiveProvider,
    rights: Arc<VisibilityRights>,
    calls: AtomicUsize,
    revoke: AtomicBool,
    fail: AtomicBool,
}

impl VisibilityEmbedder {
    fn new(quality: bool, rights: Arc<VisibilityRights>) -> Self {
        Self {
            inner: ProgressiveProvider::new(quality),
            rights,
            calls: AtomicUsize::new(0),
            revoke: AtomicBool::new(false),
            fail: AtomicBool::new(false),
        }
    }
}

impl Embedder for VisibilityEmbedder {
    fn embed<'a>(&'a self, cx: &'a Cx, text: &'a str) -> SearchFuture<'a, Vec<f32>> {
        Box::pin(async move {
            self.calls.fetch_add(1, Ordering::SeqCst);
            if self.revoke.load(Ordering::SeqCst) {
                self.rights.mode.store(1, Ordering::SeqCst);
            }
            if self.fail.load(Ordering::SeqCst) {
                return Err(invalid(
                    "visibility-test.inference",
                    "failed",
                    "inference failed",
                ));
            }
            self.inner.embed(cx, text).await
        })
    }

    fn identity(&self) -> SearchResult<&EmbeddingIdentityBundleV1> {
        self.inner.identity()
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

struct VisibilityFixture {
    snapshot: Arc<NativeGenerationSnapshot>,
    fast: Arc<VisibilityEmbedder>,
    quality: Arc<VisibilityEmbedder>,
    rights: Arc<VisibilityRights>,
}

fn eligible_documents() -> Vec<IndexableDocument> {
    [
        ("a", "fast-quality-ordinary cohort", "cohort title"),
        ("b", "quality-special", "cohort title"),
        (
            "c",
            "rust reusable cohort https://example.com/path",
            "shared cohort",
        ),
        (
            "d",
            "rust reusable cohort https://example.com/path",
            "shared cohort",
        ),
    ]
    .into_iter()
    .map(|(id, content, title)| {
        IndexableDocument::new(id, content)
            .with_title(title)
            .with_metadata("visibility", "eligible")
    })
    .collect()
}

fn eligible_ids() -> BTreeSet<String> {
    ["a", "b", "c", "d"]
        .map(str::to_owned)
        .into_iter()
        .collect()
}

fn with_hidden_documents(mut documents: Vec<IndexableDocument>) -> Vec<IndexableDocument> {
    // These IDs sort before eligible IDs and shift original vector row offsets.
    // Their high-scoring vectors dominate small ANN beams, while the extra
    // lexical documents change global BM25 statistics.
    documents.extend((0..12).map(|index| {
        IndexableDocument::new(format!("00-hidden-{index:02}"), "unmatched")
            .with_title("cohort cohort cohort rust")
            .with_metadata("visibility", "hidden")
    }));
    documents.push(
        IndexableDocument::new("00-hidden-large", "cohort ".repeat(4096))
            .with_title("cohort title")
            .with_metadata("private", "x".repeat(8192)),
    );
    documents.push(
        IndexableDocument::new("00-hidden-duplicate", documents[2].content.clone())
            .with_title("shared cohort"),
    );
    documents.reverse();
    documents
}

async fn visibility_fixture(
    cx: &Cx,
    label: &str,
    documents: Vec<IndexableDocument>,
    partial: bool,
) -> VisibilityFixture {
    let parent = update_parent(label);
    let root = create_root(&parent.join("root"));
    let rights = Arc::new(VisibilityRights::default());
    let fast = Arc::new(VisibilityEmbedder::new(false, rights.clone()));
    let quality = Arc::new(VisibilityEmbedder::new(true, rights.clone()));
    let builder = NativeIndexBuilder::new(
        parent.join("source"),
        ArtifactGenerationIdentityV1::new(7, [0x75; 16]).unwrap(),
        fast.clone(),
    )
    .unwrap()
    .with_quality_embedder(quality.clone())
    .unwrap()
    .with_fast_storage(NativeBuildPrecision::F32, progressive_policy(true, false))
    .with_quality_storage(NativeBuildPrecision::F32, progressive_policy(true, true))
    .unwrap()
    .add_documents(documents);
    let built = if partial {
        builder
            .build_partial_quality_generation(
                cx,
                CommitRange { low: 1, high: 4 },
                ["b".to_owned()],
                BUDGET,
            )
            .await
            .unwrap()
    } else {
        builder
            .build_progressive_generation(cx, CommitRange { low: 1, high: 4 }, BUDGET)
            .await
            .unwrap()
    };
    let candidate = built
        .candidate(
            [0x76; 16],
            None,
            GenerationAuthorityActionV1::Activate,
            [0x77; 32],
        )
        .unwrap();
    stage(&root, &built, &candidate);
    let snapshot = if partial {
        let mut publisher =
            GenerationPublisherV1::new(&root, ROOT_ID, [0x78; 16], PROFILE).unwrap();
        let attempt = publisher
            .prepare_attempt(
                &candidate,
                ExpectedAuthorityPairV1::default(),
                [0x78; 16],
                [0x79; 16],
            )
            .unwrap();
        let outcome = publisher
            .publish_prepared(cx, &candidate, &attempt, None, BUDGET as u64)
            .unwrap();
        assert!(matches!(
            outcome.publication,
            PublicationOutcomeV1::Committed { .. }
        ));
        let Some(GenerationActivationV1::Installed(opened)) = outcome.activation else {
            panic!("visibility fixture must activate its complete component closure")
        };
        NativeGenerationSnapshot::admit_partial_quality(
            cx,
            opened,
            built.binding(),
            built.quality_binding().unwrap(),
            DEFAULT_SCHEMA,
            config(),
            BUDGET,
        )
        .unwrap()
    } else {
        publish_progressive(
            cx,
            &root,
            &candidate,
            (built.binding(), built.quality_binding().unwrap()),
            ExpectedAuthorityPairV1::default(),
            [0x78; 16],
        )
    };
    fast.calls.store(0, Ordering::SeqCst);
    quality.calls.store(0, Ordering::SeqCst);
    VisibilityFixture {
        snapshot: Arc::new(snapshot),
        fast,
        quality,
        rights,
    }
}

async fn visibility_scope(cx: &Cx, fixture: &VisibilityFixture) -> NativeVisibilityScope {
    fixture
        .snapshot
        .visibility_scope(
            cx,
            &eligible_ids(),
            REVISION,
            fixture.rights.clone(),
            BUDGET,
        )
        .await
        .unwrap()
}

async fn full_stream<'a>(
    cx: &'a Cx,
    scope: &'a NativeVisibilityScope,
    fixture: &'a VisibilityFixture,
) -> NativeVisibilitySearch<'a> {
    scope
        .search_progressive_with_quality(
            cx,
            fixture.fast.as_ref(),
            fixture.quality.as_ref(),
            "unmatched",
            2,
            None,
        )
        .await
        .unwrap()
}

fn assert_rights_error<T>(outcome: SearchResult<T>, expected: &str) {
    assert!(matches!(outcome,
        Err(SearchError::InvalidConfig { field, value, reason })
            if field == "native_ann.visibility.revision"
                && value == expected
                && !reason.contains("authorization-secret")
    ));
}

fn observe_phase(phase: NativeSearchPhase) -> serde_json::Value {
    let (name, results, candidates, evaluated) = match phase {
        NativeSearchPhase::Initial {
            results,
            candidates,
        } => ("initial", results, candidates, 0),
        NativeSearchPhase::Refined {
            results,
            candidates,
        } => ("refined", results, candidates, 0),
        NativeSearchPhase::Reranked {
            results,
            candidates,
            evaluated,
        } => ("reranked", results, candidates, evaluated),
        NativeSearchPhase::RefinementFailed { error, .. }
        | NativeSearchPhase::RerankFailed { error, .. } => {
            panic!("unexpected phase failure: {error}")
        }
    };
    let allowed = eligible_ids();
    assert!(
        results
            .iter()
            .all(|result| allowed.contains(result.doc_id.as_str()) && result.index.is_none())
    );
    serde_json::json!({
        "phase": name,
        "candidates": [candidates.fast, candidates.quality, candidates.lexical],
        "evaluated": evaluated,
        "score_bits": results.iter().map(|result| result.score.to_bits()).collect::<Vec<_>>(),
        "results": results,
    })
}

async fn observe_all(mut stream: NativeVisibilitySearch<'_>) -> Vec<serde_json::Value> {
    let mut phases = Vec::new();
    while let Some(phase) = stream.next_phase().await.unwrap() {
        phases.push(observe_phase(phase));
    }
    assert!(stream.is_finished());
    phases
}

#[test]
fn visibility_matches_exact_unicode_ids_across_inline_and_heap_storage() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        let short = "é";
        let long = "shared/long-document-identifier/東京";
        let hidden = "shared/long-document-identifier/東京都";
        let documents = [short, long, hidden, "e\u{301}"]
            .into_iter()
            .map(|id| IndexableDocument::new(id, "cohort"))
            .collect();
        let fixture = visibility_fixture(&cx, "visibility-id", documents, false).await;
        let allowed = BTreeSet::from([short.to_owned(), long.to_owned()]);
        let scope = fixture
            .snapshot
            .visibility_scope(&cx, &allowed, REVISION, fixture.rights.clone(), BUDGET)
            .await
            .unwrap();
        let hits = scope.search_lexical_text(&cx, "cohort", 4).await.unwrap();
        assert_eq!(hits.len(), 2);
        assert!(hits.iter().all(|hit| hit.index.is_none()));
        assert_eq!(
            hits.iter()
                .map(|hit| hit.doc_id.as_str())
                .collect::<BTreeSet<_>>(),
            BTreeSet::from([short, long])
        );
    });
}

#[test]
fn visibility_empty_scopes_and_zero_limits_still_admit_identity_and_rights() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        let fixture =
            visibility_fixture(&cx, "visibility-empty", eligible_documents(), false).await;
        for ids in [BTreeSet::new(), ["absent".to_owned()].into_iter().collect()] {
            let scope = fixture
                .snapshot
                .visibility_scope(&cx, &ids, REVISION, fixture.rights.clone(), 0)
                .await
                .unwrap();
            assert!(
                scope
                    .search_lexical_text(&cx, "-rust", usize::MAX)
                    .await
                    .unwrap()
                    .is_empty()
            );
            assert!(
                scope
                    .search_progressive_with_quality(
                        &cx,
                        fixture.fast.as_ref(),
                        fixture.quality.as_ref(),
                        "unmatched",
                        usize::MAX,
                        None,
                    )
                    .await
                    .unwrap()
                    .collect()
                    .await
                    .unwrap()
                    .is_empty()
            );
            assert!(
                scope
                    .search_tier_progressive(
                        &cx,
                        EmbedderTierTag::Fast,
                        fixture.quality.as_ref(),
                        "unmatched",
                        0,
                        None,
                    )
                    .await
                    .is_err()
            );
        }
        let scope = visibility_scope(&cx, &fixture).await;
        assert!(
            scope
                .search_progressive_with_quality(
                    &cx,
                    fixture.fast.as_ref(),
                    fixture.quality.as_ref(),
                    "unmatched",
                    0,
                    None,
                )
                .await
                .unwrap()
                .collect()
                .await
                .unwrap()
                .is_empty()
        );
        assert_eq!(fixture.fast.calls.load(Ordering::SeqCst), 0);
        assert_eq!(fixture.quality.calls.load(Ordering::SeqCst), 0);
        fixture.rights.mode.store(1, Ordering::SeqCst);
        assert_rights_error(scope.search_lexical_text(&cx, "cohort", 0).await, "stale");
    });
}

#[test]
fn visibility_preserves_explicit_partial_and_quality_only_topologies() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        let partial =
            visibility_fixture(&cx, "visibility-partial", eligible_documents(), true).await;
        let scope = visibility_scope(&cx, &partial).await;
        assert!(
            scope
                .search_progressive_with_quality(
                    &cx,
                    partial.fast.as_ref(),
                    partial.quality.as_ref(),
                    "unmatched",
                    2,
                    None,
                )
                .await
                .is_err()
        );
        let phases = observe_all(
            scope
                .search_progressive_with_partial_quality(
                    &cx,
                    partial.fast.as_ref(),
                    partial.quality.as_ref(),
                    "unmatched",
                    2,
                    None,
                )
                .await
                .unwrap()
                .with_explanations(true)
                .unwrap(),
        )
        .await;
        assert_eq!(phases.len(), 2);
        assert_eq!(phases[1]["candidates"][1], 1);
        let fast_only_membership = ["a".to_owned()].into_iter().collect();
        let scope = partial
            .snapshot
            .visibility_scope(
                &cx,
                &fast_only_membership,
                REVISION,
                partial.rights.clone(),
                BUDGET,
            )
            .await
            .unwrap();
        let phases = observe_all(
            scope
                .search_progressive_with_partial_quality(
                    &cx,
                    partial.fast.as_ref(),
                    partial.quality.as_ref(),
                    "unmatched",
                    1,
                    None,
                )
                .await
                .unwrap(),
        )
        .await;
        assert_eq!(phases.len(), 2);
        assert_eq!(phases[1]["candidates"][1], 0);
        let parent = update_parent("visibility-quality-only");
        let root = create_root(&parent.join("root"));
        let provider = Provider::new();
        let built = fixture(&cx, &provider, EmbedderTierTag::Quality).await;
        let snapshot = Arc::new(publish_fixture(&cx, &root, &built));
        let rights = Arc::new(VisibilityRights::default());
        let scope = snapshot
            .visibility_scope(
                &cx,
                &["alpha".to_owned(), "beta".to_owned()]
                    .into_iter()
                    .collect(),
                REVISION,
                rights,
                BUDGET,
            )
            .await
            .unwrap();
        let results = scope
            .search_tier_progressive(&cx, EmbedderTierTag::Quality, &provider, "common", 2, None)
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        assert_eq!(results.len(), 2);
        assert!(results.iter().all(|result| result.index.is_none()));
        assert!(
            scope
                .search_tier_progressive(&cx, EmbedderTierTag::Fast, &provider, "common", 2, None,)
                .await
                .is_err()
        );
    });
}

#[test]
fn visibility_revocation_refuses_work_and_completed_or_failed_phase_delivery() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        let fixture =
            visibility_fixture(&cx, "visibility-revocation", eligible_documents(), false).await;
        // Even a source-budget error must pass the constructor's final rights
        // check before any obsolete source diagnostic can be returned.
        assert_rights_error(
            fixture
                .snapshot
                .visibility_scope(
                    &cx,
                    &eligible_ids(),
                    REVISION,
                    Arc::new(RevokingLookup(AtomicUsize::new(0))),
                    0,
                )
                .await,
            "stale",
        );
        fixture.rights.mode.store(1, Ordering::SeqCst);
        assert_rights_error(
            fixture
                .snapshot
                .visibility_scope(&cx, &eligible_ids(), REVISION, fixture.rights.clone(), 0)
                .await,
            "stale",
        );
        fixture.rights.mode.store(0, Ordering::SeqCst);
        let scope = visibility_scope(&cx, &fixture).await;
        let mut stream = full_stream(&cx, &scope, &fixture).await;
        fixture.rights.mode.store(1, Ordering::SeqCst);
        assert_rights_error(stream.next_phase().await, "stale");
        assert!(stream.is_finished());
        assert_eq!(fixture.fast.calls.load(Ordering::SeqCst), 0);
        assert_eq!(fixture.quality.calls.load(Ordering::SeqCst), 0);
        assert_rights_error(scope.search_lexical_text(&cx, "cohort", 2).await, "stale");
        assert_rights_error(
            scope
                .search_progressive_with_quality(
                    &cx,
                    fixture.fast.as_ref(),
                    fixture.quality.as_ref(),
                    "unmatched",
                    2,
                    None,
                )
                .await,
            "stale",
        );
        fixture.rights.mode.store(0, Ordering::SeqCst);
        assert!(stream.next_phase().await.unwrap().is_none());
        assert!(matches!(stream.collect().await,
            Err(SearchError::InvalidConfig { field, value, .. })
                if field == "native_ann.visibility.collect" && value == "already-started"
        ));
        fixture.rights.mode.store(2, Ordering::SeqCst);
        assert_rights_error(
            scope.search_lexical_text(&cx, "cohort", 2).await,
            "unavailable",
        );
        fixture.rights.mode.store(0, Ordering::SeqCst);
        let mut stream = full_stream(&cx, &scope, &fixture).await;
        observe_phase(stream.next_phase().await.unwrap().unwrap());
        fixture.rights.mode.store(1, Ordering::SeqCst);
        assert_rights_error(stream.next_phase().await, "stale");
        assert_eq!(fixture.quality.calls.load(Ordering::SeqCst), 0);
        assert!(stream.is_finished());
        fixture.rights.mode.store(0, Ordering::SeqCst);
        fixture.fast.revoke.store(true, Ordering::SeqCst);
        let mut stream = full_stream(&cx, &scope, &fixture).await;
        assert_rights_error(stream.next_phase().await, "stale");
        assert!(stream.is_finished());
        fixture.fast.revoke.store(false, Ordering::SeqCst);
        fixture.rights.mode.store(0, Ordering::SeqCst);
        // A failed quality phase cannot deliver its saved initial page after
        // its provider revoked authorization while attempting refinement.
        fixture.quality.revoke.store(true, Ordering::SeqCst);
        fixture.quality.fail.store(true, Ordering::SeqCst);
        let mut stream = full_stream(&cx, &scope, &fixture).await;
        observe_phase(stream.next_phase().await.unwrap().unwrap());
        assert_rights_error(stream.next_phase().await, "stale");
        assert!(stream.is_finished());
        fixture.rights.mode.store(0, Ordering::SeqCst);
        assert!(stream.next_phase().await.unwrap().is_none());
        assert!(stream.collect().await.is_err());
        fixture.quality.revoke.store(false, Ordering::SeqCst);
        let mut stream = full_stream(&cx, &scope, &fixture).await;
        observe_phase(stream.next_phase().await.unwrap().unwrap());
        assert!(matches!(stream.next_phase().await,
            Err(SearchError::InvalidConfig { field, .. })
                if field == "native_ann.visibility-test.inference"
        ));
        assert!(stream.is_finished());
        assert!(stream.collect().await.is_err());
    });
}

#[derive(Default)]
struct VisibilityWake(AtomicUsize);

impl Wake for VisibilityWake {
    fn wake(self: Arc<Self>) {
        self.wake_by_ref();
    }
    fn wake_by_ref(self: &Arc<Self>) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }
}

struct VisibilityReranker {
    inner: RetainedReranker,
    rights: Arc<VisibilityRights>,
    revoke: bool,
    fail: bool,
}

impl Reranker for VisibilityReranker {
    fn rerank<'a>(
        &'a self,
        cx: &'a Cx,
        query: &'a str,
        documents: &'a [RerankDocument],
    ) -> SearchFuture<'a, Vec<RerankScore>> {
        Box::pin(async move {
            let results = self.inner.rerank(cx, query, documents).await?;
            if self.revoke {
                self.rights.mode.store(1, Ordering::SeqCst);
            }
            if self.fail {
                return Err(invalid(
                    "visibility-test.rerank",
                    "failed",
                    "reranking failed",
                ));
            }
            Ok(results)
        })
    }

    fn id(&self) -> &str {
        self.inner.id()
    }
    fn model_name(&self) -> &str {
        self.inner.model_name()
    }
}

#[test]
fn visibility_reranking_only_reads_eligible_text_and_never_releases_revoked_fallbacks() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        let documents = eligible_documents();
        let fixture = visibility_fixture(
            &cx,
            "visibility-rerank",
            with_hidden_documents(documents.clone()),
            false,
        )
        .await;
        let scope = visibility_scope(&cx, &fixture).await;
        let expected: BTreeMap<_, _> = documents
            .into_iter()
            .map(|document| (document.id, document.content))
            .collect();
        let unused = RetainedReranker::default();
        let mut stream = full_stream(&cx, &scope, &fixture)
            .await
            .with_reranker(&unused, 4)
            .unwrap();
        observe_phase(stream.next_phase().await.unwrap().unwrap());
        observe_phase(stream.next_phase().await.unwrap().unwrap());
        fixture.rights.mode.store(1, Ordering::SeqCst);
        assert_rights_error(stream.next_phase().await, "stale");
        assert_eq!(unused.calls.load(Ordering::SeqCst), 0);
        assert!(unused.observed().is_empty());
        for (revoke, fail) in [(true, false), (true, true), (false, true)] {
            fixture.rights.mode.store(0, Ordering::SeqCst);
            let reranker = VisibilityReranker {
                inner: RetainedReranker::default(),
                rights: fixture.rights.clone(),
                revoke,
                fail,
            };
            let mut stream = full_stream(&cx, &scope, &fixture)
                .await
                .with_reranker(&reranker, 4)
                .unwrap();
            observe_phase(stream.next_phase().await.unwrap().unwrap());
            observe_phase(stream.next_phase().await.unwrap().unwrap());
            let outcome = stream.next_phase().await;
            if revoke {
                assert_rights_error(outcome, "stale");
            } else {
                assert!(matches!(outcome,
                    Err(SearchError::InvalidConfig { field, .. })
                        if field == "native_ann.visibility-test.rerank"
                ));
            }
            assert_eq!(reranker.inner.calls.load(Ordering::SeqCst), 1);
            assert_eq!(reranker.inner.observed(), expected);
            assert!(stream.is_finished());
            assert!(stream.collect().await.is_err());
        }
    });
}

#[test]
fn visibility_pending_rights_cancellation_and_dropped_polled_phase_are_terminal() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        let fixture =
            visibility_fixture(&cx, "visibility-pending", eligible_documents(), false).await;
        let scope = visibility_scope(&cx, &fixture).await;
        for (iteration, cancel) in [false, true].into_iter().enumerate() {
            let mut stream = full_stream(&cx, &scope, &fixture).await;
            fixture.rights.mode.store(3, Ordering::SeqCst);
            let wake = Arc::new(VisibilityWake::default());
            let waker = Waker::from(wake.clone());
            let mut task = Context::from_waker(&waker);
            let mut pending = Box::pin(stream.next_phase());
            assert!(pending.as_mut().poll(&mut task).is_pending());
            if cancel {
                cx.set_cancel_requested(true);
                assert!(wake.0.load(Ordering::SeqCst) > 0);
                assert!(matches!(
                    pending.as_mut().poll(&mut task),
                    Poll::Ready(Err(SearchError::Cancelled { .. }))
                ));
            }
            drop(pending);
            cx.set_cancel_requested(false);
            fixture.rights.mode.store(0, Ordering::SeqCst);
            assert_eq!(
                fixture.rights.parked_drops.load(Ordering::SeqCst),
                iteration + 1
            );
            assert_eq!(fixture.fast.calls.load(Ordering::SeqCst), 0);
            assert_eq!(fixture.quality.calls.load(Ordering::SeqCst), 0);
            assert!(stream.is_finished());
            assert!(stream.next_phase().await.unwrap().is_none());
            assert!(stream.collect().await.is_err());
        }
        // Merely constructing and dropping an unpolled phase future starts no
        // work and does not consume a caller's otherwise unused query.
        let mut stream = full_stream(&cx, &scope, &fixture).await;
        drop(stream.next_phase());
        assert!(!stream.is_finished());
        assert!(!stream.collect().await.unwrap().is_empty());
    });
}

#[test]
fn visibility_statistics_scores_and_phases_match_an_independent_eligible_corpus() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        let documents = eligible_documents();
        let source_budget = documents.iter().map(source_payload_bytes).sum::<usize>();
        let independent =
            visibility_fixture(&cx, "visibility-independent", documents.clone(), false).await;
        let hidden = visibility_fixture(
            &cx,
            "visibility-hidden",
            with_hidden_documents(documents.clone()),
            false,
        )
        .await;
        let left = visibility_scope(&cx, &independent).await;
        // Only eligible source consumes the allowance, even when excluded
        // bodies and metadata are many times larger than that allowance.
        let right = hidden
            .snapshot
            .visibility_scope(
                &cx,
                &eligible_ids(),
                REVISION,
                hidden.rights.clone(),
                source_budget,
            )
            .await
            .unwrap();
        assert!(
            hidden
                .snapshot
                .visibility_scope(
                    &cx,
                    &eligible_ids(),
                    REVISION,
                    hidden.rights.clone(),
                    source_budget - 1,
                )
                .await
                .is_err()
        );
        for query in [
            "cohort",
            "title:cohort",
            "rust",
            "-rust",
            "cohort -rust",
            "https://example.com/path",
        ] {
            let expected = independent
                .snapshot
                .search_lexical_text(&cx, query, usize::MAX)
                .await
                .unwrap();
            let first = left
                .search_lexical_text(&cx, query, usize::MAX)
                .await
                .unwrap();
            let second = right
                .search_lexical_text(&cx, query, usize::MAX)
                .await
                .unwrap();
            assert_eq!(
                serde_json::to_value(&first).unwrap(),
                serde_json::to_value(&expected).unwrap(),
                "{query}"
            );
            assert_eq!(
                serde_json::to_value(&second).unwrap(),
                serde_json::to_value(&expected).unwrap(),
                "{query}"
            );
            assert!(second.iter().all(|result| result.index.is_none()));
            if query == "cohort" {
                // The tie crosses the requested page. Reordering a truncated
                // result cannot recover a winner dropped during retrieval.
                assert_eq!(expected.len(), 4);
                assert_eq!(expected[1].score.to_bits(), expected[2].score.to_bits());
                assert_eq!(expected[1].doc_id.as_str(), "d");
                assert_eq!(expected[2].doc_id.as_str(), "c");
                for scope in [&left, &right] {
                    let page = scope.search_lexical_text(&cx, query, 2).await.unwrap();
                    assert_eq!(
                        serde_json::to_value(&page).unwrap(),
                        serde_json::to_value(&expected[..2]).unwrap()
                    );
                }
            }
        }
        // The control confirms that hidden documents change global statistics;
        // equality above is not an uninformative corpus fixture.
        let unrestricted = hidden
            .snapshot
            .search_lexical_text(&cx, "cohort", usize::MAX)
            .await
            .unwrap();
        let expected = independent
            .snapshot
            .search_lexical_text(&cx, "cohort", usize::MAX)
            .await
            .unwrap();
        let raw_a = unrestricted
            .iter()
            .find(|result| result.doc_id == "a")
            .unwrap();
        let isolated_a = expected.iter().find(|result| result.doc_id == "a").unwrap();
        assert_ne!(raw_a.score.to_bits(), isolated_a.score.to_bits());
        for (tier, left_provider, right_provider, winner) in [
            (
                EmbedderTierTag::Fast,
                independent.fast.as_ref(),
                hidden.fast.as_ref(),
                "a",
            ),
            (
                EmbedderTierTag::Quality,
                independent.quality.as_ref(),
                hidden.quality.as_ref(),
                "b",
            ),
        ] {
            let first = left
                .search_tier_progressive(&cx, tier, left_provider, "unmatched", 1, None)
                .await
                .unwrap()
                .collect()
                .await
                .unwrap();
            let second = right
                .search_tier_progressive(&cx, tier, right_provider, "unmatched", 1, None)
                .await
                .unwrap()
                .collect()
                .await
                .unwrap();
            assert_eq!(first[0].doc_id, winner);
            assert_eq!(
                serde_json::to_value(first).unwrap(),
                serde_json::to_value(second).unwrap()
            );
        }
        let rerank_left = RetainedReranker::default();
        let rerank_right = RetainedReranker::default();
        let first = left
            .search_progressive_with_quality(
                &cx,
                independent.fast.as_ref(),
                independent.quality.as_ref(),
                "unmatched",
                2,
                None,
            )
            .await
            .unwrap()
            .with_candidate_multiplier(1)
            .unwrap()
            .with_explanations(true)
            .unwrap()
            .with_reranker(&rerank_left, 4)
            .unwrap();
        let second = right
            .search_progressive_with_quality(
                &cx,
                hidden.fast.as_ref(),
                hidden.quality.as_ref(),
                "unmatched",
                2,
                None,
            )
            .await
            .unwrap()
            .with_candidate_multiplier(1)
            .unwrap()
            .with_explanations(true)
            .unwrap()
            .with_reranker(&rerank_right, 4)
            .unwrap();
        let first = observe_all(first).await;
        let second = observe_all(second).await;
        assert_eq!(first.len(), 3);
        assert_eq!(first, second);
        let expected_text: BTreeMap<_, _> = documents
            .into_iter()
            .map(|document| (document.id, document.content))
            .collect();
        assert_eq!(rerank_left.observed(), expected_text);
        assert_eq!(rerank_right.observed(), expected_text);
    });
}
