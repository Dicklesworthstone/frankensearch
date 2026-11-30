//! Native ANN/lexical fusion with caller-owned execution and snapshot pins.

use std::future::{Future, poll_fn};
use std::sync::Arc;
use std::task::Poll;

use asupersync::runtime::blocking_pool::BlockingPoolHandle;

use frankensearch_core::generation::EmbeddingSpaceKindV1;
use frankensearch_core::{
    BoundQueryEmbedding, FusedHit, LexicalCandidateBatch, LexicalRead, with_cancellation,
};
use frankensearch_fusion::{RrfConfig, candidate_count, rrf_fuse_for_vector_lane};

use super::{NativeAnnIndex, checkpoint, invalid};
use crate::{Cx, Embedder, ScoreSource, ScoredResult, SearchResult};

mod explanation;
mod progressive;
mod query;
mod refinement;
mod sharded;

pub use progressive::{NativePhaseCandidates, NativeProgressiveSearch, NativeSearchPhase};
pub use sharded::{NativeShardedProgressiveSearch, NativeShardedResult, NativeShardedSearchPhase};

/// Keyword-only counterpart for complete retained cohorts. The caller must own
/// the same immutable lexical population through preparation and hydration.
#[cfg(feature = "quill")]
pub(in crate::native_ann) async fn immutable_candidates(
    cx: &Cx,
    lexical: &dyn LexicalRead,
    text: &str,
    limit: usize,
) -> SearchResult<LexicalCandidateBatch> {
    match query::ImmutableTextQuery::new(lexical, text) {
        Some(mut query) => {
            query.prepare(cx, lexical).await?;
            query.candidates(cx, lexical, limit).await
        }
        None => refinement::checked_lexical(cx, lexical, text, limit).await,
    }
}

impl NativeAnnIndex {
    /// Execute native hybrid retrieval and return hydrated final winners.
    ///
    /// Eager metadata is reused from the original lexical candidates. Deferred
    /// metadata is requested only for the winning lexical documents, with the
    /// exact snapshot context returned by that candidate search. No new search,
    /// reader reopen, or current-generation metadata lookup is performed here.
    /// Vector-only winners have no lexical metadata to hydrate.
    ///
    /// Fused rank order, native row indices and lexical scores are preserved.
    /// This single-tier convenience API treats its retained vector owner as
    /// the fast retrieval lane; it does not execute quality-tier refinement.
    /// Hash-only hits are labelled [`ScoreSource::HashControl`]; their raw
    /// control scores are not placed in semantic `fast_score` fields. Use
    /// [`Self::search_hybrid_candidates`] to retain the explicit hash scores and
    /// per-source ranks, which [`ScoredResult`] cannot represent separately.
    /// Execution and cross-reader generation requirements are the same as for
    /// [`Self::search_hybrid_candidates`].
    /// Exclusions require a retained immutable cohort; see that method's error
    /// contract for the supported query boundary.
    ///
    /// # Errors
    ///
    /// Propagates retrieval, hydration and cancellation errors. A partially
    /// hydrated result set is never returned after failure or cancellation.
    /// A hydration backend that rewrites identities, ordering, scores or row
    /// provenance is rejected; only metadata may cross this boundary.
    pub async fn search_hybrid_text(
        &self,
        cx: &Cx,
        embedder: &dyn Embedder,
        lexical: &dyn LexicalRead,
        text: &str,
        k: usize,
    ) -> SearchResult<Vec<ScoredResult>> {
        let (hits, batch) = self
            .search_hybrid_candidates(cx, embedder, lexical, text, k)
            .await?;
        hydrate_winners(cx, lexical, hits, &batch).await
    }

    /// Run fast vector traversal on the caller-owned blocking pool while
    /// preserving the ordinary lexical snapshot, fusion and hydration path.
    ///
    /// Inference and lexical candidate collection are still cooperatively polled
    /// on the caller runtime. Only retained vector traversal/rescoring moves to
    /// the supplied pool; no files, models or generations are reopened.
    ///
    /// # Errors
    /// Propagates the ordinary hybrid errors plus blocking-pool admission failure.
    pub async fn search_hybrid_text_with_pool(
        self: &Arc<Self>,
        cx: &Cx,
        embedder: &dyn Embedder,
        lexical: &dyn LexicalRead,
        text: &str,
        k: usize,
        pool: BlockingPoolHandle,
    ) -> SearchResult<Vec<ScoredResult>> {
        let (hits, batch) = self
            .search_hybrid_candidates_with_pool(cx, embedder, lexical, text, k, pool)
            .await?;
        hydrate_winners(cx, lexical, hits, &batch).await
    }

    /// Search the native graph and a read-only lexical backend, then fuse ranks.
    ///
    /// Inference and lexical retrieval are polled concurrently in this future;
    /// neither needs a detached task or a backend that completes in one poll.
    /// Both sources must succeed. A provider error or cancellation drops the
    /// sibling future rather than silently changing the retrieval topology.
    /// Graph traversal remains synchronous on the caller's execution lane.
    ///
    /// Returns the lexical batch alongside the ranked hits. Keep that batch
    /// until winner hydration completes: its opaque context pins the exact
    /// lexical snapshot that scored these candidates. The vector owner stays
    /// retained by `self`. This does not establish a composite generation across
    /// independently supplied lexical and vector readers; their selection is
    /// the caller's responsibility.
    ///
    /// Uses the standard three-times candidate budget and default RRF policy.
    /// For independent scheduling or fusion weights, obtain a bound query and
    /// a lexical batch separately, then call [`Self::fuse_candidates`].
    /// Zero-k requests still admit the configured embedding identity, but start
    /// neither provider. An empty vector owner does not suppress lexical hits.
    ///
    /// # Errors
    ///
    /// Propagates identity, inference, lexical, graph, and cancellation errors.
    /// Non-finite lexical scores are rejected before they reach fusion.
    /// `-term` and `NOT "phrase"` exclusions are refused before inference or
    /// lexical retrieval, including zero-k requests. A generic `LexicalRead`
    /// cannot bind a complete exclusion census to one immutable population.
    /// Use an admitted native snapshot or a built/reopened immutable source
    /// cohort to apply exclusions across both lexical and vector candidates.
    pub async fn search_hybrid_candidates(
        &self,
        cx: &Cx,
        embedder: &dyn Embedder,
        lexical: &dyn LexicalRead,
        text: &str,
        k: usize,
    ) -> SearchResult<(Vec<FusedHit>, LexicalCandidateBatch)> {
        checkpoint(cx, "native_ann.hybrid_start")?;
        self.admit_embedder(cx, embedder)?;
        query::reject_unbound_exclusions(cx, text)?;
        if k == 0 {
            return Ok((Vec::new(), LexicalCandidateBatch::eager(Vec::new())));
        }
        let budget = candidate_count(k, 0, 3);
        let lexical_text = lexical.query_text(text);
        if self.live_count() == 0 {
            // The admitted owner proves there is no vector work. This is not
            // a provider-failure fallback and still requires lexical success.
            let batch = with_cancellation(cx, "native_ann.hybrid_sources", async {
                lexical.search_candidates(cx, &lexical_text, budget).await
            })
            .await?;
            validate_lexical(cx, &batch)?;
            let hits =
                rrf_fuse_for_vector_lane(batch.results(), &[], k, 0, &RrfConfig::default(), false);
            checkpoint(cx, "native_ann.hybrid_complete")?;
            return Ok((hits, batch));
        }
        let (query, batch) = join_sources(
            cx,
            self.embed_query(cx, embedder, text),
            lexical.search_candidates(cx, &lexical_text, budget),
        )
        .await?;
        let hits = self.fuse_candidates(cx, &query, &batch, k, None, &RrfConfig::default())?;
        Ok((hits, batch))
    }

    /// Search lexical candidates and execute retained vector traversal on the
    /// caller-owned blocking pool before applying the ordinary default RRF.
    ///
    /// The same bound query and lexical batch are retained through fusion. An
    /// abandoned blocking traversal cannot publish a late page.
    ///
    /// # Errors
    ///
    /// Propagates the ordinary hybrid candidate errors plus blocking-pool admission failure.
    /// Exclusion queries have the same immutable-cohort requirement as
    /// [`Self::search_hybrid_candidates`].
    pub async fn search_hybrid_candidates_with_pool(
        self: &Arc<Self>,
        cx: &Cx,
        embedder: &dyn Embedder,
        lexical: &dyn LexicalRead,
        text: &str,
        k: usize,
        pool: BlockingPoolHandle,
    ) -> SearchResult<(Vec<FusedHit>, LexicalCandidateBatch)> {
        checkpoint(cx, "native_ann.hybrid_pool_start")?;
        self.admit_embedder(cx, embedder)?;
        query::reject_unbound_exclusions(cx, text)?;
        if k == 0 {
            return Ok((Vec::new(), LexicalCandidateBatch::eager(Vec::new())));
        }
        let budget = candidate_count(k, 0, 3);
        let lexical_text = lexical.query_text(text);
        if self.live_count() == 0 {
            let batch = with_cancellation(cx, "native_ann.hybrid_sources", async {
                lexical.search_candidates(cx, &lexical_text, budget).await
            })
            .await?;
            validate_lexical(cx, &batch)?;
            let hits =
                rrf_fuse_for_vector_lane(batch.results(), &[], k, 0, &RrfConfig::default(), false);
            checkpoint(cx, "native_ann.hybrid_pool_complete")?;
            return Ok((hits, batch));
        }
        let (query, batch) = join_sources(
            cx,
            self.embed_query(cx, embedder, text),
            lexical.search_candidates(cx, &lexical_text, budget),
        )
        .await?;
        let hits = self
            .fuse_candidates_with_pool(cx, query, &batch, k, None, &RrfConfig::default(), pool)
            .await?;
        Ok((hits, batch))
    }

    /// Fuse a pinned lexical batch with retrieval from a bound native query.
    ///
    /// The vector budget is three times `k`; a caller needing another candidate
    /// budget can search the native graph directly and use the public RRF
    /// functions. `ef` controls the native graph beam. This method neither
    /// hydrates nor discards the lexical pin, and does not reopen either source.
    /// Hash-control spaces retain hash ranks rather than being relabelled as
    /// semantic retrieval, irrespective of an embedder's display name.
    ///
    /// # Errors
    ///
    /// Returns identity, graph, cancellation, or invalid lexical score errors.
    pub fn fuse_candidates(
        &self,
        cx: &Cx,
        query: &BoundQueryEmbedding,
        batch: &LexicalCandidateBatch,
        k: usize,
        ef: Option<usize>,
        config: &RrfConfig,
    ) -> SearchResult<Vec<FusedHit>> {
        checkpoint(cx, "native_ann.hybrid_fusion")?;
        self.admit_identity(query.identity())?;
        validate_lexical(cx, batch)?;
        let vectors = self.search(cx, query, candidate_count(k, 0, 3), ef)?;
        let is_hash = matches!(
            query.identity().space.kind,
            EmbeddingSpaceKindV1::HashControl
        );
        let hits = rrf_fuse_for_vector_lane(batch.results(), &vectors, k, 0, config, is_hash);
        checkpoint(cx, "native_ann.hybrid_complete")?;
        Ok(hits)
    }
    /// Fuse a pinned lexical batch with vector candidates produced on the
    /// caller-owned blocking pool.
    ///
    /// # Errors
    /// Returns identity, lexical, pool, traversal or cancellation errors.
    #[allow(clippy::too_many_arguments)]
    pub async fn fuse_candidates_with_pool(
        self: &Arc<Self>,
        cx: &Cx,
        query: BoundQueryEmbedding,
        batch: &LexicalCandidateBatch,
        k: usize,
        ef: Option<usize>,
        config: &RrfConfig,
        pool: BlockingPoolHandle,
    ) -> SearchResult<Vec<FusedHit>> {
        checkpoint(cx, "native_ann.hybrid_pool_fusion")?;
        self.admit_identity(query.identity())?;
        validate_lexical(cx, batch)?;
        let is_hash = matches!(
            query.identity().space.kind,
            EmbeddingSpaceKindV1::HashControl
        );
        let vectors = self
            .search_with_pool(cx, query, candidate_count(k, 0, 3), ef, pool)
            .await?;
        let hits = rrf_fuse_for_vector_lane(batch.results(), &vectors, k, 0, config, is_hash);
        checkpoint(cx, "native_ann.hybrid_pool_complete")?;
        Ok(hits)
    }
}

/// Only the private path can pair fused winners with a hydration batch. Public
/// callers cannot pass a fresh batch to this helper and silently lose the pin.
async fn hydrate_winners(
    cx: &Cx,
    lexical: &dyn LexicalRead,
    hits: Vec<FusedHit>,
    batch: &LexicalCandidateBatch,
) -> SearchResult<Vec<ScoredResult>> {
    checkpoint(cx, "native_ann.hybrid_materialize")?;
    let mut results = Vec::with_capacity(hits.len());
    for hit in hits {
        checkpoint(cx, "native_ann.hybrid_winner")?;
        results.push(materialize_winner(hit, batch)?);
    }
    hydrate_results(cx, lexical, &mut results, batch).await?;
    checkpoint(cx, "native_ann.hybrid_results_complete")?;
    Ok(results)
}

/// Metadata is the only backend-owned part of a materialized winner. Keep the
/// retrieval envelopes private until the complete hydration response is checked.
/// A failed, cancelled or dropped call leaves every original result untouched.
async fn hydrate_results(
    cx: &Cx,
    lexical: &dyn LexicalRead,
    results: &mut [ScoredResult],
    batch: &LexicalCandidateBatch,
) -> SearchResult<()> {
    checkpoint(cx, "native_ann.hybrid_before_hydration")?;
    if !batch.is_deferred() {
        return Ok(());
    }
    let mut staged = Vec::new();
    for result in results
        .iter()
        .filter(|result| result.lexical_score.is_some())
    {
        checkpoint(cx, "native_ann.hybrid_stage_hydration")?;
        staged.push(result.clone());
    }
    if staged.is_empty() {
        return Ok(());
    }
    // Do not even expose vector-only winners to the lexical backend. Its pin
    // authenticates the lexical scoring batch, not arbitrary vector documents.
    let response = with_cancellation(cx, "native_ann.hybrid_after_hydration", async {
        lexical
            .hydrate_candidates(cx, batch.context(), &mut staged)
            .await
    })
    .await;
    checkpoint(cx, "native_ann.hybrid_after_hydration")?;
    response?;
    for (expected, actual) in results
        .iter()
        .filter(|result| result.lexical_score.is_some())
        .zip(&staged)
    {
        checkpoint(cx, "native_ann.hybrid_admit_hydration")?;
        validate_hydrated_result(expected, actual)?;
    }
    checkpoint(cx, "native_ann.hybrid_commit_hydration")?;
    // The provider receives a slice, so cardinality cannot change. Select by
    // the ORIGINAL envelopes, never by fields supplied back by that provider.
    for (result, hydrated) in results
        .iter_mut()
        .filter(|result| result.lexical_score.is_some())
        .zip(staged)
    {
        result.metadata = hydrated.metadata;
    }
    Ok(())
}

fn validate_hydrated_result(expected: &ScoredResult, actual: &ScoredResult) -> SearchResult<()> {
    // Exhaustive destructuring makes new result fields require an explicit
    // ownership decision here. These envelopes come only from materialize_winner,
    // which has not attached an explanation or run a reranker yet.
    let ScoredResult {
        doc_id,
        score,
        source,
        index,
        fast_score,
        quality_score,
        lexical_score,
        rerank_score,
        explanation,
        metadata: _,
    } = actual;
    debug_assert!(expected.explanation.is_none());
    if doc_id != expected.doc_id
        || score.to_bits() != expected.score.to_bits()
        || source != &expected.source
        || index != &expected.index
        || fast_score.map(f32::to_bits) != expected.fast_score.map(f32::to_bits)
        || quality_score.map(f32::to_bits) != expected.quality_score.map(f32::to_bits)
        || lexical_score.map(f32::to_bits) != expected.lexical_score.map(f32::to_bits)
        || rerank_score.map(f32::to_bits) != expected.rerank_score.map(f32::to_bits)
        || explanation.is_some()
    {
        return Err(invalid(
            "hydration.provenance",
            "mutated-result",
            "metadata hydration must preserve document identities, rank order, scores and row provenance",
        ));
    }
    Ok(())
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "ScoredResult exposes f32; fusion retains f64 until this final checked conversion"
)]
fn materialize_winner(hit: FusedHit, batch: &LexicalCandidateBatch) -> SearchResult<ScoredResult> {
    let metadata = if let Some(rank) = hit.lexical_rank {
        let candidate = batch
            .results()
            .get(rank)
            .filter(|candidate| candidate.doc_id == hit.doc_id)
            .ok_or_else(|| {
                invalid(
                    "lexical_rank",
                    "batch-mismatch",
                    "fused lexical rank must resolve to the original scoring candidate",
                )
            })?;
        candidate.metadata.clone()
    } else {
        None
    };
    let score = hit.rrf_score as f32;
    if !score.is_finite() {
        return Err(invalid(
            "fused_score",
            "non-finite",
            "fused score must remain finite at the public result precision",
        ));
    }
    let source = if hit.in_both_sources {
        ScoreSource::Hybrid
    } else if hit.lexical_rank.is_some() {
        ScoreSource::Lexical
    } else if hit.hash_rank.is_some() {
        ScoreSource::HashControl
    } else {
        ScoreSource::SemanticFast
    };
    Ok(ScoredResult {
        doc_id: hit.doc_id,
        score,
        source,
        index: hit.semantic_index,
        fast_score: hit.semantic_score,
        quality_score: None,
        lexical_score: hit.lexical_score,
        rerank_score: None,
        explanation: None,
        metadata,
    })
}

fn validate_lexical(cx: &Cx, batch: &LexicalCandidateBatch) -> SearchResult<()> {
    checkpoint(cx, "native_ann.hybrid_lexical_batch")?;
    for result in batch.results() {
        checkpoint(cx, "native_ann.hybrid_lexical_candidate")?;
        if !result.score.is_finite() {
            return Err(invalid(
                "lexical_score",
                "non-finite",
                "lexical candidate scores must be finite before native hybrid fusion",
            ));
        }
    }
    Ok(())
}

/// Poll both caller-owned sources without spawning or requiring ready futures.
/// On any error the still-owned sibling is dropped by this function's return.
/// Cancellation has its own wake registration even when neither source wakes.
/// Keep the combined source frame on the heap so nested joins do not inflate
/// every caller's future with both sources' inline state.
fn join_sources<A, B>(
    cx: &Cx,
    first: impl Future<Output = SearchResult<A>>,
    second: impl Future<Output = SearchResult<B>>,
) -> impl Future<Output = SearchResult<(A, B)>> {
    let joined = with_cancellation(cx, "native_ann.hybrid_sources", async move {
        let mut first = std::pin::pin!(first);
        let mut second = std::pin::pin!(second);
        let mut first_value = None;
        let mut second_value = None;
        poll_fn(|task| {
            if let Err(error) = checkpoint(cx, "native_ann.hybrid_sources") {
                return Poll::Ready(Err(error));
            }
            if first_value.is_none() {
                match first.as_mut().poll(task) {
                    Poll::Ready(Ok(value)) => first_value = Some(value),
                    Poll::Ready(Err(error)) => return Poll::Ready(Err(error)),
                    Poll::Pending => {}
                }
            }
            if let Err(error) = checkpoint(cx, "native_ann.hybrid_between_sources") {
                return Poll::Ready(Err(error));
            }
            if second_value.is_none() {
                match second.as_mut().poll(task) {
                    Poll::Ready(Ok(value)) => second_value = Some(value),
                    Poll::Ready(Err(error)) => return Poll::Ready(Err(error)),
                    Poll::Pending => {}
                }
            }
            if let Some(first) = first_value.take() {
                if let Some(second) = second_value.take() {
                    return Poll::Ready(Ok((first, second)));
                }
                first_value = Some(first);
            }
            Poll::Pending
        })
        .await
    });
    Box::pin(joined)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::task::{Context, Wake, Waker};

    use frankensearch_core::LexicalHydrationContext;
    use frankensearch_core::generation::{
        ArtifactGenerationIdentityV1, EmbeddingIdentityBundleV1, QuantizationFormat,
    };
    use frankensearch_core::traits::{
        IdentityBoundEmbedding, ModelCategory, RerankDocument, RerankScore, Reranker, SearchFuture,
    };
    use frankensearch_index::native_hnsw::HnswParams;
    use frankensearch_index::{FsviV2IdentityBinding, ValidatedFsviBytes, VectorIndex};

    use crate::SearchError;

    struct Provider {
        identity: EmbeddingIdentityBundleV1,
        calls: AtomicUsize,
        drops: AtomicUsize,
        pending: bool,
    }

    impl Provider {
        fn new(pending: bool) -> Self {
            Self {
                identity: identity(),
                calls: AtomicUsize::new(0),
                drops: AtomicUsize::new(0),
                pending,
            }
        }
    }

    struct DropCount<'a>(&'a AtomicUsize);

    impl Drop for DropCount<'_> {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    #[derive(Default)]
    struct CancellationWake(AtomicUsize);

    impl Wake for CancellationWake {
        fn wake(self: Arc<Self>) {
            self.wake_by_ref();
        }

        fn wake_by_ref(self: &Arc<Self>) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    fn cancel_without_provider_wake(cx: &Cx, wakes: &CancellationWake) {
        assert_eq!(wakes.0.load(Ordering::SeqCst), 0);
        std::thread::scope(|scope| {
            scope
                .spawn(|| cx.cancel_fast(asupersync::CancelKind::User))
                .join()
                .expect("cancel pending native work");
        });
        // A manual repoll alone would hide the missing wake registration.
        assert!(wakes.0.load(Ordering::SeqCst) > 0);
    }

    impl Embedder for Provider {
        fn embed<'a>(&'a self, _cx: &'a Cx, _text: &'a str) -> SearchFuture<'a, Vec<f32>> {
            Box::pin(async { Ok(vec![1.0, 0.0]) })
        }

        fn embed_bound<'a>(
            &'a self,
            _cx: &'a Cx,
            _text: &'a str,
        ) -> SearchFuture<'a, IdentityBoundEmbedding> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Box::pin(async move {
                let _guard = DropCount(&self.drops);
                if self.pending {
                    std::future::pending::<()>().await;
                }
                Ok(IdentityBoundEmbedding {
                    values: vec![1.0, 0.0],
                    identity: self.identity.clone(),
                })
            })
        }

        fn identity(&self) -> SearchResult<&EmbeddingIdentityBundleV1> {
            Ok(&self.identity)
        }
        fn id(&self) -> &'static str {
            "native-hybrid-provider"
        }
        fn model_name(&self) -> &str {
            self.id()
        }
        fn dimension(&self) -> usize {
            2
        }
        fn is_ready(&self) -> bool {
            true
        }
        fn is_semantic(&self) -> bool {
            false
        }
        fn category(&self) -> ModelCategory {
            ModelCategory::HashEmbedder
        }
    }

    enum BatchMode {
        Deferred,
        Eager,
        Foreign,
    }

    enum HydrationReply {
        Correct,
        Cancelled,
        Pending,
        AllSubmitted,
        CancelContext,
        Rewrite {
            after: usize,
            change: fn(&mut [ScoredResult]),
        },
    }

    struct Lexical {
        calls: AtomicUsize,
        search_drops: AtomicUsize,
        cancelled: bool,
        pending: bool,
        snapshot: Arc<usize>,
        latest_generation: AtomicUsize,
        batch_mode: BatchMode,
        hydration_reply: HydrationReply,
        hydrations: AtomicUsize,
        hydrated_docs: AtomicUsize,
        hydration_drops: AtomicUsize,
    }

    impl Lexical {
        fn new() -> Self {
            Self {
                calls: AtomicUsize::new(0),
                search_drops: AtomicUsize::new(0),
                cancelled: false,
                pending: false,
                snapshot: Arc::new(1),
                latest_generation: AtomicUsize::new(1),
                batch_mode: BatchMode::Deferred,
                hydration_reply: HydrationReply::Correct,
                hydrations: AtomicUsize::new(0),
                hydrated_docs: AtomicUsize::new(0),
                hydration_drops: AtomicUsize::new(0),
            }
        }
    }

    fn lexical_result(id: &str, score: f32) -> ScoredResult {
        ScoredResult {
            doc_id: id.into(),
            score,
            source: ScoreSource::Lexical,
            index: None,
            fast_score: None,
            quality_score: None,
            lexical_score: Some(score),
            rerank_score: None,
            explanation: None,
            metadata: None,
        }
    }

    impl LexicalRead for Lexical {
        fn search<'a>(
            &'a self,
            _cx: &'a Cx,
            _text: &'a str,
            limit: usize,
        ) -> SearchFuture<'a, Vec<ScoredResult>> {
            Box::pin(async move {
                self.calls.fetch_add(1, Ordering::SeqCst);
                let _guard = DropCount(&self.search_drops);
                if self.cancelled {
                    return Err(SearchError::Cancelled {
                        phase: "test.lexical".to_owned(),
                        reason: "cancelled lexical source".to_owned(),
                    });
                }
                if self.pending {
                    std::future::pending::<()>().await;
                }
                let mut results = vec![lexical_result("beta", 10.0), lexical_result("alpha", 5.0)];
                results.truncate(limit);
                Ok(results)
            })
        }

        fn search_candidates<'a>(
            &'a self,
            cx: &'a Cx,
            text: &'a str,
            limit: usize,
        ) -> SearchFuture<'a, LexicalCandidateBatch> {
            Box::pin(async move {
                let mut results = self.search(cx, text, limit).await?;
                self.latest_generation.store(2, Ordering::SeqCst);
                if matches!(self.batch_mode, BatchMode::Eager) {
                    for result in &mut results {
                        result.metadata = Some(Arc::new(serde_json::json!({
                            "snapshot": *self.snapshot,
                        })));
                    }
                    return Ok(LexicalCandidateBatch::eager(results));
                }
                let snapshot = if matches!(self.batch_mode, BatchMode::Foreign) {
                    Arc::new(99_usize)
                } else {
                    Arc::clone(&self.snapshot)
                };
                Ok(LexicalCandidateBatch::deferred(
                    results,
                    LexicalHydrationContext::new("native-hybrid-test", Box::new(snapshot)),
                ))
            })
        }

        fn hydrate_candidates<'a>(
            &'a self,
            cx: &'a Cx,
            context: Option<&'a LexicalHydrationContext>,
            results: &'a mut [ScoredResult],
        ) -> SearchFuture<'a, ()> {
            Box::pin(async move {
                let call = self.hydrations.fetch_add(1, Ordering::SeqCst);
                let _guard = DropCount(&self.hydration_drops);
                let snapshot = context
                    .and_then(LexicalHydrationContext::downcast_ref::<Arc<usize>>)
                    .filter(|snapshot| Arc::ptr_eq(snapshot, &self.snapshot))
                    .ok_or_else(|| invalid("hydration", "foreign", "foreign scoring snapshot"))?;
                for result in results.iter_mut() {
                    if result.lexical_score.is_some()
                        || matches!(self.hydration_reply, HydrationReply::AllSubmitted)
                    {
                        result.metadata = Some(Arc::new(serde_json::json!({
                            "snapshot": **snapshot,
                        })));
                        self.hydrated_docs.fetch_add(1, Ordering::SeqCst);
                    }
                }
                match self.hydration_reply {
                    HydrationReply::Correct | HydrationReply::AllSubmitted => Ok(()),
                    HydrationReply::Cancelled => Err(SearchError::Cancelled {
                        phase: "test.hydration".to_owned(),
                        reason: "cancelled after partial hydration".to_owned(),
                    }),
                    HydrationReply::Pending => std::future::pending().await,
                    HydrationReply::CancelContext => {
                        cx.set_cancel_requested(true);
                        Ok(())
                    }
                    HydrationReply::Rewrite { after, change } => {
                        if call >= after {
                            change(results);
                        }
                        Ok(())
                    }
                }
            })
        }

        fn doc_count(&self) -> SearchResult<usize> {
            Ok(2)
        }
    }

    fn identity() -> EmbeddingIdentityBundleV1 {
        EmbeddingIdentityBundleV1::explicit_test_model("native-hybrid-test", 2)
    }

    fn index(cx: &Cx, empty: bool) -> NativeAnnIndex {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("hybrid.fsvi");
        let mut bundle = identity();
        bundle.storage.format = "fsvi-v2".to_owned();
        bundle.storage.quantization = QuantizationFormat::F32;
        bundle.storage.endianness = "little-endian".to_owned();
        let binding = FsviV2IdentityBinding::new(
            ArtifactGenerationIdentityV1::new(1, [0x23; 16]).unwrap(),
            bundle.freeze().unwrap(),
        )
        .unwrap();
        let mut writer = VectorIndex::create_v2(&path, binding.clone()).unwrap();
        if !empty {
            writer.write_record("alpha", &[1.0, 0.0]).unwrap();
            writer.write_record("beta", &[0.8, 0.2]).unwrap();
            writer.write_record("gamma", &[0.0, 1.0]).unwrap();
        }
        writer.finish().unwrap();
        let bytes: Arc<[u8]> = std::fs::read(path).unwrap().into();
        let owner = Arc::new(ValidatedFsviBytes::from_arc(bytes, &binding).unwrap());
        NativeAnnIndex::build(cx, owner, HnswParams::default(), 7).unwrap()
    }

    fn assert_unbound_exclusion<T>(result: SearchResult<T>) {
        match result {
            Err(SearchError::InvalidConfig { field, value, .. }) => {
                assert_eq!(field, "native_ann.query.exclusions");
                assert_eq!(value, "immutable-cohort-required");
            }
            Err(error) => panic!("expected immutable exclusion cohort refusal, got {error:?}"),
            Ok(_) => {
                panic!("generic hybrid retrieval must not return unfiltered vector candidates")
            }
        }
    }

    #[test]
    fn direct_hybrid_exclusions_refuse_before_any_source_work() {
        use asupersync::runtime::blocking_pool::BlockingPool;

        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let pool = BlockingPool::new(0, 1);
            for empty in [false, true] {
                let index = Arc::new(index(&cx, empty));
                let provider = Provider::new(false);
                let lexical = Lexical::new();
                for text in [
                    "needle -private",
                    "needle NOT \"private source\"",
                    "-private",
                ] {
                    for k in [0, 3] {
                        assert_unbound_exclusion(
                            index
                                .search_hybrid_candidates(&cx, &provider, &lexical, text, k)
                                .await,
                        );
                        assert_unbound_exclusion(
                            index
                                .search_hybrid_candidates_with_pool(
                                    &cx,
                                    &provider,
                                    &lexical,
                                    text,
                                    k,
                                    pool.handle(),
                                )
                                .await,
                        );
                        assert_unbound_exclusion(
                            index
                                .search_hybrid_refined_text(
                                    &cx,
                                    &provider,
                                    (&index, &provider),
                                    &lexical,
                                    text,
                                    k,
                                )
                                .await,
                        );
                        assert_unbound_exclusion(
                            index
                                .search_hybrid_refined_text_with_pool(
                                    &cx,
                                    &provider,
                                    (&index, &provider),
                                    &lexical,
                                    text,
                                    k,
                                    pool.handle(),
                                )
                                .await,
                        );
                    }
                }
                assert_eq!(provider.calls.load(Ordering::SeqCst), 0);
                assert_eq!(lexical.calls.load(Ordering::SeqCst), 0);
                assert_eq!(lexical.hydrations.load(Ordering::SeqCst), 0);
            }
        });
    }

    #[test]
    fn direct_sharded_hybrid_exclusions_refuse_before_any_source_work() {
        use crate::native_ann::NativeShardSet;
        use asupersync::runtime::blocking_pool::BlockingPool;

        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let pool = BlockingPool::new(0, 1);
            for empty in [false, true] {
                let index = Arc::new(index(&cx, empty));
                let witness = index.owner_witness().clone();
                let shards = NativeShardSet::admit(&cx, &[witness], vec![index]).unwrap();
                let provider = Provider::new(false);
                let lexical = Lexical::new();
                for text in [
                    "needle -private",
                    "needle NOT \"private source\"",
                    "-private",
                ] {
                    for k in [0, 3] {
                        assert_unbound_exclusion(
                            shards
                                .search_hybrid_text(&cx, &provider, &lexical, text, k)
                                .await,
                        );
                        assert_unbound_exclusion(
                            shards
                                .search_hybrid_text_with_pool(
                                    &cx,
                                    &provider,
                                    &lexical,
                                    text,
                                    k,
                                    pool.handle(),
                                )
                                .await,
                        );
                        assert_unbound_exclusion(
                            shards
                                .search_hybrid_refined_text(
                                    &cx,
                                    &provider,
                                    (&shards, &provider),
                                    &lexical,
                                    text,
                                    k,
                                )
                                .await,
                        );
                        assert_unbound_exclusion(
                            shards
                                .search_hybrid_refined_text_with_pool(
                                    &cx,
                                    &provider,
                                    (&shards, &provider),
                                    &lexical,
                                    text,
                                    k,
                                    pool.handle(),
                                )
                                .await,
                        );
                    }
                }
                assert_eq!(provider.calls.load(Ordering::SeqCst), 0);
                assert_eq!(lexical.calls.load(Ordering::SeqCst), 0);
                assert_eq!(lexical.hydrations.load(Ordering::SeqCst), 0);
            }
        });
    }

    #[test]
    fn progressive_unbound_exclusions_fail_once_without_running_sources() {
        use crate::native_ann::NativeShardSet;
        use asupersync::runtime::blocking_pool::BlockingPool;

        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let index = Arc::new(index(&cx, false));
            let witness = index.owner_witness().clone();
            let shards = NativeShardSet::admit(&cx, &[witness], vec![Arc::clone(&index)]).unwrap();
            let provider = Provider::new(false);
            let lexical = Lexical::new();
            let pool = BlockingPool::new(0, 1);
            for text in [
                "needle -private",
                "needle NOT \"private source\"",
                "-private",
            ] {
                for k in [0, 3] {
                    for mut stream in [
                        index
                            .search_hybrid_progressive(
                                &cx,
                                &provider,
                                Some((&index, &provider)),
                                &lexical,
                                text,
                                k,
                            )
                            .unwrap(),
                        index
                            .search_hybrid_progressive_with_pool(
                                &cx,
                                &provider,
                                Some((&index, &provider)),
                                &lexical,
                                text,
                                k,
                                pool.handle(),
                            )
                            .unwrap(),
                    ] {
                        assert_unbound_exclusion(stream.next_phase().await);
                        assert!(stream.is_finished());
                        assert!(stream.next_phase().await.unwrap().is_none());
                    }
                    for mut stream in [
                        shards
                            .search_hybrid_progressive(
                                &cx,
                                &provider,
                                Some((&shards, &provider)),
                                &lexical,
                                text,
                                k,
                            )
                            .unwrap(),
                        shards
                            .search_hybrid_progressive_with_pool(
                                &cx,
                                &provider,
                                Some((&shards, &provider)),
                                &lexical,
                                text,
                                k,
                                pool.handle(),
                            )
                            .unwrap(),
                    ] {
                        assert_unbound_exclusion(stream.next_phase().await);
                        assert!(stream.is_finished());
                        assert!(stream.next_phase().await.unwrap().is_none());
                    }
                }
            }
            assert_eq!(provider.calls.load(Ordering::SeqCst), 0);
            assert_eq!(lexical.calls.load(Ordering::SeqCst), 0);
            assert_eq!(lexical.hydrations.load(Ordering::SeqCst), 0);
        });
    }

    #[test]
    fn generic_hybrid_queries_preserve_literal_dashes_and_quoted_negations() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let index = index(&cx, false);
            let provider = Provider::new(false);
            let lexical = Lexical::new();
            for text in [
                "ordinary query",
                "dash-separated",
                "--literal",
                r"needle \-private",
                r#""needle -private""#,
                r#"title:"needle -private""#,
                "NOT literal",
            ] {
                assert_eq!(
                    index
                        .search_hybrid_text(&cx, &provider, &lexical, text, 3)
                        .await
                        .unwrap()
                        .len(),
                    3,
                );
            }
            assert_eq!(provider.calls.load(Ordering::SeqCst), 7);
            assert_eq!(lexical.calls.load(Ordering::SeqCst), 7);
        });
    }

    #[test]
    fn native_hybrid_fuses_actual_ranks_and_retains_lexical_snapshot() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let index = index(&cx, false);
            let provider = Provider::new(false);
            let lexical = Lexical::new();
            let weak = Arc::downgrade(&lexical.snapshot);
            let (hits, batch) = index
                .search_hybrid_candidates(&cx, &provider, &lexical, "query", 3)
                .await
                .unwrap();
            assert_eq!(
                hits.iter()
                    .map(|hit| hit.doc_id.as_str())
                    .collect::<Vec<_>>(),
                ["beta", "alpha", "gamma"]
            );
            assert!(hits[0].in_both_sources);
            assert_eq!(hits[0].lexical_rank, Some(0));
            assert_eq!(hits[0].hash_rank, Some(1));
            assert_eq!(hits[0].semantic_rank, None);
            assert_eq!(hits[2].lexical_rank, None);
            assert_eq!(provider.calls.load(Ordering::SeqCst), 1);
            assert_eq!(lexical.calls.load(Ordering::SeqCst), 1);
            drop(lexical);
            assert!(weak.upgrade().is_some());
            drop(batch);
            assert!(weak.upgrade().is_none());
        });
    }

    #[test]
    fn native_hybrid_polls_lexical_while_embedding_is_pending_and_drops_on_error() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let index = index(&cx, false);
            let provider = Provider::new(true);
            let mut lexical = Lexical::new();
            lexical.cancelled = true;
            let error = index
                .search_hybrid_candidates(&cx, &provider, &lexical, "query", 2)
                .await
                .unwrap_err();
            assert!(matches!(error, SearchError::Cancelled { ref phase, .. }
                if phase == "test.lexical"));
            assert_eq!(provider.calls.load(Ordering::SeqCst), 1);
            assert_eq!(provider.drops.load(Ordering::SeqCst), 1);
            assert_eq!(lexical.calls.load(Ordering::SeqCst), 1);
            assert_eq!(index.live_count(), 3);
        });
    }

    #[test]
    fn pending_native_embedding_wakes_on_cancel_without_waiting_for_its_provider() {
        let cx = Cx::for_testing();
        let index = index(&cx, false);
        let provider = Provider::new(true);
        let wakes = Arc::new(CancellationWake::default());
        let context_waker = Waker::from(Arc::clone(&wakes));
        let baseline = Arc::strong_count(&wakes);
        let mut task = Context::from_waker(&context_waker);
        let mut operation = Box::pin(index.embed_query(&cx, &provider, "query"));
        assert!(operation.as_mut().poll(&mut task).is_pending());
        assert_eq!(provider.calls.load(Ordering::SeqCst), 1);

        cancel_without_provider_wake(&cx, &wakes);
        assert!(matches!(
            operation.as_mut().poll(&mut task),
            Poll::Ready(Err(SearchError::Cancelled { phase, .. }))
                if phase == "native_ann.after_embedding"
        ));
        // Keep the completed outer future alive: cancellation must already
        // have released the provider and its registration, without another poll.
        assert_eq!(provider.drops.load(Ordering::SeqCst), 1);
        assert_eq!(provider.calls.load(Ordering::SeqCst), 1);
        assert_eq!(Arc::strong_count(&wakes), baseline);
        assert_eq!(index.live_count(), 3);
    }

    #[test]
    fn pending_hybrid_sources_wake_on_cancel_and_release_completed_sibling_pins() {
        for (embedding_pending, lexical_pending) in [(true, true), (true, false), (false, true)] {
            let cx = Cx::for_testing();
            let index = index(&cx, false);
            let provider = Provider::new(embedding_pending);
            let mut lexical = Lexical::new();
            lexical.pending = lexical_pending;
            let wakes = Arc::new(CancellationWake::default());
            let context_waker = Waker::from(Arc::clone(&wakes));
            let baseline = Arc::strong_count(&wakes);
            let mut task = Context::from_waker(&context_waker);
            let mut operation =
                Box::pin(index.search_hybrid_candidates(&cx, &provider, &lexical, "query", 2));
            assert!(operation.as_mut().poll(&mut task).is_pending());
            assert_eq!(provider.calls.load(Ordering::SeqCst), 1);
            assert_eq!(lexical.calls.load(Ordering::SeqCst), 1);
            assert_eq!(
                Arc::strong_count(&lexical.snapshot),
                if lexical_pending { 1 } else { 2 }
            );

            cancel_without_provider_wake(&cx, &wakes);
            assert!(matches!(
                operation.as_mut().poll(&mut task),
                Poll::Ready(Err(SearchError::Cancelled { .. }))
            ));
            assert_eq!(provider.drops.load(Ordering::SeqCst), 1);
            assert_eq!(lexical.search_drops.load(Ordering::SeqCst), 1);
            assert_eq!(lexical.hydrations.load(Ordering::SeqCst), 0);
            assert_eq!(Arc::strong_count(&lexical.snapshot), 1);
            assert_eq!(Arc::strong_count(&wakes), baseline);
            assert_eq!(index.live_count(), 3);
        }
    }

    #[test]
    fn empty_native_owner_still_cancels_a_nonwaking_lexical_provider() {
        let cx = Cx::for_testing();
        let index = index(&cx, true);
        let provider = Provider::new(true);
        let mut lexical = Lexical::new();
        lexical.pending = true;
        let wakes = Arc::new(CancellationWake::default());
        let context_waker = Waker::from(Arc::clone(&wakes));
        let baseline = Arc::strong_count(&wakes);
        let mut task = Context::from_waker(&context_waker);
        let mut operation =
            Box::pin(index.search_hybrid_candidates(&cx, &provider, &lexical, "query", 2));
        assert!(operation.as_mut().poll(&mut task).is_pending());
        assert_eq!(provider.calls.load(Ordering::SeqCst), 0);
        assert_eq!(lexical.calls.load(Ordering::SeqCst), 1);

        cancel_without_provider_wake(&cx, &wakes);
        assert!(matches!(
            operation.as_mut().poll(&mut task),
            Poll::Ready(Err(SearchError::Cancelled { phase, .. }))
                if phase == "native_ann.hybrid_sources"
        ));
        assert_eq!(provider.calls.load(Ordering::SeqCst), 0);
        assert_eq!(lexical.search_drops.load(Ordering::SeqCst), 1);
        assert_eq!(Arc::strong_count(&wakes), baseline);
    }

    #[test]
    fn pending_hybrid_hydration_cancels_without_a_partial_page_or_retained_pin() {
        let cx = Cx::for_testing();
        let index = index(&cx, false);
        let provider = Provider::new(false);
        let mut lexical = Lexical::new();
        lexical.hydration_reply = HydrationReply::Pending;
        let wakes = Arc::new(CancellationWake::default());
        let context_waker = Waker::from(Arc::clone(&wakes));
        let baseline = Arc::strong_count(&wakes);
        let mut task = Context::from_waker(&context_waker);
        let mut operation =
            Box::pin(index.search_hybrid_text(&cx, &provider, &lexical, "query", 2));
        assert!(operation.as_mut().poll(&mut task).is_pending());
        assert_eq!(lexical.hydrations.load(Ordering::SeqCst), 1);
        assert!(lexical.hydrated_docs.load(Ordering::SeqCst) > 0);
        assert_eq!(Arc::strong_count(&lexical.snapshot), 2);

        cancel_without_provider_wake(&cx, &wakes);
        assert!(matches!(
            operation.as_mut().poll(&mut task),
            Poll::Ready(Err(SearchError::Cancelled { phase, .. }))
                if phase == "native_ann.hybrid_after_hydration"
        ));
        assert_eq!(lexical.hydration_drops.load(Ordering::SeqCst), 1);
        assert_eq!(Arc::strong_count(&lexical.snapshot), 1);
        assert_eq!(Arc::strong_count(&wakes), baseline);
    }

    struct PendingReranker {
        calls: AtomicUsize,
        drops: AtomicUsize,
    }

    impl Reranker for PendingReranker {
        fn rerank<'a>(
            &'a self,
            _cx: &'a Cx,
            _query: &'a str,
            _documents: &'a [RerankDocument],
        ) -> SearchFuture<'a, Vec<RerankScore>> {
            Box::pin(async move {
                self.calls.fetch_add(1, Ordering::SeqCst);
                let _guard = DropCount(&self.drops);
                std::future::pending().await
            })
        }

        fn id(&self) -> &'static str {
            "pending-native-reranker"
        }

        fn model_name(&self) -> &str {
            self.id()
        }
    }

    #[test]
    fn pending_native_rerank_wakes_on_cancel_and_emits_no_late_phase() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let index = index(&cx, false);
            let provider = Provider::new(false);
            let lexical = Lexical::new();
            let reranker = PendingReranker {
                calls: AtomicUsize::new(0),
                drops: AtomicUsize::new(0),
            };
            let text = |_: &str| Some("retained document text".to_owned());
            let mut stream = index
                .search_hybrid_progressive(&cx, &provider, None, &lexical, "query", 2)
                .unwrap()
                .with_reranker(&reranker, &text, 2)
                .unwrap();
            let initial = stream.next_phase().await.unwrap().unwrap();
            assert!(matches!(initial, NativeSearchPhase::Initial { .. }));
            let wakes = Arc::new(CancellationWake::default());
            let context_waker = Waker::from(Arc::clone(&wakes));
            let baseline = Arc::strong_count(&wakes);
            let mut task = Context::from_waker(&context_waker);
            let mut operation = Box::pin(stream.next_phase());
            assert!(operation.as_mut().poll(&mut task).is_pending());
            assert_eq!(reranker.calls.load(Ordering::SeqCst), 1);

            cancel_without_provider_wake(&cx, &wakes);
            assert!(matches!(
                operation.as_mut().poll(&mut task),
                Poll::Ready(Err(SearchError::Cancelled { .. }))
            ));
            assert_eq!(reranker.drops.load(Ordering::SeqCst), 1);
            assert_eq!(Arc::strong_count(&wakes), baseline);
            drop(operation);
            assert!(stream.is_finished());
            assert!(stream.next_phase().await.unwrap().is_none());
            assert_eq!(reranker.calls.load(Ordering::SeqCst), 1);
            assert_eq!(Arc::strong_count(&lexical.snapshot), 1);
        });
    }

    #[test]
    fn dropping_pending_hybrid_drops_owned_work_without_changing_the_index() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let index = index(&cx, false);
            let provider = Provider::new(true);
            let mut lexical = Lexical::new();
            lexical.pending = true;
            let mut future =
                Box::pin(index.search_hybrid_candidates(&cx, &provider, &lexical, "query", 2));
            assert!(matches!(
                future
                    .as_mut()
                    .poll(&mut Context::from_waker(Waker::noop())),
                Poll::Pending
            ));
            assert_eq!(lexical.calls.load(Ordering::SeqCst), 1);
            drop(future);
            assert_eq!(provider.drops.load(Ordering::SeqCst), 1);
            let ready = Provider::new(false);
            assert_eq!(
                index
                    .search_text(&cx, &ready, "query", 1, None)
                    .await
                    .unwrap()[0]
                    .doc_id,
                "alpha"
            );
        });
    }

    #[test]
    fn hybrid_zero_k_skips_both_sources_but_not_identity_admission() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let index = index(&cx, false);
            let mut provider = Provider::new(false);
            let lexical = Lexical::new();
            let (hits, batch) = index
                .search_hybrid_candidates(&cx, &provider, &lexical, "query", 0)
                .await
                .unwrap();
            assert!(hits.is_empty() && batch.results().is_empty());
            provider.identity.producer.backend = "foreign".to_owned();
            assert!(
                index
                    .search_hybrid_candidates(&cx, &provider, &lexical, "query", 0)
                    .await
                    .is_err()
            );
            assert_eq!(provider.calls.load(Ordering::SeqCst), 0);
            assert_eq!(lexical.calls.load(Ordering::SeqCst), 0);
        });
    }

    #[test]
    fn empty_native_owner_still_returns_lexical_results() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let index = index(&cx, true);
            let provider = Provider::new(true);
            let lexical = Lexical::new();
            let (hits, _) = index
                .search_hybrid_candidates(&cx, &provider, &lexical, "query", 2)
                .await
                .unwrap();
            assert_eq!(hits.len(), 2);
            assert!(
                hits.iter()
                    .all(|hit| hit.hash_rank.is_none() && hit.semantic_rank.is_none())
            );
            assert_eq!(hits[0].doc_id, "beta");
            assert_eq!(provider.calls.load(Ordering::SeqCst), 0);
            assert_eq!(lexical.calls.load(Ordering::SeqCst), 1);
        });
    }

    #[test]
    fn native_hybrid_rejects_non_finite_lexical_scores() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let index = index(&cx, false);
            let query = BoundQueryEmbedding::new(vec![1.0, 0.0], identity()).unwrap();
            for score in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let batch = LexicalCandidateBatch::eager(vec![lexical_result("beta", score)]);
                assert!(matches!(
                    index.fuse_candidates(&cx, &query, &batch, 2, None, &RrfConfig::default()),
                    Err(SearchError::InvalidConfig { .. })
                ));
            }
        });
    }

    #[test]
    fn hybrid_text_hydrates_only_winners_from_the_scoring_snapshot() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let index = index(&cx, false);
            let provider = Provider::new(false);
            let lexical = Lexical::new();
            let results = index
                .search_hybrid_text(&cx, &provider, &lexical, "query", 1)
                .await
                .unwrap();
            assert_eq!(results.len(), 1);
            let winner = &results[0];
            assert_eq!(winner.doc_id, "beta");
            assert_eq!(winner.source, ScoreSource::Hybrid);
            assert_eq!(winner.index, Some(1));
            assert_eq!(winner.lexical_score, Some(10.0));
            assert!(winner.fast_score.is_none() && winner.quality_score.is_none());
            assert!((winner.score - (1.0_f32 / 61.0 + 1.0 / 62.0)).abs() < 1e-7);
            assert_eq!(winner.metadata.as_deref().unwrap()["snapshot"], 1);
            assert_eq!(lexical.latest_generation.load(Ordering::SeqCst), 2);
            assert_eq!(lexical.calls.load(Ordering::SeqCst), 1);
            assert_eq!(lexical.hydrations.load(Ordering::SeqCst), 1);
            assert_eq!(lexical.hydrated_docs.load(Ordering::SeqCst), 1);
            assert_eq!(Arc::strong_count(&lexical.snapshot), 1);
        });
    }

    #[test]
    fn eager_metadata_is_reused_and_hash_only_results_stay_nonsemantic() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let index = index(&cx, false);
            let provider = Provider::new(false);
            let mut lexical = Lexical::new();
            lexical.batch_mode = BatchMode::Eager;
            let results = index
                .search_hybrid_text(&cx, &provider, &lexical, "query", 3)
                .await
                .unwrap();
            assert_eq!(results[0].metadata.as_deref().unwrap()["snapshot"], 1);
            assert_eq!(results[1].metadata.as_deref().unwrap()["snapshot"], 1);
            let vector_only = &results[2];
            assert_eq!(vector_only.doc_id, "gamma");
            assert_eq!(vector_only.source, ScoreSource::HashControl);
            // FSVI sorts physical rows by document hash, not insertion order.
            assert_eq!(index.owner.row(0).unwrap().doc_id(), "gamma");
            assert_eq!(vector_only.index, Some(0));
            assert!(vector_only.metadata.is_none());
            assert!(vector_only.fast_score.is_none());
            assert!(vector_only.lexical_score.is_none());
            assert_eq!(lexical.hydrations.load(Ordering::SeqCst), 0);
        });
    }

    #[test]
    fn foreign_hydration_context_is_an_error_not_a_new_search() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let index = index(&cx, false);
            let provider = Provider::new(false);
            let mut lexical = Lexical::new();
            lexical.batch_mode = BatchMode::Foreign;
            let error = index
                .search_hybrid_text(&cx, &provider, &lexical, "query", 2)
                .await
                .unwrap_err();
            assert!(matches!(error, SearchError::InvalidConfig { ref field, .. }
                if field == "native_ann.hydration"));
            assert_eq!(lexical.calls.load(Ordering::SeqCst), 1);
            assert_eq!(lexical.hydrations.load(Ordering::SeqCst), 1);
            assert_eq!(lexical.hydrated_docs.load(Ordering::SeqCst), 0);
        });
    }

    #[test]
    fn hydration_cancellation_does_not_return_partially_hydrated_success() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let index = index(&cx, false);
            let provider = Provider::new(false);
            let mut lexical = Lexical::new();
            lexical.hydration_reply = HydrationReply::Cancelled;
            let error = index
                .search_hybrid_text(&cx, &provider, &lexical, "query", 2)
                .await
                .unwrap_err();
            assert!(matches!(error, SearchError::Cancelled { ref phase, .. }
                if phase == "test.hydration"));
            assert_eq!(lexical.hydrated_docs.load(Ordering::SeqCst), 2);
            assert_eq!(lexical.hydration_drops.load(Ordering::SeqCst), 1);
            assert_eq!(Arc::strong_count(&lexical.snapshot), 1);
            assert_eq!(index.live_count(), 3);
        });
    }

    #[test]
    fn dropping_pending_hydration_releases_the_pin_and_owned_work() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let index = index(&cx, false);
            let provider = Provider::new(false);
            let mut lexical = Lexical::new();
            lexical.hydration_reply = HydrationReply::Pending;
            let mut future =
                Box::pin(index.search_hybrid_text(&cx, &provider, &lexical, "query", 2));
            let waker = Waker::noop();
            assert!(matches!(
                future.as_mut().poll(&mut Context::from_waker(waker)),
                Poll::Pending
            ));
            assert_eq!(lexical.hydrations.load(Ordering::SeqCst), 1);
            assert_eq!(Arc::strong_count(&lexical.snapshot), 2);
            drop(future);
            assert_eq!(lexical.hydration_drops.load(Ordering::SeqCst), 1);
            assert_eq!(Arc::strong_count(&lexical.snapshot), 1);
            assert_eq!(index.live_count(), 3);
        });
    }

    #[test]
    fn text_noops_skip_hydration_and_empty_native_owners_hydrate_lexical_hits() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let index = index(&cx, true);
            let provider = Provider::new(true);
            let lexical = Lexical::new();
            assert!(
                index
                    .search_hybrid_text(&cx, &provider, &lexical, "query", 0)
                    .await
                    .unwrap()
                    .is_empty()
            );
            assert_eq!(lexical.calls.load(Ordering::SeqCst), 0);
            assert_eq!(lexical.hydrations.load(Ordering::SeqCst), 0);
            let results = index
                .search_hybrid_text(&cx, &provider, &lexical, "query", 2)
                .await
                .unwrap();
            assert_eq!(results.len(), 2);
            assert!(results.iter().all(|result| {
                result.source == ScoreSource::Lexical
                    && result.index.is_none()
                    && result.fast_score.is_none()
                    && result.metadata.is_some()
            }));
            assert_eq!(provider.calls.load(Ordering::SeqCst), 0);
            assert_eq!(lexical.hydrated_docs.load(Ordering::SeqCst), 2);
        });
    }

    #[test]
    fn duplicate_lexical_ids_keep_the_winning_candidates_metadata_arc() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let index = index(&cx, false);
            let lexical = Lexical::new();
            let query = BoundQueryEmbedding::new(vec![1.0, 0.0], identity()).unwrap();
            let original = Arc::new(serde_json::json!({"winner": "first"}));
            let mut first = lexical_result("beta", 10.0);
            first.metadata = Some(Arc::clone(&original));
            let mut duplicate = lexical_result("beta", 1.0);
            duplicate.metadata = Some(Arc::new(serde_json::json!({"winner": "second"})));
            let batch = LexicalCandidateBatch::eager(vec![first, duplicate]);
            let hits = index
                .fuse_candidates(&cx, &query, &batch, 1, None, &RrfConfig::default())
                .unwrap();
            let results = hydrate_winners(&cx, &lexical, hits, &batch).await.unwrap();
            assert_eq!(results[0].doc_id, "beta");
            assert!(Arc::ptr_eq(
                results[0].metadata.as_ref().unwrap(),
                &original
            ));
            assert_eq!(lexical.hydrations.load(Ordering::SeqCst), 0);
        });
    }

    fn assert_hydration_refusal(error: &SearchError) {
        assert!(
            matches!(error, SearchError::InvalidConfig { field, value, .. }
            if field == "native_ann.hydration.provenance" && value == "mutated-result")
        );
    }

    #[test]
    fn hydration_rejects_every_retrieval_field_rewrite_before_committing_metadata() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            type Rewrite = fn(&mut [ScoredResult]);
            let changes: &[(&str, Rewrite)] = &[
                ("document", |rows| rows[1].doc_id = "foreign".into()),
                ("order", |rows| rows.swap(0, 1)),
                ("row", |rows| rows[1].index = Some(u32::MAX)),
                ("score", |rows| rows[1].score = f32::NAN),
                ("source", |rows| rows[1].source = ScoreSource::HashControl),
                ("fast", |rows| rows[1].fast_score = Some(0.0)),
                ("quality", |rows| rows[1].quality_score = Some(0.0)),
                ("lexical presence", |rows| rows[1].lexical_score = None),
                ("lexical bits", |rows| rows[1].lexical_score = Some(0.0)),
                ("rerank", |rows| rows[1].rerank_score = Some(1.0)),
                ("explanation", |rows| {
                    rows[1].explanation = Some(
                        serde_json::from_value(serde_json::json!({
                            "components": [], "final_score": 1.0,
                            "phase": "Initial", "rank_movement": null
                        }))
                        .unwrap(),
                    );
                }),
            ];
            for &(name, change) in changes {
                let mut lexical = Lexical::new();
                lexical.hydration_reply = HydrationReply::Rewrite { after: 0, change };
                let batch = lexical.search_candidates(&cx, "query", 2).await.unwrap();
                let original_metadata = Arc::new(serde_json::json!({"untouched": true}));
                let mut first = lexical_result("beta", 10.0);
                first.metadata = Some(Arc::clone(&original_metadata));
                let mut results = vec![first, lexical_result("alpha", -0.0)];
                let before = serde_json::to_value(&results).unwrap();
                let error = hydrate_results(&cx, &lexical, &mut results, &batch)
                    .await
                    .expect_err(name);
                assert_hydration_refusal(&error);
                assert_eq!(serde_json::to_value(&results).unwrap(), before, "{name}");
                assert!(Arc::ptr_eq(
                    results[0].metadata.as_ref().unwrap(),
                    &original_metadata
                ));
                assert_eq!(
                    results[1].lexical_score.unwrap().to_bits(),
                    (-0.0_f32).to_bits()
                );
                assert_eq!(lexical.hydrated_docs.load(Ordering::SeqCst), 2);
                assert_eq!(lexical.calls.load(Ordering::SeqCst), 1);
            }
        });
    }

    #[test]
    fn hydration_never_submits_vector_only_winners() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let index = index(&cx, false);
            let provider = Provider::new(false);
            let mut lexical = Lexical::new();
            // This backend hydrates everything it receives. Vector-only hits
            // must be inaccessible, rather than relying on a backend-side filter.
            lexical.hydration_reply = HydrationReply::AllSubmitted;
            let results = index
                .search_hybrid_text(&cx, &provider, &lexical, "query", 3)
                .await
                .unwrap();
            assert_eq!(results.len(), 3);
            assert!(results[0].metadata.is_some() && results[1].metadata.is_some());
            assert_eq!(results[2].doc_id, "gamma");
            assert_eq!(results[2].source, ScoreSource::HashControl);
            assert_eq!(results[2].index, Some(0));
            assert!(results[2].metadata.is_none() && results[2].fast_score.is_none());
            assert_eq!(lexical.hydrated_docs.load(Ordering::SeqCst), 2);
        });
    }

    #[test]
    fn hydration_cancellation_and_pending_drop_leave_original_envelopes_untouched() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let mut lexical = Lexical::new();
            let batch = lexical.search_candidates(&cx, "query", 2).await.unwrap();
            let mut results = vec![lexical_result("beta", 10.0), lexical_result("alpha", 5.0)];
            let before = serde_json::to_value(&results).unwrap();
            lexical.hydration_reply = HydrationReply::Cancelled;
            assert!(matches!(
                hydrate_results(&cx, &lexical, &mut results, &batch).await,
                Err(SearchError::Cancelled { .. })
            ));
            assert_eq!(serde_json::to_value(&results).unwrap(), before);
            lexical.hydration_reply = HydrationReply::Pending;
            let mut future = Box::pin(hydrate_results(&cx, &lexical, &mut results, &batch));
            assert!(
                future
                    .as_mut()
                    .poll(&mut Context::from_waker(Waker::noop()))
                    .is_pending()
            );
            drop(future);
            assert_eq!(serde_json::to_value(&results).unwrap(), before);
            assert_eq!(lexical.hydration_drops.load(Ordering::SeqCst), 2);
            lexical.hydration_reply = HydrationReply::CancelContext;
            assert!(matches!(
                hydrate_results(&cx, &lexical, &mut results, &batch).await,
                Err(SearchError::Cancelled { .. })
            ));
            assert_eq!(serde_json::to_value(&results).unwrap(), before);
            assert_eq!(lexical.hydration_drops.load(Ordering::SeqCst), 3);
            cx.set_cancel_requested(false);
        });
    }

    #[test]
    fn single_and_sharded_public_apis_reject_hydration_row_substitution() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let index = Arc::new(index(&cx, false));
            let expected = [index.owner_witness().clone()];
            let shards =
                crate::native_ann::NativeShardSet::admit(&cx, &expected, vec![Arc::clone(&index)])
                    .unwrap();
            let provider = Provider::new(false);
            let mut lexical = Lexical::new();
            lexical.hydration_reply = HydrationReply::Rewrite {
                after: 0,
                change: |rows| rows[1].index = Some(u32::MAX),
            };
            for response in [
                index
                    .search_hybrid_text(&cx, &provider, &lexical, "query", 3)
                    .await,
                index
                    .search_hybrid_quality_text(&cx, &provider, &lexical, "query", 3)
                    .await,
                index
                    .search_hybrid_refined_text(
                        &cx,
                        &provider,
                        (&index, &provider),
                        &lexical,
                        "query",
                        3,
                    )
                    .await,
            ] {
                assert_hydration_refusal(&response.unwrap_err());
            }
            for response in [
                shards
                    .search_hybrid_text(&cx, &provider, &lexical, "query", 3)
                    .await,
                shards
                    .search_hybrid_quality_text(&cx, &provider, &lexical, "query", 3)
                    .await,
                shards
                    .search_hybrid_refined_text(
                        &cx,
                        &provider,
                        (&shards, &provider),
                        &lexical,
                        "query",
                        3,
                    )
                    .await,
            ] {
                assert_hydration_refusal(&response.unwrap_err());
            }
            assert_eq!(lexical.hydrations.load(Ordering::SeqCst), 6);
        });
    }

    #[test]
    fn progressive_hydration_refusal_preserves_the_initial_page() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let index = index(&cx, false);
            let provider = Provider::new(false);
            let mut lexical = Lexical::new();
            lexical.hydration_reply = HydrationReply::Rewrite {
                after: 1,
                change: |rows| rows[1].doc_id = "foreign".into(),
            };
            let mut stream = index
                .search_hybrid_progressive(
                    &cx,
                    &provider,
                    Some((&index, &provider)),
                    &lexical,
                    "query",
                    3,
                )
                .unwrap();
            let NativeSearchPhase::Initial { results, .. } =
                stream.next_phase().await.unwrap().unwrap()
            else {
                panic!("initial phase");
            };
            let before = serde_json::to_value(&results).unwrap();
            let NativeSearchPhase::RefinementFailed {
                initial_results,
                error,
            } = stream.next_phase().await.unwrap().unwrap()
            else {
                panic!("failed hydration must not become successful refinement");
            };
            assert_hydration_refusal(&error);
            assert_eq!(serde_json::to_value(&initial_results).unwrap(), before);
            assert!(Arc::ptr_eq(
                results[0].metadata.as_ref().unwrap(),
                initial_results[0].metadata.as_ref().unwrap(),
            ));
            assert!(stream.is_finished() && stream.next_phase().await.unwrap().is_none());
            assert_eq!(lexical.calls.load(Ordering::SeqCst), 1);
            assert_eq!(lexical.hydrations.load(Ordering::SeqCst), 2);
        });
    }
}
