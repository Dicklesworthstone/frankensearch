//! Hybrid and lazy progressive retrieval over independently sharded tiers.

use std::collections::{BTreeMap, BTreeSet};

use asupersync::runtime::blocking_pool::BlockingPoolHandle;

use frankensearch_core::generation::EmbeddingSpaceKindV1;
use frankensearch_core::traits::Reranker;
use frankensearch_core::{BoundQueryEmbedding, DocId, LexicalCandidateBatch};
use frankensearch_fusion::{blend_two_tier, rrf_fuse_for_vector_lane};

use super::progressive::rerank::{RerankRequest, RerankTextSource};
use super::query::ImmutableTextQuery;
use super::refinement::{RetainedCandidates, admit_pair, checked_lexical, missing_ids};
use super::{NativePhaseCandidates, checkpoint, hydrate_winners, invalid, join_sources};
use crate::native_ann::{NativeShardHit, NativeShardRow, NativeShardSet, NativeWorker};
use crate::{
    Cx, Embedder, LexicalRead, ScoreSource, ScoredResult, SearchError, SearchResult, VectorHit,
};

mod policy;
use policy::{QueryPolicy, ShardFusion};

/// A fused winner with separately scoped fast and quality physical locations.
///
/// `result.index` is always `None`: one u32 cannot identify a row across both
/// shards and embedding tiers. Use the two explicit locations below instead.
#[derive(Debug, Clone)]
pub struct NativeShardedResult {
    /// Ranked result, raw semantic scores, source and pinned lexical metadata.
    pub result: ScoredResult,
    /// Location in the admitted fast shard set, when it contributed this document.
    pub fast_row: Option<NativeShardRow>,
    /// Location in the admitted quality shard set, when it contributed this document.
    pub quality_row: Option<NativeShardRow>,
}

/// One requested phase of sharded native retrieval.
#[derive(Debug)]
pub enum NativeShardedSearchPhase {
    /// Selected primary-tier and lexical results, before any later stage.
    /// Quality-primary queries retain quality scores and shard coordinates.
    Initial {
        /// Hydrated winners in fused order.
        results: Vec<NativeShardedResult>,
        /// Actual global candidate pool sizes, not shard visits or coverage.
        candidates: NativePhaseCandidates,
    },
    /// Results after independent quality-shard retrieval and candidate union.
    Refined {
        /// Hydrated winners with per-tier shard coordinates.
        results: Vec<NativeShardedResult>,
        /// Retained fast/lexical and freshly retrieved quality pool sizes.
        candidates: NativePhaseCandidates,
    },
    /// A non-cancellation failure; initial results remain valid and unchanged.
    RefinementFailed {
        /// Unmodified results from the completed initial phase.
        initial_results: Vec<NativeShardedResult>,
        /// Why quality retrieval, fusion or hydration failed.
        error: SearchError,
    },
    /// Cross-encoder winners retaining their complete per-tier shard locations.
    Reranked {
        /// At most the requested `k` results, with separate rerank scores.
        results: Vec<NativeShardedResult>,
        /// Original retrieval pool sizes, not cross-encoder work counts.
        candidates: NativePhaseCandidates,
        /// Candidate documents with available text evaluated by the model.
        evaluated: usize,
    },
    /// Non-cancellation final-stage failure; the previous page remains valid.
    RerankFailed {
        /// Unmodified previous page, including both tiers' row coordinates.
        previous_results: Vec<NativeShardedResult>,
        /// Availability, inference or whole-response admission failure.
        error: SearchError,
    },
}

impl NativeShardSet {
    /// Retrieve one sharded fast tier and lexical candidates, then hydrate winners.
    ///
    /// The query is embedded once, not once per shard. The lexical scoring
    /// snapshot stays pinned through hydration. Independent reader selection
    /// remains the caller's responsibility; this does not establish durable
    /// composite lexical/vector authority.
    ///
    /// # Errors
    ///
    /// Propagates admission, provider, shard, lexical, hydration and cancellation
    /// failures. No failing partition is omitted from a successful result.
    /// Exclusions are refused before source work, including zero-k requests:
    /// a generic lexical reader cannot prove one immutable exclusion population.
    /// Use a built/reopened immutable sharded source cohort to apply exclusions
    /// across every lexical and vector candidate.
    pub async fn search_hybrid_text(
        &self,
        cx: &Cx,
        embedder: &dyn Embedder,
        lexical: &dyn LexicalRead,
        text: &str,
        k: usize,
    ) -> SearchResult<Vec<NativeShardedResult>> {
        let is_hash = admit_tiers(cx, self, embedder, None)?;
        super::query::reject_unbound_exclusions(cx, text)?;
        let budget = candidate_budget(k)?;
        if k == 0 {
            return Ok(Vec::new());
        }
        let (fast, batch) = join_sources(
            cx,
            self.search_text(cx, embedder, text, budget, None),
            checked_lexical(cx, lexical, text, budget),
        )
        .await?;
        finish(
            cx,
            lexical,
            &batch,
            &fast,
            &[],
            QueryPolicy::default().fusion(k, is_hash, false),
        )
        .await
    }

    /// Retrieve one sharded fast tier with retained traversal on the caller pool.
    ///
    /// The query is embedded once using the admitted first owner, then the bound
    /// embedding moves through the complete shard-set worker and global winner heap.
    /// Lexical scoring/hydration keep the original pinned reader.
    /// An all-empty or fully tombstoned vector tier starts no inference or
    /// traversal; its admitted absence of candidates still allows lexical hits.
    ///
    /// # Errors
    ///
    /// Propagates the ordinary sharded hybrid errors plus blocking-pool admission failure.
    /// Exclusions have the same immutable-cohort requirement as
    /// [`Self::search_hybrid_text`].
    pub async fn search_hybrid_text_with_pool(
        &self,
        cx: &Cx,
        embedder: &dyn Embedder,
        lexical: &dyn LexicalRead,
        text: &str,
        k: usize,
        pool: BlockingPoolHandle,
    ) -> SearchResult<Vec<NativeShardedResult>> {
        let is_hash = admit_tiers(cx, self, embedder, None)?;
        super::query::reject_unbound_exclusions(cx, text)?;
        let budget = candidate_budget(k)?;
        if k == 0 {
            return Ok(Vec::new());
        }
        if self.live_count() == 0 {
            // Match the synchronous and progressive paths: the retained owners
            // already prove there is no vector work. Calling the provider here
            // would let unavailable inference suppress valid lexical results.
            let batch = checked_lexical(cx, lexical, text, budget).await?;
            return finish(
                cx,
                lexical,
                &batch,
                &[],
                &[],
                QueryPolicy::default().fusion(k, is_hash, false),
            )
            .await;
        }
        let owner = self.shard(0).ok_or_else(|| {
            invalid(
                "shards.inventory",
                "empty",
                "missing admitted fast identity",
            )
        })?;
        let (query, batch) = join_sources(
            cx,
            owner.embed_query(cx, embedder, text),
            checked_lexical(cx, lexical, text, budget),
        )
        .await?;
        let fast = self.search_with_pool(cx, query, budget, None, pool).await?;
        finish(
            cx,
            lexical,
            &batch,
            &fast,
            &[],
            QueryPolicy::default().fusion(k, is_hash, false),
        )
        .await
    }

    /// Search this shard set as the primary quality tier, without a fast tier.
    ///
    /// # Errors
    ///
    /// Has the same error surface as [`Self::search_hybrid_text`].
    pub async fn search_hybrid_quality_text(
        &self,
        cx: &Cx,
        embedder: &dyn Embedder,
        lexical: &dyn LexicalRead,
        text: &str,
        k: usize,
    ) -> SearchResult<Vec<NativeShardedResult>> {
        let mut results = self
            .search_hybrid_text(cx, embedder, lexical, text, k)
            .await?;
        for hit in &mut results {
            checkpoint(cx, "native_ann.shards.quality_result")?;
            hit.quality_row = hit.fast_row.take();
            hit.result.quality_score = hit.result.fast_score.take();
            if hit.result.source == ScoreSource::SemanticFast {
                hit.result.source = ScoreSource::SemanticQuality;
            }
        }
        Ok(results)
    }

    /// Quality-primary sharded hybrid retrieval on the caller-owned pool.
    ///
    /// # Errors
    ///
    /// Has the same error surface as [`Self::search_hybrid_text_with_pool`].
    pub async fn search_hybrid_quality_text_with_pool(
        &self,
        cx: &Cx,
        embedder: &dyn Embedder,
        lexical: &dyn LexicalRead,
        text: &str,
        k: usize,
        pool: BlockingPoolHandle,
    ) -> SearchResult<Vec<NativeShardedResult>> {
        let mut results = self
            .search_hybrid_text_with_pool(cx, embedder, lexical, text, k, pool)
            .await?;
        for hit in &mut results {
            checkpoint(cx, "native_ann.shards.quality_pool_result")?;
            hit.quality_row = hit.fast_row.take();
            hit.result.quality_score = hit.result.fast_score.take();
            if hit.result.source == ScoreSource::SemanticFast {
                hit.result.source = ScoreSource::SemanticQuality;
            }
        }
        Ok(results)
    }

    /// Independently search both shard sets and fuse the union with lexical ranks.
    ///
    /// Fast and quality may have different shard counts, partition boundaries,
    /// dimensions and partial membership. Their complete artifact generation
    /// and canonical document-ID contracts must agree. A quality winner may be
    /// absent from every fast candidate shard. Each tier embeds only once.
    /// Candidates below the other tier's retrieval cutoff receive exact evidence
    /// from its retained shards before the 0.7/0.3 normalized union blend and
    /// lexical RRF. Missing or tombstoned rows keep truthful partial coverage.
    ///
    /// # Errors
    ///
    /// Rejects tier generation/identity disagreement before inference. All
    /// provider, shard, lexical, hydration and cancellation errors propagate.
    /// Exclusions require an immutable source cohort, as for
    /// [`Self::search_hybrid_text`].
    pub async fn search_hybrid_refined_text(
        &self,
        cx: &Cx,
        fast_embedder: &dyn Embedder,
        quality: (&Self, &dyn Embedder),
        lexical: &dyn LexicalRead,
        text: &str,
        k: usize,
    ) -> SearchResult<Vec<NativeShardedResult>> {
        let is_hash = admit_tiers(cx, self, fast_embedder, Some(quality))?;
        super::query::reject_unbound_exclusions(cx, text)?;
        let budget = candidate_budget(k)?;
        if k == 0 {
            return Ok(Vec::new());
        }
        let (mut fast, (mut quality_hits, batch)) = join_sources(
            cx,
            self.retrieve_candidates(cx, fast_embedder, text, budget, None, None, |_| true),
            join_sources(
                cx,
                quality
                    .0
                    .retrieve_candidates(cx, quality.1, text, budget, None, None, |_| true),
                checked_lexical(cx, lexical, text, budget),
            ),
        )
        .await?;
        let (fast_supplement, quality_supplement) = join_sources(
            cx,
            self.supplement_candidates(cx, &fast, &quality_hits.hits, None),
            quality
                .0
                .supplement_candidates(cx, &quality_hits, &fast.hits, None),
        )
        .await?;
        fast.hits.extend(fast_supplement);
        quality_hits.hits.extend(quality_supplement);
        finish(
            cx,
            lexical,
            &batch,
            &fast.hits,
            &quality_hits.hits,
            QueryPolicy::default().fusion(k, is_hash, true),
        )
        .await
    }

    /// Independently retrieve both complete shard inventories on the caller pool.
    ///
    /// Fast and quality inference remain independent and each runs once. Their
    /// retained traversals may occupy separate workers, but every shard remains
    /// required and the existing global merge/fusion/hydration path is unchanged.
    ///
    /// # Errors
    ///
    /// Propagates tier admission, inference, blocking-pool, shard, lexical, and hydration errors.
    /// Exclusions require an immutable source cohort, as for
    /// [`Self::search_hybrid_text`].
    pub async fn search_hybrid_refined_text_with_pool(
        &self,
        cx: &Cx,
        fast_embedder: &dyn Embedder,
        quality: (&Self, &dyn Embedder),
        lexical: &dyn LexicalRead,
        text: &str,
        k: usize,
        pool: BlockingPoolHandle,
    ) -> SearchResult<Vec<NativeShardedResult>> {
        let is_hash = admit_tiers(cx, self, fast_embedder, Some(quality))?;
        super::query::reject_unbound_exclusions(cx, text)?;
        let budget = candidate_budget(k)?;
        if k == 0 {
            return Ok(Vec::new());
        }
        let (mut fast, (mut quality_hits, batch)) = join_sources(
            cx,
            self.retrieve_candidates(
                cx,
                fast_embedder,
                text,
                budget,
                None,
                Some((self.clone(), pool.clone())),
                |_| true,
            ),
            join_sources(
                cx,
                quality.0.retrieve_candidates(
                    cx,
                    quality.1,
                    text,
                    budget,
                    None,
                    Some((quality.0.clone(), pool.clone())),
                    |_| true,
                ),
                checked_lexical(cx, lexical, text, budget),
            ),
        )
        .await?;
        let (fast_supplement, quality_supplement) = join_sources(
            cx,
            self.supplement_candidates(
                cx,
                &fast,
                &quality_hits.hits,
                Some((self.clone(), pool.clone())),
            ),
            quality.0.supplement_candidates(
                cx,
                &quality_hits,
                &fast.hits,
                Some((quality.0.clone(), pool)),
            ),
        )
        .await?;
        fast.hits.extend(fast_supplement);
        quality_hits.hits.extend(quality_supplement);
        finish(
            cx,
            lexical,
            &batch,
            &fast.hits,
            &quality_hits.hits,
            QueryPolicy::default().fusion(k, is_hash, true),
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn retrieve_candidates<F>(
        &self,
        cx: &Cx,
        embedder: &dyn Embedder,
        text: &str,
        k: usize,
        ef: Option<usize>,
        worker: Option<(Self, BlockingPoolHandle)>,
        accept: F,
    ) -> SearchResult<RetainedCandidates<NativeShardHit>>
    where
        F: Fn(&str) -> bool + Send + 'static,
    {
        checkpoint(cx, "native_ann.shards.candidate_retrieval")?;
        let first = self.shard(0).ok_or_else(|| {
            invalid(
                "shards.inventory",
                "empty",
                "missing admitted shard identity",
            )
        })?;
        first.admit_embedder(cx, embedder)?;
        if let Some((_, pool)) = &worker {
            NativeWorker::QUERY.require_pool(cx, pool)?;
        }
        if k == 0 || self.live_count() == 0 {
            return Ok(RetainedCandidates {
                query: None,
                hits: Vec::new(),
            });
        }
        let query = Box::new(first.embed_query(cx, embedder, text).await?);
        let hits = match worker {
            Some((owner, pool)) => {
                owner
                    .search_filtered_with_pool(cx, query.as_ref().clone(), k, ef, pool, accept)
                    .await?
            }
            None => self.search_filtered(cx, query.as_ref(), k, ef, accept)?,
        };
        Ok(RetainedCandidates {
            query: Some(query),
            hits,
        })
    }

    async fn supplement_candidates(
        &self,
        cx: &Cx,
        observed: &RetainedCandidates<NativeShardHit>,
        candidates: &[NativeShardHit],
        worker: Option<(Self, BlockingPoolHandle)>,
    ) -> SearchResult<Vec<NativeShardHit>> {
        let Some(query) = observed.query.as_deref() else {
            checkpoint(cx, "native_ann.shards.candidate_evidence.empty")?;
            return Ok(Vec::new());
        };
        let missing = missing_ids(
            observed.hits.iter().map(|hit| &hit.doc_id),
            candidates.iter().map(|hit| &hit.doc_id),
        );
        match worker {
            Some((owner, pool)) => {
                NativeWorker::QUERY.require_pool(cx, &pool)?;
                if missing.is_empty() {
                    return owner.score_documents(cx, query, &missing);
                }
                let query = query.clone();
                NativeWorker::QUERY
                    .run(cx, pool, move |request| {
                        owner.score_documents(request, &query, &missing)
                    })
                    .await
            }
            None => self.score_documents(cx, query, &missing),
        }
    }

    fn score_documents(
        &self,
        cx: &Cx,
        query: &BoundQueryEmbedding,
        document_ids: &[DocId],
    ) -> SearchResult<Vec<NativeShardHit>> {
        checkpoint(cx, "native_ann.shards.candidate_evidence.admission")?;
        self.shard(0)
            .ok_or_else(|| {
                invalid(
                    "shards.inventory",
                    "empty",
                    "missing admitted shard identity",
                )
            })?
            .admit_identity(query.identity())?;
        // The admitted set has disjoint physical IDs, including tombstones.
        // Each owner's indexed lookup is exact and keeps its own row coordinate.
        let mut hits = Vec::with_capacity(document_ids.len());
        for shard in 0..self.shard_count() {
            checkpoint(cx, "native_ann.shards.candidate_evidence")?;
            let owner = self.shard(shard).ok_or_else(|| {
                invalid("shards.inventory", "missing", "retained shard disappeared")
            })?;
            hits.extend(
                owner
                    .score_documents(cx, query, document_ids)?
                    .into_iter()
                    .map(|hit| NativeShardHit {
                        doc_id: hit.doc_id,
                        score: hit.score,
                        row: NativeShardRow {
                            shard,
                            physical_row: hit.index,
                        },
                    }),
            );
        }
        checkpoint(cx, "native_ann.shards.candidate_evidence.complete")?;
        Ok(hits)
    }

    /// Prepare lazy fast-then-quality retrieval without starting provider work.
    ///
    /// The first phase retains global fast candidates and the lexical scoring
    /// snapshot. Only a second requested phase embeds and searches quality.
    /// Dropping a polled pending phase finishes the stream and drops its work;
    /// dropping an unpolled future does not consume a phase. No tasks are spawned.
    /// Attach [`NativeShardedProgressiveSearch::with_reranker`] before the first
    /// phase to add lazy cross-encoder ordering of a larger candidate window.
    /// Exclusion queries fail on the first phase unless this stream belongs to
    /// a built/reopened immutable source cohort. A generic lexical reader
    /// cannot bind the exclusion census and candidate batch to one population.
    ///
    /// # Errors
    ///
    /// Refuses tier admission or candidate-budget overflow, including on noops.
    pub fn search_hybrid_progressive<'a>(
        &'a self,
        cx: &'a Cx,
        fast_embedder: &'a dyn Embedder,
        quality: Option<(&'a Self, &'a dyn Embedder)>,
        lexical: &'a dyn LexicalRead,
        text: &'a str,
        k: usize,
    ) -> SearchResult<NativeShardedProgressiveSearch<'a>> {
        admit_tiers(cx, self, fast_embedder, quality)?;
        Ok(NativeShardedProgressiveSearch {
            fast: self,
            fast_owner: None,
            cx,
            fast_embedder,
            quality,
            primary_quality: false,
            quality_owner: None,
            pool: None,
            lexical,
            text,
            immutable_query: None,
            k,
            budget: candidate_budget(k)?,
            policy: QueryPolicy::default(),
            reranker: None,
            allowed_documents: None,
            state: State::Initial,
        })
    }

    /// Prepare progressive sharded retrieval with owned admitted inventories for
    /// caller-pool traversal. Every partition owner is retained by the cloned
    /// shard set; no file or model is reopened.
    ///
    /// # Errors
    ///
    /// Has the same admission and candidate-budget error surface as [`Self::search_hybrid_progressive`].
    pub fn search_hybrid_progressive_with_pool<'a>(
        &'a self,
        cx: &'a Cx,
        fast_embedder: &'a dyn Embedder,
        quality: Option<(&'a Self, &'a dyn Embedder)>,
        lexical: &'a dyn LexicalRead,
        text: &'a str,
        k: usize,
        pool: BlockingPoolHandle,
    ) -> SearchResult<NativeShardedProgressiveSearch<'a>> {
        admit_tiers(cx, self, fast_embedder, quality)?;
        Ok(NativeShardedProgressiveSearch {
            fast: self,
            fast_owner: Some(self.clone()),
            cx,
            fast_embedder,
            quality,
            primary_quality: false,
            quality_owner: quality.map(|(shards, _)| shards.clone()),
            pool: Some(pool),
            lexical,
            text,
            immutable_query: None,
            k,
            budget: candidate_budget(k)?,
            policy: QueryPolicy::default(),
            reranker: None,
            allowed_documents: None,
            state: State::Initial,
        })
    }
}

struct Pending {
    fast: RetainedCandidates<NativeShardHit>,
    batch: LexicalCandidateBatch,
    initial: Vec<NativeShardedResult>,
}
struct PendingRerank {
    results: Vec<NativeShardedResult>,
    candidates: NativePhaseCandidates,
    // The scoring pin outlives text resolution and the model's pending future.
    _batch: LexicalCandidateBatch,
}
enum State {
    Initial,
    Refine(Pending),
    Rerank(PendingRerank),
    Done,
}

/// Caller-driven progressive search holding the original shard and lexical pins.
///
/// Cancellation is a terminal error, not successful degradation. Other quality
/// failures carry unchanged initial results. Graph work is synchronous on the
/// polling executor; this type provides no hidden timeout or worker runtime.
pub struct NativeShardedProgressiveSearch<'a> {
    fast: &'a NativeShardSet,
    fast_owner: Option<NativeShardSet>,
    cx: &'a Cx,
    fast_embedder: &'a dyn Embedder,
    quality: Option<(&'a NativeShardSet, &'a dyn Embedder)>,
    primary_quality: bool,
    quality_owner: Option<NativeShardSet>,
    pool: Option<BlockingPoolHandle>,
    lexical: &'a dyn LexicalRead,
    text: &'a str,
    immutable_query: Option<ImmutableTextQuery>,
    k: usize,
    budget: usize,
    policy: QueryPolicy,
    reranker: Option<RerankRequest<'a>>,
    allowed_documents: Option<std::sync::Arc<BTreeSet<String>>>,
    state: State,
}

impl<'a> NativeShardedProgressiveSearch<'a> {
    #[cfg(feature = "quill")]
    pub(in crate::native_ann) fn with_quality_primary(mut self) -> Self {
        debug_assert!(self.quality.is_none());
        self.primary_quality = true;
        self
    }

    #[cfg(feature = "quill")]
    pub(in crate::native_ann) async fn collect(mut self) -> SearchResult<Vec<NativeShardedResult>> {
        let mut page = Vec::new();
        while let Some(phase) = self.next_phase().await? {
            page = match phase {
                NativeShardedSearchPhase::Initial { results, .. }
                | NativeShardedSearchPhase::Refined { results, .. }
                | NativeShardedSearchPhase::Reranked { results, .. } => results,
                NativeShardedSearchPhase::RefinementFailed { error, .. }
                | NativeShardedSearchPhase::RerankFailed { error, .. } => return Err(error),
            };
        }
        Ok(page)
    }

    #[cfg(feature = "quill")]
    pub(in crate::native_ann) async fn collect_quality(
        self,
    ) -> SearchResult<Vec<NativeShardedResult>> {
        let cx = self.cx;
        let mut results = self.collect().await?;
        for hit in &mut results {
            checkpoint(cx, "native_ann.shards.quality_result")?;
            hit.quality_row = hit.fast_row.take();
            hit.result.quality_score = hit.result.fast_score.take();
            if hit.result.source == ScoreSource::SemanticFast {
                hit.result.source = ScoreSource::SemanticQuality;
            }
        }
        Ok(results)
    }

    #[cfg(feature = "quill")]
    pub(in crate::native_ann) fn with_immutable_query(mut self) -> Self {
        self.immutable_query = ImmutableTextQuery::new(self.lexical, self.text);
        self
    }

    fn semantic_text(&self) -> &str {
        self.immutable_query
            .as_ref()
            .map_or(self.text, |query| query.semantic.as_str())
    }

    async fn lexical_candidates(&self) -> SearchResult<LexicalCandidateBatch> {
        match &self.immutable_query {
            Some(query) => query.candidates(self.cx, self.lexical, self.budget).await,
            None => checked_lexical(self.cx, self.lexical, self.text, self.budget).await,
        }
    }

    fn exclusion_only(&self) -> bool {
        self.immutable_query
            .as_ref()
            .is_some_and(|query| query.semantic.trim().is_empty())
    }

    // Only a complete source-scoped owner supplies this frozen membership and
    // its equally scoped immutable lexical adapter. Public raw readers cannot
    // attach a vector-only filter and silently leave the keyword lane unscoped.
    #[cfg(feature = "quill")]
    pub(crate) fn with_allowed_documents(self, allowed: &BTreeSet<String>) -> SearchResult<Self> {
        self.with_allowed_documents_arc(std::sync::Arc::new(allowed.clone()))
    }

    #[cfg(feature = "quill")]
    pub(crate) fn with_allowed_documents_arc(
        mut self,
        allowed: std::sync::Arc<BTreeSet<String>>,
    ) -> SearchResult<Self> {
        checkpoint(self.cx, "native_ann.shards.scope_configuration")?;
        if !matches!(self.state, State::Initial) {
            return Err(invalid(
                "shards.scope.configuration",
                "started",
                "freeze source membership before requesting any phase",
            ));
        }
        self.allowed_documents = Some(allowed);
        Ok(self.with_immutable_query())
    }

    fn owned_shards(&self, shards: &NativeShardSet) -> Option<NativeShardSet> {
        if std::ptr::eq(shards, self.fast) {
            return self.fast_owner.clone();
        }
        self.quality
            .filter(|(quality, _)| std::ptr::eq(*quality, shards))
            .and_then(|_| self.quality_owner.clone())
    }

    async fn vector_candidates(
        &self,
        shards: &NativeShardSet,
        embedder: &dyn Embedder,
        ef: Option<usize>,
    ) -> SearchResult<RetainedCandidates<NativeShardHit>> {
        if self.exclusion_only() {
            return Ok(RetainedCandidates {
                query: None,
                hits: Vec::new(),
            });
        }
        let allowed = self.allowed_documents.clone();
        let excluded = self
            .immutable_query
            .as_ref()
            .map(|query| std::sync::Arc::clone(&query.excluded))
            .filter(|ids| !ids.is_empty());
        let budget = allowed
            .as_ref()
            .map_or(self.budget, |ids| self.budget.min(ids.len()));
        shards
            .retrieve_candidates(
                self.cx,
                embedder,
                self.semantic_text(),
                budget,
                ef,
                self.owned_shards(shards).zip(self.pool.clone()),
                move |id| {
                    allowed.as_ref().is_none_or(|ids| ids.contains(id))
                        && excluded.as_ref().is_none_or(|ids| !ids.contains(id))
                },
            )
            .await
    }

    /// Add one lazy cross-encoder stage over the globally fused candidate window.
    ///
    /// The model runs once across the tier, not once per partition. `top_k`
    /// bounds its input window independently of the displayed page; retrieval
    /// requests `multiplier * max(k, top_k)` candidates per tier (default three).
    /// Setting the multiplier before or after the reranker has the same effect.
    /// This may change
    /// initial fusion relative to a smaller unreranked request. Final ordering
    /// moves the complete result envelope, keeping metadata and both row
    /// coordinates attached to their document. `result.index` stays `None`.
    ///
    /// Only requesting the final phase calls `text_fn` or the reranker. Capture
    /// the consumer's immutable source snapshot in `text_fn`: the lexical pin
    /// is retained, but an arbitrary closure's text provenance cannot be proven
    /// by this API. Missing text skips that candidate; no text returns no final
    /// phase. Failed quality refinement still permits reranking the valid
    /// initial pool. Cancellation or dropping a pending stage never retries it.
    ///
    /// The separate `rerank_score` carries the new ordering signal; original
    /// retrieval scores and explanations stay unchanged. No source is reopened,
    /// model substituted, or runtime created. This is not composite authority.
    ///
    /// # Errors
    ///
    /// Refuses zero/overflowing windows, cancellation, or configuration after
    /// any phase started. Model availability is checked when reranking is requested.
    pub fn with_reranker(
        mut self,
        reranker: &'a dyn Reranker,
        text_fn: &'a (dyn Fn(&str) -> Option<String> + Send + Sync),
        top_k: usize,
    ) -> SearchResult<Self> {
        checkpoint(self.cx, "native_ann.shards.rerank_configuration")?;
        if !matches!(self.state, State::Initial) || top_k == 0 {
            return Err(invalid(
                "shards.rerank.configuration",
                "started-or-empty-window",
                "attach a positive rerank window before requesting any phase",
            ));
        }
        self.budget = self.policy.budget(self.k.max(top_k))?;
        self.reranker = Some(RerankRequest {
            reranker: Some(reranker),
            text: RerankTextSource::Callback(text_fn),
            limit: top_k,
        });
        Ok(self)
    }

    /// Whether the final phase completed, failed, or was abandoned while pending.
    #[must_use]
    pub const fn is_finished(&self) -> bool {
        matches!(self.state, State::Done)
    }

    /// Execute one requested phase without restarting completed or abandoned work.
    ///
    /// # Errors
    ///
    /// Initial failures and all cancellations are errors. Other refinement
    /// failures become an explicit phase carrying the unchanged initial results.
    /// Optional reranking follows quality success or non-cancellation failure;
    /// a rerank failure carries the unchanged last displayed page.
    pub async fn next_phase(&mut self) -> SearchResult<Option<NativeShardedSearchPhase>> {
        match std::mem::replace(&mut self.state, State::Done) {
            State::Done => Ok(None),
            State::Initial => self.initial().await.map(Some),
            State::Refine(pending) => match self.refine(&pending).await {
                Ok((results, candidates)) => {
                    let results = self.finish_retrieval(results, candidates, pending.batch);
                    Ok(Some(NativeShardedSearchPhase::Refined {
                        results,
                        candidates,
                    }))
                }
                Err(error) => {
                    checkpoint(self.cx, "native_ann.shards.refinement_failure")?;
                    if matches!(error, SearchError::Cancelled { .. }) {
                        return Err(error);
                    }
                    let candidates = NativePhaseCandidates {
                        fast: pending.fast.hits.len(),
                        quality: 0,
                        lexical: pending.batch.results().len(),
                    };
                    let initial_results =
                        self.finish_retrieval(pending.initial, candidates, pending.batch);
                    Ok(Some(NativeShardedSearchPhase::RefinementFailed {
                        initial_results,
                        error,
                    }))
                }
            },
            State::Rerank(pending) => self.rerank(pending).await,
        }
    }

    async fn initial(&mut self) -> SearchResult<NativeShardedSearchPhase> {
        let is_hash = admit_tiers(self.cx, self.fast, self.fast_embedder, self.quality)?;
        if self.immutable_query.is_none() {
            super::query::reject_unbound_exclusions(self.cx, self.text)?;
        }
        if self.k == 0
            || self
                .allowed_documents
                .as_ref()
                .is_some_and(|allowed| allowed.is_empty())
        {
            return Ok(NativeShardedSearchPhase::Initial {
                results: Vec::new(),
                candidates: NativePhaseCandidates::default(),
            });
        }
        if let Some(query) = &mut self.immutable_query {
            query.prepare(self.cx, self.lexical).await?;
        }
        let (fast, batch) = join_sources(
            self.cx,
            self.vector_candidates(
                self.fast,
                self.fast_embedder,
                if self.primary_quality {
                    self.policy.quality_ef
                } else {
                    self.policy.fast_ef
                },
            ),
            self.lexical_candidates(),
        )
        .await?;
        if let Some(allowed) = self.allowed_documents.as_ref() {
            for result in batch.results() {
                checkpoint(self.cx, "native_ann.shards.lexical_scope")?;
                if !allowed.contains(result.doc_id.as_str()) {
                    return Err(invalid(
                        "shards.scope.lexical",
                        "excluded",
                        "lexical and vector candidates must share the frozen source scope",
                    ));
                }
            }
        }
        let candidates = NativePhaseCandidates {
            fast: if self.primary_quality {
                0
            } else {
                fast.hits.len()
            },
            quality: if self.primary_quality {
                fast.hits.len()
            } else {
                0
            },
            lexical: batch.results().len(),
        };
        let mut results = finish(
            self.cx,
            self.lexical,
            &batch,
            &fast.hits,
            &[],
            self.policy.fusion(self.result_window(), is_hash, false),
        )
        .await?;
        if self.primary_quality {
            for hit in &mut results {
                checkpoint(self.cx, "native_ann.shards.primary_quality_result")?;
                hit.quality_row = hit.fast_row.take();
                hit.result.quality_score = hit.result.fast_score.take();
                if hit.result.source == ScoreSource::SemanticFast {
                    hit.result.source = ScoreSource::SemanticQuality;
                }
            }
        }
        checkpoint(self.cx, "native_ann.shards.initial_complete")?;
        if self.quality.is_some() {
            self.state = State::Refine(Pending {
                fast,
                batch,
                initial: results.clone(),
            });
            results.truncate(self.k);
        } else {
            results = self.finish_retrieval(results, candidates, batch);
        }
        Ok(NativeShardedSearchPhase::Initial {
            results,
            candidates,
        })
    }

    async fn refine(
        &self,
        pending: &Pending,
    ) -> SearchResult<(Vec<NativeShardedResult>, NativePhaseCandidates)> {
        let is_hash = admit_tiers(self.cx, self.fast, self.fast_embedder, self.quality)?;
        let (quality, embedder) = self.quality.ok_or_else(|| {
            invalid(
                "shards.quality",
                "missing",
                "refinement requires its admitted quality tier",
            )
        })?;
        let mut quality_hits = self
            .vector_candidates(quality, embedder, self.policy.quality_ef)
            .await?;
        let candidates = NativePhaseCandidates {
            fast: pending.fast.hits.len(),
            quality: quality_hits.hits.len(),
            lexical: pending.batch.results().len(),
        };
        let (fast_supplement, quality_supplement) = join_sources(
            self.cx,
            self.fast.supplement_candidates(
                self.cx,
                &pending.fast,
                &quality_hits.hits,
                self.owned_shards(self.fast).zip(self.pool.clone()),
            ),
            quality.supplement_candidates(
                self.cx,
                &quality_hits,
                &pending.fast.hits,
                self.owned_shards(quality).zip(self.pool.clone()),
            ),
        )
        .await?;
        let mut fast_hits = pending.fast.hits.clone();
        fast_hits.extend(fast_supplement);
        quality_hits.hits.extend(quality_supplement);
        let results = finish(
            self.cx,
            self.lexical,
            &pending.batch,
            &fast_hits,
            &quality_hits.hits,
            self.policy.fusion(self.result_window(), is_hash, true),
        )
        .await?;
        checkpoint(self.cx, "native_ann.shards.refined_complete")?;
        Ok((results, candidates))
    }

    fn result_window(&self) -> usize {
        self.reranker
            .map_or(self.k, |request| self.k.max(request.limit))
    }

    fn finish_retrieval(
        &mut self,
        mut results: Vec<NativeShardedResult>,
        candidates: NativePhaseCandidates,
        batch: LexicalCandidateBatch,
    ) -> Vec<NativeShardedResult> {
        if self.reranker.is_some() && !results.is_empty() && !self.exclusion_only() {
            let displayed = results.iter().take(self.k).cloned().collect();
            self.state = State::Rerank(PendingRerank {
                results,
                candidates,
                _batch: batch,
            });
            displayed
        } else {
            results.truncate(self.k);
            results
        }
    }

    async fn rerank(
        &self,
        pending: PendingRerank,
    ) -> SearchResult<Option<NativeShardedSearchPhase>> {
        let request = self.reranker.as_ref().ok_or_else(|| {
            invalid(
                "shards.rerank.configuration",
                "missing",
                "a queued rerank must retain its provider",
            )
        })?;
        match request
            .plan(
                self.cx,
                self.semantic_text(),
                pending.results.iter().map(|hit| &hit.result),
            )
            .await
        {
            Ok(Some(plan)) => {
                let evaluated = plan.evaluated;
                // Apply the admitted permutation to the WHOLE envelope. A rank
                // supplied by the model cannot be used as a shard/physical row.
                let mut results = plan.apply(pending.results, |hit| &mut hit.result);
                results.truncate(self.k);
                checkpoint(self.cx, "native_ann.shards.rerank_complete")?;
                Ok(Some(NativeShardedSearchPhase::Reranked {
                    results,
                    candidates: pending.candidates,
                    evaluated,
                }))
            }
            Ok(None) => Ok(None),
            Err(error) => {
                checkpoint(self.cx, "native_ann.shards.rerank_failure")?;
                if matches!(error, SearchError::Cancelled { .. }) {
                    return Err(error);
                }
                let mut previous_results = pending.results;
                previous_results.truncate(self.k);
                Ok(Some(NativeShardedSearchPhase::RerankFailed {
                    previous_results,
                    error,
                }))
            }
        }
    }
}

fn candidate_budget(k: usize) -> SearchResult<usize> {
    k.checked_mul(3).ok_or_else(|| {
        invalid(
            "shards.candidate_budget",
            "overflow",
            "three times the result count must fit usize",
        )
    })
}

fn admit_tiers(
    cx: &Cx,
    fast: &NativeShardSet,
    fast_embedder: &dyn Embedder,
    quality: Option<(&NativeShardSet, &dyn Embedder)>,
) -> SearchResult<bool> {
    checkpoint(cx, "native_ann.shards.tiers")?;
    let first = fast.shard(0).ok_or_else(|| {
        invalid(
            "shards.inventory",
            "empty",
            "missing admitted fast identity",
        )
    })?;
    if let Some((quality, embedder)) = quality {
        let quality = quality.shard(0).ok_or_else(|| {
            invalid(
                "shards.inventory",
                "empty",
                "missing admitted quality identity",
            )
        })?;
        // Each immutable set already joined every partition to its first owner.
        // Reuse the existing cross-tier generation/input/kind admission exactly.
        return admit_pair(cx, first, fast_embedder, (quality, embedder));
    }
    let identity = first.admit_embedder(cx, fast_embedder)?;
    Ok(matches!(
        identity.space.kind,
        EmbeddingSpaceKindV1::HashControl
    ))
}

async fn finish(
    cx: &Cx,
    lexical: &dyn LexicalRead,
    batch: &LexicalCandidateBatch,
    fast: &[NativeShardHit],
    quality: &[NativeShardHit],
    fusion: ShardFusion<'_>,
) -> SearchResult<Vec<NativeShardedResult>> {
    checkpoint(cx, "native_ann.shards.fusion")?;
    let fast_vectors = ranking_vectors(fast);
    let vectors = if let Some(weight) = fusion.quality_weight {
        blend_two_tier(&fast_vectors, &ranking_vectors(quality), weight)
    } else {
        fast_vectors
    };
    let mut fused = rrf_fuse_for_vector_lane(
        batch.results(),
        &vectors,
        fusion.k,
        0,
        fusion.rrf,
        fusion.is_hash,
    );
    // The ranking kernels use u32 indices but do not interpret them. Erase
    // their local-row placeholders BEFORE any metadata backend sees winners.
    for hit in &mut fused {
        hit.semantic_index = None;
    }
    let winners = hydrate_winners(cx, lexical, fused, batch).await?;
    let fast: BTreeMap<_, _> = fast.iter().map(|hit| (hit.doc_id.as_str(), hit)).collect();
    let quality: BTreeMap<_, _> = quality
        .iter()
        .map(|hit| (hit.doc_id.as_str(), hit))
        .collect();
    let mut results = Vec::with_capacity(winners.len());
    for mut result in winners {
        checkpoint(cx, "native_ann.shards.winner")?;
        let fast = fast.get(result.doc_id.as_str());
        let quality = quality.get(result.doc_id.as_str());
        result.index = None;
        result.fast_score = if fusion.is_hash {
            None
        } else {
            fast.map(|hit| hit.score)
        };
        result.quality_score = if fusion.is_hash {
            None
        } else {
            quality.map(|hit| hit.score)
        };
        if result.lexical_score.is_none() && !fusion.is_hash && quality.is_some() {
            result.source = ScoreSource::SemanticQuality;
        }
        results.push(NativeShardedResult {
            fast_row: fast.map(|hit| hit.row),
            quality_row: quality.map(|hit| hit.row),
            result,
        });
    }
    checkpoint(cx, "native_ann.shards.hydrated")?;
    Ok(results)
}

fn ranking_vectors(hits: &[NativeShardHit]) -> Vec<VectorHit> {
    hits.iter()
        .map(|hit| VectorHit {
            doc_id: hit.doc_id.clone(),
            score: hit.score,
            index: hit.row.physical_row,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    mod tuning;

    use super::*;
    use std::future::Future;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::task::{Context, Poll, Waker};

    use crate::native_ann::NativeAnnIndex;
    use frankensearch_core::LexicalHydrationContext;
    use frankensearch_core::generation::{
        ArtifactGenerationIdentityV1, EmbeddingArtifactIdentityV1, EmbeddingIdentityBundleV1,
        QuantizationFormat,
    };
    use frankensearch_core::traits::{IdentityBoundEmbedding, ModelCategory, SearchFuture};
    use frankensearch_index::native_hnsw::HnswParams;
    use frankensearch_index::{FsviV2IdentityBinding, ValidatedFsviBytes, VectorIndex};

    #[derive(Clone, Copy)]
    enum Reply {
        Ready,
        Pending,
        Cancelled,
        Foreign,
        Failed,
    }
    struct Provider {
        identity: EmbeddingIdentityBundleV1,
        values: Vec<f32>,
        calls: AtomicUsize,
        drops: AtomicUsize,
        reply: Reply,
    }
    impl Provider {
        fn new(name: &str, dimension: usize, semantic: bool) -> Self {
            let mut identity = EmbeddingIdentityBundleV1::explicit_test_model(
                name,
                u32::try_from(dimension).unwrap(),
            );
            if semantic {
                // Synthetic semantic-shaped fixture; not evidence of learned retrieval quality.
                identity.space.kind = EmbeddingSpaceKindV1::Semantic;
                identity.space.hash_control = None;
                identity.space.artifact_manifest_fingerprint = "a".repeat(64);
                identity.space.artifacts = vec![EmbeddingArtifactIdentityV1 {
                    role: "weights".to_owned(),
                    sha256: "b".repeat(64),
                    size: 1,
                }];
                identity.producer.space_fingerprint = identity.space.fingerprint();
            }
            identity.validate().unwrap();
            let mut values = vec![0.0; dimension];
            values[0] = 1.0;
            Self {
                identity,
                values,
                calls: AtomicUsize::new(0),
                drops: AtomicUsize::new(0),
                reply: Reply::Ready,
            }
        }
    }
    struct DropCount<'a>(&'a AtomicUsize);
    impl Drop for DropCount<'_> {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }
    impl Embedder for Provider {
        fn embed<'a>(&'a self, _cx: &'a Cx, _text: &'a str) -> SearchFuture<'a, Vec<f32>> {
            Box::pin(async move { Ok(self.values.clone()) })
        }
        fn embed_bound<'a>(
            &'a self,
            _cx: &'a Cx,
            _text: &'a str,
        ) -> SearchFuture<'a, IdentityBoundEmbedding> {
            Box::pin(async move {
                self.calls.fetch_add(1, Ordering::SeqCst);
                let _guard = DropCount(&self.drops);
                let mut identity = self.identity.clone();
                match self.reply {
                    Reply::Ready => {}
                    Reply::Pending => return std::future::pending().await,
                    Reply::Cancelled => {
                        return Err(SearchError::Cancelled {
                            phase: "test.sharded_provider".to_owned(),
                            reason: "cancelled".to_owned(),
                        });
                    }
                    Reply::Failed => {
                        return Err(invalid(
                            "test.sharded_provider",
                            "failed",
                            "provider failed",
                        ));
                    }
                    Reply::Foreign => identity.producer.backend = "foreign-response".to_owned(),
                }
                Ok(IdentityBoundEmbedding {
                    values: self.values.clone(),
                    identity,
                })
            })
        }
        fn identity(&self) -> SearchResult<&EmbeddingIdentityBundleV1> {
            Ok(&self.identity)
        }
        fn id(&self) -> &str {
            &self.identity.space.logical_model_id
        }
        fn model_name(&self) -> &str {
            self.id()
        }
        fn dimension(&self) -> usize {
            self.values.len()
        }
        fn is_ready(&self) -> bool {
            true
        }
        fn is_semantic(&self) -> bool {
            matches!(self.identity.space.kind, EmbeddingSpaceKindV1::Semantic)
        }
        fn category(&self) -> ModelCategory {
            if self.is_semantic() {
                ModelCategory::TransformerEmbedder
            } else {
                ModelCategory::HashEmbedder
            }
        }
    }

    struct Lexical {
        ids: Vec<&'static str>,
        calls: AtomicUsize,
        hydrations: AtomicUsize,
        current_generation: AtomicUsize,
        snapshot: Arc<usize>,
    }
    impl Lexical {
        fn new(ids: &[&'static str]) -> Self {
            Self {
                ids: ids.to_vec(),
                calls: AtomicUsize::new(0),
                hydrations: AtomicUsize::new(0),
                current_generation: AtomicUsize::new(7),
                snapshot: Arc::new(7),
            }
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
                Ok(self
                    .ids
                    .iter()
                    .take(limit)
                    .map(|id| ScoredResult {
                        doc_id: (*id).into(),
                        score: 10.0,
                        source: ScoreSource::Lexical,
                        index: None,
                        fast_score: None,
                        quality_score: None,
                        lexical_score: Some(10.0),
                        rerank_score: None,
                        explanation: None,
                        metadata: None,
                    })
                    .collect())
            })
        }
        fn search_candidates<'a>(
            &'a self,
            cx: &'a Cx,
            text: &'a str,
            limit: usize,
        ) -> SearchFuture<'a, LexicalCandidateBatch> {
            Box::pin(async move {
                Ok(LexicalCandidateBatch::deferred(
                    self.search(cx, text, limit).await?,
                    LexicalHydrationContext::new(
                        "sharded-test",
                        Box::new(Arc::clone(&self.snapshot)),
                    ),
                ))
            })
        }
        fn hydrate_candidates<'a>(
            &'a self,
            _cx: &'a Cx,
            context: Option<&'a LexicalHydrationContext>,
            results: &'a mut [ScoredResult],
        ) -> SearchFuture<'a, ()> {
            Box::pin(async move {
                self.hydrations.fetch_add(1, Ordering::SeqCst);
                let pin = context
                    .and_then(LexicalHydrationContext::downcast_ref::<Arc<usize>>)
                    .unwrap();
                assert!(Arc::ptr_eq(pin, &self.snapshot));
                for result in results {
                    // Ambiguous per-shard u32 indices must never reach hydration.
                    assert!(result.index.is_none());
                    if result.lexical_score.is_some() {
                        result.metadata = Some(Arc::new(serde_json::json!({"generation": **pin})));
                    }
                }
                Ok(())
            })
        }
        fn doc_count(&self) -> SearchResult<usize> {
            Ok(self.ids.len())
        }
    }

    fn partition(
        cx: &Cx,
        provider: &Provider,
        rows: &[(&str, &[f32])],
        generation: u64,
        ann: bool,
    ) -> Arc<NativeAnnIndex> {
        partition_states(
            cx,
            provider,
            rows.iter().map(|&(id, values)| (id, values, true)),
            generation,
            ann,
            0,
        )
    }

    fn partition_states<'a>(
        cx: &Cx,
        provider: &Provider,
        rows: impl IntoIterator<Item = (&'a str, &'a [f32], bool)>,
        generation: u64,
        ann: bool,
        publication_nonce: u16,
    ) -> Arc<NativeAnnIndex> {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("part.fsvi");
        let mut bundle = provider.identity.clone();
        bundle.storage.format = "fsvi-v2".to_owned();
        bundle.storage.quantization = QuantizationFormat::F32;
        bundle.storage.endianness = "little-endian".to_owned();
        let binding = FsviV2IdentityBinding::new(
            ArtifactGenerationIdentityV1::new(generation, [0x72; 16]).unwrap(),
            bundle.freeze().unwrap(),
        )
        .unwrap();
        let mut writer = VectorIndex::create_v2(&path, binding.clone())
            .unwrap()
            .with_publication_nonce(publication_nonce);
        for (id, values, live) in rows {
            if live {
                writer.write_record(id, values).unwrap();
            } else {
                writer.write_tombstone_record(id, values).unwrap();
            }
        }
        writer.finish().unwrap();
        let bytes: Arc<[u8]> = std::fs::read(path).unwrap().into();
        let owner = Arc::new(ValidatedFsviBytes::from_arc(bytes, &binding).unwrap());
        Arc::new(if ann {
            NativeAnnIndex::build(cx, owner, HnswParams::default(), 7).unwrap()
        } else {
            NativeAnnIndex::exact(cx, owner).unwrap()
        })
    }
    fn set(cx: &Cx, parts: Vec<Arc<NativeAnnIndex>>) -> NativeShardSet {
        let expected: Vec<_> = parts
            .iter()
            .map(|part| part.owner_witness().clone())
            .collect();
        NativeShardSet::admit(cx, &expected, parts).unwrap()
    }
    fn fast_set(cx: &Cx, provider: &Provider) -> NativeShardSet {
        set(
            cx,
            vec![
                partition(
                    cx,
                    provider,
                    &[("z-fast", &[1.0, 0.0]), ("mid-fast", &[0.9, 0.1])],
                    1,
                    true,
                ),
                partition(
                    cx,
                    provider,
                    &[("near-fast", &[0.8, 0.2]), ("a-late", &[0.0, 1.0])],
                    1,
                    false,
                ),
            ],
        )
    }
    fn quality_set(cx: &Cx, provider: &Provider) -> NativeShardSet {
        set(
            cx,
            vec![
                partition(
                    cx,
                    provider,
                    &[("q-other", &[0.0, 1.0, 0.0]), ("z-fast", &[0.75, 0.0, 0.0])],
                    1,
                    false,
                ),
                partition(cx, provider, &[("a-late", &[1.0, 0.0, 0.0])], 1, true),
            ],
        )
    }

    #[test]
    fn progressive_quality_finds_a_document_outside_every_fast_candidate_shard() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let fast = Provider::new("fast", 2, true);
            let quality = Provider::new("quality", 3, true);
            let a = fast_set(&cx, &fast);
            // Keep every fast candidate covered by quality. The discovered
            // winner is below the fast cutoff, not a genuinely one-sided row
            // whose unpenalized blend would obscure this retrieval assertion.
            let b = set(
                &cx,
                vec![
                    partition(
                        &cx,
                        &quality,
                        &[
                            ("q-other", &[-0.5, 0.0, 0.0]),
                            ("z-fast", &[-1.0, 0.0, 0.0]),
                            ("mid-fast", &[0.0, 1.0, 0.0]),
                            ("near-fast", &[0.125, 0.0, 0.0]),
                        ],
                        1,
                        false,
                    ),
                    partition(&cx, &quality, &[("a-late", &[1.0, 0.0, 0.0])], 1, true),
                ],
            );
            let lexical = Lexical::new(&[]);
            let mut stream = a
                .search_hybrid_progressive(&cx, &fast, Some((&b, &quality)), &lexical, "query", 1)
                .unwrap();
            let NativeShardedSearchPhase::Initial {
                results,
                candidates,
            } = stream.next_phase().await.unwrap().unwrap()
            else {
                panic!("initial");
            };
            assert_eq!(results[0].result.doc_id, "z-fast");
            assert_eq!(candidates.fast, 3);
            assert_eq!(quality.calls.load(Ordering::SeqCst), 0);
            let State::Refine(pending) = &stream.state else {
                panic!("retained candidates");
            };
            assert!(pending.fast.hits.iter().all(|hit| hit.doc_id != "a-late"));
            let NativeShardedSearchPhase::Refined {
                results,
                candidates,
            } = stream.next_phase().await.unwrap().unwrap()
            else {
                panic!("refined");
            };
            assert_eq!(results[0].result.doc_id, "a-late");
            assert_eq!(results[0].result.source, ScoreSource::SemanticQuality);
            assert_eq!(
                results[0].quality_row,
                Some(NativeShardRow {
                    shard: 1,
                    physical_row: 0
                })
            );
            let fast_row = results[0].fast_row.unwrap();
            assert_eq!(fast_row.shard, 1);
            assert_eq!(
                a.shard(1)
                    .unwrap()
                    .owner
                    .doc_id_at(fast_row.physical_row as usize)
                    .unwrap(),
                "a-late"
            );
            assert!(results[0].result.index.is_none());
            assert_eq!(results[0].result.fast_score, Some(0.0));
            assert_eq!(results[0].result.quality_score, Some(1.0));
            assert_eq!(candidates.quality, 3);
            assert_eq!(fast.calls.load(Ordering::SeqCst), 1);
            assert_eq!(quality.calls.load(Ordering::SeqCst), 1);
            assert_eq!(lexical.calls.load(Ordering::SeqCst), 1);
            assert!(stream.is_finished() && stream.next_phase().await.unwrap().is_none());
        });
    }

    fn opposing_sets(
        cx: &Cx,
        fast: &Provider,
        quality: &Provider,
    ) -> (NativeShardSet, NativeShardSet) {
        let fast = set(
            cx,
            vec![
                partition(
                    cx,
                    fast,
                    &[("a", &[1.0, 0.0]), ("c", &[0.75, 0.0]), ("e", &[0.5, 0.0])],
                    1,
                    false,
                ),
                partition(
                    cx,
                    fast,
                    &[
                        ("b", &[0.875, 0.0]),
                        ("d", &[0.625, 0.0]),
                        ("f", &[0.375, 0.0]),
                    ],
                    1,
                    false,
                ),
            ],
        );
        let quality = set(
            cx,
            vec![
                partition(
                    cx,
                    quality,
                    &[("a", &[0.0, 1.0, 0.0]), ("f", &[0.75, 0.0, 0.0])],
                    1,
                    false,
                ),
                partition(
                    cx,
                    quality,
                    &[("b", &[0.125, 0.0, 0.0]), ("e", &[0.875, 0.0, 0.0])],
                    1,
                    false,
                ),
                partition(
                    cx,
                    quality,
                    &[("c", &[0.25, 0.0, 0.0]), ("d", &[1.0, 0.0, 0.0])],
                    1,
                    false,
                ),
            ],
        );
        (fast, quality)
    }

    #[test]
    fn sharded_refinement_completes_union_evidence_with_exact_per_tier_locations() {
        use asupersync::runtime::RuntimeBuilder;
        use asupersync::runtime::blocking_pool::BlockingPool;
        use std::time::Duration;

        let runtime = RuntimeBuilder::current_thread().build().unwrap();
        let pool = BlockingPool::new(0, 2);
        runtime.block_on(async {
            let cx = Cx::current().unwrap();
            for offload in [false, true] {
                for progressive in [false, true] {
                    let fast = Provider::new("fast", 2, true);
                    let quality = Provider::new("quality", 3, true);
                    let (a, b) = opposing_sets(&cx, &fast, &quality);
                    let lexical = Lexical::new(&[]);
                    let results = if progressive {
                        let mut stream = if offload {
                            a.search_hybrid_progressive_with_pool(
                                &cx,
                                &fast,
                                Some((&b, &quality)),
                                &lexical,
                                "query",
                                1,
                                pool.handle(),
                            )
                        } else {
                            a.search_hybrid_progressive(
                                &cx,
                                &fast,
                                Some((&b, &quality)),
                                &lexical,
                                "query",
                                1,
                            )
                        }
                        .unwrap();
                        let NativeShardedSearchPhase::Initial {
                            results,
                            candidates,
                        } = stream.next_phase().await.unwrap().unwrap()
                        else {
                            panic!("initial")
                        };
                        assert_eq!(results[0].result.doc_id, "a");
                        assert_eq!(
                            candidates,
                            NativePhaseCandidates {
                                fast: 3,
                                quality: 0,
                                lexical: 0
                            }
                        );
                        assert_eq!(quality.calls.load(Ordering::SeqCst), 0);
                        let NativeShardedSearchPhase::Refined {
                            results,
                            candidates,
                        } = stream.next_phase().await.unwrap().unwrap()
                        else {
                            panic!("refined")
                        };
                        assert_eq!(
                            candidates,
                            NativePhaseCandidates {
                                fast: 3,
                                quality: 3,
                                lexical: 0
                            }
                        );
                        assert!(stream.next_phase().await.unwrap().is_none());
                        results
                    } else if offload {
                        a.search_hybrid_refined_text_with_pool(
                            &cx,
                            &fast,
                            (&b, &quality),
                            &lexical,
                            "query",
                            1,
                            pool.handle(),
                        )
                        .await
                        .unwrap()
                    } else {
                        a.search_hybrid_refined_text(
                            &cx,
                            &fast,
                            (&b, &quality),
                            &lexical,
                            "query",
                            1,
                        )
                        .await
                        .unwrap()
                    };
                    assert_eq!(results.len(), 1);
                    let winner = &results[0];
                    assert_eq!(
                        winner.result.doc_id, "d",
                        "offload={offload} progressive={progressive}"
                    );
                    assert_eq!(winner.result.fast_score, Some(0.625));
                    assert_eq!(winner.result.quality_score, Some(1.0));
                    assert!(winner.result.index.is_none());
                    let fast_row = winner.fast_row.unwrap();
                    let quality_row = winner.quality_row.unwrap();
                    assert_eq!(fast_row.shard, 1);
                    assert_eq!(quality_row.shard, 2);
                    assert_eq!(
                        a.shard(fast_row.shard)
                            .unwrap()
                            .owner
                            .doc_id_at(fast_row.physical_row as usize)
                            .unwrap(),
                        "d"
                    );
                    assert_eq!(
                        b.shard(quality_row.shard)
                            .unwrap()
                            .owner
                            .doc_id_at(quality_row.physical_row as usize)
                            .unwrap(),
                        "d"
                    );
                    assert_eq!(fast.calls.load(Ordering::SeqCst), 1);
                    assert_eq!(quality.calls.load(Ordering::SeqCst), 1);
                    assert_eq!(lexical.calls.load(Ordering::SeqCst), 1);
                }
            }
        });
        assert!(pool.shutdown_and_wait(Duration::from_secs(10)));
    }

    #[test]
    fn sharded_refinement_keeps_true_missing_and_tombstoned_rows_one_sided() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            for tombstone in [false, true] {
                let fast = Provider::new("fast", 2, true);
                let quality = Provider::new("quality", 3, true);
                let (a, _) = opposing_sets(&cx, &fast, &quality);
                let rows: &[(&str, &[f32], bool)] = if tombstone {
                    &[
                        ("a", &[0.0, 1.0, 0.0], false),
                        ("f", &[0.75, 0.0, 0.0], true),
                    ]
                } else {
                    &[("f", &[0.75, 0.0, 0.0], true)]
                };
                let b = set(
                    &cx,
                    vec![
                        partition_states(&cx, &quality, rows.iter().copied(), 1, false, 0),
                        partition(
                            &cx,
                            &quality,
                            &[("b", &[0.125, 0.0, 0.0]), ("e", &[0.875, 0.0, 0.0])],
                            1,
                            false,
                        ),
                        partition(
                            &cx,
                            &quality,
                            &[("c", &[0.25, 0.0, 0.0]), ("d", &[1.0, 0.0, 0.0])],
                            1,
                            false,
                        ),
                    ],
                );
                let lexical = Lexical::new(&[]);
                let mut stream = a
                    .search_hybrid_progressive(
                        &cx,
                        &fast,
                        Some((&b, &quality)),
                        &lexical,
                        "query",
                        1,
                    )
                    .unwrap();
                assert!(matches!(
                    stream.next_phase().await.unwrap(),
                    Some(NativeShardedSearchPhase::Initial { .. })
                ));
                let NativeShardedSearchPhase::Refined {
                    results,
                    candidates,
                } = stream.next_phase().await.unwrap().unwrap()
                else {
                    panic!("refined")
                };
                assert_eq!(results[0].result.doc_id, "a");
                assert_eq!(results[0].result.fast_score, Some(1.0));
                assert_eq!(results[0].result.source, ScoreSource::SemanticFast);
                assert!(results[0].result.quality_score.is_none());
                assert!(results[0].quality_row.is_none());
                assert_eq!(results[0].fast_row.unwrap().shard, 0);
                assert_eq!(
                    candidates,
                    NativePhaseCandidates {
                        fast: 3,
                        quality: 3,
                        lexical: 0
                    }
                );
            }
        });
    }

    #[test]
    fn shared_winners_keep_distinct_fast_quality_locations_and_raw_scores() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let fast = Provider::new("fast", 2, true);
            let quality = Provider::new("quality", 3, true);
            let a = fast_set(&cx, &fast);
            let b = quality_set(&cx, &quality);
            let lexical = Lexical::new(&["z-fast"]);
            let hits = a
                .search_hybrid_refined_text(&cx, &fast, (&b, &quality), &lexical, "query", 4)
                .await
                .unwrap();
            let shared = hits
                .iter()
                .find(|hit| hit.result.doc_id == "z-fast")
                .unwrap();
            // Both owners persist z-fast at row 1 despite different insertion
            // positions. a-late below supplies the distinct-coordinate case.
            assert_eq!(a.shard(0).unwrap().owner.doc_id_at(1).unwrap(), "z-fast");
            assert_eq!(b.shard(0).unwrap().owner.doc_id_at(1).unwrap(), "z-fast");
            assert_eq!(
                shared.fast_row,
                Some(NativeShardRow {
                    shard: 0,
                    physical_row: 1
                })
            );
            assert_eq!(
                shared.quality_row,
                Some(NativeShardRow {
                    shard: 0,
                    physical_row: 1
                })
            );
            assert_eq!(
                (shared.result.fast_score, shared.result.quality_score),
                (Some(1.0), Some(0.75))
            );
            assert_eq!(shared.result.metadata.as_deref().unwrap()["generation"], 7);
            let late = hits
                .iter()
                .find(|hit| hit.result.doc_id == "a-late")
                .unwrap();
            assert_eq!(late.fast_row.unwrap().physical_row, 1);
            assert_eq!(late.quality_row.unwrap().physical_row, 0);
            for hit in &hits {
                for (set, location) in [(&a, hit.fast_row), (&b, hit.quality_row)] {
                    if let Some(row) = location {
                        assert_eq!(
                            set.shard(row.shard)
                                .unwrap()
                                .owner
                                .doc_id_at(row.physical_row as usize)
                                .unwrap(),
                            hit.result.doc_id
                        );
                    }
                }
            }
            assert!(hits.iter().all(|hit| hit.result.index.is_none()));
            assert_eq!(lexical.hydrations.load(Ordering::SeqCst), 1);
        });
    }

    #[test]
    fn quality_primary_requires_no_fast_shards_and_preserves_quality_coordinates() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let quality = Provider::new("quality", 3, true);
            let b = quality_set(&cx, &quality);
            let hits = b
                .search_hybrid_quality_text(&cx, &quality, &Lexical::new(&[]), "query", 1)
                .await
                .unwrap();
            assert_eq!(hits[0].result.source, ScoreSource::SemanticQuality);
            assert!(hits[0].fast_row.is_none() && hits[0].result.fast_score.is_none());
            assert_eq!(
                hits[0].quality_row,
                Some(NativeShardRow {
                    shard: 1,
                    physical_row: 0
                })
            );
            assert_eq!(hits[0].result.quality_score, Some(1.0));
            assert_eq!(quality.calls.load(Ordering::SeqCst), 1);
        });
    }

    #[test]
    fn both_phases_hydrate_the_original_lexical_snapshot_without_requery() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let fast = Provider::new("fast", 2, true);
            let quality = Provider::new("quality", 3, true);
            let a = fast_set(&cx, &fast);
            let b = quality_set(&cx, &quality);
            let lexical = Lexical::new(&["z-fast", "a-late"]);
            let mut stream = a
                .search_hybrid_progressive(&cx, &fast, Some((&b, &quality)), &lexical, "query", 2)
                .unwrap();
            assert!(stream.next_phase().await.unwrap().is_some());
            lexical.current_generation.store(99, Ordering::SeqCst);
            assert_eq!(Arc::strong_count(&lexical.snapshot), 2);
            let NativeShardedSearchPhase::Refined { results, .. } =
                stream.next_phase().await.unwrap().unwrap()
            else {
                panic!("refined");
            };
            assert!(
                results
                    .iter()
                    .all(|hit| hit.result.metadata.as_deref().unwrap()["generation"] == 7)
            );
            assert_eq!(lexical.calls.load(Ordering::SeqCst), 1);
            assert_eq!(lexical.hydrations.load(Ordering::SeqCst), 2);
            assert_eq!(Arc::strong_count(&lexical.snapshot), 1);
            let eager = a
                .search_hybrid_refined_text(&cx, &fast, (&b, &quality), &lexical, "query", 2)
                .await
                .unwrap();
            assert_eq!(
                serde_json::to_value(results.iter().map(|hit| &hit.result).collect::<Vec<_>>())
                    .unwrap(),
                serde_json::to_value(eager.iter().map(|hit| &hit.result).collect::<Vec<_>>())
                    .unwrap()
            );
            assert_eq!(
                results
                    .iter()
                    .map(|hit| (hit.fast_row, hit.quality_row))
                    .collect::<Vec<_>>(),
                eager
                    .iter()
                    .map(|hit| (hit.fast_row, hit.quality_row))
                    .collect::<Vec<_>>()
            );
        });
    }

    #[test]
    fn abandoning_quality_starts_no_work_or_drops_pending_work_without_retry() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            for poll_quality in [false, true] {
                let fast = Provider::new("fast", 2, true);
                let mut quality = Provider::new("quality", 3, true);
                quality.reply = Reply::Pending;
                let a = fast_set(&cx, &fast);
                let b = quality_set(&cx, &quality);
                let lexical = Lexical::new(&["z-fast"]);
                let mut stream = a
                    .search_hybrid_progressive(
                        &cx,
                        &fast,
                        Some((&b, &quality)),
                        &lexical,
                        "query",
                        1,
                    )
                    .unwrap();
                assert!(stream.next_phase().await.unwrap().is_some());
                if poll_quality {
                    let mut future = Box::pin(stream.next_phase());
                    assert!(matches!(
                        future
                            .as_mut()
                            .poll(&mut Context::from_waker(Waker::noop())),
                        Poll::Pending
                    ));
                    drop(future);
                    assert!(stream.is_finished() && stream.next_phase().await.unwrap().is_none());
                }
                drop(stream);
                assert_eq!(
                    quality.calls.load(Ordering::SeqCst),
                    usize::from(poll_quality)
                );
                assert_eq!(
                    quality.drops.load(Ordering::SeqCst),
                    usize::from(poll_quality)
                );
                assert_eq!(Arc::strong_count(&lexical.snapshot), 1);
            }
        });
    }

    #[test]
    fn quality_errors_preserve_initial_results_but_cancellation_is_terminal() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            for reply in [Reply::Failed, Reply::Foreign, Reply::Cancelled] {
                let fast = Provider::new("fast", 2, true);
                let mut quality = Provider::new("quality", 3, true);
                quality.reply = reply;
                let a = fast_set(&cx, &fast);
                let b = quality_set(&cx, &quality);
                let lexical = Lexical::new(&["z-fast"]);
                let mut stream = a
                    .search_hybrid_progressive(
                        &cx,
                        &fast,
                        Some((&b, &quality)),
                        &lexical,
                        "query",
                        1,
                    )
                    .unwrap();
                let NativeShardedSearchPhase::Initial { results, .. } =
                    stream.next_phase().await.unwrap().unwrap()
                else {
                    panic!("initial");
                };
                let expected = serde_json::to_value(&results[0].result).unwrap();
                let next = stream.next_phase().await;
                if matches!(reply, Reply::Cancelled) {
                    assert!(
                        matches!(next, Err(SearchError::Cancelled { ref phase, .. }) if phase == "test.sharded_provider")
                    );
                } else {
                    let NativeShardedSearchPhase::RefinementFailed {
                        initial_results,
                        error,
                    } = next.unwrap().unwrap()
                    else {
                        panic!("explicit failure");
                    };
                    assert_eq!(
                        serde_json::to_value(&initial_results[0].result).unwrap(),
                        expected
                    );
                    assert_eq!(initial_results[0].fast_row, results[0].fast_row);
                    assert!(matches!(error, SearchError::InvalidConfig { .. }));
                }
                assert!(stream.is_finished() && stream.next_phase().await.unwrap().is_none());
                assert_eq!(Arc::strong_count(&lexical.snapshot), 1);
                assert_eq!(quality.calls.load(Ordering::SeqCst), 1);
            }
        });
    }

    #[test]
    fn tier_generation_mismatch_and_noop_identity_errors_precede_all_provider_work() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let fast = Provider::new("fast", 2, true);
            let quality = Provider::new("quality", 3, true);
            let a = fast_set(&cx, &fast);
            let b = set(&cx, vec![partition(&cx, &quality, &[], 2, false)]);
            let lexical = Lexical::new(&[]);
            for k in [0, 1] {
                assert!(
                    matches!(a.search_hybrid_refined_text(&cx, &fast, (&b, &quality), &lexical, "query", k).await, Err(SearchError::InvalidConfig { ref field, .. }) if field == "native_ann.tier_generation")
                );
            }
            assert!(
                a.search_hybrid_text(&cx, &quality, &lexical, "query", 0)
                    .await
                    .is_err()
            );
            assert_eq!(fast.calls.load(Ordering::SeqCst), 0);
            assert_eq!(quality.calls.load(Ordering::SeqCst), 0);
            assert_eq!(lexical.calls.load(Ordering::SeqCst), 0);
        });
    }

    #[test]
    fn hash_shards_keep_nonsemantic_labels_but_unambiguous_tier_coordinates() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let fast = Provider::new("hash-fast", 2, false);
            let quality = Provider::new("hash-quality", 3, false);
            let a = fast_set(&cx, &fast);
            // Isolate hash provenance from genuinely missing quality coverage:
            // every retrieved fast candidate has a live quality row here.
            let b = set(
                &cx,
                vec![
                    partition(
                        &cx,
                        &quality,
                        &[
                            ("q-other", &[-0.5, 0.0, 0.0]),
                            ("z-fast", &[-1.0, 0.0, 0.0]),
                            ("mid-fast", &[0.0, 1.0, 0.0]),
                            ("near-fast", &[0.125, 0.0, 0.0]),
                        ],
                        1,
                        false,
                    ),
                    partition(&cx, &quality, &[("a-late", &[1.0, 0.0, 0.0])], 1, true),
                ],
            );
            let hits = a
                .search_hybrid_refined_text(
                    &cx,
                    &fast,
                    (&b, &quality),
                    &Lexical::new(&[]),
                    "query",
                    1,
                )
                .await
                .unwrap();
            assert_eq!(hits[0].result.source, ScoreSource::HashControl);
            assert!(
                hits[0].result.fast_score.is_none()
                    && hits[0].result.quality_score.is_none()
                    && hits[0].result.index.is_none()
            );
            assert_eq!(
                hits[0].quality_row,
                Some(NativeShardRow {
                    shard: 1,
                    physical_row: 0
                })
            );
        });
    }

    #[test]
    fn empty_fast_shards_still_allow_quality_and_zero_k_finishes_without_work() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let mut fast = Provider::new("fast", 2, true);
            fast.reply = Reply::Pending;
            let quality = Provider::new("quality", 3, true);
            let a = set(&cx, vec![partition(&cx, &fast, &[], 1, false)]);
            let b = quality_set(&cx, &quality);
            let lexical = Lexical::new(&[]);
            let mut empty = a
                .search_hybrid_progressive(&cx, &fast, Some((&b, &quality)), &lexical, "query", 0)
                .unwrap();
            assert!(
                matches!(empty.next_phase().await.unwrap(), Some(NativeShardedSearchPhase::Initial { results, .. }) if results.is_empty())
            );
            assert!(empty.next_phase().await.unwrap().is_none());
            assert_eq!(lexical.calls.load(Ordering::SeqCst), 0);
            let mut stream = a
                .search_hybrid_progressive(&cx, &fast, Some((&b, &quality)), &lexical, "query", 1)
                .unwrap();
            drop(stream.next_phase()); // Unpolled futures do not consume a phase.
            assert!(!stream.is_finished());
            assert!(
                matches!(stream.next_phase().await.unwrap(), Some(NativeShardedSearchPhase::Initial { results, .. }) if results.is_empty())
            );
            assert!(
                matches!(stream.next_phase().await.unwrap(), Some(NativeShardedSearchPhase::Refined { results, .. }) if results[0].result.doc_id == "a-late")
            );
            assert_eq!(fast.calls.load(Ordering::SeqCst), 0);
            assert_eq!(quality.calls.load(Ordering::SeqCst), 1);
        });
    }

    #[test]
    fn pooled_hybrid_empty_shards_preserve_lexical_results_without_inference() {
        use asupersync::runtime::blocking_pool::BlockingPool;

        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let pool = BlockingPool::new(0, 1);
            for tombstoned in [false, true] {
                for quality_primary in [false, true] {
                    let mut provider = Provider::new("empty-tier", 2, true);
                    provider.reply = Reply::Failed;
                    let deleted: &[(&str, &[f32], bool)] = if tombstoned {
                        &[("deleted", &[1.0, 0.0], false)]
                    } else {
                        &[]
                    };
                    // Two zero-row FSVI images with the same binding and nonce
                    // are byte-identical, even if only one has an ANN graph.
                    let exact =
                        partition_states(&cx, &provider, deleted.iter().copied(), 1, false, 1);
                    let graph = partition(&cx, &provider, &[], 1, true);
                    let witness = graph.owner_witness().clone();
                    assert!(matches!(
                        NativeShardSet::admit(
                            &cx,
                            &[witness.clone(), witness],
                            vec![Arc::clone(&graph), Arc::clone(&graph)],
                        ),
                        Err(SearchError::InvalidConfig { field, value, .. })
                            if field == "native_ann.shards.inventory" && value == "duplicate-image"
                    ));
                    let shards = set(&cx, vec![exact, graph]);
                    assert_eq!(shards.live_count(), 0);
                    let lexical = Lexical::new(&["lexical-only", "other"]);
                    let baseline = if quality_primary {
                        shards
                            .search_hybrid_quality_text(&cx, &provider, &lexical, "query", 1)
                            .await
                    } else {
                        shards
                            .search_hybrid_text(&cx, &provider, &lexical, "query", 1)
                            .await
                    }
                    .unwrap();
                    let actual = if quality_primary {
                        shards
                            .search_hybrid_quality_text_with_pool(
                                &cx,
                                &provider,
                                &lexical,
                                "query",
                                1,
                                pool.handle(),
                            )
                            .await
                    } else {
                        shards
                            .search_hybrid_text_with_pool(
                                &cx,
                                &provider,
                                &lexical,
                                "query",
                                1,
                                pool.handle(),
                            )
                            .await
                    }
                    .unwrap();
                    assert_eq!(actual.len(), 1);
                    assert_eq!(actual[0].result.doc_id, "lexical-only");
                    assert_eq!(actual[0].result.source, ScoreSource::Lexical);
                    assert_eq!(
                        actual[0].result.score.to_bits(),
                        baseline[0].result.score.to_bits()
                    );
                    assert!(actual[0].fast_row.is_none() && actual[0].quality_row.is_none());
                    assert!(actual[0].result.fast_score.is_none());
                    assert!(actual[0].result.quality_score.is_none());
                    assert_eq!(actual[0].result.lexical_score, Some(10.0));
                    assert_eq!(
                        actual[0].result.metadata.as_deref().unwrap()["generation"],
                        7
                    );
                    assert_eq!(provider.calls.load(Ordering::SeqCst), 0);
                    assert_eq!(lexical.calls.load(Ordering::SeqCst), 2);
                    assert_eq!(lexical.hydrations.load(Ordering::SeqCst), 2);
                }
            }
            assert!(pool.shutdown_and_wait(std::time::Duration::from_secs(10)));
        });
    }

    #[test]
    fn pooled_hybrid_empty_tier_keeps_identity_admission_and_live_provider_failures() {
        use asupersync::runtime::blocking_pool::BlockingPool;

        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let pool = BlockingPool::new(0, 1);
            let mut provider = Provider::new("expected", 2, true);
            provider.reply = Reply::Failed;
            let empty = set(&cx, vec![partition(&cx, &provider, &[], 1, false)]);
            let foreign = Provider::new("foreign", 2, true);
            let lexical = Lexical::new(&["lexical-only"]);
            assert!(
                empty
                    .search_hybrid_text_with_pool(
                        &cx,
                        &foreign,
                        &lexical,
                        "query",
                        1,
                        pool.handle(),
                    )
                    .await
                    .is_err()
            );
            assert_eq!(foreign.calls.load(Ordering::SeqCst), 0);
            assert_eq!(lexical.calls.load(Ordering::SeqCst), 0);
            assert_eq!(lexical.hydrations.load(Ordering::SeqCst), 0);

            let live = fast_set(&cx, &provider);
            assert!(matches!(
                live.search_hybrid_text_with_pool(
                    &cx,
                    &provider,
                    &lexical,
                    "query",
                    1,
                    pool.handle(),
                )
                .await,
                Err(SearchError::InvalidConfig { field, .. })
                    if field == "native_ann.test.sharded_provider"
            ));
            assert_eq!(provider.calls.load(Ordering::SeqCst), 1);
            assert_eq!(lexical.hydrations.load(Ordering::SeqCst), 0);
            assert!(pool.shutdown_and_wait(std::time::Duration::from_secs(10)));
        });
    }

    #[test]
    fn zero_shard_queries_preserve_only_actual_quality_and_lexical_evidence() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let mut quality = Provider::new("quality", 3, true);
            quality.values = vec![0.0, -0.0, 0.0];
            let quality_shards = quality_set(&cx, &quality);
            let zero = frankensearch_core::BoundQueryEmbedding::new(
                quality.values.clone(),
                quality.identity.clone(),
            )
            .unwrap();
            let filters = AtomicUsize::new(0);
            assert!(
                quality_shards
                    .search_filtered(&cx, &zero, 2, Some(1), |_| {
                        filters.fetch_add(1, Ordering::SeqCst);
                        true
                    })
                    .unwrap()
                    .is_empty()
            );
            assert_eq!(filters.load(Ordering::SeqCst), 0);
            for ids in [vec![], vec!["a-late"]] {
                let lexical = Lexical::new(&ids);
                let hits = quality_shards
                    .search_hybrid_quality_text(&cx, &quality, &lexical, "query", 3)
                    .await
                    .unwrap();
                assert_eq!(hits.len(), ids.len());
                for hit in hits {
                    assert_eq!(hit.result.source, ScoreSource::Lexical);
                    assert_eq!(hit.result.doc_id, "a-late");
                    assert!(hit.fast_row.is_none() && hit.quality_row.is_none());
                    assert!(hit.result.fast_score.is_none() && hit.result.quality_score.is_none());
                    assert!(hit.result.index.is_none());
                    assert_eq!(hit.result.metadata.as_deref().unwrap()["generation"], 7);
                }
            }

            // The same zero-valued response cannot suppress producer refusal.
            quality.reply = Reply::Foreign;
            assert!(matches!(
                quality_shards.search_text(&cx, &quality, "query", 1, None).await,
                Err(SearchError::InvalidConfig { field, .. })
                    if field == "query_embedding.native_ann.producer_conformance"
            ));

            let mut fast = Provider::new("fast", 2, true);
            fast.values = vec![-0.0, 0.0];
            let fast_shards = fast_set(&cx, &fast);
            let quality = Provider::new("quality", 3, true);
            let lexical = Lexical::new(&[]);
            let mut stream = fast_shards
                .search_hybrid_progressive(
                    &cx,
                    &fast,
                    Some((&quality_shards, &quality)),
                    &lexical,
                    "query",
                    1,
                )
                .unwrap();
            let Some(NativeShardedSearchPhase::Initial {
                results,
                candidates,
            }) = stream.next_phase().await.unwrap()
            else {
                panic!("initial phase required");
            };
            assert!(results.is_empty());
            assert_eq!(candidates.fast, 0);
            assert_eq!(quality.calls.load(Ordering::SeqCst), 0);
            let Some(NativeShardedSearchPhase::Refined {
                results,
                candidates,
            }) = stream.next_phase().await.unwrap()
            else {
                panic!("independent quality rescue required");
            };
            assert_eq!(results.len(), 1);
            assert_eq!(results[0].result.doc_id, "a-late");
            assert_eq!(results[0].result.source, ScoreSource::SemanticQuality);
            assert_eq!(results[0].result.quality_score, Some(1.0));
            assert!(results[0].result.fast_score.is_none() && results[0].fast_row.is_none());
            assert!(results[0].quality_row.is_some());
            assert_eq!(candidates.fast, 0);
            assert_eq!(candidates.quality, 3);
            assert!(stream.next_phase().await.unwrap().is_none());
        });
    }

    #[derive(Clone, Copy)]
    enum RerankReply {
        Ready,
        Pending,
        Invalid,
        Failed,
        Cancelled,
        CancelWithScores,
        Unavailable,
    }

    struct CrossEncoder {
        winner: &'static str,
        reply: RerankReply,
        calls: AtomicUsize,
        drops: AtomicUsize,
    }

    impl CrossEncoder {
        fn new(winner: &'static str, reply: RerankReply) -> Self {
            Self {
                winner,
                reply,
                calls: AtomicUsize::new(0),
                drops: AtomicUsize::new(0),
            }
        }
    }

    impl Reranker for CrossEncoder {
        fn rerank<'a>(
            &'a self,
            cx: &'a Cx,
            _query: &'a str,
            documents: &'a [frankensearch_core::traits::RerankDocument],
        ) -> SearchFuture<'a, Vec<frankensearch_core::traits::RerankScore>> {
            Box::pin(async move {
                self.calls.fetch_add(1, Ordering::SeqCst);
                let _guard = DropCount(&self.drops);
                let mut scores: Vec<_> = documents
                    .iter()
                    .enumerate()
                    .map(|(rank, doc)| {
                        assert_eq!(doc.text, format!("generation-seven:{}", doc.doc_id));
                        frankensearch_core::traits::RerankScore {
                            doc_id: doc.doc_id.clone(),
                            score: if doc.doc_id == self.winner {
                                0.95
                            } else {
                                0.05
                            },
                            original_rank: rank,
                            raw_logit: None,
                        }
                    })
                    .collect();
                match self.reply {
                    RerankReply::Ready => {}
                    RerankReply::Pending => return std::future::pending().await,
                    RerankReply::Invalid => scores[1] = scores[0].clone(),
                    RerankReply::Failed => {
                        return Err(invalid("test.sharded_reranker", "failed", "model failed"));
                    }
                    RerankReply::Cancelled => {
                        return Err(SearchError::Cancelled {
                            phase: "test.sharded_reranker".to_owned(),
                            reason: "model cancelled".to_owned(),
                        });
                    }
                    RerankReply::CancelWithScores => {
                        cx.cancel_with(
                            asupersync::CancelKind::User,
                            Some("cancel with sharded rerank scores"),
                        );
                    }
                    RerankReply::Unavailable => panic!("unavailable model must not run"),
                }
                // Providers may sort outputs: never confuse output rank with
                // original rank, much less either rank with a physical row.
                scores.reverse();
                Ok(scores)
            })
        }

        // `Reranker::id` declares `-> &str`; a trait impl cannot narrow that to
        // `&'static str`, which is what clippy's suggestion would do.
        #[allow(clippy::unnecessary_literal_bound)]
        fn id(&self) -> &str {
            "sharded-test-cross-encoder"
        }
        fn model_name(&self) -> &str {
            self.id()
        }
        fn is_available(&self) -> bool {
            !matches!(self.reply, RerankReply::Unavailable)
        }
    }

    // Fed to with_reranker as `&dyn Fn(&str) -> Option<String>`, so the Option
    // is required by the callback type rather than incidental.
    #[allow(clippy::unnecessary_wraps)]
    fn source_text(id: &str) -> Option<String> {
        Some(format!("generation-seven:{id}"))
    }

    #[test]
    fn rerank_promotes_an_undisplayed_second_shard_hit_with_one_global_model_call() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let fast = Provider::new("fast", 2, true);
            let a = fast_set(&cx, &fast); // one ANN shard, one exact shard
            let lexical = Lexical::new(&["z-fast", "mid-fast", "near-fast", "a-late"]);
            let model = CrossEncoder::new("a-late", RerankReply::Ready);
            let text_calls = AtomicUsize::new(0);
            let text = |id: &str| {
                assert_eq!(Arc::strong_count(&lexical.snapshot), 2);
                text_calls.fetch_add(1, Ordering::SeqCst);
                source_text(id)
            };
            let mut stream = a
                .search_hybrid_progressive(&cx, &fast, None, &lexical, "query", 1)
                .unwrap()
                .with_reranker(&model, &text, 4)
                .unwrap();
            let NativeShardedSearchPhase::Initial { results, .. } =
                stream.next_phase().await.unwrap().unwrap()
            else {
                panic!("initial")
            };
            assert_eq!(results[0].result.doc_id, "z-fast");
            assert_eq!(model.calls.load(Ordering::SeqCst), 0);
            assert_eq!(text_calls.load(Ordering::SeqCst), 0);
            let State::Rerank(pending) = &stream.state else {
                panic!("retained final window")
            };
            let original = pending
                .results
                .iter()
                .find(|hit| hit.result.doc_id == "a-late")
                .unwrap()
                .clone();
            lexical.current_generation.store(99, Ordering::SeqCst);
            let NativeShardedSearchPhase::Reranked {
                results,
                evaluated,
                candidates,
            } = stream.next_phase().await.unwrap().unwrap()
            else {
                panic!("reranked")
            };
            assert_eq!(results.len(), 1);
            let winner = &results[0];
            assert_eq!(winner.result.doc_id, "a-late");
            assert_eq!(
                winner.fast_row,
                Some(NativeShardRow {
                    shard: 1,
                    physical_row: 1
                })
            );
            assert_eq!(winner.fast_row, original.fast_row);
            assert!(winner.quality_row.is_none() && winner.result.index.is_none());
            assert_eq!(winner.result.rerank_score, Some(0.95));
            assert_eq!(winner.result.source, ScoreSource::Reranked);
            assert_eq!(
                winner.result.score.to_bits(),
                original.result.score.to_bits()
            );
            assert_eq!(winner.result.fast_score, original.result.fast_score);
            assert!(Arc::ptr_eq(
                winner.result.metadata.as_ref().unwrap(),
                original.result.metadata.as_ref().unwrap()
            ));
            assert_eq!(winner.result.metadata.as_deref().unwrap()["generation"], 7);
            assert_eq!(evaluated, 4);
            assert_eq!(
                candidates,
                NativePhaseCandidates {
                    fast: 4,
                    quality: 0,
                    lexical: 4
                }
            );
            assert_eq!(model.calls.load(Ordering::SeqCst), 1);
            assert_eq!(text_calls.load(Ordering::SeqCst), 4);
            assert_eq!(fast.calls.load(Ordering::SeqCst), 1);
            assert_eq!(lexical.calls.load(Ordering::SeqCst), 1);
            assert_eq!(Arc::strong_count(&lexical.snapshot), 1);
            assert!(stream.is_finished() && stream.next_phase().await.unwrap().is_none());
        });
    }

    #[test]
    fn final_permutation_preserves_distinct_tier_rows_and_quality_only_provenance() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            for target in ["z-fast", "a-late", "q-other"] {
                let fast = Provider::new("fast", 2, true);
                let quality = Provider::new("quality", 3, true);
                let a = fast_set(&cx, &fast);
                let b = quality_set(&cx, &quality);
                let lexical =
                    Lexical::new(&["z-fast", "mid-fast", "near-fast", "a-late", "q-other"]);
                let model = CrossEncoder::new(target, RerankReply::Ready);
                let mut stream = a
                    .search_hybrid_progressive(
                        &cx,
                        &fast,
                        Some((&b, &quality)),
                        &lexical,
                        "query",
                        1,
                    )
                    .unwrap()
                    .with_reranker(&model, &source_text, 5)
                    .unwrap();
                assert!(matches!(
                    stream.next_phase().await.unwrap(),
                    Some(NativeShardedSearchPhase::Initial { .. })
                ));
                assert_eq!(quality.calls.load(Ordering::SeqCst), 0);
                assert!(matches!(
                    stream.next_phase().await.unwrap(),
                    Some(NativeShardedSearchPhase::Refined { .. })
                ));
                assert_eq!(model.calls.load(Ordering::SeqCst), 0);
                let State::Rerank(pending) = &stream.state else {
                    panic!("retained refined window")
                };
                let original = pending
                    .results
                    .iter()
                    .find(|hit| hit.result.doc_id == target)
                    .unwrap()
                    .clone();
                let NativeShardedSearchPhase::Reranked {
                    results, evaluated, ..
                } = stream.next_phase().await.unwrap().unwrap()
                else {
                    panic!("final")
                };
                assert_eq!(evaluated, 5);
                let winner = &results[0];
                assert_eq!(winner.result.doc_id, target);
                assert_eq!(
                    (winner.fast_row, winner.quality_row),
                    (original.fast_row, original.quality_row)
                );
                assert_eq!(winner.result.fast_score, original.result.fast_score);
                assert_eq!(winner.result.quality_score, original.result.quality_score);
                assert_eq!(
                    winner.result.score.to_bits(),
                    original.result.score.to_bits()
                );
                assert!(Arc::ptr_eq(
                    winner.result.metadata.as_ref().unwrap(),
                    original.result.metadata.as_ref().unwrap()
                ));
                assert!(winner.result.index.is_none());
                match target {
                    "z-fast" => {
                        assert_eq!(
                            winner.fast_row,
                            Some(NativeShardRow {
                                shard: 0,
                                physical_row: 1
                            })
                        );
                        assert_eq!(
                            winner.quality_row,
                            Some(NativeShardRow {
                                shard: 0,
                                physical_row: 1
                            })
                        );
                        assert_eq!(
                            (winner.result.fast_score, winner.result.quality_score),
                            (Some(1.0), Some(0.75))
                        );
                    }
                    "a-late" => {
                        assert_eq!(
                            winner.fast_row,
                            Some(NativeShardRow {
                                shard: 1,
                                physical_row: 1
                            })
                        );
                        assert_eq!(
                            winner.quality_row,
                            Some(NativeShardRow {
                                shard: 1,
                                physical_row: 0
                            })
                        );
                    }
                    _ => {
                        assert!(winner.fast_row.is_none() && winner.result.fast_score.is_none());
                        assert_eq!(
                            winner.quality_row,
                            Some(NativeShardRow {
                                shard: 0,
                                physical_row: 0
                            })
                        );
                        assert_eq!(winner.result.quality_score, Some(0.0));
                    }
                }
                assert_eq!(fast.calls.load(Ordering::SeqCst), 1);
                assert_eq!(quality.calls.load(Ordering::SeqCst), 1);
                assert_eq!(lexical.calls.load(Ordering::SeqCst), 1);
                assert_eq!(model.calls.load(Ordering::SeqCst), 1);
                assert_eq!(Arc::strong_count(&lexical.snapshot), 1);
            }
        });
    }

    #[test]
    fn quality_failure_keeps_its_page_and_allows_the_requested_final_stage() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let fast = Provider::new("fast", 2, true);
            let mut quality = Provider::new("quality", 3, true);
            quality.reply = Reply::Failed;
            let a = fast_set(&cx, &fast);
            let b = quality_set(&cx, &quality);
            let lexical = Lexical::new(&[]);
            let model = CrossEncoder::new("near-fast", RerankReply::Ready);
            let mut stream = a
                .search_hybrid_progressive(&cx, &fast, Some((&b, &quality)), &lexical, "query", 1)
                .unwrap()
                .with_reranker(&model, &source_text, 4)
                .unwrap();
            let NativeShardedSearchPhase::Initial { results, .. } =
                stream.next_phase().await.unwrap().unwrap()
            else {
                panic!("initial")
            };
            let expected = serde_json::to_value(&results[0].result).unwrap();
            let NativeShardedSearchPhase::RefinementFailed {
                initial_results, ..
            } = stream.next_phase().await.unwrap().unwrap()
            else {
                panic!("quality failure is explicit")
            };
            assert_eq!(
                serde_json::to_value(&initial_results[0].result).unwrap(),
                expected
            );
            assert_eq!(initial_results[0].fast_row, results[0].fast_row);
            assert_eq!(model.calls.load(Ordering::SeqCst), 0);
            let NativeShardedSearchPhase::Reranked { results, .. } =
                stream.next_phase().await.unwrap().unwrap()
            else {
                panic!("independent final stage")
            };
            assert_eq!(results[0].result.doc_id, "near-fast");
            assert_eq!(
                results[0].fast_row,
                Some(NativeShardRow {
                    shard: 1,
                    physical_row: 0
                })
            );
            assert!(results[0].quality_row.is_none() && results[0].result.quality_score.is_none());
            assert_eq!(fast.calls.load(Ordering::SeqCst), 1);
            assert_eq!(quality.calls.load(Ordering::SeqCst), 1);
            assert_eq!(lexical.calls.load(Ordering::SeqCst), 1);
            assert_eq!(model.calls.load(Ordering::SeqCst), 1);
        });
    }

    #[test]
    fn invalid_model_response_keeps_the_whole_previous_envelope_unchanged() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let fast = Provider::new("fast", 2, true);
            let a = fast_set(&cx, &fast);
            for reply in [
                RerankReply::Invalid,
                RerankReply::Failed,
                RerankReply::Unavailable,
            ] {
                let lexical = Lexical::new(&["z-fast", "mid-fast", "near-fast", "a-late"]);
                let model = CrossEncoder::new("a-late", reply);
                let mut stream = a
                    .search_hybrid_progressive(&cx, &fast, None, &lexical, "query", 2)
                    .unwrap()
                    .with_reranker(&model, &source_text, 4)
                    .unwrap();
                let NativeShardedSearchPhase::Initial { results, .. } =
                    stream.next_phase().await.unwrap().unwrap()
                else {
                    panic!("initial")
                };
                let NativeShardedSearchPhase::RerankFailed {
                    previous_results, ..
                } = stream.next_phase().await.unwrap().unwrap()
                else {
                    panic!("atomic failure")
                };
                assert_eq!(previous_results.len(), results.len());
                for (previous, initial) in previous_results.iter().zip(&results) {
                    assert_eq!(
                        serde_json::to_value(&previous.result).unwrap(),
                        serde_json::to_value(&initial.result).unwrap()
                    );
                    assert_eq!(
                        (previous.fast_row, previous.quality_row),
                        (initial.fast_row, initial.quality_row)
                    );
                    assert!(Arc::ptr_eq(
                        previous.result.metadata.as_ref().unwrap(),
                        initial.result.metadata.as_ref().unwrap()
                    ));
                }
                assert_eq!(
                    model.calls.load(Ordering::SeqCst),
                    usize::from(!matches!(reply, RerankReply::Unavailable))
                );
                assert_eq!(Arc::strong_count(&lexical.snapshot), 1);
                assert!(stream.is_finished() && stream.next_phase().await.unwrap().is_none());
            }
        });
    }

    #[test]
    fn stopping_before_or_during_rerank_drops_the_pin_without_restarting_any_shard() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            for poll_final in [false, true] {
                let fast = Provider::new("fast", 2, true);
                let a = fast_set(&cx, &fast);
                let lexical = Lexical::new(&["z-fast"]);
                let model = CrossEncoder::new("near-fast", RerankReply::Pending);
                let mut stream = a
                    .search_hybrid_progressive(&cx, &fast, None, &lexical, "query", 1)
                    .unwrap()
                    .with_reranker(&model, &source_text, 4)
                    .unwrap();
                assert!(stream.next_phase().await.unwrap().is_some());
                drop(stream.next_phase()); // Unpolled final work remains unstarted.
                assert_eq!(model.calls.load(Ordering::SeqCst), 0);
                assert_eq!(Arc::strong_count(&lexical.snapshot), 2);
                if poll_final {
                    let mut future = Box::pin(stream.next_phase());
                    assert!(matches!(
                        future
                            .as_mut()
                            .poll(&mut Context::from_waker(Waker::noop())),
                        Poll::Pending
                    ));
                    drop(future);
                    assert!(stream.is_finished() && stream.next_phase().await.unwrap().is_none());
                }
                drop(stream);
                assert_eq!(Arc::strong_count(&lexical.snapshot), 1);
                assert_eq!(model.calls.load(Ordering::SeqCst), usize::from(poll_final));
                assert_eq!(model.drops.load(Ordering::SeqCst), usize::from(poll_final));
                assert_eq!(fast.calls.load(Ordering::SeqCst), 1);
                assert_eq!(lexical.calls.load(Ordering::SeqCst), 1);
            }
        });
    }

    #[test]
    fn sharded_rerank_cancellation_dominates_both_errors_and_ready_scores() {
        for reply in [RerankReply::Cancelled, RerankReply::CancelWithScores] {
            asupersync::test_utils::run_test_with_cx(|cx| async move {
                let fast = Provider::new("fast", 2, true);
                let a = fast_set(&cx, &fast);
                let lexical = Lexical::new(&["z-fast"]);
                let model = CrossEncoder::new("a-late", reply);
                let mut stream = a
                    .search_hybrid_progressive(&cx, &fast, None, &lexical, "query", 1)
                    .unwrap()
                    .with_reranker(&model, &source_text, 4)
                    .unwrap();
                assert!(stream.next_phase().await.unwrap().is_some());
                assert!(matches!(
                    stream.next_phase().await,
                    Err(SearchError::Cancelled { .. })
                ));
                assert!(stream.is_finished() && stream.next_phase().await.unwrap().is_none());
                assert_eq!(Arc::strong_count(&lexical.snapshot), 1);
                assert_eq!(model.calls.load(Ordering::SeqCst), 1);
            });
        }
    }

    #[test]
    fn missing_text_and_hash_tiers_do_not_invent_semantic_scores_or_row_locations() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let fast = Provider::new("hash-fast", 2, false);
            let a = fast_set(&cx, &fast);
            let lexical = Lexical::new(&[]);
            let model = CrossEncoder::new("near-fast", RerankReply::Ready);
            let only_near =
                |id: &str| (id == "near-fast").then(|| format!("generation-seven:{id}"));
            let mut stream = a
                .search_hybrid_progressive(&cx, &fast, None, &lexical, "query", 4)
                .unwrap()
                .with_reranker(&model, &only_near, 3)
                .unwrap();
            assert!(stream.next_phase().await.unwrap().is_some());
            let NativeShardedSearchPhase::Reranked {
                results, evaluated, ..
            } = stream.next_phase().await.unwrap().unwrap()
            else {
                panic!("one scored candidate")
            };
            assert_eq!(evaluated, 1);
            assert_eq!(results[0].result.doc_id, "near-fast");
            assert_eq!(
                results[0].fast_row,
                Some(NativeShardRow {
                    shard: 1,
                    physical_row: 0
                })
            );
            assert_eq!(results[0].result.source, ScoreSource::Reranked);
            assert!(results.iter().all(|hit| hit.result.fast_score.is_none()
                && hit.result.quality_score.is_none()
                && hit.result.index.is_none()
                && hit.quality_row.is_none()));
            assert_eq!(
                results[1..]
                    .iter()
                    .map(|hit| hit.result.doc_id.as_str())
                    .collect::<Vec<_>>(),
                ["z-fast", "mid-fast", "a-late"]
            );
            assert!(
                results[1..]
                    .iter()
                    .all(|hit| hit.result.source == ScoreSource::HashControl
                        && hit.result.rerank_score.is_none())
            );
            let no_text = |_: &str| None;
            let mut empty = a
                .search_hybrid_progressive(&cx, &fast, None, &lexical, "query", 1)
                .unwrap()
                .with_reranker(&model, &no_text, 3)
                .unwrap();
            assert!(empty.next_phase().await.unwrap().is_some());
            assert!(empty.next_phase().await.unwrap().is_none());
            assert_eq!(model.calls.load(Ordering::SeqCst), 1);
            assert_eq!(Arc::strong_count(&lexical.snapshot), 1);
        });
    }

    #[test]
    fn sharded_rerank_noops_and_invalid_budgets_start_no_provider_work() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let fast = Provider::new("fast", 2, true);
            let a = fast_set(&cx, &fast);
            let lexical = Lexical::new(&[]);
            let model = CrossEncoder::new("a-late", RerankReply::Ready);
            for budget in [0, usize::MAX] {
                assert!(
                    a.search_hybrid_progressive(&cx, &fast, None, &lexical, "query", 1)
                        .unwrap()
                        .with_reranker(&model, &source_text, budget)
                        .is_err()
                );
            }
            let mut empty = a
                .search_hybrid_progressive(&cx, &fast, None, &lexical, "query", 0)
                .unwrap()
                .with_reranker(&model, &source_text, 4)
                .unwrap();
            assert!(
                matches!(empty.next_phase().await.unwrap(), Some(NativeShardedSearchPhase::Initial { results, .. }) if results.is_empty())
            );
            assert!(empty.is_finished() && empty.next_phase().await.unwrap().is_none());
            assert_eq!(fast.calls.load(Ordering::SeqCst), 0);
            assert_eq!(lexical.calls.load(Ordering::SeqCst), 0);
            assert_eq!(model.calls.load(Ordering::SeqCst), 0);
            let mut late = a
                .search_hybrid_progressive(&cx, &fast, None, &lexical, "query", 1)
                .unwrap();
            assert!(late.next_phase().await.unwrap().is_some());
            assert!(late.with_reranker(&model, &source_text, 4).is_err());
            assert_eq!(model.calls.load(Ordering::SeqCst), 0);
        });
    }
}
