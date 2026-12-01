//! Lazy native refinement over the same retained fast and lexical candidates.

use std::collections::BTreeSet;
use std::sync::Arc;

use asupersync::runtime::blocking_pool::BlockingPoolHandle;

use frankensearch_core::generation::EmbeddingSpaceKindV1;
use frankensearch_core::traits::Reranker;
use frankensearch_core::{FusionStrategy, LexicalCandidateBatch};
use frankensearch_fusion::rrf::FusionExplanation;
use frankensearch_fusion::{RrfConfig, rrf_fuse_for_vector_lane};

use super::explanation::{self, RefinementExplanation};
use super::query::ImmutableTextQuery;
use super::refinement::{
    RefinementFusion, RetainedCandidates, admit_pair, checked_lexical, refined_winners,
};
use super::{NativeAnnIndex, checkpoint, hydrate_winners, invalid, join_sources};
use crate::{Cx, Embedder, LexicalRead, ScoredResult, SearchError, SearchResult, VectorHit};

pub(super) mod rerank;
use rerank::{RerankRequest, RerankTextSource};

impl NativeAnnIndex {
    /// Prepare native progressive search without starting inference or retrieval.
    ///
    /// The first `next_phase` retrieves this fast owner plus lexical candidates.
    /// Only a second call starts independent retrieval from the optional quality
    /// owner. Stopping after initial results starts no quality inference. With
    /// no quality arm, the stream yields one initial phase unless an optional
    /// [`NativeProgressiveSearch::with_reranker`] stage is attached. Direct
    /// quality-only retrieval remains [`Self::search_hybrid_quality_text`].
    ///
    /// Generation, producer, space-kind and document-ID joins use the same
    /// admission boundary as [`Self::search_hybrid_refined_text`]. Refinement
    /// uses its exact blend, RRF, raw-score and owner-specific row-index policy,
    /// but reuses the original fast candidate pool and pinned lexical snapshot.
    /// This does not prove a composite lexical/vector generation or change the
    /// default searcher. Graph work remains synchronous on the polling executor.
    ///
    /// A generic lexical reader cannot bind exclusion membership to one
    /// immutable population. Queries containing `-term` or `NOT "phrase"`
    /// therefore fail on the first requested phase, before any source work.
    /// Use a retained native snapshot or built/reopened immutable source cohort
    /// for progressive queries whose exclusions apply to every retrieval tier.
    ///
    /// # Errors
    ///
    /// Refuses invalid admission or overflow of the three-times candidate
    /// budget. Every configured identity is checked even for zero-k requests.
    pub fn search_hybrid_progressive<'a>(
        &'a self,
        cx: &'a Cx,
        fast_embedder: &'a dyn Embedder,
        quality: Option<(&'a Self, &'a dyn Embedder)>,
        lexical: &'a dyn LexicalRead,
        text: &'a str,
        k: usize,
    ) -> SearchResult<NativeProgressiveSearch<'a>> {
        let search = NativeProgressiveSearch {
            fast: self,
            fast_owner: None,
            cx,
            fast_embedder,
            quality,
            deferred_quality: None,
            primary_quality: false,
            quality_owner: None,
            pool: None,
            lexical,
            text,
            immutable_query: None,
            k,
            reranker: None,
            allowed_documents: None,
            #[cfg(feature = "quill")]
            retained_metadata: None,
            candidate_multiplier: 3,
            rrf: RrfConfig::default(),
            quality_weight: 0.7,
            explain: false,
            fast_ef: None,
            quality_ef: None,
            budget: k.checked_mul(3).ok_or_else(|| {
                invalid(
                    "progressive.candidate_budget",
                    "overflow",
                    "three times the requested result count must fit usize",
                )
            })?,
            state: State::Initial,
        };
        search.admit()?;
        Ok(search)
    }

    /// Prepare progressive retrieval whose retained vector owners are safe to
    /// move onto the caller-owned blocking pool between phases.
    ///
    /// Inference, lexical scoring, hydration and reranking retain their ordinary
    /// async ownership. Only native/exact traversal may use the supplied pool.
    /// Scoped queries retain their frozen membership with the worker; the
    /// original source predicate is never reevaluated during traversal.
    ///
    /// # Errors
    ///
    /// Has the same admission and candidate-budget error surface as [`Self::search_hybrid_progressive`].
    pub fn search_hybrid_progressive_with_pool<'a>(
        self: &'a Arc<Self>,
        cx: &'a Cx,
        fast_embedder: &'a dyn Embedder,
        quality: Option<(&'a Arc<Self>, &'a dyn Embedder)>,
        lexical: &'a dyn LexicalRead,
        text: &'a str,
        k: usize,
        pool: BlockingPoolHandle,
    ) -> SearchResult<NativeProgressiveSearch<'a>> {
        let search = NativeProgressiveSearch {
            fast: self.as_ref(),
            fast_owner: Some(Arc::clone(self)),
            cx,
            fast_embedder,
            quality: quality.map(|(index, embedder)| (index.as_ref(), embedder)),
            deferred_quality: None,
            primary_quality: false,
            quality_owner: quality.map(|(index, _)| Arc::clone(index)),
            pool: Some(pool),
            lexical,
            text,
            immutable_query: None,
            k,
            reranker: None,
            allowed_documents: None,
            #[cfg(feature = "quill")]
            retained_metadata: None,
            candidate_multiplier: 3,
            rrf: RrfConfig::default(),
            quality_weight: 0.7,
            explain: false,
            fast_ef: None,
            quality_ef: None,
            budget: k.checked_mul(3).ok_or_else(|| {
                invalid(
                    "progressive.candidate_budget",
                    "overflow",
                    "three times the requested result count must fit usize",
                )
            })?,
            state: State::Initial,
        };
        search.admit()?;
        Ok(search)
    }
}

/// Actual returned candidate counts, not graph visits or corpus-coverage claims.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NativePhaseCandidates {
    /// Candidates retrieved from the retained fast owner.
    pub fast: usize,
    /// Candidates independently retrieved from the retained quality owner.
    pub quality: usize,
    /// Candidates in the original pinned lexical scoring batch.
    pub lexical: usize,
}

/// A requested phase of caller-owned native progressive retrieval.
#[derive(Debug)]
pub enum NativeSearchPhase {
    /// The selected primary tier plus lexical results, before any later stage.
    /// Direct quality queries retain quality scores and candidate provenance.
    Initial {
        /// Hydrated winners in fused rank order.
        results: Vec<ScoredResult>,
        /// Observed candidate counts for the owner actually queried.
        candidates: NativePhaseCandidates,
    },
    /// Winners after independent quality retrieval and candidate union.
    Refined {
        /// Hydrated winners; these may include documents outside the fast pool.
        results: Vec<ScoredResult>,
        /// Counts from retained fast/lexical pools and the new quality pool.
        candidates: NativePhaseCandidates,
    },
    /// A non-cancellation refinement failure; initial results remain valid.
    RefinementFailed {
        /// Original initial results, unchanged by the attempted refinement.
        initial_results: Vec<ScoredResult>,
        /// Failure in admission, quality retrieval, fusion, or hydration.
        error: SearchError,
    },
    /// Final cross-encoder ordering of the retained retrieval candidate window.
    Reranked {
        /// At most the requested `k` winners, with original retrieval evidence.
        /// An attached explanation describes the retrieval score and phase;
        /// `rerank_score` separately records the score used for this ordering.
        results: Vec<ScoredResult>,
        /// Counts from the retrieval phase, not cross-encoder model calls.
        candidates: NativePhaseCandidates,
        /// Number of candidate documents that had text and were scored.
        evaluated: usize,
    },
    /// Non-cancellation rerank failure; the last displayed results remain valid.
    RerankFailed {
        /// The previous displayed page, unchanged by the failed rerank.
        previous_results: Vec<ScoredResult>,
        /// Model availability, response admission, or inference failure.
        error: SearchError,
    },
}

struct PendingRefinement {
    fast: RetainedCandidates<VectorHit>,
    batch: LexicalCandidateBatch,
    initial_results: Vec<ScoredResult>,
}

struct PendingRerank {
    results: Vec<ScoredResult>,
    candidates: NativePhaseCandidates,
    // Retain the scoring snapshot through text resolution and model inference.
    // The caller's text resolver must itself select the same document versions.
    _batch: LexicalCandidateBatch,
}

enum State {
    Initial,
    Refine(PendingRefinement),
    Rerank(PendingRerank),
    Done,
}

/// Lazy search retaining the exact fast pool and lexical scoring snapshot.
///
/// Dropping this stream after initial results starts no quality work. Dropping
/// a *polled, still-pending* `next_phase` future permanently finishes the stream
/// and releases its in-flight work and snapshot pin. Subsequent calls return
/// `None` rather than retrying inference, traversal, or lexical retrieval.
/// Dropping an unpolled future starts no phase and leaves the stream unchanged.
///
/// There are no detached tasks or hidden runtimes. Cancellation checkpoints
/// surround synchronous graph work; no preemptive interruption or implicit
/// quality timeout is claimed. A provider cancellation propagates as `Err`,
/// never as a successful refinement or a `RefinementFailed` degradation.
///
/// Construct with [`NativeAnnIndex::search_hybrid_progressive`].
pub struct NativeProgressiveSearch<'a> {
    fast: &'a NativeAnnIndex,
    fast_owner: Option<Arc<NativeAnnIndex>>,
    cx: &'a Cx,
    fast_embedder: &'a dyn Embedder,
    quality: Option<(&'a NativeAnnIndex, &'a dyn Embedder)>,
    // An admitted snapshot can pin the quality owner before its provider loads.
    deferred_quality: Option<&'a Arc<NativeAnnIndex>>,
    // Set only after an admitted composite reader selects its quality owner.
    // This changes provenance, never the producer or owner admission boundary.
    primary_quality: bool,
    quality_owner: Option<Arc<NativeAnnIndex>>,
    pool: Option<BlockingPoolHandle>,
    lexical: &'a dyn LexicalRead,
    text: &'a str,
    immutable_query: Option<ImmutableTextQuery>,
    k: usize,
    budget: usize,
    candidate_multiplier: usize,
    rrf: RrfConfig,
    quality_weight: f32,
    explain: bool,
    fast_ef: Option<usize>,
    quality_ef: Option<usize>,
    reranker: Option<RerankRequest<'a>>,
    // Installed only by the built-cohort scope adapter, together with its
    // filtered lexical reader. None preserves the ordinary unscoped path.
    allowed_documents: Option<Arc<BTreeSet<String>>>,
    // Only the admitted composite-generation reader can supply source metadata
    // for vector-only winners. A generic lexical scoring pin cannot do so.
    #[cfg(feature = "quill")]
    retained_metadata: Option<&'a crate::native_ann::generation::CompositeReaders>,
    state: State,
}

impl<'a> NativeProgressiveSearch<'a> {
    #[cfg(feature = "quill")]
    pub(in crate::native_ann) fn with_deferred_quality(
        mut self,
        owner: &'a Arc<NativeAnnIndex>,
    ) -> Self {
        self.deferred_quality = Some(owner);
        self
    }

    /// Bind the provider for a retained snapshot's deferred quality tier.
    /// The first phase needs only the fast producer. Call this before polling
    /// refinement to reuse its complete fast and lexical candidate pools.
    ///
    /// # Errors
    /// Refuses cancellation, an unrequested or already bound provider, or any
    /// disagreement with either retained owner or the two-tier identity contract.
    #[cfg(feature = "quill")]
    pub fn bind_deferred_quality(&mut self, producer: &'a dyn Embedder) -> SearchResult<()> {
        let owner = self.deferred_quality.ok_or_else(|| {
            invalid(
                "progressive.quality",
                "not_deferred",
                "no retained quality owner awaits a provider",
            )
        })?;
        admit_pair(self.cx, self.fast, self.fast_embedder, (owner, producer))?;
        self.quality = Some((owner, producer));
        self.quality_owner = Some(Arc::clone(owner));
        self.deferred_quality = None;
        Ok(())
    }

    #[cfg(feature = "quill")]
    pub(in crate::native_ann) fn with_quality_primary(mut self) -> Self {
        debug_assert!(self.quality.is_none());
        self.primary_quality = true;
        self
    }

    // Only complete immutable source wrappers may opt in. A generic lexical
    // reader cannot promise the same membership through multiple searches.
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

    #[cfg(feature = "quill")]
    pub(in crate::native_ann) fn with_retained_metadata(
        mut self,
        source: &'a crate::native_ann::generation::CompositeReaders,
    ) -> Self {
        self.retained_metadata = Some(source);
        self.with_immutable_query()
    }

    /// Capture score explanations for every requested retrieval phase.
    ///
    /// Disabled by default. When enabled, each returned result carries the
    /// actual source scores and weighted RRF contributions. Refined results
    /// also describe normalization over the complete supplemented tier pools
    /// and their intermediate blend. Explanations add no provider inference,
    /// retrieval, or lexical calls and do not change ranking or candidate budgets.
    ///
    /// Rank movement compares the retained Initial and Refined result windows,
    /// including any configured rerank window. A newly entering document that
    /// was outside the retained Initial window has no invented initial rank.
    /// Lexical components contain aggregate scores; term details remain empty
    /// unless the caller fills them from the same retained lexical reader.
    ///
    /// Reranking preserves the retrieval explanation and its phase, score and
    /// rank movement. Its separate `rerank_score` determines the final order;
    /// no reranker logit or probability is inferred from that score.
    ///
    /// # Errors
    /// Refuses cancellation or a query whose first phase has already started.
    pub fn with_explanations(mut self, enabled: bool) -> SearchResult<Self> {
        self.configure()?;
        self.explain = enabled;
        Ok(self)
    }

    /// Set the fusion policy for BOTH Initial and Refined before either starts.
    ///
    /// Defaults are the existing RRF policy and 0.7 quality blend. `rrf` is
    /// owned by this query, so later caller configuration cannot change a phase.
    /// Its semantic weight also weights a hash-control vector lane without
    /// relabelling that lane. Every source weight must be strictly positive;
    /// zero is not a way to disable a required provider or its admission checks.
    ///
    /// The quality weight applies to candidates with evidence in BOTH owners.
    /// A candidate below one tier's retrieval cutoff is scored there before
    /// blending. Genuinely one-sided candidates keep their normalized score, including at 0 and 1,
    /// as in the existing union-preserving blend. Raw scores, physical rows and
    /// required-quality failure behavior do not change with weighting.
    ///
    /// # Errors
    /// Refuses cancellation, started queries, non-finite/out-of-range policy,
    /// or a maximum two-source RRF score outside public f32 result precision.
    pub fn with_fusion(mut self, rrf: RrfConfig, quality_weight: f32) -> SearchResult<Self> {
        self.configure()?;
        if !quality_weight.is_finite() || !(0.0..=1.0).contains(&quality_weight) {
            return Err(invalid(
                "progressive.quality_weight",
                "out-of-range",
                "quality blend weight must be finite and between zero and one",
            ));
        }
        if !rrf.k.is_finite()
            || rrf.k < 0.0
            || !rrf.lexical_weight.is_finite()
            || rrf.lexical_weight <= 0.0
            || !rrf.semantic_weight.is_finite()
            || rrf.semantic_weight <= 0.0
        {
            return Err(invalid(
                "progressive.rrf",
                "invalid",
                "RRF K must be finite and nonnegative, and source weights finite and positive",
            ));
        }
        let first_rank = 1.0 / (rrf.k + 1.0);
        let maximum_score = first_rank * rrf.lexical_weight + first_rank * rrf.semantic_weight;
        if !maximum_score.is_finite() || maximum_score > f64::from(f32::MAX) {
            return Err(invalid(
                "progressive.rrf",
                "score-overflow",
                "the maximum fused score must fit the public f32 result",
            ));
        }
        self.rrf = rrf;
        self.quality_weight = quality_weight;
        Ok(self)
    }

    /// Request `multiplier * max(k, rerank_window)` candidates from EACH source.
    ///
    /// The default is three. This is independent of the displayed page size and
    /// may change both pool-local normalization and final ranking. Configuring
    /// the reranker before or after this method produces the same budget.
    /// Scoped retrieval retains its own eligible-candidate and widening rules.
    /// This bounds requested hits, not graph visits or provider peak memory.
    ///
    /// # Errors
    /// Refuses zero, checked-arithmetic overflow, cancellation or a started query.
    pub fn with_candidate_multiplier(mut self, multiplier: usize) -> SearchResult<Self> {
        self.configure()?;
        if multiplier == 0 {
            return Err(invalid(
                "progressive.candidate_multiplier",
                "zero",
                "candidate multiplier must be positive",
            ));
        }
        self.budget = self
            .result_window()
            .checked_mul(multiplier)
            .ok_or_else(|| {
                invalid(
                    "progressive.candidate_budget",
                    "overflow",
                    "the configured candidate budget must fit usize",
                )
            })?;
        self.candidate_multiplier = multiplier;
        Ok(self)
    }

    /// Override the fast and quality native graph beams independently.
    ///
    /// None uses that owner's admitted default. The existing search policy
    /// raises a beam to its requested-hit floor, caps it at physical row count,
    /// and widens it on filtered underfill. Exact owners still ignore the beam.
    /// These settings do not rebuild graphs, alter source counts or certify ANN
    /// recall. Every configured provider is still independently admitted.
    ///
    /// # Errors
    /// Refuses a zero beam, cancellation or configuration after a phase starts.
    pub fn with_beam_widths(
        mut self,
        fast: Option<usize>,
        quality: Option<usize>,
    ) -> SearchResult<Self> {
        self.configure()?;
        if fast == Some(0) || quality == Some(0) {
            return Err(invalid(
                "progressive.beam",
                "zero",
                "an explicit graph beam must be positive",
            ));
        }
        self.fast_ef = fast;
        self.quality_ef = quality;
        Ok(self)
    }

    fn configure(&self) -> SearchResult<()> {
        checkpoint(self.cx, "native_ann.progressive_configuration")?;
        if !matches!(self.state, State::Initial) {
            return Err(invalid(
                "progressive.configuration",
                "started",
                "query policy must be fixed before requesting its first phase",
            ));
        }
        Ok(())
    }

    #[cfg(feature = "quill")]
    pub(in crate::native_ann) fn with_allowed_documents(
        self,
        allowed: &BTreeSet<String>,
    ) -> SearchResult<Self> {
        self.with_allowed_documents_arc(Arc::new(allowed.clone()))
    }

    #[cfg(feature = "quill")]
    pub(in crate::native_ann) fn with_allowed_documents_arc(
        mut self,
        allowed: Arc<BTreeSet<String>>,
    ) -> SearchResult<Self> {
        checkpoint(self.cx, "native_ann.scope.configure")?;
        if !matches!(self.state, State::Initial) {
            return Err(invalid(
                "scope.configuration",
                "started",
                "scope membership must be frozen before the first phase",
            ));
        }
        self.allowed_documents = Some(allowed);
        Ok(self.with_immutable_query())
    }

    fn owned_index(&self, index: &NativeAnnIndex) -> Option<Arc<NativeAnnIndex>> {
        self.fast_owner
            .as_ref()
            .filter(|owner| std::ptr::eq(owner.as_ref(), index))
            .cloned()
            .or_else(|| {
                self.quality_owner
                    .as_ref()
                    .filter(|owner| std::ptr::eq(owner.as_ref(), index))
                    .cloned()
            })
    }

    async fn search_tier(
        &self,
        index: &NativeAnnIndex,
        embedder: &dyn Embedder,
        ef: Option<usize>,
    ) -> SearchResult<RetainedCandidates<VectorHit>> {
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
            .map(|query| Arc::clone(&query.excluded))
            .filter(|ids| !ids.is_empty());
        let budget = allowed
            .as_ref()
            .map_or(self.budget, |ids| self.budget.min(ids.len()));
        let accept = move |id: &str| {
            allowed.as_ref().is_none_or(|ids| ids.contains(id))
                && excluded.as_ref().is_none_or(|ids| !ids.contains(id))
        };
        index
            .retrieve_candidates(
                self.cx,
                embedder,
                self.semantic_text(),
                budget,
                ef,
                self.owned_index(index).zip(self.pool.clone()),
                accept,
            )
            .await
    }

    /// Add a lazy final cross-encoder stage before requesting the first phase.
    ///
    /// `top_k` bounds the rerank window, independently of the displayed page.
    /// Retrieval budgets expand to the configured multiplier times
    /// `max(k, top_k)` (three by default) so reranking can
    /// promote candidates outside the initial page. Enabling this option may
    /// therefore change initial fusion relative to a smaller, unreranked query.
    /// Only requesting the final phase resolves text or calls the reranker;
    /// abandoning earlier phases incurs no cross-encoder inference.
    ///
    /// `text_fn` must resolve text from the same document versions as retrieval,
    /// for example by capturing the consumer's immutable source snapshot. This
    /// API retains the lexical scoring pin, but cannot prove the provenance of
    /// an arbitrary closure. Missing text skips that candidate. When no text is
    /// available, the final `next_phase` returns `None`, not a fabricated rerank.
    ///
    /// A failed quality refinement still permits reranking the retained initial
    /// pool. Inference is caller-owned and cancellation/drop is terminal. Raw
    /// retrieval scores and their explanations are preserved; `rerank_score`
    /// records the new ordering signal. No model is downloaded or substituted.
    ///
    /// # Errors
    ///
    /// Refuses zero/overflowing budgets, cancellation, or configuration after
    /// a phase has started. Model availability is checked only at the final phase.
    pub fn with_reranker(
        self,
        reranker: &'a dyn Reranker,
        text_fn: &'a (dyn Fn(&str) -> Option<String> + Send + Sync),
        top_k: usize,
    ) -> SearchResult<Self> {
        self.configure_reranker(Some(reranker), RerankTextSource::Callback(text_fn), top_k)
    }

    /// Rerank lazily using bounded source from this query's retained generation.
    ///
    /// Snapshot, preview and scoped generation queries carry a private binding
    /// to their admitted Quill source. This method uses that binding rather than
    /// accepting a text resolver or reopening an original source path. Only the
    /// final rerank candidate window is read, after retrieval and filtering;
    /// configuring or abandoning earlier phases exports no source documents and
    /// starts no reranker inference. Fusion, candidate and beam settings remain
    /// independently configurable before the first phase.
    ///
    /// `max_source_bytes` bounds the aggregate stored ID, content, title and
    /// canonical metadata payloads of those candidates, checked before copying
    /// their fields. Only content is submitted to the reranker. Zero permits an
    /// empty final window but refuses any nonempty source. The bound excludes
    /// parsed allocations, reader caches and process RSS.
    ///
    /// Every candidate must have a complete valid source document. Missing or
    /// corrupt fields and exhausted source budgets produce `RerankFailed` with
    /// the prior page unchanged; `collect` returns the error. They never become
    /// a missing-text skip or an incomplete successful rerank. Cancellation and
    /// dropping a pending phase retain the ordinary terminal semantics.
    ///
    /// # Errors
    /// Refuses a query without retained generation source, cancellation, an
    /// already-started phase, or a zero/overflowing rerank window. Source and
    /// provider errors are evaluated only when the final phase is requested.
    #[cfg(feature = "quill")]
    pub fn with_retained_reranker(
        self,
        reranker: &'a dyn Reranker,
        window: usize,
        max_source_bytes: usize,
    ) -> SearchResult<Self> {
        self.configure_retained_reranker(Some(reranker), window, max_source_bytes)
    }

    /// Reserve a retained-source rerank window before retrieval, without
    /// requiring a loaded model. The window expands each retrieval arm just
    /// as [`Self::with_retained_reranker`] does. A caller may then deliver the
    /// retrieval pages before acquiring the provider for the final phase.
    ///
    /// # Errors
    /// Refuses invalid budgets, cancellation, missing source or a started
    /// iterator. A runnable final phase without a bound provider fails.
    #[cfg(feature = "quill")]
    pub fn with_deferred_retained_reranker(
        self,
        window: usize,
        max_source_bytes: usize,
    ) -> SearchResult<Self> {
        self.configure_retained_reranker(None, window, max_source_bytes)
    }

    /// Bind the reserved reranker after the last retrieval phase, before
    /// polling the final stage. Abandoning retrieval does not require a model.
    ///
    /// # Errors
    /// Refuses cancellation, a duplicate binding, or a query that has no
    /// deferred final phase ready to execute.
    #[cfg(feature = "quill")]
    pub fn bind_deferred_reranker(&mut self, model: &'a dyn Reranker) -> SearchResult<()> {
        checkpoint(self.cx, "native_ann.rerank_configuration")?;
        let pending = self
            .reranker
            .as_mut()
            .filter(|request| request.reranker.is_none());
        if matches!(self.state, State::Rerank(_))
            && let Some(request) = pending
        {
            request.reranker = Some(model);
            return Ok(());
        }
        Err(invalid(
            "rerank.configuration",
            "not-awaiting-provider",
            "bind a deferred provider once after the last retrieval phase",
        ))
    }

    #[cfg(feature = "quill")]
    fn configure_retained_reranker(
        self,
        reranker: Option<&'a dyn Reranker>,
        window: usize,
        max_source_bytes: usize,
    ) -> SearchResult<Self> {
        checkpoint(self.cx, "native_ann.rerank_configuration")?;
        let source = self.retained_metadata.ok_or_else(|| {
            invalid(
                "rerank.source",
                "retained-generation-required",
                "retained-source reranking requires an admitted generation query",
            )
        })?;
        self.configure_reranker(
            reranker,
            RerankTextSource::Retained {
                source,
                max_source_bytes,
            },
            window,
        )
    }

    fn configure_reranker(
        mut self,
        reranker: Option<&'a dyn Reranker>,
        source: RerankTextSource<'a>,
        top_k: usize,
    ) -> SearchResult<Self> {
        checkpoint(self.cx, "native_ann.rerank_configuration")?;
        if !matches!(self.state, State::Initial) || top_k == 0 {
            return Err(invalid(
                "rerank.configuration",
                "started-or-empty-window",
                "attach a positive rerank window before requesting any phase",
            ));
        }
        self.budget = self
            .k
            .max(top_k)
            .checked_mul(self.candidate_multiplier)
            .ok_or_else(|| {
                invalid(
                    "rerank.candidate_budget",
                    "overflow",
                    "rerank retrieval budget must fit usize",
                )
            })?;
        self.reranker = Some(RerankRequest {
            reranker,
            text: source,
            limit: top_k,
        });
        Ok(self)
    }

    /// Whether every phase finished or a polled phase was abandoned.
    #[must_use]
    pub const fn is_finished(&self) -> bool {
        matches!(self.state, State::Done)
    }

    /// Execute every configured phase and return only the final successful page.
    ///
    /// This consumes an unstarted query with all of its configured fusion,
    /// candidate, beam and scope settings. Missing rerank text keeps the last
    /// valid retrieval page. Use `next_phase` instead for early delivery and
    /// explicit degradation pages.
    ///
    /// # Errors
    /// Propagates any required phase failure or cancellation, including errors
    /// carried by RefinementFailed/RerankFailed; it never silently returns an
    /// earlier page as successful refinement. Refuses an already-started query.
    pub async fn collect(mut self) -> SearchResult<Vec<ScoredResult>> {
        self.configure()?;
        let mut page = Vec::new();
        while let Some(phase) = self.next_phase().await? {
            page = match phase {
                NativeSearchPhase::Initial { results, .. }
                | NativeSearchPhase::Refined { results, .. }
                | NativeSearchPhase::Reranked { results, .. } => results,
                NativeSearchPhase::RefinementFailed { error, .. }
                | NativeSearchPhase::RerankFailed { error, .. } => return Err(error),
            };
        }
        Ok(page)
    }

    /// Compute one requested phase, then finish permanently after the last.
    ///
    /// # Errors
    ///
    /// Initial failures and any cancellation propagate directly. After initial
    /// success, other stage failures carry the preceding results. Optional
    /// reranking follows quality success or non-cancellation failure. Every
    /// returned `Err` leaves this stream finished.
    pub async fn next_phase(&mut self) -> SearchResult<Option<NativeSearchPhase>> {
        // Own the phase before the first suspension. Cancellation by dropping
        // this future cannot leave a runnable copy of the work in the stream.
        match std::mem::replace(&mut self.state, State::Done) {
            State::Done => Ok(None),
            State::Initial => self.initial().await.map(Some),
            State::Refine(pending) => self.refine(pending).await.map(Some),
            State::Rerank(pending) => self.rerank(pending).await,
        }
    }

    fn admit(&self) -> SearchResult<bool> {
        if let Some(quality) = self.quality {
            return admit_pair(self.cx, self.fast, self.fast_embedder, quality);
        }
        checkpoint(self.cx, "native_ann.progressive_admission")?;
        let identity = self.fast.admit_embedder(self.cx, self.fast_embedder)?;
        // Classify the same admitted reference, not a second provider call.
        Ok(matches!(
            identity.space.kind,
            EmbeddingSpaceKindV1::HashControl
        ))
    }

    async fn initial(&mut self) -> SearchResult<NativeSearchPhase> {
        let is_hash = self.admit()?;
        if self.immutable_query.is_none() {
            super::query::reject_unbound_exclusions(self.cx, self.text)?;
        }
        if self.k == 0
            || self
                .allowed_documents
                .as_ref()
                .is_some_and(|allowed| allowed.is_empty())
        {
            return Ok(NativeSearchPhase::Initial {
                results: Vec::new(),
                candidates: NativePhaseCandidates::default(),
            });
        }
        if let Some(query) = &mut self.immutable_query {
            query.prepare(self.cx, self.lexical).await?;
        }
        let (fast, batch) = join_sources(
            self.cx,
            self.search_tier(
                self.fast,
                self.fast_embedder,
                if self.primary_quality {
                    self.quality_ef
                } else {
                    self.fast_ef
                },
            ),
            self.lexical_candidates(),
        )
        .await?;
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
        let fused = rrf_fuse_for_vector_lane(
            batch.results(),
            &fast.hits,
            self.result_window(),
            0,
            &self.rrf,
            is_hash,
        );
        let explanations = if self.explain {
            let fusion = FusionExplanation::new(
                FusionStrategy::Rrf,
                batch.results(),
                &fast.hits,
                &[],
                0.0,
                &self.rrf,
            );
            Some(explanation::initial(
                self.cx,
                &fused,
                &fusion,
                explanation::model_id(self.fast),
                is_hash,
                self.primary_quality,
            )?)
        } else {
            None
        };
        let mut results = hydrate_winners(self.cx, self.lexical, fused, &batch).await?;
        #[cfg(feature = "quill")]
        if let Some(source) = self.retained_metadata {
            source.hydrate_vector_metadata(self.cx, &mut results)?;
        }
        #[cfg(feature = "quill")]
        if self.primary_quality {
            crate::native_ann::builder::scope::quality_provenance(self.cx, &mut results)?;
        }
        if let Some(explanations) = explanations {
            explanation::attach(self.cx, &mut results, explanations)?;
        }
        checkpoint(self.cx, "native_ann.progressive_initial_complete")?;
        if self.quality.is_some() || self.deferred_quality.is_some() {
            self.state = State::Refine(PendingRefinement {
                fast,
                batch,
                initial_results: results.clone(),
            });
            results.truncate(self.k);
        } else {
            results = self.finish_retrieval(results, candidates, batch);
        }
        Ok(NativeSearchPhase::Initial {
            results,
            candidates,
        })
    }

    async fn refine(&mut self, pending: PendingRefinement) -> SearchResult<NativeSearchPhase> {
        match self.refined_results(&pending).await {
            Ok((results, candidates)) => {
                let results = self.finish_retrieval(results, candidates, pending.batch);
                Ok(NativeSearchPhase::Refined {
                    results,
                    candidates,
                })
            }
            Err(error) => {
                checkpoint(self.cx, "native_ann.progressive_failure")?;
                if matches!(error, SearchError::Cancelled { .. }) {
                    return Err(error);
                }
                let candidates = NativePhaseCandidates {
                    fast: pending.fast.hits.len(),
                    quality: 0,
                    lexical: pending.batch.results().len(),
                };
                let initial_results =
                    self.finish_retrieval(pending.initial_results, candidates, pending.batch);
                Ok(NativeSearchPhase::RefinementFailed {
                    initial_results,
                    error,
                })
            }
        }
    }

    async fn refined_results(
        &self,
        pending: &PendingRefinement,
    ) -> SearchResult<(Vec<ScoredResult>, NativePhaseCandidates)> {
        let is_hash = self.admit()?;
        let (quality, embedder) = self.quality.ok_or_else(|| {
            invalid(
                "progressive.quality",
                "missing",
                "refinement requires its admitted arm",
            )
        })?;
        let mut quality_hits = self.search_tier(quality, embedder, self.quality_ef).await?;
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
                self.owned_index(self.fast).zip(self.pool.clone()),
            ),
            quality.supplement_candidates(
                self.cx,
                &quality_hits,
                &pending.fast.hits,
                self.owned_index(quality).zip(self.pool.clone()),
            ),
        )
        .await?;
        // Keep the original Initial pool and its actual retrieval count intact
        // if later hydration fails. Supplemental observations are score evidence.
        let mut fast_hits = pending.fast.hits.clone();
        fast_hits.extend(fast_supplement);
        quality_hits.hits.extend(quality_supplement);
        let results = refined_winners(
            self.cx,
            self.lexical,
            &pending.batch,
            &fast_hits,
            &quality_hits.hits,
            self.result_window(),
            RefinementFusion {
                quality_weight: self.quality_weight,
                rrf: &self.rrf,
                is_hash,
                explain: self.explain.then(|| RefinementExplanation {
                    fast_model: explanation::model_id(self.fast),
                    quality_model: explanation::model_id(quality),
                    initial_results: &pending.initial_results,
                }),
            },
        )
        .await?;
        #[cfg(feature = "quill")]
        let results = {
            let mut results = results;
            if let Some(source) = self.retained_metadata {
                source.hydrate_vector_metadata(self.cx, &mut results)?;
            }
            results
        };
        checkpoint(self.cx, "native_ann.progressive_refined_complete")?;
        Ok((results, candidates))
    }

    fn result_window(&self) -> usize {
        self.reranker
            .map_or(self.k, |request| self.k.max(request.limit))
    }

    fn finish_retrieval(
        &mut self,
        mut results: Vec<ScoredResult>,
        candidates: NativePhaseCandidates,
        batch: LexicalCandidateBatch,
    ) -> Vec<ScoredResult> {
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

    async fn rerank(&self, pending: PendingRerank) -> SearchResult<Option<NativeSearchPhase>> {
        let request = self.reranker.as_ref().ok_or_else(|| {
            invalid(
                "rerank.configuration",
                "missing",
                "a queued rerank must retain its provider",
            )
        })?;
        match request
            .plan(self.cx, self.semantic_text(), &pending.results)
            .await
        {
            Ok(Some(plan)) => {
                let evaluated = plan.evaluated;
                let mut results = plan.apply(pending.results, |result| result);
                results.truncate(self.k);
                checkpoint(self.cx, "native_ann.rerank_complete")?;
                Ok(Some(NativeSearchPhase::Reranked {
                    results,
                    candidates: pending.candidates,
                    evaluated,
                }))
            }
            Ok(None) => Ok(None),
            Err(error) => {
                checkpoint(self.cx, "native_ann.rerank_failure")?;
                if matches!(error, SearchError::Cancelled { .. }) {
                    return Err(error);
                }
                let mut previous_results = pending.results;
                previous_results.truncate(self.k);
                Ok(Some(NativeSearchPhase::RerankFailed {
                    previous_results,
                    error,
                }))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    mod explanation_tests;

    use super::*;
    use std::future::Future;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::task::{Context, Poll, Waker};

    use frankensearch_core::LexicalHydrationContext;
    use frankensearch_core::generation::{
        ArtifactGenerationIdentityV1, EmbeddingArtifactIdentityV1, EmbeddingIdentityBundleV1,
        QuantizationFormat,
    };
    use frankensearch_core::traits::{IdentityBoundEmbedding, ModelCategory, SearchFuture};
    use frankensearch_index::native_hnsw::HnswParams;
    use frankensearch_index::{FsviV2IdentityBinding, ValidatedFsviBytes, VectorIndex};

    use crate::ScoreSource;

    #[derive(Clone, Copy)]
    enum Reply {
        Correct,
        Failed,
        Cancelled,
        Pending,
        ForeignProducer,
    }

    struct Provider {
        identity: EmbeddingIdentityBundleV1,
        foreign_identity: EmbeddingIdentityBundleV1,
        advertise_foreign: AtomicBool,
        calls: AtomicUsize,
        drops: AtomicUsize,
        reply: Reply,
    }

    impl Provider {
        fn new(name: &str, dimension: u32) -> Self {
            // Synthetic semantic-shaped fixture, not evidence of a real model.
            let mut identity = EmbeddingIdentityBundleV1::explicit_test_model(name, dimension);
            identity.space.kind = EmbeddingSpaceKindV1::Semantic;
            identity.space.hash_control = None;
            identity.space.artifact_manifest_fingerprint = "a".repeat(64);
            identity.space.artifacts = vec![EmbeddingArtifactIdentityV1 {
                role: "weights".to_owned(),
                sha256: "b".repeat(64),
                size: 1,
            }];
            identity.producer.space_fingerprint = identity.space.fingerprint();
            identity.validate().unwrap();
            let mut foreign_identity = identity.clone();
            foreign_identity.producer.backend = "foreign-backend".to_owned();
            Self {
                identity,
                foreign_identity,
                advertise_foreign: AtomicBool::new(false),
                calls: AtomicUsize::new(0),
                drops: AtomicUsize::new(0),
                reply: Reply::Correct,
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
            Box::pin(async move {
                let mut values = vec![0.0; self.dimension()];
                values[0] = 1.0;
                Ok(values)
            })
        }

        fn embed_bound<'a>(
            &'a self,
            cx: &'a Cx,
            text: &'a str,
        ) -> SearchFuture<'a, IdentityBoundEmbedding> {
            Box::pin(async move {
                self.calls.fetch_add(1, Ordering::SeqCst);
                let _guard = DropCount(&self.drops);
                let identity = match self.reply {
                    Reply::Correct => self.identity.clone(),
                    Reply::ForeignProducer => self.foreign_identity.clone(),
                    Reply::Failed => {
                        return Err(invalid("test.provider", "failed", "provider failed"));
                    }
                    Reply::Cancelled => {
                        return Err(SearchError::Cancelled {
                            phase: "test.provider".to_owned(),
                            reason: "provider cancelled".to_owned(),
                        });
                    }
                    Reply::Pending => return std::future::pending().await,
                };
                Ok(IdentityBoundEmbedding {
                    values: self.embed(cx, text).await?,
                    identity,
                })
            })
        }

        fn identity(&self) -> SearchResult<&EmbeddingIdentityBundleV1> {
            Ok(if self.advertise_foreign.load(Ordering::SeqCst) {
                &self.foreign_identity
            } else {
                &self.identity
            })
        }

        fn id(&self) -> &str {
            &self.identity.space.logical_model_id
        }

        fn model_name(&self) -> &str {
            self.id()
        }

        fn dimension(&self) -> usize {
            usize::try_from(self.identity.space.dimension).unwrap()
        }

        fn is_ready(&self) -> bool {
            true
        }

        fn is_semantic(&self) -> bool {
            true
        }

        fn category(&self) -> ModelCategory {
            ModelCategory::TransformerEmbedder
        }
    }

    struct Lexical {
        ids: Vec<&'static str>,
        calls: AtomicUsize,
        hydration_calls: AtomicUsize,
        hydration_drops: AtomicUsize,
        snapshot: Arc<usize>,
        current_generation: AtomicUsize,
        pending_search: bool,
        refinement_hydration: Reply,
    }

    impl Lexical {
        fn new(ids: &[&'static str]) -> Self {
            Self {
                ids: ids.to_vec(),
                calls: AtomicUsize::new(0),
                hydration_calls: AtomicUsize::new(0),
                hydration_drops: AtomicUsize::new(0),
                snapshot: Arc::new(1),
                current_generation: AtomicUsize::new(1),
                pending_search: false,
                refinement_hydration: Reply::Correct,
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
                if self.pending_search {
                    std::future::pending::<()>().await;
                }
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
                let results = self.search(cx, text, limit).await?;
                self.current_generation.store(2, Ordering::SeqCst);
                Ok(LexicalCandidateBatch::deferred(
                    results,
                    LexicalHydrationContext::new(
                        "native-progressive-test",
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
                let call = self.hydration_calls.fetch_add(1, Ordering::SeqCst);
                let _guard = DropCount(&self.hydration_drops);
                let pin = context
                    .and_then(LexicalHydrationContext::downcast_ref::<Arc<usize>>)
                    .filter(|pin| Arc::ptr_eq(pin, &self.snapshot))
                    .ok_or_else(|| invalid("test.snapshot", "foreign", "wrong snapshot"))?;
                for result in results {
                    if result.lexical_score.is_some() {
                        result.metadata = Some(Arc::new(serde_json::json!({"generation": **pin})));
                    }
                }
                if call > 0 {
                    match self.refinement_hydration {
                        Reply::Pending => return std::future::pending().await,
                        Reply::Failed => {
                            return Err(invalid("test.hydration", "failed", "partial hydration"));
                        }
                        Reply::Cancelled => {
                            return Err(SearchError::Cancelled {
                                phase: "test.hydration".to_owned(),
                                reason: "cancelled after writing partial metadata".to_owned(),
                            });
                        }
                        Reply::Correct | Reply::ForeignProducer => {}
                    }
                }
                Ok(())
            })
        }

        fn doc_count(&self) -> SearchResult<usize> {
            Ok(self.ids.len())
        }
    }

    fn generation() -> ArtifactGenerationIdentityV1 {
        ArtifactGenerationIdentityV1::new(1, [0x61; 16]).unwrap()
    }

    fn native_index(
        cx: &Cx,
        provider: &Provider,
        generation: ArtifactGenerationIdentityV1,
        rows: &[(&str, &[f32])],
    ) -> NativeAnnIndex {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tier.fsvi");
        let mut bundle = provider.identity.clone();
        bundle.storage.format = "fsvi-v2".to_owned();
        bundle.storage.quantization = QuantizationFormat::F32;
        bundle.storage.endianness = "little-endian".to_owned();
        let binding = FsviV2IdentityBinding::new(generation, bundle.freeze().unwrap()).unwrap();
        let mut writer = VectorIndex::create_v2(&path, binding.clone()).unwrap();
        for &(id, values) in rows {
            writer.write_record(id, values).unwrap();
        }
        writer.finish().unwrap();
        let bytes: Arc<[u8]> = std::fs::read(path).unwrap().into();
        let owner = Arc::new(ValidatedFsviBytes::from_arc(bytes, &binding).unwrap());
        NativeAnnIndex::build(cx, owner, HnswParams::default(), 7).unwrap()
    }

    fn fast_index(cx: &Cx, provider: &Provider) -> NativeAnnIndex {
        native_index(
            cx,
            provider,
            generation(),
            &[
                ("z-fast", &[1.0, 0.0]),
                ("middle", &[0.8, 0.6]),
                ("near", &[0.6, 0.8]),
                ("a-quality", &[0.0, 1.0]),
            ],
        )
    }

    fn quality_index(cx: &Cx, provider: &Provider) -> NativeAnnIndex {
        native_index(
            cx,
            provider,
            generation(),
            &[
                ("a-quality", &[1.0, 0.0, 0.0]),
                ("near", &[0.0, 1.0, 0.0]),
                ("middle", &[0.0, 0.0, 1.0]),
                ("z-fast", &[-1.0, 0.0, 0.0]),
            ],
        )
    }

    #[test]
    fn configured_defaults_collect_the_existing_refined_page() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let fast = Provider::new("fast", 2);
            let quality = Provider::new("quality", 3);
            let index = fast_index(&cx, &fast);
            let qindex = quality_index(&cx, &quality);
            let lexical = Lexical::new(&["a-quality", "z-fast"]);
            let expected = index
                .search_hybrid_refined_text(&cx, &fast, (&qindex, &quality), &lexical, "query", 3)
                .await
                .unwrap();
            let actual = index
                .search_hybrid_progressive(
                    &cx,
                    &fast,
                    Some((&qindex, &quality)),
                    &lexical,
                    "query",
                    3,
                )
                .unwrap()
                .with_fusion(RrfConfig::default(), 0.7)
                .unwrap()
                .with_candidate_multiplier(3)
                .unwrap()
                .with_beam_widths(None, None)
                .unwrap()
                .collect()
                .await
                .unwrap();
            assert_eq!(
                serde_json::to_value(actual).unwrap(),
                serde_json::to_value(expected).unwrap()
            );
        });
    }

    #[test]
    fn configured_quality_weight_changes_ranking_not_raw_evidence_or_row_space() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let fast = Provider::new("fast", 2);
            let quality = Provider::new("quality", 3);
            let index = fast_index(&cx, &fast);
            let qindex = quality_index(&cx, &quality);
            let lexical = Lexical::new(&[]);
            for (weight, winner) in [(0.0, "z-fast"), (1.0, "a-quality")] {
                let results = index
                    .search_hybrid_progressive(
                        &cx,
                        &fast,
                        Some((&qindex, &quality)),
                        &lexical,
                        "query",
                        4,
                    )
                    .unwrap()
                    .with_fusion(RrfConfig::default(), weight)
                    .unwrap()
                    .with_candidate_multiplier(1)
                    .unwrap()
                    .collect()
                    .await
                    .unwrap();
                assert_eq!(results[0].doc_id, winner);
                assert_eq!(results.len(), 4);
                let a = results
                    .iter()
                    .find(|hit| hit.doc_id == "a-quality")
                    .unwrap();
                assert_eq!(a.fast_score, Some(0.0));
                assert_eq!(a.quality_score, Some(1.0));
                assert_eq!(a.source, ScoreSource::SemanticQuality);
                // Zero is a real fast score, so even at quality weight 1 the
                // index belongs to the contributing fast owner, not to a rank.
                assert_eq!(a.index, Some(2));
                assert_eq!(index.owner.doc_id_at(2).unwrap(), a.doc_id);
                let z = results.iter().find(|hit| hit.doc_id == "z-fast").unwrap();
                assert_eq!(z.fast_score, Some(1.0));
                assert_eq!(z.quality_score, Some(-1.0));
            }
            assert_eq!(fast.calls.load(Ordering::SeqCst), 2);
            assert_eq!(quality.calls.load(Ordering::SeqCst), 2);
        });
    }

    #[test]
    fn configured_rrf_weights_and_k_are_applied_to_both_phases() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let fast = Provider::new("fast", 2);
            let quality = Provider::new("quality", 3);
            let index = fast_index(&cx, &fast);
            let qindex = quality_index(&cx, &quality);
            let lexical = Lexical::new(&["lexical-only"]);
            for (k, expected_score) in [(0.0, 2.0_f32), (60.0, 2.0_f32 / 61.0)] {
                for prefer_lexical in [false, true] {
                    let config = RrfConfig {
                        k,
                        lexical_weight: if prefer_lexical { 2.0 } else { 1.0 },
                        semantic_weight: if prefer_lexical { 1.0 } else { 2.0 },
                        ..RrfConfig::default()
                    };
                    let mut stream = index
                        .search_hybrid_progressive(
                            &cx,
                            &fast,
                            Some((&qindex, &quality)),
                            &lexical,
                            "query",
                            1,
                        )
                        .unwrap()
                        .with_fusion(config, 0.7)
                        .unwrap();
                    let NativeSearchPhase::Initial { results, .. } =
                        stream.next_phase().await.unwrap().unwrap()
                    else {
                        panic!("initial")
                    };
                    assert_eq!(
                        results[0].doc_id,
                        if prefer_lexical {
                            "lexical-only"
                        } else {
                            "z-fast"
                        }
                    );
                    assert_eq!(results[0].score.to_bits(), expected_score.to_bits());
                    let NativeSearchPhase::Refined { results, .. } =
                        stream.next_phase().await.unwrap().unwrap()
                    else {
                        panic!("refined")
                    };
                    assert_eq!(
                        results[0].doc_id,
                        if prefer_lexical {
                            "lexical-only"
                        } else {
                            "a-quality"
                        }
                    );
                    assert_eq!(results[0].score.to_bits(), expected_score.to_bits());
                    if prefer_lexical {
                        assert_eq!(results[0].source, ScoreSource::Lexical);
                        assert!(results[0].index.is_none());
                        assert_eq!(results[0].metadata.as_deref().unwrap()["generation"], 1);
                    } else {
                        assert_eq!(results[0].quality_score, Some(1.0));
                        assert_eq!(results[0].fast_score, Some(0.0));
                        assert_eq!(
                            index
                                .owner
                                .doc_id_at(results[0].index.unwrap() as usize)
                                .unwrap(),
                            results[0].doc_id
                        );
                    }
                }
            }
        });
    }

    #[test]
    fn candidate_multiplier_is_effective_and_independent_of_reranker_configuration_order() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let fast = Provider::new("fast", 2);
            let quality = Provider::new("quality", 3);
            let index = fast_index(&cx, &fast);
            let qindex = quality_index(&cx, &quality);
            let lexical = Lexical::new(&["z-fast", "middle", "near", "a-quality"]);
            for multiplier in [1, 2, 4] {
                let mut stream = index
                    .search_hybrid_progressive(
                        &cx,
                        &fast,
                        Some((&qindex, &quality)),
                        &lexical,
                        "query",
                        1,
                    )
                    .unwrap()
                    .with_candidate_multiplier(multiplier)
                    .unwrap();
                let NativeSearchPhase::Initial {
                    candidates,
                    results,
                } = stream.next_phase().await.unwrap().unwrap()
                else {
                    panic!("initial")
                };
                assert_eq!(results.len(), 1);
                assert_eq!(
                    candidates,
                    NativePhaseCandidates {
                        fast: multiplier,
                        quality: 0,
                        lexical: multiplier
                    }
                );
                let NativeSearchPhase::Refined { candidates, .. } =
                    stream.next_phase().await.unwrap().unwrap()
                else {
                    panic!("refined")
                };
                assert_eq!(
                    candidates,
                    NativePhaseCandidates {
                        fast: multiplier,
                        quality: multiplier,
                        lexical: multiplier
                    }
                );
            }
            let model = CrossEncoder::new(RerankReply::Winner);
            let mut pages = Vec::new();
            for reranker_first in [false, true] {
                let stream = index
                    .search_hybrid_progressive(&cx, &fast, None, &lexical, "query", 1)
                    .unwrap();
                let mut stream = if reranker_first {
                    stream
                        .with_reranker(&model, &source_text, 3)
                        .unwrap()
                        .with_candidate_multiplier(1)
                        .unwrap()
                } else {
                    stream
                        .with_candidate_multiplier(1)
                        .unwrap()
                        .with_reranker(&model, &source_text, 3)
                        .unwrap()
                };
                let NativeSearchPhase::Initial { candidates, .. } =
                    stream.next_phase().await.unwrap().unwrap()
                else {
                    panic!("initial")
                };
                assert_eq!(candidates.fast, 3);
                assert_eq!(candidates.lexical, 3);
                let NativeSearchPhase::Reranked {
                    results, evaluated, ..
                } = stream.next_phase().await.unwrap().unwrap()
                else {
                    panic!("reranked")
                };
                assert_eq!(evaluated, 3);
                assert_eq!(results[0].doc_id, "near");
                pages.push(serde_json::to_value(results).unwrap());
            }
            assert_eq!(pages[0], pages[1]);
        });
    }

    #[test]
    fn invalid_or_overflowing_query_policy_is_not_sanitized_into_default_work() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let fast = Provider::new("fast", 2);
            let index = fast_index(&cx, &fast);
            let lexical = Lexical::new(&[]);
            let fresh = |k| {
                index
                    .search_hybrid_progressive(&cx, &fast, None, &lexical, "query", k)
                    .unwrap()
            };
            for k in [0, 2] {
                for weight in [f32::NAN, f32::INFINITY, -0.1, 1.1] {
                    assert!(fresh(k).with_fusion(RrfConfig::default(), weight).is_err());
                }
                for value in [f64::NAN, f64::INFINITY, -1.0] {
                    assert!(
                        fresh(k)
                            .with_fusion(
                                RrfConfig {
                                    k: value,
                                    ..RrfConfig::default()
                                },
                                0.7
                            )
                            .is_err()
                    );
                }
                for value in [f64::NAN, f64::INFINITY, -1.0, 0.0, f64::MAX] {
                    assert!(
                        fresh(k)
                            .with_fusion(
                                RrfConfig {
                                    lexical_weight: value,
                                    ..RrfConfig::default()
                                },
                                0.7
                            )
                            .is_err()
                    );
                    assert!(
                        fresh(k)
                            .with_fusion(
                                RrfConfig {
                                    semantic_weight: value,
                                    ..RrfConfig::default()
                                },
                                0.7
                            )
                            .is_err()
                    );
                }
                assert!(fresh(k).with_candidate_multiplier(0).is_err());
                assert!(fresh(k).with_beam_widths(Some(0), None).is_err());
                assert!(fresh(k).with_beam_widths(None, Some(0)).is_err());
            }
            assert!(fresh(2).with_candidate_multiplier(usize::MAX).is_err());
            let model = CrossEncoder::new(RerankReply::Unavailable);
            assert!(
                fresh(1)
                    .with_candidate_multiplier(2)
                    .unwrap()
                    .with_reranker(&model, &source_text, usize::MAX)
                    .is_err()
            );
            assert!(
                fresh(1)
                    .with_reranker(&model, &source_text, 2)
                    .unwrap()
                    .with_candidate_multiplier(usize::MAX)
                    .is_err()
            );
            assert_eq!(fast.calls.load(Ordering::SeqCst), 0);
            assert_eq!(lexical.calls.load(Ordering::SeqCst), 0);
            assert_eq!(model.calls.load(Ordering::SeqCst), 0);
        });
    }

    #[test]
    fn tuning_cannot_change_a_started_query_or_disable_required_quality() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let fast = Provider::new("fast", 2);
            let mut quality = Provider::new("quality", 3);
            quality.reply = Reply::Failed;
            let index = fast_index(&cx, &fast);
            let qindex = quality_index(&cx, &quality);
            let lexical = Lexical::new(&["z-fast"]);
            for setting in 0..4 {
                let mut stream = index
                    .search_hybrid_progressive(
                        &cx,
                        &fast,
                        Some((&qindex, &quality)),
                        &lexical,
                        "query",
                        1,
                    )
                    .unwrap();
                assert!(stream.next_phase().await.unwrap().is_some());
                match setting {
                    0 => assert!(stream.with_fusion(RrfConfig::default(), 0.0).is_err()),
                    1 => assert!(stream.with_candidate_multiplier(1).is_err()),
                    2 => assert!(stream.with_beam_widths(Some(1), None).is_err()),
                    _ => assert!(stream.collect().await.is_err()),
                }
            }
            assert_eq!(quality.calls.load(Ordering::SeqCst), 0);
            let error = index
                .search_hybrid_progressive(
                    &cx,
                    &fast,
                    Some((&qindex, &quality)),
                    &lexical,
                    "query",
                    1,
                )
                .unwrap()
                .with_fusion(RrfConfig::default(), 0.0)
                .unwrap()
                .collect()
                .await
                .unwrap_err();
            assert!(
                matches!(error, SearchError::InvalidConfig { ref field, .. } if field == "native_ann.test.provider")
            );
            assert_eq!(quality.calls.load(Ordering::SeqCst), 1);
            assert_eq!(Arc::strong_count(&lexical.snapshot), 1);
        });
    }

    #[test]
    fn beam_overrides_reach_each_tier_before_retained_owner_rescoring() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let provider = Provider::new("fast", 2);
            let lexical = Lexical::new(&[]);
            let mut changed_fast = false;
            let mut changed_quality = false;
            for reverse in [false, true] {
                // Both graph distances round to 1.0, but their retained f32
                // dot products differ. A full beam must see the better row.
                let low = [1.0e-8, 1.0];
                let high = [2.0e-8, 1.0];
                let rows: [(&str, &[f32]); 2] = if reverse {
                    [("a", &high), ("b", &low)]
                } else {
                    [("a", &low), ("b", &high)]
                };
                let winner = if reverse { "a" } else { "b" };
                let mut index = native_index(&cx, &provider, generation(), &rows);
                index.default_ef_search = 1;
                let narrow = index
                    .search_hybrid_progressive(&cx, &provider, None, &lexical, "query", 1)
                    .unwrap()
                    .with_candidate_multiplier(1)
                    .unwrap()
                    .collect()
                    .await
                    .unwrap();
                let wide = index
                    .search_hybrid_progressive(&cx, &provider, None, &lexical, "query", 1)
                    .unwrap()
                    .with_candidate_multiplier(1)
                    .unwrap()
                    .with_beam_widths(Some(2), None)
                    .unwrap()
                    .collect()
                    .await
                    .unwrap();
                assert_eq!(wide[0].doc_id, winner);
                assert_eq!(wide[0].fast_score, Some(high[0]));
                changed_fast |= narrow[0].doc_id != wide[0].doc_id;
                let empty = native_index(&cx, &provider, generation(), &[]);
                let narrow = empty
                    .search_hybrid_progressive(
                        &cx,
                        &provider,
                        Some((&index, &provider)),
                        &lexical,
                        "query",
                        1,
                    )
                    .unwrap()
                    .with_candidate_multiplier(1)
                    .unwrap()
                    .collect()
                    .await
                    .unwrap();
                let wide = empty
                    .search_hybrid_progressive(
                        &cx,
                        &provider,
                        Some((&index, &provider)),
                        &lexical,
                        "query",
                        1,
                    )
                    .unwrap()
                    .with_candidate_multiplier(1)
                    .unwrap()
                    .with_beam_widths(None, Some(2))
                    .unwrap()
                    .collect()
                    .await
                    .unwrap();
                assert_eq!(wide[0].doc_id, winner);
                assert_eq!(wide[0].quality_score, Some(high[0]));
                assert!(wide[0].fast_score.is_none());
                assert_eq!(
                    index
                        .owner
                        .doc_id_at(wide[0].index.unwrap() as usize)
                        .unwrap(),
                    winner
                );
                changed_quality |= narrow[0].doc_id != wide[0].doc_id;
            }
            assert!(
                changed_fast && changed_quality,
                "the overrides must change actual retrieval, not only stored configuration"
            );
        });
    }

    #[test]
    fn lazy_refinement_retrieves_a_winner_outside_the_fast_candidate_pool() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            for (padding, quality_row) in [("quality-padding", 2_u32), ("padding", 3)] {
                let fast = Provider::new("fast", 2);
                let quality = Provider::new("quality", 3);
                let fast_index = fast_index(&cx, &fast);
                // FSVI persists hash-sorted rows, not insertion positions. Use
                // an extra quality row to vary the winner's physical position
                // without removing the quality evidence of any fast candidate.
                let quality_index = native_index(
                    &cx,
                    &quality,
                    generation(),
                    &[
                        ("a-quality", &[1.0, 0.0, 0.0]),
                        ("near", &[0.0, 1.0, 0.0]),
                        ("middle", &[0.0, 0.0, 1.0]),
                        (padding, &[-0.5, 0.0, 0.0]),
                        ("z-fast", &[-1.0, 0.0, 0.0]),
                    ],
                );
                assert_eq!(fast_index.owner.doc_id_at(2).unwrap(), "a-quality");
                assert_eq!(
                    quality_index.owner.doc_id_at(quality_row as usize).unwrap(),
                    "a-quality"
                );
                let lexical = Lexical::new(&[]);
                let mut stream = fast_index
                    .search_hybrid_progressive(
                        &cx,
                        &fast,
                        Some((&quality_index, &quality)),
                        &lexical,
                        "query",
                        1,
                    )
                    .unwrap();
                assert_eq!(fast.calls.load(Ordering::SeqCst), 0);
                let NativeSearchPhase::Initial {
                    results,
                    candidates,
                } = stream.next_phase().await.unwrap().unwrap()
                else {
                    panic!("expected initial phase");
                };
                assert_eq!(results[0].doc_id, "z-fast");
                assert_eq!(
                    candidates,
                    NativePhaseCandidates {
                        fast: 3,
                        quality: 0,
                        lexical: 0
                    }
                );
                assert_eq!(quality.calls.load(Ordering::SeqCst), 0);
                let State::Refine(pending) = &stream.state else {
                    panic!("missing retained pool")
                };
                assert!(
                    pending
                        .fast
                        .hits
                        .iter()
                        .all(|hit| hit.doc_id != "a-quality")
                );
                let NativeSearchPhase::Refined {
                    results,
                    candidates,
                } = stream.next_phase().await.unwrap().unwrap()
                else {
                    panic!("expected independent refinement");
                };
                assert_eq!(results[0].doc_id, "a-quality");
                assert_eq!(results[0].quality_score, Some(1.0));
                assert_eq!(results[0].fast_score, Some(0.0));
                assert_eq!(results[0].source, ScoreSource::SemanticQuality);
                assert_eq!(results[0].index, Some(2));
                let row = results[0].index.unwrap() as usize;
                assert_eq!(fast_index.owner.doc_id_at(row).unwrap(), results[0].doc_id);
                assert_eq!(fast_index.owner.vector_at_f32(row).unwrap(), vec![0.0, 1.0]);
                assert_eq!(
                    candidates,
                    NativePhaseCandidates {
                        fast: 3,
                        quality: 3,
                        lexical: 0
                    }
                );
                assert_eq!(fast.calls.load(Ordering::SeqCst), 1);
                assert_eq!(quality.calls.load(Ordering::SeqCst), 1);
                assert_eq!(lexical.calls.load(Ordering::SeqCst), 1);
                assert!(stream.is_finished());
                assert!(stream.next_phase().await.unwrap().is_none());
            }
        });
    }

    #[test]
    fn progressive_refinement_retains_query_values_and_reports_retrieved_counts() {
        use asupersync::runtime::RuntimeBuilder;
        use asupersync::runtime::blocking_pool::BlockingPool;
        use std::time::Duration;

        let runtime = RuntimeBuilder::current_thread().build().unwrap();
        let pool = BlockingPool::new(0, 2);
        runtime.block_on(async {
            let cx = Cx::current().unwrap();
            for offload in [false, true] {
                let fast = Provider::new("fast", 2);
                let quality = Provider::new("quality", 3);
                let mut index = native_index(
                    &cx,
                    &fast,
                    generation(),
                    &[
                        ("a", &[1.0, 0.0]),
                        ("b", &[0.875, 0.0]),
                        ("c", &[0.75, 0.0]),
                        ("d", &[0.625, 0.0]),
                        ("e", &[0.5, 0.0]),
                        ("f", &[0.375, 0.0]),
                    ],
                );
                let mut qindex = native_index(
                    &cx,
                    &quality,
                    generation(),
                    &[
                        ("a", &[0.0, 1.0, 0.0]),
                        ("b", &[0.125, 0.0, 0.0]),
                        ("c", &[0.25, 0.0, 0.0]),
                        ("d", &[1.0, 0.0, 0.0]),
                        ("e", &[0.875, 0.0, 0.0]),
                        ("f", &[0.75, 0.0, 0.0]),
                    ],
                );
                // Exercise graph traversal, not the full-width exact fallback.
                index.default_ef_search = 3;
                qindex.default_ef_search = 3;
                let index = Arc::new(index);
                let qindex = Arc::new(qindex);
                let lexical = Lexical::new(&[]);
                let mut stream = if offload {
                    index.search_hybrid_progressive_with_pool(
                        &cx,
                        &fast,
                        Some((&qindex, &quality)),
                        &lexical,
                        "query",
                        1,
                        pool.handle(),
                    )
                } else {
                    index.search_hybrid_progressive(
                        &cx,
                        &fast,
                        Some((&qindex, &quality)),
                        &lexical,
                        "query",
                        1,
                    )
                }
                .unwrap();
                let NativeSearchPhase::Initial {
                    results: initial,
                    candidates,
                } = stream.next_phase().await.unwrap().unwrap()
                else {
                    panic!("initial")
                };
                assert_eq!(initial[0].doc_id, "a");
                assert!(initial[0].quality_score.is_none());
                assert_eq!(
                    candidates,
                    NativePhaseCandidates {
                        fast: 3,
                        quality: 0,
                        lexical: 0
                    }
                );
                assert_eq!(fast.calls.load(Ordering::SeqCst), 1);
                assert_eq!(quality.calls.load(Ordering::SeqCst), 0);

                let NativeSearchPhase::Refined {
                    results,
                    candidates,
                } = stream.next_phase().await.unwrap().unwrap()
                else {
                    panic!("refined")
                };
                assert_eq!(results[0].doc_id, "d");
                assert_eq!(results[0].fast_score, Some(0.625));
                assert_eq!(results[0].quality_score, Some(1.0));
                // Six scored rows per owner do not become six retrieved hits.
                assert_eq!(
                    candidates,
                    NativePhaseCandidates {
                        fast: 3,
                        quality: 3,
                        lexical: 0
                    }
                );
                assert_eq!(fast.calls.load(Ordering::SeqCst), 1);
                assert_eq!(quality.calls.load(Ordering::SeqCst), 1);
                assert_eq!(lexical.calls.load(Ordering::SeqCst), 1);
                assert!(stream.next_phase().await.unwrap().is_none());
            }
        });
        assert!(pool.shutdown_and_wait(Duration::from_secs(10)));
    }

    #[test]
    fn stopping_after_initial_starts_no_quality_work_and_releases_the_pin() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let fast = Provider::new("fast", 2);
            let mut quality = Provider::new("quality", 3);
            quality.reply = Reply::Pending;
            let fast_index = fast_index(&cx, &fast);
            let quality_index = quality_index(&cx, &quality);
            let lexical = Lexical::new(&["z-fast"]);
            let mut stream = fast_index
                .search_hybrid_progressive(
                    &cx,
                    &fast,
                    Some((&quality_index, &quality)),
                    &lexical,
                    "query",
                    1,
                )
                .unwrap();
            assert!(matches!(
                stream.next_phase().await.unwrap(),
                Some(NativeSearchPhase::Initial { .. })
            ));
            assert_eq!(Arc::strong_count(&lexical.snapshot), 2);
            drop(stream);
            assert_eq!(Arc::strong_count(&lexical.snapshot), 1);
            assert_eq!(quality.calls.load(Ordering::SeqCst), 0);
            assert_eq!(quality.drops.load(Ordering::SeqCst), 0);
        });
    }

    #[test]
    fn refinement_failure_carries_the_unchanged_initial_results() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let fast = Provider::new("fast", 2);
            let mut quality = Provider::new("quality", 3);
            quality.reply = Reply::Failed;
            let fast_index = fast_index(&cx, &fast);
            let quality_index = quality_index(&cx, &quality);
            let lexical = Lexical::new(&["z-fast"]);
            let mut stream = fast_index
                .search_hybrid_progressive(
                    &cx,
                    &fast,
                    Some((&quality_index, &quality)),
                    &lexical,
                    "query",
                    1,
                )
                .unwrap();
            let NativeSearchPhase::Initial { results, .. } =
                stream.next_phase().await.unwrap().unwrap()
            else {
                panic!("expected initial");
            };
            let expected = serde_json::to_value(results).unwrap();
            let NativeSearchPhase::RefinementFailed {
                initial_results,
                error,
            } = stream.next_phase().await.unwrap().unwrap()
            else {
                panic!("provider failure must be explicit");
            };
            assert_eq!(serde_json::to_value(initial_results).unwrap(), expected);
            assert!(
                matches!(error, SearchError::InvalidConfig { ref field, .. } if field == "native_ann.test.provider")
            );
            assert_eq!(Arc::strong_count(&lexical.snapshot), 1);
            assert!(stream.next_phase().await.unwrap().is_none());
            assert_eq!(quality.calls.load(Ordering::SeqCst), 1);
        });
    }

    #[test]
    fn provider_cancellation_is_terminal_not_successful_degradation() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let fast = Provider::new("fast", 2);
            let mut quality = Provider::new("quality", 3);
            quality.reply = Reply::Cancelled;
            let fast_index = fast_index(&cx, &fast);
            let quality_index = quality_index(&cx, &quality);
            let lexical = Lexical::new(&[]);
            let mut stream = fast_index
                .search_hybrid_progressive(
                    &cx,
                    &fast,
                    Some((&quality_index, &quality)),
                    &lexical,
                    "query",
                    1,
                )
                .unwrap();
            assert!(stream.next_phase().await.unwrap().is_some());
            assert!(
                matches!(stream.next_phase().await, Err(SearchError::Cancelled { ref phase, .. }) if phase == "test.provider")
            );
            assert!(stream.is_finished());
            assert!(stream.next_phase().await.unwrap().is_none());
            assert_eq!(quality.calls.load(Ordering::SeqCst), 1);
            assert_eq!(Arc::strong_count(&lexical.snapshot), 1);
        });
    }

    #[test]
    fn dropping_a_polled_refinement_future_fuses_the_stream_and_drops_work() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let fast = Provider::new("fast", 2);
            let mut quality = Provider::new("quality", 3);
            quality.reply = Reply::Pending;
            let fast_index = fast_index(&cx, &fast);
            let quality_index = quality_index(&cx, &quality);
            let lexical = Lexical::new(&["z-fast"]);
            let mut stream = fast_index
                .search_hybrid_progressive(
                    &cx,
                    &fast,
                    Some((&quality_index, &quality)),
                    &lexical,
                    "query",
                    1,
                )
                .unwrap();
            assert!(stream.next_phase().await.unwrap().is_some());
            let mut future = Box::pin(stream.next_phase());
            assert!(matches!(
                future
                    .as_mut()
                    .poll(&mut Context::from_waker(Waker::noop())),
                Poll::Pending
            ));
            assert_eq!(quality.calls.load(Ordering::SeqCst), 1);
            assert_eq!(Arc::strong_count(&lexical.snapshot), 2);
            drop(future);
            assert!(stream.is_finished());
            assert_eq!(quality.drops.load(Ordering::SeqCst), 1);
            assert_eq!(Arc::strong_count(&lexical.snapshot), 1);
            assert!(stream.next_phase().await.unwrap().is_none());
            assert_eq!(quality.calls.load(Ordering::SeqCst), 1);
        });
    }

    #[test]
    fn fast_only_and_zero_k_have_a_single_initial_phase() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let fast = Provider::new("fast", 2);
            let index = fast_index(&cx, &fast);
            let lexical = Lexical::new(&[]);
            let mut empty = index
                .search_hybrid_progressive(&cx, &fast, None, &lexical, "query", 0)
                .unwrap();
            let NativeSearchPhase::Initial {
                results,
                candidates,
            } = empty.next_phase().await.unwrap().unwrap()
            else {
                panic!("zero k yields an empty initial phase");
            };
            assert!(results.is_empty());
            assert_eq!(candidates, NativePhaseCandidates::default());
            assert!(empty.next_phase().await.unwrap().is_none());
            assert_eq!(fast.calls.load(Ordering::SeqCst), 0);
            assert_eq!(lexical.calls.load(Ordering::SeqCst), 0);
            let mut stream = index
                .search_hybrid_progressive(&cx, &fast, None, &lexical, "query", 1)
                .unwrap();
            let NativeSearchPhase::Initial { results, .. } =
                stream.next_phase().await.unwrap().unwrap()
            else {
                panic!("fast-only phase");
            };
            assert_eq!(results[0].doc_id, "z-fast");
            assert!(stream.is_finished());
            assert!(stream.next_phase().await.unwrap().is_none());
            assert_eq!(Arc::strong_count(&lexical.snapshot), 1);
        });
    }

    #[test]
    fn refinement_reuses_the_scoring_snapshot_and_matches_the_existing_refined_api() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let fast = Provider::new("fast", 2);
            let quality = Provider::new("quality", 3);
            let fast_index = fast_index(&cx, &fast);
            let quality_index = quality_index(&cx, &quality);
            let lexical = Lexical::new(&["a-quality", "z-fast"]);
            let mut stream = fast_index
                .search_hybrid_progressive(
                    &cx,
                    &fast,
                    Some((&quality_index, &quality)),
                    &lexical,
                    "query",
                    2,
                )
                .unwrap();
            assert!(stream.next_phase().await.unwrap().is_some());
            lexical.current_generation.store(42, Ordering::SeqCst);
            let NativeSearchPhase::Refined { results, .. } =
                stream.next_phase().await.unwrap().unwrap()
            else {
                panic!("expected refined");
            };
            assert_eq!(lexical.calls.load(Ordering::SeqCst), 1);
            assert_eq!(lexical.current_generation.load(Ordering::SeqCst), 42);
            assert!(
                results
                    .iter()
                    .all(|hit| hit.metadata.as_deref().unwrap()["generation"] == 1)
            );
            let eager = fast_index
                .search_hybrid_refined_text(
                    &cx,
                    &fast,
                    (&quality_index, &quality),
                    &lexical,
                    "query",
                    2,
                )
                .await
                .unwrap();
            assert_eq!(
                serde_json::to_value(results).unwrap(),
                serde_json::to_value(eager).unwrap()
            );
            assert_eq!(Arc::strong_count(&lexical.snapshot), 1);
        });
    }

    #[test]
    fn changed_quality_identity_is_rejected_before_refinement_inference() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let fast = Provider::new("fast", 2);
            let quality = Provider::new("quality", 3);
            let fast_index = fast_index(&cx, &fast);
            let quality_index = quality_index(&cx, &quality);
            let lexical = Lexical::new(&[]);
            let mut stream = fast_index
                .search_hybrid_progressive(
                    &cx,
                    &fast,
                    Some((&quality_index, &quality)),
                    &lexical,
                    "query",
                    1,
                )
                .unwrap();
            assert!(stream.next_phase().await.unwrap().is_some());
            quality.advertise_foreign.store(true, Ordering::SeqCst);
            let NativeSearchPhase::RefinementFailed {
                initial_results,
                error,
            } = stream.next_phase().await.unwrap().unwrap()
            else {
                panic!("changed producer must not be admitted");
            };
            assert_eq!(initial_results[0].doc_id, "z-fast");
            assert!(
                matches!(error, SearchError::InvalidConfig { ref field, .. } if field == "query_embedding.native_ann.producer_conformance")
            );
            assert_eq!(quality.calls.load(Ordering::SeqCst), 0);
            assert!(stream.is_finished());
        });
    }

    #[test]
    fn dropping_a_polled_initial_future_does_not_restart_either_source() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let mut fast = Provider::new("fast", 2);
            fast.reply = Reply::Pending;
            let index = fast_index(&cx, &fast);
            let mut lexical = Lexical::new(&[]);
            lexical.pending_search = true;
            let mut stream = index
                .search_hybrid_progressive(&cx, &fast, None, &lexical, "query", 1)
                .unwrap();
            let mut future = Box::pin(stream.next_phase());
            assert!(matches!(
                future
                    .as_mut()
                    .poll(&mut Context::from_waker(Waker::noop())),
                Poll::Pending
            ));
            assert_eq!(fast.calls.load(Ordering::SeqCst), 1);
            assert_eq!(lexical.calls.load(Ordering::SeqCst), 1);
            drop(future);
            assert_eq!(fast.drops.load(Ordering::SeqCst), 1);
            assert!(stream.is_finished());
            assert!(stream.next_phase().await.unwrap().is_none());
            assert_eq!(fast.calls.load(Ordering::SeqCst), 1);
            assert_eq!(lexical.calls.load(Ordering::SeqCst), 1);
        });
    }

    #[test]
    fn pair_admission_and_budget_overflow_refuse_without_any_provider_work() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let fast = Provider::new("fast", 2);
            let quality = Provider::new("quality", 3);
            let fast_index = fast_index(&cx, &fast);
            let foreign_index = native_index(
                &cx,
                &quality,
                ArtifactGenerationIdentityV1::new(1, [0x62; 16]).unwrap(),
                &[],
            );
            let lexical = Lexical::new(&[]);
            for k in [0, 1] {
                assert!(matches!(
                    fast_index.search_hybrid_progressive(&cx, &fast, Some((&foreign_index, &quality)), &lexical, "query", k),
                    Err(SearchError::InvalidConfig { ref field, .. }) if field == "native_ann.tier_generation"
                ));
            }
            assert!(matches!(
                fast_index.search_hybrid_progressive(&cx, &fast, None, &lexical, "query", usize::MAX),
                Err(SearchError::InvalidConfig { ref field, .. }) if field == "native_ann.progressive.candidate_budget"
            ));
            assert_eq!(fast.calls.load(Ordering::SeqCst), 0);
            assert_eq!(quality.calls.load(Ordering::SeqCst), 0);
            assert_eq!(lexical.calls.load(Ordering::SeqCst), 0);
        });
    }

    #[test]
    fn invalid_quality_output_refuses_progressive_admission_before_the_fast_arm() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let fast = Provider::new("fast", 2);
            let mut quality = Provider::new("quality", 3);
            let fast_index = fast_index(&cx, &fast);
            let quality_index = quality_index(&cx, &quality);
            "fsvi-v2".clone_into(&mut quality.identity.storage.format);
            let lexical = Lexical::new(&[]);
            for k in [0, 1] {
                assert!(matches!(
                    fast_index.search_hybrid_progressive(
                        &cx,
                        &fast,
                        Some((&quality_index, &quality)),
                        &lexical,
                        "query",
                        k,
                    ),
                    Err(SearchError::InvalidConfig { .. })
                ));
            }
            assert_eq!(fast.calls.load(Ordering::SeqCst), 0);
            assert_eq!(quality.calls.load(Ordering::SeqCst), 0);
            assert_eq!(lexical.calls.load(Ordering::SeqCst), 0);
        });
    }

    #[test]
    fn dropping_pending_refinement_hydration_releases_the_original_pin() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let fast = Provider::new("fast", 2);
            let quality = Provider::new("quality", 3);
            let fast_index = fast_index(&cx, &fast);
            let quality_index = quality_index(&cx, &quality);
            let mut lexical = Lexical::new(&["a-quality", "z-fast"]);
            lexical.refinement_hydration = Reply::Pending;
            let mut stream = fast_index
                .search_hybrid_progressive(
                    &cx,
                    &fast,
                    Some((&quality_index, &quality)),
                    &lexical,
                    "query",
                    2,
                )
                .unwrap();
            assert!(stream.next_phase().await.unwrap().is_some());
            let mut future = Box::pin(stream.next_phase());
            assert!(matches!(
                future
                    .as_mut()
                    .poll(&mut Context::from_waker(Waker::noop())),
                Poll::Pending
            ));
            assert_eq!(lexical.hydration_calls.load(Ordering::SeqCst), 2);
            assert_eq!(Arc::strong_count(&lexical.snapshot), 2);
            drop(future);
            assert_eq!(lexical.hydration_drops.load(Ordering::SeqCst), 2);
            assert_eq!(Arc::strong_count(&lexical.snapshot), 1);
            assert!(stream.is_finished());
            assert!(stream.next_phase().await.unwrap().is_none());
        });
    }

    #[test]
    fn a_substituted_actual_quality_response_cannot_produce_a_refined_phase() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let fast = Provider::new("fast", 2);
            let mut quality = Provider::new("quality", 3);
            quality.reply = Reply::ForeignProducer;
            let fast_index = fast_index(&cx, &fast);
            let quality_index = quality_index(&cx, &quality);
            let lexical = Lexical::new(&[]);
            let mut stream = fast_index
                .search_hybrid_progressive(
                    &cx,
                    &fast,
                    Some((&quality_index, &quality)),
                    &lexical,
                    "query",
                    1,
                )
                .unwrap();
            assert!(stream.next_phase().await.unwrap().is_some());
            let NativeSearchPhase::RefinementFailed {
                initial_results,
                error,
            } = stream.next_phase().await.unwrap().unwrap()
            else {
                panic!("substituted producer must fail");
            };
            assert_eq!(initial_results[0].doc_id, "z-fast");
            assert!(
                matches!(error, SearchError::InvalidConfig { ref field, .. } if field == "query_embedding.native_ann.producer_conformance")
            );
            assert_eq!(quality.calls.load(Ordering::SeqCst), 1);
            assert!(stream.next_phase().await.unwrap().is_none());
        });
    }

    #[test]
    fn cancellation_after_partial_refinement_hydration_is_not_partial_success() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let fast = Provider::new("fast", 2);
            let quality = Provider::new("quality", 3);
            let fast_index = fast_index(&cx, &fast);
            let quality_index = quality_index(&cx, &quality);
            let mut lexical = Lexical::new(&["a-quality", "z-fast"]);
            lexical.refinement_hydration = Reply::Cancelled;
            let mut stream = fast_index
                .search_hybrid_progressive(
                    &cx,
                    &fast,
                    Some((&quality_index, &quality)),
                    &lexical,
                    "query",
                    2,
                )
                .unwrap();
            assert!(stream.next_phase().await.unwrap().is_some());
            assert!(
                matches!(stream.next_phase().await, Err(SearchError::Cancelled { ref phase, .. }) if phase == "test.hydration")
            );
            assert_eq!(lexical.hydration_calls.load(Ordering::SeqCst), 2);
            assert_eq!(Arc::strong_count(&lexical.snapshot), 1);
            assert!(stream.next_phase().await.unwrap().is_none());
        });
    }

    #[test]
    fn empty_fast_owner_does_not_prevent_direct_quality_retrieval() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let mut fast = Provider::new("fast", 2);
            fast.reply = Reply::Pending;
            let quality = Provider::new("quality", 3);
            let fast_index = native_index(&cx, &fast, generation(), &[]);
            let quality_index = quality_index(&cx, &quality);
            let lexical = Lexical::new(&[]);
            let mut stream = fast_index
                .search_hybrid_progressive(
                    &cx,
                    &fast,
                    Some((&quality_index, &quality)),
                    &lexical,
                    "query",
                    1,
                )
                .unwrap();
            let NativeSearchPhase::Initial {
                results,
                candidates,
            } = stream.next_phase().await.unwrap().unwrap()
            else {
                panic!("initial phase");
            };
            assert!(results.is_empty());
            assert_eq!(candidates.fast, 0);
            let NativeSearchPhase::Refined { results, .. } =
                stream.next_phase().await.unwrap().unwrap()
            else {
                panic!("quality must retrieve independently");
            };
            assert_eq!(results[0].doc_id, "a-quality");
            assert_eq!(fast.calls.load(Ordering::SeqCst), 0);
            assert_eq!(quality.calls.load(Ordering::SeqCst), 1);
        });
    }

    #[test]
    fn dropping_an_unpolled_phase_does_not_consume_its_work_or_snapshot() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let fast = Provider::new("fast", 2);
            let quality = Provider::new("quality", 3);
            let fast_index = fast_index(&cx, &fast);
            let quality_index = quality_index(&cx, &quality);
            let lexical = Lexical::new(&["z-fast"]);
            let mut stream = fast_index
                .search_hybrid_progressive(
                    &cx,
                    &fast,
                    Some((&quality_index, &quality)),
                    &lexical,
                    "query",
                    1,
                )
                .unwrap();
            drop(stream.next_phase());
            assert!(!stream.is_finished());
            assert_eq!(fast.calls.load(Ordering::SeqCst), 0);
            assert!(matches!(
                stream.next_phase().await.unwrap(),
                Some(NativeSearchPhase::Initial { .. })
            ));
            drop(stream.next_phase());
            assert!(!stream.is_finished());
            assert_eq!(quality.calls.load(Ordering::SeqCst), 0);
            assert_eq!(Arc::strong_count(&lexical.snapshot), 2);
            assert!(matches!(
                stream.next_phase().await.unwrap(),
                Some(NativeSearchPhase::Refined { .. })
            ));
            assert_eq!(quality.calls.load(Ordering::SeqCst), 1);
            assert_eq!(Arc::strong_count(&lexical.snapshot), 1);
        });
    }

    #[derive(Clone, Copy)]
    enum RerankReply {
        Winner,
        Failed,
        Pending,
        Cancelled,
        CancelWithScores,
        DuplicateRank,
        ForeignId,
        OutOfRange,
        MissingScore,
        NonFinite,
        NonFiniteLogit,
        Unavailable,
    }

    struct CrossEncoder {
        reply: RerankReply,
        calls: AtomicUsize,
        drops: AtomicUsize,
    }

    impl CrossEncoder {
        fn new(reply: RerankReply) -> Self {
            Self {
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
                        assert_eq!(doc.text, format!("version-one:{}", doc.doc_id));
                        frankensearch_core::traits::RerankScore {
                            doc_id: doc.doc_id.clone(),
                            score: if doc.doc_id == "near" { 0.9 } else { 0.1 },
                            original_rank: rank,
                            raw_logit: None,
                        }
                    })
                    .collect();
                match self.reply {
                    RerankReply::Winner => {}
                    RerankReply::Pending => return std::future::pending().await,
                    RerankReply::Failed => {
                        return Err(invalid("test.reranker", "failed", "model failed"));
                    }
                    RerankReply::Cancelled => {
                        return Err(SearchError::Cancelled {
                            phase: "test.reranker".to_owned(),
                            reason: "model cancelled".to_owned(),
                        });
                    }
                    RerankReply::CancelWithScores => {
                        cx.cancel_with(
                            asupersync::CancelKind::User,
                            Some("native rerank finished after cancellation"),
                        );
                    }
                    RerankReply::DuplicateRank => scores[1] = scores[0].clone(),
                    RerankReply::ForeignId => scores[0].doc_id = "foreign".to_owned(),
                    RerankReply::OutOfRange => scores[0].original_rank = documents.len(),
                    RerankReply::MissingScore => {
                        let _ = scores.pop();
                    }
                    RerankReply::NonFinite => scores[0].score = f32::INFINITY,
                    RerankReply::NonFiniteLogit => scores[0].raw_logit = Some(f32::NAN),
                    RerankReply::Unavailable => panic!("unavailable model must not run"),
                }
                // The admission boundary must use original_rank, not output order.
                scores.reverse();
                Ok(scores)
            })
        }

        // `Reranker::id` declares `-> &str`; a trait impl cannot narrow that to
        // `&'static str`, which is what clippy's suggestion would do.
        #[allow(clippy::unnecessary_literal_bound)]
        fn id(&self) -> &str {
            "native-test-cross-encoder"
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
        Some(format!("version-one:{id}"))
    }

    #[test]
    fn rerank_is_lazy_and_can_promote_a_candidate_outside_the_displayed_page() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let fast = Provider::new("fast", 2);
            let index = fast_index(&cx, &fast);
            let lexical = Lexical::new(&["z-fast", "middle", "near"]);
            let model = CrossEncoder::new(RerankReply::Winner);
            let text_calls = AtomicUsize::new(0);
            let text = |id: &str| {
                text_calls.fetch_add(1, Ordering::SeqCst);
                source_text(id)
            };
            let mut stream = index
                .search_hybrid_progressive(&cx, &fast, None, &lexical, "query", 1)
                .unwrap()
                .with_reranker(&model, &text, 3)
                .unwrap();
            let NativeSearchPhase::Initial { results, .. } =
                stream.next_phase().await.unwrap().unwrap()
            else {
                panic!("initial")
            };
            assert_eq!(results[0].doc_id, "z-fast");
            assert_eq!(model.calls.load(Ordering::SeqCst), 0);
            assert_eq!(text_calls.load(Ordering::SeqCst), 0);
            assert_eq!(Arc::strong_count(&lexical.snapshot), 2);
            let State::Rerank(pending) = &stream.state else {
                panic!("retained rerank pool")
            };
            let original = pending
                .results
                .iter()
                .find(|hit| hit.doc_id == "near")
                .unwrap()
                .clone();
            let NativeSearchPhase::Reranked {
                results, evaluated, ..
            } = stream.next_phase().await.unwrap().unwrap()
            else {
                panic!("reranked")
            };
            assert_eq!(results.len(), 1);
            assert_eq!(results[0].doc_id, "near");
            assert_eq!(results[0].rerank_score, Some(0.9));
            assert_eq!(results[0].source, ScoreSource::Reranked);
            assert_eq!(results[0].score.to_bits(), original.score.to_bits());
            assert_eq!(results[0].fast_score, original.fast_score);
            assert_eq!(results[0].index, original.index);
            assert!(Arc::ptr_eq(
                results[0].metadata.as_ref().unwrap(),
                original.metadata.as_ref().unwrap()
            ));
            assert_eq!(evaluated, 3);
            assert_eq!(model.calls.load(Ordering::SeqCst), 1);
            assert_eq!(text_calls.load(Ordering::SeqCst), 3);
            assert_eq!(fast.calls.load(Ordering::SeqCst), 1);
            assert_eq!(lexical.calls.load(Ordering::SeqCst), 1);
            assert_eq!(Arc::strong_count(&lexical.snapshot), 1);
            assert!(stream.next_phase().await.unwrap().is_none());
        });
    }

    #[test]
    fn rerank_follows_refinement_without_requerying_or_changing_the_snapshot() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let fast = Provider::new("fast", 2);
            let quality = Provider::new("quality", 3);
            let index = fast_index(&cx, &fast);
            let qindex = quality_index(&cx, &quality);
            let lexical = Lexical::new(&["z-fast", "middle", "near", "a-quality"]);
            let model = CrossEncoder::new(RerankReply::Winner);
            let mut stream = index
                .search_hybrid_progressive(
                    &cx,
                    &fast,
                    Some((&qindex, &quality)),
                    &lexical,
                    "query",
                    1,
                )
                .unwrap()
                .with_reranker(&model, &source_text, 4)
                .unwrap();
            assert!(matches!(
                stream.next_phase().await.unwrap(),
                Some(NativeSearchPhase::Initial { .. })
            ));
            assert_eq!(quality.calls.load(Ordering::SeqCst), 0);
            assert!(matches!(
                stream.next_phase().await.unwrap(),
                Some(NativeSearchPhase::Refined { .. })
            ));
            assert_eq!(model.calls.load(Ordering::SeqCst), 0);
            assert_eq!(Arc::strong_count(&lexical.snapshot), 2);
            lexical.current_generation.store(42, Ordering::SeqCst);
            let NativeSearchPhase::Reranked {
                results, evaluated, ..
            } = stream.next_phase().await.unwrap().unwrap()
            else {
                panic!("rerank after refinement")
            };
            assert_eq!(results[0].doc_id, "near");
            assert!(results[0].fast_score.is_some() && results[0].quality_score.is_some());
            assert_eq!(results[0].metadata.as_deref().unwrap()["generation"], 1);
            assert_eq!(evaluated, 4);
            assert_eq!(fast.calls.load(Ordering::SeqCst), 1);
            assert_eq!(quality.calls.load(Ordering::SeqCst), 1);
            assert_eq!(lexical.calls.load(Ordering::SeqCst), 1);
            assert_eq!(Arc::strong_count(&lexical.snapshot), 1);
        });
    }

    #[test]
    fn failed_quality_still_allows_explicit_reranking_of_the_valid_initial_pool() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let fast = Provider::new("fast", 2);
            let mut quality = Provider::new("quality", 3);
            quality.reply = Reply::Failed;
            let index = fast_index(&cx, &fast);
            let qindex = quality_index(&cx, &quality);
            let lexical = Lexical::new(&[]);
            let model = CrossEncoder::new(RerankReply::Winner);
            let mut stream = index
                .search_hybrid_progressive(
                    &cx,
                    &fast,
                    Some((&qindex, &quality)),
                    &lexical,
                    "query",
                    1,
                )
                .unwrap()
                .with_reranker(&model, &source_text, 3)
                .unwrap();
            let NativeSearchPhase::Initial { results, .. } =
                stream.next_phase().await.unwrap().unwrap()
            else {
                panic!("initial")
            };
            let expected = serde_json::to_value(results).unwrap();
            let NativeSearchPhase::RefinementFailed {
                initial_results, ..
            } = stream.next_phase().await.unwrap().unwrap()
            else {
                panic!("failure must be exposed")
            };
            assert_eq!(serde_json::to_value(initial_results).unwrap(), expected);
            let NativeSearchPhase::Reranked { results, .. } =
                stream.next_phase().await.unwrap().unwrap()
            else {
                panic!("independent final stage")
            };
            assert_eq!(results[0].doc_id, "near");
            assert!(results[0].quality_score.is_none());
            assert_eq!(quality.calls.load(Ordering::SeqCst), 1);
            assert_eq!(model.calls.load(Ordering::SeqCst), 1);
        });
    }

    #[test]
    fn malformed_rerank_responses_never_publish_partial_or_cross_document_scores() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let fast = Provider::new("fast", 2);
            let index = fast_index(&cx, &fast);
            for reply in [
                RerankReply::DuplicateRank,
                RerankReply::ForeignId,
                RerankReply::OutOfRange,
                RerankReply::MissingScore,
                RerankReply::NonFinite,
                RerankReply::NonFiniteLogit,
                RerankReply::Failed,
            ] {
                let lexical = Lexical::new(&["z-fast", "middle", "near"]);
                let model = CrossEncoder::new(reply);
                let mut stream = index
                    .search_hybrid_progressive(&cx, &fast, None, &lexical, "query", 2)
                    .unwrap()
                    .with_reranker(&model, &source_text, 3)
                    .unwrap();
                let NativeSearchPhase::Initial { results, .. } =
                    stream.next_phase().await.unwrap().unwrap()
                else {
                    panic!("initial")
                };
                let metadata = Arc::clone(results[0].metadata.as_ref().unwrap());
                let expected = serde_json::to_value(results).unwrap();
                let NativeSearchPhase::RerankFailed {
                    previous_results, ..
                } = stream.next_phase().await.unwrap().unwrap()
                else {
                    panic!("must fail atomically")
                };
                assert!(Arc::ptr_eq(
                    previous_results[0].metadata.as_ref().unwrap(),
                    &metadata
                ));
                assert_eq!(serde_json::to_value(previous_results).unwrap(), expected);
                assert_eq!(Arc::strong_count(&lexical.snapshot), 1);
                assert!(stream.next_phase().await.unwrap().is_none());
                assert_eq!(model.calls.load(Ordering::SeqCst), 1);
            }
        });
    }

    #[test]
    fn pending_rerank_drop_releases_provider_and_snapshot_without_retrying() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let fast = Provider::new("fast", 2);
            let index = fast_index(&cx, &fast);
            let lexical = Lexical::new(&["z-fast"]);
            let model = CrossEncoder::new(RerankReply::Pending);
            let mut stream = index
                .search_hybrid_progressive(&cx, &fast, None, &lexical, "query", 1)
                .unwrap()
                .with_reranker(&model, &source_text, 3)
                .unwrap();
            assert!(stream.next_phase().await.unwrap().is_some());
            drop(stream.next_phase()); // An unpolled final future is still inert.
            assert_eq!(model.calls.load(Ordering::SeqCst), 0);
            assert!(!stream.is_finished());
            let mut future = Box::pin(stream.next_phase());
            assert!(matches!(
                future
                    .as_mut()
                    .poll(&mut Context::from_waker(Waker::noop())),
                Poll::Pending
            ));
            assert_eq!(Arc::strong_count(&lexical.snapshot), 2);
            drop(future);
            assert_eq!(model.drops.load(Ordering::SeqCst), 1);
            assert_eq!(Arc::strong_count(&lexical.snapshot), 1);
            assert!(stream.is_finished());
            assert!(stream.next_phase().await.unwrap().is_none());
            assert_eq!(model.calls.load(Ordering::SeqCst), 1);
        });
    }

    #[test]
    fn reranker_cancellation_is_not_a_successful_fallback_phase() {
        for reply in [RerankReply::Cancelled, RerankReply::CancelWithScores] {
            asupersync::test_utils::run_test_with_cx(|cx| async move {
                let fast = Provider::new("fast", 2);
                let index = fast_index(&cx, &fast);
                let lexical = Lexical::new(&["z-fast"]);
                let model = CrossEncoder::new(reply);
                let mut stream = index
                    .search_hybrid_progressive(&cx, &fast, None, &lexical, "query", 1)
                    .unwrap()
                    .with_reranker(&model, &source_text, 3)
                    .unwrap();
                assert!(stream.next_phase().await.unwrap().is_some());
                assert!(matches!(
                    stream.next_phase().await,
                    Err(SearchError::Cancelled { .. })
                ));
                assert!(stream.is_finished());
                assert_eq!(Arc::strong_count(&lexical.snapshot), 1);
                assert!(stream.next_phase().await.unwrap().is_none());
            });
        }
    }

    #[test]
    fn missing_text_is_skipped_without_false_scores_or_a_false_reranked_phase() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let fast = Provider::new("fast", 2);
            let index = fast_index(&cx, &fast);
            let lexical = Lexical::new(&[]);
            let model = CrossEncoder::new(RerankReply::Winner);
            let only_near = |id: &str| (id == "near").then(|| format!("version-one:{id}"));
            let mut stream = index
                .search_hybrid_progressive(&cx, &fast, None, &lexical, "query", 4)
                .unwrap()
                .with_reranker(&model, &only_near, 3)
                .unwrap();
            assert!(stream.next_phase().await.unwrap().is_some());
            let NativeSearchPhase::Reranked {
                results, evaluated, ..
            } = stream.next_phase().await.unwrap().unwrap()
            else {
                panic!("one scored document")
            };
            assert_eq!(evaluated, 1);
            assert_eq!(
                results
                    .iter()
                    .map(|hit| hit.doc_id.as_str())
                    .collect::<Vec<_>>(),
                ["near", "z-fast", "middle", "a-quality"]
            );
            assert!(
                results[1..]
                    .iter()
                    .all(|hit| hit.rerank_score.is_none() && hit.source != ScoreSource::Reranked)
            );
            let no_text = |_: &str| None;
            let mut stream = index
                .search_hybrid_progressive(&cx, &fast, None, &lexical, "query", 1)
                .unwrap()
                .with_reranker(&model, &no_text, 3)
                .unwrap();
            assert!(stream.next_phase().await.unwrap().is_some());
            assert!(stream.next_phase().await.unwrap().is_none());
            assert_eq!(model.calls.load(Ordering::SeqCst), 1);
        });
    }

    #[test]
    fn rerank_configuration_and_zero_result_requests_start_no_model_work() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let fast = Provider::new("fast", 2);
            let index = fast_index(&cx, &fast);
            let lexical = Lexical::new(&[]);
            let model = CrossEncoder::new(RerankReply::Unavailable);
            for budget in [0, usize::MAX] {
                assert!(
                    index
                        .search_hybrid_progressive(&cx, &fast, None, &lexical, "query", 1)
                        .unwrap()
                        .with_reranker(&model, &source_text, budget)
                        .is_err()
                );
            }
            let mut empty = index
                .search_hybrid_progressive(&cx, &fast, None, &lexical, "query", 0)
                .unwrap()
                .with_reranker(&model, &source_text, 3)
                .unwrap();
            assert!(matches!(
                empty.next_phase().await.unwrap(),
                Some(NativeSearchPhase::Initial { .. })
            ));
            assert!(empty.next_phase().await.unwrap().is_none());
            assert_eq!(fast.calls.load(Ordering::SeqCst), 0);
            let mut stream = index
                .search_hybrid_progressive(&cx, &fast, None, &lexical, "query", 1)
                .unwrap();
            assert!(stream.next_phase().await.unwrap().is_some());
            assert!(stream.with_reranker(&model, &source_text, 3).is_err());
            let mut unavailable = index
                .search_hybrid_progressive(&cx, &fast, None, &lexical, "query", 1)
                .unwrap()
                .with_reranker(&model, &source_text, 3)
                .unwrap();
            assert!(unavailable.next_phase().await.unwrap().is_some());
            assert!(matches!(
                unavailable.next_phase().await.unwrap(),
                Some(NativeSearchPhase::RerankFailed {
                    error: SearchError::RerankerUnavailable { .. },
                    ..
                })
            ));
            assert_eq!(model.calls.load(Ordering::SeqCst), 0);
        });
    }
}
