//! Federated search across independent [`TwoTierSearcher`] instances and lexical readers.
//!
//! A single query fans out to multiple indices, then gathered results are fused
//! into one ranked list. Fusion accumulates contributions in index-name order,
//! not response order, so scheduling cannot change scores for the same replies.
//! Ordinary scores retain f32 arithmetic. Overflowing products and sums use a
//! wider accumulator, preserving their ranking before the public f32 score is
//! bounded to its finite range.

use std::future::Future;
use std::future::poll_fn;
use std::pin::Pin;
use std::sync::Arc;
use std::task::Poll;
use std::time::Duration;

use ahash::{AHashMap, AHashSet};
use asupersync::Cx;
use asupersync::time::timeout;
use frankensearch_core::filter::SearchFilter;
use frankensearch_core::traits::SearchFuture;
use frankensearch_core::{
    LexicalRead, ScoreSource, ScoredResult, SearchError, SearchPhase, SearchResult, TwoTierMetrics,
};
use tracing::{debug, warn};

use crate::normalize::{NormalizationMethod, normalize_scores_with_method};
use crate::searcher::{
    RequestFilter, SearchExecutionMode, TwoTierSearcher, cancellation_checkpoint,
};

const DEFAULT_FEDERATED_RRF_K: f64 = 60.0;

/// Fusion methods supported by [`FederatedSearcher`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FederatedFusion {
    /// Reciprocal Rank Fusion across indices.
    ///
    /// Score contribution:
    /// `weight / (k + rank + 1)`.
    Rrf { k: f64 },

    /// Weighted sum of normalized per-index scores. With `None`, finite raw
    /// scores retain their sign, including negative cosine similarities.
    WeightedScore {
        /// Normalization applied independently per index before weighted sum.
        normalization: NormalizationMethod,
    },

    /// `CombMNZ`: weighted normalized sum multiplied by appearance count.
    ///
    /// `comb_mnz = weighted_sum * count(indices_containing_doc)`. With `None`,
    /// only finite raw scores contribute to the sum and appearance count.
    CombMnz {
        /// Normalization applied independently per index before weighted sum.
        normalization: NormalizationMethod,
    },
}

impl Default for FederatedFusion {
    fn default() -> Self {
        Self::Rrf {
            k: DEFAULT_FEDERATED_RRF_K,
        }
    }
}

/// Configuration for federated search behavior.
#[derive(Debug, Clone)]
pub struct FederatedConfig {
    /// How shard results are fused.
    pub fusion_method: FederatedFusion,
    /// Per-index timeout budget in milliseconds.
    pub per_index_timeout_ms: u64,
    /// Minimum number of indices that must answer successfully — a floor
    /// enforced after the gather completes. Empty answers count, including
    /// quality-only requests that pass admission without requesting results.
    /// A shard whose optional refinement failed or exceeded its deadline after
    /// publishing results also counts if its retained phase is still eligible;
    /// coverage reports the degradation.
    /// Fewer responses fail with [`SearchError::FederatedInsufficientResponses`].
    /// This knob never stops the gather early; that is `wait_for_indices`.
    pub min_indices: usize,
    /// Candidate multiplier per index before global fusion.
    pub candidate_pool_factor: usize,
    /// Maximum number of indices to query.
    pub max_indices: usize,
    /// Latency/recall trade-off: stop gathering (cancelling still-in-flight
    /// shards) once this many shards have responded successfully and the
    /// `min_indices` response floor is satisfied. `usize::MAX`
    /// (the default) and `0` both mean "wait for every dispatched shard"
    /// (bounded per shard by `per_index_timeout_ms`). Cancelled shards are
    /// reported in [`FederatedCoverage::cancelled_in_flight`] (bd-3zh67).
    pub wait_for_indices: usize,
}

impl Default for FederatedConfig {
    fn default() -> Self {
        Self {
            fusion_method: FederatedFusion::default(),
            per_index_timeout_ms: 500,
            min_indices: 1,
            candidate_pool_factor: 3,
            max_indices: usize::MAX,
            wait_for_indices: usize::MAX,
        }
    }
}

#[derive(Debug, Clone)]
struct FederatedIndex {
    name: String,
    backend: ShardBackend,
    weight: f32,
}

#[derive(Clone)]
enum ShardBackend {
    TwoTier(Arc<TwoTierSearcher>),
    Lexical(Arc<dyn LexicalRead>),
}

impl std::fmt::Debug for ShardBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::TwoTier(searcher) => f.debug_tuple("TwoTier").field(searcher).finish(),
            Self::Lexical(_) => f.write_str("Lexical"),
        }
    }
}

#[derive(Debug)]
struct ShardResult {
    name: String,
    weight: f32,
    hits: Vec<ScoredResult>,
}

#[derive(Debug)]
enum ShardCompletion {
    Completed {
        shard: ShardResult,
        refinement_timed_out: bool,
        refinement_error: Option<&'static str>,
    },
    Failed {
        index: String,
        error: SearchError,
    },
    TimedOut {
        index: String,
    },
    Cancelled {
        phase: String,
        reason: String,
    },
}

type ShardFuture<'a> = Pin<Box<dyn Future<Output = ShardCompletion> + Send + 'a>>;

#[derive(Debug, Clone)]
struct AggregateDoc {
    template: ScoredResult,
    primary_index: String,
    primary_rank: usize,
    primary_contribution: f64,
    all_lexical: bool,
    fused_score: FusionScore,
    /// Interned shard ids (rank in the sorted distinct-shard-name list) this doc
    /// appeared in. Was a `BTreeSet<String>` cloning a shard-name `String` on every
    /// `accumulate_doc` call (thousands per fuse); interning to integer ids and
    /// deduping once at output (`into_ranked_hits`) drops that per-call churn.
    /// Ids are the sorted-name rank, so sorting them ascending == sorting the names
    /// lexicographically (the `BTreeSet<String>` iteration order the output kept).
    appeared_in: Vec<u32>,
}

/// Keep ordinary f32 rounding (including ties) until an operation overflows.
/// Once widened, compensation preserves small signed contributions between
/// large opposing contributions instead of losing them during cancellation.
/// Terms already rounded away by the narrow path retain that rounding.
/// Finite f32 products, even summed and scaled by a usize-sized candidate set,
/// stay well inside f64's exponent range.
#[derive(Debug, Clone)]
enum FusionScore {
    Narrow(f32),
    Wide { sum: f64, correction: f64 },
}

impl FusionScore {
    #[allow(clippy::cast_possible_truncation)] // Narrow only when the f32 operation stays finite.
    fn add(&mut self, contribution: f64) {
        if let Self::Narrow(value) = self {
            let narrow = contribution as f32;
            let sum = *value + narrow;
            if sum.is_finite() {
                *value = sum;
                return;
            }
            *self = Self::Wide {
                sum: f64::from(*value),
                correction: 0.0,
            };
        }
        let Self::Wide { sum, correction } = self else {
            unreachable!("overflow promotes the accumulator");
        };
        let next = *sum + contribution;
        *correction += if sum.abs() >= contribution.abs() {
            (*sum - next) + contribution
        } else {
            (contribution - next) + *sum
        };
        *sum = next;
    }

    #[allow(clippy::cast_precision_loss)] // Preserve existing f32 count arithmetic until overflow.
    fn scale(&mut self, count: usize) {
        match self {
            Self::Narrow(value) => {
                let scaled = *value * count as f32;
                if scaled.is_finite() {
                    *value = scaled;
                } else {
                    *self = Self::Wide {
                        sum: f64::from(*value) * count as f64,
                        correction: 0.0,
                    };
                }
            }
            Self::Wide { sum, correction } => {
                *sum *= count as f64;
                *correction *= count as f64;
            }
        }
    }

    fn value(&self) -> f64 {
        match *self {
            Self::Narrow(value) => f64::from(value),
            Self::Wide { sum, correction } => sum + correction,
        }
    }
}

/// A fused hit returned by federated search.
#[derive(Debug, Clone)]
pub struct FederatedHit {
    /// The fused result payload. Scores beyond the f32 range are bounded to
    /// `±f32::MAX`; returned ordering and source selection use the wider score
    /// before bounding, so equal bounded scores need not be ranking ties.
    pub result: ScoredResult,
    /// Index where the strongest contribution came from.
    pub source_index: String,
    /// Rank in `source_index` (0-based).
    pub source_rank: usize,
    /// All indices where this document appeared.
    pub appeared_in: Vec<String>,
}

/// A shard that reported a failure during a federated query.
#[derive(Debug, Clone)]
pub struct FederatedShardError {
    /// Index name as registered via `add_index`.
    pub index: String,
    /// Stable, bounded [`SearchError::diagnostic_code`] for the failure.
    /// Provider bodies, queries, credentials and filesystem paths are never
    /// formatted into the coverage report.
    pub error: String,
}

/// Per-query record of which shards were dispatched and how each one ended.
///
/// Partial federation was previously invisible: shard failures and timeouts
/// were swallowed into `tracing::warn!` and a healthy-looking `Ok(hits)` came
/// back from whatever subset answered (bd-3zh67 HALF B). Callers that care
/// about recall must check [`FederatedCoverage::is_complete`].
#[derive(Debug, Clone, Default)]
pub struct FederatedCoverage {
    /// Shards dispatched for this query (bounded by `max_indices`), in
    /// registration order.
    pub queried: Vec<String>,
    /// Shards whose successful, still-eligible answers are included in fusion,
    /// including empty answers and quality-only requests that pass admission
    /// without inference.
    pub answered: Vec<String>,
    /// Shards that returned an error or whose published results became
    /// ineligible while waiting for other shards.
    pub failed: Vec<FederatedShardError>,
    /// Shards that exceeded `per_index_timeout_ms` without a usable published
    /// phase. This includes a previously published phase that later filter
    /// observations invalidated before the unfinished search was dropped.
    pub timed_out: Vec<String>,
    /// Answered shards whose optional quality refinement or final ranking
    /// exceeded `per_index_timeout_ms`. Their last published result phase still
    /// satisfies the filter and is included in fusion and `min_indices`; no
    /// unfinished phase is used. A quality stage's own timeout is in
    /// `refinement_failed`.
    pub refinement_timed_out: Vec<String>,
    /// Answered shards that published a `RefinementFailed` phase, including a
    /// quality stage's own timeout. Their last successful phase is retained
    /// and counts toward `min_indices`. Later successful reranking does not
    /// erase the failed refinement.
    pub refinement_failed: Vec<FederatedShardError>,
    /// Shards still in flight when the gather stopped early because
    /// `wait_for_indices` was satisfied.
    pub cancelled_in_flight: Vec<String>,
}

impl FederatedCoverage {
    /// True when every dispatched shard completed without failed or timed-out
    /// refinement.
    ///
    /// A shard with published results but failed or unfinished refinement
    /// contributes to the answer while keeping this completeness signal false.
    #[must_use]
    pub fn is_complete(&self) -> bool {
        self.answered.len() == self.queried.len()
            && self.refinement_timed_out.is_empty()
            && self.refinement_failed.is_empty()
    }
}

/// Fused hits plus the shard coverage that produced them.
#[derive(Debug, Clone)]
pub struct FederatedResponse {
    /// Globally fused, truncated-to-limit hits.
    pub hits: Vec<FederatedHit>,
    /// Which shards were queried / answered / failed / timed out / were
    /// cancelled for this query.
    pub coverage: FederatedCoverage,
}

#[derive(Debug, Clone, Copy, Default)]
enum DocumentIdScope {
    #[default]
    Global,
    IndexLocal,
}

impl DocumentIdScope {
    const fn namespace(self, shard: u32) -> Option<u32> {
        match self {
            Self::Global => None,
            Self::IndexLocal => Some(shard),
        }
    }
}

/// Multi-index search orchestrator with scatter-gather fusion.
#[derive(Debug, Default)]
pub struct FederatedSearcher {
    indices: Vec<FederatedIndex>,
    config: FederatedConfig,
    document_id_scope: DocumentIdScope,
}

impl FederatedSearcher {
    /// Create a federated searcher with default config.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Treat document IDs as local to the index in which they were stored.
    ///
    /// By default, matching IDs share one score across all indexes. Enable
    /// this mode for independently numbered corpora. The pair of
    /// [`FederatedHit::source_index`] and [`ScoredResult::doc_id`] then identifies
    /// a hit, including when multiple hits carry the same original ID.
    /// Use the index-aware text and filter methods to select the matching store.
    #[must_use]
    pub const fn with_index_local_ids(mut self) -> Self {
        self.document_id_scope = DocumentIdScope::IndexLocal;
        self
    }

    /// Override the federated config.
    #[must_use]
    pub const fn with_config(mut self, config: FederatedConfig) -> Self {
        self.config = config;
        self
    }

    /// Add an index by name with a fusion weight.
    ///
    /// `weight <= 0.0` effectively disables score contribution from this index.
    /// Names must be unique among dispatched indices: they identify coverage,
    /// fusion membership and the primary source. Search rejects duplicates
    /// before starting any shard work.
    #[must_use]
    pub fn add_index(
        self,
        name: impl Into<String>,
        searcher: Arc<TwoTierSearcher>,
        weight: f32,
    ) -> Self {
        self.register(name.into(), ShardBackend::TwoTier(searcher), weight)
    }

    /// Add a keyword index directly from its lexical reader.
    ///
    /// Progressive and lexical-only requests search this shard with the reader's
    /// query language, rank its eligible matches and retain its metadata. Explicit
    /// fast-only and quality-only requests report the shard as unavailable.
    /// Weights, index names, deadlines and quorum follow [`Self::add_index`].
    #[must_use]
    pub fn add_lexical_index(
        self,
        name: impl Into<String>,
        reader: Arc<dyn LexicalRead>,
        weight: f32,
    ) -> Self {
        self.register(name.into(), ShardBackend::Lexical(reader), weight)
    }

    fn register(mut self, name: String, backend: ShardBackend, weight: f32) -> Self {
        self.indices.push(FederatedIndex {
            name,
            backend,
            weight,
        });
        self
    }

    /// Number of configured indices.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.indices.len()
    }

    /// Returns true when no indices are configured.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }

    /// Select named indexes for a request or a series of requests. The returned
    /// searcher shares readers with this one and keeps their registration order,
    /// weights, document-ID scope, and quorum. Names can select any registered
    /// index, including one beyond the default dispatch prefix.
    ///
    /// # Errors
    ///
    /// Refuses empty, duplicate, unknown or ambiguous selections, selections
    /// above the fan-out limit, and selections too small to reach quorum.
    pub fn select_indices(&self, names: &[&str]) -> SearchResult<Self> {
        let invalid = |reason: &str| SearchError::InvalidConfig {
            field: "federated.selection".to_owned(),
            value: names.len().to_string(),
            reason: reason.to_owned(),
        };
        if names.is_empty()
            || names.len() > self.config.max_indices
            || names.len() < self.config.min_indices
        {
            return Err(invalid(
                "selection must be nonempty and fit the configured response floor and fan-out limit",
            ));
        }
        let requested: AHashSet<&str> = names.iter().copied().collect();
        if requested.len() != names.len() {
            return Err(invalid("each requested index name must be unique"));
        }
        let mut found = AHashSet::with_capacity(names.len());
        let mut indices = Vec::with_capacity(names.len());
        for index in &self.indices {
            if requested.contains(index.name.as_str()) {
                if !found.insert(index.name.as_str()) {
                    return Err(invalid(
                        "a requested name matches multiple registered indexes",
                    ));
                }
                indices.push(index.clone());
            }
        }
        if indices.len() != names.len() {
            return Err(invalid("a requested index is not registered"));
        }
        Ok(Self {
            indices,
            config: self.config.clone(),
            document_id_scope: self.document_id_scope,
        })
    }

    fn validate_shard_names(&self) -> SearchResult<()> {
        let mut names = AHashSet::with_capacity(self.indices.len().min(self.config.max_indices));
        for index in self.indices.iter().take(self.config.max_indices) {
            if !names.insert(index.name.as_str()) {
                return Err(SearchError::InvalidConfig {
                    field: "federated.indices".to_owned(),
                    value: "duplicate_name".to_owned(),
                    reason:
                        "dispatched index names must be unique for unambiguous fusion and coverage"
                            .to_owned(),
                });
            }
        }
        Ok(())
    }

    /// Execute federated search using a shared document-text provider.
    ///
    /// `text_fn` resolves global document IDs for exclusion filtering and
    /// reranking. For separate per-index stores, use
    /// [`Self::search_with_index_text`] to receive the originating index name.
    ///
    /// # Errors
    ///
    /// Same as [`Self::search_with_index_text`].
    pub async fn search<F>(
        &self,
        cx: &Cx,
        query: &str,
        limit: usize,
        text_fn: F,
    ) -> SearchResult<FederatedResponse>
    where
        F: Fn(&str) -> Option<String> + Send + Sync,
    {
        self.search_with_index_text(cx, query, limit, |_index: &str, doc_id: &str| {
            text_fn(doc_id)
        })
        .await
    }

    /// Execute federated search with one request-scoped document filter.
    ///
    /// Each shard applies `filter` within its own search, using that shard's
    /// metadata and filter semantics before the federated cutoff. Rejected
    /// documents never reach text hydration or reranking. Each shard resolves
    /// metadata independently, even for equal document IDs.
    ///
    /// `text_fn` resolves global document IDs. Use
    /// [`Self::search_with_index_filter`] when filters or text stores differ
    /// between indices. Both the filter and provider may borrow request data.
    ///
    /// # Errors
    ///
    /// Same as [`Self::search_with_index_text`].
    pub async fn search_with_filter<F>(
        &self,
        cx: &Cx,
        query: &str,
        limit: usize,
        filter: Option<&dyn SearchFilter>,
        text_fn: F,
    ) -> SearchResult<FederatedResponse>
    where
        F: Fn(&str) -> Option<String> + Send + Sync,
    {
        self.search_with_index_filter(
            cx,
            query,
            limit,
            |_index| filter,
            |_index, doc_id| text_fn(doc_id),
        )
        .await
    }

    /// Execute federated search with text resolved from each originating index.
    ///
    /// `text_fn(index_name, doc_id)` receives the exact name registered with
    /// [`Self::add_index`]. Each shard's exclusion filtering and optional
    /// reranking use its own bound provider, even when multiple indices return
    /// the same document ID. The callback may borrow request-scoped stores; it
    /// need not be `'static`. It is not called for undispatched indices.
    ///
    /// By default equal IDs merge into one hit. Use [`Self::with_index_local_ids`]
    /// for corpora whose document IDs are independent.
    ///
    /// The gather waits for every dispatched shard (each bounded by
    /// `per_index_timeout_ms`) unless `wait_for_indices` requests an early
    /// stop. `min_indices` is a floor validated after the gather. When a shard
    /// publishes results before its deadline, those results survive a timeout
    /// of its optional quality or final ranking stage if they remain eligible
    /// under every metadata observation made before the timeout. A phase
    /// invalidated by later observations is discarded and the shard counts as
    /// timed out. Validation performs no new metadata lookup or ranking work.
    /// Coverage identifies incomplete refinement. A reported quality-refinement
    /// failure also preserves the last successful phase while keeping coverage
    /// incomplete, even if a later rerank succeeds. A timeout before any phase
    /// has no results to retain. Cancellation and returned errors never take
    /// this fallback.
    /// Contributions are accumulated in index-name order, making scores and
    /// cutoff membership independent of completion order for the same shard
    /// replies. Explicit early stopping can still change which shards reply.
    ///
    /// # Errors
    ///
    /// Returns `SearchError::InvalidConfig` before dispatch for duplicate names.
    /// Returns `SearchError::Cancelled` when cancellation is requested via `cx`.
    /// Returns the first shard error when no shard completes successfully.
    /// Returns `SearchError::FederatedInsufficientResponses` when fewer than
    /// `min_indices` shards return a valid result phase.
    pub async fn search_with_index_text<F>(
        &self,
        cx: &Cx,
        query: &str,
        limit: usize,
        text_fn: F,
    ) -> SearchResult<FederatedResponse>
    where
        F: Fn(&str, &str) -> Option<String> + Send + Sync,
    {
        self.search_with_index_filter(cx, query, limit, |_index| None, text_fn)
            .await
    }

    /// Execute federated search with filters and text bound to each index.
    ///
    /// `filter_fn(index_name)` is called once per dispatched index and returns
    /// its request-scoped filter, or `None` for an unfiltered shard. Filtering
    /// runs before that shard's candidate cutoff, text hydration and reranking,
    /// using that shard's own metadata and filter semantics. The filter and
    /// both callbacks may borrow request data and need not be `'static`.
    ///
    /// `text_fn(index_name, doc_id)` has the same source binding as
    /// [`Self::search_with_index_text`]. Only shards whose filter admits the
    /// document contribute its score or appear in [`FederatedHit::appeared_in`].
    /// With [`Self::with_index_local_ids`], each eligible copy is a separate hit. An
    /// answered shard with no matching documents still counts toward coverage.
    /// Neither callback is called for an undispatched index or a no-op request.
    ///
    /// # Errors
    ///
    /// Same as [`Self::search_with_index_text`]. Duplicate dispatched names are
    /// rejected before either callback runs. Per-shard metadata failures
    /// follow the ordinary shard error and minimum-response policy.
    pub async fn search_with_index_filter<'filter, F, P>(
        &self,
        cx: &Cx,
        query: &str,
        limit: usize,
        filter_fn: P,
        text_fn: F,
    ) -> SearchResult<FederatedResponse>
    where
        F: Fn(&str, &str) -> Option<String> + Send + Sync,
        P: Fn(&str) -> Option<&'filter dyn SearchFilter> + Send + Sync,
    {
        self.search_with_mode(
            cx,
            query,
            limit,
            SearchExecutionMode::Progressive,
            filter_fn,
            text_fn,
        )
        .await
    }

    /// Search every dispatched index directly through its quality tier.
    ///
    /// Dispatch follows [`TwoTierSearcher::search_quality_only_with_filter`],
    /// including its quality readiness checks and lexical query complements.
    /// Quality is the only semantic tier; attached lexical retrieval still
    /// participates under the child's query rules.
    /// Retrieval does not request fast embeddings. Shard failures follow the
    /// ordinary minimum-response and coverage policy.
    ///
    /// Empty queries and zero limits still dispatch to validate each selected
    /// shard's quality identity and topology, without running inference. Their
    /// coverage reports the shards that passed admission. An empty federation
    /// remains a no-op.
    ///
    /// # Errors
    ///
    /// Same as [`Self::search_with_index_text`], including shard failures when
    /// a required quality producer or index is unavailable.
    pub async fn search_quality_only<F>(
        &self,
        cx: &Cx,
        query: &str,
        limit: usize,
        text_fn: F,
    ) -> SearchResult<FederatedResponse>
    where
        F: Fn(&str) -> Option<String> + Send + Sync,
    {
        self.search_quality_only_with_filter(cx, query, limit, None, text_fn)
            .await
    }

    /// Search quality tiers with one borrowed request-scoped filter.
    ///
    /// Filtering and text resolution follow [`Self::search_with_filter`],
    /// while retrieval goes directly to each shard's quality tier.
    ///
    /// # Errors
    ///
    /// Same as [`Self::search_quality_only`].
    pub async fn search_quality_only_with_filter<F>(
        &self,
        cx: &Cx,
        query: &str,
        limit: usize,
        filter: Option<&dyn SearchFilter>,
        text_fn: F,
    ) -> SearchResult<FederatedResponse>
    where
        F: Fn(&str) -> Option<String> + Send + Sync,
    {
        self.search_quality_only_with_index_filter(
            cx,
            query,
            limit,
            |_index| filter,
            |_index, doc_id| text_fn(doc_id),
        )
        .await
    }

    /// Search quality tiers with text resolved from the originating index.
    ///
    /// The text and global document identity contracts are the same as
    /// [`Self::search_with_index_text`].
    ///
    /// # Errors
    ///
    /// Same as [`Self::search_quality_only`].
    pub async fn search_quality_only_with_index_text<F>(
        &self,
        cx: &Cx,
        query: &str,
        limit: usize,
        text_fn: F,
    ) -> SearchResult<FederatedResponse>
    where
        F: Fn(&str, &str) -> Option<String> + Send + Sync,
    {
        self.search_quality_only_with_index_filter(cx, query, limit, |_index| None, text_fn)
            .await
    }

    /// Search quality tiers with filters and text bound to each index.
    ///
    /// Filters and text obey the source-binding and borrowing contracts of
    /// [`Self::search_with_index_filter`]. Filter providers run once per selected
    /// shard, including empty and zero-limit requests that still require quality
    /// admission; these requests do not hydrate text or run inference.
    /// Each shard retrieves quality candidates independently of its fast tier.
    /// A timeout before quality results produces no fallback fast answer.
    /// Already published quality results may survive an optional rerank timeout,
    /// which remains visible in the response's refinement-timeout coverage.
    ///
    /// # Errors
    ///
    /// Same as [`Self::search_quality_only`].
    pub async fn search_quality_only_with_index_filter<'filter, F, P>(
        &self,
        cx: &Cx,
        query: &str,
        limit: usize,
        filter_fn: P,
        text_fn: F,
    ) -> SearchResult<FederatedResponse>
    where
        F: Fn(&str, &str) -> Option<String> + Send + Sync,
        P: Fn(&str) -> Option<&'filter dyn SearchFilter> + Send + Sync,
    {
        self.search_with_mode(
            cx,
            query,
            limit,
            SearchExecutionMode::QualityOnly,
            filter_fn,
            text_fn,
        )
        .await
    }

    /// Search each participating shard with the same request-level retrieval mode.
    /// The filter and text providers receive the shard name. Fast-only and quality-only
    /// requests admit the selected producer on each shard even when no hits are requested.
    /// Lexical-only requests use each shard's lexical reader and preserve its BM25 ordering
    /// before federated fusion. A missing or failing required reader is a shard failure.
    /// The configured coverage policy governs shard failures.
    ///
    /// # Errors
    ///
    /// Same as [`Self::search_with_index_filter`] and [`Self::search_quality_only`].
    pub async fn search_with_mode<'filter, F, P>(
        &self,
        cx: &Cx,
        query: &str,
        limit: usize,
        mode: SearchExecutionMode,
        filter_fn: P,
        text_fn: F,
    ) -> SearchResult<FederatedResponse>
    where
        F: Fn(&str, &str) -> Option<String> + Send + Sync,
        P: Fn(&str) -> Option<&'filter dyn SearchFilter> + Send + Sync,
    {
        cancellation_checkpoint(cx, "federated_admission")?;
        if self.indices.is_empty()
            || (matches!(mode, SearchExecutionMode::Progressive)
                && (query.is_empty() || limit == 0))
        {
            return Ok(FederatedResponse {
                hits: Vec::new(),
                coverage: FederatedCoverage::default(),
            });
        }
        self.validate_shard_names()?;

        let candidate_pool_factor = self.config.candidate_pool_factor.max(1);
        let per_index_limit = limit.saturating_mul(candidate_pool_factor);
        let timeout_budget = Duration::from_millis(self.config.per_index_timeout_ms);
        let (shard_results, coverage) = self
            .collect_shard_results(
                cx,
                query,
                per_index_limit,
                timeout_budget,
                mode,
                &filter_fn,
                &text_fn,
            )
            .await?;

        if shard_results.len() < self.config.min_indices {
            return Err(SearchError::FederatedInsufficientResponses {
                required: self.config.min_indices,
                received: shard_results.len(),
            });
        }

        let mut hits = match self.config.fusion_method {
            FederatedFusion::Rrf { k } => fuse_rrf(&shard_results, k, self.document_id_scope),
            FederatedFusion::WeightedScore { normalization } => {
                fuse_weighted(&shard_results, normalization, false, self.document_id_scope)
            }
            FederatedFusion::CombMnz { normalization } => {
                fuse_weighted(&shard_results, normalization, true, self.document_id_scope)
            }
        };

        hits.truncate(limit);
        Ok(FederatedResponse { hits, coverage })
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    async fn collect_shard_results<'filter, F, P>(
        &self,
        cx: &Cx,
        query: &str,
        per_index_limit: usize,
        timeout_budget: Duration,
        mode: SearchExecutionMode,
        filter_fn: &P,
        text_fn: &F,
    ) -> SearchResult<(Vec<ShardResult>, FederatedCoverage)>
    where
        F: Fn(&str, &str) -> Option<String> + Send + Sync,
        P: Fn(&str) -> Option<&'filter dyn SearchFilter> + Send + Sync,
    {
        let mut coverage = FederatedCoverage {
            queried: self
                .indices
                .iter()
                .take(self.config.max_indices)
                .map(|index| index.name.clone())
                .collect(),
            ..FederatedCoverage::default()
        };
        let mut shard_filters = AHashMap::new();
        let mut pending: Vec<ShardFuture<'_>> = self
            .indices
            .iter()
            .take(self.config.max_indices)
            .map(|index| -> SearchResult<ShardFuture<'_>> {
                cancellation_checkpoint(cx, "federated_filter_admission")?;
                let index_name = index.name.clone();
                let index_weight = index.weight;
                let backend = &index.backend;
                let filter = filter_fn(index.name.as_str());
                cancellation_checkpoint(cx, "federated_filter_admission")?;
                if let Some(filter) = filter {
                    shard_filters.insert(index.name.as_str(), filter);
                }
                Ok(Box::pin(async move {
                    let timeout_start = cx.now();
                    let mut last_results = None;
                    let mut refinement_error = None;
                    // The outer deadline drops the child's future. Keep its
                    // metadata observations alive so a late rejection cannot
                    // be erased before deciding whether its phase is usable.
                    let mut request_filter = RequestFilter::new(filter);
                    let response = {
                        let future: SearchFuture<'_, TwoTierMetrics> = match backend {
                            ShardBackend::TwoTier(searcher) => {
                                // Bind text lookups to the local shard's store.
                                let shard_text = |id: &str| text_fn(index_name.as_str(), id);
                                let on_phase = |phase| match phase {
                                    SearchPhase::Initial { results, .. }
                                    | SearchPhase::Refined { results, .. }
                                    | SearchPhase::Reranked { results, .. } => {
                                        last_results = Some(results);
                                    }
                                    SearchPhase::RefinementFailed { error, .. } => {
                                        refinement_error = Some(error.diagnostic_code());
                                    }
                                };
                                Box::pin(searcher.search_with_filter_state(
                                    cx,
                                    query,
                                    per_index_limit,
                                    shard_text,
                                    on_phase,
                                    mode,
                                    &mut request_filter,
                                ))
                            }
                            ShardBackend::Lexical(reader) => Box::pin(async {
                                if !matches!(
                                    mode,
                                    SearchExecutionMode::Progressive | SearchExecutionMode::LexicalOnly
                                ) {
                                    return Err(SearchError::InvalidConfig {
                                        field: "federated.shard.mode".to_owned(),
                                        value: format!("{mode:?}"),
                                        reason: "the requested semantic tier is unavailable on a lexical-only shard".to_owned(),
                                    });
                                }
                                let mut metrics = TwoTierMetrics::default();
                                last_results = Some(TwoTierSearcher::search_lexical_reader(
                                    cx,
                                    query,
                                    per_index_limit,
                                    reader.as_ref(),
                                    &mut metrics,
                                    &mut request_filter,
                                ).await?);
                                Ok(metrics)
                            }),
                        };
                        timeout(timeout_start, timeout_budget, future).await
                    };
                    // The timeout has dropped the unfinished future. A provider
                    // may request cancellation during that drop; neither a late
                    // deadline nor already-published hits may hide it.
                    if let Err(error) = cx.checkpoint() {
                        return ShardCompletion::Cancelled {
                            phase: "federated_shard_to_result".to_owned(),
                            reason: cx
                                .cancel_reason()
                                .map_or_else(|| error.to_string(), |reason| reason.to_string()),
                        };
                    }
                    // Refinement can resolve metadata that was unknown when
                    // Initial was published, even if it later times out.
                    if let Some(hits) = last_results.as_deref_mut() {
                        request_filter.attach_metadata(hits);
                    }
                    match response {
                        Ok(Ok(_metrics)) => ShardCompletion::Completed {
                            shard: ShardResult {
                                name: index_name,
                                weight: index_weight,
                                hits: last_results.unwrap_or_default(),
                            },
                            refinement_timed_out: false,
                            refinement_error,
                        },
                        Ok(Err(SearchError::Cancelled { phase, reason })) => {
                            ShardCompletion::Cancelled { phase, reason }
                        }
                        Ok(Err(error)) => ShardCompletion::Failed {
                            index: index_name,
                            error,
                        },
                        Err(_elapsed) => match last_results {
                            Some(hits) => match request_filter.all_scored_eligible(cx, &hits) {
                                Ok(true) => ShardCompletion::Completed {
                                    shard: ShardResult {
                                        name: index_name,
                                        weight: index_weight,
                                        hits,
                                    },
                                    refinement_timed_out: true,
                                    refinement_error,
                                },
                                Ok(false) => ShardCompletion::TimedOut { index: index_name },
                                Err(SearchError::Cancelled { phase, reason }) => {
                                    ShardCompletion::Cancelled { phase, reason }
                                }
                                Err(error) => ShardCompletion::Failed {
                                    index: index_name,
                                    error,
                                },
                            },
                            None => ShardCompletion::TimedOut { index: index_name },
                        },
                    }
                }))
            })
            .collect::<SearchResult<_>>()?;

        let mut shard_results = Vec::new();
        let mut first_shard_error: Option<SearchError> = None;
        let stop_after = self.config.wait_for_indices.max(self.config.min_indices);
        while !pending.is_empty() {
            let ready_batch = poll_fn(|task_cx| {
                let mut ready = Vec::new();
                let mut idx = 0;
                while idx < pending.len() {
                    let poll = pending[idx].as_mut().poll(task_cx);
                    if let Poll::Ready(completion) = poll {
                        ready.push(completion);
                        drop(pending.swap_remove(idx));
                    } else {
                        idx += 1;
                    }
                }
                if ready.is_empty() {
                    Poll::Pending
                } else {
                    Poll::Ready(ready)
                }
            })
            .await;

            for completion in ready_batch {
                match completion {
                    ShardCompletion::Completed {
                        shard,
                        refinement_timed_out,
                        refinement_error,
                    } => {
                        debug!(
                            index = %shard.name,
                            hit_count = shard.hits.len(),
                            refinement_timed_out,
                            "federated shard results collected"
                        );
                        if refinement_timed_out {
                            coverage.refinement_timed_out.push(shard.name.clone());
                        }
                        if let Some(error) = refinement_error {
                            coverage.refinement_failed.push(FederatedShardError {
                                index: shard.name.clone(),
                                error: error.to_owned(),
                            });
                        }
                        coverage.answered.push(shard.name.clone());
                        shard_results.push(shard);
                    }
                    ShardCompletion::Cancelled { phase, reason } => {
                        return Err(SearchError::Cancelled { phase, reason });
                    }
                    ShardCompletion::Failed { index, error } => {
                        warn!(
                            index = %index,
                            error_code = error.diagnostic_code(),
                            "federated shard search failed; continuing with remaining indices"
                        );
                        coverage.failed.push(FederatedShardError {
                            index,
                            error: error.diagnostic_code().to_owned(),
                        });
                        if first_shard_error.is_none() {
                            first_shard_error = Some(error);
                        }
                    }
                    ShardCompletion::TimedOut { index } => {
                        warn!(
                            index = %index,
                            timeout_ms = self.config.per_index_timeout_ms,
                            "federated shard timed out; continuing with remaining indices"
                        );
                        coverage.timed_out.push(index);
                    }
                }
            }

            // Only an explicit wait target enables early stopping. Do not
            // discard healthy pending shards while the response floor is unmet.
            if self.config.wait_for_indices > 0 && shard_results.len() >= stop_after {
                revalidate_shards(
                    cx,
                    &shard_filters,
                    &mut shard_results,
                    &mut coverage,
                    &mut first_shard_error,
                )?;
                if shard_results.len() >= stop_after {
                    break;
                }
            }
        }

        // Anything dropped from `pending` on the early break was cancelled
        // in flight: dispatched, but neither answered nor failed nor timed out.
        if !pending.is_empty() {
            drop(pending);
            coverage.cancelled_in_flight = coverage
                .queried
                .iter()
                .filter(|name| {
                    !coverage.answered.iter().any(|n| n == *name)
                        && !coverage.failed.iter().any(|f| &f.index == *name)
                        && !coverage.timed_out.iter().any(|n| n == *name)
                })
                .cloned()
                .collect();
        }

        // Early stopping also drops unfinished providers. Observe cancellation
        // requested by their teardown before returning any surviving shard hits.
        if let Err(error) = cx.checkpoint() {
            return Err(SearchError::Cancelled {
                phase: "federated_gather_to_fusion".to_owned(),
                reason: cx
                    .cancel_reason()
                    .map_or_else(|| error.to_string(), |reason| reason.to_string()),
            });
        }
        revalidate_shards(
            cx,
            &shard_filters,
            &mut shard_results,
            &mut coverage,
            &mut first_shard_error,
        )?;
        if shard_results.is_empty()
            && let Some(error) = first_shard_error
        {
            return Err(error);
        }

        Ok((shard_results, coverage))
    }
}

/// A different shard can change a request predicate while this shard is
/// waiting for the gather. Recheck each source with its own published metadata
/// before it counts toward early stopping and after unfinished work is dropped.
fn revalidate_shards(
    cx: &Cx,
    filters: &AHashMap<&str, &dyn SearchFilter>,
    shards: &mut Vec<ShardResult>,
    coverage: &mut FederatedCoverage,
    first_error: &mut Option<SearchError>,
) -> SearchResult<()> {
    if filters.is_empty() {
        return Ok(());
    }
    let mut index = 0;
    while index < shards.len() {
        let shard = &shards[index];
        let Some(filter) = filters.get(shard.name.as_str()) else {
            index += 1;
            continue;
        };
        let mut eligible = true;
        for hit in &shard.hits {
            if !RequestFilter::matches_candidate(
                cx,
                Some(*filter),
                &hit.doc_id,
                hit.metadata.as_deref(),
            )? {
                eligible = false;
                break;
            }
        }
        if eligible {
            index += 1;
            continue;
        }

        let name = shards.swap_remove(index).name;
        coverage.answered.retain(|entry| entry != &name);
        coverage.refinement_timed_out.retain(|entry| entry != &name);
        coverage
            .refinement_failed
            .retain(|entry| entry.index != name);
        let error = SearchError::InvalidConfig {
            field: "search.filter".to_owned(),
            value: "eligibility_changed".to_owned(),
            reason: "document eligibility changed before federated fusion".to_owned(),
        };
        coverage.failed.push(FederatedShardError {
            index: name,
            error: error.diagnostic_code().to_owned(),
        });
        first_error.get_or_insert(error);
    }
    Ok(())
}

/// Floating-point addition is not associative. Sorting only the final hits
/// cannot repair a sum that changed with shard completion order, including a
/// changed top-k boundary. Keep every fusion method on one canonical traversal.
fn ordered_shards(shards: &[ShardResult]) -> Vec<&ShardResult> {
    let mut ordered: Vec<_> = shards.iter().collect();
    ordered.sort_unstable_by(|left, right| left.name.cmp(&right.name));
    ordered
}

/// Intern the distinct shard names to their **sorted rank**. Returns the sorted
/// distinct names (indexable by id) and a `name → id` lookup. Because ids are the
/// sorted-name rank, sorting a doc's `appeared_in` ids ascending reproduces the
/// lexicographic name order the old `BTreeSet<String>` iteration gave — so the
/// public `FederatedHit::appeared_in` order is unchanged.
#[allow(clippy::cast_possible_truncation)]
fn intern_shard_names(shards: &[ShardResult]) -> (Vec<&str>, AHashMap<&str, u32>) {
    let mut names: Vec<&str> = shards.iter().map(|s| s.name.as_str()).collect();
    names.sort_unstable();
    names.dedup();
    let name_to_id: AHashMap<&str, u32> = names
        .iter()
        .enumerate()
        .map(|(i, &n)| (n, i as u32))
        .collect();
    (names, name_to_id)
}

fn fuse_rrf(shards: &[ShardResult], k: f64, scope: DocumentIdScope) -> Vec<FederatedHit> {
    let k = sanitize_rrf_k(k);
    // Borrow IDs for the duration of fusion; output owns each winning payload.
    let (names, name_to_id) = intern_shard_names(shards);
    let mut docs = AHashMap::new();
    for shard in ordered_shards(shards) {
        // NaN.max(0.0) propagates NaN — guard explicitly.
        if !shard.weight.is_finite() || shard.weight <= 0.0 {
            continue;
        }
        let weight = shard.weight;
        let shard_id = name_to_id[shard.name.as_str()];

        for (rank, hit) in shard.hits.iter().enumerate() {
            let contribution = weighted_contribution(weight, rank_contribution(k, rank));
            accumulate_doc(
                docs.entry((scope.namespace(shard_id), hit.doc_id.as_str())),
                hit,
                &shard.name,
                shard_id,
                rank,
                contribution,
            );
        }
    }

    into_ranked_hits(docs, &names, false)
}

fn fuse_weighted(
    shards: &[ShardResult],
    normalization: NormalizationMethod,
    apply_comb_mnz: bool,
    scope: DocumentIdScope,
) -> Vec<FederatedHit> {
    let (names, name_to_id) = intern_shard_names(shards);
    let mut docs = AHashMap::new();

    for shard in ordered_shards(shards) {
        // NaN.max(0.0) propagates NaN — guard explicitly.
        if !shard.weight.is_finite() || shard.weight <= 0.0 || shard.hits.is_empty() {
            continue;
        }
        let weight = shard.weight;
        let shard_id = name_to_id[shard.name.as_str()];

        let raw_scores: Vec<f32> = shard.hits.iter().map(|hit| hit.score).collect();
        let normalized = normalize_scores_with_method(&raw_scores, normalization);
        for (rank, (hit, normalized_score)) in shard.hits.iter().zip(normalized).enumerate() {
            // Min-max and z-score already produce nonnegative values.
            // Raw cosine scores can be negative and must reduce the sum.
            if !normalized_score.is_finite() {
                continue;
            }
            let contribution = weighted_contribution(weight, normalized_score);
            accumulate_doc(
                docs.entry((scope.namespace(shard_id), hit.doc_id.as_str())),
                hit,
                &shard.name,
                shard_id,
                rank,
                contribution,
            );
        }
    }

    into_ranked_hits(docs, &names, apply_comb_mnz)
}

#[inline]
fn sanitize_rrf_k(k: f64) -> f64 {
    if k.is_finite() && k >= 0.0 {
        k
    } else {
        DEFAULT_FEDERATED_RRF_K
    }
}

#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
fn rank_contribution(k: f64, rank: usize) -> f32 {
    let rank_u32 = u32::try_from(rank).unwrap_or(u32::MAX);
    (1.0 / (k + f64::from(rank_u32) + 1.0)) as f32
}

/// Preserve the ordinary multiplication's rounded f32 value. Both inputs are
/// finite at the call sites, so their exact wider product cannot overflow f64.
fn weighted_contribution(weight: f32, score: f32) -> f64 {
    let contribution = weight * score;
    if contribution.is_finite() {
        f64::from(contribution)
    } else {
        f64::from(weight) * f64::from(score)
    }
}

fn accumulate_doc(
    entry: std::collections::hash_map::Entry<'_, (Option<u32>, &str), AggregateDoc>,
    hit: &ScoredResult,
    shard_name: &str,
    shard_id: u32,
    rank: usize,
    contribution: f64,
) {
    let entry = entry.or_insert_with(|| {
        let mut template = hit.clone();
        template.score = 0.0;
        AggregateDoc {
            template,
            primary_index: shard_name.to_owned(),
            primary_rank: rank,
            primary_contribution: contribution,
            all_lexical: true,
            fused_score: FusionScore::Narrow(0.0),
            appeared_in: Vec::new(),
        }
    });

    entry.fused_score.add(contribution);
    entry.all_lexical &= hit.source == ScoreSource::Lexical;
    // Push the interned id (deduped once at output). A shard contributes a given
    // doc at most once, so duplicates only arise from a shard with a repeated
    // doc_id — `into_ranked_hits` sort+dedups, matching the old `BTreeSet` semantics.
    entry.appeared_in.push(shard_id);

    let update_primary = match contribution.total_cmp(&entry.primary_contribution) {
        std::cmp::Ordering::Greater => true,
        std::cmp::Ordering::Less => false,
        std::cmp::Ordering::Equal => {
            rank < entry.primary_rank
                || (rank == entry.primary_rank && shard_name < entry.primary_index.as_str())
        }
    };
    if update_primary {
        shard_name.clone_into(&mut entry.primary_index);
        entry.primary_rank = rank;
        entry.primary_contribution = contribution;
        entry.template = hit.clone();
    }
}

#[allow(clippy::cast_possible_truncation)] // Clamp only the public payload; rank on the wider value.
fn into_ranked_hits(
    docs: AHashMap<(Option<u32>, &str), AggregateDoc>,
    names: &[&str],
    apply_comb_mnz: bool,
) -> Vec<FederatedHit> {
    let mut output: Vec<(f64, FederatedHit)> = docs
        .into_values()
        .map(|mut aggregate| {
            // Dedup the interned ids once here (the old `BTreeSet` deduped on
            // insert). Ascending id order == lexicographic name order, so the
            // materialized `appeared_in` names are sorted, as before.
            aggregate.appeared_in.sort_unstable();
            aggregate.appeared_in.dedup();
            let appearance_count = aggregate.appeared_in.len();
            if apply_comb_mnz {
                aggregate.fused_score.scale(appearance_count);
            }
            let score = aggregate.fused_score.value();
            aggregate.template.score =
                score.clamp(-f64::from(f32::MAX), f64::from(f32::MAX)) as f32;
            if appearance_count > 1 && !aggregate.all_lexical {
                aggregate.template.source = ScoreSource::Hybrid;
            }
            let appeared_in: Vec<String> = aggregate
                .appeared_in
                .iter()
                .map(|&id| names[id as usize].to_owned())
                .collect();
            (
                score,
                FederatedHit {
                    result: aggregate.template,
                    source_index: aggregate.primary_index,
                    source_rank: aggregate.primary_rank,
                    appeared_in,
                },
            )
        })
        .collect();

    // The originating index breaks the remaining tie for equal local IDs.
    output.sort_unstable_by(|(left_score, left), (right_score, right)| {
        right_score
            .total_cmp(left_score)
            .then(right.appeared_in.len().cmp(&left.appeared_in.len()))
            .then(left.source_rank.cmp(&right.source_rank))
            .then_with(|| left.result.doc_id.cmp(&right.result.doc_id))
            .then_with(|| left.source_index.cmp(&right.source_index))
    });

    output.into_iter().map(|(_, hit)| hit).collect()
}

#[cfg(test)]
mod tests {
    use std::io;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{Duration, Instant};

    use frankensearch_core::generation::{
        EmbeddingArtifactIdentityV1, EmbeddingIdentityBundleV1, EmbeddingSpaceKindV1,
        QuantizationFormat,
    };
    use frankensearch_core::traits::{Embedder, ModelCategory, SearchFuture};
    use frankensearch_core::{ScoreSource, SearchError, SearchResult, TwoTierConfig};
    use frankensearch_index::TwoTierIndex;

    use super::{DocumentIdScope, FederatedConfig, FederatedFusion, FederatedSearcher};
    use crate::normalize::NormalizationMethod;
    use crate::searcher::TwoTierSearcher;

    // Reserve the directory atomically: parallel tests share both PID and
    // TMPDIR, and a wall-clock timestamp is not a uniqueness primitive.
    // mkdtemp never reopens an existing directory as a writable fixture, and
    // the returned guard removes the directory when the test drops it,
    // panics included.
    fn reserve_index_fixture_dir() -> tempfile::TempDir {
        tempfile::Builder::new()
            .prefix("frankensearch-federated-test-")
            .tempdir()
            .expect("reserve federated test fixture")
    }

    struct StubEmbedder {
        id: &'static str,
        dimension: usize,
    }

    impl StubEmbedder {
        const fn new(id: &'static str, dimension: usize) -> Self {
            Self { id, dimension }
        }
    }

    impl Embedder for StubEmbedder {
        fn embed<'a>(
            &'a self,
            _cx: &'a asupersync::Cx,
            _text: &'a str,
        ) -> SearchFuture<'a, Vec<f32>> {
            let dimension = self.dimension;
            Box::pin(async move {
                let mut vector = vec![0.0; dimension];
                if !vector.is_empty() {
                    vector[0] = 1.0;
                }
                Ok(vector)
            })
        }

        fn dimension(&self) -> usize {
            self.dimension
        }

        fn id(&self) -> &str {
            self.id
        }

        fn model_name(&self) -> &str {
            self.id
        }

        fn is_semantic(&self) -> bool {
            true
        }

        fn category(&self) -> ModelCategory {
            ModelCategory::StaticEmbedder
        }
    }

    struct PendingEmbedder {
        id: &'static str,
        dimension: usize,
        started: AtomicU64,
        dropped: AtomicU64,
        cancel_on_drop: bool,
    }

    struct PendingEmbeddingDrop<'a> {
        provider: &'a PendingEmbedder,
        cx: &'a asupersync::Cx,
    }

    impl Drop for PendingEmbeddingDrop<'_> {
        fn drop(&mut self) {
            self.provider.dropped.fetch_add(1, Ordering::SeqCst);
            if self.provider.cancel_on_drop {
                self.cx.cancel_with(
                    asupersync::CancelKind::User,
                    Some("cancel while dropping timed-out federated inference"),
                );
            }
        }
    }

    impl PendingEmbedder {
        const fn new(id: &'static str, dimension: usize) -> Self {
            Self {
                id,
                dimension,
                started: AtomicU64::new(0),
                dropped: AtomicU64::new(0),
                cancel_on_drop: false,
            }
        }
    }

    impl Embedder for PendingEmbedder {
        fn embed<'a>(
            &'a self,
            cx: &'a asupersync::Cx,
            _text: &'a str,
        ) -> SearchFuture<'a, Vec<f32>> {
            Box::pin(async move {
                let _drop = PendingEmbeddingDrop { provider: self, cx };
                self.started.fetch_add(1, Ordering::SeqCst);
                std::future::pending().await
            })
        }

        fn dimension(&self) -> usize {
            self.dimension
        }

        fn id(&self) -> &str {
            self.id
        }

        fn model_name(&self) -> &str {
            self.id
        }

        fn is_semantic(&self) -> bool {
            true
        }

        fn category(&self) -> ModelCategory {
            // ApiEmbedder keeps the searcher on its genuinely-async await path
            // so the shard stays pending until the federated per-index timeout
            // fires — the condition these fixtures exist to produce. The rayon
            // path would poll_immediate the pending embed into an instant
            // failure instead.
            ModelCategory::ApiEmbedder
        }
    }

    /// Completes successfully after yielding to the executor a fixed number of
    /// times. Forces its shard to finish in a later poll batch than a shard
    /// backed by [`StubEmbedder`], without needing timers — the deterministic
    /// stand-in for "healthy but slower shard".
    struct YieldingEmbedder {
        id: &'static str,
        dimension: usize,
        yields: u32,
    }

    impl YieldingEmbedder {
        const fn new(id: &'static str, dimension: usize, yields: u32) -> Self {
            Self {
                id,
                dimension,
                yields,
            }
        }
    }

    impl Embedder for YieldingEmbedder {
        fn embed<'a>(
            &'a self,
            _cx: &'a asupersync::Cx,
            _text: &'a str,
        ) -> SearchFuture<'a, Vec<f32>> {
            let dimension = self.dimension;
            let total_yields = self.yields;
            Box::pin(async move {
                let mut remaining = total_yields;
                std::future::poll_fn(move |task_cx| {
                    if remaining == 0 {
                        std::task::Poll::Ready(())
                    } else {
                        remaining -= 1;
                        task_cx.waker().wake_by_ref();
                        std::task::Poll::Pending
                    }
                })
                .await;
                let mut vector = vec![0.0; dimension];
                if !vector.is_empty() {
                    vector[0] = 1.0;
                }
                Ok(vector)
            })
        }

        fn dimension(&self) -> usize {
            self.dimension
        }

        fn id(&self) -> &str {
            self.id
        }

        fn model_name(&self) -> &str {
            self.id
        }

        fn is_semantic(&self) -> bool {
            true
        }

        fn category(&self) -> ModelCategory {
            // ApiEmbedder routes through the searcher's genuinely-async await
            // path; the rayon path poll_immediates non-API embedders and would
            // convert the deliberate yields into an embed failure.
            ModelCategory::ApiEmbedder
        }
    }

    const PRIVATE_PROVIDER_FAILURE: &str =
        "private provider body\nhttps://user:secret@provider/private/path\u{1b}[31m";

    struct FailingEmbedder {
        id: &'static str,
        dimension: usize,
    }

    impl FailingEmbedder {
        const fn new(id: &'static str, dimension: usize) -> Self {
            Self { id, dimension }
        }
    }

    impl Embedder for FailingEmbedder {
        fn embed<'a>(
            &'a self,
            _cx: &'a asupersync::Cx,
            _text: &'a str,
        ) -> SearchFuture<'a, Vec<f32>> {
            Box::pin(async move {
                Err(SearchError::EmbeddingFailed {
                    model: self.id.to_owned(),
                    source: Box::new(io::Error::other(PRIVATE_PROVIDER_FAILURE)),
                })
            })
        }

        fn dimension(&self) -> usize {
            self.dimension
        }

        fn id(&self) -> &str {
            self.id
        }

        fn model_name(&self) -> &str {
            self.id
        }

        fn is_semantic(&self) -> bool {
            true
        }

        fn category(&self) -> ModelCategory {
            ModelCategory::StaticEmbedder
        }
    }

    /// A searcher together with the guard owning its index directory; keep
    /// the guard bound for as long as the searcher is used.
    type SearcherFixture = (tempfile::TempDir, Arc<TwoTierSearcher>);

    fn build_index(records: &[(&str, &[f32])]) -> (tempfile::TempDir, Arc<TwoTierIndex>) {
        let dir = reserve_index_fixture_dir();
        let mut builder =
            TwoTierIndex::create(dir.path(), TwoTierConfig::default()).expect("create index");
        builder.set_fast_embedder_id("stub-fast");
        for (doc_id, vector) in records {
            builder
                .add_fast_record((*doc_id).to_owned(), vector)
                .expect("add record");
        }
        let index = Arc::new(builder.finish().expect("finish index"));
        (dir, index)
    }

    fn build_searcher(records: &[(&str, &[f32])]) -> SearcherFixture {
        let dimension = records.first().map_or(1, |(_, vector)| vector.len());
        let (dir, index) = build_index(records);
        let embedder: Arc<dyn Embedder> = Arc::new(StubEmbedder::new("stub-fast", dimension));
        let searcher = Arc::new(TwoTierSearcher::new(
            index,
            embedder,
            TwoTierConfig::default(),
        ));
        (dir, searcher)
    }

    fn build_pending_searcher(records: &[(&str, &[f32])]) -> SearcherFixture {
        let dimension = records.first().map_or(1, |(_, vector)| vector.len());
        let (dir, index) = build_index(records);
        let embedder: Arc<dyn Embedder> = Arc::new(PendingEmbedder::new("stub-pending", dimension));
        let searcher = Arc::new(TwoTierSearcher::new(
            index,
            embedder,
            TwoTierConfig::default(),
        ));
        (dir, searcher)
    }

    fn build_failing_searcher(records: &[(&str, &[f32])]) -> SearcherFixture {
        let dimension = records.first().map_or(1, |(_, vector)| vector.len());
        let (dir, index) = build_index(records);
        let embedder: Arc<dyn Embedder> = Arc::new(FailingEmbedder::new("stub-failing", dimension));
        let searcher = Arc::new(TwoTierSearcher::new(
            index,
            embedder,
            TwoTierConfig::default(),
        ));
        (dir, searcher)
    }

    fn build_yielding_searcher(records: &[(&str, &[f32])]) -> SearcherFixture {
        let dimension = records.first().map_or(1, |(_, vector)| vector.len());
        let (dir, index) = build_index(records);
        let embedder: Arc<dyn Embedder> =
            Arc::new(YieldingEmbedder::new("stub-yielding", dimension, 32));
        let searcher = Arc::new(TwoTierSearcher::new(
            index,
            embedder,
            TwoTierConfig::default(),
        ));
        (dir, searcher)
    }

    fn build_refining_searcher(
        records: &[(&str, &[f32], &[f32])],
        quality: Arc<dyn Embedder>,
    ) -> SearcherFixture {
        build_refining_searcher_with_config(
            records,
            quality,
            TwoTierConfig {
                // The federation deadline, not the optional quality stage's
                // own timeout, owns the degradation exercised below.
                quality_timeout_ms: 60_000,
                quality_weight: 1.0,
                ..TwoTierConfig::default()
            },
        )
    }

    fn build_refining_searcher_with_config(
        records: &[(&str, &[f32], &[f32])],
        quality: Arc<dyn Embedder>,
        config: TwoTierConfig,
    ) -> SearcherFixture {
        let dimension = records.first().map_or(1, |(_, fast, _)| fast.len());
        let dir = reserve_index_fixture_dir();
        let mut builder =
            TwoTierIndex::create(dir.path(), TwoTierConfig::default()).expect("create index");
        builder.set_fast_embedder_id("stub-fast");
        builder.set_quality_embedder_id(quality.id());
        for (doc_id, fast, refined) in records {
            builder
                .add_fast_record((*doc_id).to_owned(), fast)
                .expect("add fast record");
            builder
                .add_quality_record((*doc_id).to_owned(), refined)
                .expect("add quality record");
        }
        let searcher = TwoTierSearcher::new(
            Arc::new(builder.finish().expect("finish index")),
            Arc::new(StubEmbedder::new("stub-fast", dimension)),
            config,
        )
        .with_quality_embedder(quality);
        (dir, Arc::new(searcher))
    }

    fn federated_query_identity(model: &str, dimension: usize) -> EmbeddingIdentityBundleV1 {
        let dimension = u32::try_from(dimension).expect("fixture dimension fits u32");
        let mut identity = EmbeddingIdentityBundleV1::explicit_test_model(model, dimension);
        "in-memory-f32".clone_into(&mut identity.storage.format);
        identity.storage.quantization = QuantizationFormat::F32;
        "native-f32-values".clone_into(&mut identity.storage.endianness);
        identity.space.kind = EmbeddingSpaceKindV1::Semantic;
        identity.space.hash_control = None;
        identity.space.artifact_manifest_fingerprint = "a".repeat(64);
        identity.space.artifacts = vec![EmbeddingArtifactIdentityV1 {
            role: "weights".to_owned(),
            sha256: "b".repeat(64),
            size: 1,
        }];
        identity.producer.space_fingerprint = identity.space.fingerprint();
        identity.validate().expect("semantic federation identity");
        identity
    }

    struct CountingEmbedder {
        inner: Arc<dyn Embedder>,
        identity: EmbeddingIdentityBundleV1,
        calls: Arc<AtomicU64>,
    }

    impl Embedder for CountingEmbedder {
        fn embed<'a>(
            &'a self,
            cx: &'a asupersync::Cx,
            text: &'a str,
        ) -> SearchFuture<'a, Vec<f32>> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.inner.embed(cx, text)
        }

        fn identity(&self) -> SearchResult<&EmbeddingIdentityBundleV1> {
            Ok(&self.identity)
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
            self.inner.is_semantic()
        }

        fn category(&self) -> ModelCategory {
            self.inner.category()
        }
    }

    fn build_counted_quality_searcher(
        records: &[(&str, &[f32], &[f32])],
        quality: Option<Arc<dyn Embedder>>,
        fast_calls: Arc<AtomicU64>,
        quality_calls: Arc<AtomicU64>,
    ) -> SearcherFixture {
        let dimension = records
            .iter()
            .find_map(|(_, fast, _)| (!fast.is_empty()).then_some(fast.len()))
            .unwrap_or(1);
        let quality_dimension = quality
            .as_ref()
            .map_or(dimension, |provider| provider.dimension());
        let fast_identity = federated_query_identity("federated-fast", dimension);
        let quality_identity = federated_query_identity("federated-quality", quality_dimension);
        let directory = reserve_index_fixture_dir();
        let mut builder = TwoTierIndex::create(directory.path(), TwoTierConfig::default()).unwrap();
        builder.set_fast_identity(&fast_identity).unwrap();
        builder.set_quality_identity(&quality_identity).unwrap();
        for (doc_id, fast, refined) in records {
            if !fast.is_empty() {
                builder.add_fast_record(*doc_id, fast).unwrap();
            }
            if !refined.is_empty() {
                builder.add_quality_record(*doc_id, refined).unwrap();
            }
        }
        drop(builder.finish().unwrap());
        let index =
            Arc::new(TwoTierIndex::open(directory.path(), TwoTierConfig::default()).unwrap());
        let mut searcher = TwoTierSearcher::new(
            index,
            Arc::new(CountingEmbedder {
                inner: Arc::new(StubEmbedder::new("stub-fast", dimension)),
                identity: fast_identity,
                calls: fast_calls,
            }),
            TwoTierConfig {
                quality_timeout_ms: 60_000,
                quality_weight: 1.0,
                ..TwoTierConfig::default()
            },
        );
        if let Some(provider) = quality {
            searcher = searcher.with_quality_embedder(Arc::new(CountingEmbedder {
                inner: provider,
                identity: quality_identity,
                calls: quality_calls,
            }));
        }
        (directory, Arc::new(searcher))
    }

    /// bd-3zh67 red proof: an out-of-the-box `FederatedSearcher` must return
    /// results from EVERY healthy shard, not just whichever answered first.
    #[test]
    fn default_config_returns_results_from_all_healthy_shards() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let (_fast_dir, fast) = build_searcher(&[("doc-fast", &[1.0, 0.0])]);
            let (_slow_dir, slow) = build_yielding_searcher(&[("doc-slow", &[1.0, 0.0])]);

            let federated = FederatedSearcher::new()
                .add_index("fast", fast, 1.0)
                .add_index("slow", slow, 1.0);

            let response = federated.search(&cx, "query", 10, |_| None).await.unwrap();
            let ids: std::collections::BTreeSet<_> = response
                .hits
                .iter()
                .map(|hit| hit.result.doc_id.as_str())
                .collect();
            assert!(ids.contains("doc-fast"), "fast shard doc must be present");
            assert!(
                ids.contains("doc-slow"),
                "slow-but-healthy shard doc must be present: the default config \
                 must not cancel in-flight shards after the first reply (bd-3zh67)"
            );
            assert!(response.coverage.is_complete());
            assert_eq!(response.coverage.answered.len(), 2);
            assert!(response.coverage.cancelled_in_flight.is_empty());
        });
    }

    /// bd-3zh67 HALF B: failures and timeouts must be visible per query, and
    /// the first shard error must not be silently discarded just because some
    /// other shard answered.
    #[test]
    #[tracing_test::traced_test]
    fn coverage_reports_failed_and_timed_out_shards() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let (_healthy_dir, healthy) = build_searcher(&[("doc-healthy", &[1.0, 0.0])]);
            let (_failing_dir, failing) = build_failing_searcher(&[("doc-failing", &[1.0, 0.0])]);
            let (_pending_dir, pending) = build_pending_searcher(&[("doc-pending", &[1.0, 0.0])]);

            let federated = FederatedSearcher::new()
                .with_config(FederatedConfig {
                    per_index_timeout_ms: 80,
                    ..FederatedConfig::default()
                })
                .add_index("healthy", healthy, 1.0)
                .add_index("failing", failing, 1.0)
                .add_index("pending", pending, 1.0);

            let response = federated.search(&cx, "query", 10, |_| None).await.unwrap();

            assert_eq!(response.hits.len(), 1);
            assert_eq!(response.hits[0].result.doc_id, "doc-healthy");

            let coverage = &response.coverage;
            assert_eq!(
                coverage.queried,
                vec![
                    "healthy".to_owned(),
                    "failing".to_owned(),
                    "pending".to_owned()
                ]
            );
            assert_eq!(coverage.answered, vec!["healthy".to_owned()]);
            assert_eq!(coverage.failed.len(), 1, "failed shard must be recorded");
            assert_eq!(coverage.failed[0].index, "failing");
            assert_eq!(coverage.failed[0].error, "embedding_failed");
            assert!(!format!("{coverage:?}").contains("private provider body"));
            assert!(!format!("{coverage:?}").contains("user:secret"));
            assert!(logs_contain("federated shard search failed"));
            assert!(!logs_contain("private provider body"));
            assert!(!logs_contain("user:secret"));
            assert_eq!(coverage.timed_out, vec!["pending".to_owned()]);
            assert!(coverage.cancelled_in_flight.is_empty());
            assert!(!coverage.is_complete());
        });
    }

    #[test]
    fn deadline_retains_initial_results_for_the_response_floor() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let (_healthy_dir, healthy) = build_searcher(&[("doc-healthy", &[1.0, 0.0])]);
            let quality = Arc::new(PendingEmbedder::new("stub-quality", 2));
            let (_slow_dir, slow) =
                build_refining_searcher(&[("doc-slow", &[1.0, 0.0], &[1.0, 0.0])], quality.clone());
            let federated = FederatedSearcher::new()
                .with_config(FederatedConfig {
                    per_index_timeout_ms: 80,
                    min_indices: 2,
                    ..FederatedConfig::default()
                })
                .add_index("healthy", healthy, 1.0)
                .add_index("slow-quality", slow, 1.0);

            let response = federated.search(&cx, "query", 10, |_| None).await.unwrap();
            let ids: std::collections::BTreeSet<_> = response
                .hits
                .iter()
                .map(|hit| hit.result.doc_id.as_str())
                .collect();
            assert_eq!(
                ids,
                std::collections::BTreeSet::from(["doc-healthy", "doc-slow"])
            );
            assert_eq!(response.coverage.answered.len(), 2);
            assert_eq!(
                response.coverage.refinement_timed_out,
                vec!["slow-quality".to_owned()]
            );
            assert!(response.coverage.timed_out.is_empty());
            assert!(response.coverage.failed.is_empty());
            assert!(response.coverage.cancelled_in_flight.is_empty());
            assert!(!response.coverage.is_complete());
            assert_eq!(quality.started.load(Ordering::SeqCst), 1);
            assert_eq!(quality.dropped.load(Ordering::SeqCst), 1);
            let retained = response
                .hits
                .iter()
                .find(|hit| hit.result.doc_id == "doc-slow")
                .unwrap();
            assert_eq!(retained.source_index, "slow-quality");
            assert_eq!(retained.result.fast_score, Some(1.0));
            assert_eq!(retained.result.quality_score, None);
        });
    }

    #[test]
    fn quality_failure_retains_hits_without_claiming_complete_coverage() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let (_healthy_dir, healthy) = build_searcher(&[("doc-healthy", &[1.0, 0.0])]);
            let (_degraded_dir, degraded) = build_refining_searcher(
                &[("doc-degraded", &[1.0, 0.0], &[1.0, 0.0])],
                Arc::new(FailingEmbedder::new("failed-quality", 2)),
            );
            let federated = FederatedSearcher::new()
                .with_config(FederatedConfig {
                    min_indices: 2,
                    ..FederatedConfig::default()
                })
                .add_index("healthy", healthy, 1.0)
                .add_index("degraded-quality", degraded, 1.0);

            let response = federated.search(&cx, "query", 10, |_| None).await.unwrap();
            let ids: std::collections::BTreeSet<_> = response
                .hits
                .iter()
                .map(|hit| hit.result.doc_id.as_str())
                .collect();
            assert_eq!(
                ids,
                std::collections::BTreeSet::from(["doc-healthy", "doc-degraded"])
            );
            assert_eq!(response.coverage.answered.len(), 2);
            assert_eq!(response.coverage.refinement_failed.len(), 1);
            assert_eq!(
                response.coverage.refinement_failed[0].index,
                "degraded-quality"
            );
            assert_eq!(
                response.coverage.refinement_failed[0].error,
                "embedding_failed"
            );
            assert!(response.coverage.failed.is_empty());
            assert!(response.coverage.timed_out.is_empty());
            assert!(response.coverage.refinement_timed_out.is_empty());
            assert!(response.coverage.cancelled_in_flight.is_empty());
            assert!(!response.coverage.is_complete());
            let retained = response
                .hits
                .iter()
                .find(|hit| hit.result.doc_id == "doc-degraded")
                .unwrap();
            assert_eq!(retained.result.fast_score, Some(1.0));
            assert_eq!(retained.result.quality_score, None);
            assert!(!format!("{:?}", response.coverage).contains("user:secret"));
        });
    }

    #[test]
    fn quality_stage_timeout_is_distinct_from_federated_deadline() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let quality = Arc::new(PendingEmbedder::new("pending-quality", 2));
            let (_dir, searcher) = build_refining_searcher_with_config(
                &[("doc", &[1.0, 0.0], &[1.0, 0.0])],
                quality.clone(),
                TwoTierConfig {
                    quality_timeout_ms: 20,
                    quality_weight: 1.0,
                    ..TwoTierConfig::default()
                },
            );
            let federated = FederatedSearcher::new()
                .with_config(FederatedConfig {
                    per_index_timeout_ms: 60_000,
                    ..FederatedConfig::default()
                })
                .add_index("quality-timeout", searcher, 1.0);

            let response = federated.search(&cx, "query", 1, |_| None).await.unwrap();
            assert_eq!(response.hits.len(), 1);
            assert_eq!(response.hits[0].result.doc_id, "doc");
            assert_eq!(response.hits[0].result.quality_score, None);
            assert_eq!(
                response.coverage.answered,
                vec!["quality-timeout".to_owned()]
            );
            assert_eq!(response.coverage.refinement_failed.len(), 1);
            assert_eq!(
                response.coverage.refinement_failed[0].index,
                "quality-timeout"
            );
            assert_eq!(
                response.coverage.refinement_failed[0].error,
                "search_timeout"
            );
            assert!(response.coverage.refinement_timed_out.is_empty());
            assert!(response.coverage.timed_out.is_empty());
            assert!(!response.coverage.is_complete());
            assert_eq!(quality.started.load(Ordering::SeqCst), 1);
            assert_eq!(quality.dropped.load(Ordering::SeqCst), 1);
        });
    }

    #[test]
    fn later_successful_reranking_does_not_erase_quality_failure() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let (_dir, searcher) = build_refining_searcher(
                &[
                    ("best", &[0.8, 0.6], &[1.0, 0.0]),
                    ("similar", &[0.75, 0.661_437_8], &[1.0, 0.0]),
                    ("diverse", &[0.6, -0.8], &[1.0, 0.0]),
                ],
                Arc::new(FailingEmbedder::new("failed-quality", 2)),
            );
            let searcher = Arc::new(
                Arc::try_unwrap(searcher)
                    .expect("fixture has a single searcher owner")
                    .with_mmr_config(crate::mmr::MmrConfig {
                        enabled: true,
                        lambda: 0.3,
                        candidate_pool: 3,
                    }),
            );
            let federated = FederatedSearcher::new()
                .with_config(FederatedConfig {
                    candidate_pool_factor: 1,
                    ..FederatedConfig::default()
                })
                .add_index("reranked", searcher, 1.0);

            let response = federated.search(&cx, "query", 2, |_| None).await.unwrap();
            assert_eq!(
                response
                    .hits
                    .iter()
                    .map(|hit| hit.result.doc_id.as_str())
                    .collect::<Vec<_>>(),
                vec!["best", "diverse"],
                "the final MMR phase must actually replace the Initial page"
            );
            assert_eq!(response.coverage.refinement_failed.len(), 1);
            assert_eq!(response.coverage.refinement_failed[0].index, "reranked");
            assert_eq!(
                response.coverage.refinement_failed[0].error,
                "embedding_failed"
            );
            assert!(response.coverage.refinement_timed_out.is_empty());
            assert!(!response.coverage.is_complete());
        });
    }

    #[test]
    fn deadline_without_initial_cannot_manufacture_a_partial_shard_response() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let provider = Arc::new(PendingEmbedder::new("stub-pending", 2));
            let (_dir, index) = build_index(&[("doc", &[1.0, 0.0])]);
            let searcher = Arc::new(TwoTierSearcher::new(
                index,
                provider.clone(),
                TwoTierConfig::default(),
            ));
            let federated = FederatedSearcher::new()
                .with_config(FederatedConfig {
                    per_index_timeout_ms: 80,
                    ..FederatedConfig::default()
                })
                .add_index("pending-fast", searcher, 1.0);
            let error = federated
                .search(&cx, "query", 1, |_| None)
                .await
                .unwrap_err();
            assert!(matches!(
                error,
                SearchError::FederatedInsufficientResponses {
                    required: 1,
                    received: 0,
                }
            ));
            assert_eq!(provider.started.load(Ordering::SeqCst), 1);
            assert_eq!(provider.dropped.load(Ordering::SeqCst), 1);
        });
    }

    #[test]
    fn cancellation_during_timeout_drop_discards_retained_results() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let quality = Arc::new(PendingEmbedder {
                cancel_on_drop: true,
                ..PendingEmbedder::new("stub-quality", 2)
            });
            let (_dir, searcher) =
                build_refining_searcher(&[("doc", &[1.0, 0.0], &[1.0, 0.0])], quality.clone());
            let federated = FederatedSearcher::new()
                .with_config(FederatedConfig {
                    per_index_timeout_ms: 80,
                    ..FederatedConfig::default()
                })
                .add_index("cancelled", searcher, 1.0);
            let error = federated
                .search(&cx, "query", 1, |_| None)
                .await
                .unwrap_err();
            assert!(matches!(error, SearchError::Cancelled { .. }));
            assert_eq!(quality.started.load(Ordering::SeqCst), 1);
            assert_eq!(quality.dropped.load(Ordering::SeqCst), 1);
        });
    }

    #[test]
    fn early_stop_observes_cancellation_from_unfinished_shard_drop() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let (_healthy_dir, healthy) = build_searcher(&[("healthy", &[1.0, 0.0])]);
            let (_pending_dir, index) = build_index(&[("pending", &[1.0, 0.0])]);
            let provider = Arc::new(PendingEmbedder {
                cancel_on_drop: true,
                ..PendingEmbedder::new("stub-pending", 2)
            });
            let pending = Arc::new(TwoTierSearcher::new(
                index,
                provider.clone(),
                TwoTierConfig::default(),
            ));
            let federated = FederatedSearcher::new()
                .with_config(FederatedConfig {
                    wait_for_indices: 1,
                    ..FederatedConfig::default()
                })
                // Poll the pending provider before the ready shard satisfies
                // the early-stop policy, so its teardown is part of gathering.
                .add_index("pending", pending, 1.0)
                .add_index("healthy", healthy, 1.0);

            let error = federated
                .search(&cx, "query", 1, |_| None)
                .await
                .unwrap_err();
            assert!(matches!(error, SearchError::Cancelled { .. }));
            assert_eq!(provider.started.load(Ordering::SeqCst), 1);
            assert_eq!(provider.dropped.load(Ordering::SeqCst), 1);
        });
    }

    #[test]
    fn successful_refinement_replaces_fast_results_before_fusion() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let (_dir, searcher) = build_refining_searcher(
                &[
                    ("fast-winner", &[1.0, 0.0], &[0.0, 1.0]),
                    ("quality-winner", &[0.0, 1.0], &[1.0, 0.0]),
                ],
                Arc::new(StubEmbedder::new("stub-quality", 2)),
            );
            let federated = FederatedSearcher::new().add_index("complete", searcher, 1.0);
            let response = federated.search(&cx, "query", 1, |_| None).await.unwrap();
            assert_eq!(response.hits.len(), 1);
            assert_eq!(response.hits[0].result.doc_id, "quality-winner");
            assert_eq!(response.hits[0].result.quality_score, Some(1.0));
            assert!(response.coverage.refinement_timed_out.is_empty());
            assert!(response.coverage.is_complete());
        });
    }

    #[test]
    fn single_index_returns_ranked_hits() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let (_index_dir, index) =
                build_searcher(&[("doc-a", &[1.0, 0.0]), ("doc-b", &[0.2, 0.0])]);
            let federated = FederatedSearcher::new()
                .with_config(FederatedConfig {
                    fusion_method: FederatedFusion::Rrf { k: 60.0 },
                    ..FederatedConfig::default()
                })
                .add_index("primary", index, 1.0);

            let results = federated
                .search(&cx, "query", 2, |_| None)
                .await
                .unwrap()
                .hits;
            assert_eq!(results.len(), 2);
            assert_eq!(results[0].result.doc_id, "doc-a");
            assert_eq!(results[0].source_index, "primary");
            assert_eq!(results[0].appeared_in, vec!["primary".to_owned()]);
        });
    }

    #[test]
    fn weighted_score_respects_index_weights() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let (_index_a_dir, index_a) =
                build_searcher(&[("shared", &[1.0, 0.0]), ("a-only", &[0.8, 0.0])]);
            let (_index_b_dir, index_b) =
                build_searcher(&[("b-only", &[1.0, 0.0]), ("shared", &[0.2, 0.0])]);

            let config = FederatedConfig {
                fusion_method: FederatedFusion::WeightedScore {
                    normalization: NormalizationMethod::MinMax,
                },
                ..FederatedConfig::default()
            };

            let prefer_a = FederatedSearcher::new()
                .with_config(config.clone())
                .add_index("a", Arc::clone(&index_a), 2.0)
                .add_index("b", Arc::clone(&index_b), 1.0);
            let prefer_b = FederatedSearcher::new()
                .with_config(config)
                .add_index("a", index_a, 1.0)
                .add_index("b", index_b, 2.0);

            let results_a = prefer_a
                .search(&cx, "query", 3, |_| None)
                .await
                .unwrap()
                .hits;
            let results_b = prefer_b
                .search(&cx, "query", 3, |_| None)
                .await
                .unwrap()
                .hits;

            assert_eq!(results_a[0].result.doc_id, "shared");
            assert_eq!(results_b[0].result.doc_id, "b-only");
        });
    }

    #[test]
    fn weighted_score_normalizes_disparate_shard_scales() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let (_large_scale_dir, large_scale) =
                build_searcher(&[("large-top", &[100.0, 0.0]), ("large-low", &[50.0, 0.0])]);
            let (_small_scale_dir, small_scale) =
                build_searcher(&[("small-top", &[1.0, 0.0]), ("small-low", &[0.5, 0.0])]);

            let federated = FederatedSearcher::new()
                .with_config(FederatedConfig {
                    fusion_method: FederatedFusion::WeightedScore {
                        normalization: NormalizationMethod::MinMax,
                    },
                    ..FederatedConfig::default()
                })
                .add_index("large", large_scale, 1.0)
                .add_index("small", small_scale, 1.0);

            let results = federated
                .search(&cx, "query", 4, |_| None)
                .await
                .unwrap()
                .hits;
            let top_ids: std::collections::BTreeSet<_> = results
                .iter()
                .take(2)
                .map(|hit| hit.result.doc_id.as_str())
                .collect();

            assert!(top_ids.contains("large-top"));
            assert!(top_ids.contains("small-top"));
            assert!(!top_ids.contains("large-low"));
        });
    }

    #[test]
    fn raw_federation_respects_opposing_shard_scores_at_the_cutoff() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let (_a_dir, a) =
                build_searcher(&[("shared", &[1.0, 0.0]), ("orthogonal", &[0.0, 1.0])]);
            let (_b_dir, b) = build_searcher(&[("shared", &[-1.0, 0.0])]);
            for (method, shared_score) in [
                (
                    FederatedFusion::WeightedScore {
                        normalization: NormalizationMethod::None,
                    },
                    -1.0,
                ),
                (
                    FederatedFusion::CombMnz {
                        normalization: NormalizationMethod::None,
                    },
                    -2.0,
                ),
            ] {
                let federated = FederatedSearcher::new()
                    .with_config(FederatedConfig {
                        fusion_method: method,
                        min_indices: 2,
                        ..FederatedConfig::default()
                    })
                    .add_index("a", Arc::clone(&a), 1.0)
                    .add_index("b", Arc::clone(&b), 2.0);
                let response = federated.search(&cx, "query", 2, |_| None).await.unwrap();
                assert!(response.coverage.is_complete());
                assert_eq!(response.hits.len(), 2);
                assert_eq!(response.hits[0].result.doc_id, "orthogonal");
                let shared = &response.hits[1];
                assert_eq!(shared.result.doc_id, "shared");
                assert_eq!(shared.result.score.to_bits(), f32::to_bits(shared_score));
                assert_eq!(shared.source_index, "a");
                assert_eq!(shared.appeared_in, ["a", "b"]);

                let top = federated.search(&cx, "query", 1, |_| None).await.unwrap();
                assert_eq!(top.hits[0].result.doc_id, "orthogonal");
            }
        });
    }

    #[test]
    fn comb_mnz_boosts_multi_index_documents() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            // The low-relevance decoys point away from the query direction but
            // keep a nonzero norm: the index writer rejects zero-norm
            // embeddings outright (bd-tqhc), since they can never match.
            let (_index_a_dir, index_a) = build_searcher(&[
                ("a-only", &[1.0, 0.0]),
                ("shared", &[0.9, 0.0]),
                ("a-low", &[0.05, 1.0]),
            ]);
            let (_index_b_dir, index_b) = build_searcher(&[
                ("b-only", &[1.0, 0.0]),
                ("shared", &[0.9, 0.0]),
                ("b-low", &[0.05, 1.0]),
            ]);

            let federated = FederatedSearcher::new()
                .with_config(FederatedConfig {
                    fusion_method: FederatedFusion::CombMnz {
                        normalization: NormalizationMethod::MinMax,
                    },
                    ..FederatedConfig::default()
                })
                .add_index("a", index_a, 1.0)
                .add_index("b", index_b, 1.0);

            let results = federated
                .search(&cx, "query", 3, |_| None)
                .await
                .unwrap()
                .hits;
            assert_eq!(results[0].result.doc_id, "shared");
            assert_eq!(results[0].appeared_in.len(), 2);
        });
    }

    #[test]
    fn zero_weight_disables_index_contribution() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let (_index_a_dir, index_a) = build_searcher(&[("a-only", &[1.0, 0.0])]);
            let (_index_b_dir, index_b) = build_searcher(&[("b-only", &[1.0, 0.0])]);
            let federated = FederatedSearcher::new()
                .with_config(FederatedConfig {
                    fusion_method: FederatedFusion::WeightedScore {
                        normalization: NormalizationMethod::MinMax,
                    },
                    ..FederatedConfig::default()
                })
                .add_index("a", index_a, 1.0)
                .add_index("b", index_b, 0.0);

            let results = federated
                .search(&cx, "query", 10, |_| None)
                .await
                .unwrap()
                .hits;
            assert!(results.iter().any(|hit| hit.result.doc_id == "a-only"));
            assert!(!results.iter().any(|hit| hit.result.doc_id == "b-only"));
        });
    }

    #[test]
    fn min_indices_enforced_when_shard_times_out() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            // A zero deadline expires before any shard is polled under current
            // timer semantics. A bounded positive budget lets the synchronous
            // shard complete while the intentionally pending shard times out.
            let timeout_ms = 80_u64;
            let (_fast_dir, fast) = build_searcher(&[("doc-fast", &[1.0, 0.0])]);
            let (_pending_dir, pending) = build_pending_searcher(&[("doc-pending", &[1.0, 0.0])]);

            let federated = FederatedSearcher::new()
                .with_config(FederatedConfig {
                    per_index_timeout_ms: timeout_ms,
                    min_indices: 2,
                    ..FederatedConfig::default()
                })
                .add_index("fast", fast, 1.0)
                .add_index("pending", pending, 1.0);

            let error = federated
                .search(&cx, "query", 10, |_| None)
                .await
                .expect_err("insufficient shard responses should fail");

            assert!(matches!(
                error,
                SearchError::FederatedInsufficientResponses {
                    required: 2,
                    received: 1
                }
            ));
        });
    }

    #[test]
    fn failed_shard_does_not_abort_when_min_indices_met() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let (_healthy_dir, healthy) = build_searcher(&[("doc-healthy", &[1.0, 0.0])]);
            let (_failing_dir, failing) = build_failing_searcher(&[("doc-failing", &[1.0, 0.0])]);

            let federated = FederatedSearcher::new()
                .with_config(FederatedConfig {
                    min_indices: 1,
                    ..FederatedConfig::default()
                })
                .add_index("healthy", healthy, 1.0)
                .add_index("failing", failing, 1.0);

            let results = federated
                .search(&cx, "query", 10, |_| None)
                .await
                .unwrap()
                .hits;
            assert_eq!(results.len(), 1);
            assert_eq!(results[0].result.doc_id, "doc-healthy");
            assert_eq!(results[0].appeared_in, vec!["healthy".to_owned()]);
        });
    }

    #[test]
    fn underlying_error_is_preserved_when_all_shards_fail() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let (_first_dir, first) = build_failing_searcher(&[("doc-first", &[1.0, 0.0])]);
            let (_second_dir, second) = build_failing_searcher(&[("doc-second", &[1.0, 0.0])]);

            let federated = FederatedSearcher::new()
                .with_config(FederatedConfig {
                    min_indices: 1,
                    ..FederatedConfig::default()
                })
                .add_index("first", first, 1.0)
                .add_index("second", second, 1.0);

            let error = federated
                .search(&cx, "query", 10, |_| None)
                .await
                .expect_err("all shard failures should preserve an underlying error");

            assert!(matches!(error, SearchError::EmbeddingFailed { .. }));
        });
    }

    #[test]
    fn filtered_shard_can_yield_zero_hits_without_failing() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let (_full_dir, full) = build_searcher(&[("doc-full", &[1.0, 0.0])]);
            let (_filtered_dir, filtered) = build_searcher(&[("doc-filtered", &[1.0, 0.0])]);

            let federated = FederatedSearcher::new()
                .with_config(FederatedConfig {
                    min_indices: 1,
                    ..FederatedConfig::default()
                })
                .add_index("full", full, 1.0)
                .add_index("filtered", filtered, 1.0);

            let results = federated
                .search(&cx, "query -dropme", 10, |doc_id| {
                    if doc_id == "doc-filtered" {
                        Some("dropme".to_owned())
                    } else {
                        Some("keep".to_owned())
                    }
                })
                .await
                .unwrap()
                .hits;
            assert_eq!(results.len(), 1);
            assert_eq!(results[0].result.doc_id, "doc-full");
            assert_eq!(results[0].appeared_in, vec!["full".to_owned()]);
        });
    }

    #[test]
    fn comb_mnz_tracks_all_source_indices_for_duplicate_doc() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let (_index_a_dir, index_a) =
                build_searcher(&[("shared", &[1.0, 0.0]), ("a-only", &[1.0, 0.0])]);
            let (_index_b_dir, index_b) =
                build_searcher(&[("shared", &[1.0, 0.0]), ("b-only", &[1.0, 0.0])]);
            let (_index_c_dir, index_c) =
                build_searcher(&[("shared", &[1.0, 0.0]), ("c-only", &[1.0, 0.0])]);

            let federated = FederatedSearcher::new()
                .with_config(FederatedConfig {
                    fusion_method: FederatedFusion::CombMnz {
                        normalization: NormalizationMethod::MinMax,
                    },
                    ..FederatedConfig::default()
                })
                .add_index("a", index_a, 1.0)
                .add_index("b", index_b, 1.0)
                .add_index("c", index_c, 1.0);

            let results = federated
                .search(&cx, "query", 5, |_| None)
                .await
                .unwrap()
                .hits;
            let shared = results
                .iter()
                .find(|hit| hit.result.doc_id == "shared")
                .expect("shared should be present");
            assert_eq!(shared.appeared_in, vec!["a", "b", "c"]);
            assert_eq!(results[0].result.doc_id, "shared");
        });
    }

    #[test]
    fn max_indices_limits_scatter_fanout() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let (_first_dir, first) = build_searcher(&[("doc-first", &[1.0, 0.0])]);
            let (_second_dir, second) = build_searcher(&[("doc-second", &[1.0, 0.0])]);
            let (_third_dir, third) = build_searcher(&[("doc-third", &[1.0, 0.0])]);

            let federated = FederatedSearcher::new()
                .with_config(FederatedConfig {
                    max_indices: 2,
                    fusion_method: FederatedFusion::WeightedScore {
                        normalization: NormalizationMethod::MinMax,
                    },
                    ..FederatedConfig::default()
                })
                .add_index("first", first, 1.0)
                .add_index("second", second, 1.0)
                .add_index("third", third, 1.0);

            let results = federated
                .search(&cx, "query", 10, |_| None)
                .await
                .unwrap()
                .hits;
            let ids: std::collections::BTreeSet<_> = results
                .iter()
                .map(|hit| hit.result.doc_id.as_str())
                .collect();

            assert!(ids.contains("doc-first"));
            assert!(ids.contains("doc-second"));
            assert!(!ids.contains("doc-third"));
        });
    }

    #[test]
    fn empty_query_returns_empty_results() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let (_index_dir, index) = build_searcher(&[("doc-a", &[1.0, 0.0])]);
            let federated = FederatedSearcher::new().add_index("primary", index, 1.0);
            let results = federated.search(&cx, "", 10, |_| None).await.unwrap().hits;
            assert!(results.is_empty());
        });
    }

    #[test]
    fn zero_limit_returns_empty_results() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let (_index_dir, index) = build_searcher(&[("doc-a", &[1.0, 0.0])]);
            let federated = FederatedSearcher::new().add_index("primary", index, 1.0);
            let results = federated
                .search(&cx, "query", 0, |_| None)
                .await
                .unwrap()
                .hits;
            assert!(results.is_empty());
        });
    }

    #[test]
    fn no_indices_returns_empty_results() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let federated = FederatedSearcher::new();
            assert!(federated.is_empty());
            assert_eq!(federated.len(), 0);
            let results = federated
                .search(&cx, "query", 10, |_| None)
                .await
                .unwrap()
                .hits;
            assert!(results.is_empty());
        });
    }

    #[test]
    fn federated_fusion_default_is_rrf() {
        let fusion = super::FederatedFusion::default();
        assert!(
            matches!(fusion, super::FederatedFusion::Rrf { k } if (k - 60.0).abs() < f64::EPSILON)
        );
    }

    #[test]
    fn federated_config_defaults() {
        let config = FederatedConfig::default();
        assert_eq!(config.per_index_timeout_ms, 500);
        assert_eq!(config.min_indices, 1);
        assert_eq!(config.candidate_pool_factor, 3);
        assert_eq!(config.max_indices, usize::MAX);
        assert_eq!(
            config.wait_for_indices,
            usize::MAX,
            "default must wait for every dispatched shard (bd-3zh67)"
        );
    }

    #[test]
    fn rank_contribution_decreases_with_rank() {
        let c0 = super::rank_contribution(60.0, 0);
        let c1 = super::rank_contribution(60.0, 1);
        let c10 = super::rank_contribution(60.0, 10);
        assert!(c0 > c1);
        assert!(c1 > c10);
        assert!(c0 > 0.0);
    }

    #[test]
    fn rank_contribution_large_rank() {
        // Should not panic even with very large rank values
        let c = super::rank_contribution(60.0, usize::MAX);
        assert!(c >= 0.0);
        assert!(c.is_finite());
    }

    #[test]
    fn rank_contribution_invalid_k_falls_back_to_default() {
        let expected = super::rank_contribution(super::DEFAULT_FEDERATED_RRF_K, 0);
        for invalid_k in [f64::NAN, f64::INFINITY, -1.0, -100.0] {
            let sanitized = super::sanitize_rrf_k(invalid_k);
            let contribution = super::rank_contribution(sanitized, 0);
            assert!(
                (contribution - expected).abs() < f32::EPSILON,
                "invalid k={invalid_k} should fall back to default",
            );
        }
    }

    #[test]
    fn scatter_gather_runs_shard_timeouts_concurrently() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let timeout_ms = 80_u64;
            let (_fast_dir, fast) = build_searcher(&[("doc-fast", &[1.0, 0.0])]);
            let (_pending_a_dir, pending_a) =
                build_pending_searcher(&[("doc-pending-a", &[1.0, 0.0])]);
            let (_pending_b_dir, pending_b) =
                build_pending_searcher(&[("doc-pending-b", &[1.0, 0.0])]);

            let federated = FederatedSearcher::new()
                .with_config(FederatedConfig {
                    per_index_timeout_ms: timeout_ms,
                    min_indices: 1,
                    ..FederatedConfig::default()
                })
                .add_index("pending-a", pending_a, 1.0)
                .add_index("pending-b", pending_b, 1.0)
                .add_index("fast", fast, 1.0);

            let start = Instant::now();
            let results = federated
                .search(&cx, "query", 10, |_| None)
                .await
                .unwrap()
                .hits;
            let elapsed = start.elapsed();

            assert!(
                results.iter().any(|hit| hit.result.doc_id == "doc-fast"),
                "fast shard result should survive pending shard timeouts"
            );
            assert!(
                elapsed < Duration::from_millis(130),
                "scatter-gather should bound latency near one timeout budget; elapsed={elapsed:?}"
            );
        });
    }

    #[test]
    fn early_stop_waits_for_the_response_floor_in_both_search_modes() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let shard = |doc_id: &str, quality: Arc<dyn Embedder>| {
                build_counted_quality_searcher(
                    &[(doc_id, &[1.0, 0.0], &[1.0, 0.0])],
                    Some(quality),
                    Arc::default(),
                    Arc::default(),
                )
            };
            let (_fast_dir, fast) = shard("fast", Arc::new(StubEmbedder::new("quality", 2)));
            let (_slow_dir, slow) =
                shard("slow", Arc::new(YieldingEmbedder::new("quality", 2, 32)));
            let (_pending_dir, pending) =
                shard("pending", Arc::new(PendingEmbedder::new("quality", 2)));
            let federated = FederatedSearcher::new()
                .with_config(FederatedConfig {
                    wait_for_indices: 1,
                    min_indices: 2,
                    per_index_timeout_ms: 60_000,
                    ..FederatedConfig::default()
                })
                .add_index("fast", fast, 1.0)
                .add_index("slow", slow, 1.0)
                .add_index("pending", pending, 1.0);

            let query = "find related retry behavior";
            for quality_only in [false, true] {
                let response = if quality_only {
                    federated.search_quality_only(&cx, query, 2, |_| None).await
                } else {
                    federated.search(&cx, query, 2, |_| None).await
                }
                .expect("both healthy shards can satisfy the response floor");

                assert_eq!(response.coverage.answered, ["fast", "slow"]);
                assert_eq!(response.coverage.cancelled_in_flight, ["pending"]);
                assert!(response.coverage.timed_out.is_empty());
                assert_eq!(response.hits.len(), 2);
            }
        });
    }

    /// bd-3zh67: the early stop is an explicit opt-in via `wait_for_indices`;
    /// `min_indices` (the floor) must not trigger it. Cancelled shards are
    /// visible in coverage.
    #[test]
    fn scatter_gather_returns_early_when_wait_for_indices_is_satisfied() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let timeout_ms = 200_u64;
            let (_fast_dir, fast) = build_searcher(&[("doc-fast", &[1.0, 0.0])]);
            let (_pending_dir, pending) = build_pending_searcher(&[("doc-pending", &[1.0, 0.0])]);

            let federated = FederatedSearcher::new()
                .with_config(FederatedConfig {
                    per_index_timeout_ms: timeout_ms,
                    wait_for_indices: 1,
                    ..FederatedConfig::default()
                })
                .add_index("pending", pending, 1.0)
                .add_index("fast", fast, 1.0);

            let start = Instant::now();
            let response = federated.search(&cx, "query", 10, |_| None).await.unwrap();
            let elapsed = start.elapsed();

            assert!(
                response
                    .hits
                    .iter()
                    .any(|hit| hit.result.doc_id == "doc-fast"),
                "fast shard result should be returned"
            );
            assert!(
                elapsed < Duration::from_millis(120),
                "search should return once wait_for_indices is satisfied without waiting for timeout; elapsed={elapsed:?}"
            );
            assert_eq!(response.coverage.answered, vec!["fast".to_owned()]);
            assert_eq!(
                response.coverage.cancelled_in_flight,
                vec!["pending".to_owned()],
                "the shard cancelled by the early stop must be visible in coverage"
            );
            assert!(!response.coverage.is_complete());
        });
    }

    // ─── bd-fj0q tests begin ───

    #[test]
    fn federated_fusion_debug() {
        let fusion = FederatedFusion::Rrf { k: 60.0 };
        let debug_str = format!("{fusion:?}");
        assert!(debug_str.contains("Rrf"));
    }

    #[test]
    fn federated_fusion_clone_and_eq() {
        let a = FederatedFusion::Rrf { k: 42.0 };
        let b = a;
        assert_eq!(a, b);

        let ws = FederatedFusion::WeightedScore {
            normalization: NormalizationMethod::MinMax,
        };
        let ws2 = ws;
        assert_eq!(ws, ws2);

        let mnz = FederatedFusion::CombMnz {
            normalization: NormalizationMethod::MinMax,
        };
        assert_ne!(a, mnz);
    }

    #[test]
    fn federated_fusion_variants_are_distinct() {
        let rrf = FederatedFusion::Rrf { k: 60.0 };
        let ws = FederatedFusion::WeightedScore {
            normalization: NormalizationMethod::MinMax,
        };
        let mnz = FederatedFusion::CombMnz {
            normalization: NormalizationMethod::MinMax,
        };
        assert_ne!(rrf, ws);
        assert_ne!(ws, mnz);
        assert_ne!(rrf, mnz);
    }

    #[test]
    fn federated_config_debug_and_clone() {
        let config = FederatedConfig::default();
        let debug_str = format!("{config:?}");
        assert!(debug_str.contains("FederatedConfig"));
        let cloned = config.clone();
        assert_eq!(cloned.per_index_timeout_ms, config.per_index_timeout_ms);
        assert_eq!(cloned.min_indices, config.min_indices);
    }

    #[test]
    fn federated_searcher_debug_and_default() {
        let searcher = FederatedSearcher::default();
        let debug_str = format!("{searcher:?}");
        assert!(debug_str.contains("FederatedSearcher"));
    }

    #[test]
    fn federated_searcher_new_is_empty() {
        let searcher = FederatedSearcher::new();
        assert!(searcher.is_empty());
        assert_eq!(searcher.len(), 0);
    }

    #[test]
    fn federated_searcher_len_after_add() {
        let (_index_dir, index) = build_searcher(&[("doc", &[1.0, 0.0])]);
        let searcher = FederatedSearcher::new()
            .add_index("a", Arc::clone(&index), 1.0)
            .add_index("b", Arc::clone(&index), 0.5)
            .add_index("c", index, 2.0);
        assert_eq!(searcher.len(), 3);
        assert!(!searcher.is_empty());
    }

    #[test]
    fn with_config_overrides_defaults() {
        let config = FederatedConfig {
            per_index_timeout_ms: 1000,
            min_indices: 5,
            candidate_pool_factor: 10,
            max_indices: 42,
            fusion_method: FederatedFusion::Rrf { k: 30.0 },
            wait_for_indices: 7,
        };
        let searcher = FederatedSearcher::new().with_config(config);
        // Verify it compiles and constructs (config is private, so we test behavior)
        assert!(searcher.is_empty());
    }

    #[test]
    fn sanitize_rrf_k_zero_is_valid() {
        let k = super::sanitize_rrf_k(0.0);
        assert!((k - 0.0).abs() < f64::EPSILON);
    }

    #[test]
    fn sanitize_rrf_k_positive_is_valid() {
        let k = super::sanitize_rrf_k(30.0);
        assert!((k - 30.0).abs() < f64::EPSILON);
    }

    #[test]
    fn sanitize_rrf_k_negative_falls_back() {
        let k = super::sanitize_rrf_k(-1.0);
        assert!((k - super::DEFAULT_FEDERATED_RRF_K).abs() < f64::EPSILON);
    }

    #[test]
    fn sanitize_rrf_k_nan_falls_back() {
        let k = super::sanitize_rrf_k(f64::NAN);
        assert!((k - super::DEFAULT_FEDERATED_RRF_K).abs() < f64::EPSILON);
    }

    #[test]
    fn sanitize_rrf_k_infinity_falls_back() {
        let k = super::sanitize_rrf_k(f64::INFINITY);
        assert!((k - super::DEFAULT_FEDERATED_RRF_K).abs() < f64::EPSILON);
    }

    #[test]
    fn rank_contribution_k_zero_no_damping() {
        // k=0: contribution = 1/(0 + rank + 1) = 1/(rank+1)
        let c0 = super::rank_contribution(0.0, 0);
        assert!((c0 - 1.0).abs() < f32::EPSILON); // 1/(0+0+1) = 1.0
        let c1 = super::rank_contribution(0.0, 1);
        assert!((c1 - 0.5).abs() < f32::EPSILON); // 1/(0+1+1) = 0.5
    }

    #[test]
    fn federated_hit_debug_and_clone() {
        let hit = super::FederatedHit {
            result: frankensearch_core::ScoredResult {
                doc_id: "doc-test".into(),
                score: 0.9,
                source: frankensearch_core::ScoreSource::SemanticFast,
                index: Some(0),
                fast_score: Some(0.9),
                quality_score: None,
                lexical_score: None,
                rerank_score: None,
                explanation: None,
                metadata: None,
            },
            source_index: "primary".into(),
            source_rank: 0,
            appeared_in: vec!["primary".into(), "secondary".into()],
        };
        let debug_str = format!("{hit:?}");
        assert!(debug_str.contains("FederatedHit"));
        assert_eq!(hit.source_index, "primary");
        assert_eq!(hit.source_rank, 0);
        assert_eq!(hit.appeared_in.len(), 2);
    }

    #[test]
    fn rrf_with_k_zero_produces_results() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let (_index_dir, index) =
                build_searcher(&[("doc-a", &[1.0, 0.0]), ("doc-b", &[0.5, 0.0])]);
            let federated = FederatedSearcher::new()
                .with_config(FederatedConfig {
                    fusion_method: FederatedFusion::Rrf { k: 0.0 },
                    ..FederatedConfig::default()
                })
                .add_index("primary", index, 1.0);

            let results = federated
                .search(&cx, "query", 2, |_| None)
                .await
                .unwrap()
                .hits;
            assert_eq!(results.len(), 2);
            // With k=0, rank 0 gets score 1.0, rank 1 gets 0.5
            assert!(results[0].result.score > results[1].result.score);
        });
    }

    #[test]
    fn default_rrf_k_constant_value() {
        assert!((super::DEFAULT_FEDERATED_RRF_K - 60.0).abs() < f64::EPSILON);
    }

    // ─── bd-fj0q tests end ───

    fn rounding_sensitive_shards(order: [usize; 3]) -> Vec<super::ShardResult> {
        let names = ["a-heavy", "b-light", "c-light"];
        let weights = [1.0, f32::EPSILON / 2.0, f32::EPSILON / 2.0];
        let hit = |doc_id: &str, name: &str| frankensearch_core::ScoredResult {
            doc_id: doc_id.into(),
            score: 1.0,
            source: frankensearch_core::ScoreSource::SemanticFast,
            index: Some(0),
            fast_score: Some(1.0),
            quality_score: None,
            lexical_score: None,
            rerank_score: None,
            explanation: None,
            metadata: Some(Arc::new(serde_json::json!({"shard": name}))),
        };
        let mut shards: Vec<_> = order
            .into_iter()
            .map(|index| super::ShardResult {
                name: names[index].to_owned(),
                weight: weights[index],
                hits: vec![hit("shared", names[index])],
            })
            .collect();
        shards.push(super::ShardResult {
            name: "z-competitor".to_owned(),
            weight: 1.0 + f32::EPSILON,
            hits: vec![hit("competitor", "z-competitor")],
        });
        shards
    }

    fn assert_same_federated_hits(
        actual: &[super::FederatedHit],
        expected: &[super::FederatedHit],
    ) {
        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.iter().zip(expected) {
            assert_eq!(
                actual.result.score.to_bits(),
                expected.result.score.to_bits()
            );
            assert_eq!(
                serde_json::to_value(&actual.result).unwrap(),
                serde_json::to_value(&expected.result).unwrap(),
            );
            assert_eq!(actual.source_index, expected.source_index);
            assert_eq!(actual.source_rank, expected.source_rank);
            assert_eq!(actual.appeared_in, expected.appeared_in);
        }
    }

    #[test]
    fn every_fusion_method_is_bit_identical_across_completion_orders() {
        let canonical = rounding_sensitive_shards([0, 1, 2]);
        let expected_rrf = super::fuse_rrf(&canonical, 0.0, DocumentIdScope::Global);
        assert_eq!(expected_rrf[0].result.doc_id, "competitor");
        let expected_weighted = super::fuse_weighted(
            &canonical,
            NormalizationMethod::None,
            false,
            DocumentIdScope::Global,
        );
        let expected_mnz = super::fuse_weighted(
            &canonical,
            NormalizationMethod::None,
            true,
            DocumentIdScope::Global,
        );
        assert_eq!(expected_weighted[0].result.doc_id, "competitor");
        assert_eq!(
            expected_weighted[1].result.score.to_bits(),
            1.0_f32.to_bits()
        );
        assert_eq!(expected_mnz[0].result.doc_id, "shared");
        assert_eq!(expected_mnz[0].result.score.to_bits(), 3.0_f32.to_bits());
        for order in [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ] {
            let shards = rounding_sensitive_shards(order);
            assert_same_federated_hits(
                &super::fuse_rrf(&shards, 0.0, DocumentIdScope::Global),
                &expected_rrf,
            );
            assert_same_federated_hits(
                &super::fuse_weighted(
                    &shards,
                    NormalizationMethod::None,
                    false,
                    DocumentIdScope::Global,
                ),
                &expected_weighted,
            );
            assert_same_federated_hits(
                &super::fuse_weighted(
                    &shards,
                    NormalizationMethod::None,
                    true,
                    DocumentIdScope::Global,
                ),
                &expected_mnz,
            );
        }
    }

    fn scored_shard(name: &str, weight: f32, rows: &[(&str, f32)]) -> super::ShardResult {
        super::ShardResult {
            name: name.to_owned(),
            weight,
            hits: rows
                .iter()
                .map(|&(doc_id, score)| frankensearch_core::ScoredResult {
                    doc_id: doc_id.to_owned(),
                    score,
                    source: ScoreSource::SemanticFast,
                    index: None,
                    fast_score: None,
                    quality_score: None,
                    lexical_score: None,
                    rerank_score: None,
                    explanation: None,
                    metadata: None,
                })
                .collect(),
        }
    }

    fn assert_finite_serialized_scores(hits: &[super::FederatedHit]) {
        for hit in hits {
            assert!(hit.result.score.is_finite(), "{}", hit.result.doc_id);
            let json = serde_json::to_value(&hit.result).expect("serialize finite result");
            assert!(json["score"].as_f64().is_some_and(f64::is_finite));
            let decoded: frankensearch_core::ScoredResult =
                serde_json::from_value(json).expect("numeric score must round-trip");
            assert_eq!(decoded.score.to_bits(), hit.result.score.to_bits());
        }
    }

    #[test]
    fn weighted_product_overflow_preserves_order_sources_and_numeric_json() {
        let shards = |order: [usize; 3]| {
            order
                .into_iter()
                .map(|index| match index {
                    0 => scored_shard(
                        "alpha",
                        f32::MAX,
                        &[
                            ("a-second", f32::MAX / 2.0),
                            ("z-best", f32::MAX / 2.0),
                            ("z-negative-near", -f32::MAX / 4.0),
                            ("a-negative-far", -f32::MAX),
                        ],
                    ),
                    1 => scored_shard(
                        "beta",
                        f32::MAX,
                        &[
                            ("z-best", f32::MAX),
                            ("a-second", f32::MAX / 4.0),
                            ("a-negative-far", -f32::MAX / 2.0),
                            ("z-negative-near", -f32::MAX / 2.0),
                        ],
                    ),
                    _ => scored_shard("gamma", 1.0, &[("ordinary", 1.0)]),
                })
                .collect::<Vec<_>>()
        };
        for apply_comb_mnz in [false, true] {
            let expected = super::fuse_weighted(
                &shards([0, 1, 2]),
                NormalizationMethod::None,
                apply_comb_mnz,
                DocumentIdScope::Global,
            );
            assert_eq!(
                expected
                    .iter()
                    .map(|hit| hit.result.doc_id.as_str())
                    .collect::<Vec<_>>(),
                [
                    "z-best",
                    "a-second",
                    "ordinary",
                    "z-negative-near",
                    "a-negative-far"
                ]
            );
            // The public payload saturates, but ranking and source attribution
            // must distinguish the overflowing contributions before saturation.
            assert_eq!(expected[0].result.score.to_bits(), f32::MAX.to_bits());
            assert_eq!(expected[1].result.score.to_bits(), f32::MAX.to_bits());
            assert_eq!(expected[3].result.score.to_bits(), (-f32::MAX).to_bits());
            assert_eq!(expected[4].result.score.to_bits(), (-f32::MAX).to_bits());
            assert_eq!(expected[0].source_index, "beta");
            assert_eq!(expected[1].source_index, "alpha");
            assert_eq!(expected[3].source_index, "alpha");
            assert_eq!(expected[4].source_index, "beta");
            assert_eq!(expected[0].source_rank, expected[1].source_rank);
            assert_eq!(expected[3].source_rank, expected[4].source_rank);
            assert_finite_serialized_scores(&expected);
            for order in [[0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]] {
                assert_same_federated_hits(
                    &super::fuse_weighted(
                        &shards(order),
                        NormalizationMethod::None,
                        apply_comb_mnz,
                        DocumentIdScope::Global,
                    ),
                    &expected,
                );
            }
        }
    }

    #[test]
    fn overflowing_opposite_products_recover_small_signed_residuals() {
        let shards = |order: [usize; 3]| {
            order
                .into_iter()
                .map(|index| match index {
                    0 => scored_shard(
                        "a-positive",
                        f32::MAX,
                        &[
                            ("z-positive", f32::MAX),
                            ("zero", f32::MAX),
                            ("a-negative", f32::MAX),
                        ],
                    ),
                    1 => scored_shard(
                        "b-small",
                        1.0,
                        &[("z-positive", 3.0), ("zero", 0.0), ("a-negative", -3.0)],
                    ),
                    _ => scored_shard(
                        "c-negative",
                        f32::MAX,
                        &[
                            ("z-positive", -f32::MAX),
                            ("zero", -f32::MAX),
                            ("a-negative", -f32::MAX),
                        ],
                    ),
                })
                .collect::<Vec<_>>()
        };
        for apply_comb_mnz in [false, true] {
            let expected = super::fuse_weighted(
                &shards([0, 1, 2]),
                NormalizationMethod::None,
                apply_comb_mnz,
                DocumentIdScope::Global,
            );
            let residual = if apply_comb_mnz { 9.0_f32 } else { 3.0_f32 };
            assert_eq!(
                expected
                    .iter()
                    .map(|hit| hit.result.doc_id.as_str())
                    .collect::<Vec<_>>(),
                ["z-positive", "zero", "a-negative"]
            );
            assert_eq!(expected[0].result.score.to_bits(), residual.to_bits());
            assert_eq!(expected[1].result.score.to_bits(), 0.0_f32.to_bits());
            assert_eq!(expected[2].result.score.to_bits(), (-residual).to_bits());
            assert_finite_serialized_scores(&expected);
            for order in [[0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]] {
                assert_same_federated_hits(
                    &super::fuse_weighted(
                        &shards(order),
                        NormalizationMethod::None,
                        apply_comb_mnz,
                        DocumentIdScope::Global,
                    ),
                    &expected,
                );
            }
        }
    }

    #[test]
    fn overflowing_sums_recover_after_cancellation_of_large_contributions() {
        let mut shards = vec![
            scored_shard(
                "a-positive",
                f32::MAX,
                &[("positive", 1.0), ("negative", 1.0)],
            ),
            scored_shard(
                "b-positive",
                f32::MAX,
                &[("positive", 1.0), ("negative", 1.0)],
            ),
            scored_shard("c-small", 1.0, &[("positive", 7.0), ("negative", -7.0)]),
            scored_shard(
                "d-negative",
                f32::MAX,
                &[("positive", -1.0), ("negative", -1.0)],
            ),
            scored_shard(
                "e-negative",
                f32::MAX,
                &[("positive", -1.0), ("negative", -1.0)],
            ),
        ];
        for apply_comb_mnz in [false, true] {
            let expected = super::fuse_weighted(
                &shards,
                NormalizationMethod::None,
                apply_comb_mnz,
                DocumentIdScope::Global,
            );
            let residual = if apply_comb_mnz { 35.0_f32 } else { 7.0_f32 };
            assert_eq!(expected[0].result.doc_id, "positive");
            assert_eq!(expected[0].result.score.to_bits(), residual.to_bits());
            assert_eq!(expected[1].result.score.to_bits(), (-residual).to_bits());
            assert_finite_serialized_scores(&expected);
            shards.reverse();
            assert_same_federated_hits(
                &super::fuse_weighted(
                    &shards,
                    NormalizationMethod::None,
                    apply_comb_mnz,
                    DocumentIdScope::Global,
                ),
                &expected,
            );
        }
    }

    #[test]
    fn comb_mnz_widens_only_after_finite_sum_and_counts_distinct_shards() {
        let mut alpha = scored_shard(
            "alpha",
            1.0,
            &[
                ("z-first", f32::MAX / 2.0),
                ("a-second", f32::MAX / 3.0),
                ("repeated", f32::MAX / 8.0),
                ("repeated", f32::MAX / 8.0),
                ("z-negative-near", -f32::MAX / 3.0),
                ("a-negative-far", -f32::MAX / 2.0),
            ],
        );
        let beta = scored_shard(
            "beta",
            1.0,
            &[
                ("z-first", f32::MAX / 2.0),
                ("a-second", f32::MAX / 3.0),
                ("repeated", f32::MAX / 8.0),
                ("z-negative-near", -f32::MAX / 3.0),
                ("a-negative-far", -f32::MAX / 2.0),
            ],
        );
        // Raw repeated IDs keep the existing contribution semantics, while
        // CombMNZ counts the number of contributing shards, not duplicate rows.
        alpha.hits[3].source = ScoreSource::Lexical;
        let shards = [alpha, beta];
        let raw = super::fuse_weighted(
            &shards,
            NormalizationMethod::None,
            false,
            DocumentIdScope::Global,
        );
        assert!(raw.iter().all(|hit| hit.result.score.is_finite()));
        let hits = super::fuse_weighted(
            &shards,
            NormalizationMethod::None,
            true,
            DocumentIdScope::Global,
        );
        assert_eq!(
            hits.iter()
                .map(|hit| hit.result.doc_id.as_str())
                .collect::<Vec<_>>(),
            [
                "z-first",
                "a-second",
                "repeated",
                "z-negative-near",
                "a-negative-far"
            ]
        );
        assert_eq!(hits[0].result.score.to_bits(), f32::MAX.to_bits());
        assert_eq!(hits[1].result.score.to_bits(), f32::MAX.to_bits());
        assert_eq!(hits[3].result.score.to_bits(), (-f32::MAX).to_bits());
        assert_eq!(hits[4].result.score.to_bits(), (-f32::MAX).to_bits());
        assert_eq!(hits[2].appeared_in, ["alpha", "beta"]);
        let repeated_sum = (f32::MAX / 8.0 + f32::MAX / 8.0) + f32::MAX / 8.0;
        assert_eq!(
            hits[2].result.score.to_bits(),
            (repeated_sum * 2.0).to_bits()
        );
        assert_eq!(hits[2].result.source, ScoreSource::Hybrid);
        assert_finite_serialized_scores(&hits);

        let local = super::fuse_weighted(
            &shards,
            NormalizationMethod::None,
            true,
            DocumentIdScope::IndexLocal,
        );
        assert_eq!(local.len(), 10);
        assert!(local.iter().all(|hit| hit.appeared_in.len() == 1));
        let repeated_alpha = local
            .iter()
            .find(|hit| hit.result.doc_id == "repeated" && hit.source_index == "alpha")
            .unwrap();
        assert_eq!(
            repeated_alpha.result.score.to_bits(),
            (f32::MAX / 4.0).to_bits()
        );
        assert_finite_serialized_scores(&local);
    }

    #[test]
    fn rrf_overflow_ranks_before_bounding_public_scores() {
        let shards = [
            scored_shard("alpha", f32::MAX, &[("a-second", 1.0), ("z-first", 1.0)]),
            scored_shard(
                "beta",
                f32::MAX,
                &[("z-first", 1.0), ("spacer", 1.0), ("a-second", 1.0)],
            ),
        ];
        let hits = super::fuse_rrf(&shards, 0.0, DocumentIdScope::Global);
        assert_eq!(hits[0].result.doc_id, "z-first");
        assert_eq!(hits[1].result.doc_id, "a-second");
        assert_eq!(hits[0].result.score.to_bits(), f32::MAX.to_bits());
        assert_eq!(hits[1].result.score.to_bits(), f32::MAX.to_bits());
        assert_eq!(hits[0].source_rank, hits[1].source_rank);
        assert_eq!(hits[0].appeared_in, hits[1].appeared_in);
        assert_finite_serialized_scores(&hits);
    }

    #[test]
    fn normalized_extreme_scores_and_weights_keep_global_rank_order() {
        let shards = [
            scored_shard(
                "alpha",
                f32::MAX,
                &[
                    ("a-second", f32::MAX),
                    ("z-first", f32::MAX / 2.0),
                    ("low", -f32::MAX),
                ],
            ),
            scored_shard(
                "beta",
                f32::MAX,
                &[
                    ("z-first", f32::MAX),
                    ("a-second", f32::MAX / 4.0),
                    ("low", -f32::MAX),
                ],
            ),
        ];
        for normalization in [NormalizationMethod::MinMax, NormalizationMethod::ZScore] {
            for apply_comb_mnz in [false, true] {
                let hits = super::fuse_weighted(
                    &shards,
                    normalization,
                    apply_comb_mnz,
                    DocumentIdScope::Global,
                );
                assert_eq!(
                    hits.iter()
                        .map(|hit| hit.result.doc_id.as_str())
                        .collect::<Vec<_>>(),
                    ["z-first", "a-second", "low"]
                );
                assert_eq!(hits[0].source_index, "beta");
                assert_eq!(hits[1].source_index, "alpha");
                assert_eq!(hits[0].source_rank, hits[1].source_rank);
                assert_eq!(hits[0].result.score.to_bits(), f32::MAX.to_bits());
                assert_eq!(hits[1].result.score.to_bits(), f32::MAX.to_bits());
                assert_finite_serialized_scores(&hits);
            }
        }
    }

    #[test]
    fn one_overflowing_document_keeps_other_documents_ordinary_rounding() {
        let mut shards = rounding_sensitive_shards([0, 1, 2]);
        shards.push(scored_shard(
            "overflow",
            f32::MAX,
            &[("overflow", f32::MAX)],
        ));
        let hits = super::fuse_weighted(
            &shards,
            NormalizationMethod::None,
            false,
            DocumentIdScope::Global,
        );
        assert_eq!(
            hits.iter()
                .map(|hit| hit.result.doc_id.as_str())
                .collect::<Vec<_>>(),
            ["overflow", "competitor", "shared"]
        );
        assert_eq!(
            hits[1].result.score.to_bits(),
            (1.0 + f32::EPSILON).to_bits()
        );
        assert_eq!(hits[2].result.score.to_bits(), 1.0_f32.to_bits());
        assert_finite_serialized_scores(&hits);
    }

    #[test]
    fn weighted_federation_preserves_extreme_score_order_and_source_attribution() {
        let hit = |doc_id: &str, score: f32| frankensearch_core::ScoredResult {
            doc_id: doc_id.into(),
            score,
            source: ScoreSource::SemanticFast,
            index: None,
            fast_score: None,
            quality_score: None,
            lexical_score: None,
            rerank_score: None,
            explanation: None,
            metadata: None,
        };
        let shards = |scale| {
            vec![
                super::ShardResult {
                    name: "alpha".to_owned(),
                    weight: 1.0,
                    hits: vec![
                        hit("z-best", scale),
                        hit("middle", 0.0),
                        hit("a-low", -scale),
                        hit("invalid", f32::NAN),
                    ],
                },
                super::ShardResult {
                    name: "beta".to_owned(),
                    weight: 0.5,
                    hits: vec![
                        hit("middle", scale),
                        hit("z-best", 0.0),
                        hit("a-low", -scale),
                        hit("invalid", f32::INFINITY),
                    ],
                },
            ]
        };
        let ordinary = shards(1.0);
        let extreme = shards(f32::MAX);
        for apply_comb_mnz in [false, true] {
            let raw = super::fuse_weighted(
                &ordinary,
                NormalizationMethod::None,
                apply_comb_mnz,
                DocumentIdScope::Global,
            );
            assert!(raw.iter().all(|hit| hit.result.doc_id != "invalid"));

            let mut mixed = shards(1.0);
            mixed[1].hits.last_mut().unwrap().score = -0.25;
            let raw = super::fuse_weighted(
                &mixed,
                NormalizationMethod::None,
                apply_comb_mnz,
                DocumentIdScope::Global,
            );
            let hit = raw
                .iter()
                .find(|hit| hit.result.doc_id == "invalid")
                .unwrap();
            assert_eq!(hit.appeared_in, ["beta"]);
            assert_eq!(hit.source_index, "beta");
            assert_eq!(hit.result.score.to_bits(), (-0.125_f32).to_bits());
        }
        for normalization in [NormalizationMethod::MinMax, NormalizationMethod::ZScore] {
            for apply_comb_mnz in [false, true] {
                // Positive rescaling of each shard cannot change normalized
                // fusion, even when the finite raw scores span the f32 domain.
                let expected = super::fuse_weighted(
                    &ordinary,
                    normalization,
                    apply_comb_mnz,
                    DocumentIdScope::Global,
                );
                let actual = super::fuse_weighted(
                    &extreme,
                    normalization,
                    apply_comb_mnz,
                    DocumentIdScope::Global,
                );
                assert_eq!(
                    actual
                        .iter()
                        .map(|hit| hit.result.doc_id.as_str())
                        .collect::<Vec<_>>(),
                    ["z-best", "middle", "a-low", "invalid"]
                );
                assert_eq!(actual.len(), expected.len());
                for (actual, expected) in actual.iter().zip(&expected) {
                    assert!(actual.result.score.is_finite());
                    assert!(
                        (actual.result.score - expected.result.score).abs() <= 1e-6,
                        "{normalization:?} changed the fused score for {}",
                        actual.result.doc_id
                    );
                    assert_eq!(actual.source_index, expected.source_index);
                    assert_eq!(actual.source_rank, expected.source_rank);
                    assert_eq!(actual.appeared_in, ["alpha", "beta"]);
                }
            }
        }
    }

    #[test]
    fn delayed_shard_cannot_change_the_top_one_cutoff() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            for delay_heavy in [false, true] {
                let (_heavy_dir, heavy) = if delay_heavy {
                    build_yielding_searcher(&[("shared", &[1.0, 0.0])])
                } else {
                    build_searcher(&[("shared", &[1.0, 0.0])])
                };
                let (_light_dir, light) = build_searcher(&[("shared", &[1.0, 0.0])]);
                let (_competitor_dir, competitor) = build_searcher(&[("competitor", &[1.0, 0.0])]);
                let federated = FederatedSearcher::new()
                    .with_config(FederatedConfig {
                        fusion_method: FederatedFusion::Rrf { k: 0.0 },
                        min_indices: 4,
                        ..FederatedConfig::default()
                    })
                    .add_index("a-heavy", heavy, 1.0)
                    .add_index("b-light", Arc::clone(&light), f32::EPSILON / 2.0)
                    .add_index("c-light", light, f32::EPSILON / 2.0)
                    .add_index("z-competitor", competitor, 1.0 + f32::EPSILON);
                let response = federated.search(&cx, "query", 1, |_| None).await.unwrap();
                assert!(response.coverage.is_complete());
                assert_eq!(response.coverage.answered.len(), 4);
                assert_eq!(response.hits.len(), 1);
                assert_eq!(response.hits[0].result.doc_id, "competitor");
                assert_eq!(
                    response.hits[0].result.score.to_bits(),
                    (1.0 + f32::EPSILON).to_bits(),
                );
            }
        });
    }

    #[test]
    fn duplicate_dispatched_names_are_rejected_before_gathering() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let (_pending_dir, pending) = build_pending_searcher(&[("doc", &[1.0, 0.0])]);
            let federated = FederatedSearcher::new()
                .with_config(FederatedConfig {
                    per_index_timeout_ms: 0,
                    ..FederatedConfig::default()
                })
                .add_index("duplicate", Arc::clone(&pending), 1.0)
                .add_index("duplicate", pending, 1.0);
            let error = federated
                .search(&cx, "query", 1, |_| None)
                .await
                .expect_err("duplicate names must fail before shard timeouts");
            assert!(matches!(
                error,
                SearchError::InvalidConfig { field, value, .. }
                    if field == "federated.indices" && value == "duplicate_name"
            ));
        });
    }

    #[test]
    fn undispatched_duplicate_does_not_change_the_selected_fanout() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let (_index_dir, index) = build_searcher(&[("doc", &[1.0, 0.0])]);
            let federated = FederatedSearcher::new()
                .with_config(FederatedConfig {
                    max_indices: 1,
                    ..FederatedConfig::default()
                })
                .add_index("selected", Arc::clone(&index), 1.0)
                .add_index("selected", index, 1.0);
            let response = federated.search(&cx, "query", 1, |_| None).await.unwrap();
            assert_eq!(response.hits.len(), 1);
            assert_eq!(response.coverage.queried, vec!["selected".to_owned()]);
            assert!(response.coverage.is_complete());
        });
    }

    #[test]
    fn explicit_index_selection_routes_only_to_named_shards_and_preserves_local_ids() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let (_dir, index) = build_searcher(&[("doc", &[1.0, 0.0])]);
            let all = FederatedSearcher::new()
                .with_index_local_ids()
                .with_config(FederatedConfig {
                    max_indices: 2,
                    min_indices: 2,
                    ..FederatedConfig::default()
                })
                .add_index("ambiguous", Arc::clone(&index), 1.0)
                .add_index("ambiguous", Arc::clone(&index), 1.0)
                .add_index("west", Arc::clone(&index), 1.0)
                .add_index("east", index, 1.0);
            for invalid in [
                &[][..],
                &["east"],
                &["east", "east"],
                &["east", "missing"],
                &["east", "ambiguous"],
                &["east", "west", "ambiguous"],
            ] {
                assert!(all.select_indices(invalid).is_err());
            }
            let selected = all.select_indices(&["east", "west"]).unwrap();
            let response = selected.search(&cx, "query", 2, |_| None).await.unwrap();
            assert_eq!(response.coverage.queried, ["west", "east"]);
            assert!(response.coverage.is_complete());
            assert_eq!(response.hits.len(), 2);
            assert!(response.hits.iter().all(|hit| hit.result.doc_id == "doc"));
            assert_ne!(response.hits[0].source_index, response.hits[1].source_index);
        });
    }

    #[test]
    fn indexed_text_filters_equal_ids_using_the_originating_store() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let (_keep_dir, keep) = build_searcher(&[("shared", &[1.0, 0.0])]);
            let (_drop_dir, drop) = build_yielding_searcher(&[("shared", &[1.0, 0.0])]);
            let stores = std::collections::BTreeMap::from([
                (
                    "keep".to_owned(),
                    std::collections::BTreeMap::from([("shared".to_owned(), "keep".to_owned())]),
                ),
                (
                    "drop".to_owned(),
                    std::collections::BTreeMap::from([("shared".to_owned(), "dropme".to_owned())]),
                ),
            ]);
            let federated = FederatedSearcher::new()
                .add_index("keep", keep, 1.0)
                .add_index("drop", drop, 1.0);
            let response = federated
                .search_with_index_text(&cx, "query -dropme", 10, |index, doc_id| {
                    stores
                        .get(index)
                        .and_then(|store| store.get(doc_id))
                        .cloned()
                })
                .await
                .unwrap();
            assert!(response.coverage.is_complete());
            assert_eq!(response.coverage.answered.len(), 2);
            assert_eq!(response.hits.len(), 1);
            assert_eq!(response.hits[0].result.doc_id, "shared");
            assert_eq!(response.hits[0].source_index, "keep");
            assert_eq!(response.hits[0].appeared_in, vec!["keep".to_owned()]);
        });
    }

    #[test]
    fn indexed_text_preserves_shared_provider_results_and_global_fusion() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let (_index_dir, index) =
                build_searcher(&[("shared", &[1.0, 0.0]), ("excluded", &[0.5, 0.5])]);
            let texts = std::collections::BTreeMap::from([
                ("shared".to_owned(), "keep".to_owned()),
                ("excluded".to_owned(), "dropme".to_owned()),
            ]);
            let federated = FederatedSearcher::new()
                .add_index("a", Arc::clone(&index), 1.0)
                .add_index("b", index, 2.0);
            let shared = federated
                .search(&cx, "query -dropme", 10, |doc_id| {
                    texts.get(doc_id).cloned()
                })
                .await
                .unwrap();
            let indexed = federated
                .search_with_index_text(&cx, "query -dropme", 10, |_index, doc_id| {
                    texts.get(doc_id).cloned()
                })
                .await
                .unwrap();
            assert_same_federated_hits(&indexed.hits, &shared.hits);
            assert_eq!(indexed.hits.len(), 1);
            assert_eq!(indexed.hits[0].result.doc_id, "shared");
            assert_eq!(indexed.hits[0].appeared_in, vec!["a", "b"]);
            assert_eq!(indexed.hits[0].source_index, "b");
            assert!(indexed.coverage.is_complete());
        });
    }

    #[test]
    fn index_local_ids_preserve_independent_hits_and_deterministic_cutoffs() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let (_left, left) = build_searcher(&[("1", &[1.0, 0.0])]);
            let (_right, right) = build_searcher(&[("1", &[1.0, 0.0])]);
            for fusion_method in [
                FederatedFusion::default(),
                FederatedFusion::WeightedScore {
                    normalization: NormalizationMethod::None,
                },
                FederatedFusion::CombMnz {
                    normalization: NormalizationMethod::None,
                },
            ] {
                let federated = FederatedSearcher::new()
                    .with_index_local_ids()
                    .with_config(FederatedConfig {
                        fusion_method,
                        ..FederatedConfig::default()
                    })
                    .add_index("z", Arc::clone(&right), 1.0)
                    .add_index("a", Arc::clone(&left), 1.0);
                let single = FederatedSearcher::new()
                    .with_config(FederatedConfig {
                        fusion_method,
                        ..FederatedConfig::default()
                    })
                    .add_index("a", Arc::clone(&left), 1.0)
                    .search(&cx, "query", 1, |_| None)
                    .await
                    .unwrap();
                for limit in [1, 2] {
                    let response = federated
                        .search(&cx, "query", limit, |_| None)
                        .await
                        .unwrap();
                    assert!(response.coverage.is_complete());
                    assert_eq!(response.hits.len(), limit);
                    for (hit, name) in response.hits.iter().zip(["a", "z"]) {
                        assert_eq!(hit.result.doc_id, "1");
                        assert_eq!(hit.source_index, name);
                        assert_eq!(hit.appeared_in, [name]);
                        assert_eq!(hit.source_rank, 0);
                        assert_eq!(hit.result.source, single.hits[0].result.source);
                        assert_eq!(
                            hit.result.score.to_bits(),
                            single.hits[0].result.score.to_bits()
                        );
                    }
                }
                let response = federated
                    .search_with_index_text(&cx, "query -old", 2, |name, id| {
                        assert_eq!(id, "1");
                        Some(if name == "a" { "old" } else { "new" }.to_owned())
                    })
                    .await
                    .unwrap();
                assert_eq!(response.hits.len(), 1);
                assert_eq!(response.hits[0].source_index, "z");
            }
        });
    }

    #[test]
    fn indexed_text_never_reads_an_undispatched_store() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let (_index_dir, index) = build_searcher(&[("doc", &[1.0, 0.0])]);
            let calls = AtomicU64::new(0);
            let federated = FederatedSearcher::new()
                .with_config(FederatedConfig {
                    max_indices: 1,
                    ..FederatedConfig::default()
                })
                .add_index("selected", Arc::clone(&index), 1.0)
                .add_index("undispatched", index, 1.0);
            let response = federated
                .search_with_index_text(&cx, "query -dropme", 10, |name, doc_id| {
                    assert_eq!(name, "selected");
                    assert_eq!(doc_id, "doc");
                    calls.fetch_add(1, Ordering::Relaxed);
                    Some("keep".to_owned())
                })
                .await
                .unwrap();
            assert!(calls.load(Ordering::Relaxed) > 0);
            assert_eq!(response.hits.len(), 1);
            assert_eq!(response.coverage.queried, vec!["selected".to_owned()]);
            assert!(response.coverage.is_complete());
        });
    }

    #[test]
    fn standalone_keyword_shards_fuse_filtered_pinned_readers_and_enforce_semantic_modes() {
        use crate::searcher::SearchExecutionMode;
        use frankensearch_core::filter::{IncludeDocIdsFilter, SearchFilter};
        use frankensearch_core::{LexicalRead, ScoredResult};

        #[derive(Clone)]
        struct Reader {
            name: &'static str,
            pinned: bool,
            pin_count: Arc<AtomicU64>,
        }
        impl LexicalRead for Reader {
            fn pin_search<'a>(
                &'a self,
                _: &'a asupersync::Cx,
            ) -> SearchFuture<'a, Option<Arc<dyn LexicalRead>>> {
                assert!(!self.pinned);
                self.pin_count.fetch_add(1, Ordering::Relaxed);
                let pinned: Arc<dyn LexicalRead> = Arc::new(Self {
                    pinned: true,
                    ..self.clone()
                });
                Box::pin(async move { Ok(Some(pinned)) })
            }
            fn search<'a>(
                &'a self,
                _: &'a asupersync::Cx,
                query: &'a str,
                limit: usize,
            ) -> SearchFuture<'a, Vec<ScoredResult>> {
                assert!(self.pinned);
                assert_eq!(query, "documents");
                Box::pin(async move {
                    Ok([self.name, "shared"]
                        .into_iter()
                        .zip([10.0, 4.0])
                        .take(limit)
                        .map(|(id, score)| ScoredResult {
                            doc_id: id.into(),
                            score,
                            source: ScoreSource::Lexical,
                            index: None,
                            lexical_score: Some(score),
                            fast_score: None,
                            quality_score: None,
                            rerank_score: None,
                            explanation: None,
                            metadata: Some(Arc::new(serde_json::json!({ "archive": self.name }))),
                        })
                        .collect())
                })
            }
            fn doc_count(&self) -> SearchResult<usize> {
                Ok(2)
            }
        }
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let pins = Arc::new(AtomicU64::new(0));
            let reader = |name| {
                Arc::new(Reader {
                    name,
                    pinned: false,
                    pin_count: pins.clone(),
                })
            };
            let federation = FederatedSearcher::new()
                .with_config(FederatedConfig {
                    min_indices: 2,
                    candidate_pool_factor: 1,
                    ..FederatedConfig::default()
                })
                .add_lexical_index("old", reader("old"), 1.0)
                .add_lexical_index("recent", reader("recent"), 2.0);
            let filter = IncludeDocIdsFilter::new(["shared"]);
            for mode in [
                SearchExecutionMode::Progressive,
                SearchExecutionMode::LexicalOnly,
            ] {
                let response = federation
                    .search_with_mode(
                        &cx,
                        "documents",
                        1,
                        mode,
                        |_| Some(&filter as &dyn SearchFilter),
                        |_, _| panic!("unexpected text lookup"),
                    )
                    .await
                    .unwrap();
                assert!(response.coverage.is_complete());
                assert_eq!(response.hits.len(), 1);
                let hit = &response.hits[0];
                assert_eq!(hit.appeared_in, ["old", "recent"]);
                assert_eq!(hit.source_index, "recent");
                assert_eq!(hit.result.doc_id, "shared");
                assert_eq!(hit.result.source, ScoreSource::Lexical);
                assert_eq!(hit.result.lexical_score, Some(4.0));
                assert_eq!(hit.result.metadata.as_ref().unwrap()["archive"], "recent");
            }
            assert_eq!(pins.load(Ordering::Relaxed), 4);
            let (_dir, semantic) = build_searcher(&[("vector", &[1.0, 0.0])]);
            let mixed = FederatedSearcher::new()
                .add_lexical_index("old", reader("old"), 1.0)
                .add_index("semantic", semantic, 1.0);
            let response = mixed
                .search_with_mode(
                    &cx,
                    "documents",
                    5,
                    SearchExecutionMode::Progressive,
                    |_| None,
                    |_, _| None,
                )
                .await
                .unwrap();
            assert!(response.coverage.is_complete());
            assert!(
                response
                    .hits
                    .iter()
                    .any(|hit| hit.result.doc_id == "vector")
            );
            assert!(response.hits.iter().any(|hit| hit.result.doc_id == "old"));
            let response = mixed
                .search_with_mode(
                    &cx,
                    "documents",
                    1,
                    SearchExecutionMode::FastOnly,
                    |_| None,
                    |_, _| None,
                )
                .await
                .unwrap();
            assert_eq!(response.coverage.answered, ["semantic"]);
            assert_eq!(response.coverage.failed.len(), 1);
            assert_eq!(response.coverage.failed[0].index, "old");
            for mode in [
                SearchExecutionMode::FastOnly,
                SearchExecutionMode::QualityOnly,
            ] {
                let err = federation
                    .search_with_mode(&cx, "", 0, mode, |_| None, |_, _| None)
                    .await
                    .unwrap_err();
                assert!(
                    matches!(err, SearchError::InvalidConfig { field, .. } if field == "federated.shard.mode")
                );
            }
            assert_eq!(pins.load(Ordering::Relaxed), 5);
        });
    }

    #[test]
    fn filters_select_local_tail_before_the_federated_cutoff() {
        use frankensearch_core::filter::IncludeDocIdsFilter;

        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let mut documents = (0..96)
                .map(|number| (format!("denied-{number}"), vec![1.0, 0.0]))
                .collect::<Vec<_>>();
            documents.push(("allowed-tail".to_owned(), vec![0.1, 0.9]));
            let records = documents
                .iter()
                .map(|(id, vector)| (id.as_str(), vector.as_slice()))
                .collect::<Vec<_>>();
            let (_directory, searcher) = build_searcher(&records);
            let federated = FederatedSearcher::new()
                .with_config(FederatedConfig {
                    candidate_pool_factor: 1,
                    ..FederatedConfig::default()
                })
                .add_index("primary", searcher, 1.0);
            let filter = IncludeDocIdsFilter::new(["allowed-tail"]);
            let hydrated = AtomicU64::new(0);
            let response = federated
                .search_with_filter(&cx, "query -omit", 1, Some(&filter), |doc_id| {
                    assert_eq!(doc_id, "allowed-tail", "denied text must not be read");
                    hydrated.fetch_add(1, Ordering::Relaxed);
                    Some("permitted source".to_owned())
                })
                .await
                .unwrap();
            assert!(hydrated.load(Ordering::Relaxed) > 0);
            assert!(response.coverage.is_complete());
            assert_eq!(response.hits.len(), 1);
            assert_eq!(response.hits[0].result.doc_id, "allowed-tail");
            assert_eq!(response.hits[0].source_rank, 0);
        });
    }

    #[test]
    fn sibling_revocation_excludes_a_completed_shard_from_fusion_and_quorum() {
        use std::sync::atomic::AtomicBool;

        use frankensearch_core::filter::SearchFilter;

        struct LiveFilter<'a>(&'a AtomicBool);

        impl SearchFilter for LiveFilter<'_> {
            fn matches(&self, _id: &str, _metadata: Option<&serde_json::Value>) -> bool {
                !self.0.load(Ordering::SeqCst)
            }

            fn name(&self) -> &'static str {
                "live-filter"
            }
        }

        for min_indices in [1, 2] {
            asupersync::test_utils::run_test_with_cx(move |cx| async move {
                let (_first_dir, first) = build_searcher(&[("shared", &[1.0, 0.0])]);
                let (_later_dir, later) = build_yielding_searcher(&[("shared", &[1.0, 0.0])]);
                let revoked = AtomicBool::new(false);
                let filter = LiveFilter(&revoked);
                let federated = FederatedSearcher::new()
                    .with_config(FederatedConfig {
                        min_indices,
                        ..FederatedConfig::default()
                    })
                    .add_index("first", first, 10.0)
                    .add_index("later", later, 1.0);
                let outcome = federated
                    .search_with_index_filter(
                        &cx,
                        "query -omit",
                        1,
                        |name| (name == "first").then_some(&filter as &dyn SearchFilter),
                        |name, _| {
                            if name == "later" {
                                revoked.store(true, Ordering::SeqCst);
                            }
                            Some("keep".to_owned())
                        },
                    )
                    .await;
                assert!(revoked.load(Ordering::SeqCst));
                if min_indices == 2 {
                    assert!(matches!(
                        outcome,
                        Err(SearchError::FederatedInsufficientResponses {
                            required: 2,
                            received: 1,
                        })
                    ));
                } else {
                    let response = outcome.unwrap();
                    assert_eq!(response.coverage.answered, ["later"]);
                    assert_eq!(response.coverage.failed.len(), 1);
                    assert_eq!(response.coverage.failed[0].index, "first");
                    assert_eq!(response.hits.len(), 1);
                    assert_eq!(response.hits[0].source_index, "later");
                    assert_eq!(response.hits[0].appeared_in, ["later"]);
                    assert!(!response.coverage.is_complete());
                }
            });
        }
    }

    #[test]
    fn indexed_filters_borrow_request_state_and_keep_equal_ids_source_local() {
        use frankensearch_core::filter::{IncludeDocIdsFilter, SearchFilter};

        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let (_first_directory, first) = build_searcher(&[("shared", &[1.0, 0.0])]);
            let (_second_directory, second) = build_yielding_searcher(&[("shared", &[1.0, 0.0])]);
            let deny = IncludeDocIdsFilter::new(std::iter::empty::<&str>());
            let allow = IncludeDocIdsFilter::new(["shared"]);
            let filters = std::collections::BTreeMap::from([
                ("first", &deny as &dyn SearchFilter),
                ("second", &allow as &dyn SearchFilter),
            ]);
            let first_calls = AtomicU64::new(0);
            let second_calls = AtomicU64::new(0);
            let text_calls = AtomicU64::new(0);
            let request_text = String::from("allowed source from second");
            let federated = FederatedSearcher::new()
                .with_config(FederatedConfig {
                    candidate_pool_factor: 1,
                    min_indices: 2,
                    max_indices: 2,
                    ..FederatedConfig::default()
                })
                .add_index("first", Arc::clone(&first), 10.0)
                .add_index("second", second, 2.0)
                .add_index("undispatched", first, 100.0);
            let response = federated
                .search_with_index_filter(
                    &cx,
                    "query -omit",
                    1,
                    |name| {
                        match name {
                            "first" => first_calls.fetch_add(1, Ordering::Relaxed),
                            "second" => second_calls.fetch_add(1, Ordering::Relaxed),
                            _ => panic!("an undispatched shard cannot resolve a filter"),
                        };
                        filters.get(name).copied()
                    },
                    |name, doc_id| {
                        assert_eq!(name, "second", "denied shards cannot hydrate this ID");
                        assert_eq!(doc_id, "shared");
                        text_calls.fetch_add(1, Ordering::Relaxed);
                        Some(request_text.clone())
                    },
                )
                .await
                .unwrap();
            assert_eq!(first_calls.load(Ordering::Relaxed), 1);
            assert_eq!(second_calls.load(Ordering::Relaxed), 1);
            assert!(text_calls.load(Ordering::Relaxed) > 0);
            assert!(response.coverage.is_complete());
            assert_eq!(response.coverage.answered.len(), 2);
            assert_eq!(response.hits.len(), 1);
            let hit = &response.hits[0];
            assert_eq!(hit.result.doc_id, "shared");
            assert_eq!(hit.source_index, "second");
            assert_eq!(hit.source_rank, 0);
            assert_eq!(hit.appeared_in, vec!["second"]);
            assert_eq!(hit.result.score.to_bits(), (2.0_f32 / 61.0).to_bits());
        });
    }

    #[test]
    fn absent_federated_filters_preserve_existing_fusion_and_text_behavior() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let (_directory, searcher) =
                build_searcher(&[("shared", &[1.0, 0.0]), ("excluded", &[0.5, 0.5])]);
            let texts =
                std::collections::BTreeMap::from([("shared", "keep"), ("excluded", "omit")]);
            let federated = FederatedSearcher::new()
                .add_index("first", Arc::clone(&searcher), 1.0)
                .add_index("second", searcher, 2.0);
            let expected = federated
                .search_with_index_text(&cx, "query -omit", 10, |_, id| {
                    texts.get(id).map(|text| (*text).to_owned())
                })
                .await
                .unwrap();
            let shared = federated
                .search_with_filter(&cx, "query -omit", 10, None, |id| {
                    texts.get(id).map(|text| (*text).to_owned())
                })
                .await
                .unwrap();
            let indexed = federated
                .search_with_index_filter(
                    &cx,
                    "query -omit",
                    10,
                    |_| None,
                    |_, id| texts.get(id).map(|text| (*text).to_owned()),
                )
                .await
                .unwrap();
            assert_same_federated_hits(&shared.hits, &expected.hits);
            assert_same_federated_hits(&indexed.hits, &expected.hits);
            assert!(shared.coverage.is_complete());
            assert!(indexed.coverage.is_complete());
            assert_eq!(indexed.hits.len(), 1);
            assert_eq!(indexed.hits[0].appeared_in, vec!["first", "second"]);
        });
    }

    #[test]
    fn federated_filters_preserve_shard_failure_and_minimum_coverage() {
        use frankensearch_core::filter::IncludeDocIdsFilter;

        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let (_healthy_directory, healthy) =
                build_searcher(&[("denied", &[1.0, 0.0]), ("allowed", &[0.1, 0.9])]);
            let (_failed_directory, failed) = build_failing_searcher(&[("allowed", &[1.0, 0.0])]);
            let filter = IncludeDocIdsFilter::new(["allowed"]);
            for required in [1, 2] {
                let federated = FederatedSearcher::new()
                    .with_config(FederatedConfig {
                        min_indices: required,
                        candidate_pool_factor: 1,
                        ..FederatedConfig::default()
                    })
                    .add_index("healthy", Arc::clone(&healthy), 1.0)
                    .add_index("failed", Arc::clone(&failed), 1.0);
                let result = federated
                    .search_with_filter(&cx, "query", 1, Some(&filter), |_| None)
                    .await;
                if required == 1 {
                    let response = result.unwrap();
                    assert_eq!(response.hits.len(), 1);
                    assert_eq!(response.hits[0].result.doc_id, "allowed");
                    assert_eq!(response.coverage.answered, vec!["healthy"]);
                    assert_eq!(response.coverage.failed.len(), 1);
                    assert_eq!(response.coverage.failed[0].index, "failed");
                    assert!(!response.coverage.is_complete());
                } else {
                    assert!(matches!(
                        result,
                        Err(SearchError::FederatedInsufficientResponses {
                            required: 2,
                            received: 1,
                        })
                    ));
                }
            }
        });
    }

    #[test]
    fn filtered_timeout_retains_only_admitted_hits_and_never_hides_cancellation() {
        use frankensearch_core::filter::IncludeDocIdsFilter;

        for cancel_on_drop in [false, true] {
            asupersync::test_utils::run_test_with_cx(move |cx| async move {
                let quality = Arc::new(PendingEmbedder {
                    cancel_on_drop,
                    ..PendingEmbedder::new("pending-quality", 2)
                });
                let (_directory, searcher) = build_refining_searcher(
                    &[
                        ("denied", &[1.0, 0.0], &[1.0, 0.0]),
                        ("allowed", &[0.1, 0.9], &[0.1, 0.9]),
                    ],
                    quality.clone(),
                );
                let federated = FederatedSearcher::new()
                    .with_config(FederatedConfig {
                        per_index_timeout_ms: 1_000,
                        candidate_pool_factor: 1,
                        ..FederatedConfig::default()
                    })
                    .add_index("pending-quality", searcher, 1.0);
                let filter = IncludeDocIdsFilter::new(["allowed"]);
                let result = federated
                    .search_with_filter(
                        &cx,
                        "find related retry behavior",
                        1,
                        Some(&filter),
                        |doc_id| {
                            assert_eq!(doc_id, "allowed", "denied text must not be read");
                            Some("permitted source".to_owned())
                        },
                    )
                    .await;
                assert_eq!(quality.started.load(Ordering::SeqCst), 1);
                assert_eq!(quality.dropped.load(Ordering::SeqCst), 1);
                if cancel_on_drop {
                    assert!(matches!(result, Err(SearchError::Cancelled { .. })));
                } else {
                    let response = result.unwrap();
                    assert_eq!(response.hits.len(), 1);
                    assert_eq!(response.hits[0].result.doc_id, "allowed");
                    assert_eq!(response.coverage.answered, vec!["pending-quality"]);
                    assert_eq!(
                        response.coverage.refinement_timed_out,
                        vec!["pending-quality"]
                    );
                    assert!(response.coverage.timed_out.is_empty());
                    assert!(!response.coverage.is_complete());
                }
            });
        }
    }

    #[test]
    fn filtered_federation_deadline_rechecks_metadata_learned_after_initial() {
        use frankensearch_core::filter::{DocTypeFilter, SearchFilter};
        use frankensearch_core::{LexicalRead, ScoredResult};

        struct MetadataState {
            revoke_initial: bool,
            cancel_on_drop: bool,
            pins: AtomicU64,
            lookups: AtomicU64,
            initial_lookups: AtomicU64,
            pending_drops: AtomicU64,
        }

        #[derive(Clone)]
        struct LateMetadata(Arc<MetadataState>);

        struct DeadlineFilter<'a> {
            inner: DocTypeFilter,
            state: &'a MetadataState,
            cx: &'a asupersync::Cx,
            cancel_on_recheck: bool,
        }

        impl SearchFilter for DeadlineFilter<'_> {
            fn matches(&self, id: &str, metadata: Option<&serde_json::Value>) -> bool {
                if self.cancel_on_recheck && self.state.pending_drops.load(Ordering::SeqCst) > 0 {
                    self.cx.cancel_with(
                        asupersync::CancelKind::User,
                        Some("cancel while validating timed-out fallback"),
                    );
                }
                self.inner.matches(id, metadata)
            }

            fn name(&self) -> &'static str {
                "deadline-filter"
            }
        }

        struct PendingMetadataDrop<'a> {
            state: &'a MetadataState,
            cx: &'a asupersync::Cx,
        }

        impl Drop for PendingMetadataDrop<'_> {
            fn drop(&mut self) {
                self.state.pending_drops.fetch_add(1, Ordering::SeqCst);
                if self.state.cancel_on_drop {
                    self.cx.cancel_with(
                        asupersync::CancelKind::User,
                        Some("cancel while dropping timed-out metadata refill"),
                    );
                }
            }
        }

        impl LexicalRead for LateMetadata {
            fn search<'a>(
                &'a self,
                _cx: &'a asupersync::Cx,
                _query: &'a str,
                _limit: usize,
            ) -> SearchFuture<'a, Vec<ScoredResult>> {
                Box::pin(async { Ok(Vec::new()) })
            }

            fn pin_search<'a>(
                &'a self,
                _cx: &'a asupersync::Cx,
            ) -> SearchFuture<'a, Option<Arc<dyn LexicalRead>>> {
                self.0.pins.fetch_add(1, Ordering::SeqCst);
                let reader: Arc<dyn LexicalRead> = Arc::new(self.clone());
                Box::pin(async move { Ok(Some(reader)) })
            }

            fn metadata_for_documents<'a>(
                &'a self,
                cx: &'a asupersync::Cx,
                ids: &'a [&str],
            ) -> SearchFuture<'a, Vec<Option<Arc<serde_json::Value>>>> {
                Box::pin(async move {
                    self.0.lookups.fetch_add(1, Ordering::SeqCst);
                    if ids.contains(&"quality-tail") {
                        let _drop = PendingMetadataDrop { state: &self.0, cx };
                        return std::future::pending().await;
                    }
                    Ok(ids
                        .iter()
                        .map(|id| {
                            let allowed = if *id == "initial" {
                                if self.0.initial_lookups.fetch_add(1, Ordering::SeqCst) == 0 {
                                    return None;
                                }
                                !self.0.revoke_initial
                            } else {
                                false
                            };
                            let doc_type = if allowed { "keep" } else { "blocked" };
                            Some(Arc::new(serde_json::json!({"doc_type": doc_type})))
                        })
                        .collect())
                })
            }

            fn doc_count(&self) -> SearchResult<usize> {
                Ok(7)
            }
        }

        for (revoke_initial, min_indices, cancel_on_drop, cancel_on_recheck) in [
            (true, 1, false, false),
            (false, 1, false, false),
            (true, 2, false, false),
            (true, 1, true, false),
            (false, 1, false, true),
        ] {
            asupersync::test_utils::run_test_with_cx(move |cx| async move {
                // A short query's default multiplier selects six quality rows.
                // Only the next refill reaches the pending tail, after quality
                // has resolved the Initial document's unknown metadata.
                let records: &[(&str, &[f32], &[f32])] = &[
                    ("initial", &[1.0, 0.0], &[1.0, 0.0, 0.0]),
                    ("blocked-a", &[], &[0.8, 0.6, 0.0]),
                    ("blocked-b", &[], &[0.8, 0.6, 0.0]),
                    ("blocked-c", &[], &[0.8, 0.6, 0.0]),
                    ("blocked-d", &[], &[0.8, 0.6, 0.0]),
                    ("blocked-e", &[], &[0.8, 0.6, 0.0]),
                    ("quality-tail", &[], &[0.0, 1.0, 0.0]),
                ];
                let fast_calls = Arc::new(AtomicU64::new(0));
                let quality_calls = Arc::new(AtomicU64::new(0));
                let (_directory, child) = build_counted_quality_searcher(
                    records,
                    Some(Arc::new(StubEmbedder::new("quality", 3))),
                    Arc::clone(&fast_calls),
                    Arc::clone(&quality_calls),
                );
                let state = Arc::new(MetadataState {
                    revoke_initial,
                    cancel_on_drop,
                    pins: AtomicU64::new(0),
                    lookups: AtomicU64::new(0),
                    initial_lookups: AtomicU64::new(0),
                    pending_drops: AtomicU64::new(0),
                });
                let child = Arc::new(
                    Arc::try_unwrap(child)
                        .expect("fixture has one searcher owner")
                        .with_lexical(Arc::new(LateMetadata(Arc::clone(&state)))),
                );
                let (_healthy_directory, healthy) = build_searcher(&[("healthy", &[1.0, 0.0])]);
                let federated = FederatedSearcher::new()
                    .with_config(FederatedConfig {
                        per_index_timeout_ms: 1_000,
                        candidate_pool_factor: 1,
                        min_indices,
                        ..FederatedConfig::default()
                    })
                    .add_index("late-metadata", child, 1.0)
                    .add_index("healthy", healthy, 1.0);
                let filter = DeadlineFilter {
                    inner: DocTypeFilter::new(["keep"]),
                    state: &state,
                    cx: &cx,
                    cancel_on_recheck,
                };
                let outcome = federated
                    .search_with_filter(&cx, "retry behavior", 2, Some(&filter), |_| None)
                    .await;
                assert_eq!(fast_calls.load(Ordering::SeqCst), 1);
                assert_eq!(quality_calls.load(Ordering::SeqCst), 1);
                assert_eq!(state.pins.load(Ordering::SeqCst), 1);
                assert_eq!(state.lookups.load(Ordering::SeqCst), 3);
                assert_eq!(state.initial_lookups.load(Ordering::SeqCst), 2);
                assert_eq!(state.pending_drops.load(Ordering::SeqCst), 1);
                if cancel_on_drop || cancel_on_recheck {
                    assert!(matches!(outcome, Err(SearchError::Cancelled { .. })));
                } else if min_indices == 2 {
                    assert!(matches!(
                        outcome,
                        Err(SearchError::FederatedInsufficientResponses {
                            required: 2,
                            received: 1,
                        })
                    ));
                } else {
                    let response = outcome.unwrap();
                    assert!(!response.coverage.is_complete());
                    assert!(response.coverage.failed.is_empty());
                    assert!(response.coverage.refinement_failed.is_empty());
                    assert!(
                        response
                            .hits
                            .iter()
                            .any(|hit| hit.result.doc_id == "healthy")
                    );
                    if revoke_initial {
                        assert_eq!(response.hits.len(), 1);
                        assert_eq!(response.coverage.answered, ["healthy"]);
                        assert_eq!(response.coverage.timed_out, ["late-metadata"]);
                        assert!(response.coverage.refinement_timed_out.is_empty());
                    } else {
                        assert_eq!(response.hits.len(), 2);
                        let initial = response
                            .hits
                            .iter()
                            .find(|hit| hit.result.doc_id == "initial")
                            .unwrap();
                        assert_eq!(
                            initial.result.metadata.as_deref().unwrap()["doc_type"],
                            "keep"
                        );
                        assert_eq!(response.coverage.answered.len(), 2);
                        assert!(response.coverage.timed_out.is_empty());
                        assert_eq!(response.coverage.refinement_timed_out, ["late-metadata"]);
                    }
                }
            });
        }
    }

    #[test]
    fn federated_filter_providers_do_no_work_before_noop_or_duplicate_refusal() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let (_directory, searcher) = build_searcher(&[("doc", &[1.0, 0.0])]);
            let duplicate = FederatedSearcher::new()
                .add_index("duplicate", Arc::clone(&searcher), 1.0)
                .add_index("duplicate", searcher, 1.0);
            for (query, limit) in [("", 10), ("query", 0), ("query", 1)] {
                let result = duplicate
                    .search_with_index_filter(
                        &cx,
                        query,
                        limit,
                        |_| panic!("no-op and invalid requests cannot resolve filters"),
                        |_, _| panic!("no-op and invalid requests cannot read text"),
                    )
                    .await;
                if query.is_empty() || limit == 0 {
                    let response = result.unwrap();
                    assert!(response.hits.is_empty());
                    assert!(response.coverage.queried.is_empty());
                } else {
                    assert!(matches!(
                        result,
                        Err(SearchError::InvalidConfig { field, .. })
                            if field == "federated.indices"
                    ));
                }
            }
            let empty = FederatedSearcher::new()
                .search_with_index_filter(
                    &cx,
                    "query",
                    1,
                    |_| panic!("an empty federation cannot resolve filters"),
                    |_, _| panic!("an empty federation cannot read text"),
                )
                .await
                .unwrap();
            assert!(empty.hits.is_empty());
            assert!(empty.coverage.queried.is_empty());
        });
    }

    #[test]
    fn cancelled_federated_admission_refuses_noops_and_skips_callbacks() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let (_directory, searcher) = build_searcher(&[("doc", &[1.0, 0.0])]);
            let with_shard = FederatedSearcher::new().add_index("primary", searcher, 1.0);
            let without_shards = FederatedSearcher::new();
            cx.set_cancel_requested(true);

            for (federated, query, limit) in [
                (&without_shards, "query", 1),
                (&with_shard, "", 10),
                (&with_shard, "query", 0),
                (&with_shard, "query", 1),
            ] {
                let error = federated
                    .search_with_index_filter(
                        &cx,
                        query,
                        limit,
                        |_| panic!("cancelled admission resolved a filter"),
                        |_, _| panic!("cancelled admission read text"),
                    )
                    .await
                    .expect_err("cancelled federation must refuse the request");
                assert!(matches!(error, SearchError::Cancelled { .. }), "{error}");
            }
        });
    }

    #[test]
    fn cancellation_during_federated_filter_admission_stops_dispatch() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let (_directory, searcher) = build_searcher(&[("doc", &[1.0, 0.0])]);
            let federated = FederatedSearcher::new()
                .add_index("first", Arc::clone(&searcher), 1.0)
                .add_index("second", searcher, 1.0);
            let filter_calls = AtomicU64::new(0);
            let error = federated
                .search_with_index_filter(
                    &cx,
                    "query",
                    1,
                    |name| {
                        assert_eq!(name, "first", "later shards must not resolve filters");
                        filter_calls.fetch_add(1, Ordering::Relaxed);
                        cx.set_cancel_requested(true);
                        None
                    },
                    |_, _| panic!("cancelled admission read text"),
                )
                .await
                .expect_err("cancellation from filter selection must stop the request");
            assert!(matches!(error, SearchError::Cancelled { .. }), "{error}");
            assert_eq!(filter_calls.load(Ordering::Relaxed), 1);
        });
    }

    #[test]
    fn federated_quality_only_uses_independent_candidates_without_fast_inference() {
        use crate::searcher::SearchExecutionMode;
        use frankensearch_core::filter::IncludeDocIdsFilter;

        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let fast_calls = Arc::new(AtomicU64::new(0));
            let quality_calls = Arc::new(AtomicU64::new(0));
            let quality: Arc<dyn Embedder> = Arc::new(StubEmbedder::new("stub-quality", 3));
            let (_directory, searcher) = build_counted_quality_searcher(
                &[
                    ("fast-winner", &[1.0, 0.0], &[0.1, 0.9, 0.0]),
                    ("quality-winner", &[], &[1.0, 0.0, 0.0]),
                    ("filtered-quality-winner", &[0.1, 0.9], &[0.9, 0.1, 0.0]),
                ],
                Some(quality),
                Arc::clone(&fast_calls),
                Arc::clone(&quality_calls),
            );
            let federated = FederatedSearcher::new()
                .with_config(FederatedConfig {
                    candidate_pool_factor: 1,
                    ..FederatedConfig::default()
                })
                .add_index("primary", searcher, 1.0);
            let query = "find related retry behavior";
            let shared = federated
                .search_quality_only(&cx, query, 1, |_| None)
                .await
                .unwrap();
            let indexed = federated
                .search_quality_only_with_index_text(&cx, query, 1, |name, _| {
                    assert_eq!(name, "primary");
                    None
                })
                .await
                .unwrap();
            assert!(shared.coverage.is_complete());
            assert_eq!(shared.hits.len(), 1);
            assert_eq!(shared.hits[0].result.doc_id, "quality-winner");
            assert_eq!(shared.hits[0].result.source, ScoreSource::SemanticQuality);
            assert!(shared.hits[0].result.fast_score.is_none());
            assert!(shared.hits[0].result.quality_score.is_some());
            assert_same_federated_hits(&indexed.hits, &shared.hits);

            let filter = IncludeDocIdsFilter::new(["filtered-quality-winner"]);
            let filtered = federated
                .search_quality_only_with_filter(&cx, query, 1, Some(&filter), |doc_id| {
                    assert_eq!(doc_id, "filtered-quality-winner");
                    None
                })
                .await
                .unwrap();
            let filter_calls = AtomicU64::new(0);
            let indexed_filtered = federated
                .search_quality_only_with_index_filter(
                    &cx,
                    query,
                    1,
                    |name| {
                        assert_eq!(name, "primary");
                        filter_calls.fetch_add(1, Ordering::Relaxed);
                        Some(&filter as &dyn frankensearch_core::filter::SearchFilter)
                    },
                    |name, doc_id| {
                        assert_eq!(name, "primary");
                        assert_eq!(doc_id, "filtered-quality-winner");
                        None
                    },
                )
                .await
                .unwrap();
            assert!(filtered.coverage.is_complete());
            assert_eq!(filtered.hits.len(), 1);
            assert_eq!(filtered.hits[0].result.doc_id, "filtered-quality-winner");
            assert_same_federated_hits(&indexed_filtered.hits, &filtered.hits);
            assert_eq!(filter_calls.load(Ordering::Relaxed), 1);
            assert_eq!(fast_calls.load(Ordering::SeqCst), 0);
            let previous_quality_calls = quality_calls.load(Ordering::SeqCst);
            assert!(previous_quality_calls > 0);

            let fast = federated
                .search_with_mode(
                    &cx,
                    query,
                    1,
                    SearchExecutionMode::FastOnly,
                    |_| None,
                    |_, _| None,
                )
                .await
                .unwrap();
            assert!(fast.coverage.is_complete());
            assert_eq!(fast.hits.len(), 1);
            assert_eq!(fast.hits[0].result.doc_id, "fast-winner");
            assert!(fast.hits[0].result.fast_score.is_some());
            assert!(fast.hits[0].result.quality_score.is_none());
            assert!(fast_calls.load(Ordering::SeqCst) > 0);
            assert_eq!(quality_calls.load(Ordering::SeqCst), previous_quality_calls);
        });
    }

    #[test]
    fn federated_quality_only_admits_empty_requests_without_inference() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let fast_calls = Arc::new(AtomicU64::new(0));
            let quality_calls = Arc::new(AtomicU64::new(0));
            let quality: Arc<dyn Embedder> = Arc::new(StubEmbedder::new("stub-quality", 2));
            let (_healthy_directory, healthy) = build_counted_quality_searcher(
                &[("quality-hit", &[0.1, 0.9], &[1.0, 0.0])],
                Some(quality),
                Arc::clone(&fast_calls),
                Arc::clone(&quality_calls),
            );
            let healthy_federation = FederatedSearcher::new().add_index("primary", healthy, 1.0);
            let filter_calls = AtomicU64::new(0);
            for (query, limit) in [("", 1), ("find related retry behavior", 0)] {
                let response = healthy_federation
                    .search_quality_only_with_index_filter(
                        &cx,
                        query,
                        limit,
                        |name| {
                            assert_eq!(name, "primary");
                            filter_calls.fetch_add(1, Ordering::Relaxed);
                            None
                        },
                        |_, _| panic!("empty admitted requests cannot hydrate documents"),
                    )
                    .await
                    .unwrap();
                assert!(response.hits.is_empty());
                assert_eq!(response.coverage.queried, vec!["primary"]);
                assert_eq!(response.coverage.answered, vec!["primary"]);
                assert!(response.coverage.is_complete());
            }
            assert_eq!(filter_calls.load(Ordering::Relaxed), 2);

            let (_unconfigured_directory, unconfigured) = build_counted_quality_searcher(
                &[("fast-leak", &[1.0, 0.0], &[1.0, 0.0])],
                None,
                Arc::clone(&fast_calls),
                Arc::clone(&quality_calls),
            );
            let quality: Arc<dyn Embedder> = Arc::new(StubEmbedder::new("stub-quality", 2));
            let (_missing_directory, missing) = build_counted_quality_searcher(
                &[("fast-leak", &[1.0, 0.0], &[])],
                Some(quality),
                Arc::clone(&fast_calls),
                Arc::clone(&quality_calls),
            );
            for (name, unavailable) in [
                ("missing-provider", unconfigured),
                ("missing-index", missing),
            ] {
                let federated = FederatedSearcher::new().add_index(name, unavailable, 1.0);
                for (query, limit) in [
                    ("", 1),
                    ("find related retry behavior", 0),
                    ("find related retry behavior", 1),
                ] {
                    let error = federated
                        .search_quality_only(&cx, query, limit, |_| {
                            panic!("unavailable quality cannot read document text")
                        })
                        .await
                        .unwrap_err();
                    if name == "missing-provider" {
                        assert!(matches!(error, SearchError::EmbedderUnavailable { .. }));
                    } else {
                        assert!(matches!(
                            error,
                            SearchError::InvalidConfig { field, value, .. }
                                if field == "search_activation.quality" && value == "absent"
                        ));
                    }
                }
            }
            assert_eq!(fast_calls.load(Ordering::SeqCst), 0);
            assert_eq!(quality_calls.load(Ordering::SeqCst), 0);
        });
    }

    #[test]
    fn federated_quality_only_reports_missing_quality_without_fast_fallback() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let fast_calls = Arc::new(AtomicU64::new(0));
            let quality_calls = Arc::new(AtomicU64::new(0));
            let (_unconfigured_directory, unconfigured) = build_counted_quality_searcher(
                &[("fast-leak", &[1.0, 0.0], &[1.0, 0.0])],
                None,
                Arc::clone(&fast_calls),
                Arc::clone(&quality_calls),
            );
            let quality: Arc<dyn Embedder> = Arc::new(StubEmbedder::new("stub-quality", 2));
            let (_healthy_directory, healthy) = build_counted_quality_searcher(
                &[("quality-hit", &[0.1, 0.9], &[1.0, 0.0])],
                Some(quality),
                Arc::clone(&fast_calls),
                Arc::clone(&quality_calls),
            );
            for required in [1, 2] {
                let result = FederatedSearcher::new()
                    .with_config(FederatedConfig {
                        min_indices: required,
                        ..FederatedConfig::default()
                    })
                    .add_index("healthy", Arc::clone(&healthy), 1.0)
                    .add_index("unavailable", Arc::clone(&unconfigured), 1.0)
                    .search_quality_only(&cx, "find related retry behavior", 10, |_| None)
                    .await;
                if required == 1 {
                    let response = result.unwrap();
                    assert_eq!(response.hits.len(), 1);
                    assert_eq!(response.hits[0].result.doc_id, "quality-hit");
                    assert_eq!(response.hits[0].result.source, ScoreSource::SemanticQuality);
                    assert!(response.hits[0].result.fast_score.is_none());
                    assert!(response.hits[0].result.quality_score.is_some());
                    assert_eq!(response.coverage.answered, vec!["healthy"]);
                    assert_eq!(response.coverage.failed.len(), 1);
                    assert_eq!(response.coverage.failed[0].index, "unavailable");
                    assert!(!response.coverage.is_complete());
                } else {
                    assert!(matches!(
                        result,
                        Err(SearchError::FederatedInsufficientResponses {
                            required: 2,
                            received: 1,
                        })
                    ));
                }
            }
            assert_eq!(fast_calls.load(Ordering::SeqCst), 0);
        });
    }

    #[test]
    fn federated_quality_timeout_never_falls_back_to_fast_results() {
        for cancel_on_drop in [false, true] {
            asupersync::test_utils::run_test_with_cx(move |cx| async move {
                let fast_calls = Arc::new(AtomicU64::new(0));
                let quality_calls = Arc::new(AtomicU64::new(0));
                let pending_quality = Arc::new(PendingEmbedder {
                    cancel_on_drop,
                    ..PendingEmbedder::new("pending-quality", 2)
                });
                let quality: Arc<dyn Embedder> = pending_quality.clone();
                let (_pending_directory, pending) = build_counted_quality_searcher(
                    &[("fast-leak", &[1.0, 0.0], &[1.0, 0.0])],
                    Some(quality),
                    Arc::clone(&fast_calls),
                    Arc::clone(&quality_calls),
                );
                let quality: Arc<dyn Embedder> = Arc::new(StubEmbedder::new("stub-quality", 2));
                let (_healthy_directory, healthy) = build_counted_quality_searcher(
                    &[("quality-hit", &[0.1, 0.9], &[1.0, 0.0])],
                    Some(quality),
                    Arc::clone(&fast_calls),
                    Arc::clone(&quality_calls),
                );
                let result = FederatedSearcher::new()
                    .with_config(FederatedConfig {
                        per_index_timeout_ms: 1_000,
                        ..FederatedConfig::default()
                    })
                    .add_index("pending", pending, 1.0)
                    .add_index("healthy", healthy, 1.0)
                    .search_quality_only(&cx, "find related retry behavior", 10, |_| None)
                    .await;
                assert_eq!(pending_quality.started.load(Ordering::SeqCst), 1);
                assert_eq!(pending_quality.dropped.load(Ordering::SeqCst), 1);
                assert_eq!(fast_calls.load(Ordering::SeqCst), 0);
                if cancel_on_drop {
                    assert!(matches!(result, Err(SearchError::Cancelled { .. })));
                } else {
                    let response = result.unwrap();
                    assert_eq!(response.hits.len(), 1);
                    assert_eq!(response.hits[0].result.doc_id, "quality-hit");
                    assert_eq!(response.hits[0].result.source, ScoreSource::SemanticQuality);
                    assert_eq!(response.coverage.answered, vec!["healthy"]);
                    assert_eq!(response.coverage.timed_out, vec!["pending"]);
                    assert!(response.coverage.refinement_timed_out.is_empty());
                    assert!(!response.coverage.is_complete());
                }
            });
        }
    }

    #[test]
    fn indexed_text_noop_queries_do_not_access_stores() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let (_index_dir, index) = build_searcher(&[("doc", &[1.0, 0.0])]);
            let federated = FederatedSearcher::new().add_index("primary", index, 1.0);
            for (query, limit) in [("", 10), ("query -dropme", 0)] {
                let response = federated
                    .search_with_index_text(&cx, query, limit, |_, _| {
                        panic!("no-op queries must not read document stores")
                    })
                    .await
                    .unwrap();
                assert!(response.hits.is_empty());
                assert!(response.coverage.queried.is_empty());
            }
        });
    }
}
