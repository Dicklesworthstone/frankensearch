//! Typed, owner-retaining access to the in-tree native HNSW engine.
//!
//! This is an opt-in retained-owner retrieval arm, not a replacement for the
//! default two-tier searcher or a composite-generation publisher. Both build
//! and load require already-admitted FSVI v2 bytes. Every query joins the
//! retained artifact's space, producer and input fingerprints before graph
//! traversal, including zero-result requests.
//!
//! Graph kernels are synchronous and belong on the caller's blocking/CPU lane.
//! Builders and pool query APIs place that work on a caller-owned pool and wait
//! for the actual closure and its captures to retire before delivery. Graph
//! construction and traversal observe both caller cancellation and abandonment
//! of their own job through checkpoints. Dropped requests retain region ownership
//! until their blocking work retires.
//! Synchronous loading and structural admission are bracketed by checkpoints.
//! No runtime, pool, fallback embedder or detached publication worker is created
//! here.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use asupersync::runtime::JoinError;
use asupersync::runtime::blocking_pool::BlockingPoolHandle;

use frankensearch_core::generation::EmbeddingIdentityBundleV1;
use frankensearch_core::{BoundQueryEmbedding, with_cancellation};
use frankensearch_index::native_hnsw::{
    HnswParams, NativeHnswGenerationReceiptV2, ValidatedNativeHnsw,
};
use frankensearch_index::{
    FsviV2Witness, Quantization, ValidatedFsviBytes, dot_product_f16_bytes_f32,
    dot_product_f32_bytes_f32, dot_product_f32_f32,
};

use crate::{Cx, Embedder, SearchError, SearchResult, VectorHit};

/// Build identity-bound native generations directly from source documents.
pub mod builder;

mod fallback;
#[cfg(feature = "quill")]
mod generation;
mod hybrid;
#[cfg(feature = "quill")]
mod publication;
#[cfg(feature = "quill")]
mod quill;
#[cfg(feature = "quill")]
mod receipt;
mod shards;

#[cfg(test)]
mod scoring_tests;

#[cfg(feature = "quill")]
pub use generation::{
    NativeGenerationKeywordReader, NativeGenerationPreview,
    NativeGenerationQualityCompletionSource, NativeGenerationSnapshot, NativeGenerationSource,
    NativeGenerationTopology, NativeGenerationVectorSource, NativeLexicalRerankWindow,
    NativeSourceSnippet, NativeSourceWindow, NativeSourceWindowResult,
};
#[cfg(feature = "quill")]
pub use publication::{
    NativeGenerationPublication, NativeGenerationRollback, NativePublicationError,
    NativePublishedGeneration, NativeRecoveredGeneration, publish_native_generation,
    publish_prepared_native_generation, recover_native_generation, rollback_native_generation,
};
#[cfg(feature = "quill")]
pub use quill::NativeQuillSnapshot;
#[cfg(feature = "quill")]
pub use receipt::{NativeGenerationReceipt, NativeGenerationSavedAttempt};

use fallback::NativeBackend;
pub use fallback::{NativeExactReason, NativeRetrievalMode};
pub use hybrid::{
    NativePhaseCandidates, NativeProgressiveSearch, NativeSearchPhase,
    NativeShardedProgressiveSearch, NativeShardedResult, NativeShardedSearchPhase,
};
pub use shards::{NativeShardHit, NativeShardRow, NativeShardSet};

/// A native ANN retrieval arm bound to one immutable, admitted vector owner.
///
/// Fields are private: callers cannot pair another owner's document lookup or
/// score vector with this graph. Owned output hits retain the exact physical
/// row identifiers of the admitted source. Query scores are recomputed from
/// that source at its declared precision, rather than recovered by subtracting
/// the rounded graph distance from one.
#[derive(Debug)]
pub struct NativeAnnIndex {
    owner: Arc<ValidatedFsviBytes>,
    graph: NativeBackend,
    default_ef_search: usize,
}

impl NativeAnnIndex {
    /// Build the native graph over the supplied admitted owner.
    ///
    /// Tombstones remain routing nodes, but cannot become returned hits.
    /// The owner is retained without copying its vector slab.
    ///
    /// # Errors
    ///
    /// Propagates cancellation, invalid construction parameters and graph
    /// construction/structural-admission failures. No alternate graph or vector
    /// source is substituted after a failure.
    pub fn build(
        cx: &Cx,
        owner: Arc<ValidatedFsviBytes>,
        params: HnswParams,
        seed: u64,
    ) -> SearchResult<Self> {
        checkpoint(cx, "native_ann.build")?;
        let graph = ValidatedNativeHnsw::build(cx, Arc::clone(&owner), params, seed)?;
        checkpoint(cx, "native_ann.build_complete")?;
        Ok(Self {
            owner,
            graph: NativeBackend::Ann(Box::new(graph)),
            default_ef_search: params.ef_search,
        })
    }

    /// Reuse this graph in a newer admitted generation when every existing
    /// document retains its exact vector and live/tombstone state.
    ///
    /// New documents are inserted into a private successor graph. Physical row
    /// reordering is resolved by document identity; the predecessor's graph and
    /// owner remain unchanged and searchable. The complete embedding, input,
    /// producer and storage contracts must agree, as must the graph parameters
    /// and construction seed. No source pathname is reopened.
    ///
    /// Returns `None` when the backend, construction policy or source changes
    /// require a full graph build. This is an eligibility decision, not an error
    /// fallback: cancellation and structural errors propagate to the caller.
    /// The returned graph must still be saved and selected as part of a complete
    /// successor generation by the caller's normal publication protocol.
    ///
    /// # Errors
    /// Refuses a non-newer ANN generation and propagates cancellation, owner
    /// validation, graph insertion and structural-admission failures.
    pub fn try_reuse_for_owner(
        &self,
        cx: &Cx,
        owner: Arc<ValidatedFsviBytes>,
        params: HnswParams,
        seed: u64,
    ) -> SearchResult<Option<Self>> {
        checkpoint(cx, "native_ann.update_graph")?;
        let candidate = params.validate().and_then(|()| match &self.graph {
            NativeBackend::Ann(graph) if graph.matches_build_policy(params, seed) => {
                graph.try_reuse_for_owner(cx, Arc::clone(&owner))
            }
            NativeBackend::Ann(_) | NativeBackend::Exact(_) => Ok(None),
        });
        checkpoint(cx, "native_ann.update_graph_complete")?;
        Ok(candidate?.map(|graph| Self {
            owner,
            graph: NativeBackend::Ann(Box::new(graph)),
            default_ef_search: params.ef_search,
        }))
    }

    /// Reopen a graph only when its receipt matches this exact admitted owner.
    ///
    /// A missing, corrupt or stale receipt is an error, never an implicit
    /// rebuild. This keeps generation drift visible to the caller's recovery
    /// policy rather than silently switching retrieval state.
    ///
    /// # Errors
    ///
    /// Propagates cancellation and native graph/receipt admission or I/O errors.
    pub fn load(cx: &Cx, owner: Arc<ValidatedFsviBytes>, graph_path: &Path) -> SearchResult<Self> {
        checkpoint(cx, "native_ann.load")?;
        let (graph, receipt) = ValidatedNativeHnsw::load(Arc::clone(&owner), graph_path)?;
        let default_ef_search = usize::try_from(receipt.params.ef_search).map_err(|_| {
            invalid(
                "ef_search",
                "out-of-range",
                "persisted search width does not fit usize",
            )
        })?;
        checkpoint(cx, "native_ann.load_complete")?;
        Ok(Self {
            owner,
            graph: NativeBackend::Ann(Box::new(graph)),
            default_ef_search,
        })
    }

    /// Save this graph and its exact-owner receipt to a generation-specific path.
    ///
    /// The native writer's two atomic renames are NOT a composite transaction.
    /// The caller must serialize writes and select the generation only after
    /// both files are sealed. Cancellation is checked before starting, not
    /// after committing files, so successful publication is not misreported as
    /// an unperformed cancelled operation.
    ///
    /// # Errors
    ///
    /// Propagates cancellation before writing, path validation, and graph or
    /// receipt persistence errors. A partial pair is rejected on subsequent load.
    /// Exact-only handles return a typed error without starting any writes.
    pub fn save(&self, cx: &Cx, graph_path: &Path) -> SearchResult<NativeHnswGenerationReceiptV2> {
        checkpoint(cx, "native_ann.save")?;
        match &self.graph {
            NativeBackend::Ann(graph) => graph.save(graph_path),
            NativeBackend::Exact(_) => Err(invalid(
                "save",
                "exact-only",
                "exact retrieval has no graph to save; build a native graph explicitly",
            )),
        }
    }

    /// Embed text for this exact retained retrieval arm, with no fallback.
    ///
    /// Before inference the configured provider must declare a native f32
    /// output of the correct width for this owner. On completion both its
    /// current contract and the response must match that original admission.
    /// No raw embedding is exposed.
    ///
    /// This split API lets callers run inference asynchronously and dispatch
    /// [`Self::search`] separately on their own blocking/CPU lane.
    ///
    /// # Errors
    ///
    /// Propagates identity refusal, provider failure, invalid bound output and
    /// cancellation. A cancelled provider is never retried through another model.
    pub async fn embed_query(
        &self,
        cx: &Cx,
        embedder: &dyn Embedder,
        text: &str,
    ) -> SearchResult<BoundQueryEmbedding> {
        checkpoint(cx, "native_ann.before_embedding")?;
        let expected = self.admit_embedder(cx, embedder)?;
        let response =
            frankensearch_core::with_cancellation(cx, "native_ann.after_embedding", async {
                embedder.embed_bound(cx, text).await
            })
            .await;
        checkpoint(cx, "native_ann.after_embedding")?;
        if let Err(error @ SearchError::Cancelled { .. }) = response {
            return Err(error);
        }
        // A custom bound method can return a previously admitted stamp after
        // switching models. Check the provider independently, including on an
        // ordinary inference error that a caller might otherwise retry.
        let current = embedder.identity();
        checkpoint(cx, "native_ann.after_embedding")?;
        if let Err(error @ SearchError::Cancelled { .. }) = current {
            return Err(error);
        }
        let dimension = embedder.dimension();
        checkpoint(cx, "native_ann.after_embedding")?;
        if !current.is_ok_and(|actual| actual == expected)
            || usize::try_from(expected.space.dimension).ok() != Some(dimension)
        {
            return Err(SearchError::UnverifiableRemoteSpace {
                producer: "native_ann.query".to_owned(),
                reason: "query producer changed during native inference".to_owned(),
            });
        }
        let bound = response?;
        // The owner joins space, producer, and input; its on-disk storage
        // intentionally differs. The two query-side representations must match.
        if &bound.identity != expected {
            self.admit_identity(&bound.identity)?;
            return Err(SearchError::InvalidConfig {
                field: "query_embedding.native_ann.storage".to_owned(),
                value: "bound_response".to_owned(),
                reason: "query response storage differs from the admitted provider".to_owned(),
            });
        }
        BoundQueryEmbedding::new(bound.values, bound.identity)
    }

    /// Execute a text query through the caller's embedder and this native graph.
    ///
    /// Only inference may suspend. Graph traversal/rescoring is synchronous on
    /// the calling executor; use [`Self::embed_query`] plus [`Self::search`] to
    /// place large-graph retrieval on a separate caller-owned blocking lane.
    /// Zero-k and all-tombstone requests still validate the configured identity
    /// but do not start unnecessary inference.
    ///
    /// # Errors
    ///
    /// Combines the error surfaces of [`Self::embed_query`] and [`Self::search`].
    pub async fn search_text(
        &self,
        cx: &Cx,
        embedder: &dyn Embedder,
        text: &str,
        k: usize,
        ef: Option<usize>,
    ) -> SearchResult<Vec<VectorHit>> {
        self.search_text_filtered(cx, embedder, text, k, ef, |_| true)
            .await
    }

    /// Execute text retrieval with the same expanding filter policy as
    /// [`Self::search_filtered`]. The predicate is not invoked before the actual
    /// embedding's identity has been admitted, or on provider cancellation.
    ///
    /// # Errors
    ///
    /// Combines [`Self::embed_query`] and [`Self::search_filtered`] errors.
    pub async fn search_text_filtered<F>(
        &self,
        cx: &Cx,
        embedder: &dyn Embedder,
        text: &str,
        k: usize,
        ef: Option<usize>,
        accept: F,
    ) -> SearchResult<Vec<VectorHit>>
    where
        F: Fn(&str) -> bool + Send,
    {
        checkpoint(cx, "native_ann.search_text")?;
        self.admit_embedder(cx, embedder)?;
        if k == 0 || self.live_count() == 0 {
            return Ok(Vec::new());
        }
        let query = self.embed_query(cx, embedder, text).await?;
        self.search_filtered(cx, &query, k, ef, accept)
    }

    /// Retrieve up to `k` live hits from a query bound to the artifact's producer.
    ///
    /// `ef` controls the candidate pool as well as the graph beam. Candidates
    /// are rescored against the retained owner and sorted by score descending,
    /// then document id. A full-physical-row beam examines every live row;
    /// smaller beams remain approximate and make no certified recall claim.
    /// An explicitly selected exact backend ignores `ef` and scans every live
    /// row. Inspect [`Self::retrieval_mode`] to distinguish the execution modes.
    ///
    /// # Errors
    ///
    /// Returns cancellation, query identity/dimension errors, non-finite score
    /// errors, or the native engine's traversal and row-resolution errors.
    pub fn search(
        &self,
        cx: &Cx,
        query: &BoundQueryEmbedding,
        k: usize,
        ef: Option<usize>,
    ) -> SearchResult<Vec<VectorHit>> {
        self.search_filtered(cx, query, k, ef, |_| true)
    }

    /// Retrieve live hits accepted by a stable document predicate.
    ///
    /// Rejected documents and tombstones can still route graph traversal, but
    /// never cross the result boundary. When filtering underfills the result,
    /// candidate and beam widths grow to the physical-row bound. Thus filtering
    /// cannot silently truncate the first ANN window when more eligible hits
    /// exist. With fewer than `k` eligible rows, the final result is shorter.
    /// The predicate must return the same answer for a document throughout this
    /// call; widening may evaluate it again. An admitted all-zero query has no
    /// retrieval signal and returns no candidates without invoking the predicate.
    ///
    /// # Errors
    ///
    /// Has the same error surface as [`Self::search`]. Predicate panics are not
    /// intercepted. No filtered, partial result is returned on cancellation.
    pub fn search_filtered<F>(
        &self,
        cx: &Cx,
        query: &BoundQueryEmbedding,
        k: usize,
        ef: Option<usize>,
        accept: F,
    ) -> SearchResult<Vec<VectorHit>>
    where
        F: Fn(&str) -> bool,
    {
        checkpoint(cx, "native_ann.search")?;
        self.admit_identity(query.identity())?;
        if query.vector().len() != self.owner.dimension() {
            return Err(SearchError::DimensionMismatch {
                expected: self.owner.dimension(),
                found: query.vector().len(),
            });
        }
        // Admission and cancellation still apply to zero-signal queries. Do
        // not turn their tied dot products into semantic or hash-control ranks,
        // and do not use a norm threshold that would discard tiny valid queries.
        if query.vector().iter().all(|&value| value == 0.0) {
            return Ok(Vec::new());
        }
        let target = k.min(self.owner.live_count());
        if target == 0 {
            return Ok(Vec::new());
        }
        let NativeBackend::Ann(graph) = &self.graph else {
            return self.search_exact_filtered(cx, query, target, &accept);
        };
        let physical_rows = self.owner.record_count();
        let mut width = ef
            .unwrap_or(self.default_ef_search)
            .max(target)
            .min(physical_rows);
        // A full-width ANN request has exact-search semantics but the graph API
        // must materialize up to one candidate per physical row before this
        // caller can truncate to k. Scan the already-retained owner instead:
        // the exact path keeps only k winners and preserves score/tie bits.
        if width == physical_rows {
            return self.search_exact_filtered(cx, query, target, &accept);
        }
        loop {
            checkpoint(cx, "native_ann.search_window")?;
            let candidates = graph.search(cx, query.vector(), width, Some(width))?;
            checkpoint(cx, "native_ann.search_candidates")?;
            let mut hits = Vec::with_capacity(candidates.len());
            for candidate in candidates {
                checkpoint(cx, "native_ann.rescore")?;
                if !accept(candidate.doc_id()) {
                    continue;
                }
                let index = candidate.physical_row();
                let row = usize::try_from(index).map_err(|_| {
                    invalid(
                        "physical_row",
                        "out-of-range",
                        "source row does not fit usize",
                    )
                })?;
                let score = self.score_retained_row(row, query.vector())?;
                if !score.is_finite() {
                    return Err(invalid(
                        "score",
                        "non-finite",
                        "retained-owner dot product must be finite",
                    ));
                }
                hits.push(VectorHit {
                    index,
                    score,
                    doc_id: candidate.doc_id().into(),
                });
            }
            hits.sort_unstable_by(VectorHit::cmp_rank);
            if hits.len() >= target {
                hits.truncate(target);
                checkpoint(cx, "native_ann.search_complete")?;
                return Ok(hits);
            }
            // Do not allocate a corpus-width graph result merely to prove a
            // filtered underfill. The final widening step has exact semantics
            // and can use the same bounded-k retained-owner scan.
            let next_width = width.saturating_mul(2).max(width + 1).min(physical_rows);
            if next_width == physical_rows {
                return self.search_exact_filtered(cx, query, target, &accept);
            }
            width = next_width;
        }
    }

    /// Physical rows, including routing tombstones.
    #[must_use]
    pub fn len(&self) -> usize {
        self.owner.record_count()
    }

    /// Whether there are no physical rows.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.owner.record_count() == 0
    }

    /// Searchable live rows, excluding tombstones.
    #[must_use]
    pub fn live_count(&self) -> usize {
        self.owner.live_count()
    }

    /// Witness for the exact immutable owner retained by this retrieval arm.
    #[must_use]
    pub fn owner_witness(&self) -> &FsviV2Witness {
        self.owner.witness()
    }

    /// Score the original stored row without changing the historical f32
    /// accumulation order. Both exact scans and ANN rescoring use this path.
    ///
    /// F32 rows need no decoded allocation. The byte kernel matches the slice
    /// kernel through its complete eight-lane chunks, but its scalar tail uses
    /// `mul_add`: evaluate that tail here with the original separate mul/add.
    /// F16's byte kernel groups leftover eight-lane chunks differently as well.
    /// Only complete 32-lane groups can use it without changing score bits;
    /// other F16 dimensions retain the original decode-and-score path.
    fn score_retained_row(&self, physical: usize, query: &[f32]) -> SearchResult<f32> {
        if query.len() != self.owner.dimension() {
            return Err(SearchError::DimensionMismatch {
                expected: self.owner.dimension(),
                found: query.len(),
            });
        }
        let row = self.owner.row(physical)?;
        match self.owner.quantization() {
            Quantization::F32 => {
                let prefix = query.len() - query.len() % 8;
                // Admission proves this immutable row has dimension * 4 bytes.
                let (chunks, tail) = row.vector_bytes().split_at(prefix * 4);
                let mut score = dot_product_f32_bytes_f32(chunks, &query[..prefix])?;
                for (&bytes, &value) in tail.as_chunks::<4>().0.iter().zip(&query[prefix..]) {
                    let stored = f32::from_le_bytes(bytes);
                    score += stored * value;
                }
                Ok(score)
            }
            Quantization::F16 if query.len().is_multiple_of(32) => {
                dot_product_f16_bytes_f32(row.vector_bytes(), query)
            }
            Quantization::F16 => {
                let values = self.owner.vector_at_f32(physical)?;
                dot_product_f32_f32(&values, query)
            }
        }
    }

    fn admit_embedder<'a>(
        &self,
        cx: &Cx,
        embedder: &'a dyn Embedder,
    ) -> SearchResult<&'a EmbeddingIdentityBundleV1> {
        let declared = embedder.identity();
        checkpoint(cx, "native_ann.provider_admission")?;
        let identity = declared?;
        let dimension = embedder.dimension();
        checkpoint(cx, "native_ann.provider_admission")?;
        frankensearch_core::traits::validate_embedder_identity(identity, dimension)?;
        self.match_owner_identity(identity)?;
        Ok(identity)
    }

    fn admit_identity(&self, identity: &EmbeddingIdentityBundleV1) -> SearchResult<()> {
        identity.validate()?;
        self.match_owner_identity(identity)
    }

    fn match_owner_identity(&self, identity: &EmbeddingIdentityBundleV1) -> SearchResult<()> {
        let expected = self.owner.identity_v2();
        for (field, actual, fingerprint) in [
            (
                "space_identity",
                identity.space.fingerprint(),
                expected.space_fingerprint,
            ),
            (
                "producer_conformance",
                identity.producer.fingerprint(),
                expected.producer_fingerprint,
            ),
            (
                "input_identity",
                identity.input.fingerprint(),
                expected.input_fingerprint,
            ),
        ] {
            if actual != lower_hex(&fingerprint) {
                return Err(SearchError::InvalidConfig {
                    field: format!("query_embedding.native_ann.{field}"),
                    value: actual,
                    reason: "query identity does not match the retained admitted FSVI owner; \
                             same dimensions or copied producer certificates do not authorize \
                             cross-generation vector-space substitution"
                        .to_owned(),
                });
            }
        }
        Ok(())
    }
}

fn checkpoint(cx: &Cx, phase: &str) -> SearchResult<()> {
    if cx.checkpoint().is_err() || cx.is_cancel_requested() {
        return Err(SearchError::Cancelled {
            phase: phase.to_owned(),
            reason: cx.cancel_reason().map_or_else(
                || "native ANN checkpoint interrupted".to_owned(),
                |reason| reason.to_string(),
            ),
        });
    }
    Ok(())
}

// Build and query jobs share the same ownership and cancellation protocol.
// Keeping their labels separate preserves useful failure provenance without
// allowing either path to acquire a different pool-admission policy.
#[derive(Clone, Copy)]
struct NativeWorker {
    kind: &'static str,
    subsystem: &'static str,
    admission: &'static str,
    request: &'static str,
    child: &'static str,
    delivery: &'static str,
}

impl NativeWorker {
    const QUERY: Self = Self {
        kind: "query",
        subsystem: "native_ann.query_worker",
        admission: "native_ann.query_worker.admission",
        request: "native_ann.query_worker.request",
        child: "native_ann.query_worker.child",
        delivery: "native_ann.query_worker.delivery",
    };
    const BUILD: Self = Self {
        kind: "build",
        subsystem: "native_ann.build_worker",
        admission: "native_ann.build_worker.admission",
        request: "native_ann.build_worker.request",
        child: "native_ann.build_worker.child",
        delivery: "native_ann.build_worker.delivery",
    };

    fn error(self, reason: impl Into<Box<dyn std::error::Error + Send + Sync>>) -> SearchError {
        SearchError::SubsystemError {
            subsystem: self.subsystem,
            source: reason.into(),
        }
    }

    fn cancelled(self) -> SearchError {
        SearchError::Cancelled {
            phase: self.subsystem.to_owned(),
            reason: format!("native {} work was abandoned or cancelled", self.kind),
        }
    }

    fn require_pool(self, cx: &Cx, pool: &BlockingPoolHandle) -> SearchResult<()> {
        checkpoint(cx, self.admission)?;
        if pool.is_shutdown() {
            return Err(self.error(format!("the caller-owned {} pool is shut down", self.kind)));
        }
        Ok(())
    }

    fn checkpoint(self, cx: &Cx, child: &Cx, abandoned: &AtomicBool) -> SearchResult<()> {
        checkpoint(cx, self.request)?;
        checkpoint(child, self.child)?;
        if abandoned.load(Ordering::Acquire) {
            return Err(self.cancelled());
        }
        Ok(())
    }

    async fn run<T, F>(self, cx: &Cx, pool: BlockingPoolHandle, work: F) -> SearchResult<T>
    where
        T: Send + 'static,
        F: FnOnce(&Cx) -> SearchResult<T> + Send + 'static,
    {
        self.require_pool(cx, &pool)?;
        let awaiting = AwaitingNativeWorker(Arc::new(AtomicBool::new(false)));
        let abandoned = Arc::clone(&awaiting.0);
        let request = cx.clone();
        let worker_cx = cx.clone().with_blocking_pool_handle(Some(pool.clone()));
        let mut worker = worker_cx
            .spawn_blocking_drained(move |child: Cx| {
                self.checkpoint(&request, &child, &abandoned)?;
                // Drained dispatch never falls back to the executor. Keep the
                // required lane explicit at the native-work boundary.
                if Cx::is_active() {
                    return Err(self.error(format!(
                        "native {} work cannot run on the async executor",
                        self.kind
                    )));
                }
                // Dropping the handle aborts this child while the runtime keeps
                // ownership until actual work retires. Native kernels observe
                // that child during traversal, not only at result delivery.
                let result = work(&child);
                self.checkpoint(&request, &child, &abandoned)?;
                result
            })
            .map_err(|error| self.error(error))?;
        // A direct caller cancellation must also abort the child. Drained joins
        // remain uninterruptible while running kernels finish their current
        // stage and stop at their checkpoints.
        let result = with_cancellation(cx, self.delivery, async { Ok(worker.join().await) }).await;
        let result = match result {
            Ok(result) => result,
            Err(error) => {
                // Cancellation can win before the inner join is first polled.
                // Explicit abort fences queued work; joining then waits for
                // real closure/capture retirement, not just its async wrapper.
                worker.abort();
                let _ = worker.join().await;
                checkpoint(cx, self.delivery)?;
                return Err(error);
            }
        };
        // Caller cancellation wins over ready work AND worker failure. Workers
        // never own result-delivery callbacks or a live generation selection.
        checkpoint(cx, self.delivery)?;
        let result = result.map_err(|error| match error {
            JoinError::Cancelled(_) if pool.is_shutdown() => self.error(format!(
                "the caller-owned {} pool shut down during admission",
                self.kind
            )),
            JoinError::Cancelled(_) => self.cancelled(),
            _ => self.error(format!("native {} worker did not complete", self.kind)),
        })?;
        drop(awaiting);
        result
    }
}

// A queued closure can outlive its join future. Do not start expensive native
// work when its receiver was dropped. This never cancels unrelated pool users.
struct AwaitingNativeWorker(Arc<AtomicBool>);

impl Drop for AwaitingNativeWorker {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

fn invalid(field: &str, value: &str, reason: &str) -> SearchError {
    SearchError::InvalidConfig {
        field: format!("native_ann.{field}"),
        value: value.to_owned(),
        reason: reason.to_owned(),
    }
}

fn lower_hex(bytes: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut output = String::with_capacity(64);
    for &byte in bytes {
        output.push(char::from(HEX[usize::from(byte >> 4)]));
        output.push(char::from(HEX[usize::from(byte & 15)]));
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;
    use frankensearch_core::generation::{ArtifactGenerationIdentityV1, QuantizationFormat};
    use frankensearch_core::traits::{IdentityBoundEmbedding, ModelCategory, SearchFuture};
    use frankensearch_index::{FsviV2IdentityBinding, VectorIndex};
    use std::future::{Future, poll_fn};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::task::{Context, Poll, Waker};
    use std::time::{Duration, Instant};

    #[derive(Clone, Copy)]
    enum Reply {
        Correct,
        ForeignSpace,
        ForeignProducer,
        WrongDimension,
        ForeignStorage,
        Failed,
        Cancelled,
        CancelWithZero,
        Pending,
    }

    struct ProbeEmbedder {
        identity: EmbeddingIdentityBundleV1,
        after_inference: Option<EmbeddingIdentityBundleV1>,
        reported_dimension: usize,
        reply: Reply,
        calls: AtomicUsize,
    }

    impl ProbeEmbedder {
        fn new(reply: Reply) -> Self {
            Self {
                identity: identity(),
                after_inference: None,
                reported_dimension: 4,
                reply,
                calls: AtomicUsize::new(0),
            }
        }
    }

    impl Embedder for ProbeEmbedder {
        fn embed<'a>(&'a self, _cx: &'a Cx, text: &'a str) -> SearchFuture<'a, Vec<f32>> {
            Box::pin(async move {
                Ok(if text == "zero" {
                    vec![0.0, -0.0, 0.0, -0.0]
                } else if text == "vertical" {
                    vec![0.0, 1.0, 0.0, 0.0]
                } else {
                    vec![1.0, 0.0, 0.0, 0.0]
                })
            })
        }

        fn embed_bound<'a>(
            &'a self,
            cx: &'a Cx,
            text: &'a str,
        ) -> SearchFuture<'a, IdentityBoundEmbedding> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Box::pin(async move {
                let mut identity = self.identity.clone();
                let mut values = self.embed(cx, text).await?;
                match self.reply {
                    Reply::Correct => {}
                    Reply::ForeignSpace => {
                        identity = EmbeddingIdentityBundleV1::explicit_test_model("foreign", 4);
                    }
                    Reply::ForeignProducer => {
                        identity.producer.backend = "substituted-backend".to_owned();
                    }
                    Reply::ForeignStorage => {
                        "in-memory-alternate".clone_into(&mut identity.storage.format);
                    }
                    Reply::WrongDimension => {
                        let _ = values.pop();
                    }
                    Reply::Failed => {
                        return Err(SearchError::EmbedderUnavailable {
                            model: self.id().to_owned(),
                            reason: "test provider unavailable".to_owned(),
                        });
                    }
                    Reply::Cancelled => {
                        return Err(SearchError::Cancelled {
                            phase: "test.provider".to_owned(),
                            reason: "provider cancelled".to_owned(),
                        });
                    }
                    Reply::CancelWithZero => {
                        values.fill(0.0);
                        cx.set_cancel_requested(true);
                    }
                    Reply::Pending => return std::future::pending().await,
                }
                Ok(IdentityBoundEmbedding { values, identity })
            })
        }

        fn identity(&self) -> SearchResult<&EmbeddingIdentityBundleV1> {
            if self.calls.load(Ordering::SeqCst) > 0
                && let Some(changed) = &self.after_inference
            {
                return Ok(changed);
            }
            Ok(&self.identity)
        }

        fn id(&self) -> &'static str {
            "native-ann-test-provider"
        }

        fn model_name(&self) -> &str {
            self.id()
        }

        fn dimension(&self) -> usize {
            self.reported_dimension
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

    fn identity() -> EmbeddingIdentityBundleV1 {
        EmbeddingIdentityBundleV1::explicit_test_model("native-ann-facade", 4)
    }

    fn query(values: [f32; 4]) -> BoundQueryEmbedding {
        BoundQueryEmbedding::new(values.to_vec(), identity()).expect("bound query")
    }

    fn owner(
        rows: &[(&str, [f32; 4], bool)],
        generation: u64,
        format: QuantizationFormat,
    ) -> Arc<ValidatedFsviBytes> {
        let dir = tempfile::tempdir().expect("owner directory");
        let path = dir.path().join("owner.fsvi");
        let mut bundle = identity();
        bundle.storage.format = "fsvi-v2".to_owned();
        bundle.storage.quantization = format;
        bundle.storage.endianness = "little-endian".to_owned();
        let binding = FsviV2IdentityBinding::new(
            ArtifactGenerationIdentityV1::new(generation, [0x41; 16]).unwrap(),
            bundle.freeze().unwrap(),
        )
        .unwrap();
        let mut writer = VectorIndex::create_v2(&path, binding.clone()).unwrap();
        for &(doc_id, vector, live) in rows {
            if live {
                writer.write_record(doc_id, &vector).unwrap();
            } else {
                writer.write_tombstone_record(doc_id, &vector).unwrap();
            }
        }
        writer.finish().unwrap();
        let bytes: Arc<[u8]> = std::fs::read(path).unwrap().into();
        Arc::new(ValidatedFsviBytes::from_arc(bytes, &binding).unwrap())
    }

    fn rows() -> Vec<(&'static str, [f32; 4], bool)> {
        vec![
            ("dead", [1.0, 0.0, 0.0, 0.0], false),
            ("alpha", [0.9, 0.1, 0.0, 0.0], true),
            ("beta", [0.7, 0.3, 0.0, 0.0], true),
            ("gamma", [0.4, 0.6, 0.0, 0.0], true),
            ("delta", [0.0, 1.0, 0.0, 0.0], true),
        ]
    }

    #[test]
    fn worker_admission_preserves_the_runtime_spawn_error_without_running_work() {
        asupersync::test_utils::run_test_with_cx(|detached| async move {
            let pool = asupersync::runtime::blocking_pool::BlockingPool::new(0, 1);
            for worker in [NativeWorker::QUERY, NativeWorker::BUILD] {
                let calls = Arc::new(AtomicUsize::new(0));
                let observed = Arc::clone(&calls);
                // Deliberately retain the helper's detached context: a pool
                // handle alone must not grant authority to spawn runtime work.
                let error = worker
                    .run(&detached, pool.handle(), move |_| {
                        observed.fetch_add(1, Ordering::SeqCst);
                        Ok(())
                    })
                    .await
                    .unwrap_err();
                match error {
                    SearchError::SubsystemError { subsystem, source } => {
                        assert_eq!(subsystem, worker.subsystem);
                        assert_eq!(
                            source.downcast_ref::<asupersync::runtime::SpawnError>(),
                            Some(&asupersync::runtime::SpawnError::RuntimeUnavailable),
                            "retain the actual admission error: {source}"
                        );
                    }
                    other => panic!("unexpected admission error: {other:?}"),
                }
                assert_eq!(calls.load(Ordering::SeqCst), 0);
            }
        });
    }

    #[test]
    fn worker_cancellation_waits_for_actual_work_and_capture_retirement() {
        struct Retired(Arc<AtomicBool>);
        impl Drop for Retired {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }

        let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
            .blocking_threads(0, 1)
            .build()
            .unwrap();
        let inspector =
            runtime.task_inspector(asupersync::observability::TaskInspectorConfig::default());
        for worker in [NativeWorker::QUERY, NativeWorker::BUILD] {
            for fail in [false, true] {
                let cx = runtime.request_cx_with_budget(asupersync::types::Budget::INFINITE);
                let started = Arc::new(AtomicBool::new(false));
                let retired = Arc::new(AtomicBool::new(false));
                let (release_tx, release_rx) = std::sync::mpsc::channel();
                runtime.block_on(async {
                    let before: Vec<_> = inspector
                        .list_active_tasks()
                        .into_iter()
                        .map(|task| task.id)
                        .collect();
                    let entered = Arc::clone(&started);
                    let retirement = Retired(Arc::clone(&retired));
                    let mut pending =
                        Box::pin(
                            worker.run(&cx, runtime.blocking_handle().unwrap(), move |_| {
                                let _retirement = retirement;
                                assert!(!Cx::is_active());
                                entered.store(true, Ordering::Release);
                                release_rx.recv_timeout(Duration::from_secs(5)).unwrap();
                                if fail {
                                    Err(worker.error("deliberate native work failure"))
                                } else {
                                    Ok(17)
                                }
                            }),
                        );
                    let deadline = Instant::now() + Duration::from_secs(2);
                    poll_fn(|task| {
                        assert!(pending.as_mut().poll(task).is_pending());
                        if started.load(Ordering::Acquire) {
                            Poll::Ready(())
                        } else {
                            assert!(Instant::now() < deadline, "native worker did not start");
                            task.waker().wake_by_ref();
                            Poll::Pending
                        }
                    })
                    .await;
                    let admitted: Vec<_> = inspector
                        .list_active_tasks()
                        .into_iter()
                        .filter(|task| !before.contains(&task.id))
                        .collect();
                    assert_eq!(admitted.len(), 1, "one region-owned native worker");
                    let admitted = &admitted[0];
                    cx.cancel_fast(asupersync::CancelKind::User);
                    let deadline = Instant::now() + Duration::from_secs(2);
                    poll_fn(|task| {
                        assert!(
                            pending.as_mut().poll(task).is_pending(),
                            "cancellation must wait for native work and captures"
                        );
                        let current = inspector
                            .inspect_task(admitted.id)
                            .expect("the paused worker must remain owned by its region");
                        assert!(
                            !current.is_terminal(),
                            "the blocking closure is still active"
                        );
                        if current.poll_count > admitted.poll_count {
                            // A first Pending poll alone also passes with soft
                            // dispatch before its wrapper processes cancellation.
                            // This exact worker has now been dispatched again.
                            Poll::Ready(())
                        } else {
                            assert!(Instant::now() < deadline, "cancellation was not dispatched");
                            task.waker().wake_by_ref();
                            Poll::Pending
                        }
                    })
                    .await;
                    assert!(!retired.load(Ordering::Acquire));
                    release_tx.send(()).unwrap();
                    assert!(matches!(pending.await, Err(SearchError::Cancelled { .. })));
                    assert!(retired.load(Ordering::Acquire));
                });
            }
        }
        assert!(runtime.shutdown_timeout(Duration::from_secs(5)));
    }

    #[test]
    fn worker_pool_shutdown_during_admission_never_runs_native_work() {
        let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
            .build()
            .unwrap();
        for worker in [NativeWorker::QUERY, NativeWorker::BUILD] {
            let pool = asupersync::runtime::blocking_pool::BlockingPool::new(0, 1);
            let cx = runtime.request_cx_with_budget(asupersync::types::Budget::INFINITE);
            let calls = Arc::new(AtomicUsize::new(0));
            runtime.block_on(async {
                let observed = Arc::clone(&calls);
                let mut pending = Box::pin(worker.run(&cx, pool.handle(), move |_| {
                    observed.fetch_add(1, Ordering::SeqCst);
                    Ok(())
                }));
                // Accept the runtime child without yielding to its first poll.
                // Shutdown therefore races the subsequent pool admission.
                poll_fn(|task| {
                    assert!(pending.as_mut().poll(task).is_pending());
                    Poll::Ready(())
                })
                .await;
                pool.shutdown();
                let error = pending.await.unwrap_err();
                match error {
                    SearchError::SubsystemError { subsystem, source } => {
                        assert_eq!(subsystem, worker.subsystem);
                        assert!(source.to_string().contains("shut down during admission"));
                    }
                    other => panic!("unexpected shutdown admission error: {other:?}"),
                }
            });
            assert_eq!(calls.load(Ordering::SeqCst), 0);
            assert!(pool.shutdown_and_wait(Duration::from_secs(2)));
        }
    }

    #[test]
    fn facade_full_beam_matches_exact_owner_for_both_storage_formats() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            for format in [QuantizationFormat::F16, QuantizationFormat::F32] {
                let owner = owner(&rows(), 1, format);
                let index =
                    NativeAnnIndex::build(&cx, Arc::clone(&owner), HnswParams::default(), 7)
                        .expect("native graph");
                let query = query([1.0, 0.0, 0.0, 0.0]);
                let mut exact = owner
                    .search_top_k(query.vector(), owner.live_count(), None)
                    .unwrap();
                exact.sort_unstable_by(VectorHit::cmp_rank);
                let hits = index
                    .search(&cx, &query, usize::MAX, Some(owner.record_count()))
                    .unwrap();
                assert_eq!(hits, exact);
                assert_eq!(index.len(), 5);
                assert_eq!(index.live_count(), 4);
                assert!(!index.is_empty());
                assert!(hits.iter().all(|hit| hit.doc_id != "dead"));
                assert_eq!(index.owner_witness(), owner.witness());
            }
        });
    }

    #[test]
    fn repeated_embeddings_build_reopen_and_find_live_rows_at_high_tombstone_density() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let ids: Vec<_> = (0..96).map(|row| format!("duplicate-{row:04}")).collect();
            for format in [QuantizationFormat::F16, QuantizationFormat::F32] {
                for live_stride in [1, 2, 10] {
                    let rows: Vec<_> = ids
                        .iter()
                        .enumerate()
                        .map(|(row, id)| {
                            (id.as_str(), [1.0, 0.0, 0.0, 0.0], row % live_stride == 0)
                        })
                        .collect();
                    let owner = owner(&rows, 1, format);
                    let index =
                        NativeAnnIndex::build(&cx, Arc::clone(&owner), HnswParams::default(), 42)
                            .expect(
                                "valid repeated embeddings must build a connected native graph",
                            );
                    let query = query([1.0, 0.0, 0.0, 0.0]);
                    let mut exact = owner
                        .search_top_k(query.vector(), owner.live_count(), None)
                        .expect("exact owner oracle");
                    exact.sort_unstable_by(VectorHit::cmp_rank);
                    assert_eq!(
                        index
                            .search(&cx, &query, usize::MAX, Some(1))
                            .expect("tombstones must remain traversable"),
                        exact,
                    );

                    let dir = tempfile::tempdir().expect("native persistence directory");
                    let path = dir.path().join("duplicates.fshnsw");
                    index.save(&cx, &path).expect("save repeated-vector graph");
                    drop(index);
                    let reopened = NativeAnnIndex::load(&cx, Arc::clone(&owner), &path)
                        .expect("reopen the exact repeated-vector owner");
                    assert_eq!(reopened.owner_witness(), owner.witness());
                    assert_eq!(
                        reopened
                            .search(&cx, &query, usize::MAX, Some(1))
                            .expect("reopened tombstone search"),
                        exact,
                    );
                    let selected = exact.last().expect("a live row remains");
                    assert_eq!(
                        reopened
                            .search_filtered(&cx, &query, 1, Some(1), |id| {
                                id == selected.doc_id
                            })
                            .expect("filter expansion must reach the requested live row"),
                        vec![selected.clone()],
                    );
                }
            }
        });
    }

    #[test]
    fn filtered_search_expands_past_rejected_nearest_neighbors() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let owner = owner(&rows(), 1, QuantizationFormat::F32);
            let index = NativeAnnIndex::build(&cx, owner, HnswParams::default(), 7).unwrap();
            let query = query([1.0, 0.0, 0.0, 0.0]);
            let hits = index
                .search_filtered(&cx, &query, 2, Some(1), |id| {
                    matches!(id, "gamma" | "delta")
                })
                .unwrap();
            assert_eq!(
                hits.iter()
                    .map(|hit| hit.doc_id.as_str())
                    .collect::<Vec<_>>(),
                ["gamma", "delta"]
            );
            let one = index
                .search_filtered(&cx, &query, usize::MAX, Some(1), |id| id == "delta")
                .unwrap();
            assert_eq!(one.len(), 1);
            assert_eq!(one[0].doc_id, "delta");
            assert!(
                index
                    .search_filtered(&cx, &query, 2, Some(1), |_| false)
                    .unwrap()
                    .is_empty()
            );
        });
    }

    #[test]
    fn query_identity_is_checked_even_before_empty_and_zero_k_paths() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            for rows in [rows(), Vec::new()] {
                let owner = owner(&rows, 1, QuantizationFormat::F32);
                let index = NativeAnnIndex::build(&cx, owner, HnswParams::default(), 7).unwrap();
                for values in [vec![1.0, 0.0, 0.0, 0.0], vec![0.0; 4]] {
                    let foreign = BoundQueryEmbedding::new(
                        values,
                        EmbeddingIdentityBundleV1::explicit_test_model("wrong-model", 4),
                    )
                    .unwrap();
                    for k in [0, 1] {
                        let error = index.search(&cx, &foreign, k, None).unwrap_err();
                        assert!(matches!(error, SearchError::InvalidConfig { ref field, .. }
                            if field == "query_embedding.native_ann.space_identity"));
                    }
                }
                assert!(
                    index
                        .search(&cx, &query([1.0, 0.0, 0.0, 0.0]), 0, None)
                        .unwrap()
                        .is_empty()
                );
            }
        });
    }

    #[test]
    fn zero_signal_skips_exact_and_ann_but_preserves_tiny_queries_and_real_ties() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            for format in [QuantizationFormat::F16, QuantizationFormat::F32] {
                let owner = owner(&rows(), 1, format);
                for ann in [false, true] {
                    let index = if ann {
                        NativeAnnIndex::build(&cx, Arc::clone(&owner), HnswParams::default(), 7)
                            .unwrap()
                    } else {
                        NativeAnnIndex::exact(&cx, Arc::clone(&owner)).unwrap()
                    };
                    let filters = AtomicUsize::new(0);
                    for values in [[0.0; 4], [-0.0, 0.0, -0.0, 0.0]] {
                        for k in [0, 1, 3] {
                            for ef in [Some(1), Some(usize::MAX)] {
                                let hits = index
                                    .search_filtered(&cx, &query(values), k, ef, |_| {
                                        filters.fetch_add(1, Ordering::SeqCst);
                                        true
                                    })
                                    .unwrap();
                                assert!(hits.is_empty(), "{format:?}/{ann}/{k}/{ef:?}");
                            }
                        }
                    }
                    assert_eq!(filters.load(Ordering::SeqCst), 0);

                    // Squaring these coordinates underflows in f32, but the
                    // actual query and its retained-row scores are nonzero.
                    let tiny = index
                        .search(&cx, &query([1e-30, 0.0, 0.0, 0.0]), 2, Some(usize::MAX))
                        .unwrap();
                    assert_eq!(tiny.len(), 2);
                    assert_eq!(tiny[0].doc_id, "alpha");
                    assert!(tiny.iter().all(|hit| hit.score > 0.0));

                    // A nonzero query may legitimately be orthogonal to all
                    // rows. Equal zero scores are not a zero query.
                    let tied = index
                        .search(&cx, &query([0.0, 0.0, 1.0, 0.0]), 2, Some(2))
                        .unwrap();
                    assert_eq!(tied.len(), 2);
                    assert!(tied.iter().all(|hit| hit.score == 0.0));

                    let cancelled = Cx::for_testing();
                    cancelled.set_cancel_requested(true);
                    assert!(matches!(
                        index.search(&cancelled, &query([0.0; 4]), 1, None),
                        Err(SearchError::Cancelled { .. })
                    ));
                }
            }
        });
    }

    #[test]
    fn zero_bound_response_still_requires_actual_identity_and_cancellation_admission() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let owner = owner(&rows(), 1, QuantizationFormat::F32);
            for ann in [false, true] {
                let index = if ann {
                    NativeAnnIndex::build(&cx, Arc::clone(&owner), HnswParams::default(), 7)
                        .unwrap()
                } else {
                    NativeAnnIndex::exact(&cx, Arc::clone(&owner)).unwrap()
                };
                for reply in [
                    Reply::Correct,
                    Reply::ForeignSpace,
                    Reply::ForeignProducer,
                    Reply::WrongDimension,
                    Reply::CancelWithZero,
                ] {
                    let request = Cx::for_testing();
                    let provider = ProbeEmbedder::new(reply);
                    let filters = AtomicUsize::new(0);
                    let result = index
                        .search_text_filtered(&request, &provider, "zero", 2, None, |_| {
                            filters.fetch_add(1, Ordering::SeqCst);
                            true
                        })
                        .await;
                    match reply {
                        Reply::Correct => assert!(result.unwrap().is_empty()),
                        Reply::ForeignSpace => assert!(matches!(result,
                            Err(SearchError::InvalidConfig { field, .. })
                            if field == "query_embedding.native_ann.space_identity")),
                        Reply::ForeignProducer => assert!(matches!(result,
                            Err(SearchError::InvalidConfig { field, .. })
                            if field == "query_embedding.native_ann.producer_conformance")),
                        Reply::WrongDimension => assert!(matches!(
                            result,
                            Err(SearchError::DimensionMismatch {
                                expected: 4,
                                found: 3
                            })
                        )),
                        Reply::CancelWithZero => assert!(matches!(result,
                            Err(SearchError::Cancelled { phase, .. })
                            if phase == "native_ann.after_embedding")),
                        Reply::Cancelled
                        | Reply::Pending
                        | Reply::ForeignStorage
                        | Reply::Failed => {
                            unreachable!()
                        }
                    }
                    assert_eq!(provider.calls.load(Ordering::SeqCst), 1);
                    assert_eq!(filters.load(Ordering::SeqCst), 0);
                }
            }
        });
    }

    #[test]
    fn copied_certificate_does_not_admit_a_foreign_producer() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let owner = owner(&rows(), 1, QuantizationFormat::F32);
            let index = NativeAnnIndex::build(&cx, owner, HnswParams::default(), 7).unwrap();
            let mut foreign = identity();
            foreign.producer.backend = "foreign-backend".to_owned();
            foreign.validate().unwrap();
            assert_eq!(
                foreign.producer.golden_vectors,
                identity().producer.golden_vectors
            );
            let query = BoundQueryEmbedding::new(vec![1.0, 0.0, 0.0, 0.0], foreign).unwrap();
            let error = index.search(&cx, &query, 0, None).unwrap_err();
            assert!(matches!(error, SearchError::InvalidConfig { ref field, .. }
                if field == "query_embedding.native_ann.producer_conformance"));
        });
    }

    #[test]
    fn scores_are_not_recovered_from_rounded_distance() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let rows = [
                ("tiny-one", [1e-9, 1.0, 0.0, 0.0], true),
                ("tiny-two", [2e-9, 1.0, 0.0, 0.0], true),
            ];
            assert_eq!((1.0_f32 - 1e-9).to_bits(), (1.0_f32 - 2e-9).to_bits());
            let owner = owner(&rows, 1, QuantizationFormat::F32);
            let index = NativeAnnIndex::build(&cx, owner, HnswParams::default(), 7).unwrap();
            let hits = index
                .search(&cx, &query([1.0, 0.0, 0.0, 0.0]), 1, Some(2))
                .unwrap();
            assert_eq!(hits[0].doc_id, "tiny-two");
            assert_eq!(hits[0].score.to_bits(), 2e-9_f32.to_bits());
        });
    }

    #[test]
    fn receipt_round_trip_retains_source_and_rejects_an_identical_successor() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().canonicalize().unwrap().join("native.fshnsw");
            let owner = owner(&rows(), 1, QuantizationFormat::F32);
            let weak = Arc::downgrade(&owner);
            let index =
                NativeAnnIndex::build(&cx, Arc::clone(&owner), HnswParams::default(), 7).unwrap();
            let receipt = index.save(&cx, &path).unwrap();
            assert_eq!(receipt.fsvi_physical_row_count, 5);
            let loaded = NativeAnnIndex::load(&cx, Arc::clone(&owner), &path).unwrap();
            let query = query([1.0, 0.0, 0.0, 0.0]);
            assert_eq!(
                index.search(&cx, &query, 4, None).unwrap(),
                loaded.search(&cx, &query, 4, None).unwrap()
            );
            let successor = self::owner(&rows(), 2, QuantizationFormat::F32);
            assert!(matches!(
                NativeAnnIndex::load(&cx, successor, &path),
                Err(SearchError::IndexCorrupted { .. })
            ));
            drop(index);
            drop(owner);
            drop(dir);
            assert!(weak.upgrade().is_some());
            assert_eq!(
                loaded.search(&cx, &query, 1, None).unwrap()[0].doc_id,
                "alpha"
            );
            drop(loaded);
            assert!(weak.upgrade().is_none());
        });
    }

    #[test]
    fn all_tombstoned_owner_has_no_searchable_results() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let owner = owner(
                &[("dead", [1.0, 0.0, 0.0, 0.0], false)],
                1,
                QuantizationFormat::F32,
            );
            let index = NativeAnnIndex::build(&cx, owner, HnswParams::default(), 7).unwrap();
            assert_eq!(index.len(), 1);
            assert_eq!(index.live_count(), 0);
            assert!(
                index
                    .search(&cx, &query([1.0, 0.0, 0.0, 0.0]), 4, None)
                    .unwrap()
                    .is_empty()
            );
        });
    }

    #[test]
    fn invalid_parameters_do_not_produce_a_retrieval_handle() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let owner = owner(&rows(), 1, QuantizationFormat::F32);
            let params = HnswParams {
                ef_search: 0,
                ..HnswParams::default()
            };
            assert!(matches!(
                NativeAnnIndex::build(&cx, owner, params, 7),
                Err(SearchError::InvalidConfig { .. })
            ));
        });
    }

    #[test]
    fn text_search_uses_the_bound_provider_output_and_native_retrieval() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let owner = owner(&rows(), 1, QuantizationFormat::F32);
            let index = NativeAnnIndex::build(&cx, owner, HnswParams::default(), 7).unwrap();
            let embedder = ProbeEmbedder::new(Reply::Correct);
            for (text, expected) in [("horizontal", "alpha"), ("vertical", "delta")] {
                let hits = index
                    .search_text(&cx, &embedder, text, 1, None)
                    .await
                    .unwrap();
                assert_eq!(hits[0].doc_id, expected);
                let bound = index.embed_query(&cx, &embedder, text).await.unwrap();
                assert_eq!(hits, index.search(&cx, &bound, 1, None).unwrap());
            }
            assert_eq!(embedder.calls.load(Ordering::SeqCst), 4);
        });
    }

    #[test]
    fn advertised_foreign_identity_refuses_before_any_inference() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let owner = owner(&rows(), 1, QuantizationFormat::F32);
            let index = NativeAnnIndex::build(&cx, owner, HnswParams::default(), 7).unwrap();
            let mut embedder = ProbeEmbedder::new(Reply::Correct);
            embedder.identity = EmbeddingIdentityBundleV1::explicit_test_model("foreign", 4);
            for k in [0, 1] {
                let error = index
                    .search_text(&cx, &embedder, "horizontal", k, None)
                    .await
                    .unwrap_err();
                assert!(matches!(error, SearchError::InvalidConfig { ref field, .. }
                    if field == "query_embedding.native_ann.space_identity"));
            }
            assert_eq!(embedder.calls.load(Ordering::SeqCst), 0);
        });
    }

    #[test]
    fn declared_width_and_representation_are_checked_before_inference_or_empty_success() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let owner = owner(&rows(), 1, QuantizationFormat::F16);
            let index = NativeAnnIndex::build(&cx, owner, HnswParams::default(), 7).unwrap();
            let mut wrong_width = ProbeEmbedder::new(Reply::Correct);
            wrong_width.reported_dimension = 3;
            let mut on_disk = ProbeEmbedder::new(Reply::Correct);
            "fsvi-v2".clone_into(&mut on_disk.identity.storage.format);
            for provider in [&wrong_width, &on_disk] {
                for k in [0, 1] {
                    assert!(matches!(
                        index.search_text(&cx, provider, "query", k, None).await,
                        Err(SearchError::InvalidConfig { .. })
                    ));
                }
                assert_eq!(provider.calls.load(Ordering::SeqCst), 0);
            }
        });
    }

    #[test]
    fn native_query_refuses_an_old_response_when_the_provider_changes_during_inference() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let owner = owner(&rows(), 1, QuantizationFormat::F32);
            let index = NativeAnnIndex::build(&cx, owner, HnswParams::default(), 7).unwrap();
            for reply in [Reply::Correct, Reply::Failed, Reply::Cancelled] {
                let mut provider = ProbeEmbedder::new(reply);
                let mut changed = provider.identity.clone();
                "new-backend".clone_into(&mut changed.producer.backend);
                provider.after_inference = Some(changed);
                let error = index
                    .search_text_filtered(&cx, &provider, "horizontal", 1, None, |_| {
                        panic!("no filter or search may see the old response")
                    })
                    .await
                    .unwrap_err();
                if matches!(reply, Reply::Cancelled) {
                    assert!(matches!(error, SearchError::Cancelled { .. }));
                } else {
                    assert!(matches!(error, SearchError::UnverifiableRemoteSpace { .. }));
                }
                assert_eq!(provider.calls.load(Ordering::SeqCst), 1);
            }
        });
    }

    #[test]
    fn actual_foreign_response_cannot_rely_on_advertised_identity() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let owner = owner(&rows(), 1, QuantizationFormat::F32);
            let index = NativeAnnIndex::build(&cx, owner, HnswParams::default(), 7).unwrap();
            for (reply, expected_field) in [
                (
                    Reply::ForeignSpace,
                    "query_embedding.native_ann.space_identity",
                ),
                (
                    Reply::ForeignProducer,
                    "query_embedding.native_ann.producer_conformance",
                ),
                (Reply::ForeignStorage, "query_embedding.native_ann.storage"),
            ] {
                let embedder = ProbeEmbedder::new(reply);
                let filter_calls = AtomicUsize::new(0);
                let error = index
                    .search_text_filtered(&cx, &embedder, "horizontal", 1, None, |_| {
                        filter_calls.fetch_add(1, Ordering::SeqCst);
                        true
                    })
                    .await
                    .unwrap_err();
                assert!(matches!(error, SearchError::InvalidConfig { ref field, .. }
                    if field == expected_field));
                assert_eq!(embedder.calls.load(Ordering::SeqCst), 1);
                assert_eq!(filter_calls.load(Ordering::SeqCst), 0);
            }
        });
    }

    #[test]
    fn provider_cancellation_is_not_retried_or_converted_to_empty_success() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let owner = owner(&rows(), 1, QuantizationFormat::F32);
            let index = NativeAnnIndex::build(&cx, owner, HnswParams::default(), 7).unwrap();
            let embedder = ProbeEmbedder::new(Reply::Cancelled);
            let filter_calls = AtomicUsize::new(0);
            let error = index
                .search_text_filtered(&cx, &embedder, "horizontal", 1, None, |_| {
                    filter_calls.fetch_add(1, Ordering::SeqCst);
                    true
                })
                .await
                .unwrap_err();
            assert!(matches!(error, SearchError::Cancelled { ref phase, .. }
                if phase == "test.provider"));
            assert_eq!(embedder.calls.load(Ordering::SeqCst), 1);
            assert_eq!(filter_calls.load(Ordering::SeqCst), 0);
            assert_eq!(index.live_count(), 4);
        });
    }

    #[test]
    fn dropped_embedding_future_leaves_the_same_owner_searchable() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let owner = owner(&rows(), 1, QuantizationFormat::F32);
            let index =
                NativeAnnIndex::build(&cx, Arc::clone(&owner), HnswParams::default(), 7).unwrap();
            let embedder = ProbeEmbedder::new(Reply::Pending);
            let mut future = Box::pin(index.search_text(&cx, &embedder, "horizontal", 1, None));
            assert!(matches!(
                future
                    .as_mut()
                    .poll(&mut Context::from_waker(Waker::noop())),
                Poll::Pending
            ));
            drop(future);
            assert_eq!(embedder.calls.load(Ordering::SeqCst), 1);
            assert_eq!(index.owner_witness(), owner.witness());
            let ready = ProbeEmbedder::new(Reply::Correct);
            assert_eq!(
                index
                    .search_text(&cx, &ready, "horizontal", 1, None)
                    .await
                    .unwrap()[0]
                    .doc_id,
                "alpha"
            );
        });
    }

    #[test]
    fn text_filtering_expands_the_native_candidate_window() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let owner = owner(&rows(), 1, QuantizationFormat::F32);
            let index = NativeAnnIndex::build(&cx, owner, HnswParams::default(), 7).unwrap();
            let embedder = ProbeEmbedder::new(Reply::Correct);
            let hits = index
                .search_text_filtered(&cx, &embedder, "horizontal", 1, Some(1), |id| id == "delta")
                .await
                .unwrap();
            assert_eq!(hits.len(), 1);
            assert_eq!(hits[0].doc_id, "delta");
            assert_eq!(embedder.calls.load(Ordering::SeqCst), 1);
        });
    }

    #[test]
    fn no_result_text_requests_skip_inference_without_skipping_identity() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            for (rows, k) in [(rows(), 0), (Vec::new(), 1)] {
                let owner = owner(&rows, 1, QuantizationFormat::F32);
                let index = NativeAnnIndex::build(&cx, owner, HnswParams::default(), 7).unwrap();
                let embedder = ProbeEmbedder::new(Reply::Correct);
                assert!(
                    index
                        .search_text(&cx, &embedder, "horizontal", k, None)
                        .await
                        .unwrap()
                        .is_empty()
                );
                assert_eq!(embedder.calls.load(Ordering::SeqCst), 0);
                let mut foreign = ProbeEmbedder::new(Reply::Correct);
                foreign.identity.producer.backend = "foreign-backend".to_owned();
                assert!(
                    index
                        .search_text(&cx, &foreign, "horizontal", k, None)
                        .await
                        .is_err()
                );
                assert_eq!(foreign.calls.load(Ordering::SeqCst), 0);
            }
        });
    }

    #[test]
    fn malformed_bound_provider_output_is_rejected_before_graph_search() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let owner = owner(&rows(), 1, QuantizationFormat::F32);
            let index = NativeAnnIndex::build(&cx, owner, HnswParams::default(), 7).unwrap();
            let embedder = ProbeEmbedder::new(Reply::WrongDimension);
            let error = index
                .search_text(&cx, &embedder, "horizontal", 1, None)
                .await
                .unwrap_err();
            assert!(matches!(
                error,
                SearchError::DimensionMismatch {
                    expected: 4,
                    found: 3
                }
            ));
            assert_eq!(embedder.calls.load(Ordering::SeqCst), 1);
        });
    }
}
