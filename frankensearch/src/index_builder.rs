//! Convenience API for building frankensearch indexes in a single method chain.
//!
//! [`IndexBuilder`] handles all the complexity of coordinating embedders,
//! vector index writers, and optional lexical indexing behind a fluent API.
//!
//! # Example
//!
//! ```rust,ignore
//! use frankensearch::IndexBuilder;
//!
//! let stats = IndexBuilder::new("./my_index")
//!     .add_document("doc-1", "Hello world")
//!     .add_document("doc-2", "Distributed consensus algorithms")
//!     .build(&cx)
//!     .await?; // errors if auto-detect finds no semantic model
//!
//! println!("Indexed {} docs in {:.1}ms", stats.doc_count, stats.total_ms);
//! ```

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use asupersync::Cx;
#[cfg(any(feature = "native", feature = "rerank"))]
use asupersync::runtime::blocking_pool::BlockingPoolHandle;
use tracing::{instrument, warn};

use frankensearch_core::config::TwoTierConfig;
use frankensearch_core::error::{SearchError, SearchResult};
use frankensearch_core::generation::{EmbeddingIdentityBundleV1, QuantizationFormat};
use frankensearch_core::traits::LexicalRead;
use frankensearch_core::traits::{Embedder, MetricsExporter};
use frankensearch_core::types::{EmbeddingMetrics, IndexMetrics, IndexableDocument};
#[cfg(all(feature = "durability", feature = "quill"))]
use frankensearch_durability::FileProtector;
#[cfg(feature = "durability")]
use frankensearch_durability::{DurabilityConfig, FsviProtector};
use frankensearch_embed::DetectOptions;
use frankensearch_embed::auto_detect::{EmbedderStack, TwoTierAvailability};
use frankensearch_fusion::{SyncTwoTierSearcher, TwoTierSearcher};
use frankensearch_index::{
    FsviV2IdentityBinding, TwoTierIndex, TwoTierIndexBuilder, TwoTierIndexPaths,
    VECTOR_INDEX_FALLBACK_FILENAME, VECTOR_INDEX_FAST_FILENAME, VECTOR_INDEX_QUALITY_FILENAME,
};
#[cfg(feature = "lexical-tantivy")]
use frankensearch_lexical::TantivyIndex;
#[cfg(feature = "quill")]
use frankensearch_quill::{
    BlueGreenEngine, LexicalLayout, QuillConfig, QuillIndex, RootBoundQuillSearchIndex,
    inspect_lexical_layout,
};

/// Per-arm byte accounting for a completed build (bd-8nqz.3).
///
/// Vector-only size reporting hid the lexical arm entirely; every arm that
/// wrote bytes must appear here so no aggregate can mask a missing arm.
#[derive(Debug, Clone, Copy, Default)]
pub struct IndexSizeBreakdown {
    /// Sum of all arms below.
    pub total: u64,
    /// Fast-tier FSVI bytes (dedicated or fallback filename).
    pub vector_fast: u64,
    /// Quality-tier FSVI bytes (0 when no quality index was built).
    pub vector_quality: u64,
    /// Recursive size of the lexical index directory (0 when absent).
    pub lexical: u64,
}

/// Receipt for the lexical indexing arm of a build (bd-8nqz.3).
///
/// Lexical admission is independent of embedding outcome: every valid source
/// document is attempted here even when its embeddings failed, so the
/// documents most in need of lexical fallback remain lexically searchable.
#[derive(Debug, Clone)]
pub struct LexicalArmReceipt {
    /// Active backend: `"quill"` or `"tantivy"`.
    pub backend: &'static str,
    /// Directory the lexical index was written to.
    pub path: PathBuf,
    /// Documents attempted (all valid source documents).
    pub attempted: usize,
    /// Documents successfully indexed.
    pub indexed: usize,
    /// Per-document lexical errors (`doc_id`, error message).
    pub errors: Vec<(String, String)>,
    /// Durable Quill manifest generation or Tantivy commit opstamp. Compare
    /// generations only within the same backend and index directory.
    pub generation: Option<u64>,
    /// Whether the lexical index was published (bulk seal / commit reached).
    pub published: bool,
}

/// Statistics from a completed index build.
#[derive(Debug, Clone)]
pub struct IndexBuildStats {
    /// Total valid source documents submitted to the build.
    pub source_count: usize,
    /// Number of documents successfully indexed into the fast vector tier.
    pub doc_count: usize,
    /// Number of documents whose source admission or fast embedding failed
    /// (absent from the vector tiers; still attempted by the lexical arm
    /// when enabled).
    pub error_count: usize,
    /// Per-document source-admission or fast-embedding errors
    /// (`doc_id`, error message).
    pub errors: Vec<(String, String)>,
    /// Documents successfully indexed into the quality vector tier.
    /// Zero when no quality embedder is configured.
    pub quality_indexed: usize,
    /// Per-document quality-embedding or record-admission errors
    /// (`doc_id`, error message).
    /// These documents remain in the fast tier (fast-only degradation).
    pub quality_errors: Vec<(String, String)>,
    /// Receipt for the lexical arm. `None` when lexical indexing is compiled
    /// out, no backend is selected, or no document reached lexical staging.
    pub lexical: Option<LexicalArmReceipt>,
    /// Per-arm byte accounting (replaces vector-only size reporting).
    pub size_bytes: IndexSizeBreakdown,
    /// Total build time in milliseconds.
    pub total_ms: f64,
    /// Time spent on embedding in milliseconds.
    pub embed_ms: f64,
    /// Time spent building the lexical arm in milliseconds (0 when skipped).
    pub lexical_ms: f64,
    /// Whether a quality-tier index was built.
    pub has_quality_index: bool,
    /// Embedder availability this generation was actually built with.
    ///
    /// The index is written with the vector identity of whatever embedder was
    /// resolved, so a [`TwoTierAvailability::HashOnly`] build produces a
    /// permanently non-semantic generation: installing a model afterwards
    /// cannot repair it, because the stored vectors are hashes. Callers that
    /// care about semantic quality must inspect this rather than assume the
    /// build was semantic — a degraded build otherwise succeeds silently and
    /// returns plausible-looking hits at query time (`bd-a6zt`).
    pub embedder_availability: TwoTierAvailability,
}

impl IndexBuildStats {
    /// Whether this generation was built with a degraded embedder stack.
    ///
    /// `true` means the index content itself is degraded, not merely the
    /// current process configuration.
    #[must_use]
    pub const fn is_degraded_generation(&self) -> bool {
        self.embedder_availability.is_degraded()
    }
}

/// Progress update during index building.
#[derive(Debug, Clone)]
pub struct IndexProgress {
    /// Documents processed so far.
    pub completed: usize,
    /// Total documents to process.
    pub total: usize,
    /// Current phase description.
    pub phase: &'static str,
}

/// Detect a semantic stack, preferring verified native F32 `MiniLM` quality.
///
/// Detection and eager model loading run on the caller's blocking pool.
/// Native artifacts live in `all-MiniLM-L6-v2-native` below the supplied model
/// root, or below the normal model cache when no root is supplied. Potion and
/// ONNX keep their standard sibling directories: their frozen artifact sets
/// must not be mixed into the native directory. If native loading fails, the
/// existing quality detector selects an available ONNX/remote model under
/// `options`. No model is downloaded by the native detector.
///
/// The returned stack keeps the selected backend's complete identity. Use that
/// same stack to build and search an index; selecting another backend does not
/// make an existing index compatible. This is load-time selection, not an
/// inference-time backend switch. The caller must drain the pool at shutdown.
///
/// # Errors
///
/// Returns policy, semantic-fast-model, cancellation, or worker errors. Missing
/// quality models retain the existing fast-only behavior.
#[cfg(any(feature = "native", feature = "rerank"))]
pub async fn detect_embedder_stack_with_pool(
    cx: &Cx,
    model_root: Option<&Path>,
    options: &DetectOptions,
    pool: BlockingPoolHandle,
) -> SearchResult<EmbedderStack> {
    build_checkpoint(cx, "embedder detection start")?;
    if pool.is_shutdown() {
        return Err(SearchError::EmbeddingFailed {
            model: "stack-detection".to_owned(),
            source: "cannot admit model loading worker: caller-owned blocking pool is shut down"
                .into(),
        });
    }
    let model_root = model_root.map(Path::to_path_buf);
    let options = *options;
    let request_cx = cx.clone();
    let worker_cx = cx.clone().with_blocking_pool_handle(Some(pool.clone()));
    let mut worker = worker_cx
        .spawn_blocking(move |child: Cx| -> SearchResult<EmbedderStack> {
            let checkpoint = |phase| {
                build_checkpoint(&request_cx, phase)?;
                build_checkpoint(&child, phase)
            };
            checkpoint("fast model detection")?;
            // Pool shutdown can race the check above. The runtime recovers a
            // rejected submission by executing it on its async wrapper task.
            // Refuse that fallback before any model discovery or file access.
            if Cx::is_active() {
                return Err(SearchError::EmbeddingFailed {
                    model: "stack-detection".to_owned(),
                    source: "blocking pool dispatch fell back to an async executor".into(),
                });
            }
            // Resolve caller policy before considering the local native model.
            // Detecting only fast avoids loading an ONNX session we would discard.
            let fast = EmbedderStack::auto_detect_fast_semantic_with_options(
                model_root.as_deref(),
                &options,
            );
            checkpoint("native model detection")?;
            let fast = fast?;
            let path = model_root
                .clone()
                .unwrap_or_else(frankensearch_embed::model_cache::resolve_cache_root)
                .join("all-MiniLM-L6-v2-native");
            if path.join("model.safetensors").is_file() {
                let native = frankensearch_rerank::NativeEmbedder::load_model(
                    &path,
                    frankensearch_rerank::NativeEmbeddingModel::AllMiniLmL6V2F32,
                );
                checkpoint("native model loaded")?;
                match native {
                    Ok(native) => {
                        let quality: Arc<dyn Embedder> =
                            Arc::new(native.with_blocking_pool(pool));
                        tracing::info!(
                            quality_embedder = quality.id(),
                            "selected verified native F32 quality model"
                        );
                        return Ok(EmbedderStack::from_parts(fast.fast_arc(), Some(quality)));
                    }
                    Err(error) => {
                        warn!(%error, "native quality model did not load; checking the existing quality backend");
                    }
                }
            }
            checkpoint("fallback quality detection")?;
            let quality = EmbedderStack::auto_detect_quality_with_options(
                model_root.as_deref(),
                &options,
            );
            checkpoint("fallback quality loaded")?;
            let quality = quality?;
            tracing::info!(
                quality_embedder = quality.as_ref().map(|embedder| embedder.id()),
                "native quality unavailable; selected existing quality backend"
            );
            Ok(EmbedderStack::from_parts(fast.fast_arc(), quality))
        })
        .map_err(|error| SearchError::EmbeddingFailed {
            model: "stack-detection".to_owned(),
            source: format!("cannot admit model loading worker: {error}").into(),
        })?;
    let result = worker.join(cx).await;
    // Joining does not inspect its Cx. Cancellation must take precedence over
    // both a successful stack and a backend/worker error already produced.
    build_checkpoint(cx, "embedder detection complete")?;
    result.map_err(|error| match error {
        asupersync::runtime::JoinError::Cancelled(_) => SearchError::Cancelled {
            phase: "embedder detection".to_owned(),
            reason: "model loading worker cancelled".to_owned(),
        },
        error => SearchError::EmbeddingFailed {
            model: "stack-detection".to_owned(),
            source: format!("model loading worker failed: {error}").into(),
        },
    })?
}

#[cfg(any(feature = "quill", feature = "lexical-tantivy"))]
#[derive(Debug, Clone, Copy)]
enum IndexLexicalBackend {
    #[cfg(feature = "quill")]
    Quill,
    #[cfg(feature = "lexical-tantivy")]
    Tantivy,
}

/// Fluent builder for creating frankensearch indexes.
///
/// Handles embedder auto-detection, vector index creation, batch embedding,
/// and error aggregation behind a simple API.
pub struct IndexBuilder {
    data_dir: PathBuf,
    config: TwoTierConfig,
    documents: Vec<IndexableDocument>,
    embedder_stack: Option<EmbedderStack>,
    model_root: Option<PathBuf>,
    #[cfg(any(feature = "quill", feature = "lexical-tantivy"))]
    lexical_backend: Option<IndexLexicalBackend>,
    #[cfg(any(feature = "native", feature = "rerank"))]
    native_quality: Option<BlockingPoolHandle>,
    batch_size: usize,
    on_progress: Option<Box<dyn FnMut(IndexProgress) + Send>>,
    #[cfg(all(
        any(feature = "lexical", feature = "quill"),
        feature = "bench-internals"
    ))]
    clone_lexical_staging_for_benchmark: bool,
}

impl IndexBuilder {
    /// Create a new builder targeting the given directory.
    #[must_use]
    pub fn new(data_dir: impl Into<PathBuf>) -> Self {
        Self {
            data_dir: data_dir.into(),
            config: TwoTierConfig::default(),
            documents: Vec::new(),
            embedder_stack: None,
            model_root: None,
            #[cfg(feature = "quill")]
            lexical_backend: Some(IndexLexicalBackend::Quill),
            #[cfg(all(feature = "lexical-tantivy", not(feature = "quill")))]
            lexical_backend: None,
            #[cfg(any(feature = "native", feature = "rerank"))]
            native_quality: None,
            batch_size: 32,
            on_progress: None,
            #[cfg(all(
                any(feature = "lexical", feature = "quill"),
                feature = "bench-internals"
            ))]
            clone_lexical_staging_for_benchmark: false,
        }
    }

    /// Override the search/index configuration.
    #[must_use]
    pub fn with_config(mut self, config: TwoTierConfig) -> Self {
        self.config = config;
        self
    }

    /// Use a specific embedder stack instead of auto-detecting.
    ///
    /// Identity-aware producers are checked on every bound embedding response
    /// and again before publication. Existing custom producers whose default
    /// `identity()` reports `embedder.identity` remain on the explicit legacy
    /// v1 build path: their raw vectors receive no identity or attestation.
    /// Any other identity failure aborts the build; a declared identity can
    /// never fall back to raw inference or be silently replaced mid-build.
    #[must_use]
    pub fn with_embedder_stack(mut self, stack: EmbedderStack) -> Self {
        self.embedder_stack = Some(stack);
        self
    }

    /// Restrict model discovery to a particular installation for this build.
    /// By default each tier checks for installed models in the output directory
    /// first, then uses the shared model cache. A supplied embedder stack takes
    /// precedence over discovery.
    #[must_use]
    pub fn with_model_root(mut self, model_root: impl Into<PathBuf>) -> Self {
        self.model_root = Some(model_root.into());
        self
    }

    /// Write the lexical arm in Tantivy format for an explicitly selected
    /// Tantivy consumer or comparator.
    ///
    /// This requires `lexical-tantivy`. Enabling that feature alone does not
    /// select a writer: builds still default to Quill when `quill` is enabled,
    /// and otherwise omit the lexical arm. This method overrides that choice
    /// for this build only; it is never an automatic fallback from Quill.
    ///
    /// [`open_hybrid`] attaches the resulting direct Tantivy index as a
    /// read-only lexical arm with `lexical-tantivy` (including `cass-compat`).
    /// The directory also supports [`TantivyIndex::open_read_only`] and
    /// [`TantivyIndex::open`]. This selection does not migrate existing indexes.
    /// A nonempty lexical directory must already be readable as Tantivy; the
    /// build checks this and acquires its writer before creating vector files
    /// or embedding documents. Conflicting Quill or blue-green markers refuse.
    /// The adapter's field positions and options must match; older indexes
    /// without the optional insertion-ordinal field remain supported.
    #[cfg(feature = "lexical-tantivy")]
    #[must_use]
    pub fn with_tantivy_lexical(mut self) -> Self {
        self.lexical_backend = Some(IndexLexicalBackend::Tantivy);
        self
    }

    /// Prefer verified native F32 quality when auto-detecting this build's stack.
    ///
    /// Model loading runs on `pool`; an absent or invalid native installation
    /// uses the existing quality detector. An explicit [`Self::with_embedder_stack`]
    /// takes precedence. Reuse the selected stack from
    /// [`detect_embedder_stack_with_pool`] when the same host also searches the
    /// index. The caller owns and drains the pool.
    #[cfg(any(feature = "native", feature = "rerank"))]
    #[must_use]
    pub fn with_native_quality(
        mut self,
        model_root: impl Into<PathBuf>,
        pool: BlockingPoolHandle,
    ) -> Self {
        self.model_root = Some(model_root.into());
        self.native_quality = Some(pool);
        self
    }

    /// Set the batch size for embedding operations. Default: 32.
    #[must_use]
    pub fn with_batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size = batch_size.max(1);
        self
    }

    /// Set a progress callback.
    #[must_use]
    pub fn with_progress(mut self, callback: impl FnMut(IndexProgress) + Send + 'static) -> Self {
        self.on_progress = Some(Box::new(callback));
        self
    }

    /// Retain the former deep-clone staging path for same-binary performance comparisons.
    #[cfg(all(
        any(feature = "lexical", feature = "quill"),
        feature = "bench-internals"
    ))]
    #[doc(hidden)]
    #[must_use]
    pub fn with_clone_lexical_staging_for_benchmark(mut self) -> Self {
        self.clone_lexical_staging_for_benchmark = true;
        self
    }

    /// Add a single document to be indexed.
    #[must_use]
    pub fn add_document(mut self, id: impl Into<String>, content: impl Into<String>) -> Self {
        self.documents
            .push(IndexableDocument::new(id.into(), content.into()));
        self
    }

    /// Add a document with title.
    #[must_use]
    pub fn add_document_with_title(
        mut self,
        id: impl Into<String>,
        content: impl Into<String>,
        title: impl Into<String>,
    ) -> Self {
        self.documents
            .push(IndexableDocument::new(id.into(), content.into()).with_title(title.into()));
        self
    }

    /// Add multiple documents.
    #[must_use]
    pub fn add_documents(mut self, docs: impl IntoIterator<Item = IndexableDocument>) -> Self {
        self.documents.extend(docs);
        self
    }

    /// Build or replace a keyword-only corpus under `data_dir/lexical`.
    ///
    /// This path never resolves an embedder or writes vectors. Quill is the
    /// default when enabled. To build with the Tantivy comparator, enable
    /// `lexical-tantivy` and select `with_tantivy_lexical()`. Reopen the
    /// published corpus with [`open_lexical`].
    ///
    /// A rebuild replaces the complete corpus, including removal of omitted
    /// IDs. Use [`Self::build`] to replace the arms of an existing hybrid
    /// index together. On first build, inspect [`LexicalArmReceipt::errors`]
    /// for individual documents the selected backend rejected.
    ///
    /// # Errors
    ///
    /// Returns an error for empty input, existing vector tiers, an unselected
    /// or incompatible backend, invalid replacement IDs, writer conflicts,
    /// publication failure, or cancellation.
    #[cfg(any(feature = "quill", feature = "lexical-tantivy"))]
    pub async fn build_lexical(mut self, cx: &Cx) -> SearchResult<LexicalArmReceipt> {
        // Keep the Send-only progress callback out of shared borrows across await.
        let receipt =
            Self::publish_lexical_corpus(cx, &self.data_dir, self.lexical_backend, &self.documents)
                .await
                .inspect_err(|error| export_error(self.config.metrics_exporter.as_ref(), error))?;
        if let Some(callback) = self.on_progress.as_mut() {
            callback(IndexProgress {
                completed: receipt.attempted,
                total: receipt.attempted,
                phase: "lexical",
            });
        }
        if let Some(exporter) = self.config.metrics_exporter.as_ref() {
            export_index_updated(
                Some(exporter),
                receipt.indexed,
                dir_size_bytes(&receipt.path),
                receipt.indexed,
            );
        }
        Ok(receipt)
    }

    #[cfg(any(feature = "quill", feature = "lexical-tantivy"))]
    async fn publish_lexical_corpus(
        cx: &Cx,
        data_dir: &Path,
        backend: Option<IndexLexicalBackend>,
        documents: &[IndexableDocument],
    ) -> SearchResult<LexicalArmReceipt> {
        build_checkpoint(cx, "lexical index build")?;
        if documents.is_empty() {
            return Err(SearchError::InvalidConfig {
                field: "documents".to_owned(),
                value: "0".to_owned(),
                reason: "at least one document is required".to_owned(),
            });
        }
        let backend = backend.ok_or_else(|| SearchError::InvalidConfig {
            field: "lexical_backend".to_owned(),
            value: "none".to_owned(),
            reason: "select a lexical writer for this build".to_owned(),
        })?;
        let path = data_dir.join("lexical");
        require_lexical_only_root(data_dir)?;
        has_lexical_directory(&path)?;
        match backend {
            #[cfg(feature = "quill")]
            IndexLexicalBackend::Quill => {
                let writer = Box::pin(prepare_quill_lexical_index(cx, &path, true, documents))
                    .await?
                    .expect("create_if_empty admits a Quill writer");
                // A hybrid builder may have finished between inspection and
                // writer admission. Recheck while holding its lexical lock.
                require_lexical_only_root(data_dir)?;
                Box::pin(build_lexical_index(cx, &path, documents, writer)).await
            }
            #[cfg(feature = "lexical-tantivy")]
            IndexLexicalBackend::Tantivy => {
                let writer = prepare_tantivy_lexical_index(&path, documents)?;
                require_lexical_only_root(data_dir)?;
                Box::pin(build_tantivy_lexical_index(cx, &path, documents, writer)).await
            }
        }
    }

    /// Build the supplied corpus, embedding documents and writing FSVI files.
    ///
    /// Rebuilding an existing index replaces its corpus: supplied IDs are
    /// updated, and omitted IDs are removed from both vector and lexical
    /// results. Use the incremental APIs to retain documents not supplied here.
    /// A nonempty lexical corpus requires unique, nonempty replacement IDs;
    /// lexical replacement errors abort the build instead of retaining stale
    /// content in a successful receipt. Fresh builds retain per-document
    /// lexical error accounting.
    ///
    /// The first source document with an ID owns that ID for this build,
    /// even if its embedding fails or its content is empty. Later duplicates
    /// are not embedded and are reported as vector admission failures; they
    /// cannot bind another body's vectors to the first lexical document.
    ///
    /// Publication across vector and lexical arms remains sequential. An
    /// interrupted or failed build can expose different generations; a
    /// successful replacement has completed every selected arm.
    ///
    /// Returns build statistics including per-document embedding errors.
    ///
    /// # Errors
    ///
    /// Returns `SearchError::InvalidConfig` if no documents were added.
    /// Returns `SearchError::Io` if the data directory cannot be created.
    /// Individual document embedding failures are collected in `IndexBuildStats.errors`
    /// rather than aborting the build. Structured cancellation is never collected as a
    /// document failure: it is returned immediately as [`SearchError::Cancelled`].
    #[allow(clippy::too_many_lines)]
    #[instrument(skip_all, fields(doc_count = self.documents.len(), data_dir = %self.data_dir.display()))]
    pub async fn build(mut self, cx: &Cx) -> SearchResult<IndexBuildStats> {
        let start = Instant::now();
        let metrics_exporter = self.config.metrics_exporter.clone();

        build_checkpoint(cx, "index build start")?;

        if self.documents.is_empty() {
            let error = SearchError::InvalidConfig {
                field: "documents".to_owned(),
                value: "0".to_owned(),
                reason: "at least one document is required".to_owned(),
            };
            export_error(metrics_exporter.as_ref(), &error);
            return Err(error);
        }

        // Resolve foreign layouts, incompatible schemas, and live writer
        // conflicts before invoking embedders or replacing either vector
        // tier. Keep an admitted existing writer for the whole build: a
        // successful probe followed by a later reopen would race another
        // publisher. Empty paths are created only after embedding succeeds.
        #[cfg(feature = "quill")]
        let quill_lexical = if matches!(self.lexical_backend, Some(IndexLexicalBackend::Quill)) {
            Box::pin(prepare_quill_lexical_index(
                cx,
                &self.data_dir.join("lexical"),
                false,
                &self.documents,
            ))
            .await
            .inspect_err(|error| export_error(metrics_exporter.as_ref(), error))?
        } else {
            None
        };

        #[cfg(feature = "lexical-tantivy")]
        let tantivy_lexical = if matches!(self.lexical_backend, Some(IndexLexicalBackend::Tantivy))
        {
            match prepare_existing_tantivy_lexical_index(
                &self.data_dir.join("lexical"),
                &self.documents,
            ) {
                Ok(index) => index,
                Err(error) => {
                    export_error(metrics_exporter.as_ref(), &error);
                    return Err(error);
                }
            }
        } else {
            None
        };

        // Resolve embedder stack.
        let stack = match self.embedder_stack.take() {
            Some(stack) => stack,
            #[cfg(any(feature = "native", feature = "rerank"))]
            None if self.native_quality.is_some() => {
                let pool = self
                    .native_quality
                    .take()
                    .expect("native quality configured");
                match detect_embedder_stack_with_pool(
                    cx,
                    self.model_root.as_deref(),
                    &DetectOptions::default(),
                    pool,
                )
                .await
                {
                    Ok(stack) => stack,
                    Err(error) => {
                        export_error(metrics_exporter.as_ref(), &error);
                        return Err(error);
                    }
                }
            }
            None => match EmbedderStack::auto_detect_for_index(
                &self.data_dir,
                self.model_root.as_deref(),
                &DetectOptions::default(),
            ) {
                Ok(stack) => stack,
                Err(error) => {
                    export_error(metrics_exporter.as_ref(), &error);
                    return Err(error);
                }
            },
        };
        build_checkpoint(cx, "index builder initialization")?;

        // A degraded stack here is not a transient runtime condition: the
        // vectors written below carry this embedder's identity, so the
        // generation is permanently degraded and a later model install cannot
        // repair it — only a compatible rebuild can. Auto-detect HashOnly is
        // refused above via `auto_detect_semantic_with`. Hash remains
        // reachable only through an explicit stack (tests / control policy).
        let embedder_availability = stack.availability();
        if embedder_availability.is_degraded() {
            tracing::warn!(
                availability = %embedder_availability,
                data_dir = %self.data_dir.display(),
                fast_embedder = %stack.fast().id(),
                detail = stack.degradation_message().unwrap_or_default(),
                "building index with a DEGRADED embedder stack; this generation is written with \
                 that embedder's vector identity and installing a model later will NOT repair it \
                 — a compatible rebuild is required",
            );
        }

        let fast_embedder = stack.fast_arc();
        let quality_embedder = stack.quality_arc().and_then(|quality| {
            if fast_embedder.is_semantic() && quality.is_semantic() {
                Some(quality)
            } else {
                warn!(
                    fast_embedder = %fast_embedder.id(),
                    quality_embedder = %quality.id(),
                    "dropping non-semantic quality embedder; a hash control stack does not write a quality generation"
                );
                None
            }
        });

        // Capture each producer independently before allocating a writer.
        // These exact values bind both the persisted header and every accepted
        // response; consulting only identity() before inference would let a
        // provider return foreign vectors under an unchanged advertised label.
        let identities = BuildEmbeddingIdentities {
            fast: capture_build_identity(cx, fast_embedder.as_ref(), "fast")
                .inspect_err(|error| export_error(metrics_exporter.as_ref(), error))?,
            quality: quality_embedder
                .as_ref()
                .map(|embedder| capture_build_identity(cx, embedder.as_ref(), "quality"))
                .transpose()
                .inspect_err(|error| export_error(metrics_exporter.as_ref(), error))?
                .flatten(),
        };

        // Create index builder.
        build_checkpoint(cx, "vector index producer admission")?;
        let mut index_builder = match TwoTierIndex::create(&self.data_dir, self.config) {
            Ok(builder) => builder,
            Err(error) => {
                export_error(metrics_exporter.as_ref(), &error);
                return Err(error);
            }
        };
        index_builder.set_fast_embedder_id(fast_embedder.id());
        if let Some(ref qe) = quality_embedder {
            index_builder.set_quality_embedder_id(qe.id());
        }
        if let Some(identity) = &identities.fast {
            index_builder
                .set_fast_identity(identity)
                .inspect_err(|error| export_error(metrics_exporter.as_ref(), error))?;
        }
        if let Some(identity) = &identities.quality {
            index_builder
                .set_quality_identity(identity)
                .inspect_err(|error| export_error(metrics_exporter.as_ref(), error))?;
        }

        let total = self.documents.len();
        let mut source_ids = HashSet::with_capacity(total);
        let mut errors = Vec::new();
        let mut doc_count = 0usize;
        let mut quality_indexed = 0usize;
        let mut quality_errors: Vec<(String, String)> = Vec::new();
        let mut embed_ms = 0.0f64;
        #[cfg(any(feature = "lexical", feature = "quill"))]
        let mut lexical_docs = Vec::with_capacity(total);

        // Keep the old borrowed loop available only for the same-binary benchmark arm. This is the
        // exact former residency behavior: all originals stay in `self.documents` while successful
        // documents are deep-cloned into lexical staging.
        #[cfg(all(
            any(feature = "lexical", feature = "quill"),
            feature = "bench-internals"
        ))]
        if self.clone_lexical_staging_for_benchmark {
            for (batch_idx, batch) in self.documents.chunks(self.batch_size).enumerate() {
                let batch_start = Instant::now();
                for doc in batch {
                    let outcome = match admit_build_source(&mut source_ids, &doc.id) {
                        Ok(()) => {
                            Self::embed_and_add(
                                cx,
                                &fast_embedder,
                                quality_embedder.as_deref(),
                                &identities,
                                &mut index_builder,
                                doc,
                                metrics_exporter.as_ref(),
                            )
                            .await
                        }
                        Err(error) => {
                            export_error(metrics_exporter.as_ref(), &error);
                            Err(error)
                        }
                    };
                    match outcome {
                        // Benchmark arm: pins the exact former residency AND
                        // former admission behavior (embed-gated lexical
                        // staging); quality receipts are not collected here.
                        Ok(_) => {
                            doc_count += 1;
                            lexical_docs.push(doc.clone());
                        }
                        Err(
                            error @ (SearchError::Cancelled { .. }
                            | SearchError::UnverifiableRemoteSpace { .. }),
                        ) => return Err(error),
                        Err(err) => {
                            tracing::warn!(doc_id = %doc.id, error = %err, "failed to embed document");
                            errors.push((doc.id.clone(), err.to_string()));
                        }
                    }
                }
                embed_ms += batch_start.elapsed().as_secs_f64() * 1000.0;
                if let Some(ref mut callback) = self.on_progress {
                    let completed = (batch_idx + 1).saturating_mul(self.batch_size);
                    callback(IndexProgress {
                        completed: completed.min(total),
                        total,
                        phase: "embedding",
                    });
                }
            }
        } else {
            // `build` owns the input documents, so move successful values into lexical staging.
            let mut documents = std::mem::take(&mut self.documents).into_iter();
            let batch_count = total.div_ceil(self.batch_size);
            for batch_idx in 0..batch_count {
                let batch_start = Instant::now();
                let batch = documents.by_ref().take(self.batch_size).collect::<Vec<_>>();
                let outcomes = Self::embed_and_add_batch(
                    cx,
                    &fast_embedder,
                    quality_embedder.as_deref(),
                    &identities,
                    &mut index_builder,
                    &mut source_ids,
                    &batch,
                    metrics_exporter.as_ref(),
                )
                .await?;
                for (doc, outcome) in batch.into_iter().zip(outcomes) {
                    match outcome {
                        BatchDocOutcome::Added(quality_error) => {
                            doc_count += 1;
                            if let Some(message) = quality_error {
                                quality_errors.push((doc.id.clone(), message));
                            } else if quality_embedder.is_some() {
                                quality_indexed += 1;
                            }
                        }
                        BatchDocOutcome::Failed(message) => {
                            tracing::warn!(doc_id = %doc.id, error = %message, "failed to embed document");
                            errors.push((doc.id.clone(), message));
                        }
                    }
                    // bd-8nqz.3: lexical admission is independent of embedding
                    // outcome — the documents most in need of lexical
                    // fallback must stay lexically searchable.
                    lexical_docs.push(doc);
                }
                embed_ms += batch_start.elapsed().as_secs_f64() * 1000.0;
                if let Some(ref mut callback) = self.on_progress {
                    let completed = (batch_idx + 1).saturating_mul(self.batch_size);
                    callback(IndexProgress {
                        completed: completed.min(total),
                        total,
                        phase: "embedding",
                    });
                }
            }
        }

        #[cfg(all(
            any(feature = "lexical", feature = "quill"),
            not(feature = "bench-internals")
        ))]
        {
            // `build` owns the input documents, so move successful values into lexical staging.
            let mut documents = std::mem::take(&mut self.documents).into_iter();
            let batch_count = total.div_ceil(self.batch_size);
            for batch_idx in 0..batch_count {
                let batch_start = Instant::now();
                let batch = documents.by_ref().take(self.batch_size).collect::<Vec<_>>();
                let outcomes = Self::embed_and_add_batch(
                    cx,
                    &fast_embedder,
                    quality_embedder.as_deref(),
                    &identities,
                    &mut index_builder,
                    &mut source_ids,
                    &batch,
                    metrics_exporter.as_ref(),
                )
                .await?;
                for (doc, outcome) in batch.into_iter().zip(outcomes) {
                    match outcome {
                        BatchDocOutcome::Added(quality_error) => {
                            doc_count += 1;
                            if let Some(message) = quality_error {
                                quality_errors.push((doc.id.clone(), message));
                            } else if quality_embedder.is_some() {
                                quality_indexed += 1;
                            }
                        }
                        BatchDocOutcome::Failed(message) => {
                            tracing::warn!(doc_id = %doc.id, error = %message, "failed to embed document");
                            errors.push((doc.id.clone(), message));
                        }
                    }
                    // bd-8nqz.3: lexical admission is independent of embedding
                    // outcome — the documents most in need of lexical
                    // fallback must stay lexically searchable.
                    lexical_docs.push(doc);
                }
                embed_ms += batch_start.elapsed().as_secs_f64() * 1000.0;
                if let Some(ref mut callback) = self.on_progress {
                    let completed = (batch_idx + 1).saturating_mul(self.batch_size);
                    callback(IndexProgress {
                        completed: completed.min(total),
                        total,
                        phase: "embedding",
                    });
                }
            }
        }

        // Without lexical indexing there is no staging clone to remove, so retain the former path
        // and its metrics/drop timing exactly.
        #[cfg(not(any(feature = "lexical", feature = "quill")))]
        for (batch_idx, batch) in self.documents.chunks(self.batch_size).enumerate() {
            let batch_start = Instant::now();
            let outcomes = Self::embed_and_add_batch(
                cx,
                &fast_embedder,
                quality_embedder.as_deref(),
                &identities,
                &mut index_builder,
                &mut source_ids,
                batch,
                metrics_exporter.as_ref(),
            )
            .await?;
            for (doc, outcome) in batch.iter().zip(outcomes) {
                match outcome {
                    BatchDocOutcome::Added(quality_error) => {
                        doc_count += 1;
                        if let Some(message) = quality_error {
                            quality_errors.push((doc.id.clone(), message));
                        } else if quality_embedder.is_some() {
                            quality_indexed += 1;
                        }
                    }
                    BatchDocOutcome::Failed(message) => {
                        tracing::warn!(doc_id = %doc.id, error = %message, "failed to embed document");
                        errors.push((doc.id.clone(), message));
                    }
                }
            }
            embed_ms += batch_start.elapsed().as_secs_f64() * 1_000.0;
            if let Some(ref mut callback) = self.on_progress {
                let completed = (batch_idx + 1).saturating_mul(self.batch_size);
                callback(IndexProgress {
                    completed: completed.min(total),
                    total,
                    phase: "embedding",
                });
            }
        }

        // Finalize index files.
        build_checkpoint(cx, "vector index finalize")?;
        if doc_count == 0 {
            let error = SearchError::InvalidConfig {
                field: "documents".to_owned(),
                value: format!("{total}"),
                reason: format!("all {total} documents failed to embed"),
            };
            export_error(metrics_exporter.as_ref(), &error);
            return Err(error);
        }

        // The Tantivy-only lane borrows the input documents; Quill moves
        // every input into lexical staging, including failed embeddings.
        #[cfg(all(feature = "lexical-tantivy", not(feature = "quill")))]
        let lexical_docs = self.documents.as_slice();
        #[cfg(feature = "quill")]
        let lexical_docs = lexical_docs.as_slice();

        // Admit a new writer only after embedding/cancellation succeeds, but
        // still before replacing vector generations. Recheck an initially
        // empty path in case another builder populated it while we embedded.
        #[cfg(feature = "quill")]
        let quill_lexical = if matches!(self.lexical_backend, Some(IndexLexicalBackend::Quill))
            && quill_lexical.is_none()
        {
            Box::pin(prepare_quill_lexical_index(
                cx,
                &self.data_dir.join("lexical"),
                true,
                lexical_docs,
            ))
            .await
            .inspect_err(|error| export_error(metrics_exporter.as_ref(), error))?
        } else {
            quill_lexical
        };
        #[cfg(feature = "lexical-tantivy")]
        let tantivy_lexical = if matches!(self.lexical_backend, Some(IndexLexicalBackend::Tantivy))
            && tantivy_lexical.is_none()
        {
            let lexical_path = self.data_dir.join("lexical");
            let prepared = prepare_tantivy_lexical_index(&lexical_path, lexical_docs);
            match prepared {
                Ok(index) => Some(index),
                Err(error) => {
                    export_error(metrics_exporter.as_ref(), &error);
                    return Err(error);
                }
            }
        } else {
            tantivy_lexical
        };
        #[cfg(feature = "lexical-tantivy")]
        if tantivy_lexical.is_some() {
            build_checkpoint(cx, "vector index finalize")?;
        }

        validate_build_producer(cx, fast_embedder.as_ref(), identities.fast.as_ref(), "fast")
            .inspect_err(|error| export_error(metrics_exporter.as_ref(), error))?;
        if let Some(embedder) = quality_embedder.as_ref() {
            validate_build_producer(
                cx,
                embedder.as_ref(),
                identities.quality.as_ref(),
                "quality",
            )
            .inspect_err(|error| export_error(metrics_exporter.as_ref(), error))?;
        }
        build_checkpoint(cx, "vector index producer admission")?;
        let built_index = match index_builder.finish() {
            Ok(index) => index,
            Err(error) => {
                export_error(metrics_exporter.as_ref(), &error);
                return Err(error);
            }
        };
        build_checkpoint(cx, "vector index finalized")?;

        #[cfg(not(any(feature = "quill", feature = "lexical-tantivy")))]
        let (lexical_receipt, lexical_ms): (Option<LexicalArmReceipt>, f64) = (None, 0.0);
        #[cfg(any(feature = "quill", feature = "lexical-tantivy"))]
        let (lexical_receipt, lexical_ms) = if let Some(backend) =
            self.lexical_backend.filter(|_| !lexical_docs.is_empty())
        {
            build_checkpoint(cx, "lexical index build")?;
            let lexical_path = self.data_dir.join("lexical");
            let lexical_start = Instant::now();
            let result = match backend {
                #[cfg(feature = "quill")]
                IndexLexicalBackend::Quill => {
                    Box::pin(build_lexical_index(
                        cx,
                        &lexical_path,
                        lexical_docs,
                        quill_lexical.expect("Quill writer admitted before vector publication"),
                    ))
                    .await
                }
                #[cfg(feature = "lexical-tantivy")]
                IndexLexicalBackend::Tantivy => {
                    Box::pin(build_tantivy_lexical_index(
                        cx,
                        &lexical_path,
                        lexical_docs,
                        tantivy_lexical.expect("Tantivy writer admitted before vector publication"),
                    ))
                    .await
                }
            };
            match result {
                Ok(receipt) => (
                    Some(receipt),
                    lexical_start.elapsed().as_secs_f64() * 1000.0,
                ),
                // Publication failure (create/seal/commit) stays fatal: a
                // half-written lexical index is worse than an absent arm.
                // Fresh-build document errors are reported in the receipt.
                // Rebuild document errors are fatal because retaining an old
                // lexical body beside a new vector would misreport success.
                Err(error) => {
                    export_error(metrics_exporter.as_ref(), &error);
                    return Err(error);
                }
            }
        } else {
            (None, 0.0)
        };

        #[cfg(feature = "durability")]
        {
            build_checkpoint(cx, "durability sidecar protection")?;
            if let Err(error) = protect_durability_sidecars(&self.data_dir) {
                export_error(metrics_exporter.as_ref(), &error);
                return Err(error);
            }
            build_checkpoint(cx, "durability sidecars protected")?;
        }

        build_checkpoint(cx, "index build completion")?;
        let has_quality = built_index.has_quality_index();
        let size_bytes = compute_size_breakdown(&self.data_dir);
        export_index_updated(
            metrics_exporter.as_ref(),
            doc_count,
            size_bytes.total,
            doc_count,
        );

        tracing::info!(
            doc_count,
            error_count = errors.len(),
            has_quality,
            total_ms = start.elapsed().as_secs_f64() * 1000.0,
            "index build complete"
        );

        let stats = IndexBuildStats {
            source_count: total,
            doc_count,
            error_count: errors.len(),
            errors,
            quality_indexed,
            quality_errors,
            lexical: lexical_receipt,
            size_bytes,
            total_ms: start.elapsed().as_secs_f64() * 1000.0,
            embed_ms,
            lexical_ms,
            has_quality_index: has_quality,
            embedder_availability,
        };

        Ok(stats)
    }

    /// Embed a single document and add it to the index builder.
    ///
    /// Returns `Ok(None)` when every attempted arm succeeded, and
    /// `Ok(Some(message))` when the fast tier succeeded but the quality
    /// embedding or record admission failed (fast-only degradation for this
    /// document). A fast embedding failure is a hard `Err`: the document enters
    /// no vector tier.
    async fn embed_and_add(
        cx: &Cx,
        fast_embedder: &Arc<dyn Embedder>,
        quality_embedder: Option<&dyn Embedder>,
        identities: &BuildEmbeddingIdentities,
        builder: &mut TwoTierIndexBuilder,
        doc: &IndexableDocument,
        metrics_exporter: Option<&Arc<dyn MetricsExporter>>,
    ) -> SearchResult<Option<String>> {
        let text = doc.content.as_str();

        // Fast embedding (required).
        build_checkpoint(cx, "fast document embedding")?;
        let fast_start = Instant::now();
        let fast_vec = match embed_build_document(
            cx,
            fast_embedder.as_ref(),
            identities.fast.as_ref(),
            "fast",
            text,
        )
        .await
        {
            Ok(fast_vec) => {
                let duration_ms = fast_start.elapsed().as_secs_f64() * 1000.0;
                export_embedding_completed(
                    metrics_exporter,
                    fast_embedder.as_ref(),
                    1,
                    duration_ms,
                );
                fast_vec
            }
            Err(error) => {
                export_error(metrics_exporter, &error);
                return Err(error);
            }
        };
        build_checkpoint(cx, "fast document embedding completion")?;
        builder
            .add_fast_record(&doc.id, &fast_vec)
            .inspect_err(|error| export_error(metrics_exporter, error))?;

        // Quality embedding (optional).
        if let Some(qe) = quality_embedder {
            build_checkpoint(cx, "quality document embedding")?;
            let quality_start = Instant::now();
            match embed_build_document(cx, qe, identities.quality.as_ref(), "quality", text).await {
                Ok(quality_vec) => {
                    build_checkpoint(cx, "quality document embedding completion")?;
                    let duration_ms = quality_start.elapsed().as_secs_f64() * 1000.0;
                    export_embedding_completed(metrics_exporter, qe, 1, duration_ms);
                    if let Err(error) = builder.add_quality_record(&doc.id, &quality_vec) {
                        export_error(metrics_exporter, &error);
                        if is_terminal_build_error(&error) {
                            return Err(error);
                        }
                        return Ok(Some(error.to_string()));
                    }
                }
                Err(
                    error @ (SearchError::Cancelled { .. }
                    | SearchError::UnverifiableRemoteSpace { .. }),
                ) => {
                    export_error(metrics_exporter, &error);
                    return Err(error);
                }
                Err(error) => {
                    export_error(metrics_exporter, &error);
                    tracing::debug!(
                        doc_id = %doc.id,
                        error = %error,
                        "quality embedding failed, fast-only for this document"
                    );
                    return Ok(Some(error.to_string()));
                }
            }
        }

        Ok(None)
    }

    /// Embed one `batch_size` group and add it to the index builder, with the
    /// per-document outcomes of [`Self::embed_and_add`] (GH #57).
    ///
    /// A tier whose producer batches natively ([`Embedder::bound_batch_is_native`])
    /// is embedded as one bound batch, the quality tier only for documents
    /// whose fast embedding succeeded; see [`embed_build_texts`]. When neither
    /// tier batches, every document takes the per-document path unchanged.
    /// Source IDs are reserved before inference, independently of its outcome,
    /// so a failed first document cannot be replaced by a later duplicate in
    /// either vector tier while the lexical arm retains the first body.
    /// A terminal failure (cancellation, identity refusal) is returned as `Err`.
    #[allow(clippy::too_many_arguments)]
    async fn embed_and_add_batch(
        cx: &Cx,
        fast_embedder: &Arc<dyn Embedder>,
        quality_embedder: Option<&dyn Embedder>,
        identities: &BuildEmbeddingIdentities,
        builder: &mut TwoTierIndexBuilder,
        source_ids: &mut HashSet<String>,
        docs: &[IndexableDocument],
        metrics_exporter: Option<&Arc<dyn MetricsExporter>>,
    ) -> SearchResult<Vec<BatchDocOutcome>> {
        let mut admitted = Vec::with_capacity(docs.len());
        let mut admission_errors = Vec::with_capacity(docs.len());
        for doc in docs {
            build_checkpoint(cx, "source document admission")?;
            match admit_build_source(source_ids, &doc.id) {
                Ok(()) => {
                    admitted.push(doc);
                    admission_errors.push(None);
                }
                Err(error) => {
                    export_error(metrics_exporter, &error);
                    admission_errors.push(Some(error.to_string()));
                }
            }
        }
        let mut embedded = Self::embed_admitted_batch(
            cx,
            fast_embedder,
            quality_embedder,
            identities,
            builder,
            &admitted,
            metrics_exporter,
        )
        .await?
        .into_iter();
        Ok(admission_errors
            .into_iter()
            .map(|error| {
                error.map_or_else(
                    || {
                        embedded
                            .next()
                            .expect("every admitted source document has one embedding outcome")
                    },
                    BatchDocOutcome::Failed,
                )
            })
            .collect())
    }

    /// Embed only the first occurrence of each source ID. The caller restores
    /// source order and duplicate failures after this batch completes.
    async fn embed_admitted_batch(
        cx: &Cx,
        fast_embedder: &Arc<dyn Embedder>,
        quality_embedder: Option<&dyn Embedder>,
        identities: &BuildEmbeddingIdentities,
        builder: &mut TwoTierIndexBuilder,
        docs: &[&IndexableDocument],
        metrics_exporter: Option<&Arc<dyn MetricsExporter>>,
    ) -> SearchResult<Vec<BatchDocOutcome>> {
        let batches_fast = identities.fast.is_some() && fast_embedder.bound_batch_is_native();
        let batches_quality = quality_embedder.is_some_and(|embedder| {
            identities.quality.is_some() && embedder.bound_batch_is_native()
        });
        if !batches_fast && !batches_quality {
            let mut outcomes = Vec::with_capacity(docs.len());
            for doc in docs {
                match Self::embed_and_add(
                    cx,
                    fast_embedder,
                    quality_embedder,
                    identities,
                    builder,
                    doc,
                    metrics_exporter,
                )
                .await
                {
                    Ok(quality_error) => outcomes.push(BatchDocOutcome::Added(quality_error)),
                    Err(error) if is_terminal_build_error(&error) => return Err(error),
                    Err(error) => outcomes.push(BatchDocOutcome::Failed(error.to_string())),
                }
            }
            return Ok(outcomes);
        }

        let texts = docs
            .iter()
            .map(|doc| doc.content.as_str())
            .collect::<Vec<_>>();
        build_checkpoint(cx, "fast document embedding")?;
        let fast = embed_build_texts(
            cx,
            fast_embedder.as_ref(),
            identities.fast.as_ref(),
            "fast",
            &texts,
            metrics_exporter,
        )
        .await
        .inspect_err(|error| export_error(metrics_exporter, error))?;
        build_checkpoint(cx, "fast document embedding completion")?;
        let mut outcomes = Vec::with_capacity(docs.len());
        let mut embedded = Vec::with_capacity(docs.len());
        for (index, (doc, result)) in docs.iter().zip(fast).enumerate() {
            let added = match result {
                Ok(values) => builder
                    .add_fast_record(&doc.id, &values)
                    .inspect_err(|error| export_error(metrics_exporter, error)),
                Err(error) => {
                    export_error(metrics_exporter, &error);
                    Err(error)
                }
            };
            match added {
                Ok(()) => {
                    outcomes.push(BatchDocOutcome::Added(None));
                    embedded.push(index);
                }
                Err(error) if is_terminal_build_error(&error) => return Err(error),
                Err(error) => outcomes.push(BatchDocOutcome::Failed(error.to_string())),
            }
        }

        let Some(quality) = quality_embedder else {
            return Ok(outcomes);
        };
        build_checkpoint(cx, "quality document embedding")?;
        let quality_texts = embedded
            .iter()
            .map(|&index| texts[index])
            .collect::<Vec<_>>();
        let results = embed_build_texts(
            cx,
            quality,
            identities.quality.as_ref(),
            "quality",
            &quality_texts,
            metrics_exporter,
        )
        .await
        .inspect_err(|error| export_error(metrics_exporter, error))?;
        build_checkpoint(cx, "quality document embedding completion")?;
        for (&index, result) in embedded.iter().zip(results) {
            match result {
                Ok(values) => {
                    // The fast record is already admitted. A rejected optional
                    // quality record must not misreport that source as absent
                    // from both tiers or undercount the persisted fast corpus.
                    if let Err(error) = builder.add_quality_record(&docs[index].id, &values) {
                        export_error(metrics_exporter, &error);
                        if is_terminal_build_error(&error) {
                            return Err(error);
                        }
                        outcomes[index] = BatchDocOutcome::Added(Some(error.to_string()));
                    }
                }
                Err(error) => {
                    export_error(metrics_exporter, &error);
                    tracing::debug!(
                        doc_id = %docs[index].id,
                        error = %error,
                        "quality embedding failed, fast-only for this document"
                    );
                    outcomes[index] = BatchDocOutcome::Added(Some(error.to_string()));
                }
            }
        }
        Ok(outcomes)
    }
}

/// What one document's embedding produced in a batch build.
enum BatchDocOutcome {
    /// Added to every attempted tier; `Some(message)` when only quality failed
    /// and the document is fast-only.
    Added(Option<String>),
    /// Source admission or the fast embedding failed: the document enters no
    /// vector tier.
    Failed(String),
}

/// Source identity belongs to the first occurrence, before any arm decides
/// whether its body can be indexed. Failed embeddings must not release it.
fn admit_build_source(source_ids: &mut HashSet<String>, doc_id: &str) -> SearchResult<()> {
    if source_ids.insert(doc_id.to_owned()) {
        return Ok(());
    }
    Err(SearchError::InvalidConfig {
        field: "documents.id".to_owned(),
        value: doc_id.to_owned(),
        reason:
            "duplicate source document ID; the first occurrence owns the ID for every index arm"
                .to_owned(),
    })
}

struct BuildEmbeddingIdentities {
    fast: Option<EmbeddingIdentityBundleV1>,
    quality: Option<EmbeddingIdentityBundleV1>,
}

fn missing_build_identity(error: &SearchError) -> bool {
    matches!(error, SearchError::InvalidConfig { field, .. } if field == "embedder.identity")
}

fn capture_build_identity(
    cx: &Cx,
    embedder: &dyn Embedder,
    tier: &'static str,
) -> SearchResult<Option<EmbeddingIdentityBundleV1>> {
    let phase = "vector index producer admission";
    build_checkpoint(cx, phase)?;
    let identity = embedder.identity();
    build_checkpoint(cx, phase)?;
    match identity {
        Ok(identity) => {
            identity.validate()?;
            let dimension = embedder.dimension();
            build_checkpoint(cx, phase)?;
            if usize::try_from(identity.space.dimension).ok() != Some(dimension) {
                return Err(SearchError::InvalidConfig {
                    field: format!("{tier}_identity.space.dimension"),
                    value: identity.space.dimension.to_string(),
                    reason: "declared identity does not describe the producer's vector dimension"
                        .to_owned(),
                });
            }
            if identity.storage.quantization != QuantizationFormat::F32
                || !identity.storage.format.starts_with("in-memory-")
                || !matches!(
                    identity.storage.endianness.as_str(),
                    "native-f32-values" | "native-test-only"
                )
            {
                return Err(SearchError::InvalidConfig {
                    field: format!("{tier}_identity.storage"),
                    value: "output_contract".to_owned(),
                    reason: "embedding producers must declare an in-memory f32 output contract"
                        .to_owned(),
                });
            }
            Ok(Some(identity.clone()))
        }
        // Preserve only the pre-existing explicit legacy custom-embedder path.
        // This does not recover from a malformed or rejected declared identity,
        // and none of its raw vectors acquire typed identity or attestation.
        Err(error) if missing_build_identity(&error) => {
            tracing::debug!(
                tier,
                "building explicit legacy-unidentified custom embeddings"
            );
            Ok(None)
        }
        Err(error) => Err(error),
    }
}

fn validate_build_producer(
    cx: &Cx,
    embedder: &dyn Embedder,
    expected: Option<&EmbeddingIdentityBundleV1>,
    tier: &'static str,
) -> SearchResult<()> {
    let phase = "vector index producer admission";
    build_checkpoint(cx, phase)?;
    let current = embedder.identity();
    build_checkpoint(cx, phase)?;
    let unchanged = match (expected, current) {
        (Some(expected), Ok(actual)) => {
            actual == expected
                && usize::try_from(expected.space.dimension).ok() == Some(embedder.dimension())
        }
        (_, Err(error @ SearchError::Cancelled { .. })) => return Err(error),
        (None, Err(error)) => missing_build_identity(&error),
        _ => false,
    };
    build_checkpoint(cx, phase)?;
    if !unchanged {
        return Err(SearchError::UnverifiableRemoteSpace {
            producer: format!("index_builder.{tier}"),
            reason: "producer identity changed after build admission".to_owned(),
        });
    }
    Ok(())
}

/// Own the provider future and a separate cancellation wake registration.
/// Custom/remote providers need not poll `Cx` or retain the task's waker, so
/// checkpoints around a bare `.await` cannot release a parked build's writers.
async fn await_build_inference<T>(
    cx: &Cx,
    phase: &'static str,
    inference: impl std::future::Future<Output = SearchResult<T>>,
) -> SearchResult<T> {
    let mut response = None;
    let completion = frankensearch_core::with_cancellation(cx, phase, async {
        response = Some(inference.await);
        Ok(())
    })
    .await;
    match response {
        // Preserve the provider's typed cancellation, including its phase and
        // reason. Other responses lose to caller cancellation, as before.
        Some(Err(error @ SearchError::Cancelled { .. })) => Err(error),
        response => {
            build_checkpoint(cx, phase)?;
            completion?;
            response.expect("completed embedding inference has a response")
        }
    }
}

fn finish_build_inference<T>(
    cx: &Cx,
    embedder: &dyn Embedder,
    identity: Option<&EmbeddingIdentityBundleV1>,
    tier: &'static str,
    response: SearchResult<T>,
) -> SearchResult<T> {
    if matches!(&response, Err(SearchError::Cancelled { .. })) {
        return response;
    }
    // Ordinary inference failures may be skipped or split only while the
    // same producer still owns the response.
    validate_build_producer(cx, embedder, identity, tier)?;
    response
}

async fn embed_build_document(
    cx: &Cx,
    embedder: &dyn Embedder,
    identity: Option<&EmbeddingIdentityBundleV1>,
    tier: &'static str,
    text: &str,
) -> SearchResult<Vec<f32>> {
    validate_build_producer(cx, embedder, identity, tier)?;
    let completion_phase = match tier {
        "fast" => "fast document embedding completion",
        _ => "quality document embedding completion",
    };
    let values = if let Some(expected) = identity {
        let response =
            await_build_inference(cx, completion_phase, embedder.embed_bound(cx, text)).await;
        let bound = finish_build_inference(cx, embedder, identity, tier, response)?;
        if &bound.identity != expected {
            return Err(SearchError::UnverifiableRemoteSpace {
                producer: format!("index_builder.{tier}"),
                reason: "embedding response does not carry the admitted producer identity"
                    .to_owned(),
            });
        }
        bound.validate()?;
        bound.values
    } else {
        let response = await_build_inference(cx, completion_phase, embedder.embed(cx, text)).await;
        finish_build_inference(cx, embedder, identity, tier, response)?
    };
    // Bound responses already validate their declared dimension. Explicit
    // legacy providers lack that wrapper, but a malformed first response must
    // not establish the writer's dimension for every following document.
    // Numeric retrieval-signal admission belongs to the index builder for
    // every provider; its record failure remains local to the attempted tier.
    if identity.is_none() {
        let expected = embedder.dimension();
        if values.len() != expected {
            return Err(SearchError::DimensionMismatch {
                expected,
                found: values.len(),
            });
        }
    }
    Ok(values)
}

/// Build failures that end the whole build rather than one document:
/// cancellation and any producer or response identity refusal.
const fn is_terminal_build_error(error: &SearchError) -> bool {
    matches!(
        error,
        SearchError::Cancelled { .. } | SearchError::UnverifiableRemoteSpace { .. }
    )
}

/// Embed `texts` for one tier: one vector or one ordinary failure per input,
/// in input order. A terminal failure is returned as `Err` (GH #57).
///
/// A producer whose bound batch binds what its singles would
/// ([`Embedder::bound_batch_is_native`]) gets the texts as one
/// `embed_batch_bound` call; a failed batch is split in halves through that
/// same operation down to single inputs, so one bad input fails alone and at
/// most `2 * texts.len() - 1` requests are made. Every other producer, and the
/// explicit legacy unidentified path, keeps one call per input.
async fn embed_build_texts(
    cx: &Cx,
    embedder: &dyn Embedder,
    identity: Option<&EmbeddingIdentityBundleV1>,
    tier: &'static str,
    texts: &[&str],
    metrics_exporter: Option<&Arc<dyn MetricsExporter>>,
) -> SearchResult<Vec<SearchResult<Vec<f32>>>> {
    if texts.is_empty() {
        return Ok(Vec::new());
    }
    let Some(expected) = identity.filter(|_| embedder.bound_batch_is_native()) else {
        let mut results = Vec::with_capacity(texts.len());
        for text in texts {
            let started = Instant::now();
            match embed_build_document(cx, embedder, identity, tier, text).await {
                Ok(values) => {
                    let duration_ms = started.elapsed().as_secs_f64() * 1000.0;
                    export_embedding_completed(metrics_exporter, embedder, 1, duration_ms);
                    results.push(Ok(values));
                }
                Err(error) if is_terminal_build_error(&error) => return Err(error),
                Err(error) => results.push(Err(error)),
            }
        }
        return Ok(results);
    };
    let mut results: Vec<Option<SearchResult<Vec<f32>>>> =
        std::iter::repeat_with(|| None).take(texts.len()).collect();
    // A work stack of index ranges; the right half is pushed first so the
    // left half is embedded first and requests stay in input order.
    let mut pending = Vec::new();
    pending.push(0..texts.len());
    while let Some(range) = pending.pop() {
        match embed_build_bound_batch(
            cx,
            embedder,
            expected,
            tier,
            &texts[range.clone()],
            metrics_exporter,
        )
        .await
        {
            Ok(vectors) => {
                for (slot, values) in range.zip(vectors) {
                    results[slot] = Some(Ok(values));
                }
            }
            Err(error) if is_terminal_build_error(&error) => return Err(error),
            Err(error) if range.len() == 1 => results[range.start] = Some(Err(error)),
            Err(error) => {
                tracing::debug!(
                    tier,
                    batch_size = range.len(),
                    error = %error,
                    "bound embedding batch failed; splitting it with the same producer"
                );
                let middle = range.start + range.len() / 2;
                pending.push(middle..range.end);
                pending.push(range.start..middle);
            }
        }
    }
    Ok(results
        .into_iter()
        .map(|result| result.expect("every input slot resolves exactly once"))
        .collect())
}

/// One `embed_batch_bound` call under the admitted identity: the producer is
/// checked before and after inference (before any retry decision), every
/// response must carry the admitted identity (else terminal), and the batch
/// is admitted only when its cardinality and every value validate.
async fn embed_build_bound_batch(
    cx: &Cx,
    embedder: &dyn Embedder,
    expected: &EmbeddingIdentityBundleV1,
    tier: &'static str,
    texts: &[&str],
    metrics_exporter: Option<&Arc<dyn MetricsExporter>>,
) -> SearchResult<Vec<Vec<f32>>> {
    validate_build_producer(cx, embedder, Some(expected), tier)?;
    let completion_phase = match tier {
        "fast" => "fast document embedding completion",
        _ => "quality document embedding completion",
    };
    let started = Instant::now();
    let response =
        await_build_inference(cx, completion_phase, embedder.embed_batch_bound(cx, texts)).await;
    let bound = finish_build_inference(cx, embedder, Some(expected), tier, response)?;
    // A foreign producer response is terminal even when its cardinality is
    // also malformed. Splitting on length first would discard that refusal
    // and let a provider answer the single-input retries under another space.
    if bound.iter().any(|response| &response.identity != expected) {
        return Err(SearchError::UnverifiableRemoteSpace {
            producer: format!("index_builder.{tier}"),
            reason: "embedding response does not carry the admitted producer identity".to_owned(),
        });
    }
    if bound.len() != texts.len() {
        return Err(SearchError::EmbeddingFailed {
            model: embedder.id().to_owned(),
            source: format!(
                "bound batch returned {} outputs for {} inputs",
                bound.len(),
                texts.len()
            )
            .into(),
        });
    }
    for response in &bound {
        response.validate()?;
    }
    let duration_ms = started.elapsed().as_secs_f64() * 1000.0;
    export_embedding_completed(metrics_exporter, embedder, texts.len(), duration_ms);
    Ok(bound.into_iter().map(|response| response.values).collect())
}

fn build_checkpoint(cx: &Cx, phase: &'static str) -> SearchResult<()> {
    cx.checkpoint().map_err(|error| SearchError::Cancelled {
        phase: phase.to_owned(),
        reason: cx
            .cancel_reason()
            .map_or_else(|| error.to_string(), |reason| reason.to_string()),
    })
}

fn export_error(metrics_exporter: Option<&Arc<dyn MetricsExporter>>, error: &SearchError) {
    if let Some(exporter) = metrics_exporter {
        exporter.on_error(error);
    }
}

fn export_embedding_completed(
    metrics_exporter: Option<&Arc<dyn MetricsExporter>>,
    embedder: &dyn Embedder,
    batch_size: usize,
    duration_ms: f64,
) {
    let Some(exporter) = metrics_exporter else {
        return;
    };
    let payload = EmbeddingMetrics {
        embedder_id: embedder.id().to_owned(),
        batch_size,
        duration_ms,
        dimension: embedder.dimension(),
        is_semantic: embedder.is_semantic(),
    };
    exporter.on_embedding_completed(&payload);
}

fn export_index_updated(
    metrics_exporter: Option<&Arc<dyn MetricsExporter>>,
    doc_count: usize,
    index_size_bytes: u64,
    updated_docs: usize,
) {
    let Some(exporter) = metrics_exporter else {
        return;
    };
    let payload = IndexMetrics {
        doc_count,
        index_size_bytes,
        updated_docs,
        staleness_detected: false,
    };
    exporter.on_index_updated(&payload);
}

fn compute_size_breakdown(data_dir: &Path) -> IndexSizeBreakdown {
    let fast_path = data_dir.join(VECTOR_INDEX_FAST_FILENAME);
    let fallback_path = data_dir.join(VECTOR_INDEX_FALLBACK_FILENAME);
    let quality_path = data_dir.join(VECTOR_INDEX_QUALITY_FILENAME);

    let vector_fast = if fast_path.exists() {
        file_size_bytes(&fast_path)
    } else {
        file_size_bytes(&fallback_path)
    };
    let vector_quality = file_size_bytes(&quality_path);
    let lexical = dir_size_bytes(&data_dir.join("lexical"));

    IndexSizeBreakdown {
        total: vector_fast
            .saturating_add(vector_quality)
            .saturating_add(lexical),
        vector_fast,
        vector_quality,
        lexical,
    }
}

/// Recursive byte size of a directory tree; 0 when the directory is absent.
fn dir_size_bytes(dir: &Path) -> u64 {
    let Ok(metadata) = std::fs::symlink_metadata(dir) else {
        return 0;
    };
    if !is_plain_lexical_directory(&metadata) {
        return 0;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return 0;
    };
    entries.filter_map(Result::ok).fold(0, |acc, entry| {
        // DirEntry::metadata does not follow a symlink to another corpus.
        let Ok(metadata) = entry.metadata() else {
            return acc;
        };
        let size = if metadata.is_file() {
            metadata.len()
        } else if is_plain_lexical_directory(&metadata) {
            dir_size_bytes(&entry.path())
        } else {
            0
        };
        acc.saturating_add(size)
    })
}

/// The lexical engine admitted when reopening a persisted facade index.
///
/// [`Self::Quill`] is the default facade authority. [`Self::TantivyOracle`]
/// is an explicitly selected rollback/oracle reader; it never means that the
/// default `lexical` facade alias resolved to Tantivy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LexicalReaderBackend {
    /// The default Quill lexical reader.
    Quill,
    /// The explicit Tantivy oracle or accepted rollback reader.
    TantivyOracle,
}

/// The opened arms of a hybrid index directory (bd-8nqz.3).
#[derive(Clone)]
pub struct HybridIndexParts {
    /// Two-tier vector index.
    pub vectors: Arc<TwoTierIndex>,
    /// Active lexical reader for `<dir>/lexical`, when one exists and a
    /// lexical backend is compiled in.
    pub lexical: Option<Arc<dyn LexicalRead>>,
    /// Actual lexical engine behind [`Self::lexical`].
    ///
    /// A caller that requires Quill's semantic behavior can fail closed when
    /// this is [`Some(LexicalReaderBackend::TantivyOracle)`]. It is `None`
    /// exactly when [`Self::lexical`] is absent.
    pub lexical_backend: Option<LexicalReaderBackend>,
}

impl HybridIndexParts {
    /// Construct a searcher with the reopened lexical arm and all available
    /// semantic tiers. The searcher inherits the index's configuration.
    /// Producer admission runs before this returns and again for each query.
    /// For an unstamped legacy tier, construction also checks a concrete
    /// stored model ID against the configured producer's operational ID.
    ///
    /// # Errors
    ///
    /// Returns an error if the selected producers cannot search the persisted
    /// generation, the search configuration is invalid, or the caller cancels.
    pub fn into_searcher(self, cx: &Cx, stack: &EmbedderStack) -> SearchResult<TwoTierSearcher> {
        let config = self.vectors.config().clone();
        let has_quality = self.vectors.has_quality_index();
        let mut searcher = TwoTierSearcher::new(self.vectors, stack.fast_arc(), config);
        if has_quality && let Some(quality) = stack.quality_arc() {
            searcher = searcher.with_quality_embedder(quality);
        }
        if let Some(lexical) = self.lexical {
            searcher = searcher.with_lexical(lexical);
        }
        searcher.validate_semantic_producers(cx)?;
        Ok(searcher)
    }
}

impl std::fmt::Debug for HybridIndexParts {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HybridIndexParts")
            .field("has_lexical", &self.lexical.is_some())
            .field("lexical_backend", &self.lexical_backend)
            .finish_non_exhaustive()
    }
}

fn is_hash_generation_id(embedder_id: &str) -> bool {
    frankensearch_core::is_hash_generation_id(embedder_id)
}

/// Requires metadata obtained without following the lexical path's last component.
fn is_plain_lexical_directory(metadata: &std::fs::Metadata) -> bool {
    if !metadata.is_dir() {
        return false;
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;

        // Junctions are directory reparse points even when FileType does not
        // classify them as symlinks. Keep the same no-follow root policy as Quill.
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;
        if metadata.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
            return false;
        }
    }
    true
}

#[cfg(any(feature = "quill", feature = "lexical-tantivy"))]
fn require_lexical_only_root(dir: &Path) -> SearchResult<()> {
    for name in [
        VECTOR_INDEX_FAST_FILENAME,
        VECTOR_INDEX_FALLBACK_FILENAME,
        VECTOR_INDEX_QUALITY_FILENAME,
    ] {
        let path = dir.join(name);
        match std::fs::symlink_metadata(&path) {
            Ok(_) => {
                return Err(SearchError::InvalidConfig {
                    field: "data_dir".to_owned(),
                    value: path.display().to_string(),
                    reason: "existing vector tier requires a full index rebuild".to_owned(),
                });
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(error.into()),
        }
    }
    Ok(())
}

fn has_lexical_directory(dir: &Path) -> SearchResult<bool> {
    // Inspect without following the final component. A dangling link or a
    // non-directory obstruction is distinct from a genuinely absent arm.
    match std::fs::symlink_metadata(dir) {
        Ok(metadata) if is_plain_lexical_directory(&metadata) => Ok(true),
        Ok(_) => Err(SearchError::InvalidConfig {
            field: "data_dir/lexical".to_owned(),
            value: "non-directory".to_owned(),
            reason: "the lexical path must be a directory without a symlink or reparse point"
                .to_owned(),
        }),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(error.into()),
    }
}

/// Open only the persisted keyword index under `data_dir/lexical`.
///
/// Use this for keyword searches while vector files or embedding models are
/// unavailable. Opening inspects only the lexical layout, takes no writer
/// lock, and returns the selected reader and its actual engine. With Quill
/// enabled, blue-green roots follow their published engine selection.
///
/// # Errors
///
/// Returns an error for cancellation, missing or unusable keyword data,
/// an unsupported engine, or an obstructed or symlinked lexical directory.
#[cfg(any(feature = "quill", feature = "lexical-tantivy"))]
pub async fn open_lexical(
    cx: &Cx,
    data_dir: impl AsRef<Path>,
) -> SearchResult<(Arc<dyn LexicalRead>, LexicalReaderBackend)> {
    build_checkpoint(cx, "lexical index open")?;
    let dir = data_dir.as_ref().join("lexical");
    let reader = if has_lexical_directory(&dir)? {
        open_lexical_reader(cx, &dir).await?
    } else {
        None
    };
    build_checkpoint(cx, "lexical index opened")?;
    reader.ok_or_else(|| SearchError::InvalidConfig {
        field: "data_dir/lexical".to_owned(),
        value: dir.display().to_string(),
        reason: "no persisted lexical index at this location".to_owned(),
    })
}

/// Open every arm of an index directory produced by [`IndexBuilder`].
///
/// The advertised hybrid flow used to build lexical data and then construct
/// a searcher without attaching it; this helper makes the correct wiring the
/// ergonomic default:
///
/// ```rust,ignore
/// let parts = open_hybrid(&cx, "./my_index", TwoTierConfig::default()).await?;
/// let searcher = parts.into_searcher(&cx, &stack)?;
/// ```
///
/// # Errors
///
/// Returns an error when the vector index cannot be opened, when the fast
/// tier carries a hash-embedder identity (that generation is not a hybrid
/// semantic product), or when a lexical directory exists but its index
/// fails to open (a corrupt lexical arm is reported, never silently
/// dropped). With a lexical backend compiled in, an existing non-directory
/// or symlink/reparse point at the lexical path is refused before opening the
/// vector tier; filesystem inspection errors are propagated. A missing lexical
/// directory yields `lexical: None` and `lexical_backend: None`, as does a build without
/// a lexical backend compiled in. When the arm is present,
/// `lexical_backend` records whether it is the default Quill reader or an
/// explicit Tantivy oracle/rollback reader. Direct Tantivy indexes require
/// `lexical-tantivy` (also enabled by `cass-compat`); blue-green lexical roots
/// require `quill` for layout selection. Readers acquire no lexical writer lock.
/// Cancellation is checked before filesystem access and before returning the
/// opened arms.
pub async fn open_hybrid(
    cx: &Cx,
    data_dir: impl AsRef<Path>,
    config: TwoTierConfig,
) -> SearchResult<HybridIndexParts> {
    build_checkpoint(cx, "hybrid index open")?;
    let data_dir = data_dir.as_ref();
    let lexical_dir = data_dir.join("lexical");
    // Check before vector opening, which can recover legacy WALs. Builds
    // without a lexical backend deliberately skip inspection of this arm.
    let has_lexical = cfg!(any(feature = "quill", feature = "lexical-tantivy"))
        && has_lexical_directory(&lexical_dir)?;
    let vectors = Arc::new(TwoTierIndex::open(data_dir, config)?);
    if is_hash_generation_id(vectors.fast_embedder_id()) {
        return Err(SearchError::EmbedderUnavailable {
            model: vectors.fast_embedder_id().to_owned(),
            reason: "open_hybrid refuses hash-identity generations; rebuild with a semantic \
                     embedder, or open TwoTierIndex directly for explicit hash control"
                .to_owned(),
        });
    }

    let (lexical, lexical_backend) = if has_lexical {
        open_lexical_reader(cx, &lexical_dir).await?
    } else {
        None
    }
    .unzip();
    build_checkpoint(cx, "hybrid index opened")?;

    Ok(HybridIndexParts {
        vectors,
        lexical,
        lexical_backend,
    })
}

/// Open the default synchronous product for exactly admitted FSVI v2 tiers.
///
/// Unlike [`open_hybrid`], this opener requires the caller's v2 identity
/// bindings because a v2 artifact has no legitimate path-only open. It
/// performs the same admitted-product open used by the shipping index API,
/// then routes the retained owners through the in-memory synchronous product
/// and its optional generation-keyed residual cache. A missing, corrupt, or
/// unavailable cache leaves the exact flat scan selected; it does not select a
/// different retrieval algorithm.
///
/// `residual_cache_dir` is shared safely by both tiers because cache artifact
/// names are generation-keyed. It need not exist: an unavailable optional cache
/// is a flat-exact fallback rather than an opening error.
///
/// # Errors
///
/// Returns exact v2 admission errors, including a missing quality binding for a
/// configured quality path, plus source-vector loading errors from the
/// synchronous product.
pub fn open_admitted_v2_sync_with_residual_sidecar_cache(
    paths: &TwoTierIndexPaths,
    fast_binding: &FsviV2IdentityBinding,
    quality_binding: Option<&FsviV2IdentityBinding>,
    residual_cache_dir: impl AsRef<Path>,
    config: TwoTierConfig,
) -> SearchResult<SyncTwoTierSearcher> {
    // This opener consumes only retained admitted FSVI owners to construct the
    // in-memory exact product. Strip optional ANN paths before `TwoTierIndex`
    // assembly: otherwise its `ann` path can build and persist HNSW sidecars
    // that are immediately discarded with this temporary owner container.
    // Fast/quality index paths remain intact, so exact tier admission,
    // cross-tier publication validation, and identity checks are unchanged.
    let mut owner_paths = TwoTierIndexPaths::new(paths.fast_index().to_path_buf());
    if let Some(quality_path) = paths.quality_index() {
        owner_paths = owner_paths.with_quality_index(quality_path.to_path_buf());
    }
    let admitted = TwoTierIndex::open_admitted_v2_with_paths(
        &owner_paths,
        config.clone(),
        fast_binding,
        quality_binding,
    )?;
    let fast_source = admitted
        .fast_admitted_owner()
        .ok_or_else(|| SearchError::InvalidConfig {
            field: "admitted_v2.fast_owner".to_owned(),
            value: paths.fast_index().display().to_string(),
            reason: "exact v2 product open did not retain its fast owner".to_owned(),
        })?;
    let cache_dir = residual_cache_dir.as_ref();
    let quality_source = admitted
        .quality_admitted_owner()
        .map(|source| (source, cache_dir));
    SyncTwoTierSearcher::from_admitted_v2_with_residual_sidecar_cache(
        fast_source,
        cache_dir,
        quality_source,
        config,
    )
}

#[cfg(feature = "quill")]
async fn open_lexical_reader(
    cx: &Cx,
    dir: &Path,
) -> SearchResult<Option<(Arc<dyn LexicalRead>, LexicalReaderBackend)>> {
    // bd-8nqz.2: the Quill path stays bound to the lexical *root*, not the
    // engine child selected during this call. `RootBoundQuillSearchIndex`
    // validates CURRENT before its atomic refresh swap, so a future refresh
    // can follow a later Quill publication without ever mutating this root.
    let layout = inspect_lexical_layout(dir).map_err(|source| SearchError::SubsystemError {
        subsystem: "facade.lexical.layout",
        source: Box::new(source),
    })?;
    match layout {
        LexicalLayout::Empty => Ok(None),
        // NOTE: deliberately two arms, not an or-pattern — `pointer` is only
        // bound in the BlueGreen variant, so `DirectQuill | BlueGreen {..} if
        // pointer.engine() == ...` is E0408 (pointer not bound in all
        // patterns) whenever this fn is compiled (feature "quill" enabled by
        // downstream workspaces such as mcp_agent_mail_rust).
        LexicalLayout::DirectQuill => {
            let index = RootBoundQuillSearchIndex::open(cx, dir, QuillConfig::default()).await?;
            Ok(Some((Arc::new(index), LexicalReaderBackend::Quill)))
        }
        LexicalLayout::BlueGreen { ref pointer, .. }
            if pointer.engine() == BlueGreenEngine::Quill =>
        {
            let index = RootBoundQuillSearchIndex::open(cx, dir, QuillConfig::default()).await?;
            Ok(Some((Arc::new(index), LexicalReaderBackend::Quill)))
        }
        #[cfg(feature = "lexical-tantivy")]
        LexicalLayout::DirectTantivy => {
            let index = TantivyIndex::open_read_only(dir)?;
            Ok(Some((Arc::new(index), LexicalReaderBackend::TantivyOracle)))
        }
        #[cfg(feature = "lexical-tantivy")]
        LexicalLayout::BlueGreen { ref pointer, .. }
            if pointer.engine() == BlueGreenEngine::Tantivy =>
        {
            let index = TantivyIndex::open_read_only(&pointer.engine_dir(dir))?;
            Ok(Some((Arc::new(index), LexicalReaderBackend::TantivyOracle)))
        }
        ref layout => Err(SearchError::InvalidConfig {
            field: "data_dir/lexical".to_owned(),
            value: dir.display().to_string(),
            reason: format!(
                "lexical layout is {}, which this build cannot open",
                layout.label()
            ),
        }),
    }
}

#[cfg(all(feature = "lexical-tantivy", not(feature = "quill")))]
async fn open_lexical_reader(
    _cx: &Cx,
    dir: &Path,
) -> SearchResult<Option<(Arc<dyn LexicalRead>, LexicalReaderBackend)>> {
    inspect_direct_tantivy_directory(dir)?;
    let index = TantivyIndex::open_read_only(dir)?;
    Ok(Some((Arc::new(index), LexicalReaderBackend::TantivyOracle)))
}

#[cfg(not(any(feature = "quill", feature = "lexical-tantivy")))]
async fn open_lexical_reader(
    _cx: &Cx,
    _dir: &Path,
) -> SearchResult<Option<(Arc<dyn LexicalRead>, LexicalReaderBackend)>> {
    Ok(None)
}

#[cfg(any(feature = "quill", feature = "lexical-tantivy"))]
struct PreparedLexicalIndex<I> {
    index: I,
    replacement: bool,
    stale_ids: Vec<String>,
}

#[cfg(any(feature = "quill", feature = "lexical-tantivy"))]
impl<I> PreparedLexicalIndex<I> {
    fn new(
        index: I,
        mut previous_ids: Vec<String>,
        documents: &[IndexableDocument],
    ) -> SearchResult<Self> {
        let replacement = !previous_ids.is_empty();
        if replacement {
            let mut incoming_ids = std::collections::HashSet::with_capacity(documents.len());
            for document in documents {
                if document.id.is_empty() || !incoming_ids.insert(document.id.as_str()) {
                    return Err(SearchError::InvalidConfig {
                        field: "documents.id".to_owned(),
                        value: document.id.clone(),
                        reason: "corpus replacement requires unique, nonempty document IDs"
                            .to_owned(),
                    });
                }
            }
            previous_ids.retain(|id| !incoming_ids.contains(id.as_str()));
        }
        Ok(Self {
            index,
            replacement,
            stale_ids: previous_ids,
        })
    }
}

#[cfg(any(feature = "quill", feature = "lexical-tantivy"))]
fn lexical_replacement_error(detail: String) -> SearchError {
    SearchError::SubsystemError {
        subsystem: "facade.lexical.replacement",
        source: Box::new(std::io::Error::new(std::io::ErrorKind::InvalidData, detail)),
    }
}

#[cfg(any(feature = "quill", feature = "lexical-tantivy"))]
fn lexical_replacement_receipt(
    index: &dyn LexicalRead,
    backend: &'static str,
    data_dir: &Path,
    attempted: usize,
    generation: u64,
) -> SearchResult<LexicalArmReceipt> {
    let actual = index.doc_count()?;
    if actual != attempted {
        return Err(lexical_replacement_error(format!(
            "{} contains {actual} documents after replacement with {attempted}",
            data_dir.display()
        )));
    }
    Ok(LexicalArmReceipt {
        backend,
        path: data_dir.to_path_buf(),
        attempted,
        indexed: attempted,
        errors: Vec::new(),
        generation: Some(generation),
        published: true,
    })
}

#[cfg(feature = "quill")]
async fn prepare_quill_lexical_index(
    cx: &Cx,
    data_dir: &Path,
    create_if_empty: bool,
    documents: &[IndexableDocument],
) -> SearchResult<Option<PreparedLexicalIndex<QuillIndex>>> {
    build_checkpoint(cx, "Quill lexical index initialization")?;
    // bd-8nqz.2: never initialize Quill on top of a foreign, damaged,
    // blue-green, or ambiguous layout — MANIFEST absence is NOT emptiness.
    // Existing indexes are opened, never recreated if they disappear between
    // layout inspection and writer admission.
    let existing =
        match inspect_lexical_layout(data_dir).map_err(|source| SearchError::SubsystemError {
            subsystem: "facade.lexical.layout",
            source: Box::new(source),
        })? {
            LexicalLayout::Empty if !create_if_empty => return Ok(None),
            LexicalLayout::Empty => false,
            LexicalLayout::DirectQuill => true,
            layout => {
                return Err(SearchError::InvalidConfig {
                    field: "data_dir/lexical".to_owned(),
                    value: data_dir.display().to_string(),
                    reason: format!(
                        "refusing to initialize Quill over a {} lexical layout; \
                     inspect or repair the directory first",
                        layout.label()
                    ),
                });
            }
        };

    let config = QuillConfig {
        bulk_load_mode: true,
        ..QuillConfig::default()
    };

    #[cfg(feature = "durability")]
    let lexical = {
        let protector = FileProtector::with_default_codec(DurabilityConfig::default())?;
        if existing {
            QuillIndex::open_durable(cx, data_dir, config, protector).await?
        } else {
            QuillIndex::create_durable(cx, data_dir, config, protector).await?
        }
    };
    #[cfg(not(feature = "durability"))]
    let lexical = if existing {
        QuillIndex::open(cx, data_dir, config).await?
    } else {
        QuillIndex::create(cx, data_dir, config).await?
    };
    build_checkpoint(cx, "Quill lexical writer admission")?;
    // Enumerate the complete live corpus while retaining the admitted writer,
    // before any vector publication. Match-all includes documents with no
    // indexed terms and skips sparse global-ID holes and tombstones.
    let snapshot = lexical.search_snapshot()?;
    let mut previous_ids = Vec::new();
    for global_id in lexical.collect_docids(cx, "*")? {
        build_checkpoint(cx, "Quill lexical replacement admission")?;
        let id = snapshot.materialize_document_id(global_id).ok_or_else(|| {
            lexical_replacement_error(format!(
                "cannot materialize incumbent Quill document {global_id}"
            ))
        })?;
        previous_ids.push(id.to_string());
    }
    if u64::try_from(previous_ids.len()).ok() != Some(snapshot.live_doc_count()) {
        return Err(lexical_replacement_error(
            "Quill incumbent enumeration does not match the admitted live corpus".to_owned(),
        ));
    }
    Ok(Some(PreparedLexicalIndex::new(
        lexical,
        previous_ids,
        documents,
    )?))
}

#[cfg(feature = "quill")]
async fn build_lexical_index(
    cx: &Cx,
    data_dir: &Path,
    documents: &[IndexableDocument],
    prepared: PreparedLexicalIndex<QuillIndex>,
) -> SearchResult<LexicalArmReceipt> {
    build_checkpoint(cx, "Quill lexical document indexing")?;
    let PreparedLexicalIndex {
        index: lexical,
        replacement,
        stale_ids,
    } = prepared;

    if replacement {
        // The whole batch must succeed: an updated vector must never be
        // reported as successfully rebuilt beside a rejected old lexical body.
        if stale_ids.is_empty() {
            lexical.upsert_documents(cx, documents).await?;
        } else {
            // Publish incoming rows and omitted-ID tombstones as one corpus.
            // Even a budget-triggered seal publishes the complete mutation set.
            let removed: Vec<_> = stale_ids.iter().map(String::as_str).collect();
            lexical
                .apply_disjoint_mutations_visible(cx, documents, &removed)
                .await?;
        }
        build_checkpoint(cx, "Quill lexical replacement publication")?;
        let snapshot = lexical.finish_bulk_load(cx).await?;
        build_checkpoint(cx, "Quill lexical replacement complete")?;
        return lexical_replacement_receipt(
            &lexical,
            "quill",
            data_dir,
            documents.len(),
            snapshot.loaded_manifest().manifest.generation,
        );
    }

    // Per-document indexing so one rejected document (duplicate id, oversized
    // field) cannot silently void the whole arm; failures land in the
    // receipt, not in an aggregate error.
    let mut indexed = 0usize;
    let mut errors: Vec<(String, String)> = Vec::new();
    let mut source_ids = HashSet::with_capacity(documents.len());
    let mut documents_iter = documents.iter();
    while let Some(document) = documents_iter.next() {
        build_checkpoint(cx, "Quill lexical document indexing")?;
        // A failed lexical insertion does not claim a live Quill ID. Reserve
        // the source ID anyway: later duplicates must not replace that body
        // beside vectors already accepted for the first source document.
        if let Err(error) = admit_build_source(&mut source_ids, &document.id) {
            errors.push((document.id.clone(), error.to_string()));
            continue;
        }
        match lexical.index_document(cx, document).await {
            Ok(()) => indexed += 1,
            // Cancellation is a caller contract, not a document defect: abort
            // the build with the typed error instead of laundering it into
            // the receipt and spinning the recovery machinery.
            Err(error @ frankensearch_quill::QuillIndexError::Cancelled { .. }) => {
                return Err(error.into());
            }
            Err(error) => {
                tracing::warn!(
                    doc_id = %document.id,
                    error = %error,
                    "lexical indexing failed for document"
                );
                errors.push((document.id.clone(), error.to_string()));
                // A failed batch arms Quill's fail-closed retry guard: the
                // batch is ambiguous until a commit reconciles its accepted
                // prefix (Quill contract test: successful_sealed_batches_
                // compose_but_failed_batches_require_commit_retry). Reconcile
                // so one rejected document cannot void the rest of the arm.
                match lexical.commit(cx).await {
                    Ok(_) => {}
                    Err(error @ frankensearch_quill::QuillIndexError::Cancelled { .. }) => {
                        return Err(error.into());
                    }
                    Err(recovery_error) => {
                        tracing::warn!(
                            error = %recovery_error,
                            "lexical writer recovery failed; remaining documents skipped"
                        );
                        // Exact accounting: every unattempted document is recorded,
                        // never silently dropped.
                        for skipped in documents_iter {
                            errors.push((
                                skipped.id.clone(),
                                format!(
                                    "skipped: lexical writer recovery failed after prior \
                                     error: {recovery_error}"
                                ),
                            ));
                        }
                        break;
                    }
                }
            }
        }
    }
    build_checkpoint(cx, "Quill lexical publication")?;
    let snapshot = lexical.finish_bulk_load(cx).await?;
    build_checkpoint(cx, "Quill lexical publication complete")?;
    Ok(LexicalArmReceipt {
        backend: "quill",
        path: data_dir.to_path_buf(),
        attempted: documents.len(),
        indexed,
        errors,
        generation: Some(snapshot.loaded_manifest().manifest.generation),
        published: true,
    })
}

#[cfg(feature = "lexical-tantivy")]
fn inspect_direct_tantivy_directory(data_dir: &Path) -> SearchResult<bool> {
    let map_io_error = |source| SearchError::SubsystemError {
        subsystem: "tantivy",
        source: Box::new(source),
    };
    let entries = match std::fs::read_dir(data_dir) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(error) => return Err(map_io_error(error)),
    };
    let mut nonempty = false;
    for entry in entries {
        let entry = entry.map_err(map_io_error)?;
        let name = entry.file_name();
        if name == "MANIFEST" || name == "MANIFEST.prev" || name == "CURRENT" {
            return Err(SearchError::InvalidConfig {
                field: "data_dir/lexical".to_owned(),
                value: data_dir.display().to_string(),
                reason: "direct Tantivy conflicts with Quill or blue-green lexical markers"
                    .to_owned(),
            });
        }
        nonempty = true;
    }
    Ok(nonempty)
}

#[cfg(feature = "lexical-tantivy")]
fn prepare_tantivy_lexical_index(
    data_dir: &Path,
    documents: &[IndexableDocument],
) -> SearchResult<PreparedLexicalIndex<TantivyIndex>> {
    if let Some(index) = prepare_existing_tantivy_lexical_index(data_dir, documents)? {
        return Ok(index);
    }
    let writer = TantivyIndex::create(data_dir)?;
    prepare_admitted_tantivy_writer(writer, data_dir, documents)
}

#[cfg(feature = "lexical-tantivy")]
fn prepare_existing_tantivy_lexical_index(
    data_dir: &Path,
    documents: &[IndexableDocument],
) -> SearchResult<Option<PreparedLexicalIndex<TantivyIndex>>> {
    if !inspect_direct_tantivy_directory(data_dir)? {
        return Ok(None);
    }
    let reader = TantivyIndex::open_read_only(data_dir)?;
    validate_tantivy_adapter_schema(&reader, data_dir)?;
    drop(reader);
    // `open`, unlike `create`, cannot initialize a new format over foreign or
    // damaged content. Retain its writer through embedding: a read-only probe
    // would admit an existing writer conflict until after vector publication.
    let writer = TantivyIndex::open(data_dir)?;
    prepare_admitted_tantivy_writer(writer, data_dir, documents).map(Some)
}

#[cfg(feature = "lexical-tantivy")]
fn prepare_admitted_tantivy_writer(
    writer: TantivyIndex,
    data_dir: &Path,
    documents: &[IndexableDocument],
) -> SearchResult<PreparedLexicalIndex<TantivyIndex>> {
    // Creation can open a generation installed since the empty-directory
    // probe. Derive replacement IDs from the writer we actually acquired.
    validate_tantivy_adapter_schema(&writer, data_dir)?;
    let previous_ids = writer
        .all_doc_ids()?
        .into_iter()
        .map(|id| id.to_string())
        .collect();
    PreparedLexicalIndex::new(writer, previous_ids, documents)
}

#[cfg(feature = "lexical-tantivy")]
fn validate_tantivy_adapter_schema(index: &TantivyIndex, data_dir: &Path) -> SearchResult<()> {
    use frankensearch_lexical::tantivy_crate::schema::{
        FAST, FieldType, IndexRecordOption, STORED, STRING, TextFieldIndexing, TextOptions,
    };

    // The adapter addresses these four fields by their original numeric slots.
    // Merely opening Tantivy metadata does not validate those slots or options.
    let searchable_text = TextOptions::default()
        .set_indexing_options(
            TextFieldIndexing::default()
                .set_tokenizer("frankensearch_default")
                .set_index_option(IndexRecordOption::WithFreqsAndPositions),
        )
        .set_stored();
    let expected = [
        ("id", STRING | STORED),
        ("content", searchable_text.clone()),
        ("title", searchable_text),
        ("metadata_json", TextOptions::default().set_stored()),
    ];
    let schema = index.index_handle().schema();
    let mut fields = schema.fields();
    let mismatch = || SearchError::InvalidConfig {
        field: "data_dir/lexical.schema".to_owned(),
        value: data_dir.display().to_string(),
        reason: "existing Tantivy schema is incompatible with the frankensearch adapter".to_owned(),
    };
    for (name, options) in expected {
        let Some((_, entry)) = fields.next() else {
            return Err(mismatch());
        };
        if entry.name() != name || entry.field_type() != &FieldType::Str(options) {
            return Err(mismatch());
        }
    }
    // The adapter resolves `ord` by name, and deliberately supports the older
    // schema without it. Unrelated extra fields do not change the four slots.
    if let Ok(ord) = schema.get_field("ord")
        && schema.get_field_entry(ord).field_type() != &FieldType::U64((FAST | STORED).into())
    {
        return Err(mismatch());
    }
    Ok(())
}

#[cfg(feature = "lexical-tantivy")]
async fn build_tantivy_lexical_index(
    cx: &Cx,
    data_dir: &Path,
    documents: &[IndexableDocument],
    prepared: PreparedLexicalIndex<TantivyIndex>,
) -> SearchResult<LexicalArmReceipt> {
    use frankensearch_core::traits::LexicalWrite;

    build_checkpoint(cx, "Tantivy lexical index initialization")?;
    let PreparedLexicalIndex {
        index: lexical,
        replacement,
        stale_ids,
    } = prepared;
    if replacement {
        lexical.index_documents(cx, documents).await?;
        build_checkpoint(cx, "Tantivy lexical replacement publication")?;
        let stale_ids: Vec<_> = stale_ids.iter().map(String::as_str).collect();
        let opstamp = lexical.commit_with_deletions(cx, &stale_ids).await?;
        build_checkpoint(cx, "Tantivy lexical replacement complete")?;
        return lexical_replacement_receipt(
            &lexical,
            "tantivy",
            data_dir,
            documents.len(),
            opstamp,
        );
    }
    let mut indexed = 0usize;
    let mut errors: Vec<(String, String)> = Vec::new();
    let mut source_ids = HashSet::with_capacity(documents.len());
    for document in documents {
        build_checkpoint(cx, "Tantivy lexical document indexing")?;
        // Tantivy's lower-level writer upserts. The facade's source ownership
        // is first-wins, as in Quill: a later duplicate must not replace the
        // lexical body while the vector arm retains (or failed) the first one.
        if let Err(error) = admit_build_source(&mut source_ids, &document.id) {
            errors.push((document.id.clone(), error.to_string()));
            continue;
        }
        match lexical
            .index_documents(cx, std::slice::from_ref(document))
            .await
        {
            Ok(()) => indexed += 1,
            Err(error @ SearchError::Cancelled { .. }) => return Err(error),
            Err(error) => {
                tracing::warn!(
                    doc_id = %document.id,
                    error = %error,
                    "lexical indexing failed for document"
                );
                errors.push((document.id.clone(), error.to_string()));
            }
        }
    }
    build_checkpoint(cx, "Tantivy lexical publication")?;
    let opstamp = lexical.commit_with_deletions(cx, &[]).await?;
    build_checkpoint(cx, "Tantivy lexical publication complete")?;
    Ok(LexicalArmReceipt {
        backend: "tantivy",
        path: data_dir.to_path_buf(),
        attempted: documents.len(),
        indexed,
        errors,
        generation: Some(opstamp),
        published: true,
    })
}

#[cfg(feature = "durability")]
fn protect_durability_sidecars(data_dir: &Path) -> SearchResult<()> {
    let protector = FsviProtector::with_default_codec(DurabilityConfig::default())?;

    let fast_path = {
        let dedicated = data_dir.join(VECTOR_INDEX_FAST_FILENAME);
        if dedicated.exists() {
            dedicated
        } else {
            data_dir.join(VECTOR_INDEX_FALLBACK_FILENAME)
        }
    };
    if fast_path.exists() {
        protector.protect_atomic(&fast_path)?;
    }

    let quality_path = data_dir.join(VECTOR_INDEX_QUALITY_FILENAME);
    if quality_path.exists() {
        protector.protect_atomic(&quality_path)?;
    }

    Ok(())
}

fn file_size_bytes(path: &Path) -> u64 {
    std::fs::metadata(path).map_or(0, |metadata| metadata.len())
}

impl std::fmt::Debug for IndexBuilder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IndexBuilder")
            .field("data_dir", &self.data_dir)
            .field("doc_count", &self.documents.len())
            .field("batch_size", &self.batch_size)
            .field("has_embedder_stack", &self.embedder_stack.is_some())
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    #[cfg(not(any(feature = "lexical", feature = "quill")))]
    use asupersync::types::CancelKind;
    #[cfg(all(feature = "quill", feature = "lexical-tantivy"))]
    use frankensearch_core::traits::LexicalWrite;
    use frankensearch_core::traits::{MetricsExporter, ModelCategory, SearchFuture};
    use frankensearch_core::types::{EmbeddingMetrics, IndexMetrics, SearchMetrics};
    #[cfg(feature = "durability")]
    use frankensearch_durability::FsviProtector;
    #[cfg(all(feature = "durability", feature = "quill"))]
    use frankensearch_durability::{DefaultSymbolCodec, DurabilityConfig, FsviVerifyResult};
    #[cfg(feature = "lexical-tantivy")]
    use frankensearch_lexical::TantivyIndex;
    #[cfg(feature = "quill")]
    use frankensearch_quill::{
        DEFAULT_SCHEMA, EncodedSegment, SectionInput, SectionKind, SegmentHeaderInput,
        SegmentReader, load_manifest_pair,
    };
    // `BlueGreenEngine` is only named by the Tantivy-pointer tests below; under
    // `quill` alone the import would be unused (clippy -D warnings under hybrid).
    #[cfg(all(feature = "quill", feature = "lexical-tantivy"))]
    use frankensearch_quill::{BlueGreenEngine, CurrentPointer, publish_current};

    use super::*;

    #[cfg(any(feature = "native", feature = "rerank"))]
    #[test]
    fn native_detection_requires_a_live_worker_and_preserves_cancellation() {
        let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
            .blocking_threads(0, 1)
            .build()
            .unwrap();
        let pool = runtime.blocking_handle().unwrap();
        let cx = runtime.request_cx_with_budget(asupersync::types::Budget::INFINITE);
        cx.cancel_fast(asupersync::CancelKind::User);
        let error = runtime
            .block_on(detect_embedder_stack_with_pool(
                &cx,
                None,
                &DetectOptions {
                    offline: Some(true),
                },
                pool.clone(),
            ))
            .expect_err("pre-cancelled detection must not load a model");
        assert!(matches!(error, SearchError::Cancelled { .. }));
        let uncancelled = runtime.request_cx_with_budget(asupersync::types::Budget::INFINITE);
        assert!(runtime.shutdown_timeout(std::time::Duration::from_secs(5)));
        let driver = asupersync::runtime::RuntimeBuilder::current_thread()
            .build()
            .unwrap();
        let error = driver
            .block_on(detect_embedder_stack_with_pool(
                &uncancelled,
                None,
                &DetectOptions {
                    offline: Some(true),
                },
                pool,
            ))
            .expect_err("a closed pool must not run detection inline");
        assert!(
            matches!(error, SearchError::EmbeddingFailed { .. }),
            "{error}"
        );
        assert!(
            error
                .to_string()
                .contains("cannot admit model loading worker")
        );
    }

    #[cfg(any(feature = "native", feature = "rerank"))]
    #[test]
    fn native_detection_stopped_pool_on_live_runtime_never_loads_inline() {
        let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
            .build()
            .unwrap();
        let pool = asupersync::runtime::blocking_pool::BlockingPool::new(0, 1);
        let handle = pool.handle();
        assert!(pool.shutdown_and_wait(std::time::Duration::from_secs(2)));
        let cx = runtime.request_cx_with_budget(asupersync::types::Budget::INFINITE);
        let model_root = tempfile::tempdir().unwrap();
        let result = runtime.block_on(detect_embedder_stack_with_pool(
            &cx,
            Some(model_root.path()),
            &DetectOptions {
                offline: Some(true),
            },
            handle,
        ));
        eprintln!("stopped pool detection: {result:?}");
        let error = result.expect_err("stopped pool must reject model loading");
        assert!(
            matches!(error, SearchError::EmbeddingFailed { .. }),
            "{error}"
        );
        assert!(
            error.to_string().contains("blocking pool is shut down"),
            "{error}"
        );
        assert!(runtime.shutdown_timeout(std::time::Duration::from_secs(2)));
    }

    #[cfg(any(feature = "native", feature = "rerank"))]
    #[test]
    fn native_detection_shutdown_after_spawn_never_loads_inline() {
        let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
            .build()
            .unwrap();
        let pool = asupersync::runtime::blocking_pool::BlockingPool::new(0, 1);
        let cx = runtime.request_cx_with_budget(asupersync::types::Budget::INFINITE);
        let model_root = tempfile::tempdir().unwrap();
        runtime.block_on(async {
            let options = DetectOptions {
                offline: Some(true),
            };
            let mut detection = Box::pin(detect_embedder_stack_with_pool(
                &cx,
                Some(model_root.path()),
                &options,
                pool.handle(),
            ));
            std::future::poll_fn(|task_cx| {
                assert!(detection.as_mut().poll(task_cx).is_pending());
                std::task::Poll::Ready(())
            })
            .await;
            // The first poll admitted the wrapper; the current-thread runtime
            // has not polled it yet, so shutdown races the actual pool dispatch.
            assert!(pool.shutdown_and_wait(std::time::Duration::from_secs(2)));
            let result = detection.await;
            eprintln!("pool shutdown after spawn: {result:?}");
            let error = result.expect_err("rejected dispatch must not start a model loader");
            assert!(
                matches!(error, SearchError::EmbeddingFailed { .. }),
                "{error}"
            );
            assert!(
                error
                    .to_string()
                    .contains("dispatch fell back to an async executor"),
                "{error}"
            );
        });
        assert!(runtime.shutdown_timeout(std::time::Duration::from_secs(2)));
    }

    #[cfg(any(feature = "native", feature = "rerank"))]
    #[test]
    fn native_detection_request_cancellation_wins_over_model_error() {
        let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
            .blocking_threads(0, 1)
            .build()
            .unwrap();
        let cx = runtime.request_cx_with_budget(asupersync::types::Budget::INFINITE);
        let model_root = tempfile::tempdir().unwrap();
        runtime.block_on(async {
            let options = DetectOptions {
                offline: Some(true),
            };
            let mut detection = Box::pin(detect_embedder_stack_with_pool(
                &cx,
                Some(model_root.path()),
                &options,
                runtime.blocking_handle().unwrap(),
            ));
            std::future::poll_fn(|task_cx| {
                assert!(detection.as_mut().poll(task_cx).is_pending());
                std::task::Poll::Ready(())
            })
            .await;
            cx.cancel_fast(asupersync::CancelKind::User);
            let result = detection.await;
            eprintln!("cancelled request detection: {result:?}");
            assert!(
                matches!(result, Err(SearchError::Cancelled { .. })),
                "request cancellation after spawn must take precedence over model failure"
            );
        });
        assert!(runtime.shutdown_timeout(std::time::Duration::from_secs(2)));
    }

    #[cfg(any(feature = "native", feature = "rerank"))]
    #[test]
    fn native_detection_cancellation_wins_over_completed_model_error() {
        use std::time::{Duration, Instant};

        let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
            .build()
            .unwrap();
        let external_pool = asupersync::runtime::blocking_pool::BlockingPool::new(0, 1);
        let pool = external_pool.handle();
        let model_root = tempfile::tempdir().unwrap();
        let options = DetectOptions {
            offline: Some(true),
        };
        let cx = runtime.request_cx_with_budget(asupersync::types::Budget::INFINITE);
        // The uncancelled control proves that this root produces a real loader
        // error. No fake embedder or substituted worker result is involved.
        let control = runtime.block_on(detect_embedder_stack_with_pool(
            &cx,
            Some(model_root.path()),
            &options,
            pool.clone(),
        ));
        assert!(
            matches!(control, Err(SearchError::EmbedderUnavailable { .. })),
            "{control:?}"
        );

        let (started_tx, started_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let _blocker = pool.spawn(move || {
            started_tx.send(()).unwrap();
            // Disconnect or the fuse releases the worker even if an assertion
            // unwinds before the explicit release below.
            let _ = release_rx.recv_timeout(Duration::from_secs(5));
        });
        started_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        runtime.block_on(async {
            let mut detection = Box::pin(detect_embedder_stack_with_pool(
                &cx,
                Some(model_root.path()),
                &options,
                pool.clone(),
            ));
            std::future::poll_fn(|task_cx| {
                assert!(detection.as_mut().poll(task_cx).is_pending());
                std::task::Poll::Ready(())
            })
            .await;
            let started = Instant::now();
            while pool.pending_count() != 1 {
                assert!(
                    started.elapsed() < Duration::from_secs(2),
                    "loader not queued"
                );
                asupersync::time::sleep(cx.now(), Duration::from_millis(1)).await;
            }
            release_tx.send(()).unwrap();
            // Do not poll detection: let its actual worker finish while the
            // original request is still live, then cancel before consuming it.
            // Joining the external pool proves completion; separate relaxed
            // pending/busy counters can transiently both read zero at dequeue.
            assert!(external_pool.shutdown_and_wait(Duration::from_secs(2)));
            cx.cancel_fast(asupersync::CancelKind::User);
            let result = detection.await;
            eprintln!("cancelled request with completed loader error: {result:?}");
            assert!(
                matches!(result, Err(SearchError::Cancelled { .. })),
                "caller cancellation must precede unwrapping a completed model error"
            );
        });
        assert!(runtime.shutdown_timeout(Duration::from_secs(2)));
    }

    #[cfg(target_os = "linux")]
    struct OwnedAdmittedV2SyncDir(tempfile::TempDir);

    #[cfg(target_os = "linux")]
    impl std::ops::Deref for OwnedAdmittedV2SyncDir {
        type Target = std::path::Path;

        fn deref(&self) -> &Self::Target {
            self.0.path()
        }
    }

    #[cfg(target_os = "linux")]
    fn owned_admitted_v2_sync_dir() -> OwnedAdmittedV2SyncDir {
        OwnedAdmittedV2SyncDir(
            tempfile::Builder::new()
                .prefix("frankensearch_admitted_v2_sync_tests_")
                .tempdir()
                .expect("create unique admitted-v2 sync directory"),
        )
    }

    struct StubEmbedder {
        id: &'static str,
        dim: usize,
    }

    impl Embedder for StubEmbedder {
        fn embed<'a>(&'a self, _cx: &'a Cx, text: &'a str) -> SearchFuture<'a, Vec<f32>> {
            let dim = self.dim;
            Box::pin(async move {
                let mut vec = vec![0.0; dim];
                // Simple deterministic embedding from text length.
                vec[text.len() % dim] = 1.0;
                Ok(vec)
            })
        }

        fn dimension(&self) -> usize {
            self.dim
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

    struct SelectiveFailEmbedder;

    impl Embedder for SelectiveFailEmbedder {
        fn embed<'a>(&'a self, _cx: &'a Cx, text: &'a str) -> SearchFuture<'a, Vec<f32>> {
            Box::pin(async move {
                if text.contains("fail-fast-embedding") {
                    return Err(SearchError::EmbeddingFailed {
                        model: "selective-fail".to_owned(),
                        source: Box::new(std::io::Error::other("intentional test failure")),
                    });
                }
                Ok(vec![1.0, 0.0, 0.0, 0.0])
            })
        }

        fn dimension(&self) -> usize {
            4
        }

        fn id(&self) -> &'static str {
            "selective-fail"
        }

        fn model_name(&self) -> &'static str {
            "selective-fail"
        }

        fn is_semantic(&self) -> bool {
            true
        }

        fn category(&self) -> ModelCategory {
            ModelCategory::StaticEmbedder
        }
    }

    #[cfg(not(any(feature = "lexical", feature = "quill")))]
    struct CancelOnFirstEmbedder {
        id: &'static str,
        calls: Arc<AtomicUsize>,
        return_typed_error: bool,
    }

    #[cfg(not(any(feature = "lexical", feature = "quill")))]
    impl Embedder for CancelOnFirstEmbedder {
        fn embed<'a>(&'a self, cx: &'a Cx, _text: &'a str) -> SearchFuture<'a, Vec<f32>> {
            let id = self.id;
            let calls = Arc::clone(&self.calls);
            let return_typed_error = self.return_typed_error;
            Box::pin(async move {
                let call = calls.fetch_add(1, Ordering::SeqCst);
                assert_eq!(call, 0, "{id} was called after cancelling the build");
                cx.cancel_with(CancelKind::User, Some("cancel-on-first embedder"));
                if return_typed_error {
                    Err(SearchError::Cancelled {
                        phase: format!("{id} embedding"),
                        reason: "cancel-on-first embedder".to_owned(),
                    })
                } else {
                    Ok(vec![1.0, 0.0, 0.0, 0.0])
                }
            })
        }

        fn dimension(&self) -> usize {
            4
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

    #[derive(Debug, Default)]
    struct RecordingExporter {
        search: Mutex<Vec<SearchMetrics>>,
        embedding: Mutex<Vec<EmbeddingMetrics>>,
        index: Mutex<Vec<IndexMetrics>>,
        errors: Mutex<Vec<String>>,
    }

    impl MetricsExporter for RecordingExporter {
        fn on_search_completed(&self, metrics: &SearchMetrics) {
            self.search
                .lock()
                .expect("search metrics lock")
                .push(metrics.clone());
        }

        fn on_embedding_completed(&self, metrics: &EmbeddingMetrics) {
            self.embedding
                .lock()
                .expect("embedding metrics lock")
                .push(metrics.clone());
        }

        fn on_index_updated(&self, metrics: &IndexMetrics) {
            self.index
                .lock()
                .expect("index metrics lock")
                .push(metrics.clone());
        }

        fn on_error(&self, error: &SearchError) {
            self.errors
                .lock()
                .expect("errors lock")
                .push(error.to_string());
        }
    }

    fn stub_stack() -> EmbedderStack {
        let fast = Arc::new(StubEmbedder {
            id: "stub-fast",
            dim: 4,
        });
        let quality = Arc::new(StubEmbedder {
            id: "stub-quality",
            dim: 4,
        });
        EmbedderStack::from_parts(fast, Some(quality))
    }

    #[cfg(not(any(feature = "lexical", feature = "quill")))]
    fn cancel_on_first_stack(
        cancelled_tier: &'static str,
        calls: Arc<AtomicUsize>,
    ) -> EmbedderStack {
        let cancelling: Arc<dyn Embedder> = Arc::new(CancelOnFirstEmbedder {
            id: cancelled_tier,
            calls,
            return_typed_error: cancelled_tier != "fast-canceller",
        });
        if cancelled_tier == "fast-canceller" {
            EmbedderStack::from_parts(cancelling, None)
        } else {
            let fast: Arc<dyn Embedder> = Arc::new(StubEmbedder {
                id: "stub-fast",
                dim: 4,
            });
            EmbedderStack::from_parts(fast, Some(cancelling))
        }
    }

    /// Identity-aware stub (bd-9xuj T2-C2): same deterministic vectors as
    /// [`StubEmbedder`], but it supplies a complete identity bundle the way
    /// production embedders do, so builds through it must bind the typed
    /// producing identity — not just the id string.
    struct IdentityStubEmbedder {
        id: &'static str,
        dim: usize,
        identity: frankensearch_core::generation::EmbeddingIdentityBundleV1,
    }

    impl IdentityStubEmbedder {
        fn new(id: &'static str, dim: usize) -> Self {
            Self {
                id,
                dim,
                identity:
                    frankensearch_core::generation::EmbeddingIdentityBundleV1::explicit_test_model(
                        id,
                        u32::try_from(dim).expect("test dimension fits u32"),
                    ),
            }
        }
    }

    impl Embedder for IdentityStubEmbedder {
        fn embed<'a>(&'a self, _cx: &'a Cx, text: &'a str) -> SearchFuture<'a, Vec<f32>> {
            let dim = self.dim;
            Box::pin(async move {
                let mut vec = vec![0.0; dim];
                if let Some(slot) = vec.get_mut(text.len() % dim) {
                    *slot = 1.0;
                }
                Ok(vec)
            })
        }

        fn identity(
            &self,
        ) -> SearchResult<&frankensearch_core::generation::EmbeddingIdentityBundleV1> {
            Ok(&self.identity)
        }

        fn dimension(&self) -> usize {
            self.dim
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

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum ParkedBuildOperation {
        Legacy,
        Bound,
        NativeBatch,
    }

    struct ParkedBuildEmbedder {
        inner: IdentityStubEmbedder,
        operation: ParkedBuildOperation,
        park: bool,
        calls: Mutex<Vec<Vec<String>>>,
        parked: AtomicUsize,
        dropped: AtomicUsize,
    }

    struct ParkedBuildDrop<'a>(&'a AtomicUsize);

    impl Drop for ParkedBuildDrop<'_> {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    impl ParkedBuildEmbedder {
        fn record(&self, texts: &[&str]) -> bool {
            self.calls
                .lock()
                .unwrap()
                .push(texts.iter().map(|text| (*text).to_owned()).collect());
            self.park && texts.contains(&"park")
        }

        // Deliberately never checks Cx, saves a waker, or wakes itself.
        fn pending<'a, T: Send + 'a>(&'a self) -> SearchFuture<'a, T> {
            Box::pin(async move {
                self.parked.fetch_add(1, Ordering::SeqCst);
                let _drop = ParkedBuildDrop(&self.dropped);
                std::future::pending::<SearchResult<T>>().await
            })
        }
    }

    impl Embedder for ParkedBuildEmbedder {
        fn embed<'a>(&'a self, cx: &'a Cx, text: &'a str) -> SearchFuture<'a, Vec<f32>> {
            assert_eq!(self.operation, ParkedBuildOperation::Legacy);
            if self.record(&[text]) {
                self.pending()
            } else {
                self.inner.embed(cx, text)
            }
        }

        fn embed_bound<'a>(
            &'a self,
            cx: &'a Cx,
            text: &'a str,
        ) -> SearchFuture<'a, frankensearch_core::IdentityBoundEmbedding> {
            assert_eq!(self.operation, ParkedBuildOperation::Bound);
            if self.record(&[text]) {
                self.pending()
            } else {
                self.inner.embed_bound(cx, text)
            }
        }

        fn embed_batch_bound<'a>(
            &'a self,
            cx: &'a Cx,
            texts: &'a [&'a str],
        ) -> SearchFuture<'a, Vec<frankensearch_core::IdentityBoundEmbedding>> {
            assert_eq!(self.operation, ParkedBuildOperation::NativeBatch);
            if self.record(texts) {
                self.pending()
            } else {
                self.inner.embed_batch_bound(cx, texts)
            }
        }

        fn bound_batch_is_native(&self) -> bool {
            self.operation == ParkedBuildOperation::NativeBatch
        }

        fn identity(&self) -> SearchResult<&EmbeddingIdentityBundleV1> {
            if self.operation == ParkedBuildOperation::Legacy {
                return Err(SearchError::InvalidConfig {
                    field: "embedder.identity".to_owned(),
                    value: self.id().to_owned(),
                    reason: "explicit legacy test provider".to_owned(),
                });
            }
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

    fn parked_build_stack(
        operation: ParkedBuildOperation,
        parked_tier: &str,
    ) -> (
        EmbedderStack,
        Arc<ParkedBuildEmbedder>,
        Arc<ParkedBuildEmbedder>,
    ) {
        let make = |id, dim, tier| {
            Arc::new(ParkedBuildEmbedder {
                inner: IdentityStubEmbedder::new(id, dim),
                operation,
                park: parked_tier == tier,
                calls: Mutex::default(),
                parked: AtomicUsize::new(0),
                dropped: AtomicUsize::new(0),
            })
        };
        let fast = make("parked-fast", 4, "fast");
        let quality = make("parked-quality", 6, "quality");
        let stack = EmbedderStack::from_parts(
            Arc::clone(&fast) as Arc<dyn Embedder>,
            Some(Arc::clone(&quality) as Arc<dyn Embedder>),
        );
        (stack, fast, quality)
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum BoundBuildFault {
        None,
        ForeignIdentity,
        MalformedForeignIdentity,
        ChangedProducer,
        NonFinite,
        WrongDimension,
        CancelWithError,
        CancelIdentityAfterSuccess,
        CancelIdentityAfterFailure,
        RejectIdentity,
        PersistedOutputContract,
    }

    struct BoundBuildEmbedder {
        inner: IdentityStubEmbedder,
        fault: BoundBuildFault,
        changed_identity: EmbeddingIdentityBundleV1,
        changed: AtomicBool,
        cancel_on_identity: Option<Cx>,
        identity_calls: AtomicUsize,
        dimension_calls: AtomicUsize,
        raw_calls: AtomicUsize,
        bound_calls: AtomicUsize,
    }

    impl BoundBuildEmbedder {
        fn new(id: &'static str, dim: usize, fault: BoundBuildFault) -> Self {
            let mut inner = IdentityStubEmbedder::new(id, dim);
            if fault == BoundBuildFault::PersistedOutputContract {
                "fsvi-v2".clone_into(&mut inner.identity.storage.format);
                inner.identity.storage.quantization = QuantizationFormat::F16;
                "little-endian".clone_into(&mut inner.identity.storage.endianness);
                inner.identity.validate().unwrap();
            }
            let mut changed_identity = inner.identity.clone();
            changed_identity
                .producer
                .implementation_revision
                .push_str("-changed");
            Self {
                inner,
                fault,
                changed_identity,
                changed: AtomicBool::new(false),
                cancel_on_identity: None,
                identity_calls: AtomicUsize::new(0),
                dimension_calls: AtomicUsize::new(0),
                raw_calls: AtomicUsize::new(0),
                bound_calls: AtomicUsize::new(0),
            }
        }
    }

    impl Embedder for BoundBuildEmbedder {
        fn identity(&self) -> SearchResult<&EmbeddingIdentityBundleV1> {
            self.identity_calls.fetch_add(1, Ordering::SeqCst);
            if let Some(cx) = &self.cancel_on_identity {
                cx.set_cancel_requested(true);
            }
            if self.fault == BoundBuildFault::RejectIdentity {
                return Err(SearchError::UnverifiableRemoteSpace {
                    producer: self.id().to_owned(),
                    reason: "injected producer trust refusal".to_owned(),
                });
            }
            if self.changed.load(Ordering::SeqCst) {
                if matches!(
                    self.fault,
                    BoundBuildFault::CancelIdentityAfterSuccess
                        | BoundBuildFault::CancelIdentityAfterFailure
                ) {
                    return Err(SearchError::Cancelled {
                        phase: "provider.identity".to_owned(),
                        reason: "provider cancelled identity lookup".to_owned(),
                    });
                }
                Ok(&self.changed_identity)
            } else {
                self.inner.identity()
            }
        }

        fn embed<'a>(&'a self, cx: &'a Cx, text: &'a str) -> SearchFuture<'a, Vec<f32>> {
            self.raw_calls.fetch_add(1, Ordering::SeqCst);
            // Raw inference deliberately succeeds: only callers of the real
            // bound operation can observe the injected provider failures.
            self.inner.embed(cx, text)
        }

        fn embed_bound<'a>(
            &'a self,
            cx: &'a Cx,
            text: &'a str,
        ) -> SearchFuture<'a, frankensearch_core::IdentityBoundEmbedding> {
            Box::pin(async move {
                self.bound_calls.fetch_add(1, Ordering::SeqCst);
                let mut bound = self.inner.embed_bound(cx, text).await?;
                if text == "fault-trigger" {
                    match self.fault {
                        BoundBuildFault::ForeignIdentity => {
                            bound.identity = self.changed_identity.clone();
                        }
                        BoundBuildFault::MalformedForeignIdentity => {
                            bound.identity.space.dimension = 0;
                        }
                        BoundBuildFault::ChangedProducer => {
                            self.changed.store(true, Ordering::SeqCst);
                        }
                        BoundBuildFault::CancelIdentityAfterSuccess
                        | BoundBuildFault::CancelIdentityAfterFailure => {
                            self.changed.store(true, Ordering::SeqCst);
                            if self.fault == BoundBuildFault::CancelIdentityAfterFailure {
                                return Err(SearchError::EmbeddingFailed {
                                    model: self.id().to_owned(),
                                    source: "ordinary provider failure".into(),
                                });
                            }
                        }
                        BoundBuildFault::NonFinite => bound.values[0] = f32::NAN,
                        BoundBuildFault::WrongDimension => {
                            bound.values.pop();
                        }
                        BoundBuildFault::CancelWithError => {
                            cx.set_cancel_requested(true);
                            return Err(SearchError::EmbeddingFailed {
                                model: self.id().to_owned(),
                                source: "cancelled provider failure".into(),
                            });
                        }
                        BoundBuildFault::None
                        | BoundBuildFault::RejectIdentity
                        | BoundBuildFault::PersistedOutputContract => {}
                    }
                }
                Ok(bound)
            })
        }

        fn dimension(&self) -> usize {
            self.dimension_calls.fetch_add(1, Ordering::SeqCst);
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

    fn bound_build_stack(
        fault_tier: &str,
        fault: BoundBuildFault,
    ) -> (
        EmbedderStack,
        Arc<BoundBuildEmbedder>,
        Arc<BoundBuildEmbedder>,
    ) {
        let fast = Arc::new(BoundBuildEmbedder::new(
            "bound-fast",
            4,
            if fault_tier == "fast" {
                fault
            } else {
                BoundBuildFault::None
            },
        ));
        let quality = Arc::new(BoundBuildEmbedder::new(
            "bound-quality",
            6,
            if fault_tier == "quality" {
                fault
            } else {
                BoundBuildFault::None
            },
        ));
        let stack = EmbedderStack::from_parts(
            Arc::clone(&fast) as Arc<dyn Embedder>,
            Some(Arc::clone(&quality) as Arc<dyn Embedder>),
        );
        (stack, fast, quality)
    }

    fn fast_only_stack() -> EmbedderStack {
        let fast = Arc::new(StubEmbedder {
            id: "stub-fast",
            dim: 4,
        });
        EmbedderStack::from_parts(fast, None)
    }

    /// A hash-only build must report itself as a DEGRADED generation
    /// (`bd-a6zt` Cause A). The vectors written carry the hash embedder's
    /// identity, so this index can never answer semantically and installing a
    /// model later cannot repair it — yet the build succeeds and returns
    /// plausible results at query time. Without a machine-readable signal on
    /// the build result there is nothing for a caller to check, which is
    /// exactly how this shipped unnoticed.
    #[cfg(feature = "hash")]
    #[test]
    fn build_reports_hash_only_generation_as_degraded() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let dir = tempfile::tempdir().unwrap();
            let hash_stack = EmbedderStack::from_parts(
                Arc::new(frankensearch_embed::HashEmbedder::default_256()) as Arc<dyn Embedder>,
                None,
            );
            let stats = IndexBuilder::new(dir.path())
                .with_embedder_stack(hash_stack)
                .add_document("doc-1", "Hello world")
                .add_document("doc-2", "Distributed consensus")
                .build(&cx)
                .await
                .unwrap();

            assert_eq!(stats.doc_count, 2, "the degraded build still succeeds");
            assert_eq!(
                stats.embedder_availability,
                TwoTierAvailability::HashOnly,
                "a hash-only stack must be reported, not inferred",
            );
            assert!(
                stats.is_degraded_generation(),
                "hash-only generations are permanently non-semantic and must say so",
            );
        });
    }

    #[cfg(feature = "hash")]
    #[test]
    fn build_does_not_write_a_hash_quality_generation() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let dir = tempfile::tempdir().unwrap();
            let hash_stack = EmbedderStack::from_parts(
                Arc::new(frankensearch_embed::HashEmbedder::default_256()) as Arc<dyn Embedder>,
                Some(
                    Arc::new(frankensearch_embed::HashEmbedder::default_384()) as Arc<dyn Embedder>
                ),
            );
            let stats = IndexBuilder::new(dir.path())
                .with_embedder_stack(hash_stack)
                .add_document("doc-1", "Hello world")
                .build(&cx)
                .await
                .unwrap();

            assert_eq!(stats.embedder_availability, TwoTierAvailability::HashOnly);
            assert!(
                !stats.has_quality_index,
                "hash control must not mint a quality generation: quality_indexed={}",
                stats.quality_indexed
            );
            let index = TwoTierIndex::open(dir.path(), TwoTierConfig::default()).unwrap();
            assert!(!index.has_quality_index());
        });
    }

    #[test]
    fn build_refuses_auto_detected_hash_only_generation() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let dir = tempfile::tempdir().unwrap();
            let error = IndexBuilder::new(dir.path())
                .add_document("doc-1", "Hello world")
                .build(&cx)
                .await
                .expect_err("auto-detect hash must not write a generation");
            assert!(
                matches!(error, SearchError::EmbedderUnavailable { .. }),
                "expected EmbedderUnavailable, got: {error:?}"
            );
        });
    }

    /// The converse, so the signal cannot be a constant `true`: a healthy
    /// two-tier build must report `Full` and must NOT be flagged degraded.
    #[test]
    fn build_reports_healthy_generation_as_not_degraded() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let dir = tempfile::tempdir().unwrap();
            let stats = IndexBuilder::new(dir.path())
                .with_embedder_stack(stub_stack())
                .add_document("doc-1", "Hello world")
                .build(&cx)
                .await
                .unwrap();

            assert_eq!(stats.embedder_availability, TwoTierAvailability::Full);
            assert!(!stats.is_degraded_generation());
        });
    }

    /// A semantic fast tier with no quality tier is degraded too, but it is a
    /// *different* degradation: the generation is still semantic, so it is
    /// repairable by adding a quality model without a rebuild. Pinning both
    /// arms keeps the two cases from collapsing into one boolean.
    #[test]
    fn build_reports_fast_only_generation_as_degraded_but_semantic() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let dir = tempfile::tempdir().unwrap();
            let stats = IndexBuilder::new(dir.path())
                .with_embedder_stack(fast_only_stack())
                .add_document("doc-1", "Hello world")
                .build(&cx)
                .await
                .unwrap();

            assert_eq!(stats.embedder_availability, TwoTierAvailability::FastOnly);
            assert!(stats.is_degraded_generation());
            assert_ne!(
                stats.embedder_availability,
                TwoTierAvailability::HashOnly,
                "fast-only must not be conflated with the non-semantic hash case",
            );
        });
    }

    #[test]
    fn build_happy_path() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let dir = tempfile::tempdir().unwrap();
            let stats = IndexBuilder::new(dir.path())
                .with_embedder_stack(stub_stack())
                .add_document("doc-1", "Hello world")
                .add_document("doc-2", "Distributed consensus")
                .add_document("doc-3", "Vector search algorithms")
                .build(&cx)
                .await
                .unwrap();

            assert_eq!(stats.doc_count, 3);
            assert_eq!(stats.error_count, 0);
            assert!(stats.has_quality_index);
            assert!(stats.total_ms > 0.0);
            assert!(stats.embed_ms > 0.0);

            // Verify the index can be opened.
            let index = TwoTierIndex::open(dir.path(), TwoTierConfig::default()).unwrap();
            assert_eq!(index.doc_count(), 3);
            assert!(index.has_quality_index());
        });
    }

    /// bd-9xuj T2-C2: `build` must thread the embedders' REAL identities into
    /// the built index, not just their id strings. Observable through the
    /// persisted v1 headers: the id string AND the whole producer fingerprint
    /// survive a reopen. The typed bundle and admitted v2 owner do not, and
    /// their absence must never be filled in from the surviving strings.
    #[test]
    fn build_threads_typed_identity_into_persisted_headers() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let dir = tempfile::tempdir().unwrap();
            let fast = IdentityStubEmbedder::new("identity-fast", 4);
            let quality = IdentityStubEmbedder::new("identity-quality", 4);
            let fast_revision = fast.identity.fingerprint();
            let quality_revision = quality.identity.fingerprint();
            let stack = EmbedderStack::from_parts(Arc::new(fast), Some(Arc::new(quality)));

            let stats = IndexBuilder::new(dir.path())
                .with_embedder_stack(stack.clone())
                .add_document("doc-1", "Hello world")
                .add_document("doc-2", "Distributed consensus")
                .build(&cx)
                .await
                .unwrap();
            assert_eq!(stats.doc_count, 2);

            let reopened = TwoTierIndex::open(dir.path(), TwoTierConfig::default()).unwrap();
            assert_eq!(reopened.fast_embedder_id(), "identity-fast");
            assert_eq!(
                reopened.fast_embedder_revision(),
                fast_revision.as_str(),
                "the fast header must bind the complete producing identity, \
                 including execution precision and conformance certificate"
            );
            assert_eq!(reopened.quality_embedder_id(), Some("identity-quality"));
            assert_eq!(
                reopened.quality_embedder_revision(),
                Some(quality_revision.as_str())
            );
            assert_eq!(
                reopened.fast_space_fingerprint_hex(),
                None,
                "v1 artifacts persist no space identity; reopen is typed \
                 legacy-unidentified, never fabricated from header strings"
            );
            assert_eq!(reopened.quality_space_fingerprint_hex(), None);
            let parts = open_hybrid(&cx, dir.path(), TwoTierConfig::default())
                .await
                .unwrap();
            let wrong = EmbedderStack::from_parts(
                Arc::new(IdentityStubEmbedder::new("other-model", 4)),
                stack.quality_arc(),
            );
            assert!(matches!(
                parts.clone().into_searcher(&cx, &wrong),
                Err(SearchError::InvalidConfig { .. })
            ));
            let mut renamed = IdentityStubEmbedder::new("identity-fast", 4);
            renamed.id = "new-display-id";
            let same_producer = EmbedderStack::from_parts(Arc::new(renamed), stack.quality_arc());
            parts.clone().into_searcher(&cx, &same_producer).unwrap();
            parts.into_searcher(&cx, &stack).unwrap();
        });
    }

    /// The legacy arm stays legacy: a stack of identity-less embedders keeps
    /// building exactly as before — empty header revisions, no identity —
    /// so the typed threading cannot have made identity a requirement.
    #[test]
    fn build_without_identity_bundles_stays_legacy_unidentified() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let dir = tempfile::tempdir().unwrap();
            let stats = IndexBuilder::new(dir.path())
                .with_embedder_stack(stub_stack())
                .add_document("doc-1", "Hello world")
                .build(&cx)
                .await
                .unwrap();
            assert_eq!(stats.doc_count, 1);

            let reopened = TwoTierIndex::open(dir.path(), TwoTierConfig::default()).unwrap();
            assert_eq!(reopened.fast_embedder_id(), "stub-fast");
            assert_eq!(reopened.fast_embedder_revision(), "");
            assert_eq!(reopened.quality_embedder_revision(), Some(""));
            assert_eq!(reopened.fast_space_fingerprint_hex(), None);
            assert_eq!(reopened.quality_space_fingerprint_hex(), None);
        });
    }

    /// bd-9xuj T2-C2 follow-up (review #8151): threading identities through
    /// `build` introduced a NEW production failure mode — a build that
    /// previously succeeded now fails when an embedder's declared identity
    /// does not describe the vectors it actually emits. Pin the failure:
    /// declared space dimension 8, emitted vectors dimension 4 →
    /// Producer admission rejects with typed `InvalidConfig` at
    /// `fast_identity.space.dimension` — never a panic, and never an index
    /// carrying an identity that lies about its vectors.
    #[test]
    fn build_fails_typed_when_declared_identity_dimension_mismatches_vectors() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let dir = tempfile::tempdir().unwrap();
            // Emits 4-dim vectors but declares an 8-dim space: exactly the
            // self-inconsistent embedder rejected before inference or writing.
            let lying = IdentityStubEmbedder {
                id: "identity-lying-fast",
                dim: 4,
                identity:
                    frankensearch_core::generation::EmbeddingIdentityBundleV1::explicit_test_model(
                        "identity-lying-fast",
                        8,
                    ),
            };
            let stack = EmbedderStack::from_parts(Arc::new(lying), None);
            let error = IndexBuilder::new(dir.path())
                .with_embedder_stack(stack)
                .add_document("doc-1", "Hello world")
                .build(&cx)
                .await
                .expect_err(
                    "a declared identity that does not describe the emitted vectors \
                     must fail the build with a typed error",
                );
            assert!(
                matches!(
                    &error,
                    SearchError::InvalidConfig {
                        field,
                        value,
                        reason,
                    } if field == "fast_identity.space.dimension"
                        && value == "8"
                        && reason.contains("does not describe")
                ),
                "expected typed InvalidConfig at fast_identity.space.dimension \
                 (value 8, refusing an identity that does not describe the \
                 written vectors), got {error:?}"
            );
        });
    }

    #[test]
    fn cancellation_during_initial_producer_identity_stops_before_opening_destination() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            for tier in ["fast", "quality"] {
                for fault in [BoundBuildFault::None, BoundBuildFault::RejectIdentity] {
                    let root = tempfile::tempdir().unwrap();
                    let destination = root.path().join("new-index");
                    let make_provider = |name, dimension| {
                        let mut provider = BoundBuildEmbedder::new(
                            name,
                            dimension,
                            if tier == name {
                                fault
                            } else {
                                BoundBuildFault::None
                            },
                        );
                        if tier == name {
                            provider.cancel_on_identity = Some(cx.clone());
                        }
                        Arc::new(provider)
                    };
                    let fast = make_provider("fast", 4);
                    let quality = make_provider("quality", 6);
                    let stack = EmbedderStack::from_parts(
                        fast.clone() as Arc<dyn Embedder>,
                        Some(quality.clone() as Arc<dyn Embedder>),
                    );
                    let error = IndexBuilder::new(&destination)
                        .with_embedder_stack(stack)
                        .add_document("doc", "untouched")
                        .build(&cx)
                        .await
                        .unwrap_err();
                    cx.set_cancel_requested(false);

                    assert!(
                        matches!(error, SearchError::Cancelled { .. }),
                        "{tier}/{fault:?}: {error}"
                    );
                    assert!(
                        !destination.exists(),
                        "{tier}/{fault:?}: destination opened"
                    );
                    assert_eq!(fast.identity_calls.load(Ordering::SeqCst), 1);
                    assert_eq!(
                        fast.dimension_calls.load(Ordering::SeqCst),
                        usize::from(tier == "quality")
                    );
                    assert_eq!(
                        quality.identity_calls.load(Ordering::SeqCst),
                        usize::from(tier == "quality")
                    );
                    assert_eq!(quality.dimension_calls.load(Ordering::SeqCst), 0);
                    for provider in [&fast, &quality] {
                        assert_eq!(provider.raw_calls.load(Ordering::SeqCst), 0);
                        assert_eq!(provider.bound_calls.load(Ordering::SeqCst), 0);
                    }
                }
            }
        });
    }

    #[test]
    fn build_bound_response_identity_and_cancellation_failures_preserve_persisted_generation() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            for tier in ["fast", "quality"] {
                for fault in [
                    BoundBuildFault::ForeignIdentity,
                    BoundBuildFault::MalformedForeignIdentity,
                    BoundBuildFault::ChangedProducer,
                    BoundBuildFault::CancelWithError,
                    BoundBuildFault::CancelIdentityAfterSuccess,
                    BoundBuildFault::CancelIdentityAfterFailure,
                ] {
                    let dir = tempfile::tempdir().unwrap();
                    let (seed, _, _) = bound_build_stack("", BoundBuildFault::None);
                    IndexBuilder::new(dir.path())
                        .with_embedder_stack(seed)
                        .add_document("retained", "previous complete document")
                        .build(&cx)
                        .await
                        .unwrap();
                    let before = [VECTOR_INDEX_FAST_FILENAME, VECTOR_INDEX_QUALITY_FILENAME]
                        .map(|name| (name, std::fs::read(dir.path().join(name)).unwrap()));
                    let (stack, fast, quality) = bound_build_stack(tier, fault);
                    let error = IndexBuilder::new(dir.path())
                        .with_embedder_stack(stack)
                        .add_document("accepted", "valid first document")
                        .add_document("rejected", "fault-trigger")
                        .build(&cx)
                        .await
                        .unwrap_err();
                    match fault {
                        BoundBuildFault::CancelWithError => {
                            assert!(matches!(error, SearchError::Cancelled { .. }));
                            cx.set_cancel_requested(false);
                        }
                        BoundBuildFault::CancelIdentityAfterSuccess
                        | BoundBuildFault::CancelIdentityAfterFailure => {
                            assert!(
                                matches!(error, SearchError::Cancelled { ref phase, ref reason }
                                    if phase == "provider.identity"
                                        && reason == "provider cancelled identity lookup"),
                                "{tier}/{fault:?}: {error:?}"
                            );
                            assert!(!cx.is_cancel_requested());
                        }
                        _ => assert!(
                            matches!(error, SearchError::UnverifiableRemoteSpace { producer, .. }
                                if producer == format!("index_builder.{tier}"))
                        ),
                    }
                    assert_eq!(fast.raw_calls.load(Ordering::SeqCst), 0);
                    assert_eq!(quality.raw_calls.load(Ordering::SeqCst), 0);
                    let faulty = if tier == "fast" { &fast } else { &quality };
                    assert_eq!(faulty.bound_calls.load(Ordering::SeqCst), 2);
                    for (name, bytes) in &before {
                        assert_eq!(std::fs::read(dir.path().join(name)).unwrap(), *bytes);
                    }
                    let reopened =
                        TwoTierIndex::open(dir.path(), TwoTierConfig::default()).unwrap();
                    assert_eq!(reopened.doc_count(), 1);
                }
            }
        });
    }

    /// A parked provider cannot retain a build or its admitted lexical writer
    /// after cancellation. Exercise the actual public builder, including a
    /// completed earlier batch, every inference operation, and both tiers.
    #[test]
    fn build_cancellation_wakes_parked_inference_and_preserves_persisted_generation() {
        use std::future::{Future, poll_fn};
        use std::task::{Context, Poll, Wake, Waker};

        #[derive(Default)]
        struct CountingWake(AtomicUsize);

        impl Wake for CountingWake {
            fn wake(self: Arc<Self>) {
                self.wake_by_ref();
            }

            fn wake_by_ref(self: &Arc<Self>) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }

        for operation in [
            ParkedBuildOperation::Legacy,
            ParkedBuildOperation::Bound,
            ParkedBuildOperation::NativeBatch,
        ] {
            for tier in ["fast", "quality"] {
                asupersync::test_utils::run_test_with_cx(|cx| async move {
                    let dir = tempfile::tempdir().unwrap();
                    let (seed, _, _) = parked_build_stack(operation, "");
                    IndexBuilder::new(dir.path())
                        .with_embedder_stack(seed)
                        .add_document("retained", "previous complete document")
                        .build(&cx)
                        .await
                        .unwrap();
                    let before = [VECTOR_INDEX_FAST_FILENAME, VECTOR_INDEX_QUALITY_FILENAME]
                        .map(|name| (name, std::fs::read(dir.path().join(name)).unwrap()));
                    let exporter = Arc::new(RecordingExporter::default());
                    let (stack, fast, quality) = parked_build_stack(operation, tier);
                    let faulty = if tier == "fast" { &fast } else { &quality };
                    let progress = Arc::new(AtomicUsize::new(0));
                    let progress_counter = Arc::clone(&progress);
                    let mut build = Box::pin(
                        IndexBuilder::new(dir.path())
                            .with_config(
                                TwoTierConfig::default().with_metrics_exporter(exporter.clone()),
                            )
                            .with_embedder_stack(stack)
                            .with_batch_size(2)
                            .with_progress(move |_| {
                                progress_counter.fetch_add(1, Ordering::SeqCst);
                            })
                            .add_document("accepted-1", "first")
                            .add_document("accepted-2", "second")
                            .add_document("parked", "park")
                            .add_document("unreached", "unreached")
                            .add_document("later-batch", "later-batch")
                            .build(&cx),
                    );
                    // Let any asynchronous writer admission finish under the
                    // executor's waker before installing the counted waker.
                    poll_fn(|task| match build.as_mut().poll(task) {
                        Poll::Pending if faulty.parked.load(Ordering::SeqCst) == 1 => {
                            Poll::Ready(())
                        }
                        Poll::Pending => Poll::Pending,
                        Poll::Ready(result) => panic!("provider did not park: {result:?}"),
                    })
                    .await;
                    let counter = Arc::new(CountingWake::default());
                    let waker = Waker::from(Arc::clone(&counter));
                    let baseline = Arc::strong_count(&counter);
                    let mut task = Context::from_waker(&waker);
                    assert!(build.as_mut().poll(&mut task).is_pending());
                    assert_eq!(progress.load(Ordering::SeqCst), 1);
                    let calls =
                        [&fast, &quality].map(|embedder| embedder.calls.lock().unwrap().clone());
                    let faulty_calls = faulty.calls.lock().unwrap().clone();
                    if operation == ParkedBuildOperation::NativeBatch {
                        assert_eq!(faulty_calls, [["first", "second"], ["park", "unreached"]]);
                    } else {
                        assert_eq!(faulty_calls, [["first"], ["second"], ["park"]]);
                    }

                    std::thread::scope(|scope| {
                        scope
                            .spawn(|| {
                                cx.cancel_with(
                                    asupersync::CancelKind::User,
                                    Some("cancel parked build"),
                                );
                            })
                            .join()
                            .unwrap();
                    });
                    // Observe the wake BEFORE manually polling again. Merely
                    // adding post-await checkpoints cannot pass this assertion.
                    assert!(counter.0.load(Ordering::SeqCst) > 0);
                    let error = match build.as_mut().poll(&mut task) {
                        Poll::Ready(Err(error)) => error,
                        result => panic!("cancelled build did not terminate: {result:?}"),
                    };
                    assert!(
                        matches!(
                            &error,
                            SearchError::Cancelled { phase, reason }
                                if phase == &format!("{tier} document embedding completion")
                                    && reason.contains("cancel parked build")
                        ),
                        "{operation:?}/{tier}: {error:?}"
                    );
                    assert_eq!(faulty.parked.load(Ordering::SeqCst), 1);
                    assert_eq!(faulty.dropped.load(Ordering::SeqCst), 1);
                    assert_eq!(Arc::strong_count(&counter), baseline);
                    for (embedder, before_calls) in [&fast, &quality].into_iter().zip(calls) {
                        assert_eq!(*embedder.calls.lock().unwrap(), before_calls);
                    }
                    assert_eq!(progress.load(Ordering::SeqCst), 1);
                    assert_eq!(exporter.errors.lock().unwrap().len(), 1);
                    assert!(exporter.index.lock().unwrap().is_empty());
                    for (name, bytes) in &before {
                        assert_eq!(std::fs::read(dir.path().join(name)).unwrap(), *bytes);
                    }
                    let reopened =
                        TwoTierIndex::open(dir.path(), TwoTierConfig::default()).unwrap();
                    assert_eq!(reopened.doc_count(), 1);
                    drop(reopened);

                    let observer = Cx::for_testing();
                    #[cfg(feature = "quill")]
                    {
                        let lexical = QuillIndex::open(
                            &observer,
                            &dir.path().join("lexical"),
                            QuillConfig::default(),
                        )
                        .await
                        .expect("completed cancellation releases the admitted lexical writer");
                        let docs = lexical.search_doc_ids(&observer, "*", 10).unwrap();
                        assert_eq!(docs.len(), 1);
                        assert_eq!(docs[0].document_id, "retained");
                    }
                    // Retain the completed outer future while opening a new
                    // builder: its inference and writer resources must already
                    // be released when cancellation reaches the caller.
                    let (retry, _, _) = parked_build_stack(operation, "");
                    let rebuilt = IndexBuilder::new(dir.path())
                        .with_embedder_stack(retry)
                        .add_document("replacement", "replacement")
                        .build(&observer)
                        .await
                        .unwrap();
                    assert_eq!(rebuilt.doc_count, 1);
                    drop(build);
                    assert_eq!(faulty.dropped.load(Ordering::SeqCst), 1);
                });
            }
        }
    }

    #[test]
    fn build_bound_response_validation_keeps_only_usable_vectors_and_truthful_coverage() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            for tier in ["fast", "quality"] {
                for fault in [BoundBuildFault::NonFinite, BoundBuildFault::WrongDimension] {
                    let dir = tempfile::tempdir().unwrap();
                    let (stack, fast, quality) = bound_build_stack(tier, fault);
                    let stats = IndexBuilder::new(dir.path())
                        .with_embedder_stack(stack)
                        .add_document("accepted", "valid first document")
                        .add_document("rejected", "fault-trigger")
                        .build(&cx)
                        .await
                        .unwrap();
                    assert_eq!(stats.quality_indexed, 1);
                    assert_eq!(stats.error_count, usize::from(tier == "fast"));
                    assert_eq!(stats.quality_errors.len(), usize::from(tier == "quality"));
                    assert_eq!(stats.doc_count, if tier == "fast" { 1 } else { 2 });
                    assert_eq!(fast.raw_calls.load(Ordering::SeqCst), 0);
                    assert_eq!(quality.raw_calls.load(Ordering::SeqCst), 0);
                    let path = dir.path().join(if tier == "fast" {
                        VECTOR_INDEX_FAST_FILENAME
                    } else {
                        VECTOR_INDEX_QUALITY_FILENAME
                    });
                    let index = frankensearch_index::VectorIndex::open_read_only(&path).unwrap();
                    assert_eq!(index.record_count(), 1);
                    assert_eq!(index.doc_id_at(0).unwrap(), "accepted");
                    assert!(
                        index
                            .vector_at_f32(0)
                            .unwrap()
                            .iter()
                            .all(|value| value.is_finite())
                    );
                }
            }
        });
    }

    #[test]
    fn build_rechecks_both_producers_after_final_progress_callback() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            for tier in ["fast", "quality"] {
                let dir = tempfile::tempdir().unwrap();
                let (stack, fast, quality) = bound_build_stack("", BoundBuildFault::None);
                let changed = if tier == "fast" {
                    Arc::clone(&fast)
                } else {
                    Arc::clone(&quality)
                };
                let error = IndexBuilder::new(dir.path())
                    .with_embedder_stack(stack)
                    .with_progress(move |progress| {
                        if progress.completed == progress.total {
                            changed.changed.store(true, Ordering::SeqCst);
                        }
                    })
                    .add_document("document", "all inference completed successfully")
                    .build(&cx)
                    .await
                    .unwrap_err();
                assert!(
                    matches!(error, SearchError::UnverifiableRemoteSpace { producer, .. }
                    if producer == format!("index_builder.{tier}"))
                );
                assert_eq!(fast.bound_calls.load(Ordering::SeqCst), 1);
                assert_eq!(quality.bound_calls.load(Ordering::SeqCst), 1);
                assert!(!dir.path().join(VECTOR_INDEX_FAST_FILENAME).exists());
                assert!(!dir.path().join(VECTOR_INDEX_QUALITY_FILENAME).exists());
            }
        });
    }

    #[test]
    fn build_identity_refusal_cannot_fall_back_to_raw_inference() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            for tier in ["fast", "quality"] {
                let dir = tempfile::tempdir().unwrap();
                let (stack, fast, quality) =
                    bound_build_stack(tier, BoundBuildFault::RejectIdentity);
                let error = IndexBuilder::new(dir.path())
                    .with_embedder_stack(stack)
                    .add_document("document", "must not be embedded")
                    .build(&cx)
                    .await
                    .unwrap_err();
                assert!(matches!(error, SearchError::UnverifiableRemoteSpace { .. }));
                for embedder in [&fast, &quality] {
                    assert_eq!(embedder.raw_calls.load(Ordering::SeqCst), 0);
                    assert_eq!(embedder.bound_calls.load(Ordering::SeqCst), 0);
                }
                assert!(!dir.path().join(VECTOR_INDEX_FAST_FILENAME).exists());
                assert!(!dir.path().join(VECTOR_INDEX_QUALITY_FILENAME).exists());
            }
        });
    }

    #[test]
    fn build_rejects_persisted_output_contract_before_inference_or_generation_replacement() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            for tier in ["fast", "quality"] {
                let dir = tempfile::tempdir().unwrap();
                let (seed, _, _) = bound_build_stack("", BoundBuildFault::None);
                IndexBuilder::new(dir.path())
                    .with_embedder_stack(seed)
                    .add_document("retained", "previous complete document")
                    .build(&cx)
                    .await
                    .unwrap();
                let before = [VECTOR_INDEX_FAST_FILENAME, VECTOR_INDEX_QUALITY_FILENAME]
                    .map(|name| (name, std::fs::read(dir.path().join(name)).unwrap()));
                let (stack, fast, quality) =
                    bound_build_stack(tier, BoundBuildFault::PersistedOutputContract);
                let error = IndexBuilder::new(dir.path())
                    .with_embedder_stack(stack)
                    .add_document("replacement", "must not be embedded")
                    .build(&cx)
                    .await
                    .unwrap_err();
                assert!(
                    matches!(error, SearchError::InvalidConfig { field, value, .. }
                    if field == format!("{tier}_identity.storage") && value == "output_contract")
                );
                for embedder in [&fast, &quality] {
                    assert_eq!(embedder.raw_calls.load(Ordering::SeqCst), 0);
                    assert_eq!(embedder.bound_calls.load(Ordering::SeqCst), 0);
                }
                for (name, bytes) in &before {
                    assert_eq!(std::fs::read(dir.path().join(name)).unwrap(), *bytes);
                }
                let reopened = TwoTierIndex::open(dir.path(), TwoTierConfig::default()).unwrap();
                assert_eq!(reopened.doc_count(), 1);
                assert!(reopened.has_quality_index());
            }
        });
    }

    /// A producer whose bound batch is its native operation (GH #57). When
    /// `native`, its single bound path refuses, so a build that embedded one
    /// document at a time would fail every document. When `faulty`, texts
    /// steer faults: `reject` fails any batch holding it; `nan`, `short` and
    /// `surplus` corrupt that row or the batch's cardinality; `foreign`
    /// answers under another identity; `foreign-short` / `foreign-surplus`
    /// combine both violations only for multi-input batches; `drift` changes
    /// the producer's own identity while failing the batch; `cancel` cancels
    /// the caller and fails, `racing` cancels it and succeeds.
    struct BatchNativeEmbedder {
        inner: IdentityStubEmbedder,
        native: bool,
        faulty: bool,
        foreign_identity: EmbeddingIdentityBundleV1,
        drifted: AtomicBool,
        identity_cancelled: AtomicBool,
        single_calls: AtomicUsize,
        batches: Mutex<Vec<Vec<String>>>,
    }

    impl BatchNativeEmbedder {
        fn new(id: &'static str, dim: usize, native: bool, faulty: bool) -> Arc<Self> {
            let inner = IdentityStubEmbedder::new(id, dim);
            let mut foreign_identity = inner.identity.clone();
            foreign_identity
                .producer
                .implementation_revision
                .push_str("-foreign");
            Arc::new(Self {
                inner,
                native,
                faulty,
                foreign_identity,
                drifted: AtomicBool::new(false),
                identity_cancelled: AtomicBool::new(false),
                single_calls: AtomicUsize::new(0),
                batches: Mutex::default(),
            })
        }

        fn batch_widths(&self) -> Vec<usize> {
            self.batches.lock().unwrap().iter().map(Vec::len).collect()
        }
    }

    impl Embedder for BatchNativeEmbedder {
        fn embed<'a>(&'a self, cx: &'a Cx, text: &'a str) -> SearchFuture<'a, Vec<f32>> {
            self.inner.embed(cx, text)
        }

        fn embed_bound<'a>(
            &'a self,
            cx: &'a Cx,
            text: &'a str,
        ) -> SearchFuture<'a, frankensearch_core::IdentityBoundEmbedding> {
            self.single_calls.fetch_add(1, Ordering::SeqCst);
            if self.native {
                return Box::pin(async move {
                    Err(SearchError::EmbeddingFailed {
                        model: self.id().to_owned(),
                        source: "a batch-native build must not embed one input at a time".into(),
                    })
                });
            }
            self.inner.embed_bound(cx, text)
        }

        fn embed_batch_bound<'a>(
            &'a self,
            cx: &'a Cx,
            texts: &'a [&'a str],
        ) -> SearchFuture<'a, Vec<frankensearch_core::IdentityBoundEmbedding>> {
            Box::pin(async move {
                self.batches
                    .lock()
                    .unwrap()
                    .push(texts.iter().map(|text| (*text).to_owned()).collect());
                let faulted = |fault: &str| self.faulty && texts.contains(&fault);
                if faulted("identity-cancel") || faulted("identity-cancel-after-error") {
                    self.identity_cancelled.store(true, Ordering::SeqCst);
                }
                if faulted("reject") || faulted("identity-cancel-after-error") {
                    return Err(SearchError::EmbeddingFailed {
                        model: self.id().to_owned(),
                        source: "injected batch rejection".into(),
                    });
                }
                if faulted("drift") {
                    self.drifted.store(true, Ordering::SeqCst);
                    return Err(SearchError::EmbeddingFailed {
                        model: self.id().to_owned(),
                        source: "failed while the producer changed".into(),
                    });
                }
                if faulted("cancel") || faulted("racing") {
                    cx.set_cancel_requested(true);
                }
                if faulted("cancel") {
                    return Err(SearchError::EmbeddingFailed {
                        model: self.id().to_owned(),
                        source: "cancelled provider failure".into(),
                    });
                }
                let mut outputs = Vec::with_capacity(texts.len());
                for text in texts {
                    let mut bound = self.inner.embed_bound(cx, text).await?;
                    if self.faulty && *text == "nan" {
                        bound.values[0] = f32::NAN;
                    }
                    if self.faulty && *text == "zero" {
                        bound.values.fill(0.0);
                    }
                    if self.faulty && *text == "overflow" {
                        bound.values.fill(f32::MAX);
                    }
                    if self.faulty
                        && (*text == "foreign"
                            || (texts.len() > 1
                                && matches!(*text, "foreign-short" | "foreign-surplus")))
                    {
                        bound.identity = self.foreign_identity.clone();
                    }
                    outputs.push(bound);
                }
                if faulted("short") || (texts.len() > 1 && faulted("foreign-short")) {
                    outputs.pop();
                }
                if faulted("surplus") || (texts.len() > 1 && faulted("foreign-surplus")) {
                    outputs.push(outputs[0].clone());
                }
                Ok(outputs)
            })
        }

        fn bound_batch_is_native(&self) -> bool {
            self.native
        }

        fn identity(&self) -> SearchResult<&EmbeddingIdentityBundleV1> {
            if self.identity_cancelled.load(Ordering::SeqCst) {
                Err(SearchError::Cancelled {
                    phase: "provider.identity".to_owned(),
                    reason: "provider cancelled identity lookup".to_owned(),
                })
            } else if self.drifted.load(Ordering::SeqCst) {
                Ok(&self.foreign_identity)
            } else {
                self.inner.identity()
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

    fn batch_native_stack(
        native: [bool; 2],
        faulty_tier: &str,
    ) -> (
        EmbedderStack,
        Arc<BatchNativeEmbedder>,
        Arc<BatchNativeEmbedder>,
    ) {
        let fast = BatchNativeEmbedder::new("batch-fast", 4, native[0], faulty_tier == "fast");
        let quality =
            BatchNativeEmbedder::new("batch-quality", 6, native[1], faulty_tier == "quality");
        let stack = EmbedderStack::from_parts(
            Arc::clone(&fast) as Arc<dyn Embedder>,
            Some(Arc::clone(&quality) as Arc<dyn Embedder>),
        );
        (stack, fast, quality)
    }

    fn indexed_vectors(path: &Path) -> std::collections::BTreeMap<String, Vec<f32>> {
        let index = frankensearch_index::VectorIndex::open_read_only(path).unwrap();
        (0..index.record_count())
            .map(|slot| {
                (
                    index.doc_id_at(slot).unwrap().to_owned(),
                    index.vector_at_f32(slot).unwrap(),
                )
            })
            .collect()
    }

    #[cfg(feature = "quill")]
    async fn assert_quill_source_body(
        cx: &Cx,
        receipt: &LexicalArmReceipt,
        doc_id: &str,
        body: &str,
    ) {
        let lexical = QuillIndex::open(cx, &receipt.path, QuillConfig::default())
            .await
            .unwrap();
        let hits = lexical.search_doc_ids(cx, "*", 10).unwrap();
        let hit = hits.iter().find(|hit| hit.document_id == doc_id).unwrap();
        let content_field = u16::try_from(
            DEFAULT_SCHEMA
                .fields
                .iter()
                .position(|field| field.name == "content")
                .unwrap(),
        )
        .unwrap();
        let stored = lexical
            .search_snapshot()
            .unwrap()
            .stored_field_value(content_field, hit.global_docid)
            .unwrap()
            .unwrap();
        assert_eq!(stored, body.as_bytes());
    }

    /// GH #57: a batch-native producer embeds each `batch_size` group in one
    /// bound call per tier — tails and `batch_size` 1 included — and writes
    /// exactly the vectors its single-input path would.
    #[test]
    fn batch_native_build_embeds_each_group_in_one_bound_call() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let docs = [
                ("d1", "alpha"),
                ("d2", "bravo two"),
                ("d3", "alpha"),
                ("d4", "charlie three"),
                ("d5", "delta"),
            ];
            for (batch_size, widths) in [(2, vec![2, 2, 1]), (1, vec![1; 5]), (8, vec![5])] {
                let dir = tempfile::tempdir().unwrap();
                let exporter = Arc::new(RecordingExporter::default());
                let (stack, fast, quality) = batch_native_stack([true, true], "");
                let mut builder = IndexBuilder::new(dir.path())
                    .with_config(TwoTierConfig::default().with_metrics_exporter(exporter.clone()))
                    .with_embedder_stack(stack)
                    .with_batch_size(batch_size);
                for (id, text) in docs {
                    builder = builder.add_document(id, text);
                }
                let stats = builder.build(&cx).await.unwrap();

                assert_eq!(stats.doc_count, 5);
                assert_eq!(stats.quality_indexed, 5);
                assert!(stats.errors.is_empty() && stats.quality_errors.is_empty());
                let reported_widths = exporter
                    .embedding
                    .lock()
                    .unwrap()
                    .iter()
                    .map(|metrics| metrics.batch_size)
                    .collect::<Vec<_>>();
                assert_eq!(
                    reported_widths,
                    widths.iter().flat_map(|&w| [w, w]).collect::<Vec<_>>(),
                    "metrics report the real request width, fast then quality per group"
                );
                for (name, embedder) in [
                    (VECTOR_INDEX_FAST_FILENAME, &fast),
                    (VECTOR_INDEX_QUALITY_FILENAME, &quality),
                ] {
                    assert_eq!(embedder.single_calls.load(Ordering::SeqCst), 0);
                    assert_eq!(embedder.batch_widths(), widths);
                    let vectors = indexed_vectors(&dir.path().join(name));
                    assert_eq!(vectors.len(), docs.len());
                    for (id, text) in docs {
                        let single = embedder.inner.embed(&cx, text).await.unwrap();
                        assert_eq!(vectors[id], single, "{name} vector for {id}");
                    }
                }
            }
        });
    }

    /// GH #57: an input that fails its batch is found by bisection with the
    /// same producer and fails alone — in the fast tier it enters no vector
    /// tier, in the quality tier it stays fast-only — while its neighbours
    /// keep their vectors.
    #[test]
    fn batch_native_build_isolates_a_bad_document_by_bisection() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            for tier in ["fast", "quality"] {
                for fault in ["reject", "nan", "short", "surplus"] {
                    let dir = tempfile::tempdir().unwrap();
                    let (stack, fast, quality) = batch_native_stack([true, true], tier);
                    let stats = IndexBuilder::new(dir.path())
                        .with_embedder_stack(stack)
                        .with_batch_size(4)
                        .add_document("a", "first")
                        .add_document("b", "second")
                        .add_document("bad", fault)
                        .add_document("d", "fourth")
                        .build(&cx)
                        .await
                        .unwrap();

                    let case = format!("{tier}/{fault}");
                    let (faulty, clean) = if tier == "fast" {
                        (&fast, &quality)
                    } else {
                        (&quality, &fast)
                    };
                    assert_eq!(faulty.batch_widths(), [4, 2, 2, 1, 1], "{case}");
                    assert_eq!(faulty.batches.lock().unwrap()[3], [fault], "{case}");
                    let clean_widths = if tier == "fast" { [3] } else { [4] };
                    assert_eq!(clean.batch_widths(), clean_widths, "{case}");
                    let failed = if tier == "fast" {
                        assert_eq!(stats.doc_count, 3, "{case}");
                        assert!(stats.quality_errors.is_empty(), "{case}");
                        &stats.errors
                    } else {
                        assert_eq!(stats.doc_count, 4, "{case}");
                        assert!(stats.errors.is_empty(), "{case}");
                        &stats.quality_errors
                    };
                    assert_eq!(
                        failed.iter().map(|(id, _)| id.as_str()).collect::<Vec<_>>(),
                        ["bad"],
                        "{case}"
                    );
                    assert_eq!(stats.quality_indexed, 3, "{case}");
                    let name = if tier == "fast" {
                        VECTOR_INDEX_FAST_FILENAME
                    } else {
                        VECTOR_INDEX_QUALITY_FILENAME
                    };
                    let vectors = indexed_vectors(&dir.path().join(name));
                    assert_eq!(
                        vectors.keys().map(String::as_str).collect::<Vec<_>>(),
                        ["a", "b", "d"],
                        "{case}"
                    );
                    assert!(vectors.values().flatten().all(|value| value.is_finite()));
                    // bd-8nqz.3: the failed document is still lexically searchable.
                    #[cfg(feature = "quill")]
                    {
                        let receipt = stats.lexical.expect("default Quill receipt");
                        assert_eq!(receipt.indexed, 4, "{case}");
                        let lexical = QuillIndex::open(&cx, &receipt.path, QuillConfig::default())
                            .await
                            .unwrap();
                        let hits = lexical.search_results(&cx, fault, 10).unwrap();
                        assert_eq!(hits.len(), 1, "{case}");
                        assert_eq!(hits[0].doc_id, "bad", "{case}");
                    }
                }
            }
        });
    }

    #[test]
    fn batch_native_build_keeps_valid_rows_after_numeric_record_refusals() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            for tier in ["fast", "quality"] {
                for fault in ["zero", "overflow"] {
                    let dir = tempfile::tempdir().unwrap();
                    let exporter = Arc::new(RecordingExporter::default());
                    let (stack, fast, quality) = batch_native_stack([true, true], tier);
                    let stats = IndexBuilder::new(dir.path())
                        .with_config(
                            TwoTierConfig::default().with_metrics_exporter(exporter.clone()),
                        )
                        .with_embedder_stack(stack)
                        .with_batch_size(4)
                        .add_document("bad", fault)
                        .add_document("good", "survivor")
                        .build(&cx)
                        .await
                        .unwrap();
                    let fast_failed = tier == "fast";
                    assert_eq!(stats.doc_count, if fast_failed { 1 } else { 2 });
                    assert_eq!(stats.error_count, usize::from(fast_failed));
                    assert_eq!(stats.quality_indexed, 1);
                    assert_eq!(stats.quality_errors.len(), usize::from(!fast_failed));
                    assert_eq!(exporter.errors.lock().unwrap().len(), 1);
                    // The bound batch remains valid as a producer response.
                    // Its unusable row is isolated at the storage admission
                    // boundary, without repeating otherwise valid inference.
                    assert_eq!(fast.batch_widths(), [2]);
                    assert_eq!(quality.batch_widths(), [if fast_failed { 1 } else { 2 }]);
                    for (name, expected) in [
                        (
                            VECTOR_INDEX_FAST_FILENAME,
                            if fast_failed {
                                vec!["good"]
                            } else {
                                vec!["bad", "good"]
                            },
                        ),
                        (VECTOR_INDEX_QUALITY_FILENAME, vec!["good"]),
                    ] {
                        let vectors = indexed_vectors(&dir.path().join(name));
                        assert_eq!(
                            vectors.keys().map(String::as_str).collect::<Vec<_>>(),
                            expected
                        );
                    }
                }
            }
        });
    }

    #[test]
    fn all_quality_record_refusals_replace_the_corpus_with_fast_only_coverage() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let dir = tempfile::tempdir().unwrap();
            IndexBuilder::new(dir.path())
                .with_embedder_stack(stub_stack())
                .add_document("retired", "old complete corpus")
                .build(&cx)
                .await
                .unwrap();
            let (stack, _, _) = batch_native_stack([true, true], "quality");
            let stats = IndexBuilder::new(dir.path())
                .with_embedder_stack(stack)
                .add_document("zero", "zero")
                .add_document("overflow", "overflow")
                .build(&cx)
                .await
                .expect("every fast row remains usable when every quality record is refused");
            assert_eq!(stats.doc_count, 2);
            assert_eq!(stats.error_count, 0);
            assert_eq!(stats.quality_indexed, 0);
            assert_eq!(stats.quality_errors.len(), 2);
            assert!(!stats.has_quality_index);
            let reopened = TwoTierIndex::open(dir.path(), TwoTierConfig::default()).unwrap();
            assert_eq!(reopened.doc_count(), 2);
            assert!(!reopened.has_quality_index());
            for doc_id in ["zero", "overflow"] {
                assert!(reopened.fast_vector_for_doc_id(doc_id).unwrap().is_some());
                assert!(
                    reopened
                        .quality_vector_for_doc_id(doc_id)
                        .unwrap()
                        .is_none()
                );
            }
            assert!(
                reopened
                    .fast_vector_for_doc_id("retired")
                    .unwrap()
                    .is_none()
            );
            #[cfg(feature = "quill")]
            {
                let receipt = stats.lexical.as_ref().unwrap();
                assert_eq!(receipt.indexed, 2);
                assert_quill_source_body(&cx, receipt, "zero", "zero").await;
                assert_quill_source_body(&cx, receipt, "overflow", "overflow").await;
            }
        });
    }

    /// A native batch must never embed a later duplicate, including when the
    /// first occurrence is rejected by batch bisection. Both tiers keep the
    /// same source owner across batch boundaries.
    #[test]
    fn batch_native_build_reserves_failed_source_ids_before_embedding() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            for batch_size in [1, 4] {
                for native in [[true, true], [true, false]] {
                    let dir = tempfile::tempdir().unwrap();
                    let (stack, fast, quality) = batch_native_stack(native, "fast");
                    let stats = IndexBuilder::new(dir.path())
                        .with_embedder_stack(stack)
                        .with_batch_size(batch_size)
                        .add_document("shared", "reject")
                        .add_document("shared", "rejectedduplicate")
                        .add_document("other", "survivor")
                        .build(&cx)
                        .await
                        .unwrap();

                    assert_eq!(stats.source_count, 3);
                    assert_eq!(stats.doc_count, 1);
                    assert_eq!(stats.error_count, 2);
                    assert_eq!(stats.quality_indexed, 1);
                    assert!(stats.quality_errors.is_empty());
                    assert!(stats.errors.iter().all(|(id, _)| id == "shared"));
                    assert!(stats.errors[1].1.contains("duplicate source document ID"));
                    assert_eq!(fast.single_calls.load(Ordering::SeqCst), 0);
                    assert_eq!(
                        quality.single_calls.load(Ordering::SeqCst),
                        usize::from(!native[1]),
                    );
                    for (name, embedder) in [
                        (VECTOR_INDEX_FAST_FILENAME, &fast),
                        (VECTOR_INDEX_QUALITY_FILENAME, &quality),
                    ] {
                        assert!(
                            embedder
                                .batches
                                .lock()
                                .unwrap()
                                .iter()
                                .flatten()
                                .all(|text| text != "rejectedduplicate"),
                            "duplicate bodies must never reach {name} inference",
                        );
                        let vectors = indexed_vectors(&dir.path().join(name));
                        assert_eq!(
                            vectors.keys().map(String::as_str).collect::<Vec<_>>(),
                            ["other"]
                        );
                        assert_eq!(
                            vectors["other"],
                            embedder.inner.embed(&cx, "survivor").await.unwrap()
                        );
                    }
                    #[cfg(feature = "quill")]
                    {
                        let receipt = stats.lexical.as_ref().unwrap();
                        assert_eq!(
                            (receipt.attempted, receipt.indexed, receipt.errors.len()),
                            (3, 2, 1)
                        );
                        assert_eq!(receipt.errors[0].0, "shared");
                        assert!(receipt.published);
                        assert_quill_source_body(&cx, receipt, "shared", "reject").await;
                    }
                }
            }
        });
    }

    /// GH #57: a foreign response identity, a producer that changed while its
    /// batch failed, or a cancellation (failed or racing a success) ends the
    /// build without splitting the batch, is exported, and writes nothing.
    #[test]
    fn batch_native_build_stops_on_foreign_identity_or_cancellation() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            for tier in ["fast", "quality"] {
                for fault in [
                    "foreign",
                    "foreign-short",
                    "foreign-surplus",
                    "drift",
                    "cancel",
                    "racing",
                    "identity-cancel",
                    "identity-cancel-after-error",
                ] {
                    let dir = tempfile::tempdir().unwrap();
                    let exporter = Arc::new(RecordingExporter::default());
                    let (stack, fast, quality) = batch_native_stack([true, true], tier);
                    let error = IndexBuilder::new(dir.path())
                        .with_config(
                            TwoTierConfig::default().with_metrics_exporter(exporter.clone()),
                        )
                        .with_embedder_stack(stack)
                        .with_batch_size(4)
                        .add_document("a", "first")
                        .add_document("bad", fault)
                        .add_document("c", "third")
                        .build(&cx)
                        .await
                        .unwrap_err();
                    cx.set_cancel_requested(false);

                    let case = format!("{tier}/{fault}");
                    if fault.starts_with("identity-cancel") {
                        assert!(
                            matches!(error, SearchError::Cancelled { ref phase, ref reason }
                                if phase == "provider.identity"
                                    && reason == "provider cancelled identity lookup"),
                            "{case}: {error:?}"
                        );
                    } else if matches!(fault, "cancel" | "racing") {
                        assert!(matches!(error, SearchError::Cancelled { .. }), "{case}");
                    } else {
                        assert!(
                            matches!(&error, SearchError::UnverifiableRemoteSpace { producer, .. }
                            if *producer == format!("index_builder.{tier}")),
                            "{case}: {error:?}"
                        );
                    }
                    let faulty = if tier == "fast" { &fast } else { &quality };
                    assert_eq!(faulty.batch_widths(), [3], "{case}: no split");
                    assert_eq!(exporter.errors.lock().unwrap().len(), 1, "{case}");
                    assert!(!dir.path().join(VECTOR_INDEX_FAST_FILENAME).exists());
                    assert!(!dir.path().join(VECTOR_INDEX_QUALITY_FILENAME).exists());
                }
            }
        });
    }

    /// GH #57: a producer that does not declare a native bound batch — the
    /// core default, which a provider overriding only `embed_bound` keeps —
    /// is embedded one document at a time, beside a tier that does batch.
    #[test]
    fn bound_producers_without_native_batches_keep_one_call_per_document() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            for native in [[false, false], [true, false], [false, true]] {
                let dir = tempfile::tempdir().unwrap();
                let (stack, fast, quality) = batch_native_stack(native, "");
                let stats = IndexBuilder::new(dir.path())
                    .with_embedder_stack(stack)
                    .add_document("a", "first")
                    .add_document("b", "second")
                    .add_document("c", "third")
                    .build(&cx)
                    .await
                    .unwrap();
                assert_eq!((stats.doc_count, stats.quality_indexed), (3, 3));
                for (embedder, batches) in [(&fast, native[0]), (&quality, native[1])] {
                    let (widths, singles) = if batches { (vec![3], 0) } else { (vec![], 3) };
                    assert_eq!(embedder.batch_widths(), widths, "{native:?}");
                    assert_eq!(embedder.single_calls.load(Ordering::SeqCst), singles);
                }
            }
        });
    }

    #[test]
    fn build_fast_only() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let dir = tempfile::tempdir().unwrap();
            let stats = IndexBuilder::new(dir.path())
                .with_embedder_stack(fast_only_stack())
                .add_document("doc-1", "Test content")
                .build(&cx)
                .await
                .unwrap();

            assert_eq!(stats.doc_count, 1);
            assert!(!stats.has_quality_index);

            let index = TwoTierIndex::open(dir.path(), TwoTierConfig::default()).unwrap();
            assert!(!index.has_quality_index());
        });
    }

    #[test]
    fn build_empty_documents_returns_error() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let dir = tempfile::tempdir().unwrap();
            let result = IndexBuilder::new(dir.path())
                .with_embedder_stack(stub_stack())
                .build(&cx)
                .await;

            assert!(result.is_err());
        });
    }

    #[test]
    fn build_with_progress_callback() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let dir = tempfile::tempdir().unwrap();
            let progress_count = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let counter = progress_count.clone();

            let stats = IndexBuilder::new(dir.path())
                .with_embedder_stack(stub_stack())
                .with_batch_size(2)
                .add_document("doc-1", "First")
                .add_document("doc-2", "Second")
                .add_document("doc-3", "Third")
                .with_progress(move |_p| {
                    counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                })
                .build(&cx)
                .await
                .unwrap();

            assert_eq!(stats.doc_count, 3);
            assert!(progress_count.load(std::sync::atomic::Ordering::Relaxed) > 0);
        });
    }

    #[test]
    fn build_with_title() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let dir = tempfile::tempdir().unwrap();
            let stats = IndexBuilder::new(dir.path())
                .with_embedder_stack(stub_stack())
                .add_document_with_title("doc-1", "Content here", "My Title")
                .build(&cx)
                .await
                .unwrap();

            assert_eq!(stats.doc_count, 1);
        });
    }

    #[test]
    fn build_with_multiple_documents() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let dir = tempfile::tempdir().unwrap();
            let docs = vec![
                IndexableDocument::new("a", "Alpha content"),
                IndexableDocument::new("b", "Beta content"),
                IndexableDocument::new("c", "Gamma content"),
            ];

            let stats = IndexBuilder::new(dir.path())
                .with_embedder_stack(stub_stack())
                .add_documents(docs)
                .build(&cx)
                .await
                .unwrap();

            assert_eq!(stats.doc_count, 3);
        });
    }

    #[cfg(any(feature = "lexical", feature = "quill"))]
    #[test]
    fn build_wires_lexical_index_when_feature_enabled() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let dir = tempfile::tempdir().unwrap();
            let stats = IndexBuilder::new(dir.path())
                .with_embedder_stack(stub_stack())
                .add_document("doc-1", "Alpha retrieval content")
                .add_document("doc-2", "Beta ranking content")
                .build(&cx)
                .await
                .unwrap();

            assert_eq!(stats.doc_count, 2);

            #[cfg(feature = "quill")]
            let hits = {
                let lexical =
                    QuillIndex::open(&cx, dir.path().join("lexical"), QuillConfig::default())
                        .await
                        .unwrap();
                lexical.search_results(&cx, "Alpha", 5).unwrap()
            };
            #[cfg(all(feature = "lexical", not(feature = "quill")))]
            let hits = {
                let lexical = TantivyIndex::open(&dir.path().join("lexical")).unwrap();
                lexical.search(&cx, "Alpha", 5).await.unwrap()
            };
            assert!(!hits.is_empty());
        });
    }

    #[cfg(feature = "lexical-tantivy")]
    struct TantivyBuilderTestDir(Option<tempfile::TempDir>);

    #[cfg(feature = "lexical-tantivy")]
    impl std::ops::Deref for TantivyBuilderTestDir {
        type Target = std::path::Path;

        fn deref(&self) -> &Self::Target {
            self.0
                .as_ref()
                .expect("live Tantivy builder fixture")
                .path()
        }
    }

    #[cfg(feature = "lexical-tantivy")]
    impl AsRef<std::path::Path> for TantivyBuilderTestDir {
        fn as_ref(&self) -> &std::path::Path {
            self
        }
    }

    #[cfg(feature = "lexical-tantivy")]
    impl AsRef<std::ffi::OsStr> for TantivyBuilderTestDir {
        fn as_ref(&self) -> &std::ffi::OsStr {
            self.as_os_str()
        }
    }

    #[cfg(feature = "lexical-tantivy")]
    impl Drop for TantivyBuilderTestDir {
        fn drop(&mut self) {
            if std::thread::panicking()
                && let Some(dir) = self.0.take()
            {
                let path = dir.keep();
                eprintln!(
                    "retained Tantivy builder fixture on panic: {}",
                    path.display()
                );
            }
        }
    }

    #[cfg(feature = "lexical-tantivy")]
    fn retained_tantivy_builder_dir() -> TantivyBuilderTestDir {
        let dir = tempfile::Builder::new()
            .prefix("frankensearch-tantivy-builder-")
            .tempdir()
            .expect("create Tantivy builder fixture");
        TantivyBuilderTestDir(Some(dir))
    }

    #[cfg(all(feature = "hash", feature = "lexical-tantivy"))]
    fn tantivy_hash_stack() -> EmbedderStack {
        EmbedderStack::from_parts(
            Arc::new(frankensearch_embed::HashEmbedder::default_256()),
            None,
        )
    }

    #[cfg(all(feature = "hash", feature = "lexical-tantivy"))]
    #[test]
    fn tantivy_builder_explicit_selection_publishes_queryable_index() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let dir = retained_tantivy_builder_dir();
            let stats = IndexBuilder::new(&dir)
                .with_embedder_stack(tantivy_hash_stack())
                .with_tantivy_lexical()
                .add_document_with_title("doc-alpha", "ordinary body", "sentinelalpha")
                .add_document("doc-beta", "sentinelbeta retrieval")
                .build(&cx)
                .await
                .expect("publish explicit Tantivy index");

            assert_eq!(stats.source_count, 2);
            assert_eq!(stats.doc_count, 2);
            assert_eq!(stats.error_count, 0);
            let receipt = stats.lexical.expect("Tantivy receipt");
            assert_eq!(receipt.backend, "tantivy");
            assert_eq!(receipt.path, dir.join("lexical"));
            assert_eq!(receipt.attempted, 2);
            assert_eq!(receipt.indexed, 2);
            assert!(receipt.errors.is_empty());
            assert!(receipt.published);
            assert!(stats.size_bytes.lexical > 0);
            assert_eq!(
                stats.size_bytes.total,
                stats.size_bytes.vector_fast
                    + stats.size_bytes.vector_quality
                    + stats.size_bytes.lexical,
            );
            let vectors = TwoTierIndex::open(&dir, TwoTierConfig::default())
                .expect("reopen vector generation from the same build");
            assert_eq!(vectors.doc_count(), 2);
            let lexical = TantivyIndex::open_read_only(&receipt.path)
                .expect("reopen the committed Tantivy generation");
            for (query, expected) in [("sentinelalpha", "doc-alpha"), ("sentinelbeta", "doc-beta")]
            {
                let hits = lexical.search(&cx, query, 10).await.expect("query Tantivy");
                assert_eq!(hits.len(), 1);
                assert_eq!(hits[0].doc_id, expected);
            }
        });
    }

    #[cfg(all(feature = "hash", feature = "lexical-tantivy"))]
    #[test]
    fn tantivy_builder_admits_empty_lexical_directory() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let dir = retained_tantivy_builder_dir();
            let lexical_path = dir.join("lexical");
            std::fs::create_dir(&lexical_path).expect("create empty lexical directory");
            let stats = IndexBuilder::new(&dir)
                .with_embedder_stack(tantivy_hash_stack())
                .with_tantivy_lexical()
                .add_document("doc-empty-dir", "emptydirsentinel")
                .build(&cx)
                .await
                .expect("build into an empty lexical directory");
            let receipt = stats.lexical.expect("published lexical receipt");
            assert_eq!(receipt.backend, "tantivy");
            assert_eq!(receipt.indexed, 1);
            assert!(receipt.published);
            let lexical = TantivyIndex::open_read_only(&lexical_path).expect("reopen Tantivy");
            let hits = lexical
                .search(&cx, "emptydirsentinel", 10)
                .await
                .expect("query the published generation");
            assert_eq!(hits.len(), 1);
            assert_eq!(hits[0].doc_id, "doc-empty-dir");
        });
    }

    #[cfg(feature = "lexical-tantivy")]
    #[test]
    fn tantivy_builder_replaces_existing_corpus_and_upserts_once() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let dir = retained_tantivy_builder_dir();
            IndexBuilder::new(&dir)
                .with_embedder_stack(stub_stack())
                .with_tantivy_lexical()
                .add_document("doc-upsert", "oldsentinel")
                .add_document("doc-removed", "removedsentinel")
                .add_document("doc-empty", "")
                .build(&cx)
                .await
                .expect("publish original corpus");

            // Repeating the replacement must neither duplicate supplied IDs
            // nor resurrect documents omitted from the requested corpus.
            for _ in 0..2 {
                let stats = IndexBuilder::new(&dir)
                    .with_embedder_stack(stub_stack())
                    .with_tantivy_lexical()
                    .add_document("doc-upsert", "newsentinel improved")
                    .add_document("doc-added", "addedsentinel")
                    .build(&cx)
                    .await
                    .expect("replace the existing Tantivy corpus");
                assert_eq!(stats.source_count, 2);
                assert_eq!(stats.doc_count, 2);
                assert_eq!(stats.quality_indexed, 2);
                let receipt = stats.lexical.expect("replacement receipt");
                assert_eq!(receipt.attempted, 2);
                assert_eq!(receipt.indexed, 2);
                assert!(receipt.errors.is_empty());
                assert!(receipt.published);

                let lexical = TantivyIndex::open_read_only(&dir.join("lexical"))
                    .expect("reopen replaced index");
                assert_eq!(LexicalRead::doc_count(&lexical).unwrap(), 2);
                let ids: Vec<_> = lexical
                    .all_doc_ids()
                    .unwrap()
                    .into_iter()
                    .map(|id| id.to_string())
                    .collect();
                assert_eq!(ids, vec!["doc-added", "doc-upsert"]);
                for query in ["oldsentinel", "removedsentinel"] {
                    assert!(lexical.search(&cx, query, 10).await.unwrap().is_empty());
                }
                for (query, expected) in [
                    ("newsentinel", "doc-upsert"),
                    ("addedsentinel", "doc-added"),
                ] {
                    let hits = lexical.search(&cx, query, 10).await.unwrap();
                    assert_eq!(hits.len(), 1);
                    assert_eq!(hits[0].doc_id, expected);
                }

                let vectors = TwoTierIndex::open(&dir, TwoTierConfig::default()).unwrap();
                assert_eq!(vectors.doc_count(), 2);
                for id in ["doc-upsert", "doc-added"] {
                    assert!(vectors.fast_vector_for_doc_id(id).unwrap().is_some());
                    assert!(vectors.quality_vector_for_doc_id(id).unwrap().is_some());
                }
                for id in ["doc-removed", "doc-empty"] {
                    assert!(vectors.fast_vector_for_doc_id(id).unwrap().is_none());
                    assert!(vectors.quality_vector_for_doc_id(id).unwrap().is_none());
                }
            }
        });
    }

    #[cfg(all(feature = "hash", feature = "lexical-tantivy"))]
    #[test]
    fn tantivy_builder_writer_conflict_preserves_existing_vectors_and_documents() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let dir = retained_tantivy_builder_dir();
            IndexBuilder::new(&dir)
                .with_embedder_stack(tantivy_hash_stack())
                .with_tantivy_lexical()
                .add_document("doc-retained", "retainedwritersentinel")
                .build(&cx)
                .await
                .expect("publish existing generation");
            let lexical_path = dir.join("lexical");
            let existing = TantivyIndex::open(&lexical_path).expect("hold existing writer");
            let vector_path = dir.join(VECTOR_INDEX_FAST_FILENAME);
            let before_vectors = std::fs::read(&vector_path).expect("read existing vectors");
            let before_meta = std::fs::read(lexical_path.join("meta.json"))
                .expect("read existing Tantivy metadata");
            let error = IndexBuilder::new(&dir)
                .with_embedder_stack(tantivy_hash_stack())
                .with_tantivy_lexical()
                .add_document("doc-refused", "refusedwritersentinel")
                .build(&cx)
                .await
                .expect_err("writer contention must refuse before replacing vectors");
            assert!(matches!(
                error,
                SearchError::SubsystemError {
                    subsystem: "tantivy",
                    ..
                }
            ));
            assert_eq!(std::fs::read(&vector_path).unwrap(), before_vectors);
            assert_eq!(
                std::fs::read(lexical_path.join("meta.json")).unwrap(),
                before_meta,
            );
            let hits = existing
                .search(&cx, "retainedwritersentinel", 10)
                .await
                .expect("query retained document while original writer remains live");
            assert_eq!(hits.len(), 1);
            assert_eq!(hits[0].doc_id, "doc-retained");
            assert!(
                existing
                    .search(&cx, "refusedwritersentinel", 10)
                    .await
                    .expect("query refused document")
                    .is_empty()
            );
        });
    }

    #[cfg(all(feature = "hash", feature = "lexical-tantivy"))]
    #[test]
    fn tantivy_builder_late_writer_creation_failure_preserves_existing_vectors() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let dir = retained_tantivy_builder_dir();
            let mut vectors = TwoTierIndex::create(&dir, TwoTierConfig::default()).unwrap();
            vectors
                .add_fast_record("doc-retained", &[1.0, 0.0])
                .unwrap();
            drop(vectors.finish().unwrap());
            let vector_path = dir.join(VECTOR_INDEX_FAST_FILENAME);
            let before_vectors = std::fs::read(&vector_path).unwrap();
            let lexical_path = dir.join("lexical");
            let obstruction = lexical_path.clone();
            let error = IndexBuilder::new(&dir)
                .with_embedder_stack(tantivy_hash_stack())
                .with_tantivy_lexical()
                .with_progress(move |_| {
                    std::fs::write(&obstruction, b"retained late obstruction").unwrap();
                })
                .add_document("doc-refused", "latewriterfailure")
                .build(&cx)
                .await
                .expect_err("late writer admission failure precedes vector publication");
            assert!(matches!(
                error,
                SearchError::SubsystemError {
                    subsystem: "tantivy",
                    ..
                }
            ));
            assert_eq!(std::fs::read(&vector_path).unwrap(), before_vectors);
            assert_eq!(
                std::fs::read(&lexical_path).unwrap(),
                b"retained late obstruction",
            );
        });
    }

    #[cfg(all(feature = "hash", feature = "lexical-tantivy"))]
    #[test]
    fn tantivy_builder_refuses_mixed_markers_before_touching_vectors() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            for marker in ["MANIFEST", "MANIFEST.prev", "CURRENT"] {
                let dir = retained_tantivy_builder_dir();
                let lexical_path = dir.join("lexical");
                let lexical = TantivyIndex::create(&lexical_path).expect("create Tantivy");
                frankensearch_core::traits::LexicalWrite::index_documents(
                    &lexical,
                    &cx,
                    &[IndexableDocument::new(
                        "doc-retained",
                        "mixedmarkersentinel",
                    )],
                )
                .await
                .expect("index retained document");
                frankensearch_core::traits::LexicalWrite::commit(&lexical, &cx)
                    .await
                    .expect("publish retained document");
                drop(lexical);
                let marker_path = lexical_path.join(marker);
                std::fs::write(&marker_path, b"retained conflicting marker").unwrap();
                let before_meta = std::fs::read(lexical_path.join("meta.json")).unwrap();
                assert!(crate::open_lexical(&cx, &dir).await.is_err());
                let error = IndexBuilder::new(&dir)
                    .with_embedder_stack(tantivy_hash_stack())
                    .with_tantivy_lexical()
                    .with_progress(|_| panic!("mixed layout must refuse before embedding"))
                    .add_document("doc-refused", "refusedmixedsentinel")
                    .build(&cx)
                    .await
                    .expect_err("readable Tantivy does not authorize a mixed layout");
                assert!(matches!(
                    error,
                    SearchError::InvalidConfig { field, .. } if field == "data_dir/lexical"
                ));
                assert!(!dir.join(VECTOR_INDEX_FAST_FILENAME).exists());
                assert!(!dir.join(VECTOR_INDEX_QUALITY_FILENAME).exists());
                assert_eq!(
                    std::fs::read(&marker_path).unwrap(),
                    b"retained conflicting marker",
                );
                assert_eq!(
                    std::fs::read(lexical_path.join("meta.json")).unwrap(),
                    before_meta,
                );
                let lexical = TantivyIndex::open_read_only(&lexical_path).unwrap();
                let hits = lexical
                    .search(&cx, "mixedmarkersentinel", 10)
                    .await
                    .unwrap();
                assert_eq!(hits.len(), 1);
                assert_eq!(hits[0].doc_id, "doc-retained");
            }
        });
    }

    #[cfg(all(feature = "hash", feature = "lexical-tantivy"))]
    #[test]
    fn tantivy_builder_refuses_foreign_schema_without_replacing_vectors() {
        use frankensearch_lexical::{
            Count, Index, IndexRecordOption, IndexWriter, Schema, TantivyDocument, Term, TermQuery,
        };

        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let dir = retained_tantivy_builder_dir();
            let lexical_path = dir.join("lexical");
            std::fs::create_dir(&lexical_path).unwrap();
            let template = TantivyIndex::in_memory().unwrap();
            let template_schema = template.index_handle().schema();
            let tokenizers = template.index_handle().tokenizers().clone();
            let mut fields: Vec<_> = template_schema
                .fields()
                .map(|(_, entry)| entry.clone())
                .collect();
            drop(template);
            // Every field has the shipping name and options, but the adapter's
            // hard-coded ID/content handles point at the wrong fields.
            fields.swap(0, 1);
            let mut schema = Schema::builder();
            for field in fields {
                schema.add_field(field);
            }
            let schema = schema.build();
            let id = schema.get_field("id").unwrap();
            let mut foreign = Index::create_in_dir(&lexical_path, schema).unwrap();
            foreign.set_tokenizers(tokenizers);
            let mut writer: IndexWriter = foreign.writer(50_000_000).unwrap();
            let mut document = TantivyDocument::default();
            document.add_text(id, "doc-retained");
            writer.add_document(document).unwrap();
            writer.commit().unwrap();
            drop(writer);

            let mut vectors = TwoTierIndex::create(&dir, TwoTierConfig::default()).unwrap();
            vectors
                .add_fast_record("doc-retained", &[1.0, 0.0])
                .unwrap();
            drop(vectors.finish().unwrap());
            let vector_path = dir.join(VECTOR_INDEX_FAST_FILENAME);
            let before_vectors = std::fs::read(&vector_path).unwrap();
            let before_meta = std::fs::read(lexical_path.join("meta.json")).unwrap();
            let error = IndexBuilder::new(&dir)
                .with_embedder_stack(tantivy_hash_stack())
                .with_tantivy_lexical()
                .add_document("doc-refused", "foreign schema must not accept writes")
                .build(&cx)
                .await
                .expect_err("openable Tantivy is not sufficient adapter-schema admission");
            assert!(matches!(
                error,
                SearchError::InvalidConfig { field, .. } if field == "data_dir/lexical.schema"
            ));
            assert_eq!(std::fs::read(&vector_path).unwrap(), before_vectors);
            assert_eq!(
                std::fs::read(lexical_path.join("meta.json")).unwrap(),
                before_meta,
            );
            let reader: frankensearch_lexical::IndexReader = foreign.reader().unwrap();
            let retained = TermQuery::new(
                Term::from_field_text(id, "doc-retained"),
                IndexRecordOption::Basic,
            );
            assert_eq!(reader.searcher().search(&retained, &Count).unwrap(), 1);
        });
    }

    #[cfg(all(feature = "hash", feature = "lexical-tantivy"))]
    #[test]
    fn tantivy_builder_refuses_unidentifiable_corpus_before_replacing_vectors() {
        use frankensearch_lexical::{
            Count, DocAddress, Index, IndexReader, IndexRecordOption, IndexWriter, TantivyDocument,
            Term, TermQuery,
        };

        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let dir = retained_tantivy_builder_dir();
            let lexical_path = dir.join("lexical");
            std::fs::create_dir(&lexical_path).unwrap();
            let template = TantivyIndex::in_memory().unwrap();
            let schema = template.index_handle().schema();
            let tokenizers = template.index_handle().tokenizers().clone();
            let id = schema.get_field("id").unwrap();
            let content = schema.get_field("content").unwrap();
            drop(template);
            let mut incumbent = Index::create_in_dir(&lexical_path, schema).unwrap();
            incumbent.set_tokenizers(tokenizers);
            let mut writer: IndexWriter = incumbent.writer(50_000_000).unwrap();
            let mut damaged = TantivyDocument::default();
            damaged.add_text(content, "orphansentinel");
            writer.add_document(damaged).unwrap();
            writer.commit().unwrap();
            drop(writer);

            // This is the exact adapter schema and one real searchable,
            // committed row, but its stored identifier cannot be enumerated.
            let reader: IndexReader = incumbent.reader().unwrap();
            let query = TermQuery::new(
                Term::from_field_text(content, "orphansentinel"),
                IndexRecordOption::Basic,
            );
            assert_eq!(reader.searcher().search(&query, &Count).unwrap(), 1);
            let stored: TantivyDocument = reader
                .searcher()
                .doc(DocAddress::new(0, 0))
                .expect("read the actual stored fixture");
            assert!(stored.get_first(id).is_none());
            let admitted = TantivyIndex::open_read_only(&lexical_path).unwrap();
            assert_eq!(LexicalRead::doc_count(&admitted).unwrap(), 1);
            drop(admitted);

            let mut vectors = TwoTierIndex::create(&dir, TwoTierConfig::default()).unwrap();
            vectors
                .add_record("retained", &[1.0, 0.0], Some(&[0.0, 1.0]))
                .unwrap();
            drop(vectors.finish().unwrap());
            let vector_paths = [
                dir.join(VECTOR_INDEX_FAST_FILENAME),
                dir.join(VECTOR_INDEX_QUALITY_FILENAME),
            ];
            let before_vectors: Vec<_> = vector_paths
                .iter()
                .map(|path| std::fs::read(path).unwrap())
                .collect();
            let before_meta = std::fs::read(lexical_path.join("meta.json")).unwrap();
            let progress = Arc::new(AtomicUsize::new(0));
            let observed = Arc::clone(&progress);
            let error = IndexBuilder::new(&dir)
                .with_embedder_stack(tantivy_hash_stack())
                .with_tantivy_lexical()
                .with_progress(move |_| {
                    observed.fetch_add(1, Ordering::SeqCst);
                })
                .add_document("replacement", "replacementsentinel")
                .build(&cx)
                .await
                .expect_err("unidentifiable incumbent rows must refuse before publication");
            assert!(matches!(
                error,
                SearchError::SubsystemError {
                    subsystem: "tantivy.document_id",
                    ..
                }
            ));
            assert_eq!(progress.load(Ordering::SeqCst), 0);
            for (path, before) in vector_paths.iter().zip(&before_vectors) {
                assert_eq!(&std::fs::read(path).unwrap(), before);
            }
            assert_eq!(
                std::fs::read(lexical_path.join("meta.json")).unwrap(),
                before_meta,
            );
        });
    }

    #[cfg(all(feature = "hash", feature = "lexical-tantivy"))]
    #[test]
    fn tantivy_builder_preserves_legacy_schema_without_ordinal_field() {
        use frankensearch_lexical::{Index, Schema};

        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let dir = retained_tantivy_builder_dir();
            let lexical_path = dir.join("lexical");
            std::fs::create_dir(&lexical_path).unwrap();
            let template = TantivyIndex::in_memory().unwrap();
            let template_schema = template.index_handle().schema();
            let mut schema = Schema::builder();
            for (_, entry) in template_schema
                .fields()
                .filter(|(_, entry)| entry.name() != "ord")
            {
                schema.add_field(entry.clone());
            }
            drop(template);
            drop(Index::create_in_dir(&lexical_path, schema.build()).unwrap());
            let stats = IndexBuilder::new(&dir)
                .with_embedder_stack(tantivy_hash_stack())
                .with_tantivy_lexical()
                .add_document("doc-legacy", "legacyordinalsentry")
                .build(&cx)
                .await
                .expect("the supported pre-ordinal schema remains writable");
            assert!(stats.lexical.unwrap().published);
            let lexical = TantivyIndex::open_read_only(&lexical_path).unwrap();
            assert!(lexical.index_handle().schema().get_field("ord").is_err());
            let hits = lexical
                .search(&cx, "legacyordinalsentry", 10)
                .await
                .unwrap();
            assert_eq!(hits.len(), 1);
            assert_eq!(hits[0].doc_id, "doc-legacy");
        });
    }

    #[cfg(all(feature = "hash", feature = "lexical-tantivy"))]
    #[test]
    fn tantivy_builder_refuses_foreign_directory_before_touching_vectors() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let dir = retained_tantivy_builder_dir();
            let lexical_path = dir.join("lexical");
            std::fs::create_dir(&lexical_path).expect("create foreign lexical fixture");
            let foreign_path = lexical_path.join("foreign.format");
            std::fs::write(&foreign_path, b"foreign lexical sentinel")
                .expect("retain foreign-format bytes");
            let vector_path = dir.join(VECTOR_INDEX_FAST_FILENAME);
            std::fs::write(&vector_path, b"existing vector sentinel").expect("retain vector bytes");
            let error = IndexBuilder::new(&dir)
                .with_embedder_stack(tantivy_hash_stack())
                .with_tantivy_lexical()
                .with_progress(|_| panic!("foreign layout must refuse before embedding"))
                .add_document("doc-denied", "not indexed")
                .build(&cx)
                .await
                .expect_err("foreign lexical layout must refuse before vector creation");
            assert!(matches!(
                error,
                SearchError::SubsystemError {
                    subsystem: "tantivy",
                    ..
                }
            ));
            assert_eq!(
                std::fs::read(&vector_path).expect("read retained vector bytes"),
                b"existing vector sentinel",
            );
            assert_eq!(
                std::fs::read(&foreign_path).expect("read retained foreign bytes"),
                b"foreign lexical sentinel",
            );
            assert!(!lexical_path.join("meta.json").exists());
        });
    }

    #[cfg(all(feature = "hash", feature = "lexical-tantivy"))]
    #[test]
    fn tantivy_builder_feature_alone_preserves_default_backend() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let dir = retained_tantivy_builder_dir();
            let stats = IndexBuilder::new(&dir)
                .with_embedder_stack(tantivy_hash_stack())
                .add_document("doc-default", "defaultsentinel")
                .build(&cx)
                .await
                .expect("build without an explicit Tantivy selection");
            assert_eq!(stats.doc_count, 1);
            #[cfg(feature = "quill")]
            {
                let receipt = stats.lexical.expect("default Quill receipt");
                assert_eq!(receipt.backend, "quill");
                assert!(receipt.published);
                assert!(!receipt.path.join("meta.json").exists());
                let lexical = QuillIndex::open(&cx, &receipt.path, QuillConfig::default())
                    .await
                    .expect("reopen the default Quill generation");
                let hits = lexical
                    .search_results(&cx, "defaultsentinel", 10)
                    .expect("query default Quill generation");
                assert_eq!(hits.len(), 1);
                assert_eq!(hits[0].doc_id, "doc-default");
            }
            #[cfg(not(feature = "quill"))]
            {
                assert!(stats.lexical.is_none());
                assert_eq!(stats.lexical_ms.to_bits(), 0.0_f64.to_bits());
                assert_eq!(stats.size_bytes.lexical, 0);
                assert!(!dir.join("lexical").exists());
            }
        });
    }

    #[cfg(feature = "lexical-tantivy")]
    #[test]
    fn tantivy_builder_keeps_failed_embedding_documents_searchable() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let dir = retained_tantivy_builder_dir();
            // Inject only the embedding failure; indexing and query execution
            // still use the real on-disk Tantivy backend.
            let stack = EmbedderStack::from_parts(Arc::new(SelectiveFailEmbedder), None);
            let stats = IndexBuilder::new(&dir)
                .with_embedder_stack(stack)
                .with_tantivy_lexical()
                .add_document("doc-ok", "ordinary text")
                .add_document("doc-failed", "fail-fast-embedding rescuedsentinel")
                .build(&cx)
                .await
                .expect("publish partial vectors and complete lexical arm");

            assert_eq!(stats.source_count, 2);
            assert_eq!(stats.doc_count, 1);
            assert_eq!(stats.error_count, 1);
            assert_eq!(stats.errors.len(), 1);
            assert_eq!(stats.errors[0].0, "doc-failed");
            let receipt = stats.lexical.expect("Tantivy receipt");
            assert_eq!(receipt.attempted, 2);
            assert_eq!(receipt.indexed, 2);
            assert!(receipt.errors.is_empty());
            assert!(receipt.published);
            let lexical = TantivyIndex::open_read_only(&receipt.path).expect("reopen Tantivy");
            let hits = lexical
                .search(&cx, "rescuedsentinel", 10)
                .await
                .expect("query document absent from vector tier");
            assert_eq!(hits.len(), 1);
            assert_eq!(hits[0].doc_id, "doc-failed");
        });
    }

    #[cfg(all(feature = "hash", feature = "lexical-tantivy"))]
    #[test]
    fn tantivy_builder_cancellation_prevents_lexical_publication() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let dir = retained_tantivy_builder_dir();
            let cancel_cx = cx.clone();
            let error = IndexBuilder::new(&dir)
                .with_embedder_stack(tantivy_hash_stack())
                .with_tantivy_lexical()
                .with_progress(move |progress| {
                    assert_eq!(progress.phase, "embedding");
                    assert_eq!(progress.completed, progress.total);
                    cancel_cx.cancel_fast(asupersync::CancelKind::User);
                })
                .add_document("doc-cancel", "cancelledsentinel")
                .build(&cx)
                .await
                .expect_err("cancellation after embedding remains fatal");
            assert!(matches!(
                error,
                SearchError::Cancelled { phase, .. } if phase == "vector index finalize"
            ));
            assert!(!dir.join("lexical").exists());
        });
    }

    #[cfg(all(feature = "hash", feature = "lexical-tantivy"))]
    #[test]
    fn tantivy_builder_lexical_publication_error_is_fatal() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let dir = retained_tantivy_builder_dir();
            let lexical_path = dir.join("lexical");
            std::fs::write(&lexical_path, b"retained path obstruction")
                .expect("create a file where the lexical directory is required");
            let error = IndexBuilder::new(&dir)
                .with_embedder_stack(tantivy_hash_stack())
                .with_tantivy_lexical()
                .add_document("doc-blocked", "blocked publication")
                .build(&cx)
                .await
                .expect_err("lexical initialization failure cannot return successful stats");
            assert!(matches!(
                error,
                SearchError::SubsystemError {
                    subsystem: "tantivy",
                    ..
                }
            ));
            assert_eq!(
                std::fs::read(&lexical_path).expect("read retained obstruction"),
                b"retained path obstruction",
            );
        });
    }

    /// Eager TERMDICT admission deliberately upgrades malformed dictionary
    /// bytes from a query-time subsystem failure to an open-time corruption
    /// diagnosis. Pin that public facade contract with a structurally valid,
    /// checksum-consistent FSLX image whose dictionary payload is malformed.
    #[cfg(feature = "quill")]
    #[test]
    fn open_hybrid_reports_malformed_termdict_as_index_corrupted() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let dir = tempfile::tempdir().unwrap();
            IndexBuilder::new(dir.path())
                .with_embedder_stack(stub_stack())
                .add_document("doc-alpha", "alpha retrieval sentinel")
                .build(&cx)
                .await
                .expect("build intact hybrid fixture");

            let intact = open_hybrid(&cx, dir.path(), TwoTierConfig::default())
                .await
                .expect("open intact hybrid fixture");
            let lexical = intact.lexical.as_ref().expect("Quill lexical arm");
            let hits = lexical
                .search(&cx, "alpha", 10)
                .await
                .expect("search intact Quill arm");
            assert_eq!(hits.len(), 1);
            assert_eq!(hits[0].doc_id.as_str(), "doc-alpha");
            drop(intact);

            let lexical_dir = dir.path().join("lexical");
            let segment_path = std::fs::read_dir(&lexical_dir)
                .expect("read lexical fixture directory")
                .filter_map(Result::ok)
                .map(|entry| entry.path())
                .find(|path| {
                    path.extension()
                        .is_some_and(|extension| extension == "fslx")
                })
                .expect("published FSLX fixture");
            let reader = SegmentReader::from_owned(
                std::fs::read(&segment_path).expect("read intact FSLX fixture"),
                DEFAULT_SCHEMA,
            )
            .expect("parse intact FSLX fixture");
            let header = reader.header();
            let malformed_termdict = 1_u32.to_le_bytes();
            let payloads = reader
                .section_entries()
                .iter()
                .map(|entry| {
                    let bytes = if entry.kind == SectionKind::TERMDICT {
                        malformed_termdict.to_vec()
                    } else {
                        reader
                            .section(entry.kind)
                            .expect("verify intact section")
                            .expect("known section")
                            .to_vec()
                    };
                    (entry.kind, entry.flags, bytes)
                })
                .collect::<Vec<_>>();
            let sections = payloads
                .iter()
                .map(|(kind, flags, bytes)| SectionInput {
                    kind: *kind,
                    flags: *flags,
                    bytes,
                })
                .collect::<Vec<_>>();
            let corrupted = EncodedSegment::encode(
                SegmentHeaderInput {
                    segment_id: header.segment_id,
                    schema: DEFAULT_SCHEMA,
                    docid_lo: header.docid_lo,
                    docid_hi: header.docid_hi,
                    doc_count: header.doc_count,
                    created_unix_s: header.created_unix_s,
                    engine_version: header.engine_version,
                },
                &sections,
            )
            .expect("encode checksum-consistent malformed TERMDICT fixture");
            std::fs::write(&segment_path, corrupted.as_bytes())
                .expect("publish malformed FSLX fixture");

            let mut manifest = load_manifest_pair(&lexical_dir)
                .expect("load lexical fixture manifest")
                .manifest;
            let witness = manifest
                .segments
                .iter_mut()
                .find(|segment| segment.segment_id == header.segment_id)
                .expect("manifest witness for fixture segment");
            witness.file_len = corrupted.file_len();
            witness.file_xxh3 = corrupted.file_xxh3();
            let manifest_bytes = manifest
                .to_bytes()
                .expect("encode updated fixture manifest");
            std::fs::write(lexical_dir.join("MANIFEST"), &manifest_bytes)
                .expect("publish updated fixture manifest");
            let previous_manifest = lexical_dir.join("MANIFEST.prev");
            if previous_manifest.exists() {
                std::fs::write(previous_manifest, &manifest_bytes)
                    .expect("keep equal-generation fixture manifests byte-identical");
            }

            let error = open_hybrid(&cx, dir.path(), TwoTierConfig::default())
                .await
                .expect_err("malformed TERMDICT must fail during facade open");
            assert!(
                matches!(&error, SearchError::IndexCorrupted { .. }),
                "expected IndexCorrupted, got {error:?}"
            );
            if let SearchError::IndexCorrupted { path, detail } = error {
                assert_eq!(path, segment_path);
                assert!(
                    detail.contains("TERMDICT declares 1 blocks in only 4 bytes"),
                    "corruption detail must identify the malformed dictionary: {detail}"
                );
            }
        });
    }

    /// bd-8nqz.3: lexical admission is independent of embedding outcome. A
    /// document whose fast embedding fails is exactly the document that needs
    /// lexical fallback, so it MUST be lexically searchable — the previous
    /// contract (embed-gated staging) silently dropped it from both arms.
    #[cfg(any(feature = "lexical", feature = "quill"))]
    #[test]
    fn lexical_admission_survives_fast_embedding_failures() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let dir = tempfile::tempdir().unwrap();
            let stack = EmbedderStack::from_parts(Arc::new(SelectiveFailEmbedder), None);
            let stats = IndexBuilder::new(dir.path())
                .with_embedder_stack(stack.clone())
                .with_batch_size(2)
                .add_document("doc-first", "first-success sentinel")
                .add_document("doc-failed", "fail-fast-embedding admitted sentinel")
                .add_document("doc-last", "last-success sentinel")
                .build(&cx)
                .await
                .unwrap();

            assert_eq!(stats.source_count, 3);
            assert_eq!(stats.doc_count, 2, "vector arm holds only embedded docs");
            assert_eq!(stats.error_count, 1);
            assert_eq!(stats.errors[0].0, "doc-failed");

            let receipt = stats.lexical.as_ref().expect("lexical arm receipt");
            assert_eq!(receipt.attempted, 3, "every valid source doc attempted");
            assert_eq!(receipt.indexed, 3);
            assert!(receipt.errors.is_empty());
            assert!(receipt.published);
            assert!(
                stats.size_bytes.lexical > 0,
                "lexical bytes must be visible"
            );
            assert_eq!(
                stats.size_bytes.total,
                stats.size_bytes.vector_fast
                    + stats.size_bytes.vector_quality
                    + stats.size_bytes.lexical,
            );

            // The vector arm must NOT contain the failed document...
            let index = TwoTierIndex::open(dir.path(), TwoTierConfig::default()).unwrap();
            assert_eq!(index.doc_count(), 2);

            // ...but the lexical arm MUST.
            #[cfg(feature = "quill")]
            let admitted_ids = {
                let lexical =
                    QuillIndex::open(&cx, dir.path().join("lexical"), QuillConfig::default())
                        .await
                        .unwrap();
                lexical
                    .search_doc_ids(&cx, "admitted", 10)
                    .unwrap()
                    .iter()
                    .map(|hit| hit.document_id.clone())
                    .collect::<Vec<_>>()
            };
            #[cfg(all(feature = "lexical", not(feature = "quill")))]
            let admitted_ids = {
                let lexical = TantivyIndex::open(&dir.path().join("lexical")).unwrap();
                lexical
                    .search_doc_ids(&cx, "admitted", 10)
                    .unwrap()
                    .into_iter()
                    .map(|hit| hit.doc_id.to_string())
                    .collect::<Vec<_>>()
            };
            assert_eq!(admitted_ids, vec!["doc-failed".to_owned()]);

            let searcher = open_hybrid(&cx, dir.path(), TwoTierConfig::default())
                .await
                .unwrap()
                .into_searcher(&cx, &stack)
                .unwrap();
            let (hits, _) = searcher.search_collect(&cx, "admitted", 5).await.unwrap();
            assert!(hits.iter().any(|hit| hit.doc_id == "doc-failed"));
        });
    }

    #[cfg(feature = "durability")]
    #[test]
    fn build_wires_durability_sidecars_when_feature_enabled() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let dir = tempfile::tempdir().unwrap();
            let stats = IndexBuilder::new(dir.path())
                .with_embedder_stack(stub_stack())
                .add_document("doc-1", "Durability alpha")
                .add_document("doc-2", "Durability beta")
                .build(&cx)
                .await
                .unwrap();

            assert_eq!(stats.doc_count, 2);

            let fast_path = {
                let dedicated = dir.path().join(super::VECTOR_INDEX_FAST_FILENAME);
                if dedicated.exists() {
                    dedicated
                } else {
                    dir.path().join(super::VECTOR_INDEX_FALLBACK_FILENAME)
                }
            };
            let fast_sidecar = FsviProtector::sidecar_path(&fast_path);
            assert!(fast_sidecar.exists());

            #[cfg(feature = "quill")]
            {
                let lexical_dir = dir.path().join("lexical");
                let protected_sidecars = std::fs::read_dir(&lexical_dir)
                    .unwrap()
                    .filter_map(Result::ok)
                    .map(|entry| entry.path())
                    .filter(|path| path.extension().is_some_and(|extension| extension == "fec"))
                    .collect::<Vec<_>>();
                assert!(
                    protected_sidecars
                        .iter()
                        .any(|path| path.to_string_lossy().ends_with(".fslx.fec")),
                    "bulk-built Quill segment must have a generic FileProtector sidecar: \
                     {protected_sidecars:?}"
                );
                assert!(
                    protected_sidecars
                        .iter()
                        .any(|path| path.file_name().is_some_and(|name| name == "MANIFEST.fec")),
                    "published Quill manifest must have a generic FileProtector sidecar: \
                     {protected_sidecars:?}"
                );

                let fslx_sidecar = protected_sidecars
                    .iter()
                    .find(|path| path.to_string_lossy().ends_with(".fslx.fec"))
                    .expect("protected Quill FSLX segment");
                let fslx_path = std::path::PathBuf::from(
                    fslx_sidecar
                        .to_string_lossy()
                        .strip_suffix(".fec")
                        .expect("FSLX sidecar suffix"),
                );
                let original = std::fs::read(&fslx_path).expect("read protected FSLX");
                assert!(!original.is_empty());

                let protector =
                    FsviProtector::new(Arc::new(DefaultSymbolCodec), DurabilityConfig::default())
                        .expect("construct FSLX verifier");
                assert_eq!(
                    protector.verify(&fslx_path).expect("verify intact FSLX"),
                    FsviVerifyResult::Intact
                );

                let mut corrupted = original.clone();
                corrupted[0] ^= 0xff;
                std::fs::write(&fslx_path, &corrupted).expect("corrupt FSLX fixture");
                assert!(matches!(
                    protector
                        .verify(&fslx_path)
                        .expect("detect FSLX corruption"),
                    FsviVerifyResult::Corrupted { repairable: true }
                ));
                assert!(
                    protector
                        .verify_and_repair(&fslx_path)
                        .expect("repair FSLX from sidecar")
                );
                assert_eq!(
                    std::fs::read(&fslx_path).expect("read repaired FSLX"),
                    original
                );
                eprintln!(
                    "{}",
                    serde_json::json!({
                        "schema": "quill-consumer-durability-e2e-v1",
                        "fixture_id": "index-builder-fslx-repair",
                        "source_bytes": original.len(),
                        "corruption": "single-byte-xor",
                        "verify_before": "intact",
                        "verify_corrupt": "repairable",
                        "verify_after": "intact",
                    })
                );
            }
        });
    }

    #[test]
    fn debug_impl() {
        let builder = IndexBuilder::new("/tmp/test").add_document("doc-1", "content");
        let debug = format!("{builder:?}");
        assert!(debug.contains("IndexBuilder"));
        assert!(debug.contains("doc_count"));
    }

    #[test]
    fn batch_size_zero_clamped_to_one() {
        let builder = IndexBuilder::new("/tmp/test").with_batch_size(0);
        assert_eq!(builder.batch_size, 1);
    }

    #[test]
    fn batch_size_one_still_works() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let dir = tempfile::tempdir().unwrap();
            let stats = IndexBuilder::new(dir.path())
                .with_embedder_stack(stub_stack())
                .with_batch_size(1)
                .add_document("doc-1", "First document")
                .add_document("doc-2", "Second document")
                .build(&cx)
                .await
                .unwrap();

            assert_eq!(stats.doc_count, 2);
            assert_eq!(stats.error_count, 0);
        });
    }

    #[test]
    fn index_build_stats_debug_clone() {
        let stats = IndexBuildStats {
            source_count: 6,
            doc_count: 5,
            error_count: 1,
            errors: vec![("bad-doc".into(), "embed failed".into())],
            quality_indexed: 4,
            quality_errors: vec![("slow-doc".into(), "quality timeout".into())],
            lexical: Some(LexicalArmReceipt {
                backend: "quill",
                path: PathBuf::from("/tmp/idx/lexical"),
                attempted: 6,
                indexed: 6,
                errors: Vec::new(),
                generation: None,
                published: true,
            }),
            size_bytes: IndexSizeBreakdown {
                total: 300,
                vector_fast: 100,
                vector_quality: 50,
                lexical: 150,
            },
            total_ms: 42.0,
            embed_ms: 30.0,
            lexical_ms: 5.0,
            has_quality_index: true,
            embedder_availability: TwoTierAvailability::Full,
        };
        let cloned = stats.clone();
        assert_eq!(cloned.source_count, 6);
        assert_eq!(cloned.doc_count, 5);
        assert_eq!(cloned.error_count, 1);
        assert_eq!(cloned.errors.len(), 1);
        assert_eq!(cloned.quality_indexed, 4);
        assert_eq!(cloned.quality_errors.len(), 1);
        assert_eq!(cloned.lexical.as_ref().map(|arm| arm.indexed), Some(6));
        assert_eq!(cloned.size_bytes.total, 300);
        assert!(cloned.has_quality_index);
        let dbg = format!("{stats:?}");
        assert!(dbg.contains("IndexBuildStats"));
        assert!(dbg.contains("LexicalArmReceipt"));
    }

    #[test]
    fn index_progress_debug_clone() {
        let progress = IndexProgress {
            completed: 50,
            total: 100,
            phase: "embedding",
        };
        let cloned = progress.clone();
        assert_eq!(cloned.completed, 50);
        assert_eq!(cloned.total, 100);
        assert_eq!(cloned.phase, "embedding");
        let dbg = format!("{progress:?}");
        assert!(dbg.contains("IndexProgress"));
    }

    #[test]
    fn build_emits_embedding_and_index_metrics() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let dir = tempfile::tempdir().unwrap();
            let exporter = Arc::new(RecordingExporter::default());
            let config = TwoTierConfig::default().with_metrics_exporter(exporter.clone());

            let stats = IndexBuilder::new(dir.path())
                .with_config(config)
                .with_embedder_stack(stub_stack())
                .add_document("doc-1", "Hello world")
                .add_document("doc-2", "Distributed consensus")
                .build(&cx)
                .await
                .unwrap();

            assert_eq!(stats.doc_count, 2);
            assert_eq!(stats.error_count, 0);

            let embedding_count = {
                let embedding_events = exporter.embedding.lock().expect("embedding lock");
                embedding_events.len()
            };
            let (index_count, indexed_docs, indexed_bytes) = {
                let index_events = exporter.index.lock().expect("index lock");
                (
                    index_events.len(),
                    index_events.first().map_or(0, |event| event.doc_count),
                    index_events
                        .first()
                        .map_or(0, |event| event.index_size_bytes),
                )
            };
            let error_count = {
                let errors = exporter.errors.lock().expect("errors lock");
                errors.len()
            };

            assert!(embedding_count >= 4);
            assert_eq!(index_count, 1);
            assert_eq!(indexed_docs, 2);
            assert!(indexed_bytes > 0);
            assert_eq!(error_count, 0);
        });
    }

    /// Per-arm quality receipts (bd-8nqz.3): a document whose quality
    /// embedding fails stays in the fast tier and is reported per-document,
    /// not silently absorbed into an aggregate.
    #[test]
    fn quality_receipts_track_partial_quality_failures() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let dir = tempfile::tempdir().unwrap();
            let stack = EmbedderStack::from_parts(
                Arc::new(StubEmbedder {
                    id: "stub-fast",
                    dim: 4,
                }),
                Some(Arc::new(SelectiveFailEmbedder)),
            );
            let stats = IndexBuilder::new(dir.path())
                .with_embedder_stack(stack)
                .add_document("doc-clean", "quality succeeds here")
                .add_document("doc-marked", "fail-fast-embedding marker text")
                .build(&cx)
                .await
                .unwrap();

            assert_eq!(stats.source_count, 2);
            assert_eq!(stats.doc_count, 2, "fast tier holds both documents");
            assert_eq!(stats.error_count, 0, "no fast embedding failed");
            assert_eq!(stats.quality_indexed, 1);
            assert_eq!(stats.quality_errors.len(), 1);
            assert_eq!(stats.quality_errors[0].0, "doc-marked");
        });
    }

    /// An explicitly supplied legacy provider still has to honor its numeric
    /// output contract. Reject one malformed response before it enters a
    /// writer, so a bad fast row cannot abort otherwise valid documents and
    /// a bad quality row cannot erase its already accepted fast counterpart.
    #[test]
    fn malformed_legacy_outputs_preserve_healthy_rows_and_quality_receipts() {
        struct MalformedLegacyEmbedder;

        impl Embedder for MalformedLegacyEmbedder {
            fn embed<'a>(&'a self, _cx: &'a Cx, text: &'a str) -> SearchFuture<'a, Vec<f32>> {
                Box::pin(async move {
                    Ok(match text {
                        "short" => vec![1.0, 0.0, 0.0],
                        "empty" => Vec::new(),
                        "nan" => vec![f32::NAN, 0.0, 0.0, 0.0],
                        "infinity" => vec![f32::INFINITY, 0.0, 0.0, 0.0],
                        "zero" => vec![0.0; 4],
                        "overflow" => vec![f32::MAX; 4],
                        _ => vec![1.0, 0.0, 0.0, 0.0],
                    })
                })
            }

            fn dimension(&self) -> usize {
                4
            }

            fn id(&self) -> &'static str {
                "malformed-legacy"
            }

            fn model_name(&self) -> &str {
                self.id()
            }

            fn is_semantic(&self) -> bool {
                true
            }

            fn category(&self) -> ModelCategory {
                ModelCategory::StaticEmbedder
            }
        }

        asupersync::test_utils::run_test_with_cx(|cx| async move {
            for tier in ["fast", "quality"] {
                for native_other_tier in [false, true] {
                    for malformed in ["short", "empty", "nan", "infinity", "zero", "overflow"] {
                        let dir = tempfile::tempdir().unwrap();
                        let exporter = Arc::new(RecordingExporter::default());
                        let healthy =
                            BatchNativeEmbedder::new("healthy", 4, native_other_tier, false);
                        let bad: Arc<dyn Embedder> = Arc::new(MalformedLegacyEmbedder);
                        let stack = if tier == "fast" {
                            EmbedderStack::from_parts(
                                bad,
                                Some(Arc::clone(&healthy) as Arc<dyn Embedder>),
                            )
                        } else {
                            EmbedderStack::from_parts(
                                Arc::clone(&healthy) as Arc<dyn Embedder>,
                                Some(bad),
                            )
                        };
                        // The invalid response comes first: it must not define
                        // the tier dimension for every subsequent document.
                        let stats = IndexBuilder::new(dir.path())
                            .with_config(
                                TwoTierConfig::default().with_metrics_exporter(exporter.clone()),
                            )
                            .with_embedder_stack(stack)
                            .with_batch_size(2)
                            .add_document("bad", malformed)
                            .add_document("good", "healthy document")
                            .build(&cx)
                            .await
                            .unwrap_or_else(|error| {
                                panic!("{tier}/{native_other_tier}/{malformed}: {error}")
                            });
                        let fast_failed = tier == "fast";
                        assert_eq!(stats.source_count, 2);
                        assert_eq!(stats.doc_count, if fast_failed { 1 } else { 2 });
                        assert_eq!(stats.error_count, usize::from(fast_failed));
                        assert_eq!(stats.errors.len(), usize::from(fast_failed));
                        assert_eq!(stats.quality_indexed, 1);
                        assert_eq!(stats.quality_errors.len(), usize::from(!fast_failed));
                        assert_eq!(exporter.errors.lock().unwrap().len(), 1);
                        let errors = if fast_failed {
                            &stats.errors
                        } else {
                            &stats.quality_errors
                        };
                        assert_eq!(errors[0].0, "bad");

                        let reopened =
                            TwoTierIndex::open(dir.path(), TwoTierConfig::default()).unwrap();
                        assert_eq!(reopened.doc_count(), stats.doc_count);
                        assert!(reopened.fast_vector_for_doc_id("good").unwrap().is_some());
                        assert!(
                            reopened
                                .quality_vector_for_doc_id("good")
                                .unwrap()
                                .is_some()
                        );
                        assert_eq!(
                            reopened.fast_vector_for_doc_id("bad").unwrap().is_some(),
                            !fast_failed
                        );
                        assert!(reopened.quality_vector_for_doc_id("bad").unwrap().is_none());
                        for name in [VECTOR_INDEX_FAST_FILENAME, VECTOR_INDEX_QUALITY_FILENAME] {
                            for vector in indexed_vectors(&dir.path().join(name)).values() {
                                assert_eq!(vector.len(), 4);
                                assert!(vector.iter().all(|value| value.is_finite()));
                            }
                        }
                        #[cfg(feature = "quill")]
                        {
                            let receipt = stats.lexical.as_ref().unwrap();
                            assert_eq!(receipt.indexed, 2);
                            assert_quill_source_body(&cx, receipt, "bad", malformed).await;
                        }
                        if native_other_tier {
                            assert_eq!(healthy.single_calls.load(Ordering::SeqCst), 0);
                            assert_eq!(
                                healthy.batch_widths(),
                                vec![if fast_failed { 1 } else { 2 }]
                            );
                        }
                    }
                }
            }
        });
    }

    #[test]
    fn all_quality_failures_report_fast_only_for_fresh_and_rebuilt_corpora() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            for rebuild in [false, true] {
                let dir = tempfile::tempdir().unwrap();
                if rebuild {
                    let initial = IndexBuilder::new(dir.path())
                        .with_embedder_stack(stub_stack())
                        .add_document("doc-shared", "oldsentinel")
                        .add_document("doc-removed", "removedsentinel")
                        .build(&cx)
                        .await
                        .unwrap();
                    assert!(initial.has_quality_index);
                }
                let stats = IndexBuilder::new(dir.path())
                    .with_embedder_stack(EmbedderStack::from_parts(
                        Arc::new(StubEmbedder {
                            id: "stub-fast",
                            dim: 4,
                        }),
                        Some(Arc::new(SelectiveFailEmbedder)),
                    ))
                    .add_document("doc-shared", "fail-fast-embedding updatedsentinel")
                    .add_document("doc-new", "fail-fast-embedding newsentinel")
                    .build(&cx)
                    .await
                    .expect("quality failures preserve a usable fast-only corpus");
                assert_eq!(stats.source_count, 2);
                assert_eq!(stats.doc_count, 2);
                assert_eq!(stats.error_count, 0);
                assert_eq!(stats.quality_indexed, 0);
                assert_eq!(stats.quality_errors.len(), 2);
                assert!(!stats.has_quality_index);

                let vectors = TwoTierIndex::open(dir.path(), TwoTierConfig::default()).unwrap();
                assert!(!vectors.has_quality_index());
                for id in ["doc-shared", "doc-new"] {
                    assert!(vectors.fast_vector_for_doc_id(id).unwrap().is_some());
                    assert!(vectors.quality_vector_for_doc_id(id).unwrap().is_none());
                }
                assert!(
                    vectors
                        .fast_vector_for_doc_id("doc-removed")
                        .unwrap()
                        .is_none()
                );
                assert!(
                    vectors
                        .quality_vector_for_doc_id("doc-removed")
                        .unwrap()
                        .is_none()
                );
            }
        });
    }

    /// The preserved gate: when every fast embedding fails, the build still
    /// errors — an index generation without a single vector record is not
    /// representable by `TwoTierIndexBuilder::finish` (empty-generation
    /// support is bd-tqhc index-crate scope, not facade scope).
    #[test]
    fn all_embeddings_failing_still_errors() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let dir = tempfile::tempdir().unwrap();
            let stack = EmbedderStack::from_parts(Arc::new(SelectiveFailEmbedder), None);
            let result = IndexBuilder::new(dir.path())
                .with_embedder_stack(stack)
                .add_document("doc-a", "fail-fast-embedding alpha")
                .add_document("doc-b", "fail-fast-embedding beta")
                .build(&cx)
                .await;

            assert!(result.is_err());
        });
    }

    /// Empty-content documents are valid source documents: they embed (the
    /// embedder decides what an empty text means) and they are admitted to
    /// the lexical arm (which may index zero tokens for them).
    #[test]
    fn empty_content_documents_are_admitted() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let dir = tempfile::tempdir().unwrap();
            let stats = IndexBuilder::new(dir.path())
                .with_embedder_stack(stub_stack())
                .add_document("doc-empty", "")
                .add_document("doc-full", "real content")
                .build(&cx)
                .await
                .unwrap();

            assert_eq!(stats.source_count, 2);
            assert_eq!(stats.doc_count, 2);
            assert_eq!(stats.error_count, 0);
            #[cfg(any(feature = "lexical", feature = "quill"))]
            {
                let receipt = stats.lexical.as_ref().expect("lexical arm receipt");
                assert_eq!(receipt.attempted, 2);
                assert_eq!(
                    receipt.indexed + receipt.errors.len(),
                    receipt.attempted,
                    "every attempted document is accounted for exactly once",
                );
            }
        });
    }

    /// Duplicate IDs: pin that the lexical arm reports per-document errors in
    /// the receipt instead of voiding the whole arm, and that accounting
    /// stays exact.
    /// A failed first source must retain the ID even though it never reached
    /// the vector writer's own duplicate check.
    #[test]
    fn failed_first_source_cannot_be_replaced_by_a_duplicate_embedding() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            for batch_size in [1, 4] {
                let dir = tempfile::tempdir().unwrap();
                let stack = EmbedderStack::from_parts(Arc::new(SelectiveFailEmbedder), None);
                let first_body = "fail-fast-embedding originalsentinel";
                let stats = IndexBuilder::new(dir.path())
                    .with_embedder_stack(stack)
                    .with_batch_size(batch_size)
                    .add_document("shared", first_body)
                    .add_document("shared", "rejectedduplicate")
                    .add_document("other", "survivor")
                    .build(&cx)
                    .await
                    .unwrap();

                assert_eq!(stats.source_count, 3);
                assert_eq!(stats.doc_count, 1);
                assert_eq!(stats.error_count, 2);
                assert!(stats.errors.iter().all(|(id, _)| id == "shared"));
                assert!(stats.errors[1].1.contains("duplicate source document ID"));
                assert_eq!(stats.doc_count + stats.error_count, stats.source_count);
                assert_eq!(stats.quality_indexed, 0);
                assert!(!stats.has_quality_index);
                let reopened = TwoTierIndex::open(dir.path(), TwoTierConfig::default()).unwrap();
                assert_eq!(reopened.doc_count(), 1);
                assert!(reopened.fast_vector_for_doc_id("shared").unwrap().is_none());
                assert!(reopened.fast_vector_for_doc_id("other").unwrap().is_some());

                #[cfg(feature = "quill")]
                {
                    let receipt = stats.lexical.as_ref().unwrap();
                    assert_eq!(
                        (receipt.attempted, receipt.indexed, receipt.errors.len()),
                        (3, 2, 1)
                    );
                    assert_eq!(receipt.errors[0].0, "shared");
                    assert!(receipt.published);
                    assert_quill_source_body(&cx, receipt, "shared", first_body).await;
                }
            }
        });
    }

    /// Legacy vectors accept an empty ID, while Quill rejects it. This gives
    /// a small real lexical failure after vector success: the next occurrence
    /// must fail source admission even though Quill never indexed the first.
    #[cfg(feature = "quill")]
    #[test]
    fn failed_first_lexical_insertion_does_not_release_source_id() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let dir = tempfile::tempdir().unwrap();
            let first_body = "first";
            let stats = IndexBuilder::new(dir.path())
                .with_embedder_stack(stub_stack())
                .with_batch_size(1)
                .add_document("", first_body)
                .add_document("", "rejectedduplicate")
                .add_document("other", "survivor")
                .build(&cx)
                .await
                .unwrap();

            assert_eq!(stats.source_count, 3);
            assert_eq!(stats.doc_count, 2);
            assert_eq!(stats.error_count, 1);
            assert_eq!(stats.quality_indexed, 2);
            assert!(stats.errors[0].1.contains("duplicate source document ID"));
            for name in [VECTOR_INDEX_FAST_FILENAME, VECTOR_INDEX_QUALITY_FILENAME] {
                let vectors = indexed_vectors(&dir.path().join(name));
                assert_eq!(vectors.len(), 2);
                assert_eq!(vectors[""], [0.0, 1.0, 0.0, 0.0], "{name}");
                assert!(vectors.contains_key("other"));
            }
            let receipt = stats.lexical.as_ref().unwrap();
            assert_eq!(
                (receipt.attempted, receipt.indexed, receipt.errors.len()),
                (3, 1, 2)
            );
            assert!(receipt.errors[0].1.contains("document id must be nonempty"));
            assert!(receipt.errors[1].1.contains("duplicate source document ID"));
            assert!(receipt.published);
            assert_quill_source_body(&cx, receipt, "other", "survivor").await;
        });
    }

    /// Empty and whitespace-only first bodies still own their IDs. Both
    /// persisted vector tiers and lexical content must describe that source,
    /// and an unrelated document after a duplicate must still be admitted.
    #[cfg(feature = "quill")]
    #[test]
    fn duplicate_ids_land_in_lexical_receipt_not_aggregate_failure() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            for batch_size in [1, 4] {
                for first_body in ["alpha duplicate content", "", " \t\n"] {
                    let dir = tempfile::tempdir().unwrap();
                    let stats = IndexBuilder::new(dir.path())
                        .with_embedder_stack(stub_stack())
                        .with_batch_size(batch_size)
                        .add_document("doc-dup", first_body)
                        .add_document("doc-dup", "rejectedduplicate")
                        .add_document("doc-ok", "gamma unique content")
                        .build(&cx)
                        .await
                        .unwrap();

                    assert_eq!(stats.source_count, 3);
                    assert_eq!(stats.doc_count, 2);
                    assert_eq!(stats.error_count, 1);
                    assert_eq!(stats.errors[0].0, "doc-dup");
                    assert!(stats.errors[0].1.contains("duplicate source document ID"));
                    assert_eq!(stats.quality_indexed, 2);
                    assert!(stats.quality_errors.is_empty());
                    for name in [VECTOR_INDEX_FAST_FILENAME, VECTOR_INDEX_QUALITY_FILENAME] {
                        let vectors = indexed_vectors(&dir.path().join(name));
                        assert_eq!(vectors.len(), 2);
                        let mut first_vector = vec![0.0; 4];
                        first_vector[first_body.len() % 4] = 1.0;
                        assert_eq!(vectors["doc-dup"], first_vector, "{name}");
                        assert!(vectors.contains_key("doc-ok"));
                    }
                    let receipt = stats.lexical.as_ref().expect("lexical arm receipt");
                    assert_eq!(receipt.attempted, 3);
                    assert_eq!(receipt.indexed, 2, "first doc-dup and doc-ok both index");
                    assert_eq!(receipt.errors.len(), 1);
                    assert_eq!(receipt.errors[0].0, "doc-dup");
                    assert!(
                        receipt.errors[0].1.contains("duplicate source document ID"),
                        "the receipt carries the typed duplicate rejection: {:?}",
                        receipt.errors[0].1,
                    );
                    assert!(receipt.published);
                    assert_quill_source_body(&cx, receipt, "doc-dup", first_body).await;

                    let lexical = QuillIndex::open(&cx, &receipt.path, QuillConfig::default())
                        .await
                        .unwrap();
                    let gamma_ids = lexical
                        .search_doc_ids(&cx, "gamma", 10)
                        .unwrap()
                        .iter()
                        .map(|hit| hit.document_id.clone())
                        .collect::<Vec<_>>();
                    assert_eq!(gamma_ids, vec!["doc-ok".to_owned()]);
                    assert!(
                        lexical
                            .search_doc_ids(&cx, "rejectedduplicate", 10)
                            .unwrap()
                            .is_empty()
                    );
                }
            }
        });
    }

    /// The explicitly selected Tantivy writer upserts at its lower-level API.
    /// Facade source admission must prevent that from replacing the lexical
    /// body independently of the first-wins vector arms.
    #[cfg(feature = "lexical-tantivy")]
    #[test]
    fn tantivy_build_keeps_first_source_content_when_ids_repeat() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            for batch_size in [1, 4] {
                for first_fails in [false, true] {
                    let dir = tempfile::tempdir().unwrap();
                    let stack = EmbedderStack::from_parts(Arc::new(SelectiveFailEmbedder), None);
                    let first_body = if first_fails {
                        "fail-fast-embedding originalsentinel"
                    } else {
                        "originalsentinel"
                    };
                    let stats = IndexBuilder::new(dir.path())
                        .with_embedder_stack(stack)
                        .with_tantivy_lexical()
                        .with_batch_size(batch_size)
                        .add_document("shared", first_body)
                        .add_document("shared", "rejectedduplicate")
                        .add_document("other", "survivor")
                        .build(&cx)
                        .await
                        .unwrap();

                    assert_eq!(stats.source_count, 3);
                    assert_eq!(stats.doc_count, 2 - usize::from(first_fails));
                    assert_eq!(stats.error_count, 1 + usize::from(first_fails));
                    assert!(
                        stats
                            .errors
                            .last()
                            .unwrap()
                            .1
                            .contains("duplicate source document ID")
                    );
                    let vectors = indexed_vectors(&dir.path().join(VECTOR_INDEX_FAST_FILENAME));
                    assert_eq!(vectors.contains_key("shared"), !first_fails);
                    assert!(vectors.contains_key("other"));
                    let receipt = stats.lexical.as_ref().unwrap();
                    assert_eq!(receipt.backend, "tantivy");
                    assert_eq!(
                        (receipt.attempted, receipt.indexed, receipt.errors.len()),
                        (3, 2, 1)
                    );
                    assert_eq!(receipt.errors[0].0, "shared");
                    assert!(receipt.errors[0].1.contains("duplicate source document ID"));
                    assert!(receipt.published);
                    let lexical = TantivyIndex::open_read_only(&receipt.path).unwrap();
                    let original = lexical.search(&cx, "originalsentinel", 10).await.unwrap();
                    assert_eq!(original.len(), 1);
                    assert_eq!(original[0].doc_id, "shared");
                    assert!(
                        lexical
                            .search(&cx, "rejectedduplicate", 10)
                            .await
                            .unwrap()
                            .is_empty()
                    );
                    let other = lexical.search(&cx, "survivor", 10).await.unwrap();
                    assert_eq!(other.len(), 1);
                    assert_eq!(other[0].doc_id, "other");
                }
            }
        });
    }

    /// bd-8nqz.2: a tantivy meta.json squatting in the lexical dir must be a
    /// typed refusal, not a silent Quill initialization beside it (MANIFEST
    /// absence is not emptiness).
    #[cfg(feature = "quill")]
    #[test]
    fn build_refuses_quill_init_over_foreign_lexical_layout() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let dir = tempfile::tempdir().unwrap();
            let mut vectors = TwoTierIndex::create(dir.path(), TwoTierConfig::default()).unwrap();
            vectors
                .add_record("doc-retained", &[1.0, 0.0], Some(&[0.0, 1.0]))
                .unwrap();
            drop(vectors.finish().unwrap());
            let vector_paths = [VECTOR_INDEX_FAST_FILENAME, VECTOR_INDEX_QUALITY_FILENAME]
                .map(|name| dir.path().join(name));
            let before_vectors = vector_paths
                .each_ref()
                .map(|path| std::fs::read(path).unwrap());
            let lexical_dir = dir.path().join("lexical");
            std::fs::create_dir_all(&lexical_dir).unwrap();
            std::fs::write(lexical_dir.join("meta.json"), b"{}").unwrap();

            let error = IndexBuilder::new(dir.path())
                .with_embedder_stack(stub_stack())
                .with_progress(|_| panic!("foreign layout must refuse before embedding"))
                .add_document("doc-1", "content")
                .build(&cx)
                .await
                .expect_err("foreign lexical layout must refuse Quill init");
            let message = error.to_string();
            assert!(
                message.contains("direct-tantivy"),
                "error must carry the typed layout label: {message}"
            );
            assert!(
                !lexical_dir.join("MANIFEST").exists(),
                "no Quill artifacts may appear beside the foreign index"
            );
            for (path, before) in vector_paths.iter().zip(before_vectors) {
                assert_eq!(std::fs::read(path).unwrap(), before);
            }
            assert_eq!(std::fs::read(lexical_dir.join("meta.json")).unwrap(), b"{}");
        });
    }

    #[cfg(feature = "quill")]
    #[test]
    fn quill_builder_writer_conflict_preserves_existing_vectors_and_documents() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let dir = tempfile::tempdir().unwrap();
            IndexBuilder::new(dir.path())
                .with_embedder_stack(stub_stack())
                .add_document("doc-retained", "retainedwritersentinel")
                .build(&cx)
                .await
                .expect("publish the original hybrid generation");
            let lexical_path = dir.path().join("lexical");
            let existing = QuillIndex::open(&cx, &lexical_path, QuillConfig::default())
                .await
                .expect("hold the existing Quill writer");
            let vector_paths = [VECTOR_INDEX_FAST_FILENAME, VECTOR_INDEX_QUALITY_FILENAME]
                .map(|name| dir.path().join(name));
            let before_vectors = vector_paths
                .each_ref()
                .map(|path| std::fs::read(path).unwrap());
            let before_manifest = std::fs::read(lexical_path.join("MANIFEST")).unwrap();
            let exporter = Arc::new(RecordingExporter::default());

            IndexBuilder::new(dir.path())
                .with_embedder_stack(stub_stack())
                .with_config(TwoTierConfig::default().with_metrics_exporter(exporter.clone()))
                .add_document("doc-refused", "refusedwritersentinel")
                .build(&cx)
                .await
                .expect_err("writer contention must refuse before replacing vector generations");

            assert!(
                exporter.embedding.lock().unwrap().is_empty(),
                "writer contention must refuse before either embedder runs",
            );
            for (path, before) in vector_paths.iter().zip(before_vectors) {
                assert_eq!(std::fs::read(path).unwrap(), before);
            }
            assert_eq!(
                std::fs::read(lexical_path.join("MANIFEST")).unwrap(),
                before_manifest,
            );
            let hits = existing
                .search_doc_ids(&cx, "retainedwritersentinel", 10)
                .expect("the retained generation remains searchable");
            assert_eq!(hits.len(), 1);
            assert_eq!(hits[0].document_id, "doc-retained");
            assert!(
                existing
                    .search_doc_ids(&cx, "refusedwritersentinel", 10)
                    .unwrap()
                    .is_empty()
            );
        });
    }

    #[cfg(feature = "quill")]
    #[test]
    fn quill_builder_late_writer_creation_failure_preserves_existing_vectors() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let dir = tempfile::tempdir().unwrap();
            let mut vectors = TwoTierIndex::create(dir.path(), TwoTierConfig::default()).unwrap();
            vectors
                .add_record("doc-retained", &[1.0, 0.0], Some(&[0.0, 1.0]))
                .unwrap();
            drop(vectors.finish().unwrap());
            let vector_paths = [VECTOR_INDEX_FAST_FILENAME, VECTOR_INDEX_QUALITY_FILENAME]
                .map(|name| dir.path().join(name));
            let before_vectors = vector_paths
                .each_ref()
                .map(|path| std::fs::read(path).unwrap());
            let lexical_path = dir.path().join("lexical");
            let obstruction = lexical_path.clone();

            IndexBuilder::new(dir.path())
                .with_embedder_stack(stub_stack())
                .with_progress(move |_| {
                    std::fs::write(&obstruction, b"retained late obstruction").unwrap();
                })
                .add_document("doc-refused", "latewriterfailure")
                .build(&cx)
                .await
                .expect_err("late writer admission failure must precede vector publication");

            for (path, before) in vector_paths.iter().zip(before_vectors) {
                assert_eq!(std::fs::read(path).unwrap(), before);
            }
            assert_eq!(
                std::fs::read(&lexical_path).unwrap(),
                b"retained late obstruction",
            );
        });
    }

    #[cfg(feature = "quill")]
    #[test]
    fn quill_builder_retains_writer_admission_through_embedding() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let dir = tempfile::tempdir().unwrap();
            IndexBuilder::new(dir.path())
                .with_embedder_stack(stub_stack())
                .add_document("doc-retained", "retainedadmissionsentinel")
                .build(&cx)
                .await
                .unwrap();
            let lexical_path = dir.path().join("lexical");
            let probe_path = lexical_path.clone();
            let probes = Arc::new(AtomicUsize::new(0));
            let callback_probes = Arc::clone(&probes);

            let stats = IndexBuilder::new(dir.path())
                .with_embedder_stack(stub_stack())
                .with_progress(move |_| {
                    let probe_path = probe_path.clone();
                    std::thread::spawn(move || {
                        asupersync::test_utils::run_test_with_cx(|probe_cx| async move {
                            assert!(
                                QuillIndex::open(&probe_cx, probe_path, QuillConfig::default())
                                    .await
                                    .is_err(),
                                "the builder must retain its admitted writer",
                            );
                        });
                    })
                    .join()
                    .expect("joined writer admission probe");
                    callback_probes.fetch_add(1, Ordering::SeqCst);
                })
                .add_document("doc-new", "newadmissionsentinel")
                .build(&cx)
                .await
                .expect("the admitted writer survives vector construction");

            assert_eq!(probes.load(Ordering::SeqCst), 1);
            assert_eq!(stats.lexical.unwrap().indexed, 1);
            let lexical = QuillIndex::open(&cx, &lexical_path, QuillConfig::default())
                .await
                .expect("the successful build releases its writer");
            assert!(
                lexical
                    .search_doc_ids(&cx, "retainedadmissionsentinel", 10)
                    .unwrap()
                    .is_empty(),
                "the prior corpus must be replaced while retaining writer admission",
            );
            let hits = lexical
                .search_doc_ids(&cx, "newadmissionsentinel", 10)
                .unwrap();
            assert_eq!(hits.len(), 1);
            assert_eq!(hits[0].document_id, "doc-new");
            assert_eq!(LexicalRead::doc_count(&lexical).unwrap(), 1);
        });
    }

    #[cfg(feature = "quill")]
    #[test]
    fn quill_builder_replaces_existing_corpus_and_upserts_once() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let dir = tempfile::tempdir().unwrap();
            IndexBuilder::new(dir.path())
                .with_embedder_stack(stub_stack())
                .add_document("doc-upsert", "oldsentinel")
                .add_document("doc-removed", "removedsentinel")
                .add_document("doc-empty", "")
                .build(&cx)
                .await
                .expect("publish original corpus");
            let original = TwoTierIndex::open(dir.path(), TwoTierConfig::default()).unwrap();
            let old_fast = original.fast_vector_for_doc_id("doc-upsert").unwrap();
            let old_quality = original.quality_vector_for_doc_id("doc-upsert").unwrap();
            drop(original);

            for _ in 0..2 {
                let stats = IndexBuilder::new(dir.path())
                    .with_embedder_stack(stub_stack())
                    .add_document("doc-upsert", "newsentinel improved")
                    .add_document("doc-added", "addedsentinel")
                    .build(&cx)
                    .await
                    .expect("replace the existing Quill corpus");
                assert_eq!(stats.source_count, 2);
                assert_eq!(stats.doc_count, 2);
                assert_eq!(stats.quality_indexed, 2);
                let receipt = stats.lexical.expect("replacement receipt");
                assert_eq!(receipt.attempted, 2);
                assert_eq!(receipt.indexed, 2);
                assert!(receipt.errors.is_empty());
                assert!(receipt.published);

                let lexical =
                    QuillIndex::open(&cx, dir.path().join("lexical"), QuillConfig::default())
                        .await
                        .expect("reopen replaced index");
                assert_eq!(LexicalRead::doc_count(&lexical).unwrap(), 2);
                let mut ids: Vec<_> = lexical
                    .search_doc_ids(&cx, "*", 10)
                    .unwrap()
                    .iter()
                    .map(|hit| hit.document_id.clone())
                    .collect();
                ids.sort_unstable();
                assert_eq!(ids, vec!["doc-added", "doc-upsert"]);
                for query in ["oldsentinel", "removedsentinel"] {
                    assert!(lexical.search_doc_ids(&cx, query, 10).unwrap().is_empty());
                }
                for (query, expected) in [
                    ("newsentinel", "doc-upsert"),
                    ("addedsentinel", "doc-added"),
                ] {
                    let hits = lexical.search_doc_ids(&cx, query, 10).unwrap();
                    assert_eq!(hits.len(), 1);
                    assert_eq!(hits[0].document_id, expected);
                }

                let vectors = TwoTierIndex::open(dir.path(), TwoTierConfig::default()).unwrap();
                assert_eq!(vectors.doc_count(), 2);
                for id in ["doc-upsert", "doc-added"] {
                    assert!(vectors.fast_vector_for_doc_id(id).unwrap().is_some());
                    assert!(vectors.quality_vector_for_doc_id(id).unwrap().is_some());
                }
                for id in ["doc-removed", "doc-empty"] {
                    assert!(vectors.fast_vector_for_doc_id(id).unwrap().is_none());
                    assert!(vectors.quality_vector_for_doc_id(id).unwrap().is_none());
                }
                assert_ne!(
                    vectors.fast_vector_for_doc_id("doc-upsert").unwrap(),
                    old_fast
                );
                assert_ne!(
                    vectors.quality_vector_for_doc_id("doc-upsert").unwrap(),
                    old_quality
                );
            }
        });
    }

    #[cfg(feature = "quill")]
    #[test]
    fn quill_rebuild_rejects_ambiguous_ids_and_empty_input_before_embedding() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let dir = tempfile::tempdir().unwrap();
            IndexBuilder::new(dir.path())
                .with_embedder_stack(stub_stack())
                .add_document("doc-original", "originalsentinel")
                .build(&cx)
                .await
                .unwrap();
            let vector_paths = [
                dir.path().join(VECTOR_INDEX_FAST_FILENAME),
                dir.path().join(VECTOR_INDEX_QUALITY_FILENAME),
            ];
            let original_vectors: Vec<_> = vector_paths
                .iter()
                .map(|path| std::fs::read(path).unwrap())
                .collect();
            for documents in [
                Vec::new(),
                vec![
                    IndexableDocument::new("doc-original", "first replacement"),
                    IndexableDocument::new("doc-original", "second replacement"),
                ],
                vec![
                    IndexableDocument::new("", "invalid replacement"),
                    IndexableDocument::new("doc-new", "new replacement"),
                ],
            ] {
                let progress = Arc::new(AtomicUsize::new(0));
                let observed = Arc::clone(&progress);
                let error = IndexBuilder::new(dir.path())
                    .with_embedder_stack(stub_stack())
                    .with_progress(move |_| {
                        observed.fetch_add(1, Ordering::SeqCst);
                    })
                    .add_documents(documents)
                    .build(&cx)
                    .await
                    .expect_err("ambiguous replacement must not publish");
                assert!(matches!(error, SearchError::InvalidConfig { .. }));
                assert_eq!(progress.load(Ordering::SeqCst), 0);
                for (path, before) in vector_paths.iter().zip(&original_vectors) {
                    assert_eq!(&std::fs::read(path).unwrap(), before);
                }
                let lexical =
                    QuillIndex::open(&cx, dir.path().join("lexical"), QuillConfig::default())
                        .await
                        .unwrap();
                assert_eq!(LexicalRead::doc_count(&lexical).unwrap(), 1);
                let hits = lexical.search_doc_ids(&cx, "originalsentinel", 10).unwrap();
                assert_eq!(hits.len(), 1);
                assert_eq!(hits[0].document_id, "doc-original");
            }
        });
    }

    #[cfg(feature = "quill")]
    #[test]
    fn quill_rebuild_keeps_lexical_fallback_for_failed_embeddings() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let dir = tempfile::tempdir().unwrap();
            IndexBuilder::new(dir.path())
                .with_embedder_stack(stub_stack())
                .add_document("doc-upsert", "oldsentinel")
                .add_document("doc-removed", "removedsentinel")
                .build(&cx)
                .await
                .unwrap();
            let quality = Arc::new(StubEmbedder {
                id: "stub-quality",
                dim: 4,
            });
            let stats = IndexBuilder::new(dir.path())
                .with_embedder_stack(EmbedderStack::from_parts(
                    Arc::new(SelectiveFailEmbedder),
                    Some(quality),
                ))
                .add_document("doc-upsert", "fail-fast-embedding fallbacksentry")
                .add_document("doc-added", "addedsentinel")
                .build(&cx)
                .await
                .expect("lexical replacement remains independent of embedding success");
            assert_eq!(stats.source_count, 2);
            assert_eq!(stats.doc_count, 1);
            assert_eq!(stats.error_count, 1);
            assert_eq!(stats.errors[0].0, "doc-upsert");
            assert_eq!(stats.quality_indexed, 1);
            let receipt = stats.lexical.unwrap();
            assert_eq!(receipt.indexed, 2);
            assert!(receipt.errors.is_empty());
            let lexical = QuillIndex::open(&cx, dir.path().join("lexical"), QuillConfig::default())
                .await
                .unwrap();
            assert_eq!(LexicalRead::doc_count(&lexical).unwrap(), 2);
            let hits = lexical.search_doc_ids(&cx, "fallbacksentry", 10).unwrap();
            assert_eq!(hits.len(), 1);
            assert_eq!(hits[0].document_id, "doc-upsert");
            for query in ["oldsentinel", "removedsentinel"] {
                assert!(lexical.search_doc_ids(&cx, query, 10).unwrap().is_empty());
            }
            let vectors = TwoTierIndex::open(dir.path(), TwoTierConfig::default()).unwrap();
            assert_eq!(vectors.doc_count(), 1);
            for id in ["doc-upsert", "doc-removed"] {
                assert!(vectors.fast_vector_for_doc_id(id).unwrap().is_none());
                assert!(vectors.quality_vector_for_doc_id(id).unwrap().is_none());
            }
        });
    }

    /// bd-8nqz.2: `open_hybrid` reports a mixed lexical layout as a typed
    /// error instead of silently picking an engine.
    #[cfg(feature = "quill")]
    #[test]
    fn open_hybrid_reports_mixed_layout_as_typed_error() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let dir = tempfile::tempdir().unwrap();
            IndexBuilder::new(dir.path())
                .with_embedder_stack(stub_stack())
                .add_document("doc-1", "Alpha content")
                .build(&cx)
                .await
                .unwrap();
            std::fs::write(dir.path().join("lexical").join("meta.json"), b"{}").unwrap();

            let error = open_hybrid(&cx, dir.path(), TwoTierConfig::default())
                .await
                .expect_err("mixed layout must be a typed error");
            assert!(
                error.to_string().contains("mixed"),
                "error must carry the typed layout label: {error}"
            );
        });
    }

    /// The facade must open a direct Tantivy generation while its writer is
    /// active, and its retained reader must leave later writers admissible.
    /// This also exercises the Tantivy-only `cass-compat` feature lane.
    #[cfg(feature = "lexical-tantivy")]
    #[test]
    fn open_hybrid_opens_direct_tantivy_without_writer_ownership() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let root = tempfile::tempdir().unwrap();
            IndexBuilder::new(root.path())
                .with_embedder_stack(stub_stack())
                .with_tantivy_lexical()
                .add_document("direct-doc", "directreadersentinel searchable content")
                .add_document("other-doc", "other lexical content")
                .build(&cx)
                .await
                .unwrap();
            let lexical_path = root.path().join("lexical");
            let writer = TantivyIndex::open(&lexical_path).unwrap();

            let parts = open_hybrid(&cx, root.path(), TwoTierConfig::default())
                .await
                .expect("hybrid readers must coexist with an active Tantivy writer");
            assert_eq!(parts.vectors.doc_count(), 2);
            assert_eq!(
                parts.lexical_backend,
                Some(LexicalReaderBackend::TantivyOracle)
            );
            let lexical = parts
                .lexical
                .expect("the Tantivy lexical arm must be attached");
            let hits = lexical
                .search(&cx, "directreadersentinel", 5)
                .await
                .unwrap();
            assert_eq!(hits.len(), 1);
            assert_eq!(hits[0].doc_id, "direct-doc");

            drop(writer);
            let _next_writer = TantivyIndex::open(&lexical_path)
                .expect("the retained facade reader must not own the writer lock");
            let hits = lexical
                .search(&cx, "directreadersentinel", 5)
                .await
                .unwrap();
            assert_eq!(hits.len(), 1);
            assert_eq!(hits[0].doc_id, "direct-doc");
        });
    }

    /// bd-8nqz.2: when both backends are compiled, a published Tantivy
    /// generation is a supported rollback target. The root inspector decides
    /// the engine; no Quill open is attempted against Tantivy's `meta.json`.
    #[cfg(all(feature = "quill", feature = "lexical-tantivy"))]
    #[test]
    fn open_lexical_reader_opens_current_tantivy_generation() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let root = tempfile::tempdir().unwrap();
            let lexical_root = root.path().join("lexical");
            let tantivy_dir = lexical_root.join("tantivy-v1");
            std::fs::create_dir_all(&tantivy_dir).unwrap();

            let tantivy = TantivyIndex::create(&tantivy_dir).unwrap();
            LexicalWrite::index_document(
                &tantivy,
                &cx,
                &IndexableDocument::new("tantivy-doc", "rollback sentinel"),
            )
            .await
            .unwrap();
            LexicalWrite::commit(&tantivy, &cx).await.unwrap();
            publish_current(
                &lexical_root,
                &CurrentPointer::new(BlueGreenEngine::Tantivy, "tantivy-v1", 0).unwrap(),
            )
            .unwrap();

            let (lexical, backend) = crate::open_lexical(&cx, root.path()).await.unwrap();
            assert_eq!(backend, LexicalReaderBackend::TantivyOracle);
            let hits = lexical.search(&cx, "rollback", 5).await.unwrap();
            assert_eq!(hits.len(), 1);
            assert_eq!(hits[0].doc_id, "tantivy-doc");

            drop(tantivy);
            let _next_writer = TantivyIndex::open(&tantivy_dir)
                .expect("the rollback reader must not retain a writer lock");
            let hits = lexical.search(&cx, "rollback", 5).await.unwrap();
            assert_eq!(hits.len(), 1);
            assert_eq!(hits[0].doc_id, "tantivy-doc");
        });
    }

    /// A fast embedder that cancels the caller context but completes its own
    /// work must still stop the vector-only build at the post-embed checkpoint,
    /// before the second document is touched.
    #[cfg(not(any(feature = "lexical", feature = "quill")))]
    #[test]
    fn vector_only_fast_cancellation_stops_later_documents() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let dir = tempfile::tempdir().unwrap();
            let calls = Arc::new(AtomicUsize::new(0));
            let error = IndexBuilder::new(dir.path())
                .with_embedder_stack(cancel_on_first_stack("fast-canceller", Arc::clone(&calls)))
                .add_document("doc-1", "first")
                .add_document("doc-2", "must not be embedded")
                .build(&cx)
                .await
                .expect_err("fast cancellation must abort the vector-only build");

            assert!(
                matches!(
                    &error,
                    SearchError::Cancelled { phase, reason }
                        if phase == "fast document embedding completion"
                            && reason.contains("cancel-on-first embedder")
                ),
                "caller-context cancellation must stay typed, got {error:?}"
            );
            assert_eq!(calls.load(Ordering::SeqCst), 1);
        });
    }

    /// Quality cancellation must not be downgraded into a fast-only success
    /// receipt. It aborts the vector-only build before the next document.
    #[cfg(not(any(feature = "lexical", feature = "quill")))]
    #[test]
    fn vector_only_quality_cancellation_is_not_degraded() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let dir = tempfile::tempdir().unwrap();
            let calls = Arc::new(AtomicUsize::new(0));
            let error = IndexBuilder::new(dir.path())
                .with_embedder_stack(cancel_on_first_stack(
                    "quality-canceller",
                    Arc::clone(&calls),
                ))
                .add_document("doc-1", "first")
                .add_document("doc-2", "must not be embedded")
                .build(&cx)
                .await
                .expect_err("quality cancellation must abort the vector-only build");

            assert!(
                matches!(
                    &error,
                    SearchError::Cancelled { phase, reason }
                        if phase == "quality-canceller embedding"
                            && reason == "cancel-on-first embedder"
                ),
                "typed quality cancellation must survive unchanged, got {error:?}"
            );
            assert_eq!(calls.load(Ordering::SeqCst), 1);
        });
    }

    /// bd-8nqz.3 cancellation matrix: a cancelled `Cx` aborts the build with
    /// the typed cancellation error — never a per-document receipt entry,
    /// never recovery-machinery churn — and a cleared `Cx` builds clean.
    #[cfg(feature = "quill")]
    #[test]
    fn build_rejects_cancelled_cx_with_typed_error() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let dir = tempfile::tempdir().unwrap();
            cx.set_cancel_requested(true);
            let error = IndexBuilder::new(dir.path())
                .with_embedder_stack(stub_stack())
                .add_document("doc-1", "content")
                .build(&cx)
                .await
                .expect_err("cancelled cx must reject the build");
            assert!(
                matches!(error, SearchError::Cancelled { .. }),
                "typed cancellation must survive to the caller, got {error:?}"
            );

            // Retry-clean: a cleared cx builds successfully from scratch.
            cx.set_cancel_requested(false);
            let fresh = tempfile::tempdir().unwrap();
            let stats = IndexBuilder::new(fresh.path())
                .with_embedder_stack(stub_stack())
                .add_document("doc-1", "content")
                .build(&cx)
                .await
                .expect("cleared cx must build clean");
            assert_eq!(stats.doc_count, 1);
        });
    }

    /// `open_hybrid` (bd-8nqz.3): the ergonomic opener must attach the
    /// lexical arm the advertised examples previously dropped, and the
    /// attached reader must actually answer through the trait object.
    #[cfg(any(feature = "lexical", feature = "quill"))]
    #[test]
    fn open_hybrid_attaches_lexical_arm() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let dir = tempfile::tempdir().unwrap();
            IndexBuilder::new(dir.path())
                .with_embedder_stack(stub_stack())
                .add_document("doc-1", "Alpha retrieval content")
                .add_document("doc-2", "Beta ranking content")
                .build(&cx)
                .await
                .unwrap();

            let parts = open_hybrid(&cx, dir.path(), TwoTierConfig::default())
                .await
                .unwrap();
            assert_eq!(parts.vectors.doc_count(), 2);
            #[cfg(feature = "quill")]
            assert_eq!(parts.lexical_backend, Some(LexicalReaderBackend::Quill));
            let wrong_width = EmbedderStack::from_parts(
                Arc::new(StubEmbedder {
                    id: "stub-fast",
                    dim: 3,
                }),
                None,
            );
            assert!(matches!(
                parts.clone().into_searcher(&cx, &wrong_width),
                Err(SearchError::DimensionMismatch {
                    expected: 4,
                    found: 3
                })
            ));
            for (fast, quality, field) in [
                (
                    "different-fast",
                    "stub-quality",
                    "search_activation.fast.producer_id",
                ),
                ("", "stub-quality", "search_activation.fast.producer_id"),
                (
                    "stub-fast",
                    "different-quality",
                    "search_activation.quality.producer_id",
                ),
            ] {
                let wrong = EmbedderStack::from_parts(
                    Arc::new(StubEmbedder { id: fast, dim: 4 }),
                    Some(Arc::new(StubEmbedder {
                        id: quality,
                        dim: 4,
                    })),
                );
                assert!(matches!(
                    parts.clone().into_searcher(&cx, &wrong),
                    Err(SearchError::InvalidConfig { field: actual, .. }) if actual == field
                ));
            }
            parts.clone().into_searcher(&cx, &stub_stack()).unwrap();
            let lexical = parts.lexical.expect("lexical arm must be attached");
            let hits = lexical.search(&cx, "Alpha", 5).await.unwrap();
            assert!(!hits.is_empty(), "trait-object search must answer");
        });
    }

    #[cfg(unix)]
    #[test]
    fn lexical_byte_accounting_excludes_symlinked_files_and_directory_cycles() {
        use std::os::unix::fs::symlink;

        let dir = tempfile::tempdir().unwrap();
        let lexical = dir.path().join("lexical");
        std::fs::create_dir(&lexical).unwrap();
        std::fs::write(lexical.join("segment"), b"abc").unwrap();
        let outside = dir.path().join("outside");
        std::fs::create_dir(&outside).unwrap();
        std::fs::write(outside.join("foreign"), b"outside contents").unwrap();
        symlink(&outside, lexical.join("foreign-directory")).unwrap();
        symlink(outside.join("foreign"), lexical.join("foreign-file")).unwrap();
        symlink(&lexical, lexical.join("cycle")).unwrap();

        assert_eq!(dir_size_bytes(&lexical), 3);
    }

    #[cfg(any(feature = "quill", feature = "lexical-tantivy"))]
    #[test]
    fn lexical_only_builder_creates_and_replaces_a_searchable_corpus() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            for backend in [
                #[cfg(feature = "quill")]
                LexicalReaderBackend::Quill,
                #[cfg(feature = "lexical-tantivy")]
                LexicalReaderBackend::TantivyOracle,
            ] {
                let dir = tempfile::tempdir().unwrap();
                let root = dir.path().join("keyword-only");
                let builder = || {
                    let builder = IndexBuilder::new(&root);
                    #[cfg(feature = "lexical-tantivy")]
                    if backend == LexicalReaderBackend::TantivyOracle {
                        return builder.with_tantivy_lexical();
                    }
                    builder
                };
                assert!(builder().build_lexical(&cx).await.is_err());
                assert!(!root.exists());
                let first = builder()
                    .add_document("keep", "old sentinel")
                    .add_document("omit", "obsolete sentinel")
                    .add_document("keep", "duplicate sentinel")
                    .build_lexical(&cx)
                    .await
                    .unwrap();
                assert!(first.published);
                assert_eq!(
                    (first.attempted, first.indexed, first.errors.len()),
                    (3, 2, 1)
                );
                let (reader, selected) = crate::open_lexical(&cx, &root).await.unwrap();
                assert_eq!(selected, backend);
                assert_eq!(reader.search(&cx, "sentinel", 10).await.unwrap().len(), 2);
                assert!(
                    reader
                        .search(&cx, "duplicate", 10)
                        .await
                        .unwrap()
                        .is_empty()
                );
                drop(reader);
                let replacement = builder()
                    .add_document("keep", "replacement body")
                    .add_document("new", "newcomer body")
                    .build_lexical(&cx)
                    .await
                    .unwrap();
                assert!(replacement.published && replacement.errors.is_empty());
                assert_eq!(replacement.indexed, 2);
                assert!(replacement.generation.unwrap() > first.generation.unwrap());
                for filename in [
                    VECTOR_INDEX_FAST_FILENAME,
                    VECTOR_INDEX_FALLBACK_FILENAME,
                    VECTOR_INDEX_QUALITY_FILENAME,
                ] {
                    assert!(!root.join(filename).exists());
                }
                let (reader, _) = crate::open_lexical(&cx, &root).await.unwrap();
                assert!(reader.search(&cx, "sentinel", 10).await.unwrap().is_empty());
                assert_eq!(
                    reader.search(&cx, "replacement", 1).await.unwrap()[0].doc_id,
                    "keep"
                );
                assert_eq!(
                    reader.search(&cx, "newcomer", 1).await.unwrap()[0].doc_id,
                    "new"
                );

                // Each of the three vector layouts makes this a hybrid root.
                // Refusal leaves the searchable corpus and the vector untouched.
                for filename in [
                    VECTOR_INDEX_FAST_FILENAME,
                    VECTOR_INDEX_FALLBACK_FILENAME,
                    VECTOR_INDEX_QUALITY_FILENAME,
                ] {
                    let vector = root.join(filename);
                    std::fs::write(&vector, b"existing tier").unwrap();
                    let rejected = builder()
                        .add_document("different", "unexpected")
                        .build_lexical(&cx)
                        .await;
                    assert!(matches!(rejected, Err(SearchError::InvalidConfig { .. })));
                    assert_eq!(std::fs::read(&vector).unwrap(), b"existing tier");
                    std::fs::remove_file(vector).unwrap();
                }
                let (reopened, _) = crate::open_lexical(&cx, &root).await.unwrap();
                assert_eq!(reopened.doc_count().unwrap(), 2);
                assert!(
                    reopened
                        .search(&cx, "unexpected", 1)
                        .await
                        .unwrap()
                        .is_empty()
                );
            }
        });
    }

    #[cfg(feature = "quill")]
    #[test]
    fn quill_replacement_never_leaves_a_mixed_corpus_in_the_recovery_slot() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let dir = tempfile::tempdir().unwrap();
            let builder = || IndexBuilder::new(dir.path());
            builder()
                .add_document("keep", "predecessor")
                .add_document("omit", "predecessor")
                .build_lexical(&cx)
                .await
                .unwrap();
            let receipt = builder()
                .add_document("keep", "successor")
                .add_document("add", "successor")
                .build_lexical(&cx)
                .await
                .unwrap();
            let lexical = &receipt.path;
            assert_eq!(
                receipt.generation,
                Some(load_manifest_pair(lexical).unwrap().manifest.generation)
            );
            // Recover directly from the last preceding MANIFEST. Maintenance
            // may already have sealed another complete copy of the successor.
            std::fs::rename(lexical.join("MANIFEST"), lexical.join("latest.saved")).unwrap();
            let (previous, _) = crate::open_lexical(&cx, dir.path()).await.unwrap();
            let old = previous.search(&cx, "predecessor", 4).await.unwrap().len();
            let new = previous.search(&cx, "successor", 4).await.unwrap().len();
            assert!(
                matches!((old, new), (2, 0) | (0, 2)),
                "recovered {old} old, {new} new"
            );
        });
    }

    #[cfg(any(feature = "quill", feature = "lexical-tantivy"))]
    #[test]
    fn public_lexical_reopen_searches_persisted_documents_without_vector_files() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            for expected_backend in [
                #[cfg(feature = "quill")]
                LexicalReaderBackend::Quill,
                #[cfg(feature = "lexical-tantivy")]
                LexicalReaderBackend::TantivyOracle,
            ] {
                let built = tempfile::tempdir().unwrap();
                let restored = tempfile::tempdir().unwrap();
                let builder = IndexBuilder::new(built.path())
                    .with_embedder_stack(stub_stack())
                    .add_document("alpha", "recovery sentinel")
                    .add_document("beta", "another document");
                #[cfg(feature = "lexical-tantivy")]
                let builder = if expected_backend == LexicalReaderBackend::TantivyOracle {
                    builder.with_tantivy_lexical()
                } else {
                    builder
                };
                builder.build(&cx).await.unwrap();
                std::fs::rename(
                    built.path().join("lexical"),
                    restored.path().join("lexical"),
                )
                .unwrap();
                let vector = restored.path().join(VECTOR_INDEX_FAST_FILENAME);
                for corrupt_vector in [false, true] {
                    if corrupt_vector {
                        std::fs::write(&vector, b"invalid-vector").unwrap();
                    }
                    let (reader, backend) =
                        crate::open_lexical(&cx, restored.path()).await.unwrap();
                    assert_eq!(backend, expected_backend);
                    let hits = reader.search(&cx, "sentinel", 5).await.unwrap();
                    assert_eq!(hits.len(), 1);
                    assert_eq!(hits[0].doc_id, "alpha");
                    if corrupt_vector {
                        assert_eq!(std::fs::read(&vector).unwrap(), b"invalid-vector");
                    } else {
                        assert!(!vector.exists());
                    }
                }
            }
        });
    }

    #[cfg(any(feature = "quill", feature = "lexical-tantivy"))]
    #[test]
    fn public_lexical_reopen_leaves_missing_and_obstructed_paths_untouched() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let root = tempfile::tempdir().unwrap();
            let dir = root.path().join("lexical");
            assert!(crate::open_lexical(&cx, root.path()).await.is_err());
            assert!(!dir.exists());
            std::fs::write(&dir, b"obstructed").unwrap();
            assert!(matches!(
                crate::open_lexical(&cx, root.path()).await,
                Err(SearchError::InvalidConfig { field, .. }) if field == "data_dir/lexical"
            ));
            assert_eq!(std::fs::read(&dir).unwrap(), b"obstructed");
            cx.set_cancel_requested(true);
            assert!(matches!(
                crate::open_lexical(&cx, root.path()).await,
                Err(SearchError::Cancelled { .. })
            ));
        });
    }

    #[cfg(feature = "quill")]
    #[test]
    fn public_lexical_reopen_preserves_corrupt_and_mixed_layout_evidence() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let root = tempfile::tempdir().unwrap();
            let dir = root.path().join("lexical");
            std::fs::create_dir(&dir).unwrap();
            let manifest = dir.join("MANIFEST");
            std::fs::write(&manifest, b"damaged-manifest").unwrap();
            assert!(crate::open_lexical(&cx, root.path()).await.is_err());
            assert_eq!(std::fs::read(&manifest).unwrap(), b"damaged-manifest");
            let tantivy = dir.join("meta.json");
            std::fs::write(&tantivy, b"{}").unwrap();
            assert!(matches!(
                crate::open_lexical(&cx, root.path()).await,
                Err(SearchError::InvalidConfig { field, .. }) if field == "data_dir/lexical"
            ));
            assert_eq!(std::fs::read(&manifest).unwrap(), b"damaged-manifest");
            assert_eq!(std::fs::read(&tantivy).unwrap(), b"{}");
            assert_eq!(std::fs::read_dir(dir).unwrap().count(), 2);
        });
    }

    #[cfg(feature = "quill")]
    #[test]
    fn open_hybrid_recovers_the_previous_lexical_manifest_without_mutating() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let dir = tempfile::tempdir().unwrap();
            IndexBuilder::new(dir.path())
                .with_embedder_stack(stub_stack())
                .add_document("retained-doc", "previousmanifest recovery sentinel")
                .build(&cx)
                .await
                .expect("build a real searchable Quill fixture");

            let lexical_dir = dir.path().join("lexical");
            let manifest = lexical_dir.join("MANIFEST");
            let previous = lexical_dir.join("MANIFEST.prev");
            if previous.exists() {
                std::fs::rename(&previous, lexical_dir.join("retained-older-manifest"))
                    .expect("preserve the older manifest fixture");
            }
            std::fs::copy(&manifest, &previous)
                .expect("retain the valid manifest in the fallback slot");
            std::fs::rename(&manifest, lexical_dir.join("retained-current-manifest"))
                .expect("preserve the primary bytes outside the live marker names");
            let snapshot = || {
                std::fs::read_dir(&lexical_dir)
                    .unwrap()
                    .map(|entry| {
                        let entry = entry.unwrap();
                        (entry.file_name(), std::fs::read(entry.path()).unwrap())
                    })
                    .collect::<std::collections::BTreeMap<_, _>>()
            };
            let before = snapshot();

            let parts = open_hybrid(&cx, dir.path(), TwoTierConfig::default())
                .await
                .expect("a valid previous manifest remains a readable lexical arm");
            assert_eq!(parts.lexical_backend, Some(LexicalReaderBackend::Quill));
            let lexical = parts
                .lexical
                .expect("the recoverable arm must not disappear");
            let hits = lexical.search(&cx, "previousmanifest", 5).await.unwrap();
            assert_eq!(hits.len(), 1);
            assert_eq!(hits[0].doc_id.as_str(), "retained-doc");
            drop(lexical);
            assert_eq!(
                snapshot(),
                before,
                "reader recovery must not publish or repair files"
            );
            assert!(!manifest.exists());
        });
    }

    fn hybrid_open_vector_fixture() -> tempfile::TempDir {
        let dir = tempfile::tempdir().expect("create vector-only hybrid fixture");
        let mut builder = TwoTierIndex::create(dir.path(), TwoTierConfig::default())
            .expect("create vector builder");
        builder.set_fast_embedder_id("stub-fast");
        builder
            .add_fast_record("doc-1", &[1.0, 0.0, 0.0, 0.0])
            .expect("add vector fixture");
        drop(builder.finish().expect("publish vector fixture"));
        dir
    }

    #[test]
    fn open_hybrid_keeps_a_missing_lexical_arm_optional() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let dir = hybrid_open_vector_fixture();
            let parts = open_hybrid(&cx, dir.path(), TwoTierConfig::default())
                .await
                .expect("a genuinely absent lexical arm remains optional");
            assert_eq!(parts.vectors.doc_count(), 1);
            assert!(parts.lexical.is_none());
            assert!(parts.lexical_backend.is_none());
            assert!(!dir.path().join("lexical").exists());
        });
    }

    #[cfg(any(feature = "quill", feature = "lexical-tantivy"))]
    #[test]
    fn open_hybrid_refuses_a_file_obstructing_the_lexical_arm() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let dir = hybrid_open_vector_fixture();
            let lexical_path = dir.path().join("lexical");
            let vector_path = dir.path().join(VECTOR_INDEX_FAST_FILENAME);
            let vector_bytes = std::fs::read(&vector_path).expect("read vector fixture");
            std::fs::write(&lexical_path, b"retained lexical obstruction")
                .expect("write the lexical obstruction");

            let error = open_hybrid(&cx, dir.path(), TwoTierConfig::default())
                .await
                .expect_err("a malformed lexical arm cannot become vector-only success");
            assert!(matches!(
                error,
                SearchError::InvalidConfig { field, value, .. }
                    if field == "data_dir/lexical" && value == "non-directory"
            ));
            assert_eq!(
                std::fs::read(&lexical_path).expect("read retained obstruction"),
                b"retained lexical obstruction"
            );
            assert_eq!(std::fs::read(&vector_path).unwrap(), vector_bytes);
        });
    }

    #[cfg(all(unix, any(feature = "quill", feature = "lexical-tantivy")))]
    #[test]
    fn open_hybrid_refuses_lexical_symlinks_without_following_them() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            for target_kind in ["missing", "file", "directory", "loop"] {
                let dir = hybrid_open_vector_fixture();
                let lexical_path = dir.path().join("lexical");
                let vector_path = dir.path().join(VECTOR_INDEX_FAST_FILENAME);
                let vector_bytes = std::fs::read(&vector_path).unwrap();
                let target = if target_kind == "loop" {
                    lexical_path.clone()
                } else {
                    dir.path().join("lexical-target")
                };
                match target_kind {
                    "file" => std::fs::write(&target, b"retained target").unwrap(),
                    "directory" => std::fs::create_dir(&target).unwrap(),
                    _ => {}
                }
                std::os::unix::fs::symlink(&target, &lexical_path)
                    .expect("create lexical symlink fixture");

                let error = open_hybrid(&cx, dir.path(), TwoTierConfig::default())
                    .await
                    .expect_err("an existing link is not an absent lexical arm");
                assert!(
                    matches!(
                        error,
                        SearchError::InvalidConfig { field, value, .. }
                            if field == "data_dir/lexical" && value == "non-directory"
                    ),
                    "target kind: {target_kind}"
                );
                assert_eq!(std::fs::read_link(&lexical_path).unwrap(), target);
                assert_eq!(std::fs::read(&vector_path).unwrap(), vector_bytes);
                if target_kind == "file" {
                    assert_eq!(std::fs::read(&target).unwrap(), b"retained target");
                } else if target_kind == "missing" {
                    assert!(!target.exists());
                }
            }
        });
    }

    #[test]
    fn open_hybrid_observes_cancellation_before_opening_any_arm() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let dir = hybrid_open_vector_fixture();
            let vector_path = dir.path().join(VECTOR_INDEX_FAST_FILENAME);
            let vector_bytes = std::fs::read(&vector_path).unwrap();
            let missing = dir.path().join("absent-index");
            cx.set_cancel_requested(true);

            for path in [dir.path(), missing.as_path()] {
                let error = open_hybrid(&cx, path, TwoTierConfig::default())
                    .await
                    .expect_err("cancellation must precede index access");
                assert!(matches!(
                    error,
                    SearchError::Cancelled { phase, .. } if phase == "hybrid index open"
                ));
            }
            assert_eq!(std::fs::read(&vector_path).unwrap(), vector_bytes);
            assert!(!missing.exists());
        });
    }

    /// Without a lexical backend compiled in, `open_hybrid` still opens the
    /// vector arms and reports the lexical arm as absent rather than erroring.
    #[cfg(not(any(feature = "quill", feature = "lexical-tantivy")))]
    #[test]
    fn open_hybrid_without_lexical_backend_reports_absent_arm() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let dir = tempfile::tempdir().unwrap();
            IndexBuilder::new(dir.path())
                .with_embedder_stack(stub_stack())
                .add_document("doc-1", "Alpha retrieval content")
                .build(&cx)
                .await
                .unwrap();

            let lexical_path = dir.path().join("lexical");
            std::fs::write(&lexical_path, b"unselected lexical artifact").unwrap();
            let parts = open_hybrid(&cx, dir.path(), TwoTierConfig::default())
                .await
                .unwrap();
            assert_eq!(parts.vectors.doc_count(), 1);
            assert!(parts.lexical.is_none());
            assert!(parts.lexical_backend.is_none());
            assert_eq!(
                std::fs::read(&lexical_path).unwrap(),
                b"unselected lexical artifact"
            );
        });
    }

    #[cfg(feature = "hash")]
    #[test]
    fn open_hybrid_refuses_a_hash_identity_generation() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let dir = tempfile::tempdir().unwrap();
            let hash_stack = EmbedderStack::from_parts(
                Arc::new(frankensearch_embed::HashEmbedder::default_256()) as Arc<dyn Embedder>,
                None,
            );
            IndexBuilder::new(dir.path())
                .with_embedder_stack(hash_stack)
                .add_document("doc-1", "Hello world")
                .build(&cx)
                .await
                .unwrap();

            let error = open_hybrid(&cx, dir.path(), TwoTierConfig::default())
                .await
                .expect_err("hash generations must not open as hybrid search");
            assert!(
                matches!(error, SearchError::EmbedderUnavailable { .. }),
                "expected EmbedderUnavailable, got: {error:?}"
            );
        });
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn admitted_v2_sync_opener_constructs_the_shipping_residual_cache_product() {
        use frankensearch_core::generation::{
            ArtifactGenerationIdentityV1, EmbeddingIdentityBundleV1, QuantizationFormat,
        };
        use frankensearch_core::{BoundQueryEmbedding, TieredQueryEmbeddings};

        let dir = owned_admitted_v2_sync_dir();
        let source_path = dir.join("fast.fsvi");
        let cache_dir = dir.join("residual-cache");
        std::fs::create_dir(&cache_dir).expect("create a fresh owned cache directory");

        let mut identity = EmbeddingIdentityBundleV1::explicit_test_model("facade-route", 2);
        "fsvi-v2".clone_into(&mut identity.storage.format);
        identity.storage.quantization = QuantizationFormat::F16;
        "little-endian".clone_into(&mut identity.storage.endianness);
        let binding = FsviV2IdentityBinding::new(
            ArtifactGenerationIdentityV1::new(91, [0x6d; 16]).expect("create a test generation"),
            identity.freeze().expect("freeze test identity"),
        )
        .expect("create a valid v2 binding");
        let mut writer = frankensearch_index::VectorIndex::create_v2(&source_path, binding.clone())
            .expect("create an admitted-v2 fixture");
        writer
            .write_record("exact-winner", &[0.0, 1.0])
            .expect("write winner");
        writer
            .write_record("other", &[1.0, 0.0])
            .expect("write other row");
        writer.finish().expect("seal fixture");

        let paths = TwoTierIndexPaths::new(&source_path);
        #[cfg(feature = "ann")]
        let discarded_ann_path = dir.join("discarded-by-sync-product.hnsw");
        #[cfg(feature = "ann")]
        let paths = paths.with_fast_ann(&discarded_ann_path);
        let searcher = open_admitted_v2_sync_with_residual_sidecar_cache(
            &paths,
            &binding,
            None,
            &cache_dir,
            TwoTierConfig {
                fast_only: true,
                // Force the ordinary two-tier opener's ANN threshold. The
                // synchronous residual facade must still not build or persist
                // this configured sidecar because it discards that container.
                hnsw_threshold: 0,
                ..TwoTierConfig::default()
            },
        )
        .expect("the facade opener constructs the shipping sync product");
        let query = TieredQueryEmbeddings::fast_only(
            BoundQueryEmbedding::new(
                vec![0.0, 1.0],
                EmbeddingIdentityBundleV1::explicit_test_model("facade-route", 2),
            )
            .expect("bind v2 query identity"),
        );
        let (results, _) = searcher
            .search_collect(&query, 1)
            .expect("search through the facade product opener");
        assert_eq!(results[0].doc_id, "exact-winner");
        assert_eq!(
            std::fs::read_dir(&cache_dir)
                .expect("inspect owned cache directory")
                .flatten()
                .count(),
            1,
            "the default facade opener must route through residual-cache publication"
        );
        #[cfg(feature = "ann")]
        assert!(
            !discarded_ann_path.exists(),
            "the owner-only synchronous facade must strip ANN paths instead of persisting an \
             artifact its in-memory product discards"
        );
    }
}
