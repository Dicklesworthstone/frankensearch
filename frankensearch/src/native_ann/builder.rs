//! Document-to-native retrieval construction over one retained source cohort.
//!
//! Unlike the legacy convenience builder, this path writes identity-complete
//! FSVI v2, admits those exact bytes, and constructs the native retrieval arms.
//! It never discovers, downloads, or substitutes a model. The supplied content
//! is already prepared input: no hidden canonicalization, title concatenation,
//! normalization, or dimension truncation is performed by this builder.
//!
//! A build exclusively creates a NEW directory under an existing trusted parent.
//! It never overwrites a live generation, updates CURRENT, or selects a generation
//! for other processes. A failure or dropped future may leave an incomplete
//! directory for diagnostics; directory existence is NOT a completion receipt.
//! Only a successful returned handle represents a complete source/vector cohort.
//! Explicit `NativeBuiltIndex::seal_for_reopen` persists that cohort under a
//! caller-retained receipt; reopening never discovers or selects a generation.
//! A caller-owned blocking pool, explicitly configured or inherited through Cx,
//! runs vector sealing, admission and native graph construction/persistence.
//! Inference remains asynchronous on the caller's runtime. Without a pool the
//! caller must provide a suitable synchronous execution lane. No pool or runtime
//! is created and a worker cannot select or install the generation it builds.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use asupersync::runtime::blocking_pool::BlockingPoolHandle;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use frankensearch_core::generation::{
    ArtifactGenerationIdentityV1, EmbeddingIdentityBundleV1, QuantizationFormat,
};
use frankensearch_core::traits::IdentityBoundEmbedding;
use frankensearch_index::native_hnsw::{HnswParams, NativeHnswGenerationReceiptV2};
use frankensearch_index::{
    FsviV2IdentityBinding, ValidatedFsviBytes, VectorIndex, VectorIndexWriter,
};

use super::{NativeAnnIndex, NativeWorker, checkpoint, invalid, lower_hex};
use crate::{Cx, Embedder, IndexableDocument, SearchResult, VectorHit};

mod batch;
mod input_budget;
mod snapshot;
mod source;
pub use snapshot::NativeReopenLimits;
pub use source::NativeSourceSelection;

/// Complete document-to-shard construction and explicitly selected restart.
pub mod sharded;

mod update;
#[cfg(feature = "quill")]
pub use update::{NativeFastCompletion, NativePartialQualityUpdate, NativeQualityCompletion};
pub use update::{NativeIndexQualityCompletion, NativeIndexUpdate};
use update::{ReuseRole, ReuseSource};

#[cfg(feature = "quill")]
pub mod keyword;

#[cfg(feature = "quill")]
mod hybrid;
#[cfg(feature = "quill")]
pub use hybrid::{NativeBuiltHybridIndex, NativeHybridReopenLimits};

#[cfg(feature = "quill")]
mod generation;
#[cfg(feature = "quill")]
pub use generation::{NativeBuiltExactGeneration, NativeGenerationDeletion};

/// Live whole-cohort serving and stale-safe installation of native hybrid updates.
#[cfg(feature = "quill")]
pub mod live;

/// Caller-clock deadlines for complete native hybrid queries.
#[cfg(feature = "quill")]
pub mod deadline;

/// Source-scoped candidate retrieval over a complete retained hybrid cohort.
#[cfg(feature = "quill")]
pub mod scope;

/// Revocable visibility scopes with eligible-only lexical statistics and exact vectors.
#[cfg(feature = "quill")]
pub mod visibility;
#[cfg(feature = "quill")]
pub use visibility::{
    NativeShardedVisibilityScope, NativeShardedVisibilitySearch, NativeVisibilityCursor,
    NativeVisibilityPage, NativeVisibilityPageOptions, NativeVisibilityRevision,
    NativeVisibilityRevisionProvider, NativeVisibilityScope, NativeVisibilitySearch,
};

/// Persisted vector precision; neither option changes the producing model.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NativeBuildPrecision {
    /// Preserve the model's f32 outputs.
    #[default]
    F32,
    /// Use the existing FSVI f16 writer and its validation/rounding rules.
    F16,
}

/// Explicit construction policy, independent of semantic versus control models.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum NativeBuildRetrieval {
    /// Do not allocate or persist a graph.
    #[default]
    Exact,
    /// Build and persist a native graph over the admitted vector owner.
    Hnsw {
        /// Existing native engine construction/search parameters.
        params: HnswParams,
        /// Deterministic graph construction seed.
        seed: u64,
    },
}

#[derive(Clone)]
struct TierPlan {
    embedder: Arc<dyn Embedder>,
    identity: EmbeddingIdentityBundleV1,
    precision: NativeBuildPrecision,
    retrieval: NativeBuildRetrieval,
}

impl TierPlan {
    fn new(embedder: Arc<dyn Embedder>) -> SearchResult<Self> {
        let identity = embedder.identity()?.clone();
        identity.validate()?;
        if usize::try_from(identity.space.dimension).ok() != Some(embedder.dimension()) {
            return Err(invalid(
                "builder.dimension",
                "mismatch",
                "provider dimension disagrees with its identity",
            ));
        }
        Ok(Self {
            embedder,
            identity,
            precision: NativeBuildPrecision::F32,
            retrieval: NativeBuildRetrieval::Exact,
        })
    }

    fn binding(
        &self,
        generation: &ArtifactGenerationIdentityV1,
    ) -> SearchResult<FsviV2IdentityBinding> {
        self.admit(self.embedder.identity()?)?;
        let mut identity = self.identity.clone();
        "fsvi-v2".clone_into(&mut identity.storage.format);
        identity.storage.quantization = match self.precision {
            NativeBuildPrecision::F32 => QuantizationFormat::F32,
            NativeBuildPrecision::F16 => QuantizationFormat::F16,
        };
        "little-endian".clone_into(&mut identity.storage.endianness);
        FsviV2IdentityBinding::new(*generation, identity.freeze()?)
            .map_err(|error| invalid("builder.binding", "rejected", &error.to_string()))
    }

    fn admit(&self, identity: &EmbeddingIdentityBundleV1) -> SearchResult<()> {
        identity.validate()?;
        // Compare the provider's complete output identity, before changing only
        // the persisted storage encoding in the FSVI binding. A copied model
        // name, dimension, or golden-vector certificate is not sufficient.
        if identity.fingerprint() != self.identity.fingerprint() {
            return Err(invalid(
                "builder.producer",
                "changed",
                "batch provider changed its frozen identity",
            ));
        }
        Ok(())
    }

    async fn write_batch(
        &self,
        cx: &Cx,
        writer: &mut VectorIndexWriter,
        documents: &[IndexableDocument],
    ) -> SearchResult<()> {
        checkpoint(cx, "native_ann.builder.before_batch")?;
        let texts: Vec<_> = documents.iter().map(|doc| doc.content.as_str()).collect();
        let response =
            batch::infer_admitted(cx, self.embedder.as_ref(), &self.identity, &texts).await;
        checkpoint(cx, "native_ann.builder.after_batch")?;
        let response = response?;
        if response.len() != documents.len() {
            return Err(invalid(
                "builder.batch",
                "cardinality",
                "one bound embedding is required per input document",
            ));
        }
        // Validate the entire returned batch before writing ANY row from it.
        for bound in &response {
            checkpoint(cx, "native_ann.builder.admit_output")?;
            self.admit_output(bound)?;
        }
        for (document, bound) in documents.iter().zip(response) {
            checkpoint(cx, "native_ann.builder.write_row")?;
            writer
                .write_record(document.id.as_str(), &bound.values)
                .map_err(|mut error| {
                    if let crate::SearchError::InvalidConfig { field, reason, .. } = &mut error
                        && field == "embedding"
                    {
                        let fingerprint = lower_hex(&Sha256::digest(document.id.as_bytes()).into());
                        reason.push_str(" (source_id_sha256=");
                        reason.push_str(&fingerprint);
                        reason.push(')');
                    }
                    error
                })?;
        }
        Ok(())
    }

    fn admit_output(&self, bound: &IdentityBoundEmbedding) -> SearchResult<()> {
        bound.validate()?;
        self.admit(&bound.identity)?;
        if usize::try_from(self.identity.space.dimension).ok() != Some(bound.values.len())
            || bound.values.iter().any(|v| !v.is_finite())
        {
            return Err(invalid(
                "builder.output",
                "invalid",
                "embedding dimensions and finite values must match the frozen producer",
            ));
        }
        Ok(())
    }
}

/// Build one fast and optional quality tier from exactly the same source cohort.
///
/// Models and their identities are retained from construction through queries.
/// Batch-native providers embed each group once per tier unless failure splitting
/// is enabled. Other providers keep their identity-checked bound-single operation
/// for every input, without raw fallback or splitting. An entire group is admitted
/// before any of its outputs is written. The builder does not retain
/// an additional corpus-sized matrix of f32 model outputs.
/// Source documents remain owned because later reranking must use the same text.
/// The v2 writer and final admitted owners have their own storage requirements.
/// Batch outputs follow the core Embedder contract's input order; this builder
/// cannot authenticate an implementor that lies about the text it embedded.
pub struct NativeIndexBuilder {
    directory: PathBuf,
    generation: ArtifactGenerationIdentityV1,
    fast: TierPlan,
    quality: Option<TierPlan>,
    batch_size: usize,
    max_batch_input_bytes: Option<usize>,
    split_failed_batches: bool,
    documents: Vec<IndexableDocument>,
    reuse: Option<Arc<ReuseSource>>,
    blocking_pool: Option<BlockingPoolHandle>,
}

impl NativeIndexBuilder {
    /// Freeze a destination path and fast provider identity without creating files.
    ///
    /// # Errors
    /// Returns invalid provider identity/dimension or current-directory errors.
    pub fn new(
        directory: impl AsRef<Path>,
        generation: ArtifactGenerationIdentityV1,
        fast: Arc<dyn Embedder>,
    ) -> SearchResult<Self> {
        let directory = directory.as_ref();
        let directory = if directory.is_absolute() {
            directory.to_path_buf()
        } else {
            std::env::current_dir()?.join(directory)
        };
        let fast = TierPlan::new(fast)?;
        fast.binding(&generation)?;
        Ok(Self {
            directory,
            generation,
            fast,
            quality: None,
            batch_size: 64,
            max_batch_input_bytes: None,
            split_failed_batches: false,
            documents: Vec::new(),
            reuse: None,
            blocking_pool: None,
        })
    }

    /// Run vector sealing, admission and graph construction on this caller's pool.
    ///
    /// Without an override, builds use the pool inherited through their Cx, when
    /// present. Inference remains asynchronously polled on the caller runtime;
    /// source validation, directory creation and in-memory row staging remain on
    /// that lane. The pool owner must remain alive and drain its workers.
    ///
    /// A stopped pool is refused before build creates a directory or starts
    /// inference. A pool stopping later is an error, never an inline retry.
    /// Dropping a queued build prevents finalization from starting. Running
    /// synchronous finalization can drain into the private, unselected directory,
    /// but can never install a generation or publish a caller-visible receipt.
    #[must_use]
    pub fn with_blocking_pool(mut self, pool: BlockingPoolHandle) -> Self {
        self.blocking_pool = Some(pool);
        self
    }

    fn build_pool(&self, cx: &Cx) -> SearchResult<Option<BlockingPoolHandle>> {
        checkpoint(cx, "native_ann.builder.pool_admission")?;
        let pool = self
            .blocking_pool
            .clone()
            .or_else(|| cx.blocking_pool_handle());
        if let Some(pool) = &pool {
            NativeWorker::BUILD.require_pool(cx, pool)?;
        }
        Ok(pool)
    }

    /// Add an independently dimensioned quality model; it may not change document
    /// identity semantics or mix hash-control with semantic provenance.
    ///
    /// # Errors
    /// Returns identity, dimension, document-contract or model-kind disagreement.
    pub fn with_quality_embedder(mut self, embedder: Arc<dyn Embedder>) -> SearchResult<Self> {
        let mut quality = TierPlan::new(embedder)?;
        if self.fast.identity.input.doc_id_semantics != quality.identity.input.doc_id_semantics
            || self.fast.identity.space.kind != quality.identity.space.kind
        {
            return Err(invalid(
                "builder.quality",
                "incompatible",
                "both tiers require one document-ID contract and semantic/control kind",
            ));
        }
        if self.split_failed_batches {
            quality.embedder = batch::wrap(quality.embedder, quality.identity.clone());
        }
        self.quality = Some(quality);
        Ok(self)
    }

    /// Set the bounded inference batch size.
    ///
    /// # Errors
    /// Rejects zero, before filesystem or model work.
    pub fn with_batch_size(mut self, batch_size: usize) -> SearchResult<Self> {
        if batch_size == 0 {
            return Err(invalid(
                "builder.batch_size",
                "0",
                "batch size must be positive",
            ));
        }
        self.batch_size = batch_size;
        Ok(self)
    }

    /// Recover ordinary batch inference failures through smaller bound requests.
    ///
    /// Off by default. When enabled, an `EmbeddingFailed` batch with more than
    /// one input is bisected in input order and retried with the SAME producer.
    /// Each child is strictly smaller, so a batch of N inputs issues at most
    /// 2*N-1 requests. A failed singleton aborts the build; no document or required
    /// tier is skipped. Outputs from successful siblings are held until the
    /// complete original batch succeeds, before any of its new rows are written.
    ///
    /// Cancellation, changed identities, malformed outputs and other error
    /// classes never trigger splitting. This can recover provider batch-size or
    /// memory limits but is not an unbounded transient retry or model fallback.
    /// Providers may see inputs more than once; callers using metered APIs must
    /// account for the extra requests. The configured batch size remains the
    /// maximum request size and successful batches are never split speculatively.
    ///
    /// Applies to both existing and subsequently configured quality tiers. The
    /// retained providers carry this policy into `begin_update` builds; it is not
    /// persisted as model identity and is not inferred when models are reopened.
    /// Query single-input dispatch is unchanged. No inference or files start here.
    #[must_use]
    pub fn with_batch_failure_splitting(mut self) -> Self {
        if !self.split_failed_batches {
            self.fast.embedder = batch::wrap(self.fast.embedder, self.fast.identity.clone());
            if let Some(quality) = &mut self.quality {
                quality.embedder =
                    batch::wrap(Arc::clone(&quality.embedder), quality.identity.clone());
            }
            self.split_failed_batches = true;
        }
        self
    }

    /// Select fast storage and exact/native retrieval without changing the model.
    #[must_use]
    pub fn with_fast_storage(
        mut self,
        precision: NativeBuildPrecision,
        retrieval: NativeBuildRetrieval,
    ) -> Self {
        self.fast.precision = precision;
        self.fast.retrieval = retrieval;
        self
    }

    /// Select quality storage/retrieval after configuring the quality model.
    ///
    /// # Errors
    /// Rejects configuration of an absent quality tier.
    pub fn with_quality_storage(
        mut self,
        precision: NativeBuildPrecision,
        retrieval: NativeBuildRetrieval,
    ) -> SearchResult<Self> {
        let quality = self.quality.as_mut().ok_or_else(|| {
            invalid(
                "builder.quality",
                "absent",
                "configure the quality provider first",
            )
        })?;
        quality.precision = precision;
        quality.retrieval = retrieval;
        Ok(self)
    }

    /// Add already-prepared source content. Duplicate or empty IDs are refused by
    /// build before files or inference; metadata and titles remain with the source.
    #[must_use]
    pub fn add_document(mut self, document: IndexableDocument) -> Self {
        self.documents.push(document);
        self
    }

    /// Add an owned cohort; input order does not affect physical document order.
    #[must_use]
    pub fn add_documents(mut self, documents: impl IntoIterator<Item = IndexableDocument>) -> Self {
        self.documents.extend(documents);
        self
    }

    /// Build a complete retained native generation, or return an error.
    ///
    /// All configured tiers are required. Provider/cancellation/admission/graph
    /// failures never remove a document, drop quality, or return a partial cohort.
    /// Empty cohorts produce explicitly empty admitted indexes without inference.
    /// There is no filesystem completion marker or discovery fallback: consumers
    /// must retain this successful handle, retain its explicit `seal_for_reopen`
    /// receipt, or publish its exact witnesses through their own trusted selector.
    /// Failed directories are not
    /// automatically deleted and are never overwritten by a subsequent attempt.
    /// Heavy vector finalization and graph work use the explicitly configured
    /// or inherited caller pool. The complete result is joined and admitted
    /// before delivery; no worker can publish a partial generation.
    ///
    /// # Errors
    /// Propagates source, identity, filesystem, provider, graph and cancellation
    /// errors. An already-existing destination is always refused.
    pub async fn build(mut self, cx: &Cx) -> SearchResult<NativeBuiltIndex> {
        checkpoint(cx, "native_ann.builder.start")?;
        let pool = self.build_pool(cx)?;
        self.validate_documents(cx)?;
        let fast_binding = self.fast.binding(&self.generation)?;
        let quality_binding = self
            .quality
            .as_ref()
            .map(|tier| tier.binding(&self.generation))
            .transpose()?;
        for tier in std::iter::once(&self.fast).chain(self.quality.iter()) {
            if let NativeBuildRetrieval::Hnsw { params, .. } = tier.retrieval {
                params.validate()?;
            }
        }
        checkpoint(cx, "native_ann.builder.create")?;
        // create_dir, not create_dir_all: an existing leaf (including symlinks)
        // cannot be adopted and a live directory can never be truncated.
        std::fs::create_dir(&self.directory)?;
        let directory = std::fs::canonicalize(&self.directory)?;
        let fast_path = directory.join("fast.fsvi");
        let quality_path = directory.join("quality.fsvi");
        let mut fast_writer = VectorIndex::create_v2(&fast_path, fast_binding.clone())?;
        let mut quality_writer = quality_binding
            .as_ref()
            .map(|binding| VectorIndex::create_v2(&quality_path, binding.clone()))
            .transpose()?;
        let mut batch_start = 0;
        while batch_start < self.documents.len() {
            let batch_end = input_budget::batch_end(
                cx,
                &self.documents,
                batch_start,
                self.batch_size,
                self.max_batch_input_bytes,
            )?;
            let batch = &self.documents[batch_start..batch_end];
            self.fast
                .write_batch_reusing(
                    cx,
                    &mut fast_writer,
                    batch,
                    self.reuse.as_deref().and_then(ReuseSource::fast_reuse),
                )
                .await?;
            if let (Some(tier), Some(writer)) = (&self.quality, &mut quality_writer) {
                let reuse = self.reuse.as_deref().and_then(ReuseSource::quality_reuse);
                tier.write_batch_reusing(cx, writer, batch, reuse).await?;
            }
            batch_start = batch_end;
        }
        let pending = PendingBuild {
            builder: self,
            directory,
            fast_binding,
            quality_binding,
            fast_path,
            quality_path,
            fast_writer,
            quality_writer,
        };
        match pool {
            Some(pool) => {
                Box::pin(NativeWorker::BUILD.run(cx, pool, move |worker| pending.finish(worker)))
                    .await
            }
            None => pending.finish(cx),
        }
    }

    // Shared preflight: a duplicate or oversized document in the LAST shard
    // must fail before the first shard creates files or starts inference.
    fn validate_documents(&mut self, cx: &Cx) -> SearchResult<()> {
        self.documents.sort_by(|a, b| a.id.cmp(&b.id));
        for (position, doc) in self.documents.iter().enumerate() {
            checkpoint(cx, "native_ann.builder.source")?;
            if doc.id.is_empty() || (position > 0 && self.documents[position - 1].id == doc.id) {
                return Err(invalid(
                    "builder.documents",
                    "empty-or-duplicate-id",
                    "source document IDs must be nonempty and unique",
                ));
            }
            input_budget::validate_document_size(doc.content.len(), self.max_batch_input_bytes)?;
        }
        Ok(())
    }
}

// All inputs move to the worker together. It has neither a live selection
// handle nor authority to publish a completion receipt to the caller.
struct PendingBuild {
    builder: NativeIndexBuilder,
    directory: PathBuf,
    fast_binding: FsviV2IdentityBinding,
    quality_binding: Option<FsviV2IdentityBinding>,
    fast_path: PathBuf,
    quality_path: PathBuf,
    fast_writer: VectorIndexWriter,
    quality_writer: Option<VectorIndexWriter>,
}

impl PendingBuild {
    fn finish(self, cx: &Cx) -> SearchResult<NativeBuiltIndex> {
        checkpoint(cx, "native_ann.builder.finish_vectors")?;
        self.fast_writer.finish()?;
        checkpoint(cx, "native_ann.builder.finish_quality_vectors")?;
        if let Some(writer) = self.quality_writer {
            writer.finish()?;
        }
        let fast = finish_tier(
            cx,
            self.builder.fast,
            self.fast_binding,
            self.fast_path,
            &self.builder.documents,
            self.builder
                .reuse
                .as_deref()
                .and_then(ReuseSource::fast_reuse),
        )?;
        let quality = match (self.builder.quality, self.quality_binding) {
            (Some(tier), Some(binding)) => Some(finish_tier(
                cx,
                tier,
                binding,
                self.quality_path,
                &self.builder.documents,
                self.builder
                    .reuse
                    .as_deref()
                    .and_then(ReuseSource::quality_reuse),
            )?),
            (None, None) => None,
            _ => {
                return Err(invalid(
                    "builder.quality",
                    "inconsistent",
                    "quality plan and binding must travel together",
                ));
            }
        };
        checkpoint(cx, "native_ann.builder.complete")?;
        Ok(NativeBuiltIndex {
            directory: self.directory,
            documents: self.builder.documents.into(),
            fast,
            quality,
        })
    }
}

/// A successfully built native tier with its retained query provider and exact
/// reopen specification. Paths are diagnostics/reopen inputs, never query inputs.
pub struct NativeBuiltTier {
    index: Arc<NativeAnnIndex>,
    embedder: Arc<dyn Embedder>,
    producer_identity: EmbeddingIdentityBundleV1,
    precision: NativeBuildPrecision,
    binding: FsviV2IdentityBinding,
    vector_path: PathBuf,
    graph_path: Option<PathBuf>,
    graph_receipt: Option<NativeHnswGenerationReceiptV2>,
}

impl NativeBuiltTier {
    /// The admitted native/exact index; no vector pathname is reopened by search.
    #[must_use]
    pub fn index(&self) -> &NativeAnnIndex {
        &self.index
    }
    /// Provider used to produce every stored row.
    #[must_use]
    pub fn embedder(&self) -> &dyn Embedder {
        self.embedder.as_ref()
    }
    /// Exact persisted v2 identity binding for a caller-owned reopen specification.
    #[must_use]
    pub const fn binding(&self) -> &FsviV2IdentityBinding {
        &self.binding
    }
    /// Newly created vector artifact.
    #[must_use]
    pub fn vector_path(&self) -> &Path {
        &self.vector_path
    }
    /// Persisted native graph, absent for explicitly exact construction.
    #[must_use]
    pub fn graph_path(&self) -> Option<&Path> {
        self.graph_path.as_deref()
    }
    /// Query with the retained producing provider.
    ///
    /// # Errors
    /// Propagates native text-search admission, inference and cancellation errors.
    pub async fn search(&self, cx: &Cx, text: &str, k: usize) -> SearchResult<Vec<VectorHit>> {
        self.index
            .search_text(cx, self.embedder(), text, k, None)
            .await
    }
}

/// One build's complete source cohort and required vector tiers.
///
/// Source text, IDs, metadata and vector handles are immutable through this API.
/// Holding this object protects queries from later changes to the source files.
/// An explicitly selected source/vector seal can restore this cohort after
/// restart. It is not composite lexical/vector publication authority or an
/// attestation of arbitrary independently opened lexical readers.
pub struct NativeBuiltIndex {
    directory: PathBuf,
    documents: Arc<[IndexableDocument]>,
    fast: NativeBuiltTier,
    quality: Option<NativeBuiltTier>,
}

impl NativeBuiltIndex {
    /// Directory exclusively created by this successful build.
    #[must_use]
    pub fn directory(&self) -> &Path {
        &self.directory
    }
    /// Required fast tier.
    #[must_use]
    pub const fn fast(&self) -> &NativeBuiltTier {
        &self.fast
    }
    /// Quality tier, present only when explicitly configured and fully built.
    #[must_use]
    pub const fn quality(&self) -> Option<&NativeBuiltTier> {
        self.quality.as_ref()
    }
    /// Exact source cohort in canonical document-ID order.
    #[must_use]
    pub fn documents(&self) -> &[IndexableDocument] {
        &self.documents
    }
    /// Resolve the input document from the retained cohort, not current storage.
    #[must_use]
    pub fn document(&self, id: &str) -> Option<&IndexableDocument> {
        self.documents
            .binary_search_by(|doc| doc.id.as_str().cmp(id))
            .ok()
            .map(|position| &self.documents[position])
    }
}

fn finish_tier(
    cx: &Cx,
    plan: TierPlan,
    binding: FsviV2IdentityBinding,
    vector_path: PathBuf,
    documents: &[IndexableDocument],
    reuse: Option<(&ReuseSource, ReuseRole)>,
) -> SearchResult<NativeBuiltTier> {
    checkpoint(cx, "native_ann.builder.admit_vectors")?;
    let bytes: Arc<[u8]> = std::fs::read(&vector_path)?.into();
    let owner = Arc::new(
        ValidatedFsviBytes::from_arc(bytes, &binding)
            .map_err(|error| invalid("builder.vector_admission", "rejected", &error.to_string()))?,
    );
    validate_source_membership(cx, &owner, documents)?;
    let (index, graph_path, graph_receipt) = match plan.retrieval {
        NativeBuildRetrieval::Exact => (NativeAnnIndex::exact(cx, owner)?, None, None),
        NativeBuildRetrieval::Hnsw { params, seed } => {
            let reused = reuse
                .map(|(source, role)| {
                    source.try_reuse_graph(cx, role, Arc::clone(&owner), documents, params, seed)
                })
                .transpose()?
                .flatten();
            let index = match reused {
                Some(index) => index,
                None => NativeAnnIndex::build(cx, owner, params, seed)?,
            };
            let graph_path = vector_path.with_extension("fshnsw");
            let receipt = index.save(cx, &graph_path)?;
            (index, Some(graph_path), Some(receipt))
        }
    };
    index.admit_identity(plan.embedder.identity()?)?;
    Ok(NativeBuiltTier {
        index: Arc::new(index),
        embedder: plan.embedder,
        producer_identity: plan.identity,
        precision: plan.precision,
        binding,
        vector_path,
        graph_path,
        graph_receipt,
    })
}

/// Shared by initial build and selected reopen. `documents` has already been
/// admitted as strictly increasing by ID; physical FSVI order is independent.
fn validate_source_membership(
    cx: &Cx,
    owner: &ValidatedFsviBytes,
    documents: &[IndexableDocument],
) -> SearchResult<()> {
    if owner.record_count() != documents.len() || owner.live_count() != documents.len() {
        return Err(invalid(
            "builder.source_join",
            "cardinality",
            "admitted vector membership must equal the complete source cohort",
        ));
    }
    // FSVI sorts its physical rows by (document hash, document ID), NOT by
    // lexical ID order. Resolve each admitted row back to the canonical source
    // cohort, retaining its physical position for vector lookup. Cardinality
    // plus one-to-one membership proves equality without reordering the owner.
    let mut seen = vec![false; documents.len()];
    for physical in 0..owner.record_count() {
        checkpoint(cx, "native_ann.builder.source_join")?;
        let row = owner.row(physical)?;
        let position = documents
            .binary_search_by(|doc| doc.id.as_str().cmp(row.doc_id()))
            .map_err(|_| {
                invalid(
                    "builder.source_join",
                    "document-id",
                    "admitted vector row is absent from the source cohort",
                )
            })?;
        if !row.flags().is_live() || std::mem::replace(&mut seen[position], true) {
            return Err(invalid(
                "builder.source_join",
                "duplicate-or-deleted",
                "every source document must map to exactly one live vector row",
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
