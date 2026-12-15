//! Core traits for the frankensearch search pipeline.
//!
//! - [`Embedder`]: Text embedding model interface (hash, model2vec, fastembed).
//! - [`Reranker`]: Cross-encoder reranking model interface.
//! - [`LexicalRead`] / [`LexicalWrite`]: Split full-text backend interface
//!   (Tantivy, FTS5, Quill).
//!
//! Async operations are represented as boxed futures so the traits remain
//! dyn-compatible for runtime polymorphism (`Box<dyn Embedder>`, etc.).

use std::any::Any;
use std::borrow::Cow;
use std::fmt;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use asupersync::Cx;
use serde::{Deserialize, Serialize};

use crate::error::{SearchError, SearchResult};
use crate::generation::{EmbeddingIdentityBundleV1, QuantizationFormat};
use crate::types::{
    EmbeddingMetrics, IndexMetrics, IndexableDocument, ScoredResult, SearchMetrics,
};

/// Boxed future carrying a `SearchResult<T>`.
pub type SearchFuture<'a, T> = Pin<Box<dyn Future<Output = SearchResult<T>> + Send + 'a>>;

fn bounded_embedder_diagnostic_id(id: &str) -> String {
    if !id.is_empty()
        && id.len() <= 128
        && id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'))
    {
        id.to_owned()
    } else {
        "<redacted-embedder-id>".to_owned()
    }
}

/// Vector output bound to the complete space, producer, input, and storage contracts.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
pub struct IdentityBoundEmbedding {
    /// Raw f32 vector values.
    pub values: Vec<f32>,
    /// Complete validated identity bundle used to produce the vector.
    pub identity: EmbeddingIdentityBundleV1,
}

impl fmt::Debug for IdentityBoundEmbedding {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("IdentityBoundEmbedding")
            .field("dimension", &self.values.len())
            .field("identity", &self.identity.fingerprint())
            .finish_non_exhaustive()
    }
}

impl IdentityBoundEmbedding {
    /// Validate the identity, exact vector dimension, and finite coordinates.
    ///
    /// # Errors
    ///
    /// Returns `InvalidConfig` when the identity is malformed, the vector
    /// length disagrees with its space, or any coordinate is NaN or infinite.
    /// Valid coordinates are never normalized, repaired, or otherwise changed.
    pub fn validate(&self) -> SearchResult<()> {
        let dimension = validate_embedding_identity(&self.identity)?;
        validate_embedding_values(&self.values, dimension)
    }
}

// Keep identity checks separate from per-row checks: a batch shares one
// immutable identity, which must be admitted even when the batch is empty.
fn validate_embedding_identity(identity: &EmbeddingIdentityBundleV1) -> SearchResult<usize> {
    identity.validate()?;
    let dimension =
        usize::try_from(identity.space.dimension).map_err(|_| SearchError::InvalidConfig {
            field: "identity_bound_embedding.dimension".to_owned(),
            value: identity.space.dimension.to_string(),
            reason: "dimension does not fit usize".to_owned(),
        })?;
    if identity.storage.quantization != QuantizationFormat::F32 {
        return Err(SearchError::InvalidConfig {
            field: "identity_bound_embedding.storage.quantization".to_owned(),
            value: format!("{:?}", identity.storage.quantization),
            reason: "an in-process Vec<f32> output must carry an f32 storage identity".to_owned(),
        });
    }
    if !identity.storage.format.starts_with("in-memory-") {
        return Err(SearchError::InvalidConfig {
            field: "identity_bound_embedding.storage.format".to_owned(),
            value: identity.storage.format.clone(),
            reason: "an in-process Vec<f32> output must carry an in-memory storage format"
                .to_owned(),
        });
    }
    if !matches!(
        identity.storage.endianness.as_str(),
        "native-f32-values" | "native-test-only"
    ) {
        return Err(SearchError::InvalidConfig {
            field: "identity_bound_embedding.storage.endianness".to_owned(),
            value: identity.storage.endianness.clone(),
            reason: "an in-process Vec<f32> output must carry a native-value contract".to_owned(),
        });
    }
    Ok(dimension)
}

/// Validate a provider's declared in-process output and its reported width.
///
/// This performs the same admission as the default bound embedding methods,
/// without invoking inference. Consumers of overridable provider methods can
/// use it before dispatch, including on empty or zero-result requests.
///
/// # Errors
///
/// Returns an identity or configuration error for an invalid bundle,
/// non-native output representation, or inconsistent vector width.
pub fn validate_embedder_identity(
    identity: &EmbeddingIdentityBundleV1,
    reported_dimension: usize,
) -> SearchResult<usize> {
    let dimension = validate_embedding_identity(identity)?;
    if reported_dimension != dimension {
        return Err(SearchError::InvalidConfig {
            field: "embedder.dimension".to_owned(),
            value: reported_dimension.to_string(),
            reason: format!("the immutable identity declares {dimension} vector elements"),
        });
    }
    Ok(dimension)
}

fn embedding_identity_changed() -> SearchError {
    SearchError::UnverifiableRemoteSpace {
        producer: "embedding.bound".to_owned(),
        reason:
            "embedding producer or response differs from the identity admitted before inference"
                .to_owned(),
    }
}

// Compare full contracts, never operational names or dimensions alone. A
// provider that loses identity after inference must not become a value-only
// failure that a partial-coverage builder can silently skip.
fn validate_embedding_producer(
    expected: &EmbeddingIdentityBundleV1,
    actual: SearchResult<&EmbeddingIdentityBundleV1>,
    dimension: impl FnOnce() -> usize,
) -> SearchResult<()> {
    let identity_matches = match actual {
        Ok(identity) => identity == expected,
        Err(error @ SearchError::Cancelled { .. }) => return Err(error),
        Err(_) => false,
    };
    if identity_matches && usize::try_from(expected.space.dimension).ok() == Some(dimension()) {
        Ok(())
    } else {
        Err(embedding_identity_changed())
    }
}

// A provider failure is retryable only while it still belongs to the admitted
// producer. Recheck before propagating an ordinary error, not just before
// returning vectors. An explicit cancellation remains terminal and must not
// invoke a provider again merely to classify its cancellation.
fn admit_embedding_outcome<T>(
    outcome: SearchResult<T>,
    recheck: impl FnOnce() -> SearchResult<()>,
) -> SearchResult<T> {
    match outcome {
        Err(error @ SearchError::Cancelled { .. }) => Err(error),
        outcome => {
            recheck()?;
            outcome
        }
    }
}

// Observe cancellation between provider callbacks and before using their
// results. Metadata access can request cancellation just like inference.
fn capture_embedding_producer(
    cx: &Cx,
    phase: &'static str,
    identity: SearchResult<&EmbeddingIdentityBundleV1>,
    dimension: impl FnOnce() -> usize,
) -> SearchResult<(EmbeddingIdentityBundleV1, usize)> {
    embedding_checkpoint(cx, phase)?;
    let identity = identity?;
    let admitted_dimension = validate_embedder_identity(identity, dimension());
    embedding_checkpoint(cx, phase)?;
    admitted_dimension.map(|dimension| (identity.clone(), dimension))
}

fn recheck_embedding_producer(
    cx: &Cx,
    phase: &'static str,
    expected: &EmbeddingIdentityBundleV1,
    actual: SearchResult<&EmbeddingIdentityBundleV1>,
    dimension: impl FnOnce() -> usize,
) -> SearchResult<()> {
    embedding_checkpoint(cx, phase)?;
    let admission = validate_embedding_producer(expected, actual, dimension);
    embedding_checkpoint(cx, phase)?;
    admission
}

fn validate_embedding_response(
    response: &IdentityBoundEmbedding,
    expected: &EmbeddingIdentityBundleV1,
) -> SearchResult<()> {
    // Reject foreign fields before invoking diagnostics that might echo them.
    if &response.identity != expected {
        return Err(embedding_identity_changed());
    }
    response.validate()
}

fn validate_embedding_values(values: &[f32], dimension: usize) -> SearchResult<()> {
    if values.len() != dimension {
        return Err(SearchError::InvalidConfig {
            field: "identity_bound_embedding.values".to_owned(),
            value: values.len().to_string(),
            reason: format!("expected {dimension} vector elements"),
        });
    }
    if let Some(index) = values.iter().position(|value| !value.is_finite()) {
        return Err(SearchError::InvalidConfig {
            field: "identity_bound_embedding.values".to_owned(),
            value: format!("non-finite coordinate at index {index}"),
            reason: "embedding coordinates must be finite".to_owned(),
        });
    }
    Ok(())
}

fn validate_embedding_batch_length(actual: usize, expected: usize) -> SearchResult<()> {
    if actual != expected {
        return Err(SearchError::InvalidConfig {
            field: "embedder.batch_length".to_owned(),
            value: actual.to_string(),
            reason: format!("expected exactly {expected} output vectors, one per input"),
        });
    }
    Ok(())
}

// ─── Model Category ─────────────────────────────────────────────────────────

/// Classification of an embedding model by its speed/quality tradeoff.
///
/// Used by `EmbedderStack` to pair a fast-tier and quality-tier embedder
/// for the two-tier progressive search pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ModelCategory {
    /// Hash-based (FNV-1a): ultra-fast, deterministic, not semantically meaningful.
    HashEmbedder,
    /// Static token embeddings (Model2Vec/potion): fast with good semantic quality.
    StaticEmbedder,
    /// Transformer inference (MiniLM/BGE): highest quality but slower.
    TransformerEmbedder,
    /// Cloud API embeddings (`OpenAI`, Gemini): high quality, network-dependent latency.
    ApiEmbedder,
}

impl fmt::Display for ModelCategory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::HashEmbedder => write!(f, "hash_embedder"),
            Self::StaticEmbedder => write!(f, "static_embedder"),
            Self::TransformerEmbedder => write!(f, "transformer_embedder"),
            Self::ApiEmbedder => write!(f, "api_embedder"),
        }
    }
}

impl ModelCategory {
    /// Returns the default progressive tier for this model category.
    #[must_use]
    pub const fn default_tier(self) -> ModelTier {
        match self {
            Self::HashEmbedder | Self::StaticEmbedder => ModelTier::Fast,
            Self::TransformerEmbedder | Self::ApiEmbedder => ModelTier::Quality,
        }
    }

    /// Whether this category is semantically meaningful by default.
    #[must_use]
    pub const fn default_semantic_flag(self) -> bool {
        !matches!(self, Self::HashEmbedder)
    }
}

/// Tier assignment in the progressive two-tier pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ModelTier {
    /// Ultra-fast path for immediate results.
    Fast,
    /// Higher-quality path for deferred refinement.
    Quality,
}

impl fmt::Display for ModelTier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Fast => write!(f, "fast"),
            Self::Quality => write!(f, "quality"),
        }
    }
}

/// Static metadata describing an embedder implementation.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ModelInfo {
    /// Stable model identifier used in index metadata.
    pub id: String,
    /// Human-friendly model name.
    pub name: String,
    /// Embedding dimensionality.
    pub dimension: usize,
    /// Embedder category by architecture/performance profile.
    pub category: ModelCategory,
    /// Default tier assignment in progressive search.
    pub tier: ModelTier,
    /// Whether embeddings encode semantic similarity.
    pub is_semantic: bool,
    /// Whether Matryoshka truncation is supported.
    pub supports_mrl: bool,
    /// Optional upstream model id (e.g., `HuggingFace`).
    pub huggingface_id: Option<String>,
    /// Optional model footprint on disk.
    pub size_bytes: Option<u64>,
    /// Optional model license string.
    pub license: Option<String>,
}

// ─── Embedder Trait ─────────────────────────────────────────────────────────

/// Core trait for text embedding models.
///
/// Implementations run under structured concurrency, so each async operation
/// receives a capability context (`&Cx`) as its first parameter.
///
/// # Contract
///
/// - `embed()` and `embed_batch()` are raw inference primitives; any caller
///   persisting, comparing, caching, or transporting vectors must use
///   `embed_bound()` or `embed_batch_bound()` so space and producer identity
///   travel with the values.
/// - Batches return exactly one vector per input, in input order. Bound
///   operations reject wrong counts, wrong dimensions, and non-finite values.
/// - `dimension()` must be constant for the lifetime of the embedder and agree
///   with its immutable identity.
/// - `id()` must be stable across process restarts for diagnostics and registry
///   selection, but never establishes vector-space compatibility.
pub trait Embedder: Send + Sync {
    /// Embed a single text string into a vector of f32 floats.
    ///
    /// The returned vector has exactly `self.dimension()` elements.
    /// This raw primitive carries no compatibility proof; use
    /// [`Self::embed_bound`] outside an implementation-local inference path.
    ///
    /// # Errors
    ///
    /// Returns `SearchError` if embedding inference fails.
    fn embed<'a>(&'a self, cx: &'a Cx, text: &'a str) -> SearchFuture<'a, Vec<f32>>;

    /// Embed a batch of text strings.
    ///
    /// Default implementation calls `embed` in a loop and observes cancellation
    /// between inputs. Neural models should override this to exploit batch
    /// inference and provide checkpoints within their own long-running work.
    /// This raw primitive carries no compatibility proof; use
    /// [`Self::embed_batch_bound`] when values leave the embedder boundary.
    ///
    /// # Errors
    ///
    /// Returns `SearchError` if any embedding inference fails or is cancelled.
    fn embed_batch<'a>(
        &'a self,
        cx: &'a Cx,
        texts: &'a [&'a str],
    ) -> SearchFuture<'a, Vec<Vec<f32>>> {
        Box::pin(async move {
            embedding_checkpoint(cx, "embedder.embed_batch")?;
            let mut out = Vec::with_capacity(texts.len());
            for text in texts {
                embedding_checkpoint(cx, "embedder.embed_batch")?;
                let outcome = self.embed(cx, text).await;
                embedding_checkpoint(cx, "embedder.embed_batch")?;
                out.push(outcome?);
            }
            embedding_checkpoint(cx, "embedder.embed_batch")?;
            Ok(out)
        })
    }

    /// Embed one input and bind the output to the complete verified identity.
    ///
    /// Admit the identity before inference; reject malformed or cancelled
    /// output before it can be persisted, compared, or cached. Producer drift
    /// is refused, and cancellation takes precedence over an inference error.
    fn embed_bound<'a>(
        &'a self,
        cx: &'a Cx,
        text: &'a str,
    ) -> SearchFuture<'a, IdentityBoundEmbedding> {
        Box::pin(async move {
            let phase = "embedder.embed_bound";
            embedding_checkpoint(cx, phase)?;
            let (identity, dimension) =
                capture_embedding_producer(cx, phase, self.identity(), || self.dimension())?;
            let outcome = self.embed(cx, text).await;
            embedding_checkpoint(cx, phase)?;
            let values = admit_embedding_outcome(outcome, || {
                recheck_embedding_producer(cx, phase, &identity, self.identity(), || {
                    self.dimension()
                })
            })?;
            validate_embedding_values(&values, dimension)?;
            embedding_checkpoint(cx, phase)?;
            Ok(IdentityBoundEmbedding { values, identity })
        })
    }

    /// Embed a batch and bind every output to the same verified identity.
    ///
    /// Validation is all-or-error: a backend returning too few or too many
    /// vectors cannot silently drop inputs through a downstream `zip`. Even
    /// an empty batch must carry a valid identity. Producer identity is checked
    /// again after inference; cancellation outranks a backend error.
    /// Inference implementations remain responsible for cancellation checkpoints
    /// within blocking work.
    fn embed_batch_bound<'a>(
        &'a self,
        cx: &'a Cx,
        texts: &'a [&'a str],
    ) -> SearchFuture<'a, Vec<IdentityBoundEmbedding>> {
        Box::pin(async move {
            let phase = "embedder.embed_batch_bound";
            embedding_checkpoint(cx, phase)?;
            let (identity, dimension) =
                capture_embedding_producer(cx, phase, self.identity(), || self.dimension())?;
            let outcome = self.embed_batch(cx, texts).await;
            embedding_checkpoint(cx, phase)?;
            let vectors = admit_embedding_outcome(outcome, || {
                recheck_embedding_producer(cx, phase, &identity, self.identity(), || {
                    self.dimension()
                })
            })?;
            validate_embedding_batch_length(vectors.len(), texts.len())?;
            let bound = vectors
                .into_iter()
                .map(|values| {
                    embedding_checkpoint(cx, phase)?;
                    validate_embedding_values(&values, dimension)?;
                    Ok(IdentityBoundEmbedding {
                        values,
                        identity: identity.clone(),
                    })
                })
                .collect::<SearchResult<Vec<_>>>()?;
            embedding_checkpoint(cx, phase)?;
            Ok(bound)
        })
    }

    /// Whether [`Self::embed_batch_bound`] binds, for each input, exactly what
    /// [`Self::embed_bound`] would: the same producer, identity and checks,
    /// served as one batch.
    ///
    /// Batching callers (including both facade builders) send batches only when
    /// this is `true` and otherwise keep one `embed_bound` per input. The core
    /// defaults satisfy it for a producer that overrides neither bound
    /// operation, so such producers may return `true`. A producer that
    /// overrides only `embed_bound` must keep the default `false`: the default
    /// `embed_batch_bound` would bind its raw batch output instead.
    fn bound_batch_is_native(&self) -> bool {
        false
    }

    /// Complete immutable identity of this embedder and its output/storage contract.
    ///
    /// Legacy/custom implementations that have not supplied a complete identity
    /// fail closed here; raw model names and dimensions never synthesize
    /// compatibility.
    ///
    /// # Errors
    ///
    /// Returns `InvalidConfig` when the implementation is not identity-aware.
    fn identity(&self) -> SearchResult<&EmbeddingIdentityBundleV1> {
        Err(SearchError::InvalidConfig {
            field: "embedder.identity".to_owned(),
            value: bounded_embedder_diagnostic_id(self.id()),
            reason: "embedder did not supply a complete immutable identity bundle".to_owned(),
        })
    }

    /// The dimensionality of embedding vectors produced by this model.
    fn dimension(&self) -> usize;

    /// A unique, stable identifier for this embedder.
    ///
    /// Examples: `"fnv-hash-384"`, `"potion-multilingual-128M"`, `"all-MiniLM-L6-v2"`.
    /// This is operational metadata only. Persistence and compatibility checks
    /// must use the complete immutable identity bundle.
    fn id(&self) -> &str;

    /// Human-readable model name.
    fn model_name(&self) -> &str;

    /// Whether this embedder is loaded and operational.
    fn is_ready(&self) -> bool {
        true
    }

    /// Whether this embedder produces semantically meaningful vectors.
    ///
    /// Hash embedders return `false`; neural models return `true`.
    fn is_semantic(&self) -> bool;

    /// The speed/quality category of this embedder.
    fn category(&self) -> ModelCategory;

    /// Default progressive tier assignment.
    fn tier(&self) -> ModelTier {
        self.category().default_tier()
    }

    /// Whether this model supports Matryoshka Representation Learning
    /// (dimension truncation for faster search with controlled quality loss).
    fn supports_mrl(&self) -> bool {
        false
    }

    /// Truncate and re-normalize embedding to `target_dim`.
    ///
    /// # Errors
    ///
    /// Returns `InvalidConfig` when `target_dim` is zero.
    fn truncate_embedding(&self, embedding: &[f32], target_dim: usize) -> SearchResult<Vec<f32>> {
        if target_dim == 0 {
            return Err(SearchError::InvalidConfig {
                field: "target_dim".to_owned(),
                value: "0".to_owned(),
                reason: "target dimension must be at least 1".to_owned(),
            });
        }

        if target_dim >= embedding.len() {
            return Ok(embedding.to_vec());
        }

        Ok(l2_normalize(&embedding[..target_dim]))
    }
}

// ─── Synchronous Embedder Bridge ─────────────────────────────────────────

/// Synchronous embedding interface for host projects that call embedders from
/// non-async contexts.
///
/// Implement this trait for embedders whose `embed` operations are inherently
/// synchronous (e.g., hash embedders, CPU-only ONNX inference). The companion
/// [`SyncEmbedderAdapter`] wraps any `SyncEmbed` implementor into a full
/// async [`Embedder`], suitable for use anywhere frankensearch expects one.
///
/// # Example
///
/// ```ignore
/// use frankensearch_core::traits::{SyncEmbed, SyncEmbedderAdapter, Embedder};
///
/// struct MyHashEmbedder { dim: usize }
///
/// impl SyncEmbed for MyHashEmbedder {
///     fn embed_sync(&self, text: &str) -> SearchResult<Vec<f32>> { /* ... */ }
///     fn dimension(&self) -> usize { self.dim }
///     fn id(&self) -> &str { "my-hash" }
///     fn model_name(&self) -> &str { "My Hash Embedder" }
///     fn is_semantic(&self) -> bool { false }
///     fn category(&self) -> ModelCategory { ModelCategory::HashEmbedder }
/// }
///
/// // Use it as a full async Embedder:
/// let adapted: Box<dyn Embedder> = Box::new(SyncEmbedderAdapter(MyHashEmbedder { dim: 256 }));
/// ```
pub trait SyncEmbed: Send + Sync {
    /// Synchronously embed a single text into a vector.
    ///
    /// This raw primitive carries no compatibility proof; callers that persist,
    /// compare, cache, or transport the vector must use
    /// [`Self::embed_bound_sync`].
    ///
    /// # Errors
    ///
    /// Returns [`SearchError`] when embedding fails (for example model load,
    /// inference, or input validation failures).
    fn embed_sync(&self, text: &str) -> SearchResult<Vec<f32>>;

    /// Synchronously embed a batch of texts.
    ///
    /// Default implementation calls [`embed_sync`](Self::embed_sync) for each text.
    /// Use [`Self::embed_batch_bound_sync`] when vectors leave an
    /// implementation-local inference path.
    ///
    /// # Errors
    ///
    /// Returns the first [`SearchError`] encountered while embedding any item
    /// in the batch.
    fn embed_batch_sync(&self, texts: &[&str]) -> SearchResult<Vec<Vec<f32>>> {
        texts.iter().map(|t| self.embed_sync(t)).collect()
    }

    /// Synchronously embed one input and bind it to the complete identity.
    ///
    /// # Errors
    ///
    /// Returns the embedding error or fails closed when identity, dimension,
    /// or finite-coordinate validation fails. Identity is admitted before work
    /// and checked again before returning values.
    fn embed_bound_sync(&self, text: &str) -> SearchResult<IdentityBoundEmbedding> {
        let identity = self.identity()?.clone();
        let dimension = validate_embedder_identity(&identity, self.dimension())?;
        let values = admit_embedding_outcome(self.embed_sync(text), || {
            validate_embedding_producer(&identity, self.identity(), || self.dimension())
        })?;
        validate_embedding_values(&values, dimension)?;
        Ok(IdentityBoundEmbedding { values, identity })
    }

    /// Synchronously embed a batch and bind every output to one identity.
    ///
    /// # Errors
    ///
    /// Returns the first embedding or validation error. A batch must return
    /// exactly one finite, correctly dimensioned vector per input; no partial
    /// batch is returned. Identity is validated even for an empty batch and
    /// producer drift during inference is refused.
    fn embed_batch_bound_sync(&self, texts: &[&str]) -> SearchResult<Vec<IdentityBoundEmbedding>> {
        let identity = self.identity()?.clone();
        let dimension = validate_embedder_identity(&identity, self.dimension())?;
        let vectors = admit_embedding_outcome(self.embed_batch_sync(texts), || {
            validate_embedding_producer(&identity, self.identity(), || self.dimension())
        })?;
        validate_embedding_batch_length(vectors.len(), texts.len())?;
        vectors
            .into_iter()
            .map(|values| {
                validate_embedding_values(&values, dimension)?;
                Ok(IdentityBoundEmbedding {
                    values,
                    identity: identity.clone(),
                })
            })
            .collect()
    }

    /// Whether the bound batch preserves each input's bound-single contract.
    ///
    /// This is the synchronous counterpart of [`Embedder::bound_batch_is_native`]
    /// and is forwarded by [`SyncEmbedderAdapter`]. Opt in only when the batch
    /// uses the same producer, identity, values and validation as
    /// [`Self::embed_bound_sync`]. Overriding only the bound-single operation
    /// must keep `false`: the default bound batch dispatches raw inference.
    fn bound_batch_is_native(&self) -> bool {
        false
    }

    /// Complete immutable identity of this embedder and its output/storage contract.
    ///
    /// # Errors
    ///
    /// Returns `InvalidConfig` when the implementation is not identity-aware.
    fn identity(&self) -> SearchResult<&EmbeddingIdentityBundleV1> {
        Err(SearchError::InvalidConfig {
            field: "sync_embedder.identity".to_owned(),
            value: bounded_embedder_diagnostic_id(self.id()),
            reason: "embedder did not supply a complete immutable identity bundle".to_owned(),
        })
    }

    /// The output dimensionality of embedding vectors.
    fn dimension(&self) -> usize;

    /// Unique, stable operational identifier for this embedder.
    ///
    /// It never substitutes for the immutable identity bundle in persistence or
    /// compatibility checks.
    fn id(&self) -> &str;

    /// Human-readable model name.
    fn model_name(&self) -> &str {
        self.id()
    }

    /// Whether the embedder is loaded and operational.
    fn is_ready(&self) -> bool {
        true
    }

    /// Whether this embedder produces semantically meaningful vectors.
    fn is_semantic(&self) -> bool;

    /// The speed/quality category of this embedder.
    fn category(&self) -> ModelCategory;

    /// Default progressive tier assignment.
    fn tier(&self) -> ModelTier {
        self.category().default_tier()
    }

    /// Whether this model supports Matryoshka Representation Learning.
    fn supports_mrl(&self) -> bool {
        false
    }
}

/// Adapts a [`SyncEmbed`] implementor into a full async [`Embedder`].
///
/// Each operation invokes its corresponding synchronous method when polled.
/// Bound operations preserve custom `embed_bound_sync`/`embed_batch_bound_sync`
/// dispatch and validate the actual responses against the pre-inference identity;
/// they never replace a provider's bound result with relabeled raw inference.
/// Cancellation is checked before work and after either success or failure.
///
/// This adapter does not create a blocking pool or preempt running inference.
/// Expensive synchronous providers must still be polled on the caller's blocking
/// lane. Raw methods remain raw, including for legacy identity-unaware providers.
pub struct SyncEmbedderAdapter<T: SyncEmbed>(pub T);

fn embedding_checkpoint(cx: &Cx, phase: &'static str) -> SearchResult<()> {
    cx.checkpoint().map_err(|error| SearchError::Cancelled {
        phase: phase.to_owned(),
        reason: cx
            .cancel_reason()
            .map_or_else(|| error.to_string(), |reason| reason.to_string()),
    })
}

impl<T: SyncEmbed + 'static> Embedder for SyncEmbedderAdapter<T> {
    fn embed<'a>(&'a self, cx: &'a Cx, text: &'a str) -> SearchFuture<'a, Vec<f32>> {
        Box::pin(async move {
            embedding_checkpoint(cx, "sync_embed.embed")?;
            let outcome = self.0.embed_sync(text);
            embedding_checkpoint(cx, "sync_embed.embed")?;
            outcome
        })
    }

    fn embed_batch<'a>(
        &'a self,
        cx: &'a Cx,
        texts: &'a [&'a str],
    ) -> SearchFuture<'a, Vec<Vec<f32>>> {
        Box::pin(async move {
            embedding_checkpoint(cx, "sync_embed.embed_batch")?;
            let outcome = self.0.embed_batch_sync(texts);
            embedding_checkpoint(cx, "sync_embed.embed_batch")?;
            outcome
        })
    }

    fn embed_bound<'a>(
        &'a self,
        cx: &'a Cx,
        text: &'a str,
    ) -> SearchFuture<'a, IdentityBoundEmbedding> {
        Box::pin(async move {
            let phase = "sync_embed.embed_bound";
            embedding_checkpoint(cx, phase)?;
            let (identity, _) =
                capture_embedding_producer(cx, phase, self.0.identity(), || self.0.dimension())?;
            let outcome = self.0.embed_bound_sync(text);
            embedding_checkpoint(cx, phase)?;
            let response = admit_embedding_outcome(outcome, || {
                recheck_embedding_producer(cx, phase, &identity, self.0.identity(), || {
                    self.0.dimension()
                })
            })?;
            validate_embedding_response(&response, &identity)?;
            embedding_checkpoint(cx, phase)?;
            Ok(response)
        })
    }

    fn embed_batch_bound<'a>(
        &'a self,
        cx: &'a Cx,
        texts: &'a [&'a str],
    ) -> SearchFuture<'a, Vec<IdentityBoundEmbedding>> {
        Box::pin(async move {
            let phase = "sync_embed.embed_batch_bound";
            embedding_checkpoint(cx, phase)?;
            let (identity, _) =
                capture_embedding_producer(cx, phase, self.0.identity(), || self.0.dimension())?;
            let outcome = self.0.embed_batch_bound_sync(texts);
            embedding_checkpoint(cx, phase)?;
            let responses = admit_embedding_outcome(outcome, || {
                recheck_embedding_producer(cx, phase, &identity, self.0.identity(), || {
                    self.0.dimension()
                })
            })?;
            validate_embedding_batch_length(responses.len(), texts.len())?;
            for response in &responses {
                embedding_checkpoint(cx, phase)?;
                validate_embedding_response(response, &identity)?;
            }
            embedding_checkpoint(cx, phase)?;
            Ok(responses)
        })
    }

    fn identity(&self) -> SearchResult<&EmbeddingIdentityBundleV1> {
        self.0.identity()
    }

    fn bound_batch_is_native(&self) -> bool {
        self.0.bound_batch_is_native()
    }

    fn dimension(&self) -> usize {
        self.0.dimension()
    }

    fn id(&self) -> &str {
        self.0.id()
    }

    fn model_name(&self) -> &str {
        self.0.model_name()
    }

    fn is_ready(&self) -> bool {
        self.0.is_ready()
    }

    fn is_semantic(&self) -> bool {
        self.0.is_semantic()
    }

    fn category(&self) -> ModelCategory {
        self.0.category()
    }

    fn tier(&self) -> ModelTier {
        self.0.tier()
    }

    fn supports_mrl(&self) -> bool {
        self.0.supports_mrl()
    }
}

#[cfg(test)]
// The fixtures implement `id(&self) -> &str` with a literal, as the trait spells it.
#[allow(clippy::unnecessary_literal_bound)]
mod bound_completion_contract_tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use asupersync::test_utils::run_test_with_cx;

    #[derive(Clone, Copy)]
    enum Drift {
        None,
        Identity,
        Dimension,
        MissingIdentity,
        IdentityCancelled,
    }

    #[derive(Clone, Copy)]
    enum Completion {
        Success,
        Failure,
        Cancelled,
    }

    struct State {
        admitted: EmbeddingIdentityBundleV1,
        foreign: EmbeddingIdentityBundleV1,
        drift: Drift,
        completion: Completion,
        changed: AtomicBool,
        calls: AtomicUsize,
        identity_reads: AtomicUsize,
        dimension_reads: AtomicUsize,
        widths: std::sync::Mutex<Vec<usize>>,
    }

    impl State {
        fn new(drift: Drift, completion: Completion) -> Self {
            let admitted = EmbeddingIdentityBundleV1::explicit_test_model("bound-fence", 2);
            let mut foreign = admitted.clone();
            "private-drift-canary".clone_into(&mut foreign.producer.backend);
            Self {
                admitted,
                foreign,
                drift,
                completion,
                changed: AtomicBool::new(false),
                calls: AtomicUsize::new(0),
                identity_reads: AtomicUsize::new(0),
                dimension_reads: AtomicUsize::new(0),
                widths: std::sync::Mutex::new(Vec::new()),
            }
        }

        fn infer(&self, count: usize) -> SearchResult<Vec<Vec<f32>>> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.widths.lock().unwrap().push(count);
            self.changed.store(true, Ordering::SeqCst);
            match self.completion {
                Completion::Success => Ok(vec![vec![0.25, -0.0]; count]),
                Completion::Failure => Err(SearchError::EmbeddingFailed {
                    model: "original-provider".to_owned(),
                    source: "original inference failure".into(),
                }),
                Completion::Cancelled => Err(SearchError::Cancelled {
                    phase: "provider.cancelled".to_owned(),
                    reason: "original cancellation".to_owned(),
                }),
            }
        }

        fn current_identity(&self) -> SearchResult<&EmbeddingIdentityBundleV1> {
            self.identity_reads.fetch_add(1, Ordering::SeqCst);
            if self.changed.load(Ordering::SeqCst) {
                match self.drift {
                    Drift::Identity => return Ok(&self.foreign),
                    Drift::MissingIdentity => return Err(embedding_identity_changed()),
                    Drift::IdentityCancelled => {
                        return Err(SearchError::Cancelled {
                            phase: "provider.identity.cancelled".to_owned(),
                            reason: "original identity cancellation".to_owned(),
                        });
                    }
                    Drift::None | Drift::Dimension => {}
                }
            }
            Ok(&self.admitted)
        }

        fn current_dimension(&self) -> usize {
            self.dimension_reads.fetch_add(1, Ordering::SeqCst);
            if self.changed.load(Ordering::SeqCst) && matches!(self.drift, Drift::Dimension) {
                3
            } else {
                2
            }
        }
    }

    // Exercise the actual SyncEmbed defaults, not a test-local reimplementation.
    impl SyncEmbed for State {
        fn embed_sync(&self, _text: &str) -> SearchResult<Vec<f32>> {
            Ok(self.infer(1)?.pop().unwrap())
        }

        fn embed_batch_sync(&self, texts: &[&str]) -> SearchResult<Vec<Vec<f32>>> {
            self.infer(texts.len())
        }

        fn identity(&self) -> SearchResult<&EmbeddingIdentityBundleV1> {
            self.current_identity()
        }

        fn dimension(&self) -> usize {
            self.current_dimension()
        }

        fn id(&self) -> &str {
            "bound-fence"
        }

        fn is_semantic(&self) -> bool {
            false
        }

        fn category(&self) -> ModelCategory {
            ModelCategory::HashEmbedder
        }
    }

    struct RawAsync(State);

    impl Embedder for RawAsync {
        fn embed<'a>(&'a self, _cx: &'a Cx, text: &'a str) -> SearchFuture<'a, Vec<f32>> {
            Box::pin(async move { self.0.embed_sync(text) })
        }

        fn embed_batch<'a>(
            &'a self,
            _cx: &'a Cx,
            texts: &'a [&'a str],
        ) -> SearchFuture<'a, Vec<Vec<f32>>> {
            Box::pin(async move { self.0.embed_batch_sync(texts) })
        }

        fn identity(&self) -> SearchResult<&EmbeddingIdentityBundleV1> {
            self.0.current_identity()
        }

        fn dimension(&self) -> usize {
            self.0.current_dimension()
        }

        fn id(&self) -> &str {
            "bound-fence"
        }

        fn model_name(&self) -> &str {
            self.id()
        }

        fn is_semantic(&self) -> bool {
            false
        }

        fn category(&self) -> ModelCategory {
            ModelCategory::HashEmbedder
        }
    }

    // Deliberately omits its own producer check: the async adapter must also
    // enforce admission when synchronous bound methods are overridden.
    struct BoundOverride {
        state: State,
    }

    impl SyncEmbed for BoundOverride {
        fn embed_sync(&self, _text: &str) -> SearchResult<Vec<f32>> {
            panic!("the adapter must not replace custom bound inference with raw inference")
        }

        fn embed_bound_sync(&self, _text: &str) -> SearchResult<IdentityBoundEmbedding> {
            Ok(IdentityBoundEmbedding {
                values: self.state.infer(1)?.pop().unwrap(),
                identity: self.state.admitted.clone(),
            })
        }

        fn embed_batch_bound_sync(
            &self,
            texts: &[&str],
        ) -> SearchResult<Vec<IdentityBoundEmbedding>> {
            Ok(self
                .state
                .infer(texts.len())?
                .into_iter()
                .map(|values| IdentityBoundEmbedding {
                    values,
                    identity: self.state.admitted.clone(),
                })
                .collect())
        }

        fn bound_batch_is_native(&self) -> bool {
            true
        }

        fn identity(&self) -> SearchResult<&EmbeddingIdentityBundleV1> {
            self.state.current_identity()
        }

        fn dimension(&self) -> usize {
            self.state.current_dimension()
        }

        fn id(&self) -> &str {
            "bound-fence"
        }

        fn is_semantic(&self) -> bool {
            false
        }

        fn category(&self) -> ModelCategory {
            ModelCategory::HashEmbedder
        }
    }

    fn assert_drift(error: &SearchError) {
        assert!(!error.to_string().contains("private-drift-canary"));
        assert!(matches!(error, SearchError::UnverifiableRemoteSpace { .. }));
    }

    fn custom_adapter(drift: Drift, completion: Completion) -> SyncEmbedderAdapter<BoundOverride> {
        SyncEmbedderAdapter(BoundOverride {
            state: State::new(drift, completion),
        })
    }

    #[test]
    fn sync_defaults_check_producer_after_success_and_failure() {
        for drift in [Drift::Identity, Drift::Dimension, Drift::MissingIdentity] {
            for completion in [Completion::Success, Completion::Failure] {
                for batch in [false, true] {
                    let provider = State::new(drift, completion);
                    let error = if batch {
                        provider.embed_batch_bound_sync(&["a", "b"]).unwrap_err()
                    } else {
                        provider.embed_bound_sync("a").unwrap_err()
                    };
                    assert_drift(&error);
                    assert_eq!(provider.calls.load(Ordering::SeqCst), 1);
                }
            }
        }
    }

    #[test]
    fn async_defaults_check_producer_after_success_and_failure() {
        run_test_with_cx(|cx| async move {
            for drift in [Drift::Identity, Drift::Dimension, Drift::MissingIdentity] {
                for completion in [Completion::Success, Completion::Failure] {
                    for batch in [false, true] {
                        let provider = RawAsync(State::new(drift, completion));
                        let error = if batch {
                            provider
                                .embed_batch_bound(&cx, &["a", "b"])
                                .await
                                .unwrap_err()
                        } else {
                            provider.embed_bound(&cx, "a").await.unwrap_err()
                        };
                        assert_drift(&error);
                        assert_eq!(provider.0.calls.load(Ordering::SeqCst), 1);
                    }
                }
            }
        });
    }

    #[test]
    fn sync_adapter_checks_custom_bound_methods_after_success_and_failure() {
        run_test_with_cx(|cx| async move {
            for drift in [Drift::Identity, Drift::Dimension, Drift::MissingIdentity] {
                for completion in [Completion::Success, Completion::Failure] {
                    for batch in [false, true] {
                        let provider = custom_adapter(drift, completion);
                        let error = if batch {
                            provider
                                .embed_batch_bound(&cx, &["a", "b"])
                                .await
                                .unwrap_err()
                        } else {
                            provider.embed_bound(&cx, "a").await.unwrap_err()
                        };
                        assert_drift(&error);
                        assert_eq!(provider.0.state.calls.load(Ordering::SeqCst), 1);
                    }
                }
            }
        });
    }

    fn assert_original_failure(error: SearchError) {
        match error {
            SearchError::EmbeddingFailed { model, source } => {
                assert_eq!(model, "original-provider");
                assert_eq!(source.to_string(), "original inference failure");
            }
            other => panic!("stable producer must retain its ordinary error: {other}"),
        }
    }

    #[test]
    fn stable_producer_errors_remain_ordinary_across_all_bound_entry_points() {
        run_test_with_cx(|cx| async move {
            for batch in [false, true] {
                let synchronous = State::new(Drift::None, Completion::Failure);
                let asynchronous = RawAsync(State::new(Drift::None, Completion::Failure));
                let adapter = custom_adapter(Drift::None, Completion::Failure);
                let errors = if batch {
                    [
                        synchronous.embed_batch_bound_sync(&["a", "b"]).unwrap_err(),
                        asynchronous
                            .embed_batch_bound(&cx, &["a", "b"])
                            .await
                            .unwrap_err(),
                        adapter
                            .embed_batch_bound(&cx, &["a", "b"])
                            .await
                            .unwrap_err(),
                    ]
                } else {
                    [
                        synchronous.embed_bound_sync("a").unwrap_err(),
                        asynchronous.embed_bound(&cx, "a").await.unwrap_err(),
                        adapter.embed_bound(&cx, "a").await.unwrap_err(),
                    ]
                };
                for error in errors {
                    assert_original_failure(error);
                }
            }
        });
    }

    #[test]
    fn typed_cancellation_preserves_its_phase_without_reentering_the_producer() {
        run_test_with_cx(|cx| async move {
            for batch in [false, true] {
                let synchronous = State::new(Drift::Identity, Completion::Cancelled);
                let asynchronous = RawAsync(State::new(Drift::Identity, Completion::Cancelled));
                let adapter = custom_adapter(Drift::Identity, Completion::Cancelled);
                let errors = if batch {
                    [
                        synchronous.embed_batch_bound_sync(&["a", "b"]).unwrap_err(),
                        asynchronous
                            .embed_batch_bound(&cx, &["a", "b"])
                            .await
                            .unwrap_err(),
                        adapter
                            .embed_batch_bound(&cx, &["a", "b"])
                            .await
                            .unwrap_err(),
                    ]
                } else {
                    [
                        synchronous.embed_bound_sync("a").unwrap_err(),
                        asynchronous.embed_bound(&cx, "a").await.unwrap_err(),
                        adapter.embed_bound(&cx, "a").await.unwrap_err(),
                    ]
                };
                for error in errors {
                    assert!(matches!(error, SearchError::Cancelled { phase, reason }
                        if phase == "provider.cancelled" && reason == "original cancellation"));
                }
                for state in [&synchronous, &asynchronous.0, &adapter.0.state] {
                    assert_eq!(state.identity_reads.load(Ordering::SeqCst), 1);
                    assert_eq!(state.calls.load(Ordering::SeqCst), 1);
                }
            }
        });
    }

    #[test]
    fn identity_lookup_cancellation_remains_terminal_across_bound_entry_points() {
        run_test_with_cx(|cx| async move {
            for at_admission in [false, true] {
                for completion in [Completion::Success, Completion::Failure] {
                    for operation in ["single", "batch", "empty-batch"] {
                        let synchronous = State::new(Drift::IdentityCancelled, completion);
                        let asynchronous =
                            RawAsync(State::new(Drift::IdentityCancelled, completion));
                        let default_adapter =
                            SyncEmbedderAdapter(State::new(Drift::IdentityCancelled, completion));
                        let custom = custom_adapter(Drift::IdentityCancelled, completion);
                        let states = [
                            &synchronous,
                            &asynchronous.0,
                            &default_adapter.0,
                            &custom.0.state,
                        ];
                        for state in states {
                            state.changed.store(at_admission, Ordering::SeqCst);
                        }
                        let texts = if operation == "empty-batch" {
                            &[][..]
                        } else {
                            &["a", "b"][..]
                        };
                        let errors = if operation == "single" {
                            [
                                synchronous.embed_bound_sync("a").unwrap_err(),
                                asynchronous.embed_bound(&cx, "a").await.unwrap_err(),
                                default_adapter.embed_bound(&cx, "a").await.unwrap_err(),
                                custom.embed_bound(&cx, "a").await.unwrap_err(),
                            ]
                        } else {
                            [
                                synchronous.embed_batch_bound_sync(texts).unwrap_err(),
                                asynchronous
                                    .embed_batch_bound(&cx, texts)
                                    .await
                                    .unwrap_err(),
                                default_adapter
                                    .embed_batch_bound(&cx, texts)
                                    .await
                                    .unwrap_err(),
                                custom.embed_batch_bound(&cx, texts).await.unwrap_err(),
                            ]
                        };
                        for error in errors {
                            match error {
                                SearchError::Cancelled { phase, reason } => {
                                    assert_eq!(phase, "provider.identity.cancelled");
                                    assert_eq!(reason, "original identity cancellation");
                                }
                                other => panic!("identity cancellation was replaced: {other}"),
                            }
                        }
                        assert!(!cx.is_cancel_requested());
                        for (state, admission_reads) in states.into_iter().zip([1, 1, 2, 1]) {
                            assert_eq!(
                                state.calls.load(Ordering::SeqCst),
                                usize::from(!at_admission)
                            );
                            assert_eq!(
                                state.identity_reads.load(Ordering::SeqCst),
                                if at_admission { 1 } else { admission_reads + 1 }
                            );
                            assert_eq!(
                                state.dimension_reads.load(Ordering::SeqCst),
                                if at_admission { 0 } else { admission_reads },
                                "dimension called after typed identity cancellation"
                            );
                            let widths = state.widths.lock().unwrap();
                            if at_admission {
                                assert!(widths.is_empty());
                            } else {
                                assert_eq!(
                                    *widths,
                                    vec![if operation == "single" {
                                        1
                                    } else {
                                        texts.len()
                                    }]
                                );
                            }
                        }
                    }
                }
            }
        });
    }

    struct CancelOnAdmission<'a> {
        state: State,
        cx: &'a Cx,
        cancel_read: usize,
        refuse_cancelled_read: bool,
    }

    impl Embedder for CancelOnAdmission<'_> {
        fn embed<'a>(&'a self, _cx: &'a Cx, text: &'a str) -> SearchFuture<'a, Vec<f32>> {
            Box::pin(async move { self.state.embed_sync(text) })
        }

        fn embed_batch<'a>(
            &'a self,
            _cx: &'a Cx,
            texts: &'a [&'a str],
        ) -> SearchFuture<'a, Vec<Vec<f32>>> {
            Box::pin(async move { self.state.embed_batch_sync(texts) })
        }

        fn identity(&self) -> SearchResult<&EmbeddingIdentityBundleV1> {
            let identity = self.state.current_identity();
            if self.state.identity_reads.load(Ordering::SeqCst) == self.cancel_read {
                self.cx.set_cancel_requested(true);
                if self.refuse_cancelled_read {
                    return Err(embedding_identity_changed());
                }
            }
            identity
        }

        fn dimension(&self) -> usize {
            self.state.current_dimension()
        }

        fn id(&self) -> &str {
            "bound-fence"
        }

        fn model_name(&self) -> &str {
            self.id()
        }

        fn is_semantic(&self) -> bool {
            false
        }

        fn category(&self) -> ModelCategory {
            ModelCategory::HashEmbedder
        }
    }

    #[test]
    fn cancellation_at_pre_inference_identity_admission_does_no_inference() {
        run_test_with_cx(|cx| async move {
            for refuse_cancelled_read in [false, true] {
                for batch in [false, true] {
                    let provider = CancelOnAdmission {
                        state: State::new(Drift::None, Completion::Success),
                        cx: &cx,
                        cancel_read: 1,
                        refuse_cancelled_read,
                    };
                    let error = if batch {
                        provider
                            .embed_batch_bound(&cx, &["a", "b"])
                            .await
                            .unwrap_err()
                    } else {
                        provider.embed_bound(&cx, "a").await.unwrap_err()
                    };
                    assert!(matches!(error, SearchError::Cancelled { .. }));
                    assert_eq!(provider.state.calls.load(Ordering::SeqCst), 0);
                    assert_eq!(provider.state.dimension_reads.load(Ordering::SeqCst), 0);
                    cx.set_cancel_requested(false);
                }
            }
        });
    }

    #[test]
    fn cancellation_during_post_inference_admission_wins_over_success_error_and_drift() {
        run_test_with_cx(|cx| async move {
            for drift in [Drift::None, Drift::Identity] {
                for completion in [Completion::Success, Completion::Failure] {
                    for batch in [false, true] {
                        let provider = CancelOnAdmission {
                            state: State::new(drift, completion),
                            cx: &cx,
                            cancel_read: 2,
                            refuse_cancelled_read: false,
                        };
                        let error = if batch {
                            provider
                                .embed_batch_bound(&cx, &["a", "b"])
                                .await
                                .unwrap_err()
                        } else {
                            provider.embed_bound(&cx, "a").await.unwrap_err()
                        };
                        assert!(matches!(error, SearchError::Cancelled { .. }));
                        assert_eq!(provider.state.calls.load(Ordering::SeqCst), 1);
                        assert_eq!(provider.state.dimension_reads.load(Ordering::SeqCst), 1);
                        cx.set_cancel_requested(false);
                    }
                }
            }
        });
    }

    #[test]
    fn sync_adapter_forwards_explicit_native_batch_contract_without_raw_dispatch() {
        run_test_with_cx(|cx| async move {
            let conservative = SyncEmbedderAdapter(State::new(Drift::None, Completion::Success));
            assert!(!conservative.bound_batch_is_native());
            let native = custom_adapter(Drift::None, Completion::Success);
            assert!(native.bound_batch_is_native());
            let output = native
                .embed_batch_bound(&cx, &["a", "b", "a"])
                .await
                .unwrap();
            assert_eq!(output.len(), 3);
            assert_eq!(*native.0.state.widths.lock().unwrap(), vec![3]);
            for value in output {
                assert_eq!(value.identity, native.0.state.admitted);
                assert_eq!(value.values[0].to_bits(), 0.25_f32.to_bits());
                assert_eq!(value.values[1].to_bits(), (-0.0_f32).to_bits());
            }
        });
    }
}

// ─── Embedding Utilities ──────────────────────────────────────────────────

/// L2-normalizes a vector to unit length.
///
/// Returns a zero vector if the input has zero norm (avoids division by zero).
#[must_use]
pub fn l2_normalize(vec: &[f32]) -> Vec<f32> {
    let norm_sq: f32 = vec.iter().map(|x| x * x).sum();
    if !norm_sq.is_finite() || norm_sq < f32::EPSILON {
        return vec![0.0; vec.len()];
    }
    let inv_norm = 1.0 / norm_sq.sqrt();
    vec.iter().map(|x| x * inv_norm).collect()
}

/// L2-normalizes a vector to unit length **in place**.
///
/// Bit-identical to [`l2_normalize`] (same `norm_sq` accumulation, same
/// `is_finite`/`EPSILON` guard, same `x * inv_norm` scaling, zero vector on zero
/// norm) but reuses the caller's owned buffer instead of allocating a fresh `Vec` —
/// for callers that already own the vector (e.g. the hash embedder builds its
/// accumulator then normalizes it), this drops one dimension-sized allocation.
pub fn l2_normalize_in_place(vec: &mut [f32]) {
    let norm_sq: f32 = vec.iter().map(|x| x * x).sum();
    if !norm_sq.is_finite() || norm_sq < f32::EPSILON {
        for x in vec.iter_mut() {
            *x = 0.0;
        }
        return;
    }
    let inv_norm = 1.0 / norm_sq.sqrt();
    // Element-wise scale — runtime-AVX2 (~1.7× over the SSE2 auto-vec on this
    // no-global-avx2 build); bit-identical (per-element IEEE multiply).
    crate::simd::scale_f32_in_place(vec, inv_norm);
}

/// Computes cosine similarity between two vectors.
///
/// Returns 0.0 if either vector has zero norm.
///
/// # Panics
///
/// Panics in debug mode if the vectors have different lengths.
#[must_use]
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    // Runtime length check — debug_assert is stripped in release builds,
    // and zip would silently truncate mismatched vectors.
    if a.len() != b.len() {
        return 0.0;
    }

    let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    let norm_a: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let norm_b: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();

    let denom = norm_a * norm_b;
    if !denom.is_finite() || denom < f32::EPSILON {
        return 0.0;
    }
    dot / denom
}

/// Truncates an embedding to a target dimension and re-normalizes.
///
/// Only meaningful for models that support Matryoshka Representation Learning (MRL),
/// where the first N dimensions capture most of the variance.
///
/// Returns the original vector unchanged if `target_dim >= embedding.len()`.
#[must_use]
pub fn truncate_embedding(embedding: &[f32], target_dim: usize) -> Vec<f32> {
    if target_dim >= embedding.len() {
        return embedding.to_vec();
    }
    l2_normalize(&embedding[..target_dim])
}

// ─── Reranker Trait ─────────────────────────────────────────────────────────

/// A document for reranking: pairs a document ID with its text content.
///
/// Text must be provided because cross-encoders process query+document
/// pairs through a transformer. `ScoredResult` intentionally does not
/// carry text to avoid memory waste in the common case.
#[derive(Debug, Clone)]
pub struct RerankDocument {
    /// Document identifier.
    pub doc_id: String,
    /// Document text content for cross-encoder input.
    pub text: String,
}

/// A reranking score for a single document.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RerankScore {
    /// Document identifier.
    pub doc_id: String,
    /// Cross-encoder relevance score (typically sigmoid-activated logit).
    pub score: f32,
    /// Zero-based position in the exact document slice supplied for reranking.
    pub original_rank: usize,
    /// Raw pre-sigmoid logit, when the backend exposes it.
    ///
    /// Some cross-encoder implementations only emit a final score (after sigmoid
    /// activation). When the raw logit is unavailable, this field is `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw_logit: Option<f32>,
}

impl RerankScore {
    /// Admit one complete response against the exact documents sent to a reranker.
    ///
    /// Every input must have exactly one score whose zero-based `original_rank`
    /// and document ID agree with that input. Scores may arrive in any order;
    /// scores and optional logits must be finite. Validate before changing any
    /// candidate order or publishing score evidence, including when unavailable
    /// text compacted the original candidate window.
    ///
    /// # Errors
    ///
    /// Returns `RerankFailed` for malformed output, without including document
    /// IDs or model output in diagnostics. Caller cancellation remains terminal.
    pub fn validate_response(
        cx: &Cx,
        documents: &[RerankDocument],
        scores: &[Self],
    ) -> SearchResult<()> {
        let checkpoint = || -> SearchResult<()> {
            let checkpoint = cx.checkpoint();
            if checkpoint.is_err() || cx.is_cancel_requested() {
                return Err(SearchError::Cancelled {
                    phase: "reranker_score_validation".to_owned(),
                    reason: cx.cancel_reason().map_or_else(
                        || "rerank operation cancelled".to_owned(),
                        |reason| reason.to_string(),
                    ),
                });
            }
            Ok(())
        };
        checkpoint()?;
        let invalid = |reason: &'static str| SearchError::RerankFailed {
            model: "rerank.response".to_owned(),
            source: reason.into(),
        };
        if scores.len() != documents.len() {
            return Err(invalid(
                "reranker response must score every submitted document exactly once",
            ));
        }
        let mut seen = vec![false; documents.len()];
        for score in scores {
            checkpoint()?;
            let Some(document) = documents.get(score.original_rank) else {
                return Err(invalid("reranker response contains an invalid input rank"));
            };
            if seen[score.original_rank]
                || document.doc_id != score.doc_id
                || !score.score.is_finite()
                || score.raw_logit.is_some_and(|logit| !logit.is_finite())
            {
                return Err(invalid(
                    "reranker response has duplicate, mismatched or non-finite scores",
                ));
            }
            seen[score.original_rank] = true;
        }
        checkpoint()
    }
}

/// Core trait for cross-encoder reranking models.
///
/// Cross-encoders process query+document pairs together through a transformer,
/// producing more accurate relevance scores than bi-encoder cosine similarity.
/// This accuracy comes at the cost of not being able to pre-compute anything:
/// every query-document pair requires a full inference pass.
///
/// # Graceful Failure
///
/// The reranking step should never block search results. If the model is
/// unavailable or inference fails, implementations should return
/// `Err(SearchError::RerankFailed { .. })` and callers should fall back
/// to the original RRF scores.
pub trait Reranker: Send + Sync {
    /// Score and re-rank documents against a query.
    ///
    /// Returns documents sorted by descending cross-encoder score.
    ///
    /// # Errors
    ///
    /// Returns `SearchError::RerankFailed` if cross-encoder inference fails.
    fn rerank<'a>(
        &'a self,
        cx: &'a Cx,
        query: &'a str,
        documents: &'a [RerankDocument],
    ) -> SearchFuture<'a, Vec<RerankScore>>;

    /// A unique identifier for this reranker model.
    fn id(&self) -> &str;

    /// Human-friendly reranker model name.
    fn model_name(&self) -> &str;

    /// Maximum supported token length for query+document pair input.
    fn max_length(&self) -> usize {
        512
    }

    /// Whether this reranker is loaded and ready for inference.
    fn is_available(&self) -> bool {
        true
    }
}

// ─── Synchronous Reranker Bridge ────────────────────────────────────────────

/// Synchronous reranking interface for host projects that call rerankers from
/// non-async contexts.
///
/// Implement this trait for rerankers whose `rerank` operations are inherently
/// synchronous (e.g., blocking ONNX inference). The companion
/// [`SyncRerankerAdapter`] wraps any `SyncRerank` implementor into a full
/// async [`Reranker`], suitable for use anywhere frankensearch expects one.
pub trait SyncRerank: Send + Sync {
    /// Synchronously rerank documents against a query.
    ///
    /// Returns documents sorted by descending cross-encoder score.
    ///
    /// # Errors
    ///
    /// Returns [`SearchError`] when reranking fails (for example model load,
    /// inference, or input validation failures).
    fn rerank_sync(
        &self,
        query: &str,
        documents: &[RerankDocument],
    ) -> SearchResult<Vec<RerankScore>>;

    /// A unique identifier for this reranker model.
    fn id(&self) -> &str;

    /// Human-friendly reranker model name.
    fn model_name(&self) -> &str;

    /// Maximum supported token length for query+document pair input.
    fn max_length(&self) -> usize {
        512
    }

    /// Whether this reranker is loaded and ready for inference.
    fn is_available(&self) -> bool {
        true
    }
}

/// Adapts a [`SyncRerank`] implementor into a full async [`Reranker`].
///
/// The sync `rerank_sync()` call is wrapped in `Box::pin(async move { ... })`,
/// which is acceptable for blocking ONNX inference when called from a
/// `spawn_blocking` context. Cancellation is checked before inference and after
/// success or failure; already-running synchronous work is not preempted.
pub struct SyncRerankerAdapter<T: SyncRerank>(pub T);

impl<T: SyncRerank + 'static> Reranker for SyncRerankerAdapter<T> {
    fn rerank<'a>(
        &'a self,
        cx: &'a Cx,
        query: &'a str,
        documents: &'a [RerankDocument],
    ) -> SearchFuture<'a, Vec<RerankScore>> {
        Box::pin(async move {
            embedding_checkpoint(cx, "sync_rerank.rerank")?;
            let outcome = self.0.rerank_sync(query, documents);
            embedding_checkpoint(cx, "sync_rerank.rerank")?;
            let mut scores = outcome?;
            scores.sort_by(|lhs, rhs| {
                rhs.score
                    .total_cmp(&lhs.score)
                    .then_with(|| lhs.original_rank.cmp(&rhs.original_rank))
                    .then_with(|| lhs.doc_id.cmp(&rhs.doc_id))
            });
            embedding_checkpoint(cx, "sync_rerank.rerank")?;
            Ok(scores)
        })
    }

    fn id(&self) -> &str {
        self.0.id()
    }

    fn model_name(&self) -> &str {
        self.0.model_name()
    }

    fn max_length(&self) -> usize {
        self.0.max_length()
    }

    fn is_available(&self) -> bool {
        self.0.is_available()
    }
}

// ─── Lexical Search Trait (REMOVED — bd-8nqz.1) ─────────────────────────────
//
// `LexicalSearch` combined search, metadata hydration, indexing and commit in
// one trait. That forced read-only consumers and `TwoTierSearcher` to hold a
// writer-capable backend, and it let hydration read a newer snapshot than the
// one that scored a candidate batch. It is replaced by `LexicalRead` and
// `LexicalWrite` below; every backend implements them directly, with no
// compatibility shim.

// ─── Split lexical traits (bd-8nqz.1) ───────────────────────────────────────
//
// The retired combined trait mixed read and write concerns, which forced
// read-only consumers to hold writer-capable backends and let hydration read a
// newer snapshot than the one that scored a candidate batch. This is the
// replacement contract: [`LexicalRead`] for search plus generation-pinned
// hydration, [`LexicalWrite`] for mutation.

/// Opaque, backend-owned pin of the immutable snapshot that scored a
/// candidate batch (bd-8nqz.1).
///
/// A backend stores whatever it needs — typically an `Arc` of its published
/// search snapshot — and downcasts it back during hydration, so hydrated
/// metadata always comes from the exact generation that produced the scores.
/// Callers cannot forge or relabel a context: the payload is opaque, the
/// backend tag is read-only, and a context only originates from a backend's
/// own [`LexicalRead::search_candidates`].
pub struct LexicalHydrationContext {
    backend: &'static str,
    inner: Box<dyn Any + Send + Sync>,
}

impl LexicalHydrationContext {
    /// Wrap a backend-owned snapshot pin.
    #[must_use]
    pub fn new(backend: &'static str, inner: Box<dyn Any + Send + Sync>) -> Self {
        Self { backend, inner }
    }

    /// Stable tag of the backend that produced this context.
    #[must_use]
    pub const fn backend(&self) -> &'static str {
        self.backend
    }

    /// Downcast the opaque payload back to the backend's snapshot type.
    ///
    /// Returns `None` for a foreign context (wrong backend or wrong payload
    /// type) — backends must treat that as a typed error, never a silent
    /// no-op, so cross-engine mixing cannot pass unnoticed.
    #[must_use]
    pub fn downcast_ref<T: 'static>(&self) -> Option<&T> {
        self.inner.downcast_ref::<T>()
    }
}

impl fmt::Debug for LexicalHydrationContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LexicalHydrationContext")
            .field("backend", &self.backend)
            .finish_non_exhaustive()
    }
}

/// Typed result of a fusion-candidate search: scored candidates plus the
/// snapshot pin required to hydrate them from the exact immutable generation
/// that scored them (bd-8nqz.1).
#[derive(Debug)]
pub struct LexicalCandidateBatch {
    results: Vec<ScoredResult>,
    context: Option<LexicalHydrationContext>,
}

impl LexicalCandidateBatch {
    /// Batch whose results already carry full metadata (no hydration needed).
    #[must_use]
    pub const fn eager(results: Vec<ScoredResult>) -> Self {
        Self {
            results,
            context: None,
        }
    }

    /// Batch with deferred metadata, pinned to the scoring snapshot.
    #[must_use]
    pub const fn deferred(results: Vec<ScoredResult>, context: LexicalHydrationContext) -> Self {
        Self {
            results,
            context: Some(context),
        }
    }

    /// Scored candidates in backend rank order.
    #[must_use]
    pub fn results(&self) -> &[ScoredResult] {
        &self.results
    }

    /// Snapshot pin for hydration; `None` when the batch is eager.
    #[must_use]
    pub const fn context(&self) -> Option<&LexicalHydrationContext> {
        self.context.as_ref()
    }

    /// Whether metadata hydration is required for final winners.
    #[must_use]
    pub const fn is_deferred(&self) -> bool {
        self.context.is_some()
    }

    /// Decompose into candidates and the hydration pin.
    #[must_use]
    pub fn into_parts(self) -> (Vec<ScoredResult>, Option<LexicalHydrationContext>) {
        (self.results, self.context)
    }
}

/// Read-only lexical search surface (bd-8nqz.1).
///
/// Search consumers (`TwoTierSearcher`, the sync searcher, `open_hybrid`
/// callers) depend on this trait alone, so a read-only reader never needs a
/// writer-capable backend or a writer lease.
pub trait LexicalRead: Send + Sync {
    /// The text a search consumer hands to [`Self::search`] or
    /// [`Self::search_candidates`] for a free-text user query.
    ///
    /// Code identifiers and URLs contain colons (`HashMap::new`,
    /// `https://x`) that a field-aware parser reads as `field:value` and
    /// drops when no such field exists. A backend whose parser does that
    /// escapes every colon that does not end one of its own field names.
    /// Consumers apply this once to user text; `search` keeps the parser's raw
    /// syntax. The default returns the query unchanged.
    fn query_text<'q>(&self, query: &'q str) -> Cow<'q, str> {
        Cow::Borrowed(query)
    }

    /// Backend query syntax that enumerates the complete lexical corpus.
    ///
    /// Exclusion-only searches issue this directly and reuse it for each
    /// candidate refill. This is a grammar token (`*` by default, empty for
    /// CASS), independent of the publication. Forward the underlying reader's
    /// token when wrapping a reader, without escaping it as user input.
    fn match_all_query(&self) -> &'static str {
        "*"
    }

    /// Retain one lexical publication for a complete filtered search.
    ///
    /// Candidate refills, winner hydration and selected-document metadata
    /// lookups through the returned reader must observe the same publication,
    /// including between progressive phases. The reader has no mutation or
    /// refresh capability. `None` preserves a backend's existing per-call
    /// contract when it cannot supply a retained reader.
    ///
    /// # Errors
    /// Returns snapshot-admission or cancellation failures before retrieval.
    fn pin_search<'a>(&'a self, _cx: &'a Cx) -> SearchFuture<'a, Option<Arc<dyn LexicalRead>>> {
        Box::pin(async { Ok(None) })
    }

    /// Read metadata for selected document IDs, including semantic-only hits.
    ///
    /// Results follow the input order, including repeated IDs. Missing
    /// documents and genuinely absent metadata produce `None`; an unreadable
    /// document or malformed stored metadata must return an error instead.
    /// A backend supplying metadata must bind it to the publication used by
    /// its candidate searches, normally through [`Self::pin_search`].
    ///
    /// The default reports unknown metadata. Unlike winner hydration, this
    /// operation does not require a lexical match or fabricate a lexical score.
    /// Filters receive each unknown value unchanged so their own missing-value
    /// policy remains authoritative.
    ///
    /// # Errors
    /// Returns selected-document hydration or cancellation failures. A caller
    /// must not treat these failures as permissive missing metadata.
    fn metadata_for_documents<'a>(
        &'a self,
        _cx: &'a Cx,
        document_ids: &'a [&str],
    ) -> SearchFuture<'a, Vec<Option<Arc<serde_json::Value>>>> {
        Box::pin(async move { Ok(vec![None; document_ids.len()]) })
    }

    /// Search for documents matching the query, returning up to `limit`
    /// results sorted by BM25 relevance, with full metadata attached.
    ///
    /// # Errors
    ///
    /// Returns `SearchError` if the query cannot be parsed or the backend
    /// fails.
    fn search<'a>(
        &'a self,
        cx: &'a Cx,
        query: &'a str,
        limit: usize,
    ) -> SearchFuture<'a, Vec<ScoredResult>>;

    /// Search for fusion candidates as a typed batch pinned to the scoring
    /// snapshot.
    ///
    /// The default preserves full-metadata results as an eager batch.
    /// Backends with a cheaper deferred-metadata path override this and
    /// return [`LexicalCandidateBatch::deferred`] with their snapshot pin.
    ///
    /// # Errors
    ///
    /// Returns `SearchError` under the same conditions as [`Self::search`].
    fn search_candidates<'a>(
        &'a self,
        cx: &'a Cx,
        query: &'a str,
        limit: usize,
    ) -> SearchFuture<'a, LexicalCandidateBatch> {
        Box::pin(async move {
            Ok(LexicalCandidateBatch::eager(
                self.search(cx, query, limit).await?,
            ))
        })
    }

    /// Restore metadata for final winners produced from a deferred candidate
    /// batch, reading from the pinned scoring snapshot — never from a newer
    /// generation.
    ///
    /// Implementations must ignore results without a lexical score (those
    /// did not survive from the lexical candidate pool) and must reject a
    /// foreign context with a typed error.
    ///
    /// # The default fails closed on any context
    ///
    /// A backend that does not override this method also does not override
    /// [`Self::search_candidates`], so it only ever issues *eager* batches,
    /// whose metadata was attached by the scoring search itself and whose
    /// context is therefore `None`. Such a backend can never legitimately be
    /// handed a context — so receiving one means a caller mixed a batch from
    /// another engine or generation into this reader, which is precisely what
    /// the hydration capability exists to prevent.
    ///
    /// This used to be `let _ = context; Ok(())`, which accepted *any*
    /// context — including another engine's snapshot pin — and returned
    /// success. The observable damage was silent: deferred winners came back
    /// with no metadata restored and no error raised, so a cross-engine mix
    /// degraded to missing fields rather than failing. Quill already rejected
    /// a foreign pin with a typed error; every eager-batch backend (Tantivy,
    /// FTS5, the shadow adapter) inherited the permissive default and did not.
    ///
    /// # Errors
    ///
    /// Returns `SearchError` if winner metadata cannot be materialized, or if
    /// a context is supplied to a backend that issues only eager batches.
    fn hydrate_candidates<'a>(
        &'a self,
        _cx: &'a Cx,
        context: Option<&'a LexicalHydrationContext>,
        _results: &'a mut [ScoredResult],
    ) -> SearchFuture<'a, ()> {
        let foreign_backend = context.map(LexicalHydrationContext::backend);
        Box::pin(async move {
            foreign_backend.map_or(Ok(()), |backend| {
                Err(SearchError::SubsystemError {
                    subsystem: "lexical.hydration",
                    source: format!(
                        "hydration context from backend {backend:?} was supplied to a backend \
                         that issues only eager candidate batches; refusing cross-engine or \
                         cross-generation hydration"
                    )
                    .into(),
                })
            })
        })
    }

    /// Number of documents currently searchable.
    ///
    /// # Errors
    ///
    /// Returns `SearchError` when the backend cannot establish an authoritative
    /// count for its current readable generation.
    fn doc_count(&self) -> SearchResult<usize>;
}

/// Mutation/indexing surface of a lexical backend (bd-8nqz.1).
pub trait LexicalWrite: Send + Sync {
    /// Index a single document for full-text search.
    ///
    /// # Errors
    ///
    /// Returns `SearchError` if the document cannot be indexed.
    fn index_document<'a>(&'a self, cx: &'a Cx, doc: &'a IndexableDocument)
    -> SearchFuture<'a, ()>;

    /// Index a batch of documents.
    ///
    /// # Errors
    ///
    /// Returns `SearchError` if any document cannot be indexed.
    fn index_documents<'a>(
        &'a self,
        cx: &'a Cx,
        docs: &'a [IndexableDocument],
    ) -> SearchFuture<'a, ()> {
        Box::pin(async move {
            for doc in docs {
                self.index_document(cx, doc).await?;
            }
            Ok(())
        })
    }

    /// Commit any pending writes to the index.
    ///
    /// # Errors
    ///
    /// Returns `SearchError` if the commit fails (e.g., I/O error).
    fn commit<'a>(&'a self, cx: &'a Cx) -> SearchFuture<'a, ()>;
}

// ─── Metrics Exporter Trait ─────────────────────────────────────────────────

/// Trait for exporting search/index/embed telemetry to external consumers.
///
/// Implementations must be non-blocking and fast, because callbacks are invoked
/// directly from hot paths.
pub trait MetricsExporter: fmt::Debug + Send + Sync {
    /// Called when a search result is reported to the metrics exporter.
    ///
    /// Both searchers report Initial followed by a successful Refined result
    /// when refinement runs. Each payload carries the retrieval evidence
    /// available for that result. The synchronous iterator reports a retrieval
    /// only when the caller advances it to that phase.
    fn on_search_completed(&self, metrics: &SearchMetrics);

    /// Called when an embedding operation completes.
    fn on_embedding_completed(&self, metrics: &EmbeddingMetrics);

    /// Called when index state changes after an update/commit.
    fn on_index_updated(&self, metrics: &IndexMetrics);

    /// Called when a search pipeline error is observed.
    ///
    /// The original error may contain private queries, paths, or provider
    /// credentials. Publish [`SearchError::diagnostic_code`] for telemetry;
    /// formatting the error or its source chain can expose those details.
    fn on_error(&self, error: &SearchError);
}

/// Shared handle for dynamic telemetry exporters.
pub type SharedMetricsExporter = Arc<dyn MetricsExporter>;

/// No-op exporter used when no telemetry sink is attached.
///
/// This is intentionally empty so callers can cheaply opt out of telemetry.
#[derive(Debug, Default, Clone, Copy)]
pub struct NoOpMetricsExporter;

impl MetricsExporter for NoOpMetricsExporter {
    fn on_search_completed(&self, _: &SearchMetrics) {}

    fn on_embedding_completed(&self, _: &EmbeddingMetrics) {}

    fn on_index_updated(&self, _: &IndexMetrics) {}

    fn on_error(&self, _: &SearchError) {}
}

#[cfg(test)]
mod tests {
    use asupersync::test_utils::run_test_with_cx;

    use super::*;

    struct BoundSyncEmbedder {
        identity: EmbeddingIdentityBundleV1,
        output_dimension: usize,
    }

    impl SyncEmbed for BoundSyncEmbedder {
        fn embed_sync(&self, _text: &str) -> SearchResult<Vec<f32>> {
            Ok(vec![1.0; self.output_dimension])
        }

        fn identity(&self) -> SearchResult<&EmbeddingIdentityBundleV1> {
            Ok(&self.identity)
        }

        fn dimension(&self) -> usize {
            self.output_dimension
        }

        fn id(&self) -> &'static str {
            "bound-sync-fixture"
        }

        fn is_semantic(&self) -> bool {
            false
        }

        fn category(&self) -> ModelCategory {
            ModelCategory::HashEmbedder
        }
    }

    struct UnsortedSyncReranker;

    impl SyncRerank for UnsortedSyncReranker {
        fn rerank_sync(
            &self,
            _query: &str,
            _documents: &[RerankDocument],
        ) -> SearchResult<Vec<RerankScore>> {
            Ok(vec![
                RerankScore {
                    doc_id: "doc-a".into(),
                    score: 0.8,
                    original_rank: 2,
                    raw_logit: None,
                },
                RerankScore {
                    doc_id: "doc-b".into(),
                    score: 0.8,
                    original_rank: 1,
                    raw_logit: None,
                },
                RerankScore {
                    doc_id: "doc-c".into(),
                    score: 0.3,
                    original_rank: 0,
                    raw_logit: None,
                },
            ])
        }

        fn id(&self) -> &'static str {
            "unsorted-sync-reranker"
        }

        fn model_name(&self) -> &'static str {
            "Unsorted Sync Reranker"
        }
    }

    struct UnboundSyncEmbedder;

    impl SyncEmbed for UnboundSyncEmbedder {
        fn embed_sync(&self, _text: &str) -> SearchResult<Vec<f32>> {
            Ok(vec![0.0])
        }

        fn dimension(&self) -> usize {
            1
        }

        fn id(&self) -> &'static str {
            "legacy\nforged-log-line"
        }

        fn is_semantic(&self) -> bool {
            false
        }

        fn category(&self) -> ModelCategory {
            ModelCategory::HashEmbedder
        }
    }

    #[test]
    fn model_category_display() {
        assert_eq!(ModelCategory::HashEmbedder.to_string(), "hash_embedder");
        assert_eq!(ModelCategory::StaticEmbedder.to_string(), "static_embedder");
        assert_eq!(
            ModelCategory::TransformerEmbedder.to_string(),
            "transformer_embedder"
        );
    }

    #[test]
    fn model_category_serialization() {
        let json = serde_json::to_string(&ModelCategory::StaticEmbedder).unwrap();
        let decoded: ModelCategory = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, ModelCategory::StaticEmbedder);
    }

    #[test]
    fn model_category_equality() {
        assert_eq!(ModelCategory::HashEmbedder, ModelCategory::HashEmbedder);
        assert_ne!(ModelCategory::HashEmbedder, ModelCategory::StaticEmbedder);
        assert_ne!(
            ModelCategory::StaticEmbedder,
            ModelCategory::TransformerEmbedder
        );
    }

    #[test]
    fn model_category_default_tier() {
        assert_eq!(ModelCategory::HashEmbedder.default_tier(), ModelTier::Fast);
        assert_eq!(
            ModelCategory::StaticEmbedder.default_tier(),
            ModelTier::Fast
        );
        assert_eq!(
            ModelCategory::TransformerEmbedder.default_tier(),
            ModelTier::Quality
        );
    }

    #[test]
    fn model_tier_display() {
        assert_eq!(ModelTier::Fast.to_string(), "fast");
        assert_eq!(ModelTier::Quality.to_string(), "quality");
    }

    #[test]
    fn model_info_roundtrip() {
        let info = ModelInfo {
            id: "potion-multilingual-128M".to_owned(),
            name: "Potion 128M".to_owned(),
            dimension: 256,
            category: ModelCategory::StaticEmbedder,
            tier: ModelTier::Fast,
            is_semantic: true,
            supports_mrl: false,
            huggingface_id: Some("minishlab/potion-multilingual-128M".to_owned()),
            size_bytes: Some(128_000_000),
            license: Some("apache-2.0".to_owned()),
        };

        let json = serde_json::to_string(&info).unwrap();
        let decoded: ModelInfo = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, info);
    }

    #[test]
    fn rerank_document_construction() {
        let doc = RerankDocument {
            doc_id: "doc-1".into(),
            text: "Some content".into(),
        };
        assert_eq!(doc.doc_id, "doc-1");
        assert_eq!(doc.text, "Some content");
    }

    #[test]
    fn rerank_score_serialization() {
        let score = RerankScore {
            doc_id: "doc-1".into(),
            score: 0.92,
            original_rank: 3,
            raw_logit: None,
        };

        let json = serde_json::to_string(&score).unwrap();
        let decoded: RerankScore = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded.doc_id, "doc-1");
        assert!((decoded.score - 0.92).abs() < 1e-6);
        assert_eq!(decoded.original_rank, 3);
    }

    // Compile-time checks for trait object safety
    #[test]
    fn embedder_trait_is_object_safe() {
        fn _takes_dyn_embedder(_: &dyn Embedder) {}
    }

    #[test]
    fn sync_bound_outputs_carry_identity_and_fail_on_shape_drift() {
        let embedder = BoundSyncEmbedder {
            identity: EmbeddingIdentityBundleV1::explicit_test_model("bound-sync-fixture", 3),
            output_dimension: 3,
        };
        let bound = embedder.embed_bound_sync("text").unwrap();
        assert_eq!(bound.values, vec![1.0; 3]);
        assert_eq!(bound.identity, embedder.identity);
        assert_eq!(
            embedder.embed_batch_bound_sync(&["a", "b"]).unwrap().len(),
            2
        );

        let drifted = BoundSyncEmbedder {
            identity: EmbeddingIdentityBundleV1::explicit_test_model("bound-sync-fixture", 2),
            output_dimension: 3,
        };
        assert!(drifted.embed_bound_sync("text").is_err());
    }

    #[test]
    fn missing_identity_diagnostic_redacts_untrusted_embedder_id() {
        let error = UnboundSyncEmbedder.identity().unwrap_err();
        assert!(error.to_string().contains("<redacted-embedder-id>"));
        assert!(!error.to_string().contains("forged-log-line"));
    }

    #[test]
    fn identity_bound_debug_redacts_vector_values() {
        let bound = IdentityBoundEmbedding {
            values: vec![12_345.5, -9_876.25],
            identity: EmbeddingIdentityBundleV1::explicit_test_model("debug-redaction", 2),
        };
        let debug = format!("{bound:?}");
        assert!(debug.contains("dimension"));
        assert!(debug.contains(&bound.identity.fingerprint()));
        assert!(!debug.contains("12345"));
        assert!(!debug.contains("9876"));
    }

    #[test]
    fn identity_bound_output_rejects_non_memory_f32_storage_claims() {
        let mut identity =
            EmbeddingIdentityBundleV1::explicit_test_model("bound-storage-fixture", 2);
        identity.storage.quantization = QuantizationFormat::F16;
        let bound = IdentityBoundEmbedding {
            values: vec![1.0, 2.0],
            identity,
        };
        assert!(bound.validate().is_err());

        let mut identity =
            EmbeddingIdentityBundleV1::explicit_test_model("bound-storage-fixture", 2);
        identity.storage.format = "fsvi-v2".to_owned();
        identity.storage.endianness = "little-endian".to_owned();
        let bound = IdentityBoundEmbedding {
            values: vec![1.0, 2.0],
            identity,
        };
        assert!(bound.validate().is_err());

        let mut identity =
            EmbeddingIdentityBundleV1::explicit_test_model("bound-storage-fixture", 2);
        identity.storage.endianness = "little-endian".to_owned();
        let bound = IdentityBoundEmbedding {
            values: vec![1.0, 2.0],
            identity,
        };
        assert!(bound.validate().is_err());
    }

    #[test]
    fn sync_embed_adapter_observes_cancel_before_blocking_work() {
        run_test_with_cx(|cx| async move {
            cx.cancel_fast(asupersync::CancelKind::User);
            let adapter = SyncEmbedderAdapter(BoundSyncEmbedder {
                identity: EmbeddingIdentityBundleV1::explicit_test_model("cancel-sync-fixture", 3),
                output_dimension: 3,
            });
            let error = adapter
                .embed(&cx, "text")
                .await
                .expect_err("cancelled sync adapter must fail closed");
            match error {
                SearchError::Cancelled { phase, .. } => {
                    assert_eq!(phase, "sync_embed.embed");
                }
                other => panic!("expected Cancelled, got {other:?}"),
            }
        });
    }

    #[test]
    fn async_bound_outputs_carry_forwarded_identity() {
        run_test_with_cx(|cx| async move {
            let identity = EmbeddingIdentityBundleV1::explicit_test_model("bound-async-fixture", 3);
            let adapter = SyncEmbedderAdapter(BoundSyncEmbedder {
                identity: identity.clone(),
                output_dimension: 3,
            });
            let bound = adapter.embed_bound(&cx, "text").await.unwrap();
            assert_eq!(bound.values, vec![1.0; 3]);
            assert_eq!(bound.identity, identity);
            assert_eq!(
                adapter
                    .embed_batch_bound(&cx, &["a", "b"])
                    .await
                    .unwrap()
                    .len(),
                2
            );
        });
    }

    #[test]
    fn reranker_trait_is_object_safe() {
        fn _takes_dyn_reranker(_: &dyn Reranker) {}
    }

    #[test]
    fn split_lexical_traits_are_object_safe() {
        // Both halves must stay object-safe: `ShadowLexical` holds them as
        // `Arc<dyn _>`, and a read-only consumer must be able to take
        // `&dyn LexicalRead` without dragging in a mutation surface.
        fn _takes_dyn_read(_: &dyn LexicalRead) {}
        fn _takes_dyn_write(_: &dyn LexicalWrite) {}
    }

    #[test]
    fn metrics_exporter_trait_is_object_safe() {
        fn _takes_dyn_metrics_exporter(_: &dyn MetricsExporter) {}
    }

    #[test]
    fn sync_reranker_adapter_sorts_descending_for_trait_contract() {
        run_test_with_cx(|cx| async move {
            let adapter = SyncRerankerAdapter(UnsortedSyncReranker);
            let docs = vec![
                RerankDocument {
                    doc_id: "doc-a".into(),
                    text: "alpha".to_owned(),
                },
                RerankDocument {
                    doc_id: "doc-b".into(),
                    text: "beta".to_owned(),
                },
                RerankDocument {
                    doc_id: "doc-c".into(),
                    text: "gamma".to_owned(),
                },
            ];
            let scores = adapter
                .rerank(&cx, "query", &docs)
                .await
                .expect("adapter rerank should succeed");
            let ids = scores
                .iter()
                .map(|score| score.doc_id.as_str())
                .collect::<Vec<_>>();
            assert_eq!(ids, vec!["doc-b", "doc-a", "doc-c"]);
        });
    }

    #[test]
    fn noop_metrics_exporter_callbacks_are_noops() {
        let exporter = NoOpMetricsExporter;

        let search_metrics = SearchMetrics {
            mode: crate::types::SearchMode::Hybrid,
            query_class: None,
            total_latency_ms: 10.0,
            phase1_latency_ms: Some(4.0),
            phase2_latency_ms: Some(6.0),
            result_count: 8,
            lexical_candidates: 30,
            semantic_candidates: 25,
            hash_control_candidates: 0,
            refined: true,
            coverage: None,
        };
        let embedding_metrics = EmbeddingMetrics {
            embedder_id: "fnv-hash-384".into(),
            batch_size: 1,
            duration_ms: 0.07,
            dimension: 384,
            is_semantic: false,
        };
        let index_metrics = IndexMetrics {
            doc_count: 100,
            index_size_bytes: 4096,
            updated_docs: 1,
            staleness_detected: false,
        };

        exporter.on_search_completed(&search_metrics);
        exporter.on_embedding_completed(&embedding_metrics);
        exporter.on_index_updated(&index_metrics);
        exporter.on_error(&SearchError::SearchTimeout {
            elapsed_ms: 11,
            budget_ms: 10,
        });
    }

    // ─── Utility function tests ─────────────────────────────────────────

    #[test]
    fn l2_normalize_produces_unit_vector() {
        let v = vec![3.0, 4.0];
        let normalized = l2_normalize(&v);
        let norm: f32 = normalized.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-6);
    }

    #[test]
    fn l2_normalize_zero_vector() {
        let v = vec![0.0, 0.0, 0.0];
        let normalized = l2_normalize(&v);
        assert!(normalized.iter().all(|&x| x == 0.0));
    }

    #[test]
    fn l2_normalize_in_place_matches_allocating() {
        // The in-place variant must be bit-identical to the allocating one for
        // every input, including zero / near-zero / non-finite norm cases.
        let cases: &[Vec<f32>] = &[
            vec![],
            vec![0.0, 0.0, 0.0],
            vec![3.0, 4.0],
            vec![1.0, 2.0, 3.0, 4.0, 5.0],
            vec![-1.5, 0.25, 1e-3, 7.0, -7.0],
            vec![1e-30, 1e-30],       // near-zero norm → zero vector
            vec![f32::MAX, f32::MAX], // non-finite norm_sq → zero vector
        ];
        for v in cases {
            let allocating = l2_normalize(v);
            let mut in_place = v.clone();
            l2_normalize_in_place(&mut in_place);
            assert_eq!(in_place, allocating, "input={v:?}");
        }
    }

    #[test]
    fn cosine_similarity_identical() {
        let v = vec![1.0, 2.0, 3.0];
        let sim = cosine_similarity(&v, &v);
        assert!((sim - 1.0).abs() < 1e-6);
    }

    #[test]
    fn cosine_similarity_orthogonal() {
        let a = vec![1.0, 0.0];
        let b = vec![0.0, 1.0];
        assert!(cosine_similarity(&a, &b).abs() < 1e-6);
    }

    #[test]
    fn cosine_similarity_zero_vector() {
        let a = vec![1.0, 2.0];
        let b = vec![0.0, 0.0];
        assert!(cosine_similarity(&a, &b).abs() < f32::EPSILON);
    }

    #[test]
    fn truncate_embedding_reduces_dim() {
        let v = vec![1.0, 2.0, 3.0, 4.0];
        let t = truncate_embedding(&v, 2);
        assert_eq!(t.len(), 2);
        let norm: f32 = t.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-6);
    }

    #[test]
    fn truncate_embedding_noop_when_larger() {
        let v = vec![1.0, 2.0];
        assert_eq!(truncate_embedding(&v, 10), v);
    }

    #[test]
    fn model_category_default_semantic_flag() {
        assert!(!ModelCategory::HashEmbedder.default_semantic_flag());
        assert!(ModelCategory::StaticEmbedder.default_semantic_flag());
        assert!(ModelCategory::TransformerEmbedder.default_semantic_flag());
    }

    /// Stand-in for the eager-batch backends — Tantivy, FTS5, the shadow
    /// adapter — which implement `LexicalRead` without overriding
    /// `search_candidates` or `hydrate_candidates`.
    struct EagerOnlyLexical;

    fn lexical_hit(id: &str, metadata: Option<serde_json::Value>) -> ScoredResult {
        ScoredResult {
            doc_id: compact_str::CompactString::from(id),
            score: 1.0,
            source: crate::types::ScoreSource::Lexical,
            index: None,
            fast_score: None,
            quality_score: None,
            lexical_score: Some(1.0),
            rerank_score: None,
            explanation: None,
            metadata: metadata.map(std::sync::Arc::new),
        }
    }

    impl LexicalRead for EagerOnlyLexical {
        fn search<'a>(
            &'a self,
            _cx: &'a Cx,
            _query: &'a str,
            _limit: usize,
        ) -> SearchFuture<'a, Vec<ScoredResult>> {
            Box::pin(async {
                // An eager backend attaches metadata during the scoring search
                // itself, so there is nothing left to hydrate afterwards.
                Ok(vec![lexical_hit(
                    "doc-a",
                    Some(serde_json::json!({"rev": "v1"})),
                )])
            })
        }

        fn doc_count(&self) -> SearchResult<usize> {
            Ok(1)
        }
    }

    #[test]
    fn default_match_all_query_is_a_stable_grammar_token() {
        let token: &'static str = {
            let reader: Box<dyn LexicalRead> = Box::new(EagerOnlyLexical);
            reader.match_all_query()
        };
        assert_eq!(token, "*");
    }

    /// An eager batch carries its metadata and needs no context.
    ///
    /// This is the positive half: the default hydration path must stay a
    /// no-op for the shape it actually serves, or making it fail closed would
    /// break every eager backend.
    #[test]
    fn eager_candidates_hydrate_without_a_context() {
        run_test_with_cx(|cx| async move {
            let backend = EagerOnlyLexical;
            let batch = backend
                .search_candidates(&cx, "alpha", 10)
                .await
                .expect("eager candidates");
            assert!(
                !batch.is_deferred(),
                "a backend that does not override search_candidates issues eager batches"
            );
            let (mut winners, context) = batch.into_parts();
            assert!(context.is_none(), "an eager batch carries no snapshot pin");
            assert!(
                winners[0].metadata.is_some(),
                "eager metadata is attached by the scoring search, so it is already \
                 from the scoring generation"
            );
            backend
                .hydrate_candidates(&cx, context.as_ref(), &mut winners)
                .await
                .expect("hydrating an eager batch is a no-op, not an error");
        });
    }

    /// A foreign context must fail closed rather than silently succeed.
    ///
    /// The negative half, and the one that was broken: the default used to be
    /// `let _ = context; Ok(())`, so mixing another engine's snapshot pin into
    /// an eager-batch backend returned success and left deferred winners with
    /// no metadata restored. `bd-8nqz.1` requires that callers cannot mix a
    /// hydration capability across engines or generations.
    #[test]
    fn a_foreign_hydration_context_is_rejected_with_a_typed_error() {
        run_test_with_cx(|cx| async move {
            let backend = EagerOnlyLexical;
            // A pin minted by some other engine, exactly as a mixing caller
            // would present it.
            let foreign = LexicalHydrationContext::new("quill", Box::new(7_u64));
            let mut winners = vec![lexical_hit("doc-a", None)];

            let error = backend
                .hydrate_candidates(&cx, Some(&foreign), &mut winners)
                .await
                .expect_err("a backend that issues no context must refuse to receive one");
            match error {
                SearchError::SubsystemError { subsystem, source } => {
                    assert_eq!(subsystem, "lexical.hydration");
                    let message = source.to_string();
                    assert!(
                        message.contains("quill"),
                        "the rejection must name the foreign backend: {message}"
                    );
                }
                other => panic!("expected a typed subsystem error, got {other:?}"),
            }
        });
    }

    struct BatchContractSyncEmbedder {
        identity: EmbeddingIdentityBundleV1,
        output_dimension: usize,
        outputs: Vec<Vec<f32>>,
        calls: std::sync::atomic::AtomicUsize,
    }

    impl BatchContractSyncEmbedder {
        fn new(outputs: Vec<Vec<f32>>) -> Self {
            Self {
                identity: EmbeddingIdentityBundleV1::explicit_test_model("batch-contract", 3),
                output_dimension: 3,
                outputs,
                calls: std::sync::atomic::AtomicUsize::new(0),
            }
        }

        fn call_count(&self) -> usize {
            self.calls.load(std::sync::atomic::Ordering::Relaxed)
        }
    }

    impl SyncEmbed for BatchContractSyncEmbedder {
        fn embed_sync(&self, _text: &str) -> SearchResult<Vec<f32>> {
            self.calls
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Ok(self.outputs.first().cloned().unwrap_or_default())
        }

        fn embed_batch_sync(&self, _texts: &[&str]) -> SearchResult<Vec<Vec<f32>>> {
            self.calls
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Ok(self.outputs.clone())
        }

        fn identity(&self) -> SearchResult<&EmbeddingIdentityBundleV1> {
            Ok(&self.identity)
        }

        fn dimension(&self) -> usize {
            self.output_dimension
        }

        fn id(&self) -> &'static str {
            "batch-contract"
        }

        fn is_semantic(&self) -> bool {
            false
        }

        fn category(&self) -> ModelCategory {
            ModelCategory::HashEmbedder
        }
    }

    fn assert_contract_error(error: SearchError, expected_field: &str) {
        match error {
            SearchError::InvalidConfig { field, .. } => assert_eq!(field, expected_field),
            other => panic!("expected InvalidConfig, got {other:?}"),
        }
    }

    #[test]
    fn identity_bound_rejects_non_finite_values_without_repair_or_disclosure() {
        for bits in [
            0x7fc0_0000,
            0xffc0_0042,
            0x7f80_0001,
            0x7f80_0000,
            0xff80_0000,
        ] {
            let bound = IdentityBoundEmbedding {
                values: vec![12_345.5, f32::from_bits(bits), -9_876.25],
                identity: EmbeddingIdentityBundleV1::explicit_test_model("finite-contract", 3),
            };
            let error = bound
                .validate()
                .expect_err("non-finite output must fail closed");
            let message = error.to_string();
            assert!(message.contains("index 1"));
            assert!(!message.contains("12345"));
            assert!(!message.contains("9876"));
            assert_contract_error(error, "identity_bound_embedding.values");
            assert_eq!(bound.values[1].to_bits(), bits);
        }
    }

    #[test]
    fn sync_bound_batch_cardinality_is_exact_including_empty_inputs() {
        for input_count in 0..=4 {
            let inputs = vec!["input"; input_count];
            for output_count in 0..=5 {
                let embedder = BatchContractSyncEmbedder::new(vec![vec![1.0; 3]; output_count]);
                let result = embedder.embed_batch_bound_sync(&inputs);
                if input_count == output_count {
                    assert_eq!(result.unwrap().len(), input_count);
                } else {
                    assert_contract_error(result.unwrap_err(), "embedder.batch_length");
                }
                assert_eq!(embedder.call_count(), 1);
            }
        }
    }

    #[test]
    fn async_bound_batch_cardinality_is_exact_including_empty_inputs() {
        run_test_with_cx(|cx| async move {
            for input_count in 0..=4 {
                let inputs = vec!["input"; input_count];
                for output_count in 0..=5 {
                    let adapter = SyncEmbedderAdapter(BatchContractSyncEmbedder::new(vec![
                        vec![1.0; 3];
                        output_count
                    ]));
                    let result = adapter.embed_batch_bound(&cx, &inputs).await;
                    if input_count == output_count {
                        assert_eq!(result.unwrap().len(), input_count);
                    } else {
                        assert_contract_error(result.unwrap_err(), "embedder.batch_length");
                    }
                    assert_eq!(adapter.0.call_count(), 1);
                }
            }
        });
    }

    #[test]
    fn sync_bound_single_and_batch_reject_bad_shapes_and_non_finite_rows() {
        for output in [
            vec![],
            vec![1.0; 2],
            vec![1.0; 4],
            vec![1.0, f32::NAN, 0.0],
            vec![1.0, f32::INFINITY, 0.0],
            vec![1.0, f32::NEG_INFINITY, 0.0],
        ] {
            let single = BatchContractSyncEmbedder::new(vec![output.clone()]);
            assert_contract_error(
                single.embed_bound_sync("private-input").unwrap_err(),
                "identity_bound_embedding.values",
            );
            // A valid first row must not let an invalid later row escape as
            // a partially accepted batch.
            let batch = BatchContractSyncEmbedder::new(vec![vec![1.0; 3], output]);
            assert_contract_error(
                batch
                    .embed_batch_bound_sync(&["first", "second"])
                    .unwrap_err(),
                "identity_bound_embedding.values",
            );
        }
    }

    #[test]
    fn async_bound_single_and_batch_reject_bad_shapes_and_non_finite_rows() {
        run_test_with_cx(|cx| async move {
            for output in [
                vec![],
                vec![1.0; 2],
                vec![1.0; 4],
                vec![1.0, f32::NAN, 0.0],
                vec![1.0, f32::INFINITY, 0.0],
                vec![1.0, f32::NEG_INFINITY, 0.0],
            ] {
                let single =
                    SyncEmbedderAdapter(BatchContractSyncEmbedder::new(vec![output.clone()]));
                assert_contract_error(
                    single.embed_bound(&cx, "private-input").await.unwrap_err(),
                    "identity_bound_embedding.values",
                );
                let batch =
                    SyncEmbedderAdapter(BatchContractSyncEmbedder::new(vec![vec![1.0; 3], output]));
                assert_contract_error(
                    batch
                        .embed_batch_bound(&cx, &["first", "second"])
                        .await
                        .unwrap_err(),
                    "identity_bound_embedding.values",
                );
            }
        });
    }

    #[test]
    fn bound_identity_and_declared_dimension_are_admitted_before_inference() {
        run_test_with_cx(|cx| async move {
            for invalid_dimension in [false, true] {
                let mut embedder = BatchContractSyncEmbedder::new(vec![vec![1.0; 3]]);
                if invalid_dimension {
                    embedder.output_dimension = 4;
                } else {
                    embedder.identity.storage.format = "fsvi-v2".to_owned();
                }
                assert!(embedder.embed_bound_sync("input").is_err());
                assert!(embedder.embed_batch_bound_sync(&["input"]).is_err());
                assert!(embedder.embed_batch_bound_sync(&[]).is_err());
                assert_eq!(embedder.call_count(), 0);

                let adapter = SyncEmbedderAdapter(embedder);
                assert!(adapter.embed_bound(&cx, "input").await.is_err());
                assert!(adapter.embed_batch_bound(&cx, &["input"]).await.is_err());
                assert!(adapter.embed_batch_bound(&cx, &[]).await.is_err());
                assert_eq!(adapter.0.call_count(), 0);
            }
        });
    }

    fn assert_bound_rows_unchanged(
        rows: &[IdentityBoundEmbedding],
        expected: &BatchContractSyncEmbedder,
    ) {
        assert_eq!(rows.len(), expected.outputs.len());
        for (row, values) in rows.iter().zip(&expected.outputs) {
            row.validate().unwrap();
            assert_eq!(row.identity, expected.identity);
            let actual_bits: Vec<_> = row.values.iter().map(|value| value.to_bits()).collect();
            let expected_bits: Vec<_> = values.iter().map(|value| value.to_bits()).collect();
            assert_eq!(actual_bits, expected_bits);
        }
    }

    #[test]
    fn valid_bound_rows_preserve_order_identity_and_exact_float_bits() {
        run_test_with_cx(|cx| async move {
            let adapter = SyncEmbedderAdapter(BatchContractSyncEmbedder::new(vec![
                vec![0.0, -0.0, f32::from_bits(1)],
                vec![1.0, -7.25, f32::MAX],
            ]));
            let sync = adapter
                .0
                .embed_batch_bound_sync(&["first", "second"])
                .unwrap();
            assert_bound_rows_unchanged(&sync, &adapter.0);
            let asynchronous = adapter
                .embed_batch_bound(&cx, &["first", "second"])
                .await
                .unwrap();
            assert_bound_rows_unchanged(&asynchronous, &adapter.0);
            assert_eq!(adapter.0.call_count(), 2);
        });
    }

    #[test]
    fn cancelled_bound_calls_never_dispatch_inference() {
        run_test_with_cx(|cx| async move {
            let adapter = SyncEmbedderAdapter(BatchContractSyncEmbedder::new(vec![vec![1.0; 3]]));
            cx.cancel_fast(asupersync::CancelKind::User);
            assert!(matches!(
                adapter.embed_bound(&cx, "input").await,
                Err(SearchError::Cancelled { .. })
            ));
            assert!(matches!(
                adapter.embed_batch_bound(&cx, &["input"]).await,
                Err(SearchError::Cancelled { .. })
            ));
            assert!(matches!(
                adapter.embed_batch_bound(&cx, &[]).await,
                Err(SearchError::Cancelled { .. })
            ));
            assert_eq!(adapter.0.call_count(), 0);
        });
    }

    struct CancelDuringInference {
        identity: EmbeddingIdentityBundleV1,
        calls: std::sync::atomic::AtomicUsize,
    }

    impl CancelDuringInference {
        fn new() -> Self {
            Self {
                identity: EmbeddingIdentityBundleV1::explicit_test_model("cancel-during", 3),
                calls: std::sync::atomic::AtomicUsize::new(0),
            }
        }
    }

    impl Embedder for CancelDuringInference {
        fn embed<'a>(&'a self, cx: &'a Cx, _text: &'a str) -> SearchFuture<'a, Vec<f32>> {
            Box::pin(async move {
                self.calls
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                cx.cancel_fast(asupersync::CancelKind::User);
                // Deliberately return success after cancellation, modeling a
                // backend that checks only before its blocking inference.
                Ok(vec![1.0; 3])
            })
        }

        fn identity(&self) -> SearchResult<&EmbeddingIdentityBundleV1> {
            Ok(&self.identity)
        }

        fn dimension(&self) -> usize {
            3
        }

        fn id(&self) -> &'static str {
            "cancel-during"
        }

        fn model_name(&self) -> &'static str {
            "Cancellation fixture"
        }

        fn is_semantic(&self) -> bool {
            false
        }

        fn category(&self) -> ModelCategory {
            ModelCategory::HashEmbedder
        }
    }

    #[test]
    fn default_async_batch_stops_after_cancellation_in_first_input() {
        run_test_with_cx(|cx| async move {
            let embedder = CancelDuringInference::new();
            assert!(matches!(
                embedder
                    .embed_batch(&cx, &["first", "second", "third"])
                    .await,
                Err(SearchError::Cancelled { .. })
            ));
            assert_eq!(embedder.calls.load(std::sync::atomic::Ordering::Relaxed), 1);
        });
    }

    #[test]
    fn bound_single_discards_success_returned_after_cancellation() {
        run_test_with_cx(|cx| async move {
            let embedder = CancelDuringInference::new();
            assert!(matches!(
                embedder.embed_bound(&cx, "input").await,
                Err(SearchError::Cancelled { .. })
            ));
            assert_eq!(embedder.calls.load(std::sync::atomic::Ordering::Relaxed), 1);
        });
    }
}

#[cfg(test)]
mod rerank_response_contract_tests {
    use asupersync::test_utils::run_test_with_cx;

    use super::{RerankDocument, RerankScore, SearchError};

    fn inputs() -> Vec<RerankDocument> {
        ["private-input-alpha", "private-input-beta"]
            .into_iter()
            .map(|doc_id| RerankDocument {
                doc_id: doc_id.to_owned(),
                text: "private-input-text".to_owned(),
            })
            .collect()
    }

    fn scores(documents: &[RerankDocument]) -> Vec<RerankScore> {
        documents
            .iter()
            .enumerate()
            .map(|(original_rank, document)| RerankScore {
                doc_id: document.doc_id.clone(),
                score: 0.5,
                original_rank,
                raw_logit: Some(0.0),
            })
            .collect()
    }

    #[test]
    fn unordered_positional_permutations_allow_repeated_input_ids() {
        run_test_with_cx(|cx| async move {
            let mut documents = inputs();
            documents[1].doc_id = documents[0].doc_id.clone();
            let mut response = scores(&documents);
            response.reverse();
            response[0].score = -2.0;
            response[0].raw_logit = None;
            RerankScore::validate_response(&cx, &documents, &response).unwrap();
            assert_eq!(response[0].original_rank, 1);
            RerankScore::validate_response(&cx, &[], &[]).unwrap();
        });
    }

    #[test]
    fn malformed_responses_are_rejected_without_input_or_output_identifiers() {
        run_test_with_cx(|cx| async move {
            let documents = inputs();
            let valid = scores(&documents);
            let mut cases = vec![
                Vec::new(),
                vec![valid[0].clone()],
                vec![valid[0].clone(), valid[1].clone(), valid[1].clone()],
                vec![valid[0].clone(), valid[0].clone()],
            ];
            let mut wrong_rank = valid.clone();
            wrong_rank[1].original_rank = usize::MAX;
            cases.push(wrong_rank);
            let mut duplicate_id = valid.clone();
            duplicate_id[1].doc_id = duplicate_id[0].doc_id.clone();
            cases.push(duplicate_id);
            let mut wrong_id = valid.clone();
            wrong_id[1].doc_id = "private-response-id".to_owned();
            cases.push(wrong_id);
            for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let mut invalid_score = valid.clone();
                invalid_score[0].score = value;
                cases.push(invalid_score);
                let mut invalid_logit = valid.clone();
                invalid_logit[0].raw_logit = Some(value);
                cases.push(invalid_logit);
            }
            for response in cases {
                let error = RerankScore::validate_response(&cx, &documents, &response)
                    .expect_err("malformed response must fail admission");
                let diagnostic = error.to_string();
                assert!(matches!(error, SearchError::RerankFailed { .. }));
                for private in [
                    "private-input-alpha",
                    "private-input-beta",
                    "private-input-text",
                    "private-response-id",
                ] {
                    assert!(!diagnostic.contains(private));
                }
            }
        });
    }

    #[test]
    fn cancellation_precedes_empty_and_malformed_response_admission() {
        for empty_input in [false, true] {
            run_test_with_cx(move |cx| async move {
                let documents = if empty_input { Vec::new() } else { inputs() };
                cx.cancel_with(
                    asupersync::CancelKind::User,
                    Some("cancel before validation"),
                );
                let expected_reason = cx.cancel_reason().expect("cancel reason").to_string();
                assert!(matches!(
                    RerankScore::validate_response(&cx, &documents, &[]),
                    Err(SearchError::Cancelled { phase, reason })
                        if phase == "reranker_score_validation" && reason == expected_reason
                ));
            });
        }
    }
}
