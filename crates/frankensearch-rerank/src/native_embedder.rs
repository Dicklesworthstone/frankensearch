//! Pure-Rust transformer sentence-embedder (`all-MiniLM-L6-v2`, 384-dim) backed by
//! frankentorch — the embedding counterpart of [`crate::native::NativeReranker`] (no
//! ONNX / no `ort`).
//!
//! It reuses the reranker's validated, SIMD/int8-optimized BERT encoder verbatim
//! (the registered 6- or 12-layer topology, with the same kernels via
//! [`crate::native::Model::embed_forward`]); it differs only at the head —
//! **mean-pool over every token + L2-normalize** instead of the `[CLS]` pooler +
//! classifier — and in tokenization (one text, token-type ids all 0). Because there
//! is no ONNX Runtime, there is no AVX-static-init hazard: the int8 GEMM dispatches
//! NEON (aarch64 SDOT / NR=4 packing) or x86 SIMD at runtime.
//!
//! Enabled by `native` or `native-runtime`. The latter runs even the model
//! admission probe and matrix products on the calling thread. Async inference
//! uses the single admitted worker in the host's blocking pool.
//! `NativeEmbeddingModel::AllMiniLmL6V2F32` explicitly retains F32 Linear weights
//! for higher numerical fidelity. It has its own producer identity; it is not
//! substituted for the default int8 producer or an existing index's producer.

use std::path::Path;
use std::sync::{Arc, Mutex};

use asupersync::Cx;
use asupersync::runtime::blocking_pool::BlockingPoolHandle;
use asupersync::sync::{LockError, Mutex as AsyncMutex, OwnedMutexGuard};

use tokenizers::Tokenizer;

use frankensearch_core::error::{SearchError, SearchResult};
use frankensearch_core::generation::{EmbeddingIdentityBundleV1, QuantizationFormat};
use frankensearch_core::traits::{ModelCategory, SearchFuture, SyncEmbed};
use frankensearch_embed::model_manifest::{ModelArtifactManifestV1, ModelManifest};

use crate::native::{
    DEFAULT_MAX_LENGTH, LinearPrecision, Model, SAFETENSORS_FALLBACK, TOKENIZER_JSON, build_model,
    parse_weights,
};

const DEFAULT_MODEL_NAME: &str = "all-minilm-l6-v2";
const DEFAULT_EMBEDDER_ID: &str = "minilm-384-native";
const MULTILINGUAL_MODEL_NAME: &str = "paraphrase-multilingual-minilm-l12-v2";
const MULTILINGUAL_EMBEDDER_ID: &str = "paraphrase-multilingual-minilm-l12-v2-384-native";
const DIM: usize = 384;
const IDENTITY_DIMENSION: u32 = 384;
/// The English `MiniLM` truncates at 256 tokens (bd-7651e: about 2x faster
/// embedding on code than 512, no measured BEIR or code-set loss).
const ENGLISH_MAX_LENGTH: usize = 256;
const ENGLISH_SEQUENCE_POLICY: &str = "max-length=256;longest-first;no-padding";
const MULTILINGUAL_SEQUENCE_POLICY: &str = "max-length=512;longest-first;no-padding";
const IDENTITY_POOLING: &str = "mean-all-returned-tokens-including-specials-no-padding-v1";
const IDENTITY_OUTPUT_NORMALIZATION: &str = "l2-f32-if-norm-gt-zero-else-unchanged-v1";
/// Token budget per batched forward (mirrors the reranker's chunking) so each
/// forward's attention intermediates stay memory-bounded.
const MAX_BATCH_TOKENS: usize = 2048;

/// Manifest-registered pure-Rust sentence-embedding models.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NativeEmbeddingModel {
    /// English-centric `all-MiniLM-L6-v2` baseline with int8 linears.
    AllMiniLmL6V2,
    /// Explicit full-F32 English `MiniLM` producer; requires its own index identity.
    AllMiniLmL6V2F32,
    /// Opt-in XLM-R/SentencePiece multilingual `MiniLM` L12 model.
    ParaphraseMultilingualMiniLmL12V2,
}

impl NativeEmbeddingModel {
    const fn model_name(self) -> &'static str {
        match self {
            Self::AllMiniLmL6V2 | Self::AllMiniLmL6V2F32 => DEFAULT_MODEL_NAME,
            Self::ParaphraseMultilingualMiniLmL12V2 => MULTILINGUAL_MODEL_NAME,
        }
    }

    const fn embedder_id(self) -> &'static str {
        match self {
            Self::AllMiniLmL6V2 => DEFAULT_EMBEDDER_ID,
            Self::AllMiniLmL6V2F32 => "minilm-384-native-f32",
            Self::ParaphraseMultilingualMiniLmL12V2 => MULTILINGUAL_EMBEDDER_ID,
        }
    }

    const fn encoder_layers(self) -> usize {
        match self {
            Self::AllMiniLmL6V2 | Self::AllMiniLmL6V2F32 => 6,
            Self::ParaphraseMultilingualMiniLmL12V2 => 12,
        }
    }

    const fn linear_precision(self) -> LinearPrecision {
        match self {
            Self::AllMiniLmL6V2F32 => LinearPrecision::F32,
            Self::AllMiniLmL6V2 | Self::ParaphraseMultilingualMiniLmL12V2 => LinearPrecision::Int8,
        }
    }

    /// Token budget each text is truncated to, specials included.
    const fn max_length(self) -> usize {
        match self {
            Self::AllMiniLmL6V2 | Self::AllMiniLmL6V2F32 => ENGLISH_MAX_LENGTH,
            Self::ParaphraseMultilingualMiniLmL12V2 => DEFAULT_MAX_LENGTH,
        }
    }

    /// The registered sequence policy `max_length` implements.
    const fn sequence_policy(self) -> &'static str {
        match self {
            Self::AllMiniLmL6V2 | Self::AllMiniLmL6V2F32 => ENGLISH_SEQUENCE_POLICY,
            Self::ParaphraseMultilingualMiniLmL12V2 => MULTILINGUAL_SEQUENCE_POLICY,
        }
    }

    fn manifest(self) -> SearchResult<ModelArtifactManifestV1> {
        let manifest = match self {
            Self::AllMiniLmL6V2 => ModelArtifactManifestV1::minilm_native_frankentorch(),
            Self::AllMiniLmL6V2F32 => ModelArtifactManifestV1::minilm_native_frankentorch_f32(),
            Self::ParaphraseMultilingualMiniLmL12V2 => {
                ModelArtifactManifestV1::multilingual_minilm_native_frankentorch()
            }
        }?;
        // Keep the mathematical space and golden corpus. Bind the actual
        // execution policy before verification and freezing so cached
        // artifacts cannot confer the standard producer's identity.
        #[cfg(feature = "native-runtime")]
        let manifest = {
            let mut manifest = manifest;
            "frankensearch-runtime-minilm".clone_into(&mut manifest.execution.backend);
            "frankensearch-rerank-runtime-encoder-v1"
                .clone_into(&mut manifest.execution.implementation_revision);
            manifest.validate()?;
            manifest
        };
        Ok(manifest)
    }
}

/// Pure-Rust frankentorch `MiniLM` sentence-embedder.
///
/// Clones share the loaded model and serialize inference. For async [`Embedder`](
/// frankensearch_core::traits::Embedder) use, attach a caller-owned pool with
/// [`Self::with_blocking_pool`]; synchronous [`SyncEmbed`] use needs no runtime.
#[derive(Clone)]
pub struct NativeEmbedder {
    /// Clones share weight storage and serialize inference as in the reranker.
    inner: Arc<Mutex<Model>>,
    tokenizer: Arc<Tokenizer>,
    admission: Arc<AsyncMutex<()>>,
    blocking_pool: Option<BlockingPoolHandle>,
    max_length: usize,
    name: String,
    id: String,
    identity: EmbeddingIdentityBundleV1,
}

impl std::fmt::Debug for NativeEmbedder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NativeEmbedder")
            .field("name", &self.name)
            .field("max_length", &self.max_length)
            .finish_non_exhaustive()
    }
}

impl NativeEmbedder {
    /// Load the default `all-MiniLM-L6-v2` model from a verified directory.
    ///
    /// # Errors
    /// [`SearchError::ModelNotFound`] when required files are missing;
    /// [`SearchError::ModelLoadFailed`] when the tokenizer or weights fail to load.
    pub fn load(model_dir: impl AsRef<Path>) -> SearchResult<Self> {
        Self::load_model(model_dir, NativeEmbeddingModel::AllMiniLmL6V2)
    }

    /// Load the opt-in multilingual `MiniLM` L12 model from a verified directory.
    ///
    /// This constructor is intentionally explicit: the multilingual model is never
    /// substituted for the default model merely because both output 384 values.
    ///
    /// # Errors
    /// [`SearchError::ModelNotFound`] when required files are missing;
    /// [`SearchError::ModelLoadFailed`] when the tokenizer, topology, or weights fail.
    pub fn load_multilingual(model_dir: impl AsRef<Path>) -> SearchResult<Self> {
        Self::load_model(
            model_dir,
            NativeEmbeddingModel::ParaphraseMultilingualMiniLmL12V2,
        )
    }

    /// Load one explicit manifest-registered native embedding model.
    ///
    /// # Errors
    /// [`SearchError::ModelNotFound`] when required files are missing;
    /// [`SearchError::ModelLoadFailed`] when the tokenizer, topology, weights, or
    /// executing producer's registered output certificate fails verification.
    pub fn load_model(
        model_dir: impl AsRef<Path>,
        profile: NativeEmbeddingModel,
    ) -> SearchResult<Self> {
        Self::load_from_manifest(model_dir.as_ref(), profile, &profile.manifest()?)
    }

    /// Load, verify and qualify a native producer on the host's blocking pool.
    ///
    /// Artifact verification, tokenizer and weight construction, and the exact
    /// golden-vector probe execute on one worker. The returned driver retains
    /// this pool for async inference. Cancellation is observed between stages
    /// and probe batches, and before a model can be delivered. A synchronous
    /// stage already running finishes before its next checkpoint. Cancellation
    /// waits for admitted construction to retire. Dropping a queued load prevents
    /// its model work from starting; its runtime region retains ownership until
    /// the pool retires it. Keep the host pool alive until its work drains.
    ///
    /// # Errors
    /// Preserves the errors from [`Self::load_model`]. Refuses cancellation,
    /// a stopped pool or unavailable runtime worker admission.
    pub async fn load_model_on_pool(
        cx: &Cx,
        model_dir: impl AsRef<Path>,
        profile: NativeEmbeddingModel,
        pool: BlockingPoolHandle,
    ) -> SearchResult<Self> {
        let directory = model_dir.as_ref().to_owned();
        let inference_pool = pool.clone();
        crate::native_loading::run(cx, pool, move |checkpoint| {
            Self::load_from_manifest_checked(&directory, profile, &profile.manifest()?, checkpoint)
                .map(|model| model.with_blocking_pool(inference_pool))
        })
        .await
    }

    fn load_from_manifest(
        dir: &Path,
        profile: NativeEmbeddingModel,
        manifest: &ModelArtifactManifestV1,
    ) -> SearchResult<Self> {
        Self::load_from_manifest_checked(dir, profile, manifest, || Ok(()))
    }

    fn load_from_manifest_checked(
        dir: &Path,
        profile: NativeEmbeddingModel,
        manifest: &ModelArtifactManifestV1,
        checkpoint: impl Fn() -> SearchResult<()>,
    ) -> SearchResult<Self> {
        checkpoint()?;
        let model_name = profile.model_name();
        let download_manifest = match profile {
            NativeEmbeddingModel::AllMiniLmL6V2 | NativeEmbeddingModel::AllMiniLmL6V2F32 => {
                ModelManifest::minilm_v2_native()
            }
            NativeEmbeddingModel::ParaphraseMultilingualMiniLmL12V2 => {
                ModelManifest::multilingual_minilm_l12_v2()
            }
        };
        let verified = manifest.verify_dir_cached(&download_manifest, dir)?;
        checkpoint()?;
        let identity = verified.identity_bundle(QuantizationFormat::F32, "in-memory-f32-v1")?;
        if identity.space.dimension != IDENTITY_DIMENSION {
            return Err(SearchError::ModelLoadFailed {
                path: dir.to_path_buf(),
                source: format!(
                    "registered dimension {} disagrees with native backend dimension {DIM}",
                    identity.space.dimension
                )
                .into(),
            });
        }
        for (field, actual, expected) in [
            (
                "sequence policy",
                identity.space.sequence_policy.as_str(),
                profile.sequence_policy(),
            ),
            ("pooling", identity.space.pooling.as_str(), IDENTITY_POOLING),
            (
                "output normalization",
                identity.space.output_normalization.as_str(),
                IDENTITY_OUTPUT_NORMALIZATION,
            ),
        ] {
            if actual != expected {
                return Err(SearchError::ModelLoadFailed {
                    path: dir.to_path_buf(),
                    source: format!(
                        "registered {field} disagrees with the native backend contract"
                    )
                    .into(),
                });
            }
        }

        let tok_path = dir.join(TOKENIZER_JSON);
        if !tok_path.is_file() {
            return Err(SearchError::ModelNotFound {
                name: format!(
                    "{model_name} (missing {TOKENIZER_JSON} in {})",
                    dir.display()
                ),
            });
        }
        let mut tokenizer =
            Tokenizer::from_file(&tok_path).map_err(|e| SearchError::ModelLoadFailed {
                path: tok_path.clone(),
                source: format!("tokenizer load failed: {e}").into(),
            })?;
        tokenizer
            .with_truncation(Some(tokenizers::TruncationParams {
                max_length: profile.max_length(),
                ..Default::default()
            }))
            .map_err(|e| SearchError::ModelLoadFailed {
                path: tok_path.clone(),
                source: format!("failed to enable truncation: {e}").into(),
            })?;
        // Disable padding: `tokenizer.json` ships a fixed-length padding config, but the
        // embedder mean-pools over EVERY returned token, so any `[PAD]` tokens would
        // corrupt the sentence embedding (they dominate the mean and collapse all
        // embeddings toward each other — anisotropy). Each text/batch element is encoded
        // to its real tokens only; the encoder runs per-document over those, so no
        // padding is needed for either the single or the batched path.
        tokenizer.with_padding(None);
        checkpoint()?;

        let weights_path = dir.join(SAFETENSORS_FALLBACK);
        if !weights_path.is_file() {
            return Err(SearchError::ModelNotFound {
                name: format!(
                    "{model_name} (missing verified {SAFETENSORS_FALLBACK} in {})",
                    dir.display()
                ),
            });
        }

        let shared = parse_weights(&weights_path, profile.linear_precision())?;
        checkpoint()?;
        let model = build_model(shared)?;
        checkpoint()?;
        if model.encoder_layers() != profile.encoder_layers() {
            return Err(SearchError::ModelLoadFailed {
                path: weights_path,
                source: format!(
                    "registered model requires {} encoder layers, weights contain {}",
                    profile.encoder_layers(),
                    model.encoder_layers()
                )
                .into(),
            });
        }

        let embedder = Self {
            inner: Arc::new(Mutex::new(model)),
            tokenizer: Arc::new(tokenizer),
            admission: Arc::new(AsyncMutex::new(())),
            blocking_pool: None,
            max_length: profile.max_length(),
            name: model_name.to_owned(),
            id: profile.embedder_id().to_owned(),
            identity,
        };
        // Verified artifacts alone cannot attest the executing kernels. Exercise
        // the same public batch path before any caller can obtain this identity.
        let texts = &frankensearch_embed::model_manifest::MODEL_CONFORMANCE_TEXTS_V1;
        let probe = embedder
            .embed_batch_checked(texts, &checkpoint)
            .map_err(|error| SearchError::ModelLoadFailed {
                path: dir.to_path_buf(),
                source: format!("failed to run native producer conformance probe: {error}").into(),
            })?;
        embedder
            .identity
            .producer
            .golden_vectors
            .verify_exact_f32(texts, &probe)
            .map_err(|error| {
                // Keep exact admission above authoritative. On refusal, report
                // only certificate digests/shapes, never model inputs or vector
                // bytes, so cross-platform failures can be compared (bd-6kafg).
                let observed =
                    frankensearch_core::generation::GoldenVectorCertificateV1::from_exact_f32(
                        texts, &probe,
                    );
                SearchError::ModelLoadFailed {
                    path: dir.to_path_buf(),
                    source: format!(
                        "native execution does not match the registered producer certificate; \
                         use a qualified runtime build before rebuilding the index \
                         (model files already verified); target={}/{} precision={:?}; \
                         expected={:?}; observed={observed:?}; verification={error}",
                        std::env::consts::OS,
                        std::env::consts::ARCH,
                        profile.linear_precision(),
                        embedder.identity.producer.golden_vectors,
                    )
                    .into(),
                }
            })?;

        checkpoint()?;

        tracing::info!(
            model = model_name,
            dimension = DIM,
            encoder_layers = profile.encoder_layers(),
            max_length = profile.max_length(),
            manifest = %verified.frozen().fingerprint,
            identity = %embedder.identity.fingerprint(),
            precision = ?profile.linear_precision(),
            "native frankentorch MiniLM embedder loaded (mean-pool + L2)"
        );

        Ok(embedder)
    }

    /// Attach the caller's bounded blocking pool for async inference.
    ///
    /// The caller must retain and fully drain the pool at shutdown. Cancelling
    /// a waiting future cannot preempt an executing tensor kernel; its worker
    /// retains model admission until it finishes. No internal runtime is made.
    /// Without an attached pool, async inference returns an actionable error.
    ///
    /// ```no_run
    /// use frankensearch_core::Embedder;
    /// use frankensearch_rerank::{NativeEmbedder, NativeEmbeddingModel};
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
    ///     .blocking_threads(0, 2)
    ///     .build()?;
    /// let quality = NativeEmbedder::load_model(
    ///     "./models/all-MiniLM-L6-v2",
    ///     NativeEmbeddingModel::AllMiniLmL6V2F32,
    /// )?.with_blocking_pool(runtime.blocking_handle().expect("configured pool"));
    /// let cx = runtime.request_cx_with_budget(asupersync::types::Budget::INFINITE);
    /// let vector = runtime.block_on(quality.embed(&cx, "distributed consensus"))?;
    /// assert_eq!(vector.len(), 384);
    /// // The same quality model can be passed directly to EmbedderStack::from_parts.
    /// assert!(runtime.shutdown_timeout(std::time::Duration::from_secs(5)));
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub fn with_blocking_pool(mut self, pool: BlockingPoolHandle) -> Self {
        self.blocking_pool = Some(pool);
        self
    }

    async fn infer(&self, cx: &Cx, texts: Vec<String>) -> SearchResult<Vec<Vec<f32>>> {
        native_checkpoint(cx)?;
        let pool = self
            .blocking_pool
            .clone()
            .ok_or_else(|| SearchError::EmbeddingFailed {
                model: self.name.clone(),
                source: "native async inference requires a caller-owned blocking pool; attach it with NativeEmbedder::with_blocking_pool"
                    .into(),
            })?;
        if pool.is_shutdown() {
            return Err(SearchError::EmbeddingFailed {
                model: self.name.clone(),
                source: "caller-owned blocking pool is shut down".into(),
            });
        }
        // Obtain admission before spawning, so cancelled waiters cannot fill
        // the blocking pool with workers waiting on this model's sync mutex.
        let admission = OwnedMutexGuard::lock(Arc::clone(&self.admission), cx)
            .await
            .map_err(|error| match error {
                LockError::Cancelled => SearchError::Cancelled {
                    phase: "native.infer".to_owned(),
                    reason: "native model admission cancelled".to_owned(),
                },
                error => SearchError::EmbeddingFailed {
                    model: self.name.clone(),
                    source: format!("native model admission failed: {error}").into(),
                },
            })?;
        let owner = self.clone();
        let request_cx = cx.clone();
        let worker_cx = cx.clone().with_blocking_pool_handle(Some(pool));
        let mut worker = worker_cx
            .spawn_blocking(move |child| {
                let _admission = admission;
                // A rejected pool submission can fall back to the async
                // wrapper task. Refuse before touching the model, including
                // shutdown racing admission.
                if Cx::is_active() {
                    return Err(SearchError::EmbeddingFailed {
                        model: owner.name.clone(),
                        source: "blocking pool dispatch fell back to an async executor".into(),
                    });
                }
                let texts: Vec<&str> = texts.iter().map(String::as_str).collect();
                owner.embed_batch_checked(&texts, || {
                    native_checkpoint(&request_cx)?;
                    native_checkpoint(&child)
                })
            })
            .map_err(|error| SearchError::EmbeddingFailed {
                model: self.name.clone(),
                source: format!("cannot admit native inference worker: {error}").into(),
            })?;
        let result = worker.join(cx).await.map_err(|error| match error {
            asupersync::runtime::JoinError::Cancelled(_) => SearchError::Cancelled {
                phase: "native.infer".to_owned(),
                reason: "native inference worker cancelled".to_owned(),
            },
            error => SearchError::EmbeddingFailed {
                model: self.name.clone(),
                source: format!("native inference worker failed: {error}").into(),
            },
        });
        // Joining is uninterruptible and does not inspect its Cx. A request
        // cancelled during the last chunk must never publish vectors.
        native_checkpoint(cx)?;
        result?
    }

    /// Tokenize one text to token ids (with `[CLS]`/`[SEP]`), truncated to `max_length`.
    fn tokenize(&self, text: &str) -> SearchResult<Vec<i64>> {
        let encoding =
            self.tokenizer
                .encode(text, true)
                .map_err(|e| SearchError::EmbeddingFailed {
                    model: self.name.clone(),
                    source: format!("tokenize failed: {e}").into(),
                })?;
        Ok(crate::ids_to_truncated_i64(
            encoding.get_ids(),
            self.max_length,
        ))
    }

    fn lock_model(&self) -> SearchResult<std::sync::MutexGuard<'_, Model>> {
        self.inner.lock().map_err(|e| SearchError::EmbeddingFailed {
            model: self.name.clone(),
            source: format!("embedder mutex poisoned: {e}").into(),
        })
    }

    fn embed_batch_checked(
        &self,
        texts: &[&str],
        checkpoint: impl Fn() -> SearchResult<()>,
    ) -> SearchResult<Vec<Vec<f32>>> {
        #[cfg(test)]
        if crate::native::certificate_trace::active() {
            assert_eq!(
                texts,
                &frankensearch_embed::model_manifest::MODEL_CONFORMANCE_TEXTS_V1,
                "certificate trace only accepts the frozen public corpus"
            );
        }
        // Acquire only when the first bounded group is ready, then retain the
        // same model guard across the request as before. In particular, a
        // failed first tokenization never acquires model admission.
        let mut model: Option<std::sync::MutexGuard<'_, Model>> = None;
        let out = embed_native_batches(
            texts,
            &self.name,
            &checkpoint,
            |document, text| {
                let ids = self.tokenize(text)?;
                #[cfg(test)]
                crate::native::certificate_trace::ids(&format!("document.{document}.tokens"), &ids);
                #[cfg(not(test))]
                let _ = document;
                Ok(ids)
            },
            |batch| {
                if model.is_none() {
                    model = Some(self.lock_model()?);
                }
                model
                    .as_mut()
                    .expect("model guard acquired above")
                    .embed_forward(batch)
            },
        )?;
        drop(model);
        checkpoint()?;
        Ok(out)
    }
}

/// Tokenize only the next forward's inputs plus one lookahead document.
/// Preserve the original greedy, input-order partition (empty inputs cost one
/// token, and a single over-budget input runs alone). The token vectors of a
/// finished forward are dropped before collecting its successor. Caller input
/// strings and the returned output vectors are not covered by this bound.
fn embed_native_batches(
    texts: &[&str],
    name: &str,
    checkpoint: impl Fn() -> SearchResult<()>,
    mut tokenize: impl FnMut(usize, &str) -> SearchResult<Vec<i64>>,
    mut forward: impl FnMut(&[Vec<i64>]) -> SearchResult<Vec<Vec<f32>>>,
) -> SearchResult<Vec<Vec<f32>>> {
    checkpoint()?;
    let mut out = Vec::with_capacity(texts.len());
    {
        let mut flush = |batch: &mut Vec<Vec<i64>>| -> SearchResult<()> {
            checkpoint()?;
            let vectors = forward(batch)?;
            checkpoint()?;
            // Validate each forward, not only the aggregate. Missing rows in
            // one chunk must not be concealed by extra rows in a later chunk.
            if vectors.len() != batch.len() || vectors.iter().any(|vector| vector.len() != DIM) {
                return Err(SearchError::EmbeddingFailed {
                    model: name.to_owned(),
                    source:
                        "native backend returned a batch shape inconsistent with its attested identity"
                            .into(),
                });
            }
            out.extend(vectors);
            batch.clear();
            Ok(())
        };
        let mut batch = Vec::new();
        let mut tokens = 0_usize;
        for (document, text) in texts.iter().enumerate() {
            checkpoint()?;
            let ids = tokenize(document, text)?;
            checkpoint()?;
            let width = ids.len().max(1);
            if !batch.is_empty() && width > MAX_BATCH_TOKENS.saturating_sub(tokens) {
                flush(&mut batch)?;
                tokens = 0;
            }
            tokens = tokens.saturating_add(width);
            batch.push(ids);
        }
        if !batch.is_empty() {
            flush(&mut batch)?;
        }
    }
    checkpoint()?;
    Ok(out)
}

fn native_checkpoint(cx: &Cx) -> SearchResult<()> {
    cx.checkpoint().map_err(|error| SearchError::Cancelled {
        phase: "native.infer".to_owned(),
        reason: cx
            .cancel_reason()
            .map_or_else(|| error.to_string(), |reason| reason.to_string()),
    })
}

impl frankensearch_core::traits::Embedder for NativeEmbedder {
    fn embed<'a>(&'a self, cx: &'a Cx, text: &'a str) -> SearchFuture<'a, Vec<f32>> {
        Box::pin(async move {
            native_checkpoint(cx)?;
            self.infer(cx, vec![text.to_owned()])
                .await?
                .pop()
                .ok_or_else(|| SearchError::EmbeddingFailed {
                    model: self.name.clone(),
                    source: "native backend returned no embedding".into(),
                })
        })
    }

    fn embed_batch<'a>(
        &'a self,
        cx: &'a Cx,
        texts: &'a [&'a str],
    ) -> SearchFuture<'a, Vec<Vec<f32>>> {
        Box::pin(async move {
            native_checkpoint(cx)?;
            if texts.is_empty() {
                return Ok(Vec::new());
            }
            self.infer(cx, texts.iter().map(|text| (*text).to_owned()).collect())
                .await
        })
    }

    fn identity(&self) -> SearchResult<&EmbeddingIdentityBundleV1> {
        SyncEmbed::identity(self)
    }

    /// Both bound operations are the core defaults over this producer's own
    /// `embed`/`embed_batch`, so a bound batch binds what singles would.
    fn bound_batch_is_native(&self) -> bool {
        true
    }

    fn dimension(&self) -> usize {
        DIM
    }

    fn id(&self) -> &str {
        &self.id
    }

    fn model_name(&self) -> &str {
        &self.name
    }

    fn is_ready(&self) -> bool {
        self.blocking_pool
            .as_ref()
            .is_some_and(|pool| !pool.is_shutdown())
    }

    fn is_semantic(&self) -> bool {
        true
    }

    fn category(&self) -> ModelCategory {
        ModelCategory::TransformerEmbedder
    }
}

impl SyncEmbed for NativeEmbedder {
    fn embed_sync(&self, text: &str) -> SearchResult<Vec<f32>> {
        let ids = self.tokenize(text)?;
        let mut model = self.lock_model()?;
        let mut out = model.embed_forward(&[ids])?;
        drop(model);
        let vector = out.pop().ok_or_else(|| SearchError::EmbeddingFailed {
            model: self.name.clone(),
            source: "native backend returned no embedding".into(),
        })?;
        if vector.len() != DIM {
            return Err(SearchError::EmbeddingFailed {
                model: self.name.clone(),
                source: format!(
                    "native backend returned dimension {}, expected {DIM}",
                    vector.len()
                )
                .into(),
            });
        }
        Ok(vector)
    }

    fn embed_batch_sync(&self, texts: &[&str]) -> SearchResult<Vec<Vec<f32>>> {
        self.embed_batch_checked(texts, || Ok(()))
    }

    fn dimension(&self) -> usize {
        DIM
    }

    fn identity(&self) -> SearchResult<&EmbeddingIdentityBundleV1> {
        Ok(&self.identity)
    }

    fn id(&self) -> &str {
        &self.id
    }

    fn model_name(&self) -> &str {
        &self.name
    }

    fn is_semantic(&self) -> bool {
        true
    }

    fn category(&self) -> ModelCategory {
        ModelCategory::TransformerEmbedder
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Compile-level proof that NativeEmbedder satisfies the embedder contract.
    const fn assert_sync_embed<T: SyncEmbed>() {}
    const _: () = assert_sync_embed::<NativeEmbedder>();
    const fn assert_async_embed<T: frankensearch_core::traits::Embedder>() {}
    const _: () = assert_async_embed::<NativeEmbedder>();

    fn resolve_minilm_fixture_dir() -> String {
        if let Ok(explicit) = std::env::var("MINILM_FIXTURE_DIR")
            && !explicit.trim().is_empty()
        {
            return explicit;
        }
        for candidate in [
            frankensearch_embed::model_cache::resolve_cache_root().join("all-MiniLM-L6-v2"),
            frankensearch_embed::model_cache::resolve_cache_root().join("all-MiniLM-L6-v2-native"),
            std::path::PathBuf::from("/root/.local/share/frankensearch/models/all-MiniLM-L6-v2"),
            std::path::PathBuf::from(
                "/root/.local/share/frankensearch/models/all-MiniLM-L6-v2-native",
            ),
            std::path::PathBuf::from("/root/claude-models/all-MiniLM-L6-v2-native"),
            std::path::PathBuf::from(
                "/home/ubuntu/.local/share/frankensearch/models/all-MiniLM-L6-v2",
            ),
            std::path::PathBuf::from(
                "/home/ubuntu/.local/share/frankensearch/models/all-MiniLM-L6-v2-native",
            ),
        ] {
            if candidate.join("tokenizer.json").is_file()
                && candidate.join("model.safetensors").is_file()
            {
                return candidate.to_string_lossy().into_owned();
            }
        }
        panic!("set MINILM_FIXTURE_DIR to an all-MiniLM-L6-v2 model directory");
    }

    fn resolve_multilingual_minilm_fixture_dir() -> String {
        if let Ok(explicit) = std::env::var("MULTILINGUAL_MINILM_FIXTURE_DIR")
            && !explicit.trim().is_empty()
        {
            return explicit;
        }
        for candidate in [
            frankensearch_embed::model_cache::resolve_cache_root()
                .join("paraphrase-multilingual-MiniLM-L12-v2"),
            std::path::PathBuf::from(
                "/root/.local/share/frankensearch/models/paraphrase-multilingual-MiniLM-L12-v2",
            ),
            std::path::PathBuf::from("/root/claude-models/paraphrase-multilingual-MiniLM-L12-v2"),
            std::path::PathBuf::from(
                "/home/ubuntu/.local/share/frankensearch/models/paraphrase-multilingual-MiniLM-L12-v2",
            ),
        ] {
            if candidate.join("tokenizer.json").is_file()
                && candidate.join("model.safetensors").is_file()
            {
                return candidate.to_string_lossy().into_owned();
            }
        }
        panic!("set MULTILINGUAL_MINILM_FIXTURE_DIR to paraphrase-multilingual-MiniLM-L12-v2");
    }

    #[test]
    #[ignore = "requires verified native MiniLM assets via MINILM_FIXTURE_DIR"]
    fn async_fixture_preserves_vectors_and_requires_explicit_pool() {
        use frankensearch_core::traits::Embedder;
        use frankensearch_embed::model_manifest::MODEL_CONFORMANCE_TEXTS_V1;

        let dir = resolve_minilm_fixture_dir();
        let native = NativeEmbedder::load_model(dir, NativeEmbeddingModel::AllMiniLmL6V2F32)
            .expect("load actual F32 producer");
        let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
            .blocking_threads(0, 2)
            .build()
            .unwrap();
        let cx = runtime.request_cx_with_budget(asupersync::types::Budget::INFINITE);
        assert!(!Embedder::is_ready(&native));
        let error = runtime
            .block_on(Embedder::embed(&native, &cx, "hello world"))
            .expect_err("a missing pool must never silently run inline");
        assert!(error.to_string().contains("caller-owned blocking pool"));

        let native = native.with_blocking_pool(runtime.blocking_handle().unwrap());
        assert!(Embedder::is_ready(&native));
        assert_eq!(
            Embedder::identity(&native).unwrap(),
            SyncEmbed::identity(&native).unwrap()
        );
        let expected = native
            .embed_batch_sync(&MODEL_CONFORMANCE_TEXTS_V1)
            .unwrap();
        let actual = runtime
            .block_on(Embedder::embed_batch(
                &native,
                &cx,
                &MODEL_CONFORMANCE_TEXTS_V1,
            ))
            .unwrap();
        Embedder::identity(&native)
            .unwrap()
            .producer
            .golden_vectors
            .verify_exact_f32(&MODEL_CONFORMANCE_TEXTS_V1, &actual)
            .expect("async inference must preserve the frozen producer bits");
        assert_eq!(
            actual, expected,
            "async batching must preserve exact producer bits"
        );
        for text in ["", "hello world", "identifier fsvi_v2"] {
            assert_eq!(
                runtime
                    .block_on(Embedder::embed(&native, &cx, text))
                    .unwrap(),
                native.embed_sync(text).unwrap(),
                "async single inference must preserve exact producer bits"
            );
        }
        let cancelled = runtime.request_cx_with_budget(asupersync::types::Budget::INFINITE);
        cancelled.cancel_fast(asupersync::CancelKind::User);
        for result in [
            runtime
                .block_on(Embedder::embed(&native, &cancelled, "cancelled"))
                .map(|_| ()),
            runtime
                .block_on(Embedder::embed_batch(&native, &cancelled, &[]))
                .map(|_| ()),
        ] {
            assert!(matches!(result, Err(SearchError::Cancelled { .. })));
        }
        assert!(native.admission.try_lock().is_ok());
        assert!(runtime.shutdown_timeout(std::time::Duration::from_secs(5)));
    }

    fn load_async_f32_fixture() -> NativeEmbedder {
        NativeEmbedder::load_model(
            resolve_minilm_fixture_dir(),
            NativeEmbeddingModel::AllMiniLmL6V2F32,
        )
        .expect("load actual F32 producer")
    }

    #[test]
    #[ignore = "requires verified native MiniLM assets via MINILM_FIXTURE_DIR; run optimized"]
    fn async_fixture_stopped_pool_refuses_inference_and_preserves_empty_batch() {
        use frankensearch_core::traits::Embedder;
        use std::time::Duration;

        let native = load_async_f32_fixture();
        let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
            .blocking_threads(0, 1)
            .build()
            .unwrap();
        let cx = runtime.request_cx_with_budget(asupersync::types::Budget::INFINITE);
        assert!(
            runtime
                .block_on(Embedder::embed_batch(&native, &cx, &[]))
                .unwrap()
                .is_empty()
        );
        let stopped_pool = asupersync::runtime::blocking_pool::BlockingPool::new(0, 1);
        let stopped = native.clone().with_blocking_pool(stopped_pool.handle());
        assert!(stopped_pool.shutdown_and_wait(Duration::from_secs(2)));
        assert!(
            runtime
                .block_on(Embedder::embed_batch(&stopped, &cx, &[]))
                .unwrap()
                .is_empty()
        );
        let cancelled = runtime.request_cx_with_budget(asupersync::types::Budget::INFINITE);
        cancelled.cancel_fast(asupersync::CancelKind::User);
        assert!(matches!(
            runtime.block_on(Embedder::embed_batch(&stopped, &cancelled, &[])),
            Err(SearchError::Cancelled { .. })
        ));

        let result = runtime.block_on(Embedder::embed(&stopped, &cx, "hello world"));
        eprintln!("stopped pool returned a native vector: {}", result.is_ok());
        assert!(
            matches!(result, Err(SearchError::EmbeddingFailed { .. })),
            "a stopped caller pool must not execute inference on the live scheduler"
        );
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("blocking pool is shut down")
        );
        assert!(!Embedder::is_ready(&stopped));
        assert!(native.admission.try_lock().is_ok());
        let recovered = native.with_blocking_pool(runtime.blocking_handle().unwrap());
        assert!(Embedder::is_ready(&recovered));
        let actual = runtime
            .block_on(Embedder::embed(&recovered, &cx, "hello world"))
            .unwrap();
        let expected = recovered.embed_sync("hello world").unwrap();
        assert_eq!(
            actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert!(runtime.shutdown_timeout(Duration::from_secs(5)));
    }

    #[test]
    #[ignore = "requires verified native MiniLM assets via MINILM_FIXTURE_DIR; run optimized"]
    fn async_fixture_shutdown_during_admission_refuses_inline_fallback() {
        use frankensearch_core::traits::Embedder;
        use std::time::Duration;

        let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
            .blocking_threads(0, 1)
            .build()
            .unwrap();
        let racing_pool = asupersync::runtime::blocking_pool::BlockingPool::new(0, 1);
        let native = load_async_f32_fixture().with_blocking_pool(racing_pool.handle());
        let cx = runtime.request_cx_with_budget(asupersync::types::Budget::INFINITE);
        runtime.block_on(async {
            let admission = OwnedMutexGuard::lock(Arc::clone(&native.admission), &cx)
                .await
                .unwrap();
            let mut pending = Embedder::embed(&native, &cx, "hello world");
            std::future::poll_fn(|task_cx| {
                assert!(pending.as_mut().poll(task_cx).is_pending());
                std::task::Poll::Ready(())
            })
            .await;
            // The initial pool check already passed. Shutdown now forces the
            // runtime's fallback when admission resumes on this live scheduler.
            assert!(racing_pool.shutdown_and_wait(Duration::from_secs(2)));
            drop(admission);
            let result = pending.await;
            eprintln!("shutdown race returned a native vector: {}", result.is_ok());
            assert!(
                matches!(result, Err(SearchError::EmbeddingFailed { .. })),
                "pool shutdown racing admission must not execute native inference inline"
            );
            assert!(
                result
                    .unwrap_err()
                    .to_string()
                    .contains("dispatch fell back to an async executor")
            );
        });
        assert!(native.admission.try_lock().is_ok());
        let recovered = native.with_blocking_pool(runtime.blocking_handle().unwrap());
        let texts = &frankensearch_embed::model_manifest::MODEL_CONFORMANCE_TEXTS_V1;
        let actual = runtime
            .block_on(Embedder::embed_batch(&recovered, &cx, texts))
            .unwrap();
        Embedder::identity(&recovered)
            .unwrap()
            .producer
            .golden_vectors
            .verify_exact_f32(texts, &actual)
            .expect("fresh pool preserves frozen producer vectors");
        assert!(runtime.shutdown_timeout(Duration::from_secs(5)));
    }

    #[test]
    #[ignore = "requires verified native MiniLM assets via MINILM_FIXTURE_DIR; run optimized"]
    fn async_fixture_request_cancellation_after_admission_never_publishes_vectors() {
        use frankensearch_core::traits::Embedder;
        use std::time::{Duration, Instant};

        let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
            .blocking_threads(0, 1)
            .build()
            .unwrap();
        let pool = runtime.blocking_handle().unwrap();
        let native = load_async_f32_fixture().with_blocking_pool(pool.clone());
        let cx = runtime.request_cx_with_budget(asupersync::types::Budget::INFINITE);
        let (held_tx, held_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            // Hold the real model mutex. A release fuse bounds a regression;
            // no fake inference or guessed inference duration drives the test.
            let model = Arc::clone(&native.inner);
            scope.spawn(move || {
                let _model = model.lock().unwrap();
                held_tx.send(()).unwrap();
                let _ = release_rx.recv_timeout(Duration::from_secs(5));
            });
            held_rx.recv_timeout(Duration::from_secs(2)).unwrap();
            runtime.block_on(async {
                let mut running = Embedder::embed(&native, &cx, "hello world");
                std::future::poll_fn(|task_cx| {
                    assert!(running.as_mut().poll(task_cx).is_pending());
                    std::task::Poll::Ready(())
                }).await;
                let started = Instant::now();
                while pool.busy_threads() != 1 {
                    assert!(started.elapsed() < Duration::from_secs(2), "worker did not start");
                    asupersync::time::sleep(cx.now(), Duration::from_millis(1)).await;
                }
                cx.cancel_fast(asupersync::CancelKind::User);
                release_tx.send(()).unwrap();
                let result = running.await;
                eprintln!("cancelled admitted request returned a native vector: {}", result.is_ok());
                assert!(matches!(result, Err(SearchError::Cancelled { .. })),
                    "request cancellation after worker admission must never publish successful vectors");
            });
        });
        assert!(native.admission.try_lock().is_ok());
        let fresh = runtime.request_cx_with_budget(asupersync::types::Budget::INFINITE);
        let texts = &frankensearch_embed::model_manifest::MODEL_CONFORMANCE_TEXTS_V1;
        let actual = runtime
            .block_on(Embedder::embed_batch(&native, &fresh, texts))
            .unwrap();
        Embedder::identity(&native)
            .unwrap()
            .producer
            .golden_vectors
            .verify_exact_f32(texts, &actual)
            .expect("fresh request preserves frozen producer vectors");
        assert!(runtime.shutdown_timeout(Duration::from_secs(5)));
    }

    #[test]
    #[ignore = "requires verified native MiniLM assets via MINILM_FIXTURE_DIR"]
    fn async_fixture_timeout_retains_worker_admission_until_drain() {
        use frankensearch_core::traits::Embedder;
        use std::future::poll_fn;
        use std::task::Poll;
        use std::time::{Duration, Instant};

        let dir = resolve_minilm_fixture_dir();
        let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
            .blocking_threads(0, 2)
            .build()
            .unwrap();
        let pool = runtime.blocking_handle().unwrap();
        let native = NativeEmbedder::load_model(dir, NativeEmbeddingModel::AllMiniLmL6V2F32)
            .unwrap()
            .with_blocking_pool(pool.clone());
        let cx = runtime.request_cx_with_budget(asupersync::types::Budget::INFINITE);
        let waiting_cx = runtime.request_cx_with_budget(asupersync::types::Budget::INFINITE);
        let (held_tx, held_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            // Hold the real model, not a mock inference callback. A finite
            // release fuse makes an inline-execution regression fail, not hang.
            let model = Arc::clone(&native.inner);
            scope.spawn(move || {
                let _model = model.lock().unwrap();
                held_tx.send(()).unwrap();
                let _ = release_rx.recv_timeout(Duration::from_secs(5));
            });
            held_rx.recv_timeout(Duration::from_secs(2)).unwrap();
            runtime.block_on(async {
                let mut running = Embedder::embed(&native, &cx, "hello world");
                poll_fn(|task_cx| {
                    assert!(running.as_mut().poll(task_cx).is_pending());
                    Poll::Ready(())
                })
                .await;
                let started = Instant::now();
                while pool.busy_threads() != 1 {
                    assert!(
                        started.elapsed() < Duration::from_secs(2),
                        "worker did not start"
                    );
                    asupersync::time::sleep(cx.now(), Duration::from_millis(1)).await;
                }
                assert!(native.admission.try_lock().is_err());
                assert!(
                    asupersync::time::timeout(cx.now(), Duration::from_millis(20), running)
                        .await
                        .is_err()
                );
                assert!(
                    started.elapsed() < Duration::from_secs(2),
                    "executor was blocked"
                );
                assert_eq!(pool.busy_threads(), 1);
                assert!(
                    native.admission.try_lock().is_err(),
                    "a timed-out waiter must not release its worker's admission"
                );

                let mut waiting = Embedder::embed(&native, &waiting_cx, "second query");
                poll_fn(|task_cx| {
                    assert!(waiting.as_mut().poll(task_cx).is_pending());
                    Poll::Ready(())
                })
                .await;
                waiting_cx.cancel_fast(asupersync::CancelKind::User);
                assert!(matches!(waiting.await, Err(SearchError::Cancelled { .. })));
                assert_eq!(
                    pool.busy_threads(),
                    1,
                    "cancelled admission must not occupy another worker"
                );
                assert_eq!(pool.pending_count(), 0);
                release_tx.send(()).unwrap();
                let drain_started = Instant::now();
                while pool.busy_threads() != 0 {
                    assert!(
                        drain_started.elapsed() < Duration::from_secs(2),
                        "worker did not drain"
                    );
                    asupersync::time::sleep(cx.now(), Duration::from_millis(1)).await;
                }
                assert!(native.admission.try_lock().is_ok());
                assert_eq!(
                    Embedder::embed(&native, &cx, "healthy query")
                        .await
                        .unwrap(),
                    native.embed_sync("healthy query").unwrap()
                );
            });
        });
        assert!(runtime.shutdown_timeout(Duration::from_secs(5)));
    }

    #[test]
    fn registered_identity_matches_native_backend_contract() {
        let identity = ModelArtifactManifestV1::minilm_native_frankentorch()
            .expect("registered native MiniLM manifest")
            .declared_identity_bundle(QuantizationFormat::F32, "in-memory-f32-v1")
            .expect("derive native MiniLM identity");
        assert_eq!(identity.space.dimension, IDENTITY_DIMENSION);
        assert_eq!(identity.space.sequence_policy, ENGLISH_SEQUENCE_POLICY);
        assert_eq!(identity.space.pooling, IDENTITY_POOLING);
        // Every profile's manifest registers exactly the budget it truncates to.
        for profile in [
            NativeEmbeddingModel::AllMiniLmL6V2,
            NativeEmbeddingModel::AllMiniLmL6V2F32,
            NativeEmbeddingModel::ParaphraseMultilingualMiniLmL12V2,
        ] {
            let manifest = profile.manifest().expect("registered native manifest");
            assert_eq!(
                manifest.execution.sequence_policy,
                profile.sequence_policy()
            );
            assert_eq!(
                profile.sequence_policy(),
                format!(
                    "max-length={};longest-first;no-padding",
                    profile.max_length()
                )
            );
        }
        assert_eq!(
            identity.space.output_normalization,
            IDENTITY_OUTPUT_NORMALIZATION
        );
    }

    #[test]
    #[cfg(feature = "native-runtime")]
    fn runtime_producer_keeps_the_golden_corpus_but_requires_new_admission() {
        for (profile, original) in [
            (
                NativeEmbeddingModel::AllMiniLmL6V2,
                ModelArtifactManifestV1::minilm_native_frankentorch(),
            ),
            (
                NativeEmbeddingModel::AllMiniLmL6V2F32,
                ModelArtifactManifestV1::minilm_native_frankentorch_f32(),
            ),
            (
                NativeEmbeddingModel::ParaphraseMultilingualMiniLmL12V2,
                ModelArtifactManifestV1::multilingual_minilm_native_frankentorch(),
            ),
        ] {
            let original = original
                .unwrap()
                .declared_identity_bundle(QuantizationFormat::F32, "in-memory-f32-v1")
                .unwrap();
            let runtime = profile
                .manifest()
                .unwrap()
                .declared_identity_bundle(QuantizationFormat::F32, "in-memory-f32-v1")
                .unwrap();
            assert_eq!(runtime.space, original.space);
            assert_eq!(
                runtime.producer.golden_vectors,
                original.producer.golden_vectors
            );
            assert_ne!(
                runtime.producer.provenance_manifest_fingerprint,
                original.producer.provenance_manifest_fingerprint
            );
            assert!(original.verify_exact_producer_with(&runtime).is_err());
        }
    }

    #[test]
    fn multilingual_identity_is_distinct_from_same_dimension_minilm() {
        let baseline = ModelArtifactManifestV1::minilm_native_frankentorch()
            .expect("registered native MiniLM manifest")
            .declared_identity_bundle(QuantizationFormat::F32, "in-memory-f32-v1")
            .expect("derive native MiniLM identity");
        let multilingual = ModelArtifactManifestV1::multilingual_minilm_native_frankentorch()
            .expect("registered multilingual MiniLM manifest")
            .declared_identity_bundle(QuantizationFormat::F32, "in-memory-f32-v1")
            .expect("derive multilingual MiniLM identity");

        assert_eq!(baseline.space.dimension, multilingual.space.dimension);
        assert_ne!(
            baseline.space.fingerprint(),
            multilingual.space.fingerprint()
        );
        assert!(
            baseline.verify_exact_producer_with(&multilingual).is_err(),
            "same dimensionality must not admit vectors from a different model space"
        );
    }

    #[test]
    fn f32_identity_cannot_substitute_for_int8_or_onnx() {
        let f32 = NativeEmbeddingModel::AllMiniLmL6V2F32
            .manifest()
            .unwrap()
            .declared_identity_bundle(QuantizationFormat::F32, "in-memory-f32-v1")
            .unwrap();
        for manifest in [
            NativeEmbeddingModel::AllMiniLmL6V2.manifest().unwrap(),
            ModelArtifactManifestV1::minilm_fastembed().unwrap(),
        ] {
            let other = manifest
                .declared_identity_bundle(QuantizationFormat::F32, "in-memory-f32-v1")
                .unwrap();
            assert_eq!(f32.space.dimension, other.space.dimension);
            assert!(
                f32.verify_exact_producer_with(&other).is_err(),
                "same dimensions and close output must not admit a foreign producer"
            );
        }
    }

    #[test]
    #[ignore = "requires verified native MiniLM assets via MINILM_FIXTURE_DIR"]
    fn f32_fixture_proves_certificate_batching_and_repeatability() {
        use frankensearch_core::generation::GoldenVectorCertificateV1;
        use frankensearch_embed::model_manifest::MODEL_CONFORMANCE_TEXTS_V1;
        let dir = resolve_minilm_fixture_dir();
        let profile = NativeEmbeddingModel::AllMiniLmL6V2F32;
        let manifest = profile.manifest().unwrap();
        let trace = crate::native::certificate_trace::begin();
        let loaded = NativeEmbedder::load_model(&dir, profile);
        if let Some(trace) = trace {
            trace.flush();
        }
        let embedder = loaded.expect("load verified F32 producer");
        assert_eq!(embedder.id(), "minilm-384-native-f32");
        assert_eq!(
            embedder.identity().unwrap(),
            &manifest
                .declared_identity_bundle(QuantizationFormat::F32, "in-memory-f32-v1")
                .unwrap()
        );
        let vectors = embedder
            .embed_batch_sync(&MODEL_CONFORMANCE_TEXTS_V1)
            .unwrap();
        assert_eq!(
            GoldenVectorCertificateV1::from_exact_f32(&MODEL_CONFORMANCE_TEXTS_V1, &vectors)
                .unwrap(),
            manifest.execution.golden_vectors,
            "F32 producer output bits drifted"
        );
        let long = "Search finds related documents across the library. ".repeat(100);
        let texts = ["", "hello world", "identifier fsvi_v2", long.as_str()];
        assert_eq!(embedder.tokenize(&long).unwrap().len(), ENGLISH_MAX_LENGTH);
        let batch = embedder.embed_batch_sync(&texts).unwrap();
        let repeated = embedder.embed_batch_sync(&texts).unwrap();
        assert_eq!(
            batch, repeated,
            "repeated F32 batches must be deterministic"
        );
        assert_eq!(batch.len(), texts.len());
        assert!(embedder.embed_batch_sync(&[]).unwrap().is_empty());
        for (text, vector) in texts.iter().zip(&batch) {
            let single = embedder.embed_sync(text).unwrap();
            assert_eq!(vector.len(), DIM);
            let norm = vector.iter().map(|v| v * v).sum::<f32>().sqrt();
            assert!((norm - 1.0).abs() < 1e-5);
            for (&a, b) in vector.iter().zip(single) {
                assert!(
                    (a - b).abs() < 1e-6,
                    "single vs batch F32 drift: {a} vs {b}"
                );
            }
        }

        // Valid, identical model bytes must not let F32 execution attest int8
        // output. Exercise the owning constructor, not just the verifier alone.
        let actual_certificate = manifest.execution.golden_vectors.clone();
        let mut nonconformant = manifest;
        nonconformant.execution.golden_vectors = NativeEmbeddingModel::AllMiniLmL6V2
            .manifest()
            .unwrap()
            .execution
            .golden_vectors;
        let error = NativeEmbedder::load_from_manifest(Path::new(&dir), profile, &nonconformant)
            .expect_err("F32 execution must not attest the original int8 producer");
        let SearchError::ModelLoadFailed { source, .. } = error else {
            panic!("expected execution conformance refusal, got {error}");
        };
        let diagnostic = source.to_string();
        assert!(diagnostic.contains("producer certificate"));
        assert!(diagnostic.contains(&actual_certificate.vectors_sha256));
        assert!(diagnostic.contains(&nonconformant.execution.golden_vectors.vectors_sha256));
        assert!(diagnostic.contains("precision=F32"));
        assert!(diagnostic.contains(&format!(
            "target={}/{}",
            std::env::consts::OS,
            std::env::consts::ARCH
        )));
        assert!(
            diagnostic.len() < 2048,
            "certificate diagnostic must be bounded"
        );
        for text in MODEL_CONFORMANCE_TEXTS_V1 {
            if !text.is_empty() {
                assert!(
                    !diagnostic.contains(text),
                    "diagnostic must not expose inputs"
                );
            }
        }
    }

    /// Smoke test against a real `all-MiniLM-L6-v2` directory. Ignored by default
    /// (no model fixture in CI); run with `MINILM_FIXTURE_DIR=<dir> cargo test -p
    /// frankensearch-rerank --features native -- --ignored native_embedder`.
    #[test]
    #[ignore = "requires a local all-MiniLM-L6-v2 model dir via MINILM_FIXTURE_DIR"]
    fn embeds_unit_vector_from_fixture() {
        let dir = resolve_minilm_fixture_dir();
        let embedder = NativeEmbedder::load(&dir).expect("load native MiniLM embedder");
        assert_eq!(embedder.dimension(), DIM);
        let v = embedder.embed_sync("hello world").expect("embed");
        assert_eq!(v.len(), DIM, "embedding dimensionality");
        let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!(
            (norm - 1.0).abs() < 1e-3,
            "expected L2-normalized unit vector, got norm {norm}"
        );
        // Batch path agrees with the single path.
        let batch = embedder
            .embed_batch_sync(&["hello world", "a second sentence"])
            .expect("batch embed");
        assert_eq!(batch.len(), 2);
        assert_eq!(batch[0].len(), DIM);
        let cos: f32 = v.iter().zip(&batch[0]).map(|(a, b)| a * b).sum();
        assert!(
            cos > 0.999,
            "single vs batch embedding mismatch (cos {cos})"
        );
    }

    /// Bit-exact producer conformance proof for the frozen native `MiniLM`
    /// certificate. This is intentionally fixture-gated because CI does not
    /// provision the 90 MiB model bundle in ordinary unit-test lanes.
    #[test]
    #[ignore = "requires a verified all-MiniLM-L6-v2 model dir via MINILM_FIXTURE_DIR"]
    fn conformance_certificate_matches_fixture() {
        let dir = resolve_minilm_fixture_dir();
        let manifest = NativeEmbeddingModel::AllMiniLmL6V2
            .manifest()
            .expect("registered native MiniLM manifest");
        let expected_identity = manifest
            .declared_identity_bundle(QuantizationFormat::F32, "in-memory-f32-v1")
            .expect("derive registered native MiniLM identity");
        let trace = crate::native::certificate_trace::begin();
        let loaded = NativeEmbedder::load(&dir);
        if let Some(trace) = trace {
            trace.flush();
        }
        let embedder = loaded.expect("load native MiniLM embedder");
        assert_eq!(embedder.identity().unwrap(), &expected_identity);
        let texts = &frankensearch_embed::model_manifest::MODEL_CONFORMANCE_TEXTS_V1;
        let vectors = embedder
            .embed_batch_sync(texts)
            .expect("embed bounded conformance corpus");
        let observed = frankensearch_core::generation::GoldenVectorCertificateV1::from_exact_f32(
            texts, &vectors,
        )
        .expect("compute exact conformance certificate");
        let expected = manifest.execution.golden_vectors;
        assert_eq!(
            observed, expected,
            "native MiniLM output bits drifted from the registered producer certificate"
        );
    }

    fn cosine(left: &[f32], right: &[f32]) -> f32 {
        left.iter().zip(right).map(|(a, b)| a * b).sum()
    }

    /// Real multilingual proof against the immutable 12-layer fixture. The test
    /// covers native XLM-R/SentencePiece tokenization, exact topology admission,
    /// Chinese-to-English and English-to-Chinese retrieval, mixed code/text, and
    /// bit-exact repeatability.
    #[test]
    #[ignore = "requires a verified multilingual MiniLM model dir via MULTILINGUAL_MINILM_FIXTURE_DIR"]
    fn multilingual_fixture_proves_cross_language_retrieval_and_determinism() {
        let dir = resolve_multilingual_minilm_fixture_dir();
        let load_started = std::time::Instant::now();
        let embedder = NativeEmbedder::load_multilingual(&dir)
            .expect("load verified multilingual MiniLM embedder");
        let load_elapsed = load_started.elapsed();
        assert_eq!(embedder.dimension(), DIM);
        assert_eq!(embedder.id(), MULTILINGUAL_EMBEDDER_ID);
        assert_eq!(
            embedder.lock_model().expect("lock model").encoder_layers(),
            12
        );

        let chinese_ids = embedder
            .tokenize("如何修复数据库事务死锁？")
            .expect("tokenize Chinese query");
        assert!(
            chinese_ids.len() > 4,
            "native multilingual tokenizer collapsed Chinese input"
        );

        let texts = [
            "如何在 Rust 中处理任务取消和结构化并发？",
            "In Rust, structured concurrency keeps child tasks scoped and propagates cancellation safely.",
            "A sourdough starter needs flour, water, and a warm kitchen.",
            "How should a database transaction deadlock be resolved?",
            "数据库事务发生死锁时，应回滚其中一个事务，并按固定顺序重试锁操作。",
            "这份食谱介绍如何烤制苹果派和准备奶油馅料。",
            "修复 Rust async cancellation bug in worker_queue.rs",
            "worker_queue.rs 必须在 async 任务取消时归还 reservation，避免消息丢失。",
            "The watercolor landscape uses blue pigment and cold-press paper.",
        ];
        let first_started = std::time::Instant::now();
        let first = embedder
            .embed_batch_sync(&texts)
            .expect("embed multilingual retrieval fixture");
        let first_elapsed = first_started.elapsed();
        let repeat_started = std::time::Instant::now();
        let second = embedder
            .embed_batch_sync(&texts)
            .expect("repeat multilingual retrieval fixture");
        let repeat_elapsed = repeat_started.elapsed();
        assert_eq!(
            first, second,
            "native multilingual output must be bit-exact"
        );

        for (query, relevant, distractor, label) in [
            (0, 1, 2, "Chinese query to English discussion"),
            (3, 4, 5, "English query to Chinese discussion"),
            (6, 7, 8, "mixed Chinese/code query"),
        ] {
            let relevant_score = cosine(&first[query], &first[relevant]);
            let distractor_score = cosine(&first[query], &first[distractor]);
            assert!(
                relevant_score > distractor_score + 0.05,
                "{label} failed: relevant={relevant_score}, distractor={distractor_score}"
            );
        }

        let manifest = ModelArtifactManifestV1::multilingual_minilm_native_frankentorch()
            .expect("registered multilingual MiniLM manifest");
        let conformance_texts = &frankensearch_embed::model_manifest::MODEL_CONFORMANCE_TEXTS_V1;
        let conformance_started = std::time::Instant::now();
        let vectors = embedder
            .embed_batch_sync(conformance_texts)
            .expect("embed bounded conformance corpus");
        let conformance_elapsed = conformance_started.elapsed();
        let observed = frankensearch_core::generation::GoldenVectorCertificateV1::from_exact_f32(
            conformance_texts,
            &vectors,
        )
        .expect("compute exact multilingual conformance certificate");
        assert_eq!(observed, manifest.execution.golden_vectors);
        eprintln!(
            "multilingual_native_metrics load_ms={} first_9_ms={} repeat_9_ms={} conformance_4_ms={}",
            load_elapsed.as_millis(),
            first_elapsed.as_millis(),
            repeat_elapsed.as_millis(),
            conformance_elapsed.as_millis()
        );
    }

    fn batch_marker_vectors(batch: &[Vec<i64>]) -> Vec<Vec<f32>> {
        batch
            .iter()
            .map(|ids| {
                let marker = ids.first().map_or(-1.0, |id| {
                    f32::from(i16::try_from(*id).expect("small test document ID"))
                });
                vec![marker; DIM]
            })
            .collect()
    }

    #[test]
    fn streaming_token_batches_preserve_greedy_boundaries_and_document_order() {
        let texts = ["0", "2048", "1", "2047", "2049", "0", "1024", "1024", "1"];
        let mut groups = Vec::new();
        let output = embed_native_batches(
            &texts,
            "test",
            || Ok(()),
            |document, text| {
                Ok(vec![
                    i64::try_from(document).unwrap();
                    text.parse::<usize>().unwrap()
                ])
            },
            |batch| {
                groups.push(batch.iter().map(Vec::len).collect::<Vec<_>>());
                Ok(batch_marker_vectors(batch))
            },
        )
        .unwrap();
        assert_eq!(
            groups,
            vec![
                vec![0],
                vec![2048],
                vec![1, 2047],
                vec![2049],
                vec![0, 1024],
                vec![1024, 1],
            ]
        );
        let expected = [-1.0, 1.0, 2.0, 3.0, 4.0, -1.0, 6.0, 7.0, 8.0];
        assert_eq!(output.len(), expected.len());
        for (vector, expected) in output.iter().zip(expected) {
            assert_eq!(vector, &vec![expected; DIM]);
        }
    }

    #[test]
    fn native_tokenization_is_lazy_and_keeps_only_one_document_of_lookahead() {
        use std::cell::Cell;

        let encoded = Cell::new(0_usize);
        let consumed = Cell::new(0_usize);
        let mut first_forward_at = None;
        let output = embed_native_batches(
            &["text"; 64],
            "test",
            || Ok(()),
            |document, _| {
                encoded.set(encoded.get() + 1);
                assert!(encoded.get() - consumed.get() <= 5);
                Ok(vec![i64::try_from(document).unwrap(); 512])
            },
            |batch| {
                first_forward_at.get_or_insert_with(|| encoded.get());
                assert_eq!(batch.len(), 4);
                assert_eq!(batch.iter().map(Vec::len).sum::<usize>(), MAX_BATCH_TOKENS);
                consumed.set(consumed.get() + batch.len());
                Ok(batch_marker_vectors(batch))
            },
        )
        .unwrap();
        assert_eq!(
            first_forward_at,
            Some(5),
            "do not tokenize the full request first"
        );
        assert_eq!(encoded.get(), 64);
        assert_eq!(consumed.get(), 64);
        for (document, vector) in output.iter().enumerate() {
            assert_eq!(
                vector,
                &vec![f32::from(u16::try_from(document).unwrap()); DIM]
            );
        }
    }

    #[test]
    fn native_batch_tokenization_failure_does_not_return_a_completed_prefix() {
        use std::cell::Cell;

        let encoded = Cell::new(0_usize);
        let forwards = Cell::new(0_usize);
        let result = embed_native_batches(
            &["text"; 20],
            "test",
            || Ok(()),
            |document, _| {
                encoded.set(encoded.get() + 1);
                if document == 5 {
                    return Err(SearchError::EmbeddingFailed {
                        model: "test".to_owned(),
                        source: "tokenization failure sentinel".into(),
                    });
                }
                Ok(vec![i64::try_from(document).unwrap(); 512])
            },
            |batch| {
                forwards.set(forwards.get() + 1);
                Ok(batch_marker_vectors(batch))
            },
        );
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("tokenization failure sentinel")
        );
        assert_eq!(encoded.get(), 6);
        assert_eq!(forwards.get(), 1);
    }

    #[test]
    fn native_batch_shape_failures_stop_before_later_chunks_can_mask_them() {
        use std::cell::Cell;

        for malformed in 0..3 {
            let encoded = Cell::new(0_usize);
            let forwards = Cell::new(0_usize);
            let result = embed_native_batches(
                &["text"; 8],
                "test",
                || Ok(()),
                |document, _| {
                    encoded.set(encoded.get() + 1);
                    Ok(vec![i64::try_from(document).unwrap(); 512])
                },
                |batch| {
                    forwards.set(forwards.get() + 1);
                    let mut vectors = batch_marker_vectors(batch);
                    if forwards.get() == 1 {
                        match malformed {
                            0 => {
                                vectors.pop();
                            }
                            1 => vectors.push(vec![0.0; DIM]),
                            _ => {
                                vectors[0].pop();
                            }
                        }
                    } else if malformed == 0 {
                        // The old aggregate-only check would accept 3 + 5 rows.
                        vectors.push(vec![0.0; DIM]);
                    } else if malformed == 1 {
                        vectors.pop();
                    }
                    Ok(vectors)
                },
            );
            assert!(matches!(result, Err(SearchError::EmbeddingFailed { .. })));
            assert_eq!(forwards.get(), 1);
            assert_eq!(
                encoded.get(),
                5,
                "only the first chunk and its lookahead are read"
            );
        }
    }

    #[test]
    fn native_batch_cancellation_stops_before_more_tokenization_or_inference() {
        use std::cell::Cell;

        for cancel_at in [0, 1, 2] {
            let cancelled = Cell::new(cancel_at == 0);
            let encoded = Cell::new(0_usize);
            let forwards = Cell::new(0_usize);
            let result = embed_native_batches(
                &["text"; 12],
                "test",
                || {
                    if cancelled.get() {
                        Err(SearchError::Cancelled {
                            phase: "native.test".to_owned(),
                            reason: "cancelled at a synchronous boundary".to_owned(),
                        })
                    } else {
                        Ok(())
                    }
                },
                |document, _| {
                    encoded.set(encoded.get() + 1);
                    if cancel_at == 1 && document == 4 {
                        cancelled.set(true);
                    }
                    Ok(vec![i64::try_from(document).unwrap(); 512])
                },
                |batch| {
                    forwards.set(forwards.get() + 1);
                    if cancel_at == 2 {
                        cancelled.set(true);
                    }
                    Ok(batch_marker_vectors(batch))
                },
            );
            assert!(matches!(result, Err(SearchError::Cancelled { .. })));
            assert_eq!(encoded.get(), if cancel_at == 0 { 0 } else { 5 });
            assert_eq!(forwards.get(), usize::from(cancel_at == 2));
        }
        let empty = embed_native_batches(
            &[],
            "test",
            || Ok(()),
            |_, _| panic!("empty batch must not tokenize"),
            |_| panic!("empty batch must not run inference"),
        )
        .unwrap();
        assert!(empty.is_empty());
    }

    #[test]
    #[ignore = "requires verified native MiniLM assets via MINILM_FIXTURE_DIR; run optimized"]
    fn streaming_fixture_matches_the_previous_eager_partition_bit_for_bit() {
        let dir = resolve_minilm_fixture_dir();
        let long = "Search finds related documents across the library. ".repeat(100);
        let owned = (0..24)
            .map(|index| match index % 3 {
                0 => long.clone(),
                1 => "identifier fsvi_v2".to_owned(),
                _ => String::new(),
            })
            .collect::<Vec<_>>();
        let texts = owned.iter().map(String::as_str).collect::<Vec<_>>();
        for profile in [
            NativeEmbeddingModel::AllMiniLmL6V2,
            NativeEmbeddingModel::AllMiniLmL6V2F32,
        ] {
            let native = NativeEmbedder::load_model(&dir, profile).unwrap();
            let token_batches = texts
                .iter()
                .map(|text| native.tokenize(text).unwrap())
                .collect::<Vec<_>>();
            let mut expected = Vec::new();
            let mut model = native.lock_model().unwrap();
            let mut start = 0;
            let mut forwards = 0;
            while start < token_batches.len() {
                let mut end = start;
                let mut tokens = 0;
                while end < token_batches.len() {
                    let len = token_batches[end].len().max(1);
                    if end > start && tokens + len > MAX_BATCH_TOKENS {
                        break;
                    }
                    tokens += len;
                    end += 1;
                }
                expected.extend(model.embed_forward(&token_batches[start..end]).unwrap());
                forwards += 1;
                start = end;
            }
            drop(model);
            assert!(forwards > 1, "fixture must cross a real forward boundary");
            let actual = native.embed_batch_sync(&texts).unwrap();
            assert_eq!(actual.len(), expected.len());
            for (actual, expected) in actual.iter().zip(&expected) {
                assert_eq!(actual.len(), expected.len());
                assert!(
                    actual
                        .iter()
                        .zip(expected)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
            }
        }
    }
}
