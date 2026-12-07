//! Semantic embedder auto-detection and explicit control stack assembly.

use std::fmt::{self, Write as _};
#[cfg(all(
    feature = "download",
    any(feature = "model2vec", feature = "fastembed")
))]
use std::io::{self, IsTerminal, Write};
#[cfg(not(any(feature = "model2vec", feature = "fastembed")))]
use std::path::Path;
#[cfg(any(feature = "model2vec", feature = "fastembed"))]
use std::path::{Path, PathBuf};
use std::sync::Arc;
#[cfg(all(
    feature = "download",
    any(feature = "model2vec", feature = "fastembed")
))]
use std::sync::atomic::{AtomicU8, Ordering};
#[cfg(all(
    feature = "download",
    any(feature = "model2vec", feature = "fastembed")
))]
use std::time::Instant;

use asupersync::Cx;
#[cfg(all(
    feature = "download",
    any(feature = "model2vec", feature = "fastembed")
))]
use asupersync::sync::OnceCell;
// `warn` is needed unconditionally: `report_readiness` escalates a hash-only
// stack in every build, including the default `hash`-only one that compiles
// none of the model backends.
#[cfg(any(feature = "model2vec", feature = "fastembed"))]
use tracing::{debug, info, warn};
#[cfg(not(any(feature = "model2vec", feature = "fastembed")))]
use tracing::{info, warn};

use frankensearch_core::error::{SearchError, SearchResult};
use frankensearch_core::generation::EmbeddingIdentityBundleV1;
#[cfg(feature = "api")]
use frankensearch_core::generation::FrozenEmbeddingIdentityBundleV1;
#[cfg(all(
    feature = "download",
    any(feature = "model2vec", feature = "fastembed")
))]
use frankensearch_core::generation::QuantizationFormat;
use frankensearch_core::traits::{Embedder, IdentityBoundEmbedding, SearchFuture};
#[cfg(all(
    feature = "download",
    any(feature = "model2vec", feature = "fastembed")
))]
use frankensearch_core::traits::{ModelCategory, ModelTier};

#[cfg(all(feature = "download", feature = "fastembed"))]
use crate::fastembed_embedder::DEFAULT_DIMENSION as MINILM_DIMENSION;
#[cfg(feature = "fastembed")]
use crate::fastembed_embedder::{
    DEFAULT_HF_ID as MINILM_HF_ID, DEFAULT_MODEL_NAME as MINILM_MODEL_NAME, FastEmbedEmbedder,
};
#[cfg(all(
    feature = "download",
    any(feature = "model2vec", feature = "fastembed")
))]
use crate::model_download::{DownloadProgress, ModelDownloader};
#[cfg(all(
    feature = "download",
    any(feature = "model2vec", feature = "fastembed")
))]
use crate::model_manifest::ModelArtifactManifestV1;
#[cfg(any(feature = "model2vec", feature = "fastembed"))]
use crate::model_manifest::ModelManifest;
#[cfg(feature = "model2vec")]
use crate::model_manifest::VerifiedModelArtifactsV1;
#[cfg(all(
    feature = "download",
    any(feature = "model2vec", feature = "fastembed")
))]
use crate::model_manifest::{
    ConsentSource, DownloadConsent, ModelLifecycle, resolve_download_consent,
};
#[cfg(any(feature = "model2vec", feature = "fastembed"))]
use crate::model_registry::embedder_candidate_directories;
#[cfg(all(
    feature = "download",
    any(feature = "model2vec", feature = "fastembed")
))]
use crate::model_registry::ensure_model_storage_layout_checked;
#[cfg(feature = "model2vec")]
use crate::model2vec_embedder::{Model2VecEmbedder, RegisteredModel2Vec};

#[cfg(feature = "model2vec")]
const POTION_MODEL_NAME: &str = "potion-multilingual-128M";
#[cfg(feature = "model2vec")]
const POTION_HF_ID: &str = "minishlab/potion-multilingual-128M";
#[cfg(all(feature = "download", feature = "model2vec"))]
const POTION_DIMENSION: usize = 256;
const OFFLINE_ENV: &str = "FRANKENSEARCH_OFFLINE";
#[cfg(all(
    feature = "download",
    any(feature = "model2vec", feature = "fastembed")
))]
const PROGRESS_BAR_WIDTH: usize = 30;

/// Availability classification for two-tier search.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TwoTierAvailability {
    /// Fast + quality embedders available.
    Full,
    /// Semantic fast embedder available, no quality tier.
    FastOnly,
    /// Explicit non-semantic hash control stack.
    HashOnly,
}

impl TwoTierAvailability {
    /// Whether this availability level represents a degraded state.
    #[must_use]
    pub const fn is_degraded(self) -> bool {
        matches!(self, Self::FastOnly | Self::HashOnly)
    }

    /// Human-readable summary of what is missing at this availability level.
    #[must_use]
    pub const fn degradation_summary(self) -> Option<&'static str> {
        match self {
            Self::Full => None,
            Self::FastOnly => Some(
                "Quality model unavailable: search will return fast-tier results only (no refinement phase).",
            ),
            Self::HashOnly => Some(
                "No semantic models available: hash control embeddings are not semantic search.",
            ),
        }
    }
}

impl fmt::Display for TwoTierAvailability {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Full => write!(f, "full (fast + quality)"),
            Self::FastOnly => write!(f, "degraded (fast-only, no quality refinement)"),
            Self::HashOnly => write!(f, "minimal (hash-only, no semantic search)"),
        }
    }
}

/// Diagnostic information about model availability for user-facing messages.
///
/// Provides actionable guidance when models are missing, including cache paths,
/// download URLs, and environment variable hints.
#[derive(Debug, Clone)]
pub struct ModelAvailabilityDiagnostic {
    /// Current availability classification.
    pub availability: TwoTierAvailability,
    /// Resolved model cache directory path.
    pub cache_dir: std::path::PathBuf,
    /// Whether the system is in offline mode.
    pub offline: bool,
    /// Fast-tier model status.
    pub fast_status: ModelStatus,
    /// Quality-tier model status.
    pub quality_status: ModelStatus,
    /// Suggestions for the user to resolve degraded state.
    pub suggestions: Vec<String>,
}

/// Status of an individual model tier.
#[derive(Debug, Clone)]
pub enum ModelStatus {
    /// Model is loaded and ready.
    Ready {
        /// Model identifier.
        id: String,
    },
    /// Model files not found locally.
    NotFound {
        /// Model name that was searched for.
        model_name: String,
        /// `HuggingFace` repository URL for manual download.
        hf_repo_url: String,
        /// Paths that were searched.
        searched_paths: Vec<std::path::PathBuf>,
    },
    /// Download was blocked by policy (offline mode or consent denied).
    DownloadBlocked {
        /// Model name.
        model_name: String,
        /// Reason download was blocked.
        reason: String,
    },
    /// Feature not compiled in.
    FeatureDisabled {
        /// The feature flag that would enable this tier.
        feature_flag: String,
    },
    /// Hash control embedder is present; this is not a semantic model.
    HashFallback,
}

impl fmt::Display for ModelAvailabilityDiagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "Model availability: {}", self.availability)?;
        writeln!(f, "Cache directory: {}", self.cache_dir.display())?;
        if self.offline {
            writeln!(f, "Mode: OFFLINE (FRANKENSEARCH_OFFLINE=1)")?;
        }
        writeln!(f)?;
        writeln!(f, "Fast tier:    {}", self.fast_status)?;
        writeln!(f, "Quality tier: {}", self.quality_status)?;
        if !self.suggestions.is_empty() {
            writeln!(f)?;
            writeln!(f, "To resolve:")?;
            for suggestion in &self.suggestions {
                writeln!(f, "  - {suggestion}")?;
            }
        }
        Ok(())
    }
}

impl fmt::Display for ModelStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Ready { id } => write!(f, "ready ({id})"),
            Self::NotFound {
                model_name,
                hf_repo_url,
                ..
            } => {
                write!(f, "NOT FOUND ({model_name}) — download from {hf_repo_url}")
            }
            Self::DownloadBlocked { model_name, reason } => {
                write!(f, "BLOCKED ({model_name}): {reason}")
            }
            Self::FeatureDisabled { feature_flag } => {
                write!(f, "DISABLED (compile with --features {feature_flag})")
            }
            Self::HashFallback => write!(f, "hash control (not a semantic model)"),
        }
    }
}

/// Resolved fast/quality embedder stack for progressive search.
#[derive(Clone)]
pub struct EmbedderStack {
    fast: Arc<dyn Embedder>,
    quality: Option<Arc<dyn Embedder>>,
    availability: TwoTierAvailability,
}

impl fmt::Debug for EmbedderStack {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let fast_identity = self.fast.identity().map_or_else(
            |_| "unverifiable".to_owned(),
            EmbeddingIdentityBundleV1::fingerprint,
        );
        let quality_identity = self.quality.as_ref().map(|embedder| {
            embedder.identity().map_or_else(
                |_| "unverifiable".to_owned(),
                EmbeddingIdentityBundleV1::fingerprint,
            )
        });
        f.debug_struct("EmbedderStack")
            .field("availability", &self.availability)
            .field("fast_category", &self.fast.category())
            .field("fast_dim", &self.fast.dimension())
            .field("fast_identity", &fast_identity)
            .field(
                "quality_category",
                &self.quality.as_ref().map(|embedder| embedder.category()),
            )
            .field("quality_identity", &quality_identity)
            .finish()
    }
}

fn classify_stack_availability(
    fast: &dyn Embedder,
    quality: Option<&dyn Embedder>,
) -> TwoTierAvailability {
    if !fast.is_semantic() {
        TwoTierAvailability::HashOnly
    } else if quality.is_some_and(Embedder::is_semantic) {
        TwoTierAvailability::Full
    } else {
        TwoTierAvailability::FastOnly
    }
}

#[derive(Clone, Copy)]
struct DetectionRoots<'a> {
    // Installed models bundled alongside an index take priority for that corpus.
    index: Option<&'a Path>,
    // None selects normal shared model discovery and the shared acquisition cache.
    configured: Option<&'a Path>,
}

impl DetectionRoots<'_> {
    fn installed(
        self,
        detect: impl Fn(Option<&Path>) -> Option<Arc<dyn Embedder>>,
    ) -> Option<Arc<dyn Embedder>> {
        self.index
            .and_then(|path| detect(Some(path)))
            .or_else(|| detect(self.configured))
    }
}

impl EmbedderStack {
    /// Build from explicit parts.
    ///
    /// Availability follows embedder identity, not slot occupancy: two hash
    /// control embedders are [`TwoTierAvailability::HashOnly`], not `Full`.
    #[must_use]
    pub fn from_parts(fast: Arc<dyn Embedder>, quality: Option<Arc<dyn Embedder>>) -> Self {
        let availability = classify_stack_availability(fast.as_ref(), quality.as_deref());
        Self {
            fast,
            quality,
            availability,
        }
    }

    /// Auto-detect best available embedders from default search paths.
    ///
    /// A stack requires a semantic fast producer. If neither a verified local
    /// model nor a policy-authorized lazy semantic loader is available, detection
    /// returns an error. Hash controls require [`Self::from_parts`].
    ///
    /// # Errors
    ///
    /// Returns `SearchError::EmbedderUnavailable` when no semantic fast embedder is available.
    pub fn auto_detect() -> SearchResult<Self> {
        Self::auto_detect_with(None)
    }

    /// Auto-detect embedders with an optional explicit model root override.
    ///
    /// The quality tier is resolved only after the semantic fast tier is
    /// admitted. Use [`Self::auto_detect_quality_with_options`] to resolve an
    /// independent quality-only producer.
    ///
    /// # Errors
    ///
    /// Returns `SearchError::EmbedderUnavailable` when no semantic fast embedder is available.
    pub fn auto_detect_with(model_root: Option<&Path>) -> SearchResult<Self> {
        Self::auto_detect_with_options(model_root, &DetectOptions::default())
    }

    /// Auto-detect and refuse a hash-only stack.
    ///
    /// Like [`Self::auto_detect`], this requires a semantic fast producer.
    /// Hash controls remain available only through [`Self::from_parts`].
    ///
    /// # Errors
    ///
    /// Returns [`SearchError::EmbedderUnavailable`] when no semantic model is
    /// present.
    pub fn auto_detect_semantic() -> SearchResult<Self> {
        Self::auto_detect()?.require_semantic()
    }

    /// Like [`Self::auto_detect_with`], then [`Self::require_semantic`].
    ///
    /// # Errors
    ///
    /// Returns [`SearchError::EmbedderUnavailable`] when no semantic model is
    /// present.
    pub fn auto_detect_semantic_with(model_root: Option<&Path>) -> SearchResult<Self> {
        Self::auto_detect_with(model_root)?.require_semantic()
    }

    /// Like [`Self::auto_detect_with_options`], then [`Self::require_semantic`].
    ///
    /// Hosts that already have an explicit offline/remote policy should use
    /// this instead of detecting a hash-only stack and discarding it later.
    ///
    /// # Errors
    ///
    /// Returns [`SearchError::EmbedderUnavailable`] when no semantic model is
    /// present, plus the same policy errors as
    /// [`Self::auto_detect_with_options`].
    pub fn auto_detect_semantic_with_options(
        model_root: Option<&Path>,
        options: &DetectOptions,
    ) -> SearchResult<Self> {
        Self::auto_detect_with_options(model_root, options)?.require_semantic()
    }

    /// Detect only the fast tier and refuse a hash-only result.
    ///
    /// A host whose read path never consults a quality tier (the `fsfs` CLI
    /// serves one fast-tier vector generation) must not pay for opening the
    /// quality model on every process start: on the registered stack that is
    /// an ONNX session load worth hundreds of milliseconds per invocation.
    /// This resolves the same offline/remote policy as
    /// [`Self::auto_detect_with_options`], constructs the fast tier only, and
    /// applies [`Self::require_semantic`]. The returned stack reports
    /// [`TwoTierAvailability::FastOnly`] and has no quality embedder; callers
    /// that later need the quality tier resolve it separately.
    ///
    /// # Errors
    ///
    /// Returns [`SearchError::EmbedderUnavailable`] when no semantic fast
    /// model is present (hash control is refused), plus the same policy errors
    /// as [`Self::auto_detect_with_options`].
    pub fn auto_detect_fast_semantic_with_options(
        model_root: Option<&Path>,
        options: &DetectOptions,
    ) -> SearchResult<Self> {
        let remote_env = RemoteIntentEnv::from_environment();
        let (offline, _remote) = resolve_remote_intent(*options, &remote_env)?;

        #[cfg(all(
            feature = "download",
            any(feature = "model2vec", feature = "fastembed")
        ))]
        let fast = {
            let policy = download_policy_from_environment(offline);
            detect_fast_embedder(model_root)
                .or_else(|| maybe_lazy_fast_embedder(model_root, policy))
        };
        #[cfg(not(all(
            feature = "download",
            any(feature = "model2vec", feature = "fastembed")
        )))]
        let fast = detect_fast_embedder(model_root);

        let fast = fast.ok_or_else(|| missing_fast_semantic_error(model_root, offline))?;
        let stack = Self::from_parts(fast, None);
        stack.report_readiness();
        stack.require_semantic()
    }

    /// Verify the installed default fast producer without loading its weights.
    ///
    /// This uses the same policy gate and candidate order as
    /// [`Self::auto_detect_fast_semantic_with_options`], but only verifies the
    /// actual artifacts and their native execution identity. It returns the
    /// selected directory, complete identity, and sealed artifact proof for
    /// replay checks against a stored producer revision.
    /// It never downloads a missing model or substitutes a lazy embedder's
    /// declared identity for verified artifacts. Inference still requires the
    /// normal model loader and its execution checks.
    ///
    /// # Errors
    ///
    /// Returns the same policy errors as [`Self::auto_detect_with_options`], or
    /// [`SearchError::EmbedderUnavailable`] when no candidate can be verified.
    #[cfg(feature = "model2vec")]
    pub fn verify_fast_semantic_identity_with_options(
        model_root: Option<&Path>,
        options: &DetectOptions,
    ) -> SearchResult<(PathBuf, EmbeddingIdentityBundleV1, VerifiedModelArtifactsV1)> {
        let remote_env = RemoteIntentEnv::from_environment();
        let (offline, _) = resolve_remote_intent(*options, &remote_env)?;
        let registration = RegisteredModel2Vec::potion_128m()?;
        for candidate in fast_model_candidate_directories(model_root) {
            if !missing_manifest_files(registration.download_manifest(), &candidate).is_empty() {
                continue;
            }
            if let Ok((identity, verified)) = registration.verify_identity_for_replay(&candidate) {
                return Ok((candidate, identity, verified));
            }
        }

        // Keep the ordinary detection refusal and its provisioning guidance
        // without constructing a hash control or depending on the hash feature.
        Err(missing_fast_semantic_error(model_root, offline))
    }

    /// Detect only the quality tier under caller-supplied policy.
    ///
    /// The complement of [`Self::auto_detect_fast_semantic_with_options`]:
    /// a host that already holds its fast embedder and now needs the quality
    /// model (to build or refine against a quality-tier generation) must not
    /// re-open the fast model to get it. Returns `None` when no quality
    /// model is present or admissible under the effective offline policy;
    /// a hash control embedder is never returned as a quality tier.
    ///
    /// # Errors
    ///
    /// Returns the same policy errors as [`Self::auto_detect_with_options`]
    /// (offline/remote intent resolution).
    pub fn auto_detect_quality_with_options(
        model_root: Option<&Path>,
        options: &DetectOptions,
    ) -> SearchResult<Option<Arc<dyn Embedder>>> {
        let remote_env = RemoteIntentEnv::from_environment();
        let (offline, remote) = resolve_remote_intent(*options, &remote_env)?;

        #[cfg(all(
            feature = "download",
            any(feature = "model2vec", feature = "fastembed")
        ))]
        let quality = {
            let policy = download_policy_from_environment(offline);
            detect_quality_embedder(model_root)
                .or_else(|| maybe_lazy_quality_embedder(model_root, policy))
                .or(remote)
        };
        #[cfg(not(all(
            feature = "download",
            any(feature = "model2vec", feature = "fastembed")
        )))]
        let quality = {
            let _ = offline;
            detect_quality_embedder(model_root).or(remote)
        };

        Ok(quality.filter(|embedder| embedder.is_semantic()))
    }

    /// Fail closed when this stack has no semantic fast embedder.
    ///
    /// Hash remains available via [`Self::from_parts`]. This method is the
    /// typed refusal for explicitly assembled stacks; automatic detection
    /// already requires a semantic fast producer.
    ///
    /// # Errors
    ///
    /// Returns [`SearchError::EmbedderUnavailable`] for a hash-only stack.
    pub fn require_semantic(self) -> SearchResult<Self> {
        if matches!(self.availability, TwoTierAvailability::HashOnly) {
            return Err(self.semantic_unavailable_error());
        }
        Ok(self)
    }

    fn semantic_unavailable_error(&self) -> SearchError {
        SearchError::EmbedderUnavailable {
            model: "semantic".to_owned(),
            reason: self.degradation_message().unwrap_or_else(|| {
                "no semantic model; hash-only stacks are not a working search engine".to_owned()
            }),
        }
    }

    /// Auto-detect embedders under caller-supplied policy (bd-p6z6.2).
    ///
    /// Callers (fsfs config, library hosts) pass policy EXPLICITLY instead
    /// of relying on process environment: `options.offline = Some(true)`
    /// forbids model downloads and remote provider construction for this
    /// detection regardless of `FRANKENSEARCH_OFFLINE`, and `Some(false)`
    /// ignores the env variable entirely — environment cannot silently change
    /// library semantics when the caller states intent. `None` fields defer to
    /// the environment, preserving `auto_detect_with` behavior. Detection
    /// itself never prompts: interactive consent is a product-surface concern.
    ///
    /// # Errors
    ///
    /// Returns `SearchError::EmbedderUnavailable` when no semantic fast
    /// embedder is available or explicit remote intent is prohibited by the
    /// effective offline policy, and `SearchError::UnverifiableRemoteSpace`
    /// when explicit remote configuration cannot be verified. Returns
    /// `SearchError::InvalidConfig` when a deferred
    /// `FRANKENSEARCH_OFFLINE` value is not a recognized boolean flag.
    pub fn auto_detect_with_options(
        model_root: Option<&Path>,
        options: &DetectOptions,
    ) -> SearchResult<Self> {
        Self::detect_at_roots(
            DetectionRoots {
                index: None,
                configured: model_root,
            },
            options,
        )
    }

    /// Resolve producers for an index build. With no explicit model root,
    /// each tier tries installed models alongside the corpus and then normal
    /// shared model discovery. An explicit root limits local discovery to that
    /// root. Allowed deferred acquisition uses the configured or shared cache.
    ///
    /// # Errors
    ///
    /// Returns the same model and policy errors as [`Self::auto_detect_with_options`].
    pub fn auto_detect_for_index(
        index_dir: &Path,
        model_root: Option<&Path>,
        options: &DetectOptions,
    ) -> SearchResult<Self> {
        let roots = DetectionRoots {
            index: model_root.is_none().then_some(index_dir),
            configured: model_root,
        };
        Self::detect_at_roots(roots, options)?.require_semantic()
    }

    fn detect_at_roots(roots: DetectionRoots<'_>, options: &DetectOptions) -> SearchResult<Self> {
        let remote_env = RemoteIntentEnv::from_environment();
        let (offline, remote) = resolve_remote_intent(*options, &remote_env)?;

        #[cfg(all(
            feature = "download",
            any(feature = "model2vec", feature = "fastembed")
        ))]
        {
            let policy = download_policy_from_environment(offline);
            Self::auto_detect_with_policy(roots, policy, remote)
        }
        #[cfg(not(all(
            feature = "download",
            any(feature = "model2vec", feature = "fastembed")
        )))]
        {
            Self::auto_detect_with_policy(roots, offline, remote)
        }
    }

    #[cfg(all(
        feature = "download",
        any(feature = "model2vec", feature = "fastembed")
    ))]
    fn auto_detect_with_policy(
        roots: DetectionRoots<'_>,
        policy: DownloadPolicy,
        remote: Option<Arc<dyn Embedder>>,
    ) -> SearchResult<Self> {
        let model_root = roots.configured;
        let fast = roots
            .installed(detect_fast_embedder)
            .or_else(|| maybe_lazy_fast_embedder(model_root, policy))
            .ok_or_else(|| missing_fast_semantic_error(model_root, policy.offline))?;
        // A quality model cannot make a missing fast tier semantic. Admit the
        // required producer before paying for unrelated quality-model startup.
        let quality = roots
            .installed(detect_quality_embedder)
            .or_else(|| maybe_lazy_quality_embedder(model_root, policy))
            .or(remote);

        let stack = Self::from_parts(fast, quality);
        stack.report_readiness();
        Ok(stack)
    }

    #[cfg(not(all(
        feature = "download",
        any(feature = "model2vec", feature = "fastembed")
    )))]
    fn auto_detect_with_policy(
        roots: DetectionRoots<'_>,
        offline: bool,
        remote: Option<Arc<dyn Embedder>>,
    ) -> SearchResult<Self> {
        let fast = roots
            .installed(detect_fast_embedder)
            .ok_or_else(|| missing_fast_semantic_error(roots.configured, offline))?;
        let quality = roots.installed(detect_quality_embedder).or(remote);

        let stack = Self::from_parts(fast, quality);
        stack.report_readiness();
        Ok(stack)
    }

    /// Report what auto-detection actually produced.
    ///
    /// A `HashOnly` stack is not a working semantic search engine. FNV-1a
    /// vectors carry no meaning, and [`TwoTierSearcher`] treats a shipped hash
    /// fast-embedder as a reason to skip the vector arm outright — so the
    /// caller receives an ordinary-looking `Ok` holding lexical-only results.
    /// Announcing that at `info!` is precisely how "semantic search never
    /// works" reaches users as silence, so it is escalated to `warn!` and
    /// carries a bounded reason code. The richer
    /// [`degradation_message`](Self::degradation_message) remains available to
    /// an explicit user-facing diagnostics surface because it includes the
    /// configured model-cache path and must not enter structured logs.
    ///
    /// [`TwoTierSearcher`]: https://docs.rs/frankensearch/latest/frankensearch/struct.TwoTierSearcher.html
    fn report_readiness(&self) {
        let fast_identity = self.fast.identity().map_or_else(
            |_| "unverifiable".to_owned(),
            EmbeddingIdentityBundleV1::fingerprint,
        );
        let quality_identity = self.quality.as_ref().map(|embedder| {
            embedder.identity().map_or_else(
                |_| "unverifiable".to_owned(),
                EmbeddingIdentityBundleV1::fingerprint,
            )
        });
        let quality_category = self.quality.as_ref().map(|embedder| embedder.category());
        if matches!(self.availability, TwoTierAvailability::HashOnly) {
            warn!(
                availability = ?self.availability,
                fast_category = ?self.fast.category(),
                fast_identity = %fast_identity,
                quality_category = ?quality_category,
                quality_identity = ?quality_identity,
                reason = "no-semantic-model",
                "SEMANTIC SEARCH UNAVAILABLE: no embedding model was found, so \
                 retrieval fell back to non-semantic hash vectors. Vector search \
                 will not return meaningful results until a model is installed."
            );
            return;
        }
        info!(
            availability = ?self.availability,
            fast_category = ?self.fast.category(),
            fast_identity = %fast_identity,
            quality_category = ?quality_category,
            quality_identity = ?quality_identity,
            "embedder stack ready"
        );
    }

    /// Apply MRL-style dimensionality reduction where supported.
    ///
    /// # Errors
    ///
    /// Returns `SearchError::InvalidConfig` when `target_dim` is zero.
    pub fn with_mrl_target_dim(mut self, target_dim: usize) -> SearchResult<Self> {
        if target_dim == 0 {
            return Err(SearchError::InvalidConfig {
                field: "target_dim".to_owned(),
                value: "0".to_owned(),
                reason: "target dimension must be at least 1".to_owned(),
            });
        }

        self.fast = maybe_wrap_mrl(self.fast.clone(), target_dim)?;
        self.quality = self
            .quality
            .clone()
            .map(|embedder| maybe_wrap_mrl(embedder, target_dim))
            .transpose()?;
        self.availability =
            classify_stack_availability(self.fast.as_ref(), self.quality.as_deref());
        Ok(self)
    }

    /// Wrap the stack's fast and optional quality embedders in
    /// [`CoalescingEmbedder`](crate::CoalescingEmbedder) handles bound to each
    /// tier's verified [`EmbeddingIdentityBundleV1`], returning the wrapped
    /// stack alongside the caller-driven dispatchers.
    ///
    /// # Errors
    ///
    /// Returns an error if `cx` is cancelled, `config`/`limits` are invalid, or
    /// either tier's identity bundle cannot be verified for in-memory f32
    /// coalescing.
    pub fn into_coalescing(
        self,
        cx: &frankensearch_core::Cx,
        config: crate::batch_coalescer::CoalescerConfig,
        limits: crate::batch_coalescer::CoalescerLimits,
    ) -> SearchResult<(
        Self,
        crate::coalescing_embedder::CoalescingDispatcher,
        Option<crate::coalescing_embedder::CoalescingDispatcher>,
    )> {
        let fast_identity = self.fast.identity()?.clone();
        let (fast_coalescing, fast_dispatcher) =
            crate::coalescing_embedder::CoalescingEmbedder::new(
                cx,
                Arc::clone(&self.fast),
                fast_identity,
                config.clone(),
                limits,
            )?;
        let (quality_arc, quality_dispatcher) = if let Some(quality) = self.quality {
            let quality_identity = quality.identity()?.clone();
            let (quality_coalescing, dispatcher) =
                crate::coalescing_embedder::CoalescingEmbedder::new(
                    cx,
                    quality,
                    quality_identity,
                    config,
                    limits,
                )?;
            let arc: Arc<dyn Embedder> = Arc::new(quality_coalescing);
            (Some(arc), Some(dispatcher))
        } else {
            (None, None)
        };
        let fast_arc: Arc<dyn Embedder> = Arc::new(fast_coalescing);
        let stack = Self::from_parts(fast_arc, quality_arc);
        Ok((stack, fast_dispatcher, quality_dispatcher))
    }

    /// Wrap the stack's fast and optional quality embedders in self-driving
    /// [`CoalescingEmbedder::new_auto`](crate::CoalescingEmbedder::new_auto)
    /// handles bound to each tier's verified [`EmbeddingIdentityBundleV1`].
    ///
    /// Unlike [`Self::into_coalescing`], concurrent callers of `embed_bound`
    /// automatically elect a leader to dispatch batches with zero idle wait
    /// when concurrency is 1.
    ///
    /// # Errors
    ///
    /// Returns an error if `cx` is cancelled, `config`/`limits` are invalid, or
    /// either tier's identity bundle cannot be verified for in-memory f32
    /// coalescing.
    pub fn with_auto_coalescing(
        self,
        cx: &frankensearch_core::Cx,
        config: crate::batch_coalescer::CoalescerConfig,
        limits: crate::batch_coalescer::CoalescerLimits,
    ) -> SearchResult<Self> {
        let (stack, fast_dispatcher, quality_dispatcher) =
            self.into_coalescing(cx, config, limits)?;
        let fast_auto: Arc<dyn Embedder> = Arc::new(fast_dispatcher.into_auto_embedder());
        let quality_auto = quality_dispatcher.map(|dispatcher| {
            let arc: Arc<dyn Embedder> = Arc::new(dispatcher.into_auto_embedder());
            arc
        });
        let _ = stack;
        Ok(Self::from_parts(fast_auto, quality_auto))
    }

    /// Fast embedder reference.
    #[must_use]
    pub fn fast(&self) -> &dyn Embedder {
        self.fast.as_ref()
    }

    /// Fast embedder alias for API compatibility.
    #[must_use]
    pub fn fast_embedder(&self) -> &dyn Embedder {
        self.fast()
    }

    /// Cloned fast embedder handle.
    #[must_use]
    pub fn fast_arc(&self) -> Arc<dyn Embedder> {
        self.fast.clone()
    }

    /// Optional quality embedder reference.
    #[must_use]
    pub fn quality(&self) -> Option<&dyn Embedder> {
        self.quality.as_deref()
    }

    /// Optional quality embedder alias for API compatibility.
    #[must_use]
    pub fn quality_embedder(&self) -> Option<&dyn Embedder> {
        self.quality()
    }

    /// Cloned quality embedder handle.
    #[must_use]
    pub fn quality_arc(&self) -> Option<Arc<dyn Embedder>> {
        self.quality.clone()
    }

    /// Availability state.
    #[must_use]
    pub const fn availability(&self) -> TwoTierAvailability {
        self.availability
    }

    /// Generate a user-facing diagnostic report about model availability.
    ///
    /// Includes actionable suggestions for resolving degraded states:
    /// cache directory paths, manual download URLs, environment variable hints.
    #[allow(clippy::too_many_lines)]
    #[must_use]
    pub fn diagnose(&self) -> ModelAvailabilityDiagnostic {
        let cache_dir = crate::model_cache::resolve_cache_root();
        let offline = std::env::var("FRANKENSEARCH_OFFLINE")
            .ok()
            .as_deref()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));

        let fast_status = if self.fast.is_semantic() {
            ModelStatus::Ready {
                id: self.fast.id().to_owned(),
            }
        } else {
            ModelStatus::HashFallback
        };

        #[allow(clippy::option_if_let_else)] // cfg blocks in else arm prevent map_or_else
        let quality_status = if let Some(ref quality) = self.quality {
            ModelStatus::Ready {
                id: quality.id().to_owned(),
            }
        } else {
            #[cfg(feature = "fastembed")]
            {
                if offline {
                    ModelStatus::DownloadBlocked {
                        model_name: "all-MiniLM-L6-v2".to_owned(),
                        reason: "FRANKENSEARCH_OFFLINE=1 disables auto-download".to_owned(),
                    }
                } else {
                    ModelStatus::NotFound {
                        model_name: "all-MiniLM-L6-v2".to_owned(),
                        hf_repo_url:
                            "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2"
                                .to_owned(),
                        searched_paths: vec![cache_dir.join("all-MiniLM-L6-v2")],
                    }
                }
            }
            #[cfg(not(feature = "fastembed"))]
            {
                ModelStatus::FeatureDisabled {
                    feature_flag: "fastembed".to_owned(),
                }
            }
        };

        let mut suggestions = Vec::new();
        if self.availability.is_degraded() {
            #[cfg(not(feature = "bundled-default-models"))]
            if offline {
                suggestions.push(
                    "Unset FRANKENSEARCH_OFFLINE to allow automatic model downloads.".to_owned(),
                );
            }
            suggestions.push(format!(
                "Set FRANKENSEARCH_MODEL_DIR to point to a pre-populated model cache (current: {}).",
                cache_dir.display()
            ));

            if matches!(self.availability, TwoTierAvailability::HashOnly) {
                #[cfg(all(feature = "bundled-default-models", feature = "model2vec"))]
                suggestions.push(
                    "Default semantic models are bundled in fsfs. If still unavailable, ensure the model cache path is writable and run `fsfs status`."
                        .to_owned(),
                );
                #[cfg(feature = "model2vec")]
                #[cfg(not(feature = "bundled-default-models"))]
                suggestions.push(
                    "Download potion-multilingual-128M from https://huggingface.co/minishlab/potion-multilingual-128M and place in cache dir."
                        .to_owned(),
                );
                #[cfg(not(feature = "model2vec"))]
                suggestions.push(
                    "Compile with --features model2vec to enable the fast semantic tier."
                        .to_owned(),
                );
            }
            if self.quality.is_none() {
                #[cfg(all(feature = "bundled-default-models", feature = "fastembed"))]
                suggestions.push(
                    "Quality model should be bundled by default. Check cache permissions and verify `all-MiniLM-L6-v2` exists under the model directory."
                        .to_owned(),
                );
                #[cfg(feature = "fastembed")]
                #[cfg(not(feature = "bundled-default-models"))]
                suggestions.push(
                    "Download all-MiniLM-L6-v2 from https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2 and place in cache dir."
                        .to_owned(),
                );
                #[cfg(not(feature = "fastembed"))]
                suggestions.push(
                    "Compile with --features fastembed to enable the quality semantic tier."
                        .to_owned(),
                );
            }
            #[cfg(not(feature = "bundled-default-models"))]
            suggestions.push(
                "For air-gapped environments: run `fsfs download-models --output ./models/` on a networked machine, then copy to target."
                    .to_owned(),
            );
            #[cfg(feature = "bundled-default-models")]
            suggestions.push(
                "Optional: use `fsfs download-models` only when you want alternate semantic models beyond the bundled defaults."
                    .to_owned(),
            );
        }

        ModelAvailabilityDiagnostic {
            availability: self.availability,
            cache_dir,
            offline,
            fast_status,
            quality_status,
            suggestions,
        }
    }

    /// Returns a user-facing message if operating in a degraded mode, or `None` if fully available.
    #[must_use]
    pub fn degradation_message(&self) -> Option<String> {
        if !self.availability.is_degraded() {
            return None;
        }

        let diag = self.diagnose();
        let mut msg = String::new();
        if let Some(summary) = self.availability.degradation_summary() {
            msg.push_str(summary);
            msg.push('\n');
        }
        let _ = writeln!(msg, "Model cache: {}", diag.cache_dir.display());
        if diag.offline {
            msg.push_str("Offline mode: enabled (FRANKENSEARCH_OFFLINE=1)\n");
        }
        if !diag.suggestions.is_empty() {
            if matches!(self.availability, TwoTierAvailability::HashOnly) {
                msg.push_str(
                    "\nTo enable semantic search (installing a model cannot repair a hash-written index):\n",
                );
            } else {
                msg.push_str("\nTo improve search quality:\n");
            }
            for suggestion in &diag.suggestions {
                let _ = writeln!(msg, "  - {suggestion}");
            }
        }
        Some(msg)
    }
}

/// MRL dimension reduction wrapper.
///
/// Bound inference retains the source identity captured at construction and
/// validates the provider's complete response before canonical truncation. A
/// projection cannot launder a foreign producer or discard malformed tail
/// coordinates. Raw inference retains the provider's truncation hook; bound
/// inference uses the core prefix projection named by its identity contract.
pub struct DimReduceEmbedder {
    inner: Arc<dyn Embedder>,
    target_dim: usize,
    id: String,
    model_name: String,
    identity: EmbeddingIdentityBundleV1,
    source_identity: EmbeddingIdentityBundleV1,
}

impl fmt::Debug for DimReduceEmbedder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DimReduceEmbedder")
            .field("target_dim", &self.target_dim)
            .field("identity", &self.identity.fingerprint())
            .finish_non_exhaustive()
    }
}

impl DimReduceEmbedder {
    /// Create a dimension-reduced view of an embedder.
    ///
    /// # Errors
    ///
    /// Returns `SearchError::InvalidConfig` when requested dimension is invalid,
    /// or a typed identity error when the source contract is not native f32 or
    /// disagrees with the provider's dimensionality.
    pub fn new(inner: Arc<dyn Embedder>, target_dim: usize) -> SearchResult<Self> {
        if target_dim == 0 {
            return Err(SearchError::InvalidConfig {
                field: "target_dim".to_owned(),
                value: "0".to_owned(),
                reason: "target dimension must be at least 1".to_owned(),
            });
        }
        if target_dim > inner.dimension() {
            return Err(SearchError::InvalidConfig {
                field: "target_dim".to_owned(),
                value: target_dim.to_string(),
                reason: format!(
                    "target dimension cannot exceed embedder dimension {}",
                    inner.dimension()
                ),
            });
        }
        if !inner.supports_mrl() {
            return Err(SearchError::InvalidConfig {
                field: "embedder.supports_mrl".to_owned(),
                value: inner.id().to_owned(),
                reason: "embedder does not support MRL truncation".to_owned(),
            });
        }
        let target_dimension =
            u32::try_from(target_dim).map_err(|_| SearchError::InvalidConfig {
                field: "target_dim".to_owned(),
                value: target_dim.to_string(),
                reason: "target dimension does not fit the identity schema".to_owned(),
            })?;
        let source_identity = inner
            .identity()
            .map_err(|_| Self::bound_identity_error())?
            .clone();
        if source_identity.validate().is_err()
            || usize::try_from(source_identity.space.dimension).ok() != Some(inner.dimension())
            || source_identity.storage.quantization != frankensearch_core::QuantizationFormat::F32
            || !source_identity.storage.format.starts_with("in-memory-")
            || !matches!(
                source_identity.storage.endianness.as_str(),
                "native-f32-values" | "native-test-only"
            )
        {
            return Err(Self::bound_identity_error());
        }
        let identity = source_identity.derive_projection(
            target_dimension,
            "prefix-truncate-first-n-dimensions-v1",
            "l2-f32-zero-on-degenerate-v1",
        )?;

        let reduced = Self {
            id: format!("{}-mrl-{target_dim}", inner.id()),
            model_name: format!("{} (MRL {target_dim})", inner.model_name()),
            identity,
            source_identity,
            inner,
            target_dim,
        };
        reduced.validate_bound_producer()?;
        Ok(reduced)
    }

    fn bound_identity_error() -> SearchError {
        SearchError::UnverifiableRemoteSpace {
            producer: "embedding.mrl.bound".to_owned(),
            reason: "source producer or response does not retain the complete identity admitted for projection"
                .to_owned(),
        }
    }

    fn invalid_bound_response() -> SearchError {
        SearchError::InvalidConfig {
            field: "embedding.mrl.bound_response".to_owned(),
            value: String::new(),
            reason: "projection requires a valid complete native-f32 response, exact dimensions and finite coordinates"
                .to_owned(),
        }
    }

    fn checkpoint(cx: &Cx) -> SearchResult<()> {
        cx.checkpoint().map_err(|_| SearchError::Cancelled {
            phase: "embedding.mrl.bound".to_owned(),
            reason: "embedding projection cancelled".to_owned(),
        })
    }

    fn validate_bound_producer(&self) -> SearchResult<()> {
        if self
            .inner
            .identity()
            .is_ok_and(|identity| identity == &self.source_identity)
            && usize::try_from(self.source_identity.space.dimension).ok()
                == Some(self.inner.dimension())
            && self.inner.supports_mrl()
        {
            Ok(())
        } else {
            Err(Self::bound_identity_error())
        }
    }

    fn check_bound_producer(&self, cx: &Cx) -> SearchResult<()> {
        Self::checkpoint(cx)?;
        let admission = self.validate_bound_producer();
        Self::checkpoint(cx)?;
        admission
    }

    fn admit_bound_outcome<T>(&self, cx: &Cx, outcome: SearchResult<T>) -> SearchResult<T> {
        Self::checkpoint(cx)?;
        match outcome {
            // An explicit provider cancellation must not call back into the
            // provider simply to classify cancellation as another failure.
            Err(error @ SearchError::Cancelled { .. }) => Err(error),
            outcome => {
                self.check_bound_producer(cx)?;
                outcome
            }
        }
    }

    fn validate_bound_response(&self, response: &IdentityBoundEmbedding) -> SearchResult<()> {
        // Compare before formatting or validating foreign metadata. Neither
        // provider-controlled identities nor vector values enter diagnostics.
        if response.identity != self.source_identity {
            return Err(Self::bound_identity_error());
        }
        response
            .validate()
            .map_err(|_| Self::invalid_bound_response())
    }

    fn project_bound(
        &self,
        cx: &Cx,
        response: &IdentityBoundEmbedding,
    ) -> SearchResult<IdentityBoundEmbedding> {
        self.check_bound_producer(cx)?;
        self.validate_bound_response(response)?;
        // The derived identity names this exact core operation. An arbitrary
        // provider truncation override cannot supply differently transformed
        // values under the canonical prefix-projection identity.
        let values = frankensearch_core::truncate_embedding(&response.values, self.target_dim);
        self.check_bound_producer(cx)?;
        let projected = IdentityBoundEmbedding {
            values,
            identity: self.identity.clone(),
        };
        projected
            .validate()
            .map_err(|_| Self::invalid_bound_response())?;
        Self::checkpoint(cx)?;
        Ok(projected)
    }
}

impl Embedder for DimReduceEmbedder {
    fn embed<'a>(&'a self, cx: &'a Cx, text: &'a str) -> SearchFuture<'a, Vec<f32>> {
        Box::pin(async move {
            let full = self.inner.embed(cx, text).await?;
            self.inner.truncate_embedding(&full, self.target_dim)
        })
    }

    fn embed_batch<'a>(
        &'a self,
        cx: &'a Cx,
        texts: &'a [&'a str],
    ) -> SearchFuture<'a, Vec<Vec<f32>>> {
        Box::pin(async move {
            let full_batch = self.inner.embed_batch(cx, texts).await?;
            full_batch
                .iter()
                .map(|embedding| self.inner.truncate_embedding(embedding, self.target_dim))
                .collect()
        })
    }

    fn embed_bound<'a>(
        &'a self,
        cx: &'a Cx,
        text: &'a str,
    ) -> SearchFuture<'a, IdentityBoundEmbedding> {
        Box::pin(async move {
            self.check_bound_producer(cx)?;
            let outcome = self.inner.embed_bound(cx, text).await;
            let response = self.admit_bound_outcome(cx, outcome)?;
            self.project_bound(cx, &response)
        })
    }

    fn embed_batch_bound<'a>(
        &'a self,
        cx: &'a Cx,
        texts: &'a [&'a str],
    ) -> SearchFuture<'a, Vec<IdentityBoundEmbedding>> {
        Box::pin(async move {
            self.check_bound_producer(cx)?;
            let native = self.inner.bound_batch_is_native();
            self.check_bound_producer(cx)?;
            if !native {
                // A provider overriding only bound-single inference must never
                // be sent through an inherited, raw-backed batch operation.
                let mut projected = Vec::with_capacity(texts.len());
                for text in texts {
                    projected.push(self.embed_bound(cx, text).await?);
                }
                self.check_bound_producer(cx)?;
                return Ok(projected);
            }
            let outcome = self.inner.embed_batch_bound(cx, texts).await;
            let responses = self.admit_bound_outcome(cx, outcome)?;
            if responses.len() != texts.len() {
                return Err(SearchError::InvalidConfig {
                    field: "embedding.mrl.batch_length".to_owned(),
                    value: responses.len().to_string(),
                    reason: format!("expected exactly {} bound responses", texts.len()),
                });
            }
            // Validate the entire full-width batch before calling the first
            // projection, including coordinates outside the retained prefix.
            for response in &responses {
                Self::checkpoint(cx)?;
                self.validate_bound_response(response)?;
            }
            let mut projected = Vec::with_capacity(responses.len());
            for response in &responses {
                projected.push(self.project_bound(cx, response)?);
            }
            self.check_bound_producer(cx)?;
            Ok(projected)
        })
    }

    /// Native providers use one bound batch. Other providers use checked bound
    /// singles, so both routes preserve the same per-input projection contract.
    fn bound_batch_is_native(&self) -> bool {
        true
    }

    fn dimension(&self) -> usize {
        self.target_dim
    }

    fn identity(&self) -> SearchResult<&EmbeddingIdentityBundleV1> {
        // Warm outer caches must also notice that the source lost admission.
        self.validate_bound_producer()?;
        Ok(&self.identity)
    }

    fn id(&self) -> &str {
        &self.id
    }

    fn model_name(&self) -> &str {
        &self.model_name
    }

    fn is_ready(&self) -> bool {
        self.inner.is_ready()
    }

    fn is_semantic(&self) -> bool {
        self.inner.is_semantic()
    }

    fn category(&self) -> frankensearch_core::traits::ModelCategory {
        self.inner.category()
    }

    fn tier(&self) -> frankensearch_core::traits::ModelTier {
        self.inner.tier()
    }

    fn supports_mrl(&self) -> bool {
        true
    }
}

fn maybe_wrap_mrl(
    embedder: Arc<dyn Embedder>,
    target_dim: usize,
) -> SearchResult<Arc<dyn Embedder>> {
    if target_dim >= embedder.dimension() || !embedder.supports_mrl() {
        return Ok(embedder);
    }
    Ok(Arc::new(DimReduceEmbedder::new(embedder, target_dim)?))
}

#[cfg(all(
    feature = "download",
    any(feature = "model2vec", feature = "fastembed")
))]
#[derive(Debug, Clone, Copy)]
struct DownloadPolicy {
    consent: DownloadConsent,
    offline: bool,
    stderr_is_tty: bool,
}

#[cfg(all(
    feature = "download",
    any(feature = "model2vec", feature = "fastembed")
))]
impl DownloadPolicy {
    const fn can_download(self) -> bool {
        self.consent.granted && !self.offline
    }

    fn blocked_reason(self) -> String {
        if self.offline {
            return format!(
                "{OFFLINE_ENV}=1 or an explicit offline detection policy disables model \
                 auto-download"
            );
        }
        if !self.consent.granted {
            let source = self
                .consent
                .source
                .map_or_else(|| "unset".to_owned(), |s| format!("{s:?}"));
            return format!("download consent denied (source={source})");
        }
        "download policy blocked".to_owned()
    }

    #[cfg(test)]
    const fn for_tests(consent: DownloadConsent, offline: bool, stderr_is_tty: bool) -> Self {
        Self {
            consent,
            offline,
            stderr_is_tty,
        }
    }
}

#[cfg(all(
    feature = "download",
    any(feature = "model2vec", feature = "fastembed")
))]
fn download_policy_from_environment(offline: bool) -> DownloadPolicy {
    let consent = if offline {
        DownloadConsent::denied(Some(ConsentSource::Environment))
    } else {
        // Default to "denied" unless explicitly allowed via FRANKENSEARCH_ALLOW_DOWNLOAD=1.
        // This keeps first-run search offline-safe and avoids surprise network fetches.
        resolve_download_consent(None, None, Some(false))
    };
    DownloadPolicy {
        consent,
        offline,
        stderr_is_tty: io::stderr().is_terminal(),
    }
}

fn parse_bool_flag(raw: &str) -> Option<bool> {
    let value = raw.trim();
    if value == "1"
        || value.eq_ignore_ascii_case("true")
        || value.eq_ignore_ascii_case("yes")
        || value.eq_ignore_ascii_case("on")
    {
        return Some(true);
    }
    if value == "0"
        || value.eq_ignore_ascii_case("false")
        || value.eq_ignore_ascii_case("no")
        || value.eq_ignore_ascii_case("off")
    {
        return Some(false);
    }
    None
}

#[cfg(all(
    feature = "download",
    any(feature = "model2vec", feature = "fastembed"),
    feature = "model2vec"
))]
fn maybe_lazy_fast_embedder(
    model_root: Option<&Path>,
    policy: DownloadPolicy,
) -> Option<Arc<dyn Embedder>> {
    if !policy.can_download() {
        info!(
            model = POTION_MODEL_NAME,
            tier = "fast",
            reason = %policy.blocked_reason(),
            "auto-download disabled; fast semantic tier unavailable"
        );
        return None;
    }

    info!(
        model = POTION_MODEL_NAME,
        tier = "fast",
        "model not found locally; deferring download to first embed call"
    );
    match LazyModel2VecEmbedder::new(model_root.map(Path::to_path_buf), policy) {
        Ok(embedder) => Some(Arc::new(embedder)),
        Err(_error) => {
            warn!(
                model = POTION_MODEL_NAME,
                reason = "registered-identity-invalid",
                "registered lazy fast-tier identity is invalid"
            );
            None
        }
    }
}

#[cfg(all(
    feature = "download",
    any(feature = "model2vec", feature = "fastembed"),
    not(feature = "model2vec")
))]
fn maybe_lazy_fast_embedder(
    _model_root: Option<&Path>,
    _policy: DownloadPolicy,
) -> Option<Arc<dyn Embedder>> {
    None
}

#[cfg(all(
    feature = "download",
    any(feature = "model2vec", feature = "fastembed"),
    feature = "fastembed"
))]
fn maybe_lazy_quality_embedder(
    model_root: Option<&Path>,
    policy: DownloadPolicy,
) -> Option<Arc<dyn Embedder>> {
    if !policy.can_download() {
        info!(
            model = MINILM_MODEL_NAME,
            tier = "quality",
            reason = %policy.blocked_reason(),
            "auto-download disabled; quality tier unavailable"
        );
        return None;
    }

    info!(
        model = MINILM_MODEL_NAME,
        tier = "quality",
        "model not found locally; deferring download to first embed call"
    );
    match LazyFastEmbedEmbedder::new(model_root.map(Path::to_path_buf), policy) {
        Ok(embedder) => Some(Arc::new(embedder)),
        Err(_error) => {
            warn!(
                model = MINILM_MODEL_NAME,
                reason = "registered-identity-invalid",
                "registered lazy quality-tier identity is invalid"
            );
            None
        }
    }
}

#[cfg(all(
    feature = "download",
    any(feature = "model2vec", feature = "fastembed"),
    not(feature = "fastembed")
))]
fn maybe_lazy_quality_embedder(
    _model_root: Option<&Path>,
    _policy: DownloadPolicy,
) -> Option<Arc<dyn Embedder>> {
    None
}

#[cfg(all(
    feature = "download",
    any(feature = "model2vec", feature = "fastembed")
))]
fn install_destination_dir(model_root: Option<&Path>, model_name: &str) -> SearchResult<PathBuf> {
    if let Some(root) = model_root {
        if root.ends_with(model_name) {
            return Ok(root.to_path_buf());
        }
        return Ok(root.join(model_name));
    }
    Ok(ensure_model_storage_layout_checked()?.join(model_name))
}

#[cfg(all(
    feature = "download",
    any(feature = "model2vec", feature = "fastembed")
))]
async fn download_and_install_manifest(
    cx: &Cx,
    manifest: &ModelManifest,
    destination_dir: &Path,
    policy: DownloadPolicy,
) -> SearchResult<()> {
    let start = Instant::now();
    let downloader = ModelDownloader::with_defaults();
    let mut lifecycle = ModelLifecycle::new(manifest.clone(), policy.consent);
    let staging_root = destination_dir
        .parent()
        .map_or_else(|| destination_dir.to_path_buf(), Path::to_path_buf);
    std::fs::create_dir_all(&staging_root)?;

    let reporter = Arc::new(DownloadProgressReporter::new(
        manifest.id.clone(),
        policy.stderr_is_tty,
    ));
    let reporter_for_cb = Arc::clone(&reporter);

    info!(
        model = %manifest.id,
        bytes = manifest.total_size_bytes(),
        "starting automatic model download"
    );

    let staged = match downloader
        .download_model(
            cx,
            manifest,
            &staging_root,
            &mut lifecycle,
            move |progress| {
                reporter_for_cb.report(progress);
            },
        )
        .await
    {
        Ok(staged) => staged,
        Err(error) => {
            reporter.finish_failed(start.elapsed(), &error);
            warn!(
                model = %manifest.id,
                duration_ms = start.elapsed().as_millis(),
                reason = "transport_or_verification_failed",
                "automatic model download failed"
            );
            return Err(error);
        }
    };

    match manifest.promote_verified_installation(&staged, destination_dir) {
        Ok(backup) => {
            reporter.finish_ok(start.elapsed(), manifest.total_size_bytes());
            info!(
                model = %manifest.id,
                backup_created = backup.is_some(),
                duration_ms = start.elapsed().as_millis(),
                bytes = manifest.total_size_bytes(),
                "automatic model download completed"
            );
            Ok(())
        }
        Err(error) => {
            reporter.finish_failed(start.elapsed(), &error);
            warn!(
                model = %manifest.id,
                duration_ms = start.elapsed().as_millis(),
                reason = "verified_promotion_failed",
                "automatic model promotion failed"
            );
            Err(error)
        }
    }
}

#[cfg(all(feature = "download", feature = "model2vec"))]
struct LazyModel2VecEmbedder {
    model_root: Option<PathBuf>,
    policy: DownloadPolicy,
    inner: OnceCell<Arc<dyn Embedder>>,
    identity: EmbeddingIdentityBundleV1,
}

#[cfg(all(feature = "download", feature = "model2vec"))]
impl LazyModel2VecEmbedder {
    fn new(model_root: Option<PathBuf>, policy: DownloadPolicy) -> SearchResult<Self> {
        let identity = ModelArtifactManifestV1::potion_128m_native()?
            .declared_identity_bundle(QuantizationFormat::F32, "in-memory-f32-v1")?;
        Ok(Self {
            model_root,
            policy,
            inner: OnceCell::new(),
            identity,
        })
    }

    async fn ensure_loaded(&self, cx: &Cx) -> SearchResult<Arc<dyn Embedder>> {
        let embedder = self
            .inner
            .get_or_try_init(|| async { self.initialize(cx).await })
            .await?;
        Ok(Arc::clone(embedder))
    }

    async fn initialize(&self, cx: &Cx) -> SearchResult<Arc<dyn Embedder>> {
        if let Some(existing) = detect_fast_embedder(self.model_root.as_deref()) {
            let loaded_identity = existing.identity()?;
            // ubs:ignore — fingerprints are public compatibility IDs, not secrets.
            if loaded_identity.fingerprint() != self.identity.fingerprint() {
                return Err(SearchError::InvalidConfig {
                    field: "lazy_model2vec.identity".to_owned(),
                    value: loaded_identity.fingerprint(),
                    reason: "detected loaded identity disagrees with the registered lazy identity"
                        .to_owned(),
                });
            }
            return Ok(existing);
        }
        if !self.policy.can_download() {
            return Err(SearchError::EmbedderUnavailable {
                model: POTION_MODEL_NAME.to_owned(),
                reason: self.policy.blocked_reason(),
            });
        }

        let manifest = ModelManifest::potion_128m();
        let destination = install_destination_dir(self.model_root.as_deref(), POTION_MODEL_NAME)?;
        download_and_install_manifest(cx, &manifest, &destination, self.policy).await?;
        let embedder = Model2VecEmbedder::load_shared_with_name(&destination, POTION_MODEL_NAME)?;
        let loaded_identity = embedder.identity()?;
        // ubs:ignore — fingerprints are public compatibility IDs, not secrets.
        if loaded_identity.fingerprint() != self.identity.fingerprint() {
            return Err(SearchError::InvalidConfig {
                field: "lazy_model2vec.identity".to_owned(),
                value: loaded_identity.fingerprint(),
                reason: "verified loaded identity disagrees with the registered lazy identity"
                    .to_owned(),
            });
        }
        Ok(embedder as Arc<dyn Embedder>)
    }
}

#[cfg(all(feature = "download", feature = "model2vec"))]
impl Embedder for LazyModel2VecEmbedder {
    fn embed<'a>(&'a self, cx: &'a Cx, text: &'a str) -> SearchFuture<'a, Vec<f32>> {
        Box::pin(async move {
            let embedder = self.ensure_loaded(cx).await?;
            embedder.embed(cx, text).await
        })
    }

    fn embed_batch<'a>(
        &'a self,
        cx: &'a Cx,
        texts: &'a [&'a str],
    ) -> SearchFuture<'a, Vec<Vec<f32>>> {
        Box::pin(async move {
            let embedder = self.ensure_loaded(cx).await?;
            embedder.embed_batch(cx, texts).await
        })
    }

    /// Both bound operations are the core defaults over this wrapper's own
    /// `embed`/`embed_batch`, so a bound batch binds what singles would.
    fn bound_batch_is_native(&self) -> bool {
        true
    }

    fn dimension(&self) -> usize {
        POTION_DIMENSION
    }

    fn identity(&self) -> SearchResult<&EmbeddingIdentityBundleV1> {
        Ok(&self.identity)
    }

    fn id(&self) -> &str {
        POTION_MODEL_NAME
    }

    fn model_name(&self) -> &str {
        POTION_MODEL_NAME
    }

    fn is_ready(&self) -> bool {
        self.inner.get().is_some_and(|embedder| embedder.is_ready())
    }

    fn is_semantic(&self) -> bool {
        true
    }

    fn category(&self) -> ModelCategory {
        ModelCategory::StaticEmbedder
    }

    fn tier(&self) -> ModelTier {
        ModelTier::Fast
    }
}

#[cfg(all(feature = "download", feature = "fastembed"))]
struct LazyFastEmbedEmbedder {
    model_root: Option<PathBuf>,
    policy: DownloadPolicy,
    inner: OnceCell<Arc<dyn Embedder>>,
    identity: EmbeddingIdentityBundleV1,
}

#[cfg(all(feature = "download", feature = "fastembed"))]
impl LazyFastEmbedEmbedder {
    fn new(model_root: Option<PathBuf>, policy: DownloadPolicy) -> SearchResult<Self> {
        let identity = ModelArtifactManifestV1::minilm_fastembed()?
            .declared_identity_bundle(QuantizationFormat::F32, "in-memory-f32-v1")?;
        Ok(Self {
            model_root,
            policy,
            inner: OnceCell::new(),
            identity,
        })
    }

    async fn ensure_loaded(&self, cx: &Cx) -> SearchResult<Arc<dyn Embedder>> {
        let embedder = self
            .inner
            .get_or_try_init(|| async { self.initialize(cx).await })
            .await?;
        Ok(Arc::clone(embedder))
    }

    async fn initialize(&self, cx: &Cx) -> SearchResult<Arc<dyn Embedder>> {
        if let Some(existing) = detect_quality_embedder(self.model_root.as_deref()) {
            let loaded_identity = existing.identity()?;
            // ubs:ignore — fingerprints are public compatibility IDs, not secrets.
            if loaded_identity.fingerprint() != self.identity.fingerprint() {
                return Err(SearchError::InvalidConfig {
                    field: "lazy_fastembed.identity".to_owned(),
                    value: loaded_identity.fingerprint(),
                    reason: "detected loaded identity disagrees with the registered lazy identity"
                        .to_owned(),
                });
            }
            return Ok(existing);
        }
        if !self.policy.can_download() {
            return Err(SearchError::EmbedderUnavailable {
                model: MINILM_MODEL_NAME.to_owned(),
                reason: self.policy.blocked_reason(),
            });
        }

        let manifest = ModelManifest::minilm_v2();
        let destination = install_destination_dir(self.model_root.as_deref(), MINILM_MODEL_NAME)?;
        download_and_install_manifest(cx, &manifest, &destination, self.policy).await?;
        let embedder = FastEmbedEmbedder::load_with_name(&destination, MINILM_MODEL_NAME)?;
        let loaded_identity = embedder.identity()?;
        // ubs:ignore — fingerprints are public compatibility IDs, not secrets.
        if loaded_identity.fingerprint() != self.identity.fingerprint() {
            return Err(SearchError::InvalidConfig {
                field: "lazy_fastembed.identity".to_owned(),
                value: loaded_identity.fingerprint(),
                reason: "verified loaded identity disagrees with the registered lazy identity"
                    .to_owned(),
            });
        }
        Ok(Arc::new(embedder))
    }
}

#[cfg(all(feature = "download", feature = "fastembed"))]
impl Embedder for LazyFastEmbedEmbedder {
    fn embed<'a>(&'a self, cx: &'a Cx, text: &'a str) -> SearchFuture<'a, Vec<f32>> {
        Box::pin(async move {
            let embedder = self.ensure_loaded(cx).await?;
            embedder.embed(cx, text).await
        })
    }

    fn embed_batch<'a>(
        &'a self,
        cx: &'a Cx,
        texts: &'a [&'a str],
    ) -> SearchFuture<'a, Vec<Vec<f32>>> {
        Box::pin(async move {
            let embedder = self.ensure_loaded(cx).await?;
            embedder.embed_batch(cx, texts).await
        })
    }

    /// Both bound operations are the core defaults over this wrapper's own
    /// `embed`/`embed_batch`, so a bound batch binds what singles would.
    fn bound_batch_is_native(&self) -> bool {
        true
    }

    fn dimension(&self) -> usize {
        MINILM_DIMENSION
    }

    fn identity(&self) -> SearchResult<&EmbeddingIdentityBundleV1> {
        Ok(&self.identity)
    }

    fn id(&self) -> &str {
        MINILM_MODEL_NAME
    }

    fn model_name(&self) -> &str {
        MINILM_MODEL_NAME
    }

    fn is_ready(&self) -> bool {
        self.inner.get().is_some_and(|embedder| embedder.is_ready())
    }

    fn is_semantic(&self) -> bool {
        true
    }

    fn category(&self) -> ModelCategory {
        ModelCategory::TransformerEmbedder
    }

    fn tier(&self) -> ModelTier {
        ModelTier::Quality
    }
}

#[cfg(all(
    feature = "download",
    any(feature = "model2vec", feature = "fastembed")
))]
#[derive(Debug)]
struct DownloadProgressReporter {
    model_id: String,
    stderr_is_tty: bool,
    last_bucket: AtomicU8,
}

#[cfg(all(
    feature = "download",
    any(feature = "model2vec", feature = "fastembed")
))]
impl DownloadProgressReporter {
    const fn new(model_id: String, stderr_is_tty: bool) -> Self {
        Self {
            model_id,
            stderr_is_tty,
            last_bucket: AtomicU8::new(0),
        }
    }

    fn report(&self, progress: &DownloadProgress) {
        let progress_x100 = progress_percent_x100(progress);
        if self.stderr_is_tty {
            self.report_tty(progress, progress_x100);
        } else {
            self.report_non_tty(progress, progress_x100);
        }
    }

    fn finish_ok(&self, elapsed: std::time::Duration, total_bytes: u64) {
        if self.stderr_is_tty {
            eprintln!(
                "\rDownloaded {} in {:.1}s ({})",
                self.model_id,
                elapsed.as_secs_f64(),
                format_bytes(total_bytes),
            );
        } else {
            eprintln!(
                "Downloaded {} in {:.1}s ({})",
                self.model_id,
                elapsed.as_secs_f64(),
                format_bytes(total_bytes),
            );
        }
    }

    fn finish_failed(&self, elapsed: std::time::Duration, _error: &SearchError) {
        if self.stderr_is_tty {
            eprintln!(
                "\rDownload failed for {} after {:.1}s",
                self.model_id,
                elapsed.as_secs_f64(),
            );
        } else {
            eprintln!(
                "Download failed for {} after {:.1}s",
                self.model_id,
                elapsed.as_secs_f64(),
            );
        }
    }

    fn report_tty(&self, progress: &DownloadProgress, progress_x100: u64) {
        let pct_whole = progress_x100 / 100;
        let pct_frac = progress_x100 % 100;
        let bar = render_progress_bar(progress_x100);
        let total = progress
            .total_bytes
            .map_or_else(|| "?".to_owned(), format_bytes);
        eprint!(
            "\rDownloading {} [{}] {:>3}.{pct_frac:02}% {}/{} {} ETA {} ({}/{})",
            self.model_id,
            bar,
            pct_whole,
            format_bytes(progress.bytes_downloaded),
            total,
            format_speed(progress.speed_bytes_per_sec),
            format_eta(progress.eta_seconds),
            progress.files_completed + 1,
            progress.files_total.max(1),
        );
        let _ = io::stderr().flush();
    }

    fn report_non_tty(&self, progress: &DownloadProgress, progress_x100: u64) {
        let bucket = u8::try_from((progress_x100 / 1000).min(10)).unwrap_or(10);
        let previous = self.last_bucket.load(Ordering::Relaxed);
        if bucket <= previous {
            return;
        }
        if self
            .last_bucket
            .compare_exchange(previous, bucket, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
        {
            eprintln!(
                "Downloading {}... {}% ({}/{} {} ETA {})",
                self.model_id,
                bucket.saturating_mul(10),
                format_bytes(progress.bytes_downloaded),
                progress
                    .total_bytes
                    .map_or_else(|| "?".to_owned(), format_bytes),
                format_speed(progress.speed_bytes_per_sec),
                format_eta(progress.eta_seconds),
            );
        }
    }
}

#[cfg(all(
    feature = "download",
    any(feature = "model2vec", feature = "fastembed")
))]
fn progress_percent_x100(progress: &DownloadProgress) -> u64 {
    let files_total = u64::try_from(progress.files_total).unwrap_or(1).max(1);
    let files_completed = u64::try_from(progress.files_completed)
        .unwrap_or(files_total)
        .min(files_total);
    let current_file_percent_x100 = progress
        .total_bytes
        .filter(|&total| total > 0)
        .map_or(0, |total| {
            progress.bytes_downloaded.min(total).saturating_mul(10_000) / total
        });
    files_completed
        .saturating_mul(10_000)
        .saturating_add(current_file_percent_x100)
        / files_total
}

#[cfg(all(
    feature = "download",
    any(feature = "model2vec", feature = "fastembed")
))]
fn render_progress_bar(progress_x100: u64) -> String {
    let width = u64::try_from(PROGRESS_BAR_WIDTH).unwrap_or(30);
    let filled = usize::try_from(progress_x100.saturating_mul(width) / 10_000)
        .unwrap_or(PROGRESS_BAR_WIDTH)
        .min(PROGRESS_BAR_WIDTH);
    let mut bar = String::with_capacity(PROGRESS_BAR_WIDTH);
    bar.push_str(&"=".repeat(filled));
    bar.push_str(&" ".repeat(PROGRESS_BAR_WIDTH.saturating_sub(filled)));
    bar
}

#[cfg(all(
    feature = "download",
    any(feature = "model2vec", feature = "fastembed")
))]
fn format_eta(seconds: Option<f64>) -> String {
    match seconds {
        Some(value) if value.is_finite() && value >= 0.0 => format!("{value:.1}s"),
        _ => "?".to_owned(),
    }
}

#[cfg(all(
    feature = "download",
    any(feature = "model2vec", feature = "fastembed")
))]
fn format_speed(bytes_per_sec: f64) -> String {
    const KB: f64 = 1024.0;
    const MB: f64 = 1024.0 * 1024.0;
    const GB: f64 = 1024.0 * 1024.0 * 1024.0;
    if !bytes_per_sec.is_finite() || bytes_per_sec <= 0.0 {
        return "0 B/s".to_owned();
    }
    if bytes_per_sec >= GB {
        format!("{:.1} GB/s", bytes_per_sec / GB)
    } else if bytes_per_sec >= MB {
        format!("{:.1} MB/s", bytes_per_sec / MB)
    } else if bytes_per_sec >= KB {
        format!("{:.1} KB/s", bytes_per_sec / KB)
    } else {
        format!("{bytes_per_sec:.0} B/s")
    }
}

#[cfg(all(
    feature = "download",
    any(feature = "model2vec", feature = "fastembed")
))]
fn format_bytes(bytes: u64) -> String {
    const KB: u64 = 1024;
    const MB: u64 = 1024 * 1024;
    const GB: u64 = 1024 * 1024 * 1024;

    if bytes >= GB {
        let whole = bytes / GB;
        let frac = bytes % GB * 10 / GB;
        format!("{whole}.{frac} GB")
    } else if bytes >= MB {
        let whole = bytes / MB;
        let frac = bytes % MB * 10 / MB;
        format!("{whole}.{frac} MB")
    } else if bytes >= KB {
        let whole = bytes / KB;
        let frac = bytes % KB * 10 / KB;
        format!("{whole}.{frac} KB")
    } else {
        format!("{bytes} B")
    }
}

#[cfg(feature = "model2vec")]
fn fast_model_candidate_directories(model_root: Option<&Path>) -> Vec<PathBuf> {
    embedder_candidate_directories(model_root, POTION_MODEL_NAME, POTION_HF_ID)
}

#[cfg(feature = "model2vec")]
fn detect_fast_embedder(model_root: Option<&Path>) -> Option<Arc<dyn Embedder>> {
    let manifest = ModelManifest::potion_128m();
    let candidates = fast_model_candidate_directories(model_root);
    let checked_candidates = candidates.len();

    for candidate in candidates {
        let missing = missing_manifest_files(&manifest, &candidate);
        if !missing.is_empty() {
            if candidate.is_dir() {
                debug!(
                    model = POTION_MODEL_NAME,
                    tier = "fast",
                    missing = ?missing,
                    "model directory exists but is incomplete, skipping candidate"
                );
            }
            continue;
        }
        if let Err(_error) = crate::model_manifest::verify_dir_cached(&manifest, &candidate) {
            warn!(
                model = POTION_MODEL_NAME,
                reason = "manifest_verification_failed",
                "model2vec manifest verification failed, skipping candidate"
            );
            continue;
        }

        // Shared load: a process that builds more than one embedder stack —
        // a daemon, or a runtime reconstructed per request — reuses the
        // resident tokenizer and matrix instead of paying seconds and half a
        // gigabyte again (GH #46).
        match Model2VecEmbedder::load_shared_with_name(&candidate, POTION_MODEL_NAME) {
            Ok(embedder) => {
                info!(
                    model = POTION_MODEL_NAME,
                    tier = "fast",
                    dimension = embedder.dimension(),
                    identity = embedder.identity().map_or_else(
                        |_| "unverifiable".to_owned(),
                        EmbeddingIdentityBundleV1::fingerprint
                    ),
                    "embedder detected"
                );
                return Some(embedder as Arc<dyn Embedder>);
            }
            Err(_error) => {
                warn!(
                    model = POTION_MODEL_NAME,
                    tier = "fast",
                    reason = "backend_load_failed",
                    "embedder unavailable"
                );
            }
        }
    }

    info!(
        model = POTION_MODEL_NAME,
        tier = "fast",
        checked_candidates,
        "embedder unavailable"
    );
    None
}

#[cfg(not(feature = "model2vec"))]
fn detect_fast_embedder(_model_root: Option<&Path>) -> Option<Arc<dyn Embedder>> {
    None
}

#[cfg(feature = "fastembed")]
fn detect_quality_embedder(model_root: Option<&Path>) -> Option<Arc<dyn Embedder>> {
    let manifest = ModelManifest::minilm_v2();
    let candidates = embedder_candidate_directories(model_root, MINILM_MODEL_NAME, MINILM_HF_ID);
    let checked_candidates = candidates.len();

    for candidate in candidates {
        let missing = missing_manifest_files(&manifest, &candidate);
        if !missing.is_empty() {
            if candidate.is_dir() {
                debug!(
                    model = MINILM_MODEL_NAME,
                    tier = "quality",
                    missing = ?missing,
                    "model directory exists but is incomplete, skipping candidate"
                );
            }
            continue;
        }
        if let Err(_error) = crate::model_manifest::verify_dir_cached(&manifest, &candidate) {
            warn!(
                model = MINILM_MODEL_NAME,
                reason = "manifest_verification_failed",
                "quality manifest verification failed, skipping candidate"
            );
            continue;
        }

        match FastEmbedEmbedder::load_with_name(&candidate, MINILM_MODEL_NAME) {
            Ok(embedder) => {
                info!(
                    model = MINILM_MODEL_NAME,
                    tier = "quality",
                    dimension = embedder.dimension(),
                    identity = embedder.identity().map_or_else(
                        |_| "unverifiable".to_owned(),
                        EmbeddingIdentityBundleV1::fingerprint
                    ),
                    "embedder detected"
                );
                return Some(Arc::new(embedder));
            }
            Err(_error) => {
                warn!(
                    model = MINILM_MODEL_NAME,
                    tier = "quality",
                    reason = "backend_load_failed",
                    "embedder unavailable"
                );
            }
        }
    }

    info!(
        model = MINILM_MODEL_NAME,
        tier = "quality",
        checked_candidates,
        "embedder unavailable"
    );
    None
}

#[cfg(not(feature = "fastembed"))]
fn detect_quality_embedder(_model_root: Option<&Path>) -> Option<Arc<dyn Embedder>> {
    None
}

/// Detection failures need useful diagnostics even when the hash feature is
/// absent. Keep the supplied root and resolved policy; re-reading environment
/// defaults here would describe a different lookup than the one that failed.
fn missing_fast_semantic_error(model_root: Option<&Path>, offline: bool) -> SearchError {
    let cache_dir =
        model_root.map_or_else(crate::model_cache::resolve_cache_root, Path::to_path_buf);
    let mut reason = String::from(
        "No verified fast semantic model is available; automatic detection never substitutes \
         non-semantic hash control embeddings.\n",
    );
    let _ = writeln!(reason, "Model cache: {}", cache_dir.display());
    #[cfg(feature = "model2vec")]
    if let Some(root) = model_root {
        reason.push_str("Searched directories:\n");
        for path in fast_model_candidate_directories(Some(root)) {
            let _ = writeln!(reason, "  - {}", path.display());
        }
    }
    #[cfg(not(feature = "model2vec"))]
    reason.push_str("Compile with --features model2vec to enable the fast semantic tier.\n");
    if offline {
        reason.push_str(
            "Offline mode is enabled by the resolved detection policy; no download was attempted. \
             Provision a verified cache on an online machine and copy it to this root.\n",
        );
    }
    reason.push_str(
        "Provision the fast model with `fsfs download-models --model potion-multilingual-128M`, \
         then pass its cache directory as model_root or set FRANKENSEARCH_MODEL_DIR. \
         Existing hash-built or incompatible indexes must be rebuilt after provisioning.",
    );
    SearchError::EmbedderUnavailable {
        model: "semantic".to_owned(),
        reason,
    }
}

/// Detect API-based embedder from environment variables.
///
/// Checks for `OPENAI_API_KEY` or `GEMINI_API_KEY`, with optional
/// `FRANKENSEARCH_API_PROVIDER`, `FRANKENSEARCH_API_MODEL`, and
/// `FRANKENSEARCH_API_DIMENSION` overrides. Remote use additionally requires a
/// frozen `FrozenEmbeddingIdentityBundleV1` (structured identity, canonical
/// bytes, and digest) in `FRANKENSEARCH_API_IDENTITY_JSON`; a mutable provider
/// model name is never treated as compatibility evidence.
///
/// Returns a cached `ApiEmbedder` for the quality tier.
/// Caller-supplied detection policy (bd-p6z6.2).
///
/// Every `None` defers to the process environment; every `Some` overrides
/// it, so hosts with explicit configuration are immune to ambient
/// environment drift.
#[derive(Debug, Clone, Copy, Default)]
pub struct DetectOptions {
    /// `Some(true)`: never download models or construct a remote provider
    /// during this detection. Explicit remote intent then returns a typed
    /// unavailable error, while ambient provider credentials remain ignored.
    /// `Some(false)`: permit remote selection and downloads (still subject to
    /// consent policy) even if `FRANKENSEARCH_OFFLINE` is set. `None`: follow
    /// the environment.
    pub offline: Option<bool>,
}

/// Snapshot of the remote-embedding environment, taken once so the intent
/// resolver is a pure function (testable without process-global env
/// mutation, which this workspace forbids).
#[derive(Debug, Clone, Default)]
struct RemoteIntentEnv {
    offline: Option<String>,
    provider: Option<String>,
    model: Option<String>,
    dimension: Option<String>,
    identity_json: Option<String>,
    openai_key: Option<String>,
    gemini_key: Option<String>,
}

impl RemoteIntentEnv {
    fn from_environment() -> Self {
        Self {
            offline: std::env::var(OFFLINE_ENV).ok(),
            provider: std::env::var("FRANKENSEARCH_API_PROVIDER").ok(),
            model: std::env::var("FRANKENSEARCH_API_MODEL").ok(),
            dimension: std::env::var("FRANKENSEARCH_API_DIMENSION").ok(),
            identity_json: std::env::var("FRANKENSEARCH_API_IDENTITY_JSON").ok(),
            openai_key: std::env::var("OPENAI_API_KEY").ok(),
            gemini_key: std::env::var("GEMINI_API_KEY").ok(),
        }
    }

    /// True when explicit frankensearch remote-embedding configuration is
    /// present. A bare `OPENAI_API_KEY`/`GEMINI_API_KEY` does NOT count:
    /// those are ambient credentials that unrelated tools export, and
    /// treating them as frankensearch intent would break every host that
    /// has one set.
    fn has_explicit_intent(&self) -> bool {
        self.provider.is_some()
            || self.model.is_some()
            || self.dimension.is_some()
            || self.identity_json.is_some()
    }
}

fn resolve_offline_policy(options: DetectOptions, env: &RemoteIntentEnv) -> SearchResult<bool> {
    if let Some(offline) = options.offline {
        return Ok(offline);
    }
    let Some(raw) = env.offline.as_deref() else {
        return Ok(false);
    };
    parse_bool_flag(raw).ok_or_else(|| SearchError::InvalidConfig {
        field: OFFLINE_ENV.to_owned(),
        value: raw.to_owned(),
        reason: "expected a boolean flag: 1/0, true/false, yes/no, or on/off".to_owned(),
    })
}

fn unverifiable_remote(reason: &str) -> SearchError {
    SearchError::UnverifiableRemoteSpace {
        producer: "environment".to_owned(),
        reason: reason.to_owned(),
    }
}

/// Resolve explicit remote-embedding intent to a verified embedder, a typed
/// failure, or nothing (bd-p6z6.2).
///
/// - `Ok((offline, None))`: no explicit frankensearch remote configuration
///   exists; `offline` is the single resolved policy snapshot shared with
///   model-download admission.
///   Ambient provider keys without any `FRANKENSEARCH_API_*` setting remain
///   ignored, including while offline.
/// - `Ok((false, Some(_)))`: explicit intent, producer-attested frozen
///   identity, verified construction.
/// - `Err(EmbedderUnavailable)`: explicit remote intent exists while the
///   effective detection policy is offline. This gate runs before provider
///   construction.
/// - `Err(UnverifiableRemoteSpace)`: explicit intent that is missing,
///   malformed, unverifiable, or producer-unattested. Detection never
///   converts explicit intent into `None` — a silent downgrade to
///   local/hash embedders would serve vectors from the wrong space.
fn resolve_remote_intent(
    options: DetectOptions,
    env: &RemoteIntentEnv,
) -> SearchResult<(bool, Option<Arc<dyn Embedder>>)> {
    resolve_remote_intent_with(options, env, resolve_remote_intent_online)
}

fn resolve_remote_intent_with<T>(
    options: DetectOptions,
    env: &RemoteIntentEnv,
    construct_online: impl FnOnce(&RemoteIntentEnv) -> SearchResult<Option<T>>,
) -> SearchResult<(bool, Option<T>)> {
    let offline = resolve_offline_policy(options, env)?;
    if offline {
        if env.has_explicit_intent() {
            return Err(SearchError::EmbedderUnavailable {
                model: "remote-tier".to_owned(),
                reason: format!(
                    "{OFFLINE_ENV}=1 or an explicit offline detection policy forbids remote \
                     provider construction"
                ),
            });
        }
        return Ok((true, None));
    }
    construct_online(env).map(|remote| (false, remote))
}

#[cfg(feature = "api")]
fn resolve_remote_intent_online(env: &RemoteIntentEnv) -> SearchResult<Option<Arc<dyn Embedder>>> {
    use crate::api_embedder::ApiEmbedder;
    use crate::api_provider::{GeminiProvider, OpenAiProvider};

    let explicit_dim: Option<usize> = env.dimension.as_deref().and_then(|s| s.parse().ok());
    let Some(identity_json) = env.identity_json.as_deref() else {
        if env.has_explicit_intent() {
            return Err(unverifiable_remote(
                "explicit remote configuration is present but \
                 FRANKENSEARCH_API_IDENTITY_JSON (the immutable space epoch) is not set",
            ));
        }
        if env.openai_key.is_some() || env.gemini_key.is_some() {
            warn!(
                field = "FRANKENSEARCH_API_IDENTITY_JSON",
                "ambient provider key ignored: no frankensearch remote configuration \
                 and no immutable space epoch was supplied"
            );
        }
        return Ok(None);
    };
    let identity: FrozenEmbeddingIdentityBundleV1 =
        serde_json::from_str(identity_json).map_err(|_| {
            unverifiable_remote("FRANKENSEARCH_API_IDENTITY_JSON is not valid identity JSON")
        })?;
    identity.validate().map_err(|_| {
        unverifiable_remote("FRANKENSEARCH_API_IDENTITY_JSON failed identity validation")
    })?;

    let provider: Box<dyn crate::api_provider::ApiProvider> = match env.provider.as_deref() {
        Some("gemini") => {
            let key = env.gemini_key.clone().ok_or_else(|| {
                unverifiable_remote("provider gemini is configured but GEMINI_API_KEY is not set")
            })?;
            match env.model.as_deref() {
                Some("embedding-001") => Box::new(GeminiProvider::embedding_001(key)),
                _ => Box::new(GeminiProvider::text_embedding_004(key)),
            }
        }
        Some("openai") => {
            let key = env.openai_key.clone().ok_or_else(|| {
                unverifiable_remote("provider openai is configured but OPENAI_API_KEY is not set")
            })?;
            match env.model.as_deref() {
                Some("text-embedding-3-large") => {
                    Box::new(OpenAiProvider::text_embedding_3_large(key, explicit_dim))
                }
                _ => Box::new(OpenAiProvider::text_embedding_3_small(key, explicit_dim)),
            }
        }
        None => {
            // Identity supplied without a provider name: prefer OpenAI if
            // its key is present, otherwise Gemini.
            if let Some(key) = env.openai_key.clone() {
                match env.model.as_deref() {
                    Some("text-embedding-3-large") => {
                        Box::new(OpenAiProvider::text_embedding_3_large(key, explicit_dim))
                    }
                    _ => Box::new(OpenAiProvider::text_embedding_3_small(key, explicit_dim)),
                }
            } else if let Some(key) = env.gemini_key.clone() {
                match env.model.as_deref() {
                    Some("embedding-001") => Box::new(GeminiProvider::embedding_001(key)),
                    _ => Box::new(GeminiProvider::text_embedding_004(key)),
                }
            } else {
                return Err(unverifiable_remote(
                    "an immutable space epoch is configured but no provider API key is set",
                ));
            }
        }
        Some(_other) => {
            return Err(unverifiable_remote(
                "FRANKENSEARCH_API_PROVIDER names an unknown provider",
            ));
        }
    };

    info!(
        provider = provider.provider_name(),
        dimension = provider.dimension(),
        identity = identity.fingerprint.as_str(),
        "detected API embedder from environment"
    );

    ApiEmbedder::with_defaults(provider, Some(identity))
        .map(|embedder| Some(Arc::new(embedder.cached_default()) as Arc<dyn Embedder>))
        .map_err(|_| {
            unverifiable_remote("the configured provider and the immutable space epoch disagree")
        })
}

/// Without the `api` feature the build cannot satisfy remote intent, so
/// explicit configuration is a typed failure rather than a silent ignore.
#[cfg(not(feature = "api"))]
fn resolve_remote_intent_online(env: &RemoteIntentEnv) -> SearchResult<Option<Arc<dyn Embedder>>> {
    if env.has_explicit_intent() {
        return Err(unverifiable_remote(
            "explicit remote configuration is present but this build lacks the `api` feature",
        ));
    }
    if env.openai_key.is_some() || env.gemini_key.is_some() {
        warn!(
            "ambient provider key ignored: no frankensearch remote configuration \
             was supplied and this build lacks the `api` feature"
        );
    }
    Ok(None)
}

/// Manifest-required files that are absent from `model_dir`.
///
/// Returns the names rather than a bool so a candidate that exists but is
/// incomplete — a half-finished download — can say which files it is short of.
/// That directory looks installed to a user and is silently skipped here, which
/// makes it one of the harder "why is semantic search off?" cases to diagnose.
#[cfg(any(feature = "model2vec", feature = "fastembed"))]
fn missing_manifest_files<'a>(manifest: &'a ModelManifest, model_dir: &Path) -> Vec<&'a str> {
    manifest
        .files
        .iter()
        .filter(|file| !model_dir.join(&file.name).is_file())
        .map(|file| file.name.as_str())
        .collect()
}

#[cfg(test)]
mod tests {
    #[cfg(any(
        feature = "bundled-default-models",
        all(feature = "model2vec", not(feature = "bundled-default-models"))
    ))]
    use std::fs;

    #[cfg(all(feature = "download", feature = "model2vec"))]
    use asupersync::test_utils::run_test_with_cx;

    use super::*;
    use frankensearch_core::traits::ModelCategory;

    #[cfg(feature = "bundled-default-models")]
    #[derive(Debug, PartialEq, Eq)]
    struct ObservedModelEntry {
        file_kind: u8,
        len: u64,
        modified: std::time::SystemTime,
        created: Option<std::time::SystemTime>,
        changed: Option<(i64, i64)>,
        permission_key: u64,
        bytes: Option<Vec<u8>>,
    }

    #[cfg(feature = "bundled-default-models")]
    fn snapshot_model_tree(root: &Path) -> Vec<(PathBuf, ObservedModelEntry)> {
        fn visit(root: &Path, path: &Path, entries: &mut Vec<(PathBuf, ObservedModelEntry)>) {
            let mut children = fs::read_dir(path)
                .expect("read model tree")
                .map(|entry| entry.expect("read model tree entry").path())
                .collect::<Vec<_>>();
            children.sort();
            for child in children {
                let relative = child
                    .strip_prefix(root)
                    .expect("model tree entry under root")
                    .to_path_buf();
                let metadata = fs::symlink_metadata(&child).expect("read model tree metadata");
                let file_type = metadata.file_type();
                let file_kind = if file_type.is_dir() {
                    1
                } else if file_type.is_file() {
                    2
                } else if file_type.is_symlink() {
                    3
                } else {
                    4
                };
                #[cfg(unix)]
                let (permission_key, changed) = {
                    use std::os::unix::fs::{MetadataExt as _, PermissionsExt as _};
                    (
                        u64::from(metadata.permissions().mode()),
                        Some((metadata.ctime(), metadata.ctime_nsec())),
                    )
                };
                #[cfg(not(unix))]
                let permission_key = u64::from(metadata.permissions().readonly());
                #[cfg(not(unix))]
                let changed = None;
                entries.push((
                    relative,
                    ObservedModelEntry {
                        file_kind,
                        len: metadata.len(),
                        modified: metadata.modified().expect("read model tree mtime"),
                        created: metadata.created().ok(),
                        changed,
                        permission_key,
                        bytes: file_type
                            .is_file()
                            .then(|| fs::read(&child).expect("read model tree file")),
                    },
                ));
                if file_type.is_dir() {
                    visit(root, &child, entries);
                }
            }
        }

        if !root.exists() {
            return Vec::new();
        }
        let mut entries = Vec::new();
        visit(root, root, &mut entries);
        entries
    }

    fn detect_observationally(model_root: &Path) -> SearchResult<EmbedderStack> {
        #[cfg(all(
            feature = "download",
            any(feature = "model2vec", feature = "fastembed")
        ))]
        {
            EmbedderStack::auto_detect_with_policy(
                DetectionRoots {
                    index: None,
                    configured: Some(model_root),
                },
                DownloadPolicy::for_tests(
                    DownloadConsent::denied(Some(ConsentSource::Programmatic)),
                    true,
                    false,
                ),
                None,
            )
        }
        #[cfg(not(all(
            feature = "download",
            any(feature = "model2vec", feature = "fastembed")
        )))]
        {
            EmbedderStack::auto_detect_with_policy(
                DetectionRoots {
                    index: None,
                    configured: Some(model_root),
                },
                true,
                None,
            )
        }
    }

    #[cfg(all(feature = "bundled-default-models", feature = "hash"))]
    #[test]
    fn auto_detect_does_not_materialize_an_absent_bundled_cache() {
        let temp = tempfile::tempdir().expect("tempdir");
        let model_root = temp.path().join("absent-model-root");

        assert!(matches!(
            detect_observationally(&model_root),
            Err(SearchError::EmbedderUnavailable { .. })
        ));
        assert!(
            !model_root.exists(),
            "auto-detection must not create an absent bundled-model cache"
        );
    }

    #[cfg(all(feature = "bundled-default-models", feature = "hash"))]
    #[test]
    fn auto_detect_leaves_corrupt_bundled_bytes_and_receipts_unchanged() {
        let temp = tempfile::tempdir().expect("tempdir");
        let model_root = temp.path().join("models");
        let fast_dir = model_root.join(POTION_MODEL_NAME);
        let quality_dir = model_root.join(MINILM_MODEL_NAME);
        fs::create_dir_all(&fast_dir).expect("create corrupt fast model dir");
        fs::create_dir_all(&quality_dir).expect("create corrupt quality model dir");
        fs::write(fast_dir.join("tokenizer.json"), b"corrupt-fast-tokenizer")
            .expect("write corrupt fast bytes");
        fs::write(fast_dir.join(".verified"), b"stale-fast-receipt")
            .expect("write stale fast receipt");
        fs::write(quality_dir.join("model.onnx"), b"corrupt-quality-model")
            .expect("write corrupt quality bytes");
        fs::write(quality_dir.join(".verified"), b"stale-quality-receipt")
            .expect("write stale quality receipt");
        let before = snapshot_model_tree(&model_root);

        assert!(matches!(
            detect_observationally(&model_root),
            Err(SearchError::EmbedderUnavailable { .. })
        ));
        assert_eq!(
            snapshot_model_tree(&model_root),
            before,
            "auto-detection must not repair model bytes or mint receipts"
        );
    }

    struct MrlFixtureEmbedder {
        identity: EmbeddingIdentityBundleV1,
    }

    impl MrlFixtureEmbedder {
        fn semantic_nomic() -> Self {
            let identity = crate::model_manifest::ModelArtifactManifestV1::nomic_fastembed()
                .expect("registered Nomic manifest")
                .declared_identity_bundle(
                    frankensearch_core::generation::QuantizationFormat::F32,
                    "in-memory-f32-v1",
                )
                .expect("derive semantic MRL fixture identity");
            Self { identity }
        }
    }

    impl Embedder for MrlFixtureEmbedder {
        fn embed<'a>(&'a self, _cx: &'a Cx, _text: &'a str) -> SearchFuture<'a, Vec<f32>> {
            Box::pin(async move {
                Err(SearchError::EmbeddingFailed {
                    model: "mrl-structural-fixture".to_owned(),
                    source: "identity-only test fixture does not run inference".into(),
                })
            })
        }

        fn identity(&self) -> SearchResult<&EmbeddingIdentityBundleV1> {
            Ok(&self.identity)
        }

        fn dimension(&self) -> usize {
            usize::try_from(self.identity.space.dimension)
                .expect("fixture dimension must fit usize")
        }

        fn id(&self) -> &'static str {
            "mrl-structural-fixture"
        }

        fn model_name(&self) -> &'static str {
            "MRL structural fixture"
        }

        fn is_semantic(&self) -> bool {
            true
        }

        fn category(&self) -> ModelCategory {
            ModelCategory::TransformerEmbedder
        }

        fn supports_mrl(&self) -> bool {
            true
        }
    }

    #[cfg(all(feature = "hash", not(feature = "bundled-default-models")))]
    #[test]
    fn fast_only_detection_refuses_hash_control_and_never_carries_a_quality_tier() {
        // Planted negative: with no model bytes on disk and an explicit offline
        // policy, the fast-only detector must fail closed exactly like the
        // two-tier semantic detector (hash control is not a search engine).
        let temp = tempfile::tempdir().unwrap();
        let options = DetectOptions {
            offline: Some(true),
        };
        let refused =
            EmbedderStack::auto_detect_fast_semantic_with_options(Some(temp.path()), &options);
        assert!(
            matches!(refused, Err(SearchError::EmbedderUnavailable { .. })),
            "an empty model root must not yield a usable fast-only stack: {refused:?}"
        );

        // Positive shape: a fast-only stack built from the same parts the
        // detector produces never reports a quality tier, so a host that
        // resolves quality separately cannot be handed a half-loaded pair.
        let fast: Arc<dyn Embedder> = Arc::new(SemanticTestEmbedder::new("test-fast", 4));
        let stack = EmbedderStack::from_parts(fast, None);
        assert_eq!(stack.availability(), TwoTierAvailability::FastOnly);
        assert!(stack.quality().is_none());
        assert!(stack.require_semantic().is_ok());
    }

    #[test]
    fn auto_detect_refuses_missing_models_with_resolved_root_and_offline_guidance() {
        let temp = tempfile::tempdir().unwrap();
        let error = detect_observationally(temp.path()).unwrap_err();
        let SearchError::EmbedderUnavailable { model, reason } = error else {
            panic!("missing producer must have a typed availability refusal: {error:?}");
        };
        assert_eq!(model, "semantic");
        assert!(reason.contains(&temp.path().display().to_string()));
        assert!(reason.contains("Offline mode"));
        assert!(reason.contains("never substitutes"));
        assert!(reason.contains("fsfs download-models --model potion-multilingual-128M"));
        #[cfg(feature = "model2vec")]
        assert!(reason.contains(&temp.path().join(POTION_MODEL_NAME).display().to_string()));
        #[cfg(not(feature = "model2vec"))]
        assert!(reason.contains("--features model2vec"));
        assert_eq!(std::fs::read_dir(temp.path()).unwrap().count(), 0);
    }

    #[cfg(all(feature = "hash", not(feature = "model2vec")))]
    #[test]
    fn auto_detect_defaults_refuse_when_only_hash_can_fill_the_fast_tier() {
        let temp = tempfile::tempdir().unwrap();
        for result in [
            EmbedderStack::auto_detect(),
            EmbedderStack::auto_detect_with(Some(temp.path())),
        ] {
            assert!(matches!(
                result,
                Err(SearchError::EmbedderUnavailable { .. })
            ));
        }
        let control = EmbedderStack::from_parts(
            Arc::new(crate::hash_embedder::HashEmbedder::default_256()),
            None,
        );
        assert_eq!(control.availability(), TwoTierAvailability::HashOnly);
        assert!(matches!(
            control.require_semantic(),
            Err(SearchError::EmbedderUnavailable { .. })
        ));
    }

    #[cfg(all(feature = "model2vec", not(feature = "bundled-default-models")))]
    #[test]
    fn auto_detect_rejects_unverified_model2vec_layout() {
        let temp = tempfile::tempdir().unwrap();
        let model_dir = temp.path().join(POTION_MODEL_NAME);
        fs::create_dir_all(&model_dir).unwrap();
        create_test_model2vec_layout(&model_dir, 16, 8);

        assert!(matches!(
            detect_observationally(temp.path()),
            Err(SearchError::EmbedderUnavailable { .. })
        ));
    }

    #[cfg(all(feature = "model2vec", not(feature = "bundled-default-models")))]
    #[test]
    fn auto_detect_rejects_corrupted_model2vec_without_hash_substitution() {
        let temp = tempfile::tempdir().unwrap();
        let model_dir = temp.path().join(POTION_MODEL_NAME);
        fs::create_dir_all(&model_dir).unwrap();
        fs::write(model_dir.join("tokenizer.json"), "{}").unwrap();
        fs::write(model_dir.join("model.safetensors"), b"not-safetensors").unwrap();

        assert!(matches!(
            detect_observationally(temp.path()),
            Err(SearchError::EmbedderUnavailable { .. })
        ));
    }

    #[cfg(all(feature = "download", feature = "model2vec", feature = "hash"))]
    #[test]
    fn auto_detect_prefers_lazy_fast_embedder_when_download_enabled() {
        let temp = tempfile::tempdir().unwrap();
        let stack = EmbedderStack::auto_detect_with_policy(
            DetectionRoots {
                index: None,
                configured: Some(temp.path()),
            },
            DownloadPolicy::for_tests(
                DownloadConsent::granted(ConsentSource::Programmatic),
                false,
                false,
            ),
            None,
        )
        .unwrap();
        assert_eq!(stack.fast().id(), POTION_MODEL_NAME);
        assert_eq!(stack.fast().category(), ModelCategory::StaticEmbedder);
    }

    #[cfg(all(feature = "model2vec", feature = "hash"))]
    #[test]
    fn fast_identity_lookup_preserves_the_missing_producer_error() {
        let temp = tempfile::tempdir().unwrap();
        let options = DetectOptions {
            offline: Some(true),
        };
        let replay_error =
            EmbedderStack::verify_fast_semantic_identity_with_options(Some(temp.path()), &options)
                .unwrap_err();
        let execution_error =
            EmbedderStack::auto_detect_fast_semantic_with_options(Some(temp.path()), &options)
                .unwrap_err();
        match (replay_error, execution_error) {
            (
                SearchError::EmbedderUnavailable { model, reason },
                SearchError::EmbedderUnavailable {
                    model: execution_model,
                    reason: execution_reason,
                },
            ) => {
                assert_eq!(model, "semantic");
                assert_eq!(model, execution_model);
                assert_eq!(reason, execution_reason);
                assert!(reason.contains("fsfs download-models"));
            }
            errors => panic!("producer refusal changed: {errors:?}"),
        }
        assert_eq!(fs::read_dir(temp.path()).unwrap().count(), 0);
    }

    #[cfg(all(feature = "download", feature = "model2vec", feature = "hash"))]
    #[test]
    fn fast_identity_lookup_cannot_admit_a_lazy_declared_identity() {
        let temp = tempfile::tempdir().unwrap();
        let lazy = maybe_lazy_fast_embedder(
            Some(temp.path()),
            DownloadPolicy::for_tests(
                DownloadConsent::granted(ConsentSource::Programmatic),
                false,
                false,
            ),
        )
        .expect("download consent allows an execution-time lazy producer");
        assert!(lazy.identity().is_ok());
        assert!(matches!(
            EmbedderStack::verify_fast_semantic_identity_with_options(
                Some(temp.path()),
                &DetectOptions { offline: Some(false) },
            ),
            Err(SearchError::EmbedderUnavailable { model, .. }) if model == "semantic"
        ));
        assert_eq!(fs::read_dir(temp.path()).unwrap().count(), 0);
    }

    #[cfg(feature = "model2vec")]
    #[test]
    fn explicit_root_lists_all_its_hub_revisions_after_local_installs() {
        let temp = tempfile::tempdir().unwrap();
        let snapshots = temp
            .path()
            .join("huggingface/hub/models--minishlab--potion-multilingual-128M/snapshots");
        let earlier = snapshots.join("aaa");
        let later = snapshots.join("zzz");
        std::fs::create_dir_all(&later).unwrap();
        std::fs::create_dir_all(&earlier).unwrap();
        assert_eq!(
            fast_model_candidate_directories(Some(temp.path())),
            [
                temp.path().join(POTION_MODEL_NAME),
                temp.path().to_owned(),
                earlier,
                later,
            ]
        );
    }

    #[cfg(feature = "bundled-default-models")]
    #[test]
    fn index_build_discovers_shared_models_and_honors_an_isolated_override() {
        const INDEX_ENV: &str = "FRANKENSEARCH_TEST_SHARED_MODEL_INDEX";
        if let Some(index) = std::env::var_os(INDEX_ENV) {
            let index = Path::new(&index);
            let offline = DetectOptions {
                offline: Some(true),
            };
            let stack = EmbedderStack::auto_detect_for_index(index, None, &offline).unwrap();
            assert!(stack.fast().is_semantic());
            assert_eq!(stack.fast().id(), POTION_MODEL_NAME);
            assert!(matches!(
                EmbedderStack::auto_detect_for_index(index, Some(index), &offline),
                Err(SearchError::EmbedderUnavailable { .. })
            ));
            assert!(!index.exists());
            return;
        }

        let temp = tempfile::tempdir().unwrap();
        let shared = temp.path().join("models");
        crate::bundled_default_models::ensure_default_semantic_models(Some(&shared)).unwrap();
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .arg("index_build_discovers_shared_models_and_honors_an_isolated_override")
            .arg("--nocapture")
            .env(INDEX_ENV, temp.path().join("new-corpus"))
            .env("FRANKENSEARCH_MODEL_DIR", shared)
            .env_remove("FRANKENSEARCH_API_PROVIDER")
            .env_remove("FRANKENSEARCH_API_MODEL")
            .env_remove("FRANKENSEARCH_API_DIMENSION")
            .env_remove("FRANKENSEARCH_API_IDENTITY_JSON")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }

    #[cfg(feature = "bundled-default-models")]
    #[test]
    fn verified_versioned_install_survives_a_corrupt_flat_candidate() {
        let temp = tempfile::tempdir().unwrap();
        let provisioned = temp.path().join("provisioned");
        crate::bundled_default_models::ensure_default_semantic_models(Some(&provisioned)).unwrap();

        let root = temp.path().join("models");
        let fast_dir = root.join(POTION_MODEL_NAME);
        let quality_dir = root.join(MINILM_MODEL_NAME);
        fs::create_dir_all(&fast_dir).unwrap();
        fs::create_dir_all(&quality_dir).unwrap();
        fs::rename(provisioned.join(POTION_MODEL_NAME), fast_dir.join("v1")).unwrap();
        fs::rename(provisioned.join(MINILM_MODEL_NAME), quality_dir.join("v2")).unwrap();

        // Matching filenames in the higher-priority install are insufficient.
        fs::write(fast_dir.join("tokenizer.json"), b"broken").unwrap();
        fs::write(fast_dir.join("model.safetensors"), b"broken").unwrap();
        let options = DetectOptions {
            offline: Some(true),
        };
        let (path, identity, _) =
            EmbedderStack::verify_fast_semantic_identity_with_options(Some(&root), &options)
                .unwrap();
        assert_eq!(path, fast_dir.join("v1"));
        let stack =
            EmbedderStack::auto_detect_fast_semantic_with_options(Some(&root), &options).unwrap();
        let registration = RegisteredModel2Vec::potion_128m().unwrap();
        assert_eq!(identity, registration.verify_identity(&path).unwrap());
        assert!(stack.fast().is_semantic());
        assert_eq!(stack.fast().id(), POTION_MODEL_NAME);
        // Unit-test constructors stamp fixture identities. Exercise the loaded
        // tokenizer and matrix independently of that test-only label.
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let vector = stack.fast().embed(&cx, "search engine").await.unwrap();
            assert_eq!(
                u32::try_from(vector.len()).unwrap(),
                registration.dimension()
            );
            assert!(vector.iter().all(|value| value.is_finite()));
            assert!(vector.iter().any(|value| *value != 0.0));
        });
        assert_eq!(
            fs::read(fast_dir.join("tokenizer.json")).unwrap(),
            b"broken"
        );

        let quality = ModelManifest::minilm_v2();
        let selected = embedder_candidate_directories(Some(&root), MINILM_MODEL_NAME, MINILM_HF_ID)
            .into_iter()
            .find(|dir| quality.verify_dir(dir).is_ok());
        assert_eq!(selected, Some(quality_dir.join("v2")));
    }

    #[cfg(feature = "model2vec")]
    #[test]
    fn fast_identity_candidates_preserve_explicit_root_precedence_and_isolation() {
        let temp = tempfile::tempdir().unwrap();
        assert_eq!(
            fast_model_candidate_directories(Some(temp.path())),
            vec![
                temp.path().join(POTION_MODEL_NAME),
                temp.path().to_path_buf()
            ],
            "both execution and identity admission try the named install before a direct model root, without system discovery"
        );
    }

    #[cfg(all(feature = "download", feature = "model2vec"))]
    #[test]
    fn lazy_model2vec_returns_unavailable_when_download_is_denied() {
        let temp = tempfile::tempdir().unwrap();
        let lazy = LazyModel2VecEmbedder::new(
            Some(temp.path().to_path_buf()),
            DownloadPolicy::for_tests(
                DownloadConsent::denied(Some(ConsentSource::Programmatic)),
                false,
                false,
            ),
        )
        .unwrap();

        run_test_with_cx(|cx| async move {
            let err = lazy
                .embed(&cx, "hello world")
                .await
                .expect_err("download-denied lazy model should error");
            assert!(matches!(err, SearchError::EmbedderUnavailable { .. }));
        });
    }

    #[cfg(all(
        feature = "download",
        any(feature = "model2vec", feature = "fastembed")
    ))]
    #[test]
    fn parse_bool_flag_supports_common_values() {
        assert_eq!(parse_bool_flag("1"), Some(true));
        assert_eq!(parse_bool_flag("true"), Some(true));
        assert_eq!(parse_bool_flag("YES"), Some(true));
        assert_eq!(parse_bool_flag("0"), Some(false));
        assert_eq!(parse_bool_flag("false"), Some(false));
        assert_eq!(parse_bool_flag("off"), Some(false));
        assert_eq!(parse_bool_flag("invalid"), None);
    }

    #[cfg(all(
        feature = "download",
        any(feature = "model2vec", feature = "fastembed")
    ))]
    #[test]
    fn progress_percent_accounts_for_current_file_fraction() {
        let progress = DownloadProgress {
            file_name: "model.onnx".to_owned(),
            bytes_downloaded: 50,
            total_bytes: Some(100),
            files_completed: 1,
            files_total: 4,
            speed_bytes_per_sec: 1.0,
            eta_seconds: Some(2.0),
        };
        // 1 full file + 50% of one file over 4 total files = 37.5%
        assert_eq!(progress_percent_x100(&progress), 3_750);
    }

    #[cfg(all(feature = "model2vec", not(feature = "bundled-default-models")))]
    fn create_test_model2vec_layout(dir: &Path, vocab_size: usize, dimensions: usize) {
        let tokenizer_json = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [{
                "id": 0,
                "content": "[UNK]",
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true
            }],
            "normalizer": { "type": "Lowercase" },
            "pre_tokenizer": { "type": "Whitespace" },
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": create_test_vocab(vocab_size),
                "unk_token": "[UNK]"
            }
        });
        fs::write(
            dir.join("tokenizer.json"),
            serde_json::to_string_pretty(&tokenizer_json).unwrap(),
        )
        .unwrap();
        create_test_safetensors(dir, vocab_size, dimensions);
    }

    #[cfg(all(feature = "model2vec", not(feature = "bundled-default-models")))]
    fn create_test_vocab(vocab_size: usize) -> serde_json::Value {
        let mut vocab = serde_json::Map::new();
        vocab.insert("[UNK]".to_owned(), serde_json::Value::from(0));
        for idx in 1..vocab_size {
            vocab.insert(format!("token{idx}"), serde_json::Value::from(idx));
        }
        serde_json::Value::Object(vocab)
    }

    #[cfg(feature = "hash")]
    struct SemanticTestEmbedder {
        id: &'static str,
        dimension: usize,
    }

    #[cfg(feature = "hash")]
    impl SemanticTestEmbedder {
        const fn new(id: &'static str, dimension: usize) -> Self {
            Self { id, dimension }
        }
    }

    #[cfg(feature = "hash")]
    impl Embedder for SemanticTestEmbedder {
        fn embed<'a>(&'a self, _cx: &'a Cx, _text: &'a str) -> SearchFuture<'a, Vec<f32>> {
            let dim = self.dimension;
            Box::pin(async move { Ok(vec![0.0; dim]) })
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

    #[cfg(feature = "hash")]
    #[test]
    fn from_parts_hash_only_availability() {
        let hash = Arc::new(crate::hash_embedder::HashEmbedder::default_256());
        let stack = EmbedderStack::from_parts(hash, None);
        assert_eq!(stack.availability(), TwoTierAvailability::HashOnly);
        assert!(stack.quality().is_none());
        assert!(stack.quality_arc().is_none());
        assert_eq!(stack.fast().category(), ModelCategory::HashEmbedder);
        assert_eq!(stack.fast_embedder().id(), stack.fast().id());
    }

    #[cfg(feature = "hash")]
    #[test]
    fn from_parts_two_hash_embedders_is_hash_only() {
        let fast: Arc<dyn Embedder> = Arc::new(crate::hash_embedder::HashEmbedder::default_256());
        let quality: Arc<dyn Embedder> =
            Arc::new(crate::hash_embedder::HashEmbedder::default_384());
        let stack = EmbedderStack::from_parts(fast, Some(quality));
        assert_eq!(stack.availability(), TwoTierAvailability::HashOnly);
        assert!(
            stack.require_semantic().is_err(),
            "two hash embedders must not pass require_semantic"
        );
    }

    #[cfg(feature = "hash")]
    #[test]
    fn from_parts_semantic_pair_is_full() {
        let fast: Arc<dyn Embedder> = Arc::new(SemanticTestEmbedder::new("test-fast", 4));
        let quality: Arc<dyn Embedder> = Arc::new(SemanticTestEmbedder::new("test-quality", 4));
        let stack = EmbedderStack::from_parts(fast, Some(quality));
        assert_eq!(stack.availability(), TwoTierAvailability::Full);
        assert!(stack.quality().is_some());
        assert!(stack.quality_arc().is_some());
        assert_eq!(
            stack.quality_embedder().unwrap().id(),
            stack.quality().unwrap().id()
        );
    }

    #[cfg(feature = "hash")]
    #[test]
    fn from_parts_semantic_plus_hash_quality_is_fast_only() {
        let fast: Arc<dyn Embedder> = Arc::new(SemanticTestEmbedder::new("test-fast", 4));
        let quality: Arc<dyn Embedder> =
            Arc::new(crate::hash_embedder::HashEmbedder::default_384());
        let stack = EmbedderStack::from_parts(fast, Some(quality));
        assert_eq!(stack.availability(), TwoTierAvailability::FastOnly);
        assert!(stack.require_semantic().is_ok());
    }

    #[cfg(feature = "hash")]
    #[test]
    fn dim_reduce_rejects_zero_target_dim() {
        let inner: Arc<dyn Embedder> = Arc::new(crate::hash_embedder::HashEmbedder::default_256());
        let err = DimReduceEmbedder::new(inner, 0).expect_err("should reject target_dim=0");
        assert!(matches!(err, SearchError::InvalidConfig { .. }));
    }

    #[cfg(feature = "hash")]
    #[test]
    fn dim_reduce_rejects_target_exceeding_inner_dim() {
        let inner: Arc<dyn Embedder> = Arc::new(crate::hash_embedder::HashEmbedder::default_256());
        let err =
            DimReduceEmbedder::new(inner, 512).expect_err("should reject target_dim > inner dim");
        assert!(matches!(err, SearchError::InvalidConfig { .. }));
    }

    #[cfg(feature = "hash")]
    #[test]
    fn dim_reduce_rejects_non_mrl_embedder() {
        let inner: Arc<dyn Embedder> = Arc::new(crate::hash_embedder::HashEmbedder::default_256());
        assert!(!inner.supports_mrl());
        let err = DimReduceEmbedder::new(inner, 64).expect_err("should reject non-MRL embedder");
        assert!(matches!(err, SearchError::InvalidConfig { .. }));
    }

    #[test]
    fn dim_reduce_derives_structural_identity() {
        let inner: Arc<dyn Embedder> = Arc::new(MrlFixtureEmbedder::semantic_nomic());
        assert!(inner.is_semantic());
        assert!(inner.supports_mrl());
        let parent = inner.identity().unwrap().clone();
        let reduced = DimReduceEmbedder::new(inner, 4).unwrap();
        let child = reduced.identity().unwrap();
        child.validate().unwrap();
        let projection = child.space.projection.as_ref().unwrap();
        assert_eq!(
            projection.parent_space_fingerprint,
            parent.space.fingerprint()
        );
        assert_eq!(projection.source_dimension, 768);
        assert_eq!(projection.output_dimension, 4);
        assert_eq!(child.storage.dimension, 4);
    }

    #[cfg(feature = "hash")]
    #[test]
    fn with_mrl_target_dim_zero_is_rejected() {
        let fast: Arc<dyn Embedder> = Arc::new(crate::hash_embedder::HashEmbedder::default_256());
        let stack = EmbedderStack::from_parts(fast, None);
        let err = stack
            .with_mrl_target_dim(0)
            .expect_err("should reject target_dim=0");
        assert!(matches!(err, SearchError::InvalidConfig { .. }));
    }

    #[cfg(feature = "hash")]
    #[test]
    fn with_mrl_passthrough_when_non_mrl() {
        let fast: Arc<dyn Embedder> = Arc::new(crate::hash_embedder::HashEmbedder::default_256());
        let stack = EmbedderStack::from_parts(fast, None);
        // hash embedder doesn't support MRL, so with_mrl_target_dim should
        // pass through without wrapping (target_dim < dimension but !supports_mrl)
        let stack = stack.with_mrl_target_dim(64).unwrap();
        assert_eq!(stack.availability(), TwoTierAvailability::HashOnly);
        // dimension should be unchanged since wrapping was skipped
        assert_eq!(stack.fast().dimension(), 256);
    }

    #[cfg(feature = "hash")]
    #[test]
    fn embedder_stack_debug_format() {
        let fast: Arc<dyn Embedder> = Arc::new(crate::hash_embedder::HashEmbedder::default_256());
        let stack = EmbedderStack::from_parts(fast, None);
        let debug = format!("{stack:?}");
        assert!(debug.contains("EmbedderStack"));
        assert!(debug.contains("HashOnly"));
    }

    // ─── Offline Fallback Diagnostic Tests ───────────────────────────────────

    #[cfg(feature = "hash")]
    #[test]
    fn availability_is_degraded_for_hash_only() {
        assert!(TwoTierAvailability::HashOnly.is_degraded());
        assert!(TwoTierAvailability::FastOnly.is_degraded());
        assert!(!TwoTierAvailability::Full.is_degraded());
    }

    #[cfg(feature = "hash")]
    #[test]
    fn availability_display_format() {
        let full = format!("{}", TwoTierAvailability::Full);
        assert!(full.contains("full"));
        let fast = format!("{}", TwoTierAvailability::FastOnly);
        assert!(fast.contains("degraded"));
        let hash = format!("{}", TwoTierAvailability::HashOnly);
        assert!(hash.contains("minimal"));
    }

    #[cfg(feature = "hash")]
    #[test]
    fn degradation_summary_none_for_full() {
        assert!(TwoTierAvailability::Full.degradation_summary().is_none());
    }

    #[cfg(feature = "hash")]
    #[test]
    fn degradation_summary_present_for_degraded() {
        assert!(
            TwoTierAvailability::FastOnly
                .degradation_summary()
                .unwrap()
                .contains("Quality model")
        );
        let hash_summary = TwoTierAvailability::HashOnly.degradation_summary().unwrap();
        assert!(
            hash_summary.contains("not semantic search")
                && !hash_summary.contains("reduced relevance"),
            "hash-only must not be framed as weaker semantic search: {hash_summary}"
        );
    }

    #[cfg(feature = "hash")]
    #[test]
    fn diagnose_hash_only_provides_suggestions() {
        let fast: Arc<dyn Embedder> = Arc::new(crate::hash_embedder::HashEmbedder::default_256());
        let stack = EmbedderStack::from_parts(fast, None);
        let diag = stack.diagnose();
        assert_eq!(diag.availability, TwoTierAvailability::HashOnly);
        assert!(matches!(diag.fast_status, ModelStatus::HashFallback));
        assert!(!diag.suggestions.is_empty());
        assert!(
            diag.suggestions
                .iter()
                .any(|s| s.contains("FRANKENSEARCH_MODEL_DIR"))
        );
        #[cfg(not(feature = "bundled-default-models"))]
        assert!(diag.suggestions.iter().any(|s| s.contains("air-gapped")));
        #[cfg(feature = "bundled-default-models")]
        assert!(
            diag.suggestions
                .iter()
                .any(|s| s.contains("download-models"))
        );
    }

    #[cfg(feature = "hash")]
    #[test]
    fn diagnose_full_has_no_suggestions() {
        let fast: Arc<dyn Embedder> = Arc::new(SemanticTestEmbedder::new("test-fast", 4));
        let quality: Arc<dyn Embedder> = Arc::new(SemanticTestEmbedder::new("test-quality", 4));
        let stack = EmbedderStack::from_parts(fast, Some(quality));
        let diag = stack.diagnose();
        assert_eq!(diag.availability, TwoTierAvailability::Full);
        assert!(diag.suggestions.is_empty());
    }

    #[cfg(feature = "hash")]
    #[test]
    fn degradation_message_none_when_full() {
        let fast: Arc<dyn Embedder> = Arc::new(SemanticTestEmbedder::new("test-fast", 4));
        let quality: Arc<dyn Embedder> = Arc::new(SemanticTestEmbedder::new("test-quality", 4));
        let stack = EmbedderStack::from_parts(fast, Some(quality));
        assert!(stack.degradation_message().is_none());
    }

    #[cfg(feature = "hash")]
    #[test]
    fn degradation_message_present_when_degraded() {
        let fast: Arc<dyn Embedder> = Arc::new(crate::hash_embedder::HashEmbedder::default_256());
        let stack = EmbedderStack::from_parts(fast, None);
        let msg = stack
            .degradation_message()
            .expect("should be present for hash-only");
        assert!(msg.contains("Model cache:"));
        assert!(msg.contains("FRANKENSEARCH_MODEL_DIR"));
        assert!(
            msg.contains("not semantic search")
                && msg.contains("cannot repair a hash-written index")
                && !msg.contains("reduced relevance")
                && !msg.contains("To improve search quality"),
            "hash-only message must not sound like a quality downgrade: {msg}"
        );
    }

    #[cfg(feature = "hash")]
    #[test]
    fn model_status_display_ready() {
        let status = ModelStatus::Ready {
            id: "test-model".to_owned(),
        };
        let display = format!("{status}");
        assert!(display.contains("ready"));
        assert!(display.contains("test-model"));
    }

    #[cfg(feature = "hash")]
    #[test]
    fn model_status_display_not_found() {
        let status = ModelStatus::NotFound {
            model_name: "test-model".to_owned(),
            hf_repo_url: "https://huggingface.co/test/model".to_owned(),
            searched_paths: vec![],
        };
        let display = format!("{status}");
        assert!(display.contains("NOT FOUND"));
        assert!(display.contains("https://huggingface.co/test/model"));
    }

    #[cfg(feature = "hash")]
    #[test]
    fn model_status_display_download_blocked() {
        let status = ModelStatus::DownloadBlocked {
            model_name: "test-model".to_owned(),
            reason: "offline mode".to_owned(),
        };
        let display = format!("{status}");
        assert!(display.contains("BLOCKED"));
        assert!(display.contains("offline mode"));
    }

    #[cfg(feature = "hash")]
    #[test]
    fn model_status_display_feature_disabled() {
        let status = ModelStatus::FeatureDisabled {
            feature_flag: "fastembed".to_owned(),
        };
        let display = format!("{status}");
        assert!(display.contains("DISABLED"));
        assert!(display.contains("fastembed"));
    }

    #[cfg(feature = "hash")]
    #[test]
    fn diagnostic_display_includes_all_sections() {
        let diag = ModelAvailabilityDiagnostic {
            availability: TwoTierAvailability::HashOnly,
            cache_dir: std::path::PathBuf::from("/tmp/test-cache"),
            offline: false,
            fast_status: ModelStatus::HashFallback,
            quality_status: ModelStatus::FeatureDisabled {
                feature_flag: "fastembed".to_owned(),
            },
            suggestions: vec!["Fix something".to_owned()],
        };
        let display = format!("{diag}");
        assert!(display.contains("minimal"));
        assert!(display.contains("/tmp/test-cache"));
        assert!(display.contains("hash control"));
        assert!(display.contains("Fix something"));
    }

    #[cfg(feature = "hash")]
    #[test]
    fn diagnostic_display_offline_mode_indicator() {
        let diag = ModelAvailabilityDiagnostic {
            availability: TwoTierAvailability::HashOnly,
            cache_dir: std::path::PathBuf::from("/tmp/test-cache"),
            offline: true,
            fast_status: ModelStatus::HashFallback,
            quality_status: ModelStatus::DownloadBlocked {
                model_name: "test".to_owned(),
                reason: "offline".to_owned(),
            },
            suggestions: vec![],
        };
        let display = format!("{diag}");
        assert!(display.contains("OFFLINE"));
    }

    // ─── bd-1il3 tests begin ───

    #[test]
    fn two_tier_availability_clone_copy_eq() {
        let a = TwoTierAvailability::Full;
        let b = a;
        assert_eq!(a, b);
        #[allow(clippy::clone_on_copy)]
        let c = a.clone();
        assert_eq!(a, c);
        assert_ne!(TwoTierAvailability::Full, TwoTierAvailability::HashOnly);
        assert_ne!(TwoTierAvailability::FastOnly, TwoTierAvailability::HashOnly);
    }

    #[test]
    fn two_tier_availability_debug() {
        let debug = format!("{:?}", TwoTierAvailability::Full);
        assert_eq!(debug, "Full");
        let debug = format!("{:?}", TwoTierAvailability::FastOnly);
        assert_eq!(debug, "FastOnly");
        let debug = format!("{:?}", TwoTierAvailability::HashOnly);
        assert_eq!(debug, "HashOnly");
    }

    #[test]
    fn model_status_debug_all_variants() {
        let ready = ModelStatus::Ready {
            id: "test".to_owned(),
        };
        let debug = format!("{ready:?}");
        assert!(debug.contains("Ready"));
        assert!(debug.contains("test"));

        let not_found = ModelStatus::NotFound {
            model_name: "m".to_owned(),
            hf_repo_url: "url".to_owned(),
            searched_paths: vec![],
        };
        let debug = format!("{not_found:?}");
        assert!(debug.contains("NotFound"));

        let blocked = ModelStatus::DownloadBlocked {
            model_name: "m".to_owned(),
            reason: "r".to_owned(),
        };
        let debug = format!("{blocked:?}");
        assert!(debug.contains("DownloadBlocked"));

        let disabled = ModelStatus::FeatureDisabled {
            feature_flag: "f".to_owned(),
        };
        let debug = format!("{disabled:?}");
        assert!(debug.contains("FeatureDisabled"));

        let hash = ModelStatus::HashFallback;
        let debug = format!("{hash:?}");
        assert!(debug.contains("HashFallback"));
    }

    #[test]
    fn model_status_clone_all_variants() {
        // Verify Clone works for each variant by cloning into a Vec and formatting
        fn clone_and_format(status: &ModelStatus) -> String {
            format!("{}", status.clone())
        }

        assert!(
            clone_and_format(&ModelStatus::Ready {
                id: "test".to_owned(),
            })
            .contains("test")
        );

        assert!(
            clone_and_format(&ModelStatus::NotFound {
                model_name: "m".to_owned(),
                hf_repo_url: "u".to_owned(),
                searched_paths: vec![std::path::PathBuf::from("/tmp/p")],
            })
            .contains("NOT FOUND")
        );

        assert!(
            clone_and_format(&ModelStatus::DownloadBlocked {
                model_name: "m".to_owned(),
                reason: "r".to_owned(),
            })
            .contains("BLOCKED")
        );

        assert!(
            clone_and_format(&ModelStatus::FeatureDisabled {
                feature_flag: "f".to_owned(),
            })
            .contains("DISABLED")
        );

        assert!(clone_and_format(&ModelStatus::HashFallback).contains("hash control"));
    }

    #[test]
    fn model_status_hash_fallback_display() {
        let status = ModelStatus::HashFallback;
        let display = format!("{status}");
        assert_eq!(display, "hash control (not a semantic model)");
    }

    #[test]
    fn model_availability_diagnostic_clone_debug() {
        let diag = ModelAvailabilityDiagnostic {
            availability: TwoTierAvailability::Full,
            cache_dir: std::path::PathBuf::from("/tmp/cache"),
            offline: false,
            fast_status: ModelStatus::Ready {
                id: "fast".to_owned(),
            },
            quality_status: ModelStatus::Ready {
                id: "quality".to_owned(),
            },
            suggestions: vec![],
        };
        let cloned = diag.clone();
        assert_eq!(cloned.availability, TwoTierAvailability::Full);
        assert!(!cloned.offline);
        assert!(cloned.suggestions.is_empty());

        let debug = format!("{diag:?}");
        assert!(debug.contains("ModelAvailabilityDiagnostic"));
        assert!(debug.contains("Full"));
    }

    #[test]
    fn diagnostic_display_no_suggestions_skips_resolve_section() {
        let diag = ModelAvailabilityDiagnostic {
            availability: TwoTierAvailability::Full,
            cache_dir: std::path::PathBuf::from("/tmp/cache"),
            offline: false,
            fast_status: ModelStatus::Ready {
                id: "fast".to_owned(),
            },
            quality_status: ModelStatus::Ready {
                id: "quality".to_owned(),
            },
            suggestions: vec![],
        };
        let display = format!("{diag}");
        assert!(!display.contains("To resolve:"));
    }

    #[cfg(feature = "hash")]
    #[test]
    fn embedder_stack_clone() {
        let fast: Arc<dyn Embedder> = Arc::new(crate::hash_embedder::HashEmbedder::default_256());
        let stack = EmbedderStack::from_parts(fast, None);
        let cloned = stack.clone();
        assert_eq!(cloned.availability(), stack.availability());
        assert_eq!(cloned.fast().id(), stack.fast().id());
    }

    #[cfg(feature = "hash")]
    #[test]
    fn embedder_stack_fast_arc_returns_same_id() {
        let fast: Arc<dyn Embedder> = Arc::new(crate::hash_embedder::HashEmbedder::default_256());
        let stack = EmbedderStack::from_parts(fast, None);
        let arc = stack.fast_arc();
        assert_eq!(arc.id(), stack.fast().id());
    }

    #[cfg(all(
        feature = "download",
        any(feature = "model2vec", feature = "fastembed")
    ))]
    #[test]
    fn format_bytes_edge_cases() {
        assert_eq!(format_bytes(0), "0 B");
        assert_eq!(format_bytes(1), "1 B");
        assert_eq!(format_bytes(1023), "1023 B");
        assert_eq!(format_bytes(1024), "1.0 KB");
        assert_eq!(format_bytes(1536), "1.5 KB");
        assert_eq!(format_bytes(1024 * 1024), "1.0 MB");
        assert_eq!(format_bytes(1024 * 1024 * 1024), "1.0 GB");
        assert_eq!(
            format_bytes(1024 * 1024 * 1024 + 512 * 1024 * 1024),
            "1.5 GB"
        );
    }

    #[cfg(all(
        feature = "download",
        any(feature = "model2vec", feature = "fastembed")
    ))]
    #[test]
    fn format_speed_edge_cases() {
        assert_eq!(format_speed(0.0), "0 B/s");
        assert_eq!(format_speed(-1.0), "0 B/s");
        assert_eq!(format_speed(f64::NAN), "0 B/s");
        assert_eq!(format_speed(f64::INFINITY), "0 B/s");
        assert_eq!(format_speed(f64::NEG_INFINITY), "0 B/s");
        assert_eq!(format_speed(500.0), "500 B/s");
        assert!(format_speed(2048.0).contains("KB/s"));
        assert!(format_speed(2.0 * 1024.0 * 1024.0).contains("MB/s"));
        assert!(format_speed(2.0 * 1024.0 * 1024.0 * 1024.0).contains("GB/s"));
    }

    #[cfg(all(
        feature = "download",
        any(feature = "model2vec", feature = "fastembed")
    ))]
    #[test]
    fn format_eta_edge_cases() {
        assert_eq!(format_eta(None), "?");
        assert_eq!(format_eta(Some(f64::NAN)), "?");
        assert_eq!(format_eta(Some(f64::INFINITY)), "?");
        assert_eq!(format_eta(Some(-1.0)), "?");
        assert_eq!(format_eta(Some(0.0)), "0.0s");
        assert_eq!(format_eta(Some(5.5)), "5.5s");
    }

    #[cfg(all(
        feature = "download",
        any(feature = "model2vec", feature = "fastembed")
    ))]
    #[test]
    fn render_progress_bar_edge_cases() {
        let empty_bar = render_progress_bar(0);
        assert_eq!(empty_bar.len(), PROGRESS_BAR_WIDTH);
        assert!(empty_bar.chars().all(|c| c == ' '));

        let full_bar = render_progress_bar(10_000);
        assert_eq!(full_bar.len(), PROGRESS_BAR_WIDTH);
        assert!(full_bar.chars().all(|c| c == '='));

        let half_bar = render_progress_bar(5_000);
        assert_eq!(half_bar.len(), PROGRESS_BAR_WIDTH);
        let filled = half_bar.chars().filter(|&c| c == '=').count();
        assert_eq!(filled, PROGRESS_BAR_WIDTH / 2);

        // Over 100% should clamp
        let bar_over = render_progress_bar(20_000);
        assert_eq!(bar_over.len(), PROGRESS_BAR_WIDTH);
        assert!(bar_over.chars().all(|c| c == '='));
    }

    #[cfg(all(
        feature = "download",
        any(feature = "model2vec", feature = "fastembed")
    ))]
    #[test]
    fn parse_bool_flag_whitespace_and_on() {
        assert_eq!(parse_bool_flag(" 1 "), Some(true));
        assert_eq!(parse_bool_flag("  true  "), Some(true));
        assert_eq!(parse_bool_flag("on"), Some(true));
        assert_eq!(parse_bool_flag("ON"), Some(true));
        assert_eq!(parse_bool_flag("On"), Some(true));
        assert_eq!(parse_bool_flag("no"), Some(false));
        assert_eq!(parse_bool_flag("NO"), Some(false));
        assert_eq!(parse_bool_flag("No"), Some(false));
        assert_eq!(parse_bool_flag(""), None);
        assert_eq!(parse_bool_flag("   "), None);
        assert_eq!(parse_bool_flag("maybe"), None);
    }

    #[cfg(all(
        feature = "download",
        any(feature = "model2vec", feature = "fastembed")
    ))]
    #[test]
    fn progress_percent_zero_files_completed() {
        let progress = DownloadProgress {
            file_name: "model.onnx".to_owned(),
            bytes_downloaded: 0,
            total_bytes: Some(100),
            files_completed: 0,
            files_total: 2,
            speed_bytes_per_sec: 0.0,
            eta_seconds: None,
        };
        assert_eq!(progress_percent_x100(&progress), 0);
    }

    #[cfg(all(
        feature = "download",
        any(feature = "model2vec", feature = "fastembed")
    ))]
    #[test]
    fn progress_percent_all_files_completed() {
        let progress = DownloadProgress {
            file_name: "last.onnx".to_owned(),
            bytes_downloaded: 100,
            total_bytes: Some(100),
            files_completed: 3,
            files_total: 4,
            speed_bytes_per_sec: 1000.0,
            eta_seconds: Some(0.0),
        };
        // 3 complete files + 100% of current file / 4 total = 100%
        assert_eq!(progress_percent_x100(&progress), 10_000);
    }

    #[cfg(all(
        feature = "download",
        any(feature = "model2vec", feature = "fastembed")
    ))]
    #[test]
    fn progress_percent_no_total_bytes() {
        let progress = DownloadProgress {
            file_name: "model.onnx".to_owned(),
            bytes_downloaded: 50,
            total_bytes: None,
            files_completed: 1,
            files_total: 2,
            speed_bytes_per_sec: 100.0,
            eta_seconds: None,
        };
        // No total_bytes means current file contributes 0%
        // 1 complete / 2 total = 50% = 5000
        assert_eq!(progress_percent_x100(&progress), 5_000);
    }

    #[cfg(all(
        feature = "download",
        any(feature = "model2vec", feature = "fastembed")
    ))]
    #[test]
    fn download_policy_can_download_logic() {
        use crate::model_manifest::ConsentSource;

        let allowed = DownloadPolicy::for_tests(
            DownloadConsent::granted(ConsentSource::Programmatic),
            false,
            false,
        );
        assert!(allowed.can_download());

        let offline = DownloadPolicy::for_tests(
            DownloadConsent::granted(ConsentSource::Programmatic),
            true,
            false,
        );
        assert!(!offline.can_download());

        let denied = DownloadPolicy::for_tests(
            DownloadConsent::denied(Some(ConsentSource::Programmatic)),
            false,
            false,
        );
        assert!(!denied.can_download());
    }

    #[cfg(all(
        feature = "download",
        any(feature = "model2vec", feature = "fastembed")
    ))]
    #[test]
    fn download_policy_blocked_reason_offline() {
        let policy = DownloadPolicy::for_tests(
            DownloadConsent::granted(ConsentSource::Programmatic),
            true,
            false,
        );
        let reason = policy.blocked_reason();
        assert!(reason.contains("OFFLINE"));
    }

    #[cfg(all(
        feature = "download",
        any(feature = "model2vec", feature = "fastembed")
    ))]
    #[test]
    fn download_policy_blocked_reason_consent_denied() {
        let policy = DownloadPolicy::for_tests(
            DownloadConsent::denied(Some(ConsentSource::Environment)),
            false,
            false,
        );
        let reason = policy.blocked_reason();
        assert!(reason.contains("consent denied"));
    }

    // ─── bd-1il3 tests end ───

    #[cfg(all(feature = "model2vec", not(feature = "bundled-default-models")))]
    fn create_test_safetensors(dir: &Path, vocab_size: usize, dimensions: usize) {
        use std::collections::HashMap;

        let mut data = Vec::with_capacity(vocab_size * dimensions * 4);
        for row in 0..vocab_size {
            for col in 0..dimensions {
                #[allow(clippy::cast_precision_loss)]
                let value = (row as f32).mul_add(0.01, (col as f32) * 0.001);
                data.extend_from_slice(&value.to_le_bytes());
            }
        }

        let mut tensors = HashMap::new();
        tensors.insert(
            "embeddings".to_owned(),
            safetensors::tensor::TensorView::new(
                safetensors::Dtype::F32,
                vec![vocab_size, dimensions],
                &data,
            )
            .unwrap(),
        );
        let encoded = safetensors::tensor::serialize(&tensors, None).unwrap();
        fs::write(dir.join("model.safetensors"), encoded).unwrap();
    }
}

#[cfg(test)]
mod remote_intent_tests {
    use std::cell::Cell;

    use frankensearch_core::SearchError;

    use super::{
        DetectOptions, RemoteIntentEnv, resolve_remote_intent, resolve_remote_intent_with,
    };

    fn expect_unverifiable(env: &RemoteIntentEnv, context: &str) {
        match resolve_remote_intent(DetectOptions::default(), env) {
            Err(SearchError::UnverifiableRemoteSpace { .. }) => {}
            Err(other) => panic!("{context}: expected UnverifiableRemoteSpace, got {other:?}"),
            Ok((_, Some(_))) => {
                panic!("{context}: expected typed failure, got a verified embedder")
            }
            Ok((_, None)) => panic!("{context}: explicit intent silently degraded to None"),
        }
    }

    #[test]
    fn no_intent_and_no_keys_is_none() {
        let (offline, outcome) =
            resolve_remote_intent(DetectOptions::default(), &RemoteIntentEnv::default())
                .expect("no intent is not an error");
        assert!(!offline);
        assert!(outcome.is_none());
    }

    #[test]
    fn ambient_provider_key_without_intent_stays_none() {
        let env = RemoteIntentEnv {
            openai_key: Some("sk-ambient-unrelated-tool".to_owned()),
            ..RemoteIntentEnv::default()
        };
        let (offline, outcome) = resolve_remote_intent(DetectOptions::default(), &env)
            .expect("ambient key is not intent");
        assert!(!offline);
        assert!(outcome.is_none());
    }

    #[test]
    fn explicit_offline_rejects_remote_intent_before_construction() {
        let env = RemoteIntentEnv {
            offline: Some("false".to_owned()),
            provider: Some("openai".to_owned()),
            identity_json: Some("{malformed identity".to_owned()),
            openai_key: Some("sk-test".to_owned()),
            ..RemoteIntentEnv::default()
        };
        let construction_calls = Cell::new(0);

        let outcome = resolve_remote_intent_with(
            DetectOptions {
                offline: Some(true),
            },
            &env,
            |_| {
                construction_calls.set(construction_calls.get() + 1);
                Ok(Some(()))
            },
        );

        assert!(matches!(
            outcome,
            Err(SearchError::EmbedderUnavailable { .. })
        ));
        assert_eq!(construction_calls.get(), 0);
    }

    #[test]
    fn explicit_offline_ignores_ambient_credentials_without_construction() {
        let env = RemoteIntentEnv {
            openai_key: Some("sk-ambient-unrelated-tool".to_owned()),
            gemini_key: Some("ambient-gemini-key".to_owned()),
            ..RemoteIntentEnv::default()
        };
        let construction_calls = Cell::new(0);

        let (offline, outcome) = resolve_remote_intent_with(
            DetectOptions {
                offline: Some(true),
            },
            &env,
            |_| {
                construction_calls.set(construction_calls.get() + 1);
                Ok(Some(()))
            },
        )
        .expect("ambient credentials are not explicit remote intent");

        assert!(offline);
        assert!(outcome.is_none());
        assert_eq!(construction_calls.get(), 0);
    }

    #[test]
    fn explicit_online_overrides_offline_environment_and_constructs_once() {
        let env = RemoteIntentEnv {
            offline: Some("true".to_owned()),
            provider: Some("openai".to_owned()),
            ..RemoteIntentEnv::default()
        };
        let construction_calls = Cell::new(0);

        let (offline, outcome) = resolve_remote_intent_with(
            DetectOptions {
                offline: Some(false),
            },
            &env,
            |_| {
                construction_calls.set(construction_calls.get() + 1);
                Ok(Some(41_u8))
            },
        )
        .expect("explicit online policy must override the environment");

        assert!(!offline);
        assert_eq!(outcome, Some(41));
        assert_eq!(construction_calls.get(), 1);
    }

    #[test]
    fn explicit_offline_does_not_parse_malformed_environment() {
        let env = RemoteIntentEnv {
            offline: Some("definitely".to_owned()),
            ..RemoteIntentEnv::default()
        };
        let construction_calls = Cell::new(0);

        let (offline, outcome) = resolve_remote_intent_with(
            DetectOptions {
                offline: Some(true),
            },
            &env,
            |_| {
                construction_calls.set(construction_calls.get() + 1);
                Ok(Some(()))
            },
        )
        .expect("explicit offline policy must dominate malformed ambient policy");

        assert!(offline);
        assert!(outcome.is_none());
        assert_eq!(construction_calls.get(), 0);
    }

    #[test]
    fn explicit_online_does_not_parse_malformed_environment() {
        let env = RemoteIntentEnv {
            offline: Some("definitely".to_owned()),
            ..RemoteIntentEnv::default()
        };
        let construction_calls = Cell::new(0);

        let (offline, outcome) = resolve_remote_intent_with(
            DetectOptions {
                offline: Some(false),
            },
            &env,
            |_| {
                construction_calls.set(construction_calls.get() + 1);
                Ok(Some(19_u8))
            },
        )
        .expect("explicit online policy must dominate malformed ambient policy");

        assert!(!offline);
        assert_eq!(outcome, Some(19));
        assert_eq!(construction_calls.get(), 1);
    }

    #[test]
    fn deferred_malformed_offline_environment_fails_before_construction() {
        let env = RemoteIntentEnv {
            offline: Some("definitely".to_owned()),
            ..RemoteIntentEnv::default()
        };
        let construction_calls = Cell::new(0);

        let outcome = resolve_remote_intent_with(DetectOptions::default(), &env, |_| {
            construction_calls.set(construction_calls.get() + 1);
            Ok(Some(()))
        });

        assert!(
            matches!(&outcome, Err(SearchError::InvalidConfig { .. })),
            "malformed ambient offline policy must fail as InvalidConfig"
        );
        let Err(SearchError::InvalidConfig {
            field,
            value,
            reason,
        }) = outcome
        else {
            return;
        };
        assert_eq!(field, super::OFFLINE_ENV);
        assert_eq!(value, "definitely");
        assert!(reason.contains("boolean flag"));
        assert_eq!(construction_calls.get(), 0);
    }

    #[test]
    fn deferred_policy_honors_offline_environment_without_construction() {
        let env = RemoteIntentEnv {
            offline: Some("yes".to_owned()),
            provider: Some("gemini".to_owned()),
            ..RemoteIntentEnv::default()
        };
        let construction_calls = Cell::new(0);

        let outcome = resolve_remote_intent_with(DetectOptions::default(), &env, |_| {
            construction_calls.set(construction_calls.get() + 1);
            Ok(Some(()))
        });

        assert!(matches!(
            outcome,
            Err(SearchError::EmbedderUnavailable { .. })
        ));
        assert_eq!(construction_calls.get(), 0);
    }

    #[test]
    fn deferred_policy_honors_online_environment_and_constructs_once() {
        let env = RemoteIntentEnv {
            offline: Some("off".to_owned()),
            provider: Some("gemini".to_owned()),
            ..RemoteIntentEnv::default()
        };
        let construction_calls = Cell::new(0);

        let (offline, outcome) = resolve_remote_intent_with(DetectOptions::default(), &env, |_| {
            construction_calls.set(construction_calls.get() + 1);
            Ok(Some(73_u8))
        })
        .expect("deferred policy must honor an online environment");

        assert!(!offline);
        assert_eq!(outcome, Some(73));
        assert_eq!(construction_calls.get(), 1);
    }

    #[test]
    fn explicit_provider_without_identity_fails_closed() {
        let env = RemoteIntentEnv {
            provider: Some("openai".to_owned()),
            openai_key: Some("sk-test".to_owned()),
            ..RemoteIntentEnv::default()
        };
        expect_unverifiable(&env, "provider without identity");
    }

    #[test]
    fn explicit_model_alone_is_intent_and_fails_closed_without_identity() {
        let env = RemoteIntentEnv {
            model: Some("text-embedding-3-small".to_owned()),
            ..RemoteIntentEnv::default()
        };
        expect_unverifiable(&env, "model without identity");
    }

    #[cfg(feature = "api")]
    #[test]
    fn malformed_identity_fails_closed() {
        let env = RemoteIntentEnv {
            identity_json: Some("{not json".to_owned()),
            openai_key: Some("sk-test".to_owned()),
            ..RemoteIntentEnv::default()
        };
        expect_unverifiable(&env, "malformed identity");
    }

    #[cfg(feature = "api")]
    #[test]
    fn structurally_empty_identity_fails_closed() {
        let env = RemoteIntentEnv {
            identity_json: Some("{}".to_owned()),
            ..RemoteIntentEnv::default()
        };
        expect_unverifiable(&env, "empty identity object");
    }

    #[cfg(feature = "hash")]
    #[test]
    fn embedder_stack_into_coalescing_batches_fast_and_quality_tiers() {
        use super::{Arc, Embedder, EmbedderStack};
        use crate::HashEmbedder;
        use crate::batch_coalescer::{CoalescerConfig, CoalescerLimits};
        use asupersync::test_utils::run_test_with_cx;
        use std::task::{Context, Poll, Waker};

        run_test_with_cx(|cx| async move {
            let fast = Arc::new(HashEmbedder::default_256());
            let quality = Arc::new(HashEmbedder::default_384());
            let expected_fast_a = fast.embed(&cx, "alpha").await.unwrap();
            let expected_fast_b = fast.embed(&cx, "beta").await.unwrap();
            let expected_qual_a = quality.embed(&cx, "alpha").await.unwrap();
            let expected_qual_b = quality.embed(&cx, "beta").await.unwrap();

            let stack = EmbedderStack::from_parts(fast, Some(quality));
            let (coalesced_stack, mut fast_dispatcher, quality_dispatcher) = stack
                .into_coalescing(
                    &cx,
                    CoalescerConfig {
                        max_batch_size: 8,
                        max_wait_ms: 0,
                        min_batch_size: 1,
                        use_priority_lanes: true,
                    },
                    CoalescerLimits {
                        max_outstanding_requests: 16,
                        max_outstanding_text_bytes: 4096,
                    },
                )
                .expect("wrap stack in coalescing embedders");
            let mut quality_dispatcher = quality_dispatcher.expect("quality dispatcher present");

            let mut fast_fut_a = coalesced_stack.fast().embed(&cx, "alpha");
            let mut fast_fut_b = coalesced_stack.fast().embed(&cx, "beta");
            let noop = Waker::noop();
            let mut poll_cx = Context::from_waker(noop);
            assert!(matches!(
                fast_fut_a.as_mut().poll(&mut poll_cx),
                Poll::Pending
            ));
            assert!(matches!(
                fast_fut_b.as_mut().poll(&mut poll_cx),
                Poll::Pending
            ));

            assert_eq!(fast_dispatcher.dispatch_ready(&cx).await.unwrap(), 2);
            assert_eq!(fast_fut_a.await.unwrap(), expected_fast_a);
            assert_eq!(fast_fut_b.await.unwrap(), expected_fast_b);

            let qual = coalesced_stack.quality().expect("quality tier present");
            let mut qual_fut_a = qual.embed(&cx, "alpha");
            let mut qual_fut_b = qual.embed(&cx, "beta");
            assert!(matches!(
                qual_fut_a.as_mut().poll(&mut poll_cx),
                Poll::Pending
            ));
            assert!(matches!(
                qual_fut_b.as_mut().poll(&mut poll_cx),
                Poll::Pending
            ));

            assert_eq!(quality_dispatcher.dispatch_ready(&cx).await.unwrap(), 2);
            assert_eq!(qual_fut_a.await.unwrap(), expected_qual_a);
            assert_eq!(qual_fut_b.await.unwrap(), expected_qual_b);
        });
    }
}
