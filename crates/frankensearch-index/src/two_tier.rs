//! Two-tier index wrapper for fast and quality vector indices.
//!
//! `TwoTierIndex` provides a single object that coordinates:
//! - fast-tier retrieval from `vector.fast.idx` (or `vector.idx` fallback)
//! - optional quality-tier rescoring from `vector.quality.idx`
//! - doc-id alignment between both tiers

#[cfg(feature = "ann")]
use std::collections::HashSet;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::io::{Read as _, Seek as _, SeekFrom};
use std::path::{Path, PathBuf};
#[cfg(feature = "ann")]
use std::sync::atomic::AtomicU64;
use std::sync::atomic::{AtomicU8, Ordering as AtomicOrdering};
use std::sync::{Arc, OnceLock};

use frankensearch_core::config::ZeroSignalReason;
use frankensearch_core::filter::{IncludeDocIdsFilter, SearchFilter};
use frankensearch_core::generation::{
    EmbedderTierTag, EmbeddingIdentityBundleV1, EmbeddingSpaceKindV1,
};
use frankensearch_core::{
    BoundQueryEmbedding, Cx, DocId, RetrievalTopology, SearchCoverageV1, SearchError, SearchResult,
    SpaceIdentityAdmission, TierQueryCoverageV1, TieredQueryEmbeddings, TwoTierConfig, VectorHit,
};
use tracing::{debug, info, warn};

#[cfg(all(feature = "ann", test))]
use crate::hnsw::HNSW_META_FORMAT_CURRENT;
#[cfg(feature = "ann")]
use crate::hnsw::HnswLoadDisposition;
use crate::native_hnsw::{
    HnswParams, NativeHnswGenerationReceiptV2, ValidatedNativeHnsw,
    native_hnsw_generation_receipt_path,
};
use crate::search::{
    ScanCancellation, UncancelledScan, classified_candidates_controlled, deduplicate_ranked_hits,
    query_zero_signal,
};
use crate::{
    ClassifiedHits, FsviAdmissionError, FsviUpgradeRequired, FsviV2IdentityBinding, Quantization,
    SearchParams, ValidatedFsviBytes, VectorIndex, VectorMetadata, dot_product_f32_f32,
};
#[cfg(feature = "ann")]
use crate::{HNSW_DEFAULT_MAX_LAYER, HnswConfig, HnswIndex};

/// Preferred fast-tier index filename.
pub const VECTOR_INDEX_FAST_FILENAME: &str = "vector.fast.idx";
/// Optional quality-tier index filename.
pub const VECTOR_INDEX_QUALITY_FILENAME: &str = "vector.quality.idx";
/// Fallback single-tier index filename used as the fast tier when no dedicated fast file exists.
pub const VECTOR_INDEX_FALLBACK_FILENAME: &str = "vector.idx";
/// Serialized fast-tier ANN sidecar.
#[cfg(feature = "ann")]
pub const VECTOR_ANN_FAST_FILENAME: &str = "vector.fast.hnsw";

/// Explicit filesystem layout for opening a [`TwoTierIndex`].
///
/// Use this when a consumer owns the index naming convention instead of using
/// the default `vector.fast.idx` / `vector.quality.idx` layout. Every configured
/// role must resolve to a distinct artifact. When the `ann` feature is enabled,
/// omitting the fast-tier ANN sidecar path explicitly disables ANN even if the
/// configured record-count threshold is met. This graph serves only the fast
/// tier; the quality tier is searched exactly or through its opt-in native
/// graph. The ANN path is writable: opening an index may create or replace
/// that sidecar. Callers must keep all configured artifact directories trusted
/// and stable for the duration of [`TwoTierIndex::open_with_paths`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TwoTierIndexPaths {
    fast_index: PathBuf,
    quality_index: Option<PathBuf>,
    #[cfg(feature = "ann")]
    fast_ann: Option<PathBuf>,
}

impl TwoTierIndexPaths {
    /// Create an explicit layout with a required fast index and no quality tier.
    #[must_use]
    pub fn new(fast_index: impl Into<PathBuf>) -> Self {
        Self {
            fast_index: fast_index.into(),
            quality_index: None,
            #[cfg(feature = "ann")]
            fast_ann: None,
        }
    }

    /// Add an explicit quality-tier index path.
    #[must_use]
    pub fn with_quality_index(mut self, quality_index: impl Into<PathBuf>) -> Self {
        self.quality_index = Some(quality_index.into());
        self
    }

    /// Add an explicit fast-tier ANN sidecar path.
    #[cfg(feature = "ann")]
    #[must_use]
    pub fn with_fast_ann(mut self, fast_ann: impl Into<PathBuf>) -> Self {
        self.fast_ann = Some(fast_ann.into());
        self
    }

    /// Required fast-tier FSVI path.
    #[must_use]
    pub fn fast_index(&self) -> &Path {
        &self.fast_index
    }

    /// Optional quality-tier FSVI path.
    #[must_use]
    pub fn quality_index(&self) -> Option<&Path> {
        self.quality_index.as_deref()
    }

    /// Optional fast-tier ANN sidecar path.
    #[cfg(feature = "ann")]
    #[must_use]
    pub fn fast_ann(&self) -> Option<&Path> {
        self.fast_ann.as_deref()
    }

    /// Freeze every relative artifact path against the process's current
    /// directory.
    ///
    /// This preserves the original path components (including symlinks and
    /// `..`) so the operating system, rather than lexical path rewriting,
    /// determines their meaning.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if the current directory cannot be read.
    pub fn into_absolute(self) -> SearchResult<Self> {
        let current_dir = std::env::current_dir()?;
        self.into_absolute_from(&current_dir)
    }

    /// Freeze every relative artifact path against one captured absolute base.
    ///
    /// This is useful when a higher-level constructor must resolve this layout
    /// and additional paths against the exact same current-directory snapshot.
    /// As with [`Self::into_absolute`], path components are preserved for the
    /// operating system to resolve.
    ///
    /// # Errors
    ///
    /// Returns [`SearchError::InvalidConfig`] when `base` is not absolute.
    pub fn into_absolute_from(mut self, base: &Path) -> SearchResult<Self> {
        if !base.is_absolute() {
            return Err(SearchError::InvalidConfig {
                field: "index_paths_base".to_owned(),
                value: base.display().to_string(),
                reason: "the explicit-path resolution base must be absolute".to_owned(),
            });
        }
        self.fast_index = make_path_absolute(base, self.fast_index);
        self.quality_index = self
            .quality_index
            .map(|path| make_path_absolute(base, path));
        #[cfg(feature = "ann")]
        {
            self.fast_ann = self.fast_ann.map(|path| make_path_absolute(base, path));
        }
        Ok(self)
    }
}

fn make_path_absolute(current_dir: &Path, path: PathBuf) -> PathBuf {
    if path.is_absolute() {
        path
    } else {
        current_dir.join(path)
    }
}

fn canonical_path_identity(path: &Path) -> SearchResult<PathBuf> {
    let absolute = TwoTierIndexPaths::new(path).into_absolute()?.fast_index;
    let mut cursor = absolute.as_path();
    let mut missing_components = Vec::new();

    loop {
        match fs::canonicalize(cursor) {
            Ok(mut canonical) => {
                for component in missing_components.iter().rev() {
                    canonical.push(component);
                }
                return Ok(canonical);
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                let Some(file_name) = cursor.file_name() else {
                    return Err(SearchError::Io(error));
                };
                missing_components.push(file_name.to_os_string());
                let Some(parent) = cursor.parent() else {
                    return Err(SearchError::Io(error));
                };
                cursor = parent;
            }
            Err(error) => return Err(SearchError::Io(error)),
        }
    }
}

fn paths_alias(left: &Path, right: &Path) -> SearchResult<bool> {
    let left_identity = canonical_path_identity(left)?;
    let right_identity = canonical_path_identity(right)?;
    if left_identity == right_identity {
        return Ok(true);
    }

    match crate::file_identity::is_same_file(left, right) {
        Ok(is_same) => Ok(is_same),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(SearchError::Io(error)),
    }
}

fn artifact_present(role: &str, path: &Path) -> SearchResult<bool> {
    match fs::symlink_metadata(path) {
        Ok(metadata) if metadata.file_type().is_symlink() => Err(SearchError::InvalidConfig {
            field: "index_paths".to_owned(),
            value: format!("{role}={}", path.display()),
            reason: "configured artifact roles must not be final-component symlinks".to_owned(),
        }),
        Ok(_) => Ok(true),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(SearchError::Io(error)),
    }
}

fn reject_final_symlink(role: &str, path: &Path) -> SearchResult<()> {
    artifact_present(role, path).map(|_| ())
}

pub(super) fn validate_index_paths(paths: &TwoTierIndexPaths) -> SearchResult<()> {
    let mut roles = vec![("fast_index", paths.fast_index())];
    if let Some(path) = paths.quality_index() {
        roles.push(("quality_index", path));
    }
    #[cfg(feature = "ann")]
    if let Some(path) = paths.fast_ann() {
        roles.push(("fast_ann", path));
    }

    for (role, path) in &roles {
        reject_final_symlink(role, path)?;
    }

    for (index, (left_role, left_path)) in roles.iter().enumerate() {
        for (right_role, right_path) in &roles[index + 1..] {
            if paths_alias(left_path, right_path)? {
                return Err(SearchError::InvalidConfig {
                    field: "index_paths".to_owned(),
                    value: format!(
                        "{left_role}={}, {right_role}={}",
                        left_path.display(),
                        right_path.display()
                    ),
                    reason: "each index and ANN role must reference a distinct artifact".to_owned(),
                });
            }
        }
    }

    Ok(())
}

#[cfg(feature = "ann")]
fn validate_ann_save_lock_identity(paths: &TwoTierIndexPaths) -> SearchResult<()> {
    let Some(fast_ann) = paths.fast_ann() else {
        return Ok(());
    };
    let lock_path = crate::hnsw::hnsw_save_lock_artifact_path(fast_ann).map_err(|error| {
        SearchError::InvalidConfig {
            field: "fast_ann_lock".to_owned(),
            value: fast_ann.display().to_string(),
            reason: error.to_string(),
        }
    })?;
    let mut configured_roles = vec![("fast_index", paths.fast_index())];
    if let Some(path) = paths.quality_index() {
        configured_roles.push(("quality_index", path));
    }
    configured_roles.push(("fast_ann", fast_ann));
    for (artifact_role, artifact_path) in configured_roles {
        if paths_alias(&lock_path, artifact_path)? {
            return Err(SearchError::InvalidConfig {
                field: "index_paths".to_owned(),
                value: format!(
                    "fast_ann_lock={}, {artifact_role}={}",
                    lock_path.display(),
                    artifact_path.display()
                ),
                reason: "an ANN save-lock artifact must not alias any configured index or ANN role"
                    .to_owned(),
            });
        }
    }

    // The save takes this lock anyway. Creating it before the save lets the
    // next pre-save validation compare the configured roles against a real
    // lock file instead of a missing leaf.
    let _identity = crate::hnsw::materialize_hnsw_save_lock_artifact(&lock_path)?;
    Ok(())
}

#[cfg(feature = "ann")]
fn validate_ann_persistence_paths(paths: &TwoTierIndexPaths) -> SearchResult<()> {
    validate_index_paths(paths)?;
    validate_ann_save_lock_identity(paths)
}

#[derive(Debug)]
enum QualityAlignment {
    None,
    Aligned,
    Mapping(Vec<Option<usize>>),
}

/// One opened tier: either a plain v1 path-opened index or a fully retained
/// sealed FSVI v2 admission owner (bd-9xuj C4-write r2).
///
/// The `AdmittedV2` variant retains the complete [`ValidatedFsviBytes`]
/// owner — the `Arc`'d byte image, the complete admission witness, and the
/// publication state — honoring the owner contract on [`ValidatedFsviBytes`]:
/// the owner is never converted into a mutable/path-opened [`VectorIndex`];
/// the tier's index is only ever borrowed from inside the retained owner.
///
/// It also retains the exact [`FsviV2IdentityBinding`] the tier was admitted
/// under (bd-ctzo). That binding is the ONLY materialized
/// `EmbeddingIdentityBundleV1` describing this artifact — the owner carries
/// the identity as one-way canonical bytes, and
/// [`EmbeddingIdentityBundleV1`] has no decoder — so query-side producer
/// conformance would otherwise have to take an expected bundle from whoever
/// happens to call `search`. Retaining it here makes owner and binding a
/// single indivisible admission product: they are installed together by
/// [`TwoTierIndex::open_admitted_v2_with_paths`] and replaced together by
/// [`TwoTierIndex::try_replace_admitted_v2`], so a binding that does not
/// describe this artifact is not a refusal a caller can trigger — it is
/// unrepresentable.
// The variants retain different metadata, but exactly one `TierSource`
// exists per tier per opened index. The admitted owner can also be shared
// with a native graph without duplicating its validated vector allocation.
#[allow(clippy::large_enum_variant)]
#[derive(Debug)]
enum TierSource {
    /// Plain v1 [`VectorIndex::open`] tier (mutable mapping, WAL-bearing).
    PathOpened(VectorIndex),
    /// Sealed FSVI v2 admission owner, retained in full together with the
    /// binding it was admitted under.
    AdmittedV2 {
        /// The sealed byte owner, witness and publication state.
        owner: Arc<ValidatedFsviBytes>,
        /// The exact identity this artifact was admitted against.
        /// [`validate_expected_v2_binding`] proved, before this value
        /// existed, that the persisted canonical identity bytes, every
        /// component fingerprint, the storage contract and the full-width
        /// generation are byte-equal to it.
        ///
        /// [`validate_expected_v2_binding`]: crate::VectorIndex::open_admitted_v2
        binding: FsviV2IdentityBinding,
        /// Absolute path the artifact was admitted from. The owner keeps only
        /// bytes (its index path is the synthetic `<owned-fsvi-v2>`), so
        /// output-alias checks compare against this path instead.
        source_path: PathBuf,
    },
}

impl TierSource {
    /// Borrow the tier's index for read-only serving.
    ///
    /// For `AdmittedV2` this borrows the validated index INSIDE the retained
    /// owner (crate-internal field access); the owner itself stays sealed and
    /// is never moved out of, so its byte/witness/publication capabilities
    /// remain intact for the lifetime of the tier.
    fn index(&self) -> &VectorIndex {
        match self {
            Self::PathOpened(index) => index,
            Self::AdmittedV2 { owner, .. } => &owner.index,
        }
    }

    fn open_admitted(
        path: &Path,
        binding: &FsviV2IdentityBinding,
        tier: &str,
    ) -> SearchResult<Self> {
        Ok(Self::AdmittedV2 {
            owner: Arc::new(admit_v2_tier(path, binding, tier)?),
            binding: binding.clone(),
            source_path: path.to_path_buf(),
        })
    }

    /// The retained sealed admission owner, when this tier came from exact
    /// FSVI v2 admission.
    fn admitted_owner(&self) -> Option<&ValidatedFsviBytes> {
        match self {
            Self::PathOpened(_) => None,
            Self::AdmittedV2 { owner, .. } => Some(owner),
        }
    }

    fn admitted_witness(&self) -> Option<&crate::FsviV2Witness> {
        self.admitted_owner().map(ValidatedFsviBytes::witness)
    }

    /// Share this exact admitted allocation with a retained native graph.
    fn admitted_owner_arc(&self) -> Option<&Arc<ValidatedFsviBytes>> {
        match self {
            Self::PathOpened(_) => None,
            Self::AdmittedV2 { owner, .. } => Some(owner),
        }
    }

    /// The identity binding this tier was admitted under, when it came from
    /// exact FSVI v2 admission.
    const fn admitted_binding(&self) -> Option<&FsviV2IdentityBinding> {
        match self {
            Self::PathOpened(_) => None,
            Self::AdmittedV2 { binding, .. } => Some(binding),
        }
    }

    /// Owner and binding together, as the single admission product they are.
    ///
    /// Activation consumes this rather than two independent `Option`s so the
    /// half-present state — an owner paired with someone else's binding, or a
    /// binding with no artifact behind it — has no representation to check
    /// for.
    fn admitted_pair(&self) -> Option<(&ValidatedFsviBytes, &FsviV2IdentityBinding)> {
        match self {
            Self::PathOpened(_) => None,
            Self::AdmittedV2 { owner, binding, .. } => Some((owner, binding)),
        }
    }

    /// Raw queries cannot establish the producer of an admitted v2 tier.
    fn require_legacy_raw_query(&self, tier: &str) -> SearchResult<()> {
        if matches!(self, Self::AdmittedV2 { .. }) {
            return Err(SearchError::InvalidConfig {
                field: format!("search_activation.{tier}.query_identity"),
                value: "unbound_vector".to_owned(),
                reason: "admitted FSVI v2 search requires a bound query and producer admission"
                    .to_owned(),
            });
        }
        Ok(())
    }

    /// The on-disk artifact this tier serves.
    fn artifact_path(&self) -> &Path {
        match self {
            Self::PathOpened(index) => &index.path,
            Self::AdmittedV2 { source_path, .. } => source_path,
        }
    }
}

/// Each artifact is admitted independently against its caller-held binding.
/// Validate the shared parts of the two bindings before opening either image.
fn validate_v2_pair_contract(
    fast: &FsviV2IdentityBinding,
    quality: &FsviV2IdentityBinding,
    field_prefix: &str,
) -> SearchResult<()> {
    if fast.generation() != quality.generation() {
        return Err(SearchError::InvalidConfig {
            field: format!("{field_prefix}.generation"),
            value: "mismatch".to_owned(),
            reason: "fast and quality tiers must share one complete artifact generation".to_owned(),
        });
    }
    let fast_identity = &fast.frozen_identity().identity;
    let quality_identity = &quality.frozen_identity().identity;
    if fast_identity.input.doc_id_semantics != quality_identity.input.doc_id_semantics
        || fast_identity.space.kind != quality_identity.space.kind
    {
        return Err(SearchError::InvalidConfig {
            field: format!("{field_prefix}.tier_contract"),
            value: "mismatch".to_owned(),
            reason:
                "fast and quality tiers require one document-ID contract and semantic/control kind"
                    .to_owned(),
        });
    }
    Ok(())
}

/// Explicit tier retrieval policy and its current owner's built or loaded graph.
/// A fast-only successor retains the policy with no graph until quality returns.
#[derive(Debug)]
struct NativeTierHnsw {
    params: HnswParams,
    seed: u64,
    graph: Option<ValidatedNativeHnsw>,
}

impl NativeTierHnsw {
    /// Prepare a policy for another admitted owner without changing the old
    /// graph. Reuse is an exact-row decision: only an ineligible successor
    /// (`Ok(None)`) may rebuild; cancellation and operational failures propagate.
    fn for_replacement(
        &self,
        cx: &Cx,
        owner: Option<&Arc<ValidatedFsviBytes>>,
    ) -> SearchResult<Self> {
        let graph = match owner {
            Some(owner) => {
                // Incremental reuse requires a successor. An identical replay
                // or a tier without an installed graph uses a full build.
                let reused = if let Some(previous) = &self.graph
                    && owner.witness().generation.sequence
                        > previous.owner_witness().generation.sequence
                {
                    previous.try_reuse_for_owner(cx, Arc::clone(owner))?
                } else {
                    None
                };
                Some(match reused {
                    Some(graph) => graph,
                    None => {
                        ValidatedNativeHnsw::build(cx, Arc::clone(owner), self.params, self.seed)?
                    }
                })
            }
            None => None,
        };
        Ok(Self {
            params: self.params,
            seed: self.seed,
            graph,
        })
    }
}

/// Dual-index container used by progressive search orchestration.
#[derive(Debug)]
pub struct TwoTierIndex {
    /// Distinct live IDs in this retained fast tier (including its resident WAL).
    live_doc_count: OnceLock<usize>,
    fast_source: TierSource,
    quality_source: Option<TierSource>,
    native_fast_hnsw: Option<NativeTierHnsw>,
    native_quality_hnsw: Option<NativeTierHnsw>,
    #[cfg(feature = "ann")]
    fast_ann: Option<HnswIndex>,
    #[cfg(feature = "ann")]
    ann_fallback_count: AtomicU64,
    /// Last state-scoped [`ZeroSignalReason`] observed on the fast tier,
    /// encoded via [`zero_signal_code`]; [`ZERO_SIGNAL_NONE`] when the last
    /// search produced hits. Availability transitions log once per state
    /// change, never per query (bd-tqhc no-warn-storm policy).
    last_zero_signal: AtomicU8,
    quality_alignment: QualityAlignment,
    config: TwoTierConfig,
    /// Lowercase hex SHA-256 fingerprint of the fast tier's embedding space,
    /// when known (bd-9xuj T2-C2). Filled from the artifact's validated FSVI
    /// v2 identity header at open, or from the builder-declared producing
    /// identity when [`TwoTierIndexBuilder::finish`] wrote this tier in the
    /// current process. `None` is the typed legacy-unidentified state (v1
    /// artifacts) — never fabricated from the header's id/revision strings.
    fast_space_fingerprint_hex: Option<String>,
    /// Quality-tier counterpart of [`Self::fast_space_fingerprint_hex`].
    quality_space_fingerprint_hex: Option<String>,
    /// Complete identity bundle of the embedder that produced the fast
    /// tier's vectors, when the builder that wrote this tier declared it
    /// (bd-9xuj T2-C2). Retained so bundle-holding seams can apply the full
    /// admission law
    /// ([`frankensearch_core::BoundQueryEmbedding::verify_producer_conformance`])
    /// rather than the fingerprint-only join. Its storage component
    /// describes the PRODUCER's output contract, not this index's persisted
    /// encoding. Process-local for v1 artifacts: a reopen from disk has no
    /// bundle to retain and stays `None`.
    fast_declared_identity: Option<EmbeddingIdentityBundleV1>,
    /// Quality-tier counterpart of [`Self::fast_declared_identity`].
    quality_declared_identity: Option<EmbeddingIdentityBundleV1>,
}

/// Sentinel for "the last fast-tier search produced hits".
const ZERO_SIGNAL_NONE: u8 = u8::MAX;

/// Stable per-variant code for the transition state machine.
const fn zero_signal_code(reason: ZeroSignalReason) -> u8 {
    match reason {
        ZeroSignalReason::CallerRequestedZeroK => 0,
        ZeroSignalReason::FilterEliminatedAll => 1,
        ZeroSignalReason::NonFiniteQuery => 2,
        ZeroSignalReason::ZeroNormQuery => 3,
        ZeroSignalReason::NewlyCreatedEmpty => 4,
        ZeroSignalReason::AllTombstoned => 5,
        ZeroSignalReason::WalOnlyNoLiveRecords => 6,
        ZeroSignalReason::NoUsableVectors => 7,
        ZeroSignalReason::AnnReturnedEmptyDespiteUsableVectors => 8,
    }
}

impl TwoTierIndex {
    /// Open a two-tier index from a directory.
    ///
    /// Fast index lookup order:
    /// 1. `{dir}/vector.fast.idx`
    /// 2. `{dir}/vector.idx` (fallback)
    ///
    /// Quality index (optional):
    /// - `{dir}/vector.quality.idx`
    ///
    /// # Errors
    ///
    /// Returns `SearchError::IndexCandidatesNotFound` if neither fast-tier
    /// candidate exists, and propagates fast-tier parse/corruption errors from
    /// `VectorIndex::open`. A discovered quality-tier file is optional: an
    /// unavailable or corrupt one degrades this constructor to fast-only.
    pub fn open(dir: &Path, config: TwoTierConfig) -> SearchResult<Self> {
        let paths = discover_vector_paths(dir)?;
        #[cfg(feature = "ann")]
        let paths = paths.with_fast_ann(dir.join(VECTOR_ANN_FAST_FILENAME));
        Self::open_with_paths_inner(&paths, config, true)
    }

    /// Open a two-tier index from explicit consumer-owned paths.
    ///
    /// Unlike [`Self::open`], this constructor performs no filename discovery.
    /// A supplied quality path is required to exist; omit it to open a
    /// fast-only index. Selected tiers must belong to the same publication.
    /// The fast-tier ANN sidecar is used only when explicitly configured on [`TwoTierIndexPaths`].
    ///
    /// # Errors
    ///
    /// Returns `SearchError::IndexNotFound` when an explicitly supplied index
    /// path is missing, `SearchError::InvalidConfig` when configured artifact
    /// roles alias, and propagates parse/corruption errors from
    /// `VectorIndex::open`. Relative paths are frozen against the current
    /// directory before validation and opening.
    pub fn open_with_paths(paths: &TwoTierIndexPaths, config: TwoTierConfig) -> SearchResult<Self> {
        Self::open_with_paths_inner(paths, config, false)
    }

    #[allow(clippy::too_many_lines)]
    fn open_with_paths_inner(
        paths: &TwoTierIndexPaths,
        config: TwoTierConfig,
        degrade_discovered_quality_errors: bool,
    ) -> SearchResult<Self> {
        let paths = paths.clone().into_absolute()?;
        validate_index_paths(&paths)?;
        let fast_index = VectorIndex::open_read_only(paths.fast_index())?;
        warn_if_wal_rows_replayed("fast", paths.fast_index(), &fast_index);
        let fast_source = TierSource::PathOpened(fast_index);
        let quality_source = match paths.quality_index() {
            Some(quality_path) => match VectorIndex::open_read_only(quality_path) {
                Ok(quality_index)
                    if quality_index.publication_nonce()
                        != fast_source.index().publication_nonce() =>
                {
                    if !degrade_discovered_quality_errors {
                        return Err(SearchError::InvalidConfig {
                            field: "two_tier.quality_publication".to_owned(),
                            value: "mismatch".to_owned(),
                            reason: "the explicitly selected fast and quality indexes belong to different publications".to_owned(),
                        });
                    }
                    warn!(
                        fast_nonce = fast_source.index().publication_nonce(),
                        quality_nonce = quality_index.publication_nonce(),
                        "discovered quality index belongs to another publication; degrading to fast-only"
                    );
                    None
                }
                Ok(quality_index) => {
                    warn_if_wal_rows_replayed("quality", quality_path, &quality_index);
                    Some(TierSource::PathOpened(quality_index))
                }
                Err(error) if degrade_discovered_quality_errors => {
                    warn!(
                        path = %quality_path.display(),
                        ?error,
                        "discovered optional quality index is unavailable; degrading to fast-only"
                    );
                    None
                }
                Err(error) => return Err(error),
            },
            None => None,
        };
        Self::assemble_opened(fast_source, quality_source, &paths, config)
    }

    /// Open a two-tier generation whose tiers are identity-complete FSVI v2
    /// artifacts, through exact admission (bd-9xuj T2-C4-write).
    ///
    /// [`VectorIndex::open`] is strictly v1 — it rejects v2 bytes with
    /// `IndexVersionMismatch` — so v2 tiers can never be plain-opened. Each
    /// supplied tier is admitted via [`VectorIndex::open_admitted_v2`]
    /// against its caller-held [`FsviV2IdentityBinding`], and the sealed
    /// [`ValidatedFsviBytes`] owner is RETAINED IN FULL (r2 repair of the
    /// C4-write NO-GO): the `Arc`'d byte image, complete witness, and
    /// publication state stay reachable via
    /// [`Self::fast_admitted_owner`] / [`Self::quality_admitted_owner`], and
    /// the tier is served by reference from inside the owner. The resulting
    /// index reports header-ATTESTED identity:
    /// [`Self::fast_identity_is_attested`] (and the quality counterpart when
    /// a quality tier is supplied) return `true`, and the per-tier space
    /// fingerprints come from each artifact's own validated header bytes.
    ///
    /// A quality path and its binding must be supplied together: a v2 tier
    /// without a binding has no legitimate open path. Both tiers must share
    /// the complete artifact generation, document-ID semantics, and
    /// semantic/control kind. Their models, other input contracts, dimensions,
    /// and document coverage may differ.
    ///
    /// # Errors
    ///
    /// Returns [`SearchError::InvalidConfig`] when a quality path/binding is
    /// supplied without its counterpart or the cross-tier contract disagrees.
    /// Also returns typed admission failures (mapped from
    /// [`FsviAdmissionError`], naming the tier) and the same path validation
    /// errors as [`Self::open_with_paths`].
    pub fn open_admitted_v2_with_paths(
        paths: &TwoTierIndexPaths,
        config: TwoTierConfig,
        fast_binding: &FsviV2IdentityBinding,
        quality_binding: Option<&FsviV2IdentityBinding>,
    ) -> SearchResult<Self> {
        Self::open_admitted_v2_candidate(paths, config, fast_binding, quality_binding, None)
    }

    fn open_admitted_v2_candidate(
        paths: &TwoTierIndexPaths,
        config: TwoTierConfig,
        fast_binding: &FsviV2IdentityBinding,
        quality_binding: Option<&FsviV2IdentityBinding>,
        incumbent: Option<&Self>,
    ) -> SearchResult<Self> {
        let current_generation = incumbent
            .and_then(Self::fast_admitted_binding)
            .map(FsviV2IdentityBinding::generation);
        let next = fast_binding.generation();
        if let Some(current) = current_generation
            && (next.sequence < current.sequence
                || (next.sequence == current.sequence && next != current))
        {
            return Err(SearchError::InvalidConfig {
                field: "two_tier.replace_admitted_v2.generation".to_owned(),
                value: "conflicting-sequence".to_owned(),
                reason: "replacement must advance the sequence or replay the installed generation"
                    .to_owned(),
            });
        }
        let paths = paths.clone().into_absolute()?;
        let quality = match (paths.quality_index(), quality_binding) {
            (Some(path), Some(binding)) => {
                validate_v2_pair_contract(fast_binding, binding, "two_tier.v2")?;
                Some((path, binding))
            }
            (None, None) => None,
            (Some(path), None) => {
                return Err(SearchError::InvalidConfig {
                    field: "two_tier.quality_v2_admission".to_owned(),
                    value: path.display().to_string(),
                    reason: "a quality index path was supplied without its identity binding; \
                             v2 tiers are only opened through exact admission"
                        .to_owned(),
                });
            }
            (None, Some(_)) => {
                return Err(SearchError::InvalidConfig {
                    field: "two_tier.quality_v2_admission".to_owned(),
                    value: "<no-quality-path>".to_owned(),
                    reason: "a quality identity binding was supplied without a quality index path"
                        .to_owned(),
                });
            }
        };
        validate_index_paths(&paths)?;
        let fast_source = TierSource::open_admitted(paths.fast_index(), fast_binding, "fast")?;
        let quality_source = quality
            .map(|(path, binding)| TierSource::open_admitted(path, binding, "quality"))
            .transpose()?;
        // Compare the retained whole-image witnesses before assembly can read
        // or persist an ANN sidecar for a candidate that will be refused.
        if let Some(current) = incumbent
            && current_generation == Some(next)
            && (current.fast_source.admitted_witness() != fast_source.admitted_witness()
                || current
                    .quality_source
                    .as_ref()
                    .and_then(TierSource::admitted_witness)
                    != quality_source
                        .as_ref()
                        .and_then(TierSource::admitted_witness))
        {
            return Err(SearchError::InvalidConfig {
                field: "two_tier.replace_admitted_v2.content".to_owned(),
                value: "same-generation".to_owned(),
                reason: "a replay must retain the same artifact content and tier coverage"
                    .to_owned(),
            });
        }
        Self::assemble_opened(fast_source, quality_source, &paths, config)
    }

    /// Shared assembly over tiers that were already opened — by the plain v1
    /// [`VectorIndex::open`] path or by exact FSVI v2 admission
    /// (bd-9xuj T2-C4-write refactor). Computes quality alignment, plans ANN
    /// sidecars, and retains per-tier header identity. Behavior for the v1
    /// path is unchanged; the identity retention comment below applies to
    /// both sources. Admitted v2 sources arrive as sealed retained owners
    /// ([`TierSource::AdmittedV2`]) and are only ever borrowed here.
    #[allow(clippy::too_many_lines)]
    fn assemble_opened(
        fast_source: TierSource,
        quality_source: Option<TierSource>,
        paths: &TwoTierIndexPaths,
        config: TwoTierConfig,
    ) -> SearchResult<Self> {
        let fast_index = fast_source.index();
        let mut quality_alignment = QualityAlignment::None;

        let quality_index = if let Some(quality) = quality_source.as_ref().map(TierSource::index) {
            if quality.record_count() != fast_index.record_count() {
                warn!(
                    fast_records = fast_index.record_count(),
                    quality_records = quality.record_count(),
                    "fast and quality index record counts differ; using doc-id alignment"
                );
            }

            quality_alignment = QualityAlignment::Aligned;
            let mut f_idx = 0;
            let mut q_idx = 0;
            let f_count = fast_index.record_count();
            let q_count = quality.record_count();
            let mut unmatched_quality_docs = 0;

            // Switch `quality_alignment` from `Aligned` to `Mapping` if not already.
            let ensure_mapping = |quality_alignment: &mut QualityAlignment,
                                  current_f_idx: usize| {
                if matches!(quality_alignment, QualityAlignment::Aligned) {
                    let map = (0..current_f_idx).map(Some).collect();
                    *quality_alignment = QualityAlignment::Mapping(map);
                }
            };

            while f_idx < f_count && q_idx < q_count {
                let f_rec = fast_index.record_at(f_idx)?;
                let q_rec = quality.record_at(q_idx)?;

                if crate::is_tombstoned_flags(f_rec.flags) {
                    ensure_mapping(&mut quality_alignment, f_idx);
                    if let QualityAlignment::Mapping(vec) = &mut quality_alignment {
                        vec.push(None);
                    }
                    f_idx += 1;
                    continue;
                }
                if crate::is_tombstoned_flags(q_rec.flags) {
                    q_idx += 1;
                    continue;
                }

                // If indices diverged, we must be in mapping mode
                if matches!(quality_alignment, QualityAlignment::Aligned) && f_idx != q_idx {
                    ensure_mapping(&mut quality_alignment, f_idx);
                }

                match f_rec.doc_id_hash.cmp(&q_rec.doc_id_hash) {
                    std::cmp::Ordering::Less => {
                        // Fast has doc, Quality missing
                        ensure_mapping(&mut quality_alignment, f_idx);
                        if let QualityAlignment::Mapping(vec) = &mut quality_alignment {
                            vec.push(None);
                        }
                        f_idx += 1;
                    }
                    std::cmp::Ordering::Greater => {
                        unmatched_quality_docs += 1;
                        q_idx += 1;
                    }
                    std::cmp::Ordering::Equal => {
                        let f_id = fast_index.doc_id_at(f_idx)?;
                        let q_id = quality.doc_id_at(q_idx)?;

                        match f_id.cmp(q_id) {
                            std::cmp::Ordering::Equal => {
                                if let QualityAlignment::Mapping(vec) = &mut quality_alignment {
                                    vec.push(Some(q_idx));
                                }
                                f_idx += 1;
                                q_idx += 1;
                            }
                            std::cmp::Ordering::Less => {
                                ensure_mapping(&mut quality_alignment, f_idx);
                                if let QualityAlignment::Mapping(vec) = &mut quality_alignment {
                                    vec.push(None);
                                }
                                f_idx += 1;
                            }
                            std::cmp::Ordering::Greater => {
                                unmatched_quality_docs += 1;
                                q_idx += 1;
                            }
                        }
                    }
                }
            }

            // Handle trailing fast docs
            if f_idx < f_count {
                ensure_mapping(&mut quality_alignment, f_idx);
                if let QualityAlignment::Mapping(vec) = &mut quality_alignment {
                    while vec.len() < f_count {
                        vec.push(None);
                    }
                }
            }

            while q_idx < q_count {
                let q_rec = quality.record_at(q_idx)?;
                if !crate::is_tombstoned_flags(q_rec.flags) {
                    unmatched_quality_docs += 1;
                }
                q_idx += 1;
            }

            if unmatched_quality_docs > 0 {
                warn!(
                    unmatched_quality_docs,
                    "quality index contains doc_ids that are not present in fast index"
                );
            }

            Some(quality)
        } else {
            None
        };

        #[cfg(feature = "ann")]
        let fast_ann_plan = paths.fast_ann.as_deref().and_then(|fast_ann_path| {
            plan_load_or_build_ann(
                fast_index,
                fast_ann_path,
                config.hnsw_threshold,
                &config,
                "fast",
            )
        });

        #[cfg(feature = "ann")]
        if let (Some(plan), Some(path)) = (fast_ann_plan.as_ref(), paths.fast_ann())
            && plan.needs_persistence()
        {
            match validate_ann_persistence_paths(paths) {
                Ok(()) => persist_ann_plan(plan, path, "fast", paths),
                Err(error @ SearchError::InvalidConfig { .. }) => return Err(error),
                Err(error) => {
                    warn!(
                        ?error,
                        "failed to prepare ANN persistence identities; the rebuilt fast-tier ANN \
                         stays in-memory for this process and the next startup may rebuild it"
                    );
                }
            }
        }

        #[cfg(feature = "ann")]
        let fast_ann = fast_ann_plan.map(|plan| plan.index);

        #[cfg(feature = "ann")]
        debug!(
            fast_path = %paths.fast_index().display(),
            quality_path = ?paths.quality_index(),
            quality_available = quality_index.is_some(),
            fast_ann = fast_ann.is_some(),
            doc_count = fast_index.record_count(),
            "opened two-tier index"
        );

        #[cfg(not(feature = "ann"))]
        debug!(
            fast_path = %paths.fast_index().display(),
            quality_path = ?paths.quality_index(),
            quality_available = quality_index.is_some(),
            doc_count = fast_index.record_count(),
            "opened two-tier index"
        );

        // Retain each tier's embedding-space identity from its artifact
        // header when the artifact carries one (bd-9xuj T2-C2). Legacy v1
        // artifacts have no identity header — `identity_v2()` is
        // structurally `None` there — and that absence is kept as the typed
        // legacy-unidentified state, never synthesized from id strings.
        let fast_space_fingerprint_hex = fast_index
            .identity_v2()
            .map(|identity| crate::fingerprint_hex(&identity.space_fingerprint));
        let quality_space_fingerprint_hex = quality_index
            .and_then(VectorIndex::identity_v2)
            .map(|identity| crate::fingerprint_hex(&identity.space_fingerprint));

        Ok(Self {
            live_doc_count: OnceLock::new(),
            fast_source,
            quality_source,
            native_fast_hnsw: None,
            native_quality_hnsw: None,
            #[cfg(feature = "ann")]
            fast_ann,
            #[cfg(feature = "ann")]
            ann_fallback_count: AtomicU64::new(0),
            last_zero_signal: AtomicU8::new(ZERO_SIGNAL_NONE),
            quality_alignment,
            config,
            fast_space_fingerprint_hex,
            quality_space_fingerprint_hex,
            fast_declared_identity: None,
            quality_declared_identity: None,
        })
    }

    /// Create a builder for a new two-tier index directory.
    ///
    /// The builder fixes its output directory at creation, buffers added vectors,
    /// and writes FSVI files on `finish()`.
    ///
    /// # Errors
    ///
    /// Returns `SearchError::Io` if the directory cannot be created.
    pub fn create(dir: &Path, config: TwoTierConfig) -> SearchResult<TwoTierIndexBuilder> {
        let dir = std::path::absolute(dir)?;
        fs::create_dir_all(&dir)?;
        Ok(TwoTierIndexBuilder::new(dir, config))
    }

    /// Borrow the fast tier's index for read paths.
    fn fast_tier(&self) -> &VectorIndex {
        self.fast_source.index()
    }

    /// Borrow the quality tier's index for read paths, when loaded.
    fn quality_tier(&self) -> Option<&VectorIndex> {
        self.quality_source.as_ref().map(TierSource::index)
    }

    /// Test-only mutable access to a PATH-OPENED fast tier (WAL injection).
    ///
    /// `None` for an admitted v2 tier: sealed owners are never mutably
    /// exposed, in tests or otherwise.
    #[cfg(test)]
    fn fast_tier_mut_for_test(&mut self) -> Option<&mut VectorIndex> {
        self.live_doc_count.take();
        match &mut self.fast_source {
            TierSource::PathOpened(index) => Some(index),
            TierSource::AdmittedV2 { .. } => None,
        }
    }

    /// The retained sealed admission owner of the fast tier, when this index
    /// was opened through exact FSVI v2 admission
    /// ([`Self::open_admitted_v2_with_paths`]).
    ///
    /// The owner carries the `Arc`'d validated byte image, the complete
    /// [`crate::FsviV2Witness`], and the publication state
    /// ([`ValidatedFsviBytes::published_wal_absent`]). Replacing, renaming,
    /// or mutating the source pathname after admission cannot alter what the
    /// retained owner serves. `None` for plain v1 path-opened tiers.
    ///
    /// # Drop order
    ///
    /// The returned borrow cannot be held across a refresh. bd-3t52d C2 left
    /// the "borrowed views cannot outlive a `&mut self` install" argument
    /// asserted but unpinned; this is the pin (bd-r6lwt). Installing a
    /// successor replaces the `TierSource` the borrow points into, so the
    /// borrow checker must reject holding one across
    /// [`Self::try_replace_admitted_v2`]. The error code is pinned too, so a
    /// snippet that stops compiling for an unrelated reason -- a renamed method
    /// or a moved re-export -- fails this doctest instead of passing it.
    ///
    /// ```compile_fail,E0502
    /// use frankensearch_index::{FsviV2IdentityBinding, TwoTierIndex, TwoTierIndexPaths};
    ///
    /// fn hold_owner_across_install(
    ///     index: &mut TwoTierIndex,
    ///     cx: &asupersync::Cx,
    ///     paths: &TwoTierIndexPaths,
    ///     binding: &FsviV2IdentityBinding,
    /// ) {
    ///     let owner = index.fast_admitted_owner();
    ///     let _ = index.try_replace_admitted_v2(cx, paths, binding, None);
    ///     let _ = owner;
    /// }
    /// ```
    ///
    /// The complementary runtime half -- that field drop order *inside* the
    /// owner is not load-bearing, because the serving index shares the owner's
    /// allocation rather than borrowing it -- is pinned by
    /// `owner_drop_order_is_not_load_bearing_because_the_image_is_shared_not_borrowed`.
    #[must_use]
    pub fn fast_admitted_owner(&self) -> Option<&ValidatedFsviBytes> {
        self.fast_source.admitted_owner()
    }

    /// The exact identity binding the fast tier was admitted under, when this
    /// index was opened through exact FSVI v2 admission (bd-ctzo).
    ///
    /// This is the artifact's own identity, not a caller's claim about it:
    /// admission refused the open unless the persisted canonical identity
    /// bytes, every component fingerprint, the storage contract and the
    /// full-width generation were byte-equal to it. It is what a query-side
    /// seam joins against, because the owner retains identity only as
    /// one-way canonical bytes.
    #[must_use]
    pub const fn fast_admitted_binding(&self) -> Option<&FsviV2IdentityBinding> {
        self.fast_source.admitted_binding()
    }

    /// Quality-tier counterpart of [`Self::fast_admitted_binding`].
    #[must_use]
    pub fn quality_admitted_binding(&self) -> Option<&FsviV2IdentityBinding> {
        self.quality_source
            .as_ref()
            .and_then(TierSource::admitted_binding)
    }

    /// Opt into native HNSW candidate retrieval for the admitted fast tier.
    ///
    /// This routes [`ActivatedTierSearch::search_fast`] and the fast arm of
    /// [`ActivatedTierSearch::search_union`] through the native graph. The
    /// progressive searcher binds the actual fast embedding response before
    /// traversal. Quality retrieval remains independently configured, and
    /// [`ActivatedTier::search_top_k`] remains an explicit exact scan.
    ///
    /// Construction is synchronous CPU work on the caller's lane and shares
    /// the exact admitted owner. No sidecar is read or written. Graph memory
    /// scales with physical rows and degree; tombstone routing can widen query
    /// candidates to the full physical row count. Smaller beams are approximate
    /// without a certified recall claim. Build and query errors propagate
    /// without an exact retry. Construction observes the caller's cancellation
    /// during graph work. A failed or cancelled build preserves the previous policy.
    ///
    /// [`Self::try_replace_admitted_v2`] prepares the successor's graph before
    /// swapping either tier, reusing unchanged rows and inserting appended rows
    /// when their complete identities and persisted bytes still match. Fresh
    /// pathname opens require explicit opt-in again, either by construction or
    /// [`Self::load_native_fast_hnsw`].
    ///
    /// # Errors
    /// Rejects invalid graph parameters, legacy tiers, or disagreement between
    /// the complete generation, document-ID contract or semantic/control kind
    /// of admitted tiers, before graph construction.
    /// Returns [`SearchError::Cancelled`] if the caller cancels or exhausts its budget.
    pub fn enable_native_fast_hnsw(
        &mut self,
        cx: &Cx,
        params: HnswParams,
        seed: u64,
    ) -> SearchResult<()> {
        tier_checkpoint(cx, "two_tier.native_fast_hnsw")?;
        params.validate()?;
        self.validate_native_hnsw_tiers("fast")?;
        let TierSource::AdmittedV2 { owner, .. } = &self.fast_source else {
            unreachable!("native tier validation requires an admitted fast owner");
        };
        let graph = ValidatedNativeHnsw::build(cx, Arc::clone(owner), params, seed)?;
        tier_checkpoint(cx, "two_tier.native_fast_hnsw")?;
        self.native_fast_hnsw = Some(NativeTierHnsw {
            params,
            seed,
            graph: Some(graph),
        });
        Ok(())
    }

    /// Whether admitted fast retrieval currently uses a native graph.
    ///
    /// This is independent of quality retrieval and the legacy `ann` feature.
    #[must_use]
    pub fn has_native_fast_hnsw(&self) -> bool {
        self.native_fast_hnsw
            .as_ref()
            .is_some_and(|policy| policy.graph.is_some())
    }

    /// Opt into native HNSW candidate retrieval for the admitted quality tier.
    ///
    /// This routes [`ActivatedTierSearch::search_quality`] and its quality
    /// contribution to [`ActivatedTierSearch::search_union`] through the native
    /// graph. The progressive searcher therefore retrieves quality candidates
    /// independently of its fast pool. Query producer admission still precedes
    /// traversal; [`ActivatedTier::search_top_k`] remains an explicit exact scan.
    /// Fast retrieval is independently configured; the legacy ANN adapter is
    /// unaffected.
    ///
    /// Construction is synchronous CPU work on the caller's lane. It retains
    /// the quality tier's exact admitted owner without copying its vector slab,
    /// and installs the graph only after successful structural admission. No
    /// sidecar is opened, written, repaired or selected. Graph memory scales
    /// with physical rows and configured degree; tombstones remain routing
    /// vertices and may widen query candidate memory to the full physical row
    /// count. Smaller beams are approximate, without a certified recall claim.
    ///
    /// The policy is reapplied transactionally by
    /// [`Self::try_replace_admitted_v2`]. A successor without quality keeps the
    /// policy with no graph; a later quality-bearing successor builds its own
    /// graph. Newer generations with unchanged or append-only rows can reuse
    /// their exact admitted predecessor graph. A fresh pathname reopen starts
    /// in exact mode until explicitly opted in again, either by construction or
    /// [`Self::load_native_quality_hnsw`].
    /// Build and query failures propagate without exact retry.
    /// Construction observes the caller's cancellation during graph work.
    ///
    /// # Errors
    /// Rejects invalid graph parameters, legacy tiers, or disagreement between
    /// the complete generation, document-ID contract or semantic/control kind
    /// of the admitted tiers. A failed or cancelled build leaves the prior policy
    /// unchanged. Cancellation returns [`SearchError::Cancelled`].
    pub fn enable_native_quality_hnsw(
        &mut self,
        cx: &Cx,
        params: HnswParams,
        seed: u64,
    ) -> SearchResult<()> {
        tier_checkpoint(cx, "two_tier.native_quality_hnsw")?;
        params.validate()?;
        self.validate_native_hnsw_tiers("quality")?;
        let graph = match self.quality_source.as_ref() {
            Some(TierSource::AdmittedV2 { owner, .. }) => Some(ValidatedNativeHnsw::build(
                cx,
                Arc::clone(owner),
                params,
                seed,
            )?),
            Some(TierSource::PathOpened(_)) => {
                unreachable!("native tier validation refuses an unadmitted quality owner");
            }
            None => None,
        };
        tier_checkpoint(cx, "two_tier.native_quality_hnsw")?;
        self.native_quality_hnsw = Some(NativeTierHnsw {
            params,
            seed,
            graph,
        });
        Ok(())
    }

    /// Persist the installed fast graph and its exact-owner receipt.
    ///
    /// The destination must use the `.fshnsw` extension. Its adjacent
    /// `.fshnsw.receipt` binds the graph to the complete retained FSVI bytes,
    /// generation, producer, input, storage, live document set, parameters and
    /// seed. Neither output may alias either vector artifact.
    ///
    /// This is an explicit staging operation. The caller owns a trusted,
    /// generation-specific destination and serializes its writers. Publish
    /// the containing generation only after both files are durable: the two
    /// file replacements are not one transaction. This never selects a new
    /// generation or changes the installed retrieval policy.
    ///
    /// # Errors
    /// Returns an error if no fast graph is installed, an output aliases a
    /// vector artifact, or graph/receipt validation or persistence fails.
    pub fn save_native_fast_hnsw(
        &self,
        graph_path: &Path,
    ) -> SearchResult<NativeHnswGenerationReceiptV2> {
        self.save_native_hnsw_policy(self.native_fast_hnsw.as_ref(), "fast", graph_path)
    }

    /// Persist the installed quality graph and its exact-owner receipt.
    ///
    /// Follows the explicit staging and durability contract of
    /// [`Self::save_native_fast_hnsw`]. A fast-only generation cannot persist
    /// an absent quality graph, even when its quality policy is retained.
    ///
    /// # Errors
    /// Returns an error if no quality graph is installed, an output aliases a
    /// vector artifact, or graph/receipt validation or persistence fails.
    pub fn save_native_quality_hnsw(
        &self,
        graph_path: &Path,
    ) -> SearchResult<NativeHnswGenerationReceiptV2> {
        self.save_native_hnsw_policy(self.native_quality_hnsw.as_ref(), "quality", graph_path)
    }

    /// Load and install a persisted fast graph for this exact retained tier.
    ///
    /// Receipt admission checks the complete owner identity and bytes before
    /// graph loading. The graph's stored parameters and seed must also equal
    /// the requested policy. Loading performs no writes and never rebuilds or
    /// silently falls back to exact retrieval. Any failure preserves both
    /// tiers and their existing retrieval policies. After success, queries
    /// retain the admitted graph in memory; later pathname changes cannot
    /// retarget it. Generation replacement reuses eligible unchanged rows or
    /// rebuilds for the successor owner before either tier is installed.
    ///
    /// # Errors
    /// Rejects legacy/mixed tiers, invalid or mismatched parameters/seed, and
    /// missing, stale, corrupt or incompatible graph/receipt artifacts.
    pub fn load_native_fast_hnsw(
        &mut self,
        graph_path: &Path,
        params: HnswParams,
        seed: u64,
    ) -> SearchResult<()> {
        let policy = self.load_native_hnsw_policy(
            Some(&self.fast_source),
            "fast",
            graph_path,
            params,
            seed,
        )?;
        self.native_fast_hnsw = Some(policy);
        Ok(())
    }

    /// Load and install a persisted quality graph for this exact retained tier.
    ///
    /// Follows [`Self::load_native_fast_hnsw`]'s read-only, validate-before-swap
    /// contract. A missing quality tier is an error; a sidecar cannot supply
    /// missing vector coverage. Quality candidates remain independent of the
    /// fast candidate pool after loading.
    ///
    /// # Errors
    /// Rejects absent/legacy/mixed tiers, invalid or mismatched parameters/seed,
    /// and missing, stale, corrupt or incompatible graph/receipt artifacts.
    pub fn load_native_quality_hnsw(
        &mut self,
        graph_path: &Path,
        params: HnswParams,
        seed: u64,
    ) -> SearchResult<()> {
        let policy = self.load_native_hnsw_policy(
            self.quality_source.as_ref(),
            "quality",
            graph_path,
            params,
            seed,
        )?;
        self.native_quality_hnsw = Some(policy);
        Ok(())
    }

    fn save_native_hnsw_policy(
        &self,
        policy: Option<&NativeTierHnsw>,
        tier: &str,
        graph_path: &Path,
    ) -> SearchResult<NativeHnswGenerationReceiptV2> {
        let graph = policy
            .and_then(|policy| policy.graph.as_ref())
            .ok_or_else(|| SearchError::InvalidConfig {
                field: format!("two_tier.native_{tier}_hnsw.graph"),
                value: "absent".to_owned(),
                reason: "build or load this tier's graph before persisting it".to_owned(),
            })?;
        let receipt_path = native_hnsw_generation_receipt_path(graph_path)?;
        let outputs = [graph_path, receipt_path.as_path()];
        for output in outputs {
            for vector in [
                Some(self.fast_source.artifact_path()),
                self.quality_source.as_ref().map(TierSource::artifact_path),
            ]
            .into_iter()
            .flatten()
            {
                if paths_alias(output, vector)? {
                    return Err(SearchError::InvalidConfig {
                        field: format!("two_tier.native_{tier}_hnsw.path"),
                        value: "vector-alias".to_owned(),
                        reason:
                            "graph and receipt outputs must be distinct from both vector artifacts"
                                .to_owned(),
                    });
                }
            }
        }
        if paths_alias(graph_path, &receipt_path)? {
            return Err(SearchError::InvalidConfig {
                field: format!("two_tier.native_{tier}_hnsw.path"),
                value: "receipt-alias".to_owned(),
                reason: "graph and receipt outputs must be distinct artifacts".to_owned(),
            });
        }
        graph.save(graph_path)
    }

    fn load_native_hnsw_policy(
        &self,
        source: Option<&TierSource>,
        tier: &str,
        graph_path: &Path,
        params: HnswParams,
        seed: u64,
    ) -> SearchResult<NativeTierHnsw> {
        params.validate()?;
        self.validate_native_hnsw_tiers(tier)?;
        let Some(TierSource::AdmittedV2 { owner, .. }) = source else {
            return Err(SearchError::InvalidConfig {
                field: format!("two_tier.native_{tier}_hnsw.owner"),
                value: "absent".to_owned(),
                reason: "a persisted graph requires its admitted vector tier".to_owned(),
            });
        };
        let (graph, receipt) = ValidatedNativeHnsw::load(Arc::clone(owner), graph_path)?;
        let parameters_match = [
            (receipt.params.m, params.m),
            (receipt.params.m0, params.m0),
            (receipt.params.ef_construction, params.ef_construction),
            (receipt.params.ef_search, params.ef_search),
        ]
        .into_iter()
        .all(|(loaded, requested)| usize::try_from(loaded) == Ok(requested));
        if !parameters_match || receipt.seed != seed {
            return Err(SearchError::InvalidConfig {
                field: format!("two_tier.native_{tier}_hnsw.policy"),
                value: "mismatch".to_owned(),
                reason: "persisted graph parameters and seed must equal the requested policy"
                    .to_owned(),
            });
        }
        Ok(NativeTierHnsw {
            params,
            seed,
            graph: Some(graph),
        })
    }

    /// Join the complete retained generation and cross-tier contracts before
    /// any graph reads vectors. Legacy publication nonces are insufficient.
    fn validate_native_hnsw_tiers(&self, requested_tier: &str) -> SearchResult<()> {
        let fast =
            self.fast_source
                .admitted_binding()
                .ok_or_else(|| SearchError::InvalidConfig {
                    field: format!("two_tier.native_{requested_tier}_hnsw.owner"),
                    value: "legacy-fast".to_owned(),
                    reason: "native retrieval requires an admitted FSVI v2 index".to_owned(),
                })?;
        match self.quality_source.as_ref() {
            Some(TierSource::AdmittedV2 { binding, .. }) => {
                validate_v2_pair_contract(
                    fast,
                    binding,
                    &format!("two_tier.native_{requested_tier}_hnsw"),
                )?;
            }
            Some(TierSource::PathOpened(_)) => {
                return Err(SearchError::InvalidConfig {
                    field: format!("two_tier.native_{requested_tier}_hnsw.owner"),
                    value: "legacy-quality".to_owned(),
                    reason: "native retrieval cannot adopt an unadmitted quality tier".to_owned(),
                });
            }
            None => {}
        }
        Ok(())
    }

    /// Whether admitted quality retrieval currently uses a native graph.
    ///
    /// A requested policy on a fast-only generation returns false; it does not
    /// invent quality coverage. This is independent of the legacy `ann` feature.
    #[must_use]
    pub fn has_native_quality_hnsw(&self) -> bool {
        self.native_quality_hnsw
            .as_ref()
            .is_some_and(|policy| policy.graph.is_some())
    }

    /// Admit a candidate generation and install it only if every tier of it
    /// is admitted (bd-typed-fsvi-owner-retention C5).
    ///
    /// The candidate is opened in full — path validation, per-tier exact
    /// admission against its own binding, alignment planning and ANN
    /// planning — BEFORE anything of `self` is disturbed. Any failure
    /// returns the typed error with the previously retained owners still
    /// installed and still serving byte-identically: there is no window in
    /// which this index is neither the old generation nor the new one, and a
    /// rejected candidate can neither modify nor evict the incumbent.
    ///
    /// A reader that opened its own [`TwoTierIndex`] over the same artifacts
    /// is unaffected either way — each index retains its own admitted byte
    /// image, so an installed successor never invalidates a live predecessor.
    ///
    /// Each native tier independently reuses an unchanged or append-only graph
    /// for a strictly newer generation. Reuse verifies complete identities,
    /// persisted vector bytes and row state, retaining graph node identities
    /// even when new documents change the physical row ordering. Edited or
    /// deleted rows require a full build. A reuse error or cancellation never
    /// triggers a rebuild and leaves both incumbent tiers installed.
    ///
    /// Once a v2 generation is installed, a replacement may advance its
    /// sequence or replay the identical tier artifacts. To restore previous
    /// content, publish it at a higher sequence. Historical generations can
    /// still be opened independently.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::open_admitted_v2_with_paths`] and of any
    /// requested native graph reuse or build, before any state change.
    pub fn try_replace_admitted_v2(
        &mut self,
        cx: &Cx,
        paths: &TwoTierIndexPaths,
        fast_binding: &FsviV2IdentityBinding,
        quality_binding: Option<&FsviV2IdentityBinding>,
    ) -> SearchResult<()> {
        tier_checkpoint(cx, "two_tier.replace_admitted_v2")?;
        let mut candidate = match Self::open_admitted_v2_candidate(
            paths,
            self.config.clone(),
            fast_binding,
            quality_binding,
            Some(self),
        ) {
            Ok(candidate) => candidate,
            Err(error) => {
                // Bounded digests only: generation sequence and truncated
                // fingerprint prefixes of the RETAINED owner, plus the typed
                // reason. Never vectors, queries, document text, or paths.
                warn!(
                    incumbent_generation = self.admitted_generation_sequence(),
                    incumbent_space = self.bounded_fast_space_digest(),
                    reason = %error,
                    "candidate generation was refused; the retained owner keeps serving"
                );
                return Err(error);
            }
        };
        if let Some(policy) = &self.native_fast_hnsw {
            candidate.validate_native_hnsw_tiers("fast")?;
            candidate.native_fast_hnsw =
                Some(policy.for_replacement(cx, candidate.fast_source.admitted_owner_arc())?);
        }
        if let Some(policy) = &self.native_quality_hnsw {
            candidate.validate_native_hnsw_tiers("quality")?;
            candidate.native_quality_hnsw = Some(
                policy.for_replacement(
                    cx,
                    candidate
                        .quality_source
                        .as_ref()
                        .and_then(TierSource::admitted_owner_arc),
                )?,
            );
        }
        tier_checkpoint(cx, "two_tier.replace_admitted_v2")?;
        info!(
            previous_generation = self.admitted_generation_sequence(),
            installed_generation = candidate.admitted_generation_sequence(),
            installed_space = candidate.bounded_fast_space_digest(),
            installed_records = candidate.doc_count(),
            "installed an admitted successor generation"
        );
        *self = candidate;
        Ok(())
    }

    /// Generation sequence of the retained fast owner, or `None` for a tier
    /// that was not admitted as FSVI v2.
    fn admitted_generation_sequence(&self) -> Option<u64> {
        self.fast_admitted_owner()
            .map(|owner| owner.witness().generation.sequence)
    }

    /// First 16 hex characters of the fast tier's space fingerprint — enough
    /// to correlate an event, bounded so a log line can never carry a full
    /// identity image.
    fn bounded_fast_space_digest(&self) -> Option<String> {
        self.fast_space_fingerprint_hex
            .as_ref()
            .map(|hex| hex.chars().take(16).collect())
    }

    /// Activate typed owner-backed search for one query
    /// (bd-core-vector-space-search-guard-ctzo).
    ///
    /// Every identity join happens HERE, before a single vector byte is
    /// read: requested topology against the tiers actually retained, the
    /// artifact's own canonical identity against the caller's admitted
    /// binding, the complete bd-9xuj admission law (space fingerprints join
    /// AND the producer is identical — a certified-foreign producer is
    /// comparison-grade telemetry and is refused here), storage identity,
    /// dimension, and the generation and live-docset witnesses used for
    /// coverage. The returned [`ActivatedTierSearch`] is the only route to a
    /// vector read, so no search method can run ahead of its validation:
    /// there is nothing to instrument for "zero work before rejection"
    /// because the work is unreachable, not merely unreached.
    ///
    /// The expected identity bundle is the one this index RETAINS from its own
    /// admission ([`Self::fast_admitted_binding`]), never a bundle the caller
    /// supplies. The r1 revision of this method took the bindings as
    /// parameters and defended itself by comparing the caller's canonical
    /// bytes against the artifact's; retaining the binding at admission
    /// removes the parameter instead of checking it, so "the caller presented
    /// an identity this artifact does not carry" stops being a refusal and
    /// becomes unrepresentable. It also removes the plumbing that would
    /// otherwise force every search caller to carry a binding it has no way
    /// to obtain.
    ///
    /// The activation retains a clone of the caller's context. Cancellation
    /// remains visible to subsequent retrieval and coverage calls, including
    /// requests for zero results. Native traversal checks during graph work;
    /// synchronous exact scans check before and after the scan.
    ///
    /// # Errors
    ///
    /// Returns [`SearchError::InvalidConfig`] naming the exact tier and
    /// contract field for a topology, identity, producer, dimension or
    /// generation mismatch, and for a tier the query requests that this
    /// index does not retain as an admitted v2 owner. Returns
    /// [`SearchError::Cancelled`] when the caller cancels or exhausts its budget.
    pub fn activate_owner_backed_search<'index, 'query>(
        &'index self,
        cx: &Cx,
        embeddings: &'query TieredQueryEmbeddings,
    ) -> SearchResult<ActivatedTierSearch<'index, 'query>> {
        tier_checkpoint(cx, "search_activation")?;
        let topology = embeddings.supported_topology();
        let fast = match embeddings.fast() {
            Some(query) => Some(activate_tier(
                cx,
                self.fast_source.admitted_pair(),
                query,
                "fast",
                self.native_fast_hnsw.as_ref().and_then(|policy| {
                    policy
                        .graph
                        .as_ref()
                        .map(|graph| (graph, policy.params.ef_search))
                }),
            )?),
            None => None,
        };
        let quality = match embeddings.quality() {
            Some(query) => Some(activate_tier(
                cx,
                self.quality_source
                    .as_ref()
                    .and_then(TierSource::admitted_pair),
                query,
                "quality",
                self.native_quality_hnsw.as_ref().and_then(|policy| {
                    policy
                        .graph
                        .as_ref()
                        .map(|graph| (graph, policy.params.ef_search))
                }),
            )?),
            None => None,
        };
        if fast.is_none() && quality.is_none() {
            return Err(SearchError::InvalidConfig {
                field: "search_activation.topology".to_owned(),
                value: format!("{topology:?}"),
                reason: "no tier was requested; vector activation requires at least one \
                         owner-backed tier"
                    .to_owned(),
            });
        }
        tier_checkpoint(cx, "search_activation")?;
        Ok(ActivatedTierSearch {
            index: self,
            fast,
            quality,
            topology,
        })
    }

    /// Quality-tier counterpart of [`Self::fast_admitted_owner`].
    ///
    /// `None` both when no quality tier is loaded and when the loaded one is
    /// a plain v1 path-opened tier.
    #[must_use]
    pub fn quality_admitted_owner(&self) -> Option<&ValidatedFsviBytes> {
        self.quality_source
            .as_ref()
            .and_then(TierSource::admitted_owner)
    }

    /// Search a legacy fast tier only.
    ///
    /// Admitted v2 tiers require [`Self::activate_owner_backed_search`] so the
    /// actual query producer is checked before retrieval.
    ///
    /// # Errors
    ///
    /// Returns [`SearchError::InvalidConfig`] for an admitted v2 tier.
    /// Propagates errors from source-aware HNSW candidate retrieval (when ANN
    /// is selected) or `VectorIndex::search_top_k` (brute-force fallback).
    pub fn search_fast(&self, query_vec: &[f32], k: usize) -> SearchResult<Vec<VectorHit>> {
        self.search_fast_with_params(query_vec, k, None)
    }

    /// Search the fast tier with optional brute-force parallelism overrides.
    ///
    /// A configured ANN graph or truncated Matryoshka search takes precedence.
    /// Otherwise `Some(params)` selects an exact scan with the requested Rayon
    /// settings. With `None`, F16 indexes without a resident WAL use int8
    /// candidate selection followed by exact f16 rescoring.
    ///
    /// # Errors
    ///
    /// Returns [`SearchError::InvalidConfig`] for an admitted v2 tier.
    /// Propagates errors from source-aware HNSW candidate retrieval (when ANN
    /// is selected) or `VectorIndex::search_top_k_with_params` / `search_top_k`.
    pub fn search_fast_with_params(
        &self,
        query_vec: &[f32],
        k: usize,
        params: Option<SearchParams>,
    ) -> SearchResult<Vec<VectorHit>> {
        self.fast_source.require_legacy_raw_query("fast")?;
        self.search_fast_candidates(query_vec, k, params, UncancelledScan)
            .map(deduplicate_ranked_hits)
    }

    fn search_fast_candidates(
        &self,
        query_vec: &[f32],
        k: usize,
        params: Option<SearchParams>,
        cancel: impl ScanCancellation,
    ) -> SearchResult<Vec<VectorHit>> {
        cancel.checkpoint()?;
        #[cfg(feature = "ann")]
        if let Some(ann) = &self.fast_ann {
            // Source-aware HNSW filters tombstones and exact-repairs native
            // underfill. Request exactly k physical main candidates so
            // duplicate document IDs consume the same pre-resolution slots as
            // canonical VectorIndex search; overfetching would incorrectly
            // backfill lower-ranked public IDs.
            let (hits, stats) = ann.knn_search_raw_with_stats_against(
                self.fast_tier(),
                query_vec,
                k,
                self.config.hnsw_ef_search,
            )?;
            cancel.checkpoint()?;
            if let Some(reason) = stats.fallback_reason {
                let fallback_count = self
                    .ann_fallback_count
                    .fetch_add(1, AtomicOrdering::Relaxed)
                    .saturating_add(1);
                // HNSW emits the first warning for this graph. Keep per-query
                // diagnostics at debug level even when exact repair repeats.
                debug!(
                    ?reason,
                    fallback_count,
                    index_size = stats.index_size,
                    k_requested = stats.k_requested,
                    ef_search = stats.ef_search,
                    search_time_us = stats.search_time_us,
                    "fast-tier ANN degraded to exact search"
                );
            }
            if self.ann_selected_wal_superseded_row(&hits) {
                // A durable WAL replacement can outlive its main-file
                // tombstone after a crash. Exact search excludes such a row
                // before selection, so the next live row takes its slot
                // (0dc3df2f); the graph only offers its k nearest physical
                // rows, so the search defers to exact search (bd-1hp90).
                debug!(
                    k,
                    "fast-tier ANN selected a row its resident WAL supersedes; using exact search"
                );
                return self.fast_tier().search_top_k_controlled::<false>(
                    query_vec,
                    k,
                    None,
                    SearchParams::default(),
                    cancel,
                );
            }

            let hits = self.resolve_fast_ann_and_wal(hits, query_vec, k)?;
            cancel.checkpoint()?;
            return Ok(hits);
        }
        let mrl_config = crate::mrl::MrlConfig {
            search_dims: self.config.mrl_search_dims,
            rescore_dims: 0,
            rescore_top_k: self.config.mrl_rescore_top_k,
        };

        if mrl_config.search_dims > 0 && mrl_config.search_dims < self.fast_tier().dimension() {
            return self
                .fast_tier()
                .mrl_search_controlled(
                    query_vec,
                    k,
                    &mrl_config,
                    None,
                    params.unwrap_or_default(),
                    cancel,
                )
                .map(|(hits, _)| hits);
        }

        // The default legacy fast tier rescores up to three candidates per
        // requested row. A winner outside that pool cannot be recovered here.
        const FAST_TIER_MULT: usize = 3;
        params.map_or_else(
            || {
                self.fast_tier().search_top_k_int8_rows_controlled(
                    query_vec,
                    k,
                    FAST_TIER_MULT,
                    cancel,
                )
            },
            |params| {
                self.fast_tier()
                    .search_top_k_controlled::<false>(query_vec, k, None, params, cancel)
            },
        )
    }

    /// Search the fast tier with typed zero-signal classification.
    ///
    /// Behaves like [`Self::search_fast`] with the fail-closed differences
    /// of the classified exact lane
    /// ([`VectorIndex::search_top_k_classified`]): non-finite queries are
    /// rejected instead of silently scoring garbage, unusable stored vectors
    /// cannot contribute ranks, and an empty result
    /// always carries a typed [`ZeroSignalReason`]. Availability transitions
    /// are logged once per state change, never per query.
    ///
    /// # Errors
    ///
    /// Everything [`Self::search_fast`] returns, plus
    /// [`SearchError::InvalidConfig`] for non-finite query vectors.
    pub fn search_fast_classified(
        &self,
        query_vec: &[f32],
        k: usize,
    ) -> SearchResult<ClassifiedHits> {
        self.search_fast_classified_with_params(query_vec, k, None)
    }

    /// Classified fast-tier retrieval with optional exact-scan parallelism settings.
    ///
    /// ANN and dimension truncation retain the backend precedence of
    /// [`Self::search_fast_with_params`].
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::search_fast_classified`].
    pub fn search_fast_classified_with_params(
        &self,
        query_vec: &[f32],
        k: usize,
        params: Option<SearchParams>,
    ) -> SearchResult<ClassifiedHits> {
        self.fast_source.require_legacy_raw_query("fast")?;
        self.search_fast_classified_controlled(query_vec, k, params, UncancelledScan)
    }

    /// Classified fast retrieval under the caller's cancellation context.
    ///
    /// The default int8 path checks cold quantization, candidate selection,
    /// rescoring and result preparation. Explicit exact scans and resident-WAL
    /// fallbacks use the same context. ANN and dimension truncation retain their
    /// backend precedence, with checks at their synchronous call boundaries.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::search_fast_classified_with_params`],
    /// plus [`SearchError::Cancelled`] without returning partial candidates.
    pub fn search_fast_classified_cancellable(
        &self,
        cx: &Cx,
        query_vec: &[f32],
        k: usize,
        params: Option<SearchParams>,
    ) -> SearchResult<ClassifiedHits> {
        tier_checkpoint(cx, "search_activation.fast")?;
        self.fast_source.require_legacy_raw_query("fast")?;
        self.search_fast_classified_controlled(query_vec, k, params, cx)
    }

    /// Exact fast-tier retrieval with a filter applied before the top-k cutoff.
    ///
    /// This explicit filtered lane bypasses ANN, int8 candidate selection and
    /// dimension truncation, so a selective allow-list cannot be starved by
    /// unrelated approximate candidates. The filter receives document IDs
    /// without metadata; hybrid callers must supply a safe candidate bound and
    /// check the full predicate after hydrating metadata.
    ///
    /// # Errors
    ///
    /// Refuses admitted v2 owners before invoking the filter, including for
    /// zero-limit requests. Use the activated owner's filtered lane for v2.
    /// Propagates dimension, decode and cancellation errors without a partial
    /// result page.
    pub fn search_fast_classified_filtered_cancellable(
        &self,
        cx: &Cx,
        query_vec: &[f32],
        k: usize,
        filter: &dyn SearchFilter,
        params: Option<SearchParams>,
    ) -> SearchResult<ClassifiedHits> {
        tier_checkpoint(cx, "search_activation.fast")?;
        self.fast_source.require_legacy_raw_query("fast")?;
        let classified = self.fast_tier().search_top_k_classified_cancellable(
            cx,
            query_vec,
            k,
            Some(filter),
            params.unwrap_or_default(),
        )?;
        tier_checkpoint(cx, "search_activation.fast")?;
        self.note_zero_signal(classified.zero_signal);
        Ok(classified)
    }

    fn search_fast_classified_controlled(
        &self,
        query_vec: &[f32],
        k: usize,
        params: Option<SearchParams>,
        cancel: impl ScanCancellation,
    ) -> SearchResult<ClassifiedHits> {
        cancel.checkpoint()?;
        if query_vec.len() != self.fast_tier().dimension() {
            return Err(SearchError::DimensionMismatch {
                expected: self.fast_tier().dimension(),
                found: query_vec.len(),
            });
        }
        if let Some(reason) = query_zero_signal(query_vec, k)? {
            let classified = ClassifiedHits::empty(reason);
            self.note_zero_signal(classified.zero_signal);
            return Ok(classified);
        }
        let fast = self.fast_tier();
        let result = classified_candidates_controlled(
            k,
            fast.record_count().saturating_add(fast.wal_entries.len()),
            |candidate_limit| {
                self.search_fast_candidates(query_vec, candidate_limit, params, cancel)
            },
            |hit| fast.classified_hit_is_usable(hit),
            || self.classified_fast_census(cancel),
            cancel,
        );
        cancel.checkpoint()?;
        let mut classified = result?;
        classified.hits = deduplicate_ranked_hits(classified.hits);
        cancel.checkpoint()?;
        self.note_zero_signal(classified.zero_signal);
        Ok(classified)
    }

    /// Classify why a well-formed fast-tier search returned nothing.
    ///
    /// Mirrors [`VectorIndex::search_top_k_classified`], with one refinement:
    /// when ANN owns candidate retrieval and the census still shows usable
    /// live vectors, the empty result is the ANN-availability anomaly rather
    /// than a data problem.
    fn classified_fast_census(
        &self,
        cancel: impl ScanCancellation,
    ) -> SearchResult<(bool, ZeroSignalReason)> {
        let (usable, reason) = self
            .fast_tier()
            .classified_search_census_cancellable(cancel, false)?;
        #[cfg(feature = "ann")]
        let reason =
            if self.fast_ann.is_some() && usable && reason == ZeroSignalReason::NoUsableVectors {
                ZeroSignalReason::AnnReturnedEmptyDespiteUsableVectors
            } else {
                reason
            };
        Ok((usable, reason))
    }

    /// Record a zero-signal observation and log state transitions exactly
    /// once.
    ///
    /// Request-scoped reasons (k = 0, filters, query vector defects) are
    /// per-request events: they log at debug and never touch the state
    /// machine, so an interleaved k = 0 query cannot fabricate a recovery
    /// or a re-degradation. State-scoped reasons participate in the
    /// transition machine: availability failures warn once per transition,
    /// benign states log at info once per transition, and the first
    /// hit-producing search after any state-scoped emptiness logs recovery.
    fn note_zero_signal(&self, reason: Option<ZeroSignalReason>) {
        // Hash the actual artifact path (a v2 owner's internal path is synthetic).
        // Only transition events need the hash. Doctor can report the full census
        // under this same key without adding a vector scan to the search path.
        let index_path_hash = || {
            frankensearch_core::sha256_checksum(
                self.fast_index_path().as_os_str().as_encoded_bytes(),
            )
        };
        match reason {
            Some(request_scoped) if request_scoped.is_request_scoped() => {
                debug!(
                    reason_code = request_scoped.reason_code(),
                    "fast-tier search returned empty: request-scoped zero-signal"
                );
            }
            Some(state_scoped) => {
                let code = zero_signal_code(state_scoped);
                let previous = self.last_zero_signal.swap(code, AtomicOrdering::Relaxed);
                if previous == code {
                    return;
                }
                if state_scoped.is_availability_failure() {
                    warn!(
                        index_path_hash = %index_path_hash(),
                        reason_code = state_scoped.reason_code(),
                        reason = %state_scoped,
                        "fast-tier semantic lane is unusable"
                    );
                } else {
                    info!(
                        index_path_hash = %index_path_hash(),
                        reason_code = state_scoped.reason_code(),
                        reason = %state_scoped,
                        "fast-tier semantic lane has no signal"
                    );
                }
            }
            None => {
                let previous = self
                    .last_zero_signal
                    .swap(ZERO_SIGNAL_NONE, AtomicOrdering::Relaxed);
                if previous != ZERO_SIGNAL_NONE {
                    info!(
                        index_path_hash = %index_path_hash(),
                        "fast-tier semantic lane recovered: search produced hits"
                    );
                }
            }
        }
    }

    /// Whether an ANN-selected live main row has a resident WAL replacement.
    #[cfg(feature = "ann")]
    fn ann_selected_wal_superseded_row(&self, ann_hits: &[VectorHit]) -> bool {
        let fast = self.fast_tier();
        if fast.wal_entries.is_empty() {
            return false;
        }
        let base_index = fast.record_count();
        let wal_doc_ids: HashSet<&str> = fast
            .wal_entries
            .iter()
            .map(|entry| entry.doc_id.as_str())
            .collect();
        ann_hits.iter().any(|hit| {
            usize::try_from(hit.index)
                .is_ok_and(|position| position < base_index && !fast.is_deleted(position))
                && wal_doc_ids.contains(hit.doc_id.as_str())
        })
    }

    #[cfg(feature = "ann")]
    fn resolve_fast_ann_and_wal(
        &self,
        ann_hits: Vec<VectorHit>,
        query_vec: &[f32],
        k: usize,
    ) -> SearchResult<Vec<VectorHit>> {
        // HNSW maps compact graph ids to canonical physical VectorIndex rows.
        // Keep that identity: resolving through doc_id would collapse distinct
        // physical rows before the canonical result resolver gets to rank them.
        let base_index = self.fast_tier().record_count();
        let mut hits = Vec::with_capacity(
            ann_hits
                .len()
                .saturating_add(self.fast_tier().wal_entries.len()),
        );
        for hit in ann_hits {
            if let Ok(position) = usize::try_from(hit.index)
                && position < base_index
                && !self.fast_tier().is_deleted(position)
            {
                hits.push(hit);
            }
        }

        // Resident WAL entries are not in the native graph. Preserve canonical
        // `VectorIndex::resolve_sorted_entries` semantics exactly:
        //
        // 1. rank the physical main+WAL candidate pool;
        // 2. retain only the physical top-k;
        // 3. suppress a main hit when any resident WAL version of its doc_id
        //    exists (including a non-finite/corrupt version);
        // 4. the public caller deduplicates doc_ids best-first after any vector checks.
        //
        // A selected main row its WAL supersedes never reaches this point:
        // the search defers to exact search, which excludes it before
        // selection, so step 3 remains only as a safety net.
        for (wal_index, entry) in self.fast_tier().wal_entries.iter().enumerate() {
            let score = dot_product_f32_f32(&entry.embedding, query_vec)?;
            if !score.is_finite() {
                continue;
            }
            let virtual_index =
                base_index
                    .checked_add(wal_index)
                    .ok_or_else(|| SearchError::InvalidConfig {
                        field: "index".to_owned(),
                        value: wal_index.to_string(),
                        reason: "WAL virtual index overflow".to_owned(),
                    })?;
            let index = u32::try_from(virtual_index).map_err(|_| SearchError::InvalidConfig {
                field: "index".to_owned(),
                value: virtual_index.to_string(),
                reason: "WAL entry index exceeds u32 range".to_owned(),
            })?;
            hits.push(VectorHit {
                index,
                score,
                doc_id: entry.doc_id.as_str().into(),
            });
        }

        let by_score_index = |left: &VectorHit, right: &VectorHit| {
            left.cmp_by_score(right)
                .then_with(|| left.index.cmp(&right.index))
        };
        const SELECT_NTH_MIN: usize = 256;
        if k < hits.len() && hits.len() >= SELECT_NTH_MIN {
            hits.select_nth_unstable_by(k, by_score_index);
            hits.truncate(k);
            hits.sort_unstable_by(by_score_index);
        } else {
            hits.sort_by(by_score_index);
            hits.truncate(k);
        }

        let wal_doc_ids: HashSet<&str> = self
            .fast_tier()
            .wal_entries
            .iter()
            .map(|entry| entry.doc_id.as_str())
            .collect();
        hits.retain(|hit| {
            let is_main = usize::try_from(hit.index).is_ok_and(|index| index < base_index);
            !(is_main && wal_doc_ids.contains(hit.doc_id.as_str()))
        });
        Ok(hits)
    }

    /// Retrieve exact quality candidates bound to their actual query producer.
    ///
    /// Admitted v2 tiers validate the complete retained space and producer
    /// binding. Legacy v1 tiers must carry the query producer's complete
    /// fingerprint in their revision header, as written by
    /// [`TwoTierIndexBuilder::set_quality_identity`].
    /// This method does not mint a retrieval coverage witness; callers needing
    /// one use [`Self::activate_owner_backed_search`].
    ///
    /// # Errors
    ///
    /// Returns [`SearchError::InvalidConfig`] when the quality tier is absent or
    /// its stored producer differs. Propagates dimension and vector read errors,
    /// and returns [`SearchError::Cancelled`] without a partial candidate set.
    pub fn search_quality_with_producer(
        &self,
        cx: &Cx,
        query: &BoundQueryEmbedding,
        k: usize,
    ) -> SearchResult<Vec<VectorHit>> {
        Ok(self
            .search_quality_classified_with_producer(cx, query, k, None)?
            .hits)
    }

    /// Retrieve classified quality candidates bound to the persisted producer.
    /// Explicit parameters configure the same exact scan; no raw-vector
    /// search or dimension-only admission is exposed by this entry point.
    /// The caller's cancellation context covers main rows, resident WAL,
    /// unusable-candidate widening and any empty-result census, including
    /// Rayon scans selected by the explicit parameters.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::search_quality_with_producer`].
    pub fn search_quality_classified_with_producer(
        &self,
        cx: &Cx,
        query: &BoundQueryEmbedding,
        k: usize,
        params: Option<SearchParams>,
    ) -> SearchResult<ClassifiedHits> {
        tier_checkpoint(cx, "search_activation.quality")?;
        if let Some(pair) = self
            .quality_source
            .as_ref()
            .and_then(TierSource::admitted_pair)
        {
            return activate_tier(cx, Some(pair), query, "quality", None)?
                .search_exact_classified(k, params);
        }
        self.search_quality_classified_with_producer_controlled(query, k, None, params, cx)
    }

    /// Exact quality retrieval with producer admission and a pre-scoring filter.
    ///
    /// Retains the complete query identity checks of
    /// [`Self::search_quality_classified_with_producer`]. The filter receives
    /// document IDs without metadata and runs during selection, before the
    /// top-k cutoff. Native graph candidates do not limit this explicit lane.
    ///
    /// # Errors
    ///
    /// Returns the same identity, dimension, decode and cancellation errors as
    /// [`Self::search_quality_classified_with_producer`]. Identity admission
    /// precedes filter invocation, including for empty candidate sets and k=0.
    pub fn search_quality_classified_with_producer_and_filter(
        &self,
        cx: &Cx,
        query: &BoundQueryEmbedding,
        k: usize,
        filter: &dyn SearchFilter,
        params: Option<SearchParams>,
    ) -> SearchResult<ClassifiedHits> {
        tier_checkpoint(cx, "search_activation.quality")?;
        if let Some(pair) = self
            .quality_source
            .as_ref()
            .and_then(TierSource::admitted_pair)
        {
            return activate_tier(cx, Some(pair), query, "quality", None)?.search_top_k_filtered(
                k,
                filter,
                params.unwrap_or_default(),
            );
        }
        self.search_quality_classified_with_producer_controlled(query, k, Some(filter), params, cx)
    }

    fn search_quality_classified_with_producer_controlled(
        &self,
        query: &BoundQueryEmbedding,
        k: usize,
        filter: Option<&dyn SearchFilter>,
        params: Option<SearchParams>,
        cancel: impl ScanCancellation,
    ) -> SearchResult<ClassifiedHits> {
        cancel.checkpoint()?;
        let index = self
            .quality_tier()
            .ok_or_else(|| SearchError::InvalidConfig {
                field: "search_activation.quality".to_owned(),
                value: "absent".to_owned(),
                reason: "quality retrieval requires a quality index".to_owned(),
            })?;
        if index.embedder_revision() != query.identity_fingerprint() {
            return Err(SearchError::InvalidConfig {
                field: "search_activation.quality.producer_revision".to_owned(),
                value: index.embedder_revision().to_owned(),
                reason: "rebuild the quality index with the query's complete producer identity"
                    .to_owned(),
            });
        }
        index.search_top_k_classified_cancellable(
            cancel,
            query.vector(),
            k,
            filter,
            params.unwrap_or_default(),
        )
    }

    /// Complete fast-tier evidence for an already selected document union.
    ///
    /// The original fast query must carry its actual producer identity. V2
    /// owners repeat the full admission join; producer-stamped v1 indices
    /// require the same complete fingerprint as their revision header. Only
    /// the requested IDs are scored, exactly and without ANN truncation. Hits
    /// retain their fast physical or WAL ordinals; absent, deleted and unusable
    /// vectors contribute no observation. This does not mint retrieval coverage.
    /// The request's scan policy also governs selective gathers, including
    /// sequential-only execution and the parallel threshold and chunk size.
    ///
    /// # Errors
    /// Returns a typed identity, dimension, decode or cancellation error before
    /// allowing incomplete evidence to escape as a successful refinement.
    pub fn fast_candidates_with_producer(
        &self,
        cx: &Cx,
        query: &BoundQueryEmbedding,
        doc_ids: &[&str],
        params: Option<SearchParams>,
    ) -> SearchResult<Vec<VectorHit>> {
        tier_checkpoint(cx, "fast_candidate_evidence")?;
        let index = self.fast_tier();
        let admitted = if let Some(pair) = self.fast_source.admitted_pair() {
            Some(activate_tier(cx, Some(pair), query, "fast", None)?)
        } else if index.embedder_revision() != query.identity_fingerprint() {
            return Err(SearchError::InvalidConfig {
                field: "search_activation.fast.producer_revision".to_owned(),
                value: index.embedder_revision().to_owned(),
                reason: "candidate evidence requires the fast query's complete producer identity"
                    .to_owned(),
            });
        } else {
            None
        };
        let filter = IncludeDocIdsFilter::new(doc_ids);
        // The candidate cutoff is in physical rows. Score every admitted copy
        // of these IDs so duplicate rows cannot hide a different requested ID.
        // The gather allocates for matched rows, never the corpus-wide bound.
        let limit = index.record_count().saturating_add(index.wal_entries.len());
        let params = params.unwrap_or_default();
        let result = match admitted {
            Some(tier) => tier.search_top_k_filtered(limit, &filter, params)?,
            None => index.search_top_k_classified_cancellable(
                cx,
                query.vector(),
                limit,
                Some(&filter),
                params,
            )?,
        };
        Ok(result.hits)
    }

    /// Compute legacy quality-tier scores for fast-index document positions.
    ///
    /// Missing or unusable vectors and non-finite scores produce `None`.
    /// A resident WAL row shadows the main row even when it has no usable score.
    /// Admitted v2 tiers require [`Self::quality_scores_for_hits_with_producer`],
    /// including when the supplied hit batch is empty.
    ///
    /// # Errors
    ///
    /// Returns [`SearchError::InvalidConfig`] for an admitted v2 quality tier.
    /// Returns `SearchError::DimensionMismatch` if `query_vec` does not match
    /// the quality index dimensionality (when a quality index is present), and
    /// propagates decode/corruption errors from the quality index.
    pub fn quality_scores_for_hits(
        &self,
        query_vec: &[f32],
        hits: &[VectorHit],
    ) -> SearchResult<Vec<Option<f32>>> {
        if let Some(source) = &self.quality_source {
            source.require_legacy_raw_query("quality")?;
        }
        self.quality_scores_for_hits_controlled(query_vec, hits, UncancelledScan)
    }

    /// Compute the same quality evidence with cooperative cancellation.
    ///
    /// WAL resolution, duplicate recovery and scoring observe the caller's
    /// context. Cancellation returns an error instead of a partial score batch.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::quality_scores_for_hits`], plus
    /// [`SearchError::Cancelled`] when the caller cancels during completion.
    pub fn quality_scores_for_hits_cancellable(
        &self,
        cx: &Cx,
        query_vec: &[f32],
        hits: &[VectorHit],
    ) -> SearchResult<Vec<Option<f32>>> {
        tier_checkpoint(cx, "search_activation.quality")?;
        if let Some(source) = &self.quality_source {
            source.require_legacy_raw_query("quality")?;
        }
        self.quality_scores_for_hits_controlled(query_vec, hits, cx)
    }

    /// Complete exact quality evidence using the actual query producer.
    ///
    /// The returned scores remain aligned with `hits`; absent, deleted and
    /// unusable quality vectors contribute `None`. Admitted v2 tiers check
    /// their complete retained space and producer binding before any row is
    /// read. A legacy tier must carry the query's complete producer fingerprint
    /// in its revision header. Empty batches still perform admission.
    ///
    /// This only scores supplied document IDs and does not mint retrieval
    /// coverage or expand a fast candidate pool.
    ///
    /// # Errors
    /// Returns identity, dimension, decode or cancellation errors, including
    /// a missing quality tier or a same-width query from a different producer.
    pub fn quality_scores_for_hits_with_producer(
        &self,
        cx: &Cx,
        query: &BoundQueryEmbedding,
        hits: &[VectorHit],
    ) -> SearchResult<Vec<Option<f32>>> {
        tier_checkpoint(cx, "quality_candidate_evidence")?;
        let source = self
            .quality_source
            .as_ref()
            .ok_or_else(|| SearchError::InvalidConfig {
                field: "search_activation.quality".to_owned(),
                value: "absent".to_owned(),
                reason: "quality evidence requires a quality index".to_owned(),
            })?;
        if let Some(pair) = source.admitted_pair() {
            activate_tier(cx, Some(pair), query, "quality", None)?;
        } else if source.index().embedder_revision() != query.identity_fingerprint() {
            return Err(SearchError::InvalidConfig {
                field: "search_activation.quality.producer_revision".to_owned(),
                value: source.index().embedder_revision().to_owned(),
                reason: "quality evidence requires the query's complete producer identity"
                    .to_owned(),
            });
        }
        self.quality_scores_for_hits_controlled(query.vector(), hits, cx)
    }

    fn quality_scores_for_hits_controlled(
        &self,
        query_vec: &[f32],
        hits: &[VectorHit],
        cancel: impl ScanCancellation,
    ) -> SearchResult<Vec<Option<f32>>> {
        cancel.checkpoint()?;
        let Some(quality_index) = self.quality_tier() else {
            let scores = vec![None; hits.len()];
            cancel.checkpoint()?;
            return Ok(scores);
        };

        if query_vec.len() != quality_index.dimension() {
            return Err(SearchError::DimensionMismatch {
                expected: quality_index.dimension(),
                found: query_vec.len(),
            });
        }

        if hits.is_empty() {
            cancel.checkpoint()?;
            return Ok(Vec::new());
        }

        // Precompute `doc_id → latest WAL entry index` once, instead of an O(W)
        // reverse linear scan of the quality WAL **per hit** (was O(hits·W); the
        // exact scan in `search.rs` already precomputes a WAL map). `&str` keys
        // borrow the WAL doc_ids (no clone); forward insert keeps the latest
        // (highest-index) entry, matching the prior rev-scan-first-match. Empty
        // WAL → non-allocating empty map, so the common (compacted) path is neutral.
        let wal_latest: HashMap<&str, usize> = {
            let mut m = HashMap::with_capacity(quality_index.wal_entries.len());
            for (i, entry) in quality_index.wal_entries.iter().enumerate() {
                cancel.checkpoint_at(i)?;
                m.insert(entry.doc_id.as_str(), i);
            }
            m
        };

        cancel.checkpoint()?;
        let mut scores = Vec::with_capacity(hits.len());
        for (offset, hit) in hits.iter().enumerate() {
            cancel.checkpoint_at(offset)?;
            if let Some(&i) = wal_latest.get(hit.doc_id.as_str()) {
                let embedding = &quality_index.wal_entries[i].embedding;
                let score = if crate::vector_signal_usable(embedding) {
                    let score = dot_product_f32_f32(embedding, query_vec)?;
                    score.is_finite().then_some(score)
                } else {
                    None
                };
                scores.push(score);
                continue;
            }

            let fast_idx = hit.index as usize;
            let mapped = if fast_idx < self.fast_tier().record_count()
                && self.fast_tier().doc_id_at(fast_idx)? == hit.doc_id
            {
                self.quality_index_for_fast_index(fast_idx)
                    .filter(|&row| !quality_index.is_deleted(row))
            } else {
                None
            };
            let quality_row =
                usable_main_row_for_doc_id_controlled(quality_index, &hit.doc_id, mapped, cancel)?;
            let score = match quality_row {
                Some(row) => {
                    let score = quality_index.dot_query_at(row, query_vec)?;
                    score.is_finite().then_some(score)
                }
                None => None,
            };
            scores.push(score);
        }
        cancel.checkpoint()?;
        Ok(scores)
    }

    /// Returns true when a quality index was loaded.
    #[must_use]
    pub const fn has_quality_index(&self) -> bool {
        self.quality_source.is_some()
    }

    /// Returns true when the legacy fast-tier ANN adapter is loaded/enabled.
    ///
    /// Available even without this crate's `ann` feature so consumers can
    /// enforce an exact-search policy when another dependency enables `ann`
    /// through Cargo feature unification. Native HNSW has separate per-tier
    /// accessors and is not included here.
    #[must_use]
    pub const fn has_fast_ann(&self) -> bool {
        #[cfg(feature = "ann")]
        {
            self.fast_ann.is_some()
        }
        #[cfg(not(feature = "ann"))]
        {
            false
        }
    }

    /// Number of fast-tier ANN queries that degraded to an exact scan.
    ///
    /// This monotonic counter makes persistent graph underfill observable even
    /// through search APIs that return only hits.
    #[cfg(feature = "ann")]
    #[must_use]
    pub fn ann_fallback_count(&self) -> u64 {
        self.ann_fallback_count.load(AtomicOrdering::Relaxed)
    }

    /// Number of physical main-file rows in the fast tier, including tombstones.
    /// This bounds main-file row ordinals. For source membership use [`Self::live_doc_count`].
    #[must_use]
    pub fn doc_count(&self) -> usize {
        self.fast_tier().record_count()
    }

    /// Number of distinct live fast-tier document IDs, including resident WAL
    /// inserts and replacements. Unusable vectors still belong to the source
    /// population. Uses the sealed witness for admitted v2. For a legacy index,
    /// the first successful census streams the sorted main file using temporary
    /// memory proportional to the resident WAL, then caches just the count.
    /// Older files with noncanonical row order use a full membership scan.
    ///
    /// # Errors
    ///
    /// Propagates malformed main-file records or undecodable document IDs.
    pub fn live_doc_count(&self) -> SearchResult<usize> {
        if let Some(owner) = self.fast_admitted_owner() {
            return Ok(owner.live_count());
        }
        if let Some(count) = self.live_doc_count.get() {
            return Ok(*count);
        }
        let index = self.fast_tier();
        let wal_ids: std::collections::HashSet<&str> =
            index.wal_records().map(|(id, _)| id).collect();
        let mut count = wal_ids.len();
        let mut previous = None;
        for physical in 0..index.record_count() {
            let row = index.record_at(physical)?;
            if crate::is_tombstoned_flags(row.flags) {
                continue;
            }
            let id = index.doc_id_at(physical)?;
            // The legacy reader admits the layout without certifying stored hashes.
            let key = (crate::fnv1a_hash(id.as_bytes()), id);
            if previous.is_some_and(|prior| key < prior) {
                // An older writer may order colliding hashes differently.
                // The full-ID inventory does not depend on physical order.
                count = index.live_doc_ids()?.len();
                break;
            }
            if previous != Some(key) && !wal_ids.contains(id) {
                count += 1;
            }
            previous = Some(key);
        }
        Ok(*self.live_doc_count.get_or_init(|| count))
    }

    /// Upper bound on physical fast-tier candidates in this retained index.
    ///
    /// Includes main-file rows (including tombstones and duplicate public IDs)
    /// and resident WAL rows. This bounds retrieval widening before public-ID
    /// resolution; it is not a live-document count or a coverage witness. It
    /// reads the retained source's metadata without reopening any pathname.
    #[must_use]
    pub fn fast_candidate_upper_bound(&self) -> usize {
        let index = self.fast_tier();
        index
            .record_count()
            .saturating_add(index.wal_record_count())
    }

    /// Quality-tier counterpart of [`Self::fast_candidate_upper_bound`].
    ///
    /// `None` means the retained index has no quality tier. Reading this bound
    /// does not activate a query or weaken its producer/owner admission.
    #[must_use]
    pub fn quality_candidate_upper_bound(&self) -> Option<usize> {
        self.quality_tier().map(|index| {
            index
                .record_count()
                .saturating_add(index.wal_record_count())
        })
    }

    /// Whether the retained fast tier contains main-file rows or active WAL rows.
    ///
    /// Tombstoned main-file rows still count. This is a conservative content
    /// observation from the retained object, not a live-document count or a
    /// fresh pathname inspection. A tier is an empty bootstrap seed only when
    /// both its main file and its admitted WAL contain no records.
    #[must_use]
    pub fn fast_retains_content(&self) -> bool {
        let index = self.fast_tier();
        index.record_count() != 0 || index.wal_record_count() != 0
    }

    /// Quality-tier counterpart of [`Self::fast_retains_content`].
    ///
    /// `None` means that no quality tier is loaded; `Some(false)` means that
    /// the loaded quality tier retains neither main-file nor active WAL rows.
    #[must_use]
    pub fn quality_retains_content(&self) -> Option<bool> {
        self.quality_tier()
            .map(|index| index.record_count() != 0 || index.wal_record_count() != 0)
    }

    /// Dimension of the retained fast-tier vectors.
    #[must_use]
    pub fn fast_dimension(&self) -> usize {
        self.fast_tier().dimension()
    }

    /// Dimension of the retained quality-tier vectors, when loaded.
    ///
    /// Each tier has its own embedding space; this need not match
    /// [`Self::fast_dimension`].
    #[must_use]
    pub fn quality_dimension(&self) -> Option<usize> {
        self.quality_tier().map(VectorIndex::dimension)
    }

    /// Embedder identity recorded in the fast-tier index header.
    #[must_use]
    pub fn fast_embedder_id(&self) -> &str {
        self.fast_tier().embedder_id()
    }

    /// Embedder revision recorded in the fast-tier index header.
    #[must_use]
    pub fn fast_embedder_revision(&self) -> &str {
        self.fast_tier().embedder_revision()
    }

    /// Embedder identity recorded in the quality-tier index header, when loaded.
    #[must_use]
    pub fn quality_embedder_id(&self) -> Option<&str> {
        self.quality_tier().map(VectorIndex::embedder_id)
    }

    /// Embedder revision recorded in the quality-tier index header, when loaded.
    #[must_use]
    pub fn quality_embedder_revision(&self) -> Option<&str> {
        self.quality_tier().map(VectorIndex::embedder_revision)
    }

    /// Lowercase hex SHA-256 fingerprint of the fast tier's embedding space,
    /// when known (bd-9xuj T2-C2).
    ///
    /// This is the index-side join key for
    /// [`frankensearch_core::BoundQueryEmbedding::verify_space_identity`]:
    /// a bound query embedding is admissible against the fast tier exactly
    /// when its space fingerprint equals this value (necessary, never
    /// sufficient for a foreign producer — bundle-holding seams must apply
    /// [`frankensearch_core::BoundQueryEmbedding::verify_producer_conformance`]).
    ///
    /// `Some` when the tier's artifact carries a validated FSVI v2 identity
    /// header, or when this instance was returned by a
    /// [`TwoTierIndexBuilder`] whose caller declared the producing identity
    /// ([`TwoTierIndexBuilder::set_fast_identity`]). `None` is the typed
    /// legacy-unidentified state: v1 artifacts persist no space identity, so
    /// a reopen from disk of a v1-built index returns `None` and must be
    /// routed as `LegacyUnidentified` reindex — never admitted on the
    /// id/revision strings or dimension equality.
    #[must_use]
    pub fn fast_space_fingerprint_hex(&self) -> Option<&str> {
        self.fast_space_fingerprint_hex.as_deref()
    }

    /// Quality-tier counterpart of [`Self::fast_space_fingerprint_hex`].
    ///
    /// `None` both when no quality index is loaded and when the loaded one
    /// carries no identity; either way there is no quality-tier space to
    /// verify a query embedding against.
    #[must_use]
    pub fn quality_space_fingerprint_hex(&self) -> Option<&str> {
        self.quality_space_fingerprint_hex.as_deref()
    }

    /// Complete identity bundle of the embedder that produced the fast
    /// tier's vectors, when this instance was returned by a builder that
    /// declared it (bd-9xuj T2-C2; see
    /// [`TwoTierIndexBuilder::set_fast_identity`]).
    ///
    /// This is the `expected` side for
    /// [`frankensearch_core::BoundQueryEmbedding::verify_producer_conformance`].
    /// Its storage component describes the producing embedder's output
    /// contract, not this index's persisted encoding. Process-local for v1
    /// artifacts: a reopen from disk has no bundle and returns `None`.
    #[must_use]
    pub const fn fast_declared_identity(&self) -> Option<&EmbeddingIdentityBundleV1> {
        self.fast_declared_identity.as_ref()
    }

    /// Quality-tier counterpart of [`Self::fast_declared_identity`].
    #[must_use]
    pub const fn quality_declared_identity(&self) -> Option<&EmbeddingIdentityBundleV1> {
        self.quality_declared_identity.as_ref()
    }

    /// Whether the fast tier's identity is FSVI-v2-HEADER-attested rather
    /// than builder-time declared (bd-9xuj T2-C4-write, admission guards
    /// 2+8).
    ///
    /// The attested bit derives from WHERE the identity came from, not from
    /// stored state that could drift: a tier's `VectorIndex` carries
    /// `identity_v2()` metadata exactly when its bytes were parsed as a
    /// validated FSVI v2 header inside exact admission
    /// ([`Self::open_admitted_v2_with_paths`] →
    /// [`VectorIndex::open_admitted_v2`]; plain [`VectorIndex::open`] is
    /// strictly v1 and can never produce it). A builder-declared identity
    /// ([`TwoTierIndexBuilder::set_fast_identity`]) populates
    /// [`Self::fast_declared_identity`] and the space fingerprint, but never
    /// this bit: a declaration is a claim by the constructing process, an
    /// attestation is read out of the artifact's own bytes. Attested-only
    /// admission seams (the refresh identity-bound merge) must join against
    /// attested identity exclusively and route declared-only or v1 tiers to
    /// the typed legacy refusal.
    #[must_use]
    pub fn fast_identity_is_attested(&self) -> bool {
        self.fast_tier().identity_v2().is_some()
    }

    /// Quality-tier counterpart of [`Self::fast_identity_is_attested`].
    ///
    /// `false` both when no quality index is loaded and when the loaded one
    /// carries no validated v2 identity header.
    #[must_use]
    pub fn quality_identity_is_attested(&self) -> bool {
        self.quality_tier()
            .is_some_and(|index| index.identity_v2().is_some())
    }

    /// Space fingerprint of the tier a semantic vector was served from, when
    /// known (bd-9xuj T2-C2). The typed join between
    /// [`Self::semantic_vector_with_tier_for_doc_id`]'s provenance and the
    /// per-tier space accessors.
    #[must_use]
    pub fn space_fingerprint_hex_for_tier(&self, tier: SemanticVectorTier) -> Option<&str> {
        match tier {
            SemanticVectorTier::Fast => self.fast_space_fingerprint_hex(),
            SemanticVectorTier::Quality => self.quality_space_fingerprint_hex(),
        }
    }

    /// Filesystem path of the loaded fast-tier index artifact.
    ///
    /// For admitted v2 tiers this is the original absolute opener path,
    /// retained as provenance. Queries continue to use the sealed byte owner
    /// if that pathname is later moved or replaced.
    #[must_use]
    pub fn fast_index_path(&self) -> &Path {
        self.fast_source.artifact_path()
    }

    /// Filesystem path of the loaded quality-tier index artifact, when loaded.
    #[must_use]
    pub fn quality_index_path(&self) -> Option<&Path> {
        self.quality_source.as_ref().map(TierSource::artifact_path)
    }

    /// Iterate over all document IDs in fast-tier order.
    pub fn iter_doc_ids(&self) -> impl Iterator<Item = SearchResult<String>> + '_ {
        (0..self.doc_count()).map(|i| self.fast_tier().doc_id_at(i).map(ToOwned::to_owned))
    }

    /// Document ID at a given fast-tier index position.
    ///
    /// # Errors
    ///
    /// Returns `SearchError` if the index is out of bounds or reading fails.
    pub fn doc_id_at(&self, index: usize) -> SearchResult<&str> {
        self.fast_tier().doc_id_at(index)
    }

    /// Fast-tier index position for a given document id.
    ///
    /// # Errors
    ///
    /// Returns `SearchError` if index reading fails.
    pub fn fast_index_for_doc_id(&self, doc_id: &str) -> SearchResult<Option<usize>> {
        self.fast_tier().find_index_by_doc_id(doc_id)
    }

    /// Usable fast-tier vector for the given document id.
    ///
    /// # Errors
    ///
    /// Returns `SearchError` if index access fails.
    pub fn fast_vector_for_doc_id(&self, doc_id: &str) -> SearchResult<Option<Vec<f32>>> {
        let hash = crate::fnv1a_hash(doc_id.as_bytes());
        for entry in self.fast_tier().wal_entries.iter().rev() {
            if entry.doc_id_hash == hash && entry.doc_id == doc_id {
                let usable = crate::vector_signal_usable(&entry.embedding);
                return Ok(usable.then(|| entry.embedding.clone()));
            }
        }

        usable_main_row_for_doc_id(self.fast_tier(), doc_id, None)?
            .map(|index| self.fast_tier().vector_at_f32(index))
            .transpose()
    }

    /// Usable quality-tier vector for the given document id.
    ///
    /// # Errors
    ///
    /// Returns `SearchError` if index access fails.
    pub fn quality_vector_for_doc_id(&self, doc_id: &str) -> SearchResult<Option<Vec<f32>>> {
        self.quality_vector_for_doc_id_with_alignment(doc_id, true)
    }

    /// Look up a usable quality vector without reading fast-tier metadata or
    /// consulting cross-tier row alignment. Direct quality-only ranking uses
    /// this lookup because its request has not admitted the fast tier.
    ///
    /// # Errors
    ///
    /// Returns `SearchError` if quality-index access fails.
    pub fn quality_vector_for_doc_id_direct(&self, doc_id: &str) -> SearchResult<Option<Vec<f32>>> {
        self.quality_vector_for_doc_id_with_alignment(doc_id, false)
    }

    fn quality_vector_for_doc_id_with_alignment(
        &self,
        doc_id: &str,
        use_fast_alignment: bool,
    ) -> SearchResult<Option<Vec<f32>>> {
        let Some(quality_index) = self.quality_tier() else {
            return Ok(None);
        };

        let hash = crate::fnv1a_hash(doc_id.as_bytes());
        for entry in quality_index.wal_entries.iter().rev() {
            if entry.doc_id_hash == hash && entry.doc_id == doc_id {
                let usable = crate::vector_signal_usable(&entry.embedding);
                return Ok(usable.then(|| entry.embedding.clone()));
            }
        }

        let mapped = if use_fast_alignment {
            self.fast_tier()
                .find_index_by_doc_id(doc_id)?
                .and_then(|fast_index| self.quality_index_for_fast_index(fast_index))
                .filter(|&row| !quality_index.is_deleted(row))
        } else {
            None
        };
        usable_main_row_for_doc_id(quality_index, doc_id, mapped)?
            .map(|index| quality_index.vector_at_f32(index))
            .transpose()
    }

    /// Semantic vector for the given document id, preferring quality tier.
    ///
    /// Falls back to the fast-tier vector when the quality tier is unavailable
    /// or missing for this document.
    ///
    /// The fallback is SILENT here: the returned vector may live in the fast
    /// tier's embedding space rather than the quality tier's, and this
    /// signature cannot say which. Callers that must know — any caller that
    /// compares the vector against other vectors — should use
    /// [`Self::semantic_vector_with_tier_for_doc_id`], which returns the
    /// serving tier alongside the vector (bd-9xuj T2-C2).
    ///
    /// # Errors
    ///
    /// Returns `SearchError` if index access fails.
    pub fn semantic_vector_for_doc_id(&self, doc_id: &str) -> SearchResult<Option<Vec<f32>>> {
        Ok(self
            .semantic_vector_with_tier_for_doc_id(doc_id)?
            .map(|(_, vector)| vector))
    }

    /// Semantic vector for the given document id with typed tier provenance
    /// (bd-9xuj T2-C2).
    ///
    /// Identical lookup order and results as
    /// [`Self::semantic_vector_for_doc_id`] — quality tier first, silent
    /// fast-tier fallback — but the returned [`SemanticVectorTier`] names the
    /// tier that served the vector, so a caller can resolve which embedding
    /// space it lives in via [`Self::space_fingerprint_hex_for_tier`] instead
    /// of comparing vectors across spaces unknowingly. Changing the fallback
    /// itself is out of scope here (C4); this accessor only makes it
    /// observable.
    ///
    /// # Errors
    ///
    /// Returns `SearchError` if index access fails.
    pub fn semantic_vector_with_tier_for_doc_id(
        &self,
        doc_id: &str,
    ) -> SearchResult<Option<(SemanticVectorTier, Vec<f32>)>> {
        if let Some(quality) = self.quality_vector_for_doc_id(doc_id)? {
            return Ok(Some((SemanticVectorTier::Quality, quality)));
        }
        Ok(self
            .fast_vector_for_doc_id(doc_id)?
            .map(|vector| (SemanticVectorTier::Fast, vector)))
    }

    /// Whether the fast-tier document at `index` has a quality-tier vector.
    #[must_use]
    pub fn has_quality_for_index(&self, index: usize) -> bool {
        if index >= self.doc_count() {
            return false;
        }
        match &self.quality_alignment {
            QualityAlignment::None => false,

            QualityAlignment::Aligned => true,

            QualityAlignment::Mapping(map) => map.get(index).copied().flatten().is_some(),
        }
    }

    /// Accessor for the configuration used to open this index.
    #[must_use]
    pub const fn config(&self) -> &TwoTierConfig {
        &self.config
    }

    fn quality_index_for_fast_index(&self, fast_idx: usize) -> Option<usize> {
        match &self.quality_alignment {
            QualityAlignment::None => None,
            QualityAlignment::Aligned => Some(fast_idx),
            QualityAlignment::Mapping(map) => map.get(fast_idx).copied().flatten(),
        }
    }
}

/// Find a usable main-slab row without changing an already-usable alignment or
/// first-match lookup. Callers must resolve WAL authority before using this:
/// an unusable WAL replacement still shadows every main copy of its document.
/// `preferred` is an already-aligned, live row for `doc_id` when available.
fn usable_main_row_for_doc_id(
    index: &VectorIndex,
    doc_id: &str,
    preferred: Option<usize>,
) -> SearchResult<Option<usize>> {
    usable_main_row_for_doc_id_controlled(index, doc_id, preferred, UncancelledScan)
}

fn usable_main_row_for_doc_id_controlled(
    index: &VectorIndex,
    doc_id: &str,
    preferred: Option<usize>,
    cancel: impl ScanCancellation,
) -> SearchResult<Option<usize>> {
    cancel.checkpoint()?;
    if let Some(row) = preferred
        && index.vector_has_signal(row)?
    {
        return Ok(Some(row));
    }

    // Preserve a usable aligned row above; otherwise select the first live,
    // usable copy with this exact ID. An ordered directory can bound the
    // candidates by hash. A legacy directory may need a scan.
    let hash = crate::fnv1a_hash(doc_id.as_bytes());
    let rows = index.hash_candidate_rows(hash, cancel)?;
    let first = rows.start;
    for candidate in rows {
        cancel.checkpoint_at(candidate - first)?;
        let entry = index.record_at(candidate)?;
        if Some(candidate) != preferred
            && entry.doc_id_hash == hash
            && !crate::is_tombstoned_flags(entry.flags)
            && index.doc_id_at(candidate)? == doc_id
            && index.vector_has_signal(candidate)?
        {
            cancel.checkpoint()?;
            return Ok(Some(candidate));
        }
    }
    cancel.checkpoint()?;
    Ok(None)
}

/// Tier that served a semantic vector
/// ([`TwoTierIndex::semantic_vector_with_tier_for_doc_id`]; bd-9xuj T2-C2).
///
/// The tier is the typed handle to the embedding space the vector lives in:
/// resolve it via [`TwoTierIndex::space_fingerprint_hex_for_tier`]. Vectors
/// from different tiers are NOT comparable — the silent quality→fast fallback
/// is exactly the seam this type makes observable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SemanticVectorTier {
    /// Served from the quality tier (its embedding space is the quality
    /// tier's).
    Quality,
    /// Served from the fast tier: either no quality index is loaded or the
    /// quality tier has no vector for this document.
    Fast,
}

/// Builder for writing fast and optional quality FSVI indices.
#[derive(Debug)]
pub struct TwoTierIndexBuilder {
    dir: PathBuf,
    config: TwoTierConfig,
    fast_embedder_id: String,
    quality_embedder_id: String,
    fast_embedder_revision: String,
    quality_embedder_revision: String,
    fast_identity: Option<EmbeddingIdentityBundleV1>,
    quality_identity: Option<EmbeddingIdentityBundleV1>,
    fast_dimension: Option<usize>,
    quality_dimension: Option<usize>,
    fast_records: Vec<(String, Vec<f32>)>,
    quality_records: Vec<(String, Vec<f32>)>,
    fast_ids: std::collections::HashSet<String>,
    quality_ids: std::collections::HashSet<String>,
}

impl TwoTierIndexBuilder {
    fn new(dir: PathBuf, config: TwoTierConfig) -> Self {
        Self {
            dir,
            config,
            fast_embedder_id: "fast-tier".to_owned(),
            quality_embedder_id: "quality-tier".to_owned(),
            fast_embedder_revision: String::new(),
            quality_embedder_revision: String::new(),
            fast_identity: None,
            quality_identity: None,
            fast_dimension: None,
            quality_dimension: None,
            fast_records: Vec::new(),
            quality_records: Vec::new(),
            fast_ids: std::collections::HashSet::new(),
            quality_ids: std::collections::HashSet::new(),
        }
    }

    /// Override the embedder id written to the fast-tier index header.
    pub fn set_fast_embedder_id(&mut self, embedder_id: impl Into<String>) -> &mut Self {
        self.fast_embedder_id = embedder_id.into();
        self
    }

    /// Override the embedder id written to the quality-tier index header.
    pub fn set_quality_embedder_id(&mut self, embedder_id: impl Into<String>) -> &mut Self {
        self.quality_embedder_id = embedder_id.into();
        self
    }

    /// Declare the complete identity of the embedder producing the fast
    /// tier's vectors (bd-9xuj T2-C2).
    ///
    /// The bundle is validated before it is accepted — a bound identity is a
    /// claim every downstream verifier trusts — and [`Self::finish`]
    /// additionally rejects it when its space dimension does not describe the
    /// vectors actually written. On success:
    ///
    /// - the v1 header's revision string stores the complete bundle fingerprint,
    ///   so reopening can reject another producer of the same model revision;
    /// - the finished [`TwoTierIndex`] retains the bundle
    ///   ([`TwoTierIndex::fast_declared_identity`]) and exposes the space
    ///   join key ([`TwoTierIndex::fast_space_fingerprint_hex`]).
    ///
    /// The operational id string ([`Self::set_fast_embedder_id`]) is left
    /// untouched: id strings are diagnostics, and this typed bundle — never
    /// a string — is the compatibility authority. Retention is process-local
    /// for the v1 artifacts this builder writes: a later reopen can compare
    /// the fingerprint but still retains no admitted v2 owner or typed bundle.
    ///
    /// # Errors
    ///
    /// Returns [`SearchError::InvalidConfig`] when the bundle fails its own
    /// validation.
    pub fn set_fast_identity(
        &mut self,
        identity: &EmbeddingIdentityBundleV1,
    ) -> SearchResult<&mut Self> {
        identity.validate()?;
        self.fast_embedder_revision = identity.fingerprint();
        self.fast_identity = Some(identity.clone());
        Ok(self)
    }

    /// Quality-tier counterpart of [`Self::set_fast_identity`].
    ///
    /// # Errors
    ///
    /// Returns [`SearchError::InvalidConfig`] when the bundle fails its own
    /// validation.
    pub fn set_quality_identity(
        &mut self,
        identity: &EmbeddingIdentityBundleV1,
    ) -> SearchResult<&mut Self> {
        identity.validate()?;
        self.quality_embedder_revision = identity.fingerprint();
        self.quality_identity = Some(identity.clone());
        Ok(self)
    }

    /// Add a fast-tier vector record.
    ///
    /// # Errors
    ///
    /// Returns `SearchError::DimensionMismatch` if this record dimension differs
    /// from previously added fast-tier vectors, or `SearchError::InvalidConfig`
    /// for invalid or duplicate identifiers or vectors unusable in F16.
    pub fn add_fast_record(
        &mut self,
        doc_id: impl Into<String>,
        embedding: &[f32],
    ) -> SearchResult<()> {
        let doc_id = doc_id.into();
        validate_record_admission(
            &doc_id,
            embedding,
            self.fast_dimension,
            &self.fast_ids,
            "fast",
        )?;
        self.push_fast_record(doc_id, embedding.to_vec());
        Ok(())
    }

    /// Bench-only comparator that adds an already-owned fast-tier vector record.
    ///
    /// # Errors
    ///
    /// Returns `SearchError::DimensionMismatch` if this record dimension differs
    /// from previously added fast-tier vectors.
    #[cfg(feature = "bench-internals")]
    #[doc(hidden)]
    pub fn add_fast_record_owned_for_benchmark(
        &mut self,
        doc_id: impl Into<String>,
        embedding: Vec<f32>,
    ) -> SearchResult<()> {
        let doc_id = doc_id.into();
        validate_record_admission(
            &doc_id,
            &embedding,
            self.fast_dimension,
            &self.fast_ids,
            "fast",
        )?;
        self.push_fast_record(doc_id, embedding);
        Ok(())
    }

    /// Add a quality-tier vector record.
    ///
    /// # Errors
    ///
    /// Returns `SearchError::DimensionMismatch` if this record dimension differs
    /// from previously added quality-tier vectors, or `SearchError::InvalidConfig`
    /// for invalid or duplicate identifiers or vectors unusable in F16.
    pub fn add_quality_record(
        &mut self,
        doc_id: impl Into<String>,
        embedding: &[f32],
    ) -> SearchResult<()> {
        let doc_id = doc_id.into();
        validate_record_admission(
            &doc_id,
            embedding,
            self.quality_dimension,
            &self.quality_ids,
            "quality",
        )?;
        self.push_quality_record(doc_id, embedding.to_vec());
        Ok(())
    }

    /// Add a fast record and optionally a matching quality record.
    ///
    /// Both tiers are admitted before either buffer changes. A rejected pair
    /// leaves its document identifier available for a corrected retry.
    ///
    /// # Errors
    ///
    /// Returns `SearchError::DimensionMismatch` if either tier dimension is
    /// inconsistent, or `SearchError::InvalidConfig` for an invalid or duplicate identifier
    /// or a vector unusable before or after F16 encoding in either supplied tier.
    /// Every returned error leaves both tiers unchanged.
    pub fn add_record(
        &mut self,
        doc_id: impl Into<String>,
        fast_embedding: &[f32],
        quality_embedding: Option<&[f32]>,
    ) -> SearchResult<()> {
        let doc_id = doc_id.into();
        validate_record_admission(
            &doc_id,
            fast_embedding,
            self.fast_dimension,
            &self.fast_ids,
            "fast",
        )?;
        if let Some(quality_embedding) = quality_embedding {
            validate_record_admission(
                &doc_id,
                quality_embedding,
                self.quality_dimension,
                &self.quality_ids,
                "quality",
            )?;
        }
        self.push_fast_record(doc_id.clone(), fast_embedding.to_vec());
        if let Some(quality_embedding) = quality_embedding {
            self.push_quality_record(doc_id, quality_embedding.to_vec());
        }
        Ok(())
    }

    fn push_fast_record(&mut self, doc_id: String, embedding: Vec<f32>) {
        self.fast_dimension = Some(embedding.len());
        self.fast_ids.insert(doc_id.clone());
        self.fast_records.push((doc_id, embedding));
    }

    fn push_quality_record(&mut self, doc_id: String, embedding: Vec<f32>) {
        self.quality_dimension = Some(embedding.len());
        self.quality_ids.insert(doc_id.clone());
        self.quality_records.push((doc_id, embedding));
    }

    /// Write all buffered records and open the resulting `TwoTierIndex`.
    ///
    /// When a producing identity was declared
    /// ([`Self::set_fast_identity`] / [`Self::set_quality_identity`]), it is
    /// checked against the vectors actually written (its space dimension
    /// must equal the tier dimension — an index must never carry an identity
    /// that does not describe its vectors), written into the tier header's
    /// id/revision strings as far as the v1 format can carry it, and
    /// retained on the returned [`TwoTierIndex`] so consumers can verify
    /// per-tier space identity (bd-9xuj T2-C2). A declared quality identity
    /// is attached only when this build wrote a quality tier: it must never
    /// describe a stale quality artifact discovered on disk.
    ///
    /// # Errors
    ///
    /// Returns `SearchError::InvalidConfig` if no fast-tier records were
    /// added or a declared identity does not describe the written vectors,
    /// and propagates writer/open errors from `VectorIndex`.
    /// Both tiers are fully prepared before either is published, so record,
    /// header or staging-I/O failures preserve the existing generation. The
    /// final two-file installation is still sequential; its shared publication
    /// nonce differs from both incumbent tiers, including a fallback fast
    /// artifact, so an interruption cannot admit stale quality vectors.
    /// Competing builders for the same directory are refused before reading
    /// the incumbent generation. The winning builder retains its publication
    /// guard until it has reopened the exact set of tiers it wrote.
    pub fn finish(self) -> SearchResult<TwoTierIndex> {
        let fast_dimension = self
            .fast_dimension
            .ok_or_else(|| SearchError::InvalidConfig {
                field: "fast_records".to_owned(),
                value: "0".to_owned(),
                reason: "at least one fast-tier record is required".to_owned(),
            })?;
        if let Some(identity) = &self.fast_identity {
            ensure_identity_describes_tier(identity, fast_dimension, "fast_identity")?;
        }
        if let (Some(identity), Some(quality_dimension)) =
            (&self.quality_identity, self.quality_dimension)
        {
            ensure_identity_describes_tier(identity, quality_dimension, "quality_identity")?;
        }

        // Build each tier at a staging path and route through
        // install_replacement with a carried-forward generation: publishing
        // over a live directory with a plain in-place build left the
        // destination's WAL sidecar adoptable by the fresh generation
        // (bd-zhjv8 finding 1 — acknowledged appends from the superseded
        // generation resurrected inside the rebuild). Both tiers carry ONE
        // publication nonce distinct from both incumbent tiers, so a crash
        // between the two installs is detectable at open time
        // (bd-miio8).
        let fast_path = self.dir.join(VECTOR_INDEX_FAST_FILENAME);
        // `create(path, id, dim)` is `create_with_revision(path, id, "", dim,
        // F16)`, so the written bytes are identical to the former `create`
        // call for builders that declared no identity (empty default
        // revision). Each tier is written at a sibling staging path and
        // installed over the canonical name through `StagedTier::install`, which
        // carries the successor compaction generation and the shared
        // publication nonce so `install_replacement`'s generation authority
        // atomically invalidates any surviving destination sidecar
        // (bd-zhjv8, bd-miio8; supersedes the r3 retire-before-publish
        // ordering — see `stage_tier`).
        // The incumbent fast authority may still use the fallback name.
        // Advancing only the dedicated destination would reset its nonce and
        // could admit quality vectors from the old corpus after migration.
        // Per-file installation locks cannot protect the interval between
        // choosing the pair's nonce and staging or installing the second tier.
        // Two builders observing the same incumbent could otherwise stamp
        // unrelated vectors with the same nonce. Use a separate pair guard
        // so each install can still acquire its own per-file guard.
        let _publication = crate::FsviPublicationGuard::acquire(&self.dir.join("vector.pair"))?;
        let incumbent_fast_nonce = match resolve_fast_path(&self.dir) {
            Ok(path) => VectorIndex::peek_publication_nonce(&path)?,
            Err(SearchError::IndexCandidatesNotFound { .. }) => 0,
            Err(error) => return Err(error),
        };
        let quality_path = self.dir.join(VECTOR_INDEX_QUALITY_FILENAME);
        let incumbent_quality_nonce = if artifact_present("quality_index", &quality_path)? {
            Some(VectorIndex::peek_publication_nonce(&quality_path)?)
        } else {
            None
        };
        let mut publication_nonce = crate::next_publication_nonce(incumbent_fast_nonce);
        // A retained quality artifact can outlive many fast-only rebuilds.
        // Exclude its nonce even across wrap and previously split pairs. This
        // also applies when replacing BOTH tiers: a crash after fast install
        // must never make the still-incumbent quality tier look current.
        if incumbent_quality_nonce == Some(publication_nonce) {
            publication_nonce = crate::next_publication_nonce(publication_nonce);
        }
        #[cfg(test)]
        if let Some(contender) = tests::AFTER_PAIR_NONCE.take() {
            contender();
        }
        let staged_fast = stage_tier(
            &fast_path,
            &self.fast_embedder_id,
            &self.fast_embedder_revision,
            fast_dimension,
            publication_nonce,
            &self.fast_records,
        )?;

        let staged_quality = if let Some(quality_dimension) = self.quality_dimension {
            Some(stage_tier(
                &quality_path,
                &self.quality_embedder_id,
                &self.quality_embedder_revision,
                quality_dimension,
                publication_nonce,
                &self.quality_records,
            )?)
        } else {
            None
        };

        // No canonical artifact changes until every selected tier has passed
        // its real writer's validation and durable staging. In particular, a
        // malformed quality vector cannot leave a newly installed fast tier
        // paired with the previous generation's quality file.
        staged_fast.install()?;
        let mut index = if let Some(staged_quality) = staged_quality {
            staged_quality.install()?;
            let paths = TwoTierIndexPaths::new(fast_path).with_quality_index(quality_path);
            #[cfg(feature = "ann")]
            let paths = paths.with_fast_ann(self.dir.join(VECTOR_ANN_FAST_FILENAME));
            TwoTierIndex::open_with_paths(&paths, self.config)?
        } else {
            // Discovery still reserves a stale quality artifact for path-alias
            // checks, while the distinct nonce excludes its vectors.
            TwoTierIndex::open(&self.dir, self.config)?
        };

        // Retain the declared producing identities on the opened index
        // (bd-9xuj T2-C2). This is retention of a validated declaration by
        // the process that produced every vector it wrote — the same class
        // as `InMemoryVectorIndex::from_vectors_with_identity` — not
        // fabrication: an artifact-header identity, were one ever present,
        // wins, and a reopen from disk of these v1 artifacts stays typed
        // legacy-unidentified. The quality identity is dropped unless THIS
        // build wrote the quality tier, so it can never describe a stale
        // quality artifact `open` discovered on disk.
        if let Some(identity) = self.fast_identity {
            if index.fast_space_fingerprint_hex.is_none() {
                index.fast_space_fingerprint_hex = Some(identity.space.fingerprint());
            }
            index.fast_declared_identity = Some(identity);
        }
        if let Some(identity) = self.quality_identity
            && self.quality_dimension.is_some()
            && index.quality_source.is_some()
        {
            if index.quality_space_fingerprint_hex.is_none() {
                index.quality_space_fingerprint_hex = Some(identity.space.fingerprint());
            }
            index.quality_declared_identity = Some(identity);
        }
        Ok(index)
    }
}

fn validate_record_admission(
    doc_id: &str,
    embedding: &[f32],
    expected_dimension: Option<usize>,
    doc_ids: &std::collections::HashSet<String>,
    tier: &str,
) -> SearchResult<()> {
    let dimension = embedding.len();
    if let Some(expected) = expected_dimension
        && expected != dimension
    {
        return Err(SearchError::DimensionMismatch {
            expected,
            found: dimension,
        });
    }
    if doc_ids.contains(doc_id) {
        return Err(SearchError::InvalidConfig {
            field: "doc_id".to_owned(),
            value: doc_id.to_owned(),
            reason: format!("duplicate doc_id in {tier} tier; each document must have a unique id"),
        });
    }
    // Validate before a row can reserve its ID or establish a tier's dimension.
    crate::validate_stored_embedding(embedding, Quantization::F16)?;
    crate::validate_record_id(doc_id)
}

/// A completely written tier whose unique temporary name is owned until
/// installation. Dropping it can remove only that staging file, never a
/// canonical index or its WAL, including after a rename followed by an error.
#[derive(Debug)]
struct StagedTier {
    canonical_path: PathBuf,
    staging_path: tempfile::TempPath,
}

impl StagedTier {
    fn install(self) -> SearchResult<()> {
        VectorIndex::install_replacement(&self.canonical_path, &self.staging_path).map(drop)
    }
}

/// Prepare one tier with the generation discipline required by
/// [`VectorIndex::install_replacement`] and the shared cross-tier publication
/// nonce (bd-zhjv8, bd-miio8). Preparation never replaces the canonical file.
///
/// Protocol:
/// 1. Reserve a unique sibling staging file and retain its cleanup ownership.
/// 2. FULLY write the replacement there, never at the canonical name, carrying
///    `next_generation(destination)` and the caller's publication nonce.
/// 3. After all tiers are prepared, [`VectorIndex::install_replacement`] validates
///    and atomically renames it over the canonical main. The generation
///    byte is the authority: the rename installs the new data AND
///    invalidates any surviving destination WAL (whose records bind to the
///    superseded generation), so sidecar retirement happens safely AFTER
///    publication.
///
/// This deliberately supersedes the bd-9xuj C4-write r3
/// retire-before-publish ordering (`write_tier_with_durable_wal_retirement`,
/// audits #8366/#8367): durably retiring the sidecar BEFORE the rename
/// opens a crash window in which the SURVIVING old generation loses its
/// acknowledged appends — the two-resource-commit finding that closed
/// bd-zhjv8 (authority, not ordering). Preparation failures clean up their
/// owned staging files and preserve every canonical artifact. Installation
/// failures can follow a successful rename; shared nonces still detect a
/// split pair. A crash may leave a hidden staging file that no index opener
/// resolves.
fn stage_tier(
    canonical_path: &Path,
    embedder_id: &str,
    embedder_revision: &str,
    dimension: usize,
    publication_nonce: u16,
    records: &[(String, Vec<f32>)],
) -> SearchResult<StagedTier> {
    let generation = if canonical_path.exists() {
        crate::next_generation(VectorIndex::peek_compaction_gen(canonical_path)?)
    } else {
        1
    };
    let parent = canonical_path
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let staging_path = tempfile::Builder::new()
        .prefix(".tmp-fsvi-tier-")
        .tempfile_in(parent)?
        .into_temp_path();
    let mut writer = VectorIndex::create_with_revision(
        &staging_path,
        embedder_id,
        embedder_revision,
        dimension,
        Quantization::F16,
    )?
    .with_generation(generation)
    .with_publication_nonce(publication_nonce);
    for (doc_id, embedding) in records {
        writer.write_record(doc_id, embedding)?;
    }
    writer.finish()?;
    Ok(StagedTier {
        canonical_path: canonical_path.to_path_buf(),
        staging_path,
    })
}

/// Reject a declared producing identity whose space dimension does not
/// describe the tier's written vectors (bd-9xuj T2-C2): the identity claim is
/// checked before it is retained, never trusted on assertion alone.
fn ensure_identity_describes_tier(
    identity: &EmbeddingIdentityBundleV1,
    tier_dimension: usize,
    tier_field: &str,
) -> SearchResult<()> {
    if usize::try_from(identity.space.dimension).ok() == Some(tier_dimension) {
        return Ok(());
    }
    Err(SearchError::InvalidConfig {
        field: format!("{tier_field}.space.dimension"),
        value: identity.space.dimension.to_string(),
        reason: format!(
            "declared embedding-space dimension must equal the written tier dimension \
             ({tier_dimension}); refusing to retain an identity that does not describe \
             this tier's vectors"
        ),
    })
}

/// Admit one identity-complete FSVI v2 tier through the only legitimate v2
/// open path and hand back the SEALED OWNER, whole (bd-9xuj T2-C4-write r2).
///
/// [`VectorIndex::open_admitted_v2`] copies the artifact once into a sealed
/// byte owner, verifies the complete identity/content bindings against
/// `binding`, and rejects any WAL directory entry. The r1 revision of this
/// helper moved `validated.index` out and DROPPED the owner — discarding the
/// `ValidatedFsviBytes` capability, the complete witness, and the
/// publication state, contradicting the owner contract on
/// [`ValidatedFsviBytes`] ("no conversion into a mutable/path-opened
/// `VectorIndex`"). The r2 repair retains the owner in full; callers wrap it
/// in [`TierSource::AdmittedV2`] and borrow the validated index from inside
/// it, so the parsed v2 identity metadata (`identity_v2()` stays `Some`)
/// still marks the tier ATTESTED on the assembled [`TwoTierIndex`].
/// One tier that passed every identity join, paired with the query bound to
/// it (bd-ctzo). Holding this is the proof the join happened.
#[derive(Debug)]
pub struct ActivatedTier<'index, 'query> {
    cx: Cx,
    owner: &'index ValidatedFsviBytes,
    query: &'query BoundQueryEmbedding,
    tier: &'static str,
    native_hnsw: Option<(&'index ValidatedNativeHnsw, usize)>,
}

impl ActivatedTier<'_, '_> {
    /// Exact top-k over the retained owner's own bytes.
    /// An admitted all-zero query returns no candidates.
    ///
    /// # Errors
    ///
    /// Propagates typed row/vector decode failures from the owner and
    /// cooperative cancellation during the exact scan. Cancellation never
    /// returns a partially selected result page.
    pub fn search_top_k(&self, k: usize) -> SearchResult<Vec<VectorHit>> {
        Ok(self.search_exact_classified(k, None)?.hits)
    }

    /// Exact top-k with explicit parallelism settings over the retained owner.
    ///
    /// This bypasses all candidate generators, including native and legacy
    /// ANN and dimension truncation, while retaining the query's admission.
    /// An admitted all-zero query returns no candidates.
    ///
    /// # Errors
    /// Propagates typed row/vector decode failures from the owner and
    /// cooperative cancellation in serial or parallel exact scans.
    pub fn search_top_k_with_params(
        &self,
        k: usize,
        params: SearchParams,
    ) -> SearchResult<Vec<VectorHit>> {
        Ok(self.search_exact_classified(k, Some(params))?.hits)
    }

    /// Exact filtered top-k from this tier's admitted vector owner.
    ///
    /// Applies the request's filter during candidate selection, so a matching
    /// document remains reachable even when every unfiltered winner is excluded.
    /// An enabled native graph does not limit the filtered candidate pool.
    /// Empty results distinguish an exhausted filter from a zero query or an
    /// index with no usable vectors. Filters receive document IDs with no stored metadata.
    ///
    /// # Errors
    ///
    /// Returns a decode error or cooperative cancellation without a partial page.
    pub fn search_top_k_filtered(
        &self,
        k: usize,
        filter: &dyn SearchFilter,
        params: SearchParams,
    ) -> SearchResult<ClassifiedHits> {
        self.owner.index.search_top_k_classified_cancellable(
            &self.cx,
            self.query.vector(),
            k,
            Some(filter),
            params,
        )
    }

    fn search_exact_classified(
        &self,
        k: usize,
        params: Option<SearchParams>,
    ) -> SearchResult<ClassifiedHits> {
        let index = &self.owner.index;
        let query = self.query.vector();
        index.classify_owner_search(&self.cx, query, k, false, |limit| {
            params.map_or_else(
                || index.search_top_k_cancellable(&self.cx, query, limit, None),
                |params| {
                    index.search_top_k_with_params_cancellable(&self.cx, query, limit, None, params)
                },
            )
        })
    }

    /// Retrieve with this activation's configured backend. Exact rescoring
    /// reads the same retained allocation and uses the exact lane's scorer.
    fn search_candidates(&self, k: usize) -> SearchResult<ClassifiedHits> {
        let Some((graph, ef_search)) = self.native_hnsw else {
            return self.search_exact_classified(k, None);
        };
        self.owner
            .index
            .classify_owner_search(&self.cx, self.query.vector(), k, true, |limit| {
                self.search_native_candidates(graph, ef_search, limit)
            })
    }

    fn search_native_candidates(
        &self,
        graph: &ValidatedNativeHnsw,
        ef_search: usize,
        k: usize,
    ) -> SearchResult<Vec<VectorHit>> {
        let target = k.min(self.owner.live_count());
        if target == 0 {
            return Ok(Vec::new());
        }
        let width = target.max(ef_search).min(self.owner.record_count());
        let candidates = graph.search(&self.cx, self.query.vector(), width, Some(width))?;
        let mut hits = Vec::with_capacity(candidates.len());
        for candidate in candidates {
            tier_checkpoint(&self.cx, "search_activation.rescore")?;
            let index = candidate.physical_row();
            let row = usize::try_from(index).map_err(|_| SearchError::InvalidConfig {
                field: format!("search_activation.{}.physical_row", self.tier),
                value: index.to_string(),
                reason: "native graph row does not fit usize".to_owned(),
            })?;
            let score = self.owner.index.dot_query_at(row, self.query.vector())?;
            hits.push(VectorHit {
                index,
                score,
                doc_id: candidate.doc_id().into(),
            });
        }
        // The exact VectorIndex lane resolves equal scores by physical row,
        // whose FSVI order is doc-id hash order, not lexical doc-id order.
        hits.sort_unstable_by(|left, right| {
            left.cmp_by_score(right)
                .then_with(|| left.index.cmp(&right.index))
        });
        hits.truncate(target);
        tier_checkpoint(&self.cx, "search_activation.candidates")?;
        Ok(hits)
    }

    /// The retained owner this tier serves from.
    #[must_use]
    pub const fn owner(&self) -> &ValidatedFsviBytes {
        self.owner
    }

    /// Generation sequence witnessed by the retained owner — coverage is
    /// reconstructed from this, never from a caller-supplied scalar.
    #[must_use]
    pub const fn generation_sequence(&self) -> u64 {
        self.owner.witness().generation.sequence
    }

    /// Live document count witnessed by the retained owner.
    #[must_use]
    pub const fn live_count(&self) -> u64 {
        self.owner.witness().live_count
    }
}

/// The ranked candidates and owner witness from a single activated tier read.
///
/// Keep the window from the latest retrieval when a filter widens or replaces
/// its candidate pool. Coverage needs neither the index nor the query again.
pub struct RankedCandidateWindow {
    tier: EmbedderTierTag,
    hash_control: bool,
    generation_sequence: u64,
    live_count: u64,
    candidates: BTreeSet<DocId>,
}

impl RankedCandidateWindow {
    fn capture(
        role: EmbedderTierTag,
        tier: &ActivatedTier<'_, '_>,
        hits: &[VectorHit],
    ) -> SearchResult<Self> {
        let window = Self {
            tier: role,
            hash_control: tier.query.identity().space.kind == EmbeddingSpaceKindV1::HashControl,
            generation_sequence: tier.generation_sequence(),
            live_count: tier.live_count(),
            candidates: hits.iter().map(|hit| hit.doc_id.clone()).collect(),
        };
        tier_checkpoint(&tier.cx, "search_activation.candidate_window")?;
        Ok(window)
    }

    /// Count only distinct retained documents from this ranked window.
    #[must_use]
    pub fn into_coverage(self, retained: &[VectorHit]) -> SearchCoverageV1 {
        let witnessed = TierQueryCoverageV1::Witnessed {
            generation_sequence: self.generation_sequence,
            live_count: self.live_count,
            contributed_candidates: count_contributed_candidates(self.candidates, retained),
        };
        let absent = TierQueryCoverageV1::NotRequested;
        let (topology, fast, quality) = match self.tier {
            EmbedderTierTag::Fast => (RetrievalTopology::FastOnly, witnessed, absent),
            EmbedderTierTag::Quality => (RetrievalTopology::QualityOnly, absent, witnessed),
        };
        SearchCoverageV1::new(
            if self.hash_control {
                RetrievalTopology::HashControl
            } else {
                topology
            },
            fast,
            quality,
        )
    }
}

fn count_contributed_candidates(mut served: BTreeSet<DocId>, retained: &[VectorHit]) -> u64 {
    retained
        .iter()
        .filter(|hit| served.remove(&hit.doc_id))
        .count() as u64
}

/// A validated activation over one or both tiers (bd-ctzo).
///
/// Every method here is reachable only after
/// [`TwoTierIndex::activate_owner_backed_search`] completed all joins, which
/// is what makes "no vector read before validation" a structural property
/// rather than an assertion.
#[derive(Debug)]
pub struct ActivatedTierSearch<'index, 'query> {
    index: &'index TwoTierIndex,
    fast: Option<ActivatedTier<'index, 'query>>,
    quality: Option<ActivatedTier<'index, 'query>>,
    topology: RetrievalTopology,
}

impl<'index, 'query> ActivatedTierSearch<'index, 'query> {
    fn checkpoint(&self) -> SearchResult<()> {
        for tier in [self.fast.as_ref(), self.quality.as_ref()]
            .into_iter()
            .flatten()
        {
            tier_checkpoint(&tier.cx, "search_activation")?;
        }
        Ok(())
    }

    /// Topology the validated query bindings actually support.
    #[must_use]
    pub const fn topology(&self) -> RetrievalTopology {
        self.topology
    }

    /// The activated fast tier, when the query bound one.
    #[must_use]
    pub const fn fast(&self) -> Option<&ActivatedTier<'index, 'query>> {
        self.fast.as_ref()
    }

    /// The activated quality tier, when the query bound one.
    #[must_use]
    pub const fn quality(&self) -> Option<&ActivatedTier<'index, 'query>> {
        self.quality.as_ref()
    }

    /// Retrieve directly from the QUALITY owner with the quality-bound query.
    ///
    /// This is a first-class operation, not a rescoring of a fast-selected
    /// pool: a document absent from the fast tier's top-k is still reachable
    /// here, which is the behaviour the fast-pool-rescoring anti-pattern
    /// silently loses.
    ///
    /// # Errors
    ///
    /// Returns [`SearchError::InvalidConfig`] when no quality tier was
    /// activated, and propagates typed decode failures.
    pub fn search_quality(&self, k: usize) -> SearchResult<Vec<VectorHit>> {
        Ok(self.search_quality_classified(k)?.hits)
    }

    /// Retrieve classified candidates from the activated quality owner.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::search_quality`].
    pub fn search_quality_classified(&self, k: usize) -> SearchResult<ClassifiedHits> {
        self.search_quality_classified_with_params(k, None)
    }

    /// Retrieve classified quality candidates with optional exact-scan settings.
    /// Explicit settings bypass native candidate generation while retaining the
    /// quality query's complete admission and cooperative cancellation.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::search_quality`].
    pub fn search_quality_classified_with_params(
        &self,
        k: usize,
        params: Option<SearchParams>,
    ) -> SearchResult<ClassifiedHits> {
        self.search_tier_classified(EmbedderTierTag::Quality, k, params)
            .map(|(classified, _)| classified)
    }

    /// Retrieve directly from the FAST owner with the fast-bound query.
    ///
    /// # Errors
    ///
    /// Returns [`SearchError::InvalidConfig`] when no fast tier was
    /// activated, and propagates typed decode failures.
    pub fn search_fast(&self, k: usize) -> SearchResult<Vec<VectorHit>> {
        Ok(self.search_fast_classified(k)?.hits)
    }

    /// Retrieve classified candidates from the activated fast owner.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::search_fast`].
    pub fn search_fast_classified(&self, k: usize) -> SearchResult<ClassifiedHits> {
        self.search_fast_classified_with_params(k, None)
    }

    /// Retrieve classified fast candidates with optional exact-scan settings.
    ///
    /// Explicit settings choose the exact scan. Otherwise retrieval uses the
    /// activated backend. Record availability for the backend that served
    /// this request so coverage replay cannot introduce another observation.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::search_fast`].
    pub fn search_fast_classified_with_params(
        &self,
        k: usize,
        params: Option<SearchParams>,
    ) -> SearchResult<ClassifiedHits> {
        self.search_tier_classified(EmbedderTierTag::Fast, k, params)
            .map(|(classified, _)| classified)
    }

    /// Retrieve one tier and capture its ranked candidates for coverage after
    /// filtering. Explicit parameters select the exact scan.
    ///
    /// # Errors
    /// Returns an error if the tier was not activated, the read fails, or the
    /// request is cancelled.
    pub fn search_with_candidate_window(
        &self,
        role: EmbedderTierTag,
        k: usize,
        params: Option<SearchParams>,
    ) -> SearchResult<(ClassifiedHits, RankedCandidateWindow)> {
        let (classified, tier) = self.search_tier_classified(role, k, params)?;
        let window = RankedCandidateWindow::capture(role, tier, &classified.hits)?;
        Ok((classified, window))
    }

    /// Retrieve an exact filtered tier and capture the candidates it served.
    ///
    /// The filter is applied before selection, so an allow-listed document
    /// remains reachable outside a native graph's candidate pool. The returned
    /// window attributes coverage to this filtered retrieval without replaying
    /// an unfiltered or approximate search. Filters receive IDs without metadata.
    /// Unfiltered calls retain their configured backend through
    /// [`Self::search_with_candidate_window`].
    ///
    /// # Errors
    ///
    /// Returns an error for an unbound tier, invalid vector, failed decode, or
    /// cancellation. No partial result or coverage window is returned.
    pub fn search_filtered_with_candidate_window(
        &self,
        role: EmbedderTierTag,
        k: usize,
        filter: &dyn SearchFilter,
        params: Option<SearchParams>,
    ) -> SearchResult<(ClassifiedHits, RankedCandidateWindow)> {
        self.checkpoint()?;
        let tier = self.requested_tier(role)?;
        let classified = tier.search_top_k_filtered(k, filter, params.unwrap_or_default())?;
        if role == EmbedderTierTag::Fast {
            self.index.note_zero_signal(classified.zero_signal);
        }
        let window = RankedCandidateWindow::capture(role, tier, &classified.hits)?;
        self.checkpoint()?;
        Ok((classified, window))
    }

    /// Capture the candidates served by the bound owner's configured fast
    /// backend. Explicit parameters select exact retrieval. Otherwise a
    /// retained native graph takes priority over the regular fast backend.
    /// # Errors
    /// Returns the same errors as [`Self::search_fast`], or cancellation.
    pub fn search_configured_fast_with_candidate_window(
        &self,
        k: usize,
        params: Option<SearchParams>,
    ) -> SearchResult<(ClassifiedHits, RankedCandidateWindow)> {
        let (classified, tier) = if params.is_some() || self.index.has_native_fast_hnsw() {
            self.search_tier_classified(EmbedderTierTag::Fast, k, params)?
        } else {
            let tier = self.requested_tier(EmbedderTierTag::Fast)?;
            // Activation and configured retrieval read the same retained
            // fast source. Use the query admitted to that source.
            let classified = self.index.search_fast_classified_controlled(
                tier.query.vector(),
                k,
                None,
                &tier.cx,
            )?;
            (classified, tier)
        };
        let window = RankedCandidateWindow::capture(EmbedderTierTag::Fast, tier, &classified.hits)?;
        Ok((classified, window))
    }

    fn requested_tier(
        &self,
        role: EmbedderTierTag,
    ) -> SearchResult<&ActivatedTier<'index, 'query>> {
        let (tier, name) = match role {
            EmbedderTierTag::Fast => (self.fast.as_ref(), "fast"),
            EmbedderTierTag::Quality => (self.quality.as_ref(), "quality"),
        };
        tier.ok_or_else(|| SearchError::InvalidConfig {
            field: format!("search_activation.{name}"),
            value: format!("{:?}", self.topology),
            reason: format!("{name} retrieval requires an activated {name} tier"),
        })
    }

    fn search_tier_classified(
        &self,
        role: EmbedderTierTag,
        k: usize,
        params: Option<SearchParams>,
    ) -> SearchResult<(ClassifiedHits, &ActivatedTier<'index, 'query>)> {
        let tier = self.requested_tier(role)?;
        let classified = params.map_or_else(
            || tier.search_candidates(k),
            |params| tier.search_exact_classified(k, Some(params)),
        )?;
        if role == EmbedderTierTag::Fast {
            self.index.note_zero_signal(classified.zero_signal);
        }
        Ok((classified, tier))
    }

    /// Reconstruct this query's per-tier coverage from the retained owner
    /// witnesses and the candidates actually returned (bd-ctzo C4).
    ///
    /// `returned` is the result set the caller is about to serve. Each tier's
    /// contribution counts distinct canonical `doc_id` values — not predicted
    /// from the requested `k`, not taken from a caller-supplied scalar, and
    /// not inferred from which tiers were activated. A tier that was
    /// activated but whose documents all lost the blend contributes zero, and
    /// that zero is a measurement.
    ///
    /// A tier the query did not bind reports `NotRequested`; there is no
    /// variant that reports an absent tier as covering nothing, because
    /// "not asked" and "asked and found nothing" are different facts.
    ///
    /// # Errors
    ///
    /// Propagates typed decode failures from re-reading each activated tier's
    /// own top-`k` doc ids, which is how contribution is attributed.
    pub fn coverage(&self, returned: &[VectorHit], k: usize) -> SearchResult<SearchCoverageV1> {
        self.coverage_with_params(returned, k, None)
    }

    /// Reconstruct coverage using the exact same retrieval policy that served
    /// the candidates. An explicit scan override must not replay a native
    /// graph and misattribute candidates that only the exact scan returned.
    /// This replays the activated native or exact policy. For the configured
    /// fast backend use the window from
    /// [`Self::search_configured_fast_with_candidate_window`], which retains
    /// the candidates served by that backend.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::coverage`].
    pub fn coverage_with_params(
        &self,
        returned: &[VectorHit],
        k: usize,
        params: Option<SearchParams>,
    ) -> SearchResult<SearchCoverageV1> {
        self.checkpoint()?;
        let fast = Self::tier_coverage(self.fast.as_ref(), returned, k, params)?;
        let quality = Self::tier_coverage(self.quality.as_ref(), returned, k, params)?;
        self.checkpoint()?;
        Ok(SearchCoverageV1::new(self.topology, fast, quality))
    }

    /// Coverage for one tier: the owner's own witness plus a counted
    /// contribution.
    fn tier_coverage(
        tier: Option<&ActivatedTier<'index, 'query>>,
        returned: &[VectorHit],
        k: usize,
        params: Option<SearchParams>,
    ) -> SearchResult<TierQueryCoverageV1> {
        let Some(tier) = tier else {
            return Ok(TierQueryCoverageV1::NotRequested);
        };
        let served = params
            .map_or_else(
                || tier.search_candidates(k),
                |params| tier.search_exact_classified(k, Some(params)),
            )?
            .hits
            .into_iter()
            .map(|hit| hit.doc_id)
            .collect();
        Ok(Self::coverage_from_candidates(Some(tier), served, returned))
    }

    fn coverage_from_candidates(
        tier: Option<&ActivatedTier<'index, 'query>>,
        served: BTreeSet<DocId>,
        returned: &[VectorHit],
    ) -> TierQueryCoverageV1 {
        let Some(tier) = tier else {
            return TierQueryCoverageV1::NotRequested;
        };
        TierQueryCoverageV1::Witnessed {
            generation_sequence: tier.generation_sequence(),
            live_count: tier.live_count(),
            contributed_candidates: count_contributed_candidates(served, returned),
        }
    }

    /// Independent per-tier retrieval unioned by canonical document identity
    /// (bd-ctzo C2 `FullProgressive`).
    ///
    /// Each tier is searched with ITS OWN bound query against ITS OWN owner;
    /// neither pool constrains the other. The union is deterministic:
    /// documents are keyed by canonical `doc_id`, the better score wins a
    /// duplicate, and ties break by `doc_id` so the order never depends on
    /// which tier happened to return first.
    ///
    /// # Errors
    ///
    /// Propagates typed decode failures from either tier.
    pub fn search_union(&self, k: usize) -> SearchResult<Vec<VectorHit>> {
        self.search_union_by(k, |_, tier| tier.search_candidates(k))
    }

    /// Search every activated owner under the same document filter, then return
    /// the ranked union and each tier's contribution to that page. Each tier
    /// independently applies the predicate before its exact top-k cutoff.
    ///
    /// Coverage counts the actual filtered candidates by canonical ID. A shared
    /// winner can contribute to both tiers. A tier that lost every place in the
    /// final page contributes zero. Computing coverage does not repeat the scan
    /// or invoke the filter again.
    ///
    /// # Errors
    ///
    /// Propagates cancellation or an exact scan error without a partial page.
    pub fn search_union_filtered(
        &self,
        k: usize,
        filter: &dyn SearchFilter,
        params: SearchParams,
    ) -> SearchResult<(Vec<VectorHit>, SearchCoverageV1)> {
        let mut served = [BTreeSet::new(), BTreeSet::new()];
        let union = self.search_union_by(k, |slot, tier| {
            let candidates = tier.search_top_k_filtered(k, filter, params)?;
            served[slot].extend(candidates.hits.iter().map(|hit| hit.doc_id.clone()));
            Ok(candidates)
        })?;
        let [fast_served, quality_served] = served;
        let fast = Self::coverage_from_candidates(self.fast.as_ref(), fast_served, &union);
        let quality = Self::coverage_from_candidates(self.quality.as_ref(), quality_served, &union);
        self.checkpoint()?;
        Ok((union, SearchCoverageV1::new(self.topology, fast, quality)))
    }

    fn search_union_by(
        &self,
        k: usize,
        mut retrieve: impl FnMut(usize, &ActivatedTier<'_, '_>) -> SearchResult<ClassifiedHits>,
    ) -> SearchResult<Vec<VectorHit>> {
        self.checkpoint()?;
        let mut merged: BTreeMap<String, VectorHit> = BTreeMap::new();
        for (slot, tier) in [self.fast.as_ref(), self.quality.as_ref()]
            .into_iter()
            .enumerate()
        {
            let Some(tier) = tier else { continue };
            for hit in retrieve(slot, tier)?.hits {
                tier_checkpoint(&tier.cx, "search_activation.union")?;
                merged
                    .entry(hit.doc_id.to_string())
                    .and_modify(|existing| {
                        if hit.score > existing.score {
                            *existing = hit.clone();
                        }
                    })
                    .or_insert(hit);
            }
        }
        let mut union: Vec<VectorHit> = merged.into_values().collect();
        union.sort_by(|left, right| {
            right
                .score
                .total_cmp(&left.score)
                .then_with(|| left.doc_id.cmp(&right.doc_id))
        });
        union.truncate(k);
        self.checkpoint()?;
        Ok(union)
    }
}

/// Perform every identity join for one tier before any vector read (bd-ctzo).
///
/// `admitted` is the tier's indivisible admission product — the retained
/// owner together with the binding it was admitted under. Admission already
/// proved those two agree byte-for-byte on canonical identity, storage and
/// generation ([`validate_expected_v2_binding`]), so this function does not
/// re-derive the artifact's own coherence. What it establishes is the join
/// that admission could not know about: whether THIS QUERY belongs to that
/// artifact's space and producer, and whether its width matches.
///
/// [`validate_expected_v2_binding`]: crate::VectorIndex::open_admitted_v2
fn activate_tier<'index, 'query>(
    cx: &Cx,
    admitted: Option<(&'index ValidatedFsviBytes, &FsviV2IdentityBinding)>,
    query: &'query BoundQueryEmbedding,
    tier: &'static str,
    native_hnsw: Option<(&'index ValidatedNativeHnsw, usize)>,
) -> SearchResult<ActivatedTier<'index, 'query>> {
    let (owner, binding) = admitted.ok_or_else(|| SearchError::InvalidConfig {
        field: format!("search_activation.{tier}.owner"),
        value: "<absent>".to_owned(),
        reason: format!(
            "the query binds a {tier} embedding but this index retains no admitted FSVI v2 \
             {tier} owner; a legacy or path-opened tier is not searchable under typed \
             activation and requires a reindex"
        ),
    })?;
    // The complete admission law. A certified-foreign producer is
    // comparison-grade telemetry only, so it is refused rather than admitted.
    match query.verify_producer_conformance(&binding.frozen_identity().identity, tier)? {
        SpaceIdentityAdmission::SameProducer => {}
        // Anything that is not the same attested producer -- today only
        // ConformanceCompatibleProducer -- is comparison-grade telemetry, and
        // a future variant must default to refusal rather than inherit
        // admission by being added.
        other => {
            return Err(SearchError::InvalidConfig {
                field: format!("search_activation.{tier}.producer_conformance"),
                value: format!("{other:?}"),
                reason: format!(
                    "the query's producer is not the {tier} index's attested producer; a \
                     certified-compatible pairing is comparison-grade telemetry and never an \
                     admission basis"
                ),
            });
        }
    }
    // A redundant cross-check, kept deliberately and labelled as redundant:
    // the space join above already implies this width equality through
    // `space.dimension == storage.dimension` (bundle validation),
    // `storage.dimension == metadata.dimension` (admission), and
    // `vector.len() == space.dimension` (`BoundQueryEmbedding::new`). Unlike
    // the generation comparison removed below, this one guards the SHAPE OF
    // THE READ that happens two lines later, so it is worth an O(1) test
    // immediately before the bytes are touched rather than a proof by
    // transitivity across three modules.
    if query.vector().len() != owner.dimension() {
        return Err(SearchError::InvalidConfig {
            field: format!("search_activation.{tier}.dimension"),
            value: query.vector().len().to_string(),
            reason: format!(
                "query vector width does not match the {tier} index dimension {}",
                owner.dimension()
            ),
        });
    }
    // No generation join here, deliberately. `binding.generation()` and
    // `owner.witness().generation` are the same admission fact read twice:
    // admission refuses an artifact whose persisted generation and generation
    // fingerprint are not byte-equal to the binding's, and the witness copies
    // its generation straight out of the artifact's validated header. When the
    // binding was a caller parameter that comparison could fail and was worth
    // making; now that owner and binding are installed as one product it can
    // only ever be true, and an error arm no test can reach is not a guard.
    // The generation a caller CAN get wrong is the one it asks the index to
    // install, and `try_replace_admitted_v2` refuses that before any state
    // change. Coverage still reports the generation from the owner witness
    // (`ActivatedTier::generation_sequence`), never from a caller.
    Ok(ActivatedTier {
        cx: cx.clone(),
        owner,
        query,
        tier,
        native_hnsw,
    })
}

fn tier_checkpoint(cx: &Cx, phase: &'static str) -> SearchResult<()> {
    if cx.checkpoint().is_err() || cx.is_cancel_requested() {
        return Err(SearchError::Cancelled {
            phase: phase.to_owned(),
            reason: "operation cancelled".to_owned(),
        });
    }
    Ok(())
}

fn admit_v2_tier(
    path: &Path,
    binding: &FsviV2IdentityBinding,
    tier: &str,
) -> SearchResult<ValidatedFsviBytes> {
    VectorIndex::open_admitted_v2(path, binding)
        .map_err(|error| admission_error_to_search_error(error, tier, path))
}

/// Map a typed [`FsviAdmissionError`] into the [`SearchError`] surface,
/// naming the tier so refusals stay attributable. I/O and corruption pass
/// through unchanged; reindex/upgrade/snapshot outcomes become typed
/// `InvalidConfig` refusals rather than being flattened into strings at the
/// caller.
fn admission_error_to_search_error(
    error: FsviAdmissionError,
    tier: &str,
    path: &Path,
) -> SearchError {
    match error {
        FsviAdmissionError::Index(error) => error,
        other => SearchError::InvalidConfig {
            field: format!("two_tier.{tier}_v2_admission"),
            value: path.display().to_string(),
            reason: other.to_string(),
        },
    }
}

/// Loudly surface v1 WAL replay at two-tier reopen (bd-9xuj C4-write r3,
/// fault test iv — a generation-collision sidecar must never be treated as
/// active rows SILENTLY).
///
/// In the v1 format a WAL whose generation equals `next_generation(main)`
/// is byte-indistinguishable from legitimate incremental appends — and that
/// includes a FOREIGN sidecar left beside a freshly republished main by a
/// pre-r3 crash: fresh legacy mains start at compaction generation 1, so a
/// leftover generation-2 sidecar collides exactly.
/// `TwoTierIndexBuilder::finish` now publishes each tier as an
/// authority-carrying successor generation (`StagedTier::install`, bd-zhjv8), so
/// the rename itself invalidates the destination's sidecar and finish can
/// no longer manufacture that state; this warning keeps
/// any residual legacy state (pre-r3 crash artifacts, external
/// manipulation) from being replayed silently. Read-side classification
/// cannot refuse here without breaking the legitimate v1
/// incremental-append reopen contract, which external `VectorIndex`
/// consumers rely on.
fn warn_if_wal_rows_replayed(tier: &str, path: &Path, index: &VectorIndex) {
    let replayed = index.wal_record_count();
    if replayed > 0 {
        warn!(
            tier,
            path = %path.display(),
            replayed_wal_records = replayed,
            "two-tier v1 open replayed WAL sidecar rows; if this main was \
             just republished, the rows may belong to a replaced foreign \
             generation (generation counters wrap mod 255)"
        );
    }
}

pub(super) fn discover_vector_paths(dir: &Path) -> SearchResult<TwoTierIndexPaths> {
    let paths = TwoTierIndexPaths::new(resolve_fast_path(dir)?);
    let quality_path = dir.join(VECTOR_INDEX_QUALITY_FILENAME);
    if artifact_present("quality_index", &quality_path)? {
        Ok(paths.with_quality_index(quality_path))
    } else {
        Ok(paths)
    }
}

fn resolve_fast_path(dir: &Path) -> SearchResult<PathBuf> {
    let fast_path = dir.join(VECTOR_INDEX_FAST_FILENAME);
    if artifact_present("fast_index", &fast_path)? {
        return Ok(fast_path);
    }

    let fallback_path = dir.join(VECTOR_INDEX_FALLBACK_FILENAME);
    if artifact_present("fast_index", &fallback_path)? {
        return Ok(fallback_path);
    }

    Err(SearchError::IndexCandidatesNotFound {
        paths: vec![fast_path, fallback_path],
    })
}

// ---------------------------------------------------------------------------
// Read-only tier observation (bd-9xuj C4-write r2)
// ---------------------------------------------------------------------------

/// What [`observe_tier`] proved about one on-disk FSVI tier artifact.
///
/// Every variant is established WITHOUT any mutable open: no WAL sidecar is
/// ever deleted or truncated, no file is memory-mapped writable, and no byte
/// of the artifact or its directory changes. Access metadata is the one
/// exception — see [`observe_tier`] for the exact atime/symlink caveat of
/// the ordinary read-only fallback. This is the classification carrier for
/// pre-drain refresh admission (the r2 repair of the C4-write NO-GO's
/// mutable-`VectorIndex::open`-during-classification hazard).
#[derive(Debug)]
pub enum FsviTierObservation {
    /// Recognized legacy FSVI v1 bytes, header-parsed only.
    V1(FsviV1Observation),
    /// Identity-complete FSVI v2 header. Content admission (digest
    /// recomputation, sealed-owner retention) still happens through
    /// [`VectorIndex::open_admitted_v2`]; this variant only proves the
    /// header parses as identity-complete v2.
    V2IdentityComplete(Box<VectorMetadata>),
    /// A newer FSVI schema than this reader supports.
    UpgradeRequired(FsviUpgradeRequired),
}

/// Header-level, read-only observation of a legacy FSVI v1 tier.
///
/// Record FLAGS are deliberately not inspected (that would require reading
/// the record table): `record_count` counts live AND tombstoned rows, so
/// [`Self::retains_content`] is conservative — an all-tombstoned v1 tier
/// reads as retaining content and fails closed at admission seams. Restoring
/// flag-level precision needs a read-only record-table inspector in the
/// crate root (deferred to the observational-open train; see
/// `VectorIndex::inspect`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FsviV1Observation {
    /// Total record slots in the main slab (live + tombstoned).
    pub record_count: usize,
    /// Decodable WAL entries whose compaction generation matches the main
    /// slab. `0` when the sidecar is absent, empty, STALE (generation
    /// mismatch), or when only a corrupt trailer follows zero valid batches.
    /// Unlike `VectorIndex::open`, observing a stale or trailer-corrupt WAL
    /// never deletes or truncates it.
    pub active_wal_records: usize,
    /// Whether a WAL sidecar file exists at all (any content state).
    pub wal_sidecar_present: bool,
}

impl FsviV1Observation {
    /// Conservative content-retention signal for admission seams.
    ///
    /// True when the main slab has any record slot (live or tombstoned) or
    /// the WAL retains generation-matched appends. Fail-closed by
    /// construction: it can claim retention for content-free artifacts
    /// (all-tombstoned slabs) but never the reverse.
    #[must_use]
    pub const fn retains_content(&self) -> bool {
        self.record_count > 0 || self.active_wal_records > 0
    }
}

/// Open one tier artifact strictly read-only, preserving atime when the
/// platform allows.
///
/// Prefers the crate's `O_NOATIME | O_NOFOLLOW | O_CLOEXEC` opener (the same
/// one exact v2 admission uses). Where that is denied or unsupported (non-
/// owner files, non-Linux targets, symlinked finals) this falls back to an
/// ordinary read-only [`fs::File::open`], whose only observable effects are
/// a possible atime update and symlink traversal — never weaker than
/// `VectorIndex::inspect`'s unconditional ordinary open, and never
/// write-capable.
fn open_tier_readonly(path: &Path) -> SearchResult<fs::File> {
    crate::open_readonly_noatime_nofollow(path)
        .or_else(|_| fs::File::open(path).map_err(SearchError::Io))
}

/// Classify one on-disk FSVI tier artifact without writes.
///
/// Exact guarantee: nothing is written, truncated, or deleted, and no
/// writable open or mapping occurs — bytes, directory entries, sizes, and
/// mtimes are invariant across the call.
///
/// The one deliberate non-guarantee is access metadata (r3 claim precision,
/// audits #8366/#8367): the preferred opener is the no-atime/no-follow fast
/// path (`O_NOATIME | O_NOFOLLOW | O_CLOEXEC`), but where that open is
/// denied or unsupported the documented fallback is an ordinary read-only
/// `File::open` — and the v1 WAL sidecar is read via `wal::read_index_wal`'s
/// ordinary open — either of which may update atime and follow symlinks.
///
/// Contrast with the two open paths this deliberately is not:
/// - [`VectorIndex::open`] (v1) opens WRITE-capable, deletes a stale WAL
///   sidecar, and truncates a corrupt WAL trailer — it must never run during
///   classification;
/// - [`VectorIndex::inspect`] is header-only but discards the parsed v1
///   metadata, so callers cannot distinguish an empty v1 seed from a
///   content-retaining one without a mutable open.
///
/// This function parses the SAME headers through the SAME crate parsers
/// (`parse_header` / `parse_v2_header`), reads the v1 WAL sidecar through
/// the same read-only `wal::read_index_wal`, and applies the same staleness
/// predicate `VectorIndex::open` uses — but performs no deletion, no
/// truncation, and no writable mapping. v2 recognition here is HEADER-ONLY:
/// content admission still requires [`VectorIndex::open_admitted_v2`].
///
/// # Errors
///
/// Returns [`SearchError::IndexNotFound`] for a missing path, I/O errors,
/// and [`SearchError::IndexCorrupted`] for bad magic, malformed or
/// CRC-drifted headers, WAL header corruption, or unsupported historical
/// versions — the same typed outcomes the corresponding open paths produce.
pub fn observe_tier(path: &Path) -> SearchResult<FsviTierObservation> {
    if !path.exists() {
        return Err(SearchError::IndexNotFound {
            path: path.to_path_buf(),
        });
    }
    let mut file = open_tier_readonly(path)?;
    let file_len = file.metadata().map_err(SearchError::Io)?.len();
    let mut prefix = [0_u8; 6];
    crate::read_exact_index_bytes(path, &mut file, &mut prefix, "magic and version")?;
    if prefix[..4] != crate::FSVI_MAGIC {
        return Err(crate::index_corrupted(
            path,
            format!(
                "bad magic bytes: expected {:?}, found {:?}",
                crate::FSVI_MAGIC,
                &prefix[..4]
            ),
        ));
    }
    let version = u16::from_le_bytes([prefix[4], prefix[5]]);
    match version {
        crate::FSVI_VERSION => {
            let bounded_len = usize::try_from(file_len)
                .unwrap_or(usize::MAX)
                .min(crate::FSVI_V1_MAX_HEADER_BYTES);
            file.seek(SeekFrom::Start(0)).map_err(SearchError::Io)?;
            let mut header = Vec::with_capacity(bounded_len);
            file.take(u64::try_from(bounded_len).unwrap_or(u64::MAX))
                .read_to_end(&mut header)
                .map_err(SearchError::Io)?;
            let (metadata, _header_len) = crate::parse_header(path, &header)?;
            Ok(FsviTierObservation::V1(observe_v1_wal(path, &metadata)?))
        }
        crate::FSVI_V2_VERSION => {
            let mut encoded_size = [0_u8; 4];
            crate::read_exact_index_bytes(path, &mut file, &mut encoded_size, "v2 header_size")?;
            let header_size = usize::try_from(u32::from_le_bytes(encoded_size)).map_err(|_| {
                crate::index_corrupted(path, "v2 header_size does not fit in usize")
            })?;
            crate::validate_v2_header_size(path, header_size)?;
            if u64::try_from(header_size).is_ok_and(|size| size > file_len) {
                return Err(crate::index_corrupted(
                    path,
                    format!(
                        "v2 header is truncated: declared {header_size} bytes, file has {file_len}"
                    ),
                ));
            }
            file.seek(SeekFrom::Start(0)).map_err(SearchError::Io)?;
            let mut header = vec![0_u8; header_size];
            crate::read_exact_index_bytes(path, &mut file, &mut header, "v2 header")?;
            let (metadata, _header_len) = crate::parse_v2_header(path, &header)?;
            Ok(FsviTierObservation::V2IdentityComplete(Box::new(metadata)))
        }
        found if found > crate::FSVI_V2_VERSION => {
            Ok(FsviTierObservation::UpgradeRequired(FsviUpgradeRequired {
                found_version: found,
                supported_version: crate::FSVI_V2_VERSION,
            }))
        }
        found => Err(crate::index_corrupted(
            path,
            format!("unsupported historical FSVI schema version {found}"),
        )),
    }
}

/// Read-only WAL observation for a v1 tier: same parser and same staleness
/// predicate as `VectorIndex::open`, minus the deletion/truncation side
/// effects.
fn observe_v1_wal(path: &Path, metadata: &VectorMetadata) -> SearchResult<FsviV1Observation> {
    let wal_path = crate::wal::wal_path_for(path);
    let wal_sidecar_present = wal_path.exists();
    let (entries, wal_compaction_gen, valid_len) = crate::wal::read_index_wal(
        &wal_path,
        metadata.dimension,
        metadata.quantization,
        metadata.compaction_gen,
        false,
    )?;
    let is_stale = valid_len != 0
        && crate::wal::generation_is_stale(metadata.compaction_gen, wal_compaction_gen);
    let active_wal_records = if is_stale { 0 } else { entries.len() };
    Ok(FsviV1Observation {
        record_count: metadata.record_count,
        active_wal_records,
        wal_sidecar_present,
    })
}

#[cfg(feature = "ann")]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum AnnPersistenceReason {
    FreshBuild,
    RebuiltFallback,
}

#[cfg(feature = "ann")]
#[derive(Debug)]
struct AnnOpenPlan {
    index: HnswIndex,
    persistence: Option<AnnPersistenceReason>,
}

#[cfg(feature = "ann")]
impl AnnOpenPlan {
    const fn needs_persistence(&self) -> bool {
        self.persistence.is_some()
    }
}

#[cfg(feature = "ann")]
fn plan_load_or_build_ann(
    vector_index: &VectorIndex,
    ann_path: &Path,
    threshold: usize,
    config: &TwoTierConfig,
    tier: &str,
) -> Option<AnnOpenPlan> {
    if vector_index.record_count() < threshold {
        return None;
    }

    let ann_config = HnswConfig {
        m: config.hnsw_m,
        ef_construction: config.hnsw_ef_construction,
        ef_search: config.hnsw_ef_search,
        max_layer: HNSW_DEFAULT_MAX_LAYER,
    };

    if ann_path.exists() {
        match HnswIndex::load_with_disposition(ann_path, vector_index) {
            Ok((ann, load_disposition)) => match ann.matches_vector_index(vector_index) {
                Ok(true) => {
                    let loaded_config = ann.config();
                    if loaded_config == ann_config {
                        return Some(AnnOpenPlan {
                            index: ann,
                            persistence: (load_disposition == HnswLoadDisposition::Rebuilt)
                                .then_some(AnnPersistenceReason::RebuiltFallback),
                        });
                    }
                    warn!(
                        tier,
                        ann_path = %ann_path.display(),
                        ?loaded_config,
                        ?ann_config,
                        "ANN sidecar config differs from requested config; rebuilding"
                    );
                }
                Ok(false) => {
                    warn!(
                        tier,
                        ann_path = %ann_path.display(),
                        "ANN sidecar exists but does not match vector index; rebuilding"
                    );
                }
                Err(error) => {
                    warn!(
                        tier,
                        ann_path = %ann_path.display(),
                        ?error,
                        "failed to validate ANN sidecar; rebuilding"
                    );
                }
            },
            Err(error) => {
                warn!(
                    tier,
                    ann_path = %ann_path.display(),
                    ?error,
                    "failed to load ANN sidecar; rebuilding"
                );
            }
        }
    }

    let ann = match HnswIndex::build_from_vector_index(vector_index, ann_config) {
        Ok(ann) => ann,
        Err(error) => {
            warn!(
                tier,
                ?error,
                "failed to build ANN index; using brute-force fallback"
            );
            return None;
        }
    };

    Some(AnnOpenPlan {
        index: ann,
        persistence: Some(AnnPersistenceReason::FreshBuild),
    })
}

#[cfg(feature = "ann")]
fn persist_ann_plan(plan: &AnnOpenPlan, ann_path: &Path, tier: &str, paths: &TwoTierIndexPaths) {
    let Some(reason) = plan.persistence else {
        return;
    };
    if let Err(error) =
        validate_ann_persistence_paths(paths).and_then(|()| HnswIndex::save(&plan.index, ann_path))
    {
        warn!(
            tier,
            ann_path = %ann_path.display(),
            ?reason,
            ?error,
            "failed to persist ANN sidecar; ANN stays in-memory for this process, persistence \
             durability was not confirmed, and the next startup may rebuild it again; check path \
             permissions and free space"
        );
    } else {
        debug!(
            tier,
            ann_path = %ann_path.display(),
            ?reason,
            "persisted ANN sidecar"
        );
    }
}

#[cfg(all(feature = "ann", test))]
fn maybe_load_or_build_ann_with_save<Validate, Save>(
    vector_index: &VectorIndex,
    ann_path: &Path,
    threshold: usize,
    config: &TwoTierConfig,
    tier: &str,
    validate_before_save: Validate,
    save_ann: Save,
) -> Option<HnswIndex>
where
    Validate: Fn() -> SearchResult<()>,
    Save: Fn(&HnswIndex, &Path) -> SearchResult<()>,
{
    let plan = plan_load_or_build_ann(vector_index, ann_path, threshold, config, tier)?;
    if let Some(reason) = plan.persistence {
        if let Err(error) = validate_before_save().and_then(|()| save_ann(&plan.index, ann_path)) {
            warn!(
                tier,
                ann_path = %ann_path.display(),
                ?reason,
                ?error,
                "failed to persist ANN sidecar; ANN stays in-memory for this process"
            );
        }
    }
    Some(plan.index)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_fixtures::TempFixturePath;

    thread_local! {
        pub(super) static AFTER_PAIR_NONCE: std::cell::Cell<Option<Box<dyn FnOnce()>>> =
            const { std::cell::Cell::new(None) };
    }

    /// A not-yet-existing index directory inside a private temporary
    /// directory that is removed when the returned guard drops.
    fn temp_index_dir(label: &str) -> TempFixturePath {
        TempFixturePath::new(&format!("two-tier-{label}"), "index")
    }

    fn write_index_file(path: &Path, rows: &[(&str, &[f32])]) -> SearchResult<()> {
        let dimension = rows
            .first()
            .map(|(_, vector)| vector.len())
            .ok_or_else(|| SearchError::InvalidConfig {
                field: "rows".to_owned(),
                value: "[]".to_owned(),
                reason: "rows must not be empty".to_owned(),
            })?;
        let mut writer = VectorIndex::create(path, "test", dimension)?;
        for (doc_id, vector) in rows {
            writer.write_record(doc_id, vector)?;
        }
        writer.finish()
    }

    #[test]
    fn mrl_fast_search_honors_request_chunking_and_cancellation() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        #[derive(Clone, Copy)]
        struct ObserveScan<'a> {
            max_offset: &'a AtomicUsize,
            stop_at: Option<usize>,
        }

        impl ScanCancellation for ObserveScan<'_> {
            fn checkpoint(self) -> SearchResult<()> {
                Ok(())
            }

            fn checkpoint_at(self, offset: usize) -> SearchResult<()> {
                self.max_offset.fetch_max(offset, Ordering::Relaxed);
                if self.stop_at == Some(offset) {
                    return Err(SearchError::Cancelled {
                        phase: "mrl-test".to_owned(),
                        reason: "cancelled inside scan".to_owned(),
                    });
                }
                Ok(())
            }
        }

        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join(VECTOR_INDEX_FAST_FILENAME);
        let mut writer = VectorIndex::create(&path, "test", 2).unwrap();
        for i in 0..32_u16 {
            writer.write_record(&format!("row-{i}"), &[f32::from(i), 1.0]).unwrap();
        }
        writer.finish().unwrap();
        let config = TwoTierConfig {
            mrl_search_dims: 1,
            mrl_rescore_top_k: 1,
            ..TwoTierConfig::default()
        };
        let index = TwoTierIndex::open_with_paths(&TwoTierIndexPaths::new(path), config).unwrap();
        let observed = AtomicUsize::new(0);
        let scan = ObserveScan { max_offset: &observed, stop_at: None };
        let params = SearchParams {
            parallel_enabled: false,
            parallel_threshold: 0,
            parallel_chunk_size: 4,
        };
        let query = [1.0, 0.0];
        let serial = index.search_fast_classified_controlled(&query, 1, Some(params), scan).unwrap();
        assert_eq!(observed.swap(0, Ordering::Relaxed), 31);

        let parallel = index.search_fast_classified_controlled(
            &query, 1, Some(SearchParams { parallel_enabled: true, ..params }), scan,
        ).unwrap();
        assert_eq!(observed.swap(0, Ordering::Relaxed), 3);
        assert_eq!(parallel.hits[0].doc_id, "row-31");
        assert_eq!(parallel.hits[0].doc_id, serial.hits[0].doc_id);
        assert_eq!(parallel.hits[0].score.to_bits(), serial.hits[0].score.to_bits());

        // The full-width fallback for a zero shortlist prefix must also cancel
        // while scanning, even though the classified output has just one hit.
        for query in [[1.0, 0.0], [0.0, 1.0]] {
            let result = index.search_fast_classified_controlled(
                &query, 1, Some(params), ObserveScan { stop_at: Some(6), ..scan },
            );
            assert!(matches!(result, Err(SearchError::Cancelled { .. })));
        }
    }

    #[cfg(feature = "ann")]
    fn load_native_ann_sidecar(path: &Path, source_index: &VectorIndex) -> HnswIndex {
        let (ann, disposition) = HnswIndex::load_with_disposition(path, source_index)
            .expect("load persisted ANN sidecar");
        assert_eq!(
            disposition,
            HnswLoadDisposition::Native,
            "the repaired sidecar must use the native graph path on its next load"
        );

        let metadata: serde_json::Value =
            serde_json::from_slice(&fs::read(path).expect("read ANN metadata"))
                .expect("parse ANN metadata");
        assert_eq!(
            metadata["format_version"].as_u64(),
            Some(u64::from(HNSW_META_FORMAT_CURRENT)),
            "repaired ANN metadata must use the current format"
        );
        let generation = metadata["sidecar_generation"]
            .as_str()
            .expect("current metadata generation");
        let basename = metadata["sidecar_basename"]
            .as_str()
            .expect("current metadata basename");
        let sidecar_parent = path.parent().expect("ANN metadata parent").join(generation);
        assert!(
            sidecar_parent
                .join(format!("{basename}.hnsw.graph"))
                .is_file(),
            "repaired native graph sibling must exist"
        );
        assert!(
            sidecar_parent
                .join(format!("{basename}.hnsw.data"))
                .is_file(),
            "repaired native data sibling must exist"
        );
        ann
    }

    #[test]
    fn opens_with_fallback_fast_index() {
        let dir = temp_index_dir("fallback");
        fs::create_dir_all(&dir).expect("create temp dir");
        let fallback = dir.join(VECTOR_INDEX_FALLBACK_FILENAME);

        write_index_file(
            &fallback,
            &[
                ("doc-a", &[1.0, 0.0, 0.0, 0.0]),
                ("doc-b", &[0.0, 1.0, 0.0, 0.0]),
            ],
        )
        .expect("write fallback index");

        let index = TwoTierIndex::open(&dir, TwoTierConfig::default()).expect("open two-tier");
        assert_eq!(index.doc_count(), 2);
        assert!(!index.has_quality_index());
        let ids: Vec<String> = index
            .iter_doc_ids()
            .collect::<SearchResult<_>>()
            .expect("ids");
        assert_eq!(ids, vec!["doc-a".to_owned(), "doc-b".to_owned()]);
        assert_eq!(index.fast_index_for_doc_id("doc-a").unwrap(), Some(0));
        assert_eq!(index.fast_index_for_doc_id("doc-b").unwrap(), Some(1));
        assert_eq!(index.fast_index_for_doc_id("missing").unwrap(), None);

        let hits = index
            .search_fast(&[1.0, 0.0, 0.0, 0.0], 1)
            .expect("fast search");
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].doc_id, "doc-a");
        #[cfg(feature = "ann")]
        assert_eq!(index.ann_fallback_count(), 0);
    }

    #[test]
    fn fast_mrl_rescore_budget_does_not_cap_requested_results() {
        let dir = temp_index_dir("mrl-rescore-budget");
        fs::create_dir_all(&dir).expect("create temp dir");
        let fast_path = dir.join(VECTOR_INDEX_FAST_FILENAME);
        write_index_file(
            &fast_path,
            &[
                ("a", &[1.0, 0.0, 0.0, 0.0]),
                ("replaced", &[0.75, 0.0, 0.0, 0.0]),
                ("b", &[0.5, 0.0, 0.0, 0.0]),
                ("c", &[0.25, 0.0, 0.0, 0.0]),
            ],
        )
        .expect("write fast index");
        let mut writer = VectorIndex::open_writer(&fast_path).expect("open writer");
        writer
            .append("replaced", &[-0.25, 0.0, 0.0, 0.0])
            .expect("replace through WAL");
        writer
            .append("new", &[0.375, 0.0, 0.0, 0.0])
            .expect("append through WAL");
        drop(writer);
        let config = TwoTierConfig {
            mrl_search_dims: 2,
            mrl_rescore_top_k: 1,
            hnsw_threshold: usize::MAX,
            ..TwoTierConfig::default()
        };
        let index = TwoTierIndex::open(&dir, config).expect("open two-tier MRL index");
        let query = [1.0, 0.0, 0.0, 0.0];
        let hits = index.search_fast(&query, 4).expect("fast MRL results");
        assert_eq!(
            hits.iter()
                .map(|hit| hit.doc_id.as_str())
                .collect::<Vec<_>>(),
            ["a", "b", "new", "c"]
        );
        let classified = index
            .search_fast_classified(&query, 5)
            .expect("classified fast MRL results");
        assert_eq!(
            classified
                .hits
                .iter()
                .map(|hit| hit.doc_id.as_str())
                .collect::<Vec<_>>(),
            ["a", "b", "new", "c", "replaced"]
        );
        assert_eq!(
            classified
                .hits
                .iter()
                .map(|hit| hit.score.to_bits())
                .collect::<Vec<_>>(),
            [1.0_f32, 0.5, 0.375, 0.25, -0.25].map(f32::to_bits)
        );
        assert_eq!(classified.zero_signal, None);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn fast_candidate_evidence_is_complete_admitted_and_cancellable() {
        let dir = temp_index_dir("fast-candidate-evidence");
        fs::create_dir_all(&dir).unwrap();
        let identity = EmbeddingIdentityBundleV1::explicit_test_model("candidate-fast", 2);
        let mut writer = VectorIndex::create_with_revision(
            &dir.join(VECTOR_INDEX_FAST_FILENAME),
            "candidate-fast",
            &identity.fingerprint(),
            2,
            Quantization::F16,
        )
        .unwrap();
        for (id, vector) in [
            ("unrequested", [1.0, 0.0]),
            ("b", [1.0, 0.0]),
            ("b", [0.8, 0.6]),
            ("c", [0.0, 1.0]),
            ("negative", [-1.0, 0.0]),
        ] {
            writer.write_record(id, &vector).unwrap();
        }
        writer.write_legacy_f16_zero_fixture("unusable");
        // Keep the selected set below the real file-backed gather threshold.
        for row in 0..300 {
            writer
                .write_record(&format!("unselected-{row}"), &[1.0, 0.0])
                .unwrap();
        }
        writer.finish().unwrap();
        let index = TwoTierIndex::open(&dir, TwoTierConfig::default()).unwrap();
        let cx = Cx::for_testing();
        let query = BoundQueryEmbedding::new(vec![1.0, 0.0], identity.clone()).unwrap();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        for parallel in [None, Some(false), Some(true)] {
            let params = parallel.map(|parallel_enabled| SearchParams {
                parallel_enabled,
                parallel_threshold: 0,
                parallel_chunk_size: 1,
            });
            pool.broadcast(|_| {
                crate::search::GATHER_SCAN_CHUNKS
                    .with(|chunks| *chunks.borrow_mut() = Some(Vec::new()));
            });
            let hits = pool
                .install(|| {
                    index.fast_candidates_with_producer(
                        &cx,
                        &query,
                        &["b", "c", "negative", "missing", "unusable", "b"],
                        params,
                    )
                })
                .unwrap();
            let chunks: Vec<_> = pool
                .broadcast(|_| {
                    crate::search::GATHER_SCAN_CHUNKS
                        .with(|chunks| chunks.borrow_mut().take().unwrap())
                })
                .into_iter()
                .flatten()
                .collect();
            assert_eq!(
                hits.iter()
                    .map(|hit| hit.doc_id.as_str())
                    .collect::<Vec<_>>(),
                ["b", "c", "negative"]
            );
            assert_eq!(
                hits.iter().map(|hit| hit.score).collect::<Vec<_>>(),
                [1.0, 0.0, -1.0]
            );
            assert!(hits.iter().all(|hit| hit.index != u32::MAX));
            assert_eq!(chunks.iter().sum::<usize>(), 5);
            if parallel == Some(true) {
                assert_eq!(chunks, [1; 5], "the evidence scan retains request chunking");
            } else {
                assert_eq!(chunks, [5], "the evidence scan stays sequential");
            }
        }
        let zero = BoundQueryEmbedding::new(vec![0.0, 0.0], identity).unwrap();
        assert!(
            index
                .fast_candidates_with_producer(&cx, &zero, &["b"], None)
                .unwrap()
                .is_empty()
        );
        let foreign = BoundQueryEmbedding::new(
            vec![1.0, 0.0],
            EmbeddingIdentityBundleV1::explicit_test_model("foreign-fast", 2),
        )
        .unwrap();
        assert!(matches!(
            index.fast_candidates_with_producer(&cx, &foreign, &[], None),
            Err(SearchError::InvalidConfig { field, .. })
                if field == "search_activation.fast.producer_revision"
        ));
        cx.set_cancel_requested(true);
        assert!(matches!(
            index.fast_candidates_with_producer(&cx, &query, &["b"], None),
            Err(SearchError::Cancelled { .. })
        ));
    }

    #[test]
    fn search_fast_with_params_matches_default_path() {
        let dir = temp_index_dir("search-params-default-match");
        fs::create_dir_all(&dir).expect("create temp dir");
        let fast_path = dir.join(VECTOR_INDEX_FAST_FILENAME);
        write_index_file(
            &fast_path,
            &[
                ("doc-a", &[1.0, 0.0, 0.0, 0.0]),
                ("doc-b", &[0.0, 1.0, 0.0, 0.0]),
                ("doc-c", &[0.0, 0.0, 1.0, 0.0]),
            ],
        )
        .expect("write fast index");

        let index = TwoTierIndex::open(&dir, TwoTierConfig::default()).expect("open two-tier");
        let baseline = index
            .search_fast(&[1.0, 0.0, 0.0, 0.0], 2)
            .expect("baseline");
        let overridden = index
            .search_fast_with_params(&[1.0, 0.0, 0.0, 0.0], 2, Some(SearchParams::default()))
            .expect("search with params");
        assert_eq!(baseline, overridden);
    }

    #[test]
    fn search_fast_with_params_accepts_explicit_sequential_override() {
        let dir = temp_index_dir("search-params-seq-override");
        fs::create_dir_all(&dir).expect("create temp dir");
        let fast_path = dir.join(VECTOR_INDEX_FAST_FILENAME);
        write_index_file(
            &fast_path,
            &[
                ("doc-a", &[1.0, 0.0, 0.0, 0.0]),
                ("doc-b", &[0.0, 1.0, 0.0, 0.0]),
                ("doc-c", &[0.0, 0.0, 1.0, 0.0]),
                ("doc-d", &[0.0, 0.0, 0.0, 1.0]),
            ],
        )
        .expect("write fast index");

        let index = TwoTierIndex::open(&dir, TwoTierConfig::default()).expect("open two-tier");
        let params = SearchParams {
            parallel_enabled: false,
            parallel_threshold: usize::MAX,
            parallel_chunk_size: 2,
        };
        let hits = index
            .search_fast_with_params(&[1.0, 0.0, 0.0, 0.0], 3, Some(params))
            .expect("sequential override search");
        assert_eq!(hits.len(), 3);
        assert_eq!(hits[0].doc_id, "doc-a");
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn cancellable_fast_classified_search_preserves_default_and_explicit_policies() {
        use std::sync::Mutex;

        use crate::search::SCAN_CHECKPOINT_INTERVAL;

        #[derive(Clone, Copy)]
        struct CancelDuringFastRows<'a> {
            cx: &'a Cx,
            visits: &'a Mutex<usize>,
        }

        impl ScanCancellation for CancelDuringFastRows<'_> {
            fn checkpoint(self) -> SearchResult<()> {
                ScanCancellation::checkpoint(self.cx)
            }

            fn checkpoint_at(self, offset: usize) -> SearchResult<()> {
                {
                    let mut visits = self.visits.lock().unwrap();
                    *visits += 1;
                    if *visits == 17 {
                        self.cx.set_cancel_requested(true);
                    }
                }
                ScanCancellation::checkpoint_at(self.cx, offset)
            }
        }

        let dir = temp_index_dir("cancel-fast-classified");
        fs::create_dir_all(&dir).unwrap();
        let mut writer = VectorIndex::create_with_revision(
            &dir.join(VECTOR_INDEX_FAST_FILENAME),
            "fast-cancel",
            "test",
            2,
            Quantization::F16,
        )
        .unwrap();
        for row in 0..4096 {
            let score = f32::from(u16::try_from(row).unwrap()) / 4096.0;
            writer
                .write_record(&format!("fast-{row:05}"), &[score, 1.0 - score])
                .unwrap();
        }
        writer.finish().unwrap();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        for params in [
            None,
            Some(SearchParams {
                parallel_enabled: false,
                parallel_threshold: 1,
                parallel_chunk_size: 37,
            }),
            Some(SearchParams {
                parallel_enabled: true,
                parallel_threshold: 1,
                parallel_chunk_size: 37,
            }),
            Some(SearchParams {
                parallel_enabled: true,
                parallel_threshold: 1,
                parallel_chunk_size: 4096,
            }),
        ] {
            let index = TwoTierIndex::open(
                &dir,
                TwoTierConfig {
                    hnsw_threshold: usize::MAX,
                    mrl_search_dims: 0,
                    ..TwoTierConfig::default()
                },
            )
            .unwrap();
            let query = [1.0, 0.0];
            let expected = index
                .search_fast_classified_with_params(&query, 23, params)
                .unwrap();
            assert_eq!(
                index.fast_tier().vectors_i8.get().is_some(),
                params.is_none()
            );
            let cx = Cx::for_testing();
            let visits = Mutex::new(0);
            let result = pool.install(|| {
                index.search_fast_classified_controlled(
                    &query,
                    23,
                    params,
                    CancelDuringFastRows {
                        cx: &cx,
                        visits: &visits,
                    },
                )
            });
            assert!(matches!(result, Err(SearchError::Cancelled { .. })));
            let visits = *visits.lock().unwrap();
            assert!((17..=17 + 2 * SCAN_CHECKPOINT_INTERVAL).contains(&visits));
            cx.set_cancel_requested(false);
            let before = cx.checkpoint_state().checkpoint_count;
            let actual = pool
                .install(|| index.search_fast_classified_cancellable(&cx, &query, 23, params))
                .unwrap();
            assert!(cx.checkpoint_state().checkpoint_count > before + 2);
            assert_eq!(actual.zero_signal, expected.zero_signal);
            assert_eq!(actual.hits.len(), expected.hits.len());
            for (actual, expected) in actual.hits.iter().zip(&expected.hits) {
                assert_eq!(actual.doc_id, expected.doc_id);
                assert_eq!(actual.index, expected.index);
                assert_eq!(actual.score.to_bits(), expected.score.to_bits());
            }
            assert_eq!(
                index.fast_tier().vectors_i8.get().is_some(),
                params.is_none()
            );
            cx.set_cancel_requested(true);
            for (query, limit) in [([1.0, 0.0], 0), ([0.0, 0.0], 23), ([1.0, 0.0], 23)] {
                assert!(matches!(
                    index.search_fast_classified_cancellable(&cx, &query, limit, params),
                    Err(SearchError::Cancelled { .. })
                ));
            }
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn producer_bound_quality_search_cancels_during_exact_scan_and_retries_identically() {
        use std::sync::Mutex;

        use crate::search::SCAN_CHECKPOINT_INTERVAL;

        const ROWS: usize = 4096;
        const CANCEL_AFTER: usize = 17;

        #[derive(Clone, Copy)]
        struct CancelDuringRows<'a> {
            cx: &'a Cx,
            visits: &'a Mutex<usize>,
        }

        impl ScanCancellation for CancelDuringRows<'_> {
            fn checkpoint(self) -> SearchResult<()> {
                ScanCancellation::checkpoint(self.cx)
            }

            fn checkpoint_at(self, offset: usize) -> SearchResult<()> {
                {
                    let mut visits = self.visits.lock().unwrap();
                    *visits += 1;
                    if *visits == CANCEL_AFTER {
                        self.cx.set_cancel_requested(true);
                    }
                }
                ScanCancellation::checkpoint_at(self.cx, offset)
            }
        }

        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        let identity = EmbeddingIdentityBundleV1::explicit_test_model("quality-cancel", 2);
        let query = BoundQueryEmbedding::new(vec![1.0, 0.0], identity.clone()).unwrap();
        for quantization in [Quantization::F16, Quantization::F32] {
            for wal in [false, true] {
                let dir = temp_index_dir(&format!("quality-scan-cancel-{quantization:?}-{wal}"));
                fs::create_dir_all(&dir).unwrap();
                write_index_file(
                    &dir.join(VECTOR_INDEX_FAST_FILENAME),
                    &[("unrelated-fast", &[0.0, 1.0])],
                )
                .unwrap();
                let quality_path = dir.join(VECTOR_INDEX_QUALITY_FILENAME);
                let mut writer = VectorIndex::create_with_revision(
                    &quality_path,
                    "quality-cancel",
                    &identity.fingerprint(),
                    2,
                    quantization,
                )
                .unwrap();
                writer.write_record("replaced", &[1.0, 0.0]).unwrap();
                let rows: Vec<_> = (0..ROWS)
                    .map(|row| {
                        let score = f32::from(u16::try_from(row).unwrap()) / 4096.0;
                        (format!("quality-{row:05}"), vec![score, 1.0])
                    })
                    .collect();
                if !wal {
                    for (id, vector) in &rows {
                        writer.write_record(id, vector).unwrap();
                    }
                }
                writer.finish().unwrap();
                if wal {
                    let mut writer = VectorIndex::open_writer(&quality_path).unwrap();
                    writer.append_batch(&rows).unwrap();
                    writer.append("replaced", &[-1.0, 0.0]).unwrap();
                }
                let index = TwoTierIndex::open(&dir, TwoTierConfig::default()).unwrap();
                assert!(index.quality_admitted_owner().is_none());
                let reference = index
                    .quality_tier()
                    .unwrap()
                    .search_top_k_classified(query.vector(), 23, None)
                    .unwrap();
                assert_eq!(reference.hits.len(), 23);
                for parallel_enabled in [false, true] {
                    for parallel_chunk_size in [37, ROWS] {
                        let params = Some(SearchParams {
                            parallel_enabled,
                            parallel_threshold: 1,
                            parallel_chunk_size,
                        });
                        let cx = Cx::for_testing();
                        let visits = Mutex::new(0);
                        let result = pool.install(|| {
                            index.search_quality_classified_with_producer_controlled(
                                &query,
                                23,
                                None,
                                params,
                                CancelDuringRows {
                                    cx: &cx,
                                    visits: &visits,
                                },
                            )
                        });
                        assert!(matches!(result, Err(SearchError::Cancelled { .. })));
                        let visits = *visits.lock().unwrap();
                        assert!(visits >= CANCEL_AFTER, "cancel only after real row work");
                        let workers = if parallel_enabled { 2 } else { 1 };
                        assert!(
                            visits <= CANCEL_AFTER + workers * SCAN_CHECKPOINT_INTERVAL,
                            "quality scan continued after cancellation: {visits} row visits"
                        );
                        cx.set_cancel_requested(false);
                        let before = cx.checkpoint_state().checkpoint_count;
                        let actual = pool
                            .install(|| {
                                index.search_quality_classified_with_producer(
                                    &cx, &query, 23, params,
                                )
                            })
                            .unwrap();
                        assert_eq!(actual.zero_signal, reference.zero_signal);
                        assert_eq!(actual.hits.len(), reference.hits.len());
                        for (actual, expected) in actual.hits.iter().zip(&reference.hits) {
                            assert_eq!(actual.doc_id, expected.doc_id);
                            assert_eq!(actual.index, expected.index);
                            assert_eq!(actual.score.to_bits(), expected.score.to_bits());
                        }
                        assert!(
                            cx.checkpoint_state().checkpoint_count > before + 2,
                            "the public entry point must pass its context into the scan"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn producer_bound_quality_search_admits_before_rows_and_refuses_cancelled_shortcuts() {
        #[derive(Clone, Copy)]
        struct NoRowWork;
        impl ScanCancellation for NoRowWork {
            fn checkpoint(self) -> SearchResult<()> {
                Ok(())
            }

            fn checkpoint_at(self, _offset: usize) -> SearchResult<()> {
                panic!("a mismatched producer cannot read quality rows");
            }
        }

        let dir = temp_index_dir("quality-scan-admission");
        fs::create_dir_all(&dir).unwrap();
        write_index_file(
            &dir.join(VECTOR_INDEX_FAST_FILENAME),
            &[("fast", &[1.0, 0.0])],
        )
        .unwrap();
        let identity = EmbeddingIdentityBundleV1::explicit_test_model("quality-admitted", 2);
        let mut writer = VectorIndex::create_with_revision(
            &dir.join(VECTOR_INDEX_QUALITY_FILENAME),
            "quality-admitted",
            &identity.fingerprint(),
            2,
            Quantization::F16,
        )
        .unwrap();
        writer.write_record("quality", &[1.0, 0.0]).unwrap();
        writer.finish().unwrap();
        let index = TwoTierIndex::open(&dir, TwoTierConfig::default()).unwrap();
        let wrong = BoundQueryEmbedding::new(
            vec![1.0, 0.0],
            EmbeddingIdentityBundleV1::explicit_test_model("quality-foreign", 2),
        )
        .unwrap();
        for limit in [0, 1] {
            assert!(matches!(
                index.search_quality_classified_with_producer_controlled(
                    &wrong, limit, None, None, NoRowWork,
                ),
                Err(SearchError::InvalidConfig { field, .. })
                    if field == "search_activation.quality.producer_revision"
            ));
        }
        let cx = Cx::for_testing();
        for values in [vec![1.0, 0.0], vec![0.0, 0.0]] {
            let zero_query = values.iter().all(|&value| value == 0.0);
            let query = BoundQueryEmbedding::new(values, identity.clone()).unwrap();
            for limit in [0, 1] {
                cx.set_cancel_requested(false);
                assert_eq!(
                    index
                        .search_quality_with_producer(&cx, &query, limit)
                        .unwrap()
                        .len(),
                    usize::from(limit != 0 && !zero_query)
                );
                cx.set_cancel_requested(true);
                assert!(matches!(
                    index.search_quality_with_producer(&cx, &query, limit),
                    Err(SearchError::Cancelled { .. })
                ));
            }
        }
    }

    #[test]
    fn quality_alignment_handles_partial_coverage() {
        let dir = temp_index_dir("alignment");
        fs::create_dir_all(&dir).expect("create temp dir");

        let fast_path = dir.join(VECTOR_INDEX_FAST_FILENAME);
        let quality_path = dir.join(VECTOR_INDEX_QUALITY_FILENAME);

        write_index_file(
            &fast_path,
            &[
                ("doc-a", &[1.0, 0.0, 0.0, 0.0]),
                ("doc-b", &[0.0, 1.0, 0.0, 0.0]),
                ("doc-c", &[0.0, 0.0, 1.0, 0.0]),
            ],
        )
        .expect("write fast index");

        // Quality tier intentionally omits doc-b and uses different order.
        write_index_file(
            &quality_path,
            &[
                ("doc-c", &[0.0, 1.0, 0.0, 0.0]),
                ("doc-a", &[1.0, 0.0, 0.0, 0.0]),
            ],
        )
        .expect("write quality index");

        let index = TwoTierIndex::open(&dir, TwoTierConfig::default()).expect("open two-tier");
        assert!(index.has_quality_index());
        assert!(index.has_quality_for_index(0));
        assert!(!index.has_quality_for_index(1));
        assert!(index.has_quality_for_index(2));

        let hits = vec![
            VectorHit {
                index: 0,
                score: 0.0,
                doc_id: "doc-a".into(),
            },
            VectorHit {
                index: 1,
                score: 0.0,
                doc_id: "doc-b".into(),
            },
            VectorHit {
                index: 2,
                score: 0.0,
                doc_id: "doc-c".into(),
            },
        ];
        let scores = index
            .quality_scores_for_hits(&[1.0, 0.0, 0.0, 0.0], &hits)
            .expect("quality scores");
        assert_eq!(scores.len(), 3);
        // doc-a has quality vector [1,0,0,0], query=[1,0,0,0] → dot=1.0
        assert!((scores[0].unwrap() - 1.0).abs() < 1e-6);
        // doc-b has NO quality vector → None
        assert!(scores[1].is_none());
        // doc-c has quality vector [0,1,0,0], query=[1,0,0,0] → dot=0.0
        assert!(scores[2].unwrap().abs() < 1e-6);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn cancellable_quality_scores_stop_wal_hit_and_duplicate_work() {
        use std::sync::Mutex;

        use crate::search::SCAN_CHECKPOINT_INTERVAL;
        use crate::wal::{WalEntry, append_wal_batch, wal_path_for};

        const ROWS: usize = 4096;
        const CANCEL_AFTER: usize = 17;

        // Use the exact scan's existing cancellation adapter contract. The
        // trigger records real traversal work; interval checks stay unchanged.
        #[derive(Clone, Copy)]
        struct CancelDuringQualityWork<'a> {
            cx: &'a Cx,
            visits: &'a Mutex<usize>,
        }

        impl ScanCancellation for CancelDuringQualityWork<'_> {
            fn checkpoint(self) -> SearchResult<()> {
                ScanCancellation::checkpoint(self.cx)
            }

            fn checkpoint_at(self, offset: usize) -> SearchResult<()> {
                {
                    let mut visits = self.visits.lock().unwrap();
                    *visits += 1;
                    if *visits == CANCEL_AFTER {
                        self.cx.set_cancel_requested(true);
                    }
                }
                ScanCancellation::checkpoint_at(self.cx, offset)
            }
        }

        for scenario in ["wal", "hits", "duplicates", "tail"] {
            let dir = temp_index_dir(&format!("cancel-quality-{scenario}"));
            fs::create_dir_all(&dir).unwrap();
            let fast_path = dir.join(VECTOR_INDEX_FAST_FILENAME);
            let quality_path = dir.join(VECTOR_INDEX_QUALITY_FILENAME);
            write_index_file(&fast_path, &[("target", &[0.5, 0.5])]).unwrap();
            if scenario == "duplicates" {
                let mut writer = VectorIndex::create_with_revision(
                    &quality_path,
                    "hash",
                    "test",
                    2,
                    Quantization::F16,
                )
                .unwrap();
                for _ in 0..ROWS {
                    writer.write_legacy_f16_zero_fixture("target");
                }
                writer.finish().unwrap();
            } else {
                write_index_file(&quality_path, &[("target", &[0.5, 0.5])]).unwrap();
            }

            if matches!(scenario, "wal" | "tail") {
                let count = if scenario == "wal" { ROWS } else { 1 };
                let entries: Vec<_> = (0..count)
                    .map(|row| {
                        let doc_id = if scenario == "tail" {
                            "target".to_owned()
                        } else {
                            format!("wal-{row}")
                        };
                        WalEntry {
                            doc_id_hash: crate::fnv1a_hash(doc_id.as_bytes()),
                            doc_id,
                            embedding: vec![0.75, 0.25],
                        }
                    })
                    .collect();
                append_wal_batch(
                    &wal_path_for(&quality_path),
                    &entries,
                    2,
                    Quantization::F16,
                    crate::next_generation(
                        VectorIndex::peek_compaction_gen(&quality_path).unwrap(),
                    ),
                    true,
                )
                .unwrap();
            }

            let index = TwoTierIndex::open(&dir, TwoTierConfig::default()).unwrap();
            let count = match scenario {
                "hits" => ROWS,
                // Cancellation lands inside the final short hit batch. All
                // hits resolve from WAL, so only the final checkpoint can stop
                // publication of the completed but cancelled score vector.
                "tail" => CANCEL_AFTER,
                _ => 1,
            };
            let hits = vec![
                VectorHit {
                    index: 0,
                    doc_id: "target".into(),
                    score: 0.0,
                };
                count
            ];
            let expected = index.quality_scores_for_hits(&[1.0, 0.0], &hits).unwrap();
            let score = match scenario {
                "duplicates" => None,
                "tail" => Some(0.75),
                _ => Some(0.5),
            };
            assert_eq!(expected, vec![score; count]);

            let cx = Cx::for_testing();
            let visits = Mutex::new(0);
            let result = index.quality_scores_for_hits_controlled(
                &[1.0, 0.0],
                &hits,
                CancelDuringQualityWork {
                    cx: &cx,
                    visits: &visits,
                },
            );
            assert!(
                matches!(result, Err(SearchError::Cancelled { .. })),
                "{scenario} must return cancellation, never a partial score batch"
            );
            let visited = *visits.lock().unwrap();
            assert!(
                (CANCEL_AFTER..=CANCEL_AFTER + SCAN_CHECKPOINT_INTERVAL).contains(&visited),
                "{scenario} continued too much work after cancellation: {visited}"
            );

            cx.set_cancel_requested(false);
            let before = cx.checkpoint_state().checkpoint_count;
            let retried = index
                .quality_scores_for_hits_cancellable(&cx, &[1.0, 0.0], &hits)
                .unwrap();
            assert_eq!(
                retried, expected,
                "{scenario} retry must preserve exact scores"
            );
            assert!(
                cx.checkpoint_state().checkpoint_count > before + 2,
                "{scenario} must traverse with the caller's real context"
            );
            assert!(
                index
                    .quality_scores_for_hits_cancellable(&cx, &[1.0, 0.0], &[])
                    .unwrap()
                    .is_empty()
            );
            cx.set_cancel_requested(true);
            for batch in [&hits[..], &[]] {
                assert!(matches!(
                    index.quality_scores_for_hits_cancellable(&cx, &[1.0, 0.0], batch),
                    Err(SearchError::Cancelled { .. })
                ));
            }
        }
    }

    #[test]
    fn quality_scores_are_none_without_quality_index() {
        let dir = temp_index_dir("no-quality");
        fs::create_dir_all(&dir).expect("create temp dir");
        let fast_path = dir.join(VECTOR_INDEX_FAST_FILENAME);
        write_index_file(
            &fast_path,
            &[("doc-a", &[1.0, 0.0]), ("doc-b", &[0.0, 1.0])],
        )
        .expect("write fast index");

        let index = TwoTierIndex::open(&dir, TwoTierConfig::default()).expect("open");
        let hits = vec![
            VectorHit {
                index: 0,
                score: 0.0,
                doc_id: "doc-a".into(),
            },
            VectorHit {
                index: 1,
                score: 0.0,
                doc_id: "doc-b".into(),
            },
            VectorHit {
                index: 99,
                score: 0.0,
                doc_id: "doc-missing".into(),
            },
        ];
        let scores = index
            .quality_scores_for_hits(&[1.0, 0.0], &hits)
            .expect("scores");
        assert_eq!(scores, vec![None, None, None]);
        let cx = Cx::for_testing();
        assert_eq!(
            index
                .quality_scores_for_hits_cancellable(&cx, &[1.0, 0.0], &hits)
                .unwrap(),
            scores
        );
        cx.set_cancel_requested(true);
        for batch in [&hits[..], &[]] {
            assert!(matches!(
                index.quality_scores_for_hits_cancellable(&cx, &[1.0, 0.0], batch),
                Err(SearchError::Cancelled { .. })
            ));
        }
    }

    /// A crash between the two per-tier installs leaves a mixed-generation
    /// pair (new fast + old quality). The pair's publication nonces disagree,
    /// so discovery omits quality and an explicitly required pair fails
    /// before ANN construction (bd-miio8).
    #[test]
    fn mixed_publication_degrades_discovery_but_refuses_an_explicit_quality_tier() {
        let dir = temp_index_dir("mixed-pair-degrade");
        let mut builder = TwoTierIndex::create(&dir, TwoTierConfig::default()).expect("builder");
        builder
            .add_record("doc-a", &[1.0, 0.0, 0.0, 0.0], Some(&[1.0, 0.0]))
            .expect("add doc-a");
        drop(builder.finish().expect("finish pair"));

        // Simulate the crash window: only the fast tier of the NEXT
        // publication lands.
        let fast_path = dir.join(VECTOR_INDEX_FAST_FILENAME);
        let fast_gen =
            crate::next_generation(VectorIndex::peek_compaction_gen(&fast_path).expect("peek gen"));
        let fast_nonce = crate::next_publication_nonce(
            VectorIndex::peek_publication_nonce(&fast_path).expect("peek nonce"),
        );
        let staging = crate::temporary_output_path(&fast_path);
        let mut writer = VectorIndex::create(&staging, "fast-tier", 4)
            .expect("staging writer")
            .with_generation(fast_gen)
            .with_publication_nonce(fast_nonce);
        writer
            .write_record("doc-b", &[0.0, 1.0, 0.0, 0.0])
            .expect("write doc-b");
        writer.finish().expect("finish staging");
        VectorIndex::install_replacement(&fast_path, &staging).expect("install fast tier only");

        let fast_only = TwoTierIndexPaths::new(&fast_path);
        let pair = fast_only
            .clone()
            .with_quality_index(dir.join(VECTOR_INDEX_QUALITY_FILENAME));
        #[cfg(feature = "ann")]
        let pair = pair.with_fast_ann(dir.join("rejected.hnsw"));
        let config = TwoTierConfig {
            hnsw_threshold: 1,
            ..TwoTierConfig::default()
        };
        let error = TwoTierIndex::open_with_paths(&pair, config)
            .expect_err("an explicitly selected tier cannot silently disappear");
        assert!(matches!(
            error, SearchError::InvalidConfig { field, .. } if field == "two_tier.quality_publication"
        ));
        #[cfg(feature = "ann")]
        assert!(!dir.join("rejected.hnsw").exists());
        assert!(
            !TwoTierIndex::open_with_paths(&fast_only, TwoTierConfig::default())
                .unwrap()
                .has_quality_index()
        );

        let reopened = TwoTierIndex::open(&dir, TwoTierConfig::default()).expect("open mixed pair");
        assert!(
            !reopened.has_quality_index(),
            "a mixed-publication pair must degrade to fast-only, not blend tiers"
        );
    }

    #[test]
    fn open_degrades_to_fast_only_when_discovered_quality_index_is_corrupt() {
        let dir = temp_index_dir("corrupt-discovered-quality-degrade");
        fs::create_dir_all(&dir).expect("create temp dir");
        let fast_path = dir.join(VECTOR_INDEX_FAST_FILENAME);
        write_index_file(
            &fast_path,
            &[("doc-a", &[1.0, 0.0]), ("doc-b", &[0.0, 1.0])],
        )
        .expect("write fast index");
        fs::write(dir.join(VECTOR_INDEX_QUALITY_FILENAME), b"not an FSVI file")
            .expect("write corrupt optional quality index");

        let opened = TwoTierIndex::open(&dir, TwoTierConfig::default())
            .expect("a corrupt discovered optional quality tier must not block fast-only open");

        assert_eq!(opened.doc_count(), 2);
        assert!(
            !opened.has_quality_index(),
            "a corrupt discovered quality tier must degrade to fast-only"
        );
        assert_eq!(
            opened
                .search_fast(&[1.0, 0.0], 1)
                .expect("fast search after quality degradation")[0]
                .doc_id,
            "doc-a"
        );
    }

    #[test]
    fn open_with_paths_rejects_a_corrupt_explicit_quality_index() {
        let dir = temp_index_dir("corrupt-explicit-quality-reject");
        fs::create_dir_all(&dir).expect("create temp dir");
        let fast_path = dir.join("fast.fsvi");
        let quality_path = dir.join("quality.fsvi");
        write_index_file(&fast_path, &[("doc-a", &[1.0, 0.0])]).expect("write fast index");
        fs::write(&quality_path, b"not an FSVI file").expect("write corrupt quality index");

        let error = TwoTierIndex::open_with_paths(
            &TwoTierIndexPaths::new(&fast_path).with_quality_index(&quality_path),
            TwoTierConfig::default(),
        )
        .expect_err("an explicit corrupt quality path must remain an error");

        assert!(
            !matches!(error, SearchError::IndexNotFound { .. }),
            "the corrupt explicit path must not be reported as absent: {error:?}"
        );
    }

    #[test]
    fn finish_fast_only_from_fallback_excludes_incumbent_quality() {
        let dir = temp_index_dir("fallback-quality-publication");
        let mut first = TwoTierIndex::create(&dir, TwoTierConfig::default()).expect("builder");
        first
            .add_record("shared", &[1.0, 0.0], Some(&[0.0, 1.0]))
            .expect("add original row");
        drop(first.finish().expect("publish original pair"));
        let fast_path = dir.join(VECTOR_INDEX_FAST_FILENAME);
        let fallback_path = dir.join(VECTOR_INDEX_FALLBACK_FILENAME);
        let quality_path = dir.join(VECTOR_INDEX_QUALITY_FILENAME);
        fs::rename(&fast_path, &fallback_path).expect("move to legacy fallback layout");
        let quality_before = fs::read(&quality_path).expect("read incumbent quality");
        let incumbent_nonce =
            VectorIndex::peek_publication_nonce(&fallback_path).expect("fallback nonce");
        assert_eq!(
            incumbent_nonce,
            VectorIndex::peek_publication_nonce(&quality_path).expect("quality nonce")
        );

        let mut replacement =
            TwoTierIndex::create(&dir, TwoTierConfig::default()).expect("replacement builder");
        replacement
            .add_fast_record("shared", &[-1.0, 0.0])
            .expect("add changed row");
        let built = replacement.finish().expect("publish fast-only replacement");
        assert!(!built.has_quality_index());
        assert_eq!(
            built.fast_vector_for_doc_id("shared").unwrap(),
            Some(vec![-1.0, 0.0])
        );
        assert!(built.quality_vector_for_doc_id("shared").unwrap().is_none());
        assert_ne!(
            VectorIndex::peek_publication_nonce(&fast_path).unwrap(),
            incumbent_nonce
        );
        assert_eq!(fs::read(&quality_path).unwrap(), quality_before);
        drop(built);

        let reopened = TwoTierIndex::open(&dir, TwoTierConfig::default()).expect("reopen");
        assert!(!reopened.has_quality_index());
        assert!(
            reopened
                .quality_vector_for_doc_id("shared")
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn competing_builders_cannot_reuse_a_nonce_for_different_corpora() {
        let dir = temp_index_dir("competing-pair-publication");
        let paired = |path: &Path| {
            let mut builder = TwoTierIndex::create(path, TwoTierConfig::default()).unwrap();
            builder
                .add_record("shared", &[0.0, 1.0], Some(&[0.0, 1.0]))
                .unwrap();
            builder
        };
        let mut fast_only = TwoTierIndex::create(&dir, TwoTierConfig::default()).unwrap();
        fast_only.add_fast_record("shared", &[1.0, 0.0]).unwrap();
        let contender = paired(&dir);
        // Interleave at the actual nonce read. Without pair admission the
        // contender installs BOTH files here, then fast_only stages a valid
        // successor for just fast with that very same nonce.
        AFTER_PAIR_NONCE.set(Some(Box::new(move || {
            assert!(matches!(
                contender.finish(),
                Err(SearchError::InvalidConfig { field, .. }) if field == "fsvi.map_lock"
            ));
        })));
        let built = fast_only.finish().unwrap();
        assert!(AFTER_PAIR_NONCE.take().is_none());
        assert!(!built.has_quality_index());
        drop(built);
        let reopened = TwoTierIndex::open(&dir, TwoTierConfig::default()).unwrap();
        assert_eq!(
            reopened.fast_vector_for_doc_id("shared").unwrap(),
            Some(vec![1.0, 0.0])
        );
        assert!(!reopened.has_quality_index());
        assert!(!dir.join(VECTOR_INDEX_QUALITY_FILENAME).exists());
        drop(reopened);

        drop(paired(&dir).finish().unwrap());
        let retried = TwoTierIndex::open(&dir, TwoTierConfig::default()).unwrap();
        assert_eq!(
            retried.fast_vector_for_doc_id("shared").unwrap(),
            Some(vec![0.0, 1.0])
        );
        assert_eq!(
            retried.quality_vector_for_doc_id("shared").unwrap(),
            Some(vec![0.0, 1.0])
        );
    }

    #[test]
    fn finish_avoids_quality_nonce_collisions_across_wrap_and_split_pairs() {
        for (fast_nonce, quality_nonce, expected_nonce) in [(u16::MAX, 1, 2), (7, 8, 9)] {
            for write_quality in [false, true] {
                let dir = temp_index_dir("quality-publication-collision");
                fs::create_dir_all(&dir).expect("create collision fixture");
                let fast_path = dir.join(VECTOR_INDEX_FAST_FILENAME);
                let quality_path = dir.join(VECTOR_INDEX_QUALITY_FILENAME);
                for (path, nonce, vector) in [
                    (&fast_path, fast_nonce, [1.0, 0.0]),
                    (&quality_path, quality_nonce, [0.0, 1.0]),
                ] {
                    let mut writer = VectorIndex::create(path, "incumbent", 2)
                        .expect("fixture writer")
                        .with_publication_nonce(nonce);
                    writer.write_record("shared", &vector).expect("fixture row");
                    writer.finish().expect("publish fixture");
                }

                let mut replacement =
                    TwoTierIndex::create(&dir, TwoTierConfig::default()).expect("builder");
                let quality = [1.0, 0.0];
                replacement
                    .add_record(
                        "shared",
                        &[0.0, 1.0],
                        write_quality.then_some(quality.as_slice()),
                    )
                    .expect("replacement row");
                let built = replacement.finish().expect("publish replacement");
                assert_eq!(built.has_quality_index(), write_quality);
                assert_eq!(
                    VectorIndex::peek_publication_nonce(&fast_path).unwrap(),
                    expected_nonce
                );
                assert_eq!(
                    built.quality_vector_for_doc_id("shared").unwrap(),
                    write_quality.then(|| quality.to_vec())
                );
                if write_quality {
                    // The new fast nonce must differ from OLD quality even
                    // when a new quality tier follows: interruption between
                    // these installs must keep the old tier inadmissible.
                    assert_ne!(expected_nonce, quality_nonce);
                    assert_eq!(
                        VectorIndex::peek_publication_nonce(&quality_path).unwrap(),
                        expected_nonce
                    );
                }
                drop(built);
                let reopened = TwoTierIndex::open(&dir, TwoTierConfig::default()).expect("reopen");
                assert_eq!(reopened.has_quality_index(), write_quality);
                assert_eq!(
                    reopened.quality_vector_for_doc_id("shared").unwrap(),
                    write_quality.then(|| quality.to_vec())
                );
            }
        }
    }

    #[test]
    fn finish_rejects_unreadable_quality_header_before_replacing_fast_or_wal() {
        let dir = temp_index_dir("quality-nonce-header-failure");
        let mut first = TwoTierIndex::create(&dir, TwoTierConfig::default()).expect("builder");
        first
            .add_record("retained", &[1.0, 0.0], Some(&[0.0, 1.0]))
            .expect("original row");
        drop(first.finish().expect("publish original pair"));
        let fast_path = dir.join(VECTOR_INDEX_FAST_FILENAME);
        let quality_path = dir.join(VECTOR_INDEX_QUALITY_FILENAME);
        let wal_path = crate::wal::wal_path_for(&fast_path);
        let mut fast = VectorIndex::open(&fast_path).expect("open incumbent fast");
        fast.append("retained-wal", &[0.0, 1.0]).expect("append");
        drop(fast);
        fs::write(&quality_path, b"retained malformed quality header").expect("corrupt fixture");
        let fast_before = fs::read(&fast_path).unwrap();
        let wal_before = fs::read(&wal_path).unwrap();
        let quality_before = fs::read(&quality_path).unwrap();

        let mut replacement =
            TwoTierIndex::create(&dir, TwoTierConfig::default()).expect("replacement builder");
        replacement
            .add_fast_record("replacement", &[-1.0, 0.0])
            .expect("replacement row");
        assert!(matches!(
            replacement.finish(),
            Err(SearchError::IndexCorrupted { .. })
        ));
        assert_eq!(fs::read(&fast_path).unwrap(), fast_before);
        assert_eq!(fs::read(&wal_path).unwrap(), wal_before);
        assert_eq!(fs::read(&quality_path).unwrap(), quality_before);
        let retained = VectorIndex::open_read_only(&fast_path).expect("preserved fast generation");
        let ids = retained.live_doc_ids().unwrap();
        assert!(ids.contains("retained"));
        assert!(ids.contains("retained-wal"));
        assert!(!ids.contains("replacement"));
    }

    #[test]
    fn finish_stamps_both_tiers_with_one_nonzero_publication_nonce() {
        let dir = temp_index_dir("pair-nonce");
        let mut builder = TwoTierIndex::create(&dir, TwoTierConfig::default()).expect("builder");
        builder
            .add_record("doc-a", &[1.0, 0.0], Some(&[0.0, 1.0]))
            .expect("add doc-a");
        drop(builder.finish().expect("finish pair"));

        let fast_nonce = VectorIndex::peek_publication_nonce(&dir.join(VECTOR_INDEX_FAST_FILENAME))
            .expect("fast nonce");
        let quality_nonce =
            VectorIndex::peek_publication_nonce(&dir.join(VECTOR_INDEX_QUALITY_FILENAME))
                .expect("quality nonce");
        assert_ne!(fast_nonce, 0, "a published pair must carry a real identity");
        assert_eq!(
            fast_nonce, quality_nonce,
            "both tiers share one publication"
        );

        // Republishing advances the shared identity.
        let mut second = TwoTierIndex::create(&dir, TwoTierConfig::default()).expect("builder");
        second
            .add_record("doc-b", &[0.0, 1.0], Some(&[1.0, 0.0]))
            .expect("add doc-b");
        drop(second.finish().expect("finish second pair"));
        let second_nonce =
            VectorIndex::peek_publication_nonce(&dir.join(VECTOR_INDEX_FAST_FILENAME))
                .expect("second fast nonce");
        assert_ne!(second_nonce, fast_nonce);
    }

    /// Rebuilding a live directory must SUPERSEDE the prior generation's WAL,
    /// never adopt it: an acknowledged append from the old generation may not
    /// resurrect inside the freshly built one (bd-zhjv8 finding 1).
    #[test]
    fn finish_over_live_dir_never_adopts_the_prior_generations_wal() {
        let dir = temp_index_dir("rebuild-wal-supersede");
        let mut first = TwoTierIndex::create(&dir, TwoTierConfig::default()).expect("builder");
        first
            .add_record("doc-a", &[1.0, 0.0, 0.0, 0.0], None)
            .expect("add doc-a");
        drop(first.finish().expect("finish first generation"));

        let fast_path = dir.join(VECTOR_INDEX_FAST_FILENAME);
        let mut live = VectorIndex::open(&fast_path).expect("open first generation");
        live.append("ghost", &[0.0, 1.0, 0.0, 0.0])
            .expect("append acknowledged WAL record");
        drop(live);

        let mut second = TwoTierIndex::create(&dir, TwoTierConfig::default()).expect("builder");
        second
            .add_record("doc-b", &[0.0, 0.0, 1.0, 0.0], None)
            .expect("add doc-b");
        drop(second.finish().expect("finish second generation"));

        let rebuilt = VectorIndex::open(&fast_path).expect("open second generation");
        let live_ids = rebuilt.live_doc_ids().expect("live ids");
        assert!(
            !live_ids.contains("ghost"),
            "prior generation's WAL record resurrected into the rebuilt index: {live_ids:?}"
        );
        assert!(live_ids.contains("doc-b"));
        assert_eq!(
            rebuilt.wal_record_count(),
            0,
            "rebuilt generation must start with no adopted WAL"
        );
    }

    #[test]
    fn builder_round_trips_fast_and_quality_records() {
        let dir = temp_index_dir("builder");
        let mut builder = TwoTierIndex::create(&dir, TwoTierConfig::default()).expect("builder");
        builder
            .set_fast_embedder_id("fast-test")
            .set_quality_embedder_id("quality-test");
        builder
            .add_record("doc-a", &[1.0, 0.0, 0.0], Some(&[1.0, 0.0, 0.0]))
            .expect("add doc-a");
        builder
            .add_record("doc-b", &[0.0, 1.0, 0.0], None)
            .expect("add doc-b");

        let index = builder.finish().expect("finish builder");
        assert_eq!(index.doc_count(), 2);
        assert!(index.has_quality_index());
        assert!(index.has_quality_for_index(0));
        assert!(!index.has_quality_for_index(1));
    }

    #[test]
    fn retained_candidate_bounds_include_duplicate_tombstone_and_wal_rows() {
        let dir = temp_index_dir("candidate-bound-physical-rows");
        fs::create_dir_all(&dir).unwrap();
        let fast_path = dir.join(VECTOR_INDEX_FAST_FILENAME);
        write_index_file(
            &fast_path,
            &[
                ("duplicate", &[1.0, 0.0]),
                ("duplicate", &[0.9, 0.1]),
                ("deleted", &[0.8, 0.2]),
            ],
        )
        .unwrap();
        {
            let mut fast = VectorIndex::open(&fast_path).unwrap();
            assert!(fast.soft_delete("deleted").unwrap());
            fast.append("wal-a", &[0.7, 0.3]).unwrap();
            fast.append("wal-b", &[0.6, 0.4]).unwrap();
        }
        let fast_only = TwoTierIndex::open(&dir, TwoTierConfig::default()).unwrap();
        assert_eq!(fast_only.doc_count(), 3);
        assert_eq!(fast_only.fast_candidate_upper_bound(), 5);
        assert_eq!(fast_only.quality_candidate_upper_bound(), None);

        let quality_path = dir.join(VECTOR_INDEX_QUALITY_FILENAME);
        write_index_file(&quality_path, &[("quality-main", &[1.0, 0.0])]).unwrap();
        {
            let mut quality = VectorIndex::open(&quality_path).unwrap();
            quality.append("quality-wal", &[0.5, 0.5]).unwrap();
        }
        let both = TwoTierIndex::open(&dir, TwoTierConfig::default()).unwrap();
        assert_eq!(both.fast_candidate_upper_bound(), 5);
        assert_eq!(both.quality_candidate_upper_bound(), Some(2));
        assert_eq!(
            both.search_fast(&[1.0, 0.0], both.fast_candidate_upper_bound())
                .unwrap()
                .len(),
            3,
            "physical bounds retain tombstones and duplicate IDs instead of claiming live coverage",
        );
        assert_eq!(
            fast_only.quality_candidate_upper_bound(),
            None,
            "an already retained handle must not inspect newly published pathnames"
        );
    }

    #[test]
    fn builder_rejects_inconsistent_fast_dimension() {
        let dir = temp_index_dir("bad-dim");
        let mut builder = TwoTierIndex::create(&dir, TwoTierConfig::default()).expect("builder");
        builder
            .add_fast_record("doc-a", &[1.0, 0.0, 0.0])
            .expect("first record");

        let err = builder
            .add_fast_record("doc-b", &[1.0, 0.0])
            .expect_err("must reject dimension mismatch");
        assert!(matches!(
            err,
            SearchError::DimensionMismatch {
                expected: 3,
                found: 2
            }
        ));
    }

    #[test]
    fn builder_rejected_pair_does_not_publish_a_fast_only_ghost() {
        let dir = temp_index_dir("record-quality-rejection-ghost");
        let mut builder = TwoTierIndex::create(&dir, TwoTierConfig::default()).expect("builder");
        builder
            .add_record("accepted", &[1.0, 0.0], Some(&[1.0, 0.0, 0.0]))
            .expect("accepted pair");
        builder
            .add_record("rejected", &[0.0, 1.0], Some(&[0.0, 1.0]))
            .expect_err("reject inconsistent quality dimension");
        let index = builder.finish().expect("finish after rejecting a document");
        drop(index);

        let reopened = TwoTierIndex::open(&dir, TwoTierConfig::default()).expect("reopen");
        assert_eq!(reopened.doc_count(), 1);
        assert!(reopened.has_quality_for_index(0));
        let hits = reopened
            .search_fast(&[0.0, 1.0], 10)
            .expect("search the persisted accepted corpus");
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].doc_id, "accepted");
    }

    #[test]
    fn builder_duplicate_quality_pair_preserves_independent_tier_admission() {
        let dir = temp_index_dir("record-duplicate-quality-atomic");
        let mut builder = TwoTierIndex::create(&dir, TwoTierConfig::default()).expect("builder");
        builder
            .add_fast_record("original", &[1.0, 0.0])
            .expect("original fast record");
        builder
            .add_quality_record("reserved", &[0.0, 1.0, 0.0])
            .expect("independently supplied quality record");
        let error = builder
            .add_record("reserved", &[0.0, 1.0], Some(&[1.0, 0.0, 0.0]))
            .expect_err("the paired write cannot replace an existing quality record");
        assert!(matches!(error, SearchError::InvalidConfig { field, .. } if field == "doc_id"));

        builder
            .add_fast_record("reserved", &[0.0, 1.0])
            .expect("a rejected pair must leave the fast identifier available");
        let index = builder.finish().expect("finish independent tier records");
        let hits = index.search_fast(&[0.0, 1.0], 1).expect("search reserved");
        assert_eq!(hits[0].doc_id, "reserved");
        let quality = index
            .quality_scores_for_hits(&[0.0, 1.0, 0.0], &hits)
            .expect("retain the original quality vector");
        assert_eq!(quality, vec![Some(1.0)]);
    }

    #[test]
    fn builder_invalid_quality_records_preserve_existing_generation() {
        let malformed: [(&str, &[f32]); 6] = [
            ("zero", &[0.0, 0.0]),
            ("nan", &[f32::NAN, 1.0]),
            ("infinite", &[f32::INFINITY, 1.0]),
            ("f16-overflow", &[70_000.0, 1.0]),
            ("f16-underflow", &[1.0e-9, 0.0]),
            ("empty", &[]),
        ];
        for (case, quality) in malformed {
            let dir = temp_index_dir(&format!("invalid-quality-preserves-generation-{case}"));
            let mut original = TwoTierIndex::create(&dir, TwoTierConfig::default()).unwrap();
            original
                .add_record("retained", &[1.0, 0.0], Some(&[0.0, 1.0]))
                .unwrap();
            drop(original.finish().unwrap());
            let paths = [VECTOR_INDEX_FAST_FILENAME, VECTOR_INDEX_QUALITY_FILENAME]
                .map(|name| dir.join(name));
            let before = paths.each_ref().map(|path| fs::read(path).unwrap());

            let mut replacement = TwoTierIndex::create(&dir, TwoTierConfig::default()).unwrap();
            let error = replacement
                .add_record("refused", &[0.0, 1.0], Some(quality))
                .expect_err("refuse invalid quality before buffering either tier");
            assert!(matches!(error, SearchError::InvalidConfig { .. }), "{case}");
            replacement
                .finish()
                .expect_err("a refused pair leaves no replacement to publish");

            for (path, bytes) in paths.iter().zip(before) {
                assert_eq!(
                    fs::read(path).unwrap(),
                    bytes,
                    "{case}: failure preparing quality must preserve both published tiers",
                );
            }
            let index = TwoTierIndex::open(&dir, TwoTierConfig::default()).unwrap();
            assert!(
                index.has_quality_index(),
                "{case}: preserve quality admission"
            );
            let hits = index.search_fast(&[1.0, 0.0], 10).unwrap();
            assert_eq!(hits.len(), 1, "{case}");
            assert_eq!(hits[0].doc_id, "retained", "{case}");
        }
    }

    #[test]
    fn builder_validates_identifier_byte_length_before_reserving_tier_dimensions() {
        let dir = temp_index_dir("record-id-byte-length");
        let mut builder = TwoTierIndex::create(&dir, TwoTierConfig::default()).unwrap();
        let prefix = "é".repeat(usize::from(u16::MAX) / 2);
        let oversized = format!("{prefix}é");
        let boundary = format!("{prefix}a");
        let refused = builder.add_record(oversized, &[1.0], Some(&[1.0]));
        assert!(matches!(
            refused,
            Err(SearchError::InvalidConfig { field, value, .. })
                if field == "doc_id" && value.len() == usize::from(u16::MAX) + 1
        ));

        builder
            .add_record(&boundary, &[1.0, 0.0], Some(&[0.0, 1.0, 0.0]))
            .expect("valid byte boundary and independently established tier dimensions");
        drop(builder.finish().unwrap());
        let reopened = TwoTierIndex::open(&dir, TwoTierConfig::default()).unwrap();
        let hits = reopened.search_fast(&[1.0, 0.0], 2).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].doc_id, boundary);
        assert_eq!(
            reopened
                .quality_scores_for_hits(&[0.0, 1.0, 0.0], &hits)
                .unwrap(),
            vec![Some(1.0)]
        );
    }

    #[test]
    fn builder_invalid_numeric_records_leave_identifiers_and_dimensions_available() {
        let malformed: [(&str, &[f32]); 8] = [
            ("zero", &[0.0, 0.0]),
            ("nan", &[f32::NAN, 1.0]),
            ("infinite", &[f32::INFINITY, 1.0]),
            ("overflow", &[f32::MAX, f32::MAX]),
            ("underflow", &[f32::MIN_POSITIVE, f32::MIN_POSITIVE]),
            ("f16-overflow", &[70_000.0, 1.0]),
            ("f16-underflow", &[1.0e-9, 0.0]),
            ("empty", &[]),
        ];
        for (case, embedding) in malformed {
            for route in ["fast", "quality", "pair-fast", "pair-quality"] {
                let dir = temp_index_dir(&format!("record-numeric-admission-{route}-{case}"));
                let mut builder = TwoTierIndex::create(&dir, TwoTierConfig::default()).unwrap();
                let rejected = match route {
                    "fast" => builder.add_fast_record("retried", embedding),
                    "quality" => builder.add_quality_record("retried", embedding),
                    "pair-fast" => builder.add_record("retried", embedding, Some(&[1.0, 0.0])),
                    _ => builder.add_record("retried", &[1.0, 0.0], Some(embedding)),
                };
                assert!(
                    matches!(rejected, Err(SearchError::InvalidConfig { .. })),
                    "{route}/{case}: {rejected:?}"
                );
                // Different dimensions expose accidental shape reservation;
                // the same ID exposes a partially accepted paired record.
                builder
                    .add_record("retried", &[0.0, 1.0, 0.0], Some(&[1.0, 0.0, 0.0, 0.0]))
                    .expect("a refused record must leave both tiers unchanged");
                drop(builder.finish().expect("valid retry must persist"));
                let reopened = TwoTierIndex::open(&dir, TwoTierConfig::default()).unwrap();
                assert_eq!(reopened.doc_count(), 1);
                let hits = reopened.search_fast(&[0.0, 1.0, 0.0], 10).unwrap();
                assert_eq!(hits.len(), 1);
                assert_eq!(hits[0].doc_id, "retried");
                assert_eq!(
                    reopened
                        .quality_scores_for_hits(&[1.0, 0.0, 0.0, 0.0], &hits)
                        .unwrap(),
                    vec![Some(1.0)]
                );
            }
        }
    }

    #[cfg(feature = "ann")]
    #[test]
    fn ann_sidecar_is_created_when_threshold_is_met() {
        let dir = temp_index_dir("ann-enabled");
        fs::create_dir_all(&dir).expect("create temp dir");

        let fast_path = dir.join(VECTOR_INDEX_FAST_FILENAME);
        write_index_file(
            &fast_path,
            &[
                ("doc-a", &[1.0, 0.0, 0.0, 0.0]),
                ("doc-b", &[0.0, 1.0, 0.0, 0.0]),
                ("doc-c", &[0.0, 0.0, 1.0, 0.0]),
            ],
        )
        .expect("write fast index");

        let config = TwoTierConfig {
            hnsw_threshold: 1,
            hnsw_ef_search: 32,
            ..TwoTierConfig::default()
        };
        let index = TwoTierIndex::open(&dir, config).expect("open with ann");
        assert!(index.has_fast_ann());
        assert!(dir.join(VECTOR_ANN_FAST_FILENAME).exists());

        let hits = index
            .search_fast(&[1.0, 0.0, 0.0, 0.0], 1)
            .expect("ann search");
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].doc_id, "doc-a");
    }

    #[cfg(feature = "ann")]
    #[test]
    fn ann_wal_merge_matches_canonical_resolution_before_and_after_post_build_tombstone() {
        use crate::wal::WalEntry;

        let dir = temp_index_dir("ann-wal-canonical-resolution");
        fs::create_dir_all(&dir).expect("create temp dir");
        let fast_path = dir.join(VECTOR_INDEX_FAST_FILENAME);
        write_index_file(
            &fast_path,
            &[
                ("doc-a", &[1.0, 0.0]),
                ("doc-b", &[0.8, 0.6]),
                ("doc-c", &[0.0, 1.0]),
                ("doc-delete", &[-1.0, 0.0]),
            ],
        )
        .expect("write fast index");

        let config = TwoTierConfig {
            hnsw_threshold: 1,
            hnsw_ef_search: 32,
            ..TwoTierConfig::default()
        };
        let mut index = TwoTierIndex::open(&dir, config.clone()).expect("open ANN index");
        assert!(index.has_fast_ann());

        // Model the crash-recovery window in which a durable WAL update exists
        // but its best-effort main-slab tombstone did not land. Include a
        // repeated WAL identity to exercise the canonical post-rank dedup rule.
        let wal_entries = vec![
            WalEntry {
                doc_id: "doc-a".into(),
                doc_id_hash: crate::fnv1a_hash(b"doc-a"),
                embedding: vec![-1.0, 0.0],
            },
            WalEntry {
                doc_id: "doc-a".into(),
                doc_id_hash: crate::fnv1a_hash(b"doc-a"),
                embedding: vec![0.2, 0.979_795_9],
            },
            WalEntry {
                doc_id: "doc-new".into(),
                doc_id_hash: crate::fnv1a_hash(b"doc-new"),
                embedding: vec![0.95, 0.312_249_9],
            },
        ];
        let fast_tier = index
            .fast_tier_mut_for_test()
            .expect("path-opened fast tier");
        fast_tier.wal_entries.extend(wal_entries.clone());

        let query = [1.0_f32, 0.0];
        let assert_canonical = |index: &TwoTierIndex, label: &str| {
            let expected = index
                .fast_tier()
                .search_top_k(&query, 10, None)
                .expect("canonical main plus WAL search");
            let actual = index.search_fast(&query, 10).expect("ANN plus WAL search");
            let expected_identity: Vec<_> = expected
                .iter()
                .map(|hit| (hit.doc_id.clone(), hit.index))
                .collect();
            let actual_identity: Vec<_> = actual
                .iter()
                .map(|hit| (hit.doc_id.clone(), hit.index))
                .collect();
            assert_eq!(
                actual_identity, expected_identity,
                "{label}: ANN and exact search must resolve the same public identities"
            );

            let unique_ids: HashSet<_> = actual.iter().map(|hit| hit.doc_id.as_str()).collect();
            assert_eq!(
                unique_ids.len(),
                actual.len(),
                "{label}: public results must not contain duplicate document IDs"
            );
            let doc_a = actual
                .iter()
                .find(|hit| hit.doc_id == "doc-a")
                .expect("WAL doc-a remains searchable");
            assert!(
                usize::try_from(doc_a.index).expect("u32 fits usize")
                    >= index.fast_tier().record_count(),
                "{label}: WAL doc-a must supersede the stale main-slab version"
            );
        };

        assert_canonical(&index, "normal ANN");
        assert_eq!(index.ann_fallback_count(), 0);

        // A post-build tombstone must happen through the writer role between
        // reader-tier opens. Reopening refreshes the ANN sidecar against the
        // live main rows, then the resident WAL must still merge through the
        // same resolver.
        drop(index);
        let mut writer =
            VectorIndex::open_writer(&fast_path).expect("writer opens after reader drops");
        assert!(
            writer
                .soft_delete("doc-delete")
                .expect("post-build tombstone")
        );
        drop(writer);
        let mut index = TwoTierIndex::open(&dir, config).expect("reopen ANN index after tombstone");
        index
            .fast_tier_mut_for_test()
            .expect("reopened path-opened fast tier")
            .wal_entries
            .extend(wal_entries);
        assert!(
            !index
                .search_fast(&query, 10)
                .expect("refreshed ANN search")
                .iter()
                .any(|hit| hit.doc_id == "doc-delete"),
            "the writer-role tombstone must survive the reader reopen"
        );
        assert_canonical(&index, "post-build tombstone");
        assert_eq!(
            index.ann_fallback_count(),
            0,
            "a sidecar refreshed for the tombstone must not report stale-graph fallback"
        );
    }

    #[cfg(feature = "ann")]
    #[test]
    fn ann_wal_superseded_top_hit_yields_the_live_winner_through_post_build_tombstone() {
        use crate::wal::WalEntry;

        let dir = temp_index_dir("ann-wal-shadowed-top");
        fs::create_dir_all(&dir).expect("create temp dir");
        let fast_path = dir.join(VECTOR_INDEX_FAST_FILENAME);
        write_index_file(
            &fast_path,
            &[
                ("doc-a", &[0.9, 0.435_889_9]),
                ("doc-b", &[0.8, -0.6]),
                ("doc-tombstone", &[0.0, 1.0]),
            ],
        )
        .expect("write fast index");
        let config = TwoTierConfig {
            hnsw_threshold: 1,
            hnsw_ef_search: 32,
            ..TwoTierConfig::default()
        };
        let mut index = TwoTierIndex::open(&dir, config.clone()).expect("open ANN index");
        let wal_entry = WalEntry {
            doc_id: "doc-a".into(),
            doc_id_hash: crate::fnv1a_hash(b"doc-a"),
            embedding: vec![-1.0, 0.0],
        };
        let fast_tier = index
            .fast_tier_mut_for_test()
            .expect("path-opened fast tier");
        fast_tier.wal_entries.push(wal_entry.clone());

        let ids = |hits: Vec<VectorHit>| {
            hits.iter()
                .map(|hit| hit.doc_id.as_str().to_owned())
                .collect::<Vec<_>>()
        };
        // doc-a's main row is superseded, so the live doc-b takes its slot;
        // doc-a's WAL version (-1.0) ranks below it.
        let normal_query = [1.0_f32, 0.0];
        assert_eq!(
            ids(index
                .fast_tier()
                .search_top_k(&normal_query, 1, None)
                .expect("canonical normal search")),
            ["doc-b"],
            "exact search excludes the superseded main row before selection"
        );
        assert_eq!(
            ids(index
                .search_fast(&normal_query, 1)
                .expect("normal ANN search")),
            ["doc-b"],
            "ANN must agree with exact search when its winner is superseded"
        );
        assert_eq!(index.ann_fallback_count(), 0);

        drop(index);
        let mut writer =
            VectorIndex::open_writer(&fast_path).expect("writer opens after reader drops");
        assert!(
            writer
                .soft_delete("doc-tombstone")
                .expect("post-build tombstone")
        );
        drop(writer);
        let mut index = TwoTierIndex::open(&dir, config).expect("reopen ANN index after tombstone");
        index
            .fast_tier_mut_for_test()
            .expect("reopened path-opened fast tier")
            .wal_entries
            .push(wal_entry);
        // doc-tombstone is deleted and doc-a's main row superseded, so doc-a's
        // WAL version (0.0) outranks doc-b (-0.6).
        let tombstone_query = [0.0_f32, 1.0];
        assert_eq!(
            ids(index
                .fast_tier()
                .search_top_k(&tombstone_query, 1, None)
                .expect("canonical tombstone search")),
            ["doc-a"],
            "exact search returns the WAL version of the superseded winner"
        );
        assert_eq!(
            ids(index
                .search_fast(&tombstone_query, 1)
                .expect("refreshed ANN search")),
            ["doc-a"],
            "the refreshed ANN path agrees with exact search after tombstoning"
        );
        assert_eq!(
            index.ann_fallback_count(),
            0,
            "a sidecar refreshed for the tombstone must not report stale-graph fallback"
        );
    }

    #[cfg(feature = "ann")]
    #[test]
    fn ann_two_tier_duplicate_main_ids_consume_physical_top_k_slots() {
        let dir = temp_index_dir("ann-duplicate-main-top-k");
        fs::create_dir_all(&dir).expect("create temp dir");
        let fast_path = dir.join(VECTOR_INDEX_FAST_FILENAME);
        write_index_file(
            &fast_path,
            &[
                ("duplicate", &[1.0, 0.0]),
                ("duplicate", &[0.95, 0.312_249_9]),
                ("lower-unique", &[0.8, 0.6]),
            ],
        )
        .expect("write duplicate-ID fast index");
        let config = TwoTierConfig {
            hnsw_threshold: 1,
            hnsw_ef_search: 32,
            ..TwoTierConfig::default()
        };
        let index = TwoTierIndex::open(&dir, config).expect("open ANN index");
        let query = [1.0_f32, 0.0];
        let expected = index
            .fast_tier()
            .search_top_k(&query, 2, None)
            .expect("canonical duplicate-ID search");
        let actual = index
            .search_fast(&query, 2)
            .expect("ANN duplicate-ID search");

        assert_eq!(expected.len(), 1);
        assert_eq!(actual, expected);
        assert_eq!(actual[0].doc_id, "duplicate");
        assert!(
            actual.iter().all(|hit| hit.doc_id != "lower-unique"),
            "requesting k=2 must not overfetch and backfill a third physical row"
        );
    }

    #[cfg(feature = "ann")]
    #[test]
    fn ann_is_skipped_below_threshold() {
        let dir = temp_index_dir("ann-disabled");
        fs::create_dir_all(&dir).expect("create temp dir");

        let fast_path = dir.join(VECTOR_INDEX_FAST_FILENAME);
        write_index_file(
            &fast_path,
            &[("doc-a", &[1.0, 0.0]), ("doc-b", &[0.0, 1.0])],
        )
        .expect("write fast index");

        let config = TwoTierConfig {
            hnsw_threshold: 10_000,
            ..TwoTierConfig::default()
        };
        let index = TwoTierIndex::open(&dir, config).expect("open");
        assert!(!index.has_fast_ann());
        assert!(!dir.join(VECTOR_ANN_FAST_FILENAME).exists());
    }

    // ── Error paths ──────────────────────────────────────────────────

    #[test]
    fn open_returns_index_not_found_when_no_fast_or_fallback() {
        let dir = temp_index_dir("missing");
        fs::create_dir_all(&dir).expect("create temp dir");
        let error = TwoTierIndex::open(&dir, TwoTierConfig::default()).unwrap_err();
        let paths = match &error {
            SearchError::IndexCandidatesNotFound { paths } => paths.as_slice(),
            _ => &[],
        };
        let expected_paths = [
            dir.join(VECTOR_INDEX_FAST_FILENAME),
            dir.join(VECTOR_INDEX_FALLBACK_FILENAME),
        ];
        assert_eq!(
            paths,
            expected_paths.as_slice(),
            "unexpected error variant: {error:?}"
        );
        let message = error.to_string();
        assert!(message.contains(VECTOR_INDEX_FAST_FILENAME));
        assert!(message.contains(VECTOR_INDEX_FALLBACK_FILENAME));
    }

    #[test]
    fn open_with_paths_supports_consumer_owned_filenames() {
        let dir = temp_index_dir("explicit-paths");
        fs::create_dir_all(&dir).expect("create temp dir");
        let fast_path = dir.join("index-fnv1a-384.fsvi");
        let quality_path = dir.join("index-minilm-384.fsvi");
        write_index_file(
            &fast_path,
            &[("doc-a", &[1.0, 0.0]), ("doc-b", &[0.0, 1.0])],
        )
        .expect("write custom fast index");
        write_index_file(
            &quality_path,
            &[("doc-a", &[0.5, 0.5]), ("doc-b", &[1.0, 0.0])],
        )
        .expect("write custom quality index");

        let paths = TwoTierIndexPaths::new(&fast_path).with_quality_index(&quality_path);
        let index = TwoTierIndex::open_with_paths(&paths, TwoTierConfig::default())
            .expect("open custom two-tier paths");

        assert_eq!(paths.fast_index(), fast_path);
        assert_eq!(paths.quality_index(), Some(quality_path.as_path()));
        assert!(index.has_quality_index());
        assert_eq!(index.doc_count(), 2);
        assert_eq!(index.fast_embedder_id(), "test");
        assert_eq!(index.fast_embedder_revision(), "");
        assert_eq!(index.quality_embedder_id(), Some("test"));
        assert_eq!(index.quality_embedder_revision(), Some(""));
        assert_eq!(index.fast_index_path(), fast_path);
        assert_eq!(index.quality_index_path(), Some(quality_path.as_path()));
        assert!(!dir.join(VECTOR_INDEX_FAST_FILENAME).exists());
        assert!(!dir.join(VECTOR_INDEX_QUALITY_FILENAME).exists());

        let hits = index.search_fast(&[1.0, 0.0], 2).expect("search fast");
        let quality_scores = index
            .quality_scores_for_hits(&[1.0, 0.0], &hits)
            .expect("score quality tier");
        assert_eq!(quality_scores.len(), hits.len());
        assert!(quality_scores.iter().all(Option::is_some));
    }

    #[test]
    fn open_with_paths_supports_custom_fast_only_without_copying() {
        let dir = temp_index_dir("explicit-fast-only");
        fs::create_dir_all(&dir).expect("create temp dir");
        let fast_path = dir.join("index-fnv1a-384.fsvi");
        write_index_file(&fast_path, &[("doc-a", &[1.0, 0.0])]).expect("write custom fast index");

        let paths = TwoTierIndexPaths::new(&fast_path);
        let index = TwoTierIndex::open_with_paths(&paths, TwoTierConfig::default())
            .expect("open custom fast-only path");

        assert_eq!(index.fast_index_path(), fast_path);
        assert_eq!(index.quality_index_path(), None);
        assert!(!index.has_quality_index());
        assert!(!dir.join(VECTOR_INDEX_FAST_FILENAME).exists());
        assert!(!dir.join(VECTOR_INDEX_FALLBACK_FILENAME).exists());
        assert!(!dir.join(VECTOR_INDEX_QUALITY_FILENAME).exists());
    }

    #[test]
    fn open_with_paths_reports_the_explicit_missing_path() {
        let dir = temp_index_dir("explicit-missing");
        fs::create_dir_all(&dir).expect("create temp dir");
        let missing_path = dir.join("index-custom.fsvi");
        let paths = TwoTierIndexPaths::new(&missing_path);

        let error = TwoTierIndex::open_with_paths(&paths, TwoTierConfig::default()).unwrap_err();
        assert!(
            matches!(
                error,
                SearchError::IndexNotFound { ref path } if path == &missing_path
            ),
            "expected exact explicit path, got {error:?}"
        );
    }

    #[test]
    fn open_with_paths_reports_an_explicit_missing_quality_path() {
        let dir = temp_index_dir("explicit-missing-quality");
        fs::create_dir_all(&dir).expect("create temp dir");
        let fast_path = dir.join("index-fnv1a-384.fsvi");
        let missing_quality_path = dir.join("index-minilm-384.fsvi");
        write_index_file(&fast_path, &[("doc-a", &[1.0, 0.0])]).expect("write custom fast index");
        let paths = TwoTierIndexPaths::new(&fast_path).with_quality_index(&missing_quality_path);

        let error = TwoTierIndex::open_with_paths(&paths, TwoTierConfig::default()).unwrap_err();
        assert!(
            matches!(
                error,
                SearchError::IndexNotFound { ref path } if path == &missing_quality_path
            ),
            "expected exact missing quality path, got {error:?}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn explicit_fast_final_symlink_to_distinct_target_is_rejected() {
        use std::os::unix::fs::symlink;

        let dir = temp_index_dir("explicit-fast-distinct-symlink");
        fs::create_dir_all(&dir).expect("create temp dir");
        let target_path = dir.join("target.fsvi");
        let symlink_path = dir.join("index-fast.fsvi");
        write_index_file(&target_path, &[("doc-a", &[1.0, 0.0])])
            .expect("write distinct fast target");
        symlink(&target_path, &symlink_path).expect("create fast final symlink");

        let error = TwoTierIndex::open_with_paths(
            &TwoTierIndexPaths::new(&symlink_path),
            TwoTierConfig::default(),
        )
        .expect_err("a distinct-target final symlink must be rejected");

        assert!(
            matches!(
                error,
                SearchError::InvalidConfig { ref field, .. } if field == "index_paths"
            ),
            "unexpected final-symlink error: {error:?}"
        );
        assert_eq!(
            fs::read(&target_path).expect("read preserved target"),
            fs::read(&symlink_path).expect("read through preserved symlink")
        );
    }

    #[cfg(unix)]
    #[test]
    fn explicit_dangling_fast_final_symlink_is_rejected_as_configuration() {
        use std::os::unix::fs::symlink;

        let dir = temp_index_dir("explicit-fast-dangling-symlink");
        fs::create_dir_all(&dir).expect("create temp dir");
        let missing_target = dir.join("missing-target.fsvi");
        let symlink_path = dir.join("index-fast.fsvi");
        symlink(&missing_target, &symlink_path).expect("create dangling fast symlink");

        let error = TwoTierIndex::open_with_paths(
            &TwoTierIndexPaths::new(&symlink_path),
            TwoTierConfig::default(),
        )
        .expect_err("a dangling final symlink must be rejected");

        assert!(
            matches!(
                error,
                SearchError::InvalidConfig { ref field, .. } if field == "index_paths"
            ),
            "unexpected dangling-symlink error: {error:?}"
        );
        assert!(!missing_target.exists());
        assert!(fs::symlink_metadata(&symlink_path).is_ok());
    }

    #[cfg(feature = "ann")]
    #[test]
    fn explicit_ann_paths_are_inspectable() {
        let fast_index = PathBuf::from("index-fast.fsvi");
        let quality_index = PathBuf::from("index-quality.fsvi");
        let fast_ann = PathBuf::from("index-fast.hnsw");
        let paths = TwoTierIndexPaths::new(&fast_index)
            .with_quality_index(&quality_index)
            .with_fast_ann(&fast_ann);

        assert_eq!(paths.fast_index(), fast_index);
        assert_eq!(paths.quality_index(), Some(quality_index.as_path()));
        assert_eq!(paths.fast_ann(), Some(fast_ann.as_path()));
    }

    #[cfg(feature = "ann")]
    #[test]
    fn explicit_path_roles_must_not_alias() {
        let cases = [
            TwoTierIndexPaths::new("fast.fsvi").with_quality_index("fast.fsvi"),
            TwoTierIndexPaths::new("fast.fsvi").with_fast_ann("fast.fsvi"),
            TwoTierIndexPaths::new("fast.fsvi")
                .with_quality_index("quality.fsvi")
                .with_fast_ann("quality.fsvi"),
        ];

        for paths in cases {
            let error = validate_index_paths(&paths).expect_err("aliased roles must be rejected");
            assert!(
                matches!(
                    error,
                    SearchError::InvalidConfig { ref field, .. } if field == "index_paths"
                ),
                "unexpected alias error: {error:?}"
            );
        }
    }

    #[cfg(feature = "ann")]
    #[test]
    fn custom_ann_path_builds_without_creating_a_conventional_sidecar() {
        let dir = temp_index_dir("explicit-custom-ann");
        fs::create_dir_all(&dir).expect("create temp dir");
        let fast_path = dir.join("index-fnv1a-4.fsvi");
        let fast_ann_path = dir.join("index-fnv1a-4.hnsw");
        write_index_file(
            &fast_path,
            &[
                ("doc-a", &[1.0, 0.0, 0.0, 0.0]),
                ("doc-b", &[0.0, 1.0, 0.0, 0.0]),
            ],
        )
        .expect("write custom fast index");
        let paths = TwoTierIndexPaths::new(&fast_path).with_fast_ann(&fast_ann_path);
        let config = TwoTierConfig {
            hnsw_threshold: 1,
            ..TwoTierConfig::default()
        };

        let index =
            TwoTierIndex::open_with_paths(&paths, config).expect("open and build custom ANN");

        assert!(index.has_fast_ann());
        assert!(fast_ann_path.exists());
        assert!(!dir.join(VECTOR_ANN_FAST_FILENAME).exists());
    }

    #[cfg(feature = "ann")]
    #[test]
    fn native_custom_ann_reopen_does_not_materialize_a_missing_save_lock() {
        let dir = temp_index_dir("explicit-native-ann-read-only-reopen");
        fs::create_dir_all(&dir).expect("create temp dir");
        let fast_path = dir.join("index-fnv1a-4.fsvi");
        let fast_ann_path = dir.join("index-fnv1a-4.hnsw");
        write_index_file(
            &fast_path,
            &[
                ("doc-a", &[1.0, 0.0, 0.0, 0.0]),
                ("doc-b", &[0.0, 1.0, 0.0, 0.0]),
            ],
        )
        .expect("write custom fast index");
        let paths = TwoTierIndexPaths::new(&fast_path).with_fast_ann(&fast_ann_path);
        let config = TwoTierConfig {
            hnsw_threshold: 1,
            ..TwoTierConfig::default()
        };
        let first = TwoTierIndex::open_with_paths(&paths, config.clone())
            .expect("build custom ANN sidecar");
        assert!(first.has_fast_ann());
        load_native_ann_sidecar(&fast_ann_path, first.fast_tier());
        drop(first);

        let lock_path =
            crate::hnsw::hnsw_save_lock_artifact_path(&fast_ann_path).expect("lock path");
        let retained_lock = lock_path.with_extension("lock.retained-for-native-reopen");
        fs::rename(&lock_path, &retained_lock).expect("retain lock under a non-active name");
        assert!(!lock_path.exists());
        assert!(retained_lock.exists());

        let reopened =
            TwoTierIndex::open_with_paths(&paths, config).expect("native read-only-style reopen");
        assert!(reopened.has_fast_ann());
        assert!(
            !lock_path.exists(),
            "a native-valid reopen must not require or recreate a writable save lock"
        );
        assert!(retained_lock.exists());
    }

    #[cfg(feature = "ann")]
    #[test]
    fn custom_ann_save_creates_a_missing_parent_and_reopens_natively() {
        let dir = temp_index_dir("explicit-custom-ann-missing-parent");
        fs::create_dir_all(&dir).expect("create temp dir");
        let fast_path = dir.join("index-fnv1a-4.fsvi");
        let fast_ann_path = dir
            .join("consumer-owned")
            .join("ann")
            .join("index-fnv1a-4.hnsw");
        write_index_file(
            &fast_path,
            &[
                ("doc-a", &[1.0, 0.0, 0.0, 0.0]),
                ("doc-b", &[0.0, 1.0, 0.0, 0.0]),
            ],
        )
        .expect("write custom fast index");
        assert!(!fast_ann_path.parent().expect("ANN parent").exists());
        let paths = TwoTierIndexPaths::new(&fast_path).with_fast_ann(&fast_ann_path);
        let config = TwoTierConfig {
            hnsw_threshold: 1,
            ..TwoTierConfig::default()
        };

        let first = TwoTierIndex::open_with_paths(&paths, config.clone())
            .expect("build ANN below a newly created custom parent");
        assert!(first.has_fast_ann());
        load_native_ann_sidecar(&fast_ann_path, first.fast_tier());
        drop(first);

        let reopened =
            TwoTierIndex::open_with_paths(&paths, config).expect("native custom ANN reopen");
        assert!(reopened.has_fast_ann());
        load_native_ann_sidecar(&fast_ann_path, reopened.fast_tier());
        assert!(!dir.join(VECTOR_ANN_FAST_FILENAME).exists());
    }

    #[cfg(feature = "ann")]
    #[test]
    fn custom_two_tier_ann_path_reopens_through_its_native_sidecar() {
        let dir = temp_index_dir("explicit-custom-two-tier-ann");
        fs::create_dir_all(&dir).expect("create temp dir");
        let fast_path = dir.join("index-fnv1a-4.fsvi");
        let quality_path = dir.join("index-minilm-4.fsvi");
        let fast_ann_path = dir.join("index-fnv1a-4.hnsw");
        let rows = [
            ("doc-a", &[1.0, 0.0, 0.0, 0.0][..]),
            ("doc-b", &[0.0, 1.0, 0.0, 0.0][..]),
            ("doc-c", &[0.0, 0.0, 1.0, 0.0][..]),
        ];
        write_index_file(&fast_path, &rows).expect("write custom fast index");
        write_index_file(&quality_path, &rows).expect("write custom quality index");
        let paths = TwoTierIndexPaths::new(&fast_path)
            .with_quality_index(&quality_path)
            .with_fast_ann(&fast_ann_path);
        let config = TwoTierConfig {
            hnsw_threshold: 1,
            ..TwoTierConfig::default()
        };

        let first = TwoTierIndex::open_with_paths(&paths, config.clone())
            .expect("build the custom fast ANN tier");
        assert!(first.has_fast_ann());
        assert!(first.has_quality_index());
        load_native_ann_sidecar(&fast_ann_path, first.fast_tier());
        let fast_metadata = fs::read(&fast_ann_path).expect("read fast ANN metadata");
        drop(first);

        let reopened =
            TwoTierIndex::open_with_paths(&paths, config).expect("reopen the custom ANN tier");
        assert!(reopened.has_fast_ann());
        load_native_ann_sidecar(&fast_ann_path, reopened.fast_tier());
        assert_eq!(
            fs::read(&fast_ann_path).expect("reread fast ANN metadata"),
            fast_metadata,
            "native reopen must not republish fast ANN metadata"
        );
        assert!(!dir.join(VECTOR_ANN_FAST_FILENAME).exists());
    }

    #[cfg(feature = "ann")]
    #[test]
    fn a_quality_tier_at_the_ann_threshold_gets_no_graph() {
        // No search reads an ann-lane quality graph, so one would be built,
        // persisted and held for nothing (bd-ckddr): opening a two-tier
        // directory whose quality tier meets the threshold builds the fast
        // tier's graph alone.
        let dir = temp_index_dir("ann-quality-tier-no-graph");
        fs::create_dir_all(&dir).expect("create temp dir");
        let rows = [
            ("doc-a", &[1.0, 0.0, 0.0, 0.0][..]),
            ("doc-b", &[0.0, 1.0, 0.0, 0.0][..]),
            ("doc-c", &[0.0, 0.0, 1.0, 0.0][..]),
        ];
        write_index_file(&dir.join(VECTOR_INDEX_FAST_FILENAME), &rows).expect("write fast index");
        write_index_file(&dir.join(VECTOR_INDEX_QUALITY_FILENAME), &rows)
            .expect("write quality index");
        let config = TwoTierConfig {
            hnsw_threshold: 1,
            ..TwoTierConfig::default()
        };

        let index = TwoTierIndex::open(&dir, config).expect("open both tiers with ann");
        assert!(index.has_quality_index());
        assert!(index.has_fast_ann());
        assert!(dir.join(VECTOR_ANN_FAST_FILENAME).exists());
        let quality_graph_files = fs::read_dir(&dir)
            .expect("list index directory")
            .map(|entry| entry.expect("directory entry").file_name())
            .filter(|name| name.to_string_lossy().starts_with("vector.quality.hnsw"))
            .count();
        assert_eq!(quality_graph_files, 0, "a quality tier gets no ANN graph");
    }

    #[cfg(feature = "ann")]
    #[test]
    fn ann_persistence_revalidation_rejects_new_save_lock_alias() {
        let dir = temp_index_dir("ann-save-lock-alias-race");
        fs::create_dir_all(&dir).expect("create temp dir");
        let fast_path = dir.join("index-fast.fsvi");
        let missing_quality_path = dir.join("quality-will-alias-lock.fsvi");
        let ann_path = dir.join("index-fast.hnsw");
        write_index_file(&fast_path, &[("doc-a", &[1.0, 0.0])]).expect("write fast index");
        let paths = TwoTierIndexPaths::new(&fast_path)
            .with_quality_index(&missing_quality_path)
            .with_fast_ann(&ann_path);

        validate_ann_persistence_paths(&paths)
            .expect("initial roles and materialized save lock are distinct");
        let lock_path =
            crate::hnsw::hnsw_save_lock_artifact_path(&ann_path).expect("derive save-lock path");
        fs::hard_link(&lock_path, &missing_quality_path)
            .expect("inject a configured-role alias to the materialized save lock");

        let error = validate_ann_persistence_paths(&paths)
            .expect_err("complete immediate pre-save validation must reject the new lock alias");
        assert!(
            matches!(
                error,
                SearchError::InvalidConfig { ref field, .. } if field == "index_paths"
            ),
            "unexpected save-lock alias error: {error:?}"
        );
        assert!(
            crate::file_identity::is_same_file(&lock_path, &missing_quality_path)
                .expect("compare injected save-lock alias")
        );
    }

    #[cfg(all(feature = "ann", unix))]
    #[test]
    fn fresh_ann_save_revalidates_paths_after_an_alias_race() {
        use std::cell::Cell;

        let dir = temp_index_dir("ann-fresh-save-alias-race");
        fs::create_dir_all(&dir).expect("create temp dir");
        let fast_path = dir.join("index-fnv1a-4.fsvi");
        let ann_path = dir.join("index-fnv1a-4.hnsw");
        write_index_file(
            &fast_path,
            &[
                ("doc-a", &[1.0, 0.0, 0.0, 0.0]),
                ("doc-b", &[0.0, 1.0, 0.0, 0.0]),
            ],
        )
        .expect("write custom fast index");
        let original = fs::read(&fast_path).expect("read original FSVI");
        let vector_index = VectorIndex::open(&fast_path).expect("open custom fast index");
        let paths = TwoTierIndexPaths::new(&fast_path).with_fast_ann(&ann_path);
        validate_index_paths(&paths).expect("paths start distinct");
        let save_called = Cell::new(false);
        let config = TwoTierConfig {
            hnsw_threshold: 1,
            ..TwoTierConfig::default()
        };

        let ann = maybe_load_or_build_ann_with_save(
            &vector_index,
            &ann_path,
            1,
            &config,
            "fast",
            || {
                fs::hard_link(&fast_path, &ann_path).expect("inject hardlink alias before save");
                validate_ann_persistence_paths(&paths)
            },
            |_, _| {
                save_called.set(true);
                Ok(())
            },
        )
        .expect("keep freshly built ANN in memory after rejected persistence");

        assert!(
            !save_called.get(),
            "save must not run after revalidation fails"
        );
        assert_eq!(ann.len(), 2);
        assert!(
            crate::file_identity::is_same_file(&fast_path, &ann_path).expect("compare aliases")
        );
        assert_eq!(fs::read(&fast_path).expect("read preserved FSVI"), original);
    }

    #[cfg(all(feature = "ann", unix))]
    #[test]
    fn rebuilt_ann_resave_revalidates_every_role_after_an_alias_race() {
        use std::cell::Cell;

        let dir = temp_index_dir("ann-rebuilt-save-alias-race");
        fs::create_dir_all(&dir).expect("create temp dir");
        let fast_path = dir.join("index-fnv1a-4.fsvi");
        let missing_quality_path = dir.join("quality-will-alias-ann.fsvi");
        let fast_ann_path = dir.join("index-fnv1a-4.hnsw");
        let rows = [
            ("doc-a", &[1.0, 0.0, 0.0, 0.0][..]),
            ("doc-b", &[0.0, 1.0, 0.0, 0.0][..]),
        ];
        write_index_file(&fast_path, &rows).expect("write custom fast index");
        let paths = TwoTierIndexPaths::new(&fast_path)
            .with_quality_index(&missing_quality_path)
            .with_fast_ann(&fast_ann_path);
        let config = TwoTierConfig {
            hnsw_threshold: 1,
            ..TwoTierConfig::default()
        };
        let seeded = TwoTierIndex::open_with_paths(
            &TwoTierIndexPaths::new(&fast_path).with_fast_ann(&fast_ann_path),
            config.clone(),
        )
        .expect("seed fast ANN sidecar");
        assert!(seeded.has_fast_ann());
        drop(seeded);

        let mut metadata: serde_json::Value =
            serde_json::from_slice(&fs::read(&fast_ann_path).expect("read ANN metadata"))
                .expect("parse ANN metadata");
        let object = metadata.as_object_mut().expect("ANN metadata object");
        object.remove("format_version");
        object.remove("sidecar_generation");
        object.remove("sidecar_basename");
        fs::write(
            &fast_ann_path,
            serde_json::to_vec(&metadata).expect("serialize legacy metadata"),
        )
        .expect("write legacy ANN metadata");

        let vector_index = VectorIndex::open(&fast_path).expect("reopen custom fast index");
        validate_index_paths(&paths).expect("paths start distinct");
        let save_called = Cell::new(false);
        let ann = maybe_load_or_build_ann_with_save(
            &vector_index,
            &fast_ann_path,
            1,
            &config,
            "fast",
            || {
                fs::hard_link(&fast_ann_path, &missing_quality_path)
                    .expect("inject a quality-role hardlink alias before rebuilt resave");
                validate_ann_persistence_paths(&paths)
            },
            |_, _| {
                save_called.set(true);
                Ok(())
            },
        )
        .expect("keep rebuilt ANN in memory after rejected resave");

        assert!(
            !save_called.get(),
            "resave must not run after revalidation fails"
        );
        assert_eq!(ann.len(), 2);
        assert!(
            crate::file_identity::is_same_file(&fast_ann_path, &missing_quality_path)
                .expect("compare aliases")
        );
    }

    #[cfg(feature = "ann")]
    #[test]
    fn ann_path_equal_to_fsvi_is_rejected_before_any_overwrite() {
        let dir = temp_index_dir("ann-direct-alias");
        fs::create_dir_all(&dir).expect("create temp dir");
        let fast_path = dir.join("index-fnv1a-4.fsvi");
        write_index_file(&fast_path, &[("doc-a", &[1.0, 0.0, 0.0, 0.0])])
            .expect("write custom fast index");
        let original = fs::read(&fast_path).expect("read original FSVI");
        let paths = TwoTierIndexPaths::new(&fast_path).with_fast_ann(&fast_path);
        let config = TwoTierConfig {
            hnsw_threshold: 1,
            ..TwoTierConfig::default()
        };

        let error =
            TwoTierIndex::open_with_paths(&paths, config).expect_err("alias must be rejected");

        assert!(matches!(error, SearchError::InvalidConfig { .. }));
        assert_eq!(fs::read(&fast_path).expect("read preserved FSVI"), original);
    }

    #[cfg(all(feature = "ann", unix))]
    #[test]
    fn ann_hardlink_alias_is_rejected_before_any_overwrite() {
        let dir = temp_index_dir("ann-hardlink-alias");
        fs::create_dir_all(&dir).expect("create temp dir");
        let fast_path = dir.join("index-fnv1a-4.fsvi");
        let ann_path = dir.join("index-fnv1a-4.hnsw");
        write_index_file(&fast_path, &[("doc-a", &[1.0, 0.0, 0.0, 0.0])])
            .expect("write custom fast index");
        fs::hard_link(&fast_path, &ann_path).expect("create hardlink alias");
        let original = fs::read(&fast_path).expect("read original FSVI");
        let paths = TwoTierIndexPaths::new(&fast_path).with_fast_ann(&ann_path);
        let config = TwoTierConfig {
            hnsw_threshold: 1,
            ..TwoTierConfig::default()
        };

        let error =
            TwoTierIndex::open_with_paths(&paths, config).expect_err("alias must be rejected");

        assert!(matches!(error, SearchError::InvalidConfig { .. }));
        assert_eq!(fs::read(&fast_path).expect("read preserved FSVI"), original);
    }

    #[cfg(all(feature = "ann", unix))]
    #[test]
    fn ann_symlink_alias_is_rejected_before_any_overwrite() {
        use std::os::unix::fs::symlink;

        let dir = temp_index_dir("ann-symlink-alias");
        fs::create_dir_all(&dir).expect("create temp dir");
        let fast_path = dir.join("index-fnv1a-4.fsvi");
        let ann_path = dir.join("index-fnv1a-4.hnsw");
        write_index_file(&fast_path, &[("doc-a", &[1.0, 0.0, 0.0, 0.0])])
            .expect("write custom fast index");
        symlink(&fast_path, &ann_path).expect("create symlink alias");
        let original = fs::read(&fast_path).expect("read original FSVI");
        let paths = TwoTierIndexPaths::new(&fast_path).with_fast_ann(&ann_path);
        let config = TwoTierConfig {
            hnsw_threshold: 1,
            ..TwoTierConfig::default()
        };

        let error =
            TwoTierIndex::open_with_paths(&paths, config).expect_err("alias must be rejected");

        assert!(matches!(error, SearchError::InvalidConfig { .. }));
        assert_eq!(fs::read(&fast_path).expect("read preserved FSVI"), original);
    }

    #[cfg(all(feature = "ann", unix))]
    #[test]
    fn ann_final_symlink_to_distinct_target_is_rejected_before_load_or_save() {
        use std::os::unix::fs::symlink;

        let dir = temp_index_dir("ann-distinct-final-symlink");
        fs::create_dir_all(&dir).expect("create temp dir");
        let fast_path = dir.join("index-fnv1a-4.fsvi");
        let ann_target = dir.join("distinct-target.hnsw");
        let ann_path = dir.join("index-fnv1a-4.hnsw");
        write_index_file(&fast_path, &[("doc-a", &[1.0, 0.0, 0.0, 0.0])])
            .expect("write custom fast index");
        fs::write(&ann_target, b"preserve distinct ANN target").expect("write distinct ANN target");
        let original_target = fs::read(&ann_target).expect("read original ANN target");
        symlink(&ann_target, &ann_path).expect("create distinct-target ANN symlink");
        let paths = TwoTierIndexPaths::new(&fast_path).with_fast_ann(&ann_path);
        let config = TwoTierConfig {
            hnsw_threshold: 1,
            ..TwoTierConfig::default()
        };

        let error = TwoTierIndex::open_with_paths(&paths, config)
            .expect_err("a distinct-target ANN final symlink must be rejected");

        assert!(
            matches!(
                error,
                SearchError::InvalidConfig { ref field, .. } if field == "index_paths"
            ),
            "unexpected final-symlink error: {error:?}"
        );
        assert_eq!(
            fs::read(&ann_target).expect("read preserved ANN target"),
            original_target
        );
    }

    #[cfg(all(feature = "ann", unix))]
    #[test]
    fn dangling_ann_final_symlink_is_rejected_before_parent_or_lock_creation() {
        use std::os::unix::fs::symlink;

        let dir = temp_index_dir("ann-dangling-final-symlink");
        fs::create_dir_all(&dir).expect("create temp dir");
        let fast_path = dir.join("index-fnv1a-4.fsvi");
        let missing_target = dir.join("missing-target.hnsw");
        let ann_path = dir.join("index-fnv1a-4.hnsw");
        write_index_file(&fast_path, &[("doc-a", &[1.0, 0.0, 0.0, 0.0])])
            .expect("write custom fast index");
        symlink(&missing_target, &ann_path).expect("create dangling ANN symlink");
        let lock_path =
            crate::hnsw::hnsw_save_lock_artifact_path(&ann_path).expect("derive save-lock path");
        let paths = TwoTierIndexPaths::new(&fast_path).with_fast_ann(&ann_path);
        let config = TwoTierConfig {
            hnsw_threshold: 1,
            ..TwoTierConfig::default()
        };

        let error = TwoTierIndex::open_with_paths(&paths, config)
            .expect_err("a dangling ANN final symlink must be rejected");

        assert!(
            matches!(
                error,
                SearchError::InvalidConfig { ref field, .. } if field == "index_paths"
            ),
            "unexpected dangling-symlink error: {error:?}"
        );
        assert!(!missing_target.exists());
        assert!(!lock_path.exists());
        assert!(fs::symlink_metadata(&ann_path).is_ok());
    }

    #[cfg(all(feature = "ann", unix))]
    #[test]
    fn ann_symlinked_ancestor_with_parent_component_cannot_alias_fsvi() {
        use std::os::unix::fs::symlink;

        let dir = temp_index_dir("ann-symlink-ancestor-parent");
        let artifact_dir = dir.join("artifacts");
        let nested_dir = artifact_dir.join("nested");
        let indirection_dir = dir.join("indirection");
        fs::create_dir_all(&nested_dir).expect("create artifact directories");
        fs::create_dir_all(&indirection_dir).expect("create indirection directory");

        let fast_path = artifact_dir.join("index-fnv1a-4.fsvi");
        write_index_file(&fast_path, &[("doc-a", &[1.0, 0.0, 0.0, 0.0])])
            .expect("write custom fast index");
        let original = fs::read(&fast_path).expect("read original FSVI");

        let ancestor_link = indirection_dir.join("link");
        symlink(&nested_dir, &ancestor_link).expect("create symlinked ancestor");
        let ann_path = ancestor_link.join("..").join("index-fnv1a-4.fsvi");
        assert_eq!(
            fs::canonicalize(&ann_path).expect("resolve OS path semantics"),
            fs::canonicalize(&fast_path).expect("resolve fast path")
        );

        let paths = TwoTierIndexPaths::new(&fast_path).with_fast_ann(&ann_path);
        let config = TwoTierConfig {
            hnsw_threshold: 1,
            ..TwoTierConfig::default()
        };
        let error =
            TwoTierIndex::open_with_paths(&paths, config).expect_err("alias must be rejected");

        assert!(matches!(error, SearchError::InvalidConfig { .. }));
        assert_eq!(fs::read(&fast_path).expect("read preserved FSVI"), original);
    }

    #[cfg(all(feature = "ann", unix))]
    #[test]
    fn missing_ann_leaves_cannot_alias_through_a_symlinked_ancestor_and_parent_component() {
        use std::os::unix::fs::symlink;

        let dir = temp_index_dir("ann-missing-symlink-ancestor-parent");
        let artifact_dir = dir.join("artifacts");
        let nested_dir = artifact_dir.join("nested");
        let indirection_dir = dir.join("indirection");
        fs::create_dir_all(&nested_dir).expect("create artifact directories");
        fs::create_dir_all(&indirection_dir).expect("create indirection directory");

        let fast_path = artifact_dir.join("fast.fsvi");
        write_index_file(&fast_path, &[("doc-a", &[1.0, 0.0])]).expect("write fast index");

        let ancestor_link = indirection_dir.join("link");
        symlink(&nested_dir, &ancestor_link).expect("create symlinked ancestor");
        let fast_ann_path = artifact_dir.join("shared.artifact");
        let quality_path = ancestor_link.join("..").join("shared.artifact");
        assert!(!fast_ann_path.exists());
        assert!(!quality_path.exists());

        let paths = TwoTierIndexPaths::new(&fast_path)
            .with_quality_index(&quality_path)
            .with_fast_ann(&fast_ann_path);
        let error = validate_index_paths(&paths)
            .expect_err("missing leaves with the same OS-resolved identity must be rejected");

        assert!(
            matches!(
                error,
                SearchError::InvalidConfig { ref field, .. } if field == "index_paths"
            ),
            "unexpected missing-leaf alias error: {error:?}"
        );
        assert!(!fast_ann_path.exists());
        assert!(!quality_path.exists());
    }

    #[test]
    fn quality_scores_dimension_mismatch() {
        let dir = temp_index_dir("quality-dim");
        fs::create_dir_all(&dir).expect("create temp dir");

        let fast_path = dir.join(VECTOR_INDEX_FAST_FILENAME);
        let quality_path = dir.join(VECTOR_INDEX_QUALITY_FILENAME);

        write_index_file(&fast_path, &[("doc-a", &[1.0, 0.0, 0.0, 0.0])])
            .expect("write fast index");
        write_index_file(&quality_path, &[("doc-a", &[1.0, 0.0, 0.0, 0.0, 0.0, 0.0])])
            .expect("write quality index");

        let index = TwoTierIndex::open(&dir, TwoTierConfig::default()).expect("open");
        assert!(index.has_quality_index());

        // Query dimension (4) doesn't match quality dimension (6)
        let hits = vec![VectorHit {
            index: 0,
            score: 0.0,
            doc_id: "doc-a".into(),
        }];
        let error = index
            .quality_scores_for_hits(&[1.0, 0.0, 0.0, 0.0], &hits)
            .unwrap_err();
        assert!(
            matches!(
                error,
                SearchError::DimensionMismatch {
                    expected: 6,
                    found: 4
                }
            ),
            "expected DimensionMismatch, got {error:?}"
        );
    }

    #[test]
    fn has_quality_for_index_out_of_bounds_returns_false() {
        let dir = temp_index_dir("oob");
        fs::create_dir_all(&dir).expect("create temp dir");
        let fast_path = dir.join(VECTOR_INDEX_FAST_FILENAME);
        write_index_file(&fast_path, &[("doc-a", &[1.0, 0.0])]).expect("write fast index");

        let index = TwoTierIndex::open(&dir, TwoTierConfig::default()).expect("open");
        assert!(!index.has_quality_for_index(999));
    }

    // ── Builder error paths ─────────────────────────────────────────

    #[test]
    fn builder_finish_rejects_empty_fast_records() {
        let dir = temp_index_dir("empty-builder");
        let builder = TwoTierIndex::create(&dir, TwoTierConfig::default()).expect("builder");
        let error = builder.finish().unwrap_err();
        assert!(
            matches!(error, SearchError::InvalidConfig { ref field, .. } if field == "fast_records"),
            "expected InvalidConfig for fast_records, got {error:?}"
        );
    }

    #[test]
    fn builder_rejects_inconsistent_quality_dimension() {
        let dir = temp_index_dir("bad-quality-dim");
        let mut builder = TwoTierIndex::create(&dir, TwoTierConfig::default()).expect("builder");
        builder
            .add_fast_record("doc-a", &[1.0, 0.0, 0.0])
            .expect("fast record");
        builder
            .add_quality_record("doc-a", &[1.0, 0.0, 0.0, 0.0])
            .expect("first quality");
        let error = builder
            .add_quality_record("doc-b", &[1.0, 0.0])
            .unwrap_err();
        assert!(
            matches!(
                error,
                SearchError::DimensionMismatch {
                    expected: 4,
                    found: 2
                }
            ),
            "expected DimensionMismatch, got {error:?}"
        );
    }

    // ── Fast-tier with explicit fast.idx (not fallback) ─────────────

    #[test]
    fn opens_with_explicit_fast_index() {
        let dir = temp_index_dir("explicit-fast");
        fs::create_dir_all(&dir).expect("create temp dir");
        let fast_path = dir.join(VECTOR_INDEX_FAST_FILENAME);
        write_index_file(
            &fast_path,
            &[("doc-x", &[0.0, 1.0, 0.0]), ("doc-y", &[0.0, 0.0, 1.0])],
        )
        .expect("write fast index");

        let index = TwoTierIndex::open(&dir, TwoTierConfig::default()).expect("open");
        assert_eq!(index.doc_count(), 2);
        let ids: Vec<String> = index
            .iter_doc_ids()
            .collect::<SearchResult<_>>()
            .expect("ids");
        assert_eq!(ids, vec!["doc-x".to_owned(), "doc-y".to_owned()]);

        let hits = index.search_fast(&[0.0, 0.0, 1.0], 1).expect("fast search");
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].doc_id, "doc-y");
    }

    // ── Accessors ───────────────────────────────────────────────────

    #[test]
    fn config_accessor_returns_construction_config() {
        let dir = temp_index_dir("config-acc");
        fs::create_dir_all(&dir).expect("create temp dir");
        let fast_path = dir.join(VECTOR_INDEX_FAST_FILENAME);
        write_index_file(&fast_path, &[("doc-a", &[1.0, 0.0])]).expect("write fast index");

        let config = TwoTierConfig {
            hnsw_threshold: 42,
            ..TwoTierConfig::default()
        };
        let index = TwoTierIndex::open(&dir, config).expect("open");
        assert_eq!(index.config().hnsw_threshold, 42);
    }

    // ── Quality alignment: unmatched doc_ids ────────────────────────

    #[test]
    fn quality_index_with_extra_doc_ids_still_opens() {
        let dir = temp_index_dir("quality-extra");
        fs::create_dir_all(&dir).expect("create temp dir");

        let fast_path = dir.join(VECTOR_INDEX_FAST_FILENAME);
        let quality_path = dir.join(VECTOR_INDEX_QUALITY_FILENAME);

        write_index_file(&fast_path, &[("doc-a", &[1.0, 0.0])]).expect("write fast");
        // Quality has a doc_id not in fast — should trigger warning but still open
        write_index_file(
            &quality_path,
            &[
                ("doc-a", &[1.0, 0.0]),
                ("doc-z", &[0.0, 1.0]), // extra
            ],
        )
        .expect("write quality");

        let index = TwoTierIndex::open(&dir, TwoTierConfig::default()).expect("open");
        assert!(index.has_quality_index());
        assert!(index.has_quality_for_index(0)); // doc-a matched
        assert_eq!(index.doc_count(), 1); // only fast-tier docs counted
    }

    // ── Builder: fast+quality via add_record convenience ────────────

    #[test]
    fn builder_add_record_with_none_quality_skips_quality_tier() {
        let dir = temp_index_dir("add-record-no-quality");
        let mut builder = TwoTierIndex::create(&dir, TwoTierConfig::default()).expect("builder");
        builder
            .add_record("doc-a", &[1.0, 0.0], None)
            .expect("add doc-a");
        builder
            .add_record("doc-b", &[0.0, 1.0], None)
            .expect("add doc-b");

        let index = builder.finish().expect("finish");
        assert_eq!(index.doc_count(), 2);
        assert!(!index.has_quality_index());
    }

    #[cfg(feature = "ann")]
    #[test]
    fn ann_sidecar_rebuilds_when_config_changes() {
        let dir = temp_index_dir("ann-rebuild-config");
        fs::create_dir_all(&dir).expect("create temp dir");

        let fast_path = dir.join(VECTOR_INDEX_FAST_FILENAME);
        write_index_file(
            &fast_path,
            &[
                ("doc-a", &[1.0, 0.0, 0.0, 0.0]),
                ("doc-b", &[0.0, 1.0, 0.0, 0.0]),
                ("doc-c", &[0.0, 0.0, 1.0, 0.0]),
            ],
        )
        .expect("write fast index");

        let initial = TwoTierConfig {
            hnsw_threshold: 1,
            hnsw_m: 8,
            hnsw_ef_construction: 64,
            hnsw_ef_search: 16,
            ..TwoTierConfig::default()
        };
        let first_open = TwoTierIndex::open(&dir, initial).expect("open with initial ann config");
        assert!(first_open.has_fast_ann());

        let ann_path = dir.join(VECTOR_ANN_FAST_FILENAME);
        let before = load_native_ann_sidecar(&ann_path, first_open.fast_tier());
        let before_config = before.config();
        assert_eq!(before_config.m, 8);
        assert_eq!(before_config.ef_construction, 64);
        assert_eq!(before_config.ef_search, 16);

        let updated = TwoTierConfig {
            hnsw_threshold: 1,
            hnsw_m: 24,
            hnsw_ef_construction: 96,
            hnsw_ef_search: 48,
            ..TwoTierConfig::default()
        };
        let second_open = TwoTierIndex::open(&dir, updated).expect("open with updated ann config");
        assert!(second_open.has_fast_ann());

        let after = load_native_ann_sidecar(&ann_path, second_open.fast_tier());
        let after_config = after.config();
        assert_eq!(after_config.m, 24);
        assert_eq!(after_config.ef_construction, 96);
        assert_eq!(after_config.ef_search, 48);
    }

    #[cfg(feature = "ann")]
    #[test]
    fn ann_sidecar_rebuilds_when_vectors_change_with_same_doc_ids() {
        let dir = temp_index_dir("ann-rebuild-vectors");
        fs::create_dir_all(&dir).expect("create temp dir");

        let fast_path = dir.join(VECTOR_INDEX_FAST_FILENAME);
        write_index_file(
            &fast_path,
            &[("doc-a", &[1.0, 0.0, 0.0]), ("doc-b", &[0.0, 1.0, 0.0])],
        )
        .expect("write initial fast index");

        let config = TwoTierConfig {
            hnsw_threshold: 1,
            hnsw_ef_search: 64,
            ..TwoTierConfig::default()
        };
        let first = TwoTierIndex::open(&dir, config.clone()).expect("open initial");
        assert!(first.has_fast_ann());
        let before = first
            .search_fast(&[1.0, 0.0, 0.0], 1)
            .expect("search before");
        assert_eq!(before[0].doc_id, "doc-a");

        // Same doc IDs/order, but vectors are swapped. Sidecar must rebuild.
        write_index_file(
            &fast_path,
            &[("doc-a", &[0.0, 1.0, 0.0]), ("doc-b", &[1.0, 0.0, 0.0])],
        )
        .expect("rewrite fast index");

        let reopened = TwoTierIndex::open(&dir, config).expect("reopen");
        assert!(reopened.has_fast_ann());
        let ann_path = dir.join(VECTOR_ANN_FAST_FILENAME);
        load_native_ann_sidecar(&ann_path, reopened.fast_tier());
        let after = reopened
            .search_fast(&[1.0, 0.0, 0.0], 1)
            .expect("search after");
        assert_eq!(
            after[0].doc_id, "doc-b",
            "ANN sidecar should rebuild when vector content changes"
        );
    }

    #[cfg(feature = "ann")]
    #[test]
    fn legacy_ann_fallback_is_persisted_for_native_second_load() {
        let dir = temp_index_dir("ann-self-heal-legacy");
        fs::create_dir_all(&dir).expect("create temp dir");

        let fast_path = dir.join(VECTOR_INDEX_FAST_FILENAME);
        write_index_file(
            &fast_path,
            &[("doc-a", &[1.0, 0.0, 0.0]), ("doc-b", &[0.0, 1.0, 0.0])],
        )
        .expect("write fast index");

        let config = TwoTierConfig {
            hnsw_threshold: 1,
            ..TwoTierConfig::default()
        };
        let initial = TwoTierIndex::open(&dir, config.clone()).expect("seed ANN sidecar");
        assert!(initial.has_fast_ann());

        let ann_path = dir.join(VECTOR_ANN_FAST_FILENAME);
        let mut metadata: serde_json::Value =
            serde_json::from_slice(&fs::read(&ann_path).expect("read ANN metadata"))
                .expect("parse ANN metadata");
        let object = metadata.as_object_mut().expect("ANN metadata object");
        object.remove("format_version");
        object.remove("sidecar_generation");
        object.remove("sidecar_basename");
        fs::write(
            &ann_path,
            serde_json::to_vec(&metadata).expect("serialize legacy metadata"),
        )
        .expect("write legacy metadata");

        let (_, disposition) = HnswIndex::load_with_disposition(&ann_path, initial.fast_tier())
            .expect("legacy fallback rebuild");
        assert_eq!(disposition, HnswLoadDisposition::Rebuilt);

        let reopened = TwoTierIndex::open(&dir, config).expect("self-heal legacy ANN sidecar");
        assert!(reopened.has_fast_ann());
        load_native_ann_sidecar(&ann_path, reopened.fast_tier());
    }

    #[cfg(feature = "ann")]
    #[test]
    fn degraded_ann_fallback_is_persisted_for_native_second_load() {
        let dir = temp_index_dir("ann-self-heal-degraded");
        fs::create_dir_all(&dir).expect("create temp dir");

        let fast_path = dir.join(VECTOR_INDEX_FAST_FILENAME);
        write_index_file(
            &fast_path,
            &[("doc-a", &[1.0, 0.0, 0.0]), ("doc-b", &[0.0, 1.0, 0.0])],
        )
        .expect("write fast index");

        let config = TwoTierConfig {
            hnsw_threshold: 1,
            ..TwoTierConfig::default()
        };
        let initial = TwoTierIndex::open(&dir, config.clone()).expect("seed ANN sidecar");
        assert!(initial.has_fast_ann());

        let ann_path = dir.join(VECTOR_ANN_FAST_FILENAME);
        let missing_generation = ".missing-hnsw-generation";
        let mut metadata: serde_json::Value =
            serde_json::from_slice(&fs::read(&ann_path).expect("read ANN metadata"))
                .expect("parse ANN metadata");
        metadata["sidecar_generation"] = missing_generation.into();
        fs::write(
            &ann_path,
            serde_json::to_vec(&metadata).expect("serialize degraded metadata"),
        )
        .expect("write degraded metadata");

        let (_, disposition) = HnswIndex::load_with_disposition(&ann_path, initial.fast_tier())
            .expect("degraded fallback rebuild");
        assert_eq!(disposition, HnswLoadDisposition::Rebuilt);

        let reopened = TwoTierIndex::open(&dir, config).expect("self-heal degraded ANN sidecar");
        assert!(reopened.has_fast_ann());
        load_native_ann_sidecar(&ann_path, reopened.fast_tier());
        let repaired: serde_json::Value =
            serde_json::from_slice(&fs::read(&ann_path).expect("read repaired metadata"))
                .expect("parse repaired metadata");
        assert_ne!(
            repaired["sidecar_generation"].as_str(),
            Some(missing_generation),
            "self-heal must publish metadata naming the new native generation"
        );
    }

    #[cfg(feature = "ann")]
    #[test]
    fn ann_persistence_failure_keeps_rebuilt_index_in_memory() {
        fn reject_persistence(_: &HnswIndex, _: &Path) -> SearchResult<()> {
            Err(SearchError::Io(std::io::Error::other(
                "injected ANN persistence failure",
            )))
        }

        let dir = temp_index_dir("ann-persist-failure");
        fs::create_dir_all(&dir).expect("create temp dir");

        let fast_path = dir.join(VECTOR_INDEX_FAST_FILENAME);
        write_index_file(
            &fast_path,
            &[("doc-a", &[1.0, 0.0, 0.0]), ("doc-b", &[0.0, 1.0, 0.0])],
        )
        .expect("write fast index");

        let ann_path = dir.join(VECTOR_ANN_FAST_FILENAME);
        let config = TwoTierConfig {
            hnsw_threshold: 1,
            hnsw_ef_search: 64,
            ..TwoTierConfig::default()
        };
        let initial = TwoTierIndex::open(&dir, config.clone()).expect("seed ANN sidecar");
        assert!(initial.has_fast_ann());

        // Force the successful-load fallback path, then inject a persistence
        // failure at the exact save seam. Startup must retain the rebuilt ANN
        // rather than turn a repair failure into a brute-force fallback.
        let mut metadata: serde_json::Value =
            serde_json::from_slice(&fs::read(&ann_path).expect("read ANN metadata"))
                .expect("parse ANN metadata");
        let object = metadata.as_object_mut().expect("ANN metadata object");
        object.remove("format_version");
        object.remove("sidecar_generation");
        object.remove("sidecar_basename");
        fs::write(
            &ann_path,
            serde_json::to_vec(&metadata).expect("serialize legacy metadata"),
        )
        .expect("write legacy metadata");

        let rebuilt = maybe_load_or_build_ann_with_save(
            initial.fast_tier(),
            &ann_path,
            1,
            &config,
            "fast",
            || Ok(()),
            reject_persistence,
        )
        .expect("retain rebuilt ANN after persistence failure");

        // The injected failure left legacy metadata installed, proving the
        // error occurred after a successful rebuild rather than after a native
        // reload. That means the next startup will retry the repair.
        let (_, disposition) = HnswIndex::load_with_disposition(&ann_path, initial.fast_tier())
            .expect("legacy sidecar still rebuilds after failed persistence");
        assert_eq!(disposition, HnswLoadDisposition::Rebuilt);

        let hits = rebuilt
            .knn_search(&[1.0, 0.0, 0.0], 2, config.hnsw_ef_search)
            .expect("search in-memory rebuilt ANN");
        assert_eq!(
            hits.len(),
            2,
            "a retained rebuilt ANN must keep every live point reachable"
        );
        let mut hit_ids: Vec<&str> = hits.iter().map(|hit| hit.doc_id.as_str()).collect();
        hit_ids.sort_unstable();
        assert_eq!(hit_ids, ["doc-a", "doc-b"]);
    }

    #[cfg(feature = "ann")]
    #[test]
    fn repeated_ann_underfill_warns_once_and_counts_every_exact_fallback() {
        let dir = temp_index_dir("ann-underfill-warnings");
        fs::create_dir_all(&dir).expect("create temp dir");
        let path = dir.join(VECTOR_INDEX_FAST_FILENAME);
        write_index_file(&path, &[("doc-a", &[1.0, 0.0]), ("doc-b", &[0.0, 1.0])])
            .expect("write fast index");
        let mut writer = VectorIndex::open_writer(&path).expect("open fast vector writer");
        let ann = HnswIndex::build_from_vector_index(&writer, HnswConfig::default())
            .expect("build ANN before deleting a graph member");
        assert!(writer.soft_delete("doc-a").expect("delete graph member"));
        drop(writer);

        let paths = TwoTierIndexPaths::new(&path);
        let mut index = TwoTierIndex::open_with_paths(&paths, TwoTierConfig::default())
            .expect("open the tombstoned fast index");
        index.fast_ann = Some(ann);
        let recorder = std::sync::Arc::new(crate::tests::WarnRecorder::default());
        tracing::subscriber::with_default(std::sync::Arc::clone(&recorder), || {
            for _ in 0..5 {
                let result = index
                    .search_fast_classified(&[1.0, 0.0], 2)
                    .expect("search with an underfilled graph");
                assert_eq!(result.hits.len(), 1);
                assert_eq!(result.hits[0].doc_id, "doc-b");
                assert_eq!(result.zero_signal, None);
            }
        });

        assert_eq!(index.ann_fallback_count(), 5);
        let warnings = recorder.messages();
        assert_eq!(warnings.len(), 1, "unexpected warnings: {warnings:?}");
        assert!(warnings[0].contains("HNSW search underfilled"));
    }

    #[cfg(feature = "ann")]
    #[test]
    fn ann_search_excludes_tombstoned_docs() {
        let dir = temp_index_dir("ann-tombstones");
        fs::create_dir_all(&dir).expect("create temp dir");

        let fast_path = dir.join(VECTOR_INDEX_FAST_FILENAME);
        write_index_file(
            &fast_path,
            &[
                ("doc-a", &[1.0, 0.0, 0.0]),
                ("doc-b", &[0.0, 1.0, 0.0]),
                ("doc-c", &[0.0, 0.0, 1.0]),
            ],
        )
        .expect("write fast index");

        let mut fast_index = VectorIndex::open(&fast_path).expect("open fast index");
        let deleted = fast_index
            .soft_delete("doc-b")
            .expect("soft delete should succeed");
        assert!(deleted);
        // Release the writable mapping before reopening: since bd-x06p5 the
        // two-tier open acquires a SHARED READER lock on the same FSVI, which
        // a live writer handle would block.
        drop(fast_index);

        let config = TwoTierConfig {
            hnsw_threshold: 1,
            hnsw_ef_search: 64,
            ..TwoTierConfig::default()
        };
        let index = TwoTierIndex::open(&dir, config).expect("open with ann");
        assert!(index.has_fast_ann());

        let hits = index.search_fast(&[0.0, 1.0, 0.0], 10).expect("search");
        assert!(
            !hits.iter().any(|hit| hit.doc_id == "doc-b"),
            "tombstoned document should not be returned by ANN search"
        );
    }

    /// Regression test for bd-2grj: HNSW `d_id` diverges from `VectorIndex` position
    /// after tombstone-aware rebuild. Verifies that live docs survive the tombstone
    /// filter even when their HNSW `d_id` differs from their `VectorIndex` position.
    #[cfg(feature = "ann")]
    #[test]
    fn ann_tombstone_filter_uses_doc_id_not_hnsw_position() {
        let dir = temp_index_dir("ann-tombstone-docid");
        fs::create_dir_all(&dir).expect("create temp dir");

        let fast_path = dir.join(VECTOR_INDEX_FAST_FILENAME);
        // A@0, B@1, C@2, D@3
        write_index_file(
            &fast_path,
            &[
                ("doc-a", &[1.0, 0.0, 0.0, 0.0]),
                ("doc-b", &[0.0, 1.0, 0.0, 0.0]),
                ("doc-c", &[0.0, 0.0, 1.0, 0.0]),
                ("doc-d", &[0.0, 0.0, 0.0, 1.0]),
            ],
        )
        .expect("write fast index");

        // Soft-delete doc-b (position 1) — creates gap between HNSW d_ids and positions.
        // After rebuild: HNSW d_ids = {0:doc-a, 1:doc-c, 2:doc-d}
        // VectorIndex positions = {0:doc-a, 1:doc-b(deleted), 2:doc-c, 3:doc-d}
        let mut fast_index = VectorIndex::open(&fast_path).expect("open for delete");
        assert!(fast_index.soft_delete("doc-b").expect("soft_delete"));
        // See the note in `ann_search_excludes_tombstoned_docs`: the writable
        // mapping must be released before the two-tier reader lock is taken.
        drop(fast_index);

        let config = TwoTierConfig {
            hnsw_threshold: 1,
            hnsw_ef_search: 64,
            ..TwoTierConfig::default()
        };
        let index = TwoTierIndex::open(&dir, config).expect("open with ann");
        assert!(index.has_fast_ann());

        // Search for all docs — should return doc-a, doc-c, doc-d (NOT doc-b)
        let hits = index
            .search_fast(&[0.25, 0.25, 0.25, 0.25], 10)
            .expect("search");

        let hit_ids: Vec<&str> = hits.iter().map(|h| h.doc_id.as_str()).collect();

        // Critical: doc-c and doc-d must survive even though their HNSW d_ids (1, 2)
        // differ from their VectorIndex positions (2, 3). Before bd-2grj fix,
        // doc-c was incorrectly filtered because is_deleted(1) checked position 1
        // (doc-b, which IS deleted) instead of position 2 (doc-c, which is live).
        assert!(
            hit_ids.contains(&"doc-a"),
            "doc-a should be returned, got: {hit_ids:?}"
        );
        assert!(
            hit_ids.contains(&"doc-c"),
            "doc-c should be returned (bd-2grj regression), got: {hit_ids:?}"
        );
        assert!(
            hit_ids.contains(&"doc-d"),
            "doc-d should be returned (bd-2grj regression), got: {hit_ids:?}"
        );
        assert!(
            !hit_ids.contains(&"doc-b"),
            "tombstoned doc-b should NOT be returned, got: {hit_ids:?}"
        );
        assert_eq!(
            hits.len(),
            3,
            "expected exactly 3 live docs, got: {hit_ids:?}"
        );
    }

    // ─── bd-3nsq: NaN score in WAL merge ───

    #[test]
    fn duplicate_lookup_preserves_usable_persisted_vectors_and_wal_precedence() {
        use crate::wal::{WalEntry, append_wal_batch, wal_path_for};

        for quantization in [Quantization::F16, Quantization::F32] {
            for damaged in [0.0, f32::NAN, f32::INFINITY, f32::MAX] {
                let dir = temp_index_dir("duplicate-lookup");
                fs::create_dir_all(&dir).unwrap();
                let fast_path = dir.join(VECTOR_INDEX_FAST_FILENAME);
                let quality_path = dir.join(VECTOR_INDEX_QUALITY_FILENAME);
                for (path, quality) in [(&fast_path, false), (&quality_path, true)] {
                    let mut writer = VectorIndex::create_with_revision(
                        path,
                        "test",
                        "duplicate-lookup",
                        2,
                        quantization,
                    )
                    .unwrap();
                    let ids = if quality {
                        [
                            "recovered",
                            "recovered",
                            "unusable",
                            "unusable",
                            "wal-shadowed",
                            "wal-shadowed",
                        ]
                    } else {
                        [
                            "recovered",
                            "fast-duplicate",
                            "fast-duplicate",
                            "unusable",
                            "wal-shadowed",
                            "wal-shadowed",
                        ]
                    };
                    for id in ids {
                        writer.write_record(id, &[0.5, 0.5]).unwrap();
                    }
                    writer.finish().unwrap();
                    let index = VectorIndex::open_read_only(path).unwrap();
                    let offset = usize::try_from(index.metadata().vectors_offset).unwrap();
                    let stride = match quantization {
                        Quantization::F16 => 4,
                        Quantization::F32 => 8,
                    };
                    let mut bytes = fs::read(path).unwrap();
                    let mut seen = std::collections::HashSet::new();
                    for row in 0..index.record_count() {
                        let id = index.doc_id_at(row).unwrap();
                        let first = seen.insert(id.to_owned());
                        if (quality && (id == "unusable" || (id == "recovered" && first)))
                            || (!quality && id == "fast-duplicate" && first)
                        {
                            let encoded: Vec<u8> = match quantization {
                                Quantization::F16 => [damaged, 0.0]
                                    .into_iter()
                                    .flat_map(|value| half::f16::from_f32(value).to_le_bytes())
                                    .collect(),
                                Quantization::F32 => [damaged, 0.0]
                                    .into_iter()
                                    .flat_map(f32::to_le_bytes)
                                    .collect(),
                            };
                            bytes[offset + row * stride..offset + (row + 1) * stride]
                                .copy_from_slice(&encoded);
                        }
                    }
                    let generation = crate::next_generation(index.metadata().compaction_gen);
                    drop(index);
                    fs::write(path, bytes).unwrap();
                    // An authoritative unusable WAL replacement still hides
                    // BOTH healthy main duplicates; it cannot resurrect them.
                    append_wal_batch(
                        &wal_path_for(path),
                        &[WalEntry {
                            doc_id: "wal-shadowed".to_owned(),
                            doc_id_hash: crate::fnv1a_hash(b"wal-shadowed"),
                            embedding: vec![0.0, 0.0],
                        }],
                        2,
                        quantization,
                        generation,
                        true,
                    )
                    .unwrap();
                }
                let index = TwoTierIndex::open(&dir, TwoTierConfig::default()).unwrap();
                let quality = index.quality_tier().unwrap();
                let ranked = quality
                    .search_top_k_classified(&[1.0, 0.0], 10, None)
                    .unwrap();
                assert_eq!(ranked.hits.len(), 1);
                assert_eq!(ranked.hits[0].doc_id, "recovered");
                assert_eq!(ranked.hits[0].score, 0.5);
                assert_eq!(
                    index.fast_vector_for_doc_id("fast-duplicate").unwrap(),
                    Some(vec![0.5, 0.5])
                );
                assert_eq!(
                    index.quality_vector_for_doc_id("recovered").unwrap(),
                    Some(vec![0.5, 0.5]),
                    "quality lookup must retain the vector available to classified search"
                );
                assert_eq!(index.quality_vector_for_doc_id("unusable").unwrap(), None);
                assert_eq!(index.fast_vector_for_doc_id("wal-shadowed").unwrap(), None);
                assert_eq!(
                    index.quality_vector_for_doc_id("wal-shadowed").unwrap(),
                    None
                );
                assert_eq!(
                    index
                        .semantic_vector_with_tier_for_doc_id("recovered")
                        .unwrap(),
                    Some((SemanticVectorTier::Quality, vec![0.5, 0.5]))
                );
                let hits: Vec<_> = ["recovered", "unusable", "wal-shadowed"]
                    .into_iter()
                    .map(|id| VectorHit {
                        index: u32::try_from(index.fast_index_for_doc_id(id).unwrap().unwrap())
                            .unwrap(),
                        score: 0.5,
                        doc_id: id.into(),
                    })
                    .collect();
                for scores in [
                    index.quality_scores_for_hits(&[1.0, 0.0], &hits),
                    index.quality_scores_for_hits_cancellable(
                        &Cx::for_testing(),
                        &[1.0, 0.0],
                        &hits,
                    ),
                ] {
                    assert_eq!(scores.unwrap(), [Some(ranked.hits[0].score), None, None]);
                }
                // Force the ID lookup fallback as well as the precomputed
                // cross-tier alignment used by ordinary fast hits.
                let unaligned = VectorHit {
                    index: u32::MAX,
                    ..hits[0].clone()
                };
                let unaligned = [unaligned];
                for scores in [
                    index.quality_scores_for_hits(&[1.0, 0.0], &unaligned),
                    index.quality_scores_for_hits_cancellable(
                        &Cx::for_testing(),
                        &[1.0, 0.0],
                        &unaligned,
                    ),
                ] {
                    assert_eq!(scores.unwrap(), [Some(0.5)]);
                }
            }
        }
    }

    #[test]
    fn duplicate_lookup_recovers_before_alignment_without_reviving_tombstones() {
        let dir = temp_index_dir("duplicate-alignment");
        fs::create_dir_all(&dir).unwrap();
        for (filename, quality) in [
            (VECTOR_INDEX_FAST_FILENAME, false),
            (VECTOR_INDEX_QUALITY_FILENAME, true),
        ] {
            let path = dir.join(filename);
            write_index_file(
                &path,
                &[
                    ("recovered", &[1.0, 0.0]),
                    ("recovered", &[0.5, 0.5]),
                    ("recovered", &[0.5, 0.5]),
                    ("recovered", &[0.0, 1.0]),
                ],
            )
            .unwrap();
            let index = VectorIndex::open_read_only(&path).unwrap();
            let mut bytes = fs::read(&path).unwrap();
            let flags = index.record_flags_offset(0).unwrap();
            bytes[flags..flags + 2].copy_from_slice(&crate::RECORD_FLAG_TOMBSTONE.to_le_bytes());
            if quality {
                let vector = index.vector_start(2).unwrap();
                bytes[vector..vector + 4].fill(0);
            }
            drop(index);
            fs::write(path, bytes).unwrap();
        }
        let index = TwoTierIndex::open(&dir, TwoTierConfig::default()).unwrap();
        let hits: Vec<_> = [2, 3]
            .into_iter()
            .map(|index| VectorHit {
                index,
                score: 0.5,
                doc_id: "recovered".into(),
            })
            .collect();
        for scores in [
            index.quality_scores_for_hits(&[1.0, 0.0], &hits),
            index.quality_scores_for_hits_cancellable(&Cx::for_testing(), &[1.0, 0.0], &hits),
        ] {
            assert_eq!(
                scores.unwrap(),
                [Some(0.5), Some(0.0)],
                "an unusable aligned row can recover an earlier live sibling, while a healthy aligned row keeps its own score"
            );
        }
        assert_eq!(
            index.quality_vector_for_doc_id("recovered").unwrap(),
            Some(vec![0.5, 0.5])
        );
    }

    #[test]
    fn classified_wal_only_miss_after_reopen_is_benign() {
        let dir = temp_index_dir("classified-wal-only-miss");
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join(VECTOR_INDEX_FAST_FILENAME);
        write_index_file(&path, &[("replaced", &[0.0, 1.0])]).unwrap();
        // Reopen at the point where the WAL is durable but the old main row
        // has not yet been tombstoned.
        crate::wal::append_wal_batch(
            &crate::wal::wal_path_for(&path),
            &[crate::wal::WalEntry {
                doc_id: "replaced".to_owned(),
                doc_id_hash: crate::fnv1a_hash(b"replaced"),
                embedding: vec![2.0, 0.0],
            }],
            2,
            Quantization::F16,
            crate::next_generation(VectorIndex::peek_compaction_gen(&path).unwrap()),
            true,
        )
        .unwrap();
        let config = TwoTierConfig {
            hnsw_threshold: 1,
            ..TwoTierConfig::default()
        };
        let index = TwoTierIndex::open(&dir, config).unwrap();
        #[cfg(feature = "ann")]
        assert!(index.has_fast_ann());
        let fast = index.fast_tier();
        assert!(!fast.is_deleted(0));
        // Both components are finite, but scoring the visible WAL vector
        // overflows. Its superseded main vector would have scored zero.
        let query = [f32::MAX, 0.0];
        for result in [
            fast.search_top_k_classified(&query, 1, None).unwrap(),
            index.search_fast_classified(&query, 1).unwrap(),
        ] {
            assert!(result.hits.is_empty());
            assert_eq!(
                result.zero_signal,
                Some(ZeroSignalReason::WalOnlyNoLiveRecords)
            );
        }
        let ordinary = index.search_fast_classified(&[1.0, 0.0], 1).unwrap();
        assert_eq!(ordinary.zero_signal, None);
        assert_eq!(ordinary.hits.len(), 1);
        assert_eq!(ordinary.hits[0].doc_id, "replaced");
        assert_eq!(ordinary.hits[0].score.to_bits(), 2.0_f32.to_bits());
    }

    #[test]
    fn classified_quality_scores_keep_durable_wal_shadowing_and_live_zero_scores() {
        use crate::wal::{WalEntry, append_wal_batch, wal_path_for};

        let dir = temp_index_dir("classified-quality-wal");
        fs::create_dir_all(&dir).unwrap();
        let fast_path = dir.join(VECTOR_INDEX_FAST_FILENAME);
        let quality_path = dir.join(VECTOR_INDEX_QUALITY_FILENAME);
        let rows: &[(&str, &[f32])] = &[
            ("shadowed", &[1.0, 0.0]),
            ("wal-winner", &[-1.0, 0.0]),
            ("orthogonal", &[0.0, 1.0]),
            ("deleted", &[1.0, 0.0]),
        ];
        write_index_file(&fast_path, rows).unwrap();
        write_index_file(&quality_path, rows).unwrap();
        let mut quality = VectorIndex::open(&quality_path).unwrap();
        assert!(quality.soft_delete("deleted").unwrap());
        let wal = [("shadowed", vec![0.0, 0.0]), ("wal-winner", vec![0.5, 0.5])].map(
            |(doc_id, embedding)| WalEntry {
                doc_id: doc_id.to_owned(),
                doc_id_hash: crate::fnv1a_hash(doc_id.as_bytes()),
                embedding,
            },
        );
        // Persist the replacement before updating the main flags, as a
        // reopen can observe after an interrupted publication.
        append_wal_batch(
            &wal_path_for(&quality_path),
            &wal,
            quality.dimension(),
            quality.quantization(),
            crate::next_generation(quality.metadata().compaction_gen),
            true,
        )
        .unwrap();
        drop(quality);

        let index = TwoTierIndex::open(&dir, TwoTierConfig::default()).unwrap();
        let quality = index.quality_tier().unwrap();
        assert_eq!(quality.wal_record_count(), 2);
        assert!(quality.find_index_by_doc_id("shadowed").unwrap().is_some());
        assert_eq!(index.quality_vector_for_doc_id("shadowed").unwrap(), None);
        assert_eq!(index.quality_vector_for_doc_id("deleted").unwrap(), None);
        assert_eq!(
            index.quality_vector_for_doc_id("wal-winner").unwrap(),
            Some(vec![0.5, 0.5])
        );
        for (id, expected) in [
            ("shadowed", None),
            ("deleted", None),
            ("orthogonal", Some(0.0)),
            ("wal-winner", Some(0.5)),
        ] {
            let row = index.fast_index_for_doc_id(id).unwrap().unwrap();
            let hit = VectorHit {
                index: u32::try_from(row).unwrap(),
                doc_id: id.into(),
                score: 1.0,
            };
            let hits = [hit];
            for scores in [
                index.quality_scores_for_hits(&[1.0, 0.0], &hits),
                index.quality_scores_for_hits_cancellable(&Cx::for_testing(), &[1.0, 0.0], &hits),
            ] {
                assert_eq!(scores.unwrap(), [expected], "{id}");
            }
        }
    }

    #[test]
    fn search_fast_skips_nan_score_wal_entries() {
        use crate::wal::WalEntry;

        let dir = temp_index_dir("nan-wal-score");
        fs::create_dir_all(&dir).expect("create temp dir");

        let fast_path = dir.join(VECTOR_INDEX_FAST_FILENAME);
        write_index_file(&fast_path, &[("doc-a", &[1.0, 0.0, 0.0, 0.0])])
            .expect("write fast index");

        let mut index = TwoTierIndex::open(&dir, TwoTierConfig::default()).expect("open");

        // Inject a WAL entry with NaN in the embedding. dot_product with NaN
        // produces NaN, which should be filtered out by the is_finite() guard.
        index
            .fast_tier_mut_for_test()
            .expect("path-opened tier")
            .wal_entries
            .push(WalEntry {
                doc_id: "doc-nan".into(),
                doc_id_hash: crate::fnv1a_hash(b"doc-nan"),
                embedding: vec![f32::NAN, 0.0, 0.0, 0.0],
            });

        // Also inject a valid WAL entry to confirm it's still returned.
        index
            .fast_tier_mut_for_test()
            .expect("path-opened tier")
            .wal_entries
            .push(WalEntry {
                doc_id: "doc-wal-ok".into(),
                doc_id_hash: crate::fnv1a_hash(b"doc-wal-ok"),
                embedding: vec![0.0, 1.0, 0.0, 0.0],
            });

        let hits = index
            .search_fast(&[1.0, 0.0, 0.0, 0.0], 10)
            .expect("search");
        let ids: Vec<&str> = hits.iter().map(|h| h.doc_id.as_str()).collect();

        assert!(
            !ids.contains(&"doc-nan"),
            "NaN-scored WAL entry must be excluded, got: {ids:?}"
        );
        assert!(
            ids.contains(&"doc-a"),
            "base doc-a should be returned, got: {ids:?}"
        );
        assert!(
            ids.contains(&"doc-wal-ok"),
            "valid WAL entry should be returned, got: {ids:?}"
        );

        // Verify all returned scores are finite.
        for hit in &hits {
            assert!(
                hit.score.is_finite(),
                "hit {} has non-finite score {}",
                hit.doc_id,
                hit.score
            );
        }
    }

    // ─── bd-3szp tests begin ───

    #[test]
    fn filename_constants_are_correct() {
        assert_eq!(VECTOR_INDEX_FAST_FILENAME, "vector.fast.idx");
        assert_eq!(VECTOR_INDEX_QUALITY_FILENAME, "vector.quality.idx");
        assert_eq!(VECTOR_INDEX_FALLBACK_FILENAME, "vector.idx");
    }

    #[test]
    fn two_tier_index_implements_debug() {
        let dir = temp_index_dir("debug-index");
        fs::create_dir_all(&dir).expect("create temp dir");
        let fast_path = dir.join(VECTOR_INDEX_FAST_FILENAME);
        write_index_file(&fast_path, &[("doc-a", &[1.0, 0.0])]).expect("write fast");

        let index = TwoTierIndex::open(&dir, TwoTierConfig::default()).expect("open");
        let debug_str = format!("{index:?}");
        assert!(debug_str.contains("TwoTierIndex"));
    }

    #[test]
    fn two_tier_index_builder_implements_debug() {
        let dir = temp_index_dir("debug-builder");
        let builder = TwoTierIndex::create(&dir, TwoTierConfig::default()).expect("builder");
        let debug_str = format!("{builder:?}");
        assert!(debug_str.contains("TwoTierIndexBuilder"));
    }

    #[test]
    fn fast_index_preferred_over_fallback_when_both_exist() {
        let dir = temp_index_dir("prefer-fast");
        fs::create_dir_all(&dir).expect("create temp dir");

        // Write fallback with doc-fallback
        let fallback_path = dir.join(VECTOR_INDEX_FALLBACK_FILENAME);
        write_index_file(&fallback_path, &[("doc-fallback", &[0.0, 1.0])]).expect("write fallback");

        // Write explicit fast with doc-fast
        let fast_path = dir.join(VECTOR_INDEX_FAST_FILENAME);
        write_index_file(&fast_path, &[("doc-fast", &[1.0, 0.0])]).expect("write fast");

        let index = TwoTierIndex::open(&dir, TwoTierConfig::default()).expect("open");
        assert_eq!(index.doc_count(), 1);
        let ids: Vec<String> = index
            .iter_doc_ids()
            .collect::<SearchResult<_>>()
            .expect("ids");
        assert_eq!(ids, vec!["doc-fast".to_owned()]);
    }

    #[test]
    fn search_fast_returns_sorted_by_score_descending() {
        let dir = temp_index_dir("sort-order");
        fs::create_dir_all(&dir).expect("create temp dir");
        let fast_path = dir.join(VECTOR_INDEX_FAST_FILENAME);
        write_index_file(
            &fast_path,
            &[
                ("doc-low", &[0.1, 0.0, 0.0]),
                ("doc-mid", &[0.5, 0.5, 0.0]),
                ("doc-high", &[1.0, 0.0, 0.0]),
            ],
        )
        .expect("write fast");

        let index = TwoTierIndex::open(&dir, TwoTierConfig::default()).expect("open");
        let hits = index.search_fast(&[1.0, 0.0, 0.0], 3).expect("search");
        assert_eq!(hits.len(), 3);
        // Scores should be in descending order
        assert!(hits[0].score >= hits[1].score);
        assert!(hits[1].score >= hits[2].score);
        assert_eq!(hits[0].doc_id, "doc-high");
    }

    #[test]
    fn search_fast_k_zero_returns_empty() {
        let dir = temp_index_dir("k-zero");
        fs::create_dir_all(&dir).expect("create temp dir");
        let fast_path = dir.join(VECTOR_INDEX_FAST_FILENAME);
        write_index_file(&fast_path, &[("doc-a", &[1.0, 0.0])]).expect("write fast");

        let index = TwoTierIndex::open(&dir, TwoTierConfig::default()).expect("open");
        let hits = index.search_fast(&[1.0, 0.0], 0).expect("search k=0");
        assert!(hits.is_empty());
    }

    #[test]
    fn search_fast_k_larger_than_doc_count_returns_all() {
        let dir = temp_index_dir("k-large");
        fs::create_dir_all(&dir).expect("create temp dir");
        let fast_path = dir.join(VECTOR_INDEX_FAST_FILENAME);
        write_index_file(
            &fast_path,
            &[("doc-a", &[1.0, 0.0]), ("doc-b", &[0.0, 1.0])],
        )
        .expect("write fast");

        let index = TwoTierIndex::open(&dir, TwoTierConfig::default()).expect("open");
        let hits = index.search_fast(&[1.0, 0.0], 100).expect("search k=100");
        assert_eq!(hits.len(), 2);
    }

    #[test]
    fn quality_scores_empty_indices_returns_empty() {
        let dir = temp_index_dir("empty-indices");
        fs::create_dir_all(&dir).expect("create temp dir");
        let fast_path = dir.join(VECTOR_INDEX_FAST_FILENAME);
        let quality_path = dir.join(VECTOR_INDEX_QUALITY_FILENAME);
        write_index_file(&fast_path, &[("doc-a", &[1.0, 0.0])]).expect("write fast");
        write_index_file(&quality_path, &[("doc-a", &[1.0, 0.0])]).expect("write quality");

        let index = TwoTierIndex::open(&dir, TwoTierConfig::default()).expect("open");
        let scores = index
            .quality_scores_for_hits(&[1.0, 0.0], &[])
            .expect("empty indices");
        assert!(scores.is_empty());
    }

    #[test]
    fn quality_scores_full_coverage() {
        let dir = temp_index_dir("full-quality");
        fs::create_dir_all(&dir).expect("create temp dir");
        let fast_path = dir.join(VECTOR_INDEX_FAST_FILENAME);
        let quality_path = dir.join(VECTOR_INDEX_QUALITY_FILENAME);

        write_index_file(
            &fast_path,
            &[("doc-a", &[1.0, 0.0, 0.0]), ("doc-b", &[0.0, 1.0, 0.0])],
        )
        .expect("write fast");

        write_index_file(
            &quality_path,
            &[("doc-a", &[0.0, 0.0, 1.0]), ("doc-b", &[0.0, 1.0, 0.0])],
        )
        .expect("write quality");

        let index = TwoTierIndex::open(&dir, TwoTierConfig::default()).expect("open");
        assert!(index.has_quality_for_index(0));
        assert!(index.has_quality_for_index(1));

        let hits = vec![
            VectorHit {
                index: 0,
                score: 0.0,
                doc_id: "doc-a".into(),
            },
            VectorHit {
                index: 1,
                score: 0.0,
                doc_id: "doc-b".into(),
            },
        ];
        let scores = index
            .quality_scores_for_hits(&[0.0, 1.0, 0.0], &hits)
            .expect("quality scores");
        assert_eq!(scores.len(), 2);
        // doc-a quality = [0,0,1] dot [0,1,0] = 0.0
        assert!(scores[0].unwrap().abs() < 1e-6);
        // doc-b quality = [0,1,0] dot [0,1,0] = 1.0
        assert!((scores[1].unwrap() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn builder_embedder_id_chaining() {
        let dir = temp_index_dir("embedder-chain");
        let mut builder = TwoTierIndex::create(&dir, TwoTierConfig::default()).expect("builder");

        // Verify chaining returns &mut Self
        let _same_ref = builder
            .set_fast_embedder_id("custom-fast")
            .set_quality_embedder_id("custom-quality");

        builder
            .add_record("doc-a", &[1.0, 0.0], Some(&[0.0, 1.0]))
            .expect("add record");
        let index = builder.finish().expect("finish");
        assert_eq!(index.doc_count(), 1);
    }

    // ─── Embedding-space identity retention (bd-9xuj T2-C2) ─────────────────

    #[test]
    fn builder_finish_retains_declared_typed_identity() {
        let dir = temp_index_dir("typed-identity-retention");
        let fast_bundle = EmbeddingIdentityBundleV1::explicit_test_model("builder-fast-model", 4);
        let quality_bundle =
            EmbeddingIdentityBundleV1::explicit_test_model("builder-quality-model", 4);

        let mut builder = TwoTierIndex::create(&dir, TwoTierConfig::default()).expect("builder");
        builder.set_fast_embedder_id("op-fast-id");
        builder.set_quality_embedder_id("op-quality-id");
        builder
            .set_fast_identity(&fast_bundle)
            .expect("declare fast identity");
        builder
            .set_quality_identity(&quality_bundle)
            .expect("declare quality identity");
        builder
            .add_record("doc-a", &[1.0, 0.0, 0.0, 0.0], Some(&[0.0, 1.0, 0.0, 0.0]))
            .expect("add record");
        let index = builder.finish().expect("finish");

        // The finished index carries the REAL typed identity, per tier.
        assert_eq!(
            index.fast_space_fingerprint_hex(),
            Some(fast_bundle.space.fingerprint().as_str())
        );
        assert_eq!(
            index.quality_space_fingerprint_hex(),
            Some(quality_bundle.space.fingerprint().as_str())
        );
        assert_ne!(
            index.fast_space_fingerprint_hex(),
            index.quality_space_fingerprint_hex(),
            "distinct producing models must stay distinct per tier"
        );
        assert_eq!(
            index
                .fast_declared_identity()
                .map(EmbeddingIdentityBundleV1::fingerprint),
            Some(fast_bundle.fingerprint()),
            "the full producing bundle survives finish for the admission law"
        );
        assert_eq!(
            index
                .quality_declared_identity()
                .map(EmbeddingIdentityBundleV1::fingerprint),
            Some(quality_bundle.fingerprint())
        );

        // The operational id string is untouched by the typed declaration;
        // the v1 header revision carries the complete producer bundle fingerprint.
        assert_eq!(index.fast_embedder_id(), "op-fast-id");
        assert_eq!(index.quality_embedder_id(), Some("op-quality-id"));
        assert_eq!(index.fast_embedder_revision(), fast_bundle.fingerprint());
        assert_eq!(
            index.quality_embedder_revision(),
            Some(quality_bundle.fingerprint().as_str())
        );
        drop(index);

        // Reopen from disk: the v1 artifacts persist id/revision strings but
        // NO space identity — absence stays typed (LegacyUnidentified), and
        // is never re-fabricated from the surviving strings.
        let reopened = TwoTierIndex::open(&dir, TwoTierConfig::default()).expect("reopen");
        assert_eq!(reopened.fast_embedder_id(), "op-fast-id");
        assert_eq!(
            reopened.fast_embedder_revision(),
            fast_bundle.fingerprint(),
            "the declared revision must survive persistence in the v1 header"
        );
        assert_eq!(reopened.fast_space_fingerprint_hex(), None);
        assert_eq!(reopened.quality_space_fingerprint_hex(), None);
        assert!(reopened.fast_declared_identity().is_none());
        assert!(reopened.quality_declared_identity().is_none());
    }

    #[test]
    fn builder_finish_rejects_identity_not_describing_vectors() -> Result<(), String> {
        // A 16-dim space cannot describe 4-dim written vectors: the claim is
        // checked against what was actually written, never trusted alone.
        let dir = temp_index_dir("typed-identity-dim-mismatch");
        let wrong_bundle = EmbeddingIdentityBundleV1::explicit_test_model("wrong-dim-model", 16);

        let mut builder = TwoTierIndex::create(&dir, TwoTierConfig::default()).expect("builder");
        builder
            .set_fast_identity(&wrong_bundle)
            .expect("bundle itself is coherent; the mismatch is against the records");
        builder
            .add_record("doc-a", &[1.0, 0.0, 0.0, 0.0], None)
            .expect("add record");
        let error = builder
            .finish()
            .expect_err("a non-describing identity must be rejected at finish");
        let rendered = format!("{error:?}");
        let SearchError::InvalidConfig { field, value, .. } = error else {
            return Err(format!("expected InvalidConfig, got {rendered}"));
        };
        assert_eq!(field, "fast_identity.space.dimension");
        assert_eq!(value, "16");

        // Quality arm: same law, its own field name.
        let mut builder = TwoTierIndex::create(&dir, TwoTierConfig::default()).expect("builder");
        builder
            .set_quality_identity(&wrong_bundle)
            .expect("bundle itself is coherent");
        builder
            .add_record("doc-a", &[1.0, 0.0, 0.0, 0.0], Some(&[0.0, 1.0, 0.0, 0.0]))
            .expect("add record");
        let error = builder
            .finish()
            .expect_err("a non-describing quality identity must be rejected at finish");
        let rendered = format!("{error:?}");
        let SearchError::InvalidConfig { field, value, .. } = error else {
            return Err(format!("expected InvalidConfig, got {rendered}"));
        };
        assert_eq!(field, "quality_identity.space.dimension");
        assert_eq!(value, "16");

        Ok(())
    }

    #[test]
    fn builder_quality_identity_without_quality_tier_is_dropped() {
        // A declared quality identity with no quality records written must
        // NOT be attached: this build produced no quality tier, and the
        // declaration must never end up describing a stale or absent one.
        let dir = temp_index_dir("typed-identity-no-quality");
        let quality_bundle = EmbeddingIdentityBundleV1::explicit_test_model("unused-quality", 4);

        let mut builder = TwoTierIndex::create(&dir, TwoTierConfig::default()).expect("builder");
        builder
            .set_quality_identity(&quality_bundle)
            .expect("declare quality identity");
        builder
            .add_record("doc-a", &[1.0, 0.0, 0.0, 0.0], None)
            .expect("add fast-only record");
        let index = builder.finish().expect("finish fast-only build");
        assert!(!index.has_quality_index());
        assert_eq!(index.quality_space_fingerprint_hex(), None);
        assert!(index.quality_declared_identity().is_none());
    }

    #[test]
    fn builder_without_identity_stays_legacy_unidentified() {
        // The pre-C2 builder path, byte-compatible: no declaration, empty
        // header revision, and the typed-absent identity state throughout.
        let dir = temp_index_dir("typed-identity-legacy");
        let mut builder = TwoTierIndex::create(&dir, TwoTierConfig::default()).expect("builder");
        builder
            .add_record("doc-a", &[1.0, 0.0], Some(&[0.0, 1.0]))
            .expect("add record");
        let index = builder.finish().expect("finish");
        assert_eq!(index.fast_space_fingerprint_hex(), None);
        assert_eq!(index.quality_space_fingerprint_hex(), None);
        assert!(index.fast_declared_identity().is_none());
        assert!(index.quality_declared_identity().is_none());
        assert_eq!(index.fast_embedder_revision(), "");
        assert_eq!(index.quality_embedder_revision(), Some(""));
    }

    #[test]
    fn semantic_vector_with_tier_reports_serving_tier() {
        // doc-a exists in both tiers; doc-b is fast-only. The provenance twin
        // must (1) return exactly what semantic_vector_for_doc_id returns,
        // (2) name the tier that served it, and (3) join to that tier's
        // space through space_fingerprint_hex_for_tier.
        let dir = temp_index_dir("semantic-vector-tier");
        let fast_bundle = EmbeddingIdentityBundleV1::explicit_test_model("svt-fast-model", 4);
        let quality_bundle = EmbeddingIdentityBundleV1::explicit_test_model("svt-quality-model", 4);

        let mut builder = TwoTierIndex::create(&dir, TwoTierConfig::default()).expect("builder");
        builder
            .set_fast_identity(&fast_bundle)
            .expect("declare fast identity");
        builder
            .set_quality_identity(&quality_bundle)
            .expect("declare quality identity");
        builder
            .add_record("doc-a", &[1.0, 0.0, 0.0, 0.0], Some(&[0.0, 1.0, 0.0, 0.0]))
            .expect("add doc-a");
        builder
            .add_record("doc-b", &[0.0, 0.0, 1.0, 0.0], None)
            .expect("add doc-b");
        let index = builder.finish().expect("finish");

        // Quality-covered doc: served from the quality tier.
        let (tier, vector) = index
            .semantic_vector_with_tier_for_doc_id("doc-a")
            .expect("lookup doc-a")
            .expect("doc-a exists");
        assert_eq!(tier, SemanticVectorTier::Quality);
        assert_eq!(
            Some(vector.clone()),
            index
                .semantic_vector_for_doc_id("doc-a")
                .expect("legacy lookup doc-a"),
            "the provenance twin must return exactly the legacy accessor's vector"
        );
        assert_eq!(
            index.space_fingerprint_hex_for_tier(tier),
            Some(quality_bundle.space.fingerprint().as_str()),
            "Quality provenance joins to the quality tier's space"
        );

        // Quality-missing doc: the silent fast fallback, now observable.
        let (tier, vector) = index
            .semantic_vector_with_tier_for_doc_id("doc-b")
            .expect("lookup doc-b")
            .expect("doc-b exists");
        assert_eq!(tier, SemanticVectorTier::Fast);
        assert_eq!(
            Some(vector),
            index
                .semantic_vector_for_doc_id("doc-b")
                .expect("legacy lookup doc-b")
        );
        assert_eq!(
            index.space_fingerprint_hex_for_tier(tier),
            Some(fast_bundle.space.fingerprint().as_str()),
            "Fast provenance joins to the fast tier's space"
        );

        // Missing doc: both accessors agree on absence.
        assert!(
            index
                .semantic_vector_with_tier_for_doc_id("doc-missing")
                .expect("lookup missing")
                .is_none()
        );
        assert!(
            index
                .semantic_vector_for_doc_id("doc-missing")
                .expect("legacy lookup missing")
                .is_none()
        );
    }

    #[test]
    fn builder_fast_only_no_quality_index_created() {
        let dir = temp_index_dir("fast-only-builder");
        let mut builder = TwoTierIndex::create(&dir, TwoTierConfig::default()).expect("builder");
        builder
            .add_fast_record("doc-a", &[1.0, 0.0, 0.0])
            .expect("fast a");
        builder
            .add_fast_record("doc-b", &[0.0, 1.0, 0.0])
            .expect("fast b");

        let index = builder.finish().expect("finish");
        assert_eq!(index.doc_count(), 2);
        assert!(!index.has_quality_index());
        assert!(!dir.join(VECTOR_INDEX_QUALITY_FILENAME).exists());
    }

    #[test]
    fn builder_add_record_with_quality_creates_both_tiers() {
        let dir = temp_index_dir("both-tiers-builder");
        let mut builder = TwoTierIndex::create(&dir, TwoTierConfig::default()).expect("builder");
        builder
            .add_record("doc-a", &[1.0, 0.0], Some(&[0.5, 0.5, 0.0]))
            .expect("add doc-a");
        builder
            .add_record("doc-b", &[0.0, 1.0], Some(&[0.0, 0.5, 0.5]))
            .expect("add doc-b");

        let index = builder.finish().expect("finish");
        assert_eq!(index.doc_count(), 2);
        assert!(index.has_quality_index());
        assert!(index.has_quality_for_index(0));
        assert!(index.has_quality_for_index(1));
    }

    #[test]
    fn builder_preserves_all_doc_ids() {
        let dir = temp_index_dir("all-docids");
        let mut builder = TwoTierIndex::create(&dir, TwoTierConfig::default()).expect("builder");
        let names = ["zebra", "apple", "mango", "banana"];
        for name in &names {
            builder
                .add_fast_record(*name, &[1.0, 0.0])
                .expect("add record");
        }
        let index = builder.finish().expect("finish");
        assert_eq!(index.doc_count(), 4);
        let ids: Vec<String> = index
            .iter_doc_ids()
            .collect::<SearchResult<_>>()
            .expect("ids");
        let mut actual: Vec<&str> = ids.iter().map(String::as_str).collect();
        actual.sort_unstable();
        let mut expected = names.to_vec();
        expected.sort_unstable();
        assert_eq!(actual, expected);
    }

    #[test]
    fn fast_index_for_doc_id_empty_string_returns_none() {
        let dir = temp_index_dir("empty-docid-lookup");
        fs::create_dir_all(&dir).expect("create temp dir");
        let fast_path = dir.join(VECTOR_INDEX_FAST_FILENAME);
        write_index_file(&fast_path, &[("doc-a", &[1.0, 0.0])]).expect("write fast");

        let index = TwoTierIndex::open(&dir, TwoTierConfig::default()).expect("open");
        assert_eq!(index.fast_index_for_doc_id("").unwrap(), None);
    }

    #[test]
    fn has_quality_for_index_boundary_last_valid() {
        let dir = temp_index_dir("boundary-last");
        fs::create_dir_all(&dir).expect("create temp dir");
        let fast_path = dir.join(VECTOR_INDEX_FAST_FILENAME);
        let quality_path = dir.join(VECTOR_INDEX_QUALITY_FILENAME);

        write_index_file(
            &fast_path,
            &[
                ("doc-a", &[1.0, 0.0]),
                ("doc-b", &[0.0, 1.0]),
                ("doc-c", &[0.5, 0.5]),
            ],
        )
        .expect("write fast");

        // Quality only has last doc
        write_index_file(&quality_path, &[("doc-c", &[0.5, 0.5])]).expect("write quality");

        let index = TwoTierIndex::open(&dir, TwoTierConfig::default()).expect("open");
        assert!(!index.has_quality_for_index(0));
        assert!(!index.has_quality_for_index(1));
        assert!(index.has_quality_for_index(2)); // last valid index
        assert!(!index.has_quality_for_index(3)); // out of bounds
    }

    #[test]
    fn quality_scores_no_quality_index_ignores_query_dimension() {
        // When there's no quality index, any query dimension is accepted (returns all 0.0)
        let dir = temp_index_dir("no-quality-any-dim");
        fs::create_dir_all(&dir).expect("create temp dir");
        let fast_path = dir.join(VECTOR_INDEX_FAST_FILENAME);
        write_index_file(&fast_path, &[("doc-a", &[1.0, 0.0])]).expect("write fast");

        let index = TwoTierIndex::open(&dir, TwoTierConfig::default()).expect("open");
        assert!(!index.has_quality_index());

        // Use a completely different dimension query — should still return 0s
        let hits = vec![VectorHit {
            index: 0,
            score: 0.0,
            doc_id: "doc-a".into(),
        }];
        let scores = index
            .quality_scores_for_hits(&[1.0, 2.0, 3.0, 4.0, 5.0], &hits)
            .expect("any dim accepted");
        assert_eq!(scores, vec![None]);
    }

    #[test]
    fn search_fast_returns_correct_doc_ids() {
        let dir = temp_index_dir("correct-docids");
        fs::create_dir_all(&dir).expect("create temp dir");
        let fast_path = dir.join(VECTOR_INDEX_FAST_FILENAME);
        write_index_file(
            &fast_path,
            &[
                ("alpha", &[1.0, 0.0, 0.0]),
                ("beta", &[0.0, 1.0, 0.0]),
                ("gamma", &[0.0, 0.0, 1.0]),
            ],
        )
        .expect("write fast");

        let index = TwoTierIndex::open(&dir, TwoTierConfig::default()).expect("open");

        // Query aligned with beta
        let hits = index
            .search_fast(&[0.0, 1.0, 0.0], 1)
            .expect("search for beta");
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].doc_id, "beta");

        // Query aligned with gamma
        let hits = index
            .search_fast(&[0.0, 0.0, 1.0], 1)
            .expect("search for gamma");
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].doc_id, "gamma");
    }

    #[test]
    fn builder_add_record_dimension_mismatch_in_quality() {
        let dir = temp_index_dir("record-quality-dim");
        let mut builder = TwoTierIndex::create(&dir, TwoTierConfig::default()).expect("builder");
        builder
            .add_record("doc-a", &[1.0, 0.0], Some(&[1.0, 0.0, 0.0]))
            .expect("first record ok");

        // Second record has different quality dimension
        let err = builder
            .add_record("doc-b", &[0.0, 1.0], Some(&[1.0, 0.0]))
            .expect_err("quality dim mismatch");
        assert!(matches!(
            err,
            SearchError::DimensionMismatch {
                expected: 3,
                found: 2
            }
        ));

        // A rejected pair is not a partial fast-tier success. The caller can
        // correct the quality vector and retry the same document identifier.
        builder
            .add_record("doc-b", &[0.0, 1.0], Some(&[0.0, 1.0, 0.0]))
            .expect("retry the corrected pair without a duplicate fast record");
        let index = builder.finish().expect("publish only accepted pairs");
        assert_eq!(index.doc_count(), 2);
        assert!(index.has_quality_for_index(0));
        assert!(index.has_quality_for_index(1));
        let hits = index.search_fast(&[0.0, 1.0], 1).expect("search retry");
        assert_eq!(hits[0].doc_id, "doc-b");
        let quality = index
            .quality_scores_for_hits(&[0.0, 1.0, 0.0], &hits)
            .expect("score the corrected quality vector");
        assert_eq!(quality, vec![Some(1.0)]);
    }

    #[test]
    fn open_nonexistent_directory_returns_error() {
        let dir = temp_index_dir("nonexistent-subdir");
        // Don't create the directory
        let result = TwoTierIndex::open(&dir, TwoTierConfig::default());
        assert!(result.is_err());
    }

    // ─── bd-3szp tests end ───

    // ─── Attested vs declared identity discriminator (bd-9xuj T2-C4-write) ──

    use frankensearch_core::generation::{
        ArtifactGenerationIdentityV1, EmbeddingArtifactIdentityV1, EmbeddingSpaceKindV1,
        QuantizationFormat,
    };

    /// Identity binding for `model_id` with canonical FSVI v2 storage, plus
    /// the artifact's persisted-storage identity bundle.
    fn fsvi_v2_binding(
        model_id: &str,
        dimension: u32,
        sequence: u64,
    ) -> (FsviV2IdentityBinding, EmbeddingIdentityBundleV1) {
        let mut identity = EmbeddingIdentityBundleV1::explicit_test_model(model_id, dimension);
        "fsvi-v2".clone_into(&mut identity.storage.format);
        identity.storage.quantization = QuantizationFormat::F16;
        "little-endian".clone_into(&mut identity.storage.endianness);
        let generation =
            ArtifactGenerationIdentityV1::new(sequence, [0x4d; 16]).expect("valid test generation");
        let binding = FsviV2IdentityBinding::new(
            generation,
            identity.freeze().expect("freeze artifact identity"),
        )
        .expect("valid FSVI v2 identity binding");
        (binding, identity)
    }

    fn write_v2_tier(path: &Path, binding: &FsviV2IdentityBinding, rows: &[(&str, &[f32])]) {
        let mut writer =
            VectorIndex::create_v2(path, binding.clone()).expect("create_v2 writer for fixture");
        for (doc_id, vector) in rows {
            writer.write_record(doc_id, vector).expect("write v2 row");
        }
        writer.finish().expect("finish v2 fixture");
    }

    #[test]
    fn admitted_v2_replacement_enforces_immutable_generation_order() {
        let root = tempfile::tempdir().unwrap();
        let fast_path = root.path().join("fast.fsvi");
        let quality_path = root.path().join("quality.fsvi");
        let fast_only = TwoTierIndexPaths::new(&fast_path);
        let pair = fast_only.clone().with_quality_index(&quality_path);
        let (binding, identity) = fsvi_v2_binding("replacement", 2, 7);
        let rows: &[(&str, &[f32])] = &[("retained", &[1.0, 0.0])];
        write_v2_tier(&fast_path, &binding, rows);
        write_v2_tier(&quality_path, &binding, rows);
        let mut index = TwoTierIndex::open_admitted_v2_with_paths(
            &pair,
            TwoTierConfig::default(),
            &binding,
            Some(&binding),
        )
        .unwrap();
        let cx = Cx::for_testing();
        index
            .try_replace_admitted_v2(&cx, &pair, &binding, Some(&binding))
            .unwrap();
        let original_fast = Arc::clone(index.fast_source.admitted_owner_arc().unwrap());
        let original_quality = Arc::clone(
            index
                .quality_source
                .as_ref()
                .unwrap()
                .admitted_owner_arc()
                .unwrap(),
        );

        // These candidates are correctly encoded and individually admissible.
        // The retained generation is what makes installing them invalid.
        for generation in [
            ArtifactGenerationIdentityV1::new(6, [0x4d; 16]).unwrap(),
            ArtifactGenerationIdentityV1::new(7, [0xff; 16]).unwrap(),
        ] {
            let conflict =
                FsviV2IdentityBinding::new(generation, identity.freeze().unwrap()).unwrap();
            let path = root.path().join("conflict.fsvi");
            write_v2_tier(&path, &conflict, rows);
            let candidate = TwoTierIndexPaths::new(path);
            assert!(matches!(
                index.try_replace_admitted_v2(&cx, &candidate, &conflict, None),
                Err(SearchError::InvalidConfig { field, .. }) if field == "two_tier.replace_admitted_v2.generation"
            ));
        }
        assert!(matches!(
            index.try_replace_admitted_v2(&cx, &fast_only, &binding, None),
            Err(SearchError::InvalidConfig { field, .. }) if field == "two_tier.replace_admitted_v2.content"
        ));
        for path in [&quality_path, &fast_path] {
            // Keep IDs, dimensions, identity, count and generation identical.
            let original_bytes = fs::read(path).unwrap();
            write_v2_tier(path, &binding, &[("retained", &[0.0, 1.0])]);
            assert!(matches!(
                index.try_replace_admitted_v2(&cx, &pair, &binding, Some(&binding)),
                Err(SearchError::InvalidConfig { field, .. }) if field == "two_tier.replace_admitted_v2.content"
            ));
            fs::write(path, original_bytes).unwrap();
        }
        assert!(Arc::ptr_eq(
            index.fast_source.admitted_owner_arc().unwrap(),
            &original_fast
        ));
        assert!(Arc::ptr_eq(
            index
                .quality_source
                .as_ref()
                .unwrap()
                .admitted_owner_arc()
                .unwrap(),
            &original_quality,
        ));

        // A deliberate higher-sequence restoration can change tier topology.
        let (successor, _) = fsvi_v2_binding("replacement", 2, 8);
        write_v2_tier(&fast_path, &successor, rows);
        index
            .try_replace_admitted_v2(&cx, &fast_only, &successor, None)
            .unwrap();
        assert_eq!(index.fast_admitted_binding(), Some(&successor));
        assert!(index.quality_admitted_owner().is_none());
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn admitted_v2_pair_rejects_incoherent_tiers_before_exact_open_or_replacement() {
        let directory = tempfile::tempdir().unwrap();
        let fast_path = directory.path().join("fast.fsvi");
        let quality_path = directory.path().join("quality.fsvi");
        let (fast_binding, fast_identity) = fsvi_v2_binding("pair-fast", 2, 101);
        let (quality_binding, quality_identity) = fsvi_v2_binding("pair-quality", 2, 101);
        write_v2_tier(&fast_path, &fast_binding, &[("fast", &[1.0, 0.0])]);
        write_v2_tier(&quality_path, &quality_binding, &[("quality", &[0.0, 1.0])]);
        let paths = TwoTierIndexPaths::new(&fast_path).with_quality_index(&quality_path);
        let mut index = TwoTierIndex::open_admitted_v2_with_paths(
            &paths,
            TwoTierConfig::default(),
            &fast_binding,
            Some(&quality_binding),
        )
        .unwrap();
        assert!(!index.has_native_fast_hnsw());
        assert!(!index.has_native_quality_hnsw());
        let before_fast = Arc::clone(index.fast_source.admitted_owner_arc().unwrap());
        let before_quality = Arc::clone(
            index
                .quality_source
                .as_ref()
                .unwrap()
                .admitted_owner_arc()
                .unwrap(),
        );
        let embeddings = TieredQueryEmbeddings::progressive(
            bound_query(&fast_identity, &[1.0, 0.0]),
            bound_query(&quality_identity, &[0.0, 1.0]),
        );
        let cx = Cx::for_testing();

        for (case, expected_field) in [
            ("sequence", "two_tier.v2.generation"),
            ("incarnation", "two_tier.v2.generation"),
            ("kind", "two_tier.v2.tier_contract"),
            ("document_ids", "two_tier.v2.tier_contract"),
        ] {
            let mut candidate_identity = quality_identity.clone();
            let generation = match case {
                "sequence" => ArtifactGenerationIdentityV1::new(102, [0x4d; 16]).unwrap(),
                "incarnation" => ArtifactGenerationIdentityV1::new(101, [0x4e; 16]).unwrap(),
                "kind" => {
                    candidate_identity.space.kind = EmbeddingSpaceKindV1::Semantic;
                    candidate_identity.space.hash_control = None;
                    candidate_identity.space.artifact_manifest_fingerprint = "a".repeat(64);
                    candidate_identity.space.artifacts = vec![EmbeddingArtifactIdentityV1 {
                        role: "weights".to_owned(),
                        sha256: "b".repeat(64),
                        size: 1,
                    }];
                    quality_binding.generation()
                }
                "document_ids" => {
                    candidate_identity.input.doc_id_semantics =
                        "different-document-id-namespace".to_owned();
                    quality_binding.generation()
                }
                _ => unreachable!(),
            };
            candidate_identity.space.input_contract_fingerprint =
                candidate_identity.input.fingerprint();
            candidate_identity.producer.space_fingerprint = candidate_identity.space.fingerprint();
            let candidate_binding =
                FsviV2IdentityBinding::new(generation, candidate_identity.freeze().unwrap())
                    .unwrap();

            for empty in [false, true] {
                let candidate_path = directory.path().join(format!("{case}-{empty}.fsvi"));
                let rows: &[(&str, &[f32])] = if empty {
                    &[]
                } else {
                    &[("foreign-quality", &[0.0, 1.0])]
                };
                write_v2_tier(&candidate_path, &candidate_binding, rows);
                let candidate_owner =
                    admit_v2_tier(&candidate_path, &candidate_binding, "quality").unwrap();
                // Both artifacts individually admit and their legacy nonces
                // agree, including an empty but incompatible quality tier.
                assert_eq!(
                    before_fast.index.publication_nonce(),
                    candidate_owner.index.publication_nonce()
                );
                let candidate_paths =
                    TwoTierIndexPaths::new(&fast_path).with_quality_index(&candidate_path);
                let error = TwoTierIndex::open_admitted_v2_with_paths(
                    &candidate_paths,
                    TwoTierConfig::default(),
                    &fast_binding,
                    Some(&candidate_binding),
                )
                .expect_err("incoherent tiers cannot become an exact-search index");
                assert!(
                    matches!(error, SearchError::InvalidConfig { field, .. }
                        if field == expected_field),
                    "{case}, empty={empty}"
                );
                let error = index
                    .try_replace_admitted_v2(
                        &cx,
                        &candidate_paths,
                        &fast_binding,
                        Some(&candidate_binding),
                    )
                    .expect_err("refused pair must not replace either incumbent owner");
                assert!(matches!(error, SearchError::InvalidConfig { field, .. }
                    if field == expected_field));
                assert!(Arc::ptr_eq(
                    index.fast_source.admitted_owner_arc().unwrap(),
                    &before_fast
                ));
                assert!(Arc::ptr_eq(
                    index
                        .quality_source
                        .as_ref()
                        .unwrap()
                        .admitted_owner_arc()
                        .unwrap(),
                    &before_quality
                ));
                assert_eq!(index.fast_index_path(), paths.fast_index());
                assert_eq!(index.quality_index_path(), paths.quality_index());
                let activated = index
                    .activate_owner_backed_search(&cx, &embeddings)
                    .unwrap();
                assert_eq!(activated.search_fast(1).unwrap()[0].doc_id, "fast");
                assert_eq!(activated.search_quality(1).unwrap()[0].doc_id, "quality");
            }
        }
    }

    #[test]
    fn admitted_v2_pair_uses_full_generation_and_preserves_independent_coverage() {
        for coverage in ["partial", "disjoint", "empty"] {
            let directory = tempfile::tempdir().unwrap();
            let fast_path = directory.path().join("fast.fsvi");
            let quality_path = directory.path().join("quality.fsvi");
            let (fast_binding, fast_identity) = fsvi_v2_binding("pair-fast", 2, 103);
            let (quality_binding, mut quality_identity) = fsvi_v2_binding("pair-quality", 3, 103);
            quality_identity.input.document_instruction =
                "quality-specific document instruction".to_owned();
            quality_identity.space.input_contract_fingerprint =
                quality_identity.input.fingerprint();
            quality_identity.producer.space_fingerprint = quality_identity.space.fingerprint();
            let quality_binding = FsviV2IdentityBinding::new(
                quality_binding.generation(),
                quality_identity.freeze().unwrap(),
            )
            .unwrap();
            write_v2_tier(
                &fast_path,
                &fast_binding,
                &[("shared", &[1.0, 0.0]), ("fast-only", &[0.0, 1.0])],
            );
            let rows: &[(&str, &[f32])] = match coverage {
                "partial" => &[
                    ("shared", &[1.0, 0.0, 0.0]),
                    ("quality-only", &[0.0, 1.0, 0.0]),
                    ("another-quality-only", &[0.0, 0.0, 1.0]),
                ],
                "disjoint" => &[("quality-only", &[0.0, 1.0, 0.0])],
                "empty" => &[],
                _ => unreachable!(),
            };
            let mut writer = VectorIndex::create_v2(&quality_path, quality_binding.clone())
                .unwrap()
                .with_publication_nonce(17);
            for (doc_id, vector) in rows {
                writer.write_record(doc_id, vector).unwrap();
            }
            writer.finish().unwrap();
            let paths = TwoTierIndexPaths::new(&fast_path).with_quality_index(&quality_path);
            let index = TwoTierIndex::open_admitted_v2_with_paths(
                &paths,
                TwoTierConfig::default(),
                &fast_binding,
                Some(&quality_binding),
            )
            .expect("one full generation may have independent tier coverage and legacy nonces");
            assert_ne!(
                index.fast_tier().publication_nonce(),
                index.quality_tier().unwrap().publication_nonce()
            );
            assert_eq!(index.fast_dimension(), 2);
            assert_eq!(index.quality_dimension(), Some(3));
            assert_eq!(index.quality_tier().unwrap().record_count(), rows.len());
            let embeddings = TieredQueryEmbeddings::progressive(
                bound_query(&fast_identity, &[0.0, 1.0]),
                bound_query(&quality_identity, &[0.0, 1.0, 0.0]),
            );
            let activated = index
                .activate_owner_backed_search(&Cx::for_testing(), &embeddings)
                .unwrap();
            assert_eq!(activated.search_fast(1).unwrap()[0].doc_id, "fast-only");
            let quality_hits = activated.search_quality(3).unwrap();
            assert_eq!(quality_hits.len(), rows.len());
            if !rows.is_empty() {
                assert_eq!(quality_hits[0].doc_id, "quality-only");
            }
        }
    }

    #[test]
    fn admitted_v2_open_reports_header_attested_identity() {
        // Isolated dir: exact admission snapshots the containing directory
        // and fails closed when sibling files churn it, so the shared test
        // temp dir is not a legal admission site (see 58726e26).
        let dir = temp_index_dir("admitted-v2-attested");
        fs::create_dir_all(&dir).expect("create temp dir");
        let fast_path = dir.join(VECTOR_INDEX_FAST_FILENAME);
        let quality_path = dir.join(VECTOR_INDEX_QUALITY_FILENAME);
        let (fast_binding, fast_identity) = fsvi_v2_binding("attested-fast-model", 4, 3);
        let (quality_binding, quality_identity) = fsvi_v2_binding("attested-quality-model", 4, 3);
        let rows: [(&str, &[f32]); 2] = [
            ("doc-a", &[1.0, 0.0, 0.0, 0.0]),
            ("doc-b", &[0.0, 1.0, 0.0, 0.0]),
        ];
        write_v2_tier(&fast_path, &fast_binding, &rows);
        write_v2_tier(&quality_path, &quality_binding, &rows);

        // Plain discovery/open can never reach a v2 tier: VectorIndex::open
        // is strictly v1, so the attested state is unreachable except through
        // exact admission.
        let plain = TwoTierIndex::open(&dir, TwoTierConfig::default());
        assert!(
            matches!(plain, Err(SearchError::IndexVersionMismatch { .. })),
            "plain open must reject v2 bytes, got {plain:?}"
        );

        let paths = TwoTierIndexPaths::new(&fast_path).with_quality_index(&quality_path);
        let index = TwoTierIndex::open_admitted_v2_with_paths(
            &paths,
            TwoTierConfig::default(),
            &fast_binding,
            Some(&quality_binding),
        )
        .expect("admit both v2 tiers");

        assert!(
            index.fast_identity_is_attested(),
            "identity parsed from the artifact's validated v2 header is ATTESTED"
        );
        assert!(index.quality_identity_is_attested());
        assert_eq!(
            index.fast_space_fingerprint_hex(),
            Some(fast_identity.space.fingerprint().as_str()),
            "the join key must be the header's space fingerprint, bit-for-bit"
        );
        assert_eq!(
            index.quality_space_fingerprint_hex(),
            Some(quality_identity.space.fingerprint().as_str())
        );
        assert!(
            index.fast_declared_identity().is_none(),
            "attested identity is not a builder declaration"
        );
        assert!(index.quality_declared_identity().is_none());
        assert_eq!(index.doc_count(), 2);
        let hits = search_admitted_fast_fixture(&index, &[0.0, 1.0, 0.0, 0.0], 1)
            .expect("search admitted v2 fast tier");
        assert_eq!(hits[0].doc_id, "doc-b");
    }

    #[test]
    fn builder_declared_identity_is_never_attested() {
        // The C4-write discriminator half of red proof (c): a builder-time
        // declaration retains the identity (C2) but must NOT read as
        // attested — the persisted artifacts are v1 and their headers attest
        // nothing.
        let dir = temp_index_dir("declared-not-attested");
        let fast_bundle = EmbeddingIdentityBundleV1::explicit_test_model("declared-fast", 4);
        let quality_bundle = EmbeddingIdentityBundleV1::explicit_test_model("declared-quality", 4);
        let mut builder = TwoTierIndex::create(&dir, TwoTierConfig::default()).expect("builder");
        builder
            .set_fast_identity(&fast_bundle)
            .expect("declare fast identity");
        builder
            .set_quality_identity(&quality_bundle)
            .expect("declare quality identity");
        builder
            .add_record("doc-a", &[1.0, 0.0, 0.0, 0.0], Some(&[0.0, 1.0, 0.0, 0.0]))
            .expect("add record");
        let index = builder.finish().expect("finish");

        assert!(
            index.fast_space_fingerprint_hex().is_some()
                && index.fast_declared_identity().is_some(),
            "the declaration is retained (C2)…"
        );
        assert!(
            !index.fast_identity_is_attested(),
            "…but a declaration is a process-local claim, never a header attestation"
        );
        assert!(!index.quality_identity_is_attested());

        drop(index);
        let reopened = TwoTierIndex::open(&dir, TwoTierConfig::default()).expect("reopen");
        assert!(!reopened.fast_identity_is_attested());
        assert!(!reopened.quality_identity_is_attested());
        assert_eq!(reopened.fast_space_fingerprint_hex(), None);
    }

    #[test]
    fn admitted_v2_open_validates_tier_bindings_before_artifact_io() {
        let dir = temp_index_dir("admitted-v2-missing-binding");
        fs::create_dir_all(&dir).expect("create temp dir");
        let fast_path = dir.join(VECTOR_INDEX_FAST_FILENAME);
        let quality_path = dir.join(VECTOR_INDEX_QUALITY_FILENAME);
        let (fast_binding, _) = fsvi_v2_binding("binding-gap-fast", 4, 1);
        let (quality_binding, _) = fsvi_v2_binding("binding-gap-quality", 4, 1);
        let fast_only = TwoTierIndexPaths::new(&fast_path);
        let pair = fast_only.clone().with_quality_index(&quality_path);
        let (foreign, _) = fsvi_v2_binding("binding-gap-quality", 4, 2);
        // Both paths are absent. A contract refusal must precede artifact I/O.
        for (paths, binding, expected_field) in [
            (&pair, None, "two_tier.quality_v2_admission"),
            (
                &fast_only,
                Some(&quality_binding),
                "two_tier.quality_v2_admission",
            ),
            (&pair, Some(&foreign), "two_tier.v2.generation"),
        ] {
            let error = TwoTierIndex::open_admitted_v2_with_paths(
                paths,
                TwoTierConfig::default(),
                &fast_binding,
                binding,
            )
            .expect_err("incoherent tier selection must fail before opening the fast path");
            assert!(matches!(
                error, SearchError::InvalidConfig { field, .. } if field == expected_field
            ));
        }
        let rows: &[(&str, &[f32])] = &[("doc-a", &[1.0, 0.0, 0.0, 0.0])];
        write_v2_tier(&fast_path, &fast_binding, rows);
        write_v2_tier(&quality_path, &quality_binding, rows);
        let opened = TwoTierIndex::open_admitted_v2_with_paths(
            &pair,
            TwoTierConfig::default(),
            &fast_binding,
            Some(&quality_binding),
        )
        .expect("a coherent request still admits both files");
        assert_eq!(opened.quality_admitted_binding(), Some(&quality_binding));
    }

    #[test]
    fn admitted_v2_open_rejects_foreign_binding() {
        let dir = temp_index_dir("admitted-v2-foreign-binding");
        fs::create_dir_all(&dir).expect("create temp dir");
        let fast_path = dir.join(VECTOR_INDEX_FAST_FILENAME);
        let (fast_binding, _) = fsvi_v2_binding("real-artifact-model", 4, 1);
        let rows: [(&str, &[f32]); 1] = [("doc-a", &[1.0, 0.0, 0.0, 0.0])];
        write_v2_tier(&fast_path, &fast_binding, &rows);

        let (foreign_binding, _) = fsvi_v2_binding("foreign-expectation-model", 4, 1);
        let paths = TwoTierIndexPaths::new(&fast_path);
        let error = TwoTierIndex::open_admitted_v2_with_paths(
            &paths,
            TwoTierConfig::default(),
            &foreign_binding,
            None,
        )
        .expect_err("admission against a foreign identity binding must be refused");
        assert!(
            matches!(
                error,
                SearchError::InvalidConfig { ref field, .. }
                    if field == "two_tier.fast_v2_admission"
            ),
            "got {error:?}"
        );
    }

    // ─── C4-write r2: retained sealed owners + read-only observation ─────

    /// NO-GO item 3 repair: exact v2 admission must retain the complete
    /// `ValidatedFsviBytes` owner per tier — byte capability, witness, and
    /// publication state — instead of peeling `validated.index` and dropping
    /// the rest. Red on 868c0801: `fast_admitted_owner` does not exist there
    /// (the owner was destructured away), so this test cannot compile.
    #[test]
    fn admitted_v2_open_retains_sealed_owners_in_full() {
        let dir = temp_index_dir("admitted-v2-retained-owners");
        fs::create_dir_all(&dir).expect("create temp dir");
        let fast_path = dir.join(VECTOR_INDEX_FAST_FILENAME);
        let quality_path = dir.join(VECTOR_INDEX_QUALITY_FILENAME);
        let (fast_binding, _) = fsvi_v2_binding("retained-fast-model", 4, 5);
        let (quality_binding, _) = fsvi_v2_binding("retained-quality-model", 4, 5);
        let rows: [(&str, &[f32]); 2] = [
            ("doc-a", &[1.0, 0.0, 0.0, 0.0]),
            ("doc-b", &[0.0, 1.0, 0.0, 0.0]),
        ];
        write_v2_tier(&fast_path, &fast_binding, &rows);
        write_v2_tier(&quality_path, &quality_binding, &rows);

        let paths = TwoTierIndexPaths::new(&fast_path).with_quality_index(&quality_path);
        let index = TwoTierIndex::open_admitted_v2_with_paths(
            &paths,
            TwoTierConfig::default(),
            &fast_binding,
            Some(&quality_binding),
        )
        .expect("admit both v2 tiers");

        let fast_owner = index
            .fast_admitted_owner()
            .expect("fast admission owner must be retained");
        let quality_owner = index
            .quality_admitted_owner()
            .expect("quality admission owner must be retained");
        assert_eq!(fast_owner.witness().record_count, 2);
        assert_eq!(quality_owner.witness().record_count, 2);
        assert!(
            fast_owner.published_wal_absent(),
            "canonical pathname admission proves WAL absence; the publication \
             state must survive into the retained owner"
        );
        assert!(quality_owner.published_wal_absent());
        assert_eq!(
            fast_owner.owned_byte_len(),
            usize::try_from(fs::metadata(&fast_path).expect("stat fast").len())
                .expect("length fits usize"),
            "the retained owner holds the complete admitted byte image"
        );
        // The retained owner and the served tier are the same admission, not
        // a re-open: identity metadata must agree bit-for-bit.
        assert!(index.fast_identity_is_attested());
        assert_eq!(
            index.fast_space_fingerprint_hex(),
            Some(crate::fingerprint_hex(&fast_owner.identity_v2().space_fingerprint).as_str())
        );
    }

    /// Required test (iv): after admission, replacing the underlying file
    /// does not affect the retained owner's reads — the `Arc`'d bytes are
    /// the authority (owner contract, lib.rs).
    #[test]
    fn admitted_owner_reads_survive_path_replacement() {
        let dir = temp_index_dir("admitted-v2-path-replacement");
        fs::create_dir_all(&dir).expect("create temp dir");
        let fast_path = dir.join(VECTOR_INDEX_FAST_FILENAME);
        let (fast_binding, _) = fsvi_v2_binding("replacement-proof-model", 4, 9);
        let rows: [(&str, &[f32]); 2] = [
            ("doc-a", &[1.0, 0.0, 0.0, 0.0]),
            ("doc-b", &[0.0, 1.0, 0.0, 0.0]),
        ];
        write_v2_tier(&fast_path, &fast_binding, &rows);

        let paths = TwoTierIndexPaths::new(&fast_path);
        let index = TwoTierIndex::open_admitted_v2_with_paths(
            &paths,
            TwoTierConfig::default(),
            &fast_binding,
            None,
        )
        .expect("admit fast v2 tier");
        let witness_before = index
            .fast_admitted_owner()
            .expect("retained owner")
            .witness()
            .clone();
        let hits_before = search_admitted_fast_fixture(&index, &[0.0, 1.0, 0.0, 0.0], 1)
            .expect("search before replacement");
        assert_eq!(hits_before[0].doc_id, "doc-b");

        // Rename the source away, then plant garbage at the original path.
        let renamed = dir.join("vector.fast.idx.renamed-away");
        fs::rename(&fast_path, &renamed).expect("rename admitted source");
        fs::write(&fast_path, b"garbage-not-an-index").expect("plant garbage");

        let owner = index.fast_admitted_owner().expect("retained owner");
        assert_eq!(
            owner.witness(),
            &witness_before,
            "witness is part of the sealed owner, not re-derived from the path"
        );
        let hits_after = search_admitted_fast_fixture(&index, &[0.0, 1.0, 0.0, 0.0], 1)
            .expect("search after replacement");
        assert_eq!(
            hits_after[0].doc_id, "doc-b",
            "reads must serve the admitted Arc'd bytes, never the pathname"
        );
        assert_eq!(owner.row(0).expect("row 0").doc_id(), "doc-a");
        assert_eq!(index.doc_count(), 2);
    }

    /// C2, the mutation classes `admitted_owner_reads_survive_path_replacement`
    /// does not reach. Rename-then-plant only proves the owner ignores the
    /// PATHNAME. These three mutate the admitted inode itself -- truncated in
    /// place, overwritten in place with a same-length foreign image, and
    /// replaced by a fresh file that reuses the freed descriptor slot -- which
    /// is what a mapping-backed or lazily re-read owner would actually
    /// observe. Every borrowed view, the witness, and the served rows must be
    /// unchanged, because the admitted bytes are the authority.
    #[test]
    fn admitted_owner_survives_in_place_truncation_swap_and_descriptor_reuse() {
        let dir = temp_index_dir("admitted-v2-inode-mutation");
        fs::create_dir_all(&dir).expect("create temp dir");
        let fast_path = dir.join(VECTOR_INDEX_FAST_FILENAME);
        let (fast_binding, _) = fsvi_v2_binding("inode-mutation-model", 4, 11);
        let rows: [(&str, &[f32]); 2] = [
            ("doc-a", &[1.0, 0.0, 0.0, 0.0]),
            ("doc-b", &[0.0, 1.0, 0.0, 0.0]),
        ];
        write_v2_tier(&fast_path, &fast_binding, &rows);
        let admitted_bytes = fs::read(&fast_path).expect("read admitted image");

        let paths = TwoTierIndexPaths::new(&fast_path);
        let index = TwoTierIndex::open_admitted_v2_with_paths(
            &paths,
            TwoTierConfig::default(),
            &fast_binding,
            None,
        )
        .expect("admit fast v2 tier");
        let witness_before = index
            .fast_admitted_owner()
            .expect("retained owner")
            .witness()
            .clone();
        let fingerprint_before = index.fast_space_fingerprint_hex().map(str::to_owned);

        let assert_owner_intact = |label: &str| {
            let owner = index.fast_admitted_owner().expect("retained owner");
            assert_eq!(owner.witness(), &witness_before, "{label}: witness");
            assert_eq!(
                owner.owned_byte_len(),
                admitted_bytes.len(),
                "{label}: owned byte length"
            );
            assert_eq!(
                owner.row(0).expect("row 0").doc_id(),
                "doc-a",
                "{label}: borrowed row view"
            );
            assert_eq!(
                index.fast_space_fingerprint_hex().map(str::to_owned),
                fingerprint_before,
                "{label}: space fingerprint"
            );
            assert_eq!(index.doc_count(), 2, "{label}: doc count");
            let hits = search_admitted_fast_fixture(&index, &[0.0, 1.0, 0.0, 0.0], 1)
                .unwrap_or_else(|error| panic!("{label}: search failed: {error}"));
            assert_eq!(hits[0].doc_id, "doc-b", "{label}: served rows");
        };
        assert_owner_intact("before any mutation");

        // (i) truncate the admitted inode to nothing, in place.
        fs::OpenOptions::new()
            .write(true)
            .truncate(true)
            .open(&fast_path)
            .expect("truncate admitted inode");
        assert_eq!(
            fs::metadata(&fast_path).expect("stat truncated").len(),
            0,
            "the fixture must really have truncated the source"
        );
        assert_owner_intact("after in-place truncation");

        // (ii) overwrite the same inode with a same-length foreign image, so
        // no length check could notice the substitution.
        let foreign = vec![0x5a_u8; admitted_bytes.len()];
        assert_ne!(foreign, admitted_bytes);
        fs::write(&fast_path, &foreign).expect("overwrite admitted inode in place");
        assert_owner_intact("after same-length in-place byte swap");

        // (iii) unlink and recreate, so the pathname resolves to a brand new
        // inode and the freed descriptor slot is reused by an unrelated open.
        fs::remove_file(&fast_path).expect("unlink admitted source");
        let decoy = dir.join("descriptor-reuse-decoy");
        let decoy_handle = fs::File::create(&decoy).expect("claim the freed descriptor slot");
        write_v2_tier(
            &fast_path,
            &fsvi_v2_binding("descriptor-reuse-impostor", 4, 12).0,
            &[("doc-impostor", &[0.0, 0.0, 1.0, 0.0])],
        );
        assert_owner_intact("after unlink, descriptor reuse, and re-creation");
        drop(decoy_handle);
    }

    /// C3: fast and quality owners are independent even when their identities
    /// agree on every field a subset comparison would look at. Both tiers here
    /// carry the same model id, dimension, storage identity and generation
    /// sequence, so anything that keyed off "identities compare equal" would
    /// happily serve one owner for both; the owners must still be two distinct
    /// admissions over two distinct byte images, and each tier must serve its
    /// own rows.
    #[test]
    fn same_identity_fast_and_quality_tiers_retain_independent_owners() {
        let dir = temp_index_dir("admitted-v2-independent-owners");
        fs::create_dir_all(&dir).expect("create temp dir");
        let fast_path = dir.join(VECTOR_INDEX_FAST_FILENAME);
        let quality_path = dir.join(VECTOR_INDEX_QUALITY_FILENAME);
        let (fast_binding, _) = fsvi_v2_binding("indistinguishable-model", 4, 21);
        let (quality_binding, _) = fsvi_v2_binding("indistinguishable-model", 4, 21);
        let fast_rows: [(&str, &[f32]); 2] = [
            ("doc-a", &[1.0, 0.0, 0.0, 0.0]),
            ("doc-b", &[0.0, 1.0, 0.0, 0.0]),
        ];
        let quality_rows: [(&str, &[f32]); 2] = [
            ("doc-a", &[1.0, 0.0, 0.0, 0.0]),
            ("doc-b", &[0.0, 0.0, 1.0, 0.0]),
        ];
        write_v2_tier(&fast_path, &fast_binding, &fast_rows);
        write_v2_tier(&quality_path, &quality_binding, &quality_rows);

        let paths = TwoTierIndexPaths::new(&fast_path).with_quality_index(&quality_path);
        let index = TwoTierIndex::open_admitted_v2_with_paths(
            &paths,
            TwoTierConfig::default(),
            &fast_binding,
            Some(&quality_binding),
        )
        .expect("admit both v2 tiers");

        let fast_owner = index.fast_admitted_owner().expect("fast owner");
        let quality_owner = index.quality_admitted_owner().expect("quality owner");
        assert_eq!(
            fast_owner.identity_v2().space_fingerprint,
            quality_owner.identity_v2().space_fingerprint,
            "the fixture is only meaningful while the two identities are indistinguishable"
        );
        assert!(
            !std::ptr::eq(fast_owner, quality_owner),
            "each tier retains its own admission owner"
        );
        // Distinct byte images: doc-b's vector differs between the tiers, so
        // an aliased owner would serve the fast vectors for quality reads.
        assert_ne!(
            fast_owner.witness().whole_image_sha256,
            quality_owner.witness().whole_image_sha256,
            "two independent admissions over two artifacts must witness \
             different images"
        );
        assert_eq!(
            index
                .quality_vector_for_doc_id("doc-b")
                .expect("quality vector lookup")
                .expect("doc-b is present in the quality tier"),
            vec![0.0, 0.0, 1.0, 0.0],
            "the quality tier must serve its own vectors, not the fast tier's"
        );
        assert_eq!(
            search_admitted_fast_fixture(&index, &[0.0, 1.0, 0.0, 0.0], 1).expect("fast search")[0]
                .doc_id,
            "doc-b",
            "the fast tier keeps serving its own vectors"
        );
    }

    /// C5 + C2 refresh: a refused candidate leaves the retained owner
    /// serving byte-identically, an accepted one installs, and a reader that
    /// opened its own index over the same artifacts is unaffected by either
    /// outcome. The failed and successful halves run against the SAME index
    /// in the same test, so neither can pass by the seam being inert.
    #[test]
    fn refused_candidate_leaves_the_retained_owner_serving_and_accepted_one_installs() {
        let dir = temp_index_dir("admitted-v2-candidate-refresh");
        fs::create_dir_all(&dir).expect("create temp dir");
        let fast_path = dir.join(VECTOR_INDEX_FAST_FILENAME);
        let (generation_one, _) = fsvi_v2_binding("refresh-model", 4, 31);
        let incumbent_rows: [(&str, &[f32]); 2] = [
            ("doc-a", &[1.0, 0.0, 0.0, 0.0]),
            ("doc-b", &[0.0, 1.0, 0.0, 0.0]),
        ];
        write_v2_tier(&fast_path, &generation_one, &incumbent_rows);

        let paths = TwoTierIndexPaths::new(&fast_path);
        let mut index = TwoTierIndex::open_admitted_v2_with_paths(
            &paths,
            TwoTierConfig::default(),
            &generation_one,
            None,
        )
        .expect("admit generation one");
        // An independent reader over the same artifact, held across both
        // refresh attempts.
        let reader = TwoTierIndex::open_admitted_v2_with_paths(
            &paths,
            TwoTierConfig::default(),
            &generation_one,
            None,
        )
        .expect("second reader admits generation one");

        let incumbent_witness = index
            .fast_admitted_owner()
            .expect("retained owner")
            .witness()
            .clone();
        let reader_witness = reader
            .fast_admitted_owner()
            .expect("reader owner")
            .witness()
            .clone();

        // (i) REFUSED: the artifact on disk is still generation one, but the
        // caller presents generation two's binding. Admission must reject it.
        let (generation_two, _) = fsvi_v2_binding("refresh-model", 4, 32);
        let refusal = index
            .try_replace_admitted_v2(&Cx::for_testing(), &paths, &generation_two, None)
            .expect_err("a candidate whose identity does not match the artifact is refused");
        assert!(
            matches!(
                refusal,
                SearchError::InvalidConfig { ref field, .. } if field == "two_tier.fast_v2_admission"
            ),
            "got {refusal:?}"
        );
        assert_eq!(
            index
                .fast_admitted_owner()
                .expect("incumbent still retained")
                .witness(),
            &incumbent_witness,
            "a refused candidate must not modify or evict the retained owner"
        );
        assert_eq!(
            search_admitted_fast_fixture(&index, &[0.0, 1.0, 0.0, 0.0], 1)
                .expect("incumbent still serves")[0]
                .doc_id,
            "doc-b"
        );
        assert_eq!(index.doc_count(), 2);

        // (ii) ACCEPTED: publish a real generation two and refresh into it.
        let successor_rows: [(&str, &[f32]); 3] = [
            ("doc-a", &[1.0, 0.0, 0.0, 0.0]),
            ("doc-b", &[0.0, 1.0, 0.0, 0.0]),
            ("doc-c", &[0.0, 0.0, 1.0, 0.0]),
        ];
        write_v2_tier(&fast_path, &generation_two, &successor_rows);
        index
            .try_replace_admitted_v2(&Cx::for_testing(), &paths, &generation_two, None)
            .expect("a matching candidate installs");
        let installed = index.fast_admitted_owner().expect("successor retained");
        assert_eq!(installed.witness().generation.sequence, 32);
        assert_ne!(
            installed.witness(),
            &incumbent_witness,
            "the successor is a different admission"
        );
        assert_eq!(index.doc_count(), 3);
        assert_eq!(
            search_admitted_fast_fixture(&index, &[0.0, 0.0, 1.0, 0.0], 1)
                .expect("successor serves")[0]
                .doc_id,
            "doc-c"
        );

        // (iii) The independent reader is untouched by either outcome: it
        // still serves generation one from its own retained bytes, even
        // though the pathname now holds generation two.
        assert_eq!(
            reader
                .fast_admitted_owner()
                .expect("reader owner")
                .witness(),
            &reader_witness,
            "installing a successor must not disturb a live predecessor reader"
        );
        assert_eq!(reader.doc_count(), 2);
        assert_eq!(
            search_admitted_fast_fixture(&reader, &[0.0, 1.0, 0.0, 0.0], 1)
                .expect("reader still serves generation one")[0]
                .doc_id,
            "doc-b"
        );
        assert!(
            !search_admitted_fast_fixture(&reader, &[0.0, 0.0, 1.0, 0.0], 3)
                .expect("reader exhaustive search")
                .iter()
                .any(|hit| hit.doc_id == "doc-c"),
            "generation one has no doc-c; the reader must not observe the successor"
        );
    }

    /// C2 residual (bd-r6lwt): TRUE concurrency, not two sequentially opened
    /// indexes.
    ///
    /// `refused_candidate_leaves_the_retained_owner_serving_and_accepted_one_installs`
    /// holds a second reader across a refresh, but everything in it happens on
    /// one thread in a fixed order, so it cannot distinguish "the owner is
    /// immune to the pathname changing" from "nothing ran at the same time".
    /// Here real OS threads search a retained generation-one owner while
    /// another thread rewrites the SAME pathname to generation two and admits
    /// and installs the successor on its own handle.
    ///
    /// The property under test is that a retained owner serves from its own
    /// sealed `Arc<[u8]>` and never re-reads the path it was opened from. A
    /// reader must therefore observe generation one on EVERY iteration: not a
    /// torn read, not an empty result, and never `doc-c`, which exists only in
    /// the successor.
    ///
    /// This is an OS-level contract (a real file being overwritten under live
    /// readers), so it uses real threads rather than a `LabRuntime` schedule --
    /// a deterministic scheduler would be simulating the very interleaving that
    /// is the thing in question.
    #[test]
    fn retained_owners_serve_concurrent_readers_while_a_successor_installs() {
        use std::sync::Barrier;
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use std::sync::mpsc;
        use std::thread;
        use std::time::Duration;

        const READERS: usize = 4;
        // Retain repeated-read coverage in addition to the overlap handshake.
        const MIN_ITERATIONS_PER_READER: usize = 200;

        struct WriterCompletion<'a>(&'a AtomicBool);

        impl Drop for WriterCompletion<'_> {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }

        let dir = temp_index_dir("admitted-v2-concurrent-refresh");
        fs::create_dir_all(&dir).expect("create temp dir");
        let fast_path = dir.join(VECTOR_INDEX_FAST_FILENAME);

        let (generation_one, _) = fsvi_v2_binding("concurrent-model", 4, 41);
        let incumbent_rows: [(&str, &[f32]); 2] = [
            ("doc-a", &[1.0, 0.0, 0.0, 0.0]),
            ("doc-b", &[0.0, 1.0, 0.0, 0.0]),
        ];
        write_v2_tier(&fast_path, &generation_one, &incumbent_rows);

        let paths = TwoTierIndexPaths::new(&fast_path);
        let reader_index = TwoTierIndex::open_admitted_v2_with_paths(
            &paths,
            TwoTierConfig::default(),
            &generation_one,
            None,
        )
        .expect("admit generation one for the reader handle");
        let witness_before = reader_index
            .fast_admitted_owner()
            .expect("retained owner")
            .witness()
            .clone();

        // Release all threads together; this alone does not guarantee that a
        // reader runs before the writer finishes, so also handshake below.
        let barrier = Barrier::new(READERS + 1);
        let writer_done = AtomicBool::new(false);
        let pathname_rewritten = AtomicBool::new(false);
        let (checked_read_tx, checked_read_rx) = mpsc::channel();
        let observed = AtomicUsize::new(0);
        // Reads completed strictly BETWEEN the writer starting its rewrite and
        // finishing its install. This is the overlap proof: a run where the
        // writer finished before any reader looped would leave it at zero, and
        // every assertion in the reader loop would then be about a file that
        // was never concurrently rewritten.
        let overlapped = AtomicUsize::new(0);
        let index_ref = &reader_index;
        let barrier_ref = &barrier;
        let writer_done_ref = &writer_done;
        let pathname_rewritten_ref = &pathname_rewritten;
        let observed_ref = &observed;
        let overlapped_ref = &overlapped;
        let fast_path_ref = fast_path.as_path();

        thread::scope(|scope| {
            for _ in 0..READERS {
                let checked_read_tx = checked_read_tx.clone();
                scope.spawn(move || {
                    barrier_ref.wait();
                    let mut iterations = 0_usize;
                    let mut acknowledged_rewrite = false;
                    // Keep going until the writer is finished AND this reader
                    // has done enough passes for the overlap to be real.
                    while !writer_done_ref.load(Ordering::Acquire)
                        || iterations < MIN_ITERATIONS_PER_READER
                    {
                        // Sample BEFORE searching: the acknowledgement must
                        // prove a complete read of the retained owner after
                        // the pathname holds the successor's bytes.
                        let after_rewrite = pathname_rewritten_ref.load(Ordering::Acquire);
                        let hits =
                            search_admitted_fast_fixture(index_ref, &[0.0, 1.0, 0.0, 0.0], 3)
                                .expect("a retained owner never fails a concurrent read");
                        assert_eq!(
                            hits.len(),
                            2,
                            "generation one has exactly two rows; a short read means the \
                             owner re-read the pathname"
                        );
                        assert_eq!(
                            hits[0].doc_id, "doc-b",
                            "generation one's nearest neighbour must not change under a \
                             concurrent install"
                        );
                        assert!(
                            !hits.iter().any(|hit| hit.doc_id == "doc-c"),
                            "doc-c exists only in the successor; a retained owner must \
                             never observe it"
                        );
                        assert_eq!(index_ref.doc_count(), 2);
                        iterations = iterations.saturating_add(1);
                        observed_ref.fetch_add(1, Ordering::Release);
                        if after_rewrite && !acknowledged_rewrite {
                            // The writer may already have received another
                            // reader's acknowledgement and dropped its end.
                            let _ = checked_read_tx.send(());
                            acknowledged_rewrite = true;
                        }
                    }
                });
            }

            scope.spawn(move || {
                // A writer assertion or I/O panic must also release readers
                // before the scope propagates that failure.
                let _completion = WriterCompletion(writer_done_ref);
                barrier_ref.wait();
                let (generation_two, _) = fsvi_v2_binding("concurrent-model", 4, 42);
                let successor_rows: [(&str, &[f32]); 3] = [
                    ("doc-a", &[1.0, 0.0, 0.0, 0.0]),
                    ("doc-b", &[0.0, 1.0, 0.0, 0.0]),
                    ("doc-c", &[0.0, 0.0, 1.0, 0.0]),
                ];
                // Overwrite the pathname the readers' owner was opened from,
                // then admit and install the successor on a separate handle.
                let reads_before_rewrite = observed_ref.load(Ordering::Acquire);
                write_v2_tier(fast_path_ref, &generation_two, &successor_rows);
                pathname_rewritten_ref.store(true, Ordering::Release);
                // Require a fully checked retained-owner read before install,
                // independent of which OS thread ran first after the barrier.
                // Fail boundedly and let readers exit if no acknowledgement
                // arrives, rather than hanging the scoped thread join.
                checked_read_rx
                    .recv_timeout(Duration::from_secs(5))
                    .expect("a checked retained-owner read after pathname rewrite");
                let successor_paths = TwoTierIndexPaths::new(fast_path_ref);
                let mut successor = TwoTierIndex::open_admitted_v2_with_paths(
                    &successor_paths,
                    TwoTierConfig::default(),
                    &generation_two,
                    None,
                )
                .expect("admit generation two on an independent handle");
                successor
                    .try_replace_admitted_v2(
                        &Cx::for_testing(),
                        &successor_paths,
                        &generation_two,
                        None,
                    )
                    .expect("re-admitting the installed generation succeeds");
                assert_eq!(successor.doc_count(), 3);
                overlapped_ref.store(
                    observed_ref
                        .load(Ordering::Acquire)
                        .saturating_sub(reads_before_rewrite),
                    Ordering::Release,
                );
                writer_done_ref.store(true, Ordering::Release);
            });
        });

        // Vacuity guard, two parts. Both must hold or the assertions inside
        // the reader loop proved nothing.
        assert!(
            observed.load(Ordering::Acquire) >= READERS * MIN_ITERATIONS_PER_READER,
            "readers did not complete the minimum number of passes"
        );
        assert!(
            overlapped.load(Ordering::Acquire) > 0,
            "no read completed between the pathname rewrite and the successor install; \
             the reads never actually raced the writer, so this run is vacuous"
        );

        // The owner is bit-for-bit what it was before the pathname changed.
        assert_eq!(
            reader_index
                .fast_admitted_owner()
                .expect("retained owner survives the concurrent install")
                .witness(),
            &witness_before,
            "a concurrent successor install must not mutate a live predecessor's owner"
        );
        assert_eq!(reader_index.doc_count(), 2);
    }

    /// C2 residual (bd-r6lwt): DROP ORDER between the owner's byte image and
    /// the index that serves from it.
    ///
    /// The borrow checker covers one half of this: a borrowed view cannot be
    /// held across a `&mut self` refresh, pinned by the `compile_fail` doctest
    /// on [`crate::ValidatedFsviBytes`]. It does NOT cover the other half.
    /// `ValidatedFsviBytes` declares `bytes: Arc<[u8]>` BEFORE `index`, and
    /// Rust drops fields in declaration order, so the byte image is released
    /// first while the index that serves from it is still alive.
    ///
    /// That is sound only because `index.data`'s
    /// `VectorIndexData::Immutable` retains the SAME allocation and image range
    /// behind a second refcount, not a borrow and not a second copy. A naive
    /// owner that stored a borrow, a raw pointer, or an independent copy would
    /// be either unsound or silently double-resident under exactly this
    /// declaration order. `owner_and_search_share_allocation` is the assertion
    /// that distinguishes them, and it goes red if construction is ever changed
    /// to copy the image rather than share it.
    #[test]
    fn owner_drop_order_is_not_load_bearing_because_the_image_is_shared_not_borrowed() {
        use std::sync::Arc;

        let dir = temp_index_dir("admitted-v2-drop-order");
        fs::create_dir_all(&dir).expect("create temp dir");
        let fast_path = dir.join(VECTOR_INDEX_FAST_FILENAME);
        let (generation, _) = fsvi_v2_binding("drop-order-model", 4, 51);
        let rows: [(&str, &[f32]); 2] = [
            ("doc-a", &[1.0, 0.0, 0.0, 0.0]),
            ("doc-b", &[0.0, 1.0, 0.0, 0.0]),
        ];
        write_v2_tier(&fast_path, &generation, &rows);

        let paths = TwoTierIndexPaths::new(&fast_path);
        let index = TwoTierIndex::open_admitted_v2_with_paths(
            &paths,
            TwoTierConfig::default(),
            &generation,
            None,
        )
        .expect("admit the owner");

        let owner = index.fast_admitted_owner().expect("retained owner");

        // (i) The serving index and the owner name ONE allocation. This is the
        // whole reason field drop order is not load-bearing.
        assert!(
            owner.owner_and_search_share_allocation(),
            "the retained owner and its serving index must share one refcounted \
             image; a separate copy or a borrow would make declaration order \
             load-bearing"
        );

        // (ii) Two live handles to that one allocation: the owner's field and
        // the index's `Immutable` data.
        let external = Arc::clone(&owner.bytes);
        let image_before: Vec<u8> = external.to_vec();
        assert_eq!(
            Arc::strong_count(&external),
            3,
            "owner field + serving index + this test's clone"
        );

        // (iii) Drop the ENTIRE index, and with it the owner, while holding
        // only the external clone. If the image were borrowed rather than
        // shared, this is where it would become dangling.
        drop(index);

        assert_eq!(
            Arc::strong_count(&external),
            1,
            "dropping the owner must release exactly its own two references"
        );
        assert_eq!(
            external.as_ref(),
            image_before.as_slice(),
            "the byte image must be unchanged and fully readable after the owner \
             that admitted it is gone"
        );
    }

    /// C2 residual (bd-r6lwt): ANN sidecar validation against a RETAINED
    /// OWNER, where the discriminator is identity rather than content.
    ///
    /// The `ann` feature was not exercised by any owner test at bd-3t52d's
    /// closure. It matters here because `plan_load_or_build_ann` validates the
    /// sidecar against `TierSource::index()`, which for an admitted tier is a
    /// borrow INSIDE the sealed owner -- an index whose `path` is the synthetic
    /// `<owned-fsvi-v2>` and whose data is the owner's own `Arc<[u8]>`. If
    /// [`HnswSourceIdentityV1::capture`] could not read a retained owner's v2
    /// identity, the generation gate would silently degrade to `(None, None)`,
    /// which `admits` treats as legacy-v1 and lets through on content alone.
    ///
    /// So this test holds the rows BYTE-IDENTICAL across generations and varies
    /// only the generation binding. Every content check in
    /// `matches_vector_index` -- dimension, doc ids, ordering, source positions
    /// -- passes by construction, which leaves the identity gate as the only
    /// thing that can reject. Content equality is not identity equality
    /// (bd-r65a).
    ///
    /// Planted negative: the generation-31 sidecar must NOT admit the
    /// generation-32 owner. Reducing the gate to a content fingerprint turns
    /// that assertion red. The paired positive control -- the same sidecar DOES
    /// admit its own generation-31 owner -- means a blanket-reject regression
    /// cannot pass either.
    #[cfg(feature = "ann")]
    #[test]
    fn ann_sidecar_validation_binds_the_retained_owners_generation_not_its_content() {
        let dir = temp_index_dir("admitted-v2-ann-identity");
        fs::create_dir_all(&dir).expect("create temp dir");
        let fast_path = dir.join(VECTOR_INDEX_FAST_FILENAME);
        let ann_path = dir.join("fast.ann");

        // Identical in every observable content dimension across generations.
        let rows: [(&str, &[f32]); 3] = [
            ("doc-a", &[1.0, 0.0, 0.0, 0.0]),
            ("doc-b", &[0.0, 1.0, 0.0, 0.0]),
            ("doc-c", &[0.0, 0.0, 1.0, 0.0]),
        ];
        let config = TwoTierConfig {
            hnsw_threshold: 1,
            hnsw_ef_search: 64,
            ..TwoTierConfig::default()
        };

        let (generation_one, _) = fsvi_v2_binding("ann-identity-model", 4, 31);
        write_v2_tier(&fast_path, &generation_one, &rows);
        let paths = TwoTierIndexPaths::new(&fast_path).with_fast_ann(&ann_path);

        let first = TwoTierIndex::open_admitted_v2_with_paths(
            &paths,
            config.clone(),
            &generation_one,
            None,
        )
        .expect("admit generation 31");
        assert!(
            first.has_fast_ann(),
            "an admitted owner must be able to carry an ANN sidecar"
        );
        // The owner is intact after ANN build and persistence ran against it.
        let owner_one = first.fast_admitted_owner().expect("retained owner");
        assert!(
            owner_one.owner_and_search_share_allocation(),
            "building an ANN sidecar must not detach the owner from its image"
        );
        let witness_one = owner_one.witness().clone();
        assert_eq!(
            search_admitted_fast_fixture(&first, &[0.0, 0.0, 1.0, 0.0], 1)
                .expect("generation 31 serves")[0]
                .doc_id,
            "doc-c"
        );
        assert!(ann_path.exists(), "the sidecar was persisted");

        // POSITIVE CONTROL: the persisted sidecar admits the generation it was
        // built against, borrowed from inside the retained owner.
        let sidecar = load_native_ann_sidecar(&ann_path, first.fast_tier());
        assert!(
            sidecar
                .matches_vector_index(first.fast_tier())
                .expect("validate sidecar against its own generation"),
            "a sidecar must admit the retained owner it was built from; if this fails \
             the identity capture cannot see an owner-borrowed index at all"
        );

        // Generation 32: same model, same rows, same order -- only the
        // generation binding differs.
        let (generation_two, _) = fsvi_v2_binding("ann-identity-model", 4, 32);
        write_v2_tier(&fast_path, &generation_two, &rows);
        let successor =
            TwoTierIndex::open_admitted_v2_with_paths(&paths, config, &generation_two, None)
                .expect("admit generation 32");
        assert_ne!(
            successor
                .fast_admitted_owner()
                .expect("successor owner")
                .witness(),
            &witness_one,
            "the fixture must actually change generation, or this test is vacuous"
        );

        // PLANTED NEGATIVE: byte-identical content, different generation. Only
        // the identity gate can tell these apart.
        assert!(
            !sidecar
                .matches_vector_index(successor.fast_tier())
                .expect("validate the generation-31 sidecar against generation 32"),
            "an ANN sidecar bound to generation 31 must not be served against a \
             generation-32 retained owner, even though their content is identical"
        );

        // The successor still serves correctly and its owner is intact, so the
        // rejection produced a rebuild rather than a broken tier.
        assert!(successor.has_fast_ann());
        assert!(
            successor
                .fast_admitted_owner()
                .expect("successor owner")
                .owner_and_search_share_allocation()
        );
        assert_eq!(
            search_admitted_fast_fixture(&successor, &[0.0, 0.0, 1.0, 0.0], 1)
                .expect("generation 32 serves")[0]
                .doc_id,
            "doc-c"
        );
    }

    /// C5, the partial-install case: a refresh whose FAST tier admits but
    /// whose QUALITY tier is refused must leave BOTH incumbent tiers exactly
    /// as they were. This is the shape a half-installed generation would
    /// take, and it is the only shape that distinguishes "admit everything,
    /// then install" from "install each tier as it admits".
    #[test]
    fn a_refused_quality_tier_leaves_both_incumbent_tiers_installed() {
        let dir = temp_index_dir("admitted-v2-partial-install");
        fs::create_dir_all(&dir).expect("create temp dir");
        let fast_path = dir.join(VECTOR_INDEX_FAST_FILENAME);
        let quality_path = dir.join(VECTOR_INDEX_QUALITY_FILENAME);
        let (generation_one, _) = fsvi_v2_binding("partial-install-model", 4, 61);
        let rows: [(&str, &[f32]); 2] = [
            ("doc-a", &[1.0, 0.0, 0.0, 0.0]),
            ("doc-b", &[0.0, 1.0, 0.0, 0.0]),
        ];
        write_v2_tier(&fast_path, &generation_one, &rows);
        write_v2_tier(&quality_path, &generation_one, &rows);

        let paths = TwoTierIndexPaths::new(&fast_path).with_quality_index(&quality_path);
        let mut index = TwoTierIndex::open_admitted_v2_with_paths(
            &paths,
            TwoTierConfig::default(),
            &generation_one,
            Some(&generation_one),
        )
        .expect("admit generation one on both tiers");
        let fast_witness = index
            .fast_admitted_owner()
            .expect("fast owner")
            .witness()
            .clone();
        let quality_witness = index
            .quality_admitted_owner()
            .expect("quality owner")
            .witness()
            .clone();

        // Publish a real generation two for the FAST tier only, and leave the
        // quality artifact at generation one. The candidate's fast binding
        // therefore admits and its quality binding cannot.
        let (generation_two, _) = fsvi_v2_binding("partial-install-model", 4, 62);
        let successor_rows: [(&str, &[f32]); 3] = [
            ("doc-a", &[1.0, 0.0, 0.0, 0.0]),
            ("doc-b", &[0.0, 1.0, 0.0, 0.0]),
            ("doc-c", &[0.0, 0.0, 1.0, 0.0]),
        ];
        write_v2_tier(&fast_path, &generation_two, &successor_rows);
        let refusal = index
            .try_replace_admitted_v2(
                &Cx::for_testing(),
                &paths,
                &generation_two,
                Some(&generation_two),
            )
            .expect_err("a candidate whose quality tier cannot be admitted is refused whole");
        assert!(
            matches!(
                refusal,
                SearchError::InvalidConfig { ref field, .. }
                    if field == "two_tier.quality_v2_admission"
            ),
            "the refusal must name the quality tier: got {refusal:?}"
        );

        assert_eq!(
            index.fast_admitted_owner().expect("fast owner").witness(),
            &fast_witness,
            "the incumbent FAST owner must survive a quality-tier refusal"
        );
        assert_eq!(
            index
                .quality_admitted_owner()
                .expect("quality owner")
                .witness(),
            &quality_witness,
            "the incumbent QUALITY owner must survive too"
        );
        assert_eq!(index.doc_count(), 2, "no half-installed successor");
        assert!(
            !search_admitted_fast_fixture(&index, &[0.0, 0.0, 1.0, 0.0], 3)
                .expect("incumbent still serves")
                .iter()
                .any(|hit| hit.doc_id == "doc-c"),
            "the successor's doc-c must not be observable after a refused refresh"
        );
    }

    /// C3, the enumerated mismatch classes, driven through the two-tier open
    /// rather than only through the admission layer. Each candidate differs
    /// from the artifact in exactly ONE identity component, and every one
    /// must be refused; the unmodified binding is the positive control in the
    /// same test, so a seam that rejected everything could not pass.
    #[test]
    fn each_single_component_identity_mismatch_is_refused_at_two_tier_open() {
        let dir = temp_index_dir("admitted-v2-mismatch-table");
        fs::create_dir_all(&dir).expect("create temp dir");
        let fast_path = dir.join(VECTOR_INDEX_FAST_FILENAME);
        let (binding, identity) = fsvi_v2_binding("mismatch-table-model", 4, 41);
        let rows: [(&str, &[f32]); 2] = [
            ("doc-a", &[1.0, 0.0, 0.0, 0.0]),
            ("doc-b", &[0.0, 1.0, 0.0, 0.0]),
        ];
        write_v2_tier(&fast_path, &binding, &rows);
        let paths = TwoTierIndexPaths::new(&fast_path);

        // Positive control first: the exact binding admits.
        let index = TwoTierIndex::open_admitted_v2_with_paths(
            &paths,
            TwoTierConfig::default(),
            &binding,
            None,
        )
        .expect("the exact binding admits");
        assert_eq!(index.doc_count(), 2);
        drop(index);

        let generation =
            ArtifactGenerationIdentityV1::new(41, [0x4d; 16]).expect("valid test generation");
        // The defence is TWO layers, and this test measures both rather than
        // assuming one. The bundle is SELF-BINDING: producer.space_fingerprint
        // must bind the bundled space identity and space.input_contract_
        // fingerprint must bind the bundled input contract, so a candidate
        // whose model, tokenizer, dimension or input contract disagrees with
        // the rest of its own bundle cannot even be FROZEN -- it is refused
        // before an admission call is reachable. Components that are legally
        // independent freeze fine and must then be refused by admission.
        for (label, mutation) in [
            (
                "tokenizer",
                Box::new(|bundle: &mut EmbeddingIdentityBundleV1| {
                    "a-different-tokenizer".clone_into(&mut bundle.space.tokenizer_fingerprint);
                }) as Box<dyn Fn(&mut EmbeddingIdentityBundleV1)>,
            ),
            (
                "input contract",
                Box::new(|bundle: &mut EmbeddingIdentityBundleV1| {
                    "a-different-canonicalization".clone_into(&mut bundle.input.canonicalization);
                }),
            ),
            (
                "storage endianness",
                Box::new(|bundle: &mut EmbeddingIdentityBundleV1| {
                    "big-endian".clone_into(&mut bundle.storage.endianness);
                }),
            ),
        ] {
            let mut mutated = identity.clone();
            mutation(&mut mutated);
            assert!(
                mutated.freeze().is_err(),
                "{label}: an identity the format cannot represent must not be constructible"
            );
        }

        let mutate = |mutation: &dyn Fn(&mut EmbeddingIdentityBundleV1)| {
            let mut mutated = identity.clone();
            mutation(&mut mutated);
            FsviV2IdentityBinding::new(
                generation,
                mutated.freeze().expect("freeze mutated identity"),
            )
            .expect("valid binding over a mutated identity")
        };

        type IdentityMutation = Box<dyn Fn(&mut EmbeddingIdentityBundleV1)>;
        let cases: [(&str, IdentityMutation); 2] = [
            (
                "producer attestation",
                Box::new(|bundle: &mut EmbeddingIdentityBundleV1| {
                    "a-different-backend".clone_into(&mut bundle.producer.backend);
                }),
            ),
            (
                "quantization",
                Box::new(|bundle: &mut EmbeddingIdentityBundleV1| {
                    bundle.storage.quantization = QuantizationFormat::F32;
                }),
            ),
        ];

        // Space-level classes, as coherent bundles: a different model and a
        // different output dimension each produce a valid but different
        // embedding space, which is what a caller would actually present
        // after a re-embed.
        for (label, candidate) in [
            ("model", fsvi_v2_binding("a-different-model", 4, 41).0),
            (
                "dimension",
                fsvi_v2_binding("mismatch-table-model", 8, 41).0,
            ),
        ] {
            let error = TwoTierIndex::open_admitted_v2_with_paths(
                &paths,
                TwoTierConfig::default(),
                &candidate,
                None,
            )
            .err()
            .unwrap_or_else(|| panic!("{label} mismatch must be refused"));
            assert!(
                matches!(
                    error,
                    SearchError::InvalidConfig { ref field, .. }
                        if field == "two_tier.fast_v2_admission"
                ),
                "{label}: got {error:?}"
            );
        }

        for (label, mutation) in &cases {
            let candidate = mutate(mutation.as_ref());
            let error = TwoTierIndex::open_admitted_v2_with_paths(
                &paths,
                TwoTierConfig::default(),
                &candidate,
                None,
            )
            .expect_err(&format!("{label} mismatch must be refused"));
            assert!(
                matches!(
                    error,
                    SearchError::InvalidConfig { ref field, .. }
                        if field == "two_tier.fast_v2_admission"
                ),
                "{label}: got {error:?}"
            );
        }

        // A wrong GENERATION over an otherwise identical identity is refused
        // too, so "same space, newer generation" cannot be laundered in.
        let wrong_generation = FsviV2IdentityBinding::new(
            ArtifactGenerationIdentityV1::new(42, [0x4d; 16]).expect("valid generation"),
            identity.clone().freeze().expect("freeze identity"),
        )
        .expect("valid binding");
        assert!(
            TwoTierIndex::open_admitted_v2_with_paths(
                &paths,
                TwoTierConfig::default(),
                &wrong_generation,
                None,
            )
            .is_err(),
            "generation mismatch must be refused"
        );
    }

    /// C6, discharged structurally rather than with a compile-fail harness
    /// (adding one would mean a new dev-dependency, which this bead is not
    /// the place to decide). The property is that a retained owner is only
    /// reachable through admission: `TierSource` is private, `TwoTierIndex`
    /// exposes owners by reference only, and the only public constructors of
    /// an owner-backed index are the admitting ones. A v1 open — the sole
    /// public path that takes no binding — yields no owner at all, so no
    /// public API returns an owner that was not admitted.
    #[test]
    fn owners_are_reachable_only_through_admission() {
        let dir = temp_index_dir("owner-reachability");
        fs::create_dir_all(&dir).expect("create temp dir");
        let fast_path = dir.join(VECTOR_INDEX_FAST_FILENAME);
        write_index_file(&fast_path, &[("doc-a", &[1.0, 0.0, 0.0, 0.0])])
            .expect("write v1 fixture");

        // Every non-admitting public constructor: no owner, and no fabricated
        // identity to stand in for one.
        let mut opened = TwoTierIndex::open(&dir, TwoTierConfig::default()).expect("v1 open");
        assert!(opened.fast_admitted_owner().is_none());
        assert!(opened.quality_admitted_owner().is_none());
        assert!(!opened.fast_identity_is_attested());
        assert!(opened.fast_space_fingerprint_hex().is_none());
        assert!(matches!(
            opened.enable_native_quality_hnsw(&Cx::for_testing(), HnswParams::default(), 7),
            Err(SearchError::InvalidConfig { field, .. })
                if field == "two_tier.native_quality_hnsw.owner"
        ));
        assert!(!opened.has_native_quality_hnsw());
        assert!(matches!(
            opened.enable_native_fast_hnsw(&Cx::for_testing(), HnswParams::default(), 7),
            Err(SearchError::InvalidConfig { field, .. })
                if field == "two_tier.native_fast_hnsw.owner"
        ));
        assert!(!opened.has_native_fast_hnsw());

        let by_paths = TwoTierIndex::open_with_paths(
            &TwoTierIndexPaths::new(&fast_path),
            TwoTierConfig::default(),
        )
        .expect("v1 open_with_paths");
        assert!(by_paths.fast_admitted_owner().is_none());
        assert!(!by_paths.fast_identity_is_attested());

        // And v2 bytes cannot reach either of them: the v1 opener rejects the
        // image outright, so there is no non-admitting route to an owner.
        let v2_dir = temp_index_dir("owner-reachability-v2");
        fs::create_dir_all(&v2_dir).expect("create temp dir");
        let v2_path = v2_dir.join(VECTOR_INDEX_FAST_FILENAME);
        let (binding, _) = fsvi_v2_binding("reachability-model", 4, 51);
        write_v2_tier(&v2_path, &binding, &[("doc-a", &[1.0, 0.0, 0.0, 0.0])]);
        assert!(
            TwoTierIndex::open(&v2_dir, TwoTierConfig::default()).is_err(),
            "a v2 artifact must not be reachable through the v1 opener"
        );
    }

    /// Build a bound query embedding in the same SPACE as an artifact's
    /// identity, so the admission law joins and only the tested component can
    /// diverge.
    ///
    /// The query's storage identity is deliberately NOT the artifact's: a
    /// query embedding is an in-process `Vec<f32>` and must carry an f32
    /// storage identity, while the artifact persists f16. Storage is a
    /// separate component from the embedding space, so the space fingerprints
    /// still join — which is exactly why activation verifies space and
    /// producer, and leaves persisted storage identity to admission, where
    /// the artifact's own binding is the authority.
    fn bound_query(identity: &EmbeddingIdentityBundleV1, vector: &[f32]) -> BoundQueryEmbedding {
        let mut query_identity = identity.clone();
        query_identity.storage.quantization = QuantizationFormat::F32;
        "in-memory-f32".clone_into(&mut query_identity.storage.format);
        "native-f32-values".clone_into(&mut query_identity.storage.endianness);
        BoundQueryEmbedding::new(vector.to_vec(), query_identity)
            .expect("bind a query embedding in the fixture's space")
    }

    fn search_admitted_fast_fixture(
        index: &TwoTierIndex,
        vector: &[f32],
        limit: usize,
    ) -> SearchResult<Vec<VectorHit>> {
        let identity = &index
            .fast_admitted_binding()
            .expect("fixture retains an admitted fast owner")
            .frozen_identity()
            .identity;
        let embeddings = TieredQueryEmbeddings::fast_only(bound_query(identity, vector));
        let cx = Cx::for_testing();
        let activated = index.activate_owner_backed_search(&cx, &embeddings)?;
        Ok(activated
            .search_configured_fast_with_candidate_window(limit, None)?
            .0
            .hits)
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn admitted_v2_raw_tier_queries_cannot_bypass_bound_activation() {
        for native in [false, true] {
            let directory = tempfile::tempdir().unwrap();
            let fast_path = directory.path().join("fast.fsvi");
            let quality_path = directory.path().join("quality.fsvi");
            let (fast, fast_identity) = fsvi_v2_binding("raw-guard-fast", 2, 1);
            let (quality, quality_identity) = fsvi_v2_binding("raw-guard-quality", 2, 1);
            write_v2_tier(&fast_path, &fast, &[("a", &[1.0, 0.0]), ("b", &[0.0, 1.0])]);
            write_v2_tier(
                &quality_path,
                &quality,
                &[("a", &[0.0, 1.0]), ("b", &[1.0, 0.0])],
            );
            let paths = TwoTierIndexPaths::new(fast_path).with_quality_index(quality_path);
            let mut index = TwoTierIndex::open_admitted_v2_with_paths(
                &paths,
                TwoTierConfig::default(),
                &fast,
                Some(&quality),
            )
            .unwrap();
            let cx = Cx::for_testing();
            if native {
                index
                    .enable_native_fast_hnsw(&cx, HnswParams::default(), 17)
                    .unwrap();
                index
                    .enable_native_quality_hnsw(&cx, HnswParams::default(), 19)
                    .unwrap();
            }
            let embeddings = TieredQueryEmbeddings::progressive(
                bound_query(&fast_identity, &[1.0, 0.0]),
                bound_query(&quality_identity, &[1.0, 0.0]),
            );
            let activated = index
                .activate_owner_backed_search(&cx, &embeddings)
                .unwrap();
            assert_eq!(activated.search_fast(1).unwrap()[0].doc_id, "a");
            assert_eq!(activated.search_quality(1).unwrap()[0].doc_id, "b");
            for params in [None, Some(SearchParams::default())] {
                let (hits, _) = activated
                    .search_configured_fast_with_candidate_window(1, params)
                    .unwrap();
                assert_eq!(hits.hits[0].doc_id, "a");
            }

            // Identical widths and vector bytes do not identify a producer.
            let foreign = embeddings.quality().unwrap();
            let wrong_fast = TieredQueryEmbeddings::fast_only(foreign.clone());
            assert!(matches!(
                index.activate_owner_backed_search(&cx, &wrong_fast),
                Err(SearchError::InvalidConfig { field, .. })
                    if field == "query_embedding.fast.space_identity"
            ));
            for limit in [0, 1] {
                for result in [
                    index.search_fast(foreign.vector(), limit).map(|_| ()),
                    index
                        .search_fast_with_params(
                            foreign.vector(),
                            limit,
                            Some(SearchParams::default()),
                        )
                        .map(|_| ()),
                    index
                        .search_fast_classified(foreign.vector(), limit)
                        .map(|_| ()),
                    index
                        .search_fast_classified_with_params(foreign.vector(), limit, None)
                        .map(|_| ()),
                    index
                        .search_fast_classified_cancellable(&cx, foreign.vector(), limit, None)
                        .map(|_| ()),
                ] {
                    assert!(matches!(
                        result,
                        Err(SearchError::InvalidConfig { field, .. })
                            if field == "search_activation.fast.query_identity"
                    ));
                }
            }
            let hits = activated.search_fast(1).unwrap();
            for batch in [&[][..], hits.as_slice()] {
                for result in [
                    index.quality_scores_for_hits(embeddings.fast().unwrap().vector(), batch),
                    index.quality_scores_for_hits_cancellable(
                        &cx,
                        embeddings.fast().unwrap().vector(),
                        batch,
                    ),
                ] {
                    assert!(matches!(
                        result,
                        Err(SearchError::InvalidConfig { field, .. })
                            if field == "search_activation.quality.query_identity"
                    ));
                }
                let scores = index
                    .quality_scores_for_hits_with_producer(&cx, foreign, batch)
                    .unwrap();
                assert_eq!(scores, vec![Some(0.0); batch.len()]);
            }
            assert_eq!(
                index.search_quality_with_producer(&cx, foreign, 1).unwrap()[0].doc_id,
                "b"
            );
            cx.set_cancel_requested(true);
            assert!(matches!(
                index.search_fast_classified_cancellable(&cx, foreign.vector(), 0, None),
                Err(SearchError::Cancelled { .. })
            ));
            assert!(matches!(
                index.quality_scores_for_hits_with_producer(&cx, foreign, &[]),
                Err(SearchError::Cancelled { .. })
            ));
            assert!(matches!(
                index.search_quality_with_producer(&cx, foreign, 0),
                Err(SearchError::Cancelled { .. })
            ));
        }
    }

    #[test]
    fn quality_evidence_rejects_foreign_spaces_and_producers_before_empty_shortcuts() {
        let directory = tempfile::tempdir().unwrap();
        let fast_path = directory.path().join("fast.fsvi");
        let quality_path = directory.path().join("quality.fsvi");
        let (fast, fast_identity) = fsvi_v2_binding("evidence-fast", 2, 1);
        let (quality, quality_identity) = fsvi_v2_binding("evidence-quality", 2, 1);
        write_v2_tier(&fast_path, &fast, &[("fast", &[1.0, 0.0])]);
        write_v2_tier(
            &quality_path,
            &quality,
            &[("a", &[1.0, 0.0]), ("b", &[0.0, 1.0])],
        );
        let index = TwoTierIndex::open_admitted_v2_with_paths(
            &TwoTierIndexPaths::new(fast_path).with_quality_index(quality_path),
            TwoTierConfig::default(),
            &fast,
            Some(&quality),
        )
        .unwrap();
        let cx = Cx::for_testing();
        let hits: Vec<_> = ["b", "absent", "a", "b"]
            .into_iter()
            .map(|doc_id| VectorHit {
                index: u32::MAX,
                score: 1.0,
                doc_id: doc_id.into(),
            })
            .collect();
        let query = bound_query(&quality_identity, &[0.0, 1.0]);
        assert_eq!(
            index
                .quality_scores_for_hits_with_producer(&cx, &query, &hits)
                .unwrap(),
            [Some(1.0), None, Some(0.0), Some(1.0)]
        );
        let mut foreign_producer = quality_identity.clone();
        "a-different-producer".clone_into(&mut foreign_producer.producer.backend);
        assert_eq!(foreign_producer.space, quality_identity.space);
        for (identity, field) in [
            (&fast_identity, "query_embedding.quality.space_identity"),
            (
                &foreign_producer,
                "search_activation.quality.producer_conformance",
            ),
        ] {
            let foreign = bound_query(identity, &[0.0, 0.0]);
            for batch in [&[][..], hits.as_slice()] {
                assert!(matches!(
                    index.quality_scores_for_hits_with_producer(&cx, &foreign, batch),
                    Err(SearchError::InvalidConfig { field: actual, .. }) if actual == field
                ));
            }
            for limit in [0, 1] {
                assert!(matches!(
                    index.search_quality_with_producer(&cx, &foreign, limit),
                    Err(SearchError::InvalidConfig { field: actual, .. }) if actual == field
                ));
            }
        }
    }

    #[test]
    fn producer_bound_quality_evidence_preserves_legacy_revision_and_cancellation_contracts() {
        let directory = tempfile::tempdir().unwrap();
        let fast = EmbeddingIdentityBundleV1::explicit_test_model("evidence-fast-v1", 2);
        let quality = EmbeddingIdentityBundleV1::explicit_test_model("evidence-quality-v1", 2);
        let mut builder = TwoTierIndex::create(directory.path(), TwoTierConfig::default()).unwrap();
        builder.set_fast_identity(&fast).unwrap();
        builder.set_quality_identity(&quality).unwrap();
        builder
            .add_record("a", &[1.0, 0.0], Some(&[0.0, 1.0]))
            .unwrap();
        let index = builder.finish().unwrap();
        let hits = index.search_fast(&[1.0, 0.0], 1).unwrap();
        let query = BoundQueryEmbedding::new(vec![0.0, 1.0], quality).unwrap();
        let cx = Cx::for_testing();
        assert_eq!(
            index
                .quality_scores_for_hits(query.vector(), &hits)
                .unwrap(),
            [Some(1.0)]
        );
        assert_eq!(
            index
                .quality_scores_for_hits_with_producer(&cx, &query, &hits)
                .unwrap(),
            [Some(1.0)]
        );
        let wrong = BoundQueryEmbedding::new(vec![0.0, 1.0], fast).unwrap();
        assert!(matches!(
            index.quality_scores_for_hits_with_producer(&cx, &wrong, &[]),
            Err(SearchError::InvalidConfig { field, .. })
                if field == "search_activation.quality.producer_revision"
        ));
        cx.set_cancel_requested(true);
        assert!(matches!(
            index.quality_scores_for_hits_with_producer(&cx, &query, &[]),
            Err(SearchError::Cancelled { .. })
        ));
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn filtered_tier_queries_admit_before_predicates_and_preserve_exact_scan_policy() {
        struct MustNotRun;
        impl SearchFilter for MustNotRun {
            fn matches(&self, _id: &str, _metadata: Option<&serde_json::Value>) -> bool {
                panic!("identity and cancellation checks must precede filtering");
            }
            fn name(&self) -> &'static str {
                "must_not_run"
            }
        }

        for admitted in [false, true] {
            let directory = tempfile::tempdir().unwrap();
            let (fast, fast_identity) = fsvi_v2_binding("filtered-fast-query", 2, 1);
            let (quality, quality_identity) = fsvi_v2_binding("filtered-quality-query", 2, 1);
            let fast_query = bound_query(&fast_identity, &[0.0, 0.0]);
            let query = bound_query(&quality_identity, &[1.0, 0.0]);
            let index = if admitted {
                let fast_path = directory.path().join("fast.fsvi");
                let quality_path = directory.path().join("quality.fsvi");
                let rows: &[(&str, &[f32])] =
                    &[("winner", &[1.0, 0.0]), ("eligible", &[-1.0, 0.0])];
                write_v2_tier(&fast_path, &fast, rows);
                write_v2_tier(&quality_path, &quality, rows);
                TwoTierIndex::open_admitted_v2_with_paths(
                    &TwoTierIndexPaths::new(fast_path).with_quality_index(quality_path),
                    TwoTierConfig::default(),
                    &fast,
                    Some(&quality),
                )
                .unwrap()
            } else {
                let mut builder =
                    TwoTierIndex::create(directory.path(), TwoTierConfig::default()).unwrap();
                // A legacy revision header records the producer's identity.
                builder.set_fast_identity(fast_query.identity()).unwrap();
                builder.set_quality_identity(query.identity()).unwrap();
                builder
                    .add_record("winner", &[1.0, 0.0], Some(&[1.0, 0.0]))
                    .unwrap();
                builder
                    .add_record("eligible", &[-1.0, 0.0], Some(&[-1.0, 0.0]))
                    .unwrap();
                builder.finish().unwrap()
            };
            let cx = Cx::for_testing();
            let eligible = IncludeDocIdsFilter::new(["eligible"]);
            let strict = frankensearch_core::filter::DocTypeFilter::new_strict(["active"]);
            let parallel = rayon::ThreadPoolBuilder::new()
                .num_threads(2)
                .build()
                .unwrap();
            for params in [
                None,
                Some(SearchParams {
                    parallel_enabled: false,
                    ..SearchParams::default()
                }),
                Some(SearchParams {
                    parallel_enabled: true,
                    parallel_threshold: 1,
                    parallel_chunk_size: 1,
                }),
            ] {
                let classified = parallel
                    .install(|| {
                        index.search_quality_classified_with_producer_and_filter(
                            &cx, &query, 1, &eligible, params,
                        )
                    })
                    .unwrap();
                assert_eq!(classified.hits.len(), 1);
                assert_eq!(classified.hits[0].doc_id, "eligible");
                assert_eq!(classified.hits[0].score.to_bits(), (-1.0_f32).to_bits());
                assert_eq!(classified.zero_signal, None);
                let unavailable = index
                    .search_quality_classified_with_producer_and_filter(
                        &cx, &query, 1, &strict, params,
                    )
                    .unwrap();
                assert!(unavailable.hits.is_empty());
                assert_eq!(
                    unavailable.zero_signal,
                    Some(ZeroSignalReason::FilterEliminatedAll)
                );
                if !admitted {
                    let fast = parallel
                        .install(|| {
                            index.search_fast_classified_filtered_cancellable(
                                &cx,
                                &[1.0, 0.0],
                                1,
                                &eligible,
                                params,
                            )
                        })
                        .unwrap();
                    assert_eq!(fast.hits.len(), 1);
                    assert_eq!(fast.hits[0].doc_id, "eligible");
                    assert_eq!(fast.hits[0].score.to_bits(), (-1.0_f32).to_bits());
                }
            }

            for limit in [0, 1] {
                assert!(matches!(
                    index.search_quality_classified_with_producer_and_filter(
                        &cx, &fast_query, limit, &MustNotRun, None,
                    ),
                    Err(SearchError::InvalidConfig { field, .. })
                        if field == if admitted { "query_embedding.quality.space_identity" }
                            else { "search_activation.quality.producer_revision" }
                ));
                if admitted {
                    assert!(matches!(
                        index.search_fast_classified_filtered_cancellable(
                            &cx, &[1.0, 0.0], limit, &MustNotRun, None,
                        ),
                        Err(SearchError::InvalidConfig { field, .. })
                            if field == "search_activation.fast.query_identity"
                    ));
                }
                cx.set_cancel_requested(true);
                assert!(matches!(
                    index.search_fast_classified_filtered_cancellable(
                        &cx,
                        &[1.0, 0.0],
                        limit,
                        &MustNotRun,
                        None,
                    ),
                    Err(SearchError::Cancelled { .. })
                ));
                assert!(matches!(
                    index.search_quality_classified_with_producer_and_filter(
                        &cx,
                        &query,
                        limit,
                        &MustNotRun,
                        None,
                    ),
                    Err(SearchError::Cancelled { .. })
                ));
                cx.set_cancel_requested(false);
            }
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn activated_filtered_exact_reaches_eligible_rows_outside_both_candidate_pools() {
        let directory = tempfile::tempdir().unwrap();
        let fast_path = directory.path().join("fast.fsvi");
        let quality_path = directory.path().join("quality.fsvi");
        let (fast, fast_identity) = fsvi_v2_binding("filtered-fast", 2, 1);
        let (quality, quality_identity) = fsvi_v2_binding("filtered-quality", 3, 1);
        write_v2_tier(
            &fast_path,
            &fast,
            &[("top", &[1.0, 0.0]), ("fast-only", &[-1.0, 0.0])],
        );
        write_v2_tier(
            &quality_path,
            &quality,
            &[
                ("top", &[1.0, 0.0, 0.0]),
                ("quality-only", &[-1.0, 0.0, 0.0]),
            ],
        );
        let paths = TwoTierIndexPaths::new(fast_path).with_quality_index(quality_path);
        let mut index = TwoTierIndex::open_admitted_v2_with_paths(
            &paths,
            TwoTierConfig::default(),
            &fast,
            Some(&quality),
        )
        .unwrap();
        let cx = Cx::for_testing();
        index
            .enable_native_fast_hnsw(&cx, HnswParams::default(), 3)
            .unwrap();
        index
            .enable_native_quality_hnsw(&cx, HnswParams::default(), 7)
            .unwrap();
        let embeddings = TieredQueryEmbeddings::progressive(
            bound_query(&fast_identity, &[1.0, 0.0]),
            bound_query(&quality_identity, &[1.0, 0.0, 0.0]),
        );
        let activation = index
            .activate_owner_backed_search(&cx, &embeddings)
            .unwrap();
        let eligible = IncludeDocIdsFilter::new(["fast-only", "quality-only"]);
        let absent = IncludeDocIdsFilter::new(["absent"]);
        let params = SearchParams::default();
        assert_eq!(activation.search_union(1).unwrap()[0].doc_id, "top");
        for (tier, expected) in [
            (activation.fast().unwrap(), "fast-only"),
            (activation.quality().unwrap(), "quality-only"),
        ] {
            let classified = tier.search_top_k_filtered(1, &eligible, params).unwrap();
            assert_eq!(classified.hits.len(), 1);
            assert_eq!(classified.hits[0].doc_id.as_str(), expected);
            assert_eq!(classified.zero_signal, None);
            let empty = tier.search_top_k_filtered(1, &absent, params).unwrap();
            assert!(empty.hits.is_empty());
            assert_eq!(
                empty.zero_signal,
                Some(ZeroSignalReason::FilterEliminatedAll)
            );
        }
        let witnessed = |count| TierQueryCoverageV1::Witnessed {
            generation_sequence: 1,
            live_count: 2,
            contributed_candidates: count,
        };
        for (role, expected) in [
            (EmbedderTierTag::Fast, "fast-only"),
            (EmbedderTierTag::Quality, "quality-only"),
        ] {
            for scan in [None, Some(params)] {
                let (classified, window) = activation
                    .search_filtered_with_candidate_window(role, 1, &eligible, scan)
                    .unwrap();
                assert_eq!(classified.hits[0].doc_id.as_str(), expected);
                let coverage = window.into_coverage(&classified.hits);
                match role {
                    EmbedderTierTag::Fast => {
                        assert_eq!(coverage.fast, witnessed(1));
                        assert_eq!(coverage.quality, TierQueryCoverageV1::NotRequested);
                    }
                    EmbedderTierTag::Quality => {
                        assert_eq!(coverage.fast, TierQueryCoverageV1::NotRequested);
                        assert_eq!(coverage.quality, witnessed(1));
                    }
                }
            }
        }
        let (union, coverage) = activation
            .search_union_filtered(1, &eligible, params)
            .unwrap();
        // The eligible hits tie; canonical ID wins across independent owners.
        assert_eq!(union.len(), 1);
        assert_eq!(union[0].doc_id, "fast-only");
        assert_eq!(coverage.fast, witnessed(1));
        assert_eq!(coverage.quality, witnessed(0));

        let shared = IncludeDocIdsFilter::new(["top"]);
        let (union, coverage) = activation
            .search_union_filtered(2, &shared, params)
            .unwrap();
        assert_eq!(union.len(), 1);
        assert_eq!(union[0].doc_id, "top");
        assert_eq!(coverage.fast, witnessed(1));
        assert_eq!(coverage.quality, witnessed(1));

        let quality_only =
            TieredQueryEmbeddings::quality_only(bound_query(&quality_identity, &[1.0, 0.0, 0.0]));
        let single = index
            .activate_owner_backed_search(&cx, &quality_only)
            .unwrap();
        let (union, coverage) = single.search_union_filtered(1, &eligible, params).unwrap();
        assert_eq!(union[0].doc_id, "quality-only");
        assert_eq!(coverage.fast, TierQueryCoverageV1::NotRequested);
        assert_eq!(coverage.quality, witnessed(1));

        cx.set_cancel_requested(true);
        assert!(matches!(
            activation.search_filtered_with_candidate_window(
                EmbedderTierTag::Fast,
                0,
                &eligible,
                None,
            ),
            Err(SearchError::Cancelled { .. })
        ));
        assert!(matches!(
            activation.search_union_filtered(0, &eligible, params),
            Err(SearchError::Cancelled { .. })
        ));
        assert!(matches!(
            activation
                .fast()
                .unwrap()
                .search_top_k_filtered(0, &eligible, params),
            Err(SearchError::Cancelled { .. })
        ));
    }

    #[test]
    fn activated_zero_queries_preserve_independent_retrieval_and_coverage() {
        let directory = tempfile::tempdir().unwrap();
        let fast_path = directory.path().join("fast.fsvi");
        let quality_path = directory.path().join("quality.fsvi");
        let (fast_binding, fast_identity) = fsvi_v2_binding("zero-fast", 4, 73);
        let (quality_binding, quality_identity) = fsvi_v2_binding("zero-quality", 4, 73);
        write_v2_tier(
            &fast_path,
            &fast_binding,
            &[
                ("shared", &[1.0, 0.0, 0.0, 0.0]),
                ("fast-only", &[1.0, 0.0, 0.0, 0.0]),
            ],
        );
        write_v2_tier(
            &quality_path,
            &quality_binding,
            &[
                ("shared", &[0.0, 1.0, 0.0, 0.0]),
                ("quality-only", &[0.0, 1.0, 0.0, 0.0]),
            ],
        );
        let paths = TwoTierIndexPaths::new(&fast_path).with_quality_index(&quality_path);
        for native in [false, true] {
            let cx = Cx::for_testing();
            let mut index = TwoTierIndex::open_admitted_v2_with_paths(
                &paths,
                TwoTierConfig::default(),
                &fast_binding,
                Some(&quality_binding),
            )
            .unwrap();
            if native {
                index
                    .enable_native_fast_hnsw(&cx, HnswParams::default(), 42)
                    .unwrap();
                index
                    .enable_native_quality_hnsw(&cx, HnswParams::default(), 43)
                    .unwrap();
            }
            for (fast_signal, quality_signal) in [(false, false), (false, true), (true, false)] {
                let fast = bound_query(
                    &fast_identity,
                    if fast_signal {
                        &[1.0, 0.0, 0.0, 0.0]
                    } else {
                        &[0.0, -0.0, 0.0, -0.0]
                    },
                );
                let quality = bound_query(
                    &quality_identity,
                    if quality_signal {
                        &[0.0, 1.0, 0.0, 0.0]
                    } else {
                        &[-0.0, 0.0, -0.0, 0.0]
                    },
                );
                let fast_only = TieredQueryEmbeddings::fast_only(fast.clone());
                let quality_only = TieredQueryEmbeddings::quality_only(quality.clone());
                let embeddings = TieredQueryEmbeddings::progressive(fast, quality);
                let activated = index
                    .activate_owner_backed_search(&cx, &embeddings)
                    .unwrap();
                for k in [0, 4] {
                    let fast_count = if fast_signal { k.min(2) } else { 0 };
                    let quality_count = if quality_signal { k.min(2) } else { 0 };
                    for (tier, expected) in [
                        (activated.fast().unwrap(), fast_count),
                        (activated.quality().unwrap(), quality_count),
                    ] {
                        assert_eq!(tier.search_top_k(k).unwrap().len(), expected);
                        assert_eq!(
                            tier.search_top_k_with_params(k, SearchParams::default())
                                .unwrap()
                                .len(),
                            expected
                        );
                    }
                    assert_eq!(activated.search_fast(k).unwrap().len(), fast_count);
                    assert_eq!(activated.search_quality(k).unwrap().len(), quality_count);
                    assert_eq!(
                        index
                            .activate_owner_backed_search(&cx, &fast_only)
                            .unwrap()
                            .search_fast(k)
                            .unwrap()
                            .len(),
                        fast_count
                    );
                    assert_eq!(
                        index
                            .activate_owner_backed_search(&cx, &quality_only)
                            .unwrap()
                            .search_quality(k)
                            .unwrap()
                            .len(),
                        quality_count
                    );
                    let union = activated.search_union(k).unwrap();
                    assert_eq!(union.len(), fast_count + quality_count, "native={native}");
                    if !union.is_empty() {
                        let exclusive = if fast_signal {
                            "fast-only"
                        } else {
                            "quality-only"
                        };
                        assert!(union.iter().any(|hit| hit.doc_id == exclusive));
                        assert!(union.iter().any(|hit| hit.doc_id == "shared"));
                    }
                    let coverage = activated.coverage(&union, k).unwrap();
                    // Even the shared document must not give a zero-query
                    // tier credit for the other tier's actual retrieval.
                    assert_eq!(
                        coverage.fast,
                        TierQueryCoverageV1::Witnessed {
                            generation_sequence: 73,
                            live_count: 2,
                            contributed_candidates: fast_count as u64,
                        }
                    );
                    assert_eq!(
                        coverage.quality,
                        TierQueryCoverageV1::Witnessed {
                            generation_sequence: 73,
                            live_count: 2,
                            contributed_candidates: quality_count as u64,
                        }
                    );
                }
                cx.set_cancel_requested(true);
                for k in [0, 4] {
                    for result in [
                        activated.search_fast(k),
                        activated.search_quality(k),
                        activated.search_union(k),
                        activated.fast().unwrap().search_top_k(k),
                        activated
                            .quality()
                            .unwrap()
                            .search_top_k_with_params(k, SearchParams::default()),
                    ] {
                        assert!(matches!(result, Err(SearchError::Cancelled { .. })));
                    }
                    assert!(matches!(
                        activated.coverage(&[], k),
                        Err(SearchError::Cancelled { .. })
                    ));
                }
                cx.set_cancel_requested(false);
            }
        }
    }

    #[test]
    fn activated_signal_check_preserves_ties_and_tiny_nonzero_queries() {
        let directory = tempfile::tempdir().unwrap();
        let fast_path = directory.path().join("fast.fsvi");
        let (binding, identity) = fsvi_v2_binding("zero-score-ties", 4, 73);
        write_v2_tier(
            &fast_path,
            &binding,
            &[
                ("tie-a", &[0.0, 1.0, 0.0, 0.0]),
                ("tie-b", &[0.0, 1.0, 0.0, 0.0]),
            ],
        );
        let mut index = TwoTierIndex::open_admitted_v2_with_paths(
            &TwoTierIndexPaths::new(&fast_path),
            TwoTierConfig::default(),
            &binding,
            None,
        )
        .unwrap();
        for native in [false, true] {
            if native {
                index
                    .enable_native_fast_hnsw(&Cx::for_testing(), HnswParams::default(), 42)
                    .unwrap();
            }
            for component in [1.0, f32::MIN_POSITIVE, f32::from_bits(1)] {
                let embeddings = TieredQueryEmbeddings::fast_only(bound_query(
                    &identity,
                    &[component, 0.0, 0.0, 0.0],
                ));
                let activated = index
                    .activate_owner_backed_search(&Cx::for_testing(), &embeddings)
                    .unwrap();
                let tier = activated.fast().unwrap();
                for hits in [
                    activated.search_fast(2).unwrap(),
                    tier.search_top_k(2).unwrap(),
                    tier.search_top_k_with_params(2, SearchParams::default())
                        .unwrap(),
                ] {
                    assert_eq!(hits.len(), 2, "native={native}, component={component}");
                    assert!(hits.iter().all(|hit| hit.score == 0.0));
                }
            }
            let (_, foreign_identity) = fsvi_v2_binding("foreign-zero-query", 4, 73);
            let foreign = TieredQueryEmbeddings::fast_only(bound_query(
                &foreign_identity,
                &[0.0, -0.0, 0.0, -0.0],
            ));
            assert!(matches!(
                index.activate_owner_backed_search(&Cx::for_testing(), &foreign),
                Err(SearchError::InvalidConfig { field, .. })
                    if field == "query_embedding.fast.space_identity"
            ));
            let mut foreign_producer = identity.clone();
            "foreign-producer".clone_into(&mut foreign_producer.producer.backend);
            let foreign = TieredQueryEmbeddings::fast_only(bound_query(
                &foreign_producer,
                &[0.0, -0.0, 0.0, -0.0],
            ));
            assert!(matches!(
                index.activate_owner_backed_search(&Cx::for_testing(), &foreign),
                Err(SearchError::InvalidConfig { field, .. })
                    if field == "search_activation.fast.producer_conformance"
            ));
        }
    }

    #[test]
    fn activated_exact_scans_use_the_callers_checkpoints() {
        let directory = tempfile::tempdir().unwrap();
        let fast_path = directory.path().join("fast.fsvi");
        let (binding, identity) = fsvi_v2_binding("exact-scan-checkpoints", 4, 74);
        let rows: Vec<(String, [f32; 4])> = (0..4_096)
            .map(|row| {
                let vector = if row % 3 == 0 {
                    [0.0, 1.0, 0.0, 0.0]
                } else {
                    [1.0, 0.0, 0.0, 0.0]
                };
                (format!("doc-{row:05}"), vector)
            })
            .collect();
        let row_refs: Vec<_> = rows
            .iter()
            .map(|(doc_id, vector)| (doc_id.as_str(), vector.as_slice()))
            .collect();
        write_v2_tier(&fast_path, &binding, &row_refs);
        let index = TwoTierIndex::open_admitted_v2_with_paths(
            &TwoTierIndexPaths::new(&fast_path),
            TwoTierConfig::default(),
            &binding,
            None,
        )
        .unwrap();
        let query = [1.0, 0.0, 0.0, 0.0];
        let embeddings = TieredQueryEmbeddings::fast_only(bound_query(&identity, &query));
        let cx = Cx::for_testing();
        let activated = index
            .activate_owner_backed_search(&cx, &embeddings)
            .unwrap();
        let tier = activated.fast().unwrap();
        let expected = index
            .fast_admitted_owner()
            .unwrap()
            .search_top_k(&query, 17, None)
            .unwrap();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        for params in [
            None,
            Some(SearchParams {
                parallel_enabled: false,
                ..SearchParams::default()
            }),
            Some(SearchParams {
                parallel_enabled: true,
                parallel_threshold: 1,
                parallel_chunk_size: 1_024,
            }),
        ] {
            let before = cx.checkpoint_state().checkpoint_count;
            let hits = pool
                .install(|| {
                    params.map_or_else(
                        || tier.search_top_k(17),
                        |params| tier.search_top_k_with_params(17, params),
                    )
                })
                .unwrap();
            let observed = cx.checkpoint_state().checkpoint_count - before;
            // A raw-owner dispatch observes only the two outer checkpoints.
            // Require real traversal checkpoints in the caller's context,
            // without coupling this witness to the exact internal count.
            // Kernel tests separately prove bounded mid-scan cancellation.
            assert!(
                observed >= 8,
                "exact scan bypassed the caller's context: {observed} checkpoints, params={params:?}"
            );
            assert_eq!(hits.len(), expected.len());
            for (actual, expected) in hits.iter().zip(&expected) {
                assert_eq!(actual.doc_id, expected.doc_id);
                assert_eq!(actual.index, expected.index);
                assert_eq!(actual.score.to_bits(), expected.score.to_bits());
            }
        }
    }

    #[test]
    fn activated_search_retains_cancellation_for_exact_and_native_tiers() {
        let directory = tempfile::tempdir().unwrap();
        let fast_path = directory.path().join("fast.fsvi");
        let quality_path = directory.path().join("quality.fsvi");
        let (fast_binding, fast_identity) = fsvi_v2_binding("cancel-fast", 4, 74);
        let (quality_binding, quality_identity) = fsvi_v2_binding("cancel-quality", 4, 74);
        write_v2_tier(
            &fast_path,
            &fast_binding,
            &[("fast", &[1.0, 0.0, 0.0, 0.0])],
        );
        write_v2_tier(
            &quality_path,
            &quality_binding,
            &[("quality", &[0.0, 1.0, 0.0, 0.0])],
        );
        let paths = TwoTierIndexPaths::new(&fast_path).with_quality_index(&quality_path);
        let embeddings = TieredQueryEmbeddings::progressive(
            bound_query(&fast_identity, &[1.0, 0.0, 0.0, 0.0]),
            bound_query(&quality_identity, &[0.0, 1.0, 0.0, 0.0]),
        );
        for native in [false, true] {
            let cx = Cx::for_testing();
            let mut index = TwoTierIndex::open_admitted_v2_with_paths(
                &paths,
                TwoTierConfig::default(),
                &fast_binding,
                Some(&quality_binding),
            )
            .unwrap();
            if native {
                index
                    .enable_native_fast_hnsw(&cx, HnswParams::default(), 42)
                    .unwrap();
                index
                    .enable_native_quality_hnsw(&cx, HnswParams::default(), 43)
                    .unwrap();
            }
            let activated = index
                .activate_owner_backed_search(&cx, &embeddings)
                .unwrap();
            let expected = activated.search_union(2).unwrap();
            assert_eq!(expected.len(), 2);
            cx.set_cancel_requested(true);
            assert!(matches!(
                index.activate_owner_backed_search(&cx, &embeddings),
                Err(SearchError::Cancelled { .. })
            ));
            for k in [0, 2] {
                for result in [
                    activated.search_fast(k),
                    activated.search_quality(k),
                    activated.search_union(k),
                    activated.fast().unwrap().search_top_k(k),
                    activated
                        .quality()
                        .unwrap()
                        .search_top_k_with_params(k, SearchParams::default()),
                ] {
                    assert!(
                        matches!(result, Err(SearchError::Cancelled { .. })),
                        "native={native}, k={k}"
                    );
                }
                assert!(matches!(
                    activated.coverage(&expected, k),
                    Err(SearchError::Cancelled { .. })
                ));
            }
            cx.set_cancel_requested(false);
            assert_eq!(activated.search_union(2).unwrap(), expected);
            assert!(activated.coverage(&expected, 2).is_ok());
        }
    }

    #[test]
    fn cancelled_native_builds_and_refresh_leave_both_policies_and_owners_serving() {
        let directory = tempfile::tempdir().unwrap();
        let fast_path = directory.path().join("fast.fsvi");
        let quality_path = directory.path().join("quality.fsvi");
        let (fast_binding, fast_identity) = fsvi_v2_binding("cancel-refresh-fast", 4, 74);
        let (quality_binding, quality_identity) = fsvi_v2_binding("cancel-refresh-quality", 4, 74);
        write_v2_tier(
            &fast_path,
            &fast_binding,
            &[("fast", &[1.0, 0.0, 0.0, 0.0])],
        );
        write_v2_tier(
            &quality_path,
            &quality_binding,
            &[("quality", &[0.0, 1.0, 0.0, 0.0])],
        );
        let paths = TwoTierIndexPaths::new(&fast_path).with_quality_index(&quality_path);
        let cx = Cx::for_testing();
        let mut index = TwoTierIndex::open_admitted_v2_with_paths(
            &paths,
            TwoTierConfig::default(),
            &fast_binding,
            Some(&quality_binding),
        )
        .unwrap();
        let params = HnswParams::default();
        index.enable_native_fast_hnsw(&cx, params, 42).unwrap();
        index.enable_native_quality_hnsw(&cx, params, 43).unwrap();
        let before_fast = index.fast_admitted_owner().unwrap().witness().clone();
        let before_quality = index.quality_admitted_owner().unwrap().witness().clone();
        let embeddings = TieredQueryEmbeddings::progressive(
            bound_query(&fast_identity, &[1.0, 0.0, 0.0, 0.0]),
            bound_query(&quality_identity, &[0.0, 1.0, 0.0, 0.0]),
        );
        let expected = index
            .activate_owner_backed_search(&cx, &embeddings)
            .unwrap()
            .search_union(2)
            .unwrap();

        let successor_path = directory.path().join("successor.fsvi");
        let (successor, _) = fsvi_v2_binding("cancel-refresh-fast", 4, 75);
        write_v2_tier(
            &successor_path,
            &successor,
            &[("successor", &[1.0, 0.0, 0.0, 0.0])],
        );
        let successor_paths = TwoTierIndexPaths::new(&successor_path);
        cx.set_cancel_requested(true);
        for result in [
            index.enable_native_fast_hnsw(&cx, params, 99),
            index.enable_native_quality_hnsw(&cx, params, 99),
            index.try_replace_admitted_v2(&cx, &successor_paths, &successor, None),
        ] {
            assert!(matches!(result, Err(SearchError::Cancelled { .. })));
        }
        assert_eq!(index.fast_admitted_owner().unwrap().witness(), &before_fast);
        assert_eq!(
            index.quality_admitted_owner().unwrap().witness(),
            &before_quality
        );
        assert_eq!(index.native_fast_hnsw.as_ref().unwrap().seed, 42);
        assert_eq!(index.native_quality_hnsw.as_ref().unwrap().seed, 43);
        assert_eq!(index.fast_index_path(), paths.fast_index());
        assert_eq!(index.quality_index_path(), paths.quality_index());

        cx.set_cancel_requested(false);
        assert_eq!(
            index
                .activate_owner_backed_search(&cx, &embeddings)
                .unwrap()
                .search_union(2)
                .unwrap(),
            expected
        );
        index
            .try_replace_admitted_v2(&cx, &successor_paths, &successor, None)
            .unwrap();
        assert_eq!(
            index
                .fast_admitted_owner()
                .unwrap()
                .witness()
                .generation
                .sequence,
            75
        );
        assert!(index.has_native_fast_hnsw());
        assert!(!index.has_native_quality_hnsw());
        assert_eq!(index.native_quality_hnsw.as_ref().unwrap().seed, 43);
    }

    #[test]
    fn native_graph_load_rejects_policy_changes_without_replacing_either_tier() {
        let directory = tempfile::tempdir().unwrap();
        let root = directory.path().canonicalize().unwrap();
        let fast_path = root.join("fast.fsvi");
        let quality_path = root.join("quality.fsvi");
        let fast_graph = root.join("fast.fshnsw");
        let quality_graph = root.join("quality.fshnsw");
        let (fast_binding, fast_identity) = fsvi_v2_binding("persist-fast", 4, 74);
        let (quality_binding, quality_identity) = fsvi_v2_binding("persist-quality", 4, 74);
        write_v2_tier(
            &fast_path,
            &fast_binding,
            &[("fast", &[1.0, 0.0, 0.0, 0.0])],
        );
        write_v2_tier(
            &quality_path,
            &quality_binding,
            &[("quality", &[0.0, 1.0, 0.0, 0.0])],
        );
        let paths = TwoTierIndexPaths::new(&fast_path).with_quality_index(&quality_path);
        let open = || {
            TwoTierIndex::open_admitted_v2_with_paths(
                &paths,
                TwoTierConfig::default(),
                &fast_binding,
                Some(&quality_binding),
            )
            .unwrap()
        };
        let params = HnswParams::default();
        let mut index = open();
        assert_eq!(index.fast_index_path(), fast_path);
        assert_eq!(index.quality_index_path(), Some(quality_path.as_path()));
        index
            .enable_native_fast_hnsw(&Cx::for_testing(), params, 42)
            .unwrap();
        index
            .enable_native_quality_hnsw(&Cx::for_testing(), params, 43)
            .unwrap();
        let fast_receipt = index.save_native_fast_hnsw(&fast_graph).unwrap();
        let quality_receipt = index.save_native_quality_hnsw(&quality_graph).unwrap();
        assert_eq!(fast_receipt.seed, 42);
        assert_eq!(quality_receipt.seed, 43);
        drop(index);

        let mut index = open();
        assert!(!index.has_native_fast_hnsw());
        assert!(!index.has_native_quality_hnsw());
        index
            .load_native_fast_hnsw(&fast_graph, params, 42)
            .unwrap();
        index
            .load_native_quality_hnsw(&quality_graph, params, 43)
            .unwrap();
        let embeddings = TieredQueryEmbeddings::progressive(
            bound_query(&fast_identity, &[1.0, 0.0, 0.0, 0.0]),
            bound_query(&quality_identity, &[0.0, 1.0, 0.0, 0.0]),
        );
        let before = index
            .activate_owner_backed_search(&Cx::for_testing(), &embeddings)
            .unwrap()
            .search_union(2)
            .unwrap();
        for changed in [
            HnswParams {
                m: params.m + 1,
                ..params
            },
            HnswParams {
                m0: params.m0 + 1,
                ..params
            },
            HnswParams {
                ef_construction: params.ef_construction + 1,
                ..params
            },
            HnswParams {
                ef_search: params.ef_search + 1,
                ..params
            },
        ] {
            for error in [
                index
                    .load_native_fast_hnsw(&fast_graph, changed, 42)
                    .unwrap_err(),
                index
                    .load_native_quality_hnsw(&quality_graph, changed, 43)
                    .unwrap_err(),
            ] {
                assert!(matches!(error, SearchError::InvalidConfig { field, .. }
                    if field.ends_with(".policy")));
            }
        }
        assert!(
            index
                .load_native_fast_hnsw(&fast_graph, params, 43)
                .is_err()
        );
        assert!(
            index
                .load_native_quality_hnsw(&quality_graph, params, 42)
                .is_err()
        );
        assert!(index.has_native_fast_hnsw());
        assert!(index.has_native_quality_hnsw());
        let fast_policy = index.native_fast_hnsw.as_ref().unwrap();
        let quality_policy = index.native_quality_hnsw.as_ref().unwrap();
        assert_eq!((fast_policy.params, fast_policy.seed), (params, 42));
        assert_eq!((quality_policy.params, quality_policy.seed), (params, 43));
        assert_eq!(
            index
                .activate_owner_backed_search(&Cx::for_testing(), &embeddings)
                .unwrap()
                .search_union(2)
                .unwrap(),
            before,
        );

        // Corruption must not discard a loaded graph or start a hidden rebuild.
        fs::write(&fast_graph, b"corrupt graph").unwrap();
        assert!(
            index
                .load_native_fast_hnsw(&fast_graph, params, 42)
                .is_err()
        );
        fs::rename(&quality_graph, root.join("moved.fshnsw")).unwrap();
        assert!(
            index
                .load_native_quality_hnsw(&quality_graph, params, 43)
                .is_err()
        );
        assert!(!quality_graph.exists());
        assert_eq!(fs::read(&fast_graph).unwrap(), b"corrupt graph");
        assert_eq!(
            index
                .activate_owner_backed_search(&Cx::for_testing(), &embeddings)
                .unwrap()
                .search_union(2)
                .unwrap(),
            before,
        );
    }

    #[test]
    fn native_graph_persistence_requires_present_graph_and_quality_owner() {
        let directory = tempfile::tempdir().unwrap();
        let root = directory.path().canonicalize().unwrap();
        let fast_path = root.join("fast.fsvi");
        let graph_path = root.join("missing.fshnsw");
        let (binding, _) = fsvi_v2_binding("persist-fast-only", 4, 75);
        write_v2_tier(&fast_path, &binding, &[("fast", &[1.0, 0.0, 0.0, 0.0])]);
        let mut index = TwoTierIndex::open_admitted_v2_with_paths(
            &TwoTierIndexPaths::new(&fast_path),
            TwoTierConfig::default(),
            &binding,
            None,
        )
        .unwrap();
        assert!(index.save_native_fast_hnsw(&graph_path).is_err());
        index
            .enable_native_quality_hnsw(&Cx::for_testing(), HnswParams::default(), 1)
            .unwrap();
        assert!(index.save_native_quality_hnsw(&graph_path).is_err());
        assert!(matches!(
            index.load_native_quality_hnsw(&graph_path, HnswParams::default(), 1),
            Err(SearchError::InvalidConfig { field, .. })
                if field == "two_tier.native_quality_hnsw.owner"
        ));
        assert!(!index.has_native_quality_hnsw());
        assert_eq!(fs::read_dir(directory.path()).unwrap().count(), 1);
    }

    #[test]
    fn native_graph_save_refuses_vector_and_receipt_aliases_before_writing() {
        for vector_name in ["graph.fshnsw", "graph.fshnsw.receipt"] {
            let directory = tempfile::tempdir().unwrap();
            let root = directory.path().canonicalize().unwrap();
            let fast_path = root.join(vector_name);
            let graph_path = root.join("graph.fshnsw");
            let (binding, _) = fsvi_v2_binding("persist-alias", 4, 76);
            write_v2_tier(&fast_path, &binding, &[("fast", &[1.0, 0.0, 0.0, 0.0])]);
            let before = fs::read(&fast_path).unwrap();
            let mut index = TwoTierIndex::open_admitted_v2_with_paths(
                &TwoTierIndexPaths::new(&fast_path),
                TwoTierConfig::default(),
                &binding,
                None,
            )
            .unwrap();
            assert_eq!(index.fast_index_path(), fast_path);
            index
                .enable_native_fast_hnsw(&Cx::for_testing(), HnswParams::default(), 1)
                .unwrap();
            let saved = index.save_native_fast_hnsw(&graph_path);
            assert!(
                matches!(&saved,
                    Err(SearchError::InvalidConfig { value, .. }) if value == "vector-alias"
                ),
                "{vector_name}: {saved:?}"
            );
            assert_eq!(fs::read(&fast_path).unwrap(), before);
            assert_eq!(fs::read_dir(directory.path()).unwrap().count(), 1);

            #[cfg(unix)]
            {
                let hard_link = root.join("hard-link.fshnsw");
                fs::hard_link(&fast_path, &hard_link).unwrap();
                assert!(index.save_native_fast_hnsw(&hard_link).is_err());
                assert_eq!(fs::read(&fast_path).unwrap(), before);
                assert_eq!(fs::read(&hard_link).unwrap(), before);
                assert!(
                    !native_hnsw_generation_receipt_path(&hard_link)
                        .unwrap()
                        .exists()
                );
            }
        }
    }

    #[test]
    fn native_fast_full_beam_matches_exact_with_tombstones_and_independent_quality() {
        for precision in [QuantizationFormat::F16, QuantizationFormat::F32] {
            let directory = tempfile::tempdir().unwrap();
            let fast_path = directory.path().join("fast.fsvi");
            let quality_path = directory.path().join("quality.fsvi");
            let (binding, mut identity) = fsvi_v2_binding("native-fast-model", 4, 70);
            identity.storage.quantization = precision;
            let fast_binding =
                FsviV2IdentityBinding::new(binding.generation(), identity.freeze().unwrap())
                    .unwrap();
            let (quality_binding, quality_identity) =
                fsvi_v2_binding("native-fast-independent-quality", 4, 70);
            let mut writer = VectorIndex::create_v2(&fast_path, fast_binding.clone()).unwrap();
            for row in 0..96 {
                let id = format!("fast-{row:03}");
                if row % 10 == 0 {
                    writer.write_record(&id, &[1.0, 0.0, 0.0, 0.0]).unwrap();
                } else {
                    writer
                        .write_tombstone_record(&id, &[1.0, 0.0, 0.0, 0.0])
                        .unwrap();
                }
            }
            writer.finish().unwrap();
            write_v2_tier(
                &quality_path,
                &quality_binding,
                &[("quality-only", &[0.0, 1.0, 0.0, 0.0])],
            );
            let mut index = TwoTierIndex::open_admitted_v2_with_paths(
                &TwoTierIndexPaths::new(&fast_path).with_quality_index(&quality_path),
                TwoTierConfig::default(),
                &fast_binding,
                Some(&quality_binding),
            )
            .unwrap();
            assert!(!index.has_native_fast_hnsw());
            let before = index.fast_admitted_owner().unwrap().witness().clone();
            index
                .enable_native_fast_hnsw(
                    &Cx::for_testing(),
                    HnswParams {
                        ef_search: 96,
                        ..HnswParams::default()
                    },
                    3,
                )
                .unwrap();
            assert!(index.has_native_fast_hnsw());
            assert!(!index.has_native_quality_hnsw());
            assert_eq!(fs::read_dir(directory.path()).unwrap().count(), 2);
            let TierSource::AdmittedV2 { owner, .. } = &index.fast_source else {
                panic!("fast tier must retain its admitted owner");
            };
            assert_eq!(Arc::strong_count(owner), 2);
            fs::rename(&fast_path, directory.path().join("moved-fast.fsvi")).unwrap();

            let fast_query = bound_query(&identity, &[1.0, 0.0, 0.0, 0.0]);
            let fast_embeddings = TieredQueryEmbeddings::fast_only(fast_query);
            for k in [0, 1, 7, 96] {
                let activated = index
                    .activate_owner_backed_search(&Cx::for_testing(), &fast_embeddings)
                    .unwrap();
                let hits = activated.search_fast(k).unwrap();
                assert_eq!(
                    hits,
                    activated.fast().unwrap().search_top_k(k).unwrap(),
                    "precision={precision:?}, k={k}"
                );
                assert!(hits.iter().all(|hit| {
                    index
                        .fast_admitted_owner()
                        .unwrap()
                        .row(hit.index as usize)
                        .unwrap()
                        .flags()
                        .is_live()
                }));
                let coverage = activated.coverage(&hits, k).unwrap();
                assert_eq!(coverage.quality, TierQueryCoverageV1::NotRequested);
                assert_eq!(
                    coverage.fast,
                    TierQueryCoverageV1::Witnessed {
                        generation_sequence: 70,
                        live_count: 10,
                        contributed_candidates: hits.len() as u64,
                    }
                );
            }
            let foreign = TieredQueryEmbeddings::fast_only(bound_query(
                &quality_identity,
                &[1.0, 0.0, 0.0, 0.0],
            ));
            assert!(
                index
                    .activate_owner_backed_search(&Cx::for_testing(), &foreign)
                    .is_err()
            );
            let quality_embeddings = TieredQueryEmbeddings::quality_only(bound_query(
                &quality_identity,
                &[0.0, 1.0, 0.0, 0.0],
            ));
            let quality_exact = index
                .activate_owner_backed_search(&Cx::for_testing(), &quality_embeddings)
                .unwrap()
                .search_quality(1)
                .unwrap();
            let progressive_embeddings = TieredQueryEmbeddings::progressive(
                bound_query(&identity, &[1.0, 0.0, 0.0, 0.0]),
                bound_query(&quality_identity, &[0.0, 1.0, 0.0, 0.0]),
            );
            let union_before = index
                .activate_owner_backed_search(&Cx::for_testing(), &progressive_embeddings)
                .unwrap()
                .search_union(11)
                .unwrap();
            index
                .enable_native_quality_hnsw(&Cx::for_testing(), HnswParams::default(), 5)
                .unwrap();
            assert!(index.has_native_fast_hnsw());
            assert!(index.has_native_quality_hnsw());
            assert_eq!(
                index
                    .activate_owner_backed_search(&Cx::for_testing(), &quality_embeddings)
                    .unwrap()
                    .search_quality(1)
                    .unwrap(),
                quality_exact
            );
            let both = index
                .activate_owner_backed_search(&Cx::for_testing(), &progressive_embeddings)
                .unwrap();
            let union = both.search_union(11).unwrap();
            assert_eq!(union, union_before);
            assert!(union.iter().any(|hit| hit.doc_id == "quality-only"));
            let coverage = both.coverage(&union, 11).unwrap();
            assert_eq!(
                coverage.fast,
                TierQueryCoverageV1::Witnessed {
                    generation_sequence: 70,
                    live_count: 10,
                    contributed_candidates: 10,
                }
            );
            assert_eq!(
                coverage.quality,
                TierQueryCoverageV1::Witnessed {
                    generation_sequence: 70,
                    live_count: 1,
                    contributed_candidates: 1,
                }
            );
            assert_eq!(index.fast_admitted_owner().unwrap().witness(), &before);
            let before_hits = index
                .activate_owner_backed_search(&Cx::for_testing(), &fast_embeddings)
                .unwrap()
                .search_fast(3)
                .unwrap();
            assert!(
                index
                    .enable_native_fast_hnsw(
                        &Cx::for_testing(),
                        HnswParams {
                            m0: 1,
                            ..HnswParams::default()
                        },
                        8
                    )
                    .is_err()
            );
            assert_eq!(
                index
                    .activate_owner_backed_search(&Cx::for_testing(), &fast_embeddings)
                    .unwrap()
                    .search_fast(3)
                    .unwrap(),
                before_hits
            );
            assert!(index.has_native_quality_hnsw());
        }
    }

    #[test]
    fn admitted_classified_tiers_exclude_f16_underflow_from_coverage() {
        let params = SearchParams {
            parallel_enabled: true,
            parallel_threshold: 0,
            parallel_chunk_size: 1,
        };
        let cx = Cx::for_testing();
        for state in ["mixed", "unusable", "empty"] {
            let directory = tempfile::tempdir().unwrap();
            let (fast_binding, fast_identity) = fsvi_v2_binding("signal-fast", 4, 101);
            let (quality_binding, quality_identity) = fsvi_v2_binding("signal-quality", 4, 101);
            let fast_path = directory.path().join("fast.fsvi");
            let quality_path = directory.path().join("quality.fsvi");
            let mut fast_writer = VectorIndex::create_v2(&fast_path, fast_binding.clone()).unwrap();
            let mut quality_writer =
                VectorIndex::create_v2(&quality_path, quality_binding.clone()).unwrap();
            if state != "empty" {
                fast_writer.write_legacy_f16_zero_fixture("fast-rounded-zero");
                quality_writer.write_legacy_f16_zero_fixture("quality-rounded-zero");
            }
            if state == "mixed" {
                fast_writer
                    .write_record("fast-negative", &[-0.5, 0.5, 0.0, 0.0])
                    .unwrap();
                quality_writer
                    .write_record("quality-negative", &[-0.25, 0.5, 0.0, 0.0])
                    .unwrap();
            }
            fast_writer.finish().unwrap();
            quality_writer.finish().unwrap();
            let mut index = TwoTierIndex::open_admitted_v2_with_paths(
                &TwoTierIndexPaths::new(fast_path).with_quality_index(quality_path),
                TwoTierConfig::default(),
                &fast_binding,
                Some(&quality_binding),
            )
            .unwrap();
            let query = [1.0, 0.0, 0.0, 0.0];
            let embeddings = TieredQueryEmbeddings::progressive(
                bound_query(&fast_identity, &query),
                bound_query(&quality_identity, &query),
            );
            let (reason, expected_ids): (_, &[&str]) = match state {
                "mixed" => (None, &["quality-negative", "fast-negative"]),
                "unusable" => (Some(ZeroSignalReason::NoUsableVectors), &[]),
                _ => (Some(ZeroSignalReason::NewlyCreatedEmpty), &[]),
            };
            let live_count = match state {
                "mixed" => 2,
                "unusable" => 1,
                _ => 0,
            };
            for native in [false, true] {
                if native {
                    if state == "empty" {
                        continue;
                    }
                    index
                        .enable_native_fast_hnsw(&cx, HnswParams::default(), 71)
                        .unwrap();
                    index
                        .enable_native_quality_hnsw(&cx, HnswParams::default(), 73)
                        .unwrap();
                }
                let activated = index
                    .activate_owner_backed_search(&cx, &embeddings)
                    .unwrap();
                assert_eq!(
                    activated.search_fast_classified(0).unwrap().zero_signal,
                    Some(ZeroSignalReason::CallerRequestedZeroK)
                );
                let fast = activated.search_fast_classified(1).unwrap();
                let quality = activated.search_quality_classified(1).unwrap();
                let tuned = activated
                    .search_fast_classified_with_params(1, Some(params))
                    .unwrap();
                assert_eq!(fast.zero_signal, reason);
                assert_eq!(quality.zero_signal, reason);
                assert_eq!(tuned.zero_signal, reason);
                assert_eq!(
                    index.last_zero_signal.load(AtomicOrdering::Relaxed),
                    reason.map_or(ZERO_SIGNAL_NONE, zero_signal_code)
                );
                assert_eq!(fast.hits, tuned.hits);
                let union = activated.search_union(2).unwrap();
                let ids: Vec<_> = union.iter().map(|hit| hit.doc_id.as_str()).collect();
                assert_eq!(ids, expected_ids);

                let coverage = activated.coverage(&union, 1).unwrap();
                let witnessed = TierQueryCoverageV1::Witnessed {
                    generation_sequence: 101,
                    live_count,
                    contributed_candidates: u64::from(state == "mixed"),
                };
                assert_eq!(coverage.fast, witnessed);
                assert_eq!(coverage.quality, witnessed);
                if state != "empty" {
                    // Raw numeric search provides an independent negative
                    // control. Its zero-scoring F16 row must earn no coverage.
                    let raw = index.fast_tier().search_top_k(&query, 1, None).unwrap();
                    assert_eq!(raw[0].doc_id, "fast-rounded-zero");
                    assert_eq!(
                        activated.coverage(&raw, 1).unwrap().fast,
                        TierQueryCoverageV1::Witnessed {
                            generation_sequence: 101,
                            live_count,
                            contributed_candidates: 0,
                        }
                    );
                }
            }
        }
    }

    #[test]
    fn native_fast_coverage_counts_approximate_candidates_not_the_exact_oracle() {
        let directory = tempfile::tempdir().unwrap();
        let fast_path = directory.path().join("fast.fsvi");
        let (binding, identity) = fsvi_v2_binding("native-fast-coverage", 4, 73);
        let mut ids = ["a", "b", "c", "d"];
        ids.sort_by_key(|id| crate::fnv1a_hash(id.as_bytes()));
        write_v2_tier(
            &fast_path,
            &binding,
            &[
                (ids[0], &[1.0, 0.0, 0.0, 0.0]),
                (ids[1], &[0.0, 0.0, 1.0, 0.0]),
                (ids[2], &[0.0, -1.0, 0.0, 0.0]),
                (ids[3], &[0.0, 1.0, 0.0, 0.0]),
            ],
        );
        let mut index = TwoTierIndex::open_admitted_v2_with_paths(
            &TwoTierIndexPaths::new(&fast_path),
            TwoTierConfig::default(),
            &binding,
            None,
        )
        .unwrap();
        // Deliberately narrow beam: the exact winner is beyond an intervening
        // valley on the physical 0-1-2-3 path, distinguishing routed retrieval.
        index
            .enable_native_fast_hnsw(
                &Cx::for_testing(),
                HnswParams {
                    m0: 2,
                    ef_search: 1,
                    ..HnswParams::default()
                },
                3,
            )
            .unwrap();
        let embeddings =
            TieredQueryEmbeddings::fast_only(bound_query(&identity, &[0.0, 1.0, 0.0, 0.0]));
        let activated = index
            .activate_owner_backed_search(&Cx::for_testing(), &embeddings)
            .unwrap();
        let exact = activated.fast().unwrap().search_top_k(1).unwrap();
        let approximate = activated.search_fast(1).unwrap();
        assert_eq!(exact[0].doc_id, ids[3]);
        assert_eq!(approximate[0].doc_id, ids[0]);
        for (returned, expected_contribution) in [(&approximate, 1), (&exact, 0)] {
            let coverage = activated.coverage(returned, 1).unwrap();
            assert_eq!(
                coverage.fast,
                TierQueryCoverageV1::Witnessed {
                    generation_sequence: 73,
                    live_count: 4,
                    contributed_candidates: expected_contribution,
                }
            );
            assert_eq!(coverage.quality, TierQueryCoverageV1::NotRequested);
        }
    }

    #[test]
    fn native_quality_full_beam_matches_exact_with_tombstones_and_partial_coverage() {
        for precision in [QuantizationFormat::F16, QuantizationFormat::F32] {
            let directory = tempfile::tempdir().unwrap();
            let fast_path = directory.path().join("fast.fsvi");
            let quality_path = directory.path().join("quality.fsvi");
            let (fast_binding, _) = fsvi_v2_binding("native-quality-fast", 4, 71);
            let (quality_binding, mut quality_identity) =
                fsvi_v2_binding("native-quality-model", 4, 71);
            quality_identity.storage.quantization = precision;
            let quality_binding = FsviV2IdentityBinding::new(
                quality_binding.generation(),
                quality_identity.freeze().unwrap(),
            )
            .unwrap();
            write_v2_tier(
                &fast_path,
                &fast_binding,
                &[("fast-only", &[1.0, 0.0, 0.0, 0.0])],
            );
            let mut writer =
                VectorIndex::create_v2(&quality_path, quality_binding.clone()).unwrap();
            for row in 0..96 {
                let id = format!("quality-{row:03}");
                if row % 10 == 0 {
                    writer.write_record(&id, &[0.0, 1.0, 0.0, 0.0]).unwrap();
                } else {
                    writer
                        .write_tombstone_record(&id, &[0.0, 1.0, 0.0, 0.0])
                        .unwrap();
                }
            }
            writer.finish().unwrap();
            let paths = TwoTierIndexPaths::new(&fast_path).with_quality_index(&quality_path);
            let mut index = TwoTierIndex::open_admitted_v2_with_paths(
                &paths,
                TwoTierConfig::default(),
                &fast_binding,
                Some(&quality_binding),
            )
            .unwrap();
            assert!(!index.has_native_quality_hnsw());
            let before = index.quality_admitted_owner().unwrap().witness().clone();
            index
                .enable_native_quality_hnsw(
                    &Cx::for_testing(),
                    HnswParams {
                        ef_search: 96,
                        ..HnswParams::default()
                    },
                    3,
                )
                .unwrap();
            assert!(index.has_native_quality_hnsw());
            assert_eq!(fs::read_dir(directory.path()).unwrap().count(), 2);
            let Some(TierSource::AdmittedV2 { owner, .. }) = index.quality_source.as_ref() else {
                panic!("quality must retain its admitted owner");
            };
            assert_eq!(
                Arc::strong_count(owner),
                2,
                "tier and graph share one owner"
            );
            fs::rename(&quality_path, directory.path().join("moved-quality.fsvi")).unwrap();
            let embeddings = TieredQueryEmbeddings::quality_only(bound_query(
                &quality_identity,
                &[0.0, 1.0, 0.0, 0.0],
            ));
            for k in [0, 1, 7, 96] {
                let activated = index
                    .activate_owner_backed_search(&Cx::for_testing(), &embeddings)
                    .unwrap();
                let exact = activated.quality().unwrap().search_top_k(k).unwrap();
                let hits = activated.search_quality(k).unwrap();
                assert_eq!(hits, exact, "precision={precision:?}, k={k}");
                assert!(hits.iter().all(|hit| {
                    index
                        .quality_admitted_owner()
                        .unwrap()
                        .row(hit.index as usize)
                        .unwrap()
                        .flags()
                        .is_live()
                }));
                assert_eq!(
                    activated.coverage(&hits, k).unwrap().quality,
                    TierQueryCoverageV1::Witnessed {
                        generation_sequence: 71,
                        live_count: 10,
                        contributed_candidates: hits.len() as u64,
                    }
                );
            }
            assert_eq!(index.quality_admitted_owner().unwrap().witness(), &before);
            let before_hits = index
                .activate_owner_backed_search(&Cx::for_testing(), &embeddings)
                .unwrap()
                .search_quality(1)
                .unwrap();
            assert!(
                index
                    .enable_native_quality_hnsw(
                        &Cx::for_testing(),
                        HnswParams {
                            m0: 1,
                            ..HnswParams::default()
                        },
                        9,
                    )
                    .is_err()
            );
            assert!(index.has_native_quality_hnsw());
            assert_eq!(
                index
                    .activate_owner_backed_search(&Cx::for_testing(), &embeddings)
                    .unwrap()
                    .search_quality(1)
                    .unwrap(),
                before_hits
            );
        }
    }

    #[test]
    fn native_quality_coverage_counts_approximate_candidates_not_the_exact_oracle() {
        let directory = tempfile::tempdir().unwrap();
        let fast_path = directory.path().join("fast.fsvi");
        let quality_path = directory.path().join("quality.fsvi");
        let (fast_binding, _) = fsvi_v2_binding("native-coverage-fast", 4, 72);
        let (quality_binding, quality_identity) = fsvi_v2_binding("native-coverage-quality", 4, 72);
        let mut ids = ["a", "b", "c", "d"];
        ids.sort_by_key(|id| crate::fnv1a_hash(id.as_bytes()));
        write_v2_tier(
            &fast_path,
            &fast_binding,
            &[("fast", &[1.0, 0.0, 0.0, 0.0])],
        );
        write_v2_tier(
            &quality_path,
            &quality_binding,
            &[
                (ids[0], &[1.0, 0.0, 0.0, 0.0]),
                (ids[1], &[0.0, 0.0, 1.0, 0.0]),
                (ids[2], &[0.0, -1.0, 0.0, 0.0]),
                (ids[3], &[0.0, 1.0, 0.0, 0.0]),
            ],
        );
        let mut index = TwoTierIndex::open_admitted_v2_with_paths(
            &TwoTierIndexPaths::new(&fast_path).with_quality_index(&quality_path),
            TwoTierConfig::default(),
            &fast_binding,
            Some(&quality_binding),
        )
        .unwrap();
        // Seed 3 puts all four rows at layer zero. Degree two preserves the
        // 0-1-2-3 physical path; beam one stops at row 0's tied neighbour rather
        // than crossing row 2 to the exact winner. This distinguishes the modes.
        index
            .enable_native_quality_hnsw(
                &Cx::for_testing(),
                HnswParams {
                    m0: 2,
                    ef_search: 1,
                    ..HnswParams::default()
                },
                3,
            )
            .unwrap();
        let embeddings = TieredQueryEmbeddings::quality_only(bound_query(
            &quality_identity,
            &[0.0, 1.0, 0.0, 0.0],
        ));
        let activated = index
            .activate_owner_backed_search(&Cx::for_testing(), &embeddings)
            .unwrap();
        let exact = activated.quality().unwrap().search_top_k(1).unwrap();
        let approximate = activated.search_quality(1).unwrap();
        assert_eq!(exact[0].doc_id, ids[3]);
        assert_eq!(approximate[0].doc_id, ids[0]);
        for (returned, expected_contribution) in [(&approximate, 1), (&exact, 0)] {
            assert_eq!(
                activated.coverage(returned, 1).unwrap().quality,
                TierQueryCoverageV1::Witnessed {
                    generation_sequence: 72,
                    live_count: 4,
                    contributed_candidates: expected_contribution,
                }
            );
        }
        assert!(matches!(
            activated.search_with_candidate_window(EmbedderTierTag::Fast, 1, None),
            Err(SearchError::InvalidConfig { field, .. }) if field == "search_activation.fast"
        ));
        let (native_candidates, native_window) = activated
            .search_with_candidate_window(EmbedderTierTag::Quality, 1, None)
            .unwrap();
        let (exact_candidates, exact_window) = activated
            .search_with_candidate_window(
                EmbedderTierTag::Quality,
                1,
                Some(SearchParams::default()),
            )
            .unwrap();
        assert_eq!(native_candidates.hits, approximate);
        assert_eq!(exact_candidates.hits, exact);
        assert_eq!(activated.topology(), RetrievalTopology::HashControl);
        let retained = [exact[0].clone(), exact[0].clone(), approximate[0].clone()];
        let replayed = activated
            .coverage_with_params(&retained, 1, Some(SearchParams::default()))
            .unwrap();
        assert_eq!(
            replayed.quality,
            TierQueryCoverageV1::Witnessed {
                generation_sequence: 72,
                live_count: 4,
                contributed_candidates: 1,
            }
        );
        // Coverage remains available after releasing the reader. A candidate
        // outside the native window and a repeated ID cannot inflate it.
        drop(index);
        let retained = [exact[0].clone(), exact[0].clone()];
        for (window, contributed_candidates) in [(native_window, 0), (exact_window, 1)] {
            assert_eq!(
                window.into_coverage(&retained),
                SearchCoverageV1::new(
                    RetrievalTopology::HashControl,
                    TierQueryCoverageV1::NotRequested,
                    TierQueryCoverageV1::Witnessed {
                        generation_sequence: 72,
                        live_count: 4,
                        contributed_candidates,
                    },
                )
            );
        }
    }

    fn native_refresh_generation(
        root: &Path,
        sequence: u64,
        fast_rows: &[(&str, &[f32])],
        quality_rows: &[(&str, &[f32])],
    ) -> (
        TwoTierIndexPaths,
        FsviV2IdentityBinding,
        FsviV2IdentityBinding,
    ) {
        let directory = root.join(format!("generation-{sequence}"));
        fs::create_dir(&directory).unwrap();
        let fast_path = directory.join("fast.fsvi");
        let quality_path = directory.join("quality.fsvi");
        let (fast, _) = fsvi_v2_binding("incremental-refresh-fast", 4, sequence);
        let (quality, _) = fsvi_v2_binding("incremental-refresh-quality", 4, sequence);
        write_v2_tier(&fast_path, &fast, fast_rows);
        write_v2_tier(&quality_path, &quality, quality_rows);
        (
            TwoTierIndexPaths::new(fast_path).with_quality_index(quality_path),
            fast,
            quality,
        )
    }

    #[test]
    fn native_refresh_reuses_remapped_appends_and_persists_unchanged_successors() {
        let mut ids = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot"];
        ids.sort_by_key(|id| crate::fnv1a_hash(id.as_bytes()));
        let vectors = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.6, 0.8, 0.0, 0.0],
            [-1.0, 0.0, 0.0, 0.0],
        ];
        let fast_rows: Vec<_> = ids
            .iter()
            .zip(&vectors)
            .map(|(&id, vector)| (id, vector.as_slice()))
            .collect();
        let quality_rows: Vec<_> = ids
            .iter()
            .zip(vectors.iter().rev())
            .map(|(&id, vector)| (id, vector.as_slice()))
            .collect();
        let (_, fast_identity) = fsvi_v2_binding("incremental-refresh-fast", 4, 1);
        let (_, quality_identity) = fsvi_v2_binding("incremental-refresh-quality", 4, 1);
        let embeddings = TieredQueryEmbeddings::progressive(
            bound_query(&fast_identity, &[1.0, 0.0, 0.0, 0.0]),
            bound_query(&quality_identity, &[0.0, 1.0, 0.0, 0.0]),
        );
        for (native_fast, native_quality) in [(true, false), (false, true), (true, true)] {
            let directory = tempfile::tempdir().unwrap();
            let root = directory.path();
            let cx = Cx::for_testing();
            let (paths, fast, quality) = native_refresh_generation(
                root,
                1,
                &[fast_rows[1], fast_rows[3], fast_rows[5]],
                &[quality_rows[0], quality_rows[2], quality_rows[4]],
            );
            let mut index = TwoTierIndex::open_admitted_v2_with_paths(
                &paths,
                TwoTierConfig::default(),
                &fast,
                Some(&quality),
            )
            .unwrap();
            let params = HnswParams::default();
            if native_fast {
                index.enable_native_fast_hnsw(&cx, params, 3).unwrap();
            }
            if native_quality {
                index.enable_native_quality_hnsw(&cx, params, 7).unwrap();
            }
            let (next_paths, next_fast, next_quality) =
                native_refresh_generation(root, 2, &fast_rows, &quality_rows);
            let mut rebuilt = TwoTierIndex::open_admitted_v2_with_paths(
                &next_paths,
                TwoTierConfig::default(),
                &next_fast,
                Some(&next_quality),
            )
            .unwrap();
            let exact = rebuilt
                .activate_owner_backed_search(&cx, &embeddings)
                .unwrap()
                .search_union(6)
                .unwrap();
            index
                .try_replace_admitted_v2(&cx, &next_paths, &next_fast, Some(&next_quality))
                .unwrap();
            assert_eq!(index.has_native_fast_hnsw(), native_fast);
            assert_eq!(index.has_native_quality_hnsw(), native_quality);
            assert_eq!(
                index
                    .activate_owner_backed_search(&cx, &embeddings)
                    .unwrap()
                    .search_union(6)
                    .unwrap(),
                exact,
                "remapped graph nodes resolve the successor's exact physical rows"
            );

            let mut appended_receipts = Vec::new();
            for (tier, enabled, seed) in [("fast", native_fast, 3), ("quality", native_quality, 7)]
            {
                if !enabled {
                    continue;
                }
                let appended_path = root.join(format!("appended-{tier}.fshnsw"));
                let rebuilt_path = root.join(format!("rebuilt-{tier}.fshnsw"));
                let (appended, rebuilt_receipt) = if tier == "fast" {
                    rebuilt.enable_native_fast_hnsw(&cx, params, seed).unwrap();
                    (
                        index.save_native_fast_hnsw(&appended_path).unwrap(),
                        rebuilt.save_native_fast_hnsw(&rebuilt_path).unwrap(),
                    )
                } else {
                    rebuilt
                        .enable_native_quality_hnsw(&cx, params, seed)
                        .unwrap();
                    (
                        index.save_native_quality_hnsw(&appended_path).unwrap(),
                        rebuilt.save_native_quality_hnsw(&rebuilt_path).unwrap(),
                    )
                };
                assert_ne!(
                    appended.topology_sha256, rebuilt_receipt.topology_sha256,
                    "the append must preserve node identities through a nonidentity row map"
                );
                assert_eq!(appended.point_count, 6);
                assert_eq!(appended.artifact_generation.sequence, 2);
                appended_receipts.push((tier, seed, appended));
            }

            // Another publication changes identity but no document bytes.
            // The graph produced by the append must survive exactly, including
            // its nonidentity source-row map; a fresh build would lose it.
            let (same_paths, same_fast, same_quality) =
                native_refresh_generation(root, 3, &fast_rows, &quality_rows);
            index
                .try_replace_admitted_v2(&cx, &same_paths, &same_fast, Some(&same_quality))
                .unwrap();
            let mut reopened = TwoTierIndex::open_admitted_v2_with_paths(
                &same_paths,
                TwoTierConfig::default(),
                &same_fast,
                Some(&same_quality),
            )
            .unwrap();
            for (tier, seed, appended) in appended_receipts {
                let graph_path = root.join(format!("unchanged-{tier}.fshnsw"));
                let receipt = if tier == "fast" {
                    let receipt = index.save_native_fast_hnsw(&graph_path).unwrap();
                    reopened
                        .load_native_fast_hnsw(&graph_path, params, seed)
                        .unwrap();
                    receipt
                } else {
                    let receipt = index.save_native_quality_hnsw(&graph_path).unwrap();
                    reopened
                        .load_native_quality_hnsw(&graph_path, params, seed)
                        .unwrap();
                    receipt
                };
                assert_eq!(receipt.graph_sha256, appended.graph_sha256);
                assert_eq!(receipt.topology_sha256, appended.topology_sha256);
                assert_ne!(receipt.receipt_sha256, appended.receipt_sha256);
                assert_eq!(receipt.artifact_generation.sequence, 3);
                assert_ne!(
                    receipt.fsvi_whole_image_sha256,
                    appended.fsvi_whole_image_sha256
                );
            }
            assert_eq!(reopened.has_native_fast_hnsw(), native_fast);
            assert_eq!(reopened.has_native_quality_hnsw(), native_quality);
            assert_eq!(
                reopened
                    .activate_owner_backed_search(&cx, &embeddings)
                    .unwrap()
                    .search_union(6)
                    .unwrap(),
                exact
            );
        }
    }

    #[test]
    fn native_refresh_rebuilds_edited_and_physically_removed_rows() {
        let mut original = [
            ("alpha", [1.0, 0.0, 0.0, 0.0].as_slice()),
            ("bravo", [0.0, 1.0, 0.0, 0.0].as_slice()),
            ("charlie", [0.0, 0.0, 1.0, 0.0].as_slice()),
        ];
        original.sort_by_key(|(doc_id, _)| crate::fnv1a_hash(doc_id.as_bytes()));
        for change in ["edit", "delete"] {
            let directory = tempfile::tempdir().unwrap();
            let root = directory.path();
            let cx = Cx::for_testing();
            let (paths, fast, quality) =
                native_refresh_generation(root, 1, &original[1..], &original);
            let mut index = TwoTierIndex::open_admitted_v2_with_paths(
                &paths,
                TwoTierConfig::default(),
                &fast,
                Some(&quality),
            )
            .unwrap();
            let params = HnswParams::default();
            index.enable_native_fast_hnsw(&cx, params, 3).unwrap();
            index.enable_native_quality_hnsw(&cx, params, 7).unwrap();
            let (append_paths, append_fast, append_quality) =
                native_refresh_generation(root, 2, &original, &original);
            index
                .try_replace_admitted_v2(&cx, &append_paths, &append_fast, Some(&append_quality))
                .unwrap();
            // The appended row sorts before every old row. Start from this
            // nonidentity map so retaining the old graph cannot accidentally
            // match a full build of the small edited/tombstoned fixture.
            let remapped = index
                .save_native_fast_hnsw(&root.join("remapped.fshnsw"))
                .unwrap();
            let mut changed = original.to_vec();
            if change == "edit" {
                changed.iter_mut().find(|row| row.0 == "bravo").unwrap().1 = &[0.6, 0.8, 0.0, 0.0];
            } else if change == "delete" {
                changed.retain(|row| row.0 != "bravo");
            }
            let (next_paths, next_fast, next_quality) =
                native_refresh_generation(root, 3, &changed, &original);
            let mut rebuilt = TwoTierIndex::open_admitted_v2_with_paths(
                &next_paths,
                TwoTierConfig::default(),
                &next_fast,
                Some(&next_quality),
            )
            .unwrap();
            index
                .try_replace_admitted_v2(&cx, &next_paths, &next_fast, Some(&next_quality))
                .unwrap();
            rebuilt.enable_native_fast_hnsw(&cx, params, 3).unwrap();
            let actual = index
                .save_native_fast_hnsw(&root.join("refreshed.fshnsw"))
                .unwrap();
            let expected = rebuilt
                .save_native_fast_hnsw(&root.join("rebuilt.fshnsw"))
                .unwrap();
            assert_eq!(actual.graph_sha256, expected.graph_sha256, "{change}");
            assert_ne!(actual.topology_sha256, remapped.topology_sha256, "{change}");
            let (_, identity) = fsvi_v2_binding("incremental-refresh-fast", 4, 3);
            let embeddings =
                TieredQueryEmbeddings::fast_only(bound_query(&identity, &[0.0, 1.0, 0.0, 0.0]));
            let activated = index
                .activate_owner_backed_search(&cx, &embeddings)
                .unwrap();
            let hits = activated.search_fast(3).unwrap();
            assert_eq!(hits, activated.fast().unwrap().search_top_k(3).unwrap());
            if change != "edit" {
                assert!(hits.iter().all(|hit| hit.doc_id != "bravo"));
            }
            assert!(index.has_native_quality_hnsw());
            assert_eq!(index.quality_admitted_owner().unwrap().live_count(), 3);
        }
    }

    #[test]
    fn native_refresh_reuses_tombstones_and_restorations_in_each_tier() {
        let mut rows = [
            ("alpha", [1.0, 0.0, 0.0, 0.0].as_slice()),
            ("bravo", [0.0, 1.0, 0.0, 0.0].as_slice()),
            ("charlie", [0.0, 0.0, 1.0, 0.0].as_slice()),
        ];
        rows.sort_by_key(|(doc_id, _)| crate::fnv1a_hash(doc_id.as_bytes()));
        let (_, fast_identity) = fsvi_v2_binding("incremental-refresh-fast", 4, 1);
        let (_, quality_identity) = fsvi_v2_binding("incremental-refresh-quality", 4, 1);
        let embeddings = TieredQueryEmbeddings::progressive(
            bound_query(&fast_identity, &[0.0, 1.0, 0.0, 0.0]),
            bound_query(&quality_identity, &[0.0, 0.0, 1.0, 0.0]),
        );
        for (delete_fast, delete_quality) in [(true, false), (false, true), (true, true)] {
            let directory = tempfile::tempdir().unwrap();
            let root = directory.path();
            let cx = Cx::for_testing();
            let (paths, fast, quality) = native_refresh_generation(root, 1, &rows[1..], &rows[1..]);
            let mut index = TwoTierIndex::open_admitted_v2_with_paths(
                &paths,
                TwoTierConfig::default(),
                &fast,
                Some(&quality),
            )
            .unwrap();
            let params = HnswParams::default();
            index.enable_native_fast_hnsw(&cx, params, 3).unwrap();
            index.enable_native_quality_hnsw(&cx, params, 7).unwrap();
            let (paths, fast, quality) = native_refresh_generation(root, 2, &rows, &rows);
            index
                .try_replace_admitted_v2(&cx, &paths, &fast, Some(&quality))
                .unwrap();
            // These graphs preserve an append's nonidentity row permutation.
            // Rebuilding after a liveness change cannot produce the same bytes.
            let previous_fast = index
                .save_native_fast_hnsw(&root.join("previous-fast.fshnsw"))
                .unwrap();
            let previous_quality = index
                .save_native_quality_hnsw(&root.join("previous-quality.fshnsw"))
                .unwrap();

            for (sequence, restore) in [(3, false), (4, true)] {
                let (paths, fast, quality) =
                    native_refresh_generation(root, sequence, &rows, &rows);
                if !restore {
                    for (delete, path, binding, removed) in [
                        (delete_fast, paths.fast_index(), &fast, "bravo"),
                        (
                            delete_quality,
                            paths.quality_index().unwrap(),
                            &quality,
                            "charlie",
                        ),
                    ] {
                        if delete {
                            let mut writer = VectorIndex::create_v2(path, binding.clone()).unwrap();
                            for (doc_id, vector) in &rows {
                                if *doc_id == removed {
                                    writer.write_tombstone_record(doc_id, vector).unwrap();
                                } else {
                                    writer.write_record(doc_id, vector).unwrap();
                                }
                            }
                            writer.finish().unwrap();
                        }
                    }
                }
                index
                    .try_replace_admitted_v2(&cx, &paths, &fast, Some(&quality))
                    .unwrap();
                let mut reopened = TwoTierIndex::open_admitted_v2_with_paths(
                    &paths,
                    TwoTierConfig::default(),
                    &fast,
                    Some(&quality),
                )
                .unwrap();
                for (tier, deleted, previous, seed) in [
                    ("fast", delete_fast, &previous_fast, 3),
                    ("quality", delete_quality, &previous_quality, 7),
                ] {
                    let graph_path = root.join(format!("state-{sequence}-{tier}.fshnsw"));
                    let receipt = if tier == "fast" {
                        let receipt = index.save_native_fast_hnsw(&graph_path).unwrap();
                        reopened
                            .load_native_fast_hnsw(&graph_path, params, seed)
                            .unwrap();
                        receipt
                    } else {
                        let receipt = index.save_native_quality_hnsw(&graph_path).unwrap();
                        reopened
                            .load_native_quality_hnsw(&graph_path, params, seed)
                            .unwrap();
                        receipt
                    };
                    assert_eq!(receipt.graph_sha256, previous.graph_sha256, "{tier}");
                    assert_eq!(receipt.topology_sha256, previous.topology_sha256, "{tier}");
                    assert_ne!(receipt.receipt_sha256, previous.receipt_sha256);
                    assert_eq!(receipt.artifact_generation.sequence, sequence);
                    assert_eq!(
                        receipt.ordered_live_docset_digest == previous.ordered_live_docset_digest,
                        !deleted || restore,
                        "{tier} must attest its own current liveness"
                    );
                }
                for candidate in [&index, &reopened] {
                    let activated = candidate
                        .activate_owner_backed_search(&cx, &embeddings)
                        .unwrap();
                    let fast_hits = activated.search_fast(3).unwrap();
                    let quality_hits = activated.search_quality(3).unwrap();
                    assert_eq!(
                        fast_hits.len(),
                        rows.len() - usize::from(delete_fast && !restore)
                    );
                    assert_eq!(
                        quality_hits.len(),
                        rows.len() - usize::from(delete_quality && !restore)
                    );
                    assert_eq!(
                        fast_hits,
                        activated.fast().unwrap().search_top_k(3).unwrap()
                    );
                    assert_eq!(
                        quality_hits,
                        activated.quality().unwrap().search_top_k(3).unwrap()
                    );
                    assert_eq!(
                        fast_hits.iter().any(|hit| hit.doc_id == "bravo"),
                        !delete_fast || restore
                    );
                    assert_eq!(
                        quality_hits.iter().any(|hit| hit.doc_id == "charlie"),
                        !delete_quality || restore
                    );
                }
            }
        }
    }

    #[test]
    fn native_refresh_rejected_generation_keeps_both_incumbent_graphs() {
        let directory = tempfile::tempdir().unwrap();
        let root = directory.path();
        let cx = Cx::for_testing();
        let original = [("retained", [1.0, 0.0, 0.0, 0.0].as_slice())];
        let (paths, fast, quality) = native_refresh_generation(root, 1, &original, &original);
        let mut index = TwoTierIndex::open_admitted_v2_with_paths(
            &paths,
            TwoTierConfig::default(),
            &fast,
            Some(&quality),
        )
        .unwrap();
        let params = HnswParams::default();
        index.enable_native_fast_hnsw(&cx, params, 3).unwrap();
        index.enable_native_quality_hnsw(&cx, params, 7).unwrap();
        let before_fast = index.fast_admitted_owner().unwrap().witness().clone();
        let before_quality = index.quality_admitted_owner().unwrap().witness().clone();
        let fast_graph = root.join("fast.fshnsw");
        let quality_graph = root.join("quality.fshnsw");
        let fast_receipt = index.save_native_fast_hnsw(&fast_graph).unwrap();
        let quality_receipt = index.save_native_quality_hnsw(&quality_graph).unwrap();
        let appended = [original[0], ("appended", [0.0, 1.0, 0.0, 0.0].as_slice())];
        let (next_paths, next_fast, _) = native_refresh_generation(root, 2, &appended, &original);
        let (next_quality, _) = fsvi_v2_binding("incremental-refresh-quality", 4, 3);
        write_v2_tier(
            next_paths.quality_index().unwrap(),
            &next_quality,
            &original,
        );

        // Each artifact is independently valid, but mixing complete generation
        // identities cannot replace either incumbent owner or graph.
        let error = index
            .try_replace_admitted_v2(&cx, &next_paths, &next_fast, Some(&next_quality))
            .unwrap_err();
        assert!(matches!(error, SearchError::InvalidConfig { field, .. }
            if field == "two_tier.v2.generation"));
        assert_eq!(index.fast_admitted_owner().unwrap().witness(), &before_fast);
        assert_eq!(
            index.quality_admitted_owner().unwrap().witness(),
            &before_quality
        );
        assert_eq!(
            index.save_native_fast_hnsw(&fast_graph).unwrap(),
            fast_receipt
        );
        assert_eq!(
            index.save_native_quality_hnsw(&quality_graph).unwrap(),
            quality_receipt
        );
        assert_eq!(index.fast_index_path(), paths.fast_index());
        assert_eq!(index.quality_index_path(), paths.quality_index());

        cx.set_cancel_requested(true);
        assert!(matches!(
            index.try_replace_admitted_v2(&cx, &next_paths, &next_fast, Some(&next_quality)),
            Err(SearchError::Cancelled { .. })
        ));
        cx.set_cancel_requested(false);
        let (_, fast_identity) = fsvi_v2_binding("incremental-refresh-fast", 4, 1);
        let (_, quality_identity) = fsvi_v2_binding("incremental-refresh-quality", 4, 1);
        let embeddings = TieredQueryEmbeddings::progressive(
            bound_query(&fast_identity, &[1.0, 0.0, 0.0, 0.0]),
            bound_query(&quality_identity, &[1.0, 0.0, 0.0, 0.0]),
        );
        let hits = index
            .activate_owner_backed_search(&cx, &embeddings)
            .unwrap()
            .search_union(2)
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].doc_id, "retained");
    }

    #[test]
    fn native_policies_survive_transactional_replacement_and_missing_quality() {
        for enable_fast in [false, true] {
            let directory = tempfile::tempdir().unwrap();
            let make_generation = |sequence, quality_doc: Option<&str>| {
                let generation_dir = directory.path().join(format!("generation-{sequence}"));
                fs::create_dir(&generation_dir).unwrap();
                let fast_path = generation_dir.join("fast.fsvi");
                let (fast_binding, _) = fsvi_v2_binding("native-refresh-fast", 4, sequence);
                write_v2_tier(
                    &fast_path,
                    &fast_binding,
                    &[(&format!("fast-{sequence}"), &[1.0, 0.0, 0.0, 0.0])],
                );
                let mut paths = TwoTierIndexPaths::new(fast_path);
                let quality_binding = quality_doc.map(|doc| {
                    let quality_path = generation_dir.join("quality.fsvi");
                    let (binding, _) = fsvi_v2_binding("native-refresh-quality", 4, sequence);
                    write_v2_tier(&quality_path, &binding, &[(doc, &[0.0, 1.0, 0.0, 0.0])]);
                    paths = paths.clone().with_quality_index(quality_path);
                    binding
                });
                (paths, fast_binding, quality_binding)
            };
            let (paths, fast, quality) = make_generation(1, Some("old-quality"));
            let open = || {
                TwoTierIndex::open_admitted_v2_with_paths(
                    &paths,
                    TwoTierConfig::default(),
                    &fast,
                    quality.as_ref(),
                )
                .unwrap()
            };
            let mut index = open();
            let mut retained_reader = open();
            assert_eq!(index.fast_index_path(), paths.fast_index());
            assert_eq!(index.quality_index_path(), paths.quality_index());
            if enable_fast {
                index
                    .enable_native_fast_hnsw(&Cx::for_testing(), HnswParams::default(), 3)
                    .unwrap();
                retained_reader
                    .enable_native_fast_hnsw(&Cx::for_testing(), HnswParams::default(), 3)
                    .unwrap();
            }
            index
                .enable_native_quality_hnsw(&Cx::for_testing(), HnswParams::default(), 7)
                .unwrap();
            retained_reader
                .enable_native_quality_hnsw(&Cx::for_testing(), HnswParams::default(), 7)
                .unwrap();
            let (_, identity) = fsvi_v2_binding("native-refresh-quality", 4, 1);
            let embeddings =
                TieredQueryEmbeddings::quality_only(bound_query(&identity, &[0.0, 1.0, 0.0, 0.0]));
            let before = index.quality_admitted_owner().unwrap().witness().clone();
            let before_fast = index.fast_admitted_owner().unwrap().witness().clone();
            let (bad_paths, bad_fast, bad_quality) = make_generation(4, Some("bad-quality"));
            fs::write(bad_paths.quality_index().unwrap(), b"invalid fsvi").unwrap();
            assert!(
                index
                    .try_replace_admitted_v2(
                        &Cx::for_testing(),
                        &bad_paths,
                        &bad_fast,
                        bad_quality.as_ref()
                    )
                    .is_err()
            );
            assert!(index.has_native_quality_hnsw());
            assert_eq!(index.has_native_fast_hnsw(), enable_fast);
            assert_eq!(index.fast_admitted_owner().unwrap().witness(), &before_fast);
            assert_eq!(index.quality_admitted_owner().unwrap().witness(), &before);
            assert_eq!(index.fast_index_path(), paths.fast_index());
            assert_eq!(index.quality_index_path(), paths.quality_index());
            assert_eq!(
                index
                    .activate_owner_backed_search(&Cx::for_testing(), &embeddings)
                    .unwrap()
                    .search_quality(1)
                    .unwrap()[0]
                    .doc_id,
                "old-quality"
            );

            let (mixed_paths, mixed_fast, _) = make_generation(5, Some("mixed-quality"));
            let (foreign_quality, _) = fsvi_v2_binding("native-refresh-quality", 4, 6);
            write_v2_tier(
                mixed_paths.quality_index().unwrap(),
                &foreign_quality,
                &[("mixed-quality", &[0.0, 1.0, 0.0, 0.0])],
            );
            // Both files are independently admissible and their legacy nonces
            // agree. Ordinary open must join their full v2 generations before
            // either exact retrieval or native graph activation is possible.
            let error = TwoTierIndex::open_admitted_v2_with_paths(
                &mixed_paths,
                TwoTierConfig::default(),
                &mixed_fast,
                Some(&foreign_quality),
            )
            .expect_err("ordinary open must refuse mixed generations");
            assert!(matches!(
                error,
                SearchError::InvalidConfig { field, .. } if field == "two_tier.v2.generation"
            ));
            assert!(matches!(
                index.try_replace_admitted_v2(&Cx::for_testing(), &mixed_paths, &mixed_fast, Some(&foreign_quality)),
                Err(SearchError::InvalidConfig { field, .. }) if field == "two_tier.v2.generation"
            ));
            assert!(index.has_native_quality_hnsw());
            assert_eq!(index.has_native_fast_hnsw(), enable_fast);
            assert_eq!(index.fast_admitted_owner().unwrap().witness(), &before_fast);
            assert_eq!(index.quality_admitted_owner().unwrap().witness(), &before);
            assert_eq!(index.fast_index_path(), paths.fast_index());
            assert_eq!(index.quality_index_path(), paths.quality_index());

            let (fast_only_paths, fast_only_binding, _) = make_generation(2, None);
            index
                .try_replace_admitted_v2(
                    &Cx::for_testing(),
                    &fast_only_paths,
                    &fast_only_binding,
                    None,
                )
                .unwrap();
            assert!(!index.has_native_quality_hnsw());
            assert_eq!(index.has_native_fast_hnsw(), enable_fast);
            assert_eq!(index.fast_index_path(), fast_only_paths.fast_index());
            assert_eq!(index.quality_index_path(), None);
            let (_, fast_identity) = fsvi_v2_binding("native-refresh-fast", 4, 1);
            let fast_embeddings = TieredQueryEmbeddings::fast_only(bound_query(
                &fast_identity,
                &[1.0, 0.0, 0.0, 0.0],
            ));
            assert_eq!(
                index
                    .activate_owner_backed_search(&Cx::for_testing(), &fast_embeddings)
                    .unwrap()
                    .search_fast(1)
                    .unwrap()[0]
                    .doc_id,
                "fast-2"
            );
            assert!(index.quality_admitted_owner().is_none());
            assert!(
                index
                    .activate_owner_backed_search(&Cx::for_testing(), &embeddings)
                    .is_err()
            );

            let (successor_paths, successor_fast, successor_quality) =
                make_generation(3, Some("new-quality"));
            index
                .try_replace_admitted_v2(
                    &Cx::for_testing(),
                    &successor_paths,
                    &successor_fast,
                    successor_quality.as_ref(),
                )
                .unwrap();
            assert!(index.has_native_quality_hnsw());
            assert_eq!(index.has_native_fast_hnsw(), enable_fast);
            assert_eq!(index.fast_index_path(), successor_paths.fast_index());
            assert_eq!(index.quality_index_path(), successor_paths.quality_index());
            assert_eq!(retained_reader.fast_index_path(), paths.fast_index());
            assert_eq!(retained_reader.quality_index_path(), paths.quality_index());
            assert_eq!(
                index
                    .activate_owner_backed_search(&Cx::for_testing(), &fast_embeddings)
                    .unwrap()
                    .search_fast(1)
                    .unwrap()[0]
                    .doc_id,
                "fast-3"
            );
            assert_eq!(
                retained_reader
                    .activate_owner_backed_search(&Cx::for_testing(), &fast_embeddings)
                    .unwrap()
                    .search_fast(1)
                    .unwrap()[0]
                    .doc_id,
                "fast-1"
            );
            assert_eq!(
                retained_reader.fast_admitted_owner().unwrap().witness(),
                &before_fast
            );
            assert_eq!(
                index
                    .activate_owner_backed_search(&Cx::for_testing(), &embeddings)
                    .unwrap()
                    .search_quality(1)
                    .unwrap()[0]
                    .doc_id,
                "new-quality"
            );
            assert_eq!(
                retained_reader
                    .activate_owner_backed_search(&Cx::for_testing(), &embeddings)
                    .unwrap()
                    .search_quality(1)
                    .unwrap()[0]
                    .doc_id,
                "old-quality"
            );
            assert_eq!(
                retained_reader.quality_admitted_owner().unwrap().witness(),
                &before
            );
            assert!(
                !open().has_native_quality_hnsw(),
                "a fresh open starts exact"
            );
            assert!(!open().has_native_fast_hnsw());
        }
    }

    /// bd-ctzo C2: the document that matters is ABSENT from the fast tier's
    /// top-k, so `QualityOnly` must reach it by searching the quality owner
    /// directly, and `FullProgressive` must reach it through an independent
    /// per-tier union -- not by rescoring a fast-selected pool.
    ///
    /// The fixture is deliberately adversarial: the fast tier's vectors put
    /// doc-far last, so any implementation that takes the fast top-1 and
    /// rescores it can never surface doc-far. The final assertion is the
    /// planted negative for exactly that anti-pattern.
    #[test]
    fn quality_only_and_union_reach_a_document_outside_the_fast_pool() {
        let dir = temp_index_dir("ctzo-out-of-fast-pool");
        fs::create_dir_all(&dir).expect("create temp dir");
        let fast_path = dir.join(VECTOR_INDEX_FAST_FILENAME);
        let quality_path = dir.join(VECTOR_INDEX_QUALITY_FILENAME);
        let (fast_binding, fast_identity) = fsvi_v2_binding("ctzo-fast-model", 4, 71);
        let (quality_binding, quality_identity) = fsvi_v2_binding("ctzo-quality-model", 4, 71);

        // doc-far is orthogonal to the fast query and adjacent to it in the
        // quality space: the tiers genuinely disagree about relevance.
        write_v2_tier(
            &fast_path,
            &fast_binding,
            &[
                ("doc-near", &[1.0, 0.0, 0.0, 0.0]),
                ("doc-far", &[0.0, 0.0, 1.0, 0.0]),
            ],
        );
        // The quality tier additionally holds a document the FAST TIER DOES
        // NOT CONTAIN AT ALL. No amount of rescoring a fast-selected pool can
        // ever produce it, which is what makes the union assertion below able
        // to tell independent retrieval from fast-pool rescoring.
        write_v2_tier(
            &quality_path,
            &quality_binding,
            &[
                ("doc-near", &[0.0, 0.0, 1.0, 0.0]),
                ("doc-far", &[0.0, 0.5, 0.0, 0.0]),
                ("doc-quality-only", &[0.0, 1.0, 0.0, 0.0]),
            ],
        );

        let paths = TwoTierIndexPaths::new(&fast_path).with_quality_index(&quality_path);
        let index = TwoTierIndex::open_admitted_v2_with_paths(
            &paths,
            TwoTierConfig::default(),
            &fast_binding,
            Some(&quality_binding),
        )
        .expect("admit both tiers");

        let fast_query = bound_query(&fast_identity, &[1.0, 0.0, 0.0, 0.0]);
        let quality_query = bound_query(&quality_identity, &[0.0, 1.0, 0.0, 0.0]);

        // The fast pool at k=1 contains ONLY doc-near.
        let fast_only_embeddings = TieredQueryEmbeddings::fast_only(fast_query.clone());
        let fast_only = index
            .activate_owner_backed_search(&Cx::for_testing(), &fast_only_embeddings)
            .expect("fast-only activation");
        // HashControl, not FastOnly: `fsvi_v2_binding` builds its identities
        // from `explicit_test_model`, which is a deterministic control space.
        // The retrieval SHAPE under test is unchanged -- what changed
        // (bd-ctzo C4) is that a control-lane query no longer reports one of
        // the three semantic topology names. Before that guard these
        // assertions read `FastOnly` / `QualityOnly` / `FullProgressive`,
        // which was this fixture claiming semantic availability it has never
        // had.
        assert_eq!(fast_only.topology(), RetrievalTopology::HashControl);
        let fast_pool = fast_only.search_fast(1).expect("fast search");
        assert_eq!(fast_pool[0].doc_id, "doc-near");
        assert!(
            !fast_pool.iter().any(|hit| hit.doc_id == "doc-far"),
            "the fixture is only meaningful while doc-far is outside the fast pool"
        );

        // QualityOnly retrieves from the quality owner directly and reaches it.
        let quality_only_embeddings = TieredQueryEmbeddings::quality_only(quality_query.clone());
        let quality_only = index
            .activate_owner_backed_search(&Cx::for_testing(), &quality_only_embeddings)
            .expect("quality-only activation");
        assert_eq!(quality_only.topology(), RetrievalTopology::HashControl);
        assert_eq!(
            quality_only.search_quality(1).expect("quality search")[0].doc_id,
            "doc-quality-only",
            "QualityOnly must reach a document the fast tier does not even contain"
        );
        assert!(
            quality_only.search_fast(1).is_err(),
            "a quality-only activation exposes no fast retrieval"
        );

        // FullProgressive unions independent per-tier retrieval.
        let progressive_embeddings = TieredQueryEmbeddings::progressive(fast_query, quality_query);
        let progressive = index
            .activate_owner_backed_search(&Cx::for_testing(), &progressive_embeddings)
            .expect("progressive activation");
        assert_eq!(progressive.topology(), RetrievalTopology::HashControl);
        let union = progressive.search_union(2).expect("union");
        let union_ids: Vec<&str> = union.iter().map(|hit| hit.doc_id.as_str()).collect();
        // THE DISCRIMINATING ASSERTION: doc-quality-only exists in no fast
        // pool, so a union that quietly degraded to fast-pool retrieval --
        // or to rescoring one -- cannot satisfy this.
        assert!(
            union_ids.contains(&"doc-quality-only"),
            "the union must carry independent quality retrieval, got {union_ids:?}"
        );
        assert!(
            union_ids.contains(&"doc-near"),
            "the union must also carry the fast tier's own selection, got {union_ids:?}"
        );
        // Deterministic order: scores descending, doc_id breaking ties, so the
        // result never depends on which tier answered first.
        for pair in union.windows(2) {
            assert!(
                pair[0].score > pair[1].score
                    || (pair[0].score.to_bits() == pair[1].score.to_bits()
                        && pair[0].doc_id <= pair[1].doc_id),
                "union ordering must be deterministic, got {union_ids:?}"
            );
        }

        // The same fixture states the anti-pattern directly: the fast pool
        // this document would have to be rescored from never contained it.
        assert!(
            !fast_pool.iter().any(|hit| hit.doc_id == "doc-quality-only"),
            "rescoring a fast-selected pool can never surface doc-quality-only; that is \
             precisely why direct quality retrieval and the union are first-class operations"
        );
    }

    /// bd-ctzo C1/C3: every identity join happens at activation, before any
    /// vector read is reachable. Each case diverges in exactly one component
    /// and must be refused by field name; the matching activation in the same
    /// test is the positive control.
    #[test]
    fn activation_refuses_every_identity_divergence_before_any_read() {
        let dir = temp_index_dir("ctzo-activation-refusals");
        fs::create_dir_all(&dir).expect("create temp dir");
        let fast_path = dir.join(VECTOR_INDEX_FAST_FILENAME);
        let (binding, identity) = fsvi_v2_binding("ctzo-guard-model", 4, 81);
        write_v2_tier(
            &fast_path,
            &binding,
            &[
                ("doc-a", &[1.0, 0.0, 0.0, 0.0]),
                ("doc-b", &[0.0, 1.0, 0.0, 0.0]),
            ],
        );
        let paths = TwoTierIndexPaths::new(&fast_path);
        let index = TwoTierIndex::open_admitted_v2_with_paths(
            &paths,
            TwoTierConfig::default(),
            &binding,
            None,
        )
        .expect("admit the fast tier");

        // The identity every join below is measured against is the artifact's
        // own: it is the binding admission proved this file's canonical bytes
        // equal, retained on the tier. There is no parameter through which a
        // caller could offer a different one, which is why "a binding foreign
        // to the artifact" is absent from the cases below -- it stopped being
        // a refusal and became unrepresentable.
        assert_eq!(
            index.fast_admitted_binding(),
            Some(&binding),
            "the tier must retain the exact binding it was admitted under"
        );

        // Positive control: the matching query activates and serves.
        let matching =
            TieredQueryEmbeddings::fast_only(bound_query(&identity, &[1.0, 0.0, 0.0, 0.0]));
        let activated = index
            .activate_owner_backed_search(&Cx::for_testing(), &matching)
            .expect("the matching query activates");
        assert_eq!(activated.search_fast(1).expect("search")[0].doc_id, "doc-a");

        // (i) Same dimension, different embedding space: the case raw vector
        // APIs silently accept.
        let (_, foreign_identity) = fsvi_v2_binding("a-foreign-model", 4, 81);
        let foreign =
            TieredQueryEmbeddings::fast_only(bound_query(&foreign_identity, &[1.0, 0.0, 0.0, 0.0]));
        let error = index
            .activate_owner_backed_search(&Cx::for_testing(), &foreign)
            .expect_err("a same-dimension foreign space must be refused");
        assert!(
            matches!(
                error,
                SearchError::InvalidConfig { ref field, .. }
                    if field == "query_embedding.fast.space_identity"
            ),
            "got {error:?}"
        );

        // (ii) THE SAME SPACE, A DIFFERENT PRODUCER, CERTIFIED COMPATIBLE.
        // This is the case a fingerprint-only join admits and the complete
        // bd-9xuj law does not: the space fingerprint is byte-identical (only
        // producer-side fields move, and none of them feed the space), and
        // both producers carry the same pinned golden-vector certificate, so
        // `verify_producer_conformance` returns
        // `ConformanceCompatibleProducer` rather than an error. That verdict
        // is comparison-grade telemetry, so activation must REFUSE it rather
        // than admit with a log line.
        let mut compatible_identity = identity.clone();
        "a-different-implementation".clone_into(&mut compatible_identity.producer.backend);
        assert_eq!(
            compatible_identity.space.fingerprint(),
            identity.space.fingerprint(),
            "the fixture is only meaningful while the SPACE is unchanged"
        );
        assert_ne!(
            compatible_identity.producer.fingerprint(),
            identity.producer.fingerprint(),
            "the fixture is only meaningful while the PRODUCER differs"
        );
        assert_eq!(
            compatible_identity.producer.golden_vectors, identity.producer.golden_vectors,
            "the fixture is only meaningful while both producers are certified compatible"
        );
        let compatible = TieredQueryEmbeddings::fast_only(bound_query(
            &compatible_identity,
            &[1.0, 0.0, 0.0, 0.0],
        ));
        let error = index
            .activate_owner_backed_search(&Cx::for_testing(), &compatible)
            .expect_err("a certified-compatible foreign producer must be refused");
        assert!(
            matches!(
                error,
                SearchError::InvalidConfig { ref field, .. }
                    if field == "search_activation.fast.producer_conformance"
            ),
            "got {error:?}"
        );

        // (iii) A quality-bound query against an index that retains no quality
        // owner: typed refusal, never a silent fast-tier substitution.
        let quality_bound =
            TieredQueryEmbeddings::quality_only(bound_query(&identity, &[1.0, 0.0, 0.0, 0.0]));
        let error = index
            .activate_owner_backed_search(&Cx::for_testing(), &quality_bound)
            .expect_err("a missing quality owner must be refused");
        assert!(
            matches!(
                error,
                SearchError::InvalidConfig { ref field, .. }
                    if field == "search_activation.quality.owner"
            ),
            "got {error:?}"
        );

        // (iv) A legacy v1 index retains no owner at all, so typed activation
        // is unreachable rather than degraded.
        let legacy_dir = temp_index_dir("ctzo-legacy");
        fs::create_dir_all(&legacy_dir).expect("create temp dir");
        let legacy_path = legacy_dir.join(VECTOR_INDEX_FAST_FILENAME);
        write_index_file(&legacy_path, &[("doc-a", &[1.0, 0.0, 0.0, 0.0])])
            .expect("write v1 fixture");
        let legacy =
            TwoTierIndex::open(&legacy_dir, TwoTierConfig::default()).expect("open legacy v1");
        assert!(
            legacy.fast_admitted_binding().is_none(),
            "a legacy v1 tier retains no admitted identity to join against"
        );
        let error = legacy
            .activate_owner_backed_search(&Cx::for_testing(), &matching)
            .expect_err("a legacy tier is not searchable under typed activation");
        assert!(
            matches!(
                error,
                SearchError::InvalidConfig { ref field, .. }
                    if field == "search_activation.fast.owner"
            ),
            "got {error:?}"
        );
    }

    /// bd-ctzo C4: coverage is reconstructed from the retained owner's own
    /// witnesses, never from a caller-supplied scalar.
    #[test]
    fn activated_coverage_comes_from_the_owner_witness() {
        let dir = temp_index_dir("ctzo-coverage");
        fs::create_dir_all(&dir).expect("create temp dir");
        let fast_path = dir.join(VECTOR_INDEX_FAST_FILENAME);
        let (binding, identity) = fsvi_v2_binding("ctzo-coverage-model", 4, 91);
        write_v2_tier(
            &fast_path,
            &binding,
            &[
                ("doc-a", &[1.0, 0.0, 0.0, 0.0]),
                ("doc-b", &[0.0, 1.0, 0.0, 0.0]),
                ("doc-c", &[0.0, 0.0, 1.0, 0.0]),
            ],
        );
        let index = TwoTierIndex::open_admitted_v2_with_paths(
            &TwoTierIndexPaths::new(&fast_path),
            TwoTierConfig::default(),
            &binding,
            None,
        )
        .expect("admit the fast tier");
        let embeddings =
            TieredQueryEmbeddings::fast_only(bound_query(&identity, &[1.0, 0.0, 0.0, 0.0]));
        let activated = index
            .activate_owner_backed_search(&Cx::for_testing(), &embeddings)
            .expect("activate");
        let tier = activated.fast().expect("fast tier activated");
        assert_eq!(tier.generation_sequence(), 91);
        assert_eq!(tier.live_count(), 3);
        assert_eq!(
            tier.owner().witness().record_count,
            3,
            "coverage is read from the retained witness, not from the caller"
        );

        // The assembled receipt: every populated field is the owner's witness
        // or a count taken against the results actually returned.
        let returned = activated.search_fast(2).expect("fast search");
        assert_eq!(returned.len(), 2);
        let coverage = activated.coverage(&returned, 2).expect("coverage");
        assert_eq!(
            coverage.fast,
            TierQueryCoverageV1::Witnessed {
                generation_sequence: 91,
                live_count: 3,
                contributed_candidates: 2,
            }
        );
        assert_eq!(
            coverage.quality,
            TierQueryCoverageV1::NotRequested,
            "a tier the query never bound is NOT REQUESTED -- not a tier that covered nothing"
        );
        assert_eq!(coverage.quality.witnessed_live_count(), None);
        assert!(
            coverage.is_hash_control(),
            "the fixture space is a deterministic control, so the receipt must say so"
        );
        // CONTRIBUTION IS COUNTED, NOT PREDICTED: hand the same activation a
        // result set containing a document this tier did not serve, and the
        // count drops rather than tracking `returned.len()`.
        let foreign = vec![VectorHit {
            index: u32::MAX,
            score: 1.0,
            doc_id: "doc-from-somewhere-else".into(),
        }];
        let diluted = activated.coverage(&foreign, 2).expect("coverage");
        assert_eq!(
            diluted.fast,
            TierQueryCoverageV1::Witnessed {
                generation_sequence: 91,
                live_count: 3,
                contributed_candidates: 0,
            }
        );
    }

    #[test]
    fn plain_v1_open_has_no_admitted_owners() {
        let dir = temp_index_dir("plain-v1-no-owners");
        fs::create_dir_all(&dir).expect("create temp dir");
        let fast_path = dir.join(VECTOR_INDEX_FAST_FILENAME);
        write_index_file(&fast_path, &[("doc-a", &[1.0, 0.0, 0.0, 0.0])])
            .expect("write v1 fixture");
        let index = TwoTierIndex::open(&dir, TwoTierConfig::default()).expect("open v1");
        assert!(index.fast_admitted_owner().is_none());
        assert!(index.quality_admitted_owner().is_none());
    }

    /// Byte-for-byte fixture snapshot of one artifact and (optionally) its
    /// WAL sidecar, for observation-invariance assertions.
    fn tier_snapshot(path: &Path) -> (Vec<u8>, Option<Vec<u8>>) {
        let main = fs::read(path).expect("read main artifact");
        let wal_path = crate::wal::wal_path_for(path);
        let wal = wal_path
            .exists()
            .then(|| fs::read(&wal_path).expect("read wal"));
        (main, wal)
    }

    #[test]
    fn observe_tier_classifies_v1_seed_live_and_v2_without_mutation() {
        let dir = temp_index_dir("observe-basic");
        fs::create_dir_all(&dir).expect("create temp dir");

        // Empty v1 seed: no content retained.
        let seed_path = dir.join("seed.idx");
        VectorIndex::create(&seed_path, "seed-model", 4)
            .expect("create seed")
            .finish()
            .expect("finish seed");
        let seed_snapshot = tier_snapshot(&seed_path);
        let seed_observation = observe_tier(&seed_path).expect("observe seed");
        assert!(
            matches!(seed_observation, FsviTierObservation::V1(_)),
            "v1 seed must observe as V1, got {seed_observation:?}"
        );
        let FsviTierObservation::V1(seed) = seed_observation else {
            return;
        };
        assert_eq!(seed.record_count, 0);
        assert_eq!(seed.active_wal_records, 0);
        assert!(!seed.wal_sidecar_present);
        assert!(!seed.retains_content());
        assert_eq!(tier_snapshot(&seed_path), seed_snapshot);

        // Live v1 with a fresh WAL append: content retained via both signals.
        let live_path = dir.join("live.idx");
        write_index_file(&live_path, &[("doc-a", &[1.0, 0.0, 0.0, 0.0])]).expect("write live v1");
        {
            let mut live = VectorIndex::open(&live_path).expect("open live v1");
            live.append("doc-wal", &[0.0, 1.0, 0.0, 0.0])
                .expect("append WAL resident");
        }
        let live_snapshot = tier_snapshot(&live_path);
        assert!(live_snapshot.1.is_some(), "fixture must have a WAL sidecar");
        let live_observation = observe_tier(&live_path).expect("observe live");
        assert!(
            matches!(live_observation, FsviTierObservation::V1(_)),
            "live v1 must observe as V1, got {live_observation:?}"
        );
        let FsviTierObservation::V1(live) = live_observation else {
            return;
        };
        assert_eq!(live.record_count, 1);
        assert_eq!(live.active_wal_records, 1);
        assert!(live.wal_sidecar_present);
        assert!(live.retains_content());
        assert_eq!(
            tier_snapshot(&live_path),
            live_snapshot,
            "observation must not rewrite the artifact or its WAL"
        );

        // v2: header-only recognition.
        let v2_path = dir.join("observed.v2.idx");
        let (binding, _) = fsvi_v2_binding("observe-v2-model", 4, 2);
        write_v2_tier(&v2_path, &binding, &[("doc-a", &[1.0, 0.0, 0.0, 0.0])]);
        let v2_snapshot = tier_snapshot(&v2_path);
        let v2_observation = observe_tier(&v2_path).expect("observe v2");
        assert!(
            matches!(v2_observation, FsviTierObservation::V2IdentityComplete(_)),
            "v2 tier must observe as V2IdentityComplete, got {v2_observation:?}"
        );
        let FsviTierObservation::V2IdentityComplete(metadata) = v2_observation else {
            return;
        };
        assert_eq!(metadata.record_count, 1);
        assert!(metadata.identity_v2.is_some());
        assert_eq!(tier_snapshot(&v2_path), v2_snapshot);
    }

    /// NO-GO item 2 repair, stale-WAL half: `VectorIndex::open` DELETES a
    /// stale WAL sidecar; read-only observation must classify it as inactive
    /// while leaving the file byte-identical.
    #[test]
    fn observe_tier_never_deletes_a_stale_wal_sidecar() {
        let dir = temp_index_dir("observe-stale-wal");
        fs::create_dir_all(&dir).expect("create temp dir");

        // Donor: advance the compaction generation once, then append, so the
        // donor WAL header carries generation 2 (= next(1)).
        let donor_path = dir.join("donor.idx");
        write_index_file(&donor_path, &[("donor-a", &[1.0, 0.0, 0.0, 0.0])]).expect("write donor");
        {
            let mut donor = VectorIndex::open(&donor_path).expect("open donor");
            donor
                .append("donor-wal-1", &[0.0, 1.0, 0.0, 0.0])
                .expect("append pre-compaction");
            donor.compact().expect("compact to bump generation");
            donor
                .append("donor-wal-2", &[0.0, 0.0, 1.0, 0.0])
                .expect("append post-compaction");
        }
        let donor_wal = crate::wal::wal_path_for(&donor_path);
        assert!(donor_wal.exists(), "donor WAL must exist");

        // Target: generation-0 main slab with a live row; the donor WAL's
        // generation cannot match next(0), so it reads as STALE here.
        let target_path = dir.join("target.idx");
        write_index_file(&target_path, &[("doc-a", &[1.0, 0.0, 0.0, 0.0])]).expect("write target");
        let target_wal = crate::wal::wal_path_for(&target_path);
        fs::copy(&donor_wal, &target_wal).expect("transplant stale WAL");

        // Precondition: the transplanted WAL really is stale for the target.
        let (entries, wal_gen, valid_len) =
            crate::wal::read_wal(&target_wal, 4, Quantization::F16).expect("read fixture WAL");
        assert!(
            !entries.is_empty() && valid_len > 0,
            "fixture WAL has entries"
        );
        assert_ne!(
            wal_gen,
            crate::next_generation(0),
            "fixture WAL generation must mismatch the target main slab"
        );

        let snapshot = tier_snapshot(&target_path);
        let target_observation = observe_tier(&target_path).expect("observe target");
        assert!(
            matches!(target_observation, FsviTierObservation::V1(_)),
            "target must observe as V1, got {target_observation:?}"
        );
        let FsviTierObservation::V1(observation) = target_observation else {
            return;
        };
        assert_eq!(
            observation.active_wal_records, 0,
            "stale WAL entries belong to a dead generation"
        );
        assert!(observation.wal_sidecar_present);
        assert!(
            observation.retains_content(),
            "the live main row retains content regardless of WAL staleness"
        );
        assert!(
            target_wal.exists(),
            "read-only observation must NEVER delete a stale WAL (VectorIndex::open does)"
        );
        assert_eq!(
            tier_snapshot(&target_path),
            snapshot,
            "artifact and WAL must be byte-identical after observation"
        );
    }

    /// NO-GO item 2 repair, corrupt-trailer half: `VectorIndex::open`
    /// TRUNCATES a corrupt WAL trailer; read-only observation must count the
    /// valid prefix and leave the trailer bytes in place.
    #[test]
    fn observe_tier_never_truncates_a_corrupt_wal_trailer() {
        let dir = temp_index_dir("observe-corrupt-trailer");
        fs::create_dir_all(&dir).expect("create temp dir");
        let path = dir.join("trailer.idx");
        write_index_file(&path, &[("doc-a", &[1.0, 0.0, 0.0, 0.0])]).expect("write v1");
        {
            let mut index = VectorIndex::open(&path).expect("open v1");
            index
                .append("doc-wal", &[0.0, 1.0, 0.0, 0.0])
                .expect("append valid WAL entry");
        }
        let wal_path = crate::wal::wal_path_for(&path);
        let clean_len = fs::metadata(&wal_path).expect("stat wal").len();
        {
            use std::io::Write as _;
            let mut wal_file = fs::OpenOptions::new()
                .append(true)
                .open(&wal_path)
                .expect("open wal for corruption");
            wal_file
                .write_all(&[0xAB; 32])
                .expect("append corrupt trailer");
        }
        let corrupted_len = fs::metadata(&wal_path).expect("stat wal").len();
        assert_eq!(corrupted_len, clean_len + 32);

        let snapshot = tier_snapshot(&path);
        let trailer_observation = observe_tier(&path).expect("observe");
        assert!(
            matches!(trailer_observation, FsviTierObservation::V1(_)),
            "must observe as V1, got {trailer_observation:?}"
        );
        let FsviTierObservation::V1(observation) = trailer_observation else {
            return;
        };
        assert_eq!(
            observation.active_wal_records, 1,
            "the valid prefix still counts"
        );
        assert_eq!(
            fs::metadata(&wal_path).expect("re-stat wal").len(),
            corrupted_len,
            "read-only observation must NEVER truncate a corrupt trailer \
             (VectorIndex::open does)"
        );
        assert_eq!(tier_snapshot(&path), snapshot);
    }

    #[test]
    fn observe_tier_reports_upgrade_required_for_future_schema() {
        let dir = temp_index_dir("observe-upgrade");
        fs::create_dir_all(&dir).expect("create temp dir");
        let path = dir.join("future.idx");
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&crate::FSVI_MAGIC);
        bytes.extend_from_slice(&3_u16.to_le_bytes());
        bytes.extend_from_slice(&[0_u8; 16]);
        fs::write(&path, &bytes).expect("write future-schema fixture");
        let observation = observe_tier(&path).expect("observe future schema");
        assert!(
            matches!(
                observation,
                FsviTierObservation::UpgradeRequired(FsviUpgradeRequired {
                    found_version: 3,
                    supported_version: crate::FSVI_V2_VERSION,
                })
            ),
            "got {observation:?}"
        );
    }

    /// Write-side WAL hygiene: a builder rewrite of a tier removes the
    /// now-dead adjacent WAL sidecar so it can never resurrect foreign rows
    /// into the new generation (read-only classification deliberately leaves
    /// stale sidecars in place; the WRITE path owns their cleanup).
    #[test]
    fn builder_finish_removes_adjacent_wal_sidecars() {
        let dir = temp_index_dir("builder-wal-hygiene");
        fs::create_dir_all(&dir).expect("create temp dir");
        let fast_path = dir.join(VECTOR_INDEX_FAST_FILENAME);
        write_index_file(&fast_path, &[("old-doc", &[1.0, 0.0, 0.0, 0.0])])
            .expect("write prior generation");
        {
            let mut prior = VectorIndex::open(&fast_path).expect("open prior");
            prior
                .append("wal-resident", &[0.0, 1.0, 0.0, 0.0])
                .expect("append WAL resident");
        }
        let wal_path = crate::wal::wal_path_for(&fast_path);
        assert!(wal_path.exists(), "fixture WAL must exist before rebuild");

        let mut builder = TwoTierIndex::create(&dir, TwoTierConfig::default()).expect("builder");
        builder
            .add_fast_record("new-doc", &[0.0, 0.0, 1.0, 0.0])
            .expect("add rebuild row");
        let rebuilt = builder.finish().expect("finish rebuild");

        assert!(
            !wal_path.exists(),
            "the rewritten tier's dead WAL sidecar must be removed by the write path"
        );
        assert_eq!(rebuilt.doc_count(), 1);
        let ids: Vec<String> = rebuilt.iter_doc_ids().filter_map(Result::ok).collect();
        assert_eq!(ids, vec!["new-doc".to_owned()]);
        assert!(
            !ids.iter().any(|id| id == "wal-resident" || id == "old-doc"),
            "no row from the replaced generation may leak into the rebuild: {ids:?}"
        );
    }

    /// Directory entries under `dir` whose names carry the sibling staging
    /// marker (`.tmp.<pid>.<nanos>`), for asserting staged replacements
    /// never leak.
    fn staging_leftovers(dir: &Path) -> Vec<String> {
        let mut names: Vec<String> = fs::read_dir(dir)
            .expect("read dir")
            .filter_map(Result::ok)
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .filter(|name| name.contains(".tmp."))
            .collect();
        names.sort();
        names
    }

    /// r3 fault tests (ii) + (iv) — the crash-after-main-rename state under
    /// the OLD r2 ordering, and the generation-2 collision reopen
    /// (bd-9xuj C4-write r3; audits #8366/#8367).
    ///
    /// Constructs on disk exactly what a crash between r2's
    /// `writer.finish()` rename and its best-effort WAL removal left:
    /// a fresh generation-1 main REPLACED over the canonical name with the
    /// old generation's generation-2 WAL still adjacent. Pins, exactly:
    /// - the observer reports the sidecar PRESENT and its rows ACTIVE
    ///   (`next_generation(1) == 2` — byte-indistinguishable from
    ///   legitimate incremental appends), so `retains_content()` holds and
    ///   observation-driven admission seams fail closed on this state
    ///   instead of consuming it (the refresh-side refusal is pinned in
    ///   `frankensearch-fusion/src/refresh.rs`);
    /// - the plain v1 reopen REPLAYS the foreign row (the frozen
    ///   `VectorIndex::open` v1 contract; `lib.rs` is not editable in this
    ///   train) — this resurrection is precisely why the r3 protocol makes
    ///   the state unconstructable, and the two-tier open path now surfaces
    ///   the replay with a warning rather than silence;
    /// - `finish()` over ANY WAL-bearing directory exits with
    ///   {new main, no WAL}: `StagedTier::install` installs an authority-carrying
    ///   successor generation (bd-zhjv8) whose rename atomically invalidates
    ///   the destination's sidecar, so the hazard state {new main + ADOPTABLE
    ///   old WAL} is unreachable through `finish()` at every interruption
    ///   point.
    #[test]
    fn crash_after_rename_state_is_pinned_and_unconstructable_through_finish() {
        let dir = temp_index_dir("r3-crash-after-rename");
        fs::create_dir_all(&dir).expect("create temp dir");
        let fast_path = dir.join(VECTOR_INDEX_FAST_FILENAME);

        // Old generation: fresh legacy main (compaction generation 1) plus
        // one incremental append, which creates a generation-2 WAL sidecar.
        write_index_file(&fast_path, &[("old-doc", &[1.0, 0.0, 0.0, 0.0])])
            .expect("write old generation");
        {
            let mut old = VectorIndex::open(&fast_path).expect("open old generation");
            old.append("foreign-doc", &[0.0, 1.0, 0.0, 0.0])
                .expect("append WAL resident");
        }
        let wal_path = crate::wal::wal_path_for(&fast_path);
        let (entries, wal_gen, valid_len) =
            crate::wal::read_wal(&wal_path, 4, Quantization::F16).expect("read fixture WAL");
        assert_eq!(entries.len(), 1, "fixture WAL carries the foreign row");
        assert!(valid_len > 0);
        assert_eq!(
            wal_gen,
            crate::next_generation(1),
            "fixture WAL generation must be 2 = next(1): the exact collision"
        );

        // Simulate r2's crash point: a replacement generation-1 main is
        // renamed over the canonical name; the WAL removal never ran.
        let scratch = dir.join("replacement.scratch");
        write_index_file(&scratch, &[("new-doc", &[0.0, 0.0, 1.0, 0.0])])
            .expect("write replacement main");
        fs::rename(&scratch, &fast_path).expect("simulate crash after rename");
        assert!(wal_path.exists(), "crash state: gen-2 WAL still adjacent");

        // Pin (iv), observer half: the sidecar is REPORTED, its rows count
        // as ACTIVE against the fresh generation-1 main, and the state
        // therefore reads as content-retaining — the conservative signal
        // admission seams refuse on. Nothing is silently dropped and
        // nothing on disk is touched.
        let observation = observe_tier(&fast_path).expect("observe crash state");
        assert!(
            matches!(observation, FsviTierObservation::V1(_)),
            "crash state must observe as V1, got {observation:?}"
        );
        let FsviTierObservation::V1(observed) = observation else {
            return;
        };
        assert_eq!(observed.record_count, 1);
        assert_eq!(
            observed.active_wal_records, 1,
            "a generation-2 WAL is byte-indistinguishable from legitimate \
             incremental appends against a generation-1 main"
        );
        assert!(observed.wal_sidecar_present);
        assert!(observed.retains_content());
        assert!(wal_path.exists(), "observation never deletes the sidecar");

        // Pin (iv), reopen half: the plain v1 open REPLAYS the foreign row
        // (frozen `VectorIndex::open` contract). This is the resurrection
        // the r3 ordering exists to make unmanufacturable; the two-tier
        // reopen surfaces it via `warn_if_wal_rows_replayed` rather than
        // silence.
        {
            let reopened = VectorIndex::open(&fast_path).expect("v1 reopen of crash state");
            assert_eq!(reopened.record_count(), 1, "main slab rows");
            assert_eq!(
                reopened.wal_record_count(),
                1,
                "the foreign WAL row IS replayed by the frozen v1 open path"
            );
            let wal_ids: Vec<&str> = reopened.wal_records().map(|(id, _)| id).collect();
            assert_eq!(
                wal_ids,
                vec!["foreign-doc"],
                "the replayed resident row is exactly the foreign append"
            );
        }
        let two_tier = TwoTierIndex::open(&dir, TwoTierConfig::default()).expect("two-tier reopen");
        assert_eq!(
            two_tier.doc_count(),
            1,
            "the doc-id surface counts the main slab only"
        );
        let hits = two_tier
            .search_fast(&[0.0, 0.8, 0.6, 0.0], 4)
            .expect("search crash state");
        let hit_ids: Vec<&str> = hits.iter().map(|hit| hit.doc_id.as_str()).collect();
        assert_eq!(
            hit_ids,
            vec!["foreign-doc", "new-doc"],
            "pinned: the legacy crash state resurrects the foreign row \
             through the SEARCH surface on plain reopen — unreachable \
             through finish() after r3"
        );
        drop(two_tier);

        // Pin (ii): the NEW protocol cannot leave this state. A full
        // rebuild over the WAL-bearing directory publishes a successor
        // generation whose rename invalidates the sidecar, retires it after
        // the authority switch, and exits with {new main, no WAL}.
        let mut builder = TwoTierIndex::create(&dir, TwoTierConfig::default()).expect("builder");
        builder
            .add_fast_record("rebuilt-doc", &[0.5, 0.5, 0.0, 0.0])
            .expect("add rebuild row");
        let rebuilt = builder.finish().expect("rebuild over crash state");
        assert!(
            !wal_path.exists(),
            "finish() must never exit with a published main and a live WAL"
        );
        let ids: Vec<String> = rebuilt.iter_doc_ids().filter_map(Result::ok).collect();
        assert_eq!(ids, vec!["rebuilt-doc".to_owned()]);
        assert_eq!(
            staging_leftovers(&dir),
            Vec::<String>::new(),
            "no staged replacement survives a successful finish()"
        );
    }
}
