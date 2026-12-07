//! Index staleness detection and cache management.
//!
//! [`IndexCache`] wraps a [`TwoTierIndex`] and adds:
//! - Staleness detection via [`StalenessDetector`]
//! - Atomic index replacement for background rebuilds
//!
//! The [`StalenessDetector`] trait abstracts how staleness is determined.
//! The default implementation ([`SentinelFileDetector`]) compares a JSON
//! sentinel file against the current index state.

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock, RwLockReadGuard, RwLockWriteGuard};

use frankensearch_core::config::TwoTierConfig;
use frankensearch_core::{EmbeddingIdentityBundleV1, SearchError, SearchResult};
use serde::{Deserialize, Serialize};
use tracing::{debug, warn};

use frankensearch_index::{TwoTierIndex, TwoTierIndexPaths};

mod admitted_v2;
mod sentinel_io;
pub use admitted_v2::{NativeCachePolicy, NativeCacheTier};

/// Sentinel file name written alongside indices after a successful build.
pub const SENTINEL_FILENAME: &str = ".frankensearch_index_meta";

/// Current sentinel file format version.
pub const SENTINEL_VERSION: u32 = 1;

// ---------------------------------------------------------------------------
// Staleness report
// ---------------------------------------------------------------------------

/// Report describing the staleness state of an index.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndexStaleness {
    /// Whether the index is considered stale.
    pub is_stale: bool,
    /// Number of documents observed in the current index. The sentinel detector
    /// counts distinct live fast-tier IDs across the main file and resident WAL.
    pub index_record_count: usize,
    /// Expected number of source documents, if known.
    pub estimated_source_count: Option<usize>,
    /// Human-readable reason for staleness.
    pub reason: Option<String>,
}

impl IndexStaleness {
    /// Create a report indicating the index is fresh.
    #[must_use]
    pub const fn fresh(record_count: usize) -> Self {
        Self {
            is_stale: false,
            index_record_count: record_count,
            estimated_source_count: None,
            reason: None,
        }
    }

    /// Create a report indicating the index is stale.
    #[must_use]
    pub fn stale(record_count: usize, reason: impl Into<String>) -> Self {
        Self {
            is_stale: true,
            index_record_count: record_count,
            estimated_source_count: None,
            reason: Some(reason.into()),
        }
    }
}

// ---------------------------------------------------------------------------
// Sentinel file
// ---------------------------------------------------------------------------

/// JSON sentinel written after a successful index build.
///
/// This file is the source of truth for staleness detection: if it is missing
/// or its contents don't match the current state, the index is considered stale.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndexSentinel {
    /// Format version for forward compatibility.
    pub version: u32,
    /// ISO-8601 timestamp when the index was built.
    pub built_at: String,
    /// Number of documents indexed.
    pub source_count: usize,
    /// Optional hash of the source document list for change detection.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_hash: Option<String>,
    /// Embedder used for fast tier.
    pub fast_embedder: String,
    /// Embedder used for quality tier, if available.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub quality_embedder: Option<String>,
    /// Fast-tier vector dimensionality.
    pub fast_dimension: usize,
    /// Quality-tier vector dimensionality, if available.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub quality_dimension: Option<usize>,
}

impl IndexSentinel {
    /// Atomically replace the sentinel with a complete JSON file.
    ///
    /// The encoded sentinel is limited to 1 MiB. A uniquely created sibling is
    /// written and synced before rename; the parent directory is then synced
    /// on Unix. Concurrent readers retain either the old or new complete file.
    /// This does not replace the caller's generation-publication ownership.
    ///
    /// # Errors
    ///
    /// Returns `SearchError::Io` on I/O failure or an oversized sentinel.
    /// Failure before rename preserves the old sentinel. A directory-sync
    /// failure after rename is reported even though the new file may be visible.
    pub fn write_to(&self, dir: &Path) -> SearchResult<()> {
        let path = dir.join(SENTINEL_FILENAME);
        let json = serde_json::to_string_pretty(self).map_err(|e| SearchError::InvalidConfig {
            field: "sentinel".to_owned(),
            value: "<serialization>".to_owned(),
            reason: e.to_string(),
        })?;
        sentinel_io::write(dir, json.as_bytes())?;
        debug!(
            target: "frankensearch.cache",
            path = %path.display(),
            source_count = self.source_count,
            "wrote index sentinel"
        );
        Ok(())
    }

    /// Read a sentinel from a directory, if present, consuming at most 1 MiB
    /// plus one byte to detect an oversized file.
    ///
    /// Returns `None` only when opening the file reports that it does not exist.
    ///
    /// # Errors
    ///
    /// Returns `SearchError::Io` for I/O failures other than missing file,
    /// non-regular files or oversized input; `SearchError::InvalidConfig` for
    /// malformed JSON. Diagnostics do not echo sentinel field contents.
    pub fn read_from(dir: &Path) -> SearchResult<Option<Self>> {
        let Some(data) = sentinel_io::read(dir)? else {
            return Ok(None);
        };
        let sentinel: Self =
            serde_json::from_slice(&data).map_err(|e| SearchError::InvalidConfig {
                field: "sentinel".to_owned(),
                value: dir.join(SENTINEL_FILENAME).display().to_string(),
                reason: format!(
                    "malformed sentinel JSON ({:?} at line {}, column {})",
                    e.classify(),
                    e.line(),
                    e.column()
                ),
            })?;
        Ok(Some(sentinel))
    }
}

// ---------------------------------------------------------------------------
// Staleness detector trait
// ---------------------------------------------------------------------------

/// Determines whether the index at a given path is stale.
///
/// Default implementation: [`SentinelFileDetector`] uses the JSON sentinel file.
/// When the `storage` feature is enabled, a storage-backed implementation can
/// be substituted (queries the document database for more accurate detection).
pub trait StalenessDetector: Send + Sync {
    /// Full staleness check returning a detailed report.
    ///
    /// # Errors
    ///
    /// Returns `SearchError` if the check itself fails (e.g., I/O error reading sentinel).
    fn check(&self, index_dir: &Path, index: &TwoTierIndex) -> SearchResult<IndexStaleness>;

    /// Quick boolean check: is the index stale?
    ///
    /// # Errors
    ///
    /// Returns `SearchError` if the underlying check fails.
    fn is_stale(&self, index_dir: &Path, index: &TwoTierIndex) -> SearchResult<bool> {
        Ok(self.check(index_dir, index)?.is_stale)
    }
}

impl fmt::Debug for dyn StalenessDetector {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("dyn StalenessDetector").finish()
    }
}

/// File-based staleness detector using the JSON sentinel file.
///
/// Staleness is detected when:
/// 1. The sentinel file is missing (first run or deleted) or has an unsupported version
/// 2. The document count in the sentinel differs from the current index or caller expectation
/// 3. An expected source hash is provided but the sentinel hash is missing or different
/// 4. The recorded embedder, dimension, or presence of either tier differs from the index
///
/// Without an expected hash, corpus freshness is count-based. The tier checks
/// compare the model names and dimensions recorded in the v1 sentinel.
#[derive(Debug, Clone)]
pub struct SentinelFileDetector {
    /// Expected source document count, if known by the caller.
    expected_source_count: Option<usize>,
    /// Expected source hash, if known by the caller.
    expected_source_hash: Option<String>,
}

impl SentinelFileDetector {
    /// Create a detector with no expected counts (sentinel-only checks).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            expected_source_count: None,
            expected_source_hash: None,
        }
    }

    /// Set the expected source document count for count-mismatch detection.
    #[must_use]
    pub const fn with_expected_count(mut self, count: usize) -> Self {
        self.expected_source_count = Some(count);
        self
    }

    /// Require a matching source hash for freshness.
    ///
    /// A sentinel without a source hash is stale when this expectation is set,
    /// even when its document count matches. Hashes are compared as opaque
    /// strings; callers own the source fingerprint algorithm and revision.
    #[must_use]
    pub fn with_expected_hash(mut self, hash: impl Into<String>) -> Self {
        self.expected_source_hash = Some(hash.into());
        self
    }
}

impl Default for SentinelFileDetector {
    fn default() -> Self {
        Self::new()
    }
}

impl StalenessDetector for SentinelFileDetector {
    fn check(&self, index_dir: &Path, index: &TwoTierIndex) -> SearchResult<IndexStaleness> {
        let live_docs = index.live_doc_count()?;
        let Some(sentinel) = IndexSentinel::read_from(index_dir)? else {
            debug!(
                target: "frankensearch.cache",
                dir = %index_dir.display(),
                "sentinel file missing, index is stale"
            );
            return Ok(IndexStaleness::stale(
                live_docs,
                "sentinel file missing (first run or deleted)",
            ));
        };

        // Unknown schemas cannot establish freshness from familiar-looking fields.
        if sentinel.version != SENTINEL_VERSION {
            return Ok(IndexStaleness::stale(
                live_docs,
                format!("unsupported sentinel version: {}", sentinel.version),
            ));
        }

        // Check document count mismatch between sentinel and index
        if sentinel.source_count != live_docs {
            return Ok(IndexStaleness::stale(
                live_docs,
                format!(
                    "document count mismatch: sentinel has {}, index has {live_docs}",
                    sentinel.source_count
                ),
            ));
        }

        // Check expected source count from caller
        if let Some(expected) = self.expected_source_count
            && expected != live_docs
        {
            return Ok(IndexStaleness {
                is_stale: true,
                index_record_count: live_docs,
                estimated_source_count: Some(expected),
                reason: Some(format!(
                    "source count mismatch: expected {expected}, index has {live_docs}"
                )),
            });
        }

        // Absence is not a match. Do not echo opaque caller-controlled hashes
        // into diagnostics: they need not be short or free of private content.
        if let Some(expected_hash) = self.expected_source_hash.as_deref() {
            let reason = match sentinel.source_hash.as_deref() {
                None => Some("source hash missing from sentinel"),
                Some(actual) if actual != expected_hash => Some("source hash mismatch"),
                Some(_) => None,
            };
            if let Some(reason) = reason {
                return Ok(IndexStaleness::stale(live_docs, reason));
            }
        }

        if sentinel.fast_embedder != index.fast_embedder_id()
            || sentinel.fast_dimension != index.fast_dimension()
        {
            return Ok(IndexStaleness::stale(
                live_docs,
                "fast tier differs from sentinel",
            ));
        }
        if sentinel.quality_embedder.as_deref() != index.quality_embedder_id()
            || sentinel.quality_dimension != index.quality_dimension()
        {
            return Ok(IndexStaleness::stale(
                live_docs,
                "quality tier differs from sentinel",
            ));
        }

        Ok(IndexStaleness::fresh(live_docs))
    }
}

// ---------------------------------------------------------------------------
// Index cache
// ---------------------------------------------------------------------------

/// Retained constructor contract used for every cache reload.
#[derive(Clone, Debug)]
enum IndexOpenSpec {
    Directory(PathBuf),
    Explicit(TwoTierIndexPaths),
}

fn absolute_from(path: &Path, base: &Path) -> PathBuf {
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        base.join(path)
    }
}

impl IndexOpenSpec {
    fn open(&self, config: TwoTierConfig) -> SearchResult<TwoTierIndex> {
        match self {
            Self::Directory(dir) => TwoTierIndex::open(dir, config),
            Self::Explicit(paths) => TwoTierIndex::open_with_paths(paths, config),
        }
    }

    const fn explicit_paths(&self) -> Option<&TwoTierIndexPaths> {
        match self {
            Self::Directory(_) => None,
            Self::Explicit(paths) => Some(paths),
        }
    }
}

/// One publication unit: retained bytes and the recipe that can reopen them.
/// Keeping these under one lock prevents a reload from combining a predecessor
/// token with a successor's immutable artifact paths.
#[derive(Clone, Debug)]
struct CachedIndex {
    index: Arc<TwoTierIndex>,
    open_spec: IndexOpenSpec,
    native_reload: Option<NativeCachePolicy>,
}

/// Identity observations from the retained object, never a second path open.
/// Legacy labels can reject an obvious mismatch but cannot attest a space.
#[derive(Debug, Clone, Copy)]
struct TierCacheIdentity<'a> {
    tier: &'static str,
    retains_content: bool,
    dimension: Option<usize>,
    embedder: Option<&'a str>,
    revision: Option<&'a str>,
    declared_identity: Option<&'a EmbeddingIdentityBundleV1>,
    space: Option<&'a str>,
    attested: bool,
}

impl<'a> TierCacheIdentity<'a> {
    fn fast(index: &'a TwoTierIndex) -> Self {
        Self {
            tier: "fast",
            retains_content: index.fast_retains_content(),
            dimension: Some(index.fast_dimension()),
            embedder: Some(index.fast_embedder_id()),
            revision: Some(index.fast_embedder_revision()),
            declared_identity: index.fast_declared_identity(),
            space: index.fast_space_fingerprint_hex(),
            attested: index.fast_identity_is_attested(),
        }
    }

    fn quality(index: &'a TwoTierIndex) -> Self {
        Self {
            tier: "quality",
            retains_content: index.quality_retains_content().unwrap_or(false),
            dimension: index.quality_dimension(),
            embedder: index.quality_embedder_id(),
            revision: index.quality_embedder_revision(),
            declared_identity: index.quality_declared_identity(),
            space: index.quality_space_fingerprint_hex(),
            attested: index.quality_identity_is_attested(),
        }
    }

    fn validate_replacement(self, candidate: Self) -> SearchResult<()> {
        // A cache refresh keeps the caller's query providers. Even an
        // unidentified legacy tier must preserve the shape they can search;
        // adding a declared identity does not authorize dimensionality drift.
        if self.dimension != candidate.dimension {
            return Err(SearchError::InvalidConfig {
                field: "index_cache.replace".to_owned(),
                value: self.tier.to_owned(),
                reason: format!(
                    "replacement {} tier dimensionality differs from the retained index",
                    self.tier
                ),
            });
        }
        // A builder-declared v1 tier carries a complete producing contract.
        // Its space alone cannot detect a changed backend/protocol or output
        // representation. Refresh preserves the caller's query producers, so
        // keep every declared component, just as admitted v2 replacement does.
        if let Some(expected) = self.declared_identity
            && candidate.declared_identity != Some(expected)
        {
            return Err(SearchError::InvalidConfig {
                field: "index_cache.replace".to_owned(),
                value: self.tier.to_owned(),
                reason: format!(
                    "replacement {} tier changes or drops the retained complete declared embedding identity",
                    self.tier
                ),
            });
        }
        if let Some(expected) = self.space
            && candidate.space != Some(expected)
        {
            return Err(SearchError::InvalidConfig {
                field: "index_cache.replace".to_owned(),
                value: candidate.space.unwrap_or("<none>").to_owned(),
                reason: format!(
                    "replacement {} tier lives in a different embedding space than the retained index",
                    self.tier
                ),
            });
        }
        if self.attested && !candidate.attested {
            return Err(SearchError::InvalidConfig {
                field: "index_cache.replace".to_owned(),
                value: self.tier.to_owned(),
                reason: "replacement drops the identity attestation the retained index carries"
                    .to_owned(),
            });
        }
        // Only an empty legacy seed may acquire its first space identity. A
        // fingerprint on a replacement cannot establish which producer wrote
        // retained unidentified rows, including tombstones and active WAL rows.
        // Keep the query provider's model label even for the empty bootstrap.
        if self.space.is_none()
            && candidate.space.is_some()
            && (self.retains_content || self.embedder != candidate.embedder)
        {
            return Err(SearchError::InvalidConfig {
                field: "index_cache.replace".to_owned(),
                value: self.tier.to_owned(),
                reason: "initial identity declaration requires an empty retained tier and an unchanged model identifier; open a new cache for an explicitly migrated generation".to_owned(),
            });
        }
        // When neither object has a space fingerprint, compare BOTH labels on
        // BOTH tiers. Equal labels reject obvious drift but never attest space.
        if self.space.is_none()
            && candidate.space.is_none()
            && (self.embedder != candidate.embedder || self.revision != candidate.revision)
        {
            return Err(SearchError::InvalidConfig {
                field: "index_cache.replace".to_owned(),
                value: self.tier.to_owned(),
                reason: format!(
                    "replacement {} model identifier or revision differs from the retained legacy tier and no space fingerprint is available",
                    self.tier
                ),
            });
        }
        Ok(())
    }
}

/// Cached, atomically-replaceable wrapper around [`TwoTierIndex`].
///
/// Uses [`Arc`] + [`RwLock`] for snapshot reads and atomic replacement.
/// Readers hold an `Arc` clone while a refresh prepares its replacement.
///
/// # Usage pattern
///
/// ```rust,ignore
/// let cache = IndexCache::open(dir, config, detector)?;
///
/// // Read path (cheap snapshot acquisition):
/// let index = cache.current();
/// let hits = index.search_fast(&query, 10)?;
///
/// // Check staleness:
/// if cache.is_stale()? {
///     // Rebuild and conditionally replace the snapshot we started from:
///     let new_index = TwoTierIndex::open(&dir, config)?;
///     let installed = cache.replace_if_current(&index, new_index)?;
/// }
/// ```
#[derive(Debug)]
pub struct IndexCache {
    /// Current index and its reopen recipe behind one atomic swap.
    inner: RwLock<CachedIndex>,
    /// Staleness detection strategy.
    detector: Box<dyn StalenessDetector>,
    /// Directory containing the cache sentinel and other staleness state.
    state_dir: PathBuf,
    /// Configuration for opening replacement indices.
    config: TwoTierConfig,
}

impl IndexCache {
    /// Open an index cache from a directory.
    ///
    /// Eagerly loads the `TwoTierIndex` and associates it with the given
    /// staleness detector.
    ///
    /// # Errors
    ///
    /// Returns errors from `TwoTierIndex::open`.
    pub fn open(
        dir: &Path,
        config: TwoTierConfig,
        detector: Box<dyn StalenessDetector>,
    ) -> SearchResult<Self> {
        let current_dir = std::env::current_dir()?;
        let state_dir = absolute_from(dir, &current_dir);
        let open_spec = IndexOpenSpec::Directory(state_dir.clone());
        let index = open_spec.open(config.clone())?;
        debug!(
            target: "frankensearch.cache",
            state_dir = %state_dir.display(),
            doc_count = index.doc_count(),
            "index cache opened"
        );
        Ok(Self {
            inner: RwLock::new(CachedIndex {
                index: Arc::new(index),
                open_spec,
                native_reload: None,
            }),
            detector,
            state_dir,
            config,
        })
    }

    /// Open an index cache from explicit consumer-owned artifact paths.
    ///
    /// `state_dir` remains the home for the cache sentinel and other staleness
    /// metadata; index artifacts may use any paths accepted by
    /// [`TwoTierIndex::open_with_paths`]. The explicit path contract is retained
    /// and reused by every subsequent [`reload`](Self::reload). Relative
    /// artifact and state paths are frozen against the current directory at
    /// construction, so later process-directory changes cannot retarget a
    /// reload.
    ///
    /// # Errors
    ///
    /// Returns errors from [`TwoTierIndex::open_with_paths`].
    pub fn open_with_paths(
        paths: TwoTierIndexPaths,
        state_dir: &Path,
        config: TwoTierConfig,
        detector: Box<dyn StalenessDetector>,
    ) -> SearchResult<Self> {
        let current_dir = std::env::current_dir()?;
        let paths = paths.into_absolute_from(&current_dir)?;
        let state_dir = absolute_from(state_dir, &current_dir);
        let open_spec = IndexOpenSpec::Explicit(paths);
        let index = open_spec.open(config.clone())?;
        debug!(
            target: "frankensearch.cache",
            state_dir = %state_dir.display(),
            fast_index = %index.fast_index_path().display(),
            quality_index = ?index.quality_index_path(),
            doc_count = index.doc_count(),
            "index cache opened from explicit paths"
        );
        Ok(Self {
            inner: RwLock::new(CachedIndex {
                index: Arc::new(index),
                open_spec,
                native_reload: None,
            }),
            detector,
            state_dir,
            config,
        })
    }

    fn read_index(&self) -> RwLockReadGuard<'_, CachedIndex> {
        self.inner.read().unwrap_or_else(|poisoned| {
            warn!("index cache rwlock poisoned on read; using recovered state");
            poisoned.into_inner()
        })
    }

    fn write_index(&self) -> RwLockWriteGuard<'_, CachedIndex> {
        self.inner.write().unwrap_or_else(|poisoned| {
            warn!("index cache rwlock poisoned on write; using recovered state");
            poisoned.into_inner()
        })
    }

    fn snapshot_if_current(&self, expected: &Arc<TwoTierIndex>) -> Option<CachedIndex> {
        let current = self.read_index();
        Arc::ptr_eq(&current.index, expected).then(|| current.clone())
    }

    /// Get a snapshot of the current index.
    ///
    /// Returns an `Arc<TwoTierIndex>` that remains valid even if the cache
    /// is refreshed concurrently. Readers holding this reference will continue
    /// to use the old index until they drop it. The same snapshot is an
    /// optimistic replacement token for [`Self::replace_if_current`].
    #[must_use]
    pub fn current(&self) -> Arc<TwoTierIndex> {
        Arc::clone(&self.read_index().index)
    }

    /// Atomically replace the cached index with a new one.
    ///
    /// Existing readers holding `Arc<TwoTierIndex>` from [`current()`](Self::current)
    /// are unaffected. When an empty directory-opened legacy index acquires
    /// its first admitted v2 generation, the cache pins the actual tier paths
    /// for subsequent identity-bound reloads. Use [`Self::replace_if_current`] for a rebuild
    /// derived from an earlier snapshot: this unconditional operation does not
    /// establish which concurrent legacy rebuild is newer.
    ///
    /// # Errors
    ///
    /// Rejects changes to retained artifact paths, tier topology, embedding
    /// spaces, per-tier dimensions, or identity attestation with
    /// [`SearchError::InvalidConfig`].
    /// Builder-declared tiers must preserve their complete producing identity,
    /// including producer, input and storage contracts, not only their space.
    /// When both versions of a tier lack a space fingerprint, their model
    /// identifiers and revisions must match, including for the quality tier.
    /// These legacy checks reject obvious drift; they do not attest the old
    /// vectors. An initial identity declaration is allowed only for an empty
    /// retained tier with the same model identifier; main-file tombstones and
    /// active WAL records prevent treating a legacy tier as an empty seed.
    /// Rejection preserves the installed index and in-flight reader snapshots.
    /// Native caches require a cache-owned reload; an arbitrary prebuilt index
    /// does not establish that the retained graph recipe was followed.
    pub fn replace(&self, new_index: TwoTierIndex) -> SearchResult<()> {
        self.replace_inner(None, new_index).map(|_| ())
    }

    /// Replace the index only if `expected` is still the installed snapshot.
    ///
    /// Capture `expected` with [`Self::current`] before preparing a candidate.
    /// The pointer comparison, contract validation and swap share one write
    /// lock. Holding the `Arc` prevents allocation reuse from creating an ABA
    /// match. A lost race returns `Ok(false)` without installing or validating
    /// the obsolete candidate; its files are not changed or deleted.
    ///
    /// This is an in-process cache fence, not durable generation-publication
    /// authority. Readers of the superseded snapshot remain valid.
    ///
    /// # Errors
    ///
    /// Returns path-resolution errors and, when `expected` is current, the
    /// validation errors of [`Self::replace`]. Every error leaves the installed
    /// snapshot unchanged.
    pub fn replace_if_current(
        &self,
        expected: &Arc<TwoTierIndex>,
        new_index: TwoTierIndex,
    ) -> SearchResult<bool> {
        self.replace_inner(Some(expected), new_index)
    }

    fn replace_inner(
        &self,
        expected: Option<&Arc<TwoTierIndex>>,
        new_index: TwoTierIndex,
    ) -> SearchResult<bool> {
        let current_dir = std::env::current_dir()?;
        let new_count = new_index.doc_count();
        let candidate = Arc::new(new_index);
        let retired = {
            let mut guard = self.write_index();
            if expected.is_some_and(|snapshot| !Arc::ptr_eq(&guard.index, snapshot)) {
                return Ok(false);
            }
            if guard.native_reload.is_some() {
                return Err(SearchError::InvalidConfig {
                    field: "index_cache.replace".to_owned(),
                    value: "native-policy".to_owned(),
                    reason: "native caches require reload or reload_admitted_v2_if_current; prebuilt replacement cannot attest the retained graph recipe".to_owned(),
                });
            }
            Self::validate_replacement(&guard.index, &candidate, &current_dir)?;
            if guard.index.fast_admitted_binding().is_none()
                && candidate.fast_admitted_binding().is_some()
            {
                let mut paths = TwoTierIndexPaths::new(candidate.fast_index_path());
                if let Some(quality) = candidate.quality_index_path() {
                    paths = paths.with_quality_index(quality);
                }
                match &guard.open_spec {
                    // V2 cannot be reopened by v1 directory discovery.
                    IndexOpenSpec::Directory(_) => guard.open_spec = IndexOpenSpec::Explicit(paths),
                    IndexOpenSpec::Explicit(old) if old == &paths => {}
                    IndexOpenSpec::Explicit(_) => {
                        return Err(SearchError::InvalidConfig {
                            field: "index_cache.replace".to_owned(),
                            value: "admitted-v2".to_owned(),
                            reason: "the retained explicit layout cannot reopen this exact v2 generation"
                                .to_owned(),
                        });
                    }
                }
            }
            std::mem::replace(&mut guard.index, candidate)
        };
        debug!(
            target: "frankensearch.cache",
            state_dir = %self.state_dir.display(),
            old_count = retired.doc_count(),
            new_count,
            "replaced cached index"
        );
        // Dropping a large retired index must not hold the publication lock.
        drop(retired);
        Ok(true)
    }

    fn validate_replacement(
        current: &TwoTierIndex,
        candidate: &TwoTierIndex,
        current_dir: &Path,
    ) -> SearchResult<()> {
        let reject = |value: String, reason: &str| SearchError::InvalidConfig {
            field: "index_cache.replace".to_owned(),
            value,
            reason: reason.to_owned(),
        };

        let current_fast = absolute_from(current.fast_index_path(), current_dir);
        let candidate_fast = absolute_from(candidate.fast_index_path(), current_dir);
        if current_fast != candidate_fast {
            return Err(reject(
                candidate_fast.display().to_string(),
                "replacement fast index path differs from the retained cache path",
            ));
        }
        let current_quality = current
            .quality_index_path()
            .map(|path| absolute_from(path, current_dir));
        let candidate_quality = candidate
            .quality_index_path()
            .map(|path| absolute_from(path, current_dir));
        if current_quality != candidate_quality {
            return Err(reject(
                candidate_quality.map_or_else(|| "<none>".to_owned(), |p| p.display().to_string()),
                "replacement quality tier topology or path differs from the retained cache",
            ));
        }

        admitted_v2::validate_replacement(current, candidate)?;
        TierCacheIdentity::fast(current)
            .validate_replacement(TierCacheIdentity::fast(candidate))?;
        TierCacheIdentity::quality(current)
            .validate_replacement(TierCacheIdentity::quality(candidate))?;
        Ok(())
    }

    /// Reload the index from disk and conditionally replace the cached version.
    ///
    /// Disk I/O occurs outside the cache lock. The snapshot is captured before
    /// opening the candidate, so a slow reload cannot overwrite a replacement
    /// installed while that I/O was in progress. For admitted v2 tiers, this
    /// reuses the installed bindings and refuses newly discovered generations;
    /// use [`Self::reload_admitted_v2_if_current`] with trusted successor bindings.
    /// Native caches also reload every configured graph and its receipt with
    /// the original parameters/seed. Missing or corrupt graphs never rebuild
    /// themselves or silently switch the installed snapshot to exact retrieval.
    ///
    /// # Errors
    ///
    /// Returns constructor or replacement-validation errors. A concurrent
    /// replacement returns [`SearchError::InvalidConfig`] with field
    /// `index_cache.reload` and value `superseded`; retry against the current
    /// snapshot. No failure changes the installed cache entry.
    pub fn reload(&self) -> SearchResult<()> {
        self.reload_with(|current| self.open_for_reload(current))
    }

    fn reload_with(
        &self,
        load: impl FnOnce(&CachedIndex) -> SearchResult<TwoTierIndex>,
    ) -> SearchResult<()> {
        let snapshot = self.read_index().clone();
        let candidate = load(&snapshot)?;
        let installed = if snapshot.native_reload.is_some() {
            self.install_loaded_native(None, &snapshot.index, candidate)?
        } else {
            self.replace_if_current(&snapshot.index, candidate)?
        };
        if !installed {
            return Err(SearchError::InvalidConfig {
                field: "index_cache.reload".to_owned(),
                value: "superseded".to_owned(),
                reason: "the cached snapshot changed while its replacement was loading; retry against the current snapshot"
                    .to_owned(),
            });
        }
        Ok(())
    }

    /// Check whether the current index is stale.
    ///
    /// # Errors
    ///
    /// Returns errors from the staleness detector.
    pub fn check_staleness(&self) -> SearchResult<IndexStaleness> {
        let index = self.current();
        self.detector.check(&self.state_dir, &index)
    }

    /// Quick boolean staleness check.
    ///
    /// # Errors
    ///
    /// Returns errors from the staleness detector.
    pub fn is_stale(&self) -> SearchResult<bool> {
        let index = self.current();
        self.detector.is_stale(&self.state_dir, &index)
    }

    /// Directory containing the cache sentinel and other staleness state.
    #[must_use]
    pub fn dir(&self) -> &Path {
        &self.state_dir
    }

    /// Snapshot of the explicit artifact paths retained for reloads, if configured.
    /// A concurrent explicit relocation may publish a newer recipe afterwards.
    #[must_use]
    pub fn index_paths(&self) -> Option<TwoTierIndexPaths> {
        self.read_index().open_spec.explicit_paths().cloned()
    }

    /// Reference to the current configuration.
    #[must_use]
    pub const fn config(&self) -> &TwoTierConfig {
        &self.config
    }
}

#[cfg(test)]
mod tests {
    use frankensearch_index::{
        Quantization, TwoTierIndex, TwoTierIndexPaths, VECTOR_INDEX_FAST_FILENAME,
        VECTOR_INDEX_QUALITY_FILENAME, VectorIndex,
    };

    use super::*;

    /// A uniquely named temporary directory, removed with its contents when
    /// the guard drops — at the end of the test, panics included. Derefs to
    /// [`Path`] so tests keep writing `&dir` and `dir.join(..)`.
    struct TempTestDir(tempfile::TempDir);

    impl TempTestDir {
        fn path(&self) -> &Path {
            self.0.path()
        }
    }

    impl std::ops::Deref for TempTestDir {
        type Target = Path;

        fn deref(&self) -> &Path {
            self.path()
        }
    }

    fn temp_dir(name: &str) -> TempTestDir {
        TempTestDir(
            tempfile::Builder::new()
                .prefix(&format!("frankensearch-cache-{name}-"))
                .tempdir()
                .expect("create temp dir"),
        )
    }

    fn write_fast_index(dir: &Path, records: &[(&str, Vec<f32>)]) {
        let path = dir.join(VECTOR_INDEX_FAST_FILENAME);
        write_index(&path, records);
    }

    fn write_index(path: &Path, records: &[(&str, Vec<f32>)]) {
        let dim = records.first().map_or(4, |(_, v)| v.len());
        let mut writer =
            VectorIndex::create_with_revision(path, "potion-128M", "v1", dim, Quantization::F16)
                .expect("writer");
        for (doc_id, vec) in records {
            writer.write_record(doc_id, vec).expect("write");
        }
        writer.finish().expect("finish");
    }

    fn sample_records() -> Vec<(&'static str, Vec<f32>)> {
        vec![
            ("doc-a", vec![1.0, 0.0, 0.0, 0.0]),
            ("doc-b", vec![0.8, 0.6, 0.0, 0.0]),
            ("doc-c", vec![0.0, 0.0, 1.0, 0.0]),
        ]
    }

    fn sample_sentinel(count: usize) -> IndexSentinel {
        IndexSentinel {
            version: SENTINEL_VERSION,
            built_at: "2026-01-15T10:30:00Z".to_owned(),
            source_count: count,
            source_hash: None,
            fast_embedder: "potion-128M".to_owned(),
            quality_embedder: None,
            fast_dimension: 4,
            quality_dimension: None,
        }
    }

    // ── Sentinel tests ──────────────────────────────────────────────

    #[test]
    fn sentinel_write_read_roundtrip() {
        let dir = temp_dir("sentinel-roundtrip");
        let sentinel = IndexSentinel {
            quality_embedder: Some("MiniLM-L6-v2".to_owned()),
            quality_dimension: Some(8),
            ..sample_sentinel(100)
        };
        sentinel.write_to(&dir).expect("write");
        let read = IndexSentinel::read_from(&dir)
            .expect("read")
            .expect("sentinel should exist");
        assert_eq!(read.source_count, 100);
        assert_eq!(read.fast_embedder, "potion-128M");
        assert_eq!(read.quality_embedder.as_deref(), Some("MiniLM-L6-v2"));
        assert_eq!(read.version, SENTINEL_VERSION);
    }

    #[test]
    fn sentinel_missing_returns_none() {
        let dir = temp_dir("sentinel-missing");
        let result = IndexSentinel::read_from(&dir).expect("no io error");
        assert!(result.is_none());
    }

    #[test]
    fn sentinel_malformed_returns_error() {
        let dir = temp_dir("sentinel-malformed");
        std::fs::write(dir.join(SENTINEL_FILENAME), "not json at all").expect("write");
        let err = IndexSentinel::read_from(&dir).expect_err("should fail");
        assert!(matches!(err, SearchError::InvalidConfig { .. }));
    }

    #[test]
    fn sentinel_with_source_hash() {
        let dir = temp_dir("sentinel-hash");
        let sentinel = IndexSentinel {
            source_hash: Some("sha256:abc123".to_owned()),
            ..sample_sentinel(50)
        };
        sentinel.write_to(&dir).expect("write");
        let read = IndexSentinel::read_from(&dir)
            .expect("read")
            .expect("exists");
        assert_eq!(read.source_hash.as_deref(), Some("sha256:abc123"));
    }

    // ── StalenessDetector tests ─────────────────────────────────────

    #[test]
    fn sentinel_detector_missing_sentinel_is_stale() {
        let dir = temp_dir("stale-missing");
        write_fast_index(&dir, &sample_records());

        let index = TwoTierIndex::open(&dir, TwoTierConfig::default()).expect("open");
        let detector = SentinelFileDetector::new();
        let report = detector.check(&dir, &index).expect("check");
        assert!(report.is_stale);
        assert!(
            report
                .reason
                .as_deref()
                .unwrap()
                .contains("sentinel file missing")
        );
    }

    #[test]
    fn sentinel_detector_matching_sentinel_is_fresh() {
        let dir = temp_dir("stale-fresh");
        write_fast_index(&dir, &sample_records());
        sample_sentinel(3).write_to(&dir).expect("write sentinel");

        let index = TwoTierIndex::open(&dir, TwoTierConfig::default()).expect("open");
        let detector = SentinelFileDetector::new();
        let report = detector.check(&dir, &index).expect("check");
        assert!(!report.is_stale);
        assert!(report.reason.is_none());
    }

    #[test]
    fn sentinel_tier_drift_is_stale_even_with_matching_count_and_hash() {
        let dir = temp_dir("stale-tier-contract");
        write_fast_index(&dir, &sample_records());
        let detector = SentinelFileDetector::new().with_expected_hash("same-corpus");
        let mut expected = IndexSentinel {
            source_hash: Some("same-corpus".to_owned()),
            ..sample_sentinel(3)
        };
        for has_quality in [false, true] {
            if has_quality {
                write_index(&dir.join(VECTOR_INDEX_QUALITY_FILENAME), &sample_records());
                expected.quality_embedder = Some("potion-128M".to_owned());
                expected.quality_dimension = Some(4);
            }
            let index = TwoTierIndex::open(&dir, TwoTierConfig::default()).expect("open");
            expected.write_to(&dir).unwrap();
            assert!(!detector.is_stale(&dir, &index).unwrap());
            for (sentinel, reason) in [
                (
                    IndexSentinel {
                        fast_embedder: "other".into(),
                        ..expected.clone()
                    },
                    "fast tier differs from sentinel",
                ),
                (
                    IndexSentinel {
                        fast_dimension: 128,
                        ..expected.clone()
                    },
                    "fast tier differs from sentinel",
                ),
                (
                    IndexSentinel {
                        quality_embedder: Some("other".into()),
                        ..expected.clone()
                    },
                    "quality tier differs from sentinel",
                ),
                (
                    IndexSentinel {
                        quality_dimension: Some(384),
                        ..expected.clone()
                    },
                    "quality tier differs from sentinel",
                ),
                (
                    IndexSentinel {
                        quality_embedder: if has_quality {
                            None
                        } else {
                            Some("potion-128M".into())
                        },
                        quality_dimension: if has_quality { None } else { Some(4) },
                        ..expected.clone()
                    },
                    "quality tier differs from sentinel",
                ),
            ] {
                sentinel.write_to(&dir).unwrap();
                let report = detector.check(&dir, &index).unwrap();
                assert!(report.is_stale);
                assert_eq!(report.reason.as_deref(), Some(reason));
            }
        }
    }

    #[test]
    fn sentinel_detector_count_mismatch_is_stale() {
        let dir = temp_dir("stale-count");
        write_fast_index(&dir, &sample_records());
        // Sentinel says 10 docs, but index has 3
        sample_sentinel(10).write_to(&dir).expect("write sentinel");

        let index = TwoTierIndex::open(&dir, TwoTierConfig::default()).expect("open");
        let detector = SentinelFileDetector::new();
        let report = detector.check(&dir, &index).expect("check");
        assert!(report.is_stale);
        assert!(
            report
                .reason
                .as_deref()
                .unwrap()
                .contains("document count mismatch")
        );
    }

    #[test]
    fn sentinel_detector_expected_count_mismatch() {
        let dir = temp_dir("stale-expected-count");
        write_fast_index(&dir, &sample_records());
        sample_sentinel(3).write_to(&dir).expect("write sentinel");

        let index = TwoTierIndex::open(&dir, TwoTierConfig::default()).expect("open");
        let detector = SentinelFileDetector::new().with_expected_count(100);
        let report = detector.check(&dir, &index).expect("check");
        assert!(report.is_stale);
        assert_eq!(report.estimated_source_count, Some(100));
    }

    #[test]
    fn sentinel_detector_expected_hash_mismatch() {
        let dir = temp_dir("stale-hash-mismatch");
        write_fast_index(&dir, &sample_records());
        let sentinel = IndexSentinel {
            source_hash: Some("sha256:old_hash".to_owned()),
            ..sample_sentinel(3)
        };
        sentinel.write_to(&dir).expect("write sentinel");

        let index = TwoTierIndex::open(&dir, TwoTierConfig::default()).expect("open");
        let detector = SentinelFileDetector::new().with_expected_hash("sha256:new_hash");
        let report = detector.check(&dir, &index).expect("check");
        assert!(report.is_stale);
        assert!(
            report
                .reason
                .as_deref()
                .unwrap()
                .contains("source hash mismatch")
        );
    }

    #[test]
    fn sentinel_detector_expected_hash_matches() {
        let dir = temp_dir("stale-hash-ok");
        write_fast_index(&dir, &sample_records());
        let sentinel = IndexSentinel {
            source_hash: Some("sha256:same_hash".to_owned()),
            ..sample_sentinel(3)
        };
        sentinel.write_to(&dir).expect("write sentinel");

        let index = TwoTierIndex::open(&dir, TwoTierConfig::default()).expect("open");
        let detector = SentinelFileDetector::new().with_expected_hash("sha256:same_hash");
        let report = detector.check(&dir, &index).expect("check");
        assert!(!report.is_stale);
    }

    #[test]
    fn is_stale_shorthand() {
        let dir = temp_dir("is-stale");
        write_fast_index(&dir, &sample_records());

        let index = TwoTierIndex::open(&dir, TwoTierConfig::default()).expect("open");
        let detector = SentinelFileDetector::new();
        // No sentinel = stale
        assert!(detector.is_stale(&dir, &index).expect("check"));
    }

    // ── IndexStaleness constructors ─────────────────────────────────

    #[test]
    fn staleness_fresh_constructor() {
        let report = IndexStaleness::fresh(42);
        assert!(!report.is_stale);
        assert_eq!(report.index_record_count, 42);
        assert!(report.reason.is_none());
    }

    #[test]
    fn staleness_stale_constructor() {
        let report = IndexStaleness::stale(7, "test reason");
        assert!(report.is_stale);
        assert_eq!(report.index_record_count, 7);
        assert_eq!(report.reason.as_deref(), Some("test reason"));
    }

    // ── IndexCache tests ────────────────────────────────────────────

    #[test]
    fn cache_open_and_current() {
        let dir = temp_dir("cache-open");
        write_fast_index(&dir, &sample_records());

        let cache = IndexCache::open(
            &dir,
            TwoTierConfig::default(),
            Box::new(SentinelFileDetector::new()),
        )
        .expect("open cache");

        let index = cache.current();
        assert_eq!(index.doc_count(), 3);
        assert_eq!(index.fast_dimension(), 4);
        assert_eq!(index.quality_dimension(), None);
    }

    #[test]
    fn cache_replace_atomic() {
        let dir = temp_dir("cache-replace");
        write_fast_index(&dir, &sample_records());

        let cache = IndexCache::open(
            &dir,
            TwoTierConfig::default(),
            Box::new(SentinelFileDetector::new()),
        )
        .expect("open cache");

        // Grab reference to old index
        let old = cache.current();
        assert_eq!(old.doc_count(), 3);

        // Write a new index with more records
        write_fast_index(
            &dir,
            &[
                ("doc-1", vec![1.0, 0.0, 0.0, 0.0]),
                ("doc-2", vec![0.0, 1.0, 0.0, 0.0]),
                ("doc-3", vec![0.0, 0.0, 1.0, 0.0]),
                ("doc-4", vec![0.0, 0.0, 0.0, 1.0]),
                ("doc-5", vec![0.5, 0.5, 0.0, 0.0]),
            ],
        );

        // Replace with reloaded index
        let new_index = TwoTierIndex::open(&dir, TwoTierConfig::default()).expect("reopen");
        cache
            .replace(new_index)
            .expect("same-path replacement is admitted");

        // Old reference still works with old count
        assert_eq!(old.doc_count(), 3);
        // New reference has updated count
        let fresh = cache.current();
        assert_eq!(fresh.doc_count(), 5);
    }

    #[test]
    fn cache_recovers_from_poisoned_rwlock() {
        let dir = temp_dir("cache-poisoned-rwlock");
        write_fast_index(&dir, &sample_records());

        let cache = std::sync::Arc::new(
            IndexCache::open(
                &dir,
                TwoTierConfig::default(),
                Box::new(SentinelFileDetector::new()),
            )
            .expect("open cache"),
        );

        let poison_target = std::sync::Arc::clone(&cache);
        let poisoner = std::thread::spawn(move || {
            let _guard = poison_target
                .inner
                .write()
                .expect("cache lock should be available for poisoning test");
            panic!("intentional poison");
        });
        assert!(poisoner.join().is_err(), "poisoning thread should panic");

        // Public API should recover and remain usable.
        assert_eq!(cache.current().doc_count(), 3);

        write_fast_index(
            &dir,
            &[
                ("doc-x", vec![1.0, 0.0, 0.0, 0.0]),
                ("doc-y", vec![0.0, 1.0, 0.0, 0.0]),
            ],
        );
        let replacement = TwoTierIndex::open(&dir, TwoTierConfig::default()).expect("reopen");
        cache
            .replace(replacement)
            .expect("same-path replacement is admitted");
        assert_eq!(cache.current().doc_count(), 2);
    }

    fn is_replace_rejection(error: &SearchError) -> bool {
        matches!(error, SearchError::InvalidConfig { field, .. } if field == "index_cache.replace")
    }

    #[test]
    fn replace_rejects_an_index_from_another_directory_and_keeps_the_old_one() {
        let dir = temp_dir("cache-replace-foreign");
        write_fast_index(&dir, &sample_records());
        let cache = IndexCache::open(
            &dir,
            TwoTierConfig::default(),
            Box::new(SentinelFileDetector::new()),
        )
        .expect("open cache");
        let retained = cache.current();

        let other = temp_dir("cache-replace-foreign-other");
        write_fast_index(
            &other,
            &[
                ("x", vec![1.0, 0.0, 0.0, 0.0]),
                ("y", vec![0.0, 1.0, 0.0, 0.0]),
            ],
        );
        let foreign = TwoTierIndex::open(&other, TwoTierConfig::default()).expect("open other");
        let error = cache
            .replace(foreign)
            .expect_err("an index at another path must be rejected");
        assert!(is_replace_rejection(&error), "{error:?}");
        // Prior snapshot retained; readers unaffected.
        assert!(std::sync::Arc::ptr_eq(&retained, &cache.current()));
        assert_eq!(cache.current().doc_count(), 3);
    }

    #[test]
    fn replace_rejects_same_name_new_embedder_revision() {
        let dir = temp_dir("cache-replace-revision");
        write_fast_index(&dir, &sample_records());
        let cache = IndexCache::open(
            &dir,
            TwoTierConfig::default(),
            Box::new(SentinelFileDetector::new()),
        )
        .expect("open cache");

        // Same embedder name and path, new weights/revision: the classic
        // silent-poisoning case. Rewrite the artifact in place with "v2".
        let path = dir.join(VECTOR_INDEX_FAST_FILENAME);
        std::fs::remove_file(&path).expect("retire the v1 fixture artifact");
        let mut writer =
            VectorIndex::create_with_revision(&path, "potion-128M", "v2", 4, Quantization::F16)
                .expect("writer");
        for (doc_id, vec) in sample_records() {
            writer.write_record(doc_id, &vec).expect("write");
        }
        writer.finish().expect("finish");

        let rebuilt = TwoTierIndex::open(&dir, TwoTierConfig::default()).expect("reopen v2");
        assert_eq!(rebuilt.fast_embedder_revision(), "v2");
        let error = cache
            .replace(rebuilt)
            .expect_err("a changed revision under the same name must be rejected");
        assert!(is_replace_rejection(&error), "{error:?}");
        assert_eq!(cache.current().fast_embedder_revision(), "v1");
        // reload() goes through the same gate.
        let error = cache
            .reload()
            .expect_err("reload of a revision-changed artifact is rejected too");
        assert!(is_replace_rejection(&error), "{error:?}");
        assert_eq!(cache.current().fast_embedder_revision(), "v1");
    }

    #[test]
    fn replace_rejects_a_tier_topology_change() {
        let dir = temp_dir("cache-replace-topology");
        write_fast_index(&dir, &sample_records());
        let cache = IndexCache::open(
            &dir,
            TwoTierConfig::default(),
            Box::new(SentinelFileDetector::new()),
        )
        .expect("open cache");
        assert!(cache.current().quality_index_path().is_none());

        // A quality tier appears next to the fast tier: a different topology
        // than the cache was opened with. The cache must be reopened for that,
        // never silently widened by a replacement.
        write_index(
            &dir.join(VECTOR_INDEX_QUALITY_FILENAME),
            &[
                ("doc-a", vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
                ("doc-b", vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0]),
                ("doc-c", vec![0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
            ],
        );
        let widened = TwoTierIndex::open(&dir, TwoTierConfig::default()).expect("reopen");
        assert!(widened.quality_index_path().is_some());
        let error = cache
            .replace(widened)
            .expect_err("a topology change must be rejected");
        assert!(is_replace_rejection(&error), "{error:?}");
        assert!(cache.current().quality_index_path().is_none());
    }

    #[test]
    fn cache_reload() {
        let dir = temp_dir("cache-reload");
        write_fast_index(&dir, &sample_records());

        let cache = IndexCache::open(
            &dir,
            TwoTierConfig::default(),
            Box::new(SentinelFileDetector::new()),
        )
        .expect("open cache");

        assert_eq!(cache.current().doc_count(), 3);

        // Write a new fast index with 2 records
        write_fast_index(
            &dir,
            &[
                ("doc-x", vec![1.0, 0.0, 0.0, 0.0]),
                ("doc-y", vec![0.0, 1.0, 0.0, 0.0]),
            ],
        );

        cache.reload().expect("reload");
        assert_eq!(cache.current().doc_count(), 2);
    }

    #[test]
    fn cache_explicit_paths_survive_update_and_reload() {
        let state_dir = temp_dir("cache-explicit-reload");
        let fast_path = state_dir.join("index-potion-4.fsvi");
        write_index(&fast_path, &sample_records());
        let paths = TwoTierIndexPaths::new(&fast_path);
        let cache = IndexCache::open_with_paths(
            paths.clone(),
            &state_dir,
            TwoTierConfig::default(),
            Box::new(SentinelFileDetector::new()),
        )
        .expect("open explicit-path cache");
        let old = cache.current();

        assert_eq!(old.doc_count(), 3);
        assert_eq!(old.fast_index_path(), fast_path);
        assert_eq!(cache.index_paths(), Some(paths));
        assert!(!state_dir.join(VECTOR_INDEX_FAST_FILENAME).exists());

        write_index(
            &fast_path,
            &[
                ("doc-x", vec![1.0, 0.0, 0.0, 0.0]),
                ("doc-y", vec![0.0, 1.0, 0.0, 0.0]),
            ],
        );
        cache.reload().expect("reload explicit path");

        assert_eq!(old.doc_count(), 3);
        assert_eq!(cache.current().doc_count(), 2);
        assert_eq!(cache.current().fast_index_path(), fast_path);
        assert!(!state_dir.join(VECTOR_INDEX_FAST_FILENAME).exists());
    }

    #[test]
    fn cache_explicit_relative_paths_survive_cwd_change() {
        const CHILD_ROOT_ENV: &str = "FRANKENSEARCH_RELATIVE_CACHE_TEST_ROOT";
        const TEST_NAME: &str = "cache::tests::cache_explicit_relative_paths_survive_cwd_change";

        if let Some(root) = std::env::var_os(CHILD_ROOT_ENV) {
            let root = PathBuf::from(root);
            let original_dir = root.join("original");
            let later_dir = root.join("later");
            std::env::set_current_dir(&original_dir).expect("enter original child cwd");

            let relative_fast_path = PathBuf::from("index-potion-4.fsvi");
            write_index(&original_dir.join(&relative_fast_path), &sample_records());
            let cache = IndexCache::open_with_paths(
                TwoTierIndexPaths::new(&relative_fast_path),
                Path::new("."),
                TwoTierConfig::default(),
                Box::new(SentinelFileDetector::new()),
            )
            .expect("open relative-path cache");

            let retained_paths = cache.index_paths().expect("retained explicit paths");
            assert!(retained_paths.fast_index().is_absolute());
            assert!(cache.dir().is_absolute());
            assert_eq!(
                retained_paths.fast_index(),
                original_dir.join(&relative_fast_path)
            );

            std::env::set_current_dir(&later_dir).expect("enter later child cwd");
            write_index(
                retained_paths.fast_index(),
                &[
                    ("doc-x", vec![1.0, 0.0, 0.0, 0.0]),
                    ("doc-y", vec![0.0, 1.0, 0.0, 0.0]),
                ],
            );
            cache.reload().expect("reload after cwd change");
            assert_eq!(cache.current().doc_count(), 2);
            assert_eq!(
                cache.current().fast_index_path(),
                original_dir.join(relative_fast_path)
            );
            return;
        }

        let root = temp_dir("cache-relative-cwd");
        std::fs::create_dir_all(root.join("original")).expect("create original cwd");
        std::fs::create_dir_all(root.join("later")).expect("create later cwd");
        let status = std::process::Command::new(std::env::current_exe().expect("current test exe"))
            .arg("--exact")
            .arg(TEST_NAME)
            .arg("--nocapture")
            .env(CHILD_ROOT_ENV, root.path())
            .status()
            .expect("run isolated cwd-change child");
        assert!(status.success(), "cwd-change child failed: {status}");
    }

    #[test]
    fn cache_check_staleness_no_sentinel() {
        let dir = temp_dir("cache-stale");
        write_fast_index(&dir, &sample_records());

        let cache = IndexCache::open(
            &dir,
            TwoTierConfig::default(),
            Box::new(SentinelFileDetector::new()),
        )
        .expect("open cache");

        let report = cache.check_staleness().expect("check");
        assert!(report.is_stale);
        assert!(cache.is_stale().expect("is_stale"));
    }

    #[test]
    fn cache_check_staleness_with_sentinel() {
        let dir = temp_dir("cache-fresh");
        write_fast_index(&dir, &sample_records());
        sample_sentinel(3).write_to(&dir).expect("sentinel");

        let cache = IndexCache::open(
            &dir,
            TwoTierConfig::default(),
            Box::new(SentinelFileDetector::new()),
        )
        .expect("open cache");

        let report = cache.check_staleness().expect("check");
        assert!(!report.is_stale);
        assert!(!cache.is_stale().expect("is_stale"));
    }

    #[test]
    fn cache_dir_and_config() {
        let dir = temp_dir("cache-accessors");
        write_fast_index(&dir, &sample_records());

        let config = TwoTierConfig {
            rrf_k: 99.0,
            ..Default::default()
        };
        let cache = IndexCache::open(&dir, config, Box::new(SentinelFileDetector::new()))
            .expect("open cache");

        assert_eq!(cache.dir(), dir.path());
        assert!((cache.config().rrf_k - 99.0).abs() < f64::EPSILON);
    }

    #[test]
    fn cache_missing_dir_returns_error() {
        let root = temp_dir("nonexistent");
        let dir = root.join("missing");
        let err = IndexCache::open(
            &dir,
            TwoTierConfig::default(),
            Box::new(SentinelFileDetector::new()),
        )
        .expect_err("should fail");
        let error_debug = format!("{err:?}");
        let paths = if let SearchError::IndexCandidatesNotFound { paths } = err {
            paths
        } else {
            Vec::new()
        };
        assert_eq!(paths.len(), 2, "unexpected error: {error_debug}");
        assert!(paths.iter().any(|path| path.ends_with("vector.fast.idx")));
        assert!(paths.iter().any(|path| path.ends_with("vector.idx")));
    }

    #[test]
    fn sentinel_serde_roundtrip() {
        let sentinel = IndexSentinel {
            version: SENTINEL_VERSION,
            built_at: "2026-02-13T12:00:00Z".to_owned(),
            source_count: 42,
            source_hash: Some("sha256:deadbeef".to_owned()),
            fast_embedder: "potion-128M".to_owned(),
            quality_embedder: None,
            fast_dimension: 256,
            quality_dimension: None,
        };
        let json = serde_json::to_string(&sentinel).expect("serialize");
        let rt: IndexSentinel = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(rt.source_count, 42);
        assert_eq!(rt.source_hash.as_deref(), Some("sha256:deadbeef"));
        assert!(rt.quality_embedder.is_none());
        assert!(rt.quality_dimension.is_none());
    }

    #[test]
    fn sentinel_detector_expected_hash_but_sentinel_has_no_hash() {
        // A caller's content expectation cannot be proved by document count.
        let dir = temp_dir("stale-hash-missing-sentinel");
        write_fast_index(&dir, &sample_records());
        sample_sentinel(3).write_to(&dir).expect("write sentinel");

        let index = TwoTierIndex::open(&dir, TwoTierConfig::default()).expect("open");
        let detector = SentinelFileDetector::new().with_expected_hash("sha256:anything");
        let report = detector.check(&dir, &index).expect("check");
        assert!(report.is_stale);
        assert_eq!(report.index_record_count, 3);
        assert_eq!(
            report.reason.as_deref(),
            Some("source hash missing from sentinel")
        );
        assert!(detector.is_stale(&dir, &index).expect("is_stale"));
    }

    #[test]
    fn sentinel_detector_live_membership_survives_wal_replay_and_tombstones() {
        let dir = temp_dir("sentinel-live-membership");
        let path = dir.join(VECTOR_INDEX_FAST_FILENAME);
        write_index(
            &path,
            &[
                ("keep", vec![1.0; 4]),
                ("keep", vec![0.5; 4]),
                ("deleted", vec![1.0; 4]),
            ],
        );
        {
            let initial = TwoTierIndex::open(&dir, TwoTierConfig::default()).unwrap();
            assert_eq!(initial.doc_count(), 3);
            assert_eq!(initial.live_doc_count().unwrap(), 2);
        }
        {
            let mut writer = VectorIndex::open(&path).unwrap();
            assert!(writer.soft_delete("deleted").unwrap());
            writer.append("keep", &[0.2; 4]).unwrap();
            writer.append("wal-only", &[0.3; 4]).unwrap();
        }
        sample_sentinel(3).write_to(&dir).unwrap();
        let cache = IndexCache::open(
            &dir,
            TwoTierConfig::default(),
            Box::new(SentinelFileDetector::new()),
        )
        .unwrap();
        let retained = cache.current();
        assert_eq!(retained.doc_count(), 3);
        assert_eq!(retained.fast_candidate_upper_bound(), 5);
        let report = cache.check_staleness().unwrap();
        assert!(report.is_stale);
        assert_eq!(report.index_record_count, 2);
        assert!(report.reason.unwrap().contains("document count mismatch"));
        sample_sentinel(2).write_to(&dir).unwrap();
        assert!(!cache.is_stale().unwrap());

        let report = SentinelFileDetector::new()
            .with_expected_count(3)
            .check(&dir, &retained)
            .unwrap();
        assert!(report.is_stale);
        assert_eq!(report.estimated_source_count, Some(3));
        assert_eq!(report.index_record_count, 2);
    }

    #[test]
    fn sentinel_detector_count_mismatch_takes_priority_over_hash() {
        // When sentinel count differs from index, it triggers before hash check.
        let dir = temp_dir("stale-count-before-hash");
        write_fast_index(&dir, &sample_records());
        let sentinel = IndexSentinel {
            source_hash: Some("sha256:old".to_owned()),
            ..sample_sentinel(999) // Mismatched count
        };
        sentinel.write_to(&dir).expect("write sentinel");

        let index = TwoTierIndex::open(&dir, TwoTierConfig::default()).expect("open");
        let detector = SentinelFileDetector::new().with_expected_hash("sha256:new");
        let report = detector.check(&dir, &index).expect("check");
        assert!(report.is_stale);
        assert!(
            report
                .reason
                .as_deref()
                .unwrap()
                .contains("document count mismatch")
        );
    }

    #[test]
    fn staleness_fresh_has_no_estimated_source_count() {
        let report = IndexStaleness::fresh(10);
        assert!(report.estimated_source_count.is_none());
    }

    #[test]
    fn staleness_serde_roundtrip() {
        let report = IndexStaleness::stale(42, "content changed");
        let json = serde_json::to_string(&report).expect("serialize");
        let rt: IndexStaleness = serde_json::from_str(&json).expect("deserialize");
        assert!(rt.is_stale);
        assert_eq!(rt.index_record_count, 42);
        assert_eq!(rt.reason.as_deref(), Some("content changed"));
    }

    #[test]
    fn sentinel_zero_source_count_roundtrips() {
        let dir = temp_dir("sentinel-zero-count");
        let sentinel = sample_sentinel(0);
        sentinel.write_to(&dir).expect("write");
        let read = IndexSentinel::read_from(&dir)
            .expect("read")
            .expect("exists");
        assert_eq!(read.source_count, 0);
    }

    #[test]
    fn replace_checks_legacy_model_and_revision_for_both_tiers() {
        for tier in ["fast", "quality"] {
            for (model, revision) in [("foreign-model", "v1"), ("potion-128M", "v2")] {
                let dir = temp_dir("cache-both-tier-identities");
                write_fast_index(&dir, &sample_records());
                write_index(&dir.join(VECTOR_INDEX_QUALITY_FILENAME), &sample_records());
                let cache = IndexCache::open(
                    &dir,
                    TwoTierConfig::default(),
                    Box::new(SentinelFileDetector::new()),
                )
                .expect("open two-tier cache");
                let retained = cache.current();
                let staged = dir.join("replacement.fsvi");
                let mut writer = VectorIndex::create_with_revision(
                    &staged,
                    model,
                    revision,
                    4,
                    Quantization::F16,
                )
                .expect("create replacement");
                for (id, vector) in sample_records() {
                    writer.write_record(id, &vector).expect("write replacement");
                }
                writer.finish().expect("finish replacement");
                let target = dir.join(if tier == "fast" {
                    VECTOR_INDEX_FAST_FILENAME
                } else {
                    VECTOR_INDEX_QUALITY_FILENAME
                });
                std::fs::rename(&staged, &target).expect("install test candidate");
                let bytes_before = std::fs::read(&target).expect("candidate bytes");
                let candidate = TwoTierIndex::open(&dir, TwoTierConfig::default())
                    .expect("open same-shape different-identity candidate");
                let error = cache
                    .replace(candidate)
                    .expect_err("identity drift must reject");
                assert!(is_replace_rejection(&error), "{tier}: {error:?}");
                assert!(Arc::ptr_eq(&retained, &cache.current()));
                assert!(is_replace_rejection(
                    &cache.reload().expect_err("reload must reject")
                ));
                assert!(Arc::ptr_eq(&retained, &cache.current()));
                assert_eq!(
                    std::fs::read(&target).expect("candidate retained"),
                    bytes_before
                );
                assert_eq!(retained.fast_embedder_id(), "potion-128M");
                assert_eq!(retained.quality_embedder_id(), Some("potion-128M"));
                assert_eq!(retained.quality_embedder_revision(), Some("v1"));
            }
        }
    }

    #[test]
    fn legacy_replacements_bind_each_retained_tier_dimension() {
        for tier in ["fast", "quality"] {
            let dir = temp_dir("cache-tier-dimensions");
            let fast_path = dir.join(VECTOR_INDEX_FAST_FILENAME);
            let quality_path = dir.join(VECTOR_INDEX_QUALITY_FILENAME);
            write_index(&fast_path, &[("retained", vec![1.0; 3])]);
            write_index(&quality_path, &[("retained", vec![1.0; 5])]);
            let cache = IndexCache::open(
                &dir,
                TwoTierConfig::default(),
                Box::new(SentinelFileDetector::new()),
            )
            .expect("open differently sized tiers");
            let retained = cache.current();
            assert_eq!(retained.fast_dimension(), 3);
            assert_eq!(retained.quality_dimension(), Some(5));
            assert!(retained.fast_space_fingerprint_hex().is_none());
            assert!(retained.quality_space_fingerprint_hex().is_none());

            let (target, changed_dimension) = if tier == "fast" {
                (&fast_path, 4)
            } else {
                (&quality_path, 6)
            };
            let staged = dir.join("changed-dimension.fsvi");
            write_index(&staged, &[("retained", vec![1.0; changed_dimension])]);
            std::fs::rename(&staged, target).expect("install changed-dimension candidate");
            let candidate_bytes = std::fs::read(target).expect("candidate bytes");
            let reopen = || {
                TwoTierIndex::open(&dir, TwoTierConfig::default())
                    .expect("open same-label candidate with a changed dimension")
            };
            let assert_refused = |error: SearchError| {
                assert!(is_replace_rejection(&error), "{tier}: {error:?}");
                assert!(error.to_string().contains("dimensionality"), "{error}");
                assert!(Arc::ptr_eq(&retained, &cache.current()));
            };
            assert_refused(
                cache
                    .replace(reopen())
                    .expect_err("replacement must preserve each tier's dimension"),
            );
            assert_refused(
                cache
                    .replace_if_current(&retained, reopen())
                    .expect_err("conditional replacement must preserve each tier's dimension"),
            );
            assert_refused(
                cache
                    .reload()
                    .expect_err("reload must preserve each tier's dimension"),
            );

            // Refusal leaves both retained tiers searchable and does not rewrite
            // the caller's on-disk candidate to manufacture compatibility.
            let hits = retained
                .search_fast(&[1.0; 3], 10)
                .expect("retained fast query");
            assert_eq!(hits.len(), 1);
            let scores = retained
                .quality_scores_for_hits(&[1.0; 5], &hits)
                .expect("retained quality query");
            assert_eq!(scores.len(), 1);
            assert!(scores[0].is_some());
            assert_eq!(
                std::fs::read(target).expect("candidate retained"),
                candidate_bytes
            );
        }
    }

    #[test]
    fn same_dimension_successors_keep_distinct_fast_and_quality_shapes() {
        let dir = temp_dir("cache-stable-tier-dimensions");
        for (name, dimension) in [
            (VECTOR_INDEX_FAST_FILENAME, 3),
            (VECTOR_INDEX_QUALITY_FILENAME, 5),
        ] {
            write_index(&dir.join(name), &[("retained", vec![1.0; dimension])]);
        }
        let cache = IndexCache::open(
            &dir,
            TwoTierConfig::default(),
            Box::new(SentinelFileDetector::new()),
        )
        .expect("open differently sized tiers");
        let retained = cache.current();

        for (name, dimension) in [
            (VECTOR_INDEX_FAST_FILENAME, 3),
            (VECTOR_INDEX_QUALITY_FILENAME, 5),
        ] {
            let staged = dir.join(format!("next-{name}"));
            write_index(
                &staged,
                &[
                    ("retained", vec![1.0; dimension]),
                    ("new", vec![0.5; dimension]),
                ],
            );
            std::fs::rename(&staged, dir.join(name)).expect("publish same-shape successor");
        }
        let candidate =
            TwoTierIndex::open(&dir, TwoTierConfig::default()).expect("open valid successor");
        assert!(
            cache
                .replace_if_current(&retained, candidate)
                .expect("compatible successor")
        );
        assert!(!Arc::ptr_eq(&retained, &cache.current()));
        assert_eq!(cache.current().doc_count(), 2);
        cache
            .reload()
            .expect("reload compatible distinct tier shapes");
        let reloaded = cache.current();
        assert_eq!(reloaded.fast_dimension(), 3);
        assert_eq!(reloaded.quality_dimension(), Some(5));
        assert_eq!(reloaded.doc_count(), 2);
        assert_eq!(retained.doc_count(), 1);
        let old_hits = retained
            .search_fast(&[1.0; 3], 10)
            .expect("old reader works");
        assert_eq!(old_hits.len(), 1);
    }

    #[test]
    fn legacy_identity_enrichment_preserves_the_existing_bootstrap_contract() {
        for tier in ["fast", "quality"] {
            let seed = TierCacheIdentity {
                tier,
                retains_content: false,
                dimension: Some(4),
                embedder: Some("stub-model"),
                revision: Some(""),
                declared_identity: None,
                space: None,
                attested: false,
            };
            let declared = TierCacheIdentity {
                revision: Some("declared-bundle-fingerprint"),
                space: Some("declared-space-fingerprint"),
                ..seed
            };
            seed.validate_replacement(declared)
                .expect("initial declaration is not legacy revision drift");
            let changed_dimension = TierCacheIdentity {
                dimension: Some(8),
                ..declared
            };
            assert!(is_replace_rejection(
                &seed
                    .validate_replacement(changed_dimension)
                    .expect_err("declaring identity cannot change the retained dimension")
            ));
            let lost_identity = TierCacheIdentity {
                space: None,
                ..declared
            };
            assert!(is_replace_rejection(
                &declared
                    .validate_replacement(lost_identity)
                    .expect_err("identity cannot disappear after enrichment")
            ));
        }
    }

    #[test]
    fn declared_identity_replacement_preserves_each_complete_tier_contract() {
        use frankensearch_core::EmbeddingIdentityBundleV1;

        let build = |dir: &Path,
                     fast: &EmbeddingIdentityBundleV1,
                     quality: &EmbeddingIdentityBundleV1,
                     doc_id: &str| {
            let mut builder = TwoTierIndex::create(dir, TwoTierConfig::default()).unwrap();
            builder.set_fast_embedder_id("potion-128M");
            builder.set_quality_embedder_id("potion-128M");
            builder.set_fast_identity(fast).unwrap();
            builder.set_quality_identity(quality).unwrap();
            builder
                .add_fast_record(doc_id, &[1.0, 0.0, 0.0, 0.0])
                .unwrap();
            builder
                .add_quality_record(doc_id, &[1.0, 0.0, 0.0, 0.0])
                .unwrap();
            builder.finish().unwrap()
        };

        for tier in ["fast", "quality"] {
            for component in ["producer", "input", "storage"] {
                let dir = temp_dir("cache-declared-contract");
                write_fast_index(&dir, &[]);
                write_index(&dir.join(VECTOR_INDEX_QUALITY_FILENAME), &[]);
                let cache = IndexCache::open(
                    &dir,
                    TwoTierConfig::default(),
                    Box::new(SentinelFileDetector::new()),
                )
                .unwrap();
                let fast = EmbeddingIdentityBundleV1::explicit_test_model("fast-space", 4);
                let quality = EmbeddingIdentityBundleV1::explicit_test_model("quality-space", 4);
                cache
                    .replace(build(&dir, &fast, &quality, "retained"))
                    .expect("an empty legacy seed may acquire declared identities");
                let retained = cache.current();

                let mut next_fast = fast.clone();
                let mut next_quality = quality.clone();
                let changed = if tier == "fast" {
                    &mut next_fast
                } else {
                    &mut next_quality
                };
                let space_before = changed.space.fingerprint();
                match component {
                    "producer" => changed
                        .producer
                        .implementation_revision
                        .push_str("-private-contract-canary"),
                    "input" => {
                        changed
                            .input
                            .canonicalization
                            .push_str("-private-contract-canary");
                        changed.space.input_contract_fingerprint = changed.input.fingerprint();
                        changed.producer.space_fingerprint = changed.space.fingerprint();
                    }
                    "storage" => changed.storage.format.push_str("-private-contract-canary"),
                    _ => unreachable!(),
                }
                changed.validate().expect("valid changed contract");
                if component != "input" {
                    assert_eq!(changed.space.fingerprint(), space_before);
                }

                for conditional in [false, true] {
                    let candidate = build(&dir, &next_fast, &next_quality, "foreign");
                    let candidate_fast =
                        std::fs::read(dir.join(VECTOR_INDEX_FAST_FILENAME)).unwrap();
                    let candidate_quality =
                        std::fs::read(dir.join(VECTOR_INDEX_QUALITY_FILENAME)).unwrap();
                    let result = if conditional {
                        cache.replace_if_current(&retained, candidate)
                    } else {
                        cache.replace(candidate).map(|()| true)
                    };
                    let error =
                        result.expect_err("a cache refresh cannot change producer contracts");
                    assert!(
                        is_replace_rejection(&error),
                        "{tier}/{component}: {error:?}"
                    );
                    assert!(!error.to_string().contains("private-contract-canary"));
                    assert!(Arc::ptr_eq(&retained, &cache.current()));
                    assert_eq!(
                        std::fs::read(dir.join(VECTOR_INDEX_FAST_FILENAME)).unwrap(),
                        candidate_fast
                    );
                    assert_eq!(
                        std::fs::read(dir.join(VECTOR_INDEX_QUALITY_FILENAME)).unwrap(),
                        candidate_quality
                    );
                    let hits = cache
                        .current()
                        .search_fast(&[1.0, 0.0, 0.0, 0.0], 10)
                        .unwrap();
                    assert_eq!(hits.len(), 1);
                    assert_eq!(hits[0].doc_id, "retained");
                    let scores = retained
                        .quality_scores_for_hits(&[1.0, 0.0, 0.0, 0.0], &hits)
                        .unwrap();
                    assert_eq!(scores.len(), 1);
                    assert!(scores[0].is_some());
                }

                assert!(
                    cache
                        .replace_if_current(&retained, build(&dir, &fast, &quality, "compatible"))
                        .expect("unchanged complete identities may publish new content")
                );
                assert!(!Arc::ptr_eq(&retained, &cache.current()));
                assert_eq!(
                    cache
                        .current()
                        .search_fast(&[1.0, 0.0, 0.0, 0.0], 10)
                        .unwrap()[0]
                        .doc_id,
                    "compatible"
                );
                assert_eq!(
                    retained.search_fast(&[1.0, 0.0, 0.0, 0.0], 10).unwrap()[0].doc_id,
                    "retained"
                );
            }
        }
    }

    #[test]
    fn conditional_replace_has_one_winner_for_a_shared_snapshot() {
        let dir = temp_dir("cache-conditional-race");
        let records = sample_records();
        write_fast_index(&dir, &records);
        let cache = IndexCache::open(
            &dir,
            TwoTierConfig::default(),
            Box::new(SentinelFileDetector::new()),
        )
        .expect("cache");
        let expected = cache.current();
        write_fast_index(&dir, &records[..1]);
        let first = TwoTierIndex::open(&dir, TwoTierConfig::default()).expect("first candidate");
        write_fast_index(&dir, &records[..2]);
        let second = TwoTierIndex::open(&dir, TwoTierConfig::default()).expect("second candidate");
        let start = std::sync::Barrier::new(2);
        let outcomes = std::thread::scope(|scope| {
            let left = scope.spawn(|| {
                start.wait();
                cache
                    .replace_if_current(&expected, first)
                    .expect("first attempt")
            });
            let right = scope.spawn(|| {
                start.wait();
                cache
                    .replace_if_current(&expected, second)
                    .expect("second attempt")
            });
            (
                left.join().expect("first worker"),
                right.join().expect("second worker"),
            )
        });
        assert_ne!(
            outcomes.0, outcomes.1,
            "exactly one conditional writer wins"
        );
        assert_eq!(cache.current().doc_count(), if outcomes.0 { 1 } else { 2 });
        assert_eq!(expected.doc_count(), 3, "old readers retain their snapshot");
    }

    #[test]
    fn reload_cannot_overwrite_a_replacement_installed_during_open() {
        let dir = temp_dir("cache-superseded-reload");
        let records = sample_records();
        write_fast_index(&dir, &records);
        let cache = IndexCache::open(
            &dir,
            TwoTierConfig::default(),
            Box::new(SentinelFileDetector::new()),
        )
        .expect("cache");
        let original = cache.current();
        let stale = TwoTierIndex::open(&dir, TwoTierConfig::default()).expect("slow candidate");
        write_fast_index(&dir, &records[..1]);
        let newer = TwoTierIndex::open(&dir, TwoTierConfig::default()).expect("newer candidate");
        // Deterministic interleaving at the real loader boundary; no sleeps.
        let error = cache
            .reload_with(|observed| {
                assert!(Arc::ptr_eq(&observed.index, &original));
                cache.replace(newer).expect("concurrent publication");
                Ok(stale)
            })
            .expect_err("a superseded reload must not win");
        assert!(matches!(
            error,
            SearchError::InvalidConfig { ref field, ref value, .. }
                if field == "index_cache.reload" && value == "superseded"
        ));
        assert_eq!(cache.current().doc_count(), 1);
        assert_eq!(original.doc_count(), 3);
        cache.reload().expect("fresh retry");
        assert_eq!(cache.current().doc_count(), 1);
    }

    #[test]
    fn conditional_replacement_validates_current_candidates_without_swapping_on_error() {
        let dir = temp_dir("cache-conditional-validation");
        write_fast_index(&dir, &sample_records());
        let cache = IndexCache::open(
            &dir,
            TwoTierConfig::default(),
            Box::new(SentinelFileDetector::new()),
        )
        .expect("cache");
        let expected = cache.current();
        let foreign_dir = temp_dir("cache-conditional-foreign");
        write_fast_index(&foreign_dir, &sample_records());
        let foreign = TwoTierIndex::open(&foreign_dir, TwoTierConfig::default()).expect("foreign");
        let error = cache
            .replace_if_current(&expected, foreign)
            .expect_err("current token does not bypass contract validation");
        assert!(is_replace_rejection(&error));
        assert!(Arc::ptr_eq(&expected, &cache.current()));

        cache.reload().expect("advance snapshot");
        let installed = cache.current();
        let foreign = TwoTierIndex::open(&foreign_dir, TwoTierConfig::default()).expect("foreign");
        assert!(
            !cache
                .replace_if_current(&expected, foreign)
                .expect("stale token")
        );
        assert!(Arc::ptr_eq(&installed, &cache.current()));
    }

    #[test]
    fn unsupported_sentinel_versions_cannot_establish_freshness() {
        let dir = temp_dir("stale-sentinel-version");
        write_fast_index(&dir, &sample_records());
        let cache = IndexCache::open(
            &dir,
            TwoTierConfig::default(),
            Box::new(SentinelFileDetector::new().with_expected_hash("same")),
        )
        .expect("cache");
        let retained = cache.current();
        for version in [0, SENTINEL_VERSION + 1, u32::MAX] {
            let sentinel = IndexSentinel {
                version,
                source_hash: Some("same".to_owned()),
                ..sample_sentinel(3)
            };
            sentinel.write_to(&dir).expect("sentinel");
            let before = std::fs::read(dir.join(SENTINEL_FILENAME)).expect("bytes");
            let report = cache.check_staleness().expect("check");
            assert!(report.is_stale);
            assert_eq!(report.index_record_count, 3);
            assert_eq!(
                report.reason,
                Some(format!("unsupported sentinel version: {version}"))
            );
            assert!(cache.is_stale().expect("is_stale"));
            assert!(Arc::ptr_eq(&retained, &cache.current()));
            assert_eq!(std::fs::read(dir.join(SENTINEL_FILENAME)).unwrap(), before);
        }
        IndexSentinel {
            source_hash: Some("same".to_owned()),
            ..sample_sentinel(3)
        }
        .write_to(&dir)
        .expect("supported sentinel");
        assert!(!cache.is_stale().expect("supported version is fresh"));
    }

    #[test]
    fn cache_requires_the_expected_hash_without_replacing_its_snapshot() {
        let dir = temp_dir("cache-source-hash-contract");
        write_fast_index(&dir, &sample_records());
        let cache = IndexCache::open(
            &dir,
            TwoTierConfig::default(),
            Box::new(SentinelFileDetector::new().with_expected_hash("current")),
        )
        .expect("cache");
        let retained = cache.current();
        for (hash, stale) in [(None, true), (Some("old"), true), (Some("current"), false)] {
            IndexSentinel {
                source_hash: hash.map(str::to_owned),
                ..sample_sentinel(3)
            }
            .write_to(&dir)
            .expect("sentinel");
            assert_eq!(cache.check_staleness().unwrap().is_stale, stale);
            assert_eq!(cache.is_stale().unwrap(), stale);
            assert!(Arc::ptr_eq(&retained, &cache.current()));
        }
    }

    #[test]
    fn absent_hash_expectation_preserves_count_only_detection() {
        let dir = temp_dir("cache-no-hash-expectation");
        write_fast_index(&dir, &sample_records());
        let index = TwoTierIndex::open(&dir, TwoTierConfig::default()).expect("index");
        let detector = SentinelFileDetector::new();
        for hash in [None, Some("opaque-source-fingerprint")] {
            IndexSentinel {
                source_hash: hash.map(str::to_owned),
                ..sample_sentinel(3)
            }
            .write_to(&dir)
            .expect("sentinel");
            assert!(!detector.is_stale(&dir, &index).expect("count-only check"));
        }
    }

    #[test]
    fn hash_mismatch_diagnostics_are_bounded_and_do_not_echo_private_inputs() {
        let dir = temp_dir("cache-hash-diagnostic");
        write_fast_index(&dir, &sample_records());
        IndexSentinel {
            source_hash: Some("private-sentinel-canary".repeat(4096)),
            ..sample_sentinel(3)
        }
        .write_to(&dir)
        .expect("sentinel");
        let index = TwoTierIndex::open(&dir, TwoTierConfig::default()).expect("index");
        let detector =
            SentinelFileDetector::new().with_expected_hash("private-caller-canary".repeat(4096));
        let report = detector.check(&dir, &index).expect("check");
        assert!(report.is_stale);
        assert_eq!(report.reason.as_deref(), Some("source hash mismatch"));
        let json = serde_json::to_string(&report).expect("report");
        assert!(json.len() < 256);
        assert!(!json.contains("private-"));
    }

    #[test]
    fn sentinel_public_io_rejects_oversize_without_destroying_the_previous_json() {
        let dir = temp_dir("sentinel-public-byte-bound");
        sample_sentinel(3).write_to(&dir).expect("old sentinel");
        let path = dir.join(SENTINEL_FILENAME);
        let before = std::fs::read(&path).expect("old bytes");
        let oversized = IndexSentinel {
            source_hash: Some("x".repeat(sentinel_io::MAX_SENTINEL_BYTES)),
            ..sample_sentinel(3)
        };
        assert!(matches!(oversized.write_to(&dir), Err(SearchError::Io(_))));
        assert_eq!(std::fs::read(&path).unwrap(), before);
        assert_eq!(
            IndexSentinel::read_from(&dir)
                .unwrap()
                .unwrap()
                .source_count,
            3
        );
        std::fs::write(&path, vec![b' '; sentinel_io::MAX_SENTINEL_BYTES + 1]).unwrap();
        assert!(matches!(
            IndexSentinel::read_from(&dir),
            Err(SearchError::Io(_))
        ));
    }

    #[test]
    fn malformed_sentinel_diagnostics_do_not_echo_private_field_contents() {
        let dir = temp_dir("sentinel-parse-redaction");
        let mut value = serde_json::to_value(sample_sentinel(3)).expect("sentinel JSON");
        value["source_count"] = serde_json::json!("private-sentinel-field-canary");
        std::fs::write(
            dir.join(SENTINEL_FILENAME),
            serde_json::to_vec(&value).unwrap(),
        )
        .unwrap();
        let error = IndexSentinel::read_from(&dir).expect_err("wrong field type");
        assert!(matches!(error, SearchError::InvalidConfig { .. }));
        assert!(!format!("{error:?}").contains("private-sentinel-field-canary"));
    }
}
