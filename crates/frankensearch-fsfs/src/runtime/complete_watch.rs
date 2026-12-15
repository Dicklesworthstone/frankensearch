//! Complete-generation watching without a serving-index writer lifetime.
//!
//! Native notifications are hints, not an authoritative deletion log. A complete
//! discovery observation drives each update, and a second observation is checked
//! immediately before pointer publication. This is the existing cooperative
//! store protocol, not a filesystem snapshot or hostile-directory v2 authority.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::Write;
use std::os::unix::fs::MetadataExt;
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use asupersync::Cx;
use frankensearch_core::{SearchError, SearchResult};
use notify::{Event, EventKind, RecommendedWatcher, RecursiveMode, Watcher};

use super::complete_cli::{complete_cli_error, require_durable_publication};
use super::deferred_quality::{DeferredQualityAttempt, retryable_quality_producer_error};
use super::storage_admission::{StorageAdmissionMonitor, storage_admission_pause};
use super::{
    FSFS_VECTOR_QUALITY_INDEX_FILE, FsfsRuntime, IndexingQualityDeferral, STORE_OVERLAP_REASON,
    SourceStamp, canonical_store_root, index_discovery_walker, retained_search_checkpoint,
    store_overlaps_source, validate_retained_catalog_path,
};
use crate::OutputFormat;
use crate::config::{DiscoveryCandidate, DiscoveryConfig, DiscoveryScopeDecision, IngestionClass};
use crate::generation_store::{
    CompleteGenerationStore, GenerationPublication, PublishedGeneration,
};
use crate::mount_info::{MountTable, read_system_mounts};
use crate::pressure_sensing::IndexPressureMonitor;
use crate::watcher::DEFAULT_DEBOUNCE_MS;

// This module's parent is loaded through #[path] in the runtime include.
#[path = "complete_watch/delta.rs"]
mod delta;

const DEBOUNCE: Duration = Duration::from_millis(DEFAULT_DEBOUNCE_MS);
const MAX_DEBOUNCE: Duration = Duration::from_secs(5);
const RECONCILE_INTERVAL: Duration = Duration::from_secs(30);
const IDLE_POLL: Duration = Duration::from_millis(50);
// Pause candidate allocation under sustained churn, not the watch registration.
const MAX_UNSTABLE_BUILDS: usize = 3;
const SETTLE_INTERVAL: Duration = Duration::from_secs(5);
const MAX_HINT_PATHS: usize = 128;
const MAX_HINT_PATH_BYTES: usize = 4096;

#[derive(Debug)]
struct DirtyWindow {
    first: Instant,
    last: Instant,
    force_rebuild: bool,
    paths: BTreeSet<PathBuf>,
}

/// Bounded coalescing state. Overflow becomes one forced reconciliation rather
/// than an unbounded path queue or silently dropped content-change evidence.
#[derive(Default)]
struct Changes {
    dirty: Option<DirtyWindow>,
    // Sticky: a second request cannot clear a failed backend by retrying.
    failure: Option<Arc<notify::Error>>,
}

impl Changes {
    fn check_backend(&self) -> SearchResult<()> {
        if let Some(failure) = &self.failure {
            return Err(SearchError::SubsystemError {
                subsystem: "fsfs.complete_generation.watch",
                source: Box::new(BackendFailure(Arc::clone(failure))),
            });
        }
        Ok(())
    }

    fn record(&mut self, now: Instant, force_rebuild: bool) {
        if let Some(window) = &mut self.dirty {
            window.last = now;
            window.force_rebuild |= force_rebuild;
        } else {
            self.dirty = Some(DirtyWindow {
                first: now,
                last: now,
                force_rebuild,
                paths: BTreeSet::new(),
            });
        }
    }

    fn record_path(&mut self, path: &Path) {
        let Some(window) = self.dirty.as_mut() else {
            return;
        };
        if window.force_rebuild {
            return;
        }
        if !path.is_absolute()
            || path
                .components()
                .any(|part| matches!(part, Component::ParentDir))
            || path.as_os_str().len() > MAX_HINT_PATH_BYTES
            || (!window.paths.contains(path) && window.paths.len() == MAX_HINT_PATHS)
        {
            window.force_rebuild = true;
            window.paths.clear();
            return;
        }
        window.paths.insert(path.to_path_buf());
    }

    fn take_due(&mut self, now: Instant) -> Option<DirtyWindow> {
        let window = self.dirty.as_ref()?;
        if now.saturating_duration_since(window.last) < DEBOUNCE
            && now.saturating_duration_since(window.first) < MAX_DEBOUNCE
        {
            return None;
        }
        // Consume BEFORE observing/building, never after publication. A callback
        // arriving during either operation belongs to the next generation.
        self.dirty.take()
    }
}

#[derive(Debug)]
struct BackendFailure(Arc<notify::Error>);

impl std::fmt::Display for BackendFailure {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "complete-generation notification backend failed: {}",
            self.0
        )
    }
}

impl std::error::Error for BackendFailure {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(self.0.as_ref())
    }
}

#[derive(Debug)]
struct SourceChanged;

impl std::fmt::Display for SourceChanged {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("source changed during complete-generation discovery or rebuilding")
    }
}

impl std::error::Error for SourceChanged {}

fn source_changed() -> SearchError {
    SearchError::SubsystemError {
        subsystem: "fsfs.complete_generation.watch",
        source: Box::new(SourceChanged),
    }
}

fn is_source_changed(error: &SearchError) -> bool {
    matches!(error, SearchError::SubsystemError { source, .. }
        if source.is::<SourceChanged>() || source.is::<super::IndexSourceChanged>())
}

fn is_observation_race(error: &std::io::Error) -> bool {
    matches!(
        error.kind(),
        std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory
    )
}

fn observation_io(error: std::io::Error) -> SearchError {
    if is_observation_race(&error) {
        source_changed()
    } else {
        error.into()
    }
}

fn lock_changes(changes: &Mutex<Changes>) -> SearchResult<MutexGuard<'_, Changes>> {
    changes.lock().map_err(|_| {
        complete_cli_error(
            "watch_state",
            "complete-generation notification state was poisoned",
        )
    })
}

fn check_backend(changes: &Mutex<Changes>) -> SearchResult<()> {
    lock_changes(changes)?.check_backend()
}

fn record_notification(changes: &Mutex<Changes>, result: notify::Result<Event>, now: Instant) {
    // The owning lane reports poisoning; a callback must not panic a backend
    // worker or retain a runtime/index writer after the session is dropped.
    let Ok(mut changes) = changes.lock() else {
        return;
    };
    match result {
        Ok(event) => {
            let rescan = event.need_rescan();
            if rescan || !matches!(event.kind, EventKind::Access(_)) {
                changes.record(
                    now,
                    rescan || event.paths.is_empty() || event.paths.len() > MAX_HINT_PATHS,
                );
                for path in event.paths.iter().take(MAX_HINT_PATHS) {
                    changes.record_path(path);
                }
            }
        }
        Err(error) => {
            changes.failure.get_or_insert_with(|| Arc::new(error));
        }
    }
}

/// An event naming only paths inside the store is the store's own write,
/// never a source change, when the store sits inside the source. A rescan
/// request, or an event naming no path, still counts.
fn is_store_event(event: &Event, store: &Path) -> bool {
    !event.need_rescan()
        && !event.paths.is_empty()
        && event.paths.iter().all(|path| path.starts_with(store))
}

/// Keep the original root inode alive so remove/recreate cannot be mistaken
/// for an authoritative empty corpus. All later indexing uses this canonical
/// source path, not a possibly retargeted original CLI alias.
struct SourceRoot {
    path: PathBuf,
    directory: File,
    /// The generation store is never a source, even through a followed alias.
    excluded: Option<PathBuf>,
}

impl SourceRoot {
    fn open(path: PathBuf) -> SearchResult<Self> {
        let directory = File::open(&path)?;
        let source = Self {
            path,
            directory,
            excluded: None,
        };
        source.check()?;
        Ok(source)
    }

    fn check(&self) -> SearchResult<()> {
        let original = self.directory.metadata()?;
        let current = fs::symlink_metadata(&self.path)?;
        let original_identity = (original.dev(), original.ino());
        let current_identity = (current.dev(), current.ino());
        if !original.is_dir() || !current.is_dir() || original_identity != current_identity {
            return Err(complete_cli_error(
                "watch_source",
                "the watched source directory was replaced or is not a directory; the selected generation was not discarded",
            ));
        }
        Ok(())
    }

    fn observe(&self, cx: &Cx, discovery: &DiscoveryConfig) -> SearchResult<SourceObservation> {
        self.observe_with_entry_check(cx, discovery, |_| Ok(()))
    }

    // Unlike the mutable watcher's millisecond reconciliation snapshot, this
    // observation needs inode and nanosecond stamps from the same traversal.
    // Reuse its public discovery/mount policy, but fail the entire observation
    // on incomplete traversal: a replacement bundle cannot apply partial data.
    fn observe_with_entry_check<F>(
        &self,
        cx: &Cx,
        discovery: &DiscoveryConfig,
        mut before_entry: F,
    ) -> SearchResult<SourceObservation>
    where
        F: FnMut(&Path) -> SearchResult<()>,
    {
        retained_search_checkpoint(cx)?;
        self.check()?;
        let mounts = MountTable::new(read_system_mounts(), &discovery.mount_override_map());
        let root_mount = mounts.lookup(&self.path);
        let category = root_mount.map(|(entry, _)| entry.category);
        if matches!(
            discovery.evaluate_root(&self.path, category).scope,
            DiscoveryScopeDecision::Exclude
        ) {
            return Err(complete_cli_error(
                "watch_discovery",
                "the watched source is excluded by discovery policy; refusing an empty replacement",
            ));
        }
        // Only what `fsfs index` would discover counts as source: an edit to a
        // gitignored or hidden file must not look like a change and rebuild.
        // Membership sets hash: ordered lookups compared long absolute paths
        // component by component, a large share of every edit's walk. They
        // hash with ahash, as the RRF maps do; SipHash's flood resistance buys
        // nothing for paths this process lists itself.
        let mut discoverable = ahash::AHashSet::new();
        // The walker hides global-ignore errors; use the same fallible policy
        // admission as one-shot indexing and the legacy watcher.
        let mut ignore_rules = crate::watcher::IgnoreRules::new()?;
        for entry in index_discovery_walker(&self.path, discovery, self.excluded.as_deref())? {
            retained_search_checkpoint(cx)?;
            let entry = match entry {
                Ok(entry) => entry,
                Err(super::IndexDiscoveryError::Policy(SearchError::Io(error))) => {
                    return Err(observation_io(error));
                }
                Err(super::IndexDiscoveryError::Policy(error)) => return Err(error),
                Err(super::IndexDiscoveryError::Walk(source)) => {
                    if source.io_error().is_some_and(is_observation_race) {
                        return Err(source_changed());
                    }
                    return Err(SearchError::SubsystemError {
                        subsystem: "fsfs.complete_generation.watch.discovery",
                        source: Box::new(source),
                    });
                }
            };
            if let Some(error) = entry.error() {
                // A failed ignore-file read/parse is not permission to change
                // membership under an incomplete discovery policy.
                return Err(SearchError::SubsystemError {
                    subsystem: "fsfs.complete_generation.watch.discovery",
                    source: Box::new(std::io::Error::other(error.to_string())),
                });
            }
            if entry.file_type().is_some_and(|kind| kind.is_dir()) {
                super::validate_index_directory_rules(
                    &mut ignore_rules,
                    entry.path(),
                    super::IndexSourcePolicy::RequireReadable,
                )?;
            }
            let path = entry.into_path();
            if !self
                .excluded
                .as_deref()
                .is_some_and(|store| path.starts_with(store))
            {
                discoverable.insert(path);
            }
        }
        let mut files = Vec::new();
        let mut directories = BTreeMap::new();
        let mut stack = vec![(self.path.clone(), self.directory.metadata()?, root_mount)];
        while let Some((directory, expected, directory_mount)) = stack.pop() {
            retained_search_checkpoint(cx)?;
            // Keep the descriptor alive until the listing and its final check
            // finish; replacement cannot recycle the opened inode underneath us.
            let held = File::open(&directory).map_err(observation_io)?;
            let opened = held.metadata()?;
            if !opened.is_dir() || (opened.dev(), opened.ino()) != (expected.dev(), expected.ino())
            {
                return Err(source_changed());
            }
            // Discovery already rejected ancestor loops. Enumerate each admitted
            // spelling: sibling symlinks to one directory can have different ignore
            // rules, and the indexer keys their documents by source-relative path.
            directories.insert(directory.clone(), (opened.dev(), opened.ino()));
            let mut entries = fs::read_dir(&directory).map_err(observation_io)?;
            loop {
                retained_search_checkpoint(cx)?;
                let Some(entry) = entries.next() else { break };
                let entry = entry.map_err(observation_io)?;
                let path = entry.path();
                before_entry(&path)?;
                retained_search_checkpoint(cx)?;
                if !discoverable.contains(&path) {
                    continue;
                }
                // Relative to the listed directory: no walk of the whole path.
                let link = entry.metadata().map_err(observation_io)?;
                let is_symlink = link.is_symlink();
                if is_symlink && !discovery.follow_symlinks {
                    continue;
                }
                let metadata = if is_symlink {
                    match fs::metadata(&path) {
                        Ok(metadata) => metadata,
                        Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
                        Err(error) => return Err(observation_io(error)),
                    }
                } else {
                    link
                };
                let mount = mounts.lookup_entry(directory_mount, &path);
                if metadata.is_dir() {
                    // Match the discovery walker's directory policy. File
                    // extensions and utility scores cannot prune a directory:
                    // `archive.zip/notes.md`, `logs/notes.md`, and ordinary
                    // extensionless directories in allowlist mode can all hold
                    // sources the indexer admits. Omitting them here would
                    // make later edits invisible to both hints and polling.
                    let category = mount.map(|(mount, _)| mount.category);
                    if discovery.evaluate_root(&path, category).include() {
                        stack.push((path, metadata, mount));
                    }
                    continue;
                }
                if !metadata.is_file() {
                    continue;
                }
                let mut candidate = DiscoveryCandidate::new(&path, metadata.len())
                    .with_root(&self.path)
                    .with_symlink(is_symlink);
                if let Some((mount, _)) = mount {
                    candidate = candidate.with_mount_category(mount.category);
                }
                let decision = discovery.evaluate_candidate(&candidate);
                if matches!(decision.scope, DiscoveryScopeDecision::Exclude) {
                    continue;
                }
                if decision.ingestion_class.is_indexed() {
                    let stamp = SourceStamp::from_metadata(&metadata);
                    files.push((path, decision.ingestion_class, stamp));
                }
            }
            let after = fs::metadata(&directory).map_err(observation_io)?;
            if SourceStamp::from_metadata(&opened) != SourceStamp::from_metadata(&held.metadata()?)
                || SourceStamp::from_metadata(&opened) != SourceStamp::from_metadata(&after)
            {
                return Err(source_changed());
            }
        }
        self.check()?;
        retained_search_checkpoint(cx)?;
        // One sort, then bulk builds of already ordered input: inserting each
        // file into two ordered maps compared long paths component by
        // component 2·log2(files) times per file. The sort compares bytes,
        // which orders these listed paths exactly as `Path` does.
        files.sort_unstable_by(|left, right| compare_listed_paths(&left.0, &right.0));
        let classes = files
            .iter()
            .map(|(path, class, _)| (path.clone(), *class))
            .collect();
        let stamps = files
            .into_iter()
            .map(|(path, _, stamp)| (path, stamp))
            .collect();
        Ok(SourceObservation {
            stamps,
            classes,
            directories,
        })
    }
}

#[derive(Debug, PartialEq, Eq)]
struct SourceObservation {
    stamps: BTreeMap<PathBuf, SourceStamp>,
    // Policy is source authority too: equal file stamps cannot hide a changed
    // ingestion class (for example, a mount-policy change).
    classes: BTreeMap<PathBuf, IngestionClass>,
    directories: BTreeMap<PathBuf, (u64, u64)>,
}

fn touches_observed_files(
    hint: &DirtyWindow,
    current: &SourceObservation,
    previous: Option<&SourceObservation>,
) -> bool {
    hint.force_rebuild
        || hint.paths.iter().any(|path| {
            current.stamps.contains_key(path)
                || current.directories.contains_key(path)
                || previous.is_some_and(|observation| {
                    observation.stamps.contains_key(path)
                        || observation.directories.contains_key(path)
                })
        })
}

/// `Path` order for paths joined from a canonical root and listed entry names,
/// which have no `.` or `..` component and no repeated or trailing separator.
/// Comparing such paths component by component is comparing their bytes with
/// the separator ranked below every other byte, without parsing components.
fn compare_listed_paths(left: &Path, right: &Path) -> std::cmp::Ordering {
    let left = left.as_os_str().as_encoded_bytes();
    let right = right.as_os_str().as_encoded_bytes();
    let rank = |byte: u8| if byte == b'/' { 0 } else { u16::from(byte) + 1 };
    left.iter().zip(right).find(|(a, b)| a != b).map_or_else(
        || left.len().cmp(&right.len()),
        |(a, b)| rank(*a).cmp(&rank(*b)),
    )
}

/// Files the next build may carry forward from the generation built from
/// `baseline`: the same stamp in both observations, and no hint naming the
/// file or a directory above it (a content edit can keep coarse stamps).
fn unchanged_since(
    baseline: &SourceObservation,
    current: &SourceObservation,
    hint: Option<&DirtyWindow>,
) -> BTreeSet<PathBuf> {
    current
        .stamps
        .iter()
        .filter(|(path, stamp)| baseline.stamps.get(*path) == Some(*stamp))
        .filter(|(path, _)| baseline.classes.get(*path) == current.classes.get(*path))
        .filter(|(path, _)| {
            hint.is_none_or(|hint| !hint.paths.iter().any(|hinted| path.starts_with(hinted)))
        })
        .map(|(path, _)| path.clone())
        .collect()
}

/// The source baseline belongs to one publication, not just a store path.
/// Reading only the bounded descriptor here avoids rehashing every sealed
/// artifact on an idle poll. The store's ordinary admission still verifies it.
fn check_watch_publication(
    cx: &Cx,
    root: &Path,
    expected: Option<&PublishedGeneration>,
) -> SearchResult<()> {
    retained_search_checkpoint(cx)?;
    if let Some(expected) = expected {
        let store = CompleteGenerationStore::open(cx, root)?;
        if !store.is_selected(cx, expected)? {
            return Err(complete_cli_error(
                "watch_selection_changed",
                "selection changed outside this watch session; refusing to reuse its source baseline or overwrite another publisher's generation",
            ));
        }
    }
    Ok(())
}

/// A read-only preflight: do not create a staging tree inside the source even
/// transiently, since that could recursively trigger its own notifications.
fn resolve_watch_store(source: &Path, root: &Path) -> SearchResult<PathBuf> {
    let root = canonical_store_root(root)?;
    if store_overlaps_source(&root, source) {
        return Err(complete_cli_error("store_root", STORE_OVERLAP_REASON));
    }
    Ok(root)
}

/// Quiet-source observations are not published baselines. They only authorize
/// a fresh catch-up attempt through the ordinary builder and its precommit.
struct SettleWindow {
    next_probe: Instant,
    observation: Option<SourceObservation>,
}

#[derive(Debug)]
enum WatchAttempt {
    NoChange,
    Published {
        observation: Option<SourceObservation>,
        publication: GenerationPublication,
    },
    QualityUnavailable {
        generation: PublishedGeneration,
        error: SearchError,
    },
}

struct CompleteWatchSession {
    runtime: FsfsRuntime,
    pressure: IndexPressureMonitor,
    storage: StorageAdmissionMonitor,
    store_root: PathBuf,
    source: SourceRoot,
    changes: Arc<Mutex<Changes>>,
    // Registration precedes the initial scan/rebuild and lives across every
    // query/publication. The callback owns only coalescing state, not a writer.
    _watcher: RecommendedWatcher,
    baseline: Option<SourceObservation>,
    publication: Option<PublishedGeneration>,
    settling: Option<SettleWindow>,
    quality_retry_at: Option<Instant>,
    last_reconcile: Instant,
    unstable_builds: usize,
}

impl CompleteWatchSession {
    fn open(runtime: &FsfsRuntime, cx: &Cx, root: &Path) -> SearchResult<Self> {
        retained_search_checkpoint(cx)?;
        runtime.validate_background_indexing()?;
        if matches!(
            runtime.indexing_search_mode(),
            super::SearchExecutionMode::QualityOnly
        ) {
            runtime.validate_semantic_model_selection(super::SearchExecutionMode::QualityOnly)?;
            if runtime.indexing_quality_deferral().is_some() {
                return Err(complete_cli_error(
                    "quality_only",
                    "the required quality producer cannot be deferred while watching",
                ));
            }
        }
        let pressure = IndexPressureMonitor::new(&runtime.config.pressure)?;
        validate_retained_catalog_path(&runtime.config.storage.db_path)?;
        let mut source = SourceRoot::open(fs::canonicalize(runtime.resolve_target_root()?)?)?;
        let store_root = resolve_watch_store(&source.path, root)?;
        source.excluded = Some(store_root.clone());
        // Preserve the store's refusal of a symlink supplied by the caller;
        // canonicalization above is only for overlap checking and anchoring.
        if fs::symlink_metadata(root).is_ok_and(|metadata| metadata.file_type().is_symlink()) {
            return Err(complete_cli_error(
                "store_root",
                "symlinked store roots are unsupported",
            ));
        }
        let storage = StorageAdmissionMonitor::new(runtime, &store_root)?;
        let changes = Arc::new(Mutex::new(Changes::default()));
        let callback_changes = Arc::clone(&changes);
        let callback_store = store_root.clone();
        let mut watcher = notify::recommended_watcher(move |result: notify::Result<Event>| {
            if !result
                .as_ref()
                .is_ok_and(|event| is_store_event(event, &callback_store))
            {
                record_notification(&callback_changes, result, Instant::now());
            }
        })
        .map_err(|source| SearchError::SubsystemError {
            subsystem: "fsfs.complete_generation.watch",
            source: Box::new(source),
        })?;
        watcher
            .watch(&source.path, RecursiveMode::Recursive)
            .map_err(|source| SearchError::SubsystemError {
                subsystem: "fsfs.complete_generation.watch",
                source: Box::new(source),
            })?;
        source.check()?;
        retained_search_checkpoint(cx)?;
        let mut runtime = runtime.clone();
        runtime.cli_input.target_path = Some(source.path.clone());
        Ok(Self {
            runtime,
            pressure,
            storage,
            store_root,
            source,
            changes,
            _watcher: watcher,
            baseline: None,
            publication: None,
            settling: None,
            quality_retry_at: None,
            last_reconcile: Instant::now(),
            unstable_builds: 0,
        })
    }

    /// Restore work consumed by an attempt without erasing newer notifications.
    /// An empty window also retains a retry driven only by periodic or quality
    /// work, which must not depend on another filesystem event.
    fn restore_pending(&self, now: Instant, pending: Option<&DirtyWindow>) -> SearchResult<()> {
        let mut changes = lock_changes(&self.changes)?;
        let last = changes
            .dirty
            .as_ref()
            .map_or(now, |window| window.last.max(now));
        changes.record(last, pending.is_some_and(|window| window.force_rebuild));
        for path in pending.into_iter().flat_map(|window| &window.paths) {
            changes.record_path(path);
        }
        if let Some(window) = &mut changes.dirty {
            window.first = window
                .first
                .min(pending.map_or(now, |pending| pending.first));
        }
        drop(changes);
        Ok(())
    }

    /// `consumed` is the hint window the failed attempt took before observing.
    fn record_unstable_source(
        &mut self,
        now: Instant,
        consumed: Option<&DirtyWindow>,
    ) -> SearchResult<()> {
        self.unstable_builds += 1;
        if self.unstable_builds >= MAX_UNSTABLE_BUILDS {
            self.settling = Some(SettleWindow {
                next_probe: now + SETTLE_INTERVAL,
                observation: None,
            });
            tracing::warn!(
                reason_code = "watch.source_settling",
                attempts = self.unstable_builds,
                "paused candidate allocation until two quiet source observations agree"
            );
        } else {
            // The catch-up obligation survives even without another event.
            // Hints received during the failed attempt are never erased, and
            // the window it consumed rejoins them: the retry rereads every
            // hinted file and carries the rest forward by stamp, where forcing
            // it would reread and re-add the whole corpus after any edit that
            // lands while a build runs.
            let mut changes = lock_changes(&self.changes)?;
            changes.record(now, consumed.is_some_and(|window| window.force_rebuild));
            for path in consumed.iter().flat_map(|window| &window.paths) {
                changes.record_path(path);
            }
            if let Some(window) = &mut changes.dirty {
                window.first = now;
            }
        }
        Ok(())
    }

    fn probe_settling_source(&mut self, cx: &Cx, now: Instant) -> SearchResult<()> {
        self.probe_settling_source_with_entry_check(cx, now, |_| Ok(()))
    }

    fn probe_settling_source_with_entry_check<F>(
        &mut self,
        cx: &Cx,
        now: Instant,
        before_entry: F,
    ) -> SearchResult<()>
    where
        F: FnMut(&Path) -> SearchResult<()>,
    {
        retained_search_checkpoint(cx)?;
        let Some(gate) = self.settling.as_ref() else {
            return Ok(());
        };
        if now < gate.next_probe {
            return Ok(());
        }
        // Consume BEFORE observing. Events delivered during the scan remain
        // pending and veto recovery, including edits with identical metadata.
        let pending = {
            let mut changes = lock_changes(&self.changes)?;
            changes.check_backend()?;
            changes.dirty.take()
        };
        let observed = match self.source.observe_with_entry_check(
            cx,
            &self.runtime.config.discovery,
            before_entry,
        ) {
            Ok(observed) => observed,
            Err(error) if is_source_changed(&error) => {
                self.settling = Some(SettleWindow {
                    next_probe: now.max(Instant::now()) + SETTLE_INTERVAL,
                    observation: None,
                });
                return Ok(());
            }
            Err(error) => return Err(error),
        };
        check_watch_publication(cx, &self.store_root, self.publication.as_ref())?;
        let previous = self
            .settling
            .as_ref()
            .and_then(|gate| gate.observation.as_ref());
        let touched = {
            let changes = lock_changes(&self.changes)?;
            // Check backend failure at the same boundary as hints, not only
            // before traversal. A failed backend cannot certify a quiet source.
            changes.check_backend()?;
            pending
                .as_ref()
                .is_some_and(|hint| touches_observed_files(hint, &observed, previous))
                || changes
                    .dirty
                    .as_ref()
                    .is_some_and(|hint| touches_observed_files(hint, &observed, previous))
        };
        let completed = now.max(Instant::now());
        if !touched && previous == Some(&observed) {
            // Even a source equal to the old baseline needs this catch-up:
            // metadata equality cannot cancel an earlier content-change hint.
            self.settling = None;
            self.unstable_builds = 0;
            lock_changes(&self.changes)?.record(completed, true);
            tracing::info!(
                reason_code = "watch.source_settled",
                "source observations agree; queued retained-generation catch-up"
            );
        } else {
            self.settling = Some(SettleWindow {
                next_probe: completed + SETTLE_INTERVAL,
                // A hint-contaminated scan must not count as the first of the
                // two quiet observations. No candidate is allocated here.
                observation: (!touched).then_some(observed),
            });
        }
        self.last_reconcile = completed;
        Ok(())
    }

    /// Resume only a selected backlog from this watched source. Producer
    /// retries are throttled independently from source reconciliation.
    fn pending_quality_generation(&self, cx: &Cx) -> SearchResult<Option<PublishedGeneration>> {
        // A required quality primary starts by rebuilding its own topology.
        // Completing an incumbent optional-quality backlog would instead
        // publish Full and could carry the old fast producer into this watch.
        if matches!(
            self.runtime.indexing_search_mode(),
            super::SearchExecutionMode::QualityOnly
        ) || self.quality_retry_at.is_some()
            || self.runtime.cli_input.full_reindex
            || self.runtime.quality_disabled_by_policy()
            || self.runtime.lexical_only_indexing
            || self.runtime.config.pressure.quality_circuit_open
            || frankensearch_embed::RegisteredQualityModel::from_name(
                &self.runtime.config.indexing.quality_model,
            )
            .is_none()
            || !self.store_root.try_exists()?
        {
            return Ok(None);
        }
        let store = CompleteGenerationStore::open(cx, &self.store_root)?;
        let Some(generation) = store.active(cx)? else {
            return Ok(None);
        };
        let Some(sentinel) = FsfsRuntime::read_index_sentinel(generation.path())? else {
            return Ok(None);
        };
        if Path::new(&sentinel.target_root) != self.source.path.as_path()
            || !sentinel
                .reason_codes
                .iter()
                .any(|reason| IndexingQualityDeferral::from_reason_code(reason).is_some())
            || generation
                .path()
                .join(FSFS_VECTOR_QUALITY_INDEX_FILE)
                .try_exists()?
        {
            return Ok(None);
        }
        // Old deferred generations may predate retained quality inputs. Keep
        // their ordinary source-rebuild route without opening a sealed catalog
        // for writing merely to inspect its availability.
        let mut input = self.runtime.cli_input.clone();
        input.index_dir = Some(generation.path().to_path_buf());
        if !self
            .runtime
            .clone()
            .with_cli_input(input)
            .resolve_storage_db_path()?
            .try_exists()?
        {
            return Ok(None);
        }
        Ok(Some(generation))
    }

    #[allow(clippy::future_not_send)]
    async fn attempt(
        &self,
        cx: &Cx,
        force_rebuild: bool,
        pending: Option<&DirtyWindow>,
    ) -> SearchResult<WatchAttempt> {
        let observed = self.source.observe(cx, &self.runtime.config.discovery)?;
        let touched = pending
            .is_some_and(|hint| touches_observed_files(hint, &observed, self.baseline.as_ref()));
        let source_unchanged = !touched && self.baseline.as_ref() == Some(&observed);
        // Capture only the read-only authority inputs, not the native watcher
        // handle, whose cross-platform Sync guarantees are not part of this API.
        let source = &self.source;
        let discovery = &self.runtime.config.discovery;
        let changes = &self.changes;
        let expected = &observed;
        let selected = self.publication.as_ref();
        let store_root = &self.store_root;
        let precommit = move |cx: &Cx| {
            check_backend(changes)?;
            let current = source.observe(cx, discovery)?;
            if &current != expected {
                return Err(source_changed());
            }
            // A different publisher can win between the last poll and begin.
            // Its receipt must never retarget this session's source baseline.
            check_watch_publication(cx, store_root, selected)?;
            let changes = lock_changes(changes)?;
            changes.check_backend()?;
            if changes
                .dirty
                .as_ref()
                .is_some_and(|hint| touches_observed_files(hint, &current, Some(expected)))
            {
                return Err(source_changed());
            }
            drop(changes);
            Ok(())
        };
        let mut quality_needs_rebuild = false;
        if let Some(generation) = self.pending_quality_generation(cx)? {
            let completed = self
                .runtime
                .complete_retained_quality_with_precommit(cx, store_root, &generation, |cx| {
                    precommit(cx)?;
                    check_watch_publication(cx, store_root, Some(&generation))
                })
                .await?;
            match completed {
                DeferredQualityAttempt::Completed(completed) => {
                    // A source build during producer backoff established this
                    // baseline. Startup completion has no such proof and still
                    // owes reconciliation of the potentially older retained text.
                    return Ok(WatchAttempt::Published {
                        observation: source_unchanged.then_some(observed),
                        publication: completed.publication,
                    });
                }
                DeferredQualityAttempt::ProducerUnavailable(error) => {
                    return Ok(WatchAttempt::QualityUnavailable { generation, error });
                }
                DeferredQualityAttempt::MissingBacklog
                | DeferredQualityAttempt::ProducerChanged => {
                    quality_needs_rebuild = true;
                }
            }
        }
        // A generation without usable retained quality inputs needs source
        // admission again even if this session's observed tree is unchanged.
        let force_rebuild = force_rebuild || quality_needs_rebuild;
        if !force_rebuild && source_unchanged {
            // Excluded-file notifications do not force re-embedding the corpus.
            // An available quality backlog was considered before this no-op.
            return Ok(WatchAttempt::NoChange);
        }
        let mut indexing_runtime = self.runtime.clone();
        if self.quality_retry_at.is_some() {
            // Preserve the requested producer and exact canonical source inputs
            // without reacquiring it on every edit. Serving policy stays intact.
            indexing_runtime.indexing_quality_deferral =
                Some(IndexingQualityDeferral::ProducerUnavailable);
        }
        if !force_rebuild
            && !self.runtime.cli_input.full_reindex
            && let (Some(baseline), Some(selected)) = (self.baseline.as_ref(), selected)
            && let Some(batch) =
                delta::prepare(cx, &indexing_runtime, source, baseline, &observed, pending).await?
        {
            // Preparation reads only the changed source bodies. Mutations use
            // one copied successor and the SAME post-seal source admission as
            // a rebuild. Inference, I/O and precommit errors propagate: none
            // may be retried as a weaker or partially successful rebuild.
            let outcome = indexing_runtime
                .apply_retained_source_batch_with_precommit(
                    cx, store_root, selected, batch, &precommit,
                )
                .await?;
            if let Some(publication) = outcome.publication {
                return Ok(WatchAttempt::Published {
                    observation: Some(observed),
                    publication,
                });
            }
            // Only absent deletions can reach this no-op outcome. Reconcile
            // through the ordinary builder before advancing source authority.
        }
        // The selected generation was built from the baseline (its precommit
        // saw the same observation), so files whose stamps still match it are
        // carried forward rather than reread; a forced rebuild rereads all.
        // Boxed: this future is held inline by its callers.
        let carrying = match (force_rebuild, self.baseline.as_ref()) {
            (false, Some(baseline)) => {
                Some(Box::new(indexing_runtime.clone().with_unchanged_sources(
                    unchanged_since(baseline, &observed, pending),
                )))
            }
            _ => None,
        };
        let runtime = carrying.as_deref().unwrap_or(&indexing_runtime);
        let publication = runtime
            .rebuild_retained_generation_with_precommit(cx, &self.store_root, precommit)
            .await?
            .0;
        Ok(WatchAttempt::Published {
            observation: Some(observed),
            publication,
        })
    }

    fn postpone_quality_retry(&mut self, now: Instant, error: &SearchError) {
        self.quality_retry_at = Some(now.max(Instant::now()) + RECONCILE_INTERVAL);
        tracing::warn!(
            reason_code = "watch.quality_producer_pending",
            error_code = error.diagnostic_code(),
            retry_after_secs = RECONCILE_INTERVAL.as_secs(),
            "retained quality producer unavailable; preserving pending inputs while continuing source reconciliation"
        );
    }

    #[allow(clippy::future_not_send)]
    async fn advance(
        &mut self,
        cx: &Cx,
        now: Instant,
    ) -> SearchResult<Option<GenerationPublication>> {
        retained_search_checkpoint(cx)?;
        check_backend(&self.changes)?;
        self.source.check()?;
        check_watch_publication(cx, &self.store_root, self.publication.as_ref())?;
        if self.storage.paused(cx, now)? || self.pressure.paused() {
            // Keep notifications and the reconciliation deadline owed. A quiet
            // pressure sample resumes the same source/producer-fenced builder.
            return Ok(None);
        }
        if self.settling.is_some() {
            self.probe_settling_source(cx, now)?;
            return Ok(None);
        }
        let mut quality_ready = false;
        if self
            .quality_retry_at
            .is_some_and(|retry_at| now >= retry_at)
        {
            // The first attempt already validated its immutable catalog. Probe
            // only the model until it can load, rather than copying the whole
            // generation again on every missing-model retry. Completion still
            // revalidates all source, queue and producer authority afterward.
            match self.runtime.prepare_retained_quality_producer(cx).await {
                Ok(_) => {
                    self.quality_retry_at = None;
                    quality_ready = true;
                }
                Err(error)
                    if self.runtime.quality_completion_loader_can_retry()
                        && retryable_quality_producer_error(&error) =>
                {
                    retained_search_checkpoint(cx)?;
                    self.postpone_quality_retry(now, &error);
                }
                Err(error) => return Err(error),
            }
        }
        let initial = self.baseline.is_none() && self.unstable_builds == 0;
        let periodic = now.saturating_duration_since(self.last_reconcile) >= RECONCILE_INTERVAL;
        let pending = {
            let mut changes = lock_changes(&self.changes)?;
            if initial || periodic {
                changes.dirty.take()
            } else {
                changes.take_due(now)
            }
        };
        if !initial && !periodic && !quality_ready && pending.is_none() {
            return Ok(None);
        }
        let previous_reconcile = self.last_reconcile;
        self.last_reconcile = now;
        let force_rebuild = initial || pending.as_ref().is_some_and(|window| window.force_rebuild);
        let attempted =
            match self
                .runtime
                .admit_storage_write(cx, &self.store_root, "complete_watch")
            {
                Ok(()) => Box::pin(self.attempt(cx, force_rebuild, pending.as_ref())).await,
                Err(error) => Err(error),
            };
        // Even an unsuccessful attempt can leave an unselected candidate. The
        // next admission must observe its storage before allocating again.
        self.storage.invalidate();
        match attempted {
            Ok(WatchAttempt::Published {
                observation,
                publication,
            }) => {
                self.baseline = observation;
                self.publication = Some(match &publication {
                    GenerationPublication::Durable(generation)
                    | GenerationPublication::VisibleButDurabilityUncertain { generation, .. } => {
                        generation.clone()
                    }
                });
                self.unstable_builds = 0;
                Ok(Some(publication))
            }
            Ok(WatchAttempt::QualityUnavailable { generation, error }) => {
                retained_search_checkpoint(cx)?;
                check_backend(&self.changes)?;
                self.source.check()?;
                check_watch_publication(cx, &self.store_root, Some(&generation))?;
                // Bind the waiting session to the same selected generation.
                // A different publisher must not retarget this pending work.
                self.publication = Some(generation);
                if pending.is_some() {
                    self.restore_pending(now.max(Instant::now()), pending.as_ref())?;
                }
                self.postpone_quality_retry(now, &error);
                Ok(None)
            }
            Ok(WatchAttempt::NoChange) => {
                self.unstable_builds = 0;
                Ok(None)
            }
            Err(error) if is_source_changed(&error) => {
                self.record_unstable_source(Instant::now(), pending.as_ref())?;
                Ok(None)
            }
            Err(error) => {
                if let Some(pause) = storage_admission_pause(&error) {
                    let observed = now.max(Instant::now());
                    self.storage.record_pause(pause, observed);
                    self.last_reconcile = previous_reconcile;
                    self.restore_pending(observed, pending.as_ref())?;
                    return Ok(None);
                }
                Err(error)
            }
        }
    }
}

impl FsfsRuntime {
    /// Watch a directory and atomically publish complete replacement generations.
    ///
    /// Native notifications are registered before the initial rebuild. Edits
    /// coalesce for 500 ms (at most 5 s); a 30 s metadata/membership reconciliation
    /// recovers missed observable changes. Bounded path hints also preserve edits
    /// with unchanged coarse timestamps. Every build admits its requested tiers and
    /// validates source membership/metadata before selection. A store inside the
    /// source requires a hidden path component and is excluded from discovery.
    /// The store must not contain the source. Incomplete scans never authorize
    /// deletion.
    /// Host and storage pressure pause before consuming source hints or quality
    /// retries. Storage accounting includes retained and incomplete generations;
    /// pressure relief resumes the owed work without another notification.
    ///
    /// On restart, an eligible selected quality backlog is completed from its
    /// retained inputs before rebuilding sources, once pressure permits work.
    /// A missing producer or transient loader I/O defers quality acquisition
    /// until the next reconciliation interval. Source edits continue publishing
    /// fast and lexical successors with exact quality inputs and an explicit
    /// unavailable-producer reason. Quiet acquisition retries allocate no new
    /// generation. Once the producer loads, its current retained backlog can
    /// complete without re-embedding unchanged fast inputs. Cancellation and
    /// publication ownership remain observed throughout.
    /// Explicit quality deferral, fast-only policy and `--full-reindex` retain
    /// their normal behavior. Completion leaves the initial source reconciliation
    /// owed; it never claims that older retained text represents the current tree.
    /// A quality-only watch builds and maintains the required quality primary
    /// without resolving fast, including after restart and through mixed deltas.
    /// It never resumes an incumbent optional-quality backlog or publishes a
    /// deferred primary. Required-producer failures stop the session
    /// with the selected generation and existing readers intact.
    ///
    /// Existing retained readers remain usable throughout this future. Bounded
    /// UTF-8 text changes use an atomic mixed batch; unchanged documents are not
    /// reread or embedded. Startup, forced reconciliation, unsupported extraction
    /// and oversized changes retain the full rebuild route. Both routes still
    /// scan discovery authority and copy/seal a whole independent generation;
    /// this is not delta-only discovery or a sublinear publication guarantee.
    /// The sink runs only after durable publication; its error cannot roll that
    /// publication back. Visibility with uncertain durability returns an explicit
    /// error and stops instead of emitting a false durable receipt.
    ///
    /// # Errors
    /// Returns admission, discovery, backend, output, cancellation or publication
    /// errors. Three consecutive source races pause candidate allocation. Two
    /// quiet observations five seconds apart queue catch-up without requiring a
    /// new notification. Paused probes neither allocate nor delete generations.
    /// External publication changes stop this session rather than silently
    /// associating its source baseline with someone else's selected bundle.
    /// Dropping the future drops its owned native watch registration; no
    /// independent indexing task or runtime is spawned.
    #[allow(clippy::future_not_send)]
    pub async fn watch_retained_generations<F>(
        &self,
        cx: &Cx,
        root: &Path,
        mut on_publication: F,
    ) -> SearchResult<()>
    where
        F: FnMut(&PublishedGeneration) -> SearchResult<()> + Send,
    {
        // Both on the heap: the session owns a whole FsfsRuntime and each tick's
        // advance future is nearly as large, which together put this future past
        // 16 KiB in every caller's frame. One allocation per watch and per tick.
        let mut session = Box::new(CompleteWatchSession::open(self, cx, root)?);
        loop {
            if let Some(publication) = Box::pin(session.advance(cx, Instant::now())).await? {
                let generation = require_durable_publication(publication)?;
                // Do not insert a cancellation point between a completed rename
                // and its receipt. Cancellation cannot relabel a visible commit.
                on_publication(&generation)?;
            }
            retained_search_checkpoint(cx)?;
            asupersync::time::sleep(cx.now(), IDLE_POLL).await;
        }
    }

    #[allow(clippy::future_not_send)]
    pub(super) async fn run_complete_generation_watch_with_writer<W: Write + Send>(
        &self,
        cx: &Cx,
        root: &Path,
        writer: &mut W,
    ) -> SearchResult<()> {
        if !matches!(
            self.cli_input.format,
            OutputFormat::Table | OutputFormat::Jsonl | OutputFormat::Toon
        ) {
            return Err(complete_cli_error(
                "watch_format",
                "complete-generation watch requires --format table, jsonl, or toon; a sequence of standalone JSON or CSV documents is not emitted",
            ));
        }
        Box::pin(self.watch_retained_generations(cx, root, |generation| {
            let retention = self.retire_superseded_generations(cx, root);
            self.emit_complete_generation_receipt(
                root, generation, "watch", &retention, None, writer,
            )
        }))
        .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use asupersync::test_utils::run_test_with_cx;
    use notify::event::{AccessKind, DataChange, Flag, ModifyKind};

    #[test]
    fn quality_retry_requires_a_typed_producer_availability_failure() {
        assert!(retryable_quality_producer_error(
            &SearchError::ModelNotFound {
                name: "selected-quality".to_owned(),
            }
        ));
        assert!(retryable_quality_producer_error(
            &SearchError::EmbedderUnavailable {
                model: "selected-quality".to_owned(),
                reason: "not installed".to_owned(),
            }
        ));
        for (kind, retryable) in [
            (std::io::ErrorKind::NotFound, true),
            (std::io::ErrorKind::Interrupted, true),
            (std::io::ErrorKind::WouldBlock, true),
            (std::io::ErrorKind::TimedOut, true),
            (std::io::ErrorKind::InvalidData, false),
            (std::io::ErrorKind::PermissionDenied, false),
        ] {
            let error = SearchError::ModelLoadFailed {
                path: PathBuf::from("quality-model"),
                source: std::io::Error::from(kind).into(),
            };
            assert_eq!(retryable_quality_producer_error(&error), retryable);
        }
        for error in [
            SearchError::Io(std::io::Error::from(std::io::ErrorKind::TimedOut)),
            SearchError::EmbeddingFailed {
                model: "selected-quality".to_owned(),
                source: std::io::Error::from(std::io::ErrorKind::NotFound).into(),
            },
            SearchError::ModelLoadFailed {
                path: PathBuf::from("quality-model"),
                source: "invalid model execution contract".into(),
            },
            SearchError::Cancelled {
                phase: "quality-initialization".to_owned(),
                reason: "requested".to_owned(),
            },
            SearchError::IndexCorrupted {
                path: PathBuf::from("retained-generation"),
                detail: "invalid source catalog".to_owned(),
            },
            SearchError::InvalidConfig {
                field: "embedding.identity".to_owned(),
                value: String::new(),
                reason: "producer differs from the retained generation".to_owned(),
            },
        ] {
            assert!(!retryable_quality_producer_error(&error), "{error:?}");
        }
    }

    #[test]
    fn public_retained_watch_enforces_background_policy_before_registering_or_building() {
        use crate::config::{DegradationOverrideMode, PressureProfile};
        use crate::{CliInput, FsfsConfig};

        run_test_with_cx(|cx| async move {
            let parent = tempfile::tempdir().unwrap();
            let source = parent.path().join("source");
            let root = parent.path().join("must-not-create-store");
            fs::create_dir(&source).unwrap();
            fs::write(source.join("alpha.md"), "watch policy fixture").unwrap();
            for (profile, hard_pause, override_mode, expected_field) in [
                (
                    PressureProfile::Strict,
                    false,
                    DegradationOverrideMode::Auto,
                    "pressure.profile",
                ),
                (
                    PressureProfile::Degraded,
                    false,
                    DegradationOverrideMode::Auto,
                    "pressure.profile",
                ),
                (
                    PressureProfile::Performance,
                    true,
                    DegradationOverrideMode::ForceFull,
                    "pressure.hard_pause_requested",
                ),
                (
                    PressureProfile::Performance,
                    false,
                    DegradationOverrideMode::ForcePaused,
                    "pressure.degradation_override",
                ),
            ] {
                let mut config = FsfsConfig::default();
                config.pressure.profile = profile;
                config.pressure.hard_pause_requested = hard_pause;
                config.pressure.degradation_override = override_mode;
                config.indexing.watch_mode = true;
                config.storage.db_path = "{index_dir}/catalog.sqlite".to_owned();
                let runtime = FsfsRuntime::new(config).with_cli_input(CliInput {
                    target_path: Some(source.clone()),
                    index_dir: Some(root.clone()),
                    ..CliInput::default()
                });
                let mut delivered = 0;
                let error = Box::pin(runtime.watch_retained_generations(&cx, &root, |_| {
                    delivered += 1;
                    Ok(())
                }))
                .await
                .unwrap_err();
                assert!(matches!(error, SearchError::InvalidConfig { field, .. }
                    if field == expected_field));
                assert_eq!(delivered, 0);
                assert!(!root.exists());
            }

            // The capability check must not mistake a false default watch-mode
            // preference for a prohibition on this explicitly requested API.
            let mut config = FsfsConfig::default();
            config.storage.db_path = "{index_dir}/catalog.sqlite".to_owned();
            assert!(!config.indexing.watch_mode);
            let permitted = FsfsRuntime::new(config).with_cli_input(CliInput {
                target_path: Some(source.clone()),
                index_dir: Some(root.clone()),
                ..CliInput::default()
            });
            let session = CompleteWatchSession::open(&permitted, &cx, &root).unwrap();
            session.source.check().unwrap();
            assert!(
                !root.exists(),
                "registering the watcher does not build an index"
            );
        });
    }

    #[test]
    fn listed_path_order_is_path_order() {
        // Raw bytes put "a-b" (0x2d) before "a/b" (0x2f); `Path` puts the
        // shorter component "a" first, so "a/b" sorts before "a-b".
        let names = [
            "a", "a-b", "a.b", "a b", "a!", "a0", "ab", "a/b", "a/b/c", "a/b-c", "a/b.c", "a/bc",
            "a/b c", "b", "Z", "é", "a/é", "a-b/c",
        ];
        let paths: Vec<PathBuf> = names
            .iter()
            .map(|name| Path::new("/root/source").join(name))
            .collect();
        for left in &paths {
            for right in &paths {
                assert_eq!(
                    compare_listed_paths(left, right),
                    left.cmp(right),
                    "{left:?} vs {right:?}"
                );
            }
        }
    }

    #[test]
    fn complete_watch_carries_only_files_with_equal_stamps_and_no_hint() {
        let stamp = |inode, modified| SourceStamp {
            device: 1,
            inode,
            bytes: 10,
            modified: (modified, 0),
            changed: (modified, 0),
        };
        let observation = |stamps: Vec<(&str, SourceStamp)>| SourceObservation {
            stamps: stamps
                .into_iter()
                .map(|(path, stamp)| (PathBuf::from(path), stamp))
                .collect(),
            classes: BTreeMap::new(),
            directories: BTreeMap::new(),
        };
        let baseline = observation(vec![
            ("/src/same.md", stamp(1, 5)),
            ("/src/edited.md", stamp(2, 5)),
            ("/src/hinted.md", stamp(3, 5)),
            ("/src/dir/inside.md", stamp(4, 5)),
            ("/src/removed.md", stamp(5, 5)),
            ("/src/replaced.md", stamp(6, 5)),
        ]);
        let current = observation(vec![
            ("/src/same.md", stamp(1, 5)),
            ("/src/edited.md", stamp(2, 6)),
            ("/src/hinted.md", stamp(3, 5)),
            ("/src/dir/inside.md", stamp(4, 5)),
            ("/src/replaced.md", stamp(7, 5)),
            ("/src/added.md", stamp(8, 5)),
        ]);
        let hint = DirtyWindow {
            first: Instant::now(),
            last: Instant::now(),
            force_rebuild: false,
            paths: BTreeSet::from([PathBuf::from("/src/hinted.md"), PathBuf::from("/src/dir")]),
        };
        assert_eq!(
            unchanged_since(&baseline, &current, Some(&hint)),
            BTreeSet::from([PathBuf::from("/src/same.md")])
        );
        assert_eq!(
            unchanged_since(&baseline, &current, None),
            BTreeSet::from([
                PathBuf::from("/src/dir/inside.md"),
                PathBuf::from("/src/hinted.md"),
                PathBuf::from("/src/same.md"),
            ])
        );
    }

    #[test]
    fn complete_watch_debounce_does_not_starve_under_a_continuous_burst() {
        let start = Instant::now();
        let mut changes = Changes::default();
        changes.record(start, false);
        for step in 1..50 {
            let now = start + Duration::from_millis(step * 100);
            changes.record(now, false);
            assert!(changes.take_due(now).is_none());
        }
        changes.record(start + MAX_DEBOUNCE, false);
        assert!(changes.take_due(start + MAX_DEBOUNCE).is_some());
        assert!(changes.dirty.is_none());
    }

    #[test]
    fn complete_watch_hint_during_a_build_is_not_acknowledged_by_the_old_ticket() {
        let start = Instant::now();
        let mut changes = Changes::default();
        changes.record(start, false);
        let old_ticket = changes.take_due(start + DEBOUNCE).unwrap();
        let during_build = start + DEBOUNCE + Duration::from_millis(1);
        changes.record(during_build, true);
        assert!(!old_ticket.force_rebuild);
        assert!(changes.take_due(during_build).is_none());
        let next = changes.take_due(during_build + DEBOUNCE).unwrap();
        assert_eq!(next.first, during_build);
        assert!(next.force_rebuild);
    }

    #[test]
    fn complete_watch_access_does_not_rebuild_but_rescan_even_on_access_does() {
        let changes = Mutex::new(Changes::default());
        let now = Instant::now();
        record_notification(
            &changes,
            Ok(Event::new(EventKind::Access(AccessKind::Any))),
            now,
        );
        assert!(lock_changes(&changes).unwrap().dirty.is_none());
        record_notification(
            &changes,
            Ok(Event::new(EventKind::Access(AccessKind::Any)).set_flag(Flag::Rescan)),
            now,
        );
        assert!(
            lock_changes(&changes)
                .unwrap()
                .dirty
                .as_ref()
                .unwrap()
                .force_rebuild
        );
    }

    #[test]
    fn complete_watch_backend_error_is_sticky_and_preserves_the_original_source() {
        let changes = Mutex::new(Changes::default());
        record_notification(
            &changes,
            Err(notify::Error::generic("injected backend failure")),
            Instant::now(),
        );
        for _ in 0..2 {
            let error = check_backend(&changes).unwrap_err();
            let SearchError::SubsystemError { source, .. } = error else {
                panic!("subsystem error") // ubs:ignore — cfg(test) assertion requires the injected backend error to retain its typed source.
            };
            assert!(source.to_string().contains("injected backend failure"));
            assert!(
                source
                    .source()
                    .unwrap()
                    .to_string()
                    .contains("injected backend failure")
            );
        }
    }

    #[test]
    fn complete_watch_coalesces_large_hint_bursts_into_one_window() {
        let changes = Mutex::new(Changes::default());
        let now = Instant::now();
        for _ in 0..10_000 {
            record_notification(
                &changes,
                Ok(
                    Event::new(EventKind::Modify(ModifyKind::Data(DataChange::Any)))
                        .add_path(PathBuf::from("/source/document.md")),
                ),
                now,
            );
        }
        let mut changes = lock_changes(&changes).unwrap();
        assert!(changes.take_due(now + DEBOUNCE).is_some());
        assert!(changes.take_due(now + DEBOUNCE).is_none());
        drop(changes);
    }

    #[test]
    fn complete_watch_hint_overflow_forces_reconciliation_without_growing_a_queue() {
        let mut changes = Changes::default();
        changes.record(Instant::now(), false);
        for index in 0..=MAX_HINT_PATHS {
            changes.record_path(&PathBuf::from(format!("/source/{index}.md")));
        }
        let window = changes.dirty.as_ref().unwrap();
        assert!(window.force_rebuild);
        assert!(window.paths.is_empty());
        changes.record_path(Path::new("/source/another.md"));
        assert!(changes.dirty.as_ref().unwrap().paths.is_empty());
    }

    #[test]
    fn complete_watch_relative_or_oversized_hint_cannot_be_silently_missed() {
        for path in [
            PathBuf::from("relative.md"),
            PathBuf::from("/source/nested/../alpha.md"),
            PathBuf::from(format!("/{}", "x".repeat(MAX_HINT_PATH_BYTES))),
        ] {
            let mut changes = Changes::default();
            changes.record(Instant::now(), false);
            changes.record_path(&path);
            assert!(changes.dirty.as_ref().unwrap().force_rebuild);
            assert!(changes.dirty.as_ref().unwrap().paths.is_empty());
        }
    }

    #[test]
    fn complete_watch_content_hint_is_not_discarded_when_all_metadata_matches() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let source = SourceRoot::open(fs::canonicalize(directory.path()).unwrap()).unwrap();
            let path = source.path.join("alpha.md");
            fs::write(&path, "stable metadata fixture").unwrap();
            let observed = source.observe(&cx, &DiscoveryConfig::default()).unwrap();
            let mut changes = Changes::default();
            changes.record(Instant::now(), false);
            changes.record_path(&path);
            assert!(touches_observed_files(
                changes.dirty.as_ref().unwrap(),
                &observed,
                Some(&observed)
            ));
            let mut excluded = Changes::default();
            excluded.record(Instant::now(), false);
            excluded.record_path(&source.path.join("not-in-the-observation.bin"));
            assert!(!touches_observed_files(
                excluded.dirty.as_ref().unwrap(),
                &observed,
                Some(&observed)
            ));
        });
    }

    /// The observation covers exactly what `fsfs index` discovers. Edits to
    /// gitignored or hidden files neither change it nor touch it, so they do
    /// not rebuild and republish an unchanged corpus; tracked edits still do.
    #[test]
    fn complete_watch_ignores_gitignored_and_hidden_files_like_the_indexer() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let source = SourceRoot::open(fs::canonicalize(directory.path()).unwrap()).unwrap();
            let root = source.path.clone();
            fs::create_dir(root.join(".git")).unwrap();
            fs::create_dir(root.join("logs")).unwrap();
            fs::create_dir(root.join(".cache")).unwrap();
            fs::write(root.join(".gitignore"), "logs/\n*.tmp\n").unwrap();
            let tracked = root.join("tracked.md");
            fs::write(&tracked, "tracked prose").unwrap();
            let ignored = [
                root.join("logs/run.log"),
                root.join("scratch.tmp"),
                root.join(".cache/state.md"),
            ];
            for path in &ignored {
                fs::write(path, "ignored v1").unwrap();
            }
            let discovery = DiscoveryConfig::default();
            let before = source.observe(&cx, &discovery).unwrap();
            assert_eq!(before.stamps.keys().collect::<Vec<_>>(), [&tracked]);

            for path in &ignored {
                fs::write(path, "ignored v2, a different length").unwrap();
            }
            assert_eq!(source.observe(&cx, &discovery).unwrap(), before);
            let mut changes = Changes::default();
            changes.record(Instant::now(), false);
            for path in &ignored {
                changes.record_path(path);
            }
            assert!(!touches_observed_files(
                changes.dirty.as_ref().unwrap(),
                &before,
                Some(&before)
            ));

            fs::write(&tracked, "tracked prose, edited").unwrap();
            assert_ne!(source.observe(&cx, &discovery).unwrap(), before);
        });
    }

    #[test]
    fn complete_watch_discovers_temporary_roots_beneath_excluded_ancestors() {
        run_test_with_cx(|cx| async move {
            let fixture = tempfile::tempdir().unwrap();
            for ancestor in ["build", "target"] {
                let temporary_parent = fixture.path().join(ancestor);
                fs::create_dir(&temporary_parent).unwrap();
                let temporary = tempfile::tempdir_in(&temporary_parent).unwrap();
                let root = temporary.path().join("notes");
                fs::create_dir_all(root.join("src")).unwrap();
                fs::write(root.join("src/main.rs"), "fn main() {}\n").unwrap();
                let mut discovery = DiscoveryConfig::default();
                discovery.exclude_patterns.push("private".to_owned());
                let mut excluded_paths = Vec::new();
                for excluded in &discovery.exclude_patterns {
                    let directory = root.join("nested").join(excluded);
                    fs::create_dir_all(&directory).unwrap();
                    let path = directory.join("secret.md");
                    fs::write(&path, "excluded source").unwrap();
                    excluded_paths.push(path);
                }
                let outside = temporary.path().join("outside.md");
                fs::write(&outside, "outside the selected root").unwrap();
                std::os::unix::fs::symlink(&outside, root.join("linked.md")).unwrap();

                let source = SourceRoot::open(fs::canonicalize(&root).unwrap()).unwrap();
                let observed = source.observe(&cx, &discovery).unwrap();
                let included = source.path.join("src/main.rs");
                assert_eq!(observed.stamps.keys().collect::<Vec<_>>(), [&included]);
                assert_eq!(
                    observed.classes[&included],
                    IngestionClass::FullSemanticLexical
                );
                assert_eq!(
                    observed
                        .directories
                        .keys()
                        .map(|path| path.strip_prefix(&source.path).unwrap())
                        .collect::<Vec<_>>(),
                    [Path::new(""), Path::new("nested"), Path::new("src")],
                    "excluded descendant directories must be pruned: {ancestor}"
                );
                for path in excluded_paths {
                    fs::write(path, "changed excluded source content").unwrap();
                }
                assert_eq!(
                    source.observe(&cx, &discovery).unwrap(),
                    observed,
                    "excluded edits must not change the observation: {ancestor}"
                );
                fs::write(&included, "fn changed() {}\n").unwrap();
                assert_ne!(
                    source.observe(&cx, &discovery).unwrap(),
                    observed,
                    "{ancestor}"
                );
                assert_eq!(
                    fs::read_to_string(outside).unwrap(),
                    "outside the selected root"
                );
            }
        });
    }

    #[test]
    fn complete_watch_observation_applies_file_policies_only_to_files() {
        use crate::config::TextSelectionMode;

        run_test_with_cx(|cx| async move {
            let fixture = tempfile::tempdir().unwrap();
            let source = SourceRoot::open(fs::canonicalize(fixture.path()).unwrap()).unwrap();
            fs::create_dir(source.path.join(".git")).unwrap();
            fs::write(source.path.join(".gitignore"), "ignored.md\n").unwrap();
            let mut expected = BTreeSet::new();
            for directory in ["archive.zip", "logs", "src"] {
                let parent = source.path.join(directory);
                fs::create_dir_all(parent.join("target")).unwrap();
                let document = parent.join("notes.md");
                fs::write(&document, "searchable source").unwrap();
                expected.insert(document);
                for rejected in ["blocked.zip", "ignored.md", "target/private.md"] {
                    fs::write(parent.join(rejected), "excluded source").unwrap();
                }
            }
            for mode in [TextSelectionMode::Blocklist, TextSelectionMode::Allowlist] {
                let discovery = DiscoveryConfig {
                    text_selection_mode: mode,
                    ..DiscoveryConfig::default()
                };
                let before = source.observe(&cx, &discovery).unwrap();
                assert_eq!(
                    before.stamps.keys().cloned().collect::<BTreeSet<_>>(),
                    expected,
                    "directory names must not apply file-only rules in {mode:?} mode"
                );
                for directory in ["archive.zip", "logs", "src"] {
                    assert!(
                        before
                            .directories
                            .contains_key(&source.path.join(directory))
                    );
                    assert!(
                        !before
                            .directories
                            .contains_key(&source.path.join(directory).join("target"))
                    );
                }
                for path in &expected {
                    let mut changes = Changes::default();
                    changes.record(Instant::now(), false);
                    changes.record_path(path);
                    assert!(touches_observed_files(
                        changes.dirty.as_ref().unwrap(),
                        &before,
                        Some(&before)
                    ));
                }
                let changed = source.path.join("archive.zip/notes.md");
                let mut text = fs::read_to_string(&changed).unwrap();
                text.push_str(" changed source");
                fs::write(changed, text).unwrap();
                assert_ne!(source.observe(&cx, &discovery).unwrap(), before);
            }
        });
    }

    #[test]
    fn complete_watch_root_replacement_is_not_an_empty_authoritative_source() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("source");
        fs::create_dir(&path).unwrap();
        let source = SourceRoot::open(path.clone()).unwrap();
        fs::rename(&path, directory.path().join("old-source")).unwrap();
        fs::create_dir(&path).unwrap();
        assert!(source.check().is_err());
    }

    #[test]
    fn complete_watch_directory_hint_covers_current_and_renamed_subtrees_not_siblings() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let source = SourceRoot::open(fs::canonicalize(directory.path()).unwrap()).unwrap();
            let nested = source.path.join("nested");
            fs::create_dir(&nested).unwrap();
            fs::write(nested.join("alpha.md"), "sharedtoken directory fixture").unwrap();
            let before = source.observe(&cx, &DiscoveryConfig::default()).unwrap();
            let mut changes = Changes::default();
            changes.record(Instant::now(), false);
            changes.record_path(&nested);
            let hint = changes.dirty.as_ref().unwrap();
            assert!(touches_observed_files(hint, &before, None));
            fs::rename(&nested, source.path.join("renamed")).unwrap();
            let after = source.observe(&cx, &DiscoveryConfig::default()).unwrap();
            assert!(touches_observed_files(hint, &after, Some(&before)));
            assert!(!touches_observed_files(hint, &after, None));
            let mut sibling = Changes::default();
            sibling.record(Instant::now(), false);
            sibling.record_path(&source.path.join("nested-sibling"));
            assert!(!touches_observed_files(
                sibling.dirty.as_ref().unwrap(),
                &after,
                Some(&before)
            ));
        });
    }

    #[test]
    fn complete_watch_overlap_preflight_creates_nothing() {
        let directory = tempfile::tempdir().unwrap();
        let source = fs::canonicalize(directory.path()).unwrap();
        let nested = source.join("store");
        assert!(resolve_watch_store(&source, &nested).is_err());
        assert!(!nested.exists());
        assert!(resolve_watch_store(&nested, &source).is_err());
        // Beneath a hidden directory of the source, a store is accepted.
        let hidden = source.join(".frankensearch");
        assert_eq!(resolve_watch_store(&source, &hidden).unwrap(), hidden);
        assert!(!hidden.exists());
    }

    #[test]
    fn complete_watch_drops_only_the_stores_own_events() {
        let store = Path::new("/work/source/.frankensearch");
        let event = |paths: &[&str]| {
            paths.iter().fold(
                Event::new(EventKind::Modify(ModifyKind::Data(DataChange::Content))),
                |event, path| event.add_path(PathBuf::from(path)),
            )
        };
        let own = "/work/source/.frankensearch/generations/g1/manifest.json";
        assert!(is_store_event(&event(&[own]), store));
        assert!(!is_store_event(&event(&["/work/source/a.md"]), store));
        assert!(!is_store_event(&event(&[own, "/work/source/a.md"]), store));
        // A sibling sharing the store's name as a string prefix is a source.
        assert!(!is_store_event(
            &event(&["/work/source/.frankensearch-notes.md"]),
            store
        ));
        assert!(!is_store_event(&event(&[]), store));
        assert!(!is_store_event(
            &event(&[own]).set_flag(Flag::Rescan),
            store
        ));
    }

    #[test]
    fn complete_watch_observation_detects_same_size_same_mtime_atomic_saves() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let source = SourceRoot::open(fs::canonicalize(directory.path()).unwrap()).unwrap();
            let path = source.path.join("alpha.md");
            fs::write(&path, "first").unwrap();
            let modified = fs::metadata(&path).unwrap().modified().unwrap();
            let discovery = DiscoveryConfig::default();
            let before = source.observe(&cx, &discovery).unwrap();
            let replacement = source.path.join("replacement.tmp");
            fs::write(&replacement, "other").unwrap();
            File::options()
                .write(true)
                .open(&replacement)
                .unwrap()
                .set_times(fs::FileTimes::new().set_modified(modified))
                .unwrap();
            fs::rename(&replacement, &path).unwrap();
            let after = source.observe(&cx, &discovery).unwrap();
            assert_eq!(before.stamps.len(), 1);
            assert_eq!(after.stamps.len(), 1);
            assert_ne!(before, after);
        });
    }

    #[test]
    fn complete_watch_cancelled_discovery_never_reports_an_empty_scan() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let source = SourceRoot::open(fs::canonicalize(directory.path()).unwrap()).unwrap();
            cx.set_cancel_requested(true);
            assert!(matches!(
                source.observe(&cx, &DiscoveryConfig::default()),
                Err(SearchError::Cancelled { .. })
            ));
        });
    }

    #[test]
    fn complete_watch_cancellation_mid_listing_never_returns_partial_membership() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            for name in ["alpha.md", "beta.md", "gamma.md"] {
                fs::write(directory.path().join(name), "source content").unwrap();
            }
            let source = SourceRoot::open(fs::canonicalize(directory.path()).unwrap()).unwrap();
            let mut visited = 0;
            let error = source
                .observe_with_entry_check(&cx, &DiscoveryConfig::default(), |_| {
                    visited += 1;
                    cx.set_cancel_requested(true);
                    Ok(())
                })
                .unwrap_err();
            assert!(matches!(error, SearchError::Cancelled { .. }));
            assert_eq!(
                visited, 1,
                "stop inside a flat listing, not after traversal"
            );
            cx.set_cancel_requested(false);
            assert_eq!(
                source
                    .observe(&cx, &DiscoveryConfig::default())
                    .unwrap()
                    .stamps
                    .len(),
                3
            );
        });
    }

    #[test]
    fn complete_watch_unreadable_entry_preserves_original_error_not_partial_membership() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            fs::write(directory.path().join("alpha.md"), "source content").unwrap();
            let source = SourceRoot::open(fs::canonicalize(directory.path()).unwrap()).unwrap();
            let error = source
                .observe_with_entry_check(&cx, &DiscoveryConfig::default(), |_| {
                    Err(std::io::Error::new(
                        std::io::ErrorKind::PermissionDenied,
                        "injected denied entry",
                    )
                    .into())
                })
                .unwrap_err();
            assert!(matches!(error, SearchError::Io(source)
                if source.kind() == std::io::ErrorKind::PermissionDenied
                    && source.to_string().contains("injected denied entry")));

            std::os::unix::fs::symlink(directory.path(), directory.path().join("loop")).unwrap();
            let discovery = DiscoveryConfig {
                follow_symlinks: true,
                ..DiscoveryConfig::default()
            };
            let error = source.observe(&cx, &discovery).unwrap_err();
            assert!(!is_source_changed(&error), "{error:?}");
            assert!(matches!(error, SearchError::SubsystemError { source, .. }
                if source.downcast_ref::<ignore::Error>()
                    .is_some_and(|error| error.io_error().is_none())));
        });
    }

    #[test]
    fn complete_watch_directory_mutation_mid_listing_refuses_the_observation() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let root = directory.path().join("source");
            fs::create_dir(&root).unwrap();
            fs::write(root.join("alpha.md"), "source content").unwrap();
            let source = SourceRoot::open(fs::canonicalize(&root).unwrap()).unwrap();
            let mut replaced = false;
            let error = source
                .observe_with_entry_check(&cx, &DiscoveryConfig::default(), |_| {
                    if !replaced {
                        fs::rename(&root, directory.path().join("retained-original"))?;
                        fs::create_dir(&root)?;
                        fs::write(root.join("alpha.md"), "replacement source")?;
                        replaced = true;
                    }
                    Ok(())
                })
                .unwrap_err();
            assert!(replaced);
            assert!(is_source_changed(&error));
            assert!(
                directory
                    .path()
                    .join("retained-original/alpha.md")
                    .is_file()
            );
        });
    }

    #[test]
    fn complete_watch_native_registration_observes_an_actual_write() {
        let directory = tempfile::tempdir().unwrap();
        let changes = Arc::new(Mutex::new(Changes::default()));
        let sink = Arc::clone(&changes);
        let mut watcher = notify::recommended_watcher(move |result| {
            record_notification(&sink, result, Instant::now());
        })
        .unwrap();
        watcher
            .watch(directory.path(), RecursiveMode::Recursive)
            .unwrap();
        fs::write(directory.path().join("alpha.md"), "native notification").unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            check_backend(&changes).unwrap();
            if lock_changes(&changes).unwrap().dirty.is_some() {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "native watcher produced no write notification"
            );
            std::thread::sleep(Duration::from_millis(10));
        }
    }
}

#[cfg(all(test, not(feature = "embedded-models")))]
mod lifecycle_tests {
    use super::*;
    use crate::generation_store::{COMPLETE_GENERATION_POINTER, CompleteGenerationStore};
    use crate::{CliCommand, CliInput, FsfsConfig};
    use asupersync::test_utils::run_test_with_cx;

    fn fixture(parent: &Path) -> (FsfsRuntime, PathBuf, PathBuf) {
        let source = parent.join("source");
        let root = parent.join("store");
        fs::create_dir(&source).unwrap();
        fs::write(source.join("alpha.md"), "sharedtoken alpha document").unwrap();
        let mut config = FsfsConfig::default();
        "{index_dir}/catalog.sqlite".clone_into(&mut config.storage.db_path);
        config.indexing.offline = true;
        config.indexing.quality_model.clear();
        config.search.fast_only = true;
        config.search.rerank = false;
        let input = CliInput {
            command: CliCommand::Watch,
            target_path: Some(source.clone()),
            index_dir: Some(root.clone()),
            quiet: true,
            format: OutputFormat::Jsonl,
            ..CliInput::default()
        };
        (FsfsRuntime::new(config).with_cli_input(input), source, root)
    }

    async fn publish_tick(session: &mut CompleteWatchSession, cx: &Cx) -> PublishedGeneration {
        // Inject the same coalescing hint used by the native callback. This
        // controls the scheduling boundary; indexing/admission remain real.
        for _ in 0..=MAX_UNSTABLE_BUILDS {
            let now = Instant::now();
            lock_changes(&session.changes).unwrap().record(now, false);
            if let Some(publication) = session.advance(cx, now + MAX_DEBOUNCE).await.unwrap() {
                return require_durable_publication(publication).unwrap();
            }
        }
        panic!("no publication after bounded settling attempts") // ubs:ignore — cfg(test) bounded wait must fail when publication never occurs.
    }

    fn controlled_notifications(session: &mut CompleteWatchSession) {
        let CompleteWatchSession {
            _watcher: watcher,
            source,
            ..
        } = &mut *session;
        watcher.unwatch(&source.path).unwrap();
        // The old callback retains its old state until it is dropped. Tests
        // inject hints into the same owning-lane state without backend timing.
        session.changes = Arc::new(Mutex::new(Changes::default()));
    }

    fn pause_after_races(session: &mut CompleteWatchSession, now: Instant) {
        // Each lost race had consumed the hint that started its attempt.
        let alpha = session.source.path.join("alpha.md");
        for attempt in 1..=MAX_UNSTABLE_BUILDS {
            let consumed = DirtyWindow {
                first: now,
                last: now,
                force_rebuild: false,
                paths: BTreeSet::from([alpha.clone()]),
            };
            session
                .record_unstable_source(now, Some(&consumed))
                .unwrap();
            assert_eq!(session.settling.is_some(), attempt == MAX_UNSTABLE_BUILDS);
        }
    }

    fn candidate_count(root: &Path) -> usize {
        fs::read_dir(root.join("generations")).unwrap().count()
    }

    #[test]
    fn complete_watch_startup_refuses_a_different_source_root_without_allocating() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let (mut runtime, source, root) = fixture(directory.path());
            runtime.config.pressure.degradation_override =
                crate::config::DegradationOverrideMode::ForceLexicalOnly;
            let first = require_durable_publication(
                runtime
                    .rebuild_retained_generation(&cx, &root)
                    .await
                    .unwrap(),
            )
            .unwrap();
            let mut pinned = runtime.open_retained_search(&cx, &root).await.unwrap();
            let before = fs::read(root.join(COMPLETE_GENERATION_POINTER)).unwrap();
            let allocated = candidate_count(&root);

            let other = directory.path().join("other-source");
            fs::create_dir(&other).unwrap();
            // The same relative ID must never silently change its source.
            fs::write(
                other.join("alpha.md"),
                "otherrootmarker replacement document",
            )
            .unwrap();
            let mut input = runtime.cli_input.clone();
            input.target_path = Some(other);
            let other_runtime = runtime.clone().with_cli_input(input);
            let mut session = CompleteWatchSession::open(&other_runtime, &cx, &root).unwrap();
            controlled_notifications(&mut session);
            let error = Box::pin(session.attempt(&cx, true, None))
                .await
                .unwrap_err();
            assert!(
                matches!(&error, SearchError::InvalidConfig { field, reason, .. }
                if field == "cli.index.target"
                    && reason.contains(source.to_str().unwrap())
                    && reason.contains("--full")),
                "{error}"
            );
            assert!(session.baseline.is_none());
            assert!(session.publication.is_none());
            assert_eq!(candidate_count(&root), allocated);
            assert_eq!(
                fs::read(root.join(COMPLETE_GENERATION_POINTER)).unwrap(),
                before
            );
            assert_eq!(
                CompleteGenerationStore::open(&cx, &root)
                    .unwrap()
                    .active(&cx)
                    .unwrap(),
                Some(first.clone())
            );
            let mut fresh = runtime.open_retained_search(&cx, &root).await.unwrap();
            assert_eq!(
                fresh
                    .search(&cx, "sharedtoken", 10)
                    .await
                    .unwrap()
                    .last()
                    .unwrap()
                    .hits
                    .len(),
                1
            );
            assert!(
                fresh
                    .search(&cx, "otherrootmarker", 10)
                    .await
                    .unwrap()
                    .last()
                    .unwrap()
                    .hits
                    .is_empty()
            );
            assert_eq!(pinned.generation(), &first);
            assert_eq!(
                pinned
                    .search(&cx, "sharedtoken", 10)
                    .await
                    .unwrap()
                    .last()
                    .unwrap()
                    .hits
                    .len(),
                1
            );
        });
    }

    #[test]
    fn complete_watch_file_policy_directories_publish_edits_and_preserve_old_readers() {
        use crate::config::{DegradationOverrideMode, TextSelectionMode};

        run_test_with_cx(|cx| async move {
            for mode in [TextSelectionMode::Blocklist, TextSelectionMode::Allowlist] {
                let directory = tempfile::tempdir().unwrap();
                let (runtime, source, root) = fixture(directory.path());
                let mut config = runtime.config.clone();
                config.discovery.text_selection_mode = mode;
                config.pressure.degradation_override = DegradationOverrideMode::ForceLexicalOnly;
                let runtime = FsfsRuntime::new(config).with_cli_input(runtime.cli_input);
                let mut paths = Vec::new();
                for name in ["archive.zip", "logs", "src"] {
                    let parent = source.join(name);
                    fs::create_dir(&parent).unwrap();
                    let path = parent.join("notes.md");
                    fs::write(&path, "beforetoken original searchable document").unwrap();
                    paths.push(path);
                }
                let mut session = CompleteWatchSession::open(&runtime, &cx, &root).unwrap();
                controlled_notifications(&mut session);
                let first = publish_tick(&mut session, &cx).await;
                let mut pinned = runtime.open_retained_search(&cx, &root).await.unwrap();
                assert_eq!(
                    pinned
                        .search(&cx, "beforetoken", 10)
                        .await
                        .unwrap()
                        .last()
                        .unwrap()
                        .hits
                        .len(),
                    paths.len(),
                    "the ordinary indexer admits every nested source"
                );
                for (index, path) in paths.iter().enumerate() {
                    fs::write(
                        path,
                        "aftertoken updated searchable document with new bytes",
                    )
                    .unwrap();
                    let now = Instant::now();
                    {
                        let mut changes = lock_changes(&session.changes).unwrap();
                        changes.record(now, false);
                        changes.record_path(path);
                    }
                    let publication = session
                        .advance(&cx, now + DEBOUNCE)
                        .await
                        .unwrap()
                        .expect("an admitted nested source edit must publish");
                    let selected = require_durable_publication(publication).unwrap();
                    assert_ne!(selected, first);
                    let mut fresh = runtime.open_retained_search(&cx, &root).await.unwrap();
                    assert_eq!(
                        fresh
                            .search(&cx, "aftertoken", 10)
                            .await
                            .unwrap()
                            .last()
                            .unwrap()
                            .hits
                            .len(),
                        index + 1,
                        "edited nested documents must be searchable in {mode:?} mode"
                    );
                    assert_eq!(
                        fresh
                            .search(&cx, "beforetoken", 10)
                            .await
                            .unwrap()
                            .last()
                            .unwrap()
                            .hits
                            .len(),
                        paths.len() - index - 1,
                        "superseded nested content must disappear from new readers"
                    );
                }
                assert_eq!(pinned.generation(), &first);
                assert_eq!(
                    pinned
                        .search(&cx, "beforetoken", 10)
                        .await
                        .unwrap()
                        .last()
                        .unwrap()
                        .hits
                        .len(),
                    paths.len(),
                    "the old retained generation keeps its original nested content"
                );
            }
        });
    }

    #[test]
    fn complete_watch_followed_directory_aliases_reconcile_each_searchable_path() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let (mut runtime, source, root) = fixture(directory.path());
            runtime.config.discovery.follow_symlinks = true;
            runtime.config.pressure.degradation_override =
                crate::config::DegradationOverrideMode::ForceLexicalOnly;
            let shared = directory.path().join("shared");
            fs::create_dir(&shared).unwrap();
            for name in ["left", "right"] {
                std::os::unix::fs::symlink(&shared, source.join(name)).unwrap();
                fs::write(shared.join(format!("{name}.md")), "originaltoken").unwrap();
            }
            fs::write(source.join(".ignore"), "/left/right.md\n/right/left.md\n").unwrap();
            let mut session = CompleteWatchSession::open(&runtime, &cx, &root).unwrap();
            controlled_notifications(&mut session);
            let first = publish_tick(&mut session, &cx).await;
            let mut pinned = runtime.open_retained_search(&cx, &root).await.unwrap();
            let original = pinned.search(&cx, "originaltoken", 10).await.unwrap();
            let hits = &original.last().unwrap().hits;
            assert_eq!(hits.len(), 2);
            for name in ["left", "right"] {
                let path = format!("{name}/{name}.md");
                assert!(hits.iter().any(|hit| hit.path.ends_with(&path)));
                let token = format!("{name}replacementtoken");
                fs::write(shared.join(format!("{name}.md")), &token).unwrap();
                // Only this spelling admits the edited file. Poll without a
                // native hint as the target lies outside the watched root.
                let deadline = session.last_reconcile + RECONCILE_INTERVAL;
                let publication = session.advance(&cx, deadline).await.unwrap().unwrap();
                require_durable_publication(publication).unwrap();
                let mut fresh = runtime.open_retained_search(&cx, &root).await.unwrap();
                let result = fresh.search(&cx, &token, 10).await.unwrap();
                let hits = &result.last().unwrap().hits;
                assert_eq!(hits.len(), 1);
                assert!(hits[0].path.ends_with(&path));
            }
            assert_eq!(pinned.generation(), &first);
            assert_eq!(
                pinned
                    .search(&cx, "originaltoken", 10)
                    .await
                    .unwrap()
                    .last()
                    .unwrap()
                    .hits
                    .len(),
                2
            );
        });
    }

    #[test]
    fn complete_watch_followed_store_aliases_are_excluded_from_discovery_and_search() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let (mut runtime, source, _) = fixture(directory.path());
            runtime.config.discovery.follow_symlinks = true;
            runtime.config.pressure.degradation_override =
                crate::config::DegradationOverrideMode::ForceLexicalOnly;
            let parent = directory.path().join("indices");
            let store = parent.join("index");
            fs::create_dir_all(&store).unwrap();
            fs::write(store.join("artifact.md"), "generatedtoken").unwrap();
            fs::write(parent.join("manual.md"), "realmanualtoken").unwrap();
            for (link, target) in [
                ("artifact.md", store.join("artifact.md")),
                ("store", store.clone()),
                ("via-parent", parent),
            ] {
                std::os::unix::fs::symlink(target, source.join(link)).unwrap();
            }
            runtime.cli_input.index_dir = Some(store.clone());
            let mut session = CompleteWatchSession::open(&runtime, &cx, &store).unwrap();
            controlled_notifications(&mut session);
            let observed = session
                .source
                .observe(&cx, &runtime.config.discovery)
                .unwrap();
            assert_eq!(
                observed.stamps.keys().cloned().collect::<Vec<_>>(),
                [source.join("alpha.md"), source.join("via-parent/manual.md")]
            );
            publish_tick(&mut session, &cx).await;
            let mut reader = runtime.open_retained_search(&cx, &store).await.unwrap();
            assert!(
                reader
                    .search(&cx, "generatedtoken", 10)
                    .await
                    .unwrap()
                    .last()
                    .unwrap()
                    .hits
                    .is_empty()
            );
            let result = reader.search(&cx, "realmanualtoken", 10).await.unwrap();
            let hits = &result.last().unwrap().hits;
            assert_eq!(hits.len(), 1);
            assert!(hits[0].path.ends_with("via-parent/manual.md"));
            // Writes inside the actual store must not retrigger the watcher,
            // including when a source notification names an exposed alias.
            fs::write(store.join("artifact.md"), "changedgeneratedtoken").unwrap();
            let now = Instant::now();
            {
                let mut changes = lock_changes(&session.changes).unwrap();
                changes.record(now, false);
                changes.record_path(&source.join("artifact.md"));
            }
            assert!(
                session
                    .advance(&cx, now + DEBOUNCE)
                    .await
                    .unwrap()
                    .is_none()
            );
        });
    }

    #[test]
    fn complete_watch_pressure_preserves_dirty_work_and_resumes_without_an_event() {
        use crate::pressure_sensing::PressureSample;

        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let (mut runtime, source, root) = fixture(directory.path());
            runtime.config.pressure.ewma_alpha_per_mille = 1_000;
            runtime.config.pressure.anti_flap_readings = 1;
            runtime.config.pressure.sample_interval_ms = 60_000;
            let mut session = CompleteWatchSession::open(&runtime, &cx, &root).unwrap();
            controlled_notifications(&mut session);
            // Control the initial admission sample too: a busy host must not
            // pause the baseline publication before this test injects pressure.
            let mut sample = PressureSample {
                cpu_pct: 0.0,
                rss_bytes: 0,
                io_read_bytes: 0,
                io_write_bytes: 0,
                io_counters_available: true,
                load_avg_1m: Some(0.0),
            };
            session.pressure.observe(&sample, Instant::now());
            let before = publish_tick(&mut session, &cx).await;
            let mut pinned = runtime.open_retained_search(&cx, &root).await.unwrap();
            let before_bytes = fs::read(before.path().join("FSFS-BUNDLE.json")).unwrap();
            let allocated = candidate_count(&root);
            let now = Instant::now();
            sample.cpu_pct = 100.0;
            session.pressure.observe(&sample, now);
            assert!(session.pressure.paused());
            fs::write(source.join("beta.md"), "sharedtoken beta after pressure").unwrap();
            lock_changes(&session.changes).unwrap().record(now, false);
            assert!(
                session
                    .advance(&cx, now + MAX_DEBOUNCE)
                    .await
                    .unwrap()
                    .is_none()
            );
            assert_eq!(candidate_count(&root), allocated);
            assert!(lock_changes(&session.changes).unwrap().dirty.is_some());
            assert_eq!(
                CompleteGenerationStore::open(&cx, &root)
                    .unwrap()
                    .active(&cx)
                    .unwrap(),
                Some(before.clone())
            );

            cx.set_cancel_requested(true);
            let cancelled = session.advance(&cx, now + MAX_DEBOUNCE).await;
            cx.set_cancel_requested(false);
            assert!(matches!(cancelled, Err(SearchError::Cancelled { .. })));
            assert!(lock_changes(&session.changes).unwrap().dirty.is_some());
            assert_eq!(candidate_count(&root), allocated);

            // No new notification: recovery must consume the original owed hint.
            sample.cpu_pct = 0.0;
            session
                .pressure
                .observe(&sample, now + Duration::from_secs(1));
            assert!(!session.pressure.paused());
            let after = require_durable_publication(
                session
                    .advance(&cx, now + MAX_DEBOUNCE)
                    .await
                    .unwrap()
                    .unwrap(),
            )
            .unwrap();
            assert_ne!(before, after);
            assert!(lock_changes(&session.changes).unwrap().dirty.is_none());
            let mut fresh = runtime.open_retained_search(&cx, &root).await.unwrap();
            assert_eq!(
                fresh
                    .search(&cx, "sharedtoken", 10)
                    .await
                    .unwrap()
                    .last()
                    .unwrap()
                    .hits
                    .len(),
                2
            );
            assert_eq!(
                pinned
                    .search(&cx, "sharedtoken", 10)
                    .await
                    .unwrap()
                    .last()
                    .unwrap()
                    .hits
                    .len(),
                1
            );
            assert_eq!(
                fs::read(before.path().join("FSFS-BUNDLE.json")).unwrap(),
                before_bytes
            );
        });
    }

    #[test]
    fn complete_watch_storage_emergency_preserves_initial_work_and_cancellation() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let (mut runtime, source, root) = fixture(directory.path());
            runtime.config.storage.disk_budget_bytes = Some(0);
            runtime.config.storage.storage_pressure_emergency = true;
            let mut session = CompleteWatchSession::open(&runtime, &cx, &root).unwrap();
            controlled_notifications(&mut session);
            let now = Instant::now();
            let previous_reconcile = session.last_reconcile;
            let alpha = source.join("alpha.md");
            {
                let mut changes = lock_changes(&session.changes).unwrap();
                changes.record(now, false);
                changes.record_path(&alpha);
            }

            assert!(
                session
                    .advance(&cx, now + MAX_DEBOUNCE)
                    .await
                    .unwrap()
                    .is_none()
            );
            assert!(
                !root.exists(),
                "emergency admission must not create a store"
            );
            assert!(session.baseline.is_none());
            assert!(session.publication.is_none());
            assert_eq!(session.last_reconcile, previous_reconcile);
            assert_eq!(
                lock_changes(&session.changes)
                    .unwrap()
                    .dirty
                    .as_ref()
                    .unwrap()
                    .paths,
                BTreeSet::from([alpha])
            );

            cx.set_cancel_requested(true);
            let cancelled = session.advance(&cx, now + RECONCILE_INTERVAL).await;
            cx.set_cancel_requested(false);
            assert!(matches!(cancelled, Err(SearchError::Cancelled { .. })));
            assert!(lock_changes(&session.changes).unwrap().dirty.is_some());
            assert!(!root.exists());
        });
    }

    #[test]
    fn complete_watch_storage_pressure_counts_unselected_generations_and_resumes() {
        use crate::pressure_sensing::PressureSample;

        run_test_with_cx(|cx| async move {
            const BUDGET: u64 = 64 * 1024 * 1024;
            const SAMPLE_INTERVAL: Duration = Duration::from_secs(60);
            let directory = tempfile::tempdir().unwrap();
            let (mut runtime, source, root) = fixture(directory.path());
            runtime.config.storage.disk_budget_bytes = Some(BUDGET);
            runtime.config.pressure.ewma_alpha_per_mille = 1_000;
            runtime.config.pressure.anti_flap_readings = 1;
            runtime.config.pressure.sample_interval_ms = 60_000;
            let mut session = CompleteWatchSession::open(&runtime, &cx, &root).unwrap();
            controlled_notifications(&mut session);
            session.pressure.observe(
                &PressureSample {
                    cpu_pct: 0.0,
                    rss_bytes: 0,
                    io_read_bytes: 0,
                    io_write_bytes: 0,
                    io_counters_available: true,
                    load_avg_1m: Some(0.0),
                },
                Instant::now(),
            );
            let before = publish_tick(&mut session, &cx).await;
            let before_bytes = fs::read(before.path().join("FSFS-BUNDLE.json")).unwrap();
            let mut pinned = runtime.open_retained_search(&cx, &root).await.unwrap();
            let previous_reconcile = session.last_reconcile;

            // An abandoned candidate consumes the store budget even though the
            // selected bundle is small. Sparse length keeps this test bounded.
            let store = CompleteGenerationStore::open(&cx, &root).unwrap();
            let staged = store.begin(&cx).unwrap();
            let ballast = File::create(staged.path().join("pressure.bin")).unwrap();
            ballast.set_len(BUDGET * 2).unwrap();
            drop(staged);
            let allocated = candidate_count(&root);
            let beta_path = source.join("beta.md");
            fs::write(&beta_path, "sharedtoken beta after disk pressure").unwrap();
            let now = previous_reconcile.max(Instant::now()) + Duration::from_secs(1);
            {
                let mut changes = lock_changes(&session.changes).unwrap();
                changes.record(now, false);
                changes.record_path(&beta_path);
            }
            let paused_at = now + MAX_DEBOUNCE;
            assert!(session.advance(&cx, paused_at).await.unwrap().is_none());
            assert_eq!(candidate_count(&root), allocated);
            assert_eq!(session.last_reconcile, previous_reconcile);
            assert_eq!(session.unstable_builds, 0);
            assert_eq!(store.active(&cx).unwrap(), Some(before.clone()));
            assert_eq!(
                lock_changes(&session.changes)
                    .unwrap()
                    .dirty
                    .as_ref()
                    .unwrap()
                    .paths,
                BTreeSet::from([beta_path])
            );

            // No new event accompanies relief. Early polls retain the sampled
            // pause; the configured deadline admits the original owed edit.
            ballast.set_len(0).unwrap();
            let early = (paused_at + SAMPLE_INTERVAL)
                .checked_sub(Duration::from_millis(1))
                .unwrap();
            assert!(session.advance(&cx, early).await.unwrap().is_none());
            assert_eq!(candidate_count(&root), allocated);
            assert_eq!(session.last_reconcile, previous_reconcile);
            let after = require_durable_publication(
                session
                    .advance(&cx, paused_at + SAMPLE_INTERVAL)
                    .await
                    .unwrap()
                    .unwrap(),
            )
            .unwrap();
            assert_ne!(before, after);
            assert!(lock_changes(&session.changes).unwrap().dirty.is_none());
            let mut fresh = runtime.open_retained_search(&cx, &root).await.unwrap();
            assert_eq!(
                fresh
                    .search(&cx, "sharedtoken", 10)
                    .await
                    .unwrap()
                    .last()
                    .unwrap()
                    .hits
                    .len(),
                2
            );
            assert_eq!(
                pinned
                    .search(&cx, "sharedtoken", 10)
                    .await
                    .unwrap()
                    .last()
                    .unwrap()
                    .hits
                    .len(),
                1
            );
            assert_eq!(pinned.generation(), &before);
            assert_eq!(
                fs::read(before.path().join("FSFS-BUNDLE.json")).unwrap(),
                before_bytes
            );
        });
    }

    #[test]
    fn complete_watch_storage_growth_after_cached_admission_restores_pending_work() {
        use crate::pressure_sensing::PressureSample;

        run_test_with_cx(|cx| async move {
            const BUDGET: u64 = 64 * 1024 * 1024;
            const SAMPLE_INTERVAL: Duration = Duration::from_secs(60);
            let directory = tempfile::tempdir().unwrap();
            let (mut runtime, source, root) = fixture(directory.path());
            runtime.config.storage.disk_budget_bytes = Some(BUDGET);
            runtime.config.pressure.ewma_alpha_per_mille = 1_000;
            runtime.config.pressure.anti_flap_readings = 1;
            runtime.config.pressure.sample_interval_ms = 60_000;
            let mut session = CompleteWatchSession::open(&runtime, &cx, &root).unwrap();
            controlled_notifications(&mut session);
            session.pressure.observe(
                &PressureSample {
                    cpu_pct: 0.0,
                    rss_bytes: 0,
                    io_read_bytes: 0,
                    io_write_bytes: 0,
                    io_counters_available: true,
                    load_avg_1m: Some(0.0),
                },
                Instant::now(),
            );
            let before = publish_tick(&mut session, &cx).await;
            let previous_reconcile = session.last_reconcile;
            let sampled_at = previous_reconcile.max(Instant::now()) + Duration::from_secs(1);
            // Seed a valid low-usage cache on an idle tick. The later hint is
            // due before that sample expires, so only fresh write admission
            // can detect the intervening growth.
            assert!(session.advance(&cx, sampled_at).await.unwrap().is_none());
            let ballast = File::create(root.join("pressure.bin")).unwrap();
            ballast.set_len(BUDGET * 2).unwrap();
            let allocated = candidate_count(&root);
            let beta_path = source.join("beta.md");
            fs::write(&beta_path, "sharedtoken beta after fresh admission").unwrap();
            let event_at = sampled_at + Duration::from_secs(1);
            {
                let mut changes = lock_changes(&session.changes).unwrap();
                changes.record(event_at, false);
                changes.record_path(&beta_path);
            }
            assert!(
                session
                    .advance(&cx, event_at + DEBOUNCE)
                    .await
                    .unwrap()
                    .is_none()
            );
            assert_eq!(candidate_count(&root), allocated);
            assert_eq!(session.last_reconcile, previous_reconcile);
            assert_eq!(session.unstable_builds, 0);
            assert_eq!(session.publication.as_ref(), Some(&before));
            let paused_at = {
                let changes = lock_changes(&session.changes).unwrap();
                let pending = changes.dirty.as_ref().unwrap();
                assert_eq!(pending.first, event_at);
                assert_eq!(pending.paths, BTreeSet::from([beta_path]));
                assert!(!pending.force_rebuild);
                let restored_at = pending.last;
                drop(changes);
                restored_at
            };

            // The typed rejection itself refreshes the pause cache and retains
            // the consumed path; retrying does not need a source-race counter
            // or another notification after storage becomes available.
            ballast.set_len(0).unwrap();
            let early = (paused_at + SAMPLE_INTERVAL)
                .checked_sub(Duration::from_millis(1))
                .unwrap();
            assert!(session.advance(&cx, early).await.unwrap().is_none());
            assert_eq!(candidate_count(&root), allocated);
            let after = require_durable_publication(
                session
                    .advance(&cx, paused_at + SAMPLE_INTERVAL)
                    .await
                    .unwrap()
                    .unwrap(),
            )
            .unwrap();
            assert_ne!(before, after);
            assert!(lock_changes(&session.changes).unwrap().dirty.is_none());
            let mut fresh = runtime.open_retained_search(&cx, &root).await.unwrap();
            assert_eq!(
                fresh
                    .search(&cx, "sharedtoken", 10)
                    .await
                    .unwrap()
                    .last()
                    .unwrap()
                    .hits
                    .len(),
                2
            );
        });
    }

    #[test]
    fn complete_watch_hot_source_pauses_allocations_then_catches_up_without_an_event() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let (runtime, _, root) = fixture(directory.path());
            let mut session = CompleteWatchSession::open(&runtime, &cx, &root).unwrap();
            controlled_notifications(&mut session);
            let before = publish_tick(&mut session, &cx).await;
            let mut pinned = runtime.open_retained_search(&cx, &root).await.unwrap();
            let allocated = candidate_count(&root);
            pause_after_races(&mut session, Instant::now());

            for revision in 0..5 {
                let now = session.settling.as_ref().unwrap().next_probe;
                let beta_path = session.source.path.join("beta.md");
                fs::write(&beta_path, format!("sharedtoken beta revision {revision}")).unwrap();
                {
                    let mut changes = lock_changes(&session.changes).unwrap();
                    changes.record(now, false);
                    changes.record_path(&beta_path);
                }
                assert!(session.advance(&cx, now).await.unwrap().is_none());
                assert!(session.settling.as_ref().unwrap().observation.is_none());
                assert_eq!(candidate_count(&root), allocated);
                assert_eq!(
                    CompleteGenerationStore::open(&cx, &root)
                        .unwrap()
                        .active(&cx)
                        .unwrap(),
                    Some(before.clone())
                );
            }
            // No event after the source settles. The paused state itself owes
            // a catch-up publication, and still uses the real retained builder.
            let now = session.settling.as_ref().unwrap().next_probe;
            assert!(session.advance(&cx, now).await.unwrap().is_none());
            assert!(session.settling.as_ref().unwrap().observation.is_some());
            let now = session.settling.as_ref().unwrap().next_probe;
            assert!(session.advance(&cx, now).await.unwrap().is_none());
            assert!(session.settling.is_none());
            assert_eq!(candidate_count(&root), allocated);
            let due = session.last_reconcile + DEBOUNCE;
            let publication = session.advance(&cx, due).await.unwrap().unwrap();
            let current = require_durable_publication(publication).unwrap();
            assert_ne!(before, current);
            let mut reader = runtime.open_retained_search(&cx, &root).await.unwrap();
            assert_eq!(
                reader
                    .search(&cx, "sharedtoken", 10)
                    .await
                    .unwrap()
                    .last()
                    .unwrap()
                    .hits
                    .len(),
                2
            );
            assert_eq!(
                pinned
                    .search(&cx, "sharedtoken", 10)
                    .await
                    .unwrap()
                    .last()
                    .unwrap()
                    .hits
                    .len(),
                1
            );
            assert_eq!(pinned.generation(), &before);
        });
    }

    #[test]
    fn complete_watch_quiet_recovery_forces_catch_up_even_when_baseline_matches() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let (runtime, _, root) = fixture(directory.path());
            let mut session = CompleteWatchSession::open(&runtime, &cx, &root).unwrap();
            controlled_notifications(&mut session);
            let before = publish_tick(&mut session, &cx).await;
            pause_after_races(&mut session, Instant::now());
            // First probe consumes the outstanding forced retry. It cannot be
            // used as one of the subsequent two quiet observations.
            for step in 0..3 {
                let now = session.settling.as_ref().unwrap().next_probe;
                assert!(session.advance(&cx, now).await.unwrap().is_none());
                assert_eq!(session.settling.is_none(), step == 2);
            }
            assert_eq!(
                session.baseline.as_ref(),
                Some(
                    &session
                        .source
                        .observe(&cx, &runtime.config.discovery)
                        .unwrap()
                )
            );
            assert!(
                lock_changes(&session.changes)
                    .unwrap()
                    .dirty
                    .as_ref()
                    .unwrap()
                    .force_rebuild
            );
            let due = session.last_reconcile + DEBOUNCE;
            let next =
                require_durable_publication(session.advance(&cx, due).await.unwrap().unwrap())
                    .unwrap();
            assert_ne!(
                next, before,
                "metadata equality must not erase the catch-up obligation"
            );
        });
    }

    #[test]
    fn complete_watch_initial_settling_observations_do_not_create_a_store() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let (runtime, _, root) = fixture(directory.path());
            let mut session = CompleteWatchSession::open(&runtime, &cx, &root).unwrap();
            controlled_notifications(&mut session);
            pause_after_races(&mut session, Instant::now());
            for step in 0..3 {
                let now = session.settling.as_ref().unwrap().next_probe;
                assert!(session.advance(&cx, now).await.unwrap().is_none());
                assert!(!root.exists(), "a quiet probe cannot allocate a candidate");
                assert_eq!(session.settling.is_none(), step == 2);
            }
            let due = session.last_reconcile + DEBOUNCE;
            let first = session.advance(&cx, due).await.unwrap().unwrap();
            assert!(require_durable_publication(first).unwrap().path().is_dir());
        });
    }

    #[test]
    fn complete_watch_hint_during_settling_probe_vetoes_quiet_proof_without_losing_hint() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let (runtime, _, root) = fixture(directory.path());
            let mut session = CompleteWatchSession::open(&runtime, &cx, &root).unwrap();
            controlled_notifications(&mut session);
            let now = Instant::now();
            session.settling = Some(SettleWindow {
                next_probe: now,
                observation: Some(
                    session
                        .source
                        .observe(&cx, &runtime.config.discovery)
                        .unwrap(),
                ),
            });
            let changes = Arc::clone(&session.changes);
            session
                .probe_settling_source_with_entry_check(&cx, now, |path| {
                    let mut changes = lock_changes(&changes)?;
                    changes.record(now, false);
                    changes.record_path(path);
                    drop(changes);
                    Ok(())
                })
                .unwrap();
            assert!(session.settling.as_ref().unwrap().observation.is_none());
            assert!(lock_changes(&session.changes).unwrap().dirty.is_some());
            assert!(!root.exists());
        });
    }

    #[test]
    fn complete_watch_backend_failure_during_settling_probe_cannot_queue_a_build() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let (runtime, _, root) = fixture(directory.path());
            let mut session = CompleteWatchSession::open(&runtime, &cx, &root).unwrap();
            controlled_notifications(&mut session);
            let now = Instant::now();
            session.settling = Some(SettleWindow {
                next_probe: now,
                observation: Some(
                    session
                        .source
                        .observe(&cx, &runtime.config.discovery)
                        .unwrap(),
                ),
            });
            let changes = Arc::clone(&session.changes);
            let error = session
                .probe_settling_source_with_entry_check(&cx, now, |_| {
                    record_notification(
                        &changes,
                        Err(notify::Error::generic("probe backend failed")),
                        now,
                    );
                    Ok(())
                })
                .unwrap_err();
            assert!(error.to_string().contains("probe backend failed"));
            assert!(session.settling.is_some());
            assert!(lock_changes(&session.changes).unwrap().dirty.is_none());
            assert!(!root.exists());
        });
    }

    #[test]
    fn complete_watch_cancelled_settling_preserves_selection_without_allocation() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let (runtime, _, root) = fixture(directory.path());
            let mut session = CompleteWatchSession::open(&runtime, &cx, &root).unwrap();
            controlled_notifications(&mut session);
            let before = publish_tick(&mut session, &cx).await;
            let allocated = candidate_count(&root);
            pause_after_races(&mut session, Instant::now());
            cx.set_cancel_requested(true);
            let due = session.settling.as_ref().unwrap().next_probe;
            let error = session.advance(&cx, due).await.unwrap_err();
            assert!(matches!(error, SearchError::Cancelled { .. }));
            cx.set_cancel_requested(false);
            assert!(session.settling.is_some());
            assert_eq!(candidate_count(&root), allocated);
            assert_eq!(
                CompleteGenerationStore::open(&cx, &root)
                    .unwrap()
                    .active(&cx)
                    .unwrap(),
                Some(before)
            );
        });
    }

    #[test]
    fn complete_watch_external_publication_cannot_retarget_an_idle_source_baseline() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let (runtime, _, root) = fixture(directory.path());
            let mut session = CompleteWatchSession::open(&runtime, &cx, &root).unwrap();
            controlled_notifications(&mut session);
            let first = publish_tick(&mut session, &cx).await;
            let outside = require_durable_publication(
                runtime
                    .rebuild_retained_generation(&cx, &root)
                    .await
                    .unwrap(),
            )
            .unwrap();
            let count = candidate_count(&root);
            let error = session.advance(&cx, Instant::now()).await.unwrap_err();
            assert!(matches!(error, SearchError::InvalidConfig { field, .. }
                if field == "complete_generation.watch_selection_changed"));
            assert_eq!(candidate_count(&root), count);
            assert_eq!(session.publication.as_ref(), Some(&first));
            assert_eq!(
                CompleteGenerationStore::open(&cx, &root)
                    .unwrap()
                    .active(&cx)
                    .unwrap(),
                Some(outside)
            );
        });
    }

    #[test]
    fn complete_watch_candidate_refuses_a_publication_won_since_its_last_poll() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let (runtime, _, root) = fixture(directory.path());
            let mut session = CompleteWatchSession::open(&runtime, &cx, &root).unwrap();
            controlled_notifications(&mut session);
            let first = publish_tick(&mut session, &cx).await;
            let outside = require_durable_publication(
                runtime
                    .rebuild_retained_generation(&cx, &root)
                    .await
                    .unwrap(),
            )
            .unwrap();
            let before = fs::read(root.join(COMPLETE_GENERATION_POINTER)).unwrap();
            // Call the actual attempt after the external publication, as when
            // a writer wins after advance's check but before store.begin().
            let error = Box::pin(session.attempt(&cx, true, None))
                .await
                .unwrap_err();
            assert!(matches!(error, SearchError::InvalidConfig { field, .. }
                if field == "complete_generation.watch_selection_changed"));
            assert_eq!(
                fs::read(root.join(COMPLETE_GENERATION_POINTER)).unwrap(),
                before
            );
            assert_eq!(session.publication.as_ref(), Some(&first));
            let store = CompleteGenerationStore::open(&cx, &root).unwrap();
            assert_eq!(store.active(&cx).unwrap(), Some(outside));
            drop(store.begin(&cx).unwrap());
        });
    }

    #[test]
    fn complete_watch_missing_selection_while_settling_is_not_recreated() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let (runtime, _, root) = fixture(directory.path());
            let mut session = CompleteWatchSession::open(&runtime, &cx, &root).unwrap();
            controlled_notifications(&mut session);
            let first = publish_tick(&mut session, &cx).await;
            pause_after_races(&mut session, Instant::now());
            let pointer = root.join(COMPLETE_GENERATION_POINTER);
            let preserved = root.join("test-preserved-selection");
            fs::rename(&pointer, &preserved).unwrap();
            let count = candidate_count(&root);
            let due = session.settling.as_ref().unwrap().next_probe;
            assert!(session.advance(&cx, due).await.is_err());
            assert!(!pointer.exists());
            assert!(preserved.is_file());
            assert_eq!(session.publication.as_ref(), Some(&first));
            assert_eq!(candidate_count(&root), count);
        });
    }

    #[test]
    fn complete_watch_selection_change_during_quiet_probe_cannot_queue_catch_up() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let (runtime, _, root) = fixture(directory.path());
            let mut session = CompleteWatchSession::open(&runtime, &cx, &root).unwrap();
            controlled_notifications(&mut session);
            let first = publish_tick(&mut session, &cx).await;
            let pointer = root.join(COMPLETE_GENERATION_POINTER);
            let first_pointer = fs::read(&pointer).unwrap();
            let outside = require_durable_publication(
                runtime
                    .rebuild_retained_generation(&cx, &root)
                    .await
                    .unwrap(),
            )
            .unwrap();
            let outside_pointer = fs::read(&pointer).unwrap();
            // Both descriptors select real, admitted bundles. Replay them at
            // a deterministic point inside the production discovery traversal.
            let staged = root.join("test-selection-switch");
            fs::write(&staged, first_pointer).unwrap();
            fs::rename(&staged, &pointer).unwrap();
            let now = Instant::now();
            session.settling = Some(SettleWindow {
                next_probe: now,
                observation: Some(
                    session
                        .source
                        .observe(&cx, &runtime.config.discovery)
                        .unwrap(),
                ),
            });
            let error = session
                .probe_settling_source_with_entry_check(&cx, now, |_| {
                    fs::write(&staged, &outside_pointer)?;
                    fs::rename(&staged, &pointer)?;
                    Ok(())
                })
                .unwrap_err();
            assert!(matches!(error, SearchError::InvalidConfig { field, .. }
                if field == "complete_generation.watch_selection_changed"));
            assert!(session.settling.is_some());
            assert!(lock_changes(&session.changes).unwrap().dirty.is_none());
            assert_eq!(session.publication.as_ref(), Some(&first));
            assert_eq!(
                CompleteGenerationStore::open(&cx, &root)
                    .unwrap()
                    .active(&cx)
                    .unwrap(),
                Some(outside)
            );
        });
    }

    #[test]
    fn complete_watch_keeps_readers_alive_across_add_delete_and_rename() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let (runtime, source, root) = fixture(directory.path());
            let mut session = CompleteWatchSession::open(&runtime, &cx, &root).unwrap();
            let first = publish_tick(&mut session, &cx).await;
            let mut pinned = runtime.open_retained_search(&cx, &root).await.unwrap();
            let mut live = runtime.open_live_retained_search(&cx, &root).await.unwrap();
            fs::write(source.join("beta.md"), "sharedtoken beta document").unwrap();
            let second = publish_tick(&mut session, &cx).await;
            assert_ne!(first, second);
            assert_eq!(
                pinned
                    .search(&cx, "sharedtoken", 10)
                    .await
                    .unwrap()
                    .last()
                    .unwrap()
                    .hits
                    .len(),
                1
            );
            assert_eq!(
                live.search(&cx, "sharedtoken", 10)
                    .await
                    .unwrap()
                    .last()
                    .unwrap()
                    .hits
                    .len(),
                2
            );
            fs::rename(source.join("alpha.md"), source.join("renamed.md")).unwrap();
            fs::remove_file(source.join("beta.md")).unwrap();
            let third = publish_tick(&mut session, &cx).await;
            let result = live.search(&cx, "sharedtoken", 10).await.unwrap();
            let hits = &result.last().unwrap().hits;
            assert_eq!(hits.len(), 1);
            assert!(hits[0].path.ends_with("renamed.md"));
            assert_eq!(pinned.generation(), &first);
            assert!(first.path().is_dir());
            assert_eq!(
                CompleteGenerationStore::open(&cx, &root)
                    .unwrap()
                    .active(&cx)
                    .unwrap(),
                Some(third)
            );
            // The native watcher is STILL owned and registered at these reads.
            session.source.check().unwrap();
        });
    }

    #[test]
    fn complete_watch_periodic_reconciliation_recovers_a_missing_notification() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let (runtime, source, root) = fixture(directory.path());
            let mut session = CompleteWatchSession::open(&runtime, &cx, &root).unwrap();
            publish_tick(&mut session, &cx).await;
            let CompleteWatchSession {
                _watcher: watcher,
                source: watched_source,
                ..
            } = &mut session;
            watcher.unwatch(&watched_source.path).unwrap();
            lock_changes(&session.changes).unwrap().dirty = None;
            fs::write(source.join("beta.md"), "sharedtoken beta document").unwrap();
            let deadline = session.last_reconcile + RECONCILE_INTERVAL;
            let publication = session.advance(&cx, deadline).await.unwrap().unwrap();
            require_durable_publication(publication).unwrap();
            let mut reader = runtime.open_retained_search(&cx, &root).await.unwrap();
            assert_eq!(
                reader
                    .search(&cx, "sharedtoken", 10)
                    .await
                    .unwrap()
                    .last()
                    .unwrap()
                    .hits
                    .len(),
                2
            );
        });
    }

    #[test]
    fn complete_watch_missing_source_preserves_current_instead_of_publishing_deletions() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let (runtime, source, root) = fixture(directory.path());
            let mut session = CompleteWatchSession::open(&runtime, &cx, &root).unwrap();
            let before = publish_tick(&mut session, &cx).await;
            fs::rename(source, directory.path().join("offline-source")).unwrap();
            assert!(
                session
                    .advance(&cx, Instant::now() + MAX_DEBOUNCE)
                    .await
                    .is_err()
            );
            assert_eq!(
                CompleteGenerationStore::open(&cx, &root)
                    .unwrap()
                    .active(&cx)
                    .unwrap(),
                Some(before)
            );
        });
    }

    #[test]
    fn complete_watch_sink_failure_does_not_rollback_a_durable_publication() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let (runtime, _, root) = fixture(directory.path());
            let mut received = None;
            let error = Box::pin(
                runtime.watch_retained_generations(&cx, &root, |generation| {
                    received = Some(generation.clone());
                    Err(complete_cli_error("test_sink", "injected output failure"))
                }),
            )
            .await
            .unwrap_err();
            assert!(
                matches!(error, SearchError::InvalidConfig { field, .. } if field == "complete_generation.test_sink")
            );
            let store = CompleteGenerationStore::open(&cx, &root).unwrap();
            assert_eq!(store.active(&cx).unwrap(), received);
            assert!(received.is_some());
            let next = store
                .begin(&cx)
                .expect("writer lease released after sink failure");
            drop(next);
        });
    }

    #[test]
    fn complete_watch_cancel_after_receipt_releases_the_writer_and_preserves_selection() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let (runtime, _, root) = fixture(directory.path());
            let mut delivered = 0;
            let error = Box::pin(runtime.watch_retained_generations(&cx, &root, |_| {
                delivered += 1;
                cx.set_cancel_requested(true);
                Ok(())
            }))
            .await
            .unwrap_err();
            assert!(matches!(error, SearchError::Cancelled { .. }));
            assert_eq!(delivered, 1);
            cx.set_cancel_requested(false);
            let store = CompleteGenerationStore::open(&cx, &root).unwrap();
            assert!(store.active(&cx).unwrap().is_some());
            drop(store.begin(&cx).unwrap());
        });
    }

    #[test]
    fn complete_watch_pre_cancelled_start_creates_no_store_and_emits_nothing() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let (runtime, _, root) = fixture(directory.path());
            cx.set_cancel_requested(true);
            let mut delivered = 0;
            let error = Box::pin(runtime.watch_retained_generations(&cx, &root, |_| {
                delivered += 1;
                Ok(())
            }))
            .await
            .unwrap_err();
            assert!(matches!(error, SearchError::Cancelled { .. }));
            assert_eq!(delivered, 0);
            assert!(!root.exists());
        });
    }

    #[test]
    fn complete_watch_retries_a_source_that_grows_after_worker_admission() {
        use std::future::{Future, poll_fn};
        use std::task::Poll;

        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let (runtime, source, root) = fixture(directory.path());
            let runtime = runtime.with_lexical_only_indexing();
            let mut session = CompleteWatchSession::open(&runtime, &cx, &root).unwrap();
            controlled_notifications(&mut session);
            let before = publish_tick(&mut session, &cx).await;
            let pointer = root.join(COMPLETE_GENERATION_POINTER);
            let selected = fs::read(&pointer).unwrap();
            // The proof needs a read, not successful carry-forward of the
            // unchanged completion receipt that the initial build created.
            session.runtime.cli_input.full_reindex = true;
            let pool = runtime.source_preparation_pool.get().unwrap().handle();
            let gate = Arc::new((Mutex::new(false), std::sync::Condvar::new()));
            let (started, starts) = std::sync::mpsc::channel();
            let mut blockers = Vec::new();
            for _ in 0..pool.current_max_threads() {
                let gate = Arc::clone(&gate);
                let started = started.clone();
                blockers.push(pool.spawn(move || {
                    started.send(()).unwrap();
                    let (lock, ready) = &*gate;
                    let (held, timeout) = ready
                        .wait_timeout_while(lock.lock().unwrap(), Duration::from_secs(5), |open| {
                            !*open
                        })
                        .unwrap();
                    assert!(*held && !timeout.timed_out(), "source capacity released");
                }));
                starts.recv_timeout(Duration::from_secs(5)).unwrap();
            }
            let now = Instant::now();
            lock_changes(&session.changes).unwrap().record(now, true);
            let mut rebuilding = Box::pin(session.advance(&cx, now + MAX_DEBOUNCE));
            let deadline = Instant::now() + Duration::from_secs(5);
            poll_fn(|task| {
                assert!(rebuilding.as_mut().poll(task).is_pending());
                if pool.pending_count() > 0 {
                    Poll::Ready(())
                } else {
                    assert!(
                        Instant::now() < deadline,
                        "source read reached its worker queue"
                    );
                    task.waker().wake_by_ref();
                    Poll::Pending
                }
            })
            .await;
            // Discovery and allocation have completed; the queued reader still
            // carries the smaller byte bound. No notification is injected.
            fs::write(
                source.join("alpha.md"),
                "sharedtoken alpha document grew with new durable content",
            )
            .unwrap();
            *gate.0.lock().unwrap() = true;
            gate.1.notify_all();
            assert!(rebuilding.await.unwrap().is_none());
            for blocker in blockers {
                assert!(blocker.wait_timeout(Duration::from_secs(5)));
            }
            assert_eq!(fs::read(&pointer).unwrap(), selected);
            assert_eq!(session.unstable_builds, 1);
            assert!(lock_changes(&session.changes).unwrap().dirty.is_some());
            let after = require_durable_publication(
                session
                    .advance(&cx, Instant::now() + MAX_DEBOUNCE)
                    .await
                    .unwrap()
                    .unwrap(),
            )
            .unwrap();
            assert_ne!(before, after);
            assert!(lock_changes(&session.changes).unwrap().dirty.is_none());
            let manifests = FsfsRuntime::read_index_manifest(after.path())
                .unwrap()
                .unwrap();
            assert_eq!(manifests.len(), 1);
            assert_eq!(manifests[0].file_key, "alpha.md");
            assert!(manifests[0].canonical_bytes > 25);
        });
    }

    #[test]
    fn complete_watch_source_change_at_precommit_cannot_replace_current() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let (runtime, source, root) = fixture(directory.path());
            require_durable_publication(
                runtime
                    .rebuild_retained_generation(&cx, &root)
                    .await
                    .unwrap(),
            )
            .unwrap();
            let pointer = root.join(COMPLETE_GENERATION_POINTER);
            let before = fs::read(&pointer).unwrap();
            let observed_source = SourceRoot::open(fs::canonicalize(&source).unwrap()).unwrap();
            let observed = observed_source
                .observe(&cx, &runtime.config.discovery)
                .unwrap();
            let error = runtime
                .rebuild_retained_generation_with_precommit(&cx, &root, |cx| {
                    fs::write(source.join("beta.md"), "sharedtoken beta document")?;
                    if observed_source.observe(cx, &runtime.config.discovery)? != observed {
                        return Err(source_changed());
                    }
                    Ok(())
                })
                .await
                .unwrap_err();
            assert!(is_source_changed(&error));
            assert_eq!(fs::read(pointer).unwrap(), before);
            let store = CompleteGenerationStore::open(&cx, &root).unwrap();
            assert!(store.active(&cx).unwrap().is_some());
            drop(store.begin(&cx).unwrap());
        });
    }

    #[test]
    fn complete_watch_machine_output_requires_a_framed_format_before_any_write() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let (mut runtime, _, root) = fixture(directory.path());
            runtime.cli_input.format = OutputFormat::Json;
            let mut output = Vec::new();
            let error = runtime
                .run_complete_generation_watch_with_writer(&cx, &root, &mut output)
                .await
                .unwrap_err();
            assert!(
                matches!(error, SearchError::InvalidConfig { field, .. } if field == "complete_generation.watch_format")
            );
            assert!(output.is_empty());
            assert!(!root.exists());
        });
    }

    #[cfg(feature = "semantic-support")]
    mod quality_resume {
        use std::future::Future;

        use asupersync::runtime::RuntimeBuilder;
        use frankensearch_core::{
            Canonicalizer, DefaultCanonicalizer, Embedder, EmbeddingIdentityBundleV1,
            IdentityBoundEmbedding, ModelCategory, SearchFuture,
        };
        use frankensearch_storage::{Storage, StorageConfig};

        use super::*;
        use crate::config::DegradationOverrideMode;
        use crate::pressure_sensing::PressureSample;
        use crate::runtime::deferred_quality::set_quality_completion_load_failure;
        use crate::runtime::{
            FSFS_VECTOR_INDEX_FILE, SearchExecutionMode, retained_reuse, set_test_fast_embedder,
            set_test_quality_embedder, test_fast_embedder_override, test_quality_embedder_override,
        };

        type DuringEmbedding = Box<dyn FnOnce(&Cx) -> SearchResult<()> + Send>;

        // Identity-bound controls count real pipeline inputs; they make no
        // model-quality claim and never substitute a worker/publication path.
        struct Producer {
            identity: EmbeddingIdentityBundleV1,
            semantic: bool,
            inputs: Mutex<Vec<String>>,
            during_embedding: Mutex<Option<DuringEmbedding>>,
        }

        impl Producer {
            fn new(id: &str) -> Self {
                Self {
                    identity: EmbeddingIdentityBundleV1::explicit_test_model(id, 3),
                    semantic: true,
                    inputs: Mutex::new(Vec::new()),
                    during_embedding: Mutex::new(None),
                }
            }
        }

        impl Embedder for Producer {
            fn identity(&self) -> SearchResult<&EmbeddingIdentityBundleV1> {
                Ok(&self.identity)
            }

            fn embed<'a>(&'a self, _: &'a Cx, text: &'a str) -> SearchFuture<'a, Vec<f32>> {
                Box::pin(async move {
                    if text == "probe" {
                        Ok(vec![1.0, 0.0, 0.0])
                    } else {
                        Err(complete_cli_error(
                            "test_producer",
                            "bound inference required",
                        ))
                    }
                })
            }

            fn embed_bound<'a>(
                &'a self,
                cx: &'a Cx,
                text: &'a str,
            ) -> SearchFuture<'a, IdentityBoundEmbedding> {
                Box::pin(async move {
                    self.inputs.lock().unwrap().push(text.to_owned());
                    let action = self.during_embedding.lock().unwrap().take();
                    if let Some(action) = action {
                        action(cx)?;
                    }
                    Ok(IdentityBoundEmbedding {
                        values: vec![1.0, 0.0, 0.0],
                        identity: self.identity.clone(),
                    })
                })
            }

            fn embed_batch_bound<'a>(
                &'a self,
                cx: &'a Cx,
                texts: &'a [&'a str],
            ) -> SearchFuture<'a, Vec<IdentityBoundEmbedding>> {
                Box::pin(async move {
                    let mut values = Vec::with_capacity(texts.len());
                    for text in texts {
                        values.push(self.embed_bound(cx, text).await?);
                    }
                    Ok(values)
                })
            }

            fn dimension(&self) -> usize {
                3
            }

            fn id(&self) -> &str {
                &self.identity.space.logical_model_id
            }

            fn model_name(&self) -> &str {
                self.id()
            }

            fn is_semantic(&self) -> bool {
                self.semantic
            }

            fn category(&self) -> ModelCategory {
                ModelCategory::TransformerEmbedder
            }
        }

        struct RestoreProviders {
            fast: Option<Arc<dyn Embedder>>,
            quality: Option<Arc<dyn Embedder>>,
        }

        struct RestoreQualityLoadFailure(Option<fn() -> SearchError>);

        thread_local! {
            static QUALITY_LOAD_ATTEMPTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
        }

        impl Drop for RestoreQualityLoadFailure {
            fn drop(&mut self) {
                let _ = set_quality_completion_load_failure(self.0);
            }
        }

        fn unavailable_quality_producer() -> SearchError {
            QUALITY_LOAD_ATTEMPTS.with(|attempts| attempts.set(attempts.get() + 1));
            SearchError::EmbedderUnavailable {
                model: "watch-resume-quality".to_owned(),
                reason: "selected producer has not been provisioned".to_owned(),
            }
        }

        fn corrupt_quality_producer() -> SearchError {
            SearchError::ModelLoadFailed {
                path: PathBuf::from("selected-quality-model"),
                source: std::io::Error::from(std::io::ErrorKind::InvalidData).into(),
            }
        }

        fn busy_quality_producer() -> SearchError {
            QUALITY_LOAD_ATTEMPTS.with(|attempts| attempts.set(attempts.get() + 1));
            SearchError::ModelLoadFailed {
                path: PathBuf::from("selected-quality-model"),
                source: std::io::Error::from(std::io::ErrorKind::WouldBlock).into(),
            }
        }

        impl Drop for RestoreProviders {
            fn drop(&mut self) {
                set_test_fast_embedder(self.fast.take());
                set_test_quality_embedder(self.quality.take());
            }
        }

        fn run<F: Future<Output = ()>>(test: impl FnOnce(Cx, Arc<Producer>, Arc<Producer>) -> F) {
            let scheduler = RuntimeBuilder::current_thread()
                .blocking_threads(0, 2)
                .build()
                .unwrap();
            scheduler.block_on(async move {
                let _restore_load_failure =
                    RestoreQualityLoadFailure(set_quality_completion_load_failure(None));
                QUALITY_LOAD_ATTEMPTS.with(|attempts| attempts.set(0));
                let _restore = RestoreProviders {
                    fast: test_fast_embedder_override(),
                    quality: test_quality_embedder_override(),
                };
                let fast = Arc::new(Producer::new("watch-resume-fast"));
                let quality = Arc::new(Producer::new("watch-resume-quality"));
                set_test_fast_embedder(Some(fast.clone()));
                set_test_quality_embedder(Some(quality.clone()));
                test(Cx::current().unwrap(), fast, quality).await;
            });
        }

        async fn pending_generation(
            cx: &Cx,
            parent: &Path,
        ) -> (FsfsRuntime, PathBuf, PathBuf, PublishedGeneration) {
            let (mut runtime, source, root) = fixture(parent);
            "all-minilm-l6-v2".clone_into(&mut runtime.config.indexing.quality_model);
            runtime.config.search.fast_only = false;
            runtime.config.pressure.degradation_override =
                DegradationOverrideMode::ForceEmbedDeferred;
            runtime.config.pressure.ewma_alpha_per_mille = 1_000;
            runtime.config.pressure.anti_flap_readings = 1;
            runtime.config.pressure.sample_interval_ms = 60_000;
            let generation = require_durable_publication(
                runtime
                    .rebuild_retained_generation(cx, &root)
                    .await
                    .unwrap(),
            )
            .unwrap();
            let mut config = runtime.config.clone();
            config.pressure.degradation_override = DegradationOverrideMode::Auto;
            // A fresh runtime has no producer or source-preparation cache from
            // the earlier deferred indexing process.
            let restarted = FsfsRuntime::new(config).with_cli_input(runtime.cli_input.clone());
            (restarted, source, root, generation)
        }

        fn pressure(session: &mut CompleteWatchSession, cpu_pct: f64) {
            session.pressure.observe(
                &PressureSample {
                    cpu_pct,
                    rss_bytes: 0,
                    io_read_bytes: 0,
                    io_write_bytes: 0,
                    io_counters_available: true,
                    load_avg_1m: Some(0.0),
                },
                Instant::now(),
            );
        }

        fn session(runtime: &FsfsRuntime, cx: &Cx, root: &Path) -> CompleteWatchSession {
            let mut session = CompleteWatchSession::open(runtime, cx, root).unwrap();
            controlled_notifications(&mut session);
            pressure(&mut session, 0.0);
            session
        }

        fn quality_only_runtime(runtime: &FsfsRuntime) -> FsfsRuntime {
            let mut config = runtime.config.clone();
            config.pressure.degradation_override = DegradationOverrideMode::Auto;
            config.pressure.sample_interval_ms = 60_000;
            config.search.fast_only = false;
            "unused-invalid-fast-producer".clone_into(&mut config.indexing.fast_model);
            "all-minilm-l6-v2".clone_into(&mut config.indexing.quality_model);
            let mut input = runtime.cli_input.clone();
            input.quality_only = true;
            FsfsRuntime::new(config).with_cli_input(input)
        }

        fn assert_quality_primary(generation: &PublishedGeneration) {
            assert_eq!(
                FsfsRuntime::retained_generation_search_mode(generation.path()).unwrap(),
                SearchExecutionMode::QualityOnly
            );
            assert!(!generation.path().join(FSFS_VECTOR_INDEX_FILE).exists());
            assert!(
                generation
                    .path()
                    .join(FSFS_VECTOR_QUALITY_INDEX_FILE)
                    .is_file()
            );
        }

        #[test]
        #[allow(clippy::too_many_lines)]
        fn quality_only_watch_reconciles_deltas_and_restart_with_independent_readers() {
            run(|cx, fast, quality| async move {
                let directory = tempfile::tempdir().unwrap();
                let (ordinary, source, root) = fixture(directory.path());
                let runtime = quality_only_runtime(&ordinary);
                let mut watching = session(&runtime, &cx, &root);
                let first = publish_tick(&mut watching, &cx).await;
                assert_quality_primary(&first);
                assert_eq!(
                    *quality.inputs.lock().unwrap(),
                    vec!["sharedtoken alpha document"]
                );
                assert!(fast.inputs.lock().unwrap().is_empty());
                let original = fs::read(first.path().join(FSFS_VECTOR_QUALITY_INDEX_FILE)).unwrap();
                let mut pinned = runtime.open_retained_search(&cx, &root).await.unwrap();
                let mut live = runtime.open_live_retained_search(&cx, &root).await.unwrap();
                quality.inputs.lock().unwrap().clear();

                fs::write(source.join("alpha.md"), "edited alpha document").unwrap();
                fs::write(source.join("beta.md"), "created beta document").unwrap();
                let second = publish_tick(&mut watching, &cx).await;
                assert_quality_primary(&second);
                assert_eq!(
                    quality
                        .inputs
                        .lock()
                        .unwrap()
                        .iter()
                        .cloned()
                        .collect::<BTreeSet<_>>(),
                    BTreeSet::from([
                        "edited alpha document".to_owned(),
                        "created beta document".to_owned(),
                    ])
                );
                assert_eq!(
                    pinned
                        .search(&cx, "document", 10)
                        .await
                        .unwrap()
                        .last()
                        .unwrap()
                        .hits
                        .len(),
                    1
                );
                assert_eq!(
                    live.search(&cx, "document", 10)
                        .await
                        .unwrap()
                        .last()
                        .unwrap()
                        .hits
                        .len(),
                    2
                );
                quality.inputs.lock().unwrap().clear();

                fs::rename(source.join("alpha.md"), source.join("renamed.md")).unwrap();
                fs::rename(
                    source.join("beta.md"),
                    directory.path().join("removed-beta.md"),
                )
                .unwrap();
                let renamed = publish_tick(&mut watching, &cx).await;
                assert_quality_primary(&renamed);
                assert_eq!(
                    *quality.inputs.lock().unwrap(),
                    vec!["edited alpha document"]
                );
                let answer = live.search(&cx, "document", 10).await.unwrap();
                assert_eq!(answer.last().unwrap().hits[0].path, "renamed.md");
                assert_eq!(answer.last().unwrap().hits.len(), 1);
                quality.inputs.lock().unwrap().clear();

                // With native hints disabled, the periodic source census must
                // still discover the new file through the same quality delta.
                fs::write(source.join("gamma.md"), "missed notification document").unwrap();
                let deadline = watching.last_reconcile + RECONCILE_INTERVAL;
                let reconciled = require_durable_publication(
                    watching.advance(&cx, deadline).await.unwrap().unwrap(),
                )
                .unwrap();
                assert_quality_primary(&reconciled);
                assert_eq!(
                    *quality.inputs.lock().unwrap(),
                    vec!["missed notification document"]
                );
                assert!(fast.inputs.lock().unwrap().is_empty());
                quality.inputs.lock().unwrap().clear();
                drop(watching);

                let restarted = quality_only_runtime(&runtime);
                let mut watching = session(&restarted, &cx, &root);
                let warm = publish_tick(&mut watching, &cx).await;
                assert_quality_primary(&warm);
                assert!(
                    quality.inputs.lock().unwrap().is_empty(),
                    "unchanged sources must survive watch restart"
                );
                assert!(fast.inputs.lock().unwrap().is_empty());
                assert_eq!(
                    fs::read(first.path().join(FSFS_VECTOR_QUALITY_INDEX_FILE)).unwrap(),
                    original
                );
                assert_eq!(
                    pinned
                        .search(&cx, "document", 10)
                        .await
                        .unwrap()
                        .last()
                        .unwrap()
                        .hits
                        .len(),
                    1
                );
                assert_eq!(
                    live.search(&cx, "document", 10)
                        .await
                        .unwrap()
                        .last()
                        .unwrap()
                        .hits
                        .len(),
                    2
                );
            });
        }

        #[test]
        fn quality_only_watch_rebuilds_sources_instead_of_completing_an_optional_backlog() {
            run(|cx, fast, quality| async move {
                let directory = tempfile::tempdir().unwrap();
                let (ordinary, source, root, old) = pending_generation(&cx, directory.path()).await;
                let old_vectors = fs::read(old.path().join(FSFS_VECTOR_INDEX_FILE)).unwrap();
                let runtime = quality_only_runtime(&ordinary);
                fs::write(source.join("alpha.md"), "current quality source document").unwrap();
                fast.inputs.lock().unwrap().clear();
                quality.inputs.lock().unwrap().clear();
                let _ = set_quality_completion_load_failure(Some(unavailable_quality_producer));
                let mut watching = session(&runtime, &cx, &root);
                assert!(watching.pending_quality_generation(&cx).unwrap().is_none());
                let selected = publish_tick(&mut watching, &cx).await;
                assert_quality_primary(&selected);
                assert_eq!(
                    *quality.inputs.lock().unwrap(),
                    vec!["current quality source document"]
                );
                assert!(fast.inputs.lock().unwrap().is_empty());
                assert_eq!(QUALITY_LOAD_ATTEMPTS.with(std::cell::Cell::get), 0);
                assert!(watching.quality_retry_at.is_none());
                assert_eq!(
                    fs::read(old.path().join(FSFS_VECTOR_INDEX_FILE)).unwrap(),
                    old_vectors
                );
            });
        }

        #[test]
        fn quality_only_watch_required_producer_failures_preserve_selection_and_readers() {
            run(|cx, fast, quality| async move {
                let directory = tempfile::tempdir().unwrap();
                let (ordinary, source, root) = fixture(directory.path());
                let runtime = quality_only_runtime(&ordinary);
                let mut watching = session(&runtime, &cx, &root);
                let old = publish_tick(&mut watching, &cx).await;
                let selected = fs::read(root.join(COMPLETE_GENERATION_POINTER)).unwrap();
                let vectors = fs::read(old.path().join(FSFS_VECTOR_QUALITY_INDEX_FILE)).unwrap();
                let mut pinned = runtime.open_retained_search(&cx, &root).await.unwrap();
                pinned.search(&cx, "document", 10).await.unwrap();
                quality.inputs.lock().unwrap().clear();
                fs::write(source.join("alpha.md"), "changed required quality document").unwrap();

                for missing in [true, false] {
                    let mut changed = Producer::new("watch-resume-quality");
                    changed
                        .identity
                        .producer
                        .implementation_revision
                        .push_str("-changed");
                    let changed = Arc::new(changed);
                    set_test_quality_embedder(
                        (!missing).then(|| changed.clone() as Arc<dyn Embedder>),
                    );
                    let now = Instant::now();
                    lock_changes(&watching.changes).unwrap().record(now, false);
                    assert!(watching.advance(&cx, now + MAX_DEBOUNCE).await.is_err());
                    assert_eq!(
                        fs::read(root.join(COMPLETE_GENERATION_POINTER)).unwrap(),
                        selected
                    );
                    assert_eq!(
                        fs::read(old.path().join(FSFS_VECTOR_QUALITY_INDEX_FILE)).unwrap(),
                        vectors
                    );
                    assert!(watching.quality_retry_at.is_none());
                    assert!(changed.inputs.lock().unwrap().is_empty());
                    assert!(fast.inputs.lock().unwrap().is_empty());
                    assert_eq!(
                        pinned
                            .search(&cx, "document", 10)
                            .await
                            .unwrap()
                            .last()
                            .unwrap()
                            .hits
                            .len(),
                        1
                    );
                }
                set_test_quality_embedder(Some(quality));
            });
        }

        #[test]
        fn quality_only_watch_preserves_source_scope_and_expected_old_publication() {
            run(|cx, fast, quality| async move {
                let directory = tempfile::tempdir().unwrap();
                let (ordinary, source, root) = fixture(directory.path());
                let runtime = quality_only_runtime(&ordinary);
                let mut watching = session(&runtime, &cx, &root);
                let old = publish_tick(&mut watching, &cx).await;
                let selected = fs::read(root.join(COMPLETE_GENERATION_POINTER)).unwrap();
                let allocated = candidate_count(&root);
                quality.inputs.lock().unwrap().clear();

                let other_source = directory.path().join("other-source");
                fs::create_dir(&other_source).unwrap();
                fs::write(other_source.join("alpha.md"), "different source identity").unwrap();
                let mut input = runtime.cli_input.clone();
                input.target_path = Some(other_source);
                let other_runtime = runtime.clone().with_cli_input(input);
                let other = session(&other_runtime, &cx, &root);
                assert!(matches!(
                    Box::pin(other.attempt(&cx, true, None)).await,
                    Err(SearchError::InvalidConfig { field, .. }) if field == "cli.index.target"
                ));
                assert_eq!(candidate_count(&root), allocated);
                assert_eq!(
                    fs::read(root.join(COMPLETE_GENERATION_POINTER)).unwrap(),
                    selected
                );
                assert!(quality.inputs.lock().unwrap().is_empty());
                drop(other);

                let outside = require_durable_publication(
                    runtime
                        .rebuild_retained_generation(&cx, &root)
                        .await
                        .unwrap(),
                )
                .unwrap();
                assert_ne!(outside, old);
                let selected = fs::read(root.join(COMPLETE_GENERATION_POINTER)).unwrap();
                let allocated = candidate_count(&root);
                fs::write(
                    source.join("alpha.md"),
                    "edited after another publisher won",
                )
                .unwrap();
                assert!(
                    watching
                        .advance(&cx, Instant::now() + RECONCILE_INTERVAL)
                        .await
                        .is_err()
                );
                assert_eq!(candidate_count(&root), allocated);
                assert_eq!(
                    fs::read(root.join(COMPLETE_GENERATION_POINTER)).unwrap(),
                    selected
                );
                assert!(quality.inputs.lock().unwrap().is_empty());
                assert!(fast.inputs.lock().unwrap().is_empty());
            });
        }

        #[test]
        #[allow(clippy::too_many_lines)]
        fn watch_keeps_sources_fresh_while_quality_producer_is_unavailable() {
            run(|cx, fast, quality| async move {
                let directory = tempfile::tempdir().unwrap();
                let (runtime, source, root, before) =
                    pending_generation(&cx, directory.path()).await;
                let old_catalog = fs::read(before.path().join("catalog.sqlite")).unwrap();
                let mut lexical = runtime.clone();
                lexical.config.pressure.degradation_override =
                    DegradationOverrideMode::ForceLexicalOnly;
                let mut retained = lexical.open_retained_search(&cx, &root).await.unwrap();
                let alpha = source.join("alpha.md");
                let beta = source.join("beta.md");
                let gamma = source.join("gamma.md");
                fs::write(&alpha, "updatedalphatoken first edit").unwrap();
                fs::write(&beta, "createdbetatoken newly created").unwrap();
                fast.inputs.lock().unwrap().clear();
                let mut watching = session(&runtime, &cx, &root);
                let _ = set_quality_completion_load_failure(Some(unavailable_quality_producer));
                let now = Instant::now();
                assert!(watching.advance(&cx, now).await.unwrap().is_none());
                let retry_at = watching.quality_retry_at.unwrap();
                assert_eq!(QUALITY_LOAD_ATTEMPTS.with(std::cell::Cell::get), 1);

                // The bounded quality retry must not become a pause of the
                // independent fast/lexical source reconciliation lane.
                let first = require_durable_publication(
                    watching
                        .advance(&cx, now + IDLE_POLL)
                        .await
                        .unwrap()
                        .expect("source catch-up must publish before the quality retry"),
                )
                .unwrap();
                assert_ne!(first, before);
                assert!(watching.baseline.is_some());
                assert_eq!(watching.quality_retry_at, Some(retry_at));
                assert_eq!(QUALITY_LOAD_ATTEMPTS.with(std::cell::Cell::get), 1);
                assert!(quality.inputs.lock().unwrap().is_empty());
                assert!(!first.path().join(FSFS_VECTOR_QUALITY_INDEX_FILE).exists());
                let sentinel = FsfsRuntime::read_index_sentinel(first.path())
                    .unwrap()
                    .unwrap();
                assert!(
                    sentinel.reason_codes.iter().any(|reason| {
                        reason == "vector.quality_tier.deferred.model_unavailable"
                    })
                );
                let mut reader = lexical.open_retained_search(&cx, &root).await.unwrap();
                for (query, path) in [
                    ("updatedalphatoken", "alpha.md"),
                    ("createdbetatoken", "beta.md"),
                ] {
                    let answer = reader.search(&cx, query, 10).await.unwrap();
                    assert_eq!(answer.last().unwrap().hits.len(), 1);
                    assert_eq!(answer.last().unwrap().hits[0].path, path);
                }

                // Exercise a mixed deletion/update/create while the same
                // acquisition backoff is pending. Keep the removed file outside
                // the watched source rather than deleting fixture bytes.
                fs::rename(&alpha, directory.path().join("removed-alpha.md")).unwrap();
                fs::write(&beta, "updatedbetatoken second edit").unwrap();
                fs::write(&gamma, "createdgammatoken second creation").unwrap();
                let changed_at = now + 2 * IDLE_POLL;
                {
                    let mut changes = lock_changes(&watching.changes).unwrap();
                    changes.record(changed_at, false);
                    for path in [&alpha, &beta, &gamma] {
                        changes.record_path(path);
                    }
                }
                let current = require_durable_publication(
                    watching
                        .advance(&cx, changed_at + DEBOUNCE)
                        .await
                        .unwrap()
                        .expect("changed sources cannot wait for an optional producer"),
                )
                .unwrap();
                assert_ne!(current, first);
                assert_eq!(watching.quality_retry_at, Some(retry_at));
                assert_eq!(QUALITY_LOAD_ATTEMPTS.with(std::cell::Cell::get), 1);
                assert!(quality.inputs.lock().unwrap().is_empty());
                let mut reader = lexical.open_retained_search(&cx, &root).await.unwrap();
                for (query, path) in [
                    ("updatedbetatoken", "beta.md"),
                    ("createdgammatoken", "gamma.md"),
                ] {
                    let answer = reader.search(&cx, query, 10).await.unwrap();
                    assert_eq!(answer.last().unwrap().hits.len(), 1);
                    assert_eq!(answer.last().unwrap().hits[0].path, path);
                }
                for query in ["sharedtoken", "updatedalphatoken", "createdbetatoken"] {
                    assert!(
                        reader
                            .search(&cx, query, 10)
                            .await
                            .unwrap()
                            .last()
                            .unwrap()
                            .hits
                            .is_empty()
                    );
                }
                let fast_index = frankensearch_index::VectorIndex::open_read_only(
                    &current.path().join(FSFS_VECTOR_INDEX_FILE),
                )
                .unwrap();
                assert_eq!(
                    fast_index
                        .live_doc_ids()
                        .unwrap()
                        .into_iter()
                        .collect::<BTreeSet<_>>(),
                    BTreeSet::from(["beta.md".to_owned(), "gamma.md".to_owned()]),
                );
                let mut status = runtime.clone();
                status.cli_input.index_dir = Some(current.path().to_path_buf());
                assert_eq!(
                    status
                        .collect_status_payload()
                        .unwrap()
                        .index
                        .quality_deferred_files,
                    2
                );
                assert_eq!(
                    fs::read(before.path().join("catalog.sqlite")).unwrap(),
                    old_catalog
                );
                assert_eq!(
                    retained
                        .search(&cx, "sharedtoken", 10)
                        .await
                        .unwrap()
                        .last()
                        .unwrap()
                        .hits
                        .len(),
                    1
                );

                let allocated = candidate_count(&root);
                fast.inputs.lock().unwrap().clear();
                assert!(
                    watching
                        .advance(&cx, retry_at.checked_sub(IDLE_POLL).unwrap())
                        .await
                        .unwrap()
                        .is_none()
                );
                let _ = set_quality_completion_load_failure(Some(busy_quality_producer));
                assert!(watching.advance(&cx, retry_at).await.unwrap().is_none());
                assert_eq!(QUALITY_LOAD_ATTEMPTS.with(std::cell::Cell::get), 2);
                assert_eq!(
                    candidate_count(&root),
                    allocated,
                    "quiet retry must not allocate a generation"
                );
                assert!(fast.inputs.lock().unwrap().is_empty());
                assert!(quality.inputs.lock().unwrap().is_empty());
                let next_retry = watching.quality_retry_at.unwrap();

                // A source change due on the retry tick still publishes when
                // that acquisition fails again. Only the changed fast input
                // is embedded, and the quality queue takes its newest text.
                fs::write(&beta, "retrytickbetatoken third edit").unwrap();
                {
                    let mut changes = lock_changes(&watching.changes).unwrap();
                    changes.record(next_retry.checked_sub(DEBOUNCE).unwrap(), false);
                    changes.record_path(&beta);
                }
                let newest = require_durable_publication(
                    watching.advance(&cx, next_retry).await.unwrap().unwrap(),
                )
                .unwrap();
                assert_ne!(newest, current);
                assert_eq!(QUALITY_LOAD_ATTEMPTS.with(std::cell::Cell::get), 3);
                assert_eq!(
                    *fast.inputs.lock().unwrap(),
                    vec!["retrytickbetatoken third edit".to_owned()]
                );
                assert!(quality.inputs.lock().unwrap().is_empty());
                fast.inputs.lock().unwrap().clear();
                let final_retry = watching.quality_retry_at.unwrap();
                let _ = set_quality_completion_load_failure(None);
                let completed = require_durable_publication(
                    watching.advance(&cx, final_retry).await.unwrap().unwrap(),
                )
                .unwrap();
                assert!(watching.quality_retry_at.is_none());
                assert!(watching.baseline.is_some());
                assert!(fast.inputs.lock().unwrap().is_empty());
                assert_eq!(
                    quality
                        .inputs
                        .lock()
                        .unwrap()
                        .iter()
                        .cloned()
                        .collect::<BTreeSet<_>>(),
                    BTreeSet::from([
                        "retrytickbetatoken third edit".to_owned(),
                        "createdgammatoken second creation".to_owned(),
                    ]),
                    "only current retained inputs may enter quality completion",
                );
                assert!(
                    completed
                        .path()
                        .join(FSFS_VECTOR_QUALITY_INDEX_FILE)
                        .exists()
                );
            });
        }

        #[test]
        #[allow(clippy::too_many_lines)]
        fn watch_retries_unavailable_quality_without_new_candidates_after_source_catchup() {
            run(|cx, fast, quality| async move {
                let directory = tempfile::tempdir().unwrap();
                let (runtime, source, root, before) =
                    pending_generation(&cx, directory.path()).await;
                let path = source.join("alpha.md");
                let catalog = fs::read(before.path().join("catalog.sqlite")).unwrap();
                fs::write(
                    &path,
                    "provisionedlatertoken source changed during downtime",
                )
                .unwrap();
                let input = DefaultCanonicalizer::default()
                    .canonicalize(&fs::read_to_string(&path).unwrap());
                fast.inputs.lock().unwrap().clear();
                let mut watching = session(&runtime, &cx, &root);
                let now = Instant::now();
                {
                    let mut changes = lock_changes(&watching.changes).unwrap();
                    changes.record(now, false);
                    changes.record_path(&path);
                }
                let _ = set_quality_completion_load_failure(Some(unavailable_quality_producer));
                assert!(matches!(
                    runtime.complete_retained_quality(&cx, &root, &before).await,
                    Err(SearchError::EmbedderUnavailable { .. })
                ));
                let allocated = candidate_count(&root);
                assert!(watching.advance(&cx, now).await.unwrap().is_none());
                let after_first_failure = candidate_count(&root);
                assert_eq!(after_first_failure, allocated + 1);
                assert_eq!(watching.publication.as_ref(), Some(&before));
                assert!(watching.baseline.is_none());
                assert!(lock_changes(&watching.changes).unwrap().dirty.is_some());
                let first_retry = watching.quality_retry_at.unwrap();
                let current = require_durable_publication(
                    watching
                        .advance(&cx, now + IDLE_POLL)
                        .await
                        .unwrap()
                        .expect("source work must proceed during quality backoff"),
                )
                .unwrap();
                assert_ne!(current, before);
                assert!(watching.baseline.is_some());
                assert!(lock_changes(&watching.changes).unwrap().dirty.is_none());
                assert_eq!(watching.quality_retry_at, Some(first_retry));
                let after_source_catchup = candidate_count(&root);
                assert_eq!(after_source_catchup, after_first_failure + 1);
                assert_eq!(*fast.inputs.lock().unwrap(), vec![input.clone()]);
                fast.inputs.lock().unwrap().clear();
                assert!(
                    watching
                        .advance(&cx, first_retry.checked_sub(IDLE_POLL).unwrap())
                        .await
                        .unwrap()
                        .is_none()
                );
                assert_eq!(watching.quality_retry_at, Some(first_retry));
                assert_eq!(candidate_count(&root), after_source_catchup);
                // A later loader probe can still be transiently unavailable. It
                // must not copy another catalog or re-embed unchanged sources.
                let _ = set_quality_completion_load_failure(Some(busy_quality_producer));
                assert!(watching.advance(&cx, first_retry).await.unwrap().is_none());
                assert_eq!(candidate_count(&root), after_source_catchup);
                let next_retry = watching.quality_retry_at.unwrap();
                assert!(next_retry >= first_retry + RECONCILE_INTERVAL);
                assert!(quality.inputs.lock().unwrap().is_empty());
                assert!(fast.inputs.lock().unwrap().is_empty());
                assert_eq!(
                    fs::read(before.path().join("catalog.sqlite")).unwrap(),
                    catalog
                );
                assert_eq!(
                    CompleteGenerationStore::open(&cx, &root)
                        .unwrap()
                        .active(&cx)
                        .unwrap(),
                    Some(current.clone())
                );

                let _ = set_quality_completion_load_failure(None);
                pressure(&mut watching, 200.0);
                assert!(watching.advance(&cx, next_retry).await.unwrap().is_none());
                assert_eq!(candidate_count(&root), after_source_catchup);
                assert_eq!(watching.quality_retry_at, Some(next_retry));
                pressure(&mut watching, 0.0);
                let completed = require_durable_publication(
                    watching.advance(&cx, next_retry).await.unwrap().unwrap(),
                )
                .unwrap();
                assert_ne!(completed, current);
                assert!(watching.quality_retry_at.is_none());
                assert!(watching.baseline.is_some());
                assert!(fast.inputs.lock().unwrap().is_empty());
                assert_eq!(*quality.inputs.lock().unwrap(), vec![input]);
                assert_eq!(
                    FsfsRuntime::read_index_sentinel(completed.path())
                        .unwrap()
                        .unwrap()
                        .command,
                    "complete-quality"
                );
                assert_eq!(
                    fs::read(before.path().join("catalog.sqlite")).unwrap(),
                    catalog
                );

                // The quality completion inherited a proven current baseline;
                // no redundant source generation is needed after provisioning.
                let after_completion = candidate_count(&root);
                assert!(
                    watching
                        .advance(&cx, next_retry + IDLE_POLL)
                        .await
                        .unwrap()
                        .is_none()
                );
                assert_eq!(candidate_count(&root), after_completion);
                assert!(fast.inputs.lock().unwrap().is_empty());
                assert!(watching.baseline.is_some());
                let mut reader = runtime.open_retained_search(&cx, &root).await.unwrap();
                assert_eq!(
                    reader
                        .search(&cx, "provisionedlatertoken", 5)
                        .await
                        .unwrap()
                        .last()
                        .unwrap()
                        .hits
                        .len(),
                    1
                );
            });
        }

        #[test]
        fn watch_rebuilds_changed_quality_producer_after_deferred_source_catchup() {
            run(|cx, _, quality| async move {
                let directory = tempfile::tempdir().unwrap();
                let (runtime, _, root, _) = pending_generation(&cx, directory.path()).await;
                let mut watching = session(&runtime, &cx, &root);
                let _ = set_quality_completion_load_failure(Some(unavailable_quality_producer));
                let now = Instant::now();
                assert!(watching.advance(&cx, now).await.unwrap().is_none());
                let current = require_durable_publication(
                    watching
                        .advance(&cx, now + IDLE_POLL)
                        .await
                        .unwrap()
                        .unwrap(),
                )
                .unwrap();
                assert!(watching.baseline.is_some());
                assert!(quality.inputs.lock().unwrap().is_empty());

                // The retained backlog names the original producer. A newly
                // available identity requires a source rebuild even though no
                // path or stamp changed after the proven source publication.
                let replacement = Arc::new(Producer::new("watch-replacement-quality"));
                set_test_quality_embedder(Some(replacement.clone()));
                let _ = set_quality_completion_load_failure(None);
                let retry_at = watching.quality_retry_at.unwrap();
                let rebuilt = require_durable_publication(
                    watching.advance(&cx, retry_at).await.unwrap().unwrap(),
                )
                .unwrap();
                assert_ne!(rebuilt, current);
                assert!(watching.baseline.is_some());
                assert!(watching.quality_retry_at.is_none());
                assert!(quality.inputs.lock().unwrap().is_empty());
                assert_eq!(
                    *replacement.inputs.lock().unwrap(),
                    vec!["sharedtoken alpha document".to_owned()]
                );
                assert_ne!(
                    FsfsRuntime::read_index_sentinel(rebuilt.path())
                        .unwrap()
                        .unwrap()
                        .command,
                    "complete-quality"
                );
                assert!(rebuilt.path().join(FSFS_VECTOR_QUALITY_INDEX_FILE).exists());
            });
        }

        #[test]
        fn watch_quality_retry_observes_cancellation_and_external_publication() {
            for cancel in [true, false] {
                run(|cx, _, _| async move {
                    let directory = tempfile::tempdir().unwrap();
                    let (runtime, _, root, before) =
                        pending_generation(&cx, directory.path()).await;
                    let mut watching = session(&runtime, &cx, &root);
                    let _ = set_quality_completion_load_failure(Some(unavailable_quality_producer));
                    assert!(
                        watching
                            .advance(&cx, Instant::now())
                            .await
                            .unwrap()
                            .is_none()
                    );
                    let tick = watching
                        .quality_retry_at
                        .unwrap()
                        .checked_sub(IDLE_POLL)
                        .unwrap();
                    let expected = if cancel {
                        cx.set_cancel_requested(true);
                        before.clone()
                    } else {
                        let mut publisher = runtime.clone();
                        publisher.config.pressure.degradation_override =
                            DegradationOverrideMode::ForceEmbedDeferred;
                        require_durable_publication(
                            publisher
                                .rebuild_retained_generation(&cx, &root)
                                .await
                                .unwrap(),
                        )
                        .unwrap()
                    };
                    let allocated = candidate_count(&root);
                    let error = watching.advance(&cx, tick).await.unwrap_err();
                    cx.set_cancel_requested(false);
                    if cancel {
                        assert!(matches!(error, SearchError::Cancelled { .. }));
                    } else {
                        assert!(matches!(error, SearchError::InvalidConfig { field, .. }
                            if field == "complete_generation.watch_selection_changed"));
                    }
                    assert_eq!(candidate_count(&root), allocated);
                    assert_eq!(watching.publication.as_ref(), Some(&before));
                    assert!(watching.baseline.is_none());
                    assert_eq!(
                        CompleteGenerationStore::open(&cx, &root)
                            .unwrap()
                            .active(&cx)
                            .unwrap(),
                        Some(expected)
                    );
                });
            }
        }

        #[test]
        #[cfg(feature = "rerank")]
        fn watch_quality_retry_stops_when_its_native_pool_shuts_down() {
            run(|cx, _, _| async move {
                let directory = tempfile::tempdir().unwrap();
                let (mut runtime, _, root, before) =
                    pending_generation(&cx, directory.path()).await;
                "all-minilm-l6-v2-native".clone_into(&mut runtime.config.indexing.quality_model);
                let pool = asupersync::runtime::blocking_pool::BlockingPool::new(0, 1);
                let runtime = runtime.with_native_blocking_pool(pool.handle());
                let mut watching = session(&runtime, &cx, &root);
                assert!(watching.runtime.quality_completion_loader_can_retry());
                let _ = set_quality_completion_load_failure(Some(unavailable_quality_producer));
                assert!(
                    watching
                        .advance(&cx, Instant::now())
                        .await
                        .unwrap()
                        .is_none()
                );
                let retry_at = watching.quality_retry_at.unwrap();
                let allocated = candidate_count(&root);

                assert!(pool.shutdown_and_wait(Duration::from_secs(2)));
                assert!(!watching.runtime.quality_completion_loader_can_retry());
                assert!(matches!(
                    watching.advance(&cx, retry_at).await,
                    Err(SearchError::EmbedderUnavailable { .. })
                ));
                assert_eq!(candidate_count(&root), allocated);
                assert_eq!(watching.quality_retry_at, Some(retry_at));
                assert_eq!(watching.publication.as_ref(), Some(&before));
                assert!(watching.baseline.is_none());
                assert_eq!(
                    CompleteGenerationStore::open(&cx, &root)
                        .unwrap()
                        .active(&cx)
                        .unwrap(),
                    Some(before)
                );
            });
        }

        #[test]
        fn watch_quality_retry_does_not_hide_corrupt_models_or_nonsemantic_admission() {
            for corrupt_model in [true, false] {
                run(|cx, _, quality| async move {
                    let directory = tempfile::tempdir().unwrap();
                    let (runtime, _, root, before) =
                        pending_generation(&cx, directory.path()).await;
                    if corrupt_model {
                        let _ = set_quality_completion_load_failure(Some(corrupt_quality_producer));
                    } else {
                        let rejected = Producer {
                            identity: quality.identity.clone(),
                            semantic: false,
                            inputs: Mutex::new(Vec::new()),
                            during_embedding: Mutex::new(None),
                        };
                        set_test_quality_embedder(Some(Arc::new(rejected)));
                    }
                    let mut watching = session(&runtime, &cx, &root);
                    let error = watching.advance(&cx, Instant::now()).await.unwrap_err();
                    if corrupt_model {
                        assert!(matches!(error, SearchError::ModelLoadFailed { .. }));
                    } else {
                        assert!(matches!(error, SearchError::EmbedderUnavailable { .. }));
                    }
                    assert!(watching.quality_retry_at.is_none());
                    assert!(watching.publication.is_none());
                    assert!(watching.baseline.is_none());
                    assert_eq!(
                        CompleteGenerationStore::open(&cx, &root)
                            .unwrap()
                            .active(&cx)
                            .unwrap(),
                        Some(before)
                    );
                });
            }
        }

        #[test]
        fn watch_restart_resumes_quality_after_pressure_without_an_event_then_reconciles_sources() {
            run(|cx, fast, quality| async move {
                let directory = tempfile::tempdir().unwrap();
                let (runtime, source, root, before) =
                    pending_generation(&cx, directory.path()).await;
                let input = DefaultCanonicalizer::default()
                    .canonicalize(&fs::read_to_string(source.join("alpha.md")).unwrap());
                let fast_bytes = fs::read(before.path().join(FSFS_VECTOR_INDEX_FILE)).unwrap();
                let catalog_bytes = fs::read(before.path().join("catalog.sqlite")).unwrap();
                fast.inputs.lock().unwrap().clear();
                assert!(quality.inputs.lock().unwrap().is_empty());
                // A valid retained backlog is older than the source tree. Its
                // completion must not acknowledge this downtime edit as indexed.
                fs::write(source.join("alpha.md"), "afterrestarttoken updated source").unwrap();
                let mut watching = session(&runtime, &cx, &root);
                pressure(&mut watching, 200.0);
                let allocated = candidate_count(&root);
                assert!(
                    watching
                        .advance(&cx, Instant::now())
                        .await
                        .unwrap()
                        .is_none()
                );
                assert_eq!(candidate_count(&root), allocated);
                assert!(quality.inputs.lock().unwrap().is_empty());
                assert!(lock_changes(&watching.changes).unwrap().dirty.is_none());

                pressure(&mut watching, 0.0);
                let completed = require_durable_publication(
                    watching
                        .advance(&cx, Instant::now())
                        .await
                        .unwrap()
                        .unwrap(),
                )
                .unwrap();
                assert_ne!(before, completed);
                assert!(watching.baseline.is_none());
                assert!(fast.inputs.lock().unwrap().is_empty());
                assert_eq!(*quality.inputs.lock().unwrap(), vec![input]);
                assert_eq!(
                    fs::read(completed.path().join(FSFS_VECTOR_INDEX_FILE)).unwrap(),
                    fast_bytes
                );
                assert_eq!(
                    fs::read(before.path().join("catalog.sqlite")).unwrap(),
                    catalog_bytes
                );
                assert_eq!(
                    FsfsRuntime::read_index_sentinel(completed.path())
                        .unwrap()
                        .unwrap()
                        .command,
                    "complete-quality"
                );
                assert_eq!(
                    frankensearch_index::VectorIndex::open_read_only(
                        &completed.path().join(FSFS_VECTOR_QUALITY_INDEX_FILE),
                    )
                    .unwrap()
                    .live_doc_ids()
                    .unwrap()
                    .len(),
                    1
                );

                // Still no notification: initial reconciliation remains owed.
                let current = require_durable_publication(
                    watching
                        .advance(&cx, Instant::now())
                        .await
                        .unwrap()
                        .unwrap(),
                )
                .unwrap();
                assert_ne!(current, completed);
                assert!(watching.baseline.is_some());
                let mut reader = runtime.open_retained_search(&cx, &root).await.unwrap();
                let result = reader.search(&cx, "afterrestarttoken", 5).await.unwrap();
                assert_eq!(result.last().unwrap().hits.len(), 1);
                assert_eq!(watching.publication.as_ref(), Some(&current));
            });
        }

        #[test]
        fn watch_restart_keeps_explicit_deferral_and_full_reindex_policy() {
            for defer in [true, false] {
                run(|cx, fast, quality| async move {
                    let directory = tempfile::tempdir().unwrap();
                    let (mut runtime, _, root, before) =
                        pending_generation(&cx, directory.path()).await;
                    fast.inputs.lock().unwrap().clear();
                    if defer {
                        runtime.config.pressure.degradation_override =
                            DegradationOverrideMode::ForceEmbedDeferred;
                    } else {
                        runtime.cli_input.full_reindex = true;
                    }
                    let mut watching = session(&runtime, &cx, &root);
                    let next = require_durable_publication(
                        watching
                            .advance(&cx, Instant::now())
                            .await
                            .unwrap()
                            .unwrap(),
                    )
                    .unwrap();
                    assert_ne!(before, next);
                    assert!(watching.baseline.is_some());
                    assert_ne!(
                        FsfsRuntime::read_index_sentinel(next.path())
                            .unwrap()
                            .unwrap()
                            .command,
                        "complete-quality"
                    );
                    assert_eq!(quality.inputs.lock().unwrap().is_empty(), defer);
                    assert_eq!(
                        next.path().join(FSFS_VECTOR_QUALITY_INDEX_FILE).exists(),
                        !defer
                    );
                });
            }
        }

        #[test]
        fn watch_quality_cancel_source_race_and_selection_race_preserve_owed_work() {
            for failure in ["cancel", "source", "selection"] {
                run(|cx, fast, quality| async move {
                    let directory = tempfile::tempdir().unwrap();
                    let (runtime, source, root, before) =
                        pending_generation(&cx, directory.path()).await;
                    let pointer = root.join(COMPLETE_GENERATION_POINTER);
                    let selected = fs::read(&pointer).unwrap();
                    let catalog = fs::read(before.path().join("catalog.sqlite")).unwrap();
                    let mut expected = before.clone();
                    let replacement = if failure == "selection" {
                        let mut other = runtime.clone();
                        other.config.pressure.degradation_override =
                            DegradationOverrideMode::ForceEmbedDeferred;
                        expected = require_durable_publication(
                            other.rebuild_retained_generation(&cx, &root).await.unwrap(),
                        )
                        .unwrap();
                        let bytes = fs::read(&pointer).unwrap();
                        fs::write(&pointer, &selected).unwrap();
                        Some(bytes)
                    } else {
                        None
                    };
                    fast.inputs.lock().unwrap().clear();
                    let change_pointer = pointer.clone();
                    *quality.during_embedding.lock().unwrap() = Some(Box::new(move |cx| {
                        match failure {
                            "cancel" => cx.set_cancel_requested(true),
                            "source" => fs::write(
                                source.join("alpha.md"),
                                "changed during quality inference",
                            )?,
                            "selection" => {
                                fs::write(change_pointer, replacement.as_ref().unwrap())?;
                            }
                            _ => unreachable!(),
                        }
                        Ok(())
                    }));
                    let mut watching = session(&runtime, &cx, &root);
                    let outcome = watching.advance(&cx, Instant::now()).await;
                    cx.set_cancel_requested(false);
                    match failure {
                        "cancel" => assert!(matches!(outcome, Err(SearchError::Cancelled { .. }))),
                        "source" => {
                            assert!(outcome.unwrap().is_none());
                            assert!(lock_changes(&watching.changes).unwrap().dirty.is_some());
                        }
                        "selection" => assert!(
                            matches!(outcome, Err(SearchError::InvalidConfig { field, .. })
                            if field == "complete_generation.watch_selection_changed")
                        ),
                        _ => unreachable!(),
                    }
                    assert!(watching.publication.is_none());
                    assert!(watching.baseline.is_none());
                    assert_eq!(
                        CompleteGenerationStore::open(&cx, &root)
                            .unwrap()
                            .active(&cx)
                            .unwrap(),
                        Some(expected)
                    );
                    assert_eq!(
                        fs::read(before.path().join("catalog.sqlite")).unwrap(),
                        catalog
                    );
                    assert!(fast.inputs.lock().unwrap().is_empty());
                    // The immutable queue is still pending and the failed
                    // attempt released the store lease; a new watch can retry.
                    let mut retry = session(&runtime, &cx, &root);
                    let completed = require_durable_publication(
                        retry.advance(&cx, Instant::now()).await.unwrap().unwrap(),
                    )
                    .unwrap();
                    assert!(
                        completed
                            .path()
                            .join(FSFS_VECTOR_QUALITY_INDEX_FILE)
                            .exists()
                    );
                    assert!(fast.inputs.lock().unwrap().is_empty());
                });
            }
        }

        #[test]
        fn watch_rebuilds_old_catalogs_without_backlogs_and_changed_quality_producers() {
            for absent_backlog in [true, false] {
                run(|cx, fast, quality| async move {
                    let directory = tempfile::tempdir().unwrap();
                    let (runtime, _, root, before) =
                        pending_generation(&cx, directory.path()).await;
                    let selected = if absent_backlog {
                        let store = CompleteGenerationStore::open(&cx, &root).unwrap();
                        let build = store.begin(&cx).unwrap();
                        retained_reuse::copy_selected_generation(
                            &cx,
                            &runtime,
                            &store,
                            build.path(),
                        )
                        .unwrap();
                        let storage = Storage::open(StorageConfig {
                            db_path: build.path().join("catalog.sqlite"),
                            ..StorageConfig::default()
                        })
                        .unwrap();
                        assert!(
                            storage
                                .delete_index_metadata("fsfs.deferred_quality.v1")
                                .unwrap()
                        );
                        drop(storage);
                        require_durable_publication(
                            build
                                .publish(&cx, |_, path| {
                                    FsfsRuntime::validate_search_generation_at_root(
                                        path,
                                        SearchExecutionMode::Full,
                                    )
                                })
                                .unwrap(),
                        )
                        .unwrap()
                    } else {
                        set_test_quality_embedder(Some(Arc::new(Producer::new(
                            "watch-new-quality",
                        ))));
                        before
                    };
                    fast.inputs.lock().unwrap().clear();
                    assert!(
                        runtime
                            .complete_retained_quality(&cx, &root, &selected)
                            .await
                            .is_err()
                    );
                    assert!(fast.inputs.lock().unwrap().is_empty());
                    assert!(quality.inputs.lock().unwrap().is_empty());
                    let mut watching = session(&runtime, &cx, &root);
                    let next = require_durable_publication(
                        watching
                            .advance(&cx, Instant::now())
                            .await
                            .unwrap()
                            .unwrap(),
                    )
                    .unwrap();
                    assert!(watching.baseline.is_some());
                    assert_ne!(next, selected);
                    assert_ne!(
                        FsfsRuntime::read_index_sentinel(next.path())
                            .unwrap()
                            .unwrap()
                            .command,
                        "complete-quality"
                    );
                    assert!(next.path().join(FSFS_VECTOR_QUALITY_INDEX_FILE).exists());
                });
            }
        }
    }
}
