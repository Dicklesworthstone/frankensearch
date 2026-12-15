//! Owned, bounded Unix transport for complete-generation search.
//!
//! Index admission/ranking remain in the existing serve handler. The listener
//! and lock live at the store root, never inside a retained generation.

use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::future::{Future, poll_fn};
#[cfg(test)]
use std::io::Write;
use std::io::{self, ErrorKind, Read};
use std::os::unix::fs::{FileTypeExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::pin::pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::task::Poll;
use std::time::{Duration, Instant};

use asupersync::Cx;
use asupersync::runtime::reactor::Interest;
use frankensearch_core::{SearchError, SearchResult};
use serde::Serialize;

use super::super::{
    FSFS_DAEMON_CLIENT_IO_TIMEOUT_MS, FSFS_DAEMON_CONNECT_MAX_ATTEMPTS,
    FSFS_DAEMON_CONNECT_RETRY_DELAY_MS, FSFS_DAEMON_IDLE_TIMEOUT_MS, FSFS_DAEMON_REQUEST_MAX_BYTES,
    LiveRetainedSearchReader, RetainedSearchReader, SearchExecutionFlags, SearchExecutionMode,
    SearchExecutionResources, SearchServeRequest, SearchStreamResources,
    daemon_socket_path_capacity, degraded_search_mode, parse_search_execution_mode,
};
use super::{
    FsfsRuntime, complete_cli_error, emit_complete_serve_line, pressure_timestamp_ms,
    retained_search_checkpoint,
};

const IO_POLL_INTERVAL: Duration = Duration::from_millis(10);
// Complete stores own their endpoint beside the selection pointer, outside
// every immutable generation. Legacy query sockets use a separate hashed path.
const FSFS_DAEMON_SOCKET_FILE: &str = "fsfs-query.sock";

#[path = "complete_daemon_control.rs"]
mod control;

#[path = "complete_daemon_stream.rs"]
mod streaming;
use streaming::write_response;

#[path = "complete_daemon_forward.rs"]
mod forwarding;

#[path = "complete_daemon/admission.rs"]
mod admission;

static STREAM_SEQUENCE: AtomicU64 = AtomicU64::new(0);

type SessionState = (
    LiveRetainedSearchReader,
    HashMap<super::super::SearchCacheKey, Vec<crate::output_schema::SearchPayload>>,
);
type SharedSession = Arc<asupersync::sync::Mutex<SessionState>>;

/// The values a request observed, before its private cache can reject or
/// replace them. Generation and resource-mode changes invalidate this evidence.
struct CompleteDaemonCacheSnapshot {
    generation: crate::generation_store::PublishedGeneration,
    resource_mode: SearchExecutionMode,
    entries: HashMap<super::super::SearchCacheKey, Vec<crate::output_schema::SearchPayload>>,
}

impl CompleteDaemonCacheSnapshot {
    fn reconcile(
        &self,
        shared: &mut SessionState,
        session: &LiveRetainedSearchReader,
        completed: HashMap<super::super::SearchCacheKey, Vec<crate::output_schema::SearchPayload>>,
        successful: bool,
    ) {
        if shared.0.generation() != session.generation()
            || shared.0.reader.resources.resource_mode != session.reader.resources.resource_mode
        {
            return;
        }
        let original = (&self.generation == session.generation()
            && self.resource_mode == session.reader.resources.resource_mode)
            .then_some(&self.entries);
        if let Some(original) = original {
            for (key, expected) in original {
                // Rejection is request-local until it reaches this shared
                // cache. Never erase a different answer a concurrent request
                // installed after our snapshot, including on a failed reply.
                if !completed.contains_key(key) && shared.1.get(key) == Some(expected) {
                    shared.1.remove(key);
                }
            }
        }
        if !successful {
            return;
        }
        for (key, value) in completed {
            let expected = original.and_then(|entries| entries.get(&key));
            if expected == Some(&value) || shared.1.get(&key) != expected {
                continue;
            }
            // A rejected answer may have been recomputed under the same key.
            // Install that replacement as well as new keys, without clearing
            // unrelated answers merely because an existing entry changed.
            if !shared.1.contains_key(&key)
                && shared.1.len() >= super::super::FSFS_DAEMON_MAX_CACHE_ENTRIES
            {
                shared.1.clear();
            }
            shared.1.insert(key, value);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PeerOutcome {
    Search,
    Shutdown,
}

/// A failed search is not authority to stop the daemon. Providers can return
/// request-local cancellation without cancelling the listener's shared Cx.
/// Only an acknowledged control or the owner's checkpoint ends the service.
/// This reports connection disposition, never successful search completion;
/// the failed peer is closed without inventing or replaying a response.
fn stop_after_peer(cx: &Cx, result: SearchResult<PeerOutcome>) -> SearchResult<bool> {
    match result {
        Ok(PeerOutcome::Shutdown) => Ok(true),
        Ok(PeerOutcome::Search) => Ok(false),
        Err(error) => {
            retained_search_checkpoint(cx)?;
            tracing::debug!(
                error_code = error.diagnostic_code(),
                "complete-generation daemon client ended"
            );
            Ok(false)
        }
    }
}

/// Keep the singleton lock through listener teardown. The lock file is never
/// unlinked: replacing it would let two processes lock different inodes.
struct BoundCompleteSocket {
    listener: UnixListener,
    path: PathBuf,
    identity: (u64, u64),
    _lock: File,
}

impl BoundCompleteSocket {
    fn bind(path: PathBuf) -> SearchResult<Self> {
        // The default socket lives in its store root, so a root too deep for
        // sun_path cannot serve on it. Refuse before creating the lock,
        // instead of leaving it behind on bind()'s raw "shorter than SUN_LEN"
        // error.
        let capacity = daemon_socket_path_capacity();
        let length = path.as_os_str().len();
        if length >= capacity {
            return Err(SearchError::InvalidConfig {
                field: "complete_generation.daemon_socket".to_owned(),
                value: path.display().to_string(),
                reason: format!(
                    "the socket path is {length} bytes, but Unix sockets allow at most {}; name a shorter socket outside the store with --daemon-socket, or serve a store at a shorter path",
                    capacity - 1
                ),
            });
        }
        let lock = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
            .open(path.with_extension("lock"))?;
        if !lock.metadata()?.is_file() {
            return Err(complete_cli_error(
                "daemon_lock",
                "daemon lock is not a regular file",
            ));
        }
        rustix::fs::flock(&lock, rustix::fs::FlockOperation::NonBlockingLockExclusive).map_err(
            |source| SearchError::SubsystemError {
                subsystem: "fsfs.complete_generation.daemon_lock",
                source: Box::new(io::Error::from(source)),
            },
        )?;
        // Never steal a socket from a legacy/non-cooperating server: a
        // successful lock alone is not proof that an existing socket is
        // stale. A crashed daemon, or a reboot, leaves its socket behind; it
        // is replaced only once verified stale. The lock rules out a
        // cooperating owner, one refused connect rules out any listener, and
        // nobody can bind a path while it exists. Any other file stays.
        match fs::symlink_metadata(&path) {
            Ok(metadata)
                if metadata.file_type().is_socket() && control::refuses_connections(&path) =>
            {
                fs::remove_file(&path)?;
                tracing::info!(
                    socket = %path.display(),
                    "removed a verified stale complete-generation daemon socket"
                );
            }
            Ok(_) => {
                return Err(complete_cli_error(
                    "daemon_socket",
                    "socket path already exists; stop its owner or remove only a verified stale socket",
                ));
            }
            Err(error) if error.kind() == ErrorKind::NotFound => {}
            Err(error) => return Err(error.into()),
        }
        let listener = UnixListener::bind(&path)?;
        let metadata = fs::symlink_metadata(&path)?;
        let bound = Self {
            listener,
            path,
            identity: (metadata.dev(), metadata.ino()),
            _lock: lock,
        };
        // Construct the guard before fallible setup so setup errors also close
        // and remove precisely this endpoint while retaining singleton ownership.
        fs::set_permissions(&bound.path, fs::Permissions::from_mode(0o600))?;
        bound.listener.set_nonblocking(true)?;
        Ok(bound)
    }
}

impl Drop for BoundCompleteSocket {
    fn drop(&mut self) {
        if let Ok(metadata) = fs::symlink_metadata(&self.path)
            && metadata.file_type().is_socket()
            && (metadata.dev(), metadata.ino()) == self.identity
        {
            let _ = fs::remove_file(&self.path);
        }
    }
}

/// Polls whether a started daemon process has already exited.
pub(super) type DaemonExited = Box<dyn FnMut() -> io::Result<bool> + Send>;

/// What a test installs in place of the detached daemon process. It receives
/// the store root and the socket the daemon must bind.
#[cfg(test)]
pub(super) type TestDaemonSpawner = Box<dyn FnMut(&Path, &Path) -> Option<DaemonExited>>;

#[cfg(test)]
thread_local! {
    /// Tests cannot start the test binary as the daemon; with no spawner
    /// installed, nothing is started.
    static TEST_DAEMON_SPAWNER: std::cell::RefCell<Option<TestDaemonSpawner>> =
        std::cell::RefCell::new(None);
}

/// Installs a test spawner for this thread until the guard drops.
#[cfg(test)]
pub(super) struct TestDaemonSpawnerGuard;

#[cfg(test)]
impl TestDaemonSpawnerGuard {
    pub(super) fn install(spawner: TestDaemonSpawner) -> Self {
        TEST_DAEMON_SPAWNER.with(|slot| *slot.borrow_mut() = Some(spawner));
        Self
    }
}

#[cfg(test)]
impl Drop for TestDaemonSpawnerGuard {
    fn drop(&mut self) {
        TEST_DAEMON_SPAWNER.with(|slot| *slot.borrow_mut() = None);
    }
}

impl FsfsRuntime {
    /// Start this store's daemon as a legacy search starts its warm daemon,
    /// and report whether it accepts connections within the startup window.
    /// Model loading often outlasts the window on the first search, which then
    /// runs in process while the daemon finishes starting; later searches
    /// forward to it. A daemon that exits early (no models, a lost lock race,
    /// a refused socket path) ends the wait at once, and a failed spawn only
    /// costs the in-process search it was going to run anyway.
    pub(super) async fn start_complete_generation_daemon(
        &self,
        cx: &Cx,
        root: &Path,
        socket: &Path,
    ) -> SearchResult<bool> {
        if socket.as_os_str().len() >= daemon_socket_path_capacity() {
            return Ok(false);
        }
        let mut exited = match self.spawn_complete_generation_daemon(root, socket) {
            Ok(Some(exited)) => exited,
            Ok(None) => return Ok(false),
            Err(error) => {
                tracing::warn!(%error, "could not start the complete-generation daemon");
                return Ok(false);
            }
        };
        for _ in 0..FSFS_DAEMON_CONNECT_MAX_ATTEMPTS {
            retained_search_checkpoint(cx)?;
            if fs::symlink_metadata(socket).is_ok() && !control::refuses_connections(socket) {
                return Ok(true);
            }
            if exited().unwrap_or(true) {
                return Ok(false);
            }
            asupersync::time::sleep(
                cx.now(),
                Duration::from_millis(FSFS_DAEMON_CONNECT_RETRY_DELAY_MS),
            )
            .await;
        }
        Ok(false)
    }

    /// Ask the daemon on `socket` to stop, so that one started with this
    /// runtime's configuration can replace it, and wait as long as a start
    /// would for it to stop accepting. `false` means it did not stop in time
    /// (or refused the request); the caller then searches in process.
    pub(super) async fn retire_complete_generation_daemon(
        cx: &Cx,
        socket: &Path,
    ) -> SearchResult<bool> {
        let timeout = Duration::from_millis(FSFS_DAEMON_CLIENT_IO_TIMEOUT_MS);
        if let Err(error) = control::stop(cx, socket, timeout).await {
            tracing::warn!(
                error_code = crate::output_schema::error_code_for(&error),
                "could not stop the store's query daemon; searching in process"
            );
            return Ok(false);
        }
        Self::socket_released(cx, socket, FSFS_DAEMON_CONNECT_MAX_ATTEMPTS).await
    }

    /// `fsfs daemon --stop`: ask the daemon on `socket` to stop, wait until it
    /// no longer accepts (so a following start can bind), and print a receipt
    /// in the shape the legacy `--stop` prints.
    async fn stop_complete_generation_daemon(&self, cx: &Cx, socket: &Path) -> SearchResult<()> {
        // As long as the legacy stop waits for its daemon's process to exit.
        const STOP_WAIT_ATTEMPTS: usize = 400;

        let started = Instant::now();
        match control::stop(
            cx,
            socket,
            Duration::from_millis(FSFS_DAEMON_CLIENT_IO_TIMEOUT_MS),
        )
        .await
        {
            Ok(()) => {}
            // No socket, or one a dead daemon left behind: report that there
            // is nothing to stop, as the legacy stop does without a pid file,
            // rather than a bare filesystem error.
            Err(SearchError::Io(error))
                if matches!(
                    error.kind(),
                    ErrorKind::NotFound | ErrorKind::ConnectionRefused
                ) =>
            {
                return Err(SearchError::InvalidConfig {
                    field: "complete_generation.daemon_stop".to_owned(),
                    value: socket.display().to_string(),
                    reason: "no query daemon is listening on the store's socket; nothing to stop"
                        .to_owned(),
                });
            }
            Err(error) => return Err(error),
        }
        if !Self::socket_released(cx, socket, STOP_WAIT_ATTEMPTS).await? {
            return Err(SearchError::InvalidConfig {
                field: "complete_generation.daemon_stop".to_owned(),
                value: socket.display().to_string(),
                reason: "the query daemon acknowledged the stop but still accepts connections"
                    .to_owned(),
            });
        }
        let elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
        if self.cli_input.format == crate::OutputFormat::Table {
            println!(
                "daemon: stopped the query daemon on {} after {elapsed_ms}ms",
                socket.display()
            );
        } else {
            let receipt = serde_json::json!({
                "stopped": true,
                "socket": socket.display().to_string(),
                "elapsed_ms": elapsed_ms,
            });
            println!("{receipt}");
        }
        Ok(())
    }

    /// Wait, polling `attempts` times, until nothing accepts on `socket` (it
    /// is gone or refuses connections).
    async fn socket_released(cx: &Cx, socket: &Path, attempts: usize) -> SearchResult<bool> {
        for _ in 0..attempts {
            retained_search_checkpoint(cx)?;
            if fs::symlink_metadata(socket).is_err() || control::refuses_connections(socket) {
                return Ok(true);
            }
            asupersync::time::sleep(
                cx.now(),
                Duration::from_millis(FSFS_DAEMON_CONNECT_RETRY_DELAY_MS),
            )
            .await;
        }
        Ok(false)
    }

    // The daemon binds exactly the socket this client resolved, the store's
    // own or a named one.
    #[cfg(not(test))]
    fn spawn_complete_generation_daemon(
        &self,
        root: &Path,
        socket: &Path,
    ) -> SearchResult<Option<DaemonExited>> {
        let mut child = self.spawn_detached_fsfs([
            "daemon".into(),
            "--index-dir".into(),
            root.into(),
            "--daemon-socket".into(),
            socket.into(),
            "--idle-timeout-ms".into(),
            FSFS_DAEMON_IDLE_TIMEOUT_MS.to_string().into(),
        ])?;
        Ok(Some(Box::new(move || Ok(child.try_wait()?.is_some()))))
    }

    // Same signature as the process spawner it stands in for.
    #[cfg(test)]
    #[allow(clippy::unnecessary_wraps, clippy::unused_self)]
    fn spawn_complete_generation_daemon(
        &self,
        root: &Path,
        socket: &Path,
    ) -> SearchResult<Option<DaemonExited>> {
        Ok(TEST_DAEMON_SPAWNER.with(|slot| {
            slot.borrow_mut()
                .as_mut()
                .and_then(|spawn| spawn(root, socket))
        }))
    }

    /// Drive up to eight owned queries against admitted reader snapshots.
    /// Incomplete senders do not block other clients, and an exactly
    /// decoded shutdown can interrupt pending execution before acknowledgment.
    /// Intake/queue time is bounded separately from each search's delivery
    /// budget. No detached worker owns a reader, socket, or request after return.
    #[allow(clippy::future_not_send)] // All framing and search futures remain on this task.
    pub(super) async fn run_complete_generation_daemon(
        &self,
        cx: &Cx,
        root: &Path,
    ) -> SearchResult<()> {
        retained_search_checkpoint(cx)?;
        let socket_path = self.complete_generation_socket_path(root)?;
        if self.cli_input.daemon_stop {
            // Stop must remain usable when selection or model admission fails.
            // It must never acquire a listener lock or start a replacement.
            return self.stop_complete_generation_daemon(cx, &socket_path).await;
        }
        // Admit before opening the transport: no listening socket claims a
        // ready service while its generation or semantic producer is invalid.
        // Preserve the caller's capabilities. A pool handle alone cannot
        // manufacture the live spawn context needed by asynchronous workers.
        // The CLI installs and owns its model capacity before entering here.
        let runtime = self.clone().with_daemon_coalescers();
        let cx = cx.clone();
        let session = runtime.open_live_retained_search(&cx, root).await?;
        retained_search_checkpoint(&cx)?;
        let bound = BoundCompleteSocket::bind(socket_path)?;
        let shared = Arc::new(asupersync::sync::Mutex::new((session, HashMap::new())));
        let cache_enabled = std::env::var_os("FSFS_DISABLE_QUERY_CACHE").is_none();
        let idle_timeout = control::idle_timeout(self.cli_input.daemon_idle_timeout_ms);
        let peer_timeout = Duration::from_millis(FSFS_DAEMON_CLIENT_IO_TIMEOUT_MS);
        let mut intake = admission::Intake::new(peer_timeout);
        let mut active = Vec::new();
        loop {
            retained_search_checkpoint(&cx)?;
            let request = match intake
                .next_concurrent(&cx, &bound.listener, idle_timeout, &mut active)
                .await?
            {
                admission::Event::Idle => return Ok(()),
                admission::Event::Finished(result) => {
                    if stop_after_peer(&cx, result)? {
                        return Ok(());
                    }
                    continue;
                }
                admission::Event::Peer(request) => request,
            };
            if request.is_shutdown() {
                // Drop every request's readers and writer clones before the
                // acknowledgment. Native dispatch has its own draining owner.
                active.clear();
                let (mut peer, _) = request.into_parts();
                // An acknowledged stop must not subsequently be relabelled by
                // a driver checkpoint. Only the strict decoder mints this flag.
                let result =
                    write_response(&cx, &mut peer, control::SHUTDOWN_RESPONSE, peer_timeout)
                        .await
                        .map(|()| PeerOutcome::Shutdown);
                if stop_after_peer(&cx, result)? {
                    return Ok(());
                }
                intake.completed();
                continue;
            }
            active.push(Box::pin(runtime.execute_complete_daemon_peer(
                &cx,
                Arc::clone(&shared),
                request,
                peer_timeout,
                cache_enabled,
            )));
        }
    }

    async fn execute_complete_daemon_peer(
        &self,
        cx: &Cx,
        shared: SharedSession,
        request: admission::ReadyPeer,
        peer_timeout: Duration,
        cache_enabled: bool,
    ) -> SearchResult<PeerOutcome> {
        let _query = self
            .daemon_coalescers
            .as_ref()
            .map(|services| services.enter());
        let (mut peer, bytes) = request.into_parts();
        let (budget, mode) = if forwarding::is_forwarded(&bytes) {
            forwarding::admission_policy(&bytes)
                .unwrap_or((peer_timeout, SearchExecutionMode::LexicalOnly))
        } else {
            parse_request(&bytes)
                .and_then(|(request, _)| {
                    Ok((
                        self.complete_request_delivery_budget(&request),
                        self.search_mode_for_query(
                            &request.query,
                            parse_search_execution_mode(request.mode.as_deref())?,
                        )?,
                    ))
                })
                .unwrap_or((peer_timeout, SearchExecutionMode::LexicalOnly))
        };
        let prepare_fast = matches!(
            degraded_search_mode(self.config.pressure.degradation_override, mode),
            Ok(SearchExecutionMode::Full | SearchExecutionMode::FastOnly)
        );
        let connection = streaming::PhaseWriter::new(&peer)?;
        Box::pin(run_request(
            cx,
            budget,
            streaming::drive(cx, &connection, async {
                if is_ready_probe(&bytes) {
                    // Snapshot the admitted resources before probing the
                    // published metadata outside the shared state lock.
                    let (format, index_root, vector_index, fast_embedder_loaded) = {
                        let state =
                            asupersync::sync::OwnedMutexGuard::lock(Arc::clone(&shared), cx)
                                .await
                                .map_err(|error| {
                                    complete_cli_error("daemon_admission", &error.to_string())
                                })?;
                        let resources = &state.0.reader.resources;
                        (
                            state.0.reader.runtime.cli_input.format.to_string(),
                            resources.index_root.clone(),
                            resources.vector_index.clone(),
                            resources.fast_embedder.is_some(),
                        )
                    };
                    let ready = encode_response(&Self::search_serve_ready_event(
                        format,
                        &index_root,
                        vector_index.as_deref(),
                        fast_embedder_loaded,
                    ))?;
                    write_response(cx, &mut peer, &ready, peer_timeout).await?;
                    return Ok(PeerOutcome::Search);
                }
                let request = self.snapshot_complete_daemon_request(
                    cx,
                    &shared,
                    &bytes,
                    prepare_fast,
                    cache_enabled,
                );
                let ((mut session, mut cache), opening_mode) = match Box::pin(request).await {
                    Ok(snapshot) => snapshot,
                    Err(error) if forwarding::is_forwarded(&bytes) => {
                        return forwarding::refuse_admission(
                            cx,
                            self,
                            &mut peer,
                            &bytes,
                            peer_timeout,
                            error,
                        )
                        .await;
                    }
                    Err(error) => {
                        // Keep the original typed refusal and stream boundary:
                        // shared admission failure never authorizes stale retrieval.
                        return serve_peer_bytes(
                            cx,
                            self,
                            &mut peer,
                            peer_timeout,
                            &bytes,
                            |request| self.complete_request_delivery_budget(request),
                            |_, _| async {
                                Err::<Option<super::super::SearchServeResponse>, _>(error)
                            },
                        )
                        .await;
                    }
                };
                let original_cache = CompleteDaemonCacheSnapshot {
                    generation: session.generation().clone(),
                    resource_mode: session.reader.resources.resource_mode,
                    entries: cache.clone(),
                };
                let result = if forwarding::is_forwarded(&bytes) {
                    // Forwarded and raw requests retain the same generation,
                    // cache, configuration admission and no-replay contracts.
                    Box::pin(forwarding::serve(
                        cx,
                        self,
                        &mut session,
                        &mut peer,
                        &bytes,
                        peer_timeout,
                        cache_enabled.then_some(&mut cache),
                    ))
                    .await
                } else {
                    let session = &mut session;
                    let cache = &mut cache;
                    Box::pin(serve_peer_bytes(
                        cx,
                        self,
                        &mut peer,
                        peer_timeout,
                        &bytes,
                        |request| self.complete_request_delivery_budget(request),
                        |request, output| async move {
                            // A cached request must pass selection admission too.
                            // Refresh never swaps on failure and we never consult
                            // old cache/resources after a failed refresh.
                            if session.refresh(cx).await? {
                                cache.clear();
                            }
                            if let Some(mut output) = output {
                                session
                                    .reader
                                    .runtime
                                    .stream_complete_search_request(
                                        cx,
                                        request,
                                        &mut session.reader.resources,
                                        &mut output,
                                    )
                                    .await?;
                                return Ok(None);
                            }
                            session
                                .reader
                                .runtime
                                .execute_search_serve_request(
                                    cx,
                                    request,
                                    &mut session.reader.resources,
                                    cache,
                                    cache_enabled,
                                )
                                .await
                                .map(Some)
                        },
                    ))
                    .await
                };
                let mut state = if let Ok(state) = shared.try_lock_owned() {
                    state
                } else {
                    match asupersync::sync::OwnedMutexGuard::lock(Arc::clone(&shared), cx).await {
                        Ok(state) => state,
                        Err(error) => {
                            return match result {
                                Err(original) => Err(original),
                                Ok(_) => {
                                    Err(complete_cli_error("daemon_completion", &error.to_string()))
                                }
                            };
                        }
                    }
                };
                // Rejected local entries still need eviction when this peer
                // was cancelled. Do not admit new results after cancellation.
                let checkpoint = retained_search_checkpoint(cx);
                if result.is_ok()
                    && checkpoint.is_ok()
                    && matches!(
                        (opening_mode, session.reader.resources.resource_mode),
                        (
                            SearchExecutionMode::LexicalOnly,
                            SearchExecutionMode::Full
                                | SearchExecutionMode::FastOnly
                                | SearchExecutionMode::QualityOnly
                        ) | (
                            SearchExecutionMode::FastOnly | SearchExecutionMode::QualityOnly,
                            SearchExecutionMode::Full
                        )
                    )
                    && original_cache.generation == *session.generation()
                    && state.0.generation() == session.generation()
                    && state.0.reader.resources.resource_mode == opening_mode
                {
                    // The service opens lexically before receiving a query.
                    // Retain a successful request's wider tiers so subsequent
                    // semantic queries can reuse its resources and answer cache.
                    // Never replace a concurrent publication or mode change,
                    // and never let a lexical request downgrade a warm reader.
                    state.0.reader.resources = session.reader.resources.clone();
                    state.1.clear();
                }
                if cache_enabled {
                    original_cache.reconcile(
                        &mut state,
                        &session,
                        cache,
                        result.is_ok() && checkpoint.is_ok(),
                    );
                }
                let outcome = result?;
                checkpoint?;
                if state.0.generation() == session.generation() {
                    let current = &mut state.0.reader.resources;
                    let completed = &mut session.reader.resources;
                    if current.resource_mode == completed.resource_mode {
                        if current.fast_embedder.is_none() && completed.fast_embedder.is_some() {
                            current.fast_embedder = completed.fast_embedder.take();
                            current.fast_embedder_attempted = true;
                        }
                        if current.quality_embedder.is_none()
                            && completed.quality_embedder.is_some()
                        {
                            current.quality_embedder = completed.quality_embedder.take();
                            current.quality_embedder_attempted = true;
                        }
                    }
                }
                Ok(outcome)
            }),
        ))
        .await
    }

    async fn snapshot_complete_daemon(
        &self,
        cx: &Cx,
        shared: &SharedSession,
        prepare_fast: bool,
    ) -> SearchResult<LiveRetainedSearchReader> {
        let mut state = asupersync::sync::OwnedMutexGuard::lock(Arc::clone(shared), cx)
            .await
            .map_err(|error| complete_cli_error("daemon_admission", &error.to_string()))?;
        if state.0.refresh(cx).await? {
            state.1.clear();
        }
        let runtime = state.0.reader.runtime.clone();
        let resources = &mut state.0.reader.resources;
        if prepare_fast
            && matches!(
                resources.resource_mode,
                SearchExecutionMode::Full | SearchExecutionMode::FastOnly
            )
            && resources.vector_index.is_some()
        {
            runtime.maybe_prepare_fast_embedder(cx, resources).await?;
        }
        let services = self
            .daemon_coalescers
            .as_ref()
            .expect("daemon services installed");
        if prepare_fast {
            if let Some(admitted) = &mut resources.fast_embedder {
                admitted.enable_daemon_dispatch(cx, services).await?;
            }
        }
        state.0.validate_store_root()?;
        Ok(LiveRetainedSearchReader {
            store: state.0.store.clone(),
            root_directory: Arc::clone(&state.0.root_directory),
            reader: RetainedSearchReader {
                runtime,
                generation: state.0.reader.generation.clone(),
                resources: state.0.reader.resources.clone(),
            },
        })
    }

    /// Retain the reader independently of cache use, then copy only this
    /// request's exact answer. Large unrelated answers stay in shared storage.
    async fn snapshot_complete_daemon_request(
        &self,
        cx: &Cx,
        shared: &SharedSession,
        bytes: &[u8],
        prepare_fast: bool,
        cache_enabled: bool,
    ) -> SearchResult<(SessionState, SearchExecutionMode)> {
        let mut session = self
            .snapshot_complete_daemon(cx, shared, prepare_fast)
            .await?;
        let opening_mode = session.reader.resources.resource_mode;
        let mut cache = HashMap::new();
        if !cache_enabled {
            return Ok(((session, cache), opening_mode));
        }
        let prepared = async {
            let request = if forwarding::is_forwarded(bytes) {
                forwarding::cache_request(self, &session, bytes)?
            } else {
                let (request, streamed) = parse_request(bytes)?;
                (!streamed).then(|| (session.reader.runtime.clone(), request))
            };
            let Some((runtime, request)) = request else {
                return Ok(None);
            };
            let mode = runtime.search_mode_for_query(
                &request.query,
                parse_search_execution_mode(request.mode.as_deref())?,
            )?;
            let limit = request.limit.unwrap_or_else(|| {
                runtime
                    .cli_input
                    .overrides
                    .limit
                    .unwrap_or(runtime.config.search.default_limit)
            });
            let mut runtime = runtime.with_search_serve_request_policy(&request)?;
            runtime.validate_semantic_model_selection(mode)?;
            // A retained daemon may have opened this generation for a narrower
            // mode. Admit the requested tiers on its private snapshot before
            // deciding whether this request can use a cross-encoder.
            runtime
                .rebind_search_resources_if_generation_changed(
                    cx,
                    mode,
                    &mut session.reader.resources,
                )
                .await?;
            // Reranker initialization may await work. Never hold the shared
            // reader lock while preparing this request's exact model key.
            runtime
                .prepare_search_reranker(cx, &request.query, limit, mode, &session.reader.resources)
                .await?;
            let key = runtime.search_cache_key(&request.query, limit, mode)?;
            Ok::<_, SearchError>(Some((runtime, key)))
        }
        .await;
        retained_search_checkpoint(cx)?;
        // Request execution owns the canonical error/framing contract. A
        // failed key projection cannot authorize an answer; let the ordinary
        // handler report that failure through its existing transport path.
        let Ok(Some((prepared, key))) = prepared else {
            return Ok(((session, cache), opening_mode));
        };
        // Freeze even an unavailable reranker for this request, matching the
        // key selected above. A concurrent successful load remains available
        // to future requests through the shared runtime's original slot.
        session.reader.runtime.reranker = prepared.reranker;
        let state = asupersync::sync::OwnedMutexGuard::lock(Arc::clone(shared), cx)
            .await
            .map_err(|error| complete_cli_error("daemon_admission", &error.to_string()))?;
        if state.0.generation() == session.generation()
            && state.0.reader.resources.resource_mode == session.reader.resources.resource_mode
            && let Some(payloads) = state.1.get(&key)
        {
            cache.insert(key, payloads.clone());
        }
        Ok(((session, cache), opening_mode))
    }

    /// Raw streams use the same typed request mode as buffered searches. Admit
    /// its required primary before exposing Started; a rejected quality request
    /// cannot turn into a lexical answer or advertise a fast-tier producer.
    async fn stream_complete_search_request(
        &self,
        cx: &Cx,
        request: SearchServeRequest,
        resources: &mut SearchExecutionResources,
        output: &mut streaming::PhaseWriter,
    ) -> SearchResult<()> {
        let requested_mode = parse_search_execution_mode(request.mode.as_deref())?;
        let mut runtime = self.with_search_serve_request_policy(&request)?;
        runtime.quality_budget_started_at = None;
        let mode = runtime.search_mode_for_query(&request.query, requested_mode)?;
        runtime.validate_semantic_model_selection(mode)?;
        runtime
            .rebind_search_resources_if_generation_changed(cx, mode, resources)
            .await?;
        let limit = request.limit.unwrap_or(runtime.config.search.default_limit);
        runtime
            .prepare_search_reranker(cx, &request.query, limit, mode, resources)
            .await?;
        if matches!(mode, SearchExecutionMode::QualityOnly) {
            runtime.quality_budget_started_at = Some(cx.now());
            runtime
                .with_quality_deadline(cx, runtime.admit_required_quality(cx, resources))
                .await?;
        }
        runtime.cli_input.command = crate::CliCommand::Search;
        runtime.cli_input.format = crate::OutputFormat::Jsonl;
        runtime.cli_input.stream = true;
        runtime.cli_input.daemon = false;
        runtime.cli_input.daemon_socket = None;
        runtime.cli_input.query = Some(request.query.clone());
        let stream_id = format!(
            "complete-{}-{}-{}",
            pressure_timestamp_ms(),
            std::process::id(),
            STREAM_SEQUENCE.fetch_add(1, Ordering::Relaxed),
        );
        runtime
            .run_search_stream_command_with_writer(
                cx,
                &request.query,
                limit,
                &stream_id,
                output,
                Some(SearchStreamResources {
                    resources,
                    flags: SearchExecutionFlags {
                        include_snippets: true,
                        persist_explain_session: false,
                    },
                    requested_mode,
                }),
            )
            .await
    }

    fn complete_request_delivery_budget(&self, request: &SearchServeRequest) -> Duration {
        Self::search_daemon_delivery_budget(
            request
                .quality_timeout_ms
                .unwrap_or(self.config.search.quality_timeout_ms),
            request.rerank.unwrap_or(self.config.search.rerank),
            request
                .rerank_timeout_ms
                .unwrap_or(self.config.search.rerank_timeout_ms),
        )
    }

    pub(super) fn complete_generation_socket_path(&self, root: &Path) -> SearchResult<PathBuf> {
        let root = fs::canonicalize(root)?;
        let path = self.cli_input.daemon_socket.as_ref().map_or_else(
            || root.join(FSFS_DAEMON_SOCKET_FILE),
            |path| {
                if path.is_absolute() {
                    path.clone()
                } else {
                    root.join(path)
                }
            },
        );
        // A named socket may live in the store root or, as a legacy
        // --daemon-socket may, in any existing directory outside the store.
        // Never inside the store's own subdirectories: they hold the sealed
        // bundles and reader pins. The .sock name keeps its lock
        // (`<name>.lock`, created next to it) off any file the caller named,
        // and no directory is created for it.
        let parent = path.parent().ok_or_else(|| {
            complete_cli_error("daemon_socket", "socket must have a parent directory")
        })?;
        // Name the refused path and the root it relates to: the shared helper
        // leaves the value empty, which hid both.
        let refusal = |reason: String| SearchError::InvalidConfig {
            field: "complete_generation.daemon_socket".to_owned(),
            value: path.display().to_string(),
            reason,
        };
        let parent = match fs::canonicalize(parent) {
            Ok(parent) => parent,
            Err(error) if error.kind() == ErrorKind::NotFound => {
                return Err(refusal(format!(
                    "the socket's directory {} does not exist; create it first",
                    parent.display()
                )));
            }
            Err(error) => return Err(error.into()),
        };
        if (parent != root && parent.starts_with(&root))
            || path.extension().and_then(|extension| extension.to_str()) != Some("sock")
        {
            return Err(refusal(format!(
                "complete-generation sockets must end in .sock and live in the store root {} or outside the store, never inside its generation or reader directories",
                root.display()
            )));
        }
        // Another store's root holds that store's own sockets and locks.
        let pointer = parent.join(crate::generation_store::COMPLETE_GENERATION_POINTER);
        if parent != root && fs::symlink_metadata(pointer).is_ok() {
            return Err(refusal(format!(
                "{} is another complete-generation store's root; name a socket in the store root {} or in a directory that is no store's root",
                parent.display(),
                root.display()
            )));
        }
        let name = path
            .file_name()
            .ok_or_else(|| complete_cli_error("daemon_socket", "socket must have a file name"))?;
        Ok(parent.join(name))
    }
}

/// The execution closure is shared with the ordinary serve implementation;
/// transport errors never trigger an in-process retry or a stale-reader query.
#[cfg(test)]
async fn serve_peer<T, F, Fut>(
    cx: &Cx,
    peer: &mut UnixStream,
    timeout: Duration,
    execute: F,
) -> SearchResult<PeerOutcome>
where
    T: Serialize,
    F: FnOnce(SearchServeRequest, Option<streaming::PhaseWriter>) -> Fut,
    Fut: Future<Output = SearchResult<Option<T>>>,
{
    let bytes = read_request(cx, peer, timeout).await?;
    let runtime = FsfsRuntime::new(crate::FsfsConfig::default());
    serve_peer_bytes(cx, &runtime, peer, timeout, &bytes, |_| timeout, execute).await
}

async fn serve_peer_bytes<T, F, Fut>(
    cx: &Cx,
    runtime: &FsfsRuntime,
    peer: &mut UnixStream,
    timeout: Duration,
    bytes: &[u8],
    execution_budget: impl FnOnce(&SearchServeRequest) -> Duration,
    execute: F,
) -> SearchResult<PeerOutcome>
where
    T: Serialize,
    F: FnOnce(SearchServeRequest, Option<streaming::PhaseWriter>) -> Fut,
    Fut: Future<Output = SearchResult<Option<T>>>,
{
    retained_search_checkpoint(cx)?;
    match control::is_shutdown_request(bytes) {
        Ok(true) => {
            // No model/search work and no selection refresh for an explicit
            // control. A failed acknowledgment never claims a successful stop.
            write_response(cx, peer, control::SHUTDOWN_RESPONSE, timeout).await?;
            return Ok(PeerOutcome::Shutdown);
        }
        Ok(false) => {}
        Err(error) => {
            let response = encode_response(&FsfsRuntime::search_serve_error_response(
                "", "full", &error, None,
            ))?;
            write_response(cx, peer, &response, timeout).await?;
            return Ok(PeerOutcome::Search);
        }
    }
    let request = parse_request(bytes);
    let response = match request {
        Err(error) => encode_response(&FsfsRuntime::search_serve_error_response(
            "", "full", &error, None,
        ))?,
        Ok((request, stream)) => {
            let search_timeout = execution_budget(&request);
            let recovery = runtime.search_serve_recovery_context(&request);
            let query = request.query.clone();
            let mode = request.mode.clone().unwrap_or_else(|| "full".to_owned());
            if stream {
                if let Err(error) = streaming::validate_request(bytes) {
                    encode_response(&FsfsRuntime::search_serve_error_response(
                        query,
                        mode,
                        &error,
                        recovery.as_ref(),
                    ))?
                } else {
                    let output = streaming::PhaseWriter::new(peer)?;
                    let result = run_request(
                        cx,
                        search_timeout,
                        streaming::drive(cx, &output, async {
                            execute(request, Some(output.clone())).await
                        }),
                    )
                    .await;
                    match result {
                        Ok(None) => return Ok(PeerOutcome::Search),
                        Ok(Some(_)) => {
                            return Err(complete_cli_error(
                                "daemon_stream",
                                "stream producer returned a buffered response",
                            ));
                        }
                        Err(error @ SearchError::Cancelled { .. }) => return Err(error),
                        Err(error) if output.emitted() => return Err(error),
                        Err(error) => encode_response(&FsfsRuntime::search_serve_error_response(
                            query,
                            mode,
                            &error,
                            recovery.as_ref(),
                        ))?,
                    }
                }
            } else {
                retained_search_checkpoint(cx)?;
                // Monitor the response half even before there is anything to
                // write. Keep executor setup lazy, inside both the connection
                // and deadline checks. The buffered executor receives no writer:
                // this driver cannot introduce stream/probe bytes into its reply.
                let output = streaming::PhaseWriter::new(peer)?;
                let result = run_request(
                    cx,
                    search_timeout,
                    streaming::drive(cx, &output, async { execute(request, None).await }),
                )
                .await;
                match result {
                    Ok(Some(response)) => match encode_response(&response) {
                        Ok(bytes) => bytes,
                        Err(error) => encode_response(&FsfsRuntime::search_serve_error_response(
                            query,
                            mode,
                            &error,
                            recovery.as_ref(),
                        ))?,
                    },
                    Ok(None) => {
                        return Err(complete_cli_error(
                            "daemon_response",
                            "buffered request completed without a response",
                        ));
                    }
                    Err(error @ SearchError::Cancelled { .. }) => return Err(error),
                    Err(error) => encode_response(&FsfsRuntime::search_serve_error_response(
                        query,
                        mode,
                        &error,
                        recovery.as_ref(),
                    ))?,
                }
            }
        }
    };
    write_response(cx, peer, &response, timeout).await?;
    Ok(PeerOutcome::Search)
}

fn parse_request(bytes: &[u8]) -> SearchResult<(SearchServeRequest, bool)> {
    let raw = std::str::from_utf8(bytes)
        .map_err(|_| complete_cli_error("daemon_request", "request is not UTF-8"))?
        .trim();
    // The established buffered request type intentionally has no stream field.
    // Inspect the transport selector before serde can ignore that extra field.
    let stream = if raw.starts_with('{') {
        let value: serde_json::Value = serde_json::from_str(raw)
            .map_err(|error| complete_cli_error("daemon_request", &error.to_string()))?;
        match value.get("stream") {
            None => false,
            Some(serde_json::Value::Bool(stream)) => *stream,
            Some(_) => {
                return Err(complete_cli_error(
                    "daemon_request",
                    "stream must be a boolean",
                ));
            }
        }
    } else {
        false
    };
    FsfsRuntime::parse_search_serve_request(raw).map(|request| (request, stream))
}

/// Own the request future until completion, cancellation or its deadline.
///
/// Read/write timeouts alone do not bound an asynchronous admission or search
/// that never completes. Periodic checkpoints also observe a shutdown even
/// when that future never wakes itself. Dropping a timed-out future releases
/// its borrows before the next peer; it must not cancel the shared daemon Cx.
/// This is cooperative: a synchronous poll that blocks cannot be preempted.
async fn run_request<T>(
    cx: &Cx,
    timeout: Duration,
    request: impl Future<Output = SearchResult<T>>,
) -> SearchResult<T> {
    let mut request = pin!(request);
    let mut deadline = pin!(asupersync::time::sleep(cx.now(), timeout));
    loop {
        let mut tick = pin!(asupersync::time::sleep(cx.now(), IO_POLL_INTERVAL));
        let result = poll_fn(|task| {
            if let Err(error) = retained_search_checkpoint(cx) {
                return Poll::Ready(Err(error));
            }
            if deadline.as_mut().poll(task).is_ready() {
                return Poll::Ready(Err(io::Error::new(
                    ErrorKind::TimedOut,
                    "complete-generation daemon search deadline exceeded",
                )
                .into()));
            }
            if let Poll::Ready(result) = request.as_mut().poll(task) {
                return Poll::Ready(retained_search_checkpoint(cx).and(result).map(Some));
            }
            if tick.as_mut().poll(task).is_ready() {
                Poll::Ready(Ok(None))
            } else {
                Poll::Pending
            }
        })
        .await?;
        if let Some(result) = result {
            return Ok(result);
        }
        admission::yield_turn(cx).await?;
    }
}

/// `ready` or `:ready`, as the legacy query daemon accepts them.
fn is_ready_probe(bytes: &[u8]) -> bool {
    matches!(
        std::str::from_utf8(bytes).map(str::trim),
        Ok("ready" | ":ready")
    )
}

fn encode_response<T: Serialize>(response: &T) -> SearchResult<Vec<u8>> {
    let mut bytes = Vec::new();
    // Same schema and byte limit as stdio, with no partially encoded record
    // exposed when serialization or the response-size bound fails.
    emit_complete_serve_line(response, &mut bytes)?;
    Ok(bytes)
}

async fn read_request(cx: &Cx, peer: &UnixStream, timeout: Duration) -> SearchResult<Vec<u8>> {
    let mut input = peer;
    read_request_from(cx, &mut input, Some(peer), timeout, IO_POLL_INTERVAL).await
}

async fn read_request_from(
    cx: &Cx,
    peer: &mut impl Read,
    source: Option<&UnixStream>,
    timeout: Duration,
    poll_interval: Duration,
) -> SearchResult<Vec<u8>> {
    let started = Instant::now();
    let mut bytes = Vec::new();
    let mut chunk = [0_u8; 8192];
    let mut turn_bytes = 0;
    let mut turn_calls = 0;
    let mut registration = None;
    loop {
        retained_search_checkpoint(cx)?;
        if started.elapsed() >= timeout {
            return Err(
                io::Error::new(ErrorKind::TimedOut, "daemon request deadline exceeded").into(),
            );
        }
        // A large immediately readable frame or repeated EINTR must yield to
        // other admitted peers, shutdown controls and the owner checkpoint.
        if turn_bytes >= 64 * 1024 || turn_calls == 32 {
            admission::yield_turn(cx).await?;
            turn_bytes = 0;
            turn_calls = 0;
            continue;
        }
        let remaining = (FSFS_DAEMON_REQUEST_MAX_BYTES + 1 - bytes.len())
            .min(chunk.len())
            .min(64 * 1024 - turn_bytes);
        turn_calls += 1;
        let count = match peer.read(&mut chunk[..remaining]) {
            Ok(count) => count,
            Err(error) if error.kind() == ErrorKind::WouldBlock => {
                turn_bytes = 0;
                turn_calls = 0;
                let wait = poll_interval.min(timeout.saturating_sub(started.elapsed()));
                let mut fallback = pin!(asupersync::time::sleep(cx.now(), wait));
                let Some(count) = poll_fn(|task| {
                    retained_search_checkpoint(cx)?;
                    if started.elapsed() >= timeout || fallback.as_mut().poll(task).is_ready() {
                        return Poll::Ready(Ok(None));
                    }
                    let Some(source) = source else {
                        return Poll::Pending;
                    };
                    if !admission::arm_io(
                        cx,
                        source,
                        &mut registration,
                        Interest::READABLE,
                        task.waker(),
                    ) {
                        return Poll::Pending;
                    }
                    // Check again after arming to close the registration race.
                    // The timer still covers deadlines and runtimes without I/O.
                    match peer.read(&mut chunk[..remaining]) {
                        Ok(count) => Poll::Ready(Ok(Some(count))),
                        Err(error) if error.kind() == ErrorKind::WouldBlock => Poll::Pending,
                        Err(error) if error.kind() == ErrorKind::Interrupted => {
                            Poll::Ready(Ok(None))
                        }
                        Err(error) => Poll::Ready(Err(SearchError::Io(error))),
                    }
                })
                .await?
                else {
                    admission::yield_turn(cx).await?;
                    continue;
                };
                turn_calls = 1;
                count
            }
            Err(error) if error.kind() == ErrorKind::Interrupted => continue,
            Err(error) => return Err(error.into()),
        };
        if count == 0 {
            if bytes.is_empty() {
                return Err(
                    io::Error::new(ErrorKind::UnexpectedEof, "empty daemon request").into(),
                );
            }
            return Ok(bytes);
        }
        turn_bytes += count;
        let newline = chunk[..count].iter().position(|byte| *byte == b'\n');
        let end = newline.map_or(count, |offset| offset + 1);
        bytes.extend_from_slice(&chunk[..end]);
        if bytes.len() > FSFS_DAEMON_REQUEST_MAX_BYTES {
            return Err(complete_cli_error(
                "daemon_request",
                "request exceeds 1 MiB limit",
            ));
        }
        if newline.is_some() {
            return Ok(bytes);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use asupersync::test_utils::run_test_with_cx;
    use std::io::BufRead;
    use std::net::Shutdown;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    struct MarkReleased(Arc<AtomicBool>);

    fn finish_parked_frame(io_driver: bool, prefix: &[u8], suffix: Option<&[u8]>) -> Vec<u8> {
        let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
            .enable_platform_reactor(io_driver)
            .build()
            .unwrap();
        runtime.block_on(async {
            let cx = Cx::current().expect("caller-owned runtime");
            let (mut client, server) = UnixStream::pair().unwrap();
            server.set_nonblocking(true).unwrap();
            client.write_all(prefix).unwrap();
            let mut input = &server;
            let fallback = if io_driver {
                Duration::from_secs(5)
            } else {
                IO_POLL_INTERVAL
            };
            let mut frame = pin!(read_request_from(
                &cx,
                &mut input,
                Some(&server),
                Duration::from_secs(10),
                fallback,
            ));
            let mut guard = pin!(asupersync::time::sleep(cx.now(), Duration::from_secs(2)));
            let mut sent = false;
            let bytes = poll_fn(|task| {
                if guard.as_mut().poll(task).is_ready() {
                    return Poll::Ready(None);
                }
                if let Poll::Ready(result) = frame.as_mut().poll(task) {
                    return Poll::Ready(Some(result.unwrap()));
                }
                if !sent {
                    // Complete the frame only after the reader is parked.
                    if let Some(suffix) = suffix {
                        client.write_all(suffix).unwrap();
                    } else {
                        client.shutdown(Shutdown::Write).unwrap();
                    }
                    sent = true;
                }
                Poll::Pending
            })
            .await
            .expect("the split frame must wake the reader before its guard deadline");
            assert!(sent);
            bytes
        })
    }

    #[test]
    fn split_socket_frame_wakes_before_the_fallback_tick() {
        assert_eq!(
            finish_parked_frame(true, b":re", Some(b"ady\n")),
            b":ready\n"
        );
        assert_eq!(finish_parked_frame(true, b":ready", None), b":ready");
    }

    #[test]
    fn split_socket_frame_uses_the_timer_without_a_reactor() {
        assert_eq!(
            finish_parked_frame(false, b":re", Some(b"ady\n")),
            b":ready\n"
        );
    }

    impl Drop for MarkReleased {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }

    #[test]
    fn request_deadline_releases_an_unresponsive_future_without_cancelling_daemon() {
        run_test_with_cx(|cx| async move {
            let released = Arc::new(AtomicBool::new(false));
            let owned = MarkReleased(Arc::clone(&released));
            let result: SearchResult<()> = run_request(&cx, Duration::from_millis(1), async move {
                let _owned = owned;
                std::future::pending().await
            })
            .await;
            assert!(
                matches!(result, Err(SearchError::Io(error)) if error.kind() == ErrorKind::TimedOut)
            );
            assert!(released.load(Ordering::SeqCst));
            retained_search_checkpoint(&cx).expect("one timeout must not cancel the daemon");
            assert_eq!(
                run_request(&cx, Duration::from_secs(1), async { Ok(42) })
                    .await
                    .unwrap(),
                42
            );
        });
    }

    #[test]
    fn expired_request_is_dropped_without_polling_or_delivering_results() {
        run_test_with_cx(|cx| async move {
            let released = Arc::new(AtomicBool::new(false));
            let owned = MarkReleased(Arc::clone(&released));
            let mut polled = false;
            let result = run_request(&cx, Duration::ZERO, async {
                let _owned = owned;
                polled = true;
                Ok(())
            })
            .await;
            assert!(
                matches!(result, Err(SearchError::Io(error)) if error.kind() == ErrorKind::TimedOut)
            );
            assert!(!polled);
            assert!(released.load(Ordering::SeqCst));
        });
    }

    #[test]
    fn request_checkpoint_observes_cancellation_without_an_inner_wakeup() {
        run_test_with_cx(|cx| async move {
            let released = Arc::new(AtomicBool::new(false));
            let owned = MarkReleased(Arc::clone(&released));
            let result: SearchResult<()> = run_request(&cx, Duration::from_secs(1), async {
                let _owned = owned;
                cx.set_cancel_requested(true);
                std::future::pending().await
            })
            .await;
            assert!(matches!(result, Err(SearchError::Cancelled { .. })));
            assert!(released.load(Ordering::SeqCst));
            cx.set_cancel_requested(false);
        });
    }

    #[test]
    fn request_execution_preserves_the_underlying_failure() {
        run_test_with_cx(|cx| async move {
            let result: SearchResult<()> = run_request(&cx, Duration::from_secs(1), async {
                Err(complete_cli_error("test_admission", "original refusal"))
            })
            .await;
            assert!(
                matches!(result, Err(SearchError::InvalidConfig { field, reason, .. })
                if field == "complete_generation.test_admission" && reason == "original refusal")
            );
        });
    }

    #[test]
    fn socket_reports_search_deadline_and_accepts_a_subsequent_request() {
        run_test_with_cx(|cx| async move {
            let (client, mut server) = pair(b"{\"query\":\"stall\"}\n");
            let result = serve_peer::<serde_json::Value, _, _>(
                &cx,
                &mut server,
                Duration::from_millis(100),
                |_, _| std::future::pending(),
            )
            .await
            .unwrap();
            assert_eq!(result, PeerOutcome::Search);
            let failure = response(client);
            assert_eq!(failure["ok"], false);
            assert_eq!(failure["error"]["code"], "io_error");
            assert!(
                failure["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains("TimedOut")
            );

            let (client, mut server) = pair(b"{\"query\":\"healthy\"}\n");
            serve_peer(&cx, &mut server, Duration::from_secs(1), |_, _| async {
                Ok(Some(serde_json::json!({"ok": true})))
            })
            .await
            .unwrap();
            assert_eq!(response(client)["ok"], true);
        });
    }

    #[test]
    fn raw_request_delivery_budget_preserves_startup_and_request_overrides() {
        let mut config = crate::FsfsConfig::default();
        config.search.quality_timeout_ms = 12_000;
        config.search.rerank = true;
        config.search.rerank_timeout_ms = 18_000;
        let runtime = FsfsRuntime::new(config);
        let (mut request, _) = parse_request(b"{\"query\":\"budget\"}").unwrap();
        assert_eq!(
            runtime.complete_request_delivery_budget(&request),
            Duration::from_secs(60)
        );
        request.quality_timeout_ms = Some(9_000);
        request.rerank = Some(false);
        assert_eq!(
            runtime.complete_request_delivery_budget(&request),
            Duration::from_secs(39)
        );
        request.rerank = Some(true);
        request.rerank_timeout_ms = Some(1_000);
        assert_eq!(
            runtime.complete_request_delivery_budget(&request),
            Duration::from_secs(40)
        );
    }

    #[test]
    fn raw_search_compute_budget_can_outlast_its_transport_deadline() {
        run_test_with_cx(|cx| async move {
            let runtime = FsfsRuntime::new(crate::FsfsConfig::default());
            let transport_timeout = Duration::from_millis(100);
            let (client, mut server) = pair(b"{\"query\":\"slow search\"}\n");
            let bytes = read_request(&cx, &server, transport_timeout).await.unwrap();
            serve_peer_bytes(
                &cx,
                &runtime,
                &mut server,
                transport_timeout,
                &bytes,
                |request| runtime.complete_request_delivery_budget(request),
                |_, _| async {
                    // Computation is allowed past the short framing deadline;
                    // the same deadline still bounds the final response write.
                    asupersync::time::sleep(cx.now(), Duration::from_millis(200)).await;
                    Ok(Some(serde_json::json!({"ok": true})))
                },
            )
            .await
            .unwrap();
            assert_eq!(response(client)["ok"], true);
        });
    }

    fn pair(request: &[u8]) -> (UnixStream, UnixStream) {
        let (mut client, server) = UnixStream::pair().unwrap();
        client
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        client.write_all(request).unwrap();
        client.shutdown(Shutdown::Write).unwrap();
        server.set_nonblocking(true).unwrap();
        (client, server)
    }

    fn response(client: UnixStream) -> serde_json::Value {
        let mut line = String::new();
        std::io::BufReader::new(client)
            .read_line(&mut line)
            .unwrap();
        serde_json::from_str(&line).unwrap()
    }

    #[test]
    fn socket_owner_excludes_duplicates_and_releases_endpoint_not_lock_inode() {
        let directory = tempfile::tempdir_in("/tmp").unwrap();
        let path = directory.path().join("search.sock");
        let first = BoundCompleteSocket::bind(path.clone()).unwrap();
        assert_eq!(
            fs::metadata(&path).unwrap().permissions().mode() & 0o777,
            0o600
        );
        assert!(BoundCompleteSocket::bind(path.clone()).is_err());
        let lock_inode = fs::metadata(path.with_extension("lock")).unwrap().ino();
        drop(first);
        assert!(!path.exists());
        assert_eq!(
            fs::metadata(path.with_extension("lock")).unwrap().ino(),
            lock_inode
        );
        let second = BoundCompleteSocket::bind(path.clone()).unwrap();
        drop(second);
        assert!(!path.exists());
    }

    #[test]
    fn socket_startup_does_not_remove_existing_files_or_noncooperating_listeners() {
        let directory = tempfile::tempdir_in("/tmp").unwrap();
        let file = directory.path().join("file.sock");
        fs::write(&file, b"unrelated data").unwrap();
        assert!(BoundCompleteSocket::bind(file.clone()).is_err());
        assert_eq!(fs::read(&file).unwrap(), b"unrelated data");
        let socket = directory.path().join("other.sock");
        let _other = UnixListener::bind(&socket).unwrap();
        let inode = fs::metadata(&socket).unwrap().ino();
        assert!(BoundCompleteSocket::bind(socket.clone()).is_err());
        assert_eq!(fs::metadata(socket).unwrap().ino(), inode);
    }

    /// Starting the store's daemon succeeds once its socket accepts, ends at
    /// once when the started process has already exited, and starts nothing
    /// without a spawner or for a socket path too long to bind.
    #[test]
    fn starting_the_store_daemon_waits_only_for_a_live_process() {
        use std::cell::Cell;
        use std::rc::Rc;

        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir_in("/tmp").unwrap();
            let runtime = FsfsRuntime::new(crate::FsfsConfig::default());
            let socket = directory.path().join("fsfs-query.sock");

            // No spawner installed: nothing starts and nothing waits.
            let started = Instant::now();
            assert!(
                !runtime
                    .start_complete_generation_daemon(&cx, directory.path(), &socket)
                    .await
                    .unwrap()
            );
            assert!(started.elapsed() < Duration::from_secs(1));

            // A daemon that binds its socket is ready.
            let calls = Rc::new(Cell::new(0));
            let listener = Rc::new(std::cell::RefCell::new(None));
            {
                let (calls, listener, bind_at) = (calls.clone(), listener.clone(), socket.clone());
                let _guard = TestDaemonSpawnerGuard::install(Box::new(move |_root, socket| {
                    calls.set(calls.get() + 1);
                    assert_eq!(socket, bind_at, "the daemon binds the resolved socket");
                    *listener.borrow_mut() = Some(UnixListener::bind(socket).unwrap());
                    Some(Box::new(|| Ok(false)) as DaemonExited)
                }));
                assert!(
                    runtime
                        .start_complete_generation_daemon(&cx, directory.path(), &socket)
                        .await
                        .unwrap()
                );
            }
            assert_eq!(calls.get(), 1);
            drop(listener.borrow_mut().take());
            fs::remove_file(&socket).unwrap();

            // A process that already exited ends the wait well inside the window.
            {
                let _guard = TestDaemonSpawnerGuard::install(Box::new(|_root, _socket| {
                    Some(Box::new(|| Ok(true)) as DaemonExited)
                }));
                let started = Instant::now();
                assert!(
                    !runtime
                        .start_complete_generation_daemon(&cx, directory.path(), &socket)
                        .await
                        .unwrap()
                );
                assert!(started.elapsed() < Duration::from_millis(500));
            }

            // A socket path too long to bind starts nothing.
            let mut long = directory.path().to_path_buf();
            while long.join("fsfs-query.sock").as_os_str().len() <= daemon_socket_path_capacity() {
                long.push("deep-store-segment");
            }
            let calls = Rc::new(Cell::new(0));
            {
                let calls = calls.clone();
                let _guard = TestDaemonSpawnerGuard::install(Box::new(move |_root, _socket| {
                    calls.set(calls.get() + 1);
                    None
                }));
                assert!(
                    !runtime
                        .start_complete_generation_daemon(&cx, &long, &long.join("fsfs-query.sock"))
                        .await
                        .unwrap()
                );
            }
            assert_eq!(calls.get(), 0);
        });
    }

    /// A socket left by a crashed daemon (or a reboot) has no listener; a new
    /// daemon replaces it instead of refusing to start until someone deletes
    /// it. Live listeners and other files stay untouched (test above).
    #[test]
    fn socket_startup_replaces_only_a_verified_stale_endpoint() {
        let directory = tempfile::tempdir_in("/tmp").unwrap();
        let path = directory.path().join("search.sock");
        drop(UnixListener::bind(&path).unwrap());
        assert!(path.exists(), "the endpoint outlives its listener");
        assert!(control::refuses_connections(&path));
        let owner = BoundCompleteSocket::bind(path.clone()).expect("a stale endpoint is replaced");
        assert!(
            !control::refuses_connections(&path),
            "the new owner listens"
        );
        drop(owner);
        assert!(!path.exists());
    }

    #[test]
    fn socket_cleanup_preserves_replaced_endpoint() {
        let directory = tempfile::tempdir_in("/tmp").unwrap();
        let path = directory.path().join("search.sock");
        let owner = BoundCompleteSocket::bind(path.clone()).unwrap();
        fs::remove_file(&path).unwrap();
        fs::write(&path, b"replacement evidence").unwrap();
        drop(owner);
        assert_eq!(fs::read(path).unwrap(), b"replacement evidence");
    }

    #[test]
    fn socket_lock_symlink_is_not_followed() {
        let directory = tempfile::tempdir_in("/tmp").unwrap();
        let path = directory.path().join("search.sock");
        let outside = directory.path().join("outside");
        fs::write(&outside, b"sentinel").unwrap();
        std::os::unix::fs::symlink(&outside, path.with_extension("lock")).unwrap();
        assert!(BoundCompleteSocket::bind(path.clone()).is_err());
        assert!(!path.exists());
        assert_eq!(fs::read(outside).unwrap(), b"sentinel");
    }

    /// A named daemon socket may live in the store root or in an existing
    /// directory outside the store, as a legacy --daemon-socket may. Inside the
    /// store's subdirectories (sealed bundles, reader pins), in another store's
    /// root, without the .sock name, or in a missing directory it is refused,
    /// naming the path.
    #[test]
    fn named_socket_lives_in_the_store_root_or_outside_the_store() {
        let store = tempfile::tempdir().unwrap();
        let elsewhere = tempfile::tempdir().unwrap();
        let root = fs::canonicalize(store.path()).unwrap();
        let outside_dir = fs::canonicalize(elsewhere.path()).unwrap();
        let runtime_for = |socket: PathBuf| {
            FsfsRuntime::new(crate::FsfsConfig::default()).with_cli_input(crate::CliInput {
                daemon_socket: Some(socket),
                ..crate::CliInput::default()
            })
        };
        let resolve =
            |socket: PathBuf| runtime_for(socket).complete_generation_socket_path(store.path());
        assert_eq!(
            resolve(root.join("custom.sock")).unwrap(),
            root.join("custom.sock")
        );
        assert_eq!(
            resolve(elsewhere.path().join("daemon.sock")).unwrap(),
            outside_dir.join("daemon.sock")
        );

        let generations = root.join("generations");
        fs::create_dir(&generations).unwrap();
        let other_store = elsewhere.path().join("other-store");
        fs::create_dir(&other_store).unwrap();
        fs::write(
            other_store.join(crate::generation_store::COMPLETE_GENERATION_POINTER),
            b"",
        )
        .unwrap();
        for refused in [
            generations.join("daemon.sock"),
            elsewhere.path().join("daemon.socket"),
            elsewhere.path().join("missing").join("daemon.sock"),
            other_store.join("fsfs-query.sock"),
        ] {
            let error = resolve(refused.clone()).unwrap_err();
            assert!(
                matches!(&error, SearchError::InvalidConfig { field, value, .. }
                    if field == "complete_generation.daemon_socket"
                        && *value == refused.display().to_string()),
                "{error:?}"
            );
        }
        let error = resolve(generations.join("daemon.sock")).unwrap_err();
        assert!(
            error.to_string().contains(&root.display().to_string()),
            "{error}"
        );
        assert!(!generations.join("daemon.lock").exists());
        assert!(
            !elsewhere.path().join("missing").exists(),
            "no directory is created"
        );
    }

    #[test]
    fn store_root_too_deep_for_a_unix_socket_is_refused_before_locking() {
        let store = tempfile::tempdir().unwrap();
        let mut root = fs::canonicalize(store.path()).unwrap();
        while root.join("fsfs.sock").as_os_str().len() <= daemon_socket_path_capacity() {
            root.push("deep-store-segment");
        }
        fs::create_dir_all(&root).unwrap();
        let path = root.join("fsfs.sock");
        let Err(error) = BoundCompleteSocket::bind(path.clone()) else {
            panic!("an overlong socket path must not bind"); // ubs:ignore — cfg(test) assertion.
        };
        assert!(
            matches!(&error, SearchError::InvalidConfig { field, value, reason }
                if field == "complete_generation.daemon_socket"
                    && *value == path.display().to_string()
                    && reason.contains("--daemon-socket")),
            "{error:?}"
        );
        assert!(
            !path.with_extension("lock").exists(),
            "no lock is left behind"
        );
        assert!(!path.exists());
    }

    #[test]
    fn socket_peer_round_trips_one_request_and_does_not_emit_stdio_ready() {
        run_test_with_cx(|cx| async move {
            for raw in [
                b"{\"query\":\"sharedtoken\",\"limit\":3}\n".as_slice(),
                b"{\"query\":\"sharedtoken\",\"limit\":3,\"stream\":false}\n",
            ] {
                let (client, mut server) = pair(raw);
                serve_peer(
                    &cx,
                    &mut server,
                    Duration::from_secs(2),
                    |request, output| async move {
                        assert!(output.is_none());
                        assert_eq!(request.query, "sharedtoken");
                        assert_eq!(request.limit, Some(3));
                        Ok(Some(serde_json::json!({"ok":true,"query":request.query})))
                    },
                )
                .await
                .unwrap();
                let value = response(client);
                assert_eq!(value["ok"], true);
                assert!(value.get("event").is_none());
            }
        });
    }

    #[test]
    fn socket_stream_forwards_producer_records_without_a_buffered_wrapper() {
        run_test_with_cx(|cx| async move {
            let (mut client, mut server) = pair(b"{\"query\":\"x\",\"stream\":true}\n");
            serve_peer::<serde_json::Value, _, _>(
                &cx,
                &mut server,
                Duration::from_secs(2),
                |request, output| async move {
                    assert_eq!(request.query, "x");
                    let mut writer = output.expect("stream writer");
                    writer.write_all(b"{\"phase\":\"initial\"}\n")?;
                    writer.flush()?;
                    writer.write_all(b"{\"phase\":\"refined\"}\n")?;
                    writer.flush()?;
                    Ok(None)
                },
            )
            .await
            .unwrap();
            drop(server);
            let mut bytes = Vec::new();
            client.read_to_end(&mut bytes).unwrap();
            assert_eq!(bytes, b"{\"phase\":\"initial\"}\n{\"phase\":\"refined\"}\n");
        });
    }

    #[test]
    fn socket_stream_failure_after_delivery_never_appends_a_buffered_error() {
        run_test_with_cx(|cx| async move {
            let (mut client, mut server) = pair(b"{\"query\":\"x\",\"stream\":true}\n");
            let result = serve_peer::<serde_json::Value, _, _>(
                &cx,
                &mut server,
                Duration::from_secs(2),
                |_, output| async move {
                    let mut writer = output.unwrap();
                    writer.write_all(b"{\"phase\":\"initial\"}\n")?;
                    writer.flush()?;
                    Err(complete_cli_error("test_stream", "after Initial"))
                },
            )
            .await;
            assert!(
                matches!(result, Err(SearchError::InvalidConfig { field, .. })
                if field == "complete_generation.test_stream")
            );
            drop(server);
            let mut bytes = Vec::new();
            client.read_to_end(&mut bytes).unwrap();
            assert_eq!(bytes, b"{\"phase\":\"initial\"}\n");
        });
    }

    #[test]
    fn socket_stream_admission_failure_is_reported_before_any_frames() {
        run_test_with_cx(|cx| async move {
            let (client, mut server) = pair(b"{\"query\":\"x\",\"stream\":true}\n");
            serve_peer::<serde_json::Value, _, _>(
                &cx,
                &mut server,
                Duration::from_secs(2),
                |_, _| async {
                    Err(complete_cli_error(
                        "test_admission",
                        "bad selected generation",
                    ))
                },
            )
            .await
            .unwrap();
            let error = response(client);
            assert_eq!(error["ok"], false);
            assert!(error.to_string().contains("bad selected generation"));
            assert!(error.get("event").is_none());
        });
    }

    #[test]
    fn socket_failure_is_typed_safe_and_has_request_recovery_before_delivery() {
        #[derive(Debug)]
        struct PrivateSource;

        impl std::fmt::Display for PrivateSource {
            fn fmt(&self, _: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                panic!("daemon responses must not render a provider body"); // ubs:ignore — negative control proves opaque Display is never invoked.
            }
        }

        impl std::error::Error for PrivateSource {}

        run_test_with_cx(|cx| async move {
            // Canonical diagnostics expose bounded structured model paths,
            // while refusing unprintable paths and opaque provider bodies.
            for (artifact_path, expected_path) in [
                ("/private/provider-artifacts", "/private/provider-artifacts"),
                ("/private/\nprovider-token-canary", "<redacted-model-path>"),
            ] {
                for streamed in [false, true] {
                    for mode in ["full", "fast_only", "quality_only", "lexical_only"] {
                        let raw = format!(
                            "{{\"query\":\"q\",\"stream\":{streamed},\"mode\":\"{mode}\"}}\n"
                        );
                        let (client, mut server) = pair(raw.as_bytes());
                        serve_peer::<serde_json::Value, _, _>(
                            &cx,
                            &mut server,
                            Duration::from_secs(2),
                            |_, _| async {
                                Err(SearchError::ModelLoadFailed {
                                    path: PathBuf::from(artifact_path),
                                    source: Box::new(PrivateSource),
                                })
                            },
                        )
                        .await
                        .unwrap();
                        let failure = response(client);
                        assert_eq!(
                            failure["schema_version"],
                            super::super::super::FSFS_SEARCH_SERVE_SCHEMA_VERSION
                        );
                        assert_eq!(failure["ok"], false);
                        assert_eq!(failure["mode"], mode);
                        assert_eq!(failure["error"]["code"], "model_load_failed");
                        assert_eq!(
                            failure["error"]["exit_code"],
                            crate::adapters::cli::exit_code::MODEL_UNAVAILABLE
                        );
                        assert_eq!(
                            failure["error"]["message"],
                            "The selected model failed to load. Verify its artifacts and build support."
                        );
                        assert!(
                            failure["error"]["suggestion"]
                                .as_str()
                                .unwrap()
                                .contains(expected_path)
                        );
                        assert!(!failure.to_string().contains("provider-token-canary"));
                        assert!(failure.get("event").is_none());
                        if mode == "lexical_only"
                            || (!super::super::super::SEMANTIC_LOADERS_COMPILED
                                && mode != "quality_only")
                        {
                            assert!(failure["error"]["recovery_plan"].is_null());
                        } else {
                            let plan = &failure["error"]["recovery_plan"];
                            assert_eq!(plan["policy"]["interaction"], "non_interactive");
                            assert_eq!(plan["semantic_available"], false);
                            assert!(plan["policy"]["acquisition_authorization"].is_null());
                        }
                    }
                }
            }
        });
    }

    #[test]
    fn socket_bad_input_and_unsupported_stream_options_do_not_execute_search() {
        run_test_with_cx(|cx| async move {
            for raw in [
                b"\xff\n".as_slice(),
                b"{invalid\n",
                b"{\"query\":\"x\",\"stream\":true,\"mode\":\"unknown\"}\n",
                b"{\"query\":\"x\",\"stream\":\"true\"}\n",
                b"{\"query\":\"x\",\"stream\":null}\n",
            ] {
                let (client, mut server) = pair(raw);
                serve_peer(&cx, &mut server, Duration::from_secs(2), |_, _| async {
                    panic!("refused request must not execute"); // ubs:ignore — cfg(test) negative control fails if a refused request reaches execution.
                    #[allow(unreachable_code)]
                    Ok(Some(serde_json::Value::Null))
                })
                .await
                .unwrap();
                assert_eq!(response(client)["ok"], false);
            }
        });
    }

    #[test]
    fn socket_cancelled_read_and_write_return_without_waiting_or_emitting() {
        run_test_with_cx(|cx| async move {
            let (mut client, mut server) = UnixStream::pair().unwrap();
            server.set_nonblocking(true).unwrap();
            client.set_nonblocking(true).unwrap();
            cx.set_cancel_requested(true);
            assert!(matches!(
                read_request(&cx, &server, Duration::from_secs(60)).await,
                Err(SearchError::Cancelled { .. })
            ));
            assert!(matches!(
                write_response(&cx, &mut server, b"not visible", Duration::from_secs(60)).await,
                Err(SearchError::Cancelled { .. })
            ));
            let error = client.read(&mut [0_u8; 16]).unwrap_err();
            assert_eq!(error.kind(), ErrorKind::WouldBlock);
            cx.set_cancel_requested(false);
        });
    }

    #[test]
    fn explicit_shutdown_is_acknowledged_without_executing_search() {
        run_test_with_cx(|cx| async move {
            let (client, mut server) = pair(control::SHUTDOWN_REQUEST);
            let outcome = serve_peer(&cx, &mut server, Duration::from_secs(2), |_, _| async {
                panic!("shutdown must not execute search"); // ubs:ignore — cfg(test) assertion.
                #[allow(unreachable_code)]
                Ok(Some(serde_json::Value::Null))
            })
            .await
            .unwrap();
            assert_eq!(outcome, PeerOutcome::Shutdown);
            let acknowledgment = response(client);
            assert_eq!(acknowledgment["ok"], true);
            assert_eq!(acknowledgment["event"], "shutdown");
        });
    }

    #[test]
    fn malformed_control_neither_stops_nor_executes_search() {
        run_test_with_cx(|cx| async move {
            let (client, mut server) =
                pair(b"{\"fsfs_complete_daemon\":\"shutdown\",\"version\":2}\n");
            let outcome = serve_peer(&cx, &mut server, Duration::from_secs(2), |_, _| async {
                panic!("malformed control must not execute search"); // ubs:ignore — cfg(test) assertion.
                #[allow(unreachable_code)]
                Ok(Some(serde_json::Value::Null))
            })
            .await
            .unwrap();
            assert_eq!(outcome, PeerOutcome::Search);
            assert_eq!(response(client)["ok"], false);
        });
    }

    #[test]
    fn socket_deadlines_apply_to_idle_read_and_response_write() {
        run_test_with_cx(|cx| async move {
            let (_client, mut server) = UnixStream::pair().unwrap();
            server.set_nonblocking(true).unwrap();
            for result in [
                read_request(&cx, &server, Duration::ZERO).await.map(|_| ()),
                write_response(&cx, &mut server, b"response", Duration::ZERO).await,
            ] {
                assert!(
                    matches!(result, Err(SearchError::Io(error)) if error.kind() == ErrorKind::TimedOut)
                );
            }
        });
    }

    #[test]
    fn raw_disconnected_clients_never_construct_the_executor() {
        use std::cell::Cell;
        use std::task::{Context, Waker};

        run_test_with_cx(|cx| async move {
            for streamed in [false, true] {
                let (client, mut server) = UnixStream::pair().unwrap();
                server.set_nonblocking(true).unwrap();
                drop(client);
                let called = Cell::new(false);
                let released = Arc::new(AtomicBool::new(false));
                let owned = MarkReleased(Arc::clone(&released));
                let bytes = format!("{{\"query\":\"abandoned\",\"stream\":{streamed}}}\n");
                let runtime = FsfsRuntime::new(crate::FsfsConfig::default());
                let mut request = Box::pin(serve_peer_bytes::<serde_json::Value, _, _>(
                    &cx,
                    &runtime,
                    &mut server,
                    Duration::from_secs(60),
                    bytes.as_bytes(),
                    |_| Duration::from_secs(60),
                    |_, _| {
                        // This is synchronous setup, not merely the first poll
                        // of the returned future. It too must remain uncalled.
                        called.set(true);
                        async move {
                            let _owned = owned;
                            std::future::pending().await
                        }
                    },
                ));
                assert!(matches!(
                    request
                        .as_mut()
                        .poll(&mut Context::from_waker(Waker::noop())),
                    Poll::Ready(Err(SearchError::Io(_)))
                ));
                drop(request);
                assert!(!called.get(), "stream={streamed}");
                assert!(released.load(Ordering::SeqCst));
                retained_search_checkpoint(&cx).unwrap();
            }
        });
    }

    fn local_provider_cancel() -> SearchError {
        SearchError::Cancelled {
            phase: "test.provider_request".to_owned(),
            reason: "only this inference request was cancelled".to_owned(),
        }
    }

    #[test]
    fn listener_distinguishes_request_cancellation_from_owned_shutdown() {
        run_test_with_cx(|cx| async move {
            for error in [
                local_provider_cancel(),
                complete_cli_error("test_admission", "rejected generation"),
                SearchError::Io(io::Error::new(ErrorKind::BrokenPipe, "peer left")),
                SearchError::Io(io::Error::new(ErrorKind::TimedOut, "request expired")),
            ] {
                assert!(!stop_after_peer(&cx, Err(error)).unwrap());
                retained_search_checkpoint(&cx).unwrap();
            }
            assert!(!stop_after_peer(&cx, Ok(PeerOutcome::Search)).unwrap());
            assert!(stop_after_peer(&cx, Ok(PeerOutcome::Shutdown)).unwrap());

            // The listener's own cancellation cannot be swallowed by any
            // request error, including a simultaneous ordinary I/O failure.
            for error in [
                local_provider_cancel(),
                SearchError::Io(io::Error::new(ErrorKind::BrokenPipe, "peer left")),
            ] {
                cx.set_cancel_requested(true);
                let result = stop_after_peer(&cx, Err(error));
                cx.set_cancel_requested(false);
                assert!(matches!(result, Err(SearchError::Cancelled { .. })));
            }
        });
    }

    #[test]
    fn locally_cancelled_raw_search_ends_only_its_connection_without_fake_success() {
        run_test_with_cx(|cx| async move {
            for streamed in [false, true] {
                let bytes = format!("{{\"query\":\"cancel one\",\"stream\":{streamed}}}\n");
                let (mut client, mut server) = pair(bytes.as_bytes());
                let result = serve_peer::<serde_json::Value, _, _>(
                    &cx,
                    &mut server,
                    Duration::from_secs(1),
                    |_, output| async move {
                        if let Some(mut writer) = output {
                            writer.write_all(b"{\"phase\":\"initial\"}\n")?;
                            writer.flush()?;
                        }
                        Err(local_provider_cancel())
                    },
                )
                .await;
                assert!(matches!(&result, Err(SearchError::Cancelled { phase, .. })
                    if phase == "test.provider_request"));
                assert!(!stop_after_peer(&cx, result).unwrap());
                drop(server);
                let mut received = Vec::new();
                client.read_to_end(&mut received).unwrap();
                // There is no invented success/terminal or buffered envelope
                // appended to a partial stream. EOF remains a failed request.
                let expected: &[u8] = if streamed {
                    b"{\"phase\":\"initial\"}\n"
                } else {
                    b""
                };
                assert_eq!(received, expected);

                let (client, mut server) = pair(b"{\"query\":\"still serving\"}\n");
                let result = serve_peer(&cx, &mut server, Duration::from_secs(1), |_, _| async {
                    Ok(Some(
                        serde_json::json!({"ok": true, "query": "still serving"}),
                    ))
                })
                .await;
                assert!(!stop_after_peer(&cx, result).unwrap());
                assert_eq!(response(client)["query"], "still serving");
            }
        });
    }

    #[test]
    fn owner_cancellation_during_raw_completion_stops_service_without_output() {
        run_test_with_cx(|cx| async move {
            for fail in [false, true] {
                let (mut client, mut server) = pair(b"{\"query\":\"owner shutdown\"}\n");
                client.set_nonblocking(true).unwrap();
                let result = serve_peer::<serde_json::Value, _, _>(
                    &cx,
                    &mut server,
                    Duration::from_secs(1),
                    |_, _| async {
                        cx.set_cancel_requested(true);
                        if fail {
                            Err(local_provider_cancel())
                        } else {
                            Ok(Some(serde_json::json!({"ok": true})))
                        }
                    },
                )
                .await;
                assert!(matches!(&result, Err(SearchError::Cancelled { .. })));
                let stopped = stop_after_peer(&cx, result);
                cx.set_cancel_requested(false);
                assert!(matches!(stopped, Err(SearchError::Cancelled { .. })));
                assert_eq!(
                    client.read(&mut [0; 1]).unwrap_err().kind(),
                    ErrorKind::WouldBlock
                );
            }
        });
    }

    #[test]
    fn raw_pending_disconnect_releases_work_before_the_next_request() {
        use std::cell::Cell;
        use std::task::{Context, Waker};

        let scheduler = asupersync::runtime::RuntimeBuilder::current_thread()
            .build()
            .expect("build test runtime");
        scheduler.block_on(async {
            let cx = Cx::current().expect("runtime root installs a timer-backed Cx");
            let (client, mut server) = UnixStream::pair().unwrap();
            server.set_nonblocking(true).unwrap();
            let polls = Cell::new(0);
            let released = Arc::new(AtomicBool::new(false));
            let owned = MarkReleased(Arc::clone(&released));
            let runtime = FsfsRuntime::new(crate::FsfsConfig::default());
            let mut request = Box::pin(serve_peer_bytes::<serde_json::Value, _, _>(
                &cx,
                &runtime,
                &mut server,
                Duration::from_secs(60),
                b"{\"query\":\"pending\"}\n",
                |_| Duration::from_secs(60),
                |_, output| {
                    assert!(output.is_none());
                    async {
                        let _owned = owned;
                        poll_fn(|_| {
                            // Force expiry during synchronous work while
                            // retaining the exact pending/drop/socket oracle.
                            if polls.get() == 0 {
                                std::thread::sleep(IO_POLL_INTERVAL * 2);
                            }
                            polls.set(polls.get() + 1);
                            Poll::Pending
                        })
                        .await
                    }
                },
            ));
            let mut task = Context::from_waker(Waker::noop());
            assert!(request.as_mut().poll(&mut task).is_pending());
            assert_eq!(polls.get(), 1);
            drop(client);
            // No model wakeup or elapsed deadline: the next owning poll must
            // observe the actual socket and drop, not poll, the pending model.
            assert!(matches!(
                request.as_mut().poll(&mut task),
                Poll::Ready(Err(SearchError::Io(_)))
            ));
            drop(request);
            assert_eq!(polls.get(), 1);
            assert!(released.load(Ordering::SeqCst));
            retained_search_checkpoint(&cx).unwrap();

            let (client, mut server) = pair(b"{\"query\":\"healthy\"}\n");
            serve_peer(
                &cx,
                &mut server,
                Duration::from_secs(1),
                |_, output| async move {
                    assert!(output.is_none());
                    Ok(Some(serde_json::json!({"ok": true, "query": "healthy"})))
                },
            )
            .await
            .unwrap();
            assert_eq!(response(client)["query"], "healthy");
        });
    }

    #[test]
    fn raw_half_closed_clients_keep_exact_buffered_replies_and_no_probe_bytes() {
        run_test_with_cx(|cx| async move {
            for fail in [false, true] {
                let (mut client, mut server) = pair(b"{\"query\":\"one reply\"}\n");
                let outcome = serve_peer::<serde_json::Value, _, _>(
                    &cx,
                    &mut server,
                    Duration::from_secs(1),
                    |request, output| async move {
                        assert!(output.is_none());
                        if fail {
                            Err(complete_cli_error("test_refusal", "original refusal"))
                        } else {
                            Ok(Some(
                                serde_json::json!({"ok": true, "query": request.query}),
                            ))
                        }
                    },
                )
                .await
                .unwrap();
                assert_eq!(outcome, PeerOutcome::Search);
                drop(server);
                let mut bytes = Vec::new();
                client.read_to_end(&mut bytes).unwrap();
                assert_eq!(bytes.split(|&byte| byte == b'\n').count(), 2);
                let value: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
                assert_eq!(value["ok"], !fail);
                assert_eq!(value["query"], "one reply");
                assert!(value.get("event").is_none());
                if fail {
                    assert!(value.to_string().contains("original refusal"));
                }
            }
        });
    }

    #[test]
    fn raw_expired_or_cancelled_requests_do_not_run_executor_setup() {
        use std::cell::Cell;

        run_test_with_cx(|cx| async move {
            for streamed in [false, true] {
                for cancel in [false, true] {
                    let (mut client, mut server) = UnixStream::pair().unwrap();
                    server.set_nonblocking(true).unwrap();
                    client.set_nonblocking(true).unwrap();
                    let called = Cell::new(false);
                    let bytes = format!("{{\"query\":\"no work\",\"stream\":{streamed}}}\n");
                    cx.set_cancel_requested(cancel);
                    let result = serve_peer_bytes(
                        &cx,
                        &FsfsRuntime::new(crate::FsfsConfig::default()),
                        &mut server,
                        Duration::from_secs(1),
                        bytes.as_bytes(),
                        |_| Duration::ZERO,
                        |_, _| {
                            called.set(true);
                            std::future::ready(Ok(Some(serde_json::Value::Null)))
                        },
                    )
                    .await;
                    cx.set_cancel_requested(false);
                    assert!(!called.get(), "stream={streamed}, cancel={cancel}");
                    if cancel {
                        assert!(matches!(result, Err(SearchError::Cancelled { .. })));
                        assert_eq!(
                            client.read(&mut [0; 1]).unwrap_err().kind(),
                            ErrorKind::WouldBlock
                        );
                    } else {
                        assert_eq!(result.unwrap(), PeerOutcome::Search);
                        client.set_nonblocking(false).unwrap();
                        client
                            .set_read_timeout(Some(Duration::from_secs(1)))
                            .unwrap();
                        let failure = response(client);
                        assert_eq!(failure["ok"], false);
                        assert_eq!(failure["error"]["code"], "io_error");
                        assert!(
                            failure["error"]["message"]
                                .as_str()
                                .unwrap()
                                .contains("TimedOut")
                        );
                    }
                }
            }
        });
    }
}

#[cfg(all(test, not(feature = "embedded-models")))]
mod generation_tests {
    use super::*;
    use crate::generation_store::{
        COMPLETE_GENERATION_POINTER, CompleteGenerationStore, GenerationPublication,
    };
    use crate::{CliCommand, CliInput, FsfsConfig, InterfaceMode};
    use asupersync::test_utils::run_test_with_cx;
    use std::io::BufRead;
    #[cfg(feature = "semantic-support")]
    use std::sync::Arc;

    struct CancelOnDrop(Cx);

    impl Drop for CancelOnDrop {
        fn drop(&mut self) {
            self.0.set_cancel_requested(true);
        }
    }

    #[test]
    fn complete_daemon_refreshes_real_search_and_cache_after_publication_and_repair() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir_in("/tmp").unwrap();
            let source = directory.path().join("source");
            let root = directory.path().join("store");
            fs::create_dir(&source).unwrap();
            fs::write(source.join("alpha.md"), "sharedtoken alpha document").unwrap();
            let mut config = FsfsConfig::default();
            "{index_dir}/catalog.sqlite".clone_into(&mut config.storage.db_path);
            config.indexing.offline = true;
            config.indexing.quality_model.clear();
            config.search.fast_only = true;
            config.search.rerank = false;
            let runtime = FsfsRuntime::new(config).with_cli_input(CliInput {
                command: CliCommand::Daemon,
                target_path: Some(source.clone()),
                index_dir: Some(root.clone()),
                quiet: true,
                ..CliInput::default()
            });
            assert!(matches!(
                runtime
                    .rebuild_retained_generation(&cx, &root)
                    .await
                    .unwrap(),
                GenerationPublication::Durable(_)
            ));
            let pointer = root.join(COMPLETE_GENERATION_POINTER);
            let first = fs::read(&pointer).unwrap();
            let mut pinned = runtime.open_retained_search(&cx, &root).await.unwrap();
            fs::write(source.join("beta.md"), "sharedtoken beta document").unwrap();
            assert!(matches!(
                runtime
                    .rebuild_retained_generation(&cx, &root)
                    .await
                    .unwrap(),
                GenerationPublication::Durable(_)
            ));
            let successor = fs::read(&pointer).unwrap();
            fs::write(&pointer, &first).unwrap();
            let endpoint = root.join(FSFS_DAEMON_SOCKET_FILE);
            let client_endpoint = endpoint.clone();
            let client_root = root.clone();
            let cancel = CancelOnDrop(cx.clone());
            let worker = std::thread::spawn(move || {
                // Even a client assertion failure cancels the owning server;
                // every socket read/write and startup wait has a deadline.
                let _cancel = cancel;
                let request = || -> serde_json::Value {
                    let started = Instant::now();
                    let mut stream = loop {
                        match UnixStream::connect(&client_endpoint) {
                            Ok(stream) => break stream,
                            Err(error) => {
                                assert!(started.elapsed() < Duration::from_secs(10), "{error}");
                                std::thread::sleep(Duration::from_millis(5));
                            }
                        }
                    };
                    stream
                        .set_read_timeout(Some(Duration::from_secs(10)))
                        .unwrap();
                    stream
                        .set_write_timeout(Some(Duration::from_secs(10)))
                        .unwrap();
                    stream
                        .write_all(b"{\"query\":\"sharedtoken\",\"limit\":10}\n")
                        .unwrap();
                    let mut line = String::new();
                    std::io::BufReader::new(stream)
                        .read_line(&mut line)
                        .unwrap();
                    serde_json::from_str(&line).unwrap()
                };
                let check = |value: serde_json::Value, count, cached| {
                    assert_eq!(value["ok"], true, "{value}");
                    assert_eq!(value["cached"], cached);
                    let phases = value["payloads"].as_array().unwrap();
                    assert_eq!(
                        phases.last().unwrap()["hits"].as_array().unwrap().len(),
                        count
                    );
                };
                let streamed = || -> Vec<serde_json::Value> {
                    let mut stream = UnixStream::connect(&client_endpoint).unwrap();
                    stream
                        .set_read_timeout(Some(Duration::from_secs(10)))
                        .unwrap();
                    stream
                        .set_write_timeout(Some(Duration::from_secs(10)))
                        .unwrap();
                    stream
                        .write_all(b"{\"query\":\"sharedtoken\",\"limit\":10,\"stream\":true}\n")
                        .unwrap();
                    let mut reader = std::io::BufReader::new(stream);
                    let mut frames = Vec::new();
                    loop {
                        assert!(frames.len() < 256, "missing stream terminal");
                        let mut line = String::new();
                        assert_ne!(
                            reader.read_line(&mut line).unwrap(),
                            0,
                            "stream ended without terminal/refusal"
                        );
                        let frame: serde_json::Value = serde_json::from_str(&line).unwrap();
                        let done = frame["event"] == "terminal" || frame["ok"] == false;
                        frames.push(frame);
                        if done {
                            return frames;
                        }
                    }
                };
                let check_stream = |frames: Vec<serde_json::Value>, count| {
                    assert_eq!(frames.first().unwrap()["event"], "started");
                    assert_eq!(frames.last().unwrap()["event"], "terminal");
                    assert_eq!(frames.last().unwrap()["payload"]["status"], "completed");
                    assert_eq!(
                        frames
                            .iter()
                            .filter(|frame| frame["event"] == "result")
                            .count(),
                        count
                    );
                    for pair in frames.windows(2) {
                        assert_eq!(
                            pair[1]["seq"].as_u64().unwrap(),
                            pair[0]["seq"].as_u64().unwrap() + 1
                        );
                    }
                    for frame in frames {
                        let _: crate::stream_protocol::StreamFrame<
                            crate::output_schema::SearchHitPayload,
                        > = serde_json::from_value(frame).unwrap();
                    }
                };
                let caching = std::env::var_os("FSFS_DISABLE_QUERY_CACHE").is_none();
                check(request(), 1, false);
                check(request(), 1, caching);
                check_stream(streamed(), 1);
                let temporary = client_root.join("test-pointer-switch");
                fs::write(&temporary, b"invalid selection").unwrap();
                fs::rename(&temporary, &pointer).unwrap();
                let refused = request();
                assert_eq!(refused["ok"], false);
                assert_eq!(refused["cached"], false);
                assert!(refused["payloads"].as_array().unwrap().is_empty());
                let stream_refused = streamed();
                assert_eq!(stream_refused.len(), 1);
                assert_eq!(stream_refused[0]["ok"], false);
                fs::write(&temporary, successor).unwrap();
                fs::rename(&temporary, &pointer).unwrap();
                check(request(), 2, false);
                check(request(), 2, caching);
                check_stream(streamed(), 2);
            });
            let result = runtime
                .run_mode_with_complete_generations(&cx, InterfaceMode::Cli, None, false)
                .await;
            worker.join().unwrap();
            assert!(
                matches!(result, Err(SearchError::Cancelled { .. })),
                "{result:?}"
            );
            cx.set_cancel_requested(false);
            assert!(!endpoint.exists(), "owning command must release the socket");
            let old = pinned.search(&cx, "sharedtoken", 10).await.unwrap();
            assert_eq!(old.last().unwrap().hits.len(), 1);
            assert!(
                CompleteGenerationStore::open(&cx, &root)
                    .unwrap()
                    .active(&cx)
                    .unwrap()
                    .is_some()
            );
        });
    }

    #[test]
    fn stop_without_a_listening_daemon_reports_nothing_to_stop() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir_in("/tmp").unwrap();
            let runtime = FsfsRuntime::new(FsfsConfig::default());
            let missing = directory.path().join("absent.sock");
            // A socket file whose daemon died refuses connections.
            let stale = directory.path().join("stale.sock");
            drop(UnixListener::bind(&stale).unwrap());
            assert!(stale.exists());
            for socket in [missing, stale] {
                let error = runtime
                    .stop_complete_generation_daemon(&cx, &socket)
                    .await
                    .unwrap_err();
                assert!(
                    matches!(&error, SearchError::InvalidConfig { field, reason, .. }
                        if field == "complete_generation.daemon_stop"
                            && reason.contains("nothing to stop")),
                    "{socket:?}: {error}"
                );
            }
        });
    }

    /// A daemon runtime over a store with one published generation.
    async fn published_daemon_fixture(cx: &Cx, parent: &Path) -> (FsfsRuntime, PathBuf) {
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
        let runtime = FsfsRuntime::new(config).with_cli_input(CliInput {
            command: CliCommand::Daemon,
            target_path: Some(source),
            index_dir: Some(root.clone()),
            quiet: true,
            ..CliInput::default()
        });
        assert!(matches!(
            runtime
                .rebuild_retained_generation(cx, &root)
                .await
                .unwrap(),
            GenerationPublication::Durable(_)
        ));
        (runtime, root)
    }

    /// Connect once the daemon listens, with a bounded wait.
    fn connect_daemon(endpoint: &Path) -> UnixStream {
        let started = Instant::now();
        loop {
            match UnixStream::connect(endpoint) {
                Ok(stream) => {
                    stream
                        .set_read_timeout(Some(Duration::from_secs(10)))
                        .unwrap();
                    return stream;
                }
                Err(error) => {
                    assert!(started.elapsed() < Duration::from_secs(10), "{error}");
                    std::thread::sleep(Duration::from_millis(5));
                }
            }
        }
    }

    #[test]
    fn complete_daemon_answers_the_readiness_probe_without_searching() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir_in("/tmp").unwrap();
            let (runtime, root) = published_daemon_fixture(&cx, directory.path()).await;
            let endpoint = root.join(FSFS_DAEMON_SOCKET_FILE);
            let cancel = CancelOnDrop(cx.clone());
            let worker = std::thread::spawn(move || {
                let _cancel = cancel;
                let exchange = |request: &[u8]| -> serde_json::Value {
                    let mut stream = connect_daemon(&endpoint);
                    stream.write_all(request).unwrap();
                    let mut line = String::new();
                    std::io::BufReader::new(stream)
                        .read_line(&mut line)
                        .unwrap();
                    serde_json::from_str(&line).unwrap()
                };
                for probe in [&b"ready\n"[..], b":ready\n"] {
                    let ready = exchange(probe);
                    assert_eq!(ready["event"], "ready", "a probe is not a search: {ready}");
                    assert_eq!(ready["ok"], true);
                    assert_eq!(ready["pid"], std::process::id());
                    assert!(ready.get("payloads").is_none(), "{ready}");
                }
                let searched = exchange(b"{\"query\":\"sharedtoken\",\"limit\":10}\n");
                assert_eq!(searched["ok"], true, "{searched}");
                assert!(searched["payloads"].is_array(), "{searched}");
            });
            let result = runtime
                .run_mode_with_complete_generations(&cx, InterfaceMode::Cli, None, false)
                .await;
            worker.join().unwrap();
            assert!(
                matches!(result, Err(SearchError::Cancelled { .. })),
                "{result:?}"
            );
            cx.set_cancel_requested(false);
        });
    }

    #[cfg(feature = "semantic-support")]
    struct CacheAdmissionEmbedder {
        inner: Arc<dyn frankensearch_core::Embedder>,
        refuse: std::sync::atomic::AtomicBool,
        calls: std::sync::atomic::AtomicUsize,
        before_identity: std::sync::Mutex<Option<Box<dyn FnOnce() + Send>>>,
        before_embed: std::sync::Mutex<Option<Box<dyn FnOnce() + Send>>>,
    }

    #[cfg(feature = "semantic-support")]
    impl frankensearch_core::Embedder for CacheAdmissionEmbedder {
        fn embed<'a>(
            &'a self,
            cx: &'a Cx,
            text: &'a str,
        ) -> frankensearch_core::SearchFuture<'a, Vec<f32>> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let hook = self.before_embed.lock().unwrap().take();
            if let Some(hook) = hook {
                hook();
            }
            self.inner.embed(cx, text)
        }

        fn identity(&self) -> SearchResult<&frankensearch_core::EmbeddingIdentityBundleV1> {
            let hook = self.before_identity.lock().unwrap().take();
            if let Some(hook) = hook {
                hook();
            }
            if self.refuse.load(Ordering::SeqCst) {
                return Err(SearchError::UnverifiableRemoteSpace {
                    producer: self.inner.id().to_owned(),
                    reason: "test producer no longer verifies".to_owned(),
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
            self.inner.is_semantic()
        }

        fn category(&self) -> frankensearch_core::ModelCategory {
            self.inner.category()
        }
    }

    #[cfg(feature = "semantic-support")]
    async fn complete_cache_fixture(
        cx: &Cx,
        parent: &Path,
    ) -> (
        FsfsRuntime,
        SharedSession,
        Arc<CacheAdmissionEmbedder>,
        BoundCompleteSocket,
    ) {
        let (base, root) = published_daemon_fixture(cx, parent).await;
        let mut session = base.open_live_retained_search(cx, &root).await.unwrap();
        let vectors = parent.join("unit-vectors");
        fs::create_dir(&vectors).unwrap();
        // Real FSVI readers and analytically defined query vectors exercise
        // cache admission; this fixture makes no real-model performance claim.
        let mut resources = crate::runtime::tests::published_blend_resources(&vectors);
        let producer = Arc::new(CacheAdmissionEmbedder {
            inner: resources.quality_embedder.take().unwrap().embedder,
            refuse: std::sync::atomic::AtomicBool::new(false),
            calls: std::sync::atomic::AtomicUsize::new(0),
            before_identity: std::sync::Mutex::new(None),
            before_embed: std::sync::Mutex::new(None),
        });
        resources.quality_embedder = Some(crate::runtime::tests::admitted_shared(&producer));
        let mut config = FsfsConfig::default();
        config.search.rerank = false;
        config.search.quality_timeout_ms = 5_000;
        let runtime = FsfsRuntime::new(config)
            .with_daemon_coalescers()
            .with_cli_input(CliInput {
                index_dir: Some(vectors),
                ..CliInput::default()
            });
        session.reader.runtime = runtime.clone();
        session.reader.resources = resources;
        let shared = Arc::new(asupersync::sync::Mutex::new((session, HashMap::new())));
        let bound = BoundCompleteSocket::bind(root.join("cache-propagation.sock")).unwrap();
        (runtime, shared, producer, bound)
    }

    #[cfg(feature = "semantic-support")]
    const CACHE_TEST_REQUEST: &[u8] = b"{\"query\":\"how to recover network requests\",\"mode\":\"quality_only\",\"limit\":10,\"rerank\":false}\n";

    #[cfg(feature = "semantic-support")]
    async fn complete_cache_exchange(
        cx: &Cx,
        runtime: &FsfsRuntime,
        shared: &SharedSession,
        bound: &BoundCompleteSocket,
    ) -> serde_json::Value {
        complete_cache_exchange_request(cx, runtime, shared, bound, CACHE_TEST_REQUEST).await
    }

    #[cfg(feature = "semantic-support")]
    async fn complete_cache_exchange_request(
        cx: &Cx,
        runtime: &FsfsRuntime,
        shared: &SharedSession,
        bound: &BoundCompleteSocket,
        request: &[u8],
    ) -> serde_json::Value {
        let mut client = UnixStream::connect(&bound.path).unwrap();
        client
            .set_read_timeout(Some(Duration::from_secs(10)))
            .unwrap();
        client.write_all(request).unwrap();
        client.shutdown(std::net::Shutdown::Write).unwrap();
        let timeout = Duration::from_secs(10);
        let mut intake = admission::Intake::new(timeout);
        let peer = intake
            .next(cx, &bound.listener, None)
            .await
            .unwrap()
            .unwrap();
        let outcome = runtime
            .execute_complete_daemon_peer(cx, Arc::clone(shared), peer, timeout, true)
            .await
            .unwrap();
        assert_eq!(outcome, PeerOutcome::Search);
        let mut line = String::new();
        std::io::BufReader::new(client)
            .read_line(&mut line)
            .unwrap();
        serde_json::from_str(&line).unwrap()
    }

    #[cfg(feature = "semantic-support")]
    #[test]
    fn complete_daemon_opens_and_caches_a_published_quality_vector_only_bundle() {
        let scheduler = asupersync::runtime::RuntimeBuilder::current_thread()
            .blocking_threads(0, 2)
            .build()
            .unwrap();
        scheduler.block_on(async {
            let cx = Cx::current().unwrap();
            let directory = tempfile::tempdir_in("/tmp").unwrap();
            let vectors = directory.path().join("unit-vectors");
            fs::create_dir(&vectors).unwrap();
            let mut template = crate::runtime::tests::published_blend_resources(&vectors);
            let producer = Arc::new(CacheAdmissionEmbedder {
                inner: template.quality_embedder.take().unwrap().embedder,
                refuse: std::sync::atomic::AtomicBool::new(false),
                calls: std::sync::atomic::AtomicUsize::new(0),
                before_identity: std::sync::Mutex::new(None),
                before_embed: std::sync::Mutex::new(None),
            });
            let root = directory.path().join("store");
            let store = CompleteGenerationStore::create(&cx, &root).unwrap();
            let build = store.begin(&cx).unwrap();
            let quality_file = crate::runtime::FSFS_VECTOR_QUALITY_INDEX_FILE;
            fs::create_dir(build.path().join("vector")).unwrap();
            fs::copy(vectors.join(quality_file), build.path().join(quality_file)).unwrap();
            // A standalone quality primary is a valid consumer-admitted bundle;
            // its sealed inventory intentionally contains no lexical or fast tier.
            let publication = build
                .publish(&cx, |_, path| {
                    let index =
                        frankensearch_index::VectorIndex::open_read_only(&path.join(quality_file))?;
                    FsfsRuntime::admit_quality_generation_for_embedder(&index, producer.as_ref())
                })
                .unwrap();
            let GenerationPublication::Durable(generation) = publication else {
                panic!("quality fixture publication must be durable"); // ubs:ignore — cfg(test) assertion.
            };
            assert!(!generation.path().join("lexical").exists());
            assert!(
                !generation
                    .path()
                    .join(crate::runtime::FSFS_VECTOR_INDEX_FILE)
                    .exists()
            );
            for command in [CliCommand::Serve, CliCommand::Daemon] {
                let mut config = FsfsConfig::default();
                config.storage.db_path = "{index_dir}/catalog.sqlite".to_owned();
                config.indexing.fast_model = "unavailable-fast-model".to_owned();
                config.indexing.offline = true;
                config.search.rerank = false;
                config.search.quality_timeout_ms = 5_000;
                let runtime = FsfsRuntime::new(config)
                    .with_daemon_coalescers()
                    .with_cli_input(CliInput {
                        command,
                        index_dir: Some(root.clone()),
                        ..CliInput::default()
                    });
                let mut session = runtime.open_live_retained_search(&cx, &root).await.unwrap();
                let resources = &mut session.reader.resources;
                assert!(resources.lexical_index.is_none());
                assert!(resources.vector_index.is_none());
                assert!(resources.quality_vector_index.is_some());
                assert!(resources.fast_embedder.is_none() && resources.quality_embedder.is_none());
                assert!(
                    !resources.fast_embedder_attempted && !resources.quality_embedder_attempted
                );
                // Install the deterministic producer only after proving startup
                // opened storage without selecting or loading any model.
                resources.quality_embedder =
                    Some(crate::runtime::tests::admitted_shared(&producer));
                let shared = Arc::new(asupersync::sync::Mutex::new((session, HashMap::new())));
                let bound =
                    BoundCompleteSocket::bind(root.join(format!("{command:?}.sock"))).unwrap();
                let cold = complete_cache_exchange(&cx, &runtime, &shared, &bound).await;
                assert_eq!(cold["ok"], true, "{command:?}: {cold}");
                assert_eq!(cold["cached"], false);
                assert!(!cold["payloads"][0]["hits"].as_array().unwrap().is_empty());
                let calls = producer.calls.load(Ordering::SeqCst);
                let warm = complete_cache_exchange(&cx, &runtime, &shared, &bound).await;
                assert_eq!(warm["ok"], true, "{command:?}: {warm}");
                assert_eq!(warm["cached"], true, "{command:?}: {warm}");
                assert_eq!(warm["payloads"], cold["payloads"]);
                assert_eq!(producer.calls.load(Ordering::SeqCst), calls);
                assert!(
                    shared
                        .try_lock_owned()
                        .unwrap()
                        .0
                        .reader
                        .resources
                        .fast_embedder
                        .is_none()
                );
            }
            assert_eq!(store.active(&cx).unwrap(), Some(generation));
        });
    }

    #[cfg(feature = "semantic-support")]
    #[test]
    fn complete_daemon_lexical_startup_retains_positive_resources_and_cached_answers() {
        struct RestoreProviders {
            fast: Option<Arc<dyn frankensearch_core::Embedder>>,
            quality: Option<Arc<dyn frankensearch_core::Embedder>>,
        }
        impl Drop for RestoreProviders {
            fn drop(&mut self) {
                crate::runtime::set_test_fast_embedder(self.fast.take());
                crate::runtime::set_test_quality_embedder(self.quality.take());
            }
        }
        for modes in [
            [SearchExecutionMode::Full, SearchExecutionMode::QualityOnly],
            [SearchExecutionMode::QualityOnly, SearchExecutionMode::Full],
        ] {
            let scheduler = asupersync::runtime::RuntimeBuilder::current_thread()
                .blocking_threads(0, 2)
                .build()
                .unwrap();
            scheduler.block_on(async {
                let cx = Cx::current().unwrap();
                let directory = tempfile::tempdir_in("/tmp").unwrap();
                let (runtime, shared, producer, bound) =
                    complete_cache_fixture(&cx, directory.path()).await;
                let _restore = RestoreProviders {
                    fast: crate::runtime::test_fast_embedder_override(),
                    quality: crate::runtime::test_quality_embedder_override(),
                };
                {
                    let mut state = shared.try_lock_owned().unwrap();
                    let resources = &mut state.0.reader.resources;
                    crate::runtime::set_test_fast_embedder(Some(
                        resources.fast_embedder.take().unwrap().embedder,
                    ));
                    crate::runtime::set_test_quality_embedder(Some(
                        resources.quality_embedder.take().unwrap().embedder,
                    ));
                    resources.vector_index = None;
                    resources.quality_vector_index = None;
                    resources.resource_mode = SearchExecutionMode::LexicalOnly;
                    resources.fast_embedder_attempted = false;
                    resources.quality_embedder_attempted = false;
                }
                let mut expected_mode = SearchExecutionMode::LexicalOnly;
                for mode in modes {
                    let request = serde_json::to_vec(&serde_json::json!({
                        "query": "how to recover network requests", "mode": mode.label(),
                        "limit": 10, "rerank": false,
                    }))
                    .unwrap();
                    let mut framed = request;
                    framed.push(b'\n');
                    let cold =
                        complete_cache_exchange_request(&cx, &runtime, &shared, &bound, &framed)
                            .await;
                    assert_eq!(cold["ok"], true, "{mode:?}: {cold}");
                    assert_eq!(cold["cached"], false);
                    if expected_mode == SearchExecutionMode::LexicalOnly
                        || mode == SearchExecutionMode::Full
                    {
                        expected_mode = mode;
                    }
                    {
                        let state = shared.try_lock_owned().unwrap();
                        assert_eq!(state.0.reader.resources.resource_mode, expected_mode);
                        assert!(state.0.reader.resources.quality_embedder.is_some());
                        assert!(state.1.keys().any(|key| key.mode == mode));
                    }
                    let calls = producer.calls.load(Ordering::SeqCst);
                    let warm =
                        complete_cache_exchange_request(&cx, &runtime, &shared, &bound, &framed)
                            .await;
                    assert_eq!(warm["ok"], true, "{mode:?}: {warm}");
                    assert_eq!(warm["cached"], true, "{mode:?}: {warm}");
                    assert_eq!(warm["payloads"], cold["payloads"]);
                    assert_eq!(producer.calls.load(Ordering::SeqCst), calls);
                }
            });
        }
    }

    #[cfg(feature = "semantic-support")]
    #[test]
    fn complete_daemon_snapshots_only_the_requested_answer_and_skips_raw_streams() {
        let scheduler = asupersync::runtime::RuntimeBuilder::current_thread()
            .blocking_threads(0, 2)
            .build()
            .unwrap();
        scheduler.block_on(async {
            let cx = Cx::current().unwrap();
            let directory = tempfile::tempdir_in("/tmp").unwrap();
            let (runtime, shared, producer, bound) =
                complete_cache_fixture(&cx, directory.path()).await;
            let cold = complete_cache_exchange(&cx, &runtime, &shared, &bound).await;
            assert_eq!(cold["ok"], true, "{cold}");
            assert_eq!(cold["cached"], false);
            let (key, payloads) = {
                let mut state = shared.try_lock_owned().unwrap();
                let (key, payloads) = state
                    .1
                    .iter()
                    .next()
                    .map(|(key, payloads)| (key.clone(), payloads.clone()))
                    .unwrap();
                for ordinal in 1..super::super::super::FSFS_DAEMON_MAX_CACHE_ENTRIES {
                    // Same query/limit, different policy: filtering only by
                    // query text would still clone all these large answers.
                    let mut unrelated = key.clone();
                    unrelated.quality_timeout_ms += u64::try_from(ordinal).unwrap();
                    let mut large = payloads.clone();
                    large[0].hits[0].snippet = Some("unrelated ".repeat(32 << 10));
                    state.1.insert(unrelated, large);
                }
                (key, payloads)
            };
            let request = runtime.snapshot_complete_daemon_request(
                &cx,
                &shared,
                CACHE_TEST_REQUEST,
                false,
                true,
            );
            let ((_, snapshot), _) = Box::pin(request).await.unwrap();
            assert_eq!(snapshot, HashMap::from([(key.clone(), payloads)]));
            let calls = producer.calls.load(Ordering::SeqCst);
            let warm = complete_cache_exchange(&cx, &runtime, &shared, &bound).await;
            assert_eq!(warm["cached"], true, "{warm}");
            assert_eq!(warm["payloads"], cold["payloads"]);
            assert_eq!(producer.calls.load(Ordering::SeqCst), calls);
            let mut streamed: serde_json::Value =
                serde_json::from_slice(CACHE_TEST_REQUEST).unwrap();
            streamed["stream"] = true.into();
            for (bytes, enabled) in [
                (serde_json::to_vec(&streamed).unwrap(), true),
                (CACHE_TEST_REQUEST.to_vec(), false),
            ] {
                let request =
                    runtime.snapshot_complete_daemon_request(&cx, &shared, &bytes, false, enabled);
                let ((_, snapshot), _) = Box::pin(request).await.unwrap();
                assert!(
                    snapshot.is_empty(),
                    "this route never uses the answer cache"
                );
            }
            let state = shared.try_lock_owned().unwrap();
            assert_eq!(
                state.1.len(),
                super::super::super::FSFS_DAEMON_MAX_CACHE_ENTRIES
            );
            assert!(state.1.contains_key(&key));
        });
    }

    #[test]
    fn complete_daemon_prepares_the_exact_reranker_key_before_fenced_cache_copy() {
        struct KeyProbe(std::sync::Mutex<Option<Box<dyn FnOnce() + Send>>>);

        impl frankensearch_core::SyncRerank for KeyProbe {
            fn rerank_sync(
                &self,
                _: &str,
                _: &[frankensearch_core::RerankDocument],
            ) -> SearchResult<Vec<frankensearch_core::RerankScore>> {
                panic!("snapshot preparation must not run reranking inference");
            }

            fn id(&self) -> &'static str {
                // Release the lock before the hook runs, so a hook that asks for
                // the id again cannot deadlock on it.
                let hook = self.0.lock().unwrap().take();
                if let Some(hook) = hook {
                    hook();
                }
                "snapshot-reranker"
            }

            fn model_name(&self) -> &'static str {
                "Snapshot key probe"
            }
        }

        struct ResetReranker;
        impl Drop for ResetReranker {
            fn drop(&mut self) {
                crate::runtime::set_test_reranker(None);
            }
        }

        for (fast_only, change_mode, initially_narrow) in [
            (false, false, false),
            (false, true, false),
            (false, false, true),
            (true, false, false),
        ] {
            run_test_with_cx(|cx| async move {
                let directory = tempfile::tempdir().unwrap();
                let (base, root) = published_daemon_fixture(&cx, directory.path()).await;
                let mut session = base.open_live_retained_search(&cx, &root).await.unwrap();
                let vectors = directory.path().join("unit-vectors");
                fs::create_dir(&vectors).unwrap();
                // Key preparation needs a viable progressive plan. The common
                // daemon fixture intentionally has no quality tier; use real
                // FSVI readers with deterministic query providers for this
                // lock/cache test, as in complete_cache_fixture.
                let mut resources = crate::runtime::tests::published_blend_resources(&vectors);
                if initially_narrow {
                    resources.resource_mode = SearchExecutionMode::LexicalOnly;
                    resources.vector_index = None;
                    resources.quality_vector_index = None;
                    resources.fast_embedder = None;
                    resources.quality_embedder = None;
                    resources.fast_embedder_attempted = false;
                    resources.quality_embedder_attempted = false;
                }
                let runtime = FsfsRuntime::new(FsfsConfig::default())
                    .with_cli_input(CliInput {
                        index_dir: Some(vectors),
                        ..CliInput::default()
                    })
                    .with_daemon_coalescers();
                session.reader.runtime = runtime.clone();
                session.reader.resources = resources;
                let bytes = serde_json::to_vec(&serde_json::json!({
                    "query": "sharedtoken", "mode": "full", "limit": 10,
                    "rerank": true, "fast_only": fast_only
                }))
                .unwrap();
                let (request, _) = parse_request(&bytes).unwrap();
                let mode = degraded_search_mode(
                    runtime.config.pressure.degradation_override,
                    SearchExecutionMode::Full,
                )
                .unwrap();
                let admits_model = mode == SearchExecutionMode::Full && !fast_only;
                let mut prepared = session
                    .reader
                    .runtime
                    .with_search_serve_request_policy(&request)
                    .unwrap();
                let unavailable = prepared.search_cache_key("sharedtoken", 10, mode).unwrap();
                let probe = Arc::new(frankensearch_core::SyncRerankerAdapter(KeyProbe(
                    std::sync::Mutex::new(None),
                )));
                let provider: Arc<dyn frankensearch_core::Reranker> = probe.clone();
                prepared.reranker = Arc::new(std::sync::OnceLock::from(
                    crate::runtime::RerankerSlot(Some(provider.clone())),
                ));
                let key = prepared.search_cache_key("sharedtoken", 10, mode).unwrap();
                if admits_model {
                    assert_ne!(unavailable, key);
                    assert_eq!(key.rerank_model.as_deref(), Some("snapshot-reranker"));
                } else {
                    assert_eq!(unavailable, key);
                    assert!(key.rerank_model.is_none() && key.rerank_contract.is_none());
                }
                let cache = HashMap::from([(unavailable, Vec::new()), (key.clone(), Vec::new())]);
                let shared = Arc::new(asupersync::sync::Mutex::new((session, cache)));
                let weak = Arc::downgrade(&shared);
                *probe.0.0.lock().unwrap() = Some(Box::new(move || {
                    assert!(admits_model, "a skipped request consulted the model");
                    let shared = weak.upgrade().unwrap();
                    let mut state = shared
                        .try_lock_owned()
                        .expect("reranker key preparation must release the shared reader lock");
                    if change_mode {
                        let mode = &mut state.0.reader.resources.resource_mode;
                        *mode = if *mode == SearchExecutionMode::LexicalOnly {
                            SearchExecutionMode::Full
                        } else {
                            SearchExecutionMode::LexicalOnly
                        };
                    }
                }));
                assert!(runtime.reranker.get().is_none());
                crate::runtime::set_test_reranker(Some(provider));
                let _reset = ResetReranker;
                let conflicting = br#"{"query":"sharedtoken","mode":"quality_only","fast_only":true,"rerank":true,"limit":10}"#;
                let request = runtime.snapshot_complete_daemon_request(
                    &cx,
                    &shared,
                    conflicting,
                    false,
                    true,
                );
                let ((_, rejected_cache), _) = Box::pin(request).await.unwrap();
                assert!(rejected_cache.is_empty());
                assert!(runtime.reranker.get().is_none());
                let request =
                    runtime.snapshot_complete_daemon_request(&cx, &shared, &bytes, false, true);
                let ((snapshot, cache), _) = Box::pin(request).await.unwrap();
                assert!(!Arc::ptr_eq(
                    &snapshot.reader.runtime.reranker,
                    &runtime.reranker
                ));
                assert_eq!(
                    snapshot.reader.runtime.reranker.get().unwrap().0.is_some(),
                    admits_model
                );
                if admits_model {
                    assert!(snapshot.reader.resources.vector_index.is_some());
                    assert!(snapshot.reader.resources.quality_vector_index.is_some());
                }
                if admits_model && (change_mode || initially_narrow) {
                    assert!(
                        cache.is_empty(),
                        "a changed resource mode fences the snapshot"
                    );
                } else {
                    assert_eq!(cache, HashMap::from([(key, Vec::new())]));
                }
                assert_eq!(
                    shared.try_lock_owned().unwrap().1.len(),
                    1 + usize::from(admits_model)
                );
            });
        }
    }

    #[cfg(feature = "semantic-support")]
    #[test]
    fn complete_daemon_evicts_rejected_answers_and_preserves_concurrent_replacements() {
        for concurrent_replacement in [false, true] {
            let scheduler = asupersync::runtime::RuntimeBuilder::current_thread()
                .blocking_threads(0, 2)
                .build()
                .unwrap();
            scheduler.block_on(async {
                let cx = Cx::current().unwrap();
                let directory = tempfile::tempdir_in("/tmp").unwrap();
                let (runtime, shared, producer, bound) =
                    complete_cache_fixture(&cx, directory.path()).await;
                let cold = complete_cache_exchange(&cx, &runtime, &shared, &bound).await;
                assert_eq!(cold["ok"], true, "{cold}");
                assert_eq!(cold["cached"], false);
                let (key, original) = shared
                    .try_lock_owned()
                    .unwrap()
                    .1
                    .iter()
                    .next()
                    .map(|(key, value)| (key.clone(), value.clone()))
                    .unwrap();
                let warm = complete_cache_exchange(&cx, &runtime, &shared, &bound).await;
                assert_eq!(warm["cached"], true, "{warm}");
                let calls = producer.calls.load(Ordering::SeqCst);
                let mut replacement = original.clone();
                replacement[0].hits[0].path = "concurrent-answer.rs".to_owned();
                if concurrent_replacement {
                    let state = Arc::downgrade(&shared);
                    let key = key.clone();
                    let value = replacement.clone();
                    *producer.before_identity.lock().unwrap() = Some(Box::new(move || {
                        state
                            .upgrade()
                            .unwrap()
                            .try_lock_owned()
                            .unwrap()
                            .1
                            .insert(key, value);
                    }));
                }
                producer.refuse.store(true, Ordering::SeqCst);
                let refused = complete_cache_exchange(&cx, &runtime, &shared, &bound).await;
                assert_eq!(refused["ok"], false, "{refused}");
                assert!(refused["payloads"].as_array().unwrap().is_empty());
                assert_eq!(producer.calls.load(Ordering::SeqCst), calls);
                {
                    let state = shared.try_lock_owned().unwrap();
                    if concurrent_replacement {
                        assert_eq!(state.1.get(&key), Some(&replacement));
                    } else {
                        assert!(
                            !state.1.contains_key(&key),
                            "a rejected answer survived in the shared daemon cache"
                        );
                    }
                }
                if !concurrent_replacement {
                    producer.refuse.store(false, Ordering::SeqCst);
                    let recovered = complete_cache_exchange(&cx, &runtime, &shared, &bound).await;
                    assert_eq!(recovered["ok"], true, "{recovered}");
                    assert_eq!(recovered["cached"], false);
                    assert_eq!(recovered["payloads"], cold["payloads"]);
                    assert_eq!(producer.calls.load(Ordering::SeqCst), calls + 1);
                    let replayed = complete_cache_exchange(&cx, &runtime, &shared, &bound).await;
                    assert_eq!(replayed["cached"], true, "{replayed}");
                    assert_eq!(producer.calls.load(Ordering::SeqCst), calls + 1);
                }
            });
        }
    }

    #[cfg(feature = "semantic-support")]
    #[test]
    fn complete_daemon_publishes_recomputed_existing_cache_entries() {
        for concurrent_replacement in [false, true] {
            let scheduler = asupersync::runtime::RuntimeBuilder::current_thread()
                .blocking_threads(0, 2)
                .build()
                .unwrap();
            scheduler.block_on(async {
                let cx = Cx::current().unwrap();
                let directory = tempfile::tempdir_in("/tmp").unwrap();
                let (runtime, shared, producer, bound) =
                    complete_cache_fixture(&cx, directory.path()).await;
                let cold = complete_cache_exchange(&cx, &runtime, &shared, &bound).await;
                assert_eq!(cold["ok"], true, "{cold}");
                let (key, mut original) = shared
                    .try_lock_owned()
                    .unwrap()
                    .1
                    .iter()
                    .next()
                    .map(|(key, value)| (key.clone(), value.clone()))
                    .unwrap();
                // A retained transient failure must be recomputed. It cannot
                // keep poisoning this key after the real retrieval succeeds.
                original[0].phase = crate::output_schema::SearchOutputPhase::RefinementFailed;
                shared
                    .try_lock_owned()
                    .unwrap()
                    .1
                    .insert(key.clone(), original.clone());
                let mut replacement = original;
                replacement[0].hits[0].path = "concurrent-answer.rs".to_owned();
                if concurrent_replacement {
                    let state = Arc::downgrade(&shared);
                    let key = key.clone();
                    let value = replacement.clone();
                    *producer.before_embed.lock().unwrap() = Some(Box::new(move || {
                        state
                            .upgrade()
                            .unwrap()
                            .try_lock_owned()
                            .unwrap()
                            .1
                            .insert(key, value);
                    }));
                }
                let calls = producer.calls.load(Ordering::SeqCst);
                let recomputed = complete_cache_exchange(&cx, &runtime, &shared, &bound).await;
                assert_eq!(recomputed["ok"], true, "{recomputed}");
                assert_eq!(recomputed["cached"], false);
                assert_eq!(recomputed["payloads"], cold["payloads"]);
                assert_eq!(producer.calls.load(Ordering::SeqCst), calls + 1);
                if concurrent_replacement {
                    assert_eq!(
                        shared.try_lock_owned().unwrap().1.get(&key),
                        Some(&replacement)
                    );
                } else {
                    let replayed = complete_cache_exchange(&cx, &runtime, &shared, &bound).await;
                    assert_eq!(replayed["cached"], true, "{replayed}");
                    assert_eq!(replayed["payloads"], cold["payloads"]);
                    assert_eq!(producer.calls.load(Ordering::SeqCst), calls + 1);
                }
            });
        }
    }

    #[cfg(feature = "semantic-support")]
    #[test]
    fn complete_daemon_rejected_completion_preserves_new_generation_or_mode() {
        for publish_generation in [false, true] {
            let scheduler = asupersync::runtime::RuntimeBuilder::current_thread()
                .blocking_threads(0, 2)
                .build()
                .unwrap();
            scheduler.block_on(async {
                let cx = Cx::current().unwrap();
                let directory = tempfile::tempdir_in("/tmp").unwrap();
                let (runtime, shared, producer, bound) =
                    complete_cache_fixture(&cx, directory.path()).await;
                let cold = complete_cache_exchange(&cx, &runtime, &shared, &bound).await;
                assert_eq!(cold["ok"], true, "{cold}");
                let request = runtime.snapshot_complete_daemon_request(
                    &cx,
                    &shared,
                    CACHE_TEST_REQUEST,
                    false,
                    true,
                );
                let ((mut replacement, expected_cache), _) = Box::pin(request).await.unwrap();
                assert_eq!(expected_cache.len(), 1);
                let next_pointer = if publish_generation {
                    let root = replacement.store.root().to_path_buf();
                    let pointer = root.join(COMPLETE_GENERATION_POINTER);
                    let previous = fs::read(&pointer).unwrap();
                    let mut config = FsfsConfig::default();
                    "{index_dir}/catalog.sqlite".clone_into(&mut config.storage.db_path);
                    config.indexing.offline = true;
                    config.indexing.quality_model.clear();
                    config.search.fast_only = true;
                    config.search.rerank = false;
                    let source = directory.path().join("source");
                    fs::write(source.join("beta.md"), "sharedtoken beta document").unwrap();
                    let builder = FsfsRuntime::new(config).with_cli_input(CliInput {
                        target_path: Some(source),
                        index_dir: Some(root.clone()),
                        quiet: true,
                        ..CliInput::default()
                    });
                    assert!(matches!(
                        builder
                            .rebuild_retained_generation(&cx, &root)
                            .await
                            .unwrap(),
                        GenerationPublication::Durable(_)
                    ));
                    let mut successor =
                        builder.open_live_retained_search(&cx, &root).await.unwrap();
                    assert_ne!(successor.generation(), replacement.generation());
                    // Keep the analytical producers identical so payload equality
                    // alone cannot protect the newly admitted generation.
                    successor.reader.runtime = runtime.clone();
                    successor.reader.resources = replacement.reader.resources;
                    replacement = successor;
                    let next = fs::read(&pointer).unwrap();
                    fs::write(&pointer, previous).unwrap();
                    Some((pointer, next))
                } else {
                    replacement.reader.resources.resource_mode = SearchExecutionMode::LexicalOnly;
                    None
                };
                let expected_generation = replacement.generation().clone();
                let expected_mode = replacement.reader.resources.resource_mode;
                let state = Arc::downgrade(&shared);
                *producer.before_identity.lock().unwrap() = Some(Box::new(move || {
                    if let Some((pointer, next)) = next_pointer {
                        fs::write(pointer, next).unwrap();
                    }
                    state.upgrade().unwrap().try_lock_owned().unwrap().0 = replacement;
                }));
                producer.refuse.store(true, Ordering::SeqCst);
                let refused = complete_cache_exchange(&cx, &runtime, &shared, &bound).await;
                assert_eq!(refused["ok"], false, "{refused}");
                assert!(refused["payloads"].as_array().unwrap().is_empty());
                let state = shared.try_lock_owned().unwrap();
                assert_eq!(state.0.generation(), &expected_generation);
                assert_eq!(state.0.reader.resources.resource_mode, expected_mode);
                assert_eq!(
                    state.1, expected_cache,
                    "a rejected older request must not evict a newer generation or mode"
                );
            });
        }
    }

    #[cfg(feature = "semantic-support")]
    #[test]
    fn complete_daemon_batches_owned_queries_and_isolates_disconnected_clients() {
        use crate::runtime::tests::{
            HeldNativeBatch, admitted_shared, disagreeing_blend_resources,
        };
        use std::sync::atomic::AtomicUsize;

        for count in [4, 8] {
            for disconnect in [false, true] {
                let scheduler = asupersync::runtime::RuntimeBuilder::current_thread()
                    .blocking_threads(0, 2)
                    .build()
                    .unwrap();
                let owner = crate::runtime::SearchBlockingPool::default();
                scheduler.block_on(async {
                    let cx = owner.context(Cx::current().unwrap());
                    let directory = tempfile::tempdir_in("/tmp").unwrap();
                    let (base, root) = published_daemon_fixture(&cx, directory.path()).await;
                    let mut session = base.open_live_retained_search(&cx, &root).await.unwrap();
                    let vectors = directory.path().join("unit-vectors");
                    fs::create_dir(&vectors).unwrap();
                    // Inject explicitly identified two-dimensional UNIT vectors;
                    // ordinary real-model acceptance covers sealed artifact admission.
                    let mut resources = disagreeing_blend_resources(&vectors);
                    let gate = Arc::new(asupersync::sync::Mutex::new(()));
                    let held = asupersync::sync::OwnedMutexGuard::lock(Arc::clone(&gate), &cx)
                        .await.unwrap();
                    let producer = Arc::new(HeldNativeBatch {
                        gate, batches: std::sync::Mutex::new(Vec::new()),
                        singletons: AtomicUsize::new(0),
                    });
                    let runtime = FsfsRuntime::new(FsfsConfig::default())
                        .with_search_blocking_pool(owner.handle())
                        .with_daemon_coalescers()
                        .with_cli_input(CliInput { index_dir: Some(vectors), ..CliInput::default() });
                    let mut admitted = admitted_shared(&producer);
                    admitted.enable_daemon_dispatch(&cx, runtime.daemon_coalescers.as_ref().unwrap())
                        .await.unwrap();
                    let coalescer = admitted.coalescer().unwrap().clone();
                    resources.quality_embedder = Some(admitted);
                    session.reader.runtime = runtime.clone();
                    session.reader.resources = resources;
                    let shared = Arc::new(asupersync::sync::Mutex::new((session, HashMap::new())));
                    let bound = BoundCompleteSocket::bind(root.join("concurrent.sock")).unwrap();
                    let address = bound.listener.local_addr().unwrap();
                    let mut clients = Vec::new();
                    for index in 0..count {
                        let mut client = UnixStream::connect(address.as_pathname().unwrap()).unwrap();
                        writeln!(client, "{}", serde_json::json!({
                            "query": format!("recover failed network requests client {index}"),
                            "quality_timeout_ms": 15_000, "limit": 10, "stream": true,
                        })).unwrap();
                        client.shutdown(std::net::Shutdown::Write).unwrap();
                        client.set_nonblocking(true).unwrap();
                        clients.push(Some(client));
                    }
                    let timeout = Duration::from_secs(15);
                    let mut intake = admission::Intake::new(timeout);
                    let mut active: Vec<admission::Request<'_, SearchResult<PeerOutcome>>> = Vec::new();
                    for _ in 0..count {
                        let peer = intake.next(&cx, &bound.listener, None).await.unwrap().unwrap();
                        active.push(Box::pin(runtime.execute_complete_daemon_peer(
                            &cx, Arc::clone(&shared), peer, timeout, true,
                        )));
                    }
                    let mut received = vec![Vec::new(); count];
                    let mut read_available = |clients: &mut Vec<Option<UnixStream>>| {
                        for (index, client) in clients.iter_mut().enumerate() {
                            let Some(client) = client else { continue };
                            let mut bytes = [0; 8192];
                            loop {
                                match client.read(&mut bytes) {
                                    Ok(0) => break,
                                    Ok(len) => received[index].extend_from_slice(&bytes[..len]),
                                    Err(error) if error.kind() == ErrorKind::WouldBlock => break,
                                    Err(error) => panic!("unit socket read: {error}"),
                                }
                            }
                        }
                        received.iter().all(|bytes| String::from_utf8_lossy(bytes)
                            .contains("query.stream.initial_ready"))
                    };
                    let deadline = Instant::now() + Duration::from_secs(5);
                    let mut driving = Box::pin(intake.next_concurrent(&cx, &bound.listener, None, &mut active));
                    let all_waiting = poll_fn(|task| {
                        if driving.as_mut().poll(task).is_ready() { return Poll::Ready(false) }
                        if read_available(&mut clients) && coalescer.usage().outstanding_requests == count
                            && !producer.batches.lock().unwrap().is_empty()
                        { return Poll::Ready(true) }
                        if Instant::now() >= deadline { return Poll::Ready(false) }
                        task.waker().wake_by_ref();
                        Poll::Pending
                    }).await;
                    // Release the native owner on every failure path before panic.
                    if !all_waiting { drop(held); panic!("all default daemon clients must reach held quality after Initial") }
                    drop(driving);
                    if disconnect {
                        let first = producer.batches.lock().unwrap()[0][0].clone();
                        let index = (0..count).find(|index| first.ends_with(&index.to_string())).unwrap();
                        drop(clients[index].take());
                        let result = run_request(&cx, Duration::from_secs(3), async {
                            intake.next_concurrent(&cx, &bound.listener, None, &mut active).await
                        }).await;
                        let independently_finished = matches!(result, Ok(admission::Event::Finished(Err(_))));
                        if !independently_finished { drop(held); panic!("disconnected default client must finish while native batch remains held") }
                        assert_eq!(coalescer.usage().outstanding_requests, count);
                    }
                    drop(held);
                    while !active.is_empty() {
                        let admission::Event::Finished(result) = intake
                            .next_concurrent(&cx, &bound.listener, None, &mut active).await.unwrap()
                        else { panic!("no additional peer was sent") };
                        result.unwrap();
                    }
                    read_available(&mut clients);
                    drop(read_available);
                    for (client, bytes) in clients.iter().zip(&received) {
                        if client.is_none() { continue }
                        let frames = bytes.split(|byte| *byte == b'\n').filter(|line| !line.is_empty())
                            .map(|line| serde_json::from_slice::<serde_json::Value>(line).unwrap())
                            .collect::<Vec<_>>();
                        assert_completed_stream(&frames);
                        let hits = frames.iter().filter(|frame| frame["event"] == "result")
                            .map(|frame| frame["payload"]["item"]["path"].as_str().unwrap()).collect::<Vec<_>>();
                        assert_eq!(hits.first(), Some(&"a.rs"));
                        assert_eq!(hits[hits.len() / 2], "b.rs");
                    }
                    let batches = producer.batches.lock().unwrap();
                    assert!(batches.len() <= 2, "{batches:?}");
                    assert_eq!(batches.iter().map(Vec::len).sum::<usize>(), count);
                    assert_eq!(producer.singletons.load(Ordering::SeqCst), 0);
                });
            }
        }
    }

    /// Execute the production raw stream path over a real Unix socket. Retained
    /// resource fixtures supply actual FSVI/Quill readers, never result payloads.
    #[cfg(feature = "semantic-support")]
    async fn raw_stream_exchange(
        cx: &Cx,
        runtime: &FsfsRuntime,
        resources: &mut SearchExecutionResources,
        request: serde_json::Value,
    ) -> Vec<serde_json::Value> {
        let bytes = format!("{request}\n");
        let (mut client, mut server) = UnixStream::pair().unwrap();
        client
            .set_read_timeout(Some(Duration::from_secs(10)))
            .unwrap();
        client.write_all(bytes.as_bytes()).unwrap();
        client.shutdown(std::net::Shutdown::Write).unwrap();
        server.set_nonblocking(true).unwrap();
        Box::pin(serve_peer::<serde_json::Value, _, _>(
            cx,
            &mut server,
            Duration::from_secs(10),
            |request, output| async move {
                let mut output = output.expect("raw streaming writer");
                runtime
                    .stream_complete_search_request(cx, request, resources, &mut output)
                    .await?;
                Ok(None)
            },
        ))
        .await
        .unwrap();
        drop(server);
        std::io::BufReader::new(client)
            .lines()
            .map(|line| serde_json::from_str(&line.unwrap()).unwrap())
            .collect()
    }

    fn assert_completed_stream(frames: &[serde_json::Value]) {
        assert_eq!(frames.first().unwrap()["event"], "started", "{frames:?}");
        assert_eq!(frames.last().unwrap()["event"], "terminal", "{frames:?}");
        assert_eq!(
            frames.last().unwrap()["payload"]["status"],
            "completed",
            "{frames:?}"
        );
        for (sequence, frame) in frames.iter().enumerate() {
            assert_eq!(
                frame["seq"].as_u64(),
                Some(u64::try_from(sequence).unwrap())
            );
            assert_eq!(frame["stream_id"], frames[0]["stream_id"]);
            let typed: crate::stream_protocol::StreamFrame<crate::output_schema::SearchHitPayload> =
                serde_json::from_value(frame.clone()).unwrap();
            assert!(crate::stream_protocol::validate_stream_frame(&typed).valid);
        }
    }

    #[cfg(feature = "semantic-support")]
    struct CountingStreamEmbedder {
        inner: Arc<dyn frankensearch_core::Embedder>,
        calls: Arc<std::sync::atomic::AtomicUsize>,
    }

    #[cfg(feature = "semantic-support")]
    impl frankensearch_core::Embedder for CountingStreamEmbedder {
        fn embed<'a>(
            &'a self,
            cx: &'a Cx,
            text: &'a str,
        ) -> frankensearch_core::SearchFuture<'a, Vec<f32>> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.inner.embed(cx, text)
        }

        fn identity(&self) -> SearchResult<&frankensearch_core::EmbeddingIdentityBundleV1> {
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
            self.inner.is_semantic()
        }

        fn category(&self) -> frankensearch_core::ModelCategory {
            self.inner.category()
        }
    }

    #[cfg(feature = "semantic-support")]
    fn count_stream_embeddings(
        cx: &Cx,
        slot: &mut Option<crate::runtime::AdmittedEmbedder>,
    ) -> Arc<std::sync::atomic::AtomicUsize> {
        let inner = slot.take().expect("admitted fixture producer").embedder;
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        *slot = Some(
            crate::runtime::AdmittedEmbedder::admit(
                cx,
                Arc::new(CountingStreamEmbedder {
                    inner,
                    calls: Arc::clone(&calls),
                }),
            )
            .unwrap(),
        );
        calls
    }

    #[cfg(feature = "semantic-support")]
    #[test]
    fn raw_stream_modes_select_their_own_primary_and_preserve_cached_full_answers() {
        // Quality retrieval uses the caller's blocking-work gateway even with
        // deterministic providers; a synthetic test Cx cannot complete it.
        let scheduler = asupersync::runtime::RuntimeBuilder::current_thread()
            .blocking_threads(0, 2)
            .build()
            .expect("build stream search runtime");
        scheduler.block_on(async {
            let cx = Cx::current().expect("runtime root installs a spawn-capable Cx");
            let directory = tempfile::tempdir().unwrap();
            let mut resources = crate::runtime::tests::published_blend_resources(directory.path());
            let fast_calls = count_stream_embeddings(&cx, &mut resources.fast_embedder);
            let quality_calls = count_stream_embeddings(&cx, &mut resources.quality_embedder);
            let mut config = FsfsConfig::default();
            config.search.quality_timeout_ms = 5_000;
            config.search.rerank = false;
            let runtime = FsfsRuntime::new(config).with_cli_input(CliInput {
                index_dir: Some(directory.path().to_path_buf()),
                ..CliInput::default()
            });
            let request = |mode: &str| {
                serde_json::json!({
                    "query": "how to recover network requests",
                    "stream": true,
                    "limit": 10,
                    "mode": mode,
                    "rerank": false,
                })
            };
            let buffered =
                FsfsRuntime::parse_search_serve_request(&request("full").to_string()).unwrap();
            let mut cache = HashMap::new();
            let cold = runtime
                .execute_search_serve_request(
                    &cx,
                    buffered.clone(),
                    &mut resources,
                    &mut cache,
                    true,
                )
                .await
                .unwrap();
            assert!(!cold.cached);
            assert_eq!(cold.payloads.len(), 2, "fixture must refine full search");
            assert_eq!(
                cold.payloads[0].phase,
                crate::output_schema::SearchOutputPhase::Initial
            );
            assert_eq!(
                cold.payloads[1].phase,
                crate::output_schema::SearchOutputPhase::Refined,
                "cache-positive fixture must complete quality retrieval: {:?}",
                cold.payloads
            );
            let cached_full = cold.payloads;
            assert_eq!(cache.len(), 1);

            let mut policy_only = request("full");
            policy_only["fast_only"] = true.into();
            for message in [request("fast"), request("fast_only"), policy_only] {
                let fast_before = fast_calls.load(Ordering::SeqCst);
                let quality_before = quality_calls.load(Ordering::SeqCst);
                let frames = raw_stream_exchange(&cx, &runtime, &mut resources, message).await;
                assert_completed_stream(&frames);
                assert!(fast_calls.load(Ordering::SeqCst) > fast_before);
                assert_eq!(quality_calls.load(Ordering::SeqCst), quality_before);
                assert_eq!(frames[0]["payload"]["skip_reason"], "fast_only");
                let winner = frames
                    .iter()
                    .find(|frame| frame["event"] == "result")
                    .unwrap();
                assert_eq!(winner["payload"]["item"]["path"], "a.rs");
                assert_eq!(
                    frames
                        .iter()
                        .filter(
                            |frame| frame["payload"]["reason_code"] == "query.stream.initial_ready"
                        )
                        .count(),
                    1
                );
                assert!(
                    !frames.iter().any(
                        |frame| frame["payload"]["reason_code"] == "query.stream.refined_ready"
                    )
                );
            }

            // Quality-only must remain usable even when the configured fast
            // producer cannot be resolved; its independent winner is b.rs.
            let mut quality_runtime = runtime.clone();
            quality_runtime.config.indexing.fast_model = "unregistered-fast-producer".to_owned();
            for mode in ["quality", "quality_only"] {
                let fast_before = fast_calls.load(Ordering::SeqCst);
                let quality_before = quality_calls.load(Ordering::SeqCst);
                let frames =
                    raw_stream_exchange(&cx, &quality_runtime, &mut resources, request(mode)).await;
                assert_completed_stream(&frames);
                assert_eq!(fast_calls.load(Ordering::SeqCst), fast_before);
                assert!(quality_calls.load(Ordering::SeqCst) > quality_before);
                assert_eq!(
                    frames[0]["payload"]["vector_generation_id"],
                    "blend-quality-2"
                );
                assert_eq!(frames[0]["payload"]["skip_reason"], "quality_only");
                let winner = frames
                    .iter()
                    .find(|frame| frame["event"] == "result")
                    .unwrap();
                assert_eq!(winner["payload"]["item"]["path"], "b.rs");
                assert_eq!(
                    frames
                        .iter()
                        .filter(
                            |frame| frame["payload"]["reason_code"] == "query.stream.initial_ready"
                        )
                        .count(),
                    1
                );
                assert!(
                    !frames.iter().any(
                        |frame| frame["payload"]["reason_code"] == "query.stream.refined_ready"
                    )
                );
            }

            // Raw modes neither fill nor relabel the shared full-mode entry.
            assert_eq!(cache.len(), 1);
            let warm = runtime
                .execute_search_serve_request(&cx, buffered, &mut resources, &mut cache, true)
                .await
                .unwrap();
            assert!(warm.cached);
            assert_eq!(warm.payloads, cached_full);
            let full = raw_stream_exchange(&cx, &runtime, &mut resources, request("full")).await;
            assert_completed_stream(&full);
            let phases = full
                .iter()
                .filter_map(|frame| {
                    frame["payload"]["reason_code"].as_str().filter(|code| {
                        *code == "query.stream.initial_ready"
                            || *code == "query.stream.refined_ready"
                    })
                })
                .collect::<Vec<_>>();
            assert_eq!(
                phases,
                ["query.stream.initial_ready", "query.stream.refined_ready"]
            );
        });
    }

    #[cfg(feature = "semantic-support")]
    #[test]
    fn raw_quality_stream_refuses_conflicts_and_pressure_before_started_or_inference() {
        use crate::config::DegradationOverrideMode;

        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let mut resources = crate::runtime::tests::published_blend_resources(directory.path());
            let fast_calls = count_stream_embeddings(&cx, &mut resources.fast_embedder);
            let quality_calls = count_stream_embeddings(&cx, &mut resources.quality_embedder);
            let runtime = FsfsRuntime::new(FsfsConfig::default()).with_cli_input(CliInput {
                index_dir: Some(directory.path().to_path_buf()),
                ..CliInput::default()
            });
            let request = serde_json::json!({
                "query": "quality query", "mode": "quality_only", "stream": true,
                "rerank": false,
            });
            let mut conflict = request.clone();
            conflict["fast_only"] = serde_json::json!(true);
            let refused = raw_stream_exchange(&cx, &runtime, &mut resources, conflict).await;
            assert_eq!(refused.len(), 1);
            assert_eq!(refused[0]["ok"], false);
            assert!(refused[0]["error"].to_string().contains("search.fast_only"));
            assert!(refused[0].get("event").is_none());

            for pressure in [
                DegradationOverrideMode::ForceLexicalOnly,
                DegradationOverrideMode::ForceMetadataOnly,
                DegradationOverrideMode::ForcePaused,
            ] {
                let mut pressured = runtime.clone();
                pressured.config.pressure.degradation_override = pressure;
                let refused =
                    raw_stream_exchange(&cx, &pressured, &mut resources, request.clone()).await;
                assert_eq!(refused.len(), 1, "{pressure:?}: {refused:?}");
                assert_eq!(refused[0]["ok"], false, "{refused:?}");
                assert!(
                    refused[0]["error"]
                        .to_string()
                        .contains("pressure.degradation_override")
                );
                assert!(refused[0].get("event").is_none());
            }
            assert_eq!(fast_calls.load(Ordering::SeqCst), 0);
            assert_eq!(quality_calls.load(Ordering::SeqCst), 0);
        });
    }

    #[test]
    fn complete_daemon_streams_explicit_lexical_modes_without_semantic_models() {
        use crate::config::DegradationOverrideMode;

        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir_in("/tmp").unwrap();
            let source = directory.path().join("source");
            let root = directory.path().join("store");
            fs::create_dir(&source).unwrap();
            fs::write(source.join("alpha.md"), "sharedtoken alpha document").unwrap();
            let mut config = FsfsConfig::default();
            "{index_dir}/catalog.sqlite".clone_into(&mut config.storage.db_path);
            config.indexing.offline = true;
            config.indexing.model_dir =
                directory.path().join("absent-models").display().to_string();
            config.search.rerank = false;
            config.pressure.degradation_override = DegradationOverrideMode::ForceLexicalOnly;
            let mut runtime = FsfsRuntime::new(config).with_cli_input(CliInput {
                command: CliCommand::Daemon,
                target_path: Some(source),
                index_dir: Some(root.clone()),
                quiet: true,
                ..CliInput::default()
            });
            assert!(matches!(
                runtime
                    .rebuild_retained_generation(&cx, &root)
                    .await
                    .unwrap(),
                GenerationPublication::Durable(_)
            ));
            // Selection is now per request, not forced by service pressure.
            runtime.config.pressure.degradation_override = DegradationOverrideMode::Auto;
            let endpoint = root.join(FSFS_DAEMON_SOCKET_FILE);
            let cancel = CancelOnDrop(cx.clone());
            let worker = std::thread::spawn(move || {
                let _cancel = cancel;
                let exchange = |mode: &str| {
                    let mut stream = connect_daemon(&endpoint);
                    writeln!(stream, "{{\"query\":\"sharedtoken\",\"stream\":true,\"mode\":\"{mode}\",\"rerank\":false,\"fast_only\":false}}").unwrap();
                    std::io::BufReader::new(stream)
                        .lines()
                        .map(|line| {
                            serde_json::from_str::<serde_json::Value>(&line.unwrap()).unwrap()
                        })
                        .collect::<Vec<_>>()
                };
                for mode in ["lexical", "lexical_only"] {
                    let frames = exchange(mode);
                    assert_completed_stream(&frames);
                    assert_eq!(frames[0]["payload"]["skip_reason"], "lexical_only");
                    assert!(
                        !frames[0]["payload"]["semantic_admitted"]
                            .as_bool()
                            .unwrap_or(false)
                    );
                    assert!(frames[0]["payload"]["vector_generation_id"].is_null());
                    let hits = frames
                        .iter()
                        .filter(|frame| frame["event"] == "result")
                        .collect::<Vec<_>>();
                    assert_eq!(hits.len(), 1);
                    assert!(
                        hits[0]["payload"]["item"]["path"]
                            .as_str()
                            .unwrap()
                            .ends_with("alpha.md")
                    );
                }
                let refused = exchange("quality_only");
                assert_eq!(refused.len(), 1, "{refused:?}");
                assert_eq!(refused[0]["ok"], false, "{refused:?}");
                assert!(refused[0].get("event").is_none(), "{refused:?}");
                assert!(
                    !refused[0]
                        .to_string()
                        .contains("unsupported streaming option")
                );
                // A refused required tier does not poison the next request.
                assert_completed_stream(&exchange("lexical_only"));
            });
            let result = runtime
                .run_mode_with_complete_generations(&cx, InterfaceMode::Cli, None, false)
                .await;
            worker.join().unwrap();
            assert!(
                matches!(result, Err(SearchError::Cancelled { .. })),
                "{result:?}"
            );
            cx.set_cancel_requested(false);
        });
    }

    #[test]
    fn complete_daemon_streams_apply_the_requests_search_policy() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir_in("/tmp").unwrap();
            let (runtime, root) = published_daemon_fixture(&cx, directory.path()).await;
            let endpoint = root.join(FSFS_DAEMON_SOCKET_FILE);
            let cancel = CancelOnDrop(cx.clone());
            let worker = std::thread::spawn(move || {
                let _cancel = cancel;
                let frames = |request: &[u8]| -> Vec<serde_json::Value> {
                    let mut stream = connect_daemon(&endpoint);
                    stream.write_all(request).unwrap();
                    let mut reader = std::io::BufReader::new(stream);
                    let mut frames = Vec::new();
                    loop {
                        assert!(frames.len() < 256, "missing stream terminal");
                        let mut line = String::new();
                        if reader.read_line(&mut line).unwrap() == 0 {
                            return frames;
                        }
                        let frame: serde_json::Value = serde_json::from_str(&line).unwrap();
                        let done = frame["event"] == "terminal" || frame["ok"] == false;
                        frames.push(frame);
                        if done {
                            return frames;
                        }
                    }
                };
                // An out-of-range budget is refused as a buffered request's is,
                // before the stream starts: the policy is read, not ignored.
                let refused = frames(
                    b"{\"query\":\"sharedtoken\",\"stream\":true,\"quality_timeout_ms\":10}\n",
                );
                assert_eq!(refused.len(), 1, "{refused:?}");
                assert_eq!(refused[0]["ok"], false, "{refused:?}");
                assert!(
                    refused[0].to_string().contains("at least 50 milliseconds"),
                    "{refused:?}"
                );
                let streamed = frames(
                    b"{\"query\":\"sharedtoken\",\"stream\":true,\"fast_only\":true,\"quality_timeout_ms\":60}\n",
                );
                assert_eq!(
                    streamed.first().unwrap()["event"],
                    "started",
                    "{streamed:?}"
                );
                assert_eq!(
                    streamed.last().unwrap()["event"],
                    "terminal",
                    "{streamed:?}"
                );
                assert_eq!(
                    streamed.last().unwrap()["payload"]["status"],
                    "completed",
                    "{streamed:?}"
                );
            });
            let result = runtime
                .run_mode_with_complete_generations(&cx, InterfaceMode::Cli, None, false)
                .await;
            worker.join().unwrap();
            assert!(
                matches!(result, Err(SearchError::Cancelled { .. })),
                "{result:?}"
            );
            cx.set_cancel_requested(false);
        });
    }

    #[test]
    fn complete_daemon_serves_around_an_incomplete_sender_then_accepts_its_request() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir_in("/tmp").unwrap();
            let (runtime, root) = published_daemon_fixture(&cx, directory.path()).await;
            let pointer = fs::read(root.join(COMPLETE_GENERATION_POINTER)).unwrap();
            let endpoint = root.join(FSFS_DAEMON_SOCKET_FILE);
            let client_endpoint = endpoint.clone();
            let cancel = CancelOnDrop(cx.clone());
            let worker = std::thread::spawn(move || {
                let _cancel = cancel;
                let mut stalled = connect_daemon(&client_endpoint);
                stalled.write_all(b"{").unwrap();
                let exchange = |request: &[u8]| -> serde_json::Value {
                    let mut client = connect_daemon(&client_endpoint);
                    client.write_all(request).unwrap();
                    let mut line = String::new();
                    std::io::BufReader::new(client)
                        .read_line(&mut line)
                        .unwrap();
                    serde_json::from_str(&line).unwrap()
                };
                assert_eq!(exchange(b"ready\n")["event"], "ready");
                let reply = exchange(b"{\"query\":\"sharedtoken\",\"limit\":10}\n");
                assert_eq!(reply["ok"], true);
                assert_eq!(
                    reply["payloads"].as_array().unwrap().last().unwrap()["hits"]
                        .as_array()
                        .unwrap()
                        .len(),
                    1
                );
                // Merely waiting for the first peer's timeout cannot pass:
                // that same peer must still finish and receive its own result.
                stalled
                    .write_all(b"\"query\":\"sharedtoken\",\"limit\":10}\n")
                    .unwrap();
                let mut line = String::new();
                std::io::BufReader::new(stalled)
                    .read_line(&mut line)
                    .unwrap();
                let reply: serde_json::Value = serde_json::from_str(&line).unwrap();
                assert_eq!(reply["ok"], true);
                assert_eq!(
                    reply["payloads"].as_array().unwrap().last().unwrap()["query"],
                    "sharedtoken"
                );
                let stop = exchange(control::SHUTDOWN_REQUEST);
                assert_eq!(stop["ok"], true);
                assert_eq!(stop["event"], "shutdown");
            });
            let result = runtime.run_complete_generation_daemon(&cx, &root).await;
            worker.join().unwrap();
            cx.set_cancel_requested(false);
            result.unwrap();
            assert!(!endpoint.exists());
            assert_eq!(
                fs::read(root.join(COMPLETE_GENERATION_POINTER)).unwrap(),
                pointer
            );
        });
    }
}
