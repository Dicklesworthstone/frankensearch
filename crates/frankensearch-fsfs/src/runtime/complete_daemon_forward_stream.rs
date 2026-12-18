//! Progressive CLI forwarding through the existing retained daemon and emitter.
//!
//! The socket carries canonical JSONL. Local TOON conversion changes only the
//! presentation, never retrieval. There is one request, no reconnect/replay,
//! a bounded partial record, and one deadline across connect, send and receive.

use std::collections::HashMap;
use std::future::Future;
use std::io::{self, ErrorKind, Write};
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::time::{Duration, Instant};

use asupersync::Cx;
use frankensearch_core::{SearchError, SearchResult};
use serde::{Deserialize, Serialize};

use super::super::super::super::{
    REASON_RERANK_APPLIED, SearchOutputPhase, SearchServeFrame, SearchServeOptions,
    SearchStreamResources, SearchStreamWriter,
};
use super::super::{FSFS_DAEMON_REQUEST_MAX_BYTES, IO_POLL_INTERVAL, admission, streaming};
use super::{
    FSFS_DAEMON_CLIENT_IO_TIMEOUT_MS, FSFS_DAEMON_RESPONSE_MAX_BYTES, ForwardedSearch, FsfsRuntime,
    LiveRetainedSearchReader, PeerOutcome, Reply, SearchCacheKey, SearchExecutionFlags, VERSION,
    codec_error, complete_cli_error, control, decode_reply, decode_request, encode_response,
    error_envelope, expansion, make_request, query_runtime, request_recovery_context,
    retained_search_checkpoint, run_request, validate_request, write_response,
};
#[cfg(test)]
use crate::CliCommand;
use crate::OutputFormat;
use crate::adapters::format_emitter::emit_stream_frame;
use crate::output_schema::mark_output_reported as already_reported;
pub(super) use crate::output_schema::reported_output_error as reported_error;
use crate::output_schema::{OutputError, SearchHitPayload, SearchPayload, output_error_from};
use crate::stream_protocol::{
    StreamEvent, StreamFrame, StreamProgressEvent, StreamTerminalStatus, terminal_event_from_error,
    validate_stream_frame,
};

type Frame = StreamFrame<SearchHitPayload>;

const MAX_RECEIVE_TURN_BYTES: usize = 64 * 1024;
const MAX_RECEIVE_TURN_READS: usize = 32;

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct StreamRequest {
    fsfs_complete_cli_stream: u32,
    request: ForwardedSearch,
}

pub(super) fn is_streamed(bytes: &[u8]) -> bool {
    serde_json::from_slice::<serde_json::Value>(bytes)
        .is_ok_and(|value| value.get("fsfs_complete_cli_stream").is_some())
}

fn parse_request(bytes: &[u8]) -> SearchResult<StreamRequest> {
    // Both wrapper and nested request reject unknown and duplicate fields.
    // In particular, an older daemon sees no top-level query it could execute.
    let request: StreamRequest = serde_json::from_slice(bytes).map_err(codec_error)?;
    if request.fsfs_complete_cli_stream != VERSION || request.request.search.query.trim().is_empty()
    {
        return Err(complete_cli_error(
            "daemon_stream",
            "unsupported streaming CLI protocol",
        ));
    }
    // Reuse the buffered protocol's semantic version/id/limit checks. Duplicate
    // fields were already rejected above before this typed projection existed.
    decode_request(&serde_json::to_vec(&request.request).map_err(codec_error)?)?;
    Ok(request)
}

pub(super) fn admission_policy(
    bytes: &[u8],
) -> SearchResult<(Duration, super::SearchExecutionMode)> {
    Ok(parse_request(bytes)?.request.search.admission_policy())
}

pub(super) fn cache_request(bytes: &[u8]) -> SearchResult<ForwardedSearch> {
    Ok(parse_request(bytes)?.request)
}

pub(super) async fn refuse_admission(
    cx: &Cx,
    runtime: &FsfsRuntime,
    peer: &mut UnixStream,
    bytes: &[u8],
    timeout: Duration,
    error: SearchError,
) -> SearchResult<PeerOutcome> {
    write_refusal(cx, runtime, peer, parse_request(bytes)?, timeout, error).await
}

async fn write_refusal(
    cx: &Cx,
    runtime: &FsfsRuntime,
    peer: &mut UnixStream,
    request: StreamRequest,
    timeout: Duration,
    error: SearchError,
) -> SearchResult<PeerOutcome> {
    if matches!(error, SearchError::Cancelled { .. }) {
        return Err(error);
    }
    let mut result = error_envelope(&error);
    if let Some(recovery) = request_recovery_context(runtime, &request.request.search) {
        result.error = Some(recovery.output_error(&error));
    }
    let reply = Reply {
        fsfs_complete_cli: VERSION,
        request_id: request.request.request_id,
        query: request.request.search.query,
        result,
    };
    let bytes = encode_response(&reply)?;
    write_response(cx, peer, &bytes, timeout).await?;
    Ok(PeerOutcome::Search)
}

pub(super) async fn serve(
    cx: &Cx,
    runtime: &FsfsRuntime,
    session: &mut LiveRetainedSearchReader,
    peer: &mut UnixStream,
    bytes: &[u8],
    timeout: Duration,
    mut cache: Option<&mut HashMap<SearchCacheKey, Vec<SearchPayload>>>,
) -> SearchResult<PeerOutcome> {
    let request = parse_request(bytes)?;
    let output = streaming::PhaseWriter::new(peer)?;
    let mut writer = output.clone();
    let expansion_output = output.clone();
    let mut expansion_peer = peer.try_clone()?;
    let producer = async {
        validate_request(runtime, session.store.root(), &request.request)?;
        if session.refresh(cx).await?
            && let Some(cache) = cache.as_mut()
        {
            cache.clear();
        }
        let query_runtime = query_runtime(session, &request.request.search, true)?;
        if request.request.search.expand {
            return Box::pin(query_runtime.run_search_stream_with_query_expansion(
                cx,
                &request.request.search.query,
                request.request.search.limit,
                &request.request.request_id,
                &mut writer,
                Some(SearchStreamResources {
                    resources: &mut session.reader.resources,
                    flags: SearchExecutionFlags {
                        include_snippets: true,
                        persist_explain_session: true,
                    },
                    requested_mode: query_runtime.requested_search_mode(),
                }),
                expansion::receive_variants(
                    cx,
                    &request.request,
                    &mut expansion_peer,
                    expansion_output,
                ),
            ))
            .await;
        }
        if !request.request.search.explain {
            return serve_cached_search(
                cx,
                &query_runtime,
                session,
                &request.request,
                &mut writer,
                cache,
            )
            .await;
        }
        query_runtime
            .run_search_stream_command_with_writer(
                cx,
                &request.request.search.query,
                request.request.search.limit,
                &request.request.request_id,
                &mut writer,
                Some(SearchStreamResources {
                    resources: &mut session.reader.resources,
                    flags: SearchExecutionFlags {
                        include_snippets: true,
                        persist_explain_session: true,
                    },
                    requested_mode: query_runtime.requested_search_mode(),
                }),
            )
            .await
    };
    let result = Box::pin(run_request(
        cx,
        request.request.search.delivery_budget(),
        streaming::drive(cx, &output, producer),
    ))
    .await;
    match result {
        Ok(()) => Ok(PeerOutcome::Search),
        Err(error @ SearchError::Cancelled { .. }) => Err(error),
        Err(error) if output.emitted() => Err(error),
        Err(error) => {
            // Before any canonical frame was exposed, use the same correlated
            // refusal as buffered forwarding. Never switch protocols mid-stream.
            write_refusal(cx, runtime, peer, request, timeout, error).await
        }
    }
}

/// Keep ordinary progressive framing while using the shared daemon executor.
/// The sink publishes Initial immediately on a miss; a hit replays every
/// retained phase under this request's ID and a fresh terminal event.
async fn serve_cached_search(
    cx: &Cx,
    runtime: &FsfsRuntime,
    session: &mut LiveRetainedSearchReader,
    request: &ForwardedSearch,
    writer: &mut streaming::PhaseWriter,
    cache: Option<&mut HashMap<SearchCacheKey, Vec<SearchPayload>>>,
) -> SearchResult<()> {
    let mut sequence = 0;
    let stream_id = &request.request_id;
    runtime.emit_search_stream_started(&request.search.query, stream_id, &mut sequence, writer)?;
    let cache_enabled = cache.is_some();
    let mut disabled_cache = HashMap::new();
    let cache = cache.unwrap_or(&mut disabled_cache);
    // Every fallible search operation after Started must return through the
    // terminal handler, including a pressure override that refuses the mode
    // before the executor is entered.
    let result = async {
        let mode = runtime
            .search_mode_for_query(&request.search.query, runtime.requested_search_mode())?;
        let mut cached = false;
        let mut sink = |frame| match frame {
            SearchServeFrame::Attested { cached: hit, .. } => {
                cached = hit;
                Ok(())
            }
            SearchServeFrame::Phase { payload } => {
                if cached && payload.phase == SearchOutputPhase::Initial {
                    let frame = Frame::new(
                        stream_id,
                        sequence,
                        super::super::super::iso_timestamp_now(),
                        "search",
                        StreamEvent::Progress(StreamProgressEvent {
                            stage: "cache".to_owned(),
                            completed_units: 1,
                            total_units: Some(1),
                            reason_code: "daemon_cache_hit".to_owned(),
                            message: "Replaying complete cached search phases".to_owned(),
                            recovery_plans: std::collections::BTreeMap::new(),
                            zero_signal: std::collections::BTreeMap::new(),
                        }),
                    );
                    emit_stream_frame(&frame, OutputFormat::Jsonl, writer)?;
                    sequence = sequence.saturating_add(1);
                }
                runtime.emit_search_stream_payload(&payload, stream_id, &mut sequence, writer)
            }
            SearchServeFrame::Terminal { .. } => Err(complete_cli_error(
                "daemon_stream",
                "search executor emitted an unexpected terminal frame",
            )),
        };
        runtime
            .execute_search_serve_request_with_sink(
                cx,
                request.search.as_serve_request(mode),
                &mut session.reader.resources,
                cache,
                SearchServeOptions {
                    hot_cache_enabled: cache_enabled && !request.search.visibility_scope,
                    persist_explain_session: true,
                },
                Some(&mut sink),
            )
            .await
    }
    .await;
    match result {
        Ok(_) => runtime.emit_search_stream_terminal_completed(stream_id, &mut sequence, writer),
        Err(error) => {
            runtime.emit_search_stream_terminal_error(
                stream_id,
                &error,
                runtime.requested_search_mode(),
                &mut sequence,
                writer,
            )?;
            Err(error)
        }
    }
}

#[derive(Debug, Default, PartialEq, Eq)]
enum ExpansionState {
    #[default]
    BeforeInitial,
    InitialReady,
    Sent,
}

#[derive(Default)]
struct ReceiveState {
    next_sequence: u64,
    started: bool,
    expansion: ExpansionState,
    // Scored hits and original candidate budget for the current phase only.
    scored_head: Option<(u64, u64)>,
    terminal: Option<Frame>,
    // Conservative: a Write error may have followed a partially written frame.
    // No other envelope or terminal may then be appended to that partial record.
    output_attempted: bool,
    output_failed: bool,
}

impl ReceiveState {
    fn accept(&mut self, frame: Frame, request: &ForwardedSearch) -> SearchResult<Option<Frame>> {
        // Reuse the public protocol validator, including terminal category and
        // retry constraints. Correlation and session order add to that contract,
        // rather than replacing it with a second, more permissive schema.
        if !validate_stream_frame(&frame).valid
            || self.terminal.is_some()
            || frame.command != "search"
            || frame.ts.trim().is_empty()
            || frame.stream_id != request.request_id
            || (self.started && frame.seq != self.next_sequence)
        {
            return Err(complete_cli_error(
                "daemon_stream",
                "invalid stream identity, ordering or trailing frame",
            ));
        }
        match &frame.event {
            StreamEvent::Started(started) => {
                if self.started
                    || started.stream_id != request.request_id
                    || started.query != request.search.query
                    || started.format != "jsonl"
                {
                    return Err(complete_cli_error(
                        "daemon_stream",
                        "invalid or duplicate Started frame",
                    ));
                }
                self.started = true;
            }
            _ if !self.started => {
                return Err(complete_cli_error(
                    "daemon_stream",
                    "stream did not begin with Started",
                ));
            }
            StreamEvent::Terminal(terminal) => {
                let coherent = match terminal.status {
                    StreamTerminalStatus::Completed => {
                        terminal.exit_code == 0
                            && terminal.error.is_none()
                            && (!request.search.expand || self.expansion == ExpansionState::Sent)
                    }
                    StreamTerminalStatus::Failed | StreamTerminalStatus::Cancelled => {
                        (1..=255).contains(&terminal.exit_code)
                            && terminal
                                .error
                                .as_ref()
                                .is_some_and(|error| error.exit_code == terminal.exit_code)
                    }
                };
                if !coherent {
                    return Err(complete_cli_error(
                        "daemon_stream",
                        "inconsistent terminal status or error",
                    ));
                }
                // Hold success until EOF proves there are no trailing records.
                // Keep this sequence available for a replacement failure terminal.
                self.terminal = Some(frame);
                return Ok(None);
            }
            StreamEvent::Result(result)
                if result.rank == 0
                    || u64::try_from(result.item.rank).ok() != Some(result.rank)
                    || frame.rerank.is_some_and(|row| {
                        !self.scored_head.is_some_and(|(scored, budget)| {
                            result.rank <= scored
                                && u64::try_from(row.original_rank).is_ok_and(|rank| rank <= budget)
                        })
                    }) =>
            {
                return Err(complete_cli_error(
                    "daemon_stream",
                    "result rank or rerank score inconsistent with the current phase",
                ));
            }
            StreamEvent::Progress(progress) => {
                self.scored_head = progress.total_units.and_then(|budget| {
                    (request.search.policy.rerank
                        && progress.stage == "rerank"
                        && progress.reason_code == REASON_RERANK_APPLIED
                        && progress.completed_units <= budget)
                        .then_some((progress.completed_units, budget))
                });
                if progress.reason_code == "query.stream.initial_ready"
                    && self.expansion == ExpansionState::BeforeInitial
                {
                    self.expansion = ExpansionState::InitialReady;
                }
            }
            _ => {}
        }
        // The public frame contract requires monotonic sequence numbers, not
        // a particular initial value. Preserve the producer's starting value.
        self.next_sequence = frame
            .seq
            .checked_add(1)
            .ok_or_else(|| complete_cli_error("daemon_stream", "stream sequence exhausted"))?;
        Ok(Some(frame))
    }

    fn emit<W: Write>(
        &mut self,
        mut frame: Frame,
        format: OutputFormat,
        output: &mut W,
    ) -> SearchResult<()> {
        if let StreamEvent::Started(started) = &mut frame.event {
            started.format = format.to_string();
        }
        let mut tracked = SearchStreamWriter {
            inner: output,
            failed: false,
            wrote: false,
        };
        let result = emit_stream_frame(&frame, format, &mut tracked)
            .and_then(|()| tracked.flush().map_err(SearchError::Io));
        let attempted = tracked.wrote || tracked.failed;
        self.output_attempted |= attempted;
        if result.is_err() {
            self.output_failed |= attempted;
            if !attempted {
                // A rejected encoding exposed no frame. Reuse its sequence
                // for the failure terminal rather than leaving an output gap.
                self.next_sequence = frame.seq;
            }
        }
        result
    }
}

#[allow(clippy::too_many_arguments)] // Request identity, deadline and output state remain borrowed.
async fn receive_with_query_expansion<W, F>(
    cx: &Cx,
    peer: &mut UnixStream,
    request: &ForwardedSearch,
    started: Instant,
    timeout: Duration,
    format: OutputFormat,
    state: &mut ReceiveState,
    output: &mut W,
    expansion_future: F,
) -> SearchResult<Option<OutputError>>
where
    W: Write + Send,
    F: Future<Output = SearchResult<crate::query_expansion::ExpansionResult>> + Send,
{
    let mut record = Vec::new();
    let mut chunk = [0_u8; 8192];
    let mut expansion_future = Some(expansion_future);
    let mut turn_bytes = 0;
    let mut turn_reads = 0;
    loop {
        retained_search_checkpoint(cx)?;
        control::remaining(started, timeout)?;
        // A warm daemon can keep the socket readable through an entire large
        // result set. Checkpoints alone cannot let another task request
        // cancellation on the same worker: yield after bounded byte/syscall
        // progress, just as the daemon's request reader and output drain do.
        // EINTR consumes a turn too. This is a scheduler yield, not an added
        // I/O-timer delay for every chunk of an otherwise ready response.
        if turn_bytes >= MAX_RECEIVE_TURN_BYTES || turn_reads == MAX_RECEIVE_TURN_READS {
            admission::yield_turn(cx).await?;
            turn_bytes = 0;
            turn_reads = 0;
            continue;
        }
        let read_limit = chunk.len().min(MAX_RECEIVE_TURN_BYTES - turn_bytes);
        turn_reads += 1;
        match control::read_response_chunk(
            cx,
            peer,
            &mut chunk[..read_limit],
            started,
            timeout,
            IO_POLL_INTERVAL,
        )
        .await
        {
            Ok(Some(0)) => {
                if !record.is_empty() {
                    return Err(io::Error::new(
                        ErrorKind::UnexpectedEof,
                        "partial daemon stream record",
                    )
                    .into());
                }
                let terminal = state.terminal.take().ok_or_else(|| {
                    SearchError::Io(io::Error::new(
                        ErrorKind::UnexpectedEof,
                        "daemon stream closed without Terminal",
                    ))
                })?;
                let error = match &terminal.event {
                    StreamEvent::Terminal(terminal) => terminal.error.clone(),
                    _ => {
                        return Err(complete_cli_error(
                            "daemon_stream",
                            "missing terminal state",
                        ));
                    }
                };
                state.emit(terminal, format, output)?;
                return Ok(error);
            }
            Ok(Some(count)) => {
                turn_bytes += count;
                for part in chunk[..count].split_inclusive(|byte| *byte == b'\n') {
                    retained_search_checkpoint(cx)?;
                    control::remaining(started, timeout)?;
                    append_record(&mut record, part)?;
                    if part.last() != Some(&b'\n') {
                        continue;
                    }
                    if expansion::is_ready(&record) {
                        if !state.started
                            || state.expansion != ExpansionState::InitialReady
                            || state.terminal.is_some()
                        {
                            return Err(complete_cli_error(
                                "daemon_expansion",
                                "expansion readiness is out of order or duplicated",
                            ));
                        }
                        expansion::validate_ready(&record, request)?;
                        state.expansion = ExpansionState::Sent;
                        let future = expansion_future.take().ok_or_else(|| {
                            complete_cli_error(
                                "daemon_expansion",
                                "query expansion already consumed",
                            )
                        })?;
                        expansion::send_variants(cx, peer, request, started, timeout, future)
                            .await?;
                        record.clear();
                        continue;
                    }
                    if !state.started
                        && serde_json::from_slice::<serde_json::Value>(&record)
                            .is_ok_and(|value| value.get("fsfs_complete_cli").is_some())
                    {
                        return match decode_reply(&record, request) {
                            Err(error) => Err(error),
                            Ok(_) => Err(complete_cli_error(
                                "daemon_stream",
                                "buffered success cannot satisfy a stream request",
                            )),
                        };
                    }
                    let frame: Frame = serde_json::from_slice(&record).map_err(codec_error)?;
                    record.clear();
                    if let Some(frame) = state.accept(frame, request)? {
                        state.emit(frame, format, output)?;
                    }
                }
            }
            Ok(None) => {
                turn_bytes = 0;
                turn_reads = 0;
            }
            Err(SearchError::Io(error)) if error.kind() == ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
async fn receive<W: Write + Send>(
    cx: &Cx,
    peer: &mut UnixStream,
    request: &ForwardedSearch,
    started: Instant,
    timeout: Duration,
    format: OutputFormat,
    state: &mut ReceiveState,
    output: &mut W,
) -> SearchResult<Option<OutputError>> {
    let mut config = crate::FsfsConfig::default();
    config.indexing.offline = true;
    let runtime = FsfsRuntime::new(config);
    receive_with_query_expansion(
        cx,
        peer,
        request,
        started,
        timeout,
        format,
        state,
        output,
        runtime.expand_search_query(cx, &request.search.query),
    )
    .await
}

fn append_record(record: &mut Vec<u8>, part: &[u8]) -> SearchResult<()> {
    if part.len() > FSFS_DAEMON_RESPONSE_MAX_BYTES.saturating_sub(record.len()) {
        return Err(complete_cli_error(
            "daemon_stream",
            "stream record exceeds response bound",
        ));
    }
    record.extend_from_slice(part);
    Ok(())
}

fn finish_receive<W: Write>(
    state: &mut ReceiveState,
    request: &ForwardedSearch,
    format: OutputFormat,
    output: &mut W,
    result: SearchResult<Option<OutputError>>,
) -> SearchResult<()> {
    match result {
        Ok(None) => Ok(()),
        Ok(Some(error)) => Err(already_reported(error)),
        Err(error) if !state.output_attempted => Err(error),
        Err(error) => {
            let original = output_error_from(&error);
            if !state.output_failed {
                let terminal = Frame::new(
                    &request.request_id,
                    state.next_sequence,
                    super::super::super::iso_timestamp_now(),
                    "search",
                    StreamEvent::Terminal(terminal_event_from_error(&error, 0, 0)),
                );
                if let Err(output_error) = state.emit(terminal, format, output) {
                    return Err(already_reported(output_error_from(&output_error)));
                }
            }
            Err(already_reported(original))
        }
    }
}

impl FsfsRuntime {
    /// Forward a progressive search without initializing models in this client.
    ///
    /// # Errors
    /// Returns transport, configuration, protocol, cancellation or remote errors.
    /// Errors after delivery are marked so the process boundary emits no second
    /// envelope. A broken output writer is never written to again.
    pub(crate) async fn stream_complete_generation_daemon<W: Write + Send>(
        &self,
        cx: &Cx,
        root: &Path,
        query: &str,
        limit: usize,
        output: &mut W,
    ) -> SearchResult<()> {
        self.stream_complete_generation_daemon_with_query_expansion(
            cx,
            root,
            query,
            limit,
            output,
            self.expand_search_query(cx, query),
        )
        .await
    }

    pub(super) async fn stream_complete_generation_daemon_with_query_expansion<W, F>(
        &self,
        cx: &Cx,
        root: &Path,
        query: &str,
        limit: usize,
        output: &mut W,
        expansion_future: F,
    ) -> SearchResult<()>
    where
        W: Write + Send,
        F: Future<Output = SearchResult<crate::query_expansion::ExpansionResult>> + Send,
    {
        retained_search_checkpoint(cx)?;
        if !matches!(
            self.cli_input.format,
            OutputFormat::Jsonl | OutputFormat::Toon
        ) {
            return Err(complete_cli_error(
                "daemon_options",
                "stream forwarding requires JSONL/TOON",
            ));
        }
        let request = StreamRequest {
            fsfs_complete_cli_stream: VERSION,
            request: make_request(self, root, query, limit)?,
        };
        let mut bytes = serde_json::to_vec(&request).map_err(codec_error)?;
        bytes.push(b'\n');
        if bytes.len() > FSFS_DAEMON_REQUEST_MAX_BYTES {
            return Err(complete_cli_error(
                "daemon_request",
                "request exceeds its byte limit",
            ));
        }
        parse_request(&bytes)?;
        let path = self.complete_generation_socket_path(root)?;
        let timeout = request.request.search.delivery_budget();
        let started = Instant::now();
        let mut peer = control::connect_and_send(
            cx,
            &path,
            &bytes,
            started,
            Duration::from_millis(FSFS_DAEMON_CLIENT_IO_TIMEOUT_MS),
        )
        .await?;
        let mut state = ReceiveState::default();
        let result = receive_with_query_expansion(
            cx,
            &mut peer,
            &request.request,
            started,
            timeout,
            self.cli_input.format,
            &mut state,
            output,
            expansion_future,
        )
        .await;
        finish_receive(
            &mut state,
            &request.request,
            self.cli_input.format,
            output,
            result,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::FsfsConfig;
    use crate::stream_protocol::{StreamStartedEvent, terminal_event_completed};
    use std::io::Read;
    use std::net::Shutdown;

    fn request() -> ForwardedSearch {
        let root = tempfile::tempdir().unwrap();
        make_request(
            &FsfsRuntime::new(FsfsConfig::default()),
            root.path(),
            "query",
            10,
        )
        .unwrap()
    }

    fn started(request: &ForwardedSearch) -> Frame {
        Frame::new(
            &request.request_id,
            0,
            "2026-09-21T00:00:00Z",
            "search",
            StreamEvent::Started(StreamStartedEvent::new(
                &request.request_id,
                &request.search.query,
                "jsonl",
            )),
        )
    }

    fn completed(request: &ForwardedSearch) -> Frame {
        Frame::new(
            &request.request_id,
            1,
            "2026-09-21T00:00:00Z",
            "search",
            StreamEvent::Terminal(terminal_event_completed()),
        )
    }

    fn frames_bytes(frames: &[Frame]) -> Vec<u8> {
        let mut bytes = Vec::new();
        for frame in frames {
            emit_stream_frame(frame, OutputFormat::Jsonl, &mut bytes).unwrap();
        }
        bytes
    }

    fn initial(request: &ForwardedSearch) -> Frame {
        Frame::new(
            &request.request_id,
            1,
            "2026-09-21T00:00:00Z",
            "search",
            StreamEvent::Progress(StreamProgressEvent {
                stage: if request.search.quality_only {
                    "retrieve.quality"
                } else {
                    "retrieve.fast"
                }
                .to_owned(),
                completed_units: 0,
                total_units: Some(0),
                reason_code: "query.stream.initial_ready".to_owned(),
                message: "original results ready".to_owned(),
                recovery_plans: std::collections::BTreeMap::new(),
                zero_signal: std::collections::BTreeMap::new(),
            }),
        )
    }

    fn ready(request: &ForwardedSearch) -> Vec<u8> {
        let mut bytes = serde_json::to_vec(&serde_json::json!({
            "fsfs_complete_cli_expansion": VERSION,
            "request_id": request.request_id,
            "query": request.search.query,
        }))
        .unwrap();
        bytes.push(b'\n');
        bytes
    }

    fn fallback(request: &ForwardedSearch) -> crate::query_expansion::ExpansionResult {
        crate::query_expansion::ExpansionResult {
            queries: vec![crate::query_expansion::ExpandedQuery {
                text: request.search.query.clone(),
                strategy: crate::query_expansion::ExpansionStrategy::Original,
            }],
            backend_used: None,
            elapsed_ms: 0,
        }
    }

    #[test]
    fn client_expands_once_after_initial_and_keeps_internal_records_out_of_both_formats() {
        use std::sync::{Arc, Mutex};

        struct SharedOutput(Arc<Mutex<Vec<u8>>>);
        impl Write for SharedOutput {
            fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
                self.0.lock().unwrap().extend_from_slice(bytes);
                Ok(bytes.len())
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }

        asupersync::test_utils::run_test_with_cx(|cx| async move {
            for (quality_only, format) in [
                (false, OutputFormat::Jsonl),
                (true, OutputFormat::Jsonl),
                (false, OutputFormat::Toon),
            ] {
                let mut request = request();
                request.search.expand = true;
                request.search.quality_only = quality_only;
                let prefix = frames_bytes(&[started(&request), initial(&request)]);
                let mut wire = prefix.clone();
                wire.extend(ready(&request));
                let terminal = Frame {
                    seq: 2,
                    ..completed(&request)
                };
                wire.extend(frames_bytes(&[terminal]));
                let (mut peer, mut server) = UnixStream::pair().unwrap();
                peer.set_nonblocking(true).unwrap();
                server.write_all(&wire).unwrap();
                server.shutdown(Shutdown::Write).unwrap();
                let visible = Arc::new(Mutex::new(Vec::new()));
                let mut output = SharedOutput(Arc::clone(&visible));
                let mut state = ReceiveState::default();
                let result = receive_with_query_expansion(
                    &cx,
                    &mut peer,
                    &request,
                    Instant::now(),
                    Duration::from_secs(1),
                    format,
                    &mut state,
                    &mut output,
                    async {
                        let visible = visible.lock().unwrap();
                        assert!(
                            String::from_utf8_lossy(&visible)
                                .contains("query.stream.initial_ready")
                        );
                        assert!(
                            !String::from_utf8_lossy(&visible)
                                .contains("fsfs_complete_cli_expansion")
                        );
                        Ok(fallback(&request))
                    },
                )
                .await;
                finish_receive(&mut state, &request, format, &mut output, result).unwrap();
                assert_eq!(state.expansion, ExpansionState::Sent);
                let mut sent = Vec::new();
                server.read_to_end(&mut sent).unwrap();
                let variants: serde_json::Value = serde_json::from_slice(&sent).unwrap();
                assert_eq!(variants["request_id"], request.request_id);
                assert_eq!(variants["queries"].as_array().unwrap().len(), 1);
                let visible = visible.lock().unwrap();
                let text = std::str::from_utf8(&visible).unwrap();
                assert!(!text.contains("fsfs_complete_cli_expansion"));
                if format == OutputFormat::Jsonl {
                    let frames = text
                        .lines()
                        .map(|line| serde_json::from_str::<Frame>(line).unwrap())
                        .collect::<Vec<_>>();
                    assert_eq!(frames.len(), 3);
                    assert_eq!(frames[2].seq, 2);
                    assert!(
                        matches!(&frames[2].event, StreamEvent::Terminal(terminal) if terminal.status == StreamTerminalStatus::Completed)
                    );
                } else {
                    assert_eq!(text.matches('\u{001e}').count(), 3);
                }
                drop(visible);
            }
        });
    }

    #[test]
    fn invalid_expansion_order_or_identity_owns_one_failure_terminal_without_regeneration() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        asupersync::test_utils::run_test_with_cx(|cx| async move {
            for fault in [
                "before_initial",
                "wrong_id",
                "duplicate",
                "missing",
                "ordinary",
            ] {
                let mut request = request();
                request.search.expand = fault != "ordinary";
                let mut wire = frames_bytes(&[started(&request)]);
                if fault != "before_initial" {
                    wire.extend(frames_bytes(&[initial(&request)]));
                }
                if fault != "missing" {
                    let mut admission = ready(&request);
                    if fault == "wrong_id" {
                        let mut value: serde_json::Value =
                            serde_json::from_slice(&admission).unwrap();
                        value["request_id"] = serde_json::json!("somebody else");
                        admission = serde_json::to_vec(&value).unwrap();
                        admission.push(b'\n');
                    }
                    wire.extend(&admission);
                    if fault == "duplicate" {
                        wire.extend(admission);
                    }
                }
                wire.extend(frames_bytes(&[Frame {
                    seq: 2,
                    ..completed(&request)
                }]));
                let (mut peer, mut server) = UnixStream::pair().unwrap();
                peer.set_nonblocking(true).unwrap();
                server.write_all(&wire).unwrap();
                server.shutdown(Shutdown::Write).unwrap();
                let calls = AtomicUsize::new(0);
                let mut state = ReceiveState::default();
                let mut output = Vec::new();
                let result = receive_with_query_expansion(
                    &cx,
                    &mut peer,
                    &request,
                    Instant::now(),
                    Duration::from_secs(1),
                    OutputFormat::Jsonl,
                    &mut state,
                    &mut output,
                    async {
                        calls.fetch_add(1, Ordering::SeqCst);
                        Ok(fallback(&request))
                    },
                )
                .await;
                let failure = finish_receive(
                    &mut state,
                    &request,
                    OutputFormat::Jsonl,
                    &mut output,
                    result,
                )
                .unwrap_err();
                assert!(
                    FsfsRuntime::forwarded_search_error_was_emitted(&failure),
                    "{fault}"
                );
                assert!(!FsfsRuntime::is_stale_daemon_refusal(&failure), "{fault}");
                assert_eq!(
                    calls.load(Ordering::SeqCst),
                    usize::from(fault == "duplicate"),
                    "{fault}"
                );
                let frames = output
                    .split(|&byte| byte == b'\n')
                    .filter(|line| !line.is_empty())
                    .map(|line| serde_json::from_slice::<Frame>(line).unwrap())
                    .collect::<Vec<_>>();
                assert_eq!(
                    frames
                        .iter()
                        .filter(|frame| matches!(frame.event, StreamEvent::Terminal(_)))
                        .count(),
                    1,
                    "{fault}"
                );
                assert!(
                    matches!(&frames.last().unwrap().event, StreamEvent::Terminal(terminal) if terminal.status == StreamTerminalStatus::Failed)
                );
            }
        });
    }

    #[test]
    fn cancellation_or_daemon_loss_during_client_expansion_drops_generator_and_owns_one_terminal() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::task::{Context, Poll, Waker};

        struct Released(Arc<AtomicBool>);
        impl Drop for Released {
            fn drop(&mut self) {
                self.0.store(true, Ordering::SeqCst);
            }
        }
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            for cancel in [true, false] {
                let mut request = request();
                request.search.expand = true;
                let (mut peer, mut server) = UnixStream::pair().unwrap();
                peer.set_nonblocking(true).unwrap();
                let mut wire = frames_bytes(&[started(&request), initial(&request)]);
                wire.extend(ready(&request));
                server.write_all(&wire).unwrap();
                let released = Arc::new(AtomicBool::new(false));
                let owned = Released(Arc::clone(&released));
                let mut state = ReceiveState::default();
                let mut output = Vec::new();
                let mut operation = Box::pin(receive_with_query_expansion(
                    &cx,
                    &mut peer,
                    &request,
                    Instant::now(),
                    Duration::from_secs(1),
                    OutputFormat::Jsonl,
                    &mut state,
                    &mut output,
                    async move {
                        let _owned = owned;
                        std::future::pending().await
                    },
                ));
                let mut task = Context::from_waker(Waker::noop());
                assert!(operation.as_mut().poll(&mut task).is_pending());
                if !cancel {
                    drop(server);
                }
                cx.set_cancel_requested(cancel);
                let Poll::Ready(result) = operation.as_mut().poll(&mut task) else {
                    panic!("cancellation or peer loss must release the expansion immediately"); // ubs:ignore — cfg(test) failure.
                };
                drop(operation);
                cx.set_cancel_requested(false);
                assert!(released.load(Ordering::SeqCst));
                if cancel {
                    assert!(matches!(&result, Err(SearchError::Cancelled { .. })));
                } else {
                    assert!(
                        matches!(&result, Err(SearchError::Io(error)) if error.kind() == ErrorKind::BrokenPipe)
                    );
                }
                let error = finish_receive(
                    &mut state,
                    &request,
                    OutputFormat::Jsonl,
                    &mut output,
                    result,
                )
                .unwrap_err();
                assert!(FsfsRuntime::forwarded_search_error_was_emitted(&error));
                let frames = output
                    .split(|&byte| byte == b'\n')
                    .filter(|line| !line.is_empty())
                    .map(|line| serde_json::from_slice::<Frame>(line).unwrap())
                    .collect::<Vec<_>>();
                assert_eq!(frames.len(), 3);
                let expected = if cancel {
                    StreamTerminalStatus::Cancelled
                } else {
                    StreamTerminalStatus::Failed
                };
                assert!(
                    matches!(&frames[2].event, StreamEvent::Terminal(terminal) if terminal.status == expected)
                );
                retained_search_checkpoint(&cx).unwrap();
            }
        });
    }

    async fn read(
        cx: &Cx,
        request: &ForwardedSearch,
        bytes: &[u8],
        format: OutputFormat,
    ) -> (Vec<u8>, SearchResult<()>) {
        let (mut peer, mut server) = UnixStream::pair().unwrap();
        peer.set_nonblocking(true).unwrap();
        server.write_all(bytes).unwrap();
        server.shutdown(Shutdown::Write).unwrap();
        let mut state = ReceiveState::default();
        let mut output = Vec::new();
        let result = receive(
            cx,
            &mut peer,
            request,
            Instant::now(),
            Duration::from_secs(1),
            format,
            &mut state,
            &mut output,
        )
        .await;
        let result = finish_receive(&mut state, request, format, &mut output, result);
        (output, result)
    }

    #[test]
    fn streaming_request_is_versioned_nested_and_preserves_filter_and_explain() {
        let mut request = request();
        request.search.filter = Some("path:src".into());
        request.search.explain = true;
        request.search.quality_only = true;
        let wrapper = StreamRequest {
            fsfs_complete_cli_stream: VERSION,
            request,
        };
        let bytes = serde_json::to_vec(&wrapper).unwrap();
        let value: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert!(value.get("query").is_none());
        assert!(is_streamed(&bytes));
        let parsed = parse_request(&bytes).unwrap();
        assert!(parsed.request.search.explain);
        assert!(parsed.request.search.quality_only);
        assert_eq!(parsed.request.search.filter, wrapper.request.search.filter);
        // Every other version is refused at both levels, the immediately
        // preceding one included: `VERSION`'s history lists what each changed.
        for version in (1..VERSION).chain([VERSION + 1]) {
            let mut stale = value.clone();
            stale["fsfs_complete_cli_stream"] = serde_json::json!(version);
            assert!(parse_request(&serde_json::to_vec(&stale).unwrap()).is_err());
            let mut stale = value.clone();
            stale["request"]["fsfs_complete_cli"] = serde_json::json!(version);
            assert!(parse_request(&serde_json::to_vec(&stale).unwrap()).is_err());
        }
        let raw = String::from_utf8(bytes).unwrap();
        for field in [",\"explain\":false}", ",\"query\":\"legacy bypass\"}"] {
            assert!(parse_request(format!("{}{field}", &raw[..raw.len() - 1]).as_bytes()).is_err());
        }
    }

    fn check_forwarded_score_bounds(request: &ForwardedSearch, json: &str) {
        let mut state = ReceiveState::default();
        for line in json.lines() {
            let mut frame: Frame = serde_json::from_str(line).unwrap();
            if let Some(mut score) = frame.rerank {
                let mut outside = frame.clone();
                score.original_rank = 4;
                outside.rerank = Some(score);
                assert!(state.accept(outside, request).is_err());
                let mut wrong_rank = frame.clone();
                let StreamEvent::Result(result) = &mut wrong_rank.event else {
                    panic!("a score belongs to a result");
                };
                result.rank = 2;
                assert!(state.accept(wrong_rank, request).is_err());

                // Even a formerly valid score cannot cross into a new phase.
                let mut next_phase = initial(request);
                next_phase.seq = frame.seq;
                state.accept(next_phase, request).unwrap();
                frame.seq += 1;
                assert!(state.accept(frame, request).is_err());
                return;
            }
            state.accept(frame, request).unwrap();
        }
        panic!("expected a scored result");
    }

    #[test]
    fn forwarded_stream_keeps_only_matching_rerank_scores_in_jsonl_and_toon() {
        use crate::output_schema::{RerankHitScore, RerankStagePayload, RerankStageStatus};
        use crate::stream_protocol::{StreamRerankScore, decode_stream_frame_toon};

        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let mut request = request();
            request.search.policy.rerank = true;
            let runtime = FsfsRuntime::new(FsfsConfig::default()).with_cli_input(crate::CliInput {
                command: CliCommand::Search,
                format: OutputFormat::Jsonl,
                stream: true,
                ..crate::CliInput::default()
            });
            let hit = SearchHitPayload {
                rank: 1,
                path: "visible.md".to_owned(),
                line: None,
                score: 0.125,
                snippet: None,
                lexical_rank: Some(2),
                semantic_rank: None,
                hash_rank: None,
                in_both_sources: false,
            };
            let mut page = SearchPayload::new("query", SearchOutputPhase::Refined, 3, vec![hit]);
            let mut stage = RerankStagePayload::skipped("query.stage.rerank.applied", 3);
            stage.status = RerankStageStatus::Applied;
            stage.model = Some("cross-encoder".to_owned());
            stage.reranked_hits = 2;
            stage.scores = vec![
                RerankHitScore {
                    rank: 1,
                    path: "visible.md".to_owned(),
                    score: 0.75,
                    original_rank: 3,
                    logit: Some(1.25),
                },
                RerankHitScore {
                    rank: 2,
                    path: "off-page.md".to_owned(),
                    score: 0.25,
                    original_rank: 1,
                    logit: Some(-1.25),
                },
            ];
            for matched in [true, false] {
                let mut staged = stage.clone();
                if !matched {
                    staged.scores[0].rank = 2;
                }
                page.rerank = Some(staged);
                let mut wire = frames_bytes(&[started(&request)]);
                let mut seq = 1;
                runtime
                    .emit_search_stream_payload(&page, &request.request_id, &mut seq, &mut wire)
                    .unwrap();
                wire.extend(frames_bytes(&[Frame {
                    seq,
                    ..completed(&request)
                }]));
                let (jsonl, status) = read(&cx, &request, &wire, OutputFormat::Jsonl).await;
                status.unwrap();
                assert_eq!(jsonl, wire);
                let json = String::from_utf8(jsonl).unwrap();
                assert!(!json.contains("off-page.md") && !json.contains("logit"));
                assert_eq!(json.contains("\"rerank\":{"), matched);
                if matched {
                    check_forwarded_score_bounds(&request, &json);
                    request.search.policy.rerank = false;
                    let (output, status) = read(&cx, &request, &wire, OutputFormat::Jsonl).await;
                    assert!(status.is_err());
                    assert!(!String::from_utf8(output).unwrap().contains("visible.md"));
                    request.search.policy.rerank = true;
                }
                let (toon, status) = read(&cx, &request, &wire, OutputFormat::Toon).await;
                status.unwrap();
                let text = String::from_utf8(toon).unwrap();
                let results = text
                    .split('\u{001e}')
                    .filter(|record| !record.trim().is_empty())
                    .map(|record| {
                        decode_stream_frame_toon::<SearchHitPayload>(record.trim()).unwrap()
                    })
                    .filter_map(|frame| match frame.event {
                        StreamEvent::Result(result) => Some((result.item, frame.rerank)),
                        _ => None,
                    })
                    .collect::<Vec<_>>();
                let evidence = matched.then_some(StreamRerankScore {
                    score: 0.75,
                    original_rank: 3,
                });
                assert_eq!(results, vec![(page.hits[0].clone(), evidence)]);
            }
        });
    }

    #[test]
    fn degraded_success_stream_preserves_recovery_in_jsonl_and_toon() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let request = request();
            let runtime = FsfsRuntime::new(FsfsConfig::default());
            let reason = frankensearch_core::config::ZeroSignalReason::NoUsableVectors;
            let plan = crate::degradation_advisor::recovery_plan_for_zero_signal(
                reason,
                FsfsRuntime::runtime_recovery_request(
                    crate::runtime::SearchExecutionMode::FastOnly,
                    false,
                ),
                &runtime.runtime_recovery_policy(),
                0,
            )
            .unwrap();
            let mut degraded = initial(&request);
            let StreamEvent::Progress(progress) = &mut degraded.event else {
                panic!("expected initial progress");
            };
            progress.recovery_plans.insert(
                format!("retrieve.fast.{}", reason.reason_code()),
                serde_json::to_value(plan).unwrap(),
            );
            progress
                .zero_signal
                .insert("fast".to_owned(), [reason.reason_code().to_owned()].into());
            let expected = progress.recovery_plans.clone();
            let bytes = frames_bytes(&[
                started(&request),
                degraded,
                Frame {
                    seq: 2,
                    ..completed(&request)
                },
            ]);
            let (json, result) = read(&cx, &request, &bytes, OutputFormat::Jsonl).await;
            result.unwrap();
            assert_eq!(json, bytes);
            let (toon, result) = read(&cx, &request, &bytes, OutputFormat::Toon).await;
            result.unwrap();
            let toon = String::from_utf8(toon).unwrap();
            let frames = toon
                .split('\u{001e}')
                .filter(|record| !record.trim().is_empty())
                .map(|record| {
                    crate::stream_protocol::decode_stream_frame_toon::<SearchHitPayload>(
                        record.trim(),
                    )
                    .unwrap()
                })
                .collect::<Vec<_>>();
            assert_eq!(frames.len(), 3);
            let StreamEvent::Progress(progress) = &frames[1].event else {
                panic!("expected forwarded progress");
            };
            assert_eq!(progress.recovery_plans, expected);
            assert_eq!(
                progress.zero_signal["fast"],
                std::collections::BTreeSet::from([
                    "zerosignal.availability.no_usable_vectors".to_owned()
                ])
            );
            assert!(matches!(
                &frames[2].event,
                StreamEvent::Terminal(terminal) if terminal.status == StreamTerminalStatus::Completed
            ));
        });
    }

    fn queued_large_stream(request: &ForwardedSearch) -> (UnixStream, Vec<u8>) {
        use crate::stream_protocol::StreamResultEvent;

        let mut frames = vec![started(request), initial(request)];
        for rank in 1..=request.search.limit {
            frames.push(Frame::new(
                &request.request_id,
                u64::try_from(frames.len()).unwrap(),
                "2026-09-21T00:00:00Z",
                "search",
                StreamEvent::Result(StreamResultEvent {
                    rank: u64::try_from(rank).unwrap(),
                    item: SearchHitPayload {
                        rank,
                        path: format!("src/document-{rank}.rs"),
                        line: Some(1),
                        score: 0.5,
                        snippet: Some("a matching source line with useful context ".repeat(24)),
                        lexical_rank: Some(rank),
                        semantic_rank: None,
                        hash_rank: None,
                        in_both_sources: false,
                    },
                }),
            ));
        }
        frames.push(Frame {
            seq: u64::try_from(frames.len()).unwrap(),
            ..completed(request)
        });
        let wire = frames_bytes(&frames);
        assert!(wire.len() > MAX_RECEIVE_TURN_BYTES);
        let (peer, mut server) = UnixStream::pair().unwrap();
        // Queue the complete reply and EOF before the first client poll. A
        // missing cooperative budget then deterministically returns Ready,
        // rather than accidentally yielding on a concurrent writer's timing.
        rustix::net::sockopt::set_socket_send_buffer_size(&server, wire.len() * 2).unwrap();
        rustix::net::sockopt::set_socket_recv_buffer_size(&peer, wire.len() * 2).unwrap();
        peer.set_nonblocking(true).unwrap();
        server.set_nonblocking(true).unwrap();
        server.write_all(&wire).unwrap();
        server.shutdown(Shutdown::Write).unwrap();
        (peer, wire)
    }

    #[test]
    fn continuously_readable_stream_yields_and_preserves_records_in_both_formats() {
        use std::task::{Context, Waker};

        asupersync::test_utils::run_test_with_cx(|cx| async move {
            for format in [OutputFormat::Jsonl, OutputFormat::Toon] {
                let mut request = request();
                request.search.limit = 96;
                let (mut peer, wire) = queued_large_stream(&request);
                let mut state = ReceiveState::default();
                let mut output = Vec::new();
                let mut operation = Box::pin(receive(
                    &cx,
                    &mut peer,
                    &request,
                    Instant::now(),
                    Duration::from_secs(5),
                    format,
                    &mut state,
                    &mut output,
                ));
                {
                    let mut task = Context::from_waker(Waker::noop());
                    assert!(
                        operation.as_mut().poll(&mut task).is_pending(),
                        "a ready large response must give the owning runtime another turn"
                    );
                }
                let result = operation.await;
                finish_receive(&mut state, &request, format, &mut output, result).unwrap();
                if format == OutputFormat::Jsonl {
                    // Includes records straddling both socket chunks and the
                    // cooperative turn: no omission, replay or partial JSON.
                    assert_eq!(output, wire);
                } else {
                    let output = String::from_utf8(output).unwrap();
                    assert_eq!(output.matches('\u{001e}').count(), request.search.limit + 3);
                    assert!(output.contains("document-96.rs"));
                }
            }
        });
    }

    #[test]
    fn large_ready_stream_observes_cancellation_before_draining_the_remaining_reply() {
        use std::task::{Context, Poll, Waker};

        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let mut request = request();
            request.search.limit = 96;
            let (mut peer, _wire) = queued_large_stream(&request);
            let mut state = ReceiveState::default();
            let mut output = Vec::new();
            let mut operation = Box::pin(receive(
                &cx,
                &mut peer,
                &request,
                Instant::now(),
                Duration::from_secs(5),
                OutputFormat::Jsonl,
                &mut state,
                &mut output,
            ));
            let mut task = Context::from_waker(Waker::noop());
            assert!(operation.as_mut().poll(&mut task).is_pending());
            // This is the turn an owner task needs in order to cancel a
            // response whose peer never becomes WouldBlock before EOF.
            cx.set_cancel_requested(true);
            let Poll::Ready(result) = operation.as_mut().poll(&mut task) else {
                panic!("cancelled ready stream must stop on its next owned poll"); // ubs:ignore — cfg(test) failure.
            };
            drop(operation);
            cx.set_cancel_requested(false);
            assert!(matches!(&result, Err(SearchError::Cancelled { .. })));
            let error = finish_receive(
                &mut state,
                &request,
                OutputFormat::Jsonl,
                &mut output,
                result,
            )
            .unwrap_err();
            assert!(FsfsRuntime::forwarded_search_error_was_emitted(&error));
            let frames = output
                .split(|&byte| byte == b'\n')
                .filter(|line| !line.is_empty())
                .map(|line| serde_json::from_slice::<Frame>(line).unwrap())
                .collect::<Vec<_>>();
            assert!(frames.len() < request.search.limit + 3);
            assert_eq!(
                frames
                    .iter()
                    .filter(|frame| matches!(frame.event, StreamEvent::Terminal(_)))
                    .count(),
                1
            );
            assert!(matches!(&frames.last().unwrap().event,
                StreamEvent::Terminal(terminal) if terminal.status == StreamTerminalStatus::Cancelled));
            retained_search_checkpoint(&cx).unwrap();
        });
    }

    #[test]
    fn frame_identity_sequence_and_started_are_checked_before_delivery() {
        let request = request();
        for frame in [
            Frame {
                stream_id: "wrong request".into(),
                ..started(&request)
            },
            Frame {
                seq: u64::MAX,
                ..started(&request)
            },
            Frame {
                v: 99,
                ..started(&request)
            },
            Frame {
                ts: String::new(),
                ..started(&request)
            },
            Frame {
                seq: 0,
                ..completed(&request)
            },
        ] {
            assert!(ReceiveState::default().accept(frame, &request).is_err());
        }
        let mut state = ReceiveState::default();
        state.accept(started(&request), &request).unwrap();
        assert!(
            state
                .accept(
                    Frame {
                        seq: 2,
                        ..completed(&request)
                    },
                    &request
                )
                .is_err()
        );
        let duplicate = Frame {
            seq: 1,
            ..started(&request)
        };
        assert!(state.accept(duplicate, &request).is_err());
        let mut offset = ReceiveState::default();
        offset
            .accept(
                Frame {
                    seq: 7,
                    ..started(&request)
                },
                &request,
            )
            .unwrap();
        assert!(
            offset
                .accept(
                    Frame {
                        seq: 8,
                        ..completed(&request)
                    },
                    &request
                )
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn terminal_validation_keeps_the_public_protocol_retry_contract() {
        use crate::stream_protocol::StreamRetryDirective;

        let request = request();
        let mut invalid = completed(&request);
        let StreamEvent::Terminal(terminal) = &mut invalid.event else {
            unreachable!("completed fixture is a terminal"); // ubs:ignore — cfg(test) fixture.
        };
        terminal.retry = StreamRetryDirective::RetryAfterMs {
            delay_ms: 1,
            next_attempt: 1,
            max_attempts: 1,
        };
        let mut state = ReceiveState::default();
        state.accept(started(&request), &request).unwrap();
        assert!(state.accept(invalid, &request).is_err());
        // Refusal leaves the expected terminal sequence available, and the
        // identical terminal without invalid retry guidance is still accepted.
        assert!(
            state
                .accept(completed(&request), &request)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn eof_without_terminal_replaces_truncation_with_one_failed_terminal() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let request = request();
            let mut bytes = frames_bytes(&[started(&request)]);
            bytes.extend_from_slice(b"{partial");
            let (output, result) = read(&cx, &request, &bytes, OutputFormat::Jsonl).await;
            let error = result.unwrap_err();
            assert!(reported_error(&error).is_some());
            assert!(FsfsRuntime::forwarded_search_error_was_emitted(&error));
            let frames: Vec<Frame> = output
                .split(|byte| *byte == b'\n')
                .filter(|line| !line.is_empty())
                .map(|line| serde_json::from_slice(line).unwrap())
                .collect();
            assert_eq!(frames.len(), 2);
            assert_eq!(frames[1].seq, 1);
            assert!(matches!(&frames[1].event, StreamEvent::Terminal(terminal)
                if terminal.status == StreamTerminalStatus::Failed));
        });
    }

    #[test]
    fn terminal_success_is_not_exposed_when_the_peer_appends_another_frame() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let request = request();
            let extra = Frame {
                seq: 2,
                ..started(&request)
            };
            let bytes = frames_bytes(&[started(&request), completed(&request), extra]);
            let (output, result) = read(&cx, &request, &bytes, OutputFormat::Jsonl).await;
            assert!(result.is_err());
            let frames: Vec<Frame> = output
                .split(|byte| *byte == b'\n')
                .filter(|line| !line.is_empty())
                .map(|line| serde_json::from_slice(line).unwrap())
                .collect();
            assert_eq!(frames.len(), 2);
            assert!(matches!(&frames[1].event, StreamEvent::Terminal(terminal)
                if terminal.status == StreamTerminalStatus::Failed));
        });
    }

    #[test]
    fn remote_failed_terminal_retains_its_exit_status_without_a_second_envelope() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let request = request();
            let original = complete_cli_error("test_remote", "original stream failure");
            let terminal = Frame::new(
                &request.request_id,
                1,
                "2026-09-21T00:00:00Z",
                "search",
                StreamEvent::Terminal(terminal_event_from_error(&original, 0, 0)),
            );
            let bytes = frames_bytes(&[started(&request), terminal]);
            let (output, result) = read(&cx, &request, &bytes, OutputFormat::Jsonl).await;
            let error = result.unwrap_err();
            assert_eq!(output, bytes);
            assert_eq!(
                FsfsRuntime::forwarded_search_error(&error)
                    .unwrap()
                    .exit_code,
                output_error_from(&original).exit_code
            );
        });
    }

    #[test]
    fn record_bound_is_enforced_before_growing_the_partial_buffer() {
        let mut bytes = vec![b'x'; FSFS_DAEMON_RESPONSE_MAX_BYTES - 1];
        append_record(&mut bytes, b"\n").unwrap();
        assert_eq!(bytes.len(), FSFS_DAEMON_RESPONSE_MAX_BYTES);
        assert!(append_record(&mut bytes, b"x").is_err());
        assert_eq!(bytes.len(), FSFS_DAEMON_RESPONSE_MAX_BYTES);
    }

    #[test]
    fn cancellation_and_expired_deadline_emit_nothing_before_started() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let request = request();
            let (mut peer, _server) = UnixStream::pair().unwrap();
            peer.set_nonblocking(true).unwrap();
            let mut state = ReceiveState::default();
            let mut output = Vec::new();
            cx.set_cancel_requested(true);
            let result = receive(
                &cx,
                &mut peer,
                &request,
                Instant::now(),
                Duration::from_secs(1),
                OutputFormat::Jsonl,
                &mut state,
                &mut output,
            )
            .await;
            assert!(matches!(result, Err(SearchError::Cancelled { .. })));
            cx.set_cancel_requested(false);
            let result = receive(
                &cx,
                &mut peer,
                &request,
                Instant::now(),
                Duration::ZERO,
                OutputFormat::Jsonl,
                &mut state,
                &mut output,
            )
            .await;
            assert!(
                matches!(result, Err(SearchError::Io(error)) if error.kind() == ErrorKind::TimedOut)
            );
            assert!(output.is_empty());
        });
    }

    #[test]
    fn cancellation_after_started_emits_one_cancelled_terminal() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let request = request();
            let mut state = ReceiveState::default();
            let mut output = Vec::new();
            let first = state.accept(started(&request), &request).unwrap().unwrap();
            state.emit(first, OutputFormat::Jsonl, &mut output).unwrap();
            let (mut peer, _server) = UnixStream::pair().unwrap();
            peer.set_nonblocking(true).unwrap();
            cx.set_cancel_requested(true);
            let result = receive(
                &cx,
                &mut peer,
                &request,
                Instant::now(),
                Duration::from_secs(1),
                OutputFormat::Jsonl,
                &mut state,
                &mut output,
            )
            .await;
            let error = finish_receive(
                &mut state,
                &request,
                OutputFormat::Jsonl,
                &mut output,
                result,
            )
            .unwrap_err();
            cx.set_cancel_requested(false);
            let frames: Vec<Frame> = output
                .split(|byte| *byte == b'\n')
                .filter(|line| !line.is_empty())
                .map(|line| serde_json::from_slice(line).unwrap())
                .collect();
            assert_eq!(frames.len(), 2);
            assert_eq!(frames[1].seq, 1);
            assert!(matches!(&frames[1].event, StreamEvent::Terminal(terminal)
                if terminal.status == StreamTerminalStatus::Cancelled));
            assert!(FsfsRuntime::forwarded_search_error_was_emitted(&error));
        });
    }

    #[test]
    fn cli_stream_dispatch_reaches_a_socket_without_opening_local_models_or_indexes() {
        use crate::CliInput;
        use std::io::BufRead;
        use std::os::unix::net::UnixListener;

        asupersync::test_utils::run_test_with_cx(|cx| async move {
            // TMPDIR can exceed sun_path before a socket name is appended.
            let directory = tempfile::tempdir_in("/tmp").unwrap();
            let root = std::fs::canonicalize(directory.path()).unwrap();
            let socket = root.join("forward.sock");
            let listener = UnixListener::bind(&socket).unwrap();
            listener.set_nonblocking(true).unwrap();
            let runtime = FsfsRuntime::new(FsfsConfig::default()).with_cli_input(CliInput {
                command: CliCommand::Search,
                query: Some("query".into()),
                daemon: true,
                daemon_socket: Some(socket),
                index_dir: Some(root.clone()),
                stream: true,
                format: OutputFormat::Toon,
                filter: Some("path:src".into()),
                ..CliInput::default()
            });
            let server = std::thread::spawn(move || {
                let deadline = Instant::now();
                let mut peer = loop {
                    match listener.accept() {
                        Ok((peer, _)) => break peer,
                        Err(error) if error.kind() == ErrorKind::WouldBlock => {
                            assert!(deadline.elapsed() < Duration::from_secs(3));
                            std::thread::sleep(Duration::from_millis(1));
                        }
                        Err(error) => panic!("accept failed: {error}"), // ubs:ignore — cfg(test) failure.
                    }
                };
                peer.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
                peer.set_write_timeout(Some(Duration::from_secs(3)))
                    .unwrap();
                let mut bytes = Vec::new();
                std::io::BufReader::new(&mut peer)
                    .take(FSFS_DAEMON_REQUEST_MAX_BYTES as u64 + 1)
                    .read_until(b'\n', &mut bytes)
                    .unwrap();
                assert!(bytes.len() <= FSFS_DAEMON_REQUEST_MAX_BYTES);
                let request = parse_request(&bytes).unwrap();
                assert_eq!(request.request.search.filter.as_deref(), Some("path:src"));
                peer.write_all(&frames_bytes(&[
                    started(&request.request),
                    completed(&request.request),
                ]))
                .unwrap();
            });
            // Deliberately no generation or model artifacts exist. A routing
            // regression into direct retrieval cannot satisfy this request.
            let mut output = Vec::new();
            let result = Box::pin(runtime.run_complete_generation_search_with_writer(
                &cx,
                &root,
                &mut output,
            ))
            .await;
            server.join().unwrap();
            result.unwrap();
            let output = String::from_utf8(output).unwrap();
            assert_eq!(output.matches('\u{001e}').count(), 2);
            assert!(!root.join("generations").exists());
        });
    }

    #[test]
    fn expanded_cli_uses_the_named_daemon_and_preserves_its_preadmission_refusal() {
        use crate::CliInput;
        use std::io::BufRead;
        use std::os::unix::net::UnixListener;

        asupersync::test_utils::run_test_with_cx(|cx| async move {
            for stream in [false, true] {
                // Keep the real AF_UNIX fixture independent of a deep TMPDIR.
                let directory = tempfile::tempdir_in("/tmp").unwrap();
                let root = std::fs::canonicalize(directory.path()).unwrap();
                let socket = root.join("expand.sock");
                let listener = UnixListener::bind(&socket).unwrap();
                listener.set_nonblocking(true).unwrap();
                let runtime = FsfsRuntime::new(FsfsConfig::default()).with_cli_input(CliInput {
                    command: CliCommand::Search,
                    query: Some("query".to_owned()),
                    daemon: true,
                    daemon_socket: Some(socket),
                    index_dir: Some(root.clone()),
                    expand: true,
                    stream,
                    format: if stream {
                        OutputFormat::Toon
                    } else {
                        OutputFormat::Json
                    },
                    ..CliInput::default()
                });
                let server = std::thread::spawn(move || {
                    let started = Instant::now();
                    let mut peer = loop {
                        match listener.accept() {
                            Ok((peer, _)) => break peer,
                            Err(error) if error.kind() == ErrorKind::WouldBlock => {
                                assert!(started.elapsed() < Duration::from_secs(3));
                                std::thread::sleep(Duration::from_millis(1));
                            }
                            Err(error) => panic!("accept: {error}"), // ubs:ignore — cfg(test) failure.
                        }
                    };
                    peer.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
                    peer.set_write_timeout(Some(Duration::from_secs(3)))
                        .unwrap();
                    let mut bytes = Vec::new();
                    std::io::BufReader::new(&mut peer)
                        .take(FSFS_DAEMON_REQUEST_MAX_BYTES as u64 + 1)
                        .read_until(b'\n', &mut bytes)
                        .unwrap();
                    let request = if stream {
                        parse_request(&bytes).unwrap().request
                    } else {
                        decode_request(&bytes).unwrap()
                    };
                    assert!(request.search.expand, "the request must preserve --expand");
                    let refusal =
                        complete_cli_error("expansion_frontdoor", "fixture admission refusal");
                    let reply = Reply {
                        fsfs_complete_cli: VERSION,
                        request_id: request.request_id,
                        query: request.search.query,
                        result: error_envelope(&refusal),
                    };
                    peer.write_all(&encode_response(&reply).unwrap()).unwrap();
                });
                let mut output = Vec::new();
                let result = Box::pin(runtime.run_complete_generation_search_with_writer(
                    &cx,
                    &root,
                    &mut output,
                ))
                .await;
                server.join().unwrap();
                let error = result.unwrap_err();
                assert_eq!(
                    FsfsRuntime::forwarded_search_error(&error)
                        .unwrap()
                        .field
                        .as_deref(),
                    Some("complete_generation.expansion_frontdoor")
                );
                assert!(output.is_empty());
                assert!(
                    !root.join("generations").exists(),
                    "no direct client retrieval before or after refusal"
                );
            }
        });
    }

    #[test]
    fn toon_started_encoding_refusal_leaves_output_unowned() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let mut request = request();
            request.search.query.push('\u{001e}');
            let bytes = frames_bytes(&[started(&request), completed(&request)]);
            for format in [OutputFormat::Jsonl, OutputFormat::Toon] {
                let (output, result) = read(&cx, &request, &bytes, format).await;
                if format == OutputFormat::Jsonl {
                    assert!(result.is_ok());
                    assert_eq!(output, bytes, "JSONL preserves the complete query");
                } else {
                    let error = result.unwrap_err();
                    assert!(output.is_empty(), "no partial TOON prefix");
                    assert!(
                        matches!(&error, SearchError::InvalidConfig { field, value, .. }
                        if field == "stream.toon_payload" && value == "record_separator")
                    );
                    assert!(reported_error(&error).is_none());
                    assert!(!FsfsRuntime::forwarded_search_error_was_emitted(&error));
                }
            }
        });
    }

    #[test]
    fn toon_encoding_refusal_after_started_keeps_terminal_sequence_contiguous() {
        use crate::stream_protocol::{
            StreamFailureCategory, StreamRetryDirective, decode_stream_frame_toon,
        };

        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let request = request();
            for base in [0_u64, 47] {
                let mut first = started(&request);
                first.seq = base;
                let mut rejected = initial(&request);
                rejected.seq = base + 1;
                let StreamEvent::Progress(progress) = &mut rejected.event else {
                    panic!("progress fixture");
                };
                progress.message = "left\u{001e}right".to_owned();
                let mut last = completed(&request);
                last.seq = base + 2;
                let bytes = frames_bytes(&[first, rejected, last]);
                for format in [OutputFormat::Jsonl, OutputFormat::Toon] {
                    let (output, result) = read(&cx, &request, &bytes, format).await;
                    if format == OutputFormat::Jsonl {
                        assert!(result.is_ok());
                        assert_eq!(output, bytes, "JSONL preserves the entire payload");
                        continue;
                    }
                    let error = result.unwrap_err();
                    let public = reported_error(&error).expect("failure terminal was emitted");
                    assert_eq!(public.code, "invalid_config");
                    assert_eq!(public.field.as_deref(), Some("stream.toon_payload"));
                    let output = String::from_utf8(output).unwrap();
                    let frames: Vec<Frame> = output
                        .split(crate::stream_protocol::TOON_STREAM_RECORD_SEPARATOR)
                        .filter(|record| !record.trim().is_empty())
                        .map(|record| decode_stream_frame_toon(record).unwrap())
                        .collect();
                    assert_eq!(frames.len(), 2, "Started and exactly one terminal");
                    assert_eq!(frames[0].seq, base);
                    assert_eq!(frames[1].seq, base + 1, "rejected frame used no sequence");
                    let StreamEvent::Terminal(terminal) = &frames[1].event else {
                        panic!("failure terminal");
                    };
                    assert_eq!(terminal.status, StreamTerminalStatus::Failed);
                    assert_eq!(terminal.exit_code, 2);
                    assert_eq!(
                        terminal.failure_category,
                        Some(StreamFailureCategory::Config)
                    );
                    assert_eq!(terminal.retry, StreamRetryDirective::None);
                    assert_eq!(terminal.error.as_ref(), Some(public));
                }
            }
        });
    }

    #[test]
    fn stream_writer_preserves_interrupted_short_write_retries() {
        struct InterruptedOutput {
            bytes: Vec<u8>,
            interrupt_next: bool,
        }
        impl Write for InterruptedOutput {
            fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
                if bytes.is_empty() {
                    return Ok(0);
                }
                if self.interrupt_next {
                    self.interrupt_next = false;
                    return Err(io::Error::from(ErrorKind::Interrupted));
                }
                let written = bytes.len().min(3);
                self.bytes.extend_from_slice(&bytes[..written]);
                self.interrupt_next = true;
                Ok(written)
            }

            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }

        let mut output = InterruptedOutput {
            bytes: Vec::new(),
            interrupt_next: true,
        };
        {
            let mut writer = SearchStreamWriter {
                inner: &mut output,
                failed: false,
                wrote: false,
            };
            assert_eq!(
                writer.write(b"first frame").unwrap_err().kind(),
                ErrorKind::Interrupted
            );
            assert!(!writer.failed);
            assert!(!writer.wrote);
            writer.write_all(b"first frame").unwrap();
            writer.write_all(b"second frame").unwrap();
            writer.flush().unwrap();
            assert!(!writer.failed);
            assert!(writer.wrote);
        }
        assert_eq!(output.bytes, b"first framesecond frame");
    }

    #[test]
    fn broken_output_is_never_written_again_by_error_reporting() {
        struct BrokenOutput(usize);
        impl Write for BrokenOutput {
            fn write(&mut self, _bytes: &[u8]) -> io::Result<usize> {
                self.0 += 1;
                Err(io::Error::new(ErrorKind::BrokenPipe, "consumer gone"))
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        let request = request();
        let mut state = ReceiveState::default();
        let mut output = BrokenOutput(0);
        let error = state
            .emit(started(&request), OutputFormat::Jsonl, &mut output)
            .unwrap_err();
        let writes = output.0;
        let error = finish_receive(
            &mut state,
            &request,
            OutputFormat::Jsonl,
            &mut output,
            Err(error),
        )
        .unwrap_err();
        assert_eq!(output.0, writes);
        assert!(FsfsRuntime::forwarded_search_error_was_emitted(&error));
    }
}

#[cfg(all(test, not(feature = "embedded-models")))]
mod generation_tests {
    use super::*;
    use crate::config::DegradationOverrideMode;
    use crate::generation_store::{CompleteGenerationStore, GenerationPublication};
    use crate::{CliInput, FsfsConfig};
    use std::fs;

    #[test]
    fn forwarded_stream_mode_refusal_emits_one_typed_terminal_after_started() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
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
                command: CliCommand::Search,
                index_dir: Some(root.clone()),
                target_path: Some(source),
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
            let store = CompleteGenerationStore::open(&cx, &root).unwrap();
            let selected = store.active(&cx).unwrap();
            for mode in [
                DegradationOverrideMode::ForcePaused,
                DegradationOverrideMode::ForceMetadataOnly,
            ] {
                // Plain requests use the shared cache executor; --explain uses
                // the inline artifact executor. Both owe the same terminal.
                for explain in [false, true] {
                    let mut refused = runtime.clone();
                    refused.config.pressure.degradation_override = mode;
                    refused.config.search.explain = explain;
                    // Admit healthy resources first: a paused opener correctly
                    // refuses before a stream exists. This test exercises the
                    // request-time refusal on an already admitted session.
                    let mut session = runtime.open_live_retained_search(&cx, &root).await.unwrap();
                    session.reader.runtime.config.pressure.degradation_override = mode;
                    session.reader.runtime.config.search.explain = explain;
                    // Construct the wire request independently of the client's
                    // pre-transport guard so this still exercises server refusal.
                    let mut forwarded = make_request(&runtime, &root, "sharedtoken", 10).unwrap();
                    forwarded.search.configuration =
                        super::super::configuration_contract(refused.config()).unwrap();
                    forwarded.search.explain = explain;
                    let request = StreamRequest {
                        fsfs_complete_cli_stream: VERSION,
                        request: forwarded,
                    };
                    let (mut client, mut peer) = UnixStream::pair().unwrap();
                    peer.set_nonblocking(true).unwrap();
                    client.set_nonblocking(true).unwrap();
                    let mut cache = HashMap::new();
                    let failure = serve(
                        &cx,
                        &refused,
                        &mut session,
                        &mut peer,
                        &serde_json::to_vec(&request).unwrap(),
                        Duration::from_secs(5),
                        Some(&mut cache),
                    )
                    .await
                    .unwrap_err();
                    assert!(matches!(&failure, SearchError::InvalidConfig { field, .. }
                    if field == "pressure.degradation_override"));
                    drop(peer);
                    let expected = output_error_from(&failure);
                    let mut state = ReceiveState::default();
                    let mut output = Vec::new();
                    let result = receive(
                        &cx,
                        &mut client,
                        &request.request,
                        Instant::now(),
                        Duration::from_secs(5),
                        OutputFormat::Jsonl,
                        &mut state,
                        &mut output,
                    )
                    .await;
                    // Require the server's terminal, not a client-synthesized EOF
                    // error that could hide an unterminated Started-only stream.
                    let received = result.as_ref().expect("server must send a typed terminal");
                    assert_eq!(
                        serde_json::to_value(received.as_ref().unwrap()).unwrap(),
                        serde_json::to_value(&expected).unwrap()
                    );
                    let reported = finish_receive(
                        &mut state,
                        &request.request,
                        OutputFormat::Jsonl,
                        &mut output,
                        result,
                    )
                    .unwrap_err();
                    assert_eq!(
                        serde_json::to_value(
                            FsfsRuntime::forwarded_search_error(&reported).unwrap()
                        )
                        .unwrap(),
                        serde_json::to_value(&expected).unwrap()
                    );
                    let frames: Vec<Frame> = output
                        .split(|byte| *byte == b'\n')
                        .filter(|line| !line.is_empty())
                        .map(|line| serde_json::from_slice(line).unwrap())
                        .collect();
                    assert_eq!(
                        frames.len(),
                        2,
                        "a refused search emits no result frames: mode={mode:?}, explain={explain}"
                    );
                    assert!(matches!(frames[0].event, StreamEvent::Started(_)));
                    assert!(matches!(&frames[1].event, StreamEvent::Terminal(terminal)
                    if terminal.status == StreamTerminalStatus::Failed
                        && terminal.error.as_ref().is_some_and(|error|
                            error.field.as_deref() == Some("pressure.degradation_override"))));
                    for (sequence, frame) in frames.iter().enumerate() {
                        assert!(validate_stream_frame(frame).valid);
                        assert_eq!(frame.seq, u64::try_from(sequence).unwrap());
                        assert_eq!(frame.stream_id, request.request.request_id);
                    }
                    assert!(cache.is_empty());
                    assert!(
                        FsfsRuntime::load_complete_explain_session_at_root(&root)
                            .unwrap()
                            .is_none()
                    );
                    assert_eq!(store.active(&cx).unwrap(), selected);
                }
            }
        });
    }

    #[test]
    fn forwarded_stream_uses_real_retained_retrieval_and_keeps_the_bundle_intact() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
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
                command: CliCommand::Search,
                index_dir: Some(root.clone()),
                target_path: Some(source),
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
            let store = CompleteGenerationStore::open(&cx, &root).unwrap();
            let selected = store.active(&cx).unwrap();
            let mut session = runtime.open_live_retained_search(&cx, &root).await.unwrap();
            let mut requesting = runtime.clone();
            requesting.config.search.explain = true;
            let request = StreamRequest {
                fsfs_complete_cli_stream: VERSION,
                request: make_request(&requesting, &root, "sharedtoken", 10).unwrap(),
            };
            let buffered =
                super::super::execute(&cx, &runtime, &mut session, &request.request, None)
                    .await
                    .unwrap();
            let (mut client, mut peer) = UnixStream::pair().unwrap();
            peer.set_nonblocking(true).unwrap();
            client.set_nonblocking(true).unwrap();
            serve(
                &cx,
                &runtime,
                &mut session,
                &mut peer,
                &serde_json::to_vec(&request).unwrap(),
                Duration::from_secs(5),
                None,
            )
            .await
            .unwrap();
            drop(peer);
            let mut state = ReceiveState::default();
            let mut output = Vec::new();
            let result = receive(
                &cx,
                &mut client,
                &request.request,
                Instant::now(),
                Duration::from_secs(5),
                OutputFormat::Jsonl,
                &mut state,
                &mut output,
            )
            .await;
            finish_receive(
                &mut state,
                &request.request,
                OutputFormat::Jsonl,
                &mut output,
                result,
            )
            .unwrap();
            let frames: Vec<Frame> = output
                .split(|byte| *byte == b'\n')
                .filter(|line| !line.is_empty())
                .map(|line| serde_json::from_slice(line).unwrap())
                .collect();
            assert!(matches!(
                &frames.first().unwrap().event,
                StreamEvent::Started(_)
            ));
            assert_eq!(
                frames
                    .iter()
                    .filter(|frame| matches!(&frame.event, StreamEvent::Result(_)))
                    .count(),
                1
            );
            let explanations = frames
                .iter()
                .filter_map(|frame| match &frame.event {
                    StreamEvent::Explain(event) => Some((
                        event.explanation.ranking.doc_id.clone(),
                        event.explanation.ranking.clone(),
                    )),
                    _ => None,
                })
                .collect::<std::collections::BTreeMap<_, _>>();
            assert_eq!(explanations, buffered.explanations);
            assert_eq!(explanations.len(), 1);
            let last_result = frames
                .iter()
                .rposition(|frame| matches!(frame.event, StreamEvent::Result(_)))
                .unwrap();
            let first_explain = frames
                .iter()
                .position(|frame| matches!(frame.event, StreamEvent::Explain(_)))
                .unwrap();
            assert!(last_result < first_explain);
            assert!(
                matches!(&frames.last().unwrap().event, StreamEvent::Terminal(terminal)
                if terminal.status == StreamTerminalStatus::Completed)
            );
            assert_eq!(store.active(&cx).unwrap(), selected);
            let context = FsfsRuntime::load_complete_explain_session_at_root(&root)
                .unwrap()
                .unwrap();
            assert_eq!(context.query, "sharedtoken");
            assert_eq!(context.hits.len(), 1);
            assert_eq!(
                context.complete_generation.as_ref().unwrap().id,
                selected.as_ref().unwrap().id()
            );
            assert!(
                FsfsRuntime::load_complete_explain_session_at_root(
                    selected.as_ref().unwrap().path()
                )
                .unwrap()
                .is_none()
            );
        });
    }
}
