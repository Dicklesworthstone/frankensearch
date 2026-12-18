//! Streaming query protocol for fsfs agent CLI mode.
//!
//! This module defines machine-stable streaming frames emitted in `--stream`
//! mode for NDJSON and TOON outputs.

use std::collections::BTreeMap;
use std::io;

use frankensearch_core::{SearchError, SearchResult};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use crate::evidence::{ValidationResult, ValidationViolation};
use crate::explanation_payload::FsfsExplanationPayload;
use crate::output_schema::{
    OutputError, OutputErrorCode, OutputWarning, QualityTimeoutPayload, SemanticZeroSignals,
    exit_code_for, output_error_from,
};

const SUBSYSTEM: &str = "fsfs_stream_protocol";

/// Current stream protocol version.
pub const STREAM_PROTOCOL_VERSION: u32 = 1;

/// Stable stream schema identifier.
pub const STREAM_SCHEMA_VERSION: &str = "fsfs.stream.query.v1";

/// Record separator prefix for TOON stream frames (`0x1E`).
///
/// TOON payloads may span multiple lines, so stream transport prefixes each
/// frame with this byte to provide deterministic frame boundaries.
pub const TOON_STREAM_RECORD_SEPARATOR: char = '\u{001E}';
/// Byte form of [`TOON_STREAM_RECORD_SEPARATOR`].
pub const TOON_STREAM_RECORD_SEPARATOR_BYTE: u8 = 0x1E;

/// High-level event taxonomy for stream frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StreamEventKind {
    /// Stream initialization acknowledgement (always first, exactly once).
    Started,
    /// Index/query pipeline progress update.
    Progress,
    /// Ranked result payload.
    Result,
    /// Explainability payload for a selected result.
    Explain,
    /// Non-fatal warning payload.
    Warning,
    /// Terminal stream state with exit and retry semantics (always last, exactly once).
    Terminal,
}

/// Started event payload, emitted exactly once as the first stream frame.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct StreamStartedEvent {
    /// Unique stream identifier for correlation (ULID format).
    pub stream_id: String,
    /// The query being searched.
    pub query: String,
    /// Output format used for this stream.
    pub format: String,
    /// Published fast-tier embedder identity, when a readable FSVI exists.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vector_generation_id: Option<String>,
    /// True when that identity is a hash/fnv control artifact.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub vector_generation_is_hash: bool,
    /// True when a non-hash semantic producer was admitted before this frame.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub semantic_admitted: bool,
    /// Why the normal two-phase search is skipped, when known at stream start.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skip_reason: Option<String>,
}

impl StreamStartedEvent {
    /// Construct a started event with no published-generation annotation.
    #[must_use]
    pub fn new(
        stream_id: impl Into<String>,
        query: impl Into<String>,
        format: impl Into<String>,
    ) -> Self {
        Self {
            stream_id: stream_id.into(),
            query: query.into(),
            format: format.into(),
            ..Self::default()
        }
    }
}

/// Progress event payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StreamProgressEvent {
    /// Stable stage name (`retrieve.fast`, `retrieve.hash_control`, `retrieve.quality`, `rerank`, etc).
    pub stage: String,
    /// Completed unit count for the stage.
    pub completed_units: u64,
    /// Total unit count when known.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_units: Option<u64>,
    /// Stable reason code for this progress update.
    pub reason_code: String,
    /// Human-readable message.
    pub message: String,
    /// Canonical lane-scoped recovery advice attached to the search phase.
    /// Forwarders preserve this diagnostic JSON without granting it execution
    /// authority or replacing aggregate coverage. Ordinary progress omits it.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub recovery_plans: BTreeMap<String, serde_json::Value>,
    /// Stable reason codes for semantic tiers that returned no signal in this phase.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub zero_signal: SemanticZeroSignals,
}

/// Result event payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StreamResultEvent<T> {
    /// One-based rank in the emitted stream.
    pub rank: u64,
    /// Result payload.
    pub item: T,
}

/// Explain event payload.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StreamExplainEvent {
    /// Rich explanation payload.
    pub explanation: FsfsExplanationPayload,
}

/// Warning event payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StreamWarningEvent {
    /// Structured warning payload.
    pub warning: OutputWarning,
}

/// Final stream status.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StreamTerminalStatus {
    /// Stream completed successfully.
    Completed,
    /// Stream failed with a categorized error.
    Failed,
    /// Stream terminated due to cancellation/interrupt.
    Cancelled,
}

/// Stable failure categories for deterministic recovery handling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StreamFailureCategory {
    Config,
    Index,
    Model,
    Resource,
    Io,
    Internal,
}

/// Retry guidance attached to terminal frames.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "policy", rename_all = "snake_case")]
pub enum StreamRetryDirective {
    /// Do not retry.
    None,
    /// Retry is recommended after the specified backoff.
    RetryAfterMs {
        delay_ms: u64,
        next_attempt: u32,
        max_attempts: u32,
    },
    /// Retry budget is exhausted.
    RetryExhausted { exhausted_after: u32 },
}

/// Terminal event payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StreamTerminalEvent {
    /// Terminal state.
    pub status: StreamTerminalStatus,
    /// Deterministic process exit code mapping.
    pub exit_code: i32,
    /// Failure category for failed streams.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub failure_category: Option<StreamFailureCategory>,
    /// Structured failure payload for failed/cancelled streams.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<OutputError>,
    /// Retry guidance.
    pub retry: StreamRetryDirective,
}

/// Stream event payload union.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "event", content = "payload", rename_all = "snake_case")]
pub enum StreamEvent<T> {
    Started(StreamStartedEvent),
    Progress(StreamProgressEvent),
    Result(StreamResultEvent<T>),
    Explain(Box<StreamExplainEvent>),
    Warning(StreamWarningEvent),
    Terminal(StreamTerminalEvent),
}

impl<T> StreamEvent<T> {
    /// Event-kind discriminator.
    #[must_use]
    pub const fn kind(&self) -> StreamEventKind {
        match self {
            Self::Started(_) => StreamEventKind::Started,
            Self::Progress(_) => StreamEventKind::Progress,
            Self::Result(_) => StreamEventKind::Result,
            Self::Explain(_) => StreamEventKind::Explain,
            Self::Warning(_) => StreamEventKind::Warning,
            Self::Terminal(_) => StreamEventKind::Terminal,
        }
    }
}

/// Cross-encoder evidence for one displayed result. The retrieval score stays
/// on the item. No other candidate or raw logit crosses this boundary.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StreamRerankScore {
    /// Sigmoid-activated relevance in the inclusive range 0 to 1.
    pub score: f32,
    /// One-based rank before reranking, which can exceed the displayed limit.
    pub original_rank: usize,
}

/// Canonical stream frame.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StreamFrame<T> {
    /// Stream protocol version.
    pub v: u32,
    /// Stable schema identifier.
    pub schema_version: String,
    /// Stable stream identifier (ULID/UUID).
    pub stream_id: String,
    /// Monotonic sequence number for deterministic replay.
    pub seq: u64,
    /// RFC3339 UTC timestamp.
    pub ts: String,
    /// Command that emitted the frame (`search`).
    pub command: String,
    /// Retained native selection and candidate evidence for this progress frame.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub native_authority: Option<serde_json::Value>,
    /// Quality deadline observed by the phase reported in this progress frame.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quality_timeout: Option<QualityTimeoutPayload>,
    /// Present only on a result the cross-encoder actually scored.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rerank: Option<StreamRerankScore>,
    /// Event payload.
    #[serde(flatten)]
    pub event: StreamEvent<T>,
}

impl<T> StreamFrame<T> {
    /// Construct a stream frame.
    #[must_use]
    pub fn new(
        stream_id: impl Into<String>,
        seq: u64,
        ts: impl Into<String>,
        command: impl Into<String>,
        event: StreamEvent<T>,
    ) -> Self {
        Self {
            v: STREAM_PROTOCOL_VERSION,
            schema_version: STREAM_SCHEMA_VERSION.to_owned(),
            stream_id: stream_id.into(),
            seq,
            ts: ts.into(),
            command: command.into(),
            native_authority: None,
            quality_timeout: None,
            rerank: None,
            event,
        }
    }
}

/// Build a successful terminal payload.
#[must_use]
pub const fn terminal_event_completed() -> StreamTerminalEvent {
    StreamTerminalEvent {
        status: StreamTerminalStatus::Completed,
        exit_code: crate::adapters::cli::exit_code::OK,
        failure_category: None,
        error: None,
        retry: StreamRetryDirective::None,
    }
}

/// Build a terminal payload from a failure with deterministic retry guidance.
#[must_use]
pub fn terminal_event_from_error(
    err: &SearchError,
    attempt: u32,
    max_attempts: u32,
) -> StreamTerminalEvent {
    if matches!(err, SearchError::Cancelled { .. }) {
        return StreamTerminalEvent {
            status: StreamTerminalStatus::Cancelled,
            exit_code: crate::adapters::cli::exit_code::INTERRUPTED,
            failure_category: Some(StreamFailureCategory::Resource),
            error: Some(output_error_from(err)),
            retry: StreamRetryDirective::None,
        };
    }

    let retry = retry_directive(is_retryable_error(err), attempt, max_attempts);
    StreamTerminalEvent {
        status: StreamTerminalStatus::Failed,
        exit_code: exit_code_for(err),
        failure_category: Some(failure_category_for_error(err)),
        error: Some(output_error_from(err)),
        retry,
    }
}

/// Build a terminal payload from an already-public failure.
///
/// Preserve a validated daemon reply's diagnostic and exit code: a transport
/// wrapper must not replace them with its own failure class.
/// Unknown public codes have an internal category and no automatic retry.
#[must_use]
pub fn terminal_event_from_output_error(
    error: OutputError,
    attempt: u32,
    max_attempts: u32,
) -> StreamTerminalEvent {
    let (category, retryable) = match error.code.as_str() {
        OutputErrorCode::INVALID_CONFIG | OutputErrorCode::QUERY_PARSE_ERROR => {
            (StreamFailureCategory::Config, false)
        }
        OutputErrorCode::INDEX_CORRUPTED
        | OutputErrorCode::INDEX_VERSION_MISMATCH
        | OutputErrorCode::DIMENSION_MISMATCH
        | OutputErrorCode::INDEX_NOT_FOUND => (StreamFailureCategory::Index, false),
        OutputErrorCode::EMBEDDING_FAILED | OutputErrorCode::RERANK_FAILED => {
            (StreamFailureCategory::Model, true)
        }
        OutputErrorCode::EMBEDDER_UNAVAILABLE
        | OutputErrorCode::MODEL_NOT_FOUND
        | OutputErrorCode::MODEL_LOAD_FAILED
        | OutputErrorCode::UNVERIFIABLE_REMOTE_SPACE
        | OutputErrorCode::RERANKER_UNAVAILABLE => (StreamFailureCategory::Model, false),
        OutputErrorCode::SEARCH_TIMEOUT
        | OutputErrorCode::FEDERATED_INSUFFICIENT
        | OutputErrorCode::QUEUE_FULL => (StreamFailureCategory::Resource, true),
        OutputErrorCode::CANCELLED => (StreamFailureCategory::Resource, false),
        OutputErrorCode::IO_ERROR => (StreamFailureCategory::Io, true),
        OutputErrorCode::HASH_MISMATCH | OutputErrorCode::DURABILITY_DISABLED => {
            (StreamFailureCategory::Io, false)
        }
        OutputErrorCode::SUBSYSTEM_ERROR => (StreamFailureCategory::Internal, true),
        _ => (StreamFailureCategory::Internal, false),
    };
    StreamTerminalEvent {
        status: if error.code == OutputErrorCode::CANCELLED {
            StreamTerminalStatus::Cancelled
        } else {
            StreamTerminalStatus::Failed
        },
        exit_code: error.exit_code,
        failure_category: Some(category),
        error: Some(error),
        retry: retry_directive(retryable, attempt, max_attempts),
    }
}

/// Deterministic failure categorization.
#[must_use]
pub const fn failure_category_for_error(err: &SearchError) -> StreamFailureCategory {
    match err {
        SearchError::InvalidConfig { .. } | SearchError::QueryParseError { .. } => {
            StreamFailureCategory::Config
        }
        SearchError::IndexCorrupted { .. }
        | SearchError::IndexVersionMismatch { .. }
        | SearchError::DimensionMismatch { .. }
        | SearchError::IndexNotFound { .. }
        | SearchError::IndexCandidatesNotFound { .. } => StreamFailureCategory::Index,
        SearchError::EmbedderUnavailable { .. }
        | SearchError::EmbeddingFailed { .. }
        | SearchError::ModelNotFound { .. }
        | SearchError::ModelLoadFailed { .. }
        | SearchError::UnverifiableRemoteSpace { .. }
        | SearchError::RerankerUnavailable { .. }
        | SearchError::RerankFailed { .. } => StreamFailureCategory::Model,
        SearchError::SearchTimeout { .. }
        | SearchError::FederatedInsufficientResponses { .. }
        | SearchError::QueueFull { .. }
        | SearchError::Cancelled { .. } => StreamFailureCategory::Resource,
        SearchError::Io(_) | SearchError::HashMismatch { .. } | SearchError::DurabilityDisabled => {
            StreamFailureCategory::Io
        }
        SearchError::SubsystemError { .. } => StreamFailureCategory::Internal,
    }
}

/// Whether an error class should trigger retry guidance.
#[must_use]
pub const fn is_retryable_error(err: &SearchError) -> bool {
    matches!(
        err,
        SearchError::EmbeddingFailed { .. }
            | SearchError::SearchTimeout { .. }
            | SearchError::FederatedInsufficientResponses { .. }
            | SearchError::RerankFailed { .. }
            | SearchError::Io(_)
            | SearchError::QueueFull { .. }
            | SearchError::SubsystemError { .. }
    )
}

/// Exponential backoff policy for retry guidance.
#[must_use]
pub const fn retry_backoff_ms(attempt: u32) -> u64 {
    const BASE_MS: u64 = 250;
    const CAP_MS: u64 = 30_000;

    let shift = if attempt > 10 { 10 } else { attempt };
    let delay = BASE_MS << shift;
    if delay > CAP_MS { CAP_MS } else { delay }
}

const fn retry_directive(retryable: bool, attempt: u32, max_attempts: u32) -> StreamRetryDirective {
    if !retryable || max_attempts == 0 {
        return StreamRetryDirective::None;
    }

    if attempt < max_attempts {
        return StreamRetryDirective::RetryAfterMs {
            delay_ms: retry_backoff_ms(attempt),
            next_attempt: attempt.saturating_add(1),
            max_attempts,
        };
    }

    StreamRetryDirective::RetryExhausted {
        exhausted_after: max_attempts,
    }
}

/// Encode one stream frame as NDJSON (single-line JSON + trailing newline).
///
/// # Errors
///
/// Returns `SearchError::SubsystemError` if serialization fails.
///
pub fn encode_stream_frame_ndjson<T>(frame: &StreamFrame<T>) -> SearchResult<String>
where
    T: Serialize,
{
    // Pre-size buffer: typical stream frame is ~2 KB.
    let mut buf = Vec::with_capacity(2048);
    serde_json::to_writer(&mut buf, frame).map_err(|source| SearchError::SubsystemError {
        subsystem: SUBSYSTEM,
        source: Box::new(io::Error::other(format!(
            "failed to encode stream frame as NDJSON: {source}"
        ))),
    })?;
    buf.push(b'\n');
    String::from_utf8(buf).map_err(|source| SearchError::SubsystemError {
        subsystem: SUBSYSTEM,
        source: Box::new(io::Error::other(format!(
            "failed to encode NDJSON as UTF-8: {source}"
        ))),
    })
}

/// Decode one NDJSON frame line.
///
/// # Errors
///
/// Returns `SearchError::SubsystemError` if deserialization fails.
pub fn decode_stream_frame_ndjson<T>(line: &str) -> SearchResult<StreamFrame<T>>
where
    T: DeserializeOwned,
{
    serde_json::from_str(line.trim_end()).map_err(|source| SearchError::SubsystemError {
        subsystem: SUBSYSTEM,
        source: Box::new(io::Error::other(format!(
            "failed to decode NDJSON stream frame: {source}"
        ))),
    })
}

/// Encode one stream frame as TOON text.
///
/// # Errors
///
/// Returns `SearchError::InvalidConfig` if a payload contains the reserved
/// record separator; use NDJSON to encode that data losslessly. Other
/// serialization/encoding failures return `SearchError::SubsystemError`.
pub fn encode_stream_frame_toon<T>(frame: &StreamFrame<T>) -> SearchResult<String>
where
    T: Serialize,
{
    let value = serde_json::to_value(frame).map_err(|source| SearchError::SubsystemError {
        subsystem: SUBSYSTEM,
        source: Box::new(io::Error::other(format!(
            "failed to project stream frame to JSON value: {source}"
        ))),
    })?;

    let toon =
        toon_format::encode_default(&value).map_err(|source| SearchError::SubsystemError {
            subsystem: SUBSYSTEM,
            source: Box::new(io::Error::other(format!(
                "failed to encode stream frame as TOON: {source}"
            ))),
        })?;
    // TOON leaves this control byte raw, but the stream transport uses it as
    // a frame boundary. Refuse before the emitter writes any framing bytes.
    if toon.contains(TOON_STREAM_RECORD_SEPARATOR) {
        return Err(SearchError::InvalidConfig {
            field: "stream.toon_payload".to_owned(),
            value: "record_separator".to_owned(),
            reason: "TOON stream payload contains the reserved record separator; use --format jsonl to preserve this data".to_owned(),
        });
    }
    Ok(toon)
}

/// Decode one TOON stream frame.
///
/// # Errors
///
/// Returns `SearchError::SubsystemError` if decoding/deserialization fails.
pub fn decode_stream_frame_toon<T>(input: &str) -> SearchResult<StreamFrame<T>>
where
    T: DeserializeOwned,
{
    let value = toon_format::decode_default::<serde_json::Value>(input).map_err(|source| {
        SearchError::SubsystemError {
            subsystem: SUBSYSTEM,
            source: Box::new(io::Error::other(format!(
                "failed to decode TOON stream frame: {source}"
            ))),
        }
    })?;

    serde_json::from_value(value).map_err(|source| SearchError::SubsystemError {
        subsystem: SUBSYSTEM,
        source: Box::new(io::Error::other(format!(
            "failed to deserialize TOON stream frame: {source}"
        ))),
    })
}

/// Validate stream frame invariants.
#[must_use]
pub fn validate_stream_frame<T>(frame: &StreamFrame<T>) -> ValidationResult {
    let mut violations = Vec::new();

    if frame.v != STREAM_PROTOCOL_VERSION {
        violations.push(ValidationViolation {
            field: "v".into(),
            code: "stream.schema_version.mismatch".into(),
            message: format!(
                "expected stream protocol version {STREAM_PROTOCOL_VERSION}, found {}",
                frame.v
            ),
        });
    }

    if frame.schema_version != STREAM_SCHEMA_VERSION {
        violations.push(ValidationViolation {
            field: "schema_version".into(),
            code: "stream.schema_tag.mismatch".into(),
            message: format!(
                "expected schema_version {STREAM_SCHEMA_VERSION}, found {}",
                frame.schema_version
            ),
        });
    }

    if frame.stream_id.is_empty() {
        violations.push(ValidationViolation {
            field: "stream_id".into(),
            code: "stream.stream_id.empty".into(),
            message: "stream_id must be non-empty".into(),
        });
    }

    if frame.ts.is_empty() {
        violations.push(ValidationViolation {
            field: "ts".into(),
            code: "stream.timestamp.empty".into(),
            message: "ts must be non-empty RFC3339".into(),
        });
    }

    if frame.command.is_empty() {
        violations.push(ValidationViolation {
            field: "command".into(),
            code: "stream.command.empty".into(),
            message: "command must be non-empty".into(),
        });
    }

    if frame.quality_timeout.is_some()
        && !matches!(&frame.event, StreamEvent::Progress(progress) if progress.stage.starts_with("retrieve."))
    {
        violations.push(ValidationViolation {
            field: "quality_timeout".into(),
            code: "stream.quality_timeout.wrong_phase".into(),
            message: "quality timeout requires a retrieval progress frame".into(),
        });
    }
    if let Some(rerank) = frame.rerank
        && (!matches!(&frame.event, StreamEvent::Result(_))
            || rerank.original_rank == 0
            || !(0.0..=1.0).contains(&rerank.score))
    {
        violations.push(ValidationViolation {
            field: "rerank".into(),
            code: "stream.rerank.invalid_score".into(),
            message: "rerank requires a result with a positive original rank and a score in [0, 1]"
                .into(),
        });
    }

    if let StreamEvent::Terminal(terminal) = &frame.event {
        validate_terminal_event(terminal, &mut violations);
    }

    ValidationResult {
        valid: violations.is_empty(),
        violations,
    }
}

fn validate_terminal_event(
    terminal: &StreamTerminalEvent,
    violations: &mut Vec<ValidationViolation>,
) {
    match terminal.status {
        StreamTerminalStatus::Completed => {
            if terminal.exit_code != crate::adapters::cli::exit_code::OK {
                violations.push(ValidationViolation {
                    field: "terminal.exit_code".into(),
                    code: "stream.terminal.completed_nonzero_exit".into(),
                    message: "completed terminal event must use exit_code 0".into(),
                });
            }
            if terminal.error.is_some() {
                violations.push(ValidationViolation {
                    field: "terminal.error".into(),
                    code: "stream.terminal.completed_has_error".into(),
                    message: "completed terminal event must not include error payload".into(),
                });
            }
            if terminal.failure_category.is_some() {
                violations.push(ValidationViolation {
                    field: "terminal.failure_category".into(),
                    code: "stream.terminal.completed_has_category".into(),
                    message: "completed terminal event must not include failure category".into(),
                });
            }
            if !matches!(terminal.retry, StreamRetryDirective::None) {
                violations.push(ValidationViolation {
                    field: "terminal.retry".into(),
                    code: "stream.terminal.completed_has_retry".into(),
                    message: "completed terminal event must not include retry guidance".into(),
                });
            }
        }
        StreamTerminalStatus::Failed => {
            if terminal.exit_code == crate::adapters::cli::exit_code::OK {
                violations.push(ValidationViolation {
                    field: "terminal.exit_code".into(),
                    code: "stream.terminal.failed_zero_exit".into(),
                    message: "failed terminal event must use non-zero exit code".into(),
                });
            }
            if terminal.failure_category.is_none() {
                violations.push(ValidationViolation {
                    field: "terminal.failure_category".into(),
                    code: "stream.terminal.failed_missing_category".into(),
                    message: "failed terminal event must include failure_category".into(),
                });
            }
            if terminal.error.is_none() {
                violations.push(ValidationViolation {
                    field: "terminal.error".into(),
                    code: "stream.terminal.failed_missing_error".into(),
                    message: "failed terminal event must include error payload".into(),
                });
            }
        }
        StreamTerminalStatus::Cancelled => {
            if terminal.exit_code != crate::adapters::cli::exit_code::INTERRUPTED {
                violations.push(ValidationViolation {
                    field: "terminal.exit_code".into(),
                    code: "stream.terminal.cancelled_exit_mismatch".into(),
                    message: "cancelled terminal event must use interrupted exit code".into(),
                });
            }
            if !matches!(terminal.retry, StreamRetryDirective::None) {
                violations.push(ValidationViolation {
                    field: "terminal.retry".into(),
                    code: "stream.terminal.cancelled_has_retry".into(),
                    message: "cancelled terminal event must not include retry guidance".into(),
                });
            }
        }
    }

    if let StreamRetryDirective::RetryAfterMs {
        delay_ms,
        next_attempt,
        max_attempts,
    } = terminal.retry
    {
        if delay_ms == 0 {
            violations.push(ValidationViolation {
                field: "terminal.retry.delay_ms".into(),
                code: "stream.retry.delay_zero".into(),
                message: "retry delay must be greater than zero".into(),
            });
        }
        if next_attempt == 0 || next_attempt > max_attempts {
            violations.push(ValidationViolation {
                field: "terminal.retry.next_attempt".into(),
                code: "stream.retry.next_attempt.invalid".into(),
                message: "next_attempt must be within retry budget".into(),
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io;

    use super::*;

    fn sample_frame(event: StreamEvent<Vec<String>>) -> StreamFrame<Vec<String>> {
        StreamFrame::new(
            "01JAH9A2W8F8Q6GQ4C7M3N2P1R",
            1,
            "2026-02-14T12:00:00Z",
            "search",
            event,
        )
    }

    #[test]
    fn toon_stream_refuses_payload_separators_without_writing_partial_frames() {
        use crate::adapters::cli::OutputFormat;
        use crate::adapters::format_emitter::emit_stream_frame;

        for event in [
            StreamEvent::Started(StreamStartedEvent::new(
                "01JAH9A2W8F8Q6GQ4C7M3N2P1R",
                "left\u{001e}right",
                "toon",
            )),
            StreamEvent::Result(StreamResultEvent {
                rank: 1,
                item: vec!["left\u{001e}right".to_owned()],
            }),
        ] {
            let mut frame = sample_frame(event);
            let mut toon = b"previous-frame\n".to_vec();
            let error = emit_stream_frame(&frame, OutputFormat::Toon, &mut toon)
                .expect_err("a payload separator must never become a transport boundary");
            assert!(matches!(
                &error,
                SearchError::InvalidConfig { field, value, .. }
                    if field == "stream.toon_payload" && value == "record_separator"
            ));
            assert_eq!(toon, b"previous-frame\n");
            assert!(!error.to_string().contains(TOON_STREAM_RECORD_SEPARATOR));

            if let StreamEvent::Started(started) = &mut frame.event {
                started.format = "jsonl".to_owned();
            }
            let mut jsonl = Vec::new();
            emit_stream_frame(&frame, OutputFormat::Jsonl, &mut jsonl)
                .expect("JSONL can preserve a payload separator without ambiguity");
            assert!(!jsonl.contains(&TOON_STREAM_RECORD_SEPARATOR_BYTE));
            let jsonl = String::from_utf8(jsonl).expect("UTF-8 JSONL");
            assert_eq!(jsonl.lines().count(), 1);
            assert_eq!(
                decode_stream_frame_ndjson::<Vec<String>>(&jsonl).unwrap(),
                frame
            );
        }
    }

    #[test]
    fn public_error_terminals_match_every_native_error_class() {
        use std::collections::BTreeSet;

        use crate::output_schema::ALL_OUTPUT_ERROR_CODES;

        let errors = [
            SearchError::EmbedderUnavailable {
                model: "fast".into(),
                reason: "offline".into(),
            },
            SearchError::EmbeddingFailed {
                model: "fast".into(),
                source: Box::new(io::Error::other("inference failed")),
            },
            SearchError::ModelNotFound {
                name: "fast".into(),
            },
            SearchError::ModelLoadFailed {
                path: "model".into(),
                source: Box::new(io::Error::other("invalid model")),
            },
            SearchError::UnverifiableRemoteSpace {
                producer: "remote".into(),
                reason: "missing identity".into(),
            },
            SearchError::IndexCorrupted {
                path: "index".into(),
                detail: "checksum mismatch".into(),
            },
            SearchError::IndexVersionMismatch {
                expected: 2,
                found: 1,
            },
            SearchError::DimensionMismatch {
                expected: 384,
                found: 128,
            },
            SearchError::IndexNotFound {
                path: "index".into(),
            },
            SearchError::IndexCandidatesNotFound {
                paths: vec!["index".into()],
            },
            SearchError::QueryParseError {
                query: "(".into(),
                detail: "unclosed group".into(),
            },
            SearchError::SearchTimeout {
                elapsed_ms: 200,
                budget_ms: 150,
            },
            SearchError::FederatedInsufficientResponses {
                required: 2,
                received: 1,
            },
            SearchError::RerankerUnavailable {
                model: "reranker".into(),
            },
            SearchError::RerankFailed {
                model: "reranker".into(),
                source: Box::new(io::Error::other("inference failed")),
            },
            SearchError::Io(io::Error::other("read failed")),
            SearchError::InvalidConfig {
                field: "search.limit".into(),
                value: "0".into(),
                reason: "must be positive".into(),
            },
            SearchError::HashMismatch {
                path: "model".into(),
                expected: "abcd".into(),
                actual: "ef01".into(),
            },
            SearchError::Cancelled {
                phase: "query".into(),
                reason: "requested".into(),
            },
            SearchError::QueueFull {
                pending: 10,
                capacity: 10,
            },
            SearchError::SubsystemError {
                subsystem: "storage",
                source: Box::new(io::Error::other("unavailable")),
            },
            SearchError::DurabilityDisabled,
        ];
        let mut covered_codes = BTreeSet::new();
        for error in errors {
            let public = output_error_from(&error);
            covered_codes.insert(public.code.clone());
            for (attempt, max_attempts) in [
                (0, 0),
                (0, 3),
                (1, 3),
                (3, 3),
                (u32::MAX - 1, u32::MAX),
                (u32::MAX, u32::MAX),
            ] {
                assert_eq!(
                    terminal_event_from_output_error(public.clone(), attempt, max_attempts),
                    terminal_event_from_error(&error, attempt, max_attempts),
                    "{} at attempt {attempt}/{max_attempts}",
                    public.code,
                );
            }
        }
        let expected_codes: BTreeSet<String> = ALL_OUTPUT_ERROR_CODES
            .iter()
            .filter(|&&code| code != OutputErrorCode::INTERNAL)
            .map(|&code| code.to_owned())
            .collect();
        assert_eq!(covered_codes, expected_codes);
    }

    #[test]
    fn public_error_terminal_preserves_producer_metadata_and_exit_code() {
        let mut error = OutputError::new(OutputErrorCode::INVALID_CONFIG, "daemon refused", 64)
            .with_field("complete_generation.daemon_config")
            .with_suggestion("restart the named daemon")
            .with_context("the warmed configuration differs");
        error.recovery_plan = Some(serde_json::json!({"action": "restart", "automatic": false}));
        assert_eq!(
            terminal_event_from_output_error(error.clone(), 1, 3),
            StreamTerminalEvent {
                status: StreamTerminalStatus::Failed,
                exit_code: 64,
                failure_category: Some(StreamFailureCategory::Config),
                error: Some(error),
                retry: StreamRetryDirective::None,
            }
        );
    }

    #[test]
    fn public_error_terminal_keeps_unknown_errors_without_retry() {
        for code in [OutputErrorCode::INTERNAL, "future_error"] {
            let error = OutputError::new(code, "producer diagnostic", 73);
            assert_eq!(
                terminal_event_from_output_error(error.clone(), 0, 3),
                StreamTerminalEvent {
                    status: StreamTerminalStatus::Failed,
                    exit_code: 73,
                    failure_category: Some(StreamFailureCategory::Internal),
                    error: Some(error),
                    retry: StreamRetryDirective::None,
                }
            );
        }
    }

    #[test]
    fn public_error_terminal_cancellation_never_retries() {
        let error = OutputError::new(OutputErrorCode::CANCELLED, "cancelled remotely", 130)
            .with_context("query scope closed");
        assert_eq!(
            terminal_event_from_output_error(error.clone(), 0, 3),
            StreamTerminalEvent {
                status: StreamTerminalStatus::Cancelled,
                exit_code: 130,
                failure_category: Some(StreamFailureCategory::Resource),
                error: Some(error),
                retry: StreamRetryDirective::None,
            }
        );
    }

    #[test]
    fn event_kind_discriminator_is_stable() {
        assert_eq!(
            StreamEvent::<()>::Started(StreamStartedEvent::new("01TEST", "hello", "jsonl")).kind(),
            StreamEventKind::Started
        );
        assert_eq!(
            StreamEvent::<()>::Progress(StreamProgressEvent {
                stage: "retrieve.fast".into(),
                completed_units: 1,
                total_units: Some(2),
                reason_code: "query.phase.initial".into(),
                message: "phase 1 complete".into(),
                recovery_plans: BTreeMap::new(),
                zero_signal: BTreeMap::new(),
            })
            .kind(),
            StreamEventKind::Progress
        );
        assert_eq!(
            StreamEvent::<()>::Terminal(terminal_event_completed()).kind(),
            StreamEventKind::Terminal
        );
    }

    #[test]
    fn started_event_ndjson_roundtrip() {
        let frame = sample_frame(StreamEvent::Started(StreamStartedEvent::new(
            "01JAH9A2W8F8Q6GQ4C7M3N2P1R",
            "test query",
            "jsonl",
        )));

        let encoded = encode_stream_frame_ndjson(&frame).expect("encode started ndjson");
        assert!(encoded.contains("\"event\":\"started\""));
        assert!(encoded.contains("\"query\":\"test query\""));

        let decoded: StreamFrame<Vec<String>> =
            decode_stream_frame_ndjson(&encoded).expect("decode started ndjson");
        assert_eq!(decoded, frame);
    }

    #[test]
    fn started_event_toon_roundtrip() {
        let frame = sample_frame(StreamEvent::Started(StreamStartedEvent::new(
            "01JAH9A2W8F8Q6GQ4C7M3N2P1R",
            "hello world",
            "toon",
        )));

        let toon = encode_stream_frame_toon(&frame).expect("encode started toon");
        let decoded: StreamFrame<Vec<String>> =
            decode_stream_frame_toon(&toon).expect("decode started toon");
        assert_eq!(decoded, frame);
    }

    #[test]
    fn validate_started_frame() {
        let frame = sample_frame(StreamEvent::Started(StreamStartedEvent::new(
            "01TEST", "q", "jsonl",
        )));
        let validation = validate_stream_frame(&frame);
        assert!(validation.valid);
    }

    #[test]
    fn ndjson_roundtrip_result_frame() {
        let frame = sample_frame(StreamEvent::Result(StreamResultEvent {
            rank: 1,
            item: vec!["doc-1".to_owned(), "doc-2".to_owned()],
        }));

        let encoded = encode_stream_frame_ndjson(&frame).expect("encode ndjson");
        assert!(encoded.ends_with('\n'));
        assert!(!encoded.contains("\"rerank\""));
        assert!(!encoded.contains("\"quality_timeout\""));

        let decoded: StreamFrame<Vec<String>> =
            decode_stream_frame_ndjson(&encoded).expect("decode ndjson");
        assert_eq!(decoded, frame);
    }

    #[test]
    fn stream_rerank_scores_and_quality_timeout_belong_to_distinct_events() {
        let mut result = sample_frame(StreamEvent::Result(StreamResultEvent {
            rank: 1,
            item: vec!["visible".to_owned()],
        }));
        for (original_rank, score, valid) in [
            (4, 0.0, true),
            (1, 1.0, true),
            (0, 0.5, false),
            (1, -0.1, false),
            (1, 1.1, false),
            (1, f32::NAN, false),
        ] {
            result.rerank = Some(StreamRerankScore {
                score,
                original_rank,
            });
            assert_eq!(validate_stream_frame(&result).valid, valid);
        }
        result.rerank = None;
        result.quality_timeout = Some(QualityTimeoutPayload {
            budget_ms: 50,
            elapsed_ms: 62,
            reason_code: "query.quality.timeout".to_owned(),
        });
        assert!(!validate_stream_frame(&result).valid);
        result.event = StreamEvent::Progress(StreamProgressEvent {
            stage: "retrieve.refinement_failed".to_owned(),
            completed_units: 1,
            total_units: Some(3),
            reason_code: "query.stream.refinement_failed".to_owned(),
            message: "initial results retained".to_owned(),
            recovery_plans: BTreeMap::new(),
            zero_signal: BTreeMap::new(),
        });
        assert!(validate_stream_frame(&result).valid);
        let toon = encode_stream_frame_toon(&result).unwrap();
        assert_eq!(
            decode_stream_frame_toon::<Vec<String>>(&toon).unwrap(),
            result
        );
        result.rerank = Some(StreamRerankScore {
            score: 0.5,
            original_rank: 1,
        });
        assert!(!validate_stream_frame(&result).valid);
    }

    #[test]
    fn toon_roundtrip_preserves_ambiguous_string_tokens() {
        let frame = sample_frame(StreamEvent::Result(StreamResultEvent {
            rank: 1,
            item: vec![
                "1abc".to_owned(),
                "\"quoted\"".to_owned(),
                "[array-like".to_owned(),
                "null1".to_owned(),
                "-abc".to_owned(),
            ],
        }));

        let toon = encode_stream_frame_toon(&frame).expect("encode toon");
        let decoded: StreamFrame<Vec<String>> =
            decode_stream_frame_toon(&toon).expect("decode toon");

        assert_eq!(decoded, frame);
    }

    #[test]
    fn retry_backoff_is_capped() {
        assert_eq!(retry_backoff_ms(0), 250);
        assert_eq!(retry_backoff_ms(1), 500);
        assert_eq!(retry_backoff_ms(10), 30_000);
        assert_eq!(retry_backoff_ms(99), 30_000);
    }

    #[test]
    fn terminal_event_from_error_non_retryable_config() {
        let err = SearchError::InvalidConfig {
            field: "cli.stream".into(),
            value: "true".into(),
            reason: "stream mode requires jsonl or toon".into(),
        };
        let terminal = terminal_event_from_error(&err, 0, 3);

        assert_eq!(terminal.status, StreamTerminalStatus::Failed);
        assert_eq!(
            terminal.exit_code,
            crate::adapters::cli::exit_code::USAGE_ERROR
        );
        assert_eq!(
            terminal.failure_category,
            Some(StreamFailureCategory::Config)
        );
        assert!(matches!(terminal.retry, StreamRetryDirective::None));
        assert_eq!(
            terminal.error.as_ref().map(|e| e.code.as_str()),
            Some("invalid_config")
        );
    }

    #[test]
    fn unverifiable_embedding_space_has_one_coherent_non_retryable_terminal_contract() {
        let err = SearchError::UnverifiableRemoteSpace {
            producer: "cass-indexer".into(),
            reason: "missing producer-authenticated fingerprint".into(),
        };
        let terminal = terminal_event_from_error(&err, 0, 3);

        assert_eq!(terminal.status, StreamTerminalStatus::Failed);
        assert_eq!(
            terminal.exit_code,
            crate::adapters::cli::exit_code::MODEL_UNAVAILABLE
        );
        assert_eq!(
            terminal.failure_category,
            Some(StreamFailureCategory::Model)
        );
        assert!(matches!(terminal.retry, StreamRetryDirective::None));
        let output = terminal
            .error
            .expect("failed terminal carries output error");
        assert_eq!(output.code, "unverifiable_remote_space");
        assert_eq!(
            output.exit_code,
            crate::adapters::cli::exit_code::MODEL_UNAVAILABLE
        );
        assert!(output.message.contains("Refuse semantic comparison"));
    }

    #[test]
    fn terminal_event_from_error_retryable_io() {
        let err = SearchError::Io(io::Error::other("network jitter"));
        let terminal = terminal_event_from_error(&err, 1, 3);

        assert_eq!(terminal.status, StreamTerminalStatus::Failed);
        assert_eq!(terminal.failure_category, Some(StreamFailureCategory::Io));
        assert!(matches!(
            terminal.retry,
            StreamRetryDirective::RetryAfterMs {
                delay_ms: 500,
                next_attempt: 2,
                max_attempts: 3,
            }
        ));
    }

    #[test]
    fn terminal_event_from_error_retry_exhausted() {
        let err = SearchError::EmbeddingFailed {
            model: "miniLM".into(),
            source: Box::new(io::Error::other("transient")),
        };
        let terminal = terminal_event_from_error(&err, 3, 3);

        assert!(matches!(
            terminal.retry,
            StreamRetryDirective::RetryExhausted { exhausted_after: 3 }
        ));
    }

    #[test]
    fn terminal_event_from_error_cancelled() {
        let err = SearchError::Cancelled {
            phase: "query".into(),
            reason: "user interrupt".into(),
        };
        let terminal = terminal_event_from_error(&err, 1, 3);

        assert_eq!(terminal.status, StreamTerminalStatus::Cancelled);
        assert_eq!(
            terminal.exit_code,
            crate::adapters::cli::exit_code::INTERRUPTED
        );
        assert!(matches!(terminal.retry, StreamRetryDirective::None));
    }

    #[test]
    fn validate_completed_terminal_contract() {
        let frame = sample_frame(StreamEvent::Terminal(terminal_event_completed()));
        let validation = validate_stream_frame(&frame);
        assert!(validation.valid);
    }

    #[test]
    fn validate_rejects_invalid_terminal_invariants() {
        let frame = sample_frame(StreamEvent::Terminal(StreamTerminalEvent {
            status: StreamTerminalStatus::Completed,
            exit_code: 2,
            failure_category: Some(StreamFailureCategory::Config),
            error: Some(OutputError::new("invalid_config", "bad", 2)),
            retry: StreamRetryDirective::RetryAfterMs {
                delay_ms: 0,
                next_attempt: 2,
                max_attempts: 1,
            },
        }));

        let validation = validate_stream_frame(&frame);
        assert!(!validation.valid);
        assert!(
            validation
                .violations
                .iter()
                .any(|v| v.code == "stream.terminal.completed_nonzero_exit")
        );
        assert!(
            validation
                .violations
                .iter()
                .any(|v| v.code == "stream.retry.delay_zero")
        );
        assert!(
            validation
                .violations
                .iter()
                .any(|v| v.code == "stream.retry.next_attempt.invalid")
        );
    }

    #[test]
    fn full_stream_lifecycle_ndjson() {
        // Simulate a complete stream: Started → Progress → Result → Warning → Terminal
        let stream_id = "01JAH9LIFECYCLE";
        let ts = "2026-02-14T12:00:00Z";
        let mut output = Vec::new();

        let events: Vec<StreamEvent<Vec<String>>> = vec![
            StreamEvent::Started(StreamStartedEvent::new(
                stream_id,
                "lifecycle test",
                "jsonl",
            )),
            StreamEvent::Progress(StreamProgressEvent {
                stage: "retrieve.fast".into(),
                completed_units: 100,
                total_units: Some(100),
                reason_code: "query.phase.initial".into(),
                message: "fast retrieval complete".into(),
                recovery_plans: BTreeMap::new(),
                zero_signal: BTreeMap::new(),
            }),
            StreamEvent::Result(StreamResultEvent {
                rank: 1,
                item: vec!["doc-1".to_owned()],
            }),
            StreamEvent::Warning(StreamWarningEvent {
                warning: OutputWarning::new("degraded_mode", "quality tier skipped"),
            }),
            StreamEvent::Terminal(terminal_event_completed()),
        ];

        for (i, event) in events.iter().enumerate() {
            let frame = StreamFrame::new(stream_id, i as u64, ts, "search", event.clone());
            let line = encode_stream_frame_ndjson(&frame).unwrap();
            output.push(line);
        }

        // Verify all lines decode correctly and sequence is monotonic
        assert_eq!(output.len(), 5);
        for (i, line) in output.iter().enumerate() {
            let frame: StreamFrame<Vec<String>> = decode_stream_frame_ndjson(line).unwrap();
            assert_eq!(frame.seq, i as u64);
            assert_eq!(frame.stream_id, stream_id);
        }

        // First event is Started, last is Terminal
        let first: StreamFrame<Vec<String>> = decode_stream_frame_ndjson(&output[0]).unwrap();
        assert_eq!(first.event.kind(), StreamEventKind::Started);
        let last: StreamFrame<Vec<String>> = decode_stream_frame_ndjson(&output[4]).unwrap();
        assert_eq!(last.event.kind(), StreamEventKind::Terminal);
    }

    #[test]
    fn validate_requires_schema_identity() {
        let mut frame = sample_frame(StreamEvent::Result(StreamResultEvent {
            rank: 1,
            item: vec!["doc-1".to_owned()],
        }));
        frame.schema_version = "fsfs.stream.query.v2".to_owned();

        let validation = validate_stream_frame(&frame);
        assert!(!validation.valid);
        assert!(
            validation
                .violations
                .iter()
                .any(|v| v.code == "stream.schema_tag.mismatch")
        );
    }

    // ─── bd-zp7z tests begin ───

    #[test]
    fn protocol_constants() {
        assert_eq!(STREAM_PROTOCOL_VERSION, 1);
        assert_eq!(STREAM_SCHEMA_VERSION, "fsfs.stream.query.v1");
        assert_eq!(TOON_STREAM_RECORD_SEPARATOR, '\u{001E}');
        assert_eq!(TOON_STREAM_RECORD_SEPARATOR_BYTE, 0x1E);
        assert_eq!(SUBSYSTEM, "fsfs_stream_protocol");
    }

    #[test]
    fn event_kind_result() {
        let event = StreamEvent::<String>::Result(StreamResultEvent {
            rank: 1,
            item: "doc".into(),
        });
        assert_eq!(event.kind(), StreamEventKind::Result);
    }

    #[test]
    fn event_kind_warning() {
        let event = StreamEvent::<()>::Warning(StreamWarningEvent {
            warning: OutputWarning::new("test_warn", "warning message"),
        });
        assert_eq!(event.kind(), StreamEventKind::Warning);
    }

    #[test]
    fn stream_frame_new_sets_version_and_schema() {
        let frame: StreamFrame<()> = StreamFrame::new(
            "stream-1",
            0,
            "2026-01-01T00:00:00Z",
            "search",
            StreamEvent::Terminal(terminal_event_completed()),
        );
        assert_eq!(frame.v, STREAM_PROTOCOL_VERSION);
        assert_eq!(frame.schema_version, STREAM_SCHEMA_VERSION);
        assert_eq!(frame.stream_id, "stream-1");
        assert_eq!(frame.seq, 0);
        assert_eq!(frame.ts, "2026-01-01T00:00:00Z");
        assert_eq!(frame.command, "search");
    }

    #[test]
    fn failure_category_index_errors() {
        assert_eq!(
            failure_category_for_error(&SearchError::IndexCorrupted {
                path: "test".into(),
                detail: "bad".into(),
            }),
            StreamFailureCategory::Index
        );
        assert_eq!(
            failure_category_for_error(&SearchError::IndexNotFound {
                path: "test".into(),
            }),
            StreamFailureCategory::Index
        );
        assert_eq!(
            failure_category_for_error(&SearchError::IndexCandidatesNotFound {
                paths: vec!["vector.fast.idx".into(), "vector.idx".into()],
            }),
            StreamFailureCategory::Index
        );
        assert_eq!(
            failure_category_for_error(&SearchError::DimensionMismatch {
                expected: 256,
                found: 384,
            }),
            StreamFailureCategory::Index
        );
    }

    #[test]
    fn failure_category_model_errors() {
        assert_eq!(
            failure_category_for_error(&SearchError::EmbedderUnavailable {
                model: "test".into(),
                reason: "not loaded".into(),
            }),
            StreamFailureCategory::Model
        );
        assert_eq!(
            failure_category_for_error(&SearchError::RerankFailed {
                model: "test".into(),
                source: "fail".into(),
            }),
            StreamFailureCategory::Model
        );
        assert_eq!(
            failure_category_for_error(&SearchError::ModelNotFound {
                name: "test".into(),
            }),
            StreamFailureCategory::Model
        );
        assert_eq!(
            failure_category_for_error(&SearchError::UnverifiableRemoteSpace {
                producer: "cass-indexer".into(),
                reason: "missing canonical identity".into(),
            }),
            StreamFailureCategory::Model
        );
    }

    #[test]
    fn failure_category_resource_errors() {
        assert_eq!(
            failure_category_for_error(&SearchError::SearchTimeout {
                budget_ms: 100,
                elapsed_ms: 200,
            }),
            StreamFailureCategory::Resource
        );
        assert_eq!(
            failure_category_for_error(&SearchError::QueueFull {
                pending: 50,
                capacity: 100
            }),
            StreamFailureCategory::Resource
        );
    }

    #[test]
    fn failure_category_io_errors() {
        assert_eq!(
            failure_category_for_error(&SearchError::Io(io::Error::other("disk"))),
            StreamFailureCategory::Io
        );
        assert_eq!(
            failure_category_for_error(&SearchError::DurabilityDisabled),
            StreamFailureCategory::Io
        );
    }

    #[test]
    fn failure_category_internal_errors() {
        assert_eq!(
            failure_category_for_error(&SearchError::SubsystemError {
                subsystem: "test",
                source: "bug".into(),
            }),
            StreamFailureCategory::Internal
        );
    }

    #[test]
    fn is_retryable_error_true_cases() {
        assert!(is_retryable_error(&SearchError::EmbeddingFailed {
            model: "m".into(),
            source: Box::new(io::Error::other("e")),
        }));
        assert!(is_retryable_error(&SearchError::SearchTimeout {
            budget_ms: 100,
            elapsed_ms: 200,
        }));
        assert!(is_retryable_error(&SearchError::Io(io::Error::other("e"))));
        assert!(is_retryable_error(&SearchError::QueueFull {
            pending: 5,
            capacity: 10
        }));
        assert!(is_retryable_error(&SearchError::SubsystemError {
            subsystem: "test",
            source: "e".into(),
        }));
        assert!(is_retryable_error(&SearchError::RerankFailed {
            model: "m".into(),
            source: "e".into(),
        }));
    }

    #[test]
    fn is_retryable_error_false_cases() {
        assert!(!is_retryable_error(&SearchError::InvalidConfig {
            field: "f".into(),
            value: "v".into(),
            reason: "r".into(),
        }));
        assert!(!is_retryable_error(&SearchError::IndexCorrupted {
            path: "p".into(),
            detail: "d".into(),
        }));
        assert!(!is_retryable_error(&SearchError::DimensionMismatch {
            expected: 256,
            found: 384,
        }));
        assert!(!is_retryable_error(&SearchError::UnverifiableRemoteSpace {
            producer: "cass-indexer".into(),
            reason: "missing canonical identity".into(),
        }));
        assert!(!is_retryable_error(&SearchError::Cancelled {
            phase: "p".into(),
            reason: "r".into(),
        }));
    }

    #[test]
    fn validate_empty_stream_id() {
        let mut frame = sample_frame(StreamEvent::Started(StreamStartedEvent::new(
            "x", "q", "jsonl",
        )));
        frame.stream_id = String::new();
        let validation = validate_stream_frame(&frame);
        assert!(!validation.valid);
        assert!(
            validation
                .violations
                .iter()
                .any(|v| v.code == "stream.stream_id.empty")
        );
    }

    #[test]
    fn validate_empty_timestamp() {
        let mut frame = sample_frame(StreamEvent::Started(StreamStartedEvent::new(
            "x", "q", "jsonl",
        )));
        frame.ts = String::new();
        let validation = validate_stream_frame(&frame);
        assert!(!validation.valid);
        assert!(
            validation
                .violations
                .iter()
                .any(|v| v.code == "stream.timestamp.empty")
        );
    }

    #[test]
    fn validate_empty_command() {
        let mut frame = sample_frame(StreamEvent::Started(StreamStartedEvent::new(
            "x", "q", "jsonl",
        )));
        frame.command = String::new();
        let validation = validate_stream_frame(&frame);
        assert!(!validation.valid);
        assert!(
            validation
                .violations
                .iter()
                .any(|v| v.code == "stream.command.empty")
        );
    }

    #[test]
    fn validate_failed_terminal_missing_category_and_error() {
        let frame = sample_frame(StreamEvent::Terminal(StreamTerminalEvent {
            status: StreamTerminalStatus::Failed,
            exit_code: 0,
            failure_category: None,
            error: None,
            retry: StreamRetryDirective::None,
        }));
        let validation = validate_stream_frame(&frame);
        assert!(!validation.valid);
        assert!(
            validation
                .violations
                .iter()
                .any(|v| v.code == "stream.terminal.failed_zero_exit")
        );
        assert!(
            validation
                .violations
                .iter()
                .any(|v| v.code == "stream.terminal.failed_missing_category")
        );
        assert!(
            validation
                .violations
                .iter()
                .any(|v| v.code == "stream.terminal.failed_missing_error")
        );
    }

    #[test]
    fn validate_cancelled_terminal_exit_mismatch() {
        let frame = sample_frame(StreamEvent::Terminal(StreamTerminalEvent {
            status: StreamTerminalStatus::Cancelled,
            exit_code: 1,
            failure_category: None,
            error: None,
            retry: StreamRetryDirective::None,
        }));
        let validation = validate_stream_frame(&frame);
        assert!(!validation.valid);
        assert!(
            validation
                .violations
                .iter()
                .any(|v| v.code == "stream.terminal.cancelled_exit_mismatch")
        );
    }

    #[test]
    fn validate_cancelled_terminal_with_retry() {
        let frame = sample_frame(StreamEvent::Terminal(StreamTerminalEvent {
            status: StreamTerminalStatus::Cancelled,
            exit_code: crate::adapters::cli::exit_code::INTERRUPTED,
            failure_category: None,
            error: None,
            retry: StreamRetryDirective::RetryAfterMs {
                delay_ms: 100,
                next_attempt: 1,
                max_attempts: 3,
            },
        }));
        let validation = validate_stream_frame(&frame);
        assert!(!validation.valid);
        assert!(
            validation
                .violations
                .iter()
                .any(|v| v.code == "stream.terminal.cancelled_has_retry")
        );
    }

    #[test]
    fn stream_terminal_status_serde_roundtrip() {
        for status in [
            StreamTerminalStatus::Completed,
            StreamTerminalStatus::Failed,
            StreamTerminalStatus::Cancelled,
        ] {
            let json = serde_json::to_string(&status).unwrap();
            let back: StreamTerminalStatus = serde_json::from_str(&json).unwrap();
            assert_eq!(back, status);
        }
    }

    #[test]
    fn stream_failure_category_serde_roundtrip() {
        for cat in [
            StreamFailureCategory::Config,
            StreamFailureCategory::Index,
            StreamFailureCategory::Model,
            StreamFailureCategory::Resource,
            StreamFailureCategory::Io,
            StreamFailureCategory::Internal,
        ] {
            let json = serde_json::to_string(&cat).unwrap();
            let back: StreamFailureCategory = serde_json::from_str(&json).unwrap();
            assert_eq!(back, cat);
        }
    }

    #[test]
    fn stream_retry_directive_serde_none() {
        let d = StreamRetryDirective::None;
        let json = serde_json::to_string(&d).unwrap();
        let back: StreamRetryDirective = serde_json::from_str(&json).unwrap();
        assert_eq!(back, d);
    }

    #[test]
    fn stream_retry_directive_serde_retry_after() {
        let d = StreamRetryDirective::RetryAfterMs {
            delay_ms: 500,
            next_attempt: 2,
            max_attempts: 5,
        };
        let json = serde_json::to_string(&d).unwrap();
        let back: StreamRetryDirective = serde_json::from_str(&json).unwrap();
        assert_eq!(back, d);
    }

    #[test]
    fn stream_retry_directive_serde_exhausted() {
        let d = StreamRetryDirective::RetryExhausted { exhausted_after: 3 };
        let json = serde_json::to_string(&d).unwrap();
        let back: StreamRetryDirective = serde_json::from_str(&json).unwrap();
        assert_eq!(back, d);
    }

    #[test]
    fn decode_ndjson_invalid_json() {
        let result = decode_stream_frame_ndjson::<String>("not valid json{{{");
        assert!(result.is_err());
        let err = result.unwrap_err();
        assert!(matches!(err, SearchError::SubsystemError { .. }));
    }

    #[test]
    fn retry_directive_max_attempts_zero() {
        // max_attempts=0 should always return None regardless of error type.
        let err = SearchError::Io(io::Error::other("transient"));
        let directive = retry_directive(is_retryable_error(&err), 0, 0);
        assert!(matches!(directive, StreamRetryDirective::None));
    }

    #[test]
    fn retry_backoff_progressive() {
        // Verify backoff increases progressively.
        let mut prev = 0;
        for attempt in 0..8 {
            let delay = retry_backoff_ms(attempt);
            assert!(
                delay >= prev,
                "backoff should be non-decreasing: attempt {attempt}, {delay} >= {prev}"
            );
            prev = delay;
        }
    }

    #[test]
    fn terminal_event_from_error_max_attempts_zero() {
        // max_attempts=0 means no retries regardless of error type.
        let err = SearchError::Io(io::Error::other("transient"));
        let terminal = terminal_event_from_error(&err, 0, 0);
        assert!(matches!(terminal.retry, StreamRetryDirective::None));
    }

    #[test]
    fn stream_event_kind_serde_roundtrip() {
        for kind in [
            StreamEventKind::Started,
            StreamEventKind::Progress,
            StreamEventKind::Result,
            StreamEventKind::Explain,
            StreamEventKind::Warning,
            StreamEventKind::Terminal,
        ] {
            let json = serde_json::to_string(&kind).unwrap();
            let back: StreamEventKind = serde_json::from_str(&json).unwrap();
            assert_eq!(back, kind);
        }
    }

    #[test]
    fn progress_event_total_units_none_skipped_in_json() {
        let event = StreamProgressEvent {
            stage: "retrieve.fast".into(),
            completed_units: 50,
            total_units: None,
            reason_code: "query.phase.initial".into(),
            message: "in progress".into(),
            recovery_plans: BTreeMap::new(),
            zero_signal: BTreeMap::new(),
        };
        let json = serde_json::to_string(&event).unwrap();
        assert!(!json.contains("total_units"));
        assert!(!json.contains("recovery_plans"));
        assert!(!json.contains("zero_signal"));
        assert_eq!(
            serde_json::from_str::<StreamProgressEvent>(&json).unwrap(),
            event
        );
    }

    #[test]
    fn validate_wrong_protocol_version() {
        let mut frame = sample_frame(StreamEvent::Started(StreamStartedEvent::new(
            "x", "q", "jsonl",
        )));
        frame.v = 99;
        let validation = validate_stream_frame(&frame);
        assert!(!validation.valid);
        assert!(
            validation
                .violations
                .iter()
                .any(|v| v.code == "stream.schema_version.mismatch")
        );
    }

    // ─── bd-zp7z tests end ───
}
