//! Unified output format emitter for fsfs CLI responses.
//!
//! Dispatches serialization of [`OutputEnvelope`] payloads based on the
//! selected [`OutputFormat`], ensuring semantic parity across JSON, TOON,
//! JSONL, CSV, and human-readable table modes.
//!
//! # Parity Contract
//!
//! JSON and TOON modes produce semantically equivalent output: encoding an
//! envelope as TOON and decoding it back yields the same `serde_json::Value`
//! as direct JSON serialization. This is verified by [`verify_json_toon_parity`].

use std::borrow::Cow;
use std::env;
use std::fmt::Write as _;
use std::io::{self, IsTerminal, Write};

use frankensearch_core::{SearchError, SearchResult};
use serde::Serialize;

use super::cli::OutputFormat;
use crate::agent_ergonomics::{CompactLevel, compactify};
use crate::output_schema::{
    CompatibilityMode, OutputEnvelope, OutputMeta, RerankStagePayload, RerankStageStatus,
    SearchHitPayload, SearchPayload, encode_envelope_toon, validate_envelope,
};
use crate::stream_protocol::{
    StreamFrame, TOON_STREAM_RECORD_SEPARATOR_BYTE, encode_stream_frame_toon, validate_stream_frame,
};

const SUBSYSTEM: &str = "fsfs_format_emitter";

// ─── Format Emission ────────────────────────────────────────────────────────

/// Emit an [`OutputEnvelope`] to a writer in the requested format.
///
/// # Supported formats
///
/// | Format | Behaviour |
/// |--------|-----------|
/// | `Json` | Pretty-printed JSON with 2-space indent |
/// | `Toon` | TOON encoding via `toon-format` |
/// | `Jsonl` | Compact single-line JSON (no trailing newline added by serializer) |
/// | `Table` | Human-readable key/value table |
/// | `Csv` | RFC4180-compatible rows for search payloads, generic payloads, and envelope errors |
///
/// # Errors
///
/// Returns `SearchError::SubsystemError` if serialization fails, or
/// `SearchError::Io` if the writer fails.
pub fn emit_envelope<T, W>(
    envelope: &OutputEnvelope<T>,
    format: OutputFormat,
    writer: &mut W,
) -> SearchResult<()>
where
    T: Serialize,
    W: Write,
{
    let validation = validate_envelope(envelope, CompatibilityMode::Strict);
    if !validation.valid {
        let detail = validation
            .violations
            .iter()
            .map(|violation| {
                format!(
                    "{}:{}:{}",
                    violation.field, violation.code, violation.message
                )
            })
            .collect::<Vec<_>>()
            .join(" | ");
        return Err(SearchError::SubsystemError {
            subsystem: SUBSYSTEM,
            source: Box::new(io::Error::other(format!(
                "output envelope validation failed: {detail}"
            ))),
        });
    }

    match format {
        OutputFormat::Json => emit_json(envelope, writer),
        OutputFormat::Toon => emit_toon(envelope, writer),
        OutputFormat::Jsonl => emit_jsonl(envelope, writer),
        OutputFormat::Table => emit_table(envelope, writer),
        OutputFormat::Csv => emit_csv(envelope, writer),
    }
}

/// Emit a search envelope in the compact agent shape
/// ([`crate::agent_ergonomics::compactify`]) when `format` can carry it.
///
/// JSON is written on one line even for `--format json`: the shape exists to
/// save tokens. Returns `false` for table and CSV, which keep their own shapes.
///
/// # Errors
///
/// Returns `SearchError::SubsystemError` if serialization fails, or
/// `SearchError::Io` if the writer fails.
pub(crate) fn emit_compact_search_envelope<W: Write>(
    envelope: &OutputEnvelope<SearchPayload>,
    format: OutputFormat,
    writer: &mut W,
) -> SearchResult<bool> {
    let compact = compactify(envelope, CompactLevel::Compact);
    let text = match format {
        OutputFormat::Json | OutputFormat::Jsonl => {
            serde_json::to_string(&compact).map_err(|source| SearchError::SubsystemError {
                subsystem: SUBSYSTEM,
                source: Box::new(io::Error::other(format!(
                    "failed to serialize compact envelope as JSON: {source}"
                ))),
            })?
        }
        OutputFormat::Toon => {
            toon_format::encode_default(&compact).map_err(|source| SearchError::SubsystemError {
                subsystem: SUBSYSTEM,
                source: Box::new(io::Error::other(format!(
                    "failed to encode compact envelope as TOON: {source}"
                ))),
            })?
        }
        OutputFormat::Table | OutputFormat::Csv => return Ok(false),
    };
    writer
        .write_all(text.as_bytes())
        .and_then(|()| {
            if format == OutputFormat::Jsonl {
                writer.write_all(b"\n")
            } else {
                Ok(())
            }
        })
        .map_err(write_err)?;
    Ok(true)
}

/// Buffer one response and flush it exactly once on successful emission.
/// Returned errors abandon any unwritten suffix: `BufWriter`'s destructor
/// must not retry a failed transport or flush a failed serialization's suffix.
pub(crate) fn with_buffered_output<W, F>(writer: &mut W, emit: F) -> SearchResult<()>
where
    W: Write,
    F: FnOnce(&mut io::BufWriter<&mut W>) -> SearchResult<()>,
{
    let mut buffered = io::BufWriter::with_capacity(1 << 20, writer);
    let result = emit(&mut buffered).and_then(|()| buffered.flush().map_err(write_err));
    // Unlike into_inner(), this never writes. In particular, a partial
    // flush failure must not be retried implicitly when the buffer drops.
    let _ = buffered.into_parts();
    result
}

/// Emit an [`OutputEnvelope`] as a string in the requested format.
///
/// Convenience wrapper around [`emit_envelope`] that returns the output as
/// a `String`.
///
/// # Errors
///
/// Returns `SearchError::SubsystemError` if serialization fails.
pub fn emit_envelope_string<T>(
    envelope: &OutputEnvelope<T>,
    format: OutputFormat,
) -> SearchResult<String>
where
    T: Serialize,
{
    let mut buf = Vec::new();
    emit_envelope(envelope, format, &mut buf)?;
    String::from_utf8(buf).map_err(|source| SearchError::SubsystemError {
        subsystem: SUBSYSTEM,
        source: Box::new(io::Error::other(format!(
            "output contained invalid UTF-8: {source}"
        ))),
    })
}

/// Emit a single stream frame in NDJSON or TOON stream transport format.
///
/// TOON stream frames are emitted as:
/// - `0x1E` record-separator prefix
/// - TOON payload bytes
/// - trailing newline (`\\n`)
///
/// # Errors
///
/// Returns `SearchError::InvalidConfig` when `format` is not `jsonl` or `toon`,
/// or a TOON payload contains the reserved record separator. Serialization
/// failures return `SearchError::SubsystemError`; writer and flush failures
/// return `SearchError::Io` with the original I/O error.
pub fn emit_stream_frame<T, W>(
    frame: &StreamFrame<T>,
    format: OutputFormat,
    writer: &mut W,
) -> SearchResult<()>
where
    T: Serialize,
    W: Write,
{
    let validation = validate_stream_frame(frame);
    if !validation.valid {
        let detail = validation
            .violations
            .iter()
            .map(|violation| {
                format!(
                    "{}:{}:{}",
                    violation.field, violation.code, violation.message
                )
            })
            .collect::<Vec<_>>()
            .join(" | ");
        return Err(SearchError::SubsystemError {
            subsystem: SUBSYSTEM,
            source: Box::new(io::Error::other(format!(
                "stream frame validation failed: {detail}"
            ))),
        });
    }

    match format {
        OutputFormat::Jsonl => {
            // Write directly to the writer to avoid an intermediate String allocation.
            serde_json::to_writer(&mut *writer, frame)
                .map_err(|source| json_write_err(source, "stream frame as NDJSON"))?;
            writer.write_all(b"\n").map_err(write_err)
        }
        OutputFormat::Toon => {
            let toon = encode_stream_frame_toon(frame)?;
            writer
                .write_all(&[TOON_STREAM_RECORD_SEPARATOR_BYTE])
                .map_err(write_err)?;
            writer.write_all(toon.as_bytes()).map_err(write_err)?;
            writer.write_all(b"\n").map_err(write_err)
        }
        _ => Err(SearchError::InvalidConfig {
            field: "format".into(),
            value: format.to_string(),
            reason: "stream mode supports only jsonl and toon".into(),
        }),
    }?;
    writer.flush().map_err(write_err)
}

/// Emit a single stream frame and return the transport payload as a string.
///
/// # Errors
///
/// Returns `SearchError` when stream emission fails.
pub fn emit_stream_frame_string<T>(
    frame: &StreamFrame<T>,
    format: OutputFormat,
) -> SearchResult<String>
where
    T: Serialize,
{
    let mut buf = Vec::new();
    emit_stream_frame(frame, format, &mut buf)?;
    String::from_utf8(buf).map_err(|source| SearchError::SubsystemError {
        subsystem: SUBSYSTEM,
        source: Box::new(io::Error::other(format!(
            "stream output contained invalid UTF-8: {source}"
        ))),
    })
}

// ─── JSON ───────────────────────────────────────────────────────────────────

fn emit_json<T: Serialize, W: Write>(
    envelope: &OutputEnvelope<T>,
    writer: &mut W,
) -> SearchResult<()> {
    serde_json::to_writer_pretty(writer, envelope)
        .map_err(|source| json_write_err(source, "envelope as JSON"))
}

// ─── TOON ───────────────────────────────────────────────────────────────────

fn emit_toon<T: Serialize, W: Write>(
    envelope: &OutputEnvelope<T>,
    writer: &mut W,
) -> SearchResult<()> {
    let toon = encode_envelope_toon(envelope)?;
    writer.write_all(toon.as_bytes()).map_err(write_err)
}

// ─── JSONL ──────────────────────────────────────────────────────────────────

fn emit_jsonl<T: Serialize, W: Write>(
    envelope: &OutputEnvelope<T>,
    writer: &mut W,
) -> SearchResult<()> {
    serde_json::to_writer(&mut *writer, envelope)
        .map_err(|source| json_write_err(source, "envelope as JSONL"))?;
    writer.write_all(b"\n").map_err(write_err)
}

// ─── Table ──────────────────────────────────────────────────────────────────

fn emit_table<T: Serialize, W: Write>(
    envelope: &OutputEnvelope<T>,
    writer: &mut W,
) -> SearchResult<()> {
    // Table mode renders a human-readable summary. For errors, show the
    // error code and message. For success, show a JSON representation of
    // the data since we don't have type-specific table renderers yet.
    if envelope.ok {
        if let Some(data) = &envelope.data {
            let value =
                serde_json::to_value(data).map_err(|source| SearchError::SubsystemError {
                    subsystem: SUBSYSTEM,
                    source: Box::new(io::Error::other(format!(
                        "failed to project data for table display: {source}"
                    ))),
                })?;

            if let Ok(search_payload) = serde_json::from_value::<SearchPayload>(value.clone()) {
                write!(
                    writer,
                    "{}",
                    render_search_table(&search_payload, envelope.meta.duration_ms)
                )
                .map_err(write_err)?;
                return Ok(());
            }

            let json = serde_json::to_string_pretty(&value).map_err(|source| {
                SearchError::SubsystemError {
                    subsystem: SUBSYSTEM,
                    source: Box::new(io::Error::other(format!(
                        "failed to serialize data for table display: {source}"
                    ))),
                }
            })?;
            write!(writer, "{json}").map_err(write_err)?;
        }
    } else if let Some(error) = &envelope.error {
        // Messages can quote file paths; line breaks the message itself
        // lays out stay readable, other control characters are escaped.
        let prose = |text: &str| {
            text.split('\n')
                .map(|line| terminal_safe(line).into_owned())
                .collect::<Vec<_>>()
                .join("\n")
        };
        write!(
            writer,
            "error: [{}] {}",
            terminal_safe(&error.code),
            prose(&error.message)
        )
        .map_err(write_err)?;
        if let Some(field) = &error.field {
            write!(writer, " (field: {})", terminal_safe(field)).map_err(write_err)?;
        }
        if let Some(context) = &error.context {
            write!(writer, "\n\n  {}", prose(context)).map_err(write_err)?;
        }
        if let Some(suggestion) = &error.suggestion {
            write!(writer, "\n\n  Fix: {}", prose(suggestion)).map_err(write_err)?;
        }
    }

    for warning in &envelope.warnings {
        write!(
            writer,
            "\nwarning: [{}] {}",
            terminal_safe(&warning.code),
            terminal_safe(&warning.message)
        )
        .map_err(write_err)?;
    }

    if let Some(ms) = envelope.meta.duration_ms {
        write!(writer, "\n({ms}ms)").map_err(write_err)?;
    }

    Ok(())
}

fn emit_csv<T: Serialize, W: Write>(
    envelope: &OutputEnvelope<T>,
    writer: &mut W,
) -> SearchResult<()> {
    if envelope.ok {
        let data = envelope
            .data
            .as_ref()
            .ok_or_else(|| SearchError::InvalidConfig {
                field: "format".into(),
                value: "csv".into(),
                reason: "csv success output requires a payload".into(),
            })?;
        let payload_json =
            serde_json::to_string(data).map_err(|source| SearchError::SubsystemError {
                subsystem: SUBSYSTEM,
                source: Box::new(io::Error::other(format!(
                    "failed to project data for csv display: {source}"
                ))),
            })?;

        if envelope.meta.command.eq_ignore_ascii_case("search")
            && let Ok(search_payload) = serde_json::from_str::<SearchPayload>(&payload_json)
        {
            return write_search_payload_csv(&search_payload, writer);
        }

        return write_generic_payload_csv(&payload_json, writer);
    }

    write_csv_row(
        writer,
        &[
            "ok".to_owned(),
            "error_code".to_owned(),
            "error_message".to_owned(),
            "error_field".to_owned(),
            "error_suggestion".to_owned(),
            "error_context".to_owned(),
        ],
    )?;

    if let Some(error) = &envelope.error {
        write_csv_row(
            writer,
            &[
                "false".to_owned(),
                error.code.clone(),
                error.message.clone(),
                error.field.clone().unwrap_or_default(),
                error.suggestion.clone().unwrap_or_default(),
                error.context.clone().unwrap_or_default(),
            ],
        )
    } else {
        write_csv_row(
            writer,
            &[
                "false".to_owned(),
                "unknown_error".to_owned(),
                "envelope marked as error but no error payload provided".to_owned(),
                String::new(),
                String::new(),
                String::new(),
            ],
        )
    }
}

fn write_generic_payload_csv<W: Write>(payload_json: &str, writer: &mut W) -> SearchResult<()> {
    write_csv_row(writer, &["data_json".to_owned()])?;
    write_csv_row(writer, &[payload_json.to_owned()])
}

fn write_search_payload_csv<W: Write>(payload: &SearchPayload, writer: &mut W) -> SearchResult<()> {
    write_csv_row(
        writer,
        &[
            "query".to_owned(),
            "phase".to_owned(),
            "total_candidates".to_owned(),
            "returned_hits".to_owned(),
            "rank".to_owned(),
            "path".to_owned(),
            "line".to_owned(),
            "score".to_owned(),
            "in_both_sources".to_owned(),
            "lexical_rank".to_owned(),
            if payload.vector_generation_is_hash {
                "hash_rank".to_owned()
            } else {
                "semantic_rank".to_owned()
            },
            "snippet".to_owned(),
        ],
    )?;

    for hit in &payload.hits {
        let lexical_rank = hit
            .lexical_rank
            .map(|rank| rank.saturating_add(1).to_string())
            .unwrap_or_default();
        let semantic_rank = hit
            .hash_rank
            .or(hit.semantic_rank)
            .map(|rank| rank.saturating_add(1).to_string())
            .unwrap_or_default();
        write_csv_row(
            writer,
            &[
                payload.query.clone(),
                payload.phase.to_string(),
                payload.total_candidates.to_string(),
                payload.returned_hits.to_string(),
                hit.rank.to_string(),
                hit.path.clone(),
                hit.line.map(|line| line.to_string()).unwrap_or_default(),
                format!("{:.6}", hit.score),
                hit.in_both_sources.to_string(),
                lexical_rank,
                semantic_rank,
                hit.snippet.clone().unwrap_or_default(),
            ],
        )?;
    }

    Ok(())
}

pub(crate) fn write_csv_row<W: Write, S: AsRef<str>>(
    writer: &mut W,
    fields: &[S],
) -> SearchResult<()> {
    for (index, field) in fields.iter().enumerate() {
        if index > 0 {
            writer.write_all(b",").map_err(write_err)?;
        }
        write_csv_field(writer, field.as_ref())?;
    }
    writer.write_all(b"\n").map_err(write_err)
}

fn write_csv_field<W: Write>(writer: &mut W, field: &str) -> SearchResult<()> {
    let needs_quotes = field.contains(',') || field.contains('\n') || field.contains('\r');
    if !needs_quotes && !field.contains('"') {
        return writer.write_all(field.as_bytes()).map_err(write_err);
    }

    writer.write_all(b"\"").map_err(write_err)?;
    for ch in field.chars() {
        if ch == '"' {
            writer.write_all(b"\"\"").map_err(write_err)?;
        } else {
            let mut utf8 = [0_u8; 4];
            let encoded = ch.encode_utf8(&mut utf8);
            writer.write_all(encoded.as_bytes()).map_err(write_err)?;
        }
    }
    writer.write_all(b"\"").map_err(write_err)
}

fn render_search_table(payload: &SearchPayload, duration_ms: Option<u64>) -> String {
    let color_enabled = should_use_ansi_color();
    let width = detect_terminal_width();
    render_search_table_with_options(payload, duration_ms, color_enabled, width)
}

/// Render search results as a table while honoring the CLI `--no-color` flag.
#[must_use]
pub(crate) fn render_search_table_for_cli(
    payload: &SearchPayload,
    duration_ms: Option<u64>,
    no_color: bool,
) -> String {
    let color_enabled = !no_color && should_use_ansi_color();
    let width = detect_terminal_width();
    render_search_table_with_options(payload, duration_ms, color_enabled, width)
}

fn render_search_table_with_options(
    payload: &SearchPayload,
    duration_ms: Option<u64>,
    color_enabled: bool,
    width: usize,
) -> String {
    let mut out = String::new();
    let query_terms = collect_query_terms(&payload.query);
    let query = terminal_safe(&payload.query);
    let total_ms = duration_ms.unwrap_or(0);
    let snippet_width = width.saturating_sub(34).max(32);
    let phase = payload.phase.to_string().to_ascii_uppercase();
    let phase_label = paint(&phase, "1;34", color_enabled);
    let _ = writeln!(
        out,
        "PHASE {phase_label}: {} hit(s) for \"{query}\"",
        payload.returned_hits
    );
    if let Some(generation_id) = payload.vector_generation_id.as_deref() {
        let class = if payload.vector_generation_is_hash {
            paint("hash control", "31", color_enabled)
        } else {
            paint("semantic", "32", color_enabled)
        };
        let generation_id = terminal_safe(generation_id);
        let _ = writeln!(out, "vector generation: {generation_id}  class={class}");
    } else {
        let _ = writeln!(
            out,
            "vector generation: {}  class={}",
            paint("(none)", "31", color_enabled),
            paint("missing", "31", color_enabled)
        );
    }
    if let Some(skip_reason) = payload.skip_reason.as_deref() {
        let _ = writeln!(
            out,
            "skip reason: {}",
            paint(&terminal_safe(skip_reason), "33", color_enabled)
        );
    }
    if let Some(timeout) = &payload.quality_timeout {
        let _ = writeln!(
            out,
            "Quality refinement timed out after {} ms (budget {} ms). Retry with a larger --quality-timeout-ms value.",
            timeout.elapsed_ms, timeout.budget_ms
        );
    }
    if let Some(stage) = &payload.rerank {
        write_rerank_summary(&mut out, stage, color_enabled);
    }

    if payload.is_empty() {
        let _ = writeln!(
            out,
            "No results for \"{query}\". Try broadening your search or checking the index with fsfs status."
        );
        let _ = writeln!(out, "{} results in {total_ms}ms", payload.returned_hits);
        return out;
    }

    for hit in &payload.hits {
        let path = paint(&terminal_safe(&hit.path), "1;36", color_enabled);
        let line_segment = hit
            .line
            .map(|line| format!(":{}", paint(&line.to_string(), "32", color_enabled)))
            .unwrap_or_default();
        let scores = render_hit_scores(hit, payload.rerank.as_ref(), color_enabled);
        let source_badge = source_badge(hit, payload.vector_generation_is_hash, color_enabled);

        let _ = write!(
            out,
            "{:>3}. {}{}  {}  {}",
            hit.rank, path, line_segment, scores, source_badge
        );

        if let (Some(lexical_rank), Some(vector_rank)) =
            (hit.lexical_rank, hit.hash_rank.or(hit.semantic_rank))
        {
            let vector_label = if payload.vector_generation_is_hash {
                "H"
            } else {
                "S"
            };
            let _ = write!(
                out,
                " [L{} {vector_label}{}]",
                lexical_rank.saturating_add(1),
                vector_rank.saturating_add(1)
            );
        }
        let _ = writeln!(out);
        if let Some(snippet) = hit.snippet.as_deref() {
            // The preview already folds newlines and tabs into spaces.
            let clipped = focused_preview(snippet, &query_terms, snippet_width);
            let highlighted =
                highlight_query_terms(&terminal_safe(&clipped), &query_terms, color_enabled);
            let _ = writeln!(out, "     {highlighted}");
        }
    }

    let _ = writeln!(out, "{} results in {total_ms}ms", payload.returned_hits);
    out
}

fn write_rerank_summary(out: &mut String, stage: &RerankStagePayload, color_enabled: bool) {
    if stage.status == RerankStageStatus::Applied {
        // The scored head can be larger than the page the user requested.
        let model = terminal_safe(stage.model.as_deref().unwrap_or("cross-encoder"));
        let noun = if stage.reranked_hits == 1 {
            "candidate"
        } else {
            "candidates"
        };
        let _ = writeln!(
            out,
            "Reranked {} {noun} with {model} in {} ms",
            stage.reranked_hits, stage.elapsed_ms
        );
        return;
    }
    let hint = if stage.reason_code == "query.stage.rerank.timeout" {
        ". Retry with a larger --rerank-timeout-ms value or raise search.rerank_timeout_ms"
    } else {
        ""
    };
    let _ = writeln!(
        out,
        "rerank: {} ({} after {} ms); results keep their fused order{hint}",
        paint("not applied", "33", color_enabled),
        terminal_safe(&stage.reason_code),
        stage.elapsed_ms
    );
}

/// Show the score responsible for the current order alongside the earlier fusion score.
pub(crate) fn render_hit_scores(
    hit: &SearchHitPayload,
    rerank: Option<&RerankStagePayload>,
    color_enabled: bool,
) -> String {
    let fused = format!("{:.3}", hit.score);
    let Some(stage) = rerank.filter(|stage| stage.status == RerankStageStatus::Applied) else {
        return format!(
            "score={}",
            paint(&fused, score_color_code(hit.score), color_enabled)
        );
    };
    let Some(row) = stage.score_for_hit(hit) else {
        return format!("fused={fused}");
    };
    // Keep distinct small sigmoid scores visible even when both round to 0.000.
    let value = paint(
        &row.score.to_string(),
        score_color_code(f64::from(row.score)),
        color_enabled,
    );
    format!(
        "rerank={value}  fused={fused}  [was #{}]",
        row.original_rank
    )
}

pub(crate) fn should_use_ansi_color() -> bool {
    if env_var_disables_color() {
        return false;
    }
    std::io::stdout().is_terminal()
}

fn env_var_disables_color() -> bool {
    env::var("FRANKENSEARCH_NO_COLOR").is_ok_and(|value| truthy_env(&value))
        || env::var("NO_COLOR").is_ok_and(|value| truthy_env(&value))
}

fn truthy_env(value: &str) -> bool {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return true;
    }
    !matches!(trimmed, "0" | "false" | "FALSE" | "False")
}

pub(crate) fn detect_terminal_width() -> usize {
    env::var("COLUMNS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|width| *width >= 40)
        .unwrap_or(100)
}

fn score_color_code(score: f64) -> &'static str {
    if score >= 0.8 {
        "32"
    } else if score >= 0.5 {
        "33"
    } else {
        "31"
    }
}

fn paint(text: &str, style: &str, color_enabled: bool) -> String {
    if color_enabled {
        format!("\u{1b}[{style}m{text}\u{1b}[0m")
    } else {
        text.to_owned()
    }
}

fn source_badge(hit: &SearchHitPayload, hash_control: bool, color_enabled: bool) -> String {
    if hit.in_both_sources {
        if hash_control {
            return paint("[lexical+hash]", "33", color_enabled);
        }
        return paint("[both]", "1;32", color_enabled);
    }
    if hit.lexical_rank.is_some() {
        return paint("[lexical]", "33", color_enabled);
    }
    if hit.hash_rank.is_some() || (hash_control && hit.semantic_rank.is_some()) {
        return paint("[hash control]", "31", color_enabled);
    }
    if hit.semantic_rank.is_some() {
        return paint("[semantic]", "36", color_enabled);
    }
    paint("[unknown]", "90", color_enabled)
}

/// Text from indexed files (paths, snippets) and from the caller reaches a
/// terminal in table output. A control character there would let a crafted
/// file name or body drive that terminal (set its title, clear the screen,
/// write the clipboard through OSC 52), so it is shown escaped, as `\u{1b}`
/// or `\n` (bd-gb3mu). Machine formats keep exact text: JSON escapes it.
pub(crate) fn terminal_safe(text: &str) -> Cow<'_, str> {
    if !text.chars().any(char::is_control) {
        return Cow::Borrowed(text);
    }
    let mut escaped = String::with_capacity(text.len() + 8);
    for character in text.chars() {
        if character.is_control() {
            escaped.extend(character.escape_default());
        } else {
            escaped.push(character);
        }
    }
    Cow::Owned(escaped)
}

fn truncate_for_width(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_owned();
    }
    let kept: String = text.chars().take(max_chars.saturating_sub(1)).collect();
    format!("{kept}…")
}

/// A one-line preview of `snippet`, at most `max_chars` wide, that shows a
/// query word: when the first word holding one ends past the cut, the
/// preview starts a few words before it behind a leading `…`. Terms shorter
/// than three characters (`to`, `a`) occur inside too many words to steer by.
pub(crate) fn focused_preview(snippet: &str, query_terms: &[String], max_chars: usize) -> String {
    let words = snippet.split_whitespace().collect::<Vec<_>>();
    let text = words.join(" ");
    let steering = query_terms
        .iter()
        .filter(|term| term.chars().count() >= 3)
        .map(|term| term.to_ascii_lowercase())
        .collect::<Vec<_>>();
    let Some(matched) = words.iter().position(|word| {
        let word = word.to_ascii_lowercase();
        steering.iter().any(|term| word.contains(term.as_str()))
    }) else {
        return truncate_for_width(&text, max_chars);
    };
    let matched_end = words[..=matched]
        .iter()
        .map(|word| word.chars().count())
        .sum::<usize>()
        + matched;
    if matched_end < max_chars {
        return truncate_for_width(&text, max_chars);
    }
    let context = max_chars / 4;
    let mut start = matched;
    let mut used = 0;
    while let Some(previous) = start.checked_sub(1) {
        let width = words[previous].chars().count() + 1;
        if used + width > context {
            break;
        }
        used += width;
        start = previous;
    }
    truncate_for_width(&format!("…{}", words[start..].join(" ")), max_chars)
}

pub(crate) fn collect_query_terms(query: &str) -> Vec<String> {
    query
        .split_whitespace()
        .map(str::to_ascii_lowercase)
        .filter(|term| !term.is_empty())
        .collect()
}

fn highlight_query_terms(text: &str, query_terms: &[String], color_enabled: bool) -> String {
    if query_terms.is_empty() {
        return text.to_owned();
    }

    text.split_whitespace()
        .map(|token| {
            let token_lower = token.to_ascii_lowercase();
            if query_terms
                .iter()
                .any(|term| token_lower.contains(term.as_str()))
            {
                paint(token, "1;33", color_enabled)
            } else {
                token.to_owned()
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

pub(crate) fn write_err(source: io::Error) -> SearchError {
    SearchError::Io(source)
}

fn json_write_err(source: serde_json::Error, context: &str) -> SearchError {
    // serde_json retains writer errors, including their ErrorKind, in its
    // I/O variant. Converting only that variant preserves transport identity
    // without misclassifying a payload's Serialize failure as a broken pipe.
    if source.is_io() {
        return SearchError::Io(source.into());
    }
    SearchError::SubsystemError {
        subsystem: SUBSYSTEM,
        source: Box::new(io::Error::other(format!(
            "failed to serialize {context}: {source}"
        ))),
    }
}

// ─── Parity Verification ────────────────────────────────────────────────────

/// Verify that JSON and TOON representations of an envelope are semantically
/// equivalent at the typed level.
///
/// TOON may transform certain value types during encoding/decoding (e.g.,
/// ISO 8601 timestamps become date literals). This function verifies parity
/// by comparing the *typed deserialization* result rather than raw
/// `serde_json::Value` trees, which correctly accounts for TOON's type
/// coercions.
///
/// The check serializes the envelope as JSON and TOON, deserializes both
/// back to `serde_json::Value` via the typed `OutputEnvelope` intermediary,
/// and compares the re-serialized values.
///
/// # Errors
///
/// Returns `SearchError::SubsystemError` if encoding fails or parity is
/// violated.
pub fn verify_json_toon_parity<T>(envelope: &OutputEnvelope<T>) -> SearchResult<()>
where
    T: Serialize + serde::de::DeserializeOwned,
{
    use crate::output_schema::decode_envelope_toon;

    // JSON path: serialize → deserialize → re-serialize to Value
    let json_text =
        serde_json::to_string(envelope).map_err(|source| SearchError::SubsystemError {
            subsystem: SUBSYSTEM,
            source: Box::new(io::Error::other(format!(
                "parity check: failed to serialize to JSON: {source}"
            ))),
        })?;
    let json_roundtrip: OutputEnvelope<T> =
        serde_json::from_str(&json_text).map_err(|source| SearchError::SubsystemError {
            subsystem: SUBSYSTEM,
            source: Box::new(io::Error::other(format!(
                "parity check: failed to deserialize JSON: {source}"
            ))),
        })?;
    let json_value =
        serde_json::to_value(&json_roundtrip).map_err(|source| SearchError::SubsystemError {
            subsystem: SUBSYSTEM,
            source: Box::new(io::Error::other(format!(
                "parity check: failed to re-serialize JSON roundtrip: {source}"
            ))),
        })?;

    // TOON path: encode → decode (with coercion) → re-serialize to Value
    let toon_text = encode_envelope_toon(envelope)?;
    let toon_roundtrip: OutputEnvelope<T> =
        decode_envelope_toon(&toon_text).map_err(|source| SearchError::SubsystemError {
            subsystem: SUBSYSTEM,
            source: Box::new(io::Error::other(format!(
                "parity check: failed to decode TOON: {source}"
            ))),
        })?;
    let toon_value =
        serde_json::to_value(&toon_roundtrip).map_err(|source| SearchError::SubsystemError {
            subsystem: SUBSYSTEM,
            source: Box::new(io::Error::other(format!(
                "parity check: failed to re-serialize TOON roundtrip: {source}"
            ))),
        })?;

    if json_value != toon_value {
        return Err(SearchError::SubsystemError {
            subsystem: SUBSYSTEM,
            source: Box::new(io::Error::other(format!(
                "JSON/TOON parity violation: re-serialized values differ.\nJSON: {json_value}\nTOON: {toon_value}"
            ))),
        });
    }

    Ok(())
}

// ─── Format Detection ───────────────────────────────────────────────────────

/// Create an [`OutputMeta`] with the format field set from an [`OutputFormat`].
#[must_use]
pub fn meta_for_format(command: &str, format: OutputFormat) -> OutputMeta {
    OutputMeta::new(command, format.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::output_schema::{
        OutputEnvelope, OutputError, OutputErrorCode, OutputMeta, OutputWarning, OutputWarningCode,
        SearchHitPayload, SearchOutputPhase, SearchPayload, decode_envelope_toon,
    };
    use crate::stream_protocol::{
        StreamEvent, StreamFrame, StreamResultEvent, TOON_STREAM_RECORD_SEPARATOR_BYTE,
        decode_stream_frame_ndjson, decode_stream_frame_toon,
    };

    fn sample_ts() -> &'static str {
        "2026-02-14T12:00:00Z"
    }

    fn sample_meta(format: &str) -> OutputMeta {
        OutputMeta::new("search", format)
    }

    fn sample_stream_frame() -> StreamFrame<Vec<String>> {
        StreamFrame::new(
            "01JAH9A2W8F8Q6GQ4C7M3N2P1R",
            1,
            sample_ts(),
            "search",
            StreamEvent::Result(StreamResultEvent {
                rank: 1,
                item: vec!["doc-1".to_owned(), "doc-2".to_owned()],
            }),
        )
    }

    #[derive(Default)]
    struct FlushCountingWriter {
        bytes: Vec<u8>,
        flushes: usize,
    }

    impl std::io::Write for FlushCountingWriter {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.bytes.extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            self.flushes = self.flushes.saturating_add(1);
            Ok(())
        }
    }

    #[test]
    fn emission_preserves_writer_io_errors_without_retry() {
        struct FailingWriter {
            remaining: usize,
            fail_flush: bool,
            failed: bool,
        }
        impl Write for FailingWriter {
            fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
                assert!(!self.failed, "emission must stop after the transport fails");
                if self.remaining == 0 {
                    self.failed = true;
                    return Err(io::ErrorKind::BrokenPipe.into());
                }
                let written = bytes.len().min(self.remaining);
                self.remaining -= written;
                Ok(written)
            }

            fn flush(&mut self) -> io::Result<()> {
                assert!(!self.failed, "emission must not flush after a failed write");
                if self.fail_flush {
                    self.failed = true;
                    return Err(io::ErrorKind::BrokenPipe.into());
                }
                Ok(())
            }
        }
        let writer = |remaining, fail_flush| FailingWriter {
            remaining,
            fail_flush,
            failed: false,
        };
        let assert_transport = |error: SearchError, writer: &FailingWriter| {
            assert!(writer.failed, "the transport failure must be reached");
            assert_eq!(crate::output_schema::error_code_for(&error), "io_error");
            match error {
                SearchError::Io(source) => assert_eq!(source.kind(), io::ErrorKind::BrokenPipe),
                other => panic!("writer error lost its I/O identity: {other:?}"),
            }
        };
        let envelope = OutputEnvelope::success(
            vec!["a result long enough to force a partial write"],
            sample_meta("json"),
            sample_ts(),
        );
        let compact = OutputEnvelope::success(
            SearchPayload::new("transport", SearchOutputPhase::Initial, 0, Vec::new()),
            sample_meta("json"),
            sample_ts(),
        );
        for remaining in [0, 7] {
            for format in [
                OutputFormat::Json,
                OutputFormat::Jsonl,
                OutputFormat::Toon,
                OutputFormat::Table,
                OutputFormat::Csv,
            ] {
                let mut output = writer(remaining, false);
                let error = emit_envelope(&envelope, format, &mut output).unwrap_err();
                assert_transport(error, &output);
            }
            for format in [OutputFormat::Json, OutputFormat::Jsonl, OutputFormat::Toon] {
                let mut output = writer(remaining, false);
                let error =
                    emit_compact_search_envelope(&compact, format, &mut output).unwrap_err();
                assert_transport(error, &output);
            }
        }
        for format in [OutputFormat::Jsonl, OutputFormat::Toon] {
            for (remaining, fail_flush) in [(0, false), (7, false), (usize::MAX, true)] {
                let mut output = writer(remaining, fail_flush);
                let error =
                    emit_stream_frame(&sample_stream_frame(), format, &mut output).unwrap_err();
                assert_transport(error, &output);
            }
        }
    }

    #[test]
    fn emission_keeps_serialization_failures_distinct_from_transport() {
        struct CannotSerialize;
        impl Serialize for CannotSerialize {
            fn serialize<S: serde::Serializer>(&self, _serializer: S) -> Result<S::Ok, S::Error> {
                Err(serde::ser::Error::custom("deliberate payload failure"))
            }
        }
        let envelope = OutputEnvelope::success(CannotSerialize, sample_meta("json"), sample_ts());
        let frame = StreamFrame::new(
            "01JAH9A2W8F8Q6GQ4C7M3N2P1R",
            1,
            sample_ts(),
            "search",
            StreamEvent::Result(StreamResultEvent {
                rank: 1,
                item: CannotSerialize,
            }),
        );
        let assert_serialization = |error: SearchError| {
            assert!(matches!(&error, SearchError::SubsystemError { .. }));
            assert!(error.to_string().contains("deliberate payload failure"));
        };
        for format in [
            OutputFormat::Json,
            OutputFormat::Jsonl,
            OutputFormat::Toon,
            OutputFormat::Table,
            OutputFormat::Csv,
        ] {
            assert_serialization(emit_envelope(&envelope, format, &mut Vec::new()).unwrap_err());
        }
        for format in [OutputFormat::Jsonl, OutputFormat::Toon] {
            assert_serialization(emit_stream_frame(&frame, format, &mut Vec::new()).unwrap_err());
        }
    }

    #[test]
    fn buffered_emission_does_not_retry_partial_writes_or_failed_flushes() {
        struct Transport {
            accepted: usize,
            flushes: usize,
            fail_flush: bool,
            failed: bool,
            calls_after_failure: usize,
        }
        impl Write for Transport {
            fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
                if self.failed {
                    self.calls_after_failure += 1;
                    return Ok(bytes.len());
                }
                if !self.fail_flush && self.accepted == 7 {
                    self.failed = true;
                    return Err(io::ErrorKind::BrokenPipe.into());
                }
                let count = if self.fail_flush {
                    bytes.len()
                } else {
                    bytes.len().min(7 - self.accepted)
                };
                self.accepted += count;
                Ok(count)
            }

            fn flush(&mut self) -> io::Result<()> {
                if self.failed {
                    self.calls_after_failure += 1;
                }
                self.flushes += 1;
                self.failed = true;
                Err(io::ErrorKind::BrokenPipe.into())
            }
        }
        // Exercise both a buffered flush and a write larger than the buffer.
        for size in [31, (1 << 20) + 31] {
            for fail_flush in [false, true] {
                let mut transport = Transport {
                    accepted: 0,
                    flushes: 0,
                    fail_flush,
                    failed: false,
                    calls_after_failure: 0,
                };
                let error = with_buffered_output(&mut transport, |writer| {
                    writer.write_all(&vec![b'x'; size]).map_err(SearchError::Io)
                })
                .unwrap_err();
                assert!(matches!(error, SearchError::Io(source)
                    if source.kind() == io::ErrorKind::BrokenPipe));
                assert!(transport.failed);
                assert_eq!(transport.calls_after_failure, 0);
                assert_eq!(transport.accepted, if fail_flush { size } else { 7 });
                assert_eq!(transport.flushes, usize::from(fail_flush));
            }
        }
        let mut bytes = Vec::new();
        with_buffered_output(&mut bytes, |writer| {
            writer
                .write_all(b"complete response\n")
                .map_err(SearchError::Io)
        })
        .unwrap();
        assert_eq!(bytes, b"complete response\n");
    }

    #[test]
    fn buffered_emission_abandons_a_failed_serialization_suffix() {
        struct CannotSerialize;
        impl Serialize for CannotSerialize {
            fn serialize<S: serde::Serializer>(&self, _serializer: S) -> Result<S::Ok, S::Error> {
                Err(serde::ser::Error::custom(
                    "deliberate buffered payload failure",
                ))
            }
        }
        let envelope = OutputEnvelope::success(CannotSerialize, sample_meta("json"), sample_ts());
        let mut bytes = Vec::new();
        let error = with_buffered_output(&mut bytes, |writer| {
            let result = emit_envelope(&envelope, OutputFormat::Json, writer);
            assert!(
                !writer.buffer().is_empty(),
                "partial envelope reached the buffer"
            );
            result
        })
        .unwrap_err();
        assert!(matches!(error, SearchError::SubsystemError { .. }));
        assert!(
            bytes.is_empty(),
            "failed serialization must not flush on drop"
        );
    }

    // ─── JSON emission ──────────────────────────────────────────────────

    #[test]
    fn emit_json_success_envelope() {
        let env = OutputEnvelope::success(vec!["doc-1", "doc-2"], sample_meta("json"), sample_ts());
        let output = emit_envelope_string(&env, OutputFormat::Json).unwrap();
        assert!(output.contains("\"ok\": true"));
        assert!(output.contains("\"doc-1\""));
        assert!(output.contains("\"doc-2\""));
        assert!(output.contains("\"format\": \"json\""));
    }

    #[test]
    fn emit_json_error_envelope() {
        let err = OutputError::new(OutputErrorCode::INDEX_NOT_FOUND, "not found", 1);
        let env: OutputEnvelope<()> = OutputEnvelope::error(err, sample_meta("json"), sample_ts());
        let output = emit_envelope_string(&env, OutputFormat::Json).unwrap();
        assert!(output.contains("\"ok\": false"));
        assert!(output.contains("\"index_not_found\""));
    }

    // ─── TOON emission ──────────────────────────────────────────────────

    #[test]
    fn emit_toon_success_envelope() {
        let env = OutputEnvelope::success(vec!["doc-1", "doc-2"], sample_meta("toon"), sample_ts());
        let output = emit_envelope_string(&env, OutputFormat::Toon).unwrap();
        // TOON output should be non-empty and decodable
        assert!(!output.is_empty());
        let decoded: OutputEnvelope<Vec<String>> = decode_envelope_toon(&output).unwrap();
        assert!(decoded.ok);
        assert_eq!(decoded.data.as_ref().unwrap(), &["doc-1", "doc-2"]);
    }

    #[test]
    fn emit_toon_error_envelope() {
        let err = OutputError::new(OutputErrorCode::INVALID_CONFIG, "bad value", 2)
            .with_field("quality_weight");
        let env: OutputEnvelope<()> = OutputEnvelope::error(err, sample_meta("toon"), sample_ts());
        let output = emit_envelope_string(&env, OutputFormat::Toon).unwrap();
        assert!(!output.is_empty());
        let decoded: OutputEnvelope<()> = decode_envelope_toon(&output).unwrap();
        assert!(!decoded.ok);
        assert_eq!(decoded.error.as_ref().unwrap().code, "invalid_config");
    }

    #[test]
    fn emit_toon_with_warnings() {
        let env =
            OutputEnvelope::success(42u32, sample_meta("toon"), sample_ts()).with_warnings(vec![
                OutputWarning::new(OutputWarningCode::DEGRADED_MODE, "quality tier skipped"),
                OutputWarning::new(OutputWarningCode::FAST_ONLY_RESULTS, "fast only"),
            ]);
        let output = emit_envelope_string(&env, OutputFormat::Toon).unwrap();
        let decoded: OutputEnvelope<u32> = decode_envelope_toon(&output).unwrap();
        assert_eq!(decoded.warnings.len(), 2);
        assert_eq!(decoded.warnings[0].code, "degraded_mode");
        assert_eq!(decoded.warnings[1].code, "fast_only_results");
    }

    // ─── JSONL emission ─────────────────────────────────────────────────

    #[test]
    fn emit_jsonl_is_single_line() {
        let env = OutputEnvelope::success("data", sample_meta("jsonl"), sample_ts());
        let output = emit_envelope_string(&env, OutputFormat::Jsonl).unwrap();
        // JSONL: single line ending with \n
        let lines: Vec<&str> = output.trim_end().split('\n').collect();
        assert_eq!(lines.len(), 1, "JSONL must be a single line, got: {output}");
        assert!(output.ends_with('\n'));
        // Should be valid JSON
        let _: OutputEnvelope<String> = serde_json::from_str(lines[0]).unwrap();
    }

    // ─── Stream emission ────────────────────────────────────────────────

    #[test]
    fn emit_stream_frame_jsonl_roundtrip() {
        let frame = sample_stream_frame();
        let output = emit_stream_frame_string(&frame, OutputFormat::Jsonl).unwrap();
        assert!(output.ends_with('\n'));

        let decoded: StreamFrame<Vec<String>> = decode_stream_frame_ndjson(&output).unwrap();
        assert_eq!(decoded, frame);
    }

    #[test]
    fn emit_stream_frame_toon_with_record_separator() {
        let frame = sample_stream_frame();
        let output = emit_stream_frame_string(&frame, OutputFormat::Toon).unwrap();
        let bytes = output.as_bytes();
        assert_eq!(
            bytes.first().copied(),
            Some(TOON_STREAM_RECORD_SEPARATOR_BYTE)
        );
        assert!(output.ends_with('\n'));

        let toon_payload = &output[1..output.len() - 1];
        let decoded: StreamFrame<Vec<String>> = decode_stream_frame_toon(toon_payload).unwrap();
        assert_eq!(decoded, frame);
    }

    #[test]
    fn emit_stream_frame_flushes_each_external_record() {
        let frame = sample_stream_frame();
        for format in [OutputFormat::Jsonl, OutputFormat::Toon] {
            let mut writer = FlushCountingWriter::default();
            emit_stream_frame(&frame, format, &mut writer).expect("emit stream frame");

            assert!(!writer.bytes.is_empty());
            assert_eq!(writer.flushes, 1, "{format} frame must flush exactly once");
        }
    }

    #[test]
    fn emit_stream_frame_rejects_non_stream_format() {
        let frame = sample_stream_frame();
        let err = emit_stream_frame_string(&frame, OutputFormat::Json).unwrap_err();
        assert!(
            err.to_string()
                .contains("stream mode supports only jsonl and toon")
        );
    }

    // ─── Table emission ─────────────────────────────────────────────────

    #[test]
    fn emit_table_success_shows_data() {
        let env = OutputEnvelope::success("hello world", sample_meta("table"), sample_ts())
            .with_warnings(vec![OutputWarning::new("degraded_mode", "degraded")]);
        let output = emit_envelope_string(&env, OutputFormat::Table).unwrap();
        assert!(output.contains("hello world"));
        assert!(output.contains("warning: [degraded_mode]"));
    }

    #[test]
    fn emit_table_search_payload_renders_ranked_hits() {
        let payload = SearchPayload::new(
            "how auth works",
            SearchOutputPhase::Initial,
            2,
            vec![
                SearchHitPayload {
                    rank: 1,
                    path: "src/auth.rs".to_owned(),
                    line: None,
                    score: 0.923,
                    snippet: Some("fn authenticate(token: &str) -> bool".to_owned()),
                    lexical_rank: Some(0),
                    semantic_rank: Some(1),
                    hash_rank: None,
                    in_both_sources: true,
                },
                SearchHitPayload {
                    rank: 2,
                    path: "docs/auth.md".to_owned(),
                    line: None,
                    score: 0.811,
                    snippet: None,
                    lexical_rank: Some(2),
                    semantic_rank: None,
                    hash_rank: None,
                    in_both_sources: false,
                },
            ],
        );
        let env = OutputEnvelope::success(payload, sample_meta("table"), sample_ts());

        let output = emit_envelope_string(&env, OutputFormat::Table).expect("render table");
        assert!(output.contains("PHASE"));
        assert!(output.contains("INITIAL"));
        assert!(output.contains("src/auth.rs"));
        assert!(output.contains("docs/auth.md"));
    }

    #[test]
    fn render_search_table_empty_results_shows_guidance() {
        let payload = SearchPayload::new("auth middleware", SearchOutputPhase::Initial, 0, vec![]);
        let output = render_search_table_with_options(&payload, Some(19), false, 80);
        assert!(output.contains("No results for \"auth middleware\"."));
        assert!(output.contains("checking the index with fsfs status"));
        assert!(output.contains("0 results in 19ms"));
    }

    #[test]
    fn render_search_table_handles_maximum_source_ranks() {
        for (rank, displayed) in [
            (0, 1),
            (usize::MAX - 1, usize::MAX),
            (usize::MAX, usize::MAX),
        ] {
            for hash in [false, true] {
                let mut payload = sample_search_payload();
                payload.hits.truncate(1);
                payload.returned_hits = 1;
                payload.vector_generation_is_hash = hash;
                let hit = &mut payload.hits[0];
                hit.lexical_rank = Some(rank);
                hit.semantic_rank = (!hash).then_some(rank);
                hit.hash_rank = hash.then_some(rank);
                let output = render_search_table_with_options(&payload, None, false, 80);
                let label = if hash { "H" } else { "S" };
                assert!(
                    output.contains(&format!("[L{displayed} {label}{displayed}]")),
                    "source-rank boundary {rank} hash={hash}: {output}"
                );
            }
        }
    }

    #[test]
    fn render_search_table_uses_ansi_when_color_enabled() {
        let payload = SearchPayload::new(
            "auth",
            SearchOutputPhase::Refined,
            1,
            vec![SearchHitPayload {
                rank: 1,
                path: "src/auth.rs".to_owned(),
                line: Some(45),
                score: 0.91,
                snippet: Some("auth middleware validates bearer token".to_owned()),
                lexical_rank: Some(0),
                semantic_rank: Some(0),
                hash_rank: None,
                in_both_sources: true,
            }],
        );
        let output = render_search_table_with_options(&payload, Some(42), true, 80);
        assert!(output.contains("\u{1b}["));
        assert!(output.contains("1 results in 42ms"));
    }

    #[test]
    fn render_search_table_escapes_control_characters_from_indexed_text() {
        let hit = |rank: usize, path: &str, snippet: &str| SearchHitPayload {
            rank,
            path: path.to_owned(),
            line: Some(1),
            score: 0.5,
            snippet: Some(snippet.to_owned()),
            lexical_rank: Some(rank - 1),
            semantic_rank: None,
            hash_rank: None,
            in_both_sources: false,
        };
        let payload = SearchPayload::new(
            "quokka\u{1b}[2J",
            SearchOutputPhase::Refined,
            2,
            vec![
                hit(
                    1,
                    "evil\u{1b}]0;pwned\u{7}\u{1b}[31mRED\u{1b}[0m.md",
                    "quokka\nnotes",
                ),
                hit(
                    2,
                    "new\nline.md",
                    "quokka \u{1b}[2J\u{1b}[31m cleared \u{9b}2J screen",
                ),
            ],
        );
        for color_enabled in [false, true] {
            let output = render_search_table_with_options(&payload, Some(3), color_enabled, 120);
            assert!(!output.contains('\u{7}'), "{output:?}");
            assert!(!output.contains('\u{9b}'), "{output:?}");
            assert!(!output.contains("\u{1b}]0;"), "{output:?}");
            assert!(!output.contains("\u{1b}[2J"), "{output:?}");
            assert!(output.contains(r"evil\u{1b}]0;pwned\u{7}\u{1b}[31mRED\u{1b}[0m.md"));
            assert!(output.contains(r"new\nline.md"));
            if !color_enabled {
                assert!(output.contains(r"new\nline.md:1"));
                assert!(!output.contains('\u{1b}'), "{output:?}");
                // Snippet line breaks still fold into spaces.
                assert!(output.contains("quokka notes"));
            }
        }

        let mut error = OutputError::new(
            OutputErrorCode::INDEX_NOT_FOUND,
            "no index at a\u{1b}]0;x\u{7}b\nrun fsfs index",
            1,
        );
        error.suggestion = Some("Fix\u{1b}[2J it".to_owned());
        let envelope: OutputEnvelope<SearchPayload> =
            OutputEnvelope::error(error, sample_meta("table"), sample_ts());
        let output = emit_envelope_string(&envelope, OutputFormat::Table).expect("render error");
        assert!(
            !output.contains('\u{1b}') && !output.contains('\u{7}'),
            "{output:?}"
        );
        assert!(output.contains("a\\u{1b}]0;x\\u{7}b\nrun fsfs index"));
    }

    #[test]
    fn quality_timeout_table_names_only_the_expired_deadline() {
        let mut payload =
            SearchPayload::new("drain", SearchOutputPhase::RefinementFailed, 0, vec![]);
        payload.quality_timeout = Some(crate::output_schema::QualityTimeoutPayload {
            budget_ms: 500,
            elapsed_ms: 567,
            reason_code: "query.quality.timeout".to_owned(),
        });
        let table = render_search_table_with_options(&payload, Some(600), false, 120);
        assert!(table.contains("567 ms (budget 500 ms)"), "{table}");
        assert!(table.contains("--quality-timeout-ms"), "{table}");
        assert!(!table.contains("--rerank-timeout-ms"), "{table}");
        payload.quality_timeout = None;
        let failed = render_search_table_with_options(&payload, Some(600), false, 120);
        assert!(!failed.contains("--quality-timeout-ms"), "{failed}");
    }

    #[test]
    fn render_search_table_shows_what_reordered_the_page() {
        // A signed fsfs 1.13.1 search for "how to handle a dropped connection".
        // The third and fourth scores both round to zero at table precision.
        let stage: RerankStagePayload = serde_json::from_str(
            r#"{
                "status":"applied", "reason_code":"query.stage.rerank.applied",
                "candidate_budget":30, "reranked_hits":5, "elapsed_ms":20,
                "model":"ms-marco-minilm-l-6-v2",
                "scores":[
                    {"rank":1,"path":"retry.txt","score":0.16281475,"original_rank":1},
                    {"rank":2,"path":"bread.txt","score":0.0000116816445,"original_rank":2},
                    {"rank":3,"path":"garden.txt","score":0.000011261787,"original_rank":5},
                    {"rank":4,"path":"piano.txt","score":0.000011248756,"original_rank":4},
                    {"rank":5,"path":"orbit.txt","score":0.000011223714,"original_rank":3}
                ]
            }"#,
        )
        .unwrap();
        let hits = [
            ("retry.txt", 0.032_787),
            ("bread.txt", 0.031_754),
            ("garden.txt", 0.015_385),
            ("piano.txt", 0.015_873),
            ("orbit.txt", 0.016_129),
        ]
        .into_iter()
        .enumerate()
        .map(|(index, (path, score))| SearchHitPayload {
            rank: index + 1,
            path: path.to_owned(),
            score,
            line: None,
            snippet: None,
            lexical_rank: None,
            semantic_rank: None,
            hash_rank: None,
            in_both_sources: false,
        })
        .collect();
        let mut page = SearchPayload::new(
            "how to handle a dropped connection",
            SearchOutputPhase::Refined,
            5,
            hits,
        );
        page.rerank = Some(stage);
        let table = render_search_table_with_options(&page, Some(80), false, 120);
        assert!(table.contains("Reranked 5 candidates with ms-marco-minilm-l-6-v2 in 20 ms"));
        assert!(
            table.contains("3. garden.txt  rerank=0.000011261787  fused=0.015  [was #5]"),
            "{table}"
        );
        assert!(
            table.contains("4. piano.txt  rerank=0.000011248756  fused=0.016  [was #4]"),
            "{table}"
        );
        assert!(!table.contains("not applied"));
        assert!(!table.contains("--rerank-timeout-ms"));
    }

    #[test]
    fn render_search_table_keeps_unscored_hits_and_rejects_mismatched_scores() {
        let mut page = sample_search_payload();
        let mut stage = RerankStagePayload::skipped("query.stage.rerank.applied", 3);
        stage.status = RerankStageStatus::Applied;
        stage.model = Some("model\x1b[2J\n".to_owned());
        stage.reranked_hits = 1;
        stage.scores.push(crate::output_schema::RerankHitScore {
            rank: 1,
            path: page.hits[0].path.clone(),
            score: 0.625,
            original_rank: 2,
            logit: None,
        });
        page.rerank = Some(stage);
        let table = render_search_table_with_options(&page, None, false, 120);
        assert!(table.contains(r"Reranked 1 candidate with model\u{1b}[2J\n"));
        assert!(!table.contains('\x1b'));
        assert_eq!(table.matches("rerank=").count(), 1);
        assert!(table.contains("login.rs:12  fused=0.811"), "{table}");
        let hit = &page.hits[0];
        let stage = page.rerank.as_mut().unwrap();
        stage.scores[0].rank = 2;
        assert_eq!(render_hit_scores(hit, Some(stage), false), "fused=0.923");
        stage.scores[0].rank = 1;
        stage.scores[0].path = "other.rs".to_owned();
        assert_eq!(render_hit_scores(hit, Some(stage), false), "fused=0.923");
        stage.status = RerankStageStatus::Failed;
        assert_eq!(render_hit_scores(hit, Some(stage), false), "score=0.923");
    }

    #[test]
    fn render_search_table_says_when_a_requested_rerank_was_not_applied() {
        let hit = SearchHitPayload {
            rank: 1,
            path: "src/lib.rs".to_owned(),
            line: Some(1),
            score: 0.5,
            snippet: Some("drain cancelled tasks".to_owned()),
            lexical_rank: Some(0),
            semantic_rank: None,
            hash_rank: None,
            in_both_sources: false,
        };
        let render = |rerank: Option<RerankStagePayload>| {
            let mut payload =
                SearchPayload::new("drain", SearchOutputPhase::Refined, 1, vec![hit.clone()]);
            payload.rerank = rerank;
            render_search_table_with_options(&payload, Some(5), false, 120)
        };

        let mut timed_out = RerankStagePayload::skipped("query.stage.rerank.timeout", 15);
        timed_out.status = RerankStageStatus::Failed;
        timed_out.elapsed_ms = 300;
        let output = render(Some(timed_out));
        assert!(
            output.contains(
                "rerank: not applied (query.stage.rerank.timeout after 300 ms); results keep their fused order"
            ),
            "{output}"
        );
        assert!(output.contains("search.rerank_timeout_ms"), "{output}");
        assert!(output.contains("--rerank-timeout-ms"), "{output}");

        let unavailable = render(Some(RerankStagePayload::skipped(
            "query.stage.rerank.disabled.unavailable",
            15,
        )));
        assert!(unavailable.contains("rerank: not applied"), "{unavailable}");
        assert!(!unavailable.contains("rerank_timeout_ms"), "{unavailable}");
        assert!(
            !unavailable.contains("--rerank-timeout-ms"),
            "{unavailable}"
        );

        let mut applied = RerankStagePayload::skipped("query.stage.rerank.applied", 15);
        applied.status = RerankStageStatus::Applied;
        applied.reranked_hits = 1;
        assert!(!render(Some(applied)).contains("rerank:"));
        assert!(!render(None).contains("rerank:"));
    }

    #[test]
    fn env_var_disables_color_treats_empty_as_true() {
        assert!(truthy_env(""));
        assert!(!truthy_env("0"));
        assert!(!truthy_env("false"));
        assert!(truthy_env("1"));
    }

    #[test]
    fn emit_table_error_shows_code_and_message() {
        let err = OutputError::new("io_error", "disk full", 1);
        let env: OutputEnvelope<()> = OutputEnvelope::error(err, sample_meta("table"), sample_ts());
        let output = emit_envelope_string(&env, OutputFormat::Table).unwrap();
        assert!(output.contains("error: [io_error] disk full"));
    }

    #[test]
    fn emit_table_error_with_field() {
        let err = OutputError::new("invalid_config", "bad", 2).with_field("timeout_ms");
        let env: OutputEnvelope<()> = OutputEnvelope::error(err, sample_meta("table"), sample_ts());
        let output = emit_envelope_string(&env, OutputFormat::Table).unwrap();
        assert!(output.contains("(field: timeout_ms)"));
    }

    #[test]
    fn emit_table_error_shows_suggestion() {
        let err = OutputError::new("model_not_found", "model X not found", 78)
            .with_suggestion("fsfs download-models --model X")
            .with_context("Models are required for semantic search");
        let env: OutputEnvelope<()> = OutputEnvelope::error(err, sample_meta("table"), sample_ts());
        let output = emit_envelope_string(&env, OutputFormat::Table).unwrap();
        assert!(
            output.contains("Fix: fsfs download-models"),
            "table output should include suggestion: {output}"
        );
        assert!(
            output.contains("Models are required"),
            "table output should include context: {output}"
        );
    }

    #[test]
    fn emit_table_error_without_suggestion_unchanged() {
        let err = OutputError::new("cancelled", "cancelled", 130);
        let env: OutputEnvelope<()> = OutputEnvelope::error(err, sample_meta("table"), sample_ts());
        let output = emit_envelope_string(&env, OutputFormat::Table).unwrap();
        assert!(output.contains("error: [cancelled] cancelled"));
        assert!(
            !output.contains("Fix:"),
            "should not show Fix section when no suggestion"
        );
    }

    #[test]
    fn emit_table_shows_duration() {
        let meta = OutputMeta::new("search", "table").with_duration_ms(42);
        let env = OutputEnvelope::success("ok", meta, sample_ts());
        let output = emit_envelope_string(&env, OutputFormat::Table).unwrap();
        assert!(output.contains("(42ms)"));
    }

    // ─── CSV emission ────────────────────────────────────────────────────

    #[test]
    fn emit_csv_search_payload_renders_header_and_rows() {
        let payload = SearchPayload::new(
            "auth middleware",
            SearchOutputPhase::Refined,
            3,
            vec![
                SearchHitPayload {
                    rank: 1,
                    path: "src/auth.rs".to_owned(),
                    line: Some(42),
                    score: 0.9234,
                    snippet: Some("middleware validates bearer tokens".to_owned()),
                    lexical_rank: Some(0),
                    semantic_rank: Some(1),
                    hash_rank: None,
                    in_both_sources: true,
                },
                SearchHitPayload {
                    rank: 2,
                    path: "docs/auth guide.md".to_owned(),
                    line: None,
                    score: 0.811,
                    snippet: Some("quoted \"token\" snippet, with comma".to_owned()),
                    lexical_rank: None,
                    semantic_rank: Some(2),
                    hash_rank: None,
                    in_both_sources: false,
                },
            ],
        );
        let env = OutputEnvelope::success(payload, sample_meta("csv"), sample_ts());
        let output = emit_envelope_string(&env, OutputFormat::Csv).expect("csv output");
        let mut lines = output.lines();
        assert_eq!(
            lines.next().unwrap_or_default(),
            "query,phase,total_candidates,returned_hits,rank,path,line,score,in_both_sources,lexical_rank,semantic_rank,snippet"
        );
        assert!(
            lines.next().unwrap_or_default().contains("auth middleware,refined,3,2,1,src/auth.rs,42,0.923400,true,1,2,middleware validates bearer tokens")
        );
        assert!(lines.next().unwrap_or_default().contains(
            "docs/auth guide.md,,0.811000,false,,3,\"quoted \"\"token\"\" snippet, with comma\""
        ));
    }

    #[test]
    fn emit_csv_hash_payload_names_hash_rank_not_semantic_rank() {
        let payload = SearchPayload::new(
            "ownership",
            SearchOutputPhase::Initial,
            1,
            vec![SearchHitPayload {
                rank: 1,
                path: "src/lib.rs".to_owned(),
                line: None,
                score: 0.4,
                snippet: None,
                lexical_rank: Some(0),
                semantic_rank: Some(1),
                hash_rank: None,
                in_both_sources: true,
            }],
        )
        .with_vector_generation("fnv1a-256", true);
        let env = OutputEnvelope::success(payload, sample_meta("csv"), sample_ts());
        let output = emit_envelope_string(&env, OutputFormat::Csv).expect("csv output");
        let header = output.lines().next().unwrap_or_default();
        assert!(
            header.contains("hash_rank") && !header.contains("semantic_rank"),
            "hash CSV must not label the vector rank semantic: {header}"
        );
    }

    #[test]
    fn emit_csv_error_outputs_error_row() {
        let err = OutputError::new(OutputErrorCode::MODEL_NOT_FOUND, "model missing", 78)
            .with_field("model")
            .with_suggestion("fsfs download-models --model all-MiniLM-L6-v2");
        let env: OutputEnvelope<()> = OutputEnvelope::error(err, sample_meta("csv"), sample_ts());
        let output = emit_envelope_string(&env, OutputFormat::Csv).expect("csv error output");
        let mut lines = output.lines();
        assert_eq!(
            lines.next().unwrap_or_default(),
            "ok,error_code,error_message,error_field,error_suggestion,error_context"
        );
        assert!(
            lines
                .next()
                .unwrap_or_default()
                .contains("false,model_not_found,model missing,model,fsfs download-models --model all-MiniLM-L6-v2,")
        );
    }

    #[test]
    fn emit_csv_non_search_success_payload_outputs_json_cell() {
        let env = OutputEnvelope::success("ok", sample_meta("csv"), sample_ts());
        let output = emit_envelope_string(&env, OutputFormat::Csv).expect("csv output");
        let mut lines = output.lines();
        assert_eq!(lines.next().unwrap_or_default(), "data_json");
        assert_eq!(lines.next().unwrap_or_default(), "\"\"\"ok\"\"\"");
    }

    // ─── JSON/TOON Parity ───────────────────────────────────────────────

    #[test]
    fn json_toon_parity_success_envelope() {
        let env = OutputEnvelope::success(
            vec![
                "result-a".to_string(),
                "result-b".to_string(),
                "result-c".to_string(),
            ],
            OutputMeta::new("search", "json").with_duration_ms(15),
            sample_ts(),
        );
        verify_json_toon_parity(&env).expect("parity should hold for success envelope");
    }

    #[test]
    fn json_toon_parity_error_envelope() {
        let err = OutputError::new(OutputErrorCode::SEARCH_TIMEOUT, "timeout after 50ms", 1);
        let env: OutputEnvelope<()> = OutputEnvelope::error(
            err,
            OutputMeta::new("search", "json").with_duration_ms(50),
            sample_ts(),
        );
        verify_json_toon_parity(&env).expect("parity should hold for error envelope");
    }

    #[test]
    fn json_toon_parity_with_warnings() {
        #[derive(Debug, Clone, Serialize, serde::Deserialize, PartialEq)]
        struct SearchSummary {
            hits: u32,
            scores: Vec<f64>,
        }

        let env = OutputEnvelope::success(
            SearchSummary {
                hits: 42,
                scores: vec![0.9, 0.85, 0.7],
            },
            OutputMeta::new("search", "json")
                .with_duration_ms(33)
                .with_request_id("01JAH9TEST"),
            sample_ts(),
        )
        .with_warnings(vec![
            OutputWarning::new(OutputWarningCode::DEGRADED_MODE, "quality tier skipped"),
            OutputWarning::new(OutputWarningCode::RERANK_SKIPPED, "reranker circuit open"),
        ]);
        verify_json_toon_parity(&env).expect("parity should hold with warnings");
    }

    #[test]
    fn json_toon_parity_empty_data() {
        let env = OutputEnvelope::success(
            Vec::<String>::new(),
            OutputMeta::new("search", "json"),
            sample_ts(),
        );
        verify_json_toon_parity(&env).expect("parity should hold for empty results");
    }

    #[test]
    fn json_toon_parity_with_optional_fields() {
        // Envelope with all optional fields absent
        let env = OutputEnvelope::success(
            "minimal".to_string(),
            OutputMeta::new("status", "json"),
            sample_ts(),
        );
        verify_json_toon_parity(&env).expect("parity should hold with minimal fields");

        // Envelope with all optional fields present
        let env = OutputEnvelope::success(
            "full".to_string(),
            OutputMeta::new("status", "json")
                .with_duration_ms(100)
                .with_request_id("01FULL"),
            sample_ts(),
        )
        .with_warnings(vec![OutputWarning::new(
            "schema_version_newer",
            "v2 detected",
        )]);
        verify_json_toon_parity(&env).expect("parity should hold with all optional fields");
    }

    // ─── meta_for_format ────────────────────────────────────────────────

    #[test]
    fn meta_for_format_sets_format_string() {
        let meta = meta_for_format("search", OutputFormat::Toon);
        assert_eq!(meta.format, "toon");
        assert_eq!(meta.command, "search");

        let meta = meta_for_format("status", OutputFormat::Json);
        assert_eq!(meta.format, "json");
    }

    // ─── Cross-format roundtrip ─────────────────────────────────────────

    #[test]
    fn json_and_toon_produce_same_typed_envelope() {
        let env = OutputEnvelope::success(
            vec![1u32, 2, 3, 4, 5],
            OutputMeta::new("search", "json").with_duration_ms(7),
            sample_ts(),
        );

        let json_str = emit_envelope_string(&env, OutputFormat::Json).unwrap();
        let toon_str = emit_envelope_string(&env, OutputFormat::Toon).unwrap();

        // Decode both via typed deserialization
        let json_env: OutputEnvelope<Vec<u32>> = serde_json::from_str(&json_str).unwrap();
        let toon_env: OutputEnvelope<Vec<u32>> = decode_envelope_toon(&toon_str).unwrap();

        // Compare structural fields (timestamps may differ in representation)
        assert_eq!(json_env.ok, toon_env.ok);
        assert_eq!(json_env.v, toon_env.v);
        assert_eq!(json_env.data, toon_env.data);
        assert_eq!(json_env.meta.command, toon_env.meta.command);
        assert_eq!(json_env.meta.duration_ms, toon_env.meta.duration_ms);
    }

    #[test]
    fn jsonl_and_json_produce_same_decoded_value() {
        let env =
            OutputEnvelope::success("same-data", OutputMeta::new("search", "json"), sample_ts());

        let expected_text = emit_envelope_string(&env, OutputFormat::Json).unwrap();
        let line_mode_text = emit_envelope_string(&env, OutputFormat::Jsonl).unwrap();

        let expected_value: serde_json::Value = serde_json::from_str(&expected_text).unwrap();
        let line_mode_value: serde_json::Value =
            serde_json::from_str(line_mode_text.trim()).unwrap();

        assert_eq!(
            expected_value, line_mode_value,
            "JSON and JSONL decoded values must match"
        );
    }

    // ─── render_search_table_for_cli ────────────────────────────────────

    fn sample_search_payload() -> SearchPayload {
        SearchPayload::new(
            "how does auth work",
            SearchOutputPhase::Refined,
            3,
            vec![
                SearchHitPayload {
                    rank: 1,
                    path: "src/auth/middleware.rs".to_owned(),
                    line: Some(45),
                    score: 0.923,
                    snippet: Some("JWT validation middleware checks Bearer token".to_owned()),
                    lexical_rank: Some(0),
                    semantic_rank: Some(1),
                    hash_rank: None,
                    in_both_sources: true,
                },
                SearchHitPayload {
                    rank: 2,
                    path: "src/auth/login.rs".to_owned(),
                    line: Some(12),
                    score: 0.811,
                    snippet: Some("Login handler with bcrypt password hashing".to_owned()),
                    lexical_rank: Some(2),
                    semantic_rank: None,
                    hash_rank: None,
                    in_both_sources: false,
                },
                SearchHitPayload {
                    rank: 3,
                    path: "docs/auth.md".to_owned(),
                    line: None,
                    score: 0.421,
                    snippet: None,
                    lexical_rank: None,
                    semantic_rank: Some(3),
                    hash_rank: None,
                    in_both_sources: false,
                },
            ],
        )
    }

    #[test]
    fn render_search_table_for_cli_no_color_strips_ansi() {
        let payload = sample_search_payload();
        let output = render_search_table_for_cli(&payload, Some(42), true);
        assert!(
            !output.contains("\u{1b}["),
            "no_color=true must strip all ANSI escapes: {output}"
        );
        assert!(output.contains("REFINED"));
        assert!(output.contains("src/auth/middleware.rs"));
        assert!(output.contains("0.923"));
        assert!(output.contains("3 results in 42ms"));
    }

    #[test]
    fn render_search_table_for_cli_includes_source_badges() {
        let payload = sample_search_payload();
        let output = render_search_table_for_cli(&payload, Some(10), true);
        assert!(output.contains("[both]"), "hit in both sources: {output}");
        assert!(output.contains("[lexical]"), "lexical-only hit: {output}");
        assert!(output.contains("[semantic]"), "semantic-only hit: {output}");
    }

    #[test]
    fn render_search_table_does_not_badge_hash_hits_as_semantic() {
        let payload = SearchPayload::new(
            "ownership",
            SearchOutputPhase::Initial,
            2,
            vec![
                SearchHitPayload {
                    rank: 1,
                    path: "src/lib.rs".to_owned(),
                    line: None,
                    score: 0.4,
                    snippet: None,
                    lexical_rank: Some(0),
                    semantic_rank: Some(0),
                    hash_rank: None,
                    in_both_sources: true,
                },
                SearchHitPayload {
                    rank: 2,
                    path: "src/hash.rs".to_owned(),
                    line: None,
                    score: 0.2,
                    snippet: None,
                    lexical_rank: None,
                    semantic_rank: Some(1),
                    hash_rank: None,
                    in_both_sources: false,
                },
            ],
        )
        .with_vector_generation("fnv1a-256", true);
        let output = render_search_table_for_cli(&payload, Some(2), true);
        assert!(
            output.contains("[lexical+hash]") && output.contains("[hash control]"),
            "hash vector ranks must not use the semantic badge: {output}"
        );
        assert!(
            !output.contains("[semantic]") && !output.contains("[both]"),
            "hash control must not share the semantic badges: {output}"
        );
        assert!(
            output.contains("[L1 H1]"),
            "hash overlap ranks must not print S: {output}"
        );
        assert!(
            !output.contains("[L1 S1]") && !output.contains(" S1]") && !output.contains(" S2]"),
            "hash control must not use the semantic rank letter: {output}"
        );
    }

    #[test]
    fn render_search_table_for_cli_shows_score_gradient() {
        let payload = SearchPayload::new(
            "test scores",
            SearchOutputPhase::Initial,
            3,
            vec![
                SearchHitPayload {
                    rank: 1,
                    path: "high.rs".to_owned(),
                    line: None,
                    score: 0.923,
                    snippet: None,
                    lexical_rank: Some(0),
                    semantic_rank: None,
                    hash_rank: None,
                    in_both_sources: false,
                },
                SearchHitPayload {
                    rank: 2,
                    path: "medium.rs".to_owned(),
                    line: None,
                    score: 0.65,
                    snippet: None,
                    lexical_rank: None,
                    semantic_rank: Some(0),
                    hash_rank: None,
                    in_both_sources: false,
                },
                SearchHitPayload {
                    rank: 3,
                    path: "low.rs".to_owned(),
                    line: None,
                    score: 0.32,
                    snippet: None,
                    lexical_rank: None,
                    semantic_rank: Some(1),
                    hash_rank: None,
                    in_both_sources: false,
                },
            ],
        );
        let output = render_search_table_with_options(&payload, Some(5), true, 100);
        // High score (>= 0.8) gets green (code 32)
        assert!(
            output.contains("\u{1b}[32m0.923"),
            "high score should be green: {output}"
        );
        // Medium score (>= 0.5 but < 0.8) gets yellow (code 33)
        assert!(
            output.contains("\u{1b}[33m0.650"),
            "medium score should be yellow: {output}"
        );
        // Low score (< 0.5) gets red (code 31)
        assert!(
            output.contains("\u{1b}[31m0.320"),
            "low score should be red: {output}"
        );
    }

    #[test]
    fn render_search_table_for_cli_highlights_query_terms_in_snippet() {
        let payload = SearchPayload::new(
            "bearer token",
            SearchOutputPhase::Initial,
            1,
            vec![SearchHitPayload {
                rank: 1,
                path: "src/auth.rs".to_owned(),
                line: None,
                score: 0.9,
                snippet: Some("validates bearer token from header".to_owned()),
                lexical_rank: Some(0),
                semantic_rank: Some(0),
                hash_rank: None,
                in_both_sources: true,
            }],
        );
        let output = render_search_table_with_options(&payload, Some(5), true, 100);
        // Query terms "bearer" and "token" should be highlighted with bold yellow
        assert!(
            output.contains("\u{1b}[1;33mbearer\u{1b}[0m"),
            "query term 'bearer' should be highlighted: {output}"
        );
        assert!(
            output.contains("\u{1b}[1;33mtoken\u{1b}[0m"),
            "query term 'token' should be highlighted: {output}"
        );
    }

    #[test]
    fn render_search_table_for_cli_appends_the_hit_line() {
        let payload = SearchPayload::new(
            "test",
            SearchOutputPhase::Initial,
            2,
            vec![
                SearchHitPayload {
                    rank: 1,
                    path: "src/lib.rs".to_owned(),
                    line: Some(42),
                    score: 0.75,
                    snippet: None,
                    lexical_rank: Some(0),
                    semantic_rank: None,
                    hash_rank: None,
                    in_both_sources: false,
                },
                // A file named like a location is a path, not a line.
                SearchHitPayload {
                    rank: 2,
                    path: "notes:7".to_owned(),
                    line: None,
                    score: 0.5,
                    snippet: None,
                    lexical_rank: Some(1),
                    semantic_rank: None,
                    hash_rank: None,
                    in_both_sources: false,
                },
            ],
        );
        let output = render_search_table_with_options(&payload, Some(1), true, 100);
        assert!(
            output.contains("\u{1b}[1;36msrc/lib.rs\u{1b}[0m:\u{1b}[32m42\u{1b}[0m"),
            "line number should follow the path in green: {output}"
        );
        assert!(
            output.contains("\u{1b}[1;36mnotes:7\u{1b}[0m"),
            "a path is printed whole: {output}"
        );
        let plain = render_search_table_with_options(&payload, Some(1), false, 100);
        assert!(plain.contains("  1. src/lib.rs:42  score="), "{plain}");
        assert!(plain.contains("  2. notes:7  score="), "{plain}");
    }

    #[test]
    fn render_search_table_for_cli_empty_shows_guidance() {
        let payload = SearchPayload::new("obscure query", SearchOutputPhase::Initial, 0, vec![]);
        let output = render_search_table_for_cli(&payload, Some(3), true);
        assert!(output.contains("No results for \"obscure query\"."));
        assert!(output.contains("fsfs status"));
        assert!(output.contains("0 results in 3ms"));
    }

    #[test]
    fn render_search_table_for_cli_truncates_long_snippets() {
        let long_snippet = "a".repeat(200);
        let payload = SearchPayload::new(
            "test",
            SearchOutputPhase::Initial,
            1,
            vec![SearchHitPayload {
                rank: 1,
                path: "src/long.rs".to_owned(),
                line: None,
                score: 0.8,
                snippet: Some(long_snippet),
                lexical_rank: None,
                semantic_rank: Some(0),
                hash_rank: None,
                in_both_sources: false,
            }],
        );
        // Narrow width to force truncation (width 60 means snippet_width = max(60-34, 32) = 32)
        let output = render_search_table_with_options(&payload, Some(1), false, 60);
        assert!(
            output.contains('…'),
            "long snippet should be truncated with ellipsis: {output}"
        );
    }

    /// The table preview shows a query word even when the snippet holds it
    /// past the cut: the preview then opens a few words before it.
    #[test]
    fn focused_preview_brings_the_first_query_word_into_view() {
        let terms = ["rrf".to_owned(), "fusion".to_owned()];
        let snippet = "Criterion, criterion_group, criterion_main};\n use \
                       frankensearch_core::types::{ScoreSource, ScoredResult, VectorHit}; \
                       use frankensearch_fusion::rrf::{ RrfConfig, rrf_fuse_with_graph }";
        let preview = focused_preview(snippet, &terms, 66);
        assert!(preview.starts_with('…'), "{preview}");
        assert!(preview.contains("frankensearch_fusion::rrf"), "{preview}");
        assert!(preview.chars().count() <= 66, "{preview}");
        // Four words of context fit in a quarter of the width.
        assert!(preview.starts_with("…VectorHit}; use"), "{preview}");

        // A word inside the cut keeps the head preview; whitespace is folded.
        let near = "the rrf  fusion\nstep then a long tail of unrelated words that runs on";
        assert_eq!(
            focused_preview(near, &terms, 40),
            "the rrf fusion step then a long tail of…"
        );
        // No query word: the head, exactly as before.
        let none = "nothing here matches the query at all, and it keeps going on";
        assert_eq!(
            focused_preview(none, &terms, 30),
            truncate_for_width(none, 30)
        );
        // A two-letter term inside `token` does not steer the window.
        let short = ["to".to_owned(), "quantize".to_owned()];
        let late = "token tokenizer tokens token stream tokens again and again then quantize";
        let preview = focused_preview(late, &short, 32);
        assert!(preview.contains("quantize"), "{preview}");
        // Short snippets are untouched.
        assert_eq!(focused_preview("fusion", &terms, 32), "fusion");
    }

    #[test]
    fn render_search_table_names_hash_generation_and_skip_reason() {
        let payload = SearchPayload::new(
            "ownership",
            SearchOutputPhase::Initial,
            1,
            vec![SearchHitPayload {
                rank: 1,
                path: "src/lib.rs".to_owned(),
                line: None,
                score: 0.1,
                snippet: None,
                lexical_rank: None,
                semantic_rank: Some(0),
                hash_rank: None,
                in_both_sources: false,
            }],
        )
        .with_skip_reason("non_semantic_fast_embedder_vector_control")
        .with_vector_generation("fnv1a-256", true);
        let output = render_search_table_for_cli(&payload, Some(2), true);
        assert!(
            output.contains("fnv1a-256") && output.contains("hash control"),
            "search table must name the hash generation: {output}"
        );
        assert!(
            output.contains("non_semantic_fast_embedder_vector_control"),
            "search table must surface skip_reason: {output}"
        );
    }

    #[test]
    fn render_search_table_names_a_missing_vector_generation() {
        let payload = SearchPayload::new("ownership", SearchOutputPhase::Initial, 0, Vec::new())
            .with_skip_reason("no_vector_index");
        let output = render_search_table_for_cli(&payload, Some(2), true);
        assert!(
            output.contains("vector generation: (none)") && output.contains("class=missing"),
            "search table must name an absent generation: {output}"
        );
        assert!(
            output.contains("no_vector_index"),
            "search table must surface skip_reason: {output}"
        );
    }

    #[test]
    fn render_search_table_for_cli_phase_labels_correct() {
        for (phase, expected) in [
            (SearchOutputPhase::Initial, "INITIAL"),
            (SearchOutputPhase::Refined, "REFINED"),
            (SearchOutputPhase::RefinementFailed, "REFINEMENT_FAILED"),
        ] {
            let payload = SearchPayload::new("q", phase, 0, vec![]);
            let output = render_search_table_for_cli(&payload, Some(1), true);
            assert!(
                output.contains(expected),
                "phase {expected} not found in: {output}"
            );
        }
    }
}
