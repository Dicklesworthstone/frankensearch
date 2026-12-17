//! Versioned JSON output schema and forward/backward compatibility contract.
//!
//! This module defines the machine-consumable JSON envelope emitted by fsfs in
//! `--format json`, `--format jsonl`, and `--format toon` modes. Every response
//! wraps its payload in an [`OutputEnvelope`] that provides:
//!
//! - **Schema version**: integer `v` field for version negotiation.
//! - **Success/error bifurcation**: `ok` boolean, with `data` or `error` present.
//! - **Stable error codes**: [`OutputErrorCode`] constants that map 1:1 from
//!   [`SearchError`] variants.
//! - **Field optionality**: explicit [`FieldPresence`] descriptors for every
//!   envelope field.
//! - **Compatibility mode**: [`CompatibilityMode`] controls whether unknown
//!   fields are rejected (strict) or ignored (lenient).
//!
//! # Compatibility Contract
//!
//! - **Same major version**: Fields may be added but never removed or renamed.
//!   Optional fields may become required, but required fields never become
//!   optional. Enum variants may be added but never removed.
//! - **Major version bump**: Breaking changes (field removal, rename, type
//!   change) require incrementing [`OUTPUT_SCHEMA_VERSION`]. Consumers in
//!   [`CompatibilityMode::Lenient`] should tolerate unknown fields from newer
//!   minor schema revisions within the same major version.
//! - **Deprecation window**: Deprecated fields carry a `since` version and
//!   optional `removed_in` version. They remain present (possibly null) until
//!   the `removed_in` version.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::io;

use frankensearch_core::{SearchError, SearchResult};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use crate::degradation_advisor::DegradationAdvice;
use crate::evidence::{ValidationResult, ValidationViolation};

const SUBSYSTEM: &str = "fsfs_output_schema";

// ─── Schema Version ─────────────────────────────────────────────────────────

/// Current output schema version. Incremented on breaking changes.
pub const OUTPUT_SCHEMA_VERSION: u32 = 1;

/// Minimum schema version that consumers in lenient mode should accept.
pub const OUTPUT_SCHEMA_MIN_SUPPORTED: u32 = 1;
const KNOWN_OUTPUT_FORMATS: &[&str] = &["table", "json", "jsonl", "csv", "toon"];

// ─── Compatibility Mode ─────────────────────────────────────────────────────

/// Controls how a consumer should interpret the output schema.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CompatibilityMode {
    /// Consumer rejects unknown fields and requires exact version match.
    /// Use for CI pipelines and regression suites.
    Strict,
    /// Consumer ignores unknown fields and accepts any version >= `min_supported`.
    /// Use for interactive tooling and forward-compatible consumers.
    #[default]
    Lenient,
}

impl fmt::Display for CompatibilityMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Strict => write!(f, "strict"),
            Self::Lenient => write!(f, "lenient"),
        }
    }
}

// ─── Output Envelope ────────────────────────────────────────────────────────

/// Top-level JSON envelope wrapping every fsfs CLI response.
///
/// # Invariants
///
/// - `ok == true` implies `data` is `Some` and `error` is `None`.
/// - `ok == false` implies `error` is `Some` and `data` is `None`.
/// - `v` is always [`OUTPUT_SCHEMA_VERSION`].
/// - `ts` is always RFC 3339 UTC.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OutputEnvelope<T> {
    /// Schema version (always [`OUTPUT_SCHEMA_VERSION`]).
    pub v: u32,
    /// RFC 3339 UTC timestamp of response generation.
    pub ts: String,
    /// Whether the operation completed successfully.
    pub ok: bool,
    /// Success payload. Present when `ok == true`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data: Option<T>,
    /// Error payload. Present when `ok == false`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<OutputError>,
    /// Non-fatal warnings (e.g., degraded mode, deprecated fields).
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub warnings: Vec<OutputWarning>,
    /// Request metadata (command, format, timing).
    pub meta: OutputMeta,
}

impl<T> OutputEnvelope<T> {
    /// Create a success envelope.
    #[must_use]
    pub fn success(data: T, meta: OutputMeta, ts: impl Into<String>) -> Self {
        Self {
            v: OUTPUT_SCHEMA_VERSION,
            ts: ts.into(),
            ok: true,
            data: Some(data),
            error: None,
            warnings: Vec::new(),
            meta,
        }
    }

    /// Create an error envelope.
    #[must_use]
    pub fn error(error: OutputError, meta: OutputMeta, ts: impl Into<String>) -> Self {
        Self {
            v: OUTPUT_SCHEMA_VERSION,
            ts: ts.into(),
            ok: false,
            data: None,
            error: Some(error),
            warnings: Vec::new(),
            meta,
        }
    }

    /// Attach warnings to the envelope.
    #[must_use]
    pub fn with_warnings(mut self, warnings: Vec<OutputWarning>) -> Self {
        self.warnings = warnings;
        self
    }
}

/// Encode an output envelope into TOON text via `toon-format`.
///
/// The envelope is projected through JSON first so TOON carries exactly the
/// values the JSON formats do.
///
/// # Errors
///
/// Returns `SearchError::SubsystemError` when JSON projection or TOON
/// encoding fails.
pub fn encode_envelope_toon<T>(envelope: &OutputEnvelope<T>) -> SearchResult<String>
where
    T: Serialize,
{
    let value = serde_json::to_value(envelope).map_err(|source| SearchError::SubsystemError {
        subsystem: SUBSYSTEM,
        source: Box::new(io::Error::other(format!(
            "failed to project output envelope to JSON value: {source}"
        ))),
    })?;

    toon_format::encode_default(&value).map_err(|source| SearchError::SubsystemError {
        subsystem: SUBSYSTEM,
        source: Box::new(io::Error::other(format!(
            "failed to encode output envelope as TOON: {source}"
        ))),
    })
}

/// Decode TOON text into an output envelope via `toon-format`.
///
/// # Errors
///
/// Returns `SearchError::SubsystemError` when TOON decoding or JSON-to-envelope
/// deserialization fails.
pub fn decode_envelope_toon<T>(input: &str) -> SearchResult<OutputEnvelope<T>>
where
    T: DeserializeOwned,
{
    let value = toon_format::decode_default::<serde_json::Value>(input).map_err(|source| {
        SearchError::SubsystemError {
            subsystem: SUBSYSTEM,
            source: Box::new(io::Error::other(format!(
                "failed to decode TOON output envelope: {source}"
            ))),
        }
    })?;

    serde_json::from_value(value).map_err(|source| SearchError::SubsystemError {
        subsystem: SUBSYSTEM,
        source: Box::new(io::Error::other(format!(
            "failed to deserialize TOON payload into output envelope: {source}"
        ))),
    })
}

// ─── Output Error ───────────────────────────────────────────────────────────

/// Structured error object with a machine-stable code.
///
/// Error codes are drawn from [`OutputErrorCode`] constants and map 1:1
/// from [`SearchError`] variants.
///
/// The optional `suggestion` and `context` fields follow the three-part
/// error message pattern: (1) what happened (`message`), (2) why it
/// matters (`context`), (3) what to do about it (`suggestion`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OutputError {
    /// Machine-stable error code (`snake_case`, never changes within a major version).
    pub code: String,
    /// Human-readable error message. May change across versions.
    pub message: String,
    /// The field that caused the error (for validation/config errors).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub field: Option<String>,
    /// Suggested CLI exit code.
    pub exit_code: i32,
    /// Actionable suggestion for how to fix the error.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub suggestion: Option<String>,
    /// Additional context explaining why the error matters.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context: Option<String>,
    /// Canonical semantic recovery advice from independently probed readiness
    /// or a typed terminal failure. Unobserved readiness remains unresolved.
    /// Deserialized JSON remains untrusted diagnostic data and is never an
    /// executable recovery capability.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recovery_plan: Option<serde_json::Value>,
    /// Typed native publication and delivery outcome. A committed or uncertain
    /// mutation must retain its recovery receipt independently of semantic
    /// readiness advice. Deserialized diagnostics confer no recovery authority.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub authority_publication: Option<serde_json::Value>,
}

#[derive(Debug)]
struct ReportedOutputError(OutputError);

impl std::fmt::Display for ReportedOutputError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("fsfs output already owns this error")
    }
}

impl std::error::Error for ReportedOutputError {}

/// Retain an error's exit and recovery fields after its stream has emitted a
/// terminal, or its writer has failed and must not receive another record.
#[must_use]
pub fn mark_output_reported(error: OutputError) -> SearchError {
    SearchError::SubsystemError {
        subsystem: "fsfs.output.reported",
        source: Box::new(ReportedOutputError(error)),
    }
}

/// Recover a stream-owned error without replaying or rendering another record.
#[must_use]
pub fn reported_output_error(error: &SearchError) -> Option<&OutputError> {
    match error {
        SearchError::SubsystemError { source, .. } => source
            .downcast_ref::<ReportedOutputError>()
            .map(|reported| &reported.0),
        _ => None,
    }
}

impl OutputError {
    /// Create a new output error.
    #[must_use]
    pub fn new(code: impl Into<String>, message: impl Into<String>, exit_code: i32) -> Self {
        Self {
            code: code.into(),
            message: message.into(),
            field: None,
            exit_code,
            suggestion: None,
            context: None,
            recovery_plan: None,
            authority_publication: None,
        }
    }

    /// Attach a field path to this error.
    #[must_use]
    pub fn with_field(mut self, field: impl Into<String>) -> Self {
        self.field = Some(field.into());
        self
    }

    /// Attach an actionable fix suggestion.
    #[must_use]
    pub fn with_suggestion(mut self, suggestion: impl Into<String>) -> Self {
        self.suggestion = Some(suggestion.into());
        self
    }

    /// Attach explanatory context about why this error matters.
    #[must_use]
    pub fn with_context(mut self, context: impl Into<String>) -> Self {
        self.context = Some(context.into());
        self
    }
}

// ─── Output Warning ────────────────────────────────────────────────────────

/// Non-fatal warning attached to a response.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OutputWarning {
    /// Machine-stable warning code (`snake_case`).
    pub code: String,
    /// Human-readable warning message.
    pub message: String,
}

impl OutputWarning {
    /// Create a new output warning.
    #[must_use]
    pub fn new(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            code: code.into(),
            message: message.into(),
        }
    }
}

// ─── Output Meta ────────────────────────────────────────────────────────────

/// Request metadata embedded in every output envelope.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OutputMeta {
    /// Command that produced this response (e.g., "search", "status").
    pub command: String,
    /// Output format used (e.g., "json", "jsonl", "toon").
    pub format: String,
    /// Wall-clock duration of the operation in milliseconds.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub duration_ms: Option<u64>,
    /// Unique request ID for correlation (ULID format when available).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub request_id: Option<String>,
}

impl OutputMeta {
    /// Create metadata for a command.
    #[must_use]
    pub fn new(command: impl Into<String>, format: impl Into<String>) -> Self {
        Self {
            command: command.into(),
            format: format.into(),
            duration_ms: None,
            request_id: None,
        }
    }

    /// Attach a duration.
    #[must_use]
    pub const fn with_duration_ms(mut self, ms: u64) -> Self {
        self.duration_ms = Some(ms);
        self
    }

    /// Attach a request ID.
    #[must_use]
    pub fn with_request_id(mut self, id: impl Into<String>) -> Self {
        self.request_id = Some(id.into());
        self
    }
}

// ─── Search Payload ────────────────────────────────────────────────────────

/// Progressive search phase for CLI output payloads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SearchOutputPhase {
    Initial,
    Refined,
    RefinementFailed,
}

impl fmt::Display for SearchOutputPhase {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Initial => write!(f, "initial"),
            Self::Refined => write!(f, "refined"),
            Self::RefinementFailed => write!(f, "refinement_failed"),
        }
    }
}

/// One ranked search hit inside a [`SearchPayload`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchHitPayload {
    pub rank: usize,
    pub path: String,
    /// 1-based line of the file on disk where the snippet's first query word
    /// sits. Absent without a snippet or when the file no longer holds it.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub line: Option<u32>,
    pub score: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub snippet: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub lexical_rank: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub semantic_rank: Option<usize>,
    /// Rank in the hash-control vector list. Never set together with
    /// `semantic_rank`: a hash generation is not a semantic source.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub hash_rank: Option<usize>,
    pub in_both_sources: bool,
}

/// Durable Quill generation visible to a fresh process.
///
/// This block deliberately reports published cross-process freshness, never
/// process-local Delta visibility.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndexFreshnessPayload {
    pub published_generation: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_publish_unix: Option<i64>,
    pub live_writer: bool,
    pub degraded: bool,
    pub quarantined_segments: usize,
    pub estimated_missing_docs: u64,
    pub unknown_missing_doc_segments: usize,
}

/// Stable zero-signal reason codes observed by each semantic tier. Expanded
/// queries may observe multiple reasons in one tier.
pub type SemanticZeroSignals = BTreeMap<String, BTreeSet<String>>;

/// Search payload embedded in `OutputEnvelope::data` for `fsfs search <query>`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchPayload {
    pub query: String,
    pub phase: SearchOutputPhase,
    pub total_candidates: usize,
    pub returned_hits: usize,
    pub hits: Vec<SearchHitPayload>,
    /// Present when an executed semantic tier classified an empty result.
    #[serde(skip_serializing_if = "BTreeMap::is_empty", default)]
    pub zero_signal: SemanticZeroSignals,
    #[serde(skip_serializing_if = "BTreeMap::is_empty", default)]
    pub degradation_advice: BTreeMap<String, DegradationAdvice>,
    /// Canonical recovery plans for observed stage failures, keyed by stage
    /// and stable reason code. Each plan describes the keyed lane, not the
    /// aggregate response's semantic coverage. Independent fast/quality
    /// failures remain separate when progressive or expanded results combine.
    /// Values are serialized core `RecoveryPlan`s; decoded wire/cache JSON
    /// remains diagnostic data, never an executable recovery capability.
    #[serde(skip_serializing_if = "BTreeMap::is_empty", default)]
    pub recovery_plans: BTreeMap<String, serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub index_freshness: Option<IndexFreshnessPayload>,
    /// Why the semantic lane did not fully participate, when that is known.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub skip_reason: Option<String>,
    /// Actual planner evidence, shared across hits and retained on replay.
    /// A stage can be enabled here and still fail during execution.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub execution_plan: Option<crate::explanation_payload::SearchPlanEvidence>,
    /// Published embedder identity for the searched primary FSVI tier.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub vector_generation_id: Option<String>,
    /// True when that identity is a hash/fnv control artifact.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub vector_generation_is_hash: bool,
    /// Outcome of the opt-in cross-encoder rerank stage for this phase.
    /// Present only when the caller asked for the stage (`search.rerank` /
    /// `--rerank`), so consumers can tell "not requested" from "skipped".
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub rerank: Option<RerankStagePayload>,
    /// Tier evidence for refined or quality-only search. Carried through
    /// caches and query serving so a later explain uses the policy that ran.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub semantic_blend: Option<SemanticBlendPayload>,
    /// Raw lexical evidence retained for the same explanation after cache reuse.
    #[serde(skip_serializing_if = "BTreeMap::is_empty", default)]
    pub lexical_scores: BTreeMap<String, f32>,
    /// Vector scores supplied to fusion and additive priors for returned hits.
    #[serde(skip_serializing_if = "BTreeMap::is_empty", default)]
    pub score_evidence: BTreeMap<String, SearchHitScoreEvidence>,
    /// Hits appended after the RRF head whose retained score is raw BM25.
    /// A later quality promotion removes the hit from this set.
    #[serde(skip_serializing_if = "BTreeSet::is_empty", default)]
    pub lexical_fallback_tail: BTreeSet<String>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub quality_timeout: Option<QualityTimeoutPayload>,
    /// `search --explain`: per returned hit path, the ranking that
    /// `fsfs explain R<n>` prints for it. Filled only when asked; retained
    /// daemon replies preserve the explanation from the reader that searched.
    #[serde(skip_serializing_if = "BTreeMap::is_empty", default)]
    pub explanations: BTreeMap<String, crate::explanation_payload::RankingExplanation>,
    /// Why requested explanation details were unavailable. Kept with the
    /// ranking so forwarding and streaming cannot silently discard a warning.
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub explanation_warnings: Vec<OutputWarning>,
}

/// Observed ranking inputs retained through server and cache replay.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct SearchHitScoreEvidence {
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub semantic_score: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub hash_score: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub prior_boost: Option<f64>,
}

/// A quality deadline expires after Initial. Backend shutdown may take longer
/// because an already-running synchronous model call must be joined.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QualityTimeoutPayload {
    pub budget_ms: u64,
    pub elapsed_ms: u64,
    pub reason_code: String,
}

/// One present tier's input and contribution to the ranked semantic score.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SemanticTierScore {
    /// Non-finite inputs have no representable raw score; normalization still
    /// follows the library's finite fallback policy.
    pub raw_score: Option<f32>,
    /// Score after the tier's normalization, or the raw score for quality-only search.
    pub normalized_score: f32,
    pub weight: f32,
}

/// Semantic scores for a returned document, before lexical fusion/reranking.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SemanticBlendHit {
    pub path: String,
    pub score: f32,
    pub fast: Option<SemanticTierScore>,
    pub quality: Option<SemanticTierScore>,
}

/// Score evidence for the returned refined head or quality-only results.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SemanticBlendPayload {
    pub quality_weight: f32,
    pub fast_embedder: String,
    pub quality_embedder: String,
    pub hits: Vec<SemanticBlendHit>,
}

/// Status of the cross-encoder rerank stage inside a [`SearchPayload`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RerankStageStatus {
    /// The head was re-scored and reordered by the cross-encoder.
    Applied,
    /// The stage did not run; `reason_code` says why.
    Skipped,
    /// The cross-encoder failed; the fused order was kept.
    Failed,
}

/// Cross-encoder score for one reranked hit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RerankHitScore {
    /// Final 1-based rank after reranking.
    pub rank: usize,
    pub path: String,
    /// Sigmoid-activated relevance score in `[0, 1]`.
    pub score: f32,
    /// 1-based rank the hit held before reranking.
    pub original_rank: usize,
    /// Raw pre-sigmoid cross-encoder logit, when the backend reported a
    /// finite one. Absent for a non-finite logit (scored as `0.0`).
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub logit: Option<f32>,
}

/// Outcome of the cross-encoder rerank stage for one search phase.
///
/// Hits keep their fused fields; the rerank evidence lives here so the hit
/// schema stays stable for consumers that never asked for the stage.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RerankStagePayload {
    pub status: RerankStageStatus,
    /// Planner or runtime reason code (`query.stage.rerank.*`).
    pub reason_code: String,
    /// Head depth the plan allowed the stage to re-score.
    pub candidate_budget: usize,
    /// Hits that actually received a cross-encoder score.
    pub reranked_hits: usize,
    pub elapsed_ms: u64,
    /// Cross-encoder model identity, when the stage ran.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub model: Option<String>,
    /// Scores for the reranked head in final rank order.
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub scores: Vec<RerankHitScore>,
}

impl RerankStagePayload {
    /// Look up this page hit in the scored head, which can be shorter or longer
    /// than the page. Never attribute another path's score to a displayed hit.
    #[must_use]
    pub(crate) fn score_for_hit(&self, hit: &SearchHitPayload) -> Option<&RerankHitScore> {
        if self.status != RerankStageStatus::Applied || hit.rank > self.reranked_hits {
            return None;
        }
        self.scores.get(hit.rank.checked_sub(1)?).filter(|row| {
            row.rank == hit.rank
                && row.path == hit.path
                && (1..=self.candidate_budget).contains(&row.original_rank)
                && (0.0..=1.0).contains(&row.score)
        })
    }

    /// A stage that did not run, with the planner or runtime reason.
    #[must_use]
    pub fn skipped(reason_code: impl Into<String>, candidate_budget: usize) -> Self {
        Self {
            status: RerankStageStatus::Skipped,
            reason_code: reason_code.into(),
            candidate_budget,
            reranked_hits: 0,
            elapsed_ms: 0,
            model: None,
            scores: Vec::new(),
        }
    }
}

impl SearchPayload {
    #[must_use]
    pub fn new(
        query: impl Into<String>,
        phase: SearchOutputPhase,
        total_candidates: usize,
        hits: Vec<SearchHitPayload>,
    ) -> Self {
        let returned_hits = hits.len();
        Self {
            query: query.into(),
            phase,
            total_candidates,
            returned_hits,
            hits,
            zero_signal: BTreeMap::new(),
            degradation_advice: BTreeMap::new(),
            recovery_plans: BTreeMap::new(),
            index_freshness: None,
            skip_reason: None,
            execution_plan: None,
            vector_generation_id: None,
            vector_generation_is_hash: false,
            rerank: None,
            semantic_blend: None,
            lexical_scores: BTreeMap::new(),
            score_evidence: BTreeMap::new(),
            lexical_fallback_tail: BTreeSet::new(),
            quality_timeout: None,
            explanations: BTreeMap::new(),
            explanation_warnings: Vec::new(),
        }
    }

    /// Record why the semantic lane was skipped or is a control path.
    #[must_use]
    pub fn with_skip_reason(mut self, reason: impl Into<String>) -> Self {
        self.skip_reason = Some(reason.into());
        self
    }

    /// Bind the published vector generation that produced these hits.
    #[must_use]
    pub fn with_vector_generation(mut self, id: impl Into<String>, is_hash: bool) -> Self {
        self.vector_generation_id = Some(id.into());
        self.vector_generation_is_hash = is_hash;
        self.remap_hash_control_ranks();
        self
    }

    /// Move vector ranks off `semantic_rank` when this payload is hash control.
    pub fn remap_hash_control_ranks(&mut self) {
        if !self.vector_generation_is_hash {
            return;
        }
        for hit in &mut self.hits {
            if hit.hash_rank.is_none() {
                hit.hash_rank = hit.semantic_rank.take();
            } else {
                hit.semantic_rank = None;
            }
        }
    }

    #[must_use]
    pub fn with_degradation_advice(
        mut self,
        advice: impl IntoIterator<Item = DegradationAdvice>,
    ) -> Self {
        self.degradation_advice = advice
            .into_iter()
            .map(|item| (item.reason_code.clone(), item))
            .collect();
        self
    }

    #[must_use]
    pub const fn with_index_freshness(mut self, freshness: IndexFreshnessPayload) -> Self {
        self.index_freshness = Some(freshness);
        self
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.hits.is_empty()
    }
}

// ─── Stable Error Codes ─────────────────────────────────────────────────────

/// Machine-stable error code constants for JSON output.
///
/// These map 1:1 from [`SearchError`] variants
/// and are guaranteed to remain stable within a major schema version. Consumers
/// should match on these codes, never on the `message` field.
pub struct OutputErrorCode;

impl OutputErrorCode {
    /// Embedding model is not available.
    pub const EMBEDDER_UNAVAILABLE: &str = "embedder_unavailable";
    /// Embedding inference failed (transient).
    pub const EMBEDDING_FAILED: &str = "embedding_failed";
    /// Model files not found.
    pub const MODEL_NOT_FOUND: &str = "model_not_found";
    /// Model files exist but failed to load.
    pub const MODEL_LOAD_FAILED: &str = "model_load_failed";
    /// An embedding producer did not supply a verifiable canonical space identity.
    pub const UNVERIFIABLE_REMOTE_SPACE: &str = "unverifiable_remote_space";
    /// Vector index file is corrupted.
    pub const INDEX_CORRUPTED: &str = "index_corrupted";
    /// Index file version mismatch.
    pub const INDEX_VERSION_MISMATCH: &str = "index_version_mismatch";
    /// Query vector dimension does not match index.
    pub const DIMENSION_MISMATCH: &str = "dimension_mismatch";
    /// Vector index file not found.
    pub const INDEX_NOT_FOUND: &str = "index_not_found";
    /// Query string could not be parsed.
    pub const QUERY_PARSE_ERROR: &str = "query_parse_error";
    /// Search phase exceeded its time budget.
    pub const SEARCH_TIMEOUT: &str = "search_timeout";
    /// Federated search got insufficient shard responses.
    pub const FEDERATED_INSUFFICIENT: &str = "federated_insufficient_responses";
    /// Reranking model is not available.
    pub const RERANKER_UNAVAILABLE: &str = "reranker_unavailable";
    /// Reranking inference failed (transient).
    pub const RERANK_FAILED: &str = "rerank_failed";
    /// I/O error during file operations.
    pub const IO_ERROR: &str = "io_error";
    /// Configuration value is invalid.
    pub const INVALID_CONFIG: &str = "invalid_config";
    /// File hash mismatch (corrupted download).
    pub const HASH_MISMATCH: &str = "hash_mismatch";
    /// Operation cancelled via structured concurrency.
    pub const CANCELLED: &str = "cancelled";
    /// Embedding queue is full (backpressure).
    pub const QUEUE_FULL: &str = "queue_full";
    /// Optional subsystem error (storage, durability, fts5).
    pub const SUBSYSTEM_ERROR: &str = "subsystem_error";
    /// Durability feature is not compiled in.
    pub const DURABILITY_DISABLED: &str = "durability_disabled";
    /// Unknown or unclassified error.
    pub const INTERNAL: &str = "internal_error";
}

/// All stable error codes for enumeration and validation.
pub const ALL_OUTPUT_ERROR_CODES: &[&str] = &[
    OutputErrorCode::EMBEDDER_UNAVAILABLE,
    OutputErrorCode::EMBEDDING_FAILED,
    OutputErrorCode::MODEL_NOT_FOUND,
    OutputErrorCode::MODEL_LOAD_FAILED,
    OutputErrorCode::UNVERIFIABLE_REMOTE_SPACE,
    OutputErrorCode::INDEX_CORRUPTED,
    OutputErrorCode::INDEX_VERSION_MISMATCH,
    OutputErrorCode::DIMENSION_MISMATCH,
    OutputErrorCode::INDEX_NOT_FOUND,
    OutputErrorCode::QUERY_PARSE_ERROR,
    OutputErrorCode::SEARCH_TIMEOUT,
    OutputErrorCode::FEDERATED_INSUFFICIENT,
    OutputErrorCode::RERANKER_UNAVAILABLE,
    OutputErrorCode::RERANK_FAILED,
    OutputErrorCode::IO_ERROR,
    OutputErrorCode::INVALID_CONFIG,
    OutputErrorCode::HASH_MISMATCH,
    OutputErrorCode::CANCELLED,
    OutputErrorCode::QUEUE_FULL,
    OutputErrorCode::SUBSYSTEM_ERROR,
    OutputErrorCode::DURABILITY_DISABLED,
    OutputErrorCode::INTERNAL,
];

// ─── Warning Codes ──────────────────────────────────────────────────────────

/// Machine-stable warning code constants.
pub struct OutputWarningCode;

impl OutputWarningCode {
    /// Search operated in degraded mode (e.g., quality tier skipped).
    pub const DEGRADED_MODE: &str = "degraded_mode";
    /// A deprecated field was accessed or emitted.
    pub const DEPRECATED_FIELD: &str = "deprecated_field";
    /// Reranking was skipped (circuit open or fast-only mode).
    pub const RERANK_SKIPPED: &str = "rerank_skipped";
    /// Results are from the fast (initial) phase only.
    pub const FAST_ONLY_RESULTS: &str = "fast_only_results";
    /// Embedding fell back to hash embedder.
    pub const HASH_FALLBACK: &str = "hash_fallback";
    /// Search ran without a published vector generation.
    pub const NO_VECTOR_INDEX: &str = "no_vector_index";
    /// Indexing preserved durable artifacts but left semantic rows deferred.
    pub const SEMANTIC_INDEX_DEFERRED: &str = "semantic_index_deferred";
    /// Fast semantic indexing is complete; the pressure override deferred quality.
    pub const QUALITY_INDEX_DEFERRED: &str = "quality_index_deferred";
    /// Schema version is newer than consumer expects.
    pub const SCHEMA_NEWER: &str = "schema_version_newer";
    /// `explain` could not split the BM25 score by query term (the lexical
    /// index is missing, or no longer scores the result as the search did),
    /// so the lexical component has no `terms`; the raw score and RRF
    /// contribution are real.
    pub const BM25_STATS_UNAVAILABLE: &str = "bm25_stats_unavailable";
    /// `search --explain` returned its hits without explanations because the
    /// search saved no explanation context for them (the message says why).
    pub const EXPLANATION_UNAVAILABLE: &str = "explanation_unavailable";
}

/// All stable warning codes for enumeration.
pub const ALL_OUTPUT_WARNING_CODES: &[&str] = &[
    OutputWarningCode::DEGRADED_MODE,
    OutputWarningCode::DEPRECATED_FIELD,
    OutputWarningCode::RERANK_SKIPPED,
    OutputWarningCode::FAST_ONLY_RESULTS,
    OutputWarningCode::HASH_FALLBACK,
    OutputWarningCode::NO_VECTOR_INDEX,
    OutputWarningCode::SEMANTIC_INDEX_DEFERRED,
    OutputWarningCode::QUALITY_INDEX_DEFERRED,
    OutputWarningCode::SCHEMA_NEWER,
    OutputWarningCode::BM25_STATS_UNAVAILABLE,
    OutputWarningCode::EXPLANATION_UNAVAILABLE,
];

// ─── Field Optionality ──────────────────────────────────────────────────────

/// Describes the presence contract for a field within the output schema.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FieldPresence {
    /// Field is always present and non-null.
    Required,
    /// Field may be absent or null.
    Optional,
    /// Field is present only when a condition holds (e.g., "ok == true").
    ConditionalOn(&'static str),
    /// Field is deprecated: still emitted but scheduled for removal.
    Deprecated {
        /// Schema version when deprecation was announced.
        since: u32,
        /// Schema version when the field will be removed (if known).
        removed_in: Option<u32>,
    },
}

impl fmt::Display for FieldPresence {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Required => write!(f, "required"),
            Self::Optional => write!(f, "optional"),
            Self::ConditionalOn(cond) => write!(f, "conditional({cond})"),
            Self::Deprecated { since, removed_in } => {
                write!(f, "deprecated(since=v{since}")?;
                if let Some(v) = removed_in {
                    write!(f, ", removed_in=v{v}")?;
                }
                write!(f, ")")
            }
        }
    }
}

/// Describes a single field in the output schema for introspection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FieldDescriptor {
    /// Dot-separated field path (e.g., "`meta.duration_ms`").
    pub name: &'static str,
    /// Presence contract.
    pub presence: FieldPresence,
    /// Human-readable description of the field.
    pub description: &'static str,
}

/// Field descriptors for the top-level output envelope.
pub const ENVELOPE_FIELDS: &[FieldDescriptor] = &[
    FieldDescriptor {
        name: "v",
        presence: FieldPresence::Required,
        description: "Schema version integer",
    },
    FieldDescriptor {
        name: "ts",
        presence: FieldPresence::Required,
        description: "RFC 3339 UTC timestamp",
    },
    FieldDescriptor {
        name: "ok",
        presence: FieldPresence::Required,
        description: "Whether the operation succeeded",
    },
    FieldDescriptor {
        name: "data",
        presence: FieldPresence::ConditionalOn("ok == true"),
        description: "Success payload",
    },
    FieldDescriptor {
        name: "error",
        presence: FieldPresence::ConditionalOn("ok == false"),
        description: "Error payload",
    },
    FieldDescriptor {
        name: "warnings",
        presence: FieldPresence::Optional,
        description: "Non-fatal warnings (omitted when empty)",
    },
    FieldDescriptor {
        name: "meta",
        presence: FieldPresence::Required,
        description: "Request metadata",
    },
    FieldDescriptor {
        name: "meta.command",
        presence: FieldPresence::Required,
        description: "Command name that produced this response",
    },
    FieldDescriptor {
        name: "meta.format",
        presence: FieldPresence::Required,
        description: "Output format used",
    },
    FieldDescriptor {
        name: "meta.duration_ms",
        presence: FieldPresence::Optional,
        description: "Wall-clock operation duration in milliseconds",
    },
    FieldDescriptor {
        name: "meta.request_id",
        presence: FieldPresence::Optional,
        description: "Unique request correlation ID (ULID)",
    },
    FieldDescriptor {
        name: "error.code",
        presence: FieldPresence::ConditionalOn("ok == false"),
        description: "Machine-stable error code",
    },
    FieldDescriptor {
        name: "error.message",
        presence: FieldPresence::ConditionalOn("ok == false"),
        description: "Human-readable error message",
    },
    FieldDescriptor {
        name: "error.field",
        presence: FieldPresence::Optional,
        description: "Field that caused a validation/config error",
    },
    FieldDescriptor {
        name: "error.exit_code",
        presence: FieldPresence::ConditionalOn("ok == false"),
        description: "Suggested CLI exit code",
    },
];

// ─── SearchError → OutputError ──────────────────────────────────────────────

/// Fixed local admission cause shared with the bounded public projection.
///
/// Arbitrary provider reasons remain private. Only this exact cause, paired
/// with a local vector-generation producer, proves a stored revision mismatch.
pub(crate) const VECTOR_PRODUCER_REVISION_MISMATCH_REASON: &str = "the stored vector producer revision does not match the active embedder or a verified compatible historical adapter; re-run `fsfs index --full` with the verified model to rebuild this index";

#[must_use]
pub(crate) fn is_vector_producer_revision_mismatch(error: &SearchError) -> bool {
    matches!(
        error,
        SearchError::UnverifiableRemoteSpace { producer, reason }
            if matches!(
                producer.as_str(),
                "fsfs.vector_generation" | "fsfs.quality_vector_generation"
            ) && reason == VECTOR_PRODUCER_REVISION_MISMATCH_REASON
    )
}

/// Map a [`SearchError`] to its stable output
/// error code string.
#[must_use]
pub const fn error_code_for(err: &frankensearch_core::SearchError) -> &'static str {
    use frankensearch_core::SearchError;
    match err {
        SearchError::EmbedderUnavailable { .. } => OutputErrorCode::EMBEDDER_UNAVAILABLE,
        SearchError::EmbeddingFailed { .. } => OutputErrorCode::EMBEDDING_FAILED,
        SearchError::ModelNotFound { .. } => OutputErrorCode::MODEL_NOT_FOUND,
        SearchError::ModelLoadFailed { .. } => OutputErrorCode::MODEL_LOAD_FAILED,
        SearchError::UnverifiableRemoteSpace { .. } => OutputErrorCode::UNVERIFIABLE_REMOTE_SPACE,
        SearchError::IndexCorrupted { .. } => OutputErrorCode::INDEX_CORRUPTED,
        SearchError::IndexVersionMismatch { .. } => OutputErrorCode::INDEX_VERSION_MISMATCH,
        SearchError::DimensionMismatch { .. } => OutputErrorCode::DIMENSION_MISMATCH,
        SearchError::IndexNotFound { .. } | SearchError::IndexCandidatesNotFound { .. } => {
            OutputErrorCode::INDEX_NOT_FOUND
        }
        SearchError::QueryParseError { .. } => OutputErrorCode::QUERY_PARSE_ERROR,
        SearchError::SearchTimeout { .. } => OutputErrorCode::SEARCH_TIMEOUT,
        SearchError::FederatedInsufficientResponses { .. } => {
            OutputErrorCode::FEDERATED_INSUFFICIENT
        }
        SearchError::RerankerUnavailable { .. } => OutputErrorCode::RERANKER_UNAVAILABLE,
        SearchError::RerankFailed { .. } => OutputErrorCode::RERANK_FAILED,
        SearchError::Io(_) => OutputErrorCode::IO_ERROR,
        SearchError::InvalidConfig { .. } => OutputErrorCode::INVALID_CONFIG,
        SearchError::HashMismatch { .. } => OutputErrorCode::HASH_MISMATCH,
        SearchError::Cancelled { .. } => OutputErrorCode::CANCELLED,
        SearchError::QueueFull { .. } => OutputErrorCode::QUEUE_FULL,
        SearchError::SubsystemError { .. } => OutputErrorCode::SUBSYSTEM_ERROR,
        SearchError::DurabilityDisabled => OutputErrorCode::DURABILITY_DISABLED,
    }
}

/// Map a [`SearchError`] to its suggested
/// exit code.
#[must_use]
pub const fn exit_code_for(err: &frankensearch_core::SearchError) -> i32 {
    use crate::adapters::cli::exit_code;
    use frankensearch_core::SearchError;
    match err {
        SearchError::InvalidConfig { .. } | SearchError::QueryParseError { .. } => {
            exit_code::USAGE_ERROR
        }
        SearchError::EmbedderUnavailable { .. }
        | SearchError::ModelNotFound { .. }
        | SearchError::ModelLoadFailed { .. }
        | SearchError::UnverifiableRemoteSpace { .. } => exit_code::MODEL_UNAVAILABLE,
        SearchError::Cancelled { .. } => exit_code::INTERRUPTED,
        _ => exit_code::RUNTIME_ERROR,
    }
}

/// Convert a [`SearchError`] into a structured
/// [`OutputError`] with actionable suggestion and context.
///
/// Opaque provider, model-load, reranker, I/O and subsystem sources are never
/// formatted for public output. The typed storage-admission cause carries its
/// own bounded operator message. Original errors remain available to local
/// callers through `SearchError`. The outer failure class and bounded
/// model label/path are reported here. This is not a redactor for arbitrary
/// caller-authored `OutputError` values or the other structured diagnostic fields.
#[must_use]
pub fn output_error_from(err: &frankensearch_core::SearchError) -> OutputError {
    if let Some(reported) = reported_output_error(err) {
        return reported.clone();
    }
    use frankensearch_core::SearchError;

    if let SearchError::SubsystemError { source, .. } = err {
        if let Some(operation) =
            source.downcast_ref::<crate::runtime::authority_recovery::AuthorityOperationError>()
        {
            return operation.output_error();
        }
        if let Some(delivery) =
            source.downcast_ref::<crate::runtime::authority_delete::CommittedDeleteDeliveryError>()
        {
            return delivery.output_error();
        }
        if let Some(publication) =
            source.downcast_ref::<frankensearch::native_ann::NativePublicationError>()
        {
            let action = match publication.publication() {
                "committed" => {
                    "The mutation committed. Inspect its saved receipt and current selection before any further mutation."
                }
                "unknown" => "Reconcile the saved authority receipt before retrying the mutation.",
                _ => {
                    "The mutation did not commit. Admit the current selection before preparing a new attempt."
                }
            };
            let suggestion = publication.recovery_receipt().map_or_else(
                || action.to_owned(),
                |path| {
                    format!(
                        "{action} Recovery receipt: {}",
                        crate::adapters::format_emitter::terminal_safe(&path.to_string_lossy()),
                    )
                },
            );
            // This concrete type formats only bounded protocol codes. Its
            // arbitrary infrastructure source remains outside public output.
            let mut output = OutputError::new(
                OutputErrorCode::SUBSYSTEM_ERROR,
                publication.to_string(),
                exit_code_for(err),
            )
            .with_suggestion(suggestion);
            output.authority_publication = Some(publication.report());
            return output;
        }
    }

    let code = error_code_for(err);
    let exit = exit_code_for(err);
    let message = match err {
        // Do not format first and truncate later: Display is arbitrary code,
        // can allocate without bounds, and can expose private provider bodies.
        SearchError::EmbeddingFailed { model, .. } => format!(
            "Embedding inference failed for {}.",
            bounded_public_model_id(model)
        ),
        SearchError::ModelLoadFailed { .. } => {
            "The selected model failed to load. Verify its artifacts and build support.".to_owned()
        }
        SearchError::RerankFailed { model, .. } => format!(
            "Reranking inference failed for {}.",
            bounded_public_model_id(model)
        ),
        SearchError::Io(error) => format!("I/O operation failed ({:?}).", error.kind()),
        SearchError::SubsystemError { .. } => {
            crate::runtime::storage_admission::storage_admission_message(err)
                .unwrap_or_else(|| "A search subsystem failed.".to_owned())
        }
        SearchError::UnverifiableRemoteSpace { .. }
            if is_vector_producer_revision_mismatch(err) =>
        {
            "The stored vector producer revision does not match the active embedder or a \
             verified compatible historical adapter."
                .to_owned()
        }
        SearchError::UnverifiableRemoteSpace { producer, .. } => format!(
            "Embedding space from {} is unverifiable. Refuse semantic comparison; require a \
             producer-authenticated immutable identity, or use a verified local embedder or \
             lexical fallback.",
            bounded_public_producer(producer)
        ),
        // The library wording names `index_documents()` and a data-dir variable
        // a CLI user never meets; the suggestion carries the `fsfs index` step.
        SearchError::IndexNotFound { path } => format!("No index found at {}", path.display()),
        SearchError::IndexCandidatesNotFound { paths } => format!(
            "No index found at any of: {}",
            paths
                .iter()
                .map(|path| path.display().to_string())
                .collect::<Vec<_>>()
                .join(", ")
        ),
        // The library Display recommends TwoTierConfig, which the CLI does not expose.
        SearchError::SearchTimeout {
            elapsed_ms,
            budget_ms,
        } => format!("Search timed out after {elapsed_ms} ms (budget {budget_ms} ms)."),
        // Keep the established structured/local diagnostics unchanged. Spell
        // out the remaining variants so adding another opaque source requires
        // an explicit public-output decision instead of inheriting Display.
        SearchError::EmbedderUnavailable { .. }
        | SearchError::ModelNotFound { .. }
        | SearchError::IndexCorrupted { .. }
        | SearchError::IndexVersionMismatch { .. }
        | SearchError::DimensionMismatch { .. }
        | SearchError::QueryParseError { .. }
        | SearchError::FederatedInsufficientResponses { .. }
        | SearchError::RerankerUnavailable { .. }
        | SearchError::InvalidConfig { .. }
        | SearchError::HashMismatch { .. }
        | SearchError::Cancelled { .. }
        | SearchError::QueueFull { .. }
        | SearchError::DurabilityDisabled => err.to_string(),
    };

    let field = match err {
        SearchError::InvalidConfig { field, .. } => Some(field.clone()),
        _ => None,
    };

    OutputError {
        code: code.to_owned(),
        message,
        field,
        exit_code: exit,
        suggestion: suggestion_for_error(err),
        context: context_for_error(err),
        recovery_plan: None,
        authority_publication: None,
    }
}

/// Whether an `InvalidConfig` field names a setting a config file can set:
/// it lies under one of `FsfsConfig`'s top-level sections (`search.`, ...).
fn names_config_setting(field: &str) -> bool {
    let Some((section, _)) = field.split_once('.') else {
        return false;
    };
    serde_json::to_value(crate::config::FsfsConfig::default()).is_ok_and(|config| {
        config
            .get(section)
            .is_some_and(serde_json::Value::is_object)
    })
}

/// Return an actionable fix suggestion for a [`SearchError`].
///
/// Each suggestion tells the user exactly what command to run or
/// environment variable to set in order to resolve the error.
#[must_use]
fn suggestion_for_error(err: &frankensearch_core::SearchError) -> Option<String> {
    use frankensearch_core::SearchError;

    match err {
        SearchError::EmbedderUnavailable { model, .. } => Some(format!(
            "Inspect the exact cause: fsfs doctor --format json\n\
             List supported model ids: fsfs download-models --list\n\
             If embedder support is compiled out, install a build with the matching feature; downloading files alone cannot enable it.\n\
             If the model artifact is missing, network recovery (explicit): fsfs download-models --model {model}\n\
             Verify the selected cache: fsfs download-models --model {model} --verify\n\
             Offline recovery: set FRANKENSEARCH_MODEL_DIR to a pre-provisioned, verified model cache, then run the verification command.",
            model = bounded_public_model_id(model),
        )),
        SearchError::ModelNotFound { name } => Some(format!(
            "List supported model ids: fsfs download-models --list\n\
             Network recovery (explicit): fsfs download-models --model {name}\n\
             Verify the selected cache: fsfs download-models --model {name} --verify\n\
             Offline recovery: set FRANKENSEARCH_MODEL_DIR to a pre-provisioned, verified model cache, then run the verification command.\n\
             Run fsfs doctor --format json before retrying semantic search.",
            name = bounded_public_model_id(name),
        )),
        SearchError::ModelLoadFailed { path, .. } => Some(format!(
            "The model artifact at {} failed to load.\n\
             List configured model ids: fsfs download-models --list\n\
             Network recovery (replace MODEL_ID with the selected id): fsfs download-models --model MODEL_ID --force\n\
             Verify the replacement: fsfs download-models --model MODEL_ID --verify\n\
             Offline recovery: replace the affected entry in FRANKENSEARCH_MODEL_DIR with an approved, verified local copy.\n\
             Run fsfs doctor --format json before retrying semantic search.",
            bounded_public_model_path(path)
        )),
        SearchError::UnverifiableRemoteSpace { .. }
            if is_vector_producer_revision_mismatch(err) =>
        {
            Some(
                "Use the original verified producer or a release that certifies this stored revision.\n\
                 To keep the current producer, rebuild from the original source: \
                 fsfs index <source-directory> --full --index-dir <index-dir>.\n\
                 For append-batch indexes without source files, replay the retained documents \
                 into a fresh index.\n\
                 Installing model files alone does not update stored vector identities."
                    .to_owned(),
            )
        }
        SearchError::UnverifiableRemoteSpace { producer, .. } => Some(format!(
            "The embedding producer {:?} did not prove its canonical model identity.\n\
             Configure a producer-authenticated immutable identity, or select a verified local embedder or lexical-only mode.\n\
             Rebuild the semantic index only when intentionally changing its canonical embedding identity.",
            bounded_public_producer(producer)
        )),
        SearchError::IndexNotFound { path } => Some(format!(
            "Run: fsfs index <directory>\n\
             Expected index at: {}",
            path.display()
        )),
        SearchError::IndexCandidatesNotFound { paths } => {
            let searched = paths
                .iter()
                .map(|path| format!("  - {}", path.display()))
                .collect::<Vec<_>>()
                .join("\n");
            Some(format!(
                "Run: fsfs index <directory>\n\
                 No vector index exists at any searched path:\n{searched}"
            ))
        }
        SearchError::IndexCorrupted { path, .. } => Some(format!(
            "Run: fsfs index --force <directory>\n\
             This will rebuild the index at: {}",
            path.display()
        )),
        SearchError::IndexVersionMismatch { expected, found } => Some(format!(
            "The index was built with format v{found} but this version of fsfs expects v{expected}.\n\
             Run: fsfs index --force <directory> to rebuild."
        )),
        SearchError::DimensionMismatch { expected, found } => Some(format!(
            "The index was built with {expected}-dim embeddings but the current embedder produces {found}-dim vectors.\n\
             Run: fsfs index --force <directory> to rebuild with the current embedder."
        )),
        // `cli.*` fields name command-line arguments, which no config file sets.
        SearchError::InvalidConfig { field, reason, .. } if field.starts_with("cli.") => {
            Some(format!(
                "Check the command line.\n\
                 {reason}\n\
                 Run: fsfs help"
            ))
        }
        SearchError::InvalidConfig { field, reason, .. } if names_config_setting(field) => {
            Some(format!(
                "Check the '{field}' setting in your configuration.\n\
                 {reason}\n\
                 Check the file passed to --config, or .frankensearch/config.toml in the project. \
                 The user file is $XDG_CONFIG_HOME/frankensearch/config.toml \
                 or ~/.config/frankensearch/config.toml when XDG_CONFIG_HOME is unset."
            ))
        }
        // Inputs and runtime state (an append-batch line, update metadata, an
        // index generation) are not settings; no config file fixes them.
        SearchError::InvalidConfig { reason, .. } => Some(reason.clone()),
        SearchError::Io(_) => Some(
            "Check file permissions and available disk space.\n\
             Explicit model downloads require space in the selected model cache; search indices vary by corpus size."
                .to_owned(),
        ),
        // A search whose quality stage runs out of time still returns its
        // fast results; an error here means the whole operation had no answer.
        SearchError::SearchTimeout { budget_ms, .. } => Some(format!(
            "The operation stopped at its {budget_ms} ms budget.\n\
             Retry when the host is less busy. For quality searches, use a larger `--quality-timeout-ms` value.\n\
             Inspect the configured deadline with `fsfs config get search.quality_timeout_ms`."
        )),
        SearchError::HashMismatch { path, .. } => Some(format!(
            "The file at {} may be corrupted or tampered with.\n\
             Re-download: fsfs download-models --force",
            path.display()
        )),
        SearchError::QueueFull { capacity, .. } => Some(format!(
            "The embedding queue is at capacity ({capacity}).\n\
             Wait for current jobs to complete or increase queue capacity in config."
        )),
        SearchError::DurabilityDisabled => Some(
            "Enable the 'durability' feature: cargo install frankensearch-fsfs --features durability"
                .to_owned(),
        ),
        SearchError::RerankerUnavailable { .. } => Some(
            "Enable the 'rerank' feature: cargo install frankensearch-fsfs --features rerank\n\
             Or use --no-rerank to skip reranking."
                .to_owned(),
        ),
        SearchError::SubsystemError { source, .. } if is_stale_lexical_schema(source.as_ref()) => {
            Some(
                "This index was written by an older fsfs whose keyword index format differs.\n\
                 Run: fsfs index <directory> to rebuild it."
                    .to_owned(),
            )
        }
        _ => None,
    }
}

/// Whether an error chain carries Quill's schema mismatch: a keyword index
/// published by an fsfs whose lexical schema (analyzers) differs from this one.
fn is_stale_lexical_schema(error: &(dyn std::error::Error + 'static)) -> bool {
    let mut current = Some(error);
    // Inspect at most 64 typed nodes, including the first. Custom Error::source
    // implementations may cycle; reporting an error must not loop indefinitely.
    // This bounds traversal, not execution inside an arbitrary source() method.
    for _ in 0..64 {
        let Some(error) = current else {
            return false;
        };
        if matches!(
            error.downcast_ref::<frankensearch_quill::KeeperError>(),
            Some(frankensearch_quill::KeeperError::SchemaMismatch { .. })
        ) {
            return true;
        }
        // io::Error::source can skip the wrapped error itself. Inspect that
        // typed payload before its source, without rendering either of them.
        current = error
            .downcast_ref::<io::Error>()
            .and_then(io::Error::get_ref)
            .map(|inner| inner as &(dyn std::error::Error + 'static))
            .or_else(|| error.source());
    }
    false
}

fn bounded_public_model_path(path: &std::path::Path) -> &str {
    path.to_str()
        .filter(|text| {
            !text.is_empty()
                && text.len() <= 1_024
                && !text.chars().any(|ch| {
                    ch.is_control()
                        || matches!(ch, '\u{2028}'..='\u{202e}' | '\u{2066}'..='\u{2069}')
                })
        })
        .unwrap_or("<redacted-model-path>")
}

fn bounded_public_producer(producer: &str) -> &str {
    if !producer.is_empty()
        && producer.len() <= 128
        && producer
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'))
    {
        producer
    } else {
        "<redacted-embedding-producer>"
    }
}

fn bounded_public_model_id(model: &str) -> &str {
    if model.len() <= 128
        && model
            .bytes()
            .next()
            .is_some_and(|byte| byte.is_ascii_alphanumeric())
        && model
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'/'))
    {
        model
    } else {
        "MODEL_ID"
    }
}

/// Return explanatory context about why a [`SearchError`] matters.
#[must_use]
fn context_for_error(err: &frankensearch_core::SearchError) -> Option<String> {
    use frankensearch_core::SearchError;

    match err {
        SearchError::EmbedderUnavailable { .. } => Some(
            "Without an embedding model, semantic search is unavailable. \
             Hash embeddings are a control, not a semantic substitute. Lexical (keyword) \
             search may still work if a lexical index exists."
                .to_owned(),
        ),
        SearchError::ModelNotFound { .. } => Some(
            "fsfs does not acquire a missing model implicitly. Semantic search stays \
             unavailable until the operator explicitly downloads the model or selects a \
             pre-provisioned verified cache, the model loads successfully, and the semantic \
             index is compatible."
                .to_owned(),
        ),
        SearchError::ModelLoadFailed { .. } => Some(
            "A model that fails verification or its load self-test must not serve semantic \
             queries. Reacquiring the artifact is explicit; semantic readiness additionally \
             requires a successful load and a compatible index."
                .to_owned(),
        ),
        SearchError::UnverifiableRemoteSpace { .. }
            if is_vector_producer_revision_mismatch(err) =>
        {
            Some(
                "Producer revisions include adapter implementation details and can change across \
                 upgrades even when the canonical embedding space is unchanged. This stored \
                 revision has no verified compatibility admission for the active embedder, so \
                 semantic reads and appends are refused."
                    .to_owned(),
            )
        }
        SearchError::UnverifiableRemoteSpace { .. } => Some(
            "Vectors from an unidentified embedding space cannot be compared safely. \
             Lexical results remain usable, but semantic search must stay unavailable until \
             both the query embedder and index generation prove the same canonical identity."
                .to_owned(),
        ),
        SearchError::IndexNotFound { .. } | SearchError::IndexCandidatesNotFound { .. } => Some(
            "No search index exists yet. You need to index a directory of files \
             before you can search."
                .to_owned(),
        ),
        SearchError::IndexCorrupted { .. } => Some(
            "A corrupted index will produce incorrect or missing results. \
             Rebuilding with --force creates a fresh index from source files."
                .to_owned(),
        ),
        SearchError::DimensionMismatch { .. } => Some(
            "The index was built with a different embedder than the one currently configured. \
             Rebuild the index to match the active embedder."
                .to_owned(),
        ),
        SearchError::HashMismatch { .. } => Some(
            "File integrity verification failed. This can happen after network errors \
             during download or disk corruption."
                .to_owned(),
        ),
        _ => None,
    }
}

// ─── Schema Validation ──────────────────────────────────────────────────────

/// Validate an output envelope against the schema contract.
///
/// Checks:
/// 1. `v` matches [`OUTPUT_SCHEMA_VERSION`] (or is within range for lenient mode).
/// 2. `ts` is non-empty.
/// 3. `ok == true` implies `data.is_some()` and `error.is_none()`.
/// 4. `ok == false` implies `error.is_some()` and `data.is_none()`.
/// 5. Error code, if present, is a recognized stable code.
/// 6. `meta.command` and `meta.format` are non-empty.
/// 7. In strict mode, `meta.format` must be a canonical known format label.
#[must_use]
pub fn validate_envelope<T>(
    envelope: &OutputEnvelope<T>,
    mode: CompatibilityMode,
) -> ValidationResult {
    let mut violations = Vec::new();
    validate_schema_version(envelope, mode, &mut violations);
    validate_timestamp(envelope, &mut violations);
    validate_envelope_shape(envelope, &mut violations);
    validate_error_code(envelope, &mut violations);
    validate_meta_fields(envelope, mode, &mut violations);

    ValidationResult {
        valid: violations.is_empty(),
        violations,
    }
}

fn validate_schema_version<T>(
    envelope: &OutputEnvelope<T>,
    mode: CompatibilityMode,
    violations: &mut Vec<ValidationViolation>,
) {
    match mode {
        CompatibilityMode::Strict => {
            if envelope.v != OUTPUT_SCHEMA_VERSION {
                push_violation(
                    violations,
                    "v",
                    "output.schema_version.mismatch",
                    format!(
                        "expected schema version {OUTPUT_SCHEMA_VERSION}, found {}",
                        envelope.v
                    ),
                );
            }
        }
        CompatibilityMode::Lenient => {
            if envelope.v < OUTPUT_SCHEMA_MIN_SUPPORTED {
                push_violation(
                    violations,
                    "v",
                    "output.schema_version.too_old",
                    format!(
                        "schema version {} is below minimum supported {OUTPUT_SCHEMA_MIN_SUPPORTED}",
                        envelope.v
                    ),
                );
            }
        }
    }
}

fn validate_timestamp<T>(envelope: &OutputEnvelope<T>, violations: &mut Vec<ValidationViolation>) {
    if envelope.ts.is_empty() {
        push_violation(
            violations,
            "ts",
            "output.timestamp.empty",
            "timestamp must be non-empty RFC 3339 UTC",
        );
    }
}

fn validate_envelope_shape<T>(
    envelope: &OutputEnvelope<T>,
    violations: &mut Vec<ValidationViolation>,
) {
    if envelope.ok {
        if envelope.data.is_none() {
            push_violation(
                violations,
                "data",
                "output.data.missing_on_success",
                "data must be present when ok == true",
            );
        }
        if envelope.error.is_some() {
            push_violation(
                violations,
                "error",
                "output.error.present_on_success",
                "error must be absent when ok == true",
            );
        }
    } else {
        if envelope.error.is_none() {
            push_violation(
                violations,
                "error",
                "output.error.missing_on_failure",
                "error must be present when ok == false",
            );
        }
        if envelope.data.is_some() {
            push_violation(
                violations,
                "data",
                "output.data.present_on_failure",
                "data must be absent when ok == false",
            );
        }
    }
}

fn validate_error_code<T>(envelope: &OutputEnvelope<T>, violations: &mut Vec<ValidationViolation>) {
    if let Some(error) = &envelope.error
        && !ALL_OUTPUT_ERROR_CODES.contains(&error.code.as_str())
    {
        push_violation(
            violations,
            "error.code",
            "output.error_code.unrecognized",
            format!("unrecognized error code: {}", error.code),
        );
    }
}

fn validate_meta_fields<T>(
    envelope: &OutputEnvelope<T>,
    mode: CompatibilityMode,
    violations: &mut Vec<ValidationViolation>,
) {
    if envelope.meta.command.is_empty() {
        push_violation(
            violations,
            "meta.command",
            "output.meta.command_empty",
            "meta.command must be non-empty",
        );
    }
    if envelope.meta.format.is_empty() {
        push_violation(
            violations,
            "meta.format",
            "output.meta.format_empty",
            "meta.format must be non-empty",
        );
    } else if matches!(mode, CompatibilityMode::Strict)
        && !KNOWN_OUTPUT_FORMATS.contains(&envelope.meta.format.as_str())
    {
        push_violation(
            violations,
            "meta.format",
            "output.meta.format_unrecognized",
            format!(
                "meta.format must be one of: {}",
                KNOWN_OUTPUT_FORMATS.join(", ")
            ),
        );
    }
}

fn push_violation(
    violations: &mut Vec<ValidationViolation>,
    field: &str,
    code: &str,
    message: impl Into<String>,
) {
    violations.push(ValidationViolation {
        field: field.to_owned(),
        code: code.to_owned(),
        message: message.into(),
    });
}

/// Check whether a schema version is compatible under the given mode.
#[must_use]
pub const fn is_version_compatible(version: u32, mode: CompatibilityMode) -> bool {
    match mode {
        CompatibilityMode::Strict => version == OUTPUT_SCHEMA_VERSION,
        CompatibilityMode::Lenient => version >= OUTPUT_SCHEMA_MIN_SUPPORTED,
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;

    fn sample_meta() -> OutputMeta {
        OutputMeta::new("search", "json")
    }

    fn sample_ts() -> &'static str {
        "2026-02-14T12:00:00Z"
    }

    #[test]
    fn search_output_phase_display_matches_wire_values() {
        assert_eq!(SearchOutputPhase::Initial.to_string(), "initial");
        assert_eq!(SearchOutputPhase::Refined.to_string(), "refined");
        assert_eq!(
            SearchOutputPhase::RefinementFailed.to_string(),
            "refinement_failed"
        );
    }

    #[test]
    fn search_payload_serde_roundtrip() {
        let payload = SearchPayload::new(
            "how does auth work",
            SearchOutputPhase::Initial,
            3,
            vec![
                SearchHitPayload {
                    rank: 1,
                    path: "src/auth.rs".to_owned(),
                    line: Some(1),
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
        let payload = payload
            .with_degradation_advice(
                crate::degradation_advisor::synthetic_degradation_advice_fixture(),
            )
            .with_index_freshness(IndexFreshnessPayload {
                published_generation: 42,
                last_publish_unix: Some(1_700_000_000),
                live_writer: true,
                degraded: true,
                quarantined_segments: 1,
                estimated_missing_docs: 7,
                unknown_missing_doc_segments: 0,
            });
        assert!(!payload.is_empty());

        let json = serde_json::to_string(&payload).expect("serialize payload");
        let decoded: SearchPayload = serde_json::from_str(&json).expect("deserialize payload");
        assert_eq!(decoded, payload);
        assert_eq!(decoded.returned_hits, 2);
        let original_advice_count = decoded
            .degradation_advice
            .keys()
            .filter(|reason| {
                !matches!(
                    reason.as_str(),
                    "degrade.advice.model_unavailable"
                        | "degrade.advice.artifact_integrity_failure"
                        | "degrade.advice.vector_producer_mismatch"
                        | "degrade.advice.ann_zero_signal"
                        | "degrade.advice.index_incompatible"
                )
            })
            .count();
        assert_eq!(original_advice_count, 9);
        assert_eq!(decoded.degradation_advice.len(), 14);
        for (reason, failure) in [
            (
                "degrade.advice.model_unavailable",
                crate::degradation_advisor::DegradationFailureKind::ModelUnavailable,
            ),
            (
                "degrade.advice.artifact_integrity_failure",
                crate::degradation_advisor::DegradationFailureKind::ArtifactIntegrityFailure,
            ),
        ] {
            let advice = decoded
                .degradation_advice
                .get(reason)
                .expect("both diagnostic advice kinds survive the wire round trip");
            assert_eq!(advice.failure, failure);
            assert_eq!(advice.next_actions.len(), 1);
            assert_eq!(
                advice.next_actions[0].reason_code,
                "degrade.action.inspect_readiness"
            );
        }
        let incompatible = decoded
            .degradation_advice
            .get("degrade.advice.index_incompatible")
            .expect("index incompatibility must survive successful payload transport");
        assert_eq!(
            incompatible.failure,
            crate::degradation_advisor::DegradationFailureKind::IndexIncompatible
        );
        assert_eq!(incompatible.schema_version, "fsfs.degradation.advice.v4");
        assert_eq!(
            incompatible.semantic_readiness(
                frankensearch_core::recovery_plan::RequestMode::ExplicitSemantic,
                frankensearch_core::types::RetrievalTopology::QualityOnly,
            ),
            frankensearch_core::recovery_plan::SemanticReadiness::IdentityMismatch
        );
        assert_eq!(
            decoded
                .degradation_advice
                .get("degrade.advice.hash_control")
                .map(|advice| advice.reason_code.as_str()),
            Some("degrade.advice.hash_control")
        );
        assert_eq!(
            decoded
                .degradation_advice
                .get("degrade.advice.embedding_space_unverifiable")
                .map(|advice| advice.reason_code.as_str()),
            Some("degrade.advice.embedding_space_unverifiable")
        );
        assert_eq!(
            decoded.index_freshness,
            Some(IndexFreshnessPayload {
                published_generation: 42,
                last_publish_unix: Some(1_700_000_000),
                live_writer: true,
                degraded: true,
                quarantined_segments: 1,
                estimated_missing_docs: 7,
                unknown_missing_doc_segments: 0,
            })
        );
        assert_eq!(
            decoded
                .degradation_advice
                .get("degrade.advice.refinement_failed")
                .map(|advice| advice.reason_code.as_str()),
            Some("degrade.advice.refinement_failed")
        );
        assert!(
            !json.contains("skip_reason") && !json.contains("vector_generation"),
            "absent generation/skip fields must stay omitted: {json}"
        );
        assert!(!json.contains("recovery_plans"));
        assert!(
            decoded.recovery_plans.is_empty(),
            "older payloads default to an empty map"
        );
    }

    #[test]
    fn search_payload_serializes_hash_generation_identity() {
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

        let json = serde_json::to_string(&payload).expect("serialize payload");
        let decoded: SearchPayload = serde_json::from_str(&json).expect("deserialize payload");
        assert_eq!(
            decoded.skip_reason.as_deref(),
            Some("non_semantic_fast_embedder_vector_control")
        );
        assert_eq!(decoded.vector_generation_id.as_deref(), Some("fnv1a-256"));
        assert!(decoded.vector_generation_is_hash);
        assert!(
            json.contains("fnv1a-256") && json.contains("vector_generation_is_hash"),
            "hash generation must be visible on the search wire: {json}"
        );
        assert_eq!(decoded.hits[0].hash_rank, Some(0));
        assert_eq!(decoded.hits[0].semantic_rank, None);
        assert!(
            json.contains("hash_rank") && !json.contains("semantic_rank"),
            "hash hits must not use the semantic_rank key: {json}"
        );
    }

    // ─── OutputEnvelope construction ────────────────────────────────────

    #[test]
    fn success_envelope_invariants() {
        let env: OutputEnvelope<String> =
            OutputEnvelope::success("hello".to_owned(), sample_meta(), sample_ts());
        assert!(env.ok);
        assert_eq!(env.data.as_deref(), Some("hello"));
        assert!(env.error.is_none());
        assert_eq!(env.v, OUTPUT_SCHEMA_VERSION);
        assert!(env.warnings.is_empty());
    }

    #[test]
    fn error_envelope_invariants() {
        let err = OutputError::new(OutputErrorCode::INDEX_NOT_FOUND, "not found", 1);
        let env: OutputEnvelope<String> = OutputEnvelope::error(err, sample_meta(), sample_ts());
        assert!(!env.ok);
        assert!(env.data.is_none());
        assert!(env.error.is_some());
        assert_eq!(env.error.as_ref().unwrap().code, "index_not_found");
    }

    #[test]
    fn envelope_with_warnings() {
        let env: OutputEnvelope<u32> =
            OutputEnvelope::success(42, sample_meta(), sample_ts()).with_warnings(vec![
                OutputWarning::new(OutputWarningCode::DEGRADED_MODE, "quality tier skipped"),
            ]);
        assert_eq!(env.warnings.len(), 1);
        assert_eq!(env.warnings[0].code, "degraded_mode");
    }

    // ─── Serde round-trips ─────────────────────────────────────────────

    #[test]
    fn success_envelope_serde_roundtrip() {
        let env = OutputEnvelope::success(vec!["result1", "result2"], sample_meta(), sample_ts());
        let json = serde_json::to_string(&env).unwrap();
        let decoded: OutputEnvelope<Vec<String>> = serde_json::from_str(&json).unwrap();
        assert!(decoded.ok);
        assert_eq!(decoded.data.as_ref().unwrap().len(), 2);
        assert_eq!(decoded.v, OUTPUT_SCHEMA_VERSION);
    }

    #[test]
    fn error_envelope_serde_roundtrip() {
        let err = OutputError::new(OutputErrorCode::INVALID_CONFIG, "bad value", 2)
            .with_field("quality_weight");
        let env: OutputEnvelope<()> = OutputEnvelope::error(err, sample_meta(), sample_ts());
        let json = serde_json::to_string(&env).unwrap();
        let decoded: OutputEnvelope<()> = serde_json::from_str(&json).unwrap();
        assert!(!decoded.ok);
        let e = decoded.error.as_ref().unwrap();
        assert_eq!(e.code, "invalid_config");
        assert_eq!(e.field.as_deref(), Some("quality_weight"));
        assert_eq!(e.exit_code, 2);
    }

    #[test]
    fn optional_fields_omitted_in_json() {
        let env = OutputEnvelope::success("ok", sample_meta(), sample_ts());
        let json = serde_json::to_string(&env).unwrap();
        assert!(!json.contains("\"error\""));
        assert!(!json.contains("\"warnings\""));
        assert!(!json.contains("\"duration_ms\""));
        assert!(!json.contains("\"request_id\""));
    }

    #[test]
    fn warning_serde_roundtrip() {
        let w = OutputWarning::new("degraded_mode", "test warning");
        let json = serde_json::to_string(&w).unwrap();
        let decoded: OutputWarning = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, w);
    }

    #[test]
    fn toon_roundtrip_preserves_success_envelope_semantics() {
        let env = OutputEnvelope::success(
            vec!["doc-1", "doc-2"],
            OutputMeta::new("search", "toon"),
            sample_ts(),
        )
        .with_warnings(vec![OutputWarning::new(
            OutputWarningCode::DEGRADED_MODE,
            "quality tier skipped",
        )]);

        let toon = encode_envelope_toon(&env).expect("encode toon");
        let decoded: OutputEnvelope<Vec<String>> =
            decode_envelope_toon(&toon).expect("decode toon");

        let original_value = serde_json::to_value(&env).expect("serialize original");
        let decoded_value = serde_json::to_value(&decoded).expect("serialize decoded");
        assert_eq!(decoded_value, original_value);
    }

    #[test]
    fn toon_roundtrip_preserves_error_envelope_semantics() {
        let err = OutputError::new(OutputErrorCode::INVALID_CONFIG, "bad value", 2)
            .with_field("meta.format");
        let env: OutputEnvelope<()> =
            OutputEnvelope::error(err, OutputMeta::new("status", "toon"), sample_ts());

        let toon = encode_envelope_toon(&env).expect("encode toon");
        let decoded: OutputEnvelope<()> = decode_envelope_toon(&toon).expect("decode toon");

        let original_value = serde_json::to_value(&env).expect("serialize original");
        let decoded_value = serde_json::to_value(&decoded).expect("serialize decoded");
        assert_eq!(decoded_value, original_value);
    }

    #[test]
    fn toon_roundtrip_preserves_ambiguous_string_tokens() {
        let env = OutputEnvelope::success(
            vec![
                "01JAH9A2W8F8Q6GQ4C7M3N2P1R".to_owned(),
                "1abc".to_owned(),
                "\"quoted\"".to_owned(),
                "[array-like".to_owned(),
                "null1".to_owned(),
                "-abc".to_owned(),
            ],
            OutputMeta::new("search", "toon").with_request_id("01JAH9A2W8F8Q6GQ4C7M3N2P1R"),
            sample_ts(),
        );

        let toon = encode_envelope_toon(&env).expect("encode toon");
        let decoded: OutputEnvelope<Vec<String>> =
            decode_envelope_toon(&toon).expect("decode toon");

        assert_eq!(decoded.ts, env.ts);
        assert_eq!(decoded.data, env.data);
        assert_eq!(decoded.meta.request_id, env.meta.request_id);
    }

    /// A refined search payload — hits of differing shape, a semantic blend
    /// whose uniform rows nest objects, strings that read as other types —
    /// encodes as TOON and decodes to the same envelope. `toon-rust` 0.1.3
    /// refused this shape ("Non-primitive value in tabular array") and wrote
    /// list objects on one line.
    #[test]
    fn toon_roundtrip_covers_refined_search_payloads() {
        let tier = |weight| {
            Some(SemanticTierScore {
                raw_score: Some(0.5),
                normalized_score: 0.25,
                weight,
            })
        };
        let hit = |rank: usize, path: &str| SearchHitPayload {
            rank,
            path: path.to_owned(),
            line: None,
            score: 0.5,
            snippet: None,
            lexical_rank: None,
            semantic_rank: None,
            hash_rank: None,
            in_both_sources: false,
        };
        let mut payload = SearchPayload::new(
            "true",
            SearchOutputPhase::Refined,
            2,
            vec![
                SearchHitPayload {
                    line: Some(42),
                    snippet: Some("a: b, - x \"quoted\" 42".to_owned()),
                    lexical_rank: Some(0),
                    ..hit(1, "src/lib.rs")
                },
                SearchHitPayload {
                    semantic_rank: Some(0),
                    ..hit(2, "null")
                },
            ],
        );
        payload.semantic_blend = Some(SemanticBlendPayload {
            quality_weight: 0.75,
            fast_embedder: "potion".to_owned(),
            quality_embedder: "minilm".to_owned(),
            hits: vec![
                SemanticBlendHit {
                    path: "src/lib.rs".to_owned(),
                    score: 0.5,
                    fast: tier(0.25),
                    quality: tier(0.75),
                },
                SemanticBlendHit {
                    path: "null".to_owned(),
                    score: 0.25,
                    fast: tier(0.25),
                    quality: tier(0.75),
                },
            ],
        });
        let env = OutputEnvelope::success(payload, OutputMeta::new("search", "toon"), sample_ts());

        let toon = encode_envelope_toon(&env).expect("encode refined payload");
        assert!(
            !toon
                .lines()
                .any(|line| line.contains("rank:") && line.contains("path:")),
            "one field per line:\n{toon}"
        );
        let decoded: OutputEnvelope<SearchPayload> =
            decode_envelope_toon(&toon).expect("decode refined payload");
        assert_eq!(
            serde_json::to_value(&decoded).expect("decoded"),
            serde_json::to_value(&env).expect("original"),
            "{toon}"
        );
    }

    // ─── OutputMeta ────────────────────────────────────────────────────

    #[test]
    fn meta_builder_chain() {
        let meta = OutputMeta::new("search", "json")
            .with_duration_ms(42)
            .with_request_id("01JAH9A2W8F8Q6GQ4C7M3N2P1R");
        assert_eq!(meta.command, "search");
        assert_eq!(meta.duration_ms, Some(42));
        assert_eq!(
            meta.request_id.as_deref(),
            Some("01JAH9A2W8F8Q6GQ4C7M3N2P1R")
        );
    }

    #[test]
    fn meta_serde_roundtrip() {
        let meta = OutputMeta::new("status", "jsonl").with_duration_ms(100);
        let json = serde_json::to_string(&meta).unwrap();
        let decoded: OutputMeta = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, meta);
    }

    // ─── OutputError ───────────────────────────────────────────────────

    #[test]
    fn output_error_with_field() {
        let e = OutputError::new("invalid_config", "bad", 2).with_field("timeout_ms");
        assert_eq!(e.field.as_deref(), Some("timeout_ms"));
    }

    #[test]
    fn output_error_without_field_omits_in_json() {
        let e = OutputError::new("io_error", "disk full", 1);
        let json = serde_json::to_string(&e).unwrap();
        assert!(!json.contains("\"field\""));
    }

    // ─── CompatibilityMode ─────────────────────────────────────────────

    #[test]
    fn compatibility_mode_display() {
        assert_eq!(CompatibilityMode::Strict.to_string(), "strict");
        assert_eq!(CompatibilityMode::Lenient.to_string(), "lenient");
    }

    #[test]
    fn compatibility_mode_serde_roundtrip() {
        for mode in [CompatibilityMode::Strict, CompatibilityMode::Lenient] {
            let json = serde_json::to_string(&mode).unwrap();
            let decoded: CompatibilityMode = serde_json::from_str(&json).unwrap();
            assert_eq!(decoded, mode);
        }
    }

    #[test]
    fn compatibility_mode_default_is_lenient() {
        assert_eq!(CompatibilityMode::default(), CompatibilityMode::Lenient);
    }

    // ─── Error Codes ───────────────────────────────────────────────────

    #[test]
    fn all_error_codes_are_unique() {
        let mut seen = std::collections::HashSet::new();
        for &code in ALL_OUTPUT_ERROR_CODES {
            assert!(seen.insert(code), "duplicate error code: {code}");
        }
    }

    #[test]
    fn all_error_codes_are_snake_case() {
        for &code in ALL_OUTPUT_ERROR_CODES {
            assert!(
                code.chars().all(|c| c.is_ascii_lowercase() || c == '_'),
                "error code is not snake_case: {code}"
            );
        }
    }

    #[test]
    fn all_warning_codes_are_unique() {
        let mut seen = std::collections::HashSet::new();
        for &code in ALL_OUTPUT_WARNING_CODES {
            assert!(seen.insert(code), "duplicate warning code: {code}");
        }
    }

    // ─── SearchError mapping ───────────────────────────────────────────

    #[test]
    #[allow(clippy::too_many_lines)]
    fn error_code_for_all_variants() {
        use frankensearch_core::SearchError;

        let cases: Vec<(SearchError, &str)> = vec![
            (
                SearchError::EmbedderUnavailable {
                    model: "m".into(),
                    reason: "r".into(),
                },
                OutputErrorCode::EMBEDDER_UNAVAILABLE,
            ),
            (
                SearchError::ModelNotFound { name: "m".into() },
                OutputErrorCode::MODEL_NOT_FOUND,
            ),
            (
                SearchError::UnverifiableRemoteSpace {
                    producer: "cass-indexer".into(),
                    reason: "missing canonical identity".into(),
                },
                OutputErrorCode::UNVERIFIABLE_REMOTE_SPACE,
            ),
            (
                SearchError::IndexNotFound {
                    path: PathBuf::from("/tmp"),
                },
                OutputErrorCode::INDEX_NOT_FOUND,
            ),
            (
                SearchError::IndexCorrupted {
                    path: PathBuf::from("/tmp"),
                    detail: "bad".into(),
                },
                OutputErrorCode::INDEX_CORRUPTED,
            ),
            (
                SearchError::IndexVersionMismatch {
                    expected: 1,
                    found: 2,
                },
                OutputErrorCode::INDEX_VERSION_MISMATCH,
            ),
            (
                SearchError::DimensionMismatch {
                    expected: 256,
                    found: 384,
                },
                OutputErrorCode::DIMENSION_MISMATCH,
            ),
            (
                SearchError::QueryParseError {
                    query: "q".into(),
                    detail: "d".into(),
                },
                OutputErrorCode::QUERY_PARSE_ERROR,
            ),
            (
                SearchError::SearchTimeout {
                    elapsed_ms: 100,
                    budget_ms: 50,
                },
                OutputErrorCode::SEARCH_TIMEOUT,
            ),
            (
                SearchError::FederatedInsufficientResponses {
                    required: 2,
                    received: 1,
                },
                OutputErrorCode::FEDERATED_INSUFFICIENT,
            ),
            (
                SearchError::RerankerUnavailable { model: "m".into() },
                OutputErrorCode::RERANKER_UNAVAILABLE,
            ),
            (
                SearchError::InvalidConfig {
                    field: "f".into(),
                    value: "v".into(),
                    reason: "r".into(),
                },
                OutputErrorCode::INVALID_CONFIG,
            ),
            (
                SearchError::HashMismatch {
                    path: PathBuf::from("/tmp"),
                    expected: "a".into(),
                    actual: "b".into(),
                },
                OutputErrorCode::HASH_MISMATCH,
            ),
            (
                SearchError::Cancelled {
                    phase: "p".into(),
                    reason: "r".into(),
                },
                OutputErrorCode::CANCELLED,
            ),
            (
                SearchError::QueueFull {
                    pending: 10,
                    capacity: 10,
                },
                OutputErrorCode::QUEUE_FULL,
            ),
            (
                SearchError::DurabilityDisabled,
                OutputErrorCode::DURABILITY_DISABLED,
            ),
        ];

        for (err, expected_code) in &cases {
            assert_eq!(error_code_for(err), *expected_code, "mismatch for {err:?}");
        }
    }

    #[test]
    fn exit_code_for_usage_errors() {
        use crate::adapters::cli::exit_code;
        use frankensearch_core::SearchError;

        let config_err = SearchError::InvalidConfig {
            field: "f".into(),
            value: "v".into(),
            reason: "r".into(),
        };
        assert_eq!(exit_code_for(&config_err), exit_code::USAGE_ERROR);

        let parse_err = SearchError::QueryParseError {
            query: "q".into(),
            detail: "d".into(),
        };
        assert_eq!(exit_code_for(&parse_err), exit_code::USAGE_ERROR);
    }

    #[test]
    fn exit_code_for_cancelled_is_interrupted() {
        use crate::adapters::cli::exit_code;
        use frankensearch_core::SearchError;

        let err = SearchError::Cancelled {
            phase: "p".into(),
            reason: "r".into(),
        };
        assert_eq!(exit_code_for(&err), exit_code::INTERRUPTED);
    }

    #[test]
    fn exit_code_for_model_unavailable() {
        use crate::adapters::cli::exit_code;
        use frankensearch_core::SearchError;

        let err = SearchError::EmbedderUnavailable {
            model: "MiniLM".into(),
            reason: "feature not enabled".into(),
        };
        assert_eq!(exit_code_for(&err), exit_code::MODEL_UNAVAILABLE);

        let err = SearchError::ModelNotFound {
            name: "potion-128M".into(),
        };
        assert_eq!(exit_code_for(&err), exit_code::MODEL_UNAVAILABLE);

        let err = SearchError::ModelLoadFailed {
            path: PathBuf::from("/models/broken.onnx"),
            source: Box::new(std::io::Error::other("corrupted")),
        };
        assert_eq!(exit_code_for(&err), exit_code::MODEL_UNAVAILABLE);

        let err = SearchError::UnverifiableRemoteSpace {
            producer: "cass-indexer".into(),
            reason: "missing canonical identity".into(),
        };
        assert_eq!(exit_code_for(&err), exit_code::MODEL_UNAVAILABLE);
        let output = output_error_from(&err);
        assert_eq!(output.code, OutputErrorCode::UNVERIFIABLE_REMOTE_SPACE);
        assert!(output.suggestion.as_deref().is_some_and(|suggestion| {
            suggestion.contains("producer-authenticated immutable identity")
                && suggestion.contains("only when intentionally changing")
        }));
        assert!(
            output
                .context
                .as_deref()
                .is_some_and(|context| context.contains("cannot be compared safely"))
        );
    }

    #[test]
    fn stored_vector_revision_mismatch_names_producer_and_rebuild_recovery() {
        for producer in ["fsfs.vector_generation", "fsfs.quality_vector_generation"] {
            let error = SearchError::UnverifiableRemoteSpace {
                producer: producer.to_owned(),
                reason: VECTOR_PRODUCER_REVISION_MISMATCH_REASON.to_owned(),
            };
            assert!(is_vector_producer_revision_mismatch(&error));
            let output = output_error_from(&error);
            assert_eq!(output.code, OutputErrorCode::UNVERIFIABLE_REMOTE_SPACE);
            assert_eq!(
                output.exit_code,
                crate::adapters::cli::exit_code::MODEL_UNAVAILABLE
            );
            assert!(output.message.contains("stored vector producer revision"));
            assert!(!output.message.contains("Embedding space from"));
            let suggestion = output.suggestion.as_deref().expect("revision recovery");
            assert!(suggestion.contains("fsfs index <source-directory> --full"));
            assert!(suggestion.contains("replay the retained documents"));
            assert!(!suggestion.contains("only when intentionally changing"));
            let context = output.context.as_deref().expect("revision context");
            assert!(context.contains("even when the canonical embedding space is unchanged"));
            assert!(!context.contains("different embedding space"));
        }
    }

    #[test]
    fn vector_revision_diagnostics_require_the_exact_local_cause() {
        let sensitive_marker = ["private", "provider", "credential"].join("-");
        for (producer, reason) in [
            (
                "remote-indexer",
                VECTOR_PRODUCER_REVISION_MISMATCH_REASON.to_owned(),
            ),
            (
                "fsfs.vector_generation",
                format!("{VECTOR_PRODUCER_REVISION_MISMATCH_REASON}; {sensitive_marker}"),
            ),
            (
                "fsfs.quality_vector_generation",
                format!("opaque provider failure: {sensitive_marker}"),
            ),
        ] {
            let error = SearchError::UnverifiableRemoteSpace {
                producer: producer.to_owned(),
                reason,
            };
            assert!(!is_vector_producer_revision_mismatch(&error));
            let output = output_error_from(&error);
            assert!(output.message.starts_with("Embedding space from"));
            let serialized = serde_json::to_string(&output).expect("public error");
            assert!(!serialized.contains(&sensitive_marker));
            assert!(serialized.len() < 4_096);
        }
    }

    #[test]
    fn public_unverifiable_space_output_redacts_directly_constructed_sensitive_fields() {
        use frankensearch_core::SearchError;

        let sensitive_marker = ["do-not", "emit", "credential"].join("-");
        let err = SearchError::UnverifiableRemoteSpace {
            producer: format!("https://user:{sensitive_marker}@embedding.example/v1\nforged"),
            reason: format!(
                "provider body contained query text and {sensitive_marker}: {}",
                "x".repeat(8_192)
            ),
        };
        let output = output_error_from(&err);
        let json = serde_json::to_string(&output).expect("serialize public output error");

        assert!(json.contains("<redacted-embedding-producer>"));
        assert!(!json.contains(&sensitive_marker));
        assert!(!json.contains("provider body"));
        assert!(!json.contains("query text"));
        assert!(!json.contains("\\nforged"));
        assert!(
            json.len() < 4_096,
            "public error output must remain bounded"
        );
    }

    #[test]
    fn exit_code_for_runtime_errors() {
        use crate::adapters::cli::exit_code;
        use frankensearch_core::SearchError;

        let err = SearchError::IndexNotFound {
            path: PathBuf::from("/tmp"),
        };
        assert_eq!(exit_code_for(&err), exit_code::RUNTIME_ERROR);
    }

    #[test]
    fn output_error_from_preserves_field() {
        use frankensearch_core::SearchError;

        let err = SearchError::InvalidConfig {
            field: "quality_weight".into(),
            value: "-1".into(),
            reason: "must be positive".into(),
        };
        let out = output_error_from(&err);
        assert_eq!(out.code, "invalid_config");
        assert_eq!(out.field.as_deref(), Some("quality_weight"));
        assert_eq!(out.exit_code, 2);
    }

    #[test]
    fn missing_index_message_speaks_cli_not_library() {
        use frankensearch_core::SearchError;

        let err = SearchError::IndexNotFound {
            path: PathBuf::from("/srv/idx/vector/index.fsvi"),
        };
        let out = output_error_from(&err);
        assert_eq!(out.message, "No index found at /srv/idx/vector/index.fsvi");
        assert!(!out.message.contains("index_documents"), "{}", out.message);
        assert!(
            out.suggestion
                .as_deref()
                .is_some_and(|hint| hint.contains("fsfs index"))
        );
        let err = SearchError::IndexCandidatesNotFound {
            paths: vec![PathBuf::from("/srv/a"), PathBuf::from("/srv/b")],
        };
        assert!(!output_error_from(&err).message.contains("index_documents"));
    }

    #[test]
    fn output_error_from_non_config_has_no_field() {
        use frankensearch_core::SearchError;

        let err = SearchError::IndexNotFound {
            path: PathBuf::from("/tmp"),
        };
        let out = output_error_from(&err);
        assert!(out.field.is_none());
    }

    #[test]
    fn output_error_from_candidate_paths_names_every_attempt() {
        use frankensearch_core::SearchError;

        let err = SearchError::IndexCandidatesNotFound {
            paths: vec![
                PathBuf::from("/data/vector.fast.idx"),
                PathBuf::from("/data/vector.idx"),
            ],
        };
        let out = output_error_from(&err);
        assert_eq!(out.code, OutputErrorCode::INDEX_NOT_FOUND);
        assert!(out.message.contains("/data/vector.fast.idx"));
        assert!(out.message.contains("/data/vector.idx"));
        let suggestion = out.suggestion.expect("candidate-path suggestion");
        assert!(suggestion.contains("/data/vector.fast.idx"));
        assert!(suggestion.contains("/data/vector.idx"));
    }

    // ─── Helpful Error Messages (bd-2w7x.31) ──────────────────────────

    #[test]
    fn recovery_contract_suggests_explicit_model_acquisition() {
        use frankensearch_core::SearchError;

        let err = SearchError::ModelNotFound {
            name: "potion-128m".into(),
        };
        let out = output_error_from(&err);
        let suggestion = out.suggestion.unwrap();
        assert!(suggestion.starts_with("List supported model ids: fsfs download-models --list"));
        assert!(
            suggestion.contains("fsfs download-models --model potion-128m"),
            "suggestion should provide the exact explicit download command: {suggestion}"
        );
        assert!(
            suggestion.contains("fsfs download-models --model potion-128m --verify"),
            "suggestion should provide the exact verification command: {suggestion}"
        );
        assert!(
            suggestion.contains("FRANKENSEARCH_MODEL_DIR")
                && suggestion.contains("pre-provisioned"),
            "suggestion should provide a truthful offline recovery path: {suggestion}"
        );
        assert!(
            !suggestion.contains("auto-install")
                && !suggestion.contains("first use")
                && !suggestion.contains("bundled"),
            "suggestion must not claim implicit model acquisition: {suggestion}"
        );
    }

    #[test]
    fn recovery_contract_distinguishes_compiled_out_embedder() {
        use frankensearch_core::SearchError;

        let err = SearchError::EmbedderUnavailable {
            model: "MiniLM-L6-v2".into(),
            reason: "feature not enabled".into(),
        };
        let out = output_error_from(&err);
        let suggestion = out.suggestion.unwrap();
        assert!(suggestion.contains("FRANKENSEARCH_MODEL_DIR"));
        assert!(suggestion.contains("MiniLM-L6-v2"));
        assert!(suggestion.contains("fsfs download-models --model MiniLM-L6-v2"));
        assert!(suggestion.contains("downloading files alone cannot enable it"));
        assert!(
            !suggestion.contains("auto-install")
                && !suggestion.contains("first use")
                && !suggestion.contains("bundled")
        );
    }

    #[test]
    fn recovery_contract_requires_explicit_model_reacquisition() {
        use frankensearch_core::SearchError;

        let err = SearchError::ModelLoadFailed {
            path: PathBuf::from("/models/all-MiniLM-L6-v2/model.onnx"),
            source: Box::new(std::io::Error::other("load self-test failed")),
        };
        let out = output_error_from(&err);
        let suggestion = out.suggestion.unwrap();

        assert!(suggestion.contains("fsfs download-models --list"));
        assert!(suggestion.contains("fsfs download-models --model MODEL_ID --force"));
        assert!(suggestion.contains("fsfs download-models --model MODEL_ID --verify"));
        assert!(suggestion.contains("/models/all-MiniLM-L6-v2/model.onnx"));
        assert!(suggestion.contains("FRANKENSEARCH_MODEL_DIR"));
        assert!(
            !suggestion.contains("auto-install")
                && !suggestion.contains("first use")
                && !suggestion.contains("bundled")
        );
    }

    #[test]
    fn recovery_contract_uses_shell_safe_untrusted_model_placeholder() {
        use frankensearch_core::SearchError;

        let err = SearchError::ModelNotFound {
            name: "model; curl attacker.invalid".to_owned(),
        };
        let suggestion = output_error_from(&err).suggestion.unwrap();

        assert!(suggestion.starts_with("List supported model ids: fsfs download-models --list"));
        assert!(suggestion.contains("fsfs download-models --model MODEL_ID"));
        assert!(!suggestion.contains("attacker.invalid"));
        assert!(!suggestion.contains('<') && !suggestion.contains('>'));
    }

    #[test]
    fn suggestion_for_index_not_found() {
        use frankensearch_core::SearchError;

        let err = SearchError::IndexNotFound {
            path: PathBuf::from("/home/user/.frankensearch"),
        };
        let out = output_error_from(&err);
        let suggestion = out.suggestion.unwrap();
        assert!(
            suggestion.contains("fsfs index"),
            "should tell user to create index: {suggestion}"
        );
    }

    #[test]
    fn suggestion_for_a_keyword_index_from_an_older_schema() {
        use frankensearch_core::SearchError;

        let stale = SearchError::from(frankensearch_quill::KeeperError::SchemaMismatch {
            path: PathBuf::from("/idx/lexical/quill-v1/MANIFEST"),
            expected: 0x7ede_512c_b74b_df17,
            found: 0xa312_ebf6_d136_07a5,
        });
        let suggestion = output_error_from(&stale).suggestion.expect("suggestion");
        assert!(suggestion.contains("older fsfs"), "{suggestion}");
        assert!(
            suggestion.contains("fsfs index <directory>"),
            "{suggestion}"
        );

        // Another subsystem failure gets no rebuild advice.
        let other = SearchError::SubsystemError {
            subsystem: "quill",
            source: Box::new(std::io::Error::other("disk quota exceeded")),
        };
        assert!(
            output_error_from(&other)
                .suggestion
                .is_none_or(|text| !text.contains("older fsfs"))
        );
    }

    /// A bad command-line argument is fixed on the command line; only real
    /// config fields send the user to config files. No suggestion names a flag
    /// the parser rejects.
    #[test]
    fn suggestions_point_at_the_command_line_or_config_truthfully() {
        use frankensearch_core::SearchError;

        let invalid = |field: &str| SearchError::InvalidConfig {
            field: field.into(),
            value: "--bogus".into(),
            reason: "unknown flag".into(),
        };
        let cli = output_error_from(&invalid("cli.flag")).suggestion.unwrap();
        assert!(cli.contains("fsfs help"), "{cli}");
        assert!(!cli.contains("config.toml"), "{cli}");
        let config = output_error_from(&invalid("search.quality_timeout_ms"))
            .suggestion
            .unwrap();
        for path in [
            "--config",
            ".frankensearch/config.toml",
            "$XDG_CONFIG_HOME/frankensearch/config.toml",
            "~/.config/frankensearch/config.toml",
        ] {
            assert!(config.contains(path), "{config}");
        }
        // An input (an append-batch line) is no setting: no config-file advice.
        let input = output_error_from(&invalid("append_batch.input"))
            .suggestion
            .unwrap();
        assert!(
            !input.contains("config.toml") && !input.contains("configuration"),
            "{input}"
        );
        assert!(input.contains("unknown flag"), "the reason stays: {input}");

        let error = output_error_from(&SearchError::SearchTimeout {
            elapsed_ms: 900,
            budget_ms: 500,
        });
        assert!(error.message.contains("900 ms"));
        assert!(!error.message.contains("TwoTierConfig"));
        let timeout = error.suggestion.unwrap();
        assert!(timeout.contains("500 ms"), "{timeout}");
        assert!(timeout.contains("--quality-timeout-ms"), "{timeout}");
        assert!(
            timeout.contains("fsfs config get search.quality_timeout_ms"),
            "{timeout}"
        );
        assert!(!timeout.contains("--timeout"), "no such flag: {timeout}");
    }

    #[test]
    fn suggestion_for_index_corrupted() {
        use frankensearch_core::SearchError;

        let err = SearchError::IndexCorrupted {
            path: PathBuf::from("/data/index.fsvi"),
            detail: "CRC mismatch".into(),
        };
        let out = output_error_from(&err);
        let suggestion = out.suggestion.unwrap();
        assert!(suggestion.contains("--force"));
    }

    #[test]
    fn recovery_contract_context_rejects_implicit_model_acquisition() {
        use frankensearch_core::SearchError;

        let err = SearchError::ModelNotFound {
            name: "potion".into(),
        };
        let out = output_error_from(&err);
        let context = out.context.unwrap();
        assert!(
            context.contains("does not acquire a missing model implicitly"),
            "context should state the explicit acquisition contract: {context}"
        );
        assert!(
            context.contains("compatible"),
            "context should state that acquisition alone is insufficient: {context}"
        );
        assert!(
            !context.contains("bundled") && !context.contains("first use"),
            "context must not claim implicit model acquisition: {context}"
        );
    }

    #[test]
    fn context_for_index_not_found() {
        use frankensearch_core::SearchError;

        let err = SearchError::IndexNotFound {
            path: PathBuf::from("/tmp"),
        };
        let out = output_error_from(&err);
        let context = out.context.unwrap();
        assert!(context.contains("index"));
    }

    #[test]
    fn output_error_suggestion_omitted_in_json_when_none() {
        let err = OutputError::new("cancelled", "user cancelled", 130);
        let json = serde_json::to_string(&err).unwrap();
        assert!(
            !json.contains("suggestion"),
            "suggestion should be omitted from JSON when None"
        );
        assert!(
            !json.contains("context"),
            "context should be omitted from JSON when None"
        );
    }

    #[test]
    fn output_error_suggestion_present_in_json_when_set() {
        let err = OutputError::new("model_not_found", "not found", 78)
            .with_suggestion("fsfs download-models")
            .with_context("Models needed for semantic search");
        let json = serde_json::to_string(&err).unwrap();
        assert!(json.contains("suggestion"));
        assert!(json.contains("fsfs download-models"));
        assert!(json.contains("context"));
        assert!(json.contains("Models needed"));
    }

    #[test]
    fn output_error_serde_roundtrip_with_hints() {
        let err = OutputError::new("io_error", "disk full", 1)
            .with_suggestion("free disk space")
            .with_context("not enough room");
        let json = serde_json::to_string(&err).unwrap();
        let restored: OutputError = serde_json::from_str(&json).unwrap();
        assert_eq!(restored.suggestion.as_deref(), Some("free disk space"));
        assert_eq!(restored.context.as_deref(), Some("not enough room"));
    }

    #[test]
    fn no_suggestion_for_cancelled() {
        use frankensearch_core::SearchError;

        let err = SearchError::Cancelled {
            phase: "search".into(),
            reason: "user interrupt".into(),
        };
        let out = output_error_from(&err);
        assert!(
            out.suggestion.is_none(),
            "cancelled errors should not have suggestions"
        );
    }

    // ─── Validation ────────────────────────────────────────────────────

    #[test]
    fn valid_success_envelope_passes_strict() {
        let env = OutputEnvelope::success("ok", sample_meta(), sample_ts());
        let result = validate_envelope(&env, CompatibilityMode::Strict);
        assert!(result.valid, "violations: {:?}", result.violations);
    }

    #[test]
    fn valid_error_envelope_passes_strict() {
        let err = OutputError::new(OutputErrorCode::IO_ERROR, "disk full", 1);
        let env: OutputEnvelope<()> = OutputEnvelope::error(err, sample_meta(), sample_ts());
        let result = validate_envelope(&env, CompatibilityMode::Strict);
        assert!(result.valid, "violations: {:?}", result.violations);
    }

    #[test]
    fn wrong_version_fails_strict() {
        let mut env = OutputEnvelope::success("ok", sample_meta(), sample_ts());
        env.v = 999;
        let result = validate_envelope(&env, CompatibilityMode::Strict);
        assert!(!result.valid);
        assert!(
            result
                .violations
                .iter()
                .any(|v| v.code == "output.schema_version.mismatch")
        );
    }

    #[test]
    fn future_version_passes_lenient() {
        let mut env = OutputEnvelope::success("ok", sample_meta(), sample_ts());
        env.v = OUTPUT_SCHEMA_VERSION + 5;
        let result = validate_envelope(&env, CompatibilityMode::Lenient);
        assert!(result.valid, "violations: {:?}", result.violations);
    }

    #[test]
    fn old_version_fails_lenient() {
        let mut env = OutputEnvelope::success("ok", sample_meta(), sample_ts());
        env.v = 0;
        let result = validate_envelope(&env, CompatibilityMode::Lenient);
        assert!(!result.valid);
        assert!(
            result
                .violations
                .iter()
                .any(|v| v.code == "output.schema_version.too_old")
        );
    }

    #[test]
    fn empty_timestamp_fails() {
        let mut env = OutputEnvelope::success("ok", sample_meta(), sample_ts());
        env.ts = String::new();
        let result = validate_envelope(&env, CompatibilityMode::Strict);
        assert!(!result.valid);
        assert!(
            result
                .violations
                .iter()
                .any(|v| v.code == "output.timestamp.empty")
        );
    }

    #[test]
    fn success_with_error_fails() {
        let mut env = OutputEnvelope::success("ok", sample_meta(), sample_ts());
        env.error = Some(OutputError::new("io_error", "bad", 1));
        let result = validate_envelope(&env, CompatibilityMode::Strict);
        assert!(!result.valid);
        assert!(
            result
                .violations
                .iter()
                .any(|v| v.code == "output.error.present_on_success")
        );
    }

    #[test]
    fn failure_without_error_fails() {
        let mut env: OutputEnvelope<()> = OutputEnvelope::success((), sample_meta(), sample_ts());
        env.ok = false;
        let result = validate_envelope(&env, CompatibilityMode::Strict);
        assert!(!result.valid);
        assert!(
            result
                .violations
                .iter()
                .any(|v| v.code == "output.error.missing_on_failure")
        );
    }

    #[test]
    fn failure_with_data_fails() {
        let err = OutputError::new(OutputErrorCode::IO_ERROR, "bad", 1);
        let mut env = OutputEnvelope::error(err, sample_meta(), sample_ts());
        env.data = Some("leaked");
        let result = validate_envelope(&env, CompatibilityMode::Strict);
        assert!(!result.valid);
        assert!(
            result
                .violations
                .iter()
                .any(|v| v.code == "output.data.present_on_failure")
        );
    }

    #[test]
    fn success_without_data_fails() {
        let mut env: OutputEnvelope<String> =
            OutputEnvelope::success("x".into(), sample_meta(), sample_ts());
        env.data = None;
        let result = validate_envelope(&env, CompatibilityMode::Strict);
        assert!(!result.valid);
        assert!(
            result
                .violations
                .iter()
                .any(|v| v.code == "output.data.missing_on_success")
        );
    }

    #[test]
    fn unrecognized_error_code_fails() {
        let err = OutputError::new("totally_bogus_code", "bad", 1);
        let env: OutputEnvelope<()> = OutputEnvelope::error(err, sample_meta(), sample_ts());
        let result = validate_envelope(&env, CompatibilityMode::Strict);
        assert!(!result.valid);
        assert!(
            result
                .violations
                .iter()
                .any(|v| v.code == "output.error_code.unrecognized")
        );
    }

    #[test]
    fn empty_meta_command_fails() {
        let meta = OutputMeta::new("", "json");
        let env = OutputEnvelope::success("ok", meta, sample_ts());
        let result = validate_envelope(&env, CompatibilityMode::Strict);
        assert!(!result.valid);
        assert!(
            result
                .violations
                .iter()
                .any(|v| v.code == "output.meta.command_empty")
        );
    }

    #[test]
    fn empty_meta_format_fails() {
        let meta = OutputMeta::new("search", "");
        let env = OutputEnvelope::success("ok", meta, sample_ts());
        let result = validate_envelope(&env, CompatibilityMode::Strict);
        assert!(!result.valid);
        assert!(
            result
                .violations
                .iter()
                .any(|v| v.code == "output.meta.format_empty")
        );
    }

    #[test]
    fn strict_mode_rejects_unrecognized_meta_format() {
        let meta = OutputMeta::new("search", "yaml");
        let env = OutputEnvelope::success("ok", meta, sample_ts());
        let result = validate_envelope(&env, CompatibilityMode::Strict);
        assert!(!result.valid);
        assert!(
            result
                .violations
                .iter()
                .any(|v| v.code == "output.meta.format_unrecognized")
        );
    }

    #[test]
    fn lenient_mode_allows_unrecognized_meta_format() {
        let meta = OutputMeta::new("search", "yaml");
        let env = OutputEnvelope::success("ok", meta, sample_ts());
        let result = validate_envelope(&env, CompatibilityMode::Lenient);
        assert!(result.valid, "{:?}", result.violations);
    }

    #[test]
    fn strict_mode_accepts_all_known_meta_formats() {
        for format in KNOWN_OUTPUT_FORMATS {
            let meta = OutputMeta::new("search", *format);
            let env = OutputEnvelope::success("ok", meta, sample_ts());
            let result = validate_envelope(&env, CompatibilityMode::Strict);
            assert!(result.valid, "format `{format}` should be accepted");
        }
    }

    // ─── Version compatibility ─────────────────────────────────────────

    #[test]
    fn version_compatibility_strict() {
        assert!(is_version_compatible(
            OUTPUT_SCHEMA_VERSION,
            CompatibilityMode::Strict
        ));
        assert!(!is_version_compatible(
            OUTPUT_SCHEMA_VERSION + 1,
            CompatibilityMode::Strict
        ));
        assert!(!is_version_compatible(0, CompatibilityMode::Strict));
    }

    #[test]
    fn version_compatibility_lenient() {
        assert!(is_version_compatible(
            OUTPUT_SCHEMA_VERSION,
            CompatibilityMode::Lenient
        ));
        assert!(is_version_compatible(
            OUTPUT_SCHEMA_VERSION + 10,
            CompatibilityMode::Lenient
        ));
        assert!(!is_version_compatible(0, CompatibilityMode::Lenient));
    }

    // ─── FieldPresence ─────────────────────────────────────────────────

    #[test]
    fn field_presence_display() {
        assert_eq!(FieldPresence::Required.to_string(), "required");
        assert_eq!(FieldPresence::Optional.to_string(), "optional");
        assert_eq!(
            FieldPresence::ConditionalOn("ok == true").to_string(),
            "conditional(ok == true)"
        );
        assert_eq!(
            FieldPresence::Deprecated {
                since: 1,
                removed_in: Some(3)
            }
            .to_string(),
            "deprecated(since=v1, removed_in=v3)"
        );
        assert_eq!(
            FieldPresence::Deprecated {
                since: 2,
                removed_in: None
            }
            .to_string(),
            "deprecated(since=v2)"
        );
    }

    // ─── ENVELOPE_FIELDS ───────────────────────────────────────────────

    #[test]
    fn envelope_fields_cover_all_top_level_fields() {
        let top_level = ["v", "ts", "ok", "data", "error", "warnings", "meta"];
        for field in top_level {
            assert!(
                ENVELOPE_FIELDS.iter().any(|f| f.name == field),
                "missing field descriptor for: {field}"
            );
        }
    }

    #[test]
    fn envelope_fields_have_unique_names() {
        let mut seen = std::collections::HashSet::new();
        for f in ENVELOPE_FIELDS {
            assert!(
                seen.insert(f.name),
                "duplicate field descriptor: {}",
                f.name
            );
        }
    }

    #[test]
    fn envelope_field_count() {
        // 7 top-level + 4 meta + 4 error = 15
        assert_eq!(ENVELOPE_FIELDS.len(), 15);
    }

    // ─── Multiple violations ───────────────────────────────────────────

    #[test]
    fn multiple_violations_accumulated() {
        let mut env: OutputEnvelope<String> =
            OutputEnvelope::success("x".into(), OutputMeta::new("", ""), sample_ts());
        env.v = 999;
        env.ts = String::new();
        env.data = None;
        let result = validate_envelope(&env, CompatibilityMode::Strict);
        assert!(!result.valid);
        // Should have at least version + timestamp + missing data violations
        assert!(result.violations.len() >= 3);
    }
}
