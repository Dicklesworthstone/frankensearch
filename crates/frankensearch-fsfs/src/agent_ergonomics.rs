//! Ultra-agent ergonomics for token-efficient CLI interactions.
//!
//! This module provides three ergonomic layers for AI agent workflows:
//!
//! 1. **Compact payload profile** — Reduced-verbosity output mode that strips
//!    optional metadata, abbreviates field names, and omits null/empty fields.
//!    Optimized for LLM token budgets (~30-50% reduction vs full JSON).
//!
//! 2. **Stable result IDs** — Deterministic, short identifiers for search
//!    results that persist across the lifetime of a stream or session. Agents
//!    can reference results by ID in follow-up commands (e.g., `explain R3`).
//!
//! 3. **Query templates** — Parameterized query patterns for common agent
//!    workflows (search-then-explain, incremental refinement, batch queries).

use std::collections::BTreeMap;
use std::fmt;

use serde::{Deserialize, Serialize};

use crate::output_schema::{
    OutputEnvelope, OutputWarning, QualityTimeoutPayload, RerankStageStatus, SearchPayload,
    SemanticZeroSignals,
};

// ─── Compact Mode ───────────────────────────────────────────────────────────

/// Compact mode verbosity level for agent-optimized output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CompactLevel {
    /// Full output with all fields (default).
    #[default]
    Full,
    /// Abbreviated field names, omit null/empty optional fields.
    Compact,
    /// Minimal: only essential fields (ok, data/error, id).
    Minimal,
}

impl fmt::Display for CompactLevel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Full => write!(f, "full"),
            Self::Compact => write!(f, "compact"),
            Self::Minimal => write!(f, "minimal"),
        }
    }
}

impl std::str::FromStr for CompactLevel {
    type Err = ();
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "full" => Ok(Self::Full),
            "compact" => Ok(Self::Compact),
            "minimal" | "min" => Ok(Self::Minimal),
            _ => Err(()),
        }
    }
}

/// A compact search result for token-efficient agent output.
///
/// Field names are abbreviated: `id` (not `doc_id`), `s` (not `score`),
/// `r` (not `rank`), `snip` (not `snippet`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompactHit {
    /// Stable result ID for follow-up commands (e.g., "R0", "R1").
    pub id: String,
    /// Document identifier.
    pub doc: String,
    /// Combined retrieval score before any cross-encoder reordering.
    pub s: f64,
    /// Cross-encoder score for this hit, absent for an unscored tail.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub rerank_score: Option<f32>,
    /// Rank position (0-based).
    pub r: usize,
    /// Optional snippet (omitted if absent).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub snip: Option<String>,
    /// 1-based line of the snippet's first query word (omitted if unknown).
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub line: Option<u32>,
}

/// Outcome for the requested stage, without the full candidate list.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompactRerank {
    pub status: RerankStageStatus,
    pub reason_code: String,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub model: Option<String>,
    /// Includes candidates outside the displayed page.
    pub reranked_hits: usize,
    pub elapsed_ms: u64,
}

/// A compact search response wrapping results with minimal metadata.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompactSearchResponse {
    /// Result count.
    pub n: usize,
    /// Compact hit list.
    pub hits: Vec<CompactHit>,
    /// Duration in milliseconds (omitted in minimal mode).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ms: Option<u64>,
    /// Search phase of these hits: `initial`, `refined` or `refinement_failed`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub phase: Option<String>,
    /// A fallback page alone cannot distinguish a failed stage from an unrequested one.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub rerank: Option<CompactRerank>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub quality_timeout: Option<QualityTimeoutPayload>,
    /// Observed stage failures remain actionable in compact and minimal output.
    /// These serialized plans are diagnostic data, never recovery authority.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub recovery_plans: BTreeMap<String, serde_json::Value>,
    /// Stable reason codes for semantic tiers that returned no signal.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub zero_signal: SemanticZeroSignals,
}

/// A compact error response.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompactError {
    /// Error code.
    pub code: String,
    /// Error message.
    pub msg: String,
    /// Exit code.
    pub exit: i32,
    /// Whether retryable.
    pub retry: bool,
}

/// A compact envelope wrapping either results or an error.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompactEnvelope {
    /// Success indicator.
    pub ok: bool,
    /// Compact results (when ok == true).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data: Option<CompactSearchResponse>,
    /// Compact error (when ok == false).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub err: Option<CompactError>,
    /// Warnings (omitted when empty).
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub w: Vec<String>,
}

// ─── Stable Result IDs ──────────────────────────────────────────────────────

/// Prefix for stable result IDs.
pub const RESULT_ID_PREFIX: &str = "R";

/// Generate a stable result ID from a rank index.
///
/// Format: `R{rank}` where rank is 0-based.
/// Example: `R0`, `R1`, `R42`.
#[must_use]
pub fn result_id(rank: usize) -> String {
    format!("{RESULT_ID_PREFIX}{rank}")
}

/// Parse a stable result ID back to a rank index.
///
/// Returns `None` if the ID doesn't match the `R{n}` pattern.
#[must_use]
pub fn parse_result_id(id: &str) -> Option<usize> {
    id.strip_prefix(RESULT_ID_PREFIX)
        .and_then(|n| n.parse::<usize>().ok())
}

/// A registry that maps stable result IDs to document identifiers within
/// a session or stream.
#[derive(Debug, Clone, Default)]
pub struct ResultIdRegistry {
    entries: Vec<ResultIdEntry>,
}

/// A single entry in the result ID registry.
#[derive(Debug, Clone, PartialEq)]
pub struct ResultIdEntry {
    /// Stable result ID (e.g., "R0").
    pub result_id: String,
    /// Document identifier.
    pub doc_id: String,
    /// Combined score at time of registration.
    pub score: f64,
}

impl ResultIdRegistry {
    /// Create an empty registry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Register a batch of results, assigning stable IDs.
    ///
    /// IDs are assigned sequentially starting from the current registry size.
    pub fn register_batch(&mut self, docs: &[(String, f64)]) -> Vec<String> {
        let start = self.entries.len();
        docs.iter()
            .enumerate()
            .map(|(i, (doc_id, score))| {
                let id = result_id(start + i);
                self.entries.push(ResultIdEntry {
                    result_id: id.clone(),
                    doc_id: doc_id.clone(),
                    score: *score,
                });
                id
            })
            .collect()
    }

    /// Look up a document ID by stable result ID.
    #[must_use]
    pub fn resolve(&self, id: &str) -> Option<&ResultIdEntry> {
        let rank = parse_result_id(id)?;
        self.entries.get(rank)
    }

    /// Number of registered results.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the registry is empty.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// All registered entries.
    #[must_use]
    pub fn entries(&self) -> &[ResultIdEntry] {
        &self.entries
    }
}

// ─── Query Templates ────────────────────────────────────────────────────────

/// Schema version for query templates.
pub const QUERY_TEMPLATE_VERSION: &str = "fsfs.template.v1";

/// A parameterized query template for common agent workflows.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QueryTemplate {
    /// Template name (e.g., `search_then_explain`).
    pub name: String,
    /// Human-readable description.
    pub description: String,
    /// Ordered steps in the template.
    pub steps: Vec<TemplateStep>,
}

/// A single step in a query template.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TemplateStep {
    /// Step command (e.g., "search", "explain").
    pub command: String,
    /// Parameter placeholders with default values.
    pub params: BTreeMap<String, TemplateParam>,
    /// Whether this step depends on the previous step's output.
    pub depends_on_previous: bool,
}

/// A template parameter with type information and defaults.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TemplateParam {
    /// Parameter description.
    pub description: String,
    /// Default value (if any).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub default: Option<String>,
    /// Whether this parameter is required.
    pub required: bool,
}

/// Built-in query templates for common agent workflows.
#[must_use]
pub fn builtin_templates() -> Vec<QueryTemplate> {
    vec![
        search_then_explain_template(),
        incremental_refinement_template(),
        batch_search_template(),
    ]
}

fn search_then_explain_template() -> QueryTemplate {
    QueryTemplate {
        name: "search_then_explain".into(),
        description: "Search for documents, then explain the top result's ranking.".into(),
        steps: vec![
            TemplateStep {
                command: "search".into(),
                params: BTreeMap::from([
                    (
                        "query".into(),
                        TemplateParam {
                            description: "Search query text".into(),
                            default: None,
                            required: true,
                        },
                    ),
                    (
                        "limit".into(),
                        TemplateParam {
                            description: "Maximum results to return".into(),
                            default: Some("10".into()),
                            required: false,
                        },
                    ),
                ]),
                depends_on_previous: false,
            },
            TemplateStep {
                command: "explain".into(),
                params: BTreeMap::from([(
                    "result_id".into(),
                    TemplateParam {
                        description: "Stable result ID from search (e.g., R0)".into(),
                        default: Some("R0".into()),
                        required: true,
                    },
                )]),
                depends_on_previous: true,
            },
        ],
    }
}

fn incremental_refinement_template() -> QueryTemplate {
    QueryTemplate {
        name: "incremental_refinement".into(),
        description: "Search with fast phase, optionally wait for refined results.".into(),
        steps: vec![
            TemplateStep {
                command: "search".into(),
                params: BTreeMap::from([
                    (
                        "query".into(),
                        TemplateParam {
                            description: "Search query text".into(),
                            default: None,
                            required: true,
                        },
                    ),
                    (
                        "stream".into(),
                        TemplateParam {
                            description: "Enable streaming mode for progressive results".into(),
                            default: Some("true".into()),
                            required: false,
                        },
                    ),
                ]),
                depends_on_previous: false,
            },
            TemplateStep {
                command: "search".into(),
                params: BTreeMap::from([
                    (
                        "query".into(),
                        TemplateParam {
                            description: "Same query (refined phase)".into(),
                            default: None,
                            required: true,
                        },
                    ),
                    (
                        "fast_only".into(),
                        TemplateParam {
                            description: "Set to false to get quality-refined results".into(),
                            default: Some("false".into()),
                            required: false,
                        },
                    ),
                ]),
                depends_on_previous: true,
            },
        ],
    }
}

fn batch_search_template() -> QueryTemplate {
    QueryTemplate {
        name: "batch_search".into(),
        description: "Execute multiple independent queries in sequence.".into(),
        steps: vec![TemplateStep {
            command: "search".into(),
            params: BTreeMap::from([
                (
                    "queries".into(),
                    TemplateParam {
                        description: "Comma-separated list of queries to execute".into(),
                        default: None,
                        required: true,
                    },
                ),
                (
                    "limit".into(),
                    TemplateParam {
                        description: "Maximum results per query".into(),
                        default: Some("5".into()),
                        required: false,
                    },
                ),
            ]),
            depends_on_previous: false,
        }],
    }
}

// ─── Compact Conversion ─────────────────────────────────────────────────────

/// Convert a search output envelope into the compact agent envelope.
///
/// Hit ids are the ids `fsfs explain <id>` accepts for the same search
/// (`R{n}`, `n` the 0-based rank). Minimal mode drops snippets and timing but keeps
/// each hit's line, which is how an agent opens the match.
#[must_use]
pub fn compactify(
    envelope: &OutputEnvelope<SearchPayload>,
    compact_level: CompactLevel,
) -> CompactEnvelope {
    if !envelope.ok {
        let err = envelope.error.as_ref().map(|e| CompactError {
            code: e.code.clone(),
            msg: e.message.clone(),
            exit: e.exit_code,
            retry: is_retryable_code(&e.code),
        });
        return CompactEnvelope {
            ok: false,
            data: None,
            err,
            w: compact_warnings(&envelope.warnings),
        };
    }

    let page = envelope.data.as_ref();
    let rerank = page.and_then(|payload| payload.rerank.as_ref());
    let hits: Vec<CompactHit> = page
        .into_iter()
        .flat_map(|payload| &payload.hits)
        .map(|hit| {
            let rank = hit.rank.saturating_sub(1);
            CompactHit {
                id: result_id(rank),
                doc: hit.path.clone(),
                s: hit.score,
                rerank_score: rerank
                    .and_then(|stage| stage.score_for_hit(hit))
                    .map(|row| row.score),
                r: rank,
                snip: match compact_level {
                    CompactLevel::Minimal => None,
                    _ => hit.snippet.clone(),
                },
                line: hit.line,
            }
        })
        .collect();

    let ms = match compact_level {
        CompactLevel::Minimal => None,
        _ => envelope.meta.duration_ms,
    };

    CompactEnvelope {
        ok: true,
        data: Some(CompactSearchResponse {
            n: hits.len(),
            hits,
            ms,
            phase: page.map(|payload| payload.phase.to_string()),
            rerank: rerank.map(|stage| CompactRerank {
                status: stage.status,
                reason_code: stage.reason_code.clone(),
                model: stage.model.clone(),
                reranked_hits: stage.reranked_hits,
                elapsed_ms: stage.elapsed_ms,
            }),
            quality_timeout: page.and_then(|payload| payload.quality_timeout.clone()),
            recovery_plans: page
                .map_or_else(BTreeMap::new, |payload| payload.recovery_plans.clone()),
            zero_signal: page.map_or_else(BTreeMap::new, |payload| payload.zero_signal.clone()),
        }),
        err: None,
        w: compact_warnings(&envelope.warnings),
    }
}

fn compact_warnings(warnings: &[OutputWarning]) -> Vec<String> {
    warnings.iter().map(|w| w.code.clone()).collect()
}

fn is_retryable_code(code: &str) -> bool {
    matches!(
        code,
        "embedding_failed"
            | "search_timeout"
            | "queue_full"
            | "reranker_unavailable"
            | "rerank_failed"
            | "io_error"
            | "subsystem_error"
    )
}

// ─── Tests ──────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::output_schema::{
        OutputEnvelope, OutputError, OutputErrorCode, OutputMeta, OutputWarningCode,
        SearchHitPayload, SearchOutputPhase,
    };

    fn sample_ts() -> &'static str {
        "2026-02-14T12:00:00Z"
    }

    // ─── Compact Level ────────────────────────────────────────────────

    #[test]
    fn compact_level_display_and_parse() {
        for (expected, text) in &[
            (CompactLevel::Full, "full"),
            (CompactLevel::Compact, "compact"),
            (CompactLevel::Minimal, "minimal"),
        ] {
            assert_eq!(expected.to_string(), *text);
            assert_eq!(text.parse::<CompactLevel>().unwrap(), *expected);
        }
        assert_eq!(
            "min".parse::<CompactLevel>().unwrap(),
            CompactLevel::Minimal
        );
        assert!("unknown".parse::<CompactLevel>().is_err());
    }

    // ─── Stable Result IDs ────────────────────────────────────────────

    #[test]
    fn result_id_generation() {
        assert_eq!(result_id(0), "R0");
        assert_eq!(result_id(42), "R42");
        assert_eq!(result_id(999), "R999");
    }

    #[test]
    fn result_id_parsing() {
        assert_eq!(parse_result_id("R0"), Some(0));
        assert_eq!(parse_result_id("R42"), Some(42));
        assert_eq!(parse_result_id("R999"), Some(999));
        assert_eq!(parse_result_id("X0"), None);
        assert_eq!(parse_result_id("R"), None);
        assert_eq!(parse_result_id("Rabc"), None);
        assert_eq!(parse_result_id(""), None);
    }

    #[test]
    fn result_id_registry_basics() {
        let mut registry = ResultIdRegistry::new();
        assert!(registry.is_empty());
        assert_eq!(registry.len(), 0);

        let ids = registry.register_batch(&[
            ("doc-a".into(), 0.95),
            ("doc-b".into(), 0.87),
            ("doc-c".into(), 0.72),
        ]);

        assert_eq!(ids, vec!["R0", "R1", "R2"]);
        assert_eq!(registry.len(), 3);
        assert!(!registry.is_empty());
    }

    #[test]
    fn result_id_registry_resolve() {
        let mut registry = ResultIdRegistry::new();
        registry.register_batch(&[("doc-a".into(), 0.95), ("doc-b".into(), 0.87)]);

        let entry = registry.resolve("R0").unwrap();
        assert_eq!(entry.doc_id, "doc-a");
        assert!((entry.score - 0.95).abs() < f64::EPSILON);

        let entry = registry.resolve("R1").unwrap();
        assert_eq!(entry.doc_id, "doc-b");

        assert!(registry.resolve("R2").is_none());
        assert!(registry.resolve("X0").is_none());
    }

    #[test]
    fn result_id_registry_sequential_batches() {
        let mut registry = ResultIdRegistry::new();

        let ids1 = registry.register_batch(&[("doc-a".into(), 0.95)]);
        assert_eq!(ids1, vec!["R0"]);

        let ids2 = registry.register_batch(&[("doc-b".into(), 0.80), ("doc-c".into(), 0.70)]);
        assert_eq!(ids2, vec!["R1", "R2"]);

        assert_eq!(registry.len(), 3);
        assert_eq!(registry.resolve("R2").unwrap().doc_id, "doc-c");
    }

    // ─── Query Templates ──────────────────────────────────────────────

    #[test]
    fn builtin_templates_are_well_formed() {
        let templates = builtin_templates();
        assert_eq!(templates.len(), 3);

        for template in &templates {
            assert!(!template.name.is_empty());
            assert!(!template.description.is_empty());
            assert!(!template.steps.is_empty());
            for step in &template.steps {
                assert!(!step.command.is_empty());
            }
        }
    }

    #[test]
    fn search_then_explain_template_structure() {
        let templates = builtin_templates();
        let t = templates
            .iter()
            .find(|t| t.name == "search_then_explain")
            .unwrap();
        assert_eq!(t.steps.len(), 2);
        assert_eq!(t.steps[0].command, "search");
        assert!(!t.steps[0].depends_on_previous);
        assert_eq!(t.steps[1].command, "explain");
        assert!(t.steps[1].depends_on_previous);
        assert!(t.steps[1].params.contains_key("result_id"));
    }

    #[test]
    fn templates_serialize_roundtrip() {
        let templates = builtin_templates();
        let json = serde_json::to_string(&templates).unwrap();
        let decoded: Vec<QueryTemplate> = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, templates);
    }

    // ─── Compact Conversion ───────────────────────────────────────────

    fn search_envelope(
        hits: &[(&str, f64, Option<&str>, Option<u32>)],
        meta: OutputMeta,
    ) -> OutputEnvelope<SearchPayload> {
        let hits = hits
            .iter()
            .enumerate()
            .map(|(index, (path, score, snippet, line))| SearchHitPayload {
                rank: index + 1,
                path: (*path).to_owned(),
                line: *line,
                score: *score,
                snippet: snippet.map(str::to_owned),
                lexical_rank: Some(index),
                semantic_rank: None,
                hash_rank: None,
                in_both_sources: false,
            })
            .collect::<Vec<_>>();
        let payload = SearchPayload::new("query", SearchOutputPhase::Refined, hits.len(), hits);
        OutputEnvelope::success(payload, meta, sample_ts())
    }

    #[test]
    fn compactify_success_envelope() {
        let env = search_envelope(
            &[
                ("doc-a", 0.95, Some("matched text"), Some(12)),
                ("doc-b", 0.80, None, None),
            ],
            OutputMeta::new("search", "json").with_duration_ms(42),
        );

        let compact = compactify(&env, CompactLevel::Compact);

        assert!(compact.ok);
        assert!(compact.err.is_none());
        let data = compact.data.unwrap();
        assert_eq!(data.n, 2);
        assert_eq!(data.hits[0].id, "R0");
        assert_eq!(data.hits[0].doc, "doc-a");
        assert!((data.hits[0].s - 0.95).abs() < f64::EPSILON);
        assert_eq!(data.hits[0].snip.as_deref(), Some("matched text"));
        assert_eq!(data.hits[0].line, Some(12));
        assert_eq!(data.hits[1].id, "R1");
        assert_eq!(data.hits[1].line, None);
        assert_eq!(data.ms, Some(42));
        assert_eq!(data.phase.as_deref(), Some("refined"));
    }

    #[test]
    fn compactify_minimal_strips_optional_fields() {
        let env = search_envelope(
            &[("doc-a", 0.95, Some("snippet"), Some(7))],
            OutputMeta::new("search", "json").with_duration_ms(42),
        );

        let data = compactify(&env, CompactLevel::Minimal).data.unwrap();
        // Minimal mode strips snippets and duration, keeps the location.
        assert!(data.hits[0].snip.is_none());
        assert!(data.ms.is_none());
        assert_eq!(data.hits[0].line, Some(7));
    }

    fn compact_pages(env: &OutputEnvelope<SearchPayload>) -> [CompactSearchResponse; 3] {
        [
            crate::OutputFormat::Json,
            crate::OutputFormat::Jsonl,
            crate::OutputFormat::Toon,
        ]
        .map(|format| {
            let mut bytes = Vec::new();
            assert!(
                crate::adapters::format_emitter::emit_compact_search_envelope(
                    env, format, &mut bytes,
                )
                .unwrap()
            );
            let text = std::str::from_utf8(&bytes).unwrap();
            let decoded: CompactEnvelope = if format == crate::OutputFormat::Toon {
                let value = toon_format::decode_default::<serde_json::Value>(text).unwrap();
                serde_json::from_value(value).unwrap()
            } else {
                serde_json::from_str(text).unwrap()
            };
            decoded.data.unwrap()
        })
    }

    #[test]
    fn compact_search_preserves_rerank_without_exposing_other_candidates() {
        use crate::output_schema::{RerankHitScore, RerankStagePayload};

        let mut env = search_envelope(
            &[("shown.rs", 0.125, None, None)],
            OutputMeta::new("search", "json"),
        );
        let mut stage = RerankStagePayload::skipped("query.stage.rerank.applied", 3);
        stage.status = RerankStageStatus::Applied;
        stage.model = Some("ms-marco-minilm-l-6-v2".to_owned());
        stage.elapsed_ms = 37;
        stage.reranked_hits = 2;
        stage.scores = vec![
            RerankHitScore {
                rank: 1,
                path: "shown.rs".to_owned(),
                score: 0.75,
                original_rank: 2,
                logit: Some(1.1),
            },
            RerankHitScore {
                rank: 2,
                path: "outside.rs".to_owned(),
                score: 0.5,
                original_rank: 1,
                logit: None,
            },
        ];
        env.data.as_mut().unwrap().rerank = Some(stage);
        let minimal = compactify(&env, CompactLevel::Minimal).data.unwrap();
        for page in compact_pages(&env).into_iter().chain([minimal]) {
            let json = serde_json::to_string(&page).unwrap();
            assert!(!json.contains("outside.rs"));
            assert!(!json.contains("logit"));
            let stage = page.rerank.unwrap();
            assert_eq!(stage.status, RerankStageStatus::Applied);
            assert_eq!(stage.reranked_hits, 2);
            assert_eq!(stage.elapsed_ms, 37);
            assert_eq!(stage.model.as_deref(), Some("ms-marco-minilm-l-6-v2"));
            assert_eq!(page.hits.len(), 1);
            assert_eq!(page.hits[0].id, "R0");
            assert_eq!(page.hits[0].s.to_bits(), 0.125_f64.to_bits());
            assert_eq!(page.hits[0].rerank_score, Some(0.75));
        }

        for (status, reason) in [
            (
                RerankStageStatus::Skipped,
                "query.stage.rerank.disabled.no_quality",
            ),
            (RerankStageStatus::Failed, "query.stage.rerank.timeout"),
        ] {
            let mut skipped = RerankStagePayload::skipped(reason, 3);
            skipped.status = status;
            env.data.as_mut().unwrap().rerank = Some(skipped);
            for page in compact_pages(&env) {
                assert_eq!(page.hits[0].rerank_score, None);
                let outcome = page.rerank.unwrap();
                assert_eq!(outcome.reason_code, reason);
                assert_eq!(outcome.status, status);
            }
        }
    }

    #[test]
    fn compact_search_preserves_stage_recovery_in_machine_formats() {
        use frankensearch_core::recovery_plan::{
            InteractionPolicy, NetworkPolicy, RecoveryPolicy, RecoveryRequest, RequestMode,
            SemanticReadiness,
        };
        use frankensearch_core::types::RetrievalTopology;

        let policy = RecoveryPolicy {
            interaction: InteractionPolicy::NonInteractive,
            network: NetworkPolicy::Offline,
            acquisition_authorization: None,
        };
        let plans = [
            ("retrieve.fast.unavailable", RetrievalTopology::FastOnly),
            (
                "retrieve.quality.unavailable",
                RetrievalTopology::QualityOnly,
            ),
        ]
        .into_iter()
        .map(|(key, requested_topology)| {
            let plan = crate::degradation_advisor::recovery_plan_for_readiness(
                &SemanticReadiness::ReadinessUnproven,
                RecoveryRequest {
                    mode: RequestMode::Hybrid,
                    requested_topology,
                },
                &policy,
                None,
                0,
            )
            .unwrap();
            (key.to_owned(), serde_json::to_value(plan).unwrap())
        })
        .collect::<BTreeMap<_, _>>();
        let mut env = search_envelope(
            &[("retained.rs", 0.95, Some("lexical match"), Some(7))],
            OutputMeta::new("search", "json").with_duration_ms(42),
        );
        let payload = env.data.as_mut().unwrap();
        payload.phase = SearchOutputPhase::RefinementFailed;
        payload.recovery_plans.clone_from(&plans);
        let zero_signal = SemanticZeroSignals::from([
            (
                "fast".to_owned(),
                [
                    "zerosignal.request.filter_eliminated_all".to_owned(),
                    "zerosignal.request.zero_norm_query".to_owned(),
                ]
                .into(),
            ),
            (
                "quality".to_owned(),
                ["zerosignal.availability.no_usable_vectors".to_owned()].into(),
            ),
        ]);
        payload.zero_signal.clone_from(&zero_signal);

        for data in compact_pages(&env) {
            assert_eq!(data.phase.as_deref(), Some("refinement_failed"));
            assert_eq!(data.recovery_plans, plans);
            assert_eq!(data.zero_signal, zero_signal);
            assert_eq!(data.hits[0].doc, "retained.rs");
            assert_eq!(data.hits[0].line, Some(7));
        }
        let minimal = compactify(&env, CompactLevel::Minimal).data.unwrap();
        assert_eq!(minimal.recovery_plans, plans);
        assert_eq!(minimal.zero_signal, zero_signal);
        assert!(minimal.ms.is_none());
        assert!(minimal.hits[0].snip.is_none());
    }

    #[test]
    fn compact_search_retains_the_expired_quality_budget() {
        let mut env = search_envelope(
            &[("retained.rs", 0.2, None, None)],
            OutputMeta::new("search", "json"),
        );
        let timeout = QualityTimeoutPayload {
            budget_ms: 500,
            elapsed_ms: 541,
            reason_code: "query.quality.timeout".to_owned(),
        };
        let payload = env.data.as_mut().unwrap();
        payload.phase = SearchOutputPhase::RefinementFailed;
        payload.quality_timeout = Some(timeout.clone());
        let minimal = compactify(&env, CompactLevel::Minimal).data.unwrap();
        for data in compact_pages(&env).into_iter().chain([minimal]) {
            assert_eq!(data.quality_timeout.as_ref(), Some(&timeout));
            assert!(data.rerank.is_none());
            assert_eq!(data.hits[0].doc, "retained.rs");
        }
    }

    #[test]
    fn compactify_error_envelope() {
        let err = OutputError::new(OutputErrorCode::SEARCH_TIMEOUT, "timeout after 50ms", 1);
        let env: OutputEnvelope<SearchPayload> =
            OutputEnvelope::error(err, OutputMeta::new("search", "json"), sample_ts());

        let compact = compactify(&env, CompactLevel::Compact);

        assert!(!compact.ok);
        assert!(compact.data.is_none());
        let err = compact.err.unwrap();
        assert_eq!(err.code, "search_timeout");
        assert!(err.retry); // search_timeout is retryable
        assert_eq!(err.exit, 1);
    }

    #[test]
    fn compactify_with_warnings() {
        let env = search_envelope(&[], OutputMeta::new("search", "json")).with_warnings(vec![
            OutputWarning::new(OutputWarningCode::DEGRADED_MODE, "quality skipped"),
            OutputWarning::new(OutputWarningCode::FAST_ONLY_RESULTS, "fast only"),
        ]);

        let compact = compactify(&env, CompactLevel::Compact);

        assert_eq!(compact.w, vec!["degraded_mode", "fast_only_results"]);
    }

    /// A compact id is the `R{n}` id `fsfs explain` resolves for the same
    /// search: `n` is the 0-based rank, not a position in some registry.
    #[test]
    fn compactify_ids_are_the_explain_result_ids() {
        let env = search_envelope(
            &[
                ("a", 0.9, None, None),
                ("b", 0.8, None, None),
                ("c", 0.7, None, None),
            ],
            OutputMeta::new("search", "json"),
        );
        let payload = env.data.as_ref().unwrap();
        let data = compactify(&env, CompactLevel::Compact).data.unwrap();
        for (compact, hit) in data.hits.iter().zip(&payload.hits) {
            assert_eq!(parse_result_id(&compact.id), Some(hit.rank - 1));
            assert_eq!(compact.r, hit.rank - 1);
            assert_eq!(compact.doc, hit.path);
        }
    }

    // ─── Retryability ─────────────────────────────────────────────────

    #[test]
    fn retryable_codes() {
        assert!(is_retryable_code("embedding_failed"));
        assert!(is_retryable_code("search_timeout"));
        assert!(is_retryable_code("queue_full"));
        assert!(is_retryable_code("io_error"));
        assert!(!is_retryable_code("invalid_config"));
        assert!(!is_retryable_code("index_corrupted"));
        assert!(!is_retryable_code("unknown"));
    }

    // ─── CompactHit Serialization ─────────────────────────────────────

    #[test]
    fn compact_hit_omits_null_snippet() {
        let hit = CompactHit {
            id: "R0".into(),
            doc: "doc-a".into(),
            s: 0.95,
            rerank_score: None,
            r: 0,
            snip: None,
            line: None,
        };
        let json = serde_json::to_string(&hit).unwrap();
        assert!(!json.contains("snip"));
        assert!(!json.contains("line"));

        let hit_with_snip = CompactHit {
            id: "R1".into(),
            doc: "doc-b".into(),
            s: 0.87,
            rerank_score: None,
            r: 1,
            snip: Some("matched text".into()),
            line: Some(3),
        };
        let json = serde_json::to_string(&hit_with_snip).unwrap();
        assert!(json.contains("\"snip\":\"matched text\""));
        assert!(json.contains("\"line\":3"));
    }

    #[test]
    fn compact_envelope_serialization() {
        let envelope = CompactEnvelope {
            ok: true,
            data: Some(CompactSearchResponse {
                n: 1,
                hits: vec![CompactHit {
                    id: "R0".into(),
                    doc: "doc-a".into(),
                    s: 0.95,
                    rerank_score: None,
                    r: 0,
                    snip: None,
                    line: None,
                }],
                ms: Some(15),
                phase: Some("initial".into()),
                rerank: None,
                quality_timeout: None,
                recovery_plans: BTreeMap::new(),
                zero_signal: BTreeMap::new(),
            }),
            err: None,
            w: Vec::new(),
        };

        let json = serde_json::to_string(&envelope).unwrap();
        // Error and warnings should be omitted when absent/empty
        assert!(!json.contains("\"err\""));
        assert!(!json.contains("\"w\""));
        assert!(!json.contains("recovery_plans"));
        assert!(!json.contains("zero_signal"));
        assert!(!json.contains("rerank"));
        assert!(!json.contains("quality_timeout"));
        assert!(json.contains("\"ok\":true"));
        assert!(json.contains("\"id\":\"R0\""));
        let legacy: CompactEnvelope = serde_json::from_str(&json).unwrap();
        let legacy_data = legacy.data.unwrap();
        assert!(legacy_data.recovery_plans.is_empty());
        assert!(legacy_data.zero_signal.is_empty());
    }
}
