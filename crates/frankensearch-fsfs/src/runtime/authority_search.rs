//! Explicit reads of one trusted native fixed-authority generation.
//!
//! This route never opens an ordinary fsfs catalog, follows FSFS-CURRENT, or
//! infers a producer from an artifact. The selection receipt is caller trust;
//! the admitted native snapshot owns retrieval and source hydration together.

use std::collections::BTreeMap;
use std::future::Future;
use std::io::{self, Write};
use std::sync::Arc;
use std::task::Poll;
use std::time::{Duration, Instant};

use asupersync::Cx;
use frankensearch::native_ann::{
    NativeGenerationKeywordReader, NativeGenerationReceipt, NativeGenerationSnapshot,
    NativeGenerationTopology, NativePhaseCandidates, NativeSearchPhase,
};
use frankensearch_core::parsed_query::normalize_query_negations;
use frankensearch_core::{
    Embedder, EmbedderTierTag, ExplainedSource, ExplanationPhase, HitExplanation, LexicalTermScore,
    ParsedQuery, Reranker, ScoreComponent, ScoredResult, SearchError, SearchResult,
    with_cancellation,
};
use frankensearch_fusion::RrfConfig;
use serde::ser::SerializeMap;
use serde::{Serialize, Serializer};

use super::{
    FsfsRuntime, SearchFilterExpr, SearchStreamWriter, iso_timestamp_now, pressure_timestamp_ms,
    retained_search_checkpoint,
};
use crate::adapters::format_emitter::{
    emit_envelope, emit_stream_frame, meta_for_format, with_buffered_output,
};
use crate::config::DegradationOverrideMode;
use crate::output_schema::{OutputEnvelope, output_error_from};
use crate::query_planning::QueryPlanner;
use crate::stream_protocol::{
    StreamEvent, StreamFrame, StreamProgressEvent, StreamResultEvent, StreamStartedEvent,
    terminal_event_completed, terminal_event_from_error,
};

#[path = "authority_search_output.rs"]
mod output;

pub(super) const DEFAULT_IMAGE_BYTES: usize = 256 * 1024 * 1024;
pub(super) const DEFAULT_SOURCE_BYTES: usize = 16 * 1024 * 1024;
const SNIPPET_CHARS: usize = 480;

#[path = "authority_keyword_search.rs"]
mod keywords;
#[path = "authority_visibility_search.rs"]
mod visibility;
use keywords::AuthorityRead;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AuthorityMode {
    Lexical,
    Fast,
    Quality,
    Full,
    Partial,
}

impl AuthorityMode {
    fn select(receipt: &NativeGenerationReceipt, requested: Option<&str>) -> SearchResult<Self> {
        let mode = match requested {
            Some("lexical" | "source-only") => Self::Lexical,
            Some("fast") => Self::Fast,
            Some("quality") => Self::Quality,
            Some("full") => Self::Full,
            Some("partial") => Self::Partial,
            None => match receipt.topology() {
                NativeGenerationTopology::FastOnly
                | NativeGenerationTopology::PartialQuality { .. } => Self::Fast,
                NativeGenerationTopology::QualityOnly => Self::Quality,
                NativeGenerationTopology::FullProgressive => Self::Full,
            },
            Some(_) => {
                return Err(refused(
                    "mode",
                    "expected lexical|source-only|fast|quality|full|partial",
                ));
            }
        };
        let permitted = match receipt.topology() {
            NativeGenerationTopology::FastOnly => matches!(mode, Self::Lexical | Self::Fast),
            NativeGenerationTopology::QualityOnly => matches!(mode, Self::Lexical | Self::Quality),
            NativeGenerationTopology::FullProgressive => mode != Self::Partial,
            NativeGenerationTopology::PartialQuality { .. } => {
                matches!(mode, Self::Lexical | Self::Fast | Self::Partial)
            }
        };
        if !permitted {
            return Err(refused(
                "mode",
                "requested tier or coverage is unavailable; full and quality modes require complete quality coverage, and partial mode requires a partial-quality generation",
            ));
        }
        Ok(mode)
    }

    const fn as_str(self) -> &'static str {
        match self {
            Self::Lexical => "lexical",
            Self::Fast => "fast",
            Self::Quality => "quality",
            Self::Full => "full",
            Self::Partial => "partial",
        }
    }

    const fn needs_fast(self) -> bool {
        matches!(self, Self::Fast | Self::Full | Self::Partial)
    }

    const fn needs_quality(self) -> bool {
        matches!(self, Self::Quality | Self::Full | Self::Partial)
    }
}

#[derive(Serialize)]
struct AuthoritySearchHit {
    #[serde(flatten, serialize_with = "serialize_authority_result")]
    result: ScoredResult,
    /// Content comes from the same retained Quill image as the ranked hit.
    snippet: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    title: Option<String>,
    /// A path is reported only when the retained source explicitly stored one.
    #[serde(skip_serializing_if = "Option::is_none")]
    source_path: Option<String>,
}

fn serialize_authority_result<S>(result: &ScoredResult, serializer: S) -> Result<S::Ok, S::Error>
where
    S: Serializer,
{
    let ScoredResult {
        doc_id,
        score,
        source,
        index,
        fast_score,
        quality_score,
        lexical_score,
        rerank_score,
        explanation,
        metadata,
    } = result;
    let mut fields = serializer.serialize_map(Some(10))?;
    fields.serialize_entry("doc_id", doc_id)?;
    // Match the explanation's exact widening of the retrieval scores so
    // a score retains its value wherever it appears in the same result.
    fields.serialize_entry("score", &f64::from(*score))?;
    fields.serialize_entry("source", source)?;
    fields.serialize_entry("index", index)?;
    fields.serialize_entry("fast_score", &fast_score.map(f64::from))?;
    fields.serialize_entry("quality_score", &quality_score.map(f64::from))?;
    fields.serialize_entry("lexical_score", &lexical_score.map(f64::from))?;
    fields.serialize_entry("rerank_score", &rerank_score.map(f64::from))?;
    fields.serialize_entry("explanation", explanation)?;
    fields.serialize_entry("metadata", metadata)?;
    fields.end()
}

#[derive(Serialize)]
struct AuthorityPage {
    #[serde(flatten)]
    evidence: serde_json::Value,
    mode: &'static str,
    phase: &'static str,
    results: Vec<AuthoritySearchHit>,
}

struct AuthorityRerank {
    runtime: FsfsRuntime,
    model: std::sync::OnceLock<Arc<dyn Reranker>>,
    window: usize,
}

impl AuthorityRerank {
    async fn load(&self, cx: &Cx) -> SearchResult<&dyn Reranker> {
        let model = self.runtime.prepared_reranker(cx).await?.ok_or_else(|| {
            SearchError::RerankerUnavailable {
                model: super::FSFS_RERANKER_MODEL_ID.to_owned(),
            }
        })?;
        Ok(self.model.get_or_init(|| model).as_ref())
    }
}

fn refused(field: &str, reason: &str) -> SearchError {
    SearchError::InvalidConfig {
        field: format!("search.authority_{field}"),
        value: "native_receipt".to_owned(),
        reason: reason.to_owned(),
    }
}

impl FsfsRuntime {
    #[allow(clippy::future_not_send)]
    pub(super) async fn run_authority_search(&self, cx: &Cx) -> SearchResult<()> {
        // Keep the async command Send for the caller's runtime task. A
        // StdoutLock cannot be held across model or retrieval suspension.
        let load = |tier| async move {
            let runtime = self.clone();
            let load = move || match tier {
                EmbedderTierTag::Fast => runtime.resolve_fast_embedder(),
                EmbedderTierTag::Quality => runtime.resolve_quality_embedder()?.ok_or_else(|| {
                    SearchError::EmbedderUnavailable {
                        model: runtime.config.indexing.quality_model.clone(),
                        reason:
                            "the selected authority query requires an available quality producer"
                                .to_owned(),
                    }
                }),
            };
            if cx.blocking_pool_handle().is_some() {
                Self::search_blocking(cx, load).await?
            } else {
                load()
            }
        };
        Box::pin(self.run_authority_search_with_writer_and_loader(cx, &mut io::stdout(), load))
            .await
    }

    fn authority_rerank_requested(&self) -> bool {
        self.cli_input
            .overrides
            .rerank
            .unwrap_or(self.config.search.rerank)
    }

    fn authority_explain_requested(&self) -> bool {
        self.cli_input
            .overrides
            .explain
            .unwrap_or(self.config.search.explain)
    }

    fn validate_authority_policy(&self, mode: AuthorityMode, rerank: bool) -> SearchResult<()> {
        if self
            .cli_input
            .overrides
            .ranking_priors
            .unwrap_or(self.config.search.ranking_priors)
            || self.config.search.shadow_mode
        {
            return Err(refused(
                "policy",
                "native receipt search does not support fsfs ranking priors or shadow observations",
            ));
        }
        if self
            .cli_input
            .overrides
            .degradation_override
            .unwrap_or(self.config.pressure.degradation_override)
            != DegradationOverrideMode::Auto
        {
            return Err(refused(
                "policy",
                "select the native mode explicitly with --authority-mode; pressure degradation overrides cannot change a trusted receipt query",
            ));
        }
        if (mode.needs_quality() || rerank)
            && (self
                .cli_input
                .overrides
                .fast_only
                .unwrap_or(self.config.search.fast_only)
                || self.quality_work_deferred()
                || !self
                    .cli_input
                    .overrides
                    .profile
                    .unwrap_or(self.config.pressure.profile)
                    .quality_enabled()
                || self
                    .cli_input
                    .overrides
                    .hard_pause_requested
                    .unwrap_or(self.config.pressure.hard_pause_requested)
                || self
                    .cli_input
                    .overrides
                    .quality_circuit_open
                    .unwrap_or(self.config.pressure.quality_circuit_open))
        {
            return Err(refused(
                "policy",
                "the selected mode or reranking requires quality work; choose a profile that permits quality, disable search.fast_only with --no-fast-only, and clear deferred-quality, hard-pause, and quality-circuit policy",
            ));
        }
        if mode != AuthorityMode::Lexical {
            self.validate_registered_local_model_intent()?;
        }
        if mode.needs_fast() {
            self.selected_fast_model_id()?;
        }
        if mode.needs_quality()
            && super::select_quality_model(&self.config.indexing.quality_model)?.is_none()
        {
            return Err(refused(
                "quality",
                "the selected mode requires indexing.quality_model to name its independently configured producer",
            ));
        }
        Ok(())
    }

    fn plan_authority_rerank(
        &self,
        query: &str,
        limit: usize,
        available: usize,
    ) -> Option<AuthorityRerank> {
        if limit == 0 {
            return None;
        }
        let mut runtime = self.clone();
        runtime.config.search.rerank = true;
        runtime.config.search.fast_only = self
            .cli_input
            .overrides
            .fast_only
            .unwrap_or(self.config.search.fast_only);
        runtime.config.pressure.profile = self
            .cli_input
            .overrides
            .profile
            .unwrap_or(self.config.pressure.profile);
        let window = QueryPlanner::from_fsfs(&runtime.config)
            .budget_for_query(query, Some(Self::resolve_planning_limit(limit)))
            .rerank_depth
            .min(available);
        if window == 0 {
            return None;
        }
        Some(AuthorityRerank {
            runtime,
            model: std::sync::OnceLock::new(),
            window,
        })
    }

    async fn with_authority_rerank_deadline<F, T>(
        &self,
        cx: &Cx,
        started: Instant,
        deadline: asupersync::types::Time,
        work: F,
    ) -> SearchResult<T>
    where
        F: Future<Output = SearchResult<T>>,
    {
        let budget_ms = self.config.search.rerank_timeout_ms;
        with_cancellation(cx, "rerank", async {
            let mut timed = std::pin::pin!(asupersync::time::timeout_at(deadline, work));
            std::future::poll_fn(|task_cx| {
                if let Err(error) =
                    Self::rerank_deadline_checkpoint(cx, deadline, started, budget_ms)
                {
                    return Poll::Ready(Err(error));
                }
                let result = timed.as_mut().poll(task_cx);
                // Retained-source loading and synchronous inference can cross
                // the deadline within one poll. Refuse their late result too.
                if let Err(error) =
                    Self::rerank_deadline_checkpoint(cx, deadline, started, budget_ms)
                {
                    return Poll::Ready(Err(error));
                }
                result.map(|result| {
                    result.unwrap_or_else(|_| {
                        Err(SearchError::SearchTimeout {
                            elapsed_ms: u64::try_from(started.elapsed().as_millis())
                                .unwrap_or(u64::MAX),
                            budget_ms,
                        })
                    })
                })
            })
            .await
        })
        .await
    }

    /// The injectable loader changes only model acquisition. Receipt/root,
    /// producer, native query, and retained source admission always run here.
    #[allow(clippy::future_not_send, clippy::too_many_lines)]
    pub(super) async fn run_authority_search_with_writer_and_loader<W, F, Fut>(
        &self,
        cx: &Cx,
        writer: &mut W,
        load: F,
    ) -> SearchResult<()>
    where
        W: Write,
        F: FnMut(EmbedderTierTag) -> Fut,
        Fut: Future<Output = SearchResult<Arc<dyn Embedder>>>,
    {
        if !self.cli_input.stream {
            let started = Instant::now();
            return self
                .execute_authority_query(cx, load, |payload, snapshot| {
                    let elapsed_ms =
                        u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
                    with_buffered_output(writer, |writer| {
                        match self.cli_input.format {
                            crate::OutputFormat::Table => {
                                return output::write_table(&payload, snapshot, elapsed_ms, writer);
                            }
                            crate::OutputFormat::Csv => {
                                return output::write_csv(&payload, snapshot, writer);
                            }
                            _ => {}
                        }
                        let envelope = OutputEnvelope::success(
                            payload,
                            meta_for_format("search", self.cli_input.format)
                                .with_duration_ms(elapsed_ms),
                            iso_timestamp_now(),
                        );
                        emit_envelope(&envelope, self.cli_input.format, writer)
                    })
                })
                .await;
        }
        self.cli_input.validate_authority_selection()?;
        let stream_id = format!("search-{}-{}", pressure_timestamp_ms(), std::process::id());
        let mut writer = SearchStreamWriter {
            inner: writer,
            failed: false,
            wrote: false,
        };
        let format = self.cli_input.format;
        let mut seq = 0;
        let mut send = |writer: &mut SearchStreamWriter<'_, W>,
                        event: StreamEvent<AuthoritySearchHit>,
                        evidence| {
            let mut frame = StreamFrame::new(&stream_id, seq, iso_timestamp_now(), "search", event);
            frame.native_authority = evidence;
            emit_stream_frame(&frame, format, writer)?;
            seq += 1;
            Ok::<(), SearchError>(())
        };
        let started = StreamStartedEvent::new(
            &stream_id,
            self.cli_input.query.as_deref().unwrap_or_default(),
            format.to_string(),
        );
        let result = async {
            send(&mut writer, StreamEvent::Started(started), None)?;
            self.execute_authority_query(cx, load, |page, _snapshot| {
                let AuthorityPage {
                    mut evidence,
                    mode,
                    phase,
                    results,
                } = page;
                let stage = match (phase, mode) {
                    ("reranked", _) => "rerank",
                    ("refined", _) | (_, "quality") => "retrieve.quality",
                    (_, "lexical") => "retrieve.lexical",
                    _ => "retrieve.fast",
                };
                let progress = StreamProgressEvent {
                    stage: stage.into(),
                    completed_units: results.len() as u64,
                    total_units: None,
                    reason_code: format!("query.stream.{phase}_ready"),
                    message: format!("{phase} results ready"),
                    zero_signal: BTreeMap::new(),
                    recovery_plans: BTreeMap::new(),
                };
                evidence["mode"] = mode.into();
                evidence["phase"] = phase.into();
                send(&mut writer, StreamEvent::Progress(progress), Some(evidence))?;
                for (index, item) in results.into_iter().enumerate() {
                    retained_search_checkpoint(cx)?;
                    send(
                        &mut writer,
                        StreamEvent::Result(StreamResultEvent {
                            rank: index as u64 + 1,
                            item,
                        }),
                        None,
                    )?;
                }
                Ok(())
            })
            .await
        }
        .await;
        let terminal = match &result {
            Ok(()) => terminal_event_completed(),
            Err(err) => terminal_event_from_error(err, 0, 3),
        };
        if writer.wrote && !writer.failed {
            if let Err(err) = send(&mut writer, StreamEvent::Terminal(terminal), None) {
                // TOON can reject a user-controlled error string before writing any bytes.
                if !writer.failed {
                    send(
                        &mut writer,
                        StreamEvent::Terminal(terminal_event_from_error(&err, 0, 3)),
                        None,
                    )
                    .map_err(|error| writer.mark_error_if_output_owned(error, output_error_from))?;
                }
                return Err(writer.mark_error_if_output_owned(err, output_error_from));
            }
        }
        result.map_err(|error| writer.mark_error_if_output_owned(error, output_error_from))
    }

    #[allow(clippy::future_not_send, clippy::too_many_lines)]
    async fn execute_authority_query<F, Fut>(
        &self,
        cx: &Cx,
        mut load: F,
        mut publish: impl FnMut(AuthorityPage, AuthorityRead<'_>) -> SearchResult<()>,
    ) -> SearchResult<()>
    where
        F: FnMut(EmbedderTierTag) -> Fut,
        Fut: Future<Output = SearchResult<Arc<dyn Embedder>>>,
    {
        retained_search_checkpoint(cx)?;
        if self.cli_input.visibility_scope {
            return self
                .execute_authority_visibility_query(cx, None, load, publish)
                .await;
        }
        self.cli_input.validate_authority_selection()?;
        let path = self
            .cli_input
            .authority_receipt
            .as_deref()
            .ok_or_else(|| refused("receipt", "search requires --authority-receipt PATH"))?;
        let query = self
            .cli_input
            .query
            .as_deref()
            .ok_or_else(|| refused("query", "missing search query argument"))?;
        let query = Self::normalize_search_query(query);
        if query.is_empty() {
            return Err(refused("query", "search query must not be empty"));
        }
        let filter = SearchFilterExpr::parse(self.cli_input.filter.as_deref().unwrap_or_default())?;
        let receipt = NativeGenerationReceipt::read(path)?;
        // A complement only needs the retained lexical inventory. Preserve
        // explicit tier selection and its producer/coverage admission contract.
        let complement = Self::is_lexical_complement_query(&query);
        let requested = self
            .cli_input
            .authority_mode
            .as_deref()
            .or_else(|| complement.then_some("lexical"));
        let mode = AuthorityMode::select(&receipt, requested)?;
        let rerank_requested = self.authority_rerank_requested();
        let rerank_eligible = rerank_requested && !complement;
        self.validate_authority_policy(mode, rerank_eligible)?;
        let explain = self.authority_explain_requested();
        let max_image_bytes = self
            .cli_input
            .authority_max_image_bytes
            .unwrap_or(DEFAULT_IMAGE_BYTES);
        let max_source_bytes = self
            .cli_input
            .authority_max_source_bytes
            .unwrap_or(DEFAULT_SOURCE_BYTES);
        if requested == Some("source-only") {
            if rerank_requested {
                return Err(refused(
                    "rerank",
                    "source-only search requires model-free BM25; use --no-rerank",
                ));
            }
            return self
                .execute_source_keywords(
                    cx,
                    &receipt,
                    &query,
                    filter,
                    max_image_bytes,
                    max_source_bytes,
                    explain,
                    publish,
                )
                .await;
        }
        let current = self.cli_input.authority_current_receipt.clone();
        let selected = receipt.clone();
        let context = cx.clone();
        let open = move || {
            let (root, snapshot) =
                selected.open_read_selection(&context, current.as_deref(), max_image_bytes)?;
            // Evaluate the ordinary filesystem predicate on the pinned document
            // inventory. Stored fields are read only to hydrate ranked winners.
            let scope = filter
                .map(|expr| snapshot.scope_by_doc_id(&context, |id| expr.matches_doc_id(id)))
                .transpose()?;
            Ok::<_, SearchError>((root, snapshot, scope))
        };
        let (_root, snapshot, scope) = if cx.blocking_pool_handle().is_some() {
            Self::search_blocking(cx, open).await??
        } else {
            open()?
        };
        retained_search_checkpoint(cx)?;
        let eligible_documents = scope.as_ref().map(|scope| scope.len());
        let available = match eligible_documents {
            Some(count) => count,
            None => usize::try_from(snapshot.metadata().total_documents).map_err(|_| {
                refused(
                    "limit",
                    "the admitted live document count does not fit this platform",
                )
            })?,
        };
        let requested = self
            .cli_input
            .overrides
            .limit
            .unwrap_or(self.config.search.default_limit);
        let limit = if requested == 0 {
            available
        } else {
            requested.min(available)
        };
        let rerank = if rerank_eligible {
            self.plan_authority_rerank(&query, limit, available)
        } else {
            None
        };
        let fast = if mode.needs_fast() {
            Some(
                with_cancellation(cx, "fsfs.authority.fast_model", async {
                    load(EmbedderTierTag::Fast).await
                })
                .await?,
            )
        } else {
            None
        };
        retained_search_checkpoint(cx)?;
        let mut quality_runtime = self.clone();
        let defer_quality =
            self.cli_input.stream && matches!(mode, AuthorityMode::Full | AuthorityMode::Partial);
        let quality = if mode.needs_quality() && !defer_quality {
            // Model loading and every required quality phase share one
            // absolute budget. Buffered full queries admit both producers before
            // Initial, so that admission and Initial also consume this budget.
            quality_runtime.quality_budget_started_at = Some(cx.now());
            Some(
                quality_runtime
                    .with_quality_deadline(cx, load(EmbedderTierTag::Quality))
                    .await?,
            )
        } else {
            None
        };
        retained_search_checkpoint(cx)?;

        let hydrate = async |phase: &'static str, results, candidates, evaluated: usize| {
            retained_search_checkpoint(cx)?;
            let mut page = if cx.blocking_pool_handle().is_some() {
                let selected = receipt.clone();
                let snapshot = Arc::clone(&snapshot);
                let context = cx.clone();
                let query = query.clone();
                Self::search_blocking(cx, move || {
                    authority_payload(
                        &context,
                        &selected,
                        AuthorityRead::Complete(&snapshot),
                        &query,
                        mode,
                        phase,
                        results,
                        candidates,
                        max_source_bytes,
                        eligible_documents,
                        explain,
                    )
                })
                .await?
            } else {
                authority_payload(
                    cx,
                    &receipt,
                    AuthorityRead::Complete(&snapshot),
                    &query,
                    mode,
                    phase,
                    results,
                    candidates,
                    max_source_bytes,
                    eligible_documents,
                    explain,
                )
            }?;
            if rerank_requested {
                page.evidence["rerank_requested"] = true.into();
                page.evidence["rerank_applied"] = (phase == "reranked").into();
                page.evidence["rerank_window"] =
                    rerank.as_ref().map_or(0, |plan| plan.window).into();
                page.evidence["evaluated"] = evaluated.into();
                if let Some(model) = rerank.as_ref().and_then(|plan| plan.model.get()) {
                    page.evidence["reranker"] = model.id().into();
                }
            }
            Ok::<_, SearchError>(page)
        };
        let (phase, results, candidates, evaluated) = if mode == AuthorityMode::Lexical
            && let Some(plan) = &rerank
        {
            let depth = limit.max(plan.window);
            let window = match &scope {
                Some(scope) => scope.lexical_rerank_window(cx, &query, depth).await?,
                None => snapshot.lexical_rerank_window(cx, &query, depth).await?,
            };
            if window.results().is_empty() {
                ("initial", Vec::new(), None, 0)
            } else {
                if self.cli_input.stream {
                    let initial = window.results().iter().take(limit).cloned().collect();
                    let payload = hydrate("initial", initial, None, 0).await?;
                    retained_search_checkpoint(cx)?;
                    publish(payload, AuthorityRead::Complete(&snapshot))?;
                    retained_search_checkpoint(cx)?;
                }
                let started = Instant::now();
                let deadline =
                    cx.now() + Duration::from_millis(self.config.search.rerank_timeout_ms);
                let (mut results, evaluated) = self
                    .with_authority_rerank_deadline(cx, started, deadline, async {
                        let model = plan.load(cx).await?;
                        window
                            .rerank(cx, model, plan.window, max_source_bytes)
                            .await
                    })
                    .await?;
                results.truncate(limit);
                ("reranked", results, None, evaluated)
            }
        } else if mode == AuthorityMode::Lexical {
            (
                "initial",
                match &scope {
                    Some(scope) => scope.search_lexical_text(cx, &query, limit).await?,
                    None => snapshot.search_lexical_text(cx, &query, limit).await?,
                },
                None,
                0,
            )
        } else {
            let pool = self
                .search_blocking_pool
                .clone()
                .or_else(|| cx.blocking_pool_handle());
            let deferred_producer = std::sync::OnceLock::new();
            let mut search = match mode {
                AuthorityMode::Fast | AuthorityMode::Quality => {
                    let (tier, producer) = if mode == AuthorityMode::Quality {
                        (EmbedderTierTag::Quality, quality.as_deref())
                    } else {
                        (EmbedderTierTag::Fast, fast.as_deref())
                    };
                    let producer = producer
                        .ok_or_else(|| refused("producer", "selected producer is unavailable"))?;
                    match &scope {
                        Some(scope) => scope
                            .search_tier_progressive(cx, tier, producer, &query, limit, pool)?,
                        None => snapshot
                            .search_tier_progressive(cx, tier, producer, &query, limit, pool)?,
                    }
                }
                AuthorityMode::Full | AuthorityMode::Partial => {
                    let fast = fast
                        .as_deref()
                        .ok_or_else(|| refused("producer", "fast producer is unavailable"))?;
                    let mut search = match &scope {
                        Some(scope) => scope.search_progressive_with_deferred_quality(
                            cx, fast, &query, limit, pool,
                        )?,
                        None => snapshot.search_progressive_with_deferred_quality(
                            cx, fast, &query, limit, pool,
                        )?,
                    };
                    if !defer_quality {
                        // Buffered queries verify both producers before the first
                        // phase; streams bind quality after delivering Initial.
                        search.bind_deferred_quality(quality.as_deref().ok_or_else(|| {
                            refused("producer", "quality producer is unavailable")
                        })?)?;
                    }
                    search
                }
                AuthorityMode::Lexical => {
                    return Err(refused(
                        "mode",
                        "lexical mode cannot construct a vector query",
                    ));
                }
            }
            .with_fusion(
                RrfConfig {
                    k: self.config.search.rrf_k,
                    ..RrfConfig::default()
                },
                self.effective_quality_weight(),
            )?
            .with_explanations(explain)?;
            if let Some(plan) = &rerank {
                search = search.with_deferred_retained_reranker(plan.window, max_source_bytes)?;
            }
            let progressive_delivery = self.cli_input.stream && (defer_quality || rerank.is_some());
            let mut published_phase = false;
            let mut final_page = None;
            let mut quality_started = mode.needs_quality() && !defer_quality;
            let mut reranking = false;
            loop {
                let next = if let Some(plan) = rerank.as_ref().filter(|_| reranking) {
                    // Loading, source hydration and scoring share the stage deadline.
                    // Streaming has already flushed every completed retrieval page.
                    let started = Instant::now();
                    let deadline =
                        cx.now() + Duration::from_millis(self.config.search.rerank_timeout_ms);
                    let model = self
                        .with_authority_rerank_deadline(cx, started, deadline, plan.load(cx))
                        .await?;
                    search.bind_deferred_reranker(model)?;
                    self.with_authority_rerank_deadline(
                        cx,
                        started,
                        deadline,
                        Box::pin(search.next_phase()),
                    )
                    .await?
                } else if quality_started {
                    quality_runtime
                        .with_quality_deadline(cx, Box::pin(search.next_phase()))
                        .await?
                } else {
                    Box::pin(search.next_phase()).await?
                };
                let Some(next) = next else { break };
                let retrieval_complete = matches!(&next, NativeSearchPhase::Refined { .. })
                    || matches!(mode, AuthorityMode::Fast | AuthorityMode::Quality);
                let page = match next {
                    NativeSearchPhase::Initial {
                        results,
                        candidates,
                    } => ("initial", results, Some(candidates), 0),
                    NativeSearchPhase::Refined {
                        results,
                        candidates,
                    } => ("refined", results, Some(candidates), 0),
                    NativeSearchPhase::Reranked {
                        results,
                        candidates,
                        evaluated,
                    } => ("reranked", results, Some(candidates), evaluated),
                    NativeSearchPhase::RefinementFailed { error, .. }
                    | NativeSearchPhase::RerankFailed { error, .. } => return Err(error),
                };
                if progressive_delivery {
                    let payload = hydrate(page.0, page.1, page.2, page.3).await?;
                    retained_search_checkpoint(cx)?;
                    publish(payload, AuthorityRead::Complete(&snapshot))?;
                    retained_search_checkpoint(cx)?;
                    published_phase = true;
                } else {
                    final_page = Some(page);
                }
                // Empty and exclusion-only queries can finish without the
                // configured rerank stage. A finished iterator needs no new
                // timeout just to drain it, and never invents a reranked page.
                if search.is_finished() {
                    break;
                }
                if defer_quality && !quality_started {
                    quality_runtime.quality_budget_started_at = Some(cx.now());
                    let producer = quality_runtime
                        .with_quality_deadline(cx, load(EmbedderTierTag::Quality))
                        .await?;
                    let producer = deferred_producer.get_or_init(|| producer);
                    search.bind_deferred_quality(producer.as_ref())?;
                    quality_started = true;
                }
                if retrieval_complete {
                    // Quality has completed. Retained source hydration and
                    // reranking have their own budget after its page is sent.
                    reranking = true;
                }
            }
            if progressive_delivery && published_phase {
                return Ok(());
            }
            final_page.ok_or_else(|| {
                refused("phase", "native query completed without an Initial phase")
            })?
        };
        retained_search_checkpoint(cx)?;
        let payload = hydrate(phase, results, candidates, evaluated).await?;
        retained_search_checkpoint(cx)?;
        publish(payload, AuthorityRead::Complete(&snapshot))
    }
}

#[allow(clippy::too_many_arguments)]
fn authority_payload(
    cx: &Cx,
    receipt: &NativeGenerationReceipt,
    snapshot: AuthorityRead<'_>,
    query: &str,
    mode: AuthorityMode,
    phase: &'static str,
    mut results: Vec<ScoredResult>,
    candidates: Option<NativePhaseCandidates>,
    max_source_bytes: usize,
    eligible_documents: Option<usize>,
    explain: bool,
) -> SearchResult<AuthorityPage> {
    let lexical_query = authority_lexical_query(query);
    if explain {
        explain_authority_results(cx, snapshot, &lexical_query, mode, &mut results)?;
    }
    let sources = snapshot.source_snippets_for_hits(
        cx,
        &lexical_query,
        &results,
        SNIPPET_CHARS,
        max_source_bytes,
    )?;
    if sources.len() != results.len() {
        return Err(refused(
            "source",
            "retained hydration changed the ranked page length",
        ));
    }
    let mut hits = Vec::with_capacity(results.len());
    for (result, source) in results.into_iter().zip(sources) {
        retained_search_checkpoint(cx)?;
        let source = source.ok_or_else(|| {
            refused(
                "source",
                "a ranked document is absent from the retained source image",
            )
        })?;
        if source.id != result.doc_id.as_str() {
            return Err(refused(
                "source",
                "retained hydration changed the ranked document identity",
            ));
        }
        hits.push(AuthoritySearchHit {
            result,
            snippet: source.snippet,
            title: source.title,
            source_path: source.metadata.get("path").cloned(),
        });
    }
    let mut payload = serde_json::json!({
        "schema": "fsfs.native-authority-search.v1",
        "query": query,
        "selection_kind": "current",
        "topology": receipt.topology_name(),
        "generation": receipt.generation,
        "root_id": receipt.root_id,
        "authority": snapshot.authority().canonical_bytes().as_slice(),
        "profile": receipt.profile,
        "total_documents": snapshot.total_documents(),
        "returned_hits": hits.len(),
    });
    if explain {
        payload["explanation_scope"] = "retrieval".into();
    }
    if let Some(count) = eligible_documents {
        payload["scope"] = serde_json::json!({
            "filtered": true, "eligible_documents": count,
        });
    }
    if let Some(candidates) = candidates {
        payload["candidates"] = serde_json::json!({
            "fast": candidates.fast, "quality": candidates.quality, "lexical": candidates.lexical,
        });
    }
    if let AuthorityRead::Complete(complete) = snapshot {
        let retained = complete.retained_snapshot();
        if let Some(current) = retained.selected_history_of() {
            payload["selected_history_of"] =
                serde_json::json!(current.canonical_bytes().as_slice());
            payload["selection_kind"] = if retained.selected_predecessor_of().is_some() {
                serde_json::json!("retained_predecessor")
            } else {
                serde_json::json!("retained_ancestor")
            };
        }
        if let NativeGenerationTopology::PartialQuality {
            quality_documents,
            total_documents,
            coverage_ppm,
        } = complete.topology()
        {
            payload["quality_coverage"] = serde_json::json!({
                "kind": "partial_quality", "quality_documents": quality_documents,
                "total_documents": total_documents, "parts_per_million": coverage_ppm,
            });
        }
    } else {
        payload["source_admission"] = "authenticated_source_only".into();
        payload["semantic_components_verified"] = false.into();
        payload["semantic_used"] = false.into();
    }
    Ok(AuthorityPage {
        evidence: payload,
        mode: mode.as_str(),
        phase,
        results: hits,
    })
}

fn authority_lexical_query(query: &str) -> std::borrow::Cow<'_, str> {
    let parsed = ParsedQuery::parse(query);
    if parsed.has_negations() && parsed.is_positive_empty() {
        std::borrow::Cow::Borrowed("*")
    } else {
        normalize_query_negations(query)
    }
}

/// Enrich only actual lexical evidence, using the reader that ranked the hit.
/// Aggregate source ranks and blending were already captured inside retrieval;
/// this step never reconstructs them from the displayed page or reopens a path.
fn explain_authority_results(
    cx: &Cx,
    snapshot: AuthorityRead<'_>,
    query: &str,
    mode: AuthorityMode,
    results: &mut [ScoredResult],
) -> SearchResult<()> {
    retained_search_checkpoint(cx)?;
    for result in results {
        retained_search_checkpoint(cx)?;
        if mode == AuthorityMode::Lexical {
            let score = f64::from(result.score);
            result.explanation = Some(Box::new(HitExplanation {
                final_score: score,
                components: vec![ScoreComponent {
                    source: ExplainedSource::LexicalBm25 { terms: Vec::new() },
                    raw_score: score,
                    normalized_score: score,
                    rrf_contribution: 0.0,
                    weight: 1.0,
                }],
                phase: ExplanationPhase::Initial,
                rank_movement: None,
            }));
        }
        let explanation = result.explanation.as_mut().ok_or_else(|| {
            refused(
                "explain",
                "retrieval did not retain the requested score evidence",
            )
        })?;
        let Some(score) = result.lexical_score else {
            continue;
        };
        let lexical = snapshot
            .explain_lexical_document(cx, query, result.doc_id.as_str())?
            .ok_or_else(|| {
                refused(
                    "explain",
                    "a ranked lexical document has no retained explanation",
                )
            })?;
        // Quill's per-clause accumulation can round differently from its
        // top-k kernel. Match the ordinary fsfs explanation consistency bound.
        if !lexical.score.is_finite() || (lexical.score - score).abs() > score.abs() * 1e-5 {
            return Err(refused(
                "explain",
                "retained lexical explanation disagrees with the ranked score",
            ));
        }
        let terms = lexical
            .terms
            .into_iter()
            .map(|part| LexicalTermScore {
                term: part.text,
                field: part.field.to_owned(),
                score: f64::from(part.score),
                doc_freq: part.doc_freq,
                idf: part.idf.map(f64::from),
            })
            .collect();
        let source = explanation
            .components
            .iter_mut()
            .find_map(|component| match &mut component.source {
                ExplainedSource::LexicalBm25 { terms } => Some(terms),
                _ => None,
            })
            .ok_or_else(|| {
                refused(
                    "explain",
                    "retained lexical score is missing its fusion component",
                )
            })?;
        *source = terms;
    }
    retained_search_checkpoint(cx)
}

#[cfg(test)]
#[path = "authority_search_tests.rs"]
mod tests;
