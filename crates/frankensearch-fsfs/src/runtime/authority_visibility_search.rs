//! Pre-scoring visibility-scoped execution for trusted native authority queries.
//!
//! Routes `fsfs search --authority-receipt ... --visibility-scope` directly
//! through `NativeGenerationSnapshot::visibility_scope_by_doc_id`, so lexical
//! BM25 statistics, exact vector candidates, reranking text, explanations, and
//! hydrated snippets depend strictly on the deduplicated eligible documents and
//! recheck current authorization rights before work and before delivery.

use std::collections::BTreeMap;
use std::future::Future;
use std::io::Write;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use asupersync::Cx;
use frankensearch::native_ann::builder::{
    NativeVisibilityRevision, NativeVisibilityRevisionProvider, NativeVisibilityScope,
};
use frankensearch::native_ann::{
    NativeGenerationReceipt, NativeGenerationSnapshot, NativeGenerationTopology,
    NativePhaseCandidates, NativeSearchPhase, NativeSourceWindow, NativeSourceWindowResult,
};
use frankensearch_core::{
    Embedder, EmbedderTierTag, ExplainedSource, ExplanationPhase, HitExplanation, LexicalTermScore,
    RerankDocument, ScoreComponent, ScoredResult, SearchError, SearchFuture, SearchResult,
    with_cancellation,
};
use frankensearch_fusion::RrfConfig;
use sha2::{Digest, Sha256};

use super::keywords::AuthorityRead;
use super::{
    AuthorityMode, AuthorityPage, AuthoritySearchHit, DEFAULT_IMAGE_BYTES, DEFAULT_SOURCE_BYTES,
    FsfsRuntime, SNIPPET_CHARS, SearchFilterExpr, SearchStreamWriter, authority_lexical_query,
    output, refused, retained_search_checkpoint,
};
use crate::adapters::format_emitter::{
    emit_envelope, emit_stream_frame, meta_for_format, with_buffered_output,
};
use crate::output_schema::{OutputEnvelope, output_error_from};
use crate::stream_protocol::{
    StreamEvent, StreamFrame, StreamProgressEvent, StreamResultEvent, StreamStartedEvent,
    terminal_event_completed, terminal_event_from_error,
};

static CLI_VISIBILITY_SEQUENCE: AtomicU64 = AtomicU64::new(1);

struct StaticAuthorityVisibilityProvider(NativeVisibilityRevision);

impl NativeVisibilityRevisionProvider for StaticAuthorityVisibilityProvider {
    fn current_revision<'a>(&'a self, _: &'a Cx) -> SearchFuture<'a, NativeVisibilityRevision> {
        let rev = self.0;
        Box::pin(async move { Ok(rev) })
    }
}

fn cli_request_revision(
    snapshot: &NativeGenerationSnapshot,
    filter: Option<&str>,
) -> (
    NativeVisibilityRevision,
    Arc<dyn NativeVisibilityRevisionProvider>,
) {
    let mut hasher = Sha256::new();
    hasher.update(b"fsfs.authority.visibility.cli.v1\0");
    hasher.update(snapshot.authority().canonical_bytes());
    hasher.update([0]);
    hasher.update(filter.unwrap_or_default().as_bytes());
    hasher.update([0]);
    hasher.update(std::process::id().to_le_bytes());
    hasher.update(
        CLI_VISIBILITY_SEQUENCE
            .fetch_add(1, Ordering::Relaxed)
            .to_le_bytes(),
    );
    let digest: [u8; 32] = hasher.finalize().into();
    let revision = NativeVisibilityRevision::new(digest);
    (
        revision,
        Arc::new(StaticAuthorityVisibilityProvider(revision)),
    )
}

async fn explain_visibility_results(
    cx: &Cx,
    scope: &NativeVisibilityScope,
    query: &str,
    mode: AuthorityMode,
    results: &mut [ScoredResult],
) -> SearchResult<()> {
    retained_search_checkpoint(cx)?;
    for result in results {
        retained_search_checkpoint(cx)?;
        if mode == AuthorityMode::Lexical {
            let hit_score = f64::from(result.score);
            result.explanation = Some(Box::new(HitExplanation {
                final_score: hit_score,
                components: vec![ScoreComponent {
                    source: ExplainedSource::LexicalBm25 { terms: Vec::new() },
                    raw_score: hit_score,
                    normalized_score: hit_score,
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
        let Some(lexical_score) = result.lexical_score else {
            continue;
        };
        let lexical = scope
            .explain_lexical_document(cx, query, result.doc_id.as_str())
            .await?
            .ok_or_else(|| {
                refused(
                    "explain",
                    "a ranked lexical document has no retained explanation in visibility scope",
                )
            })?;
        if !lexical.score.is_finite()
            || (lexical.score - lexical_score).abs() > lexical_score.abs() * 1e-5
        {
            return Err(refused(
                "explain",
                "retained visibility lexical explanation disagrees with the ranked score",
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

#[allow(clippy::too_many_arguments)]
async fn visibility_authority_payload(
    cx: &Cx,
    receipt: &NativeGenerationReceipt,
    snapshot: &NativeGenerationSnapshot,
    scope: &NativeVisibilityScope,
    query: &str,
    mode: AuthorityMode,
    phase: &'static str,
    mut results: Vec<ScoredResult>,
    candidates: Option<NativePhaseCandidates>,
    filtered: bool,
    explain: bool,
) -> SearchResult<AuthorityPage> {
    let lexical_query = authority_lexical_query(query);
    if explain {
        explain_visibility_results(cx, scope, &lexical_query, mode, &mut results).await?;
    }
    let window_bytes = SNIPPET_CHARS
        .saturating_mul(4)
        .clamp(4, NativeSourceWindow::MAX_CONTENT_BYTES);
    let mut hits = Vec::with_capacity(results.len());
    for chunk in results.chunks(NativeSourceWindow::MAX_DOCUMENTS) {
        retained_search_checkpoint(cx)?;
        let windows: Vec<NativeSourceWindow> = chunk
            .iter()
            .map(|result| NativeSourceWindow::new(result.doc_id.to_string(), 0, window_bytes, true))
            .collect::<SearchResult<_>>()?;
        let rows = scope.source_windows(cx, &windows).await?;
        if rows.len() != chunk.len() {
            return Err(refused(
                "source",
                "visibility source hydration changed the ranked page length",
            ));
        }
        for (result, row) in chunk.iter().zip(rows) {
            retained_search_checkpoint(cx)?;
            let NativeSourceWindowResult::Found {
                doc_id,
                content,
                title,
                metadata,
                ..
            } = row
            else {
                return Err(refused(
                    "source",
                    "a ranked document is absent from the authorized visibility scope",
                ));
            };
            if doc_id != result.doc_id.as_str() {
                return Err(refused(
                    "source",
                    "visibility source hydration changed the ranked document identity",
                ));
            }
            let snippet: String = content.chars().take(SNIPPET_CHARS).collect();
            let source_path = metadata.and_then(|map| map.get("path")).cloned();
            hits.push(AuthoritySearchHit {
                result: result.clone(),
                snippet,
                title: title.map(str::to_owned),
                source_path,
            });
        }
    }
    let eligible_count = scope.eligible_count();
    let mut payload = serde_json::json!({
        "schema": "fsfs.native-authority-search.v1",
        "query": query,
        "selection_kind": "current",
        "topology": receipt.topology_name(),
        "generation": receipt.generation,
        "root_id": receipt.root_id,
        "authority": snapshot.authority().canonical_bytes().as_slice(),
        "profile": receipt.profile,
        "total_documents": eligible_count as u64,
        "returned_hits": hits.len(),
        "scope": {
            "filtered": filtered,
            "pre_scoring_visibility": true,
            "eligible_documents": eligible_count,
        },
    });
    if explain {
        payload["explanation_scope"] = "retrieval".into();
    }
    if let Some(candidates) = candidates {
        payload["candidates"] = serde_json::json!({
            "fast": candidates.fast, "quality": candidates.quality, "lexical": candidates.lexical,
        });
    }
    let retained = snapshot.retained_snapshot();
    if let Some(current) = retained.selected_history_of() {
        payload["selected_history_of"] = serde_json::json!(current.canonical_bytes().as_slice());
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
    } = snapshot.topology()
    {
        payload["quality_coverage"] = serde_json::json!({
            "kind": "partial_quality",
            "quality_documents": quality_documents,
            "total_documents": total_documents,
            "parts_per_million": coverage_ppm,
        });
    }
    Ok(AuthorityPage {
        evidence: payload,
        mode: mode.as_str(),
        phase,
        results: hits,
    })
}

impl FsfsRuntime {
    /// Execute a trusted native authority query with a caller-supplied
    /// revocable [`NativeVisibilityRevisionProvider`].
    ///
    /// # Errors
    /// Propagates receipt admission, visibility-revision, model-loading,
    /// cancellation, and output-formatting errors.
    #[allow(clippy::future_not_send, clippy::too_many_lines)]
    pub async fn run_authority_visibility_search_with_writer_and_loader<W, F, Fut>(
        &self,
        cx: &Cx,
        writer: &mut W,
        revision: NativeVisibilityRevision,
        provider: Arc<dyn NativeVisibilityRevisionProvider>,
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
                .execute_authority_visibility_query(
                    cx,
                    Some((revision, provider)),
                    load,
                    |payload, snapshot| {
                        let elapsed_ms =
                            u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
                        with_buffered_output(writer, |writer| {
                            match self.cli_input.format {
                                crate::OutputFormat::Table => {
                                    return output::write_table(
                                        &payload, snapshot, elapsed_ms, writer,
                                    );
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
                                super::iso_timestamp_now(),
                            );
                            emit_envelope(&envelope, self.cli_input.format, writer)
                        })
                    },
                )
                .await;
        }
        self.cli_input.validate_authority_selection()?;
        let stream_id = format!(
            "search-{}-{}",
            super::pressure_timestamp_ms(),
            std::process::id()
        );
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
            let mut frame =
                StreamFrame::new(&stream_id, seq, super::iso_timestamp_now(), "search", event);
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
            self.execute_authority_visibility_query(
                cx,
                Some((revision, provider)),
                load,
                |page, _snapshot| {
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
                },
            )
            .await
        }
        .await;
        let terminal = match &result {
            Ok(()) => terminal_event_completed(),
            Err(err) => terminal_event_from_error(err, 0, 3),
        };
        if writer.wrote && !writer.failed {
            if let Err(err) = send(&mut writer, StreamEvent::Terminal(terminal), None) {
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
    pub(super) async fn execute_authority_visibility_query<F, Fut>(
        &self,
        cx: &Cx,
        rights: Option<(
            NativeVisibilityRevision,
            Arc<dyn NativeVisibilityRevisionProvider>,
        )>,
        mut load: F,
        mut publish: impl FnMut(AuthorityPage, AuthorityRead<'_>) -> SearchResult<()>,
    ) -> SearchResult<()>
    where
        F: FnMut(EmbedderTierTag) -> Fut,
        Fut: Future<Output = SearchResult<Arc<dyn Embedder>>>,
    {
        retained_search_checkpoint(cx)?;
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
        let filtered = filter.is_some();
        let receipt = NativeGenerationReceipt::read(path)?;
        let complement = Self::is_lexical_complement_query(&query);
        let requested = self
            .cli_input
            .authority_mode
            .as_deref()
            .or_else(|| complement.then_some("lexical"));
        if requested == Some("source-only") {
            return Err(refused(
                "visibility",
                "--visibility-scope requires a complete native snapshot, not source-only mode",
            ));
        }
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

        let current = self.cli_input.authority_current_receipt.clone();
        let selected = receipt.clone();
        let context = cx.clone();
        let open =
            move || selected.open_read_selection(&context, current.as_deref(), max_image_bytes);
        let (_root, snapshot) = if cx.blocking_pool_handle().is_some() {
            Self::search_blocking(cx, open).await??
        } else {
            open()?
        };
        let (revision, provider) = rights
            .unwrap_or_else(|| cli_request_revision(&snapshot, self.cli_input.filter.as_deref()));
        let vis_scope = snapshot
            .visibility_scope_by_doc_id(
                cx,
                |id| filter.as_ref().is_none_or(|expr| expr.matches_doc_id(id)),
                revision,
                provider,
                max_source_bytes,
            )
            .await?;
        retained_search_checkpoint(cx)?;

        let available = vis_scope.eligible_count();
        let requested_limit = self
            .cli_input
            .overrides
            .limit
            .unwrap_or(self.config.search.default_limit);
        let limit = if requested_limit == 0 {
            available
        } else {
            requested_limit.min(available)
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
        let quality = if mode.needs_quality() {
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
            let mut page = visibility_authority_payload(
                cx, &receipt, &snapshot, &vis_scope, &query, mode, phase, results, candidates,
                filtered, explain,
            )
            .await?;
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
            let mut initial_hits = vis_scope.search_lexical_text(cx, &query, depth).await?;
            if initial_hits.is_empty() {
                ("initial", Vec::new(), None, 0)
            } else {
                if self.cli_input.stream {
                    let initial = initial_hits.iter().take(limit).cloned().collect();
                    let payload = hydrate("initial", initial, None, 0).await?;
                    retained_search_checkpoint(cx)?;
                    publish(payload, AuthorityRead::Complete(&snapshot))?;
                    retained_search_checkpoint(cx)?;
                }
                let started = Instant::now();
                let deadline =
                    cx.now() + Duration::from_millis(self.config.search.rerank_timeout_ms);
                let rerank_count = initial_hits.len().min(plan.window);
                let mut rerank_docs = Vec::with_capacity(rerank_count);
                for chunk in initial_hits[..rerank_count].chunks(NativeSourceWindow::MAX_DOCUMENTS)
                {
                    let windows: Vec<NativeSourceWindow> = chunk
                        .iter()
                        .map(|hit| {
                            NativeSourceWindow::new(
                                hit.doc_id.to_string(),
                                0,
                                NativeSourceWindow::MAX_CONTENT_BYTES,
                                false,
                            )
                        })
                        .collect::<SearchResult<_>>()?;
                    let rows = vis_scope.source_windows(cx, &windows).await?;
                    for (hit, row) in chunk.iter().zip(rows) {
                        if let NativeSourceWindowResult::Found { content, .. } = row {
                            rerank_docs.push(RerankDocument {
                                doc_id: hit.doc_id.to_string(),
                                text: content.to_owned(),
                            });
                        }
                    }
                }
                let scores = self
                    .with_authority_rerank_deadline(cx, started, deadline, async {
                        let model = plan.load(cx).await?;
                        model.rerank(cx, &query, &rerank_docs).await
                    })
                    .await?;
                let mut score_by_id: BTreeMap<&str, f32> = BTreeMap::new();
                for score in &scores {
                    score_by_id.insert(score.doc_id.as_str(), score.score);
                }
                let evaluated = score_by_id.len();
                for hit in &mut initial_hits[..rerank_count] {
                    if let Some(&rerank_score) = score_by_id.get(hit.doc_id.as_str()) {
                        hit.rerank_score = Some(rerank_score);
                    }
                }
                initial_hits[..rerank_count].sort_by(|left, right| {
                    right
                        .rerank_score
                        .unwrap_or(f32::NEG_INFINITY)
                        .total_cmp(&left.rerank_score.unwrap_or(f32::NEG_INFINITY))
                        .then_with(|| right.score.total_cmp(&left.score))
                        .then_with(|| left.doc_id.cmp(&right.doc_id))
                });
                initial_hits.truncate(limit);
                ("reranked", initial_hits, None, evaluated)
            }
        } else if mode == AuthorityMode::Lexical {
            (
                "initial",
                vis_scope.search_lexical_text(cx, &query, limit).await?,
                None,
                0,
            )
        } else {
            let pool = self
                .search_blocking_pool
                .clone()
                .or_else(|| cx.blocking_pool_handle());
            let mut search = match mode {
                AuthorityMode::Fast | AuthorityMode::Quality => {
                    let (tier, producer) = if mode == AuthorityMode::Quality {
                        (EmbedderTierTag::Quality, quality.as_deref())
                    } else {
                        (EmbedderTierTag::Fast, fast.as_deref())
                    };
                    let producer = producer
                        .ok_or_else(|| refused("producer", "selected producer is unavailable"))?;
                    vis_scope
                        .search_tier_progressive(cx, tier, producer, &query, limit, pool)
                        .await?
                }
                AuthorityMode::Full => {
                    let fast = fast
                        .as_deref()
                        .ok_or_else(|| refused("producer", "fast producer is unavailable"))?;
                    let quality = quality
                        .as_deref()
                        .ok_or_else(|| refused("producer", "quality producer is unavailable"))?;
                    vis_scope
                        .search_progressive_with_quality(cx, fast, quality, &query, limit, pool)
                        .await?
                }
                AuthorityMode::Partial => {
                    let fast = fast
                        .as_deref()
                        .ok_or_else(|| refused("producer", "fast producer is unavailable"))?;
                    let quality = quality
                        .as_deref()
                        .ok_or_else(|| refused("producer", "quality producer is unavailable"))?;
                    vis_scope
                        .search_progressive_with_partial_quality(
                            cx, fast, quality, &query, limit, pool,
                        )
                        .await?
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
                let started = Instant::now();
                let deadline =
                    cx.now() + Duration::from_millis(self.config.search.rerank_timeout_ms);
                let model = self
                    .with_authority_rerank_deadline(cx, started, deadline, plan.load(cx))
                    .await?;
                search = search.with_reranker(model, plan.window)?;
            }
            let progressive_delivery = self.cli_input.stream
                && (matches!(mode, AuthorityMode::Full | AuthorityMode::Partial)
                    || rerank.is_some());
            let mut published_phase = false;
            let mut final_page = None;
            loop {
                let Some(next) = Box::pin(search.next_phase()).await? else {
                    break;
                };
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
                if search.is_finished() {
                    break;
                }
            }
            if progressive_delivery && published_phase {
                return Ok(());
            }
            final_page.ok_or_else(|| {
                refused(
                    "phase",
                    "native visibility query completed without an Initial phase",
                )
            })?
        };
        retained_search_checkpoint(cx)?;
        let payload = hydrate(phase, results, candidates, evaluated).await?;
        retained_search_checkpoint(cx)?;
        publish(payload, AuthorityRead::Complete(&snapshot))
    }
}
