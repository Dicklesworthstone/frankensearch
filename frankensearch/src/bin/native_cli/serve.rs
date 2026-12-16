//! Warm stdio serving with explicit whole-cohort activation between requests.
//! Every phase is flushed before the next phase is polled. Ordinary requests
//! retain warm models; explicit model migrations require a separate startup
//! grant and install only complete admitted cohorts. No request is detached.

use super::cohort::Phase as NativeSearchPhase;
use frankensearch::native_ann::NativePhaseCandidates;
// Only the test-only `run` and the regression fixtures name it here.
#[cfg(test)]
pub use frankensearch::native_ann::builder::live::NativeLiveHybridIndex;

use super::{
    ArtifactGenerationIdentityV1, BufRead, Cx, Deserialize, Error, Mode, Read, Result, SCHEMA,
    Write, bad, cohort, emit, filter, live, query, validate_query,
};

#[path = "activation.rs"]
pub mod activation;

#[path = "warm_update.rs"]
pub mod warm_update;

#[path = "model_migration.rs"]
mod model_migration;

#[path = "request_tuning.rs"]
mod request_tuning;

#[path = "source.rs"]
pub mod source;

pub const MAX_REQUEST_BYTES: usize = 1024 * 1024;

// A missing array and an explicit null must remain distinct. In particular,
// malformed changes cannot authorize an accompanying empty inventory, and
// null quality IDs cannot request full quality completion.
pub fn supplied_array<'de, D, T>(deserializer: D) -> std::result::Result<Option<Vec<T>>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    Vec::<T>::deserialize(deserializer).map(Some)
}

/// Read one bounded nonblank record using the same policy for hybrid and
/// keyword-only sessions. False means EOF or an explicit quit/exit record.
/// Never drain an oversized record; leave later input untouched on refusal.
pub fn read_request(cx: &Cx, input: &mut impl BufRead, record: &mut Vec<u8>) -> Result<bool> {
    loop {
        // This is a blocking read on the owning lane, not a detached input
        // worker. Cancellation is checked on both sides, not during the read.
        cx.checkpoint()
            .map_err(|_| bad("native serving cancelled"))?;
        record.clear();
        let count = (&mut *input)
            .take(MAX_REQUEST_BYTES as u64 + 1)
            .read_until(b'\n', record)?;
        cx.checkpoint()
            .map_err(|_| bad("native serving cancelled"))?;
        if count == 0 {
            return Ok(false);
        }
        if record.len() > MAX_REQUEST_BYTES {
            return Err(bad(
                "serve request exceeds 1 MiB; session stopped without draining input",
            ));
        }
        let raw = record.trim_ascii();
        if raw.is_empty() {
            continue;
        }
        return Ok(raw != b"quit" && raw != b"exit");
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActivationPermission {
    Disabled,
    Enabled,
}

/// Startup-only grants to the trusted stdin controller. Activating a supplied
/// receipt does not implicitly grant permission to create files or run indexing.
#[derive(Debug, Clone, Copy, Default)]
pub struct Controls {
    pub(super) activation: bool,
    pub(super) updates: bool,
}

/// Optional model-loading authority is not implied by activation or indexing.
/// Keep the caller's pool alive for replacement producers without creating a
/// runtime or changing existing non-migration controller grants.
pub struct SessionControls {
    controls: Controls,
    migration: Option<model_migration::Authority>,
}

impl From<Controls> for SessionControls {
    fn from(controls: Controls) -> Self {
        Self {
            controls,
            migration: None,
        }
    }
}

impl Controls {
    #[must_use]
    pub fn with_model_migrations(
        self,
        pool: Option<asupersync::runtime::blocking_pool::BlockingPoolHandle>,
    ) -> SessionControls {
        SessionControls {
            controls: self,
            migration: Some(model_migration::Authority::local(pool)),
        }
    }
}

impl SessionControls {
    /// Apply the startup query-cache policy to models loaded by later migrations.
    /// Quality completion retains the fast cache and wraps only its new quality
    /// provider; replaced models receive independent caches.
    pub(super) fn with_query_cache(mut self, cache: crate::query_cache::Config) -> Self {
        if let Some(authority) = self.migration.take() {
            self.migration = Some(authority.with_query_cache(cache));
        }
        self
    }
}

// Unknown control fields cannot fall through into an unrestricted search.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum Message {
    Search(Request),
    Fetch(source::Request),
    TunedSearch(request_tuning::Request),
    Control(activation::Request),
    Update(warm_update::Request),
    ModelMigration(model_migration::Request),
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub(super) id: Option<String>,
    pub(super) query: String,
    pub(super) mode: Option<Mode>,
    pub(super) limit: Option<usize>,
    pub(super) filter: Option<filter::Filter>,
    pub(super) timeout_ms: Option<u64>,
}

impl Request {
    pub fn validate(&self) -> Result<()> {
        validate_query(&self.query)?;
        validate_id(self.id.as_deref())?;
        query::validate_timeout(self.timeout_ms)?;
        if let Some(filter) = &self.filter {
            filter.validate()?;
        }
        if self.limit.is_some_and(|limit| limit == 0 || limit > 1_000) {
            return Err(bad("request limit must be between 1 and 1000"));
        }
        Ok(())
    }
}

pub fn validate_id(id: Option<&str>) -> Result<()> {
    if id.is_some_and(|id| id.len() > 256 || id.contains('\0')) {
        return Err(bad("request id must be NUL-free and at most 256 bytes"));
    }
    Ok(())
}

// A failed output write may already have exposed part of a frame. It must end
// the session, not be disguised as a recoverable query error followed by JSON.
pub enum Failure {
    Query(Box<dyn Error + Send + Sync>),
    Delivery(Box<dyn Error + Send + Sync>),
}

pub struct Frames<'a, W> {
    output: &'a mut W,
    request: u64,
    id: Option<&'a str>,
    generation: ArtifactGenerationIdentityV1,
    seq: u64,
    partial: bool,
}

impl<'a, W: Write> Frames<'a, W> {
    pub fn new(
        output: &'a mut W,
        request: u64,
        id: Option<&'a str>,
        generation: ArtifactGenerationIdentityV1,
    ) -> Self {
        Self {
            output,
            request,
            id,
            generation,
            seq: 0,
            partial: false,
        }
    }

    pub fn send(&mut self, mut payload: serde_json::Value) -> Result<()> {
        payload["schema"] = serde_json::json!(SCHEMA);
        payload["request"] = serde_json::json!(self.request);
        payload["id"] = serde_json::json!(self.id);
        payload["seq"] = serde_json::json!(self.seq);
        payload["generation"] = serde_json::json!(self.generation);
        emit(self.output, &payload)?;
        self.seq += 1;
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
async fn phases<W: Write>(
    index: cohort::Index<'_>,
    cx: &Cx,
    request: &Request,
    mode: Mode,
    limit: usize,
    frames: &mut Frames<'_, W>,
    filters: filter::Filters<'_>,
    deadline: Option<&frankensearch::native_ann::builder::deadline::NativeSearchDeadline>,
    policy: &query::Policy,
) -> std::result::Result<bool, Failure> {
    let rerank = policy.rerank.as_ref();
    let scoped = query::within(cx, deadline, async {
        cohort::Prepared::prepare(index, cx, filters)
    })
    .await
    .map_err(Failure::Query)?;
    let mut started = serde_json::json!({
        "event": "started", "ok": true, "mode": mode, "limit": limit,
    });
    scoped.annotate(&mut started);
    policy.annotate_full_query(mode, &mut started);
    if let Some(rerank) = rerank {
        rerank.annotate(&mut started);
    }
    frames.send(started).map_err(Failure::Delivery)?;
    if mode != Mode::Full && rerank.is_none() {
        let payload = Box::pin(query::within(
            cx,
            deadline,
            scoped.search_with_pool(cx, &request.query, mode, limit, policy.query_pool()),
        ))
        .await
        .map_err(Failure::Query)?;
        frames.send(payload).map_err(Failure::Delivery)?;
        frames.partial = true;
        return Ok(false);
    }
    let mut stream = policy
        .progressive(&scoped, cx, &request.query, mode, limit)
        .map_err(Failure::Query)?;
    let mut degraded = false;
    while !stream.is_finished() {
        // One deadline, not a renewed timeout per phase. Do not time output:
        // delivery may already be visible and must never be reported undone.
        let phase = Box::pin(query::within(cx, deadline, async {
            stream.next_phase().await.map_err(Into::into)
        }))
        .await
        .map_err(Failure::Query)?;
        let Some(mut phase) = phase else {
            break;
        };
        phase.hydrate_metadata(index, cx).map_err(Failure::Query)?;
        let mut payload = match phase {
            NativeSearchPhase::Initial {
                results,
                candidates,
            } => result_frame(
                if mode == Mode::Quality {
                    "quality"
                } else {
                    "initial"
                },
                &results,
                candidates,
            ),
            NativeSearchPhase::Refined {
                results,
                candidates,
            } => result_frame("refined", &results, candidates),
            NativeSearchPhase::Reranked {
                results,
                candidates,
                evaluated,
            } => {
                let mut frame = result_frame("reranked", &results, candidates);
                frame["evaluated"] = serde_json::json!(evaluated);
                frame
            }
            NativeSearchPhase::RefinementFailed {
                initial_results,
                error,
            } => {
                degraded = true;
                serde_json::json!({
                    "event": "results", "ok": false, "phase": "refinement_failed",
                    "results": initial_results, "error": error.to_string(),
                })
            }
            NativeSearchPhase::RerankFailed {
                previous_results,
                error,
            } => {
                degraded = true;
                serde_json::json!({
                    "event": "results", "ok": false, "phase": "rerank_failed",
                    "results": previous_results, "error": error.to_string(),
                })
            }
        };
        scoped.annotate(&mut payload);
        policy.annotate_full_query(mode, &mut payload);
        if let Some(rerank) = rerank {
            rerank.annotate(&mut payload);
        }
        frames.send(payload).map_err(Failure::Delivery)?;
        frames.partial = true;
    }
    Ok(degraded)
}

fn result_frame(
    phase: &str,
    results: &cohort::Rows,
    candidates: NativePhaseCandidates,
) -> serde_json::Value {
    serde_json::json!({
        "event": "results", "ok": true, "phase": phase, "results": results,
        "candidates": {
            "fast": candidates.fast, "quality": candidates.quality, "lexical": candidates.lexical,
        },
    })
}

/// Returns false for a failed/degraded request that was fully reported. Output
/// failure returns Err and must stop the process, even when more input exists.
#[allow(clippy::too_many_arguments)]
pub async fn stream_one<'i, W: Write>(
    index: impl Into<cohort::Index<'i>> + Send,
    cx: &Cx,
    request: &Request,
    ordinal: u64,
    defaults: (Mode, usize),
    output: &mut W,
    base_filter: Option<&filter::Filter>,
    policy: &query::Policy,
) -> Result<bool> {
    let index = index.into();
    let mut frames = Frames::new(output, ordinal, request.id.as_deref(), index.generation());
    let mode = request.mode.unwrap_or(defaults.0);
    let limit = request.limit.unwrap_or(defaults.1);
    let result = Box::pin(async {
        request.validate().map_err(Failure::Query)?;
        let deadline = policy
            .start(cx, request.timeout_ms)
            .map_err(Failure::Query)?;
        Box::pin(phases(
            index,
            cx,
            request,
            mode,
            limit,
            &mut frames,
            [base_filter, request.filter.as_ref()],
            deadline.as_ref(),
            policy,
        ))
        .await
    })
    .await;
    match result {
        Ok(degraded) => {
            frames.send(serde_json::json!({
                "event": "terminal", "ok": !degraded,
                "status": if degraded { "degraded" } else { "complete" },
                "partial_results": degraded && frames.partial,
            }))?;
            Ok(!degraded)
        }
        Err(Failure::Query(error)) => {
            let mut terminal = query::failure(error.as_ref());
            terminal["event"] = serde_json::json!("terminal");
            terminal["ok"] = serde_json::json!(false);
            terminal["partial_results"] = serde_json::json!(frames.partial);
            frames.send(terminal)?;
            Ok(false)
        }
        Err(Failure::Delivery(error)) => Err(error),
    }
}

#[allow(clippy::too_many_arguments)]
pub async fn run_with_controls<'l, R: BufRead, W: Write>(
    live: impl Into<live::Live<'l>> + Send,
    cx: &Cx,
    input: &mut R,
    output: &mut W,
    defaults: (Mode, usize),
    controls: impl Into<SessionControls> + Send,
    base_filter: Option<&filter::Filter>,
    policy: &query::Policy,
) -> Result<()> {
    let live = live.into();
    let controls = controls.into();
    cx.checkpoint()
        .map_err(|_| bad("native serving cancelled"))?;
    if let Some(filter) = base_filter {
        filter.validate()?;
    }
    let initial = live.snapshot(cx).await?;
    let index = initial.index();
    let mut ready = serde_json::json!({
        "schema": SCHEMA, "event": "ready", "ok": true,
        "generation": index.generation(),
        "documents": index.document_count(),
        "quality": index.has_quality(),
        "fast_native_hnsw": index.all_native_hnsw(false),
        "quality_native_hnsw": index.all_native_hnsw(true),
        "activation_enabled": controls.controls.activation,
        "updates_enabled": controls.controls.updates,
        "model_migration_enabled": controls.migration.is_some(),
        "model_migration_supported": true,
        "quality_completion_enabled": controls.migration.is_some(),
        "quality_completion_supported": true,
        "update_max_mutations": warm_update::MAX_MUTATIONS,
        "default_filter_applied": base_filter.is_some(),
        "maximum_timeout_ms": policy.maximum_ms(),
        "query_tuning_enabled": policy.query_overrides_enabled(),
        "reranker": policy.rerank.as_ref().map(|r| r.model.id()),
        "reranker_registered": policy.rerank.as_ref().map(|r| r.registered),
        "full_mode_reranker": policy.rerank.as_ref().map(|r| r.model.id()),
        "rerank_modes": if policy.rerank.is_some() {
            if index.has_quality() {
                vec![Mode::Fast, Mode::Quality, Mode::Full]
            } else {
                vec![Mode::Fast, Mode::Full]
            }
        } else {
            Vec::<Mode>::new()
        },
        "rerank_window": policy.rerank.as_ref().map(|r| r.window),
        "source_fetch_supported": true,
        "source_fetch_max_documents": source::MAX_DOCUMENTS,
        "source_fetch_max_content_bytes": source::MAX_CONTENT_BYTES,
        "source_fetch_max_response_bytes": source::MAX_RESPONSE_BYTES,
    });
    index.annotate(&mut ready);
    policy.annotate_full_query(Mode::Full, &mut ready);
    emit(output, &ready)?;
    drop(initial);
    let mut request_line = Vec::new();
    let mut ordinal = 0_u64;
    loop {
        if !read_request(cx, input, &mut request_line)? {
            return Ok(());
        }
        let raw = request_line.trim_ascii();
        ordinal = ordinal
            .checked_add(1)
            .ok_or_else(|| bad("request ordinal exhausted"))?;
        let message: Message = match serde_json::from_slice(raw) {
            Ok(request) => request,
            Err(error) => {
                let snapshot = live.snapshot(cx).await?;
                emit(
                    output,
                    &serde_json::json!({
                        "schema": SCHEMA, "event": "terminal", "ok": false, "status": "failed",
                        "request": ordinal, "id": null, "seq": 0, "partial_results": false,
                        "generation": snapshot.generation(),
                        "error": format!("invalid request ({:?} at column {})", error.classify(), error.column()),
                    }),
                )?;
                continue;
            }
        };
        match message {
            Message::Fetch(request) => {
                // Pin once for generation admission, every document window and
                // delivery. IDs resolve through source membership, not FSVI rows.
                let snapshot = live.snapshot(cx).await?;
                let index = snapshot.index();
                source::execute(
                    cx,
                    snapshot.generation(),
                    &request,
                    ordinal,
                    base_filter,
                    policy,
                    |id| match index {
                        cohort::Index::Single(index) => index.vectors().document(id),
                        cohort::Index::Sharded(index) => index.vectors().document(id),
                    },
                    output,
                )
                .await?;
            }
            Message::Search(request) => {
                // Pin once, through Initial, quality, hydration and terminal
                // delivery. Never resolve the serving selection between phases.
                let snapshot = live.snapshot(cx).await?;
                let _complete = Box::pin(stream_one(
                    snapshot.index(),
                    cx,
                    &request,
                    ordinal,
                    defaults,
                    output,
                    base_filter,
                    policy,
                ))
                .await?;
            }
            Message::TunedSearch(request) => {
                let snapshot = live.snapshot(cx).await?;
                Box::pin(request_tuning::execute(
                    snapshot.index(),
                    cx,
                    &request,
                    ordinal,
                    defaults,
                    output,
                    base_filter,
                    policy,
                ))
                .await?;
            }
            Message::Control(request) => {
                activation::execute(
                    live,
                    cx,
                    &request,
                    ordinal,
                    controls.controls.activation,
                    output,
                )
                .await?;
            }
            Message::Update(request) => {
                warm_update::execute(
                    live,
                    cx,
                    request,
                    ordinal,
                    controls.controls.updates,
                    output,
                )
                .await?;
            }
            Message::ModelMigration(request) => {
                model_migration::execute(
                    live,
                    cx,
                    &request,
                    ordinal,
                    controls.migration.as_ref(),
                    output,
                )
                .await?;
            }
        }
    }
}

// Existing search/activation regression fixtures deliberately exercise the
// non-writing server. Production callers must supply both grants explicitly.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub async fn run<R: BufRead, W: Write>(
    live: &NativeLiveHybridIndex,
    cx: &Cx,
    input: &mut R,
    output: &mut W,
    defaults: (Mode, usize),
    allow_activation: bool,
    base_filter: Option<&filter::Filter>,
    policy: &query::Policy,
) -> Result<()> {
    run_with_controls(
        live,
        cx,
        input,
        output,
        defaults,
        Controls {
            activation: allow_activation,
            updates: false,
        },
        base_filter,
        policy,
    )
    .await
}
