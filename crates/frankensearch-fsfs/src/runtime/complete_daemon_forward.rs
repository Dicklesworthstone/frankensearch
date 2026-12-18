//! Buffered CLI forwarding with a checked configuration and retained resources.
//!
//! The request deliberately has no top-level `query`: an older daemon must
//! refuse it rather than execute the query while ignoring its configuration.
//! Connect/write/read use the existing bounded control transport. The
//! forwarder itself never retrieves locally, starts a daemon, or replays after
//! ambiguous delivery; the search command decides around it whether to start one.

use std::collections::HashMap;
use std::fmt;
use std::future::Future;
use std::io::Write;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use asupersync::Cx;
use frankensearch_core::{SearchError, SearchResult};
use serde::{Deserialize, Serialize};

use super::super::super::{
    FSFS_DAEMON_RESPONSE_MAX_BYTES, LiveRetainedSearchReader, SearchCacheKey, SearchExecutionMode,
    SearchServeOptions, SearchServeRequest,
};
use super::{
    FSFS_DAEMON_CLIENT_IO_TIMEOUT_MS, FsfsRuntime, PeerOutcome, SearchExecutionFlags,
    complete_cli_error, control, encode_response, pressure_timestamp_ms,
    retained_search_checkpoint, run_request, streaming, write_response,
};
use crate::adapters::format_emitter::meta_for_format;
use crate::degradation_advisor::SearchRecoveryContext;
use crate::output_schema::{
    OUTPUT_SCHEMA_VERSION, OutputEnvelope, OutputError, SearchPayload, output_error_from,
};
use crate::{CliCommand, FsfsConfig, OutputFormat};

// Buffered and progressive CLI requests share this protocol version.
// The configuration contract also binds the answer-cache schema, so a peer
// that would produce an obsolete answer cannot serve a new client.
// 3: the WAL top-k repair (0dc3df2f).
// 4: request-scoped, retained-reader inline explanations.
// 5: fast scores for quality-discovered Refined documents.
// 6: coverage-scaled quality weight for windowed sources.
// 7: query exclusions apply to the vector lanes.
// 8: `type:`/`lang:` filters accept language names.
// 9: extension filter clauses widen each other.
// 10: colons that name no field reach the lexical lane.
// 11: snippets mask credential tokens and private-key material.
// 12: the search policy travels with each request (`SearchPolicy`).
// 13: shared buffered/progressive cache and configured search delivery budgets.
// 14: checked registered model selection; no implicit quality-producer substitution.
// 15: explicit quality-only retrieval travels with each request.
// 16: explicit ranking-prior policy travels with every request and cache key.
// 17: exact JSON score parsing, including replies loaded from a cache.
// 18: client-owned expansion exchange over one retained daemon request.
// 19: registered reranking cannot load unverified shadow weights.
// 20: degraded search phases carry canonical per-lane recovery diagnostics.
// 21: quoted literals and case-insensitive phrase exclusions agree across lanes.
// 22: reranking scores its candidate window before the displayed page is cut.
// 23: zero is a valid result limit; empty rerank decisions and scores follow it.
// 24: pressure profiles and degradation overrides bind the answer policy.
const VERSION: u32 = 24;
static REQUEST_SEQUENCE: AtomicU64 = AtomicU64::new(0);

#[path = "complete_daemon_forward_stream.rs"]
mod progressive;

#[path = "complete_daemon_expansion.rs"]
mod expansion;

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ForwardedSearch {
    fsfs_complete_cli: u32,
    request_id: String,
    search: SearchRequest,
}

#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SearchRequest {
    query: String,
    limit: usize,
    quality_only: bool,
    filter: Option<String>,
    #[serde(default)]
    visibility_scope: bool,
    explain: bool,
    expand: bool,
    store_root: PathBuf,
    configuration: serde_json::Value,
    policy: SearchPolicy,
}

impl SearchRequest {
    fn admission_policy(&self) -> (Duration, SearchExecutionMode) {
        let mode = if self.quality_only {
            SearchExecutionMode::QualityOnly
        } else if FsfsRuntime::is_lexical_complement_query(&self.query) {
            SearchExecutionMode::LexicalOnly
        } else if self.policy.fast_only {
            SearchExecutionMode::FastOnly
        } else {
            SearchExecutionMode::Full
        };
        (self.delivery_budget(), mode)
    }

    fn delivery_budget(&self) -> Duration {
        let ordinary = self.policy.delivery_budget();
        if !self.expand {
            return ordinary;
        }
        let per_query = self
            .policy
            .quality_timeout_ms
            .saturating_add(if self.policy.rerank {
                self.policy.rerank_timeout_ms
            } else {
                0
            });
        ordinary
            .saturating_add(Duration::from_millis(per_query.saturating_mul(
                u64::try_from(crate::query_expansion::MAX_EXPANDED_QUERIES - 1).unwrap_or(u64::MAX),
            )))
            .saturating_add(crate::query_expansion::LLM_REQUEST_TIMEOUT)
    }

    /// The policy is already installed on the per-request runtime. Omitted
    /// serve overrides preserve that exact policy in the common executor.
    fn as_serve_request(&self, mode: SearchExecutionMode) -> SearchServeRequest {
        SearchServeRequest {
            query: self.query.clone(),
            limit: Some(self.limit),
            mode: Some(mode.label().to_owned()),
            filter: self.filter.clone(),
            visibility_scope: self.visibility_scope,
            rerank: None,
            rerank_timeout_ms: None,
            quality_weight: None,
            quality_timeout_ms: None,
            rrf_k: None,
            fast_only: None,
            ranking_priors: None,
        }
    }
}

/// The search knobs a warm daemon applies per request, as the legacy query
/// daemon applies its request policy: they change how one query is ranked,
/// not which models, generation or privacy rules serve it. Changing one in a
/// config file or with `--fast-only`/`--rerank` therefore needs no other
/// daemon. They are left out of the configuration contract, which stays
/// exact for everything else.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SearchPolicy {
    quality_weight: f64,
    rrf_k: f64,
    quality_timeout_ms: u64,
    fast_only: bool,
    ranking_priors: bool,
    rerank: bool,
    rerank_timeout_ms: u64,
}

impl SearchPolicy {
    /// The `[search]` keys this policy carries.
    const KEYS: [&'static str; 7] = [
        "quality_weight",
        "rrf_k",
        "quality_timeout_ms",
        "fast_only",
        "ranking_priors",
        "rerank",
        "rerank_timeout_ms",
    ];

    const fn of(config: &FsfsConfig) -> Self {
        Self {
            quality_weight: config.search.quality_weight,
            rrf_k: config.search.rrf_k,
            quality_timeout_ms: config.search.quality_timeout_ms,
            fast_only: config.search.fast_only,
            ranking_priors: config.search.ranking_priors,
            rerank: config.search.rerank,
            rerank_timeout_ms: config.search.rerank_timeout_ms,
        }
    }

    fn delivery_budget(self) -> Duration {
        FsfsRuntime::search_daemon_delivery_budget(
            self.quality_timeout_ms,
            self.rerank,
            self.rerank_timeout_ms,
        )
    }

    /// Set this policy on `runtime`, which then searches with it. A value a
    /// config file could not hold is refused, as it would be there.
    fn apply_to(self, runtime: &mut FsfsRuntime) -> SearchResult<()> {
        let mut search = runtime.config.search.clone();
        search.quality_weight = self.quality_weight;
        search.rrf_k = self.rrf_k;
        search.quality_timeout_ms = self.quality_timeout_ms;
        search.fast_only = self.fast_only;
        search.ranking_priors = self.ranking_priors;
        search.rerank = self.rerank;
        search.rerank_timeout_ms = self.rerank_timeout_ms;
        crate::config::validate_search_policy(&search)?;
        runtime.config.search = search;
        runtime.cli_input.overrides.fast_only = Some(self.fast_only);
        runtime.cli_input.overrides.quality_timeout_ms = Some(self.quality_timeout_ms);
        runtime.cli_input.overrides.ranking_priors = Some(self.ranking_priors);
        runtime.cli_input.overrides.rerank = Some(self.rerank);
        runtime.cli_input.overrides.rerank_timeout_ms = Some(self.rerank_timeout_ms);
        Ok(())
    }
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Reply {
    fsfs_complete_cli: u32,
    request_id: String,
    query: String,
    result: OutputEnvelope<SearchPayload>,
}

/// Preserve the peer's canonical error as a source, not just the JSON parser's
/// failure or a generic "daemon unavailable" message. Returning this error
/// never authorizes the caller to re-run retrieval in the client process.
#[derive(Debug)]
struct RemoteSearchFailure(OutputError);

impl fmt::Display for RemoteSearchFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "complete-generation daemon refused search: {:?}", self.0)
    }
}

impl std::error::Error for RemoteSearchFailure {}

fn codec_error(error: serde_json::Error) -> SearchError {
    SearchError::SubsystemError {
        subsystem: "fsfs.complete_generation.daemon_protocol",
        source: Box::new(error),
    }
}

fn configuration_contract(config: &FsfsConfig) -> SearchResult<serde_json::Value> {
    let mut value = serde_json::to_value(config).map_err(codec_error)?;
    value["answer_cache_schema"] = crate::runtime::FSFS_SEARCH_CACHE_SCHEMA_VERSION.into();
    // Limit and explanations are explicit request arguments, not properties
    // of warmed models. An ordinary daemon can explain a particular request.
    // The search policy travels with each request and is applied to it.
    // Everything else remains exact: in particular, no model, producer,
    // privacy, or pressure-policy mismatch is silently ignored.
    if let Some(search) = value
        .get_mut("search")
        .and_then(serde_json::Value::as_object_mut)
    {
        search.remove("default_limit");
        search.remove("explain");
        for key in SearchPolicy::KEYS {
            search.remove(key);
        }
    }
    Ok(value)
}

pub(super) fn is_forwarded(bytes: &[u8]) -> bool {
    progressive::is_streamed(bytes)
        || serde_json::from_slice::<serde_json::Value>(bytes)
            .is_ok_and(|value| value.get("fsfs_complete_cli").is_some())
}

fn decode_request(bytes: &[u8]) -> SearchResult<ForwardedSearch> {
    // Decode the original bytes so duplicate fields cannot become last-wins
    // authority. Unknown fields, including attempted control/stream commands,
    // are rejected rather than stripped and sent through another path.
    let request: ForwardedSearch = serde_json::from_slice(bytes).map_err(codec_error)?;
    if request.fsfs_complete_cli != VERSION
        || request.request_id.is_empty()
        || request.request_id.len() > 128
    {
        return Err(complete_cli_error(
            "daemon_protocol",
            "invalid CLI protocol version or request id",
        ));
    }
    if request.search.quality_only && request.search.policy.fast_only {
        return Err(complete_cli_error(
            "daemon_mode",
            "quality-only and fast-only search are mutually exclusive",
        ));
    }
    Ok(request)
}

fn validate_request(
    runtime: &FsfsRuntime,
    store_root: &Path,
    request: &ForwardedSearch,
) -> SearchResult<()> {
    if request.search.store_root != store_root {
        return Err(complete_cli_error(
            "daemon_root",
            "peer serves a different complete-generation store",
        ));
    }
    if request.search.configuration != configuration_contract(runtime.config())? {
        return Err(complete_cli_error(
            "daemon_config",
            "client and daemon configurations differ; start the daemon with the same configuration or use --no-daemon; no settings were discarded and no fallback was attempted",
        ));
    }
    Ok(())
}

fn make_request(
    runtime: &FsfsRuntime,
    root: &Path,
    query: &str,
    limit: usize,
) -> SearchResult<ForwardedSearch> {
    let mode = runtime.search_mode_for_query(query, runtime.requested_search_mode())?;
    runtime.validate_semantic_model_selection(mode)?;
    let overrides = &runtime.cli_input.overrides;
    let search = &runtime.config.search;
    if overrides
        .fast_only
        .is_some_and(|value| value != search.fast_only)
        || overrides.rerank.is_some_and(|value| value != search.rerank)
        || overrides
            .quality_timeout_ms
            .is_some_and(|value| value != search.quality_timeout_ms)
        || overrides
            .rerank_timeout_ms
            .is_some_and(|value| value != search.rerank_timeout_ms)
    {
        return Err(complete_cli_error(
            "daemon_config",
            "search overrides must be resolved into the runtime configuration before forwarding",
        ));
    }
    let sequence = REQUEST_SEQUENCE
        .try_update(Ordering::Relaxed, Ordering::Relaxed, |value| {
            value.checked_add(1)
        })
        .map_err(|_| complete_cli_error("daemon_protocol", "request sequence exhausted"))?;
    Ok(ForwardedSearch {
        fsfs_complete_cli: VERSION,
        request_id: format!(
            "cli-{}-{}-{sequence}",
            std::process::id(),
            pressure_timestamp_ms()
        ),
        search: SearchRequest {
            query: query.to_owned(),
            limit,
            quality_only: runtime.cli_input.quality_only,
            filter: runtime.cli_input.filter.clone(),
            visibility_scope: runtime.cli_input.visibility_scope,
            explain: runtime.config.search.explain,
            expand: runtime.cli_input.expand,
            store_root: std::fs::canonicalize(root)?,
            configuration: configuration_contract(runtime.config())?,
            policy: SearchPolicy::of(runtime.config()),
        },
    })
}

fn decode_reply(bytes: &[u8], request: &ForwardedSearch) -> SearchResult<SearchPayload> {
    let reply: Reply = serde_json::from_slice(bytes).map_err(codec_error)?;
    // Every daemon refuses a request of another protocol version before
    // searching, and answers in its own: another fsfs build started it.
    if reply.fsfs_complete_cli != VERSION {
        return Err(SearchError::InvalidConfig {
            field: "complete_generation.daemon_version".to_owned(),
            value: reply.fsfs_complete_cli.to_string(),
            reason: format!(
                "the query daemon was started by another fsfs build (protocol {}; this client speaks {VERSION}); stop it with `fsfs daemon --stop` or search with --no-daemon",
                reply.fsfs_complete_cli
            ),
        });
    }
    if reply.request_id != request.request_id
        || reply.query != request.search.query
        || reply.result.v != OUTPUT_SCHEMA_VERSION
        || reply.result.meta.command != "search"
    {
        return Err(complete_cli_error(
            "daemon_response",
            "response identity or schema does not match this search",
        ));
    }
    match (reply.result.ok, reply.result.data, reply.result.error) {
        (true, Some(payload), None) => Ok(payload),
        (false, None, Some(error)) if (1..=255).contains(&error.exit_code) => {
            Err(SearchError::SubsystemError {
                subsystem: "fsfs.complete_generation.remote_search",
                source: Box::new(RemoteSearchFailure(error)),
            })
        }
        _ => Err(complete_cli_error(
            "daemon_response",
            "inconsistent search response envelope or query",
        )),
    }
}

impl FsfsRuntime {
    /// Recover a validated forwarding reply's structured error so callers
    /// can preserve its exit status, error code and recovery guidance.
    /// Admitted expansion failures retain their original diagnostic too;
    /// unrelated errors and failures before admission return `None`.
    #[must_use]
    pub fn forwarded_search_error(error: &SearchError) -> Option<&OutputError> {
        if let Some(error) = progressive::reported_error(error) {
            return Some(error);
        }
        if let Some(error) = expansion::reported_error(error) {
            return Some(error);
        }
        match error {
            SearchError::SubsystemError { subsystem, source }
                if *subsystem == "fsfs.search.serve.remote_search" =>
            {
                source
                    .downcast_ref::<super::super::super::SearchServeRemoteError>()
                    .map(|failure| &failure.0)
            }
            SearchError::SubsystemError { subsystem, source }
                if *subsystem == "fsfs.complete_generation.remote_search" =>
            {
                source
                    .downcast_ref::<RemoteSearchFailure>()
                    .map(|failure| &failure.0)
            }
            _ => None,
        }
    }

    /// Whether `error` is a daemon's refusal of a forwarded search because it
    /// runs with another configuration or was started by another fsfs build
    /// (another protocol version). Either refuses before searching, and a
    /// refused request has delivered no output, so the search may still be
    /// served elsewhere.
    pub(crate) fn is_stale_daemon_refusal(error: &SearchError) -> bool {
        match error {
            SearchError::InvalidConfig { field, .. } => {
                field == "complete_generation.daemon_version"
            }
            SearchError::SubsystemError { subsystem, source }
                if *subsystem == "fsfs.complete_generation.remote_search" =>
            {
                source
                    .downcast_ref::<RemoteSearchFailure>()
                    .is_some_and(|failure| {
                        failure.0.field.as_deref() == Some("complete_generation.daemon_config")
                    })
            }
            _ => false,
        }
    }

    /// True when a forwarded stream already emitted its terminal record, or
    /// its output writer failed after possibly exposing part of a record.
    #[must_use]
    pub fn forwarded_search_error_was_emitted(error: &SearchError) -> bool {
        progressive::reported_error(error).is_some()
    }

    /// Query an already-running complete-generation daemon without opening the
    /// catalog, vectors or models in this client. Failure is final for this
    /// request, including malformed replies and an absent socket.
    ///
    /// # Errors
    /// Returns transport, cancellation, protocol or the remote search error.
    pub(crate) async fn query_complete_generation_daemon(
        &self,
        cx: &Cx,
        root: &Path,
        query: &str,
        limit: usize,
    ) -> SearchResult<SearchPayload> {
        self.query_complete_generation_daemon_with_query_expansion(
            cx,
            root,
            query,
            limit,
            self.expand_search_query(cx, query),
        )
        .await
    }

    async fn query_complete_generation_daemon_with_query_expansion<F>(
        &self,
        cx: &Cx,
        root: &Path,
        query: &str,
        limit: usize,
        expansion_future: F,
    ) -> SearchResult<SearchPayload>
    where
        F: Future<Output = SearchResult<crate::query_expansion::ExpansionResult>> + Send,
    {
        retained_search_checkpoint(cx)?;
        if self.cli_input.stream {
            return Err(complete_cli_error(
                "daemon_options",
                "buffered forwarding cannot satisfy a streaming search",
            ));
        }
        let request = make_request(self, root, query, limit)?;
        let mut bytes = serde_json::to_vec(&request).map_err(codec_error)?;
        bytes.write_all(b"\n")?;
        let socket = self.complete_generation_socket_path(root)?;
        let started = Instant::now();
        let mut peer = control::connect_and_send(
            cx,
            &socket,
            &bytes,
            started,
            Duration::from_millis(FSFS_DAEMON_CLIENT_IO_TIMEOUT_MS),
        )
        .await?;
        let response = control::read_response(
            cx,
            &peer,
            FSFS_DAEMON_RESPONSE_MAX_BYTES,
            control::remaining(started, request.search.delivery_budget())?,
        )
        .await?;
        if request.search.expand {
            if !expansion::is_ready(&response) {
                return match decode_reply(&response, &request) {
                    Err(error) => Err(error),
                    Ok(_) => Err(complete_cli_error(
                        "daemon_expansion",
                        "expanded search completed without the client variants",
                    )),
                };
            }
            expansion::validate_ready(&response, &request)?;
            return async {
                expansion::send_variants(
                    cx,
                    &mut peer,
                    &request,
                    started,
                    request.search.delivery_budget(),
                    expansion_future,
                )
                .await?;
                let response = control::read_response(
                    cx,
                    &peer,
                    FSFS_DAEMON_RESPONSE_MAX_BYTES,
                    control::remaining(started, request.search.delivery_budget())?,
                )
                .await?;
                let payload = decode_reply(&response, &request)?;
                retained_search_checkpoint(cx)?;
                Ok(payload)
            }
            .await
            .map_err(expansion::after_started);
        }
        let payload = decode_reply(&response, &request)?;
        retained_search_checkpoint(cx)?;
        Ok(payload)
    }
}

fn query_runtime(
    session: &LiveRetainedSearchReader,
    request: &SearchRequest,
    stream: bool,
) -> SearchResult<FsfsRuntime> {
    // Clone the *admitted* runtime, not the store-root runtime. Hydration and
    // retrieval must point at the same pinned bundle. The filter is request
    // scoped; None explicitly clears any filter from daemon startup.
    let mut query_runtime = session.reader.runtime.clone();
    query_runtime.enable_complete_generation_explanations(
        session.store.root(),
        session.reader.generation(),
    )?;
    query_runtime.cli_input.command = CliCommand::Search;
    query_runtime.cli_input.quality_only = request.quality_only;
    query_runtime.cli_input.query = Some(request.query.clone());
    query_runtime.cli_input.filter.clone_from(&request.filter);
    query_runtime.cli_input.visibility_scope = request.visibility_scope;
    query_runtime.cli_input.daemon = false;
    query_runtime.cli_input.daemon_socket = None;
    query_runtime.cli_input.stream = stream;
    if stream {
        query_runtime.cli_input.format = OutputFormat::Jsonl;
    }
    query_runtime.cli_input.expand = request.expand;
    query_runtime.cli_input.overrides.limit = Some(request.limit);
    request.policy.apply_to(&mut query_runtime)?;
    query_runtime.config.search.explain = request.explain;
    query_runtime.cli_input.overrides.explain = Some(request.explain);
    Ok(query_runtime)
}

fn request_recovery_context(
    runtime: &FsfsRuntime,
    request: &SearchRequest,
) -> Option<SearchRecoveryContext> {
    // Reuse the server's resolved policy and the same request overrides as
    // execution. The transport never authorizes interactive acquisition.
    // This clone performs no readiness probe, model loading or filesystem work.
    let mut runtime = runtime.clone();
    runtime.cli_input.quality_only = request.quality_only;
    runtime.cli_input.format = OutputFormat::Json;
    request.policy.apply_to(&mut runtime).ok()?;
    runtime.search_recovery_context()
}

async fn execute(
    cx: &Cx,
    runtime: &FsfsRuntime,
    session: &mut LiveRetainedSearchReader,
    request: &ForwardedSearch,
    cache: Option<&mut HashMap<SearchCacheKey, Vec<SearchPayload>>>,
) -> SearchResult<SearchPayload> {
    if request.search.expand {
        return Err(complete_cli_error(
            "daemon_expansion",
            "expanded search requires its client exchange",
        ));
    }
    validate_request(runtime, session.store.root(), request)?;
    let cache_enabled = cache.is_some();
    let mut disabled_cache = HashMap::new();
    let cache = cache.unwrap_or(&mut disabled_cache);
    if session.refresh(cx).await? {
        // A forwarded request can be the first to observe publication. Clear
        // the old generation before either consulting or filling the shared
        // cache; the next raw request may otherwise see no refresh at all.
        cache.clear();
    }
    let query_runtime = query_runtime(session, &request.search, false)?;
    // The daemon applies its own degradation override to every client, as
    // the legacy query daemon does.
    let mode = query_runtime
        .search_mode_for_query(&request.search.query, query_runtime.requested_search_mode())?;
    if !request.search.explain {
        // Use the ordinary daemon executor so both transports share complete
        // phase payloads, producer checks, cache keys, bounded admission and
        // the refusal to cache failed refinement. The request policy is already
        // installed on query_runtime; omitted serve overrides preserve it.
        let response = query_runtime
            .execute_search_serve_request_with_sink(
                cx,
                request.search.as_serve_request(mode),
                &mut session.reader.resources,
                cache,
                SearchServeOptions {
                    hot_cache_enabled: cache_enabled && !request.search.visibility_scope,
                    persist_explain_session: true,
                },
                None,
            )
            .await?;
        return response.payloads.into_iter().last().ok_or_else(|| {
            complete_cli_error(
                "daemon_response",
                "search completed without an Initial phase",
            )
        });
    }
    // Inline explanations require the actual per-query artifacts. They neither
    // reuse plain cached payloads nor contaminate them with explanation output.
    let mut phases = Box::pin(
        query_runtime.execute_search_phase_artifacts_with_mode_using_resources(
            cx,
            &request.search.query,
            request.search.limit,
            mode,
            &mut session.reader.resources,
            SearchExecutionFlags {
                include_snippets: true,
                persist_explain_session: true,
            },
            None,
        ),
    )
    .await?;
    let mut last = phases.pop().ok_or_else(|| {
        complete_cli_error(
            "daemon_response",
            "search completed without an Initial phase",
        )
    })?;
    query_runtime.attach_complete_search_explanations(cx, &mut last, &session.reader.resources)?;
    Ok(last.payload)
}

async fn execute_expanded(
    cx: &Cx,
    runtime: &FsfsRuntime,
    session: &mut LiveRetainedSearchReader,
    request: &ForwardedSearch,
    cache: Option<&mut HashMap<SearchCacheKey, Vec<SearchPayload>>>,
    peer: &mut UnixStream,
    output: streaming::PhaseWriter,
) -> SearchResult<SearchPayload> {
    validate_request(runtime, session.store.root(), request)?;
    if session.refresh(cx).await?
        && let Some(cache) = cache
    {
        cache.clear();
    }
    let query_runtime = query_runtime(session, &request.search, false)?;
    // Pinning/admission precedes the client handshake. Neither the LLM wait
    // nor any later query variant can refresh this request onto a successor.
    let expanded = expansion::receive_variants(cx, request, peer, output).await?;
    let payload = query_runtime
        .execute_retained_expanded_queries(
            cx,
            &mut session.reader.resources,
            &request.search.query,
            request.search.limit,
            &expanded.queries,
        )
        .await?;
    if expanded.queries.len() > 1 {
        query_runtime.invalidate_complete_generation_explanation(&request.search.query)?;
    }
    // The fused ranking depends on client variants, which are not an ordinary
    // query-cache key. It neither reads nor populates the plain result cache.
    Ok(payload)
}

pub(super) async fn serve(
    cx: &Cx,
    runtime: &FsfsRuntime,
    session: &mut LiveRetainedSearchReader,
    peer: &mut UnixStream,
    bytes: &[u8],
    timeout: Duration,
    cache: Option<&mut HashMap<SearchCacheKey, Vec<SearchPayload>>>,
) -> SearchResult<PeerOutcome> {
    if progressive::is_streamed(bytes) {
        return Box::pin(progressive::serve(
            cx, runtime, session, peer, bytes, timeout, cache,
        ))
        .await;
    }
    let mut expansion_peer = peer.try_clone()?;
    serve_buffered_with_recovery(
        cx,
        peer,
        bytes,
        timeout,
        Some(runtime),
        |request, output| async move {
            if request.search.expand {
                Box::pin(execute_expanded(
                    cx,
                    runtime,
                    session,
                    &request,
                    cache,
                    &mut expansion_peer,
                    output,
                ))
                .await
            } else {
                Box::pin(execute(cx, runtime, session, &request, cache)).await
            }
        },
    )
    .await
}

/// Preserve the request's existing end-to-end budget while the daemon admits
/// its shared reader snapshot. The actual server still validates the bytes.
pub(super) fn admission_policy(bytes: &[u8]) -> SearchResult<(Duration, SearchExecutionMode)> {
    if progressive::is_streamed(bytes) {
        progressive::admission_policy(bytes)
    } else {
        Ok(decode_request(bytes)?.search.admission_policy())
    }
}

/// Project only requests which use the ordinary answer cache, after the same
/// strict protocol and configuration checks as their transport execution.
pub(super) fn cache_request(
    runtime: &FsfsRuntime,
    session: &LiveRetainedSearchReader,
    bytes: &[u8],
) -> SearchResult<Option<(FsfsRuntime, SearchServeRequest)>> {
    let streamed = progressive::is_streamed(bytes);
    let request = if streamed {
        progressive::cache_request(bytes)?
    } else {
        decode_request(bytes)?
    };
    validate_request(runtime, session.store.root(), &request)?;
    if request.search.expand || request.search.explain {
        return Ok(None);
    }
    let query_runtime = query_runtime(session, &request.search, streamed)?;
    let mode = query_runtime
        .search_mode_for_query(&request.search.query, query_runtime.requested_search_mode())?;
    Ok(Some((query_runtime, request.search.as_serve_request(mode))))
}

pub(super) async fn refuse_admission(
    cx: &Cx,
    runtime: &FsfsRuntime,
    peer: &mut UnixStream,
    bytes: &[u8],
    timeout: Duration,
    error: SearchError,
) -> SearchResult<PeerOutcome> {
    if progressive::is_streamed(bytes) {
        progressive::refuse_admission(cx, runtime, peer, bytes, timeout, error).await
    } else {
        serve_buffered_with_recovery(cx, peer, bytes, timeout, Some(runtime), |_, _| async {
            Err(error)
        })
        .await
    }
}

/// The ordinary buffered transport, with one caller-owned execution future.
/// Use the same connection driver as progressive delivery but never expose a
/// writer to ordinary search. Expanded requests use the shared output queue
/// only for their correlated internal handshake. Peer loss releases the execution borrow before the next client;
/// its own delivery budget still owns deadlines and caller cancellation.
#[cfg(test)]
async fn serve_buffered<F, Fut>(
    cx: &Cx,
    peer: &mut UnixStream,
    bytes: &[u8],
    timeout: Duration,
    execute: F,
) -> SearchResult<PeerOutcome>
where
    F: FnOnce(ForwardedSearch, streaming::PhaseWriter) -> Fut,
    Fut: Future<Output = SearchResult<SearchPayload>>,
{
    serve_buffered_with_recovery(cx, peer, bytes, timeout, None, execute).await
}

async fn serve_buffered_with_recovery<F, Fut>(
    cx: &Cx,
    peer: &mut UnixStream,
    bytes: &[u8],
    timeout: Duration,
    recovery_runtime: Option<&FsfsRuntime>,
    execute: F,
) -> SearchResult<PeerOutcome>
where
    F: FnOnce(ForwardedSearch, streaming::PhaseWriter) -> Fut,
    Fut: Future<Output = SearchResult<SearchPayload>>,
{
    let request = decode_request(bytes);
    let recovery_context = request
        .as_ref()
        .ok()
        .and_then(|request| request_recovery_context(recovery_runtime?, &request.search));
    let request_id = request
        .as_ref()
        .map_or_else(|_| String::new(), |value| value.request_id.clone());
    let query = request
        .as_ref()
        .map_or_else(|_| String::new(), |value| value.search.query.clone());
    let result = match request {
        Ok(request) => {
            let connection = streaming::PhaseWriter::new(peer)?;
            let output = connection.clone();
            let result = run_request(
                cx,
                request.search.delivery_budget(),
                // Keep even synchronous closure setup behind the first peer
                // check. Constructing a request after disconnect starts no work.
                streaming::drive(
                    cx,
                    &connection,
                    async move { execute(request, output).await },
                ),
            )
            .await;
            if connection.failed() || connection.has_pending() {
                // A timeout or failed write may have exposed only part of an
                // internal handshake. Never append a fresh envelope to it.
                return Err(result.err().unwrap_or_else(|| {
                    complete_cli_error("daemon_response", "buffered output did not finish draining")
                }));
            }
            result
        }
        Err(error) => Err(error),
    };
    if matches!(result, Err(SearchError::Cancelled { .. })) {
        return result.map(|_| PeerOutcome::Search);
    }
    let envelope = match result {
        Ok(payload) => {
            let warnings = FsfsRuntime::search_generation_warnings(&payload);
            OutputEnvelope::success(
                payload,
                meta_for_format("search", OutputFormat::Json),
                super::super::iso_timestamp_now(),
            )
            .with_warnings(warnings)
        }
        Err(error) => error_envelope_with_recovery(&error, recovery_context.as_ref()),
    };
    let reply = Reply {
        fsfs_complete_cli: VERSION,
        request_id,
        query,
        result: envelope,
    };
    let encoded = match encode_response(&reply) {
        Ok(encoded) => encoded,
        Err(error) => encode_response(&Reply {
            result: error_envelope(&error),
            ..reply
        })?,
    };
    write_response(cx, peer, &encoded, timeout).await?;
    Ok(PeerOutcome::Search)
}

fn error_envelope(error: &SearchError) -> OutputEnvelope<SearchPayload> {
    error_envelope_with_recovery(error, None)
}

fn error_envelope_with_recovery(
    error: &SearchError,
    recovery: Option<&SearchRecoveryContext>,
) -> OutputEnvelope<SearchPayload> {
    OutputEnvelope::error(
        recovery.map_or_else(
            || output_error_from(error),
            |context| context.output_error(error),
        ),
        meta_for_format("search", OutputFormat::Json),
        super::super::iso_timestamp_now(),
    )
}

#[cfg(test)]
mod remote_error_tests {
    use super::*;

    fn error_reply(exit_code: Option<i32>) -> (Reply, ForwardedSearch) {
        let root = tempfile::tempdir().unwrap();
        let runtime = FsfsRuntime::new(FsfsConfig::default());
        let request = make_request(&runtime, root.path(), "query", 10).unwrap();
        let original = complete_cli_error("test_remote", "original remote diagnosis");
        let mut envelope = error_envelope(&original);
        if let Some(exit_code) = exit_code {
            envelope.error.as_mut().unwrap().exit_code = exit_code;
        }
        let reply = Reply {
            fsfs_complete_cli: VERSION,
            request_id: request.request_id.clone(),
            query: request.search.query.clone(),
            result: envelope,
        };
        (reply, request)
    }

    #[test]
    fn forwarded_error_preserves_the_complete_canonical_error() {
        let (reply, request) = error_reply(None);
        let expected = serde_json::to_value(reply.result.error.as_ref().unwrap()).unwrap();
        let error = decode_reply(&serde_json::to_vec(&reply).unwrap(), &request).unwrap_err();
        let original = FsfsRuntime::forwarded_search_error(&error).unwrap();
        assert_eq!(serde_json::to_value(original).unwrap(), expected);
        assert!(error.to_string().contains("original remote diagnosis"));
    }

    #[test]
    fn failed_remote_reply_cannot_claim_success_or_out_of_range_exit_status() {
        for exit_code in [0, -1, 256] {
            let (reply, request) = error_reply(Some(exit_code));
            let error = decode_reply(&serde_json::to_vec(&reply).unwrap(), &request).unwrap_err();
            assert!(matches!(error, SearchError::InvalidConfig { .. }));
            assert!(FsfsRuntime::forwarded_search_error(&error).is_none());
        }
    }

    #[test]
    fn subsystem_name_alone_does_not_authorize_a_remote_error() {
        let error = SearchError::SubsystemError {
            subsystem: "fsfs.complete_generation.remote_search",
            source: Box::new(std::io::Error::other("not a decoded forwarding reply")),
        };
        assert!(FsfsRuntime::forwarded_search_error(&error).is_none());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use asupersync::test_utils::run_test_with_cx;
    use std::io::{Read, Write};
    use std::os::unix::net::UnixListener;
    use std::time::Instant;

    fn request(root: &Path) -> (FsfsRuntime, ForwardedSearch) {
        let runtime = FsfsRuntime::new(FsfsConfig::default());
        let request = make_request(&runtime, root, "sharedtoken", 10).unwrap();
        (runtime, request)
    }

    #[test]
    fn forwarded_search_rejects_unresolved_quality_timeout_and_rerank_timeout() {
        let root = tempfile::tempdir().unwrap();
        let (mut runtime, _) = request(root.path());
        let forward = |runtime: &FsfsRuntime| make_request(runtime, root.path(), "sharedtoken", 10);
        runtime.cli_input.overrides.quality_timeout_ms = Some(2_000);
        assert!(forward(&runtime).is_err());
        runtime.config.search.quality_timeout_ms = 2_000;
        assert_eq!(
            forward(&runtime).unwrap().search.policy.quality_timeout_ms,
            2_000
        );

        runtime.cli_input.overrides.rerank_timeout_ms = Some(9_000);
        assert!(forward(&runtime).is_err());
        runtime.config.search.rerank_timeout_ms = 9_000;
        let request = forward(&runtime).unwrap();
        assert_eq!(request.search.policy.rerank_timeout_ms, 9_000);
        assert!(!request.search.policy.rerank);
        assert_eq!(request.search.delivery_budget(), Duration::from_secs(32));
    }

    #[test]
    fn forwarded_replies_and_phase_value_hops_preserve_score_bits() {
        use crate::output_schema::{SearchHitPayload, SearchOutputPhase};

        let root = tempfile::tempdir().unwrap();
        let (_, request) = request(root.path());
        let scores = [1.0_f64 / 65.0, 1.0 / 67.0, 1.0 / 61.0 + 1.0 / 62.0];
        let expected = scores.map(f64::to_bits);
        let hits = scores
            .iter()
            .enumerate()
            .map(|(index, &score)| SearchHitPayload {
                rank: index + 1,
                path: format!("result-{index}.rs"),
                line: None,
                score,
                snippet: None,
                lexical_rank: Some(index),
                semantic_rank: None,
                hash_rank: None,
                in_both_sources: false,
            })
            .collect();
        let mut payload = SearchPayload::new(
            request.search.query.clone(),
            SearchOutputPhase::Refined,
            scores.len(),
            hits,
        );
        for hop in 0..4 {
            let reply = Reply {
                fsfs_complete_cli: VERSION,
                request_id: request.request_id.clone(),
                query: request.search.query.clone(),
                result: OutputEnvelope::success(
                    payload,
                    meta_for_format("search", OutputFormat::Json),
                    super::super::super::iso_timestamp_now(),
                ),
            };
            payload = decode_reply(&encode_response(&reply).unwrap(), &request).unwrap();
            // Progressive delivery also decodes a JSON Value before projecting
            // typed hits. A cache/peer round trip must preserve the same bits.
            let phase: serde_json::Value =
                serde_json::from_slice(&serde_json::to_vec(&payload).unwrap()).unwrap();
            payload = serde_json::from_value(phase).unwrap();
            assert_eq!(
                payload
                    .hits
                    .iter()
                    .map(|hit| hit.score.to_bits())
                    .collect::<Vec<_>>(),
                expected,
                "score bits changed at transport hop {hop}"
            );
        }
    }

    #[test]
    fn forwarded_request_has_no_legacy_query_and_preserves_filter_and_limit() {
        let root = tempfile::tempdir().unwrap();
        let (mut runtime, _) = request(root.path());
        runtime.cli_input.filter = Some("ext:rs".to_owned());
        let request =
            make_request(&runtime, root.path(), "query\nwith newline", usize::MAX).unwrap();
        let bytes = serde_json::to_vec(&request).unwrap();
        assert!(is_forwarded(&bytes));
        assert!(
            serde_json::from_slice::<serde_json::Value>(&bytes)
                .unwrap()
                .get("query")
                .is_none()
        );
        assert!(
            FsfsRuntime::parse_search_serve_request(std::str::from_utf8(&bytes).unwrap()).is_err()
        );
        let decoded = decode_request(&bytes).unwrap();
        assert_eq!(decoded.search.filter.as_deref(), Some("ext:rs"));
        assert_eq!(decoded.search.limit, usize::MAX);
        assert_eq!(decoded.search.query, "query\nwith newline");
        assert!(!decoded.search.quality_only);
        validate_request(
            &runtime,
            &std::fs::canonicalize(root.path()).unwrap(),
            &decoded,
        )
        .unwrap();
    }

    #[test]
    fn forwarded_quality_only_mode_is_explicit_and_cannot_conflict_with_fast_only() {
        let root = tempfile::tempdir().unwrap();
        let (_, mut request) = request(root.path());
        request.search.quality_only = true;
        let bytes = serde_json::to_vec(&request).unwrap();
        let decoded = decode_request(&bytes).expect("quality-only transport request");
        assert!(decoded.search.quality_only);
        let serve = decoded
            .search
            .as_serve_request(SearchExecutionMode::QualityOnly);
        assert_eq!(serve.mode.as_deref(), Some("quality_only"));
        assert_eq!(serve.query, request.search.query);
        assert_eq!(serve.limit, Some(request.search.limit));

        let mut missing_mode = serde_json::to_value(&request).unwrap();
        missing_mode["search"]
            .as_object_mut()
            .unwrap()
            .remove("quality_only");
        assert!(decode_request(&serde_json::to_vec(&missing_mode).unwrap()).is_err());
        request.search.policy.fast_only = true;
        assert!(decode_request(&serde_json::to_vec(&request).unwrap()).is_err());
    }

    #[cfg(feature = "semantic-support")]
    #[test]
    fn unknown_quality_is_refused_before_forwarding_or_starting_a_daemon() {
        run_test_with_cx(|cx| async move {
            let parent = tempfile::tempdir().unwrap();
            let absent_root = parent.path().join("absent-store");
            let socket = parent.path().join("never-start.sock");
            let mut config = FsfsConfig::default();
            config.indexing.quality_model = "all-minilm-l6-v2!".to_owned();
            let runtime = FsfsRuntime::new(config).with_cli_input(crate::CliInput {
                command: CliCommand::Search,
                query: Some("query".to_owned()),
                daemon: true,
                daemon_socket: Some(socket.clone()),
                ..crate::CliInput::default()
            });
            let refused = |error: SearchError| {
                assert!(matches!(error, SearchError::InvalidConfig { field, .. }
                    if field == "indexing.quality_model"));
            };
            refused(make_request(&runtime, &absent_root, "query", 10).unwrap_err());
            refused(
                runtime
                    .query_complete_generation_daemon(&cx, &absent_root, "query", 10)
                    .await
                    .unwrap_err(),
            );
            for stream in [false, true] {
                let mut requested = runtime.clone();
                requested.cli_input.stream = stream;
                requested.cli_input.format = if stream {
                    OutputFormat::Jsonl
                } else {
                    OutputFormat::Json
                };
                let mut output = Vec::new();
                if stream {
                    refused(
                        requested
                            .stream_complete_generation_daemon(
                                &cx,
                                &absent_root,
                                "query",
                                10,
                                &mut output,
                            )
                            .await
                            .unwrap_err(),
                    );
                }
                refused(
                    Box::pin(requested.run_complete_generation_search_with_writer(
                        &cx,
                        &absent_root,
                        &mut output,
                    ))
                    .await
                    .unwrap_err(),
                );
                assert!(output.is_empty());
                assert!(!absent_root.exists());
                assert!(!socket.exists());
            }
            let mut lexical = runtime;
            lexical.config.pressure.degradation_override =
                crate::config::DegradationOverrideMode::ForceLexicalOnly;
            make_request(&lexical, parent.path(), "query", 10).unwrap();
        });
    }

    #[test]
    fn forwarded_request_rejects_duplicate_unknown_and_unsupported_fields() {
        let root = tempfile::tempdir().unwrap();
        let (_, request) = request(root.path());
        let text = serde_json::to_string(&request).unwrap();
        let duplicate = format!("{{\"fsfs_complete_cli\":{VERSION},{}", &text[1..]);
        assert!(decode_request(duplicate.as_bytes()).is_err());
        for (field, value) in [
            ("stream", serde_json::json!(true)),
            ("fsfs_complete_daemon", serde_json::json!("shutdown")),
        ] {
            let mut value_map = serde_json::to_value(&request).unwrap();
            value_map[field] = value;
            assert!(decode_request(&serde_json::to_vec(&value_map).unwrap()).is_err());
        }
        let mut value = serde_json::to_value(&request).unwrap();
        // Earlier versions cannot acknowledge request-scoped explanations,
        // 4 ranks quality-discovered documents without fast scores, 5
        // gives long windowed sources the whole quality weight, 6 lets
        // excluded documents back through the vector lanes and 7 reads
        // `lang:rust` as a file extension.
        for unsupported in (1..VERSION).chain([VERSION + 1]) {
            value["fsfs_complete_cli"] = serde_json::json!(unsupported);
            assert!(decode_request(&serde_json::to_vec(&value).unwrap()).is_err());
        }
        value["fsfs_complete_cli"] = serde_json::json!(VERSION);
        // The CLI encodes "all" as usize::MAX; an explicit zero stays zero.
        for limit in [0, 1, usize::MAX] {
            value["search"]["limit"] = serde_json::json!(limit);
            let decoded = decode_request(&serde_json::to_vec(&value).unwrap()).unwrap();
            assert_eq!(decoded.search.limit, limit);
        }
        for invalid in [serde_json::json!(-1), serde_json::json!("all")] {
            value["search"]["limit"] = invalid;
            assert!(decode_request(&serde_json::to_vec(&value).unwrap()).is_err());
        }
    }

    #[test]
    fn daemon_contract_refuses_different_models_ranking_privacy_and_store() {
        let root = tempfile::tempdir().unwrap();
        let (runtime, mut request) = request(root.path());
        let canonical_root = std::fs::canonicalize(root.path()).unwrap();
        validate_request(&runtime, &canonical_root, &request).unwrap();
        let original = request.search.configuration.clone();
        assert_eq!(
            original["answer_cache_schema"],
            crate::runtime::FSFS_SEARCH_CACHE_SCHEMA_VERSION
        );
        for section in [
            "indexing",
            "search",
            "privacy",
            "pressure",
            "storage",
            "answer_cache_schema",
        ] {
            request.search.configuration = original.clone();
            request.search.configuration[section] = serde_json::Value::Null;
            assert!(
                matches!(validate_request(&runtime, &canonical_root, &request),
                    Err(SearchError::InvalidConfig { field, .. })
                        if field == "complete_generation.daemon_config"),
                "{section}"
            );
        }
        request.search.configuration = original;
        request.search.store_root = root.path().join("different-store");
        assert!(
            matches!(validate_request(&runtime, &canonical_root, &request),
            Err(SearchError::InvalidConfig { field, .. })
                if field == "complete_generation.daemon_root")
        );
    }

    /// The resolved limit and the per-request search policy are not part of
    /// the warmed configuration contract; the policy travels in the request
    /// instead. A model choice is.
    #[test]
    fn limit_and_search_policy_are_not_part_of_the_warmed_configuration_contract() {
        let first = FsfsConfig::default();
        let mut second = first.clone();
        second.search.default_limit = 123;
        second.search.fast_only = !first.search.fast_only;
        second.search.ranking_priors = !first.search.ranking_priors;
        second.search.rerank = !first.search.rerank;
        second.search.quality_weight = 0.25;
        second.search.rrf_k = 17.0;
        second.search.quality_timeout_ms = first.search.quality_timeout_ms + 100;
        second.search.rerank_timeout_ms = first.search.rerank_timeout_ms + 100;
        assert_eq!(
            configuration_contract(&first).unwrap(),
            configuration_contract(&second).unwrap()
        );
        assert_ne!(SearchPolicy::of(&first), SearchPolicy::of(&second));
        second.indexing.quality_model = "another-quality-model".to_owned();
        assert_ne!(
            configuration_contract(&first).unwrap(),
            configuration_contract(&second).unwrap()
        );
    }

    /// Applying a request's policy sets each knob (and the fast-only and
    /// rerank overrides) on the per-request runtime; a value outside its
    /// config-file range is refused and changes nothing.
    #[test]
    fn a_request_policy_is_applied_or_refused_whole() {
        let mut runtime = FsfsRuntime::new(FsfsConfig::default());
        let mut policy = SearchPolicy::of(&runtime.config);
        policy.quality_weight = 0.25;
        policy.rrf_k = 17.0;
        policy.fast_only = true;
        policy.ranking_priors = true;
        policy.rerank = true;
        policy.quality_timeout_ms = 2_000;
        policy.rerank_timeout_ms = 10_000;
        policy.apply_to(&mut runtime).unwrap();
        assert_eq!(SearchPolicy::of(&runtime.config), policy);
        assert_eq!(runtime.cli_input.overrides.fast_only, Some(true));
        assert_eq!(runtime.cli_input.overrides.quality_timeout_ms, Some(2_000));
        assert_eq!(runtime.cli_input.overrides.ranking_priors, Some(true));
        assert!(runtime.ranking_priors_enabled());
        assert_eq!(runtime.cli_input.overrides.rerank, Some(true));
        assert_eq!(runtime.cli_input.overrides.rerank_timeout_ms, Some(10_000));
        // Delivery includes both requested stages instead of inheriting the
        // five-second framing timeout. Disabled reranking contributes no wait.
        assert_eq!(policy.delivery_budget(), Duration::from_secs(42));
        assert_eq!(
            SearchPolicy {
                rerank: false,
                ..policy
            }
            .delivery_budget(),
            Duration::from_secs(32)
        );

        let before = SearchPolicy::of(&runtime.config);
        for (field, invalid) in [
            (
                "search.quality_weight",
                SearchPolicy {
                    quality_weight: 1.5,
                    ..policy
                },
            ),
            (
                "search.rrf_k",
                SearchPolicy {
                    rrf_k: f64::NAN,
                    ..policy
                },
            ),
            (
                "search.quality_timeout_ms",
                SearchPolicy {
                    quality_timeout_ms: 1,
                    ..policy
                },
            ),
        ] {
            let error = invalid.apply_to(&mut runtime).unwrap_err();
            assert!(
                matches!(&error, SearchError::InvalidConfig { field: refused, .. }
                    if refused == field),
                "{field}: {error:?}"
            );
            assert_eq!(SearchPolicy::of(&runtime.config), before, "{field}");
        }
    }

    #[test]
    fn remote_failure_retains_canonical_diagnostic_and_rejects_reply_misassociation() {
        let root = tempfile::tempdir().unwrap();
        let (_, request) = request(root.path());
        let original = complete_cli_error("test_producer", "wrong semantic producer: fixture");
        let mut reply = Reply {
            fsfs_complete_cli: VERSION,
            request_id: request.request_id.clone(),
            query: request.search.query.clone(),
            result: error_envelope(&original),
        };
        let error = decode_reply(&serde_json::to_vec(&reply).unwrap(), &request).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("wrong semantic producer: fixture")
        );
        assert!(std::error::Error::source(&error).is_some());
        // A reply in another protocol version names another fsfs build's
        // daemon, which a plain search may replace.
        for stale in (1..VERSION).chain([VERSION + 1]) {
            reply.fsfs_complete_cli = stale;
            let error = decode_reply(&serde_json::to_vec(&reply).unwrap(), &request).unwrap_err();
            assert!(
                matches!(&error, SearchError::InvalidConfig { field, value, .. }
                    if field == "complete_generation.daemon_version" && *value == stale.to_string()),
                "{stale}: {error:?}"
            );
            assert!(FsfsRuntime::is_stale_daemon_refusal(&error), "{stale}");
        }
        assert!(
            !FsfsRuntime::is_stale_daemon_refusal(&original),
            "an ordinary refusal is not a stale daemon"
        );
        reply.fsfs_complete_cli = VERSION;
        reply.request_id.push('x');
        assert!(
            matches!(decode_reply(&serde_json::to_vec(&reply).unwrap(), &request),
            Err(SearchError::InvalidConfig { field, .. }) if field == "complete_generation.daemon_response")
        );
        reply.request_id.clone_from(&request.request_id);
        reply.result.ok = true;
        assert!(decode_reply(&serde_json::to_vec(&reply).unwrap(), &request).is_err());
        reply.result.ok = false;
        reply.result.v += 1;
        assert!(decode_reply(&serde_json::to_vec(&reply).unwrap(), &request).is_err());
    }

    #[test]
    fn absent_daemon_never_opens_or_repairs_a_corrupt_store_in_the_client() {
        run_test_with_cx(|cx| async move {
            let root = tempfile::tempdir().unwrap();
            let pointer = root
                .path()
                .join(crate::generation_store::COMPLETE_GENERATION_POINTER);
            std::fs::write(&pointer, "do not repair").unwrap();
            let runtime = FsfsRuntime::new(FsfsConfig::default());
            let error = runtime
                .query_complete_generation_daemon(&cx, root.path(), "x", 10)
                .await
                .unwrap_err();
            assert!(
                matches!(error, SearchError::Io(ref source) if source.kind() == std::io::ErrorKind::NotFound)
            );
            assert_eq!(std::fs::read_to_string(pointer).unwrap(), "do not repair");
            assert_eq!(std::fs::read_dir(root.path()).unwrap().count(), 1);
        });
    }

    #[test]
    fn malformed_peer_response_is_not_retried_or_followed_by_local_retrieval() {
        run_test_with_cx(|cx| async move {
            // The malformed-response probe needs a bindable endpoint before it can run.
            let root = tempfile::tempdir_in("/tmp").unwrap();
            let runtime = FsfsRuntime::new(FsfsConfig::default());
            let path = runtime
                .complete_generation_socket_path(root.path())
                .unwrap();
            let listener = UnixListener::bind(&path).unwrap();
            listener.set_nonblocking(true).unwrap();
            let worker = std::thread::spawn(move || {
                let started = Instant::now();
                let mut peer = loop {
                    match listener.accept() {
                        Ok((peer, _)) => break peer,
                        Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                            assert!(started.elapsed() < Duration::from_secs(5));
                            std::thread::sleep(Duration::from_millis(1));
                        }
                        Err(error) => panic!("accept: {error}"), // ubs:ignore — cfg(test) assertion.
                    }
                };
                peer.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
                peer.set_write_timeout(Some(Duration::from_secs(5)))
                    .unwrap();
                // Consume the actual single framed request before returning a
                // corrupt reply. Returning closes the one owned listener too.
                let mut line = Vec::new();
                loop {
                    let mut byte = [0];
                    peer.read_exact(&mut byte).unwrap();
                    line.push(byte[0]);
                    if byte[0] == b'\n' {
                        break;
                    }
                }
                assert!(decode_request(&line).is_ok());
                peer.write_all(b"{corrupt reply}\n").unwrap();
            });
            let result = runtime
                .query_complete_generation_daemon(&cx, root.path(), "x", 10)
                .await;
            worker.join().unwrap();
            assert!(
                matches!(result, Err(SearchError::SubsystemError { subsystem, .. })
                if subsystem == "fsfs.complete_generation.daemon_protocol")
            );
            assert!(!root.path().join("generations").exists());
        });
    }
}

#[cfg(all(test, not(feature = "embedded-models")))]
mod generation_tests {
    use super::*;
    use crate::CliInput;
    use crate::generation_store::{COMPLETE_GENERATION_POINTER, GenerationPublication};
    use crate::output_schema::SearchHitPayload;
    use crate::stream_protocol::{
        StreamEvent, StreamFrame, StreamTerminalStatus, validate_stream_frame,
    };
    use asupersync::test_utils::run_test_with_cx;
    use std::future::{Future, poll_fn};
    use std::pin::pin;
    use std::task::Poll;

    /// Drive the real daemon command and a client future on the same
    /// test-owned context. No worker is detached, the daemon is cancelled once
    /// the client finishes, and a regression cannot wait indefinitely.
    async fn drive_with_daemon<F>(cx: &Cx, runtime: &FsfsRuntime, root: &Path, client_work: F)
    where
        F: Future<Output = SearchResult<()>>,
    {
        let mut server = Box::pin(runtime.run_complete_generation_daemon(cx, root));
        let mut client_work = Box::pin(client_work);
        let mut deadline = pin!(asupersync::time::sleep(cx.now(), Duration::from_secs(30)));
        let mut server_result = None;
        let mut client_result = None;
        poll_fn(|task| {
            assert!(
                !deadline.as_mut().poll(task).is_ready(),
                "forwarding lifecycle exceeded deadline"
            );
            if server_result.is_none()
                && let Poll::Ready(result) = server.as_mut().poll(task)
            {
                assert!(
                    client_result.is_some(),
                    "daemon stopped before client: {result:?}"
                );
                server_result = Some(result);
            }
            if client_result.is_none()
                && let Poll::Ready(result) = client_work.as_mut().poll(task)
            {
                client_result = Some(result);
                cx.set_cancel_requested(true);
            }
            if client_result.is_some() && server_result.is_some() {
                Poll::Ready(())
            } else {
                Poll::Pending
            }
        })
        .await;
        drop(client_work);
        drop(server);
        cx.set_cancel_requested(false);
        client_result.unwrap().unwrap();
        assert!(matches!(
            server_result.unwrap(),
            Err(SearchError::Cancelled { .. })
        ));
    }

    /// One buffered serve request, as `fsfs serve` clients send it: the hit
    /// count of its last phase and whether the daemon answered from its cache.
    async fn raw_search(cx: &Cx, endpoint: &Path) -> SearchResult<(usize, bool)> {
        let reply = control::exchange(
            cx,
            endpoint,
            b"{\"query\":\"sharedtoken\",\"limit\":10}\n",
            FSFS_DAEMON_RESPONSE_MAX_BYTES,
            Duration::from_secs(10),
        )
        .await?;
        let value: serde_json::Value = serde_json::from_slice(&reply).map_err(codec_error)?;
        assert_eq!(value["ok"], true, "{value}");
        let hits = value["payloads"].as_array().unwrap().last().unwrap()["hits"]
            .as_array()
            .unwrap()
            .len();
        Ok((hits, value["cached"] == true))
    }

    async fn stream_search(
        cx: &Cx,
        client: &FsfsRuntime,
        root: &Path,
    ) -> SearchResult<(usize, bool)> {
        let mut client = client.clone();
        client.cli_input.stream = true;
        client.cli_input.format = OutputFormat::Jsonl;
        let mut output = Vec::new();
        client
            .stream_complete_generation_daemon(cx, root, "sharedtoken", 10, &mut output)
            .await?;
        let frames = std::str::from_utf8(&output)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str::<StreamFrame<SearchHitPayload>>(line).unwrap())
            .collect::<Vec<_>>();
        assert!(matches!(
            frames.first().unwrap().event,
            StreamEvent::Started(_)
        ));
        assert!(
            matches!(frames.last().unwrap().event, StreamEvent::Terminal(ref terminal)
            if terminal.status == StreamTerminalStatus::Completed)
        );
        for (sequence, frame) in frames.iter().enumerate() {
            assert!(validate_stream_frame(frame).valid);
            assert_eq!(frame.seq, u64::try_from(sequence).unwrap());
            assert_eq!(frame.stream_id, frames[0].stream_id);
        }
        let hits = frames
            .iter()
            .filter(|frame| matches!(frame.event, StreamEvent::Result(_)))
            .count();
        let cached = frames.iter().any(|frame| {
            matches!(&frame.event,
            StreamEvent::Progress(progress) if progress.reason_code == "daemon_cache_hit")
        });
        Ok((hits, cached))
    }

    #[test]
    fn warm_expansion_keeps_one_generation_while_sibling_searches_and_publication_progress() {
        use crate::config::DegradationOverrideMode;
        use crate::generation_store::CompleteGenerationStore;
        use crate::query_expansion::{ExpandedQuery, ExpansionResult, ExpansionStrategy};
        use std::collections::BTreeMap;
        use std::sync::atomic::AtomicUsize;

        fn inventory(root: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
            let mut files = BTreeMap::new();
            let mut pending = vec![root.to_owned()];
            while let Some(directory) = pending.pop() {
                for entry in std::fs::read_dir(directory).unwrap() {
                    let path = entry.unwrap().path();
                    if path.is_dir() {
                        pending.push(path);
                    } else {
                        files.insert(
                            path.strip_prefix(root).unwrap().to_owned(),
                            std::fs::read(path).unwrap(),
                        );
                    }
                }
            }
            files
        }

        run_test_with_cx(|cx| async move {
            for streamed in [false, true] {
                let directory = tempfile::tempdir_in("/tmp").unwrap();
                let source = directory.path().join("source");
                let root = directory.path().join("store");
                std::fs::create_dir(&source).unwrap();
                std::fs::write(source.join("alpha.md"), "originaltoken alpha document").unwrap();
                std::fs::write(source.join("beta.md"), "varianttoken beta document").unwrap();
                let mut config = FsfsConfig::default();
                "{index_dir}/catalog.sqlite".clone_into(&mut config.storage.db_path);
                config.indexing.offline = true;
                config.indexing.quality_model.clear();
                config.search.fast_only = true;
                config.search.rerank = false;
                config.pressure.degradation_override = DegradationOverrideMode::ForceLexicalOnly;
                let runtime = FsfsRuntime::new(config.clone()).with_cli_input(CliInput {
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
                let store = CompleteGenerationStore::open(&cx, &root).unwrap();
                let predecessor = store.active(&cx).unwrap().unwrap();
                let pointer = root.join(COMPLETE_GENERATION_POINTER);
                let old_selection = std::fs::read(&pointer).unwrap();
                let queries = vec![
                    ExpandedQuery {
                        text: "originaltoken".to_owned(),
                        strategy: ExpansionStrategy::Original,
                    },
                    ExpandedQuery {
                        text: "varianttoken".to_owned(),
                        strategy: ExpansionStrategy::Keyword,
                    },
                ];
                let mut retained = runtime.open_retained_search(&cx, &root).await.unwrap();
                let expected = retained
                    .runtime
                    .execute_retained_expanded_queries(
                        &cx,
                        &mut retained.resources,
                        "originaltoken",
                        10,
                        &queries,
                    )
                    .await
                    .unwrap();
                assert_eq!(expected.hits.len(), 2);
                std::fs::write(source.join("gamma.md"), "varianttoken gamma successor").unwrap();
                assert!(matches!(
                    runtime
                        .rebuild_retained_generation(&cx, &root)
                        .await
                        .unwrap(),
                    GenerationPublication::Durable(_)
                ));
                let successor = store.active(&cx).unwrap().unwrap();
                let new_selection = std::fs::read(&pointer).unwrap();
                let predecessor_before = inventory(predecessor.path());
                let successor_before = inventory(successor.path());
                // Prepare both sealed generations, then advance selection only
                // inside the actual client-owned expansion future below.
                std::fs::write(&pointer, &old_selection).unwrap();
                let endpoint = runtime.complete_generation_socket_path(&root).unwrap();
                let ordinary = FsfsRuntime::new(config).with_cli_input(CliInput {
                    command: CliCommand::Search,
                    index_dir: Some(root.clone()),
                    daemon: true,
                    format: OutputFormat::Json,
                    ..CliInput::default()
                });
                let mut expanded = ordinary.clone();
                expanded.cli_input.expand = true;
                expanded.cli_input.stream = streamed;
                expanded.cli_input.format = if streamed {
                    OutputFormat::Jsonl
                } else {
                    OutputFormat::Json
                };
                let calls = AtomicUsize::new(0);
                let client_work = async {
                    for _ in 0..1_000 {
                        if endpoint.exists() {
                            break;
                        }
                        asupersync::time::sleep(cx.now(), Duration::from_millis(1)).await;
                    }
                    assert!(endpoint.exists());
                    // Seed the ordinary cache. Expansion must neither replay
                    // this one-query answer nor replace it with its fused one.
                    let original = ordinary
                        .query_complete_generation_daemon(&cx, &root, "originaltoken", 10)
                        .await?;
                    assert_eq!(original.hits.len(), 1);
                    let generated = async {
                        calls.fetch_add(1, Ordering::SeqCst);
                        // The expanded request is admitted and owns its reader.
                        // Await a sibling before returning variants: a daemon
                        // holding its shared session lock across LLM work would
                        // deadlock here instead of serving this ordinary query.
                        let sibling = ordinary
                            .query_complete_generation_daemon(&cx, &root, "originaltoken", 10)
                            .await?;
                        assert_eq!(sibling.hits.len(), 1);
                        std::fs::write(&pointer, &new_selection)?;
                        let sibling = ordinary
                            .query_complete_generation_daemon(&cx, &root, "varianttoken", 10)
                            .await?;
                        assert_eq!(
                            sibling.hits.len(),
                            2,
                            "new requests observe the successor during expansion"
                        );
                        Ok(ExpansionResult {
                            queries: queries.clone(),
                            backend_used: None,
                            elapsed_ms: 0,
                        })
                    };
                    let hits = if streamed {
                        let mut output = Vec::new();
                        Box::pin(
                            expanded.stream_complete_generation_daemon_with_query_expansion(
                                &cx,
                                &root,
                                "originaltoken",
                                10,
                                &mut output,
                                generated,
                            ),
                        )
                        .await?;
                        let frames = output
                            .split(|&byte| byte == b'\n')
                            .filter(|line| !line.is_empty())
                            .map(|line| {
                                serde_json::from_slice::<StreamFrame<SearchHitPayload>>(line)
                                    .unwrap()
                            })
                            .collect::<Vec<_>>();
                        let expanded_at = frames.iter().position(|frame| matches!(&frame.event,
                            StreamEvent::Progress(progress) if progress.reason_code == "query.stream.expanded_ready"
                        )).unwrap();
                        assert_eq!(frames.iter().filter(|frame| matches!(&frame.event,
                            StreamEvent::Progress(progress) if progress.reason_code == "query.stream.initial_ready"
                        )).count(), 1);
                        assert!(!frames.iter().any(|frame| matches!(&frame.event,
                            StreamEvent::Progress(progress) if progress.reason_code == "daemon_cache_hit"
                        )));
                        for (sequence, frame) in frames.iter().enumerate() {
                            assert!(validate_stream_frame(frame).valid);
                            assert_eq!(frame.seq, u64::try_from(sequence).unwrap());
                        }
                        assert!(
                            matches!(&frames.last().unwrap().event, StreamEvent::Terminal(terminal) if terminal.status == StreamTerminalStatus::Completed)
                        );
                        frames[expanded_at..]
                            .iter()
                            .filter_map(|frame| match &frame.event {
                                StreamEvent::Result(result) => Some(result.item.clone()),
                                _ => None,
                            })
                            .collect::<Vec<_>>()
                    } else {
                        Box::pin(
                            expanded.query_complete_generation_daemon_with_query_expansion(
                                &cx,
                                &root,
                                "originaltoken",
                                10,
                                generated,
                            ),
                        )
                        .await?
                        .hits
                    };
                    assert_eq!(
                        hits, expected.hits,
                        "every expansion variant stays on the admitted generation"
                    );
                    assert_eq!(calls.load(Ordering::SeqCst), 1);
                    let original = ordinary
                        .query_complete_generation_daemon(&cx, &root, "originaltoken", 10)
                        .await?;
                    assert_eq!(
                        original.hits.len(),
                        1,
                        "fused expansion must not fill the ordinary cache key"
                    );
                    assert_eq!(store.active(&cx)?, Some(successor.clone()));
                    assert_eq!(inventory(predecessor.path()), predecessor_before);
                    assert_eq!(inventory(successor.path()), successor_before);
                    Ok::<(), SearchError>(())
                };
                Box::pin(drive_with_daemon(&cx, &runtime, &root, client_work)).await;
                assert!(!endpoint.exists());
            }
        });
    }

    #[test]
    fn forwarded_searches_fill_the_serve_cache_and_replace_it_with_the_generation() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir_in("/tmp").unwrap();
            let source = directory.path().join("source");
            let root = directory.path().join("store");
            std::fs::create_dir(&source).unwrap();
            std::fs::write(source.join("alpha.md"), "sharedtoken alpha document").unwrap();
            let mut config = FsfsConfig::default();
            "{index_dir}/catalog.sqlite".clone_into(&mut config.storage.db_path);
            config.indexing.offline = true;
            config.indexing.quality_model.clear();
            config.search.fast_only = true;
            config.search.rerank = false;
            let runtime = FsfsRuntime::new(config.clone()).with_cli_input(CliInput {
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
            let endpoint = runtime.complete_generation_socket_path(&root).unwrap();
            let client = FsfsRuntime::new(config).with_cli_input(CliInput {
                command: CliCommand::Search,
                index_dir: Some(root.clone()),
                daemon: true,
                format: OutputFormat::Json,
                ..CliInput::default()
            });
            let caching = std::env::var_os("FSFS_DISABLE_QUERY_CACHE").is_none();
            let client_work = async {
                for _ in 0..1_000 {
                    if endpoint.exists() {
                        break;
                    }
                    asupersync::time::sleep(cx.now(), Duration::from_millis(1)).await;
                }
                assert!(endpoint.exists(), "daemon did not become ready");
                let forwarded = client
                    .query_complete_generation_daemon(&cx, &root, "sharedtoken", 10)
                    .await?;
                assert_eq!(forwarded.hits.len(), 1);
                assert_eq!(
                    raw_search(&cx, &endpoint).await?,
                    (1, caching),
                    "the first forwarded search must populate the ordinary serve cache"
                );
                assert_eq!(raw_search(&cx, &endpoint).await?, (1, caching));
                assert_eq!(stream_search(&cx, &client, &root).await?, (1, caching));

                std::fs::write(source.join("beta.md"), "sharedtoken beta document")?;
                assert!(matches!(
                    runtime.rebuild_retained_generation(&cx, &root).await?,
                    GenerationPublication::Durable(_)
                ));
                // The forwarded search moves the session to the new generation,
                // so the buffered lane's own refresh then reports no change.
                let forwarded = client
                    .query_complete_generation_daemon(&cx, &root, "sharedtoken", 10)
                    .await?;
                assert_eq!(forwarded.hits.len(), 2);
                assert_eq!(
                    raw_search(&cx, &endpoint).await?,
                    (2, caching),
                    "a forwarded publication refresh must replace cached old results with the new generation's results"
                );
                assert_eq!(raw_search(&cx, &endpoint).await?, (2, caching));

                // A cold progressive query also fills the same cache, without
                // losing its Started/Initial/Terminal framing or generation.
                std::fs::write(source.join("gamma.md"), "sharedtoken gamma document")?;
                assert!(matches!(
                    runtime.rebuild_retained_generation(&cx, &root).await?,
                    GenerationPublication::Durable(_)
                ));
                assert_eq!(stream_search(&cx, &client, &root).await?, (3, false));
                assert_eq!(stream_search(&cx, &client, &root).await?, (3, caching));
                assert_eq!(raw_search(&cx, &endpoint).await?, (3, caching));
                let forwarded = client
                    .query_complete_generation_daemon(&cx, &root, "sharedtoken", 10)
                    .await?;
                assert_eq!(forwarded.hits.len(), 3);
                assert_eq!(raw_search(&cx, &endpoint).await?, (3, caching));

                // The raw lane can be first to observe a later publication too.
                std::fs::write(source.join("delta.md"), "sharedtoken delta document")?;
                assert!(matches!(
                    runtime.rebuild_retained_generation(&cx, &root).await?,
                    GenerationPublication::Durable(_)
                ));
                assert_eq!(raw_search(&cx, &endpoint).await?, (4, false));
                assert_eq!(stream_search(&cx, &client, &root).await?, (4, caching));
                Ok::<(), SearchError>(())
            };
            Box::pin(drive_with_daemon(&cx, &runtime, &root, client_work)).await;
            assert!(!endpoint.exists(), "server must release its owned endpoint");
        });
    }

    #[test]
    fn forwarded_searches_answer_from_the_serve_cache_unless_explained() {
        const CACHED_SNIPPET: &str = "snippet saved in the serve cache";
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let source = directory.path().join("source");
            let root = directory.path().join("store");
            std::fs::create_dir(&source).unwrap();
            std::fs::write(source.join("alpha.md"), "sharedtoken alpha document").unwrap();
            let mut config = FsfsConfig::default();
            "{index_dir}/catalog.sqlite".clone_into(&mut config.storage.db_path);
            config.indexing.offline = true;
            config.indexing.quality_model.clear();
            config.search.fast_only = true;
            config.search.rerank = false;
            let runtime = FsfsRuntime::new(config)
                .with_daemon_coalescers()
                .with_cli_input(CliInput {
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
            let mut session = runtime.open_live_retained_search(&cx, &root).await.unwrap();
            let mut client = runtime.clone();
            client.config.search.quality_timeout_ms += 1;
            let request = make_request(&client, &root, "sharedtoken", 10).unwrap();
            let mut cache = HashMap::new();
            let first = Box::pin(execute(
                &cx,
                &runtime,
                &mut session,
                &request,
                Some(&mut cache),
            ))
            .await
            .unwrap();
            assert_eq!(first.hits.len(), 1);
            assert_ne!(first.hits[0].snippet.as_deref(), Some(CACHED_SNIPPET));
            assert_eq!(cache.len(), 1, "a completed search is kept");
            // Only replay can return this snippet. Keep the original count and rank.
            cache.values_mut().next().unwrap()[0].hits[0].snippet = Some(CACHED_SNIPPET.to_owned());
            let cached = Box::pin(execute(
                &cx,
                &runtime,
                &mut session,
                &request,
                Some(&mut cache),
            ))
            .await
            .unwrap();
            assert_eq!(cached.hits.len(), 1);
            assert_eq!(
                cached.hits[0].snippet.as_deref(),
                Some(CACHED_SNIPPET),
                "the identical search answers from the cache"
            );

            let mut explaining = client.clone();
            explaining.config.search.explain = true;
            let explained = make_request(&explaining, &root, "sharedtoken", 10).unwrap();
            let fresh = Box::pin(execute(
                &cx,
                &runtime,
                &mut session,
                &explained,
                Some(&mut cache),
            ))
            .await
            .unwrap();
            assert_eq!(fresh.hits, first.hits, "an explained search always runs");
            let uncached = Box::pin(execute(&cx, &runtime, &mut session, &request, None))
                .await
                .unwrap();
            assert_eq!(uncached.hits, first.hits, "a disabled cache is not read");

            let (key, payloads) = cache
                .iter()
                .next()
                .map(|(key, payloads)| (key.clone(), payloads.clone()))
                .unwrap();
            let mut unrelated = key.clone();
            unrelated.quality_timeout_ms = runtime.config.search.quality_timeout_ms;
            let mut large = first;
            large.hits[0].snippet = Some("unrelated ".repeat(32 << 10));
            cache.insert(unrelated, vec![large]);
            let shared = std::sync::Arc::new(asupersync::sync::Mutex::new((session, cache)));
            let wire_requests = |request: &ForwardedSearch| {
                [
                    serde_json::to_vec(request).unwrap(),
                    serde_json::to_vec(&serde_json::json!({
                        "fsfs_complete_cli_stream": VERSION,
                        "request": request,
                    }))
                    .unwrap(),
                ]
            };
            for bytes in wire_requests(&request) {
                // Forwarded fast-only admission is distinct from the common
                // executor's Full mode plus fast_only policy. Projecting the
                // admission mode or daemon's original policy misses this key.
                let request =
                    runtime.snapshot_complete_daemon_request(&cx, &shared, &bytes, false, true);
                let ((_, snapshot), _) = Box::pin(request).await.unwrap();
                assert_eq!(snapshot, HashMap::from([(key.clone(), payloads.clone())]));
                let request =
                    runtime.snapshot_complete_daemon_request(&cx, &shared, &bytes, false, false);
                let ((_, disabled), _) = Box::pin(request).await.unwrap();
                assert!(disabled.is_empty());
            }
            let mut expanding = client.clone();
            expanding.cli_input.expand = true;
            let expanded = make_request(&expanding, &root, "sharedtoken", 10).unwrap();
            for request in [&explained, &expanded] {
                for bytes in wire_requests(request) {
                    let request =
                        runtime.snapshot_complete_daemon_request(&cx, &shared, &bytes, false, true);
                    let ((_, snapshot), _) = Box::pin(request).await.unwrap();
                    assert!(
                        snapshot.is_empty(),
                        "this route never uses the answer cache"
                    );
                }
            }
            assert_eq!(shared.try_lock_owned().unwrap().1.len(), 2);
        });
    }

    #[test]
    fn cli_forwarding_follows_publication_isolates_filters_and_recovers_after_refusal() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir_in("/tmp").unwrap();
            let source = directory.path().join("source");
            let root = directory.path().join("store");
            std::fs::create_dir(&source).unwrap();
            std::fs::write(source.join("alpha.md"), "sharedtoken alpha document").unwrap();
            std::fs::write(source.join("beta.rs"), "// sharedtoken beta document").unwrap();
            let mut config = FsfsConfig::default();
            "{index_dir}/catalog.sqlite".clone_into(&mut config.storage.db_path);
            config.indexing.offline = true;
            config.indexing.quality_model.clear();
            config.search.fast_only = true;
            config.search.rerank = false;
            let runtime = FsfsRuntime::new(config.clone()).with_cli_input(CliInput {
                command: CliCommand::Daemon,
                target_path: Some(source.clone()),
                index_dir: Some(root.clone()),
                filter: Some("type:md".to_owned()),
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
            let endpoint = runtime.complete_generation_socket_path(&root).unwrap();
            let mut client = FsfsRuntime::new(config).with_cli_input(CliInput {
                command: CliCommand::Search,
                query: Some("sharedtoken".to_owned()),
                index_dir: Some(root.clone()),
                daemon: true,
                format: OutputFormat::Json,
                ..CliInput::default()
            });
            let pointer = root.join(COMPLETE_GENERATION_POINTER);
            let client_work = async {
                for _ in 0..1_000 {
                    if endpoint.exists() {
                        break;
                    }
                    asupersync::time::sleep(cx.now(), Duration::from_millis(1)).await;
                }
                assert!(endpoint.exists(), "daemon did not become ready");
                // A plain raw request warms the shared cache without saving a
                // CLI explanation session. A cached forwarded result must save
                // that context, while --explain still computes its own detail.
                assert_eq!(raw_search(&cx, &endpoint).await?, (2, false));
                assert!(FsfsRuntime::load_complete_explain_session_at_root(&root)?.is_none());
                let cached = client
                    .query_complete_generation_daemon(&cx, &root, "sharedtoken", 10)
                    .await?;
                let context = FsfsRuntime::load_complete_explain_session_at_root(&root)?.unwrap();
                assert_eq!(context.query, cached.query);
                assert_eq!(context.hits.len(), 2);
                assert!(context.complete_generation.is_some());
                // Exercise the actual CLI dispatch and formatter, not just a
                // JSON fixture or direct invocation of the server search helper.
                // Explanation is per request: this daemon started without it.
                client.config.search.explain = true;
                let mut output = Vec::new();
                Box::pin(client.run_complete_generation_search_with_writer(
                    &cx,
                    &root,
                    &mut output,
                ))
                .await?;
                let envelope: OutputEnvelope<SearchPayload> =
                    serde_json::from_slice(&output).unwrap();
                assert!(envelope.ok);
                let forwarded = envelope.data.unwrap();
                assert_eq!(
                    forwarded.hits.len(),
                    2,
                    "startup filter leaked into request"
                );
                assert_eq!(forwarded.explanations.len(), forwarded.hits.len());
                let mut direct = client.clone();
                direct.cli_input.daemon = false;
                let mut output = Vec::new();
                Box::pin(direct.run_complete_generation_search_with_writer(
                    &cx,
                    &root,
                    &mut output,
                ))
                .await?;
                let direct: OutputEnvelope<SearchPayload> =
                    serde_json::from_slice(&output).unwrap();
                let direct = direct.data.unwrap();
                assert_eq!(forwarded.explanations, direct.explanations);
                assert_eq!(forwarded.explanation_warnings, direct.explanation_warnings);
                client.config.search.explain = false;
                let ordinary = client
                    .query_complete_generation_daemon(&cx, &root, "sharedtoken", 10)
                    .await?;
                assert!(
                    ordinary.explanations.is_empty(),
                    "previous request's explanations leaked"
                );
                assert!(ordinary.explanation_warnings.is_empty());
                client.cli_input.filter = Some("type:rs".to_owned());
                let filtered = client
                    .query_complete_generation_daemon(&cx, &root, "sharedtoken", 10)
                    .await?;
                assert_eq!(filtered.hits.len(), 1);
                assert!(filtered.hits[0].path.ends_with("beta.rs"));
                client.cli_input.filter = None;
                assert_eq!(
                    client
                        .query_complete_generation_daemon(&cx, &root, "sharedtoken", 10)
                        .await?
                        .hits
                        .len(),
                    2
                );
                let limited = client
                    .query_complete_generation_daemon(&cx, &root, "sharedtoken", 1)
                    .await?;
                assert_eq!(limited.hits.len(), 1);
                let context = FsfsRuntime::load_complete_explain_session_at_root(&root)?.unwrap();
                assert_eq!(context.query, limited.query);
                assert_eq!(context.hits.len(), 1);
                assert_eq!(context.hits[0].path, limited.hits[0].path);
                assert!(context.complete_generation.is_some());
                let mut explain = client.clone();
                explain.cli_input.command = CliCommand::Explain;
                explain.cli_input.result_id = Some("R0".to_owned());
                let mut explanation = Vec::new();
                explain
                    .run_complete_generation_explain_with_writer(&cx, &root, &mut explanation)
                    .await?;
                let explanation: serde_json::Value = serde_json::from_slice(&explanation).unwrap();
                assert_eq!(
                    explanation["data"]["ranking"]["doc_id"],
                    limited.hits[0].path
                );

                // Search knobs travel per request; the rest of the
                // configuration must still match.
                let mut different = runtime.config().clone();
                different.indexing.embedding_batch_size = 32;
                let mismatched =
                    FsfsRuntime::new(different).with_cli_input(client.cli_input.clone());
                let failure = mismatched
                    .query_complete_generation_daemon(&cx, &root, "sharedtoken", 10)
                    .await
                    .unwrap_err();
                assert!(failure.to_string().contains("configurations differ"));

                std::fs::write(source.join("gamma.md"), "sharedtoken gamma document")?;
                assert!(matches!(
                    runtime.rebuild_retained_generation(&cx, &root).await?,
                    GenerationPublication::Durable(_)
                ));
                assert_eq!(
                    client
                        .query_complete_generation_daemon(&cx, &root, "sharedtoken", 10)
                        .await?
                        .hits
                        .len(),
                    3
                );
                let selected = std::fs::read(&pointer)?;
                std::fs::write(&pointer, "corrupt selected generation")?;
                let failed = client
                    .query_complete_generation_daemon(&cx, &root, "sharedtoken", 10)
                    .await;
                assert!(
                    failed.is_err(),
                    "corruption must not yield a cached or locally rebuilt result"
                );
                assert_eq!(
                    std::fs::read_to_string(&pointer)?,
                    "corrupt selected generation"
                );
                std::fs::write(&pointer, selected)?;
                assert_eq!(
                    client
                        .query_complete_generation_daemon(&cx, &root, "sharedtoken", 10)
                        .await?
                        .hits
                        .len(),
                    3
                );
                Ok::<(), SearchError>(())
            };
            Box::pin(drive_with_daemon(&cx, &runtime, &root, client_work)).await;
            assert!(!endpoint.exists(), "server must release its owned endpoint");
            assert!(
                crate::generation_store::CompleteGenerationStore::open(&cx, &root)
                    .unwrap()
                    .active(&cx)
                    .unwrap()
                    .is_some()
            );
        });
    }
}

#[cfg(test)]
mod buffered_transport_tests {
    use super::*;
    use asupersync::test_utils::run_test_with_cx;
    use std::io::{ErrorKind, Read};
    use std::net::Shutdown;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize};
    use std::task::{Context, Poll, Waker};

    struct Released(Arc<AtomicBool>);

    impl Drop for Released {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }

    fn request() -> ForwardedSearch {
        ForwardedSearch {
            fsfs_complete_cli: VERSION,
            request_id: "buffered-transport-test".to_owned(),
            search: SearchRequest {
                query: "transport query".to_owned(),
                limit: 3,
                quality_only: false,
                filter: Some("ext:rs".to_owned()),
                visibility_scope: false,
                explain: false,
                expand: false,
                store_root: PathBuf::from("/transport-fixture"),
                configuration: serde_json::Value::Null,
                policy: SearchPolicy::of(&FsfsConfig::default()),
            },
        }
    }

    fn payload(query: String) -> SearchPayload {
        SearchPayload::new(
            query,
            crate::output_schema::SearchOutputPhase::Initial,
            0,
            Vec::new(),
        )
    }

    #[test]
    fn buffered_terminal_recovery_uses_request_policy_and_survives_forwarding() {
        use frankensearch_core::recovery_plan::{
            InteractionPolicy, NetworkPolicy, RecoveryPolicy, RecoveryRequest, RequestMode,
            SemanticReadiness, TrustedRecoveryContext, plan,
        };
        use frankensearch_core::types::RetrievalTopology;

        run_test_with_cx(|cx| async move {
            let mut config = FsfsConfig::default();
            config.search.fast_only = true;
            config.indexing.offline = true;
            let runtime = FsfsRuntime::new(config);
            let mut request = request();
            request.search.quality_only = true;
            request.search.policy.fast_only = false;
            let failure = || SearchError::ModelNotFound {
                name: "quality-producer".to_owned(),
            };
            let mut expected = output_error_from(&failure());
            let state = SemanticReadiness::ReadinessUnproven;
            let policy = RecoveryPolicy {
                interaction: InteractionPolicy::NonInteractive,
                network: NetworkPolicy::Offline,
                acquisition_authorization: None,
            };
            expected.recovery_plan = Some(
                serde_json::to_value(
                    plan(TrustedRecoveryContext::new(
                        &state,
                        RecoveryRequest {
                            mode: RequestMode::ExplicitSemantic,
                            requested_topology: RetrievalTopology::QualityOnly,
                        },
                        &policy,
                        None,
                        0,
                    ))
                    .unwrap(),
                )
                .unwrap(),
            );
            for (admission_refused, streamed) in [(false, false), (true, false), (true, true)] {
                let bytes = if streamed {
                    serde_json::to_vec(&serde_json::json!({
                        "fsfs_complete_cli_stream": VERSION,
                        "request": &request,
                    }))
                    .unwrap()
                } else {
                    serde_json::to_vec(&request).unwrap()
                };
                let (mut client, mut server) = UnixStream::pair().unwrap();
                if admission_refused {
                    refuse_admission(
                        &cx,
                        &runtime,
                        &mut server,
                        &bytes,
                        Duration::from_secs(1),
                        failure(),
                    )
                    .await
                    .unwrap();
                } else {
                    serve_buffered_with_recovery(
                        &cx,
                        &mut server,
                        &bytes,
                        Duration::from_secs(1),
                        Some(&runtime),
                        |_, _| async { Err(failure()) },
                    )
                    .await
                    .unwrap();
                }
                drop(server);
                let mut reply = Vec::new();
                client.read_to_end(&mut reply).unwrap();
                assert_eq!(reply.split(|&byte| byte == b'\n').count(), 2);
                let error = decode_reply(&reply, &request).unwrap_err();
                assert_eq!(FsfsRuntime::forwarded_search_error(&error), Some(&expected));
            }
            let plan = expected.recovery_plan.unwrap().to_string();
            assert!(!plan.contains(&request.search.query));
            assert!(!plan.contains("/transport-fixture"));
        });
    }

    #[test]
    fn closed_buffered_peer_starts_no_executor_or_response_work() {
        run_test_with_cx(|cx| async move {
            let (client, mut server) = UnixStream::pair().unwrap();
            let bytes = serde_json::to_vec(&request()).unwrap();
            let calls = AtomicUsize::new(0);
            drop(client);
            let result = serve_buffered(
                &cx,
                &mut server,
                &bytes,
                Duration::from_secs(1),
                |request, _| {
                    // This is outside the returned future: even closure setup must
                    // be behind peer admission, not just model polling.
                    calls.fetch_add(1, Ordering::SeqCst);
                    async move { Ok(payload(request.search.query)) }
                },
            )
            .await;
            assert!(matches!(result, Err(SearchError::Io(error))
                if error.kind() == ErrorKind::BrokenPipe));
            assert_eq!(calls.load(Ordering::SeqCst), 0);
            retained_search_checkpoint(&cx).unwrap();
        });
    }

    #[test]
    fn buffered_disconnect_drops_pending_execution_before_any_new_model_wakeup() {
        run_test_with_cx(|cx| async move {
            let (mut client, mut server) = UnixStream::pair().unwrap();
            client.set_nonblocking(true).unwrap();
            let bytes = serde_json::to_vec(&request()).unwrap();
            let released = Arc::new(AtomicBool::new(false));
            let owned = Released(Arc::clone(&released));
            let mut future = Box::pin(serve_buffered(
                &cx,
                &mut server,
                &bytes,
                Duration::from_secs(1),
                |_, _| async move {
                    let _owned = owned;
                    std::future::pending().await
                },
            ));
            let mut task = Context::from_waker(Waker::noop());
            assert!(future.as_mut().poll(&mut task).is_pending());
            // No Started frame, ready probe, progress record or partial reply.
            assert_eq!(
                client.read(&mut [0; 1]).unwrap_err().kind(),
                ErrorKind::WouldBlock
            );
            drop(client);
            assert!(matches!(future.as_mut().poll(&mut task),
                Poll::Ready(Err(SearchError::Io(error))) if error.kind() == ErrorKind::BrokenPipe));
            assert!(released.load(Ordering::SeqCst));
            drop(future);
            retained_search_checkpoint(&cx).unwrap();

            let (mut client, mut server) = UnixStream::pair().unwrap();
            let request = request();
            let expected = payload(request.search.query.clone());
            let bytes = serde_json::to_vec(&request).unwrap();
            assert_eq!(
                serve_buffered(
                    &cx,
                    &mut server,
                    &bytes,
                    Duration::from_secs(1),
                    |request, _| async move { Ok(payload(request.search.query)) },
                )
                .await
                .unwrap(),
                PeerOutcome::Search
            );
            drop(server);
            let mut reply = Vec::new();
            client.read_to_end(&mut reply).unwrap();
            assert_eq!(decode_reply(&reply, &request).unwrap(), expected);
        });
    }

    #[test]
    fn buffered_half_closed_client_gets_one_unchanged_correlated_reply() {
        run_test_with_cx(|cx| async move {
            for fail in [false, true] {
                let (mut client, mut server) = UnixStream::pair().unwrap();
                client.shutdown(Shutdown::Write).unwrap();
                let request = request();
                let bytes = serde_json::to_vec(&request).unwrap();
                let expected = payload(request.search.query.clone());
                serve_buffered(
                    &cx,
                    &mut server,
                    &bytes,
                    Duration::from_secs(1),
                    |request, _| async move {
                        assert_eq!(request.search.filter.as_deref(), Some("ext:rs"));
                        assert_eq!(request.search.limit, 3);
                        if fail {
                            Err(complete_cli_error("fixture", "original executor refusal"))
                        } else {
                            Ok(payload(request.search.query))
                        }
                    },
                )
                .await
                .unwrap();
                drop(server);
                let mut reply = Vec::new();
                client.read_to_end(&mut reply).unwrap();
                assert_eq!(reply.split(|&byte| byte == b'\n').count(), 2);
                let encoded: serde_json::Value = serde_json::from_slice(&reply).unwrap();
                assert!(encoded.get("event").is_none());
                assert_eq!(encoded["request_id"], request.request_id);
                assert_eq!(encoded["query"], request.search.query);
                if fail {
                    let error = decode_reply(&reply, &request).unwrap_err();
                    let original = FsfsRuntime::forwarded_search_error(&error).unwrap();
                    assert_eq!(
                        original.field.as_deref(),
                        Some("complete_generation.fixture")
                    );
                    assert!(original.message.contains("original executor refusal"));
                } else {
                    assert_eq!(decode_reply(&reply, &request).unwrap(), expected);
                }
            }
        });
    }

    #[test]
    fn failed_internal_handshake_is_never_followed_by_a_buffered_envelope() {
        run_test_with_cx(|cx| async move {
            for complete_ready in [false, true] {
                let (mut client, mut server) = UnixStream::pair().unwrap();
                let mut request = request();
                request.search.expand = true;
                let bytes = serde_json::to_vec(&request).unwrap();
                let result = serve_buffered(
                    &cx,
                    &mut server,
                    &bytes,
                    Duration::from_secs(1),
                    |request, mut output| async move {
                        if complete_ready {
                            let mut ready = serde_json::to_vec(&serde_json::json!({
                                "fsfs_complete_cli_expansion": VERSION,
                                "request_id": request.request_id,
                                "query": request.search.query,
                            }))
                            .unwrap();
                            ready.push(b'\n');
                            output.write_all(&ready)?;
                            output.flush()?;
                            // An oversized next record is a sticky writer
                            // failure, even if earlier Ready reached the peer.
                            output.write_all(&vec![b'x'; FSFS_DAEMON_RESPONSE_MAX_BYTES + 1])?;
                        } else {
                            output.write_all(b"{partial readiness")?;
                            output.flush()?;
                        }
                        Ok(payload(request.search.query))
                    },
                )
                .await;
                assert!(result.is_err());
                drop(server);
                let mut delivered = Vec::new();
                client.read_to_end(&mut delivered).unwrap();
                if complete_ready {
                    expansion::validate_ready(&delivered, &request).unwrap();
                    assert_eq!(delivered.split(|&byte| byte == b'\n').count(), 2);
                } else {
                    assert!(delivered.is_empty());
                }
                retained_search_checkpoint(&cx).unwrap();
            }
        });
    }

    #[test]
    fn buffered_future_drop_releases_work_without_cancelling_the_daemon() {
        run_test_with_cx(|cx| async move {
            for polled in [false, true] {
                let (mut client, mut server) = UnixStream::pair().unwrap();
                client.set_nonblocking(true).unwrap();
                let bytes = serde_json::to_vec(&request()).unwrap();
                let calls = AtomicUsize::new(0);
                let released = Arc::new(AtomicBool::new(false));
                let owned = Released(Arc::clone(&released));
                let mut future = Box::pin(serve_buffered(
                    &cx,
                    &mut server,
                    &bytes,
                    Duration::from_secs(1),
                    |_, _| async {
                        let _owned = owned;
                        calls.fetch_add(1, Ordering::SeqCst);
                        std::future::pending().await
                    },
                ));
                if polled {
                    assert!(
                        future
                            .as_mut()
                            .poll(&mut Context::from_waker(Waker::noop()))
                            .is_pending()
                    );
                }
                drop(future);
                assert_eq!(calls.load(Ordering::SeqCst), usize::from(polled));
                assert!(released.load(Ordering::SeqCst));
                assert_eq!(
                    client.read(&mut [0; 1]).unwrap_err().kind(),
                    ErrorKind::WouldBlock
                );
                retained_search_checkpoint(&cx).unwrap();
            }
        });
    }

    #[test]
    fn buffered_cancellation_cannot_become_a_success_or_error_envelope() {
        run_test_with_cx(|cx| async move {
            let runtime = FsfsRuntime::new(FsfsConfig::default());
            for fail in [false, true] {
                let (mut client, mut server) = UnixStream::pair().unwrap();
                client.set_nonblocking(true).unwrap();
                let bytes = serde_json::to_vec(&request()).unwrap();
                let result = serve_buffered_with_recovery(
                    &cx,
                    &mut server,
                    &bytes,
                    Duration::from_secs(1),
                    Some(&runtime),
                    |request, _| async {
                        cx.set_cancel_requested(true);
                        if fail {
                            Err(complete_cli_error("fixture", "original refusal"))
                        } else {
                            Ok(payload(request.search.query))
                        }
                    },
                )
                .await;
                cx.set_cancel_requested(false);
                assert!(matches!(result, Err(SearchError::Cancelled { .. })));
                assert_eq!(
                    client.read(&mut [0; 1]).unwrap_err().kind(),
                    ErrorKind::WouldBlock
                );
            }
        });
    }
}
