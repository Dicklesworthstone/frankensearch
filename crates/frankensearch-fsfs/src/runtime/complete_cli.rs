//! Complete-generation command routing. A selected store must never fall back
//! to the legacy mutable layout, including when its selection is corrupt.

use std::fs;
use std::future::Future;
use std::io::{ErrorKind, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use asupersync::Cx;
use frankensearch_core::{GenerationRootSecurityProfileV1, SearchError, SearchResult};

use super::{
    FSFS_CHECKPOINT_FILE, FSFS_SEARCH_UNBOUNDED_LIMIT_SENTINEL, FSFS_SENTINEL_FILE,
    FSFS_TUI_INTERACTIVE_RESULT_LIMIT, FsfsIndexPayload, FsfsRuntime, FtuiSession, InterfaceMode,
    RetainedSearchReader, SearchDashboardSession, SearchDashboardState, SearchExecutionFlags,
    SearchStreamResources, canonical_store_root, iso_timestamp_now, pressure_timestamp_ms,
    retained_search_checkpoint, store_overlaps_source, validate_retained_catalog_path,
};
#[cfg(unix)]
use super::{FSFS_DAEMON_REQUEST_MAX_BYTES, SearchServeFrameBuffer};
use crate::adapters::format_emitter::{emit_envelope, meta_for_format};
use crate::generation_store::{
    COMPLETE_GENERATION_MANIFEST, COMPLETE_GENERATION_POINTER, CompleteGenerationStore,
    GenerationPublication, GenerationRetention, PublishedGeneration, RETAINED_PREDECESSORS,
    RetentionPlan, RetentionReport,
};
use crate::output_schema::{OutputEnvelope, error_code_for};
use crate::{CliCommand, OutputFormat, ShutdownCoordinator};

#[path = "search_recovery.rs"]
mod search_recovery;

/// Keep the admitted bundle alive until every diagnostic read and output has
/// completed. A copied index path alone does not retain its reader pin. Drop
/// the runtime before the generation, matching the search reader's ownership.
struct CompleteGenerationDiagnosticReader {
    runtime: FsfsRuntime,
    generation: Option<PublishedGeneration>,
}

/// The build summary a legacy `fsfs index` reports (semantic counts, index
/// size, embedding outcomes) and the command's wall time, for an `index`
/// receipt.
pub(super) struct IndexBuildReport {
    summary: FsfsIndexPayload,
    elapsed_ms: u64,
}

/// What retention did after one publication, as its receipt reports it.
#[derive(Debug)]
pub(super) enum RetentionOutcome {
    Collected(RetentionReport),
    Reported(RetentionPlan),
    Off,
    Failed {
        mode: GenerationRetention,
        error: String,
    },
}

impl RetentionOutcome {
    fn summary(&self) -> String {
        let megabytes = |bytes: u64| bytes as f64 / 1_000_000.0;
        match self {
            Self::Collected(report) => {
                use std::fmt::Write as _;
                let mut text = format!("kept up to {RETAINED_PREDECESSORS} predecessor(s)");
                if !report.removed.is_empty() {
                    let _ = write!(
                        text,
                        ", removed {} older generation(s), {:.1} MB",
                        report.removed.len(),
                        megabytes(report.reclaimed_bytes)
                    );
                }
                if !report.pinned.is_empty() {
                    let _ = write!(text, ", {} kept for live readers", report.pinned.len());
                }
                text
            }
            Self::Reported(plan) => format!(
                "retention report: {} older generation(s), {:.1} MB reclaimable",
                plan.reclaimable.len(),
                megabytes(
                    plan.reclaimable
                        .iter()
                        .map(|generation| generation.bytes)
                        .sum()
                )
            ),
            Self::Off => "predecessors retained".to_owned(),
            Self::Failed { mode, error } => {
                if *mode == GenerationRetention::Collect {
                    format!("retention failed; collection may be partially applied: {error}")
                } else {
                    format!("retention failed; no generations removed: {error}")
                }
            }
        }
    }

    fn to_json(&self) -> serde_json::Value {
        match self {
            Self::Collected(report) => serde_json::json!({
                "mode": GenerationRetention::Collect.as_str(),
                "kept_predecessors": RETAINED_PREDECESSORS,
                "removed": report.removed,
                "reclaimed_bytes": report.reclaimed_bytes,
                "pinned": report.pinned,
            }),
            Self::Reported(plan) => serde_json::json!({
                "mode": GenerationRetention::Report.as_str(),
                "kept_predecessors": RETAINED_PREDECESSORS,
                "retained": plan.retained,
                "reclaimable": plan.reclaimable.iter().map(|generation| serde_json::json!({
                    "generation_id": generation.id,
                    "bytes": generation.bytes,
                    "sealed": generation.sealed,
                })).collect::<Vec<_>>(),
                "reclaimable_bytes": plan.reclaimable.iter().map(|generation| generation.bytes).sum::<u64>(),
            }),
            Self::Off => serde_json::json!({ "mode": GenerationRetention::Off.as_str() }),
            Self::Failed { mode, error } => serde_json::json!({
                "mode": mode.as_str(),
                "error": error,
                "partial_collection_possible": *mode == GenerationRetention::Collect,
            }),
        }
    }
}

pub(super) fn require_durable_publication(
    publication: GenerationPublication,
) -> SearchResult<crate::generation_store::PublishedGeneration> {
    match publication {
        GenerationPublication::Durable(generation) => Ok(generation),
        GenerationPublication::VisibleButDurabilityUncertain { generation, source } => {
            // The rename is already visible. Never describe this as an aborted
            // rebuild or restore the predecessor after a directory-sync failure.
            Err(SearchError::SubsystemError {
                subsystem: "fsfs.complete_generation.durability",
                source: Box::new(std::io::Error::other(format!(
                    "generation {} is already visible at {}, but directory synchronization failed: {source}",
                    generation.id(),
                    generation.path().display(),
                ))),
            })
        }
    }
}

impl FsfsRuntime {
    /// Run a command with complete-generation publication and reader admission.
    ///
    /// `initialize_store` explicitly opts a new or legacy index root into this
    /// layout; without it, a build into a root with no index starts here when
    /// the runtime's new-root default is on. Once a root has a selection or
    /// staging tree, commands recognize it without either. Rebuilds retain the predecessor until publication;
    /// searches pin one admitted bundle and do not write caches into it.
    ///
    /// Legacy roots retain their ordinary dispatch. Unsupported complete-store
    /// commands are refused instead of treating the store as a mutable index.
    ///
    /// # Errors
    /// Returns command, selection, indexing, search, output or cancellation errors.
    #[allow(clippy::future_not_send, clippy::too_many_lines)]
    pub async fn run_mode_with_complete_generations(
        &self,
        cx: &Cx,
        mode: InterfaceMode,
        shutdown: Option<&ShutdownCoordinator>,
        initialize_store: bool,
    ) -> SearchResult<()> {
        // Discovery must precede even the first generation-store probe.
        self.cli_input.validate_footprint()?;
        if self.cli_input.privacy_preflight {
            return Box::pin(self.run_privacy_preflight(cx, shutdown)).await;
        }
        if self.cli_input.authority_selection_requested() {
            self.cli_input.validate_authority_selection()?;
            if mode != InterfaceMode::Cli {
                return Err(complete_cli_error(
                    "authority_receipt",
                    "trusted authority receipt commands require CLI mode",
                ));
            }
            let _cancellation_scope =
                Self::bind_foreground_cli_cancellation(cx, self.cli_input.command, shutdown)?;
            return Box::pin(self.run_authority_command(cx)).await;
        }
        let dashboard = mode == InterfaceMode::Tui || self.cli_input.command == CliCommand::Tui;
        let effective_command = if dashboard {
            CliCommand::Tui
        } else {
            self.cli_input.command
        };
        let root = {
            let _cancellation_scope =
                Self::bind_foreground_cli_cancellation(cx, effective_command, shutdown)?;
            self.validate_command_inputs(effective_command)?;
            self.complete_generation_command_root(initialize_store)?
        };
        let Some(root) = root else {
            return match shutdown {
                Some(shutdown) => Box::pin(self.run_mode_with_shutdown(cx, mode, shutdown)).await,
                None => Box::pin(self.run_mode(cx, mode)).await,
            };
        };
        if matches!(effective_command, CliCommand::Search | CliCommand::Explain)
            && self.cli_input.recover_source.is_none()
            && !self.cli_input.retained_selection_requested()
            && CompleteGenerationStore::legacy_migration_pending(&root)?
            && Self::read_index_sentinel(&root)?
                .is_some_and(|sentinel| sentinel.generation_complete)
        {
            // An in-flight foreground read may finish on the legacy index. Do
            // not start or reuse a daemon that could keep serving that layout
            // to new callers after successful cutover.
            let mut legacy = self.clone();
            legacy.cli_input.index_dir = Some(root);
            legacy.cli_input.daemon = false;
            return Box::pin(legacy.run_cli_inner(cx, shutdown)).await;
        }
        let writes = !dashboard
            && (matches!(
                effective_command,
                CliCommand::Index
                    | CliCommand::Watch
                    | CliCommand::AppendBatch
                    | CliCommand::Delete
                    | CliCommand::Compact
                    | CliCommand::Flush
            ) || (effective_command == CliCommand::Daemon && !self.cli_input.daemon_stop)
                || self.cli_input.recover_source.is_some());
        if writes
            && self.config.pressure.degradation_override
                == crate::config::DegradationOverrideMode::ForcePaused
        {
            return Err(super::degradation_refusal(
                self.config.pressure.degradation_override,
                "writing to the index",
            ));
        }
        let _cancellation_scope = shutdown.map(|shutdown| shutdown.cancellation_scope(cx));
        if self.cli_input.footprint {
            return self.run_footprint_command(cx, &root);
        }
        if !dashboard
            && matches!(
                self.cli_input.command,
                CliCommand::Status | CliCommand::Doctor
            )
        {
            let reader = if self.cli_input.format == OutputFormat::Table {
                self.open_complete_generation_diagnostics_with_error_writer(
                    cx,
                    &root,
                    &mut std::io::stderr(),
                )?
            } else {
                self.open_complete_generation_diagnostics_with_error_writer(
                    cx,
                    &root,
                    &mut std::io::stdout(),
                )?
            };
            return if self.cli_input.command == CliCommand::Status {
                reader.runtime.run_status_command()
            } else {
                reader.runtime.run_doctor_command()
            };
        }
        retained_search_checkpoint(cx)?;
        validate_retained_catalog_path(&self.config.storage.db_path)?;
        if dashboard {
            return Box::pin(self.run_complete_generation_tui(cx, &root)).await;
        }
        let mut stdout = std::io::stdout();
        match self.cli_input.command {
            CliCommand::Index if self.cli_input.complete_quality => {
                Box::pin(self.run_complete_generation_quality_with_writer(cx, &root, &mut stdout))
                    .await
            }
            CliCommand::Index if !self.watch_requested(CliCommand::Index) => {
                Box::pin(self.run_complete_generation_index_with_writer(cx, &root, &mut stdout))
                    .await
            }
            #[cfg(unix)]
            CliCommand::Watch | CliCommand::Index => graceful_stop(
                Box::pin(self.run_complete_generation_watch_with_writer(cx, &root, &mut stdout))
                    .await,
                shutdown,
            ),
            CliCommand::Search => {
                Box::pin(self.run_complete_generation_search_with_writer(cx, &root, &mut stdout))
                    .await
            }
            CliCommand::Explain => {
                Box::pin(self.run_complete_generation_explain_with_writer(cx, &root, &mut stdout))
                    .await
            }
            CliCommand::Flush => {
                self.run_complete_generation_flush_with_writer(cx, &root, &mut stdout)
            }
            CliCommand::Delete => {
                Box::pin(self.run_complete_generation_delete_with_writer(cx, &root, &mut stdout))
                    .await
            }
            CliCommand::AppendBatch => {
                Box::pin(self.run_complete_generation_append_batch_with_writer(
                    cx,
                    &root,
                    &mut stdout,
                ))
                .await
            }
            CliCommand::Compact => {
                Box::pin(self.run_complete_generation_compact_with_writer(cx, &root, &mut stdout))
                    .await
            }
            #[cfg(unix)]
            CliCommand::Serve => graceful_stop(
                Box::pin(self.run_complete_generation_serve(cx, &root)).await,
                shutdown,
            ),
            #[cfg(unix)]
            CliCommand::Daemon => graceful_stop(
                Box::pin(self.run_complete_generation_daemon(cx, &root)).await,
                shutdown,
            ),
            _ => Err(complete_cli_error(
                "command",
                "this command cannot mutate a complete-generation store in place; use a one-shot index rebuild, complete-generation watch, append-batch, delete, compact, flush, search, explain, tui, serve, daemon, status, or doctor",
            )),
        }
    }

    pub(super) fn run_footprint_command(&self, cx: &Cx, root: &Path) -> SearchResult<()> {
        let store = CompleteGenerationStore::open_with_profile(
            cx,
            root,
            GenerationRootSecurityProfileV1::ReadOnlyUnanchored,
        )?;
        let generation = store.active(cx)?.ok_or_else(|| {
            complete_cli_error("footprint", "no complete generation has been selected")
        })?;
        let cache = self.resolve_download_model_root()?;
        let report = measure_footprint(cx, &store, &generation, &cache)?;
        let mut stdout = std::io::stdout().lock();
        if self.cli_input.format == OutputFormat::Table {
            writeln!(stdout, "Selected generation {}", generation.id())?;
            writeln!(
                stdout,
                "Domain              Bytes  Suggested action (dry run)"
            )?;
            for r in &report.recommendations {
                writeln!(
                    stdout,
                    "{:<16} {:>9}  {:?}",
                    r.domain.as_str(),
                    r.measured_bytes,
                    r.action
                )?;
            }
            writeln!(
                stdout,
                "Total including shared model cache: {} bytes",
                report.total_bytes
            )?;
        } else {
            let payload = serde_json::json!({
                "generation": generation.id(),
                "manifest_sha256": generation.manifest_sha256(),
                "accounting": if cfg!(unix) { "logical_bytes_per_inode" } else { "logical_bytes_per_path" },
                "cache_scope": "configured_model_directory",
                "report": report,
            });
            let envelope = OutputEnvelope::success(
                payload,
                meta_for_format("status", self.cli_input.format),
                iso_timestamp_now(),
            );
            emit_envelope(&envelope, self.cli_input.format, &mut stdout)?;
            if matches!(
                self.cli_input.format,
                OutputFormat::Json | OutputFormat::Toon
            ) {
                writeln!(stdout)?;
            }
        }
        stdout.flush()?;
        Ok(())
    }

    /// Admission failures precede the ordinary doctor/status collectors, so
    /// project only the readiness the typed failure actually establishes. No
    /// unadmitted generation or legacy root may supply diagnostic facts.
    fn open_complete_generation_diagnostics_with_error_writer<W: Write>(
        &self,
        cx: &Cx,
        root: &Path,
        writer: &mut W,
    ) -> SearchResult<CompleteGenerationDiagnosticReader> {
        let admission = (|| {
            retained_search_checkpoint(cx)?;
            validate_retained_catalog_path(&self.config.storage.db_path)?;
            self.open_complete_generation_diagnostics(cx, root)
        })();
        let error = match admission {
            Ok(reader) => return Ok(reader),
            Err(error) => error,
        };
        let mut output = crate::output_schema::output_error_from(&error);
        // Generic corruption advice recommends an ordinary --force rebuild,
        // which cannot admit a corrupt complete-store selection either.
        output.suggestion = None;
        output.context = Some(
            "The complete generation was not admitted. No semantic producer, coverage, or \
             usable legacy fallback has been verified."
                .to_owned(),
        );
        let recovery = (|| -> SearchResult<_> {
            let plan = super::recovery_plan_for_search_error(
                &error,
                Self::runtime_recovery_request(self.doctor_requested_mode(), false),
                &self.runtime_recovery_policy(),
                None,
                0,
            )
            .map_err(|source| SearchError::SubsystemError {
                subsystem: "fsfs.complete_generation.diagnostics",
                source: Box::new(source),
            })?;
            let value =
                serde_json::to_value(&plan).map_err(|source| SearchError::SubsystemError {
                    subsystem: "fsfs.complete_generation.diagnostics",
                    source: Box::new(source),
                })?;
            Ok((plan, value))
        })();
        match recovery {
            Ok((plan, value)) => {
                output.context = Some(format!(
                    "The complete generation was not admitted ({}). No semantic producer, \
                     coverage, or usable legacy fallback has been verified.",
                    plan.state_code(),
                ));
                output.suggestion = plan.action().map(|action| action.explanation().to_owned());
                output.recovery_plan = Some(value);
            }
            Err(projection_error) => tracing::warn!(
                %projection_error,
                "could not attach complete-generation diagnostic recovery advice"
            ),
        }
        let command = if self.cli_input.command == CliCommand::Status {
            "status"
        } else {
            "doctor"
        };
        let envelope = OutputEnvelope::<()>::error(
            output.clone(),
            meta_for_format(command, self.cli_input.format),
            iso_timestamp_now(),
        );
        let emission = (|| -> SearchResult<()> {
            emit_envelope(&envelope, self.cli_input.format, writer)?;
            if self.cli_input.format != OutputFormat::Jsonl {
                writer.write_all(b"\n")?;
            }
            writer.flush()?;
            Ok(())
        })();
        if let Err(emission_error) = emission {
            tracing::warn!(
                %emission_error,
                "could not emit complete-generation diagnostic failure"
            );
        }
        // Preserve the admission error's exit code even after a failed/partial
        // write, and prevent the process boundary from emitting a second record.
        Err(crate::output_schema::mark_output_reported(output))
    }

    fn open_complete_generation_diagnostics(
        &self,
        cx: &Cx,
        root: &Path,
    ) -> SearchResult<CompleteGenerationDiagnosticReader> {
        retained_search_checkpoint(cx)?;
        let store = CompleteGenerationStore::open_with_profile(
            cx,
            root,
            GenerationRootSecurityProfileV1::ReadOnlyUnanchored,
        )?;
        let generation = store.active(cx)?;
        retained_search_checkpoint(cx)?;
        // A staged activation or sealed bundle (including v1) cannot
        // distinguish a lost pointer from an incomplete first publication.
        // Neither authorizes choosing a generation for the caller.
        if generation.is_none()
            && crate::generation_store::has_unselected_generation_evidence(cx, store.root())?
        {
            return Err(complete_cli_error(
                "selection",
                "no complete generation is selected but activation or sealed generation evidence remains; retry after any publisher finishes, or recover from a trusted generation receipt or an explicit source",
            ));
        }
        // A surviving legacy root cannot prove current authority after the
        // complete-generation protocol has been selected.
        if generation.is_none() && legacy_index_exists(store.root())? {
            return Err(complete_cli_error(
                "selection",
                "no complete generation is selected; legacy artifacts cannot establish current authority; repair the selection or rebuild the complete store",
            ));
        }
        // A failed first build with no legacy artifacts can still describe an
        // absent index without loading or downloading semantic models.
        let described = generation.as_ref().map_or_else(
            || root.to_path_buf(),
            |selected| selected.path().to_path_buf(),
        );
        let mut input = self.cli_input.clone();
        input.index_dir = Some(described);
        input.daemon = false;
        retained_search_checkpoint(cx)?;
        Ok(CompleteGenerationDiagnosticReader {
            runtime: self.clone().with_cli_input(input),
            generation,
        })
    }

    /// Follow complete generations between queries. The lexical, fast and
    /// quality stages of each query retain one admitted snapshot throughout.
    async fn run_complete_generation_tui(&self, cx: &Cx, root: &Path) -> SearchResult<()> {
        retained_search_checkpoint(cx)?;
        if self.config.search.shadow_mode {
            return Err(SearchError::InvalidConfig {
                field: "search.shadow_mode".to_owned(),
                value: "true".to_owned(),
                reason: "shadow mode writes observation artifacts and cannot run against a sealed complete generation"
                    .to_owned(),
            });
        }
        if !std::io::stdout().is_terminal() || !std::io::stdin().is_terminal() {
            return self.run_complete_generation_tui_status(cx, root);
        }
        let mut live = Box::pin(self.open_live_retained_search(cx, root)).await?;
        retained_search_checkpoint(cx)?;
        eprintln!(
            "fsfs: dashboard follows complete generations (current: {}; type to search; Esc, then q, to quit)",
            live.generation().id(),
        );
        // Do not enter generic first-run onboarding: this runtime names a sealed
        // generation, whose catalog and search resources are already admitted.
        // Initialize from the admitted runtime. The render loops refresh the
        // whole reader only at a query boundary, never between its stages.
        let reader = &live.reader;
        let no_color = reader.runtime.cli_input.no_color || std::env::var_os("NO_COLOR").is_some();
        let status_payload = reader.runtime.collect_status_payload()?;
        let mode_hint = reader.runtime.search_mode_hint()?;
        let result_limit = match reader.runtime.cli_input.overrides.limit {
            None | Some(FSFS_SEARCH_UNBOUNDED_LIMIT_SENTINEL) => FSFS_TUI_INTERACTIVE_RESULT_LIMIT,
            Some(limit) => limit.max(1),
        };
        let mut state =
            SearchDashboardState::new(status_payload, mode_hint, result_limit, no_color)
                .with_view_settings(&self.config.tui);
        let mut search = SearchDashboardSession::Retained(&mut live);
        match FtuiSession::enter() {
            Ok(mut session) => {
                self.run_search_dashboard_ftui(cx, &mut session, &mut state, &mut search, no_color)
                    .await
            }
            Err(error) => {
                tracing::warn!(
                    error = %error,
                    "interactive fsfs search cockpit unavailable; falling back to ansi interaction"
                );
                Self::run_search_dashboard_ansi(cx, &mut state, &mut search, no_color).await
            }
        }
    }

    fn run_complete_generation_tui_status(&self, cx: &Cx, root: &Path) -> SearchResult<()> {
        // Status needs the authenticated inventory, not semantic resource
        // admission or model loading. A missing model must remain visible
        // as status rather than prevent noninteractive TUI fallback.
        let reader = self.open_complete_generation_diagnostics(cx, root)?;
        if reader.generation.is_none() {
            return Err(complete_cli_error(
                "selection",
                "no complete generation has been published",
            ));
        }
        reader.runtime.run_status_command()
    }

    pub(super) fn complete_generation_command_root(
        &self,
        initialize_store: bool,
    ) -> SearchResult<Option<PathBuf>> {
        if !matches!(
            self.cli_input.command,
            CliCommand::Index
                | CliCommand::Watch
                | CliCommand::Search
                | CliCommand::Serve
                | CliCommand::Status
                | CliCommand::Doctor
                | CliCommand::Flush
                | CliCommand::AppendBatch
                | CliCommand::Delete
                | CliCommand::Compact
                | CliCommand::Daemon
                | CliCommand::Explain
                | CliCommand::Tui
        ) {
            return Ok(None);
        }
        let root = if self.cli_input.complete_quality {
            self.cli_input.validate_quality_completion()?;
            super::absolutize_path(self.cli_input.index_dir.as_deref().ok_or_else(|| {
                complete_cli_error("quality_completion", "an explicit --index-dir is required")
            })?)?
        } else if matches!(
            self.cli_input.command,
            CliCommand::Index | CliCommand::Watch
        ) {
            self.resolve_index_root(&self.resolve_target_root()?)?
        } else {
            self.resolve_status_index_root()?
        };
        for ancestor in root.ancestors() {
            if complete_entry_exists(&ancestor.join(COMPLETE_GENERATION_MANIFEST))? {
                return Err(complete_cli_error(
                    "root",
                    "a sealed generation and its descendants cannot be used as a mutable index root; select its complete-generation store instead",
                ));
            }
        }

        // Fixed AUTHORITY roots use a different publication protocol. Apply
        // the lease's alias-aware admission before either complete-store routing
        // or a legacy fallback can initialize locks, pins, or artifact directories.
        crate::lifecycle::reject_sealed_ancestry(&root)?;

        if self.cli_input.retained_selection_requested() {
            self.cli_input.validate_retained_selection()?;
            return Ok(Some(root));
        }

        // Explicit source recovery chooses a fresh complete-store build even
        // when no selection exists. A malformed incumbent remains expected-old
        // evidence for the existing guarded recovery publisher, never fallback
        // authority for the mutable layout.
        if self.cli_input.recover_source.is_some() {
            self.cli_input.validate_search_recovery()?;
            return Ok(Some(root));
        }

        // Complete-store entries select the authority protocol, not merely a
        // healthy generation. Missing/corrupt selection must never reactivate
        // stale legacy data, including through the mutating legacy daemon.
        if complete_entry_exists(&root.join(COMPLETE_GENERATION_POINTER))?
            || complete_entry_exists(&root.join("generations"))?
            || crate::generation_store::history_has_objects(&root)?
        {
            return Ok(Some(root));
        }
        if self.cli_input.complete_quality {
            return Err(complete_cli_error(
                "quality_completion",
                "quality completion requires an existing complete-generation store with durable deferred inputs; run an ordinary index build first",
            ));
        }

        // Only a build may choose a new layout.
        if !matches!(
            self.cli_input.command,
            CliCommand::Index | CliCommand::Watch
        ) {
            return Ok(None);
        }
        if initialize_store {
            return Ok(Some(root));
        }
        if !self.complete_generations_for_new_roots
            || !store_admits_source(&root, &self.resolve_target_root()?)
        {
            return Ok(None);
        }

        let legacy = legacy_index_exists(&root)?;
        let watch_start = self.watch_requested(self.cli_input.command);
        let one_shot_index = self.cli_input.command == CliCommand::Index && !watch_start;
        // On the default complete-generation policy, a completed legacy root
        // is converted before a watcher takes ownership. The generation build
        // later acquires this same root's publication lease, so a competing
        // legacy writer refuses promotion instead of racing the seed copy.
        let legacy_complete = legacy
            && (one_shot_index || watch_start)
            && Self::read_index_sentinel(&root)
                .ok()
                .flatten()
                .is_some_and(|sentinel| sentinel.generation_complete);
        Ok((!legacy || legacy_complete).then_some(root))
    }

    /// Confirm durability of the selected immutable bundle without rescanning
    /// sources, loading models or opening engine artifacts for mutation. This
    /// barrier does not drain a separate watch process's queue. Publisher
    /// contention and uncertain final synchronization remain errors, not success
    /// receipts for unpublished or incompletely synchronized work.
    fn run_complete_generation_flush_with_writer<W: Write>(
        &self,
        cx: &Cx,
        root: &Path,
        writer: &mut W,
    ) -> SearchResult<()> {
        retained_search_checkpoint(cx)?;
        let store = CompleteGenerationStore::open(cx, root)?;
        let generation = require_durable_publication(store.flush_selected(cx)?)?;
        // The barrier has completed. A late cancellation cannot revoke it, and
        // receipt output must not describe this as a newly published generation.
        if self.cli_input.format == OutputFormat::Table {
            writeln!(
                writer,
                "Confirmed durability of complete generation {} at {} (selection unchanged; watch queue not drained)",
                generation.id(),
                generation.path().display(),
            )?;
        } else {
            let payload = serde_json::json!({
                "generation_id": generation.id(),
                "generation_path": generation.path(),
                "store_root": root,
                "manifest_sha256": generation.manifest_sha256(),
                "durability": "confirmed",
                "scope": "selected_generation",
                "generation_changed": false,
                "watch_queue_drained": false,
            });
            let envelope = OutputEnvelope::success(
                payload,
                meta_for_format("flush", self.cli_input.format),
                iso_timestamp_now(),
            );
            emit_envelope(&envelope, self.cli_input.format, writer)?;
            if !matches!(
                self.cli_input.format,
                OutputFormat::Jsonl | OutputFormat::Csv
            ) {
                writer.write_all(b"\n")?;
            }
        }
        writer.flush().map_err(SearchError::Io)
    }

    #[allow(clippy::future_not_send)]
    async fn run_complete_generation_quality_with_writer<W: Write>(
        &self,
        cx: &Cx,
        root: &Path,
        writer: &mut W,
    ) -> SearchResult<()> {
        let started = Instant::now();
        let store = CompleteGenerationStore::open(cx, root)?;
        let expected = store.active(cx)?.ok_or_else(|| {
            complete_cli_error("quality_completion", "no complete generation is selected")
        })?;
        let completed = self.complete_retained_quality(cx, root, &expected).await?;
        let generation = require_durable_publication(completed.publication)?;
        let retention = self.retire_superseded_generations(cx, root);
        let elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
        if self.cli_input.format == OutputFormat::Table {
            writeln!(
                writer,
                "Completed quality embeddings for {} retained document(s) in {elapsed_ms} ms",
                completed.completed_documents,
            )?;
            writeln!(
                writer,
                "Published complete generation {} at {} (durable; {})",
                generation.id(),
                generation.path().display(),
                retention.summary(),
            )?;
        } else {
            let payload = serde_json::json!({
                "operation": "complete_quality",
                "generation_id": generation.id(),
                "generation_path": generation.path(),
                "index_root": generation.path(),
                "store_root": root,
                "manifest_sha256": generation.manifest_sha256(),
                "completed_from": expected.id(),
                "completed_documents": completed.completed_documents,
                "source_hash": completed.source_hash,
                "producer_fingerprint": completed.producer_fingerprint,
                "publication": "durable",
                "security_profile": GenerationRootSecurityProfileV1::CooperativeLocal.as_str(),
                "generation_complete": true,
                "vector_generation": Self::inspect_published_vector_generation(generation.path()),
                "quality_generation": Self::inspect_published_quality_generation(generation.path()),
                "retention": retention.to_json(),
            });
            let envelope = OutputEnvelope::success(
                payload,
                meta_for_format("index", self.cli_input.format).with_duration_ms(elapsed_ms),
                iso_timestamp_now(),
            );
            emit_envelope(&envelope, self.cli_input.format, writer)?;
            if !matches!(
                self.cli_input.format,
                OutputFormat::Jsonl | OutputFormat::Csv
            ) {
                writer.write_all(b"\n")?;
            }
        }
        writer.flush().map_err(SearchError::Io)
    }

    #[allow(clippy::future_not_send)]
    async fn run_complete_generation_index_with_writer<W: Write>(
        &self,
        cx: &Cx,
        root: &Path,
        writer: &mut W,
    ) -> SearchResult<()> {
        let started = Instant::now();
        let (publication, summary) = self
            .rebuild_retained_generation_with_summary(cx, root)
            .await?;
        let generation = require_durable_publication(publication)?;
        let retention = self.retire_superseded_generations(cx, root);
        let build = IndexBuildReport {
            summary,
            elapsed_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
        };
        self.emit_complete_generation_receipt(
            root,
            &generation,
            "index",
            &retention,
            Some(&build),
            writer,
        )
    }

    /// Apply the configured retention after a durable publication (bd-2op1d).
    ///
    /// A failure is reported in the receipt, never returned: the publication
    /// it follows has already succeeded.
    pub(super) fn retire_superseded_generations(&self, cx: &Cx, root: &Path) -> RetentionOutcome {
        let mode = self.generation_retention;
        let result = match mode {
            GenerationRetention::Off => return RetentionOutcome::Off,
            GenerationRetention::Collect => CompleteGenerationStore::open(cx, root)
                .and_then(|store| store.collect_retained(cx, RETAINED_PREDECESSORS))
                .map(RetentionOutcome::Collected),
            GenerationRetention::Report => CompleteGenerationStore::open(cx, root)
                .and_then(|store| store.plan_retention(cx, RETAINED_PREDECESSORS))
                .map(RetentionOutcome::Reported),
        };
        match result {
            Ok(outcome) => {
                if let RetentionOutcome::Collected(report) = &outcome
                    && !report.removed.is_empty()
                {
                    tracing::info!(
                        store_root = %root.display(),
                        removed = report.removed.len(),
                        reclaimed_bytes = report.reclaimed_bytes,
                        pinned = report.pinned.len(),
                        "fsfs removed superseded complete generations"
                    );
                }
                outcome
            }
            Err(error) => {
                tracing::warn!(
                    store_root = %root.display(),
                    mode = mode.as_str(),
                    error = %error,
                    partial_collection_possible = mode == GenerationRetention::Collect,
                    "complete-generation retention failed"
                );
                RetentionOutcome::Failed {
                    mode,
                    error: error.to_string(),
                }
            }
        }
    }

    pub(super) fn emit_complete_generation_receipt<W: Write>(
        &self,
        root: &Path,
        generation: &crate::generation_store::PublishedGeneration,
        command: &str,
        retention: &RetentionOutcome,
        build: Option<&IndexBuildReport>,
        writer: &mut W,
    ) -> SearchResult<()> {
        if self.cli_input.format == OutputFormat::Table {
            // The legacy summary lines. The build ran quietly, so its
            // discovery line is reported here, after the fact.
            if let Some(build) = build {
                let sentinel = &build.summary.generation;
                if !self.cli_input.quiet {
                    writeln!(
                        writer,
                        "Discovered {} file(s) under {} ({} skipped by policy)",
                        sentinel.discovered_files,
                        sentinel.target_root,
                        build.summary.policy_skipped_files,
                    )?;
                }
                writeln!(
                    writer,
                    "Indexed {} file(s) (discovered {}, skipped {}{}) into {} in {} ms (index size {} bytes)",
                    sentinel.indexed_files,
                    sentinel.discovered_files,
                    sentinel.skipped_files,
                    build.summary.unchanged_summary(),
                    generation.path().display(),
                    build.elapsed_ms,
                    build.summary.index_size_bytes,
                )?;
            } else if let Some(sentinel) = Self::read_index_sentinel(generation.path())? {
                writeln!(
                    writer,
                    "Indexed {} file(s) (discovered {}, skipped {})",
                    sentinel.indexed_files, sentinel.discovered_files, sentinel.skipped_files,
                )?;
            }
            writeln!(
                writer,
                "Published complete generation {} at {} (durable; {})",
                generation.id(),
                generation.path().display(),
                retention.summary(),
            )?;
        } else {
            // index_root keeps its legacy meaning, the directory holding the
            // index: the selected generation. A sentinel carried into an
            // appended generation can still name its predecessor.
            let mut payload = serde_json::json!({
                "generation_id": generation.id(),
                "generation_path": generation.path(),
                "index_root": generation.path(),
                "store_root": root,
                "manifest_sha256": generation.manifest_sha256(),
                "publication": "durable",
                "security_profile": GenerationRootSecurityProfileV1::CooperativeLocal.as_str(),
                "generation_complete": true,
                "vector_generation": Self::inspect_published_vector_generation(generation.path()),
                "quality_generation": Self::inspect_published_quality_generation(generation.path()),
                "retention": retention.to_json(),
            });
            // The build summary a legacy index reports: from this build when
            // it ran here, else the sealed generation's file counts, bytes and
            // reason codes. Generation fields above take precedence.
            let to_receipt_value = |value: serde_json::Result<serde_json::Value>| {
                value.map_err(|source| SearchError::SubsystemError {
                    subsystem: "fsfs.complete_generation.receipt",
                    source: Box::new(source),
                })
            };
            let summary = match build {
                Some(build) => Some(to_receipt_value(serde_json::to_value(&build.summary))?),
                None => Self::read_index_sentinel(generation.path())?
                    .map(|sentinel| to_receipt_value(serde_json::to_value(sentinel)))
                    .transpose()?,
            };
            if let (Some(serde_json::Value::Object(summary)), Some(fields)) =
                (summary, payload.as_object_mut())
            {
                for (key, value) in summary {
                    fields.entry(key).or_insert(value);
                }
            }
            let mut meta = meta_for_format(command, self.cli_input.format);
            if let Some(build) = build {
                meta = meta.with_duration_ms(build.elapsed_ms);
            }
            let envelope = OutputEnvelope::success(payload, meta, iso_timestamp_now());
            emit_envelope(&envelope, self.cli_input.format, writer)?;
            if !matches!(
                self.cli_input.format,
                OutputFormat::Jsonl | OutputFormat::Csv
            ) {
                writer.write_all(b"\n")?;
            }
        }
        writer.flush().map_err(SearchError::Io)
    }

    async fn run_complete_generation_delete_with_writer<W: Write>(
        &self,
        cx: &Cx,
        root: &Path,
        writer: &mut W,
    ) -> SearchResult<()> {
        let (publication, deleted) = self.delete_retained_generation(cx, root).await?;
        let generation = publication.map(require_durable_publication).transpose()?;
        let retention = generation
            .as_ref()
            .map(|_| self.retire_superseded_generations(cx, root));
        if self.cli_input.format == OutputFormat::Table {
            writeln!(writer, "{deleted} documents deleted")?;
            if let (Some(generation), Some(retention)) = (&generation, &retention) {
                writeln!(
                    writer,
                    "Published complete generation {} (durable; {})",
                    generation.id(),
                    retention.summary(),
                )?;
            }
        } else {
            let mut payload = serde_json::json!({
                "deleted": deleted,
                "generation_changed": generation.is_some(),
            });
            if let Some(retention) = &retention {
                payload["retention"] = retention.to_json();
            }
            if let Some(generation) = &generation {
                payload["generation_id"] = serde_json::json!(generation.id());
                payload["generation_path"] = serde_json::json!(generation.path());
                payload["manifest_sha256"] = serde_json::json!(generation.manifest_sha256());
                payload["publication"] = serde_json::json!("durable");
                payload["generation_complete"] = serde_json::json!(true);
            }
            let envelope = OutputEnvelope::success(
                payload,
                meta_for_format("delete", self.cli_input.format),
                iso_timestamp_now(),
            );
            emit_envelope(&envelope, self.cli_input.format, writer)?;
            if !matches!(
                self.cli_input.format,
                OutputFormat::Jsonl | OutputFormat::Csv
            ) {
                writer.write_all(b"\n")?;
            }
        }
        writer.flush().map_err(SearchError::Io)
    }

    async fn run_complete_generation_append_batch_with_writer<W: Write>(
        &self,
        cx: &Cx,
        root: &Path,
        writer: &mut W,
    ) -> SearchResult<()> {
        let (publication, appended) = self.append_retained_generation(cx, root).await?;
        let generation = publication.map(require_durable_publication).transpose()?;
        let retention = generation
            .as_ref()
            .map(|_| self.retire_superseded_generations(cx, root));
        if self.cli_input.format == OutputFormat::Table {
            writeln!(writer, "{appended} documents inserted or replaced")?;
            if let (Some(generation), Some(retention)) = (&generation, &retention) {
                return self.emit_complete_generation_receipt(
                    root,
                    generation,
                    "append-batch",
                    retention,
                    None,
                    writer,
                );
            }
        } else {
            let mut payload = serde_json::json!({
                "appended": appended,
                "generation_changed": generation.is_some(),
            });
            if let Some(retention) = &retention {
                payload["retention"] = retention.to_json();
            }
            if let Some(generation) = &generation {
                payload["generation_id"] = serde_json::json!(generation.id());
                payload["generation_path"] = serde_json::json!(generation.path());
                payload["manifest_sha256"] = serde_json::json!(generation.manifest_sha256());
                payload["publication"] = serde_json::json!("durable");
                payload["generation_complete"] = serde_json::json!(true);
            }
            let envelope = OutputEnvelope::success(
                payload,
                meta_for_format("append-batch", self.cli_input.format),
                iso_timestamp_now(),
            );
            emit_envelope(&envelope, self.cli_input.format, writer)?;
            if !matches!(
                self.cli_input.format,
                OutputFormat::Jsonl | OutputFormat::Csv
            ) {
                writer.write_all(b"\n")?;
            }
        }
        writer.flush().map_err(SearchError::Io)
    }

    async fn run_complete_generation_compact_with_writer<W: Write>(
        &self,
        cx: &Cx,
        root: &Path,
        writer: &mut W,
    ) -> SearchResult<()> {
        let (publication, mut payload) = self.compact_retained_generation(cx, root).await?;
        let generation = publication.map(require_durable_publication).transpose()?;
        let retention = generation
            .as_ref()
            .map(|_| self.retire_superseded_generations(cx, root));
        if self.cli_input.format == OutputFormat::Table {
            let (Some(generation), Some(retention)) = (&generation, &retention) else {
                let summary = if payload["already_compacted"] == true {
                    "Retained the current generation because all vector tiers are already compacted and protected"
                } else {
                    Self::lexical_only_compact_report().0
                };
                writeln!(writer, "{summary}")?;
                return writer.flush().map_err(SearchError::Io);
            };
            writeln!(
                writer,
                "Compacted all present vector tiers into an isolated successor"
            )?;
            return self.emit_complete_generation_receipt(
                root, generation, "compact", retention, None, writer,
            );
        }
        payload["generation_changed"] = serde_json::json!(generation.is_some());
        if let (Some(generation), Some(retention)) = (&generation, &retention) {
            payload["retention"] = retention.to_json();
            payload["generation_id"] = serde_json::json!(generation.id());
            payload["generation_path"] = serde_json::json!(generation.path());
            payload["store_root"] = serde_json::json!(root);
            payload["manifest_sha256"] = serde_json::json!(generation.manifest_sha256());
            payload["publication"] = serde_json::json!("durable");
            payload["generation_complete"] = serde_json::json!(true);
        }
        let envelope = OutputEnvelope::success(
            payload,
            meta_for_format("compact", self.cli_input.format),
            iso_timestamp_now(),
        );
        emit_envelope(&envelope, self.cli_input.format, writer)?;
        if !matches!(
            self.cli_input.format,
            OutputFormat::Jsonl | OutputFormat::Csv
        ) {
            writer.write_all(b"\n")?;
        }
        writer.flush().map_err(SearchError::Io)
    }

    /// Forward this search to the store's daemon and emit its result. `false`
    /// means the socket had no listener (a crashed daemon or a reboot left
    /// it), or the default socket's daemon refused the search for running
    /// with another configuration and was asked to stop. Either way nothing
    /// executed the request or was written, and the caller may start a daemon
    /// (or, on the default socket, search in process). A named socket's
    /// configuration refusal fails closed instead.
    #[cfg(unix)]
    #[allow(clippy::too_many_arguments)]
    async fn forward_complete_search<W: Write + Send>(
        &self,
        cx: &Cx,
        root: &Path,
        query: &str,
        limit: usize,
        started: Instant,
        named: bool,
        writer: &mut W,
    ) -> SearchResult<bool> {
        let forwarded = if self.cli_input.stream {
            self.stream_complete_generation_daemon(cx, root, query, limit, writer)
                .await
                .map(|()| None)
        } else {
            self.query_complete_generation_daemon(cx, root, query, limit)
                .await
                .map(Some)
        };
        match forwarded {
            Ok(Some(payload)) => {
                self.emit_complete_search_payload(payload, started, writer)?;
                Ok(true)
            }
            Ok(None) => Ok(true),
            Err(SearchError::Io(error)) if error.kind() == ErrorKind::ConnectionRefused => {
                tracing::warn!(
                    store_root = %root.display(),
                    "complete-generation daemon socket has no listener"
                );
                Ok(false)
            }
            // The store's daemon was started with another configuration (an
            // edited config file, another --config) or by another fsfs build
            // (an upgrade), and refused before doing anything. Stop it so the
            // caller can start one like this client; until then the search
            // runs in process.
            Err(error) if !named && Self::is_stale_daemon_refusal(&error) => {
                tracing::warn!(
                    store_root = %root.display(),
                    %error,
                    "the store's query daemon runs another configuration or build; replacing it"
                );
                let socket = self.complete_generation_socket_path(root)?;
                Self::retire_complete_generation_daemon(cx, &socket).await?;
                Ok(false)
            }
            Err(error) => Err(error),
        }
    }

    #[allow(clippy::future_not_send)]
    pub(super) async fn run_complete_generation_search_with_writer<W: Write + Send>(
        &self,
        cx: &Cx,
        root: &Path,
        writer: &mut W,
    ) -> SearchResult<()> {
        self.cli_input.validate_retained_selection()?;
        self.cli_input.validate_search_recovery()?;
        let query = self
            .cli_input
            .query
            .as_deref()
            .ok_or_else(|| complete_cli_error("query", "missing search query argument"))?;
        let mode = self.search_mode_for_query(query, self.requested_search_mode())?;
        self.validate_semantic_model_selection(mode)?;
        let limit = self
            .cli_input
            .overrides
            .limit
            .unwrap_or(self.config.search.default_limit);
        if self.cli_input.stream
            && !matches!(
                self.cli_input.format,
                OutputFormat::Jsonl | OutputFormat::Toon
            )
        {
            return Err(complete_cli_error(
                "format",
                "stream mode requires --format jsonl or --format toon",
            ));
        }
        if self.config.search.explain {
            let incompatible = if self.cli_input.compact {
                Some("--compact")
            } else if self.cli_input.format == OutputFormat::Csv {
                Some("--format csv")
            } else {
                None
            };
            if let Some(option) = incompatible {
                return Err(complete_cli_error(
                    "explain",
                    &format!(
                        "--explain cannot be combined with {option}; use table, JSON, JSONL, or TOON to include ranking explanations",
                    ),
                ));
            }
        }
        let started = Instant::now();
        if self.cli_input.recover_source.is_some() {
            return Box::pin(
                self.run_complete_search_recovery_with_writer(cx, root, started, writer),
            )
            .await;
        }
        if self.cli_input.daemon || self.cli_input.daemon_socket.is_some() {
            #[cfg(unix)]
            {
                // A plain search defaults to daemon transport. With no query
                // daemon listening, start one (on a named --daemon-socket too,
                // as the legacy layout does) and use it once it accepts. A
                // default socket searches in process until then; a named one
                // fails closed.
                let named = self.cli_input.daemon_socket.is_some();
                let socket = self.complete_generation_socket_path(root)?;
                let exists = match fs::symlink_metadata(&socket) {
                    Ok(_) => true,
                    Err(error) if error.kind() == ErrorKind::NotFound => false,
                    Err(error) => return Err(error.into()),
                };
                let mut served = if exists {
                    self.forward_complete_search(cx, root, query, limit, started, named, writer)
                        .await?
                } else {
                    false
                };
                // No daemon, only the stale socket of a crashed one, or one
                // with another configuration (now stopped): start a warm
                // daemon for later searches (it replaces a verified stale
                // socket) and use it now once it accepts.
                if !served
                    && self
                        .start_complete_generation_daemon(cx, root, &socket)
                        .await?
                {
                    served = self
                        .forward_complete_search(cx, root, query, limit, started, named, writer)
                        .await?;
                }
                if served {
                    return Ok(());
                }
                if named {
                    return Err(SearchError::InvalidConfig {
                        field: "complete_generation.daemon_socket".to_owned(),
                        value: socket.display().to_string(),
                        reason: "no query daemon listens on this socket and none could be started; start one with `fsfs daemon --daemon-socket <path>` or search with --no-daemon"
                            .to_owned(),
                    });
                }
            }
            #[cfg(not(unix))]
            return Err(complete_cli_error(
                "daemon_transport",
                "complete-generation daemon forwarding requires Unix sockets",
            ));
        }
        if self.cli_input.expand {
            return Box::pin(
                self.run_complete_expanded_search(cx, root, query, limit, started, writer),
            )
            .await;
        }
        let reader = self.open_complete_cli_search(cx, root).await?;
        Box::pin(self.run_retained_search_with_writer(cx, root, reader, started, writer)).await
    }

    async fn open_complete_cli_search(
        &self,
        cx: &Cx,
        root: &Path,
    ) -> SearchResult<RetainedSearchReader> {
        self.open_retained_search_selection(cx, root, self.cli_input.retained_selection()?)
            .await
    }

    /// Render one search against the already admitted reader. Source recovery
    /// uses the reader returned by publication rather than reopening a possibly
    /// newer selection between validation and the original request's replay.
    async fn run_retained_search_with_writer<W: Write + Send>(
        &self,
        cx: &Cx,
        root: &Path,
        mut reader: RetainedSearchReader,
        started: Instant,
        writer: &mut W,
    ) -> SearchResult<()> {
        let query = self
            .cli_input
            .query
            .as_deref()
            .ok_or_else(|| complete_cli_error("query", "missing search query argument"))?;
        let limit = self
            .cli_input
            .overrides
            .limit
            .unwrap_or(self.config.search.default_limit);
        reader
            .runtime
            .enable_complete_generation_explanations(root, &reader.generation)?;
        if self.cli_input.stream {
            let stream_id = format!("search-{}-{}", pressure_timestamp_ms(), std::process::id());
            let requested_mode = reader.runtime.requested_search_mode();
            let mut tracked = super::SearchStreamWriter {
                inner: writer,
                failed: false,
                wrote: false,
            };
            return reader
                .runtime
                .run_search_stream_command_with_writer(
                    cx,
                    query,
                    limit,
                    &stream_id,
                    &mut tracked,
                    Some(SearchStreamResources {
                        resources: &mut reader.resources,
                        flags: SearchExecutionFlags {
                            include_snippets: true,
                            persist_explain_session: true,
                        },
                        requested_mode,
                    }),
                )
                .await
                .map_err(|error| {
                    tracked.mark_error_if_output_owned(error, |error| {
                        reader
                            .runtime
                            .search_output_error_for_mode(error, requested_mode)
                    })
                });
        }
        let mode = reader
            .runtime
            .search_mode_for_query(query, reader.runtime.requested_search_mode())?;
        let payloads = Box::pin(reader.runtime.execute_retained_cli_search(
            cx,
            query,
            limit,
            mode,
            &mut reader.resources,
            SearchExecutionFlags {
                include_snippets: true,
                persist_explain_session: true,
            },
            None,
        ))
        .await?;
        let last = payloads.last().ok_or_else(|| {
            complete_cli_error("search", "search completed without an Initial phase")
        })?;
        self.emit_complete_search_payload(last.clone(), started, writer)
    }

    /// Persist CLI answers beside the store, retaining the admitted reader for
    /// every replay check and phase. Publication may advance while this query
    /// runs; neither its resources nor its cache stamp may follow that change.
    #[allow(clippy::too_many_lines)]
    pub(super) async fn execute_retained_cli_search(
        &self,
        cx: &Cx,
        query: &str,
        limit: usize,
        mode: super::SearchExecutionMode,
        resources: &mut super::SearchExecutionResources,
        flags: SearchExecutionFlags,
        mut phase_sink: Option<super::SearchPhaseSink<'_>>,
    ) -> SearchResult<Vec<crate::output_schema::SearchPayload>> {
        let mode = self.search_mode_for_query(query, mode)?;
        let target = self.complete_explain_target.as_ref().ok_or_else(|| {
            complete_cli_error(
                "cache_generation",
                "search requires an admitted complete generation",
            )
        })?;
        if target.generation.path() != resources.index_root {
            return Err(complete_cli_error(
                "cache_generation",
                "answer cache resources differ from the searched complete generation",
            ));
        }
        self.validate_semantic_model_selection(mode)?;
        Self::validate_bound_search_resources(resources, mode)?;
        Self::validate_query_exclusions(
            &super::ParsedQuery::parse(&Self::normalize_search_query(query)),
            resources.lexical_index.is_some(),
        )?;
        // Inline explanations need live fused-candidate evidence, just as on
        // the complete daemon. Never store presentation-specific explanations
        // in the ordinary answer cache. Expansion has its own retained route.
        let cache_enabled = std::env::var_os("FSFS_DISABLE_QUERY_CACHE").is_none()
            && !self.config.search.explain
            && !self.cli_input.visibility_scope;
        let fingerprint = resources.generation_fingerprint.clone();
        let mut prepared = self.clone();
        prepared
            .prepare_search_reranker(cx, query, limit, mode, resources)
            .await?;
        let key = cache_enabled
            .then(|| prepared.search_cache_key(query, limit, mode))
            .transpose()?;
        if let Some(key) = &key {
            match prepared.try_load_search_payload_cache(key, &fingerprint) {
                Ok(Some(payloads)) => {
                    if Box::pin(
                        prepared.admit_cached_search_producers(cx, resources, key, &payloads),
                    )
                    .await?
                    {
                        let payloads = Box::pin(prepared.replay_cached_search_payloads(
                            cx,
                            resources,
                            mode,
                            &fingerprint,
                            &payloads,
                            phase_sink.take(),
                        ))
                        .await?;
                        Self::validate_cached_search_producers(cx, resources, mode, &payloads)?;
                        retained_search_checkpoint(cx)?;
                        if flags.persist_explain_session
                            && let Err(error) = prepared
                                .persist_explain_session_for_cached_payloads(query, &payloads)
                        {
                            tracing::warn!(
                                error_code = error_code_for(&error),
                                "failed to persist cached complete search explanation context"
                            );
                        }
                        return Ok(payloads);
                    }
                }
                Ok(None) => {}
                Err(error) => {
                    tracing::warn!(
                        error_code = error_code_for(&error),
                        "complete search cache read failed; continuing with uncached execution"
                    );
                }
            }
        }
        let mut artifacts = prepared
            .execute_search_phase_artifacts_with_mode_using_resources(
                cx, query, limit, mode, resources, flags, phase_sink,
            )
            .await?;
        Self::validate_search_generation_fingerprint(&resources.index_root, &fingerprint, mode)?;
        retained_search_checkpoint(cx)?;
        if let Some(key) = &key {
            let payloads = artifacts
                .iter()
                .map(|artifact| artifact.payload.clone())
                .collect::<Vec<_>>();
            if let Err(error) = prepared.write_search_payload_cache(key, &payloads, &fingerprint) {
                tracing::warn!(
                    error_code = error_code_for(&error),
                    "complete search cache write failed; continuing without cache persistence"
                );
            }
        }
        if let Some(last) = artifacts.last_mut() {
            prepared.attach_complete_search_explanations(cx, last, resources)?;
        }
        Ok(artifacts
            .into_iter()
            .map(|artifact| artifact.payload)
            .collect())
    }

    #[allow(clippy::too_many_lines)]
    async fn run_complete_expanded_search<W: Write + Send>(
        &self,
        cx: &Cx,
        root: &Path,
        query: &str,
        limit: usize,
        started: Instant,
        writer: &mut W,
    ) -> SearchResult<()> {
        Box::pin(self.run_complete_expanded_search_with_query_expansion(
            cx,
            root,
            query,
            limit,
            started,
            writer,
            self.expand_search_query(cx, query),
        ))
        .await
    }

    async fn run_complete_expanded_search_with_query_expansion<W, F>(
        &self,
        cx: &Cx,
        root: &Path,
        query: &str,
        limit: usize,
        started: Instant,
        writer: &mut W,
        expansion: F,
    ) -> SearchResult<()>
    where
        W: Write + Send,
        F: Future<Output = SearchResult<crate::query_expansion::ExpansionResult>> + Send,
    {
        // Pin before the expansion request. A publication during the LLM call
        // or between variants must not mix lexical, vector or catalog inputs.
        let mut reader = self.open_complete_cli_search(cx, root).await?;
        reader
            .runtime
            .enable_complete_generation_explanations(root, &reader.generation)?;
        if !self.cli_input.stream {
            let expansion = super::with_cancellation(cx, "fsfs.query_expansion", expansion).await?;
            let payload = reader
                .runtime
                .execute_retained_expanded_queries(
                    cx,
                    &mut reader.resources,
                    query,
                    limit,
                    &expansion.queries,
                )
                .await?;
            if expansion.queries.len() > 1 {
                reader
                    .runtime
                    .invalidate_complete_generation_explanation(query)?;
            }
            return self.emit_complete_search_payload(payload, started, writer);
        }

        let stream_id = format!("search-{}-{}", pressure_timestamp_ms(), std::process::id());
        // Share the progressive stream's single original retrieval, cancellation
        // wakeups and output ownership. The retained resources keep every query
        // variant on this admitted generation even if publication advances.
        let requested_mode = reader.runtime.requested_search_mode();
        let mut tracked = super::SearchStreamWriter {
            inner: writer,
            failed: false,
            wrote: false,
        };
        reader
            .runtime
            .run_search_stream_with_query_expansion(
                cx,
                query,
                limit,
                &stream_id,
                &mut tracked,
                Some(SearchStreamResources {
                    resources: &mut reader.resources,
                    flags: SearchExecutionFlags {
                        include_snippets: true,
                        persist_explain_session: true,
                    },
                    requested_mode,
                }),
                expansion,
            )
            .await
            .map_err(|error| {
                tracked.mark_error_if_output_owned(error, |error| {
                    reader
                        .runtime
                        .search_output_error_for_mode(error, requested_mode)
                })
            })
    }

    async fn execute_retained_expanded_queries(
        &self,
        cx: &Cx,
        resources: &mut super::SearchExecutionResources,
        query: &str,
        limit: usize,
        queries: &[crate::query_expansion::ExpandedQuery],
    ) -> SearchResult<crate::output_schema::SearchPayload> {
        retained_search_checkpoint(cx)?;
        let mode = self.search_mode_for_query(query, self.requested_search_mode())?;
        if queries.len() <= 1 {
            let mut artifacts = self
                .execute_search_phase_artifacts_with_mode_using_resources(
                    cx,
                    query,
                    limit,
                    mode,
                    resources,
                    SearchExecutionFlags {
                        include_snippets: true,
                        persist_explain_session: self.complete_explain_target.is_some(),
                    },
                    None,
                )
                .await?;
            let mut last = artifacts
                .pop()
                .ok_or_else(|| complete_cli_error("search", "search returned no phase"))?;
            self.attach_complete_search_explanations(cx, &mut last, resources)?;
            return Ok(last.payload);
        }
        let fingerprint = resources.generation_fingerprint.clone();
        let payloads = self
            .execute_expanded_query_variants(
                cx,
                query,
                queries,
                Self::expansion_candidate_limit(limit),
                resources,
                &fingerprint,
                SearchExecutionFlags {
                    include_snippets: true,
                    persist_explain_session: false,
                },
            )
            .await?;
        retained_search_checkpoint(cx)?;
        Self::validate_search_generation_fingerprint(&resources.index_root, &fingerprint, mode)?;
        let mut payload =
            Self::fuse_expanded_payloads(query, &payloads, limit, self.config.search.rrf_k);
        if self.config.search.explain {
            payload.explanation_warnings.push(crate::output_schema::OutputWarning::new(
                crate::output_schema::OutputWarningCode::EXPLANATION_UNAVAILABLE,
                "expanded-query fusion has no complete per-query explanation evidence; run the search without --expand for ranking explanations",
            ));
        }
        Ok(payload)
    }

    fn emit_complete_search_payload<W: Write>(
        &self,
        payload: crate::output_schema::SearchPayload,
        started: Instant,
        writer: &mut W,
    ) -> SearchResult<()> {
        let elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
        if self.cli_input.format == OutputFormat::Table {
            let table = crate::adapters::format_emitter::render_search_table_for_cli(
                &payload,
                Some(elapsed_ms),
                self.cli_input.no_color,
            );
            writer.write_all(table.as_bytes())?;
            for hit in &payload.hits {
                if let Some(ranking) = payload.explanations.get(&hit.path) {
                    writeln!(
                        writer,
                        "\n{}",
                        self.render_attached_search_explanation(&payload, hit, ranking),
                    )?;
                }
            }
            for warning in &payload.explanation_warnings {
                writeln!(writer, "warning[{}]: {}", warning.code, warning.message)?;
            }
        } else {
            let warnings = Self::search_generation_warnings(&payload);
            let envelope = OutputEnvelope::success(
                payload,
                meta_for_format("search", self.cli_input.format).with_duration_ms(elapsed_ms),
                iso_timestamp_now(),
            )
            .with_warnings(warnings);
            if !(self.cli_input.compact
                && crate::adapters::format_emitter::emit_compact_search_envelope(
                    &envelope,
                    self.cli_input.format,
                    writer,
                )?)
            {
                emit_envelope(&envelope, self.cli_input.format, writer)?;
            }
            if !matches!(
                self.cli_input.format,
                OutputFormat::Jsonl | OutputFormat::Csv
            ) {
                writer.write_all(b"\n")?;
            }
        }
        writer.flush().map_err(SearchError::Io)
    }
}

#[cfg(unix)]
impl FsfsRuntime {
    #[allow(clippy::future_not_send)]
    async fn run_complete_generation_serve(&self, cx: &Cx, root: &Path) -> SearchResult<()> {
        if self.cli_input.daemon || self.cli_input.daemon_socket.is_some() {
            return self.run_complete_generation_daemon(cx, root).await;
        }
        // Keep the command future Send: StdinLock contains a non-Send guard
        // that cannot be retained while a query awaits model/search work.
        let mut input = std::io::BufReader::new(std::io::stdin());
        let mut output = std::io::stdout();
        let cache_enabled = std::env::var_os("FSFS_DISABLE_QUERY_CACHE").is_none();
        self.run_complete_generation_serve_with_io(cx, root, &mut input, &mut output, cache_enabled)
            .await
    }

    // Like the existing stdio server, input is read on the owning command lane.
    // Cancellation is observed between reads/requests; a blocked stdin read is
    // not claimed to be preemptible. No detached input worker is introduced.
    #[allow(clippy::future_not_send)]
    async fn run_complete_generation_serve_with_io<R: std::io::BufRead, W: Write>(
        &self,
        cx: &Cx,
        root: &Path,
        input: &mut R,
        output: &mut W,
        cache_enabled: bool,
    ) -> SearchResult<()> {
        use std::collections::HashMap;
        use std::io::{BufRead, Read};

        let mut session = self.open_live_retained_search(cx, root).await?;
        let mut cache = HashMap::new();
        let ready = Self::search_serve_ready_event(
            self.cli_input.format.to_string(),
            &session.reader.resources.index_root,
            session.reader.resources.vector_index.as_deref(),
            session.reader.resources.fast_embedder.is_some(),
        );
        emit_complete_serve_line(&ready, output)?;
        let mut line = Vec::new();
        loop {
            retained_search_checkpoint(cx)?;
            line.clear();
            // Bound allocation before JSON parsing, including partial clients.
            // Do not drain an arbitrarily long invalid line before refusing it.
            let count = (&mut *input)
                .take(FSFS_DAEMON_REQUEST_MAX_BYTES as u64 + 1)
                .read_until(b'\n', &mut line)?;
            if count == 0 {
                return Ok(());
            }
            if line.len() > FSFS_DAEMON_REQUEST_MAX_BYTES {
                return Err(complete_cli_error(
                    "serve_request",
                    "request exceeds 1 MiB limit",
                ));
            }
            let raw = match std::str::from_utf8(&line) {
                Ok(raw) => raw.trim(),
                Err(_) => {
                    emit_complete_serve_line(
                        &Self::search_serve_error_response(
                            "",
                            "full",
                            &complete_cli_error("serve_request", "request is not UTF-8"),
                            None,
                        ),
                        output,
                    )?;
                    continue;
                }
            };
            if raw.is_empty() {
                continue;
            }
            if matches!(raw, "quit" | "exit" | ":quit" | ":exit") {
                return Ok(());
            }
            let request = match Self::parse_search_serve_request(raw) {
                Ok(request) => request,
                Err(error) => {
                    emit_complete_serve_line(
                        &Self::search_serve_error_response("", "full", &error, None),
                        output,
                    )?;
                    continue;
                }
            };
            let query = request.query.clone();
            let mode = request.mode.clone().unwrap_or_else(|| "full".to_owned());
            let recovery = self.search_serve_recovery_context(&request);
            let result = async {
                if session.refresh(cx).await? {
                    cache.clear();
                }
                // Both the runtime's hydration paths and the resources belong
                // to the same admitted generation. Never invoke this handler
                // with the outer store-root runtime or after a failed refresh.
                session
                    .reader
                    .runtime
                    .execute_search_serve_request(
                        cx,
                        request,
                        &mut session.reader.resources,
                        &mut cache,
                        cache_enabled,
                    )
                    .await
            }
            .await;
            let response = match result {
                Ok(response) => response,
                Err(error) => {
                    Self::search_serve_error_response(query, mode, &error, recovery.as_ref())
                }
            };
            emit_complete_serve_line(&response, output)?;
        }
    }
}

#[cfg(unix)]
fn emit_complete_serve_line<T: serde::Serialize, W: Write>(
    value: &T,
    output: &mut W,
) -> SearchResult<()> {
    // Encode fully under the existing daemon response bound before exposing
    // bytes, so an oversized response cannot leave a partial JSON record.
    let mut bytes = SearchServeFrameBuffer::default();
    serde_json::to_writer(&mut bytes, value).map_err(|error| {
        complete_cli_error(
            "serve_response",
            &format!("cannot encode response: {error}"),
        )
    })?;
    bytes.write_all(b"\n")?;
    output.write_all(&bytes.0)?;
    output.flush().map_err(SearchError::Io)
}

pub(super) fn complete_entry_exists(path: &Path) -> SearchResult<bool> {
    match fs::symlink_metadata(path) {
        Ok(_) => Ok(true),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(false),
        Err(error) => Err(error.into()),
    }
}

/// Entries of a legacy index root, finished or interrupted.
const LEGACY_INDEX_ENTRIES: [&str; 4] = [
    FSFS_SENTINEL_FILE,
    FSFS_CHECKPOINT_FILE,
    "vector",
    "lexical",
];

/// Whether a complete build would accept a store at `root` for the source
/// tree at `source` (see `store_overlaps_source`). Anything that cannot be
/// resolved counts as refused, so the new-root default leaves that build on
/// the legacy route.
fn store_admits_source(root: &Path, source: &Path) -> bool {
    let (Ok(root), Ok(source)) = (canonical_store_root(root), fs::canonicalize(source)) else {
        return false;
    };
    !store_overlaps_source(&root, &source)
}

/// Whether `root` holds a legacy index or an interrupted legacy build, which
/// the new-root default must not convert behind the user's back.
fn legacy_index_exists(root: &Path) -> SearchResult<bool> {
    for entry in LEGACY_INDEX_ENTRIES {
        if complete_entry_exists(&root.join(entry))? {
            return Ok(true);
        }
    }
    Ok(false)
}

/// A stop signal is how a watch, daemon or server ends. The first SIGINT or
/// SIGTERM requests a graceful shutdown, which cancels the command's context.
/// A watch's publications before it already printed their receipts, and a
/// build it interrupts stays unpublished (an abandoned build for retention to
/// reclaim); a daemon releases its socket.
/// That cancellation is a clean exit, as it is on the legacy layout. A forced
/// second signal, a shutdown requested by an error, or any other cancellation
/// keeps its error.
#[cfg(unix)]
fn graceful_stop(
    result: SearchResult<()>,
    shutdown: Option<&ShutdownCoordinator>,
) -> SearchResult<()> {
    use crate::ShutdownReason;

    let requested_stop = shutdown.and_then(|shutdown| {
        (shutdown.is_shutting_down() && !shutdown.is_force_exit_requested())
            .then(|| shutdown.current_reason())
            .flatten()
            .filter(|reason| {
                matches!(
                    reason,
                    ShutdownReason::Signal(_) | ShutdownReason::UserRequest
                )
            })
    });
    match (result, requested_stop) {
        (Err(SearchError::Cancelled { .. }), Some(reason)) => {
            tracing::info!(?reason, "complete-generation command stopped on request");
            Ok(())
        }
        (result, _) => result,
    }
}

/// Only the selected bundle is charged. The shared cache is charged last so a
/// hard link to a generation artifact cannot inflate its contribution.
fn measure_footprint(
    cx: &Cx,
    store: &CompleteGenerationStore,
    generation: &PublishedGeneration,
    cache: &Path,
) -> SearchResult<crate::IndexFootprintAdvisorReport> {
    use crate::{IndexFootprintDomain as Domain, IndexFootprintDomainFootprint};

    let root = fs::canonicalize(store.root())?;
    let cache_root = fs::canonicalize(cache).map_err(|error| {
        complete_cli_error(
            "footprint",
            &format!("cannot measure the configured model directory: {error}"),
        )
    })?;
    if root.starts_with(&cache_root) || cache_root.starts_with(&root) {
        return Err(complete_cli_error(
            "footprint",
            "model cache and store overlap",
        ));
    }
    let inventory = generation.sealed_artifacts()?;
    for required in [
        FSFS_SENTINEL_FILE,
        super::FSFS_LEXICAL_MANIFEST_FILE,
        super::FSFS_VECTOR_MANIFEST_FILE,
    ] {
        if !inventory.contains_key(required) {
            return Err(complete_cli_error(
                "footprint",
                "missing required index metadata",
            ));
        }
    }
    let mut files = crate::generation_store::FootprintFiles::default();
    let mut artifact =
        files.artifact(&generation.path().join(COMPLETE_GENERATION_MANIFEST), None)?;
    let mut metadata = 0_u64;
    let mut lexical = 0_u64;
    let mut vector = 0_u64;
    for (name, (size, _)) in inventory {
        retained_search_checkpoint(cx)?;
        let bytes = files.artifact(&generation.path().join(&name), Some(size))?;
        let subtotal = match name.as_str() {
            path if Path::new(path)
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("fec"))
                || path == "FSFS-REUSE.json" =>
            {
                &mut artifact
            }
            path if path.starts_with("lexical/") && path != super::FSFS_LEXICAL_MANIFEST_FILE => {
                &mut lexical
            }
            path if path.starts_with("vector/") && path != super::FSFS_VECTOR_MANIFEST_FILE => {
                &mut vector
            }
            _ => &mut metadata,
        };
        *subtotal = subtotal
            .checked_add(bytes)
            .ok_or_else(|| complete_cli_error("footprint", "domain byte count exceeds u64"))?;
    }
    let cache_bytes = files.model_cache(cx, cache)?;
    let measurements = [
        (Domain::VectorIndex, vector, "sealed vector files"),
        (Domain::LexicalIndex, lexical, "sealed lexical files"),
        (
            Domain::Metadata,
            metadata,
            "catalog, sentinel and index manifests",
        ),
        (
            Domain::ModelCache,
            cache_bytes,
            "shared configured model directory",
        ),
        (
            Domain::Artifact,
            artifact,
            "bundle inventory, reuse and repair files",
        ),
    ]
    .into_iter()
    .map(|(domain, bytes, source)| IndexFootprintDomainFootprint {
        domain,
        bytes,
        // A file length alone cannot establish fragmentation or safe savings.
        reclaimable_bytes: 0,
        fragmentation_per_mille: 0,
        source: source.to_owned(),
    })
    .collect();
    // The configured store budget covers retained generations and excludes
    // the model cache. It is not a budget for this selected view.
    let report = crate::lifecycle::index_footprint_advisor_report(
        &iso_timestamp_now(),
        "fsfs status --footprint",
        None,
        measurements,
    )
    .map_err(|reason| complete_cli_error("footprint", &reason))?;
    if !store.is_selected(cx, generation)? {
        return Err(complete_cli_error(
            "footprint",
            "selection changed during measurement",
        ));
    }
    Ok(report)
}

pub(super) fn complete_cli_error(field: &str, reason: &str) -> SearchError {
    SearchError::InvalidConfig {
        field: format!("complete_generation.{field}"),
        value: String::new(),
        reason: reason.to_owned(),
    }
}

#[cfg(all(test, unix))]
mod diagnostic_retention_tests {
    use super::*;
    use crate::output_schema::{
        OutputError, decode_envelope_toon, output_error_from, reported_output_error,
    };
    use crate::{CliInput, FsfsConfig};
    use asupersync::test_utils::run_test_with_cx;

    fn diagnostic_runtime(root: &Path, command: CliCommand) -> FsfsRuntime {
        let mut config = FsfsConfig::default();
        "{index_dir}/catalog.sqlite".clone_into(&mut config.storage.db_path);
        config.indexing.model_dir = root.join("missing-models").display().to_string();
        "unavailable-diagnostic-model".clone_into(&mut config.indexing.quality_model);
        let input = CliInput {
            command,
            index_dir: Some(root.to_path_buf()),
            format: OutputFormat::Json,
            ..CliInput::default()
        };
        let mut runtime = FsfsRuntime::new(config).with_cli_input(input);
        runtime.generation_retention = GenerationRetention::Collect;
        runtime
    }

    // These bundles exercise the real publication/pinning/retention protocol
    // without requiring engine artifacts or downloading an embedding model.
    fn publish_bundle(store: &CompleteGenerationStore, cx: &Cx) -> PublishedGeneration {
        let build = store.begin(cx).unwrap();
        fs::write(build.path().join("diagnostic-artifact"), "retained bytes").unwrap();
        require_durable_publication(build.publish(cx, |_, _| Ok(())).unwrap()).unwrap()
    }

    fn assert_emitted_admission_error(
        runtime: &FsfsRuntime,
        cx: &Cx,
        root: &Path,
        state_code: &str,
    ) -> OutputError {
        let original = runtime
            .open_complete_generation_diagnostics(cx, root)
            .err()
            .expect("the fixture must refuse admission");
        let original = output_error_from(&original);
        let mut bytes = Vec::new();
        let reported = runtime
            .open_complete_generation_diagnostics_with_error_writer(cx, root, &mut bytes)
            .err()
            .expect("the command must retain the admission failure");
        let error = reported_output_error(&reported).expect("the error must own its output");
        assert_eq!(error.code, original.code);
        assert_eq!(error.message, original.message);
        assert_eq!(error.field, original.field);
        assert_eq!(error.exit_code, original.exit_code);
        let plan = error
            .recovery_plan
            .as_ref()
            .expect("canonical recovery plan");
        assert_eq!(plan["state_code"], state_code);
        assert_eq!(plan["semantic_available"], false);
        assert_eq!(plan["provenance"], "unavailable");
        serde_json::from_value::<frankensearch_core::recovery_plan::UntrustedRecoveryPlan>(
            plan.clone(),
        )
        .unwrap();
        assert!(!error.suggestion.as_deref().unwrap().contains("--force"));
        assert!(error.context.as_deref().unwrap().contains(state_code));
        assert!(!error.context.as_deref().unwrap().contains("--force"));
        let text = String::from_utf8(bytes).unwrap();
        match runtime.cli_input.format {
            OutputFormat::Json | OutputFormat::Jsonl | OutputFormat::Toon => {
                let envelope: OutputEnvelope<()> = if runtime.cli_input.format == OutputFormat::Toon
                {
                    decode_envelope_toon(&text).unwrap()
                } else {
                    serde_json::from_str(&text).unwrap()
                };
                assert!(!envelope.ok);
                assert!(envelope.data.is_none());
                assert_eq!(envelope.error.as_ref(), Some(error));
                assert_eq!(
                    envelope.meta.command,
                    if runtime.cli_input.command == CliCommand::Status {
                        "status"
                    } else {
                        "doctor"
                    }
                );
                if runtime.cli_input.format == OutputFormat::Jsonl {
                    assert_eq!(text.lines().count(), 1);
                }
            }
            OutputFormat::Table => {
                assert_eq!(text.matches("error: [").count(), 1);
                assert!(text.contains(&error.code));
                assert!(text.contains(state_code));
                assert!(text.contains(error.suggestion.as_deref().unwrap()));
            }
            OutputFormat::Csv => {
                assert!(text.starts_with("ok,error_code,error_message,"));
                assert_eq!(text.lines().filter(|line| !line.is_empty()).count(), 2);
                assert!(text.contains(&error.code));
                assert!(text.contains(state_code));
            }
        }
        assert!(!text.contains("--force"));
        error.clone()
    }

    #[test]
    fn footprint_rejects_incomplete_inventory_and_superseded_pin() {
        run_test_with_cx(|cx| async move {
            let root = tempfile::tempdir().unwrap();
            let cache = tempfile::tempdir().unwrap();
            let store = CompleteGenerationStore::create(&cx, root.path()).unwrap();
            let incomplete = publish_bundle(&store, &cx);
            assert!(measure_footprint(&cx, &store, &incomplete, cache.path()).is_err());

            let build = store.begin(&cx).unwrap();
            for file in [
                FSFS_SENTINEL_FILE,
                super::super::FSFS_VECTOR_MANIFEST_FILE,
                super::super::FSFS_LEXICAL_MANIFEST_FILE,
            ] {
                let path = build.path().join(file);
                fs::create_dir_all(path.parent().unwrap()).unwrap();
                fs::write(path, "abc").unwrap();
            }
            let pin =
                require_durable_publication(build.publish(&cx, |_, _| Ok(())).unwrap()).unwrap();
            let report = measure_footprint(&cx, &store, &pin, cache.path()).unwrap();
            assert_eq!(report.measurements[2].bytes, 9);
            assert_eq!(report.measurements[3].bytes, 0);
            assert!(measure_footprint(&cx, &store, &pin, root.path()).is_err());
            let successor = publish_bundle(&store, &cx);
            let error = measure_footprint(&cx, &store, &pin, cache.path()).unwrap_err();
            assert!(error.to_string().contains("selection changed"));
            assert!(store.is_selected(&cx, &successor).unwrap());
        });
    }

    #[test]
    fn diagnostics_emit_canonical_corruption_recovery_in_every_format() {
        run_test_with_cx(|cx| async move {
            let root = tempfile::tempdir().unwrap();
            let store = CompleteGenerationStore::create(&cx, root.path()).unwrap();
            let selected = publish_bundle(&store, &cx);
            let artifact = selected.path().join("diagnostic-artifact");
            let pointer = fs::read(root.path().join(COMPLETE_GENERATION_POINTER)).unwrap();
            fs::write(&artifact, "corrupt").unwrap();
            for command in [CliCommand::Status, CliCommand::Doctor] {
                for format in [
                    OutputFormat::Json,
                    OutputFormat::Jsonl,
                    OutputFormat::Toon,
                    OutputFormat::Table,
                    OutputFormat::Csv,
                ] {
                    let mut runtime = diagnostic_runtime(root.path(), command);
                    runtime.cli_input.format = format;
                    let error = assert_emitted_admission_error(
                        &runtime,
                        &cx,
                        root.path(),
                        "recovery.state.manifest_unsafe",
                    );
                    let plan = error.recovery_plan.unwrap();
                    assert_eq!(plan["action"]["code"], "recovery.action.reindex_full");
                    assert_eq!(plan["action"]["argv"], serde_json::json!([]));
                    assert!(
                        !plan["action"]["prerequisites"]
                            .as_array()
                            .unwrap()
                            .is_empty()
                    );
                    assert_eq!(fs::read_to_string(&artifact).unwrap(), "corrupt");
                    assert_eq!(
                        fs::read(root.path().join(COMPLETE_GENERATION_POINTER)).unwrap(),
                        pointer
                    );
                    assert!(!root.path().join("catalog.sqlite").exists());
                    assert!(!root.path().join("missing-models").exists());
                }
            }
        });
    }

    #[test]
    fn diagnostics_distinguish_missing_artifacts_from_unproven_readiness() {
        run_test_with_cx(|cx| async move {
            for (missing, state_code) in [
                ("diagnostic-artifact", "recovery.state.manifest_unsafe"),
                (
                    COMPLETE_GENERATION_MANIFEST,
                    "recovery.state.readiness_unproven",
                ),
            ] {
                let root = tempfile::tempdir().unwrap();
                let store = CompleteGenerationStore::create(&cx, root.path()).unwrap();
                let selected = publish_bundle(&store, &cx);
                let missing = selected.path().join(missing);
                let saved = root.path().join("saved-artifact");
                let pointer = fs::read(root.path().join(COMPLETE_GENERATION_POINTER)).unwrap();
                fs::rename(&missing, &saved).unwrap();
                let saved_bytes = fs::read(&saved).unwrap();
                for command in [CliCommand::Status, CliCommand::Doctor] {
                    let runtime = diagnostic_runtime(root.path(), command);
                    assert_emitted_admission_error(&runtime, &cx, root.path(), state_code);
                    assert!(!missing.exists());
                    assert_eq!(fs::read(&saved).unwrap(), saved_bytes);
                    assert_eq!(
                        fs::read(root.path().join(COMPLETE_GENERATION_POINTER)).unwrap(),
                        pointer
                    );
                    assert!(!root.path().join("missing-models").exists());
                }
                fs::rename(&saved, &missing).unwrap();
                assert_eq!(store.active(&cx).unwrap(), Some(selected));
            }
        });
    }

    #[test]
    fn diagnostics_do_not_repair_a_malformed_selection_during_reporting() {
        run_test_with_cx(|cx| async move {
            let root = tempfile::tempdir().unwrap();
            let store = CompleteGenerationStore::create(&cx, root.path()).unwrap();
            let selected = publish_bundle(&store, &cx);
            let pointer_path = root.path().join(COMPLETE_GENERATION_POINTER);
            let pointer = fs::read(&pointer_path).unwrap();
            fs::write(&pointer_path, "invalid selection").unwrap();
            for command in [CliCommand::Status, CliCommand::Doctor] {
                let runtime = diagnostic_runtime(root.path(), command);
                assert_emitted_admission_error(
                    &runtime,
                    &cx,
                    root.path(),
                    "recovery.state.manifest_unsafe",
                );
                assert_eq!(
                    fs::read_to_string(&pointer_path).unwrap(),
                    "invalid selection"
                );
                assert_eq!(
                    fs::read_to_string(selected.path().join("diagnostic-artifact")).unwrap(),
                    "retained bytes"
                );
                assert!(!root.path().join("missing-models").exists());
            }
            fs::write(&pointer_path, pointer).unwrap();
            assert_eq!(store.active(&cx).unwrap(), Some(selected));
        });
    }

    #[test]
    fn diagnostics_preserve_cancellation_without_claiming_corruption() {
        run_test_with_cx(|cx| async move {
            let root = tempfile::tempdir().unwrap();
            let store = CompleteGenerationStore::create(&cx, root.path()).unwrap();
            let selected = publish_bundle(&store, &cx);
            let pointer = fs::read(root.path().join(COMPLETE_GENERATION_POINTER)).unwrap();
            cx.set_cancel_requested(true);
            for command in [CliCommand::Status, CliCommand::Doctor] {
                let runtime = diagnostic_runtime(root.path(), command);
                let error = assert_emitted_admission_error(
                    &runtime,
                    &cx,
                    root.path(),
                    "recovery.state.readiness_unproven",
                );
                assert_eq!(error.code, "cancelled");
                let plan = error.recovery_plan.unwrap();
                assert_eq!(plan["action"]["code"], "recovery.action.inspect_readiness");
                assert_eq!(plan["action"]["potentially_destructive"], false);
            }
            cx.set_cancel_requested(false);
            let runtime = diagnostic_runtime(root.path(), CliCommand::Doctor);
            let mut output = Vec::new();
            let reader = runtime
                .open_complete_generation_diagnostics_with_error_writer(
                    &cx,
                    root.path(),
                    &mut output,
                )
                .unwrap();
            assert!(output.is_empty());
            assert_eq!(reader.generation.as_ref(), Some(&selected));
            assert_eq!(
                fs::read(root.path().join(COMPLETE_GENERATION_POINTER)).unwrap(),
                pointer
            );
            assert!(!root.path().join("missing-models").exists());
        });
    }

    #[test]
    fn diagnostics_keep_output_ownership_after_a_partial_write_or_flush_failure() {
        struct FailingWriter {
            bytes: Vec<u8>,
            limit: usize,
            failed: bool,
        }
        impl Write for FailingWriter {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                assert!(
                    !self.failed,
                    "failed output must never receive another record"
                );
                if self.bytes.len() == self.limit {
                    self.failed = true;
                    return Err(std::io::Error::from(ErrorKind::BrokenPipe));
                }
                let length = bytes.len().min(self.limit - self.bytes.len());
                self.bytes.extend_from_slice(&bytes[..length]);
                Ok(length)
            }

            fn flush(&mut self) -> std::io::Result<()> {
                assert!(!self.failed, "failed output must not be flushed");
                self.failed = true;
                Err(std::io::Error::from(ErrorKind::BrokenPipe))
            }
        }

        run_test_with_cx(|cx| async move {
            let root = tempfile::tempdir().unwrap();
            let store = CompleteGenerationStore::create(&cx, root.path()).unwrap();
            let selected = publish_bundle(&store, &cx);
            fs::write(selected.path().join("diagnostic-artifact"), "corrupt").unwrap();
            let runtime = diagnostic_runtime(root.path(), CliCommand::Doctor);
            let original = runtime
                .open_complete_generation_diagnostics(&cx, root.path())
                .err()
                .unwrap();
            let original = output_error_from(&original);
            for limit in [17, usize::MAX] {
                let mut writer = FailingWriter {
                    bytes: Vec::new(),
                    limit,
                    failed: false,
                };
                let reported = runtime
                    .open_complete_generation_diagnostics_with_error_writer(
                        &cx,
                        root.path(),
                        &mut writer,
                    )
                    .err()
                    .unwrap();
                assert!(writer.failed);
                let error = reported_output_error(&reported).unwrap();
                assert_eq!(error.code, original.code);
                assert_eq!(error.exit_code, original.exit_code);
                assert_eq!(
                    error.recovery_plan.as_ref().unwrap()["state_code"],
                    "recovery.state.manifest_unsafe"
                );
                if limit == usize::MAX {
                    let envelope: OutputEnvelope<()> =
                        serde_json::from_slice(&writer.bytes).unwrap();
                    assert_eq!(envelope.error.as_ref(), Some(error));
                } else {
                    assert_eq!(writer.bytes.len(), limit);
                }
            }
        });
    }

    #[test]
    fn diagnostics_pin_one_bundle_until_the_reader_is_dropped() {
        run_test_with_cx(|cx| async move {
            for command in [CliCommand::Status, CliCommand::Doctor, CliCommand::Tui] {
                let root = tempfile::tempdir().unwrap();
                let store = CompleteGenerationStore::create(&cx, root.path()).unwrap();
                let old = publish_bundle(&store, &cx);
                let old_id = old.id().to_owned();
                let old_path = old.path().to_path_buf();
                drop(old);
                let runtime = diagnostic_runtime(root.path(), command);
                let reader = runtime
                    .open_complete_generation_diagnostics(&cx, root.path())
                    .unwrap();
                assert_eq!(reader.runtime.cli_input.command, command);
                assert_eq!(
                    reader.runtime.cli_input.index_dir.as_deref(),
                    Some(old_path.as_path())
                );
                assert_eq!(runtime.cli_input.index_dir.as_deref(), Some(root.path()));
                drop(publish_bundle(&store, &cx));
                let current = publish_bundle(&store, &cx);
                let report = store.collect_retained(&cx, 0).unwrap();
                assert_eq!(report.pinned, std::slice::from_ref(&old_id));
                assert_eq!(report.removed.len(), 1);
                assert_eq!(
                    fs::read_to_string(old_path.join("diagnostic-artifact")).unwrap(),
                    "retained bytes"
                );
                assert_eq!(reader.generation.as_ref().unwrap().id(), old_id);
                assert!(!root.path().join("missing-models").exists());

                drop(reader);
                assert_eq!(store.collect_retained(&cx, 0).unwrap().removed, [old_id]);
                assert!(!old_path.exists());
                assert_eq!(store.active(&cx).unwrap(), Some(current));
            }
        });
    }

    #[test]
    fn diagnostics_preserve_unpublished_store_fallback_without_loading_models() {
        run_test_with_cx(|cx| async move {
            let root = tempfile::tempdir().unwrap();
            let store = CompleteGenerationStore::create(&cx, root.path()).unwrap();
            let build = store.begin(&cx).unwrap();
            let abandoned = build.path().to_path_buf();
            drop(build);
            for command in [CliCommand::Status, CliCommand::Doctor] {
                let runtime = diagnostic_runtime(root.path(), command);
                let reader = runtime
                    .open_complete_generation_diagnostics(&cx, root.path())
                    .unwrap();
                assert!(reader.generation.is_none());
                assert_eq!(
                    reader.runtime.cli_input.index_dir.as_deref(),
                    Some(root.path())
                );
                assert!(abandoned.is_dir());
                assert!(!root.path().join("missing-models").exists());
                assert!(!root.path().join(COMPLETE_GENERATION_POINTER).exists());
            }
            let tui = diagnostic_runtime(root.path(), CliCommand::Tui);
            assert!(matches!(
                tui.run_complete_generation_tui_status(&cx, root.path()),
                Err(SearchError::InvalidConfig { field, .. })
                    if field == "complete_generation.selection"
            ));
            assert!(abandoned.is_dir());
        });
    }

    #[test]
    fn surviving_activation_history_keeps_missing_selection_off_the_legacy_route() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let root = directory.path().join("store");
            let store = CompleteGenerationStore::create(&cx, &root).unwrap();
            let selected = publish_bundle(&store, &cx);
            let pointer = root.join(COMPLETE_GENERATION_POINTER);
            let saved = directory.path().join("saved-selection");
            fs::rename(&pointer, &saved).unwrap();

            // A pure complete store must not report a healthy first-run absence.
            for command in [CliCommand::Status, CliCommand::Doctor] {
                let runtime = diagnostic_runtime(&root, command);
                let error = assert_emitted_admission_error(
                    &runtime,
                    &cx,
                    &root,
                    "recovery.state.readiness_unproven",
                );
                assert_eq!(
                    error.field.as_deref(),
                    Some("complete_generation.selection")
                );
                assert!(!pointer.exists());
            }

            // Model a partial restore that also lost the bundle tree, leaving
            // the stale mutable lexical artifacts of a previous conversion.
            let generations = root.join("generations");
            let backup = directory.path().join("saved-generations");
            fs::rename(&generations, &backup).unwrap();
            fs::create_dir(root.join("lexical")).unwrap();
            for command in [
                CliCommand::Search,
                CliCommand::Serve,
                CliCommand::Daemon,
                CliCommand::AppendBatch,
                CliCommand::Delete,
                CliCommand::Status,
                CliCommand::Doctor,
            ] {
                let runtime = diagnostic_runtime(&root, command);
                assert_eq!(
                    runtime
                        .complete_generation_command_root(false)
                        .unwrap()
                        .as_deref(),
                    Some(root.as_path()),
                );
            }
            assert!(!pointer.exists());
            assert!(!generations.exists());
            fs::rename(backup, generations).unwrap();
            fs::rename(saved, pointer).unwrap();
            assert_eq!(store.active(&cx).unwrap(), Some(selected));
        });
    }

    #[test]
    fn missing_legacy_selection_with_a_sealed_v1_bundle_never_reports_an_empty_index() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let root = directory.path().join("store");
            let store = CompleteGenerationStore::create(&cx, &root).unwrap();
            let selected = publish_bundle(&store, &cx);
            let pointer = root.join(COMPLETE_GENERATION_POINTER);
            let legacy = format!(
                "FSFS-COMPLETE-GENERATION-v1\n{}\n{}\n",
                selected.id(),
                selected.manifest_sha256()
            );
            fs::write(&pointer, &legacy).unwrap();
            fs::rename(
                root.join("activation-history"),
                directory.path().join("saved-history"),
            )
            .unwrap();
            assert_eq!(store.active(&cx).unwrap(), Some(selected.clone()));
            fs::rename(&pointer, directory.path().join("saved-selection")).unwrap();
            for command in [CliCommand::Status, CliCommand::Doctor] {
                let runtime = diagnostic_runtime(&root, command);
                assert_emitted_admission_error(
                    &runtime,
                    &cx,
                    &root,
                    "recovery.state.readiness_unproven",
                );
                assert!(!pointer.exists());
                assert!(selected.path().join(COMPLETE_GENERATION_MANIFEST).is_file());
            }
        });
    }

    #[test]
    fn diagnostics_refuse_stale_legacy_root_without_complete_selection() {
        run_test_with_cx(|cx| async move {
            let root = tempfile::tempdir().unwrap();
            let store = CompleteGenerationStore::create(&cx, root.path()).unwrap();
            let build = store.begin(&cx).unwrap();
            drop(build);
            let runtime = diagnostic_runtime(root.path(), CliCommand::Status);
            let sentinel = super::super::IndexSentinel {
                schema_version: 1,
                generation_complete: true,
                generated_at_ms: 1,
                command: "index".to_owned(),
                target_root: root.path().display().to_string(),
                index_root: root.path().display().to_string(),
                discovered_files: 1,
                indexed_files: 1,
                skipped_files: 0,
                reason_codes: Vec::new(),
                total_canonical_bytes: 1,
                source_hash_hex: "stale-legacy".to_owned(),
                fast_window_max_per_file: 1,
            };
            runtime
                .write_index_sentinel(root.path(), &sentinel)
                .unwrap();
            assert!(matches!(
                runtime.open_complete_generation_diagnostics(&cx, root.path()),
                Err(SearchError::InvalidConfig { field, .. })
                    if field == "complete_generation.selection"
            ));
            assert!(!root.path().join(COMPLETE_GENERATION_POINTER).exists());
        });
    }

    #[test]
    fn diagnostics_refuse_corruption_and_cancellation_without_fallback() {
        run_test_with_cx(|cx| async move {
            let root = tempfile::tempdir().unwrap();
            let store = CompleteGenerationStore::create(&cx, root.path()).unwrap();
            let selected = publish_bundle(&store, &cx);
            let artifact = selected.path().join("diagnostic-artifact");
            let pointer = fs::read(root.path().join(COMPLETE_GENERATION_POINTER)).unwrap();
            let mut runtime = diagnostic_runtime(root.path(), CliCommand::Doctor);
            runtime.cli_input.format = OutputFormat::Table;
            fs::write(&artifact, "corrupt").unwrap();
            assert!(matches!(
                runtime.open_complete_generation_diagnostics(&cx, root.path()),
                Err(SearchError::IndexCorrupted { .. })
            ));
            let reported = runtime
                .run_mode_with_complete_generations(&cx, InterfaceMode::Cli, None, false)
                .await
                .unwrap_err();
            assert_eq!(
                reported_output_error(&reported)
                    .unwrap()
                    .recovery_plan
                    .as_ref()
                    .unwrap()["state_code"],
                "recovery.state.manifest_unsafe"
            );
            assert_eq!(fs::read_to_string(&artifact).unwrap(), "corrupt");
            fs::write(&artifact, "retained bytes").unwrap();
            cx.set_cancel_requested(true);
            assert!(matches!(
                runtime.open_complete_generation_diagnostics(&cx, root.path()),
                Err(SearchError::Cancelled { .. })
            ));
            let reported = runtime
                .run_mode_with_complete_generations(&cx, InterfaceMode::Cli, None, false)
                .await
                .unwrap_err();
            assert_eq!(
                reported_output_error(&reported)
                    .unwrap()
                    .recovery_plan
                    .as_ref()
                    .unwrap()["state_code"],
                "recovery.state.readiness_unproven"
            );
            cx.set_cancel_requested(false);
            assert_eq!(
                fs::read(root.path().join(COMPLETE_GENERATION_POINTER)).unwrap(),
                pointer
            );
            assert_eq!(store.active(&cx).unwrap(), Some(selected));
            assert!(!root.path().join("missing-models").exists());
        });
    }

    #[test]
    fn diagnostics_release_the_pin_when_inspection_returns_an_error() {
        run_test_with_cx(|cx| async move {
            let root = tempfile::tempdir().unwrap();
            let store = CompleteGenerationStore::create(&cx, root.path()).unwrap();
            let old_id = publish_bundle(&store, &cx).id().to_owned();
            let runtime = diagnostic_runtime(root.path(), CliCommand::Status);
            let result: SearchResult<()> = (|| {
                let reader = runtime.open_complete_generation_diagnostics(&cx, root.path())?;
                drop(publish_bundle(&store, &cx));
                assert_eq!(
                    store.collect_retained(&cx, 0)?.pinned,
                    std::slice::from_ref(&old_id)
                );
                assert_eq!(reader.generation.as_ref().unwrap().id(), old_id);
                Err(complete_cli_error(
                    "diagnostic_test",
                    "injected inspection failure",
                ))
            })();
            assert!(matches!(result, Err(SearchError::InvalidConfig { .. })));
            assert_eq!(store.collect_retained(&cx, 0).unwrap().removed, [old_id]);
        });
    }

    #[test]
    fn partial_retention_failure_does_not_claim_every_generation_was_kept() {
        run_test_with_cx(|cx| async move {
            let root = tempfile::tempdir().unwrap();
            let store = CompleteGenerationStore::create(&cx, root.path()).unwrap();
            let first = publish_bundle(&store, &cx).path().to_path_buf();
            let second = publish_bundle(&store, &cx);
            let second_id = second.id().to_owned();
            let second_path = second.path().to_path_buf();
            drop(second);
            for _ in 0..RETAINED_PREDECESSORS {
                drop(publish_bundle(&store, &cx));
            }
            let selected = publish_bundle(&store, &cx);
            let pointer = fs::read(root.path().join(COMPLETE_GENERATION_POINTER)).unwrap();
            // Fault only the second reclaimable pin. The first removal must
            // succeed before the second is refused by the no-follow open.
            let pin = root.path().join("readers").join(format!("{second_id}.pin"));
            let saved = root.path().join("saved-reader-pin");
            fs::rename(&pin, &saved).unwrap();
            std::os::unix::fs::symlink(&saved, &pin).unwrap();
            let mut runtime = diagnostic_runtime(root.path(), CliCommand::Index);
            let outcome = runtime.retire_superseded_generations(&cx, root.path());
            assert!(matches!(&outcome, RetentionOutcome::Failed { .. }));
            assert!(!first.exists(), "collection really made partial progress");
            assert!(second_path.is_dir());
            assert!(outcome.summary().contains("may be partially applied"));
            assert_eq!(outcome.to_json()["partial_collection_possible"], true);

            let mut output = Vec::new();
            runtime
                .emit_complete_generation_receipt(
                    root.path(),
                    &selected,
                    "index",
                    &outcome,
                    None,
                    &mut output,
                )
                .unwrap();
            let receipt: serde_json::Value = serde_json::from_slice(&output).unwrap();
            assert_eq!(receipt["ok"], true);
            assert_eq!(receipt["data"]["publication"], "durable");
            assert_eq!(receipt["data"]["generation_id"], selected.id());
            assert_eq!(
                receipt["data"]["retention"]["partial_collection_possible"],
                true
            );
            assert!(receipt["data"]["retention"]["error"].is_string());
            runtime.cli_input.format = OutputFormat::Table;
            output.clear();
            runtime
                .emit_complete_generation_receipt(
                    root.path(),
                    &selected,
                    "index",
                    &outcome,
                    None,
                    &mut output,
                )
                .unwrap();
            let text = String::from_utf8(output).unwrap();
            assert!(text.contains("durable"));
            assert!(text.contains("may be partially applied"));
            assert!(!text.contains("every generation kept"));
            assert_eq!(
                fs::read(root.path().join(COMPLETE_GENERATION_POINTER)).unwrap(),
                pointer
            );
            assert_eq!(store.active(&cx).unwrap(), Some(selected.clone()));
            // Repair only the injected fault and verify the next pass can
            // finish cleanup; the prior failure released its publication lease.
            fs::rename(&saved, &pin).unwrap();
            let retry = runtime.retire_superseded_generations(&cx, root.path());
            assert!(matches!(retry, RetentionOutcome::Collected(report)
                if report.removed == [second_id]));
            assert_eq!(store.active(&cx).unwrap(), Some(selected));
        });
    }

    #[test]
    fn only_a_requested_stop_turns_a_cancelled_command_into_a_clean_exit() {
        use crate::ShutdownReason;

        let cancelled = || -> SearchResult<()> {
            Err(SearchError::Cancelled {
                phase: "fsfs.complete_generation.search".to_owned(),
                reason: "retained-generation search cancelled".to_owned(),
            })
        };
        let coordinator = |reason: Option<ShutdownReason>| {
            let coordinator = ShutdownCoordinator::new();
            if let Some(reason) = reason {
                coordinator.request_shutdown(reason);
            }
            coordinator
        };
        for reason in [ShutdownReason::Signal(15), ShutdownReason::UserRequest] {
            let stopping = coordinator(Some(reason));
            assert!(graceful_stop(cancelled(), Some(&stopping)).is_ok());
            // A real failure during shutdown is still reported.
            let failure = complete_cli_error("watch", "injected failure");
            assert!(graceful_stop(Err(failure), Some(&stopping)).is_err());
        }
        let failed = coordinator(Some(ShutdownReason::Error("pressure".to_owned())));
        let running = coordinator(None);
        for shutdown in [None, Some(&running), Some(&failed)] {
            assert!(matches!(
                graceful_stop(cancelled(), shutdown),
                Err(SearchError::Cancelled { .. })
            ));
        }
        let forced = coordinator(None);
        forced.process_signal_for_test(15);
        forced.process_signal_for_test(15);
        assert!(forced.is_force_exit_requested());
        assert!(graceful_stop(cancelled(), Some(&forced)).is_err());
    }

    #[test]
    fn retention_failure_receipts_distinguish_collect_from_read_only_modes() {
        for mode in [
            GenerationRetention::Collect,
            GenerationRetention::Report,
            GenerationRetention::Off,
        ] {
            let outcome = RetentionOutcome::Failed {
                mode,
                error: "injected failure".to_owned(),
            };
            let partial = mode == GenerationRetention::Collect;
            let receipt = outcome.to_json();
            assert_eq!(receipt["mode"], mode.as_str());
            assert_eq!(receipt["error"], "injected failure");
            assert_eq!(receipt["partial_collection_possible"], partial);
            assert_eq!(
                outcome.summary().contains("no generations removed"),
                !partial
            );
        }
    }
}

#[cfg(all(test, unix, not(feature = "embedded-models")))]
mod tests {
    #[cfg(feature = "semantic-support")]
    use super::super::{
        DashboardSearchStage, SearchDashboardState, SearchExecutionMode, set_test_fast_embedder,
        set_test_quality_embedder, test_fast_embedder_override, test_quality_embedder_override,
    };
    use super::super::{
        FSFS_COMPLETE_EXPLAIN_SESSION_FILE, INDEXING_CHECKPOINT_SCHEMA_VERSION, IndexSentinel,
        IndexingCheckpoint, write_indexing_checkpoint,
    };
    use super::*;
    use crate::output_schema::SearchHitPayload;
    #[cfg(feature = "semantic-support")]
    use crate::output_schema::SearchOutputPhase;
    use crate::stream_protocol::StreamFrame;
    use crate::{CliInput, FsfsConfig};
    use asupersync::test_utils::run_test_with_cx;
    #[cfg(feature = "semantic-support")]
    use frankensearch_core::{Embedder, EmbeddingIdentityBundleV1, ModelCategory, SearchFuture};
    use std::collections::BTreeMap;
    #[cfg(feature = "semantic-support")]
    use std::sync::Arc;

    fn fixture(parent: &Path) -> (FsfsRuntime, PathBuf, PathBuf) {
        fixture_with_source(parent, parent.join("source"))
    }

    fn fixture_with_source(parent: &Path, source: PathBuf) -> (FsfsRuntime, PathBuf, PathBuf) {
        let root = parent.join("store");
        fs::create_dir(&source).unwrap();
        fs::write(source.join("alpha.md"), "sharedtoken alpha document").unwrap();
        let mut config = FsfsConfig::default();
        "{index_dir}/catalog.sqlite".clone_into(&mut config.storage.db_path);
        config.indexing.offline = true;
        config.indexing.quality_model.clear();
        config.search.fast_only = true;
        config.search.rerank = false;
        let input = CliInput {
            command: CliCommand::Index,
            target_path: Some(source.clone()),
            index_dir: Some(root.clone()),
            format: OutputFormat::Json,
            quiet: true,
            ..CliInput::default()
        };
        (FsfsRuntime::new(config).with_cli_input(input), source, root)
    }

    fn search_runtime(runtime: &FsfsRuntime) -> FsfsRuntime {
        let mut input = runtime.cli_input.clone();
        input.command = CliCommand::Search;
        input.query = Some("sharedtoken".to_owned());
        input.daemon = false;
        runtime.clone().with_cli_input(input)
    }

    #[cfg(feature = "semantic-support")]
    #[allow(clippy::future_not_send)]
    async fn search_under_override(
        runtime: &FsfsRuntime,
        cx: &Cx,
        root: &Path,
        mode: crate::config::DegradationOverrideMode,
    ) -> SearchResult<serde_json::Value> {
        let mut search = search_runtime(runtime);
        search.config.pressure.degradation_override = mode;
        let mut output = Vec::new();
        Box::pin(search.run_complete_generation_search_with_writer(cx, root, &mut output)).await?;
        Ok(serde_json::from_slice(&output).unwrap())
    }

    async fn publish(runtime: &FsfsRuntime, cx: &Cx, root: &Path) -> serde_json::Value {
        let mut output = Vec::new();
        runtime
            .run_complete_generation_index_with_writer(cx, root, &mut output)
            .await
            .unwrap();
        let receipt: serde_json::Value = serde_json::from_slice(&output).unwrap();
        assert_eq!(receipt["ok"], true);
        assert_eq!(receipt["data"]["publication"], "durable");
        receipt
    }

    fn sealed_inventory(root: &Path) -> BTreeMap<PathBuf, Option<Vec<u8>>> {
        let mut entries = BTreeMap::new();
        let mut pending = vec![root.to_path_buf()];
        while let Some(directory) = pending.pop() {
            for entry in fs::read_dir(directory).unwrap() {
                let entry = entry.unwrap();
                let path = entry.path();
                let relative = path.strip_prefix(root).unwrap().to_path_buf();
                if entry.file_type().unwrap().is_dir() {
                    entries.insert(relative, None);
                    pending.push(path);
                } else {
                    entries.insert(relative, Some(fs::read(path).unwrap()));
                }
            }
        }
        entries
    }

    // Deterministic, independently identified semantic fixtures exercise the
    // real dashboard's stage routing; they make no model-quality claim.
    #[cfg(feature = "semantic-support")]
    struct DashboardEmbedder {
        identity: EmbeddingIdentityBundleV1,
        category: ModelCategory,
        recorded_texts: Option<Arc<std::sync::Mutex<Vec<String>>>>,
    }

    #[cfg(feature = "semantic-support")]
    impl Embedder for DashboardEmbedder {
        fn identity(&self) -> SearchResult<&EmbeddingIdentityBundleV1> {
            Ok(&self.identity)
        }

        fn embed<'a>(&'a self, _cx: &'a Cx, text: &'a str) -> SearchFuture<'a, Vec<f32>> {
            if let Some(recorded) = &self.recorded_texts {
                recorded.lock().unwrap().push(text.to_owned());
            }
            Box::pin(async { Ok(vec![1.0, 0.0, 0.0]) })
        }

        fn dimension(&self) -> usize {
            3
        }

        fn id(&self) -> &str {
            &self.identity.space.logical_model_id
        }

        fn model_name(&self) -> &str {
            self.id()
        }

        fn is_semantic(&self) -> bool {
            true
        }

        fn category(&self) -> ModelCategory {
            self.category
        }
    }

    #[cfg(feature = "semantic-support")]
    struct RestoreDashboardEmbedders {
        fast: Option<Arc<dyn Embedder>>,
        quality: Option<Arc<dyn Embedder>>,
    }

    #[cfg(feature = "semantic-support")]
    impl RestoreDashboardEmbedders {
        fn install() -> Self {
            let previous = Self {
                fast: test_fast_embedder_override(),
                quality: test_quality_embedder_override(),
            };
            set_test_fast_embedder(Some(Arc::new(DashboardEmbedder {
                identity: EmbeddingIdentityBundleV1::explicit_test_model("dashboard-fast", 3),
                category: ModelCategory::StaticEmbedder,
                recorded_texts: None,
            })));
            set_test_quality_embedder(Some(Arc::new(DashboardEmbedder {
                identity: EmbeddingIdentityBundleV1::explicit_test_model("dashboard-quality", 3),
                category: ModelCategory::TransformerEmbedder,
                recorded_texts: None,
            })));
            previous
        }
    }

    #[cfg(feature = "semantic-support")]
    impl Drop for RestoreDashboardEmbedders {
        fn drop(&mut self) {
            set_test_fast_embedder(self.fast.take());
            set_test_quality_embedder(self.quality.take());
        }
    }

    #[cfg(feature = "semantic-support")]
    fn quality_dashboard_fixture(parent: &Path) -> (FsfsRuntime, PathBuf, PathBuf) {
        let (mut runtime, source, root) = fixture(parent);
        runtime.config.search.fast_only = false;
        runtime.config.search.quality_timeout_ms = 5_000;
        runtime.config.indexing.model_dir = parent.join("missing-models").display().to_string();
        "unused-invalid-fast-producer".clone_into(&mut runtime.config.indexing.fast_model);
        "all-minilm-l6-v2".clone_into(&mut runtime.config.indexing.quality_model);
        let mut input = runtime.cli_input.clone();
        input.quality_only = true;
        (runtime.with_cli_input(input), source, root)
    }

    #[cfg(feature = "semantic-support")]
    #[test]
    #[allow(clippy::too_many_lines)]
    fn complete_quality_only_tui_retains_independent_quality_across_publication() {
        let scheduler = asupersync::runtime::RuntimeBuilder::current_thread()
            .blocking_threads(0, 2)
            .build()
            .unwrap();
        scheduler.block_on(async move {
            let cx = Cx::current().expect("current-thread root installs a spawn-capable context");
            let _embedders = RestoreDashboardEmbedders::install();
            let fast_inputs = Arc::new(std::sync::Mutex::new(Vec::new()));
            let quality_inputs = Arc::new(std::sync::Mutex::new(Vec::new()));
            set_test_fast_embedder(Some(Arc::new(DashboardEmbedder {
                identity: EmbeddingIdentityBundleV1::explicit_test_model("dashboard-fast", 3),
                category: ModelCategory::StaticEmbedder,
                recorded_texts: Some(Arc::clone(&fast_inputs)),
            })));
            set_test_quality_embedder(Some(Arc::new(DashboardEmbedder {
                identity: EmbeddingIdentityBundleV1::explicit_test_model("dashboard-quality", 3),
                category: ModelCategory::TransformerEmbedder,
                recorded_texts: Some(Arc::clone(&quality_inputs)),
            })));
            let directory = tempfile::tempdir().unwrap();
            let (runtime, source, root) = quality_dashboard_fixture(directory.path());
            fs::write(source.join("alpha.md"), "original retained document").unwrap();
            fs::write(source.join("excluded.rs"), "excluded source document").unwrap();
            publish(&runtime, &cx, &root).await;
            let mut input = runtime.cli_input.clone();
            input.command = CliCommand::Tui;
            input.target_path = None;
            input.filter = Some("ext:md".to_owned());
            let dashboard = runtime.clone().with_cli_input(input);
            dashboard.validate_command_inputs(CliCommand::Tui).unwrap();
            let mut live = dashboard
                .open_live_retained_search(&cx, &root)
                .await
                .unwrap();
            assert!(live.reader.resources.vector_index.is_none());
            assert!(live.reader.resources.quality_vector_index.is_some());
            let predecessor = live.generation().clone();
            let before = sealed_inventory(predecessor.path());
            assert!(
                live.reader
                    .runtime
                    .published_generation_search_hint()
                    .unwrap()
                    .is_none(),
                "the required quality generation is present without a fast artifact"
            );
            let hint = live.reader.runtime.search_mode_hint().unwrap().unwrap();
            assert!(hint.contains("required quality model cache"));
            assert!(!hint.contains("no readable"));
            let status = live.reader.runtime.collect_status_payload().unwrap();
            let mut state = SearchDashboardState::new(status, None, 10, true);
            // No lexical match, and a single token: neither heuristic may
            // replace the explicitly requested independent quality search.
            state.query_input.set_value("meaningonly");
            state.mark_query_dirty();
            quality_inputs.lock().unwrap().clear();
            {
                let mut session = SearchDashboardSession::Retained(&mut live);
                assert!(session.begin_query(&cx, &mut state).await);
                let (runtime, resources) = session.parts();
                runtime
                    .refresh_search_dashboard_lexical(&cx, &mut state, resources)
                    .await;
                runtime
                    .refresh_search_dashboard_semantic_fast(&cx, &mut state, resources)
                    .await;
            }
            assert!(state.latest_hits().is_empty());
            assert!(state.pending_quality_refresh);
            assert_eq!(state.search_invocations, 0);
            assert!(quality_inputs.lock().unwrap().is_empty());

            fs::write(source.join("alpha.md"), "rewritten successor document").unwrap();
            fs::write(source.join("beta.md"), "additional successor document").unwrap();
            publish(&runtime, &cx, &root).await;
            quality_inputs.lock().unwrap().clear();
            {
                let mut session = SearchDashboardSession::Retained(&mut live);
                assert!(!session.refresh_idle(&cx, &mut state, false).await);
                let (runtime, resources) = session.parts();
                runtime
                    .refresh_search_dashboard_quality(&cx, &mut state, resources)
                    .await;
            }
            assert!(state.last_error.is_none(), "{:?}", state.last_error);
            assert_eq!(
                state.stage_chain,
                vec![DashboardSearchStage::SemanticQuality]
            );
            let payload = state.latest_payload().unwrap();
            assert_eq!(payload.phase, SearchOutputPhase::Initial);
            assert_eq!(payload.skip_reason.as_deref(), Some("quality_only"));
            assert_eq!(payload.hits.len(), 1);
            assert_eq!(payload.hits[0].path, "alpha.md");
            assert!(payload.hits[0].lexical_rank.is_none());
            assert!(payload.hits[0].semantic_rank.is_some());
            assert!(
                payload.hits[0]
                    .snippet
                    .as_ref()
                    .unwrap()
                    .contains("original")
            );
            let blend = payload.semantic_blend.as_ref().unwrap();
            assert!(blend.fast_embedder.is_empty());
            assert_eq!(blend.quality_embedder, "dashboard-quality");
            assert_eq!(live.generation(), &predecessor);

            // The ANSI/full-refresh route must use the same required tier,
            // while a new query can admit the complete successor atomically.
            state.query_input.set_value("another meaning");
            state.mark_query_dirty();
            {
                let mut session = SearchDashboardSession::Retained(&mut live);
                assert!(session.begin_query(&cx, &mut state).await);
                let (runtime, resources) = session.parts();
                runtime
                    .refresh_search_dashboard_full(&cx, &mut state, resources)
                    .await;
            }
            assert!(state.last_error.is_none(), "{:?}", state.last_error);
            assert_eq!(
                state.stage_chain,
                vec![DashboardSearchStage::SemanticQuality]
            );
            assert_eq!(state.latest_hits().len(), 2);
            assert_ne!(live.generation(), &predecessor);
            assert!(!state.pending_lexical_refresh);
            assert!(!state.pending_semantic_refresh);
            assert!(!state.pending_quality_refresh);
            assert_eq!(
                *quality_inputs.lock().unwrap(),
                vec!["meaningonly".to_owned(), "another meaning".to_owned()]
            );
            assert!(fast_inputs.lock().unwrap().is_empty());
            assert_eq!(sealed_inventory(predecessor.path()), before);
        });
    }

    #[cfg(feature = "semantic-support")]
    #[test]
    fn complete_quality_only_tui_refuses_fallback_and_clears_stale_hits() {
        let scheduler = asupersync::runtime::RuntimeBuilder::current_thread()
            .blocking_threads(0, 2)
            .build()
            .unwrap();
        scheduler.block_on(async move {
            let cx = Cx::current().expect("current-thread root installs a spawn-capable context");
            let _embedders = RestoreDashboardEmbedders::install();
            let directory = tempfile::tempdir().unwrap();
            let (runtime, _, root) = quality_dashboard_fixture(directory.path());
            publish(&runtime, &cx, &root).await;
            let mut reader = runtime.open_retained_search(&cx, &root).await.unwrap();
            let status = reader.runtime.collect_status_payload().unwrap();
            let mut state = SearchDashboardState::new(status, None, 10, true);
            for refusal in ["exclusion", "pressure", "cancellation"] {
                state.query_input.set_value("independent quality meaning");
                reader
                    .runtime
                    .refresh_search_dashboard_full(&cx, &mut state, &mut reader.resources)
                    .await;
                assert!(state.last_error.is_none(), "{:?}", state.last_error);
                assert_eq!(state.latest_hits().len(), 1);
                let mut rejected = reader.runtime.clone();
                match refusal {
                    "exclusion" => {
                        state.query_input.set_value("-sharedtoken");
                    }
                    "pressure" => {
                        rejected.config.pressure.degradation_override =
                            crate::config::DegradationOverrideMode::ForceLexicalOnly;
                    }
                    _ => {
                        cx.set_cancel_requested(true);
                    }
                }
                rejected
                    .refresh_search_dashboard_full(&cx, &mut state, &mut reader.resources)
                    .await;
                assert!(state.last_error.is_some(), "{refusal} must refuse");
                assert!(state.latest_hits().is_empty(), "{refusal} kept stale hits");
                assert_eq!(
                    state.stage_chain,
                    vec![DashboardSearchStage::QualitySearchFailed]
                );
            }
            state.query_input.set_value("");
            state.mark_query_dirty();
            reader
                .runtime
                .refresh_search_dashboard_lexical(&cx, &mut state, &mut reader.resources)
                .await;
            assert!(state.last_error.is_none());
            assert!(state.latest_hits().is_empty());
            assert!(!state.pending_semantic_refresh);
            assert!(!state.pending_quality_refresh);
        });
    }

    #[cfg(feature = "semantic-support")]
    #[test]
    fn complete_tui_stages_pin_vectors_lexical_and_snippets_across_publication() {
        let scheduler = asupersync::runtime::RuntimeBuilder::current_thread()
            .blocking_threads(0, 2)
            .build()
            .unwrap();
        scheduler.block_on(async move {
            let cx = Cx::current().expect("current-thread root installs a spawn-capable context");
            let _embedders = RestoreDashboardEmbedders::install();
            let directory = tempfile::tempdir().unwrap();
            let (mut runtime, source, root) = fixture(directory.path());
            runtime.config.search.fast_only = false;
            runtime.config.search.quality_timeout_ms = 5_000;
            "all-minilm-l6-v2".clone_into(&mut runtime.config.indexing.quality_model);
            fs::write(
                source.join("alpha.md"),
                "sharedtoken original document body",
            )
            .unwrap();
            publish(&runtime, &cx, &root).await;
            let mut reader = runtime.open_live_retained_search(&cx, &root).await.unwrap();
            let predecessor = reader.generation().clone();
            let before = sealed_inventory(predecessor.path());
            let status = reader.reader.runtime.collect_status_payload().unwrap();
            assert_eq!(status.index.path, predecessor.path().display().to_string());
            let mut state = SearchDashboardState::new(status, None, 10, true);
            state
                .query_input
                .set_value("how to find sharedtoken document content");
            state.mark_query_dirty();
            {
                let mut session = SearchDashboardSession::Retained(&mut reader);
                assert!(session.begin_query(&cx, &mut state).await);
                let (runtime, resources) = session.parts();
                runtime
                    .refresh_search_dashboard_lexical(&cx, &mut state, resources)
                    .await;
            }
            assert_eq!(state.stage_chain, vec![DashboardSearchStage::Lexical]);
            assert_eq!(state.latest_hits().len(), 1);
            assert_eq!(state.latest_hits()[0].path, "alpha.md");
            assert!(state.latest_hits()[0].semantic_rank.is_none());

            fs::write(
                source.join("alpha.md"),
                "sharedtoken rewritten successor body",
            )
            .unwrap();
            fs::write(source.join("beta.md"), "sharedtoken new successor document").unwrap();
            publish(&runtime, &cx, &root).await;
            let store = CompleteGenerationStore::open(&cx, &root).unwrap();
            let successor = store.active(&cx).unwrap().unwrap();
            let successor_before = sealed_inventory(successor.path());
            assert_ne!(predecessor, successor);

            assert!(state.pending_semantic_refresh);
            {
                let mut session = SearchDashboardSession::Retained(&mut reader);
                session.refresh_idle(&cx, &mut state, false).await;
                let (runtime, resources) = session.parts();
                runtime
                    .refresh_search_dashboard_semantic_fast(&cx, &mut state, resources)
                    .await;
            }
            assert!(state.last_error.is_none(), "{:?}", state.last_error);
            assert_eq!(state.latest_hits().len(), 1);
            assert!(state.latest_hits()[0].semantic_rank.is_some());
            // These test producers have no model-cache directory. Schedule the
            // quality stage explicitly, as the dashboard does for cached models.
            state.schedule_quality_refresh();
            {
                let mut session = SearchDashboardSession::Retained(&mut reader);
                session.refresh_idle(&cx, &mut state, false).await;
                let (runtime, resources) = session.parts();
                runtime
                    .refresh_search_dashboard_quality(&cx, &mut state, resources)
                    .await;
            }
            assert!(state.last_error.is_none(), "{:?}", state.last_error);
            let refined = state.latest_payload().unwrap();
            assert_eq!(refined.phase, SearchOutputPhase::Refined);
            assert_eq!(refined.hits.len(), 1);
            assert_eq!(refined.hits[0].path, "alpha.md");
            assert!(
                refined.hits[0]
                    .snippet
                    .as_ref()
                    .unwrap()
                    .contains("original")
            );
            let blend = refined.semantic_blend.as_ref().unwrap();
            assert_eq!(blend.fast_embedder, "dashboard-fast");
            assert_eq!(blend.quality_embedder, "dashboard-quality");
            assert_eq!(reader.generation(), &predecessor);

            let mut fresh = runtime.open_retained_search(&cx, &root).await.unwrap();
            let mut fresh_state = SearchDashboardState::new(
                fresh.runtime.collect_status_payload().unwrap(),
                None,
                10,
                true,
            );
            fresh_state.query_input.set_value(state.query_input.value());
            fresh
                .runtime
                .refresh_search_dashboard_full(&cx, &mut fresh_state, &mut fresh.resources)
                .await;
            assert!(
                fresh_state.last_error.is_none(),
                "{:?}",
                fresh_state.last_error
            );
            assert_eq!(fresh_state.latest_hits().len(), 2);
            assert_eq!(
                fresh_state.latest_payload().unwrap().phase,
                SearchOutputPhase::Refined
            );
            assert!(
                fresh_state
                    .latest_hits()
                    .iter()
                    .find(|hit| hit.path == "alpha.md")
                    .unwrap()
                    .snippet
                    .as_ref()
                    .unwrap()
                    .contains("rewritten")
            );

            // A new query admits the successor without reopening the dashboard.
            // The earlier lexical/fast/quality sequence still used only the
            // predecessor, including its source snippets and vector owners.
            state
                .query_input
                .set_value("how to find sharedtoken successor documents");
            state.mark_query_dirty();
            {
                let mut session = SearchDashboardSession::Retained(&mut reader);
                assert!(session.begin_query(&cx, &mut state).await);
                let (runtime, resources) = session.parts();
                runtime
                    .refresh_search_dashboard_full(&cx, &mut state, resources)
                    .await;
            }
            assert!(state.last_error.is_none(), "{:?}", state.last_error);
            assert_eq!(reader.generation(), &successor);
            assert_eq!(
                state.status_payload.index.path,
                successor.path().display().to_string()
            );
            assert_eq!(state.latest_hits().len(), 2);
            assert_eq!(
                state.latest_payload().unwrap().phase,
                SearchOutputPhase::Refined
            );
            assert!(
                state
                    .latest_hits()
                    .iter()
                    .find(|hit| hit.path == "alpha.md")
                    .unwrap()
                    .snippet
                    .as_ref()
                    .unwrap()
                    .contains("rewritten")
            );
            cx.set_cancel_requested(true);
            let error = reader
                .reader
                .runtime
                .refresh_search_dashboard_mode_with_limit(
                    &cx,
                    &mut state,
                    SearchExecutionMode::Full,
                    &mut reader.reader.resources,
                    10,
                    true,
                )
                .await
                .unwrap_err();
            assert!(matches!(error, SearchError::Cancelled { .. }));
            cx.set_cancel_requested(false);
            assert_eq!(reader.generation(), &successor);
            assert_eq!(sealed_inventory(predecessor.path()), before);
            assert_eq!(sealed_inventory(successor.path()), successor_before);
            assert!(
                FsfsRuntime::load_complete_explain_session_at_root(&root)
                    .unwrap()
                    .is_none()
            );
        });
    }

    #[test]
    fn complete_tui_next_query_refuses_unadmitted_selection_and_recovers() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let (mut runtime, source, root) = fixture(directory.path());
            runtime.config.pressure.degradation_override =
                crate::config::DegradationOverrideMode::ForceLexicalOnly;
            publish(&runtime, &cx, &root).await;
            let mut reader = runtime.open_live_retained_search(&cx, &root).await.unwrap();
            let predecessor = reader.generation().clone();
            let before = sealed_inventory(predecessor.path());
            let mut state = SearchDashboardState::new(
                reader.reader.runtime.collect_status_payload().unwrap(),
                None,
                10,
                true,
            );
            state.query_input.set_value("sharedtoken");
            {
                let mut session = SearchDashboardSession::Retained(&mut reader);
                assert!(session.begin_query(&cx, &mut state).await);
                let (runtime, resources) = session.parts();
                runtime
                    .refresh_search_dashboard_full(&cx, &mut state, resources)
                    .await;
            }
            assert_eq!(state.latest_hits().len(), 1);
            assert_eq!(state.latest_hits()[0].path, "alpha.md");
            let invocations = state.search_invocations;

            fs::write(source.join("beta.md"), "sharedtoken successor document").unwrap();
            publish(&runtime, &cx, &root).await;
            let store = CompleteGenerationStore::open(&cx, &root).unwrap();
            let successor = store.active(&cx).unwrap().unwrap();
            let successor_before = sealed_inventory(successor.path());
            let selection_path = root.join(COMPLETE_GENERATION_POINTER);
            let valid_selection = fs::read(&selection_path).unwrap();
            fs::write(&selection_path, "corrupt selection").unwrap();

            state.force_refresh_now();
            {
                let mut session = SearchDashboardSession::Retained(&mut reader);
                assert!(!session.begin_query(&cx, &mut state).await);
            }
            assert!(state.last_error.is_some());
            assert!(state.latest_hits().is_empty());
            assert!(!state.pending_lexical_refresh);
            assert!(!state.pending_semantic_refresh);
            assert!(!state.pending_quality_refresh);
            assert_eq!(state.search_invocations, invocations);
            assert_eq!(reader.generation(), &predecessor);
            assert_eq!(
                state.status_payload.index.path,
                predecessor.path().display().to_string()
            );
            // Refusing a fresh query must not damage the retained incumbent.
            // This explicit old-snapshot read is distinct from dashboard retry.
            let retained = reader.reader.search(&cx, "sharedtoken", 10).await.unwrap();
            assert_eq!(retained.last().unwrap().hits.len(), 1);
            assert_eq!(retained.last().unwrap().hits[0].path, "alpha.md");

            fs::write(&selection_path, &valid_selection).unwrap();
            state.force_refresh_now();
            cx.set_cancel_requested(true);
            {
                let mut session = SearchDashboardSession::Retained(&mut reader);
                assert!(!session.begin_query(&cx, &mut state).await);
            }
            cx.set_cancel_requested(false);
            assert!(state.last_error.is_some());
            assert!(state.latest_hits().is_empty());
            assert!(!state.pending_lexical_refresh);
            assert!(!state.pending_semantic_refresh);
            assert!(!state.pending_quality_refresh);
            assert_eq!(state.search_invocations, invocations);
            assert_eq!(reader.generation(), &predecessor);

            state.force_refresh_now();
            {
                let mut session = SearchDashboardSession::Retained(&mut reader);
                assert!(session.begin_query(&cx, &mut state).await);
                let (runtime, resources) = session.parts();
                runtime
                    .refresh_search_dashboard_full(&cx, &mut state, resources)
                    .await;
            }
            assert!(state.last_error.is_none(), "{:?}", state.last_error);
            assert_eq!(state.latest_hits().len(), 2);
            assert!(state.latest_hits().iter().any(|hit| hit.path == "beta.md"));
            assert_eq!(reader.generation(), &successor);
            assert_eq!(
                state.status_payload.index.path,
                successor.path().display().to_string()
            );
            assert_eq!(state.search_invocations, invocations + 1);
            assert_eq!(sealed_inventory(predecessor.path()), before);
            assert_eq!(sealed_inventory(successor.path()), successor_before);
            assert_eq!(fs::read(&selection_path).unwrap(), valid_selection);
            assert!(
                FsfsRuntime::load_complete_explain_session_at_root(&root)
                    .unwrap()
                    .is_none()
            );
        });
    }

    #[test]
    fn complete_tui_idle_repair_of_same_generation_resumes_the_existing_query() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let (mut runtime, _, root) = fixture(directory.path());
            runtime.config.pressure.degradation_override =
                crate::config::DegradationOverrideMode::ForceLexicalOnly;
            publish(&runtime, &cx, &root).await;
            let mut reader = runtime.open_live_retained_search(&cx, &root).await.unwrap();
            let generation = reader.generation().clone();
            let before = sealed_inventory(generation.path());
            let mut state = SearchDashboardState::new(
                reader.reader.runtime.collect_status_payload().unwrap(),
                None,
                10,
                true,
            );
            state.query_input.set_value("sharedtoken");
            {
                let mut session = SearchDashboardSession::Retained(&mut reader);
                assert!(session.begin_query(&cx, &mut state).await);
                let (runtime, resources) = session.parts();
                runtime
                    .refresh_search_dashboard_full(&cx, &mut state, resources)
                    .await;
            }
            assert_eq!(state.latest_hits().len(), 1);
            let selection_path = root.join(COMPLETE_GENERATION_POINTER);
            let valid_selection = fs::read(&selection_path).unwrap();
            fs::write(&selection_path, "corrupt selection").unwrap();
            {
                let mut session = SearchDashboardSession::Retained(&mut reader);
                assert!(!session.refresh_idle(&cx, &mut state, false).await);
            }
            assert!(state.last_error.is_some());
            assert!(state.latest_hits().is_empty());
            assert!(!state.pending_lexical_refresh);
            assert!(!state.pending_semantic_refresh);
            assert!(!state.pending_quality_refresh);
            assert_eq!(reader.generation(), &generation);

            // Repair returns exactly the already retained selection. A refresh
            // reporting "unchanged" must still recover from the earlier refusal.
            fs::write(&selection_path, &valid_selection).unwrap();
            {
                let mut session = SearchDashboardSession::Retained(&mut reader);
                assert!(!session.refresh_idle(&cx, &mut state, false).await);
                assert!(state.last_error.is_none());
                assert!(state.pending_lexical_refresh);
                assert!(state.pending_semantic_refresh);
                assert!(!state.pending_quality_refresh);
                assert!(session.begin_query(&cx, &mut state).await);
                let (runtime, resources) = session.parts();
                runtime
                    .refresh_search_dashboard_lexical(&cx, &mut state, resources)
                    .await;
            }
            assert!(state.last_error.is_none(), "{:?}", state.last_error);
            assert_eq!(state.query_input.value(), "sharedtoken");
            assert_eq!(state.latest_hits().len(), 1);
            assert_eq!(state.latest_hits()[0].path, "alpha.md");
            assert_eq!(reader.generation(), &generation);
            assert_eq!(sealed_inventory(generation.path()), before);
        });
    }

    #[test]
    fn complete_tui_idle_refresh_waits_for_query_phases_then_requeries_same_text() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let (mut runtime, source, root) = fixture(directory.path());
            runtime.config.pressure.degradation_override =
                crate::config::DegradationOverrideMode::ForceLexicalOnly;
            publish(&runtime, &cx, &root).await;
            let mut reader = runtime.open_live_retained_search(&cx, &root).await.unwrap();
            let predecessor = reader.generation().clone();
            let before = sealed_inventory(predecessor.path());
            let mut state = SearchDashboardState::new(
                reader.reader.runtime.collect_status_payload().unwrap(),
                None,
                10,
                true,
            );
            state.query_input.set_value("sharedtoken");
            state.force_refresh_now();
            {
                let mut session = SearchDashboardSession::Retained(&mut reader);
                assert!(session.begin_query(&cx, &mut state).await);
                let (runtime, resources) = session.parts();
                runtime
                    .refresh_search_dashboard_lexical(&cx, &mut state, resources)
                    .await;
            }
            assert!(state.pending_semantic_refresh);
            assert_eq!(state.latest_hits().len(), 1);

            fs::write(source.join("beta.md"), "sharedtoken successor document").unwrap();
            publish(&runtime, &cx, &root).await;
            let store = CompleteGenerationStore::open(&cx, &root).unwrap();
            let successor = store.active(&cx).unwrap().unwrap();
            let successor_before = sealed_inventory(successor.path());
            {
                let mut session = SearchDashboardSession::Retained(&mut reader);
                session.refresh_idle(&cx, &mut state, false).await;
                session.refresh_status(&mut state).unwrap();
            }
            assert_eq!(reader.generation(), &predecessor);
            assert_eq!(
                state.status_payload.index.path,
                predecessor.path().display().to_string()
            );
            assert_eq!(state.latest_hits().len(), 1);
            {
                let mut session = SearchDashboardSession::Retained(&mut reader);
                let (runtime, resources) = session.parts();
                runtime
                    .refresh_search_dashboard_semantic_fast(&cx, &mut state, resources)
                    .await;
                runtime
                    .refresh_search_dashboard_quality(&cx, &mut state, resources)
                    .await;
            }
            assert!(!state.pending_lexical_refresh);
            assert!(!state.pending_semantic_refresh);
            assert!(!state.pending_quality_refresh);
            assert_eq!(state.latest_hits().len(), 1);

            {
                let mut session = SearchDashboardSession::Retained(&mut reader);
                session.refresh_idle(&cx, &mut state, false).await;
                assert!(state.pending_lexical_refresh);
                assert!(state.pending_semantic_refresh);
                assert!(!state.pending_quality_refresh);
                assert!(session.begin_query(&cx, &mut state).await);
                let (runtime, resources) = session.parts();
                runtime
                    .refresh_search_dashboard_lexical(&cx, &mut state, resources)
                    .await;
                runtime
                    .refresh_search_dashboard_semantic_fast(&cx, &mut state, resources)
                    .await;
                runtime
                    .refresh_search_dashboard_quality(&cx, &mut state, resources)
                    .await;
            }
            assert!(state.last_error.is_none(), "{:?}", state.last_error);
            assert_eq!(reader.generation(), &successor);
            assert_eq!(state.query_input.value(), "sharedtoken");
            assert_eq!(state.latest_hits().len(), 2);
            assert!(state.latest_hits().iter().any(|hit| hit.path == "beta.md"));
            let invocations = state.search_invocations;
            {
                let mut session = SearchDashboardSession::Retained(&mut reader);
                session.refresh_idle(&cx, &mut state, false).await;
            }
            assert_eq!(state.search_invocations, invocations);
            assert!(!state.pending_lexical_refresh);
            assert!(!state.pending_semantic_refresh);
            assert!(!state.pending_quality_refresh);

            // Explicit refresh starts a new query even while the old query has
            // a delayed phase. It must replace the whole reader and stage chain.
            fs::write(
                source.join("gamma.md"),
                "sharedtoken manual refresh document",
            )
            .unwrap();
            publish(&runtime, &cx, &root).await;
            let manually_selected = store.active(&cx).unwrap().unwrap();
            state.schedule_quality_refresh();
            {
                let mut session = SearchDashboardSession::Retained(&mut reader);
                assert!(!session.refresh_idle(&cx, &mut state, false).await);
            }
            assert_eq!(reader.generation(), &successor);
            {
                let mut session = SearchDashboardSession::Retained(&mut reader);
                assert!(session.refresh_idle(&cx, &mut state, true).await);
                session.refresh_status(&mut state).unwrap();
                assert!(state.pending_lexical_refresh);
                assert!(state.pending_semantic_refresh);
                assert!(!state.pending_quality_refresh);
                assert!(session.begin_query(&cx, &mut state).await);
                let (runtime, resources) = session.parts();
                runtime
                    .refresh_search_dashboard_lexical(&cx, &mut state, resources)
                    .await;
            }
            assert_eq!(reader.generation(), &manually_selected);
            assert_eq!(state.latest_hits().len(), 3);
            assert!(state.latest_hits().iter().any(|hit| hit.path == "gamma.md"));
            assert_eq!(
                state.status_payload.index.path,
                manually_selected.path().display().to_string()
            );
            assert_eq!(sealed_inventory(predecessor.path()), before);
            assert_eq!(sealed_inventory(successor.path()), successor_before);
        });
    }

    #[test]
    fn complete_index_receipt_is_a_superset_of_the_legacy_index_receipt() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let (mut runtime, _, root) = fixture(directory.path());
            let mut legacy_input = runtime.cli_input.clone();
            legacy_input.index_dir = Some(directory.path().join("legacy"));
            let legacy = runtime
                .clone()
                .with_cli_input(legacy_input)
                .run_one_shot_index_scaffold_internal(
                    &cx,
                    CliCommand::Index,
                    |_| Ok(()),
                    false,
                    false,
                )
                .await
                .unwrap();
            let mut bytes = Vec::new();
            legacy.emit(OutputFormat::Json, 42, &mut bytes).unwrap();
            let legacy: serde_json::Value = serde_json::from_slice(&bytes).unwrap();

            let receipt = publish(&runtime, &cx, &root).await;
            assert!(receipt["meta"]["duration_ms"].is_u64());
            let data = receipt["data"].as_object().unwrap();
            for (key, value) in legacy["data"].as_object().unwrap() {
                assert!(data.contains_key(key), "complete receipt lacks {key}");
                if value.is_u64() && !matches!(key.as_str(), "index_size_bytes" | "generated_at_ms")
                {
                    assert_eq!(&data[key], value, "{key} differs from the legacy receipt");
                }
            }
            assert_eq!(data["indexed_files"], 1);
            assert!(data["index_size_bytes"].as_u64().unwrap() > 0);
            assert_eq!(data["index_root"], data["generation_path"]);

            // The table summary keeps the legacy line consumers parse, naming
            // the published generation.
            runtime.cli_input.format = OutputFormat::Table;
            runtime.cli_input.quiet = false;
            let mut output = Vec::new();
            runtime
                .run_complete_generation_index_with_writer(&cx, &root, &mut output)
                .await
                .unwrap();
            let text = String::from_utf8(output).unwrap();
            assert!(text.starts_with("Discovered 1 file(s) under "), "{text}");
            let line = text
                .lines()
                .find(|line| line.starts_with("Indexed "))
                .unwrap();
            let tokens = line.split_whitespace().collect::<Vec<_>>();
            let after = |marker: &str| {
                tokens
                    .iter()
                    .position(|token| *token == marker)
                    .and_then(|at| tokens.get(at + 1))
                    .and_then(|token| token.parse::<u64>().ok())
            };
            assert_eq!(tokens[1], "1");
            assert!(after("in").is_some(), "{line}");
            assert!(after("size").is_some_and(|bytes| bytes > 0), "{line}");
            let selected = CompleteGenerationStore::open(&cx, &root)
                .unwrap()
                .active(&cx)
                .unwrap()
                .unwrap();
            assert!(
                line.contains(&selected.path().display().to_string()),
                "{line}"
            );
        });
    }

    /// A crashed daemon, or a reboot, leaves the store-root socket with no
    /// listener. A plain search then searches in process, as when no socket
    /// exists, instead of failing until someone removes the file. A named
    /// --daemon-socket still fails closed.
    #[test]
    fn complete_search_falls_back_in_process_on_a_stale_store_socket() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir_in("/tmp").unwrap();
            let (runtime, _, root) = fixture(directory.path());
            publish(&runtime, &cx, &root).await;
            let socket = runtime.complete_generation_socket_path(&root).unwrap();
            drop(std::os::unix::net::UnixListener::bind(&socket).unwrap());
            assert!(socket.exists(), "the socket file outlives its listener");

            let mut search = search_runtime(&runtime);
            search.cli_input.daemon = true;
            let mut output = Vec::new();
            Box::pin(search.run_complete_generation_search_with_writer(&cx, &root, &mut output))
                .await
                .expect("a stale default socket falls back to in-process search");
            let envelope: serde_json::Value = serde_json::from_slice(&output).unwrap();
            assert_eq!(envelope["ok"], true);
            assert!(
                envelope["data"]["hits"]
                    .as_array()
                    .is_some_and(|hits| !hits.is_empty()),
                "{envelope}"
            );

            // Named, the same stale socket gets a daemon started on it; with
            // none starting, the search fails closed instead of in process.
            search.cli_input.daemon_socket = Some(socket.clone());
            let error = Box::pin(search.run_complete_generation_search_with_writer(
                &cx,
                &root,
                &mut Vec::new(),
            ))
            .await
            .unwrap_err();
            assert!(
                matches!(&error, SearchError::InvalidConfig { field, value, .. }
                    if field == "complete_generation.daemon_socket"
                        && *value == socket.display().to_string()),
                "{error:?}"
            );
        });
    }

    /// As on the legacy layout (`degradation_override_caps_search_and_pauses_writes`),
    /// a search runs in the mode `pressure.degradation_override` allows:
    /// lexical-only drops the semantic lane (and opens no vector tier),
    /// metadata-only and paused refuse. A build without semantic loaders runs
    /// every search lexical-only the same way.
    #[cfg(feature = "semantic-support")]
    #[test]
    fn complete_search_runs_in_the_mode_the_degradation_override_allows() {
        use crate::config::DegradationOverrideMode;

        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let (runtime, _, root) = fixture(directory.path());
            publish(&runtime, &cx, &root).await;
            let refused_by_override = |error: &SearchError| {
                matches!(error, SearchError::InvalidConfig { field, .. }
                    if field == "pressure.degradation_override")
            };

            let auto = search_under_override(&runtime, &cx, &root, DegradationOverrideMode::Auto)
                .await
                .unwrap();
            assert_ne!(auto["data"]["skip_reason"], "lexical_only", "{auto}");
            assert!(auto["data"]["vector_generation_id"].is_string(), "{auto}");
            let lexical = search_under_override(
                &runtime,
                &cx,
                &root,
                DegradationOverrideMode::ForceLexicalOnly,
            )
            .await
            .unwrap();
            assert_eq!(lexical["data"]["skip_reason"], "lexical_only", "{lexical}");
            // The lexical-only reader never opened the vector tier.
            assert!(
                lexical["data"]["vector_generation_id"].is_null(),
                "{lexical}"
            );
            let hits = lexical["data"]["hits"].as_array().unwrap();
            assert_eq!(hits.len(), 1, "{lexical}");
            assert!(
                hits.iter().all(|hit| hit
                    .get("semantic_rank")
                    .is_none_or(serde_json::Value::is_null)),
                "{lexical}"
            );
            let refused = search_under_override(
                &runtime,
                &cx,
                &root,
                DegradationOverrideMode::ForceMetadataOnly,
            )
            .await
            .unwrap_err();
            assert!(refused_by_override(&refused), "{refused:?}");

            // A paused runtime refuses admission before constructing a reader.
            let mut paused = search_runtime(&runtime);
            paused.config.pressure.degradation_override = DegradationOverrideMode::ForcePaused;
            let refused = paused.open_retained_search(&cx, &root).await.unwrap_err();
            assert!(refused_by_override(&refused), "{refused:?}");

            // An already admitted reader also applies a later search refusal.
            let mut paused_reader = search_runtime(&runtime)
                .open_retained_search(&cx, &root)
                .await
                .unwrap();
            paused_reader.runtime.config.pressure.degradation_override =
                DegradationOverrideMode::ForcePaused;
            let refused = paused_reader
                .search(&cx, "sharedtoken", 10)
                .await
                .unwrap_err();
            assert!(refused_by_override(&refused), "{refused:?}");
            let mut lexical_reader = search_runtime(&runtime);
            lexical_reader.config.pressure.degradation_override =
                DegradationOverrideMode::ForceLexicalOnly;
            let payloads = lexical_reader
                .open_retained_search(&cx, &root)
                .await
                .unwrap()
                .search(&cx, "sharedtoken", 10)
                .await
                .unwrap();
            let last = payloads.last().unwrap();
            assert_eq!(last.skip_reason.as_deref(), Some("lexical_only"));
            assert_eq!(last.hits.len(), 1);
        });
    }

    /// A build without semantic loaders publishes lexical-only generations (no
    /// vector tier). Its searches run lexical-only and serve them; `append-batch`
    /// adds keyword rows and the successor stays lexical-only; `compact` has
    /// nothing to do and publishes nothing, all as on the legacy layout. A
    /// semantic search still refuses the generation, as on the legacy layout.
    #[cfg(feature = "semantic-support")]
    #[test]
    fn complete_lexical_only_generation_serves_search_append_and_compact() {
        use crate::config::DegradationOverrideMode::{Auto, ForceLexicalOnly};

        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let (runtime, _, root) = fixture(directory.path());
            let receipt = publish(&runtime.clone().with_lexical_only_indexing(), &cx, &root).await;
            assert!(receipt["data"]["vector_generation"].is_null(), "{receipt}");
            let served = search_under_override(&runtime, &cx, &root, ForceLexicalOnly)
                .await
                .unwrap();
            assert_eq!(served["data"]["hits"][0]["path"], "alpha.md", "{served}");
            let missing = search_under_override(&runtime, &cx, &root, Auto)
                .await
                .unwrap_err();
            assert!(
                matches!(missing, SearchError::IndexNotFound { .. }),
                "{missing:?}"
            );

            let batch = directory.path().join("append.jsonl");
            fs::write(
                &batch,
                r#"{"id":"notes/kiwi.md","text":"sharedtoken kiwi birds"}"#,
            )
            .unwrap();
            let mut append = runtime.clone();
            append.cli_input.command = CliCommand::AppendBatch;
            append.cli_input.input_file = Some(batch);
            let mut output = Vec::new();
            Box::pin(append.run_complete_generation_append_batch_with_writer(
                &cx,
                &root,
                &mut output,
            ))
            .await
            .unwrap();
            let appended: serde_json::Value = serde_json::from_slice(&output).unwrap();
            assert_eq!(appended["data"]["appended"], 1, "{appended}");
            assert_eq!(appended["data"]["generation_changed"], true, "{appended}");
            let store = CompleteGenerationStore::open(&cx, &root).unwrap();
            let active = store.active(&cx).unwrap().unwrap();
            assert!(FsfsRuntime::is_lexical_only_generation(active.path()));
            let served = search_under_override(&runtime, &cx, &root, ForceLexicalOnly)
                .await
                .unwrap();
            let mut paths = served["data"]["hits"]
                .as_array()
                .unwrap()
                .iter()
                .map(|hit| hit["path"].as_str().unwrap().to_owned())
                .collect::<Vec<_>>();
            paths.sort_unstable();
            assert_eq!(paths, ["alpha.md", "notes/kiwi.md"], "{served}");

            let mut output = Vec::new();
            Box::pin(runtime.run_complete_generation_compact_with_writer(&cx, &root, &mut output))
                .await
                .unwrap();
            let compacted: serde_json::Value = serde_json::from_slice(&output).unwrap();
            assert_eq!(compacted["data"]["lexical_only"], true, "{compacted}");
            assert_eq!(
                compacted["data"]["generation_changed"], false,
                "{compacted}"
            );
            assert_eq!(
                store.active(&cx).unwrap().unwrap().id(),
                active.id(),
                "nothing was published"
            );
        });
    }

    /// A plain search with no daemon running starts the store's daemon (here
    /// a real one on its own thread and runtime, standing in for the detached
    /// process) and returns results; the daemon is then serving the store. A
    /// named socket outside the store gets a daemon started on it the same
    /// way, which then serves the search. A --no-daemon search starts nothing.
    #[test]
    fn complete_search_starts_the_store_daemon() {
        use super::complete_daemon::{DaemonExited, TestDaemonSpawnerGuard};
        use std::sync::{Arc, Mutex};

        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir_in("/tmp").unwrap();
            let excluded_ancestors = directory.path().join("build/target");
            fs::create_dir_all(&excluded_ancestors).unwrap();
            let temporary = tempfile::tempdir_in(&excluded_ancestors).unwrap();
            let (runtime, source, root) =
                fixture_with_source(directory.path(), temporary.path().join("source"));
            fs::create_dir(source.join("target")).unwrap();
            fs::write(
                source.join("target/generated.md"),
                "sharedtoken generated document",
            )
            .unwrap();
            publish(&runtime, &cx, &root).await;
            let socket = runtime.complete_generation_socket_path(&root).unwrap();

            let daemon_thread = Arc::new(Mutex::new(None));
            let spawns = Arc::new(Mutex::new(Vec::new()));
            let mut daemon_runtime = runtime.clone();
            daemon_runtime.cli_input.command = CliCommand::Daemon;
            let _guard = {
                let (daemon_thread, spawns) = (daemon_thread.clone(), spawns.clone());
                TestDaemonSpawnerGuard::install(Box::new(move |store: &Path, socket: &Path| {
                    spawns.lock().unwrap().push(socket.to_path_buf());
                    let (mut daemon_runtime, store) = (daemon_runtime.clone(), store.to_path_buf());
                    daemon_runtime.cli_input.daemon_socket = Some(socket.to_path_buf());
                    let handle = std::thread::spawn(move || {
                        let scheduler = asupersync::runtime::RuntimeBuilder::current_thread()
                            .blocking_threads(0, 2)
                            .build()
                            .unwrap();
                        scheduler.block_on(async move {
                            let cx = Cx::current().expect("daemon thread context");
                            daemon_runtime
                                .run_complete_generation_daemon(&cx, &store)
                                .await
                        })
                    });
                    let finished = Arc::new(Mutex::new(handle));
                    *daemon_thread.lock().unwrap() = Some(finished.clone());
                    Some(Box::new(move || Ok(finished.lock().unwrap().is_finished()))
                        as DaemonExited)
                }))
            };

            let bound = |socket: &Path| {
                let waiting = Instant::now();
                while !socket.exists() {
                    assert!(
                        waiting.elapsed() < std::time::Duration::from_secs(60),
                        "the started daemon never bound its socket"
                    );
                    std::thread::sleep(std::time::Duration::from_millis(25));
                }
            };
            let stop_and_join = |socket: Option<PathBuf>| {
                let mut stopper = runtime.clone();
                stopper.cli_input.daemon_stop = true;
                stopper.cli_input.daemon_socket = socket;
                (stopper, daemon_thread.lock().unwrap().take().unwrap())
            };

            let mut search = search_runtime(&runtime);
            search.cli_input.daemon = false;
            Box::pin(search.run_complete_generation_search_with_writer(
                &cx,
                &root,
                &mut Vec::new(),
            ))
            .await
            .unwrap();
            assert!(
                spawns.lock().unwrap().is_empty(),
                "--no-daemon starts nothing"
            );

            search.cli_input.daemon = true;
            let mut output = Vec::new();
            Box::pin(search.run_complete_generation_search_with_writer(&cx, &root, &mut output))
                .await
                .unwrap();
            let envelope: serde_json::Value = serde_json::from_slice(&output).unwrap();
            assert_eq!(
                envelope["data"]["hits"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|hit| hit["path"].as_str().unwrap())
                    .collect::<Vec<_>>(),
                ["alpha.md"],
                "ancestors must not hide the selected source; descendants remain excluded: {envelope}"
            );
            assert_eq!(
                spawns.lock().unwrap().as_slice(),
                std::slice::from_ref(&socket)
            );
            // A slow start lets the first search run in process; the daemon
            // still comes up and serves the store.
            bound(&socket);
            let (stopper, handle) = stop_and_join(None);
            stopper
                .run_complete_generation_daemon(&cx, &root)
                .await
                .expect("the started daemon answers a stop request");
            let handle = Arc::try_unwrap(handle).ok().unwrap().into_inner().unwrap();
            handle
                .join()
                .unwrap()
                .expect("the daemon exits cleanly on stop");
            assert!(!socket.exists());

            // A named socket outside the store gets a daemon of its own.
            let sockets = tempfile::tempdir_in("/tmp").unwrap();
            let named = fs::canonicalize(sockets.path()).unwrap().join("named.sock");
            search.cli_input.daemon_socket = Some(named.clone());
            let first = Box::pin(search.run_complete_generation_search_with_writer(
                &cx,
                &root,
                &mut Vec::new(),
            ))
            .await;
            // Under load the daemon may bind after the start window; a named
            // search then fails closed rather than searching in process.
            if let Err(error) = &first {
                assert!(
                    matches!(error, SearchError::InvalidConfig { field, .. }
                        if field == "complete_generation.daemon_socket"),
                    "{error:?}"
                );
            }
            assert_eq!(spawns.lock().unwrap().last(), Some(&named));
            bound(&named);
            let mut output = Vec::new();
            Box::pin(search.run_complete_generation_search_with_writer(&cx, &root, &mut output))
                .await
                .expect("the daemon on the named socket serves the search");
            assert_eq!(
                serde_json::from_slice::<serde_json::Value>(&output).unwrap()["ok"],
                true
            );
            assert_eq!(
                spawns.lock().unwrap().len(),
                2,
                "an answering daemon is reused"
            );
            let (stopper, handle) = stop_and_join(Some(named.clone()));
            stopper
                .run_complete_generation_daemon(&cx, &root)
                .await
                .expect("the named daemon answers a stop request");
            let handle = Arc::try_unwrap(handle).ok().unwrap().into_inner().unwrap();
            handle
                .join()
                .unwrap()
                .expect("the daemon exits cleanly on stop");
            assert!(!named.exists());
        });
    }

    /// A store daemon started with another configuration (an edited config
    /// file, another --config) refuses forwarded searches. A plain search
    /// stops it, starts one with its own configuration and returns results;
    /// a named socket still fails closed and stops nothing.
    #[test]
    fn complete_search_replaces_a_store_daemon_with_another_configuration() {
        use super::complete_daemon::{DaemonExited, TestDaemonSpawnerGuard};
        use std::sync::{Arc, Mutex};

        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir_in("/tmp").unwrap();
            let (runtime, _, root) = fixture(directory.path());
            publish(&runtime, &cx, &root).await;
            let socket = runtime.complete_generation_socket_path(&root).unwrap();
            // A started daemon runs with the configuration of the search that
            // started it, as the detached process inherits that --config.
            let spawning = Arc::new(Mutex::new(runtime.clone()));
            let daemons = Arc::new(Mutex::new(Vec::new()));
            let _guard = {
                let (spawning, daemons) = (spawning.clone(), daemons.clone());
                TestDaemonSpawnerGuard::install(Box::new(move |store: &Path, socket: &Path| {
                    let mut daemon_runtime = spawning.lock().unwrap().clone();
                    daemon_runtime.cli_input.command = CliCommand::Daemon;
                    daemon_runtime.cli_input.daemon_socket = Some(socket.to_path_buf());
                    let store = store.to_path_buf();
                    let handle = std::thread::spawn(move || {
                        let scheduler = asupersync::runtime::RuntimeBuilder::current_thread()
                            .blocking_threads(0, 2)
                            .build()
                            .unwrap();
                        scheduler.block_on(async move {
                            let cx = Cx::current().expect("daemon thread context");
                            daemon_runtime
                                .run_complete_generation_daemon(&cx, &store)
                                .await
                        })
                    });
                    let finished = Arc::new(Mutex::new(handle));
                    daemons.lock().unwrap().push(finished.clone());
                    Some(Box::new(move || Ok(finished.lock().unwrap().is_finished()))
                        as DaemonExited)
                }))
            };
            let bound = |socket: &Path| {
                let waiting = Instant::now();
                while !socket.exists() {
                    assert!(
                        waiting.elapsed() < std::time::Duration::from_secs(60),
                        "the started daemon never bound its socket"
                    );
                    std::thread::sleep(std::time::Duration::from_millis(25));
                }
            };
            let join = |daemon: Arc<Mutex<std::thread::JoinHandle<SearchResult<()>>>>| {
                let handle = Arc::try_unwrap(daemon).ok().unwrap().into_inner().unwrap();
                handle
                    .join()
                    .unwrap()
                    .expect("the daemon exits cleanly on stop");
            };

            let mut search = search_runtime(&runtime);
            search.cli_input.daemon = true;
            Box::pin(search.run_complete_generation_search_with_writer(
                &cx,
                &root,
                &mut Vec::new(),
            ))
            .await
            .unwrap();
            bound(&socket);
            assert_eq!(daemons.lock().unwrap().len(), 1);

            let mut edited = search.clone();
            // Not a per-request search knob: the daemon contract holds it exact.
            edited.config.indexing.embedding_batch_size = 32;
            spawning
                .lock()
                .unwrap()
                .config
                .indexing
                .embedding_batch_size = 32;
            let mut named = edited.clone();
            named.cli_input.daemon_socket = Some(socket.clone());
            let refused = Box::pin(named.run_complete_generation_search_with_writer(
                &cx,
                &root,
                &mut Vec::new(),
            ))
            .await
            .unwrap_err();
            assert!(
                FsfsRuntime::is_stale_daemon_refusal(&refused),
                "{refused:?}"
            );
            assert!(
                !daemons.lock().unwrap()[0].lock().unwrap().is_finished(),
                "a named socket stops nothing"
            );

            let mut output = Vec::new();
            Box::pin(edited.run_complete_generation_search_with_writer(&cx, &root, &mut output))
                .await
                .expect("the replaced daemon does not fail the search");
            let envelope: serde_json::Value = serde_json::from_slice(&output).unwrap();
            assert!(
                envelope["data"]["hits"]
                    .as_array()
                    .is_some_and(|hits| !hits.is_empty()),
                "{envelope}"
            );
            let first = daemons.lock().unwrap().remove(0);
            join(first);
            assert_eq!(daemons.lock().unwrap().len(), 1, "one replacement started");
            bound(&socket);
            // The replacement serves the edited configuration: a named socket
            // fails closed unless that daemon answers.
            Box::pin(named.run_complete_generation_search_with_writer(&cx, &root, &mut Vec::new()))
                .await
                .expect("the replacement serves the edited configuration");

            let mut stopper = edited.clone();
            stopper.cli_input.daemon_stop = true;
            stopper
                .run_complete_generation_daemon(&cx, &root)
                .await
                .expect("the replacement answers a stop request");
            let second = daemons.lock().unwrap().remove(0);
            join(second);
        });
    }

    /// The search policy (blend weight, RRF k, deadlines, fast-only, rerank)
    /// travels with each forwarded request: one daemon serves clients whose
    /// policies differ, each ranked by its own (here RRF k, visible in the
    /// fused score `1 / (k + 1)` of the only hit). A setting outside the
    /// policy still has to match, and a policy a config file could not hold
    /// is refused.
    #[test]
    fn complete_daemon_applies_each_requests_search_policy() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let (runtime, _, root) = fixture(directory.path());
            publish(&runtime, &cx, &root).await;
            let sockets = tempfile::tempdir_in("/tmp").unwrap();
            let socket = fs::canonicalize(sockets.path())
                .unwrap()
                .join("policy.sock");
            let mut daemon_runtime = runtime.clone();
            daemon_runtime.cli_input.command = CliCommand::Daemon;
            daemon_runtime.cli_input.daemon_socket = Some(socket.clone());
            let store = root.clone();
            let daemon = std::thread::spawn(move || {
                let scheduler = asupersync::runtime::RuntimeBuilder::current_thread()
                    .blocking_threads(0, 2)
                    .build()
                    .unwrap();
                scheduler.block_on(async move {
                    let cx = Cx::current().expect("daemon thread context");
                    daemon_runtime
                        .run_complete_generation_daemon(&cx, &store)
                        .await
                })
            });
            let waiting = Instant::now();
            while !socket.exists() {
                assert!(
                    waiting.elapsed() < std::time::Duration::from_secs(60),
                    "the daemon never bound its socket"
                );
                std::thread::sleep(std::time::Duration::from_millis(25));
            }
            let client = |configure: &dyn Fn(&mut FsfsConfig)| {
                let mut search = search_runtime(&runtime);
                search.cli_input.daemon = true;
                search.cli_input.daemon_socket = Some(socket.clone());
                configure(&mut search.config);
                search
            };

            for rrf_k in [60.0, 30.0, 60.0] {
                let search = client(&|config| config.search.rrf_k = rrf_k);
                let mut output = Vec::new();
                Box::pin(search.run_complete_generation_search_with_writer(
                    &cx,
                    &root,
                    &mut output,
                ))
                .await
                .expect("one daemon serves every policy");
                let envelope: serde_json::Value = serde_json::from_slice(&output).unwrap();
                let hit = &envelope["data"]["hits"][0];
                // Rank 0 in each lane that found it: 1 / (k + 1) per lane.
                let lanes = if hit["in_both_sources"] == true {
                    2.0
                } else {
                    1.0
                };
                let fused = hit["score"].as_f64().unwrap();
                assert!(
                    (fused * (rrf_k + 1.0) - lanes).abs() < 1e-9,
                    "rrf_k {rrf_k}: {envelope}"
                );
            }
            assert!(!daemon.is_finished(), "no policy stopped the daemon");

            let other = client(&|config| config.indexing.embedding_batch_size = 32);
            let refused = Box::pin(other.run_complete_generation_search_with_writer(
                &cx,
                &root,
                &mut Vec::new(),
            ))
            .await
            .unwrap_err();
            assert!(
                FsfsRuntime::is_stale_daemon_refusal(&refused),
                "{refused:?}"
            );
            let invalid = client(&|config| config.search.quality_weight = 1.5);
            let refused = Box::pin(invalid.run_complete_generation_search_with_writer(
                &cx,
                &root,
                &mut Vec::new(),
            ))
            .await
            .unwrap_err();
            assert_eq!(
                FsfsRuntime::forwarded_search_error(&refused)
                    .and_then(|error| error.field.as_deref()),
                Some("search.quality_weight"),
                "{refused:?}"
            );
            assert!(!daemon.is_finished(), "refusals do not stop the daemon");

            let mut stopper = runtime.clone();
            stopper.cli_input.daemon_stop = true;
            stopper.cli_input.daemon_socket = Some(socket.clone());
            stopper
                .run_complete_generation_daemon(&cx, &root)
                .await
                .expect("the daemon answers a stop request");
            daemon
                .join()
                .unwrap()
                .expect("the daemon exits cleanly on stop");
        });
    }

    #[test]
    fn complete_tui_noninteractive_status_preserves_the_selected_bundle() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let (runtime, _, root) = fixture(directory.path());
            publish(&runtime, &cx, &root).await;
            let before = sealed_inventory(&root);
            let mut tui = search_runtime(&runtime);
            tui.cli_input.query = None;
            tui.config.indexing.model_dir = directory
                .path()
                .join("missing-models")
                .display()
                .to_string();
            // A native quality loader would require both model artifacts and
            // a caller-owned blocking pool; status needs neither.
            super::super::FSFS_NATIVE_QUALITY_MODEL_ID
                .clone_into(&mut tui.config.indexing.quality_model);
            tui.run_complete_generation_tui_status(&cx, &root).unwrap();
            assert_eq!(sealed_inventory(&root), before);
            assert!(!directory.path().join("missing-models").exists());
        });
    }

    #[test]
    fn complete_tui_refuses_corrupt_selection_shadow_and_cancellation_before_onboarding() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let (runtime, _, root) = fixture(directory.path());
            publish(&runtime, &cx, &root).await;
            let before = sealed_inventory(&root);
            let mut tui = search_runtime(&runtime);
            // Auto TUI mode can originate from a Search command without a
            // query. It must reach TUI admission, not CLI query validation.
            tui.cli_input.query = None;
            tui.config.search.shadow_mode = true;
            let error = tui
                .run_mode_with_complete_generations(&cx, InterfaceMode::Tui, None, false)
                .await
                .unwrap_err();
            assert!(
                matches!(error, SearchError::InvalidConfig { field, .. } if field == "search.shadow_mode")
            );
            tui.config.search.shadow_mode = false;
            tui.cli_input.command = CliCommand::Tui;
            cx.set_cancel_requested(true);
            let error = tui
                .run_mode_with_complete_generations(&cx, InterfaceMode::Cli, None, false)
                .await
                .unwrap_err();
            assert!(matches!(error, SearchError::Cancelled { .. }));
            cx.set_cancel_requested(false);
            assert_eq!(sealed_inventory(&root), before);

            fs::write(root.join(COMPLETE_GENERATION_POINTER), "corrupt").unwrap();
            let corrupt_before = sealed_inventory(&root);
            tui.run_mode_with_complete_generations(&cx, InterfaceMode::Tui, None, false)
                .await
                .unwrap_err();
            assert_eq!(sealed_inventory(&root), corrupt_before);
        });
    }

    #[test]
    fn complete_expansion_pins_all_variants_and_preserves_sealed_inventories() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let (runtime, source, root) = fixture(directory.path());
            publish(&runtime, &cx, &root).await;
            let mut reader = runtime.open_retained_search(&cx, &root).await.unwrap();
            let predecessor = reader.generation().clone();
            let before = fs::read(predecessor.path().join(COMPLETE_GENERATION_MANIFEST)).unwrap();
            fs::write(source.join("beta.md"), "sharedtoken beta successor").unwrap();
            publish(&runtime, &cx, &root).await;
            let store = CompleteGenerationStore::open(&cx, &root).unwrap();
            let selected = store.active(&cx).unwrap().unwrap();
            let queries = [
                crate::query_expansion::ExpandedQuery {
                    text: "sharedtoken".to_owned(),
                    strategy: crate::query_expansion::ExpansionStrategy::Original,
                },
                crate::query_expansion::ExpandedQuery {
                    text: "alpha beta".to_owned(),
                    strategy: crate::query_expansion::ExpansionStrategy::Keyword,
                },
            ];
            reader.runtime.config.search.explain = true;
            let old = reader
                .runtime
                .execute_retained_expanded_queries(
                    &cx,
                    &mut reader.resources,
                    "sharedtoken",
                    10,
                    &queries,
                )
                .await
                .unwrap();
            assert_eq!(old.hits.len(), 1);
            assert_eq!(old.phase, crate::output_schema::SearchOutputPhase::Initial);
            assert_eq!(old.hits[0].path, "alpha.md");
            assert!(old.explanations.is_empty());
            assert_eq!(old.explanation_warnings.len(), 1);
            assert_eq!(
                old.explanation_warnings[0].code,
                crate::output_schema::OutputWarningCode::EXPLANATION_UNAVAILABLE
            );
            assert_eq!(reader.generation(), &predecessor);
            let mut fresh = runtime.open_retained_search(&cx, &root).await.unwrap();
            let new = fresh
                .runtime
                .execute_retained_expanded_queries(
                    &cx,
                    &mut fresh.resources,
                    "sharedtoken",
                    10,
                    &queries,
                )
                .await
                .unwrap();
            assert_eq!(new.hits.len(), 2);
            assert_eq!(new.phase, crate::output_schema::SearchOutputPhase::Initial);
            assert_eq!(new.query, "sharedtoken");
            assert!(new.explanation_warnings.is_empty());
            assert_eq!(store.active(&cx).unwrap(), Some(selected));
            assert_eq!(
                fs::read(predecessor.path().join(COMPLETE_GENERATION_MANIFEST)).unwrap(),
                before,
            );
            for generation in [reader.generation(), fresh.generation()] {
                assert!(
                    FsfsRuntime::load_complete_explain_session_at_root(generation.path())
                        .unwrap()
                        .is_none()
                );
                assert!(!generation.path().join("query_cache").exists());
            }
        });
    }

    #[test]
    fn complete_expansion_without_provider_preserves_original_phase_and_cancellation() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let (runtime, _, root) = fixture(directory.path());
            publish(&runtime, &cx, &root).await;
            let mut reader = runtime.open_retained_search(&cx, &root).await.unwrap();
            let original = reader
                .search(&cx, "sharedtoken", 1)
                .await
                .unwrap()
                .pop()
                .unwrap();
            let expansion = crate::query_expansion::expand_query(
                "sharedtoken",
                &std::collections::HashMap::new(),
            );
            assert_eq!(expansion.queries.len(), 1);
            let fallback = reader
                .runtime
                .execute_retained_expanded_queries(
                    &cx,
                    &mut reader.resources,
                    "sharedtoken",
                    1,
                    &expansion.queries,
                )
                .await
                .unwrap();
            assert_eq!(fallback.phase, original.phase);
            assert_eq!(fallback.hits, original.hits);
            let selected = reader.generation().clone();
            cx.set_cancel_requested(true);
            let error = reader
                .runtime
                .execute_retained_expanded_queries(
                    &cx,
                    &mut reader.resources,
                    "sharedtoken",
                    1,
                    &expansion.queries,
                )
                .await
                .unwrap_err();
            assert!(matches!(error, SearchError::Cancelled { .. }));
            cx.set_cancel_requested(false);
            assert_eq!(
                CompleteGenerationStore::open(&cx, &root)
                    .unwrap()
                    .active(&cx)
                    .unwrap(),
                Some(selected),
            );
        });
    }

    fn expansion_stream_frames(
        format: OutputFormat,
        bytes: &[u8],
    ) -> Vec<StreamFrame<SearchHitPayload>> {
        let text = std::str::from_utf8(bytes).unwrap();
        if format == OutputFormat::Toon {
            text.split(crate::stream_protocol::TOON_STREAM_RECORD_SEPARATOR)
                .filter(|frame| !frame.trim().is_empty())
                .map(|frame| crate::stream_protocol::decode_stream_frame_toon(frame).unwrap())
                .collect()
        } else {
            text.lines()
                .map(|frame| crate::stream_protocol::decode_stream_frame_ndjson(frame).unwrap())
                .collect()
        }
    }

    #[cfg(feature = "semantic-support")]
    #[test]
    fn complete_expansion_stream_retrieves_original_once_and_retains_one_generation() {
        use crate::query_expansion::{ExpandedQuery, ExpansionResult, ExpansionStrategy};
        use crate::stream_protocol::{StreamEvent, StreamEventKind, StreamTerminalStatus};

        let scheduler = asupersync::runtime::RuntimeBuilder::current_thread()
            .blocking_threads(0, 2)
            .build()
            .unwrap();
        scheduler.block_on(async move {
            let cx = Cx::current().unwrap();
            let _embedders = RestoreDashboardEmbedders::install();
            let recorded = Arc::new(std::sync::Mutex::new(Vec::new()));
            set_test_fast_embedder(Some(Arc::new(DashboardEmbedder {
                identity: EmbeddingIdentityBundleV1::explicit_test_model("dashboard-fast", 3),
                category: ModelCategory::StaticEmbedder,
                recorded_texts: Some(Arc::clone(&recorded)),
            })));
            let directory = tempfile::tempdir().unwrap();
            let (runtime, source, root) = fixture(directory.path());
            fs::write(source.join("beta.md"), "sharedtoken beta document").unwrap();
            publish(&runtime, &cx, &root).await;
            let store = CompleteGenerationStore::open(&cx, &root).unwrap();
            let predecessor = store.active(&cx).unwrap().unwrap();
            let pointer = root.join(COMPLETE_GENERATION_POINTER);
            let original_selection = fs::read(&pointer).unwrap();
            fs::write(source.join("gamma.md"), "sharedtoken gamma successor document").unwrap();
            publish(&runtime, &cx, &root).await;
            let successor = store.active(&cx).unwrap().unwrap();
            let new_selection = fs::read(&pointer).unwrap();
            let before = sealed_inventory(predecessor.path());
            let successor_before = sealed_inventory(successor.path());
            let query = "how to find sharedtoken original documents";
            let generated_query = "where is the gamma successor document";

            for format in [OutputFormat::Jsonl, OutputFormat::Toon] {
                for generate in [false, true] {
                    fs::write(&pointer, &original_selection).unwrap();
                    recorded.lock().unwrap().clear();
                    let mut search = search_runtime(&runtime);
                    search.cli_input.stream = true;
                    search.cli_input.expand = true;
                    search.cli_input.format = format;
                    let mut output = Vec::new();
                    Box::pin(search.run_complete_expanded_search_with_query_expansion(
                            &cx, &root, query, 10, Instant::now(), &mut output,
                            async {
                                assert_eq!(recorded.lock().unwrap().iter().filter(|text| text.as_str() == query).count(), 1);
                                // Simulate an already sealed successor becoming selected while
                                // the query generator is in flight. Its rows must stay invisible
                                // to this retained request and its explanation context.
                                fs::write(&pointer, &new_selection).unwrap();
                                let mut queries = vec![ExpandedQuery {
                                    text: query.to_owned(), strategy: ExpansionStrategy::Original,
                                }];
                                if generate {
                                    queries.push(ExpandedQuery {
                                        text: generated_query.to_owned(), strategy: ExpansionStrategy::Keyword,
                                    });
                                }
                                Ok(ExpansionResult { queries, backend_used: None, elapsed_ms: 0 })
                            },
                        ))
                        .await
                        .unwrap();
                    let texts = recorded.lock().unwrap();
                    assert_eq!(texts.iter().filter(|text| text.as_str() == query).count(), 1);
                    assert_eq!(texts.iter().filter(|text| text.as_str() == generated_query).count(), usize::from(generate));
                    drop(texts);
                    let frames = expansion_stream_frames(format, &output);
                    assert_eq!(frames.iter().filter(|frame| frame.event.kind() == StreamEventKind::Terminal).count(), 1);
                    assert!(matches!(frames.last().map(|frame| &frame.event),
                        Some(StreamEvent::Terminal(terminal)) if terminal.status == StreamTerminalStatus::Completed));
                    assert!(frames.iter().any(|frame| matches!(&frame.event, StreamEvent::Result(_))));
                    assert!(!frames.iter().any(|frame| matches!(&frame.event,
                        StreamEvent::Result(result) if result.item.path == "gamma.md")));
                    assert_eq!(store.active(&cx).unwrap(), Some(successor.clone()));
                    assert_eq!(sealed_inventory(predecessor.path()), before);
                    assert_eq!(sealed_inventory(successor.path()), successor_before);
                    let session = FsfsRuntime::load_complete_explain_session_at_root(&root).unwrap().unwrap();
                    assert_eq!(session.complete_generation.as_ref().unwrap().id, predecessor.id());
                    assert_eq!(session.unavailable.is_some(), generate);
                }

                for failing_model in ["quality-producer", "quality\u{001e}producer"] {
                    fs::write(&pointer, &original_selection).unwrap();
                    recorded.lock().unwrap().clear();
                    let mut search = search_runtime(&runtime);
                    search.cli_input.stream = true;
                    search.cli_input.expand = true;
                    search.cli_input.format = format;
                    let mut output = Vec::new();
                    let error = Box::pin(search.run_complete_expanded_search_with_query_expansion(
                        &cx, &root, query, 10, Instant::now(), &mut output,
                        async {
                            assert_eq!(recorded.lock().unwrap().iter().filter(|text| text.as_str() == query).count(), 1);
                            fs::write(&pointer, &new_selection).unwrap();
                            // Exercise failure propagation after Initial without
                            // claiming a live missing-model readiness probe.
                            Err(SearchError::ModelNotFound { name: failing_model.to_owned() })
                        },
                    ))
                    .await
                    .unwrap_err();
                    let reported = crate::output_schema::reported_output_error(&error)
                        .expect("the retained stream owns the terminal diagnostic");
                    if format == OutputFormat::Toon && failing_model.contains('\u{001e}') {
                        assert_eq!(reported.code, "invalid_config");
                        assert_eq!(reported.exit_code, 2);
                        assert_eq!(reported.field.as_deref(), Some("stream.toon_payload"));
                        assert!(reported.recovery_plan.is_none());
                    } else {
                        assert_eq!(reported.code, "model_not_found");
                        assert!(reported.recovery_plan.is_some());
                        if failing_model.contains('\u{001e}') {
                            assert!(reported.message.contains(failing_model));
                        }
                    }
                    let frames = expansion_stream_frames(format, &output);
                    assert!(matches!(frames.first().map(|frame| &frame.event), Some(StreamEvent::Started(_))));
                    assert!(frames.iter().any(|frame| matches!(&frame.event,
                        StreamEvent::Progress(progress) if progress.reason_code == "query.stream.initial_ready")));
                    assert!(frames.iter().any(|frame| matches!(&frame.event, StreamEvent::Result(_))));
                    assert_eq!(frames.iter().filter(|frame| frame.event.kind() == StreamEventKind::Terminal).count(), 1);
                    for (sequence, frame) in frames.iter().enumerate() {
                        assert_eq!(frame.seq, u64::try_from(sequence).unwrap());
                    }
                    let Some(StreamEvent::Terminal(terminal)) = frames.last().map(|frame| &frame.event) else {
                        panic!("expansion failure must finish with one terminal");
                    };
                    assert_eq!(terminal.status, StreamTerminalStatus::Failed);
                    assert_eq!(terminal.error.as_ref(), Some(reported));
                    assert_eq!(recorded.lock().unwrap().iter().filter(|text| text.as_str() == query).count(), 1);
                    assert_eq!(store.active(&cx).unwrap(), Some(successor.clone()));
                    assert_eq!(sealed_inventory(predecessor.path()), before);
                    assert_eq!(sealed_inventory(successor.path()), successor_before);
                }
            }
        });
    }

    #[test]
    fn complete_expansion_stream_cancels_a_pending_generator_with_one_owned_terminal() {
        use crate::stream_protocol::{StreamEvent, StreamEventKind, StreamTerminalStatus};
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::task::Poll;

        let scheduler = asupersync::runtime::RuntimeBuilder::current_thread()
            .blocking_threads(0, 2)
            .build()
            .unwrap();
        scheduler.block_on(async move {
            let cx = Cx::current().unwrap();
            let directory = tempfile::tempdir().unwrap();
            let (runtime, _, root) = fixture(directory.path());
            publish(&runtime, &cx, &root).await;
            let before = sealed_inventory(&root);
            for format in [OutputFormat::Jsonl, OutputFormat::Toon] {
                let mut search = search_runtime(&runtime);
                search.cli_input.stream = true;
                search.cli_input.expand = true;
                search.cli_input.format = format;
                let entered = AtomicBool::new(false);
                let mut output = Vec::new();
                let mut operation = Box::pin(search.run_complete_expanded_search_with_query_expansion(
                    &cx, &root, "sharedtoken", 10, Instant::now(), &mut output,
                    async {
                        entered.store(true, Ordering::SeqCst);
                        std::future::pending::<SearchResult<crate::query_expansion::ExpansionResult>>().await
                    },
                ));
                std::future::poll_fn(|task| {
                    assert!(operation.as_mut().poll(task).is_pending());
                    if entered.load(Ordering::SeqCst) { Poll::Ready(()) } else { Poll::Pending }
                }).await;
                cx.cancel_with(asupersync::CancelKind::User, Some("cancel complete expansion"));
                let error = operation.await.unwrap_err();
                cx.set_cancel_requested(false);
                let reported = crate::output_schema::reported_output_error(&error)
                    .expect("main must not append an ordinary error after this stream");
                assert_eq!(reported.code, "cancelled");
                assert_eq!(reported.exit_code, 130);
                let frames = expansion_stream_frames(format, &output);
                assert!(frames.iter().any(|frame| matches!(&frame.event, StreamEvent::Result(_))));
                assert_eq!(frames.iter().filter(|frame| frame.event.kind() == StreamEventKind::Terminal).count(), 1);
                assert!(matches!(frames.last().map(|frame| &frame.event),
                    Some(StreamEvent::Terminal(terminal)) if terminal.status == StreamTerminalStatus::Cancelled));
                assert_eq!(sealed_inventory(&root), before);
            }
        });
    }

    #[test]
    fn complete_expansion_stream_never_retries_partial_output_or_a_failed_flush() {
        struct FailingWriter {
            flushes: usize,
            fail_flush: bool,
            partial: bool,
            failed: bool,
        }
        impl Write for FailingWriter {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                assert!(!self.failed, "no terminal or replay after a partial frame");
                if self.flushes == 1 && !self.fail_flush {
                    if self.partial {
                        self.failed = true;
                        return Err(ErrorKind::BrokenPipe.into());
                    }
                    self.partial = true;
                    return Ok(bytes.len().min(7));
                }
                Ok(bytes.len())
            }

            fn flush(&mut self) -> std::io::Result<()> {
                assert!(!self.failed, "no flush after transport failure");
                if self.flushes == 1 && self.fail_flush {
                    self.failed = true;
                    return Err(ErrorKind::BrokenPipe.into());
                }
                self.flushes += 1;
                Ok(())
            }
        }
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let (runtime, _, root) = fixture(directory.path());
            publish(&runtime, &cx, &root).await;
            let before = sealed_inventory(&root);
            for format in [OutputFormat::Jsonl, OutputFormat::Toon] {
                for fail_flush in [false, true] {
                    let mut search = search_runtime(&runtime);
                    search.cli_input.stream = true;
                    search.cli_input.expand = true;
                    search.cli_input.format = format;
                    let mut writer = FailingWriter {
                        flushes: 0,
                        fail_flush,
                        partial: false,
                        failed: false,
                    };
                    let error = search
                        .run_complete_generation_search_with_writer(&cx, &root, &mut writer)
                        .await
                        .unwrap_err();
                    assert!(writer.failed, "the injected transport failure must occur");
                    assert_eq!(writer.flushes, 1, "Started is visible before the failure");
                    let reported = crate::output_schema::reported_output_error(&error)
                        .expect("main must not emit another envelope after transport failure");
                    assert_eq!(reported.code, "io_error");
                    assert_eq!(sealed_inventory(&root), before);
                }
            }
        });
    }

    struct PublicationWriter {
        bytes: Vec<u8>,
        root: PathBuf,
        flushes: usize,
        switches: std::collections::VecDeque<(usize, Vec<u8>)>,
    }

    impl Write for PublicationWriter {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.bytes.extend_from_slice(bytes);
            Ok(bytes.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            self.flushes += 1;
            if self
                .switches
                .front()
                .is_some_and(|(after, _)| *after == self.flushes)
            {
                let (_, pointer) = self.switches.pop_front().expect("scheduled switch");
                let temporary = self.root.join("test-selection-switch");
                fs::write(&temporary, pointer)?;
                fs::rename(temporary, self.root.join(COMPLETE_GENERATION_POINTER))?;
            }
            Ok(())
        }
    }

    fn serve_lines(bytes: &[u8]) -> Vec<serde_json::Value> {
        std::str::from_utf8(bytes)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    }

    #[test]
    fn complete_serve_reuses_warm_cache_then_observes_successor_at_request_boundary() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let (runtime, source, root) = fixture(directory.path());
            publish(&runtime, &cx, &root).await;
            let pointer_path = root.join(COMPLETE_GENERATION_POINTER);
            let first = fs::read(&pointer_path).unwrap();
            fs::write(source.join("beta.md"), "sharedtoken beta document").unwrap();
            publish(&runtime, &cx, &root).await;
            let successor = fs::read(&pointer_path).unwrap();
            // Replay genuine, fully admitted bundles; the output flush places
            // publication exactly between complete requests, not inside search.
            fs::write(&pointer_path, first).unwrap();
            let mut output = PublicationWriter {
                bytes: Vec::new(),
                root: root.clone(),
                flushes: 0,
                switches: [(3, successor)].into(),
            };
            let mut input =
                std::io::Cursor::new(b"sharedtoken\nsharedtoken\nsharedtoken\nsharedtoken\nquit\n");
            runtime
                .run_complete_generation_serve_with_io(&cx, &root, &mut input, &mut output, true)
                .await
                .unwrap();
            let lines = serve_lines(&output.bytes);
            assert_eq!(lines.len(), 5);
            assert_eq!(lines[0]["event"], "ready");
            for (row, cached, count) in [(1, false, 1), (2, true, 1), (3, false, 2), (4, true, 2)] {
                assert_eq!(lines[row]["ok"], true);
                assert_eq!(lines[row]["cached"], cached);
                let phases = lines[row]["payloads"].as_array().unwrap();
                assert_eq!(
                    phases.last().unwrap()["hits"].as_array().unwrap().len(),
                    count
                );
            }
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
    fn complete_serve_refuses_stale_cache_on_bad_selection_and_recovers_after_repair() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let (runtime, source, root) = fixture(directory.path());
            publish(&runtime, &cx, &root).await;
            let pointer_path = root.join(COMPLETE_GENERATION_POINTER);
            let first = fs::read(&pointer_path).unwrap();
            fs::write(source.join("beta.md"), "sharedtoken beta document").unwrap();
            publish(&runtime, &cx, &root).await;
            let successor = fs::read(&pointer_path).unwrap();
            fs::write(&pointer_path, first).unwrap();
            let mut output = PublicationWriter {
                bytes: Vec::new(),
                root: root.clone(),
                flushes: 0,
                switches: [(2, b"corrupt selection".to_vec()), (3, successor)].into(),
            };
            let mut input = std::io::Cursor::new(b"sharedtoken\nsharedtoken\nsharedtoken\nquit\n");
            runtime
                .run_complete_generation_serve_with_io(&cx, &root, &mut input, &mut output, true)
                .await
                .unwrap();
            let lines = serve_lines(&output.bytes);
            assert_eq!(lines.len(), 4);
            assert_eq!(lines[1]["ok"], true);
            assert_eq!(lines[2]["ok"], false);
            assert_eq!(lines[2]["cached"], false);
            assert!(lines[2]["payloads"].as_array().unwrap().is_empty());
            assert_eq!(lines[3]["ok"], true);
            assert_eq!(lines[3]["cached"], false);
            let phases = lines[3]["payloads"].as_array().unwrap();
            assert_eq!(phases.last().unwrap()["hits"].as_array().unwrap().len(), 2);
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
    fn complete_serve_bounds_unterminated_input_without_mutating_the_bundle() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let (runtime, _, root) = fixture(directory.path());
            publish(&runtime, &cx, &root).await;
            let store = CompleteGenerationStore::open(&cx, &root).unwrap();
            let before = store.active(&cx).unwrap();
            let mut input = std::io::Cursor::new(vec![b'a'; FSFS_DAEMON_REQUEST_MAX_BYTES + 1]);
            let mut output = Vec::new();
            let error = runtime
                .run_complete_generation_serve_with_io(&cx, &root, &mut input, &mut output, true)
                .await
                .unwrap_err();
            assert!(matches!(
                error,
                SearchError::InvalidConfig { field, .. } if field == "complete_generation.serve_request"
            ));
            assert_eq!(
                serve_lines(&output).len(),
                1,
                "only the ready event is visible"
            );
            assert_eq!(store.active(&cx).unwrap(), before);
        });
    }

    #[test]
    fn complete_serve_bad_utf8_and_json_do_not_poison_the_next_request() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let (runtime, _, root) = fixture(directory.path());
            publish(&runtime, &cx, &root).await;
            let mut input = std::io::Cursor::new(b"\xff\n{invalid json\nsharedtoken\nquit\n");
            let mut output = Vec::new();
            runtime
                .run_complete_generation_serve_with_io(&cx, &root, &mut input, &mut output, true)
                .await
                .unwrap();
            let lines = serve_lines(&output);
            assert_eq!(lines.len(), 4);
            assert_eq!(lines[1]["ok"], false);
            assert_eq!(lines[2]["ok"], false);
            for line in &lines[1..=2] {
                assert_eq!(line["error"]["code"], "invalid_config");
                assert_eq!(
                    line["error"]["exit_code"],
                    crate::adapters::cli::exit_code::USAGE_ERROR
                );
                assert!(line["error"]["message"].is_string());
                assert!(line["error"]["recovery_plan"].is_null());
            }
            assert_eq!(lines[3]["ok"], true);
            assert_eq!(lines[3]["cached"], false);
        });
    }

    #[test]
    fn complete_serve_oversized_response_exposes_no_partial_record() {
        let oversized = "x".repeat(super::super::FSFS_DAEMON_RESPONSE_MAX_BYTES);
        let mut output = Vec::new();
        emit_complete_serve_line(&oversized, &mut output).unwrap_err();
        assert!(output.is_empty());
    }

    #[test]
    fn complete_cli_routes_only_opted_in_or_previously_initialized_roots() {
        let directory = tempfile::tempdir().unwrap();
        let (runtime, _, root) = fixture(directory.path());
        assert!(
            runtime
                .complete_generation_command_root(false)
                .unwrap()
                .is_none()
        );
        assert_eq!(
            runtime.complete_generation_command_root(true).unwrap(),
            Some(root.clone())
        );
        // The opt-in only chooses what a build creates: a search or status
        // before the first complete build stays on the legacy route, which
        // reports the missing index instead of an I/O error.
        let search = search_runtime(&runtime);
        assert!(
            search
                .complete_generation_command_root(true)
                .unwrap()
                .is_none()
        );
        let mut status = runtime.clone();
        status.cli_input.command = CliCommand::Status;
        assert!(
            status
                .complete_generation_command_root(true)
                .unwrap()
                .is_none()
        );
        assert!(!root.exists(), "route selection is read-only");
        fs::create_dir(&root).unwrap();
        fs::create_dir(root.join("generations")).unwrap();
        assert_eq!(
            runtime.complete_generation_command_root(false).unwrap(),
            Some(root.clone())
        );
        assert_eq!(
            search.complete_generation_command_root(false).unwrap(),
            Some(root)
        );
    }

    #[test]
    fn quality_completion_routes_only_retained_work_and_ignores_configured_watch() {
        let directory = tempfile::tempdir().unwrap();
        let (mut runtime, source, root) = fixture(directory.path());
        runtime.cli_input.complete_quality = true;
        runtime.cli_input.target_path = None;
        runtime.config.indexing.watch_mode = true;
        runtime.config.discovery.roots = vec![source.join("absent-source").display().to_string()];
        runtime.validate_command_inputs(CliCommand::Index).unwrap();
        assert!(!runtime.watch_requested(CliCommand::Index));
        for initialize in [false, true] {
            assert!(
                runtime
                    .complete_generation_command_root(initialize)
                    .is_err()
            );
        }
        assert!(!root.exists(), "completion must not initialize a new store");

        fs::create_dir(&root).unwrap();
        fs::create_dir(root.join("vector")).unwrap();
        assert!(runtime.complete_generation_command_root(true).is_err());
        assert!(!root.join("generations").exists());

        fs::write(root.join(COMPLETE_GENERATION_POINTER), b"damaged-selection").unwrap();
        assert_eq!(
            runtime.complete_generation_command_root(false).unwrap(),
            Some(root.clone()),
            "a damaged selection must stay on the retained-store route",
        );
        assert_eq!(
            fs::read(root.join(COMPLETE_GENERATION_POINTER)).unwrap(),
            b"damaged-selection",
        );
        runtime.cli_input.watch = true;
        assert!(runtime.validate_command_inputs(CliCommand::Index).is_err());
    }

    #[test]
    fn complete_cli_default_migrates_only_completed_legacy_one_shot_indexes() {
        let directory = tempfile::tempdir().unwrap();
        let (runtime, source, root) = fixture(directory.path());
        let runtime = runtime.with_complete_generations_for_new_roots(true);
        // A store holding the source, or inside it but not beneath a hidden
        // directory, would be refused by a complete build: the default leaves
        // such a build legacy, while an explicit opt-in still routes it (and
        // gets the overlap refusal).
        for overlapping in [source.join("store"), directory.path().to_path_buf()] {
            let mut build = runtime.clone();
            build.cli_input.index_dir = Some(overlapping.clone());
            assert!(
                build
                    .complete_generation_command_root(false)
                    .unwrap()
                    .is_none(),
                "{overlapping:?} overlaps the source"
            );
            assert_eq!(
                build.complete_generation_command_root(true).unwrap(),
                Some(overlapping)
            );
        }
        // The default in-project `.frankensearch` is inside the source beneath
        // a hidden directory, which a complete build accepts.
        let mut in_project = runtime.clone();
        in_project.cli_input.index_dir = Some(source.join(".frankensearch"));
        assert_eq!(
            in_project.complete_generation_command_root(false).unwrap(),
            Some(source.join(".frankensearch"))
        );
        // A build into a missing or empty root starts a complete store.
        assert_eq!(
            runtime.complete_generation_command_root(false).unwrap(),
            Some(root.clone())
        );
        fs::create_dir(&root).unwrap();
        assert_eq!(
            runtime.complete_generation_command_root(false).unwrap(),
            Some(root)
        );
        // Only a build chooses a layout.
        let search = search_runtime(&runtime);
        assert!(
            search
                .complete_generation_command_root(false)
                .unwrap()
                .is_none()
        );
        // An interrupted or only partially recognizable legacy build keeps its
        // layout unless the build opts it in explicitly.
        for marker in LEGACY_INDEX_ENTRIES {
            let legacy = directory.path().join(format!("legacy-{marker}"));
            fs::create_dir(&legacy).unwrap();
            fs::write(legacy.join(marker), b"").unwrap();
            let mut build = runtime.clone();
            build.cli_input.index_dir = Some(legacy.clone());
            assert!(
                build
                    .complete_generation_command_root(false)
                    .unwrap()
                    .is_none(),
                "{marker} alone does not prove a completed legacy predecessor"
            );
            let mut watch = build.clone();
            watch.cli_input.command = CliCommand::Watch;
            watch.config.indexing.watch_mode = true;
            assert!(
                watch
                    .complete_generation_command_root(false)
                    .unwrap()
                    .is_none(),
                "{marker} alone must not be auto-promoted by watch"
            );
            assert_eq!(
                build.complete_generation_command_root(true).unwrap(),
                Some(legacy)
            );
        }

        // A completed legacy predecessor migrates on the default one-shot or
        // watch-start route. Once staging exists, every command stays on
        // complete-store authority; an absent pointer is not evidence for a
        // legacy fallback.
        let legacy = directory.path().join("legacy-complete");
        fs::create_dir(&legacy).unwrap();
        let sentinel = IndexSentinel {
            schema_version: 1,
            generation_complete: true,
            generated_at_ms: 1,
            command: "index".to_owned(),
            target_root: source.display().to_string(),
            index_root: legacy.display().to_string(),
            discovered_files: 1,
            indexed_files: 1,
            skipped_files: 0,
            reason_codes: Vec::new(),
            total_canonical_bytes: 1,
            source_hash_hex: "fixture".to_owned(),
            fast_window_max_per_file: 1,
        };
        runtime.write_index_sentinel(&legacy, &sentinel).unwrap();
        let mut build = runtime.clone();
        build.cli_input.index_dir = Some(legacy.clone());
        assert_eq!(
            build.complete_generation_command_root(false).unwrap(),
            Some(legacy.clone()),
            "a healthy legacy one-shot rebuild should stage an immutable successor"
        );
        let mut watch = build.clone();
        watch.cli_input.command = CliCommand::Watch;
        watch.config.indexing.watch_mode = true;
        assert_eq!(
            watch.complete_generation_command_root(false).unwrap(),
            Some(legacy.clone()),
            "Linux-default watch should promote a completed legacy root"
        );
        let mut index_watch = build.clone();
        index_watch.cli_input.watch = true;
        index_watch.config.indexing.watch_mode = true;
        assert_eq!(
            index_watch.complete_generation_command_root(false).unwrap(),
            Some(legacy.clone()),
            "index --watch should promote a completed legacy root"
        );
        let disabled = build.clone().with_complete_generations_for_new_roots(false);
        assert!(
            disabled
                .complete_generation_command_root(false)
                .unwrap()
                .is_none(),
            "an explicit false policy must retain the legacy layout"
        );
        let mut disabled_watch = watch.with_complete_generations_for_new_roots(false);
        disabled_watch.config.indexing.watch_mode = true;
        assert!(
            disabled_watch
                .complete_generation_command_root(false)
                .unwrap()
                .is_none(),
            "an explicit false policy must retain the legacy watcher"
        );
        fs::create_dir(legacy.join("generations")).unwrap();
        let search = search_runtime(&build);
        assert_eq!(
            search.complete_generation_command_root(false).unwrap(),
            Some(legacy.clone()),
            "search must refuse absent complete selection, never reactivate legacy data"
        );
        let mut status = build.clone();
        status.cli_input.command = CliCommand::Status;
        assert_eq!(
            status.complete_generation_command_root(false).unwrap(),
            Some(legacy.clone()),
            "status must inspect complete-store authority, not stale legacy data"
        );
        let mut daemon = build.clone();
        daemon.cli_input.command = CliCommand::Daemon;
        assert_eq!(
            daemon.complete_generation_command_root(false).unwrap(),
            Some(legacy.clone()),
            "daemon must not fall back to the legacy mutating path during migration"
        );
        let mut append = build.clone();
        append.cli_input.command = CliCommand::AppendBatch;
        assert_eq!(
            append.complete_generation_command_root(false).unwrap(),
            Some(legacy.clone()),
            "mutators must not write into the predecessor during migration"
        );
        fs::write(legacy.join(COMPLETE_GENERATION_POINTER), b"corrupt-pointer").unwrap();
        assert_eq!(
            search.complete_generation_command_root(false).unwrap(),
            Some(legacy),
            "once selection exists, read-only commands must never hide it by falling back"
        );
    }

    #[test]
    fn a_store_may_sit_in_its_source_only_beneath_a_hidden_directory() {
        let source = Path::new("/work/source");
        for (store, overlaps) in [
            ("/work/source", true),
            ("/work", true),
            ("/work/source/store", true),
            ("/work/source/docs/index", true),
            ("/work/source/.frankensearch", false),
            ("/work/source/.cache/fsfs/store", false),
            ("/work/source-store", false),
            ("/elsewhere/store", false),
        ] {
            assert_eq!(
                store_overlaps_source(Path::new(store), source),
                overlaps,
                "{store}"
            );
        }
    }

    #[test]
    fn complete_index_builds_into_a_hidden_store_inside_the_source() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let (mut runtime, source, _) = fixture(directory.path());
            let root = source.join(".frankensearch");
            runtime.cli_input.index_dir = Some(root.clone());
            // Unhide the store: discovery now walks into it, so only the
            // build's path exclusion keeps its generations out of the sources.
            fs::write(source.join(".ignore"), "!.frankensearch/\n").unwrap();
            for build in 0..2 {
                let receipt = publish(&runtime, &cx, &root).await;
                assert_eq!(
                    receipt["data"]["discovered_files"], 1,
                    "build {build}: {receipt}"
                );
                assert_eq!(
                    receipt["data"]["indexed_files"], 1,
                    "build {build}: {receipt}"
                );
            }
            let mut output = Vec::new();
            Box::pin(
                search_runtime(&runtime).run_complete_generation_search_with_writer(
                    &cx,
                    &root,
                    &mut output,
                ),
            )
            .await
            .unwrap();
            let search: serde_json::Value = serde_json::from_slice(&output).unwrap();
            assert_eq!(
                search["data"]["hits"].as_array().unwrap().len(),
                1,
                "{search}"
            );
            assert_eq!(search["data"]["hits"][0]["path"], "alpha.md", "{search}");

            // A store inside the source but not beneath a hidden directory is
            // refused before anything is created.
            let visible = source.join("store");
            runtime.cli_input.index_dir = Some(visible.clone());
            let error = runtime
                .run_complete_generation_index_with_writer(&cx, &visible, &mut Vec::new())
                .await
                .unwrap_err();
            assert!(error.to_string().contains("overlap"), "{error}");
            assert!(!visible.exists());
        });
    }

    #[test]
    fn reindex_requires_explicit_source_root_replacement() {
        run_test_with_cx(|cx| async move {
            for layout in ["legacy", "complete", "legacy-upgrade"] {
                let directory = tempfile::tempdir().unwrap();
                let (mut runtime, source, root) = fixture(directory.path());
                let source = fs::canonicalize(source).unwrap();
                runtime.config.pressure.degradation_override =
                    crate::config::DegradationOverrideMode::ForceLexicalOnly;
                fs::write(source.join("alpha.md"), "originalrootmarker zebra").unwrap();
                let nested = source.join("nested");
                fs::create_dir(&nested).unwrap();
                fs::write(nested.join("alpha.md"), "nestedrootmarker giraffe").unwrap();
                let other = directory.path().join("other");
                fs::create_dir(&other).unwrap();
                fs::write(other.join("alpha.md"), "replacementrootmarker yak").unwrap();
                let other = fs::canonicalize(other).unwrap();

                let complete = layout != "legacy";
                if layout == "complete" {
                    publish(&runtime, &cx, &root).await;
                } else {
                    runtime
                        .run_one_shot_index_scaffold(&cx, CliCommand::Index)
                        .await
                        .unwrap();
                }
                let predecessor = if layout == "complete" {
                    CompleteGenerationStore::open(&cx, &root)
                        .unwrap()
                        .active(&cx)
                        .unwrap()
                } else {
                    None
                };
                let previous_root = predecessor.as_ref().map_or(root.as_path(), |p| p.path());
                let old_reader = FsfsRuntime::open_explain_lexical_index(&cx, previous_root)
                    .await
                    .unwrap();
                let before = sealed_inventory(&root);
                let predecessor_before = predecessor
                    .as_ref()
                    .map(|generation| sealed_inventory(generation.path()));

                for target in [&nested, &other] {
                    let mut changed = runtime.clone();
                    changed.cli_input.target_path = Some(target.clone());
                    let error = if complete {
                        changed
                            .run_complete_generation_index_with_writer(&cx, &root, &mut Vec::new())
                            .await
                            .unwrap_err()
                    } else {
                        changed
                            .run_one_shot_index_scaffold(&cx, CliCommand::Index)
                            .await
                            .unwrap_err()
                    };
                    assert!(
                        matches!(&error, SearchError::InvalidConfig { field, reason, .. }
                            if field == "cli.index.target"
                                && reason.contains(&source.display().to_string())
                                && reason.contains("--full")
                                && reason.contains("--force")),
                        "{layout}: {error}",
                    );
                    assert_eq!(sealed_inventory(&root), before, "{layout}");
                    if layout == "legacy-upgrade" {
                        assert!(!root.join("generations").exists());
                        assert!(!root.join(COMPLETE_GENERATION_POINTER).exists());
                    }
                    let hits = old_reader
                        .search_doc_ids(&cx, "originalrootmarker", 10)
                        .unwrap();
                    assert_eq!(hits.len(), 1, "{layout}");
                    assert_eq!(hits[0].document_id, "alpha.md");
                    assert!(
                        old_reader
                            .search_doc_ids(&cx, "replacementrootmarker", 10)
                            .unwrap()
                            .is_empty()
                    );
                }

                // An alias of the recorded root is still the same source.
                let alias = directory.path().join("source-alias");
                std::os::unix::fs::symlink(&source, &alias).unwrap();
                let mut same = runtime.clone();
                same.cli_input.target_path = Some(alias);
                same.validate_index_source_root(
                    previous_root,
                    &same.resolve_target_root().unwrap(),
                )
                .unwrap();

                // --full/--force is the deliberate replacement path. The new
                // source may reuse alpha.md only after that explicit request.
                let mut replacement = runtime.clone();
                replacement.cli_input.target_path = Some(other.clone());
                replacement.cli_input.full_reindex = true;
                let successor = if complete {
                    publish(&replacement, &cx, &root).await;
                    CompleteGenerationStore::open(&cx, &root)
                        .unwrap()
                        .active(&cx)
                        .unwrap()
                } else {
                    replacement
                        .run_one_shot_index_scaffold(&cx, CliCommand::Index)
                        .await
                        .unwrap();
                    None
                };
                let selected = successor.as_ref().map_or(root.as_path(), |p| p.path());
                let sentinel = FsfsRuntime::read_index_sentinel(selected).unwrap().unwrap();
                assert_eq!(Path::new(&sentinel.target_root), other);
                let reader = FsfsRuntime::open_explain_lexical_index(&cx, selected)
                    .await
                    .unwrap();
                let hits = reader
                    .search_doc_ids(&cx, "replacementrootmarker", 10)
                    .unwrap();
                assert_eq!(hits.len(), 1, "{layout}");
                assert_eq!(hits[0].document_id, "alpha.md");
                assert!(
                    reader
                        .search_doc_ids(&cx, "originalrootmarker", 10)
                        .unwrap()
                        .is_empty()
                );
                replacement.cli_input.full_reindex = false;
                replacement
                    .validate_index_source_root(selected, &other)
                    .unwrap();
                assert!(
                    runtime
                        .validate_index_source_root(selected, &source)
                        .is_err()
                );
                if let Some(predecessor) = predecessor {
                    assert_eq!(
                        sealed_inventory(predecessor.path()),
                        predecessor_before.unwrap(),
                    );
                }
            }
        });
    }

    #[test]
    fn interrupted_first_build_keeps_its_recorded_source_root() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let (mut runtime, source, root) = fixture(directory.path());
            let source = fs::canonicalize(source).unwrap();
            runtime.config.pressure.degradation_override =
                crate::config::DegradationOverrideMode::ForceLexicalOnly;
            fs::create_dir(&root).unwrap();
            let checkpoint = IndexingCheckpoint {
                schema_version: INDEXING_CHECKPOINT_SCHEMA_VERSION,
                target_root: source.display().to_string(),
                index_root: root.display().to_string(),
                started_at_ms: 1,
                updated_at_ms: 1,
                embedder_id: "lexical-only".to_owned(),
                embedder_dimension: 0,
                embedder_is_hash_fallback: false,
                artifacts_durable: false,
                source_hash_hex: String::new(),
                reason_codes: Vec::new(),
                files: BTreeMap::new(),
                discovered_files: 0,
                skipped_files: 0,
                fast_window_max_per_file: 1,
                content_skipped: BTreeMap::new(),
            };
            write_indexing_checkpoint(&root, &checkpoint).unwrap();
            drop(crate::lifecycle::PublicationLease::acquire(&root).unwrap());
            runtime.validate_index_source_root(&root, &source).unwrap();
            let before = sealed_inventory(&root);
            let other = directory.path().join("other");
            fs::create_dir(&other).unwrap();
            runtime.cli_input.target_path = Some(other);
            for complete in [false, true] {
                let error = if complete {
                    runtime
                        .run_complete_generation_index_with_writer(&cx, &root, &mut Vec::new())
                        .await
                        .unwrap_err()
                } else {
                    runtime
                        .run_one_shot_index_scaffold(&cx, CliCommand::Index)
                        .await
                        .unwrap_err()
                };
                assert!(
                    matches!(error, SearchError::InvalidConfig { ref field, .. }
                        if field == "cli.index.target"),
                    "{error}",
                );
                assert_eq!(sealed_inventory(&root), before);
                assert!(!root.join("generations").exists());
            }
        });
    }

    #[test]
    fn complete_cli_does_not_treat_a_dangling_selection_as_a_legacy_root() {
        let directory = tempfile::tempdir().unwrap();
        let (runtime, _, root) = fixture(directory.path());
        fs::create_dir(&root).unwrap();
        std::os::unix::fs::symlink("absent", root.join(COMPLETE_GENERATION_POINTER)).unwrap();
        assert_eq!(
            runtime.complete_generation_command_root(false).unwrap(),
            Some(root)
        );
    }

    #[test]
    fn complete_cli_rejects_fixed_authority_before_complete_or_legacy_routing() {
        let directory = tempfile::tempdir().unwrap();
        let (runtime, _, root) = fixture(directory.path());
        fs::create_dir(&root).unwrap();
        let authority =
            root.join(frankensearch_index::generation_root::GENERATION_ROOT_AUTHORITY_FILE_NAME);
        fs::write(&authority, b"fixed authority").unwrap();
        let nested = root.join("existing");
        fs::create_dir(&nested).unwrap();
        let alias = directory.path().join("authority-alias");
        std::os::unix::fs::symlink(&nested, &alias).unwrap();

        for attempted in [
            root.clone(),
            nested.clone(),
            nested.join("missing-index"),
            alias.clone(),
            alias.join("missing-index"),
        ] {
            for command in [
                CliCommand::Index,
                CliCommand::Watch,
                CliCommand::Search,
                CliCommand::Status,
                CliCommand::Doctor,
                CliCommand::Serve,
                CliCommand::Daemon,
            ] {
                let mut input = runtime.cli_input.clone();
                input.command = command;
                input.index_dir = Some(attempted.clone());
                input.query = Some("sharedtoken".to_owned());
                let attempted_runtime = runtime.clone().with_cli_input(input);
                for initialize in [false, true] {
                    let error = attempted_runtime
                        .complete_generation_command_root(initialize)
                        .expect_err("foreign authority cannot select either fsfs route");
                    assert!(
                        matches!(
                            &error,
                            SearchError::InvalidConfig { field, .. } if field == "fsfs.index_root"
                        ),
                        "{command:?}: {error}",
                    );
                }
            }
        }
        assert_eq!(fs::read(&authority).unwrap(), b"fixed authority");
        assert_eq!(fs::read_dir(&root).unwrap().count(), 2);
        assert_eq!(fs::read_dir(&nested).unwrap().count(), 0);
    }

    #[test]
    fn complete_cli_rejects_foreign_authority_even_with_a_complete_selection() {
        let directory = tempfile::tempdir().unwrap();
        let (runtime, _, root) = fixture(directory.path());
        fs::create_dir(&root).unwrap();
        std::os::unix::fs::symlink(
            "absent-authority",
            root.join(frankensearch_index::generation_root::GENERATION_ROOT_AUTHORITY_FILE_NAME),
        )
        .unwrap();
        let selection = root.join(COMPLETE_GENERATION_POINTER);
        fs::write(&selection, b"must not be adopted or repaired").unwrap();
        fs::create_dir(root.join("generations")).unwrap();

        for attempted in [&runtime, &search_runtime(&runtime)] {
            for initialize in [false, true] {
                let error = attempted
                    .complete_generation_command_root(initialize)
                    .expect_err("a complete selection cannot override fixed authority");
                assert!(error.to_string().contains("fixed-authority"), "{error}");
            }
        }
        assert_eq!(
            fs::read(&selection).unwrap(),
            b"must not be adopted or repaired"
        );
        assert_eq!(fs::read_dir(&root).unwrap().count(), 3);
        assert_eq!(fs::read_dir(root.join("generations")).unwrap().count(), 0);
    }

    #[test]
    fn complete_cli_refuses_new_indexes_beneath_published_generations() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let (runtime, _, root) = fixture(directory.path());
            publish(&runtime, &cx, &root).await;
            let store = CompleteGenerationStore::open(&cx, &root).unwrap();
            let generation = store.active(&cx).unwrap().unwrap();
            let manifest_path = generation.path().join(COMPLETE_GENERATION_MANIFEST);
            let before = fs::read(&manifest_path).unwrap();
            let pointer = fs::read(root.join(COMPLETE_GENERATION_POINTER)).unwrap();
            let explicit_child = generation.path().join("new-explicit-index");
            let mut explicit_input = runtime.cli_input.clone();
            explicit_input.index_dir = Some(explicit_child.clone());
            let explicit = runtime.clone().with_cli_input(explicit_input);

            // A real existing component supplies the nested target. The
            // default relative index directory would be a new child beneath
            // that target, so an exact-root-only marker check misses it.
            let target = generation.path().join("lexical");
            assert!(target.is_dir());
            let mut nested_input = runtime.cli_input.clone();
            nested_input.target_path = Some(target.clone());
            nested_input.index_dir = None;
            let mut nested = runtime.clone().with_cli_input(nested_input);
            "new-relative-index".clone_into(&mut nested.config.storage.index_dir);
            let relative_child = target.join("new-relative-index");

            for attempted in [&explicit, &nested] {
                for initialize in [false, true] {
                    let error = attempted
                        .run_mode_with_complete_generations(
                            &cx,
                            InterfaceMode::Cli,
                            None,
                            initialize,
                        )
                        .await
                        .expect_err("dispatch must refuse a write below a sealed generation");
                    assert!(
                        matches!(
                            error,
                            SearchError::InvalidConfig { ref field, .. }
                                if field == "complete_generation.root"
                        ),
                        "{error}",
                    );
                    // active() rehashes the complete inventory, so this
                    // verifies every original file and excludes new entries.
                    assert_eq!(store.active(&cx).unwrap(), Some(generation.clone()));
                    assert_eq!(fs::read(&manifest_path).unwrap(), before);
                    assert_eq!(
                        fs::read(root.join(COMPLETE_GENERATION_POINTER)).unwrap(),
                        pointer
                    );
                    assert!(!explicit_child.exists());
                    assert!(!relative_child.exists());
                }
            }
        });
    }

    #[test]
    fn historical_cli_search_and_explain_admit_the_receipted_generation() {
        use crate::stream_protocol::{StreamEvent, StreamTerminalStatus};

        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let (mut runtime, source, root) = fixture(directory.path());
            runtime.config.pressure.degradation_override =
                crate::config::DegradationOverrideMode::ForceLexicalOnly;
            runtime.generation_retention = GenerationRetention::Off;
            fs::write(
                source.join("alpha.md"),
                "sharedtoken originalrelic document",
            )
            .unwrap();
            let first = publish(&runtime, &cx, &root).await;
            let old_id = first["data"]["generation_id"].as_str().unwrap();
            let old_digest = first["data"]["manifest_sha256"].as_str().unwrap();
            let old_path = Path::new(first["data"]["generation_path"].as_str().unwrap());
            let old_bytes = sealed_inventory(old_path);
            fs::write(source.join("alpha.md"), "sharedtoken replacement document").unwrap();
            fs::write(source.join("beta.md"), "sharedtoken added document").unwrap();
            let current = publish(&runtime, &cx, &root).await;
            let selected = fs::read(root.join(COMPLETE_GENERATION_POINTER)).unwrap();
            let mut output = Vec::new();
            let active = search_runtime(&runtime);
            Box::pin(active.run_complete_generation_search_with_writer(&cx, &root, &mut output))
                .await
                .unwrap();
            let value: serde_json::Value = serde_json::from_slice(&output).unwrap();
            assert_eq!(value["data"]["hits"].as_array().unwrap().len(), 2);

            let input = crate::adapters::cli::parse_cli_args([
                "search",
                "sharedtoken",
                "--index-dir",
                root.to_str().unwrap(),
                "--generation",
                old_id,
                "--manifest-sha256",
                old_digest,
                "--filter=path:alpha.md",
                "--format=json",
            ])
            .unwrap();
            let historical = runtime.clone().with_cli_input(input);
            assert!(!historical.cli_input.daemon);
            assert_eq!(
                historical
                    .complete_generation_command_root(false)
                    .unwrap()
                    .as_deref(),
                Some(root.as_path())
            );
            output.clear();
            Box::pin(historical.run_complete_generation_search_with_writer(
                &cx,
                &root,
                &mut output,
            ))
            .await
            .unwrap();
            let value: serde_json::Value = serde_json::from_slice(&output).unwrap();
            let old_hits = value["data"]["hits"].clone();
            assert_eq!(old_hits.as_array().unwrap().len(), 1);
            assert!(
                old_hits[0]["snippet"]
                    .as_str()
                    .unwrap()
                    .contains("originalrelic")
            );

            // The predecessor selector must reach the same ranked page and
            // explanations in both buffered and streamed search. The current
            // answer above deliberately contains different content and IDs.
            let input = crate::adapters::cli::parse_cli_args([
                "search",
                "sharedtoken",
                "--index-dir",
                root.to_str().unwrap(),
                "--previous",
                "--filter=path:alpha.md",
                "--format=json",
            ])
            .unwrap();
            let mut previous = runtime.clone().with_cli_input(input);
            assert!(!previous.cli_input.daemon);
            output.clear();
            Box::pin(previous.run_complete_generation_search_with_writer(&cx, &root, &mut output))
                .await
                .unwrap();
            let page: serde_json::Value = serde_json::from_slice(&output).unwrap();
            assert_eq!(page["data"]["hits"], old_hits);
            previous.cli_input.stream = true;
            previous.cli_input.format = OutputFormat::Jsonl;
            output.clear();
            Box::pin(previous.run_complete_generation_search_with_writer(&cx, &root, &mut output))
                .await
                .unwrap();
            let frames = expansion_stream_frames(OutputFormat::Jsonl, &output);
            let mut results = 0;
            for frame in &frames {
                if let StreamEvent::Result(result) = &frame.event {
                    assert_eq!(result.item.path, "alpha.md");
                    assert!(
                        result
                            .item
                            .snippet
                            .as_deref()
                            .unwrap()
                            .contains("originalrelic")
                    );
                    results += 1;
                }
            }
            assert!(results > 0);
            assert!(
                matches!(frames.last().map(|f| &f.event), Some(StreamEvent::Terminal(end)) if end.status == StreamTerminalStatus::Completed)
            );
            assert_eq!(
                fs::read(root.join(COMPLETE_GENERATION_POINTER)).unwrap(),
                selected
            );
            let previous_explain = runtime.clone().with_cli_input(
                crate::adapters::cli::parse_cli_args([
                    "explain",
                    "R0",
                    "--previous",
                    "--index-dir",
                    root.to_str().unwrap(),
                    "--format=json",
                ])
                .unwrap(),
            );
            output.clear();
            Box::pin(
                previous_explain.run_complete_generation_explain_with_writer(
                    &cx,
                    &root,
                    &mut output,
                ),
            )
            .await
            .unwrap();
            let page: serde_json::Value = serde_json::from_slice(&output).unwrap();
            assert_eq!(page["data"]["query"], "sharedtoken");

            let mut explain = historical.clone();
            explain.cli_input.command = CliCommand::Explain;
            explain.cli_input.result_id = Some("R0".to_owned());
            output.clear();
            Box::pin(explain.run_complete_generation_explain_with_writer(&cx, &root, &mut output))
                .await
                .unwrap();
            let value: serde_json::Value = serde_json::from_slice(&output).unwrap();
            assert_eq!(value["data"]["query"], "sharedtoken");
            explain.cli_input.generation_id = None;
            explain.cli_input.generation_manifest_sha256 = None;
            assert!(
                Box::pin(explain.run_complete_generation_explain_with_writer(
                    &cx,
                    &root,
                    &mut Vec::new()
                ))
                .await
                .is_err()
            );

            // Cache the current answer between historical reads, then damage
            // selection. Neither event can redirect the receipted query.
            output.clear();
            Box::pin(active.run_complete_generation_search_with_writer(&cx, &root, &mut output))
                .await
                .unwrap();
            let value: serde_json::Value = serde_json::from_slice(&output).unwrap();
            assert_eq!(value["data"]["hits"].as_array().unwrap().len(), 2);
            fs::write(
                root.join(COMPLETE_GENERATION_POINTER),
                b"damaged selector\n",
            )
            .unwrap();
            output.clear();
            assert!(
                Box::pin(previous.run_complete_generation_search_with_writer(
                    &cx,
                    &root,
                    &mut output
                ))
                .await
                .is_err()
            );
            assert!(output.is_empty());
            output.clear();
            Box::pin(historical.run_complete_generation_search_with_writer(
                &cx,
                &root,
                &mut output,
            ))
            .await
            .unwrap();
            let value: serde_json::Value = serde_json::from_slice(&output).unwrap();
            assert_eq!(value["data"]["hits"], old_hits);
            assert!(
                Box::pin(active.run_complete_generation_search_with_writer(
                    &cx,
                    &root,
                    &mut Vec::new()
                ))
                .await
                .is_err()
            );

            // Public library dispatch must honor the same receipt as main,
            // even when the active selection cannot be admitted.
            Box::pin(historical.run_cli(&cx)).await.unwrap();
            let mut direct_explain = historical.clone();
            direct_explain.cli_input.command = CliCommand::Explain;
            direct_explain.cli_input.result_id = Some("R0".to_owned());
            Box::pin(direct_explain.run_mode(&cx, InterfaceMode::Cli))
                .await
                .unwrap();
            assert!(
                Box::pin(historical.run_mode(&cx, InterfaceMode::Tui))
                    .await
                    .is_err()
            );

            let mut stream = historical.clone();
            stream.cli_input.stream = true;
            stream.cli_input.format = OutputFormat::Jsonl;
            output.clear();
            Box::pin(stream.run_complete_generation_search_with_writer(&cx, &root, &mut output))
                .await
                .unwrap();
            let frames = expansion_stream_frames(OutputFormat::Jsonl, &output);
            let streamed_hits: Vec<_> = frames
                .iter()
                .filter_map(|frame| match &frame.event {
                    StreamEvent::Result(result) => Some(&result.item),
                    _ => None,
                })
                .collect();
            assert!(!streamed_hits.is_empty());
            let expected_path = old_hits[0]["path"].as_str().unwrap();
            assert!(streamed_hits.iter().all(|hit| {
                hit.path == expected_path
                    && hit
                        .snippet
                        .as_deref()
                        .is_some_and(|snippet| snippet.contains("originalrelic"))
            }));
            assert!(matches!(frames.last().map(|frame| &frame.event),
                Some(StreamEvent::Terminal(terminal)) if terminal.status == StreamTerminalStatus::Completed));

            for digest in [
                "0".repeat(64),
                current["data"]["manifest_sha256"]
                    .as_str()
                    .unwrap()
                    .to_owned(),
            ] {
                let mut wrong = historical.clone();
                wrong.cli_input.generation_manifest_sha256 = Some(digest);
                output.clear();
                assert!(
                    Box::pin(wrong.run_complete_generation_search_with_writer(
                        &cx,
                        &root,
                        &mut output
                    ))
                    .await
                    .is_err()
                );
                assert!(output.is_empty());
            }
            let mut missing = historical.clone();
            missing.cli_input.generation_id = Some(format!(
                "g-{}-{}-{}",
                "0".repeat(32),
                "0".repeat(8),
                "0".repeat(16)
            ));
            output.clear();
            assert!(
                Box::pin(missing.run_complete_generation_search_with_writer(
                    &cx,
                    &root,
                    &mut output
                ))
                .await
                .is_err()
            );
            assert!(output.is_empty());
            assert!(Box::pin(missing.run_cli(&cx)).await.is_err());
            assert_eq!(sealed_inventory(old_path), old_bytes);
            assert_eq!(
                fs::read(root.join(COMPLETE_GENERATION_POINTER)).unwrap(),
                b"damaged selector\n"
            );
            fs::write(root.join(COMPLETE_GENERATION_POINTER), &selected).unwrap();
            let mut reader = runtime
                .open_historical_search(&cx, &root, old_id, old_digest)
                .await
                .unwrap();
            assert_eq!(reader.generation().id(), old_id);
            let results = reader.search(&cx, "originalrelic", 10).await.unwrap();
            assert_eq!(results.last().unwrap().hits.len(), 1);
        });
    }

    #[test]
    fn complete_cli_rebuild_and_json_search_preserve_an_open_predecessor() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let (runtime, source, root) = fixture(directory.path());
            let first_receipt = publish(&runtime, &cx, &root).await;
            let mut old = runtime.open_retained_search(&cx, &root).await.unwrap();
            fs::write(source.join("beta.md"), "sharedtoken beta document").unwrap();
            let second_receipt = publish(&runtime, &cx, &root).await;
            assert_ne!(
                first_receipt["data"]["generation_id"],
                second_receipt["data"]["generation_id"]
            );
            let mut output = Vec::new();
            Box::pin(
                search_runtime(&runtime).run_complete_generation_search_with_writer(
                    &cx,
                    &root,
                    &mut output,
                ),
            )
            .await
            .unwrap();
            let result: serde_json::Value = serde_json::from_slice(&output).unwrap();
            assert_eq!(result["data"]["hits"].as_array().unwrap().len(), 2);
            let old_results = old.search(&cx, "sharedtoken", 10).await.unwrap();
            assert_eq!(old_results.last().unwrap().hits.len(), 1);
            let store = CompleteGenerationStore::open(&cx, &root).unwrap();
            let current = store.active(&cx).unwrap().unwrap();
            assert_eq!(
                current.id(),
                second_receipt["data"]["generation_id"].as_str().unwrap()
            );
            assert!(
                FsfsRuntime::load_complete_explain_session_at_root(current.path())
                    .unwrap()
                    .is_none()
            );
        });
    }

    #[cfg(feature = "semantic-support")]
    #[test]
    fn complete_cli_cache_requires_exact_bundle_stamp_and_streams_without_retrieval() {
        run_test_with_cx(|cx| async move {
            let _embedders = RestoreDashboardEmbedders::install();
            let recorded = Arc::new(std::sync::Mutex::new(Vec::new()));
            set_test_fast_embedder(Some(Arc::new(DashboardEmbedder {
                identity: EmbeddingIdentityBundleV1::explicit_test_model("dashboard-fast", 3),
                category: ModelCategory::StaticEmbedder,
                recorded_texts: Some(Arc::clone(&recorded)),
            })));
            let directory = tempfile::tempdir().unwrap();
            let (runtime, _, root) = fixture(directory.path());
            publish(&runtime, &cx, &root).await;
            let mut search = search_runtime(&runtime);
            search.cli_input.query = Some("how to find sharedtoken document content".to_owned());
            let mut reader = search.open_retained_search(&cx, &root).await.unwrap();
            reader
                .runtime
                .enable_complete_generation_explanations(&root, &reader.generation)
                .unwrap();
            let sealed = sealed_inventory(reader.generation.path());
            recorded.lock().unwrap().clear();
            let mut cold = Vec::new();
            Box::pin(search.run_retained_search_with_writer(
                &cx,
                &root,
                reader,
                Instant::now(),
                &mut cold,
            ))
            .await
            .unwrap();
            assert!(
                !recorded.lock().unwrap().is_empty(),
                "cold query must execute its producer"
            );
            let cold: serde_json::Value = serde_json::from_slice(&cold).unwrap();

            let mut reader = search.open_retained_search(&cx, &root).await.unwrap();
            reader
                .runtime
                .enable_complete_generation_explanations(&root, &reader.generation)
                .unwrap();
            let query = search.cli_input.query.as_deref().unwrap();
            let mode = reader.search_mode().unwrap();
            let key = reader
                .runtime
                .search_cache_key(query, search.config.search.default_limit, mode)
                .unwrap();
            let fingerprint = reader.resources.generation_fingerprint.clone();
            let path = reader.runtime.search_cache_path(&key).unwrap();
            assert_eq!(
                path.parent().unwrap(),
                fs::canonicalize(&root).unwrap().join("query_cache")
            );
            let bytes = fs::read(&path).unwrap();
            let modified = fs::metadata(&path).unwrap().modified().unwrap();
            let record: super::super::SearchCacheRecord = serde_json::from_slice(&bytes).unwrap();
            assert!(
                reader
                    .runtime
                    .try_load_search_payload_cache(&key, &fingerprint)
                    .unwrap()
                    .is_some()
            );
            let historical =
                path.with_file_name(format!("{}.json", FsfsRuntime::search_cache_key_hash(&key)));
            fs::rename(&path, &historical).unwrap();
            assert!(
                reader
                    .runtime
                    .try_load_search_payload_cache(&key, &fingerprint)
                    .unwrap()
                    .is_some()
            );
            fs::rename(&historical, &path).unwrap();
            // Keep the key and index fingerprint exact so only the complete
            // bundle binding can reject a legacy, foreign or revised record.
            let stamp = record.complete_generation.as_ref().unwrap();
            for replacement in [
                None,
                Some(super::super::CompleteExplainGeneration {
                    id: "another-generation".to_owned(),
                    manifest_sha256: stamp.manifest_sha256.clone(),
                }),
                Some(super::super::CompleteExplainGeneration {
                    id: stamp.id.clone(),
                    manifest_sha256: "0".repeat(64),
                }),
            ] {
                let mut changed = record.clone();
                changed.complete_generation = replacement;
                fs::write(&path, serde_json::to_vec(&changed).unwrap()).unwrap();
                assert!(
                    reader
                        .runtime
                        .try_load_search_payload_cache(&key, &fingerprint)
                        .unwrap()
                        .is_none()
                );
            }
            fs::write(&path, &bytes).unwrap();
            fs::File::options()
                .write(true)
                .open(&path)
                .unwrap()
                .set_modified(modified)
                .unwrap();
            recorded.lock().unwrap().clear();
            search.cli_input.stream = true;
            search.cli_input.format = OutputFormat::Jsonl;
            let mut streamed = Vec::new();
            Box::pin(search.run_complete_generation_search_with_writer(&cx, &root, &mut streamed))
                .await
                .unwrap();
            assert!(
                recorded.lock().unwrap().is_empty(),
                "warm stream must replay without new embeddings"
            );
            let frames: Vec<StreamFrame<SearchHitPayload>> = streamed
                .split(|byte| *byte == b'\n')
                .filter(|line| !line.is_empty())
                .map(|line| serde_json::from_slice(line).unwrap())
                .collect();
            assert!(
                frames
                    .iter()
                    .all(|frame| crate::stream_protocol::validate_stream_frame(frame).valid)
            );
            assert!(frames.iter().any(|frame| matches!(&frame.event,
                crate::stream_protocol::StreamEvent::Result(result)
                    if result.item.path == cold["data"]["hits"][0]["path"])));
            assert!(matches!(frames.last().unwrap().event,
                crate::stream_protocol::StreamEvent::Terminal(ref terminal)
                    if terminal.status == crate::stream_protocol::StreamTerminalStatus::Completed));
            assert_eq!(fs::read(&path).unwrap(), bytes);
            assert_eq!(fs::metadata(&path).unwrap().modified().unwrap(), modified);
            assert_eq!(sealed_inventory(reader.generation.path()), sealed);
            assert!(!reader.generation.path().join("query_cache").exists());

            // Both filenames can contain valid bytes reached through an
            // invalid entry. Only actual regular files may supply answers.
            let saved = directory.path().join("saved-answer.json");
            fs::rename(&path, &saved).unwrap();
            std::os::unix::fs::symlink(&saved, &historical).unwrap();
            assert!(
                reader
                    .runtime
                    .try_load_search_payload_cache(&key, &fingerprint)
                    .unwrap_err()
                    .to_string()
                    .contains("non-symlink regular file")
            );
            fs::rename(&historical, directory.path().join("historical-link")).unwrap();

            // A bad canonical entry is a read failure even when the older
            // filename holds a valid record for the selected generation.
            fs::copy(&saved, &historical).unwrap();
            std::os::unix::fs::symlink(&saved, &path).unwrap();
            assert!(
                reader
                    .runtime
                    .try_load_search_payload_cache(&key, &fingerprint)
                    .unwrap_err()
                    .to_string()
                    .contains("non-symlink regular file")
            );
            fs::rename(&path, directory.path().join("canonical-link")).unwrap();
            #[cfg(target_os = "linux")]
            rustix::fs::mkfifoat(rustix::fs::CWD, &path, rustix::fs::Mode::RUSR).unwrap();
            #[cfg(not(target_os = "linux"))]
            fs::write(&path, b"{not json").unwrap();

            recorded.lock().unwrap().clear();
            search.cli_input.stream = false;
            search.cli_input.format = OutputFormat::Json;
            let mut recovered = Vec::new();
            Box::pin(search.run_complete_generation_search_with_writer(&cx, &root, &mut recovered))
                .await
                .unwrap();
            let recovered: serde_json::Value = serde_json::from_slice(&recovered).unwrap();
            assert_eq!(recovered["data"]["hits"], cold["data"]["hits"]);
            assert!(
                !recorded.lock().unwrap().is_empty(),
                "live retrieval must rebuild the answer"
            );
            assert!(fs::symlink_metadata(&path).unwrap().is_file());
            assert_eq!(fs::read(&historical).unwrap(), bytes);
            assert_eq!(sealed_inventory(reader.generation.path()), sealed);
        });
    }

    #[cfg(feature = "semantic-support")]
    #[test]
    fn complete_cli_cache_refuses_symlink_redirect_into_a_sealed_bundle() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let (runtime, _, root) = fixture(directory.path());
            publish(&runtime, &cx, &root).await;
            let search = search_runtime(&runtime);
            let mut reader = search.open_retained_search(&cx, &root).await.unwrap();
            reader
                .runtime
                .enable_complete_generation_explanations(&root, &reader.generation)
                .unwrap();
            let before = sealed_inventory(reader.generation.path());
            std::os::unix::fs::symlink(reader.generation.path(), root.join("query_cache")).unwrap();
            let mode = reader.search_mode().unwrap();
            let key = reader
                .runtime
                .search_cache_key("sharedtoken", search.config.search.default_limit, mode)
                .unwrap();
            assert!(
                reader
                    .runtime
                    .try_load_search_payload_cache(&key, &reader.resources.generation_fingerprint)
                    .unwrap_err()
                    .to_string()
                    .contains("symlink")
            );
            let mut output = Vec::new();
            Box::pin(search.run_complete_generation_search_with_writer(&cx, &root, &mut output))
                .await
                .unwrap();
            let result: serde_json::Value = serde_json::from_slice(&output).unwrap();
            assert_eq!(result["data"]["hits"].as_array().unwrap().len(), 1);
            assert_eq!(sealed_inventory(reader.generation.path()), before);
            assert!(!reader.runtime.search_cache_path(&key).unwrap().exists());
            let store = CompleteGenerationStore::open(&cx, &root).unwrap();
            assert_eq!(store.active(&cx).unwrap().unwrap(), reader.generation);
        });
    }

    #[cfg(feature = "semantic-support")]
    #[test]
    fn complete_cli_inline_explanations_match_buffered_and_streamed_rankings() {
        let scheduler = asupersync::runtime::RuntimeBuilder::current_thread()
            .blocking_threads(0, 2)
            .build()
            .unwrap();
        scheduler.block_on(async move {
            let cx = Cx::current().expect("runtime installs a spawn-capable context");
            let _embedders = RestoreDashboardEmbedders::install();
            let directory = tempfile::tempdir().unwrap();
            let (mut runtime, _, root) = fixture(directory.path());
            runtime.config.search.fast_only = false;
            runtime.config.search.quality_timeout_ms = 5_000;
            "all-minilm-l6-v2".clone_into(&mut runtime.config.indexing.quality_model);
            publish(&runtime, &cx, &root).await;
            let store = CompleteGenerationStore::open(&cx, &root).unwrap();
            let selected = store.active(&cx).unwrap().unwrap();
            let sealed = sealed_inventory(selected.path());
            let mut search = search_runtime(&runtime);
            search.config.search.explain = true;
            search.cli_input.query = Some("how to find sharedtoken document content".to_owned());
            let mut buffered = Vec::new();
            Box::pin(search.run_complete_generation_search_with_writer(&cx, &root, &mut buffered))
                .await
                .unwrap();
            let envelope: OutputEnvelope<crate::output_schema::SearchPayload> =
                serde_json::from_slice(&buffered).unwrap();
            assert!(envelope.ok);
            let payload = envelope.data.unwrap();
            assert_eq!(payload.phase, SearchOutputPhase::Refined);
            assert!(!payload.hits.is_empty());
            assert_eq!(payload.explanations.len(), payload.hits.len());
            for hit in &payload.hits {
                let explanation = &payload.explanations[&hit.path];
                assert_eq!(explanation.doc_id, hit.path);
                assert_eq!(explanation.final_score, hit.score);
                assert_eq!(
                    explanation.phase,
                    frankensearch_core::ExplanationPhase::Refined
                );
                for source in [
                    crate::explanation_payload::ScoreComponentSource::SemanticFast,
                    crate::explanation_payload::ScoreComponentSource::SemanticQuality,
                ] {
                    assert!(
                        explanation
                            .components
                            .iter()
                            .any(|component| component.source == source)
                    );
                }
                assert_eq!(
                    explanation.fusion.as_ref().unwrap().lexical_rank,
                    hit.lexical_rank
                );
            }
            assert!(!payload.explanation_warnings.iter().any(|warning| {
                warning.code == crate::output_schema::OutputWarningCode::BM25_STATS_UNAVAILABLE
            }));

            search.cli_input.format = OutputFormat::Table;
            let mut table = Vec::new();
            Box::pin(search.run_complete_generation_search_with_writer(&cx, &root, &mut table))
                .await
                .unwrap();
            let table = String::from_utf8(table).unwrap();
            assert!(table.contains("Result ID: R0"));
            assert!(table.contains("Lexical (BM25):"));

            search.cli_input.format = OutputFormat::Jsonl;
            search.cli_input.stream = true;
            let mut streamed = Vec::new();
            Box::pin(search.run_complete_generation_search_with_writer(&cx, &root, &mut streamed))
                .await
                .unwrap();
            let frames: Vec<StreamFrame<SearchHitPayload>> = streamed
                .split(|byte| *byte == b'\n')
                .filter(|line| !line.is_empty())
                .map(|line| serde_json::from_slice(line).unwrap())
                .collect();
            let mut explained = BTreeMap::new();
            let mut result_seen = false;
            for (sequence, frame) in frames.iter().enumerate() {
                assert_eq!(frame.seq, u64::try_from(sequence).unwrap());
                assert!(crate::stream_protocol::validate_stream_frame(frame).valid);
                match &frame.event {
                    crate::stream_protocol::StreamEvent::Result(_) => result_seen = true,
                    crate::stream_protocol::StreamEvent::Explain(event) => {
                        assert!(result_seen, "Initial must precede explanations");
                        assert_eq!(event.explanation.query, payload.query);
                        let ranking = &event.explanation.ranking;
                        explained.insert(ranking.doc_id.clone(), ranking.clone());
                    }
                    _ => {}
                }
            }
            assert_eq!(explained, payload.explanations);
            assert!(matches!(frames.last().unwrap().event,
                crate::stream_protocol::StreamEvent::Terminal(ref terminal)
                    if terminal.status == crate::stream_protocol::StreamTerminalStatus::Completed));
            assert_eq!(store.active(&cx).unwrap().unwrap(), selected);
            assert_eq!(sealed_inventory(selected.path()), sealed);

            search.config.search.explain = false;
            search.cli_input.stream = false;
            let mut ordinary = Vec::new();
            Box::pin(search.run_complete_generation_search_with_writer(&cx, &root, &mut ordinary))
                .await
                .unwrap();
            let ordinary: serde_json::Value = serde_json::from_slice(&ordinary).unwrap();
            assert!(ordinary["data"].get("explanations").is_none());
            assert!(ordinary["data"].get("explanation_warnings").is_none());
        });
    }

    #[cfg(feature = "semantic-support")]
    #[test]
    fn complete_inline_explanations_keep_the_searched_generation_after_publication() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let (runtime, source, root) = fixture(directory.path());
            publish(&runtime, &cx, &root).await;
            let mut search = search_runtime(&runtime);
            search.config.search.explain = true;
            let mut reader = search.open_retained_search(&cx, &root).await.unwrap();
            reader
                .runtime
                .enable_complete_generation_explanations(&root, &reader.generation)
                .unwrap();
            let sealed = sealed_inventory(reader.generation.path());
            let mut artifacts = reader
                .runtime
                .execute_search_phase_artifacts_with_mode_using_resources(
                    &cx,
                    "sharedtoken",
                    10,
                    SearchExecutionMode::Full,
                    &mut reader.resources,
                    SearchExecutionFlags {
                        include_snippets: true,
                        persist_explain_session: false,
                    },
                    None,
                )
                .await
                .unwrap();
            let last = artifacts.last_mut().unwrap();
            fs::write(source.join("alpha.md"), "replacement no longer matches").unwrap();
            fs::write(source.join("beta.md"), "sharedtoken changed population").unwrap();
            publish(&runtime, &cx, &root).await;
            fs::create_dir(root.join("explain")).unwrap();
            fs::write(
                root.join(FSFS_COMPLETE_EXPLAIN_SESSION_FILE),
                "another query's partial context",
            )
            .unwrap();

            reader
                .runtime
                .attach_complete_search_explanations(&cx, last, &reader.resources)
                .unwrap();
            assert_eq!(last.payload.hits.len(), 1);
            let hit = &last.payload.hits[0];
            assert!(hit.path.ends_with("alpha.md"));
            assert_eq!(last.payload.explanations[&hit.path].final_score, hit.score);
            assert!(!last.payload.explanation_warnings.iter().any(|warning| {
                warning.code == crate::output_schema::OutputWarningCode::BM25_STATS_UNAVAILABLE
                    || warning.code
                        == crate::output_schema::OutputWarningCode::EXPLANATION_UNAVAILABLE
            }));
            assert_eq!(sealed_inventory(reader.generation.path()), sealed);
            let store = CompleteGenerationStore::open(&cx, &root).unwrap();
            assert_ne!(store.active(&cx).unwrap().unwrap(), reader.generation);
        });
    }

    #[test]
    fn complete_inline_explanation_format_refusal_precedes_store_access() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let (runtime, _, root) = fixture(directory.path());
            let mut search = search_runtime(&runtime);
            search.config.search.explain = true;
            for compact in [false, true] {
                search.cli_input.compact = compact;
                search.cli_input.format = if compact {
                    OutputFormat::Json
                } else {
                    OutputFormat::Csv
                };
                let mut output = Vec::new();
                assert!(
                    matches!(Box::pin(search.run_complete_generation_search_with_writer(&cx, &root, &mut output)).await,
                    Err(SearchError::InvalidConfig { field, .. }) if field == "complete_generation.explain")
                );
                assert!(output.is_empty());
                assert!(!root.exists());
            }
        });
    }

    #[test]
    fn complete_status_reads_the_pinned_catalog_after_successor_publication() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let (mut runtime, source, root) = fixture(directory.path());
            publish(&runtime, &cx, &root).await;
            runtime.cli_input.command = CliCommand::Status;
            let reader = runtime
                .open_complete_generation_diagnostics(&cx, &root)
                .unwrap();
            let old = reader.generation.as_ref().unwrap();
            let old_id = old.id().to_owned();
            let old_path = old.path().to_path_buf();
            let before = sealed_inventory(&old_path);
            fs::write(source.join("beta.md"), "sharedtoken successor document").unwrap();
            publish(&runtime, &cx, &root).await;
            let store = CompleteGenerationStore::open(&cx, &root).unwrap();
            assert_eq!(
                store.collect_retained(&cx, 0).unwrap().pinned,
                std::slice::from_ref(&old_id)
            );
            let status = reader.runtime.collect_status_payload().unwrap();
            assert_eq!(status.index.path, old_path.display().to_string());
            assert_eq!(sealed_inventory(&old_path), before);
            assert_ne!(store.active(&cx).unwrap().unwrap().id(), old_id);
            drop(reader);
            assert_eq!(store.collect_retained(&cx, 0).unwrap().removed, [old_id]);
        });
    }

    #[test]
    fn complete_status_describes_a_store_whose_first_build_never_published() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let (runtime, _, root) = fixture(directory.path());
            let store = CompleteGenerationStore::create(&cx, &root).unwrap();
            drop(store.begin(&cx).unwrap());
            assert!(store.active(&cx).unwrap().is_none());
            // Doctor shares the fallback but exits the process on a failing
            // check, so only status runs in-process.
            let mut input = runtime.cli_input.clone();
            input.command = CliCommand::Status;
            runtime
                .clone()
                .with_cli_input(input)
                .run_mode_with_complete_generations(&cx, InterfaceMode::Cli, None, false)
                .await
                .expect("status describes the unpublished store");
        });
    }

    #[cfg(feature = "semantic-support")]
    #[test]
    fn complete_index_receipt_reports_the_build_summary() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let (runtime, source, root) = fixture(directory.path());
            fs::write(source.join("beta.md"), "sharedtoken beta document").unwrap();
            let receipt = publish(&runtime, &cx, &root).await;
            let data = &receipt["data"];
            assert_eq!(data["indexed_files"], 2, "{data}");
            assert_eq!(data["discovered_files"], 2, "{data}");
            assert_eq!(data["skipped_files"], 0, "{data}");
            assert_eq!(data["generation_complete"], true);
            assert!(
                data["vector_generation"]["dimension"]
                    .as_u64()
                    .is_some_and(|dimension| dimension > 0),
                "{data}"
            );
            assert!(
                data["quality_generation"].is_null(),
                "the fixture is fast-only"
            );
            // Publication renames only the selection pointer: the directory a
            // build wrote is the selected generation, a readable index.
            assert_eq!(data["index_root"], data["generation_path"], "{data}");
            assert!(Path::new(data["index_root"].as_str().unwrap()).is_dir());
        });
    }

    #[test]
    fn complete_cli_cancelled_rebuild_cannot_emit_success_or_replace_selection() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let (runtime, _, root) = fixture(directory.path());
            publish(&runtime, &cx, &root).await;
            let pointer = root.join(COMPLETE_GENERATION_POINTER);
            let before = fs::read(&pointer).unwrap();
            let mut output = Vec::new();
            cx.set_cancel_requested(true);
            let error = runtime
                .run_complete_generation_index_with_writer(&cx, &root, &mut output)
                .await
                .unwrap_err();
            assert!(matches!(error, SearchError::Cancelled { .. }));
            cx.set_cancel_requested(false);
            assert!(output.is_empty());
            assert_eq!(fs::read(pointer).unwrap(), before);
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
    fn gh43_complete_rebuild_cancelled_after_sealing_or_by_shutdown_preserves_predecessor_and_retries()
     {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let (runtime, source, root) = fixture(directory.path());
            publish(&runtime, &cx, &root).await;
            let store = CompleteGenerationStore::open(&cx, &root).unwrap();
            let predecessor = store.active(&cx).unwrap().unwrap();
            let before_inventory = sealed_inventory(predecessor.path());
            let mut old_reader = runtime.open_retained_search(&cx, &root).await.unwrap();

            fs::write(source.join("beta.md"), "sharedtoken beta new document").unwrap();
            let error = runtime
                .rebuild_retained_generation_with_precommit(&cx, &root, |cx| {
                    cx.set_cancel_requested(true);
                    Ok(())
                })
                .await
                .unwrap_err();
            assert!(matches!(
                error,
                SearchError::Cancelled { phase, .. } if phase == "index.sealed_publication"
            ));
            cx.set_cancel_requested(false);
            assert_eq!(store.active(&cx).unwrap(), Some(predecessor.clone()));
            assert_eq!(sealed_inventory(predecessor.path()), before_inventory);

            let shutdown = ShutdownCoordinator::new();
            shutdown.request_shutdown(crate::ShutdownReason::Signal(2));
            let error = runtime
                .run_mode_with_complete_generations(&cx, InterfaceMode::Cli, Some(&shutdown), false)
                .await
                .unwrap_err();
            assert!(matches!(error, SearchError::Cancelled { .. }));
            cx.set_cancel_requested(false);
            assert_eq!(store.active(&cx).unwrap(), Some(predecessor.clone()));

            let (build, _, mode) = runtime
                .build_retained_generation(&cx, &root, super::super::RetainedBuildKind::Index)
                .await
                .unwrap();
            let candidate_path = build.path().to_path_buf();
            let mut control = super::super::IndexRunControl::new(&runtime.config).unwrap();
            // Force only this publication guard below the live test process's
            // RSS. The ordinary shared-harness exemption still covers ingestion.
            #[cfg(target_os = "linux")]
            {
                control.memory_ceiling_mb = 1;
                control.enforce_process_rss = true;
            }
            let pressure_error = control
                .publish_index_generation(&cx, build, mode, |_| {
                    // Portable collectors may have no per-process measurement.
                    // Keep exercising the typed refusal and pointer preservation
                    // on those hosts without assuming a minimum observed RSS.
                    #[cfg(not(target_os = "linux"))]
                    super::super::IndexRunControl::new(&runtime.config)?
                        .admit_memory(100.0, "index.sealed_publication")?;
                    Ok(())
                })
                .unwrap_err();
            assert!(candidate_path.join(COMPLETE_GENERATION_MANIFEST).is_file());
            assert!(
                pressure_error
                    .to_string()
                    .contains("index.sealed_publication")
            );
            assert!(matches!(
                &pressure_error,
                SearchError::SubsystemError {
                    subsystem: "fsfs.index.memory_pressure",
                    ..
                }
            ));
            assert_eq!(store.active(&cx).unwrap(), Some(predecessor.clone()));
            assert_eq!(sealed_inventory(predecessor.path()), before_inventory);

            for command in [
                CliCommand::Index,
                CliCommand::Delete,
                CliCommand::Compact,
                CliCommand::Flush,
            ] {
                let mut paused = runtime.clone();
                paused.config.pressure.degradation_override =
                    crate::config::DegradationOverrideMode::ForcePaused;
                paused.cli_input.command = command;
                if command == CliCommand::Delete {
                    paused.cli_input.delete_ids = vec!["alpha.md".to_owned()];
                }
                let paused_err = paused
                    .run_mode_with_complete_generations(&cx, InterfaceMode::Cli, None, false)
                    .await
                    .unwrap_err();
                assert!(
                    matches!(&paused_err, SearchError::InvalidConfig { field, .. } if field == "pressure.degradation_override"),
                    "{command:?}: {paused_err:?}"
                );
            }
            assert_eq!(store.active(&cx).unwrap(), Some(predecessor.clone()));

            let mut fresh_before_retry = runtime.open_retained_search(&cx, &root).await.unwrap();
            let hits_before_retry = fresh_before_retry
                .search(&cx, "sharedtoken", 10)
                .await
                .unwrap()
                .pop()
                .unwrap()
                .hits;
            assert_eq!(hits_before_retry.len(), 1);
            assert!(hits_before_retry[0].path.ends_with("alpha.md"));

            runtime
                .run_mode_with_complete_generations(&cx, InterfaceMode::Cli, None, false)
                .await
                .unwrap();
            let successor = store.active(&cx).unwrap().unwrap();
            assert_ne!(successor.id(), predecessor.id());

            let mut fresh_after_retry = runtime.open_retained_search(&cx, &root).await.unwrap();
            let hits_after_retry = fresh_after_retry
                .search(&cx, "sharedtoken", 10)
                .await
                .unwrap()
                .pop()
                .unwrap()
                .hits;
            assert_eq!(hits_after_retry.len(), 2);
            let old_hits = old_reader
                .search(&cx, "sharedtoken", 10)
                .await
                .unwrap()
                .pop()
                .unwrap()
                .hits;
            assert_eq!(old_hits.len(), 1);
        });
    }

    #[test]
    fn complete_cli_stream_uses_the_existing_protocol_without_changing_the_bundle() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let (runtime, _, root) = fixture(directory.path());
            publish(&runtime, &cx, &root).await;
            let store = CompleteGenerationStore::open(&cx, &root).unwrap();
            let before = store.active(&cx).unwrap();
            let mut search = search_runtime(&runtime);
            search.cli_input.stream = true;
            search.cli_input.format = OutputFormat::Jsonl;
            let mut output = Vec::new();
            Box::pin(search.run_complete_generation_search_with_writer(&cx, &root, &mut output))
                .await
                .unwrap();
            let frames: Vec<serde_json::Value> = String::from_utf8(output)
                .unwrap()
                .lines()
                .map(|line| serde_json::from_str(line).unwrap())
                .collect();
            assert!(!frames.is_empty());
            // Deserialize the actual public stream type as well as inspecting
            // the serialized sequence; this catches accidental envelope output.
            for frame in &frames {
                let _: StreamFrame<SearchHitPayload> =
                    serde_json::from_value(frame.clone()).unwrap();
            }
            assert_eq!(store.active(&cx).unwrap(), before);
        });
    }

    #[test]
    fn complete_cli_refuses_corrupt_selection_before_any_search_output() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let (runtime, _, root) = fixture(directory.path());
            publish(&runtime, &cx, &root).await;
            fs::write(root.join(COMPLETE_GENERATION_POINTER), "corrupt").unwrap();
            let search = search_runtime(&runtime);
            assert_eq!(
                search.complete_generation_command_root(false).unwrap(),
                Some(root.clone())
            );
            let mut output = Vec::new();
            Box::pin(search.run_complete_generation_search_with_writer(&cx, &root, &mut output))
                .await
                .unwrap_err();
            assert!(output.is_empty());
            assert_eq!(
                fs::read_to_string(root.join(COMPLETE_GENERATION_POINTER)).unwrap(),
                "corrupt"
            );
        });
    }

    #[test]
    fn complete_cli_flush_dispatch_preserves_the_selected_bundle() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let (runtime, _, root) = fixture(directory.path());
            publish(&runtime, &cx, &root).await;
            let store = CompleteGenerationStore::open(&cx, &root).unwrap();
            let before = store.active(&cx).unwrap();
            let mut input = runtime.cli_input.clone();
            input.command = CliCommand::Flush;
            runtime
                .clone()
                .with_cli_input(input)
                .run_mode_with_complete_generations(&cx, InterfaceMode::Cli, None, false)
                .await
                .unwrap();
            assert_eq!(store.active(&cx).unwrap(), before);
        });
    }

    #[test]
    fn complete_cli_flush_receipts_bind_selection_without_rescan_or_model_loading() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let (mut runtime, source, root) = fixture(directory.path());
            publish(&runtime, &cx, &root).await;
            let store = CompleteGenerationStore::open(&cx, &root).unwrap();
            let selected = store.active(&cx).unwrap().unwrap();
            let before = sealed_inventory(selected.path());
            let pointer = fs::read(root.join(COMPLETE_GENERATION_POINTER)).unwrap();
            let count = fs::read_dir(root.join("generations")).unwrap().count();
            fs::write(source.join("alpha.md"), "unindexed replacement body").unwrap();
            let models = directory.path().join("missing-models");
            runtime.config.indexing.model_dir = models.display().to_string();
            super::super::FSFS_NATIVE_QUALITY_MODEL_ID
                .clone_into(&mut runtime.config.indexing.quality_model);
            runtime.cli_input.command = CliCommand::Flush;
            for format in [OutputFormat::Json, OutputFormat::Jsonl, OutputFormat::Table] {
                runtime.cli_input.format = format;
                let mut output = Vec::new();
                runtime
                    .run_complete_generation_flush_with_writer(&cx, &root, &mut output)
                    .unwrap();
                assert_eq!(output.last(), Some(&b'\n'));
                if format == OutputFormat::Table {
                    let text = std::str::from_utf8(&output).unwrap();
                    assert!(text.contains("Confirmed durability"));
                    assert!(text.contains(selected.id()));
                    assert!(text.contains("watch queue not drained"));
                    assert!(!text.contains("Published"));
                } else {
                    let receipt: serde_json::Value = serde_json::from_slice(&output).unwrap();
                    assert_eq!(receipt["ok"], true);
                    assert_eq!(receipt["data"]["generation_id"], selected.id());
                    assert_eq!(
                        receipt["data"]["manifest_sha256"],
                        selected.manifest_sha256()
                    );
                    assert_eq!(receipt["data"]["durability"], "confirmed");
                    assert_eq!(receipt["data"]["scope"], "selected_generation");
                    assert_eq!(receipt["data"]["generation_changed"], false);
                    assert_eq!(receipt["data"]["watch_queue_drained"], false);
                    if format == OutputFormat::Jsonl {
                        assert_eq!(String::from_utf8_lossy(&output).matches('\n').count(), 1);
                    }
                }
                assert_eq!(store.active(&cx).unwrap(), Some(selected.clone()));
                assert_eq!(sealed_inventory(selected.path()), before);
                assert_eq!(
                    fs::read(root.join(COMPLETE_GENERATION_POINTER)).unwrap(),
                    pointer
                );
                assert_eq!(
                    fs::read_dir(root.join("generations")).unwrap().count(),
                    count
                );
                assert!(!models.exists());
            }
        });
    }

    #[test]
    fn complete_cli_flush_refuses_absent_corrupt_selection_and_damaged_bundles() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let (mut runtime, _, root) = fixture(directory.path());
            runtime.cli_input.command = CliCommand::Flush;
            let mut output = Vec::new();
            assert!(
                runtime
                    .run_complete_generation_flush_with_writer(&cx, &root, &mut output)
                    .is_err()
            );
            assert!(output.is_empty());
            assert!(!root.exists());
            CompleteGenerationStore::create(&cx, &root).unwrap();
            assert!(
                runtime
                    .run_complete_generation_flush_with_writer(&cx, &root, &mut output)
                    .is_err()
            );
            assert!(output.is_empty());
            assert!(!root.join(COMPLETE_GENERATION_POINTER).exists());
            publish(&runtime, &cx, &root).await;
            let pointer_path = root.join(COMPLETE_GENERATION_POINTER);
            let pointer = fs::read(&pointer_path).unwrap();
            fs::write(&pointer_path, b"corrupt selection").unwrap();
            assert!(
                runtime
                    .run_complete_generation_flush_with_writer(&cx, &root, &mut output)
                    .is_err()
            );
            assert!(output.is_empty());
            assert_eq!(fs::read(&pointer_path).unwrap(), b"corrupt selection");
            fs::write(&pointer_path, &pointer).unwrap();
            let store = CompleteGenerationStore::open(&cx, &root).unwrap();
            let selected = store.active(&cx).unwrap().unwrap();
            fs::write(selected.path().join("unexpected-artifact"), b"damage").unwrap();
            let damaged = sealed_inventory(selected.path());
            assert!(
                runtime
                    .run_complete_generation_flush_with_writer(&cx, &root, &mut output)
                    .is_err()
            );
            assert!(output.is_empty());
            assert_eq!(sealed_inventory(selected.path()), damaged);
            assert_eq!(fs::read(pointer_path).unwrap(), pointer);
        });
    }

    #[test]
    fn complete_cli_flush_cancellation_and_publisher_contention_emit_no_success() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let (runtime, _, root) = fixture(directory.path());
            publish(&runtime, &cx, &root).await;
            let store = CompleteGenerationStore::open(&cx, &root).unwrap();
            let selected = store.active(&cx).unwrap();
            let pointer = fs::read(root.join(COMPLETE_GENERATION_POINTER)).unwrap();
            let pending = store.begin(&cx).unwrap();
            let mut output = Vec::new();
            assert!(
                runtime
                    .run_complete_generation_flush_with_writer(&cx, &root, &mut output)
                    .is_err()
            );
            assert!(output.is_empty());
            drop(pending);
            cx.set_cancel_requested(true);
            assert!(matches!(
                runtime.run_complete_generation_flush_with_writer(&cx, &root, &mut output),
                Err(SearchError::Cancelled { .. })
            ));
            cx.set_cancel_requested(false);
            assert!(output.is_empty());
            assert_eq!(store.active(&cx).unwrap(), selected);
            assert_eq!(
                fs::read(root.join(COMPLETE_GENERATION_POINTER)).unwrap(),
                pointer
            );
            runtime
                .run_complete_generation_flush_with_writer(&cx, &root, &mut output)
                .unwrap();
            let receipt: serde_json::Value = serde_json::from_slice(&output).unwrap();
            assert_eq!(receipt["data"]["durability"], "confirmed");
        });
    }

    #[test]
    fn complete_cli_flush_output_failure_does_not_undo_the_durable_selection() {
        struct BrokenWriter;
        impl Write for BrokenWriter {
            fn write(&mut self, _bytes: &[u8]) -> std::io::Result<usize> {
                Err(std::io::Error::new(ErrorKind::BrokenPipe, "closed output"))
            }

            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let (mut runtime, _, root) = fixture(directory.path());
            publish(&runtime, &cx, &root).await;
            runtime.cli_input.format = OutputFormat::Table;
            let store = CompleteGenerationStore::open(&cx, &root).unwrap();
            let selected = store.active(&cx).unwrap();
            let pointer = fs::read(root.join(COMPLETE_GENERATION_POINTER)).unwrap();
            assert!(matches!(
                runtime.run_complete_generation_flush_with_writer(&cx, &root, &mut BrokenWriter),
                Err(SearchError::Io(error)) if error.kind() == ErrorKind::BrokenPipe
            ));
            assert_eq!(store.active(&cx).unwrap(), selected);
            assert_eq!(
                fs::read(root.join(COMPLETE_GENERATION_POINTER)).unwrap(),
                pointer
            );
        });
    }

    #[test]
    fn complete_cli_flush_confirms_selected_bundle_and_preserves_pinned_readers() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let (runtime, _, root) = fixture(directory.path());
            publish(&runtime, &cx, &root).await;
            let store = CompleteGenerationStore::open(&cx, &root).unwrap();
            let before = store.active(&cx).unwrap().unwrap();
            let inventory = sealed_inventory(before.path());
            let pointer = fs::read(root.join(COMPLETE_GENERATION_POINTER)).unwrap();
            let mut reader = runtime.open_retained_search(&cx, &root).await.unwrap();
            let hits_before = reader.search(&cx, "sharedtoken", 10).await.unwrap();
            let mut input = runtime.cli_input.clone();
            input.command = CliCommand::Flush;
            let command = runtime.clone().with_cli_input(input);
            let mut output = Vec::new();
            command
                .run_complete_generation_flush_with_writer(&cx, &root, &mut output)
                .unwrap();
            let receipt: serde_json::Value = serde_json::from_slice(&output).unwrap();
            assert_eq!(receipt["ok"], true);
            assert_eq!(receipt["data"]["generation_id"], before.id());
            assert_eq!(receipt["data"]["manifest_sha256"], before.manifest_sha256());
            assert_eq!(receipt["data"]["durability"], "confirmed");
            assert_eq!(receipt["data"]["scope"], "selected_generation");
            assert_eq!(receipt["data"]["generation_changed"], false);
            assert_eq!(receipt["data"]["watch_queue_drained"], false);
            // Exercise the public dispatcher too: the selected store must no
            // longer hit the legacy writer path or the unsupported-command arm.
            command
                .run_mode_with_complete_generations(&cx, InterfaceMode::Cli, None, false)
                .await
                .unwrap();
            assert_eq!(sealed_inventory(before.path()), inventory);
            assert_eq!(
                fs::read(root.join(COMPLETE_GENERATION_POINTER)).unwrap(),
                pointer
            );
            assert_eq!(store.active(&cx).unwrap(), Some(before));
            let hits_after = reader.search(&cx, "sharedtoken", 10).await.unwrap();
            assert_eq!(
                hits_after.last().unwrap().hits,
                hits_before.last().unwrap().hits
            );
        });
    }

    #[test]
    fn complete_cli_flush_and_failed_readers_never_adopt_an_unpublished_lexical_child() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let (runtime, _, root) = fixture(directory.path());
            let store = CompleteGenerationStore::create(&cx, &root).unwrap();
            let candidate = store.begin(&cx).unwrap();
            let lexical = candidate.path().join("lexical");
            fs::create_dir_all(lexical.join("quill-v1")).unwrap();
            fs::write(lexical.join("quill-v1/MANIFEST"), b"adoption marker").unwrap();
            // A generic complete store validates inventory, while engine
            // admission belongs to the consumer. Plant exactly the layout
            // that the legacy resolver would adopt by writing a new CURRENT.
            let selected =
                require_durable_publication(candidate.publish(&cx, |_, _| Ok(())).unwrap())
                    .unwrap();
            let before = sealed_inventory(selected.path());
            let mut output = Vec::new();
            runtime
                .run_complete_generation_flush_with_writer(&cx, &root, &mut output)
                .unwrap();
            let receipt: serde_json::Value = serde_json::from_slice(&output).unwrap();
            assert_eq!(receipt["ok"], true);
            assert_eq!(receipt["data"]["generation_id"], selected.id());
            assert_eq!(receipt["data"]["durability"], "confirmed");
            assert_eq!(receipt["data"]["scope"], "selected_generation");
            assert_eq!(receipt["data"]["generation_changed"], false);
            assert_eq!(sealed_inventory(selected.path()), before);
            assert!(!selected.path().join("lexical/CURRENT").exists());
            let error = runtime.open_retained_search(&cx, &root).await.unwrap_err();
            assert!(matches!(error, SearchError::InvalidConfig { field, .. }
                if field == "complete_generation.lexical_layout"));
            let mut input = runtime.cli_input.clone();
            input.index_dir = Some(selected.path().to_path_buf());
            let error = runtime
                .clone()
                .with_cli_input(input)
                .collect_status_payload()
                .unwrap_err();
            assert!(matches!(error, SearchError::InvalidConfig { field, .. }
                if field == "complete_generation.lexical_layout"));
            assert_eq!(sealed_inventory(selected.path()), before);
            assert_eq!(store.active(&cx).unwrap(), Some(selected));
        });
    }

    #[test]
    fn complete_cli_append_batch_publishes_truthful_receipts_and_preserves_old_readers() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let (runtime, source, root) = fixture(directory.path());
            publish(&runtime, &cx, &root).await;
            let store = CompleteGenerationStore::open(&cx, &root).unwrap();
            let predecessor = store.active(&cx).unwrap().unwrap();
            let mut old_reader = runtime.open_retained_search(&cx, &root).await.unwrap();
            let batch = directory.path().join("batch.jsonl");
            fs::write(
                &batch,
                concat!(
                    "{\"id\":\"alpha.md\",\"text\":\"sharedtoken rewritten alpha\"}\n",
                    "{\"id\":\"beta.md\",\"text\":\"sharedtoken supplied beta\"}\n",
                ),
            )
            .unwrap();
            let mut input = runtime.cli_input.clone();
            input.command = CliCommand::AppendBatch;
            input.input_file = Some(batch.clone());
            let append = runtime.clone().with_cli_input(input);
            let mut output = Vec::new();
            append
                .run_complete_generation_append_batch_with_writer(&cx, &root, &mut output)
                .await
                .unwrap();
            let receipt: serde_json::Value = serde_json::from_slice(&output).unwrap();
            let successor = store.active(&cx).unwrap().unwrap();
            assert_eq!(receipt["ok"], true);
            assert_eq!(receipt["data"]["appended"], 2);
            assert_eq!(receipt["data"]["generation_changed"], true);
            assert_eq!(receipt["data"]["publication"], "durable");
            assert_eq!(receipt["data"]["generation_id"], successor.id());
            assert_ne!(successor.id(), predecessor.id());
            let mut fresh = runtime.open_retained_search(&cx, &root).await.unwrap();
            assert_eq!(
                fresh
                    .search(&cx, "sharedtoken", 10)
                    .await
                    .unwrap()
                    .last()
                    .unwrap()
                    .hits
                    .len(),
                2
            );
            assert_eq!(
                old_reader
                    .search(&cx, "sharedtoken", 10)
                    .await
                    .unwrap()
                    .last()
                    .unwrap()
                    .hits
                    .len(),
                1
            );
            assert_eq!(
                fs::read_to_string(source.join("alpha.md")).unwrap(),
                "sharedtoken alpha document"
            );
            assert!(!source.join("beta.md").exists());

            fs::write(&batch, " \n\t\n").unwrap();
            output.clear();
            append
                .run_complete_generation_append_batch_with_writer(&cx, &root, &mut output)
                .await
                .unwrap();
            let receipt: serde_json::Value = serde_json::from_slice(&output).unwrap();
            assert_eq!(receipt["data"]["appended"], 0);
            assert_eq!(receipt["data"]["generation_changed"], false);
            assert_eq!(store.active(&cx).unwrap(), Some(successor.clone()));

            fs::write(
                &batch,
                "{\"id\":\"unpublished.md\",\"text\":\"sharedtoken rejected batch\"}\ninvalid JSON\n",
            )
            .unwrap();
            output.clear();
            append
                .run_complete_generation_append_batch_with_writer(&cx, &root, &mut output)
                .await
                .unwrap_err();
            assert!(output.is_empty());
            assert_eq!(store.active(&cx).unwrap(), Some(successor));
        });
    }

    #[cfg(feature = "semantic-support")]
    #[test]
    fn complete_cli_mutation_receipts_match_selection_and_preserve_old_readers() {
        run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let (runtime, source, root) = fixture(directory.path());
            publish(&runtime, &cx, &root).await;
            let store = CompleteGenerationStore::open(&cx, &root).unwrap();
            let predecessor = store.active(&cx).unwrap().unwrap();
            let inventory =
                fs::read(predecessor.path().join(COMPLETE_GENERATION_MANIFEST)).unwrap();
            let mut old_reader = runtime.open_retained_search(&cx, &root).await.unwrap();
            let mut input = runtime.cli_input.clone();
            input.command = CliCommand::Delete;
            input.delete_ids = vec!["missing.md".to_owned()];
            let mut delete = runtime.clone().with_cli_input(input);
            let mut output = Vec::new();
            delete
                .run_complete_generation_delete_with_writer(&cx, &root, &mut output)
                .await
                .unwrap();
            let receipt: serde_json::Value = serde_json::from_slice(&output).unwrap();
            assert_eq!(receipt["ok"], true);
            assert_eq!(receipt["data"]["deleted"], 0);
            assert_eq!(receipt["data"]["generation_changed"], false);
            assert_eq!(store.active(&cx).unwrap(), Some(predecessor.clone()));

            delete.cli_input.delete_ids = vec!["alpha.md".to_owned()];
            output.clear();
            delete
                .run_complete_generation_delete_with_writer(&cx, &root, &mut output)
                .await
                .unwrap();
            let receipt: serde_json::Value = serde_json::from_slice(&output).unwrap();
            let deleted = store.active(&cx).unwrap().unwrap();
            assert_eq!(receipt["data"]["deleted"], 1);
            assert_eq!(receipt["data"]["generation_changed"], true);
            assert_eq!(receipt["data"]["publication"], "durable");
            assert_eq!(receipt["data"]["generation_id"], deleted.id());
            assert_ne!(deleted.id(), predecessor.id());
            assert!(source.join("alpha.md").is_file());

            output.clear();
            runtime
                .run_complete_generation_compact_with_writer(&cx, &root, &mut output)
                .await
                .unwrap();
            let receipt: serde_json::Value = serde_json::from_slice(&output).unwrap();
            let compacted = store.active(&cx).unwrap().unwrap();
            assert_eq!(receipt["ok"], true);
            assert_eq!(receipt["data"]["publication"], "durable");
            assert_eq!(receipt["data"]["generation_id"], compacted.id());
            assert_ne!(compacted.id(), deleted.id());
            let mut fresh = runtime.open_retained_search(&cx, &root).await.unwrap();
            assert!(
                fresh
                    .search(&cx, "sharedtoken", 10)
                    .await
                    .unwrap()
                    .last()
                    .unwrap()
                    .hits
                    .is_empty()
            );
            assert_eq!(
                old_reader
                    .search(&cx, "sharedtoken", 10)
                    .await
                    .unwrap()
                    .last()
                    .unwrap()
                    .hits
                    .len(),
                1
            );
            assert_eq!(
                fs::read(predecessor.path().join(COMPLETE_GENERATION_MANIFEST)).unwrap(),
                inventory
            );
        });
    }
}

#[cfg(unix)]
#[path = "complete_daemon.rs"]
mod complete_daemon;
