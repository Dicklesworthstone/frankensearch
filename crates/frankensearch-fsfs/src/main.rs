// Raised for the trait solver: proving Send for the nested async blocks here
// overflows the default limit on newer rustc. The binary is a separate crate
// root, so lib.rs's limit does not apply.
#![recursion_limit = "512"]

mod live_search_command;
mod recovery_command;

use std::collections::{BTreeMap, HashMap};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use asupersync::Cx;
use asupersync::runtime::RuntimeBuilder;
use frankensearch_core::{SearchError, SearchResult};
use frankensearch_fsfs::adapters::cli::requested_fetch_format;
use frankensearch_fsfs::degradation_advisor::SearchRecoveryContext;
use frankensearch_fsfs::runtime::SearchBlockingPool;
use frankensearch_fsfs::{
    CliCommand, CliInput, ConfigAction, ConfigLoadResult, ConfigWarning, FsfsConfig, FsfsRuntime,
    InterfaceMode, OutputEnvelope, OutputFormat, ShutdownCoordinator, ShutdownReason, Verbosity,
    current_unicode_environment, default_project_config_file_path, default_user_config_file_path,
    detect_auto_mode, emit_config_loaded, emit_envelope, exit_code, exit_code_for, init_subscriber,
    is_cache_valid, load_from_layered_sources, load_from_sources, maybe_print_update_notice,
    meta_for_format, output_error_from, parse_cli_args, read_version_cache, resolve_output_format,
    spawn_version_cache_refresh,
};
use serde::Serialize;
use serde_json::Value;
use tracing::info;

const CONFIG_SUBSYSTEM: &str = "fsfs.config";

#[derive(Debug, Clone, Serialize)]
struct ConfigFileSummary {
    explicit: Option<String>,
    project: Option<String>,
    user: Option<String>,
    active: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
struct ConfigGetPayload {
    key: String,
    value: Value,
    source: &'static str,
}

#[derive(Debug, Clone, Serialize)]
struct ConfigValidatePayload {
    valid: bool,
    warning_count: usize,
    source_precedence: Vec<String>,
    files: ConfigFileSummary,
    warnings: Vec<ConfigWarning>,
}

#[derive(Debug, Clone, Serialize)]
struct ConfigInitPayload {
    created: bool,
    path: String,
    template: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ProcessErrorContext {
    command: String,
    query: String,
    format: OutputFormat,
    stream: bool,
    privacy_preflight: bool,
    search_recovery: Option<SearchRecoveryContext>,
}

impl ProcessErrorContext {
    fn from_args(args: &[String], stdout_is_tty: bool) -> Self {
        if let Ok(cli_input) = parse_cli_args(args.iter().cloned()) {
            return Self {
                command: cli_command_name(cli_input.command).to_owned(),
                query: cli_input.query.unwrap_or_default(),
                format: resolve_output_format(
                    cli_input.format,
                    cli_input.format_explicit,
                    stdout_is_tty,
                ),
                stream: cli_input.command == CliCommand::Search
                    && cli_input.stream
                    && matches!(cli_input.format, OutputFormat::Jsonl | OutputFormat::Toon),
                privacy_preflight: cli_input.privacy_preflight,
                search_recovery: None,
            };
        }

        let command = fallback_command_name(args);
        let format = if command == "fetch" {
            requested_fetch_format(args).unwrap_or(OutputFormat::Json)
        } else {
            requested_output_format(args)
                .unwrap_or_else(|| resolve_output_format(OutputFormat::Table, false, stdout_is_tty))
        };
        Self {
            command,
            query: String::new(),
            stream: false,
            format,
            privacy_preflight: matches!(args.first().map(String::as_str), Some("index" | "idx"))
                && args.iter().any(|arg| {
                    arg == "--privacy-preflight" || arg.starts_with("--privacy-preflight=")
                }),
            search_recovery: None,
        }
    }
}

fn allow_missing_explicit_config(command: CliCommand, action: Option<&ConfigAction>) -> bool {
    if command != CliCommand::Config {
        return false;
    }
    matches!(
        action,
        Some(ConfigAction::Init | ConfigAction::Reset | ConfigAction::Set { .. })
    )
}

fn main() {
    // Receipt-directed recovery owns its explicit root, configuration and
    // output. Route it before normal discovery or generic error reporting,
    // which must never retry a restore or append another recovery response.
    if std::env::args_os()
        .nth(1)
        .is_some_and(|arg| arg == "recover")
        && !authority_recovery_options_requested(std::env::args_os().skip(2))
    {
        std::process::exit(i32::from(recovery_command::entry(
            std::env::args_os().skip(2).collect(),
        )));
    }
    // Live subscriptions have a dedicated read-only process boundary. Handle
    // it before UTF-8 conversion, model/config loading and ordinary output
    // envelopes, which must never be appended to the live NDJSON stream.
    if std::env::args_os()
        .nth(1)
        .is_some_and(|arg| arg == "live-search")
    {
        std::process::exit(live_search_command::entry(
            std::env::args_os().skip(2).collect(),
        ));
    }
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let stdout_is_tty = std::io::IsTerminal::is_terminal(&std::io::stdout());
    let mut error_context = ProcessErrorContext::from_args(&args, stdout_is_tty);

    if let Err(error) = run(args, &mut error_context) {
        let mut stdout = std::io::stdout().lock();
        let mut stderr = std::io::stderr().lock();
        let code = report_process_error(
            &error,
            &error_context,
            &mut stdout,
            &mut stderr,
            iso_timestamp_now(),
        );
        std::process::exit(code);
    }
}

/// Preserve complete-store recovery's dedicated process boundary unless an
/// explicit native-authority option selects the ordinary CLI. Malformed native
/// options take that same route, so they cannot silently invoke legacy recovery.
fn authority_recovery_options_requested(
    args: impl IntoIterator<Item = std::ffi::OsString>,
) -> bool {
    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        let Some(flag) = arg.to_str() else {
            continue;
        };
        if flag == "--" {
            break;
        }
        if flag.starts_with("--authority-") {
            return true;
        }
        // These are value-bearing options in the existing complete-store
        // parser. A literal query, filter or path is never a backend selector.
        if matches!(
            flag,
            "--index-dir"
                | "--generation"
                | "--manifest-sha256"
                | "--rebuild-source"
                | "--save-build"
                | "--resume-build"
                | "--config"
                | "--query"
                | "--limit"
                | "--search-mode"
                | "--filter"
                | "--expected-selection-sha256"
                | "--save-preparation"
                | "--resume-file"
                | "--max-copy-bytes"
                | "--format"
        ) {
            let _ = args.next();
        }
    }
    false
}

#[allow(clippy::too_many_lines)]
fn run(args: Vec<String>, error_context: &mut ProcessErrorContext) -> SearchResult<()> {
    #[cfg(feature = "embedded-models")]
    if args
        .first()
        .is_some_and(|arg| arg == frankensearch_fsfs::runtime::BUNDLED_MODEL_MATERIALIZER_FLAG)
    {
        if args.len() != 2 || args[1].is_empty() {
            return Err(SearchError::InvalidConfig {
                field: "bundled_models.materializer_arguments".to_owned(),
                value: args.len().to_string(),
                reason: "the bundled model materializer requires exactly one model directory"
                    .to_owned(),
            });
        }
        frankensearch_embed::ensure_default_semantic_models(Some(Path::new(&args[1])))?;
        return Ok(());
    }

    let mut cli_input = parse_cli_args(args)?;
    let env_map = current_unicode_environment();
    apply_cli_env_overrides(&mut cli_input, &env_map)?;
    // Escape codes are for terminals; a pipe or file gets plain text.
    if !std::io::IsTerminal::is_terminal(&std::io::stdout()) {
        cli_input.no_color = true;
    }

    // Version is handled immediately, before config loading.
    if cli_input.command == CliCommand::Version {
        let mut stdout = std::io::stdout().lock();
        writeln!(
            stdout,
            "fsfs {} (frankensearch {})",
            env!("CARGO_PKG_VERSION"),
            env!("CARGO_PKG_VERSION"),
        )?;
        return stdout.flush().map_err(SearchError::Io);
    }

    // Initialize tracing subscriber before anything else that emits events.
    // CLI flags are already parsed, so we can derive verbosity.
    let verbosity = Verbosity::from_flags(cli_input.verbose, cli_input.quiet);
    let preflight = cli_input.privacy_preflight;
    let footprint = cli_input.footprint;
    if !preflight {
        init_subscriber(verbosity, cli_input.no_color);
    }

    let home_dir =
        frankensearch_core::platform_dirs::home_dir().unwrap_or_else(|| PathBuf::from("/"));
    let mut explicit_config_path = None;
    let mut project_config_path = None;
    let mut user_config_path = None;
    let allow_missing_config =
        allow_missing_explicit_config(cli_input.command, cli_input.config_action.as_ref());
    let loaded = if let Some(path) = cli_input.overrides.config_path.as_deref() {
        let config_path = expand_cli_config_path(path, &home_dir);
        if !config_path.exists() && !allow_missing_config {
            return Err(SearchError::InvalidConfig {
                field: "config_file".to_owned(),
                value: config_path.display().to_string(),
                reason: "explicitly provided --config path does not exist".to_owned(),
            });
        }
        explicit_config_path = Some(config_path.clone());
        load_from_sources(
            Some(config_path.as_path()),
            &env_map,
            &cli_input.overrides,
            &home_dir,
        )?
    } else {
        let cwd = std::env::current_dir().map_err(SearchError::Io)?;
        project_config_path = Some(default_project_config_file_path(&cwd));
        user_config_path = Some(default_user_config_file_path(&home_dir));
        load_from_layered_sources(
            project_config_path.as_deref(),
            user_config_path.as_deref(),
            &env_map,
            &cli_input.overrides,
            &home_dir,
        )?
    };

    let event = loaded.to_loaded_event();
    emit_config_loaded(&event);

    // Keep rejected overrides visible at the command that requested them,
    // including profile limits on background indexing (bd-k7x34), and
    // settings whose value changes nothing (bd-tu4yb).
    if !cli_input.quiet && !preflight {
        for warning in loaded.warnings.iter().filter(|warning| {
            warning.reason_code == "override.rejected.locked_field"
                || warning.reason_code == frankensearch_fsfs::config::CONFIG_NO_EFFECT_WARNING_CODE
                || (warning.reason_code
                    == frankensearch_fsfs::config::UPGRADE_REUSE_PROCESS_SCOPE_WARNING
                    && matches!(
                        cli_input.command,
                        CliCommand::Index | CliCommand::Watch | CliCommand::Config
                    ))
        }) {
            eprintln!(
                "warning: [{}] {} ({})",
                warning.reason_code, warning.field, warning.message
            );
        }
    }

    let is_tty = std::io::IsTerminal::is_terminal(&std::io::stdout());
    let Some(command) = detect_auto_mode(cli_input.command, is_tty, cli_input.command_source)
    else {
        eprintln!("usage: fsfs <command> [flags]");
        eprintln!("commands: {}", CliCommand::ALL_NAMES.join(", "));
        std::process::exit(exit_code::USAGE_ERROR);
    };

    let mut runtime_cli_input = cli_input;
    runtime_cli_input.command = command;
    runtime_cli_input.format = resolve_output_format(
        runtime_cli_input.format,
        runtime_cli_input.format_explicit,
        is_tty,
    );
    cli_command_name(command).clone_into(&mut error_context.command);
    error_context.format = runtime_cli_input.format;
    error_context.stream = command == CliCommand::Search
        && runtime_cli_input.stream
        && matches!(
            runtime_cli_input.format,
            OutputFormat::Jsonl | OutputFormat::Toon
        );
    if command == CliCommand::Config {
        return run_config_command(
            &loaded,
            &runtime_cli_input,
            explicit_config_path.as_deref(),
            project_config_path.as_deref(),
            user_config_path.as_deref(),
        );
    }

    // The layout of a build. Unset, Linux and macOS start new roots as complete
    // stores and converts completed legacy roots before either a one-shot
    // rebuild or watch startup; unfinished legacy builds keep their recovery
    // path. True forces conversion; false keeps
    // building legacy indexes. Existing selections are always recognized.
    let complete_generations = parse_env_bool(
        &env_map,
        "FRANKENSEARCH_COMPLETE_GENERATIONS",
        "FSFS_COMPLETE_GENERATIONS",
    )?;
    let initialize_complete_store = complete_generations.unwrap_or(false);
    let complete_generations_for_new_roots =
        complete_generations.unwrap_or(cfg!(any(target_os = "linux", target_os = "macos")));
    // What a complete-store publication does with superseded generations:
    // collect (default), report (dry run), or off.
    let generation_retention = parse_generation_retention(&env_map)?;
    let mut resolved_config = loaded.config;
    let source_recovery_requested = runtime_cli_input.recover_source.is_some();
    let authority_append_requested =
        runtime_cli_input.authority_receipt.is_some() && command == CliCommand::AppendBatch;
    let authority_startup_io_suppressed = runtime_cli_input.authority_receipt.is_some()
        && matches!(
            command,
            CliCommand::Status
                | CliCommand::Doctor
                | CliCommand::Delete
                | CliCommand::AppendBatch
                | CliCommand::Export
                | CliCommand::Fetch
                | CliCommand::Recover
                | CliCommand::Repair
                | CliCommand::Rollback
        );
    if source_recovery_requested && !runtime_cli_input.acquire_models {
        // Ordinary source recovery remains local. Explicit model acquisition
        // preserves resolved offline policy for the recovery preflight to check.
        resolved_config.indexing.offline = true;
    }
    if authority_append_requested {
        // Admit the exact retained selection and all input before resolving
        // its matching installed producers. Receipt mutations never authorize
        // model downloads or an unrelated startup release request.
        resolved_config.indexing.offline = true;
    }
    let resolved_offline = resolved_config.indexing.offline;
    let cli_quiet = runtime_cli_input.quiet;
    let app_runtime = FsfsRuntime::new(resolved_config)
        .with_cli_input(runtime_cli_input)
        .with_generation_retention(generation_retention)
        .with_complete_generations_for_new_roots(complete_generations_for_new_roots);
    #[cfg(feature = "embedded-models")]
    let app_runtime = app_runtime.with_bundled_model_materializer(std::env::current_exe()?);
    if command == CliCommand::Search {
        // Retain the same resolved policy used by execution. Configuration
        // failures before this point do not establish a recovery request.
        error_context.search_recovery = app_runtime.search_recovery_context();
    }
    let interface_mode = match command {
        CliCommand::Tui => InterfaceMode::Tui,
        _ => InterfaceMode::Cli,
    };

    info!(
        command = ?command,
        interface_mode = ?interface_mode,
        pressure_profile = ?app_runtime.config().pressure.profile,
        "fsfs command parsed and runtime wired"
    );

    let blocking_pool = Arc::new(SearchBlockingPool::for_profile(
        app_runtime.config().pressure.profile,
    ));
    let app_runtime = app_runtime.with_search_blocking_pool(blocking_pool.handle());
    let scheduler = RuntimeBuilder::current_thread()
        // ONNX calls and quality index scans must not block the executor
        // that publishes Initial and drives the refinement deadline.
        .blocking_threads(0, blocking_pool.handle().current_max_threads())
        .build()
        .map_err(|error| SearchError::SubsystemError {
            subsystem: "fsfs",
            source: Box::new(io::Error::other(format!(
                "failed to initialize asupersync runtime: {error}"
            ))),
        })?;
    let shutdown = Arc::new(ShutdownCoordinator::new());
    shutdown.register_signals()?;
    let run_with_shutdown = matches!(interface_mode, InterfaceMode::Tui)
        || app_runtime.config().indexing.watch_mode
        || matches!(
            command,
            CliCommand::Index
                | CliCommand::Search
                | CliCommand::Status
                | CliCommand::Doctor
                | CliCommand::Recover
                | CliCommand::Repair
                | CliCommand::Rollback
                | CliCommand::Explain
                | CliCommand::Watch
                | CliCommand::AppendBatch
                | CliCommand::Delete
                | CliCommand::Export
                | CliCommand::Fetch
                | CliCommand::Compact
                | CliCommand::Flush
                | CliCommand::Download
                | CliCommand::Daemon
                | CliCommand::Serve
        );
    // ── Startup version check (non-blocking) ──────────────────────────
    // Print a one-line update notice from cache. If the cache is expired
    // or missing, spawn a background thread to refresh it for next time.
    // Disabled when FRANKENSEARCH_CHECK_UPDATES=0 or in quiet mode. The
    // refresh is an implicit request to the release host, so the resolved
    // offline policy (`indexing.offline`, FRANKENSEARCH_OFFLINE, --offline)
    // suppresses it; the cached notice may still print.
    let updates_disabled = env_map
        .get("FRANKENSEARCH_CHECK_UPDATES")
        .or_else(|| env_map.get("FSFS_CHECK_UPDATES"))
        .is_some_and(|v| {
            v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("no")
        });

    if !updates_disabled
        && !preflight
        && !footprint
        && !cli_quiet
        && command != CliCommand::Update
        && !authority_startup_io_suppressed
    {
        let _ = maybe_print_update_notice(false);
        // If cache is expired or missing, refresh in background.
        // Recovery model consent never authorizes an unrelated release request,
        // including before its source and query preflight has completed.
        let needs_refresh = !resolved_offline
            && !source_recovery_requested
            && read_version_cache()
                .as_ref()
                .is_none_or(|c| !is_cache_valid(c));
        if needs_refresh {
            spawn_version_cache_refresh();
        }
    }
    // ─────────────────────────────────────────────────────────────────────

    let shutdown_for_run = Arc::clone(&shutdown);
    let request_pool = Arc::clone(&blocking_pool);

    let run_task = scheduler.handle().spawn(async move {
        let cx = request_pool
            .context(Cx::current().expect("asupersync runtime installs a request context"));
        let run_result = app_runtime
            .run_mode_with_complete_generations(
                &cx,
                interface_mode,
                run_with_shutdown.then_some(shutdown_for_run.as_ref()),
                initialize_complete_store,
            )
            .await;

        if let Err(error) = &run_result {
            shutdown_for_run.request_shutdown(ShutdownReason::Error(error.to_string()));
        }

        run_result
    });
    let run_result = scheduler.block_on(run_task);
    shutdown.stop_signal_listener();

    if shutdown.is_force_exit_requested() {
        std::process::exit(exit_code::INTERRUPTED);
    }

    if let Some(reason) = shutdown.current_reason()
        && shutdown.is_shutting_down()
    {
        info!(reason = ?reason, "fsfs shutdown completed at process boundary");
    }

    drop(scheduler);
    drop(blocking_pool);
    run_result
}

fn expand_cli_config_path(path: &std::path::Path, home_dir: &std::path::Path) -> PathBuf {
    let raw = path.to_string_lossy();
    if raw == "~" {
        home_dir.to_path_buf()
    } else if let Some(rest) = raw.strip_prefix("~/") {
        home_dir.join(rest)
    } else {
        path.to_path_buf()
    }
}

fn run_config_command(
    loaded: &ConfigLoadResult,
    cli_input: &CliInput,
    explicit_config_path: Option<&Path>,
    project_config_path: Option<&Path>,
    user_config_path: Option<&Path>,
) -> SearchResult<()> {
    let action = cli_input
        .config_action
        .clone()
        .unwrap_or(ConfigAction::Show);
    match action {
        ConfigAction::Show => run_config_show_command(loaded, cli_input.format),
        ConfigAction::Get { key } => run_config_get_command(loaded, cli_input.format, &key),
        ConfigAction::Validate => {
            let payload = ConfigValidatePayload {
                valid: true,
                warning_count: loaded.warnings.len(),
                source_precedence: configured_precedence(explicit_config_path.is_some()),
                files: config_file_summary(
                    loaded,
                    explicit_config_path,
                    project_config_path,
                    user_config_path,
                ),
                warnings: loaded.warnings.clone(),
            };
            if cli_input.format == OutputFormat::Table {
                let mut stdout = std::io::stdout().lock();
                write!(stdout, "config is valid")?;
                if payload.warning_count > 0 {
                    writeln!(stdout, " (warnings: {})", payload.warning_count)?;
                    for warning in &loaded.warnings {
                        writeln!(
                            stdout,
                            "- [{}] {} ({})",
                            warning.reason_code, warning.field, warning.message
                        )?;
                    }
                } else {
                    writeln!(stdout)?;
                }
                return stdout.flush().map_err(SearchError::Io);
            }
            emit_success_payload("config", &payload, cli_input.format)
        }
        ConfigAction::Init => run_config_init_command(
            cli_input,
            explicit_config_path,
            project_config_path,
            user_config_path,
        ),
        ConfigAction::Set { key, value } => run_config_set_command(
            cli_input,
            explicit_config_path,
            project_config_path,
            user_config_path,
            &key,
            &value,
        ),
        ConfigAction::Reset => run_config_reset_command(
            cli_input,
            explicit_config_path,
            project_config_path,
            user_config_path,
        ),
    }
}

fn run_config_get_command(
    loaded: &ConfigLoadResult,
    format: OutputFormat,
    key: &str,
) -> SearchResult<()> {
    let final_values = flatten_config_values(&loaded.config)?;
    let value = final_values
        .get(key)
        .cloned()
        .ok_or_else(|| SearchError::InvalidConfig {
            field: "config.get".to_owned(),
            value: key.to_owned(),
            reason: "unknown configuration key".to_owned(),
        })?;
    let source = loaded.field_source(key);
    if format == OutputFormat::Table {
        let mut stdout = std::io::stdout().lock();
        writeln!(
            stdout,
            "{key} = {} ({source})",
            format_value_for_table(&value)
        )?;
        return stdout.flush().map_err(SearchError::Io);
    }
    let payload = ConfigGetPayload {
        key: key.to_owned(),
        value,
        source,
    };
    emit_success_payload("config", &payload, format)
}

fn run_config_show_command(loaded: &ConfigLoadResult, format: OutputFormat) -> SearchResult<()> {
    if format == OutputFormat::Table {
        let final_values = flatten_config_values(&loaded.config)?;
        let mut stdout = std::io::stdout().lock();
        for (key, value) in &final_values {
            let source = loaded.field_source(key);
            writeln!(
                stdout,
                "{key} = {} ({source})",
                format_value_for_table(value)
            )?;
        }
        if !loaded.warnings.is_empty() {
            writeln!(stdout)?;
            writeln!(stdout, "warnings:")?;
            for warning in &loaded.warnings {
                writeln!(
                    stdout,
                    "- [{}] {} ({})",
                    warning.reason_code, warning.field, warning.message
                )?;
            }
        }
        return stdout.flush().map_err(SearchError::Io);
    }
    let payload = loaded.to_effective_snapshot_at(iso_timestamp_now());
    emit_success_payload("config", &payload, format)
}

fn run_config_init_command(
    cli_input: &CliInput,
    explicit_config_path: Option<&Path>,
    project_config_path: Option<&Path>,
    user_config_path: Option<&Path>,
) -> SearchResult<()> {
    let target = explicit_config_path
        .or(project_config_path)
        .or(user_config_path)
        .ok_or_else(|| SearchError::InvalidConfig {
            field: "config.init.path".to_owned(),
            value: String::new(),
            reason: "unable to determine config path".to_owned(),
        })?;
    let path = target.to_path_buf();
    reject_directory_path(&path, "config.init.path")?;
    let template =
        FsfsConfig::default()
            .to_toml()
            .map_err(|source| SearchError::SubsystemError {
                subsystem: CONFIG_SUBSYSTEM,
                source: Box::new(io::Error::other(format!(
                    "failed to encode default config template: {source}"
                ))),
            })?;
    let created = if path.exists() {
        false
    } else {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&path, &template)?;
        true
    };
    if cli_input.format == OutputFormat::Table {
        let mut stdout = std::io::stdout().lock();
        if created {
            writeln!(stdout, "created {}", path.display())?;
        } else {
            writeln!(stdout, "exists {}", path.display())?;
        }
        return stdout.flush().map_err(SearchError::Io);
    }
    let payload = ConfigInitPayload {
        created,
        path: path.display().to_string(),
        template,
    };
    emit_success_payload("config", &payload, cli_input.format)
}

#[derive(Debug, Clone, Serialize)]
struct ConfigSetPayload {
    path: String,
    key: String,
    value: String,
}

#[derive(Debug, Clone, Serialize)]
struct ConfigResetPayload {
    path: String,
}

fn resolve_writable_config_path(
    explicit: Option<&Path>,
    project: Option<&Path>,
    user: Option<&Path>,
) -> SearchResult<PathBuf> {
    // Prefer: explicit > project > user. At least one must exist or be derivable.
    explicit
        .or(project)
        .or(user)
        .map(Path::to_path_buf)
        .ok_or_else(|| SearchError::InvalidConfig {
            field: "config.path".to_owned(),
            value: String::new(),
            reason: "unable to determine config path; use --config to specify one".to_owned(),
        })
        .and_then(|path| {
            reject_directory_path(&path, "config.path")?;
            Ok(path)
        })
}

fn reject_directory_path(path: &Path, field: &'static str) -> SearchResult<()> {
    if path.exists() && path.is_dir() {
        return Err(SearchError::InvalidConfig {
            field: field.to_owned(),
            value: path.display().to_string(),
            reason: "config path points to a directory".to_owned(),
        });
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_config_set_command(
    cli_input: &CliInput,
    explicit_config_path: Option<&Path>,
    project_config_path: Option<&Path>,
    user_config_path: Option<&Path>,
    key: &str,
    value: &str,
) -> SearchResult<()> {
    let path =
        resolve_writable_config_path(explicit_config_path, project_config_path, user_config_path)?;

    // Load the existing TOML file, or start from an empty table if it doesn't exist.
    let existing_text = if path.exists() {
        std::fs::read_to_string(&path)?
    } else {
        String::new()
    };
    // A config file is a TOML document. `str::parse::<toml::Value>` reads one
    // value, so it refused every table header, including the file this command
    // itself wrote; an empty document parses to an empty table.
    let mut doc = toml::Value::Table(toml::from_str::<toml::Table>(&existing_text).map_err(
        |source| SearchError::SubsystemError {
            subsystem: CONFIG_SUBSYSTEM,
            source: Box::new(io::Error::other(format!(
                "failed to parse existing config at {}: {source}",
                path.display()
            ))),
        },
    )?);

    // Navigate the dotted key path and set the value.
    let segments: Vec<&str> = key.split('.').collect();
    if segments.is_empty() || segments.iter().any(|s| s.is_empty()) {
        return Err(SearchError::InvalidConfig {
            field: "config.set.key".to_owned(),
            value: key.to_owned(),
            reason: "key must be a non-empty dot-separated path (e.g. 'search.rrf_k')".to_owned(),
        });
    }

    // Descend to the parent table, creating intermediate tables as needed.
    let mut cursor = &mut doc;
    for &segment in &segments[..segments.len() - 1] {
        if !cursor.is_table() {
            *cursor = toml::Value::Table(toml::map::Map::new());
        }
        cursor = cursor
            .as_table_mut()
            .ok_or_else(|| SearchError::SubsystemError {
                subsystem: CONFIG_SUBSYSTEM,
                source: Box::new(io::Error::other(format!(
                    "config.set path segment '{segment}' did not resolve to a table"
                ))),
            })?
            .entry(segment)
            .or_insert_with(|| toml::Value::Table(toml::map::Map::new()));
    }
    let leaf_key = segments[segments.len() - 1];

    // Parse the value: try bool, then integer, then float, then string.
    let parsed_value = if value.eq_ignore_ascii_case("true") {
        toml::Value::Boolean(true)
    } else if value.eq_ignore_ascii_case("false") {
        toml::Value::Boolean(false)
    } else if let Ok(i) = value.parse::<i64>() {
        toml::Value::Integer(i)
    } else if let Ok(f) = value.parse::<f64>() {
        if f.is_finite() {
            toml::Value::Float(f)
        } else {
            // TOML does not support inf/nan — treat as a literal string.
            toml::Value::String(value.to_owned())
        }
    } else {
        toml::Value::String(value.to_owned())
    };

    if !cursor.is_table() {
        *cursor = toml::Value::Table(toml::map::Map::new());
    }
    cursor
        .as_table_mut()
        .ok_or_else(|| SearchError::SubsystemError {
            subsystem: CONFIG_SUBSYSTEM,
            source: Box::new(io::Error::other(format!(
                "config.set path '{key}' did not resolve to a table"
            ))),
        })?
        .insert(leaf_key.to_owned(), parsed_value);

    // Write back.
    let output = toml::to_string_pretty(&doc).map_err(|source| SearchError::SubsystemError {
        subsystem: CONFIG_SUBSYSTEM,
        source: Box::new(io::Error::other(format!(
            "failed to encode config: {source}"
        ))),
    })?;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&path, &output)?;

    if cli_input.format == OutputFormat::Table {
        let mut stdout = std::io::stdout().lock();
        writeln!(stdout, "set {key}={value} in {}", path.display())?;
        return stdout.flush().map_err(SearchError::Io);
    }
    let payload = ConfigSetPayload {
        path: path.display().to_string(),
        key: key.to_owned(),
        value: value.to_owned(),
    };
    emit_success_payload("config", &payload, cli_input.format)
}

fn run_config_reset_command(
    cli_input: &CliInput,
    explicit_config_path: Option<&Path>,
    project_config_path: Option<&Path>,
    user_config_path: Option<&Path>,
) -> SearchResult<()> {
    let path =
        resolve_writable_config_path(explicit_config_path, project_config_path, user_config_path)?;
    let template =
        FsfsConfig::default()
            .to_toml()
            .map_err(|source| SearchError::SubsystemError {
                subsystem: CONFIG_SUBSYSTEM,
                source: Box::new(io::Error::other(format!(
                    "failed to encode default config: {source}"
                ))),
            })?;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&path, &template)?;

    if cli_input.format == OutputFormat::Table {
        let mut stdout = std::io::stdout().lock();
        writeln!(stdout, "reset config to defaults at {}", path.display())?;
        return stdout.flush().map_err(SearchError::Io);
    }
    let payload = ConfigResetPayload {
        path: path.display().to_string(),
    };
    emit_success_payload("config", &payload, cli_input.format)
}

fn flatten_config_values(config: &FsfsConfig) -> SearchResult<BTreeMap<String, Value>> {
    // Show values as a config file spells them: an unlimited
    // `search.default_limit` is `0` there, not the in-memory `usize::MAX`.
    let mut projected =
        serde_json::to_value(config).map_err(|source| SearchError::SubsystemError {
            subsystem: CONFIG_SUBSYSTEM,
            source: Box::new(io::Error::other(format!(
                "failed to project config to JSON value map: {source}"
            ))),
        })?;
    if config.search.default_limit == usize::MAX {
        projected["search"]["default_limit"] = Value::from(0);
    }
    // Internal serialization omits the conservative default to preserve old
    // indexing receipts. Operator diagnostics must still name the resolved
    // policy, including when the user explicitly selects that default.
    projected["indexing"]["upgrade_reuse"] = serde_json::to_value(config.indexing.upgrade_reuse)
        .map_err(|source| SearchError::SubsystemError {
            subsystem: CONFIG_SUBSYSTEM,
            source: Box::new(source),
        })?;
    projected["search"]["ranking_priors"] = Value::Bool(config.search.ranking_priors);
    projected["storage"]["generation_digest_receipts"] =
        Value::Bool(config.storage.generation_digest_receipts);
    let mut out = BTreeMap::new();
    flatten_json_paths("", &projected, &mut out);
    Ok(out)
}

fn flatten_json_paths(prefix: &str, value: &Value, out: &mut BTreeMap<String, Value>) {
    if let Value::Object(map) = value {
        for (key, child) in map {
            let next_prefix = if prefix.is_empty() {
                key.clone()
            } else {
                format!("{prefix}.{key}")
            };
            if child.is_object() {
                flatten_json_paths(&next_prefix, child, out);
            } else {
                out.insert(next_prefix, child.clone());
            }
        }
        return;
    }
    if !prefix.is_empty() {
        out.insert(prefix.to_owned(), value.clone());
    }
}

fn configured_precedence(has_explicit_config: bool) -> Vec<String> {
    if has_explicit_config {
        vec![
            "cli".into(),
            "env".into(),
            "config".into(),
            "defaults".into(),
        ]
    } else {
        vec![
            "cli".into(),
            "env".into(),
            "project".into(),
            "user".into(),
            "defaults".into(),
        ]
    }
}

fn config_file_summary(
    loaded: &ConfigLoadResult,
    explicit_config_path: Option<&Path>,
    project_config_path: Option<&Path>,
    user_config_path: Option<&Path>,
) -> ConfigFileSummary {
    ConfigFileSummary {
        explicit: explicit_config_path.map(|path| path.display().to_string()),
        project: project_config_path.map(|path| path.display().to_string()),
        user: user_config_path.map(|path| path.display().to_string()),
        active: loaded
            .config_file_used
            .as_ref()
            .map(|path| path.display().to_string()),
    }
}

const fn cli_command_name(command: CliCommand) -> &'static str {
    match command {
        CliCommand::Search => "search",
        CliCommand::Index => "index",
        CliCommand::Watch => "watch",
        CliCommand::Status => "status",
        CliCommand::Flush => "flush",
        CliCommand::Explain => "explain",
        CliCommand::Config => "config",
        CliCommand::Download => "download-models",
        CliCommand::Doctor => "doctor",
        CliCommand::Recover => "recover",
        CliCommand::Repair => "repair",
        CliCommand::Rollback => "rollback",
        CliCommand::Update => "update",
        CliCommand::Completions => "completions",
        CliCommand::Uninstall => "uninstall",
        CliCommand::Help => "help",
        CliCommand::Tui => "tui",
        CliCommand::Version => "version",
        CliCommand::Serve => "serve",
        CliCommand::AppendBatch => "append-batch",
        CliCommand::Delete => "delete",
        CliCommand::Export => "export",
        CliCommand::Fetch => "fetch",
        CliCommand::Compact => "compact",
        CliCommand::Daemon => "daemon",
    }
}

fn fallback_command_name(args: &[String]) -> String {
    args.first()
        .filter(|token| {
            !token.starts_with('-')
                && !token.is_empty()
                && token.len() <= 64
                && token
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
        })
        .cloned()
        .unwrap_or_else(|| "fsfs".to_owned())
}

fn requested_output_format(args: &[String]) -> Option<OutputFormat> {
    args.windows(2).rev().find_map(|pair| {
        if !matches!(pair[0].as_str(), "--format" | "-f") {
            return None;
        }
        match pair[1].as_str() {
            "table" => Some(OutputFormat::Table),
            "json" => Some(OutputFormat::Json),
            "csv" => Some(OutputFormat::Csv),
            "jsonl" => Some(OutputFormat::Jsonl),
            "toon" => Some(OutputFormat::Toon),
            _ => None,
        }
    })
}

fn report_process_error<WOut, WErr>(
    error: &SearchError,
    context: &ProcessErrorContext,
    stdout: &mut WOut,
    stderr: &mut WErr,
    timestamp: String,
) -> i32
where
    WOut: Write,
    WErr: Write,
{
    let reported = frankensearch_fsfs::output_schema::reported_output_error(error);
    #[cfg(unix)]
    let remote = reported.or_else(|| FsfsRuntime::forwarded_search_error(error));
    #[cfg(not(unix))]
    let remote = reported;
    let code = remote.map_or_else(|| exit_code_for(error), |remote| remote.exit_code);
    if reported.is_some() {
        return code;
    }
    #[cfg(unix)]
    if FsfsRuntime::forwarded_search_error_was_emitted(error) {
        return code;
    }
    // Source and parser errors can contain paths, patterns or source lines.
    // Keep the failure class and exit status without formatting their values.
    let primary_error = if context.privacy_preflight {
        frankensearch_fsfs::output_schema::OutputError::new(
            error.diagnostic_code(),
            "Privacy preflight failed. Check flags, discovery rules and read access.",
            code,
        )
    } else {
        remote.cloned().unwrap_or_else(|| {
            context.search_recovery.as_ref().map_or_else(
                || output_error_from(error),
                |recovery| recovery.output_error(error),
            )
        })
    };
    let primary_summary = format!("error: [{}] {}", primary_error.code, primary_error.message);
    // Export stdout is replacement input. Even a structured error would turn
    // a failed or interrupted inventory into a stream containing non-documents.
    if context.command == "export" {
        let _ = writeln!(stderr, "{primary_summary}");
        return code;
    }
    if context.stream {
        use frankensearch_fsfs::adapters::format_emitter::emit_stream_frame;
        use frankensearch_fsfs::stream_protocol::{
            StreamEvent, StreamFrame, StreamStartedEvent, terminal_event_from_output_error,
        };
        // Preparation failed before the runtime acquired output ownership.
        // Render the same stream protocol, with no speculative admission claim.
        let stream_id = format!("search-error-{}", std::process::id());
        let started = StreamFrame::new(
            &stream_id,
            0,
            &timestamp,
            "search",
            StreamEvent::<()>::Started(StreamStartedEvent::new(
                &stream_id,
                &context.query,
                context.format.to_string(),
            )),
        );
        let terminal = StreamFrame::new(
            &stream_id,
            1,
            &timestamp,
            "search",
            StreamEvent::<()>::Terminal(terminal_event_from_output_error(primary_error, 1, 1)),
        );
        if let Err(emission_error) = emit_stream_frame(&started, context.format, stdout)
            .and_then(|()| emit_stream_frame(&terminal, context.format, stdout))
        {
            let emission_error = output_error_from(&emission_error);
            let _ = writeln!(
                stderr,
                "{primary_summary}\nerror: failed to render fsfs stream error: [{}] {}",
                emission_error.code, emission_error.message
            );
        }
        return code;
    }
    let envelope: OutputEnvelope<()> = OutputEnvelope::error(
        primary_error,
        meta_for_format(&context.command, context.format),
        timestamp,
    );
    let emission = match context.format {
        OutputFormat::Table => emit_error_envelope(&envelope, context.format, stderr),
        OutputFormat::Json | OutputFormat::Csv | OutputFormat::Jsonl | OutputFormat::Toon => {
            emit_error_envelope(&envelope, context.format, stdout)
        }
    };

    if let Err(emission_error) = emission {
        // Table errors already use stderr. Once that writer fails, another
        // diagnostic cannot repair its partial output or safely retry it.
        if context.format == OutputFormat::Table && matches!(&emission_error, SearchError::Io(_)) {
            return code;
        }
        let emission_error = output_error_from(&emission_error);
        let _ = writeln!(
            stderr,
            "{primary_summary}\nerror: failed to render structured fsfs error output: [{}] {}",
            emission_error.code, emission_error.message
        );
    }

    code
}

fn emit_error_envelope<W: Write>(
    envelope: &OutputEnvelope<()>,
    format: OutputFormat,
    writer: &mut W,
) -> SearchResult<()> {
    emit_envelope(envelope, format, writer)?;
    if format != OutputFormat::Jsonl {
        writer.write_all(b"\n").map_err(SearchError::Io)?;
    }
    writer.flush().map_err(SearchError::Io)
}

fn emit_success_payload<T: Serialize>(
    command: &str,
    payload: &T,
    format: OutputFormat,
) -> SearchResult<()> {
    let envelope = OutputEnvelope::success(
        payload,
        meta_for_format(command, format),
        iso_timestamp_now(),
    );
    let mut stdout = std::io::stdout();
    emit_envelope(&envelope, format, &mut stdout)?;
    if format != OutputFormat::Jsonl {
        stdout.write_all(b"\n").map_err(SearchError::Io)?;
    }
    Ok(())
}

fn apply_cli_env_overrides(
    cli_input: &mut CliInput,
    env_map: &HashMap<String, String>,
) -> SearchResult<()> {
    if !cli_input.no_color
        && let Some(no_color) = parse_env_bool(env_map, "FRANKENSEARCH_NO_COLOR", "FSFS_NO_COLOR")?
    {
        cli_input.no_color = no_color;
    }
    // no-color.org: a present, non-empty NO_COLOR disables color.
    if env_map
        .get("NO_COLOR")
        .is_some_and(|value| !value.is_empty())
    {
        cli_input.no_color = true;
    }

    if !cli_input.verbose
        && !cli_input.quiet
        && let Some(verbose) = parse_env_bool(env_map, "FRANKENSEARCH_VERBOSE", "FSFS_VERBOSE")?
    {
        cli_input.verbose = verbose;
    }

    Ok(())
}

fn parse_generation_retention(
    env_map: &HashMap<String, String>,
) -> SearchResult<frankensearch_fsfs::generation_store::GenerationRetention> {
    use frankensearch_fsfs::generation_store::GenerationRetention;
    const CANONICAL: &str = "FRANKENSEARCH_GENERATION_RETENTION";
    const LEGACY: &str = "FSFS_GENERATION_RETENTION";
    let Some((name, value)) = env_map
        .get(CANONICAL)
        .map(|value| (CANONICAL, value))
        .or_else(|| env_map.get(LEGACY).map(|value| (LEGACY, value)))
    else {
        return Ok(GenerationRetention::default());
    };
    GenerationRetention::parse(value).ok_or_else(|| SearchError::InvalidConfig {
        field: name.to_owned(),
        value: value.clone(),
        reason: "expected collect, report, or off".to_owned(),
    })
}

fn parse_env_bool(
    env_map: &HashMap<String, String>,
    canonical: &'static str,
    legacy: &'static str,
) -> SearchResult<Option<bool>> {
    let Some((name, value)) = env_map
        .get(canonical)
        .map(|value| (canonical, value))
        .or_else(|| env_map.get(legacy).map(|value| (legacy, value)))
    else {
        return Ok(None);
    };
    let parsed = parse_bool_token(value).ok_or_else(|| SearchError::InvalidConfig {
        field: name.to_owned(),
        value: value.clone(),
        reason: "expected boolean (true/false/1/0/yes/no/on/off)".to_owned(),
    })?;
    Ok(Some(parsed))
}

fn parse_bool_token(value: &str) -> Option<bool> {
    match value.to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" => Some(false),
        _ => None,
    }
}

fn format_value_for_table(value: &Value) -> String {
    serde_json::to_string(value).unwrap_or_else(|_| "null".to_owned())
}

fn iso_timestamp_now() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    format_epoch_secs_utc(secs)
}

fn format_epoch_secs_utc(secs: u64) -> String {
    let days_since_epoch = secs / 86_400;
    let time_of_day = secs % 86_400;
    let hours = time_of_day / 3_600;
    let minutes = (time_of_day % 3_600) / 60;
    let seconds = time_of_day % 60;
    let (year, month, day) = epoch_days_to_ymd(days_since_epoch);
    format!("{year:04}-{month:02}-{day:02}T{hours:02}:{minutes:02}:{seconds:02}Z")
}

const fn epoch_days_to_ymd(days: u64) -> (u64, u64, u64) {
    let z = days + 719_468;
    let era = z / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let year = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if month <= 2 { year + 1 } else { year };
    (year, month, day)
}

#[cfg(test)]
mod tests {
    use super::{
        CliCommand, ConfigAction, ProcessErrorContext, SearchError, allow_missing_explicit_config,
        apply_cli_env_overrides, authority_recovery_options_requested, expand_cli_config_path,
        flatten_config_values, parse_bool_token, report_process_error, run_config_get_command,
        run_config_init_command, run_config_reset_command, run_config_set_command,
        run_config_show_command,
    };
    use frankensearch_fsfs::config::PressureProfile;
    use frankensearch_fsfs::{
        CliInput, CliOverrides, OutputFormat, load_from_layered_sources, load_from_sources,
    };
    use std::collections::HashMap;
    use std::path::{Path, PathBuf};
    use tempfile::tempdir;
    use toml::Value;

    #[test]
    fn authority_recovery_route_preserves_complete_store_recovery_and_literal_values() {
        for arguments in [
            vec![],
            vec!["--help"],
            vec!["--index-dir", "store", "--previous", "--apply"],
            vec![
                "--index-dir",
                "store",
                "--resume-file",
                "preparation.json",
                "--confirm-durability",
            ],
            vec![
                "--index-dir",
                "store",
                "--previous",
                "--query",
                "--authority-receipt",
            ],
            vec!["--index-dir", "--authority-store", "--previous"],
            vec!["--filter", "--authority-mode=lexical"],
            vec!["--config", "--authority-config"],
            vec!["--", "--authority-receipt=literal"],
        ] {
            assert!(
                !authority_recovery_options_requested(
                    arguments.iter().map(|arg| std::ffi::OsString::from(*arg))
                ),
                "{arguments:?}"
            );
        }
    }

    #[test]
    fn authority_recovery_route_keeps_missing_malformed_and_mixed_options_in_native_validation() {
        for arguments in [
            vec!["--authority-receipt", "attempt.json"],
            vec!["--authority-receipt=attempt.json"],
            vec!["--authority-receipt"],
            vec!["--authority-receipt="],
            vec!["--authority-max-image-bytes=4096"],
            vec!["--authority-unknown"],
            vec!["--format", "json", "--authority-receipt=attempt.json"],
            vec![
                "--index-dir",
                "store",
                "--previous",
                "--authority-receipt=attempt.json",
            ],
            vec!["--query", "--authority-receipt", "--authority-mode=lexical"],
            vec!["--authority-receipt=attempt.json", "--", "--previous"],
        ] {
            assert!(
                authority_recovery_options_requested(
                    arguments.iter().map(|arg| std::ffi::OsString::from(*arg))
                ),
                "{arguments:?}"
            );
        }
    }

    #[test]
    fn expand_cli_config_path_expands_tilde_prefix() {
        let expanded =
            expand_cli_config_path(Path::new("~/cfg/fsfs.toml"), Path::new("/home/alex"));
        assert_eq!(expanded, PathBuf::from("/home/alex/cfg/fsfs.toml"));
    }

    #[test]
    fn expand_cli_config_path_keeps_absolute_paths() {
        let expanded = expand_cli_config_path(Path::new("/tmp/fsfs.toml"), Path::new("/home/alex"));
        assert_eq!(expanded, PathBuf::from("/tmp/fsfs.toml"));
    }

    #[test]
    fn expand_cli_config_path_bare_tilde() {
        let expanded = expand_cli_config_path(Path::new("~"), Path::new("/home/alex"));
        assert_eq!(expanded, PathBuf::from("/home/alex"));
    }

    #[test]
    fn expand_cli_config_path_keeps_relative_paths() {
        let expanded =
            expand_cli_config_path(Path::new("relative/config.toml"), Path::new("/home/alex"));
        assert_eq!(expanded, PathBuf::from("relative/config.toml"));
    }

    #[test]
    fn parse_bool_token_accepts_standard_values() {
        assert_eq!(parse_bool_token("true"), Some(true));
        assert_eq!(parse_bool_token("on"), Some(true));
        assert_eq!(parse_bool_token("0"), Some(false));
        assert_eq!(parse_bool_token("No"), Some(false));
        assert_eq!(parse_bool_token("bad"), None);
    }

    #[test]
    fn cli_env_overrides_apply_when_flags_absent() {
        let mut input = CliInput::default();
        let env = HashMap::from([
            ("FRANKENSEARCH_NO_COLOR".to_owned(), "1".to_owned()),
            ("FRANKENSEARCH_VERBOSE".to_owned(), "true".to_owned()),
        ]);
        apply_cli_env_overrides(&mut input, &env).expect("apply env");
        assert!(input.no_color);
        assert!(input.verbose);
    }

    #[test]
    fn standard_no_color_env_disables_color_only_when_non_empty() {
        let mut input = CliInput::default();
        let env = HashMap::from([("NO_COLOR".to_owned(), "1".to_owned())]);
        apply_cli_env_overrides(&mut input, &env).expect("apply env");
        assert!(input.no_color);

        let mut input = CliInput::default();
        let env = HashMap::from([("NO_COLOR".to_owned(), String::new())]);
        apply_cli_env_overrides(&mut input, &env).expect("apply env");
        assert!(!input.no_color, "an empty NO_COLOR is not a request");
    }

    #[test]
    fn recovery_contract_preserves_requested_machine_format() {
        let args = ["search", "semantic query", "--format", "json"]
            .into_iter()
            .map(str::to_owned)
            .collect::<Vec<_>>();

        let context = ProcessErrorContext::from_args(&args, true);

        assert_eq!(context.command, "search");
        assert_eq!(context.format, OutputFormat::Json);
        assert_eq!(context.query, "semantic query");
    }

    #[test]
    fn recovery_contract_recovers_format_from_malformed_cli() {
        let args = [
            "search",
            "semantic query",
            "--format",
            "json",
            "--format",
            "toon",
            "--not-a-real-flag",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect::<Vec<_>>();

        let context = ProcessErrorContext::from_args(&args, false);

        assert_eq!(context.command, "search");
        assert_eq!(context.format, OutputFormat::Toon);
        assert!(context.search_recovery.is_none());
        assert!(context.query.is_empty());
        assert!(!context.stream);
    }

    #[test]
    fn malformed_fetch_error_preserves_inline_format_and_ignores_literal_id() {
        let base = ["fetch", "--authority-receipt=current.json", "--max-bytes=3"];
        for (options, format) in [
            (
                vec!["--doc-id", "keep", "--format=jsonl"],
                OutputFormat::Jsonl,
            ),
            (vec!["--doc-id", "--format=jsonl"], OutputFormat::Json),
            (vec!["--doc-id=--format=jsonl"], OutputFormat::Json),
        ] {
            let args: Vec<_> = base.into_iter().chain(options).map(str::to_owned).collect();
            let context = ProcessErrorContext::from_args(&args, false);
            assert_eq!(context.command, "fetch");
            assert_eq!(context.format, format);
        }
    }

    #[test]
    fn terminal_recovery_matches_json_jsonl_and_toon_with_resolved_offline_policy() {
        use frankensearch_core::recovery_plan::{
            InteractionPolicy, NetworkPolicy, RecoveryPolicy, RecoveryRequest, RequestMode,
            SemanticReadiness, TrustedRecoveryContext, plan,
        };
        use frankensearch_core::types::RetrievalTopology;
        use frankensearch_fsfs::stream_protocol::{StreamEvent, StreamFrame, StreamTerminalStatus};
        use frankensearch_fsfs::{CliCommand, FsfsConfig, FsfsRuntime};

        let error = SearchError::ModelLoadFailed {
            path: PathBuf::from("/private/model/weights.bin"),
            source: Box::new(std::io::Error::other("private provider body and query")),
        };
        let policy = RecoveryPolicy {
            interaction: InteractionPolicy::NonInteractive,
            network: NetworkPolicy::Offline,
            acquisition_authorization: None,
        };
        let state = SemanticReadiness::ReadinessUnproven;
        let request = RecoveryRequest {
            mode: RequestMode::ExplicitSemantic,
            requested_topology: RetrievalTopology::QualityOnly,
        };
        let expected_plan = serde_json::to_value(
            plan(TrustedRecoveryContext::new(
                &state, request, &policy, None, 0,
            ))
            .unwrap(),
        )
        .unwrap();
        assert!(!expected_plan.to_string().contains("/private/model/"));
        let mut expected = super::output_error_from(&error);
        expected.recovery_plan = Some(expected_plan);
        for (format, stream) in [
            (OutputFormat::Json, false),
            (OutputFormat::Jsonl, true),
            (OutputFormat::Toon, true),
        ] {
            let mut config = FsfsConfig::default();
            // Policy comes from resolved config, with no --offline CLI flag.
            config.indexing.offline = true;
            let runtime = FsfsRuntime::new(config).with_cli_input(CliInput {
                command: CliCommand::Search,
                quality_only: true,
                format,
                stream,
                ..CliInput::default()
            });
            let context = ProcessErrorContext {
                command: "search".to_owned(),
                query: "query".to_owned(),
                format,
                stream,
                privacy_preflight: false,
                search_recovery: runtime.search_recovery_context(),
            };
            let mut stdout = Vec::new();
            let mut stderr = Vec::new();
            assert_eq!(
                report_process_error(
                    &error,
                    &context,
                    &mut stdout,
                    &mut stderr,
                    "2026-11-11T00:00:00Z".to_owned(),
                ),
                expected.exit_code
            );
            assert!(stderr.is_empty());
            let text = String::from_utf8(stdout).unwrap();
            assert!(!text.contains("private provider body and query"));
            if !stream {
                let envelope: frankensearch_fsfs::OutputEnvelope<()> =
                    serde_json::from_str(&text).unwrap();
                assert_eq!(envelope.error.as_ref(), Some(&expected));
                continue;
            }
            let frames: Vec<StreamFrame<serde_json::Value>> = if format == OutputFormat::Jsonl {
                text.lines()
                    .map(|line| serde_json::from_str(line).unwrap())
                    .collect()
            } else {
                text.split('\u{001e}')
                    .filter(|record| !record.trim().is_empty())
                    .map(|record| {
                        frankensearch_fsfs::stream_protocol::decode_stream_frame_toon(record.trim())
                            .unwrap()
                    })
                    .collect()
            };
            assert_eq!(frames.len(), 2);
            assert!(matches!(frames[0].event, StreamEvent::Started(_)));
            let StreamEvent::Terminal(terminal) = &frames[1].event else {
                panic!("exactly one terminal must follow Started");
            };
            assert_eq!(terminal.status, StreamTerminalStatus::Failed);
            assert_eq!(terminal.exit_code, expected.exit_code);
            assert_eq!(terminal.error.as_ref(), Some(&expected));
        }
    }

    #[test]
    fn authority_export_errors_stay_off_stdout_even_in_jsonl_mode() {
        let args = ["export", "--authority-receipt", "--format", "jsonl"].map(str::to_owned);
        let error = frankensearch_fsfs::parse_cli_args(args.iter().cloned()).unwrap_err();
        let context = ProcessErrorContext::from_args(&args, false);
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        let code = report_process_error(
            &error,
            &context,
            &mut stdout,
            &mut stderr,
            "2026-12-05T00:00:00Z".to_owned(),
        );
        assert_ne!(code, 0);
        assert!(stdout.is_empty());
        assert!(
            String::from_utf8(stderr)
                .unwrap()
                .contains("--authority-receipt")
        );
    }

    #[test]
    fn recovery_contract_exits_78_with_json_model_error() {
        let error = SearchError::ModelNotFound {
            name: "potion-128m".to_owned(),
        };
        let context = ProcessErrorContext {
            command: "search".to_owned(),
            query: "query".to_owned(),
            format: OutputFormat::Json,
            stream: false,
            privacy_preflight: false,
            search_recovery: None,
        };
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();

        let code = report_process_error(
            &error,
            &context,
            &mut stdout,
            &mut stderr,
            "2026-07-28T00:00:00Z".to_owned(),
        );

        assert_eq!(code, 78);
        assert_eq!(stderr, [] as [u8; 0]);
        let value: serde_json::Value =
            serde_json::from_slice(&stdout).expect("parse process error envelope");
        assert_eq!(value["ok"], false);
        assert_eq!(value["error"]["code"], "model_not_found");
        assert_eq!(value["error"]["exit_code"], 78);
        assert_eq!(value["meta"]["command"], "search");
        assert_eq!(value["meta"]["format"], "json");
        let suggestion = value["error"]["suggestion"]
            .as_str()
            .expect("model error carries recovery suggestion");
        assert!(suggestion.contains("fsfs download-models --model potion-128m"));
        assert!(suggestion.contains("FRANKENSEARCH_MODEL_DIR"));
        assert!(
            !suggestion.contains("auto-install")
                && !suggestion.contains("first use")
                && !suggestion.contains("bundled")
        );
    }

    #[test]
    fn process_error_preserves_reported_exit_without_writing_after_terminal() {
        use frankensearch_fsfs::output_schema::mark_output_reported;
        let error = mark_output_reported(super::output_error_from(&SearchError::ModelNotFound {
            name: "potion-128m".to_owned(),
        }));
        let context = ProcessErrorContext {
            command: "search".to_owned(),
            query: "query".to_owned(),
            format: OutputFormat::Jsonl,
            stream: true,
            privacy_preflight: false,
            search_recovery: None,
        };
        let mut stdout = b"already emitted terminal\n".to_vec();
        let mut stderr = Vec::new();
        assert_eq!(
            report_process_error(
                &error,
                &context,
                &mut stdout,
                &mut stderr,
                "2026-10-27T00:00:00Z".to_owned(),
            ),
            78
        );
        assert_eq!(stdout, b"already emitted terminal\n");
        assert!(stderr.is_empty());
    }

    #[test]
    fn process_error_emission_preserves_trailer_and_flush_io_errors() {
        struct Transport {
            remaining: usize,
            failed: bool,
        }
        impl std::io::Write for Transport {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                assert!(!self.failed, "no write after the first transport failure");
                if self.remaining == 0 {
                    self.failed = true;
                    return Err(std::io::ErrorKind::BrokenPipe.into());
                }
                let count = bytes.len().min(self.remaining);
                self.remaining -= count;
                Ok(count)
            }

            fn flush(&mut self) -> std::io::Result<()> {
                assert!(!self.failed, "no flush after a failed write");
                self.failed = true;
                Err(std::io::ErrorKind::BrokenPipe.into())
            }
        }
        for format in [
            OutputFormat::Json,
            OutputFormat::Jsonl,
            OutputFormat::Toon,
            OutputFormat::Csv,
            OutputFormat::Table,
        ] {
            let envelope = super::OutputEnvelope::<()>::error(
                super::output_error_from(&SearchError::ModelNotFound {
                    name: "model".into(),
                }),
                super::meta_for_format("search", format),
                "2026-11-10T00:00:00Z".to_owned(),
            );
            let mut successful = Vec::new();
            super::emit_error_envelope(&envelope, format, &mut successful).unwrap();
            for remaining in [successful.len() - 1, usize::MAX] {
                let mut writer = Transport {
                    remaining,
                    failed: false,
                };
                let error = super::emit_error_envelope(&envelope, format, &mut writer).unwrap_err();
                assert!(writer.failed, "the transport failure must execute");
                assert!(matches!(error, SearchError::Io(source)
                    if source.kind() == std::io::ErrorKind::BrokenPipe));
            }
        }
    }

    #[test]
    fn process_error_fallback_preserves_primary_code_and_exit_on_transport_failure() {
        struct Transport {
            remaining: usize,
            fail_flush: bool,
            failed: bool,
        }
        impl std::io::Write for Transport {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                assert!(!self.failed, "no write after the first transport failure");
                if self.remaining == 0 {
                    self.failed = true;
                    return Err(std::io::ErrorKind::BrokenPipe.into());
                }
                let count = bytes.len().min(self.remaining);
                self.remaining -= count;
                Ok(count)
            }

            fn flush(&mut self) -> std::io::Result<()> {
                assert!(!self.failed, "no flush after a failed write");
                if self.fail_flush {
                    self.failed = true;
                    Err(std::io::ErrorKind::BrokenPipe.into())
                } else {
                    Ok(())
                }
            }
        }
        let error = SearchError::ModelNotFound {
            name: "potion-128m".to_owned(),
        };
        for (format, stream) in [
            (OutputFormat::Json, false),
            (OutputFormat::Jsonl, false),
            (OutputFormat::Toon, false),
            (OutputFormat::Csv, false),
            (OutputFormat::Jsonl, true),
            (OutputFormat::Toon, true),
        ] {
            let context = ProcessErrorContext {
                command: "search".to_owned(),
                query: "query".to_owned(),
                format,
                stream,
                privacy_preflight: false,
                search_recovery: None,
            };
            let mut successful = Vec::new();
            let mut stderr = Vec::new();
            assert_eq!(
                report_process_error(
                    &error,
                    &context,
                    &mut successful,
                    &mut stderr,
                    "2026-11-11T00:00:00Z".to_owned(),
                ),
                78
            );
            assert!(stderr.is_empty());
            for (remaining, fail_flush) in [
                (0, false),
                (successful.len() - 1, false),
                (usize::MAX, true),
            ] {
                let mut stdout = Transport {
                    remaining,
                    fail_flush,
                    failed: false,
                };
                let mut stderr = Vec::new();
                assert_eq!(
                    report_process_error(
                        &error,
                        &context,
                        &mut stdout,
                        &mut stderr,
                        "2026-11-11T00:00:00Z".to_owned(),
                    ),
                    78
                );
                assert!(stdout.failed, "the transport failure must execute");
                let stderr = String::from_utf8(stderr).expect("UTF-8 fallback diagnostic");
                let primary = stderr.lines().next().expect("primary failure diagnostic");
                assert!(primary.starts_with("error: [model_not_found] "));
                assert!(primary.contains("potion-128m"));
                assert!(stderr.contains("error: failed to render "));
                // Public diagnostics preserve the I/O class and kind without
                // invoking the opaque source's Display implementation.
                assert!(stderr.contains("[io_error]"), "{stderr}");
                assert!(stderr.contains("BrokenPipe"), "{stderr}");
            }
        }
    }

    #[test]
    fn process_error_transport_fallback_never_formats_opaque_sources() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        const PRIVATE: &str = "PRIVATE_PROVIDER_BODY_MUST_NOT_BE_RENDERED";
        #[derive(Debug)]
        struct PrivateSource(Arc<AtomicUsize>);
        impl std::fmt::Display for PrivateSource {
            fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                self.0.fetch_add(1, Ordering::SeqCst);
                formatter.write_str(PRIVATE)
            }
        }
        impl std::error::Error for PrivateSource {}
        struct Transport {
            private: bool,
            formatted: Arc<AtomicUsize>,
            failed: bool,
        }
        impl std::io::Write for Transport {
            fn write(&mut self, _bytes: &[u8]) -> std::io::Result<usize> {
                assert!(!self.failed, "no write after the first transport failure");
                self.failed = true;
                Err(if self.private {
                    std::io::Error::other(PrivateSource(Arc::clone(&self.formatted)))
                } else {
                    std::io::ErrorKind::BrokenPipe.into()
                })
            }
            fn flush(&mut self) -> std::io::Result<()> {
                assert!(!self.failed, "no flush after a failed write");
                Ok(())
            }
        }
        for (format, stream) in [
            (OutputFormat::Json, false),
            (OutputFormat::Jsonl, false),
            (OutputFormat::Toon, false),
            (OutputFormat::Csv, false),
            (OutputFormat::Jsonl, true),
            (OutputFormat::Toon, true),
        ] {
            for (private_primary, private_transport) in [(true, false), (false, true), (true, true)]
            {
                let formatted = Arc::new(AtomicUsize::new(0));
                let error = if private_primary {
                    SearchError::ModelLoadFailed {
                        // Model paths are a bounded public field; only the
                        // opaque source below carries the private marker.
                        path: "/models/broken.onnx".into(),
                        source: Box::new(PrivateSource(Arc::clone(&formatted))),
                    }
                } else {
                    SearchError::ModelNotFound {
                        name: "potion-128m".to_owned(),
                    }
                };
                let public = super::output_error_from(&error);
                let context = ProcessErrorContext {
                    command: "search".to_owned(),
                    query: "query".to_owned(),
                    format,
                    stream,
                    privacy_preflight: false,
                    search_recovery: None,
                };
                let mut successful = Vec::new();
                let mut stderr = Vec::new();
                assert_eq!(
                    report_process_error(
                        &error,
                        &context,
                        &mut successful,
                        &mut stderr,
                        "2026-11-11T00:00:00Z".to_owned()
                    ),
                    78
                );
                assert!(stderr.is_empty());
                let successful = String::from_utf8(successful).expect("UTF-8 public error");
                assert!(successful.contains(&public.code));
                assert!(!successful.contains(PRIVATE));
                assert_eq!(formatted.load(Ordering::SeqCst), 0);
                let mut stdout = Transport {
                    private: private_transport,
                    formatted: Arc::clone(&formatted),
                    failed: false,
                };
                assert_eq!(
                    report_process_error(
                        &error,
                        &context,
                        &mut stdout,
                        &mut stderr,
                        "2026-11-11T00:00:00Z".to_owned()
                    ),
                    78
                );
                assert!(stdout.failed, "the transport failure must execute");
                let stderr = String::from_utf8(stderr).expect("UTF-8 public fallback");
                assert!(!stderr.contains(PRIVATE), "{stderr}");
                assert_eq!(formatted.load(Ordering::SeqCst), 0);
                assert!(stderr.starts_with(&format!("error: [{}] ", public.code)));
                assert!(stderr.contains(&public.message));
                assert!(stderr.contains("error: failed to render "));
                assert!(stderr.contains("[io_error]"), "{stderr}");
                assert!(stderr.contains(if private_transport {
                    "Other"
                } else {
                    "BrokenPipe"
                }));
            }
        }
    }

    #[test]
    fn process_error_does_not_retry_a_failed_stderr() {
        #[derive(Default)]
        struct BrokenOutput {
            failed: bool,
        }
        impl std::io::Write for BrokenOutput {
            fn write(&mut self, _bytes: &[u8]) -> std::io::Result<usize> {
                assert!(!self.failed, "no write after the first transport failure");
                self.failed = true;
                Err(std::io::ErrorKind::BrokenPipe.into())
            }

            fn flush(&mut self) -> std::io::Result<()> {
                assert!(!self.failed, "no flush after a failed write");
                Ok(())
            }
        }
        for (format, stream) in [
            (OutputFormat::Table, false),
            (OutputFormat::Json, false),
            (OutputFormat::Jsonl, false),
            (OutputFormat::Toon, false),
            (OutputFormat::Csv, false),
            (OutputFormat::Jsonl, true),
            (OutputFormat::Toon, true),
        ] {
            let error = SearchError::ModelNotFound {
                name: "potion-128m".to_owned(),
            };
            let context = ProcessErrorContext {
                command: "search".to_owned(),
                query: "query".to_owned(),
                format,
                stream,
                privacy_preflight: false,
                search_recovery: None,
            };
            let mut stdout = BrokenOutput::default();
            let mut stderr = BrokenOutput::default();
            assert_eq!(
                report_process_error(
                    &error,
                    &context,
                    &mut stdout,
                    &mut stderr,
                    "2026-11-11T00:00:00Z".to_owned()
                ),
                78
            );
            assert!(stderr.failed, "every error route must exercise stderr");
            assert_eq!(stdout.failed, format != OutputFormat::Table);
        }
    }

    #[test]
    fn privacy_preflight_keeps_error_codes_without_echoing_sources_or_hijacking_queries() {
        let query = ["search", "--", "--privacy-preflight"].map(str::to_owned);
        let search = ProcessErrorContext::from_args(&query, false);
        assert!(!search.privacy_preflight);
        assert_eq!(search.query, "--privacy-preflight");
        let args = ["idx", "--privacy-preflight", "--format", "json"].map(str::to_owned);
        let context = ProcessErrorContext::from_args(&args, false);
        assert!(context.privacy_preflight);
        for error in [
            SearchError::Io(std::io::Error::other("private-marker")),
            SearchError::Cancelled {
                phase: "private-marker".to_owned(),
                reason: "private-marker".to_owned(),
            },
        ] {
            let mut stdout = Vec::new();
            let mut stderr = Vec::new();
            let code = report_process_error(
                &error,
                &context,
                &mut stdout,
                &mut stderr,
                "2026-12-15T00:00:00Z".to_owned(),
            );
            assert_eq!(code, super::exit_code_for(&error));
            assert!(!String::from_utf8_lossy(&stdout).contains("private-marker"));
            assert!(stderr.is_empty());
            let record: serde_json::Value = serde_json::from_slice(&stdout).unwrap();
            assert_eq!(record["error"]["code"], error.diagnostic_code());
            assert_eq!(record["error"]["exit_code"], code);
        }
    }

    #[test]
    fn process_io_emission_keeps_input_pipe_errors_structured() {
        // ErrorKind alone does not establish that stdout failed: an input
        // or network operation can return BrokenPipe too.
        for kind in [
            std::io::ErrorKind::BrokenPipe,
            std::io::ErrorKind::PermissionDenied,
        ] {
            let context = ProcessErrorContext {
                command: "search".to_owned(),
                query: "query".to_owned(),
                format: OutputFormat::Json,
                stream: false,
                privacy_preflight: false,
                search_recovery: None,
            };
            let error = SearchError::Io(kind.into());
            let mut stdout = Vec::new();
            let mut stderr = Vec::new();
            assert_eq!(
                report_process_error(
                    &error,
                    &context,
                    &mut stdout,
                    &mut stderr,
                    "2026-11-10T00:00:00Z".to_owned(),
                ),
                super::exit_code_for(&error)
            );
            let record: serde_json::Value = serde_json::from_slice(&stdout).unwrap();
            assert_eq!(record["error"]["code"], "io_error");
            assert!(stderr.is_empty());
        }
    }

    #[test]
    fn preparation_failure_uses_the_requested_stream_protocol() {
        use frankensearch_fsfs::stream_protocol::{StreamEvent, StreamFrame};
        for (command, query, format, explicit_format) in [
            ("search", "query", "jsonl", true),
            ("s", "café 東京", "toon", true),
            ("s", "--limit=5", "jsonl", false),
            ("search", "--format toon --stream", "toon", true),
            ("search", "line one\r\nline two\t尾", "toon", true),
            ("search", "line one\nline two\u{001e}尾", "jsonl", true),
            ("s", "line one\nline two\u{001e}尾", "toon", true),
        ] {
            let mut args = vec![command.to_owned(), "--stream".to_owned()];
            if explicit_format {
                args.extend(["--format".to_owned(), format.to_owned()]);
            }
            args.extend(["--".to_owned(), query.to_owned()]);
            let context = ProcessErrorContext::from_args(&args, false);
            assert_eq!(context.command, "search");
            assert_eq!(context.query, query);
            assert!(context.stream);
            let error = SearchError::ModelNotFound {
                name: "potion-128m".to_owned(),
            };
            let mut stdout = Vec::new();
            let mut stderr = Vec::new();
            assert_eq!(
                report_process_error(
                    &error,
                    &context,
                    &mut stdout,
                    &mut stderr,
                    "2026-10-27T00:00:00Z".to_owned()
                ),
                78
            );
            if format == "toon" && query.contains('\u{001e}') {
                assert!(stdout.is_empty(), "refuse before writing a frame prefix");
                let diagnostic = String::from_utf8(stderr).expect("UTF-8 public fallback");
                assert!(diagnostic.contains("[model_not_found]"));
                assert!(diagnostic.contains("[invalid_config]"));
                assert!(diagnostic.contains("--format jsonl"));
                assert!(!diagnostic.contains('\u{001e}'));
                continue;
            }
            assert!(stderr.is_empty());
            let text = String::from_utf8(stdout).expect("utf8 stream");
            let frames: Vec<StreamFrame<serde_json::Value>> = if format == "jsonl" {
                text.lines()
                    .map(|line| serde_json::from_str(line).expect("stream frame"))
                    .collect()
            } else {
                text.split('\u{001e}')
                    .filter(|record| !record.trim().is_empty())
                    .map(|record| {
                        frankensearch_fsfs::stream_protocol::decode_stream_frame_toon(record.trim())
                            .expect("TOON stream frame")
                    })
                    .collect()
            };
            assert_eq!(frames.len(), 2, "Started and one final terminal only");
            let StreamEvent::Started(started) = &frames[0].event else {
                panic!("started frame");
            };
            assert_eq!(started.query, query);
            assert_eq!(started.stream_id, frames[0].stream_id);
            assert_eq!(started.format, format);
            assert_eq!(frames[0].seq, 0);
            assert_eq!(frames[1].seq, 1);
            assert_eq!(frames[0].stream_id, frames[1].stream_id);
            match &frames[1].event {
                StreamEvent::Terminal(terminal) => assert_eq!(terminal.exit_code, 78),
                event => panic!("expected terminal, got {event:?}"),
            }
        }
    }

    #[test]
    fn recovery_contract_renders_human_model_error_to_stderr() {
        let error = SearchError::EmbedderUnavailable {
            model: "all-MiniLM-L6-v2".to_owned(),
            reason: "model files are absent".to_owned(),
        };
        let context = ProcessErrorContext {
            command: "search".to_owned(),
            query: "query".to_owned(),
            format: OutputFormat::Table,
            stream: false,
            privacy_preflight: false,
            search_recovery: None,
        };
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();

        let code = report_process_error(
            &error,
            &context,
            &mut stdout,
            &mut stderr,
            "2026-07-28T00:00:00Z".to_owned(),
        );

        assert_eq!(code, 78);
        assert_eq!(stdout, [] as [u8; 0]);
        let rendered = String::from_utf8(stderr).expect("human error is utf-8");
        assert!(rendered.contains("error: [embedder_unavailable]"));
        assert!(rendered.contains("Fix:"));
    }

    #[test]
    fn config_inspection_preserves_winning_cli_and_untouched_file_origin() {
        let dir = tempdir().expect("tempdir");
        let path = dir.path().join("fsfs.toml");
        std::fs::write(
            &path,
            "[pressure]\nprofile = 'strict'\n[search]\nfast_only = false\nquality_timeout_ms = 500\n",
        )
        .expect("write config");
        let env = HashMap::new();
        let cli = CliOverrides {
            fast_only: Some(true),
            ..CliOverrides::default()
        };
        let loaded = load_from_sources(Some(&path), &env, &cli, dir.path())
            .expect("winning CLI request makes final config valid");
        let final_values = flatten_config_values(&loaded.config).expect("project final config");
        assert_eq!(final_values["pressure.profile"], "strict");
        assert_eq!(final_values["search.fast_only"], true);
        assert_eq!(loaded.field_source("search.fast_only"), "cli");
        assert_eq!(final_values["search.quality_timeout_ms"], 500);
        assert_eq!(loaded.field_source("search.quality_timeout_ms"), "config");
        run_config_get_command(&loaded, OutputFormat::Json, "search.quality_timeout_ms")
            .expect("config get accepts valid complete overrides");
        run_config_show_command(&loaded, OutputFormat::Table)
            .expect("config show accepts valid complete overrides");
    }

    #[test]
    fn config_inspection_preserves_user_values_until_project_override() {
        let dir = tempdir().expect("tempdir");
        let user = dir.path().join("user.toml");
        let project = dir.path().join("project.toml");
        std::fs::write(
            &user,
            "[pressure]\nprofile = 'strict'\n[search]\nfast_only = false\nquality_timeout_ms = 250\nexplain = false\nrerank = false\n",
        )
        .expect("write user config");
        std::fs::write(
            &project,
            "[pressure]\nprofile = 'strict'\n[search]\nfast_only = true\n",
        )
        .expect("write project config");
        let env = HashMap::from([
            ("FSFS_SEARCH_EXPLAIN".to_owned(), "false".to_owned()),
            ("FSFS_RERANK".to_owned(), "false".to_owned()),
        ]);
        let cli = CliOverrides {
            rerank: Some(false),
            ..CliOverrides::default()
        };
        let loaded = load_from_layered_sources(Some(&project), Some(&user), &env, &cli, dir.path())
            .expect("winning project request makes final config valid");
        let final_values = flatten_config_values(&loaded.config).expect("project final config");
        assert_eq!(final_values["search.fast_only"], true);
        assert_eq!(loaded.field_source("search.fast_only"), "project");
        assert_eq!(final_values["search.quality_timeout_ms"], 250);
        assert_eq!(loaded.field_source("search.quality_timeout_ms"), "user");
        assert_eq!(final_values["pressure.profile"], "strict");
        assert_eq!(loaded.field_source("pressure.profile"), "project");
        assert_eq!(final_values["search.explain"], false);
        assert_eq!(loaded.field_source("search.explain"), "env");
        assert_eq!(final_values["search.rerank"], false);
        assert_eq!(loaded.field_source("search.rerank"), "cli");
    }

    #[test]
    fn config_inspection_attributes_profile_defaults_and_safety_clamps_to_policy() {
        let dir = tempdir().expect("tempdir");
        let env = HashMap::new();
        for cli in [
            CliOverrides {
                profile: Some(PressureProfile::Strict),
                ..CliOverrides::default()
            },
            CliOverrides {
                profile: Some(PressureProfile::Performance),
                fast_only: Some(false),
                hard_pause_requested: Some(true),
                ..CliOverrides::default()
            },
        ] {
            let loaded = load_from_sources(None, &env, &cli, dir.path())
                .expect("load profile-derived config");
            let final_values = flatten_config_values(&loaded.config).expect("project final config");
            assert_eq!(final_values["search.fast_only"], true);
            assert_eq!(loaded.field_source("search.fast_only"), "pressure_profile");
            assert_eq!(loaded.field_source("search.quality_timeout_ms"), "defaults");
        }
    }

    #[test]
    fn config_inspection_does_not_bypass_winning_strict_false_rejection() {
        let dir = tempdir().expect("tempdir");
        let path = dir.path().join("fsfs.toml");
        std::fs::write(
            &path,
            "[pressure]\nprofile = 'strict'\n[search]\nfast_only = false\n",
        )
        .expect("write config");
        let error = load_from_sources(
            Some(&path),
            &HashMap::<String, String>::new(),
            &CliOverrides::default(),
            dir.path(),
        )
        .expect_err("a winning forbidden request still rejects the command before inspection");
        assert!(matches!(
            error,
            SearchError::InvalidConfig { field, value, reason }
                if field == "search.fast_only" && value == "false" && reason.contains("strict")
        ));
    }

    #[test]
    fn config_set_creates_new_file_when_missing() {
        let dir = tempdir().expect("tempdir");
        let path = dir.path().join("fsfs.toml");
        let cli = CliInput {
            format: frankensearch_fsfs::OutputFormat::Json,
            ..CliInput::default()
        };

        run_config_set_command(&cli, Some(path.as_path()), None, None, "search.rrf_k", "75")
            .expect("config set");

        let contents = std::fs::read_to_string(&path).expect("read config");
        let parsed: Value = toml::from_str(&contents).expect("parse toml");
        assert_eq!(
            parsed
                .get("search")
                .and_then(|v| v.get("rrf_k"))
                .and_then(Value::as_integer),
            Some(75)
        );
    }

    #[test]
    fn config_set_keeps_existing_settings_and_can_run_twice() {
        let dir = tempdir().expect("tempdir");
        let path = dir.path().join("fsfs.toml");
        std::fs::write(
            &path,
            "[indexing]\nmodel_dir = \"/models\"\n\n[search]\nrrf_k = 60\n",
        )
        .expect("write existing config");
        let cli = CliInput {
            format: frankensearch_fsfs::OutputFormat::Json,
            ..CliInput::default()
        };

        run_config_set_command(
            &cli,
            Some(path.as_path()),
            None,
            None,
            "search.default_limit",
            "25",
        )
        .expect("config set on a file with table headers");
        run_config_set_command(&cli, Some(path.as_path()), None, None, "search.rrf_k", "50")
            .expect("config set on the file the first set wrote");

        let contents = std::fs::read_to_string(&path).expect("read config");
        let parsed: Value = toml::from_str(&contents).expect("parse toml");
        let search = |key: &str| {
            parsed
                .get("search")
                .and_then(|v| v.get(key))
                .and_then(Value::as_integer)
        };
        assert_eq!(search("default_limit"), Some(25));
        assert_eq!(search("rrf_k"), Some(50));
        assert_eq!(
            parsed
                .get("indexing")
                .and_then(|v| v.get("model_dir"))
                .and_then(Value::as_str),
            Some("/models"),
            "an untouched setting must survive: {contents}"
        );
    }

    #[test]
    fn config_set_accepts_whitespace_only_file() {
        let dir = tempdir().expect("tempdir");
        let path = dir.path().join("fsfs.toml");
        std::fs::write(&path, "  \n\t").expect("write whitespace file");
        let cli = CliInput {
            format: frankensearch_fsfs::OutputFormat::Json,
            ..CliInput::default()
        };

        run_config_set_command(
            &cli,
            Some(path.as_path()),
            None,
            None,
            "search.fast_only",
            "true",
        )
        .expect("config set");

        let contents = std::fs::read_to_string(&path).expect("read config");
        let parsed: Value = toml::from_str(&contents).expect("parse toml");
        assert_eq!(
            parsed
                .get("search")
                .and_then(|v| v.get("fast_only"))
                .and_then(Value::as_bool),
            Some(true)
        );
    }

    #[test]
    fn config_values_spell_an_unlimited_default_limit_as_zero() {
        let mut unlimited = frankensearch_fsfs::FsfsConfig::default();
        unlimited.search.default_limit = usize::MAX;
        let values = flatten_config_values(&unlimited).expect("flatten unlimited config");
        assert_eq!(values["search.default_limit"], serde_json::Value::from(0));

        let mut limited = frankensearch_fsfs::FsfsConfig::default();
        limited.search.default_limit = 25;
        let values = flatten_config_values(&limited).expect("flatten limited config");
        assert_eq!(values["search.default_limit"], serde_json::Value::from(25));
    }

    #[test]
    fn config_values_include_disabled_generation_digest_receipts() {
        let mut config = frankensearch_fsfs::FsfsConfig::default();
        for enabled in [false, true] {
            config.storage.generation_digest_receipts = enabled;
            let values = flatten_config_values(&config).unwrap();
            assert_eq!(
                values["storage.generation_digest_receipts"],
                serde_json::Value::Bool(enabled)
            );
        }
    }

    #[test]
    fn config_init_and_reset_emit_reloadable_defaults() {
        let dir = tempdir().expect("tempdir");
        let path = dir.path().join("fsfs.toml");
        let cli = CliInput {
            format: OutputFormat::Json,
            ..CliInput::default()
        };
        for reset in [false, true] {
            if reset {
                std::fs::write(&path, "[search]\ndefault_limit = 20\n").expect("existing config");
                run_config_reset_command(&cli, Some(&path), None, None).expect("reset config");
            } else {
                run_config_init_command(&cli, Some(&path), None, None).expect("init config");
            }
            let loaded = load_from_sources(
                Some(&path),
                &HashMap::new(),
                &CliOverrides::default(),
                dir.path(),
            )
            .expect("reload generated config");
            assert_eq!(loaded.config.search.default_limit, 10);
        }
    }

    #[test]
    fn config_init_rejects_directory_path() {
        let dir = tempdir().expect("tempdir");
        let path = dir.path().join("config-dir");
        std::fs::create_dir_all(&path).expect("mkdir config-dir");
        let cli = CliInput {
            format: frankensearch_fsfs::OutputFormat::Json,
            ..CliInput::default()
        };

        let err = run_config_init_command(&cli, Some(path.as_path()), None, None)
            .expect_err("init should reject directory path");
        assert!(
            matches!(
                err,
                SearchError::InvalidConfig {
                    ref field,
                    ..
                } if field == "config.init.path"
            ),
            "unexpected error: {err:?}"
        );
    }

    #[test]
    fn config_set_rejects_directory_path() {
        let dir = tempdir().expect("tempdir");
        let path = dir.path().join("config-dir");
        std::fs::create_dir_all(&path).expect("mkdir config-dir");
        let cli = CliInput {
            format: frankensearch_fsfs::OutputFormat::Json,
            ..CliInput::default()
        };

        let err = run_config_set_command(
            &cli,
            Some(path.as_path()),
            None,
            None,
            "search.fast_only",
            "true",
        )
        .expect_err("set should reject directory path");
        assert!(
            matches!(
                err,
                SearchError::InvalidConfig { ref field, .. } if field == "config.path"
            ),
            "unexpected error: {err:?}"
        );
    }

    #[test]
    fn config_reset_rejects_directory_path() {
        let dir = tempdir().expect("tempdir");
        let path = dir.path().join("config-dir");
        std::fs::create_dir_all(&path).expect("mkdir config-dir");
        let cli = CliInput {
            format: frankensearch_fsfs::OutputFormat::Json,
            ..CliInput::default()
        };

        let err = run_config_reset_command(&cli, Some(path.as_path()), None, None)
            .expect_err("reset should reject directory path");
        assert!(
            matches!(
                err,
                SearchError::InvalidConfig { ref field, .. } if field == "config.path"
            ),
            "unexpected error: {err:?}"
        );
    }

    #[test]
    fn allow_missing_explicit_config_for_mutating_actions() {
        assert!(allow_missing_explicit_config(
            CliCommand::Config,
            Some(&ConfigAction::Init)
        ));
        assert!(allow_missing_explicit_config(
            CliCommand::Config,
            Some(&ConfigAction::Reset)
        ));
        assert!(allow_missing_explicit_config(
            CliCommand::Config,
            Some(&ConfigAction::Set {
                key: "search.rrf_k".to_owned(),
                value: "75".to_owned(),
            })
        ));
    }

    #[test]
    fn allow_missing_explicit_config_rejects_read_actions() {
        assert!(!allow_missing_explicit_config(CliCommand::Config, None));
        assert!(!allow_missing_explicit_config(
            CliCommand::Config,
            Some(&ConfigAction::Show)
        ));
        assert!(!allow_missing_explicit_config(
            CliCommand::Config,
            Some(&ConfigAction::Get {
                key: "search.rrf_k".to_owned(),
            })
        ));
        assert!(!allow_missing_explicit_config(
            CliCommand::Config,
            Some(&ConfigAction::Validate)
        ));
        assert!(!allow_missing_explicit_config(
            CliCommand::Search,
            Some(&ConfigAction::Init)
        ));
    }
}
