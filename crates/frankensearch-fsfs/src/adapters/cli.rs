use std::path::PathBuf;
use std::str::FromStr;

use frankensearch::native_ann::NativeSourceWindow;
use frankensearch_core::{SearchError, SearchResult};

use crate::config::{CliOverrides, PressureProfile, TuiTheme, UpgradeReusePolicy};

/// Shared document bound for retained source export pages and input batches.
pub(crate) const MAX_EXPORT_PAGE_DOCUMENTS: usize = 100_000;

/// Maximum new quality vectors in one native authority completion publication.
pub(crate) const MAX_QUALITY_COMPLETION_DOCUMENTS: usize = 100_000;

// ─── Exit Codes ──────────────────────────────────────────────────────────────

/// Standardized exit codes for the fsfs CLI.
pub mod exit_code {
    /// Success.
    pub const OK: i32 = 0;
    /// Runtime error (search, index, config error).
    pub const RUNTIME_ERROR: i32 = 1;
    /// Usage error (invalid args, unknown command).
    pub const USAGE_ERROR: i32 = 2;
    /// Required model unavailable (no models cached and download blocked/failed).
    ///
    /// Uses sysexits.h `EX_CONFIG` (78) to indicate a configuration/resource issue
    /// that the user can resolve by downloading models or setting `FRANKENSEARCH_MODEL_DIR`.
    pub const MODEL_UNAVAILABLE: i32 = 78;
    /// Interrupted by signal (SIGINT).
    pub const INTERRUPTED: i32 = 130;
}

// ─── Output Format ───────────────────────────────────────────────────────────

/// Output format for CLI results.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OutputFormat {
    /// Human-readable table (default for TTY).
    #[default]
    Table,
    /// Machine-readable JSON.
    Json,
    /// CSV for spreadsheet/pipeline use.
    Csv,
    /// Newline-delimited JSON (streaming).
    Jsonl,
    /// TOON (Token-Oriented Object Notation) machine output.
    Toon,
}

impl FromStr for OutputFormat {
    type Err = ();

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "table" => Ok(Self::Table),
            "json" => Ok(Self::Json),
            "csv" => Ok(Self::Csv),
            "jsonl" => Ok(Self::Jsonl),
            "toon" => Ok(Self::Toon),
            _ => Err(()),
        }
    }
}

impl std::fmt::Display for OutputFormat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Table => write!(f, "table"),
            Self::Json => write!(f, "json"),
            Self::Csv => write!(f, "csv"),
            Self::Jsonl => write!(f, "jsonl"),
            Self::Toon => write!(f, "toon"),
        }
    }
}

/// Supported shell targets for completion script generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompletionShell {
    Bash,
    Zsh,
    Fish,
    PowerShell,
}

impl FromStr for CompletionShell {
    type Err = ();

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "bash" => Ok(Self::Bash),
            "zsh" => Ok(Self::Zsh),
            "fish" => Ok(Self::Fish),
            "powershell" | "pwsh" => Ok(Self::PowerShell),
            _ => Err(()),
        }
    }
}

impl std::fmt::Display for CompletionShell {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Bash => write!(f, "bash"),
            Self::Zsh => write!(f, "zsh"),
            Self::Fish => write!(f, "fish"),
            Self::PowerShell => write!(f, "powershell"),
        }
    }
}

// ─── CLI Command ─────────────────────────────────────────────────────────────

/// Top-level fsfs command entrypoints.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CliCommand {
    /// Progressive search with Phase 0 → Phase 1 rendering.
    Search,
    /// Index/re-index corpus.
    Index,
    /// Watch mode alias (`index --watch`).
    Watch,
    /// Show index health and status.
    #[default]
    Status,
    /// Force pending lexical writes into a durable published generation.
    Flush,
    /// Show score decomposition for a document+query pair.
    Explain,
    /// Manage configuration (get/set/list/reset).
    Config,
    /// Download embedding models.
    Download,
    /// Run self-diagnostics.
    Doctor,
    /// Reconcile one saved native-authority publication attempt without republishing.
    Recover,
    /// Rebuild derived images and publish a new immutable native authority.
    Repair,
    /// Publish an authenticated retained native generation as a new authority.
    Rollback,
    /// Self-update the fsfs binary.
    Update,
    /// Generate shell completion scripts.
    Completions,
    /// Remove local fsfs installation artifacts.
    Uninstall,
    /// Show command usage and examples.
    Help,
    /// Launch the deluxe TUI interface.
    Tui,
    /// Show the fsfs package version.
    Version,
    /// Run long-lived query server mode over stdin/stdout.
    Serve,
    /// Append vectors to WAL without full rebuild.
    AppendBatch,
    /// Soft-delete documents with tombstone markers.
    Delete,
    /// Export the complete source selected by a native authority receipt.
    Export,
    /// Fetch a document window from a native authority receipt.
    Fetch,
    /// Merge WAL into main FSVI file.
    Compact,
    /// Start daemon that polls WAL and hot-reloads index.
    Daemon,
}

impl CliCommand {
    /// All valid command names for help text.
    pub const ALL_NAMES: &'static [&'static str] = &[
        "search",
        "serve",
        "index",
        "watch",
        "status",
        "flush",
        "explain",
        "config",
        "download-models",
        "doctor",
        "recover",
        "repair",
        "rollback",
        "update",
        "completions",
        "uninstall",
        "help",
        "tui",
        "version",
        "append-batch",
        "delete",
        "export",
        "fetch",
        "compact",
        "daemon",
    ];
}

/// Whether the command token was explicitly provided or defaulted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CommandSource {
    /// No command token provided; parser used the default command.
    #[default]
    ImplicitDefault,
    /// User explicitly provided a command token.
    Explicit,
}

/// Parsed CLI input including command and high-priority overrides.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct CliInput {
    /// The selected command.
    pub command: CliCommand,
    /// Whether the command token was explicitly provided by the user.
    pub command_source: CommandSource,
    /// Configuration overrides from flags.
    pub overrides: CliOverrides,
    /// Output format (default: table).
    pub format: OutputFormat,
    /// Whether output format was explicitly set by `--format`/`-f`.
    pub format_explicit: bool,
    /// Search query text (for search command).
    pub query: Option<String>,
    /// Search, build, or diagnose the independently admitted quality vector tier.
    pub quality_only: bool,
    /// Explicit trusted native fixed-authority receipt for reads, mutation or recovery.
    pub authority_receipt: Option<PathBuf>,
    /// Compare the selected native generation with locally installed producers in doctor.
    pub authority_check_models: bool,
    /// Optional digest from a doctor preview binding the authority and replacement identities.
    pub authority_migration_sha256: Option<String>,
    /// Independently trusted current receipt when searching an authenticated ancestor.
    pub authority_current_receipt: Option<PathBuf>,
    /// Exclusive document ID cursor for a retained source export page.
    pub authority_export_after_id: Option<String>,
    /// One exact retained source window for `fetch`.
    pub authority_fetch: Option<NativeSourceWindow>,
    /// Trusted retained target receipt for a native authority rollback.
    pub authority_target_receipt: Option<PathBuf>,
    /// Native receipt query mode: lexical, fast, quality, full, or partial.
    pub authority_mode: Option<String>,
    /// Maximum authenticated component bytes admitted for a native operation.
    pub authority_max_image_bytes: Option<usize>,
    /// Maximum retained source bytes hydrated for a native result page, doctor check or mutation.
    pub authority_max_source_bytes: Option<usize>,
    /// New durable selection/recovery receipt for an authority mutation.
    pub authority_output_receipt: Option<PathBuf>,
    /// New private work directory for constructing an authority mutation successor.
    pub authority_work_dir: Option<PathBuf>,
    /// Nondecreasing source checkpoint upper bound for an authority append or deletion.
    pub authority_source_high: Option<u64>,
    /// Treat authority append input as the complete source inventory, deleting omitted IDs.
    pub authority_replace_source: bool,
    /// Interpret each authority append record as an explicit upsert or deletion.
    pub authority_mutations: bool,
    /// Explicitly permit a source mutation to change partial-quality tier topology.
    pub authority_allow_coverage_transition: bool,
    /// Explicitly permit rollback from intact current controls with damaged component images.
    pub authority_allow_damaged_current: bool,
    /// Reembed authenticated retained source with matching installed producers during repair.
    pub authority_repair_from_source: bool,
    /// Explicit retrieval policy for the primary tier of a native repair.
    pub authority_repair_retrieval: Option<String>,
    /// Independent repaired quality retrieval policy; absent inherits the primary policy.
    pub authority_repair_quality_retrieval: Option<String>,
    /// Explicit deterministic graph seed for primary HNSW repair.
    pub authority_repair_hnsw_seed: Option<u64>,
    /// Optional independent quality HNSW seed; absent inherits the primary seed.
    pub authority_repair_quality_hnsw_seed: Option<u64>,
    /// Explicitly rebuild a complete store from these sources before searching.
    /// Models must already be available unless acquisition is explicitly requested.
    pub recover_source: Option<PathBuf>,
    /// Explicit consent to acquire required models before source recovery.
    /// Only valid for search with `recover_source`; offline policy still applies.
    pub acquire_models: bool,
    /// Optional target path for index/watch.
    pub target_path: Option<PathBuf>,
    /// Optional explicit index directory override for index/status commands.
    pub index_dir: Option<PathBuf>,
    /// Measure the current complete generation and configured model cache.
    pub footprint: bool,
    /// Select the most recent distinct predecessor from this store's activation history.
    pub previous_generation: bool,
    /// Explicit retained generation from a trusted complete-store publication receipt.
    pub generation_id: Option<String>,
    /// Inventory digest paired with `generation_id` in the same trusted receipt.
    pub generation_manifest_sha256: Option<String>,
    /// Explain result identifier.
    pub result_id: Option<String>,
    /// Filter expression (for search command).
    pub filter: Option<String>,
    /// Apply pre-scoring visibility isolation before BM25 statistics, candidate
    /// generation, reranking, and cache lookup (for search command).
    pub visibility_scope: bool,
    /// Route search requests through a long-lived daemon transport.
    pub daemon: bool,
    /// Optional daemon socket override (search/serve commands).
    pub daemon_socket: Option<PathBuf>,
    /// `serve --idle-timeout-ms <ms>`: a socket daemon exits on its own after
    /// this long without a client. `0` keeps it alive until `quit`/SIGTERM;
    /// `None` uses the runtime default.
    pub daemon_idle_timeout_ms: Option<u64>,
    /// Whether `--stream` was requested.
    pub stream: bool,
    /// Whether `--watch` was requested (for index command).
    pub watch: bool,
    /// Whether `--full` was requested (for index command).
    pub full_reindex: bool,
    /// Report aggregate privacy decisions before any index or model is opened.
    pub privacy_preflight: bool,
    /// Complete durable quality work from one selected retained generation.
    pub complete_quality: bool,
    /// Add a fast tier to one selected native quality-only authority.
    pub complete_fast: bool,
    /// Explicitly replace changed producers using a native authority's retained inputs.
    pub migrate_model: bool,
    /// Bound new quality inference before publishing a native authority successor.
    pub authority_max_new_quality_documents: Option<usize>,
    /// Target model name (for download command).
    pub model_name: Option<String>,
    /// Whether `--list` was requested (for download command).
    pub download_list: bool,
    /// Whether `--verify` was requested (for download command).
    pub download_verify: bool,
    /// Open one exact registered embedding model with this binary's loader.
    pub download_verify_loader: bool,
    /// Optional output/cache root override (for download command).
    pub download_output_dir: Option<PathBuf>,
    /// Config subcommand (get/set/list/reset).
    pub config_action: Option<ConfigAction>,
    /// Shell target for completions command.
    pub completion_shell: Option<CompletionShell>,
    /// Whether update should only check for availability.
    pub update_check_only: bool,
    /// Whether update should rollback to a previous version.
    pub update_rollback: bool,
    /// Specific version to rollback to (e.g. "v0.1.0").
    pub update_rollback_version: Option<String>,
    /// Whether uninstall should purge cache/config artifacts.
    pub uninstall_purge: bool,
    /// Whether uninstall execution is explicitly confirmed.
    pub uninstall_yes: bool,
    /// Whether uninstall should only print planned removals.
    pub uninstall_dry_run: bool,
    /// Verbose diagnostics requested.
    pub verbose: bool,
    /// Quiet output requested.
    pub quiet: bool,
    /// Disable ANSI colors in terminal output.
    pub no_color: bool,
    /// Whether `--expand` was requested (LLM query expansion for search).
    pub expand: bool,
    /// Whether `--compact` was requested: the token-lean agent envelope
    /// (`agent_ergonomics::compactify`) instead of the full search payload.
    pub compact: bool,
    /// Input file path for append-batch (reads JSONL from file instead of stdin).
    pub input_file: Option<PathBuf>,
    /// Doc IDs to delete (for delete command).
    pub delete_ids: Vec<String>,
    /// Whether `--prefix` was requested (prefix match for delete).
    pub delete_prefix: bool,
    /// Daemon poll interval in milliseconds.
    pub daemon_poll_ms: Option<u64>,
    /// Whether `daemon --stop` was requested: signal the compaction daemon
    /// recorded under the index root instead of starting one.
    pub daemon_stop: bool,
}

#[derive(Clone, Copy)]
pub(crate) enum RetainedSelection<'a> {
    Current,
    Previous,
    Receipt { id: &'a str, digest: &'a str },
}

impl CliInput {
    pub(crate) const fn retained_selection_requested(&self) -> bool {
        self.previous_generation
            || self.generation_id.is_some()
            || self.generation_manifest_sha256.is_some()
    }

    pub(crate) fn retained_selection(&self) -> SearchResult<RetainedSelection<'_>> {
        self.validate_retained_selection()?;
        if self.previous_generation {
            return Ok(RetainedSelection::Previous);
        }
        Ok(
            match (&self.generation_id, &self.generation_manifest_sha256) {
                (Some(id), Some(digest)) => RetainedSelection::Receipt { id, digest },
                _ => RetainedSelection::Current,
            },
        )
    }

    /// Mutations and explicit model checks of an existing native authority admit installed producers
    /// only. Ordinary source indexing retains first-run provisioning.
    pub(crate) fn installed_authority_models_only(&self) -> bool {
        (self.command == CliCommand::Repair && self.authority_repair_from_source)
            || (self.authority_receipt.is_some()
                && (matches!(self.command, CliCommand::Index | CliCommand::AppendBatch)
                    || (self.command == CliCommand::Doctor && self.authority_check_models)))
    }

    pub(crate) fn authority_selection_requested(&self) -> bool {
        matches!(
            self.command,
            CliCommand::Recover
                | CliCommand::Repair
                | CliCommand::Rollback
                | CliCommand::Export
                | CliCommand::Fetch
        ) || self.authority_receipt.is_some()
            || self.authority_check_models
            || self.authority_migration_sha256.is_some()
            || self.complete_fast
            || self.migrate_model
            || self.authority_current_receipt.is_some()
            || self.authority_export_after_id.is_some()
            || self.authority_fetch.is_some()
            || self.authority_target_receipt.is_some()
            || self.authority_mode.is_some()
            || self.authority_max_image_bytes.is_some()
            || self.authority_max_source_bytes.is_some()
            || self.authority_output_receipt.is_some()
            || self.authority_work_dir.is_some()
            || self.authority_max_new_quality_documents.is_some()
            || self.authority_source_high.is_some()
            || self.authority_replace_source
            || self.authority_mutations
            || self.authority_allow_coverage_transition
            || self.authority_allow_damaged_current
            || self.authority_repair_options_requested()
    }

    pub(crate) fn validate_authority_selection(&self) -> SearchResult<()> {
        self.validate_authority_repair_options()?;
        if !self.authority_selection_requested() {
            return Ok(());
        }
        let quality_completion = self.command == CliCommand::Index && self.complete_quality;
        let repair_quality_completion = self.command == CliCommand::Repair
            && self.authority_repair_from_source
            && self.complete_quality;
        let fast_completion = self.command == CliCommand::Index && self.complete_fast;
        let model_migration = self.command == CliCommand::Index && self.migrate_model;
        let retained_build = quality_completion || fast_completion || model_migration;
        let build_options_requested =
            self.authority_work_dir.is_some() || self.authority_source_high.is_some();
        let rollback_options_requested =
            self.authority_target_receipt.is_some() || self.authority_allow_damaged_current;
        let search_options_requested = self.authority_mode.is_some()
            || self.query.is_some()
            || self.result_id.is_some()
            || self.filter.is_some()
            || self.visibility_scope
            || self.stream
            || (self.command != CliCommand::Export && self.overrides.limit.is_some())
            || self.overrides.explain.is_some()
            || self.overrides.quality_timeout_ms.is_some()
            || self.overrides.rerank.is_some()
            || self.overrides.rerank_timeout_ms.is_some()
            || self.overrides.ranking_priors.is_some()
            || (self.overrides.fast_only.is_some()
                && !((retained_build || repair_quality_completion || self.authority_check_models)
                    && self.overrides.fast_only == Some(false)));
        let reason = if self.authority_check_models
            && (self.command != CliCommand::Doctor
                || self.authority_current_receipt.is_some()
                || self.overrides.offline == Some(false))
        {
            Some(
                "--authority-check-models requires doctor with a current --authority-receipt and installed models only. Omit --authority-current-receipt and --online",
            )
        } else if self
            .authority_migration_sha256
            .as_deref()
            .is_some_and(|digest| {
                !model_migration
                    || digest.len() != 64
                    || !digest
                        .bytes()
                        .all(|byte| byte.is_ascii_digit() || matches!(byte, b'a'..=b'f'))
            })
        {
            Some(
                "--authority-migration-sha256 requires index --migrate-model and the lowercase SHA-256 from doctor --authority-check-models",
            )
        } else if self.migrate_model
            && (!model_migration || self.complete_quality || self.complete_fast)
        {
            Some(
                "--migrate-model requires index with a native receipt and cannot be combined with tier completion",
            )
        } else if self.complete_quality && self.complete_fast {
            Some("--complete-quality and --complete-fast are mutually exclusive")
        } else if self.authority_receipt.is_none() {
            Some("authority options require --authority-receipt PATH")
        } else if self.authority_max_new_quality_documents.is_some() && !quality_completion {
            Some(
                "--max-new-quality-documents requires index --complete-quality with --authority-receipt PATH",
            )
        } else if !retained_build
            && !matches!(
                self.command,
                CliCommand::Search
                    | CliCommand::Status
                    | CliCommand::Doctor
                    | CliCommand::Delete
                    | CliCommand::AppendBatch
                    | CliCommand::Recover
                    | CliCommand::Repair
                    | CliCommand::Rollback
                    | CliCommand::Export
                    | CliCommand::Fetch
            )
        {
            Some(
                "--authority-receipt supports search, status, doctor, append-batch, delete, export, fetch, recover, repair, rollback and index with --complete-quality, --complete-fast or --migrate-model; source indexing, explain, watch, serve and daemon commands are not supported",
            )
        } else if retained_build
            && (self.authority_work_dir.is_none() || self.authority_output_receipt.is_none())
        {
            Some(
                "retained indexing requires --authority-work-dir PATH and --authority-output-receipt PATH",
            )
        } else if retained_build && self.authority_source_high.is_some() {
            Some("retained indexing preserves the source checkpoint; omit --authority-source-high")
        } else if retained_build && self.authority_current_receipt.is_some() {
            Some(
                "retained indexing requires the current receipt directly; retained history cannot authorize a successor",
            )
        } else if retained_build && search_options_requested {
            Some("retained indexing cannot accept query, ranking, filtering or streaming options")
        } else if retained_build && self.overrides.offline == Some(false) {
            Some(
                "retained indexing uses locally installed producers; omit --online and install models separately",
            )
        } else if self.command == CliCommand::Fetch && self.authority_fetch.is_none() {
            Some("authority fetch requires --doc-id ID")
        } else if self.command != CliCommand::Fetch && self.authority_fetch.is_some() {
            Some("authority document windows require fetch")
        } else if self.command == CliCommand::Fetch && search_options_requested {
            Some(
                "authority fetch accepts one exact ID without search, ranking, filtering or streaming options",
            )
        } else if self.command == CliCommand::Fetch
            && self.format_explicit
            && !matches!(self.format, OutputFormat::Json | OutputFormat::Jsonl)
        {
            Some("authority fetch supports --format json or --format jsonl")
        } else if self.command != CliCommand::Export && self.authority_export_after_id.is_some() {
            Some("--after-id requires authority export")
        } else if self.authority_export_after_id.as_ref().is_some_and(|id| {
            id.trim().is_empty() || id.contains('\0') || id.len() > usize::from(u16::MAX)
        }) {
            Some("--after-id expects a nonblank document ID of at most 65535 bytes without NUL")
        } else if self.command == CliCommand::Export
            && self
                .overrides
                .limit
                .is_some_and(|limit| !(1..=MAX_EXPORT_PAGE_DOCUMENTS).contains(&limit))
        {
            Some("authority export --limit must be between 1 and 100000")
        } else if self.command == CliCommand::Export && search_options_requested {
            Some(
                "authority export reads retained source; query, ranking, filtering and streaming options are not applicable",
            )
        } else if self.command == CliCommand::Export
            && self.format_explicit
            && self.format != OutputFormat::Jsonl
        {
            Some("authority export writes JSONL; use --format jsonl or omit --format")
        } else if self.command != CliCommand::AppendBatch && self.authority_replace_source {
            Some("--authority-replace-source requires authority append-batch")
        } else if self.command != CliCommand::AppendBatch && self.authority_mutations {
            Some("--authority-mutations requires authority append-batch")
        } else if self.authority_mutations && self.authority_replace_source {
            Some("select either --authority-mutations or --authority-replace-source")
        } else if self.command != CliCommand::Rollback && rollback_options_requested {
            Some("authority target receipt and damaged-current consent require rollback")
        } else if self.command == CliCommand::Rollback
            && (self.authority_target_receipt.is_none() || self.authority_output_receipt.is_none())
        {
            Some(
                "authority rollback requires --authority-target-receipt PATH and --authority-output-receipt PATH",
            )
        } else if self.command == CliCommand::Rollback && self.authority_current_receipt.is_some() {
            Some(
                "authority rollback takes its current receipt from --authority-receipt; omit --authority-current-receipt",
            )
        } else if self.command == CliCommand::Rollback && self.authority_max_source_bytes.is_some()
        {
            Some(
                "authority rollback reuses authenticated component images without source hydration; omit --authority-max-source-bytes",
            )
        } else if self.command == CliCommand::Rollback && search_options_requested {
            Some(
                "authority rollback selects one authenticated retained generation; query, ranking, filtering and streaming options are not applicable",
            )
        } else if self.command == CliCommand::Recover && self.authority_current_receipt.is_some() {
            Some(
                "authority recover reconciles the saved attempt in --authority-receipt; --authority-current-receipt cannot replace its original expected authority",
            )
        } else if self.command == CliCommand::Recover && self.authority_max_source_bytes.is_some() {
            Some(
                "authority recover admits component images without source hydration; omit --authority-max-source-bytes",
            )
        } else if self.command == CliCommand::Recover && search_options_requested {
            Some(
                "authority recover reconciles one saved publication attempt; query, ranking, filtering and streaming options are not applicable",
            )
        } else if self.command == CliCommand::Repair
            && (self.authority_work_dir.is_none() || self.authority_output_receipt.is_none())
        {
            Some(
                "authority repair requires --authority-work-dir PATH and --authority-output-receipt PATH",
            )
        } else if self.command == CliCommand::Repair && self.authority_current_receipt.is_some() {
            Some(
                "authority repair requires the current receipt directly; retained history cannot authorize repair",
            )
        } else if self.command == CliCommand::Repair && self.authority_source_high.is_some() {
            Some("authority repair preserves the source checkpoint; omit --authority-source-high")
        } else if self.command == CliCommand::Repair
            && !self.authority_repair_from_source
            && self.authority_max_source_bytes.is_some()
        {
            Some("--authority-max-source-bytes requires --repair-from-source for native repair")
        } else if self.command == CliCommand::Repair && search_options_requested {
            Some(
                "authority repair rebuilds retained artifacts; query, ranking, filtering and streaming options are not applicable",
            )
        } else if self.command == CliCommand::Repair && self.overrides.offline == Some(false) {
            Some("authority repair is local; omit --online")
        } else if !matches!(
            self.command,
            CliCommand::Delete
                | CliCommand::AppendBatch
                | CliCommand::Rollback
                | CliCommand::Repair
        ) && !retained_build
            && self.authority_output_receipt.is_some()
        {
            Some(
                "--authority-output-receipt requires an authority append-batch, delete, rollback, repair or retained index operation",
            )
        } else if !matches!(
            self.command,
            CliCommand::Delete | CliCommand::AppendBatch | CliCommand::Repair
        ) && !retained_build
            && build_options_requested
        {
            Some(
                "authority work directory options require append-batch, delete, repair or retained indexing; source checkpoint options require append-batch or delete",
            )
        } else if self.authority_allow_coverage_transition
            && !(self.command == CliCommand::Delete
                || (self.command == CliCommand::AppendBatch
                    && (self.authority_replace_source || self.authority_mutations)))
        {
            Some(
                "--authority-allow-coverage-transition requires delete or append-batch with --authority-replace-source or --authority-mutations",
            )
        } else if self.command == CliCommand::AppendBatch
            && (self.authority_output_receipt.is_none()
                || self.authority_work_dir.is_none()
                || self.authority_source_high.is_none())
        {
            Some(
                "authority append-batch requires --authority-output-receipt PATH, --authority-work-dir PATH and --authority-source-high N",
            )
        } else if self.command == CliCommand::AppendBatch
            && self.authority_current_receipt.is_some()
        {
            Some(
                "authority append-batch requires the current receipt directly; --authority-current-receipt cannot authorize mutation of retained history",
            )
        } else if self.command == CliCommand::AppendBatch && search_options_requested {
            Some(
                "authority append-batch reads explicit document bodies; query, ranking, filtering and streaming options are not applicable",
            )
        } else if self.command == CliCommand::AppendBatch && self.overrides.offline == Some(false) {
            Some(
                "authority append-batch uses locally installed matching producers; omit --online and install models separately",
            )
        } else if self.command == CliCommand::AppendBatch
            && self
                .input_file
                .as_deref()
                .and_then(|path| path.to_str())
                .is_some_and(|value| is_known_cli_flag(value) || value.starts_with("--authority-"))
        {
            Some("--file requires a nonempty input path; an option cannot replace its value")
        } else if self.command == CliCommand::Delete
            && (self.authority_output_receipt.is_none()
                || self.authority_work_dir.is_none()
                || self.authority_source_high.is_none())
        {
            Some(
                "authority delete requires --authority-output-receipt PATH, --authority-work-dir PATH and --authority-source-high N",
            )
        } else if self.command == CliCommand::Delete && self.authority_current_receipt.is_some() {
            Some(
                "authority delete requires the current receipt directly; --authority-current-receipt cannot authorize mutation of retained history",
            )
        } else if self.command == CliCommand::Delete && search_options_requested {
            Some(
                "authority delete selects literal document IDs; query, ranking, filtering and streaming options are not applicable",
            )
        } else if matches!(self.command, CliCommand::Status | CliCommand::Doctor)
            && search_options_requested
        {
            Some(
                "authority status and doctor inspect the whole retained generation; search, ranking, filtering and streaming options are not applicable",
            )
        } else if self.command == CliCommand::Status && self.authority_max_source_bytes.is_some() {
            Some(
                "--authority-max-source-bytes applies to search hydration, doctor source validation and mutation; status only admits component images",
            )
        } else if [
            &self.authority_receipt,
            &self.authority_current_receipt,
            &self.authority_target_receipt,
            &self.authority_output_receipt,
            &self.authority_work_dir,
            &self.input_file,
        ]
        .into_iter()
        .flatten()
        .any(|path| path.as_os_str().is_empty())
        {
            Some("authority receipt, work directory and input paths must be nonempty")
        } else if self.authority_mode.as_deref().is_some_and(|mode| {
            !matches!(
                mode,
                "lexical" | "source-only" | "fast" | "quality" | "full" | "partial"
            )
        }) {
            Some("--authority-mode expects lexical|source-only|fast|quality|full|partial")
        } else if self.authority_mode.as_deref() == Some("source-only")
            && self.authority_current_receipt.is_some()
        {
            Some("source-only keyword search requires the current authority receipt")
        } else if self.visibility_scope && self.authority_mode.as_deref() == Some("source-only") {
            Some(
                "--visibility-scope requires a complete native snapshot; source-only keyword mode cannot construct a visibility scope",
            )
        } else if self.authority_max_image_bytes == Some(0)
            || self.authority_max_source_bytes == Some(0)
        {
            Some("authority image and source byte budgets must be positive")
        } else if self.index_dir.is_some() || self.retained_selection_requested() {
            Some(
                "the trusted authority receipt selects its current root; omit --index-dir, --previous, --generation and --manifest-sha256",
            )
        } else if self.recover_source.is_some() || self.acquire_models {
            Some(
                "authority receipt operations cannot recover sources or acquire models; install the selected models separately",
            )
        } else if self.quality_only || self.overrides.fast_only == Some(true) {
            Some(
                "use --authority-mode to select a native tier instead of --quality-only or --fast-only",
            )
        } else if self.daemon
            || self.daemon_socket.is_some()
            || self.daemon_idle_timeout_ms.is_some()
            || self.daemon_poll_ms.is_some()
            || self.daemon_stop
        {
            Some("authority receipt operations run locally and cannot use daemon options")
        } else if self.stream && !matches!(self.format, OutputFormat::Jsonl | OutputFormat::Toon) {
            Some("authority streaming requires --format jsonl or --format toon")
        } else if self.expand || self.compact {
            Some("authority receipt operations do not support --expand or --compact")
        } else if self.model_name.is_some()
            || self.download_list
            || self.download_verify
            || self.download_verify_loader
            || self.download_output_dir.is_some()
            || self.config_action.is_some()
            || self.completion_shell.is_some()
            || self.update_check_only
            || self.update_rollback
            || self.update_rollback_version.is_some()
            || self.uninstall_purge
            || self.uninstall_yes
            || self.uninstall_dry_run
        {
            Some(
                "authority receipt operations cannot accept model download, configuration edit, update, or uninstall options",
            )
        } else if self.watch
            || self.full_reindex
            || (self.complete_quality && !quality_completion && !repair_quality_completion)
            || (self.complete_fast && !fast_completion)
            || self.target_path.is_some()
            || (self.command != CliCommand::AppendBatch && self.input_file.is_some())
            || (self.command != CliCommand::Delete
                && (!self.delete_ids.is_empty() || self.delete_prefix))
            || self.overrides.roots.is_some()
            || self.overrides.exclude_patterns.is_some()
            || self.overrides.upgrade_reuse.is_some()
            || (self.overrides.allow_background_indexing.is_some()
                && !(retained_build && self.overrides.allow_background_indexing == Some(false)))
        {
            Some(
                "authority receipt operations cannot accept source indexing or unrelated mutation options",
            )
        } else {
            None
        };
        if let Some(reason) = reason {
            return Err(SearchError::InvalidConfig {
                field: "cli.authority_receipt".into(),
                value: self.authority_mode.clone().unwrap_or_default(),
                reason: reason.into(),
            });
        }
        Ok(())
    }

    const fn authority_repair_options_requested(&self) -> bool {
        self.authority_repair_from_source
            || self.authority_repair_retrieval.is_some()
            || self.authority_repair_quality_retrieval.is_some()
            || self.authority_repair_hnsw_seed.is_some()
            || self.authority_repair_quality_hnsw_seed.is_some()
    }

    fn validate_authority_repair_options(&self) -> SearchResult<()> {
        let primary = self.authority_repair_retrieval.as_deref();
        let quality = self
            .authority_repair_quality_retrieval
            .as_deref()
            .or(primary);
        let reason = if self.command != CliCommand::Repair {
            self.authority_repair_options_requested()
                .then_some("repair source, retrieval and seed options require the repair command")
        } else if self.complete_quality && !self.authority_repair_from_source {
            Some("quality-completing repair requires explicit --repair-from-source")
        } else if !matches!(primary, Some("exact" | "hnsw")) {
            Some("repair requires explicit --repair-retrieval exact|hnsw")
        } else if !matches!(quality, Some("exact" | "hnsw")) {
            Some("--repair-quality-retrieval expects exact|hnsw")
        } else if primary == Some("hnsw") && self.authority_repair_hnsw_seed.is_none() {
            Some("primary HNSW repair requires --repair-hnsw-seed N")
        } else if primary == Some("exact") && self.authority_repair_hnsw_seed.is_some() {
            Some("--repair-hnsw-seed requires primary HNSW retrieval")
        } else if quality == Some("exact") && self.authority_repair_quality_hnsw_seed.is_some() {
            Some("--repair-quality-hnsw-seed requires quality HNSW retrieval")
        } else if quality == Some("hnsw")
            && self.authority_repair_quality_hnsw_seed.is_none()
            && self.authority_repair_hnsw_seed.is_none()
        {
            Some("quality HNSW repair with an exact primary requires --repair-quality-hnsw-seed N")
        } else {
            None
        };
        if let Some(reason) = reason {
            return Err(SearchError::InvalidConfig {
                field: "cli.authority_repair".into(),
                value: primary.unwrap_or_default().into(),
                reason: reason.into(),
            });
        }
        Ok(())
    }

    pub(crate) fn validate_footprint(&self) -> SearchResult<()> {
        if self.footprint
            && (self.command != CliCommand::Status
                || self.authority_selection_requested()
                || self.retained_selection_requested()
                || self
                    .index_dir
                    .as_deref()
                    .is_none_or(|p| p.as_os_str().is_empty()))
        {
            return Err(SearchError::InvalidConfig {
                field: "cli.status.footprint".into(),
                value: "--footprint".into(),
                reason: "use status --footprint --index-dir STORE for the current generation"
                    .into(),
            });
        }
        Ok(())
    }

    pub(crate) fn validate_privacy_preflight(&self) -> SearchResult<()> {
        if self.privacy_preflight
            && (self.command != CliCommand::Index
                || self.watch
                || self.overrides.allow_background_indexing == Some(true)
                || self.full_reindex
                || self.complete_quality
                || self.complete_fast
                || self.migrate_model
                || self.authority_selection_requested()
                || self.retained_selection_requested()
                || self.recover_source.is_some()
                || self.acquire_models
                || self.daemon)
        {
            return Err(SearchError::InvalidConfig {
                field: "cli.privacy_preflight".into(),
                value: "--privacy-preflight".into(),
                reason: "use index --privacy-preflight without watch, rebuild, recovery or generation selection".into(),
            });
        }
        Ok(())
    }

    pub(crate) fn validate_quality_only(&self) -> SearchResult<()> {
        if !self.quality_only {
            return Ok(());
        }
        let reason = if !matches!(
            self.command,
            CliCommand::Search
                | CliCommand::Index
                | CliCommand::Watch
                | CliCommand::Doctor
                | CliCommand::Tui
        ) {
            Some("--quality-only is only valid for search, index, watch, doctor and tui commands")
        } else if self.overrides.fast_only == Some(true) {
            Some("quality-only and fast-only are mutually exclusive")
        } else if self.command == CliCommand::Index && (self.complete_quality || self.complete_fast)
        {
            Some(
                "--quality-only builds a standalone quality generation; omit tier completion flags",
            )
        } else {
            None
        };
        if let Some(reason) = reason {
            return Err(SearchError::InvalidConfig {
                field: "cli.quality_only".into(),
                value: "--quality-only".into(),
                reason: reason.into(),
            });
        }
        Ok(())
    }

    pub(crate) fn validate_retained_selection(&self) -> SearchResult<()> {
        if !self.retained_selection_requested() {
            return Ok(());
        }
        let reason = if !matches!(self.command, CliCommand::Search | CliCommand::Explain) {
            Some("complete generation selectors are only valid for search and explain")
        } else if self.previous_generation
            && (self.generation_id.is_some() || self.generation_manifest_sha256.is_some())
        {
            Some("--previous cannot be combined with --generation or --manifest-sha256")
        } else if !self.previous_generation
            && (self.generation_id.as_ref().is_none_or(|id| id.len() != 60)
                || self
                    .generation_manifest_sha256
                    .as_ref()
                    .is_none_or(|digest| {
                        digest.len() != 64
                            || !digest
                                .bytes()
                                .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
                    }))
        {
            Some(
                "supply --generation ID and --manifest-sha256 SHA256 from the same trusted publication receipt",
            )
        } else if self
            .index_dir
            .as_ref()
            .is_none_or(|root| root.as_os_str().is_empty())
        {
            Some("retained-generation search requires an explicit --index-dir STORE")
        } else if self.daemon || self.daemon_socket.is_some() {
            Some("retained-generation search runs locally; omit --daemon and --daemon-socket")
        } else if self.recover_source.is_some() || self.acquire_models {
            Some(
                "retained-generation search cannot be combined with source recovery or model acquisition",
            )
        } else {
            None
        };
        if let Some(reason) = reason {
            return Err(SearchError::InvalidConfig {
                field: "cli.retained_generation".into(),
                value: if self.previous_generation {
                    "--previous"
                } else {
                    "--generation --manifest-sha256"
                }
                .into(),
                reason: reason.into(),
            });
        }
        Ok(())
    }

    pub(crate) fn validate_search_recovery(&self) -> SearchResult<()> {
        let Some(source) = &self.recover_source else {
            if self.acquire_models {
                return Err(SearchError::InvalidConfig {
                    field: "cli.search.acquire_models".into(),
                    value: "--acquire-models".into(),
                    reason: "--acquire-models requires search with --recover-source DIR and --index-dir STORE".into(),
                });
            }
            return Ok(());
        };
        let reason = if self.command != CliCommand::Search {
            Some("--recover-source is only valid for the search command")
        } else if source.as_os_str().is_empty()
            || self
                .index_dir
                .as_ref()
                .is_none_or(|root| root.as_os_str().is_empty())
        {
            Some(
                "--recover-source requires a source directory and an explicit nonempty --index-dir STORE",
            )
        } else if self
            .query
            .as_deref()
            .is_none_or(|query| query.trim().is_empty())
            || self.overrides.limit == Some(0)
        {
            Some(
                "source recovery requires a nonblank query and a positive limit so the rebuilt generation can be verified before publication",
            )
        } else if self.daemon || self.daemon_socket.is_some() {
            Some(
                "--recover-source runs locally against its exact rebuilt generation; omit --daemon and --daemon-socket",
            )
        } else if self.expand {
            Some(
                "--recover-source cannot be combined with --expand; recovery must verify and replay the exact original query",
            )
        } else if self.acquire_models && self.overrides.offline == Some(true) {
            Some(
                "--acquire-models cannot be combined with --offline; omit acquisition to recover with installed models",
            )
        } else if self.overrides.offline == Some(false) && !self.acquire_models {
            Some(
                "--recover-source uses locally available models; --online also requires --acquire-models to authorize recovery model downloads",
            )
        } else if self.target_path.is_some()
            || self.watch
            || self.full_reindex
            || self.complete_quality
            || self.complete_fast
            || self.overrides.allow_background_indexing == Some(true)
            || self.overrides.roots.is_some()
            || self.overrides.exclude_patterns.is_some()
            || self.overrides.upgrade_reuse.is_some()
        {
            Some(
                "--recover-source always performs one complete source rebuild; omit index/watch flags, discovery overrides and --upgrade-reuse",
            )
        } else {
            None
        };
        if let Some(reason) = reason {
            return Err(SearchError::InvalidConfig {
                field: "cli.search.recover_source".into(),
                value: "--recover-source".into(),
                reason: reason.into(),
            });
        }
        Ok(())
    }

    pub(crate) fn validate_quality_completion(&self) -> SearchResult<()> {
        let authority_selected = self
            .authority_receipt
            .as_ref()
            .is_some_and(|receipt| !receipt.as_os_str().is_empty());
        if let Some(limit) = self.authority_max_new_quality_documents {
            let reason = if !(1..=MAX_QUALITY_COMPLETION_DOCUMENTS).contains(&limit) {
                Some("--max-new-quality-documents must be between 1 and 100000")
            } else if self.command != CliCommand::Index
                || !self.complete_quality
                || !authority_selected
            {
                Some(
                    "--max-new-quality-documents requires index --complete-quality with --authority-receipt PATH",
                )
            } else {
                None
            };
            if let Some(reason) = reason {
                return Err(SearchError::InvalidConfig {
                    field: "cli.index.max_new_quality_documents".into(),
                    value: limit.to_string(),
                    reason: reason.into(),
                });
            }
        }
        if !self.complete_quality {
            return Ok(());
        }
        let store_selected = self
            .index_dir
            .as_ref()
            .is_some_and(|root| !root.as_os_str().is_empty());
        let source_repair = self.command == CliCommand::Repair
            && self.authority_repair_from_source
            && authority_selected;
        if (self.command != CliCommand::Index && !source_repair)
            || self.complete_fast
            || store_selected == authority_selected
            || self.target_path.is_some()
            || self.full_reindex
            || self.watch
            || self.overrides.allow_background_indexing == Some(true)
            || self.overrides.roots.is_some()
            || self.overrides.exclude_patterns.is_some()
            || self.overrides.upgrade_reuse.is_some()
        {
            return Err(SearchError::InvalidConfig {
                field: "cli.index.complete_quality".into(),
                value: "--complete-quality".into(),
                reason: "quality completion requires index --complete-quality with either --index-dir STORE or --authority-receipt PATH, or repair --repair-from-source --complete-quality with --authority-receipt PATH; omit a source path, --full, --watch, discovery overrides and --upgrade-reuse because completion uses retained inputs".into(),
            });
        }
        Ok(())
    }

    pub(crate) fn validate_fast_completion(&self) -> SearchResult<()> {
        if !self.complete_fast {
            return Ok(());
        }
        if self.command != CliCommand::Index
            || self.complete_quality
            || self
                .authority_receipt
                .as_ref()
                .is_none_or(|receipt| receipt.as_os_str().is_empty())
        {
            return Err(SearchError::InvalidConfig {
                field: "cli.index.complete_fast".into(),
                value: "--complete-fast".into(),
                reason: "fast completion requires index --complete-fast with --authority-receipt PATH; it adds fast vectors to a retained quality-only generation".into(),
            });
        }
        self.validate_authority_selection()
    }
}

/// Config subcommand actions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConfigAction {
    /// Show merged config values with source annotations.
    Show,
    /// Get a config value.
    Get { key: String },
    /// Set a config value.
    Set { key: String, value: String },
    /// Initialize a starter config file.
    Init,
    /// Validate configuration resolution and report warnings.
    Validate,
    /// Reset config to defaults.
    Reset,
}

/// Detect interface mode based on command and terminal state.
///
/// - No subcommand + TTY → launch TUI
/// - No subcommand + pipe → show help (return None)
/// - Explicit `tui` subcommand → launch TUI
/// - Any other subcommand → CLI mode
#[must_use]
pub const fn detect_auto_mode(
    command: CliCommand,
    is_tty: bool,
    command_source: CommandSource,
) -> Option<CliCommand> {
    match (command, command_source, is_tty) {
        (CliCommand::Status, CommandSource::ImplicitDefault, true) => Some(CliCommand::Tui),
        (CliCommand::Status, CommandSource::ImplicitDefault, false) => {
            None // Pipe without subcommand — show help.
        }
        _ => Some(command),
    }
}

/// Resolve the effective output format using terminal awareness.
///
/// Contract:
/// - explicit `--format` always wins
/// - implicit default on TTY stays `table`
/// - implicit default on non-TTY switches to `jsonl`
#[must_use]
pub const fn resolve_output_format(
    format: OutputFormat,
    format_explicit: bool,
    is_tty: bool,
) -> OutputFormat {
    if !format_explicit && matches!(format, OutputFormat::Table) && !is_tty {
        OutputFormat::Jsonl
    } else {
        format
    }
}

/// Parse fsfs CLI args.
///
/// The first non-flag token selects the command. Supported flags implement
/// the precedence contract from `bd-2hz.13`.
///
/// # Errors
///
/// Returns `SearchError::InvalidConfig` if the command/flags are malformed.
#[allow(clippy::too_many_lines)]
pub fn parse_cli_args<I, S>(args: I) -> SearchResult<CliInput>
where
    I: IntoIterator<Item = S>,
    S: Into<String>,
{
    let mut tokens = split_long_flag_values(args.into_iter().map(Into::into).collect());
    // The dashboard accepts its tier selector on either side of the command.
    // Only normalize this exact prefix. A query, path or option value named
    // "tui" later in the invocation must remain literal.
    if matches!(tokens.as_slice(), [tier, command, ..] if tier == "--quality-only" && command == "tui")
    {
        tokens.swap(0, 1);
    }
    let (command, mut idx, command_source) = extract_command(&tokens)?;
    if command == CliCommand::Index
        && tokens
            .iter()
            .any(|arg| arg.starts_with("--privacy-preflight="))
    {
        return Err(SearchError::InvalidConfig {
            field: "cli.privacy_preflight".into(),
            value: "--privacy-preflight".into(),
            reason: "the preflight flag takes no value".into(),
        });
    }
    let mut input = CliInput {
        command,
        command_source,
        format: if command == CliCommand::Fetch {
            OutputFormat::Json
        } else {
            OutputFormat::default()
        },
        ..CliInput::default()
    };
    let mut daemon_preference: Option<bool> = None;
    let mut duplicate_input_file = false;
    let mut fetch_id = None;
    let mut fetch_offset = None;
    let mut fetch_limit = None;
    let mut fetch_metadata = false;

    if command == CliCommand::Help {
        return Ok(input);
    }

    // For search command, capture an explicit query token before flags.
    if command == CliCommand::Search && idx < tokens.len() {
        if is_help_flag(tokens[idx].as_str()) {
            input.command = CliCommand::Help;
            return Ok(input);
        }
        if tokens[idx] == "--" {
            let query = tokens
                .get(idx + 1)
                .ok_or_else(|| SearchError::InvalidConfig {
                    field: "cli.search_query".into(),
                    value: "--".into(),
                    reason: "missing query after '--'".into(),
                })?;
            input.query = Some(query.clone());
            idx += 2;
        } else if !is_known_cli_flag(tokens[idx].as_str()) {
            input.query = Some(tokens[idx].clone());
            idx += 1;
        }
    }

    if matches!(command, CliCommand::Index | CliCommand::Watch)
        && idx < tokens.len()
        && !tokens[idx].starts_with('-')
    {
        input.target_path = Some(PathBuf::from(tokens[idx].clone()));
        idx += 1;
    }

    if command == CliCommand::Explain && idx < tokens.len() && !tokens[idx].starts_with('-') {
        input.result_id = Some(tokens[idx].clone());
        idx += 1;
    }

    // For download command, the next non-flag token is the model name.
    if command == CliCommand::Download && idx < tokens.len() && !tokens[idx].starts_with('-') {
        input.model_name = Some(tokens[idx].clone());
        idx += 1;
    }

    if command == CliCommand::Completions && idx < tokens.len() && !tokens[idx].starts_with('-') {
        let shell = CompletionShell::from_str(tokens[idx].as_str()).map_err(|()| {
            SearchError::InvalidConfig {
                field: "cli.completions.shell".into(),
                value: tokens[idx].clone(),
                reason: "expected bash|zsh|fish|powershell".into(),
            }
        })?;
        input.completion_shell = Some(shell);
        idx += 1;
    }

    // For config command, parse subcommand.
    if command == CliCommand::Config && idx < tokens.len() && !tokens[idx].starts_with('-') {
        let action = parse_config_action(&tokens, &mut idx)?;
        input.config_action = Some(action);
    }

    // For delete command, capture positional doc IDs before flags.
    if command == CliCommand::Delete {
        while idx < tokens.len() && !tokens[idx].starts_with('-') {
            input.delete_ids.push(tokens[idx].clone());
            idx += 1;
        }
    }

    if command == CliCommand::Watch {
        input.watch = true;
        input.overrides.allow_background_indexing = Some(true);
    }

    while idx < tokens.len() {
        let flag = tokens[idx].as_str();
        match flag {
            "--help" | "-h" => {
                input.command = CliCommand::Help;
                input.command_source = CommandSource::Explicit;
                input.recover_source = None;
                input.acquire_models = false;
                return Ok(input);
            }
            "--roots" => {
                let value = expect_value(&tokens, idx, "--roots")?;
                input.overrides.roots = Some(split_csv(value)?);
                idx += 2;
            }
            "--exclude" => {
                let value = expect_value(&tokens, idx, "--exclude")?;
                input.overrides.exclude_patterns = Some(split_csv(value)?);
                idx += 2;
            }
            "--limit" | "-l" => {
                let value = expect_value(&tokens, idx, "--limit")?;
                if command == CliCommand::Export && input.overrides.limit.is_some() {
                    return Err(SearchError::InvalidConfig {
                        field: "cli.export.limit".into(),
                        value: flag.into(),
                        reason: "supply --limit only once".into(),
                    });
                }
                input.overrides.limit = Some(if command == CliCommand::Export {
                    parse_flag_usize(
                        value,
                        "cli.export.limit",
                        "--limit expects a positive whole number",
                    )?
                } else {
                    parse_search_limit(value)?
                });
                idx += 2;
            }
            "--format" | "-f" => {
                let value = expect_value(&tokens, idx, "--format")?;
                input.format =
                    OutputFormat::from_str(value).map_err(|()| SearchError::InvalidConfig {
                        field: "cli.format".into(),
                        value: value.into(),
                        reason: "expected table|json|csv|jsonl|toon".into(),
                    })?;
                input.format_explicit = true;
                idx += 2;
            }
            "--fast-only" => {
                input.overrides.fast_only = Some(true);
                idx += 1;
            }
            "--no-fast-only" => {
                input.overrides.fast_only = Some(false);
                idx += 1;
            }
            "--ranking-priors" => {
                input.overrides.ranking_priors = Some(true);
                idx += 1;
            }
            "--no-ranking-priors" => {
                input.overrides.ranking_priors = Some(false);
                idx += 1;
            }
            "--quality-only" => {
                input.quality_only = true;
                idx += 1;
            }
            "--rerank" => {
                input.overrides.rerank = Some(true);
                idx += 1;
            }
            "--no-rerank" => {
                input.overrides.rerank = Some(false);
                idx += 1;
            }
            "--quality-timeout-ms" | "--rerank-timeout-ms" => {
                use crate::config::{MIN_QUALITY_TIMEOUT_MS, RERANK_TIMEOUT_MS_RANGE};

                if !matches!(command, CliCommand::Search | CliCommand::Serve) {
                    return Err(SearchError::InvalidConfig {
                        field: "cli.flag".into(),
                        value: flag.into(),
                        reason: format!("{flag} is only valid for search or serve"),
                    });
                }
                let (slot, field, range) = if flag == "--quality-timeout-ms" {
                    (
                        &mut input.overrides.quality_timeout_ms,
                        "cli.search.quality_timeout_ms",
                        MIN_QUALITY_TIMEOUT_MS..=u64::MAX,
                    )
                } else {
                    (
                        &mut input.overrides.rerank_timeout_ms,
                        "cli.search.rerank_timeout_ms",
                        RERANK_TIMEOUT_MS_RANGE,
                    )
                };
                if slot.is_some() {
                    return Err(SearchError::InvalidConfig {
                        field: "cli.flag".into(),
                        value: flag.into(),
                        reason: format!("specify {flag} only once"),
                    });
                }
                let value = expect_value(&tokens, idx, flag)?;
                let timeout = value
                    .parse::<u64>()
                    .ok()
                    .filter(|ms| range.contains(ms))
                    .ok_or_else(|| {
                        let bounds = if flag == "--quality-timeout-ms" {
                            format!("at least {MIN_QUALITY_TIMEOUT_MS}")
                        } else {
                            format!("within {range:?}")
                        };
                        SearchError::InvalidConfig {
                            field: field.into(),
                            value: value.into(),
                            reason: format!("{flag} expects whole milliseconds, {bounds}"),
                        }
                    })?;
                *slot = Some(timeout);
                idx += 2;
            }
            "--offline" => {
                input.overrides.offline = Some(true);
                idx += 1;
            }
            "--online" => {
                input.overrides.offline = Some(false);
                idx += 1;
            }
            "--watch-mode" => {
                input.overrides.allow_background_indexing = Some(true);
                idx += 1;
            }
            "--no-watch-mode" => {
                input.overrides.allow_background_indexing = Some(false);
                idx += 1;
            }
            "--explain" | "-e" => {
                input.overrides.explain = Some(true);
                idx += 1;
            }
            "--no-explain" => {
                input.overrides.explain = Some(false);
                idx += 1;
            }
            "--stream" => {
                input.stream = true;
                idx += 1;
            }
            "--daemon" => {
                if !matches!(command, CliCommand::Search | CliCommand::Serve) {
                    return Err(SearchError::InvalidConfig {
                        field: "cli.flag".into(),
                        value: "--daemon".into(),
                        reason: "--daemon is only valid for search or serve commands".into(),
                    });
                }
                daemon_preference = Some(true);
                idx += 1;
            }
            "--no-daemon" => {
                if !matches!(command, CliCommand::Search | CliCommand::Serve) {
                    return Err(SearchError::InvalidConfig {
                        field: "cli.flag".into(),
                        value: "--no-daemon".into(),
                        reason: "--no-daemon is only valid for search or serve commands".into(),
                    });
                }
                daemon_preference = Some(false);
                idx += 1;
            }
            "--daemon-socket" => {
                // A named `daemon --stop` targets a query daemon. The runtime
                // checks the store layout when starting a named daemon.
                if !matches!(
                    command,
                    CliCommand::Search | CliCommand::Serve | CliCommand::Daemon
                ) {
                    return Err(SearchError::InvalidConfig {
                        field: "cli.flag".into(),
                        value: "--daemon-socket".into(),
                        reason: "--daemon-socket is only valid for the search, serve and daemon commands"
                            .into(),
                    });
                }
                let value = expect_value(&tokens, idx, "--daemon-socket")?;
                input.daemon_socket = Some(PathBuf::from(value));
                idx += 2;
            }
            "--watch" => {
                input.watch = true;
                input.overrides.allow_background_indexing = Some(true);
                idx += 1;
            }
            "--model" => {
                if command != CliCommand::Download {
                    return Err(SearchError::InvalidConfig {
                        field: "cli.flag".into(),
                        value: "--model".into(),
                        reason: "--model is only valid for the download command".into(),
                    });
                }
                let value = expect_value(&tokens, idx, "--model")?;
                input.model_name = Some(value.to_owned());
                idx += 2;
            }
            "--list" => {
                if command != CliCommand::Download {
                    return Err(SearchError::InvalidConfig {
                        field: "cli.flag".into(),
                        value: "--list".into(),
                        reason: "--list is only valid for the download command".into(),
                    });
                }
                input.download_list = true;
                idx += 1;
            }
            "--verify" | "--verify-loader" => {
                if command != CliCommand::Download {
                    return Err(SearchError::InvalidConfig {
                        field: "cli.flag".into(),
                        value: tokens[idx].clone(),
                        reason: "model verification is only valid for the download command".into(),
                    });
                }
                input.download_verify = true;
                input.download_verify_loader |= tokens[idx] == "--verify-loader";
                idx += 1;
            }
            "--output" => {
                if command != CliCommand::Download {
                    return Err(SearchError::InvalidConfig {
                        field: "cli.flag".into(),
                        value: "--output".into(),
                        reason: "--output is only valid for the download command".into(),
                    });
                }
                let value = expect_value(&tokens, idx, "--output")?;
                input.download_output_dir = Some(PathBuf::from(value));
                idx += 2;
            }
            "--force" | "--full" => {
                input.full_reindex = true;
                idx += 1;
            }
            "--privacy-preflight" => {
                input.privacy_preflight = true;
                idx += 1;
            }
            "--complete-quality" => {
                input.complete_quality = true;
                idx += 1;
            }
            "--complete-fast" => {
                input.complete_fast = true;
                idx += 1;
            }
            "--authority-check-models" => {
                if std::mem::replace(&mut input.authority_check_models, true) {
                    return Err(SearchError::InvalidConfig {
                        field: "cli.doctor.authority_check_models".into(),
                        value: flag.into(),
                        reason: "supply --authority-check-models only once".into(),
                    });
                }
                idx += 1;
            }
            "--authority-migration-sha256" => {
                let value = expect_value(&tokens, idx, flag)?;
                if input
                    .authority_migration_sha256
                    .replace(value.to_owned())
                    .is_some()
                {
                    return Err(SearchError::InvalidConfig {
                        field: "cli.index.authority_migration_sha256".into(),
                        value: flag.into(),
                        reason: "supply --authority-migration-sha256 only once".into(),
                    });
                }
                idx += 2;
            }
            "--migrate-model" => {
                if std::mem::replace(&mut input.migrate_model, true) {
                    return Err(SearchError::InvalidConfig {
                        field: "cli.index.migrate_model".into(),
                        value: flag.into(),
                        reason: "supply --migrate-model only once".into(),
                    });
                }
                idx += 1;
            }
            value if value.starts_with("--migrate-model=") => {
                return Err(SearchError::InvalidConfig {
                    field: "cli.index.migrate_model".into(),
                    value: "--migrate-model".into(),
                    reason: "use the bare --migrate-model flag to authorize model replacement"
                        .into(),
                });
            }
            "--max-new-quality-documents" => {
                let value = expect_value(&tokens, idx, flag)?;
                let limit = parse_flag_usize(
                    value,
                    "cli.index.max_new_quality_documents",
                    "--max-new-quality-documents expects a positive whole number up to 100000",
                )?;
                if input
                    .authority_max_new_quality_documents
                    .replace(limit)
                    .is_some()
                {
                    return Err(SearchError::InvalidConfig {
                        field: "cli.index.max_new_quality_documents".into(),
                        value: flag.into(),
                        reason: "supply --max-new-quality-documents only once".into(),
                    });
                }
                idx += 2;
            }
            "--upgrade-reuse" => {
                let value = expect_value(&tokens, idx, "--upgrade-reuse")?;
                input.overrides.upgrade_reuse =
                    Some(UpgradeReusePolicy::from_str(value).map_err(|()| {
                        SearchError::InvalidConfig {
                            field: "cli.indexing.upgrade_reuse".into(),
                            value: value.into(),
                            reason: "--upgrade-reuse expects same-executable|compatible-contract"
                                .into(),
                        }
                    })?);
                idx += 2;
            }
            "--check" => {
                if command != CliCommand::Update {
                    return Err(SearchError::InvalidConfig {
                        field: "cli.flag".into(),
                        value: "--check".into(),
                        reason: "--check is only valid for the update command".into(),
                    });
                }
                input.update_check_only = true;
                idx += 1;
            }
            "--rollback" => {
                if command != CliCommand::Update {
                    return Err(SearchError::InvalidConfig {
                        field: "cli.flag".into(),
                        value: "--rollback".into(),
                        reason: "--rollback is only valid for the update command".into(),
                    });
                }
                input.update_rollback = true;
                // Optional version argument (e.g. --rollback v0.1.0).
                if let Some(next) = tokens.get(idx + 1)
                    && !next.starts_with('-')
                {
                    input.update_rollback_version = Some(next.clone());
                    idx += 1;
                }
                idx += 1;
            }
            "--purge" => {
                if command != CliCommand::Uninstall {
                    return Err(SearchError::InvalidConfig {
                        field: "cli.flag".into(),
                        value: "--purge".into(),
                        reason: "--purge is only valid for the uninstall command".into(),
                    });
                }
                input.uninstall_purge = true;
                idx += 1;
            }
            "--yes" => {
                if command != CliCommand::Uninstall {
                    return Err(SearchError::InvalidConfig {
                        field: "cli.flag".into(),
                        value: "--yes".into(),
                        reason: "--yes is only valid for the uninstall command".into(),
                    });
                }
                input.uninstall_yes = true;
                idx += 1;
            }
            "--dry-run" => {
                if command != CliCommand::Uninstall {
                    return Err(SearchError::InvalidConfig {
                        field: "cli.flag".into(),
                        value: "--dry-run".into(),
                        reason: "--dry-run is only valid for the uninstall command".into(),
                    });
                }
                input.uninstall_dry_run = true;
                idx += 1;
            }
            "--verbose" | "-v" => {
                input.verbose = true;
                idx += 1;
            }
            "--quiet" | "-q" => {
                input.quiet = true;
                idx += 1;
            }
            "--no-color" => {
                input.no_color = true;
                idx += 1;
            }
            "--expand" => {
                if command != CliCommand::Search {
                    return Err(SearchError::InvalidConfig {
                        field: "cli.flag".into(),
                        value: "--expand".into(),
                        reason: "--expand is only valid for the search command".into(),
                    });
                }
                input.expand = true;
                idx += 1;
            }
            "--compact" => {
                if command != CliCommand::Search {
                    return Err(SearchError::InvalidConfig {
                        field: "cli.flag".into(),
                        value: "--compact".into(),
                        reason: "--compact is only valid for the search command".into(),
                    });
                }
                input.compact = true;
                idx += 1;
            }
            "--file" => {
                if command != CliCommand::AppendBatch {
                    return Err(SearchError::InvalidConfig {
                        field: "cli.flag".into(),
                        value: "--file".into(),
                        reason: "--file is only valid for the append-batch command".into(),
                    });
                }
                let value = expect_value(&tokens, idx, "--file")?;
                duplicate_input_file |= input.input_file.replace(PathBuf::from(value)).is_some();
                idx += 2;
            }
            "--prefix" => {
                if command != CliCommand::Delete {
                    return Err(SearchError::InvalidConfig {
                        field: "cli.flag".into(),
                        value: "--prefix".into(),
                        reason: "--prefix is only valid for the delete command".into(),
                    });
                }
                input.delete_prefix = true;
                idx += 1;
            }
            "--poll-ms" => {
                if command != CliCommand::Daemon {
                    return Err(SearchError::InvalidConfig {
                        field: "cli.flag".into(),
                        value: "--poll-ms".into(),
                        reason: "--poll-ms is only valid for the daemon command".into(),
                    });
                }
                let value = expect_value(&tokens, idx, "--poll-ms")?;
                input.daemon_poll_ms = Some(parse_flag_usize(
                    value,
                    "cli.daemon.poll_ms",
                    "--poll-ms expects a non-negative whole number of milliseconds",
                )? as u64);
                idx += 2;
            }
            "--idle-timeout-ms" => {
                let field = match command {
                    CliCommand::Serve => "cli.serve.idle_timeout_ms",
                    CliCommand::Daemon => "cli.daemon.idle_timeout_ms",
                    _ => {
                        return Err(SearchError::InvalidConfig {
                            field: "cli.flag".into(),
                            value: "--idle-timeout-ms".into(),
                            reason:
                                "--idle-timeout-ms is only valid for the serve and daemon commands"
                                    .into(),
                        });
                    }
                };
                let value = expect_value(&tokens, idx, "--idle-timeout-ms")?;
                input.daemon_idle_timeout_ms = Some(parse_flag_usize(
                    value,
                    field,
                    "--idle-timeout-ms expects a non-negative whole number of milliseconds (0 = never)",
                )? as u64);
                idx += 2;
            }
            "--stop" => {
                if command != CliCommand::Daemon {
                    return Err(SearchError::InvalidConfig {
                        field: "cli.flag".into(),
                        value: "--stop".into(),
                        reason: "--stop is only valid for the daemon command".into(),
                    });
                }
                input.daemon_stop = true;
                idx += 1;
            }
            "--filter" => {
                let value = expect_value(&tokens, idx, "--filter")?;
                input.filter = Some(value.to_string());
                idx += 2;
            }
            "--visibility-scope" => {
                if command != CliCommand::Search {
                    return Err(SearchError::InvalidConfig {
                        field: "cli.visibility_scope".into(),
                        value: flag.into(),
                        reason: "--visibility-scope is only valid with `search`".into(),
                    });
                }
                input.visibility_scope = true;
                idx += 1;
            }
            "--after-id" if command == CliCommand::Export => {
                let value = expect_value(&tokens, idx, flag)?;
                if input
                    .authority_export_after_id
                    .replace(value.to_owned())
                    .is_some()
                {
                    return Err(SearchError::InvalidConfig {
                        field: "cli.export.after_id".into(),
                        value: flag.into(),
                        reason: "supply --after-id only once".into(),
                    });
                }
                idx += 2;
            }
            "--doc-id" if command == CliCommand::Fetch => {
                let value = expect_value(&tokens, idx, flag)?;
                if fetch_id.replace(value.to_owned()).is_some() {
                    return Err(duplicate_fetch_flag(flag));
                }
                idx += 2;
            }
            "--offset-bytes" | "--max-bytes" if command == CliCommand::Fetch => {
                let value = expect_value(&tokens, idx, flag)?;
                let bytes =
                    parse_flag_usize(value, "cli.fetch", "expected a non-negative byte count")?;
                let slot = if flag == "--offset-bytes" {
                    &mut fetch_offset
                } else {
                    &mut fetch_limit
                };
                if slot.replace(bytes).is_some() {
                    return Err(duplicate_fetch_flag(flag));
                }
                idx += 2;
            }
            "--include-metadata" if command == CliCommand::Fetch => {
                if std::mem::replace(&mut fetch_metadata, true) {
                    return Err(duplicate_fetch_flag(flag));
                }
                idx += 1;
            }
            "--profile" => {
                let value = expect_value(&tokens, idx, "--profile")?;
                input.overrides.profile = Some(PressureProfile::from_str(value).map_err(|()| {
                    SearchError::InvalidConfig {
                        field: "pressure.profile".into(),
                        value: value.into(),
                        reason: "expected strict|performance|degraded".into(),
                    }
                })?);
                idx += 2;
            }
            "--theme" => {
                let value = expect_value(&tokens, idx, "--theme")?;
                input.overrides.theme =
                    Some(
                        TuiTheme::from_str(value).map_err(|()| SearchError::InvalidConfig {
                            field: "tui.theme".into(),
                            value: value.into(),
                            reason: "expected auto|light|dark".into(),
                        })?,
                    );
                idx += 2;
            }
            "--config" => {
                let value = expect_value(&tokens, idx, "--config")?;
                input.overrides.config_path = Some(PathBuf::from(value));
                idx += 2;
            }
            "--footprint" => {
                if std::mem::replace(&mut input.footprint, true) {
                    return Err(SearchError::InvalidConfig {
                        field: "cli.status.footprint".into(),
                        value: "--footprint".into(),
                        reason: "supply --footprint only once".into(),
                    });
                }
                idx += 1;
            }
            "--index-dir" => {
                let value = expect_value(&tokens, idx, "--index-dir")?;
                input.index_dir = Some(PathBuf::from(value));
                idx += 2;
            }
            "--authority-receipt"
            | "--authority-current-receipt"
            | "--authority-target-receipt"
            | "--authority-output-receipt"
            | "--authority-work-dir" => {
                let value = expect_value(&tokens, idx, flag)?;
                let strict_path_value = matches!(
                    command,
                    CliCommand::Recover
                        | CliCommand::Repair
                        | CliCommand::Rollback
                        | CliCommand::AppendBatch
                        | CliCommand::Export
                        | CliCommand::Fetch
                );
                if (strict_path_value
                    || matches!(flag, "--authority-output-receipt" | "--authority-work-dir"))
                    && (value.is_empty()
                        || is_known_cli_flag(value)
                        || (strict_path_value
                            && value
                                .split_once('=')
                                .is_some_and(|(key, _)| is_known_cli_flag(key)))
                        || (strict_path_value
                            && (value.starts_with("--authority-")
                                || value.starts_with("--repair-"))))
                {
                    return Err(SearchError::InvalidConfig {
                        field: "cli.authority_receipt".into(),
                        value: flag.into(),
                        reason: format!("{flag} requires a nonempty path value"),
                    });
                }
                let slot = match flag {
                    "--authority-receipt" => &mut input.authority_receipt,
                    "--authority-current-receipt" => &mut input.authority_current_receipt,
                    "--authority-target-receipt" => &mut input.authority_target_receipt,
                    "--authority-output-receipt" => &mut input.authority_output_receipt,
                    _ => &mut input.authority_work_dir,
                };
                if slot.replace(PathBuf::from(value)).is_some() {
                    return Err(SearchError::InvalidConfig {
                        field: "cli.authority_receipt".into(),
                        value: flag.into(),
                        reason: format!("supply {flag} only once"),
                    });
                }
                idx += 2;
            }
            "--authority-source-high" => {
                let value = expect_value(&tokens, idx, flag)?;
                let high = value
                    .parse::<u64>()
                    .map_err(|_| SearchError::InvalidConfig {
                        field: "cli.authority_source_high".into(),
                        value: value.into(),
                        reason: "--authority-source-high requires a non-negative 64-bit integer"
                            .into(),
                    })?;
                if input.authority_source_high.replace(high).is_some() {
                    return Err(SearchError::InvalidConfig {
                        field: "cli.authority_source_high".into(),
                        value: flag.into(),
                        reason: "supply --authority-source-high only once".into(),
                    });
                }
                idx += 2;
            }
            "--authority-replace-source" => {
                if std::mem::replace(&mut input.authority_replace_source, true) {
                    return Err(SearchError::InvalidConfig {
                        field: "cli.authority_replace_source".into(),
                        value: flag.into(),
                        reason: "supply --authority-replace-source only once".into(),
                    });
                }
                idx += 1;
            }
            "--authority-mutations" => {
                if std::mem::replace(&mut input.authority_mutations, true) {
                    return Err(SearchError::InvalidConfig {
                        field: "cli.authority_mutations".into(),
                        value: flag.into(),
                        reason: "supply --authority-mutations only once".into(),
                    });
                }
                idx += 1;
            }
            value if value.starts_with("--authority-mutations=") => {
                return Err(SearchError::InvalidConfig {
                    field: "cli.authority_mutations".into(),
                    value: value.into(),
                    reason: "--authority-mutations takes no value".into(),
                });
            }
            value if value.starts_with("--authority-replace-source=") => {
                return Err(SearchError::InvalidConfig {
                    field: "cli.authority_replace_source".into(),
                    value: value.into(),
                    reason: "--authority-replace-source takes no value; use the bare flag to replace the complete source inventory, or omit it".into(),
                });
            }
            "--authority-allow-coverage-transition" => {
                if std::mem::replace(&mut input.authority_allow_coverage_transition, true) {
                    return Err(SearchError::InvalidConfig {
                        field: "cli.authority_allow_coverage_transition".into(),
                        value: flag.into(),
                        reason: "supply --authority-allow-coverage-transition only once".into(),
                    });
                }
                idx += 1;
            }
            value if value.starts_with("--authority-allow-coverage-transition=") => {
                return Err(SearchError::InvalidConfig {
                    field: "cli.authority_allow_coverage_transition".into(),
                    value: value.into(),
                    reason: "--authority-allow-coverage-transition takes no value; use the bare flag to authorize a coverage transition, or omit it".into(),
                });
            }
            "--authority-allow-damaged-current" => {
                if std::mem::replace(&mut input.authority_allow_damaged_current, true) {
                    return Err(SearchError::InvalidConfig {
                        field: "cli.authority_allow_damaged_current".into(),
                        value: flag.into(),
                        reason: "supply --authority-allow-damaged-current only once".into(),
                    });
                }
                idx += 1;
            }
            value if value.starts_with("--authority-allow-damaged-current=") => {
                return Err(SearchError::InvalidConfig {
                    field: "cli.authority_allow_damaged_current".into(),
                    value: value.into(),
                    reason: "--authority-allow-damaged-current takes no value; use the bare flag to authorize rollback without current component images, or omit it".into(),
                });
            }
            "--authority-mode" => {
                let value = expect_value(&tokens, idx, flag)?;
                if input.authority_mode.replace(value.to_owned()).is_some() {
                    return Err(SearchError::InvalidConfig {
                        field: "cli.authority_mode".into(),
                        value: flag.into(),
                        reason: "supply --authority-mode only once".into(),
                    });
                }
                idx += 2;
            }
            "--repair-from-source" => {
                if std::mem::replace(&mut input.authority_repair_from_source, true) {
                    return Err(SearchError::InvalidConfig {
                        field: "cli.authority_repair_from_source".into(),
                        value: flag.into(),
                        reason: "supply --repair-from-source only once".into(),
                    });
                }
                idx += 1;
            }
            value if value.starts_with("--repair-from-source=") => {
                return Err(SearchError::InvalidConfig {
                    field: "cli.authority_repair_from_source".into(),
                    value: value.into(),
                    reason: "--repair-from-source takes no value; use the bare flag to authorize reembedding retained source, or omit it".into(),
                });
            }
            "--repair-retrieval" | "--repair-quality-retrieval" => {
                let value = expect_value(&tokens, idx, flag)?;
                let field = if flag == "--repair-retrieval" {
                    &mut input.authority_repair_retrieval
                } else {
                    &mut input.authority_repair_quality_retrieval
                };
                if field.replace(value.to_owned()).is_some() {
                    return Err(SearchError::InvalidConfig {
                        field: "cli.authority_repair".into(),
                        value: flag.into(),
                        reason: "supply each repair retrieval policy only once".into(),
                    });
                }
                idx += 2;
            }
            "--repair-hnsw-seed" | "--repair-quality-hnsw-seed" => {
                let value = expect_value(&tokens, idx, flag)?;
                let seed = value
                    .parse::<u64>()
                    .map_err(|_| SearchError::InvalidConfig {
                        field: "cli.authority_repair".into(),
                        value: value.into(),
                        reason: format!("{flag} requires a non-negative 64-bit integer"),
                    })?;
                let field = if flag == "--repair-hnsw-seed" {
                    &mut input.authority_repair_hnsw_seed
                } else {
                    &mut input.authority_repair_quality_hnsw_seed
                };
                if field.replace(seed).is_some() {
                    return Err(SearchError::InvalidConfig {
                        field: "cli.authority_repair".into(),
                        value: flag.into(),
                        reason: "supply each repair graph seed only once".into(),
                    });
                }
                idx += 2;
            }
            "--authority-max-image-bytes" | "--authority-max-source-bytes" => {
                let value = expect_value(&tokens, idx, flag)?;
                let bytes = value
                    .parse::<usize>()
                    .ok()
                    .filter(|bytes| *bytes > 0)
                    .ok_or_else(|| SearchError::InvalidConfig {
                        field: "cli.authority_budget".into(),
                        value: value.into(),
                        reason: format!("{flag} requires a positive integer byte limit"),
                    })?;
                let field = if flag == "--authority-max-image-bytes" {
                    &mut input.authority_max_image_bytes
                } else {
                    &mut input.authority_max_source_bytes
                };
                if field.replace(bytes).is_some() {
                    return Err(SearchError::InvalidConfig {
                        field: "cli.authority_budget".into(),
                        value: flag.into(),
                        reason: "supply each authority budget only once".into(),
                    });
                }
                idx += 2;
            }
            "--previous" => {
                if std::mem::replace(&mut input.previous_generation, true) {
                    return Err(SearchError::InvalidConfig {
                        field: "cli.retained_generation".into(),
                        value: flag.into(),
                        reason: "each retained-generation selector may be supplied once".into(),
                    });
                }
                idx += 1;
            }
            "--generation" | "--manifest-sha256" => {
                let value = expect_value(&tokens, idx, flag)?.to_owned();
                let field = if flag == "--generation" {
                    &mut input.generation_id
                } else {
                    &mut input.generation_manifest_sha256
                };
                if field.replace(value).is_some() {
                    return Err(SearchError::InvalidConfig {
                        field: "cli.retained_generation".into(),
                        value: flag.into(),
                        reason: "each retained-generation selector may be supplied once".into(),
                    });
                }
                idx += 2;
            }
            "--recover-source" => {
                let value = expect_value(&tokens, idx, "--recover-source")?;
                input.recover_source = Some(PathBuf::from(value));
                idx += 2;
            }
            "--acquire-models" => {
                input.acquire_models = true;
                idx += 1;
            }
            value if value.starts_with("--acquire-models=") => {
                return Err(SearchError::InvalidConfig {
                    field: "cli.search.acquire_models".into(),
                    value: value.into(),
                    reason: "--acquire-models takes no value; use the bare flag to authorize model acquisition, or omit it".into(),
                });
            }
            _ => {
                if command == CliCommand::Search && input.query.is_none() {
                    if flag == "--" {
                        let query =
                            tokens
                                .get(idx + 1)
                                .ok_or_else(|| SearchError::InvalidConfig {
                                    field: "cli.search_query".into(),
                                    value: "--".into(),
                                    reason: "missing query after '--'".into(),
                                })?;
                        input.query = Some(query.clone());
                        idx += 2;
                        continue;
                    }

                    if !flag.starts_with('-') {
                        input.query = Some(tokens[idx].clone());
                        idx += 1;
                        continue;
                    }
                }

                return Err(SearchError::InvalidConfig {
                    field: "cli.flag".into(),
                    value: flag.into(),
                    reason: "unknown flag; `fsfs help` lists each command's flags".into(),
                });
            }
        }
    }

    if duplicate_input_file && input.authority_selection_requested() {
        return Err(SearchError::InvalidConfig {
            field: "cli.append_batch.file".into(),
            value: "--file".into(),
            reason: "supply --file only once for an authority append-batch operation".into(),
        });
    }
    input.authority_fetch = fetch_id
        .map(|id| {
            NativeSourceWindow::new(
                id,
                fetch_offset.unwrap_or_default(),
                fetch_limit.unwrap_or_else(NativeSourceWindow::default_bytes),
                fetch_metadata,
            )
        })
        .transpose()?;
    normalize_stream_settings(&mut input)?;
    apply_daemon_settings(&mut input, daemon_preference);
    // Never let a missing option value swallow the dry-run flag and start a write.
    if command == CliCommand::Index
        && !input.privacy_preflight
        && tokens.iter().any(|token| token == "--privacy-preflight")
    {
        return Err(SearchError::InvalidConfig {
            field: "cli.privacy_preflight".into(),
            value: "--privacy-preflight".into(),
            reason: "expected --privacy-preflight as a standalone flag".into(),
        });
    }
    validate_required_args(&input)?;
    if daemon_preference == Some(false) && input.daemon_socket.is_some() {
        return Err(SearchError::InvalidConfig {
            field: "cli.daemon_socket".into(),
            value: "--daemon-socket".into(),
            reason:
                "--no-daemon requires local execution. Omit --daemon-socket or select --daemon."
                    .into(),
        });
    }

    Ok(input)
}

fn duplicate_fetch_flag(flag: &str) -> SearchError {
    SearchError::InvalidConfig {
        field: "cli.fetch".into(),
        value: flag.into(),
        reason: "supply each fetch option only once".into(),
    }
}

fn apply_daemon_settings(input: &mut CliInput, daemon_preference: Option<bool>) {
    if let Some(explicit_preference) = daemon_preference {
        input.daemon = explicit_preference;
        return;
    }

    #[cfg(unix)]
    {
        // Default search path uses daemon transport to amortize startup/index warmup.
        input.daemon = input.command == CliCommand::Search
            && input.recover_source.is_none()
            && input.authority_receipt.is_none()
            && !input.retained_selection_requested();
    }

    #[cfg(not(unix))]
    {
        input.daemon = false;
    }
}

fn validate_required_args(input: &CliInput) -> SearchResult<()> {
    input.validate_footprint()?;
    input.validate_privacy_preflight()?;
    input.validate_authority_selection()?;
    input.validate_quality_only()?;
    input.validate_retained_selection()?;
    input.validate_search_recovery()?;
    input.validate_quality_completion()?;
    input.validate_fast_completion()?;
    if input.command == CliCommand::Search && input.query.is_none() {
        return Err(SearchError::InvalidConfig {
            field: "cli.search_query".into(),
            value: String::new(),
            reason: "missing search query argument".into(),
        });
    }
    if input.command == CliCommand::Explain && input.result_id.is_none() {
        return Err(SearchError::InvalidConfig {
            field: "cli.explain.result_id".into(),
            value: String::new(),
            reason: "missing result identifier argument".into(),
        });
    }
    if input.command == CliCommand::Completions && input.completion_shell.is_none() {
        return Err(SearchError::InvalidConfig {
            field: "cli.completions.shell".into(),
            value: String::new(),
            reason: "missing shell argument (bash|zsh|fish|powershell)".into(),
        });
    }
    if input.command == CliCommand::Download && input.download_list && input.download_verify {
        return Err(SearchError::InvalidConfig {
            field: "cli.download.mode".into(),
            value: "--list --verify".into(),
            reason: "use either --list or --verify, not both".into(),
        });
    }
    if input.download_verify_loader && input.model_name.is_none() {
        return Err(SearchError::InvalidConfig {
            field: "cli.download.model".into(),
            value: "--verify-loader".into(),
            reason: "supply the exact embedding model ID to verify with this binary".into(),
        });
    }
    if input.command == CliCommand::Delete && input.delete_ids.is_empty() {
        return Err(SearchError::InvalidConfig {
            field: "cli.delete.ids".into(),
            value: String::new(),
            reason: "delete command requires at least one document ID argument".into(),
        });
    }
    Ok(())
}

fn normalize_stream_settings(input: &mut CliInput) -> SearchResult<()> {
    if !input.stream {
        return Ok(());
    }

    // Streaming defaults to NDJSON unless explicitly set to TOON.
    if input.format == OutputFormat::Table {
        input.format = OutputFormat::Jsonl;
    }

    if input.command != CliCommand::Search {
        return Err(SearchError::InvalidConfig {
            field: "cli.stream.command".into(),
            value: format!("{:?}", input.command).to_lowercase(),
            reason: "stream mode is only supported for the search command".into(),
        });
    }

    if !matches!(input.format, OutputFormat::Jsonl | OutputFormat::Toon) {
        return Err(SearchError::InvalidConfig {
            field: "cli.stream.format".into(),
            value: input.format.to_string(),
            reason: "stream mode requires --format jsonl or --format toon".into(),
        });
    }

    Ok(())
}

fn extract_command(tokens: &[String]) -> SearchResult<(CliCommand, usize, CommandSource)> {
    if let Some(token) = tokens.first() {
        if matches!(token.as_str(), "--version" | "-V") {
            return Ok((CliCommand::Version, 1, CommandSource::Explicit));
        }
        if is_help_flag(token) {
            return Ok((CliCommand::Help, 1, CommandSource::Explicit));
        }
        if !token.starts_with('-') {
            return Ok((parse_command(token)?, 1, CommandSource::Explicit));
        }
    }
    Ok((CliCommand::default(), 0, CommandSource::ImplicitDefault))
}

fn parse_command(token: &str) -> SearchResult<CliCommand> {
    match token {
        "search" | "s" => Ok(CliCommand::Search),
        "serve" | "srv" => Ok(CliCommand::Serve),
        "index" | "idx" => Ok(CliCommand::Index),
        "watch" | "w" => Ok(CliCommand::Watch),
        "status" | "st" => Ok(CliCommand::Status),
        "flush" => Ok(CliCommand::Flush),
        "explain" | "ex" => Ok(CliCommand::Explain),
        "config" | "cfg" => Ok(CliCommand::Config),
        "download-models" | "download" | "dl" => Ok(CliCommand::Download),
        "doctor" | "doc" => Ok(CliCommand::Doctor),
        "recover" => Ok(CliCommand::Recover),
        "repair" => Ok(CliCommand::Repair),
        "rollback" => Ok(CliCommand::Rollback),
        "update" | "up" => Ok(CliCommand::Update),
        "completions" | "comp" => Ok(CliCommand::Completions),
        "uninstall" | "rm" => Ok(CliCommand::Uninstall),
        "help" | "h" => Ok(CliCommand::Help),
        "tui" => Ok(CliCommand::Tui),
        "version" | "ver" => Ok(CliCommand::Version),
        "append-batch" | "append" | "ab" => Ok(CliCommand::AppendBatch),
        "delete" | "del" => Ok(CliCommand::Delete),
        "export" => Ok(CliCommand::Export),
        "fetch" => Ok(CliCommand::Fetch),
        "compact" => Ok(CliCommand::Compact),
        "daemon" => Ok(CliCommand::Daemon),
        _ => Err(SearchError::InvalidConfig {
            field: "cli.command".into(),
            value: token.into(),
            reason: format!(
                "unknown command; expected: {}",
                CliCommand::ALL_NAMES.join("|")
            ),
        }),
    }
}

fn parse_config_action(tokens: &[String], idx: &mut usize) -> SearchResult<ConfigAction> {
    let action = tokens[*idx].as_str();
    *idx += 1;
    match action {
        "show" | "list" | "ls" => Ok(ConfigAction::Show),
        "init" => Ok(ConfigAction::Init),
        "validate" | "check" => Ok(ConfigAction::Validate),
        "reset" => Ok(ConfigAction::Reset),
        "get" => {
            let key = tokens.get(*idx).ok_or_else(|| SearchError::InvalidConfig {
                field: "config.get".into(),
                value: String::new(),
                reason: "missing key for config get".into(),
            })?;
            *idx += 1;
            Ok(ConfigAction::Get { key: key.clone() })
        }
        "set" => {
            let key = tokens.get(*idx).ok_or_else(|| SearchError::InvalidConfig {
                field: "config.set".into(),
                value: String::new(),
                reason: "missing key for config set".into(),
            })?;
            *idx += 1;
            let value = tokens.get(*idx).ok_or_else(|| SearchError::InvalidConfig {
                field: "config.set".into(),
                value: key.clone(),
                reason: "missing value for config set".into(),
            })?;
            *idx += 1;
            Ok(ConfigAction::Set {
                key: key.clone(),
                value: value.clone(),
            })
        }
        _ => Err(SearchError::InvalidConfig {
            field: "config.action".into(),
            value: action.into(),
            reason: "expected show|get|set|init|validate|reset".into(),
        }),
    }
}

fn expect_value<'a>(tokens: &'a [String], idx: usize, flag: &str) -> SearchResult<&'a str> {
    tokens
        .get(idx + 1)
        .map(String::as_str)
        // A missing option value must never consume a read-only request.
        // Fetch and export accept arbitrary flag-shaped document IDs.
        .filter(|value| *value != "--footprint" || matches!(flag, "--doc-id" | "--after-id"))
        .ok_or_else(|| SearchError::InvalidConfig {
            field: "cli.flag".into(),
            value: flag.into(),
            reason: "missing value".into(),
        })
}

fn split_csv(value: &str) -> SearchResult<Vec<String>> {
    let parts: Vec<String> = value
        .split(',')
        .map(str::trim)
        .filter(|segment| !segment.is_empty())
        .map(str::to_string)
        .collect();

    if parts.is_empty() {
        return Err(SearchError::InvalidConfig {
            field: "cli.csv".into(),
            value: value.into(),
            reason: "expected at least one comma-separated value".into(),
        });
    }

    Ok(parts)
}

/// Parse a numeric flag value. The error names the flag and a `cli.*` field:
/// the value came from the command line, so no config file can fix it.
fn parse_flag_usize(value: &str, field: &str, reason: &str) -> SearchResult<usize> {
    value
        .parse::<usize>()
        .map_err(|_| SearchError::InvalidConfig {
            field: field.into(),
            value: value.into(),
            reason: reason.into(),
        })
}

fn parse_search_limit(value: &str) -> SearchResult<usize> {
    if value.eq_ignore_ascii_case("all") {
        return Ok(usize::MAX);
    }
    parse_flag_usize(
        value,
        "cli.search.limit",
        "--limit expects a non-negative whole number or `all`",
    )
}

#[must_use]
fn is_help_flag(token: &str) -> bool {
    matches!(token, "--help" | "-h")
}

#[must_use]
/// Split `--flag=value` into `--flag value` for known long flags: the GNU
/// form scripts and agents write, which was rejected as an unknown flag. The
/// token after a bare `--` stays literal, so a search query may still be the
/// text --limit=5. Preserve flag-shaped source IDs in fetch and export.
fn split_long_flag_values(tokens: Vec<String>) -> Vec<String> {
    let export = tokens.first().is_some_and(|token| token == "export");
    let fetch = tokens.first().is_some_and(|token| token == "fetch");
    let mut split = Vec::with_capacity(tokens.len());
    let mut literal_next = false;
    for token in tokens {
        if std::mem::take(&mut literal_next) {
            split.push(token);
            continue;
        }
        if token == "--"
            || (fetch && fetch_option_takes_value(&token))
            || (export
                && (fetch_option_takes_value(&token)
                    || matches!(token.as_str(), "--after-id" | "--limit" | "-l")))
        {
            literal_next = true;
        } else if let Some((flag, value)) = token.split_once('=')
            && flag.starts_with("--")
            && !matches!(
                flag,
                "--acquire-models"
                    | "--privacy-preflight"
                    | "--footprint"
                    | "--previous"
                    | "--authority-replace-source"
                    | "--authority-mutations"
                    | "--include-metadata"
                    | "--authority-allow-coverage-transition"
                    | "--authority-allow-damaged-current"
                    | "--repair-from-source"
                    | "--authority-check-models"
                    | "--migrate-model"
            )
            && is_known_cli_flag(flag)
        {
            split.push(flag.to_owned());
            split.push(value.to_owned());
            continue;
        }
        split.push(token);
    }
    split
}

fn fetch_option_takes_value(flag: &str) -> bool {
    matches!(
        flag,
        "--doc-id"
            | "--offset-bytes"
            | "--max-bytes"
            | "--format"
            | "-f"
            | "--profile"
            | "--theme"
            | "--config"
            | "--authority-receipt"
            | "--authority-current-receipt"
            | "--authority-max-image-bytes"
            | "--authority-max-source-bytes"
    )
}

/// Recover a supported fetch output format when the rest of the CLI is invalid.
/// Option values, including exact document IDs, cannot set the output format.
#[must_use]
pub fn requested_fetch_format(args: &[String]) -> Option<OutputFormat> {
    let tokens = split_long_flag_values(args.to_vec());
    let mut flags = tokens.iter().skip(1);
    let mut format = None;
    while let Some(flag) = flags.next() {
        if flag == "--" {
            break;
        }
        if fetch_option_takes_value(flag)
            && let Some(value) = flags.next()
            && matches!(flag.as_str(), "--format" | "-f")
            && let Ok(parsed @ (OutputFormat::Json | OutputFormat::Jsonl)) = value.parse()
        {
            format = Some(parsed);
        }
    }
    format
}

fn is_known_cli_flag(token: &str) -> bool {
    // Keep malformed consent flags in the flag parser. Otherwise an initial
    // `--acquire-models=false` could become a query plus a bare authorization.
    token.starts_with("--acquire-models=")
        || token.starts_with("--footprint=")
        || token.starts_with("--previous=")
        || token.starts_with("--authority-replace-source=")
        || token.starts_with("--authority-mutations=")
        || token.starts_with("--authority-allow-coverage-transition=")
        || token.starts_with("--authority-allow-damaged-current=")
        || token.starts_with("--repair-from-source=")
        || token.starts_with("--authority-check-models=")
        || token.starts_with("--migrate-model=")
        || matches!(
            token,
            "--roots"
                | "--exclude"
                | "--limit"
                | "-l"
                | "--format"
                | "-f"
                | "--fast-only"
                | "--no-fast-only"
                | "--ranking-priors"
                | "--no-ranking-priors"
                | "--quality-only"
                | "--quality-timeout-ms"
                | "--rerank"
                | "--no-rerank"
                | "--rerank-timeout-ms"
                | "--offline"
                | "--online"
                | "--watch-mode"
                | "--no-watch-mode"
                | "--explain"
                | "--no-explain"
                | "-e"
                | "--stream"
                | "--daemon"
                | "--no-daemon"
                | "--daemon-socket"
                | "--watch"
                | "--model"
                | "--list"
                | "--verify"
                | "--verify-loader"
                | "--output"
                | "--force"
                | "--full"
                | "--privacy-preflight"
                | "--footprint"
                | "--complete-quality"
                | "--complete-fast"
                | "--authority-check-models"
                | "--authority-migration-sha256"
                | "--migrate-model"
                | "--max-new-quality-documents"
                | "--upgrade-reuse"
                | "--check"
                | "--purge"
                | "--yes"
                | "--dry-run"
                | "--verbose"
                | "-v"
                | "--quiet"
                | "-q"
                | "--no-color"
                | "--filter"
                | "--visibility-scope"
                | "--profile"
                | "--theme"
                | "--config"
                | "--index-dir"
                | "--authority-receipt"
                | "--authority-current-receipt"
                | "--authority-target-receipt"
                | "--authority-mode"
                | "--authority-max-image-bytes"
                | "--authority-max-source-bytes"
                | "--authority-output-receipt"
                | "--authority-work-dir"
                | "--authority-source-high"
                | "--authority-replace-source"
                | "--authority-mutations"
                | "--after-id"
                | "--doc-id"
                | "--offset-bytes"
                | "--max-bytes"
                | "--include-metadata"
                | "--authority-allow-coverage-transition"
                | "--authority-allow-damaged-current"
                | "--repair-from-source"
                | "--repair-retrieval"
                | "--repair-quality-retrieval"
                | "--repair-hnsw-seed"
                | "--repair-quality-hnsw-seed"
                | "--generation"
                | "--previous"
                | "--manifest-sha256"
                | "--recover-source"
                | "--acquire-models"
                | "--expand"
                | "--file"
                | "--prefix"
                | "--poll-ms"
                | "--idle-timeout-ms"
                | "--stop"
        )
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;

    #[test]
    fn authority_receipt_search_keeps_explicit_modes_budgets_and_local_transport() {
        for mode in ["lexical", "fast", "quality", "full", "partial"] {
            let input = parse_cli_args([
                "search",
                "retained original query",
                "--authority-receipt=selection.json",
                "--authority-current-receipt=current.json",
                "--authority-mode",
                mode,
                "--authority-max-image-bytes=1048576",
                "--authority-max-source-bytes=4096",
                "--filter=path:src lang:rust",
                "--limit=all",
                "--format=jsonl",
                "--no-fast-only",
            ])
            .unwrap();
            assert_eq!(
                input.authority_receipt.as_deref(),
                Some(Path::new("selection.json"))
            );
            assert_eq!(input.authority_mode.as_deref(), Some(mode));
            assert_eq!(
                input.authority_current_receipt.as_deref(),
                Some(Path::new("current.json"))
            );
            assert_eq!(input.authority_max_image_bytes, Some(1_048_576));
            assert_eq!(input.authority_max_source_bytes, Some(4096));
            assert_eq!(input.filter.as_deref(), Some("path:src lang:rust"));
            assert_eq!(input.overrides.limit, Some(usize::MAX));
            assert_eq!(input.overrides.fast_only, Some(false));
            assert_eq!(input.format, OutputFormat::Jsonl);
            assert!(!input.daemon);
            assert!(!input.stream);
        }
        let input =
            parse_cli_args(["search", "--authority-receipt", "selection.json", "query"]).unwrap();
        assert_eq!(input.query.as_deref(), Some("query"));
        assert!(input.authority_mode.is_none());
        assert!(!input.daemon);
    }

    #[test]
    fn authority_search_accepts_explanations_in_each_display_and_stream_format() {
        for format in ["table", "json", "jsonl", "toon", "csv"] {
            for (flag, enabled) in [("--explain", true), ("--no-explain", false)] {
                let mut args = vec![
                    "search",
                    "retry timeout",
                    "--authority-receipt=selection.json",
                    "--authority-mode=full",
                    "--format",
                    format,
                    flag,
                ];
                let input = parse_cli_args(args.clone()).unwrap();
                assert_eq!(input.overrides.explain, Some(enabled));
                assert!(!input.daemon);
                if matches!(format, "jsonl" | "toon") {
                    args.push("--stream");
                    let input = parse_cli_args(args).unwrap();
                    assert!(input.stream);
                    assert_eq!(input.overrides.explain, Some(enabled));
                }
            }
        }
    }

    #[test]
    fn previous_search_and_explain_are_local_and_refuse_ambiguous_selection() {
        for args in [
            vec![
                "search",
                "token",
                "--previous",
                "--index-dir=/store",
                "--stream",
            ],
            vec!["explain", "R0", "--previous", "--index-dir=/store"],
            vec!["s", "--previous", "--index-dir=/store", "token"],
        ] {
            let input = parse_cli_args(args).unwrap();
            assert!(matches!(
                input.retained_selection().unwrap(),
                RetainedSelection::Previous
            ));
            assert!(!input.daemon);
        }
        for args in [
            vec!["search", "q", "--previous"],
            vec![
                "search",
                "q",
                "--previous",
                "--index-dir=/store",
                "--daemon",
            ],
            vec![
                "search",
                "q",
                "--previous",
                "--index-dir=/store",
                "--daemon-socket=/d",
            ],
            vec![
                "search",
                "q",
                "--previous",
                "--index-dir=/store",
                "--recover-source=/source",
            ],
            vec![
                "search",
                "q",
                "--previous",
                "--index-dir=/store",
                "--generation=x",
            ],
            vec![
                "search",
                "q",
                "--previous",
                "--index-dir=/store",
                "--authority-receipt=x",
            ],
            vec![
                "search",
                "q",
                "--previous",
                "--previous",
                "--index-dir=/store",
            ],
            vec!["--previous=false", "--index-dir=/store"],
            vec!["watch", "--previous", "--index-dir=/store"],
        ] {
            assert!(parse_cli_args(args.clone()).is_err(), "{args:?}");
        }
        let literal = parse_cli_args(["search", "--", "--previous"]).unwrap();
        assert_eq!(literal.query.as_deref(), Some("--previous"));
        assert!(!literal.previous_generation);
    }

    #[test]
    fn authority_receipt_flags_refuse_ambiguous_or_unsupported_execution() {
        for extra in [
            vec!["--daemon"],
            vec!["--daemon-socket", "socket"],
            vec!["--stream", "--format", "json"],
            vec!["--compact"],
            vec!["--expand"],
            vec!["--fast-only"],
            vec!["--quality-only"],
            vec!["--index-dir", "other-root"],
            vec!["--recover-source", "sources"],
            vec!["--acquire-models"],
            vec!["--generation", "old"],
            vec!["--roots", "sources"],
            vec!["--watch"],
            vec!["--authority-mode", "unknown"],
            vec!["--authority-max-image-bytes", "0"],
            vec!["--authority-max-source-bytes", "-1"],
            vec!["--authority-receipt", "second.json"],
            vec![
                "--authority-current-receipt",
                "a",
                "--authority-current-receipt",
                "b",
            ],
            vec!["--authority-mode", "fast", "--authority-mode", "quality"],
        ] {
            let mut args = vec!["search", "query", "--authority-receipt", "selection.json"];
            args.extend(extra);
            assert!(parse_cli_args(args.clone()).is_err(), "{args:?}");
        }
        for args in [
            vec!["search", "query", "--authority-mode", "lexical"],
            vec![
                "search",
                "query",
                "--authority-current-receipt",
                "current.json",
            ],
            vec!["search", "query", "--authority-max-source-bytes", "4096"],
            vec!["search", "query", "--authority-max-image-bytes", "4096"],
            vec!["explain", "R1", "--authority-receipt", "selection.json"],
            vec!["index", "--authority-receipt", "selection.json"],
            vec!["serve", "--authority-receipt", "selection.json"],
            vec!["daemon", "--authority-receipt", "selection.json"],
            vec!["watch", "--authority-receipt", "selection.json"],
        ] {
            assert!(parse_cli_args(args.clone()).is_err(), "{args:?}");
        }
    }

    #[test]
    fn authority_diagnostics_accept_current_and_historical_reads_without_search_options() {
        for command in ["status", "doctor"] {
            let input = parse_cli_args([
                command,
                "--authority-receipt",
                "selected.json",
                "--authority-current-receipt",
                "head.json",
                "--authority-max-image-bytes",
                "1048576",
                "--format",
                "json",
                "--offline",
            ])
            .unwrap();
            assert!(!input.daemon);
            assert_eq!(
                input.authority_receipt,
                Some(PathBuf::from("selected.json"))
            );
            assert_eq!(
                input.authority_current_receipt,
                Some(PathBuf::from("head.json"))
            );
            assert_eq!(input.authority_max_image_bytes, Some(1_048_576));
            for extra in [
                vec!["--authority-mode", "fast"],
                vec!["--filter", "path:src"],
                vec!["--stream", "--format", "jsonl"],
                vec!["--limit", "10"],
                vec!["--explain"],
                vec!["--no-explain"],
                vec!["--rerank"],
                vec!["--ranking-priors"],
                vec!["--no-fast-only"],
                vec!["--quality-only"],
                vec!["--daemon"],
                vec!["--index-dir", "unrelated"],
                vec!["--acquire-models"],
            ] {
                let mut arguments = vec![command, "--authority-receipt", "selected.json"];
                arguments.extend(extra);
                assert!(parse_cli_args(arguments.clone()).is_err(), "{arguments:?}");
            }
        }
        let doctor = parse_cli_args([
            "doctor",
            "--authority-receipt",
            "selected.json",
            "--authority-max-source-bytes",
            "2048",
        ])
        .unwrap();
        assert_eq!(doctor.authority_max_source_bytes, Some(2048));
        assert!(
            parse_cli_args([
                "status",
                "--authority-receipt",
                "selected.json",
                "--authority-max-source-bytes",
                "2048",
            ])
            .is_err()
        );
        for command in ["status", "doctor"] {
            assert!(parse_cli_args([command, "--authority-max-image-bytes", "4096"]).is_err());
            assert!(parse_cli_args([command, "--authority-current-receipt", "head.json"]).is_err());
        }
    }

    #[test]
    fn authority_recover_selects_one_local_attempt_with_an_image_budget() {
        for format in ["table", "json", "jsonl", "toon", "csv"] {
            for equal_syntax in [false, true] {
                let mut arguments = vec!["recover", "--format", format, "--offline"];
                if equal_syntax {
                    arguments.extend([
                        "--authority-receipt=attempt.json",
                        "--authority-max-image-bytes=1048576",
                    ]);
                } else {
                    arguments.extend([
                        "--authority-receipt",
                        "attempt.json",
                        "--authority-max-image-bytes",
                        "1048576",
                    ]);
                }
                let input = parse_cli_args(arguments).unwrap();
                assert_eq!(input.command, CliCommand::Recover);
                assert!(input.authority_selection_requested());
                assert_eq!(
                    input.authority_receipt.as_deref(),
                    Some(Path::new("attempt.json"))
                );
                assert_eq!(input.authority_max_image_bytes, Some(1_048_576));
                assert!(!input.daemon);
                assert!(!input.stream);
                assert!(input.authority_current_receipt.is_none());
                assert!(input.authority_output_receipt.is_none());
                assert!(input.authority_work_dir.is_none());
                assert!(input.authority_source_high.is_none());
            }
        }
        let minimal = parse_cli_args(["recover", "--authority-receipt", "attempt.json"]).unwrap();
        assert!(minimal.authority_max_image_bytes.is_none());
    }

    #[test]
    fn authority_recover_refuses_republication_history_queries_and_legacy_recovery() {
        for extra in [
            vec!["--authority-current-receipt=current.json"],
            vec!["--authority-max-source-bytes=4096"],
            vec!["--authority-output-receipt=successor.json"],
            vec!["--authority-work-dir=work"],
            vec!["--authority-source-high=9"],
            vec!["--authority-allow-coverage-transition"],
            vec!["--authority-mode=lexical"],
            vec!["--authority-receipt=second.json"],
            vec!["--authority-max-image-bytes=0"],
            vec!["--authority-max-image-bytes=-1"],
            vec![
                "--authority-max-image-bytes=4096",
                "--authority-max-image-bytes=8192",
            ],
            vec!["--index-dir=legacy-store"],
            vec!["--generation=retained"],
            vec!["--manifest-sha256=00000000"],
            vec!["--previous"],
            vec!["--resume-file=preparation.json"],
            vec!["--apply"],
            vec!["--prepare"],
            vec!["--repair-vectors"],
            vec!["--confirm-durability"],
            vec!["--recover-source=sources"],
            vec!["--acquire-models"],
            vec!["--model=selected-model"],
            vec!["--query=query"],
            vec!["--filter=path:src"],
            vec!["--limit=10"],
            vec!["--explain"],
            vec!["--no-explain"],
            vec!["--rerank"],
            vec!["--no-rerank"],
            vec!["--ranking-priors"],
            vec!["--no-ranking-priors"],
            vec!["--fast-only"],
            vec!["--no-fast-only"],
            vec!["--quality-only"],
            vec!["--stream", "--format=jsonl"],
            vec!["--daemon"],
            vec!["--no-daemon"],
            vec!["--daemon-socket=socket"],
            vec!["--roots=sources"],
            vec!["--exclude=vendor"],
            vec!["--watch"],
            vec!["--full"],
            vec!["--complete-quality"],
            vec!["--prefix"],
            vec!["--file=batch.jsonl"],
            vec!["document-id"],
        ] {
            let mut arguments = vec!["recover", "--authority-receipt=attempt.json"];
            arguments.extend(extra);
            assert!(parse_cli_args(arguments.clone()).is_err(), "{arguments:?}");
        }
    }

    #[test]
    fn authority_recover_never_falls_back_when_receipt_is_absent_or_malformed() {
        for arguments in [
            vec!["recover"],
            vec!["recover", "--authority-max-image-bytes=4096"],
            vec!["recover", "--authority-current-receipt=current.json"],
            vec!["recover", "--authority-receipt"],
            vec!["recover", "--authority-receipt="],
            vec!["recover", "--authority-receipt", "--offline"],
            vec!["recover", "--authority-receipt", "--authority-unknown"],
            vec![
                "recover",
                "--authority-receipt",
                "--authority-max-image-bytes=4096",
            ],
        ] {
            assert!(parse_cli_args(arguments.clone()).is_err(), "{arguments:?}");
        }

        let mut input = CliInput {
            command: CliCommand::Recover,
            ..CliInput::default()
        };
        assert!(input.authority_selection_requested());
        assert!(input.validate_authority_selection().is_err());
        input.authority_receipt = Some(PathBuf::from("attempt.json"));
        input.validate_authority_selection().unwrap();

        let mut query = input.clone();
        query.query = Some("query".into());
        assert!(query.validate_authority_selection().is_err());
        let mut result = input.clone();
        result.result_id = Some("R0".into());
        assert!(result.validate_authority_selection().is_err());
        let mut deletion = input.clone();
        deletion.delete_ids = vec!["document-id".into()];
        assert!(deletion.validate_authority_selection().is_err());
        input.authority_receipt = Some(PathBuf::new());
        assert!(input.validate_authority_selection().is_err());
    }

    fn authority_repair_arguments() -> Vec<&'static str> {
        vec![
            "repair",
            "--authority-receipt=damaged.json",
            "--authority-work-dir=repair-work",
            "--authority-output-receipt=repaired.json",
            "--repair-retrieval=exact",
        ]
    }

    #[test]
    fn authority_repair_accepts_explicit_independent_retrieval_and_seeds() {
        for format in ["table", "json", "jsonl", "toon", "csv"] {
            let mut arguments = authority_repair_arguments();
            arguments.extend([
                "--format",
                format,
                "--offline",
                "--authority-max-image-bytes=1048576",
            ]);
            let input = parse_cli_args(arguments).expect("model-free native repair");
            assert_eq!(input.command, CliCommand::Repair);
            assert!(input.authority_selection_requested());
            assert_eq!(input.authority_repair_retrieval.as_deref(), Some("exact"));
            assert_eq!(
                input.authority_work_dir.as_deref(),
                Some(Path::new("repair-work"))
            );
            assert_eq!(
                input.authority_output_receipt.as_deref(),
                Some(Path::new("repaired.json"))
            );
            assert!(input.authority_repair_hnsw_seed.is_none());
            assert!(input.authority_repair_quality_hnsw_seed.is_none());
            assert!(!input.authority_repair_from_source);
            assert!(!input.daemon);
        }
        for extra in [
            vec!["--repair-retrieval=hnsw", "--repair-hnsw-seed=0"],
            vec![
                "--repair-retrieval=hnsw",
                "--repair-hnsw-seed",
                "18446744073709551615",
                "--repair-quality-retrieval=exact",
            ],
            vec![
                "--repair-retrieval=hnsw",
                "--repair-hnsw-seed=12",
                "--repair-quality-hnsw-seed=34",
            ],
            vec![
                "--repair-retrieval=exact",
                "--repair-quality-retrieval=hnsw",
                "--repair-quality-hnsw-seed=56",
            ],
        ] {
            let mut arguments = authority_repair_arguments();
            arguments.pop();
            arguments.extend(extra);
            let input = parse_cli_args(arguments.clone()).expect("explicit repair graph policy");
            input.validate_authority_selection().unwrap();
        }
    }

    #[test]
    fn authority_repair_source_requires_explicit_consent_and_bounded_input() {
        let mut arguments = authority_repair_arguments();
        arguments.extend([
            "--repair-from-source",
            "--authority-max-source-bytes=16777216",
            "--offline",
        ]);
        let input = parse_cli_args(arguments).expect("explicit bounded source repair");
        assert!(input.authority_repair_from_source);
        assert_eq!(input.authority_max_source_bytes, Some(16 * 1024 * 1024));
        assert!(input.authority_selection_requested());
        assert!(!input.acquire_models);
        input.validate_authority_selection().unwrap();

        for extra in [
            vec!["--repair-from-source=true"],
            vec!["--repair-from-source=false"],
            vec!["--repair-from-source="],
            vec!["--repair-from-source", "true"],
            vec!["--repair-from-source", "--repair-from-source"],
            vec!["--repair-from-source", "--authority-max-source-bytes=0"],
            vec!["--repair-from-source", "--authority-max-source-bytes=-1"],
            vec!["--repair-from-source", "--acquire-models"],
            vec!["--repair-from-source", "--online"],
            vec!["--repair-from-source", "--recover-source=other-source"],
            vec![
                "--repair-from-source",
                "--complete-quality",
                "--complete-fast",
            ],
            vec!["--repair-from-source", "--complete-fast"],
            vec![
                "--repair-from-source",
                "--authority-allow-coverage-transition",
            ],
        ] {
            let mut arguments = authority_repair_arguments();
            arguments.extend(extra);
            assert!(parse_cli_args(arguments.clone()).is_err(), "{arguments:?}");
        }
        for command in CliCommand::ALL_NAMES {
            if *command == "repair" || *command == "help" {
                continue;
            }
            assert!(
                parse_cli_args([*command, "--repair-from-source"]).is_err(),
                "{command}"
            );
            assert!(
                parse_cli_args([*command, "--repair-from-source=false"]).is_err(),
                "{command} must reject a valued source-repair flag"
            );
        }
        assert!(parse_cli_args(["repair", "--repair-from-source"]).is_err());
        let mut programmatic = input;
        programmatic.command = CliCommand::Recover;
        programmatic.authority_repair_retrieval = None;
        assert!(programmatic.validate_authority_selection().is_err());
        let literal = parse_cli_args(["search", "--", "--repair-from-source"]).unwrap();
        assert_eq!(literal.query.as_deref(), Some("--repair-from-source"));
        assert!(!literal.authority_selection_requested());
        let literal = parse_cli_args(["search", "--", "--repair-from-source=false"]).unwrap();
        assert_eq!(literal.query.as_deref(), Some("--repair-from-source=false"));
        assert!(!literal.authority_selection_requested());
    }

    #[test]
    fn authority_source_repair_can_explicitly_complete_quality_with_installed_models() {
        let mut arguments = authority_repair_arguments();
        arguments.extend([
            "--repair-from-source",
            "--complete-quality",
            "--no-fast-only",
            "--authority-max-source-bytes=16777216",
            "--offline",
        ]);
        let input = parse_cli_args(arguments).expect("explicit full quality source repair");
        assert_eq!(input.command, CliCommand::Repair);
        assert!(input.authority_repair_from_source && input.complete_quality);
        assert_eq!(input.overrides.fast_only, Some(false));
        assert!(input.installed_authority_models_only());
        input.validate_authority_selection().unwrap();
        input.validate_quality_completion().unwrap();

        let mut missing_consent = input.clone();
        missing_consent.authority_repair_from_source = false;
        assert!(missing_consent.validate_authority_selection().is_err());
        assert!(missing_consent.validate_quality_completion().is_err());
        let mut wrong_command = input;
        wrong_command.command = CliCommand::Recover;
        assert!(wrong_command.validate_authority_selection().is_err());
        assert!(wrong_command.validate_quality_completion().is_err());

        for extra in [
            "--max-new-quality-documents=1",
            "--complete-fast",
            "--migrate-model",
            "--authority-current-receipt=history.json",
            "--authority-source-high=9",
            "--authority-allow-coverage-transition",
            "--index-dir=other-store",
            "--fast-only",
            "--quality-only",
            "--online",
            "--acquire-models",
            "--recover-source=other-source",
            "--full",
            "--watch",
            "source-path",
        ] {
            let mut arguments = authority_repair_arguments();
            arguments.extend(["--repair-from-source", "--complete-quality", extra]);
            assert!(parse_cli_args(arguments.clone()).is_err(), "{arguments:?}");
        }
    }

    #[test]
    fn authority_repair_rejects_missing_conflicting_and_ignored_options() {
        for omitted in [
            "--authority-receipt=damaged.json",
            "--authority-work-dir=repair-work",
            "--authority-output-receipt=repaired.json",
            "--repair-retrieval=exact",
        ] {
            let arguments: Vec<_> = authority_repair_arguments()
                .into_iter()
                .filter(|argument| *argument != omitted)
                .collect();
            assert!(parse_cli_args(arguments.clone()).is_err(), "{arguments:?}");
        }
        for extra in [
            vec!["--authority-current-receipt=history.json"],
            vec!["--authority-target-receipt=ancestor.json"],
            vec!["--authority-source-high=9"],
            vec!["--authority-max-source-bytes=4096"],
            vec!["--authority-max-image-bytes=0"],
            vec!["--authority-mode=fast"],
            vec!["--authority-allow-damaged-current"],
            vec!["--authority-allow-coverage-transition"],
            vec!["--authority-replace-source"],
            vec!["--authority-mutations"],
            vec!["--repair-retrieval=exact"],
            vec!["--repair-hnsw-seed=1"],
            vec!["--repair-quality-hnsw-seed=1"],
            vec!["--repair-quality-retrieval=hnsw"],
            vec!["--repair-quality-retrieval=invalid"],
            vec![
                "--repair-quality-retrieval=exact",
                "--repair-quality-retrieval=exact",
            ],
            vec!["--index-dir=legacy"],
            vec!["--previous"],
            vec!["--file=input.jsonl"],
            vec!["--filter=path:src"],
            vec!["--limit=10"],
            vec!["--stream", "--format=jsonl"],
            vec!["--rerank"],
            vec!["--explain"],
            vec!["--ranking-priors"],
            vec!["--quality-only"],
            vec!["--fast-only"],
            vec!["--watch"],
            vec!["--watch-mode"],
            vec!["--full"],
            vec!["--complete-quality"],
            vec!["--complete-fast"],
            vec!["--max-new-quality-documents=1"],
            vec!["--recover-source=sources"],
            vec!["--acquire-models"],
            vec!["--online"],
            vec!["--daemon"],
            vec!["source-path"],
        ] {
            let mut arguments = authority_repair_arguments();
            arguments.extend(extra);
            assert!(parse_cli_args(arguments.clone()).is_err(), "{arguments:?}");
        }
        for extra in [
            vec!["--repair-retrieval=invalid"],
            vec!["--repair-retrieval=hnsw"],
            vec!["--repair-retrieval=hnsw", "--repair-hnsw-seed=-1"],
            vec!["--repair-retrieval=hnsw", "--repair-hnsw-seed=1.5"],
            vec![
                "--repair-retrieval=hnsw",
                "--repair-hnsw-seed=18446744073709551616",
            ],
            vec![
                "--repair-retrieval=hnsw",
                "--repair-hnsw-seed=1",
                "--repair-hnsw-seed=2",
            ],
            vec![
                "--repair-retrieval=hnsw",
                "--repair-hnsw-seed=1",
                "--repair-quality-hnsw-seed=2",
                "--repair-quality-hnsw-seed=3",
            ],
            vec![
                "--repair-retrieval=hnsw",
                "--repair-hnsw-seed=1",
                "--repair-quality-retrieval=exact",
                "--repair-quality-hnsw-seed=2",
            ],
            vec!["--repair-retrieval"],
            vec!["--repair-retrieval=hnsw", "--repair-hnsw-seed"],
        ] {
            let mut arguments = authority_repair_arguments();
            arguments.pop();
            arguments.extend(extra);
            assert!(parse_cli_args(arguments.clone()).is_err(), "{arguments:?}");
        }
    }

    #[test]
    fn authority_repair_cannot_be_silently_routed_to_another_operation() {
        for command in CliCommand::ALL_NAMES {
            if *command == "repair" || *command == "help" {
                continue;
            }
            let mut arguments = authority_repair_arguments();
            arguments[0] = command;
            assert!(parse_cli_args(arguments.clone()).is_err(), "{arguments:?}");
        }
        let mut input = parse_cli_args(authority_repair_arguments()).unwrap();
        input.command = CliCommand::Recover;
        assert!(input.validate_authority_selection().is_err());
        input.command = CliCommand::Repair;
        input.authority_repair_retrieval = None;
        assert!(input.validate_authority_selection().is_err());
        input.authority_repair_retrieval = Some("hnsw".into());
        assert!(input.validate_authority_selection().is_err());
        input.authority_repair_hnsw_seed = Some(0);
        input.validate_authority_selection().unwrap();
        input.authority_receipt = None;
        assert!(input.authority_selection_requested());
        assert!(input.validate_authority_selection().is_err());
        let literal = parse_cli_args(["search", "--", "--repair-retrieval=exact"]).unwrap();
        assert_eq!(literal.query.as_deref(), Some("--repair-retrieval=exact"));
        assert!(!literal.authority_selection_requested());
        assert!(parse_cli_args(["repair", "--authority-receipt", "--repair-unknown"]).is_err());
    }

    fn authority_rollback_arguments() -> Vec<&'static str> {
        vec![
            "rollback",
            "--authority-receipt=current.json",
            "--authority-target-receipt=retained.json",
            "--authority-output-receipt=rollback.json",
        ]
    }

    #[test]
    fn authority_rollback_accepts_only_explicit_receipts_and_damaged_current_consent() {
        for format in ["table", "json", "jsonl", "toon", "csv"] {
            for allow_damaged in [false, true] {
                let mut arguments = authority_rollback_arguments();
                arguments.extend(["--format", format, "--authority-max-image-bytes=1048576"]);
                if allow_damaged {
                    arguments.push("--authority-allow-damaged-current");
                }
                let input = parse_cli_args(arguments).unwrap();
                assert_eq!(input.command, CliCommand::Rollback);
                assert!(input.authority_selection_requested());
                assert_eq!(
                    input.authority_receipt.as_deref(),
                    Some(Path::new("current.json"))
                );
                assert_eq!(
                    input.authority_target_receipt.as_deref(),
                    Some(Path::new("retained.json"))
                );
                assert_eq!(
                    input.authority_output_receipt.as_deref(),
                    Some(Path::new("rollback.json"))
                );
                assert_eq!(input.authority_max_image_bytes, Some(1_048_576));
                assert_eq!(input.authority_allow_damaged_current, allow_damaged);
                assert!(input.authority_current_receipt.is_none());
                assert!(input.authority_work_dir.is_none());
                assert!(input.authority_source_high.is_none());
                assert!(!input.daemon);
                assert!(!input.stream);
            }
        }
        let separated = parse_cli_args([
            "rollback",
            "--authority-receipt",
            "current.json",
            "--authority-target-receipt",
            "retained.json",
            "--authority-output-receipt",
            "rollback.json",
            "--offline",
        ])
        .unwrap();
        assert!(separated.authority_max_image_bytes.is_none());
        assert!(!separated.authority_allow_damaged_current);
    }

    #[test]
    fn authority_rollback_refuses_missing_empty_duplicate_or_implicit_authorizations() {
        for required in [
            "--authority-receipt=",
            "--authority-target-receipt=",
            "--authority-output-receipt=",
        ] {
            let arguments = authority_rollback_arguments()
                .into_iter()
                .filter(|argument| !argument.starts_with(required))
                .map(str::to_owned)
                .collect::<Vec<_>>();
            assert!(parse_cli_args(arguments.clone()).is_err(), "{arguments:?}");
            for replacement in [required.to_owned(), format!("{required}--offline")] {
                let mut malformed = arguments.clone();
                malformed.push(replacement);
                assert!(parse_cli_args(malformed.clone()).is_err(), "{malformed:?}");
            }
        }
        assert!(parse_cli_args(["rollback"]).is_err());
        for extra in [
            vec!["--authority-receipt=other.json"],
            vec!["--authority-target-receipt=other.json"],
            vec!["--authority-output-receipt=other.json"],
            vec!["--authority-max-image-bytes=0"],
            vec!["--authority-max-image-bytes=-1"],
            vec![
                "--authority-max-image-bytes=4096",
                "--authority-max-image-bytes=8192",
            ],
            vec![
                "--authority-allow-damaged-current",
                "--authority-allow-damaged-current",
            ],
            vec!["--authority-allow-damaged-current=false"],
            vec!["--authority-allow-damaged-current=true"],
            vec!["--authority-allow-damaged-current="],
        ] {
            let mut arguments = authority_rollback_arguments();
            arguments.extend(extra);
            assert!(parse_cli_args(arguments.clone()).is_err(), "{arguments:?}");
        }
        for flag in [
            "--authority-allow-damaged-current=false",
            "--authority-allow-damaged-current=true",
        ] {
            assert!(parse_cli_args(["search", flag, "query"]).is_err());
            let literal = parse_cli_args(["search", "--", flag]).unwrap();
            assert_eq!(literal.query.as_deref(), Some(flag));
            assert!(!literal.authority_selection_requested());
        }
    }

    #[test]
    fn authority_rollback_refuses_search_deletion_and_legacy_recovery_options() {
        for extra in [
            vec!["--authority-current-receipt=other-current.json"],
            vec!["--authority-max-source-bytes=4096"],
            vec!["--authority-work-dir=work"],
            vec!["--authority-source-high=9"],
            vec!["--authority-allow-coverage-transition"],
            vec!["--authority-mode=lexical"],
            vec!["--previous"],
            vec!["--generation=old"],
            vec!["--manifest-sha256=00000000"],
            vec!["--index-dir=store"],
            vec!["--resume-file=preparation.json"],
            vec!["--apply"],
            vec!["--prepare"],
            vec!["--repair-vectors"],
            vec!["--confirm-durability"],
            vec!["--recover-source=sources"],
            vec!["--acquire-models"],
            vec!["--model=selected-model"],
            vec!["--query=query"],
            vec!["--filter=path:src"],
            vec!["--limit=10"],
            vec!["--explain"],
            vec!["--no-explain"],
            vec!["--rerank"],
            vec!["--no-rerank"],
            vec!["--ranking-priors"],
            vec!["--no-ranking-priors"],
            vec!["--fast-only"],
            vec!["--no-fast-only"],
            vec!["--quality-only"],
            vec!["--stream", "--format=jsonl"],
            vec!["--daemon"],
            vec!["--daemon-socket=socket"],
            vec!["--roots=sources"],
            vec!["--exclude=vendor"],
            vec!["--watch"],
            vec!["--full"],
            vec!["--complete-quality"],
            vec!["--prefix"],
            vec!["--file=batch.jsonl"],
            vec!["document-id"],
        ] {
            let mut arguments = authority_rollback_arguments();
            arguments.extend(extra);
            assert!(parse_cli_args(arguments.clone()).is_err(), "{arguments:?}");
        }
    }

    #[test]
    fn authority_rollback_options_require_the_native_rollback_command_even_programmatically() {
        for flag in [
            "--authority-target-receipt=retained.json",
            "--authority-allow-damaged-current",
        ] {
            for command in ["search", "status", "doctor", "recover", "delete"] {
                let mut arguments = vec![command];
                if command == "search" {
                    arguments.push("query");
                } else if command == "delete" {
                    arguments.push("document-id");
                }
                arguments.push(flag);
                assert!(parse_cli_args(arguments.clone()).is_err(), "{arguments:?}");
                arguments.push("--authority-receipt=current.json");
                assert!(parse_cli_args(arguments.clone()).is_err(), "{arguments:?}");
            }
        }
        let missing = CliInput {
            command: CliCommand::Rollback,
            ..CliInput::default()
        };
        assert!(missing.authority_selection_requested());
        assert!(missing.validate_authority_selection().is_err());
        let valid = parse_cli_args(authority_rollback_arguments()).unwrap();
        for name in CliCommand::ALL_NAMES {
            let command = parse_command(name).unwrap();
            if command != CliCommand::Rollback {
                let mut other = valid.clone();
                other.command = command;
                assert!(other.validate_authority_selection().is_err(), "{name}");
            }
        }
        let mut query = valid.clone();
        query.query = Some("query".into());
        assert!(query.validate_authority_selection().is_err());
        let mut deletion = valid.clone();
        deletion.delete_ids = vec!["document-id".into()];
        assert!(deletion.validate_authority_selection().is_err());
        let mut empty_target = valid;
        empty_target.authority_target_receipt = Some(PathBuf::new());
        assert!(empty_target.validate_authority_selection().is_err());
    }

    fn authority_append_arguments() -> Vec<&'static str> {
        vec![
            "append-batch",
            "--authority-receipt=current.json",
            "--authority-output-receipt=appended.json",
            "--authority-work-dir=append-work",
            "--authority-source-high=9",
        ]
    }

    #[test]
    fn authority_export_requires_one_receipt_and_a_complete_jsonl_output() {
        let export = parse_cli_args([
            "export",
            "--authority-receipt",
            "previous.json",
            "--authority-current-receipt",
            "current.json",
            "--format",
            "jsonl",
        ])
        .unwrap();
        assert_eq!(export.command, CliCommand::Export);
        assert_eq!(
            export.authority_receipt,
            Some(PathBuf::from("previous.json"))
        );
        assert_eq!(
            export.authority_current_receipt,
            Some(PathBuf::from("current.json"))
        );
        assert!(parse_cli_args(["export"]).is_err());
        for extra in [
            ["--format", "json"],
            ["--filter", "lang:rust"],
            ["--authority-receipt", "duplicate.json"],
            ["--authority-output-receipt", "unrelated.json"],
        ] {
            let args = ["export", "--authority-receipt", "current.json"];
            assert!(
                parse_cli_args(args.into_iter().chain(extra)).is_err(),
                "{extra:?}"
            );
        }
    }

    #[test]
    fn authority_export_parses_exclusive_id_and_bounded_limit() {
        let base = ["export", "--authority-receipt=current.json"];
        let complete = parse_cli_args(base).unwrap();
        assert!(complete.authority_export_after_id.is_none());
        assert!(complete.overrides.limit.is_none());
        for flags in [
            vec!["--after-id", "--format=jsonl", "--limit=100000"],
            vec!["--after-id=--format=jsonl", "-l", "100000"],
        ] {
            let input = parse_cli_args(base.into_iter().chain(flags)).unwrap();
            assert_eq!(
                input.authority_export_after_id.as_deref(),
                Some("--format=jsonl")
            );
            assert_eq!(input.overrides.limit, Some(MAX_EXPORT_PAGE_DOCUMENTS));
            assert!(!input.format_explicit);
        }
        for flags in [
            vec!["--after-id"],
            vec!["--after-id= "],
            vec!["--after-id", "a", "--after-id=b"],
            vec!["--limit=0"],
            vec!["--limit=100001"],
            vec!["--limit=all"],
            vec!["--limit=2", "-l", "2"],
        ] {
            assert!(
                parse_cli_args(base.into_iter().chain(flags.clone())).is_err(),
                "{flags:?}"
            );
        }
        assert!(parse_cli_args(["search", "q", "--after-id=doc"]).is_err());
    }

    #[test]
    fn authority_fetch_parses_one_literal_window_and_refuses_conflicting_flags() {
        let base = [
            "fetch",
            "--authority-receipt=current.json",
            "--doc-id",
            "./nested/id",
        ];
        let input = parse_cli_args(base.into_iter().chain([
            "--offset-bytes=4",
            "--max-bytes=8",
            "--include-metadata",
            "--format=jsonl",
        ]))
        .unwrap();
        assert_eq!(input.command, CliCommand::Fetch);
        assert_eq!(input.format, OutputFormat::Jsonl);
        assert_eq!(
            input.authority_fetch.unwrap(),
            NativeSourceWindow::new("./nested/id".to_owned(), 4, 8, true).unwrap()
        );
        assert_eq!(parse_cli_args(base).unwrap().format, OutputFormat::Json);
        for id_args in [
            vec!["--doc-id", "--format=jsonl"],
            vec!["--doc-id=--format=jsonl"],
            vec!["--config", "--doc-id", "--doc-id", "--format=jsonl"],
        ] {
            let args = ["fetch", "--authority-receipt=current.json"].into_iter();
            let input = parse_cli_args(args.chain(id_args)).unwrap();
            assert_eq!(input.authority_fetch.unwrap().doc_id(), "--format=jsonl");
            assert_eq!(input.format, OutputFormat::Json);
        }
        for extra in [
            ["--offset-bytes=-1"].as_slice(),
            &["--max-bytes=3"],
            &["--max-bytes=65537"],
            &["--doc-id=extra"],
            &["--include-metadata=true"],
            &["--include-metadata", "--include-metadata"],
            &["--format=csv"],
            &["--filter=path:src"],
            &["--no-fast-only"],
            &["--complete-quality"],
            &["--authority-output-receipt=unrelated.json"],
        ] {
            assert!(
                parse_cli_args(base.into_iter().chain(extra.iter().copied())).is_err(),
                "{extra:?}"
            );
        }
        assert!(parse_cli_args(["fetch", "--doc-id=requires-receipt"]).is_err());
        assert!(parse_cli_args(["fetch", "--authority-receipt=current.json"]).is_err());
        assert!(parse_cli_args(["search", "query", "--doc-id=unrelated"]).is_err());
    }

    #[test]
    fn authority_append_accepts_bounded_local_file_or_stdin_input() {
        for format in ["table", "json", "jsonl", "toon", "csv"] {
            for file in [None, Some("documents.jsonl")] {
                let mut arguments = authority_append_arguments();
                arguments.extend([
                    "--format",
                    format,
                    "--authority-max-image-bytes=1048576",
                    "--authority-max-source-bytes=4096",
                    "--offline",
                ]);
                if let Some(file) = file {
                    arguments.extend(["--file", file]);
                }
                let input = parse_cli_args(arguments).unwrap();
                assert_eq!(input.command, CliCommand::AppendBatch);
                assert!(input.authority_selection_requested());
                assert_eq!(
                    input.authority_receipt.as_deref(),
                    Some(Path::new("current.json"))
                );
                assert_eq!(
                    input.authority_output_receipt.as_deref(),
                    Some(Path::new("appended.json"))
                );
                assert_eq!(
                    input.authority_work_dir.as_deref(),
                    Some(Path::new("append-work"))
                );
                assert_eq!(input.authority_source_high, Some(9));
                assert_eq!(input.authority_max_image_bytes, Some(1_048_576));
                assert_eq!(input.authority_max_source_bytes, Some(4096));
                assert_eq!(input.input_file.as_deref(), file.map(Path::new));
                assert!(!input.daemon);
                assert!(!input.stream);
                assert!(!input.authority_replace_source);
                assert!(!input.authority_allow_coverage_transition);
                assert!(input.delete_ids.is_empty());
            }
        }
        for high in ["0", "18446744073709551615"] {
            let input = parse_cli_args([
                "append",
                "--authority-receipt",
                "current.json",
                "--authority-output-receipt",
                "appended.json",
                "--authority-work-dir",
                "append-work",
                "--authority-source-high",
                high,
                "--file=documents.jsonl",
            ])
            .unwrap();
            assert_eq!(
                input.authority_source_high,
                Some(high.parse::<u64>().unwrap())
            );
            assert_eq!(
                input.input_file.as_deref(),
                Some(Path::new("documents.jsonl"))
            );
        }
    }

    #[test]
    fn authority_append_requires_complete_unique_publication_and_input_paths() {
        for required in [
            "--authority-receipt=",
            "--authority-output-receipt=",
            "--authority-work-dir=",
            "--authority-source-high=",
        ] {
            let arguments = authority_append_arguments()
                .into_iter()
                .filter(|argument| !argument.starts_with(required))
                .map(str::to_owned)
                .collect::<Vec<_>>();
            assert!(parse_cli_args(arguments.clone()).is_err(), "{arguments:?}");
            let mut empty = arguments;
            empty.push(required.to_owned());
            assert!(parse_cli_args(empty.clone()).is_err(), "{empty:?}");
        }
        for extra in [
            vec!["--authority-receipt=other.json"],
            vec!["--authority-output-receipt=other.json"],
            vec!["--authority-work-dir=other-work"],
            vec!["--authority-source-high=10"],
            vec!["--authority-max-image-bytes=0"],
            vec!["--authority-max-source-bytes=0"],
            vec![
                "--authority-max-source-bytes=4096",
                "--authority-max-source-bytes=8192",
            ],
            vec!["--file"],
            vec!["--file="],
            vec!["--file", "--offline"],
            vec!["--file", "--authority-unknown"],
            vec!["--file=one.jsonl", "--file=two.jsonl"],
        ] {
            let mut arguments = authority_append_arguments();
            arguments.extend(extra);
            assert!(parse_cli_args(arguments.clone()).is_err(), "{arguments:?}");
        }
        let mut early_files = vec!["append-batch", "--file=one.jsonl", "--file=two.jsonl"];
        early_files.extend(authority_append_arguments().into_iter().skip(1));
        assert!(parse_cli_args(early_files).is_err());
        assert!(
            parse_cli_args([
                "append-batch",
                "--authority-receipt",
                "--authority-output-receipt=out.json",
                "--authority-work-dir=work",
                "--authority-source-high=9",
            ])
            .is_err()
        );
    }

    #[test]
    fn authority_append_refuses_history_topology_changes_and_unrelated_mutations() {
        for extra in [
            vec!["--authority-current-receipt=head.json"],
            vec!["--authority-target-receipt=target.json"],
            vec!["--authority-allow-damaged-current"],
            vec!["--authority-allow-coverage-transition"],
            vec!["--authority-mode=fast"],
            vec!["--previous"],
            vec!["--generation=old"],
            vec!["--manifest-sha256=00000000"],
            vec!["--index-dir=legacy-store"],
            vec!["--online"],
            vec!["--acquire-models"],
            vec!["--model=selected-model"],
            vec!["--recover-source=sources"],
            vec!["--filter=path:src"],
            vec!["--limit=10"],
            vec!["--explain"],
            vec!["--no-explain"],
            vec!["--rerank"],
            vec!["--no-rerank"],
            vec!["--ranking-priors"],
            vec!["--no-ranking-priors"],
            vec!["--fast-only"],
            vec!["--no-fast-only"],
            vec!["--quality-only"],
            vec!["--stream", "--format=jsonl"],
            vec!["--daemon"],
            vec!["--daemon-socket=socket"],
            vec!["--roots=sources"],
            vec!["--exclude=vendor"],
            vec!["--watch"],
            vec!["--full"],
            vec!["--complete-quality"],
            vec!["--prefix"],
            vec!["document-id"],
        ] {
            let mut arguments = authority_append_arguments();
            arguments.extend(extra);
            assert!(parse_cli_args(arguments.clone()).is_err(), "{arguments:?}");
        }
    }

    #[test]
    fn authority_append_options_never_fall_back_to_legacy_and_validate_direct_inputs() {
        for flag in [
            "--authority-output-receipt=out.json",
            "--authority-work-dir=work",
            "--authority-source-high=9",
            "--authority-max-image-bytes=4096",
            "--authority-max-source-bytes=4096",
        ] {
            assert!(parse_cli_args(["append-batch", "--file=batch.jsonl", flag]).is_err());
        }
        let legacy = parse_cli_args(["append-batch", "--file=batch.jsonl"]).unwrap();
        assert!(!legacy.authority_selection_requested());
        assert_eq!(legacy.input_file.as_deref(), Some(Path::new("batch.jsonl")));
        let valid = parse_cli_args(authority_append_arguments()).unwrap();
        let mut query = valid.clone();
        query.query = Some("query".into());
        assert!(query.validate_authority_selection().is_err());
        let mut deletion = valid.clone();
        deletion.delete_ids = vec!["document-id".into()];
        assert!(deletion.validate_authority_selection().is_err());
        let mut empty_file = valid.clone();
        empty_file.input_file = Some(PathBuf::new());
        assert!(empty_file.validate_authority_selection().is_err());
        let mut online = valid;
        online.overrides.offline = Some(false);
        assert!(online.validate_authority_selection().is_err());
    }

    #[test]
    fn mixed_authority_updates_require_explicit_mutation_mode() {
        let mut args = authority_append_arguments();
        args.extend([
            "--authority-mutations",
            "--authority-allow-coverage-transition",
        ]);
        let parsed = parse_cli_args(args.clone()).unwrap();
        assert!(parsed.authority_mutations && parsed.authority_allow_coverage_transition);
        for conflict in ["--authority-mutations", "--authority-replace-source"] {
            let mut invalid = args.clone();
            invalid.push(conflict);
            assert!(parse_cli_args(invalid).is_err());
        }
        assert!(parse_cli_args(["append-batch", "--authority-mutations"]).is_err());
        for invalid in [
            "--authority-mutations=false",
            "--authority-mutations=true",
            "--authority-mutations=",
        ] {
            let mut args = authority_append_arguments();
            args.push(invalid);
            assert!(parse_cli_args(args).is_err());
        }
        let mut args = authority_delete_arguments();
        args.push("--authority-mutations");
        assert!(parse_cli_args(args).is_err());
    }

    #[test]
    fn authority_source_replacement_accepts_file_stdin_and_explicit_coverage_consent() {
        for format in ["table", "json", "jsonl", "toon", "csv"] {
            for file in [None, Some("inventory.jsonl")] {
                for allow_transition in [false, true] {
                    let mut arguments = authority_append_arguments();
                    arguments.extend([
                        "--authority-replace-source",
                        "--format",
                        format,
                        "--authority-max-image-bytes=1048576",
                        "--authority-max-source-bytes=4096",
                    ]);
                    if let Some(file) = file {
                        arguments.extend(["--file", file]);
                    }
                    if allow_transition {
                        arguments.push("--authority-allow-coverage-transition");
                    }
                    let input = parse_cli_args(arguments).unwrap();
                    assert_eq!(input.command, CliCommand::AppendBatch);
                    assert!(input.authority_selection_requested());
                    assert!(input.authority_replace_source);
                    assert_eq!(input.authority_allow_coverage_transition, allow_transition);
                    assert_eq!(input.input_file.as_deref(), file.map(Path::new));
                    assert_eq!(input.authority_max_image_bytes, Some(1_048_576));
                    assert_eq!(input.authority_max_source_bytes, Some(4096));
                    assert!(!input.daemon);
                    assert!(!input.stream);
                }
            }
        }
    }

    #[test]
    fn authority_source_replacement_requires_complete_explicit_publication_selection() {
        for required in [
            "--authority-receipt=",
            "--authority-output-receipt=",
            "--authority-work-dir=",
            "--authority-source-high=",
        ] {
            let mut arguments: Vec<_> = authority_append_arguments()
                .into_iter()
                .filter(|argument| !argument.starts_with(required))
                .collect();
            arguments.push("--authority-replace-source");
            assert!(parse_cli_args(arguments.clone()).is_err(), "{arguments:?}");
        }
        assert!(parse_cli_args(["append-batch", "--authority-replace-source"]).is_err());
        assert!(
            parse_cli_args([
                "append-batch",
                "--file=inventory.jsonl",
                "--authority-replace-source",
                "--authority-allow-coverage-transition",
            ])
            .is_err()
        );
        let missing = CliInput {
            command: CliCommand::AppendBatch,
            authority_replace_source: true,
            ..CliInput::default()
        };
        assert!(missing.authority_selection_requested());
        assert!(missing.validate_authority_selection().is_err());

        let mut valid = parse_cli_args(authority_append_arguments()).unwrap();
        valid.authority_replace_source = true;
        valid.authority_allow_coverage_transition = true;
        assert!(valid.validate_authority_selection().is_ok());
        valid.authority_replace_source = false;
        assert!(valid.validate_authority_selection().is_err());
    }

    #[test]
    fn authority_source_replacement_consent_is_bare_unique_and_never_a_search_query() {
        for extra in [
            vec!["--authority-replace-source", "--authority-replace-source"],
            vec!["--authority-replace-source=true"],
            vec!["--authority-replace-source=false"],
            vec!["--authority-replace-source="],
            vec!["--authority-replace-source", "false"],
            vec![
                "--authority-replace-source",
                "--authority-allow-coverage-transition",
                "--authority-allow-coverage-transition",
            ],
            vec![
                "--authority-replace-source",
                "--authority-allow-coverage-transition=false",
            ],
        ] {
            let mut arguments = authority_append_arguments();
            arguments.extend(extra);
            assert!(parse_cli_args(arguments.clone()).is_err(), "{arguments:?}");
        }
        for flag in [
            "--authority-replace-source",
            "--authority-replace-source=true",
            "--authority-replace-source=false",
            "--authority-replace-source=",
        ] {
            assert!(parse_cli_args([flag]).is_err(), "{flag}");
            assert!(parse_cli_args(["search", flag, "query"]).is_err(), "{flag}");
            let literal = parse_cli_args(["search", "--", flag]).unwrap();
            assert_eq!(literal.query.as_deref(), Some(flag));
            assert!(!literal.authority_replace_source);
            assert!(!literal.authority_selection_requested());
        }
    }

    #[test]
    fn authority_source_replacement_is_scoped_to_append_even_for_direct_inputs() {
        for name in CliCommand::ALL_NAMES {
            let command = parse_command(name).unwrap();
            if command == CliCommand::AppendBatch {
                continue;
            }
            let invalid = CliInput {
                command,
                authority_receipt: Some(PathBuf::from("current.json")),
                authority_replace_source: true,
                ..CliInput::default()
            };
            assert!(invalid.validate_authority_selection().is_err(), "{name}");
        }
        for mut arguments in [
            vec!["search", "query", "--authority-receipt=current.json"],
            vec!["status", "--authority-receipt=current.json"],
            vec!["doctor", "--authority-receipt=current.json"],
            vec!["recover", "--authority-receipt=current.json"],
            authority_rollback_arguments(),
            authority_delete_arguments(),
        ] {
            arguments.push("--authority-replace-source");
            assert!(parse_cli_args(arguments.clone()).is_err(), "{arguments:?}");
        }
        let legacy = parse_cli_args(["append-batch", "--file=inventory.jsonl"]).unwrap();
        assert!(!legacy.authority_replace_source);
        assert!(!legacy.authority_selection_requested());
    }

    fn authority_delete_arguments() -> Vec<&'static str> {
        vec![
            "delete",
            "document-id",
            "--authority-receipt",
            "selected.json",
            "--authority-output-receipt",
            "next.json",
            "--authority-work-dir",
            "new-work",
            "--authority-source-high",
            "9",
        ]
    }

    #[test]
    fn authority_delete_accepts_new_destinations_and_full_u64_checkpoints() {
        let input = parse_cli_args(authority_delete_arguments()).unwrap();
        assert_eq!(input.command, CliCommand::Delete);
        assert_eq!(input.delete_ids, ["document-id"]);
        assert_eq!(input.authority_source_high, Some(9));
        assert!(input.authority_selection_requested());
        assert!(!input.authority_allow_coverage_transition);
        assert!(!input.daemon);
        for high in ["0", "18446744073709551615"] {
            let input = parse_cli_args([
                "del",
                "src/",
                "src/readme",
                "--authority-receipt=selected.json",
                "--authority-output-receipt=next.json",
                "--authority-work-dir=new-work",
                "--authority-source-high",
                high,
                "--authority-allow-coverage-transition",
                "--authority-max-image-bytes=1048576",
                "--authority-max-source-bytes=4096",
                "--prefix",
                "--format=json",
                "--offline",
            ])
            .unwrap();
            assert_eq!(
                input.authority_receipt.as_deref(),
                Some(Path::new("selected.json"))
            );
            assert_eq!(
                input.authority_output_receipt.as_deref(),
                Some(Path::new("next.json"))
            );
            assert_eq!(
                input.authority_work_dir.as_deref(),
                Some(Path::new("new-work"))
            );
            assert_eq!(
                input.authority_source_high,
                Some(high.parse::<u64>().unwrap())
            );
            assert!(input.authority_allow_coverage_transition);
            assert!(input.delete_prefix);
            assert_eq!(input.delete_ids, ["src/", "src/readme"]);
            assert_eq!(input.authority_max_image_bytes, Some(1_048_576));
            assert_eq!(input.authority_max_source_bytes, Some(4096));
            assert_eq!(input.format, OutputFormat::Json);
            assert!(!input.daemon);
        }
        let mut equals = authority_delete_arguments();
        equals.truncate(8);
        equals.push("--authority-source-high=9");
        assert_eq!(
            parse_cli_args(equals).unwrap().authority_source_high,
            Some(9)
        );
    }

    #[test]
    fn authority_delete_rejects_missing_duplicate_and_malformed_publication_options() {
        for offset in [2, 4, 6, 8] {
            let mut arguments = authority_delete_arguments();
            let _ = arguments.drain(offset..offset + 2);
            assert!(parse_cli_args(arguments.clone()).is_err(), "{arguments:?}");
        }
        let mut without_ids = authority_delete_arguments();
        without_ids.remove(1);
        assert!(parse_cli_args(without_ids).is_err());
        for offset in [3, 5, 7] {
            let mut arguments = authority_delete_arguments();
            arguments[offset] = "";
            assert!(parse_cli_args(arguments.clone()).is_err(), "{arguments:?}");
        }
        for offset in [5, 7] {
            let mut arguments = authority_delete_arguments();
            arguments[offset] = "--quiet";
            assert!(parse_cli_args(arguments.clone()).is_err(), "{arguments:?}");
        }
        for high in ["", "-1", "18446744073709551616", "1.5", "not-a-number"] {
            let mut arguments = authority_delete_arguments();
            arguments[9] = high;
            assert!(parse_cli_args(arguments.clone()).is_err(), "{arguments:?}");
        }
        for extra in [
            vec!["--authority-receipt=selected.json"],
            vec!["--authority-output-receipt=next.json"],
            vec!["--authority-work-dir", "another-work"],
            vec!["--authority-source-high=9"],
            vec!["--authority-source-high", "10"],
            vec!["--authority-output-receipt"],
            vec!["--authority-work-dir"],
            vec!["--authority-source-high"],
            vec![
                "--authority-allow-coverage-transition",
                "--authority-allow-coverage-transition",
            ],
            vec!["--authority-allow-coverage-transition=false"],
            vec!["--authority-allow-coverage-transition=true"],
            vec!["--authority-allow-coverage-transition="],
        ] {
            let mut arguments = authority_delete_arguments();
            arguments.extend(extra);
            assert!(parse_cli_args(arguments.clone()).is_err(), "{arguments:?}");
        }
        for consent in [
            "--authority-allow-coverage-transition=false",
            "--authority-allow-coverage-transition=true",
        ] {
            assert!(parse_cli_args(["search", consent, "query"]).is_err());
            let literal = parse_cli_args(["search", "--", consent]).unwrap();
            assert_eq!(literal.query.as_deref(), Some(consent));
            assert!(!literal.authority_selection_requested());
        }
    }

    #[test]
    fn authority_delete_refuses_history_query_and_unrelated_mutation_flags() {
        for extra in [
            vec!["--authority-current-receipt=head.json"],
            vec!["--authority-mode=lexical"],
            vec!["--filter=path:src"],
            vec!["--stream", "--format=jsonl"],
            vec!["--limit=all"],
            vec!["--explain"],
            vec!["--no-explain"],
            vec!["--rerank"],
            vec!["--no-rerank"],
            vec!["--ranking-priors"],
            vec!["--no-ranking-priors"],
            vec!["--fast-only"],
            vec!["--no-fast-only"],
            vec!["--quality-only"],
            vec!["--index-dir=legacy"],
            vec!["--previous"],
            vec!["--generation=other"],
            vec!["--daemon"],
            vec!["--daemon-socket=socket"],
            vec!["--watch"],
            vec!["--full"],
            vec!["--complete-quality"],
            vec!["--roots=sources"],
            vec!["--exclude=generated"],
            vec!["--upgrade-reuse=same-executable"],
            vec!["--watch-mode"],
            vec!["--no-watch-mode"],
            vec!["--recover-source=sources"],
            vec!["--acquire-models"],
            vec!["--expand"],
            vec!["--compact"],
        ] {
            let mut arguments = authority_delete_arguments();
            arguments.extend(extra);
            assert!(parse_cli_args(arguments.clone()).is_err(), "{arguments:?}");
        }
        let input = parse_cli_args(authority_delete_arguments()).unwrap();
        let mut query = input.clone();
        query.query = Some("a library caller cannot supply a query".into());
        assert!(query.validate_authority_selection().is_err());
        let mut result = input;
        result.result_id = Some("R1".into());
        assert!(result.validate_authority_selection().is_err());
    }

    #[test]
    fn authority_delete_options_cannot_fall_back_to_legacy_or_another_command() {
        for extra in [
            vec!["--authority-output-receipt=next.json"],
            vec!["--authority-work-dir=new-work"],
            vec!["--authority-source-high=0"],
            vec!["--authority-allow-coverage-transition"],
        ] {
            let mut without_receipt = vec!["delete", "document-id"];
            without_receipt.extend(extra.iter().copied());
            assert!(
                matches!(
                    parse_cli_args(without_receipt),
                    Err(SearchError::InvalidConfig { field, reason, .. })
                        if field == "cli.authority_receipt"
                            && reason.contains("require --authority-receipt")
                ),
                "{extra:?}"
            );
            for command in [
                "search", "status", "doctor", "index", "watch", "serve", "daemon",
            ] {
                let mut arguments = vec![command];
                if command == "search" {
                    arguments.push("query");
                }
                arguments.push("--authority-receipt=selected.json");
                arguments.extend(extra.iter().copied());
                assert!(parse_cli_args(arguments.clone()).is_err(), "{arguments:?}");
            }
        }
        let input = parse_cli_args(authority_delete_arguments()).unwrap();
        for name in CliCommand::ALL_NAMES {
            let command = parse_command(name).unwrap();
            if command != CliCommand::Delete {
                let mut other = input.clone();
                other.command = command;
                assert!(other.validate_authority_selection().is_err(), "{name}");
            }
        }
        let legacy = parse_cli_args(["delete", "document-id", "--prefix"]).unwrap();
        assert!(!legacy.authority_selection_requested());
        assert!(legacy.delete_prefix);
        assert_eq!(legacy.delete_ids, ["document-id"]);
    }

    #[test]
    fn quality_timeout_is_independent_of_search_mode_and_reranking() {
        let search = parse_cli_args(["search", "--quality-timeout-ms=50", "--", "topic"]).unwrap();
        assert_eq!(search.overrides.quality_timeout_ms, Some(50));
        assert_eq!(search.overrides.rerank_timeout_ms, None);
        assert_eq!(search.overrides.rerank, None);
        assert!(!search.quality_only);
        let serve = parse_cli_args([
            "serve",
            "--quality-timeout-ms",
            "120001",
            "--rerank-timeout-ms=6000",
        ])
        .unwrap();
        assert_eq!(serve.overrides.quality_timeout_ms, Some(120_001));
        assert_eq!(serve.overrides.rerank_timeout_ms, Some(6_000));
        let literal = parse_cli_args(["search", "--", "--quality-timeout-ms=50"]).unwrap();
        assert_eq!(literal.query.as_deref(), Some("--quality-timeout-ms=50"));
        assert_eq!(literal.overrides.quality_timeout_ms, None);
    }

    #[test]
    fn quality_timeout_rejects_invalid_or_ambiguous_flags() {
        for args in [
            vec!["search", "topic", "--quality-timeout-ms"],
            vec!["serve", "--quality-timeout-ms=49"],
            vec!["serve", "--quality-timeout-ms=18446744073709551616"],
            vec!["serve", "--quality-timeout-ms=-50"],
            vec!["search", "topic", "--quality-timeout-ms=5s"],
            vec!["serve", "--quality-timeout-ms="],
            vec![
                "serve",
                "--quality-timeout-ms=500",
                "--quality-timeout-ms",
                "900",
            ],
            vec!["index", "src", "--quality-timeout-ms=500"],
        ] {
            let err = parse_cli_args(args).unwrap_err();
            let output = crate::output_schema::output_error_from(&err);
            assert!(output.message.contains("--quality-timeout-ms"), "{err}");
            let suggestion = output.suggestion.unwrap();
            assert!(suggestion.contains("fsfs help"), "{suggestion}");
            assert!(!suggestion.contains("config.toml"), "{suggestion}");
        }
    }

    #[test]
    fn rerank_timeout_accepts_both_forms_without_enabling_the_stage() {
        let parsed = parse_cli_args(["search", "--rerank-timeout-ms=50", "--", "topic"]).unwrap();
        assert_eq!(parsed.query.as_deref(), Some("topic"));
        assert_eq!(parsed.overrides.rerank_timeout_ms, Some(50));
        assert_eq!(parsed.overrides.rerank, None);
        let serve = parse_cli_args(["serve", "--rerank-timeout-ms", "120000", "--rerank"]).unwrap();
        assert_eq!(serve.overrides.rerank_timeout_ms, Some(120_000));
        assert_eq!(serve.overrides.rerank, Some(true));
        let literal = parse_cli_args(["search", "--", "--rerank-timeout-ms=50"]).unwrap();
        assert_eq!(literal.query.as_deref(), Some("--rerank-timeout-ms=50"));
        assert_eq!(literal.overrides.rerank_timeout_ms, None);
    }

    #[test]
    fn rerank_timeout_rejects_invalid_or_ambiguous_flags() {
        for args in [
            vec!["search", "topic", "--rerank-timeout-ms"],
            vec!["search", "topic", "--rerank-timeout-ms=49"],
            vec!["serve", "--rerank-timeout-ms=120001"],
            vec!["serve", "--rerank-timeout-ms=5s"],
            vec!["serve", "--rerank-timeout-ms="],
            vec!["search", "topic", "--rerank-timeout-ms=-500"],
            vec![
                "serve",
                "--rerank-timeout-ms=300",
                "--rerank-timeout-ms=500",
            ],
            vec!["index", "src", "--rerank-timeout-ms=500"],
        ] {
            let err = parse_cli_args(args).unwrap_err();
            let output = crate::output_schema::output_error_from(&err);
            assert!(output.message.contains("--rerank-timeout-ms"), "{err}");
            let suggestion = output.suggestion.unwrap();
            assert!(suggestion.contains("fsfs help"), "{suggestion}");
            assert!(!suggestion.contains("config.toml"), "{suggestion}");
        }
    }

    #[test]
    fn retained_selection_preserves_search_policy_and_uses_local_transport() {
        let id = format!("g-{}-{}-{}", "1".repeat(32), "2".repeat(8), "3".repeat(16));
        let digest = "a".repeat(64);
        let input = parse_cli_args([
            "search",
            "original query",
            "--generation",
            &id,
            "--manifest-sha256",
            &digest,
            "--index-dir",
            "/store",
            "--quality-only",
            "--quality-timeout-ms=3000",
            "--filter=path:src",
            "--rerank",
            "--rerank-timeout-ms=7000",
            "--ranking-priors",
            "--explain",
            "--stream",
            "--format=toon",
        ])
        .unwrap();
        assert_eq!(input.generation_id.as_deref(), Some(id.as_str()));
        assert_eq!(
            input.generation_manifest_sha256.as_deref(),
            Some(digest.as_str())
        );
        assert_eq!(input.filter.as_deref(), Some("path:src"));
        assert_eq!(input.overrides.rerank, Some(true));
        assert_eq!(input.overrides.quality_timeout_ms, Some(3_000));
        assert_eq!(input.overrides.rerank_timeout_ms, Some(7_000));
        assert_eq!(input.overrides.ranking_priors, Some(true));
        assert_eq!(input.overrides.explain, Some(true));
        assert!(input.quality_only);
        assert!(input.stream);
        assert!(!input.daemon);
        let explain = parse_cli_args([
            "explain",
            "R0",
            "--generation",
            &id,
            "--manifest-sha256",
            &digest,
            "--index-dir",
            "/store",
        ])
        .unwrap();
        assert_eq!(explain.command, CliCommand::Explain);
        assert!(!explain.daemon);
        let literal = parse_cli_args(["search", "--", "--generation"]).unwrap();
        assert_eq!(literal.query.as_deref(), Some("--generation"));
        assert!(literal.generation_id.is_none());
    }

    #[test]
    fn retained_selection_rejects_ambiguous_receipts_and_incompatible_commands() {
        let id = format!("g-{}-{}-{}", "1".repeat(32), "2".repeat(8), "3".repeat(16));
        let digest = "a".repeat(64);
        let valid = vec![
            "search",
            "query",
            "--index-dir",
            "/store",
            "--generation",
            &id,
            "--manifest-sha256",
            &digest,
        ];
        for suffix in [
            vec!["--daemon"],
            vec!["--daemon-socket", "/socket"],
            vec!["--recover-source", "/source"],
            vec!["--acquire-models"],
            vec!["--generation", &id],
            vec!["--manifest-sha256", &digest],
        ] {
            let mut args = valid.clone();
            args.extend(suffix);
            assert!(parse_cli_args(args).is_err());
        }
        for args in [
            vec![
                "search",
                "query",
                "--generation",
                &id,
                "--index-dir",
                "/store",
            ],
            vec![
                "search",
                "query",
                "--manifest-sha256",
                &digest,
                "--index-dir",
                "/store",
            ],
            vec![
                "search",
                "query",
                "--generation",
                &id,
                "--manifest-sha256",
                &digest,
            ],
            vec![
                "search",
                "query",
                "--generation",
                "../untrusted",
                "--manifest-sha256",
                &digest,
                "--index-dir",
                "/store",
            ],
            vec![
                "index",
                "--generation",
                &id,
                "--manifest-sha256",
                &digest,
                "--index-dir",
                "/store",
            ],
            vec![
                "status",
                "--generation",
                &id,
                "--manifest-sha256",
                &digest,
                "--index-dir",
                "/store",
            ],
        ] {
            assert!(parse_cli_args(args).is_err());
        }
    }

    #[test]
    fn search_recovery_preserves_search_flags_and_selects_local_transport() {
        let input = parse_cli_args([
            "search",
            "original query",
            "--recover-source=/sources",
            "--index-dir=/store",
            "--filter=path:src",
            "--limit=all",
            "--quality-only",
            "--ranking-priors",
            "--rerank",
            "--explain",
            "--format=toon",
            "--stream",
        ])
        .unwrap();
        assert_eq!(input.recover_source.as_deref(), Some(Path::new("/sources")));
        assert!(!input.acquire_models);
        assert_eq!(input.index_dir.as_deref(), Some(Path::new("/store")));
        assert_eq!(input.query.as_deref(), Some("original query"));
        assert_eq!(input.filter.as_deref(), Some("path:src"));
        assert_eq!(input.overrides.limit, Some(usize::MAX));
        assert_eq!(input.overrides.ranking_priors, Some(true));
        assert_eq!(input.overrides.rerank, Some(true));
        assert_eq!(input.overrides.explain, Some(true));
        assert!(input.quality_only);
        assert!(input.stream);
        assert_eq!(input.format, OutputFormat::Toon);
        assert!(!input.daemon);
        assert!(input.target_path.is_none());
    }

    #[test]
    fn recovery_model_acquisition_is_explicit_and_preserves_search_policy() {
        for modifiers in [vec![], vec!["--online"], vec!["--offline", "--online"]] {
            let mut arguments = vec![
                "search",
                "--acquire-models",
                "original query",
                "--recover-source=/sources",
                "--index-dir=/store",
                "--quality-only",
                "--filter=path:src ext:rs",
                "--limit=all",
                "--rerank",
                "--stream",
                "--format=jsonl",
            ];
            arguments.extend(modifiers);
            let input = parse_cli_args(arguments).unwrap();
            assert!(input.acquire_models);
            assert!(!input.daemon);
            assert!(input.quality_only);
            assert_eq!(input.query.as_deref(), Some("original query"));
            assert_eq!(input.filter.as_deref(), Some("path:src ext:rs"));
            assert_eq!(input.overrides.limit, Some(usize::MAX));
            assert_eq!(input.overrides.rerank, Some(true));
            assert!(input.stream);
            assert_eq!(input.format, OutputFormat::Jsonl);
        }
    }

    #[test]
    fn recovery_model_acquisition_refuses_missing_scope_and_offline_policy() {
        for arguments in [
            vec!["search", "query", "--acquire-models"],
            vec!["index", "/sources", "--acquire-models"],
            vec!["download-models", "--acquire-models"],
            vec!["--acquire-models"],
        ] {
            let error = parse_cli_args(arguments.clone()).unwrap_err();
            assert!(
                matches!(error, SearchError::InvalidConfig { ref field, .. }
                    if field == "cli.search.acquire_models"),
                "{arguments:?}: {error}"
            );
        }
        for modifiers in [vec!["--offline"], vec!["--online", "--offline"]] {
            let mut arguments = vec![
                "search",
                "original query",
                "--recover-source=/sources",
                "--index-dir=/store",
                "--acquire-models",
            ];
            arguments.extend(modifiers);
            let error = parse_cli_args(arguments).unwrap_err();
            assert!(matches!(
                error,
                SearchError::InvalidConfig { ref field, ref reason, .. }
                    if field == "cli.search.recover_source" && reason.contains("--offline")
            ));
        }
        let help = parse_cli_args([
            "search",
            "original query",
            "--recover-source=/sources",
            "--acquire-models",
            "--help",
        ])
        .unwrap();
        assert_eq!(help.command, CliCommand::Help);
        assert!(help.recover_source.is_none());
        assert!(!help.acquire_models);
    }

    #[test]
    fn recovery_model_acquisition_rejects_values_without_converting_them_to_consent() {
        for value in ["false", "true", "0", "1", "invalid", ""] {
            let flag = format!("--acquire-models={value}");
            for query in [None, Some("original query")] {
                let mut arguments = vec!["search"];
                arguments.extend(query);
                arguments.extend([
                    flag.as_str(),
                    "--recover-source=/sources",
                    "--index-dir=/store",
                ]);
                let error = parse_cli_args(arguments.clone()).unwrap_err();
                assert!(
                    matches!(error, SearchError::InvalidConfig { ref field, .. }
                        if field == "cli.search.acquire_models"),
                    "{arguments:?}: {error}"
                );
            }
        }
        let literal = parse_cli_args(["search", "--", "--acquire-models=false"]).unwrap();
        assert_eq!(literal.query.as_deref(), Some("--acquire-models=false"));
        assert!(!literal.acquire_models);
    }

    #[test]
    fn search_recovery_refuses_missing_scope_and_noop_requests() {
        for arguments in [
            vec!["search", "query", "--recover-source", "/sources"],
            vec![
                "search",
                "query",
                "--recover-source",
                "",
                "--index-dir",
                "/store",
            ],
            vec![
                "search",
                "query",
                "--recover-source",
                "/sources",
                "--index-dir",
                "",
            ],
            vec![
                "search",
                " ",
                "--recover-source",
                "/sources",
                "--index-dir",
                "/store",
            ],
            vec![
                "search",
                "query",
                "--recover-source",
                "/sources",
                "--index-dir",
                "/store",
                "--limit",
                "0",
            ],
            vec![
                "index",
                "--recover-source",
                "/sources",
                "--index-dir",
                "/store",
            ],
            vec![
                "watch",
                "--recover-source",
                "/sources",
                "--index-dir",
                "/store",
            ],
            vec![
                "tui",
                "--recover-source",
                "/sources",
                "--index-dir",
                "/store",
            ],
        ] {
            let error = parse_cli_args(arguments.clone()).unwrap_err();
            assert!(
                matches!(error, SearchError::InvalidConfig { ref field, .. }
                if field == "cli.search.recover_source"),
                "{arguments:?}: {error}"
            );
        }
    }

    #[test]
    fn search_recovery_refuses_modifiers_that_change_its_scope() {
        for modifiers in [
            vec!["--daemon"],
            vec!["--daemon-socket", "/socket"],
            vec!["--expand"],
            vec!["--online"],
            vec!["--watch"],
            vec!["--watch-mode"],
            vec!["--full"],
            vec!["--complete-quality"],
            vec!["--roots", "/other"],
            vec!["--exclude", "*.md"],
            vec!["--upgrade-reuse", "same-executable"],
        ] {
            let mut arguments = vec![
                "search",
                "query",
                "--recover-source",
                "/sources",
                "--index-dir",
                "/store",
            ];
            arguments.extend(modifiers);
            let error = parse_cli_args(arguments.clone()).unwrap_err();
            assert!(
                matches!(error, SearchError::InvalidConfig { ref field, .. }
                if field == "cli.search.recover_source"),
                "{arguments:?}: {error}"
            );
        }
    }

    #[test]
    fn parse_command_and_overrides() {
        let input = parse_cli_args([
            "search",
            "hello world",
            "--roots",
            "/repo,/notes",
            "--exclude",
            "target,node_modules",
            "--limit",
            "25",
            "--fast-only",
            "--rerank",
            "--offline",
            "--watch-mode",
            "--explain",
            "--profile",
            "degraded",
            "--theme",
            "light",
        ])
        .expect("parse");

        assert_eq!(input.command, CliCommand::Search);
        assert_eq!(input.query.as_deref(), Some("hello world"));
        assert_eq!(input.overrides.limit, Some(25));
        assert_eq!(input.overrides.fast_only, Some(true));
        assert_eq!(input.overrides.rerank, Some(true));
        assert_eq!(input.overrides.offline, Some(true));
        assert_eq!(input.overrides.allow_background_indexing, Some(true));
        assert_eq!(input.overrides.explain, Some(true));
        assert_eq!(
            input.overrides.roots.expect("roots"),
            vec!["/repo".to_string(), "/notes".to_string()]
        );
    }

    #[test]
    fn quality_only_search_preserves_query_and_delivery_flags() {
        for args in [
            vec!["search", "quality query", "--quality-only", "--no-daemon"],
            vec![
                "search",
                "--quality-only",
                "--no-daemon",
                "--",
                "quality query",
            ],
        ] {
            let input = parse_cli_args(args).expect("quality-only search");
            assert!(input.quality_only);
            assert!(!input.daemon);
            assert_eq!(input.query.as_deref(), Some("quality query"));
            assert_eq!(input.overrides.fast_only, None);
        }
        let input = parse_cli_args([
            "search",
            "--quality-only",
            "--no-fast-only",
            "--filter",
            "lang:rust",
            "--limit",
            "7",
            "--stream",
            "--",
            "-excluded quality query",
        ])
        .expect("quality-only streaming search");
        assert!(input.quality_only);
        assert!(input.stream);
        assert_eq!(input.format, OutputFormat::Jsonl);
        assert_eq!(input.overrides.fast_only, Some(false));
        assert_eq!(input.overrides.limit, Some(7));
        assert_eq!(input.filter.as_deref(), Some("lang:rust"));
        assert_eq!(input.query.as_deref(), Some("-excluded quality query"));
    }

    #[test]
    fn quality_only_refuses_conflicting_tiers_and_unsupported_commands() {
        for args in [
            vec!["search", "query", "--quality-only", "--fast-only"],
            vec!["search", "query", "--fast-only", "--quality-only"],
            vec!["index", "--quality-only", "--fast-only"],
            vec![
                "index",
                "--quality-only",
                "--complete-quality",
                "--index-dir",
                "store",
            ],
            vec!["watch", "--quality-only", "--fast-only"],
            vec!["serve", "--quality-only"],
            vec!["doctor", "--quality-only", "--fast-only"],
            vec!["tui", "--quality-only", "--fast-only"],
        ] {
            let error = parse_cli_args(args).expect_err("invalid quality-only request");
            assert!(matches!(error, SearchError::InvalidConfig { field, .. }
                if field == "cli.quality_only"));
        }
        let input = parse_cli_args(["search", "--", "--quality-only"])
            .expect("literal query after separator");
        assert!(!input.quality_only);
        assert_eq!(input.query.as_deref(), Some("--quality-only"));
        let doctor = parse_cli_args(["doctor", "--quality-only"]).unwrap();
        assert!(doctor.quality_only);
    }

    #[test]
    fn quality_only_index_accepts_source_full_rebuild_and_explicit_one_shot() {
        for args in [
            vec!["index", "source", "--quality-only", "--index-dir", "store"],
            vec![
                "index",
                "source",
                "--quality-only",
                "--full",
                "--index-dir",
                "store",
            ],
            vec![
                "index",
                "source",
                "--quality-only",
                "--watch",
                "--no-watch-mode",
                "--index-dir",
                "store",
            ],
        ] {
            let input = parse_cli_args(args).expect("one-shot quality-only index");
            assert_eq!(input.command, CliCommand::Index);
            assert!(input.quality_only);
            assert_eq!(input.target_path.as_deref(), Some(Path::new("source")));
            assert_eq!(input.index_dir.as_deref(), Some(Path::new("store")));
        }
    }

    #[test]
    fn leading_quality_only_selects_explicit_tui_without_consuming_literals() {
        let dashboard = parse_cli_args(["--quality-only", "tui"]).unwrap();
        assert_eq!(dashboard.command_source, CommandSource::Explicit);
        assert_eq!(dashboard.command, CliCommand::Tui);
        assert!(dashboard.quality_only);
        assert!(parse_cli_args(["--quality-only", "tui", "--fast-only"]).is_err());
        let search = parse_cli_args(["search", "--", "--quality-only", "--filter", "tui"]).unwrap();
        assert_eq!(search.query.as_deref(), Some("--quality-only"));
        assert_eq!(search.filter.as_deref(), Some("tui"));
        assert!(!search.quality_only);
    }

    #[test]
    fn quality_only_tui_preserves_scope_and_display_options() {
        for args in [
            vec!["tui", "--quality-only", "--index-dir", "store"],
            vec![
                "--quality-only",
                "tui",
                "--index-dir",
                "store",
                "--no-fast-only",
                "--filter",
                "ext:md",
                "--limit",
                "7",
            ],
        ] {
            let input = parse_cli_args(args).expect("quality-only dashboard");
            assert_eq!(input.command, CliCommand::Tui);
            assert!(input.quality_only);
            assert_eq!(input.index_dir.as_deref(), Some(Path::new("store")));
            if input.filter.is_some() {
                assert_eq!(input.filter.as_deref(), Some("ext:md"));
                assert_eq!(input.overrides.limit, Some(7));
                assert_eq!(input.overrides.fast_only, Some(false));
            }
        }
    }

    #[test]
    fn quality_only_watch_accepts_both_command_forms_and_keeps_watch_intent() {
        for args in [
            vec!["watch", "source", "--quality-only", "--index-dir", "store"],
            vec![
                "index",
                "source",
                "--quality-only",
                "--watch",
                "--index-dir",
                "store",
            ],
            vec![
                "index",
                "source",
                "--quality-only",
                "--watch-mode",
                "--index-dir",
                "store",
            ],
        ] {
            let input = parse_cli_args(args).expect("quality-only watch");
            assert!(input.quality_only);
            assert_eq!(input.overrides.allow_background_indexing, Some(true));
            assert_eq!(input.target_path.as_deref(), Some(Path::new("source")));
            assert_eq!(input.index_dir.as_deref(), Some(Path::new("store")));
        }
        for args in [
            vec!["watch", "source", "--quality-only", "--acquire-models"],
            vec![
                "index",
                "source",
                "--quality-only",
                "--watch",
                "--acquire-models",
            ],
        ] {
            assert!(matches!(
                parse_cli_args(args),
                Err(SearchError::InvalidConfig { field, .. })
                    if field == "cli.search.acquire_models"
            ));
        }
    }

    #[test]
    fn long_flags_accept_an_equals_joined_value() {
        let joined = parse_cli_args([
            "search",
            "theme toggle",
            "--limit=3",
            "--format=json",
            "--index-dir=/idx/a=b",
            "--filter=lang:rust",
        ])
        .expect("equals-joined flags");
        let spaced = parse_cli_args([
            "search",
            "theme toggle",
            "--limit",
            "3",
            "--format",
            "json",
            "--index-dir",
            "/idx/a=b",
            "--filter",
            "lang:rust",
        ])
        .expect("spaced flags");
        assert_eq!(joined, spaced);
        assert_eq!(joined.overrides.limit, Some(3));
        assert_eq!(joined.index_dir.as_deref(), Some(Path::new("/idx/a=b")));

        // Literal after `--`, and positionals keep their `=`.
        let literal = parse_cli_args(["search", "--", "--limit=5"]).expect("literal query");
        assert_eq!(literal.query.as_deref(), Some("--limit=5"));
        assert_eq!(literal.overrides.limit, None);
        let positional = parse_cli_args(["search", "a=b"]).expect("positional");
        assert_eq!(positional.query.as_deref(), Some("a=b"));

        let err = parse_cli_args(["search", "q", "--frob=1"]).expect_err("unknown flag");
        assert!(err.to_string().contains("unknown flag"), "{err}");
    }

    #[test]
    fn online_and_offline_flags_are_explicit_last_writer_wins_overrides() {
        let offline = parse_cli_args(["search", "query", "--offline"]).expect("offline");
        assert_eq!(offline.overrides.offline, Some(true));

        let online = parse_cli_args(["search", "query", "--offline", "--online"]).expect("online");
        assert_eq!(online.overrides.offline, Some(false));
    }

    #[test]
    fn upgrade_reuse_flags_are_explicit_and_last_writer_wins() {
        let enabled =
            parse_cli_args(["index", ".", "--upgrade-reuse", "compatible-contract"]).unwrap();
        assert_eq!(
            enabled.overrides.upgrade_reuse,
            Some(UpgradeReusePolicy::CompatibleContract)
        );
        let disabled = parse_cli_args([
            "index",
            ".",
            "--upgrade-reuse",
            "compatible-contract",
            "--upgrade-reuse",
            "same-executable",
        ])
        .unwrap();
        assert_eq!(
            disabled.overrides.upgrade_reuse,
            Some(UpgradeReusePolicy::SameExecutable)
        );
        assert_eq!(
            parse_cli_args(["index", "."])
                .unwrap()
                .overrides
                .upgrade_reuse,
            None
        );
    }

    #[test]
    fn ranking_prior_flags_are_explicit_and_last_writer_wins() {
        let enabled = parse_cli_args(["search", "identifier", "--ranking-priors"]).unwrap();
        assert_eq!(enabled.overrides.ranking_priors, Some(true));
        let disabled = parse_cli_args([
            "search",
            "identifier",
            "--ranking-priors",
            "--no-ranking-priors",
        ])
        .unwrap();
        assert_eq!(disabled.overrides.ranking_priors, Some(false));
        assert_eq!(
            parse_cli_args(["search", "identifier"])
                .unwrap()
                .overrides
                .ranking_priors,
            None
        );
    }

    #[test]
    fn compact_flag_is_a_search_option() {
        let input = parse_cli_args(["search", "query", "--compact"]).expect("search --compact");
        assert!(input.compact);
        assert!(!parse_cli_args(["search", "query"]).expect("search").compact);
        let err = parse_cli_args(["status", "--compact"]).expect_err("status --compact");
        assert!(
            err.to_string()
                .contains("only valid for the search command")
        );
    }

    #[test]
    fn unknown_flag_returns_error() {
        let err = parse_cli_args(["status", "--wat"]).expect_err("must fail");
        let msg = err.to_string();
        assert!(msg.contains("unknown flag"));
        // A flag error points at flags, not at the command list.
        assert!(
            msg.contains("fsfs help") && !msg.contains("search|serve"),
            "{msg}"
        );
    }

    #[test]
    fn default_command_is_status() {
        let input = parse_cli_args(["--limit", "10"]).expect("parse");
        assert_eq!(input.command, CliCommand::Status);
        assert_eq!(input.command_source, CommandSource::ImplicitDefault);
    }

    #[test]
    fn parse_new_commands() {
        assert_eq!(
            parse_cli_args(["download"]).unwrap().command,
            CliCommand::Download
        );
        assert_eq!(
            parse_cli_args(["serve"]).unwrap().command,
            CliCommand::Serve
        );
        assert_eq!(
            parse_cli_args(["doctor"]).unwrap().command,
            CliCommand::Doctor
        );
        assert_eq!(
            parse_cli_args(["flush"]).unwrap().command,
            CliCommand::Flush
        );
        assert_eq!(
            parse_cli_args(["watch"]).unwrap().command,
            CliCommand::Watch
        );
        assert_eq!(
            parse_cli_args(["update"]).unwrap().command,
            CliCommand::Update
        );
        assert_eq!(
            parse_cli_args(["completions", "bash"]).unwrap().command,
            CliCommand::Completions
        );
        assert_eq!(
            parse_cli_args(["uninstall"]).unwrap().command,
            CliCommand::Uninstall
        );
        assert_eq!(parse_cli_args(["help"]).unwrap().command, CliCommand::Help);
        assert_eq!(parse_cli_args(["tui"]).unwrap().command, CliCommand::Tui);
        assert_eq!(
            parse_cli_args(["version"]).unwrap().command,
            CliCommand::Version
        );
    }

    #[test]
    fn advertised_doctor_diagnostics_commands_parse_without_hidden_flags() {
        let global = parse_cli_args(["doctor", "--format", "json"]).expect("global doctor command");
        assert_eq!(global.command, CliCommand::Doctor);
        assert_eq!(global.format, OutputFormat::Json);

        let scoped = parse_cli_args([
            "doctor",
            "--index-dir",
            "/tmp/frankensearch-index",
            "--format",
            "json",
        ])
        .expect("index-scoped doctor command");
        assert_eq!(scoped.command, CliCommand::Doctor);
        assert_eq!(
            scoped.index_dir.as_deref(),
            Some(Path::new("/tmp/frankensearch-index"))
        );
        assert_eq!(scoped.format, OutputFormat::Json);

        let reindex = parse_cli_args([
            "index",
            ".",
            "--full",
            "--index-dir",
            "/tmp/frankensearch-index",
        ])
        .expect("identity-change recovery command");
        assert_eq!(reindex.command, CliCommand::Index);
        assert!(reindex.full_reindex);
        assert_eq!(
            reindex.index_dir.as_deref(),
            Some(Path::new("/tmp/frankensearch-index"))
        );
        assert_eq!(reindex.target_path.as_deref(), Some(Path::new(".")));

        for unsupported in ["--check-models", "--fix"] {
            assert!(
                parse_cli_args(["doctor", unsupported]).is_err(),
                "operator guidance must not advertise unsupported {unsupported}"
            );
        }
    }

    #[test]
    fn quality_completion_requires_an_explicit_store_and_no_source_work() {
        let input = parse_cli_args([
            "index",
            "--complete-quality",
            "--index-dir",
            "/retained-store",
            "--no-watch-mode",
            "--format",
            "json",
        ])
        .expect("retained quality completion");
        assert!(input.complete_quality);
        assert_eq!(input.command, CliCommand::Index);
        assert!(input.target_path.is_none());
        assert_eq!(
            input.index_dir.as_deref(),
            Some(Path::new("/retained-store"))
        );
        assert_eq!(input.format, OutputFormat::Json);

        for arguments in [
            vec!["index", "--complete-quality"],
            vec!["index", "--complete-quality", "--index-dir", ""],
            vec!["status", "--complete-quality", "--index-dir", "/store"],
            vec!["watch", "--complete-quality", "--index-dir", "/store"],
            vec!["index", ".", "--complete-quality", "--index-dir", "/store"],
        ] {
            assert!(parse_cli_args(arguments).is_err());
        }
        for incompatible in [
            vec!["--full"],
            vec!["--force"],
            vec!["--watch"],
            vec!["--watch-mode"],
            vec!["--roots", "/source"],
            vec!["--exclude", "*.md"],
            vec!["--upgrade-reuse", "compatible-contract"],
        ] {
            let mut arguments = vec!["index", "--complete-quality", "--index-dir", "/store"];
            arguments.extend(incompatible);
            assert!(parse_cli_args(arguments).is_err());
        }
        assert!(!parse_cli_args(["index", "."]).unwrap().complete_quality);
    }

    fn authority_quality_completion_arguments() -> Vec<&'static str> {
        vec![
            "index",
            "--complete-quality",
            "--authority-receipt=current.json",
            "--authority-work-dir=new-work",
            "--authority-output-receipt=next.json",
        ]
    }

    #[test]
    fn authority_quality_completion_selects_retained_inputs_and_explicit_destinations() {
        let mut arguments = authority_quality_completion_arguments();
        arguments.extend([
            "--no-fast-only",
            "--no-watch-mode",
            "--offline",
            "--authority-max-image-bytes=16777216",
            "--authority-max-source-bytes=1048576",
            "--format=json",
        ]);
        let input = parse_cli_args(arguments).expect("native retained quality completion");
        assert_eq!(input.command, CliCommand::Index);
        assert!(input.complete_quality);
        assert!(input.index_dir.is_none());
        assert!(input.target_path.is_none());
        assert_eq!(
            input.authority_receipt.as_deref(),
            Some(Path::new("current.json"))
        );
        assert_eq!(
            input.authority_work_dir.as_deref(),
            Some(Path::new("new-work"))
        );
        assert_eq!(
            input.authority_output_receipt.as_deref(),
            Some(Path::new("next.json"))
        );
        assert_eq!(input.authority_max_image_bytes, Some(16_777_216));
        assert_eq!(input.authority_max_source_bytes, Some(1_048_576));
        assert_eq!(input.overrides.fast_only, Some(false));
        assert_eq!(input.overrides.allow_background_indexing, Some(false));
        assert_eq!(input.format, OutputFormat::Json);
    }

    #[test]
    fn authority_quality_completion_requires_current_receipt_work_and_output() {
        for omitted in [
            "--complete-quality",
            "--authority-receipt=current.json",
            "--authority-work-dir=new-work",
            "--authority-output-receipt=next.json",
        ] {
            let arguments: Vec<_> = authority_quality_completion_arguments()
                .into_iter()
                .filter(|argument| *argument != omitted)
                .collect();
            assert!(parse_cli_args(arguments.clone()).is_err(), "{arguments:?}");
        }
        for command in [
            "search",
            "status",
            "watch",
            "serve",
            "append-batch",
            "delete",
        ] {
            let mut arguments = authority_quality_completion_arguments();
            arguments[0] = command;
            assert!(parse_cli_args(arguments.clone()).is_err(), "{arguments:?}");
        }
    }

    #[test]
    fn authority_quality_completion_accepts_bounded_publications() {
        let unbounded = parse_cli_args(authority_quality_completion_arguments()).unwrap();
        assert_eq!(unbounded.authority_max_new_quality_documents, None);
        for (arguments, expected) in [
            (vec!["--max-new-quality-documents", "1"], 1),
            (vec!["--max-new-quality-documents=37"], 37),
            (
                vec!["--max-new-quality-documents=100000"],
                MAX_QUALITY_COMPLETION_DOCUMENTS,
            ),
        ] {
            let mut command = authority_quality_completion_arguments();
            command.extend(arguments);
            let input = parse_cli_args(command).expect("bounded native quality completion");
            assert_eq!(input.authority_max_new_quality_documents, Some(expected));
            assert!(input.complete_quality);
            assert!(input.authority_selection_requested());
            input.validate_quality_completion().unwrap();
        }
    }

    #[test]
    fn authority_quality_completion_rejects_invalid_or_repeated_bounds() {
        for extra in [
            vec!["--max-new-quality-documents"],
            vec!["--max-new-quality-documents="],
            vec!["--max-new-quality-documents=0"],
            vec!["--max-new-quality-documents=100001"],
            vec!["--max-new-quality-documents=-1"],
            vec!["--max-new-quality-documents=1.5"],
            vec!["--max-new-quality-documents=all"],
            vec!["--max-new-quality-documents=18446744073709551616"],
            vec!["--max-new-quality-documents", "--format=json"],
            vec![
                "--max-new-quality-documents=1",
                "--max-new-quality-documents",
                "2",
            ],
        ] {
            let mut arguments = authority_quality_completion_arguments();
            arguments.extend(extra);
            assert!(parse_cli_args(arguments.clone()).is_err(), "{arguments:?}");
        }
        let mut input = parse_cli_args(authority_quality_completion_arguments()).unwrap();
        for invalid in [0, MAX_QUALITY_COMPLETION_DOCUMENTS + 1, usize::MAX] {
            input.authority_max_new_quality_documents = Some(invalid);
            assert!(input.validate_quality_completion().is_err());
        }
    }

    #[test]
    fn quality_completion_bound_cannot_be_ignored_by_another_operation() {
        for mut arguments in [
            vec!["index", "source"],
            vec!["index", "--complete-quality", "--index-dir=store"],
            vec!["search", "query", "--authority-receipt=current.json"],
            vec!["status", "--authority-receipt=current.json"],
            vec!["doctor", "--authority-receipt=current.json"],
            vec!["recover", "--authority-receipt=current.json"],
            vec!["export", "--authority-receipt=current.json"],
            vec!["download-models"],
        ] {
            arguments.push("--max-new-quality-documents=2");
            assert!(parse_cli_args(arguments.clone()).is_err(), "{arguments:?}");
        }
        assert!(parse_cli_args(["search", "--max-new-quality-documents=2"]).is_err());
        let literal_query =
            parse_cli_args(["search", "--", "--max-new-quality-documents=2"]).unwrap();
        assert_eq!(
            literal_query.query.as_deref(),
            Some("--max-new-quality-documents=2")
        );
        assert_eq!(literal_query.authority_max_new_quality_documents, None);

        let mut input = parse_cli_args(authority_quality_completion_arguments()).unwrap();
        input.authority_max_new_quality_documents = Some(2);
        input.complete_quality = false;
        assert!(input.validate_authority_selection().is_err());
        assert!(input.validate_quality_completion().is_err());
        input.complete_quality = true;
        input.command = CliCommand::Search;
        assert!(input.validate_authority_selection().is_err());
        assert!(input.validate_quality_completion().is_err());
        input.command = CliCommand::Index;
        input.authority_receipt = None;
        input.index_dir = Some(PathBuf::from("store"));
        assert!(input.validate_authority_selection().is_err());
        assert!(input.validate_quality_completion().is_err());
    }

    #[test]
    fn authority_quality_completion_refuses_source_changes_history_and_search_options() {
        for extra in [
            vec!["source-path"],
            vec!["--authority-current-receipt=head.json"],
            vec!["--authority-target-receipt=old.json"],
            vec!["--authority-source-high=9"],
            vec!["--authority-mode=quality"],
            vec!["--authority-replace-source"],
            vec!["--authority-allow-coverage-transition"],
            vec!["--authority-allow-damaged-current"],
            vec!["--authority-max-image-bytes=0"],
            vec!["--authority-max-source-bytes=0"],
            vec!["--index-dir=legacy"],
            vec!["--previous"],
            vec!["--file=input.jsonl"],
            vec!["--filter=path:src"],
            vec!["--stream", "--format=jsonl"],
            vec!["--limit=10"],
            vec!["--explain"],
            vec!["--no-explain"],
            vec!["--rerank"],
            vec!["--no-rerank"],
            vec!["--ranking-priors"],
            vec!["--no-ranking-priors"],
            vec!["--fast-only"],
            vec!["--quality-only"],
            vec!["--watch"],
            vec!["--watch-mode"],
            vec!["--full"],
            vec!["--roots=sources"],
            vec!["--exclude=generated"],
            vec!["--upgrade-reuse=same-executable"],
            vec!["--recover-source=sources"],
            vec!["--acquire-models"],
            vec!["--online"],
            vec!["--daemon"],
        ] {
            let mut arguments = authority_quality_completion_arguments();
            arguments.extend(extra);
            assert!(parse_cli_args(arguments.clone()).is_err(), "{arguments:?}");
        }
        let input = parse_cli_args(authority_quality_completion_arguments()).unwrap();
        let mut query = input.clone();
        query.query = Some("a library caller cannot supply a query".into());
        assert!(query.validate_authority_selection().is_err());
        let mut result = input;
        result.result_id = Some("R1".into());
        assert!(result.validate_authority_selection().is_err());
    }

    #[test]
    fn authority_mutations_require_installed_models_without_disabling_source_provisioning() {
        for args in [
            authority_fast_completion_arguments(),
            authority_quality_completion_arguments(),
            authority_append_arguments(),
        ] {
            let input = parse_cli_args(args).unwrap();
            assert!(input.installed_authority_models_only());
        }
        for args in [
            vec!["index", "."],
            vec!["append-batch"],
            vec!["search", "query"],
        ] {
            assert!(
                !parse_cli_args(args)
                    .unwrap()
                    .installed_authority_models_only()
            );
        }
    }

    #[test]
    fn authority_doctor_checks_models_only_with_current_offline_selection() {
        let args = [
            "doctor",
            "--authority-receipt=current.json",
            "--authority-check-models",
        ];
        let input = parse_cli_args(args).unwrap();
        assert!(input.authority_check_models && input.installed_authority_models_only());
        for extra in [
            "--authority-current-receipt=head",
            "--online",
            "--acquire-models",
            "--authority-check-models",
            "--authority-work-dir=temp",
            "--migrate-model",
            "--authority-check-models=false",
        ] {
            assert!(
                parse_cli_args(args.into_iter().chain([extra])).is_err(),
                "{extra}"
            );
        }
        assert!(parse_cli_args(["doctor", "--authority-check-models"]).is_err());
        assert!(
            parse_cli_args([
                "status",
                "--authority-receipt=head",
                "--authority-check-models"
            ])
            .is_err()
        );
        let mut migration = authority_fast_completion_arguments();
        migration[1] = "--migrate-model";
        let digest = format!("--authority-migration-sha256={}", "a".repeat(64));
        assert!(parse_cli_args(migration.iter().copied().chain([digest.as_str()])).is_ok());
        assert!(parse_cli_args(args.into_iter().chain([digest.as_str()])).is_err());
        assert!(parse_cli_args(migration.iter().copied().chain([digest.as_str(); 2])).is_err());
        for invalid in ["", "abcd", &"Z".repeat(64), &"A".repeat(64)] {
            assert!(
                parse_cli_args(
                    migration
                        .iter()
                        .copied()
                        .chain(["--authority-migration-sha256", invalid])
                )
                .is_err()
            );
        }
    }

    #[test]
    fn authority_migration_requires_explicit_consent_current_receipt_and_fresh_destinations() {
        let mut args = authority_fast_completion_arguments();
        args[1] = "--migrate-model";
        let input = parse_cli_args(args.clone()).unwrap();
        assert!(input.migrate_model && input.installed_authority_models_only());
        for extra in [
            "--complete-fast",
            "--complete-quality",
            "--migrate-model",
            "--full",
            "--watch",
            "--max-new-quality-documents=1",
            "--online",
            "--acquire-models",
            "--fast-only",
            "--authority-source-high=3",
            "--index-dir=other",
            "--authority-current-receipt=other",
            "--authority-allow-coverage-transition",
            "--repair-from-source",
            "--quality-only",
            ".",
        ] {
            let mut bad = args.clone();
            bad.push(extra);
            assert!(parse_cli_args(bad).is_err(), "{extra}");
        }
        for index in 1..args.len() {
            let mut bad = args.clone();
            bad.remove(index);
            assert!(parse_cli_args(bad).is_err(), "missing {}", args[index]);
        }
        for command in [
            "append-batch",
            "repair",
            "watch",
            "search",
            "doctor",
            "delete",
        ] {
            let mut bad = args.clone();
            bad[0] = command;
            assert!(parse_cli_args(bad).is_err(), "{command}");
        }
        for flag in [
            "--migrate-model=",
            "--migrate-model=true",
            "--migrate-model=false",
        ] {
            args[1] = flag;
            assert!(parse_cli_args(args.clone()).is_err());
            let literal = parse_cli_args(["search", "--", flag]).unwrap();
            assert!(!literal.migrate_model);
            assert_eq!(literal.query.as_deref(), Some(flag));
        }
    }

    fn authority_fast_completion_arguments() -> Vec<&'static str> {
        vec![
            "index",
            "--complete-fast",
            "--authority-receipt=quality.json",
            "--authority-work-dir=new-fast-work",
            "--authority-output-receipt=full.json",
        ]
    }

    #[test]
    fn authority_fast_completion_selects_retained_quality_and_new_destinations() {
        let mut arguments = authority_fast_completion_arguments();
        arguments.extend([
            "--no-fast-only",
            "--no-watch-mode",
            "--offline",
            "--authority-max-image-bytes=16777216",
            "--authority-max-source-bytes=1048576",
            "--format=json",
        ]);
        let input = parse_cli_args(arguments).expect("retained native fast completion");
        assert_eq!(input.command, CliCommand::Index);
        assert!(input.complete_fast);
        assert!(!input.complete_quality);
        assert!(input.authority_selection_requested());
        assert!(input.index_dir.is_none());
        assert!(input.target_path.is_none());
        assert_eq!(
            input.authority_receipt.as_deref(),
            Some(Path::new("quality.json"))
        );
        assert_eq!(
            input.authority_work_dir.as_deref(),
            Some(Path::new("new-fast-work"))
        );
        assert_eq!(
            input.authority_output_receipt.as_deref(),
            Some(Path::new("full.json"))
        );
        assert_eq!(input.authority_max_image_bytes, Some(16_777_216));
        assert_eq!(input.authority_max_source_bytes, Some(1_048_576));
        assert_eq!(input.overrides.fast_only, Some(false));
        assert_eq!(input.overrides.allow_background_indexing, Some(false));
        assert_eq!(input.format, OutputFormat::Json);
        input.validate_fast_completion().unwrap();
    }

    #[test]
    fn authority_fast_completion_requires_current_authority_and_no_source_work() {
        for omitted in [
            "--complete-fast",
            "--authority-receipt=quality.json",
            "--authority-work-dir=new-fast-work",
            "--authority-output-receipt=full.json",
        ] {
            let arguments: Vec<_> = authority_fast_completion_arguments()
                .into_iter()
                .filter(|argument| *argument != omitted)
                .collect();
            assert!(parse_cli_args(arguments.clone()).is_err(), "{arguments:?}");
        }
        for extra in [
            vec!["source-path"],
            vec!["--complete-quality"],
            vec!["--max-new-quality-documents=1"],
            vec!["--authority-current-receipt=head.json"],
            vec!["--authority-target-receipt=old.json"],
            vec!["--authority-source-high=9"],
            vec!["--authority-mode=quality"],
            vec!["--authority-replace-source"],
            vec!["--authority-mutations"],
            vec!["--authority-allow-coverage-transition"],
            vec!["--authority-allow-damaged-current"],
            vec!["--authority-max-image-bytes=0"],
            vec!["--authority-max-source-bytes=0"],
            vec!["--index-dir=legacy"],
            vec!["--previous"],
            vec!["--file=input.jsonl"],
            vec!["--filter=path:src"],
            vec!["--stream", "--format=jsonl"],
            vec!["--limit=10"],
            vec!["--explain"],
            vec!["--rerank"],
            vec!["--ranking-priors"],
            vec!["--fast-only"],
            vec!["--quality-only"],
            vec!["--watch"],
            vec!["--watch-mode"],
            vec!["--full"],
            vec!["--roots=sources"],
            vec!["--exclude=generated"],
            vec!["--upgrade-reuse=same-executable"],
            vec!["--recover-source=sources"],
            vec!["--acquire-models"],
            vec!["--online"],
            vec!["--daemon"],
        ] {
            let mut arguments = authority_fast_completion_arguments();
            arguments.extend(extra);
            assert!(parse_cli_args(arguments.clone()).is_err(), "{arguments:?}");
        }
        assert!(parse_cli_args(["index", "--complete-fast", "--index-dir=store"]).is_err());
        assert!(parse_cli_args(["index", "--complete-fast"]).is_err());
    }

    #[test]
    fn authority_fast_completion_cannot_be_ignored_by_another_operation() {
        for command in [
            "search",
            "status",
            "doctor",
            "watch",
            "serve",
            "append-batch",
            "delete",
            "recover",
            "export",
        ] {
            let mut arguments = authority_fast_completion_arguments();
            arguments[0] = command;
            assert!(parse_cli_args(arguments.clone()).is_err(), "{arguments:?}");
        }
        let literal = parse_cli_args(["search", "--", "--complete-fast"]).unwrap();
        assert_eq!(literal.query.as_deref(), Some("--complete-fast"));
        assert!(!literal.complete_fast);
        let mut input = parse_cli_args(authority_fast_completion_arguments()).unwrap();
        input.command = CliCommand::Search;
        assert!(input.validate_authority_selection().is_err());
        assert!(input.validate_fast_completion().is_err());
        input.command = CliCommand::Index;
        input.complete_quality = true;
        assert!(input.validate_authority_selection().is_err());
        assert!(input.validate_fast_completion().is_err());
        assert!(input.validate_quality_completion().is_err());
        input.complete_quality = false;
        input.authority_receipt = None;
        assert!(input.authority_selection_requested());
        assert!(input.validate_authority_selection().is_err());
        assert!(input.validate_fast_completion().is_err());
    }

    #[test]
    fn parse_command_aliases() {
        assert_eq!(
            parse_cli_args(["s", "q"]).unwrap().command,
            CliCommand::Search
        );
        assert_eq!(parse_cli_args(["srv"]).unwrap().command, CliCommand::Serve);
        assert_eq!(parse_cli_args(["idx"]).unwrap().command, CliCommand::Index);
        assert_eq!(parse_cli_args(["w"]).unwrap().command, CliCommand::Watch);
        assert_eq!(parse_cli_args(["st"]).unwrap().command, CliCommand::Status);
        assert_eq!(
            parse_cli_args(["ex", "r0"]).unwrap().command,
            CliCommand::Explain
        );
        assert_eq!(parse_cli_args(["cfg"]).unwrap().command, CliCommand::Config);
        assert_eq!(
            parse_cli_args(["dl"]).unwrap().command,
            CliCommand::Download
        );
        assert_eq!(parse_cli_args(["doc"]).unwrap().command, CliCommand::Doctor);
        assert_eq!(parse_cli_args(["up"]).unwrap().command, CliCommand::Update);
        assert_eq!(
            parse_cli_args(["comp", "zsh"]).unwrap().command,
            CliCommand::Completions
        );
        assert_eq!(
            parse_cli_args(["rm"]).unwrap().command,
            CliCommand::Uninstall
        );
        assert_eq!(parse_cli_args(["h"]).unwrap().command, CliCommand::Help);
        assert_eq!(
            parse_cli_args(["ver"]).unwrap().command,
            CliCommand::Version
        );
    }

    #[test]
    fn version_flags_select_the_command_only_in_command_position() {
        for flag in ["--version", "-V"] {
            let input = parse_cli_args([flag]).unwrap();
            assert_eq!(input.command, CliCommand::Version);
            assert_eq!(input.command_source, CommandSource::Explicit);
            let query = parse_cli_args(["search", flag]).unwrap();
            assert_eq!(query.command, CliCommand::Search);
            assert_eq!(query.query.as_deref(), Some(flag));
        }
        assert!(parse_cli_args(["--version=bogus"]).is_err());
        assert!(parse_cli_args(["-v"]).unwrap().verbose);
    }

    #[test]
    fn parse_help_flag() {
        let input = parse_cli_args(["--help"]).expect("parse");
        assert_eq!(input.command, CliCommand::Help);
        assert_eq!(input.command_source, CommandSource::Explicit);
    }

    #[test]
    fn parse_help_flag_after_command() {
        let input = parse_cli_args(["status", "--help"]).expect("parse");
        assert_eq!(input.command, CliCommand::Help);
        assert_eq!(input.command_source, CommandSource::Explicit);
    }

    #[test]
    fn parse_help_flag_after_search_command() {
        // `search --help` must be treated as a help request, not a query
        // string named "--help".
        let input = parse_cli_args(["search", "--help"]).expect("parse");
        assert_eq!(input.command, CliCommand::Help);
        assert_eq!(input.command_source, CommandSource::Explicit);
        assert!(input.query.is_none());
    }

    #[test]
    fn parse_output_format() {
        let input = parse_cli_args(["status", "--format", "json"]).unwrap();
        assert_eq!(input.format, OutputFormat::Json);
        assert!(input.format_explicit);

        let toon = parse_cli_args(["status", "--format", "toon"]).unwrap();
        assert_eq!(toon.format, OutputFormat::Toon);
        assert!(toon.format_explicit);
    }

    #[test]
    fn parse_short_flags() {
        let input = parse_cli_args(["search", "q", "-l", "5", "-f", "csv", "-e"]).unwrap();
        assert_eq!(input.overrides.limit, Some(5));
        assert_eq!(input.format, OutputFormat::Csv);
        assert_eq!(input.overrides.explain, Some(true));
    }

    #[test]
    fn parse_limit_all_alias() {
        let input = parse_cli_args(["search", "query", "--limit", "all"]).unwrap();
        assert_eq!(input.overrides.limit, Some(usize::MAX));
    }

    #[test]
    fn malformed_numeric_flags_point_at_the_flag_not_a_config_file() {
        for args in [
            vec!["search", "query", "--limit", "-3"],
            vec!["search", "query", "--limit", "abc"],
            vec!["daemon", "--poll-ms", "soon"],
            vec!["serve", "--idle-timeout-ms", "soon"],
            vec!["daemon", "--idle-timeout-ms", "-1"],
        ] {
            let flag = args[args.len() - 2];
            let error = parse_cli_args(args.clone()).expect_err("malformed value must fail");
            let rendered = crate::output_schema::output_error_from(&error);
            let suggestion = rendered.suggestion.unwrap_or_default();
            assert!(
                suggestion.starts_with("Check the command line.") && suggestion.contains(flag),
                "{args:?}: {suggestion}"
            );
            assert!(
                !suggestion.contains("configuration") && !suggestion.contains("fsfs.toml"),
                "{args:?} blames a config file: {suggestion}"
            );
        }
    }

    #[test]
    fn parse_daemon_flags_for_search() {
        let input = parse_cli_args([
            "search",
            "query",
            "--daemon",
            "--daemon-socket",
            "/tmp/fsfs-query.sock",
        ])
        .unwrap();
        assert!(input.daemon);
        assert_eq!(
            input.daemon_socket,
            Some(PathBuf::from("/tmp/fsfs-query.sock"))
        );
    }

    #[test]
    fn parse_serve_accepts_daemon_flag() {
        let input = parse_cli_args(["serve", "--daemon"]).expect("parse");
        assert_eq!(input.command, CliCommand::Serve);
        assert!(input.daemon);
    }

    #[test]
    fn parse_serve_idle_timeout_flag() {
        let input = parse_cli_args(["serve", "--daemon", "--idle-timeout-ms", "1500"])
            .expect("parse serve idle timeout");
        assert_eq!(input.command, CliCommand::Serve);
        assert_eq!(input.daemon_idle_timeout_ms, Some(1500));

        let persistent = parse_cli_args(["serve", "--daemon", "--idle-timeout-ms", "0"])
            .expect("zero disables the idle timeout");
        assert_eq!(persistent.daemon_idle_timeout_ms, Some(0));

        let unset = parse_cli_args(["serve", "--daemon"]).expect("parse serve");
        assert_eq!(unset.daemon_idle_timeout_ms, None);
    }

    #[test]
    fn parse_daemon_stop_and_idle_timeout_flags() {
        let stop = parse_cli_args(["daemon", "--stop"]).expect("parse daemon --stop");
        assert_eq!(stop.command, CliCommand::Daemon);
        assert!(stop.daemon_stop);
        assert_eq!(stop.daemon_idle_timeout_ms, None);

        let idle = parse_cli_args(["daemon", "--idle-timeout-ms", "2500", "--poll-ms", "100"])
            .expect("parse daemon idle timeout");
        assert!(!idle.daemon_stop);
        assert_eq!(idle.daemon_idle_timeout_ms, Some(2500));
        assert_eq!(idle.daemon_poll_ms, Some(100));

        let plain = parse_cli_args(["daemon"]).expect("parse daemon");
        assert!(!plain.daemon_stop);
        assert_eq!(plain.daemon_idle_timeout_ms, None);
    }

    #[test]
    fn parse_rejects_stop_outside_daemon() {
        let error = parse_cli_args(["search", "--stop", "query"])
            .expect_err("--stop must be refused for search");
        assert!(
            error
                .to_string()
                .contains("--stop is only valid for the daemon command"),
            "unexpected error: {error}"
        );

        let error = parse_cli_args(["index", "--idle-timeout-ms", "10"])
            .expect_err("--idle-timeout-ms must be refused for index");
        assert!(
            error
                .to_string()
                .contains("only valid for the serve and daemon commands"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn parse_idle_timeout_is_rejected_outside_serve() {
        let error = parse_cli_args(["search", "query", "--idle-timeout-ms", "1500"])
            .expect_err("search must not accept --idle-timeout-ms");
        assert!(
            matches!(&error, SearchError::InvalidConfig { value, .. } if value == "--idle-timeout-ms"),
            "unexpected error: {error}"
        );
        let malformed = parse_cli_args(["serve", "--idle-timeout-ms", "soon"])
            .expect_err("non-numeric idle timeout must fail");
        assert!(matches!(malformed, SearchError::InvalidConfig { .. }));
    }

    #[test]
    fn parse_search_defaults_to_daemon_on_unix() {
        let input = parse_cli_args(["search", "query"]).expect("parse");
        #[cfg(unix)]
        assert!(input.daemon);
        #[cfg(not(unix))]
        assert!(!input.daemon);
    }

    #[test]
    fn parse_no_daemon_disables_auto_daemon_transport() {
        let input = parse_cli_args(["search", "query", "--no-daemon"]).expect("parse");
        assert!(!input.daemon);
    }

    #[test]
    fn parse_stream_flag() {
        let input = parse_cli_args(["search", "test", "--stream"]).unwrap();
        assert!(input.stream);
        assert_eq!(input.daemon, cfg!(unix));
        assert_eq!(input.format, OutputFormat::Jsonl);
        assert!(!input.format_explicit);
    }

    #[test]
    fn parse_stream_accepts_toon_format() {
        let input = parse_cli_args(["search", "test", "--stream", "--format", "toon"]).unwrap();
        assert!(input.stream);
        assert_eq!(input.format, OutputFormat::Toon);
        assert!(input.format_explicit);
    }

    #[test]
    fn parse_stream_rejects_non_search_command() {
        let err = parse_cli_args(["status", "--stream"]).expect_err("must fail");
        assert!(
            err.to_string()
                .contains("stream mode is only supported for the search command")
        );
    }

    #[test]
    fn parse_daemon_rejects_non_search_or_serve_command() {
        let err = parse_cli_args(["status", "--daemon"]).expect_err("must fail");
        assert!(
            err.to_string()
                .contains("--daemon is only valid for search or serve commands")
        );
    }

    #[test]
    fn parse_daemon_socket_is_accepted_by_search_serve_and_daemon_only() {
        for command in [
            &["search", "query"][..],
            &["serve"],
            &["serve", "--daemon"],
            &["daemon"],
            &["daemon", "--stop"],
        ] {
            let mut args = command.to_vec();
            args.extend(["--daemon-socket", "/tmp/fsfs-q.sock"]);
            let input = parse_cli_args(args.clone()).expect("parse");
            assert_eq!(
                input.daemon_socket.as_deref(),
                Some(Path::new("/tmp/fsfs-q.sock")),
                "{args:?}"
            );
        }
        let input = parse_cli_args(["daemon", "--stop", "--daemon-socket", "/tmp/fsfs-q.sock"])
            .expect("parse");
        assert!(input.daemon_stop);
        let err = parse_cli_args(["index", ".", "--daemon-socket", "/tmp/fsfs-q.sock"])
            .expect_err("must fail");
        assert!(
            err.to_string().contains(
                "--daemon-socket is only valid for the search, serve and daemon commands"
            ),
            "{err}"
        );
    }

    #[test]
    fn parse_no_daemon_rejects_non_search_or_serve_command() {
        let err = parse_cli_args(["status", "--no-daemon"]).expect_err("must fail");
        assert!(
            err.to_string()
                .contains("--no-daemon is only valid for search or serve commands")
        );
    }

    #[test]
    fn parse_final_no_daemon_rejects_named_socket() {
        const SOCKET: &str = "/tmp/fsfs-q.sock";
        for command in [&["search", "query"][..], &["serve"]] {
            for flags in [
                &["--no-daemon", "--daemon-socket", SOCKET][..],
                &["--daemon-socket", SOCKET, "--daemon", "--no-daemon"],
            ] {
                let args = command.iter().chain(flags).copied();
                let error = parse_cli_args(args).expect_err("conflicting transport flags");
                assert!(matches!(
                    error,
                    SearchError::InvalidConfig { field, .. } if field == "cli.daemon_socket"
                ));
            }
            let args = command.iter().copied().chain([
                "--no-daemon",
                "--daemon",
                "--daemon-socket",
                SOCKET,
            ]);
            let selected = parse_cli_args(args).expect("the final --daemon selects the socket");
            assert!(selected.daemon);
            assert_eq!(selected.daemon_socket.as_deref(), Some(Path::new(SOCKET)));
        }
    }

    #[test]
    fn parse_stream_preserves_explicit_daemon_preference() {
        for format in ["jsonl", "toon"] {
            for (flag, daemon) in [("--daemon", true), ("--no-daemon", false)] {
                let input =
                    parse_cli_args(["search", "query", "--stream", flag, "--format", format])
                        .unwrap();
                assert!(input.stream);
                assert_eq!(input.daemon, daemon);
                assert_eq!(input.format.to_string(), format);
                assert_eq!(input.query.as_deref(), Some("query"));
            }
        }
    }

    #[test]
    fn parse_stream_rejects_non_stream_format() {
        let err = parse_cli_args(["search", "test", "--stream", "--format", "json"])
            .expect_err("must fail");
        assert!(
            err.to_string()
                .contains("stream mode requires --format jsonl or --format toon")
        );
    }

    #[test]
    fn parse_watch_mode_override_flags() {
        let input = parse_cli_args(["status", "--no-watch-mode"]).unwrap();
        assert_eq!(input.overrides.allow_background_indexing, Some(false));
    }

    #[test]
    fn footprint_requires_current_complete_store_status() {
        let args = ["status", "--index-dir", "store", "--footprint"];
        assert!(parse_cli_args(args).unwrap().footprint);
        assert!(parse_cli_args(["status", "--footprint"]).is_err());
        assert!(parse_cli_args(["status", "--index-dir", "--footprint"]).is_err());
        assert!(parse_cli_args(["index", "--config", "--footprint"]).is_err());
        assert!(parse_cli_args(["index", "--roots", "--footprint"]).is_err());
        assert!(parse_cli_args(["index", "--exclude", "--footprint"]).is_err());
        assert!(parse_cli_args(["search", "--footprint"]).is_err());
        assert!(parse_cli_args(["search", "--footprint=false"]).is_err());
        let literal = parse_cli_args(["search", "--", "--footprint"]).unwrap();
        assert_eq!(literal.query.as_deref(), Some("--footprint"));
        assert!(parse_cli_args(["index", "--index-dir", "store", "--footprint"]).is_err());
        for flag in ["--footprint", "--previous", "--authority-receipt=head"] {
            assert!(parse_cli_args(args.into_iter().chain([flag])).is_err());
        }
    }

    #[test]
    fn parse_index_dir_override() {
        let input = parse_cli_args(["status", "--index-dir", "/tmp/fsfs-index"]).unwrap();
        assert_eq!(input.index_dir, Some(PathBuf::from("/tmp/fsfs-index")));
    }

    #[test]
    fn parse_index_flags() {
        let input = parse_cli_args(["index", "--full", "--watch"]).unwrap();
        assert_eq!(input.command, CliCommand::Index);
        assert!(input.full_reindex);
        assert!(input.watch);
        assert_eq!(input.overrides.allow_background_indexing, Some(true));
    }

    #[test]
    fn parse_index_watch_preserves_background_override_order() {
        for (flags, expected) in [
            (["--watch", "--no-watch-mode"], false),
            (["--no-watch-mode", "--watch"], true),
            (["--watch-mode", "--no-watch-mode"], false),
            (["--no-watch-mode", "--watch-mode"], true),
        ] {
            let input = parse_cli_args(["index", "/tmp/corpus", flags[0], flags[1]])
                .expect("parse ordered background request");
            assert_eq!(input.command, CliCommand::Index);
            assert_eq!(input.target_path, Some(PathBuf::from("/tmp/corpus")));
            assert_eq!(input.overrides.allow_background_indexing, Some(expected));
        }
    }

    #[test]
    fn parse_plain_index_is_a_one_shot_request() {
        let input = parse_cli_args(["index", "/tmp/corpus"]).unwrap();
        assert_eq!(input.command, CliCommand::Index);
        assert!(!input.watch);
        assert_eq!(input.overrides.allow_background_indexing, None);
    }

    #[test]
    fn parse_watch_command_sets_watch_mode_and_path() {
        let input = parse_cli_args(["watch", "/tmp/corpus"]).unwrap();
        assert_eq!(input.command, CliCommand::Watch);
        assert!(input.watch);
        assert_eq!(input.target_path, Some(PathBuf::from("/tmp/corpus")));
        assert_eq!(input.overrides.allow_background_indexing, Some(true));
    }

    #[test]
    fn parse_force_alias_for_full_reindex() {
        let input = parse_cli_args(["index", "--force"]).unwrap();
        assert!(input.full_reindex);
    }

    #[test]
    fn parse_upgrade_reuse_policy_spellings_and_equals_form() {
        for command in ["index", "watch", "daemon"] {
            assert_eq!(
                parse_cli_args([command]).unwrap().overrides.upgrade_reuse,
                None,
                "omitting the flag must preserve file and environment policy"
            );
            for (value, expected) in [
                ("same-executable", UpgradeReusePolicy::SameExecutable),
                ("same_executable", UpgradeReusePolicy::SameExecutable),
                (
                    "compatible-contract",
                    UpgradeReusePolicy::CompatibleContract,
                ),
                (
                    "compatible_contract",
                    UpgradeReusePolicy::CompatibleContract,
                ),
            ] {
                for args in [
                    vec![
                        command.to_owned(),
                        "--upgrade-reuse".to_owned(),
                        value.to_owned(),
                    ],
                    vec![command.to_owned(), format!("--upgrade-reuse={value}")],
                ] {
                    let input = parse_cli_args(args).expect("parse upgrade reuse policy");
                    assert_eq!(input.overrides.upgrade_reuse, Some(expected));
                    assert!(!input.full_reindex);
                }
            }
        }
    }

    #[test]
    fn parse_upgrade_reuse_rejects_missing_and_invalid_policy() {
        let missing = parse_cli_args(["index", "--upgrade-reuse"])
            .expect_err("a reuse policy must be explicit");
        assert!(matches!(
            missing,
            SearchError::InvalidConfig { field, value, reason }
                if field == "cli.flag" && value == "--upgrade-reuse" && reason == "missing value"
        ));
        for value in ["", "always", "compatible", "--full"] {
            let error = parse_cli_args(["index", "--upgrade-reuse", value])
                .expect_err("invalid reuse policy must fail closed");
            assert!(matches!(
                error,
                SearchError::InvalidConfig { field, value: actual, reason }
                    if field == "cli.indexing.upgrade_reuse"
                        && actual == value
                        && reason.contains("same-executable|compatible-contract")
            ));
        }
    }

    #[test]
    fn parse_upgrade_reuse_last_value_wins_without_disabling_full_reindex() {
        for (first, last, expected) in [
            (
                "same-executable",
                "compatible-contract",
                UpgradeReusePolicy::CompatibleContract,
            ),
            (
                "compatible-contract",
                "same-executable",
                UpgradeReusePolicy::SameExecutable,
            ),
        ] {
            let input =
                parse_cli_args(["index", "--upgrade-reuse", first, "--upgrade-reuse", last])
                    .expect("last explicit policy wins");
            assert_eq!(input.overrides.upgrade_reuse, Some(expected));
        }
        for rebuild_flag in ["--full", "--force"] {
            for args in [
                [
                    "index",
                    rebuild_flag,
                    "--upgrade-reuse",
                    "compatible-contract",
                ],
                [
                    "index",
                    "--upgrade-reuse",
                    "compatible-contract",
                    rebuild_flag,
                ],
            ] {
                let input = parse_cli_args(args).expect("full rebuild with reuse configured");
                assert!(
                    input.full_reindex,
                    "explicit rebuild must remain authoritative"
                );
                assert_eq!(
                    input.overrides.upgrade_reuse,
                    Some(UpgradeReusePolicy::CompatibleContract)
                );
            }
        }
    }

    #[test]
    fn parsed_upgrade_reuse_overrides_file_and_environment() {
        for (requested, other, expected) in [
            (
                "same-executable",
                "compatible_contract",
                UpgradeReusePolicy::SameExecutable,
            ),
            (
                "compatible-contract",
                "same_executable",
                UpgradeReusePolicy::CompatibleContract,
            ),
        ] {
            let input = parse_cli_args(["index", "--upgrade-reuse", requested]).unwrap();
            let file = format!("[indexing]\nupgrade_reuse = \"{other}\"\n");
            let env = std::collections::HashMap::from([(
                "FRANKENSEARCH_INDEXING_UPGRADE_REUSE".to_owned(),
                other.to_owned(),
            )]);
            let loaded = crate::config::load_from_str(
                Some(&file),
                None,
                &env,
                &input.overrides,
                Path::new("/home/tester"),
            )
            .expect("resolve parsed policy over file and environment");
            assert_eq!(loaded.config.indexing.upgrade_reuse, expected);
        }
    }

    #[test]
    fn parse_download_with_model() {
        let input = parse_cli_args(["download", "potion-multilingual-128M"]).unwrap();
        assert_eq!(input.command, CliCommand::Download);
        assert_eq!(
            input.model_name.as_deref(),
            Some("potion-multilingual-128M")
        );
    }

    #[test]
    fn parse_download_without_model() {
        let input = parse_cli_args(["download"]).unwrap();
        assert_eq!(input.command, CliCommand::Download);
        assert!(input.model_name.is_none());
    }

    #[test]
    fn parse_download_models_alias() {
        let input = parse_cli_args(["download-models"]).unwrap();
        assert_eq!(input.command, CliCommand::Download);
    }

    #[test]
    fn parse_download_flags() {
        let input = parse_cli_args([
            "download-models",
            "--model",
            "all-MiniLM-L6-v2",
            "--list",
            "--output",
            "/tmp/models",
            "--force",
        ])
        .unwrap();
        assert_eq!(input.command, CliCommand::Download);
        assert_eq!(input.model_name.as_deref(), Some("all-MiniLM-L6-v2"));
        assert!(input.download_list);
        assert!(!input.download_verify);
        assert_eq!(
            input.download_output_dir,
            Some(PathBuf::from("/tmp/models"))
        );
        assert!(input.full_reindex);
    }

    #[test]
    fn verify_loader_requires_one_model_and_selects_local_verification() {
        let input = parse_cli_args(["download-models", "potion-base-8m", "--verify-loader"])
            .expect("exact model verification");
        assert!(input.download_verify && input.download_verify_loader);
        assert!(parse_cli_args(["download-models", "--verify-loader"]).is_err());
        assert!(
            parse_cli_args([
                "download-models",
                "potion-base-8m",
                "--verify-loader",
                "--list"
            ])
            .is_err()
        );
        assert!(parse_cli_args(["status", "--verify-loader"]).is_err());
    }

    #[test]
    fn parse_download_rejects_list_and_verify_together() {
        let err = parse_cli_args(["download-models", "--list", "--verify"]).expect_err("must fail");
        assert!(
            err.to_string()
                .contains("use either --list or --verify, not both")
        );
    }

    #[test]
    fn parse_filter_flag() {
        let input = parse_cli_args(["search", "query", "--filter", "type:rs"]).unwrap();
        assert_eq!(input.filter.as_deref(), Some("type:rs"));
        assert!(!input.visibility_scope);
    }

    #[test]
    fn parse_visibility_scope_flag_and_reject_invalid_combinations() {
        let input = parse_cli_args([
            "search",
            "query",
            "--filter",
            "path:public",
            "--visibility-scope",
        ])
        .unwrap();
        assert!(input.visibility_scope);
        assert_eq!(input.filter.as_deref(), Some("path:public"));

        let flag_first = parse_cli_args([
            "search",
            "--visibility-scope",
            "--filter",
            "path:public",
            "query",
        ])
        .unwrap();
        assert!(flag_first.visibility_scope);
        assert_eq!(flag_first.query.as_deref(), Some("query"));
        assert_eq!(flag_first.filter.as_deref(), Some("path:public"));

        let authority = parse_cli_args([
            "search",
            "query",
            "--authority-receipt",
            "/tmp/receipt.json",
            "--authority-mode",
            "lexical",
            "--visibility-scope",
        ])
        .unwrap();
        assert!(authority.visibility_scope);

        let non_search = parse_cli_args(["status", "--visibility-scope"]).expect_err("must fail");
        assert!(
            non_search
                .to_string()
                .contains("--visibility-scope is only valid with `search`")
        );

        let err = parse_cli_args([
            "search",
            "query",
            "--authority-receipt",
            "/tmp/receipt.json",
            "--authority-mode",
            "source-only",
            "--visibility-scope",
        ])
        .expect_err("must fail");
        assert!(
            err.to_string()
                .contains("--visibility-scope requires a complete native snapshot")
        );
    }

    #[test]
    fn parse_search_requires_query() {
        let err = parse_cli_args(["search"]).expect_err("must fail");
        assert!(err.to_string().contains("missing search query argument"));
    }

    #[test]
    fn parse_search_query_starting_with_dash() {
        let input = parse_cli_args(["search", "-secret-token"]).unwrap();
        assert_eq!(input.command, CliCommand::Search);
        assert_eq!(input.query.as_deref(), Some("-secret-token"));
    }

    #[test]
    fn parse_search_query_after_double_dash() {
        let input = parse_cli_args(["search", "--", "--limit"]).unwrap();
        assert_eq!(input.command, CliCommand::Search);
        assert_eq!(input.query.as_deref(), Some("--limit"));
    }

    #[test]
    fn parse_search_query_after_flags() {
        let input = parse_cli_args(["search", "--format", "json", "latency"]).unwrap();
        assert_eq!(input.command, CliCommand::Search);
        assert_eq!(input.format, OutputFormat::Json);
        assert_eq!(input.query.as_deref(), Some("latency"));
    }

    #[test]
    fn parse_search_query_after_flags_with_double_dash() {
        let input = parse_cli_args(["search", "--format", "json", "--", "-secret-token"]).unwrap();
        assert_eq!(input.command, CliCommand::Search);
        assert_eq!(input.format, OutputFormat::Json);
        assert_eq!(input.query.as_deref(), Some("-secret-token"));
    }

    #[test]
    fn parse_search_double_dash_requires_query() {
        let err = parse_cli_args(["search", "--"]).expect_err("must fail");
        assert!(err.to_string().contains("missing query after '--'"));
    }

    #[test]
    fn parse_explain_requires_result_id() {
        let err = parse_cli_args(["explain"]).expect_err("must fail");
        assert!(
            err.to_string()
                .contains("missing result identifier argument")
        );
    }

    #[test]
    fn parse_explain_result_id() {
        let input = parse_cli_args(["explain", "hit_123"]).unwrap();
        assert_eq!(input.command, CliCommand::Explain);
        assert_eq!(input.result_id.as_deref(), Some("hit_123"));
    }

    #[test]
    fn parse_config_list() {
        let input = parse_cli_args(["config", "list"]).unwrap();
        assert_eq!(input.command, CliCommand::Config);
        assert_eq!(input.config_action, Some(ConfigAction::Show));
    }

    #[test]
    fn parse_config_get() {
        let input = parse_cli_args(["config", "get", "search.default_limit"]).unwrap();
        assert_eq!(
            input.config_action,
            Some(ConfigAction::Get {
                key: "search.default_limit".to_string()
            })
        );
    }

    #[test]
    fn parse_config_set() {
        let input = parse_cli_args(["config", "set", "search.default_limit", "50"]).unwrap();
        assert_eq!(
            input.config_action,
            Some(ConfigAction::Set {
                key: "search.default_limit".to_string(),
                value: "50".to_string()
            })
        );
    }

    #[test]
    fn parse_config_reset() {
        let input = parse_cli_args(["config", "reset"]).unwrap();
        assert_eq!(input.config_action, Some(ConfigAction::Reset));
    }

    #[test]
    fn parse_config_alias() {
        let input = parse_cli_args(["cfg", "ls"]).unwrap();
        assert_eq!(input.command, CliCommand::Config);
        assert_eq!(input.config_action, Some(ConfigAction::Show));
    }

    #[test]
    fn parse_config_show_init_validate() {
        let show = parse_cli_args(["config", "show"]).unwrap();
        assert_eq!(show.config_action, Some(ConfigAction::Show));

        let init = parse_cli_args(["config", "init"]).unwrap();
        assert_eq!(init.config_action, Some(ConfigAction::Init));

        let validate = parse_cli_args(["config", "validate"]).unwrap();
        assert_eq!(validate.config_action, Some(ConfigAction::Validate));
    }

    #[test]
    fn parse_completions_requires_shell() {
        let err = parse_cli_args(["completions"]).expect_err("must fail");
        assert!(err.to_string().contains("missing shell argument"));
    }

    #[test]
    fn parse_completions_shell() {
        let input = parse_cli_args(["completions", "fish"]).unwrap();
        assert_eq!(input.command, CliCommand::Completions);
        assert_eq!(input.completion_shell, Some(CompletionShell::Fish));
    }

    #[test]
    fn parse_update_check_flag() {
        let input = parse_cli_args(["update", "--check"]).unwrap();
        assert_eq!(input.command, CliCommand::Update);
        assert!(input.update_check_only);
    }

    #[test]
    fn parse_update_rollback_flag() {
        let input = parse_cli_args(["update", "--rollback"]).unwrap();
        assert_eq!(input.command, CliCommand::Update);
        assert!(input.update_rollback);
        assert!(input.update_rollback_version.is_none());
    }

    #[test]
    fn parse_update_rollback_with_version() {
        let input = parse_cli_args(["update", "--rollback", "v0.1.0"]).unwrap();
        assert!(input.update_rollback);
        assert_eq!(input.update_rollback_version.as_deref(), Some("v0.1.0"));
    }

    #[test]
    fn parse_rollback_rejects_non_update_commands() {
        let err = parse_cli_args(["status", "--rollback"]).expect_err("must fail");
        assert!(
            err.to_string()
                .contains("only valid for the update command"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn parse_check_rejects_non_update_commands() {
        let err = parse_cli_args(["status", "--check"]).expect_err("must fail");
        assert!(
            err.to_string()
                .contains("only valid for the update command")
        );
    }

    #[test]
    fn parse_uninstall_flags() {
        let input = parse_cli_args(["uninstall", "--purge", "--yes", "--dry-run"]).unwrap();
        assert_eq!(input.command, CliCommand::Uninstall);
        assert!(input.uninstall_purge);
        assert!(input.uninstall_yes);
        assert!(input.uninstall_dry_run);
    }

    #[test]
    fn parse_uninstall_flags_reject_non_uninstall_commands() {
        for flag in ["--purge", "--yes", "--dry-run"] {
            let err = parse_cli_args(["status", flag]).expect_err("must fail");
            assert!(
                err.to_string()
                    .contains("only valid for the uninstall command"),
                "unexpected error for {flag}: {err}"
            );
        }
    }

    #[test]
    fn parse_global_output_flags() {
        let input = parse_cli_args(["status", "--verbose", "--quiet", "--no-color"]).unwrap();
        assert!(input.verbose);
        assert!(input.quiet);
        assert!(input.no_color);
    }

    #[test]
    fn invalid_format_returns_error() {
        let err = parse_cli_args(["status", "--format", "xml"]).expect_err("must fail");
        let msg = err.to_string();
        assert!(msg.contains("expected table|json|csv|jsonl|toon"));
    }

    #[test]
    fn invalid_config_action_returns_error() {
        let err = parse_cli_args(["config", "drop"]).expect_err("must fail");
        let msg = err.to_string();
        assert!(msg.contains("expected show|get|set|init|validate|reset"));
    }

    #[test]
    fn auto_mode_tty_no_command_launches_tui() {
        assert_eq!(
            detect_auto_mode(CliCommand::Status, true, CommandSource::ImplicitDefault),
            Some(CliCommand::Tui)
        );
    }

    #[test]
    fn auto_mode_pipe_no_command_returns_none() {
        assert_eq!(
            detect_auto_mode(CliCommand::Status, false, CommandSource::ImplicitDefault),
            None
        );
    }

    #[test]
    fn auto_mode_explicit_status_stays_cli() {
        assert_eq!(
            detect_auto_mode(CliCommand::Status, true, CommandSource::Explicit),
            Some(CliCommand::Status)
        );
    }

    #[test]
    fn auto_mode_explicit_command_always_works() {
        assert_eq!(
            detect_auto_mode(CliCommand::Search, false, CommandSource::Explicit),
            Some(CliCommand::Search)
        );
        assert_eq!(
            detect_auto_mode(CliCommand::Tui, false, CommandSource::Explicit),
            Some(CliCommand::Tui)
        );
    }

    #[test]
    fn resolve_output_format_defaults_to_jsonl_on_non_tty() {
        assert_eq!(
            resolve_output_format(OutputFormat::Table, false, false),
            OutputFormat::Jsonl
        );
    }

    #[test]
    fn resolve_output_format_keeps_table_on_tty() {
        assert_eq!(
            resolve_output_format(OutputFormat::Table, false, true),
            OutputFormat::Table
        );
    }

    #[test]
    fn resolve_output_format_respects_explicit_override() {
        assert_eq!(
            resolve_output_format(OutputFormat::Table, true, false),
            OutputFormat::Table
        );
        assert_eq!(
            resolve_output_format(OutputFormat::Json, true, false),
            OutputFormat::Json
        );
    }

    #[test]
    fn output_format_display() {
        assert_eq!(OutputFormat::Table.to_string(), "table");
        assert_eq!(OutputFormat::Json.to_string(), "json");
        assert_eq!(OutputFormat::Csv.to_string(), "csv");
        assert_eq!(OutputFormat::Jsonl.to_string(), "jsonl");
        assert_eq!(OutputFormat::Toon.to_string(), "toon");
    }

    #[test]
    fn output_format_roundtrip() {
        for fmt_str in ["table", "json", "csv", "jsonl", "toon"] {
            let fmt = OutputFormat::from_str(fmt_str).unwrap();
            assert_eq!(fmt.to_string(), fmt_str);
        }
    }

    #[test]
    fn all_command_names_parseable() {
        for name in CliCommand::ALL_NAMES {
            let parsed = match *name {
                "search" => parse_cli_args(["search", "q"]),
                "explain" => parse_cli_args(["explain", "result-id"]),
                "completions" => parse_cli_args(["completions", "bash"]),
                "delete" => parse_cli_args(["delete", "doc-id"]),
                "export" => parse_cli_args(["export", "--authority-receipt", "current.json"]),
                "fetch" => parse_cli_args([
                    "fetch",
                    "--authority-receipt",
                    "current.json",
                    "--doc-id",
                    "doc-id",
                ]),
                "recover" => parse_cli_args(["recover", "--authority-receipt", "attempt.json"]),
                "repair" => parse_cli_args(authority_repair_arguments()),
                "rollback" => parse_cli_args([
                    "rollback",
                    "--authority-receipt=current.json",
                    "--authority-target-receipt=retained.json",
                    "--authority-output-receipt=rollback.json",
                ]),
                _ => parse_cli_args([*name]),
            };
            let _input = parsed.expect(name);
        }
    }

    #[test]
    fn exit_codes_standard() {
        assert_eq!(exit_code::OK, 0);
        assert_eq!(exit_code::RUNTIME_ERROR, 1);
        assert_eq!(exit_code::USAGE_ERROR, 2);
        assert_eq!(exit_code::INTERRUPTED, 130);
    }

    #[test]
    fn empty_args_defaults() {
        let input = parse_cli_args::<[&str; 0], _>([]).unwrap();
        assert_eq!(input.command, CliCommand::Status);
        assert_eq!(input.command_source, CommandSource::ImplicitDefault);
        assert_eq!(input.format, OutputFormat::Table);
        assert!(!input.format_explicit);
        assert!(input.query.is_none());
        assert!(!input.stream);
    }

    #[test]
    fn parse_expand_flag_for_search() {
        let input = parse_cli_args(["search", "query", "--expand"]).unwrap();
        assert_eq!(input.command, CliCommand::Search);
        assert!(input.expand);
        assert_eq!(input.query.as_deref(), Some("query"));
    }

    #[test]
    fn parse_expand_off_by_default() {
        let input = parse_cli_args(["search", "query"]).unwrap();
        assert!(!input.expand);
    }

    #[test]
    fn parse_expand_rejects_non_search_commands() {
        let err = parse_cli_args(["status", "--expand"]).expect_err("must fail");
        assert!(
            err.to_string()
                .contains("--expand is only valid for the search command"),
            "unexpected error: {err}"
        );
    }

    // ── bd-rh0t: advertised operator-command census ─────────────────────
    //
    // Every fsfs command string advertised by any runtime surface (status,
    // doctor, degradation advice, lifecycle advisor, profiling payloads,
    // help text, completion scripts, doc comments) must parse through the
    // real CLI under the exact advertised argv. The census is the single
    // registry: the source scan below fails closed on any advertised string
    // that is not registered here, and the formerly fictional forms are
    // pinned as rejected.

    /// Normalized advertised commands (placeholders canonicalized to `<X>`).
    const ADVERTISED_COMMAND_CENSUS: &[&str] = &[
        "fsfs index <X>",
        "fsfs index",
        "fsfs index --full",
        "fsfs index --complete-quality --index-dir <X>",
        "fsfs index . --full --index-dir <X>",
        "fsfs watch",
        "fsfs doctor",
        "fsfs doctor --fast-only",
        "fsfs doctor --quality-only",
        "fsfs doctor --index-dir <X> --format json",
        "fsfs status",
        "fsfs status --format json",
        "fsfs status --index-dir <X> --format json",
        "fsfs search <X>",
        "fsfs search --fast-only --format json -- <X>",
        "fsfs search --rerank --format json -- <X>",
        "fsfs search --index-dir <X> --format json -- <X>",
        "fsfs config validate --format json",
        "fsfs config get search.quality_timeout_ms",
        "fsfs download-models",
        "fsfs download-models --verify",
        "fsfs download-models --list",
        "fsfs download-models --model <X> --force",
        "fsfs download-models --model <X> --verify",
        "fsfs explain <X>",
        "fsfs explain R<n>",
        "fsfs daemon --daemon-socket <X>",
        "fsfs daemon --stop",
        "fsfs help",
        "fsfs update",
        "fsfs update --check",
        "fsfs uninstall --yes --dry-run --purge",
    ];

    /// Commands `main` dispatches before `parse_cli_args` ever sees argv. The
    /// binary's own tests prove them (`tests/live_search_command.rs` and
    /// `tests/recovery_cli.rs`); this scan verifies each dispatch in `main.rs`.
    const PRE_DISPATCH_COMMANDS: &[(&str, &str)] = &[
        ("fsfs live-search", "\"live-search\""),
        ("fsfs recover", "\"recover\""),
    ];

    /// Advertised forms that must NEVER parse: the fictional dry-run flags
    /// this contract retired, the nonexistent profile/repro/trace
    /// subcommands, and the nonexistent fsfsctl binary's grammar.
    const FORMERLY_FICTIONAL_COMMANDS: &[&str] = &[
        "doctor --retention-audit --dry-run",
        "compact --dry-run",
        "index --rebuild . --dry-run",
        "config set search.quality_timeout_ms 1000 --dry-run",
        "profile replay --run-id run-1 --kind heap",
        "profile rollback --lever-id lever-1 --restore baseline",
        "repro capture",
        "trace query --trace-id t-1",
        "policy set ingest.naive=true",
    ];

    /// Canonicalize one advertised command string: collapse whitespace and
    /// map every placeholder shape (`<…>`, `{…}`, `$VAR`, `ALLCAPS`) to one
    /// token so `fsfs index <path>` and `fsfs index {}` census identically.
    fn normalize_advertised(command: &str) -> String {
        command
            .split_whitespace()
            .map(|token| {
                let unquoted = token
                    .strip_prefix('\'')
                    .and_then(|inner| inner.strip_suffix('\''))
                    .or_else(|| {
                        token
                            .strip_prefix('"')
                            .and_then(|inner| inner.strip_suffix('"'))
                    })
                    .unwrap_or(token);
                let placeholder = (unquoted.starts_with('<') && unquoted.ends_with('>'))
                    || (unquoted.starts_with('{') && unquoted.ends_with('}'))
                    || unquoted.starts_with('$')
                    || (unquoted.len() > 1
                        && unquoted.chars().all(|c| c.is_ascii_uppercase() || c == '_'));
                if placeholder { "<X>" } else { token }
            })
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// Substitute census placeholders with concrete, parseable argv values
    /// and drop the `fsfs` argv0 the parser never sees.
    fn census_argv(command: &str) -> Vec<String> {
        command
            .split_whitespace()
            .skip_while(|token| *token == "fsfs")
            .map(|token| if token == "<X>" { "." } else { token })
            .map(str::to_owned)
            .collect()
    }

    #[test]
    fn advertised_operator_commands_parse_through_the_real_cli() {
        for advertised in ADVERTISED_COMMAND_CENSUS {
            let argv = census_argv(advertised);
            let parsed = parse_cli_args(argv.iter().map(String::as_str)).unwrap_or_else(|error| {
                panic!("advertised command {advertised:?} must parse: {error}")
            });
            let expected = match argv[0].as_str() {
                "index" => CliCommand::Index,
                "watch" => CliCommand::Watch,
                "doctor" => CliCommand::Doctor,
                "status" => CliCommand::Status,
                "search" => CliCommand::Search,
                "config" => CliCommand::Config,
                "download-models" => CliCommand::Download,
                "explain" => CliCommand::Explain,
                "daemon" => CliCommand::Daemon,
                "help" => CliCommand::Help,
                "update" => CliCommand::Update,
                "uninstall" => CliCommand::Uninstall,
                other => panic!("census entry names an unmapped command: {other}"),
            };
            assert_eq!(
                parsed.command, expected,
                "advertised command {advertised:?} parsed to the wrong command"
            );
        }
    }

    #[test]
    fn formerly_fictional_commands_fail_with_actionable_errors() {
        for fictional in FORMERLY_FICTIONAL_COMMANDS {
            let argv: Vec<&str> = fictional.split_whitespace().collect();
            let Err(error) = parse_cli_args(argv) else {
                panic!("formerly fictional command {fictional:?} parsed");
            };
            let message = error.to_string();
            assert!(
                message.contains("unknown command")
                    || message.contains("only valid for")
                    || message.contains("unknown")
                    || message.contains("expected"),
                "rejection of {fictional:?} must be actionable, got: {message}"
            );
        }
    }

    /// The degradation advisor's runtime-emitted commands, enumerated for
    /// every failure kind, must each be census-registered and parseable.
    #[test]
    fn degradation_advisor_commands_are_censused_and_parse() {
        use crate::degradation_advisor::{
            DegradationAdvice, DegradationAdviceInput, DegradationFailureKind,
        };

        let failures = [
            DegradationFailureKind::RefinementFailed,
            DegradationFailureKind::LexicalFallback,
            DegradationFailureKind::ModelUnavailable,
            DegradationFailureKind::ArtifactIntegrityFailure,
            DegradationFailureKind::MissingQualityModel,
            DegradationFailureKind::UnverifiableEmbeddingSpace,
            DegradationFailureKind::VectorProducerMismatch,
            DegradationFailureKind::Timeout,
            DegradationFailureKind::IndexIncompatible,
            DegradationFailureKind::CorruptIndex,
            DegradationFailureKind::CacheMiss,
            DegradationFailureKind::SemanticZeroSignal,
            DegradationFailureKind::AnnZeroSignal,
            DegradationFailureKind::HashControlGeneration,
        ];
        let mut emitted = Vec::new();
        for failure in failures {
            let advice = DegradationAdvice::from_input(DegradationAdviceInput {
                failure,
                query: "<query>",
                index_dir: Some(Path::new("<index-dir>")),
                original_error: None,
                replay_command: None,
            });
            for action in advice.next_actions {
                if let Some(command) = action.command {
                    emitted.push(command);
                }
            }
            emitted.push(advice.replay_command);
        }
        assert!(
            emitted.len() >= 8,
            "degradation census must cover every failure kind"
        );
        for command in emitted {
            let normalized = normalize_advertised(&command);
            assert!(
                ADVERTISED_COMMAND_CENSUS.contains(&normalized.as_str()),
                "degradation advice emits uncensused command {command:?} (normalized {normalized:?})"
            );
            let argv = census_argv(&normalized);
            parse_cli_args(argv.iter().map(String::as_str)).unwrap_or_else(|error| {
                panic!("degradation advice command {command:?} must parse: {error}")
            });
        }
    }

    /// Profiling payloads must never advertise a nonexistent `fsfs profile`
    /// subcommand; replay and rollback commands name real tools only.
    #[test]
    fn profiling_payloads_advertise_no_fictional_fsfs_commands() {
        use crate::profiling::{ProfileWorkflow, crawl_ingest_optimization_track};

        let workflow = ProfileWorkflow::for_dataset_profile("small sample");
        for artifact in workflow.artifact_manifest("census-run") {
            let (wrapper, child) = artifact
                .replay_command
                .rsplit_once(" fsfs ")
                .expect("profiler must invoke fsfs");
            assert!(wrapper.contains("'./profiles/small sample/"));
            let args = child.split_ascii_whitespace();
            let input = parse_cli_args(args.clone()).expect("wrapped search must parse");
            assert_eq!(input.command, CliCommand::Search);
            assert_eq!(input.query.as_deref(), Some("retry"));
            assert!(parse_cli_args(args.chain(["--mode", "benchmark"])).is_err());
        }
        let track = crawl_ingest_optimization_track();
        for item in &track.proof_checklist {
            assert!(
                !item.replay_command.contains("fsfs profile"),
                "proof checklist replay must not name a fictional subcommand"
            );
        }
        for guardrail in &track.rollback_guardrails {
            assert_eq!(
                guardrail
                    .rollback_command
                    .lines()
                    .filter(|line| !line.starts_with('#'))
                    .collect::<Vec<_>>(),
                [
                    "cargo test -p frankensearch-fsfs --test benchmark_baseline_matrix -- --nocapture"
                ]
            );
            assert!(
                !guardrail.rollback_command.contains("fsfs profile"),
                "rollback guardrail must not name a fictional subcommand"
            );
        }
    }

    /// Completion scripts cover parser commands and the installed recovery
    /// process boundary without reviving fictional commands.
    #[test]
    fn help_and_completion_advertisements_match_the_parser() {
        for shell in [
            CompletionShell::Bash,
            CompletionShell::Zsh,
            CompletionShell::Fish,
            CompletionShell::PowerShell,
        ] {
            let script = crate::runtime::completion_script(shell);
            for name in CliCommand::ALL_NAMES {
                assert!(
                    script.contains(name),
                    "{shell:?} completion is missing parser command {name}"
                );
            }
            for fictional in ["profile", "repro", "trace", "fsfsctl"] {
                assert!(
                    !script.contains(fictional),
                    "{shell:?} completion advertises fictional command {fictional}"
                );
            }
            assert!(
                script.contains("recover"),
                "{shell:?} completion is missing the recovery process entry point"
            );
        }
    }

    #[test]
    fn completion_scripts_advertise_upgrade_reuse_values() {
        for shell in [
            CompletionShell::Bash,
            CompletionShell::Zsh,
            CompletionShell::Fish,
            CompletionShell::PowerShell,
        ] {
            let script = crate::runtime::completion_script(shell);
            assert!(script.contains("upgrade-reuse"), "{shell:?}");
            for value in ["same-executable", "compatible-contract"] {
                assert!(script.contains(value), "{shell:?} is missing {value}");
                parse_cli_args(["index", "--upgrade-reuse", value])
                    .expect("completed policy must parse");
            }
        }
    }

    /// Scan non-test source for backtick-quoted `fsfs …` strings and require
    /// each to be census-registered. This is the anti-drift guard: a new
    /// advertised command that never reaches the census fails CI here.
    #[test]
    fn source_scan_finds_no_uncensused_advertised_command() {
        let src_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut found = Vec::new();
        let mut stack = vec![src_root];
        while let Some(dir) = stack.pop() {
            for entry in std::fs::read_dir(&dir).expect("read src dir") {
                let path = entry.expect("src entry").path();
                if path.is_dir() {
                    stack.push(path);
                } else if path.extension().is_some_and(|ext| ext == "rs") {
                    let text = std::fs::read_to_string(&path).expect("read source file");
                    // Test modules pin rejected fictional strings on purpose;
                    // they are not advertisements.
                    let production = text.split("#[cfg(test)]").next().unwrap_or(&text);
                    let mut rest = production;
                    while let Some(start) = rest.find("`fsfs ") {
                        let after = &rest[start + 1..];
                        let end = after
                            .find('`')
                            .expect("backtick-quoted fsfs string must terminate");
                        found.push((path.clone(), after[..end].to_owned()));
                        rest = &after[end + 1..];
                    }
                }
            }
        }
        assert!(!found.is_empty(), "the scan itself must not be vacuous");
        let main_source =
            std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("src/main.rs"))
                .expect("read main.rs");
        for (command, dispatch) in PRE_DISPATCH_COMMANDS {
            assert!(
                main_source.contains(dispatch),
                "main.rs no longer dispatches `{command}` before the CLI parser"
            );
        }
        for (path, command) in found {
            let normalized = normalize_advertised(&command);
            if PRE_DISPATCH_COMMANDS.iter().any(|(prefix, _)| {
                normalized == *prefix || normalized.starts_with(&format!("{prefix} "))
            }) {
                continue;
            }
            assert!(
                ADVERTISED_COMMAND_CENSUS.contains(&normalized.as_str()),
                "{} advertises uncensused command `{command}` (normalized `{normalized}`); \
                 register it in ADVERTISED_COMMAND_CENSUS and prove it parses, or remove it",
                path.display()
            );
        }
    }
}
