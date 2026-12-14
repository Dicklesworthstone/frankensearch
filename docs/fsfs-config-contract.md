# fsfs Configuration Contract v1

Issue: `bd-2hz.13`  
Parent: `bd-2hz`

## Goal

Define the canonical fsfs configuration model, precedence rules, validation semantics, and diagnostics contract so downstream implementation beads can consume one unambiguous source of truth.

This contract is normative for both fsfs UX modes:

- agent-first CLI
- deluxe TUI

Artifacts:

- Schema: `schemas/fsfs-config-v1.schema.json`
- Valid fixtures: `schemas/fixtures/fsfs-config-*.json`
- Invalid fixtures: `schemas/fixtures-invalid/fsfs-config-invalid-*.json`
- Checker: `scripts/check_fsfs_config_contract.sh`

## Source Precedence (Normative)

Exact precedence order (highest to lowest):

1. CLI flags
2. environment variables
3. config file
4. compiled defaults

No component may override this order.

## Config File Location Policy

The project file is `.frankensearch/config.toml` under the nearest Git root.
Outside a Git repository, fsfs looks under the current directory. The project
file takes precedence over the user file. An explicit `--config PATH` selects
a single file and still allows environment and CLI overrides.

When `XDG_CONFIG_HOME` is set, the user file is
`${XDG_CONFIG_HOME}/frankensearch/config.toml`. Otherwise fsfs uses
`~/.config/frankensearch/config.toml`.

`fsfs config validate --format json` lists the selected file paths.

Path expansion rule:

- Any path value starting with `~` MUST expand to the current user home directory before validation.

## Configuration Sections

## `[discovery]`

- `roots: string[]` (default: `[$HOME]`)
- `exclude_patterns: string[]`
- `text_selection_mode: "blocklist" | "allowlist"` (default: `blocklist`)
- `binary_blocklist_extensions: string[]`
- `max_file_size_mb: int` (`1..1024`)
- `follow_symlinks: bool`

Bare component exclusions apply at and below the actual selected root. An
ancestor named `build` does not reject `build/notes`, while a selected root
named `build` and excluded descendants remain rejected. Custom path and glob
exclusions retain their full-path behavior. Relative roots and roots containing
`.` or `..` are resolved before root admission, and watchers reuse that boundary
for absolute event paths. Normalization preserves final symlinks for the
configured follow policy.

Discovery skips hidden entries and applies the same ignore files as ripgrep:
`.ignore` files, plus `.gitignore`, `.git/info/exclude` and the global Git
excludes file inside a Git repository. Git rules are scoped the way Git scopes
them. A directory that contains a `.git` directory, a `.git` file (a linked
worktree or submodule) or a `.jj` directory starts a nested repository. Below
it, only that repository's own `.gitignore` and `info/exclude` apply; the
enclosing repository's rules do not, just as `git status` in the outer
repository never looks inside it. `.ignore` files apply across repository
boundaries. To keep paths inside nested repositories out of an index, put the
rule in a `.ignore` file at the indexed root, in the nested repository's own
ignore files, or in `exclude_patterns`. `git check-ignore --no-index` matches
patterns without regard to repository boundaries, so it can report such paths
as ignored even though Git itself does not apply the outer rules to them.

## `[indexing]`

- `fast_model: string`
- `quality_model: string`
- `model_dir: string`
- `offline: bool` (default `false`). Offline mode forbids model acquisition,
  including a forced refresh, and remote release checks or downloads from
  `fsfs update`. `--online` permits network access for those commands.
  Local `fsfs update --rollback` operations remain available offline.
- `embedding_batch_size: int` (`1..4096`, default `64`; bounds document batches in
  one-shot indexing and the watch vector pipeline. Smaller batches reduce working
  memory and the time between batch checkpoints; they do not reduce model size.)
- `reindex_on_change: bool` (default `true`; `fsfs index` and watch always re-index changed files, so `false` changes nothing and loading it warns `config.setting.no_effect`)
- `watch_mode: bool`
- `upgrade_reuse: "same_executable" | "compatible_contract"` (default
  `same_executable`; optional in v1 snapshots and omitted when at its default)

Model upgrades must pass the stored producer-revision check, even if the
embedding space and output vectors are unchanged. The Model2Vec adapter bump
from `frankensearch-embed` 0.2.6 to 0.2.7 changes that revision; rebuild with
`fsfs index` before searching or watching an index produced by 0.2.6.

### Reusing completed work after an executable upgrade

By default, a changed executable invalidates completed-work reuse. To let an
upgraded executable reuse a previous index when the indexing contract still
matches, opt in for the indexing pass:

```bash
fsfs index /path/to/project --upgrade-reuse compatible-contract
```

The persistent equivalent is `[indexing] upgrade_reuse = "compatible_contract"`.
`FRANKENSEARCH_INDEXING_UPGRADE_REUSE` and `FSFS_INDEXING_UPGRADE_REUSE` override
the file; the CLI flag overrides either environment variable. The canonical
`FRANKENSEARCH_` prefix wins when both are present. CLI and environment values
accept hyphens or underscores. Unknown policies fail configuration loading.
Use `--upgrade-reuse same-executable` to restore the conservative policy for a run.

This opt-in removes the requirement for identical executable fingerprints
when a completion receipt contains the matching versioned indexing contract.
It preserves configuration, target-root, checkpoint, artifact-integrity,
source-content and producer-identity checks. Changed source files still require
indexing, and a changed model or indexing contract cannot reuse incompatible
work. Complete-generation rebuilds seed an independently verified staging copy,
leaving the selected predecessor intact until publication. Legacy-layout
indexing uses the same receipt admission policy. An unchanged, already selected
two-tier generation can skip startup inference after the source, both producer
identities, and both tiers' complete row coverage have been verified.

During the first conversion of a completed legacy index, foreground `search`
and `explain` can use the legacy index while the migration is pending, including
after a failed or cancelled candidate. Foreground search runs in-process during
this interval. Complete-generation selection and reader pins take precedence,
including pins created during recovery preview. Once a complete generation has
been published, a missing or corrupt selection requires complete-store recovery.

`--full` and `--force` still bypass completed-work reuse. The upgrade policy is
excluded from the indexing configuration fingerprint because it changes
admission, not indexed bytes. Its default is omitted from serialization so that
introducing the setting does not invalidate existing completion receipts.
`fsfs config get indexing.upgrade_reuse` reports the resolved policy even when
that default is omitted from the internal serialized representation.

### Registered model selection and first-run acquisition

Semantic execution uses the configured registered producer. Model names accept
case differences, surrounding whitespace, and documented aliases; punctuation
changes and unknown names are errors. Changing a model also changes the search
cache and daemon policy, so a warm answer from the previous producer cannot
satisfy the new selection.

The quality tier supports these distinct selections when their inference
backend is compiled into the binary:

| Canonical `quality_model` | Backend | Short aliases |
|---|---|---|
| `all-minilm-l6-v2` | ONNX | `minilm`, `minilm-384` |
| `snowflake-arctic-embed-s` | ONNX | `snowflake-arctic-s`, `snowflake-arctic-s-384` |
| `nomic-embed-text-v1.5` | ONNX | `nomic-embed`, `nomic-embed-768` |
| `all-minilm-l6-v2-native` | Native F32 | None |
| `paraphrase-multilingual-minilm-l12-v2` | Native | `multilingual-minilm`, `paraphrase-multilingual-minilm-l12-v2-384` |

An empty `quality_model` or `search.fast_only = true` disables quality inference.
If a supported selected quality model is missing or fails artifact verification,
indexing can produce the existing fast-only result with an explicit
`vector.quality_tier.skipped.model_unavailable` reason. A different cached
quality model is never substituted. An unknown active quality selection is
rejected before semantic indexing starts.

Append, watch, and recovery operations must still admit the producer of every
stored vector tier. A fast-only query policy does not waive those checks or
allow an existing quality tier to diverge from its generation.

Interactive first-run acquisition requests the configured fast model and the
enabled quality model. It includes the supported MS MARCO reranker when
reranking is enabled. Every requested manifest must pass production-readiness
checks before the consent prompt. The full loader build's bare
`fsfs download-models` command continues to acquire the bulk catalog; provide
model IDs to acquire specific selections.

Offline mode permits reuse of verified installed models and the
`download-models --list` and `download-models --verify` inspection commands.
A missing or corrupt model that needs acquisition, or `--force`, is refused
before staging or network access. Verification still reports its original
missing-file or integrity error. To acquire a selected model explicitly:

```bash
fsfs download-models nomic-embed-text-v1.5 --online
fsfs download-models nomic-embed-text-v1.5 --offline --verify
```

The fsfs semantic path uses registered local producers. Explicit
`FRANKENSEARCH_API_PROVIDER`, `FRANKENSEARCH_API_MODEL`,
`FRANKENSEARCH_API_DIMENSION`, or `FRANKENSEARCH_API_IDENTITY_JSON` selection
is refused rather than silently replaced with a local model. Generic API-key
environment variables alone do not select a provider. Lexical-only commands
and model diagnostics remain available.

## `[search]`

- `default_limit: int` (`1..200`, default `10`; `0` means every hit, as `--limit all` does; the TUI shows up to 500 rows unless `--limit` is given)
- `quality_weight: number` (`0.0..1.0`)
- `rrf_k: number` (`>=1.0`)
- `quality_timeout_ms: int` (`>=50`)
- `fast_only: bool`
- `ranking_priors: bool` (default `false`; `--ranking-priors` /
  `FRANKENSEARCH_RANKING_PRIORS=true`; `--no-ranking-priors` explicitly disables).
  Uses the existing bounded path/module policy for identifier and short-keyword
  queries in normal retrieval only. Natural-language and degraded retrieval stay
  neutral. The effective value is carried and acknowledged per daemon request
  and separates result-cache entries, while leaving the indexing contract intact.
  Explanations expose a positive `fusion.prior_boost` before optional reranking.
- `explain: bool` (`--explain`/`-e`: JSON, JSONL and TOON output carry `explanations`, the ranking `fsfs explain R<n>` prints, per returned hit path; the table prints each hit's explanation after the results; refused with `--stream`, `--compact` and `--format csv`)
- `rerank: bool` (default `false`; `--rerank` / `FRANKENSEARCH_RERANK`. Re-scores the REFINED head with the `ms-marco-minilm-l-6-v2` cross-encoder when that model is verified in the cache; otherwise the search payload's `rerank` block reports `query.stage.rerank.disabled.unavailable` and the fused order stands)
- `rerank_timeout_ms: int` (`50..120000`, default `300`; `FRANKENSEARCH_RERANK_TIMEOUT_MS`). Deadline for the rerank stage; when it expires the payload reports `query.stage.rerank.timeout` and the fused order stands. The head is up to 30 documents, so abstract-length documents need seconds; the 300 ms default only fits short documents.

## `[pressure]`

- `profile: "strict" | "performance" | "degraded"`
- `cpu_ceiling_pct: int` (`1..100`)
- `memory_ceiling_mb: int` (`>=128`)

One-shot indexing samples process RSS at discovery/file checkpoints, model-load
boundaries, and batch/publication boundaries. At or above `memory_ceiling_mb`, it
stops admitting work with a `fsfs.index.memory_pressure` subsystem error. This is
a cooperative threshold: synchronous model loading and individual allocations
can temporarily exceed it. The `strict` profile does not impose an OS memory cap.

SIGINT and SIGTERM cancel an active one-shot pass at its next checkpoint. A second
stop signal within three seconds (SIGINT or SIGTERM, in either order) exits
immediately with status 130, including during a synchronous model load.

On a legacy-layout index, an interrupted pass leaves its existing checkpoint
safety rules in force: the incomplete generation refuses searches until indexing
is retried, and `fsfs status` and `fsfs doctor` name the `fsfs index` command that
finishes the run. A complete-generation store (see
[`tutorials/complete-generation-rebuilds.md`](tutorials/complete-generation-rebuilds.md))
selects a new generation only after it completes, so an interrupted pass leaves
the previously selected generation searchable.

## `[tui]`

- `theme: "auto" | "light" | "dark"` — the search dashboard currently draws a fixed
  dark palette; a value other than `dark` raises a `config.setting.no_effect` warning.
- `frame_budget_ms: int` (`8..200`) — minimum interval between dashboard redraws.
- `show_explanations: bool` — the active match's `score`/`source`/rank line.
- `density: "compact" | "normal" | "expanded"` — `compact` selects the compact
  dashboard layout at every terminal size; `normal` and `expanded` use the full
  layout, which falls back to compact below 92x22.

## `[storage]`

- `db_path: string` — catalog location. Default `{index_dir}/catalog.db`: the leading
  `{index_dir}` token stands for the resolved index root, so every index owns its
  catalog (the catalog is keyed by relative document path; a catalog shared across
  roots treats a document already seen under another root as unchanged and watch
  mode then writes no vectors for it). `~/...` and absolute paths opt into a shared
  catalog; `:memory:` keeps it in memory.
- `evidence_retention_days: int` (`1..3650`)
- `summary_retention_days: int` (`1..3650`)
- `generation_digest_receipts: bool` (default `false`) — opt into reuse of
  selected-generation SHA-256 checks on trusted local Unix storage. A receipt
  matches the generation ID, sealed inventory digest, expected artifact digest
  and length, and the opened file's device, inode, length, mtime and ctime with
  nanosecond precision. Each entry expires seven days after its bytes were
  actually read; cache hits and partial receipt refreshes never extend that time.
  Missing, malformed, expired, future-dated or stamp-mismatched entries fall back
  to ordinary hashing. Explicit historical verification, recovery, retention,
  candidate copy verification and sealing do not trust persisted receipts.
  Enabling this option permits best-effort writes to `<store>/digest-receipts/`
  and ordinary reader-pin creation during selected search admission; the default
  search remains read-only. One bounded `selected.v1` receipt slot is outside
  all sealed bundles; publication can evict it and cause a harmless cache miss. A pure
  read-only store handle may consume an existing receipt but never writes one.
  Selected search also enables Quill's existing local read-open receipts in
  `<store>/digest-receipts/quill`, avoiding another full lexical-segment read
  after bundle admission. Quill retains its stricter policy: supported local
  Linux storage, an owner-private `0700` cache directory, files unchanged for
  at least 60 seconds, and expiry one hour after verification using the boot
  clock. Receipt hits do not renew verification time. Missing or unusable cache
  state falls back to full prefix verification; section checks remain active.
  This engine cache is bound to the admitted generation and only enabled for
  cooperative selected readers. Explicit historical reads, supplied read-only
  store handles, candidate validation, recovery and maintenance keep strict
  Quill admission. Existing cache permissions are never changed automatically.
  Media damage or a block-level restore preserving inode metadata can go
  unnoticed during the window; use the strict default when that guarantee is
  required. This setting does not change the indexing contract or require a
  rebuild. Set `FSFS_STORAGE_GENERATION_DIGEST_RECEIPTS=true` (or its
  `FRANKENSEARCH_` alias) to enable it through the environment.

## `[privacy]`

- `redact_file_contents_in_logs: bool` (default MUST be `true`; fsfs writes no file contents to logs, so the guarantee holds either way and `false` warns `config.setting.no_effect`)
- `redact_paths_in_telemetry: bool` (default MUST be `true`; fsfs emits no telemetry, so `false` changes nothing and warns `config.setting.no_effect`)

## Validation Rules (Normative)

- Unknown keys in config files MUST generate warnings, not hard errors.
- Validation failures MUST include stable reason codes and field paths.
- `summary_retention_days` MUST be greater than or equal to `evidence_retention_days`.
- If `search.fast_only = true` while `indexing.quality_model` is configured, a warning MUST be emitted:
  `config.search.fast_only_with_quality_model`.

## Environment Variable Mapping

Every key has an env var mapped with `FSFS_{SECTION}_{KEY}` in `SCREAMING_SNAKE_CASE`.

Examples:

- `search.quality_weight` -> `FSFS_SEARCH_QUALITY_WEIGHT`
- `pressure.profile` -> `FSFS_PRESSURE_PROFILE`
- `privacy.redact_paths_in_telemetry` -> `FSFS_PRIVACY_REDACT_PATHS_IN_TELEMETRY`

## CLI Flag Mapping (Required Surface)

- `--roots`
- `--exclude`
- `--limit`
- `--fast-only`
- `--explain`
- `--profile`
- `--theme`

## Diagnostics + Logging Contract

`config_loaded` event MUST include:

- `event`
- `source_precedence_applied`
- `cli_flags_used`
- `env_keys_used`
- `config_file_used`
- `resolved_values`
- `warnings`
- `reason_codes`

All diagnostics MUST be machine-readable and replay-safe.

## Policy Interpretation Guide (Operator)

Use this table when translating config changes into expected runtime behavior.

| Domain | Primary fields | Policy effect | Diagnostics anchor |
|---|---|---|---|
| Discovery scope | `discovery.roots`, `discovery.exclude_patterns`, `discovery.max_file_size_mb`, `discovery.binary_blocklist_extensions` | Controls corpus inclusion/exclusion before indexing cost is incurred. | `reason_codes` such as `discovery.root.accepted`, `discovery.root.rejected`, `discovery.file.excluded_pattern`, `discovery.file.too_large`, `discovery.file.binary_blocked` |
| Search quality/latency | `search.fast_only`, `search.quality_weight`, `search.quality_timeout_ms`, `search.rrf_k` | Governs fast-vs-quality behavior, blend semantics, and timeout-based fallback pressure. | `warnings[]`, `reason_codes`, and downstream `RefinementFailed`/fallback events |
| Pressure governance | `pressure.profile`, `pressure.degradation_override`, `pressure.hard_pause_requested` | Applies profile locks and safety clamps that may override lower-priority knobs. | `profile_reason_code`, `overrides[]`, `safety_clamps[]`, `override.rejected.locked_field` |
| Privacy/logging | `privacy.redact_file_contents_in_logs`, `privacy.redact_paths_in_telemetry` | Defines redaction guarantees for operator-visible traces and artifacts. | `resolved_values.privacy.*` plus contract checks in `docs/fsfs-scope-privacy-contract.md` |

## Scenario Playbooks (Troubleshooting + Recovery)

### Playbook 1: Startup fails due to invalid configuration

- Symptoms: process exits before serving, with `SearchError::InvalidConfig`.
- Diagnose:
  - inspect `field` + `value` from the error payload,
  - compare against limits in this contract (for example `search.default_limit`, `pressure.sample_interval_ms`, retention bounds),
  - verify expanded paths for `~` values.
- Recovery:
  - fix the offending field in file/env/CLI source,
  - rerun with machine output (`fsfs status --format json`) to confirm `config_loaded` emits expected `resolved_values`,
  - if unresolved, validate fixtures and schema with the commands below.
- Exit criteria: startup succeeds and no hard validation errors are emitted.

### Playbook 2: Effective config differs from operator expectation

- Symptoms: behavior suggests a different mode than configured (for example quality unexpectedly disabled).
- Diagnose:
  - inspect `source_precedence_applied`, `cli_flags_used`, `env_keys_used`, and `resolved_values`,
  - inspect `reason_codes` for `config.search.fast_only_with_quality_model`, `override.rejected.locked_field`, or `profile.resolution.conflict`.
- Recovery:
  - remove/adjust the highest-precedence override causing drift (CLI first, then env),
  - re-run and confirm `profile.resolution.ok` and expected `resolved_values`,
  - record the corrected precedence source in incident notes.
- Exit criteria: effective values match intended policy and conflict warnings are gone.

### Playbook 3: Discovery scope causes resource pressure

- Symptoms: indexing load spikes, long queues, or excessive churn immediately after scope changes.
- Diagnose:
  - inspect discovery decisions and count `discovery.file.excluded_pattern` vs `discovery.file.included`,
  - inspect large-file and binary filters via `discovery.file.too_large` and `discovery.file.binary_blocked`,
  - verify root acceptance/rejection (`discovery.root.accepted`, `discovery.root.rejected`).
- Recovery:
  - tighten `exclude_patterns`, reduce `max_file_size_mb`, and confirm binary extension blocking,
  - if needed, switch to a stricter pressure profile before retrying ingestion,
  - rerun indexing on a bounded root subset before re-expanding scope.
- Exit criteria: sustained indexing within resource ceilings and stable reason-code mix.

## Validation Commands

```bash
scripts/check_fsfs_config_contract.sh --mode unit
scripts/check_fsfs_config_contract.sh --mode integration
scripts/check_fsfs_config_contract.sh --mode e2e
scripts/check_fsfs_config_contract.sh --mode all
```

## Integration Mapping

- `bd-2hz.3.1`: consumes section/type model for config loader and CLI surface.
- `bd-2hz.4.5`: consumes `[pressure]` profile contract.
- `bd-2hz.1.3`: consumes `[privacy]` defaults and telemetry redaction semantics.
- `bd-2hz.3.8`: consumes file policy and restart/reload expectations.
