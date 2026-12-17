# fsfs Packaging, Release, and Install Workflow Contract v1

Issue: `bd-2hz.11.1`  
Parent: `bd-2hz.11`

## Goal

Define a deterministic packaging/release/install workflow for `fsfs` that covers:

- cross-platform binary targets and artifact naming
- checksum/signature integrity expectations
- install and upgrade UX behavior, including rollback expectations

## Normative Terms

- `MUST`: hard requirement
- `SHOULD`: expected default unless explicitly justified
- `MUST NOT`: forbidden behavior

## Target and Capability Matrices (Required)

### Ownership and current delivery boundary (2026-12-15)

This contract defines required capabilities and install failure behavior.
`scripts/quality-gate.sh`, run on real hosts through
`dsr quality --tool frankensearch`, owns current source validation. GitHub
Actions has been disabled by owner decision since 2026-09-01; the retained
`.github/workflows/ci.yml` is historical configuration, not an executing lane.
The host-managed DSR configuration describes intended builds, not evidence that
an artifact was built, uploaded, installed, or exercised.

Crate publication is governed by
[`crates-publishing-contract.md`](crates-publishing-contract.md) and
`scripts/check_crates_publish_contract.sh`; its source-identity, version, and
topological publication requirements supersede the old hard-coded crate list
and generic "already published" success rule in this document.

The [v1.13.1 binary release](https://github.com/Dicklesworthstone/frankensearch/releases/tag/v1.13.1)
was published December 14. All six signed versioned metadata files identify
`8bb81d0c5ab4dc4851d0b5ea1dc08d1adab1113f`, the commit behind the annotated
tag. Unversioned aliases for the two full archives have the same digests.
The December 15 check covered the following targets.

| Profile | Targets with published archives | Evidence boundary |
|---|---|---|
| Full semantic | `x86_64-unknown-linux-gnu`, `aarch64-apple-darwin` | Linux x86-64 executed search with both tiers. Apple Silicon metadata records a native version check. Apple search was not exercised in this review. |
| Explicit lite | `x86_64-unknown-linux-musl`, `aarch64-unknown-linux-musl`, `x86_64-apple-darwin`, `aarch64-apple-darwin` | All four metadata files declare no semantic loaders. Linux x86-64 returned lexical results and refused required quality with exit 78. |
| Open full-platform delivery | Windows and Linux ARM | Neither full archive appears in v1.13.1. Delivery and platform qualification remain under `bd-fsfs-cross-platform-semantic-installer-46z3u`. |

The [v1.13.0 inventory](https://github.com/Dicklesworthstone/frankensearch/releases/tag/v1.13.0)
checked November 22 covered the same targets. Its Linux offline installation
and cached-model quickstart results apply to that build. The newest non-yanked
registry packages checked December 15 were [frankensearch-fsfs 1.13.0](https://crates.io/crates/frankensearch-fsfs/1.13.0)
and [frankensearch 0.8.0](https://crates.io/crates/frankensearch/0.8.0), both
from `d1b9da15`. Use the [source instructions](../README.md#pinned-source-checkout)
for features added since those uploads. The 1.13.1 release and later source
builds can print the same version while accepting different repair options.

The earlier exact-six matrix required full embedded Apple Silicon **and
Windows**, plus the four lite targets below. Its Windows obligation is not
satisfied by a Linux replacement, a cross-target `cargo check`, or a typed
unsupported-platform response. The matrix/metadata migration needs the named
delivery owner's implementation and evidence; this documentation correction
does not lower that target or certify a release. The default semantic installer
must also retain its full/source route and negative failure cases.

### Capability profiles

Release names and metadata MUST distinguish loader-capable full binaries,
embedded full binaries, and explicit model-free lite binaries. A lite artifact
is never a substitute for a full semantic artifact. A full binary need not
contain embedded weights: the ordinary Cargo default uses external verified
models, while `embedded-models` selects bundled weights explicitly.

The required explicit model-free lite targets remain:

- `x86_64-unknown-linux-musl`
- `aarch64-unknown-linux-musl`
- `x86_64-apple-darwin`
- `aarch64-apple-darwin`

Linux MUSL lite targets MUST be built with `cargo-zigbuild`; macOS and Windows
targets MUST be built with Cargo target builds. Apple Silicon has separately
named full and lite artifacts. Linux GNU is a distinct semantic target from
Linux MUSL. Intel macOS remains unsupported for the ordinary semantic installer
until its backend passes actual host validation; the explicit lite option does
not close that gap.

## Model Feature and Build-Input Boundary

The `frankensearch-fsfs` crate default feature set MUST compile the registered
Model2Vec and FastEmbed loaders without embedding large model artifacts. Normal
workspace checks, source builds, crates.io packaging, dry runs, and publication
MUST NOT require local Potion or MiniLM files at compile time. A plain default
build MUST become a real semantic binary after the operator runs the documented
`fsfs download-models` commands; no Cargo feature flag or rebuild is permitted
in that recovery path.

Default-profile downloads MUST use revision-pinned manifests, verify every
declared length and SHA-256, and atomically promote the complete installation.
Missing, corrupt, or offline-blocked models MUST produce typed actionable
failures. Production indexing and search MUST NOT admit hash control embeddings
as semantic results.

A `.verified` receipt MAY avoid re-hashing a previously verified cache only when
it binds the exact canonical production manifest (including pinned revision and
every file name, size, URL, and SHA-256) plus the complete current file-state
set. The receipt is a same-UID performance optimization, not an authenticated
trust root: an actor that can rewrite both model bytes and the user-owned receipt
can forge them together. Protecting against that actor requires an OS-backed
trust boundary such as fs-verity or privileged immutable ownership. Explicit
`download-models --verify` requests, download promotion, and every bundled-model
promotion MUST perform full size-and-SHA verification before reporting success
or writing a new receipt. Receipt construction and publication MUST remain
private to that full-verification boundary: no public raw writer may mint a
current receipt from file metadata alone. The boundary MUST compare complete
file state before and after hashing, atomically replace and sync the receipt,
and fail rather than publish when a file changes during verification.

`fsfs download-models MODEL --verify` MUST return a typed nonzero error when the
registered installation is missing, incomplete, or checksum-mismatched; a
diagnostic success envelope for any of those states is forbidden. On success it
MUST refresh the current receipt. `fsfs status`
MUST classify registered caches as `missing`, `incomplete`, `mismatch`, or
`verified` by checking the matching manifest rather than directory existence,
but it MUST remain observational and MUST NOT create or refresh a receipt.
Status MUST NOT claim that a verified cache is loadable. `fsfs doctor` MUST
exercise the compiled loader for every manifest-verified configured semantic
model and MUST fail when a loader rejects the cache. Doctor MUST NOT probe
writability by creating and removing files in model or index directories;
permission metadata MAY be reported, but effective writability MUST be labeled
unknown/not tested because proving it would violate the observation-only
boundary. Any hard doctor check MUST
produce exactly one rendered report, return a nonzero exit status, and use an
`ok: false` machine envelope with the established stable `subsystem_error` code
and the failing checks in its context. Warning-only
and passing reports return zero.

The explicit `--no-default-features` profile is the model-free lite binary. It
enables acquisition and verification commands but MUST NOT compile or advertise
Model2Vec or FastEmbed execution. Downloading model files alone MUST NOT be
presented as enabling semantic execution in this deliberately stripped binary.
An explicitly authorized lexical-only fallback MAY return lexical results, but
MUST report zero admitted semantic scores and stable degradation/recovery
metadata.

The shipping CLI's `Full` and `FastOnly` search modes MUST fail before Initial
when the vector generation or matching real fast embedder is missing, corrupt,
or inadmissible. They MUST NOT silently reinterpret that failure as
lexical-only. `LexicalOnly` remains an explicit operator choice. A failure
isolated to quality initialization or inference MUST preserve the admitted
Initial payload and emit a sanitized, actionable `RefinementFailed` phase.

An embedded full release build is the explicit compile-time model exception:

- The release host MUST provision the revision-pinned model inputs with
  `scripts/rch-ensure-deps.sh --models-only`.
- It MUST verify the provisioned byte lengths and SHA-256 digests with
  `scripts/rch-ensure-deps.sh --models-only --check` before compilation.
- It MUST build with `--no-default-features --features embedded-models,rerank`
  to retain the normal CLI reranking capability as well as bundled embeddings.
- Cargo build scripts MUST remain network-free; network admission belongs to
  the release provisioning step.

The explicit lite build, including every Linux MUSL artifact, MUST retain
`--no-default-features` and MUST NOT provision or enable semantic loaders or
embedded models.

The end-user installer's ordinary profile MUST NOT silently substitute one of
those deliberately stripped lite artifacts. It MAY install a full semantic
release artifact. If no full artifact exists for the selected platform, it
MUST build the loader-capable Cargo default from source. Only an explicit
`install.sh --lite` request may select the model-free source profile.

Intel macOS (`x86_64-apple-darwin`) is a declared temporary exception to that
source fallback: the pinned ONNX Runtime distribution has no supported Intel
Darwin binary, so the default semantic source build is not routable. Until a
loader-capable Intel backend is built and exercised on the actual host, ordinary installation
MUST fail with the stable `unsupported_platform` outcome and actionable `--lite`
guidance. It MUST NOT attempt the known-unbuildable default source command or
silently install the lite artifact.

## Artifact Contract

For a `v<version>` binary release tag, every declared full target MUST publish:

- versioned archive: `fsfs-<version>-<target>.<ext>`
- checksum: `fsfs-<version>-<target>.<ext>.sha256`
- metadata: `fsfs-<version>-<target>.metadata.json`
- installer alias: `fsfs-<target>.<ext>` plus its `.sha256` sidecar

`<ext>` is `tar.xz` for Linux and macOS, and `zip` for Windows.

The `x86_64-unknown-linux-gnu` full binary MUST be built with
`scripts/build_fsfs_gnu_full_release.sh`, which compiles inside Ubuntu 24.04
and refuses a binary needing any glibc symbol newer than 2.39. A binary linked
on the release host inherits that host's glibc (2.43 for v1.10.0 and v1.12.1),
which the default installer route then offers to every glibc host. The
bundled ONNX Runtime archive needs glibc 2.38, so no older floor is possible
without rebuilding it (#62). Metadata SHOULD record `minimum_glibc`.

Every lite target MUST instead publish:

- archive: `fsfs-lite-<version>-<target>.tar.xz`
- checksum: `fsfs-lite-<version>-<target>.tar.xz.sha256`
- metadata: `fsfs-lite-<version>-<target>.metadata.json`

Release signatures append `.minisig` to the archive and metadata names; the
release checksum manifest is signed as `SHA256SUMS.minisig`. Lite and full
names MUST remain distinct even when both profiles exist for one target.

Metadata MUST include:

- `tag`
- `target`
- `binary`
- `build_timestamp_utc`
- `rustc`
- `profile` (`default` for external-model loaders, `embedded`, or `lite`)
- `semantic_loaders` (boolean)
- `embedded_models` (boolean)

The capability truth tables are respectively `(true, false)`, `(true, true)`,
and `(false, false)` for `(semantic_loaders, embedded_models)`. Older v1 schema
fixtures and the retained workflow encode only the embedded/lite matrix. Their
extension and terminal positive/negative release validation remain delivery
work under `bd-fsfs-cross-platform-semantic-installer-46z3u`; do not bypass a
validator to accept an undocumented profile. Metadata and installer aliases
are requirements, not claims that every v1.8.0 asset satisfies them.

## Integrity and Signature Policy

- All released archives MUST include SHA-256 checksums in `sha256:<64 hex>` form.
- Installer default behavior MUST always verify checksum before replacing a binary.
- A missing checksum manifest entry or sidecar, a malformed digest, an absent
  `sha256sum`/`shasum` implementation, or a checksum mismatch MUST fail closed.
  No skip token, warning-only bypass, or unverified replacement is permitted.
- `--verify` MUST authenticate the archive's `.minisig` with Minisign and the
  repository's pinned `minisign.pub` trust key before extraction or execution.
  The installer embeds that public key so a streamed installer does not fetch
  a replacement key alongside the untrusted artifact.
- An explicitly requested signature check MUST fail closed on a missing or
  empty signature, missing Minisign verifier, or signature mismatch. It MUST
  preserve the incumbent installation and MUST NOT fall back to a source build
  that cannot satisfy the release signature requirement. `--from-source` and
  `--verify` are therefore mutually exclusive.
- Installs without `--verify` retain mandatory checksum verification; a checksum
  alone does not authenticate the release signer. `--verify` also retains the
  post-install self-test and rollback behavior.

## Install UX Expectations

Supported install entrypoints:

- end-user installer:
  - `curl -fsSL https://raw.githubusercontent.com/Dicklesworthstone/frankensearch/main/install.sh | bash -s -- --easy-mode`
- developer path:
  - `cargo +nightly install --path crates/frankensearch-fsfs`

Installer preflight checks MUST include:

- platform/target support
- disk-space floor
- destination write permissions
- release endpoint reachability (unless `--offline`)
- existing-install detection

Installer flags MUST include:

- `--version`
- `--dest`
- `--verify`
- `--checksum`
- `--easy-mode`
- `--force`

Non-root install MUST be default behavior.
Ordinary artifact-download failure MUST fall back to the loader-capable default
source build on supported semantic targets. Loader-free fallback is forbidden
unless `--lite` was supplied; Intel macOS follows the typed unsupported-platform
exception above.

The user-facing Quick Start MUST provision and explicitly verify Potion and
MiniLM before its first `fsfs index` command whenever the installed profile does
not embed those artifacts. Documentation MUST NOT promise a fixed 60-second
setup for a path that downloads roughly 621 MB of pinned model data.

## Upgrade UX Expectations

- Upgrade version resolution order MUST be:
  1. explicit `--version` (pinned)
  2. latest available release tag
- Supported upgrade expectations MUST include:
  - fresh install
  - `N-1 -> N`
  - `N-2 -> N`
- On checksum/signature verification failure, installer MUST abort without replacing active binary.
- On post-install validation failure, installer SHOULD restore previous binary when available and emit rollback reason code.

## Install/Upgrade Scenario Playbooks

### Playbook 1: Installer preflight fails due to insufficient disk

- Symptoms: install aborts before download/apply with `install.preflight.disk_space_low`.
- Diagnose:
  - verify target destination and free-space floor,
  - confirm whether large previous artifacts are still present.
- Recovery:
  - free disk space or change `--dest` to a larger volume,
  - rerun installer preflight before fetching release assets.
- Exit criteria: preflight passes and install proceeds to verification stage.

### Playbook 2: Checksum/signature verification failure during install or upgrade

- Symptoms: verification step fails with `release.package.checksum_failed` or `install.verify.signature_missing`.
- Diagnose:
  - recompute SHA-256 on downloaded archive and compare with manifest checksum file,
  - confirm asset tag/target alignment (no mixed target archive),
  - if signature mode enabled, confirm signature sidecar availability.
- Recovery:
  - discard suspect artifact bundle and redownload from release source,
  - rerun with explicit `--verify` and pinned `--version`,
  - do not continue with replace/apply while verification fails.
- Exit criteria: checksum (and signature when requested) validation passes deterministically.

### Playbook 3: Upgrade rollback triggered after apply

- Symptoms: upgrade starts, then reverts with `upgrade.apply.rollback_triggered`.
- Diagnose:
  - inspect post-install validation output and metadata file for failing check,
  - verify upgrade path validity (`N-1 -> N` or `N-2 -> N` supported),
  - confirm destination permissions and executable health.
- Recovery:
  - keep rolled-back binary active,
  - address failing validation condition, then rerun upgrade with pinned version and verify mode,
  - if path unsupported, stage through an intermediate supported version.
- Exit criteria: upgraded binary validates successfully without rollback.

## Host Migration Playbooks (Priority Projects)

This section defines the required migration playbooks for first-party host adopters replacing bespoke search layers with `fsfs`.

### Shared migration gates (all host projects)

- Baseline capture (before cutover):
  - collect `p50/p95/p99` query latency, failure rate, and representative relevance checks from incumbent search path.
- Shadow phase:
  - run `fsfs` in shadow mode while incumbent remains source of truth,
  - capture deterministic artifacts (`manifest.json`, `events.jsonl`, replay command) for every migration stage.
- Cutover gate:
  - no unresolved fatal errors,
  - measurable parity/quality checks pass for host-specific query sets,
  - rollback command validated in a dry-run path.
- Post-cutover gate:
  - monitor at least one sustained window (for example 24h) before decommissioning legacy path.

### Playbook: `/dp/coding_agent_session_search` (cass)

- Cutover checklist:
  - map existing retrieval knobs to `docs/fsfs-config-contract.md`,
  - execute shadow query corpus covering identifier, short keyword, and natural language requests,
  - verify result-shape parity for machine consumers (`jsonl`/`toon` where applicable).
- Rollback criteria:
  - persistent latency regression beyond agreed budget window,
  - repeated fallback or refinement-failure behavior that breaches acceptance thresholds.
- Post-cutover monitoring:
  - track query throughput, phase mix (`Initial` vs `Refined`), and failure category distribution,
  - confirm no drift in contract fields consumed by downstream automation.

### Playbook: `/dp/xf`

- Cutover checklist:
  - validate ingestion/index scope mappings for project roots and exclusions,
  - run shadow comparisons for high-volume corpus queries and recency-heavy prompts,
  - verify explainability payloads preserve stable reason-code semantics.
- Rollback criteria:
  - missing/incorrect top-ranked matches in agreed validation suites,
  - instability in streaming output contract used by agent workflows.
- Post-cutover monitoring:
  - monitor search latency percentiles and degraded-mode entry frequency,
  - track evidence ledger integrity and replay success for sampled requests.

### Playbook: `/dp/mcp_agent_mail_rust`

- Cutover checklist:
  - validate all thread/message retrieval paths against incumbent behavior,
  - verify JSON/TOON output contracts for agent-facing search tooling,
  - run migration-specific e2e scenarios with deterministic artifact bundles.
- Rollback criteria:
  - contract-breaking output deltas for agent consumers,
  - unresolved retrieval correctness regressions in thread/history queries.
- Post-cutover monitoring:
  - monitor automation failure rate attributable to search output differences,
  - monitor reason-code distribution for fallback/degraded transitions.

### Playbook: `/dp/frankenterm`

- Cutover checklist:
  - validate interactive latency and incremental indexing behavior under terminal-driven workflows,
  - confirm explain and streaming surfaces remain actionable in TUI loops,
  - run shadow acceptance with representative terminal session traces.
- Rollback criteria:
  - noticeable interactive lag regressions beyond budget,
  - operator-critical explain/diagnostic surfaces missing required fields.
- Post-cutover monitoring:
  - monitor interactive response-time SLO and pressure-driven degradation transitions,
  - monitor operator incident count linked to search migration.

### Host migration validation command matrix (required)

All cargo-heavy migration checks MUST run through `rch exec -- ...`.
For nightly lanes, prefer `RUSTUP_TOOLCHAIN=nightly rch exec -- cargo ...`
instead of `cargo +nightly` inside `rch` commands.

| Host project | Bead/thread | Toolchain requirement | Required validation lanes (minimum) |
|---|---|---|---|
| `/data/projects/xf` | `bd-3un.35` / `br-3un.35` | Nightly required for migration feature paths that pull `asupersync` nightly surfaces | `RUSTUP_TOOLCHAIN=nightly cargo check --features frankensearch-migration`, targeted migration tests, host-specific hybrid regression checks |
| `/data/projects/coding_agent_session_search` | `bd-3un.36` / `br-3un.36` | Nightly required for migration feature paths; validate local-path dependency availability on worker before long lanes | `RUSTUP_TOOLCHAIN=nightly cargo check --features frankensearch-migration`, targeted search module tests, bakeoff parity lane |
| `/data/projects/mcp_agent_mail_rust` | `bd-3un.37` / `br-3un.37` | Nightly recommended for consistency with shared dependency graph | `cargo check -p mcp-agent-mail-search-core --features hybrid`, targeted bridge/tests, db-planner compatibility checks |

Reference commands:

```bash
# xf (bd-3un.35)
RUSTUP_TOOLCHAIN=nightly rch exec -- cargo check --features frankensearch-migration
RUSTUP_TOOLCHAIN=nightly rch exec -- cargo test --features frankensearch-migration hybrid::tests -- --nocapture

# cass (bd-3un.36)
RUSTUP_TOOLCHAIN=nightly rch exec -- cargo check --features frankensearch-migration
RUSTUP_TOOLCHAIN=nightly rch exec -- cargo test --features frankensearch-migration search::tests -- --nocapture

# mcp_agent_mail_rust (bd-3un.37)
rch exec -- cargo check -p mcp-agent-mail-search-core --all-targets --features hybrid
rch exec -- cargo test -p mcp-agent-mail-search-core --features hybrid fs_bridge::tests -- --nocapture
rch exec -- cargo check -p mcp-agent-mail-db --all-targets --features hybrid
```

Remote worker bootstrap and parity preflight (mandatory):

```bash
# 1) Fleet health
rch doctor
rch workers probe --all
rch status
rch queue

# 2) Worker nightly capability sanity (all configured hosts)
awk -F'"' '/host = / {print $2}' ~/.config/rch/workers.toml | while read -r host; do
  ssh -i ~/.ssh/contabo_vps_ed25519 -o StrictHostKeyChecking=accept-new -o BatchMode=yes "ubuntu@$host" \
    'cargo +nightly --version >/dev/null && rustup run nightly cargo --version >/dev/null'
done
```

Remote failure signatures and required handling:

- `no such command: +nightly` in remote logs:
  rerun with `RUSTUP_TOOLCHAIN=nightly rch exec -- cargo ...` and record worker id.
- `failed to select a version for the requirement asupersync`:
  classify as worker dependency-source skew; run local-circuit fallback and record full error text.
- `Project sync failed: rsync failed` (code `255`):
  retry once after `rch queue`; if repeated, run local-circuit fallback and mark migration run as infra-degraded.

If remote workers cannot resolve required local-path dependencies, run the same
command through `rch` local-circuit mode and record that mode explicitly in
the migration report (`execution_mode=local-circuit`, `remote_failure_signature=<text>`).

### Migration artifact and evidence requirements

Each host migration run MUST publish:

- `migration_manifest.json` (host, version, baseline metrics, gate decisions)
- `migration_events.jsonl` (structured events with reason codes and timestamps)
- `migration_replay_command.txt` (deterministic reproduction command)
- `migration_validation_report.md` (pass/fail summary with explicit rollback decision)

When multiple host migrations run in parallel, artifacts MUST be emitted under
host-scoped directories to avoid collisions:

- `artifacts/xf/`
- `artifacts/coding_agent_session_search/`
- `artifacts/mcp_agent_mail_rust/`
- `artifacts/frankenterm/`

## Post-Migration Dead-Code Decommission Template (Required)

Every host migration MUST create and complete a dedicated decommission child bead
to remove now-dead legacy search code after cutover sign-off.

Instantiation rule:

1. Create a `post-cutover cleanup` child bead when migration parity is near completion.
2. Use this section as the bead template body.
3. Keep cleanup bead open until all checklist items and validation evidence are complete.

### Start gate checklist (MUST all pass before edits)

- Parent migration bead is functionally complete with parity evidence.
- Required quality lanes are green on the frankensearch-backed path.
- Rollback command path is documented and dry-run validated.
- Active-agent ownership is deconflicted (file reservations + thread notice).

### Mandatory cleanup surfaces

- Code:
  - remove legacy retrieval/fusion/embedder implementations replaced by frankensearch.
  - remove transitional probes/adapters that are no longer needed.
- Configuration:
  - remove obsolete feature flags, env vars, and config branches for retired paths.
- Tests and benches:
  - remove duplicate legacy-only coverage and retain frankensearch-backed assertions.
- Documentation and runbooks:
  - remove dual-path language and update operator guidance to single-owner path.
- Telemetry contracts:
  - remove stale legacy reason-code references and keep canonical frankensearch taxonomy only.

### Validation matrix (required before closure)

All cargo-heavy commands MUST run through `rch`.

| Gate | Command pattern | Pass criteria |
|---|---|---|
| Compile | `rch exec -- cargo check --all-targets [--features ...]` | zero errors |
| Lint | `rch exec -- cargo clippy --all-targets [--features ...] -- -D warnings` | zero warnings |
| Tests | `rch exec -- cargo test [scope] -- --nocapture` | required suites pass |
| Integration | host-specific migration regression suite | parity or documented improvement |
| Static bug scan | `ubs <changed-files>` | exit code `0` |

If remote workers fail, run the same command via local-circuit mode and record:
`execution_mode=local-circuit` plus `remote_failure_signature=<text>`.

### Communication and audit checklist

- Reserve edited files with `reason=<bead-id>`.
- Send start message in Agent Mail thread `<br-###>` with scope + reserved paths.
- Post completion message with exact command evidence and changed-file summary.
- Add bead comment with:
  - removed/retained surfaces,
  - validation command list,
  - residual risks or explicit `none`.
- Release file reservations after completion.

### Required decommission artifact bundle

- `decommission_manifest.json` (host, removed surfaces, retained surfaces, sign-off metadata)
- `decommission_validation_report.md` (gate-by-gate pass/fail and command evidence)
- `decommission_replay_command.txt` (deterministic repro command set)

### Copy/Paste bead template

Use this skeleton for future host cleanup beads:

```text
Title: Post-cutover cleanup: remove legacy search stack from <host> after frankensearch parity sign-off

Start gate (MUST):
1) Parent migration bead complete with parity evidence.
2) Strict check/clippy/tests (+ host integration lane) green.
3) Rollback command validated.

Scope:
- Remove legacy search code replaced by frankensearch.
- Remove obsolete config/feature toggles.
- Remove legacy-only tests/docs and keep frankensearch-backed coverage.

Closure evidence:
- rch check/clippy/test command outputs
- ubs scan on changed files
- Agent Mail completion note + bead comment with changed surfaces
```

## Staged Rollout and Deterministic Fallback Protocol

This rollout protocol is mandatory for project-by-project fsfs adoption.

### Phase 0: Shadow

- Scope:
  - fsfs runs in parallel with incumbent search path; incumbent remains user-facing authority.
- Required gates:
  - contract outputs are schema-valid for all exercised machine interfaces,
  - no unresolved fatal error category in shadow run artifacts,
  - relevance and latency deltas stay inside predeclared migration budget.
- Deterministic failure triggers:
  - machine contract violation,
  - repeated parse/serialization failures for agent-facing outputs,
  - reproducible correctness regressions on migration query set.

### Phase 1: Canary

- Scope:
  - route a bounded cohort to fsfs (project-level or traffic-slice gate), keep rollback path hot.
- Required gates:
  - error budget remains within phase target,
  - latency budget (`p95/p99`) remains inside migration envelope,
  - fallback/degraded reason-code rate does not exceed declared ceiling.
- Deterministic failure triggers:
  - error-budget breach,
  - sustained latency regression beyond threshold window,
  - missing/incorrect results in canary verification suite.

### Phase 2: Default

- Scope:
  - promote fsfs to default path for host project.
- Required gates:
  - canary phase stability window completes successfully,
  - incident review confirms no unresolved rollout blockers,
  - rollback procedure remains executable and tested.
- Deterministic failure triggers:
  - critical incident attributable to rollout deltas,
  - contract-breaking output regression after promotion,
  - inability to execute rollback/restore path.

### Deterministic rollback procedure

When any phase trigger trips, execute the following in order:

1. Freeze rollout progression for the affected host project.
2. Re-pin the last known good fsfs version (or incumbent path) and revert rollout routing.
3. Re-apply prior config profile and verify startup/health checks.
4. Re-run the migration validation corpus and confirm baseline parity restoration.
5. Emit rollback artifact bundle and explicit operator decision note.

Rollback completion criteria:

- affected traffic returns to known-good path,
- key baseline checks pass,
- incident ticket includes deterministic replay handles and root-cause hypothesis.

### Rollout artifact requirements

Each rollout phase MUST publish:

- `rollout_phase_manifest.json` (`phase`, gates, thresholds, pass/fail decision)
- `rollout_phase_events.jsonl` (events + reason-code timeline)
- `rollout_phase_replay_command.txt` (deterministic reproduction)
- `rollout_phase_summary.md` (phase outcome + go/no-go decision)

## Source Quality Gates and Remaining Release Validation

Current source validation runs on real hosts:

```bash
dsr quality --tool frankensearch
# Or, on the validation host:
scripts/quality-gate.sh
```

The default script runs formatting, workspace check/clippy, the non-Unix index
compile guard, library tests, downloader/hosted-API proxy tests with both HTTP
features enabled, installer contract checks, fsfs tests, facade integration,
real-model E2E, the bounded Quill/Tantivy native witness, and executable quick-start
stages. Clippy also checks the optional HTTP features. The installer checker
requires Python `jsonschema`; its verifier fixtures establish orchestration,
while release signatures must additionally pass the real Minisign verifier.
The installer stage also runs `--mode dsr-tests` for the staged-artifact
validator and `--mode proxy-binary-tests` for the executable proxy runner.
These fixture regressions do not constitute a signed release, successful model
provisioning by `fsfs`, or a native execution result for a release candidate.
Its `examples` and `perf` stages are opt-in.
The cross-target check establishes compilation, not Windows runtime support.

`quill` invokes `scripts/check_quill_correctness.py`: Cargo's all-feature test
inventory supplies the names, feature availability, ignored reasons and actual
executables. The native integration binary, the complete
`native_enriched_witness::tests::` module and the `engine::tests::typed_query_`
regressions run with a 90-second total execution
budget after compilation. Both real-engine cases and the existing common-mode
mutation validator are mandatory. Counts and complete terminal output must agree
with the selected inventory; zero execution, missing oracle, failure or timeout
refuses the lane. Logs retain stdout, stderr, source/lock and executable hashes.

For every release changing Quill, its analyzer/contracts or the gauntlet, the
release operator must additionally run:

```bash
QUALITY_GATE_STAGES=quill-full scripts/quality-gate.sh
```

This runs every nonignored default-feature and all-feature lib/integration/bin
test with unchanged workloads, including slow evidence assembly. Each feature
configuration has an eight-hour execution cap separate from its compilation
budget; reaching that cap is failure, not a partial pass. Cargo doctests remain
part of `cargo test -p frankensearch-quill-gauntlet` and its `--all-features`
variant. Existing ignored tests keep their documented nightly/isolated/review
triggers, emitted verbatim in the inventory. E6 scale/quality campaigns and QG
performance obligations are not satisfied by this native witness stage. Retain
and resolve full-lane failures before claiming the relevant release coverage.

Changes to the bounded selector/driver also require
`QUALITY_GATE_STAGES=quill-probes scripts/quality-gate.sh`. It executes real
zero-selection and timeout probes, compiles the native test without the oracle
feature to prove refusal, and removes the terminal from actual successful output
to verify rejection. The existing common-mode mutation assertion pins
`total 1 != expected 2`; no mocked engine substitutes for the separate live
Quill/Tantivy tests.

The earlier hosted-CI design distinguished these profiles:

1. `premerge` (pull_request, push, manual dispatch):
   - optimized for fast merge safety checks.
2. `nightly` (scheduled):
   - full validation sweep for deeper drift detection.

Its required release-validation categories remain:

- unit
- integration
- snapshot
- e2e
- perf
- fault
- soak
- contract/schema/conformance

The older design's artifact names are retained below. Their existence or schema
validity alone does not prove any named lane ran; categories not executed by
the current script require separate populated evidence before their release
requirements can be called satisfied:

- `ci_artifacts/quality_gate_matrix.json`
- `ci_artifacts/rollout_host_checklist.json`
- existing e2e contract artifacts and retention policy outputs

Failure runs MUST include command output and deterministic replay pointers.

## Upgrade and Migration Compatibility Verification Strategy

This strategy is normative for all release candidates and required for `bd-2hz.11.6`.

### Version-path matrix (required)

| Path | Expected behavior | Verification requirement |
|---|---|---|
| `N-2 -> N` | automatic migration or deterministic hard-fail with explicit recovery guidance | Full migration suite + result stability + rollback attempt |
| `N-1 -> N` | automatic migration with no data loss and stable behavior | Full migration suite + result stability + rollback attempt |
| `N -> N` (fresh install) | no migration required, baseline behavior retained | Baseline compatibility checks |
| `N -> N-1` (rollback) | rollback succeeds or fails with deterministic reason code and safe state | Rollback verification suite |

### Index/storage compatibility coverage (required)

1. FSVI format compatibility:
   - open golden FSVI snapshots from each supported prior version,
   - verify header/version parsing and segment traversal,
   - verify idempotent migration behavior where migration is required.
2. FrankenSQLite schema migration:
   - run migrations on populated databases (not empty-only fixtures),
   - validate post-migration schema and data invariants,
   - verify repeated migration invocation is idempotent.
3. Lexical index compatibility:
   - verify Quill generations open and the query path remains functional,
   - exercise legacy Tantivy compatibility only through the explicit `lexical-tantivy` / `cass-compat` lane,
   - if incompatible, fail with deterministic reason code and explicit rebuild guidance.
4. Configuration evolution:
   - old configs with deprecated keys MUST continue to work with warnings,
   - unknown/deprecated keys MUST emit deterministic warning reason codes,
   - no silent semantic reinterpretation without migration note.

### Golden snapshot strategy (required)

- For each release, produce deterministic golden artifacts for a fixed-seed corpus:
  - FSVI index snapshot,
  - FrankenSQLite snapshot,
  - Quill snapshot and, for the explicit interoperability lane, Tantivy snapshot,
  - effective config snapshot.
- Golden snapshots MUST be replayable and checksum-protected.
- Migration test runs MUST publish artifacts proving:
  - snapshot source version,
  - migration steps executed,
  - post-migration integrity checks.

### Result-stability and quality gates (required)

- Use a fixed golden query set across versions and paths.
- Acceptable quality drift threshold:
  - `NDCG` delta MUST be `< 0.01` for migration paths (`N-2 -> N`, `N-1 -> N`).
- Regression failure MUST emit deterministic reason code and block rollout progression.

### Rollback verification (required)

- Every migration test cycle MUST attempt rollback validation (`N -> N-1`) after upgrade validation.
- Rollback acceptance:
  - runtime starts in safe mode,
  - no silent corruption of migrated artifacts,
  - deterministic operator guidance if full rollback is unsupported.

### Large-corpus migration soak (required)

- Execute at least one multi-GB corpus migration soak run per release cycle.
- Capture:
  - migration duration,
  - peak memory usage,
  - post-migration correctness checks,
  - replay command and artifact manifest.
- Soak failures MUST block rollout promotion until resolved or explicitly waived.

### Host gate requirements (required)

- Changes to format-sensitive surfaces MUST run migration compatibility lanes on the validation hosts.
- A failed required migration lane MUST block promotion. Hosted CI being disabled does not waive the lane.
- Required outputs:
  - migration matrix pass/fail summary,
  - per-path reason-code report,
  - replay handles for failing lanes.

### Required migration artifacts

Each migration compatibility run MUST publish:

- `migration_matrix_report.json`
- `migration_invariants_report.json`
- `migration_quality_regression.json`
- `migration_soak_metrics.json` (when soak lane runs)
- `migration_replay_command.txt`

### Running the published Linux upgrade check

Use a checkout with release tags, Python 3.10+, Minisign, GNU time and
timeout. Install both default semantic models in a dedicated offline model
directory. The runner retains raw responses, copied databases with their
WALs, configuration, isolated stores and verified executables. Use a fresh
private output directory and synthetic or approved public inputs.

For the candidate and at least its last two stable predecessors, save each
GitHub release-by-tag JSON response as `RELEASES/VERSION.json` (for example
`1.13.1.json`). Put the default `x86_64-unknown-linux-gnu` tar.xz and
metadata.json assets plus both detached .minisig files under `RELEASES/dist/`
with their original names. The runner selects by publication time, checks for
gaps against local tags and verifies the signed source revision, platform,
extracted binary digest and live version before indexing.

```sh
python3 -B scripts/check_fsfs_upgrade.py --version 1.13.1 \
  --releases "$RELEASES" --models "$MODELS" --out "$OUTPUT" --soak "$CORPUS"
```

Use a read-only corpus of at least 2 GiB of indexable files, including the
four exact UTF-8 documents in `DOCUMENTS` in the script at its root. The
checker rejects output inside the corpus before creating any files. Each
file must appear in both manifests and match the content hash in the
selected generation’s checkpoint. The checker verifies the executable
digest for each build and checks the source files again at the end.
The N−1 soak measures the candidate index invocation with limits of 1,800
seconds and 8 GiB peak RSS. Replace `--soak "$CORPUS"` with `--smoke` for
the small matrix only. A successful smoke run exits 2 with an unrun soak
and `passed: false`. Failures exit 1. Zero requires the complete Linux run.

Each path compares independently executed, uncached searches before the
upgrade, on opening the predecessor, after indexing and after two restarts.
The runner checks result identities and graded nDCG@10 for each query.
It requires the expected fast and quality models, a positive lexical
score among the returned documents and a weighted quality score for each
hit. A separate single-window watch fixture checks every catalog row’s
preview and SHA-256 against the generated text, including documents
retained across migrations. Rollback uses disposable copies of both
stores. The installer stage runs the checker’s failure controls. Other
platforms, explicit Tantivy interoperability and release authorization
remain separate checks.

## Release Workflow Ownership

DSR and its host configuration own current build/release execution. The retained
workflow names `release-build`, `release-build-lite`, and `release-publish`
describe the former hosted-CI arrangement. They are not instructions to enable
GitHub Actions or proof that a corresponding DSR lane exists.

Before uploading, the release process MUST require successful full **and** lite
builds for its declared profile/target matrix, validate capability metadata,
require the platform-correct archive and `.sha256` sidecar, and recompute every
checksum. Missing, duplicate, or unexpected pairs MUST fail closed. An extra
Linux asset does not erase the unresolved Windows obligation from the original
matrix. Reconciling the validator's old exact-six matrix with the actual DSR
matrix belongs to the existing delivery task and must preserve positive
capability probes and checksum/platform negative cases.

The historical `unit` and `integration` schema fixtures describe the old
embedded/Windows/Cosign envelope. Passing those fixtures does not inspect any
staged DSR file. Use the existing checker's explicit artifact mode for the
currently delivered default/lite matrix and Minisign format:

```bash
scripts/check_fsfs_packaging_release_install_contract.sh \
  --mode dsr-release --artifact-dir /absolute/path/to/staged-release \
  --version 1.13.0 --source-revision FULL_SOURCE_COMMIT_SHA \
  --minisign /absolute/path/to/minisign
```

Substitute the exact version and source revision of the staged release. This path requires
the six declared versioned variants, the two full installer aliases and their
sidecars: exactly 50 files. `SHA256SUMS` covers the 16 archive/metadata payloads;
their individual checksum sidecars must agree. The 16 payload signatures and
the checksum-manifest signature must verify with the pinned repository key.
Metadata must agree with the requested tag, source revision, target, profile,
capabilities and archived binary digest. Alias archive/metadata bytes must
match the corresponding versioned payloads. The checker inspects archives
without executing their binaries.

Run `--mode dsr-tests` to exercise the validator's synthetic positive/negative
regressions. Artifact mode requires an actual Minisign verifier; fixture
orchestration is not signature proof. Even authenticated metadata cannot prove
that a binary was executed natively or that proxy-only model acquisition
succeeded. Those receipts, the full current-source quality gate and explicit
publication approval remain separate requirements. This path preserves the
historical schema cases and does not close the outstanding full Windows or
full Linux ARM delivery obligations.

### Check the downloads named in the README

Use Python 3.11 or newer and Minisign. For a single target, put the versioned
`.tar.xz`, `.metadata.json`, and both corresponding `.minisig` files in a
private snapshot directory. Save the GitHub release response as
`release.json` (up to 1 MiB), or keep just `tag_name` and `assets`.
Each asset needs its GitHub `name` and `digest`. A mapping
from name to `sha256:…` digest works too. For each of `frankensearch` and
`frankensearch-fsfs`, save the chosen crates.io sparse index **row** as
`NAME-index.json` and the original package as `NAME-VERSION.crate`. Use
independently obtained release and registry records. Keep the snapshots
and the date they were fetched for offline replay.

This example checks the December 15 inventory. Each pair pins its own version
and full source commit. Update the pair for the channel being reviewed.

```sh
python3 scripts/check_fsfs_acquisition.py --snapshot "$SNAPSHOT" \
  --binary 1.13.1 8bb81d0c5ab4dc4851d0b5ea1dc08d1adab1113f \
  --facade 0.8.0 d1b9da15b384f587a0acaca3173756417aa557b4 \
  --cli 1.13.0 d1b9da15b384f587a0acaca3173756417aa557b4 \
  --facade-feature hybrid --profile default --target x86_64-unknown-linux-gnu
```

Use `--profile lite --target x86_64-unknown-linux-musl` for the Linux lite
archive. Repeat `--facade-feature` for each required Cargo feature. For
example, requesting `native-runtime` fails on 0.8.0. The checker reads the
packaged Cargo manifests and VCS records, verifies both signed payloads and
prints the archived executable's SHA-256. Compare it with the executable
actually used by the consumer. It never executes downloaded code or contacts
the network. A match only covers the selected files and saved records.
Run the staged inventory and native tests separately.

### Execute the staged binary through proxies

The packaging checker also accepts an explicit executable whose SHA-256 must
match the binary digest in the authenticated staged metadata:

```bash
scripts/check_fsfs_packaging_release_install_contract.sh \
  --mode proxy-binary --binary /absolute/path/to/candidate/fsfs \
  --expected-sha256 EXPECTED_BINARY_SHA256 --expected-version 1.13.0 \
  --work-dir /absolute/path/to/new-retained-proxy-evidence --provision
```

This mode uses the supplied executable without building or retrieving a
replacement. It checks its identity and digest before and after execution,
records the reported version, and creates private empty model/configuration
directories for each acquisition. Credentials are random test canaries; child
output containing them fails the check and is redacted in retained logs.
Existing evidence directories are refused rather than overwritten.

The local wire checks require authenticated HTTP CONNECT and SOCKS5/`socks5h`
exchanges to the registered model's HTTPS authority. They cover lowercase
precedence, `HTTPS_PROXY` versus `ALL_PROXY`, nonmatching and wrong-port
`NO_PROXY` entries, SOCKS domain-name forwarding, authentication refusal and
untrusted-origin TLS rejection. An untrusted HTTPS proxy must be rejected before
CONNECT or proxy credentials are sent. Every retry must use the expected protocol;
timeouts and signals cannot count as application refusals. Refused downloads
must leave no model bytes or installed model. The default process deadline is
20 seconds; `--deadline-seconds` can adjust it without changing success criteria.

With `--provision`, the same executable additionally downloads the registered
`potion-base-8m` bundle through authenticated forwarding proxies. This requires
working external HTTPS access and transfers about 31 MB per protocol. The
proxy forwards encrypted bytes without substituting certificates or changing
the client's trust store. Pinned file sizes and SHA-256 values, the CLI's
verification result, and a warm offline replay with no new proxy contacts are
required. `--provision-deadline-seconds` bounds each live acquisition (180
seconds by default). A fourth cold acquisition uses matching `NO_PROXY` and
requires the complete verified bundle without contacting the configured proxy.
The retained `receipt.json` distinguishes these live results from the local
wire/security checks; the four acquisitions total about 124 MB.

The runner does not observe all host egress. Successful proxy exchanges or a
matching transfer byte count do not prove that no direct connection occurred;
use an external egress observer or enforced proxy-only network for that claim.
The untrusted-chain case also does not independently establish trusted-chain
hostname validation. Native platform execution, default installer model-pair
provisioning, hosted embedding API execution and exact build provenance remain
separate requirements. Record the execution host and corroborate the binary
architecture, including whether translation was active on macOS. Run the
checks on the extracted candidate and again on the installed binary, retaining
the matching digest and the existing installer signature/self-test evidence.
Neither this runner nor its fixture tests create a release or publish files.

### Crates.io publish lane policy (required when enabled)

Publication is a separately authorized, credentialed action following
[`crates-publishing-contract.md`](crates-publishing-contract.md):

- `v<fsfs-version>` tags identify binary releases; `crates-v<facade-version>`
  tags identify crate bundles. Member crate versions need not equal the facade
  or binary version.
- The clean exact candidate must pass `check_crates_publish_contract.sh --mode
  gate --scope workspace` with a live or injected registry census. Derive the
  complete package order from Cargo metadata rather than a fixed crate list.
- Package, dry-run, and clean-consumer checks must cover the declared feature
  matrix before publication. A successful binary release is not crate evidence.
- Never republish an occupied version. It is skippable only when the registry
  archive identifies the clean exact candidate commit **and** its bytes match
  the candidate archive. Generic `already uploaded` is not success; absent or
  differing provenance requires a forward version/dependency bump.

## Required Reason Codes

- `release.build.missing_target`
- `release.package.checksum_failed`
- `release.publish.asset_upload_failed`
- `install.preflight.disk_space_low`
- `install.verify.signature_missing`
- `install.verify.signature_unverifiable`
- `install.verify.signature_invalid`
- `upgrade.apply.unsupported_path`
- `upgrade.apply.rollback_triggered`
- `upgrade.migration.matrix_failed`
- `upgrade.migration.invariant_violation`
- `upgrade.migration.quality_regression`
- `upgrade.migration.rollback_verification_failed`
- `upgrade.migration.soak_budget_exceeded`

## Validation Artifacts

- `schemas/fsfs-packaging-release-install-v1.schema.json`
- `schemas/fixtures/fsfs-packaging-release-install-contract-v1.json`
- `schemas/fixtures/fsfs-packaging-release-install-release-manifest-v1.json`
- `schemas/fixtures/fsfs-packaging-release-install-upgrade-plan-v1.json`
- `schemas/fixtures-invalid/fsfs-packaging-release-install-invalid-*.json`
- `scripts/check_fsfs_packaging_release_install_contract.sh`

## Validation Command

```bash
scripts/check_fsfs_packaging_release_install_contract.sh --mode all
```

Host validation can check only the dependency-free model boundary without installing the
JSON Schema CLI:

```bash
scripts/check_fsfs_packaging_release_install_contract.sh --mode model-features
```
