# frankensearch-fsfs

Standalone `fsfs` CLI and runtime for two-tier hybrid local search.

## Overview

`frankensearch-fsfs` is the user-facing CLI application that provides a full-featured local search experience. It combines semantic vector search, BM25 lexical search, and two-tier progressive ranking into a terminal application with both a rich TUI mode and structured output formats (JSON, TOON). It includes filesystem watching for live index updates, configurable pressure sensing, query planning, and an explainability screen.

The crate is split into a library (`src/lib.rs`) for reusable runtime, configuration, and adapter logic, the `fsfs` CLI (`src/main.rs`), and the receipt-directed `fsfs-recover` utility (`src/bin/fsfs-recover.rs`).

## Build Profiles

The default build includes Model2Vec and FastEmbed loaders. The signed
x86-64 Linux GNU archive for v1.13.1 uses this profile and reports
`embedded_models=false` in its signed metadata. Install the model files
separately. The lite executable can run the keyword example below.

To build from the workspace, use the pinned nightly toolchain and run

```bash
cargo build --locked -p frankensearch-fsfs --bin fsfs
```

Use the resulting `target/debug/fsfs` in place of `fsfs` below, or use the
installed executable. These commands provision both models with network
access, then test the loaders offline.

```bash
fsfs download-models potion-multilingual-128m
fsfs download-models all-minilm-l6-v2
fsfs download-models potion-multilingual-128m --verify-loader --offline
fsfs download-models all-minilm-l6-v2 --verify-loader --offline
```

Bare `fsfs download-models` selects the configured, enabled fast and quality
models and any enabled cross-encoder. `fsfs download-models --verify` checks
that same set; use the same `--config` and environment as indexing and search.
Fast-only and deferred-quality policies skip disabled quality and reranking
stages. `--list` shows the full catalog, while an explicit model argument keeps
selecting that model independently of the configuration. The model-free lite
profile retains catalog acquisition for preparing a semantic build's cache.

Downloads are revision-pinned, SHA-verified, and atomically promoted. Explicit
verification refreshes the durable receipt and returns a typed nonzero error for
a missing, incomplete, or corrupt registered cache. Status is observational: it
may full-hash an uncached installation for that invocation but never mints a
receipt. Use `--verify-loader` with an exact embedding model ID to verify all
manifest files and open that model with the current executable. Success reports
`loadable` and works without an index. Doctor additionally
opens verified caches through the compiled loaders, so a directory that merely
exists is never reported as semantic-ready. A hard doctor verdict emits one
`subsystem_error` report with the failing checks in its context and exits nonzero, while warning-only diagnostics remain
successful. A missing or offline cache is a typed, actionable failure; the
production indexing path never admits the hash control embedder. The explicit
`--no-default-features` profile is the model-free lite binary, and downloaded
files cannot add loaders to that deliberately stripped build.

`fsfs index <path>` performs one indexing pass and exits. Continuous indexing is
opt-in through `fsfs watch <path>` or `fsfs index <path> --watch`; a performance
profile may permit background indexing, but it never requests a watcher on the
user's behalf. Full search requires the sealed vector generation and matching
fast semantic loader. Only the explicit lexical-only mode bypasses that
readiness check, while quality-only failures preserve Initial results and emit
an actionable `RefinementFailed` phase.

The installer verifies every downloaded release archive and fails closed if a
checksum, checksum tool, or matching manifest entry is unavailable. When a full
artifact is unavailable, ordinary installation builds the loader-capable default
from source; it never silently substitutes lite. Only `install.sh --lite`
selects the model-free profile. Use `bash install.sh --native` for an ONNX-free
semantic source build, including on Intel macOS or Linux hosts where the
packaged ONNX Runtime cannot load. The installer provisions Potion and native
English F32 MiniLM and checks both loaders before publishing the binary.
Rebuild any existing ONNX quality index with the native producer.

For a separate executable with bundled model bytes, run these commands in
the source workspace. The first command downloads and verifies the pinned
artifacts. The Cargo command requires them on the build host.

```bash
scripts/rch-ensure-deps.sh --models-only
cargo build --locked -p frankensearch-fsfs --bin fsfs --no-default-features --features embedded-models
```

Use `scripts/rch-ensure-deps.sh --all-workers --models-only` to prepare every
RCH worker without coupling model admission to sibling-dependency maintenance.
Both provisioning modes enforce the manifest byte lengths and SHA-256 digests;
Cargo's build script performs no network access.

## Key Types

### CLI and Configuration

- `CliCommand` / `CliInput` - parsed CLI commands and input
- `FsfsConfig` - layered configuration (CLI flags, project file, user file, defaults)
- `OutputFormat` - table, JSON, JSONL, TOON or CSV
- `OutputEnvelope` - structured output envelope for machine-readable output
- `Verbosity` - logging verbosity levels

### Runtime

- `FsfsRuntime` - main runtime coordinating search, indexing, and UI
- `ShutdownCoordinator` / `ShutdownReason` - graceful shutdown management
- `FsWatcher` / `WatcherStats` - filesystem watcher for live index updates

### Search Pipeline

- `QueryExecutionOrchestrator` - orchestrates query execution across retrieval stages
- `QueryPlanner` / `QueryPlannerConfig` - adaptive query planning with intent classification
- `LexicalPipeline` - manages the lexical indexing pipeline
- `FusionPolicy` / `FusedCandidate` - fusion strategy and merged candidates

### Catalog and Ingestion

- `bootstrap_catalog_schema` - catalog schema creation for document tracking
- `CatalogChangeKind` / `CatalogIngestionClass` - change and ingestion classification
- `WatchIngestPipeline` - pipeline connecting filesystem events to document ingestion

### TUI Adapters

- `FsfsScreen` / `FsfsTuiShellModel` - TUI screen and navigation model
- `ExplainabilityScreenState` - state for the search explainability view

### Output and Streaming

- `StreamFrame` / `StreamEvent` - streaming protocol for progressive result delivery
- `CompactEnvelope` / `CompactSearchResponse` - compact output for agent/IDE consumption

### Pressure and Lifecycle

- `PressureController` / `PressureSnapshot` - host resource pressure monitoring
- `LifecycleTracker` / `DaemonPhase` - daemon lifecycle state machine
- `PidFile` - process lock file management

### Reproducibility

- `ReproManifest` / `ReproInstance` - reproducibility artifacts for debugging
- `RedactionPolicy` - privacy-preserving output redaction

## Search a known note

This executable Bash example runs offline with either Linux v1.13.1 profile.
It creates a fresh directory and limits the keyword-only setting to a
subshell. The first hit in `data.hits` should have `path` equal to `retry.md`.

```bash
demo=$(mktemp -d) || exit 1
cd "$demo" || exit 1
mkdir docs
printf '%s\n' 'Retry a dropped network connection with exponential backoff.' > docs/retry.md
(
  export FRANKENSEARCH_PRESSURE_DEGRADATION_OVERRIDE=force_lexical_only
  fsfs index docs --index-dir keyword --offline --format json
  fsfs search "network connection" --no-daemon --index-dir keyword --offline --format json
  fsfs status --index-dir keyword --offline --format json
)
```

For a hybrid search, stay in the demo directory and use the full executable
with both verified models. Keep this index separate from the keyword index.

```bash
fsfs index docs --index-dir hybrid --offline --format json
fsfs search "network connection" --no-daemon --index-dir hybrid --offline --format json
fsfs status --index-dir hybrid --offline --format json
fsfs config show
fsfs tui --index-dir hybrid --offline
```

In an interactive terminal the last command opens the dashboard. With
redirected input or output it can print status instead. Expect an offline
semantic index build to fail if the required cache is missing. Check
`FRANKENSEARCH_MODEL_DIR` and the loader probes above.

## Inspecting and maintaining native authority generations

The native authority commands and data below are illustrative templates for
the source workspace. Flags vary by release. Substitute the paths, IDs,
checkpoints and digests from a trusted selection. Commands that delete,
rebuild, repair or roll back can publish a new generation.

An explicit trusted native selection receipt selects its physical root and
immutable generation. Search, status, doctor, fetch, export, append-batch, and
delete support this selection. Recover reconciles the original publication attempt.

```bash
fsfs status --authority-receipt /data/receipts/current.json --format json
fsfs doctor --authority-receipt /data/receipts/current.json --format json

fsfs delete doc-42 doc-57 \
  --authority-receipt /data/receipts/current.json \
  --authority-output-receipt /data/receipts/after-delete.json \
  --authority-work-dir /data/delete-work \
  --authority-source-high "$SOURCE_HIGH" \
  --format json
```

Status admits the selected component closure and reports its identities,
retrieval policies, source checkpoint, live coverage, and physical vector-record
counts. Doctor additionally decodes and validates every live retained source
document. These checks do not load models or establish that a model can execute.
For an authenticated historical read, add
`--authority-current-receipt /data/receipts/current.json` alongside the older
`--authority-receipt`; append and deletion require the current receipt directly.

### Complete quality coverage in bounded batches

A fast-only or partial-quality native generation can gain quality coverage from
its authenticated retained source without rereading the original files. Install
the matching producers separately, enable quality in the pressure policy, and run:

```bash
fsfs index --complete-quality --max-new-quality-documents 1000 \
  --authority-receipt /data/receipts/current.json \
  --authority-work-dir /data/quality-batch-1-work \
  --authority-output-receipt /data/receipts/quality-batch-1.json \
  --no-fast-only --format json
```

The limit is 1 through 100000 new quality documents per publication. Omitting it
completes every missing quality row in one run. Each successor preserves the
source, lexical image, fast vectors, existing quality vectors, and retrieval
policies. The response's `quality_documents_remaining` and `quality_complete`
report whether more work is needed; `quality_documents_added` counts this run's
new coverage. Resume from the returned receipt with fresh work and output paths.
The final batch publishes full coverage automatically. Stale receipts and a
competing publisher are refused without rebasing or replacing their selection.

Partial successors are searchable with `--authority-mode partial` to use their
available quality coverage; default search remains fast-only until completion.
The inference bound does not change source/image byte budgets, and it is only
supported with `--authority-receipt`, not cooperative `--index-dir` completion.

### Add a fast tier to a native quality-only authority

`--complete-fast` upgrades the selected native quality-only generation to full
progressive search using its retained source. Install both matching producers
first and use a quality-enabled pressure profile:

```bash
fsfs index --complete-fast \
  --authority-receipt /data/receipts/quality.json \
  --authority-work-dir /data/fast-completion-work \
  --authority-output-receipt /data/receipts/full.json \
  --no-fast-only --format json
```

Only the new fast tier performs document inference. Its prepared-input contract
must match the source; the successor preserves the quality producer, stored
quality values and precision, quality retrieval policy, source checkpoint, and
lexical image. The new fast tier uses F32 exact retrieval. The response reports
`fast_documents_added` and `quality_vectors_reused`; subsequent searches through
the returned receipt use full progressive search by default.

This operation requires a current quality-only authority and fresh work/output
destinations. It refuses stale receipts and competing publishers without rebasing.
Failed inference or cancellation leaves the selected authority intact. It does
not accept a source path, `--index-dir`, `--complete-quality`, or a quality-batch
limit, and it does not acquire models. Existing readers keep their old snapshot.

### Read a retained document window

Pass the exact `doc_id` from a search result and its selection receipt.

```bash
fsfs fetch --authority-receipt /data/receipts/current.json \
  --doc-id doc-42 --offset-bytes 0 --max-bytes 8192 --include-metadata
```

The response identifies the generation and authority digest. `data.document`
contains the exact window and a `next_offset_bytes` cursor, which is `null` at
the end. Offsets are UTF-8 byte boundaries. The end rounds down to a complete
character, and `--max-bytes` accepts 4 through 65536. Title and metadata are
opt-in. An absent or deleted document returns `status: "unavailable"` with its
requested ID. Output defaults to JSON and also supports `--format jsonl`.

Fetch reads only the requested document's stored fields and loads no models.
Current fetch admits authenticated lexical source and metadata even when derived
vector or ANN images are missing. Older partial receipts without declared
quality membership still require healthy retained vectors to establish it.
The full document must fit `--authority-max-source-bytes` even when the requested
window is smaller. The complete encoded reply is capped at 1 MiB. Use the same
explicit current receipt as above to anchor a historical fetch.

### Append and update retained documents

Use `append-batch` with a current authority receipt to insert new document IDs
or replace the retained body, title, and metadata of existing IDs. Supply JSONL
through a regular file or stdin:

```json
{"id":"doc-42","content":"Prepared searchable document body","title":"Updated title","metadata":{"language":"en"}}
{"id":"doc-58","content":"Another prepared document body"}
```

```bash
fsfs append-batch --file /data/documents.jsonl \
  --authority-receipt /data/receipts/current.json \
  --authority-output-receipt /data/receipts/after-append.json \
  --authority-work-dir /data/append-work \
  --authority-source-high "$SOURCE_HIGH" \
  --config /path/to/fsfs.toml \
  --format json
```

Each record needs a nonblank, NUL-free string `id` and string `content`; `text`
is an alias for `content`. Optional `title` and string-valued `metadata` are
retained with the document. This native input is already prepared: the complete
content is used for embedding and lexical indexing without hidden fsfs
canonicalization or truncation. Duplicate IDs use their last complete record;
every record must still validate. Omitted IDs remain in the generation. The
command does not interpret IDs as filesystem paths or scan source directories.

The exact current snapshot, input, resulting source cohort, and new destinations
are admitted before loading the required producers. Configure their already
installed models through the ordinary fsfs configuration. This operation runs
offline, rejects `--online` and model-acquisition flags, and never falls back to
a different producer. If every final record matches a retained ID and its exact
body, the batch can change titles and metadata without loading either model.
This also works under `search.fast_only` or `force_embed_deferred` and preserves
unmentioned documents. New IDs and changed bodies require the selected
producers. Fast-only and quality-only generations load their own tier. Full
and partial generations admit both producers and embed changed content only
for the tiers that own that document.
If a new embedding cannot be stored, `source_id_sha256` in the error identifies
the failing record. It hashes the UTF-8 `id` value without JSON quotes or a newline.

All four native topologies retain their existing tier membership and exact/HNSW
retrieval policies. For partial quality, previously covered IDs remain covered,
while new and previously uncovered IDs remain fast-only. A missing or mismatched
required producer refuses the batch. Append does not complete quality coverage,
replace a model, or authorize a topology transition. Ordinary upserts preserve
omitted documents; complete inventory replacement is an explicit option below.
The legacy catalog and mutable WAL are not involved in this receipt-backed path.

Use fresh work and output paths outside sealed indexes, and a nondecreasing
source high checkpoint. The same image/source budgets and durable publication
rules described below apply. Retain the new receipt for subsequent search,
status, deletion, recovery, or rollback; already-open readers retain their
original generation.

### Apply a mixed batch of changes

Use `--authority-mutations` to apply deletions and upserts in one generation.
For example, a rename can remove the old ID and add the new ID in the same
publication. Put one JSON object per line in the input file:

```jsonl
{"op":"delete","id":"old/guide.md"}
{"op":"upsert","id":"docs/guide.md","content":"Guide to indexing","title":"Indexing guide"}
```

```bash
fsfs append-batch --authority-mutations --file /data/changes.jsonl \
  --authority-receipt /data/receipts/current.json \
  --authority-output-receipt /data/receipts/after-rename.json \
  --authority-work-dir /data/rename-work --authority-source-high "$SOURCE_HIGH"
```

Omit `--file` to read stdin. Every operation must validate, including those
superseded later in the input. The last operation for each ID wins. A delete
accepts only `op` and `id`. An upsert supplies the complete source record,
using the same fields and limits as ordinary authority append. IDs without an
operation retain their source and vectors. An empty stream or a batch deleting
only absent IDs still publishes the supplied checkpoint.

New or changed content requires the matching installed producer. Deletions and
source-field edits with identical retained content can reuse stored vectors
without loading a model. On a partial-quality generation, add
`--authority-allow-coverage-transition` to permit the batch to remove the last
covered or uncovered ID. Use a separate complete inventory for replacement.

### Replace the complete source inventory

Add `--authority-replace-source` to make the JSONL input the complete inventory
for the next generation. The command inserts new records, updates changed
records, and deletes retained IDs omitted from the inventory.

To prune a retained generation, export its exact records to a separate file
and check the command's exit status before preparing the replacement inventory.

```bash
fsfs export --authority-receipt /data/receipts/current.json \
  --authority-max-source-bytes 16777216 > /data/current-inventory.jsonl
```

Export writes raw JSONL to stdout and diagnostics to stderr. The default
16 MiB budget covers retained source and encoded output. The limit can be
raised to 64 MiB, the retained input limit for replacement. To export a
historical selection, give its receipt to `--authority-receipt` and add
`--authority-current-receipt HEAD` to prove its ancestry. Historical export
requires both complete snapshots. Current export can recover authenticated
source from valid lexical and metadata images after vector or ANN damage.
Older partial-quality selections without an authenticated membership declaration
also need healthy retained vectors. Export loads no models. Make a copy at
`/data/inventory.jsonl`, remove the rows you want to prune, and review the copy
before submitting it.

For a large inventory, request a page with `--limit N` (1 through 100000).
Read the last row's `id` and pass it as `--after-id ID` with the same limit
and receipt to retrieve the next page. IDs are ordered lexicographically.
An empty page marks the end. The source and JSONL byte budgets apply to each
page. If a page exceeds its byte budget, retry with a smaller limit or a
larger byte budget. Assemble every page before using the export as a
replacement inventory.

```bash
fsfs append-batch --authority-replace-source --file /data/inventory.jsonl \
  --authority-receipt /data/receipts/current.json \
  --authority-output-receipt /data/receipts/after-replacement.json \
  --authority-work-dir /data/replacement-work \
  --authority-source-high "$SOURCE_HIGH" \
  --config /path/to/fsfs.toml \
  --format json
```

Replacement requires unique IDs; duplicate records refuse the complete input
instead of using the last record. All input must validate before producer
loading or creation of successor work files. The same image and source budgets,
prepared-content contract, vector reuse, and durable publication rules apply.
Existing readers keep their original source and vectors after publication.
The report counts new, changed, and omitted records in `appended`, `updated`,
and `deleted`, respectively. `edited_ids` is their sum.

If each supplied record has a retained ID and byte-identical content,
replacement can edit titles and metadata and remove omitted IDs without loading
models. This works with `search.fast_only` or `force_embed_deferred` because the
successor copies the retained vectors for each surviving tier.
An empty inventory removes every retained document. New IDs and changed bodies
require matching installed producers. Omitting `--file` reads the inventory
from stdin, where an empty stream clears the inventory. Use the bare
`--authority-replace-source` flag once with an authority receipt.

For a partial-quality predecessor, surviving covered IDs stay covered and new
IDs stay fast-only. If replacement removes every covered ID or every uncovered
ID, add `--authority-allow-coverage-transition` to permit the resulting fast-only
or full coverage. Clearing a partial generation also needs this explicit
consent and produces an empty fast-only generation. Ordinary upserts do not
accept the coverage-transition flag, and replacement does not expand quality
coverage or change either producer identity.

### Repair native derived artifacts

Repair missing or damaged ANN images from authenticated retained vectors without
models, source-directory access, document-body export, or embedding inference:

```bash
fsfs repair --authority-receipt /data/receipts/damaged.json \
  --authority-work-dir /data/repair-work \
  --authority-output-receipt /data/receipts/repaired.json \
  --repair-retrieval exact --format json
```

The current controls, retained source, and vectors must still authenticate.
Repair preserves stored vector values and precision, exact lexical bytes,
source checkpoint, and the fast-only, quality-only, full, or partial topology.
Partial-quality repair preserves the exact covered document IDs. A fully admitted
new generation is published with a higher authority sequence and `Repair` action;
the damaged artifacts remain untouched. Existing readers keep their snapshot.

Retrieval is explicit: `--repair-retrieval exact` chooses exact search, while
`--repair-retrieval hnsw --repair-hnsw-seed N` rebuilds a graph with default
parameters and the given seed. A second quality tier inherits the primary policy
and seed. Override it with `--repair-quality-retrieval exact|hnsw` and, for an
independent HNSW seed, `--repair-quality-hnsw-seed N`. Quality HNSW with an exact
primary needs its own seed. Exact tiers reject seeds, and single-tier generations
reject quality-policy overrides. An unchanged ANN object address is refused;
choose another seed or exact retrieval instead of reusing a damaged graph.

Work and output destinations must be new, disjoint paths outside the root.
`--authority-max-image-bytes` bounds admitted and rebuilt components. This mode
does not accept source byte budgets, source mutations, model acquisition, or
historical selection. Embedding-deferred and quality-disabled configurations
remain usable because models are never loaded; forced pause prevents repair.

The output includes `source: "authenticated_retained_vectors"`,
`vectors_reused: true`, `model_inference: false`, topology, retrieval policies,
and the durable successor receipt. Stale or competing authorities never rebase.
If publication delivery fails, use the reported receipt with `fsfs recover`
to reconcile the exact saved attempt before retrying.

When vector images are damaged too, add explicit `--repair-from-source` to
recompute embeddings from authenticated retained document bodies:

```bash
fsfs repair --repair-from-source --authority-receipt /data/receipts/damaged.json \
  --authority-work-dir /data/source-repair-work \
  --authority-output-receipt /data/receipts/source-repaired.json \
  --repair-retrieval exact --authority-max-source-bytes 16777216 --format json
```

This mode bypasses damaged vector and ANN images but still requires authentic
controls, lexical source, and an independent quality-membership proof for a
partial generation. It preserves the document set, source checkpoint, topology,
exact partial-quality IDs, producer identities, and F16/F32 storage precision.
It loads only matching installed producers for the selected tiers; a
quality-only authority needs no fast producer. Neither model migration nor
quality completion is implicit. Models are never acquired during repair.

The source byte budget, 100,000-document cap, and 16 MiB content cap per document are
enforced before loaders and staging. Inference must be enabled for the selected
tiers, and paused writes are refused. Failed inference, identity mismatch or
drift, cancellation, and concurrent publication leave the selected authority
unchanged. Source repair reports `source: "authenticated_retained_source"`,
`vectors_reused: false`, and `model_inference: true` for a nonempty generation.
An empty generation performs no embedding inference. Retrieval policies, seeds, immutable
publication, and durable recovery receipts follow the same rules as vector
repair.

### Delete retained documents

Deletion uses literal retained document IDs. `--prefix` applies case-sensitive
prefix matching to those IDs. Duplicate and overlapping selectors count each
matching document once; unmatched IDs have no effect. The command rebuilds the
immutable successor from retained source and vectors without loading models,
reading a source directory, or opening a legacy catalog. Independent tier
identities and exact/HNSW retrieval settings are preserved. Already-open readers
continue to use their original snapshot.

Choose a new work directory and new output receipt outside the generation root
and other sealed indexes; their parent directories must already exist. The
source high checkpoint must be at least the retained high checkpoint and must
form a valid range with the retained low checkpoint. The default component-image
budget is 256 MiB, and the aggregate retained-source budget is 16 MiB; set
`--authority-max-image-bytes` and `--authority-max-source-bytes` explicitly for
larger generations. Forced-pause configuration prevents deletion.

A partial-quality generation normally remains partial after deletion. If its
last covered document or last uncovered document is removed, explicitly add
`--authority-allow-coverage-transition` to permit the resulting fast-only or
fully covered topology. Deleting every document from a partial generation
produces an empty fast-only generation under the same explicit option.

The new receipt is durably saved before publication. A competing writer or stale
receipt prevents silently applying the deletion to a different generation.
Publication failures preserve `error.authority_publication`, including whether
the mutation is committed, not committed, or still unknown, and the saved
recovery receipt when available. A result-delivery failure after publication
remains a committed outcome. Reconcile an unknown outcome before retrying.

```bash
fsfs recover \
  --authority-receipt /data/receipts/after-delete.json \
  --format json
```

Recovery uses the exact saved writer, expected authority slots, attempt, and
idempotency key. It does not republish, rebuild, load models, create a new receipt,
or adopt a competing generation. A resolved report distinguishes `committed`,
`not_committed`, and `committed_then_superseded` reconciliation. Only an exact
current committed attempt admits readers; superseded attempts report
`serving: "superseded"` without switching the selection.

An unresolved, forked, or repair-required attempt produces an error with its
typed publication state. A committed attempt whose component admission fails
still reports `publication: "committed"` and `serving: "not_activated"`.
The image budget applies to reader admission; a budget refusal does not prove
that publication failed. Result-delivery failures also retain the reconciled
outcome. Repeating recovery on the same receipt is supported. Forced-pause
configuration prevents recovery because it can complete the saved lock frame.

The existing `fsfs recover --index-dir STORE ...` flow remains available for
complete-generation stores. Its arguments cannot be mixed with native authority
receipt recovery.

To restore an authenticated retained ancestor, supply the current and target
receipts and a new output receipt:

```bash
fsfs rollback \
  --authority-receipt /data/receipts/after-delete.json \
  --authority-target-receipt /data/receipts/before-delete.json \
  --authority-output-receipt /data/receipts/restored.json \
  --format json
```

Rollback publishes a new, greater authority sequence while restoring the
target's original artifact generation, source checkpoint, independent producer
identities, and exact/HNSW retrieval policies. It authenticates the target
through the current generation's actual ancestry; an unrelated receipt cannot
authorize restoration. Immutable component bytes and already-open readers are
preserved. Models, original source paths, and the legacy catalog are not needed.

Normal rollback requires a healthy current generation. If the current component
images are damaged, `--authority-allow-damaged-current` explicitly permits
admission through its intact control manifest and authenticated history. This
does not relax target admission or permit damaged or missing ancestry controls.
The image budget covers the current selection, traversed history, and target
together. The output receipt must be a new file outside sealed indexes, and it
is saved before publication. Stale current receipts, competing publishers, and
forced pause refuse the operation. Use the report's new receipt for subsequent
commands; recovery of an uncertain rollback uses the same `fsfs recover` command
shown above.

If no IDs match, no new work directory, receipt, or generation is created. The
success report sets `publication: "unchanged"` and returns the original receipt
path; use the report's `receipt` field as the selection for a subsequent command.
These capabilities are source changes and do not update existing release binaries.

## Reusing an index after a binary upgrade

Complete-generation indexes can reuse verified indexing work across executable
upgrades when the indexing contract, relevant configuration, source identity,
and producer model fingerprints still match. The following source-build
templates illustrate an explicit opt-in.

```bash
fsfs index /path/to/project --upgrade-reuse compatible-contract
```

The default, `same-executable`, also requires the receipt's executable identity
to match. A missing or incompatible receipt falls back to rebuilding. The
`compatible-contract` policy retains the other integrity and compatibility
checks; it does not admit arbitrary old index data. `--full` and its `--force`
alias always bypass retained reuse and rebuild from source, including when
compatible-contract reuse is enabled.

To persist the policy, set it in the configuration file:

```toml
[indexing]
upgrade_reuse = "compatible_contract"
```

`FRANKENSEARCH_INDEXING_UPGRADE_REUSE=compatible_contract` or its
`FSFS_INDEXING_UPGRADE_REUSE` alias overrides the file. An explicit
`--upgrade-reuse` flag takes precedence over both. The CLI accepts either
hyphens or underscores in policy names. Use `--upgrade-reuse same-executable`
to require an identical executable again.

## Retained-generation recovery (unreleased source)

`fsfs-recover` exposes retained recovery without normal root discovery or
startup update checks. Build it from the source workspace with

```bash
cargo build --locked -p frankensearch-fsfs --bin fsfs-recover
```

The following illustrative commands use `fsfs-recover` for the executable
in `target/debug`. Supply paths and variables for your store.
Use the exact `generation_id` and `manifest_sha256` saved from a trusted complete
publication receipt. Never compute a replacement digest merely to admit damaged
files. Explicit store selection is mandatory; legacy mutable indexes and the
fixed-authority/antirollback layout are not targets for this command.

```bash
# Read-only inspection and an optional query preview; does not change selection.
fsfs-recover --index-dir /data/search-store \
  --generation "$GENERATION_ID" --manifest-sha256 "$MANIFEST_SHA256" \
  --config /path/to/fsfs.toml --query "durable search generations" --limit 10

# Explicit rollback/repair through the guarded publication protocol.
fsfs-recover --index-dir /data/search-store \
  --generation "$GENERATION_ID" --manifest-sha256 "$MANIFEST_SHA256" \
  --config /path/to/fsfs.toml --apply

# Confirm an already-visible target after an uncertain durability outcome.
# This does not load models, read fsfs configuration, or republish the target.
fsfs-recover --index-dir /data/search-store \
  --generation "$GENERATION_ID" --manifest-sha256 "$MANIFEST_SHA256" \
  --confirm-durability
```

Inspection and restoration require matching locally available producers for all
stored tiers, including quality when normal queries are configured fast-only.
They use the normal configuration loader, require a generation-local catalog,
and run with indexing offline. No source tree is rebuilt, no implicit fallback
chooses a predecessor, and retained data is not deleted. A requested preview
must complete before restoration; a failed refinement prevents the apply.

Inspection is not a saved restore authorization. `--apply` prepares anew and
binds the active selection at that invocation, refusing later competing
publication. It never silently rebases or retries. A visible-but-unconfirmed
outcome returns nonzero with `ok: false` and typed `recovery` facts rather than
claiming an aborted restore. Output failure also does not undo publication.

`--confirm-durability` compares the complete target identity under publication
ownership before syncing. It refuses a superseded, foreign, missing or corrupt
selection instead of republishing it or confirming a different generation.
Confirmation bypasses model and configuration loading, so its report explicitly
sets `producer_admission_checked: false` and `selection_write_performed: false`.
It proves neither semantic readiness nor a drained watcher queue. This mode is
exclusive of `--apply`, `--config`, `--query`, and `--limit`.

Output defaults to JSON; `--format jsonl` and `--format table` are also supported.
Queries are bounded to 64 KiB, preview results to 100 per phase, and encoded
responses to 16 MiB. Duplicate or unsupported flags are rejected. The normal
`cargo run -p frankensearch-fsfs` entry remains `fsfs`.

Run these tests from the source workspace. The last command is a template
that requires your model directory.

```bash
cargo test -p frankensearch-fsfs --bin fsfs-recover
cargo test -p frankensearch-fsfs --lib receipt_durability_tests
cargo test -p frankensearch-fsfs --test recovery_cli
FRANKENSEARCH_RECOVERY_E2E_MODEL_DIR=/path/to/verified/models \
  cargo test -p frankensearch-fsfs --test recovery_cli \
  genuine_models_preview_restore_and_fresh_search_without_source_files -- --ignored
```

The final test uses genuine Potion/MiniLM loaders and the actual binaries. It
requires the loader-capable feature profile and explicit verified artifacts;
it does not substitute hash or mocked inference when those are missing.

## Dependency Graph Position

```
frankensearch-core
  ^     ^     ^     ^     ^
  |     |     |     |     |
embed index  quill  storage tui
  \     |     /     /     /
   \    |    /     /     /
    frankensearch-fsfs (binary)
```

This is a leaf crate (no other crate depends on it). It pulls together most of the workspace to build the `fsfs` binary.

## License

See the [MIT license with the OpenAI/Anthropic Rider](https://github.com/Dicklesworthstone/frankensearch/blob/main/LICENSE).
