# Atomic complete-generation rebuilds

The `fsfs` executable can opt an index root into complete-generation publication.
A rebuild writes its lexical, vector, catalog and content artifacts into a fresh
bundle and selects that bundle only after the existing indexing and search
admission checks succeed. [Retention](#automatic-retention-and-legacy-conversion)
determines which older bundles survive publication.

This route is currently Unix-only. Start with a fresh store outside the source
tree or beneath one of its hidden directories, with an existing parent
directory. On Linux, a completed legacy root (`index_sentinel.json` with
`generation_complete = true`) is also migrated automatically into this store on
its next `fsfs index`, `fsfs watch`, or `fsfs index --watch` while searches keep
reading the legacy predecessor until `FSFS-CURRENT` publishes the first
generation. Configure a generation-local catalog:

```toml
[storage]
db_path = "{index_dir}/catalog.sqlite"
```

Provision verified semantic models as for ordinary indexing. This route does not
turn a missing model into a hash fallback, bypass producer checks, or repair old
vectors merely because a new model is installed.

### Import a model from an offline bundle

The workspace `fsfs-import-model` executable installs one explicitly selected
registered model from local files. Build it with the inference backend for that
model; the ordinary default features support Model2Vec and ONNX, and
`--no-default-features --features semantic-native` supports Model2Vec and the
native quality models. A lite build refuses a missing backend before creating
the cache.

```sh
cargo build --release -p frankensearch-fsfs --bin fsfs-import-model

fsfs-import-model --model potion-base-8m \
  --from-dir /media/potion-base-8M \
  --output /home/me/.local/share/frankensearch/models --offline --format json
```

`--output` names the model cache root used by your fsfs configuration, not an
index directory. The command adds the model's conventional subdirectory. For
example, `--model all-minilm-l6-v2-native` uses `all-MiniLM-L6-v2-native`, separate
from the ONNX model. The bundle must contain the selected model's pinned artifact
tree. The `--from-dir` route stays offline. Adding `--offline` makes that
choice explicit. This route does not change configuration or select a
different model.

Import uses the frozen manifest to verify the files, executes the registered
loader's golden-vector certificate, and checks the loaded producer's full
identity before installing the staged cache. A verified existing cache is
load-tested and reused even if the supplied bundle has been removed. A rejected
attempt preserves the previous cache, and a successful replacement retains its
backup. Caches inside sealed search generations are refused.

The JSON result includes the acquisition receipt, verified byte count,
manifest fingerprint, local-bundle or warm-cache provenance, and
`requires_reindex: true`. Success means **acquired-needs-reindex**: existing
index compatibility has not been assessed. Use the source-rebuild preview below
to regenerate vectors with the configured model and inspect results before
publication.

### Plan a network acquisition separately

The importer's `--network` route excludes `--from-dir` and `--offline`.
Inspect the plan before authorizing any transfer.

```sh
fsfs-import-model --model potion-base-8m --network \
  --output /home/me/.local/share/frankensearch/models --plan --format json
```

Planning leaves the cache unchanged. Review the exact model, canonical
cache destination and permitted HTTPS hosts. By default only the initial
manifest hosts are allowed. Unapproved redirects are refused before contact.
For additional approved redirect hosts, pass the full list of comma-separated
authorities with `--source-hosts` during both planning and execution. Wildcards
are refused.

Save only the reviewed `authorization` object to a file. To execute an
approved plan before expiry, repeat the same inputs and replace `--plan`
with `--authorization FILE`. A different scope needs a fresh plan and
approval. Generic download consent is insufficient. The ordinary
`fsfs search --recover-source` command has its own acquisition option below.

### Model-free indexes

The model-free lite build (`--no-default-features`, the MUSL and Intel macOS
release assets) publishes lexical-only generations with no vector tier. As on
the legacy layout, its searches run lexical-only, `append-batch` and `delete`
change keyword rows and membership only, and `compact` reports nothing to
compact and publishes nothing. `pressure.degradation_override` narrows or
refuses searches here as it does on the legacy layout.

## Build and query

On Linux a build into a directory with no index creates the store (on macOS
the build sets `FSFS_COMPLETE_GENERATIONS=1`). Inside the source tree the store
must sit beneath a hidden directory, like the default in-project
`.frankensearch`; a new index anywhere else inside the source stays legacy. On
Linux, a directory that already holds a completed legacy index
(`index_sentinel.json` with `generation_complete = true`) is automatically
migrated into this store on its next `fsfs index`, `fsfs watch`, or
`fsfs index --watch` while readers keep using the legacy predecessor until
`FSFS-CURRENT` publishes the first generation; an incomplete/interrupted legacy
root keeps its recovery path unless the build sets
`FSFS_COMPLETE_GENERATIONS=1` (the longer `FRANKENSEARCH_COMPLETE_GENERATIONS`
spelling takes precedence), which forces conversion, seeding the first
generation from the legacy index when its completion receipt comes from the same
fsfs build and configuration; `=0` keeps building legacy indexes:

```sh
fsfs index /work/source \
  --index-dir /work/search-store --config /work/fsfs.toml --format json
```

The success payload identifies the generation, its path and inventory digest,
and reports `publication: "durable"`. It also carries every field of the
legacy-layout index payload (file counts, `semantic_indexed_files`,
`index_size_bytes`, embedding outcomes, `meta.duration_ms`), with `index_root`
naming the selected generation. If the pointer rename succeeds but its
following directory synchronization fails, the command returns an error that
explicitly says the new generation is already visible and durability is
uncertain. It does not restore the old pointer or claim the build was aborted.

Once initialized, the store is recognized without the environment variable:

```sh
fsfs search "connection pooling" --index-dir /work/search-store \
  --config /work/fsfs.toml --no-daemon --format json

fsfs search "connection pooling" --index-dir /work/search-store \
  --config /work/fsfs.toml --no-daemon --stream --format jsonl

fsfs index /work/source --index-dir /work/search-store \
  --config /work/fsfs.toml --format json
```

The last command builds a successor. A search resolves and admits its bundle
once; it does not switch artifacts between progressive phases. Search does not
write a result cache or explanation session into the sealed bundle. `status`
and `doctor` inspect the selected bundle rather than the store container.

A malformed or missing selection in an initialized store is an error, not a
reason to scan for another generation or fall back to the legacy mutable index.
Setting the opt-in variable to false does not override that protection. Do not
point mutation commands at a sealed generation subdirectory.

## Preview a source rebuild before publishing it

The workspace `fsfs-recover` binary can rebuild a source directory into a sealed,
inactive generation, execute a query against that exact snapshot, and leave the
current generation selected until you explicitly apply the preparation:

```sh
fsfs-recover --index-dir /work/search-store \
  --config /work/fsfs.toml --rebuild-source /work/source \
  --query "How does connection pooling work?" --limit 10 --prepare \
  --save-preparation /work/prepared-search.json

fsfs-recover --index-dir /work/search-store \
  --config /work/fsfs.toml --resume-file /work/prepared-search.json \
  --query "How does connection pooling work?" --limit 10 --apply
```

Choose a query that exercises the required semantic tier. A lexical-only
match cannot authorize semantic recovery. If another process publishes a
successor between preparation and resume, the saved selection guard fails.
Prepare again against the new selection before applying.

Use `--apply` with `--rebuild-source` for one invocation that rebuilds, previews
and publishes. Source rebuilding always requires `--query` and an explicit
`--prepare` or `--apply`. It recomputes source embeddings with the configured,
already available models; it never downloads a model. A lexical-only build or
explicit `force_lexical_only` configuration prepares a lexical-only generation.
The store must be outside the source tree and the catalog generation-local.
Unlike ordinary indexing, this explicit recovery can start with a damaged
selected bundle or malformed bounded selection descriptor. It captures the
original descriptor under publication ownership, rebuilds independently from
sources, refuses inherited hardlinked artifacts, and retains the damaged bytes.
Unsafe selection objects (such as symlinks) and oversized descriptors still fail.

Preview supports the ordinary search filter through `--filter`, explicit
`--search-mode full|fast|quality|lexical`, and `--rerank` / `--no-rerank` and
`--ranking-priors` / `--no-ranking-priors` overrides. An explicit search mode
overrides configured fast-only and degradation selection; omitting it uses the
resolved configuration. `quality` queries the independently admitted quality
tier directly. Every stored tier still needs producer admission before any
restoration, even when the preview requests only one tier. These options require
`--query`, and filters apply to each returned phase.

With `--rebuild-source --search-mode quality`, the new generation contains Quill
keyword data and a standalone `vector/quality.fsvi`. The quality producer is
required for construction and preview; the fast model is never selected, loaded
or probed. This permits recovery with only a verified quality model installed.
The same topology applies to `fsfs search QUERY --quality-only --recover-source
SOURCE --index-dir STORE`: it builds and previews the quality generation, checks
the original selection, then runs the original quality query once against the
published reader. There is no fast vector artifact, and quality inference failure
leaves the old selection intact.

To acquire missing models and recover in one command, explicitly add
`--acquire-models` to the ordinary `fsfs search` recovery request:

```bash
fsfs search "how does the retry policy work" \
  --recover-source ./project --index-dir ../project-search \
  --acquire-models
```

Acquisition checks the source, destination, query and effective search policy
before downloading. It uses the registered model manifests and verified model
installer, reuses already verified models, and acquires only the tiers needed by
the selected build and search. The rebuild, preview, publication and final search
then run offline through the same guarded recovery flow. `--offline` and an
effective offline configuration refuse acquisition. Plain `--recover-source`
and the dedicated `fsfs-recover` command continue to require installed models.
After provisioning completes, rebuilding captures the then-current selection.
A competing publication during rebuilding or preview invalidates that guard;
recovery never rebases the prepared candidate onto the newer selection.
The acquisition flag does not authorize release checks, background downloading,
or daemon forwarding.

Quality-only source builds use one canonical input per semantic document;
the fast passage-window setting does not expand those rows. Saved incomplete
builds bind this primary tier as part of their indexing contract, so resume must
keep the same quality-only mode and configuration. A Full build cannot resume a
quality checkpoint or treat its vectors as fast vectors. After preparation, the
saved sealed target can be restored without source files, using the same required
quality preview. Ordinary full indexing continues to build its fast primary and
optional quality tier.

Failed indexing, producer admission, cancellation or a failed preview leaves
the previous generation selected. A successful source-rebuild preview must
return at least one hit from the sealed candidate before exporting its selection
guard or publishing. Semantic recovery must also exercise the requested semantic
tier; full search with quality enabled and configured must contain that tier and
complete quality refinement. A missing quality model cannot silently turn a
requested full recovery into a fast-only replacement. Explicit fast-only,
quality-deferred, and lexical-only policies keep their respective requirements.
An empty source, an unmatched filter, lexical fallback, or skipped required
refinement cannot establish a usable semantic rebuild. Use a query that matches
the candidate and exercises its semantic models. A failed preview can be retried
against the same preparation without changing its original selection guard.
Receipt-directed restoration can still deliberately select an empty historical
generation; the nonempty requirement applies to source rebuilding.

Preview releases publication
ownership, so another indexer can proceed; if it publishes first, applying the
old preparation fails instead of replacing its work. Existing readers keep
their pinned generation after a successful publication.

The version-2 saved preparation names the sealed snapshot, its original selection
guard and a digest of the exact preview request and resolved policy. It contains
no query text, filters or result bodies. Resume must repeat the same query,
limit, filter, output format, model selections, ranking, deadlines, degradation
and privacy policy. A changed or omitted query, a wider filter, or changed
configuration is refused before target admission or mutation. The source-rebuild
requirement also survives restart: the new process must again return a useful
result and exercise the required semantic tiers before selecting the candidate.
Older preparation files without this binding are rejected. A receipt-directed
preparation that intentionally requested no preview may still resume without
one, or add a preview; deliberate restoration of an empty generation remains
supported.

Resuming does not rescan the source, and source changes after preparation do not
alter the target. Keep the preparation in trusted storage outside the store; it
is not a signature or retention pin. The response names the new generation and
reports `source_rebuild_performed` only for the invocation that rebuilt it;
`preview_requirement` records the independent obligation carried across resume.
Use the receipt-directed durability confirmation command after an uncertain
publication rather than rebuilding again. This capability uses the cooperative
complete-store protocol; it does not execute the core recovery planner's
model-acquisition or fixed-authority actions.

### Resume an interrupted source build

For a long rebuild, save its inactive-build handoff before indexing starts:

```sh
fsfs-recover --index-dir /work/search-store \
  --config /work/fsfs.toml --rebuild-source /work/source \
  --query "connection pooling" --limit 10 --prepare \
  --save-build /work/search-build.json \
  --save-preparation /work/prepared-search.json
```

If indexing is interrupted before a sealed preparation is produced, explicitly
resume that candidate with the same source, query and resolved policy:

```sh
fsfs-recover --index-dir /work/search-store \
  --config /work/fsfs.toml --rebuild-source /work/source \
  --query "connection pooling" --limit 10 --prepare \
  --resume-build /work/search-build.json \
  --save-preparation /work/prepared-resumed-search.json
```

`--save-build` creates a flushed handoff outside the store before model or index
work begins, with private permissions on Unix. It never overwrites an existing
file. `--resume-build`
reacquires normal publication and engine writer ownership and opens exactly the
named inactive candidate. It keeps the original selection guard: another
publication, a relocated source/store, a changed indexing contract, or a changed
or unprovable executable refuses resume. Linux can prove the same running
executable across processes; platforms without that proof support only reuse
within the original process. There is no abandoned-directory scan or automatic
ordinary `fsfs index` resume.

Resume rediscovers sources and rechecks each recorded content hash and actual
model producer. Only a consistent **durable** checkpoint can reuse completed
vectors. Changed or removed inputs are reconciled, and changed producers require
new vectors. Work marked undurable is re-embedded; interruption inside a batch
can therefore require rebuilding the entire candidate. Saving a build handoff
does not certify semantic readiness or preserve every partially processed batch.

The build handoff and sealed preparation serve different stages. Once the
candidate is sealed, `--resume-build` refuses mutation; use the successful
`--save-preparation` receipt with `--resume-file` to preview/apply that immutable
snapshot or confirm its publication durability. A resumed source build still
requires a useful query preview before publication, and a separate preparation
file should be retained for that next stage.
If sealing finished without a trusted preparation receipt being exported, start
a new recovery build; the build handoff alone cannot authorize sealed restoration.

## Warm standard-input serving

A long-lived process can reuse admitted models and indexes while following
complete-generation publication between requests:

```sh
fsfs serve --index-dir /work/search-store --config /work/fsfs.toml --format jsonl
```

Send the existing JSON request shape, for example
`{"query":"connection pooling","limit":10}`, or a plain query line. Each
request uses the buffered `fsfs.search.serve.v16` response shape, after
one ready event. Send `quit` or close stdin to stop. This is not the progressive
socket transport: use direct `search --stream` for immediate phase delivery.

Before executing a request, the server checks the selection and fully admits
any successor before swapping resources. The runtime's hydration paths and
its lexical/vector resources stay together. A changed generation invalidates
the in-memory result cache. A malformed selection or failed admission returns
an error for that request, even when the old query was cached; repairing the
selection permits a later retry without silently serving stale hits.

Input is bounded to 1 MiB before JSON parsing; responses are fully encoded under
the existing 4 MiB daemon-response limit before bytes are emitted. Output errors
return and release the retained reader. Like the existing stdio server, stdin
reads block on the command's owning lane: cancellation is observed between
reads and requests, not promised to interrupt an idle blocked read. No detached
input worker is introduced.

On Unix, the daemon uses a socket owned by the complete store:

```sh
fsfs daemon --index-dir /work/search-store --config /work/fsfs.toml --idle-timeout-ms 0
fsfs daemon --index-dir /work/search-store --config /work/fsfs.toml --stop
```

The first command stays in the foreground and listens at
`/work/search-store/fsfs-query.sock`; zero disables idle expiry. To use another
socket, pass the same `--daemon-socket <path>` to `fsfs daemon` (or
`fsfs serve --daemon`, the legacy spelling), to `fsfs daemon --stop` and to its
clients: a `.sock` path in the store root or in an existing directory outside
the store, never inside its generation or reader directories or in another
store's root. No directory is created for it, and its lock file sits next to it. When the default socket path exceeds the
Unix limit (107 bytes on Linux, 103 on macOS), the daemon refuses it before
binding and names the path; name a shorter socket instead. Search still works
there in process.
SIGINT or SIGTERM stops the daemon with exit status 0 and removes its socket; a
second stop signal forces exit 130. Each connection
accepts one newline-terminated query; plain queries return a buffered response. The stop
command addresses that socket and remains usable if the generation selection is
damaged. It waits (up to 10 s) until the socket no longer accepts, then prints
a receipt (`{"stopped": true, "socket": …, "elapsed_ms": …}` with
`--format json`). It does not start a replacement daemon or repair the selection.

With that daemon running, forward a buffered search explicitly:

```sh
fsfs search "connection pooling" --daemon --limit 10 \
  --index-dir /work/search-store --config /work/fsfs.toml --format json
```

The client checks the store and resolved configuration against the daemon;
filters, limits and the search policy (`quality_weight`, `rrf_k`,
`quality_timeout_ms`, `fast_only`, `rerank`, `rerank_timeout_ms`, and so
`--fast-only` and `--rerank`) apply to the individual request, so one daemon
serves clients that differ only there. Use the same configuration otherwise.
`--quality-only` also travels with each request and selects direct quality-tier
retrieval, preserving filters and limits without requiring the fast model.
It requires a compatible quality index and ordinarily returns one `Initial` phase; an
unavailable quality tier or a quality timeout fails the request. The daemon
keeps quality-only cache entries separate from hybrid and fast-only results.
Buffered and progressive forwarded searches share the daemon's in-memory result
cache with raw buffered requests that resolve to the same query, limit, mode,
filter and policy, as on the legacy layout; searches with inline explanations
always run, and a newer generation drops the cached replies. Through a named `--daemon-socket`, a configuration
mismatch, corrupt selection, or invalid reply fails the request without opening
local search resources or retrying retrieval. A plain search (daemon transport
is the default) with no daemon listening starts one, detached and with the
same idle timeout as a legacy auto-started daemon, and searches in process
until it accepts, so later searches are warm; a socket left by a crashed daemon
is treated the same way. When the store's daemon runs with another
configuration (after a config edit, say) or was started by another fsfs build
(after an upgrade), it refuses before searching; a plain search then stops it
and starts one like itself the same way.
Two clients with different configurations on one store therefore keep
replacing each other's daemon; give one of them a named `--daemon-socket`.
A search through a named `--daemon-socket` with no daemon listening starts one
on that socket the same way, but never searches in process: if none comes up
in time, or the one listening runs with another configuration, it fails
closed.

Complete-generation CLI forwarding supports `--expand` in buffered and
streamed searches. The client owns the expansion provider and credentials
and sends query variants to the daemon. The daemon keeps one admitted
generation and its models for the whole request. A concurrent publication
can serve later requests without changing the generation used for expansion.
The expanded result bypasses the ordinary query cache. The client rejects
a reply bound to a different request. Keep this CLI exchange distinct from
the raw socket request below. Adding an expansion field to a raw request
does not perform the client handshake.

For progressive delivery, use `--daemon --stream` with
`--format jsonl` or `--format toon`. The client validates request identity,
frame sequence, and terminal completion; once a connection is accepted, a
transport failure never retries the query locally. Direct `--no-daemon
--stream` and the raw progressive socket protocol below remain available.

## Progressive Unix-socket requests

The complete-generation socket daemon also accepts progressive requests:

```sh
fsfs daemon --index-dir /work/search-store --config /work/fsfs.toml
```

Send one newline-terminated JSON request on a socket connection:

```json
{"query":"connection pooling","limit":10,"stream":true,"mode":"full"}
```

The response reuses the direct search `fsfs.stream.query.v1` JSONL frames,
including Started, ordered phase output, generation/producer annotations and
Terminal. A request pins one admitted generation for every phase and bypasses
the result cache and persistent explanation writes. The next request refreshes
selection before using either the cache or the search resources.

The optional `mode` selects `full` (the default), `fast_only`, `quality_only`,
or `lexical_only`; `fast`, `quality`, and `lexical` are accepted aliases.
For example, a request can search the independently admitted quality tier:

```json
{"query":"connection pooling","limit":10,"stream":true,"mode":"quality_only"}
```

Quality-only requests require the selected generation's quality vectors and
their matching model. Admission failures, a conflicting `fast_only` policy,
or pressure settings that disable quality search return an error before the
first stream frame. Lexical-only requests do not load semantic models, and
fast-only requests do not run quality refinement. Started metadata identifies
the selected retrieval mode and its admitted vector producer, when present.

Along with `query`, `limit`, `stream`, and `mode`, a request may override
`filter`, `rerank`, `rerank_timeout_ms`, `quality_weight`,
`quality_timeout_ms`, `rrf_k`, and `fast_only`. These fields use the same
validation and policy as buffered requests; omitted tuning values inherit the
daemon startup configuration. Model, format, and unknown protocol options are
refused. Buffered CLI forwarding uses its separate versioned request. The
legacy v4 request-overlay protocol is not supported by this endpoint.

A refusal before any stream bytes are emitted uses the existing buffered
`ok: false` error response. Once streaming starts, an output failure or outer
deadline closes the connection; it never appends a buffered envelope or retries
the query. Clients must treat EOF without Terminal as failure, retaining any
already received Initial as partial results rather than declaring completion.

Flush attempts nonblocking delivery immediately. Backpressure retains at most
4 MiB of pending/staged bytes; exhaustion fails the request instead of allowing
unbounded queue growth. Socket reads, asynchronous admission/search, and output
delivery have deadlines. Shutdown is checked even when an asynchronous search
never wakes itself. These are cooperative bounds, not preemption of a blocking
synchronous poll. No detached worker is added and one request timing out does
not cancel the shared daemon context.

## Watching, mutations, retention, and current boundaries

Complete-store routing also supports `watch` and `index --watch`, publishing
successor generations (including source-aware watch deltas for small edits)
without holding a serving-index writer between publications. See
[complete-generation watch](complete-generation-watch.md) for the bounded
notification queue, source recheck, framed receipts and remaining update costs.
Buffered and progressive Unix-socket serving preserve the daemon shutdown path.

Complete-generation stores also support:
- `fsfs tui` (the operations dashboard, which pins one generation for the session),
- `fsfs-live` (a separate read-only search terminal that follows publications from another process),
- `fsfs live-search --tui` (the editable subscription in the main executable, with optional `--watch-source` publication),
- `fsfs explain <rank>` and `fsfs search --explain`,
- `fsfs search --expand` (pins a single generation across variants with either direct or daemon execution),
- `fsfs append-batch`, `fsfs delete` (exact IDs and `--prefix`), and `fsfs compact` (each publishes a new complete successor generation while existing readers keep their bundle),
- `fsfs flush` (revalidates and synchronizes the selected generation, inventory, and selection descriptor), and
- `fsfs-recover` (`inspect`, `prepare`, `apply`, `confirm-durability`, and explicit `.fec` RaptorQ reconstruction with `--repair-vectors` or `--repair-artifacts`; workspace binary target `crates/frankensearch-fsfs/src/bin/fsfs-recover.rs`).

### Repairing keyword and vector artifacts without source files

`fsfs-recover --repair-artifacts` reconstructs protected files in a new complete
generation. It supports the canonical fast/quality vectors and the selected
Quill engine's `MANIFEST`, `MANIFEST.prev`, and `seg-<16 hex digits>.fslx`
segments. This can restore keyword or hybrid search after bitrot, truncation,
or a missing protected file even when the original source tree is unavailable.
The narrower `--repair-vectors` option continues to require intact lexical data;
the two options are mutually exclusive.

The stock `fsfs index` command leaves keyword files unprotected. To recover
those files, keep the source tree and use `--rebuild-source DIR`. Source-free
keyword repair requires a publisher that created the keyword sidecars before
sealing the original generation.

Use the generation ID and manifest SHA-256 from the original trusted publication
receipt. Each repaired file must have an intact `.fec` sidecar authenticated by
that receipt, and its reconstructed bytes must match the original SHA-256 and
length. Catalogs, selection pointers, unprotected metadata, and sidecars must
remain intact. A blue-green lexical `CURRENT` must still identify the exact
Quill directory; recovery never guesses a sibling or accepts a replacement
inventory derived from damaged bytes.

For a separate preview and publication step:

```bash
fsfs-recover --index-dir /data/search-store \
  --generation "$GENERATION_ID" --manifest-sha256 "$MANIFEST_SHA256" \
  --repair-artifacts --prepare --query "memory ownership" \
  --save-preparation /data/recovery-prepared.json

fsfs-recover --index-dir /data/search-store \
  --resume-file /data/recovery-prepared.json --apply \
  --query "memory ownership"
```

Both commands must use the same resolved model and preview policy. Supply the
same `--config` to each when using an explicit configuration file. Preparation
keeps the current selection unchanged and returns a new generation receipt plus
`repaired_from`. Applying that saved preparation re-admits the repaired engine
and every stored vector producer, then refuses if another publication changed
the original selection. Repeat neither repair flag on the resume command.

Original damaged files and failed partial copies remain untouched and retained;
no source reindex, model download, or automatic deletion occurs. Repair requires
Unix directory durability support. The default total copy budget is 1 GiB
(`--max-copy-bytes`); each damaged artifact is limited to 128 MiB and its sidecar
to 256 MiB. These bounds constrain payload and I/O, not peak memory. A missing
or corrupt sidecar, unsupported artifact, or inadmissible store security profile
is refused before copying begins.

### Recover the previous selected generation

A complete store records the activation that each publication replaced. To
inspect the most recent distinct predecessor and preview it against its retained
source and models, run:

```sh
fsfs recover --index-dir /work/search-store --previous \
  --config /work/fsfs.toml --query "connection pooling"
```

For a separate approval or restart, add `--prepare --save-preparation FILE`,
then use `--resume-file FILE --apply` with the same query and configuration.
This pins the decision to the exact selection that was observed. To preview
and restore in one invocation, use `--previous --apply`. Restoration records
a new activation and preserves both bundles.

This works with a damaged current bundle when the active descriptor and
the required history links remain intact. It skips repeated selections of
the same generation. The first publication has no predecessor. If the active
descriptor, required history, or previous bundle is unavailable or corrupt,
use an independently trusted target receipt or rebuild from source.

### Automatic retention and legacy conversion

After durable publication, ordinary `index`, `watch`, `append-batch`, `delete`
and `compact` commands default to collecting older generations and abandoned
unsealed builds. They keep the selected generation, the immediate predecessor
and live reader pins. Set `FRANKENSEARCH_GENERATION_RETENTION=report` for a
preview or `off` to keep all generations. The canonical variable takes
precedence over the legacy `FSFS_GENERATION_RETENTION` spelling.

The [live source watcher](../live-search-source-watch.md) uses a separate
policy. A finite `fsfs live-search --watch-source` run keeps every bundle
unless you explicitly authorize store-wide collection with
`--collect-superseded`. An unbounded run requires this grant. The separate
`fsfs-live` terminal only reads published generations. Neither a query edit
nor a local model import authorizes publication or collection.

On Linux, completed legacy roots (`index_sentinel.json` with
`generation_complete = true`) migrate automatically on the next `fsfs index`,
`fsfs watch`, or `fsfs index --watch`; incomplete legacy roots, non-Linux hosts
without `FSFS_COMPLETE_GENERATIONS=1`, and roots with
`FSFS_COMPLETE_GENERATIONS=0` keep their legacy layout and retain the mutable
watcher writer-lock exclusion (`bd-z2nfa`). The complete-generation
store assumes cooperating writers and a trusted directory tree; its inventory
checks are not a hostile-directory anti-rollback authority (`bd-xomn`). Within
one process, a file whose device, inode, length and modification and change
times are unchanged since that process hashed it is not hashed again; a new
process verifies every byte unless seeded from a compatible `FSFS-REUSE.json`
receipt.

## Focused validation

The command-level tests are in `runtime/complete_cli.rs`. Subprocess tests in
`tests/complete_generations_cli.rs` invoke the actual compiled executable and
bound each child lifetime. Refusal cases run without models. The positive
semantic subprocess case requires a verified Potion cache and must be invoked
explicitly; it covers the fast semantic tier, not quality-tier acceptance:

```sh
cargo test -p frankensearch-fsfs --no-default-features --lib complete_cli
cargo test -p frankensearch-fsfs --no-default-features --lib complete_daemon
cargo test -p frankensearch-fsfs --no-default-features --test complete_generations_cli
FSFS_COMPLETE_GENERATION_TEST_MODEL_DIR=/verified/model-cache \
  cargo test -p frankensearch-fsfs --no-default-features --features semantic-support \
  --test complete_generations_cli complete_cli_binary_semantic_rebuild_search_and_stream \
  -- --ignored --exact
```

These tests were added without local Rust execution in the editing environment;
no compile, formatting, test, performance or full-release qualification is
asserted by this document. Warm-server tests replay genuine published bundle
selections at controlled output boundaries; they do not certify a real-model
cross-process watcher lifecycle.

Socket tests additionally exercise early delivery while the producer is still
running, bounded backpressure, deadline/drop behavior, pre-admission refusal,
no buffered fallback after streaming starts, and canonical frame decoding while
published generations change or selection is repaired. These remain unexecuted
in the editing environment and do not establish real-model quality-tier timing.
