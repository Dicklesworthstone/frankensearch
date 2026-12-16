# Partitioned native indexes in the executable

`frankensearch-native index --shard-size N` builds a complete partitioned
source/vector inventory and one global Quill index. No alternate search engine
or shard-local BM25 merger is introduced. Without that option indexing retains
the ordinary single-cohort layout and existing receipt format.

```sh
cargo build -p frankensearch --features hybrid \
  --bin frankensearch-native --release

# Parent directories and the local embedding models must already exist.
frankensearch-native index \
  --index-dir /absolute/indexes/g1 \
  --receipt /absolute/receipts/g1.json \
  --input /absolute/documents.jsonl \
  --model-dir /absolute/models \
  --shard-size 5000

frankensearch-native search \
  --receipt /absolute/receipts/g1.json \
  --model-dir /absolute/models \
  --query 'retry network requests' --stream --timeout-ms 5000 \
  --filter '{"metadata":{"project":"alpha"}}'
```

The ordinary JSONL input language, unique-ID requirement, source limits and
model options apply: at most 100,000 documents, 16 MiB per record and 256 MiB
per input stream. Partition size is 1–100,000; more than 1,024 partitions is
refused before model loading or candidate creation. Input is validated before
any partition starts. An empty source still produces one identity-bearing
partition. Both tiers are required unless `--fast-only` is explicit; native
HNSW remains the default unless `--exact` is supplied. Native quality profiles
and `--quality-model-dir` work as documented for the ordinary command.

The selection schema `frankensearch.native.sharded-selection.v1` explicitly
chooses the partitioned loader. It binds the complete hybrid receipt, not a
vector-only or child receipt. Search follows that schema automatically; it does
not need a shard-size option. No filename scan, original-producer replacement,
missing-shard omission, graph-to-exact fallback or failed-open layout fallback
is performed. Aggregate native reopen limits apply before vector allocation,
with the command's document ceiling, plus the existing per-artifact and global
lexical limits. A receipt must be stored outside every sealed ancestor.

## Search contract and output

Fast, independently retrieved quality, full refinement and optional native
cross-encoder reranking all use the existing native library APIs. Each tier
embeds once per query, not once per partition. Source filters constrain every
partition and the global Quill candidate population before fusion and
hydration; restrictive scopes refill candidate windows instead of dropping an
already-truncated output page. Empty scopes skip inference but not identity or
required-tier admission. Reranking uses only the eligible retained source text.

Query exclusions use the [native query contract](native-search-cli.md#query-exclusions):
the global immutable Quill population supplies one complete excluded-ID set,
shared by every partition and both tiers. Explicit scopes and exclusions are
intersected before candidate cutoffs. Models receive positive text only;
exclusion-only queries use lexical complement results without inference.

Buffered queries require all requested phases to complete successfully.
Streaming reuses the ordinary command framing and deadline code: Initial is
flushed before quality inference, and Refined before reranking. One absolute
query deadline covers scoping, all retrieval stages and reranking; delivery
between phases consumes the budget. A timeout retains previously delivered
results and marks the terminal frame accordingly. Output failure stops
execution rather than appending a contradictory frame after partial output.

Partitioned result payloads include `layout: "sharded"` and `partitions`. Each
result preserves the ordinary score/metadata fields and adds separate nullable
`fast_row` and `quality_row` objects, each containing `shard` and `physical_row`.
The ordinary bare `index` is absent/null. Row coordinates refer to that response's
complete generation; a rank number is never a physical row or partition number.
No coordinate is synthesized for a lane that did not retrieve the document.
Unpartitioned queries retain their existing output fields and shapes.

Partitioned indexing, buffered/streamed search, warm serving with explicit
external activation, source updates and authenticated-source rebuilds are supported.
The corresponding library lifecycle APIs remain available. This does not change
default fsfs behavior or its generation authority, create a durable CURRENT
selector, establish persistent antirollback, or authorize removing predecessors.

All admitted source/vector partitions remain resident and Quill retains mapped
files. Partition size is not a peak-RSS guarantee. Graph/model/filesystem work
and blocked input/output are not preemptible; deadlines reject late completion,
not promise hard interruption. This integration claims no measured speedup,
real-model quality, ANN recall or platform qualification.

Focused deterministic regressions (no model files required):

```sh
cargo test -p frankensearch --features hybrid --bin frankensearch-native \
  sharded::tests
```

## Warm serving and activation

`serve --receipt SHARDED_JSON` opens every selected partition and the global
Quill reader once, then reuses those owners and the loaded models for subsequent
JSONL requests. It uses the same bounded input loop, query parser, filter
intersection, progressive framing, total deadlines and output-failure policy as
the ordinary server. There is no separate sharded network service or protocol.

```sh
frankensearch-native serve \
  --receipt /absolute/receipts/g1.json \
  --model-dir /absolute/models \
  --allow-activation --timeout-ms 5000
```

The existing `op: "status"` control reports the current generation, document
count and required quality presence, plus `layout: "sharded"` and `partitions`.
The native-HNSW booleans are true only when every partition of that tier has a
graph; they do not mean that a mixed native/exact tier is wholly native.

An `op: "activate"` request requires the complete exact `expected_generation`
from ready/status (including its actual nonce) and the absolute path of a trusted
successor receipt. Activation is refused unless `--allow-activation` was given.
The selected receipt must use the same layout and original per-tier producers.
Prepare a higher-generation successor with `update` below or the sharded library
update/seal APIs, retaining its complete hybrid receipt; ordinary `index` starts
a fresh generation sequence and does not imply successor lineage.

Admission reopens all selected sources, vectors, native graphs and global
Quill through the original loaded models and resource limits. It does not run
inference, discover directories, change models, repair missing shards or fall
back to an ordinary index. The exact-predecessor live API installs the complete
candidate only after admission. Failed admission leaves the old head available;
a concurrently superseded predecessor is refused at installation.

Each query pins once through final delivery. Its scope, reranker text and both
row maps remain on that generation after activation. Subsequent queries obtain
the successor and recompute requested source scopes. Serving is sequential, so
admission delays later stdin requests; this is not a concurrent request server.
Output failure after activation stops input consumption without undoing the
installed generation or adding a contradictory failure frame. Reconcile a lost
acknowledgement through status rather than replaying a stale predecessor.

Activation grants no source-writing permission. `--allow-updates` separately
enables the source transaction protocol described below; without that grant,
update controls perform no path access or inference. All activation remains
process-local: no durable CURRENT switch, restart selector or persistent
antirollback is added.

## Source updates and deliberate repartitioning

`update` accepts the same JSONL upsert/delete language for an explicitly selected
sharded receipt. Supply `--shard-size` for each sharded update; the capacity
originally requested at index time is not recorded in occupied partition lengths,
especially after deleting everything. No capacity is guessed and no layout change
is inferred. Ordinary updates continue to omit `--shard-size` and retain their
existing single-cohort implementation.

```sh
frankensearch-native update \
  --receipt /absolute/receipts/g1.json \
  --index-dir /absolute/indexes/g2 \
  --new-receipt /absolute/receipts/g2.json \
  --input /absolute/changes.jsonl \
  --model-dir /absolute/models \
  --shard-size 2500 --batch-size 16
```

The old receipt must admit every source/vector/graph/Quill artifact and the original
per-tier producers before update inference begins. The complete final source set,
including unchanged survivors in all partitions, must fit the command's document,
record and encoded-byte limits and the 1,024-partition ceiling before candidate
creation. The last edit per ID wins, but overwritten malformed operations are
still errors. No model substitution, failed-shard omission or quality fallback
is permitted. Use the original explicit quality-backend options when applicable.

The existing native update engine reuses vectors by source ID, exact prepared
content, producer identity and precision, not old shard position. Unchanged bodies
can move between partitions without inference; title/metadata-only edits update
source and global Quill without re-embedding. Inserts and changed bodies are
embedded once per required tier. Precision and graph policy are inherited from
the admitted predecessor. Deleting everything retains one empty identity-bearing
partition and can be followed by an ordinary sharded update after restart.

Every source/vector image and the global Quill index is rebuilt in the new
directory. Native graphs retain eligible predecessor topology and insert new rows
when a whole predecessor partition survives unchanged within a successor; changed
vectors, removed rows, or different graph policies select a full build. Every
graph is saved with a receipt bound to the new vector owner, including physical
row remapping. This is not O(changed-bytes) writing or a measured speedup.
The new complete hybrid receipt is saved and synced before a
successful `updated` response. Old files, receipts and readers remain untouched.
Cancellation or a required late-stage failure can leave inert candidate files,
but never a partial-index success receipt. Failed output after receipt persistence
does not undo that saved generation. Use fresh destinations for retries.

This command does not activate a running server. Its receipt can be supplied to
the existing opt-in activation control, or used for a fresh search/server process.
Neither action establishes persistent CURRENT authority or authorizes collection.

```sh
cargo test -p frankensearch --features hybrid --bin frankensearch-native \
  update::sharded_tests
```

## Warm source transactions

A sharded `serve --allow-updates` accepts the existing `op: "update"` control
with one additional required field, `shard_size`. It is a per-transaction value,
not a server startup flag or an inference from the old partition occupancy.
Ordinary single-cohort update controls continue to omit it; supplying it on an
ordinary server is refused rather than silently changing its layout.

```sh
frankensearch-native serve \
  --receipt /absolute/receipts/g1.json \
  --model-dir /absolute/models \
  --allow-updates
```

Send a JSONL object containing `op: "update"`, an optional request `id`, the exact
`expected_generation` object from ready/status (including its real nonce), NEW
absolute `index_dir` and `new_receipt` paths, `shard_size: 2500`, and a `changes`
array. Each change uses the same upsert/delete language as the one-shot command.
The existing 1 MiB request bound and 1–1,000 mutation bound remain. Last edit per
ID wins; invalid overwritten operations, unknown fields, empty changes, wrong
predecessors and invalid partition policies do not become queries or successful
partial transactions. The final source and partition limits include every
unchanged survivor, not just the delta, and precede candidate creation.

For a full rescan, send a `documents` array in place of `changes`. Each item
uses the `index` document schema. Both layouts accept up to 1,000 unique
records within the request byte limit. Omitted IDs are removed from the
successor, and an empty array selects an empty corpus. The response counts
supplied and removed IDs. The same generation check, `--allow-updates`
permission and shard-size rules apply.

The original retained model instances and source/vector owners feed the native
live-update builder. No receipt is reopened or replacement model loaded during
preparation. It builds every required successor tier and one global Quill index,
seals the complete hybrid inventory, then creates and syncs the new receipt.
Only afterward does the existing native live selector compare the exact
predecessor object and install the completed successor. A higher sequence does
not authorize overwriting a competing update. New queries acquire the new cohort;
old scopes, progressive queries and rerankers keep their original text and rows.
The acknowledgement includes the installed generation, new selection receipt,
`layout: "sharded"`, partition count and number of distinct edited IDs.

The common ordinary/sharded failure receipt records effects before attempting
them. `receipt_state: "not_started"` means receipt persistence was not attempted;
`"uncertain"` means creation/write/sync was attempted and its outcome needs
inspection; `"durable"` with `saved_not_installed: true` means the saved candidate
survives a refused or cancelled install. Candidate files are never automatically
deleted. The final cancellation check precedes installation. A failed output
write after successful installation stops the session without undoing the swap
or appending a contradictory failure frame. Inspect status and the named receipt
to reconcile a lost acknowledgement, rather than replaying a stale predecessor.

This is a trusted writing-controller interface. Search filters are not mutation
authorization; `--allow-updates` does not grant `--allow-activation` or vice versa.
Serving remains sequential: building delays later input requests. Query deadlines
do not time out a transaction that may already have persisted effects. Only
embedding inference is reused; artifact images and global Quill are fully rebuilt.
Restart still requires an explicitly selected receipt, and there is no durable
CURRENT authority, garbage collector, model migration or throughput claim here.

```sh
cargo test -p frankensearch --features hybrid --bin frankensearch-native \
  serve::warm_update
```

## Complete a fast-only sharded selection

`complete-quality` adds a quality tier while preserving every admitted fast
vector and the original source records. The new `--shard-size` is explicit and
may differ from the predecessor's layout; reuse follows source IDs across shard
boundaries. The original fast model and a compatible local quality provider must
both be available.

```sh
frankensearch-native complete-quality \
  --receipt /absolute/receipts/fast-g1.json \
  --index-dir /absolute/indexes/full-g2 \
  --new-receipt /absolute/receipts/full-g2.json \
  --model-dir /absolute/models \
  --shard-size 2500 --batch-size 16
```

The new quality tier uses F32 and native HNSW by default; `--quality-exact`
selects exact quality retrieval. Fast precision and graph policy are inherited.
`--quality-backend` and `--quality-model-dir` select the quality provider as on
fresh indexing. Existing quality tiers, replacement input and `--exact` are
refused. Only a complete, sealed two-tier cohort receives a new selection receipt
and a `quality_completed` event. Any final-shard failure leaves the original
receipt usable, and no successful prefix is published as a complete generation.

The command creates complete successor artifacts and a global Quill index;
it saves fast inference, not all corpus-wide storage or graph work. It does not
activate a server or create a durable CURRENT authority. Open the new receipt
with both matching models to use quality/full mode. See `native-search-cli.md`
for destination, cancellation and receipt-persistence behavior.

## Rebuild after search-artifact damage or a deliberate model migration

`rebuild --shard-size N` authenticates the complete retained source from a sharded
receipt without opening the old vector images, native graphs, graph receipts or
Quill files. Those derived files may be missing or corrupt. The original models
need not be installed. Every source record and every link in its descriptor chain
must remain intact: a missing final partition or corrupt source is an error, not
permission to salvage a successful prefix or discover another generation.

```sh
frankensearch-native rebuild \
  --receipt /absolute/receipts/g1.json \
  --index-dir /absolute/indexes/rebuilt-g2 \
  --new-receipt /absolute/receipts/rebuilt-g2.json \
  --model-dir /absolute/models \
  --shard-size 2500 --batch-size 16
```

Use `--quality-backend` and `--quality-model-dir` to explicitly select a native
quality producer as on fresh indexing. Both tiers are required by default, even
when the old source was fast-only; `--fast-only` explicitly requests just fast.
`--exact` explicitly selects exact retrieval, otherwise native HNSW is rebuilt.
The shard size is required for a sharded receipt and forbidden for an ordinary
rebuild. The command retains its receipt-selected layout, never guesses capacity
from old shard occupancy and never reads stdin or a replacement JSONL corpus.

The library first authenticates all descriptors and preflights their complete
source inventory, then reads every ordered source stream. Before model loading
or candidate creation, the command checks exact generation and count, the original
CLI ID contract, 100,000 documents, 16 MiB records, 1,024 output partitions and a
256 MiB aggregate recovery-input limit. That last limit includes all source headers
and source/child/root/hybrid descriptor bytes, not a separate allowance per shard.
This can be stricter than the ordinary 256 MiB JSONL ingestion limit because the
sealed descriptors also consume space. It bounds input, not peak resident memory.
See `native-sharded-recovery.md` for the library API and authentication boundary.

The existing complete builder re-embeds every document with the explicitly chosen
local producers and regenerates every source/vector image, graph and global Quill
index. No old vector is reused or relabelled. Prepared content, titles, metadata
and IDs are unchanged. The new generation has a checked higher sequence and fresh
nonce; the newly saved receipt identifies the actual new producers and complete
hybrid seal. Strict reopening/update still reject producer mismatches, even when
the replacement has the same dimension.

Destinations must be new, non-overlapping and outside the sealed predecessor,
including parent aliases. Cancellation, missing models or required-stage failure
cannot produce a successful rebuild receipt. Partial candidate files may remain
for inspection, but are never adopted, overwritten or deleted by retry. The
receipt is created and synced only after complete sealing. Failed output after
that persistence does not undo the completed snapshot. Old receipts, mapped files,
live selections and retained readers remain untouched.

Rebuild leaves a running server on its existing snapshot. For a same-producer
successor, use `activate` with `--allow-activation`. For replacement producers,
open the new receipt with matching models or grant `serve --allow-model-migration`
to a trusted controller. These grants are independent.

Send `op: "activate_model_migration"` with the complete `expected_generation`
from the running session, the new `receipt`, `model_dir` and a required Boolean
`exact` matching the rebuild's `--exact` choice. Include `quality_backend` and
`quality_model_dir` when using a native quality model. The candidate must be
strictly newer, keep the same layout and match the entire retained source.
Failure to load a producer, a stale generation or an invalid receipt leaves
the old serving snapshot in place. After success, fetches naming its predecessor
fail. Search again for the new generation before requesting source windows.
Existing independent readers retain their own snapshots.

No durable CURRENT authority, antirollback floor, backup of damaged source data,
cleanup permission or measured performance claim follows from recovery.

```sh
cargo test -p frankensearch --features hybrid --bin frankensearch-native \
  update::rebuild
```
