# frankensearch

<div align="center">
  <img src="frankensearch_illustration.webp" alt="frankensearch - Two-tier hybrid local search for Rust">
</div>

<div align="center">

[![Crates.io](https://img.shields.io/crates/v/frankensearch.svg)](https://crates.io/crates/frankensearch)
[![License: MIT+Rider](https://img.shields.io/badge/License-MIT%2BOpenAI%2FAnthropic%20Rider-yellow.svg)](./LICENSE)

</div>

Two-tier hybrid local search for Rust and the `fsfs` standalone CLI: fast first-pass results, then quality refinement.

## Quick Navigation

- [Install In One Line](#install-in-one-line)
- [Quick Start](#quick-start)
- [How It Works](#how-it-works)
- [Architecture Breakdown](#architecture-breakdown)
- [Algorithms Used](#algorithms-used)
- [Library Integration Quickstart (Rust)](#library-integration-quickstart-rust)
- [Feature-Flag Decision Table](#feature-flag-decision-table)
- [Config Recipes](#config-recipes)
- [Troubleshooting by Symptom](#troubleshooting-by-symptom)
- [Reference Appendix](#reference-appendix)
- [Key Source Files](#key-source-files)
- [Glossary](#glossary)
- [Knob Impact Matrix](#knob-impact-matrix)

## Install In One Line

```bash
curl -fsSL https://raw.githubusercontent.com/Dicklesworthstone/frankensearch/main/install.sh | bash -s -- --easy-mode
```

The installer verifies every downloaded archive before replacing a binary. A
missing or malformed checksum, unavailable SHA-256 tool, or mismatch is a hard
failure. If the platform has no full semantic release artifact, the ordinary
path builds the loader-capable default from source; it never silently installs
the model-free lite profile. Use `--lite` only when that reduced capability is
intentional: lite indexes, watches and searches by keyword only (its index
has no vector tiers, so a running `fsfs watch` does not block searches from
other processes). On Intel macOS the standard profile reports
`unsupported_platform` because the pinned ONNX Runtime has no x86_64 Darwin
distribution. Use `bash install.sh --native` to build the ONNX-free semantic
profile from the release source and check its two model loaders on the host.

The Linux x86-64 full archive requires glibc 2.39 or newer (Ubuntu 24.04 and
later) from fsfs 1.12.2, which is built inside Ubuntu 24.04 by
`scripts/build_fsfs_gnu_full_release.sh`; 1.10.0 through 1.12.1 required 2.43.
A standard source build requires glibc 2.38 for the bundled ONNX Runtime.
On older Linux distributions, `bash install.sh --native` builds with the
host toolchain and checks the staged executable before replacing the installed
binary. The native route requires a working Rust nightly toolchain and network
access for the release source and dependencies. The standard installer
provisions and verifies the two default search models, Potion and MiniLM,
requiring roughly 621 MB. Install optional models separately with
`fsfs download-models MODEL`. Offline installation requires the default pair
to be cached and verified; it never downloads missing models.
For networks that require a proxy, export the [proxy settings](#network-proxies)
before running the installer so its model-provisioning subprocess inherits them.

When upgrading a Linux full installation from 1.9.0 or earlier, use the installer
above: those executables' `fsfs update` selects the MUSL lite archive and loses
semantic support. Older Apple Silicon lite installations should use
`install.sh --lite` to retain their profile. The 1.9.1 updater preserves both
the compiled ABI and the full/lite profile for subsequent updates.

Semantic indexes written by 1.7/1.8 require an explicit rebuild with the original
configuration: `fsfs index /original/source --index-dir /existing/index`.
Indexes written by 1.9.0 can be opened directly by 1.9.1.
The 1.10.0 release changes the embedder adapter version and therefore
requires that explicit rebuild for 1.9.x semantic indexes too. Keep the original
documents and configuration available; opening an old generation with the new
producer is refused. Model artifact checksums and native producer fingerprints
are unchanged, but the fast Potion tier has a new adapter fingerprint.

### Choose the right build

Checked December 15, 2026. Run `fsfs version` and `fsfs doctor`. Full and
lite builds can print the same version. Check the installed loaders and the
source revision before relying on an example.

| What you need | Where to get it |
|---|---|
| Search files with both semantic tiers | [fsfs 1.13.1](https://github.com/Dicklesworthstone/frankensearch/releases/tag/v1.13.1) at `8bb81d0c`. Full archives cover Linux x86-64 GNU and Apple Silicon. Install both models. |
| Keyword search only | The same release with `--lite` covers Linux x86-64 and ARM64 MUSL, macOS Intel and Apple Silicon. Lite has no vector tiers. |
| Rust hybrid search | [frankensearch 0.8.0](https://crates.io/crates/frankensearch/0.8.0) with `hybrid`. The [CLI package](https://crates.io/crates/frankensearch-fsfs/1.13.0) is still 1.13.0. Both packages come from `d1b9da15`. |
| Native change feeds, revocable visibility, or completing partial quality during source repair | Use the [pinned checkout](#pinned-source-checkout) below. The published 0.8.0 library lacks `native-runtime`. Visibility scopes and combined repair arrived after the 1.13.1 tag. |

There is no Windows archive in 1.13.1. When the Windows x86-64 full archive
ships, it will require the
[Microsoft Visual C++ v14 x64 Redistributable](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist).
Install the current supported x64 package if the required `MSVCP140` or
`VCRUNTIME140` DLLs are missing. Keep the archive's `DirectML.dll` beside
`fsfs.exe`; that runtime and its license are included in the archive.

### Companion skill

The [frankensearch-integration-for-rust-projects skill](https://jeffreys-skills.md/skills/frankensearch-integration-for-rust-projects?utm_source=github&utm_campaign=frankensearch) on Jeffrey's Skills.md teaches Claude Code, Codex and other coding
agents to add frankensearch hybrid search to a Rust project or repair an existing integration.
It needs a paid subscription; frankensearch works without it.

## Cargo Install (Developer Path)

### Pinned source checkout

Start in a fresh directory. Cargo resolves the unpublished optimizer's sibling
`fast_cmaes` dependency when loading the workspace. The published library
doesn't require either checkout.

```bash
git clone https://github.com/Dicklesworthstone/fast_cmaes.git
git -C fast_cmaes switch --detach 18b3910246862468893ca1d0cd345a379e4f7082
git clone https://github.com/Dicklesworthstone/frankensearch.git
cd frankensearch
git switch --detach 3dc7e02931bdd6681166e68c07b5da0b061be872
cargo metadata --locked --format-version 1 --no-deps
```

For a Rust app next to those checkouts, the library path is
`../frankensearch/frankensearch`. For the CLI, run these commands from the
repository root with its pinned nightly (`rust-toolchain.toml`). This keeps the
source binary separate from an installed release and selects it for the
current shell. The default build includes Model2Vec and FastEmbed loaders.
Install the model files separately after building.

```bash
cargo install --locked --path crates/frankensearch-fsfs --root "$PWD/target/source-install"
export PATH="$PWD/target/source-install/bin:$PATH"
fsfs download-models potion-multilingual-128m
fsfs download-models all-minilm-l6-v2
fsfs download-models potion-multilingual-128m --verify
fsfs download-models all-minilm-l6-v2 --verify
fsfs version
fsfs status --format json
fsfs doctor --format json
```

For an uninstalled development binary, use
`cargo build --locked -p frankensearch-fsfs --bin fsfs` with the repository's
pinned toolchain, then run `target/debug/fsfs` with the same model setup.
If you copy a model cache, set `FRANKENSEARCH_MODEL_DIR` to the copy and
repeat both `--verify` commands there with `--offline`. These commands
hash the copied files and record their current identities. A copied
`.verified` receipt still describes the original files.
The Linux DSR quality lane builds in a clean checkout, installs with
`cargo install --locked --debug --path crates/frankensearch-fsfs --root <private-root>`,
and verifies that the installed executable matches the Cargo build byte for byte.
It uses fresh HOME/XDG directories and checks repeat indexing, both vector
generations, ranked hybrid and vector-only search, and actual Initial/Refined
result records. Its executable quick-start
driver retains each run's artifacts and exercises model, result, authority,
timeout, child/listener and provenance failures. It needs Python 3.11+ and
`strace` for the warm-query network check.

Replay it with `scripts/check_fsfs_executable_quickstart.sh --negative-probes --require-source`.
`--binary /absolute/path/to/fsfs` checks a supplied executable as a smoke test;
its SHA-256 is recorded, while its source revision remains explicitly unknown.
The checker checkout revision cannot establish where that binary was built.

In semantic builds, bare `fsfs download-models` installs the configured fast
and quality models, plus the cross-encoder when `search.rerank` is enabled.
Fast-only or deferred-quality policies omit the disabled quality and reranker
stages. Bare `fsfs download-models --verify` checks this same selected set.
Use the same configuration and environment as indexing and search, including
`--config` when needed. `--list` still shows the full catalog, and an explicit
model argument selects that model independently of these defaults. The model-free
lite build retains catalog acquisition for preparing caches for a semantic build.

Downloads use revision-pinned manifests and verify every file before
atomic promotion. Explicit `--verify` is fail-closed: a missing or corrupt
registered cache returns a typed nonzero error rather than a successful payload.
`fsfs status` reports manifest states (`missing`, `incomplete`, `mismatch`, or
`verified`). Use `fsfs download-models MODEL --verify-loader --offline` with an
exact registered embedding model ID to verify its bytes and open it with this
executable. A successful probe reports `loadable`. To also check the configured
models against the index generation, use `fsfs doctor`. For a standalone quality
generation, `fsfs doctor --quality-only` checks its configured model, vectors,
and durability sidecar. Use `fsfs doctor --fast-only` for the fast tier.
Both commands exit nonzero when the requested tier cannot serve semantic results.
A hard doctor verdict exits nonzero with
one stable `subsystem_error` report with the failing checks in its context. If the cache is absent or offline mode
forbids acquisition, indexing fails with an actionable typed error; it never
substitutes hash control embeddings for semantic results. Building with
`--no-default-features` alone produces the model-free lite binary. Add
`--features semantic-native` for the native semantic profile described below.

With a source build, run `fsfs status --footprint --index-dir STORE --format json`
to see the selected complete generation's vector, lexical, metadata and auxiliary
file sizes alongside the shared model cache. The [footprint advisor](docs/fsfs-index-footprint-advisor-contract.md)
requires an existing cache directory, which can be empty. It leaves the index
and cache unchanged. Its total excludes older generations.

### Native quality embeddings in fsfs

The default fsfs build can use pure-Rust F32 MiniLM for its quality tier:

```bash
fsfs download-models all-MiniLM-L6-v2-native
```

Set `quality_model = "all-MiniLM-L6-v2-native"` in the `[indexing]` section of
your fsfs configuration, then rebuild the index with that configuration.
Indexing, search, append and watch use the selected native producer;
`fsfs status` verifies its artifacts and `fsfs doctor` loads the native model.
The CLI supplies and drains its existing blocking pool. Library users of
`FsfsRuntime` attach their pool with `with_native_blocking_pool`.

Use an optimized (`--release`) executable for native inference. Cold model
loading can exceed the default 500 ms quality deadline even in a release build,
depending on the host, and return Initial results with a refinement-timeout
explanation.
In a daemon or TUI, successful initialization is retained even if that first
query times out, so later queries can reuse the loaded model. Each query still
has its own deadline and must match the index's producer identity.

Native and ONNX models have separate installation directories and producer
identities. Changing this setting requires re-embedding the corpus. A missing
or invalid native quality model leaves a new index fast-only; an existing
native quality generation rejects incompatible models and preserves Initial
results when refinement fails. The standard build's default quality model remains ONNX.

Install the ONNX-free build with `bash install.sh --native`. The installer
provisions Potion and native English F32 MiniLM and opens both loaders before
publishing the executable. For v1.13.0 and v1.13.1, the installer uses Python 3 to read
the staged binary's `doctor` report. To build manually from a checkout, run:

```bash
cargo build --release -p frankensearch-fsfs --locked --no-default-features --features semantic-native
target/release/fsfs download-models
target/release/fsfs doctor
target/release/fsfs index ./documents
target/release/fsfs search "your query"
```

This profile includes Model2Vec, native quality inference and native reranking,
without the `fastembed` or `ort` dependency. It defaults to English native F32
MiniLM; bare `download-models` provisions the configured fast and quality models.
It also provisions the optional reranker when `search.rerank` is enabled; use
`fsfs download-models ms-marco-minilm-l-6-v2` to install it explicitly.
Existing ONNX quality generations need re-embedding with the native producer.
Enabling both `semantic-native` and `semantic-loaders` keeps the standard ONNX
default. Native-only builds update from source; `fsfs update` refuses to replace
them with a standard/lite release archive or an unclassified rollback backup.
`fsfs update --check` and rollback listing remain available. The profile cannot
initialize ONNX models; existing valid cached answers or an explicitly selected
daemon can still serve results from their attested producer.

### Opt-in multilingual native embeddings

The pure-Rust `native` feature also supports the 384-dimensional
`paraphrase-multilingual-MiniLM-L12-v2` model for CJK and mixed-language
corpora. Acquisition and activation are both explicit; it is not part of the
default download set and is never selected merely because it is installed:

```bash
fsfs download-models paraphrase-multilingual-minilm-l12-v2
fsfs download-models paraphrase-multilingual-minilm-l12-v2 --verify
```

For fsfs, select it in your configuration and build a fresh index:

```toml
[indexing]
quality_model = "paraphrase-multilingual-minilm-l12-v2"
```

The default fsfs build uses the native multilingual loader for indexing, search,
append, watch and doctor with this selection. Use an optimized executable and
daemon-backed search: cold initialization can exceed the 500 ms quality budget,
while the daemon retains the completed model for subsequent queries.

Library callers compiled with `--features native` load the verified model
directory with `NativeEmbedder::load_multilingual(...)` (or the corresponding
`NativeEmbeddingModel` variant). This producer has a distinct frozen identity
from `all-MiniLM-L6-v2`, despite sharing its 384-value output dimension. An
existing semantic index therefore cannot be reused or mixed: switch the model,
re-embed the complete corpus, and atomically publish that backfilled generation
before serving queries from it. Identity checks fail closed if vectors from the
two spaces are combined.

### Opt-in smaller fast models

The fast tier defaults to `potion-multilingual-128M` (256 dimensions, 512 MB of
weights, a 500k-piece tokenizer). Three Model2Vec models are registered as
smaller, explicitly selected alternatives: `blink-multilingual-64M`
(multilingual, 100+ languages, 256 dimensions, 256 MB of weights, 250k-piece
WordPiece tokenizer), plus two English-only models: `potion-base-8M`
(256 dimensions, 30 MB) and `potion-base-32M` (512 dimensions, 129 MB). Like
the opt-in quality models, they are never downloaded or selected implicitly:

```bash
fsfs download-models blink-multilingual-64m
fsfs download-models blink-multilingual-64m --verify
# or English-only smaller models:
fsfs download-models potion-base-8m
fsfs download-models potion-base-8m --verify
```

```toml
[indexing]
fast_model = "blink-multilingual-64M" # or "potion-base-8M" / "potion-base-32M"
```

Then rebuild the index with that configuration. Each model is a distinct
vector space with its own producer identity: an index built with one is refused
by another, and an unrecognized `fast_model` is a configuration error rather
than a fallback. All three opt-in WordPiece models apply the reference
`model2vec` rule of dropping the WordPiece `[UNK]` token before pooling.

Cold `fsfs search --no-daemon` on a 56-file corpus, release build, both tiers
delivering REFINED, models installed with verification receipts (as
`fsfs download-models` leaves them), median of seven interleaved runs with
distinct queries (2026-09-23, Threadripper PRO 5975WX):

| Fast model | Cold search | Peak RSS |
|---|---|---|
| potion-multilingual-128M | 0.75 s | 0.83 GB |
| potion-base-32M | 0.47 s | 0.42 GB |
| potion-base-8M | 0.41 s | 0.31 GB |

These are English models. On three English BEIR sets they rank as well as the
multilingual default once results are refined, and as well or better before
that: nDCG@10, INITIAL / REFINED, one release build and otherwise identical
configuration, paired over each set's test queries (2026-09-24):

| Fast model | SciFact | NFCorpus | ArguAna |
|---|---|---|---|
| potion-multilingual-128M | 0.590 / 0.679 | 0.291 / 0.331 | 0.336 / 0.357 |
| potion-base-32M | 0.655 / 0.678 | 0.307 / 0.332 | 0.342 / 0.358 |
| potion-base-8M | 0.604 / 0.672 | 0.306 / 0.333 | 0.340 / 0.358 |

No REFINED difference from the default is significant (95% paired bootstrap;
the largest is 8M's -0.007 on SciFact). In INITIAL, 32M is ahead on SciFact
(+0.066) and both are ahead on NFCorpus (about +0.015). Non-English text was
not tested, and it is what the multilingual default is for. The comparison
is `docs/quality_harness/fsfs_beir_product_eval.py compare`.

Library callers select one with
`Model2VecEmbedder::load_registered(dir, &RegisteredModel2Vec::blink_multilingual_64m()?)`
(or `RegisteredModel2Vec::potion_base_8m()?` / `potion_base_32m()?`).

To build the full binary profile with Potion and MiniLM embedded, provision the
revision-pinned inputs and select the feature explicitly:

```bash
scripts/rch-ensure-deps.sh --models-only
scripts/rch-ensure-deps.sh --models-only --check
cargo +nightly install --path crates/frankensearch-fsfs \
  --no-default-features --features embedded-models
```

Provisioning validates every artifact's byte length and SHA-256. Cargo's build
script performs no network access. The embedded profile changes distribution,
not retrieval semantics: it uses the same loaders and registered model
identities as the default source build.

## Quick Start

The standard installer provisions the two semantic search tiers, using roughly
621 MB of pinned model artifacts. Other registered models are optional.
First setup time depends on network speed. Later starts reuse the
verification receipt while the exact manifest and file states remain unchanged.

```bash
# 1) Install
curl -fsSL https://raw.githubusercontent.com/Dicklesworthstone/frankensearch/main/install.sh | bash -s -- --easy-mode

# 2) Acquire and independently verify both registered semantic tiers
fsfs download-models potion-multilingual-128m
fsfs download-models all-minilm-l6-v2
fsfs download-models potion-multilingual-128m --verify
fsfs download-models all-minilm-l6-v2 --verify

# 3) Index a directory
fsfs index ./my-project

# 4) Search
fsfs search "how does retry backoff work" --limit 5
```

With a checkout build, run `fsfs index ./my-project --privacy-preflight --format json`
to review the scope before writing an index. This works without models. It reports
counts by decision and reason without printing paths or text. Review skipped and
deferred files and set exclusions before indexing. The [privacy scan](docs/fsfs-corpus-privacy-preflight.md)
is advisory and does not change what a later indexing command will read.

Plain `fsfs index <path>` is a one-shot operation: it seals the generation and
exits. Use `fsfs watch <path>` or `fsfs index <path> --watch` only when you
explicitly want a long-running incremental watcher. A new index uses the
complete-generation layout (see "Complete generations" below), which serves
searches while it is watched: a watched change is searchable from another
process within seconds, and retention keeps the active generation and one
predecessor, which share their unchanged keyword segments (a 19,480-file
store held 186 MB after 8 watched edits, about one fresh build). On that tree a
one-line edit is published in about 1.8–2.0 s (median per round, lite release
build), against about 0.7 s for the legacy watcher to commit it. On Linux and
macOS, running `fsfs index`, `fsfs watch`, or `fsfs index --watch` against a completed legacy
index (`index_sentinel.json` with `generation_complete = true`) automatically
promotes it into a complete-generation store while searches keep serving from
the legacy predecessor until `FSFS-CURRENT` publishes the first generation. An
index that remains on the legacy layout (an incomplete/interrupted legacy root,
an unsupported platform, a store inside a non-hidden directory of the indexed
tree, or `FSFS_COMPLETE_GENERATIONS=0`) has
a known limit (bd-z2nfa): its watcher holds the vector files' exclusive writer
lock for its whole life, so `fsfs search` from another process (and the query
daemon) is refused with "another fsfs process is writing this index's vector
files" until the watcher stops. On Linux and macOS,
`FSFS_COMPLETE_GENERATIONS=1` forces conversion when the source and store
satisfy the complete-generation path rules below.

Example output:

```text
PHASE REFINED: 5 hit(s) for "how does retry backoff work"
vector generation: potion-multilingual-128M  class=semantic
  1. src/retry.rs:14  score=0.033  [both]
     Recover transient network failures with exponential backoff, bounded retries…
  2. docs/failures.md  score=0.016  [semantic]
     …
5 results in 21ms
```

`fsfs index` writes two vector generations from the same documents:
`vector/index.fsvi` (the fast tier, potion) and `vector/quality.fsvi` (the
quality tier, all-MiniLM-L6-v2, its own embedding space). A search first
fuses the fast tier with Quill BM25 and emits `INITIAL`, then re-ranks the
head against the quality tier and emits `REFINED`; with `--stream` both
phases arrive as separate frames (`query.stream.initial_ready`, then
`query.stream.refined_ready`). If the quality model is not installed when
you index, the generation is built fast-only, `fsfs doctor` reports
`semantic.quality_generation` as a warning with the recorded reason, and
searches stop at `INITIAL` until you re-index with the model present.
`fsfs status` shows both generations (`vector_generation_id`,
`quality_generation_id`). Deletes, `append-batch`, `compact`, and watch mode
keep the two tiers in step. Both generations carry RaptorQ repair sidecars
(`index.fsvi.fec`, `quality.fsvi.fec`): `fsfs doctor`
verifies them as `durability.vector_sidecars`, `fsfs compact` restores a
generation whose bytes drifted before merging, and an in-place delete drops
the sidecar until the next compaction re-protects the file. Keyword segments
carry no sidecars, since they rebuild from your files in seconds: every
keyword writer verifies its segments when it opens, quarantines one that
fails (`*.fslx.quarantine`), and reindexes the documents it held. The first search in a shell pays the model load
(about 3 s for potion, plus the MiniLM session for the quality stage); the
query daemon that `fsfs search` starts by default keeps later searches to tens
of milliseconds and exits on its own after ten idle minutes; `fsfs daemon --stop`
stops it sooner, and the next search starts a fresh one. Use
`fsfs daemon --stop --index-dir STORE --daemon-socket PATH` to stop a single
named query daemon on either a complete or a legacy store.

`--stream` also uses that warm daemon: Initial can arrive while quality
refinement is still running, followed by Refined or RefinementFailed and one terminal
event. JSONL and TOON announce complete cached replays with `daemon_cache_hit`.
Use `--no-daemon` for direct execution. Omit `--daemon-socket` in that mode.
If a named daemon socket cannot answer, the search returns an error. With the
default socket, an unavailable daemon can fall back to direct retrieval before
any results arrive.
A daemon policy or producer mismatch is
an error requiring a daemon restart or explicit direct execution; a request
that has delivered Initial is never silently retried.

Warm daemon requests share immutable reader allocations and admitted model
services. Generation and producer admission are serialized briefly; retrieval
and socket delivery proceed concurrently. When multiple requests are active,
the daemon uses a 2 ms collection window for each native embedding batch.
Solo daemon queries and one-shot searches have no batching timer delay.
A disconnected request stops its own delivery while an executing
native batch retains its bounded worker capacity until completion.

The complete-generation daemon drives at most eight searches within a total
of nine admitted connections, including queued and partially framed requests.
Each response is bounded to 4 MiB. The legacy flat-index socket transport admits
at most 16 clients, bounds each phase frame to 4 MiB and each response to
8 MiB plus 64 KiB, and reports capacity failures explicitly. Slow readers do
not hold shared search state while writes drain. Its queued and currently
written response bytes are bounded by 16 × (8 MiB + 64 KiB).

The shared query cache retains at most eight entries of at most 4 MiB of
encoded phases each; concurrent requests also retain their own working
payloads. Model/index memory and active query candidate sets depend on the
corpus, requested limits and concurrency. These transport budgets are not a
process memory cap.

## What It Does

`frankensearch` combines lexical and semantic retrieval with progressive delivery:
- lexical BM25 for exact keyword precision (native Quill engine via the `quill` feature; Tantivy retained behind `lexical-tantivy` as the conformance oracle/migration lane)
- fast semantic tier for immediate relevant hits
- quality semantic tier for reranked refinement
- reciprocal rank fusion (RRF) to combine sources robustly

Result: responsive first answers plus better final ranking without blocking the UI.

## Core Features

- Release binaries ship the Model2Vec/FastEmbed loaders; the installer downloads and verifies the two default models (`potion-multilingual-128M` + `all-MiniLM-L6-v2`) on first run. The `embedded-models` build profile additionally embeds those bytes for a zero-download first run; it is a source-build option, and every published full asset uses the loader + verified-download path
- Progressive search phases (`Initial`, `Refined`, `RefinementFailed`; library searchers with a reranker also emit `Reranked`)
- Agent-friendly streaming (`--stream`) with machine-readable output
- Result explanation surfaces (`fsfs explain <rank|R-id|path>` against the last search)
- Multiple output formats: `table`, `json`, `jsonl`, `toon`, `csv`
- Watch/incremental indexing mode for local corpus updates
- Portable SIMD vector search + quantized FSVI storage
- Opt-in cross-encoder reranking of the refined head (`fsfs search --rerank`, `search.rerank`); ANN path via feature flags

## CLI At A Glance

`fsfs index <dir> --format json` emits one completion envelope after durable
publication; `--format jsonl` emits it as one line. The payload includes actual
file counts, vector model identities, and `generation_complete`. If embedding
retries are exhausted, `semantic_deferred_files` and a warning explain why the
published artifacts still need indexing resumed before semantic search.

Completed ordinary index runs retain evidence for reusing their work on later
runs. Reuse normally requires matching executable, configuration, producer identities
and artifact bytes. On Linux, `fsfs index <dir> --upgrade-reuse compatible-contract`
permits a different executable when its versioned indexing contract also matches.
On macOS and other platforms, a watcher can reuse work within its own process.
Restarting it rebuilds the index, even with this option enabled.
The same opt-in is available as `[indexing] upgrade_reuse = "compatible_contract"`
or `FRANKENSEARCH_INDEXING_UPGRADE_REUSE=compatible_contract`; disable it with
`--upgrade-reuse same-executable`. Source, producer, topology and artifact checks
still apply, and old receipts without the contract cannot use this path.
The first index run after upgrading from indexing contract v4 or earlier
rebuilds the index. Contract v5 also checks the fast semantic window overlap
and the file classifier's default policies. A change to either can alter
which text is indexed even when the files and models are identical.
Reuse skips document embedding for verified unchanged rows. With
`compatible-contract`, converting a completed legacy index or rebuilding a
selected complete generation can also skip startup health probes when the
current producers, source files, and both vector tiers agree in full. Models
are still verified and loaded. An absent optional quality model allows
fast-only indexing. If the run requests an installed quality model and that
model fails verification or loading, the upgrade stops and preserves the
previous selection. Restore the verified model before retrying.
On complete-generation stores, `compact` and `delete` preserve admitted reuse
evidence for surviving documents without running embedding inference. A later
index reuses those documents and embeds changed or restored source rows.
The indexing contract also preserves exact JSON numbers and native source
paths, including literal backslashes in Unix filenames.
The switch to exact JSON numbers also invalidated older query caches and
daemons so forwarded results preserve score bits and explanations.
A file whose device, inode, length and modification and
change times still match the stamp recorded when it was read is reused without
being opened (a stamp is recorded only once its change time is older than the
filesystem's timestamp tick, as git does); a file whose stamp moved is reused
if its content hash still matches. A reused file keeps its keyword rows and
vectors, and the payload counts such files as `unchanged_files`, so a rerun
over an unchanged tree opens no source file. Changed and newly discovered
files are read and indexed again; removed files leave the index. `fsfs index
--force` (also `--full`) rebuilds all discovered files and clears stale
lexical rows.
Existing indexes acquire this evidence on their next successful build.

An index is bound to its recorded source directory: document IDs are relative
to that root. Indexing a different directory (including a subdirectory) into the
same `--index-dir` is refused before changing the corpus. Reindex the original
root to update it, use another index directory for a separate corpus, or pass
`--full`/`--force` to explicitly replace the corpus and re-root its document IDs.
This applies to legacy indexes, complete generations, and legacy upgrades.

Each search hit carries its `path`, a plain-text `snippet` of the best-matching
fragment, and `line`: the 1-based line of the file where the snippet's first
query word sits (the table prints `path:line`). `line` is absent for hits
without a snippet and when the file on disk no longer holds the fragment.

Source code in mainstream languages (Rust, Python, TypeScript/JavaScript, Go,
Java, Kotlin, Swift, C/C++, C#, Ruby, PHP, Scala, Elixir, Haskell, Lua, Vue,
Svelte and others) and prose or configuration files (Markdown, MDX, reStructuredText,
AsciiDoc, Org, TeX, TOML, YAML, JSON) get keyword and semantic search. Other
text files get keyword search only, as do files larger than
`discovery.max_file_size_mb` (10 MB by default). Log, lock, temporary and
backup files, and files between two and four times that size limit, are
counted in the index but cannot be found yet; larger and binary files are
skipped.

```bash
# Basic search
fsfs search "structured concurrency" --limit 10

# Stream for agents/pipelines
fsfs search "query" --stream --format jsonl

# TOON mode
fsfs search "query" --stream --format toon

# Narrow results: lang:/type: take a language name or an extension,
# ext: one literal extension, path: (or a bare word) a path fragment.
# Extension clauses widen each other; every path clause must match.
fsfs search "retry backoff" --filter "lang:rust path:src"
fsfs search "retry backoff" --filter "ext:rs ext:md"

# Explain one result of the last search: by rank, R0-style id, or path
fsfs explain 1

# Re-score the refined head with the cross-encoder (one-time model install)
fsfs download-models ms-marco-minilm-l-6-v2
fsfs search "query" --rerank --format json

# Keep index fresh
fsfs index ~/projects --watch

# Health checks
fsfs doctor
```

Reranking selects one bounded, query-relevant passage from each candidate's
indexed text. A match deep inside a long file can therefore contribute its
surrounding context to the cross-encoder. When Quill holds the document body,
this also preserves the indexed version after a source edit or deletion and
uses extracted PDF text. Vector-only indexes use a bounded source-text read.

Enabling reranking can widen the candidate pool before the cross-encoder
runs. If it times out, the fused order from that wider pool can differ
from a search with reranking disabled. Check the returned rerank status
before attributing an order change to the cross-encoder.

In a source build, the results table names the model and the number of
candidates it scored. This can exceed the page size. On a scored hit,
`rerank` is the model score, `fused` is the earlier retrieval score and
`[was #5]` means the hit was fifth before reranking. Unscored hits keep
their fused score. In full JSON, match `data.rerank.scores` to the
returned hits by rank and path. The hits' own `score` fields keep their
original meaning.

If a search reports `query.stage.rerank.timeout`, the source checkout lets
you retry with a longer deadline for that invocation.

```bash
fsfs search "retry backoff" --rerank --rerank-timeout-ms 10000 --format json
```

`--rerank-timeout-ms` accepts 50 through 120000 milliseconds on `search`
and `serve`. It overrides the environment and config file for this process.
The deadline applies only to reranking and defaults to 300 ms. Set
`--rerank` or `search.rerank` separately to enable the stage. With the
1.13.1 binary, use `FRANKENSEARCH_RERANK_TIMEOUT_MS=10000` before the
search command.

Check relevance on your own queries before increasing the deadline.
In [two evaluations](#quality-and-evaluation-discipline), enabling
reranking improved NFCorpus results and hurt code search.

### Fast semantic windows (on by default)

The fast tier embeds up to 128 overlapping windows of each file, not just its
opening. Set `indexing.fast_window_max_per_file` in the project's
`.frankensearch/config.toml` or in the user configuration. A cap of `1`
restores prefix-only embedding.

```toml
[indexing]
fast_window_max_per_file = 1
```

The accepted range is `1..=128`. An index keeps the policy it was built with
until the next `fsfs index`, which rebuilds it under the configured one.
Windows are bounded 2,000-character passages of the full lexical text,
including code blocks. Adjacent windows overlap by 200 characters. The cap retains a final
window at the end of a long file, but capped files can still have gaps in
semantic coverage. More windows increase fast-tier embedding work and index
size. The quality tier keeps one bounded prefix per source file; for a
windowed source its blend weight shrinks with the share of the file that
prefix covers.

On [253 judged code queries](docs/quality_harness/README.md#code-search-on-fsfs-1131),
the Linux `fsfs` 1.13.1 binary returned both phases for every query with
either cap. Both indexes covered the same 581 Rust files at `be75d713`.

| Search | Initial nDCG@10 | Refined nDCG@10 | Final Recall@100 |
|---|---:|---:|---:|
| Keyword only | 0.5943 | — | 0.8943 |
| Hybrid, prefix only | 0.3093 | 0.3410 | 0.9173 |
| Hybrid, up to 128 windows | 0.5931 | 0.5987 | 0.9347 |

Windows improved Refined nDCG@10 by 0.2577 over prefix-only search.
The much smaller difference from keyword search (+0.0044) varied with
the queries. Of the 253 queries, 229 were connected through shared relevant
files. On the remaining 24, keyword search led by 0.1906. Test on your
own workload before choosing a search mode.

The index completion JSON includes `fast_window_coverage`: completed source
and window counts, covered and total canonical characters, and the number of
capped files. Overlap is counted once. Use these figures to choose a cap for
your corpus; a completed publication does not imply every character was
embedded when a file exceeded its window budget.

Search uses the best-scoring fast window for each source before fusion and
applies path filters to source IDs. A long file cannot consume the entire
result budget with duplicate window hits. Semantic-only hits receive context
from the winning indexed passage; keyword-ranked hits keep their lexical
fragment. Queries use the window layout saved with the index, so the indexing
setting is not required merely to search it.

Reindexing verifies every window before reusing a source's embeddings and
retires obsolete rows when a file shrinks or disappears. `fsfs watch` keeps
the windows of a changed file current the same way, and a deleted file loses
all of its rows. Complete-generation stores support windowed append and
deletion through successor publication.

Within watched roots, changes to `.ignore`, `.gitignore`, `.git/info/exclude`,
or repository boundaries trigger a fresh membership scan. Newly excluded
documents leave the index, and newly included files are discovered without
modifying their contents or restarting the watcher. A policy change during a
scan invalidates that scan. Failed reconciliation remains pending for retry,
and an incomplete policy scan authorizes no deletions.

### Query syntax

The word-matching (BM25) tier matches query words exactly, ignoring case,
without stemming: `quantize` does not match `quantized`. A file needs only
some of the words; more and rarer matches rank higher, and matches in the
file name are boosted 2x over the body. The vector tiers read the
query as plain text, which is how related wording still surfaces. An
exclusion (`-fusion`, `-"rank fusion"` or `NOT "rank fusion"`) applies to
every tier: the vector tiers read the query without it and skip each file
the BM25 tier matches for it. The BM25 tier also understands:

| Query | Meaning |
|---|---|
| `"rank fusion"` | the words adjacent and in order; `"rank fusion"~2` allows two positions of slack |
| `title:rrf`, `content:rrf` | match in the file name only, or in the body only |
| `+rrf -fusion` | `rrf` required in the word match; files containing `fusion` excluded from all results |
| `quantize AND f16`, `rrf OR fusion` | both words required, or either |
| `rrf^3 fusion` | count `rrf` three times as much |

Exclusions can stand alone: `fsfs search -- '-fusion'` searches the indexed
documents that survive the exclusions, with the usual filters and result
limits. This uses lexical retrieval and skips embedding, reranking, and query
expansion, so it also works without downloaded models. `--quality-only`
requires positive query text and rejects exclusion-only queries.

`*` is not a wildcard: `quantiz*` searches for the word `quantiz`. To see how
each word scored for a hit, run `fsfs explain <rank>` after the search.

### Complete generations (the default for new indexes)

The complete-generation store publishes lexical data, vector tiers, and the
catalog as one retained bundle, so readers in other processes, including a
search while `fsfs watch` runs, always see one whole generation. On Linux and
macOS a build into a directory with no index creates this store, and later
commands recognize it automatically. Native macOS watch and daemon tests
exercise this default; cross-platform binary release qualification remains a
separate gate. The store may sit inside the tree it indexes only beneath a
hidden directory, like the default in-project `.frankensearch` that `fsfs index .`
uses; a build into
any other directory inside the indexed tree keeps building a legacy index, and
the store may never contain that tree. On either supported platform, a directory
that already holds a completed legacy index (`index_sentinel.json` with
`generation_complete = true`)
is automatically migrated into this store on its next `fsfs index`, `fsfs watch`,
or `fsfs index --watch` while readers keep using the legacy predecessor until
`FSFS-CURRENT` publishes the first generation; an incomplete/interrupted legacy
root stays on the legacy recovery path unless `FSFS_COMPLETE_GENERATIONS=1`
forces conversion, and `FSFS_COMPLETE_GENERATIONS=0` keeps building legacy
indexes. When Linux can authenticate the legacy index's completion evidence
from the same fsfs build and configuration, conversion copies its keyword
segments (shared by hard link) and vector files into the first generation and carries every
unchanged file instead of recomputing it; otherwise, as on the first build after
an upgrade, it rebuilds. macOS rebuilds during conversion because retained
executable proofs are Linux-only. Once `FSFS-CURRENT` is published, the old
`vector/`,
`lexical/` and `index_sentinel.json` stay behind, unread:

```bash
fsfs index ~/projects --index-dir ./search-store
fsfs search "structured concurrency" --index-dir ./search-store --no-daemon
fsfs search "structured concurrency" --explain --index-dir ./search-store --format json
fsfs tui --index-dir ./search-store
fsfs explain 1 --index-dir ./search-store
fsfs append-batch --file updates.jsonl --index-dir ./search-store
fsfs delete src/obsolete.rs --index-dir ./search-store
fsfs compact --index-dir ./search-store
fsfs flush --index-dir ./search-store --format json
fsfs search "ownership rules" --expand --index-dir ./search-store --format json
```

For a relative configured index directory, commands also find the nearest
existing store in a parent directory when run from a project subdirectory.
Corrupt selections and interrupted first publications produce errors at that
store instead of redirecting the command to a different legacy index.

`delete` accepts document IDs and absolute paths beneath the source root
recorded by the index. Absolute paths are resolved without reading source
files, so deletion still works after a source is moved or removed. Opaque IDs
added by `append-batch` keep their exact spelling, including absolute-looking
IDs outside that source root. If a selector matches both an opaque ID and
different root-relative documents, the entire request is rejected before any
document is deleted; use an unambiguous ID or prefix. An unmatched absolute
path outside the source root, or containing `..`, is also rejected.
With `--prefix`, keep the trailing slash to select a directory:
`fsfs delete ~/projects/src/ --prefix --index-dir ./search-store` selects `src/`
but preserves `src-old/`. Relative IDs keep their exact spelling, and a valid
request matching no documents still succeeds with `deleted: 0`.

Current source builds can finish a pressure-deferred quality tier. Clear forced
deferral and fast-only policy, enable a pressure profile that permits quality,
and make the original registered quality model available, then run:

```bash
fsfs index --complete-quality --index-dir ./search-store
```

Completion uses the generation's exact retained embedding inputs, even after
source files are moved, preserves its fast vectors, and publishes a complete
successor. A generation missing those exact inputs requires a full source reindex.
For a generation retaining all pending quality inputs, `append-batch` also keeps
the latest replacement and added bodies for this completion. Clearing forced
deferral leaves that work pending until `--complete-quality` succeeds; deleted
documents are excluded. The original quality producer must still match.
Deleting the last pending document clears current work. Later appends can still
queue their inputs for the original quality producer and explicit completion.
Stores first indexed from an empty corpus under forced deferral preserve that
producer choice too, so their later appends can complete quality normally.

Native fixed-authority generations can complete absent or partial quality
coverage through the same command, using their current trusted receipt:

```bash
fsfs index --complete-quality \
  --authority-receipt ./current.json \
  --authority-work-dir ./quality-completion-work \
  --authority-output-receipt ./completed.json \
  --no-fast-only --format json
```

The work directory and output receipt must be new destinations outside the
sealed root. Completion uses authenticated retained source, preserves all fast
vectors and existing quality vectors, and computes only missing quality rows.
It preserves the source checkpoint, lexical image and retrieval policies, then
publishes a complete successor against the exact original authority. Install
the matching models separately; this operation never downloads models. Quality
must be enabled by the configured pressure policy. An already complete or
quality-only generation is refused before model loading.

Keep the returned receipt for subsequent native reads or mutations. If another
publisher wins, completion does not rebase automatically. Its saved publication
receipt supports explicit recovery; a failed output stream after a successful
commit reports that publication separately from the delivery error. Existing
readers retain their original generation throughout completion.

For bounded backfill, add `--max-new-quality-documents N` with a value from
1 to 100000. Each run embeds at most that many previously uncovered documents
and publishes its progress durably. Existing quality rows are retained, so a
later run does not repeat their inference:

```bash
fsfs index --complete-quality --max-new-quality-documents 1000 \
  --authority-receipt ./current.json \
  --authority-work-dir ./quality-batch-1-work \
  --authority-output-receipt ./quality-batch-1.json \
  --no-fast-only --format json
```

The response reports `quality_documents`, `quality_documents_added`,
`quality_documents_remaining`, and `quality_complete`. Resume with the returned
receipt as `--authority-receipt` and new work/output destinations for each batch.
The final batch publishes full quality coverage automatically. The bound limits
new inference; it does not relax retained-source or component-image budgets.
It is available only for native receipt completion, not `--index-dir` completion.

While the returned generation is partial, request its available quality coverage
explicitly:

```bash
fsfs search "structured concurrency" \
  --authority-receipt ./quality-batch-1.json --authority-mode partial --format json
```

Default search on a partial generation remains fast-only. Once
`quality_complete` is true, default search uses both complete tiers.

For a native **quality-only authority**, add the missing fast tier without
recomputing quality embeddings or rereading the original files:

```bash
fsfs index --complete-fast \
  --authority-receipt ./quality-current.json \
  --authority-work-dir ./fast-completion-work \
  --authority-output-receipt ./full-current.json \
  --no-fast-only --format json
fsfs search "structured concurrency" \
  --authority-receipt ./full-current.json --format json
```

Install the matching quality producer and the intended fast producer separately.
The fast producer must accept the retained prepared-input contract. Completion
embeds only the fast tier, preserving all quality values (including F16 storage),
the quality retrieval policy, source checkpoint, and lexical image. The new fast
tier uses F32 exact retrieval. The result reports `fast_documents_added` and
`quality_vectors_reused`, and its receipt selects a full progressive generation.

Fast completion requires the exact current quality-only receipt, fresh disjoint
work/output paths, and a pressure profile that permits quality. It is a single
publication, with no partial-fast mode or `--max-new-quality-documents` option.
It refuses concurrent publication without rebasing; failed inference or
cancellation preserves the current authority. This native receipt operation
does not accept `--index-dir` or source/discovery flags.

To switch the models of an intact native authority, install the intended
models and set `indexing.fast_model` and `indexing.quality_model` for its
existing tiers. To preview the change, run

```bash
fsfs doctor --authority-receipt ./current.json --authority-check-models --no-fast-only --format json
```

This offline check compares every installed producer with its retained input
contract without embedding the corpus. If migration is possible, the response
includes `data.model_check.argv_template`. Replace its three path placeholders
and keep `--authority-migration-sha256` to reject a change of authority or
model between inspection and execution. Ordinary doctor skips model loading.

You can also authorize the installed models directly with the current receipt.

```bash
fsfs index --migrate-model --authority-receipt ./current.json \
  --authority-work-dir ./migration-work \
  --authority-output-receipt ./migrated.json --no-fast-only --format json
fsfs search "structured concurrency" --authority-receipt ./migrated.json --format json
```

This command uses retained documents and installed models only. It preserves
the source checkpoint, exact Quill image, per-tier precision and retrieval
policies. Only changed tiers run document inference. A partial quality tier
keeps its exact covered IDs. The result reports the rebuilt and reused vector
counts for each tier. Changing the prepared-input contract requires fresh
source indexing. If all identities already match, the command refuses the
redundant migration before staging files.

Use fresh work and output paths outside the sealed root. Migration publishes
against the original selection and refuses a competing publication. Keep the
returned receipt for subsequent searches and the original receipt for rollback.
Ordinary append and repair operations still require their original producers.

Native authorities can also recover from missing or damaged ANN artifacts
without loading models or recomputing embeddings. Select the current trusted
receipt and the retrieval policy for the new generation explicitly:

```bash
fsfs repair --authority-receipt ./damaged-current.json \
  --authority-work-dir ./repair-work \
  --authority-output-receipt ./repaired-current.json \
  --repair-retrieval exact --format json
```

By default, repair authenticates the retained controls, source, and vectors; it preserves
vector values and precision, the exact lexical image, and the existing tier
topology and partial-quality membership. It publishes a new immutable generation
with a higher authority sequence, leaving the original artifacts untouched.
The returned receipt supports ordinary searches and mutations. A stale receipt
or competing publisher is refused without rebasing.

To rebuild HNSW, use `--repair-retrieval hnsw --repair-hnsw-seed N`; graph
parameters use their defaults. A second quality tier inherits this policy and
seed unless `--repair-quality-retrieval` or `--repair-quality-hnsw-seed` overrides
them. Quality HNSW with an exact primary requires its own seed. Exact tiers
reject graph seeds, and repair refuses a graph that would reuse the old ANN
object address. Work and output paths must be fresh and disjoint from the root.

The default repair report identifies `source: "authenticated_retained_vectors"`,
`vectors_reused: true`, and `model_inference: false`. Models can be absent and
embedding inference deferred.

If vector images are also damaged, explicitly rebuild embeddings from the
authenticated retained source with the original matching installed models:

```bash
fsfs repair --repair-from-source --authority-receipt ./damaged-current.json \
  --authority-work-dir ./source-repair-work \
  --authority-output-receipt ./source-repaired-current.json \
  --repair-retrieval exact --authority-max-source-bytes 16777216 --format json
```

By default, source repair preserves the producer identities and stored precision, document
set, source checkpoint, topology, and exact partial-quality membership. It loads
only the selected tiers, never acquires models, and requires inference to be
enabled for those tiers. Source bytes, a 100,000-document limit, and a 16 MiB
content limit per document are checked before model loading and staging. Missing models,
identity drift, unauthenticated source, or partial coverage without an
independent membership proof refuse repair without changing the authority.
The report identifies `source: "authenticated_retained_source"` and
`vectors_reused: false`; `model_inference` is true for a nonempty generation.

To repair a damaged **partial-quality** generation and complete quality coverage
in the same publication, build the default CLI from the [pinned checkout](#pinned-source-checkout)
at `3dc7e029`. Check that `fsfs repair --help` lists
`--repair-from-source --complete-quality` together. The 1.13.1 release supports
source repair and separate `index --complete-quality` operations. Its source
repair preserves partial membership.

```bash
fsfs repair --repair-from-source --complete-quality --no-fast-only \
  --authority-receipt ./damaged-partial.json \
  --authority-work-dir ./complete-repair-work \
  --authority-output-receipt ./completed-current.json \
  --repair-retrieval exact --authority-max-source-bytes 16777216 --format json
```

This explicit operation rebuilds both tiers from the authenticated retained
source with their original matching installed producers and stored precision.
It can complete an older partial generation whose source metadata lacks a quality
membership witness, because the successor covers the whole document set; a
present but malformed membership declaration still refuses repair. The document
set, source checkpoint and captured publication authority remain fixed. The same
source and inference limits apply, and neither damaged vectors nor an unavailable
historical subset are used as proof of quality coverage. Completion requires a
partial selection and cannot be combined with `--max-new-quality-documents`;
that option belongs to incremental completion of healthy generations with
`index --complete-quality`. Successful repair reports `quality_completed: true`,
`topology_before: "partial_quality"`, `topology: "full_progressive"`, and the full
`quality_documents` count. Existing readers retain their original partial view.

`fsfs recover` remains the command for reconciling the exact saved publication
attempt when the outcome or delivery was interrupted.

To build a standalone quality-tier index, select a registered quality model in
the configuration and run:

```bash
fsfs index ~/projects --quality-only --no-fast-only --index-dir ./quality-store
fsfs search "structured concurrency" --quality-only --no-fast-only --index-dir ./quality-store
fsfs watch ~/projects --quality-only --no-fast-only --index-dir ./quality-store
fsfs tui --quality-only --no-fast-only --index-dir ./quality-store
```

An online `index` or `watch` command in an interactive table terminal offers
to download a missing required quality model before the build starts. The offer
shows the exact model, revision, license, size and installation path, and uses
the same verified download lifecycle as `fsfs download-models`. It does not
request a fast model. A verified direct installation or an exact bundled model
is reused. Declining, offline mode, non-interactive input or machine output
preserves the typed missing-model error and leaves the selected generation intact.

The build indexes the source into Quill and `vector/quality.fsvi`
without loading the fast model. It publishes a complete generation; later
quality-only builds can reuse compatible unchanged quality rows. Watching also
supports `index --watch --quality-only`: edits, additions, renames and deletions
publish complete successors while existing readers keep their original snapshot.
Bounded text edits embed only the changed quality documents. `append-batch`,
`delete`, and `compact` preserve the stored topology. Use `--quality-only` when
searching this store, since ordinary hybrid search requires a fast tier.

The quality-only dashboard searches the independent quality tier after its
typing debounce, including for single-word queries. It does not load the fast
model or display interim lexical results. Filters and snippets use the same
retained generation as the quality results; new queries adopt completed watch
publications. Required-model or query failures clear the previous hits and
report the error without substituting another retrieval mode.

Quality-only indexing requires a pressure profile that permits quality and a
complete-generation store on Linux or macOS. It refuses forced embedding deferral,
metadata-only or lexical-only policy, and combination with `--complete-quality`.
If configuration enables watch mode, add `--no-watch-mode` for a one-shot build.
A missing or incompatible required quality producer is an error; an unsuccessful
successor build leaves the selected generation intact. A quality-only watcher
stops on a required-producer failure instead of publishing a deferred tier.

`append-batch` accepts JSONL objects with string `id` and `text` fields, from
`--file` or standard input. `--file` requires a regular file; send streams and
named pipes through standard input. On Linux, cancellation also interrupts an
idle input pipe without waiting for its writer to close or changing inherited
descriptor flags. It inserts or replaces the supplied documents in
lexical data, every present vector tier, and an existing catalog, then publishes
one complete successor. Repeated IDs use their final body in the batch; the
reported count is the number of unique inserted or replaced IDs. Lexical search
retains the whole canonical body, including long-document suffixes and code;
both embedding tiers use the ordinary indexer's bounded canonical input.
It does not scan, create, or edit source files.
If the store has a quality tier, its matching producer must be available too.
Malformed input, incompatible embedding responses, and cancellation before
publication leave the selected generation unchanged. An empty batch publishes
nothing, and readers already holding the predecessor keep that generation.

`delete` supports exact IDs and `--prefix`; it updates lexical membership, every
present vector tier, and the catalog in a new generation. Source files remain
on disk and can be indexed again by a later rebuild. `compact` also publishes a
successor. Existing readers keep their original bundle throughout either
operation. A delete with no matches leaves the selected generation unchanged.

`search --expand` pins one generation across all variants and counts each
variant's final ranking once. For forwarded complete-generation searches,
the CLI generates the variants and the daemon owns the retained reader. Legacy
stores run expanded searches directly. Streams deliver Initial before
waiting for optional expansion. Online expansion sends query text to
Anthropic or OpenAI when the matching API key is set (see the FAQ).
Auto-started query daemons exclude both provider keys from their environment.
Under the offline policy or without a key, the original query keeps its
normal search phases.
Ordinary direct and forwarded searches save explanation context beside the
store; `explain` refuses context from a different generation or from a multi-query
fusion whose component explanations are unavailable.
`search --explain` also attaches per-hit evidence directly to the returned
ranking in table, JSON, JSONL, and TOON output, including daemon-forwarded
queries. Complete-generation streams emit explanation frames for the final
ranking before the terminal frame. The evidence uses the generation retained
by the query, so another search cannot replace its explanation context.
Reranking reads the generation's stored document text, so edits or removals in
the source tree cannot silently change the content scored for retained results.

`tui` follows published complete generations. Each new query admits the latest
selection, then keeps its lexical, fast, and quality stages and snippets on that
one generation. When the dashboard is idle, its periodic status refresh also
checks for publications and reruns the current query if the generation changed;
press `r` outside the query field to refresh immediately. A corrupt or unavailable
successor is reported as an error without displaying stale hits as fresh results.
The ANSI fallback refreshes before each submitted query. Without an interactive
terminal, the command reports the selected generation's status.

`flush` revalidates and synchronizes the selected generation, its inventory,
and its selection descriptor without changing sealed engine files. Its receipt
identifies the exact generation and reports `durability: confirmed`,
`scope: selected_generation`, `generation_changed: false`, and
`watch_queue_drained: false`. The barrier works for every selected complete
bundle, including vector-only bundles, without loading models, opening search
engines, rescanning source files, or draining queued watch changes. An active
publisher, corrupt bundle, cancellation before completion, or failed
synchronization prevents a success receipt. This also provides an explicit
durability retry after a publication whose final directory synchronization failed.

Every command that publishes a successor (`index`, `watch`, `append-batch`,
`delete`, `compact`) then reclaims older generations: it keeps the selected
generation and its immediate predecessor (the rollback target), removes
everything older plus abandoned unsealed builds, and never removes a generation
that any live reader, in any process, still holds. The receipt reports what was
kept and removed (`retention` in JSON). `FSFS_GENERATION_RETENTION=report`
reports what would be removed without removing anything, and
`FSFS_GENERATION_RETENTION=off` keeps every generation.

This is the cooperative local store. The complete FSVI v2 authority migration
remains unfinished. Commands refuse to create a nested index inside a sealed
generation.

### Recovery from a trusted receipt

The installed CLI exposes receipt-directed recovery through `fsfs recover`.
Use the generation ID and manifest SHA-256 from a trusted publication receipt;
recovery never chooses a target by scanning abandoned directories. Inspection
is read-only by default and does not download models:

```bash
fsfs recover --index-dir ./search-store \
  --generation "$GENERATION_ID" --manifest-sha256 "$MANIFEST_SHA256"
```

Use a complete store's most recent distinct predecessor without copying its
publication receipt:

```bash
fsfs search "connection pool" --previous --index-dir /work/search-store --stream --format jsonl
fsfs explain R0 --previous --index-dir /work/search-store
```

The local query pins the generation identified by the current activation
history for all phases, including source hydration. An unavailable predecessor
or damaged history fails the request. A trusted explicit receipt remains
usable independently of the active descriptor.

To validate a target now and restore it later, save a preparation outside the
store, then explicitly apply that exact preparation:

```bash
fsfs recover --index-dir ./search-store \
  --generation "$GENERATION_ID" --manifest-sha256 "$MANIFEST_SHA256" \
  --prepare --save-preparation ./recovery-preparation.json
fsfs recover --index-dir ./search-store \
  --resume-file ./recovery-preparation.json --apply
```

A competing publication, changed query policy, missing target, or incompatible
producer refuses restoration. A saved preparation is not a retention pin.
After an uncertain publication outcome, use the same preparation with
`--confirm-durability` to confirm the exact selected target without restoring
again or loading models.

`fsfs recover --help` also describes source rebuilds with query previews,
interruptible build handoffs, and artifact repair into new copied generations.
These operations preserve the original bundles and keep the existing complete
store's identity and publication checks. The standalone `fsfs-recover` utility
remains available with the same options and shared implementation.

### Rebuild from source and replay a search

If you still have the original files, use `--recover-source` to rebuild a
cooperative complete-generation store and run the search against the validated
replacement. Run it with an explicit store outside the source directory.

```bash
fsfs search "how do I retry transient network errors?" \
  --recover-source ./documents --index-dir ./search-store --offline \
  --filter path:retry.md --limit 1 --stream --format jsonl
```

The command uses installed models, previews the requested query with its
filter and limit, and publishes only after the preview returns a valid hit.
It then runs the requested search against that generation. A rejected preview
leaves the selection intact. For intentional model downloads, add
`--acquire-models --online` in place of `--offline`.

## Reproducible Showcase Suite

Use this sequence to reproduce the core demo + benchmark evidence bundle:

```bash
# Progressive CLI behavior and machine-output surfaces
fsfs search "structured concurrency" --limit 10 --format table
fsfs search "structured concurrency" --limit 10 --stream --format jsonl

# Statistical benchmark regression lane (Tier-3 reproducibility anchor)
cargo test -p frankensearch-fsfs --test benchmark_baseline_matrix -- --nocapture

# Graceful-degradation/fault demonstration lane
cargo test -p frankensearch-fsfs --test pressure_simulation_harness \
  scenario_long_run_soak_fault_injection_stays_within_drift_thresholds -- --nocapture
```

The benchmark lane validates deterministic artifact identity fields (`dataset_sha256`, `matrix_sha256`, `samples_sha256`) plus a fixed replay command contract.

## Configuration

Configuration precedence, highest first

1. CLI flags
2. environment variables
3. the project file `.frankensearch/config.toml` over the user file
   `$XDG_CONFIG_HOME/frankensearch/config.toml` (default `~/.config/frankensearch/config.toml`)
4. built-in defaults

`--config PATH` selects a single file. Run `fsfs config get search.quality_timeout_ms`
to see the configured budget and its source, or `fsfs config validate --format json`
to see the file paths.

If quality refinement times out, a hybrid search keeps its initial results.
A `--quality-only` search needs the quality tier and returns an error on
timeout. To retry either search with more time in a source build, add
`--quality-timeout-ms` to that invocation.

```bash
fsfs search "dense vector embeddings" --quality-only --quality-timeout-ms 10000
```

The default is 500 ms and the minimum is 50 ms. On `serve` the flag sets
the default for requests that omit their own quality budget. It leaves
the search mode and the separate reranking deadline unchanged. With the
1.13.1 binary, prefix the command with
`FRANKENSEARCH_SEARCH_QUALITY_TIMEOUT_MS=10000` instead. This variable
overrides the file setting and takes precedence over `FSFS_SEARCH_QUALITY_TIMEOUT_MS`.

`--fast-only`, `FRANKENSEARCH_FAST_ONLY=true`, and `[search] fast_only = true`
disable quality work under the default `performance` pressure profile. The
highest-precedence value wins, including an explicit `false`. The `strict`
and `degraded` profiles keep quality disabled: a winning `fast_only=false`
returns a configuration error naming the profile. A hard pause disables quality
after source precedence and records the safety clamp in profile diagnostics.

`fsfs search --quality-only "query"` searches the quality vector tier directly,
without running lexical or fast-vector retrieval. Ordinary searches return one
`Initial` phase with `skip_reason="quality_only"`; `--expand` can additionally
produce a `Refined` ranking from quality-only query variants. The mode supports the same filters, limits,
streaming output and daemon transport as ordinary search. The selected quality
model and its compatible index must be available; missing models, incompatible
vectors, cancellation and quality timeouts are errors. This mode does not fall
back to another tier. It conflicts with `--fast-only` or a resolved
`search.fast_only=true`; use `--no-fast-only` when the configuration disables
quality, with a pressure profile that permits it. Lite builds and forced
lexical-only pressure mode refuse quality-only requests. Raw `fsfs serve`
requests select it with `"mode":"quality_only"` (or `"quality"`).

`fsfs search --ranking-priors "identifier"` opts into bounded path/module
signals for identifier and short keyword queries. The equivalent config is
`[search] ranking_priors = true`, or `FRANKENSEARCH_RANKING_PRIORS=true`;
`--no-ranking-priors` explicitly restores neutral ranking. Natural-language
queries and degraded retrieval keep neutral priors. The policy travels with
daemon requests and separates result-cache entries. `--explain` reports an
applied `fusion.prior_boost` before optional reranking. The default stays off;
this opt-in does not establish a general relevance improvement.

Common environment variables:

| Variable | Purpose | Example |
|---|---|---|
| `FRANKENSEARCH_INDEX_DIR` | Override index/data directory | `~/.local/share/frankensearch` |
| `FRANKENSEARCH_MODEL_DIR` | Override model location | `~/.cache/frankensearch/models` |
| `FRANKENSEARCH_SEARCH_QUALITY_TIMEOUT_MS` | Quality deadline in milliseconds (`search.quality_timeout_ms`, minimum 50, default 500). The CLI flag takes precedence. | `10000` |
| `FRANKENSEARCH_INDEXING_FAST_WINDOW_MAX_PER_FILE` | Maximum fast semantic windows per file; `1` keeps prefix indexing, `2..128` enables passages | `32` |
| `FRANKENSEARCH_RERANK` | Re-score the refined head with the cross-encoder (same as `--rerank`); needs `fsfs download-models ms-marco-minilm-l-6-v2` once | `1` |
| `FRANKENSEARCH_RERANK_TIMEOUT_MS` | Rerank deadline in milliseconds (`search.rerank_timeout_ms`, 50 to 120000, default 300). On timeout the fused order stands. Check [measured completion rates](#quality-and-evaluation-discipline) before choosing a budget. | `10000` |
| `FRANKENSEARCH_FAST_ONLY` | Disable quality work; follows CLI > environment > config precedence. `false` requires a profile that permits quality | `true` |
| `FRANKENSEARCH_QUALITY_WEIGHT` | Blend quality vs fast tier | `0.7` |
| `FRANKENSEARCH_RRF_K` | RRF constant | `60` |
| `FRANKENSEARCH_LOG` | Tracing filter | `info` |

For full contracts and knobs:
- `docs/fsfs-config-contract.md`
- `docs/fsfs-dual-mode-contract.md`
- `docs/fsfs-packaging-release-install-contract.md`
- `docs/fsfs-packaging-release-install-contract.md#host-migration-playbooks-priority-projects`
- `docs/fsfs-packaging-release-install-contract.md#staged-rollout-and-deterministic-fallback-protocol`
- `docs/fsfs-packaging-release-install-contract.md#upgrade-and-migration-compatibility-verification-strategy`
- `docs/architecture/`

### Network proxies

Model downloads, installer model provisioning, and hosted embedding APIs share
the same proxy policy. Export settings before invoking the installer or CLI:

```bash
# HTTP CONNECT proxy for HTTPS destinations, including Hugging Face.
export HTTPS_PROXY=http://127.0.0.1:3128
fsfs download-models potion-multilingual-128m

# Alternatively, use a SOCKS5 proxy for destinations without a scheme-specific proxy.
export ALL_PROXY=socks5h://127.0.0.1:1080
```

The first nonempty value in each row wins; surrounding whitespace is ignored:

| Destination | Proxy lookup order |
|---|---|
| HTTPS | `https_proxy`, `HTTPS_PROXY`, `all_proxy`, `ALL_PROXY` |
| HTTP | `http_proxy`, `all_proxy`, `ALL_PROXY` |
| Bypass list | `no_proxy`, then `NO_PROXY` |

Uppercase `HTTP_PROXY` is deliberately ignored because CGI can populate it from
an untrusted HTTP request header (httpoxy). Proxy URLs require a scheme:
`http://`, `https://`, `socks5://`, or `socks5h://`. Both SOCKS5 spellings resolve
destination hostnames at the proxy with the current transport. Proxy credentials
are passed literally: percent-encoded userinfo is not decoded by asupersync.

The bypass list accepts comma-separated hostnames, domain suffixes, IPv4/IPv6
literals, literal IP CIDR ranges, and `*` for all destinations. Hostnames match
case-insensitively at a dot boundary, with optional leading or trailing dots;
`example.com` also matches `api.example.com`, but not `otherexample.com`.
An optional port restricts an entry to that destination port (for example,
`localhost:8080` or `[::1]:8080`). CIDR matching uses literal destination IPs
only; it does not perform DNS lookups. To force direct CLI connections regardless
of other proxy settings:

```bash
no_proxy='*' NO_PROXY='*' fsfs download-models potion-multilingual-128m
```

Model downloads reevaluate proxy selection and bypasses at each redirect, keep
the configured redirect limit, and reject HTTPS-to-HTTP downgrades. Hosted
embedding redirects must stay on the same origin to protect request data and
API credentials. `--offline` continues to forbid downloads regardless of proxy
settings; installer offline mode only verifies cached models.

Library callers can set `DownloadConfig::proxy` or `ApiEmbedderConfig::proxy` to
`ProxySetting::FromEnvironment` (default), `Disabled` (always direct), or
`Url(...)` (explicit proxy, ignoring environment settings and bypass lists).
Invalid selected proxy URLs fail without falling back to a direct connection.
Proxy configuration debug output redacts the URL, including credentials.

Model acquisition also bounds stalled network operations. By default,
`DownloadConfig::request_timeout` allows 60 seconds for connection setup, proxy
negotiation, and response headers at each redirect hop. Once streaming starts,
`DownloadConfig::idle_timeout` allows 60 seconds without receiving model bytes.
Only byte progress resets that inactivity limit, so large downloads can keep
running while a silent proxy or server fails promptly. Caller cancellation and
earlier caller deadlines apply during network waits and retry backoff; incomplete
artifacts are discarded before a retry or error is returned. Library callers can
adjust both limits for their network.

## How It Works

Pipeline summary:

```text
Query
  -> canonicalize
  -> classify
  -> fast embed + Quill BM25 (default lexical)
  -> RRF fusion (initial)
  -> quality embed (top candidates)
  -> blend (and optional rerank)
  -> refined results
```

Model path used in the default quality lane:
- fast tier: potion-128M (or fallback)
- fusion: RRF over lexical + semantic ranks
- quality tier: MiniLM
- optional final rerank (`fsfs search --rerank` / `search.rerank`; library `rerank` feature): pure-Rust frankentorch cross-encoder (`native`, ms-marco-MiniLM-L-6-v2 or jina-reranker) re-scores the refined head once `fsfs download-models ms-marco-minilm-l-6-v2` has installed the weights; without a verified model the stage is skipped with a typed reason (`query.stage.rerank.disabled.unavailable`). A FastEmbed/ONNX alternative sits behind `fastembed-reranker`

## Architecture Breakdown

`frankensearch` is split into focused crates so each concern can evolve independently:

| Crate | Responsibility |
|---|---|
| `frankensearch-core` | Shared types/traits/errors/config, query canonicalization/classification, metrics/eval helpers |
| `frankensearch-embed` | Embedding backends and fallback stack (`hash`, `model2vec`, `fastembed`) |
| `frankensearch-index` | FSVI vector storage, SIMD dot products, top-k search, optional native HNSW ANN |
| `frankensearch-lexical` | Tantivy schema/index/search for BM25 lexical retrieval (conformance oracle + `cass-compat` interop lane) |
| `frankensearch-quill` | Native pure-Rust BM25 lexical engine (FSLX segments, delta-visible indexing) |
| `frankensearch-quill-gauntlet` | Differential conformance/perf gauntlet certifying Quill against the pinned Tantivy oracle |
| `frankensearch-fusion` | RRF fusion, two-tier orchestration, blending, optional rerank integration |
| `frankensearch-rerank` | Cross-encoder reranking (pure-Rust frankentorch native backend + optional FastEmbed) |
| `frankensearch-storage` | FrankenSQLite metadata persistence, dedup/content-hash tracking, embedding queue |
| `frankensearch-durability` | Repair/protection primitives for index artifacts and segment health |
| `crates/frankensearch-fsfs` | Standalone CLI product around the library stack |
| `crates/frankensearch-tui` | Shared TUI shell/input/theme/replay framework used by fsfs/ops |
| `crates/frankensearch-ops` | Fleet observability/control-plane TUI and telemetry materialization. **Experimental (decision 2026-09-02, bd-p6k61):** no shipped telemetry source yet; its only producer is its own simulator, nothing depends on it, and no release lane builds it |

This separation gives you two options:
- use the top-level library as a drop-in engine in your own app
- run the full standalone `fsfs` binary with progressive CLI/TUI workflows

## Query Lifecycle (Detailed)

At execution time, the system follows this shape:

1. Canonicalize and parse the query
- Normalize text, strip noise, preserve user intent.
- Classify query type (`identifier`, `short keyword`, `natural language`) for adaptive budgets.

2. Run Phase 1 retrieval
- Generate fast embedding (or fallback).
- Run lexical BM25 search (if configured).
- Run vector top-k on the fast index.
- Fuse lexical + semantic candidates with RRF.
- Emit `Initial` results quickly.

3. Run Phase 2 refinement (unless `fast_only`)
- Generate quality embedding.
- Re-score or refine top candidates with quality tier.
- Blend fast and quality semantic scores.
- Optionally rerank with cross-encoder.
- Emit `Refined` or `RefinementFailed` (graceful degradation path).

## Algorithms Used

### 1. Reciprocal Rank Fusion (RRF)

RRF is rank-based and model-agnostic. It does not require score calibration across systems:

```text
RRF(doc) = Σ_sources 1 / (K + rank(doc, source) + 1)
```

Default `K` is `60` (configurable with `FRANKENSEARCH_RRF_K` / `rrf_k`).

Why RRF:
- robust to score-scale mismatch between BM25 and vector similarity
- simple, stable, and strong in practice
- rewards documents that appear in multiple retrieval channels

### 2. Two-Tier Score Blending

During refinement, fast and quality semantic scores are normalized then blended:

```text
blended_score = alpha * quality_score + (1 - alpha) * fast_score
```

`alpha` is controlled by `quality_weight` (default target `0.7`).

### 3. Deterministic Ordering

When ties happen, ranking remains deterministic through stable tie-break logic
(including lexical comparison and `doc_id` ordering), which helps replayability
and makes diff-based evaluation much cleaner.

## Index Format and Retrieval Internals

### FSVI Storage

Vector data is stored in FSVI files with memory-mapped access:
- primary default quantization: `f16` (good memory/quality tradeoff)
- optional `f32` paths where needed
- explicit metadata and format checks to catch corruption early

Why this matters:
- lower memory footprint than full `f32` storage in common workloads
- fast startup and read paths via mmap
- predictable, portable on-disk format for local search use

### Vector Top-K Implementation

The brute-force search path is optimized around:
- SIMD dot products
- bounded heap selection for top-k
- NaN-safe total ordering
- two-phase work: score first, materialize doc ids for winners

This gives strong baseline behavior while ANN remains optional for larger corpora.

## Runtime and Concurrency Model

The async model uses `asupersync` and capability context (`Cx`), not Tokio.

Important implications:
- host-controlled runtime ownership: your app provides runtime/cancellation context
- cancellation-aware search phases and timeouts
- no hard Tokio coupling in public contracts

This is useful if you need to embed search inside existing non-Tokio runtimes or
strictly controlled execution environments.

### Native inference from a change feed

Use the [pinned checkout](#pinned-source-checkout) at `3dc7e029`. In a sibling
app, use this dependency in place of the registry quickstart dependency.
The `native` feature on crates.io selects the reranker. The change feed uses
the distinct `native-runtime` feature.

```toml
[dependencies]
frankensearch = { path = "../frankensearch/frankensearch", default-features = false, features = ["native-runtime"] }
```

For a host with its own change log and CPU pool, enable `native-runtime` with
default features disabled. This selects Quill, native MiniLM embeddings and
MS MARCO reranking with pure-Rust tokenization and without ONNX, Rayon, a file
watcher, external `tokenizers`/`onig`/`esaxx-rs`, or a FrankenTorch session.
The two drivers run their kernels on
the host worker. Construct them with `NativeEmbedder::load_model_on_pool` and
`NativeReranker::load_registered_on_pool` to run model verification, parsing,
quantization and conformance probes on the supplied blocking pool. Both async
constructors bind subsequent inference to that pool. Existing synchronous
constructors remain available with `with_blocking_pool`. Pass the same pool
to the builder and the live index. A runtime producer has a distinct
identity, so moving an existing index to it requires explicit migration.

Bootstrap with `NativeLiveHybridIndex::new_with_source_offset`, supplying the
host's trusted checkpoint for the complete source snapshot. Source offsets and
artifact generations are independent: a quality-tier completion or model
migration can advance the artifact generation without consuming source events.
The ordinary `new` constructor has no feed checkpoint. Restore a saved offset
explicitly when reopening; never infer it from an artifact generation number.

Pass a finite page of `Result<NativeChange, SearchError>` values to
`NativeChangeBatch::collect` and call `prepare_changes` with the exact artifact
predecessor, a fresh directory and a full successor generation identity with
a greater sequence and a fresh nonce. The page must start immediately after
the retained source offset. An upsert replaces every source field; for repeated
IDs the last edit wins. For example, artifact generation 100 at source offset 20
can become generation 101 after a quality upgrade and then consume event 21
into generation 102. Source-preserving upgrades retain the checkpoint; arbitrary
document edits clear it, requiring an explicit trusted source checkpoint before
feed ingestion resumes.

Preparation leaves the live selection and its source offset unchanged. Seal
the candidate and durably publish both its generation and source checkpoint
through the host's authority before calling `install` and acknowledging delivery.
The host must serialize publication with installation, or reconcile a refused
installation before serving or acknowledging the published generation.
Installation refuses a candidate whose exact predecessor lost a concurrent
update race. Keep the prior files while older readers are pinned. For
process-local use, `apply_changes` prepares and immediately installs without
writing a durable checkpoint.

`NativeLiveShardedHybridIndex` exposes the same preparation and application
operations with an additional maximum document count per shard. Changing that
count repartitions the complete successor, preserving vector reuse by source
identity and content and rebuilding its global lexical index. Old snapshots
retain their original source records and shard coordinates through reranking.
Native reranking tokenizes one bounded inference batch plus one lookahead pair
at a time; it no longer retains tokenized pairs for the entire candidate list.
This bounds pending token IDs, not caller-owned document text or tokenizer
scratch space for an individual input.

The [consumer test](frankensearch/tests/native_runtime_feed.rs),
[qualification suite](frankensearch/tests/ucr29_event_native_qualification.rs),
and [reproducible consumer example](frankensearch/examples/ucr29_event_native_consumer.rs)
apply deletes, upserts, duplicate/out-of-order/gap refusals, explicit resync,
and in-flight batch cancellation with capacity recovery to ordinary and sharded
indexes, check preparation before installation and replay refusal, compare both
model heads and exact token IDs against fixed references, then rerank the
updated documents on one bounded worker. On Linux and macOS the consumer also
seals prepared candidates before installation.
Set `MINILM_FIXTURE_DIR` to the registered native MiniLM F32 bundle and
`FRANKENSEARCH_RERANK_MODEL_DIR` to the registered MS MARCO safetensors
and tokenizer directory. Run `bash scripts/verify_ucr29_event_native.sh` (or
`bash scripts/check_native_runtime.sh` / `--durability`) from
the checkout. The durability path uses `asupersync::raptorq` (with no external
`raptorq` crate in the build graph) to send the same page to the sharded
receiver with two lost symbols and a duplicate, rejecting a corrupted page
before checking the recovered metadata, source offset and reranked hits against
the direct path. Both scripts verify that Rayon, ONNX, watchers, external
`raptorq`, and disallowed tokenizer build paths are absent from the dependency
closure. No models are downloaded by the test.

For lossy transport, enable `native-runtime,durability`. On a CPU worker,
call `NativeChangeBatch::protect` with a `CodecFacade` and the explicit predecessor
and successor artifact identities. Keep each encoded page within one codec block
(64 KiB by default). Version 2 receipts bind both artifact identities and the
page's independent source offsets; version 1 receipts are refused. Authenticate
the returned `NativeChangeReceipt` separately. Send the source
and RaptorQ repair symbols in any order. The receiver calls `receipt.prepare`
or `receipt.prepare_sharded` with its own limits and pool, then seals, publishes
and installs the candidate as above. The `apply` and `apply_sharded` convenience
operations install immediately. Recovery checks the artifact predecessor and
retained source offset, reconstructs the page, verifies its SHA-256 digest and
repeats admission before indexing.
Insufficient independent symbols, conflicting duplicates and damaged pages
leave the current generation selected. Retry with additional intact symbols.

## Design Principles

Core engineering principles in this project:

- Progressive delivery first
- Fast initial answer, then quality refinement, instead of blocking on best possible ranking.

- Graceful degradation
- If quality tier/reranker/model loading fails, search still returns useful initial results.

- Determinism and reproducibility
- Stable ordering and artifact-driven evaluation support regression tracking and CI gates.

- Explicit tradeoffs over hidden magic
- Key knobs (`rrf_k`, blend weight, fast-only mode, candidate multipliers) are visible and tunable.

- Practical hybrid retrieval
- BM25 and embeddings are treated as complementary signals, not mutually exclusive choices.

## Why This Is Useful

`frankensearch` is especially strong when you need:
- intent-level recall beyond exact grep matching
- low-latency first results for interactive workflows
- local-first operation with optional model download only
- agent-friendly output contracts (`jsonl`, `toon`) and explainability hooks
- one reusable engine across multiple products instead of bespoke search stacks

In short: it closes the gap between exact text lookup and semantic retrieval
without forcing you into remote services or heavyweight distributed systems.

## Tuning Playbook

Common tuning patterns:

- Need lower tail latency:
  - run fast-only: `FRANKENSEARCH_FAST_ONLY=true` or `--fast-only`; both work with the default `performance` profile
  - reduce candidate budget and rerank depth
  - keep lexical enabled for exact-match recovery

- Need higher relevance quality:
  - keep quality tier enabled
  - increase candidate multiplier
  - enable reranking for top-N only

- Need memory efficiency:
  - stay on f16 index quantization
  - use ANN selectively above practical corpus thresholds

- Need operational clarity:
  - emit JSONL/TOON for automation
  - monitor phase timings and drift through test harness artifacts

## Quality and Evaluation Discipline

The repository includes explicit quality harnesses and statistical checks:
- IR metrics: `nDCG@K`, `MRR`, `Recall@K`, plus bootstrap confidence intervals
- profile comparisons with deterministic manifests
- benchmark/e2e artifact contracts for repeatable regression analysis

This keeps tuning decisions evidence-driven rather than anecdotal.

The September 22, 2026 release-build experiment reported these nDCG@10
scores on held-out BEIR test queries through `fsfs serve` at default settings.
The [current evaluator](docs/quality_harness/README.md) requires complete
phases and records reranker application per request. The historical table
predates those checks.

| Corpus (documents / queries) | Lexical only (Quill BM25) | Initial (BM25 + potion-128M, RRF) | Refined (+ MiniLM) |
|---|---|---|---|
| SciFact (5,183 / 300) | 0.653 | 0.590 | 0.689 |
| NFCorpus (3,633 / 323) | 0.301 | 0.291 | 0.332 |
| ArguAna (8,674 / 1,406) | 0.315 | 0.336 | 0.363 |

The reported Refined scores exceeded both lexical-only and Initial scores
on all three corpora. Initial trailed lexical on SciFact and NFCorpus and
led on ArguAna. The table alone cannot establish which queries completed
refinement.

In a [separate SciFact run on fsfs 1.13.1](docs/quality_harness/README.md#scifact-on-fsfs-1131),
all 300 queries completed both phases. Lexical scored 0.6526, Initial
0.5901 and Refined 0.6918. Compared with lexical, Refined improved 72
queries, tied on 203 and lost on 25.

With a raised `rerank_timeout_ms` and a limit of 10, the September experiment
reported nDCG@10 changes of +0.021 on SciFact, +0.016 on NFCorpus and
−0.013 on ArguAna for `--rerank` (ms-marco-MiniLM-L-6-v2). Those changes
do not establish how often reranking finishes at the default deadline of
300 ms. Reranking remains opt-in.

On a shared host, we tested `fsfs` 1.13.1 at a limit of ten. Every rerank
timed out at the 300 ms default. With 60 seconds allowed for each of
refinement and reranking, every rerank completed. The scores below are
nDCG@10. Ordinary and completed scores come from the longer runs.
The fallback column shows what users received when reranking timed out.

| Workload | Completed at 300 ms | Completed at 60 s | Ordinary Refined | Timeout fallback | Completed rerank |
|---|---:|---:|---:|---:|---:|
| [NFCorpus](docs/quality_harness/README.md#nfcorpus-on-fsfs-1131) | 0/323 | 323/323 | 0.3403 | 0.3394 | 0.3583 |
| [Code search](docs/quality_harness/README.md#code-search-on-fsfs-1131) | 0/253 | 253/253 | 0.5851 | 0.5983 | 0.5176 |

Enabling reranking can widen the candidate pool. On the code queries,
the timeout fallback scored higher than ordinary search even though no
model scores were applied. Completed reranking scored lower. Check both stage
completion and ranking quality on your workload.

## Limits and Tradeoffs

Being explicit about scope helps set expectations:
- Hybrid search is more complex than plain `rg` and has model/runtime overhead.
- Quality-tier refinement improves ranking but increases latency.
- ANN helps at larger scale but adds index lifecycle complexity.
- Semantic quality depends on corpus characteristics and embedding model fit.

Use `rg`/`grep` for strict exact matching and `frankensearch` when ranking by
intent and contextual relevance matters.

## Library Integration Quickstart (Rust)

Run [hybrid_search.rs](frankensearch/examples/hybrid_search.rs) from the
repository root with the pinned nightly toolchain. The standard installer
provisions the two models. If needed, install them with the full `fsfs` binary
first. Set `FRANKENSEARCH_MODEL_DIR` if your cache lives elsewhere.

```bash
fsfs download-models potion-multilingual-128M
fsfs download-models all-MiniLM-L6-v2
cargo run --locked -p frankensearch --features hybrid --example hybrid_search -- ./demo-index
```

Use a fresh path for the three-document demo. Run the same command again to
reopen it. The keyword `borrowing` matches the `rust` document. The question
“how can I restore a lost network connection” matches `retry`. For each query,
the example prints the expected document's BM25 and fast vector scores in
**Initial**, then its quality score in **Refined**. It fails if the lexical
reader, either model, a phase or a contribution is missing.

For a standalone Rust 2024 app, use the linked file as `src/main.rs` and add
these normal dependencies to `Cargo.toml`. Run `cargo run -- ./demo-index`
from the app directory.

```toml
[dependencies]
asupersync = { version = "=0.6.2", default-features = false, features = ["proc-macros"] }
frankensearch = { version = "=0.8.0", features = ["hybrid"] }
```

The application supplies the runtime and its `Cx`. In 0.8.0, `open_hybrid`
returns the vector index and an optional active lexical reader. Pass
`parts.vectors` to `TwoTierSearcher::new`, require `parts.lexical` and attach
it with `with_lexical`, then call `with_quality_embedder` on the same searcher.
The application can display each phase as the callback receives it. The
example collects both to check their order and scores.

```rust,no_run
use asupersync::{Cx, runtime::RuntimeBuilder};
use frankensearch::{EmbedderStack, TwoTierConfig, TwoTierSearcher, open_hybrid};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let runtime = RuntimeBuilder::current_thread().build()?;
    runtime.block_on(async {
        let cx = Cx::current().ok_or("missing runtime context")?;
        let stack = EmbedderStack::auto_detect_semantic_with(None)?;
        let config = TwoTierConfig::default();
        let parts = open_hybrid(&cx, "./demo-index", config.clone()).await?;
        let searcher = TwoTierSearcher::new(parts.vectors, stack.fast_arc(), config)
            .with_lexical(parts.lexical.ok_or("missing lexical index")?)
            .with_quality_embedder(stack.quality_arc().ok_or("missing quality model")?);
        searcher.search(&cx, "how to recover a dropped connection", 3,
            |_| None, |phase| println!("{phase:?}")).await?;
        Ok(())
    })
}
```

- Use `EmbedderStack::auto_detect_semantic_with` (or explicit `model2vec` + `fastembed`). All automatic stack detectors, including `auto_detect` and `auto_detect_with`, require a verified fast semantic model or an explicitly authorized lazy semantic download. Otherwise they return an availability error. Hash controls require an explicit `HashEmbedder` passed to `EmbedderStack::from_parts`; installing a semantic model later still requires rebuilding any hash-written index.
- Enable `quill` for the native bulk-built lexical index; use `lexical-tantivy` only for the explicit Tantivy oracle/comparator lane during migration.
- Enable `cass-compat` to interoperate with the external CASS tool's Tantivy
  index at `<base>/index/v9-unicode/`. Rebuild from the original session data
  when upgrading from `index/v8/` so existing documents receive the Unicode
  tokenizer. This adapter is opt-in.
- Use `search_collect_with_text` or full `search(...)` when you need negation filtering (`-term`) and rerank text access.
- Keep `TwoTierConfig` explicit in code for reproducible behavior across environments.
- The source tree also provides `HybridIndexParts::into_searcher` for producer validation and automatic attachment. Check `parts.lexical` first if the reader is required. The `facade` gate checks vector and hybrid retrieval with the registered models. Reproduce it with `FRANKENSEARCH_REQUIRE_SEMANTIC_E2E=1 cargo test -p frankensearch --features hybrid --test integration -- real_models`.

### Direct quality-only async search

With a matching quality embedder attached and `TwoTierConfig::fast_only` disabled,
an async caller can request the quality tier directly:

```rust,no_run
# use std::path::Path;
# use std::sync::Arc;
# use frankensearch::{EmbedderStack, TwoTierConfig, TwoTierIndex, TwoTierSearcher};
# let runtime = asupersync::runtime::RuntimeBuilder::current_thread().build().unwrap();
# runtime.block_on(async {
#     let cx = asupersync::Cx::current().unwrap();
#     let stack = EmbedderStack::auto_detect_semantic_with(Some(Path::new("./models"))).unwrap();
#     let index = Arc::new(TwoTierIndex::open(Path::new("./my_index"), TwoTierConfig::default()).unwrap());
#     let mut searcher = TwoTierSearcher::new(index, stack.fast_arc(), TwoTierConfig::default());
#     if let Some(quality) = stack.quality_arc() {
#         searcher = searcher.with_quality_embedder(quality);
#     }
let (results, metrics) = searcher
    .search_quality_only_collect(&cx, "ownership rules", 10)
    .await
    .expect("quality-only search should succeed");
#     let _ = (results, metrics);
# });
```

This request independently admits and searches the quality space, including
documents outside the fast candidate pool. It performs no fast-provider work
or fast-index lookup. An attached lexical arm still participates in fusion;
use `search_quality_only_collect_with_text` for exclusions and optional
cross-encoder text access.

The callback API, `search_quality_only`, emits a quality-labeled `Initial` and
an optional `Reranked` result. Quality inference and retrieval use
`quality_timeout_ms`; unavailable, incompatible, or failed required quality
returns an error. Diversity ranking uses quality vectors exclusively and skips
MMR when the complete candidate pool lacks quality coverage. Ordinary
`search` and `search_collect` retain their progressive fast/quality behavior.

Async search callbacks and `SyncTwoTierSearcher::search_iter` expose admitted
retrieval receipts in `PhaseMetrics.coverage`. Initial reports the tier it
retrieved, Refined includes the reconciled contributions, and Reranked carries
the receipt for the retrieval it reordered. Older phase payloads and searches
without an admitted retrieval can omit the field.

A `MetricsExporter` configured through `TwoTierConfig::with_metrics_exporter`
also receives this receipt in `SearchMetrics.coverage` for Initial and
successful Refined results from either searcher. The synchronous iterator
exports each retrieval when advanced. Synchronous exports omit the query
class because these searches take precomputed, bound embeddings.

### Request-scoped document filters

Both searchers support borrowed filters for one request. Combine an exact ID
allow-list with a strict metadata predicate when a search must stay within a
selected set of documents:

```rust,no_run
# async fn filtered_search(
#     cx: &frankensearch::Cx,
#     searcher: &frankensearch::TwoTierSearcher,
# ) -> frankensearch::SearchResult<()> {
use frankensearch::{DocTypeFilter, FilterChain, FilterMode, IncludeDocIdsFilter};

let filter = FilterChain::new(FilterMode::All)
    .with(Box::new(IncludeDocIdsFilter::new(["doc-1", "doc-2"])))
    .with(Box::new(DocTypeFilter::new_strict(["active"])));
let (results, metrics) = searcher
    .search_collect_with_filter(cx, "ownership rules", 10, Some(&filter))
    .await?;
# let _ = (results, metrics);
# Ok(())
# }
```

The async searcher applies enumerable ID bounds or hash allow-sets during
exact vector retrieval in both tiers, including direct quality queries and
candidate refills. It then hydrates metadata from the retained lexical reader
and checks the complete predicate. Strict metadata filters reject unavailable
metadata; a lexical metadata source is therefore required to admit those rows.
An ID bound can contain documents that the metadata predicate later rejects,
and the search refills until it finds enough eligible results or exhausts the
source. Requests without an enumerable bound keep their configured retrieval
backend. Coverage describes the candidates actually served by each tier.

For native generation readers that need current authorization checks and
lexical statistics computed exclusively from readable documents, use
[`NativeGenerationSnapshot::visibility_scope`](docs/native-visibility-scopes.md).
Use the `quill` feature from the [pinned checkout](#pinned-source-checkout)
at `3dc7e029`. The registry's 0.8.0 exposes Quill without this method.
This API accepts caller-authorized document IDs and a fallible current-rights
revision provider, builds a private Quill corpus, and uses exact retrieval over
the retained vector owners. It checks rights again before delivering each phase
and refuses stale scopes without returning a fallback page.

### Following immutable index generations

`frankensearch_fusion::IndexCache::relocate_admitted_v2_if_current` lets a warm
cache adopt a caller-selected successor in a new immutable generation directory.
Capture the predecessor with `current()`, then provide the successor's vector
paths, trusted per-tier identity bindings and, for native retrieval, its graph
recipe. Adoption validates every selected artifact and atomically installs the
retained owners together with their future reload paths. Existing readers keep
their predecessor; subsequent `reload()` calls use the successor's recipe.

Changed paths require a higher generation sequence. Producer, input and storage
contracts, required tier presence, and native graph parameters and seeds must
remain compatible. Missing artifacts, cancellation and a lost predecessor race
preserve the current cache. The caller still owns durable generation selection;
cache adoption does not publish, discover, rebuild or remove generations.
Ordinary reload and prebuilt replacement retain their fixed-path checks.

### Native ANN on admitted v2 indexes (opt-in)

An index opened through `TwoTierIndex::open_admitted_v2_with_paths` can use
independent native HNSW graphs for fast and quality retrieval. Enable either
or both before sharing the index with a `TwoTierSearcher`:

```rust,ignore
use frankensearch_index::native_hnsw::HnswParams;

// `index` is an already admitted FSVI v2 TwoTierIndex; `cx` is the caller's &Cx.
index.enable_native_fast_hnsw(cx, HnswParams::default(), 42)?;
index.enable_native_quality_hnsw(cx, HnswParams::default(), 43)?;
```

Each graph shares its retained vector owner. The progressive fast phase retrieves
native ANN candidates and exactly rescores them before fusion. Quality retrieval
searches independently of the fast candidate pool and exactly rescores its own
candidates. Successful refinement retains both tiers' coverage, including the
candidate counts after exclusions; failed refinement preserves the fast receipt.

Query admission checks the identity that actually accompanies the provider's
bound embedding, including through cached providers. Bound requests bypass the
raw-vector cache because that cache does not retain response identities.
An explicit `SearchParams` override uses an exact fast-tier scan after identity
admission, bypassing native ANN and MRL candidate selection. Native retrieval is
available through `ActivatedTierSearch` and `TwoTierSearcher`. Admitted FSVI v2
tiers require producer-bound queries even for zero-result requests and empty
rescoring batches; use `quality_scores_for_hits_with_producer` for exact quality
evidence. Raw `TwoTierIndex` search and rescoring remain available for legacy v1
tiers.

Graph construction through these low-level index methods is synchronous.
For document-to-index construction, `NativeIndexBuilder` uses the blocking pool
carried by the caller's `Cx`, or an explicit `with_blocking_pool` override, for
vector sealing, admission, graph construction and persistence. The caller owns
and drains that pool; callers without one provide a suitable synchronous lane.

Generation replacement builds every requested
successor graph before installing new state; failure leaves the current index
intact. The quality policy survives a successor that temporarily has no quality
tier. To retain the graphs across process restarts, explicitly save both graphs
in a generation-specific staging directory before publishing that generation:

```rust,ignore
let fast_graph = staging.join("fast.fshnsw");
let quality_graph = staging.join("quality.fshnsw");
index.save_native_fast_hnsw(&fast_graph)?;
index.save_native_quality_hnsw(&quality_graph)?;

// After publishing, dropping the old index and reopening the same admitted
// FSVI v2 generation, load its graphs before sharing with TwoTierSearcher.
// Publication may move the staged bundle, so use its final directory.
let fast_graph = published_generation.join("fast.fshnsw");
let quality_graph = published_generation.join("quality.fshnsw");
reopened.load_native_fast_hnsw(&fast_graph, HnswParams::default(), 42)?;
reopened.load_native_quality_hnsw(&quality_graph, HnswParams::default(), 43)?;
```

Each `.fshnsw.receipt` binds the graph to the complete FSVI image, generation,
embedding identity, live document set, construction parameters and seed. Loading
requires exact agreement with the admitted tier and requested policy. Missing,
stale, corrupt, wrong-tier or policy-mismatched sidecars return errors and leave
the previous graph installed. Loading performs no writes or automatic rebuilds;
a fresh open stays exact until a graph is explicitly built or loaded.

Saving writes the graph and adjacent receipt separately. Callers must serialize
writers and finish both files before selecting the containing generation; save
does not publish a generation or authorize mutation of a sealed bundle. Legacy
v1 opens are ineligible. The `fsfs` defaults remain unchanged; ANN recall and
latency still need qualification at representative corpus sizes.

## Baseline Performance Envelope (Reference)

These are practical CPU-only reference numbers for a healthy local setup.
Treat them as orientation targets, not hard SLAs. Rows marked *ledger* are
the newest committed measurements in `docs/PERF_LEDGER.md`; rows marked
*receipt* come from the committed latency receipt
`docs/evidence/perf/library-two-tier-latency-20260903-thinkstation1.json`
(release profile, AMD Ryzen Threadripper PRO 5975WX / 64 threads, registered
potion-multilingual-128M + all-MiniLM-L6-v2, a 1,000-document / 659 KB
synthetic prose corpus, 50 timed queries after 5 warm-ups); rows marked
*product receipt* come from `docs/evidence/perf/fsfs-latency-20260903-thinkstation1.json`,
the same corpus as files driven through the release `fsfs` binary (index,
cold no-daemon searches, and one-request-per-connection queries against the
query daemon). Both are regenerated by `QUALITY_GATE_STAGES=perf
scripts/quality-gate.sh`. Rows marked *target* have no committed measurement
and are design budgets:

| Operation | Typical Envelope | Basis |
|---|---|---|
| Fast hash embedding (`hash_embed_fnv`, tokenize + FNV) | ~2 μs | ledger, 2026-07-04 |
| Fast model embedding (potion-128M, short query) | ~0.1 ms | receipt, 2026-09-03 (p50 0.10 ms, p95 0.17 ms) |
| Quality model embedding (MiniLM, short query) | ~5 ms | receipt, 2026-09-03 (p50 5.1 ms, p95 6.1 ms); at index time both tiers together cost ≈16 ms per document |
| Vector search (fast tier, top-10; 1K and 10K docs) | ~0.1 ms / ~0.3 ms | receipt, 2026-09-03 (p50 0.07 ms on 1K docs; p50 0.29 ms on 10K docs from `library-two-tier-latency-10k-20260903-thinkstation1.json`, where INITIAL is p50 1.0 ms, REFINED delivery p50 7.6 ms / p99 11.0 ms, and indexing 10,000 docs / 6.5 MB costs 190 s, 16.8 ms per document for both tiers, with 5.4 MB fast, 7.9 MB quality and 91 MB lexical artifacts) |
| Lexical search (Quill, 1K docs) | ~0.2 ms | receipt, 2026-09-03 (p50 0.23 ms, p95 0.38 ms) |
| RRF fusion (1,000 + 1,000 candidates) | ~23 μs | ledger, 2026-07-04 |
| Phase 1 initial delivery (library `TwoTierSearcher`, hybrid Quill + potion, warm) | `< 1 ms` | receipt, 2026-09-03 (p50 0.40 ms, p95 0.58 ms, p99 2.4 ms) against the `< 15 ms` target; the `fsfs` in-process path measured 18–19 ms on a 65-file corpus on 2026-09-01 and is not yet receipted |
| Phase 2 refined delivery (library `TwoTierSearcher`, INITIAL + REFINED) | `~6 ms` | receipt, 2026-09-03 (p50 5.5 ms, p95 6.8 ms, p99 7.8 ms over the 40 of 50 queries that refined; the 10 short-keyword queries were answered by the lexical arm alone) against the `~150 ms` target |
| Index build, both vector tiers + Quill (1,000 docs, 659 KB) | ~17 s | receipt, 2026-09-03 (17.2 s wall: 15.8 s embedding both tiers, 1.3 s Quill; artifacts 536 KB fast, 792 KB quality, 74 MB lexical; 1.29 GB RSS at the end) |
| `fsfs index` (1,000 files / 660 KB, both vector tiers + Quill + catalog) | ~14 s | product receipt, 2026-09-03 (14.1 s wall, 26.9 MB on disk) |
| Daemon-served `fsfs search` (warm query daemon, one request per connection, INITIAL + REFINED) | ~13 ms | product receipt, 2026-09-03 (p50 12.7 ms, p95 13.9 ms, p99 14.8 ms over 50 queries, 0 cache hits; `:ready` round trip 1.1 ms). Before the adaptive accept poll landed the same run measured p50 50 ms: the daemon slept 50 ms between empty accept polls. The receipt predates `ec85748b`, which removed a per-request re-hash of every lexical segment, a cost that grew with index size: on a 524-file code repository (80 MB lexical index), warm `fsfs serve` median went from 24.0 to 9.6 ms (not yet receipted) |
| Daemon-served `fsfs search --rerank` (cross-encoder over the refined head) | ~250–400 ms | product receipt, 2026-09-03 (p50 412 ms over 20 queries, all applied, with the host at a 15-minute load of 63; an earlier run of the same lane at load 9 measured p50 233 ms, p95 320 ms: the int8 cross-encoder is CPU-bound and shares the box). Those documents were short synthetic prose: on BEIR SciFact abstracts (2026-09-22, limit 10) the default 300 ms deadline expired on every query, and with `rerank_timeout_ms = 60000` a served request took p50 554 ms, p95 722 ms |
| Watch mode: file written → ingested into both tiers (`fsfs index --watch`) | ~0.7 s | product receipt, 2026-09-03 (20 files written one at a time: event-to-applied p50 725 ms, p95 848 ms, max 886 ms = the 500 ms debounce plus p50 224 ms ingest; all 20 searchable from a fresh process after the watcher's graceful exit; host-pressure sampling pinned for the measurement, since a saturated host pauses the watcher by design) |
| Cold process start (`fsfs search` without a running daemon, INITIAL + REFINED) | ~0.75 s | product measurement, 2026-09-23 (0.75 s median of 7 on a 56-file corpus, receipted models, 0.83 GB peak RSS; the same protocol measured 2.25 s and 1.40 GB before the compact Unigram tokenizer and the parallel matrix read, and the 2026-09-03 receipt 3.3–3.6 s, when building the 500,353-piece potion vocabulary dominated) |

What changes the envelope the most:
- query class and candidate budget
- corpus size and document length distribution
- enabled features (`lexical`, `rerank`, `ann`)
- model tier selection and cache state

## Failure Modes and Degradation Behavior

The engine is intentionally designed to degrade gracefully:

| Condition | Behavior | What Caller Sees |
|---|---|---|
| Quality refinement timeout | Phase 2 aborts safely | `SearchPhase::RefinementFailed { error: SearchTimeout, ... }` |
| Quality embedder errors | Initial results preserved | `SearchPhase::RefinementFailed { ... }` |
| `fast_only=true` | Skip quality phase by design | only `Initial` phase + `skip_reason="fast_only"` |
| No quality embedder configured | Skip quality phase | only `Initial` phase + `skip_reason="no_quality_embedder"` |
| `fsfs` query over 4,096 characters, or holding a control character | cut to its first 4,096 characters; control characters read as spaces | every phase, on the cleaned query (payload `query` shows it) |
| `fsfs` query the planner reads as low-signal (punctuation, no words) | lexical-biased, no refinement | only `Initial` phase + `skip_reason="query_low_confidence"` |
| Fast embedder fails but lexical succeeds | lexical-only fallback | valid `Initial` results from lexical path |
| Fast embedder fails and no lexical fallback | hard failure | search returns error |
| Lexical backend failure | semantic continues | search continues without lexical contribution |

When an executed semantic tier classifies an empty result, `fsfs search
--format json` reports the reason in `data.zero_signal`. A quality-only search
of a freshly created empty index returns `hits: []` and
`"zero_signal":{"quality":["zerosignal.state.newly_created_empty"]}`.
Expanded queries can report several distinct codes per tier. An unusable
vector generation also reports a recovery plan for the affected tier.
With `--limit 0`, each executed semantic tier reports
`zerosignal.request.zero_k`, including with `--expand`. A requested reranker
scores zero documents and returns no document paths in its score list.
Zero-limit, fast-only and lexical-only searches skip loading the cross-encoder,
even when reranking is enabled.

Practical implication: phase-1 UX can still stay responsive even when higher-cost
quality paths fail.

The shipping `fsfs` CLI applies a stricter mode contract than the reusable
fallback-capable library primitive: `Full` and `FastOnly` require an admitted
vector generation and matching real fast embedder before Initial is emitted.
Only explicitly selected `LexicalOnly` bypasses that readiness boundary. A
quality-tier failure remains progressive and emits actionable
`RefinementFailed` output while preserving the admitted Initial results.

## Production Deployment Checklist

Use this as a pragmatic hardening pass before rollout:

1. Pin explicit feature set (`semantic`, `hybrid`, `full`, etc.) and toolchain.
2. Decide runtime mode per environment (`fast_only` in latency-critical paths, full two-tier where quality matters).
3. Set `FRANKENSEARCH_MODEL_DIR` to a stable writable path with enough disk.
4. Enable structured logs/metrics (`FRANKENSEARCH_LOG`) and capture phase timings.
5. Run quality gates: `scripts/quality-gate.sh` (or `dsr quality --tool frankensearch`), which covers
   - `cargo fmt --check`
   - `cargo check --workspace --all-targets`
   - `cargo clippy --workspace --all-targets -- -D warnings`
   - `cargo test --locked --workspace --tests --exclude frankensearch-quill-gauntlet --exclude frankensearch-fsfs` and `cargo test --locked -p frankensearch-fsfs --tests`
   - downloader/hosted-API proxy tests and Clippy with `--features download,api`, plus installer contract checks
   - the Quill native witness against real Quill and pinned Tantivy, plus its oracle-validator negatives
   - the real-model quick-start lane and the executable quick-start gate against the built binary
6. Run benchmark and quality harnesses on representative corpora before release.
7. Validate degradation behavior by intentionally forcing quality timeout/failure.
8. For large corpora, evaluate ANN thresholding and memory budget explicitly.
9. Keep reproducible artifacts for before/after tuning comparisons.

## Crates.io Publishing

Publication runs on a real host with configured Cargo registry credentials.
GitHub Actions does not publish this repository. The two release lines are
versioned independently. The November 21, 2026 release published
[**fsfs 1.13.0**](https://github.com/Dicklesworthstone/frankensearch/releases/tag/v1.13.0)
and the [**frankensearch 0.8.0**](https://crates.io/crates/frankensearch/0.8.0)
crate family, including [**frankensearch-fsfs 1.13.0**](https://crates.io/crates/frankensearch-fsfs/1.13.0).
The `v1.13.0` and `crates-v0.8.0` tags both point to `d1b9da15`.
Later fixes on main require a source build until the next corresponding release.
On December 14 GitHub shipped [fsfs 1.13.1](https://github.com/Dicklesworthstone/frankensearch/releases/tag/v1.13.1)
at `8bb81d0c`. The [December 15 inventory](#choose-the-right-build) distinguishes
those signed binaries from the November crates. The [packaging contract](docs/fsfs-packaging-release-install-contract.md)
records which targets were exercised.
The [changelog](CHANGELOG.md) lists every member, source revision and semantic
index rebuild requirement. A crate publication or git tag does not establish
cross-platform binary qualification.

Run `scripts/check_crates_publish_contract.sh --mode gate --scope workspace`
against the clean intended revision and the live registry. Build-verify every
package archive and complete the workspace publish dry run before uploading:

```bash
cargo publish --locked --workspace --dry-run \
  --exclude optimize-params --exclude frankensearch-quill-gauntlet
cargo publish --locked --workspace \
  --exclude optimize-params --exclude frankensearch-quill-gauntlet
```

Cargo publishes in dependency order and waits for registry availability. Verify
the public archive checksums and source revisions, then run consumers without
workspace paths or source replacement. An occupied version is not evidence
that the intended source was published; verify it before reusing it. Crate-bundle
GitHub releases must not replace the binary release as GitHub's latest release,
because the installer and updater use that endpoint.

## Quality Gate (dsr, not GitHub Actions)

GitHub Actions is not used as a gate for this repository: every CI workflow under
`.github/workflows/` is disabled (owner decision 2026-09-01). The one active workflow,
`quill-gh51-landing.yml`, runs only on manual dispatch and gates nothing. The gate that must pass
before any release lives in the repository and runs on a real host. On that
host, use an `fsfs` built from the checkout to provision its registered models.

```bash
set -e
export QUALITY_GATE_MODEL_DIR=/absolute/path/to/model-cache
export FRANKENSEARCH_MODEL_DIR="$QUALITY_GATE_MODEL_DIR"
for model in potion-multilingual-128m all-minilm-l6-v2 \
             all-minilm-l6-v2-native paraphrase-multilingual-minilm-l12-v2; do
    fsfs download-models "$model"
    fsfs download-models "$model" --verify --offline
done
export FSFS_UPGRADE_REUSE_PREVIOUS_BINARY=/absolute/path/to/previous/fsfs
dsr quality --tool frankensearch
```

To run the repository checks directly, use `scripts/quality-gate.sh` with
the same environment. DSR also runs the configured packaging checks.

The full `e2e` stage runs the two-executable upgrade-reuse regression. Supply a
previous `fsfs` built from a different source revision with the same registered
producer protocols and indexing contract in `FSFS_UPGRADE_REUSE_PREVIOUS_BINARY`
(an absolute path), and retain its source and SHA-256
receipt. The test requires a different executable hash and exercises compatible
reuse, default cold rebuilding, and independent source, producer, and artifact drift.
The stage also exercises real-model recovery through `fsfs recover` and
`fsfs-recover`. It checks quality-only rebuild and resume, and receipt-directed
hybrid restoration followed by a fresh search with the source files unavailable.
It also checks that `fsfs search --recover-source` preserves the selection on an
empty preview and replays the original filtered stream after recovery.

Select stages with `QUALITY_GATE_STAGES=fmt,check,clippy,tests`. The full Linux
CLI suite uses all four models above. `scripts/rch-ensure-deps.sh --models-only`
provisions the bundled Potion and ONNX MiniLM files. The native quality and
multilingual search cases also need their respective model files. With weights
already installed, run just the offline verification for each model in the
selected cache. For development, `QUALITY_GATE_ALLOW_MODEL_SKIP=1` lets the
`e2e` stage skip when either base model directory is absent. With both present,
the stage runs its full suite. Releases require all four models on Linux and
use `dsr` or the documented real-host build and publication commands.
`docs/fsfs-packaging-release-install-contract.md` and
`docs/crates-publishing-contract.md` are the authoritative recipes.

The default `proxy` stage explicitly enables both `download` and `api`, because
workspace defaults and the facade's `hybrid` profile do not enable hosted APIs.
It runs the embed crate's unit, integration and doctests, including real
CONNECT/SOCKS/TLS transport and credential-isolation regressions. The `installer`
stage runs the existing installer contract checker (requires Python `jsonschema`),
including proxy-environment propagation, fail-closed Minisign verification and
regressions for the staged DSR artifact validator. Before publication, run that
checker's `--mode dsr-release` against the actual artifact directory with the
proposed version, exact source revision and real Minisign verifier; the packaging
contract below documents its arguments. Historical release-schema fixtures alone
do not validate the staged files.
These source checks do not replace tests of the exact packaged binaries on their
declared platforms or native Apple Silicon qualification.

The default `quill` stage runs the existing native engine witness and all tests
beside its independent oracle, plus the typed-query seed and replay regressions.
It inventories the complete all-feature gauntlet
and checks executed names and terminal counts against that inventory. The
90-second execution budget excludes compilation; missing Tantivy, ignored
required tests, an empty selection, timeout or incomplete output fails the stage.
This is bounded native correctness coverage, not full Quill conformance or a
performance verdict.

Before releasing changes to Quill, its analyzer/contracts or the gauntlet, also
run the complete default and all-feature nonignored suites on the validation host:

```bash
QUALITY_GATE_STAGES=quill-full scripts/quality-gate.sh
# When changing the bounded driver or its selection, prove its failure paths:
QUALITY_GATE_STAGES=quill-probes scripts/quality-gate.sh
```

The full lane keeps the expensive evidence-assembly tests and their original
assertions. Existing ignored tests retain the nightly, isolated-process or
fixture-review prerequisites printed in the inventory; they are never counted
as passes. E6's scaled-corpus and real-model quality campaigns and the QG
performance ratchet remain separate requirements. A passing bounded lane does
not override a failing full lane.

## Troubleshooting by Symptom

| Symptom | Likely Cause | What To Check |
|---|---|---|
| Initial results are slow | Candidate budget too high, cold cache, oversized corpus | candidate multipliers, model cache warm-up, corpus and index size |
| No refined phase arrives | `fast_only` enabled, no quality embedder, timeout | `FRANKENSEARCH_FAST_ONLY`, quality model availability, `quality_timeout_ms` |
| `RefinementFailed` appears often | quality model unstable/slow, timeout budget too tight | model path/logs, timeout config, CPU contention |
| Results feel exact-match heavy | lexical overweight via candidate mix, weak semantic model tier | embedder stack selection, query class budgets, quality tier availability |
| Results feel semantically off | embedding model mismatch for corpus domain | switch model tier, tune blend weight, add rerank |
| Negation queries (`-term`) behave unexpectedly | missing text provider in convenience path | use `search_collect_with_text`/`search(...)` with text callback |
| Output parsing issues in automation | wrong format for downstream parser | use `--format jsonl` or `--format toon` consistently |
| High memory usage | large index + quality/rerank/ANN enabled | feature set, f16 defaults, ANN config, corpus scope |
| Legacy or foreign lexical layout detected at open | pre-flip Tantivy directory or damaged FSLX segment | rebuild-on-detect re-derives the Quill index from canonical storage; foreign layouts are typed errors, `fsfs doctor` reports the lexical subsystem |
| `fsfs doctor` reports `semantic.quality_generation` as a warning | quality model absent at index time, so the generation is fast-only | install and verify `all-minilm-l6-v2`, then re-index (Quick Start); searches stop at `INITIAL` until then |

## Sequence Diagram (Mermaid)

```mermaid
sequenceDiagram
    autonumber
    participant U as User/Caller
    participant S as TwoTierSearcher
    participant C as Canonicalizer+Parser
    participant F as Fast Embedder
    participant L as Lexical Backend
    participant V as Vector Index
    participant R as RRF Fusion
    participant Q as Quality Embedder
    participant B as Blend Stage
    participant X as Optional Reranker

    U->>S: search(query, k)
    S->>C: canonicalize + classify + parse
    par Fast semantic path
        S->>F: embed(query)
        F-->>S: fast query vector
        S->>V: search_fast(top_k * multiplier)
        V-->>S: semantic candidates
    and Lexical path (if enabled)
        S->>L: BM25 search(top_k * multiplier)
        L-->>S: lexical candidates
    end

    S->>R: fuse(lexical, semantic, rrf_k)
    R-->>S: initial ranked results
    S-->>U: SearchPhase::Initial

    alt fast_only OR no quality embedder
        S-->>U: done (initial only)
    else quality refinement enabled
        S->>Q: embed(query) with timeout
        alt quality success
            Q-->>S: quality query vector
            S->>V: quality_scores_for_indices(...)
            V-->>S: quality scores
            S->>B: blend(quality_weight)
            opt rerank feature enabled
                S->>X: rerank(top_n)
                X-->>S: reranked results
            end
            S-->>U: SearchPhase::Refined
        else quality timeout/failure
            S-->>U: SearchPhase::RefinementFailed
        end
    end
```

## Feature-Flag Decision Table

These are crate feature flags from `frankensearch/Cargo.toml`:

| Goal | Recommended Feature Set | Why |
|---|---|---|
| Fastest dev loop / CI smoke checks | `default` (`hash`) | zero model downloads, minimal deps |
| Better semantic quality without lexical | `semantic` | enables `hash + model2vec + fastembed` |
| Hybrid retrieval (semantic + BM25) | `hybrid` | adds the Quill BM25 lexical arm (the post-flip `lexical` default) on top of semantic recall |
| Persistent local indexing | `persistent` | `hybrid + storage` for durable metadata/queues |
| Durable + self-healing stack | `durable` | `persistent + durability` |
| Lexical-only library build | `quill` | pure-Rust Quill BM25 engine alone; since the flip, the `lexical` feature already selects Quill |
| Tantivy oracle/migration lane | `lexical-tantivy` | explicit Tantivy-backed lexical path; `cass-compat` aliases it for external CASS interop |
| Full capability surface | `full` | `durable + rerank + ann + download + graph + api` |
| Full stack + FTS5 storage backend | `full-fts5` | `full + fts5` for advanced local SQL FTS paths |

Quick examples:

```bash
# Hybrid local search library build
cargo build -p frankensearch --features hybrid

# Full stack with ANN + rerank + download
cargo build -p frankensearch --features full

# Full stack plus FTS5
cargo build -p frankensearch --features full-fts5
```

## Config Recipes

These recipes configure the `fsfs` CLI. Library callers configure their own
`TwoTierConfig`, which reads its quality budget from
`FRANKENSEARCH_QUALITY_TIMEOUT` when environment overrides are enabled.

### 1) Latency-First Profile

Best for interactive UX where fast first answer matters most.

```bash
export FRANKENSEARCH_FAST_ONLY=true
export FRANKENSEARCH_RRF_K=60
```

Operational effect:
- Returns `Initial` and skips quality refinement.

### 2) Quality-First Profile

Best for offline analysis, report generation, or high-precision ranking.

```bash
export FRANKENSEARCH_PRESSURE_PROFILE=performance
export FRANKENSEARCH_FAST_ONLY=false
export FRANKENSEARCH_QUALITY_WEIGHT=0.85
export FRANKENSEARCH_RRF_K=40
export FRANKENSEARCH_SEARCH_QUALITY_TIMEOUT_MS=1200
fsfs config get search.quality_timeout_ms --format json
```

Operational effect:
- Gives quality inference and retrieval up to 1,200 ms. The separate optional
  reranker uses `FRANKENSEARCH_RERANK_TIMEOUT_MS`.

### 3) Memory/CPU-Conservative Profile

Best for constrained laptops or multi-tenant CI hosts.

```bash
export FRANKENSEARCH_PRESSURE_PROFILE=strict
export FRANKENSEARCH_FAST_ONLY=true
```

Operational effect:
- Disables quality refinement and enables the strict pressure profile.

### Optional: `TwoTierConfig::optimized()` TOML Recipe

For library consumers using `TwoTierConfig::optimized()`, place a file at
`data/optimized_params.toml`:

```toml
quality_weight = 0.8
rrf_k = 50.0
candidate_multiplier = 4
quality_timeout_ms = 800
fast_only = false
explain = false
hnsw_ef_search = 100
hnsw_ef_construction = 200
hnsw_m = 16
hnsw_threshold = 50000
mrl_search_dims = 0
mrl_rescore_top_k = 30
```

Use this when you want deterministic, checked-in tuning presets instead of
host-specific env var drift.

## Reference Appendix

### Key Source Files

| Area | Source File | Purpose |
|---|---|---|
| Facade crate | [`frankensearch/src/lib.rs`](frankensearch/src/lib.rs) | Top-level public API surface and re-exports |
| Index build workflow | [`frankensearch/src/index_builder.rs`](frankensearch/src/index_builder.rs) | High-level corpus-to-index pipeline |
| Progressive orchestration | [`crates/frankensearch-fusion/src/searcher.rs`](crates/frankensearch-fusion/src/searcher.rs) | Phase 1/2 flow, fallback paths, telemetry |
| Rank fusion | [`crates/frankensearch-fusion/src/rrf.rs`](crates/frankensearch-fusion/src/rrf.rs) | Reciprocal Rank Fusion implementation |
| Two-tier blending | [`crates/frankensearch-fusion/src/blend.rs`](crates/frankensearch-fusion/src/blend.rs) | Fast/quality score normalization and blending |
| Two-tier index wrapper | [`crates/frankensearch-index/src/two_tier.rs`](crates/frankensearch-index/src/two_tier.rs) | Fast/quality index alignment and lookup |
| Top-k vector search | [`crates/frankensearch-index/src/search.rs`](crates/frankensearch-index/src/search.rs) | Heap-based top-k selection and scoring paths |
| On-disk vector format | [`crates/frankensearch-index/src/quantization.rs`](crates/frankensearch-index/src/quantization.rs) | FSVI quantization; mmap via [`mapped_file.rs`](crates/frankensearch-index/src/mapped_file.rs) |
| Core config knobs | [`crates/frankensearch-core/src/config.rs`](crates/frankensearch-core/src/config.rs) | `TwoTierConfig`, defaults, env overrides |
| Core result types | [`crates/frankensearch-core/src/types.rs`](crates/frankensearch-core/src/types.rs) | `SearchPhase`, `ScoredResult`, hit structs |
| Query classification | [`crates/frankensearch-core/src/query_class.rs`](crates/frankensearch-core/src/query_class.rs) | Query-type detection and adaptive budgets |
| Eval/statistics | [`crates/frankensearch-core/src/metrics_eval.rs`](crates/frankensearch-core/src/metrics_eval.rs) | nDCG/MRR/Recall/MAP + bootstrap helpers |
| Embedder auto-detect | [`crates/frankensearch-embed/src/auto_detect.rs`](crates/frankensearch-embed/src/auto_detect.rs) | Fast/quality model discovery and stack setup |
| Storage ingest/queue | [`crates/frankensearch-storage/src/pipeline.rs`](crates/frankensearch-storage/src/pipeline.rs) | Storage-backed ingestion, queue processing, embedding sinks |
| Durability repair layer | [`crates/frankensearch-durability/src/fsvi_protector.rs`](crates/frankensearch-durability/src/fsvi_protector.rs) | Protect/verify/repair flows for vector artifacts |
| FSFS CLI entry | [`crates/frankensearch-fsfs/src/lib.rs`](crates/frankensearch-fsfs/src/lib.rs) | Standalone CLI product wiring |
| FSFS runtime orchestration | [`crates/frankensearch-fsfs/src/runtime.rs`](crates/frankensearch-fsfs/src/runtime.rs) | Command dispatch, search/index execution, stream emission |
| Shared TUI shell | [`crates/frankensearch-tui/src/shell.rs`](crates/frankensearch-tui/src/shell.rs) | Reusable shell loop/navigation/overlay plumbing |
| Ops telemetry storage | [`crates/frankensearch-ops/src/storage.rs`](crates/frankensearch-ops/src/storage.rs) | Control-plane telemetry persistence/materialization |
| Native lexical engine | [`crates/frankensearch-quill/src/index.rs`](crates/frankensearch-quill/src/index.rs) | Quill index lifecycle: seal/flush, FSLX segments, MaxScore/block-max WAND clause thresholds |
| Quill query execution | [`crates/frankensearch-quill/src/argus.rs`](crates/frankensearch-quill/src/argus.rs) | BM25 query execution, sealed cursors, block-max pruning |
| Quill postings codec | [`crates/frankensearch-quill/src/quiver.rs`](crates/frankensearch-quill/src/quiver.rs) | Posting blocks and per-block block-max entries (`encode_with_block_max`) |
| Quill differential gauntlet | [`crates/frankensearch-quill-gauntlet/src/runner.rs`](crates/frankensearch-quill-gauntlet/src/runner.rs) | Conformance/perf witness certifying Quill against the pinned Tantivy oracle |

### Glossary

| Term | Meaning |
|---|---|
| Two-tier search | Progressive retrieval: fast initial pass, quality refinement pass |
| Phase 1 / `Initial` | First emitted result set, optimized for low latency |
| Phase 2 / `Refined` | Optional improved ranking after quality embedding |
| `RefinementFailed` | Graceful degradation event when Phase 2 errors/times out |
| RRF | Reciprocal Rank Fusion combining lexical + semantic rank lists |
| BM25 | Lexical ranking function used by the lexical backends (Quill and Tantivy) |
| FSLX | Quill's on-disk segment format: framed sections (TERMDICT, POSTINGS, POSITIONS, BLOCKMAX, DOCLEN, IDMAP, IDHASH) with reference validation |
| Delta segment | Quill lightweight segment carrying a generation's upserts/deletes against a base; visibility is delta-resolved at read time |
| Concat-merge | Quill segment merge mode that concatenates same-shape term streams without re-encoding (vs compacting tombstoned rows) |
| FSVI | On-disk vector index format used by frankensearch-index |
| `f16` quantization | Half-precision storage mode reducing memory footprint |
| `TwoTierIndex` | Wrapper over fast and optional quality vector indexes |
| `TwoTierSearcher` | Main orchestrator that runs retrieval/fusion/refinement |
| `TwoTierConfig` | Primary tuning config for latency/quality behavior |
| `TwoTierMetrics` | Per-search diagnostics (phase timings, candidate counts, skip reason) |
| `EmbedderStack` | Paired fast + optional quality embedder selection object |
| `Cx` | asupersync capability context passed into async operations |

### Knob Impact Matrix

| Knob | Where Set | Primary Impact | Increase Tends To | Decrease Tends To |
|---|---|---|---|---|
| `quality_weight` | `TwoTierConfig`, `FRANKENSEARCH_QUALITY_WEIGHT` | Blend balance | Favor quality-tier ranking signal | Favor fast-tier ranking signal |
| `rrf_k` | `TwoTierConfig`, `FRANKENSEARCH_RRF_K` | RRF rank sensitivity | Flatten rank differences across sources | Emphasize top ranks more strongly |
| `candidate_multiplier` | `TwoTierConfig` | Candidate pool size | Improve recall headroom, increase latency/work | Reduce latency/work, may reduce recall |
| `quality_timeout_ms` | CLI `--quality-timeout-ms` or `FRANKENSEARCH_SEARCH_QUALITY_TIMEOUT_MS`, library `TwoTierConfig` and `FRANKENSEARCH_QUALITY_TIMEOUT` | Quality budget | More chances to finish refinement | More `RefinementFailed` timeouts |
| `fast_only` | `TwoTierConfig`, `FRANKENSEARCH_FAST_ONLY` | Phase behavior | Skip Phase 2 entirely (`true`) | Enable Phase 2 when quality embedder exists (`false`) |
| `hnsw_threshold` | `TwoTierConfig`, `FRANKENSEARCH_HNSW_THRESHOLD` | ANN activation point | Use brute-force for more corpus sizes | Use ANN earlier for large corpora |
| `hnsw_ef_search` | `TwoTierConfig` | ANN query beam width | Better ANN recall, more latency | Lower latency, potentially lower recall |
| `mrl_search_dims` | `TwoTierConfig` | MRL scan dimensionality | Better first-pass quality, more compute | Faster first-pass, potentially less quality |
| `mrl_rescore_top_k` | `TwoTierConfig` | Full-dim rescore scope | Better refined ordering, more compute | Less compute, potentially weaker refinement |
| `lexical` feature | Cargo feature | Hybrid retrieval capability | Better exact-match precision and fallback paths | Semantic-only behavior |
| `rerank` feature | Cargo feature | Cross-encoder rerank | Better top-result precision, higher latency | Lower latency, less fine-grained top ordering |
| `ann` feature | Cargo feature | Approximate nearest-neighbor path | Better scale behavior at large corpus sizes | Simpler exact brute-force behavior |

## Why Not Just grep/ripgrep/ctags?

`grep`/`ripgrep`/`ctags` are excellent for exact text and symbol lookup. `frankensearch` solves a different problem: semantic intent search over mixed corpora.

| Tool | Strong At | Limitation vs frankensearch |
|---|---|---|
| `grep` | exact substrings | no semantic similarity |
| `ripgrep` | very fast regex search | no embedding-based recall |
| `ctags` | symbol navigation | not document-level semantic ranking |
| `frankensearch/fsfs` | hybrid semantic + lexical, progressive refinement | higher complexity/runtime footprint |

Use both: keep `rg` for exact matches and use `fsfs` for intent-level retrieval.

## FAQ

### Does it run fully local?
Yes. Search and indexing run on your machine. Network access supports model downloads, update checks, and optional online query expansion. With `fsfs search --expand`, the CLI sends query text to `api.anthropic.com` when `ANTHROPIC_API_KEY` is set, otherwise to `api.openai.com` when `OPENAI_API_KEY` is set. Offline searches and searches without a provider key use the original query. Documents and index contents stay local.

### Can I use only the library and skip `fsfs`?
Yes. Add `frankensearch` as a dependency and wire your own app/runtime.

### What if the quality model is unavailable?
Search still works using fast-tier and lexical paths; you get `RefinementFailed` or fast-only behavior.

### Which output format should agents use?
Use `jsonl` for streaming automation and `toon` if your downstream stack expects TOON semantics.
Add `--compact` to `fsfs search` for a smaller response. Hits include `id`
(the `R0`-style ID that `fsfs explain` takes), `doc`, `s` (retrieval score)
and `r` (zero-based rank). A snippet and line number appear when available
as `snip` and `line`.

In a source build, compact responses also preserve `data.quality_timeout`
when refinement times out. For a requested rerank, check
`data.rerank.status` and `data.rerank.reason_code`. Only scored hits get
a separate `rerank_score`. Compact output omits the rest of the candidate
list and raw logits. Use full JSON for these details or to inspect the
stage outcome on 1.13.1.

For progressive results in a source build, use `--stream --format jsonl`
or `--stream --format toon`. On a scored result frame, `rerank.score` is
the cross-encoder score and `rerank.original_rank` is the one-based
position before reranking. The retrieval score stays in `payload.item.score`.
If refinement times out, the progress frame includes `quality_timeout`
with the budget and observed time in milliseconds. See the
[streaming protocol](docs/fsfs-streaming-query-protocol-contract.md#phase-progress-reason-codes).

### Is this tied to Tokio?
No. Async/concurrency is built around `asupersync` and `Cx`.

## Contributing

Project policy is no direct external merges, but issues and PRs are still useful for bug reports and proposal clarity.

If you are working inside this repository as an internal/automation agent, run
the gate before every push (it wraps the individual commands below):

```bash
scripts/quality-gate.sh
# or the pieces it runs:
cargo fmt --check
cargo check --workspace --all-targets
cargo clippy --workspace --all-targets -- -D warnings
cargo test --locked --workspace --tests --exclude frankensearch-quill-gauntlet --exclude frankensearch-fsfs
cargo test --locked -p frankensearch-fsfs --tests
```

The real-model CLI lane also checks explicit native quality selection. Provision
`all-MiniLM-L6-v2-native` alongside the standard Potion and ONNX models before
running the gate. Its native test accepts `MINILM_FIXTURE_DIR`,
`POTION_FIXTURE_DIR`, and `FASTEMBED_MINILM_FIXTURE_DIR` for separate verified
fixture directories; absent or invalid fixtures fail the test.
To exercise an optimized executable through this lane, set `FSFS_E2E_BINARY`
to the absolute path of the release `fsfs` built from the source being checked.
The gate still builds and checks the workspace; its executable tests log the
selected binary explicitly.

Useful docs:
- `AGENTS.md`
- `docs/e2e-artifact-contract.md`
- `docs/dependency-semantics-policy.md`
- `docs/planning/UPGRADE_LOG.md` — upgrade history (relocated from repo root)
- `docs/planning/BRIDGE_PLAN_2026-09-02.md` — the gap-closing plan from the 2026-09 reality check (what is left between the README and the code, per goal)

## License

MIT License (with OpenAI/Anthropic Rider). See `LICENSE`.
