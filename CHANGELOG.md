# Changelog

## [Unreleased]

## [1.13.1] - 2026-12-14

### Added

- Native authority rescans accept a complete document inventory through
  `authority-update --replace-source` or a granted warm update's `documents`
  array. Omitted IDs are removed, unchanged content reuses its stored vectors,
  and metadata can change without embedding again. Partial-quality generations
  retain their surviving covered IDs and admit new IDs to the fast tier.

### Changed

- `frankensearch-lexical` (and with it the facade's `lexical-tantivy` /
  `cass-compat` features) now uses Tantivy 0.27.0 instead of 0.26.2. Tantivy
  0.27.0 depends on `lru` 0.18, so the unsound `lru` 0.16.4
  (RUSTSEC-2026-0253) is no longer in the dependency graph. The lexical crate
  needed no source changes. Tantivy's index format version is still 7, so
  existing indexes open without a rebuild. Tantivy 0.27.0 sums a multi-term
  OR query's per-term scores in clause order after one term runs out of
  postings (0.26.x reordered them), so such scores can change by one unit in
  the last place of the f32 and exact ties can reorder; `field:*` now parses
  as an existence query instead of an error. The Quill gauntlet's oracle
  dependency contract moves to v14, its QG-1 incumbent screen schema to v7,
  and the language contract to 1.0.5; earlier records stay decode-only.
- Quill (the default lexical backend) keeps matching Tantivy's score bits
  under 0.27.0, so its scores move the same way. An OR query now adds
  per-term scores in clause order after a term runs out of postings when it
  is counted, nested, has an exclusion, or has a clause that is not a single
  term (an unfielded term searched across several fields is such a clause).
  A ranked query made only of four or more required single-field terms adds
  them one at a time from the rarest term. Either can change a score by one
  unit in the last place of the f32 and reorder exact ties. A ranked OR of
  single-field terms is unchanged.

### Fixed

- **Semantic indexes survive the certified 1.12-to-1.13 adapter upgrade
  ([#78](https://github.com/Dicklesworthstone/frankensearch/issues/78)).**
  Search, watch and both legacy and complete-generation appends admit the
  registered 0.4.0 embedding producer only when its complete historical
  identity matches the active 0.5.0 adapter's unchanged space, protocol,
  numeric profile and golden certificate. This covers Potion 128M, base 8M
  and base 32M, plus the registered MiniLM, Snowflake and Nomic FastEmbed
  adapters. Existing vector bytes and producer revisions are preserved;
  compatible appends do not require replaying the corpus. Unknown revisions
  and changed models or execution contracts remain rejected, and producer or
  generation changes during a batch still prevent publication.
  An incompatible stored producer now reports a producer-revision mismatch
  with a direct full-reindex recovery action, without exposing provider-owned
  error details or claiming that the embedding space necessarily changed.
- The legacy WAL compactor now releases publication exclusion while idle,
  allowing ordinary writers to append without stopping it. A distinct
  lifetime lock retains single-compactor ownership and correct stop/uninstall
  coordination; contended maintenance retries without losing pending work.
- Complete-generation daemon I/O ticks now yield control before repeating an
  overdue turn, keeping pending request polling bounded and preserving prompt
  shutdown, disconnection and deadline checks after synchronous work.
- The legacy WAL compaction daemon now merges records already pending at
  startup in both vector tiers. It checks repair sidecars and opens both
  pending WALs before merging either tier, repairs recoverable vector damage,
  and reports failed maintenance instead of silently reaching an idle exit.
  Starting it again with no queued work leaves the index and sidecars intact.
- Native authority quality backfill and partial-coverage updates can validate
  an unpublished candidate's authenticated retrieval policies and bounded
  stored source through the public preview API. This connects the hybrid CLI's
  existing publication checks without bypassing them.
- Incremental vector appends now validate the existing WAL header and roll
  back failed writes or durability barriers before releasing the writer lock.
  A failed rollback blocks further mutations on that handle until reopening
  performs recovery, so a later successful append cannot disappear behind a
  torn batch. Header mismatches preserve the original bytes, and ordinary
  appends do not rescan the log.
- Bare relative vector-index paths now sync the current directory correctly
  when publishing an index or creating, rewriting, compacting and removing its
  WAL sidecar.
- Federated search now retains request-scoped metadata observations across a
  shard deadline and rechecks its last published phase before using it as a
  fallback. A result rejected by a later metadata lookup cannot reappear when
  unfinished refinement is dropped. Valid partial answers still count toward
  the response floor, while revoked phases count as timed out and cancellation
  remains terminal.
- Synchronous hybrid filtering now preserves newly resolved metadata and
  refills eligible lexical, fast and quality candidates after later metadata
  rejects earlier hits. Progressive refinement also revalidates its retained
  fast window. Exhausted semantic pools retain a typed zero-signal reason,
  and repeatedly changing predicates cannot cause an endless refill loop.
- Native HNSW refresh now reuses graph topology across logical deletion and
  restoration when retained document identities and persisted vectors match.
  Fast and quality tiers bind reused graphs to fresh owner receipts, including
  the new live document set, while retained readers keep their previous view.
  Vector edits and physically removed rows still require rebuilding.
- Federated search now reports a shard's quality-refinement failure even when
  the shard retains valid Initial results or later completes reranking. Those
  hits still count toward the minimum-response requirement, while coverage
  remains incomplete. Quality-stage timeouts and federation deadlines retain
  distinct diagnostics. Coverage and failure logs expose stable error codes
  instead of formatting provider bodies, queries, credentials or paths.
- Native two-tier hybrid refinement now completes each retrieved candidate's
  scores against both retained owners before blending. A document below one
  tier's top-k cutoff receives its actual score, including zero, rather than an
  incorrect single-tier weight. Independent candidate discovery, true missing
  or tombstoned coverage, original bound query responses, and physical row
  provenance are preserved on direct and blocking-pool requests.
  Streamed and sharded refinement use the same complete evidence, preserving
  lazy quality inference, retrieved candidate counts, and per-tier shard/row
  coordinates.
- Storage-backed embedding writes now revalidate their exact queue attempt and
  input revision after acquiring the sink's writer lock. A delayed stale worker
  cannot overwrite a newer serialized publication in the memory or fsfs live
  vector sink. Cancellation observed after a synchronous write also leaves the
  claim unfinished, without claiming rollback of already-written vector bytes.
  Custom `EmbeddingVectorSink` implementations now receive a
  `ClaimedEmbeddingWrite` and must use its guarded callback under their writer
  lock; catalog completion remains a separate guarded operation.

## [1.13.0] — 2026-11-21

Qualified multi-platform release of `fsfs 1.13.0` and the `frankensearch 0.8.0`
workspace crate family (`frankensearch-core` / `durability` / `embed` / `index`
/ `lexical` / `quill` / `fusion` / `storage` / `tui` / `ops` `0.5.0`,
`frankensearch-rerank` `0.6.0`, `frankensearch` `0.8.0`, `frankensearch-fsfs`
`1.13.0`).

**Upgrade notice, corrected after release ([#78](https://github.com/Dicklesworthstone/frankensearch/issues/78)).**
The published 1.13.0 binary rejects semantic indexes built by 1.12.x because
the embedding adapter package changed from 0.4.0 to 0.5.0, even where the
model, embedding space and golden vectors are unchanged. With that binary,
rebuild from the original source using
`fsfs index <source-dir> --index-dir <index-dir> --full`; consumers that supply
documents only through `append-batch` must replay their documents into a
rebuilt index. Installing the same model again does not change the stored
producer revision. The compatibility admission described under **Unreleased**
removes this rebuild requirement for the specifically certified predecessor
adapters; it is not included in the original 1.13.0 release archives.

### Highlights

- **Source-root preservation & absolute delete paths (#75, #76):** Ordinary
  `fsfs index` refuses replacing an existing index from a different source root
  unless `--full`/`--force` is given. `fsfs delete` resolves absolute paths and
  `--prefix` selectors against the recorded source root and live document
  identities across fast, quality, and Quill arms.
- **Warm `--fast-only` answer-cache replay without reloading weights (#73):**
  Artifact-verified producer admission replays valid cached answers without
  loading Model2Vec weights while preserving fail-closed rejection on missing,
  changed, or corrupted producers.
- **Accented Latin CASS queries (inspired by #74):** Both `frankensearch-quill`
  and `frankensearch-lexical` reuse the complete indexing analyzer for accented
  Latin words, phrases, and prefixes on existing CASS indexes without reindexing.
- **Discovery root exclusions & watcher recovery (#72):** Component exclusion
  rules apply at and below the configured discovery root rather than rejecting
  roots beneath excluded parent directories; filesystem notification overflows
  trigger authoritative reconciliation.
- **Outbound HTTP/HTTPS/SOCKS5 proxy policy (#70):** Model downloads and hosted
  API calls honor `HTTPS_PROXY`, `ALL_PROXY`, and `NO_PROXY` (with lowercase
  precedence, redirect re-evaluation, and credential-safe errors).
- **Signed installer verification:** `install.sh --verify` authenticates
  `.minisig` release signatures with the pinned repository public key before
  extraction or execution.
- **Quill 0.5.0 sealing & producer metadata (#68):** Reduces peak sealing memory
  and derives durable producer versions directly from Cargo metadata.
- **Standalone quality indexes & metadata filtering:** Direct quality-only async
  search (`search_quality_only_collect`) and standalone quality CLI indexing/watch,
  plus synchronous metadata-filter enforcement and duplicate-refill fixes.
- **Dependencies:** Upgraded FrankenSQLite family to `0.5.0` (eliminating the
  duplicate Asupersync 0.5 runtime), refreshed 130+ semver-compatible lockfile
  crates, updated `arc-swap` `1.9.5`, `zeroize` `1.9.2`, and dev-dep
  `jsonschema` `0.62.0`, while preserving `asupersync 0.6.2` (`default-features
  = false`), zero forbidden async runtimes, and `cargo audit` 0 vulnerabilities.

### fsfs 1.13.0 — Search accented Latin words in existing CASS indexes (#548)

- Reuse the complete indexing analyzer before Unicode case conversion or
  canonicalization in both lexical adapters. Existing accented Latin words
  become searchable without changing durable tokenization or schema identity.
- Require adjacent, ordered fragments in one title/content field for recovered
  bare words and quoted phrases. Preserve raw decomposed spelling and do not
  manufacture CJK bigrams across discarded accented characters.
- Refuse an entire Boolean expression if a required operand cannot be indexed
  or uses an unsupported affected wildcard. Negation and OR cannot turn
  refusal into broad retrieval. Only blank/whitespace input intentionally
  browses; empty quotes, star-only and operator-only input match nothing.
- Expand affected prefixes in the full title/content term dictionaries with
  positional matching, including singleton fragments, long explicit prefixes
  and deep-body matches. Restore bare-word implicit prefixes at 2–20 original
  Unicode scalar values while keeping quoted operands exact.
- Include every prefix completion up to 1,024 terms per field and leaf; refuse
  the whole query at 1,025 instead of silently truncating results. Preserve the
  default parser's separate 50-term contract, bounded work admission, shared
  document-frequency statistics and Tantivy's monotone phrase scorer wrapper.
- Add real-index negative regressions for displaced/reversed/cross-field and
  decomposed fragments, case mappings, CJK, unsupported operands and durable
  reopening. Add an opt-in streamed 100k/1m-document scaling probe; native
  execution and timings still require a working qualification environment.
- Expose an explicit `cass::legacy_v9` schema/identity/projection contract for
  compatible adoption of the new engine by released CASS indexes. Add durable
  reopen/upsert/delete regressions; upstream v10 defaults remain unchanged.
- Add complete-prefix, merge-boundary, pagination/count and overflow-refusal
  regressions for both backends. Native test qualification remains blocked:
  the host killed `asupersync` compilation in both test and library checks.

### fsfs 1.13.0 — Recover watcher changes after notification overflow

- Honor filesystem backend rescan flags even when the notification has no paths
  or would otherwise be filtered as an access event. Kernel queue overflow now
  schedules the existing authoritative reconciliation instead of silently losing
  source changes.
- Preserve reconciliation work across pressure pauses and invalidate older scan
  acknowledgements when a new overflow occurs. Normal attached file events keep
  their existing debounce and ingestion behavior.
- Add deterministic regressions for notification loss and recovery of missed
  creates, updates and deletes while retaining descendant exclusions.

### fsfs 1.13.0 — Complete discovery root handling (#72)

- Normalize relative and parent-component discovery roots before admission and
  watch registration, preserving the final symlink for the existing follow
  policy. A `..` suffix no longer brings unrelated excluded ancestors back into
  the selected root's scope; the root's own name remains subject to exclusions.
- Carry the resolved root into orchestration events, keeping watcher admission
  and utility scoring within the selected scope while retaining custom path
  exclusions, descendant exclusions and mount restrictions.
- Extend regressions for relative CLI roots, absolute watcher events and
  complete-search startup beneath excluded temporary-directory ancestors.

### fsfs 1.13.0 — Signed installer and proxy qualification (2026-11-04)

- Installer `--verify` authenticates the established `.minisig` release
  signature with the repository's pinned public key. It now requires Minisign
  and a valid signature before extracting or executing the candidate; missing
  signatures or verifier tools fail closed. Explicit and automatic source
  builds cannot bypass a requested release signature check. Ordinary installs
  retain mandatory SHA-256 checks, and verified installs retain rollback.
- Archive extraction keeps the installing user's ownership instead of restoring
  release-builder IDs, allowing authentic release archives to install in root
  user namespaces without privileged ownership changes.
- The existing packaging checker gains an explicit staged DSR release mode for
  the delivered default/lite matrix and Minisign format. It checks the exact
  upload inventory, hashes, signatures, source and capability metadata, aliases
  and archive contents. Historical fixtures remain separate, and neither path
  substitutes for executable platform qualification.
- The same checker now accepts an explicit SHA-256-pinned `fsfs` executable for
  real CONNECT/SOCKS5 wire, environment precedence, nonmatching `NO_PROXY`,
  authentication-refusal and untrusted-origin/proxy TLS checks. An explicit live
  provisioning mode forwards end-to-end HTTPS, checks the complete pinned
  Potion 8M bundle, checks matching `NO_PROXY` bypass and verifies warm offline
  replay. It retains bounded,
  credential-redacted evidence; its fixture tests are not candidate-binary
  qualification or proof of direct-egress isolation.
- The existing quality gate now includes downloader and hosted-API proxy tests
  together, optional-feature Clippy checks, and installer contract regressions.
  Added real-socket TLS cases assert authenticated SOCKS5/`socks5h` hostname
  forwarding, successful HTTPS transfers and rejected origin certificates.
  Their execution remains unqualified: both the stock compiler and a scoped
  diagnostic compiler attempt stopped in `asupersync` before tests ran.
- These are source changes under qualification. No new release, artifact
  signature or native Apple Silicon qualification is announced by this entry.

### fsfs 1.13.0 — Share native batches across daemon clients (2026-11-04)

- Warm queries execute against owned reader snapshots rather than holding the
  shared search-state lock throughout inference. Both the legacy socket path
  and the default complete-generation daemon can submit concurrent queries
  to the existing native embedding coalescer.
- Daemon-owned dispatch keeps one client's disconnect or deadline from owning
  sibling inference. Actual model work retains the existing bounded worker
  pool. Successful model/cache updates are fenced by the admitted generation;
  failed admission retains typed protocol refusals.
- Concurrent daemon requests use a cancellation-aware 2 ms collection window;
  solo daemon queries and one-shot searches keep zero batching timer delay.
- The complete-generation daemon drives up to eight searches while retaining
  the existing nine-connection total bound, strict shutdown decoding, request
  budgets and pinned generation readers. Batch debug events expose actual
  `coalesced_batch_size` and oldest-input `wait_micros`.
- These source changes are under qualification. This entry makes no binary
  release, throughput improvement or latency guarantee.

### fsfs 1.13.0 — Qualify outbound proxy policy (#70, #71; 2026-11-03)

- Model downloads and hosted embedding API requests share the proxy resolver
  based on [tkfor21's reference contribution](https://github.com/Dicklesworthstone/frankensearch/pull/71).
  Environment-based selection is the default. HTTP, HTTPS and SOCKS5 proxies
  are supported; both SOCKS5 URL spellings resolve destination names at the proxy.
- Lowercase variables take precedence, uppercase `HTTP_PROXY` is ignored,
  and `NO_PROXY` supports host/domain, port and literal-IP CIDR bypasses.
  Library callers can explicitly disable proxies or pin a proxy URL. See
  [Network proxies](README.md#network-proxies) for examples and exact rules.
- Downloads reevaluate routing at redirects and reject HTTPS downgrades;
  hosted API redirects stay on the same origin. Proxy authentication and
  transport failures remain credential-safe. Network waits, body inactivity,
  caller deadlines and cancellation retain their bounded failure paths.
- Selected proxy environment values that are not valid Unicode fail closed
  without retry backoff instead of being treated as unset. An invalid required
  proxy must not fall through to a lower-priority proxy or a direct connection.
- These are source changes under qualification. The published `v1.12.3`
  binaries predate them; this entry does not announce a binary or crate release.

### fsfs 1.13.0 — Preserve deferred quality inputs through updates (2026-11-03)

- `append-batch` and retained mixed batches preserve the latest exact embedding
  inputs when a generation already has pending quality work. Replacements,
  additions, deletion and compaction keep that work recoverable after source
  files move. Explicit `index --complete-quality` builds the surviving quality
  tier while preserving fast vectors and existing reader generations.
- Pending updates bind their retained canonical text and revisions separately
  from filesystem source checkpoints. Completion still requires the original
  quality producer and rejects damaged or missing inputs. Clearing forced
  deferral leaves pending work for explicit completion.
- Deleting the last pending document clears its debt while preserving the
  producer choice for later appends. Empty compaction carries that choice;
  new semantic input can still complete with the original quality producer.
- Stores first indexed from an empty corpus under forced deferral also retain
  the producer choice. Later appends keep exact quality inputs and can complete
  with the original producer, including after empty compaction or source loss.
- Complete-generation watching under forced quality deferral uses the existing
  retained mixed-batch writer for supported bounded edits with a registered
  quality producer. Those edits preserve the latest owed quality inputs instead
  of returning to the full index builder. Lexical-only indexes, other forced
  modes and unsupported source changes retain their existing fallback behavior.

### fsfs 1.13.0 — Quill 0.5.0 producer metadata (#68, 2026-10-28)

- Quill derives its durable producer version from Cargo's package metadata
  during constant evaluation. Invalid or unrepresentable version components
  fail the build. The existing semver assertion and every historical manifest
  golden image remain enforced; durable format versions are unchanged.
- Successor manifests refresh the producer version during ordinary
  publication, compaction, concatenation merge, and quarantine recovery.
  No-op maintenance, retained snapshots, and exact-byte durability repair
  preserve historical metadata and bytes.
- The corrected hotfix source is
  `2767eef0aff05ecbda1604debe48e4ff7959b9bb`, following
  `150c159460d94ca3f304afc156ffc0dcb539483a` and derived from the preserved
  `7307e621b429f92f816db67390a7352bd3599b37` release preparation with only
  `keeper.rs` changed. The validated sealing implementation remains `scribe.rs`
  blob `caf92bc19e4277786a1f1fb82171036e19bc07af`.
- Correctly stamped 0.5.0 output has new producer metadata and corresponding
  segment identities/checksums. The sealing optimization's byte-identity
  evidence applies to equal explicit input metadata. Full package
  qualification, publication, registry-artifact verification, and CASS's
  dependency uptake remain pending.

### fsfs 1.13.0 — Honor configured models and offline acquisition (2026-10-24)

- First-run consent now selects the configured fast producer and enabled
  quality producer, including Potion 8M/32M and the registered ONNX/native
  quality alternatives. It adds the supported MS MARCO reranker only when
  requested. Unsupported backends fail before consent, and disabled quality
  tiers require no quality download. The full build's bare download command
  retains its bulk catalog behavior.
- Quality selection, acquisition, and loading share an exact model registry.
  Unknown active selections fail early; missing or corrupt Nomic/Snowflake
  artifacts cannot silently select a cached MiniLM. Quality identities also
  bind persisted answers and daemon policies, with new protocol versions.
- `download-models --offline` reuses verified installations and supports local
  listing and verification. Acquisition and forced replacement fail before
  staging or network access, preserving existing artifacts and integrity errors.
- Explicit remote-provider settings cannot bypass registered local selection
  through cached answers or native/opt-in loaders. Typed errors preserve offline
  policy without exposing environment values; ordinary API keys do not select a
  provider.
- Regressions cover configured first-run manifests, disabled quality,
  exact producer identities, offline acquisition refusal, and cache/daemon
  policy separation. The real-model CLI qualification includes MiniLM controls
  alongside missing/corrupt Nomic and verified offline cache reuse.

### fsfs 1.13.0 — Bind warm search to the selected fast model (2026-10-24)

- Persisted search answers, daemon socket selection, and daemon policy
  attestations now include the canonical configured fast model. Switching
  between Potion 128M, 8M, and 32M cannot replay a previous producer's cached
  answer before model/index compatibility checks. Unknown or malformed fast
  model selections are rejected before a warm cache or daemon can answer.
- The registered producer fingerprint includes the frozen Potion 8M and 32M
  contracts. Cache and serve protocol versions advance; retained responses
  without the required fast-model identity cannot satisfy the new policy.
- Embedder admission now uses the caller's cancellation context, including
  retained-generation recovery. This removes a test-only context constructor
  from the production build and prevents cancellation from falling back to
  uncancelled direct inference admission.
- Regressions cover cache and socket separation, canonical aliases, missing
  or mismatched daemon attestations, and persisted-cache refusal. The existing
  real-model CLI qualification also covers changing fast models after warming
  both direct cached search and a progressive daemon.

### fsfs 1.13.0 — Qualified first-run model downloads (#67, 2026-10-23)

- Fresh interactive setup and bulk downloads exclude the unqualified
  `flashrank-nano` entry. The default catalog retains the pinned, verified
  `ms-marco-minilm-l-6-v2` bundle used by the native reranker. First-run setup
  now shares the download command's model resolver (including native-only
  configuration) and checks manifest validity and production readiness before
  offering consent. Download verification and atomic promotion remain enforced.
- FlashRank remains visible as unavailable in `download-models --list`;
  explicit requests still fail closed and name the supported MS MARCO alternative.
  Its metadata now identifies the actual `prithivida/flashrank` repository,
  `ms-marco-TinyBERT-L-2-v2.zip`, the `CC-BY-SA-4.0` model license, and a
  3,421,983-byte archive instead of an Apache-2.0, zero-byte flat ONNX bundle.
- Upstream metadata was checked at revision
  `858a1ac046a05663a35367eac852d7f76feeefdd`: the
  [model card](https://huggingface.co/prithivida/flashrank/blob/858a1ac046a05663a35367eac852d7f76feeefdd/README.md)
  declares the license, and the
  [LFS pointer](https://huggingface.co/prithivida/flashrank/raw/858a1ac046a05663a35367eac852d7f76feeefdd/ms-marco-TinyBERT-L-2-v2.zip)
  records SHA-256
  `752eddf1c5ece3c5e6115e9ab52eb3b16436bbf9b3a091cbb62b5b8eadc47105`.
  This is upstream archive metadata, not qualification of extracted model
  files. The manifest checksum remains unverified: secure archive extraction
  and compatible two-layer ONNX inference must be qualified before acquisition
  can be enabled. The current native reranker consumes six-layer safetensors.
- Regressions cover default catalog readiness, first-run pre-consent selection,
  CLI refusal of unavailable models, and rejection of unpinned, unverified,
  corrupted, or truncated artifacts.

### fsfs 1.13.0 — Quill bounds term streams before merge (2026-10-12)

- Native concat admission also respects the existing POSTINGS, POSITIONS and
  TERMDICT reader limits. A common term, fragmented posting stream or growing
  term dictionary can no longer pass metadata-size planning and then exceed
  those limits after the merge has copied its payloads.
- The existing dictionary validation pass caches source term counts, key
  lengths, reference lengths and per-term bounds. POSITIONS needs only each
  referenced four-byte directory header; payload validation remains lazy.
  Candidate checks use prefix sums and account for directory and metadata vint
  growth without decoding posting frequencies, positions or stored values.
- Oversized runs use the existing bounded-group planner and publication path.
  Conservative bounds may retain additional segments; all durable formats and
  reader ceilings remain unchanged. Synthetic boundary regressions and small
  canonical encoder comparisons cover the added admission calculations.

### fsfs 1.13.0 — Quill compaction preserves writer state (2026-10-12)

- Compaction refuses active published Delta epochs before changing authority.
  Previously, compacting a tombstoned sealed segment could discard searchable
  Delta rows from the composite snapshot. The original epoch remains visible
  and can be sealed before retrying compaction.
- A successful compaction advances the writer's next seal sequence beyond its
  replacement segments, so subsequent ingest can commit without reopening the
  index. Removing every segment preserves the writer's consumed sequence.
- Seal-sequence exhaustion is checked before compaction publishes a successor,
  preserving the previous authority when no next ingest sequence can be
  represented. Ineligible policy-boundary cases remain ordinary no-ops.

### fsfs 1.13.0 — Quill large-index merge admission (#66, 2026-10-12)

- Quill checks projected DOCLEN, STOREDMETA and IDMAP layouts before concat
  merge verifies sources, reads posting streams or creates output artifacts.
  Native writers use actual section lengths and account for dense columns
  across document-ID gaps and physical rows hidden by tombstones, with
  additional IDHASH and NUMERIC resource bounds. Manifest-only planners retain
  the conservative complete-file bound when section metadata is unavailable.
- Bulk-load completion partitions oversized candidates into consecutive
  compatible groups and retains singleton segments. Ordinary tier and session
  maintenance skip candidates that cannot fit the existing format and continue
  looking for eligible runs. Each published group uses the existing MANIFEST
  protocol; interrupted bulk completion remains resumable.
- Automatic merge identities include the output's encoded creation timestamp,
  allowing a later retry to choose a fresh identity when an earlier attempt
  installed an output but did not publish its MANIFEST.
- Existing FSLX and MANIFEST formats are unchanged. Large indexes can remain
  distributed across multiple searchable segments without a wider offset
  format or an index rebuild. Explicit oversized concat requests return
  `OutputTooLarge` during preflight. Fixes
  [#66](https://github.com/Dicklesworthstone/frankensearch/issues/66).

All notable changes to [frankensearch](https://github.com/Dicklesworthstone/frankensearch) are documented here.

Entries correspond to [GitHub Releases](https://github.com/Dicklesworthstone/frankensearch/releases) unless noted otherwise. Tags that share a commit with another release are called out explicitly. Each entry links to representative commits using full commit URLs.

Release history through [v1.10.0](https://github.com/Dicklesworthstone/frankensearch/releases/tag/v1.10.0) and the [0.5.0 crate bundle](https://github.com/Dicklesworthstone/frankensearch/releases/tag/crates-v0.5.0), published 2026-09-08. All 13 crate versions are also published on crates.io. The latest update covers every landed commit from v1.9.1 through v1.10.0 using git diffs, release metadata and checked-in Beads; see [research coverage](CHANGELOG_RESEARCH.md). Earlier history is preserved. **v1.4.1 and v1.4.2 are git tags with no GitHub Release.**

Scope window: the release reconstruction covers v1.9.1 → v1.10.0 and their 2026-09-08 publication records. The subsequent-change inventory covers Quill fixes, warm-daemon streaming, model-receipt reuse, executable acceptance, the GH #43/#46 indexing and loader work, and dependency qualification through 2026-09-13 (UTC). The 0.6.0 library family was published to crates.io on September 12; its plain git tag is not a GitHub Release, and the next fsfs binary release remains pending.

A September 15 supplement covers installer profile switching, offline verification,
and default-model provisioning. September 16 qualification confirms the native
F32 MiniLM repair on ARM64 macOS with the existing certificate unchanged.
A September 17 supplement records lexical-flush retry and resume-ordering fixes
and FrankenSQLite 0.4.4 adoption. Both previously failing SQLite corruption
regressions now pass; combined-source and rebuilt-artifact qualification remain pending.

A September 20 supplement below separates changes landed after the 0.6.1
publication from that immutable crate release. Cross-platform binaries and
complete release qualification remain pending.

The September 21 supplement records executable complete-generation integration,
live replacement-generation watching, Unix-socket serving, and reloadable default
configuration files. These changes remain unreleased.

### Published fsfs 1.12.1 / frankensearch 0.7.1 (2026-10-03)

[fsfs v1.12.1](https://github.com/Dicklesworthstone/frankensearch/releases/tag/v1.12.1)
and all thirteen crates.io packages are published from
[`d1cb86e1`](https://github.com/Dicklesworthstone/frankensearch/commit/d1cb86e1848309fe39fb7c8c4c4d7356ebd878aa).
The [0.7.1 crate bundle](https://github.com/Dicklesworthstone/frankensearch/releases/tag/crates-v0.7.1)
contains the unchanged registry archives; its heterogeneous package versions and
SHA-256 digests are recorded in the embedded manifest. The binary release
retains GitHub's latest-release routing. Earlier preparation statements below
record their original qualification boundary.

- The six published binary profiles are GNU x86-64 Full, macOS ARM64 Full,
  Linux x86-64/ARM64 musl Lite, and macOS x86-64/ARM64 Lite. Signed checksums,
  archive metadata and signatures cover the published payloads. The actual GNU
  Full binary requires **glibc 2.43**, matching the previous Full
  release’s declared floor; compatibility with older glibc remains unqualified (#62). Static
  musl Lite provides lexical search without the semantic model loaders.
- Current-source default workspace tests passed: **9,707 passed, zero failed,
  100 ignored**. Strict default/Lite Clippy, the portable descriptor tests,
  real-model integration, and all ten supported packaged facade feature
  configurations passed. Workspace all-features was not run because of the
  optional Git-only HNSW A/B dependency (#63). Supplemental full Quill tooling
  qualification is separate from these results.
- Tests against the public signed Full binary passed for fresh curl|bash
  installation, real semantic queries with eighteen validator negative
  controls, installer upgrade from 1.10.0, and the actual `fsfs update` upgrade
  from 1.10.0 with the previous binary preserved as a verified backup.
- The generated ACFS FrankenSearch module and its stock installer/security
  helpers passed in a fresh Ubuntu 24.04 container against the public signed
  musl Lite artifact. Its installed binary hash matched the release metadata.
  This qualifies that module's lexical route, not the complete ACFS bootstrap
  or Full semantic search. The existing installer checksum is unchanged.
- The optional unpublished Quill fuzz-harness probe hit its existing two-second
  rendezvous deadline under concurrent execution. The unchanged exact serial
  test subsequently passed; that does not erase the original failing probe
  receipt. The timing limitation remains tracked in
  [#65](https://github.com/Dicklesworthstone/frankensearch/issues/65).
- Bound-response identity, phase/cache admission, cancellation and recovery
  protections have named passing tests. Ordinary warmed/in-flight advertised
  embedder-metadata drift remains unqualified and tracked in
  [#55](https://github.com/Dicklesworthstone/frankensearch/issues/55).
  The original WAL cold/warm survivor regression is covered; rejection of every
  immediately preceding forwarded-reply and progressive-wrapper wire version
  is not established by the current negative controls (#54).

### Release-preparation limitations (2026-10-03)

- Native Darwin compilation exposed an unreleased complete-daemon client
  regression: Apple platforms do not provide Rustix's socket creation flags.
  The client now sets close-on-exec and nonblocking flags on its owned Apple
  descriptor before connecting; other platforms retain atomic flag creation.
  A real descriptor test checks both flags. See
  [#64](https://github.com/Dicklesworthstone/frankensearch/issues/64).
  The unpublished v1.12.0 and crates-v0.7.0 candidate tags remain unchanged;
  the repaired candidate is fsfs 1.12.1 / frankensearch 0.7.1.
- The optional HNSW A/B development feature requires a separately prepared
  pinned Git checkout that is absent from a fresh Cargo home. The workspace
  all-features build stops during that source attestation, so its tests were
  not run. This feature is not enabled by the released binary profiles or
  supported facade bundles; their qualification remains separate. Reproducible
  A/B dependency preparation is tracked in
  [#63](https://github.com/Dicklesworthstone/frankensearch/issues/63).
- Dependency preparation advances FastEmbed to 7.1.0, FrankenSQLite to 0.4.7,
  and the development JSON Schema validator to 0.58.5. The FastEmbed dependency
  revision participates in producer identity, so an index produced by the
  previous adapter requires fresh admission or rebuilding. Model artifacts,
  sequence policies, and existing numerical certificates remain unchanged;
  actual runtime qualification remains required.
- GNU full compatibility with glibc 2.28 remains unqualified. The previous
  v1.10.0 GNU full metadata already declares a 2.43 floor; the current prebuilt
  ONNX Runtime archive has unresolved libc symbols introduced after 2.28.
  These observations do not measure the next binary's final floor. A pinned
  compatible runtime build and exact model admission are tracked in
  [#62](https://github.com/Dicklesworthstone/frankensearch/issues/62).
- FrankenTUI remains on the compatible published 0.7.0 family. The attempted
  0.9.0 upgrade fails actual workspace check and strict Clippy because it removes
  the backend presenter API used by fsfs. The preceding 0.8.0 family is not
  published. Migrating the terminal session to the separate presentation API is
  tracked in [#61](https://github.com/Dicklesworthstone/frankensearch/issues/61).
- The opt-in complete-generation layout can admit a reader without a retention
  pin when the reader lacks write permission. A separately writable owner may
  then reclaim the reader's older generation after publishing replacements,
  making subsequent path-based reads unavailable. Ordinary writable pinned
  readers remain protected. This is a source-reviewed reader-availability
  limitation; no surviving-generation corruption or unique-source-data loss
  was established. See [#60](https://github.com/Dicklesworthstone/frankensearch/issues/60).
  A failed retention pass can also have reclaimed some older generations before
  returning an error; its current "every generation kept" diagnostic is overly
  broad. These limitations affect the optional complete-generation path.
- The facade's repository-README doctest include now stays inside the packaged
  crate. Cargo packages the authoritative workspace README through a separate
  link, while preserving the existing facade guide. Packaged doctest and source
  gates remain required before publication.

## Version Timeline

| Version | Kind | Date | Summary |
|---------|------|------|---------|
| [fsfs 1.13.0](https://github.com/Dicklesworthstone/frankensearch/releases/tag/v1.13.0) / [frankensearch 0.8.0](https://crates.io/crates/frankensearch/0.8.0) | GitHub and crates.io publication | release preparation | Complete-generation store becomes the default Linux layout with incremental watch and rerun reuse and cheaper rebuilds; Quill large-index merge admission, compaction, bulk-load and verify-once fixes plus durable producer metadata (#66, #68); signed-installer `--verify`, outbound proxy qualification and shared native daemon batching (#70, #71); configured-model and offline first-run acquisition (#67); accented-word and complete-prefix CASS search in both lexical adapters; a closed stdout reports `io_error` instead of panicking |
| frankensearch-quill 0.4.2 | Hotfix crate on frankensearch-quill 0.4.1 (branch `hotfix/quill-0.4.2-seal-one-copy`) | 2026-10-24 | Sealing a shard keeps one sorted copy of its token rows instead of three or four (GH #68). The seal used to copy every token row out of the accumulator, copy each parallel chunk again, build a scatter copy and an output copy per chunk, and merge the chunks into one more copy while they were all alive. Each chunk is now partitioned straight from the accumulator's columns and the chunks are never merged: the encoder reads a term's rows chunk by chunk. Sealed segments are byte-identical. On a 36M-token, 600k-term shard the seal's peak memory above its baseline fell from 1,317 MiB to about 770 MiB, with no slower wall time. frankensearch 0.7.1 already accepts quill `^0.4.0` |
| frankensearch-index 0.4.2 | Hotfix crate on frankensearch-index 0.4.1 (branch `hotfix/index-0.4.2-hnsw-sidecar-sync`, tag `frankensearch-index-v0.4.2`) | 2026-10-12 | On Windows, saving an HNSW graph no longer fails with "Access is denied". After dumping the graph and data sidecars, the save flushed them through read-only handles, and Windows' `FlushFileBuffers` needs write access, so every HNSW save failed there (in cass, `cass index --semantic --build-hnsw` exited 9; cass bead ujxiq). The sidecars are now flushed through write handles. Unix was unaffected. HNSW is behind the `ann` feature, which the default lib tests do not enable. frankensearch 0.7.1 already accepts index `^0.4.0` |
| frankensearch-quill 0.4.1 | Hotfix crate on frankensearch-quill 0.4.0 (branch `hotfix/quill-0.4.1-writer-verify-once`, tag `frankensearch-quill-v0.4.1`) | 2026-10-12 | A Quill writer verifies each segment once per admission step instead of again right after (main 178f4383, bd-dnqgr). Opening a writer kept no post-recovery snapshot, then the orphan witness and the garbage sweep each opened their own and the writer reopened once more: four full verifications on top of recovery's. The post-recovery snapshot is now the writer's view and both passes are judged against it. After a publication, the next snapshot reuses a segment the preflight verified only while the MANIFEST still binds it unchanged and its path names the same inode. A no-op `cass index` hashed the whole lexical index 7 times, 4 of them in one writer open (cass bead hfosx). frankensearch 0.7.1 already accepts quill `^0.4.0` |
| frankensearch-index 0.4.1 | Hotfix crate on frankensearch-index 0.4.0 (branch `hotfix/index-0.4.1-windows-replace`, tag `frankensearch-index-v0.4.1`) | 2026-10-10 | On Windows, installing an index file no longer fails with "Access is denied" while another process has that file open. `install_replacement`, the sealed FSVI v2 publish and the HNSW writes moved the staged file with tempfile's `persist` (`MoveFileExW`), which Windows refuses while any handle to the destination is open; a reader keeps the FSVI open, locked and mapped, so a search or TUI process made every install fail (cass bead if17v). They now rename with `std::fs::rename` (POSIX semantics on Windows), and an open reader keeps the generation it mapped, as on Unix. A new test that holds a reader across `install_replacement` fails on 0.4.0 on Windows. frankensearch 0.7.1 already accepts index `^0.4.0` |
| [fsfs 1.12.3](https://github.com/Dicklesworthstone/frankensearch/releases/tag/v1.12.3) / [frankensearch-tui 0.4.0](https://crates.io/crates/frankensearch-tui/0.4.0) | GitHub and crates.io publication | 2026-10-05 | Valid UTF-8 files no longer quarantined when the 8 KiB probe cuts a character (about two thirds of CJK documents over 8 KiB); warm daemon through a short private socket directory; FrankenTUI 0.9; complete-generation retention-race fixes |
| [fsfs 1.12.2](https://github.com/Dicklesworthstone/frankensearch/releases/tag/v1.12.2) | GitHub and crates.io publication (fsfs only) | 2026-10-05 | Lite builds index, watch and search by keyword; GNU binary built for glibc 2.39; TUI resize crash fixed; no 2 s wait for an unbindable daemon socket; read-only complete-generation readers keep their generation (#60); embedder identity rechecked around inference (#55) |
| [frankensearch 0.7.1](https://crates.io/crates/frankensearch/0.7.1) / [fsfs 1.12.1](https://github.com/Dicklesworthstone/frankensearch/releases/tag/v1.12.1) | GitHub and crates.io publication | 2026-10-03 | Minor release of all 13 crates plus the fsfs binary, including the Darwin daemon socket repair: progressive warm-daemon streaming, complete-generation CLI with bounded retention, CJK keyword bigrams, MiniLM at 256 tokens, contiguous Quill docids, watch/delete/append fixes, installer profile/offline fixes |
| frankensearch 0.6.1 | crates.io publication + `frankensearch-v0.6.1` git tag | 2026-09-19 | Native ANN over sealed source cohorts, progressive lazy reranking, optional Tantivy lexical arm, cancellation-safe embedding leases, NEON/x86 reranker bit parity, Windows publication leases |
| [frankensearch 0.6.0](https://crates.io/api/v1/crates/frankensearch/0.6.0) | crates.io publication + [git tag](https://github.com/Dicklesworthstone/frankensearch/tree/frankensearch-v0.6.0) | 2026-09-12 | Ten library crates share one source; Asupersync 0.5, FrankenSQLite 0.4, caller-owned shadow execution; no corresponding GitHub Release |
| [v1.10.0](https://github.com/Dicklesworthstone/frankensearch/releases/tag/v1.10.0) | Release | 2026-09-08 | Native multilingual search and semantic build profile, bounded caller-owned inference, operation-scoped durability locks, FrankenSQLite 0.3.18 |
| [crates-v0.5.0](https://github.com/Dicklesworthstone/frankensearch/releases/tag/crates-v0.5.0) | Library bundle | 2026-09-08 | All 13 publishable members and release evidence share v1.10.0 source; binary release retains latest routing |
| [v1.9.1](https://github.com/Dicklesworthstone/frankensearch/releases/tag/v1.9.1) | Release | 2026-09-07 | Self-update preserves Linux ABI and full/lite semantic capability |
| [crates-v0.4.3](https://github.com/Dicklesworthstone/frankensearch/releases/tag/crates-v0.4.3) | Library bundle | 2026-09-07 | All 13 publishable workspace members released to crates.io; same source commit as v1.9.1 |
| [v1.9.0](https://github.com/Dicklesworthstone/frankensearch/releases/tag/v1.9.0) | Release | 2026-09-07 | Native quality selection, verified producer identities, bounded refinement, reranking, watcher recovery, FrankenSQLite 0.3.17, and Quill garbage collection |
| [v1.8.0](https://github.com/Dicklesworthstone/frankensearch/releases/tag/v1.8.0) | Release | 2026-09-02 | Two-tier fsfs delivered end to end (quality generation at index time, REFINED phase); daemon lifetime and stop verb; append/delete/watch reach every arm; RaptorQ sidecars for both vector generations; dsr quality gate; crates.io 0.4.x patches (gh#416, gh#39, gh#40) |
| [v1.7.0](https://github.com/Dicklesworthstone/frankensearch/releases/tag/v1.7.0) | Release | 2026-08-23 | Registry refresh (FrankenSQLite 0.3.8, Asupersync 0.4.9, fastembed 6), hash-control fuse follow-through, Quill CASS ingest |
| [v1.6.0](https://github.com/Dicklesworthstone/frankensearch/releases/tag/v1.6.0) | Release | 2026-08-14 | Hash control no longer presented as semantic search |
| [v1.5.0](https://github.com/Dicklesworthstone/frankensearch/releases/tag/v1.5.0) | Release | 2026-08-05 | Multi-platform assets; remedy for #31 |
| [v1.4.3](https://github.com/Dicklesworthstone/frankensearch/releases/tag/v1.4.3) | Release | 2026-08-02 | First complete release since v1.2.5 |
| [v1.4.2](https://github.com/Dicklesworthstone/frankensearch/tree/v1.4.2) | Tag | 2026-08-02 | Windows/macOS installer fixes (no GitHub Release) |
| [v1.4.1](https://github.com/Dicklesworthstone/frankensearch/tree/v1.4.1) | Tag | 2026-08-02 | Replacement tag for empty v1.4.0 assets (no GitHub Release) |
| [v1.4.0](https://github.com/Dicklesworthstone/frankensearch/releases/tag/v1.4.0) | Release | 2026-07-30 | Quill + native rerank epoch |

---

## Changes since fsfs 1.10.0 / crates 0.5.0

Changes on `main` after the 2026-09-08 publication. Library changes through
[`dd093fb2`](https://github.com/Dicklesworthstone/frankensearch/commit/dd093fb230404ab08be2ed6f27776ed6c4796485)
are included in the September 12 crate publication described below. fsfs CLI
changes are available in the fsfs 1.11.0 crate; downloadable binaries remain at
1.10.0. Gauntlet and release-checker
changes describe repository tooling, not published library capabilities.
Library corrections through `7cc86150`, including the Potion dependency
identity repair below, are included in the September 19 publication.

The September 19 crate publication advances fsfs to **1.11.0**, the facade to **0.6.1**,
rerank to **0.4.1**, TUI and ops to **0.3.0**, and the other eight public
component crates to **0.3.1**. The binary release is pending. The embedder 0.3.1
adapter changes stored producer identity again; rebuild older semantic indexes.
Historical adapter identities remain rejected by strict admission, and the
0.3.0 Quill manifest wire fixture remains reproducible alongside 0.2.4 and 0.2.3.

### Added

- **Progressive search can reuse the warm fsfs daemon.** On Unix, `fsfs search --stream` now uses the daemon by default and accepts `--daemon`; `--no-daemon` retains direct execution. Previously, streaming bypassed the daemon and could not reuse its loaded models. The daemon now sends an attestation, Initial results, optional refinement, and a terminal frame as they become available. JSONL and TOON clients consume the same validated sequence, and complete cached replays are explicitly marked. Frames, queued bytes, retained cache entries and admitted clients are bounded; disconnects stop publication and drain owned inference. The legacy stdio response remains available. [Implementation](https://github.com/Dicklesworthstone/frankensearch/commit/35e8c2312e9c5529a929862f530bfcaafc8ff5d4); [completed workstream and validation](https://github.com/Dicklesworthstone/frankensearch/blob/462035f39d3c70f8705312b8ff7b88c5837b612f/.beads/issues.jsonl#L838) (`bd-fsfs-progressive-daemon-dq48i`).

- **`Model2VecEmbedder::load_shared` / `load_shared_with_name` reuse the process-wide instance ([#46](https://github.com/Dicklesworthstone/frankensearch/issues/46)).** While a caller retains the model, later loads in the same process reuse its parsed 500,353-piece Unigram tokenizer and 512 MB matrix. Artifact admission runs before cache lookup; replacing or rewriting model files invalidates the receipt and requires full hashing. A `Weak` cache releases the matrix when the last caller drops its `Arc`. `detect_fast_embedder` and lazy downloads use this path; the doctor loader probe reads the current disk artifacts independently. A new CLI process still pays the full load because Tokenizers 0.23 rebuilds its Unigram trie when deserializing. Published in `frankensearch-embed` 0.3.0, whose producer implementation revision also names 0.3.0.

### Changed

- **HTTP transport updates to ureq 3.4.2 and Rustls 0.23.45.** The Rustls update addresses [RUSTSEC-2026-0285](https://rustsec.org/advisories/RUSTSEC-2026-0285.html); ureq also updates redirect and connection handling. Verified HTTPS requests pass through the updated transport. Combined-source release checks remain pending; see the [upgrade log](docs/planning/UPGRADE_LOG.md).

- **FrankenTUI 0.7.0, wide 1.7.1, crc32fast 1.5.2, and TOML 1.1.6.** The terminal framework and configuration updates pass their affected consumer suites. The latest SIMD and checksum patches pass the index SIMD and WAL suites. These checks establish compatibility, not a measured speedup. Full release qualification remains pending; see the [upgrade log](docs/planning/UPGRADE_LOG.md).

- **Model producer identities name the updated Tokenizers and FastEmbed dependencies.** Tokenizers 0.23.2 and FastEmbed 6.0.3 passed the existing Potion, MiniLM, Snowflake, and Nomic conformance checks without changing their vector certificates. The subsequent FastEmbed 7.0.1 update also passes all three existing ONNX model certificates on Linux and native ARM64 macOS. Both platforms pass 126 manifest-history tests, with one existing ignore; Windows checks remain pending. Historical producer fingerprints remain covered. The corrected producer identities require rebuilding semantic indexes made by the prior producers. The initial Asupersync 0.4.11 attempt failed the caller-visible shadow latency guard; the published family subsequently moved to 0.5.0 with the shadow execution changes described below. Earlier dependency checks do not qualify that later combined graph. See the [dependency qualification record](docs/planning/UPGRADE_LOG.md).

- **Native HNSW persistence now records the source-row map.** Metadata format v7 binds graph origins to the physical vector rows and their source extent. Append preserves graph origins when sorted vector rows move, and refuses changed or deleted old vectors, duplicate IDs, and mismatched source maps with an explicit rebuild disposition. Old v6 sidecars require rebuilding. The validation still reads the full source, and loading/saving still processes the whole graph; this is not a constant-cost append claim. [Persistent mapping and append](https://github.com/Dicklesworthstone/frankensearch/commit/ecbc659815a418d44a9aad949b374ac7b0999f2b); [source-map refusal](https://github.com/Dicklesworthstone/frankensearch/commit/8f429d2ea204f18870705406ff19a69258dbfeff).

- **The published 0.3.0 embedder changes the stored producer revision.** Model2Vec first moved to adapter 0.2.7 during preparation; the final package bump also changes its implementation revision to 0.3.0. fsfs and strict library admission require that exact producer identity even when the embedding space and output certificate are unchanged. Rebuild indexes made by earlier producers, including 0.2.6 and 0.2.7, before using the new adapter. [Initial adapter change](https://github.com/Dicklesworthstone/frankensearch/commit/c92d193c0efcb445ca51863c7cbbb1acb50ef781); [published package bump](https://github.com/Dicklesworthstone/frankensearch/commit/347be73ebad6d0172df99ec78c394e2095ece8a4); [fsfs admission](https://github.com/Dicklesworthstone/frankensearch/blob/90e8fb147db19741c0f9205aa456d1e9b1362034/crates/frankensearch-fsfs/src/runtime.rs#L15409).

- **Native MiniLM producer identity also changes with Tokenizers 0.23.2.** The dependency protocol update changes the F32 native producer fingerprint while preserving its embedding space and numerical certificate. An earlier producer still requires explicit compatibility admission; strict fsfs admission requires rebuilding its semantic index. Historical and current fingerprints are pinned separately in the regression tests. [Protocol update](https://github.com/Dicklesworthstone/frankensearch/commit/520164439ff4cbc55573d1c79d2346e313fc778f); [historical identity regression](https://github.com/Dicklesworthstone/frankensearch/commit/9cd2b3652a9cca5ec74dde6c7cdcfe00b98bc646).

- **Model2Vec loading no longer holds the safetensors file and the decoded matrix at the same time ([#46](https://github.com/Dicklesworthstone/frankensearch/issues/46)).** The loader read the whole `model.safetensors` into a `Vec<u8>`, deserialized over that buffer and then materialised a second full `Vec<f32>` — two live copies of a half-gigabyte artifact. It now parses only the header, runs every admission check (receipt, dtype, 2-D shape, exact byte count, attested dimension, identity) against the shape that header reports, and only then streams the tensor into its final buffer in 1 MiB reads. Decoding is unchanged — the same little-endian `f32::from_le_bytes` over the same bytes in the same order — and a real-model regression asserts the streamed matrix is bit-identical to the previous whole-buffer decode, as are the embeddings it feeds. Measured on the registered `potion-multilingual-128M` (F32 `[500353, 256]`, 512,361,560 B), median of 9 runs on an otherwise idle host: peak RSS for one cold load 1,801,240,576 B → 1,288,880,128 B (**−512,360,448 B, −28.4%** — exactly one copy of the 512,361,472-byte tensor), page reclaims 112,001 → 80,792 (−27.9%), load-and-embed wall time 810 ms → 729 ms (−10.0%). The dtype is now checked outright rather than implied by a byte-count comparison, and a truncated, over-long or absurd-header artifact is refused by name.

- **Established daemon errors no longer silently replay a search in direct mode.** Policy, producer, generation and protocol disagreements are explicit failures; restart an incompatible daemon or select `--no-daemon`. Once Initial has been delivered, the client cannot replay it, switch generations or hide a failed terminal. Startup connection failure retains the existing direct fallback. [Implementation](https://github.com/Dicklesworthstone/frankensearch/commit/35e8c2312e9c5529a929862f530bfcaafc8ff5d4).
- **The normal real-host quality gate now executes Quill's native correctness witness.** Real Quill and pinned Tantivy tests, their oracle-validator negatives, and typed-query replay regressions run under a bounded execution budget, with nonzero counts checked against Cargo's inventory. Missing oracle support, timeout and incomplete output fail the stage. The complete gauntlet remains a separate required release/conformance lane; bounded success does not override its failures. [Gate and regressions](https://github.com/Dicklesworthstone/frankensearch/commit/820e83e1e6df618f3db7b655c55882d307fa89af).
- **The executable quickstart gate requires both search tiers and actual progressive results.** The Linux DSR lane builds and installs into a private root, checks executable byte identity, and requires ranked hybrid and vector-only results, Initial/Refined records, authoritative generation artifacts, and the model receipts actually admitted by the loaders. Eighteen failure controls cover model, result, generation, lifecycle and provenance failures. Supplied binaries retain an explicitly unknown source revision; the checker revision cannot qualify them as a source-bound release build. [Gate and receipt wiring](https://github.com/Dicklesworthstone/frankensearch/commit/3d1c2fddb09641153cc7d66a61f835751a4b1538); [isolated Cargo discovery](https://github.com/Dicklesworthstone/frankensearch/commit/8789e0449eb01e3e6250cc4358eef003366d4ff9).

### Fixed

- **PDF text extraction respects each page's font resources.** Updating `pdf-extract` to 0.12.1 prevents a reused font name such as `/F0` from carrying the previous page's Unicode mapping into the next page. The same two-page regression fails with the old dependency and passes with the update; the fsfs wrapper test is included in the pending combined-source gate.

- **Resumable lexical indexing preserves change-then-restore ordering.**
  Updating a document from A to B and back to A within one flush no longer
  mistakes the final A for an unchanged published row and leaves B indexed.
  Published content hashes authorize a skip only when that identifier has not
  already changed in the batch and the index has no pending writes. Clean,
  unchanged documents retain their published document IDs.
  [Implementation](https://github.com/Dicklesworthstone/frankensearch/commit/9135a6288be4bc340d4717618bede9d0b9031653).

- **Failed or cancelled lexical flushes retain their unacknowledged actions.**
  The Quill adapter previously removed the entire pending queue before awaiting
  backend writes. It now removes only the successfully acknowledged prefix,
  preserving the remaining order when a write fails or a suspended flush is
  dropped. Retries remain at-least-once, and successful trailing upserts still
  require the caller's commit; this queue is not a durable journal.
  [Implementation](https://github.com/Dicklesworthstone/frankensearch/commit/db13bc1c4391e62d5a81c35a2c2f3735c3c2c19a).

- **FrankenSQLite 0.4.4 includes the pending-freelist transaction and abandoned-page
  recovery fixes.** All twenty resolved SQLite packages now use 0.4.4, and all
  ten direct requirements enforce that minimum. The unchanged savepoint/growth
  and UNIQUE-index churn regressions pass against the published registry graph;
  both failed with the former 0.4.0 family plus pager 0.4.3. These focused results
  do not replace the pending fsfs and rebuilt-artifact release checks.
  [Dependency update](https://github.com/Dicklesworthstone/frankensearch/commit/e90b9e9b2edde2fb7eaea3a65c8baf7cbbc4fc9c);
  [qualification and historical failures](docs/planning/UPGRADE_LOG.md).

- **Embedded-model builds extract defaults in a child before loading inference models.**
  The first macOS ARM run previously retained the embedded weight pages after
  extraction and exceeded the default 2 GiB indexing memory limit. The CLI now
  waits for extraction and full verification to finish in a separate process;
  warm verified caches skip that process. Status and doctor remain observational,
  child failure propagates, and the memory limit is unchanged. Final platform
  qualification is pending. [Implementation](https://github.com/Dicklesworthstone/frankensearch/commit/304f13ecfd337de4a9bef3f081ca9d483ba34430).

- **Windows builds no longer import the Unix-only native terminal backend.**
  Unsupported native-terminal entry selects the existing ANSI rendering path.
  Platform-specific persistence and signal code is compiled only where used.
  Unsupported generation-root handles use private inhabited layouts, avoiding
  invalid references to empty enums while retaining `UnsupportedPlatform` errors.
  Unix directory syncing and memory advice retain their existing behavior;
  Windows no longer compiles their no-op wrappers.
  The release also advances Quill's explicit producer word to 0.3.1 and its
  current oracle/profile identities while preserving historical receipts and
  wire fixtures. [Platform and producer repairs](https://github.com/Dicklesworthstone/frankensearch/commit/304f13ecfd337de4a9bef3f081ca9d483ba34430).

- **Windows indexing acquires a real cross-process publication lease.** The
  previous non-Unix refusal prevented indexing even when the binary built and
  started successfully. Windows now uses kernel byte-range locking and retains
  root/lock handles that deny deletion and replacement. Five tests executed on
  Windows cover contention, release, fencing, and refused mutations, including
  a real child process. Cold indexing also succeeds. Unix locking is unchanged.
  Windows full archives require the Microsoft Visual C++ v14 x64 runtime and
  include DirectML beside the executable.
  [Publication repair](https://github.com/Dicklesworthstone/frankensearch/commit/54a6fdc80af048496be71f0f5cdadc52f4bdf002).

- **Windows ONNX models use measured Windows producer identities.** MiniLM,
  Snowflake Arctic S, and Nomic v1.5 now carry separately qualified Windows
  certificates instead of declaring Linux output bits. Actual Windows loader
  tests pass for all three models and reject historical and foreign-platform
  certificates. Existing Linux and macOS certificates are unchanged. Rebuild
  semantic indexes when moving between these platform-specific producers.

- **Reinstalling the same version honors the requested full/lite profile.**
  The installer stages and verifies the requested artifact instead of returning
  success based only on the incumbent's version. Version detection now matches
  the complete reported version, including the normal CLI annotation, rather
  than accepting a substring. Verification failures preserve the incumbent.
  [Profile and offline repair](https://github.com/Dicklesworthstone/frankensearch/commit/6d345be35ca48925c42a5c4ac8c54805cc19cca6).

- **Offline installation verifies cached models without downloading them.**
  Full installs explicitly provision and verify Potion and ONNX MiniLM, the two
  default search models. Optional catalog entries no longer trigger extra
  downloads or prevent an offline install with a valid default pair. Both model
  checks must succeed before replacing the binary; missing models fail closed.
  [Default-pair provisioning and regressions](https://github.com/Dicklesworthstone/frankensearch/commit/4d73425ae6238368017024ec234ba2dee6ee5325).

- **Installer replacement now requires the requested binary version and a recoverable incumbent.**
  A checksummed archive with the wrong version is rejected even without
  `--verify`. If the incumbent cannot be backed up, installation stops before
  replacement; a failed publication restores the backup. If restoration also
  fails, the installer retains the recovery copy and reports its path.
  Regression checks exercise wrong-version archives, backup failure, partial
  publication, and failed restoration.
  [Identity and rollback repair](https://github.com/Dicklesworthstone/frankensearch/commit/58a4fdd8fca04442649e2e0f3f5966a939ed847c);
  [recovery-copy retention](https://github.com/Dicklesworthstone/frankensearch/commit/6f374010534f2d410bc09f1852aef789bacbd913).

- **Native Int8 MiniLM passes its existing certificate on ARM64.** Fused vector
  exponential arithmetic on ARM changed attention values enough to reject the
  registered producer certificate. The corrected vector implementation preserves
  the validated x86 arithmetic order. Real-model checks now produce identical
  final embeddings on both architectures, with the original certificate and
  strict index admission retained. This fix remains unreleased; populated CASS
  consumer acceptance is still pending.
  [Implementation](https://github.com/Dicklesworthstone/frankensearch/commit/8020489d55e9e8dba770db20098fb5cf523d0802);
  [paired qualification evidence](docs/planning/UPGRADE_LOG.md).

- **Native F32 MiniLM now passes its existing certificate on ARM64 macOS ([#47](https://github.com/Dicklesworthstone/frankensearch/issues/47)).**
  The scalar exponential repair preserves the validated arithmetic order across
  x86 and ARM. Actual ARM execution passes the unchanged certificate, batching,
  and repeatability assertions; all 116 retained intermediate checkpoints match
  the Linux x86 candidate byte for byte. This establishes numerical correctness,
  not a performance improvement or completed downstream integration.
  [Scalar repair](https://github.com/Dicklesworthstone/frankensearch/commit/5953b314ffba14437fd5d5bf93d1f247f9fc7408);
  [qualification record](docs/planning/UPGRADE_LOG.md).

- **New Quill artifacts report the current engine version.** The 0.3.0 package had retained the 0.2.4 producer word in manifests, segment headers, and compaction identity inputs. The correction aligns that word with the crate version. The wire format is unchanged, and exact 0.2.4 and 0.2.3 manifest fixtures remain readable and byte-for-byte reproducible. This correction is not included in the September 12 crate archives. [Implementation and historical wire checks](https://github.com/Dicklesworthstone/frankensearch/commit/8738e50f888c49ceb69ba295b694355d662fede2).

- **Concurrent local anti-rollback publishers no longer expose an unfinished record.**
  Readers and competing publishers wait for the active writer's durability barrier,
  so same-base attempts produce one winner and typed conflicts. If a writer dies
  with a torn record, later operations still refuse the unresolved head. New root
  entries and completed records are synced before acknowledgement. This library
  correction follows the September 12 publication and remains unreleased.
  [Fix and cross-process regressions](https://github.com/Dicklesworthstone/frankensearch/commit/a4e86336761d982783ab0f4fec002cbbcee0e6bf).

- **Potion now identifies the SafeTensors version it actually uses.** The
  September 12 dependency update selected SafeTensors 0.8.0, but the published
  embedder's producer protocol still named 0.7.0. The corrected producer
  requires rebuilding indexes carrying that earlier identity, including those
  made with the published 0.3.0 adapter. Historical fingerprints and numerical
  certificates are unchanged; real-Potion certification and streamed decoding
  still pass. A fresh-process check now compares the declared protocol with
  Cargo.lock. [Repair and regressions](https://github.com/Dicklesworthstone/frankensearch/commit/b62074148d7fd38029818e638aa31f7699dc93fd).

- **Published Quill segment authentication streams from the same opened file that backs the mapping.** MANIFEST admission hashes the prefix in 16 KiB reads, then releases the file handle. A path rename cannot switch the bytes being authenticated, and malformed or truncated witnesses remain rejected. This avoids reading the witness through every mapped page while preserving the content check. [Implementation and descriptor/corruption regressions](https://github.com/Dicklesworthstone/frankensearch/commit/b51b46ab90142c35668a74e19afab88219eefb7e).

- **Quill preserves safe ingest leases across tier merges ([#41](https://github.com/Dicklesworthstone/frankensearch/issues/41)).** Concat no longer burns a continuous writer's unused lease tail when every shard's next ID is beyond all published segment intervals. The 192-document, one-commit-per-document regression now produces 3 segments instead of 24, with IDs 0–191 and each original document identity preserved. Cross-shard merges still retire leases when needed to prevent overlapping intervals. The hole-ratio guard is unchanged; fragmentation across separate writer sessions remains unresolved.

- **One-shot indexing observes shutdown and memory pressure ([#43](https://github.com/Dicklesworthstone/frankensearch/issues/43)).** Plain `fsfs index` now binds SIGINT/SIGTERM to cancellation and checks it during discovery, model loading, document batches and publication. A second SIGINT within three seconds forces exit 130. Reaching the configured RSS threshold stops further work with a typed error, and one-shot batches now honor `embedding_batch_size` instead of a fixed 256 documents. These are cooperative checks: a synchronous loader may exceed the memory threshold before returning. An interrupted generation can require a retry before search; retaining the previous complete generation remains unresolved, so #43 stays open. [Implementation and regressions](https://github.com/Dicklesworthstone/frankensearch/commit/90e8fb147db19741c0f9205aa456d1e9b1362034); [workstream](https://github.com/Dicklesworthstone/frankensearch/blob/00842910153e275632c1d4ca4a27ce13015e9a80/.beads/issues.jsonl#L978).

- **Registered FastEmbed loaders reuse valid model verification receipts.** They previously rehashed every artifact even when the authoritative receipt was valid. Receipt reuse now reaches the existing shared verifier; absent, stale or mismatched receipts still require full hashing, and execution-certificate checks remain mandatory. The real-model regression changes tokenizer bytes while restoring file size and modification time and requires hash rejection without rewriting the receipt. No latency improvement is claimed from this correctness work. [Implementation and regression](https://github.com/Dicklesworthstone/frankensearch/commit/3d1c2fddb09641153cc7d66a61f835751a4b1538).
- **Typed-query fuzz replays can be published and reopened successfully.** Atomic publication changes the file's change-time; the retained descriptor now accounts for that transition while still checking inode identity, the final directory entry and the original content digest. A staged rewrite remains rejected even if its modification time is restored. The fuzz seed multiplier also matches the existing schema-pinned mapping. [Publication repair](https://github.com/Dicklesworthstone/frankensearch/commit/802784a144a5270396ba3d945fe9fdadc825f7c0); [seed correction](https://github.com/Dicklesworthstone/frankensearch/commit/acee3572cbf8dfc592d7ee3454f4c6b4ea8351c9); [adversarial regression](https://github.com/Dicklesworthstone/frankensearch/commit/820e83e1e6df618f3db7b655c55882d307fa89af).
- **Quill: a failed replacement ingest can no longer be committed as a deletion ([#45](https://github.com/Dicklesworthstone/frankensearch/issues/45)).** `upsert` staged a tombstone for every identity the batch replaced and retained that proposal on the writer *before* batch admission ran and any row was accumulated. When the batch then failed — an admission refusal, a cancellation, a shard error partway through — the tombstone-only proposal survived, and the explicit `commit()` the retry guard demanded published it: a valid MANIFEST, every segment authenticating, serving none of the documents the batch meant to update (the engine half of cass#457). A failed replacement ingest now discards the whole scalar transaction — the proposal, any partially accumulated rows, and the retry guard — so the previous committed generation stays authoritative and the writer is left exactly as the caller found it. Regression tests cover the admission-refused shape, the cancelled-midway shape with real partial shard state, and the retry that follows.
- **Quill: publication gained a live-document floor ([#45](https://github.com/Dicklesworthstone/frankensearch/issues/45)).** `KeeperWriter::publish_with_intent` and `KeeperSnapshot::publish_owned_segments_with_intent` take a new `PublishIntent`; `validate_segment_transitions` refuses a `PreserveLiveDocuments` successor that would serve fewer live documents than the generation it replaces, with the new typed `KeeperError::LiveDocumentFloor` naming both generations and both counts. `commit`, upsert, Delta seals, bulk-load completion, tier merges and compaction publish with that intent; `delete_documents` and `delete_all` publish with `ExplicitDeletion` and are the explicit opt-in for a smaller generation (a full replace with fewer documents is `delete_all` followed by the new corpus). A `commit()` refused by the floor discards the unpublishable proposal instead of retaining it for a retry that could only fail again, so the writer stays usable. The raw `publish` / `publish_owned_segments` entry points keep their semantics: a proposal handed to them tombstone by tombstone is taken as the caller's explicit deletion intent. Reopening an already published pair is a shape check and never re-applies the floor, so a published `delete_all` still opens.
- **`frankensearch-quill` declares the asupersync floor it actually needs ([#44](https://github.com/Dicklesworthstone/frankensearch/issues/44)).** The initial fix raised the minimum from 0.4.4 to 0.4.10; the published Quill 0.3.0 family now requires 0.5.0. `Cx::is_cancelled`, the lock-free poll on the per-posting cancellation hot path, exists only from asupersync 0.4.10, so a consumer whose lockfile held 0.4.9 or below resolved the published 0.2.3 / 0.2.4 crates fine and then failed with three `E0599` errors from inside `index.rs` instead of a resolver error naming the requirement. `crates/frankensearch-quill/tests/asupersync_floor.rs` checks the declared requirement because a lockfile alone cannot catch an incorrect minimum.

### Known limitations

- **Populated CASS native-consumer acceptance remains pending ([#47](https://github.com/Dicklesworthstone/frankensearch/issues/47)).** The native F32 and Int8 certificate tests now pass on ARM64 macOS as well as Linux x86. Those producer checks do not establish the downstream CASS integration. Standard full binaries use ONNX quality embeddings by default, and the native loader continues to reject mismatched numerical output. [Qualification record](docs/planning/UPGRADE_LOG.md).

---

## fsfs 1.13.0 / frankensearch 0.8.0 — release preparation

**Index compatibility correction (#78).** The initial fsfs 1.13.0 binary rejected semantic indexes written by 1.12.3 because the embedded adapter package version changed from 0.4.0 to 0.5.0, despite identical registered embedding behavior. The corrected runtime admits the exact historical 0.4.0 producer fingerprints for the registered adapters listed under Unreleased after validating the active registered identity; existing vectors need not be re-embedded for this package-only upgrade. This fix is not included in the original 1.13.0 release archives. Unknown producers and changes to protocol, numeric profile, model artifacts or golden vectors remain rejected. Indexes produced with genuinely different embedding behavior still require `fsfs index --full` or a complete replay of the original documents. This is a specific compatibility exception, not a general bypass of producer verification.


These changes ship as frankensearch-fsfs 1.13.0, frankensearch 0.8.0 and frankensearch-rerank 0.6.0, with the other ten published library crates at 0.5.0. The narrative entries headed `fsfs 1.13.0` at the top of this file also ship in this release.

Library users: `bootstrap_catalog_schema`, `current_catalog_schema_version` and `cleanup_tombstones` take `fsqlite::AsyncConnection`, so callers must move to fsqlite 0.5 along with frankensearch-core 0.5.

Known issue: while `fsfs index --watch` runs on an index in the older on-disk layout, a search from another process can be refused until the watcher stops.

### Commits named in this release

- CASS search in both lexical adapters, described in the entry `Search accented Latin words in existing CASS indexes (#548)` above: [`b94e54c7`](https://github.com/Dicklesworthstone/frankensearch/commit/b94e54c73282dbd76befa33f5fac793f03b88e4d) "fix(cass): align accented queries with indexed tokens and bound normalization", [`c561521e`](https://github.com/Dicklesworthstone/frankensearch/commit/c561521e371d83fd56b5f848981c5ab69c891b32) "fix(cass): preserve analyzer positions and fail closed on invalid operands", [`d224e43f`](https://github.com/Dicklesworthstone/frankensearch/commit/d224e43fc76c4cd7bab543080200fa1dd850826e) "fix(cass): reject empty Boolean groups without weakening queries", [`b103f2ed`](https://github.com/Dicklesworthstone/frankensearch/commit/b103f2edb167d14e8eac9307a8b99432749acd10) "fix(cass): complete positional prefix retrieval on existing indexes" and [`75c07326`](https://github.com/Dicklesworthstone/frankensearch/commit/75c07326faf081ee7ad53b712d78bc99679ca579) "fix(cass): search complete fields for explicit ASCII prefixes", then [`dcca1816`](https://github.com/Dicklesworthstone/frankensearch/commit/dcca1816fece85f6841618060023779c275c4da9) "style(fusion,lexical,quill): rustfmt reflow only", [`d471485a`](https://github.com/Dicklesworthstone/frankensearch/commit/d471485a7c640e00873173706cca24f8d868214d) "test(lexical): order the last two cass_compat probe collectors by score" and [`56141d6b`](https://github.com/Dicklesworthstone/frankensearch/commit/56141d6b8419a48fb4d3d8fc416e2e0adcec7a57) "test(lexical): share the content prefix bound with the ASCII-prefix test".
- [`77ce1ddf`](https://github.com/Dicklesworthstone/frankensearch/commit/77ce1ddf8bfdf952aec325400f05ee5abfe673a1) "fix(fsfs): report a closed stdout as SearchError::Io instead of panicking or mislabelling it", described under Fixed below.
- [`67f946d1`](https://github.com/Dicklesworthstone/frankensearch/commit/67f946d1d335d5703f0c29312c221f6ba3367c01) "fix(fsfs): keep the retained-generation watch future off the caller's stack".
- [`17c0dd0e`](https://github.com/Dicklesworthstone/frankensearch/commit/17c0dd0eaf3b1d1bfa5c865693dc5920a8476c62) "test(fsfs): cover a concurrent quality search while the watcher holds the store".
- [`77bfcfc5`](https://github.com/Dicklesworthstone/frankensearch/commit/77bfcfc5bd0ca476e28a81362f37a3d2d07cbe94) "test(fsfs): release the KeyProbe hook's lock before running it".
- [`6bc2934c`](https://github.com/Dicklesworthstone/frankensearch/commit/6bc2934c7a52efd4c46630a8f0be1f9e0b94e9a4) "test(fsfs): drop the fmt::Write import 17c0dd0e left unused".
- [`17a85e28`](https://github.com/Dicklesworthstone/frankensearch/commit/17a85e28c49ae5740deb78c517304a8e0f479abc) "test(lexical): pin byte-level immutability of read-only open and search".
- [`0ae53a65`](https://github.com/Dicklesworthstone/frankensearch/commit/0ae53a65eba5d57da48037776501a91fbffdb12e) "deps: move the workspace to asupersync 0.6.2 and rustix =1.1.6".

### Version contracts

- The Quill gauntlet's oracle dependency contract moves to v13, which binds the frankensearch-lexical 0.5.0 wrapper to audit revision [`29b6abf8`](https://github.com/Dicklesworthstone/frankensearch/commit/29b6abf84f9ba81837128223c901e372943c8756), the FrankenSQLite 0.5.0 move, which moves the libc that lexical resolves to 0.2.191. The lexical crate diff from `29b6abf8` to this release changes only Cargo.toml's package version, and the Tantivy artifact (0.26.2) is unchanged. v12 remains archive-only.
- The built-in engine profile moves to v12 (quill 0.5.0, lexical 0.5.0) with v11's semantic contracts. v11 remains archive-only.
- The embed adapter release fixtures reconstruct the 0.4.0 adapter identity from 0.5.0, which changes only the adapters' package version.

### Added

- **A complete-generation search starts the store's warm daemon.** On the legacy layout a plain `fsfs search` starts a detached query daemon, so later searches skip model loading. The complete-generation layout only forwarded to a daemon someone had started by hand and otherwise searched in process every time. It now starts `fsfs daemon` for the store the same way (detached, 10-minute idle timeout) and forwards once it accepts. The first search runs in process while the daemon loads, and a daemon that exits early ends the wait at once. A named `--daemon-socket` with no daemon listening gets one started on it the same way, as on the legacy layout, but fails closed (never searching in process) if none comes up in time; `--no-daemon`, `--expand`, and a socket path too long to bind start nothing. The complete daemon refuses a search from a client whose configuration or protocol version differs from its own, and each refused request reset its idle timer, so after a config edit or an fsfs upgrade every plain search would have failed until someone stopped the old daemon; a plain search now stops that daemon and starts one like itself (searching in process meanwhile). A reply in another protocol version is now reported as `complete_generation.daemon_version` naming that version, instead of a generic identity mismatch. A named `--daemon-socket` still fails closed on a mismatch.
- **fsfs CLI append uses the bounded batch-ingestion pipeline.** `append-batch` now runs through the shared retained mutation pipeline instead of its own unbounded inference loop. It observes workload admission, pressure and cancellation, runs native bound inference in batches of at most 64 rows or 512 KiB, and enforces the shared 128 MiB staged-vector budget. The existing JSONL limits and the lexical/embedding text split are kept, live producer identities are rechecked before publication, and reuse witnesses for supplied opaque document bodies are invalidated ([`a3707e0c`](https://github.com/Dicklesworthstone/frankensearch/commit/a3707e0c54236d5545b0e42ede4b659700487ba3)).
- **Terminal search failures carry canonical recovery plans.** fsfs keeps the resolved request mode and recovery policy in an immutable search context and projects canonical diagnostic plans into direct CLI errors, JSONL and TOON preparation failures, runtime and retained-reader streams, and buffered or progressive daemon failures and admission refusals. Original public errors, exit status, terminal framing, query correlation and cancellation are preserved, and query, ordinary configuration and reranker failures get no semantic repair advice ([`422c0723`](https://github.com/Dicklesworthstone/frankensearch/commit/422c072381e582635453e2e0bb78993b105ccf6f)).
- **Quill batches are searchable immediately and commit durably.** Add-only visible ingestion for ordinary and schema-projected documents analyzes and validates each batch privately, then publishes one immutable Delta table while pinned readers keep their prior view. A commit, the cumulative Delta budget or the existing visibility-lag boundary seals all owned epochs through one MANIFEST, and an interrupted seal resumes without losing or replaying admitted rows. Duplicate IDs and mixed writer modes are rejected ([`29a0ebc6`](https://github.com/Dicklesworthstone/frankensearch/commit/29a0ebc6ead39cd06cc2e1f12120367c6837856b)).
- **Live source watching works in the default lexical mode, without models or configuration.** `fsfs live-search --watch-source` no longer requires `--hybrid`. Lexical watching indexes with the built-in discovery and privacy policies and lexical-only indexing, loads no configuration and resolves no embedding model, and after each publication emits the usual `fsfs.stream.live_search.v1` snapshot or delta, so created, changed and removed source files become visible. Both modes check the admitted generation ID and manifest digest against the watcher's receipt before output, need a finite update limit, stay offline and Unix-only, and can be combined with `--tui`. `--config` still requires `--hybrid` ([`36740363`](https://github.com/Dicklesworthstone/frankensearch/commit/367403636264c98b61fde9e8d6381b25ccb09413)).
- **Live search takes a fixed `--filter` scope.** `fsfs live-search --filter` uses the ordinary `fsfs search` grammar: `path:` or a bare path, `lang:` or `type:`, and `ext:` or `extension:`. Every path clause must match, and language, type and extension selections form one union. The expression is at most 64 KiB and is validated before configuration, models, sources or stores are opened, and repeated `--filter` flags are rejected. The scope stays fixed for the subscription and applies after every publication, in every hybrid phase and after `--tui` query edits; a file that leaves the scope is removed from the window. Lexical retrieval widens its candidate window until `--limit` is filled or the admitted corpus is exhausted, so a very selective scope can search the whole corpus. With `--watch-source`, the filter limits query results, not what is indexed. Library callers can set the scope with `FsfsRuntime::with_search_filter` ([`0598380d`](https://github.com/Dicklesworthstone/frankensearch/commit/0598380d15b6e92b7f68fec6c58a8126b92b4680)).
- **Native search enforces query exclusions across retained hybrid and keyword queries.** `-term`, `-"exact phrase"` and `NOT "exact phrase"`, also with single quotes and a case-insensitive `NOT`, constrain the whole query, including every Boolean branch, so an excluded document cannot be returned through its lexical or its vector score. The excluded IDs are captured once from the retained immutable Quill cohort before the first retrieval phase and are shared by every phase, partition and tier, and explicit ID, prefix and metadata scopes stay conjunctive. Embedding and reranking models receive only the positive text. A query of only exclusions returns the lexical complement without inference, and unpublished candidate previews refuse such a query. This applies to ordinary and sharded native search, retained-authority queries, streaming, serving and the model-free keyword modes; the lower-level `NativeAnnIndex::search_hybrid_*` and `NativeShardSet::search_hybrid_*` operations add no exclusion handling ([`19c8ab4a`](https://github.com/Dicklesworthstone/frankensearch/commit/19c8ab4a3d2236360b29353bb81fd3448538eca9)).
- **The two-tier searcher answers a query of only exclusions from the lexical corpus.** `TwoTierSearcher` browses the lexical corpus with a match-all query, widens past excluded candidates and publishes one `Initial` phase with lexical metrics. No embedding model, vector tier, quality refinement or reranker takes part, so a missing, stale or foreign vector producer can neither block the result nor add candidates to it. The query needs a lexical backend with match-all support and document text for every candidate it examines; otherwise it fails with `SearchError::QueryParseError` instead of falling back to vectors. Cancellation precedence and lifecycle telemetry are kept ([`897203ff`](https://github.com/Dicklesworthstone/frankensearch/commit/897203fff4775451d41d9181e12dcb3527d1a087)).

### Changed

- **The `ann` lane builds no graph for the quality tier.** With the `ann` feature, opening a two-tier index whose quality tier met `hnsw_threshold` (50,000 rows by default) also built an HNSW graph over the quality vectors, persisted it as `vector.quality.hnsw` and kept it in memory, but no search ever read it: quality retrieval is exact or uses the opt-in native quality graph. That graph held an f32 copy of every quality vector (about 1.5 KB per 384-dimension document, 1.5 GB at a million) and cost a full graph build whenever its sidecar was missing or stale. Only the fast tier gets a graph now. `TwoTierIndexPaths::with_quality_ann`, `TwoTierIndexPaths::quality_ann`, `TwoTierIndex::has_quality_ann` and `VECTOR_ANN_QUALITY_FILENAME` are removed, and an existing `vector.quality.hnsw` is no longer read or written.
- **A new fsfs index uses the complete-generation layout.** On Linux, `fsfs index`, `fsfs watch` and `fsfs index --watch` into a directory with no index now create a complete-generation store instead of a legacy index (on macOS, where the store is not yet qualified on release hosts, only with `FSFS_COMPLETE_GENERATIONS=1`), so `fsfs search` and the query daemon work while a watcher runs (bd-z2nfa); on the legacy layout the watcher holds the vector files' writer lock until it exits. A complete-generation store, which used to refuse any overlap with its source, may now sit inside the indexed tree beneath a hidden directory, like the default in-project `.frankensearch` that `fsfs index .` uses: discovery never enters it, builds and watches also exclude it by path (so a `.ignore` or `.gitignore` entry that unhides it changes nothing), and a watcher ignores the store's own writes. A new index in any other directory inside the indexed tree stays legacy. A directory that already holds a legacy index, finished or interrupted, keeps its layout and every command keeps working on it; `FSFS_COMPLETE_GENERATIONS=1` converts it on its next build, and `FSFS_COMPLETE_GENERATIONS=0` keeps building legacy indexes. The flip waited on the watch-edit cost (bd-dnqgr): on a 19,480-file tree a complete-generation edit now publishes in 1.8-2.0 s (median per round) against 0.7 s for the legacy watcher, down from 20 s.
- **The complete-generation `fsfs index` receipt is a superset of the legacy one.** Under `FSFS_COMPLETE_GENERATIONS=1` the payload now also carries `semantic_indexed_files`, `semantic_deferred_files`, `embedding_retries`, `embedding_failures`, `index_size_bytes`, `fast_window_coverage` and `meta.duration_ms`, and its table output prints the legacy `Discovered …` and `Indexed … in N ms (index size M bytes)` lines. The `index` and `watch` receipts report `index_root` as the selected generation: publication renames only the selection pointer, so the directory a build wrote is the readable index.

- **A complete-generation daemon and its clients accept a `--daemon-socket` outside the store.** The socket had to live directly in the store root, so a `--daemon-socket` elsewhere, which the legacy layout accepts, was refused, and a store too deep for a Unix socket path could not serve at all. A named `.sock` socket may now also live in any existing directory outside the store. It is still refused inside the store's generation or reader directories, in another store's root, without the `.sock` name, or in a directory that does not exist (none is created), and its lock file still sits next to it. Unlike the legacy daemon, it never deletes a file at that path unless it is a socket nothing is listening on. `fsfs daemon` and `fsfs daemon --stop` now accept `--daemon-socket` (the parser allowed it only for `search` and `serve`, so a daemon on a named socket could be started with `fsfs serve --daemon --daemon-socket` but not stopped with `--stop`); on a legacy index, whose `fsfs daemon` is the socketless WAL compaction daemon, the flag is refused instead of ignored.

- **A complete-generation daemon applies each client's search policy.** Its forwarded requests had to carry a configuration identical to the daemon's, including the search knobs, so changing `quality_weight`, `rrf_k`, `quality_timeout_ms`, `fast_only`, `rerank` or `rerank_timeout_ms` (in a config file, or with `--fast-only` or `--rerank`) got a refusal and, with the auto-started daemon, a daemon restart. Those six now travel with each request (forwarding protocol 12) and the daemon ranks that request with them, as the legacy query daemon does with its request policy; values outside their config-file ranges are refused. Everything else in the configuration (models, privacy, pressure, storage, indexing) must still match.

- **A complete-generation watch rebuild reads only the files that changed.** Each edit ran the whole one-shot indexer: every source file was reread, hashed and canonicalized and every document re-added to the keyword index, and a lite store reused nothing at all. A watch rebuild now carries forward every file whose observed stamp (inode, length, and modification and change times to the nanosecond) still matches the generation it extends and that no notification named, files skipped for their content included; changed, added and removed files are applied as before. On a 19,492-file tree (lite release build, one rch worker, alternating runs of the previous and new binary) an edit took 23.1-35.2 s to publish before and 4.4-5.3 s after. The legacy layout takes about 0.7 s on the same tree, so the gap is narrowed, not closed (bd-dnqgr). An edit that keeps every observed stamp and raises no notification now keeps its old content until the file changes again or `fsfs index --full` rebuilds it.
- **An index build writes its checkpoint a third as often, and compactly.** The indexing checkpoint lists every file read so far, and a build rewrote and synced it, pretty-printed, before every batch of 64 files and twice more at each four-batch durable publication: six writes of a growing file per four batches, so a first index of a 19,476-file tree wrote about 3 GB to produce a 211 MB index, and serializing the checkpoint took over a tenth of its CPU. Only a durable checkpoint admits work to a later run, while an undurable one only marks the run unfinished, so a build now writes the undurable checkpoint only when the one on disk is durable (once after each durable publication), and writes compact JSON. Each durable publication still rewrites the checkpoint and the membership manifest for every file so far, so a long build now publishes at batch counts 4, 8, 16, 32 and so on and otherwise at most every 30 s: an interrupted build still loses at most that much work. A build into a new or reset keyword engine also stops hashing every document and looking it up among the rows already flushed to find unchanged ones: such an engine starts empty and every file enters it once. Measured on that tree (9,174 files indexed, lite release-perf, 8-core host at load 3–6, the previous build 1f633fae alternated with the new one in the same run, two rounds per layout): a first legacy index took 108.1 and 58.6 s before and 33.9 and 44.1 s after, a first complete-generation index 63.9 and 61.7 s before and 41.4 and 38.3 s after; it wrote 2,887 MB before and 447 MB after for the same 213 MB index, and user plus system CPU fell from 40–50 s to 23–26 s.
- **An indexed file is canonicalized once for both indexes when it has no fenced code block.** fsfs canonicalized every file twice: once capped at 2,000 characters with fenced code collapsed, for the embedding text, and once whole, for the keyword index. The two pipelines differ only in that collapse and the cap, so for text with no line opening a code fence the capped text is the start of the whole one; `DefaultCanonicalizer::canonicalize_pair` now runs the pipeline once for such text (and both pipelines otherwise), and index, watch and append use it. The texts are unchanged: a test compares the pair with two separate canonicalizations on fixed and 2,000 generated inputs. Measured on the 19,476-file tree (9,174 indexed, quiet 8-core host, previous build alternated with the new one, three rounds per layout): user CPU for a first index fell from 50.6 to 47.8 s summed over six runs (5%); wall time was unchanged within noise (about 11-12 s).
- **A plain `fsfs index` rerun reads only the files that changed.** Only a watch carried unchanged files forward. A plain rerun over an unchanged tree reread, hashed and canonicalized every file, re-added every document to the keyword index and rewrote its growing checkpoint before each batch of 64 files, content-skipped files included, on either layout: on a 9,174-file tree it took 88-136 s, as long as the first index, and wrote about 1.25 GB. A rerun now carries a file forward, keyword rows and vectors kept, without opening it while its device, inode, length and modification and change times match the stamp recorded when it was read. A stamp is recorded only once its change time is older than the filesystem's timestamp tick, so a write in the same tick as the read cannot hide behind it (git's racily-clean rule). A file whose stamp moved (a `chmod`, a restored modification time) is carried if its content hash still matches, and takes the new stamp; files skipped for their content are skipped again the same way. The proof needs the completion receipt of the same executable and configuration, as embedding reuse already did, and a build into the lexical engine that receipt describes. A lexical-only complete-generation store now also seeds from its predecessor on a plain rerun. `--full` still rereads everything. The `fsfs index` payload counts the carried files as `unchanged_files`, and the table summary notes them (bd-xfpi2). Same tree (9,174 of 19,476 files indexed), one rch worker under load 14-25, lite release builds, the previous and new binary alternating in one run: a rerun with nothing changed took 150.6, 150.5 and 229.9 s before and 9.1, 5.3 and 16.0 s after on the complete-generation layout, and 104.0, 163.9 and 182.4 s before and 8.7, 11.3 and 8.5 s after on the legacy layout; after editing one file, 143.6 s before and 8.5 s after (complete) and 115.1 s and 9.8 s (legacy), with the edit searchable. With the worker quiet (load 1.4-4.4), two more alternating rounds: 57.6 and 57.5 s before, 3.2 and 4.5 s after on the legacy layout; 78.7 and 81.7 s before, 5.9 and 6.6 s after on the complete-generation layout. Under strace the new rerun opened no source file beyond the discovery walk's directories and `.gitignore` files. A first index is unchanged.
- **A file whose modification time moved over the same bytes keeps its vectors.** A `touch`, a `git stash` and `pop`, a branch round trip or a tool that rewrites a file with identical bytes changes only its modification time, and `fsfs index` treated that as a new file: its fast and quality vectors were dropped and it was embedded again in every tier. Reuse now follows the content digest, as `docs/fsfs-incremental-change-detection-contract.md` requires for an mtime-only change. When the digest matches the one the vectors were built from, the file is reread so its keyword rows and manifest take the new modification time, and its vectors are kept; changed bytes are embedded as before (bd-rhpnx). Watch mode still embeds such a file again.
- **A Quill bulk load into an existing index no longer rewrites it.** `QuillIndex::finish_bulk_load` concat-merged the whole index into one segment, so a writer that reopened an index in bulk mode to add or replace a few documents copied all of it. fsfs indexes that way whenever `fsfs index` runs over an existing index and for every complete-generation rebuild over the seeded copy of the previous generation (the watch's full rebuilds), and a one-line change on a 19,498-file tree rewrote a 178 MB segment. The final pass now packs only the segments the load itself wrote; segments an earlier writer finished stay as they are. The ordinary tier policy then runs once, before the finish's last publication (and for later commits, as before), which bounds the segment count: at the default fanout of 8, about one rebuild in seven still merges the base. A build into an empty index, or a writer resuming an interrupted bulk load, still ends with one segment. On that tree (lite release build, one rch worker, alternating runs of 8 rebuilding watch edits each) an edit took 4.28-4.43 s on average before and 3.67-3.88 s after, and the store is the same size (bd-dnqgr).
- **A complete-generation watch edit hashes its bundle three times instead of nine.** Every inventory pass reread and re-hashed every file of a generation, and one watch edit made about nine passes over the same files (opening the build, the batch base, the seed copy before and after, two at sealing, retention): about 1.6 GB of SHA-256 per edit for a 182 MB bundle. A process now reuses a digest it computed while the file's device, inode, length, modification and change times are unchanged, and remembers one only when the file's change time precedes the hash by more than the timestamp granularity, so a write in the same clock tick cannot go unseen; a new process (`fsfs search`, `flush`, a restart) still verifies every byte. The seed copy, which reads every byte of the previous generation, now checks them against its sealed inventory, so a generation that decayed on disk is still refused before it is copied forward. On a 19,480-file tree (lite release build, one rch worker, alternating runs of 8 watch edits each) an edit took 2.89 and 2.76 s on average instead of 3.86 and 3.54 s, with 26-30% less CPU (bd-dnqgr).
- **A complete-generation watch edit compares fewer paths.** Each edit observes the source tree twice and diffs the observation against the last one, and about a quarter of its CPU went into ordered lookups that compared long absolute paths component by component. The walk's membership sets now hash, and the diff merges the two path-ordered observations in one pass instead of looking each path up in four maps. On the 19,480-file tree (same setup, 3 alternating rounds) an edit took 2.65, 2.55 and 2.71 s on average instead of 2.92, 3.04 and 3.30 s, with 14-21% less CPU (bd-dnqgr).
- **A complete-generation watch edit shares the keyword segments with the previous generation.** Each edit seeds its candidate from the selected generation, which meant writing and syncing a copy of every Quill segment, about 178 MB on a 19,480-file tree, and hashing that copy twice more. Quill writes a segment once and afterwards only renames or unlinks it, so the seed now hard-links segment files and copies everything else; the store admits a file with several links only when it is a Quill segment and still refuses any other hard-linked artifact. Sealing the new generation reads every byte of a shared segment and refuses one that no longer matches the previous generation's sealed inventory, so a segment that decayed on disk is still refused. Retention reports only the space a removal frees. On the 19,480-file tree (same setup, 3 alternating rounds) an edit took 2.40, 2.51 and 2.52 s on average instead of 2.58, 2.58 and 2.86 s, with 8-18% less CPU, and the store after 8 edits held 186 MB instead of 365 MB (bd-dnqgr).
- **A complete-generation watch edit walks its source tree with less path work.** The walk inserted every file into two path-ordered maps and searched every mount point for it, comparing long absolute paths component by component, and stat'ed each file by its absolute path. It now sorts the files once and builds both maps from the ordered list, takes a file's mount from its directory unless the file is itself a mount point, and stats each file relative to its open directory. On the 19,480-file tree (same setup, 3 alternating rounds) an edit took 2.29, 2.28 and 2.31 s on average instead of 2.51, 2.57 and 2.52 s, with 10-13% less CPU (bd-dnqgr).
- **A complete-generation watch edit reads a shared keyword segment once to authenticate it, not twice.** Linking a segment into the new generation changes its change time, so re-admitting the previous generation after seeding reread and hashed the whole 178 MB segment, and sealing the new generation did again. Seeding now only checks that the previous generation is still selected; sealing compares every file it shares with the previous generation against that generation's sealed inventory. Each edit on the 19,480-file tree reads 179 MB less (2.36 instead of 2.54 GB, counted by the watch process's read bytes), with 1-9% less CPU in 3 alternating rounds on a heavily loaded host (bd-dnqgr).
- **A Quill commit hashes only the segments it adds or changes.** Each publication's preflight fully verified every segment of the proposed MANIFEST, so a writer that commits per batch paid the whole index per commit: in cass, 68.6% of a first index's samples sat in that preflight, and an inline lexical rebuild of 10,252 sessions took 3,732 s against 404 s for its single-commit path. The preflight now reuses the writer's current binding of a segment the proposal binds unchanged, when the file still stats as it did when its bytes were verified (device, inode, length, mtime and ctime), and verifies everything else in full; a file replaced behind a new inode or written in place is verified again, so in-place corruption is still refused. A commit that adds one segment to an N-segment index hashes one segment instead of N+1. Writers with durable sidecar protection keep their per-publication sidecar check and reuse nothing.
- **A Quill writer verifies each segment once per admission step, not again right after.** Opening a snapshot reads and hashes every segment in full, and a writer opened several where one would do: `KeeperWriter::open` verified every segment during recovery, again for a snapshot it discarded, again for its orphan check and its garbage sweep, and once more for its own view; each publication verified the segments it proposed and then verified them again when it reopened the snapshot. The writer now keeps its post-recovery snapshot and judges the orphan check and the sweep against it (both still refuse unless the MANIFEST on disk is the one that snapshot read), and the snapshot after a publication reuses a segment its preflight verified when the MANIFEST binds it unchanged and its path still names the same file; any other segment is verified as before. A complete-generation watch edit also no longer opens a second writer on its candidate only to sweep it: the edit's keyword session sweeps before it closes. Each edit on the 19,480-file tree now verifies its 178 MB keyword segment 5 times instead of 15 and reads 0.58 instead of 2.36 GB (counted by the watch process's read bytes) (bd-dnqgr).
- **A complete-generation watch edit sorts and hashes its source paths more cheaply.** Each of an edit's two source walks sorted every indexed path component by component and hashed every discovered path with SipHash. It now sorts by bytes with the separator ranked first, which orders these paths exactly as `Path` does, and hashes with ahash. On the 19,480-file tree (8 edits per run, alternating on one 8-core host with a build from before this change, which also predates a few storage fixes on the catalog path) the watch used 13,740 and 13,350 ms of CPU instead of 14,210 and 14,340 ms in two rounds, and 13,790 against 19,060 ms in a round where the previous build's run was disturbed; median edit times were 2.19 and 2.16 s instead of 2.27 and 2.37 s.
- **The FrankenSQLite family moves to 0.5.0.** The ten direct requirements in frankensearch-durability, frankensearch-fsfs, frankensearch-ops and frankensearch-storage and all twenty fsqlite* lock entries move from 0.4.7 to the published 0.5.0 family. The lock refresh also moves libc to 0.2.191 and drops the Asupersync 0.5.0 runtime crates that only the 0.4.7 family used, and the publication planner now requires the 0.5.0 family ([`29b6abf8`](https://github.com/Dicklesworthstone/frankensearch/commit/29b6abf84f9ba81837128223c901e372943c8756)).
- **Test, naming and formatting maintenance, with no behaviour change.** Quill's test-only ingestion controls are gathered into one `#[cfg(test)]` struct ([`04041076`](https://github.com/Dicklesworthstone/frankensearch/commit/04041076cbabececc5a2075065b13ddc2f101f52)); storage's publication wake handle is named `notifications` in the fixture and in `worker.rs` ([`058a4e40`](https://github.com/Dicklesworthstone/frankensearch/commit/058a4e40e837674f6576a2ea90ee9f77e7dac05a)); the fsfs runtime tests import `SearchStreamWriter` where they construct it ([`a4364002`](https://github.com/Dicklesworthstone/frankensearch/commit/a43640026fe4779a4135fda5b7610bb5f962b92a)); the lexical CASS compatibility fixtures order the Tantivy collectors by score, as the production query path does ([`3ca81ae8`](https://github.com/Dicklesworthstone/frankensearch/commit/3ca81ae8994221bf416a59ba7b33614657aec6fc)); the doc comment on the public catch-up handoff test calls its fixture a test pipeline rather than a real sink ([`b9d3063a`](https://github.com/Dicklesworthstone/frankensearch/commit/b9d3063a4bfc36d8105bfd4cee77f56e04dccbb0)); and five recently changed source files get rustfmt layout only ([`774b0d5e`](https://github.com/Dicklesworthstone/frankensearch/commit/774b0d5e48fd0fafe2d94c99c5a6d4c65c776f58)); the index tests now read the WAL crash fixtures' generation from the main index header instead of assuming generation zero, a new test checks that stale F16 and F32 WAL replacements are rejected without changing any files, and four test string literals drop redundant raw-string hashes ([`d6938153`](https://github.com/Dicklesworthstone/frankensearch/commit/d69381539f3688242c3506891ed865c498331512)); the default-build quickstart's complete-watch fixture is created under `XDG_RUNTIME_DIR` when that is a directory (the temp dir otherwise), and the test asserts that its default `fsfs-query.sock` path is shorter than 100 bytes before indexing, since a long `TMPDIR` made that path too long for a Unix socket bind ([`4ba09e4c`](https://github.com/Dicklesworthstone/frankensearch/commit/4ba09e4c53158312c6076bb049fbb5308cc498fd)).
- **Watcher tests: an incomplete catch-up still owes a delete for a vanished new path.** Two unix tests in `watcher.rs` cover a newly visible file that an incomplete catch-up applies and that then leaves the watched roots before the next complete scan. Whether the partial batch is dropped or acknowledged, the complete retry leaves exactly one delete for that path. A file hidden only because one root was unresolved is not reported deleted during the incomplete scan, and the complete retry settles the reconciliation state. No production function changes ([`2d510605`](https://github.com/Dicklesworthstone/frankensearch/commit/2d5106056d1bd82ee9bd3605fa749f18a744bdae)).
- **Watcher tests: an incomplete catch-up does not advance deletion authority.** The helper both tests share records the deletion authority set by the first complete scan. After the partial batch is dropped or acknowledged, it asserts that the authority is unchanged and that a complete scan is still owed. No production function changes ([`e5d04e1a`](https://github.com/Dicklesworthstone/frankensearch/commit/e5d04e1a083bbd8e3eb407722a28f6af3191beab)).
- **Watcher tests: the catch-up regression helper runs on its callers' local runtime.** The helper awaited a deliberately local future from an async function, which failed `clippy::future_not_send`. The local-runtime scope moves from its two callers into the synchronous helper, and every operation, assertion, test name and acknowledgement variant is kept ([`ace9018f`](https://github.com/Dicklesworthstone/frankensearch/commit/ace9018fd91cb3d46c9af7290034566eb60ed0cc)).
- **Exclusion and live-search test upkeep, and one index-builder refactor, with no behaviour change.** The live-search refresh test fixture sets the new `QuillSource` filter field ([`976ade03`](https://github.com/Dicklesworthstone/frankensearch/commit/976ade03d5fe86cc496d48a02d077d220f754c36)); the index builder maps a source-admission error onto `BatchDocOutcome::Failed` with `map_or_else` instead of a hand-written match ([`e2fb2f4e`](https://github.com/Dicklesworthstone/frankensearch/commit/e2fb2f4ebdbcd0e6656940687edcfbbbfda00635)); and two exclusion tests drop their captured query list and their reranker probe guard right after their assertions ([`82ad4669`](https://github.com/Dicklesworthstone/frankensearch/commit/82ad4669afd08535f36919aba6b2a54ad110e391), [`918ae9d6`](https://github.com/Dicklesworthstone/frankensearch/commit/918ae9d6a462e3f14fdaaa89d4b013afc6d1ff6f)).

### Fixed

- **A closed stdout reports a structured `io_error` instead of a panic.** `fsfs status`, `doctor`, `download-models --list`, `completions`, `version` and every `config` subcommand printed with `println!`, which panics on a closed stdout (`EPIPE`), and every output writer wrapped write and flush failures as `subsystem_error`, losing the original error kind. These commands now write through one locked stdout handle and exit through the normal error path. Write and flush failures return `SearchError::Io` with the original error, while a genuine serialization failure stays `subsystem_error` ([`77ce1ddf`](https://github.com/Dicklesworthstone/frankensearch/commit/77ce1ddf8bfdf952aec325400f05ee5abfe673a1)).
- **ANN fast-tier search agrees with exact search after a crash.** With the `ann` feature (the HNSW lane cass uses), a main row whose WAL replacement outlived its main-file tombstone could still take one of the k slots the graph returned and then be dropped, so a valid query came back empty or short: the defect [`0dc3df2f`](https://github.com/Dicklesworthstone/frankensearch/commit/0dc3df2f) fixed for exact search (GH #54). When the graph selects such a row, the fast tier now answers from exact search, which excludes it before selection. fsfs does not build the `ann` lane, so its cached answers are unaffected.
- **Converting a legacy index reuses it.** `FSFS_COMPLETE_GENERATIONS=1` on a directory holding a legacy index rebuilt every file: the first complete build seeded only from a published predecessor, and a converted directory has none (on a 9,174-file tree it took 169 s and rebuilt every keyword row). The first build now seeds its generation from the legacy index itself when that index's completion receipt is compatible (same fsfs build and configuration) and still binds its artifacts: it copies them, sharing Quill segments by hard link, checks the copy against the receipt's state digest, and carries every unchanged file as any rerun does; on the same tree the conversion now finishes in about 4 s and rebuilds no keyword row (the seed copies 7 files, 4 MB, and links the one segment). A receipt written by another fsfs build, as after an upgrade, still means a full rebuild.
- **`fsfs daemon --stop` stops a legacy index's query daemon.** On a legacy index it stopped only the WAL compaction daemon, so with the query daemon that `fsfs search` starts running and no compaction daemon it reported `nothing to stop`, while the query daemon's own errors (an invalid frame, an unacknowledged search policy) told users to restart it. It now also asks every query daemon of the index to exit over its socket, as an in-place mutation does, and waits up to 10 s for them; the receipt carries `query_daemons_stopped`, and `nothing to stop` means neither daemon was running. Those errors now name `fsfs daemon --stop`.
- **A complete-generation daemon applies a raw stream's search policy.** A buffered request on the daemon's socket may carry the client's search policy (`filter`, `rerank`, `rerank_timeout_ms`, `quality_weight`, `quality_timeout_ms`, `rrf_k`, `fast_only`); a `{"stream": true}` request refused every one of them, so a raw streaming client could not set its own quality budget. A stream now takes the same fields, checked and applied the same way, and an out-of-range value is refused before the stream starts.
- **A complete-generation daemon answers the readiness probe.** The legacy query daemon answers a `ready` or `:ready` line with its pid, its vector generation and whether a semantic embedder is loaded yet; the complete-generation daemon searched for the word instead. It now answers the probe the same way, without searching or refreshing its generation. Found by the real-model quickstart run under the new default layout.
- **A complete-generation watch edit that lands while a build runs no longer rebuilds the whole tree.** A watch build is refused when the source changes while it runs, for instance when a second save arrives before it publishes. Its retry then reread and re-added every file, as at watch start: in the acceptance probe on a 19,480-file tree, one first edit after watch start was refused this way and took 28.2 s instead of about 2 s. The retry now keeps the hints the refused build had taken together with those that arrived during it, so it rereads the hinted files and carries the rest forward like any other edit. Three refused builds in a row still pause the watch until two quiet observations of the source agree (bd-dnqgr).
- **A watcher resuming from pressure rescans once.** While system pressure pauses `fsfs index --watch`, dropped notifications are owed an authoritative rescan. The notify loop recorded that debt only when it noticed relief, up to 100 ms after the ingest loop could have resumed and run the rescan, so the late debt ran a second full pass that re-ingested every watched file; noticing the pause late, after a pause shorter than its receive timeout, did the same. The debt is now recorded where the pause is applied, before either loop can observe it, and for every change notification dropped while paused; the rescan's own file opens, which the notify backend also reports, owe nothing (bd-r0cur).
- **A complete-generation watch edit no longer seals a tier merge's inputs.** Each edit commits its keyword changes to a copy of the previous generation, and about one edit in seven folds the small segments into one. That commit published the merge last, which leaves the merge's inputs named by the keyword index's previous MANIFEST and so on disk: the generation sealed them as well, and the next edit copied them again. On a 19,480-file tree the merge generation held 361 MB instead of 183 MB, and the store 544 MB instead of 365 MB after 8 edits. One-shot keyword mutations (watch edits, `append-batch`, `delete`) now finish as a Quill bulk session, whose last publication follows the merge (bd-dnqgr).
- **CLI searches share a complete-generation daemon's serve cache.** On the legacy layout a CLI search through the daemon travels the same lane as `fsfs serve` clients, hot cache included. The complete-generation daemon kept that cache for raw clients only and dropped it before every forwarded CLI search, so repeated CLI searches never hit it and a raw client lost its hits after each CLI search. Buffered and progressive (`--daemon --stream`) forwarded searches now read and fill the cache under the key an equivalent raw request uses (query, limit, mode, filter and search policy); a cached progressive reply is replayed under fresh request framing. Searches with inline explanations always run and are not kept. Whichever lane first sees a newer generation drops the cached replies before using them (forwarding protocol 13).
- **A complete-generation watch, daemon or server stops cleanly on SIGINT or SIGTERM.** The first stop signal ended `fsfs index --watch` and `fsfs daemon` with a `cancelled` error envelope (naming `fsfs.complete_generation.search`) and exit status 130. They, and `fsfs serve`, now exit 0, as on the legacy layout; a serve request still running is answered with a cancellation error first. A watch's earlier publications have already printed their receipts; a build interrupted mid-way is never published, and stays on disk as an abandoned build until the next retention pass reclaims it. A daemon removes its socket. A second stop signal still forces exit 130, and a cancellation not requested by a stop signal still reports its error.
- **A complete-generation search survives a stale daemon socket.** A daemon that crashed, or a reboot, leaves the socket in the store root, and the complete daemon never removes a socket it did not create. A plain `fsfs search` treated the file as a serving daemon and failed with a refused connection until someone deleted it. A refused connection now falls back to in-process search with a warning, as when no socket exists; nothing had received the request. A named `--daemon-socket` still fails closed. `fsfs daemon` also refused to start until the file was deleted; it now replaces a socket it has verified stale (it holds the store lock and one connect is refused), while a live listener of any kind, or any other file, is still never taken.
- **A complete-generation watch no longer rebuilds when a gitignored or hidden file changes.** Its source observation walked every file the discovery policy admitted, while `fsfs index` also skips `.gitignore`d (inside a repository), `.ignore`d and hidden entries. Each write to such a file, such as a log under an ignored `logs/` or a `*.tmp`, looked like a source change and published a full replacement generation of unchanged content: five publications for six ignored writes in a probe, where the legacy watch published none. The observation now admits exactly what the indexer's walker discovers; edits to tracked files still publish.
- **Re-indexing stops a warm daemon whose socket fell back to the short private directory.** Since 1.12.2 a daemon whose usual socket path was too long listens in `fsfs-<uid>` under the temp directory, but the quiesce before an index mutation scanned only the usual directory. That daemon kept running and holding the vector map lock the mutation needs. The quiesce now also scans the fallback directory when it exists, passes the ownership and mode checks, and is not created by the scan.
- **The lite build can search, append to and compact a complete-generation store, and complete-generation searches honor `pressure.degradation_override`.** A build without semantic loaders (`--no-default-features`, every MUSL and Intel macOS asset) indexed under `FSFS_COMPLETE_GENERATIONS=1` into a lexical-only generation, but every search then failed with `index_not_found` for the generation's missing `vector/index.fsvi`, `compact` failed the same way, and `append-batch` failed with `embedder_unavailable`; the legacy layout searched, appended to and compacted the same corpus lexically. The complete-generation CLI search, its `--expand` variants, the store daemon and the library `RetainedSearchReader` asked for hybrid retrieval unconditionally. They now run in the mode a legacy search runs in: lexical-only in a lite build, lexical-only under `degradation_override = force_lexical_only` (which no longer opens the vector tiers either), and refused under `force_metadata_only` or `force_paused`, which they had ignored. `append-batch` on a lexical-only generation adds keyword rows only and keeps the successor lexical-only; `compact` reports `nothing to compact` with `"lexical_only": true` and `"generation_changed": false` and publishes nothing. A complete-generation compact receipt now also carries `generation_changed`. The gate's `lite` stage now indexes, searches, appends, compacts and deletes on the complete-generation layout too.
- **The lite build's watch reads each batch's sources in one blocking hop.** A watch start replays every file. The semantic watch pipeline has read a batch's sources in one blocking-pool hop since e160fca3, but the lexical-only pipeline a build without semantic loaders uses still read and stat'd each file separately, about 25 ms per hop on the current-thread runtime (bd-0wxjd). Both pipelines now share the batched read. On a 776-file tree, an edit made right after `fsfs watch` started reached its keyword commit after 24.4 s and 23.3 s with the 1.12.3 lite release binary, and after 4.7 s and 5.4 s with a debug lite build of this change (same host, alternating runs).
- **A complete-generation `fsfs daemon --stop` waits for the daemon and prints a receipt.** It returned as soon as the daemon acknowledged the request and printed nothing, so a script got no output to check and a start right after it could find the old daemon still holding its socket lock. It now waits (up to 10 s, as the legacy stop waits for its process) until the socket no longer accepts, then prints `daemon: stopped the query daemon on <socket> after <N>ms`, or with `--format json` the legacy `--stop` shape `{"stopped": true, "socket": …, "elapsed_ms": …}`. With no daemon listening (no socket, or a stale one a dead daemon left behind) it reports `nothing to stop` as an `invalid_config` error, as the legacy stop does without a pid file, instead of a bare `No such file or directory` I/O error.
- **A complete-generation daemon refuses a store root too deep for a Unix socket.** Its socket must live in the store root. When that path exceeded `sun_path`, the daemon created its lock file, then failed with the raw `path must be shorter than SUN_LEN` error and left the lock behind. It now refuses before locking, naming the path, its length and the limit. Search is unaffected; it runs in process.
- **Quill range queries survive incremental segments, and explanation work is bounded.** Range cursor visits are counted against each segment's own dictionary instead of a snapshot-wide term union, so valid text ranges survive segments with unequal dictionaries. Explanation ranking, Boolean branch probes, term statistics and score contributions share one fuel checkpoint, and diagnostic document frequencies are admitted before lookup instead of bypassing the request's budget ([`93b98ca7`](https://github.com/Dicklesworthstone/frankensearch/commit/93b98ca7f46fb65b35b85807b11a852e4784532d)).
- **A daemon failure reaches the stream terminal verbatim.** A daemon reply carrying a validated `OutputError` became a terminal event by re-deriving its class and exit code from the error text, so a transport wrapper could replace the daemon's diagnostic and exit code. The terminal payload is now built from the public failure itself: `INVALID_CONFIG` and `QUERY_PARSE_ERROR` are configuration-class and never retried, an unknown public code keeps an internal category and no automatic retry, and the diagnostic and exit code pass through unchanged ([`f0c88743`](https://github.com/Dicklesworthstone/frankensearch/commit/f0c88743b2e8b5d321bdbe00f23af6c50b179fff)).
- **A failed stderr is terminal, and an opaque error source is never formatted.** The CLI's error fallback stops after the first stderr failure instead of writing a second diagnostic, and it builds its public diagnostic from the error's kind and class instead of an opaque source's `Display`, which could panic or leak private text. A transport failure keeps the primary error code and exit status ([`d9dce73f`](https://github.com/Dicklesworthstone/frankensearch/commit/d9dce73fc3689b96d3926109fc292e818f269e37)).
- **Persisted search enforces producer and tier publication admission.** Persisted synchronous queries whose complete embedding producer fingerprint differs from the stored vectors are rejected, including the zero-k and zero-vector shortcuts, and legacy semantic revisions without producer evidence are refused. Retrieval reads independently from a producer-bound persisted quality tier, so quality-only documents stay reachable after reopening. Legacy FSVI publication markers are kept in resident indexes, and mixed persisted tier pairs are rejected while retained readers stay usable ([`7f52a20b`](https://github.com/Dicklesworthstone/frankensearch/commit/7f52a20b3d2acbed23629eaec06d418a1b2fb011)).
- **Vector persistence keeps the producer identity.** `EmbeddingVectorSink` receives the `IdentityBoundEmbedding` instead of discarding the validated response identity at the persistence boundary. Before a live FSVI append, the response's producer label, dimension and complete identity fingerprint are checked against the retained index while the vector-index mutex is held, so a provider that drifts before inference can no longer write foreign vectors into an old generation ([`2ce4f7e4`](https://github.com/Dicklesworthstone/frankensearch/commit/2ce4f7e4b8e16c72d25cb997f063d144057497f0)).
- **Generation snapshot installation is monotone.** Direct installation and refresh share one atomic compare-and-swap admission loop that rejects same-root sequence regressions, equal-sequence forks and historical selections as live installations, and a refusal keeps the installed snapshot and existing readers. Rollback still works by publishing a new, higher authority sequence, and `install` returns typed `SnapshotOpenOutcomeV1` results ([`b57ea63e`](https://github.com/Dicklesworthstone/frankensearch/commit/b57ea63e5cb90edc7085d7a85e157633b9734673)).
- **Stalled inference can be cancelled without consuming job claims.** Both persistent worker publication paths register an independent cancellation wake around provider inference, drop pending provider futures before returning cancellation, and keep processing claims for normal lease recovery ([`17242b1b`](https://github.com/Dicklesworthstone/frankensearch/commit/17242b1b8f31752718988d0cb9ecc8a91fd5fb33)).
- **Cancelled queries against retained snapshots wake.** Direct snapshot and buffered cohort text queries get an independent cancellation wake while they await bound embedding inference. Parked provider futures are dropped before returning, and retained sources are unchanged ([`a5f48082`](https://github.com/Dicklesworthstone/frankensearch/commit/a5f48082b9460a847341217fe4c9c915ad401843)).
- **A TOON payload containing the frame separator is refused before anything is written.** The stream transport uses `U+001E` as its frame boundary, and TOON leaves that byte raw in a string, so the reader split such a payload into two frames. The TOON arm of `emit_stream_frame` now returns `SearchError::InvalidConfig`, naming NDJSON as the lossless alternative, before any framing byte is written ([`43a42390`](https://github.com/Dicklesworthstone/frankensearch/commit/43a42390b53b63074ff45b43e979064268621574)).
- **An error already shown on stdout is not reported twice.** `SearchStreamWriter` tracks whether it has written output and whether its transport failed. An error after the first frame, or after a transport failure, is marked as reported, so the process reporter no longer prints a second diagnostic for output the consumer already saw or retries a dead transport ([`5632987f`](https://github.com/Dicklesworthstone/frankensearch/commit/5632987f43b37ef474c6ebe18d74dc9b5113a160)).
- **The stream writer retries interrupted writes and keeps terminal sequences contiguous.** `ErrorKind::Interrupted` no longer marks the transport as failed, so `write_all` can retry it. The public diagnostic keeps the requested search mode, and after a rejected TOON encoding the failure terminal reuses the unexposed frame's sequence number, so the stream has no gap ([`71157dda`](https://github.com/Dicklesworthstone/frankensearch/commit/71157dda09db47ffcfee29200928988d823086f4)).
- **A search stream still ends with one terminal frame when the encoder refuses its error.** `finish_search_stream` owns the search result: on failure, and only when the writer has not already failed, it emits one error terminal. When TOON refuses that terminal for a raw record separator before any byte is written, it is retried with a frame that carries the representability error and none of the rejected data. Any other write error, including a real transport error, returns at once ([`dc5f7af7`](https://github.com/Dicklesworthstone/frankensearch/commit/dc5f7af769e59a601a6ef4bb7edabfa0a8ed2922)).
- **An incomplete watcher catch-up keeps the paths it still owes.** An incomplete or stale catch-up scan stored no commitment, so applying a newly observed file and then dropping or acknowledging that batch forgot the path, and if the file vanished before the roots were readable again, no delete was derived. Such a scan now carries an unresolved commitment: the batch stays reconciliation debt, and the scan cannot commit deletion authority. A path that deletion authority had never named was also recorded at timestamp 0, which a real Unix-epoch modification time or unavailable metadata also reports, so a discarded batch could be acknowledged on retry without the sink ever seeing the file. Such a path now gets a comparison marker that differs from its current stamp, so the retry emits it. The commit reports that a later module run of its three new tests is recorded in the issue tracker, and that its own session did not run them ([`2bcf4a3c`](https://github.com/Dicklesworthstone/frankensearch/commit/2bcf4a3c1a77718d2c316c2db7330fba3095226d)).
- **Recoverable lexical indexes stay discoverable, and malformed lexical roots are refused.** A Quill index whose only surviving manifest is `MANIFEST.prev` is still found, in direct and blue-green layouts. Redirected, non-regular and unreadable lexical artifacts are rejected instead of being treated as empty initialization targets. The facade checks its lexical root before opening mutable legacy vector state and observes cancellation at the hybrid-open boundaries ([`58f13c84`](https://github.com/Dicklesworthstone/frankensearch/commit/58f13c84da9cec274b7ebb435351fb421a078642)).
- **Recovery diagnostics survive degraded searches and daemon output.** Canonical lane-scoped recovery plans are kept in successful degraded search phases, quality zero-signal classification, cached replay, expanded-query fusion, compact output, and direct and forwarded streams. Healthy fast results are unchanged, and expected empty or intentional control outcomes get no semantic repair advice. Typed `OutputError` failures pass through raw serve and daemon clients with their exit status, cancellation, retry guidance and request-specific noninteractive recovery; opaque sources are not formatted and invalid request values are not echoed. The cache and transport compatibility versions advance, and legacy cached answers are rejected ([`8635669e`](https://github.com/Dicklesworthstone/frankensearch/commit/8635669e8f9afaa7031b83fe81a12367fed70195)).
- **A watcher catch-up retries every affected path, even when its timestamp is unchanged.** A partially applied upsert, or a delete followed by recreation, reaches the sink again before catch-up debt can settle, even when the path's current modification stamp matches the acknowledged snapshot. Root identity, deletion authority and the quiet handling of unaffected paths are unchanged ([`757d6649`](https://github.com/Dicklesworthstone/frankensearch/commit/757d66499ccc1899b81808d865de32bb0b853c8f)).
- **Quoted text keeps its dashes and NOT.** Dash and `NOT` text inside positive quoted operands, including field phrases, escaped quotes and single quotes, no longer becomes an exclusion filter. Negative phrase escapes are decoded once and re-escaped when lexical or expanded queries are rendered. Genuine exclusions are unchanged ([`52aa802d`](https://github.com/Dicklesworthstone/frankensearch/commit/52aa802d360672a5ae05d0f6e014a1eb8f0746d3)).
- **A rebuild replaces the lexical corpus along with the vector tiers.** The index builder enumerates the incumbent lexical corpus before embedding or vector publication, then batch-upserts the supplied documents and deletes omitted IDs, so a successful rebuild can no longer leave old lexical bodies beside replacement vectors. Ambiguous rebuild IDs are rejected before inference, and documents whose embeddings fail keep their lexical fallback. Publication across the lexical and vector arms remains sequential, not one atomic transaction ([`6fe468dd`](https://github.com/Dicklesworthstone/frankensearch/commit/6fe468ddc1df74f0894488abed7f651117150239)).
- **Case-insensitive phrase exclusions apply before lexical top-k.** A phrase exclusion's negation keyword is accepted in any case, while quoted positives, escaped dashes, fields and Unicode text are kept as written. Ordinary and snippet-prefix lexical retrieval both exclude matches before scoring and limiting. Persistent answers and retained daemon protocols are invalidated for this change and the quoted-literal repair before it ([`3dc5cf6a`](https://github.com/Dicklesworthstone/frankensearch/commit/3dc5cf6a7ecc786aa5a3b40a814f51a9d2e65eaf)).
- **A rebuild can no longer admit stale quality vectors.** Publication identity comes from the incumbent fast-tier file that readers actually select, including the legacy fallback filename, and the incumbent quality nonce is skipped even across wrap or a previously split pair, for fast-only and two-tier replacements. Old quality vectors for reused document IDs can no longer be accepted after a fallback-to-dedicated rebuild or an interruption. Incumbent headers are read without opening or mutating their WALs, unreadable authority is refused before any canonical publication, and the facade reports quality presence from the finished index instead of the configured embedder ([`4a74f4f7`](https://github.com/Dicklesworthstone/frankensearch/commit/4a74f4f73fd41a7bc90c0ba8d26381b4983093fd)).
- **Filtered and negated lexical retrieval fills its budget, and synchronous fused results keep lexical metadata.** Synchronous filtered retrieval and asynchronous retrieval with exclusions took one fixed lexical prefix and then dropped ineligible hits, so a prefix of only rejected documents could hide eligible matches farther down. They now widen the lexical request until the eligible budget is filled or the backend is exhausted, replacing the whole batch each time so that scores and metadata come from one search and one scoring snapshot, and cancellation is observed around exclusion callbacks. Synchronous Initial and Refined fusion results now carry the retained lexical metadata instead of none. The `SyncLexicalSearch::search_sync` documentation now states that an implementation returns at most `limit` candidates in relevance order, that fewer means the matching corpus is exhausted, and that filtered searches may repeat the call with a larger limit ([`00645736`](https://github.com/Dicklesworthstone/frankensearch/commit/006457364b429e0c35ebe79bf8679f337822cfd0)).
- **Match-all and negative-only Quill queries are bounded by query fuel and can be cancelled.** Their anchor cursors are bound to the query checkpoint: each physical document-ID block they enter is charged to the work budget, cancellation is polled on every move, and a refusal is latched before the cursor changes position. The budget is sized from physical spans, so sparse holes and tombstones can no longer bypass admission. Scores, boosts, live-document visibility and the full `u32` document-ID domain are unchanged ([`033792ea`](https://github.com/Dicklesworthstone/frankensearch/commit/033792eadd7640e1e997b6955a9aa37255050582)).
- **Exclusions no longer leave the fast and quality semantic pools short.** When negative terms remove leading candidates, the admitted fast window and the independently retrieved quality window widen until enough eligible candidates remain. Widening is bounded by the retained index's main-file plus WAL rows, because public-ID deduplication can return a short batch before the eligible tail is reached. A query whose exclusions remove nothing keeps its original result, and each tier still runs one embedding inference. The new `TwoTierIndex::fast_candidate_upper_bound` and `TwoTierIndex::quality_candidate_upper_bound` expose that bound read-only ([`8cd2954a`](https://github.com/Dicklesworthstone/frankensearch/commit/8cd2954a33db336d576f147c09312c308dac6484)).
- **The first document with a source ID owns that ID in every index arm.** The index builder reserves each source ID at its first occurrence, before inference and before fresh Quill or Tantivy lexical admission, even when that document's embedding fails or its content is empty. Later duplicates are not embedded and are reported as vector admission failures, so they can no longer bind other vectors or another lexical body to the first document's ID. `IndexBuildStats::error_count` and `errors` now include these source-admission failures ([`148807fa`](https://github.com/Dicklesworthstone/frankensearch/commit/148807fa9af5050f3ea86c1c4f11bf7197832ca2)).
- **Tantivy corpus enumeration refuses a live document without a stored ID.** `TantivyIndex::all_doc_ids` and `TantivyIndex::all_documents` now return an error for a live document with no stored string ID instead of skipping it, so a malformed incumbent index cannot bypass rebuild admission with part of its corpus silently missing from reconciliation or shadow export ([`dbd9c37c`](https://github.com/Dicklesworthstone/frankensearch/commit/dbd9c37c129db93f804b61cde530082926967002)).
- **A warm fsfs server keeps lexical search available when unrequested semantic files are damaged.** At startup and when a lexical request rebinds to a new generation, the runtime admits only lexical resources while the lexical index is usable, so a corrupt vector file or window mapping that no request asked for no longer prevents lexical serving. A later semantic request still validates its own tiers through a rebind before any cached answer or response is published, vector-only stores still open their available tiers at startup, and sealed complete-generation integrity checks are still enforced ([`50b19d56`](https://github.com/Dicklesworthstone/frankensearch/commit/50b19d56f924e9029574512769f33161800e5a35)).
- **Tantivy rebuilds its ordinal mappings from the stored document IDs.** When `TantivyIndex` opens an on-disk index, it reconstructs the ordinal-to-ID table from the stored documents and uses the `ord_table.json` sidecar only to reserve ordinals already assigned, so a swapped, foreign, malformed, short or uncommitted sidecar can no longer attribute a hit to the wrong document ID. A live document without a stored ID is rejected, conflicting ordinals and segments published after the open resolve through their own stored IDs, and a writable handle takes its writer lock before the snapshot that sets its next ordinal. Opening an index now reads each live document's stored ID once ([`883272b0`](https://github.com/Dicklesworthstone/frankensearch/commit/883272b0a3ca1aec2c66f5ea431234b092faa9ca)).
- **fsfs reads only the regular files it admitted.** Indexing, resumed-digest, watch, quarantine-repair, snippet and reranking reads open each source as a regular file and check that the opened descriptor and the path still describe that same file after the read, so a FIFO, device, directory or replaced file at the path is refused as a changed source instead of being read. Unix opens are nonblocking, so a substituted FIFO cannot hang a source worker; indexing reads apply the discovery symlink policy at open, and an indexed source must still have exactly the length that discovery admitted. A watch prefetch is used only while its path and file are unchanged, and a source missing at prefetch time is checked again before its row is deleted. Metadata-only and prefix-bounded reads keep their behavior ([`45e4ec76`](https://github.com/Dicklesworthstone/frankensearch/commit/45e4ec760703a634fdbf6777b6777f52cbc4be23)).
- **Native search keeps every exclusion of a long exclusion list.** Joining a query's excluded terms and phrases with ` OR ` and escaping its phrases can make the exclusion census query longer than Quill's `MAX_QUERY_LENGTH` even when the user query fits, and the parser could then drop the trailing exclusions. The census now splits the exclusion clauses into groups that each fit that bound, searches every group up to the retained lexical document count and unions the matched IDs, so a document matched in two groups is excluded once, while a repeated ID within one group's results is still refused as `duplicate-id`. A single exclusion clause longer than the bound, counted in characters, is refused as `query.exclusions` / `oversized-clause` before any inference ([`403a392c`](https://github.com/Dicklesworthstone/frankensearch/commit/403a392c456d9bc5bd0ce57d285bab397e0f13d3)).
- **Native worker admission failures keep the runtime's own error.** When a native query or build worker cannot be admitted to its blocking pool, the returned `SearchError::SubsystemError` (subsystem `native_ann.query_worker` or `native_ann.build_worker`) now carries the runtime's `asupersync::runtime::SpawnError`, such as `RuntimeUnavailable`, as its source instead of only a generic admission message, and the native work is not run ([`13d9b37e`](https://github.com/Dicklesworthstone/frankensearch/commit/13d9b37eedd0bd5d5d235c3b88fdcc6ab4810fa8)).
- **Native search excludes the words `AND`, `OR` and `NOT` literally.** The exclusion census joins a query's excluded terms with ` OR `, and a bare excluded `AND`, `OR` or `NOT` went into it unquoted, so Quill could parse it as a Boolean operator instead of as the word to exclude, and a query such as `needle -OR -absent` could return the wrong documents. Those three words are now quoted as literal phrases before the census is assembled, while other excluded terms keep the lexical engine's own preparation ([`01e6f335`](https://github.com/Dicklesworthstone/frankensearch/commit/01e6f3358ec1cbd509c1c45140d556d4a0ddf776)). A new test checks each of the three words in both clause orders and in the quoted `-"<word>"` form, with exact and HNSW retrieval and through `search`, `search_refined` and `search_quality` ([`35b089fd`](https://github.com/Dicklesworthstone/frankensearch/commit/35b089fdd136907486ea19979b5e9d9ed9ae1d14)). A query made only of exclusions, such as `-AND`, could still lose every candidate, because parsing its text again could leave nothing to run; such a query now enumerates every document and then applies the exclusion census and the scope filters, and the test now also covers exclusion-only queries, with trailing whitespace and in the quoted form, and checks that they run no embedding inference ([`5359f22b`](https://github.com/Dicklesworthstone/frankensearch/commit/5359f22b336feb013bff7ea7d8376c57c1be5b36)).

---

## fsfs 1.12.3 / frankensearch-tui 0.4.0 — 2026-10-05

[fsfs v1.12.3](https://github.com/Dicklesworthstone/frankensearch/releases/tag/v1.12.3),
[frankensearch-fsfs 1.12.3](https://crates.io/crates/frankensearch-fsfs/1.12.3) and
[frankensearch-tui 0.4.0](https://crates.io/crates/frankensearch-tui/0.4.0) are
published from
[`cc528269`](https://github.com/Dicklesworthstone/frankensearch/commit/cc528269c66ce89f640b860aff80992cc2333704).
These changes landed after the publication of fsfs 1.12.2 earlier the same
day. `frankensearch-tui` 0.4.0 carries FrankenTUI 0.9 in its public API; the
other library crates stay at their 0.7.1-line versions. The fsfs binary also
carries the complete-generation retention-race fixes from 8c48ab2d and
1f2a2563.

Checked before publication: the gate on cc528269 passed check, cross, quill,
fsfs, facade, facade-doc, real-model e2e, the attested quickstart and lite.
`cargo test --workspace --tests` passed except eight new fusion native-cache
tests from 2bb0ba16, which fail at one fixture site and which fsfs does not
reach (bd-m8ojn). The six binaries ran whole sessions (lite MUSL x86-64, GNU
natively; Darwin lite natively and under Rosetta; lite ARM64 under QEMU); the
release lite binary indexed all four files of the UTF-8 probe tree and found
`キリン`; 1.12.3 searched an index written by 1.12.2 at once, and `fsfs update`
from 1.12.2 installed byte-identical binaries for both profiles.

- **Valid UTF-8 files are no longer quarantined when the encoding probe cuts
  a character.** The classifier checks a file's first 8 KiB, and a strict
  UTF-8 check failed whenever a multi-byte character straddled that cut, so
  the file was taken for an unknown 8-bit encoding and quarantined: never
  indexed, with only `FSFS_TEXT_HEURISTIC_QUARANTINE` among the run's reason
  codes. In Chinese or Japanese text, where most bytes belong to 3-byte
  characters, that is about two thirds of documents longer than 8 KiB; on
  the asupersync repository it dropped 11 Rust files and 2 Markdown files
  that use box-drawing characters or em dashes. A probe that is a prefix of a
  longer file may now end inside a character; a file that really ends inside
  one is still refused. On a test tree, 1.12.2 indexed 1 of 4 such files and
  found nothing for `キリン`; the fix indexes all 4 and finds the Japanese
  document.
- **A daemon socket path too long to bind moves to a short private
  directory (bd-pwwdi).** fsfs 1.12.2 searches in process at once when the
  default daemon socket is longer than Unix allows (on macOS, a user name of
  15 or more characters), so those users had no warm daemon and paid the
  model load on every search. The socket now goes to `fsfs-<uid>` under the
  temp directory (per user on macOS, `/tmp` on Linux), created with mode
  0700 and used only while it is a real directory owned by the user with no
  group or other access; otherwise search still runs in process. With an
  overlong runtime directory, a lite search took 0.15 s and then 0.07 s
  through the daemon at `$TMPDIR/fsfs-1000`.

- **FrankenTUI 0.9 ([#61](https://github.com/Dicklesworthstone/frankensearch/issues/61)).**
  The nine `ftui-*` crates move from 0.7 to 0.9. 0.9 removed
  `Backend::presenter`; since 1.12.2 every terminal UI already owns its
  `ftui_render` presenter, so no source change was needed for the move.
  `frankensearch-tui` exposes ftui key and modifier types in its public API,
  so it becomes 0.4.0; ops and fsfs take a version bump at their next release.

---

## fsfs 1.12.2 — 2026-10-05

[fsfs v1.12.2](https://github.com/Dicklesworthstone/frankensearch/releases/tag/v1.12.2)
and [frankensearch-fsfs 1.12.2](https://crates.io/crates/frankensearch-fsfs/1.12.2)
are published from
[`3bfb3754`](https://github.com/Dicklesworthstone/frankensearch/commit/3bfb37541a141d511e15a8f8ec56e306a6983233).
These changes landed after the 2026-10-03 publication of fsfs 1.12.1 and the
0.7.1 crates. Only `frankensearch-fsfs` changed, so 1.12.2 is an fsfs-only
release; every library crate is unchanged from its 0.7.1-line version.

The six binaries were built from that commit: GNU x86-64 inside Ubuntu 24.04
(glibc floor 2.39), lite MUSL x86-64 and ARM64 with zig, and the three Darwin
builds on Apple Silicon, where `cargo check --workspace --all-targets` also
passed. Before publication, the release binaries ran a whole session (index,
search, watch with an edit, delete, explain, status, doctor): the lite MUSL
x86-64 and full GNU binaries natively, Darwin lite on ARM64 and under Rosetta,
and lite ARM64 MUSL through QEMU. Search on an index written by 1.12.1 worked
at once; the first `fsfs index` after upgrading re-embeds every file, because
reuse evidence is bound to the binary that produced it. Assets carry SHA-256
sidecars, build metadata and minisign signatures (verify with `minisign.pub`).

- **The lite build can index and search (bd-636yz).** Every model-free lite
  binary through 1.12.1 (the musl and Intel macOS assets, `install.sh
  --lite`) failed `fsfs index` and `fsfs search` with exit 78
  `embedder_unavailable`: indexing always resolved an embedder, and a lite
  build only has the hash control, which production refuses. A build without
  semantic loaders now builds a lexical-only generation: every file goes
  through the keyword index, no embedder is resolved, no vector tier is
  written, and the generation records `vector.fast_tier.skipped.lexical_only`
  and `vector.quality_tier.skipped.lexical_only` (`vector_generation: null`
  in the index output). Search runs lexical-only and reports
  `skip_reason: "lexical_only"`. Vector tiers left by an earlier full build
  are retired, and a full build refuses semantic search on a lexical-only
  generation until `fsfs index` runs again. `fsfs doctor` reports the vector
  checks as not applicable instead of advising a rebuild that cannot help.
  `watch` keeps a lexical-only index current through a keyword-only ingest
  (new, changed and removed files were searchable from another process about
  2 seconds after the edit, while the watcher ran; with no vector writer lock,
  lite can search while watching). `delete` and `append-batch` update the
  keyword rows and the generation's manifests, and `compact` reports that
  there is nothing to compact. The quality gate gains a `lite` stage that
  builds the lite binary, then indexes, searches and deletes from an empty
  home (bd-hu41r).

- **Searching while `fsfs watch` runs names the watcher again.** A running
  watch leaves the generation marked incomplete while it holds the vector
  files, and that check ran first, so a search from another process failed
  with "semantic index generation ... is incomplete; resume `fsfs index`",
  advice that cannot help while the watcher runs. When generation admission
  fails and another process holds the vector files' writer lock, search now
  reports the writer (as bd-vht3y intended) and adds that a store built with
  `FSFS_COMPLETE_GENERATIONS=1` can be searched while it is watched: on such
  a store a new file was searchable from another process about 5 seconds
  after the edit.

- **The Linux release binary can be built for glibc 2.39 (#62).**
  `scripts/build_fsfs_gnu_full_release.sh` builds the standard
  `x86_64-unknown-linux-gnu` binary inside Ubuntu 24.04 and refuses the
  result if it needs any glibc symbol newer than 2.39; the archives through
  1.12.1 were linked on a glibc 2.43 host and need 2.43. Built from the 1.12.1
  source, the binary reports its version in a stock Ubuntu 24.04 image,
  indexes both semantic tiers there with the real Potion and MiniLM models,
  and serves refined hybrid results. The packaging contract now requires the
  script for that asset.

- **A complete-generation reader without write access keeps its
  generation ([#60](https://github.com/Dicklesworthstone/frankensearch/issues/60)).**
  A reader that could not open its pin file read-write (another user's
  store, a read-only mount) was admitted with no pin at all, so the owner's
  next publication could remove the generation it was reading. The reader
  now takes the same shared lock through a read-only handle, which `flock`
  allows, and the owner creates pin files as readable as the rest of the
  store (mode 0644 under its umask). A reader that cannot open the pin file
  at all is refused with a `PermissionDenied` error that names the fix,
  instead of being admitted unpinned. Same-user readers are unchanged.

- **The installer says when a host's glibc is too old.** The standard Linux
  build needs glibc 2.43 (#62), so on Ubuntu 22.04 or 24.04 the downloaded
  binary fails in the dynamic loader, and the installer reported only that
  the candidate did not report the expected version. It now reads the
  loader's message and reports `install.verify.glibc_too_old` with the
  required and installed glibc versions. On glibc 2.38 or newer it suggests
  `install.sh --from-source`; below 2.38 it says a source build cannot help
  either, because the bundled ONNX Runtime archive itself needs glibc 2.38.
  A standard install also points to `install.sh --lite`, the static build,
  which needs no glibc and now works. The existing installation is still
  left in place. Checked on Ubuntu 22.04
  (glibc 2.35) with the v1.10.0 standard archive.

- **fsfs refuses an embedder whose identity changes during inference
  ([#55](https://github.com/Dicklesworthstone/frankensearch/issues/55)).**
  Every fsfs embedding (query, watch ingest, `append-batch`, `fsfs index`
  batches) already had to carry the identity its tier was admitted under. A
  provider that switched producer while inferring could still label its
  vector with that identity and have it scored or stored. fsfs now also checks
  the identity the provider reports before and after each inference, as the
  library's two-tier searcher and the recovery path already did, and refuses
  a change with `UnverifiableRemoteSpace`. A drift seen before the call runs
  no inference, and cancellation still takes precedence. The complete-generation
  forwarding tests now refuse every other protocol version on the reply and
  on both levels of the streaming request, including the immediately
  preceding one (#54).

- **A search no longer waits 2 seconds for a daemon that cannot start.** A
  Unix socket path is limited to 107 bytes on Linux and 103 on macOS. When
  the default daemon socket was longer (on macOS a user name of 15 or more
  characters is enough, under `~/Library/Caches/run`), every `fsfs search`
  spawned a daemon that could not bind, waited out its 2-second readiness
  timeout, and then searched in process. Search now checks the length first
  and searches in process at once; `fsfs serve` reports the limit and the
  `--daemon-socket` remedy instead of a bare bind error.

- **Resizing the terminal no longer crashes `fsfs tui`.** The dashboard, and
  the `frankensearch-ops` console, diffed each frame against the previous one
  even when the terminal had changed size, and the renderer asserts equal
  sizes: the first resize exited with code 101 ("buffer widths must match"),
  in 1.12.1 too. A frame after a resize is now repainted in full. Checked in a
  real terminal: both repaint after a resize and exit 0 on quit; `fsfs-live`
  and `fsfs live-search --tui` already handled resizes.

---

## frankensearch 0.7.0 / fsfs 1.12.0 — release preparation

Minor-version release of the whole library family plus the next fsfs binary:
facade 0.7.0, rerank 0.5.0, fsfs 1.12.0, TUI 0.3.1, and core, durability,
embed, index, lexical, fusion, Quill, storage and ops 0.4.0.
`frankensearch-quill-gauntlet` remains `publish = false`. Every entry below
landed after the 0.6.1 crates; none of it is in 0.6.1. Publication is pending
the quality gate and the six platform binaries.

**Breaking changes.** `cargo semver-checks` against the published crates:

- `frankensearch-core`: `ExplainedSource::LexicalBm25` carries a per-term,
  per-field `terms` breakdown instead of `matched_terms`, `tf` and `idf`.
- `frankensearch-quill`: `Analyzer` gained `FrankensearchCjkBigrams` (the
  default schema's CJK analyzer), which shifts the discriminants of the CASS
  analyzers; `LeaseGrant` reports `lease_base` and `first_ord` instead of
  `base_docid`, and `LeaseBurnReport` no longer has `open_gap_burned`.
- Every other crate exposes core types, so each takes a minor version with
  core. TUI uses no core type and takes a patch.

**Rebuild stored indexes.** The MiniLM token limit (256, below) and the embed
0.4.0 adapter revision are both part of the stored producer identity, so
semantic vectors written by the 0.3 line are refused as current; run `fsfs
index` (or rebuild library-held vectors). Older identities still verify for
historical fixtures. The default Quill schema now indexes CJK bigrams, so a
keyword index built with the 0.3 default schema is a schema mismatch: fsfs
rebuilds its keyword index automatically, library users reindex. Quill 0.4.0
still reads the MANIFEST images written by 0.2.3 through 0.3.5.

- **The MiniLM quality tier reads 256 tokens per chunk, not 512, and
  indexes 1.7x faster.** Attention cost grows with the square of the
  length, and an earlier evaluation found no significant quality loss at 256
  on SciFact, NFCorpus, ArguAna or a 253-query code-search set. A fresh
  `fsfs index` of a 579-file Rust tree took 14.1 s instead of 24.1 s. The
  limit belongs to each model: the FastEmbed and native English MiniLM
  embedders use 256, while Snowflake, Nomic, the multilingual MiniLM and the
  cross-encoder reranker keep 512. The token limit is part of the stored
  embedding identity, so an index built at 512 is refused for refinement and
  watch until `fsfs index` runs again; that run re-embeds only the quality
  tier. Library users with stored MiniLM vectors must rebuild them; older
  identities still verify for historical fixtures (bd-7651e).

- **Complete-generation stores no longer grow without bound.** Every
  publication (`index`, `watch`, `append-batch`, `delete`, `compact`) now
  removes generations older than the selected one and its immediate
  predecessor, plus abandoned builds, and never removes a generation that a
  live reader in any process still holds (readers pin with a shared file
  lock). Under `fsfs watch` on a 579-file Rust tree, 20 one-line edits keep
  two generations and 109 MB, 2.0x the fresh 54 MB build; before, five
  edits reached 380 MB and seven generations. The receipt reports what was
  kept and removed. `FSFS_GENERATION_RETENTION=report` only reports, and
  `FSFS_GENERATION_RETENTION=off` keeps everything (bd-2op1d).

- **Each edit adds one keyword row, not 2.4 MB.** A Quill writer session
  started at the next 65,536-number block above the stored watermark, and the
  merge that ends every complete-generation edit stored the skipped numbers
  as per-document table entries: each one-line edit grew the keyword segment
  by 2.35 MB, and the document-number space ran out after 65,536 sessions.
  A session now continues at the exact watermark, and only the newest lease
  reserves lazily. On the same tree, five edits grow the keyword segment from
  34.06 to 34.17 MB instead of 45.83 MB. Library writers that publish a few
  documents per session (GH #41) get the same contiguous numbering (bd-k07zw).

- **`fsfs delete`, `append-batch` and watch no longer double the keyword
  index.** Keyword segments were built without repair sidecars, but every
  mutation reopened them with RaptorQ protection, which wrote a sidecar for
  every segment: after deleting one file the keyword directory went from 35.5
  to 76.5 MB. Keyword segments now never carry sidecars, since they rebuild
  from your files in seconds. A corrupt segment is still quarantined
  (`*.fslx.quarantine`) and its documents reindexed: Quill's plain writer now
  verifies every segment when it opens and quarantines any that fail, with no
  sidecar involved. Vector files keep their sidecars (bd-2pkpj).

- **`fsfs watch` no longer rebuilds an index `fsfs index` just finished.**
  Two defects made the first watch after an index rewrite everything.
  Reuse evidence was keyed to the whole configuration, including the
  `watch_mode` flag that `fsfs watch` sets, so the watch's startup pass
  discarded the keyword index and re-embedded every file. Then the watcher's
  startup reconciliation re-upserted every file one at a time, publishing a
  new keyword generation per file, because its documents lacked the path,
  class and modification-time fields `fsfs index` writes and so never
  matched. On a 579-file Rust tree, five one-line edits under `fsfs watch`
  left 348 keyword segment files and 501 MB; the edits stayed unsearchable
  for minutes while the rewrite ran, and Ctrl-C was ignored for two minutes.
  Now the startup pass reuses the index (4 s instead of 24 s), unchanged
  files are skipped, and the same five edits end at 16 segment files and
  91 MB, each edit adding one small segment. Watched files keep the same
  keyword metadata as indexed ones (bd-78o0n).

- **Restarting `fsfs watch` no longer rebuilds the whole index.** The
  evidence that lets a start reuse finished work binds the index files, so
  the first watched edit invalidated it. Every later `fsfs watch` or
  `fsfs index` then discarded the keyword index and re-embedded every file
  with both models. A watch that stops cleanly (Ctrl-C or SIGTERM) now leaves
  fresh evidence for the index it leaves behind. Files it never changed keep
  their proof. A file it changed carries the hash of the bytes it actually
  indexed, so a file restored to its pre-watch content and modification time
  is re-embedded rather than served the watched version's vectors. On a
  2,019-file Rust tree, the restart after a watch with one edit went from an
  83 s startup pass to 5.5 s, and `fsfs index` afterwards from 68 s to
  6.4 s. A watch that crashes or fails a batch still leaves the next start
  cold (bd-oikhm). `fsfs delete` now keeps the same evidence: on a 338-file
  tree, the `fsfs index` after deleting one file took 1.9 s instead of
  11.7 s and re-added only that file (bd-lsuub).

- **A fresh `fsfs index` is a third smaller.** The keyword index reserves
  document numbers in blocks of 65,536, and its per-document tables store an
  entry for every number between the first and the last one used. The
  initial build fed documents one embedding batch at a time into 32 writer
  shards in rotation, so a small index spanned up to 32 blocks and stored
  about 36 bytes for every unused number. A 2,017-file Rust tree spanned
  2,031,651 document numbers. The build now uses one shard, which fills one
  block: the same tree spans 2,017 numbers, its keyword index shrinks from
  163 to 89 MB and the whole index from 216 to 143 MB, with the same build
  time. Later writer sessions (`fsfs watch`, `delete`, `append-batch`, each
  complete-generation edit) now continue at the exact last document number
  instead of starting a new block; see "Each edit adds one keyword row"
  above (bd-k07zw).

- **`fsfs watch` indexes the same files as `fsfs index`.** `fsfs index` skips
  hidden files and directories and honors `.gitignore`, `.ignore`,
  `.git/info/exclude` and the global gitignore. The watcher applied only the
  configured exclude patterns, so both its startup pass over the tree and its
  live events added everything else: `.env` files, virtualenvs and tool caches
  in dot-directories, gitignored build output. Each extra file was embedded
  with both models, and the next `fsfs index` deleted it again. In a git repo
  with 40 source files, a hidden 120-file virtualenv, `.env` and a gitignored
  `artifacts/` directory, a watch grew the index from 40 to 176 files. It now
  stays at 40 and adds only the source file created while watching. Two
  repositories on the development host held 17,900 and 1,800 files that only
  the watcher's walk reached, most of the first in a hidden Python virtualenv
  (bd-9kgdd).

- **A new file no longer makes `fsfs watch` re-embed its unchanged
  neighbour.** A new file's keyword row waits for the end of its batch, and
  while it waited the watcher could not prove the next file unchanged, so it
  rewrote that file and re-embedded it with both models. When the watch
  starts after files were added, every new file cost one extra re-embedding.
  Pending rows are now published before a file whose unchanged state can be
  proven (bd-r35lc).

- **`fsfs watch` no longer prints two warnings per change.** Every batch
  opened the metadata catalog, which prints "WAL-FEC requires a caller-owned
  native runtime" twice. A watched index with fast windows writes its rows
  directly and needs the catalog only to remove a deleted file, so it now
  opens the catalog only then. A session with two edits and one deletion
  went from 11 warning lines to 3 (bd-mjm0g).

- **fsfs accepts `--flag=value`.** `--limit=5`, `--format=json` or
  `--index-dir=/path` failed with "unknown flag"; they now parse like the
  spaced form. A missing index also stopped naming a library call: `fsfs
  flush` and `fsfs compact` said "Run index_documents() first, or check
  FRANKENSEARCH_DATA_DIR" and now say "No index found at <path>" next to the
  existing `fsfs index <directory>` hint (bd-z2np8).

- **`fsfs watch` starts 20 times faster.** At startup the watcher re-checks
  every file. Each file waited twice on the async runtime's 25 ms timer
  tick, once to read it and once to stat it, so 2,017 unchanged files took
  92 s and edits made meanwhile waited for it. A batch now reads and stats
  its files in one blocking-pool call: the same check takes 4.4 s. The tick
  itself is an issue in the async runtime (bd-0wxjd).

- **`fsfs watch`, `delete` and `append-batch` work on large repositories.**
  They open the keyword index with repair protection, which writes a
  RaptorQ sidecar for every segment. A sidecar encodes a single source block
  of at most about 231 MB, so on a repository whose keyword segment was
  larger (a 9,143-file Rust repository has a 285 MB one) these commands
  failed immediately with "k_source (exceeds single RaptorQ source block
  limit)". Such a segment now stays without a sidecar, as a freshly built
  segment already is; its bytes are still checked against the index's
  full-file hash (bd-pciv1).

- **Library searches for code identifiers and URLs use the keyword lane.**
  Quill's parser reads `HashMap::new` or `https://example.org` as a
  `field:value` query on an unknown field and drops it, so a
  `TwoTierSearcher` (and the native ANN hybrid and sync searchers) over a
  Quill index searched for nothing and relied on the semantic lane alone.
  `fsfs` already escaped such colons. `LexicalRead` gains a `query_text` hook
  that search consumers apply once to user text; Quill escapes every colon
  that does not end one of its own schema's field names (so CASS fields keep
  their syntax), and `frankensearch_quill::escape_unknown_field_colons` is
  public. `search` itself, and the Tantivy conformance comparisons built on
  it, are unchanged (bd-3gslf).

- **A first index no longer keeps a second copy of its keyword index.** The
  keyword engine builds a new index as many segments and then concatenates
  them. The inputs stayed on disk until a later writer opened more than five
  minutes afterwards, which never happens for a repository that is indexed
  once and then only searched. A first `fsfs index` of an 8,475-file
  repository used 557 MB, of which 188 MB were those leftovers; it now uses
  369 MB, with no change in indexing time. `fsfs index --full` and the one
  full rebuild each existing index gets on upgrade also reclaim the previous
  generation right away (bd-ipfih).

- **A running `fsfs watch` reclaims retired keyword segments.** The keyword
  engine deletes segments that merges retired only when a writer opens, and
  only once they are five minutes old; `fsfs watch` keeps one writer open,
  so the cold build's retired inputs (about half of a fresh index) and every
  later merge's inputs stayed on disk until the watch restarted. The watcher
  now sweeps segments past that window after each committed batch
  (bd-ipfih). An index that is built once and then only searched still keeps
  them until the next `fsfs index`.

- **Complete-generation stores no longer make each generation bigger than
  the last.** Every new generation (`FSFS_COMPLETE_GENERATIONS=1`: each
  `fsfs watch` publication, `index`, `append-batch`, `delete` or `compact`)
  began as a copy of the previous one, including keyword-index segments that
  earlier merges had already retired. The copy restarted their five-minute
  cleanup window, so they were never deleted. Five one-line edits under
  `fsfs watch` on a 579-file Rust tree grew the store from 111 MB to 1.69 GB,
  and the fifth generation held 20 dead segments beside its one live one.
  Unreferenced keyword segments are now deleted from a new generation before
  it is sealed; nothing can read a generation before it is published. The
  same five edits now end at 565 MB, the first build is 76 MB instead of
  111 MB, and each generation holds only its live segment. Old generations
  are still never deleted, so the store still grows by one generation per
  publication, about 80 MB on that tree (bd-2op1d). **Library users:**
  `QuillIndex::collect_garbage_with` and `KeeperWriter::collect_garbage_with`
  take an explicit grace window.

- **`fsfs search` during `fsfs watch` names the real problem.** A running
  watch holds the index's vector files, so a query daemon started by
  `fsfs search` could not open the index and exited, and the search failed
  with "I/O error: Connection reset by peer ... Check file permissions and
  disk space". Only `--no-daemon` showed the actual message: a running
  `fsfs watch` holds the files until it exits. A daemon that hangs up before
  answering now counts as unavailable, so the search reports that message
  (bd-dtl40). Searching while the default layout is being watched still
  fails.

- **`fsfs search` works on a complete-generation store with no query
  daemon.** On Unix a plain `fsfs search` uses the daemon transport by
  default. The legacy layout falls back to searching in process when no
  daemon runs; a complete-generation store did not, so it failed with
  "I/O error: No such file or directory ... Check file permissions and disk
  space" unless `--no-daemon` was given. It now searches in process when no
  daemon serves the store. An explicit `--daemon-socket` still fails when
  nothing listens there (bd-q6fwf).

- **`pressure.degradation_override` does what its stage promises for
  search.** It was parsed and only logged. Now `force_lexical_only` runs
  every search lexical-only (CLI, `--stream`, `--expand`, the query daemon,
  `fsfs serve`, the dashboard), `force_metadata_only` and `force_paused`
  refuse search, and `force_paused` also refuses `index`, `watch`,
  `append-batch`, `delete`, `compact`, `flush` and the compaction daemon
  (`daemon --stop` still works). The query daemon's socket name includes
  the override, so a search never reaches a daemon started with a
  different one. Indexing does not defer embedding yet: `force_embed_deferred`
  and the indexing half of `force_lexical_only` / `force_metadata_only` raise
  a `config.setting.no_effect` warning, as do non-default
  `pressure.cpu_ceiling_pct`, `io_ceiling_bytes_per_sec` and
  `load_ceiling_per_mille`, which nothing reads yet (bd-pena2).

- **A requested rerank that did not run says so.** With the default 300 ms
  `rerank_timeout_ms`, `fsfs search --rerank` on code files timed out on
  every query, even with a warm daemon, and table output looked the same as
  a reranked result. Table output now prints `rerank: not applied
  (<reason> after <n> ms)` and, for a timeout, points at
  `search.rerank_timeout_ms`. JSON already carried the `rerank` status.

- **The search dashboard follows its `[tui]` settings.** `density =
  "compact"` selects the compact layout at any terminal size,
  `show_explanations = false` hides the active match's score/source/rank
  line, and `frame_budget_ms` sets the minimum interval between redraws
  (previously a fixed 16 ms). The dashboard still draws one dark palette, so
  `theme = "light"` or `"auto"` now raises a `config.setting.no_effect`
  warning instead of silently doing nothing (bd-kph9k).

- **Keyword search finds Chinese and Japanese words inside running text.**
  The default analyzer kept each unspaced CJK run as a single token, so
  `日本語` or `搜索引擎` never matched a sentence containing them; only the
  semantic tiers could find such a file. The shipping schema now also
  indexes overlapping CJK bigrams (bd-ahqg0). The keyword index format
  changes with it: the first `fsfs index` or `fsfs search` on an existing
  index rebuilds the keyword index from the indexed source directory into a
  new directory and keeps the previous one for rollback, where the new
  analyzer previously made every existing index fail with "Quill schema
  mismatch", even `fsfs index --force`. Until then `fsfs status` reports
  "keyword index rebuild pending" (`lexical_rebuild_required` in JSON)
  instead of failing. A sealed complete generation (`FSFS_COMPLETE_GENERATIONS`)
  is never rebuilt in place: `fsfs search` there names the
  `fsfs index <source-dir>` run that publishes a successor, where it
  previously reported the read-only generation as a corrupted vector index.
  Parallel bulk ingest applies to the new analyzer as it
  did to the old one. **Library users:** an index built with Quill's
  `DEFAULT_SCHEMA` by an earlier release now opens with
  `KeeperError::SchemaMismatch` (a `SearchError::SubsystemError` through the
  facade) and must be rebuilt; `CASS_SEMANTIC_SCHEMA` and
  `FSFS_CHUNK_SCHEMA` did not change.

- **Metadata-only files can be found by name.** Files fsfs indexes as
  `metadata_only` (for example `.log`, `.tmp`, `.bak` and `.map` files, lock
  files, and files between two and four times `max_file_size_mb`) counted
  toward `indexed_files`, yet had no keyword row,
  so no query could return them, not even their file name. Each now has a
  keyword row made of its relative path and file name, never its content.
  One-shot indexing and watch both write it (bd-kcx5v). Indexes built
  earlier gain these rows on the next `fsfs index`. Keyword ranking favors
  short documents, so a one-word query that names many such files now lists
  them first: `server`, next to 200 `server-*.log` files, returned only logs
  in a stress test. Multi-word queries still ranked the matching content first.

- **Hybrid search no longer ranks code below keyword search.** The fast tier
  embedded only the first 2,000 characters of each file. On long source files
  those vectors are near noise, and fusing them pushed real keyword hits out
  of the top ten. On the repository's 253 judged code queries, hybrid scored
  nDCG@10 0.349 against keyword-only 0.590. `indexing.fast_window_max_per_file`
  now defaults to 128 overlapping windows per file. Hybrid then matches
  keyword-only on code (0.581, within the confidence interval) and recalls
  more (R@100 0.93 against 0.89). On BEIR SciFact, NFCorpus and ArguAna,
  Refined still beats keyword-only by 0.03 to 0.05, as it did before. `fsfs
  watch` used to refuse any windowed index. It now keeps a changed file's
  windows exact, retires a deleted file's rows, and republishes the window
  membership after each batch. Each existing index is rebuilt once, on its next
  `fsfs index`. Set the option to `1` to keep prefix-only vectors (bd-hg0uq,
  bd-oowfm, bd-yen0x).

- **`fsfs index /` no longer walks the whole machine.** Indexing `/`, `/etc`
  or another user's home scanned whatever the process could read, including
  `/proc`, `/sys` and other users' files. The privacy contract limits default
  discovery to directories the user owns. A target owned by another user is
  now refused with its owner's uid, unless it lies under a root listed in
  `discovery.roots` in the config file (bd-39q1b).

- **Private keys stay out of the index, and snippets mask credentials.** Dot
  directories such as `.ssh` were already skipped, but a key file elsewhere
  (`deploy/server.pem`) was indexed, and search printed its key material. So
  did credential tokens in ordinary files, such as a hardcoded AWS key id or a
  Google `client_secret`, in every output format and to agents. The privacy
  contract forbids displaying such spans. Files holding PEM or PGP private-key
  material are now skipped with reason code `FSFS_SENSITIVE_PRIVATE_KEY`. A
  file that only names the header, such as a PEM parser, stays indexed.
  Snippets mask AWS, GitHub, Slack, Stripe, Google, OpenAI and Anthropic
  token shapes behind their prefix (`AKIA[REDACTED]`). Run `fsfs index` once
  to drop key files indexed earlier (bd-1r57y). Cached answers and daemons
  move to `fsfs.search.cache.v17`, `fsfs.search.serve.v12` / `stream.v10` and
  complete-generation forwarding 11.

- **A malformed config file is named in the error.** A TOML syntax or type
  error reported the file as `config_file = "<toml>"`. With explicit, project
  and user files layered, users could not tell which file to fix. The error now
  names the file's path (bd-b3mwi).

- **Keyword search finds `HashMap::new`, `std::io` and URLs.** The keyword
  parser reads `word:` at the start of a term as a field name and drops the
  fragment when no such field exists. So a Rust path, a URL or `TODO:` lost its
  keyword match entirely. `lexical_only` returned nothing, hybrid search ranked
  on the semantic tiers alone, and `-std::io` excluded nothing. fsfs now
  escapes every colon except one ending a real field name (`title:notes` still
  searches titles) before a query reaches the keyword index (bd-06o8o). Cached
  answers and daemons move to `fsfs.search.cache.v16`, `fsfs.search.serve.v11`
  / `stream.v9` and complete-generation forwarding 10. Library callers of
  `LexicalRead` still pass their text unchanged (bd-3gslf).

- **`--filter "ext:rs ext:md"` selects either extension.** Every clause had
  to hold, and a file has only one extension, so any two `ext:`, `type:` or
  `lang:` clauses silently matched nothing. Extension clauses now widen each
  other, and every `path:` clause must still match. The answer cache moves to
  `fsfs.search.cache.v15`, the daemon protocols to `fsfs.search.serve.v10` and
  `fsfs.search.serve.stream.v8`, and complete-generation forwarding to version
  9, so an older cached answer or daemon cannot replay the empty result.

- **Files whose names are not valid UTF-8 are skipped, not mangled.** Such a
  file was indexed under a lossy key (`latin1-�t�.md`), so the path fsfs
  printed could not be opened. Two such names could also collapse onto one key
  and replace each other's document. They are now skipped with reason code
  `discovery.file.non_utf8_path` and a warning naming the file (bd-pdkhg).

- **`FSFS_COMPLETE_GENERATIONS=1` no longer hides existing indexes.** The
  opt-in chooses the layout of the next build, but it used to route every
  command to the complete-generation store. Before the first complete build,
  `fsfs status` and `fsfs search` failed with a bare "No such file or
  directory". On a root holding a legacy index, they refused with "no complete
  generation has been published" until the next `fsfs index` migrated it. Only
  `index` and `watch` follow the opt-in now; other commands use the layout
  already on disk. A first complete build can also fail before publishing, for
  example on a missing model. `status` and `doctor` then report the models and
  the missing index instead of refusing. The complete route's `index` and
  `watch` receipts also report
  the build summary a legacy index prints: `indexed_files`, `discovered_files`,
  `skipped_files`, `total_canonical_bytes`, `vector_generation` and
  `quality_generation`. The table form now leads with the "Indexed N file(s)"
  line.

- **Searching right after an upgrade works.** A query daemon left running
  by the previous fsfs kept its socket, so when the new version's results
  differed (any cache or protocol version change), every `fsfs search`
  failed with "daemon did not acknowledge requested search policy" until
  that daemon idled out — and each refused search kept it alive. The
  default daemon socket name now includes the search protocol version, so
  an upgraded fsfs starts its own daemon; `fsfs index` and the other
  in-place mutations stop every query daemon of the index, including ones
  started by older versions. An explicit `--daemon-socket` still refuses a
  daemon that answers with a different policy (bd-uri3x).

- **`--filter lang:rust` works.** `type:` and `lang:` compared the value
  with file extensions only, so `lang:rust`, `type:python` or `lang:cpp`
  silently returned no results. Both keys now accept a language name
  (`rust`, `python`, `typescript`, `cpp`, `csharp`, `ruby`, `shell`,
  `markdown` and more) as well as an extension; `type:c` and `lang:cpp` also
  include header files. `ext:` still matches one literal extension. The
  answer cache moves to `fsfs.search.cache.v14` and the daemon protocols to
  `fsfs.search.serve.v9` and `fsfs.search.serve.stream.v7`, so an older
  cached answer or warm daemon cannot answer with the old meaning
  (bd-2d3nq).

- **Ruby, PHP, C#, Scala, Vue, Elixir, Lua and other common languages get
  semantic search.** Only 31 extensions (Rust, Python, TypeScript/JavaScript,
  Go, Java, Kotlin, Swift, C/C++ and configuration or prose files) were
  embedded; every other source file was indexed for keywords only, so a
  paraphrased query could not find it. With the same comment in seven
  languages, a query sharing no words with it ranked only the Python file.
  Mainstream source languages (Ruby, PHP, C#, F#, Scala, Groovy, Dart, Lua,
  R, Julia, Haskell, OCaml, Elixir, Erlang, Clojure, Elm, Perl, Zig, Nim,
  Objective-C, Vue, Svelte, Solidity, CUDA, PowerShell, Terraform, Nix,
  GraphQL, CMake, more C++ spellings) and prose markup (MDX, AsciiDoc, Org,
  TeX, R Markdown, Quarto) are now embedded as well; `allowlist` mode admits
  the same list plus its existing lexical-only extras. Existing indexes pick
  the files up on the next `fsfs index` (bd-hhf2d).

- **Models are no longer re-hashed on every run after provisioning with
  the release binary.** The downloadable fsfs is a static musl build, which
  cannot read file birth times, so the verification receipts it writes carry
  none; a standard (glibc) fsfs sees a birth time and treated the receipt as
  stale, re-hashing about 1.3 GB of default models on every index, search or
  serve start without ever renewing the receipt. A birth time only one side
  can observe is now ignored; size, modification time, inode and change time
  still tie the receipt to the files. With receipts written by the musl
  binary, one index run read 1,355 MB of model files before the fix and
  111 MB after; a one-shot `fsfs search --no-daemon` took 1.65 s before and
  0.83 s after, and an unchanged re-index of a 579-file tree 3.27 s before
  and 2.46 s after (medians of five interleaved runs) (bd-2a4z5).

- **File names and contents cannot drive your terminal.** Table output
  printed file names, snippets and the query as raw text, so a file named or
  containing an escape sequence could set the terminal title, clear the
  screen or recolor output when its search result was shown (`fsfs search`
  and `fsfs explain`, with or without `--no-color`). Control characters are
  now shown escaped (`\u{1b}`, `\n`). JSON output was already escaped and is
  unchanged; TOON and CSV still carry the exact text (bd-gb3mu).

- **An excluded word keeps files out of every tier.** `-fusion`,
  `-"rank fusion"` and `NOT "rank fusion"` were honoured only by the word
  (BM25) tier; the vector tiers embedded the whole query, exclusion
  included, and returned the files it named: `reciprocal rank fusion -rrf`
  put `rrf.rs` at rank 4, with 8 of 20 Initial hits containing `rrf`. The
  vector tiers now embed the query without its exclusions and skip every
  file the word tier matches for them. `-"phrase"` is also parsed as a
  phrase exclusion in the library's `ParsedQuery`. The answer cache moves
  to `fsfs.search.cache.v13`, the daemon protocols to
  `fsfs.search.serve.v8` and `fsfs.search.serve.stream.v6`, and
  complete-generation forwarding to version 7 (bd-ekop5).

- **With fast semantic windows, Refined no longer trails Initial on long
  files.** The quality tier embeds only each file's first 2,000 characters,
  while windows let the fast tier read the whole file, yet the blend gave
  the prefix-only quality score 70% of the weight everywhere. On 253 judged
  code queries at `fast_window_max_per_file = 128`, Refined nDCG@10 was
  0.415 against Initial's 0.570. The quality weight for a windowed source
  now scales by 2,000 over the characters its windows cover, so a 20,000-
  character file keeps a tenth of it and a one-window file all of it.
  Refined on that code set rises to 0.575 (+0.160, significant), above
  both Initial and lexical-only search. BEIR at 128 windows moves by
  -0.0024 (SciFact), -0.0010 (NFCorpus) and -0.0006 (ArguAna), none
  significant. Indexes without windows (the default) rank exactly as
  before. The answer cache moves to `fsfs.search.cache.v12`, the daemon
  protocols to `fsfs.search.serve.v7` and `fsfs.search.serve.stream.v5`,
  and complete-generation forwarding to version 6.

- **Re-indexing after a search reuses the unchanged index.** `fsfs search`
  leaves a warm query daemon holding the vector index for up to ten
  minutes, and the next `fsfs index` could not open it for writing, so it
  rebuilt both semantic tiers from scratch. On a 579-file code tree an
  unchanged re-index after a search took 20.5 s and 413 CPU-seconds. It now
  asks the daemon to exit first, as `append-batch`, `delete` and `compact`
  already did, and takes 4.4 s and 3.2 CPU-seconds. The next search starts
  a fresh daemon (bd-jm1dx).

- **Fast semantic windows index short files in shared batches.** With
  `indexing.fast_window_max_per_file` above 1, each file was embedded and
  written to the vector log on its own, one call and one fsync per file.
  Short files now share batches. SciFact (5,183 short documents) indexes in
  about the same time as without windows (was up to 1.9x slower), and a
  579-file code tree at 128 windows in 28.0 s instead of 35.6 s. The
  vectors are unchanged (bd-60a2c).

- **Refined results score every semantic candidate on both tiers.** A
  document the quality tier found but the bounded fast head had cut was
  blended on its quality score alone, as if it had no fast vector, so it
  outranked fast candidates it trailed at every `search.quality_weight`,
  even 0. Refined now looks up its fast score (the best window when
  `indexing.fast_window_max_per_file` > 1). Only a document with no fast
  vector at all keeps the single-tier score. On BEIR, Refined nDCG@10 rose
  in all six dataset × window runs (+0.006 to +0.012; significant on
  ArguAna, +0.0077 and +0.0093, and on NFCorpus with windows, +0.0085).
  With the fix, fast windows no longer lower Refined on NFCorpus or
  ArguAna. Initial results do not change. The answer cache moves to
  `fsfs.search.cache.v11`, the daemon protocols to `fsfs.search.serve.v6`
  and `fsfs.search.serve.stream.v4`, and complete-generation forwarding to
  version 5.

- **`(a OR b) AND c` no longer loses matches on merged segments.** A
  disjunction under a conjunction returned a strict subset of the right
  answer once a segment had been built by `concat_merge`, which cass's staged
  rebuild and bounded merges use. `BufferedUnionScorer::seek_danger` did not
  answer a target at or before its current document from its buffer, so the
  intersection skipped buffered matches. The published hotfix
  `frankensearch-quill` 0.3.4 carries the fix, and main now does too. The
  regression test replays cass's metamorphic corpus in 84 layouts x 120
  nested queries. Without the fix main gives 2,516 wrong answers; with it,
  none (GH #58, bd-5iuad).

- **CASS queries use standard Boolean precedence and parentheses on main,
  in Quill and in the Tantivy oracle.** Quill 0.3.3 shipped this grammar
  from a hotfix branch. main now has it too: NOT binds tightest, then AND
  (explicit, `&&` or implied between words), then OR; parentheses group;
  two NOTs cancel. `a OR b AND c` used to mean `(a OR b) AND c`, and
  `(a AND x) OR b` matched nothing. `frankensearch-lexical`'s `cass_compat`
  query builder, the pinned oracle Quill is checked against, parses the
  same grammar. Its `CassQueryToken` gains `LParen`/`RParen`. A `(` opens a
  group only at the start of a word and a `)` closes one only while a group
  is open, so `foo(bar)` stays one term. Queries both grammars read alike
  keep their exact query tree and scores. The Quill/oracle differential
  checks mixed precedence, grouping and parity negation again. main's
  `frankensearch-quill` is now 0.3.5 and `frankensearch-lexical` 0.3.2.
  crates.io already has quill 0.3.2, 0.3.3 and 0.3.4 from hotfix branches,
  so a release from main cannot return cass to the legacy grammar. Indexes
  from 0.3.1 through 0.3.4 open unchanged. The gauntlet binds the new versions in
  built-in engine profile v9 and oracle dependency contract v11. The CASS
  schema contract preimage moves to v5, which records the new parser and
  negation. Archived v1 to v8 receipts keep their frozen identities
  (GH #56, bd-2ax98).

- **`IndexBuilder` embeds each `batch_size` group in one call per tier.**
  `with_batch_size` (default 32) only grouped progress reports: every
  document was embedded by its own `embed_bound` call, so the library
  builder never used a provider's batch inference (GH #57). A producer that
  declares `Embedder::bound_batch_is_native` (potion, MiniLM, the hash and
  API embedders, the native frankentorch embedder, and the cache and
  dimension-reduction wrappers over them) now gets each group as one
  `embed_batch_bound` call. A batch that fails is split in halves with the
  same producer until the failing document fails alone (at most `2n - 1`
  calls), so per-document outcomes, `quality_errors` and lexical admission
  are unchanged; cancellation and identity refusals end the build without a
  retry, and embedding metrics report the real request width. A provider
  that overrides only `embed_bound` keeps the default `false` and one call
  per document, because the core batch default would bind its raw batch
  output (bd-z8v44).

- **Search results are plain text and say which line matched.** Snippets
  used to reach every format as the engine's escaped HTML
  (`Receipt&gt;, <b>grace</b>_<b>period</b>`); they are now the source text,
  and the table and TUI highlight query words themselves. Each hit gains
  `line`: the 1-based line of its file where the snippet's first query word
  sits, printed as `path:line` in the table and TUI and added as a CSV
  column. It is found by the snippet's words (the indexed text has
  collapsed whitespace and stripped markdown) and left out when the file no
  longer holds the fragment; locating a hit at line 3,170 of a 1.7 MB file
  takes about 0.2 ms. Hits found only by the vector tiers, which never had
  a snippet, now get one from the index's stored text: the query-word
  window when there is one, else the file's opening, which is what the
  embedders read. The on-disk answer cache moves to schema v8, so older
  cached answers are recomputed once.

- **Searching while a watcher runs says why it cannot.** A running
  `fsfs watch` holds the vector files' writer lock for its whole life (a
  known limit, bd-z2nfa), so a search from another process is refused. That
  refusal read "cannot acquire shared reader lock ... drop live
  readers/writers before retrying", and `fsfs status` reported `no vector
  index`. Search now says another fsfs process (a watcher, or an index,
  compact, delete or append run) is writing the vector files and that a
  watcher's changes become searchable when it exits; `status` reports
  `in use by another fsfs process` (JSON `vector_files_in_use`) instead of a
  missing generation (bd-vht3y).

- **A warm `fsfs search` no longer waits on two fsyncs.** Every search saves
  its hits so `fsfs explain` can name them, and that small file was written
  with an fsync of the file and of its directory: two journal commits on
  every call, more than half the wall time of a warm daemon-backed search.
  It is now replaced atomically without fsync (the answer cache was never
  fsynced); an OS crash can lose it, which costs one re-run, and an
  unreadable one now says to run the search again. Same-source A/B at load
  ~11, 120 calls per arm: median 47.4 -> 20.0 ms and 38.8 -> 20.5 ms in
  two runs, p90 64.6 -> 27.3 ms; the A/A null moved 1.5 and 0.01 ms
  (bd-fwa96).

- **`fsfs search --explain` explains every hit.** The flag (also `-e`,
  `search.explain`) was parsed and forwarded but read by nothing: output was
  identical with and without it. It now attaches, per returned hit path,
  the ranking `fsfs explain R<n>` would print (components, RRF, and the
  per-term BM25 split) under `explanations` in JSON, JSONL and TOON, and
  prints each hit's explanation after a table. Direct and daemon-backed
  searches agree with `fsfs explain` field for field. It is refused, with a
  pointer to `fsfs explain`, for `--stream`, `--compact`, `--format csv` and
  complete-generation stores; the rest of the output is unchanged
  (bd-7l7si).

- **`fsfs search` returns 10 hits unless asked for more.** The default was
  unlimited, and semantic retrieval has no score floor, so any query, even
  gibberish, printed or serialized the whole corpus (521 rows on a
  521-file index; 100,000 on a large one). The default is now 10 for
  search, serve and the daemon, as the configuration contract's `1..200`
  range implies; `--limit N`, `--limit all` and `search.default_limit`
  (`0` = every hit) are unchanged, and the TUI keeps its 500-row list
  unless `--limit` is given (bd-og3bm).

- **Long queries and queries with a stray control character get the full
  search.** The planner ran a query over 4,096 characters, or one holding
  any control character, lexical-only and without refinement, and said
  nothing: the answer looked like an ordinary Initial phase with `mode`
  still `full`. fsfs now reads control characters as spaces and cuts a
  query to its first 4,096 characters before planning (the payload's
  `query` shows what ran), so a pasted passage or text with one mis-decoded
  C1 character goes through every stage. On the 7 of 1,406 BEIR ArguAna
  queries this affected, nDCG@10 went from 0.393 to 0.524 (none lower). A
  low-signal query that skips refinement now says so with `skip_reason`
  `query_low_confidence`, and the answer cache moves to
  `fsfs.search.cache.v10` so an older answer is not replayed (bd-d0dil,
  bd-d7jut).

- **`fsfs config set` works on an existing config file.** It read the file as
  a single TOML value rather than a document, so any table header failed to
  parse: the first `config set` created the file and every later one refused
  it ("TOML parse error at line 1 … expected nothing"). It now reads the
  document and keeps the settings it does not change (bd-y6imv).

- **An interrupted `fsfs index` is reported, with the command that finishes
  it.** Stopping a re-index of an existing index (Ctrl-C, SIGTERM) leaves a
  half-written generation that search refuses until an `fsfs index` run
  completes. Search already refused, but as a command-line mistake ("Check
  the command line … Run: fsfs help"), while `fsfs status` still said
  `ready` and `fsfs doctor` passed the index as up-to-date. Search now names
  the exact `fsfs index <source> --index-dir <root>` that finishes the run;
  `status` shows `index run unfinished` with that command (JSON
  `unfinished_index_run`); doctor fails its `index` check with it. Doctor's
  combined remedy lists steps in check order rather than alphabetically, so
  it leads with that run instead of `fsfs compact`. Keeping the previous
  generation searchable during a re-index remains open under GH #43
  (bd-2wc7g).

- **A query vector is scored only under the identity its tier was admitted
  under.** Search checked what the fast and quality embedders advertised
  before inference, then scored whatever raw vector `embed` returned. Each
  tier's embedder now carries the identity it was admitted under, and every
  query embedding comes from `embed_bound`: the response must validate
  (identity, exact width, finite values) and carry that same identity, or it
  is refused before scoring. A cancellation seen during inference wins over
  the response. A refused fast vector fails the search before Initial; a
  refused quality vector keeps Initial and reports `RefinementFailed`, which
  is never cached. Recovery re-admission also refuses a provider whose
  reported identity changed since admission. The same rule now covers
  every vector fsfs stores: `fsfs index` batches and watch-mode updates
  come from the bound operations and must carry the identity the
  generation is stamped with; a mismatch fails that batch or update
  without retry and leaves the stored vectors unchanged. The check
  measured no cost on warm search (GH #55).

- **Answers from before the WAL top-k repair are not replayed.**
  [`0dc3df2f`](https://github.com/Dicklesworthstone/frankensearch/commit/0dc3df2f)
  stopped a WAL-superseded main row from taking a top-k slot (after a crash
  between the WAL append and the main-file tombstone, a valid query could
  come back empty). That changes results without changing the index, the
  models or the configuration, so the on-disk answer cache moves to
  `fsfs.search.cache.v9`, the daemon protocols to `fsfs.search.serve.v5` and
  `fsfs.search.serve.stream.v3`, and complete-generation forwarding to
  version 3: answers cached before the repair are recomputed once, and a
  daemon still running the older binary is refused rather than trusted
  (GH #54).

- **A healthy `fsfs search` table starts with its results.** Every table
  search used to open with a four-sentence "Search readiness" paragraph,
  including on a healthy install where it only repeated pre-indexing advice.
  Only readiness notes that ask for action now print there: missing models,
  a missing quality cache, a hash-control or missing vector generation. The
  TUI status panel still shows the full note.

- **The snippet preview under each hit shows the matched word.** The
  table and TUI cut each snippet to one line from its start, so when the
  first query word sat further in, the preview showed none: 51 of 200
  previews on 20 code-corpus queries. The preview now starts a few words
  before that word, marked `…`; 9 of 200 still show none, and those are
  snippets with no query word at all (bd-kq5j1).

- **`fsfs explain` splits the BM25 score by query word.** The lexical
  component used to read `BM25(terms=[every query word], tf=0.00,
  idf=0.00)` with a `bm25_stats_unavailable` warning; no producer ever
  filled those fields. Quill now scores each term, phrase and glob of the
  query alone against the explained file, per field and with the file
  name's 2x title boost, using the evaluator the search ran, so the parts
  add up to the reported score. The table prints one `field:term = score
  (doc_freq, idf)` line per matching part and an `unmatched:` list; JSON
  carries the parts as `terms` on the lexical component. If the index
  scores the file differently from the saved search (it was reindexed),
  the split is withheld and the warning says to search again. Core's
  `ExplainedSource::LexicalBm25` now holds `terms: Vec<LexicalTermScore>`
  in place of `matched_terms`/`tf`/`idf`; the library searchers leave it
  empty (bd-5r0su).

- **`fsfs search --compact` for agents.** The compact envelope that
  `agent_ergonomics` defined but no command emitted is now the output of
  `--compact` (json, jsonl, toon): hits as `id` (the `R0`-style id
  `explain` takes), `doc`, `s`, `r`, `snip` and `line`, plus `n`, `ms` and
  `phase`, without fusion and freshness diagnostics. A 10-hit result on a code
  repository went from 7,965 to 3,109 bytes of JSON; TOON renders the hits as
  one tabular row each.

- **Daemon and `fsfs serve` searches no longer re-read the lexical index per
  query.** Each request called Quill's `refresh`, which reopened the published
  snapshot and re-hashed every segment file in full (80 MB per query on a
  524-file code repository) only to report "unchanged". The generation
  fingerprint that already rebinds everything on a new publication (it covers
  the Quill `MANIFEST` file identity) is now the only check. Same repository,
  warm `fsfs serve`, limit 10: fast-only median 17.7 to 3.9 ms (p90 27.5 to
  13.7), full 24.0 to 9.6 ms (p90 32.4 to 17.8). A publication between two
  requests is still served by the second (`search_serve_refreshes_quill_and_invalidates_hot_cache`).

- **Warm searches are about a sixth faster.** Every search generated snippets
  for up to 200 lexical candidates (those hits doubled as fusion input) and
  showed about 10. Candidates now come from the plain ranked search and
  snippets are made only for the returned hits, through a new Quill
  `snippets_for_documents` that uses the same terms and document-frequency
  weights, so lexical hits keep identical snippets (402 of 402 on a fixed
  query set) and rankings are unchanged. Warm `fsfs serve` on a 524-file code
  repository, limit 10: fast-only median 20.5 to 17.0 ms (p90 35.5 to 26.5),
  full 27.5 to 22.8 ms (p90 43.8 to 31.6).

- **`--format toon` works on refined searches.** The TOON encoder
  (`toon-rust` 0.1.3) rejected every refined payload ("Non-primitive value
  in tabular array") and wrote objects inside lists on one line, which a
  TOON parser reads as a single string. fsfs now uses the reference
  implementation, `toon-format` 0.5.0, without its CLI feature.

- **Smaller CLI fixes.** `fsfs help` lists the search flags (`--limit`,
  `--filter`, `--fast-only`, `--rerank`, `--expand`, `--explain`,
  `--index-dir`, ...) and an index line; a mistyped flag points to
  `fsfs help` instead of to config files; the timeout remedy no longer
  suggests a `--timeout` flag that does not exist. Color follows `NO_COLOR`
  and is off when stdout is not a terminal. `fsfs doctor` checks directory
  writability with `access(2)` instead of warning "unknown" on every
  healthy install.

- **`fsfs` finds text anywhere in a file, not just in its first 2,000
  characters.** Indexing built one canonical text per file, capped at 2,000
  characters with long fenced code blocks collapsed to their first 20 and last
  10 lines, and fed it to both the embedders and the BM25 index. Lexical search
  therefore never saw most of a typical source file (fsfs 1.10.0 behaves the
  same). The lexical index now gets the file's whole normalized text; the
  embedders keep the bounded text, which is already longer than their input
  windows. On this repository's 524 Rust files, looking up 200 functions
  defined past the first 2,000 characters (seed 20260923) by name with
  lexical-only search found the defining file in the top 10 for 5 of them
  before and 199 after; the default hybrid search's refined results found it
  for 47 before and 198 after. On the BEIR corpora, where 5-15% of documents exceed
  2,000 characters, lexical-only nDCG@10 moved by +0.005 on SciFact and +0.002 on
  NFCorpus (neither significant) and by -0.005 on ArguAna (significant, small).
  Indexing the code took the same 21 s; the lexical index grew
  from 24 MB to 84 MB, since it now holds the whole text, and the indexing
  peak RSS from 1.06 to 1.30 GB. An existing index picks up the whole text
  the next time `fsfs index` runs over it. Append-batch documents in a
  complete-generation store are still truncated.

- **Indexing with the quality tier uses a third of the memory, and default
  `fsfs index` works again (GH #43).** The MiniLM quality embedder ran up to
  64 texts through ONNX Runtime at once (256 in fsfs 1.10.0). Its scratch
  memory grows with texts per run times padded length squared, and the
  runtime keeps the peak. Indexing BEIR NFCorpus (3,633 abstracts) with
  default models peaked at 18.1 GB RSS with fsfs 1.10.0 and 5.8 GB on `main`,
  where the RSS check added for #43 then stopped default-config indexing at
  the 2048 MiB `pressure.memory_ceiling_mb` on NFCorpus and SciFact. Runs of
  four texts peak at 1.8 GB on both corpora, and those indexes complete under
  the default setting. The stored vectors are byte-identical (a text's vector
  does not depend on the texts sharing its run; real-model test
  `minilm_vectors_do_not_depend_on_batch_neighbours`), and indexing is no
  slower. The two models alone take 1.3 GB, so the default setting leaves
  about 14% headroom on a 64-core host.

- **The default fast model starts in a third of the time and ~570 MB less memory
  (GH #46).** `tokenizers` builds potion-multilingual-128M's 500,353-piece
  Unigram vocabulary as a trie with one hash map per node, about 1.1 million
  maps. A compact model now stores the same trie in sorted arrays and ports
  the library's segmentation exactly; the rest of the tokenizer is still the
  library's, loaded from the same `tokenizer.json`, and WordPiece models such
  as potion-base-8M are unaffected. Same host, receipted default models,
  interleaved runs: a cold `fsfs search --no-daemon` went from 2.25 s and
  1.40 GB peak RSS to 1.05 s and 0.83 GB (tokenizer build 1.06 s to 0.24 s);
  a warm `fsfs serve` from 1.31 GB to 0.74 GB RSS; indexing BEIR NFCorpus from
  1.77 GB to 1.20 GB peak in the same time, which leaves about 41% headroom
  under the 2048 MiB default ceiling. Token ids match the library on 23,261
  real texts (BEIR SciFact, NFCorpus and ArguAna documents and queries) plus
  randomized adversarial inputs, and the NFCorpus vector files are
  byte-identical. The 512 MB embedding matrix is then read with parallel
  positional reads straight into the final matrix (same bytes and decode):
  that step went from 369 ms to 35 ms, and a cold search to 0.73 s.

- **Smaller opt-in fast models: `potion-base-8M` and `potion-base-32M` (GH #50).**
  `[indexing] fast_model` now selects the Model2Vec model that is actually
  loaded; before, it only fed `status`/`doctor` output and every load used
  `potion-multilingual-128M`. Both English models are pinned (revision, size
  and SHA-256 per file), listed by `fsfs download-models --list`, acquired only
  explicitly and loaded only when selected. Each is a distinct vector space: an
  index built with one is refused by another, and an unrecognized `fast_model`
  is a configuration error. They drop the WordPiece `[UNK]` token before
  pooling, as reference `model2vec` does; on eight reference texts (three with
  `[UNK]`) both match `model2vec` 0.9.0 within 1e-5 per component. The default
  model's manifest, certificate and fingerprint are unchanged. On a 56-file
  corpus a cold `fsfs search --no-daemon` delivering REFINED took 2.3 s and
  1.40 GB peak RSS with the default, 0.53 s and 0.41 GB with 32M, and 0.44 s
  and 0.31 GB with 8M (release build, models with verification receipts,
  median of seven runs). Retrieval quality
  of the English models relative to the default is not measured.
  [Selection and models](https://github.com/Dicklesworthstone/frankensearch/commit/6a717c64c94da0f61e3fd31a69ecaea92c4da21c);
  [registration API](https://github.com/Dicklesworthstone/frankensearch/commit/e438f0d04f7abb99162dd60e58f7657f66029d8c).

- **`--rerank` can apply on real documents.** The rerank stage deadline was
  hard-capped at 300 ms, so on BEIR SciFact abstracts it timed out on every
  query. `[search] rerank_timeout_ms` (env `FRANKENSEARCH_RERANK_TIMEOUT_MS`,
  default 300) now sets it. With a generous deadline the cross-encoder applied
  on all 300 queries at limit 10, p50 554 ms per served request. Measured
  after the Quill chunk-overlap fix below, it changed nDCG@10 by +0.021 on
  SciFact (95% interval −0.003 to +0.045), +0.016 on NFCorpus (+0.009 to
  +0.025) and −0.013 on ArguAna (−0.020 to −0.006): a gain on one corpus and a
  loss on another, so the default deadline stays at 300 ms. The config schema
  now also declares the `rerank` key it had been rejecting.
  [Change](https://github.com/Dicklesworthstone/frankensearch/commit/550915737bf27809af6b1aa670ced03ad7f268eb).

- **Quill no longer indexes and stores chunk overlaps twice.** fsfs rebuilt
  each document's lexical content by joining its overlapping 768-byte
  planning chunks, so every document longer than 768 bytes carried 96
  duplicated bytes per chunk seam, plus a word split wherever a chunk ended
  inside one. That inflated BM25 term frequencies and document lengths, and
  the stored body that `--rerank` and snippets read contained the duplicated
  text. Content is now the original body, each byte once. Lexical-only
  nDCG@10 moved by −0.007 (SciFact), +0.003 (NFCorpus) and +0.002 (ArguAna),
  none significant (paired bootstrap against the previous build). Documents
  already in an index keep the duplicated content until they are indexed
  again; a rebuild rewrites all of them. A retained-generation append test
  that had failed since it was added now passes.

- **First product-path retrieval-quality measurement.** Through `fsfs serve`
  on three BEIR corpora, nDCG@10 (lexical-only / Initial / Refined) is
  0.653 / 0.590 / 0.689 on SciFact, 0.301 / 0.291 / 0.332 on NFCorpus and
  0.315 / 0.336 / 0.363 on ArguAna. Refined is significantly better than both
  on all three. Initial against BM25 alone is mixed: significantly worse on
  SciFact, no measurable difference on NFCorpus, significantly better on
  ArguAna. Reproduce with `docs/quality_harness/fsfs_beir_product_eval.py`.

- **Explain and streams report the cross-encoder.** `fsfs explain` JSON now
  includes the `rerank` component (model, raw logit, sigmoid) for hits the
  cross-encoder scored, and `--stream` emits a `stage = rerank` progress frame
  with the stage's reason code before the results it ordered. Per-hit rerank
  scores in `data.rerank.scores` gain the raw `logit`.
  [Change](https://github.com/Dicklesworthstone/frankensearch/commit/5ccdcbd071e6161f0657a7ac50d982e9761c8fd6).

- **Complete-generation rebuilds and searches reach the executable.** Opting in
  with `FSFS_COMPLETE_GENERATIONS=1` publishes a complete bundle; subsequent
  index/search commands recognize that store. Warm stdio serving admits a
  successor between requests and invalidates its query cache. Invalid selection
  and catalog paths are refused without entering the legacy mutable layout.
  Integration repairs remove a non-Send stdin guard and restore SHA-256 encoding
  with the current dependency API. Forty-two focused unit tests and five real
  executable tests pass, including a Potion-backed successor rebuild, retained
  predecessor, direct/streaming search, and malformed-request recovery followed
  by a cached stdio result. Those checks cover the original stdio integration;
  watcher/socket followthrough is recorded separately below.
  [Executable wiring](https://github.com/Dicklesworthstone/frankensearch/commit/a2bae41dffdf32e1efdf545fad05d2e2a93355e3);
  [warm serving](https://github.com/Dicklesworthstone/frankensearch/commit/a6992b70fa350fc49e1d5f7b8aeb0210311291b7);
  [digest repair](https://github.com/Dicklesworthstone/frankensearch/commit/4f30ffee34e9860e9a0b9a94b31d5e348be7d3cb);
  [executable validation and fixes](https://github.com/Dicklesworthstone/frankensearch/commit/e7808fe60eb20750430b05b8055a6a5d132ace74).

- **Complete stores can publish replacement generations while searches continue.**
  `watch` and `index --watch` coalesce filesystem changes, recheck source authority
  before publication, and retain predecessor generations for existing readers.
  Missing or replaced source roots fail without publishing mass deletions.
  A real-Potion executable test searches through additions, renames, and deletions.
  [Watcher implementation](https://github.com/Dicklesworthstone/frankensearch/commit/1e5aaec55b07535989697e4f023b0f8346a4dc00);
  [integration evidence](CHANGELOG_RESEARCH.md).

- **Complete-generation Unix daemons support buffered and progressive requests.**
  The store owns its socket and singleton lock. Requests refresh the selected
  generation before using cached results; shutdown remains available when the
  selection pointer is damaged. Progressive requests reuse canonical stream
  frames, bound pending output, and refuse unsupported per-request overrides.
  Cooperative deadlines release stalled asynchronous requests without cancelling
  the daemon. Explicit `search --daemon` now forwards buffered CLI requests,
  verifies store/configuration identity, and applies request filters and limits
  without opening local search resources or falling back after a refusal.
  Explicit `--daemon --stream` forwards progressive JSONL/TOON output with
  validated frame identity and terminal completion. Remote errors retain their
  diagnostics and exit status without appending a second response envelope.
  Legacy v4 overlays and complete release qualification remain pending.
  [Socket ownership](https://github.com/Dicklesworthstone/frankensearch/commit/f07ab0251c5fc01d0632915890aba5dd69d319b1);
  [shutdown](https://github.com/Dicklesworthstone/frankensearch/commit/07d90a88879129a7f4729b5ff663a4a90a0dde8e);
  [execution deadlines](https://github.com/Dicklesworthstone/frankensearch/commit/1ea51073c59312f3dbac3936c3d4a7860652d4c6);
  [progressive serving](https://github.com/Dicklesworthstone/frankensearch/commit/07e4838ad09a1dfbe01d9ee4326332776b0188cb);
  [buffered CLI forwarding](https://github.com/Dicklesworthstone/frankensearch/commit/d0d744b8e35edbf045d87342b8793bd4d6ce02a0);
  [progressive CLI forwarding](https://github.com/Dicklesworthstone/frankensearch/commit/ff73d32590236e66a73c405f7cd601ac887c2ff4).

- **`config init` and `config reset` emit reloadable defaults.** On 64-bit hosts,
  directly serializing the unlimited-result sentinel produced an integer TOML
  could not read. `FsfsConfig::to_toml` writes the existing `0 = unlimited`
  spelling while preserving in-memory and JSON values. Regression tests reload
  bounded/unlimited configurations and files written by both command handlers.
  [Fix and tests](https://github.com/Dicklesworthstone/frankensearch/commit/e7808fe60eb20750430b05b8055a6a5d132ace74).

- **fsfs receipt hashes retain JSON insertion order in standalone builds.**
  The CLI now requests the JSON ordering feature directly, rather than relying
  on another workspace member to enable it. This restores the original receipt
  hashes across package selections. Thirteen golden checks, 55 producer-identity
  tests, and 49 config/generation/CLI tests pass, along with strict fsfs Clippy.
  This is focused validation; the complete release gate remains pending.

- **Numeric filters compose with other Boolean clauses after a document is
  deleted ([#49](https://github.com/Dicklesworthstone/frankensearch/issues/49)).**
  Quill validates persisted numeric columns against their original row count,
  while range and set scorers use the live document count shared by other
  query leaves. Previously, a tombstone could make a valid filtered query fail
  with a segment-domain disagreement. Seventeen selected numeric tests,
  including the new tombstone/Boolean regression, pass with strict Quill
  library/test Clippy and formatting.
  [Fix](https://github.com/Dicklesworthstone/frankensearch/commit/86337594e7020836aa34983ba198c44f58123165);
  [constructor migration and regression](https://github.com/Dicklesworthstone/frankensearch/commit/e2eb8d74f57d9c292cac2b139c5e090b97ae3c3d).

- **A second SIGTERM can force shutdown.** SIGINT and SIGTERM now share the
  existing three-second escalation window. The first stop signal requests
  graceful shutdown; either stop signal repeated within that window forces
  exit. This makes the escape hatch available to service supervisors as well
  as interactive Ctrl-C users.
  [Implementation](https://github.com/Dicklesworthstone/frankensearch/commit/6f2ad6096da6304c999c131c50770891e8f048ae).

- **Native hybrid hydration preserves ranked-result provenance.** Hydration
  stages result copies and rejects changes to ranking and source identity
  before publishing enriched results. Physical FSVI row order is checked
  independently of lexical and source ordinals. The focused hydration and
  public provenance suites pass 21 tests with strict Clippy and formatting.
  Nested build futures and snapshot scratch storage also move to the heap.
  [Hydration boundary](https://github.com/Dicklesworthstone/frankensearch/commit/5672f08848bc158f9fdef550eef2d9999e8348a8);
  [public provenance tests](https://github.com/Dicklesworthstone/frankensearch/commit/d7ef46e443e212ae67718fc063aeb57871abc35f);
  [build allocation fix](https://github.com/Dicklesworthstone/frankensearch/commit/1e8d986da5d0d8585f6e271aaa6dd1484d2aec7e).

- **Native hybrid indexes gain staged updates, scoped queries, and caller-clock
  deadlines.** A live index can prepare and install a complete source/vector/
  lexical snapshot while retained readers keep their original generation.
  Admission checks the lexical records against the retained source cohort.
  Immutable query scopes filter candidates before fusion and reranking;
  validated tuning controls fusion weights, candidate counts, and per-tier ANN
  beams. Configured final-page collection retains the original absolute
  deadline rather than starting a fresh budget. Deadlines reject late results
  cooperatively; they do not preempt synchronous model or graph work. These
  opt-in library APIs do not switch the fsfs watcher to the new architecture,
  and their combined-source validation remains pending.
  [Live snapshots](https://github.com/Dicklesworthstone/frankensearch/commit/923e18c71df7dc14e0c14cdc91449cb3241b4c2e);
  [cohort admission](https://github.com/Dicklesworthstone/frankensearch/commit/9f2e2d2bd0809418940ce6da2745abac191a11b6);
  [scoped retrieval](https://github.com/Dicklesworthstone/frankensearch/commit/8b1c89edb78391b794656bd9cbc9b375a9ed3c14);
  [configured deadline collection](https://github.com/Dicklesworthstone/frankensearch/commit/9835ba53318ad23a53ae5a9f18cf261c46240950).

- **Dropping a shutdown coordinator releases its signal listener.** The listener
  now holds a weak reference, so it cannot keep its owner and process-wide
  handlers alive indefinitely. Registration and stop/restart are serialized;
  destruction closes the listener and joins it unless destruction occurs on
  that listener's own thread. Regression tests cover owner drop, repeated
  registration, concurrent stop/restart, and self-join avoidance.
  [Implementation and regressions](https://github.com/Dicklesworthstone/frankensearch/commit/cfcb6831f9693513ec4039a3df349fee11ad84ac).

- **Quill charges cached snapshot document frequencies only for work performed
  ([#41](https://github.com/Dicklesworthstone/frankensearch/issues/41)).** A cache
  hit still polls cancellation but no longer charges dictionary scans that it
  did not repeat. Range, set, and glob expansions reuse the same query-local
  statistics table. The query-work ceiling accounts for one snapshot scan per
  term when the table is active, while retaining actual uncached work below
  its two-segment threshold. This prevents redundant accounting from exhausting
  query budgets as segment counts grow; it is not a measured latency claim.
  [Implementation](https://github.com/Dicklesworthstone/frankensearch/commit/0642c5fc5e3f47cecb4b84453c80fa207b8bca9d).

The archived Quill publication-reuse proposal is outside the compilation tree;
its presence does not enable or qualify a production optimization.
[Candidate status](https://github.com/Dicklesworthstone/frankensearch/commit/83c7ba743d61756369ed43245835712034c427b0).

## frankensearch 0.6.1 — 2026-09-19

Library-family version bump covering the native ANN work that landed after
0.6.0: facade 0.6.1, rerank 0.4.1, fsfs 1.11.0, ops and TUI 0.3.0, and core,
durability, embed, index, lexical, fusion, Quill and storage 0.3.1.
`frankensearch-quill-gauntlet` remains `publish = false`.

**Published to crates.io on 2026-09-19**, tagged `frankensearch-v0.6.1` at
`7cc86150`. No cross-platform binary qualification is claimed, and the fsfs binary
release remains pending.

**Correction to the initial row-provenance diagnosis:** the four remaining
failures reported in [#52](https://github.com/Dicklesworthstone/frankensearch/issues/52)
and [#53](https://github.com/Dicklesworthstone/frankensearch/issues/53) came from
test assertions that treated insertion positions as physical rows. FSVI sorts
records by document-ID hash when saving. For example, the shard written as
`b, d` is stored as `d, b`, so the hit for `b` correctly names physical row 1.
The original progressive fixture stores `a-quality` at row 2 in both tiers,
despite inserting it at different positions. The reported deltas therefore do
not establish a production row-resolution defect.

The follow-up tests check returned rows against their retained source documents
and vectors. The progressive regression retains its original cohort and adds a
cohort where the quality winner really has a different physical row from its
fast-tier counterpart. No production ranking, provenance or persisted-format
code changed. The full default facade test command passes 280 tests with zero
failures and three existing ignored doctests; this does not qualify the separate
full Quill, real-model or binary release gates.

The optional Quill integration tests also needed fixture repairs: calls now use
the public `LexicalWrite` upsert API, exact receipts bind the same ordered
document cohort in both components, metadata values match the public string
map, and Delta rejection is exercised with an actual live Delta publication.
With those repairs, the all-features facade library suite passes 266 tests with
zero failures and one existing ignored test. The same final source snapshot
also passes all 46 cross-component tests, all 23 integration tests with real
semantic models required, and strict all-targets/all-features Clippy. Production
admission checks are unchanged. These results do not close the separate full
Quill, R1 acceptance, or fsfs binary release gates.

The optional hybrid snapshot capture buffer now uses a heap allocation instead
of a 64 KiB stack array. Lexical and native hybrid build stages heap-pin their
nested futures to keep caller futures below the large-future lint threshold.
Callback naming, fixture clones and API documentation also received strict
all-features Clippy fixes.

All 13 published archives were downloaded and checked against crates.io
checksums and their clean `7cc86150` VCS records. The fsfs binary release remains
pending; these registry checks do not qualify a later source revision.

### Delivered capability: native ANN retrieval over sealed source cohorts

- **Identity-bound FSVI generations built from source documents.** A generation
  is constructed against the producer identity that made it, so vectors cannot
  be silently reused across producers. [Implementation](https://github.com/Dicklesworthstone/frankensearch/commit/6852e79a830c402ea4e55eb79eda3373c618dfc3).
- **Progressive retrieval with lazy cross-encoder reranking.** Candidates are
  pinned first and the cross-encoder runs only over the retained window, so the
  reranker cost follows the window rather than the candidate pool.
  [Progressive retrieval](https://github.com/Dicklesworthstone/frankensearch/commit/bba8e2098e4c537415f17c65ef8343d99b60c0a9);
  [sharded tiers and lazy quality refinement](https://github.com/Dicklesworthstone/frankensearch/commit/733cb7152c915f6f5147b7ea4a1796186032e38f).
- **Shard generations can be replaced without losing retained readers.** An
  in-flight reader keeps serving from the generation it opened while a
  replacement is published. [Implementation](https://github.com/Dicklesworthstone/frankensearch/commit/cb13593a8a1c3c5f73fb9f467282771ee92ff459).
- **Quill source/vector cohorts seal and reopen without re-embedding.** A
  selected cohort can be sealed, reopened and searched without recomputing its
  embeddings.

### Lexical backend

- **Optional Tantivy lexical backend beside Quill.** Tantivy becomes a selectable
  lexical arm rather than a replacement; the writer is created after embedding
  and never clobbers vectors. [Backend](https://github.com/Dicklesworthstone/frankensearch/commit/b8e74dcad237c46bb2bc078e87546b9f1c0d1118).

### Cancellation and durability

- **Cancellation-safe embedding batch leases.** A cancelled refresh restores its
  leased jobs instead of publishing a fast-only index, and cancellation is
  honoured at refresh-cycle boundaries. [Leases](https://github.com/Dicklesworthstone/frankensearch/commit/105d00904cbfa2608708e9be65b9b9a820dd7311).
- **The generation root is locked until durable publication.** The lock is held
  across publication so a partially written generation cannot be observed as
  complete. [Implementation](https://github.com/Dicklesworthstone/frankensearch/commit/5eb12fe4fcde53654c8451f94dda039bec5f185a).
- Durable anti-rollback floor publication is serialized.

### Reranker numerical parity across architectures

- **A non-fused `f32x8` exponential so NEON matches the x86 producer bit for
  bit.** Fused multiply-add made ARM64 and x86 disagree in the last bits of
  reranker scores, which breaks producer-certificate attestation for a model
  indexed on one architecture and served on another.
  [Implementation](https://github.com/Dicklesworthstone/frankensearch/commit/8020489d55e9e8dba770db20098fb5cf523d0802).

### Windows

- **Publication leases use byte-range locks and no-delete shares**, so a
  published generation cannot be unlinked from under a reader.
  [Implementation](https://github.com/Dicklesworthstone/frankensearch/commit/54a6fdc80af048496be71f0f5cdadc52f4bdf002).
- Unix-only daemon sockets, signal listener fields and directory fsync are now
  correctly cfg-gated, and native-only test helpers are scoped to the platforms
  that support them.

### Installer

- Incumbent installations are preserved and candidate versions must match
  exactly; a same-version full/lite change now replaces rather than performing a
  substring no-op; a failed rollback retains its recovery copy; and provisioning
  covers only the default semantic model pair.

### Repository gate

- `cargo clippy --workspace --all-targets -- -D warnings` and
  `cargo fmt --all --check` pass again. The clippy failures were 15 errors
  confined to `frankensearch/src/native_ann`, alongside 497 rustfmt diffs across
  16 files in the same module. Four suppressions are recorded at their sites with
  the constraint that forces them: a trait impl cannot narrow `-> &str` to
  `-> &'static str`, a callback-typed function cannot drop its `Option`, and a
  cfg-gated platform check returns `Err` on the platforms clippy did not compile.

---

## [frankensearch 0.6.0](https://crates.io/api/v1/crates/frankensearch/0.6.0) — 2026-09-12

Registry-only publication: facade 0.6.0, rerank 0.4.0, and core, embed, index,
lexical, fusion, Quill, storage and durability 0.3.0. All ten downloaded archives
match their registry checksums and record source
[`dd093fb2`](https://github.com/Dicklesworthstone/frankensearch/commit/dd093fb230404ab08be2ed6f27776ed6c4796485),
also the target of the [annotated git tag](https://github.com/Dicklesworthstone/frankensearch/tree/frankensearch-v0.6.0).
No matching GitHub Release exists at the September 12 verification. fsfs, TUI
and ops retain their previous published versions; cross-platform binary and
full release qualification remain pending under `bd-dsbym`.

- **Consumers move together to Asupersync 0.5 and FrankenSQLite 0.4.** The public
  `Cx` boundary requires a shared runtime version; the component and facade
  version bumps reflect that change. Storage and durability use the matching
  registry family. [Dependency boundary](https://github.com/Dicklesworthstone/frankensearch/commit/347be73ebad6d0172df99ec78c394e2095ece8a4).
- **Shadow comparison uses caller-owned blocking capacity.** Missing capacity
  sheds the comparison instead of polling a potentially blocking backend on the
  serving scheduler. Inline execution requires explicit opt-in; cancellation
  remains checked on both paths. [Isolation](https://github.com/Dicklesworthstone/frankensearch/commit/06e053e1003c8ea12ab84dd774279489812de914);
  [admission and pooled regression](https://github.com/Dicklesworthstone/frankensearch/commit/309ae25ad5d21ff8f547335739b8dcdf56ce1dc6).
- **Published mappings survive pathname replacement.** Inspection uses the
  already-open file backing the mapping and releases the descriptor after
  validation. This retains the immutable-file requirement and does not protect
  against in-place mutation. [Implementation and regressions](https://github.com/Dicklesworthstone/frankensearch/commit/8b588964b01ffc00c06f5c43d7969162219dd88e).

The shared change inventory above covers the included loader, producer identity,
HNSW and Quill repairs. Archive publication and source attribution are verified
here; they do not establish a fresh full-suite or performance result.

---

## [fsfs 1.10.0](https://github.com/Dicklesworthstone/frankensearch/releases/tag/v1.10.0) / crates 0.5.0 -- 2026-09-08

Compare: [v1.9.1...v1.10.0](https://github.com/Dicklesworthstone/frankensearch/compare/v1.9.1...v1.10.0)

Both release tags bind to
[`9c5d8867`](https://github.com/Dicklesworthstone/frankensearch/commit/9c5d8867cbbc7edf696a24410a86af08402fc468).

### Delivered capability: native semantic selection and bounded inference

- **Native multilingual quality search.** An explicitly selected native
  multilingual model now reaches indexing, search, doctor, daemon reuse and
  append. Cache admission uses the selected producer identity, and conflicting
  native selections fail before cold initialization can hide the conflict as
  a timeout. Real-model tests cover cross-language retrieval and exact appended
  vectors.
- **An explicit native semantic source profile.** `--no-default-features
  --features semantic-native` builds Model2Vec, native quality inference and
  native reranking without FastEmbed or ONNX Runtime. It defaults to English
  native F32 quality; bare `download-models` provisions its configured fast/quality
  pair. Binary self-update and rollback application are refused for this
  profile, so upgrade it from source; update checks and backup listing remain
  available. Standard full binaries
  retain ONNX as their default quality producer. This does not complete the
  native migration or remove every transitive C/assembler requirement.
- **Caller-owned inference and cancellation.** Native detection, embedding and
  async reranking reject stopped blocking pools, including shutdown races that
  would otherwise run the work on the async executor. Workers check request
  cancellation between chunks and before publishing vectors or scores; an
  already-running tensor kernel is not preempted. Cold reranker initialization
  also uses the caller's pool. The facade's `native` and `rerank` exports now
  expose the same native API, and hash-dependent test/example targets declare
  that requirement so native-only all-target builds can compile.
- **Timeouts preserve useful work without poisoning caches.** Initialized
  quality models survive a timed-out daemon request and remain bound to their
  producer and pool generation. Rerank deadlines cover candidate-file reads,
  capacity waits and inference; expiration preserves the fused results, and
  that partial response does not enter the search cache.
  Cold reranker selection/loading runs on the caller's pool before that stage;
  it is outside the stage timer. Quality initialization admitted before a
  request timeout can finish into the model cache for a later request.
  Reranker discovery retries on later queries after a missing model is
  installed, while each query keeps its own selected-model cache identity.
- **Bit-preserving weight loading.** Aligned little-endian F32 model weights use
  a checked bulk copy; other layouts keep scalar decoding. Tests cover every
  alignment, exceptional float bit patterns and incomplete trailing bytes.
  This is a loading-path improvement, without a certified performance claim.

Representative commits: [multilingual wiring](https://github.com/Dicklesworthstone/frankensearch/commit/e21bfbb831e10c06010ccf9663cabacc8711809d),
[native source profile](https://github.com/Dicklesworthstone/frankensearch/commit/b31e792db48f1ff7149e23b2db94ec57c2d8e44a),
[caller-owned reranking](https://github.com/Dicklesworthstone/frankensearch/commit/19bf219531a6e95923994e84ea4763bd81e64d04),
[rerank deadlines](https://github.com/Dicklesworthstone/frankensearch/commit/e0b7ca7b2d3d8d18047deb5e02214aeb82d7609b),
[retained initialization and retry](https://github.com/Dicklesworthstone/frankensearch/commit/123396648ece10863c67bf4c258732260965da30),
[weight decoding](https://github.com/Dicklesworthstone/frankensearch/commit/4e789c2d62b1e4b9eb45d6e25cf53188aa8228a5).

### Durability and dependency fixes

- **Durability locks end with their operation.** Protection, verification and
  repair explicitly release their file locks even when a duplicate descriptor
  remains open. Reader guards cover sidecar/CRC reads and mapping; a guard
  dropped in another process cannot unlock its creator's live operation.
  Tests retain a real duplicate and exercise actual RaptorQ corruption recovery.
  They establish the lock-lifetime defect; the holder behind the earlier
  intermittent parallel repair failure was not observed.
- **FrankenSQLite 0.3.18.** All 20 locked family members and four database
  consumers advance together from 0.3.17, retaining Asupersync 0.4.10. This
  incorporates upstream WAL journal-switch, read-only reader registration and
  Linux I/O cancellation fixes. The dependency update passed 396 FTS5-enabled
  storage/pipeline tests and commit/rollback reopen probes; no caller API
  migration was needed. See the [upstream release](https://github.com/Dicklesworthstone/frankensqlite/releases/tag/v0.3.18).
- **ChaCha RNG backend correction.** The release lock uses `chacha20 0.10.2`.
  RustCrypto [yanked 0.10.1](https://github.com/RustCrypto/stream-ciphers/pull/583)
  for an SSE4.1 intrinsic in its SSE2 RNG backend. That RNG feature is present
  through the SQLite/PDF closure; the patch fixes it without changing the other
  locked dependency records. This does not claim a locally reproduced UB failure
  or a warning-free dependency audit.

Representative commits: [operation-owned file locks](https://github.com/Dicklesworthstone/frankensearch/commit/bc5e86d198ceb56561ac6d257b70ffba521e6f3c),
[FrankenSQLite qualification](https://github.com/Dicklesworthstone/frankensearch/commit/46ce8a6a690f0495fef8ff4e6449907f95977cc9),
[ChaCha correction](https://github.com/Dicklesworthstone/frankensearch/commit/9c5d8867cbbc7edf696a24410a86af08402fc468).

### Crate publication and index migration

- **Rebuild existing semantic indexes.** All 13 publishable packages receive
  new versions from one source revision. The embedder adapter version changes
  Potion and ONNX manifest fingerprints, so 1.9.x indexes require an explicit
  rebuild from the original documents and configuration. Artifact checksums,
  output certificates and native producer fingerprints remain unchanged.
  Exact historical manifest reconstruction checks retain both 0.2.4 and 0.2.5.
- **Quill version metadata.** New manifests record engine 0.2.4; earlier
  manifest images remain readable and round-trip unchanged. Current oracle
  v7 and built-in profile v6 contracts bind the new crate versions while
  preserving historical identities. Older evidence remains readable but cannot
  admit a new run. The packaging check follows the actual `semantic-support`
  feature composition while retaining negative checks for malformed profiles.

Representative commits: [version and producer provenance update](https://github.com/Dicklesworthstone/frankensearch/commit/1b67c0cb5cdeb6edeb8fa945b52da4d877215bef),
[Quill and packaging contracts](https://github.com/Dicklesworthstone/frankensearch/commit/e82dee232b01243c10017132e5611f47f4e51f2f).

Version set: facade 0.5.0; fsfs 1.10.0; rerank 0.3.0;
core/index/lexical/fusion 0.2.5; embed 0.2.6;
storage/durability/quill 0.2.4; tui/ops 0.2.1. All 13 public crate archives match
their verified packages and this source revision. The ops crate remains
experimental. No performance win or complete native migration is claimed.

The final release revision passed all ten stages of the unchanged repository
quality gate, including seven real-model end-to-end tests. Six binary variants
were built with DSR on real hosts; GitHub Actions remained disabled.
All nine fresh public-registry consumer configurations passed, including actual
Quill and Tantivy matching/absent-term queries in the combined-feature run.
Five public installers and six actual 1.9.1 updates installed the expected binary
hashes and capability profiles.
The [crate bundle](https://github.com/Dicklesworthstone/frankensearch/releases/tag/crates-v0.5.0)
contains the actual public archives and a per-file evidence manifest. Its README
distinguishes surviving originals, reconstructed summaries and repeated Linux
checks after the original temporary evidence directory disappeared.

The full Linux x86_64 GNU binary requires glibc 2.43 or newer. Full Linux and
Apple Silicon binaries passed real Potion/ONNX indexing, refined search and
native reranking with the stock 500 ms quality budget. These checks do not
establish a universal cold-start deadline. Linux ARM lite ran under QEMU and
Intel macOS lite under Rosetta; neither is native hardware qualification.

The executed 1.9.1 index migration retained its existing 5,000 ms quality budget.
Search and append refused incompatible generations without changing the index;
rebuilding restored both search phases and subsequent appends. Rebuild using
the original documents and configuration:

```bash
fsfs index /original/source --full --index-dir /existing/index --config /original/config.toml
```

For this upgrade, the changed producer fingerprint triggers generation
replacement. Keep the original inputs; unchanged model bytes alone do not make
an older index compatible.

### Workstreams

Closed workstreams: [bd-durability-lock-release-v5lj4](https://github.com/Dicklesworthstone/frankensearch/blob/9c5d8867cbbc7edf696a24410a86af08402fc468/.beads/issues.jsonl#L778)
records the descriptor-lifetime reproduction, repair and full-gate evidence.
The native work advances [bd-2ba5](https://github.com/Dicklesworthstone/frankensearch/blob/9c5d8867cbbc7edf696a24410a86af08402fc468/.beads/issues.jsonl#L102),
which remains open: ONNX is still the standard quality producer and the native
profile does not establish every native-default or toolchain criterion.
[bd-apqfa](https://github.com/Dicklesworthstone/frankensearch/blob/9c5d8867cbbc7edf696a24410a86af08402fc468/.beads/issues.jsonl#L711)
defines the release scope of six binary variants and 13 crates; the linked record is the frozen
release-source snapshot, before publication.

## [v1.9.1](https://github.com/Dicklesworthstone/frankensearch/releases/tag/v1.9.1) -- 2026-09-07

Compare: <https://github.com/Dicklesworthstone/frankensearch/compare/v1.9.0...v1.9.1>

Self-update now preserves the compiled Linux ABI and the full/lite capability
profile. Previously a Linux GNU binary selected the MUSL lite archive, removing
its semantic loaders despite a successful version update. Apple Silicon lite
builds also selected the full archive. Artifact selection now requires the exact
profile; an unavailable semantic build cannot silently become lite.

When upgrading an older Linux full binary, use the standard installer: the
artifact choice is made by the old executable, which this patch cannot change.
Older Apple Silicon lite installations should use `install.sh --lite` to retain
their profile.
The fix is covered against the six published 1.9.0 archives, including the
same-platform full/lite distinction and refusal of a missing semantic profile.

Six binary variants and two full installer aliases were published from
[`9d132a03`](https://github.com/Dicklesworthstone/frankensearch/commit/9d132a0315e12da0442aa7a943852091fe043037).
The unchanged quality gate passed all 10 stages. Linux and Apple Silicon full
binaries passed fresh indexing, refined search, applied native reranking, and
doctor. Direct 1.9.0 index opening and rollback preserved both vector files.
The 1.7/1.8 rebuild requirement and large-corpus refinement timeouts documented
under 1.9.0 remain; this patch does not change search performance or model identity.

## [crates-v0.4.3](https://github.com/Dicklesworthstone/frankensearch/releases/tag/crates-v0.4.3) -- 2026-09-07

The crate bundle shares the v1.9.1 source commit. All 13 publishable members,
including facade `frankensearch 0.4.3` and `frankensearch-fsfs 1.9.1`, passed
package build verification and dry runs before publication. Every downloaded
public archive matches its registry checksum and the verified source revision.
The external public-registry consumer passed nine feature configurations,
including Quill, Tantivy interoperability, full, and the combined feature set.

The binary lock retains FrankenSQLite 0.3.17. Upstream published compatible
0.3.18 after the dependency freeze; the fresh public consumer resolves and
passes with that patch and Asupersync 0.4.10. The ops crate remains experimental.

## [v1.9.0](https://github.com/Dicklesworthstone/frankensearch/releases/tag/v1.9.0) -- 2026-09-07

Compare: <https://github.com/Dicklesworthstone/frankensearch/compare/v1.8.0...v1.9.0>

- **FrankenSQLite 0.3.17.** All 20 database packages move together from 0.3.8;
  storage, durability, fsfs, and ops require the updated family. The release
  includes upstream fixes for prepared-read transaction release, cross-process
  WAL visibility, FTS5 maintenance, and savepoints. Native builds now require
  the C/assembler driver used by the upstream `stacker` / `psm` dependency.
- **Native quality inference is available explicitly.** Install
  `all-minilm-l6-v2-native` with `fsfs download-models`, then select
  `indexing.quality_model = "all-MiniLM-L6-v2-native"`. Its F32 producer runs on
  a caller-owned blocking pool, checks its output certificate before exposing
  an identity, and uses that identity for index, cache, and daemon admission.
  Native artifact loads now reuse an unchanged verified installation receipt
  for the exact registered producer. Missing, stale, foreign, and malformed
  receipts still require full artifact verification. The existing 500 ms
  native refinement test still times out with the stock debug binary; release
  executables have a separate documented validation lane. ONNX remains the
  default quality backend; the complete native migration is still open.
- **Search policies reach the product.** Quality weighting and bounded
  refinement apply to in-process and daemon searches. Timeout preserves Initial
  results while the owned worker finishes. Native cross-encoder reranking is
  wired through `fsfs search --rerank`, with cache keys bound to the selected
  reranker. Quality retrieval can discover candidates outside the fast pool.
- **Watch recovery retains work.** Failed vector jobs remain queued, and a
  restart replays the startup scan. JSON output and explicit fast-only requests
  follow the effective search policy; default document catalogs are scoped to
  the index root.
- **Crate bundle candidate:** facade 0.4.3; core/index/lexical/fusion 0.2.4;
  embed 0.2.5; rerank 0.2.6; storage/durability/quill 0.2.3; tui/ops 0.2.0;
  fsfs 1.9.1. Publication is pending validation. The publish contract and
  fresh-process logging receipts bind the audited Asupersync 0.4.10 identity
  and FrankenSQLite 0.3.17 family.

- **Quill reclaims merge-retired segment files under a busy writer; `QuillIndex::collect_garbage`; frankensearch 0.4.3 / frankensearch-quill 0.2.3** ([cass#453](https://github.com/Dicklesworthstone/coding_agent_session_search/issues/453)). A folded segment became collectable only after *three* clocks had run: its own mtime, its retirement receipt (`seg-<id>.fslx.retired`, stamped by the publication that dropped it from both MANIFEST slots), and a manifest-level floor measured from the **latest** publication. That third clock reset on every publish, so an embedder that publishes more often than the 300 s grace never reclaimed anything: a cass archive accumulated 1,642 folded inputs (4.2 GB) behind one live segment across back-to-back incremental runs, and only a run that happened to start >300 s after the previous publish ever swept them. The floor was redundant for receipted segments: the receipt is made durable *before* the slot renames that complete the retirement, so it strictly precedes the last instant any reader could have obtained a referencing MANIFEST through either slot, and grace measured from it already gives every such reader the full window (a segment a reader has mapped survives its unlink). `sweep_garbage_directory` now ages a receipted segment from its receipt alone; the manifest-level floor still gates the pre-supersession case where no receipt can exist. `KeeperWriter::collect_garbage` is exposed through `QuillIndex::collect_garbage` so a long-lived or frequently publishing writer can sweep without reopening. Tests: `later_publications_do_not_postpone_a_receipted_retirement` (replaces the test that pinned the reset), `retired_merge_inputs_are_reclaimed_while_an_older_reader_keeps_working` (a reader on the pre-merge generation keeps answering from its mapped inputs after the sweep unlinks them), `interrupted_sweep_leaves_only_a_stale_receipt_that_the_next_sweep_reclaims`. The gauntlet's built-in engine profile receipt moves to v5 for the quill 0.2.3 pin (v4 stays archive-valid).

- **`frankensearch-index` compiles for `x86_64-pc-windows-msvc` again** ([#42](https://github.com/Dicklesworthstone/frankensearch/issues/42), [`ef9fbf2f`](https://github.com/Dicklesworthstone/frankensearch/commit/ef9fbf2f)). The generation-root work merged between v1.7.0 and v1.8.0 failed `cargo check` for the MSVC target with ten name/type-resolution errors: a `use std::os::unix::ffi::OsStrExt` sitting inside `check_closure` with no `cfg` around it, `GenerationRootError::with_raw_os_error` gated to Linux/macOS while the platform-independent authority publisher calls it, and the fallback `platform` module missing `write_lock_range`, `write_control_range` and `read_lock_image` — three entry points that same portable code names — plus an unimported `GenerationRootEntry` in its `inventory` signature. The closure check now uses the portable `OsStr::as_encoded_bytes` (byte-identical to the Unix view, and every use is a whole-string or ASCII-suffix comparison), `with_raw_os_error` is ungated, and the fallback module carries the three missing stubs, which are provably unreachable because its handle types are uninhabited. Generation roots remain a Linux/macOS feature: off those platforms every entry point still fails closed with `GenerationRootErrorKind::UnsupportedPlatform`, and that degradation is now documented in `AGENTS.md`. `scripts/quality-gate.sh` grows a `cross` stage — `cargo check -p frankensearch-index --target x86_64-pc-windows-msvc`, which needs only the target's `std`, never a Windows host or a linker — so the class of regression is caught from any dev host (`QUALITY_GATE_CROSS_TARGET` picks another triple; `QUALITY_GATE_ALLOW_CROSS_SKIP=1` downgrades a missing `std` to a SKIP).
- **The query daemon answers ~4x sooner; the product envelope is receipted** (bd-8j5dc, bridge Gap #3 product half). `crates/frankensearch-fsfs/tests/fsfs_latency_receipt.rs` (opt-in, `FRANKENSEARCH_PERF_RECEIPT=1`, release) drives the real `fsfs` binary with the registered models over the same 1,000-file corpus: `fsfs index` end to end, three cold `--no-daemon` searches, a `:ready` handshake floor, 50 one-request-per-connection daemon queries and 20 reranked ones, all with client wall times, phases, cache hits and the model/host/binary fingerprints; the gate's `perf` stage runs it after the library lane and writes `docs/evidence/perf/fsfs-latency-<date>-<host>.json`. The first run exposed a fixed cost: the daemon's accept loop slept a flat 50 ms whenever no connection was pending, so a query arriving right after the previous one waited out that sleep (p50 50.3 ms, p99 52.8 ms for a 5 ms search). The accept poll is now adaptive, 1 ms for two seconds after the last accepted connection and 50 ms when idle; the committed receipt measures daemon-served `fsfs search` at p50 12.7 ms / p95 13.9 ms / p99 14.8 ms (`:ready` round trip 1.1 ms), `--rerank` through the daemon at p50 233 ms, `fsfs index` at 14.1 s for 1,000 files (26.9 MB), and cold start at 3.3 s. The README envelope cites these rows as *product receipt*. The lane also measures watch mode (bd-thic0, bridge Gap #28): the watcher now logs one `fsfs watch batch applied` line per applied batch with `oldest_event_age_ms` (event observed to batch applied) and `apply_ms`; the receipt writes 20 files one at a time into a watched corpus and reads those lines: event-to-applied p50 725 ms, p95 848 ms (the 500 ms debounce plus p50 224 ms ingest into both tiers), all 20 files searchable from a fresh process after the watcher's graceful exit. Host-pressure sampling is pinned for that section because a saturated host pauses the watcher by design, and the receipt records the pin.
- **Measured latency and index-cost envelope** (bd-8s0nf, bridge Gap #3). `frankensearch/tests/latency_receipt.rs` is an opt-in (`FRANKENSEARCH_PERF_RECEIPT=1`) release-profile lane: a deterministic 1,000-document prose corpus is indexed through `IndexBuilder` with the registered potion + MiniLM stack and the Quill arm, then 50 timed hybrid `TwoTierSearcher` queries report p50/p95/p99 for the INITIAL yield, the phase-2 work and the refined delivery, per-stage timings, phase-2 skips with their reason, index wall/embed/lexical time, artifact sizes, RSS, and host, git and test-binary fingerprints. `FRANKENSEARCH_PERF_RECEIPT_MAX_REFINED_P95_MS` turns it into a threshold check (verified to fail on a planted bound). The gate gains an opt-in `perf` stage that runs it and writes `docs/evidence/perf/library-two-tier-latency-<date>-<host>.json`; the first receipt is committed and the README envelope now cites it: on this host the library delivers INITIAL at p50 0.40 ms and REFINED at p50 5.5 ms / p99 7.8 ms (40 of 50 queries refined; 10 short-keyword queries were answered by the lexical arm), MiniLM embeds a short query in ~5 ms, and indexing 1,000 documents with both tiers costs 17 s, against the README's previous `< 15 ms` / `~150 ms` / `~130 ms` targets. A second receipt at 10,000 documents (`FRANKENSEARCH_PERF_RECEIPT_DOCS=10000`, `library-two-tier-latency-10k-20260903-thinkstation1.json`) puts the fast-tier vector search at p50 0.29 ms, INITIAL at p50 1.0 ms and REFINED delivery at p50 7.6 ms / p99 11.0 ms, with indexing at 190 s (16.8 ms per document for both tiers), so the 10K row is measured rather than a target.
- **Library two-tier proven with the real models; the facade's tests run in the gate** (bd-9sxov, bridge Gap #12). `frankensearch/tests/integration.rs` gains `real_models_two_tier_search_yields_refined_through_the_public_api`: `IndexBuilder` with the auto-detected stack from the registered cache (potion fast tier + MiniLM quality tier, the models `fsfs` ships) writes both tiers and `TwoTierSearcher` yields INITIAL then REFINED with the quality tier searched and the relevant document in the head; it skips with a message when no full semantic stack is installed and `FRANKENSEARCH_REQUIRE_SEMANTIC_E2E=1` turns that skip into a failure. `scripts/quality-gate.sh` gains a `facade` stage (`cargo test -p frankensearch --tests --features hybrid`, 142 tests, the real-model lane required when the registered models are present) in the default stage list, and an opt-in `examples` stage that runs `frankensearch/examples/run_all.sh`; until now the library crate's integration tests were executed by nothing. The fusion sync/async parity test compares `phase2_vectors_searched` exactly instead of as a boolean.
- **Cross-encoder rerank stage in the product** (bd-7as5x, bridge Gap #8). `fsfs search --rerank` (config `search.rerank`, env `FRANKENSEARCH_RERANK`) re-scores the REFINED head with the pure-Rust frankentorch cross-encoder (`ms-marco-MiniLM-L-6-v2`, int8 BERT) and reorders it; the payload gains a `rerank` block (`status`, `reason_code`, `candidate_budget`, `reranked_hits`, `elapsed_ms`, `model`, per-hit `scores`) and `fsfs explain` prints the reranker score. The stage runs only on request: the model is loaded once per process and shared by the query daemon (the request carries the client's `rerank`, and the daemon's hot cache keys on it). Without a verified model the search keeps its fused order and reports `query.stage.rerank.disabled.unavailable`; a fast-only search reports `query.stage.rerank.disabled.no_quality` on the INITIAL phase it returns. The `ms-marco-minilm-l-6-v2` manifest now provisions `model.safetensors` (90.9 MB, pinned commit `c5ee24cb`) beside the ONNX export, so `fsfs download-models ms-marco-minilm-l-6-v2` installs everything the native backend needs; the reranker crate's real-model tests resolve that cache (or `FRANKENSEARCH_RERANK_MODEL_DIR`) instead of a macOS-only fixture path and pass on Linux against the parity reference. fsfs cargo feature `rerank` (default on) carries the dependency.
- **One catalog per index root** (bd-3tym7). `storage.db_path` now defaults to `{index_dir}/catalog.db`, the leading token standing for the resolved index root, instead of one global `~/.local/share/fsfs/fsfs.db`. The catalog is keyed by relative document path, so with a shared catalog a file already seen under another project counted as "unchanged" and watch mode wrote no vectors for it in a second root. `~/...` and absolute paths keep a shared catalog as an explicit choice; every consumer (watch ingest, status, doctor probes, tombstone cleanup, disk budget) resolves the path the same way. **Behaviour change:** an existing global catalog is no longer read; the first watch batch under a root simply ingests changed files as new.

---

## [1.8.0] -- 2026-09-02

Compare: <https://github.com/Dicklesworthstone/frankensearch/compare/v1.7.0...v1.8.0>

fsfs 1.8.0 (library line unchanged at `frankensearch 0.4.2`). Release commit 66341808; `scripts/quality-gate.sh` passed 7/7 on it (fmt, check, clippy `-D warnings`, workspace lib tests, fsfs test binaries, real-model e2e, executable quick-start) on 2026-09-02T09:26Z. Assets: `fsfs-lite-1.8.0-{x86_64,aarch64}-unknown-linux-musl`, `fsfs-lite-1.8.0-{x86_64,aarch64}-apple-darwin`, `fsfs-1.8.0-x86_64-unknown-linux-gnu`, `fsfs-1.8.0-aarch64-apple-darwin` (each `.tar.xz` + `.sha256`) and `SHA256SUMS`.

### Two-tier product, daemon lifetime, mutation parity, and the dsr gate (2026-09-01 .. 2026-09-02)

Landed on `main` from the 2026-09-01 reality check ([`docs/evidence/reality-check-20260901.md`](https://github.com/Dicklesworthstone/frankensearch/blob/main/docs/evidence/reality-check-20260901.md)) and its bridge plan ([`docs/planning/BRIDGE_PLAN_2026-09-02.md`](https://github.com/Dicklesworthstone/frankensearch/blob/main/docs/planning/BRIDGE_PLAN_2026-09-02.md)):

- **fsfs is the two-tier product the README describes.** `fsfs index` now builds the quality-tier generation (`vector/quality.fsvi`, all-MiniLM-L6-v2, 384-d) next to the fast tier (potion-multilingual-128M, 256-d) under the same publication lease, and search emits INITIAL then REFINED: `query.stream.initial_ready` / `query.stream.refined_ready` on the stream, and the typed planner reason `query.stage.quality.disabled.unavailable` when a generation carries no quality tier ([`d9a53ce0`](https://github.com/Dicklesworthstone/frankensearch/commit/d9a53ce0), [`aefa607f`](https://github.com/Dicklesworthstone/frankensearch/commit/aefa607f)). `status` and `doctor` report both generations (`quality_generation_id`, `quality_generation_dimension`). **Behaviour change:** index time includes the MiniLM pass. Fast-only indexing/search is selected by the `strict` pressure profile (`FRANKENSEARCH_PRESSURE_PROFILE=strict`); `--fast-only` and `FRANKENSEARCH_FAST_ONLY` are rejected under the default `performance` profile, and that rejection is now printed on stderr at the command that asked for it instead of surfacing only under `fsfs config` ([`31903318`](https://github.com/Dicklesworthstone/frankensearch/commit/31903318); README corrected in [`e820b486`](https://github.com/Dicklesworthstone/frankensearch/commit/e820b486); whether the flag should override the profile stays open as bd-k7x34).
- **Query daemon lifetime.** `fsfs search --daemon` / `serve --daemon` detach with `setsid` and no longer die with the shell that spawned them (the parent-death signal is gone); `--idle-timeout-ms` (default 600000, `0` keeps it persistent) exits an idle daemon; search loads only the fast tier eagerly and the quality tier lazily ([`2635f1f8`](https://github.com/Dicklesworthstone/frankensearch/commit/2635f1f8)).
- **One-shot mutations reach every arm.** `append-batch` writes appended documents into the Quill lexical generation (BM25 rank, `in_both_sources`) as well as both vector tiers; `delete` tombstones the lexical arm and both vector tiers; `delete --prefix` scans WAL-only documents ([`367f894a`](https://github.com/Dicklesworthstone/frankensearch/commit/367f894a), [`b8f841d7`](https://github.com/Dicklesworthstone/frankensearch/commit/b8f841d7); lexical append/delete [`5d228943`](https://github.com/Dicklesworthstone/frankensearch/commit/5d228943), bd-a2hct). Two follow-through fixes in [`e820b486`](https://github.com/Dicklesworthstone/frankensearch/commit/e820b486): a one-shot mutation now **commits** the Quill generation (a flush alone leaves the documents in the accumulator, invisible to readers), and every in-place mutation (`append-batch`, `delete`, `compact`, the compaction daemon) first asks a live query daemon to exit over its socket and retries the writer open, because the now long-lived daemon held the FSVI map lock and refused mutations for up to its idle timeout after any search.
- **Compaction daemon control.** `fsfs daemon` publishes `daemon.pid` under the index root; `fsfs daemon --stop` sends SIGTERM and waits for the exit (a stale pid file is cleared); `--idle-timeout-ms` exits after a quiet period; the help text names the real `--poll-ms` flag ([`5d228943`](https://github.com/Dicklesworthstone/frankensearch/commit/5d228943)).
- **`explain` accepts what search prints.** `fsfs explain <rank|R-id|path>` resolves the 1-based rank or a path from the last search, not only the `R0` session ids that no output format prints; BM25 `tf`/`idf` placeholders are flagged with the new `bm25_stats_unavailable` warning instead of posing as measurements ([`31903318`](https://github.com/Dicklesworthstone/frankensearch/commit/31903318), bd-iw2w9).
- **`status` stops counting a global catalog as index bytes.** `metadata_bytes` and `size_bytes` cover the index root only; `catalog_path` / `catalog_bytes` report the catalog wherever it lives, so an empty index directory reports zero bytes ([`31903318`](https://github.com/Dicklesworthstone/frankensearch/commit/31903318), bd-f8j9z).
- **Vector compaction no longer warns about the WAL it just merged.** `rewrite_index` reloaded the new generation while the superseded sidecar was still on disk, so every `fsfs index` printed `discarding stale/mismatched WAL entries` for data that was already durable; the sidecar is now removed before the reload ([`5d228943`](https://github.com/Dicklesworthstone/frankensearch/commit/5d228943), bd-k1vcc).
- **Both vector generations get RaptorQ protection like Quill segments** (bd-9ekrw). `frankensearch-durability`'s `FsviProtector` had no consumer; `fsfs index` now writes `vector/index.fsvi.fec` and `vector/quality.fsvi.fec` under the publication lease, `fsfs compact` and the compaction daemon refresh them after every rewrite, and `fsfs compact` restores a generation from its sidecar before merging when the bytes drifted (unrepairable damage is a typed `IndexCorrupted` error). In-place tombstones (`delete`, watch-mode deletes) remove the sidecar instead of leaving one that would resurrect the record; `fsfs doctor` reports `durability.vector_sidecars` as intact / unprotected / corrupted. Pinned by a unit test that protects, flips a byte, sees the corruption, repairs it byte-for-byte, and sees the tombstone invalidation.
- **`frankensearch-index` compiles for x86_64 macOS again.** The generation-root host checks (a1990de7) gated their macOS platform helpers on `aarch64` while their callers were unconditional, so the `x86_64-apple-darwin` lite asset could not be built; the gates now cover all of macOS, in the source and in the manifest's target-specific `rustix` dependency (the arm64 and x86_64 branches use the same calls; the arm64-host-only test modules keep their gate).
- **A stale RaptorQ sidecar can never restore old bytes.** The index crate now drops `<fsvi>.fec` whenever the main file's bytes change (compaction, vacuum, `finish`, in-place tombstones); a watcher's shutdown compaction had left the one-shot sidecar in place, and the next `fsfs compact` would have "repaired" the merged generation back to its pre-compaction contents. Publishers re-protect after they finish writing, so a generation is either protected for its exact bytes or reported as unprotected by `doctor`.
- **Watch mode feeds the quality tier** (bd-orb50). With a storage catalog configured (the default), a watched create or update enqueued only the fast-tier embedding job and the quality tier fell behind (`doctor`: "the tiers have diverged"), so REFINED never ranked the new content; the quality vector is now written inline on the same batch, as the direct path always did. Pre-existing in v1.7.0.
- **Watch mode's search limit is now stated.** While `fsfs index --watch` runs, the watcher holds the vector generations' exclusive writer lock, so `fsfs search` from another process and the query daemon are refused with `fsvi.map_lock` until it stops (unchanged since the map lock landed; v1.7.0 behaves the same); files are ingested and become searchable the moment the watcher exits. README says so; the lock-free design (WAL tombstones so a published generation is immutable) is bd-z2nfa.
- **Watch mode waits for its writer lock instead of dying at startup** (bd-ql03m). `fsfs index --watch` opens the vector generations' writer seconds after the same process published them, and an intermittent `fsvi.map_lock` refusal (reproduced 5/6 in plain runs, absent under tracing, gone after 30 s) killed the watcher right after the summary line. The live pipeline now waits up to 30 s, logging the wait; the index crate gained map-lock lifecycle tracing (`RUST_LOG=frankensearch_index::map_lock=debug`) so the holder can be named the next time it is seen. Root cause still open on the bead.
- **In-place tombstones are visible to generation fingerprints on every filesystem.** A main-generation `soft_delete` writes flags through the shared FSVI mapping; on tmpfs a write to an already-dirty page never bumps mtime/ctime, so the metadata fingerprint that retained search resources (the query daemon) rebind on said "same generation" and kept serving tombstoned records. The index now touches the file's timestamp after such writes; pinned by an index-crate test and by the fsfs rebind test under a tmpfs temp dir.
- **`fsfs update` verification survives `ETXTBSY`.** Executing the just-written binary retries for up to 500ms on `ExecutableFileBusy` (a sibling fork still holding the write descriptor) at both the update and rollback sites ([`5f5b0c40`](https://github.com/Dicklesworthstone/frankensearch/commit/5f5b0c40) for the test fixture; production sites in [`5d228943`](https://github.com/Dicklesworthstone/frankensearch/commit/5d228943), with unit tests that hold the image open for writing).
- **One quality gate, run through dsr.** `scripts/quality-gate.sh` (fmt, check, clippy `-D warnings`, lib tests, fsfs tests, real-model e2e, quick-start) is the whole gate and runs on real hosts via `dsr quality --tool frankensearch`; there is no GitHub Actions lane ([`aefa607f`](https://github.com/Dicklesworthstone/frankensearch/commit/aefa607f), 7/7 receipt in [`fba1a8f4`](https://github.com/Dicklesworthstone/frankensearch/commit/fba1a8f4)).
- **Docs truth pass and small fixes.** Precedence, publish lane, model bundling, rerank status, the `unsafe` policy, and the crate map in README/AGENTS now match the code ([`5d14c8f7`](https://github.com/Dicklesworthstone/frankensearch/commit/5d14c8f7)); `search --help` is a help request, not a query ([`c840926c`](https://github.com/Dicklesworthstone/frankensearch/commit/c840926c)); beads comment-id collisions repaired and the Quill-by-default ruling recorded ([`d8336095`](https://github.com/Dicklesworthstone/frankensearch/commit/d8336095)).

### Opt-in multilingual native embeddings and crates.io patch release (2026-08-28, gh#40)

- `frankensearch 0.4.2` adds the distinct `paraphrase-multilingual-minilm-l12-v2` embedding space, backed by its real XLM-R Unigram tokenizer and all 12 Frankentorch encoder layers. The immutable manifest pins the upstream revision and exact checksums for weights, tokenizer, configuration, and tokenizer metadata; acquisition remains explicit and the model is never auto-selected.
- The multilingual model deliberately does not reuse the existing `minilm-384` identity despite sharing its 384-dimensional geometry. Loaders and persisted identity checks fail closed across the two spaces, and operators must fully backfill then atomically publish a new semantic generation when switching.
- Frozen-model proof covers Chinese-to-English and English-to-Chinese retrieval, mixed source-code/text input, bit-exact repeat inference, topology/tokenizer attestation, latency, and bounded peak memory. The native weight loader now discovers contiguous encoder depth and transfers large tensors into inference sessions without retaining avoidable duplicate buffers.
- The changed crates advance to `frankensearch-embed 0.2.4`, `frankensearch-rerank 0.2.5`, and the `frankensearch 0.4.2` facade. Unchanged members retain their existing published versions, avoiding unrelated semver and durable-format churn.

### Windows Quill writer admission and crates.io patch release (2026-08-27, gh#39)

- `frankensearch-quill 0.2.2` and the `frankensearch 0.4.1` facade add native Windows writer admission using the standard library's OS-backed exclusive file lock. Retained no-delete, no-follow handles bind the admitted directory and `LOCK` path to stable Windows file identities; contention remains a typed busy result, while unsafe lock artifacts and identity drift fail as corruption.
- The unchanged facade dependencies receive provenance-only patch bumps from this exact release source: `frankensearch-core 0.2.3`, `frankensearch-durability 0.2.2`, `frankensearch-embed 0.2.3`, `frankensearch-fusion 0.2.3`, `frankensearch-index 0.2.3`, `frankensearch-lexical 0.2.3`, `frankensearch-rerank 0.2.4`, and `frankensearch-storage 0.2.2`. This keeps the ten-crate facade publication closure content-addressed instead of reusing versions already occupied by the older `0.4.0` source commit; only Quill and the facade contain behavioral changes.
- Windows generation claims use exclusive creation, and segment, MANIFEST, durability-sidecar, recovery, and `CURRENT` publication use write-through atomic moves. Native tests exercise cross-process acquire/busy/release/reuse, lock replacement/non-file refusal, and the real writer create -> publish -> reopen path.
- Descriptor-relative garbage collection remains explicitly unavailable on Windows. Writer open logs that typed non-claim instead of manufacturing an empty successful sweep; the Unix GC implementation is unchanged.

### crates.io publication of the library line (2026-08-24, gh#416)

The whole current library line is on crates.io for the first time, published bottom-up with every crate at a fresh, never-used version (registry 0.3.2 / 0.2.x entries from the earlier attempt were stale same-version twins of older trees and are superseded, never overwritten):

- `frankensearch 0.4.0` (facade; 0.3.x is skipped so resolution can never land on the stale 0.3.2 twin), `frankensearch-core 0.2.2`, `frankensearch-embed 0.2.2`, `frankensearch-index 0.2.2`, `frankensearch-lexical 0.2.2`, `frankensearch-fusion 0.2.2`, `frankensearch-rerank 0.2.3`, `frankensearch-storage 0.2.1`, `frankensearch-durability 0.2.1`, `frankensearch-quill 0.2.1` (first release under this name).
- Every git dependency was retargeted to the registry to make this possible: the frankentorch family is consumed as `frankentorch-{core,kernel-cpu,dispatch,autograd,runtime,api}` (published under those names; crates.io `ft-api` belongs to an unrelated crate), the HNSW fork is `frankenhnsw 0.3.5` (fork of upstream `hnsw_rs` 0.3.4 with layer-invariant and hnswio-hardening fixes; upstream import path kept via `package =`), and tantivy is registry `=0.26.1` — its `lru ^0.16.3` carries informational RUSTSEC-2026-0253, unreachable in this graph because the advisory needs a panicking `Drop` on a cache key under `catch_unwind` and tantivy's cache keys are trivially droppable. Move to tantivy 0.27 when it ships with patched lru.
- The version bump moves `frankensearch-embed`'s frozen model-manifest fingerprints (they embed `CARGO_PKG_VERSION` in `implementation_revision`); the fixture test tracks the new values.
- The `four_engine_generation_receipts` facade gates, red from birth, were repaired: a sealed FSVI v2 image stores records sorted by `(doc_id_hash, doc_id)`, so the ordered docset every role attests is the image's stored order, not the writer's insertion order — the tests now derive `generation_order()` from the admitted image and feed the same sequence to every role, including Quill's indexing order.

---

## [1.7.0] -- 2026-08-23

Compare: <https://github.com/Dicklesworthstone/frankensearch/compare/v1.6.0...v1.7.0>

fsfs 1.7.0. About 125 non-merge commits after the v1.6.0 tag.

### Delivered capability

- Every direct dependency sits at its crates.io latest: FrankenSQLite 0.3.8, Asupersync 0.4.9, fastembed 6.0.0, jsonschema 0.50 (see below).
- Hash-control ranks stay off semantic fields through fuse/persist/explain/dashboard.
- Quill schema-general CASS ingest path with conversation-scoped identity.
- `UPGRADE_LOG.md` relocated to `docs/planning/`; skill-loop scratch untracked.

### Dependency refresh (2026-08-21)

- FrankenSQLite family 0.3.1 → 0.3.8 across storage / durability / fsfs / ops ([`8382ec3e`](https://github.com/Dicklesworthstone/frankensearch/commit/8382ec3e), [`4d701c40`](https://github.com/Dicklesworthstone/frankensearch/commit/4d701c40)). Brings the GH#366 `ReservedEmpty` reopen fix, GH#370 orphaned FTS5 `%_content` reclaim, GH#371 bounded WITHOUT-ROWID teardown, and GH#244 attached-schema transaction writes. All 20 `fsqlite*` lock entries move together. 0.3.6 and 0.3.7 were skipped for release: their `fsqlite-ext-json` enabled serde_json `arbitrary_precision`, a feature Cargo unifies workspace-wide that breaks `f64` fields in tagged serde types (167 reds here; frankensqlite GH#375); 0.3.8 gates it behind an opt-in.
- Asupersync 0.4.5 → 0.4.9 in lockstep with `franken-kernel` / `franken-decision` / `franken-evidence`; the fresh-process contract pin now binds `asupersync@0.4.9` ([`4d701c40`](https://github.com/Dicklesworthstone/frankensearch/commit/4d701c40)).
- fastembed `=5.17.4` → `=6.0.0` on the rustls ORT path; the only upstream break (typed `fastembed::Error`) needs no call-site change ([`57650434`](https://github.com/Dicklesworthstone/frankensearch/commit/57650434)).
- jsonschema 0.49 → 0.50 in quill-gauntlet and fsfs ([`b32a1087`](https://github.com/Dicklesworthstone/frankensearch/commit/b32a1087)).
- Thirty semver-compatible transitive bumps via `cargo update`. Details: [`docs/planning/UPGRADE_LOG.md`](https://github.com/Dicklesworthstone/frankensearch/blob/main/docs/planning/UPGRADE_LOG.md).

### Closed workstreams

- Tracker: [`.beads/issues.jsonl`](https://github.com/Dicklesworthstone/frankensearch/blob/main/.beads/issues.jsonl).

### Janitor docs-reorg (2026-08-19)

- Untracked skill-loop scratch and ignored the workspace pattern ([`0980a48242d89d100058fc1d15d8fa5ac7c303f9`](https://github.com/Dicklesworthstone/frankensearch/commit/0980a48242d89d100058fc1d15d8fa5ac7c303f9)).
- Relocated remaining root reports: `UPGRADE_LOG.md` → [`docs/planning/UPGRADE_LOG.md`](https://github.com/Dicklesworthstone/frankensearch/blob/main/docs/planning/UPGRADE_LOG.md) ([`450fc2cfc1be20851678d35313681d1336edceab`](https://github.com/Dicklesworthstone/frankensearch/commit/450fc2cfc1be20851678d35313681d1336edceab)).

### Representative commits

- [`450fc2cfc1be20851678d35313681d1336edceab`](https://github.com/Dicklesworthstone/frankensearch/commit/450fc2cfc1be20851678d35313681d1336edceab) — janitor relocate remaining root reports.
- [`0980a48242d89d100058fc1d15d8fa5ac7c303f9`](https://github.com/Dicklesworthstone/frankensearch/commit/0980a48242d89d100058fc1d15d8fa5ac7c303f9) — untrack skill-loop scratch.

### Hash-control fusion continues past v1.6.0

v1.6.0 stopped presenting hash/FNV/JL generations as semantic search. The follow-on window keeps hash ranks off semantic fields through fuse, persist, explain, and dashboard, and routes hash-control search through lane-aware fuse APIs.

- Hash-control ranks remapped at the RRF fuse boundary ([`00b6452a986f264fcca46c0bfa0588d703dc0202`](https://github.com/Dicklesworthstone/frankensearch/commit/00b6452a986f264fcca46c0bfa0588d703dc0202)); hash-control search routed through lane-aware fuse APIs ([`b1e6409645a079c277b1fb5e26e52402cde28203`](https://github.com/Dicklesworthstone/frankensearch/commit/b1e6409645a079c277b1fb5e26e52402cde28203)).
- Fused lexical-only and hash-only hits are no longer tagged `Hybrid` ([`03e9431d690440233040ccb3b64ef3bd5589d255`](https://github.com/Dicklesworthstone/frankensearch/commit/03e9431d690440233040ccb3b64ef3bd5589d255)).

### Quill CASS schema-general ingest

- Durable create/open bound to an explicit compiled schema ([`1d0dd64c4e7d0bb56ba4bd2a80bcb9e922fb3aff`](https://github.com/Dicklesworthstone/frankensearch/commit/1d0dd64c4e7d0bb56ba4bd2a80bcb9e922fb3aff)).
- Native CASS ingest surface with a Quill-only schema generation ([`6fd85d8022cc9089c5d2e2e81e849db5b5590aa5`](https://github.com/Dicklesworthstone/frankensearch/commit/6fd85d8022cc9089c5d2e2e81e849db5b5590aa5)); `conversation_id` stored as 8 LE bytes and `CassDocument` projected onto `SchemaDocument` ([`869ba30572c39915cfa53b0cb0e962f2587be44e`](https://github.com/Dicklesworthstone/frankensearch/commit/869ba30572c39915cfa53b0cb0e962f2587be44e)).
- Document identity is conversation-scoped, not `source#ordinal` ([`400eabef73bdde38f2058ff03d205e56b3fbb026`](https://github.com/Dicklesworthstone/frankensearch/commit/400eabef73bdde38f2058ff03d205e56b3fbb026)).
- Differential Quill CASS path against the Tantivy incumbent ([`6d899a6f9510ced8a55878c58edf735c410ece88`](https://github.com/Dicklesworthstone/frankensearch/commit/6d899a6f9510ced8a55878c58edf735c410ece88)); dev-only Quill-vs-Tantivy equivalence comparator behind `cass-equivalence` ([`8db4589ee12b529e35898aa644eff8c9dc88e831`](https://github.com/Dicklesworthstone/frankensearch/commit/8db4589ee12b529e35898aa644eff8c9dc88e831)).

### Cancel, transients, and ANN

- Observe cancel before FastEmbed ONNX work ([`572548eada5ef1534045f59bb61aecaa7b39f02e`](https://github.com/Dicklesworthstone/frankensearch/commit/572548eada5ef1534045f59bb61aecaa7b39f02e)).
- Lockstep asupersync 0.4.4 and retry FrankenSQLite transients ([`ad0326ed055503bff4e6e9e1c8423007fd7ef790`](https://github.com/Dicklesworthstone/frankensearch/commit/ad0326ed055503bff4e6e9e1c8423007fd7ef790)); asupersync 0.4.4 → 0.4.5 ([`160a7dc750aa46c4325ee3b20551f2de1c189ad3`](https://github.com/Dicklesworthstone/frankensearch/commit/160a7dc750aa46c4325ee3b20551f2de1c189ad3)).
- Admit HNSW graphs that are weakly connected but not fully directed-reachable ([#32](https://github.com/Dicklesworthstone/frankensearch/issues/32), [`766f45a011ad773df38c3d8079c15f90e1cdcf5b`](https://github.com/Dicklesworthstone/frankensearch/commit/766f45a011ad773df38c3d8079c15f90e1cdcf5b)).

---

## [v1.6.0](https://github.com/Dicklesworthstone/frankensearch/compare/v1.5.0...v1.6.0) -- 2026-08-14

Product CLI `fsfs` 1.6.0. Crate versions stay decoupled (workspace members 0.2.x, facade 0.3.2). 481 commits since v1.5.0.

### Hash control is no longer presented as semantic search

Hash / FNV / JL vector generations are labeled as control artifacts everywhere an operator or agent can read them: doctor, status, dashboards, search JSON (`skip_reason`, `vector_generation_id`, `vector_generation_is_hash`), table/CSV/explain ranks (`[L H]`, `hash_rank`), stream start, and degradation advice (`degrade.advice.hash_control`).

- `auto_detect` / `require_semantic` no longer classify a two-hash stack as `Full`.
- `IndexBuilder` will not write a quality FSVI from a hash embedder.
- `TwoTierSearcher` will not refine quality from hash-control ranks.
- Full search with a hash FSVI and a lexical index continues as lexical plus typed hash-control advice; it does not pretend to be semantic. Full search with no vector index still fails closed (`IndexNotFound`).
- FrankenSQLite edges are lockstep on crates.io **0.3.1** (same 0.3 API: autocommit durability, concurrent-open prepare, freelist safety).

### Storage schema

Current storage `SCHEMA_VERSION` is **7** (FTS5 rebuild-version marker). Fresh databases still bootstrap directly to latest; historical v1–v6 fixtures migrate.

### Not in this release

- Mach-O ArtifactStore F1 (needs Darwin/unsafe).
- Live 50k/100k `--full` corpus numbers were not re-run for this tag.
- Windows assets remain absent (same as v1.5.0: no Windows build host).
- GitHub Actions is not used; binaries are produced with dsr.

---

## [v1.5.0](https://github.com/Dicklesworthstone/frankensearch/releases/tag/v1.5.0) -- 2026-08-05 (GitHub Release)

Compare: <https://github.com/Dicklesworthstone/frankensearch/compare/v1.4.3...v1.5.0>

728 non-merge commits since v1.4.3. Remedy for [#31](https://github.com/Dicklesworthstone/frankensearch/issues/31): since v1.2.5 the pipeline shipped only `x86_64-unknown-linux-musl`, so `fsfs update` advertised a new version and then 404'd on every other platform. This release ships an asset for every target triple the self-updater and installer construct (except Windows — the build host ran out of disk).

- `st_nlink` widened to `u64` for musl portability ([`9966b6d876b6926631a97ae6c0323444d090c8bb`](https://github.com/Dicklesworthstone/frankensearch/commit/9966b6d876b6926631a97ae6c0323444d090c8bb)).
- `frankensearch-fsfs` package version bumped to 1.5.0 ([`6c1140aa04f6ca1dcdf427edbf93f41082a999ff`](https://github.com/Dicklesworthstone/frankensearch/commit/6c1140aa04f6ca1dcdf427edbf93f41082a999ff)).
- Library API sweep in this window (`LexicalRead` / `LexicalWrite` replacing combined `LexicalSearch`) is breaking for library consumers — hence the minor bump.

---

## [v1.4.3](https://github.com/Dicklesworthstone/frankensearch/releases/tag/v1.4.3) -- 2026-08-02 (GitHub Release)

Compare: <https://github.com/Dicklesworthstone/frankensearch/compare/v1.4.2...v1.4.3>

First complete GitHub Release since v1.2.5. Native Quill lexical engine in fsfs (no more writer-lock failures on concurrent searches); `fsfs index` terminates cleanly; loader-capable stock default; typed embedding-identity foundation; working Linux self-update (the updater previously requested a nonexistent asset name).

- Self-update requests the lite asset family on lite-only targets ([`a5f464432f7514d54f4e43b31a839b9536ac22f0`](https://github.com/Dicklesworthstone/frankensearch/commit/a5f464432f7514d54f4e43b31a839b9536ac22f0)).
- Release bump that must carry the self-update asset-family fix ([`4446f75bc6978dd65e4ef4cf0d27d578ba4ebbd8`](https://github.com/Dicklesworthstone/frankensearch/commit/4446f75bc6978dd65e4ef4cf0d27d578ba4ebbd8)).

---

## v1.4.2 -- 2026-08-02 (Tag only — no GitHub Release)

> Git tag `v1.4.2` exists; **no GitHub Release was published for this tag.**
> Compare: <https://github.com/Dicklesworthstone/frankensearch/compare/v1.4.1...v1.4.2>
> 8 non-merge commits. Windows-compatible Quill (`stat_dev_as_u64` cfg-gated to unix) and macOS bash 3.2 installer-script compatibility. Tag: [`c74818be81f52031b8106e3331ff3d0eab5a5bed`](https://github.com/Dicklesworthstone/frankensearch/commit/c74818be81f52031b8106e3331ff3d0eab5a5bed).

---

## v1.4.1 -- 2026-08-02 (Tag only — no GitHub Release)

> Git tag `v1.4.1` exists; **no GitHub Release was published for this tag.** The tag message calls it a replacement for the empty v1.4.0 asset set.
> Compare: <https://github.com/Dicklesworthstone/frankensearch/compare/v1.4.0...v1.4.1>
> 323 non-merge commits. Four release-blocking CI failures repaired ([`15353948d620b90b699198aaa4d77ea12f8bdb65`](https://github.com/Dicklesworthstone/frankensearch/commit/15353948d620b90b699198aaa4d77ea12f8bdb65)); fsfs bumped to 1.4.1 ([`0b41ec66a7a74628866cc608ea8785bb1f0f1ef3`](https://github.com/Dicklesworthstone/frankensearch/commit/0b41ec66a7a74628866cc608ea8785bb1f0f1ef3)).

---

## [v1.4.0](https://github.com/Dicklesworthstone/frankensearch/releases/tag/v1.4.0) -- 2026-07-30 (GitHub Release)

> **Scope window: v1.3.0..v1.4.0 (~1,488 non-merge commits), reconstructed as one epoch.** This window is too
> large to enumerate commit-by-commit, so this section is organized as capability
> waves with representative live-linked commits, reconstructed from `git log`,
> `git diff --stat v1.3.0..v1.4.0`, and the checked-in beads tracker
> ([`.beads/issues.jsonl`](https://github.com/Dicklesworthstone/frankensearch/blob/main/.beads/issues.jsonl)).
> It is a navigation aid, not an exhaustive record.
>
> **Release status:** [v1.4.0](https://github.com/Dicklesworthstone/frankensearch/releases/tag/v1.4.0) is a published GitHub Release (2026-07-30). v1.3.0 remains a git tag with **no** GitHub Release. The previous published release before this epoch was [v1.2.5](https://github.com/Dicklesworthstone/frankensearch/releases/tag/v1.2.5) (2026-04-08). Crate versions are intentionally decoupled from the v1.x tag
> series: workspace member crates are at 0.2.x and the `frankensearch` facade
> crate at 0.3.2 while the repo tag series continues at v1.x.
>
> This section was originally drafted as "Unreleased — proposed v1.4.0" before the tag shipped; the body is the v1.4.0 reconstruction and is kept here as the version row.

### Post-publication scope correction — 2026-07-30

- **Native ANN scope:** v1.4.0 landed the in-tree native HNSW engine and its
  FSVI-bound graph and receipt foundations, but it has not yet replaced the
  shipping ANN path. `TwoTierIndex` and the `ann` feature still use the
  git-pinned `hnsw_rs` adapter; native production wiring, tombstone handling,
  and external-dependency removal remain follow-up work.
- **Embedding-integrity scope:** v1.4.0 landed canonical identity types,
  remote-vector attestation, zero-signal classification, sink-level
  validation, and FSVI v2 admission foundations. Enforcement is not yet
  end-to-end: fusion and fsfs still contain raw-vector and
  model-ID/dimension-only seams, current production writers still emit legacy
  FSVI v1, and generic auto-detection can return an explicitly degraded
  `HashOnly` stack. “Fail closed” therefore describes the implemented trust
  boundaries, not every production ingest and search boundary.

### Quill: Native Pure-Rust Lexical Engine (new crate `frankensearch-quill`)

The dominant workstream of the epoch: a ground-up, memory-safe BM25 lexical
engine built to replace Tantivy inside frankensearch (design doc:
`COMPREHENSIVE_PLAN_FOR_THE_QUILL_LEXICAL_ENGINE.md`). Epics E0–E5 of the
`bd-quill-*` family are closed (89 closed issues in the quill epic family);
E6 (gauntlet at scale), E7 (default flip), E8 (perf doctrine), and E9 (Tantivy
retirement) remain open — Quill is the recommended `quill` feature path, while
Tantivy stays in-tree behind `lexical-tantivy` as the pinned conformance oracle.

- Scribe ingest pipeline: term interner + bump arenas, columnar accumulator, deterministic radix flush kernel ([ba26e5dc](https://github.com/Dicklesworthstone/frankensearch/commit/ba26e5dcc6679f9e4cb272004a2a197a1e4232b4))
- Grimoire/Quiver formats: prefix-block term dictionary ([c497bac6](https://github.com/Dicklesworthstone/frankensearch/commit/c497bac61115784b57894dc27b30819850edc723)), canonical posting codec, block-max skip tables, positions codec, IDMAP/IDHASH ([db1bf12c](https://github.com/Dicklesworthstone/frankensearch/commit/db1bf12c839938205a52249f361558ad19fa833e)), STOREDMETA stored fields
- Keeper lifecycle: FSLX segment container ([eae50313](https://github.com/Dicklesworthstone/frankensearch/commit/eae5031316194c11d79a82ba7ff09833dc00775e)), atomic manifest keeper ([a60bb8b3](https://github.com/Dicklesworthstone/frankensearch/commit/a60bb8b39596162c7c51b50f3946e3bfd3f28bef)), crash-only recovery and GC ([f3ab5dbe](https://github.com/Dicklesworthstone/frankensearch/commit/f3ab5dbe97bb093a5de7e59b36095d8ca4148458)), Q1-preserving tombstone compaction ([f1081753](https://github.com/Dicklesworthstone/frankensearch/commit/f108175316b011ea56fe0f0f8ad572ad1e8b659c)), tiered Keeper lifecycle ([bc210b77](https://github.com/Dicklesworthstone/frankensearch/commit/bc210b777f60286bac06cfc85b21e9dd135406ba))
- Argus query layer: native lenient + CASS query parsers ([9c8ebecd](https://github.com/Dicklesworthstone/frankensearch/commit/9c8ebecd77ebb35e46baa4dd71ef92e230e5d001)), exhaustive BM25 scorer correctness anchor ([522d2d3c](https://github.com/Dicklesworthstone/frankensearch/commit/522d2d3ce4aebcd8a902aeeadc32bf8111d31bda)), exact phrase scorer ([b4500dc1](https://github.com/Dicklesworthstone/frankensearch/commit/b4500dc126394264f3fe8df491aa3ad78edffa99)), native snippet generation ([6f78b38f](https://github.com/Dicklesworthstone/frankensearch/commit/6f78b38f867f24ef7da91a41e6268481b199d560))
- Searchable-while-indexing delta segments: mutable delta ([73bde1d6](https://github.com/Dicklesworthstone/frankensearch/commit/73bde1d644b872f33a736a534b443aa2aee5bb0d)), epoch sealing without visibility gaps ([327b1a6b](https://github.com/Dicklesworthstone/frankensearch/commit/327b1a6b68e29d28b2282f9c1b06b7dcc974b147))
- Operational safety: cross-process writer admission ([554c9ef2](https://github.com/Dicklesworthstone/frankensearch/commit/554c9ef2398e9b29fffe84e90d3340edd8606698)), blue-green CURRENT pointer machinery ([8ba6cab4](https://github.com/Dicklesworthstone/frankensearch/commit/8ba6cab402855efc7a5180d148d3fdcfdf5f1842)), unrepairable-segment quarantine ([3fa54a8a](https://github.com/Dicklesworthstone/frankensearch/commit/3fa54a8a2cd6ef5f5c767d89ed188b8004df8fc0)), content-witness resumable bulk builds ([6c5478dc](https://github.com/Dicklesworthstone/frankensearch/commit/6c5478dc4ca4b49f3325914ea41f3a615797b0ad)), dark-launch shadow oracle ([7e3a8dbf](https://github.com/Dicklesworthstone/frankensearch/commit/7e3a8dbfe3bcc8b57cbdcd94a9e7ddacffd03549)), deterministic query fuel metering ([ae5baa0d](https://github.com/Dicklesworthstone/frankensearch/commit/ae5baa0dbc433f3a92591f93e8f652e406ecdbeb))
- Integration flip machinery (E7, in progress): lexical backend contract ([9c468af6](https://github.com/Dicklesworthstone/frankensearch/commit/9c468af6cc6723f273b2bd462ebefe8a3f6f1a34)), fsfs lexical runtime ported to Quill ([ab4dc2bd](https://github.com/Dicklesworthstone/frankensearch/commit/ab4dc2bdab8da62f24016672853ebfe9e012b8f1)), blue-green Tantivy upgrade path ([e708abad](https://github.com/Dicklesworthstone/frankensearch/commit/e708abad2c79d63a0c1db186b76ba4d1a3d1e8a1)), committed performance ratchet ([cc36e146](https://github.com/Dicklesworthstone/frankensearch/commit/cc36e146038d24d018dd8f6d2d1f3bb2e59018c4))

### Quill Gauntlet: Differential Verification (new crate `frankensearch-quill-gauntlet`)

A dedicated differential-testing crate that certifies Quill against pinned
Tantivy as an oracle before any default flip.

- Conformance gauntlet skeleton ([1139973a](https://github.com/Dicklesworthstone/frankensearch/commit/1139973a5da74b0930132f454646fa7a6ba82c7b)) and deterministic corpus + query generators for differential campaigns ([d9fd0743](https://github.com/Dicklesworthstone/frankensearch/commit/d9fd074366b4a5ea04865bb615df8027d8beb8d6))
- ddmin divergence shrinker with auto-triage ([cc78425c](https://github.com/Dicklesworthstone/frankensearch/commit/cc78425c1b199a0e5e85d70c6091869c2801ecd2)) and append-only divergence ledger ([d3b5b303](https://github.com/Dicklesworthstone/frankensearch/commit/d3b5b303616146e47a13b25c97c8611040743f5a))
- Exact CASS oracle campaigns ([ace575cb](https://github.com/Dicklesworthstone/frankensearch/commit/ace575cb84a94a8591d418a93335a4da0b81c263)); versioned QG evidence layer with sealed atomic artifacts and metric-specific estimands ([dc301b28](https://github.com/Dicklesworthstone/frankensearch/commit/dc301b28d2ee52ed6cecebd8af14ae79c7d20827)); repaired paired estimators wired into the bench harness ([8912f04f](https://github.com/Dicklesworthstone/frankensearch/commit/8912f04fd380670d75d4bfe4baebf5fc1051a18c))

### Native Cross-Encoder and Embedder (frankentorch) — ONNX/ort Retired from the Default Rerank Lane

- Replace the ONNX/ort cross-encoder with a pure-Rust frankentorch `NativeReranker` ([e717b8b4](https://github.com/Dicklesworthstone/frankensearch/commit/e717b8b4785a3e087e2ca17c22c946b4335b268e)), pinned by git rev so the `native` feature is consumable ([2eaf7539](https://github.com/Dicklesworthstone/frankensearch/commit/2eaf753955f58d8ce0f6203224d1ee2759b7cc49))
- Pure-Rust `NativeEmbedder` (all-MiniLM-L6-v2) ([a18943de](https://github.com/Dicklesworthstone/frankensearch/commit/a18943de844abfc63fb711ad23b10f5f0761ccc1))
- Kernel work to beat the ONNX baseline: tape-free fully-fused encoder layer ([30084c3d](https://github.com/Dicklesworthstone/frankensearch/commit/30084c3d8ef79c036dfee8d233e58203c6f29b79)), raw gemm-based attention ([e022c2b3](https://github.com/Dicklesworthstone/frankensearch/commit/e022c2b348a65573923b6bd6affc5ca55eed90f0)), fused softmax/GELU/LayerNorm and int8 GEMM paths
- `fastembed-reranker` remains available as an optional feature for the previous FlashRank-style lane

### SIMD and Systems Performance Offensive

Hundreds of measured, bit-identity-gated optimizations across every crate,
recorded pass-over-pass in `docs/PERF_LEDGER.md` with rejected hypotheses in
`docs/NEGATIVE_EVIDENCE.md` (the ledger discipline itself is a deliverable of
this epoch: ~150+ negative-evidence entries prevent re-litigating dead ends).

- Runtime-dispatched AVX2/F16C kernel SELF-SPEEDUP maintenance versus the preceding frankensearch paths: f16 dot products 3.6–4.0x ([7239d585](https://github.com/Dicklesworthstone/frankensearch/commit/7239d585e765a430e0acff5a573a6ddbaf12f936)), 4-bit slab pack 10.3–13.6x ([dc60d618](https://github.com/Dicklesworthstone/frankensearch/commit/dc60d618c649e33d2d596abb44750b65f3ed3bad)), FSVI slab write 6.4–7.3x ([2a4d3334](https://github.com/Dicklesworthstone/frankensearch/commit/2a4d333445b14e80f3d7d865516056b2619efbf5)), 384-dim specializations ([cb0bb785](https://github.com/Dicklesworthstone/frankensearch/commit/cb0bb785771d1fae6a87d922f0c3bffb7ba9564e))
- Lossless quantized search: FSVI 4-bit two-pass returned the same top-k as an exact full-precision scan in a 32/32 third-party BLAS-class exhaustive-search check, at one eighth the pass-1 working set ([conversion card](docs/evidence/fsvi-4bit-vs-incumbent-20260731.md)), wired into the sync fast tier ([226814a1](https://github.com/Dicklesworthstone/frankensearch/commit/226814a1298959f1265afb878a3a65ed76d9044d)); SELF-SPEEDUP maintenance versus preceding frankensearch paths: parallelized MRL truncated scan 8.64x ([31c3d9cf](https://github.com/Dicklesworthstone/frankensearch/commit/31c3d9cfbd2fe1bfcda421937b00338256f46645)); selective-filter gather fast path 6.9–50x on filtered search ([ec76859a](https://github.com/Dicklesworthstone/frankensearch/commit/ec76859ace6dec12e5d569cc4b27781528845495))
- Fusion-path SELF-SPEEDUP maintenance versus preceding frankensearch paths: doc_id moves instead of clones (7.8–21.5x on the fuse step) ([832c2613](https://github.com/Dicklesworthstone/frankensearch/commit/832c261396c54d936615bd2200153aafe9ccb04e)), merge-structured `rrf_fuse` 1.31–1.46x ([4aeb66b1](https://github.com/Dicklesworthstone/frankensearch/commit/4aeb66b1004e8e23fdfdd948449c19fa35bc8258))
- Analyzer/canonicalizer SELF-SPEEDUP maintenance versus preceding frankensearch paths: ASCII NFC fast path, ~45–368x on the analyzer hot path ([9d7e8d00](https://github.com/Dicklesworthstone/frankensearch/commit/9d7e8d0022b9351bd586ff34e9e6057896074fb7)); S3-FIFO query-embedding cache ([b83b25d6](https://github.com/Dicklesworthstone/frankensearch/commit/b83b25d637e393692d5b9086692888cdaf5cb2e2)); Tantivy fast-field id materialization up to 6.32x ([14e87e4a](https://github.com/Dicklesworthstone/frankensearch/commit/14e87e4aa7e6cfb26078c58c5e1dc27b72c7d859))
- Representative negative evidence: HNSW route-next refuted at production scale ([b8aec7b2](https://github.com/Dicklesworthstone/frankensearch/commit/b8aec7b292fe1d7c9284c6f7cfe1dc5aeab52de1)), AVX-512/VNNI ruled out as hardware-unavailable ([da7de808](https://github.com/Dicklesworthstone/frankensearch/commit/da7de808455d1aa094079bac9d39a23743688e5d))

### HNSW / ANN Maturation

- Persist native HNSW graph sidecars instead of rebuilding on load ([b5c3bab4](https://github.com/Dicklesworthstone/frankensearch/commit/b5c3bab4acc0ec6f6767c4cc522d28d0f5c03359)), with a v2 sidecar guard against silent vector swaps ([acf3f866](https://github.com/Dicklesworthstone/frankensearch/commit/acf3f866c96903bec986ea153a3d130567622c6a))
- Native in-tree HNSW graph engine replacing the external dependency ([0b59e600](https://github.com/Dicklesworthstone/frankensearch/commit/0b59e6008fb17c403ad836361811aed34da4156f))
- Correctness hardening: atomic generation publish ([a816f6d9](https://github.com/Dicklesworthstone/frankensearch/commit/a816f6d93b408f5dece7bcb9f13e38c8c4778ac4)), per-vector fingerprinting ([f96a9008](https://github.com/Dicklesworthstone/frankensearch/commit/f96a900885128cb6192b14b563f2dac2fa84fdc5)), READY-generation recovery ([b23dbe4e](https://github.com/Dicklesworthstone/frankensearch/commit/b23dbe4e51103b175e201aa069a6706a9cbb4f07)), duplicate-row-preserving repair ([95a636f9](https://github.com/Dicklesworthstone/frankensearch/commit/95a636f95d12da436a8453f685ef6b09c76f033c))

### Embedding Integrity: Fail-Closed Trust Boundaries

- Fail closed on unverifiable embedding identity ([ab0f69f8](https://github.com/Dicklesworthstone/frankensearch/commit/ab0f69f8c966844dbd5e595a07c1c317a8ca2e2d)) with frozen canonical embedding identity contracts ([d615076c](https://github.com/Dicklesworthstone/frankensearch/commit/d615076c15c2f6ffee975eb637638821dfd09b83))
- Authenticate remote API vectors ([46ebeebf](https://github.com/Dicklesworthstone/frankensearch/commit/46ebeebf72c3d7b1fec2101be5a21d0f49df87b9)) and daemon vectors ([e580d460](https://github.com/Dicklesworthstone/frankensearch/commit/e580d4604ee9b73b800620fa1db1160d2dc08f2d)); acquire frozen models atomically ([e2851547](https://github.com/Dicklesworthstone/frankensearch/commit/e2851547c2598616dd229afa89487370436c890b))
- Typed semantic zero-signal vocabulary ([7a8c6eb9](https://github.com/Dicklesworthstone/frankensearch/commit/7a8c6eb9efba6165637f1645f2020b66fbd073cc)); reject unusable embeddings at the ingestion sink ([df91954b](https://github.com/Dicklesworthstone/frankensearch/commit/df91954b2bed942db5d41caff4904619bc0a157b)); make degraded embedder stacks observable instead of silent ([5097f545](https://github.com/Dicklesworthstone/frankensearch/commit/5097f545c627c58f8f0d148f8b105128dbbedaed))
- Lift the 16 MiB download cap so built-in model artifacts fetch (closes [#27](https://github.com/Dicklesworthstone/frankensearch/issues/27)) ([0ca8dc45](https://github.com/Dicklesworthstone/frankensearch/commit/0ca8dc457f4fce20f3e6eeed337dc7a3b1f9d1d2))

### fsfs Operability Wave (bd-pkl0 roadmap)

A May burst delivering the "agent-scale resilience and operability" roadmap
(epic `bd-pkl0`, closed with 15+ children), followed by lifecycle hardening.

- New diagnostic/ops surfaces: self-calibrating profile report ([0581b039](https://github.com/Dicklesworthstone/frankensearch/commit/0581b03940ee9c04af03b06249908d3430a8648a)), index freshness audit ([7c82d27f](https://github.com/Dicklesworthstone/frankensearch/commit/7c82d27f166bbc832ba395da426b6e6f4e421403)), resource pressure governor ([3c7cda27](https://github.com/Dicklesworthstone/frankensearch/commit/3c7cda27e0b9ed053f959564f38434babb7970bd)), index footprint advisor ([ea64a0f0](https://github.com/Dicklesworthstone/frankensearch/commit/ea64a0f05a58dba761601b9435a6a5a577f81b55)), benchmark drift dashboard ([a4d3cec8](https://github.com/Dicklesworthstone/frankensearch/commit/a4d3cec852a8cc862b531ca042742c012cfc460c)), corpus privacy preflight, model cache diagnostics, degraded incident suite, query-plan metamorphic suite
- Incremental change evaluator and contract-parity validators ([468488f0](https://github.com/Dicklesworthstone/frankensearch/commit/468488f0f0a1eb54f89c025b05c3f4acd9e00bd2)); per-feature CI smoke lanes ([d305eda2](https://github.com/Dicklesworthstone/frankensearch/commit/d305eda22ab2e7d358cde8d6c79089eb0e41a886))
- Streaming search command with a phase-sink, flush-visible writer ([bd1821ce](https://github.com/Dicklesworthstone/frankensearch/commit/bd1821ce1c5a5ba3e69e4fefd514208135c51660)); resumable interrupted indexing ([b596cca8](https://github.com/Dicklesworthstone/frankensearch/commit/b596cca8c6f2bb6f9775823e48d72c310fdfc806)); shutdown-aware concurrent serve accept loop ([77b68c7f](https://github.com/Dicklesworthstone/frankensearch/commit/77b68c7faefbdc0a812808a0d86809c05d6a2ba1)); executable lifecycle commands ([c5bd2c6d](https://github.com/Dicklesworthstone/frankensearch/commit/c5bd2c6d3694c9b1f29f5632f49f35c3dceb8cc3))

### CASS Compatibility and Lexical Scale

- Bounded-merge API to avoid `vm.max_map_count` exhaustion on huge rebuilds ([ceaba154](https://github.com/Dicklesworthstone/frankensearch/commit/ceaba154449b931fd58d9b1c1c90be7673e5f38c))
- Query-semantics hardening: wildcard regexes fail closed ([3b65ab32](https://github.com/Dicklesworthstone/frankensearch/commit/3b65ab3270a3ae8e52410ab726fdeff1de3b17e1)); standalone NOT complement semantics preserved ([054dab0d](https://github.com/Dicklesworthstone/frankensearch/commit/054dab0d92ea52149efeabfadc70785db0830058)); ASCII-token CJK allocation elision ([a982f33a](https://github.com/Dicklesworthstone/frankensearch/commit/a982f33a5b5109f6fc6be7853dd4598f35a31482))
- Feature-graph rename: `cass-compat` is now an alias of `lexical-tantivy` (which implies `lexical`); the CASS schema-v8 Tantivy adapter is an explicitly foreign-format lane outside default builds

### Hybrid Quality Harness

- Statistically disciplined retrieval-quality evidence (`docs/quality_harness/`): tier-asymmetry finding — lexical decisive on 4/4 corpora, dense tier ~4.4x smaller contribution ([8a90fa13](https://github.com/Dicklesworthstone/frankensearch/commit/8a90fa13bcb558bd1240822810d028cdc26bedd6)); bootstrap-CI dense-tier marginal value ([e0dab5cd](https://github.com/Dicklesworthstone/frankensearch/commit/e0dab5cde0b39fd7abdf07e131a9075979b4d900)); pool-size-dependent fusion comparisons ([91abbe8d](https://github.com/Dicklesworthstone/frankensearch/commit/91abbe8d898211da6aac1bed8228f5cd088c2831))

### Toolchain, Dependencies, and Packaging

- asupersync tracked through the 0.3.x series: 0.3.4 alignment ([f130ec4c](https://github.com/Dicklesworthstone/frankensearch/commit/f130ec4cffbcada856776140812db39bd9ae62e3)), floored at 0.3.9 to exclude a sleep regression ([b3b5d618](https://github.com/Dicklesworthstone/frankensearch/commit/b3b5d6185d26fdc2ce9efd3a15a0793976c1a75b))
- crates.io republish of the cass-closure crates: members 0.2.1, rerank 0.2.2, umbrella `frankensearch` 0.3.1/0.3.2 ([c8fd6654](https://github.com/Dicklesworthstone/frankensearch/commit/c8fd66544614b434f82eab86e86e189ea284dada), [2cad158f](https://github.com/Dicklesworthstone/frankensearch/commit/2cad158f4468ece7076e3fe529c8e5c20b2e020e))
- Vendored OpenSSL / forced rustls TLS for fastembed/ort/hf-hub ([10383e3d](https://github.com/Dicklesworthstone/frankensearch/commit/10383e3dd0310c8ca7c17a2bd06f9275ed192a06)); test-internals de-leaked from production dependency graphs ([e82ba84c](https://github.com/Dicklesworthstone/frankensearch/commit/e82ba84cd76ad7456587e524b8e491625cd3f127))

---

## v1.3.0 -- 2026-04-24

> **Git tag only — no GitHub Release was published for v1.3.0.** -- [Full diff from v1.2.5](https://github.com/Dicklesworthstone/frankensearch/compare/v1.2.5...v1.3.0)
>
> 84 commits (2026-04-08 through 2026-04-22). Workspace version bump: 11 member
> crates to 0.2.0, fsfs to 1.3.0, `frankensearch` binary crate to 0.3.0
> ([3dbab624](https://github.com/Dicklesworthstone/frankensearch/commit/3dbab624fd05d4b22dac8ad4b8b02bee49db6b39)).

### CASS-Compat Lexical Indexing Overhaul

- Custom `CassTokenizer` with unified content prefix/preview builder; schema v7 hash bump ([84566328](https://github.com/Dicklesworthstone/frankensearch/commit/84566328322e0ae95982a9f46aacf040fae75c90))
- Writer scaling: `CASS_MAX_WRITER_THREADS` raised to 32, batched adds via `Writer::run`, bulk-load merge threshold lifted to 256 ([4be27b96](https://github.com/Dicklesworthstone/frankensearch/commit/4be27b963e82d436f926db5682dccb227ff59dd5))

### fsfs Contract Parity

- Pressure profile contract types, `Reranked` search phase, and config contract schema ([c146fdfe](https://github.com/Dicklesworthstone/frankensearch/commit/c146fdfe495fb7231ea9af047e3fca2818cce458)); `reranked` phase wired through search_events with explanation goldens ([4ef8e090](https://github.com/Dicklesworthstone/frankensearch/commit/4ef8e0904d0ac6f953065506e6e323344e1fb257))

### Runtime & Dependencies

- asupersync moved from a git pin to crates.io v0.3.0, then 0.3.1 ([f6dc73aa](https://github.com/Dicklesworthstone/frankensearch/commit/f6dc73aac0343358b213743cefcba0c679669749))
- `PR_SET_PDEATHSIG` installed on spawned search daemons so orphans cannot outlive their parent ([0134f073](https://github.com/Dicklesworthstone/frankensearch/commit/0134f0735794ae47f311f571cc1b783fc93d8f2d))

---

## [v1.2.1 – v1.2.5](https://github.com/Dicklesworthstone/frankensearch/releases/tag/v1.2.5) -- 2026-04-07/08

> **Five CI-stabilization respins, each published as a GitHub Release**
> ([v1.2.1](https://github.com/Dicklesworthstone/frankensearch/releases/tag/v1.2.1),
> [v1.2.2](https://github.com/Dicklesworthstone/frankensearch/releases/tag/v1.2.2),
> [v1.2.3](https://github.com/Dicklesworthstone/frankensearch/releases/tag/v1.2.3),
> [v1.2.4](https://github.com/Dicklesworthstone/frankensearch/releases/tag/v1.2.4),
> [v1.2.5](https://github.com/Dicklesworthstone/frankensearch/releases/tag/v1.2.5)) --
> [Full diff from v1.2.0](https://github.com/Dicklesworthstone/frankensearch/compare/v1.2.0...v1.2.5)
>
> Cut in rapid succession to get green release binaries out after v1.2.0:
> flaky ops/ingestion test fixes and removal of ort-incompatible build targets
> ([0a325fa5](https://github.com/Dicklesworthstone/frankensearch/commit/0a325fa5654cb59d8e6fa400adbc609575202e70)),
> proptest temp-path fixes for macOS CI and nightly-clippy `tempfile` adaptations
> ([b6fbf0db](https://github.com/Dicklesworthstone/frankensearch/commit/b6fbf0db922f5e77e6f9ebaf8e8f09dde8b5e0ea),
> [c71cd45f](https://github.com/Dicklesworthstone/frankensearch/commit/c71cd45fb99b42acce2d2d8ae514dc16903902c2)).
> v1.2.5 is the latest GitHub Release as of this changelog's reconstruction.

---

## [v1.2.0](https://github.com/Dicklesworthstone/frankensearch/releases/tag/v1.2.0) -- 2026-04-07

> **CJK search, performance improvements, async embedder fix** -- [Full diff from v1.1.7](https://github.com/Dicklesworthstone/frankensearch/compare/v1.1.7...v1.2.0)
>
> Lightweight tag. Published as a GitHub Release.

- CJK bigram tokenization for Chinese/Japanese/Korean search ([b7a6cf61](https://github.com/Dicklesworthstone/frankensearch/commit/b7a6cf61c730b140793ce628adb813360f9572c3))
- Raw reranker logit propagation, `config set/reset`, and WAL compaction on shutdown ([fa945601](https://github.com/Dicklesworthstone/frankensearch/commit/fa94560180bdef2e143447749533f8f22e7ff228))
- Parallelized embedding + lexical search via `rayon::join` with `poll_immediate` for sync-in-async futures ([cba3632a](https://github.com/Dicklesworthstone/frankensearch/commit/cba3632a794f73bf0fa4a0e3925963f130b7ba90))

---

## v1.1.5, v1.1.6, and [v1.1.7](https://github.com/Dicklesworthstone/frankensearch/releases/tag/v1.1.7) -- 2026-03-22/23

> **v1.1.5 and v1.1.6 are git tags only (no GitHub Releases); v1.1.7 was
> published as a GitHub Release.** -- [Full diff from v1.1.4](https://github.com/Dicklesworthstone/frankensearch/compare/v1.1.4...v1.1.7)
>
> Compilation/CI respins of the v1.1.4 feature set: adaptation to the
> fsqlite-types 0.1.2 API (`Arc<str>`/`Arc<[u8]>` values, `Cx` type)
> ([37dc7e18](https://github.com/Dicklesworthstone/frankensearch/commit/37dc7e185f6e3e8a67258b56133dcb79ca3e59f9)),
> warnings-as-errors and OpenSSL cross-compilation fixes
> ([007ffadb](https://github.com/Dicklesworthstone/frankensearch/commit/007ffadb970e541ea929cd6c85ecfee1f6dcf077)),
> and partial release publishing when some targets lack ORT prebuilts
> ([fb623f37](https://github.com/Dicklesworthstone/frankensearch/commit/fb623f37f33b9186ac5a3a6900762a99b3823a8c)).

---

## [v1.1.4](https://github.com/Dicklesworthstone/frankensearch/releases/tag/v1.1.4) -- 2026-03-22

> **Release with binary assets for all platforms** -- [Full diff from v1.1.3](https://github.com/Dicklesworthstone/frankensearch/compare/v1.1.3...v1.1.4)
>
> The CI was fixed in March to include aarch64-linux-musl and x86_64-apple-darwin targets,
> but no release was tagged after v1.1.3. This release makes binaries available.
> Closes #7, closes #23.
>
> Commits since v1.1.3 (2026-02-23) through v1.1.4 (2026-03-22).

### Cloud API Embedding Providers

- Add pluggable cloud API embedding abstraction supporting OpenAI and Gemini backends, with HTTP transport, automatic retry, token-bucket rate limiting, and L2 normalization ([e5b7bab](https://github.com/Dicklesworthstone/frankensearch/commit/e5b7bab7d6a303c3503b6b7e99509d94b484c812), [d37d506](https://github.com/Dicklesworthstone/frankensearch/commit/d37d506da533fa7ded49ceb0b36af3e5214e0a40))
- Support query-param authentication for Gemini via `request_url()` trait method ([9846bb0](https://github.com/Dicklesworthstone/frankensearch/commit/9846bb03d4e1097138960fd500b44b83e4da426e))
- Fix rate limiter token drain and separate OpenAI/Gemini auto-detect paths ([e57f2de](https://github.com/Dicklesworthstone/frankensearch/commit/e57f2de8c4fe0f5e557a58be8e5e399acb03834e))
- Thread `Cx` through download and API embedding pipelines for asupersync 0.2.9 cancellation support ([8e369b4](https://github.com/Dicklesworthstone/frankensearch/commit/8e369b4c640510ea109d751659bd73ff2dde8f2a))

### Tokenizer & Search

- Preserve hyphenated bead IDs (e.g. `bd-q3fy`) in cass tokenizer by replacing `SimpleTokenizer` with a regex tokenizer and `HyphenDecompose` filter; schema bumped v6 to v7 ([11db96a](https://github.com/Dicklesworthstone/frankensearch/commit/11db96ae541659f7422c9b66f98c52f9d294b872))
- Use `[a-zA-Z0-9]` instead of `\w` in tokenizer regex to exclude underscores, fixing index/query mismatch for underscore-separated terms ([472322f](https://github.com/Dicklesworthstone/frankensearch/commit/472322fdcedea90d72209e79f845875e1d8703e3))

### In-Memory Vector Index

- Add fully-resident in-memory vector index with f16 quantization, enabling use cases that skip disk entirely ([eee7b73](https://github.com/Dicklesworthstone/frankensearch/commit/eee7b73dee846d4601cee9b8b67ad66147e4f880))
- Add synchronous two-tier search API alongside in-memory index improvements ([e081bc5](https://github.com/Dicklesworthstone/frankensearch/commit/e081bc578ada4ed9e9dab06476b3737e3dad6541))

### WAL-Based Incremental Mutations (fsfs CLI)

- Add `append-batch`, `delete`, `compact`, and `daemon` commands for WAL-based incremental index mutation without full rebuilds ([0fadc4d](https://github.com/Dicklesworthstone/frankensearch/commit/0fadc4d3fdfc7c5f0ccafcbf5eb3f93747e375af))
- Document WAL commands in help text and shell completions ([1b88d5e](https://github.com/Dicklesworthstone/frankensearch/commit/1b88d5e46e494116defb13dde03499f22397c2bc))

### Async Runtime Compatibility

- Rename `LockError::PolledAfterCompletion` to `Cancelled` across all crates for clarity ([5151d47](https://github.com/Dicklesworthstone/frankensearch/commit/5151d473b1ff09836c89e381ed49f317f4ec7ffb))
- Handle `PolledAfterCompletion` LockError variant in embed, lexical, and rerank crates ([1359551](https://github.com/Dicklesworthstone/frankensearch/commit/1359551eaaa8c098474083738e68f8593456921c))
- Update `asupersync` to 0.2.8 and then 0.2.9 ([ba3ab85](https://github.com/Dicklesworthstone/frankensearch/commit/ba3ab85f0c8a0d713706d15556101cf32fce9683), [ede9fc8](https://github.com/Dicklesworthstone/frankensearch/commit/ede9fc8ec4f64f8e452e02ce9a0fbbd97535c0a8))
- Remove 6 unreachable duplicate `Cancelled` match arms across lexical, rerank, and embed crates ([3e6b29e](https://github.com/Dicklesworthstone/frankensearch/commit/3e6b29e4a6898ebc9ae9d8dea50eb95e2958c3e3))

### Build & CI

- Decouple release CI builds from quality gate so tag pushes produce artifacts ([9b9accb](https://github.com/Dicklesworthstone/frankensearch/commit/9b9accb51ea9c2c264aec428df886c91f71fc471))
- Exclude `tools/optimize_params` from default build; add `--recurse-submodules` to install.sh ([35becff](https://github.com/Dicklesworthstone/frankensearch/commit/35becff5ceda7865e49f3c4923410a6bcb1c61e3))
- Remove invalid `const fn` qualifiers from phase gate builder methods ([900898b](https://github.com/Dicklesworthstone/frankensearch/commit/900898b8c770df2b758793331870e82c8fd607c9))

### Tests

- Add comprehensive test coverage for fsfs update verification path ([da7acf5](https://github.com/Dicklesworthstone/frankensearch/commit/da7acf55a633b5a28e6f82118bd14b4b43ce1383))

---

## [v1.1.3](https://github.com/Dicklesworthstone/frankensearch/releases/tag/v1.1.3) -- 2026-02-23

> **Bug fixes, PDF extraction, lite builds** -- [Full diff from v1.1.2](https://github.com/Dicklesworthstone/frankensearch/compare/v1.1.2...v1.1.3)
>
> Annotated tag. Published as a GitHub Release.

### PDF & Document Processing

- Native PDF text extraction -- `fsfs index` and `fsfs search` can now process PDF files directly without external tooling ([efc26cc](https://github.com/Dicklesworthstone/frankensearch/commit/efc26cc2fd5b6444efb1efcfa45cabb8a030982e))

### Lite / Offline Builds

- `embedded-models` feature flag for lite/offline builds that bundle models at compile time ([9fbdbd6](https://github.com/Dicklesworthstone/frankensearch/commit/9fbdbd6a82c4a0443aef5756c5b433d24cdd42d7))

### Search Quality & Observability

- Rank movement explanations -- `TwoTierSearcher` now surfaces why a result moved between Phase 1 and Phase 2 ([117f955](https://github.com/Dicklesworthstone/frankensearch/commit/117f95539b4387c1a1e96516618cfc386d663b59))

### Installer & Update Pipeline

- Beautiful download progress with file-size display ([2886323](https://github.com/Dicklesworthstone/frankensearch/commit/2886323fa2de42738e3e51681ed2f1f8fef7f53a))
- Fix six security and correctness issues in installer and update logic ([97ac428](https://github.com/Dicklesworthstone/frankensearch/commit/97ac428f729eb830e06f19f7f6b04f2049f9506f))
- Harden release asset URL and checksum handling ([20aa045](https://github.com/Dicklesworthstone/frankensearch/commit/20aa045be191d4ce76b7dbf490362c7ae906e9b3))

### Bug Fixes

- Fix seven code-review bugs: ANSI box border rendering, `.max` vs `.min` confusion, `pdf_extract` panic guard, model ID lookup, else-if cleanup, `--expand`+`--daemon` warning ([f21ba72](https://github.com/Dicklesworthstone/frankensearch/commit/f21ba7225e0c181c0eafd1e161236a8eb4802507))
- Improve searcher module reliability ([97e340d](https://github.com/Dicklesworthstone/frankensearch/commit/97e340da0ddff51ba2bdb2a76b8bab018f6b151a))

---

## [v1.1.2](https://github.com/Dicklesworthstone/frankensearch/releases/tag/v1.1.2) -- 2026-02-22

> **Fix version reporting, update mechanism, and TUI visibility** -- [Full diff from v1.1.0](https://github.com/Dicklesworthstone/frankensearch/compare/v1.1.0...v1.1.2)
>
> Lightweight tag. Published as a GitHub Release.

### Release & Update Infrastructure

- Overhaul release asset system with proper Windows support and SHA256SUMS, refactor pipeline dedup logic ([7f4f8c7](https://github.com/Dicklesworthstone/frankensearch/commit/7f4f8c732f0918adcf3a3ce974fa84bf78dbae6b))
- **Version reporting** -- binary now correctly reports its actual version instead of `v0.1.0`
- **Update mechanism** -- `fsfs update` constructs correct download URLs matching release asset naming (`fsfs-{version}-{triple}.{ext}`)
- **SHA256SUMS** -- update verification downloads the release-level checksum file instead of per-artifact sidecars
- **Windows target triple** -- correct detection for `x86_64-pc-windows-msvc` and `aarch64-pc-windows-msvc`

### CLI & UX

- **TUI visibility** -- running `fsfs` with no args now prints diagnostic messages when the TUI exits
- Tighten root probe limits, expand excluded directories, and improve first-run UX ([3cdae25](https://github.com/Dicklesworthstone/frankensearch/commit/3cdae25fa2e47360edab7bed9e9e6cd3fe07db1d))

### Performance & Correctness

- Use `HashSet` for O(1) duplicate `doc_id` detection in `TwoTierIndexBuilder` ([8cd272a](https://github.com/Dicklesworthstone/frankensearch/commit/8cd272a9b714dfdf7ce5ad294d1095c3e24d9ce4))
- Use `BTreeSet` for deterministic path ordering in `PendingEvents` ([378af78](https://github.com/Dicklesworthstone/frankensearch/commit/378af788b60319a1715cc56a9c3e069723a258e7))
- Populate actual index path in WAL `IndexCorrupted` error for better diagnostics ([b72bfd4](https://github.com/Dicklesworthstone/frankensearch/commit/b72bfd41e4b9088dedbc382f1ebb7252e797c54b))

---

## [v1.1.1](https://github.com/Dicklesworthstone/frankensearch/releases/tag/v1.1.1) -- 2026-02-22

> [Full diff from v1.1.0](https://github.com/Dicklesworthstone/frankensearch/compare/v1.1.0...v1.1.1)
>
> Lightweight tag pointing to the same commit as v1.1.0 (`82c18ff`). Published as a separate GitHub Release with patched release notes describing fixes that were folded into the v1.1.0 binary.

**Note:** v1.1.0 and v1.1.1 share the same commit. v1.1.1 was cut as a quick-follow release to document first-run fixes that shipped in the v1.1.0 binary but warranted explicit callout.

### Bug Fixes (documented retroactively)

- **Fix first-run hang on macOS** -- reduced filesystem probe budget (depth 2, 10K entries max) and excluded macOS system directories (`Library`, `Pictures`, `Movies`, etc.)
- **Add progress indicator** -- prints "Scanning for indexable directories..." before filesystem probe begins
- **SHA256SUMS filename** -- checksum file now has the correct name

### Platforms

| Platform | Asset |
|----------|-------|
| Linux x86_64 | `fsfs-1.1.1-x86_64-unknown-linux-musl.tar.xz` |
| macOS arm64 (Apple Silicon) | `fsfs-1.1.1-aarch64-apple-darwin.tar.xz` |
| Windows x86_64 | `fsfs-1.1.1-x86_64-pc-windows-msvc.zip` |

---

## [v1.1.0](https://github.com/Dicklesworthstone/frankensearch/releases/tag/v1.1.0) -- 2026-02-22

> **Crates.io publishing, resilient indexing, macOS Apple Silicon support** -- [Full diff from v1.0.0](https://github.com/Dicklesworthstone/frankensearch/compare/v1.0.0...v1.1.0)
>
> Lightweight tag. Published as a GitHub Release.

### Crates.io Publishing & Dependency Migration

- Switch all workspace dependencies from local path references to crates.io registry versions ([1fceef4](https://github.com/Dicklesworthstone/frankensearch/commit/1fceef4a5e62a33ce2b50ab5edede0516763a145))
- Bump core to v0.1.2 and index to v0.1.2 for crates.io republish ([c1676fb](https://github.com/Dicklesworthstone/frankensearch/commit/c1676fbe5b0d78f0ec0ac2735b02d2572fa8d25f))
- Add README.md files for all 12 crates for crates.io presentation ([790cbb0](https://github.com/Dicklesworthstone/frankensearch/commit/790cbb0d45a6b7cf241d44415e1e6b971f6d8700))
- Adapt to ftui-text 0.2.1 API changes ([be772f7](https://github.com/Dicklesworthstone/frankensearch/commit/be772f7e80286b6b66fc0cf6103f8d316451ae9a))

### Resilient Indexing Pipeline

- Checkpoint resume, embedding retries, degraded-mode completion, watcher auto-restart, and heap/normalization fixes ([4547323](https://github.com/Dicklesworthstone/frankensearch/commit/45473238fa4cdcf5b3408a5303b8efd026c48563))
- Prevent infinite loop in snapshot walker on symlink cycles ([af02a5d](https://github.com/Dicklesworthstone/frankensearch/commit/af02a5d73693b99ad59cb761c6519e3b096c319e))
- Recognize Johnson-Lindenstrauss embedders as hash embedders in storage ([1738a6b](https://github.com/Dicklesworthstone/frankensearch/commit/1738a6bd2f87da22f55eaf87acbbbd0a787911b0))

### Search Pipeline Hardening

- Fix nested markdown links, optimize diff, stabilize MMR, add bounds checks ([ee88129](https://github.com/Dicklesworthstone/frankensearch/commit/ee881297165bb75912a9a0df158d1b5d22474539))
- Improve identifier detection, WAL-first lookups, score normalization, and job queue dedup ([a74d3f2](https://github.com/Dicklesworthstone/frankensearch/commit/a74d3f2c0fe6e597cd5e7a73d191776c3bad042b))
- Model manifest expansion, index reconciliation, and storage pipeline hardening ([adc3f45](https://github.com/Dicklesworthstone/frankensearch/commit/adc3f454a189179eb95ab39bc568c761c5b9f3fd))
- Deduplicate WAL entries and fix ULID generation with telemetry prefix ([595aa48](https://github.com/Dicklesworthstone/frankensearch/commit/595aa48937d56fb48677daaa54f0f1f39dfc9d59))

### Platform Support

- **macOS arm64 (Apple Silicon)** added as a first-class release target with pre-built binary
- Tighten root probe limits and expand excluded directories for better first-run UX on macOS ([3cdae25](https://github.com/Dicklesworthstone/frankensearch/commit/3cdae25fa2e47360edab7bed9e9e6cd3fe07db1d))
- Fix `version` subcommand (use subcommand instead of `--version` flag) in install script self-test ([35dbcd5](https://github.com/Dicklesworthstone/frankensearch/commit/35dbcd5f3cf8a21ef86745bbe1444fda4727039c))

### Platforms

| Platform | Asset |
|----------|-------|
| Linux x86_64 | `fsfs-1.1.0-x86_64-unknown-linux-musl.tar.xz` |
| macOS arm64 (Apple Silicon) | `fsfs-1.1.0-aarch64-apple-darwin.tar.xz` |
| Windows x86_64 | `fsfs-1.1.0-x86_64-pc-windows-msvc.zip` |

---

## [v1.0.0](https://github.com/Dicklesworthstone/frankensearch/releases/tag/v1.0.0) -- 2026-02-21

> **First stable release** -- [Full diff from v0.1.0](https://github.com/Dicklesworthstone/frankensearch/compare/v0.1.0...v1.0.0)
>
> Lightweight tag. Published as a GitHub Release.

First stable release of the `fsfs` CLI, marking the two-tier hybrid local search engine as production-ready.

### Canonicalization & Reranking Overhaul

- Rewrite the query canonicalization pipeline and add fastembed-based cross-encoder reranker ([1445c78](https://github.com/Dicklesworthstone/frankensearch/commit/1445c7805cad0b6768b724a5e93b74f19cf9de65))
- Add multi-model ONNX embedder support via `OnnxEmbedderConfig` ([41c69be](https://github.com/Dicklesworthstone/frankensearch/commit/41c69be0791bf5689fee97134983a7e69e9ebdfc))

### Stability & Correctness

- Work around VDBE `sqlite_master` parameterized query limitation ([567d816](https://github.com/Dicklesworthstone/frankensearch/commit/567d8160efe1d6ef74c7070667888b174fa6e65a))
- Fix daemon modules, exclude pattern suffix matching, and clippy warnings ([2ca9040](https://github.com/Dicklesworthstone/frankensearch/commit/2ca90406e8fcf829b9a8f3ac29063916cff9fa7d))
- Resolve workspace-level dead code errors and fix 2 failing fsfs tests ([d7f144f](https://github.com/Dicklesworthstone/frankensearch/commit/d7f144f71573e04f6ae6b4173f2b787422131223))
- Resolve compilation errors, lifetime annotations, and clippy warnings across workspace ([3a280c6](https://github.com/Dicklesworthstone/frankensearch/commit/3a280c663f59e3dcaf0cbee62ea0157195467ef4))
- Fix Windows build portability and installer checksum fallback ([7f8649e](https://github.com/Dicklesworthstone/frankensearch/commit/7f8649e04a0a1953a21d9a43970d12611f3a681c))
- Remove spurious lifetime annotations, update sibling dep refs, fix embed auto_detect ([0bdbac9](https://github.com/Dicklesworthstone/frankensearch/commit/0bdbac941b9e3deefeeb280a2debbf9a9f4105ae))

### Runtime & Configuration

- Refine FSFS runtime configuration and update ops dashboard screens ([139b70d](https://github.com/Dicklesworthstone/frankensearch/commit/139b70dfdd6d07f82df85b92cb6c83d7e43038e8))

### Platforms

| Platform | Asset |
|----------|-------|
| Linux x86_64 | `fsfs-1.0.0-x86_64-unknown-linux-musl.tar.xz` |
| macOS arm64 (Apple Silicon) | `fsfs-1.0.0-aarch64-apple-darwin.tar.xz` |
| Windows x86_64 | `fsfs-1.0.0-x86_64-pc-windows-msvc.zip` |

---

## [v0.1.0](https://github.com/Dicklesworthstone/frankensearch/releases/tag/v0.1.0) -- 2026-02-19

> **Initial public release** -- [Full diff from initial commit](https://github.com/Dicklesworthstone/frankensearch/compare/42156796c494...v0.1.0)
>
> Annotated tag. Published as a GitHub Release.

The first public release of frankensearch -- a two-tier hybrid local search engine for Rust with the `fsfs` standalone CLI. This release includes the full workspace of 11 crates and approximately 240 commits over 6 days of intensive multi-agent development (2026-02-13 through 2026-02-19).

### Two-Tier Progressive Search Engine

- Fast initial results (<15 ms target) followed by quality-refined results (~150 ms target)
- Reciprocal Rank Fusion (RRF) combining lexical BM25 and semantic vector similarity
- Configurable score blending between fast and quality tiers (`quality_weight`)
- Graceful degradation -- `SearchPhase::RefinementFailed` preserves Phase 1 results when quality tier errors or times out
- Deterministic ordering for reproducible ranking via stable tie-break logic
- Query classification (`identifier`, `short keyword`, `natural language`) with adaptive budgets
- Exclusion queries (`-term`) for filtering unwanted results
- Negation-aware canonicalization pipeline

### Embedding System

- Hash embedder (zero model downloads) for dev/CI
- `model2vec` embedder (potion-multilingual-128M for fast tier)
- `fastembed` embedder (all-MiniLM-L6-v2 for quality tier)
- Automatic embedder stack detection and fallback ([54b11f6](https://github.com/Dicklesworthstone/frankensearch/commit/54b11f63f66b201d6df62731fee1c871c2c4ce04))
- Streaming model downloads with manifest validation and batch size clamping ([5a09ad9](https://github.com/Dicklesworthstone/frankensearch/commit/5a09ad9dfdb16ed159db0c376c61ef48f1fc8e9f))
- Filesystem-backed verification cache for model manifests ([0d1b78a](https://github.com/Dicklesworthstone/frankensearch/commit/0d1b78a1feb2023f566d7b18549afdb17ffdef9f))
- Dimension reduction support

### Vector Index (FSVI Format)

- Memory-mapped on-disk format with f16 quantization by default
- SIMD dot products with NaN-safe total ordering
- Zero-alloc byte-level SIMD dot products eliminating thread-local scratch buffers ([3ae2caa](https://github.com/Dicklesworthstone/frankensearch/commit/3ae2caa70d9078189170ad33b529c45120ea61b4))
- Heap-based top-k selection
- WAL journaling for crash recovery with corrupted trailer detection ([cb43051](https://github.com/Dicklesworthstone/frankensearch/commit/cb43051f3da60527360d03576b45831b635c6c98))
- HNSW approximate nearest-neighbor path with persistence and graph-ranking integration ([3409623](https://github.com/Dicklesworthstone/frankensearch/commit/3409623b66fecb3a1d7f7880e1e9ddb39ffa6a55), [3ad4326](https://github.com/Dicklesworthstone/frankensearch/commit/3ad4326fd63a3f53d0d90d48f0e5ea1c74c2a4da))
- Soft-delete with rollback support ([8dd09e6](https://github.com/Dicklesworthstone/frankensearch/commit/8dd09e6b8e2e7ce030271acb17053dd2509f1d7a))
- Mmap-backed VectorIndex ([a0a96fd](https://github.com/Dicklesworthstone/frankensearch/commit/a0a96fd4dee03ca5eb1d559bcae8ba6148109858))

### Fusion Pipeline

- Adaptive fusion with circuit breaker and phase gating ([e9551bb](https://github.com/Dicklesworthstone/frankensearch/commit/e9551bb60254826c451bc9435017b2be597e31ad))
- Pseudo-relevance feedback (PRF) and Maximal Marginal Relevance (MMR)
- Conformal calibration for score confidence
- Query-biased PageRank graph ranking and 3-input RRF ([da611e6](https://github.com/Dicklesworthstone/frankensearch/commit/da611e6596ef05e099bcb2697869300bc1f7bbfc))
- RRF explain support ([b1541ca](https://github.com/Dicklesworthstone/frankensearch/commit/b1541ca254c387f9dfd4ac348aad3906b0d27faf))
- NaN/Infinity fallback in RRF scoring ([5dba362](https://github.com/Dicklesworthstone/frankensearch/commit/5dba3628ae604a1f45634ac6d2b5901d3de03ff2))
- Federated search with interaction testing infrastructure ([de2bddc](https://github.com/Dicklesworthstone/frankensearch/commit/de2bddc80961a5d2c4f9e3d96577d0ab051a79c7))

### FSFS CLI Product

- `fsfs search` with progressive delivery (`--stream`, `--format jsonl/toon/csv/table/json`)
- `fsfs index` with filesystem watching and incremental updates
- `fsfs explain` for result explanation surfaces
- `fsfs doctor` for health checks
- `fsfs status` for runtime diagnostics
- Daemon transport with query caching, unbounded-recall tuning, and fallback when daemon unavailable ([e4870f8](https://github.com/Dicklesworthstone/frankensearch/commit/e4870f82809ea42969ddf05a513ee9a60ab35321), [068121d](https://github.com/Dicklesworthstone/frankensearch/commit/068121dca3382a618a8dd8ad770c9f2b7dfe8bb7))
- Auto-detect output format for non-TTY environments ([b7813295](https://github.com/Dicklesworthstone/frankensearch/commit/b7813295ca0f280197f958f0e5db11d28c6f22f8))
- Adaptive debounce engine for search execution ([85a4380](https://github.com/Dicklesworthstone/frankensearch/commit/85a4380838ef7fe81d1e430e1401480f2159f77a))
- Semantic VOI gate, cass-compatible Tantivy index, and TUI render/timing overhaul ([3e5bcfb](https://github.com/Dicklesworthstone/frankensearch/commit/3e5bcfba3b9ad093f5cbdac52d8fa9f9b9e5053e))
- Pressure-aware backoff, redaction hardening, and repro diagnostic expansion ([40839e1](https://github.com/Dicklesworthstone/frankensearch/commit/40839e1abfec2ab1197fde30737e9677f60cf4a2))
- Batch indexing pipeline, vector skip diagnostics, and WAL stale-detection fix ([5d40423](https://github.com/Dicklesworthstone/frankensearch/commit/5d40423d3f23f7935b359fafdbebb8b56b2bdf16))

### Storage & Durability

- FrankenSQLite-backed metadata persistence with content-hash dedup
- Immediate transactions, ingest pipeline, staleness detection ([fe4fca4](https://github.com/Dicklesworthstone/frankensearch/commit/fe4fca4d09f5e76328778fc6c27d539c7d8a8622))
- Concurrent schema bootstrap with race-safe upsert ([780b676](https://github.com/Dicklesworthstone/frankensearch/commit/780b676e78314750414c722963f5c7e8fa4a60cf))
- File protector with e2e corruption recovery and atomic operations ([edf2c4a](https://github.com/Dicklesworthstone/frankensearch/commit/edf2c4a82f65d78628d1b27eeb41eecc4e22ee00))
- fsync hardening for all production metadata writes, including sidecar and repair files ([477b713](https://github.com/Dicklesworthstone/frankensearch/commit/477b7137c4f7552f767701a04b012fb69941150a), [391f1fa](https://github.com/Dicklesworthstone/frankensearch/commit/391f1fa8e01766bec72b61295faf537374f1c832), [3a2e61b](https://github.com/Dicklesworthstone/frankensearch/commit/3a2e61b5484a8d761f9ba1da5f69ef433c99cea2))
- StorageDataSource with storage-backed ingest pipeline and IndexBuilder durability/lexical wiring ([bf2ed68](https://github.com/Dicklesworthstone/frankensearch/commit/bf2ed68ac78cf00887281f38aaa89f263b0603f6))

### Ops Dashboard & Telemetry

- Multi-screen TUI dashboard: alerts/SLO, fleet, resources, analytics, timeline ([fc155e3](https://github.com/Dicklesworthstone/frankensearch/commit/fc155e344bcfeda0d805219670b0bd6eb1eedde3), [590f3e0](https://github.com/Dicklesworthstone/frankensearch/commit/590f3e04c1a343a35e5a2116ff4e855338f84954))
- Telemetry ingest pipeline with backpressure, attribution, and lifecycle tracking ([dac02d3](https://github.com/Dicklesworthstone/frankensearch/commit/dac02d3556c9dba1931b48c5e767304ae7e0fbd6))
- Control-plane health alerting and self-monitoring ([814331a](https://github.com/Dicklesworthstone/frankensearch/commit/814331aff12b0752877e44ce08dff6c48825f663))
- Live resource telemetry collection and ops ingestion pipeline ([2f61155](https://github.com/Dicklesworthstone/frankensearch/commit/2f61155e644e95cafced01baf39b9a96a1fae3d5))
- FrankenSQLite-backed telemetry storage ([4e18736](https://github.com/Dicklesworthstone/frankensearch/commit/4e1873664b4640c50232c231a1ab8ae524c7779c))
- Migration to FrankenTUI backend ([85e44e0](https://github.com/Dicklesworthstone/frankensearch/commit/85e44e09589512e18d57a4a4dc942634312f7661))

### Resilience & Safety

- Graceful lock recovery (no panic-on-poison) across all concurrent components ([968a6b8](https://github.com/Dicklesworthstone/frankensearch/commit/968a6b8f5a1036861fc57edfcb8027566065f3a3))
- Fix 14 NaN-blindness and safety bugs across 8 files ([c0eea15](https://github.com/Dicklesworthstone/frankensearch/commit/c0eea158a4e9407fda63949a8bf6636b7da9b7b1))
- Eliminate TOCTOU race in sentinel and PID file acquisition ([28f4ab3](https://github.com/Dicklesworthstone/frankensearch/commit/28f4ab34ef3017f42e5514ff3aa556974aaee08f))
- Block path traversal in model manifests and harden searcher indexing ([b994a1c](https://github.com/Dicklesworthstone/frankensearch/commit/b994a1c6fac194708d04bfb4f2644d503514773b))
- Harden self-update pipeline, add ULID telemetry IDs, improve WAL atomicity ([08569f5](https://github.com/Dicklesworthstone/frankensearch/commit/08569f5d638b3f6b3894ae3793b0ff6dedabf81d))

### Cross-Platform & Packaging

- Linux x86_64 (`musl` static binary)
- Windows x86_64 (zip + standalone exe) with CI build target ([af41cdc](https://github.com/Dicklesworthstone/frankensearch/commit/af41cdc3089350b3006869679936dd0cbe823715))
- curl|bash installer with HTTP proxy forwarding and background daemon service installation (systemd / launchd / schtasks) ([83f3298](https://github.com/Dicklesworthstone/frankensearch/commit/83f32989373b16f3c950dd6220568cad7be4a185))
- MIT License with OpenAI/Anthropic Rider ([9f60b71](https://github.com/Dicklesworthstone/frankensearch/commit/9f60b71daefe58496503d78a0c5303de5f716c70))
- Published to crates.io (core crates v0.1.1) ([a8d64a0](https://github.com/Dicklesworthstone/frankensearch/commit/a8d64a0605b373ea5875b4fa95266c23a3529fec))

### Build System & Quality

- Feature-flag tier system: `default` (hash), `semantic`, `hybrid`, `persistent`, `durable`, `full`, `full-fts5`
- CMA-ES hyperparameter optimizer for fusion pipeline tuning ([979b09c](https://github.com/Dicklesworthstone/frankensearch/commit/979b09c0309c02180d9cad5cb770a1ec9119fc12))
- IR evaluation metrics: nDCG@K, MRR, Recall@K, MAP with bootstrap confidence intervals
- Benchmark baseline matrix and pressure simulation harness ([dff3387](https://github.com/Dicklesworthstone/frankensearch/commit/dff33875558285ee8cf6f06bf223b73fd6618d49))
- Dependency upgrades: tantivy 0.25, fastembed 5.8, ort rc10 ([df53b6e](https://github.com/Dicklesworthstone/frankensearch/commit/df53b6ee43b8d5d63f3a7c769c4ef0cd90f20a61))
- Pin asupersync to v0.2.0 ([3818edb](https://github.com/Dicklesworthstone/frankensearch/commit/3818edbc973d1bde7ffeee13043d2217c1df2b2f))

### Concurrency Model

- Built on `asupersync` and capability context (`Cx`), not Tokio
- Cancellation-aware search phases and timeouts
- Deterministic TUI replay and evidence ledger hooks ([251e618](https://github.com/Dicklesworthstone/frankensearch/commit/251e618c9a0443df866b11fca74ab37203a0a107))

### Architecture (11-Crate Workspace)

| Crate | Responsibility |
|-------|---------------|
| `frankensearch` | Facade crate with top-level public API and re-exports |
| `frankensearch-core` | Shared types, traits, errors, config, query canonicalization/classification, metrics/eval helpers |
| `frankensearch-embed` | Embedding backends and fallback stack (`hash`, `model2vec`, `fastembed`), streaming model downloads |
| `frankensearch-index` | FSVI vector storage, SIMD dot products, top-k search, WAL, optional ANN (HNSW) |
| `frankensearch-lexical` | Tantivy schema/index/search for BM25 lexical retrieval |
| `frankensearch-fusion` | RRF fusion, two-tier orchestration, blending, adaptive fusion, PRF, MMR, circuit-breaker, federated search |
| `frankensearch-rerank` | Cross-encoder reranking integration |
| `frankensearch-storage` | FrankenSQLite metadata persistence, dedup/content-hash tracking, embedding queue |
| `frankensearch-durability` | Repair/protection primitives for index artifacts and segment health |
| `frankensearch-tui` | Shared TUI shell, input, theme, replay framework |
| `frankensearch-ops` | Fleet observability/control-plane TUI and telemetry materialization |

---

## Pre-Release History

> 2026-02-13 -- Project scaffolding and planning phase before the first tagged release.

- Initial commit: project scaffolding, README, AGENTS.md, and beads task graph ([4215679](https://github.com/Dicklesworthstone/frankensearch/commit/42156796c494a74d4dfad83301d25bec04058c61))
- Document `asupersync` as mandatory async runtime, purge Tokio references ([3f29794](https://github.com/Dicklesworthstone/frankensearch/commit/3f2979450fb9c924cbcea07ecf76a8279b183f5a))
- Initialize Rust workspace with six-crate hybrid search architecture ([f39c793](https://github.com/Dicklesworthstone/frankensearch/commit/f39c793a94e1e687cae0db104c6f1c5f6df02f89))
- Implement full search pipeline across embed, index, lexical, fusion, and rerank crates ([3965991](https://github.com/Dicklesworthstone/frankensearch/commit/39659917d5a3a55be73a68cbc39aa30eba3b39c1))
- Add storage, durability, fsfs, tui, and ops crates to workspace ([484f9cc](https://github.com/Dicklesworthstone/frankensearch/commit/484f9cc9e266f02348b44ff3c09557838eb06be0))
- Expand workspace config, facade crate, and README with feature-flag tier system ([efe8ca6](https://github.com/Dicklesworthstone/frankensearch/commit/efe8ca6d4f92d6da2346e9a58a479ea1af5ca22f))
