# Watch while complete-generation searches remain available

This route is for the Unix complete-generation store, which a watch into a
directory with no index—or into a completed legacy index root
(`index_sentinel.json` with `generation_complete = true`)—creates on Linux (on
macOS, or to force-convert an incomplete legacy root, set
`FSFS_COMPLETE_GENERATIONS=1`; `FSFS_COMPLETE_GENERATIONS=0` keeps the legacy
mutable watcher). Use a store outside the source tree or
beneath one of its hidden directories, like the default in-project
`.frankensearch`; the watcher ignores the store's own writes. Its parent must
already exist. Configure verified
semantic models and a generation-local catalog as in
[complete-generation rebuilding](complete-generation-rebuilds.md).

```toml
[storage]
db_path = "{index_dir}/catalog.sqlite"
```

Start the first build and keep watching:

```sh
fsfs watch /work/source \
  --index-dir /work/search-store --config /work/fsfs.toml --format jsonl
```

`index /work/source --watch` uses the same complete-store route. Once created,
the store is recognized whatever the environment variable says. Watch
output accepts `table`, `jsonl`, or `toon`; unframed JSON/CSV output is refused
before creating the store. Each successful publication emits the existing index
receipt fields with command `watch`, including generation ID and durable status.

In another process, use the store rather than an individual generation directory:

```sh
fsfs search "connection pooling" --index-dir /work/search-store \
  --config /work/fsfs.toml --no-daemon --format json

fsfs serve --index-dir /work/search-store \
  --config /work/fsfs.toml --format jsonl
```

The watch registration stays alive across builds, but it owns no serving-index
writer. Each build acquires the complete-store publication lease and writes to
a fresh candidate. Already admitted readers retain their bundle; the existing
live server admits a successor between requests and invalidates its RAM query
cache. A failed initial build does not create usable search results. A failed
successor does not remove the already selected bundle.

## Changes and publication

Notifications coalesce for 500 milliseconds, capped at 5 seconds under a burst.
Registration happens before the initial scan. A consumed change window is taken
before rebuilding, never cleared after publication, so an event received during
the build remains pending. At most 128 bounded path hints are retained. A native
rescan indication, missing path, or hint overflow forces reconciliation instead
of silently losing change evidence. Ordinary access events do not trigger builds.

Source observation reuses the public discovery and mount policy used by ordinary
indexing, and admits only entries the indexer's walker discovers: files that
`.gitignore` (inside a repository), `.ignore` or global excludes skip, and hidden
entries, are not observed, so editing them never triggers a build. It collects
device/inode, byte length, nanosecond modification time and
change time during traversal, not in a second stat pass over an older listing.
Cancellation is checked before and after each lazy directory entry. Opened
directory identities are checked again before accepting the observation, and the
original source-root descriptor stays alive for the whole watch session. An
incomplete observation is rejected wholesale rather than applied as deletions.

In-scope file and observed-directory hints still force a rebuild when all
metadata values happen to match. A renamed directory is checked against the
previous observation as well as the current one. Ambiguous parent-traversal
hints force reconciliation. Excluded-file-only hints need not re-embed an unchanged corpus. A periodic
30-second membership/metadata reconciliation recovers observable changes when a
notification is lost; this is not a 30-second end-to-end freshness guarantee.

The candidate runs the normal indexing and full-search admission path. After its
inventory and files are sealed, a read-only precommit hook rechecks source
membership/metadata and pending in-scope changes. Only then does the existing
publication code repeat cancellation, lease-fence, and predecessor checks and
rename the selection pointer. Engine admission is not replaced by this hook.

An unreadable subtree, replaced source root, or failed native backend is an
error, not evidence that documents should be deleted. A raced observation or
build is retried after another quiet window. Three consecutive raced attempts
pause candidate allocation, while keeping the watch registration and previous
selected generation alive. Quiet-source probes run five seconds apart without
creating generation directories. Two matching observations without relevant
hints queue a forced catch-up build, even if no new notification arrives and the
source metadata equals the old baseline. A hint received during a probe remains
pending and prevents that probe from counting as quiet. Cancellation, failed
native backends and ordinary admission failures still propagate; they are not
converted into successful recovery or deletions.

The watcher binds its source baseline to the generation it published. It checks
that selection on idle polls, after quiet-source probes and at precommit. Another
publisher selecting a generation, or removal of the selection pointer, stops the
session with an error rather than retargeting its baseline or overwriting the
other publication. This check uses the bounded selection descriptor; it does not
rehash every generation file on each idle poll.

Once a pointer rename happens, output failure or cancellation cannot roll it
back. If directory synchronization fails after the rename, the existing
visible-but-durability-uncertain error is preserved, and no false durable receipt
is emitted. The native watcher is owned by the watch future and released when it
returns or is dropped; no separate indexing task is left running.

## When a watch edit uses a delta

After establishing a baseline, the watcher can prepare a batch of at most
128 changed paths. It reads at most 8 MiB per changed text file and 16 MiB
in total. Metadata-only paths consume a path slot without reading the body.
An observed removal needs evidence of physical absence. An ignore-rule
change or an unindexed replacement triggers normal reconciliation.

The watcher compares complete source observations and checks the source
again after sealing. Startup, forced catch-up, `--full`, unsupported policies
such as following symlinks, or exceeding a batch limit take the rebuild path.
A failed read cannot publish a prefix of the batch. A new event during the
build stays pending for the next observation.

## Restart reuse

The retained builder writes a version-2 `FSFS-REUSE.json` inside each completed
bundle when it has indexing checkpoint evidence. On Linux, a later process can
reuse that evidence when the actual running executable, the full resolved
configuration and the source root match. This applies to retained `index`
rebuilds and the builder used by `watch`. A legacy index keeps its own receipt
(`FSFS-LEGACY-REUSE.json`), and the first complete build in its directory seeds
from it, so converting the index carries its unchanged files. No additional
reuse flag is needed. Rerun the same indexing or watch command with the same
configuration and executable.

The proof hashes the executable opened through `/proc/self/exe`, not a pathname
that an upgrade may already have replaced, and checks that FSFS code belongs to
that image. It runs on the caller-owned blocking lane and retains the result
within the process. The executable read is bounded to 2 GiB and uses a 64 KiB
buffer; the code-mapping inventory is bounded to 4 MiB. No model is loaded for
this proof and no extra runtime or worker pool is created. A package version or
model label alone never authorizes reuse.

The ordinary indexer still checks source-content hashes and the appropriate
model producer before reusing an entry. Uncheckpointed tails and changed or
incompatible inputs are recomputed. By default (`--upgrade-reuse same-executable`)
a changed executable starts cold. On Linux, `--upgrade-reuse compatible-contract`
permits reuse across executables with matching versioned indexing contracts
and the required executable evidence. Configuration, source root, content,
producer and artifact checks still apply. Missing proof or a version-1
complete-store receipt cannot seed a restart. Platforms other than Linux,
unavailable `/proc` access, or hosts loading
FSFS code outside their main executable retain the process-local policy. This
is a compiled-code identity check under the existing cooperative deployment
contract, not attestation of every dynamically loaded system dependency.

Explicit full indexing bypasses the seed:

```sh
fsfs index /work/source --full --index-dir /work/search-store \
  --config /work/fsfs.toml --format json
```

The receipt's `executable_sha256` records the raw executable-file SHA-256 when
available. `session` remains useful for distinguishing processes; it is not a
credential. Logs distinguish `cross_process_reuse` eligibility from
`seeded_across_process`. Neither means that every document was actually reused.
Never edit a sealed receipt or copy a fingerprint from another binary to force
a match: it is part of the generation's authenticated inventory.

## Boundaries

Within one watch session, an eligible seeded rebuild can carry forward a file
whose observed stamp (inode, length, and modification and change times to the
nanosecond) still matches the generation it extends and that no notification
named: its checkpoint-proven lexical rows and vectors stay as they are, and it
is not reread, canonicalized or re-indexed. Changed, added and removed files are
applied. Startup, forced reconciliation (hint overflow or a backend rescan
request) and a plain `fsfs index` rerun need receipt evidence to prove files
unchanged. A file whose settled stamp (recorded
only once its change time is older than the filesystem's timestamp tick) still
matches is carried without being opened, and a file whose stamp moved is read
once and carried if its digest still matches. A file whose checkpoint entry
lacks the needed proof is reread. An edit that keeps every observed stamp and
raises no notification therefore keeps its old content until the file changes
again or `fsfs index --full` rebuilds it. When reuse is admitted the selected generation is
still seeded into the candidate (Quill segments are shared by hard link, since
Quill never rewrites one; vector, catalog and every other file is copied),
discovery still runs, and the normal validation and publication barriers remain.
Pausing hot sources bounds repeated candidate creation until quiet observations
agree, not total event-to-visible latency. Each published successor reclaims
older generations beyond the active generation and its immediate predecessor
(unless `FRANKENSEARCH_GENERATION_RETENTION=report` or `off` is set), while never
removing a generation still held by a live reader.

The observation is not an atomic filesystem snapshot. There remains an ordinary
cooperative-writer race between the final source check and pointer rename; later
notifications/reconciliation drive subsequent publication. No claim is made to
detect a lost event for an edit that preserves every observed metadata field.
This is not hostile-directory, anti-rollback, or privileged-adversary protection.

Complete-store readers support buffered CLI forwarding and progressive socket
requests as described in [complete-generation serving](complete-generation-rebuilds.md).
On Linux, a completed legacy index (`index_sentinel.json` with
`generation_complete = true`) is automatically promoted into a
complete-generation store on the next `fsfs index`, `fsfs watch`, or
`fsfs index --watch` (on macOS, or for an incomplete legacy root, set
`FSFS_COMPLETE_GENERATIONS=1`), seeding from `FSFS-LEGACY-REUSE.json` when the
completion receipt matches the running binary and configuration. Restart reuse beyond the
Linux proof described above remains process-local. Ctrl-C cancellation is wired
through the existing shutdown coordinator; no hard real-time latency is claimed
for synchronous native operations or indexing work. The first SIGINT or SIGTERM
stops the watch cleanly with exit status 0, as on the legacy layout: every
publication before it has printed its receipt. A build it interrupts is never
published; it stays on disk as an abandoned build until the next retention pass
reclaims it, and the next watch catches up. A second stop signal forces exit 130.

## Validation

```sh
cargo test -p frankensearch-fsfs --no-default-features --lib retained_reuse
cargo test -p frankensearch-fsfs --no-default-features --lib complete_watch
cargo test -p frankensearch-fsfs --no-default-features --test complete_generation_watch_cli
FSFS_COMPLETE_GENERATION_TEST_MODEL_DIR=/verified/model-cache \
  cargo test -p frankensearch-fsfs --no-default-features --features semantic-support \
  --test complete_generation_watch_cli complete_watch_binary_keeps_search_available \
  -- --ignored --exact
```

The Linux `retained_reuse::execution::restart_tests` parent tests launch fresh
copies of the test executable with caller-owned blocking pools. They verify
cross-process seed admission, unchanged-input inference counts, changed-source
and membership reconciliation, configuration/full-reindex invalidation, and a
negative control with changed executable bytes but unchanged compiled test logic.
Each child must produce a checked report; a zero-test harness exit is insufficient.
Child lifetimes are bounded and cleanup reaps only the test's own subprocess.
The ignored `restart_child` is an internal helper invoked by the parent tests,
not a separate acceptance test. These use an explicitly counted hash provider;
they do not establish real-model quality, speedups or watch freshness.

The ignored semantic subprocess test requires real verified Potion model files.
It keeps the production watcher alive across independent search processes while
checking add/rename/delete visibility and predecessor retention. Its final child
kill is cleanup, not evidence of graceful signal handling. Library tests exercise
the owned lifetime, publication guard, missed-notification recovery, source
identity, mid-listing cancellation and partial-observation refusal. Recovery
tests cover paused candidate counts, catch-up without another event, old-reader
retention, hints/backend failures during probes, cancellation and outside
publications at the idle, settling and precommit boundaries. These are not a
real-model performance qualification or proof of bounded freshness under churn.

To check both upgrade policies on Linux, run the changed-image control
alongside the two policy tests. The three parent tests check refusal under
the default, explicit contract reuse across executable changes, and rejection
when configuration, contract or full-reindex policy rules out reuse.

```sh
cargo test --locked -p frankensearch-fsfs --lib -- \
  restart_changed_executable_bytes restart_cli_upgrade_policy_
```

These synthetic restart tests leave real-model upgrade qualification and
performance measurement to the release checks.
