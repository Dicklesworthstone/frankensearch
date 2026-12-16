# Terminal subscriptions

`fsfs live-search --tui` renders the existing subscription in a native Unix
alternate-screen terminal instead of writing NDJSON to stdout:

```sh
fsfs live-search --index-dir /path/to/store --query 'connection pool' --tui
fsfs live-search --index-dir /path/to/store --query 'connection pool' \
  --hybrid --config /path/to/fsfs.toml --tui
```

The ordinary lexical mode still loads no models or configuration. `--hybrid`
uses the same retained Initial/Refined pipeline as machine output. The view
shows committed results, rank, score, path/line and the selected result's stored
snippet when its payload includes one. It never rereads mutable source text to
fill a missing preview. If only the quality producer is incompatible, the
valid Initial window stays visible with a refinement failure. In hybrid
NDJSON, inspect `phase` as well as the exit code. A `refinement_failed` frame
has no replacement update, even when `--once` exits successfully.

Up/Down or `j`/`k` select a result, Page Up/Down move ten rows, and Home/End jump
to the first/last result. Selection follows document identity when a new
publication or refined phase changes ranks. Removing the selected document
chooses a remaining neighboring rank. `q`/Escape stop the subscription; Ctrl-C
interrupts it. Resizing redraws the same window without requerying.

Press `/` or Enter to edit the current query. Ctrl-U clears the draft, Enter
submits it and Escape abandons it. While editing, `q`, `j` and `k` insert text.
Typing alone runs no search. The editor accepts up to 64 KiB of UTF-8 and
rejects oversized pastes as a whole.

The latest submitted change waits for the current phase sequence to finish,
then starts a fresh result window at the first hit. The server keeps its
admitted readers, models, filter and overall deadline. Submitting the same
query does nothing. A query change alone never publishes a generation.
Machine NDJSON subscriptions keep their original query.

The separate [`fsfs-live` frontend](live-search-tui.md) is read-only and
requires another process to publish changes. The native terminal backend
restores raw mode, cursor visibility and the alternate screen on exit. Both
stdin and stdout must be terminals; redirected `--tui` is refused before
configuration, model admission or source indexing. `--format` and `--tui`
cannot be combined. Omit `--tui` for the unchanged NDJSON protocol.

For a read-only view, `--max-updates` counts completed refreshes from query
changes and publications. Omit stopping limits for an ongoing subscription.
`--once`, a reached update limit or a timeout restores the terminal on exit.

With [`--watch-source`](live-search-source-watch.md), keep the source and
store disjoint. Only actual publications count toward `--max-updates`.
Choose `--once` or a finite update limit to keep every bundle. Running without
a publication limit requires explicit `--collect-superseded` consent, even
with a timeout. That flag authorizes store-wide removal after delivery,
including older unpinned generations and abandoned builds. It preserves the
active generation, its predecessor and live pins. Query edits alone never
trigger collection. Lexical watching needs no models or configuration.
Hybrid models must already be installed.

The renderer consumes the same complete records as a machine client. It checks
query, schema, sequence, previous revision, physical generation, phase ordering,
identities, ranks and counts before installing an update. A delta is applied
atomically, never one row at a time. Failed decoding or presentation stops the
command without acknowledging that update. Both each record and the retained
result window have 16 MiB bounds. Frame-local grapheme pools prevent memory
growth from old rendered text. Display-only control/bidi characters are removed;
wire payloads and search scores are unchanged.

Input and the owned search/watch future share the existing request task. No
input thread, detached indexer or second runtime is started. Input checks occur
between asynchronous polls; cancellation cannot preempt a synchronous filesystem,
model, query or terminal-output syscall already running.
