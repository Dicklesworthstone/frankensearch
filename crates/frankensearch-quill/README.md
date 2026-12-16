# frankensearch-quill

Quill is frankensearch's native, deterministic lexical search engine.

It provides BM25-ranked term, phrase, boolean, range, set, prefix, and glob
queries without embedding Tantivy in the production engine. Quill owns its
on-disk segment format, term dictionary, postings and positions codecs,
snapshot publication, tombstone-aware compaction, snippets, and
search-while-indexing delta segments.

## Design

- Compile-time schemas cover the default frankensearch, fsfs and CASS layouts.
- Quill sorts hits by descending BM25 score and breaks ties by ascending
  global document ID. Eligible term unions use MaxScore or block-max WAND
  pruning.
- Readers retain immutable snapshots while a writer publishes newer
  generations. On disk, Quill supports two-slot manifests and blue-green
  generation publication.
- Callers supply an `asupersync::Cx`. Queries can return typed cancellation
  and work-budget errors.

The opt-in `tantivy-oracle` feature adds Tantivy for differential tests and
benchmark comparisons.

## Core types

- `QuillIndex` creates, opens, updates, commits, deletes, and compacts an index.
- `QuillSearchSnapshot` is an immutable, generation-bound search view.
- `QuillSearchResult` and `QuillSnippetHit` expose ranked and highlighted hits.
- `QuillConfig` controls sharding, compaction, work budgets, and publication.
- `DefaultQueryParser` and `CassQueryParser` produce typed query trees.
- `SchemaDescriptor` describes the admitted compile-time field layout.
- `KeeperWriter` publishes manifests on disk. `SnapshotPublisher` swaps the
  in-process view of committed segments and visible updates.

## Search before and after commit

Run this example in a Rust 2024 binary with the following dependencies in
`Cargo.toml`. The two frankensearch crates use their default features.

```toml
[dependencies]
asupersync = { version = "=0.6.2", default-features = false, features = ["proc-macros"] }
frankensearch-core = "=0.5.0"
frankensearch-quill = "=0.5.0"
```

Save this as `src/main.rs` and run `cargo run`. The app creates an in-memory
index. A visible append makes the guide searchable immediately. The second
query checks that it remains searchable after commit.

```rust
use asupersync::{Cx, runtime::RuntimeBuilder};
use frankensearch_core::IndexableDocument;
use frankensearch_quill::{QuillConfig, QuillIndex};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let runtime = RuntimeBuilder::current_thread().build()?;
    runtime.block_on(async {
        let cx = Cx::current().ok_or("missing runtime context")?;
        let index = QuillIndex::in_memory(QuillConfig::default())?;
        let doc = IndexableDocument::new("guide", "Rust ownership and borrowing");
        index.index_documents_visible(&cx, &[doc]).await?;

        let visible = index.search_doc_ids(&cx, "ownership", 1)?;
        let hit = visible.first().ok_or("expected a visible match")?;
        assert_eq!(hit.document_id, "guide");
        index.commit(&cx).await?;

        let committed = index.search_doc_ids(&cx, "ownership", 1)?;
        let hit = committed.first().ok_or("expected a committed match")?;
        assert_eq!(hit.document_id, "guide");
        println!("{} {}", hit.document_id, hit.score);
        Ok(())
    })
}
```

For persistent storage, await `QuillIndex::create` or `QuillIndex::open`
with the context, directory and configuration. Use `create` to initialize
a directory or reuse a compatible index. Use `open` to require an existing
index. A fresh reader sees committed documents after manifest publication.

## Search while updating

Use `index_documents_visible` for new, unique document IDs. Its schema-aware
equivalent is `index_schema_documents_visible`. Quill checks the delta byte
and age thresholds at batch boundaries. Reaching a threshold can trigger a
seal. Call `commit` to persist pending work when the writer is idle or before
switching to staged ingestion or caller-managed Delta publication. If a
budget-triggered seal fails, retry `commit` without replaying the batch.

### Additional update APIs in the source tree

The following `QuillIndex` methods were added after the 0.5.0 release.

To publish during idle periods, call `index.commit_if_visibility_due(&cx).await?`
on your application's timer. Quill checks the monotonic age of pending work
under the writer lock and returns `true` after a due commit. With no timer
or incoming writes, work can remain pending indefinitely. Use `commit` for
an immediate barrier and resolve interrupted writes explicitly before
resuming timer calls. A separate reader must refresh or reopen.

Use `upsert_documents_visible` or `upsert_schema_documents_visible` to
insert or replace documents in the writer's search view. A successful
batch becomes visible atomically. New queries see every replacement, while
sessions returned by `pin_search` retain their previous versions. The last
occurrence of an ID within the batch wins.

Use `delete_documents_visible` to remove a batch of currently visible IDs.
It returns the number of distinct live documents removed. Unknown IDs,
already-deleted IDs and duplicate requests add nothing to that count.
`delete_document_visible` provides the single-document equivalent. Deleted
IDs can be appended or upserted again before commit, with a fresh global ID.

Visible appends, upserts and deletions may share a transaction. `commit`
persists new versions and tombstones in one manifest publication on disk.
Validation errors or cancellation during private batch analysis leave the
prior view and document ID allocation intact.

## Features

| Feature | Purpose |
|---|---|
| `durability` | Repair/protection sidecars for Quill artifacts. |
| `tantivy-oracle` | Differential tests against the pinned Tantivy oracle. |
| `bench-internals` | Helpers for measuring alternatives in the same benchmark binary. |
| `conformance-internals` | Fault injection for conformance tests. |
| `pruning-conformance` | Pruning traces for conformance tests. |
| `profile-internals` | Per-query diagnostics for profiling. |

Default features are empty.

## Dependency graph position

```text
frankensearch-core     frankensearch-index
          \                 /
           \               /
            frankensearch-quill
               /         \
  frankensearch-fusion   frankensearch
```

`frankensearch-durability` and `frankensearch-lexical` are optional
dependencies for the `durability` and `tantivy-oracle` features respectively.

## License

[MIT License with OpenAI/Anthropic Rider](../../LICENSE)
