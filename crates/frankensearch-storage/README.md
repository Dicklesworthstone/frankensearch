# frankensearch-storage

FrankenSQLite-backed metadata and embedding job storage for frankensearch.

## Overview

This crate owns the persistent storage layer for frankensearch, backed by FrankenSQLite. It manages schema bootstrapping, document metadata persistence, content-hash deduplication, an embedding job queue, search history, bookmarks, index build metadata, and staleness detection. It serves as the bridge between frankensearch's in-memory search pipeline and durable on-disk state.

## Key Types

### Storage and Connection

- `Storage` - main storage handle wrapping a FrankenSQLite connection
- `StorageConfig` - configuration for storage initialization

### Document Management

- `DocumentRecord` - stored document metadata record
- `Storage::upsert_document` - write metadata and report whether the content hash changed or the document is new
- `list_document_ids` / `count_documents` - document enumeration and counting
- `EmbeddingStatus` / `StatusCounts` - per-document embedding state tracking

### Content Hashing and Deduplication

- `ContentHasher` - SHA-256 content hashing for change detection
- `DeduplicationDecision` - whether to re-embed or skip a document
- `lookup_content_hash` / `record_content_hash` - hash lookup and persistence

### Job Queue

- `PersistentJobQueue` - durable embedding job queue with claim/complete/fail lifecycle
- `ClaimedJob` / `EnqueueRequest` - job queue request and claim types
- `ClaimOutcome` - applied, lost-claim, or superseded-attempt result of a guarded operation
- `JobQueueConfig` / `JobQueueMetrics` - queue configuration and telemetry
- `QueueDepth` - current queue depth by status

### Pipeline

- `StorageBackedJobRunner` - orchestrates document ingestion through the embedding pipeline
- `IngestRequest` / `IngestResult` / `IngestAction` - ingestion request/result types
- `PipelineConfig` / `PipelineMetrics` - pipeline configuration and performance metrics
- `EmbeddingVectorSink` / `InMemoryVectorSink` - sinks for produced embedding vectors

Persistent jobs require an identity-aware embedder. The runner calls
`Embedder::embed_bound`, validates the returned vector and complete identity,
and rejects a producer that changes identity during inference. Custom
embedders must provide `Embedder::identity`. A model name and dimension alone
cannot authorize persistence. If the runner observes cancellation before
persistence, it leaves the claim for lease recovery without writing a vector
or recording a job failure.

Every claimed attempt carries a durable epoch and worker ID. The runner checks
that exact owner and binds the catalog's current content hash before each item,
then checks again after inference and immediately before persistence. Reclaiming
a job under the same worker name still invalidates the old attempt. Completion,
terminal failure, and skip update the queue and document embedding status in
one guarded transaction. Retries validate ownership and document revision but
do not mark a terminal catalog status. Stale responses and stale errors cannot
complete, fail, or overwrite a replacement job. Reports expose these local
attempts as `jobs_suppressed`, separately from actual skipped jobs and failures.
The current document hash determines eligibility. A document that changes
from A to B and back to A can still admit an A response even while an obsolete
B job remains queued.

### Custom vector sinks

In the published `0.5.0` crate, `EmbeddingVectorSink::persist` receives the
document ID, embedder ID and identity-bound embedding. The runner checks
ownership before calling the sink. A sink that needs atomic publication must
also guard against changes during the write.

In this checkout, the sink receives a `ClaimedEmbeddingWrite` containing the
response, queue claim and document hash. It must acquire the lock that
serializes its vector writes, call `request.persist_if_current(...)` while
holding that lock, and perform the complete write inside the callback. The
request rechecks the original claim epoch, worker and content hash after the
lock is acquired. A worker delayed behind a newer write therefore returns
`LostClaim` or `Superseded` without touching vectors. The built-in memory sink
and fsfs live vector sink use this ordering. Custom sinks must use the same
serialization for every writer, and still admit the response's complete
producer identity against their own retained index generation.

No database transaction remains open during the callback. The queue and vector
store are separate resources. An input can change after this admission,
and catalog completion can fail after a successful vector write. Guarded
completion preserves the newer queue and catalog but cannot undo written
bytes. Cancellation observed after the synchronous write leaves the claim
unfinished, even if the sink returned success or an ordinary error. Already
written bytes remain. Use the storage crate's transactional embedding
publication APIs when vector payloads and catalog selection must commit together.

### History and Bookmarks

- `record_search` / `list_search_history` - search history recording and retrieval
- `add_bookmark` / `list_bookmarks` / `is_bookmarked` - document bookmarking

### Index Metadata and Staleness

- `IndexMetadata` / `IndexBuildRecord` - index build tracking
- `StalenessCheck` / `StalenessReport` - index freshness detection
- `StorageBackedStaleness` - staleness checking backed by stored metadata

### Schema

- `bootstrap` - creates/migrates the storage schema
- `SCHEMA_VERSION` / `current_version` - schema versioning

## Features

| Feature | Description |
|---------|-------------|
| `fts5` | Enables `Fts5LexicalSearch` adapter using FrankenSQLite FTS5 |

## Usage

This executable example opens an in-memory database, writes a document twice
and reads it back. In an edition 2024 Cargo binary, use this dependency in
`Cargo.toml` and the Rust code in `src/main.rs`. No optional features are
required.

```toml
[dependencies]
frankensearch-storage = "=0.5.0"
```

```rust
use frankensearch_storage::{ContentHasher, DocumentRecord, Storage, StorageConfig};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let storage = Storage::open(StorageConfig::in_memory())?;
    let text = "Search the garden notes";
    let doc = DocumentRecord::new("note", text, ContentHasher::hash(text), text.len(), 1, 1);
    assert!(storage.upsert_document(&doc)?);
    assert!(!storage.upsert_document(&doc)?);
    assert_eq!(storage.get_document("note")?, Some(doc));
    Ok(())
}
```

Run `cargo run` to check the round trip. `Storage::open` initializes the
schema. For a persistent database, set the `db_path` field on `StorageConfig`
before opening it. An unchanged hash returns `false` even when the upsert
updates metadata. The preview accepts up to 400 characters.
Hash the full canonical text even when only a preview fits.

## Dependency Graph Position

```text
frankensearch-core
  ^
  |
frankensearch-storage
  ^
  |-- frankensearch-fsfs
  |-- frankensearch (root, optional, feature: storage)
```

## License

MIT License with the OpenAI/Anthropic Rider. See [LICENSE](../../LICENSE).
