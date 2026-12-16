# frankensearch-core

The frankensearch crates share these search traits, document and result types,
errors, configuration and telemetry. You can use query classification and text
canonicalization directly without loading a model or opening an index.

## Key Types

### Traits

- `Embedder` - async trait for text-to-vector embedding
- `LexicalRead` / `LexicalWrite` - split async traits for keyword/BM25 search backends
  (`LexicalRead` also carries generation-pinned candidate hydration)
- `Reranker` - async trait for cross-encoder reranking
- `SyncEmbed` / `SyncRerank` - synchronous traits with async adapters `SyncEmbedderAdapter` and `SyncRerankerAdapter`
- `MetricsExporter` - trait for exporting telemetry data
- `HostAdapter` - trait for host environment integration and conformance

### Result and Hit Types

- `ScoredResult` - a search result with document ID, score, source and optional metadata
- `VectorHit` - raw vector similarity hit (doc ID + cosine score)
- `FusedHit` - merged result after RRF fusion with provenance tracking
- `IndexableDocument` - input document with ID, content, title, and metadata

### Configuration and Metrics

- `TwoTierConfig` - configuration for the two-tier progressive search pipeline
- `TwoTierMetrics` - per-search timing and diagnostic metrics
- `SearchPhase` - enum for progressive result delivery (Initial / Refined / RefinementFailed)
- `QueryClass` - query classification (`Empty`, `Identifier`, `ShortKeyword`, `NaturalLanguage`)

### Error Handling

- `SearchError` - unified error type for all frankensearch operations
- `SearchResult<T>` - type alias for `Result<T, SearchError>`

### Infrastructure

- `Canonicalizer` / `DefaultCanonicalizer` - Unicode-aware text normalization
- `DocumentFingerprint` - content-hash fingerprinting for change detection
- `S3FifoCache` - S3-FIFO eviction cache for embeddings
- `RuntimeMetricsCollector` - telemetry collection for embedder, index, and search stages
- `CommitReplayEngine` - append-only commit log with replay for crash recovery
- `RepairOrchestrator` - corruption detection and repair coordination
- `DocumentGraph` - directed document relationship graph for graph-boosted ranking
- `GenerationManifest` - versioned manifest tracking index artifact generations
- `DecisionContext` / `DecisionOutcome` - decision-plane types for pipeline orchestration

## Classify a query and prepare a document

Run this example in a Rust 2024 binary with the following dependency in
`Cargo.toml`. It uses the default features.

```toml
[dependencies]
frankensearch-core = "=0.5.0"
```

Save this as `src/main.rs` and run `cargo run`. The document constructor
starts with an empty string-to-string metadata map.

```rust
use frankensearch_core::{IndexableDocument, QueryClass};

fn main() {
    let class = QueryClass::classify("memory management in Rust");
    assert_eq!(class, QueryClass::NaturalLanguage);

    let doc = IndexableDocument::new("doc-1", "Rust ownership and borrowing")
        .with_title("Rust Memory Model")
        .with_metadata("language", "rust");
    assert_eq!(doc.metadata["language"], "rust");
    println!("{} {class:?}", doc.id);
}
```

## Dependency Graph Position

```text
frankensearch-core  (no internal dependencies -- leaf crate)
  ^
  |-- frankensearch-embed
  |-- frankensearch-index
  |-- frankensearch-lexical
  |-- frankensearch-quill
  |-- frankensearch-quill-gauntlet
  |-- frankensearch-fusion
  |-- frankensearch-rerank
  |-- frankensearch-storage
  |-- frankensearch-durability
  |-- frankensearch-tui
  |-- frankensearch-ops
  |-- frankensearch-fsfs
  |-- frankensearch (root)
```

## License

[MIT License with OpenAI/Anthropic Rider](../../LICENSE)
