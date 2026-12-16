# frankensearch

Two-tier hybrid search for Rust. Display the first ranking while the quality model refines it.

## Overview

`frankensearch` is the main library crate that re-exports and unifies all workspace sub-crates into a single, ergonomic API. It combines lexical (native Quill or the explicit Tantivy oracle) and semantic (vector cosine similarity) search via Reciprocal Rank Fusion (RRF), with a two-tier progressive embedding model that delivers results in two phases:

1. The **Initial** phase combines the fast model's vector ranking with an optional BM25 ranking.
2. The **Refined** phase uses the quality model to rescore candidates when a matching tier is available. The caller can retain the first page if it receives `RefinementFailed`.

Consumers receive results progressively via `SearchPhase` callbacks, so UIs can display fast results while quality refinement runs in the background.

```text
 Query --+-> Fast Embed (256d) -> Vector Search --+-> RRF Fusion -> Phase 1
         |                                        |
         +-> Quill / Tantivy-oracle BM25 ---------+
                                                        |
                                              Quality Embed (384d)
                                                        |
                                                   Score Blend
                                                        |
                                                  Phase 2 Results
```

## Key Types

- `IndexBuilder` / `IndexBuildStats` - build a search index from documents
- `TwoTierSearcher` - progressive two-phase search orchestrator
- `TwoTierConfig` / `TwoTierMetrics` - search configuration and per-search diagnostics
- `SearchPhase` - progressive result delivery (Initial / Refined / RefinementFailed)
- `EmbedderStack` - fast + optional quality embedder pair with auto-detection
- `TwoTierIndex` / `VectorIndex` - two-tier and low-level vector index types
- `ScoredResult` / `FusedHit` / `VectorHit` - result types with provenance tracking
- `FederatedSearcher` / `FederatedFusion` - multi-index federated search
- `Embedder` / `LexicalRead` + `LexicalWrite` / `Reranker` - core traits for pluggable backends
- `QueryClass` - automatic query classification
- `Canonicalizer` / `DocumentFingerprint` - text normalization and change detection

## Feature Flags

| Feature | Description |
|---------|-------------|
| `hash` (default) | FNV-1a control embedder for tests, without learned semantics |
| `model2vec` | potion-128M static embedder (fast tier) |
| `fastembed` | MiniLM-L6-v2 ONNX embedder (quality tier) |
| `lexical` | Native Quill lexical engine via `quill` |
| `quill` | Native Quill lexical engine and `IndexBuilder` integration |
| `lexical-tantivy` | Explicit Tantivy facade/oracle and comparator lane |
| `cass-compat` | Interoperate with the external CASS tool's Tantivy index |
| `rerank`, `native` | Equivalent native cross-encoder reranking features |
| `fastembed-reranker` | Adds an ONNX reranker alongside native reranking |
| `api` | API embedding adapters |
| `ann` | HNSW approximate nearest-neighbor index |
| `download` | Model auto-download from HuggingFace |
| `storage` | FrankenSQLite document metadata + embedding queue |
| `durability` | RaptorQ self-healing for persistent index artifacts |
| `fts5` | FrankenSQLite FTS5 lexical backend |
| `graph` | Graph-boosted ranking using document relationships |
| `semantic` | `hash` + `model2vec` + `fastembed` |
| `hybrid` | `semantic` + `lexical` |
| `hybrid-native` | `model2vec` + `quill` + `native` |
| `persistent` | `hybrid` + `storage` |
| `durable` | `persistent` + `durability` |
| `full` | `durable` + `rerank` + `ann` + `download` + `graph` + `api` |
| `full-fts5` | `full` + `fts5` |

### Recommended Combinations

- **Development/testing:** `default` (hash only, no downloads)
- **Production semantic:** `semantic` + `download`
- **Persistent hybrid search:** `persistent`
- **Maximum durability:** `durable` or `full`

## Run a standalone hybrid search

Use the [executable example](https://github.com/Dicklesworthstone/frankensearch/blob/55f4e0607f0e3e75c7365ce1c255aba909a0a7f4/frankensearch/examples/hybrid_search.rs)
as `src/main.rs` in a Rust 2024 binary project. Use the project's nightly
toolchain and these normal dependencies in `Cargo.toml`.

```toml
[dependencies]
asupersync = { version = "=0.6.2", default-features = false, features = ["proc-macros"] }
frankensearch = { version = "=0.8.0", features = ["hybrid"] }
```

Install Potion multilingual 128M and the ONNX all-MiniLM-L6-v2 model with
a loader-capable `fsfs`. Set `FRANKENSEARCH_MODEL_DIR` for a custom cache.
With both models installed, run these commands in the application directory.
Use a fresh path for the first run. The second run reopens the same index.

```bash
cargo run -- ./demo-index
cargo run -- ./demo-index
```

The example checks a keyword query and a paraphrase. Look for BM25 and
fast vector scores on both Initial lines and a quality score on each
Refined line. A missing contribution fails the example.

This excerpt illustrates the important step after building the index.
`open_hybrid` returns the vector and lexical readers separately. Attach
both readers and the matching quality embedder to the same searcher.

```rust,ignore
let parts = open_hybrid(&cx, &dir, config.clone()).await?;
let searcher = TwoTierSearcher::new(parts.vectors, fast, config)
    .with_lexical(parts.lexical.ok_or("missing Quill index")?)
    .with_quality_embedder(quality);
```

## Async Runtime

The application owns the [asupersync](https://docs.rs/asupersync) runtime.
Pass its `&Cx` capability context into async indexing and search operations.

## Performance

See the [measurement ledger](https://github.com/Dicklesworthstone/frankensearch/blob/main/docs/PERF_LEDGER.md)
for the workload, hardware and scope of each result. Embedding latency
measures only one stage of a request.

## Dependency Graph Position

This is the top-level library crate that unifies the workspace:

```
frankensearch-core       (always)
frankensearch-embed      (always)
frankensearch-index      (always)
frankensearch-fusion     (always)
frankensearch-lexical    (feature: lexical-tantivy)
frankensearch-quill      (feature: quill or lexical)
frankensearch-rerank     (feature: rerank)
frankensearch-storage    (feature: storage)
frankensearch-durability (feature: durability)
```

## License

See the [MIT license with the OpenAI/Anthropic Rider](https://github.com/Dicklesworthstone/frankensearch/blob/main/LICENSE).
