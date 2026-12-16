# frankensearch-index

FSVI vector index, SIMD dot product, and top-k search for frankensearch.

## Overview

This crate searches dense vector embeddings in memory or on disk. The exact
top-k scan uses SIMD dot products over the stored vectors. Enable the `ann`
feature for approximate nearest-neighbor search with `HnswIndex`.

## FSVI File Layout

An FSVI file starts with a variable-length header, followed by 16-byte
records, UTF-8 document IDs and padding. The vector data begins at a 64-byte
boundary and stores either `f16` or `f32` elements.

For a published FSVI v2 file, pass the path and expected
`FsviV2IdentityBinding` to `VectorIndex::open_admitted_v2`. It checks the
generation, embedding identity and content digests and returns an owned
`ValidatedFsviBytes` snapshot. For legacy files, `VectorIndex::open_read_only`
takes a shared lock and maps the file for queries. `VectorIndex::open` takes
an exclusive writer lock.

## Key Types

- `VectorIndex` - memory-mapped FSVI index reader with brute-force search
- `VectorIndexWriter` - builder for writing new FSVI files
- `TwoTierIndex` / `TwoTierIndexBuilder` - fast index with an optional quality index
- `VectorMetadata` - parsed header metadata (embedder ID, dimension, quantization, record count)
- `Quantization` - element type enum (F32 or F16)
- `VacuumStats` - statistics from tombstone compaction
- `SearchParams` - parallel scan threshold, chunk size and enable switch
- `ScalarQuantizer` - maps each dimension of an f32 vector to a calibrated u8 value
- `HnswIndex` / `HnswConfig` - HNSW approximate nearest-neighbor index with the `ann` feature
- `MrlConfig` - Matryoshka Representation Learning configuration for progressive dimensionality
- `WalConfig` / `CompactionStats` - write-ahead log settings and compaction statistics
- `WarmUpConfig` / `WarmUpStrategy` - adaptive index warmup with heat map tracking

## SIMD Functions

- `dot_product_f16_f32` - SIMD dot product between f16 and f32 vectors
- `dot_product_f32_f32` - SIMD dot product between two f32 vectors
- `cosine_similarity_f16` - dot product of a unit-length f16 vector and a unit-length f32 query

## Search two vectors in memory

Run this example in a Rust 2024 binary with the following dependency in
`Cargo.toml`. It uses the default features.

```toml
[dependencies]
frankensearch-index = "=0.5.0"
```

Save this as `src/main.rs` and run `cargo run`. The vectors and query have
unit length, so their dot products give cosine similarity.

```rust
use frankensearch_index::InMemoryVectorIndex;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let index = InMemoryVectorIndex::from_vectors(
        vec!["east".into(), "north".into()],
        vec![vec![1.0, 0.0], vec![0.0, 1.0]],
        2,
    )?;
    let hits = index.search_top_k(&[0.0, 1.0], 1, None)?;
    let best = hits.first().ok_or("expected a match")?;
    assert_eq!(best.doc_id.as_str(), "north");
    println!("{} {}", best.doc_id, best.score);
    Ok(())
}
```

`from_vectors` converts the supplied floats to `f16` and leaves the embedding
space unspecified. Use `from_vectors_with_identity` when you know the
embedding space that produced the vectors.

For an existing two-tier directory, `TwoTierIndex::open` takes a `&Path` and
a `frankensearch_core::TwoTierConfig`. It looks for `vector.fast.idx` (or
`vector.idx`) and the optional `vector.quality.idx`.

## License

[MIT License with OpenAI/Anthropic Rider](../../LICENSE)
