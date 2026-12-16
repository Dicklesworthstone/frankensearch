# frankensearch-embed

Embedder implementations for the frankensearch hybrid search library.

## Overview

For two-tier semantic search, use Model2Vec for the fast tier and FastEmbed
for the optional quality tier. The default hash embedder provides a
deterministic control for testing without model files.

Use `EmbedderStack::auto_detect_semantic_with(Some(model_root))` to require
semantic search. Pass the parent directory containing the installed models.
The call rejects a hash-only stack. Check `stack.quality()` if your application
requires both tiers.

## Key Types

- `EmbedderStack` - auto-detected fast+quality embedder pair with optional dimension reduction
- `DimReduceEmbedder` - wrapper that truncates embeddings to a target dimensionality
- `TwoTierAvailability` - diagnostic report of which model tiers are available
- `HashEmbedder` - FNV-1a hash-based embedder (`hash` feature)
- `Model2VecEmbedder` - potion-128M static model embedder (`model2vec` feature)
- `FastEmbedEmbedder` - MiniLM-L6-v2 ONNX embedder (`fastembed` feature)
- `CachedEmbedder` - transparent embedding cache wrapper with hit/miss stats
- `BatchCoalescer` - batches concurrent embedding requests for throughput optimization
- `ModelCacheLayout` - manages the on-disk model cache directory structure
- `ModelManifest` / `ModelManifestCatalog` - model metadata, lifecycle, and SHA-256 verification
- `ModelDownloader` - downloads models from Hugging Face with progress tracking (`download` feature)
- `EmbedderRegistry` - registry of known embedder and reranker implementations

## Features

| Feature | Description |
|---------|-------------|
| `hash` (default) | FNV-1a and seeded projection controls |
| `model2vec` | potion-128M static embedder via safetensors + tokenizers |
| `fastembed` | MiniLM-L6-v2 ONNX embedder via fastembed |
| `download` | Model acquisition with explicit download consent |
| `api` | Remote embedding providers |
| `bundled-default-models` | Enables both local loaders and bundles verified model files supplied at build time |

## Run a hash control

This executable example uses the default `hash` feature. In a Rust 2024
binary package, add the dependency to `Cargo.toml`, put the Rust code in
`src/main.rs`, and run `cargo run`.

```toml
[dependencies]
frankensearch-embed = "=0.5.0"
```

```rust
use frankensearch_embed::HashEmbedder;

fn main() {
    let control = HashEmbedder::default_256();
    let vector = control.embed_sync("retry a request");
    assert_eq!(vector.len(), 256);
    assert_eq!(vector, control.embed_sync("retry a request"));
    println!("{} hash dimensions", vector.len());
}
```

## Share a local Model2Vec model

This second executable example needs the registered
`potion-multilingual-128M` model. A full installation of `fsfs` can provision
it with `fsfs download-models potion-multilingual-128m`. Use the dependency
below in a separate Rust 2024 binary package. Run `cargo run -- "$MODEL_DIR"`
with `MODEL_DIR` set to the directory containing the model's
`tokenizer.json` and `model.safetensors`.

```toml
[dependencies]
frankensearch-embed = { version = "=0.5.0", default-features = false, features = ["model2vec"] }
```

```rust
use frankensearch_embed::Model2VecEmbedder;
use std::path::PathBuf;
use std::sync::Arc;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = PathBuf::from(std::env::args_os().nth(1).ok_or("expected model directory")?);
    let first = Model2VecEmbedder::load_shared(&dir)?;
    let second = Model2VecEmbedder::load_shared(&dir)?;
    assert!(Arc::ptr_eq(&first, &second));

    let vector = first.embed_sync("retry a request")?;
    assert!(!vector.is_empty() && vector.iter().all(|value| value.is_finite()));
    println!("{} semantic dimensions", vector.len());
    Ok(())
}
```

`load` constructs a tokenizer and reads the embedding matrix on each call.
`load_shared` checks the registered artifacts before looking up a resident
instance by directory, display name and model identity. A failed check returns
an error even if an earlier instance is still live. The process-local cache
holds a weak reference, so dropping the last `Arc` releases the model.

## Dependency Graph Position

```
frankensearch-core
  ^
  |
frankensearch-embed
  ^
  |-- frankensearch-fusion
  |-- frankensearch-fsfs
  |-- frankensearch (root)
```

## License

MIT License with OpenAI/Anthropic Rider. See the repository's `LICENSE` file.
