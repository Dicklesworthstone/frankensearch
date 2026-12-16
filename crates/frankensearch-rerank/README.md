# frankensearch-rerank

Cross-encoder reranking for frankensearch with native Rust and FastEmbed backends.

## Overview

Run retrieval first, then send the query and a shortlist of document texts
to a cross-encoder. The model scores each query and document together, so
you can bound inference work by limiting the shortlist. Evaluate the resulting
ranking on your own queries before making it the default.

## Choosing a backend

The standalone crate has no default backend. Its `0.6.0` release offers
these independent features.

| Feature | Loader | Local files |
|---------|--------|-------------|
| `native` | `NativeReranker::load_registered` | Complete registered MS MARCO installation. Native inference uses `model.safetensors` and `tokenizer.json`. |
| `fastembed-reranker` | `FastEmbedReranker::load_from_dir` | `model.onnx`, `tokenizer.json`, `config.json`, `special_tokens_map.json` and `tokenizer_config.json` in one directory. |

The registered installation contains an ONNX graph at `onnx/model.onnx`.
FastEmbed expects the graph at the top level of its own directory.
Both loaders require local files. The native backend runs the transformer
with frankentorch and applies a sigmoid to each logit.

This source checkout also offers `native-runtime` for applications that own
their worker pool. It takes precedence if both native features are enabled.
The example below uses the published `native` feature.

## Score two candidates

This executable example needs the registered MS MARCO MiniLM model. A full
installation of `fsfs` can provision it with
`fsfs download-models ms-marco-minilm-l-6-v2`. Set `MODEL_DIR` to the
installed model directory containing `model.safetensors` and `tokenizer.json`.
The registered loader checks the full manifest and rejects an ambiguous
installation containing an extra `model_f32.safetensors`.

In a Rust 2024 binary package, add these dependencies to `Cargo.toml`, put
the Rust code in `src/main.rs`, and run `cargo run --release -- "$MODEL_DIR"`.

```toml
[dependencies]
frankensearch-core = "=0.5.0"
frankensearch-rerank = { version = "=0.6.0", features = ["native"] }
```

```rust
use frankensearch_core::{RerankDocument, SyncRerank};
use frankensearch_rerank::NativeReranker;
use std::path::PathBuf;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = PathBuf::from(std::env::args_os().nth(1).ok_or("expected model directory")?);
    let model = NativeReranker::load_registered(dir)?;
    let documents = [
        RerankDocument {
            doc_id: "garden.md".into(),
            text: "Water tomato plants in the morning.".into(),
        },
        RerankDocument {
            doc_id: "retry.md".into(),
            text: "Use exponential backoff to retry failed requests.".into(),
        },
    ];

    let mut scores = model.rerank_sync("How do I retry a failed request?", &documents)?;
    assert_eq!(scores.len(), documents.len());
    scores.sort_by(|a, b| b.score.total_cmp(&a.score));
    for hit in scores {
        assert!(hit.score.is_finite());
        assert_eq!(hit.doc_id, documents[hit.original_rank].doc_id);
        println!("{} {:.4}", hit.doc_id, hit.score);
    }
    Ok(())
}
```

The native synchronous API returns scores in input order. Sorting displays
the highest score first while `original_rank` still identifies the input row.

## Rerank search results in place

For asynchronous search, `rerank_step` takes a request context, a reranker,
the query, a mutable candidate slice, a text lookup function and two limits.
`DEFAULT_TOP_K_RERANK` bounds the window to score. `DEFAULT_MIN_CANDIDATES`
sets the minimum number of candidates with text. The pipeline can leave
results unchanged if too few texts are available or inference fails.
`rerank_step_with_combine` also supports combining retrieval and reranker
ranks with `RerankCombine::RrfCombine`.

## Dependency Graph Position

`frankensearch-core` defines the reranking traits and document types.
The `rerank` feature of `frankensearch-fusion` adds pipeline support.
The `frankensearch` facade's `rerank` feature enables both that pipeline
and this crate's `native` backend.

## License

MIT License with OpenAI/Anthropic Rider. See the repository's `LICENSE` file.
