# frankensearch-lexical

Tantivy BM25 full-text search integration for frankensearch.

## Overview

Use `TantivyIndex` for BM25 keyword search over a Tantivy index. It implements
`LexicalRead` and `LexicalWrite` and supports query parsing, highlighted
snippets and a 2× boost for the title field.

The `frankensearch` facade selects Quill with its `lexical` feature. Enable
`lexical-tantivy` for this adapter or `cass-compat` for the external CASS index.
The 0.5.0 release of `frankensearch-lexical` uses `<base>/index/v8/` for
CASS. This source tree uses `<base>/index/v9-unicode/`. Rebuild from the
original sessions when moving to the Unicode tokenizer.

## Default TantivyIndex schema

| Field | Tantivy Options | Source |
|-------|-----------------|--------|
| `id` | `STRING \| STORED` | `IndexableDocument::id` |
| `content` | `frankensearch_default` tokenizer, frequencies, positions, stored | `IndexableDocument::content` |
| `title` | `frankensearch_default` tokenizer, frequencies, positions, stored | `IndexableDocument::title` (empty if `None`) |
| `metadata_json` | `STORED` | JSON string for nonempty `IndexableDocument::metadata` |
| `ord` | `FAST \| STORED` | Dense u64 insertion ordinal for document ID lookup |

## Key Types

- `TantivyIndex` - main lexical search backend implementing `LexicalRead` + `LexicalWrite`
- `LexicalHit` - enriched search result with BM25 score, snippet, and query explanation
- `LexicalDocHit` - raw hit with BM25 score and Tantivy doc address for custom field extraction
- `LexicalIdHit` - lightweight hit with document ID, score and rank
- `QueryExplanation` - classification of parsed queries (Empty, Simple, Phrase, Boolean)
- `SnippetConfig` - configuration for highlighted snippet generation
- `CassTantivyIndex` - CASS-compatible Tantivy index with extended schema and query features

## Re-exported Tantivy Types

The following re-exports are available directly from `frankensearch_lexical`.

- `Index`, `IndexReader`, `IndexWriter`, `Searcher`
- `Schema`, `Field`, `Term`, `DocAddress`
- `Query`, `BooleanQuery`, `TermQuery`, `TopDocs`

## Index a document and highlight a match

Run this example in a Rust 2024 binary with the following dependencies in
`Cargo.toml`. The two frankensearch crates use their default features.

```toml
[dependencies]
asupersync = { version = "=0.6.2", default-features = false, features = ["proc-macros"] }
frankensearch-core = "=0.5.0"
frankensearch-lexical = "=0.5.0"
```

Save this as `src/main.rs` and run `cargo run`. The app provides the runtime
and context. Indexing and committing are asynchronous. Once the commit
refreshes the reader, `search_with_snippets` runs synchronously.

```rust
use asupersync::{Cx, runtime::RuntimeBuilder};
use frankensearch_core::{IndexableDocument, LexicalWrite};
use frankensearch_lexical::{SnippetConfig, TantivyIndex};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let runtime = RuntimeBuilder::current_thread().build()?;
    runtime.block_on(async {
        let cx = Cx::current().ok_or("missing runtime context")?;
        let index = TantivyIndex::in_memory()?;
        let doc = IndexableDocument::new("guide", "Rust ownership and borrowing")
            .with_title("Memory Safety");
        index.index_document(&cx, &doc).await?;
        index.commit(&cx).await?;

        let hits = index.search_with_snippets(&cx, "ownership", 1, &SnippetConfig::default())?;
        let hit = hits.first().ok_or("expected a match")?;
        assert_eq!(hit.doc_id, "guide");
        let snippet = hit.snippet.as_deref().ok_or("expected a snippet")?;
        assert!(snippet.contains("<b>ownership</b>"));
        println!("{snippet}");
        Ok(())
    })
}
```

## License

[MIT License with OpenAI/Anthropic Rider](../../LICENSE)
