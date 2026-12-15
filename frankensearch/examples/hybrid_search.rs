//! Run with `cargo run -p frankensearch --features hybrid --example hybrid_search -- ./demo-index`.
//! Install Potion and the ONNX `MiniLM` model first. Supply a fresh path to
//! build the example corpus or its existing path to check reopening.

use std::error::Error;
use std::path::PathBuf;

use asupersync::{Cx, runtime::RuntimeBuilder};
use frankensearch::{
    EmbedderStack, IndexBuilder, SearchPhase, TwoTierConfig, TwoTierSearcher, open_hybrid,
};

fn main() -> Result<(), Box<dyn Error>> {
    let dir = PathBuf::from(
        std::env::args_os()
            .nth(1)
            .ok_or("provide a demo index path")?,
    );
    let runtime = RuntimeBuilder::current_thread().build()?;
    runtime.block_on(async {
        let cx = Cx::current().ok_or("missing runtime context")?;
        let stack = EmbedderStack::auto_detect_semantic_with(None)?;
        let fast = stack.fast_arc();
        let quality = stack.quality_arc().ok_or("install all-MiniLM-L6-v2")?;
        if !dir.try_exists()? {
            IndexBuilder::new(&dir)
                .with_embedder_stack(stack)
                .add_document("retry", "How to recover from a dropped network connection")
                .add_document("rust", "Rust ownership and borrowing rules")
                .add_document("trees", "Indexing a database with B-trees")
                .build(&cx)
                .await?;
        }

        let config = TwoTierConfig::default();
        let parts = open_hybrid(&cx, &dir, config.clone()).await?;
        let lexical = parts
            .lexical
            .ok_or("demo requires the Quill lexical index")?;
        let searcher = TwoTierSearcher::new(parts.vectors, fast, config)
            .with_lexical(lexical)
            .with_quality_embedder(quality);

        // The keyword occurs in just one document. The paraphrase retains
        // some word overlap so we can observe both arms on the same hit.
        for (query, expected) in [
            ("borrowing", "rust"),
            ("how can I restore a lost network connection", "retry"),
        ] {
            let mut phases = Vec::new();
            searcher
                .search(&cx, query, 3, |_| None, |phase| phases.push(phase))
                .await?;
            let [
                SearchPhase::Initial { results: first, .. },
                SearchPhase::Refined { results: last, .. },
            ] = phases.as_slice()
            else {
                return Err(format!(
                    "{expected}: expected Initial then Refined, received {phases:?}"
                )
                .into());
            };
            let hit = first
                .iter()
                .find(|hit| hit.doc_id == expected)
                .ok_or("missing initial hit")?;
            let bm25 = hit.lexical_score.ok_or("missing lexical contribution")?;
            let fast = hit.fast_score.ok_or("missing fast contribution")?;
            let quality = last
                .iter()
                .find(|hit| hit.doc_id == expected)
                .and_then(|hit| hit.quality_score)
                .ok_or("missing quality contribution")?;
            if !bm25.is_finite() || bm25 <= 0.0 || !fast.is_finite() || !quality.is_finite() {
                return Err(format!("invalid scores for {expected}").into());
            }
            println!("Initial {expected}    BM25={bm25} fast={fast}");
            println!("Refined {expected}    quality={quality}");
        }
        Ok(())
    })
}
