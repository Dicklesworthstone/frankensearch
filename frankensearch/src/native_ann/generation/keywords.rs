//! Keyword winner validation shared by fully admitted and source-only authorities.
use std::collections::BTreeSet;

use frankensearch_core::with_cancellation;

use super::{checkpoint, refused};
use crate::{Cx, LexicalRead, ScoreSource, ScoredResult, SearchResult};

pub(super) async fn search(
    cx: &Cx,
    lexical: &dyn LexicalRead,
    text: &str,
    k: usize,
    is_live: impl Fn(&str) -> SearchResult<bool>,
) -> SearchResult<Vec<ScoredResult>> {
    checkpoint(cx, "native_ann.generation.lexical_search")?;
    if k == 0 {
        return Ok(Vec::new());
    }
    let response = with_cancellation(cx, "native_ann.generation.lexical_response", async {
        crate::native_ann::hybrid::immutable_candidates(cx, lexical, text, k).await
    })
    .await;
    checkpoint(cx, "native_ann.generation.lexical_response")?;
    let batch = response?;
    if batch.results().len() > k {
        return Err(refused("lexical-search", "overfull-response"));
    }
    let mut seen = BTreeSet::new();
    for hit in batch.results() {
        checkpoint(cx, "native_ann.generation.lexical_candidate")?;
        validate_hit(hit, &is_live)?;
        if !seen.insert(hit.doc_id.as_str()) {
            return Err(refused("lexical-search", "duplicate-document"));
        }
    }
    drop(seen);
    let (mut results, context) = batch.into_parts();
    let identities: Vec<_> = results
        .iter()
        .map(|hit| (hit.doc_id.clone(), hit.score.to_bits()))
        .collect();
    let hydrated = with_cancellation(cx, "native_ann.generation.lexical_hydrated", async {
        lexical
            .hydrate_candidates(cx, context.as_ref(), &mut results)
            .await
    })
    .await;
    checkpoint(cx, "native_ann.generation.lexical_hydrated")?;
    hydrated?;
    for (hit, (id, score)) in results.iter_mut().zip(identities) {
        checkpoint(cx, "native_ann.generation.lexical_result")?;
        if hit.doc_id != id || hit.score.to_bits() != score {
            return Err(refused("lexical-search", "hydration-changed-winner"));
        }
        validate_hit(hit, &is_live)?;
        // A lexical document coordinate is not a physical vector address.
        hit.index = None;
    }
    checkpoint(cx, "native_ann.generation.lexical_complete")?;
    Ok(results)
}

fn validate_hit(
    hit: &ScoredResult,
    is_live: &impl Fn(&str) -> SearchResult<bool>,
) -> SearchResult<()> {
    if !hit.score.is_finite()
        || hit.lexical_score.map(f32::to_bits) != Some(hit.score.to_bits())
        || hit.source != ScoreSource::Lexical
        || hit.fast_score.is_some()
        || hit.quality_score.is_some()
        || hit.rerank_score.is_some()
    {
        return Err(refused("lexical-search", "invalid-score-provenance"));
    }
    if !is_live(&hit.doc_id)? {
        return Err(refused("lexical-search", "nonlive-document"));
    }
    Ok(())
}
