//! Optional score provenance captured from the actual native ranking inputs.

use std::collections::BTreeMap;

use frankensearch_core::FusedHit;
use frankensearch_core::explanation::{
    ExplainedSource, ExplanationPhase, HitExplanation, RankMovement,
};
use frankensearch_fusion::blend::BlendExplanation;
use frankensearch_fusion::rrf::FusionExplanation;

use super::{NativeAnnIndex, checkpoint, invalid};
use crate::{Cx, ScoredResult, SearchResult, VectorHit};

/// Read the identity already bound to the immutable owner. Explanation capture
/// must not ask a live provider for a second, potentially changed identity.
pub(super) fn model_id(index: &NativeAnnIndex) -> &str {
    &index
        .owner
        .identity_binding()
        .frozen_identity()
        .identity
        .space
        .logical_model_id
}

pub(super) fn initial(
    cx: &Cx,
    hits: &[FusedHit],
    fusion: &FusionExplanation<'_>,
    embedder: &str,
    hash_control: bool,
    quality_primary: bool,
) -> SearchResult<Vec<HitExplanation>> {
    hits.iter()
        .map(|hit| {
            checkpoint(cx, "native_ann.initial_explanation")?;
            // Hydration validates the public f32 score and all ranking fields
            // before `attach` copies that score into this explanation.
            let mut explanation = fusion.for_hit(hit, 0.0, embedder, hash_control);
            if quality_primary {
                for component in &mut explanation.components {
                    if let ExplainedSource::SemanticFast {
                        embedder,
                        cosine_sim,
                    } = &component.source
                    {
                        component.source = ExplainedSource::SemanticQuality {
                            embedder: embedder.clone(),
                            cosine_sim: *cosine_sim,
                        };
                    }
                }
            }
            Ok(explanation)
        })
        .collect()
}

/// The admitted tier identities and the actual retained Initial result window.
pub(super) struct RefinementExplanation<'a> {
    pub fast_model: &'a str,
    pub quality_model: &'a str,
    pub initial_results: &'a [ScoredResult],
}

impl RefinementExplanation<'_> {
    pub(super) fn capture(
        &self,
        cx: &Cx,
        hits: &[FusedHit],
        fusion: &FusionExplanation<'_>,
        blend: &BlendExplanation,
        fast: &BTreeMap<&str, &VectorHit>,
        quality: &BTreeMap<&str, &VectorHit>,
    ) -> SearchResult<Vec<HitExplanation>> {
        let initial_ranks: BTreeMap<_, _> = self
            .initial_results
            .iter()
            .enumerate()
            .map(|(rank, result)| (result.doc_id.as_str(), rank))
            .collect();
        hits.iter()
            .enumerate()
            .map(|(rank, hit)| {
                checkpoint(cx, "native_ann.refined_explanation")?;
                let mut components: Vec<_> = fusion
                    .refined_components(hit)
                    .into_iter()
                    .flatten()
                    .collect();
                // Classification comes from the admitted fusion lane, never
                // from a guess based on the display name of either model.
                let hash_control = hit.hash_rank.is_some();
                components.extend(blend.components(
                    fast.get(hit.doc_id.as_str()).map(|hit| hit.score),
                    quality.get(hit.doc_id.as_str()).map(|hit| hit.score),
                    |score| vector_source(self.fast_model, score, hash_control, false),
                    |score| vector_source(self.quality_model, score, hash_control, true),
                ));
                Ok(HitExplanation {
                    final_score: 0.0,
                    components,
                    phase: ExplanationPhase::Refined,
                    rank_movement: initial_ranks
                        .get(hit.doc_id.as_str())
                        .map(|&initial_rank| rank_movement(initial_rank, rank)),
                })
            })
            .collect()
    }
}

fn vector_source(
    embedder: &str,
    cosine_sim: f64,
    hash_control: bool,
    quality: bool,
) -> ExplainedSource {
    if hash_control {
        ExplainedSource::HashControl {
            embedder: embedder.to_owned(),
            cosine_sim,
        }
    } else if quality {
        ExplainedSource::SemanticQuality {
            embedder: embedder.to_owned(),
            cosine_sim,
        }
    } else {
        ExplainedSource::SemanticFast {
            embedder: embedder.to_owned(),
            cosine_sim,
        }
    }
}

fn rank_movement(initial_rank: usize, refined_rank: usize) -> RankMovement {
    let initial = i64::try_from(initial_rank).unwrap_or(i64::MAX);
    let refined = i64::try_from(refined_rank).unwrap_or(i64::MAX);
    let delta = refined - initial;
    let delta = i32::try_from(delta).unwrap_or(if delta < 0 { i32::MIN } else { i32::MAX });
    RankMovement {
        initial_rank,
        refined_rank,
        delta,
        reason: match delta.cmp(&0) {
            std::cmp::Ordering::Less => "promoted after quality refinement",
            std::cmp::Ordering::Greater => "demoted after quality refinement",
            std::cmp::Ordering::Equal => "stable after quality refinement",
        }
        .to_owned(),
    }
}

/// Install explanations only after hydration has validated the result fields.
pub(super) fn attach(
    cx: &Cx,
    results: &mut [ScoredResult],
    explanations: Vec<HitExplanation>,
) -> SearchResult<()> {
    if results.len() != explanations.len() {
        return Err(invalid(
            "progressive.explanations",
            "cardinality",
            "validated results must retain the captured ranking's cardinality",
        ));
    }
    for (result, mut explanation) in results.iter_mut().zip(explanations) {
        checkpoint(cx, "native_ann.attach_explanation")?;
        explanation.final_score = f64::from(result.score);
        result.explanation = Some(Box::new(explanation));
    }
    Ok(())
}
