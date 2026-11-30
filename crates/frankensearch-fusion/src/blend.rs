//! Two-tier score blending utilities.
//!
//! Combines fast-tier and quality-tier semantic rankings into a single
//! blended ranking using:
//!
//! ```text
//! blended_score = alpha * quality_score + (1 - alpha) * fast_score
//! ```
//!
//! where `alpha` is `blend_factor` (default behavior target: `0.7`).
//!
//! Missing-source behavior:
//! - document in both sets: blended with `alpha * quality + (1-alpha) * fast`
//! - document only in fast set: uses fast score directly (no quality penalty)
//! - document only in quality set: uses quality score directly (no fast penalty)

use std::cmp::Ordering;
use std::collections::HashMap;

use ahash::{AHashMap, AHashSet};
use frankensearch_core::explanation::{ExplainedSource, ScoreComponent};
use frankensearch_core::{RankChanges, SearchError, SearchResult, VectorHit};
use tracing::{debug, instrument};

const DEFAULT_BLEND_FACTOR: f32 = 0.7;
const NON_FINITE_SCORE_FALLBACK: f32 = 0.0;
const ALIGNED_UNIQUE_BLEND_MIN_HITS: usize = 10_000;

/// Pre-computed normalization bounds for a score set.
///
/// Extracted from `robust_normalize` so normalization can be applied inline
/// during `HashMap` insertion without materializing an intermediate `Vec<f32>`.
/// Inspired by fff.nvim's pattern of never creating temporary collections
/// when the operation can be fused into the consumer loop.
#[derive(Debug, Clone, Copy)]
struct NormBounds {
    min: f32,
    max: f32,
    range: f32,
    saw_finite: bool,
}

impl NormBounds {
    /// Compute normalization bounds from a score iterator (single pass, no allocation).
    fn from_scores<'a>(scores: impl Iterator<Item = &'a f32>) -> Self {
        let mut min = f32::INFINITY;
        let mut max = f32::NEG_INFINITY;
        let mut saw_finite = false;

        for &value in scores {
            if value.is_finite() {
                min = min.min(value);
                max = max.max(value);
                saw_finite = true;
            }
        }

        let range = max - min;
        Self {
            min,
            max,
            range,
            saw_finite,
        }
    }

    /// Apply normalization to a single score (no allocation).
    #[inline]
    fn apply(self, score: f32) -> f32 {
        if !self.saw_finite || !score.is_finite() {
            return NON_FINITE_SCORE_FALLBACK;
        }
        if !self.range.is_finite() {
            // Share the overflow fallback with public normalization while
            // retaining this blend's ordinary rounding and degenerate=1 rule.
            return crate::normalize::normalize_wide_range(score, self.min, self.max);
        }
        if self.range > f32::EPSILON {
            (score - self.min) / self.range
        } else {
            1.0
        }
        .clamp(0.0, 1.0)
    }
}

/// Explain a two-tier blend using the complete pools and factor used for ranking.
///
/// Capture this from the same inputs passed to [`blend_two_tier`]. Bounds are
/// computed from the full input pools, including candidates outside the final
/// displayed page. A missing tier keeps the present tier's normalized score
/// without a weight penalty, just as it does during ranking.
#[derive(Debug, Clone, Copy)]
pub struct BlendExplanation {
    fast: NormBounds,
    quality: NormBounds,
    quality_weight: f32,
}

impl BlendExplanation {
    /// Capture the normalization bounds and sanitized blend factor.
    ///
    /// `quality_scores` must include every score in the quality blend input.
    #[must_use]
    pub fn new<'a>(
        fast_hits: &[VectorHit],
        quality_scores: impl Iterator<Item = &'a f32>,
        blend_factor: f32,
    ) -> Self {
        Self {
            fast: NormBounds::from_scores(fast_hits.iter().map(|hit| &hit.score)),
            quality: NormBounds::from_scores(quality_scores),
            quality_weight: sanitize_blend_factor(blend_factor),
        }
    }

    /// Describe the scores actually selected for one document's blend.
    ///
    /// The caller supplies truthful source identities and the same raw scores
    /// chosen by the blend (the first occurrence of each document per tier).
    /// These components have zero RRF contribution: their weighted normalized
    /// scores explain the intermediate vector score, which is subsequently
    /// fused with lexical evidence. Rounding follows the blend's f32 arithmetic.
    #[must_use]
    pub fn components(
        &self,
        fast_score: Option<f32>,
        quality_score: Option<f32>,
        fast_source: impl FnOnce(f64) -> ExplainedSource,
        quality_source: impl FnOnce(f64) -> ExplainedSource,
    ) -> impl Iterator<Item = ScoreComponent> {
        let both = fast_score.is_some() && quality_score.is_some();
        let fast_weight = if both { 1.0 - self.quality_weight } else { 1.0 };
        let quality_weight = if both { self.quality_weight } else { 1.0 };
        let fast = fast_score.map(|score| ScoreComponent {
            source: fast_source(f64::from(score)),
            raw_score: f64::from(score),
            normalized_score: f64::from(self.fast.apply(score)),
            rrf_contribution: 0.0,
            weight: f64::from(fast_weight),
        });
        let quality = quality_score.map(|score| ScoreComponent {
            source: quality_source(f64::from(score)),
            raw_score: f64::from(score),
            normalized_score: f64::from(self.quality.apply(score)),
            rrf_contribution: 0.0,
            weight: f64::from(quality_weight),
        });
        fast.into_iter().chain(quality)
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct ScorePair {
    fast: Option<f32>,
    quality: Option<f32>,
    index: u32,
}

/// Add available quality scores for retained fast candidates outside the
/// independently retrieved quality window.
///
/// Falling below quality top-k does not mean a document lacks a quality
/// vector. Treating that cutoff as missing evidence gives it the unpenalized
/// fast-only score and can let it beat the quality winner. Score only the
/// missing candidates, preserve retrieved scores, and retain genuine `None`
/// coverage as absent. The candidate union and the blend policy stay unchanged.
///
/// Supplemental entries use the no-index sentinel: these are exact score
/// observations, not quality retrieval rows. Callers must retain any retrieval
/// coverage receipt before supplementation and restore fast row ordinals after
/// blending by canonical document identity.
///
/// # Errors
/// Propagates scoring failures and refuses a scorer that returns a different
/// number of observations than the requested candidate batch.
pub(crate) fn complete_quality_evidence(
    fast_hits: &[VectorHit],
    quality_hits: &mut Vec<VectorHit>,
    score_missing: impl FnOnce(&[VectorHit]) -> SearchResult<Vec<Option<f32>>>,
) -> SearchResult<()> {
    let missing = {
        let mut seen: AHashSet<&str> = quality_hits.iter().map(|hit| hit.doc_id.as_str()).collect();
        fast_hits
            .iter()
            .filter(|hit| seen.insert(hit.doc_id.as_str()))
            .cloned()
            .collect::<Vec<_>>()
    };
    if missing.is_empty() {
        return Ok(());
    }
    let scores = score_missing(&missing)?;
    if scores.len() != missing.len() {
        return Err(SearchError::InvalidConfig {
            field: "quality_candidate_scores".to_owned(),
            value: scores.len().to_string(),
            reason: format!(
                "quality scorer returned {} observations for {} retained candidates",
                scores.len(),
                missing.len()
            ),
        });
    }
    quality_hits.extend(missing.into_iter().zip(scores).filter_map(|(hit, score)| {
        score.map(|score| VectorHit {
            index: u32::MAX,
            score,
            doc_id: hit.doc_id,
        })
    }));
    Ok(())
}

/// IDs already selected by one tier whose evidence the other tier still lacks.
/// Completing these observations must not expand the retrieved candidate union.
pub(crate) fn missing_candidate_ids<'a>(
    observed: &[VectorHit],
    candidates: &'a [VectorHit],
) -> Vec<&'a str> {
    let mut seen: AHashSet<&str> = observed.iter().map(|hit| hit.doc_id.as_str()).collect();
    candidates
        .iter()
        .filter_map(|hit| {
            let id = hit.doc_id.as_str();
            seen.insert(id).then_some(id)
        })
        .collect()
}

/// Blend fast-tier and quality-tier vector hits into a single ranking.
///
/// Both input score lists are min-max normalized independently before blending.
///
/// # Arguments
///
/// - `fast_results`: semantic hits from the fast embedder
/// - `quality_results`: semantic hits from the quality embedder
/// - `blend_factor`: `0.0` = fast-only, `1.0` = quality-only
///
/// Non-finite `blend_factor` values fall back to `0.7`.
#[must_use]
#[instrument(
    name = "frankensearch::blend",
    skip(fast_results, quality_results),
    fields(
        fast_count = fast_results.len(),
        quality_count = quality_results.len(),
        blend_factor,
    )
)]
pub fn blend_two_tier(
    fast_results: &[VectorHit],
    quality_results: &[VectorHit],
    blend_factor: f32,
) -> Vec<VectorHit> {
    let alpha = sanitize_blend_factor(blend_factor);
    blend_with(fast_results, quality_results, |_| alpha)
}

/// [`blend_two_tier`] with a `blend_factor` per document.
///
/// For callers whose tiers saw different fractions of a document. The factor
/// applies only where both tiers scored the document; normalization and
/// single-source rules are those of [`blend_two_tier`], and non-finite
/// factors fall back to `0.7`.
#[must_use]
#[instrument(
    name = "frankensearch::blend_weighted",
    skip(fast_results, quality_results, blend_factor),
    fields(
        fast_count = fast_results.len(),
        quality_count = quality_results.len(),
    )
)]
pub fn blend_two_tier_weighted(
    fast_results: &[VectorHit],
    quality_results: &[VectorHit],
    blend_factor: impl Fn(&str) -> f32,
) -> Vec<VectorHit> {
    blend_with(fast_results, quality_results, |doc_id| {
        sanitize_blend_factor(blend_factor(doc_id))
    })
}

fn blend_with(
    fast_results: &[VectorHit],
    quality_results: &[VectorHit],
    alpha: impl Fn(&str) -> f32,
) -> Vec<VectorHit> {
    // Compute normalization bounds in one pass per source (no Vec allocation).
    // Then normalize inline during HashMap insertion — eliminates 2 intermediate
    // Vec<f32> allocations and 4 redundant data passes from the old approach.
    let fast_bounds = NormBounds::from_scores(fast_results.iter().map(|h| &h.score));
    let quality_bounds = NormBounds::from_scores(quality_results.iter().map(|h| &h.score));

    // Capacity: with ~50% overlap, unique docs ≈ max(fast, quality) * 1.3
    let capacity = fast_results.len().max(quality_results.len()) * 13 / 10 + 1;
    let mut merged: AHashMap<&str, ScorePair> = AHashMap::with_capacity(capacity);

    for hit in fast_results {
        let normalized = fast_bounds.apply(hit.score);
        let entry = merged
            .entry(hit.doc_id.as_str())
            .or_insert_with(|| ScorePair {
                index: hit.index,
                ..ScorePair::default()
            });
        // fast_results are sorted best-first. Keep the first (best) score.
        if entry.fast.is_none() {
            entry.fast = Some(normalized);
            // Keep the index associated with the best fast score
            entry.index = hit.index;
        }
    }

    for hit in quality_results {
        let normalized = quality_bounds.apply(hit.score);
        let entry = merged
            .entry(hit.doc_id.as_str())
            .or_insert_with(|| ScorePair {
                index: hit.index,
                ..ScorePair::default()
            });
        // quality_results are sorted best-first. Keep the first (best) score.
        if entry.quality.is_none() {
            entry.quality = Some(normalized);
        }
    }

    let mut blended: Vec<VectorHit> = merged
        .into_iter()
        .map(|(doc_id, pair)| {
            let score = match (pair.fast, pair.quality) {
                (Some(f), Some(q)) => {
                    let alpha = alpha(doc_id);
                    alpha.mul_add(q, (1.0 - alpha) * f)
                }
                (Some(f), None) => f,
                (None, Some(q)) => q,
                (None, None) => 0.0,
            };
            VectorHit {
                index: pair.index,
                score: sanitize_score(score),
                doc_id: doc_id.into(),
            }
        })
        .collect();

    // Unstable sort (pdqsort, no scratch alloc) — the comparator is a strict
    // total order (score `total_cmp`, then a `doc_id` tiebreak), and `blended`
    // comes from an `AHashMap<&str, _>` so every `doc_id` is unique: no two
    // elements compare Equal, so the result is identical to a stable sort. The
    // sibling RRF fuse path already uses `sort_unstable_by`. (~1.3–1.4× on the
    // sort step, `blend_reorder` bench, realistic mostly-distinct blend scores.)
    blended.sort_unstable_by(|left, right| {
        sanitize_score(right.score)
            .total_cmp(&sanitize_score(left.score))
            .then_with(|| left.doc_id.cmp(&right.doc_id))
    });

    debug!(
        target: "frankensearch.blend",
        blended_count = blended.len(),
        "blending complete"
    );

    blended
}

/// Blend the fast and quality tiers **without materializing the quality side**.
///
/// `quality_scores[i]` is the optional quality-tier score for `fast_hits[i]` —
/// i.e. the aligned output of `quality_scores_for_hits`. The quality tier is a
/// *re-scored subset of the fast tier* (it shares every `doc_id`/`index`), so
/// the caller would otherwise build an intermediate `Vec<VectorHit>` cloning one
/// `String` `doc_id` per quality hit purely to hand a `&[VectorHit]` to
/// [`blend_two_tier`] — yet that slice's `doc_ids` are only ever read as `&str`.
///
/// This function borrows each `doc_id` straight from `fast_hits` (one alloc-free
/// `&str` per hit) and is **bit-identical** to
/// `blend_two_tier(fast_hits, &quality_subset, blend_factor)` where
/// `quality_subset` is the `Some`-filtered `VectorHit` projection of `fast_hits`:
/// same normalization bounds (fast over all `fast_hits`, quality over the `Some`
/// scores), same per-doc `ScorePair` (`index`/`fast`/`quality` all sourced from
/// the first occurrence in fast order), and the same total-order sort over a set
/// of unique `doc_ids`. The two-loop→single-pass merge is safe because the `fast`
/// and `quality` slots are each guarded by `is_none()` (first-in-fast-order
/// wins, exactly as the original fast-loop-then-quality-loop did).
#[must_use]
pub fn blend_two_tier_aligned(
    fast_hits: &[VectorHit],
    quality_scores: &[Option<f32>],
    blend_factor: f32,
) -> Vec<VectorHit> {
    let alpha = sanitize_blend_factor(blend_factor);

    // fast bounds over all fast scores; quality bounds over the present (`Some`)
    // quality scores — the exact two sets the materialized path normalized over.
    let fast_bounds = NormBounds::from_scores(fast_hits.iter().map(|h| &h.score));
    let quality_bounds = NormBounds::from_scores(quality_scores.iter().filter_map(Option::as_ref));

    // Quality docs are a subset of fast docs, so the merged set never exceeds
    // `fast_hits.len()` keys (matches the original `max(fast, quality)` cap).
    let capacity = fast_hits.len() * 13 / 10 + 1;
    let mut merged: AHashMap<&str, ScorePair> = AHashMap::with_capacity(capacity);

    for (i, hit) in fast_hits.iter().enumerate() {
        let normalized = fast_bounds.apply(hit.score);
        let entry = merged
            .entry(hit.doc_id.as_str())
            .or_insert_with(|| ScorePair {
                index: hit.index,
                ..ScorePair::default()
            });
        // fast_hits are sorted best-first. Keep the first (best) score + index.
        if entry.fast.is_none() {
            entry.fast = Some(normalized);
            entry.index = hit.index;
        }
        // The quality slot for this same doc (aligned by position). `is_none()`
        // keeps the first-in-fast-order value, matching the original quality
        // loop (which walked the `Some` subset in fast order).
        if let Some(score) = quality_scores.get(i).copied().flatten() {
            if entry.quality.is_none() {
                entry.quality = Some(quality_bounds.apply(score));
            }
        }
    }

    let mut blended: Vec<VectorHit> = merged
        .into_iter()
        .map(|(doc_id, pair)| {
            let score = match (pair.fast, pair.quality) {
                (Some(f), Some(q)) => alpha.mul_add(q, (1.0 - alpha) * f),
                (Some(f), None) => f,
                (None, Some(q)) => q,
                (None, None) => 0.0,
            };
            VectorHit {
                index: pair.index,
                score: sanitize_score(score),
                doc_id: doc_id.into(),
            }
        })
        .collect();

    // Identical strict-total-order sort as `blend_two_tier` (unique doc_ids ⇒
    // unstable == stable).
    blended.sort_unstable_by(|left, right| {
        sanitize_score(right.score)
            .total_cmp(&sanitize_score(left.score))
            .then_with(|| left.doc_id.cmp(&right.doc_id))
    });

    debug!(
        target: "frankensearch.blend",
        blended_count = blended.len(),
        effective_alpha = %alpha,
        "blending complete (aligned)"
    );

    blended
}

/// Blend aligned fast/quality tiers when `fast_hits` is already unique by `doc_id`.
///
/// This is the vector-index hot-path sibling of [`blend_two_tier_aligned`]. It
/// preserves that function's output when `fast_hits` contains no duplicate
/// `doc_id`s, but skips the defensive `AHashMap` merge because there is no
/// second occurrence to collapse. Public callers that need duplicate handling
/// should keep using [`blend_two_tier_aligned`].
#[must_use]
pub fn blend_two_tier_aligned_unique(
    fast_hits: &[VectorHit],
    quality_scores: &[Option<f32>],
    blend_factor: f32,
) -> Vec<VectorHit> {
    let alpha = sanitize_blend_factor(blend_factor);

    let fast_bounds = NormBounds::from_scores(fast_hits.iter().map(|h| &h.score));
    let quality_bounds = NormBounds::from_scores(quality_scores.iter().filter_map(Option::as_ref));

    let mut blended = Vec::with_capacity(fast_hits.len());
    for (i, hit) in fast_hits.iter().enumerate() {
        let fast_score = fast_bounds.apply(hit.score);
        let score = quality_scores
            .get(i)
            .copied()
            .flatten()
            .map_or(fast_score, |quality_score| {
                let quality_score = quality_bounds.apply(quality_score);
                alpha.mul_add(quality_score, (1.0 - alpha) * fast_score)
            });
        blended.push(VectorHit {
            index: hit.index,
            score: sanitize_score(score),
            doc_id: hit.doc_id.clone(),
        });
    }

    blended.sort_unstable_by(|left, right| {
        sanitize_score(right.score)
            .total_cmp(&sanitize_score(left.score))
            .then_with(|| left.doc_id.cmp(&right.doc_id))
    });

    debug!(
        target: "frankensearch.blend",
        blended_count = blended.len(),
        effective_alpha = %alpha,
        "blending complete (aligned unique)"
    );

    blended
}

/// Blend aligned vector-index hits using the measured vector-index specialization.
///
/// `fast_hits` from the vector index are unique by `doc_id`, but the unique
/// specialization only pays off once the defensive map merge dominates. The
/// `blend_aligned` bench keeps the crossover explicit: the unique path wins at
/// 10k and above; smaller queries keep the defensive map path.
#[must_use]
pub(crate) fn blend_two_tier_aligned_vector_index(
    fast_hits: &[VectorHit],
    quality_scores: &[Option<f32>],
    blend_factor: f32,
) -> Vec<VectorHit> {
    if fast_hits.len() >= ALIGNED_UNIQUE_BLEND_MIN_HITS {
        blend_two_tier_aligned_unique(fast_hits, quality_scores, blend_factor)
    } else {
        blend_two_tier_aligned(fast_hits, quality_scores, blend_factor)
    }
}

/// Compute promoted/demoted/stable rank-change counts between two rankings.
///
/// - `promoted`: rank improved (smaller index), or new docs appearing in refined
/// - `demoted`: rank worsened (larger index), or docs dropped from refined
/// - `stable`: rank unchanged
#[must_use]
pub fn compute_rank_changes(initial: &[VectorHit], refined: &[VectorHit]) -> RankChanges {
    let initial_rank = build_borrowed_rank_map(initial);
    let refined_rank = build_borrowed_rank_map(refined);
    compute_rank_changes_with_maps(&initial_rank, &refined_rank)
}

/// Compute rank changes using precomputed rank maps.
///
/// Use this when calling both `compute_rank_changes` and `kendall_tau` on the
/// same inputs — precompute the maps once via [`build_borrowed_rank_map`] and
/// pass them to both functions to avoid redundant `HashMap` construction.
#[must_use]
#[allow(clippy::implicit_hasher)]
pub fn compute_rank_changes_with_maps(
    initial_rank: &HashMap<&str, usize>,
    refined_rank: &HashMap<&str, usize>,
) -> RankChanges {
    let mut promoted = 0;
    let mut demoted = 0;
    let mut stable = 0;

    for (doc_id, old_rank) in initial_rank {
        match refined_rank.get(doc_id) {
            Some(new_rank) => match new_rank.cmp(old_rank) {
                Ordering::Less => promoted += 1,
                Ordering::Greater => demoted += 1,
                Ordering::Equal => stable += 1,
            },
            None => demoted += 1,
        }
    }

    for doc_id in refined_rank.keys() {
        if !initial_rank.contains_key(doc_id) {
            promoted += 1;
        }
    }

    RankChanges {
        promoted,
        demoted,
        stable,
    }
}

/// Compute Kendall's tau using a precomputed refined rank map.
///
/// Use this when calling both `compute_rank_changes` and `kendall_tau` on the
/// same inputs — precompute the refined rank map via [`build_borrowed_rank_map`]
/// and pass it to both functions.
#[must_use]
#[allow(clippy::implicit_hasher)]
pub fn kendall_tau_with_refined_rank(
    initial: &[VectorHit],
    refined_rank: &HashMap<&str, usize>,
) -> Option<f64> {
    let mut seen: AHashSet<&str> = AHashSet::with_capacity(initial.len());
    let mut refined_ranks = Vec::with_capacity(initial.len().min(refined_rank.len()));
    for hit in initial {
        let doc_id = hit.doc_id.as_str();
        if let Some(&rank) = refined_rank.get(doc_id)
            && seen.insert(doc_id)
        {
            refined_ranks.push(rank);
        }
    }

    let n = refined_ranks.len();
    if n < 2 {
        return None;
    }

    let discordant = merge_sort_inversions(&mut refined_ranks);

    let n_u64 = u64::try_from(n).ok()?;
    let total_pairs = n_u64.checked_mul(n_u64 - 1)? / 2;
    if total_pairs == 0 {
        return None;
    }

    let concordant = total_pairs.saturating_sub(discordant);

    #[allow(clippy::cast_precision_loss)]
    let numerator = concordant as f64 - discordant as f64;
    #[allow(clippy::cast_precision_loss)]
    let denominator = total_pairs as f64;
    Some(numerator / denominator)
}

/// Compute Kendall's tau rank correlation between two rankings.
///
/// Uses merge-sort-based inversion counting for O(n log n) performance
/// instead of the naive O(n^2) pairwise comparison.
///
/// Returns `None` when fewer than two common documents exist.
#[must_use]
pub fn kendall_tau(initial: &[VectorHit], refined: &[VectorHit]) -> Option<f64> {
    let refined_rank = build_borrowed_rank_map(refined);
    kendall_tau_with_refined_rank(initial, &refined_rank)
}

/// Count inversions in a slice using merge sort. O(n log n).
///
/// An inversion is a pair `(i, j)` where `i < j` but `arr[i] > arr[j]`.
/// The slice is sorted in place as a side effect.
fn merge_sort_inversions(arr: &mut [usize]) -> u64 {
    if arr.len() <= 1 {
        return 0;
    }
    let mut scratch = vec![0_usize; arr.len()];
    merge_sort_inversions_with_scratch(arr, &mut scratch)
}

fn merge_sort_inversions_with_scratch(arr: &mut [usize], scratch: &mut [usize]) -> u64 {
    let n = arr.len();
    if n <= 1 {
        return 0;
    }
    let mid = n / 2;
    let (left, right) = arr.split_at_mut(mid);
    let (scratch_left, scratch_right) = scratch.split_at_mut(mid);

    let mut count = merge_sort_inversions_with_scratch(left, scratch_left);
    count = count.saturating_add(merge_sort_inversions_with_scratch(right, scratch_right));

    let (mut i, mut j, mut out) = (0_usize, 0_usize, 0_usize);
    while i < left.len() && j < right.len() {
        if left[i] <= right[j] {
            scratch[out] = left[i];
            i += 1;
        } else {
            scratch[out] = right[j];
            let remaining_left = left.len().saturating_sub(i);
            let remaining_left_u64 = u64::try_from(remaining_left).unwrap_or(u64::MAX);
            count = count.saturating_add(remaining_left_u64);
            j += 1;
        }
        out += 1;
    }

    if i < left.len() {
        let left_remaining = left.len() - i;
        scratch[out..out + left_remaining].copy_from_slice(&left[i..]);
        out += left_remaining;
    }
    if j < right.len() {
        scratch[out..n].copy_from_slice(&right[j..]);
    }

    arr.copy_from_slice(&scratch[..n]);
    count
}

const fn sanitize_blend_factor(blend_factor: f32) -> f32 {
    if blend_factor.is_finite() {
        blend_factor.clamp(0.0, 1.0)
    } else {
        DEFAULT_BLEND_FACTOR
    }
}

const fn sanitize_score(score: f32) -> f32 {
    if score.is_finite() {
        score
    } else {
        NON_FINITE_SCORE_FALLBACK
    }
}

/// Build a rank map from `doc_id` to position for a list of vector hits.
///
/// First occurrence of each `doc_id` determines its rank.
#[must_use]
pub fn build_borrowed_rank_map(hits: &[VectorHit]) -> HashMap<&str, usize> {
    let mut ranks = HashMap::with_capacity(hits.len());
    for (rank, hit) in hits.iter().enumerate() {
        ranks.entry(hit.doc_id.as_str()).or_insert(rank);
    }
    ranks
}

#[cfg(test)]
mod tests {
    use super::{
        blend_two_tier, blend_two_tier_aligned, blend_two_tier_aligned_unique,
        blend_two_tier_aligned_vector_index, blend_two_tier_weighted, compute_rank_changes,
        kendall_tau,
    };
    use frankensearch_core::VectorHit;

    const EPSILON: f32 = 1e-6;

    fn hit(doc_id: &str, score: f32, index: u32) -> VectorHit {
        VectorHit {
            index,
            score,
            doc_id: doc_id.into(),
        }
    }

    fn score_for(doc_id: &str, hits: &[VectorHit]) -> f32 {
        hits.iter()
            .find(|hit| hit.doc_id == doc_id)
            .map(|hit| hit.score)
            .expect("missing doc")
    }

    /// `blend_two_tier_aligned(fast, scores)` must be byte-for-byte identical to
    /// `blend_two_tier(fast, &quality_subset)` where `quality_subset` is the
    /// `Some`-filtered `VectorHit` projection of `fast` — the materialized path
    /// the sync searcher used before. Covers the cases that drive the proof:
    /// docs with/without quality scores, distinct fast vs quality rankings, and
    /// a duplicate `doc_id` (where the two-loop→single-pass merge could diverge).
    #[test]
    fn aligned_blend_is_bit_identical_to_materialized() {
        let fast = vec![
            hit("a", 0.90, 0),
            hit("b", 0.70, 1),
            hit("c", 0.50, 2),
            hit("d", 0.30, 3),
            hit("a", 0.20, 9), // duplicate doc_id, worse fast score (later)
            hit("e", 0.10, 4),
        ];
        // Aligned to `fast` by position; `None` = no quality vector for that hit.
        let scores = vec![
            Some(0.10f32),
            None,
            Some(0.95),
            Some(0.40),
            Some(0.99), // quality for the duplicate "a" — must be ignored (first wins)
            None,
        ];

        for &alpha in &[0.0f32, 0.3, 0.7, 1.0, f32::NAN] {
            let subset: Vec<VectorHit> = fast
                .iter()
                .zip(scores.iter())
                .filter_map(|(f, s)| {
                    s.map(|v| VectorHit {
                        index: f.index,
                        doc_id: f.doc_id.clone(),
                        score: v,
                    })
                })
                .collect();
            let materialized = blend_two_tier(&fast, &subset, alpha);
            let aligned = blend_two_tier_aligned(&fast, &scores, alpha);

            assert_eq!(
                materialized.len(),
                aligned.len(),
                "length mismatch at alpha={alpha}"
            );
            for (m, a) in materialized.iter().zip(aligned.iter()) {
                assert_eq!(m.doc_id, a.doc_id, "doc_id order mismatch at alpha={alpha}");
                assert_eq!(m.index, a.index, "index mismatch at alpha={alpha}");
                assert_eq!(
                    m.score.to_bits(),
                    a.score.to_bits(),
                    "score bits mismatch at alpha={alpha} for {}",
                    m.doc_id
                );
            }
        }
    }

    #[test]
    fn aligned_blend_handles_empty_and_all_none() {
        // No quality scores at all → fast-only, identical to the materialized
        // empty-quality path.
        let fast = vec![hit("a", 0.9, 0), hit("b", 0.1, 1)];
        let none_scores = vec![None, None];
        let materialized = blend_two_tier(&fast, &[], 0.7);
        let aligned = blend_two_tier_aligned(&fast, &none_scores, 0.7);
        assert_eq!(materialized.len(), aligned.len());
        for (m, a) in materialized.iter().zip(aligned.iter()) {
            assert_eq!(m.doc_id, a.doc_id);
            assert_eq!(m.score.to_bits(), a.score.to_bits());
        }
        // Fully empty inputs.
        assert!(blend_two_tier_aligned(&[], &[], 0.7).is_empty());
    }

    #[test]
    fn aligned_unique_matches_aligned_for_unique_fast_hits() {
        let fast = vec![
            hit("a", 0.90, 0),
            hit("b", 0.70, 1),
            hit("c", 0.50, 2),
            hit("d", 0.30, 3),
            hit("e", 0.10, 4),
        ];
        let scores = vec![Some(0.10f32), None, Some(0.95), Some(0.40), None];

        for &alpha in &[0.0f32, 0.3, 0.7, 1.0, f32::NAN] {
            let aligned = blend_two_tier_aligned(&fast, &scores, alpha);
            let unique = blend_two_tier_aligned_unique(&fast, &scores, alpha);

            assert_eq!(
                aligned.len(),
                unique.len(),
                "length mismatch at alpha={alpha}"
            );
            for (aligned_hit, unique_hit) in aligned.iter().zip(unique.iter()) {
                assert_eq!(
                    aligned_hit.doc_id, unique_hit.doc_id,
                    "doc_id order mismatch at alpha={alpha}"
                );
                assert_eq!(
                    aligned_hit.index, unique_hit.index,
                    "index mismatch at alpha={alpha}"
                );
                assert_eq!(
                    aligned_hit.score.to_bits(),
                    unique_hit.score.to_bits(),
                    "score bits mismatch at alpha={alpha} for {}",
                    aligned_hit.doc_id
                );
            }
        }
    }

    #[test]
    fn vector_index_blend_keeps_aligned_path_below_threshold() {
        let fast = vec![
            hit("a", 0.90, 0),
            hit("b", 0.70, 1),
            hit("c", 0.50, 2),
            hit("d", 0.30, 3),
            hit("e", 0.10, 4),
        ];
        let scores = vec![Some(0.10f32), None, Some(0.95), Some(0.40), None];

        let aligned = blend_two_tier_aligned(&fast, &scores, 0.7);
        let vector_index = blend_two_tier_aligned_vector_index(&fast, &scores, 0.7);
        assert_eq!(aligned.len(), vector_index.len());
        for (aligned_hit, vector_hit) in aligned.iter().zip(vector_index.iter()) {
            assert_eq!(aligned_hit.doc_id, vector_hit.doc_id);
            assert_eq!(aligned_hit.index, vector_hit.index);
            assert_eq!(aligned_hit.score.to_bits(), vector_hit.score.to_bits());
        }
    }

    #[test]
    fn blend_factor_point_seven_matches_weighted_formula() {
        let fast = vec![hit("a", 1.0, 0), hit("b", 0.0, 1), hit("c", 2.0, 2)];
        let quality = vec![hit("a", 2.0, 0), hit("b", 0.0, 1), hit("c", 1.0, 2)];

        let blended = blend_two_tier(&fast, &quality, 0.7);
        let a_score = score_for("a", &blended);

        // Fast normalized for "a" = 0.5, quality normalized for "a" = 1.0.
        // blended = 0.7*1.0 + 0.3*0.5 = 0.85
        assert!(
            (a_score - 0.85).abs() <= EPSILON,
            "expected 0.85, got {a_score}"
        );
    }

    #[test]
    fn alpha_one_uses_quality_only() {
        let fast = vec![hit("a", 10.0, 0), hit("b", 0.0, 1)];
        let quality = vec![hit("a", 5.0, 0), hit("b", 15.0, 1)];

        let blended = blend_two_tier(&fast, &quality, 1.0);
        assert!((score_for("a", &blended) - 0.0).abs() <= EPSILON);
        assert!((score_for("b", &blended) - 1.0).abs() <= EPSILON);
    }

    #[test]
    fn alpha_zero_uses_fast_only() {
        let fast = vec![hit("a", 10.0, 0), hit("b", 0.0, 1)];
        let quality = vec![hit("a", 5.0, 0), hit("b", 15.0, 1)];

        let blended = blend_two_tier(&fast, &quality, 0.0);
        assert!((score_for("a", &blended) - 1.0).abs() <= EPSILON);
        assert!((score_for("b", &blended) - 0.0).abs() <= EPSILON);
    }

    #[test]
    fn weighted_blend_applies_each_documents_factor() {
        // Normalized fast: a 1.0, b 0.0, c 0.5. Normalized quality: a 0.0,
        // b 1.0, c 0.5. At one shared 0.7, b outranks a.
        let fast = vec![hit("a", 3.0, 0), hit("c", 2.0, 2), hit("b", 1.0, 1)];
        let quality = vec![hit("b", 3.0, 1), hit("c", 2.0, 2), hit("a", 1.0, 0)];
        let uniform = blend_two_tier(&fast, &quality, 0.7);
        assert_eq!(
            uniform
                .iter()
                .map(|hit| hit.doc_id.as_str())
                .collect::<Vec<_>>(),
            ["b", "c", "a"]
        );
        assert_eq!(blend_two_tier_weighted(&fast, &quality, |_| 0.7), uniform);

        // Down-weighting quality for b alone drops it below a; c is untouched.
        let weighted =
            blend_two_tier_weighted(
                &fast,
                &quality,
                |doc_id| {
                    if doc_id == "b" { 0.1 } else { 0.7 }
                },
            );
        assert!((score_for("b", &weighted) - 0.1).abs() <= EPSILON);
        assert!((score_for("a", &weighted) - 0.3).abs() <= EPSILON);
        assert!((score_for("c", &weighted) - score_for("c", &uniform)).abs() <= EPSILON);
        assert_eq!(weighted[0].doc_id, "c");
        assert_eq!(weighted[2].doc_id, "b");
        // Non-finite factors fall back to the default, as in blend_two_tier.
        assert_eq!(
            blend_two_tier_weighted(&fast, &quality, |_| f32::NAN),
            blend_two_tier(&fast, &quality, f32::NAN)
        );
    }

    #[test]
    fn single_source_scores_are_not_penalized() {
        let fast = vec![hit("fast-only", 10.0, 0)];
        let quality = vec![hit("quality-only", 10.0, 1)];
        let blended = blend_two_tier(&fast, &quality, 0.7);

        let fast_only = score_for("fast-only", &blended);
        let quality_only = score_for("quality-only", &blended);

        // Single-source docs use their normalized score directly without penalty.
        // Degenerate single-entry normalization clamps source scores to 1.0.
        assert!((fast_only - 1.0).abs() <= EPSILON);
        assert!((quality_only - 1.0).abs() <= EPSILON);
    }

    #[test]
    fn equal_scores_remain_equal() {
        let fast = vec![hit("same", 1.0, 0), hit("other", 1.0, 1)];
        let quality = vec![hit("same", 2.0, 0), hit("other", 2.0, 1)];
        let blended = blend_two_tier(&fast, &quality, 0.7);

        assert!((score_for("same", &blended) - 1.0).abs() <= EPSILON);
    }

    #[test]
    fn non_finite_scores_are_sanitized() {
        let fast = vec![hit("nan-doc", f32::NAN, 0), hit("ok-doc", 1.0, 1)];
        let blended = blend_two_tier(&fast, &[], 0.3);

        assert!(score_for("nan-doc", &blended).is_finite());
        assert!(score_for("ok-doc", &blended).is_finite());
    }

    #[test]
    fn ordering_prefers_higher_blended_score() {
        let fast = vec![hit("a", 10.0, 0), hit("b", 1.0, 1)];
        let quality = vec![hit("a", 1.0, 0), hit("b", 10.0, 1)];
        let blended = blend_two_tier(&fast, &quality, 0.7);

        assert_eq!(blended[0].doc_id, "b");
        assert_eq!(blended[1].doc_id, "a");
    }

    #[test]
    fn narrow_out_of_unit_scores_preserve_score_order_across_blend_paths() {
        for scores in [[-0.88, -0.89, -0.90], [1.02, 1.01, 1.00]] {
            let fast = vec![
                hit("z-best", scores[0], 0),
                hit("a-middle", scores[1], 1),
                hit("m-worst", scores[2], 2),
            ];
            let no_quality = vec![None; fast.len()];
            let expected = ["z-best", "a-middle", "m-worst"];

            let materialized = blend_two_tier(&fast, &[], 0.7);
            let aligned = blend_two_tier_aligned(&fast, &no_quality, 0.7);
            let unique = blend_two_tier_aligned_unique(&fast, &no_quality, 0.7);

            for (path, hits) in [
                ("materialized", materialized.as_slice()),
                ("aligned", aligned.as_slice()),
                ("aligned-unique", unique.as_slice()),
            ] {
                let actual: Vec<&str> = hits.iter().map(|hit| hit.doc_id.as_str()).collect();
                assert_eq!(actual, expected, "{path} reordered {scores:?}");
                assert!(
                    hits.windows(2).all(|pair| pair[0].score > pair[1].score),
                    "{path} flattened distinct scores {scores:?}: {hits:?}"
                );
            }
        }
    }

    #[test]
    fn finite_extremes_preserve_ranking_across_blend_paths() {
        let fast = [
            hit("fast", f32::MAX, 0),
            hit("middle", 0.0, 1),
            hit("quality", -f32::MAX, 2),
            hit("invalid", f32::NAN, 3),
        ];
        let quality = [
            hit("quality", f32::MAX, 2),
            hit("middle", 0.0, 1),
            hit("fast", -f32::MAX, 0),
            hit("invalid", f32::INFINITY, 3),
        ];
        let aligned = [
            Some(-f32::MAX),
            Some(0.0),
            Some(f32::MAX),
            Some(f32::INFINITY),
        ];
        let expected = [
            hit("quality", 0.75, 2),
            hit("middle", 0.5, 1),
            hit("fast", 0.25, 0),
            hit("invalid", 0.0, 3),
        ];
        for result in [
            blend_two_tier(&fast, &quality, 0.75),
            blend_two_tier_weighted(&fast, &quality, |_| 0.75),
            blend_two_tier_aligned(&fast, &aligned, 0.75),
            blend_two_tier_aligned_unique(&fast, &aligned, 0.75),
            blend_two_tier_aligned_vector_index(&fast, &aligned, 0.75),
        ] {
            assert_eq!(result, expected);
            assert!(result.iter().all(|hit| hit.score.is_finite()));
        }

        for value in [-f32::MAX, f32::MAX] {
            let constant = [hit("a", value, 0), hit("b", value, 1)];
            let result = blend_two_tier(&constant, &[], 0.75);
            assert_eq!(score_for("a", &result).to_bits(), 1.0_f32.to_bits());
            assert_eq!(score_for("b", &result).to_bits(), 1.0_f32.to_bits());
        }
    }

    #[test]
    fn extreme_blend_explanations_reconstruct_the_ranked_scores() {
        use frankensearch_core::explanation::ExplainedSource;

        let fast = [
            hit("fast", f32::MAX, 0),
            hit("middle", 0.0, 1),
            hit("quality", -f32::MAX, 2),
        ];
        let quality = [
            hit("quality", f32::MAX, 2),
            hit("middle", 0.0, 1),
            hit("fast", -f32::MAX, 0),
        ];
        let ranked = blend_two_tier(&fast, &quality, 0.75);
        let explanation =
            super::BlendExplanation::new(&fast, quality.iter().map(|hit| &hit.score), 0.75);
        for (id, fast_raw, quality_raw, fast_normalized, quality_normalized) in [
            ("fast", f32::MAX, -f32::MAX, 1.0, 0.0),
            ("middle", 0.0, 0.0, 0.5, 0.5),
            ("quality", -f32::MAX, f32::MAX, 0.0, 1.0),
        ] {
            let components: Vec<_> = explanation
                .components(
                    Some(fast_raw),
                    Some(quality_raw),
                    |cosine_sim| ExplainedSource::SemanticFast {
                        embedder: "fast".to_owned(),
                        cosine_sim,
                    },
                    |cosine_sim| ExplainedSource::SemanticQuality {
                        embedder: "quality".to_owned(),
                        cosine_sim,
                    },
                )
                .collect();
            assert_eq!(components.len(), 2);
            assert!((components[0].normalized_score - fast_normalized).abs() <= f64::EPSILON);
            assert!((components[1].normalized_score - quality_normalized).abs() <= f64::EPSILON);
            let reconstructed: f64 = components
                .iter()
                .map(|component| component.normalized_score * component.weight)
                .sum();
            assert!(reconstructed.is_finite());
            assert!(
                (reconstructed - f64::from(score_for(id, &ranked))).abs() <= f64::EPSILON,
                "explanation disagrees with the ranked score for {id}"
            );
        }
    }

    #[test]
    fn compute_rank_changes_tracks_promoted_demoted_stable() {
        let initial = vec![hit("a", 1.0, 0), hit("b", 0.9, 1), hit("c", 0.8, 2)];
        let refined = vec![hit("b", 1.0, 1), hit("a", 0.9, 0), hit("d", 0.7, 3)];

        let changes = compute_rank_changes(&initial, &refined);
        assert_eq!(changes.promoted, 2); // b up + d new
        assert_eq!(changes.demoted, 2); // a down + c dropped
        assert_eq!(changes.stable, 0);
    }

    #[test]
    fn kendall_tau_identical_rankings_is_one() {
        let initial = vec![hit("a", 1.0, 0), hit("b", 0.9, 1), hit("c", 0.8, 2)];
        let refined = vec![hit("a", 0.7, 0), hit("b", 0.6, 1), hit("c", 0.5, 2)];
        let tau = kendall_tau(&initial, &refined).expect("tau");
        assert!((tau - 1.0).abs() <= f64::EPSILON);
    }

    #[test]
    fn kendall_tau_reversed_rankings_is_negative_one() {
        let initial = vec![hit("a", 1.0, 0), hit("b", 0.9, 1), hit("c", 0.8, 2)];
        let refined = vec![hit("c", 0.7, 2), hit("b", 0.6, 1), hit("a", 0.5, 0)];
        let tau = kendall_tau(&initial, &refined).expect("tau");
        assert!((tau + 1.0).abs() <= f64::EPSILON);
    }

    #[test]
    fn kendall_tau_none_when_insufficient_overlap() {
        let initial = vec![hit("a", 1.0, 0)];
        let refined = vec![hit("b", 0.9, 1)];
        assert!(kendall_tau(&initial, &refined).is_none());
    }

    #[test]
    fn blend_both_empty_returns_empty() {
        let blended = blend_two_tier(&[], &[], 0.7);
        assert!(blended.is_empty());
    }

    #[test]
    fn blend_fast_only_returns_results() {
        let fast = vec![hit("a", 1.0, 0), hit("b", 0.5, 1)];
        let blended = blend_two_tier(&fast, &[], 0.7);
        assert_eq!(blended.len(), 2);
        assert!(blended.iter().all(|h| h.score.is_finite()));
    }

    #[test]
    fn blend_quality_only_returns_results() {
        let quality = vec![hit("a", 1.0, 0), hit("b", 0.5, 1)];
        let blended = blend_two_tier(&[], &quality, 0.7);
        assert_eq!(blended.len(), 2);
        assert!(blended.iter().all(|h| h.score.is_finite()));
    }

    #[test]
    fn blend_factor_half_weights_equally() {
        let fast = vec![hit("a", 10.0, 0), hit("b", 0.0, 1)];
        let quality = vec![hit("a", 0.0, 0), hit("b", 10.0, 1)];
        let blended = blend_two_tier(&fast, &quality, 0.5);
        let a_score = score_for("a", &blended);
        let b_score = score_for("b", &blended);
        assert!(
            (a_score - b_score).abs() <= EPSILON,
            "symmetric blend should produce equal scores: a={a_score}, b={b_score}"
        );
    }

    #[test]
    fn non_finite_blend_factor_falls_back_to_default() {
        let fast = vec![hit("a", 1.0, 0)];
        let quality = vec![hit("a", 1.0, 0)];
        let blended_nan = blend_two_tier(&fast, &quality, f32::NAN);
        let blended_default = blend_two_tier(&fast, &quality, 0.7);
        assert!(
            (blended_nan[0].score - blended_default[0].score).abs() <= EPSILON,
            "NaN blend_factor should fall back to 0.7"
        );
    }

    #[test]
    fn compute_rank_changes_identical_lists_are_all_stable() {
        let list = vec![hit("a", 1.0, 0), hit("b", 0.9, 1)];
        let changes = compute_rank_changes(&list, &list);
        assert_eq!(changes.stable, 2);
        assert_eq!(changes.promoted, 0);
        assert_eq!(changes.demoted, 0);
    }

    #[test]
    fn compute_rank_changes_empty_lists() {
        let changes = compute_rank_changes(&[], &[]);
        assert_eq!(changes.stable, 0);
        assert_eq!(changes.promoted, 0);
        assert_eq!(changes.demoted, 0);
    }

    #[test]
    fn kendall_tau_partial_overlap() {
        // initial: a(0), b(1), c(2), d(3)
        // refined: c(0), x(1), a(2), d(3)
        // common (initial order): a, c, d
        // refined ranks of common: a→2, c→0, d→3  →  [2, 0, 3]
        // inversions in [2, 0, 3]: (2,0) → 1 inversion
        // total_pairs = 3, concordant = 2, discordant = 1
        // tau = (2 - 1) / 3 = 1/3
        let initial = vec![
            hit("a", 1.0, 0),
            hit("b", 0.9, 1),
            hit("c", 0.8, 2),
            hit("d", 0.7, 3),
        ];
        let refined = vec![
            hit("c", 1.0, 2),
            hit("x", 0.9, 4),
            hit("a", 0.8, 0),
            hit("d", 0.7, 3),
        ];
        let tau = kendall_tau(&initial, &refined).expect("tau for partial overlap");
        assert!((tau - 1.0 / 3.0).abs() < 1e-10, "expected 1/3, got {tau}");
    }

    #[test]
    fn kendall_tau_two_elements() {
        let initial = vec![hit("a", 1.0, 0), hit("b", 0.5, 1)];
        let refined = vec![hit("b", 1.0, 1), hit("a", 0.5, 0)];
        let tau = kendall_tau(&initial, &refined).expect("tau for 2 elements");
        assert!(
            (tau + 1.0).abs() <= f64::EPSILON,
            "swapped pair should give tau=-1.0, got {tau}"
        );
    }

    #[test]
    fn kendall_tau_medium_sorted() {
        // Already sorted: 100 docs in same order → tau = 1.0
        let n = 100;
        let initial: Vec<VectorHit> = (0..n)
            .map(|i| hit(&format!("doc-{i:04}"), 1.0, 0))
            .collect();
        let refined: Vec<VectorHit> = (0..n)
            .map(|i| hit(&format!("doc-{i:04}"), 0.5, 0))
            .collect();
        let tau = kendall_tau(&initial, &refined).expect("tau for 100 identical order");
        assert!(
            (tau - 1.0).abs() <= f64::EPSILON,
            "same ordering should give tau=1.0, got {tau}"
        );
    }

    #[test]
    fn kendall_tau_medium_reversed() {
        // Fully reversed: 100 docs → tau = -1.0
        let n = 100;
        let initial: Vec<VectorHit> = (0..n)
            .map(|i| hit(&format!("doc-{i:04}"), 1.0, 0))
            .collect();
        let refined: Vec<VectorHit> = (0..n)
            .rev()
            .map(|i| hit(&format!("doc-{i:04}"), 0.5, 0))
            .collect();
        let tau = kendall_tau(&initial, &refined).expect("tau for 100 reversed");
        assert!(
            (tau + 1.0).abs() <= f64::EPSILON,
            "reverse ordering should give tau=-1.0, got {tau}"
        );
    }

    fn shuffle_deterministic(values: &mut [usize], seed: u64) {
        let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        for i in (1..values.len()).rev() {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;

            let modulus = u64::try_from(i + 1).expect("modulus fits into u64");
            let j_u64 = state % modulus;
            let j = usize::try_from(j_u64).expect("index fits into usize");
            values.swap(i, j);
        }
    }

    fn naive_tau_from_refined_ranks(ranks: &[usize]) -> f64 {
        let n = ranks.len();
        let mut discordant = 0_u64;
        for i in 0..n {
            for j in (i + 1)..n {
                if ranks[i] > ranks[j] {
                    discordant += 1;
                }
            }
        }

        let n_u64 = u64::try_from(n).expect("length fits into u64");
        let total_pairs = n_u64.saturating_mul(n_u64.saturating_sub(1)) / 2;
        let concordant = total_pairs.saturating_sub(discordant);

        let concordant_f64 = f64::from(u32::try_from(concordant).expect("fits into u32"));
        let discordant_f64 = f64::from(u32::try_from(discordant).expect("fits into u32"));
        let total_pairs_f64 = f64::from(u32::try_from(total_pairs).expect("fits into u32"));
        (concordant_f64 - discordant_f64) / total_pairs_f64
    }

    #[test]
    fn kendall_tau_matches_naive_for_deterministic_permutations() {
        let sizes = [2_usize, 3, 5, 8, 16, 32];

        for &n in &sizes {
            let initial: Vec<VectorHit> = (0..n)
                .map(|i| hit(&format!("doc-{i:04}"), 1.0, 0))
                .collect();

            for seed in 0_u64..12 {
                let mut order: Vec<usize> = (0..n).collect();
                let n_u64 = u64::try_from(n).expect("size fits into u64");
                shuffle_deterministic(&mut order, seed.wrapping_add(n_u64));

                let refined: Vec<VectorHit> = order
                    .iter()
                    .map(|&idx| hit(&format!("doc-{idx:04}"), 0.5, 0))
                    .collect();

                let mut refined_rank_by_initial_index = vec![0_usize; n];
                for (rank, &idx) in order.iter().enumerate() {
                    refined_rank_by_initial_index[idx] = rank;
                }

                let expected = naive_tau_from_refined_ranks(&refined_rank_by_initial_index);
                let actual =
                    kendall_tau(&initial, &refined).expect("tau for deterministic permutation");

                assert!(
                    (actual - expected).abs() < 1e-12,
                    "n={n}, seed={seed}, expected={expected}, actual={actual}"
                );
            }
        }
    }

    #[test]
    fn merge_sort_inversions_counts_correctly() {
        use super::merge_sort_inversions;

        // [2, 0, 3] → 1 inversion: (2, 0)
        let mut arr = vec![2, 0, 3];
        assert_eq!(merge_sort_inversions(&mut arr), 1);
        assert_eq!(arr, [0, 2, 3]); // sorted as side effect

        // [3, 2, 1, 0] → 6 inversions (fully reversed, n=4)
        let mut arr = vec![3, 2, 1, 0];
        assert_eq!(merge_sort_inversions(&mut arr), 6);

        // [0, 1, 2, 3] → 0 inversions (already sorted)
        let mut arr = vec![0, 1, 2, 3];
        assert_eq!(merge_sort_inversions(&mut arr), 0);

        // empty and single
        assert_eq!(merge_sort_inversions(&mut []), 0);
        assert_eq!(merge_sort_inversions(&mut [42]), 0);
    }

    #[test]
    #[ignore = "perf-only stress harness for optimization baseline/profile runs"]
    fn kendall_tau_stress_reverse_large() {
        let n: usize = 4_096;
        let iterations: usize = 24;
        let initial: Vec<VectorHit> = (0..n)
            .map(|i| hit(&format!("doc-{i:05}"), 1.0, 0))
            .collect();
        let refined: Vec<VectorHit> = (0..n)
            .rev()
            .map(|i| hit(&format!("doc-{i:05}"), 1.0, 0))
            .collect();

        for _ in 0..iterations {
            let tau = kendall_tau(&initial, &refined).expect("tau should exist for large overlap");
            assert!(
                (tau + 1.0).abs() <= f64::EPSILON,
                "reverse ordering should produce tau=-1.0, got {tau}"
            );
        }
    }

    // ---- Tests for rank-map caching APIs (bd-1wgy) ----

    use super::{
        build_borrowed_rank_map, compute_rank_changes_with_maps, kendall_tau_with_refined_rank,
    };

    #[test]
    fn build_borrowed_rank_map_basic() {
        let hits = vec![hit("a", 1.0, 0), hit("b", 0.9, 1), hit("c", 0.8, 2)];
        let map = build_borrowed_rank_map(&hits);
        assert_eq!(map.len(), 3);
        assert_eq!(map["a"], 0);
        assert_eq!(map["b"], 1);
        assert_eq!(map["c"], 2);
    }

    #[test]
    fn build_borrowed_rank_map_empty() {
        let map = build_borrowed_rank_map(&[]);
        assert!(map.is_empty());
    }

    #[test]
    fn build_borrowed_rank_map_single() {
        let hits = vec![hit("only", 1.0, 0)];
        let map = build_borrowed_rank_map(&hits);
        assert_eq!(map.len(), 1);
        assert_eq!(map["only"], 0);
    }

    #[test]
    fn build_borrowed_rank_map_first_occurrence_wins() {
        // Duplicate doc_id: first occurrence should determine rank.
        let hits = vec![hit("dup", 1.0, 0), hit("other", 0.9, 1), hit("dup", 0.5, 2)];
        let map = build_borrowed_rank_map(&hits);
        assert_eq!(map.len(), 2);
        assert_eq!(map["dup"], 0, "first occurrence at rank 0 should win");
        assert_eq!(map["other"], 1);
    }

    #[test]
    fn compute_rank_changes_with_maps_matches_original() {
        let initial = vec![hit("a", 1.0, 0), hit("b", 0.9, 1), hit("c", 0.8, 2)];
        let refined = vec![hit("b", 1.0, 1), hit("a", 0.9, 0), hit("d", 0.7, 3)];

        let direct = compute_rank_changes(&initial, &refined);

        let initial_map = build_borrowed_rank_map(&initial);
        let refined_map = build_borrowed_rank_map(&refined);
        let via_maps = compute_rank_changes_with_maps(&initial_map, &refined_map);

        assert_eq!(direct.promoted, via_maps.promoted);
        assert_eq!(direct.demoted, via_maps.demoted);
        assert_eq!(direct.stable, via_maps.stable);
    }

    #[test]
    fn compute_rank_changes_with_maps_empty() {
        let empty = std::collections::HashMap::new();
        let changes = compute_rank_changes_with_maps(&empty, &empty);
        assert_eq!(changes.promoted, 0);
        assert_eq!(changes.demoted, 0);
        assert_eq!(changes.stable, 0);
    }

    #[test]
    fn compute_rank_changes_with_maps_all_new() {
        let initial_hits = vec![hit("a", 1.0, 0), hit("b", 0.9, 1)];
        let refined_hits = vec![hit("x", 1.0, 2), hit("y", 0.9, 3)];
        let initial_map = build_borrowed_rank_map(&initial_hits);
        let refined_map = build_borrowed_rank_map(&refined_hits);
        let changes = compute_rank_changes_with_maps(&initial_map, &refined_map);
        assert_eq!(changes.promoted, 2, "all new docs are promoted");
        assert_eq!(changes.demoted, 2, "all old docs are demoted");
        assert_eq!(changes.stable, 0);
    }

    #[test]
    fn compute_rank_changes_with_maps_identical() {
        let hits = vec![hit("a", 1.0, 0), hit("b", 0.9, 1)];
        let map = build_borrowed_rank_map(&hits);
        let changes = compute_rank_changes_with_maps(&map, &map);
        assert_eq!(changes.stable, 2);
        assert_eq!(changes.promoted, 0);
        assert_eq!(changes.demoted, 0);
    }

    #[test]
    fn kendall_tau_with_refined_rank_matches_original() {
        let initial = vec![
            hit("a", 1.0, 0),
            hit("b", 0.9, 1),
            hit("c", 0.8, 2),
            hit("d", 0.7, 3),
        ];
        let refined = vec![
            hit("c", 1.0, 2),
            hit("x", 0.9, 4),
            hit("a", 0.8, 0),
            hit("d", 0.7, 3),
        ];

        let direct = kendall_tau(&initial, &refined).expect("tau via original");

        let refined_map = build_borrowed_rank_map(&refined);
        let via_map = kendall_tau_with_refined_rank(&initial, &refined_map).expect("tau via map");

        assert!(
            (direct - via_map).abs() < 1e-12,
            "expected same tau: direct={direct}, via_map={via_map}"
        );
    }

    #[test]
    fn kendall_tau_with_refined_rank_identical() {
        let hits = vec![hit("a", 1.0, 0), hit("b", 0.9, 1), hit("c", 0.8, 2)];
        let map = build_borrowed_rank_map(&hits);
        let tau = kendall_tau_with_refined_rank(&hits, &map).expect("tau for identical");
        assert!(
            (tau - 1.0).abs() <= f64::EPSILON,
            "identical rankings should give tau=1.0, got {tau}"
        );
    }

    #[test]
    fn kendall_tau_with_refined_rank_reversed() {
        let initial = vec![hit("a", 1.0, 0), hit("b", 0.9, 1), hit("c", 0.8, 2)];
        let reversed = vec![hit("c", 1.0, 2), hit("b", 0.9, 1), hit("a", 0.8, 0)];
        let map = build_borrowed_rank_map(&reversed);
        let tau = kendall_tau_with_refined_rank(&initial, &map).expect("tau for reversed");
        assert!(
            (tau + 1.0).abs() <= f64::EPSILON,
            "reversed rankings should give tau=-1.0, got {tau}"
        );
    }

    #[test]
    fn kendall_tau_with_refined_rank_insufficient_overlap() {
        let initial = vec![hit("a", 1.0, 0)];
        let refined = vec![hit("b", 0.9, 1)];
        let map = build_borrowed_rank_map(&refined);
        assert!(kendall_tau_with_refined_rank(&initial, &map).is_none());
    }

    #[test]
    fn precompute_once_use_twice_pattern() {
        // Demonstrates the intended usage pattern: build maps once, use for both
        // rank changes and kendall_tau.
        let initial = vec![
            hit("a", 1.0, 0),
            hit("b", 0.9, 1),
            hit("c", 0.8, 2),
            hit("d", 0.7, 3),
        ];
        let refined = vec![
            hit("b", 1.0, 1),
            hit("c", 0.95, 2),
            hit("a", 0.9, 0),
            hit("e", 0.6, 4),
        ];

        let initial_map = build_borrowed_rank_map(&initial);
        let refined_map = build_borrowed_rank_map(&refined);

        let changes = compute_rank_changes_with_maps(&initial_map, &refined_map);
        let tau = kendall_tau_with_refined_rank(&initial, &refined_map).expect("tau");

        // Verify results match the non-map versions.
        let direct_changes = compute_rank_changes(&initial, &refined);
        let direct_tau = kendall_tau(&initial, &refined).expect("direct tau");

        assert_eq!(changes.promoted, direct_changes.promoted);
        assert_eq!(changes.demoted, direct_changes.demoted);
        assert_eq!(changes.stable, direct_changes.stable);
        assert!(
            (tau - direct_tau).abs() < 1e-12,
            "tau mismatch: precomputed={tau}, direct={direct_tau}"
        );
    }

    #[test]
    fn kendall_tau_with_refined_rank_deterministic_permutations() {
        // Verify the map-based API matches the original across many permutations.
        let sizes = [3_usize, 5, 8, 16];
        for &n in &sizes {
            let initial: Vec<VectorHit> = (0..n)
                .map(|i| hit(&format!("doc-{i:04}"), 1.0, 0))
                .collect();

            for seed in 0_u64..8 {
                let mut order: Vec<usize> = (0..n).collect();
                let n_u64 = u64::try_from(n).expect("size fits into u64");
                shuffle_deterministic(&mut order, seed.wrapping_add(n_u64));

                let refined: Vec<VectorHit> = order
                    .iter()
                    .map(|&idx| hit(&format!("doc-{idx:04}"), 0.5, 0))
                    .collect();

                let direct = kendall_tau(&initial, &refined);
                let map = build_borrowed_rank_map(&refined);
                let via_map = kendall_tau_with_refined_rank(&initial, &map);

                assert_eq!(
                    direct.is_some(),
                    via_map.is_some(),
                    "n={n}, seed={seed}: Some/None mismatch"
                );

                if let (Some(d), Some(m)) = (direct, via_map) {
                    assert!(
                        (d - m).abs() < 1e-12,
                        "n={n}, seed={seed}: direct={d}, via_map={m}"
                    );
                }
            }
        }
    }
}
