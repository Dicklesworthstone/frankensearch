use super::*;
use frankensearch_core::explanation::{ExplainedSource, ExplanationPhase, ScoreComponent};

fn explained_component(
    result: &ScoredResult,
    source: fn(&ExplainedSource) -> bool,
) -> &ScoreComponent {
    result
        .explanation
        .as_ref()
        .unwrap()
        .components
        .iter()
        .find(|component| source(&component.source))
        .expect("the actual scoring source must be explained")
}

fn assert_exact_float(actual: f64, expected: f64) {
    assert_eq!(actual.to_bits(), expected.to_bits(), "{actual} != {expected}");
}

fn assert_explained_score(result: &ScoredResult, phase: ExplanationPhase) {
    let explanation = result.explanation.as_ref().unwrap();
    assert_eq!(explanation.phase, phase);
    assert_exact_float(explanation.final_score, f64::from(result.score));
    assert!(
        (explanation.total_rrf_contribution() - f64::from(result.score)).abs() < 1.0e-6
    );
}

#[test]
fn explanations_use_actual_source_ranks_without_changing_initial_retrieval() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        let fast = Provider::new("fast", 2);
        let index = fast_index(&cx, &fast);
        let lexical = Lexical::new(&["near", "lexical-only", "z-fast"]);
        let policy = RrfConfig {
            k: 0.0,
            lexical_weight: 2.0,
            semantic_weight: 3.0,
            ..RrfConfig::default()
        };
        let query = || {
            index
                .search_hybrid_progressive(&cx, &fast, None, &lexical, "query", 3)
                .unwrap()
                .with_candidate_multiplier(1)
                .unwrap()
                .with_fusion(policy.clone(), 0.75)
                .unwrap()
        };
        let plain = query().collect().await.unwrap();
        assert!(plain.iter().all(|result| result.explanation.is_none()));
        let mut explained = query()
            .with_explanations(true)
            .unwrap()
            .collect()
            .await
            .unwrap();
        assert_eq!(explained[0].doc_id, "z-fast");
        let lexical_part = explained_component(&explained[0], |source| {
            matches!(source, ExplainedSource::LexicalBm25 { .. })
        });
        // This displayed winner is third in the lexical input ranking.
        assert_exact_float(lexical_part.rrf_contribution, 2.0 / 3.0);
        assert_exact_float(lexical_part.raw_score, 10.0);
        assert_exact_float(lexical_part.normalized_score, 10.0);
        assert_exact_float(lexical_part.weight, 2.0);
        assert!(matches!(
            &lexical_part.source,
            ExplainedSource::LexicalBm25 { terms } if terms.is_empty()
        ));
        let vector_part = explained_component(&explained[0], |source| {
            matches!(source, ExplainedSource::SemanticFast { .. })
        });
        assert_exact_float(vector_part.rrf_contribution, 3.0);
        assert_exact_float(vector_part.raw_score, 1.0);
        assert_exact_float(vector_part.weight, 3.0);
        for result in &mut explained {
            assert_explained_score(result, ExplanationPhase::Initial);
            assert!(result.explanation.as_ref().unwrap().rank_movement.is_none());
            result.explanation = None;
        }
        assert_eq!(
            serde_json::to_value(explained).unwrap(),
            serde_json::to_value(plain).unwrap()
        );
        assert_eq!(fast.calls.load(Ordering::SeqCst), 2);
        assert_eq!(lexical.calls.load(Ordering::SeqCst), 2);
        assert_eq!(lexical.hydration_calls.load(Ordering::SeqCst), 2);
    });
}

#[test]
fn refined_explanations_use_supplemented_pools_and_observed_rank_movement() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        let fast = Provider::new("fast", 2);
        let quality = Provider::new("quality", 3);
        let index = fast_index(&cx, &fast);
        let qindex = quality_index(&cx, &quality);
        let lexical = Lexical::new(&[]);
        let query = |k| {
            index
                .search_hybrid_progressive(
                    &cx,
                    &fast,
                    Some((&qindex, &quality)),
                    &lexical,
                    "query",
                    k,
                )
                .unwrap()
                .with_candidate_multiplier(1)
                .unwrap()
                .with_fusion(RrfConfig::default(), 0.75)
                .unwrap()
        };
        for k in [3, 4] {
            let plain = query(k).collect().await.unwrap();
            let previous_quality_calls = quality.calls.load(Ordering::SeqCst);
            let mut stream = query(k).with_explanations(true).unwrap();
            let NativeSearchPhase::Initial { results, .. } =
                stream.next_phase().await.unwrap().unwrap()
            else {
                panic!("initial")
            };
            assert_eq!(results[0].doc_id, "z-fast");
            assert_eq!(quality.calls.load(Ordering::SeqCst), previous_quality_calls);
            let NativeSearchPhase::Refined {
                mut results,
                candidates,
            } = stream.next_phase().await.unwrap().unwrap()
            else {
                panic!("refined")
            };
            assert_eq!(candidates.fast, k);
            assert_eq!(candidates.quality, k);
            assert_eq!(results[0].doc_id, "a-quality");
            assert_eq!(results[2].doc_id, "near");
            for result in &results {
                assert_explained_score(result, ExplanationPhase::Refined);
            }
            let near = &results[2];
            let fast_part = explained_component(near, |source| {
                matches!(source, ExplainedSource::SemanticFast { .. })
            });
            let quality_part = explained_component(near, |source| {
                matches!(source, ExplainedSource::SemanticQuality { .. })
            });
            let blend_part = explained_component(near, |source| {
                matches!(source, ExplainedSource::SemanticBlend)
            });
            // At k=3, fast's a-quality=0 and quality's z-fast=-1 are
            // supplemental observations outside each retrieved top three.
            // Both are still required to explain the normalization bounds.
            assert!((fast_part.normalized_score - 0.6).abs() < 1.0e-6);
            assert_exact_float(quality_part.raw_score, 0.0);
            assert_exact_float(quality_part.normalized_score, 0.5);
            assert_exact_float(fast_part.weight, 0.25);
            assert_exact_float(quality_part.weight, 0.75);
            assert_exact_float(fast_part.rrf_contribution, 0.0);
            assert_exact_float(quality_part.rrf_contribution, 0.0);
            assert!((blend_part.raw_score - 0.525).abs() < 1.0e-6);
            assert!(
                (blend_part.raw_score
                    - (fast_part.normalized_score * fast_part.weight
                        + quality_part.normalized_score * quality_part.weight))
                    .abs()
                    < 1.0e-7
            );
            assert_exact_float(blend_part.rrf_contribution, 1.0 / 63.0);
            let movement = &results[0].explanation.as_ref().unwrap().rank_movement;
            if k == 3 {
                assert!(
                    movement.is_none(),
                    "new entrants have no retained initial rank"
                );
            } else {
                let movement = movement.as_ref().unwrap();
                assert_eq!(
                    (movement.initial_rank, movement.refined_rank, movement.delta),
                    (3, 0, -3)
                );
                let demoted = results[3]
                    .explanation
                    .as_ref()
                    .unwrap()
                    .rank_movement
                    .as_ref()
                    .unwrap();
                assert_eq!(
                    (demoted.initial_rank, demoted.refined_rank, demoted.delta),
                    (0, 3, 3)
                );
            }
            for result in &mut results {
                result.explanation = None;
            }
            assert_eq!(
                serde_json::to_value(results).unwrap(),
                serde_json::to_value(plain).unwrap()
            );
        }
        assert_eq!(fast.calls.load(Ordering::SeqCst), 4);
        assert_eq!(quality.calls.load(Ordering::SeqCst), 4);
        assert_eq!(lexical.calls.load(Ordering::SeqCst), 4);
    });
}

#[test]
fn partial_quality_explanations_preserve_single_source_weight() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        let fast = Provider::new("fast", 2);
        let quality = Provider::new("quality", 3);
        let index = fast_index(&cx, &fast);
        let qindex = native_index(
            &cx,
            &quality,
            generation(),
            &[
                ("a-quality", &[1.0, 0.0, 0.0]),
                ("near", &[0.0, 1.0, 0.0]),
            ],
        );
        let lexical = Lexical::new(&[]);
        let results = index
            .search_hybrid_progressive(
                &cx,
                &fast,
                Some((&qindex, &quality)),
                &lexical,
                "query",
                4,
            )
            .unwrap()
            .with_fusion(RrfConfig::default(), 1.0)
            .unwrap()
            .with_explanations(true)
            .unwrap()
            .collect()
            .await
            .unwrap();
        let z = results
            .iter()
            .find(|result| result.doc_id == "z-fast")
            .unwrap();
        assert_explained_score(z, ExplanationPhase::Refined);
        assert_eq!(z.fast_score, Some(1.0));
        assert!(z.quality_score.is_none());
        let fast_part = explained_component(z, |source| {
            matches!(source, ExplainedSource::SemanticFast { .. })
        });
        assert_exact_float(fast_part.weight, 1.0);
        assert_exact_float(fast_part.normalized_score, 1.0);
        assert!(
            z.explanation
                .as_ref()
                .unwrap()
                .components
                .iter()
                .all(|component| {
                    !matches!(component.source, ExplainedSource::SemanticQuality { .. })
                })
        );
        let blend_part = explained_component(z, |source| {
            matches!(source, ExplainedSource::SemanticBlend)
        });
        assert_exact_float(blend_part.raw_score, 1.0);
        assert_exact_float(blend_part.rrf_contribution, 1.0 / 62.0);
    });
}

#[test]
fn hash_explanations_use_admitted_kind_for_both_tiers_and_the_blend() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        let mut fast = Provider::new("looks-semantic-fast", 2);
        fast.identity =
            EmbeddingIdentityBundleV1::explicit_test_model("looks-semantic-fast", 2);
        let mut quality = Provider::new("looks-semantic-quality", 3);
        quality.identity =
            EmbeddingIdentityBundleV1::explicit_test_model("looks-semantic-quality", 3);
        let index = fast_index(&cx, &fast);
        let qindex = quality_index(&cx, &quality);
        let lexical = Lexical::new(&[]);
        let mut stream = index
            .search_hybrid_progressive(
                &cx,
                &fast,
                Some((&qindex, &quality)),
                &lexical,
                "query",
                4,
            )
            .unwrap()
            .with_explanations(true)
            .unwrap();
        let NativeSearchPhase::Initial { results, .. } =
            stream.next_phase().await.unwrap().unwrap()
        else {
            panic!("initial")
        };
        assert!(results.iter().all(|result| {
            result
                .explanation
                .as_ref()
                .unwrap()
                .components
                .iter()
                .all(|component| {
                    matches!(component.source, ExplainedSource::HashControl { .. })
                })
        }));
        let NativeSearchPhase::Refined { results, .. } =
            stream.next_phase().await.unwrap().unwrap()
        else {
            panic!("refined")
        };
        for result in &results {
            assert_explained_score(result, ExplanationPhase::Refined);
            assert_eq!(result.source, ScoreSource::HashControl);
            assert!(result.fast_score.is_none() && result.quality_score.is_none());
            let components = &result.explanation.as_ref().unwrap().components;
            assert_eq!(components.len(), 3);
            assert!(matches!(
                components[0].source,
                ExplainedSource::HashControlBlend
            ));
            assert!(components[1..].iter().all(|component| {
                matches!(component.source, ExplainedSource::HashControl { .. })
                    && component.rrf_contribution.to_bits() == 0.0_f64.to_bits()
            }));
        }
    });
}

#[cfg(feature = "quill")]
#[test]
fn quality_primary_explanations_name_the_actual_quality_owner() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        let quality = Provider::new("quality", 3);
        let index = quality_index(&cx, &quality);
        let lexical = Lexical::new(&[]);
        let mut stream = index
            .search_hybrid_progressive(&cx, &quality, None, &lexical, "query", 1)
            .unwrap()
            .with_quality_primary()
            .with_explanations(true)
            .unwrap();
        let NativeSearchPhase::Initial {
            results,
            candidates,
        } = stream.next_phase().await.unwrap().unwrap()
        else {
            panic!("quality primary")
        };
        assert_eq!(candidates.fast, 0);
        assert_eq!(candidates.quality, 3);
        assert_eq!(results[0].doc_id, "a-quality");
        assert!(results[0].fast_score.is_none());
        assert_eq!(results[0].quality_score, Some(1.0));
        assert_explained_score(&results[0], ExplanationPhase::Initial);
        assert!(matches!(
            &results[0].explanation.as_ref().unwrap().components[0].source,
            ExplainedSource::SemanticQuality { embedder, cosine_sim }
                if embedder == "quality" && cosine_sim.to_bits() == 1.0_f64.to_bits()
        ));
        assert!(stream.next_phase().await.unwrap().is_none());
        assert_eq!(quality.calls.load(Ordering::SeqCst), 1);
    });
}

#[test]
fn reranking_preserves_explanations_from_either_retrieval_phase() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        for refine in [false, true] {
            let fast = Provider::new("fast", 2);
            let quality = Provider::new("quality", 3);
            let index = fast_index(&cx, &fast);
            let qindex = quality_index(&cx, &quality);
            let lexical = Lexical::new(&["z-fast", "middle", "near", "a-quality"]);
            let model = CrossEncoder::new(RerankReply::Winner);
            let mut stream = index
                .search_hybrid_progressive(
                    &cx,
                    &fast,
                    refine.then_some((&qindex, &quality)),
                    &lexical,
                    "query",
                    1,
                )
                .unwrap()
                .with_explanations(true)
                .unwrap()
                .with_reranker(&model, &source_text, 4)
                .unwrap();
            assert!(matches!(
                stream.next_phase().await.unwrap(),
                Some(NativeSearchPhase::Initial { .. })
            ));
            if refine {
                assert!(matches!(
                    stream.next_phase().await.unwrap(),
                    Some(NativeSearchPhase::Refined { .. })
                ));
            }
            let State::Rerank(pending) = &stream.state else {
                panic!("retained rerank window")
            };
            let original = pending
                .results
                .iter()
                .find(|result| result.doc_id == "near")
                .unwrap()
                .clone();
            let NativeSearchPhase::Reranked { results, .. } =
                stream.next_phase().await.unwrap().unwrap()
            else {
                panic!("reranked")
            };
            assert_eq!(results.len(), 1);
            assert_eq!(results[0].doc_id, "near");
            assert_eq!(results[0].rerank_score, Some(0.9));
            assert_eq!(results[0].score.to_bits(), original.score.to_bits());
            assert_eq!(
                serde_json::to_value(&results[0].explanation).unwrap(),
                serde_json::to_value(&original.explanation).unwrap()
            );
            assert_explained_score(
                &results[0],
                if refine {
                    ExplanationPhase::Refined
                } else {
                    ExplanationPhase::Initial
                },
            );
            assert!(results[0].explanation.as_ref().unwrap().components.iter().all(|component| {
                !matches!(component.source, ExplainedSource::Rerank { .. })
            }));
            assert_eq!(fast.calls.load(Ordering::SeqCst), 1);
            assert_eq!(quality.calls.load(Ordering::SeqCst), usize::from(refine));
            assert_eq!(lexical.calls.load(Ordering::SeqCst), 1);
            assert_eq!(model.calls.load(Ordering::SeqCst), 1);
        }
    });
}

#[test]
fn explanations_preserve_failure_and_cancellation_outcomes() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        for explain in [false, true] {
            for reply in [Reply::Failed, Reply::Cancelled] {
                let fast = Provider::new("fast", 2);
                let mut quality = Provider::new("quality", 3);
                quality.reply = reply;
                let index = fast_index(&cx, &fast);
                let qindex = quality_index(&cx, &quality);
                let lexical = Lexical::new(&[]);
                let mut stream = index
                    .search_hybrid_progressive(
                        &cx,
                        &fast,
                        Some((&qindex, &quality)),
                        &lexical,
                        "query",
                        1,
                    )
                    .unwrap()
                    .with_explanations(explain)
                    .unwrap();
                let NativeSearchPhase::Initial { results, .. } =
                    stream.next_phase().await.unwrap().unwrap()
                else {
                    panic!("initial")
                };
                assert_eq!(results[0].explanation.is_some(), explain);
                let next = stream.next_phase().await;
                if matches!(reply, Reply::Cancelled) {
                    assert!(matches!(next, Err(SearchError::Cancelled { .. })));
                } else {
                    let Some(NativeSearchPhase::RefinementFailed {
                        initial_results, ..
                    }) = next.unwrap()
                    else {
                        panic!("refinement failure")
                    };
                    assert_eq!(
                        serde_json::to_value(initial_results).unwrap(),
                        serde_json::to_value(results).unwrap()
                    );
                }
                assert!(stream.is_finished());
                assert!(stream.next_phase().await.unwrap().is_none());
                assert_eq!(fast.calls.load(Ordering::SeqCst), 1);
                assert_eq!(quality.calls.load(Ordering::SeqCst), 1);
                assert_eq!(lexical.calls.load(Ordering::SeqCst), 1);
                assert_eq!(Arc::strong_count(&lexical.snapshot), 1);
            }
        }
    });
}

#[test]
fn explanations_cannot_be_changed_after_initial_retrieval() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        let fast = Provider::new("fast", 2);
        let index = fast_index(&cx, &fast);
        let lexical = Lexical::new(&[]);
        let mut stream = index
            .search_hybrid_progressive(&cx, &fast, None, &lexical, "query", 1)
            .unwrap();
        assert!(stream.next_phase().await.unwrap().is_some());
        assert!(stream.with_explanations(true).is_err());
        assert_eq!(fast.calls.load(Ordering::SeqCst), 1);
    });
}
