//! Native explanations must describe the exact ranked and retained result.
//! These tests exercise the real authority bridge with deterministic providers.

use frankensearch_core::{ExplainedSource, ExplanationPhase, HitExplanation};

use super::*;

fn assert_score_evidence(hit: &serde_json::Value, lexical_only: bool, refined: bool) {
    let explanation: HitExplanation = serde_json::from_value(hit["explanation"].clone()).unwrap();
    let score = hit["score"].as_f64().unwrap();
    assert_eq!(hit["explanation"]["final_score"], hit["score"]);
    assert_eq!(
        explanation.phase,
        if refined {
            ExplanationPhase::Refined
        } else {
            ExplanationPhase::Initial
        }
    );
    if lexical_only {
        assert_eq!(hit["lexical_score"], hit["score"]);
        assert_eq!(explanation.components.len(), 1);
        assert_eq!(
            explanation.total_rrf_contribution().to_bits(),
            0.0_f64.to_bits()
        );
    } else {
        assert!((explanation.total_rrf_contribution() - score).abs() < 1e-6);
    }
    let lexical = explanation.components.iter().find_map(|component| {
        if let ExplainedSource::LexicalBm25 { terms } = &component.source {
            Some((component, terms))
        } else {
            None
        }
    });
    if let Some(lexical_score) = hit["lexical_score"].as_f64() {
        let (component, terms) = lexical.expect("a lexical hit retains its BM25 component");
        assert_eq!(component.raw_score.to_bits(), lexical_score.to_bits());
        assert!(!terms.is_empty());
        let sum: f64 = terms.iter().map(|term| term.score).sum();
        assert!((sum - lexical_score).abs() <= lexical_score.abs() * 1e-5);
        assert!(
            terms.iter().any(|term| {
                term.term == "retry" && term.score > 0.0 && term.doc_freq == Some(3)
            })
        );
    } else {
        assert!(
            lexical.is_none(),
            "a vector-only hit cannot invent lexical evidence"
        );
    }
}

#[test]
fn authority_explanations_preserve_all_topologies_scores_and_model_work() {
    run_test_with_cx(|cx| async move {
        for (topology, mode) in [
            (Topology::Full, "lexical"),
            (Topology::Fast, "fast"),
            (Topology::Quality, "quality"),
            (Topology::Full, "full"),
            (Topology::Partial, "partial"),
        ] {
            let fixture = Fixture::new(&cx, topology).await;
            let mut runtime = fixture.runtime(Some(mode), "retry", 4);
            runtime.config.search.explain = true;
            runtime.cli_input.overrides.explain = Some(false);
            let mut plain_output = Vec::new();
            runtime
                .run_authority_search_with_writer_and_loader(&cx, &mut plain_output, |tier| {
                    let producer: Arc<dyn Embedder> = match tier {
                        EmbedderTierTag::Fast => fixture.fast.clone(),
                        EmbedderTierTag::Quality => fixture.quality.clone(),
                    };
                    ready(Ok(producer))
                })
                .await
                .unwrap();
            let plain = payload(&plain_output);
            let inference_calls = (fixture.fast.calls(), fixture.quality.calls());
            assert!(!plain["results"].as_array().unwrap().is_empty(), "{mode}");
            assert!(plain["explanation_scope"].is_null());
            assert!(
                plain["results"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .all(|hit| hit["explanation"].is_null())
            );

            fixture.fast.reset();
            fixture.quality.reset();
            // No CLI override: search.explain controls the authority route.
            runtime.cli_input.overrides.explain = None;
            let mut explained_output = Vec::new();
            runtime
                .run_authority_search_with_writer_and_loader(&cx, &mut explained_output, |tier| {
                    let producer: Arc<dyn Embedder> = match tier {
                        EmbedderTierTag::Fast => fixture.fast.clone(),
                        EmbedderTierTag::Quality => fixture.quality.clone(),
                    };
                    ready(Ok(producer))
                })
                .await
                .unwrap();
            let explained = payload(&explained_output);
            assert_eq!(
                (fixture.fast.calls(), fixture.quality.calls()),
                inference_calls,
                "explanations must not repeat query inference in {mode}"
            );
            assert_eq!(explained["explanation_scope"], "retrieval");
            assert_eq!(explained["authority"], plain["authority"]);
            let plain_hits = plain["results"].as_array().unwrap();
            let explained_hits = explained["results"].as_array().unwrap();
            assert_eq!(explained_hits.len(), plain_hits.len(), "{mode}");
            for (plain_hit, explained_hit) in plain_hits.iter().zip(explained_hits) {
                assert_score_evidence(
                    explained_hit,
                    mode == "lexical",
                    matches!(mode, "full" | "partial"),
                );
                let mut plain_hit = plain_hit.clone();
                let mut explained_hit = explained_hit.clone();
                plain_hit.as_object_mut().unwrap().remove("explanation");
                explained_hit.as_object_mut().unwrap().remove("explanation");
                assert_eq!(explained_hit, plain_hit, "{mode}");
            }
        }
    });
}

#[test]
fn authority_explanations_follow_native_negations_and_source_scope() {
    run_test_with_cx(|cx| async move {
        let fixture = Fixture::new(&cx, Topology::Full).await;
        for mode in ["lexical", "fast", "full"] {
            for query in ["retry -guidance", "-guidance"] {
                let mut runtime = fixture.runtime(Some(mode), query, 4);
                runtime.cli_input.overrides.explain = Some(true);
                runtime.cli_input.filter = Some("path:ordinary".into());
                let mut output = Vec::new();
                runtime
                    .run_authority_search_with_writer_and_loader(&cx, &mut output, |tier| {
                        let producer: Arc<dyn Embedder> = match tier {
                            EmbedderTierTag::Fast => fixture.fast.clone(),
                            EmbedderTierTag::Quality => fixture.quality.clone(),
                        };
                        ready(Ok(producer))
                    })
                    .await
                    .unwrap();
                let data = payload(&output);
                assert_eq!(data["scope"]["eligible_documents"], 1);
                let hits = data["results"].as_array().unwrap();
                assert_eq!(hits.len(), 1, "{mode}: {query}");
                assert_eq!(hits[0]["doc_id"], "ordinary");
                let explanation: HitExplanation =
                    serde_json::from_value(hits[0]["explanation"].clone()).unwrap();
                assert!(
                    (explanation.final_score - hits[0]["score"].as_f64().unwrap()).abs() < 1e-6
                );
                if query.starts_with("retry") {
                    assert_score_evidence(&hits[0], mode == "lexical", mode == "full");
                }
            }
        }
    });
}

#[test]
fn authority_explanations_render_in_table_and_csv_without_model_loading() {
    run_test_with_cx(|cx| async move {
        let fixture = Fixture::new(&cx, Topology::Fast).await;
        let mut runtime = fixture.runtime(Some("lexical"), "retry", 1);
        runtime.cli_input.overrides.explain = Some(true);
        runtime.cli_input.format = OutputFormat::Table;
        let mut table = Vec::new();
        runtime
            .run_authority_search_with_writer_and_loader(&cx, &mut table, |_| async {
                panic!("lexical explanations must not load a model")
            })
            .await
            .unwrap();
        let table = String::from_utf8(table).unwrap();
        assert!(table.contains("BM25(") && table.contains(":retry="));
        assert!(table.contains("raw=") && table.contains("rrf=0.000000"));

        runtime.cli_input.format = OutputFormat::Csv;
        let mut csv = Vec::new();
        runtime
            .run_authority_search_with_writer_and_loader(&cx, &mut csv, |_| async {
                panic!("lexical explanations must not load a model")
            })
            .await
            .unwrap();
        let csv = String::from_utf8(csv).unwrap();
        let (header, row) = csv.split_once('\n').unwrap();
        assert!(header.ends_with(",explanation"));
        // A JSON object is embedded in one correctly quoted CSV cell.
        let (columns, explanation) = row.split_once(r#","{""final_score"":"#).unwrap();
        let (_, result_score) = columns
            .split_once(",Lexical,")
            .unwrap()
            .0
            .rsplit_once(',')
            .unwrap();
        let (explained_score, _) = explanation.split_once(',').unwrap();
        assert_eq!(
            result_score.parse::<f64>().unwrap().to_bits(),
            explained_score.parse::<f64>().unwrap().to_bits()
        );
        assert!(row.contains(r#"""LexicalBm25"":{""terms"":["#));
        assert!(row.contains(r#"""doc_freq"":3"#));
        assert!(row.ends_with("}\"\n"));

        runtime.cli_input.overrides.explain = Some(false);
        let mut disabled = Vec::new();
        runtime
            .run_authority_search_with_writer_and_loader(&cx, &mut disabled, |_| async {
                panic!("lexical display must not load a model")
            })
            .await
            .unwrap();
        let disabled = String::from_utf8(disabled).unwrap();
        let (disabled_header, disabled_row) = disabled.split_once('\n').unwrap();
        assert_eq!(disabled_header, header);
        assert!(!disabled_row.contains("LexicalBm25"));
        assert!(disabled_row.ends_with(",\n"));
    });
}
