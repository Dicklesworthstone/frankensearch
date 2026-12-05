use super::*;

async fn publish_deletion_fixture(
    cx: &Cx,
    parent: &Path,
    fast: &Arc<Provider>,
    quality: &Arc<Provider>,
    tier: &'static str,
    ann: bool,
) -> (Options, Receipt) {
    let input = parent.join("input.jsonl");
    fs::write(
        &input,
        concat!(
            "{\"id\":\"quality\",\"content\":\"retry retained quality document\",\"title\":\"Retained title\",\"metadata\":{\"group\":\"keep\"}}\n",
            "{\"id\":\"fast-only\",\"content\":\"retry retained fast document\"}\n",
            "{\"id\":\"garden\",\"content\":\"garden flowers\"}\n",
        ),
    )
    .unwrap();
    let mut arguments = index_arguments();
    let position = arguments.iter().position(|value| *value == "fast").unwrap();
    arguments[position] = tier;
    if tier == "partial" {
        arguments.extend(["--quality-ids", r#"["quality"]"#]);
    }
    if ann {
        arguments.extend(["--retrieval", "hnsw"]);
    }
    let mut options = parse(&arguments).unwrap().unwrap();
    options.root = Some(parent.join("root"));
    options.work = Some(parent.join("initial-work"));
    options.receipt = parent.join("initial.json");
    options.input = Some(input);
    index_with_loader(cx, &options, &mut Vec::new(), |mode| {
        Ok(topology_models(mode, fast, quality))
    })
    .await
    .unwrap();
    let receipt = Receipt::read(&options.receipt).unwrap();
    (options, receipt)
}

#[test]
fn partial_deletion_receipt_counts_live_quality_documents_after_covered_tombstones() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        for ann in [false, true] {
            let parent = private_parent();
            let fast = provider(false);
            let quality = provider(true);
            let mut initial = partial_index_options(&parent, ann);
            initial.quality_ids = Some(vec!["garden".to_owned(), "quality".to_owned()]);
            index_with_loader(&cx, &initial, &mut Vec::new(), |_| {
                Ok(models(&fast, &quality))
            })
            .await
            .unwrap();
            let selected = Receipt::read(&initial.receipt).unwrap();
            assert_eq!(selected.quality_documents, Some(2));
            let retained = selected.open(&cx, DEFAULT_IMAGE_BYTES).unwrap();
            let selected_bytes = fs::read(&initial.receipt).unwrap();
            fs::rename(initial.work.as_ref().unwrap(), parent.join("archived-work")).unwrap();
            fs::rename(
                initial.input.as_ref().unwrap(),
                parent.join("archived-input"),
            )
            .unwrap();

            let input = parent.join("delete-covered.jsonl");
            fs::write(&input, "{\"op\":\"delete\",\"id\":\"garden\"}\n").unwrap();
            let options = update_options(&parent, &initial.receipt, "deleted", &input, 8);
            let before = calls(&fast, &quality);
            let mut output = Vec::new();
            update_generation_with_loader(&cx, &options, &mut output, |_| {
                panic!("deleting covered IDs must not load either model")
            })
            .await
            .unwrap();
            assert_eq!(calls(&fast, &quality), before);

            let report: serde_json::Value = serde_json::from_slice(&output).unwrap();
            assert_eq!(report["publication"], "committed");
            assert_eq!(report["selection"]["quality_documents"], 1);
            let next = Receipt::read(&options.receipt).unwrap();
            assert_eq!(next.schema, PARTIAL_QUALITY_RECEIPT_SCHEMA);
            assert_eq!(next.documents, 2);
            assert_eq!(next.quality_documents, Some(1));
            assert_eq!(next.identity, selected.identity);
            assert_eq!(next.quality_identity, selected.quality_identity);
            let reopened = next.open(&cx, DEFAULT_IMAGE_BYTES).unwrap();
            assert_eq!(
                reopened.topology(),
                NativeGenerationTopology::PartialQuality {
                    quality_documents: 1,
                    total_documents: 2,
                    coverage_ppm: 500_000,
                }
            );
            assert_eq!(
                reopened.partial_quality_document_ids(&cx).unwrap(),
                ["quality"]
            );
            assert_eq!(
                reopened
                    .metadata()
                    .vector_artifacts
                    .iter()
                    .find(|artifact| artifact.embedder_tier == EmbedderTierTag::Quality)
                    .unwrap()
                    .vector_count,
                2,
                "physical quality rows retain the deleted row as a tombstone"
            );
            assert_eq!(
                reopened.retrieval_configuration(),
                retained.retrieval_configuration()
            );
            assert_eq!(
                reopened.quality_retrieval_configuration(),
                retained.quality_retrieval_configuration()
            );
            assert!(
                reopened
                    .search_lexical_text(&cx, "garden", 3)
                    .await
                    .unwrap()
                    .is_empty()
            );
            assert_eq!(
                retained.partial_quality_document_ids(&cx).unwrap(),
                ["garden", "quality"]
            );
            assert_eq!(retained.metadata().total_documents, 3);
            assert_eq!(fs::read(&initial.receipt).unwrap(), selected_bytes);
        }
    });
}

#[test]
fn authority_deletions_preserve_every_topology_without_loading_models_or_original_paths() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        for tier in ["fast", "quality", "full", "partial"] {
            for ann in [false, true] {
                let parent = private_parent();
                let fast = provider(false);
                let quality = provider(true);
                let (initial, selected) =
                    publish_deletion_fixture(&cx, &parent, &fast, &quality, tier, ann).await;
                let retained = selected.open(&cx, DEFAULT_IMAGE_BYTES).unwrap();
                let original_source = retained.source_documents(&cx, MAX_INPUT_BYTES).unwrap();
                let original_receipt = fs::read(&initial.receipt).unwrap();
                let before = calls(&fast, &quality);
                fs::rename(
                    initial.input.as_ref().unwrap(),
                    parent.join("archived-input.jsonl"),
                )
                .unwrap();
                fs::rename(initial.work.as_ref().unwrap(), parent.join("archived-work")).unwrap();
                let input = parent.join("delete.jsonl");
                fs::write(
                    &input,
                    concat!(
                        "{\"op\":\"upsert\",\"id\":\"garden\",\"content\":\"never embed this superseded document\"}\n",
                        "{\"op\":\"delete\",\"id\":\"garden\"}\n",
                        "{\"op\":\"delete\",\"id\":\"absent\"}\n",
                    ),
                )
                .unwrap();
                let options = update_options(&parent, &initial.receipt, "deleted", &input, 8);
                let mut attempts = 0;
                let mut output = Vec::new();
                update_generation_with_loader(&cx, &options, &mut output, |_| {
                    attempts += 1;
                    Err(bad("the original model is unavailable"))
                })
                .await
                .unwrap();
                assert_eq!(attempts, 0, "{tier}, ann={ann}");
                assert_eq!(calls(&fast, &quality), before);
                let report: serde_json::Value = serde_json::from_slice(&output).unwrap();
                assert_eq!(report["event"], "updated");
                assert_eq!(report["publication"], "committed");
                assert_eq!(report["documents"], 2);
                assert_eq!(report["edited_ids"], 2);
                let next = Receipt::read(&options.receipt).unwrap();
                let reopened = next.open(&cx, DEFAULT_IMAGE_BYTES).unwrap();
                let expected_topology = if tier == "partial" {
                    NativeGenerationTopology::PartialQuality {
                        quality_documents: 1,
                        total_documents: 2,
                        coverage_ppm: 500_000,
                    }
                } else {
                    selected.topology()
                };
                assert_eq!(next.topology(), expected_topology);
                assert_eq!(reopened.topology(), expected_topology);
                assert_eq!(retained.topology(), selected.topology());
                assert_eq!(next.identity, selected.identity);
                assert_eq!(next.quality_identity, selected.quality_identity);
                assert_eq!(next.quality_documents, selected.quality_documents);
                assert_eq!(next.generation.sequence, selected.generation.sequence + 1);
                assert_eq!(
                    reopened.metadata().commit_range,
                    CommitRange { low: 2, high: 8 }
                );
                assert_eq!(
                    reopened.retrieval_configuration(),
                    retained.retrieval_configuration()
                );
                assert_eq!(
                    reopened.quality_retrieval_configuration(),
                    retained.quality_retrieval_configuration()
                );
                let expected: Vec<_> = original_source
                    .iter()
                    .filter(|document| document.id != "garden")
                    .collect();
                assert_eq!(
                    serde_json::to_value(reopened.source_documents(&cx, MAX_INPUT_BYTES).unwrap())
                        .unwrap(),
                    serde_json::to_value(expected).unwrap()
                );
                assert!(
                    reopened
                        .search_lexical_text(&cx, "garden", 10)
                        .await
                        .unwrap()
                        .is_empty()
                );
                assert_eq!(
                    retained
                        .search_lexical_text(&cx, "garden", 10)
                        .await
                        .unwrap()[0]
                        .doc_id,
                    "garden"
                );
                assert_eq!(
                    serde_json::to_value(retained.source_documents(&cx, MAX_INPUT_BYTES).unwrap())
                        .unwrap(),
                    serde_json::to_value(original_source).unwrap()
                );
                assert_eq!(fs::read(&initial.receipt).unwrap(), original_receipt);
                if tier == "partial" {
                    assert_eq!(
                        reopened.partial_quality_document_ids(&cx).unwrap(),
                        ["quality"]
                    );
                }
            }
        }
    });
}

#[test]
fn authority_replacement_edits_retained_fields_without_loading_models() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        let max_source_bytes = 512;
        for tier in ["fast", "quality", "full", "partial"] {
            for ann in [false, true] {
                let parent = private_parent();
                let fast = provider(false);
                let quality = provider(true);
                let (initial, selected) =
                    publish_deletion_fixture(&cx, &parent, &fast, &quality, tier, ann).await;
                let retained = selected.open(&cx, DEFAULT_IMAGE_BYTES).unwrap();
                let original_source = retained.source_documents(&cx, max_source_bytes).unwrap();
                let replacement = serde_json::json!({
                    "id": "quality", "content": "retry retained quality document",
                    "title": "Zircontrace",
                    "metadata": {"edition":"revised", "description": "x".repeat(2048)}
                });
                let fast_only = serde_json::json!({
                    "id": "fast-only", "content": "retry retained fast document",
                    "title": null, "metadata": {}
                });
                let input = parent.join("inventory.jsonl");
                fs::write(&input, format!("{replacement}\n{fast_only}\n")).unwrap();
                let mut options = update_options(&parent, &initial.receipt, "fields", &input, 8);
                options.replace_source = true;
                options.max_source_bytes = max_source_bytes;
                let before = calls(&fast, &quality);
                let mut output = Vec::new();
                update_generation_with_loader(&cx, &options, &mut output, |_| {
                    panic!("retained inventory fields must not load a model: {tier}, ann={ann}")
                })
                .await
                .unwrap();
                assert_eq!(calls(&fast, &quality), before);
                let report: serde_json::Value = serde_json::from_slice(&output).unwrap();
                assert_eq!(report["publication"], "committed");
                assert_eq!(report["documents"], 2);
                assert_eq!(report["edited_ids"], 3);
                let next = Receipt::read(&options.receipt).unwrap();
                let reopened = next.open(&cx, DEFAULT_IMAGE_BYTES).unwrap();
                assert_eq!(next.identity, selected.identity);
                assert_eq!(next.quality_identity, selected.quality_identity);
                assert_eq!(next.quality_documents, selected.quality_documents);
                assert_eq!(
                    reopened.retrieval_configuration(),
                    retained.retrieval_configuration()
                );
                assert_eq!(
                    reopened.quality_retrieval_configuration(),
                    retained.quality_retrieval_configuration()
                );
                let mut source = reopened.source_documents(&cx, MAX_INPUT_BYTES).unwrap();
                source.sort_unstable_by(|left, right| left.id.cmp(&right.id));
                assert_eq!(
                    serde_json::to_value(source).unwrap(),
                    serde_json::json!([fast_only, replacement])
                );
                assert_eq!(
                    reopened
                        .search_lexical_text(&cx, "Zircontrace", 10)
                        .await
                        .unwrap()[0]
                        .doc_id,
                    "quality"
                );
                assert_eq!(
                    serde_json::to_value(retained.source_documents(&cx, MAX_INPUT_BYTES).unwrap())
                        .unwrap(),
                    serde_json::to_value(original_source).unwrap()
                );
            }
        }
    });
}

#[test]
fn model_free_partial_updates_require_explicit_truthful_coverage_transitions() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        for ann in [false, true] {
            for (label, keep, replacement) in [
                ("full", vec!["quality"], false),
                ("fast", vec!["fast-only", "garden"], false),
                ("empty", vec![], false),
                ("empty-replacement", vec![], true),
                ("full-replacement", vec!["quality"], true),
                ("fast-replacement", vec!["fast-only", "garden"], true),
            ] {
                let parent = private_parent();
                let fast = provider(false);
                let quality = provider(true);
                let (initial, selected) =
                    publish_deletion_fixture(&cx, &parent, &fast, &quality, "partial", ann).await;
                let retained = selected.open(&cx, DEFAULT_IMAGE_BYTES).unwrap();
                let authority_before = fs::read(selected.root.join("AUTHORITY")).unwrap();
                let before = calls(&fast, &quality);
                let input = parent.join("coverage.jsonl");
                let changes = if replacement {
                    retained
                        .source_documents(&cx, MAX_INPUT_BYTES)
                        .unwrap()
                        .into_iter()
                        .filter(|document| keep.contains(&document.id.as_str()))
                        .map(|mut document| {
                            document.title = Some("Rescanned title".to_owned());
                            serde_json::to_string(&document).unwrap()
                        })
                        .collect::<Vec<_>>()
                        .join("\n")
                } else {
                    ["quality", "fast-only", "garden"]
                        .into_iter()
                        .filter(|id| !keep.contains(id))
                        .map(|id| serde_json::json!({"op":"delete", "id":id}).to_string())
                        .collect::<Vec<_>>()
                        .join("\n")
                };
                fs::write(&input, changes).unwrap();
                let mut options = update_options(&parent, &initial.receipt, label, &input, 8);
                options.replace_source = replacement;
                let mut attempts = 0;
                let mut output = Vec::new();
                let refused = update_generation_with_loader(&cx, &options, &mut output, |_| {
                    attempts += 1;
                    Err(bad("quality models are offline"))
                })
                .await
                .unwrap_err();
                assert!(
                    refused
                        .to_string()
                        .contains("partial_quality_update_requires_partial_coverage")
                );
                assert_eq!(attempts, 0);
                assert!(output.is_empty());
                assert!(!options.work.as_ref().unwrap().exists());
                assert!(!options.receipt.exists());
                assert_eq!(
                    fs::read(selected.root.join("AUTHORITY")).unwrap(),
                    authority_before
                );

                options.allow_coverage_transition = true;
                update_generation_with_loader(&cx, &options, &mut output, |_| {
                    attempts += 1;
                    Err(bad("quality models are offline"))
                })
                .await
                .unwrap();
                assert_eq!(attempts, 0);
                assert_eq!(calls(&fast, &quality), before);
                let next = Receipt::read(&options.receipt).unwrap();
                let reopened = next.open(&cx, DEFAULT_IMAGE_BYTES).unwrap();
                let full = keep.contains(&"quality");
                let topology = if full {
                    NativeGenerationTopology::FullProgressive
                } else {
                    NativeGenerationTopology::FastOnly
                };
                assert_eq!(next.topology(), topology);
                assert_eq!(reopened.topology(), topology);
                assert_eq!(next.quality_documents, None);
                assert_eq!(next.identity, selected.identity);
                assert_eq!(
                    next.quality_identity,
                    full.then(|| selected.quality_identity.clone().unwrap())
                );
                assert_eq!(
                    reopened.retrieval_configuration(),
                    retained.retrieval_configuration()
                );
                assert_eq!(
                    reopened.quality_retrieval_configuration(),
                    if full {
                        retained.quality_retrieval_configuration()
                    } else {
                        None
                    }
                );
                let ids: BTreeSet<_> = reopened
                    .source_documents(&cx, MAX_INPUT_BYTES)
                    .unwrap()
                    .into_iter()
                    .map(|document| {
                        if replacement {
                            assert_eq!(document.title.as_deref(), Some("Rescanned title"));
                        }
                        document.id
                    })
                    .collect();
                assert_eq!(
                    ids,
                    keep.into_iter().map(str::to_owned).collect::<BTreeSet<_>>()
                );
                assert_eq!(retained.metadata().total_documents, 3);
                assert_eq!(
                    retained.partial_quality_document_ids(&cx).unwrap(),
                    ["quality"]
                );
            }
        }
    });
}

#[test]
fn changed_or_new_final_upserts_require_providers_and_honor_preflight() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        let parent = private_parent();
        let fast = provider(false);
        let quality = provider(true);
        let (initial, selected) =
            publish_deletion_fixture(&cx, &parent, &fast, &quality, "full", true).await;
        let authority_before = fs::read(selected.root.join("AUTHORITY")).unwrap();
        let before = calls(&fast, &quality);
        let input = parent.join("last-upsert.jsonl");
        let mut attempts = 0;
        let mut output = Vec::new();
        for (label, replace_source, jsonl) in [
            (
                "last-upsert",
                false,
                concat!(
                    "{\"op\":\"delete\",\"id\":\"garden\"}\n",
                    "{\"op\":\"upsert\",\"id\":\"garden\",\"content\":\"garden flowers changed\"}\n",
                ),
            ),
            (
                "changed-body",
                true,
                r#"{"id":"garden","content":"garden flowers "}"#,
            ),
            ("new-id", true, r#"{"id":"new","content":"garden flowers"}"#),
        ] {
            fs::write(&input, jsonl).unwrap();
            let mut options = update_options(&parent, &initial.receipt, label, &input, 8);
            options.replace_source = replace_source;
            let refused = update_generation_with_loader(&cx, &options, &mut output, |_| {
                attempts += 1;
                Err(bad("the required provider is unavailable"))
            })
            .await
            .unwrap_err();
            assert!(
                refused
                    .to_string()
                    .contains("the required provider is unavailable")
            );
            assert!(output.is_empty());
            assert!(!options.work.as_ref().unwrap().exists());
            assert!(!options.receipt.exists());
        }
        assert_eq!(attempts, 3);

        fs::write(&input, "{\"op\":\"delete\",\"id\":\"garden\"}\n").unwrap();
        let mut bounded = update_options(&parent, &initial.receipt, "bounded", &input, 8);
        bounded.max_source_bytes = 1;
        assert!(
            update_generation_with_loader(&cx, &bounded, &mut output, |_| {
                attempts += 1;
                Err(bad("the required provider is unavailable"))
            })
            .await
            .is_err()
        );
        assert_eq!(attempts, 3);
        assert!(!bounded.work.as_ref().unwrap().exists());
        assert!(!bounded.receipt.exists());
        let cancelled = update_options(&parent, &initial.receipt, "cancelled", &input, 8);
        cx.set_cancel_requested(true);
        let result = update_generation_with_loader(&cx, &cancelled, &mut output, |_| {
            attempts += 1;
            Err(bad("the required provider is unavailable"))
        })
        .await;
        cx.set_cancel_requested(false);
        assert!(result.is_err());
        assert_eq!(attempts, 3);
        assert!(output.is_empty());
        assert!(!cancelled.work.as_ref().unwrap().exists());
        assert!(!cancelled.receipt.exists());
        assert_eq!(calls(&fast, &quality), before);
        assert_eq!(
            fs::read(selected.root.join("AUTHORITY")).unwrap(),
            authority_before
        );
        selected.open(&cx, DEFAULT_IMAGE_BYTES).unwrap();
    });
}

#[test]
fn a_prepared_model_free_deletion_cannot_replace_a_newer_authority() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        let parent = private_parent();
        let fast = provider(false);
        let quality = provider(true);
        let (initial, selected) =
            publish_deletion_fixture(&cx, &parent, &fast, &quality, "partial", true).await;
        let root = admit_root(&selected.root).unwrap();
        let retained = selected
            .open_on_root(&cx, &root, DEFAULT_IMAGE_BYTES)
            .unwrap();
        let original_receipt = fs::read(&initial.receipt).unwrap();
        let before = calls(&fast, &quality);
        let prepare = |label: &str, id: &str, high| {
            prepare_authority_update(
                &cx,
                &selected,
                &retained,
                AuthorityUpdateSpec {
                    work: parent.join(format!("{label}-work")),
                    receipt: parent.join(format!("{label}.json")),
                    source: CommitRange { low: 1, high },
                    limits: AuthorityUpdateLimits {
                        batch_size: 2,
                        max_source_bytes: MAX_INPUT_BYTES,
                    },
                    max_image_bytes: DEFAULT_IMAGE_BYTES,
                    replace_source: false,
                    allow_coverage_transition: false,
                },
                || {
                    mutations::from_mutations(vec![mutations::Mutation::Delete {
                        id: id.to_owned(),
                    }])
                },
            )
            .unwrap()
        };
        let losing = prepare("loser", "garden", 7);
        assert!(!losing.requires_models);
        let winning = prepare("winner", "fast-only", 6);
        let published =
            build_and_publish_update(&cx, &root, &selected, &retained, winning, None, None)
                .await
                .unwrap();
        let winner = published.receipt;
        let authority_after_winner = fs::read(selected.root.join("AUTHORITY")).unwrap();
        let refused =
            build_and_publish_update(&cx, &root, &selected, &retained, losing, None, None)
                .await
                .err()
                .expect("the exact predecessor fence must reject the stale deletion");
        assert_eq!(
            publication_failure(refused.as_ref()).unwrap()["publication"],
            "not_committed"
        );
        assert_eq!(calls(&fast, &quality), before);
        assert_eq!(
            fs::read(selected.root.join("AUTHORITY")).unwrap(),
            authority_after_winner
        );
        assert_eq!(fs::read(&initial.receipt).unwrap(), original_receipt);
        let losing_receipt = Receipt::read(&parent.join("loser.json")).unwrap();
        assert_eq!(
            losing_receipt.recovery_attempt().unwrap().expected,
            retained.retained_snapshot().authority_pair()
        );
        let active = winner.open(&cx, DEFAULT_IMAGE_BYTES).unwrap();
        let ids: BTreeSet<_> = active
            .source_documents(&cx, MAX_INPUT_BYTES)
            .unwrap()
            .into_iter()
            .map(|document| document.id)
            .collect();
        assert_eq!(
            ids,
            BTreeSet::from(["garden".to_owned(), "quality".to_owned()])
        );
        assert_eq!(
            active.metadata().commit_range,
            CommitRange { low: 1, high: 6 }
        );
        assert_eq!(retained.metadata().total_documents, 3);
    });
}

#[test]
fn lexical_sessions_replace_retained_fields_and_refresh_the_fixed_scope() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        for tier in ["full", "partial"] {
            let parent = private_parent();
            let fast = provider(false);
            let quality = provider(true);
            let (_, selected) =
                publish_deletion_fixture(&cx, &parent, &fast, &quality, tier, true).await;
            let root = admit_root(&selected.root).unwrap();
            let retained = Arc::new(
                selected
                    .open_on_root(&cx, &root, DEFAULT_IMAGE_BYTES)
                    .unwrap(),
            );
            let original_source =
                serde_json::to_value(retained.source_documents(&cx, MAX_INPUT_BYTES).unwrap())
                    .unwrap();
            let mut session = AuthoritySession::new(
                &cx,
                root,
                selected.clone(),
                Arc::clone(&retained),
                AuthorityModels::Lexical,
                (10, DEFAULT_IMAGE_BYTES),
                false,
            )
            .unwrap()
            .with_filter(
                &cx,
                Some(Filter::parse(r#"{"metadata":{"group":"keep"}}"#).unwrap()),
                MAX_INPUT_BYTES,
            )
            .unwrap()
            .with_updates(2, MAX_INPUT_BYTES)
            .unwrap();
            let before = calls(&fast, &quality);
            let authority_before = fs::read(selected.root.join("AUTHORITY")).unwrap();
            let replacement = serde_json::json!([
                {"id":"fast-only", "content":"retry retained fast document",
                    "title":"Copperlark", "metadata":{"group":"keep"}},
                {"id":"quality", "content":"retry retained quality document",
                    "title":null, "metadata":{"group":"retired"}}
            ]);
            let request = |label: &str, documents| {
                serde_json::json!({
                    "op":"update", "expected_authority":selected.authority,
                    "work_dir":parent.join(format!("{label}-work")),
                    "new_receipt":parent.join(format!("{label}.json")),
                    "source_low":2, "source_high":8, "documents":documents
                })
            };
            let mut changed_body = replacement.clone();
            changed_body[0]["content"] = serde_json::json!("retry retained fast document ");
            let mut new_id = replacement.clone();
            new_id[0]["id"] = serde_json::json!("new");
            let responses = exchange(
                &cx,
                &mut session,
                &[
                    request("changed-body", changed_body),
                    request("new-id", new_id),
                    serde_json::json!({"query":"retry"}),
                ],
            )
            .await;
            for (label, response) in ["changed-body", "new-id"].into_iter().zip(&responses[1..3]) {
                assert_eq!(
                    response["code"],
                    "lexical_replacement_requires_retained_bodies"
                );
                assert_eq!(response["publication"], "not_committed");
                assert!(!parent.join(format!("{label}-work")).exists());
                assert!(!parent.join(format!("{label}.json")).exists());
            }
            assert_eq!(responses[3]["results"][0]["doc_id"], "quality");
            assert_eq!(
                fs::read(selected.root.join("AUTHORITY")).unwrap(),
                authority_before
            );

            let responses = exchange(
                &cx,
                &mut session,
                &[
                    request("replacement", replacement.clone()),
                    serde_json::json!({"query":"Copperlark"}),
                    serde_json::json!({"query":"retry"}),
                ],
            )
            .await;
            assert_eq!(responses[1]["publication"], "committed");
            assert_eq!(responses[1]["serving"], "activated");
            assert_eq!(
                responses[1]["update_operations"],
                serde_json::json!(["upsert", "delete"])
            );
            assert_eq!(responses[1]["scope"]["eligible_documents"], 1);
            assert_eq!(responses[1]["edited_ids"], 3);
            assert_eq!(responses[2]["results"][0]["doc_id"], "fast-only");
            assert_eq!(responses[3]["results"].as_array().unwrap().len(), 1);
            assert_eq!(responses[3]["results"][0]["doc_id"], "fast-only");
            assert_eq!(calls(&fast, &quality), before);
            assert_eq!(session.receipt.identity, selected.identity);
            assert_eq!(session.receipt.quality_identity, selected.quality_identity);
            assert_eq!(
                session.receipt.quality_documents,
                selected.quality_documents
            );
            assert_eq!(
                session.snapshot.metadata().commit_range,
                CommitRange { low: 2, high: 8 }
            );
            let mut source = session
                .snapshot
                .source_documents(&cx, MAX_INPUT_BYTES)
                .unwrap();
            source.sort_unstable_by(|left, right| left.id.cmp(&right.id));
            assert_eq!(serde_json::to_value(source).unwrap(), replacement);
            assert_eq!(
                serde_json::to_value(retained.source_documents(&cx, MAX_INPUT_BYTES).unwrap())
                    .unwrap(),
                original_source
            );
        }
    });
}

#[test]
fn lexical_sessions_apply_sparse_retained_updates_and_refresh_scope() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        let parent = private_parent();
        let fast = provider(false);
        let quality = provider(true);
        let (_, selected) =
            publish_deletion_fixture(&cx, &parent, &fast, &quality, "partial", true).await;
        let root = admit_root(&selected.root).unwrap();
        let retained = Arc::new(
            selected
                .open_on_root(&cx, &root, DEFAULT_IMAGE_BYTES)
                .unwrap(),
        );
        let mut session = AuthoritySession::new(
            &cx,
            root,
            selected.clone(),
            Arc::clone(&retained),
            AuthorityModels::Lexical,
            (10, DEFAULT_IMAGE_BYTES),
            false,
        )
        .unwrap()
        .with_filter(
            &cx,
            Some(Filter::parse(r#"{"metadata":{"group":"keep"}}"#).unwrap()),
            MAX_INPUT_BYTES,
        )
        .unwrap()
        .with_updates(2, MAX_INPUT_BYTES)
        .unwrap();
        let before = calls(&fast, &quality);
        let responses = exchange(
            &cx,
            &mut session,
            &[
                serde_json::json!({
                    "op":"update", "expected_authority":selected.authority,
                    "work_dir":parent.join("sparse-work"), "new_receipt":parent.join("sparse.json"),
                    "source_low":2, "source_high":8,
                    "changes":[
                        {"op":"upsert", "id":"fast-only", "content":"superseded"},
                        {"op":"upsert", "id":"fast-only", "content":"retry retained fast document",
                         "title":"Copperlark", "metadata":{"group":"keep"}},
                        {"op":"delete", "id":"garden"}
                    ]
                }),
                serde_json::json!({"query":"Copperlark"}),
            ],
        )
        .await;
        assert_eq!(responses[0]["upsert_requires_retained_body"], true);
        assert_eq!(responses[1]["publication"], "committed");
        assert_eq!(responses[1]["edited_ids"], 2);
        assert_eq!(responses[1]["scope"]["eligible_documents"], 2);
        assert_eq!(responses[2]["results"][0]["doc_id"], "fast-only");
        let next = Receipt::read(&parent.join("sparse.json")).unwrap();
        let reopened = next.open(&cx, DEFAULT_IMAGE_BYTES).unwrap();
        assert_eq!(
            reopened.partial_quality_document_ids(&cx).unwrap(),
            ["quality"]
        );
        let old = retained.source_documents(&cx, MAX_INPUT_BYTES).unwrap();
        let current = reopened.source_documents(&cx, MAX_INPUT_BYTES).unwrap();
        assert_eq!(current.len(), 2);
        let unchanged = |docs: &[IndexableDocument]| {
            serde_json::to_value(docs.iter().find(|doc| doc.id == "quality").unwrap()).unwrap()
        };
        assert_eq!(unchanged(&current), unchanged(&old));
        assert!(old.iter().any(|document| document.id == "garden"));
        assert_eq!(next.identity, selected.identity);
        assert_eq!(next.quality_identity, selected.quality_identity);
        assert_eq!(calls(&fast, &quality), before);
    });
}

#[test]
fn lexical_sessions_delete_full_and_partial_cohorts_without_models_and_keep_their_scope() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        for tier in ["full", "partial"] {
            let parent = private_parent();
            let fast = provider(false);
            let quality = provider(true);
            let (_, selected) =
                publish_deletion_fixture(&cx, &parent, &fast, &quality, tier, true).await;
            let root = admit_root(&selected.root).unwrap();
            let retained = Arc::new(
                selected
                    .open_on_root(&cx, &root, DEFAULT_IMAGE_BYTES)
                    .unwrap(),
            );
            let mut session = AuthoritySession::new(
                &cx,
                root,
                selected.clone(),
                Arc::clone(&retained),
                AuthorityModels::Lexical,
                (10, DEFAULT_IMAGE_BYTES),
                false,
            )
            .unwrap()
            .with_filter(
                &cx,
                Some(Filter::parse(r#"{"ids":["quality","garden"]}"#).unwrap()),
                MAX_INPUT_BYTES,
            )
            .unwrap()
            .with_updates(2, MAX_INPUT_BYTES)
            .unwrap();
            let before = calls(&fast, &quality);
            let authority_before = fs::read(selected.root.join("AUTHORITY")).unwrap();
            let rejected_work = parent.join("upsert-work");
            let rejected_receipt = parent.join("upsert.json");
            let responses = exchange(
                &cx,
                &mut session,
                &[
                    serde_json::json!({"query":"garden"}),
                    serde_json::json!({
                        "op":"update", "expected_authority":selected.authority,
                        "work_dir":rejected_work, "new_receipt":rejected_receipt,
                        "source_low":2, "source_high":8,
                        "changes":[
                            {"op":"delete","id":"garden"},
                            {"op":"upsert","id":"garden","content":"retry final upsert"}
                        ]
                    }),
                    serde_json::json!({"query":"retry"}),
                ],
            )
            .await;
            assert_eq!(responses[0]["updates_enabled"], true);
            assert_eq!(
                responses[0]["update_operations"],
                serde_json::json!(["upsert", "delete"])
            );
            assert_eq!(
                responses[0]["coverage_transition_enabled"],
                tier == "partial"
            );
            assert_eq!(responses[1]["results"][0]["doc_id"], "garden");
            assert_eq!(responses[2]["event"], "failed");
            assert_eq!(
                responses[2]["code"],
                "lexical_upsert_requires_retained_body"
            );
            assert_eq!(responses[3]["results"][0]["doc_id"], "quality");
            assert!(!rejected_work.exists());
            assert!(!rejected_receipt.exists());
            assert_eq!(calls(&fast, &quality), before);
            assert_eq!(
                fs::read(selected.root.join("AUTHORITY")).unwrap(),
                authority_before
            );

            let next_path = parent.join("deleted.json");
            let responses = exchange(
                &cx,
                &mut session,
                &[
                    serde_json::json!({
                        "op":"update", "expected_authority":selected.authority,
                        "work_dir":parent.join("delete-work"), "new_receipt":next_path,
                        "source_low":2, "source_high":8,
                        "changes":[
                            {"op":"upsert","id":"garden","content":"superseded without inference"},
                            {"op":"delete","id":"garden"}
                        ]
                    }),
                    serde_json::json!({"query":"garden"}),
                    serde_json::json!({"query":"retry"}),
                    serde_json::json!({"query":"retry", "mode":"quality"}),
                ],
            )
            .await;
            assert_eq!(responses[1]["event"], "updated");
            assert_eq!(responses[1]["publication"], "committed");
            assert_eq!(
                responses[1]["update_operations"],
                serde_json::json!(["upsert", "delete"])
            );
            assert_eq!(responses[1]["scope"]["eligible_documents"], 1);
            assert!(responses[2]["results"].as_array().unwrap().is_empty());
            assert_eq!(responses[3]["results"][0]["doc_id"], "quality");
            assert_eq!(responses[3]["results"].as_array().unwrap().len(), 1);
            assert_eq!(responses[4]["code"], "semantic_search_disabled");
            assert_eq!(calls(&fast, &quality), before);
            assert_eq!(session.scope.as_ref().unwrap().len(), 1);
            let next = Receipt::read(&next_path).unwrap();
            assert_eq!(session.receipt.authority, next.authority);
            assert_eq!(
                next.topology(),
                if tier == "partial" {
                    NativeGenerationTopology::PartialQuality {
                        quality_documents: 1,
                        total_documents: 2,
                        coverage_ppm: 500_000,
                    }
                } else {
                    selected.topology()
                }
            );
            assert_eq!(next.identity, selected.identity);
            assert_eq!(next.quality_identity, selected.quality_identity);
            let reopened = next.open(&cx, DEFAULT_IMAGE_BYTES).unwrap();
            assert_eq!(reopened.metadata().total_documents, 2);
            assert_eq!(
                retained
                    .search_lexical_text(&cx, "garden", 10)
                    .await
                    .unwrap()[0]
                    .doc_id,
                "garden"
            );
            let stale_work = parent.join("stale-work");
            let stale_receipt = parent.join("stale.json");
            let responses = exchange(
                &cx,
                &mut session,
                &[
                    serde_json::json!({
                        "op":"update", "expected_authority":selected.authority,
                        "work_dir":stale_work, "new_receipt":stale_receipt,
                        "source_low":2, "source_high":9,
                        "changes":[{"op":"delete", "id":"quality"}]
                    }),
                    serde_json::json!({"query":"retry"}),
                ],
            )
            .await;
            assert_eq!(responses[1]["code"], "stale_expected_authority");
            assert_eq!(responses[2]["results"][0]["doc_id"], "quality");
            assert_eq!(session.receipt.authority, next.authority);
            assert!(!stale_work.exists());
            assert!(!stale_receipt.exists());
            assert_eq!(calls(&fast, &quality), before);
        }
    });
}
