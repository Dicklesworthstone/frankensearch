use super::*;

fn replacement(previous: &Provider, label: &str) -> Arc<Provider> {
    let mut identity = previous.identity.clone();
    identity.producer.implementation_revision = label.to_owned();
    identity.validate().unwrap();
    Arc::new(Provider {
        identity,
        calls: AtomicUsize::new(0),
    })
}

fn options(parent: &Path, predecessor: &Path, label: &str) -> Options {
    let mut options = parse(&retained_rebuild_arguments()).unwrap().unwrap();
    options.from_receipt = Some(predecessor.to_path_buf());
    options.work = Some(parent.join(format!("{label}-work")));
    options.receipt = parent.join(format!("{label}.json"));
    options
}

fn fresh_options(parent: &Path, predecessor: &Path, label: &str, input: &Path) -> Options {
    let mut arguments = rebuild_arguments();
    arguments.extend(["--max-source-bytes", "4096"]);
    let mut options = parse(&arguments).unwrap().unwrap();
    options.from_receipt = Some(predecessor.to_path_buf());
    options.work = Some(parent.join(format!("{label}-work")));
    options.receipt = parent.join(format!("{label}.json"));
    options.input = Some(input.to_path_buf());
    options.source_low = Some(2);
    options.source_high = Some(8);
    options
}

#[test]
fn partial_fresh_source_rebuild_preserves_independent_persisted_precision() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        let parent = private_parent();
        let root_path = parent.join("root");
        let root = create_root(&root_path).unwrap();
        let fast = provider(false);
        let quality = provider(true);
        let built = NativeIndexBuilder::new(
            parent.join("initial-work"),
            new_generation(1).unwrap(),
            fast.clone(),
        )
        .unwrap()
        .with_fast_storage(NativeBuildPrecision::F16, NativeBuildRetrieval::Exact)
        .with_quality_embedder(quality.clone())
        .unwrap()
        .with_quality_storage(NativeBuildPrecision::F32, NativeBuildRetrieval::Exact)
        .unwrap()
        .add_documents([
            IndexableDocument::new("quality", "retry covered"),
            IndexableDocument::new("old", "retry old"),
        ])
        .build_partial_quality_generation(
            &cx,
            CommitRange { low: 2, high: 7 },
            ["quality".to_owned()],
            DEFAULT_IMAGE_BYTES,
        )
        .await
        .unwrap();
        let receipt_path = parent.join("initial.json");
        let selected = stage_and_publish(
            &cx,
            &root,
            &root_path,
            &receipt_path,
            &built,
            None,
            PublicationOptions::unscoped(DEFAULT_IMAGE_BYTES),
        )
        .unwrap()
        .receipt;
        let input = parent.join("fresh.jsonl");
        fs::write(
            &input,
            concat!(
                "{\"id\":\"quality\",\"content\":\"retry covered\"}\n",
                "{\"id\":\"new\",\"content\":\"retry new\"}\n",
            ),
        )
        .unwrap();
        let rebuild = fresh_options(&parent, &receipt_path, "replaced", &input);
        let before = calls(&fast, &quality);
        rebuild_with_loader(&cx, &rebuild, &mut Vec::new(), |_| {
            Ok(models(&fast, &quality))
        })
        .await
        .unwrap();
        assert_eq!(calls(&fast, &quality), (before.0 + 1, before.1));
        let current = Receipt::read(&rebuild.receipt).unwrap();
        assert_eq!(current.identity, selected.identity);
        assert_eq!(current.quality_identity, selected.quality_identity);
        assert_eq!(
            current.identity.identity.storage.quantization,
            QuantizationFormat::F16
        );
        assert_eq!(
            current
                .quality_identity
                .as_ref()
                .unwrap()
                .identity
                .storage
                .quantization,
            QuantizationFormat::F32
        );
        let reopened = current.open(&cx, DEFAULT_IMAGE_BYTES).unwrap();
        assert_eq!(
            reopened.partial_quality_document_ids(&cx).unwrap(),
            ["quality"]
        );
    });
}

#[test]
fn partial_fresh_source_rebuild_preserves_membership_and_independent_inference() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        for ann in [false, true] {
            for (change_content, change_fast, change_quality) in [
                (false, false, false),
                (true, false, false),
                (false, true, false),
                (false, false, true),
                (false, true, true),
            ] {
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
                let retained = selected.open(&cx, DEFAULT_IMAGE_BYTES).unwrap();
                assert_eq!(calls(&fast, &quality), (3, 2));
                let old_receipt = fs::read(&initial.receipt).unwrap();
                let old_source = retained.source_documents(&cx, MAX_INPUT_BYTES).unwrap();
                let content = if change_content {
                    "retry changed quality content"
                } else {
                    "retry network with quality coverage"
                };
                let input = parent.join("replacement.jsonl");
                let records = [
                    serde_json::json!({"id":"new", "content":"retry newly discovered source"}),
                    serde_json::json!({
                        "id":"quality", "content":content, "title":"Rebuilt covered document",
                        "metadata":{"tenant":"A"},
                    }),
                    serde_json::json!({"id":"fast-only", "content":"retry fallback remains searchable"}),
                ];
                fs::write(
                    &input,
                    records
                        .iter()
                        .map(serde_json::Value::to_string)
                        .collect::<Vec<_>>()
                        .join("\n"),
                )
                .unwrap();
                let next_fast = if change_fast {
                    replacement(&fast, "fresh-partial-fast")
                } else {
                    Arc::clone(&fast)
                };
                let next_quality = if change_quality {
                    replacement(&quality, "fresh-partial-quality")
                } else {
                    Arc::clone(&quality)
                };
                let mut rebuild = fresh_options(&parent, &initial.receipt, "replaced", &input);
                rebuild.migrate_model = change_fast || change_quality;
                // A source replacement can change one graph policy without
                // changing the other tier or adding quality membership.
                rebuild.quality_retrieval = Some(if ann {
                    NativeBuildRetrieval::Exact
                } else {
                    NativeBuildRetrieval::Hnsw {
                        params: HnswParams::default(),
                        seed: 42,
                    }
                });
                let before = calls(&next_fast, &next_quality);
                let mut output = Vec::new();
                rebuild_with_loader(&cx, &rebuild, &mut output, |mode| {
                    assert_eq!(mode, QueryMode::Full);
                    Ok(models(&next_fast, &next_quality))
                })
                .await
                .unwrap();
                assert_eq!(
                    calls(&next_fast, &next_quality),
                    (
                        before.0
                            + if change_fast {
                                3
                            } else {
                                1 + usize::from(change_content)
                            },
                        before.1 + usize::from(change_quality || change_content),
                    ),
                );
                let current = Receipt::read(&rebuild.receipt).unwrap();
                let reopened = current.open(&cx, DEFAULT_IMAGE_BYTES).unwrap();
                assert_eq!(current.schema, PARTIAL_QUALITY_RECEIPT_SCHEMA);
                assert_eq!(current.documents, 3);
                assert_eq!(current.quality_documents, Some(1));
                assert_eq!(current.identity == selected.identity, !change_fast);
                assert_eq!(
                    current.quality_identity == selected.quality_identity,
                    !change_quality
                );
                assert_eq!(
                    reopened.partial_quality_document_ids(&cx).unwrap(),
                    ["quality"]
                );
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
                    rebuild.quality_retrieval
                );
                let actual = reopened.source_documents(&cx, MAX_INPUT_BYTES).unwrap();
                assert_eq!(
                    actual
                        .iter()
                        .map(|document| document.id.as_str())
                        .collect::<BTreeSet<_>>(),
                    BTreeSet::from(["fast-only", "new", "quality"]),
                );
                let covered = actual
                    .iter()
                    .find(|document| document.id == "quality")
                    .unwrap();
                assert_eq!(covered.content, content);
                assert_eq!(covered.title.as_deref(), Some("Rebuilt covered document"));
                assert_eq!(
                    covered.metadata.get("tenant").map(String::as_str),
                    Some("A")
                );
                assert_eq!(fs::read(&initial.receipt).unwrap(), old_receipt);
                assert_eq!(
                    serde_json::to_value(retained.source_documents(&cx, MAX_INPUT_BYTES).unwrap())
                        .unwrap(),
                    serde_json::to_value(old_source).unwrap(),
                );
                let report = &frames(&output)[0];
                assert_eq!(report["source"], "input");
                assert_eq!(report["event"], "rebuilt");
                assert_eq!(report["model_migrated"], change_fast || change_quality);
                output.clear();
                let search = partial_search_options(&rebuild.receipt, Some(QueryMode::Partial));
                search_with_loader(&cx, &search, &mut output, |tier| {
                    Ok(if tier == EmbedderTierTag::Fast {
                        next_fast.clone()
                    } else {
                        next_quality.clone()
                    })
                })
                .await
                .unwrap();
                let phases = frames(&output);
                assert_eq!(phases[1]["phase"], "refined");
                assert_eq!(phases[1]["quality_coverage"]["quality_documents"], 1);
                let hits = phases[1]["results"].as_array().unwrap();
                assert_eq!(hits.len(), 3);
                assert!(hits.iter().all(|hit| hit["doc_id"] != "garden"));
                assert!(
                    !retained
                        .search_text(&cx, fast.as_ref(), "retry", 3)
                        .await
                        .unwrap()
                        .is_empty()
                );
            }
        }
    });
}

#[test]
fn partial_fresh_source_rebuild_refuses_invalid_source_coverage_and_identity_before_inference() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        let parent = private_parent();
        let fast = provider(false);
        let quality = provider(true);
        let (initial, selected) = publish_partial_cli(&cx, &parent, &fast, &quality, false).await;
        let incumbent = selected.open(&cx, DEFAULT_IMAGE_BYTES).unwrap();
        let incumbent_cut = &incumbent.metadata().commit_range;
        let authority = fs::read(selected.root.join("AUTHORITY")).unwrap();
        for (label, text) in [
            ("empty", ""),
            ("complete", "{\"id\":\"quality\",\"content\":\"retry\"}\n"),
            ("no-quality", "{\"id\":\"new\",\"content\":\"retry\"}\n"),
            (
                "duplicate",
                "{\"id\":\"quality\",\"content\":\"retry\"}\n{\"id\":\"quality\",\"content\":\"retry changed\"}\n",
            ),
            ("malformed", "{\"id\":\"quality\"}\n"),
        ] {
            let input = parent.join(format!("{label}-input.jsonl"));
            fs::write(&input, text).unwrap();
            let rebuild = fresh_options(&parent, &initial.receipt, label, &input);
            let mut output = Vec::new();
            assert!(
                rebuild_with_loader(&cx, &rebuild, &mut output, |_| {
                    panic!("invalid replacement inventory must refuse before loading models")
                })
                .await
                .is_err(),
                "{label}"
            );
            assert!(output.is_empty());
            assert!(!rebuild.work.as_ref().unwrap().exists());
            assert!(!rebuild.receipt.exists());
        }
        let input = parent.join("valid-input.jsonl");
        fs::write(
            &input,
            concat!(
                "{\"id\":\"quality\",\"content\":\"retry\"}\n",
                "{\"id\":\"new\",\"content\":\"retry new\"}\n",
            ),
        )
        .unwrap();
        let backward_error = "a successor cannot move either source checkpoint boundary backward";
        for (label, expected_error) in [
            ("backward-low", backward_error),
            ("backward-high", backward_error),
            ("budget", "stored-payload-limit"),
            ("query", "partial_quality_rebuild_query_requires_retained_source"),
        ] {
            let mut rebuild = fresh_options(&parent, &initial.receipt, label, &input);
            match label {
                "backward-low" => {
                    rebuild.source_low = Some(incumbent_cut.low.checked_sub(1).unwrap());
                    rebuild.source_high = Some(incumbent_cut.high);
                }
                "backward-high" => {
                    rebuild.source_low = Some(incumbent_cut.low);
                    rebuild.source_high = Some(incumbent_cut.high.checked_sub(1).unwrap());
                }
                "budget" => rebuild.max_source_bytes = 1,
                "query" => {
                    rebuild.migrate_model = true;
                    rebuild.query = Some("retry".to_owned());
                    rebuild.mode = Some(QueryMode::Partial);
                    rebuild.rollback_receipt = Some(parent.join("unused-rollback.json"));
                    rebuild.input = Some(parent.join("unread-query-input.jsonl"));
                }
                _ => unreachable!(),
            }
            let mut output = Vec::new();
            let error = rebuild_with_loader(&cx, &rebuild, &mut output, |_| {
                panic!("{label}: source or replay preflight must precede model loading")
            })
            .await
            .unwrap_err();
            assert!(error.to_string().contains(expected_error), "{label}: {error}");
            assert!(output.is_empty());
            assert!(!rebuild.work.as_ref().unwrap().exists());
            assert!(!rebuild.receipt.exists());
        }
        for quality_tier in [false, true] {
            for change_input in [false, true] {
                let label = format!("identity-{quality_tier}-{change_input}");
                let previous = if quality_tier { &quality } else { &fast };
                let mut identity = previous.identity.clone();
                identity.producer.implementation_revision = label.clone();
                if change_input {
                    identity.input.canonicalization.push_str("-changed-input");
                    identity.space.input_contract_fingerprint = identity.input.fingerprint();
                    identity.producer.space_fingerprint = identity.space.fingerprint();
                }
                identity.validate().unwrap();
                let changed = Arc::new(Provider {
                    identity,
                    calls: AtomicUsize::new(0),
                });
                let mut rebuild = fresh_options(&parent, &initial.receipt, &label, &input);
                rebuild.migrate_model = change_input;
                let mut output = Vec::new();
                let error = rebuild_with_loader(&cx, &rebuild, &mut output, |_| {
                    Ok(if quality_tier {
                        models(&fast, &changed)
                    } else {
                        models(&changed, &quality)
                    })
                })
                .await
                .unwrap_err();
                assert!(error.to_string().contains(if change_input {
                    "prepared-input contract"
                } else {
                    "requires --migrate-model"
                }));
                assert_eq!(changed.calls.load(Ordering::Relaxed), 0);
                assert!(output.is_empty());
                assert!(!rebuild.work.as_ref().unwrap().exists());
                assert!(!rebuild.receipt.exists());
            }
        }
        assert_eq!(calls(&fast, &quality), (3, 1));
        assert_eq!(
            fs::read(selected.root.join("AUTHORITY")).unwrap(),
            authority
        );
        selected.open(&cx, DEFAULT_IMAGE_BYTES).unwrap();
    });
}

#[test]
fn partial_fresh_source_rebuild_authenticates_exact_source_and_quality_ids() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        let parent = private_parent();
        let fast = provider(false);
        let quality = provider(true);
        let (_, selected) = publish_partial_cli(&cx, &parent, &fast, &quality, false).await;
        let retained = selected.open(&cx, DEFAULT_IMAGE_BYTES).unwrap();
        let source = vec![
            IndexableDocument::new("quality", "retry covered"),
            IndexableDocument::new("new", "retry new"),
        ];
        let expected = PartialSourceRebuild::prepare(&cx, &retained, &source).unwrap();
        for (label, replacement_id, covered, error) in [
            (
                "wrong-source",
                "foreign",
                "quality",
                "partial_quality_rebuild_source_mismatch",
            ),
            (
                "wrong-subset",
                "new",
                "new",
                "partial_quality_rebuild_coverage_mismatch",
            ),
        ] {
            let built = NativeIndexBuilder::new(
                parent.join(label),
                new_generation(2).unwrap(),
                fast.clone(),
            )
            .unwrap()
            .with_quality_embedder(quality.clone())
            .unwrap()
            .add_documents([
                IndexableDocument::new("quality", "retry covered"),
                IndexableDocument::new(replacement_id, "retry new"),
            ])
            .build_partial_quality_generation(
                &cx,
                CommitRange { low: 2, high: 8 },
                [covered.to_owned()],
                DEFAULT_IMAGE_BYTES,
            )
            .await
            .unwrap();
            assert!(
                prepare_partial_quality_source_rebuild(
                    &cx,
                    &built,
                    &retained,
                    &expected,
                    DEFAULT_IMAGE_BYTES
                )
                .err()
                .expect("unrelated source or coverage must refuse")
                .to_string()
                .contains(error)
            );
        }
        selected.open(&cx, DEFAULT_IMAGE_BYTES).unwrap();
    });
}

#[test]
fn mixed_retrieval_index_and_rebuild_reopen_and_search_partial_coverage() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        let parent = private_parent();
        let fast = provider(false);
        let quality = provider(true);
        let mut index_args = index_arguments();
        let tier = index_args
            .iter()
            .position(|value| *value == "fast")
            .unwrap();
        index_args[tier] = "partial";
        index_args.extend([
            "--quality-ids",
            r#"["quality"]"#,
            "--retrieval",
            "hnsw",
            "--quality-retrieval",
            "exact",
        ]);
        let mut initial = parse(&index_args).unwrap().unwrap();
        let fixture = partial_index_options(&parent, false);
        initial.root = fixture.root;
        initial.work = fixture.work;
        initial.receipt = fixture.receipt;
        initial.input = fixture.input;
        let mut output = Vec::new();
        index_with_loader(&cx, &initial, &mut output, |_| Ok(models(&fast, &quality)))
            .await
            .unwrap();
        let report: serde_json::Value = serde_json::from_slice(&output).unwrap();
        assert_eq!(report["retrieval"], "mixed");
        assert_eq!(
            report["retrieval_by_tier"],
            serde_json::json!({"fast":"hnsw","quality":"exact"})
        );
        let original = Receipt::read(&initial.receipt)
            .unwrap()
            .open(&cx, DEFAULT_IMAGE_BYTES)
            .unwrap();
        let graph = original.retrieval_configuration();
        assert!(matches!(graph, NativeBuildRetrieval::Hnsw { .. }));
        assert_eq!(
            original.quality_retrieval_configuration(),
            Some(NativeBuildRetrieval::Exact)
        );

        let mut rebuild_args = retained_rebuild_arguments();
        rebuild_args.extend(["--retrieval", "exact", "--quality-retrieval", "hnsw"]);
        let mut rebuild = parse(&rebuild_args).unwrap().unwrap();
        rebuild.work = Some(parent.join("reverse-work"));
        rebuild.from_receipt = Some(initial.receipt);
        rebuild.receipt = parent.join("reverse.json");
        let before = calls(&fast, &quality);
        output.clear();
        rebuild_with_loader(&cx, &rebuild, &mut output, |_| Ok(models(&fast, &quality)))
            .await
            .unwrap();
        assert_eq!(
            calls(&fast, &quality),
            before,
            "changing graphs reuses partial embeddings"
        );
        let reopened = Receipt::read(&rebuild.receipt)
            .unwrap()
            .open(&cx, DEFAULT_IMAGE_BYTES)
            .unwrap();
        assert_eq!(
            reopened.retrieval_configuration(),
            NativeBuildRetrieval::Exact
        );
        assert_eq!(reopened.quality_retrieval_configuration(), Some(graph));
        assert_eq!(
            reopened.partial_quality_document_ids(&cx).unwrap(),
            ["quality"]
        );
        output.clear();
        let query = partial_search_options(&rebuild.receipt, Some(QueryMode::Partial));
        search_with_loader(&cx, &query, &mut output, |tier| {
            Ok(if tier == EmbedderTierTag::Fast {
                fast.clone()
            } else {
                quality.clone()
            })
        })
        .await
        .unwrap();
        let phases = frames(&output);
        assert_eq!(phases[1]["phase"], "refined");
        assert_eq!(
            phases[1]["retrieval_by_tier"],
            serde_json::json!({"fast":"exact","quality":"hnsw"})
        );
        assert_eq!(phases[1]["results"].as_array().unwrap().len(), 3);
    });
}

#[test]
fn partial_retained_rebuild_migrates_each_producer_without_expanding_coverage() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        for ann in [false, true] {
            for (change_fast, change_quality) in
                [(false, false), (true, false), (false, true), (true, true)]
            {
                let parent = private_parent();
                let fast = provider(false);
                let quality = provider(true);
                let (initial, selected) =
                    publish_partial_cli(&cx, &parent, &fast, &quality, ann).await;
                let retained = selected.open(&cx, DEFAULT_IMAGE_BYTES).unwrap();
                let mut source = retained.source_documents(&cx, MAX_INPUT_BYTES).unwrap();
                source.sort_by(|left, right| left.id.cmp(&right.id));
                let original_receipt = fs::read(&initial.receipt).unwrap();
                fs::rename(
                    initial.input.as_ref().unwrap(),
                    parent.join("archived-input"),
                )
                .unwrap();
                fs::rename(initial.work.as_ref().unwrap(), parent.join("archived-work")).unwrap();
                let next_fast = if change_fast {
                    replacement(&fast, "partial-new-fast")
                } else {
                    Arc::clone(&fast)
                };
                let next_quality = if change_quality {
                    replacement(&quality, "partial-new-quality")
                } else {
                    Arc::clone(&quality)
                };
                let mut rebuild = options(&parent, &initial.receipt, "rebuilt");
                rebuild.migrate_model = change_fast || change_quality;
                // Changing graph policy alone requires no document inference.
                rebuild.retrieval = Some(if ann {
                    NativeBuildRetrieval::Exact
                } else {
                    NativeBuildRetrieval::Hnsw {
                        params: HnswParams::default(),
                        seed: 42,
                    }
                });
                let before = calls(&next_fast, &next_quality);
                let mut output = Vec::new();
                rebuild_with_loader(&cx, &rebuild, &mut output, |mode| {
                    assert_eq!(
                        mode,
                        QueryMode::Full,
                        "both partial producers must be loaded"
                    );
                    Ok(models(&next_fast, &next_quality))
                })
                .await
                .unwrap();
                assert_eq!(
                    calls(&next_fast, &next_quality),
                    (
                        before.0 + if change_fast { 3 } else { 0 },
                        before.1 + usize::from(change_quality),
                    )
                );
                assert_eq!(calls(&fast, &quality), (3, 1));
                let current = Receipt::read(&rebuild.receipt).unwrap();
                let reopened = current.open(&cx, DEFAULT_IMAGE_BYTES).unwrap();
                assert_eq!(current.schema, PARTIAL_QUALITY_RECEIPT_SCHEMA);
                assert_eq!(current.documents, 3);
                assert_eq!(current.quality_documents, Some(1));
                assert_eq!(current.identity == selected.identity, !change_fast);
                assert_eq!(
                    current.quality_identity == selected.quality_identity,
                    !change_quality
                );
                assert_eq!(
                    reopened.partial_quality_document_ids(&cx).unwrap(),
                    ["quality"]
                );
                let mut actual_source = reopened.source_documents(&cx, MAX_INPUT_BYTES).unwrap();
                actual_source.sort_by(|left, right| left.id.cmp(&right.id));
                assert_eq!(
                    serde_json::to_value(actual_source).unwrap(),
                    serde_json::to_value(&source).unwrap(),
                );
                assert_eq!(
                    reopened.metadata().commit_range,
                    retained.metadata().commit_range
                );
                assert_eq!(
                    reopened.retained_snapshot().manifest().components().lexical,
                    retained.retained_snapshot().manifest().components().lexical
                );
                assert_eq!(
                    reopened.retrieval_configuration(),
                    rebuild.build_retrieval(None)
                );
                assert_eq!(
                    reopened.quality_retrieval_configuration(),
                    Some(rebuild.build_retrieval(None))
                );
                assert_eq!(fs::read(&initial.receipt).unwrap(), original_receipt);
                let report: serde_json::Value = serde_json::from_slice(&output).unwrap();
                assert_eq!(report["event"], "rebuilt");
                assert_eq!(report["model_migrated"], change_fast || change_quality);
                assert_eq!(report["selection"]["quality_documents"], 1);
                let query = partial_search_options(&rebuild.receipt, Some(QueryMode::Partial));
                output.clear();
                search_with_loader(&cx, &query, &mut output, |tier| {
                    Ok(match tier {
                        EmbedderTierTag::Fast => next_fast.clone(),
                        EmbedderTierTag::Quality => next_quality.clone(),
                    })
                })
                .await
                .unwrap();
                let response = frames(&output);
                assert_eq!(response.len(), 2);
                assert_eq!(response[1]["phase"], "refined");
                assert_eq!(response[1]["results"].as_array().unwrap().len(), 3);
                assert_eq!(response[1]["quality_coverage"]["quality_documents"], 1);
                assert!(
                    !retained
                        .search_text(&cx, fast.as_ref(), "retry", 3)
                        .await
                        .unwrap()
                        .is_empty()
                );
            }
        }
    });
}

#[test]
fn partial_fresh_source_rebuild_inference_failure_preserves_the_incumbent() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        let parent = private_parent();
        let fast = provider(false);
        let quality = provider(true);
        let (initial, selected) = publish_partial_cli(&cx, &parent, &fast, &quality, false).await;
        let retained = selected.open(&cx, DEFAULT_IMAGE_BYTES).unwrap();
        let authority = fs::read(selected.root.join("AUTHORITY")).unwrap();
        let old_receipt = fs::read(&initial.receipt).unwrap();
        let old_source =
            serde_json::to_value(retained.source_documents(&cx, MAX_INPUT_BYTES).unwrap()).unwrap();
        let input = parent.join("replacement.jsonl");
        fs::write(
            &input,
            concat!(
                "{\"id\":\"quality\",\"content\":\"retry network with quality coverage\"}\n",
                "{\"id\":\"new\",\"content\":\"retry newly discovered source\"}\n",
                "{\"id\":\"fast-only\",\"content\":\"retry fallback remains searchable\"}\n",
            ),
        )
        .unwrap();
        let changed = replacement(&quality, "fresh-partial-quality-failure");
        let failed: Arc<dyn Embedder> = Arc::new(FailingQuality {
            inner: Arc::clone(&changed),
        });
        let mut rebuild = fresh_options(&parent, &initial.receipt, "inference-failure", &input);
        rebuild.migrate_model = true;
        let before = calls(&fast, &quality);
        let mut output = Vec::new();
        let error = rebuild_with_loader(&cx, &rebuild, &mut output, |_| {
            Ok(Models {
                fast: fast.clone(),
                quality: Some(Arc::clone(&failed)),
            })
        })
        .await
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("private-quality-inference-failure"),
            "{error}"
        );
        assert_eq!(
            calls(&fast, &quality),
            (before.0 + 1, before.1),
            "the replacement fast document is embedded before quality inference fails"
        );
        assert_eq!(changed.calls.load(Ordering::Relaxed), 1);
        assert!(output.is_empty());
        assert!(!rebuild.receipt.exists());
        assert_eq!(
            fs::read(selected.root.join("AUTHORITY")).unwrap(),
            authority
        );
        assert_eq!(fs::read(&initial.receipt).unwrap(), old_receipt);
        assert_eq!(
            serde_json::to_value(retained.source_documents(&cx, MAX_INPUT_BYTES).unwrap()).unwrap(),
            old_source,
        );
        let reopened = selected.open(&cx, DEFAULT_IMAGE_BYTES).unwrap();
        assert_eq!(
            serde_json::to_value(reopened.source_documents(&cx, MAX_INPUT_BYTES).unwrap()).unwrap(),
            old_source,
        );
        assert_eq!(
            reopened.partial_quality_document_ids(&cx).unwrap(),
            ["quality"]
        );
        assert!(
            !reopened
                .search_text(&cx, fast.as_ref(), "retry", 3)
                .await
                .unwrap()
                .is_empty()
        );
    });
}

#[test]
fn partial_rebuild_preflight_and_inference_failure_leave_the_incumbent_selected() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        let parent = private_parent();
        let fast = provider(false);
        let quality = provider(true);
        let (initial, selected) = publish_partial_cli(&cx, &parent, &fast, &quality, false).await;
        let authority = fs::read(selected.root.join("AUTHORITY")).unwrap();
        for (case, expected) in [
            ("fresh", "partial_quality_rebuild_requires_partial_coverage"),
            (
                "query",
                "partial_quality_rebuild_query_requires_partial_mode",
            ),
            ("budget", "stored-payload-limit"),
        ] {
            let mut rebuild = options(&parent, &initial.receipt, case);
            match case {
                "fresh" => {
                    rebuild.retained_source = false;
                    rebuild.source_low = Some(2);
                    rebuild.source_high = Some(8);
                    let input = parent.join("no-covered-input");
                    fs::write(&input, "{\"id\":\"new\",\"content\":\"retry\"}\n").unwrap();
                    rebuild.input = Some(input);
                }
                "query" => {
                    rebuild.query = Some("retry".to_owned());
                    rebuild.migrate_model = true;
                    rebuild.rollback_receipt = Some(parent.join("unwritten-rollback.json"));
                }
                "budget" => rebuild.max_source_bytes = 1,
                _ => unreachable!(),
            }
            let mut output = Vec::new();
            let error = rebuild_with_loader(&cx, &rebuild, &mut output, |_| {
                panic!("partial rebuild preflight must precede model loading")
            })
            .await
            .unwrap_err();
            assert!(error.to_string().contains(expected), "{case}: {error}");
            assert!(output.is_empty());
            assert!(!rebuild.work.as_ref().unwrap().exists());
            assert!(!rebuild.receipt.exists());
            assert_eq!(
                fs::read(selected.root.join("AUTHORITY")).unwrap(),
                authority
            );
        }
        let changed = replacement(&quality, "partial-rebuild-changed-quality");
        let denied = options(&parent, &initial.receipt, "no-migration-grant");
        assert!(
            rebuild_with_loader(&cx, &denied, &mut Vec::new(), |_| {
                Ok(models(&fast, &changed))
            })
            .await
            .is_err()
        );
        assert_eq!(changed.calls.load(Ordering::Relaxed), 0);
        assert!(!denied.work.as_ref().unwrap().exists());
        assert!(!denied.receipt.exists());

        let mut failure = options(&parent, &initial.receipt, "inference-failure");
        failure.migrate_model = true;
        let failed: Arc<dyn Embedder> = Arc::new(FailingQuality {
            inner: Arc::clone(&changed),
        });
        assert!(
            rebuild_with_loader(&cx, &failure, &mut Vec::new(), |_| Ok(Models {
                fast: fast.clone(),
                quality: Some(Arc::clone(&failed)),
            }))
            .await
            .is_err()
        );
        assert_eq!(
            fast.calls.load(Ordering::Relaxed),
            3,
            "unchanged fast tier is reused even when quality fails"
        );
        assert_eq!(quality.calls.load(Ordering::Relaxed), 1);
        assert_eq!(changed.calls.load(Ordering::Relaxed), 1);
        assert!(!failure.receipt.exists());
        assert_eq!(
            fs::read(selected.root.join("AUTHORITY")).unwrap(),
            authority
        );
        let reopened = selected.open(&cx, DEFAULT_IMAGE_BYTES).unwrap();
        assert_eq!(
            reopened.partial_quality_document_ids(&cx).unwrap(),
            ["quality"]
        );
        assert!(
            !reopened
                .search_text(&cx, fast.as_ref(), "retry", 3)
                .await
                .unwrap()
                .is_empty()
        );
    });
}

#[test]
fn partial_rebuild_publication_checks_actual_membership_and_fences_stale_candidates() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        let parent = private_parent();
        let fast = provider(false);
        let quality = provider(true);
        let (_, selected) = publish_partial_cli(&cx, &parent, &fast, &quality, false).await;
        let root = admit_root(&selected.root).unwrap();
        let retained = selected
            .open_on_root(&cx, &root, DEFAULT_IMAGE_BYTES)
            .unwrap();
        let authority = fs::read(selected.root.join("AUTHORITY")).unwrap();
        let changed = replacement(&quality, "partial-publish-new-quality");
        let source = retained.metadata().commit_range.clone();
        for (label, covered, alter_source, advance_cut) in [
            ("different-subset", "fast-only", false, false),
            ("different-body", "quality", true, false),
            ("different-checkpoint", "quality", false, true),
        ] {
            let mut documents = retained.source_documents(&cx, MAX_INPUT_BYTES).unwrap();
            if alter_source {
                documents[0]
                    .content
                    .push_str(" changed without source authorization");
            }
            let mut candidate_source = source.clone();
            if advance_cut {
                candidate_source.high += 1;
            }
            let built = NativeIndexBuilder::new(
                parent.join(label),
                new_generation(2).unwrap(),
                fast.clone(),
            )
            .unwrap()
            .with_quality_embedder(changed.clone())
            .unwrap()
            .add_documents(documents)
            .build_partial_quality_generation(
                &cx,
                candidate_source,
                [covered.to_owned()],
                DEFAULT_IMAGE_BYTES,
            )
            .await
            .unwrap();
            assert_eq!(
                built.metadata().total_documents,
                retained.metadata().total_documents
            );
            assert!(
                prepare_partial_quality_rebuild(&cx, &built, &retained, DEFAULT_IMAGE_BYTES)
                    .is_err()
            );
            assert_eq!(
                fs::read(selected.root.join("AUTHORITY")).unwrap(),
                authority
            );
        }

        let candidate = retained
            .begin_partial_quality_model_migration(
                &cx,
                parent.join("stale-work"),
                new_generation(2).unwrap(),
                fast.clone(),
                changed.clone(),
                MAX_INPUT_BYTES,
            )
            .unwrap()
            .build(&cx, source.clone(), DEFAULT_IMAGE_BYTES)
            .await
            .unwrap();
        let prepared =
            prepare_partial_quality_rebuild(&cx, &candidate, &retained, DEFAULT_IMAGE_BYTES)
                .unwrap();
        let winner = retained
            .begin_partial_quality_update(
                &cx,
                parent.join("winning-work"),
                new_generation(2).unwrap(),
                fast.clone(),
                quality.clone(),
                MAX_INPUT_BYTES,
            )
            .unwrap()
            .build(&cx, source, DEFAULT_IMAGE_BYTES)
            .await
            .unwrap();
        let outcome = stage_and_publish(
            &cx,
            &root,
            &selected.root,
            &parent.join("winner.json"),
            &winner,
            Some(&retained),
            PublicationOptions::unscoped(DEFAULT_IMAGE_BYTES),
        )
        .unwrap();
        let winner_authority = fs::read(selected.root.join("AUTHORITY")).unwrap();
        assert!(
            stage_prepared_and_publish(
                &cx,
                &root,
                &selected.root,
                &parent.join("stale.json"),
                &candidate,
                prepared,
                PublicationOptions::unscoped(DEFAULT_IMAGE_BYTES),
            )
            .is_err()
        );
        assert_eq!(
            fs::read(selected.root.join("AUTHORITY")).unwrap(),
            winner_authority
        );
        let reopened = outcome.receipt.open(&cx, DEFAULT_IMAGE_BYTES).unwrap();
        assert_eq!(
            reopened.partial_quality_document_ids(&cx).unwrap(),
            ["quality"]
        );
        assert_eq!(reopened.metadata().embedders, retained.metadata().embedders);
        assert!(
            !retained
                .search_text(&cx, fast.as_ref(), "retry", 3)
                .await
                .unwrap()
                .is_empty()
        );
    });
}
