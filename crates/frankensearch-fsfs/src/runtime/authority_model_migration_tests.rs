//! Exercise installed model replacement against real immutable authorities.

use super::*;

fn migration_runtime(fixture: &Fixture) -> FsfsRuntime {
    let mut runtime = fixture.runtime(None, "unused", 4);
    runtime.cli_input = CliInput {
        command: CliCommand::Index,
        migrate_model: true,
        authority_receipt: Some(fixture.receipt_path.clone()),
        authority_work_dir: Some(fixture.parent.path().join("migration-work")),
        authority_output_receipt: Some(fixture.parent.path().join("migrated.json")),
        format: OutputFormat::Json,
        ..CliInput::default()
    };
    runtime.config.indexing.embedding_batch_size = 1;
    runtime
}

fn replacement(tier: EmbedderTierTag) -> Arc<Producer> {
    let mut provider = Producer::new(tier);
    // Equal dimensions and even identical output values do not authorize reuse.
    provider
        .identity
        .producer
        .implementation_revision
        .push_str("-next");
    provider.identity.validate().unwrap();
    Arc::new(provider)
}

fn doctor_runtime(fixture: &Fixture) -> FsfsRuntime {
    let mut runtime = fixture.runtime(None, "unused", 4);
    runtime.cli_input = CliInput {
        command: CliCommand::Doctor,
        authority_check_models: true,
        authority_receipt: Some(fixture.receipt_path.clone()),
        authority_max_image_bytes: Some(IMAGE_BUDGET),
        authority_max_source_bytes: Some(8192),
        format: OutputFormat::Json,
        ..CliInput::default()
    };
    runtime
}

#[test]
fn authority_doctor_binds_migration_to_the_checked_partial_producers() {
    run_test_with_cx(|cx| async move {
        let fixture = Fixture::new(&cx, Topology::Partial).await;
        let before = fs::read(fixture.root_path.join("AUTHORITY")).unwrap();
        let mut runtime = doctor_runtime(&fixture);
        let quality = replacement(EmbedderTierTag::Quality);
        let mut output = Vec::new();
        let load = |tier| {
            let model: Arc<dyn Embedder> = match tier {
                EmbedderTierTag::Fast => fixture.fast.clone(),
                EmbedderTierTag::Quality => quality.clone(),
            };
            ready(Ok(model))
        };
        runtime
            .run_authority_diagnostics_with_loader(&cx, &mut output, load)
            .await
            .unwrap();
        let report = payload(&output);
        assert_eq!(report["model_execution"], "loader_only");
        let check = &report["model_check"];
        assert_eq!(check["tiers"][0]["comparison"], "unchanged");
        assert_eq!(check["tiers"][0]["documents"], 4);
        assert_eq!(check["tiers"][1]["comparison"], "reembed");
        assert_eq!(check["tiers"][1]["documents"], 1);
        assert_eq!(
            check["tiers"][1]["reason_code"],
            "recovery.state.identity_mismatch"
        );
        assert_eq!(check["migration_sha256"].as_str().unwrap().len(), 64);
        assert!(
            !report
                .to_string()
                .contains(fixture.parent.path().to_str().unwrap())
        );
        let args: Vec<String> = serde_json::from_value(check["argv_template"].clone()).unwrap();
        assert_eq!(args[0], "fsfs");
        runtime.cli_input.format = OutputFormat::Table;
        output.clear();
        runtime
            .run_authority_diagnostics_with_loader(&cx, &mut output, load)
            .await
            .unwrap();
        assert!(String::from_utf8(output).unwrap().contains(&args.join(" ")));
        let work = fixture.parent.path().join("checked-work");
        let next = fixture.parent.path().join("checked.json");
        let argv = args.iter().skip(1).map(|value| match value.as_str() {
            "CURRENT_RECEIPT" => fixture.receipt_path.to_str().unwrap(),
            "NEW_WORK_DIR" => work.to_str().unwrap(),
            "NEW_RECEIPT" => next.to_str().unwrap(),
            argument => argument,
        });
        runtime.cli_input = crate::adapters::cli::parse_cli_args(argv).unwrap();
        assert_eq!(runtime.cli_input.authority_max_source_bytes, Some(8192));
        assert_eq!(
            runtime.cli_input.authority_max_image_bytes,
            Some(IMAGE_BUDGET)
        );
        runtime.cli_input.format = OutputFormat::Json;
        let mut output = Vec::new();
        let different_fast = replacement(EmbedderTierTag::Fast);
        let error = runtime
            .migrate_authority_with_loader(&cx, &mut output, |tier| {
                let model: Arc<dyn Embedder> = match tier {
                    EmbedderTierTag::Fast => different_fast.clone(),
                    EmbedderTierTag::Quality => quality.clone(),
                };
                ready(Ok(model))
            })
            .await
            .unwrap_err();
        assert!(matches!(error, SearchError::InvalidConfig { .. }));
        assert!(output.is_empty() && !work.exists() && !next.exists());
        assert_eq!(
            fs::read(fixture.root_path.join("AUTHORITY")).unwrap(),
            before
        );
        assert_eq!(
            (
                fixture.fast.calls(),
                different_fast.calls(),
                quality.calls()
            ),
            (0, 0, 0)
        );
        runtime
            .migrate_authority_with_loader(&cx, &mut output, load)
            .await
            .unwrap();
        let result = payload(&output);
        assert_eq!(result["migration_sha256"], check["migration_sha256"]);
        assert_eq!(result["fast_vectors_reused"], 4);
        assert_eq!(result["quality_vectors_rebuilt"], 1);
        assert_eq!((fixture.fast.calls(), quality.calls()), (0, 1));
        NativeGenerationReceipt::read(&next)
            .unwrap()
            .open(&cx, IMAGE_BUDGET)
            .unwrap();
    });
}

#[test]
fn authority_doctor_rejects_selection_drift_during_and_after_preview() {
    run_test_with_cx(|cx| async move {
        let fixture = Fixture::new(&cx, Topology::Fast).await;
        let previous = fixture.receipt.open(&cx, IMAGE_BUDGET).unwrap();
        let runtime = doctor_runtime(&fixture);
        let fast = replacement(EmbedderTierTag::Fast);
        let load = |tier| {
            assert_eq!(tier, EmbedderTierTag::Fast);
            ready(Ok(fast.clone() as Arc<dyn Embedder>))
        };
        let mut output = Vec::new();
        runtime
            .run_authority_diagnostics_with_loader(&cx, &mut output, load)
            .await
            .unwrap();
        let digest = payload(&output)["model_check"]["migration_sha256"]
            .as_str()
            .unwrap()
            .to_owned();
        output.clear();
        let winner = build(
            &cx,
            &fixture.parent.path().join("winner-work"),
            Topology::Fast,
            2,
            (&fixture.fast, &fixture.quality),
            documents("winner"),
        )
        .await;
        let winner_path = fixture.parent.path().join("winner.json");
        let mut published = None;
        let result = runtime
            .run_authority_diagnostics_with_loader(&cx, &mut output, |tier| {
                published = Some(publish(
                    &cx,
                    &fixture.root,
                    &fixture.root_path,
                    &winner_path,
                    &winner,
                    Topology::Fast,
                    Some(&previous),
                    0x98,
                ));
                load(tier)
            })
            .await;
        assert!(result.is_err() && output.is_empty());
        let mut migrate = migration_runtime(&fixture);
        migrate.cli_input.authority_receipt = Some(winner_path);
        migrate.cli_input.authority_migration_sha256 = Some(digest);
        let error = migrate
            .migrate_authority_with_loader(&cx, &mut output, load)
            .await
            .unwrap_err();
        assert!(matches!(error, SearchError::InvalidConfig { .. }));
        assert!(output.is_empty());
        assert_eq!(fast.calls(), 0);
        assert!(!migrate.cli_input.authority_work_dir.unwrap().exists());
        published.unwrap().open(&cx, IMAGE_BUDGET).unwrap();
    });
}

#[test]
fn authority_doctor_withholds_unnecessary_or_unsafe_model_commands() {
    run_test_with_cx(|cx| async move {
        let fixture = Fixture::new(&cx, Topology::Quality).await;
        let before = fs::read(fixture.root_path.join("AUTHORITY")).unwrap();
        for case in [
            "unchanged",
            "input_changed",
            "unavailable",
            "budget",
            "cancel",
        ] {
            let mut runtime = doctor_runtime(&fixture);
            if case == "budget" {
                runtime.cli_input.authority_max_source_bytes = Some(1);
            }
            let mut loads = 0;
            let mut output = Vec::new();
            let result = runtime
                .run_authority_diagnostics_with_loader(&cx, &mut output, |tier| {
                    loads += 1;
                    assert_eq!(tier, EmbedderTierTag::Quality);
                    let mut model = Producer::new(tier);
                    match case {
                        "input_changed" => {
                            model.identity.input.canonicalization.push_str("-changed");
                            model.identity.space.input_contract_fingerprint =
                                model.identity.input.fingerprint();
                            model.identity.producer.space_fingerprint =
                                model.identity.space.fingerprint();
                            model.identity.validate().unwrap();
                        }
                        "unavailable" => {
                            return ready(Err(SearchError::EmbedderUnavailable {
                                model: "secret-model".into(),
                                reason: "secret-details\nattack".into(),
                            }));
                        }
                        "cancel" => {
                            return ready(Err(SearchError::Cancelled {
                                phase: "probe".into(),
                                reason: "interrupted".into(),
                            }));
                        }
                        _ => {}
                    }
                    ready(Ok(Arc::new(model) as Arc<dyn Embedder>))
                })
                .await;
            assert_eq!(loads, i32::from(case != "budget"));
            if matches!(case, "budget" | "cancel") {
                assert!(result.is_err() && output.is_empty());
                continue;
            }
            result.unwrap();
            let report = payload(&output);
            let check = &report["model_check"];
            assert_eq!(check["tiers"].as_array().unwrap().len(), 1);
            assert_eq!(check["tiers"][0]["comparison"], case);
            assert!(check.get("argv_template").is_none());
            assert!(check.get("migration_sha256").is_none());
            assert!(!report.to_string().contains("secret-"));
        }
        assert_eq!(
            fs::read(fixture.root_path.join("AUTHORITY")).unwrap(),
            before
        );
    });
}

#[test]
fn authority_migration_reuses_only_unchanged_tiers_and_reopens_exact_source() {
    run_test_with_cx(|cx| async move {
        for (topology, change_fast, change_quality, fast_calls, quality_calls) in [
            (Topology::Fast, true, false, 4, 0),
            (Topology::Quality, false, true, 0, 4),
            (Topology::Full, false, true, 0, 4),
            (Topology::Full, true, false, 4, 0),
            (Topology::Partial, true, true, 4, 1),
            (Topology::Partial, false, true, 0, 1),
        ] {
            let fixture = Fixture::new(&cx, topology).await;
            let retained = fixture.receipt.open(&cx, IMAGE_BUDGET).unwrap();
            let runtime = migration_runtime(&fixture);
            let fast = if change_fast {
                replacement(EmbedderTierTag::Fast)
            } else {
                fixture.fast.clone()
            };
            let quality = if change_quality {
                replacement(EmbedderTierTag::Quality)
            } else {
                fixture.quality.clone()
            };
            let mut output = Vec::new();
            let mut loads = Vec::new();
            runtime
                .migrate_authority_with_loader(&cx, &mut output, |tier| {
                    loads.push(tier);
                    let provider: Arc<dyn Embedder> = match tier {
                        EmbedderTierTag::Fast => fast.clone(),
                        EmbedderTierTag::Quality => quality.clone(),
                    };
                    ready(Ok(provider))
                })
                .await
                .unwrap();
            let mut expected = vec![fixture.receipt.tier];
            if fixture.receipt.quality_identity.is_some() {
                expected.push(EmbedderTierTag::Quality);
            }
            assert_eq!(loads, expected);
            assert_eq!((fast.calls(), quality.calls()), (fast_calls, quality_calls));
            let report = payload(&output);
            assert_eq!(report["operation"], "migrate-model");
            assert_eq!(report["publication"], "committed");
            assert_eq!(report["fast_vectors_rebuilt"], fast_calls);
            assert_eq!(report["quality_vectors_rebuilt"], quality_calls);
            let next = NativeGenerationReceipt::read(
                runtime.cli_input.authority_output_receipt.as_ref().unwrap(),
            )
            .unwrap();
            let opened = next.open(&cx, IMAGE_BUDGET).unwrap();
            assert_eq!(next.topology(), fixture.receipt.topology());
            assert_eq!(
                next.generation.sequence,
                fixture.receipt.generation.sequence + 1
            );
            assert_eq!(
                opened.authority().sequence,
                retained.authority().sequence + 1
            );
            assert_eq!(
                opened.metadata().commit_range,
                retained.metadata().commit_range
            );
            assert_eq!(
                opened.retained_snapshot().manifest().components().lexical,
                retained.retained_snapshot().manifest().components().lexical
            );
            assert_eq!(
                serde_json::to_value(opened.source_documents(&cx, IMAGE_BUDGET).unwrap()).unwrap(),
                serde_json::to_value(retained.source_documents(&cx, IMAGE_BUDGET).unwrap())
                    .unwrap()
            );
            if matches!(topology, Topology::Partial) {
                assert_eq!(
                    opened.partial_quality_document_ids(&cx).unwrap(),
                    retained.partial_quality_document_ids(&cx).unwrap()
                );
            }
            if matches!(topology, Topology::Quality) {
                opened
                    .search_quality_text(&cx, quality.as_ref(), "semantic-query", 4)
                    .await
                    .unwrap();
                assert!(
                    opened
                        .search_quality_text(&cx, fixture.quality.as_ref(), "semantic-query", 4)
                        .await
                        .is_err()
                );
                retained
                    .search_quality_text(&cx, fixture.quality.as_ref(), "semantic-query", 4)
                    .await
                    .unwrap();
            } else {
                opened
                    .search_text(&cx, fast.as_ref(), "semantic-query", 4)
                    .await
                    .unwrap();
                if change_fast {
                    assert!(
                        opened
                            .search_text(&cx, fixture.fast.as_ref(), "semantic-query", 4)
                            .await
                            .is_err()
                    );
                }
                retained
                    .search_text(&cx, fixture.fast.as_ref(), "semantic-query", 4)
                    .await
                    .unwrap();
            }
        }
    });
}

#[test]
fn authority_migration_refusals_do_not_stage_or_publish() {
    run_test_with_cx(|cx| async move {
        let fixture = Fixture::new(&cx, Topology::Full).await;
        let before = fs::read(fixture.root_path.join("AUTHORITY")).unwrap();
        for case in [
            "unchanged",
            "input",
            "budget",
            "quality-disabled",
            "missing",
        ] {
            let mut runtime = migration_runtime(&fixture);
            let mut fast = Producer::new(EmbedderTierTag::Fast);
            match case {
                "input" => {
                    fast.identity.input.canonicalization.push_str("-different");
                    fast.identity.space.input_contract_fingerprint =
                        fast.identity.input.fingerprint();
                    fast.identity.producer.space_fingerprint = fast.identity.space.fingerprint();
                    fast.identity.validate().unwrap();
                }
                "budget" => runtime.cli_input.authority_max_source_bytes = Some(1),
                "quality-disabled" => runtime.config.search.fast_only = true,
                _ => {}
            }
            let fast = Arc::new(fast);
            let mut output = Vec::new();
            let mut loads = 0;
            let result = runtime
                .migrate_authority_with_loader(&cx, &mut output, |tier| {
                    loads += 1;
                    let provider: Arc<dyn Embedder> = match tier {
                        EmbedderTierTag::Fast => fast.clone(),
                        EmbedderTierTag::Quality if case == "missing" => {
                            return ready(Err(SearchError::EmbedderUnavailable {
                                model: "quality".into(),
                                reason: "missing".into(),
                            }));
                        }
                        EmbedderTierTag::Quality => fixture.quality.clone(),
                    };
                    ready(Ok(provider))
                })
                .await;
            assert!(result.is_err(), "{case}");
            if matches!(case, "budget" | "quality-disabled") {
                assert_eq!(loads, 0);
            }
            assert_eq!((fast.calls(), fixture.quality.calls()), (0, 0));
            assert!(output.is_empty());
            assert!(!runtime.cli_input.authority_work_dir.unwrap().exists());
            assert!(!runtime.cli_input.authority_output_receipt.unwrap().exists());
            assert_eq!(
                fs::read(fixture.root_path.join("AUTHORITY")).unwrap(),
                before
            );
            fixture.receipt.open(&cx, IMAGE_BUDGET).unwrap();
        }
    });
}

#[test]
fn authority_migration_never_rebases_after_a_concurrent_publication() {
    run_test_with_cx(|cx| async move {
        let fixture = Fixture::new(&cx, Topology::Fast).await;
        let previous = fixture.receipt.open(&cx, IMAGE_BUDGET).unwrap();
        let winner = build(
            &cx,
            &fixture.parent.path().join("winner-work"),
            Topology::Fast,
            2,
            (&fixture.fast, &fixture.quality),
            documents("winner"),
        )
        .await;
        let runtime = migration_runtime(&fixture);
        let mut output = Vec::new();
        let mut published = None;
        let result = runtime
            .migrate_authority_with_loader(&cx, &mut output, |tier| {
                assert_eq!(tier, EmbedderTierTag::Fast);
                published = Some(publish(
                    &cx,
                    &fixture.root,
                    &fixture.root_path,
                    &fixture.parent.path().join("winner.json"),
                    &winner,
                    Topology::Fast,
                    Some(&previous),
                    0x96,
                ));
                ready(Ok(replacement(tier) as Arc<dyn Embedder>))
            })
            .await;
        let error = crate::output_schema::output_error_from(&result.unwrap_err());
        assert_eq!(
            error.authority_publication.unwrap()["publication"],
            "not_committed"
        );
        assert!(output.is_empty());
        let attempt = NativeGenerationReceipt::read(
            runtime.cli_input.authority_output_receipt.as_ref().unwrap(),
        )
        .unwrap();
        assert_eq!(
            attempt.recovery_attempt().unwrap().expected,
            previous.retained_snapshot().authority_pair()
        );
        published.unwrap().open(&cx, IMAGE_BUDGET).unwrap();
    });
}
