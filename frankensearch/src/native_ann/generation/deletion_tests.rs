use super::*;

#[test]
fn deletion_guards_refuse_invalid_plans_before_creating_work_or_changing_authority() {
    let parent = update_parent("deletion-guards");
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        let provider = Provider::new();
        let fixture = fixture(&cx, &provider, EmbedderTierTag::Fast).await;
        let root_path = parent.join("root");
        let root = create_root(&root_path);
        let retained = publish_fixture(&cx, &root, &fixture);
        let work = parent.join("must-not-exist");
        let newer = ArtifactGenerationIdentityV1::new(8, [0xe1; 16]).unwrap();
        let authority = fs::read(root_path.join("AUTHORITY")).unwrap();
        let lock = fs::read(root_path.join("LOCK")).unwrap();
        for sequence in [1, 7] {
            assert!(matches!(
                retained.begin_deletion(
                    &cx,
                    &work,
                    ArtifactGenerationIdentityV1::new(sequence, [0xe2; 16]).unwrap(),
                    BUDGET,
                ),
                Err(SearchError::InvalidConfig { field, value, .. })
                    if field == "native_ann.deletion.generation" && value == "not-newer"
            ));
            assert!(!work.exists());
        }
        assert!(retained.begin_deletion(&cx, &work, newer, 0).is_err());
        assert!(!work.exists());
        for source in [
            CommitRange { low: 0, high: 8 },
            CommitRange { low: 1, high: 3 },
            CommitRange { low: 9, high: 8 },
            CommitRange {
                low: 0,
                high: u64::MAX,
            },
        ] {
            let plan = retained
                .begin_deletion(&cx, &work, newer, BUDGET)
                .unwrap()
                .delete_documents(["alpha", "beta"]);
            assert!(matches!(
                plan.build(&cx, source, BUDGET).await,
                Err(SearchError::InvalidConfig { field, value, .. })
                    if field == "native_ann.deletion.source" && value == "invalid-or-backward"
            ));
            assert!(!work.exists());
        }
        let plan = retained
            .begin_deletion(&cx, &work, newer, BUDGET)
            .unwrap()
            .delete_document("");
        assert!(matches!(
            plan.build(&cx, CommitRange { low: 1, high: 8 }, BUDGET).await,
            Err(SearchError::InvalidConfig { field, value, .. })
                if field == "native_ann.deletion.document_id" && value == "empty"
        ));
        assert!(!work.exists());
        let plan = retained
            .begin_deletion(&cx, &work, newer, BUDGET)
            .unwrap()
            .delete_document("alpha");
        assert!(
            plan.build(&cx, CommitRange { low: 1, high: 8 }, 0)
                .await
                .is_err()
        );
        assert!(!work.exists());
        let source = retained.source_documents(&cx, BUDGET).unwrap();
        let source_budget = source.iter().map(source_payload_bytes).sum();
        let mut changed_body = source.clone();
        changed_body[0].content.push(' ');
        let mut changed_id = source.clone();
        changed_id[0].id = "other-document".to_owned();
        let mut oversized = source.clone();
        oversized[0].title = Some("x".repeat(source_budget));
        for (replacement, expected) in [
            (changed_body, "changed-body"),
            (changed_id, "membership"),
            (vec![source[0].clone(); source.len()], "membership"),
            (vec![source[0].clone()], "membership"),
            (oversized, "source-budget"),
        ] {
            let plan = retained
                .begin_deletion(&cx, &work, newer, source_budget)
                .unwrap();
            assert!(matches!(
                plan.replace_surviving_source(&cx, replacement),
                Err(SearchError::InvalidConfig { field, value, .. })
                    if field == "native_ann.deletion.source_update" && value == expected
            ));
            assert!(!work.exists());
        }
        let pending = retained
            .begin_deletion(&cx, &work, newer, BUDGET)
            .unwrap()
            .delete_document("alpha");
        let update = retained.begin_deletion(&cx, &work, newer, BUDGET).unwrap();
        cx.set_cancel_requested(true);
        assert!(matches!(
            retained.begin_deletion(&cx, &work, newer, BUDGET),
            Err(SearchError::Cancelled { .. })
        ));
        assert!(matches!(
            pending
                .build(&cx, CommitRange { low: 1, high: 8 }, BUDGET)
                .await,
            Err(SearchError::Cancelled { .. })
        ));
        assert!(matches!(
            update.replace_surviving_source(&cx, source),
            Err(SearchError::Cancelled { .. })
        ));
        cx.set_cancel_requested(false);
        assert!(!work.exists());
        assert_eq!(provider.calls.load(Ordering::SeqCst), 0);
        assert_eq!(retained.source_documents(&cx, BUDGET).unwrap().len(), 2);
        assert_eq!(fs::read(root_path.join("AUTHORITY")).unwrap(), authority);
        assert_eq!(fs::read(root_path.join("LOCK")).unwrap(), lock);
    });
}

#[test]
fn sparse_source_updates_preserve_omitted_rows_and_enforce_the_complete_budget() {
    let parent = update_parent("sparse-source");
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        let provider = Provider::new();
        let fixture = fixture(&cx, &provider, EmbedderTierTag::Fast).await;
        let root = create_root(&parent.join("root"));
        let retained = publish_fixture(&cx, &root, &fixture);
        let work = parent.join("sparse-work");
        let generation = ArtifactGenerationIdentityV1::new(8, [0xe1; 16]).unwrap();
        let source = retained.source_documents(&cx, BUDGET).unwrap();
        let source_budget = source.iter().map(source_payload_bytes).sum::<usize>();
        let prepare = |budget| {
            retained
                .begin_deletion(&cx, &work, generation, budget)
                .unwrap()
        };
        let mut expected = source.clone();
        expected[0].title = Some("x".repeat(source_budget));
        expected[0].metadata.insert("group".into(), "edited".into());
        let edit = &expected[0];
        let final_budget = expected.iter().map(source_payload_bytes).sum::<usize>();

        let mut new_id = edit.clone();
        new_id.id = "unknown".into();
        let mut new_body = edit.clone();
        new_body.content.push(' ');
        for (edits, reason) in [
            (vec![new_id], "membership"),
            (vec![edit.clone(), edit.clone()], "membership"),
            (vec![new_body], "changed-body"),
        ] {
            assert!(matches!(
                prepare(final_budget).update_surviving_source(&cx, edits),
                Err(SearchError::InvalidConfig { field, value, .. })
                    if field == "native_ann.deletion.source_update" && value == reason
            ));
        }
        assert!(
            prepare(final_budget)
                .delete_document(edit.id.clone())
                .update_surviving_source(&cx, vec![edit.clone()])
                .is_err()
        );
        assert!(matches!(
            prepare(final_budget - 1).update_surviving_source(&cx, vec![edit.clone()]),
            Err(SearchError::InvalidConfig { value, .. }) if value == "source-budget"
        ));
        assert!(!work.exists());
        let built = prepare(final_budget)
            .update_surviving_source(&cx, vec![edit.clone()])
            .unwrap()
            .build(&cx, CommitRange { low: 1, high: 8 }, BUDGET)
            .await
            .unwrap();
        let candidate = built
            .candidate(
                [0xe4; 16],
                Some(retained.authority()),
                GenerationAuthorityActionV1::Activate,
                [0xe5; 32],
            )
            .unwrap();
        let preview = built.preview_candidate(&cx, &candidate).unwrap();
        let mut actual = preview.source_documents(&cx, BUDGET).unwrap();
        actual.sort_by(|left, right| left.id.cmp(&right.id));
        expected.sort_by(|left, right| left.id.cmp(&right.id));
        assert_eq!(
            serde_json::to_value(actual).unwrap(),
            serde_json::to_value(expected).unwrap()
        );
        assert_eq!(
            serde_json::to_value(retained.source_documents(&cx, BUDGET).unwrap()).unwrap(),
            serde_json::to_value(source).unwrap()
        );
        assert_eq!(provider.calls.load(Ordering::SeqCst), 0);
    });
}

#[test]
fn deletion_rejects_a_historical_reader_before_borrowing_the_current_authority_pair() {
    let parent = update_parent("deletion-history");
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        let provider = Provider::new();
        let fixture = fixture(&cx, &provider, EmbedderTierTag::Quality).await;
        let root_path = parent.join("root");
        let root = create_root(&root_path);
        let retained = publish_fixture(&cx, &root, &fixture);
        let built = retained
            .begin_deletion(
                &cx,
                parent.join("next-work"),
                ArtifactGenerationIdentityV1::new(8, [0xe3; 16]).unwrap(),
                BUDGET,
            )
            .unwrap()
            .delete_document("alpha")
            .build(&cx, CommitRange { low: 1, high: 8 }, BUDGET)
            .await
            .unwrap();
        let candidate = built
            .candidate(
                [0xe4; 16],
                Some(retained.authority()),
                GenerationAuthorityActionV1::Activate,
                [0xe5; 32],
            )
            .unwrap();
        stage(&root, &built, &candidate);
        let current = publish(
            &cx,
            &root,
            &candidate,
            built.binding(),
            retained.retained_snapshot().authority_pair(),
            [0xe6; 16],
        );
        let SnapshotOpenOutcomeV1::Opened(historical) = root
            .open_predecessor_generation_snapshot_with_budget(
                current.retained_snapshot(),
                retained.authority(),
                BUDGET as u64,
            )
            .unwrap()
        else {
            panic!("the authenticated predecessor must reopen");
        };
        assert!(historical.selected_history_of().is_some());
        let historical = NativeGenerationSnapshot::admit_exact(
            &cx,
            historical,
            &fixture.binding,
            DEFAULT_SCHEMA,
            config(),
            BUDGET,
        )
        .unwrap();
        let authority = fs::read(root_path.join("AUTHORITY")).unwrap();
        let lock = fs::read(root_path.join("LOCK")).unwrap();
        let work = parent.join("historical-work");
        // History refusal has priority even over a zero source-export budget.
        for budget in [0, BUDGET] {
            assert!(matches!(
                historical.begin_deletion(
                    &cx,
                    &work,
                    ArtifactGenerationIdentityV1::new(9, [0xe7; 16]).unwrap(),
                    budget,
                ),
                Err(SearchError::InvalidConfig { field, value, .. })
                    if field == "native_ann.deletion.authority"
                        && value == "reopened-predecessor"
            ));
            assert!(!work.exists());
        }
        assert_eq!(provider.calls.load(Ordering::SeqCst), 0);
        assert_eq!(historical.source_documents(&cx, BUDGET).unwrap().len(), 2);
        assert_eq!(current.source_documents(&cx, BUDGET).unwrap().len(), 1);
        assert_eq!(fs::read(root_path.join("AUTHORITY")).unwrap(), authority);
        assert_eq!(fs::read(root_path.join("LOCK")).unwrap(), lock);
    });
}

#[test]
fn deletion_of_every_live_row_reopens_quality_and_full_hnsw_authorities() {
    use asupersync::runtime::blocking_pool::BlockingPool;
    use std::time::Duration;

    let parent = update_parent("deletion-empty-hnsw");
    let pool = BlockingPool::new(0, 1);
    let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
        .build()
        .unwrap();
    runtime.block_on(async {
        let cx = Cx::current()
            .expect("runtime context")
            .with_blocking_pool_handle(None);
        for full in [false, true] {
            let label = if full { "full" } else { "quality" };
            let tier = if full {
                EmbedderTierTag::Fast
            } else {
                EmbedderTierTag::Quality
            };
            let primary = Arc::new(ProgressiveProvider::new(!full));
            let quality = Arc::new(ProgressiveProvider::new(true));
            let mut builder = NativeIndexBuilder::new(
                parent.join(format!("{label}-initial")),
                ArtifactGenerationIdentityV1::new(1, [0xe8; 16]).unwrap(),
                primary.clone(),
            )
            .unwrap()
            .with_fast_storage(NativeBuildPrecision::F16, progressive_policy(true, false))
            .add_documents([
                IndexableDocument::new("alpha", "common original source"),
                IndexableDocument::new("beta", "quality-special"),
            ]);
            if full {
                builder = builder
                    .with_quality_embedder(quality.clone())
                    .unwrap()
                    .with_quality_storage(NativeBuildPrecision::F32, progressive_policy(true, true))
                    .unwrap();
            }
            let initial = if full {
                builder
                    .build_progressive_generation(&cx, CommitRange { low: 1, high: 2 }, BUDGET)
                    .await
            } else {
                builder
                    .build_exact_generation(&cx, tier, CommitRange { low: 1, high: 2 }, BUDGET)
                    .await
            }
            .unwrap();
            let root_path = parent.join(format!("{label}-root"));
            let root = create_root(&root_path);
            let original = initial
                .candidate(
                    [0xe9; 16],
                    None,
                    GenerationAuthorityActionV1::Activate,
                    [0xea; 32],
                )
                .unwrap();
            stage(&root, &initial, &original);
            let retained = if full {
                publish_progressive(
                    &cx,
                    &root,
                    &original,
                    (initial.binding(), initial.quality_binding().unwrap()),
                    ExpectedAuthorityPairV1::default(),
                    [0xeb; 16],
                )
            } else {
                publish(
                    &cx,
                    &root,
                    &original,
                    initial.binding(),
                    ExpectedAuthorityPairV1::default(),
                    [0xeb; 16],
                )
            };
            let calls = (
                primary.calls.load(Ordering::SeqCst),
                quality.calls.load(Ordering::SeqCst),
            );
            let authority = fs::read(root_path.join("AUTHORITY")).unwrap();
            // Exercise both execution lanes: the full cohort inherits a live
            // caller-owned pool, while quality-only uses the synchronous lane.
            let build_cx = if full {
                cx.clone().with_blocking_pool_handle(Some(pool.handle()))
            } else {
                cx.clone()
            };
            let empty = retained
                .begin_deletion(
                    &build_cx,
                    parent.join(format!("{label}-empty")),
                    ArtifactGenerationIdentityV1::new(2, [0xec; 16]).unwrap(),
                    BUDGET,
                )
                .unwrap()
                .delete_documents(["alpha", "beta", "alpha", "absent"])
                .build(&build_cx, CommitRange { low: 1, high: 3 }, BUDGET)
                .await
                .unwrap();
            assert_eq!(empty.metadata().total_documents, 0);
            assert_eq!(
                empty.metadata().vector_artifacts.len(),
                if full { 2 } else { 1 }
            );
            assert!(
                empty
                    .metadata()
                    .vector_artifacts
                    .iter()
                    .all(|artifact| artifact.vector_count == 0)
            );
            assert_eq!(
                empty.binding().frozen_identity(),
                initial.binding().frozen_identity()
            );
            assert_eq!(
                empty
                    .quality_binding()
                    .map(FsviV2IdentityBinding::frozen_identity),
                initial
                    .quality_binding()
                    .map(FsviV2IdentityBinding::frozen_identity)
            );
            assert_eq!(fs::read(root_path.join("AUTHORITY")).unwrap(), authority);
            let candidate = empty
                .candidate(
                    [0xed; 16],
                    Some(retained.authority()),
                    GenerationAuthorityActionV1::Activate,
                    [0xee; 32],
                )
                .unwrap();
            empty.validate_candidate(&cx, &candidate).unwrap();
            stage(&root, &empty, &candidate);
            if full {
                publish_progressive(
                    &cx,
                    &root,
                    &candidate,
                    (empty.binding(), empty.quality_binding().unwrap()),
                    retained.retained_snapshot().authority_pair(),
                    [0xef; 16],
                );
            } else {
                publish(
                    &cx,
                    &root,
                    &candidate,
                    empty.binding(),
                    retained.retained_snapshot().authority_pair(),
                    [0xef; 16],
                );
            }
            let fresh_root = QualifiedGenerationRoot::admit(
                &root_path,
                GenerationRootAnchorLayout::new(AUTHORITY_PUBLISHER_LOCK_BYTES_V1).unwrap(),
            )
            .unwrap();
            let SnapshotOpenOutcomeV1::Opened(opened) = fresh_root
                .open_generation_snapshot_with_budget(ROOT_ID, PROFILE, None, BUDGET as u64)
                .unwrap()
            else {
                panic!("the complete empty generation must reopen");
            };
            let reopened = if full {
                NativeGenerationSnapshot::admit_progressive(
                    &cx,
                    opened,
                    empty.binding(),
                    empty.quality_binding().unwrap(),
                    DEFAULT_SCHEMA,
                    config(),
                    BUDGET,
                )
            } else {
                NativeGenerationSnapshot::admit_exact(
                    &cx,
                    opened,
                    empty.binding(),
                    DEFAULT_SCHEMA,
                    config(),
                    BUDGET,
                )
            }
            .unwrap();
            assert_eq!(reopened.topology(), retained.topology());
            assert_eq!(reopened.metadata().total_documents, 0);
            assert!(reopened.source_documents(&cx, 0).unwrap().is_empty());
            assert!(reopened.source_document(&cx, "alpha", 0).unwrap().is_none());
            assert!(
                reopened
                    .search_lexical_text(&cx, "common", 10)
                    .await
                    .unwrap()
                    .is_empty()
            );
            assert_eq!(
                reopened.retrieval_configuration(),
                retained.retrieval_configuration()
            );
            assert_eq!(
                reopened.quality_retrieval_configuration(),
                retained.quality_retrieval_configuration()
            );
            assert_eq!(retained.source_documents(&cx, BUDGET).unwrap().len(), 2);
            assert_eq!(
                (
                    primary.calls.load(Ordering::SeqCst),
                    quality.calls.load(Ordering::SeqCst),
                ),
                calls
            );
        }
    });
    assert!(pool.shutdown_and_wait(Duration::from_secs(10)));
}

#[test]
fn deletion_refuses_stopped_inherited_and_explicit_build_pools_before_work() {
    use asupersync::runtime::blocking_pool::BlockingPool;
    use std::time::Duration;

    let parent = update_parent("deletion-stopped-pool");
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        let provider = Provider::new();
        let fixture = fixture(&cx, &provider, EmbedderTierTag::Fast).await;
        let root_path = parent.join("root");
        let root = create_root(&root_path);
        let retained = publish_fixture(&cx, &root, &fixture);
        let newer = ArtifactGenerationIdentityV1::new(8, [0xf1; 16]).unwrap();
        let authority = fs::read(root_path.join("AUTHORITY")).unwrap();
        let lock = fs::read(root_path.join("LOCK")).unwrap();
        let preparation_work = parent.join("stopped-preparation");
        let inherited_work = parent.join("stopped-inherited-build");
        let explicit_work = parent.join("stopped-explicit-build");
        let inherited_plan = retained
            .begin_deletion(&cx, &inherited_work, newer, BUDGET)
            .unwrap()
            .delete_document("alpha");
        let explicit_plan = retained
            .begin_deletion(&cx, &explicit_work, newer, BUDGET)
            .unwrap()
            .delete_document("alpha");
        let stopped = BlockingPool::new(0, 1);
        let handle = stopped.handle();
        assert!(stopped.shutdown_and_wait(Duration::from_secs(10)));
        let inherited = cx.clone().with_blocking_pool_handle(Some(handle.clone()));
        assert!(matches!(
            retained.begin_deletion(&inherited, &preparation_work, newer, BUDGET),
            Err(SearchError::SubsystemError {
                subsystem: "native_ann.build_worker",
                ..
            })
        ));
        // A plan prepared without a pool must still honor the build caller's
        // selected pool. Shutdown must never fall back to synchronous work.
        assert!(matches!(
            inherited_plan
                .build(&inherited, CommitRange { low: 1, high: 8 }, BUDGET)
                .await,
            Err(SearchError::SubsystemError {
                subsystem: "native_ann.build_worker",
                ..
            })
        ));
        let healthy = BlockingPool::new(0, 1);
        let healthy_cx = cx.clone().with_blocking_pool_handle(Some(healthy.handle()));
        assert!(matches!(
            explicit_plan
                .with_blocking_pool(handle)
                .build(&healthy_cx, CommitRange { low: 1, high: 8 }, BUDGET)
                .await,
            Err(SearchError::SubsystemError {
                subsystem: "native_ann.build_worker",
                source,
            }) if source.to_string().contains("shut down")
        ));
        assert!(healthy.shutdown_and_wait(Duration::from_secs(10)));
        for work in [preparation_work, inherited_work, explicit_work] {
            assert!(!work.exists());
        }
        assert_eq!(provider.calls.load(Ordering::SeqCst), 0);
        assert_eq!(retained.source_documents(&cx, BUDGET).unwrap().len(), 2);
        assert_eq!(fs::read(root_path.join("AUTHORITY")).unwrap(), authority);
        assert_eq!(fs::read(root_path.join("LOCK")).unwrap(), lock);
    });
}
