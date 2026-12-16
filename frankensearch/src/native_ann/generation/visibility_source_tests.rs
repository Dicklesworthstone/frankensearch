use super::*;

use crate::native_ann::NativeSourceWindow;

fn source_window(id: &str, offset: usize, bytes: usize, metadata: bool) -> NativeSourceWindow {
    NativeSourceWindow::new(id.to_owned(), offset, bytes, metadata).unwrap()
}

#[test]
fn visibility_source_windows_preserve_utf8_order_metadata_and_hidden_absence() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        let mut documents = eligible_documents();
        documents[0].content = "A🦀é中 Z\ncohort".to_owned();
        let source_len = documents[0].content.len();
        let fixture = visibility_fixture(
            &cx,
            "visibility-source-windows",
            with_hidden_documents(documents),
            false,
        )
        .await;
        let scope = visibility_scope(&cx, &fixture).await;
        let windows = vec![
            source_window("a", 0, 4, false),
            source_window("a", 1, 4, true),
            source_window("b", 0, 8, false),
            source_window("00-hidden-large", usize::MAX, 4, true),
            source_window("missing", usize::MAX, 4, true),
            source_window("a", 5, 4, false),
            source_window("a", 7, 4, false),
            source_window("a", 0, 4, false),
            source_window("a", source_len, 4, true),
        ];
        let rows = scope.source_windows(&cx, &windows).await.unwrap();
        let expected = serde_json::to_value(&rows).unwrap();
        assert_eq!(expected[0]["content"], "A");
        assert_eq!(expected[0]["end_offset_bytes"], 1);
        assert_eq!(expected[0]["next_offset_bytes"], 1);
        assert_eq!(expected[0]["total_bytes"], source_len);
        assert!(expected[0].get("title").is_none());
        assert!(expected[0].get("metadata").is_none());
        assert_eq!(expected[1]["content"], "🦀");
        assert_eq!(expected[1]["offset_bytes"], 1);
        assert_eq!(expected[1]["end_offset_bytes"], 5);
        assert_eq!(expected[1]["title"], "cohort title");
        assert_eq!(expected[1]["metadata"]["visibility"], "eligible");
        assert_eq!(expected[2]["doc_id"], "b");
        assert_eq!(expected[2]["content"], "quality-");
        assert_eq!(
            expected[3],
            serde_json::json!({"status": "unavailable", "doc_id": "00-hidden-large"})
        );
        assert_eq!(
            expected[4],
            serde_json::json!({"status": "unavailable", "doc_id": "missing"})
        );
        assert_eq!(expected[5]["content"], "é");
        assert_eq!(expected[5]["end_offset_bytes"], 7);
        assert_eq!(expected[6]["content"], "中 ");
        assert_eq!(expected[6]["end_offset_bytes"], 11);
        assert_eq!(expected[0], expected[7]);
        assert_eq!(expected[8]["content"], "");
        assert_eq!(expected[8]["next_offset_bytes"], serde_json::Value::Null);
        for pretty in [false, true] {
            let encoded = scope
                .source_windows_json(&cx, &windows, pretty)
                .await
                .unwrap();
            assert_eq!(encoded.last(), Some(&b'\n'));
            assert_eq!(
                serde_json::from_slice::<serde_json::Value>(&encoded).unwrap(),
                expected
            );
        }
        // Offset validity is checked only for a readable document. A byte
        // inside the crab scalar and an offset after the body both fail.
        for offset in [2, source_len + 1] {
            let invalid = [source_window("a", offset, 4, false)];
            assert!(scope.source_windows(&cx, &invalid).await.is_err());
            assert!(
                scope
                    .source_windows_json(&cx, &invalid, false)
                    .await
                    .is_err()
            );
        }
        // A scope with no eligible documents cannot reveal whether an ID exists.
        let empty = fixture
            .snapshot
            .visibility_scope(&cx, &BTreeSet::new(), REVISION, fixture.rights.clone(), 0)
            .await
            .unwrap();
        let rows = empty.source_windows(&cx, &windows).await.unwrap();
        let rows = serde_json::to_value(rows).unwrap();
        assert!(
            rows.as_array().unwrap().iter().all(|row| {
                row["status"] == "unavailable" && row.as_object().unwrap().len() == 2
            })
        );
        assert_eq!(fixture.fast.calls.load(Ordering::SeqCst), 0);
        assert_eq!(fixture.quality.calls.load(Ordering::SeqCst), 0);
    });
}

#[test]
fn visibility_source_windows_bound_repeated_metadata_and_the_actual_json_representation() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        let mut documents = eligible_documents();
        documents[0].content = "x".repeat(NativeSourceWindow::MAX_CONTENT_BYTES);
        documents[0]
            .metadata
            .insert("large".to_owned(), "m".repeat(100_000));
        let document = documents[0].clone();
        let fixture = visibility_fixture(&cx, "visibility-source-limits", documents, false).await;
        let scope = visibility_scope(&cx, &fixture).await;
        let full = source_window("a", 0, NativeSourceWindow::MAX_CONTENT_BYTES, false);
        assert!(scope.source_windows(&cx, &[]).await.is_err());
        let too_many = vec![full.clone(); NativeSourceWindow::MAX_DOCUMENTS + 1];
        assert!(scope.source_windows(&cx, &too_many).await.is_err());
        assert!(
            scope
                .source_windows_json(&cx, &too_many, false)
                .await
                .is_err()
        );
        let repeated = vec![full.clone(); 8];
        assert!(scope.source_windows(&cx, &repeated).await.is_ok());
        let with_metadata =
            vec![source_window("a", 0, NativeSourceWindow::MAX_CONTENT_BYTES, true); 8];
        assert!(scope.source_windows(&cx, &with_metadata).await.is_err());
        assert!(
            scope
                .source_windows_json(&cx, &with_metadata, false)
                .await
                .is_err()
        );

        // Choose the last slice so the compact response, including its newline,
        // exactly fills the cap. Pretty printing must independently refuse its
        // larger representation even though typed/compact fetches succeed.
        let mut windows = vec![full; 16];
        let mut last_bytes = NativeSourceWindow::MAX_CONTENT_BYTES;
        for _ in 0..4 {
            windows[15] = source_window("a", 0, last_bytes, false);
            let rows: Vec<_> = windows
                .iter()
                .map(|window| window.resolve(Some(&document)).unwrap())
                .collect();
            let length = serde_json::to_vec(&rows).unwrap().len() + 1;
            if length == NativeSourceWindow::MAX_RESPONSE_BYTES {
                break;
            }
            last_bytes = if length > NativeSourceWindow::MAX_RESPONSE_BYTES {
                last_bytes - (length - NativeSourceWindow::MAX_RESPONSE_BYTES)
            } else {
                last_bytes + (NativeSourceWindow::MAX_RESPONSE_BYTES - length)
            };
        }
        let rows = scope.source_windows(&cx, &windows).await.unwrap();
        assert_eq!(
            serde_json::to_vec(&rows).unwrap().len() + 1,
            NativeSourceWindow::MAX_RESPONSE_BYTES
        );
        assert!(
            serde_json::to_vec_pretty(&rows).unwrap().len() + 1
                > NativeSourceWindow::MAX_RESPONSE_BYTES
        );
        let exact = scope
            .source_windows_json(&cx, &windows, false)
            .await
            .unwrap();
        assert_eq!(exact.len(), NativeSourceWindow::MAX_RESPONSE_BYTES);
        assert_eq!(exact.last(), Some(&b'\n'));
        assert!(
            scope
                .source_windows_json(&cx, &windows, true)
                .await
                .is_err()
        );
        windows[15] = source_window("a", 0, last_bytes + 1, false);
        // The JSON alone now fills the buffer. Both APIs must classify
        // the missing newline space just like any other oversized reply.
        for error in [
            scope.source_windows(&cx, &windows).await.err(),
            scope.source_windows_json(&cx, &windows, false).await.err(),
        ] {
            assert!(matches!(
                error,
                Some(crate::SearchError::SubsystemError {
                    subsystem: "native_ann.source_window",
                    ..
                })
            ));
        }
        assert_eq!(fixture.fast.calls.load(Ordering::SeqCst), 0);
        assert_eq!(fixture.quality.calls.load(Ordering::SeqCst), 0);
    });
}

#[derive(Default)]
struct SourceRights {
    calls: AtomicUsize,
    changed_at: AtomicUsize,
    mode: AtomicUsize,
    parked_drops: AtomicUsize,
}

impl SourceRights {
    fn change_after(&self, calls: usize, mode: usize) {
        self.changed_at
            .store(self.calls.load(Ordering::SeqCst) + calls, Ordering::SeqCst);
        self.mode.store(mode, Ordering::SeqCst);
    }
}

impl NativeVisibilityRevisionProvider for SourceRights {
    fn current_revision<'a>(&'a self, _: &'a Cx) -> SearchFuture<'a, NativeVisibilityRevision> {
        Box::pin(async move {
            let call = self.calls.fetch_add(1, Ordering::SeqCst);
            if call < self.changed_at.load(Ordering::SeqCst) {
                return Ok(REVISION);
            }
            match self.mode.load(Ordering::SeqCst) {
                0 => Ok(REVISION),
                1 => Ok(NativeVisibilityRevision::new([0x72; 32])),
                2 => Err(invalid(
                    "visibility-test.secret",
                    "authorization-secret",
                    "private authorization backend details",
                )),
                _ => {
                    let _lookup = ParkedLookup(&self.parked_drops);
                    std::future::pending().await
                }
            }
        })
    }
}

#[test]
fn visibility_source_windows_recheck_rights_before_returning_rows_bytes_or_errors() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        let fixture =
            visibility_fixture(&cx, "visibility-source-rights", eligible_documents(), false).await;
        let rights = Arc::new(SourceRights::default());
        let scope = fixture
            .snapshot
            .visibility_scope(&cx, &eligible_ids(), REVISION, rights.clone(), BUDGET)
            .await
            .unwrap();
        let malformed: NativeSourceWindow = serde_json::from_value(serde_json::json!({
            "doc_id": "a", "max_bytes": 3
        }))
        .unwrap();
        let requests = [
            vec![source_window("a", 0, 4, true)],
            vec![source_window("a", usize::MAX, 4, false)],
            vec![malformed],
            Vec::new(),
        ];
        for (mode, expected) in [(1, "stale"), (2, "unavailable")] {
            for request in &requests {
                // Zero current lookups tests the first guard; one tests the
                // last guard after both successful and failed preparation.
                for current_lookups in [0, 1] {
                    rights.change_after(current_lookups, mode);
                    assert_rights_error(scope.source_windows(&cx, request).await, expected);
                    rights.change_after(current_lookups, mode);
                    assert_rights_error(
                        scope.source_windows_json(&cx, request, false).await,
                        expected,
                    );
                    rights.change_after(current_lookups, mode);
                    assert_rights_error(
                        scope.source_windows_json(&cx, request, true).await,
                        expected,
                    );
                }
            }
        }
        rights.mode.store(0, Ordering::SeqCst);
        assert!(scope.source_windows(&cx, &requests[0]).await.is_ok());
        assert!(
            scope
                .source_windows_json(&cx, &requests[0], false)
                .await
                .is_ok()
        );
        assert_eq!(fixture.fast.calls.load(Ordering::SeqCst), 0);
        assert_eq!(fixture.quality.calls.load(Ordering::SeqCst), 0);
    });
}

#[test]
fn visibility_source_windows_cancel_pending_preparation_and_delivery_guards() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        let fixture = visibility_fixture(
            &cx,
            "visibility-source-cancellation",
            eligible_documents(),
            false,
        )
        .await;
        let rights = Arc::new(SourceRights::default());
        let scope = fixture
            .snapshot
            .visibility_scope(&cx, &eligible_ids(), REVISION, rights.clone(), BUDGET)
            .await
            .unwrap();
        let windows = [source_window("a", 0, 4, true)];
        let mut expected_drops = 0;
        for json in [false, true] {
            for current_lookups in [0, 1] {
                rights.change_after(current_lookups, 3);
                let wake = Arc::new(VisibilityWake::default());
                let waker = Waker::from(wake.clone());
                let mut task = Context::from_waker(&waker);
                let mut pending = Box::pin(async {
                    if json {
                        scope
                            .source_windows_json(&cx, &windows, false)
                            .await
                            .map(|_| ())
                    } else {
                        scope.source_windows(&cx, &windows).await.map(|_| ())
                    }
                });
                assert!(pending.as_mut().poll(&mut task).is_pending());
                cx.set_cancel_requested(true);
                assert!(wake.0.load(Ordering::SeqCst) > 0);
                assert!(matches!(
                    pending.as_mut().poll(&mut task),
                    Poll::Ready(Err(SearchError::Cancelled { .. }))
                ));
                drop(pending);
                expected_drops += 1;
                assert_eq!(rights.parked_drops.load(Ordering::SeqCst), expected_drops);
                cx.set_cancel_requested(false);
            }
        }
        rights.mode.store(0, Ordering::SeqCst);
        // Cancellation drops an operation, not the immutable readable scope.
        assert!(scope.source_windows(&cx, &windows).await.is_ok());
        assert!(
            scope
                .source_windows_json(&cx, &windows, false)
                .await
                .is_ok()
        );
    });
}

#[test]
fn visibility_source_windows_retain_source_after_generation_root_relocation() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        let parent = update_parent("visibility-source-relocation");
        let root_path = parent.join("root");
        let root = create_root(&root_path);
        let provider = Provider::new();
        let built = fixture(&cx, &provider, EmbedderTierTag::Fast).await;
        let snapshot = Arc::new(publish_fixture(&cx, &root, &built));
        let rights = Arc::new(VisibilityRights::default());
        let scope = snapshot
            .visibility_scope(
                &cx,
                &["alpha".to_owned(), "dead".to_owned()]
                    .into_iter()
                    .collect(),
                REVISION,
                rights.clone(),
                BUDGET,
            )
            .await
            .unwrap();
        let windows = [
            source_window("alpha", 0, NativeSourceWindow::default_bytes(), true),
            source_window("dead", usize::MAX, 4, true),
        ];
        let expected = scope
            .source_windows_json(&cx, &windows, false)
            .await
            .unwrap();
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&expected).unwrap()[0]["status"],
            "found"
        );
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&expected).unwrap()[1],
            serde_json::json!({"status": "unavailable", "doc_id": "dead"})
        );
        fs::rename(&root_path, parent.join("relocated")).unwrap();
        // A new directory at the original pathname must never replace the
        // admitted retained generation or its selected source.
        fs::create_dir(&root_path).unwrap();
        assert_eq!(
            scope
                .source_windows_json(&cx, &windows, false)
                .await
                .unwrap(),
            expected
        );
        assert_eq!(
            serde_json::to_value(scope.source_windows(&cx, &windows).await.unwrap()).unwrap(),
            serde_json::from_slice::<serde_json::Value>(&expected).unwrap()
        );
        rights.mode.store(1, Ordering::SeqCst);
        assert_rights_error(scope.source_windows(&cx, &windows).await, "stale");
        assert_rights_error(
            scope.source_windows_json(&cx, &windows, false).await,
            "stale",
        );
    });
}
