//! Public-boundary qualification suite for UCR-29 event-driven native embedding,
//! reranking, bounded caller-owned CPU execution, change-feed ordering/gap/resync
//! semantics, cancellation capacity recovery, and `asupersync` `RaptorQ` repair.
#![cfg(feature = "native-runtime")]

use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::task::Poll;
use std::time::{Duration, Instant};

use asupersync::runtime::blocking_pool::BlockingPoolHandle;
use frankensearch::core::generation::{
    EmbeddingArtifactIdentityV1, EmbeddingIdentityBundleV1, EmbeddingSpaceKindV1,
};
use frankensearch::core::traits::{IdentityBoundEmbedding, ModelCategory, SearchFuture};
use frankensearch::core::with_cancellation;
use frankensearch::native_ann::builder::live::{
    NativeChange, NativeChangeBatch, NativeChangeLimits, NativeLiveHybridIndex,
};
use frankensearch::native_ann::builder::{NativeHybridReopenLimits, NativeIndexBuilder};
use frankensearch::{
    ArtifactGenerationIdentityV1, Cx, Embedder, IndexableDocument, NativeEmbedder,
    NativeEmbeddingModel, NativeReranker, SearchError, SearchResult,
};

struct WorkerGate {
    armed: AtomicBool,
    entered_tx: Mutex<Option<mpsc::SyncSender<()>>>,
    release_rx: Mutex<Option<mpsc::Receiver<()>>>,
}

impl WorkerGate {
    fn new() -> Self {
        Self {
            armed: AtomicBool::new(false),
            entered_tx: Mutex::new(None),
            release_rx: Mutex::new(None),
        }
    }

    fn arm(&self) -> (mpsc::Receiver<()>, mpsc::SyncSender<()>) {
        let (entered_tx, entered_rx) = mpsc::sync_channel(1);
        let (release_tx, release_rx) = mpsc::sync_channel(1);
        *self.entered_tx.lock().expect("entered_tx lock") = Some(entered_tx);
        *self.release_rx.lock().expect("release_rx lock") = Some(release_rx);
        self.armed.store(true, Ordering::SeqCst);
        (entered_rx, release_tx)
    }

    fn wait_if_armed(&self) {
        if self.armed.swap(false, Ordering::SeqCst) {
            let tx = self.entered_tx.lock().expect("entered_tx lock").take();
            if let Some(tx) = tx {
                let _ = tx.send(());
            }
            let rx = self.release_rx.lock().expect("release_rx lock").take();
            if let Some(rx) = rx {
                let _ = rx.recv_timeout(Duration::from_secs(5));
            }
        }
    }
}

struct BoundedPoolEmbedder {
    identity: EmbeddingIdentityBundleV1,
    pool: BlockingPoolHandle,
    gate: Arc<WorkerGate>,
    batches_completed: AtomicUsize,
}

impl BoundedPoolEmbedder {
    fn new(name: &str, pool: BlockingPoolHandle) -> Arc<Self> {
        let mut identity = EmbeddingIdentityBundleV1::explicit_test_model(name, 4);
        identity.space.kind = EmbeddingSpaceKindV1::Semantic;
        identity.space.hash_control = None;
        identity.space.artifact_manifest_fingerprint = "1".repeat(64);
        identity.space.artifacts = vec![EmbeddingArtifactIdentityV1 {
            role: "weights".to_owned(),
            sha256: "2".repeat(64),
            size: 1,
        }];
        identity.producer.space_fingerprint = identity.space.fingerprint();
        identity.validate().expect("valid test identity");
        Arc::new(Self {
            identity,
            pool,
            gate: Arc::new(WorkerGate::new()),
            batches_completed: AtomicUsize::new(0),
        })
    }

    fn vector_for(text: &str) -> Vec<f32> {
        let mut v = [0.0_f32; 4];
        for (idx, byte) in text.bytes().enumerate() {
            v[idx % 4] += f32::from(byte) / 255.0;
        }
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 0.0 {
            for x in &mut v {
                *x /= norm;
            }
        } else {
            v[0] = 1.0;
        }
        v.to_vec()
    }
}

fn check_cancelled(cx: &Cx, phase: &str) -> SearchResult<()> {
    if cx.is_cancel_requested() {
        return Err(SearchError::Cancelled {
            phase: phase.to_owned(),
            reason: "caller cancelled request".to_owned(),
        });
    }
    Ok(())
}

impl Embedder for BoundedPoolEmbedder {
    fn embed<'a>(&'a self, cx: &'a Cx, text: &'a str) -> SearchFuture<'a, Vec<f32>> {
        let owned = text.to_owned();
        Box::pin(async move {
            check_cancelled(cx, "ucr29.embed")?;
            let pool = self.pool.clone();
            let mut worker = cx
                .clone()
                .with_blocking_pool_handle(Some(pool))
                .spawn_blocking_drained(move |child: Cx| {
                    check_cancelled(&child, "ucr29.embed")?;
                    Ok::<_, SearchError>(Self::vector_for(&owned))
                })
                .map_err(|err| SearchError::EmbeddingFailed {
                    model: self.identity.space.logical_model_id.clone(),
                    source: format!("failed to schedule embed worker: {err}").into(),
                })?;
            let joined =
                with_cancellation(cx, "ucr29.embed", async { Ok(worker.join().await) }).await;
            let outcome = match joined {
                Ok(outcome) => outcome,
                Err(error) => {
                    worker.abort();
                    let _ = worker.join().await;
                    return Err(error);
                }
            };
            check_cancelled(cx, "ucr29.embed")?;
            outcome.map_err(|err| SearchError::EmbeddingFailed {
                model: self.identity.space.logical_model_id.clone(),
                source: format!("embed worker join error: {err}").into(),
            })?
        })
    }

    fn embed_batch_bound<'a>(
        &'a self,
        cx: &'a Cx,
        texts: &'a [&'a str],
    ) -> SearchFuture<'a, Vec<IdentityBoundEmbedding>> {
        let owned: Vec<String> = texts.iter().map(|t| (*t).to_owned()).collect();
        Box::pin(async move {
            check_cancelled(cx, "ucr29.embed_batch")?;
            let pool = self.pool.clone();
            let request_cx = cx.clone();
            let identity = self.identity.clone();
            let gate = Arc::clone(&self.gate);
            let mut worker = cx
                .clone()
                .with_blocking_pool_handle(Some(pool))
                .spawn_blocking_drained(move |child: Cx| {
                    check_cancelled(&request_cx, "ucr29.embed_batch")?;
                    check_cancelled(&child, "ucr29.embed_batch")?;
                    gate.wait_if_armed();
                    check_cancelled(&request_cx, "ucr29.embed_batch")?;
                    check_cancelled(&child, "ucr29.embed_batch")?;
                    Ok::<_, SearchError>(
                        owned
                            .iter()
                            .map(|text| IdentityBoundEmbedding {
                                identity: identity.clone(),
                                values: Self::vector_for(text),
                            })
                            .collect(),
                    )
                })
                .map_err(|err| SearchError::EmbeddingFailed {
                    model: self.identity.space.logical_model_id.clone(),
                    source: format!("failed to schedule batch worker: {err}").into(),
                })?;
            let joined =
                with_cancellation(cx, "ucr29.embed_batch", async { Ok(worker.join().await) }).await;
            let outcome = match joined {
                Ok(outcome) => outcome,
                Err(error) => {
                    worker.abort();
                    let _ = worker.join().await;
                    return Err(error);
                }
            };
            check_cancelled(cx, "ucr29.embed_batch")?;
            let batch = outcome.map_err(|err| SearchError::EmbeddingFailed {
                model: self.identity.space.logical_model_id.clone(),
                source: format!("batch worker join error: {err}").into(),
            })??;
            self.batches_completed.fetch_add(1, Ordering::SeqCst);
            Ok(batch)
        })
    }

    fn identity(&self) -> SearchResult<&EmbeddingIdentityBundleV1> {
        Ok(&self.identity)
    }

    fn bound_batch_is_native(&self) -> bool {
        true
    }

    fn id(&self) -> &str {
        &self.identity.space.logical_model_id
    }

    fn model_name(&self) -> &str {
        self.id()
    }

    fn dimension(&self) -> usize {
        4
    }

    fn is_semantic(&self) -> bool {
        true
    }

    fn category(&self) -> ModelCategory {
        ModelCategory::TransformerEmbedder
    }
}

fn gen_id(seq: u64, nonce_byte: u8) -> ArtifactGenerationIdentityV1 {
    ArtifactGenerationIdentityV1::new(seq, [nonce_byte; 16]).expect("valid generation identity")
}

#[test]
fn ucr29_change_feed_duplicate_out_of_order_gap_and_explicit_resync() {
    let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
        .blocking_threads(0, 1)
        .build()
        .expect("build 1-worker runtime");
    let pool = runtime.blocking_handle().expect("blocking pool handle");
    let cx = runtime.request_cx_with_budget(asupersync::types::Budget::INFINITE);
    let embedder = BoundedPoolEmbedder::new("ucr29-deterministic", pool.clone());
    let root = tempfile::tempdir().expect("tempdir");

    runtime.block_on(async {
        let gen100 = gen_id(100, 0x10);
        let gen101 = gen_id(101, 0x11);
        let gen102 = gen_id(102, 0x12);
        let gen103 = gen_id(103, 0x13);

        let initial_builder =
            NativeIndexBuilder::new(root.path().join("gen100"), gen100, embedder.clone())
                .expect("builder")
                .with_blocking_pool(pool.clone())
                .add_documents([
                    IndexableDocument::new("retired", "retired legacy document"),
                    IndexableDocument::new("alpha", "alpha baseline specification"),
                    IndexableDocument::new("beta", "beta baseline specification"),
                ]);
        let initial = Box::pin(initial_builder.build_hybrid(&cx))
            .await
            .expect("build initial hybrid index");
        let live = NativeLiveHybridIndex::new_with_source_offset(&cx, initial, 20)
            .expect("bind initial source offset");
        let old_pin = live.snapshot(&cx).await.expect("initial snapshot");
        assert_eq!(old_pin.source_offset(), Some(20));

        let limits = NativeChangeLimits::default();

        // 1. Duplicate sequence within a page must be refused.
        let dup_err = NativeChangeBatch::collect(
            &cx,
            20,
            [
                Ok(NativeChange::Delete {
                    sequence: 21,
                    id: "retired".to_owned(),
                }),
                Ok(NativeChange::Delete {
                    sequence: 21,
                    id: "retired".to_owned(),
                }),
            ],
            limits,
        );
        assert!(
            matches!(
                dup_err,
                Err(SearchError::InvalidConfig { ref field, .. })
                if field == "native_ann.feed.sequence"
            ),
            "duplicate sequence must be refused with feed.sequence"
        );

        // 2. Out-of-order sequences must be refused.
        let ooo_first = NativeChangeBatch::collect(
            &cx,
            20,
            [
                Ok(NativeChange::Delete {
                    sequence: 22,
                    id: "retired".to_owned(),
                }),
                Ok(NativeChange::Delete {
                    sequence: 21,
                    id: "alpha".to_owned(),
                }),
            ],
            limits,
        );
        assert!(matches!(
            ooo_first,
            Err(SearchError::InvalidConfig { ref field, .. })
            if field == "native_ann.feed.sequence"
        ));
        let ooo_mid = NativeChangeBatch::collect(
            &cx,
            20,
            [
                Ok(NativeChange::Delete {
                    sequence: 21,
                    id: "retired".to_owned(),
                }),
                Ok(NativeChange::Upsert {
                    sequence: 23,
                    document: IndexableDocument::new("gamma", "out of order"),
                }),
                Ok(NativeChange::Upsert {
                    sequence: 22,
                    document: IndexableDocument::new("gamma", "out of order"),
                }),
            ],
            limits,
        );
        assert!(matches!(
            ooo_mid,
            Err(SearchError::InvalidConfig { ref field, .. })
            if field == "native_ann.feed.sequence"
        ));

        // 3. Missing event (gap) within a page must be refused.
        let gap_leading = NativeChangeBatch::collect(
            &cx,
            20,
            [Ok(NativeChange::Delete {
                sequence: 22,
                id: "retired".to_owned(),
            })],
            limits,
        );
        assert!(matches!(
            gap_leading,
            Err(SearchError::InvalidConfig { ref field, .. })
            if field == "native_ann.feed.sequence"
        ));
        let gap_mid = NativeChangeBatch::collect(
            &cx,
            20,
            [
                Ok(NativeChange::Delete {
                    sequence: 21,
                    id: "retired".to_owned(),
                }),
                Ok(NativeChange::Upsert {
                    sequence: 23,
                    document: IndexableDocument::new("gamma", "skipped 22"),
                }),
            ],
            limits,
        );
        assert!(matches!(
            gap_mid,
            Err(SearchError::InvalidConfig { ref field, .. })
            if field == "native_ann.feed.sequence"
        ));

        // Live state must be untouched by all rejected pages.
        let still_initial = live.snapshot(&cx).await.expect("snapshot after refusals");
        assert_eq!(still_initial.generation(), gen100);
        assert_eq!(still_initial.source_offset(), Some(20));

        // 4. Valid contiguous page (21..=23) with same-ID coalescing (last edit wins).
        let valid_page = || {
            NativeChangeBatch::collect(
                &cx,
                20,
                [
                    Ok(NativeChange::Delete {
                        sequence: 21,
                        id: "retired".to_owned(),
                    }),
                    Ok(NativeChange::Upsert {
                        sequence: 22,
                        document: IndexableDocument::new("gamma", "superseded draft text"),
                    }),
                    Ok(NativeChange::Upsert {
                        sequence: 23,
                        document: IndexableDocument::new(
                            "gamma",
                            "gamma final authoritative content",
                        )
                        .with_metadata("rev", "23"),
                    }),
                ],
                limits,
            )
            .expect("valid contiguous page")
        };

        let candidate = Box::pin(live.prepare_changes(
            &cx,
            gen100,
            root.path().join("gen101"),
            gen101,
            valid_page(),
            pool.clone(),
        ))
        .await
        .expect("prepare contiguous page");
        assert_eq!(candidate.source_offset(), Some(23));
        assert_eq!(
            live.snapshot(&cx)
                .await
                .expect("pre-install")
                .source_offset(),
            Some(20)
        );
        let installed = live.install(&cx, &candidate).await.expect("install gen101");
        assert_eq!(installed.generation(), gen101);
        assert_eq!(installed.source_offset(), Some(23));
        assert!(old_pin.index().vectors().document("retired").is_some());
        assert!(installed.index().vectors().document("retired").is_none());
        let gamma_doc = installed
            .index()
            .vectors()
            .document("gamma")
            .expect("gamma indexed");
        assert_eq!(gamma_doc.content, "gamma final authoritative content");
        assert_eq!(
            gamma_doc.metadata.get("rev").map(String::as_str),
            Some("23")
        );

        // 5. Replaying the already-installed page (duplicate delivery) must be refused
        //    under both stale predecessor and current predecessor.
        let replay_stale = Box::pin(live.apply_changes(
            &cx,
            gen100,
            root.path().join("replay-stale"),
            gen_id(109, 0x29),
            valid_page(),
            pool.clone(),
        ))
        .await;
        assert!(replay_stale.is_err(), "stale replay must fail");
        assert!(!root.path().join("replay-stale").exists());

        let replay_current = Box::pin(live.apply_changes(
            &cx,
            gen101,
            root.path().join("replay-current"),
            gen_id(110, 0x2a),
            valid_page(),
            pool.clone(),
        ))
        .await;
        assert!(
            matches!(
                replay_current,
                Err(SearchError::InvalidConfig { ref field, .. })
                if field == "native_ann.feed.source_offset"
            ),
            "replayed source offset must fail with feed.source_offset"
        );
        assert!(!root.path().join("replay-current").exists());

        // 6. Upstream gap (events 24..=25 dropped; next feed page starts after=25):
        //    live index refuses it, preserving offset 23 until explicit host resync.
        let post_gap_page = || {
            NativeChangeBatch::collect(
                &cx,
                25,
                [Ok(NativeChange::Upsert {
                    sequence: 26,
                    document: IndexableDocument::new("epsilon", "epsilon post resync arrival"),
                })],
                limits,
            )
            .expect("page starting after=25")
        };
        let gap_apply = Box::pin(live.prepare_changes(
            &cx,
            gen101,
            root.path().join("gap-refused"),
            gen102,
            post_gap_page(),
            pool.clone(),
        ))
        .await;
        assert!(
            matches!(
                gap_apply,
                Err(SearchError::InvalidConfig { ref field, .. })
                if field == "native_ann.feed.source_offset"
            ),
            "unrepaired upstream gap must fail with feed.source_offset"
        );
        assert!(!root.path().join("gap-refused").exists());
        assert_eq!(
            live.snapshot(&cx)
                .await
                .expect("after gap refusal")
                .source_offset(),
            Some(23)
        );

        // 7. Explicit host resync to authoritative source snapshot at offset 25,
        //    followed by resumed contiguous ingestion at sequence 26.
        let resync_dir = root.path().join("gen102-resync");
        let resync_built = Box::pin(
            NativeIndexBuilder::new(&resync_dir, gen102, embedder.clone())
                .expect("resync builder")
                .with_blocking_pool(pool.clone())
                .add_documents([
                    IndexableDocument::new("alpha", "alpha baseline specification"),
                    IndexableDocument::new("beta", "beta baseline specification"),
                    IndexableDocument::new("gamma", "gamma final authoritative content")
                        .with_metadata("rev", "23"),
                    IndexableDocument::new("delta", "delta reconstructed during explicit resync")
                        .with_metadata("resync", "offset-25"),
                ])
                .build_hybrid(&cx),
        )
        .await
        .expect("build resync snapshot");

        #[cfg(any(target_os = "linux", target_os = "macos"))]
        let live_after_resync = {
            let receipt = {
                let mut seal = cx
                    .clone()
                    .with_blocking_pool_handle(Some(pool.clone()))
                    .spawn_blocking_drained(move |worker: Cx| resync_built.seal_for_reopen(&worker))
                    .expect("spawn seal");
                seal.join().await.expect("join seal").expect("seal resync")
            };
            let current = live.snapshot(&cx).await.expect("current snapshot");
            let resync_candidate = Box::pin(current.prepare_selected_with_source_offset(
                &cx,
                &resync_dir,
                &receipt,
                NativeHybridReopenLimits::default(),
                25,
            ))
            .await
            .expect("prepare explicit resync candidate");
            assert_eq!(resync_candidate.source_offset(), Some(25));
            let resynced = live
                .install(&cx, &resync_candidate)
                .await
                .expect("install explicit resync");
            assert_eq!(resynced.generation(), gen102);
            assert_eq!(resynced.source_offset(), Some(25));
            assert!(resynced.index().vectors().document("delta").is_some());
            live
        };

        #[cfg(not(any(target_os = "linux", target_os = "macos")))]
        let live_after_resync =
            NativeLiveHybridIndex::new_with_source_offset(&cx, resync_built, 25)
                .expect("rebind resynced snapshot");

        let resumed = Box::pin(live_after_resync.apply_changes(
            &cx,
            gen102,
            root.path().join("gen103"),
            gen103,
            post_gap_page(),
            pool.clone(),
        ))
        .await
        .expect("resume contiguous feed after explicit resync");
        assert_eq!(resumed.generation(), gen103);
        assert_eq!(resumed.source_offset(), Some(26));
        assert!(resumed.index().vectors().document("delta").is_some());
        assert!(resumed.index().vectors().document("epsilon").is_some());
        let search_hits = live_after_resync
            .search(&cx, "epsilon post resync arrival", 3)
            .await
            .expect("search post-resync index");
        assert_eq!(search_hits.results[0].doc_id, "epsilon");
    });

    assert_eq!(pool.busy_threads(), 0);
    assert_eq!(pool.pending_count(), 0);
    assert!(
        runtime.shutdown_timeout(Duration::from_secs(5)),
        "bounded 1-worker runtime must drain cleanly with no background watcher"
    );
}

#[test]
fn ucr29_batch_cancellation_recovers_bounded_pool_capacity_without_watcher() {
    let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
        .blocking_threads(0, 1)
        .build()
        .expect("build 1-worker runtime");
    let pool = runtime.blocking_handle().expect("blocking pool handle");
    let cx = runtime.request_cx_with_budget(asupersync::types::Budget::INFINITE);
    let cancel_cx = runtime.request_cx_with_budget(asupersync::types::Budget::INFINITE);
    let embedder = BoundedPoolEmbedder::new("ucr29-cancel-test", pool.clone());
    let root = tempfile::tempdir().expect("tempdir");

    runtime.block_on(async {
        let gen200 = gen_id(200, 0x20);
        let gen201 = gen_id(201, 0x21);
        let gen202 = gen_id(202, 0x22);

        let initial = Box::pin(
            NativeIndexBuilder::new(root.path().join("base"), gen200, embedder.clone())
                .expect("base builder")
                .with_blocking_pool(pool.clone())
                .add_documents([IndexableDocument::new(
                    "baseline",
                    "initial indexed baseline",
                )])
                .build_hybrid(&cx),
        )
        .await
        .expect("build base");
        let live =
            NativeLiveHybridIndex::new_with_source_offset(&cx, initial, 10).expect("live base");

        let batch = NativeChangeBatch::collect(
            &cx,
            10,
            [Ok(NativeChange::Upsert {
                sequence: 11,
                document: IndexableDocument::new("cancelled-doc", "should not be installed"),
            })],
            NativeChangeLimits::default(),
        )
        .expect("collect batch");

        let (entered_rx, release_tx) = embedder.gate.arm();
        let mut in_flight: Pin<Box<dyn Future<Output = SearchResult<_>> + '_>> =
            Box::pin(live.prepare_changes(
                &cancel_cx,
                gen200,
                root.path().join("cancelled-gen"),
                gen201,
                batch,
                pool.clone(),
            ));

        // Drive `prepare_changes` until its blocking work reaches the single worker.
        let started = Instant::now();
        loop {
            let polled = std::future::poll_fn(|task_cx| match in_flight.as_mut().poll(task_cx) {
                Poll::Pending => Poll::Ready(None),
                Poll::Ready(res) => Poll::Ready(Some(res)),
            })
            .await;
            assert!(
                polled.is_none(),
                "gated prepare_changes completed unexpectedly before cancellation"
            );
            if entered_rx.try_recv().is_ok() {
                break;
            }
            assert!(
                started.elapsed() < Duration::from_secs(3),
                "prepare_changes never entered bounded worker"
            );
            asupersync::time::sleep(cx.now(), Duration::from_millis(1)).await;
        }
        assert_eq!(
            pool.busy_threads(),
            1,
            "single bounded worker should be actively occupied before cancel"
        );

        // Cancel the in-flight batch and release the gate so the worker observes cancellation.
        cancel_cx.cancel_fast(asupersync::CancelKind::User);
        let _ = release_tx.send(());
        let outcome = in_flight.await;
        assert!(
            matches!(outcome, Err(SearchError::Cancelled { .. })),
            "cancelled prepare_changes must return SearchError::Cancelled, got {outcome:?}"
        );

        // Live selection must remain untouched on predecessor gen200 @ offset 10.
        let after_cancel = live.snapshot(&cx).await.expect("snapshot after cancel");
        assert_eq!(after_cancel.generation(), gen200);
        assert_eq!(after_cancel.source_offset(), Some(10));
        assert!(
            after_cancel
                .index()
                .vectors()
                .document("cancelled-doc")
                .is_none()
        );

        // Single-worker bounded pool must recover full capacity cleanly.
        let drain_start = Instant::now();
        while pool.busy_threads() != 0 || pool.pending_count() != 0 {
            assert!(
                drain_start.elapsed() < Duration::from_secs(3),
                "bounded worker pool failed to recover capacity after cancellation"
            );
            asupersync::time::sleep(cx.now(), Duration::from_millis(1)).await;
        }
        assert_eq!(pool.busy_threads(), 0);
        assert_eq!(pool.pending_count(), 0);

        // Immediately schedule and install a follow-up batch on the exact same 1-worker pool.
        let recovery_batch = NativeChangeBatch::collect(
            &cx,
            10,
            [Ok(NativeChange::Upsert {
                sequence: 11,
                document: IndexableDocument::new(
                    "recovered-doc",
                    "recovered document after cancellation",
                ),
            })],
            NativeChangeLimits::default(),
        )
        .expect("recovery batch");
        let installed = Box::pin(live.apply_changes(
            &cx,
            gen200,
            root.path().join("recovered-gen"),
            gen202,
            recovery_batch,
            pool.clone(),
        ))
        .await
        .expect("follow-up batch must succeed on recovered 1-worker pool");
        assert_eq!(installed.generation(), gen202);
        assert_eq!(installed.source_offset(), Some(11));
        assert!(
            installed
                .index()
                .vectors()
                .document("recovered-doc")
                .is_some()
        );
        let hits = live
            .search(&cx, "recovered document after cancellation", 2)
            .await
            .expect("search recovered index");
        assert_eq!(hits.results[0].doc_id, "recovered-doc");
    });

    assert_eq!(pool.busy_threads(), 0);
    assert_eq!(pool.pending_count(), 0);
    assert!(
        runtime.shutdown_timeout(Duration::from_secs(5)),
        "bounded runtime must exit cleanly without background watcher"
    );
}

#[cfg(feature = "durability")]
#[test]
fn ucr29_sharded_change_feed_and_asupersync_raptorq_recovery() {
    use frankensearch::durability::{
        CodecFacade, DefaultSymbolCodec, DurabilityConfig, DurabilityMetrics,
    };
    use frankensearch::native_ann::builder::sharded::live::NativeLiveShardedHybridIndex;

    let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
        .blocking_threads(0, 1)
        .build()
        .expect("build 1-worker runtime");
    let pool = runtime.blocking_handle().expect("blocking pool handle");
    let cx = runtime.request_cx_with_budget(asupersync::types::Budget::INFINITE);
    let embedder = BoundedPoolEmbedder::new("ucr29-raptorq", pool.clone());
    let root = tempfile::tempdir().expect("tempdir");

    let codec = CodecFacade::new(
        Arc::new(DefaultSymbolCodec),
        DurabilityConfig {
            symbol_size: 256,
            ..Default::default()
        },
        Arc::new(DurabilityMetrics::default()),
    )
    .expect("codec facade on asupersync::raptorq");

    runtime.block_on(async {
        let gen300 = gen_id(300, 0x30);
        let gen301 = gen_id(301, 0x31);
        let limits = NativeChangeLimits::default();

        let base = Box::pin(
            NativeIndexBuilder::new(root.path().join("sharded-base"), gen300, embedder.clone())
                .expect("sharded builder")
                .with_blocking_pool(pool.clone())
                .add_documents([
                    IndexableDocument::new("removed", "obsolete shard record"),
                    IndexableDocument::new("kept", "kept shard record"),
                ])
                .build_sharded_hybrid(&cx, 1),
        )
        .await
        .expect("build sharded base");
        let sharded = NativeLiveShardedHybridIndex::new_with_source_offset(&cx, base, 40)
            .expect("bind sharded offset");

        let large_meta = "raptorq-asupersync-".repeat(120);
        let batch = NativeChangeBatch::collect(
            &cx,
            40,
            [
                Ok(NativeChange::Delete {
                    sequence: 41,
                    id: "removed".to_owned(),
                }),
                Ok(NativeChange::Upsert {
                    sequence: 42,
                    document: IndexableDocument::new("repaired", "repaired shard payload")
                        .with_metadata("blob", &large_meta),
                }),
            ],
            limits,
        )
        .expect("collect sharded batch");

        let sender = codec.clone();
        let mut protect = cx
            .clone()
            .with_blocking_pool_handle(Some(pool.clone()))
            .spawn_blocking_drained(move |worker: Cx| {
                batch.protect(&worker, &sender, gen300, gen301)
            })
            .expect("spawn protect");
        let (receipt, wire) = protect
            .join()
            .await
            .expect("join protect")
            .expect("protect batch");
        assert!(wire.k_source > 5, "multi-symbol source block expected");

        // Corrupt symbol, conflicting duplicate, and insufficient symbols must all fail.
        let mut corrupt = wire.source_symbols.clone();
        corrupt[0].1[0] ^= 0xff;
        let mut conflicting = wire.source_symbols.clone();
        conflicting.push(corrupt[0].clone());
        let insufficient =
            wire.source_symbols[..usize::try_from(wire.k_source - 1).unwrap()].to_vec();

        for bad_symbols in [corrupt, conflicting, insufficient] {
            let res = Box::pin(receipt.prepare_sharded(
                &cx,
                &sharded,
                root.path().join("sharded-bad"),
                codec.clone(),
                bad_symbols,
                limits,
                1,
                pool.clone(),
            ))
            .await;
            assert!(res.is_err(), "damaged/incomplete RaptorQ set must fail");
            assert!(!root.path().join("sharded-bad").exists());
            assert_eq!(
                sharded.snapshot(&cx).await.expect("snap").source_offset(),
                Some(40)
            );
        }

        // Lossy + reordered + duplicated symbol stream must recover cleanly via asupersync::raptorq.
        let mut lossy = wire.source_symbols[2..].to_vec();
        lossy.extend(wire.repair_symbols);
        lossy.reverse();
        lossy.push(lossy[0].clone());

        let candidate = Box::pin(receipt.prepare_sharded(
            &cx,
            &sharded,
            root.path().join("sharded-next"),
            codec.clone(),
            lossy,
            limits,
            1,
            pool.clone(),
        ))
        .await
        .expect("recover sharded batch through asupersync::raptorq");
        let installed = sharded
            .install(&cx, &candidate)
            .await
            .expect("install recovered sharded candidate");
        assert_eq!(installed.generation(), gen301);
        assert_eq!(installed.source_offset(), Some(42));
        assert!(installed.index().vectors().document("removed").is_none());
        assert_eq!(
            installed
                .index()
                .vectors()
                .document("repaired")
                .expect("repaired doc")
                .metadata
                .get("blob")
                .map(String::as_str),
            Some(large_meta.as_str())
        );
    });

    assert_eq!(pool.busy_threads(), 0);
    assert!(runtime.shutdown_timeout(Duration::from_secs(5)));
}

#[test]
fn ucr29_pinned_driver_contracts_available_without_model_files() {
    let contract = NativeReranker::registered_cache_contract()
        .expect("pinned reranker contract must be deterministic without model I/O");
    assert!(
        !contract.is_empty(),
        "registered reranker cache contract must be non-empty"
    );

    // Pinned enum variants must remain publicly exported from the facade crate.
    let models = [
        NativeEmbeddingModel::AllMiniLmL6V2,
        NativeEmbeddingModel::AllMiniLmL6V2F32,
        NativeEmbeddingModel::ParaphraseMultilingualMiniLmL12V2,
    ];
    assert_eq!(models.len(), 3);

    // Missing model directories must fail closed without downloading or falling back to ONNX.
    let empty_dir = tempfile::tempdir().expect("empty dir");
    let embed_err =
        NativeEmbedder::load_model(empty_dir.path(), NativeEmbeddingModel::AllMiniLmL6V2);
    assert!(
        matches!(
            embed_err,
            Err(SearchError::ModelNotFound { .. } | SearchError::ModelLoadFailed { .. })
        ),
        "missing native embedder bundle must fail closed, got {embed_err:?}"
    );
    let rerank_err = NativeReranker::load_registered(empty_dir.path());
    assert!(
        matches!(
            rerank_err,
            Err(SearchError::ModelNotFound { .. } | SearchError::ModelLoadFailed { .. })
        ),
        "missing native reranker bundle must fail closed, got {rerank_err:?}"
    );
}
