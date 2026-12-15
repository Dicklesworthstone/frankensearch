//! Cross-encoder reranking for frankensearch.
//!
//! The pure-Rust [`NativeReranker`] (feature `native`) runs a BERT
//! cross-encoder forward pass on frankentorch tensors — no ONNX / `ort` /
//! native C++ dependency — producing `sigmoid(logit)` relevance scores in
//! `[0, 1]`. An optional `FastEmbed` backend is available behind
//! `fastembed-reranker`.
//!
//! `native-runtime` exposes the same native drivers using a single caller
//! thread for synchronous calls and a caller-owned blocking pool for async
//! calls. Quantization, attention, and projection stay on that worker. This
//! profile takes precedence over `native` if Cargo unifies both features.
//! The tokenizer and vector index still depend on Rayon, but the drivers in
//! this profile do not initialize it or dispatch work to it.
//!
//! [`rerank_step_sync_with_combine_and_admission`] runs the same pipeline with a
//! [`frankensearch_core::traits::SyncRerank`] model on the caller's thread. Its
//! explicit capability context checks cancellation without an async executor.
//! Both execution modes share text compaction, complete-response validation,
//! score explanations and pure-reorder or reciprocal-rank combination.
//!
//! ```text
//! (query, document) → tokenize → frankentorch forward → logit → sigmoid → score ∈ [0, 1]
//! ```

pub mod pipeline;

#[cfg(feature = "fastembed-reranker")]
pub mod fastembed_reranker;

pub use pipeline::{
    DEFAULT_MIN_CANDIDATES, DEFAULT_RRF_COMBINE_K, DEFAULT_TOP_K_RERANK, RerankCombine,
    rerank_step, rerank_step_sync_with_combine_and_admission, rerank_step_with_combine,
    rerank_step_with_combine_and_admission,
};

#[cfg(feature = "fastembed-reranker")]
pub use fastembed_reranker::FastEmbedReranker;

#[cfg(any(feature = "native", feature = "native-runtime"))]
pub mod native;

#[cfg(any(feature = "native", feature = "native-runtime"))]
pub mod native_embedder;

#[cfg(any(feature = "native", feature = "native-runtime"))]
pub use native::NativeReranker;

#[cfg(any(feature = "native", feature = "native-runtime"))]
pub use native_embedder::{NativeEmbedder, NativeEmbeddingModel};

/// Default model directory name for the cross-encoder reranker.
pub const DEFAULT_MODEL_NAME: &str = "rerank-default-v1";

/// Default maximum input token length for cross-encoder query/document pairs.
pub const DEFAULT_MAX_LENGTH: usize = 512;

/// Convert a token-id slice to `i64`, keeping at most `max_length` ids.
///
/// Truncating with `take(max_length)` **before** the `i64` conversion + collect
/// avoids materializing the discarded tail: for a document that tokenizes to far
/// more than `max_length` tokens (common when reranking full document bodies), this
/// is `O(max_length)` instead of `O(total_tokens)`. Byte-identical to
/// `iter().map(i64::from).collect()` followed by `truncate(max_length)` — both yield
/// the first `min(len, max_length)` ids.
#[must_use]
pub fn ids_to_truncated_i64(ids: &[u32], max_length: usize) -> Vec<i64> {
    ids.iter()
        .take(max_length)
        .map(|&id| i64::from(id))
        .collect()
}

/// Shared admission for native model construction. It deliberately owns no
/// runtime, model cache, global executor or inference-specific state.
#[cfg(any(feature = "native", feature = "native-runtime"))]
mod native_loading {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    use asupersync::Cx;
    use asupersync::runtime::JoinError;
    use asupersync::runtime::blocking_pool::BlockingPoolHandle;
    use frankensearch_core::{SearchError, SearchResult, with_cancellation};

    const PHASE: &str = "native.load";

    fn cancelled() -> SearchError {
        SearchError::Cancelled {
            phase: PHASE.to_owned(),
            reason: "native model loading was cancelled or abandoned".to_owned(),
        }
    }

    fn checkpoint(cx: &Cx) -> SearchResult<()> {
        if cx.checkpoint().is_err() || cx.is_cancel_requested() {
            Err(cancelled())
        } else {
            Ok(())
        }
    }

    fn unavailable(reason: &'static str) -> SearchError {
        SearchError::SubsystemError {
            subsystem: PHASE,
            source: reason.into(),
        }
    }

    struct AwaitingLoad(Arc<AtomicBool>);

    impl Drop for AwaitingLoad {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }

    pub async fn run<T, F>(cx: &Cx, pool: BlockingPoolHandle, load: F) -> SearchResult<T>
    where
        T: Send + 'static,
        F: FnOnce(&dyn Fn() -> SearchResult<()>) -> SearchResult<T> + Send + 'static,
    {
        checkpoint(cx)?;
        if pool.is_shutdown() {
            return Err(unavailable("caller-owned blocking pool is shut down"));
        }
        let awaiting = AwaitingLoad(Arc::new(AtomicBool::new(false)));
        let abandoned = Arc::clone(&awaiting.0);
        let request = cx.clone();
        let worker_cx = cx.clone().with_blocking_pool_handle(Some(pool.clone()));
        let mut worker = worker_cx
            .spawn_blocking_drained(move |child: Cx| {
                let check = || {
                    checkpoint(&request)?;
                    checkpoint(&child)?;
                    if abandoned.load(Ordering::Acquire) {
                        return Err(cancelled());
                    }
                    Ok(())
                };
                check()?;
                // Drained dispatch never falls back to the executor. Keep
                // that requirement explicit at the model-work boundary.
                if Cx::is_active() {
                    return Err(unavailable("model loading fell back to an async executor"));
                }
                let model = load(&check);
                check()?;
                model
            })
            .map_err(|_| unavailable("cannot admit native model loading worker"))?;
        let joined = with_cancellation(cx, PHASE, async { Ok(worker.join().await) }).await;
        let outcome = match joined {
            Ok(outcome) => outcome,
            Err(error) => {
                // Cancellation can win before the join's first poll. Explicit
                // abort covers that case. A drained join waits for the closure
                // and its captures, including a running synchronous stage.
                worker.abort();
                let _ = worker.join().await;
                return Err(error);
            }
        };
        checkpoint(cx)?;
        let result = outcome.map_err(|error| match error {
            JoinError::Cancelled(_) if pool.is_shutdown() => {
                unavailable("caller-owned blocking pool shut down during model admission")
            }
            JoinError::Cancelled(_) => cancelled(),
            _ => unavailable("native model loading worker did not complete"),
        })?;
        drop(awaiting);
        result
    }

    #[cfg(test)]
    mod tests {
        use std::future::poll_fn;
        use std::sync::atomic::AtomicUsize;
        use std::task::Poll;
        use std::time::Duration;

        use asupersync::runtime::RuntimeBuilder;
        use asupersync::runtime::blocking_pool::BlockingPool;
        use asupersync::types::Budget;

        use super::*;
        use crate::{NativeEmbedder, NativeEmbeddingModel, NativeReranker};

        #[test]
        fn native_loading_uses_the_supplied_pool_and_preserves_model_errors() {
            let runtime = RuntimeBuilder::current_thread()
                .blocking_threads(0, 1)
                .build()
                .unwrap();
            let pool = runtime.blocking_handle().unwrap();
            let cx = runtime.request_cx_with_budget(Budget::INFINITE);
            let caller = std::thread::current().id();
            let worker = runtime
                .block_on(run(&cx, pool.clone(), |_| {
                    assert!(!Cx::is_active());
                    Ok(std::thread::current().id())
                }))
                .unwrap();
            assert_ne!(worker, caller);

            let directory = tempfile::tempdir().unwrap();
            let missing = directory.path().join("missing");
            assert!(matches!(
                runtime.block_on(NativeEmbedder::load_model_on_pool(
                    &cx,
                    &missing,
                    NativeEmbeddingModel::AllMiniLmL6V2F32,
                    pool.clone(),
                )),
                Err(SearchError::ModelNotFound { .. })
            ));
            assert!(matches!(
                runtime.block_on(NativeReranker::load_registered_on_pool(&cx, missing, pool)),
                Err(SearchError::ModelNotFound { .. })
            ));
            assert!(runtime.shutdown_timeout(Duration::from_secs(5)));
        }

        #[test]
        fn native_loading_rejects_cancellation_and_shutdown_before_model_io() {
            let runtime = RuntimeBuilder::current_thread().build().unwrap();
            let pool = BlockingPool::new(0, 1);
            let cx = runtime.request_cx_with_budget(Budget::INFINITE);
            cx.cancel_fast(asupersync::CancelKind::User);
            let missing = tempfile::tempdir().unwrap();
            assert!(matches!(
                runtime.block_on(NativeEmbedder::load_model_on_pool(
                    &cx,
                    missing.path(),
                    NativeEmbeddingModel::AllMiniLmL6V2,
                    pool.handle(),
                )),
                Err(SearchError::Cancelled { .. })
            ));
            assert!(matches!(
                runtime.block_on(NativeReranker::load_registered_on_pool(
                    &cx,
                    missing.path(),
                    pool.handle(),
                )),
                Err(SearchError::Cancelled { .. })
            ));
            assert_eq!(pool.active_threads(), 0);
            assert!(pool.shutdown_and_wait(Duration::from_secs(2)));
            let fresh = runtime.request_cx_with_budget(Budget::INFINITE);
            assert!(matches!(
                runtime.block_on(NativeEmbedder::load_model_on_pool(
                    &fresh,
                    missing.path(),
                    NativeEmbeddingModel::AllMiniLmL6V2,
                    pool.handle(),
                )),
                Err(SearchError::SubsystemError {
                    subsystem: PHASE,
                    ..
                })
            ));
            assert!(matches!(
                runtime.block_on(NativeReranker::load_registered_on_pool(
                    &fresh,
                    missing.path(),
                    pool.handle(),
                )),
                Err(SearchError::SubsystemError {
                    subsystem: PHASE,
                    ..
                })
            ));
        }

        #[test]
        fn native_loading_shutdown_during_admission_never_runs_the_constructor() {
            let runtime = RuntimeBuilder::current_thread().build().unwrap();
            let pool = BlockingPool::new(0, 1);
            let cx = runtime.request_cx_with_budget(Budget::INFINITE);
            let calls = Arc::new(AtomicUsize::new(0));
            runtime.block_on(async {
                let observed = Arc::clone(&calls);
                let mut pending = Box::pin(run(&cx, pool.handle(), move |_| {
                    observed.fetch_add(1, Ordering::SeqCst);
                    Ok(())
                }));
                // The current-thread runtime has accepted the child task,
                // but cannot submit it until this parent yields execution.
                poll_fn(|task| {
                    assert!(pending.as_mut().poll(task).is_pending());
                    Poll::Ready(())
                })
                .await;
                pool.shutdown();
                assert!(matches!(
                    pending.await,
                    Err(SearchError::SubsystemError {
                        subsystem: PHASE,
                        ..
                    })
                ));
            });
            assert_eq!(calls.load(Ordering::SeqCst), 0);
            assert!(pool.shutdown_and_wait(Duration::from_secs(2)));
        }

        #[test]
        fn native_loading_cancellation_waits_for_admitted_worker_retirement() {
            struct Retired(Arc<AtomicBool>);
            impl Drop for Retired {
                fn drop(&mut self) {
                    self.0.store(true, Ordering::Release);
                }
            }

            let runtime = RuntimeBuilder::current_thread()
                .blocking_threads(0, 1)
                .build()
                .unwrap();
            let cx = runtime.request_cx_with_budget(Budget::INFINITE);
            let started = Arc::new(AtomicBool::new(false));
            let retired = Arc::new(AtomicBool::new(false));
            let inspector =
                runtime.task_inspector(asupersync::observability::TaskInspectorConfig::default());
            let (release_tx, release_rx) = std::sync::mpsc::channel();
            runtime.block_on(async {
                let before: Vec<_> = inspector
                    .list_active_tasks()
                    .into_iter()
                    .map(|task| task.id)
                    .collect();
                let entered = Arc::clone(&started);
                let retirement = Retired(Arc::clone(&retired));
                let mut pending =
                    Box::pin(run(&cx, runtime.blocking_handle().unwrap(), move |_| {
                        let _retirement = retirement;
                        entered.store(true, Ordering::Release);
                        release_rx.recv_timeout(Duration::from_secs(5)).unwrap();
                        Ok(17)
                    }));
                let deadline = std::time::Instant::now() + Duration::from_secs(2);
                poll_fn(|task| {
                    assert!(pending.as_mut().poll(task).is_pending());
                    if started.load(Ordering::Acquire) {
                        Poll::Ready(())
                    } else {
                        assert!(std::time::Instant::now() < deadline, "worker did not start");
                        task.waker().wake_by_ref();
                        Poll::Pending
                    }
                })
                .await;
                let admitted: Vec<_> = inspector
                    .list_active_tasks()
                    .into_iter()
                    .filter(|task| !before.contains(&task.id))
                    .collect();
                assert_eq!(admitted.len(), 1, "one region-owned construction worker");
                let admitted = &admitted[0];
                cx.cancel_fast(asupersync::CancelKind::User);
                let deadline = std::time::Instant::now() + Duration::from_secs(2);
                poll_fn(|task| {
                    assert!(
                        pending.as_mut().poll(task).is_pending(),
                        "cancellation must retain the admitted construction worker"
                    );
                    let current = inspector
                        .inspect_task(admitted.id)
                        .expect("the paused constructor must remain owned by its region");
                    assert!(!current.is_terminal(), "construction is still active");
                    if current.poll_count > admitted.poll_count {
                        // Prove this worker processed cancellation. Its first
                        // Pending poll alone would also pass with soft dispatch.
                        Poll::Ready(())
                    } else {
                        assert!(
                            std::time::Instant::now() < deadline,
                            "cancellation was not dispatched"
                        );
                        task.waker().wake_by_ref();
                        Poll::Pending
                    }
                })
                .await;
                assert!(!retired.load(Ordering::Acquire));
                release_tx.send(()).unwrap();
                assert!(matches!(pending.await, Err(SearchError::Cancelled { .. })));
                assert!(retired.load(Ordering::Acquire));
            });
            assert!(runtime.shutdown_timeout(Duration::from_secs(5)));
        }

        #[test]
        fn native_loading_abandoned_queued_work_never_starts_model_construction() {
            let runtime = RuntimeBuilder::current_thread().build().unwrap();
            let pool = BlockingPool::new(0, 1);
            let cx = runtime.request_cx_with_budget(Budget::INFINITE);
            let (started_tx, started_rx) = std::sync::mpsc::channel();
            let (release_tx, release_rx) = std::sync::mpsc::channel();
            let blocker = pool.spawn(move || {
                started_tx.send(()).unwrap();
                release_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            });
            started_rx.recv_timeout(Duration::from_secs(2)).unwrap();
            let calls = Arc::new(AtomicUsize::new(0));
            runtime.block_on(async {
                let observed = Arc::clone(&calls);
                let mut pending = Box::pin(run(&cx, pool.handle(), move |_| {
                    observed.fetch_add(1, Ordering::SeqCst);
                    Ok(())
                }));
                poll_fn(|task| {
                    assert!(pending.as_mut().poll(task).is_pending());
                    Poll::Ready(())
                })
                .await;
                drop(pending);
                release_tx.send(()).unwrap();
                // Drain the same bounded pool through a live request. Its
                // successful return also proves dropping one load leaves the
                // shared worker available for unrelated model construction.
                assert_eq!(run(&cx, pool.handle(), |_| Ok(17)).await.unwrap(), 17);
            });
            assert_eq!(calls.load(Ordering::SeqCst), 0);
            assert!(blocker.wait_timeout(Duration::from_secs(2)));
            assert!(pool.shutdown_and_wait(Duration::from_secs(2)));
        }

        #[test]
        fn native_loading_late_cancellation_wins_over_success_and_failure() {
            let runtime = RuntimeBuilder::current_thread()
                .blocking_threads(0, 1)
                .build()
                .unwrap();
            for fail in [false, true] {
                let cx = runtime.request_cx_with_budget(Budget::INFINITE);
                let cancel = cx.clone();
                let result =
                    runtime.block_on(run(&cx, runtime.blocking_handle().unwrap(), move |_| {
                        cancel.cancel_fast(asupersync::CancelKind::User);
                        if fail {
                            Err(SearchError::ModelNotFound {
                                name: "fixture".to_owned(),
                            })
                        } else {
                            Ok(17)
                        }
                    }));
                assert!(matches!(result, Err(SearchError::Cancelled { .. })));
            }
            assert!(runtime.shutdown_timeout(Duration::from_secs(5)));
        }
    }
}
