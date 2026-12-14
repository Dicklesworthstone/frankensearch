use super::*;
use std::collections::BTreeMap;
use std::fs;
use std::future::Future;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::task::{Context, Poll, Waker};

use asupersync::test_utils::run_test_with_cx;
use frankensearch_core::generation::{
    EmbeddingArtifactIdentityV1, EmbeddingIdentityBundleV1, EmbeddingSpaceKindV1,
};
use frankensearch_core::traits::IdentityBoundEmbedding;
use frankensearch_index::native_hnsw::HnswParams;

use crate::native_ann::NativeShardedSearchPhase;
use crate::native_ann::builder::NativeIndexBuilder;
use crate::native_ann::builder::live::{NativeChange, NativeChangeBatch, NativeChangeLimits};
use crate::{Embedder, ModelCategory, SearchFuture};

// Identified deterministic providers exercise real source/FSVI/graph/Quill
// ownership, not model relevance, numerical equivalence or speed.
struct Provider {
    identity: EmbeddingIdentityBundleV1,
    documents: AtomicUsize,
    queries: AtomicUsize,
    dropped: AtomicUsize,
    hold_queries: AtomicBool,
    hold_batches: AtomicBool,
    fail_late: AtomicBool,
}

impl Provider {
    fn new(name: &str, dimension: u32) -> Arc<Self> {
        let mut identity = EmbeddingIdentityBundleV1::explicit_test_model(name, dimension);
        identity.space.kind = EmbeddingSpaceKindV1::Semantic;
        identity.space.hash_control = None;
        identity.space.artifact_manifest_fingerprint = "a".repeat(64);
        identity.space.artifacts = vec![EmbeddingArtifactIdentityV1 {
            role: "weights".to_owned(),
            sha256: "b".repeat(64),
            size: 1,
        }];
        identity.producer.space_fingerprint = identity.space.fingerprint();
        identity.validate().unwrap();
        Arc::new(Self {
            identity,
            documents: AtomicUsize::new(0),
            queries: AtomicUsize::new(0),
            dropped: AtomicUsize::new(0),
            hold_queries: AtomicBool::new(false),
            hold_batches: AtomicBool::new(false),
            fail_late: AtomicBool::new(false),
        })
    }

    fn values(&self, text: &str) -> Vec<f32> {
        let mut values = vec![0.0; self.dimension()];
        values[usize::from(text.contains("vertical"))] = 1.0;
        values
    }
}

struct CountDrop<'a>(&'a AtomicUsize);
impl Drop for CountDrop<'_> {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }
}

impl Embedder for Provider {
    fn embed<'a>(&'a self, _cx: &'a Cx, text: &'a str) -> SearchFuture<'a, Vec<f32>> {
        Box::pin(async move {
            self.queries.fetch_add(1, Ordering::SeqCst);
            let _guard = CountDrop(&self.dropped);
            if self.hold_queries.load(Ordering::SeqCst) {
                std::future::pending::<()>().await;
            }
            Ok(self.values(text))
        })
    }

    fn embed_batch_bound<'a>(
        &'a self,
        _cx: &'a Cx,
        texts: &'a [&'a str],
    ) -> SearchFuture<'a, Vec<IdentityBoundEmbedding>> {
        Box::pin(async move {
            self.documents.fetch_add(texts.len(), Ordering::SeqCst);
            let _guard = CountDrop(&self.dropped);
            if self.hold_batches.load(Ordering::SeqCst) {
                std::future::pending::<()>().await;
            }
            if self.fail_late.load(Ordering::SeqCst)
                && texts.iter().any(|text| text.contains("failuretoken"))
            {
                return Err(invalid(
                    "sharded_live.fixture",
                    "failed",
                    "late quality failure",
                ));
            }
            Ok(texts
                .iter()
                .map(|text| IdentityBoundEmbedding {
                    identity: self.identity.clone(),
                    values: self.values(text),
                })
                .collect())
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
        usize::try_from(self.identity.space.dimension).unwrap()
    }
    fn is_semantic(&self) -> bool {
        true
    }
    fn category(&self) -> ModelCategory {
        ModelCategory::TransformerEmbedder
    }
}

fn generation(sequence: u64) -> ArtifactGenerationIdentityV1 {
    ArtifactGenerationIdentityV1::new(sequence, [0x62; 16]).unwrap()
}

fn sources() -> Vec<IndexableDocument> {
    vec![
        IndexableDocument::new("a", "horizontal").with_metadata("version", "old"),
        IndexableDocument::new("b", "legacytoken vertical"),
        IndexableDocument::new("c", "horizontal"),
        IndexableDocument::new("d", "horizontal"),
    ]
}

async fn build(
    cx: &Cx,
    path: &Path,
    sequence: u64,
    fast: &Arc<Provider>,
    quality: Option<&Arc<Provider>>,
    ann: bool,
) -> NativeBuiltShardedHybridIndex {
    let retrieval = if ann {
        NativeBuildRetrieval::Hnsw {
            params: HnswParams::default(),
            seed: 7,
        }
    } else {
        NativeBuildRetrieval::Exact
    };
    let mut builder = NativeIndexBuilder::new(path, generation(sequence), fast.clone())
        .unwrap()
        .with_fast_storage(NativeBuildPrecision::F16, retrieval)
        .add_documents(sources());
    if let Some(quality) = quality {
        builder = builder
            .with_quality_embedder(quality.clone())
            .unwrap()
            .with_quality_storage(NativeBuildPrecision::F32, retrieval)
            .unwrap();
    }
    builder.build_sharded_hybrid(cx, 2).await.unwrap()
}

async fn fixture(
    cx: &Cx,
    root: &Path,
    ann: bool,
) -> (NativeLiveShardedHybridIndex, Arc<Provider>, Arc<Provider>) {
    let fast = Provider::new("sharded-live-fast", 2);
    let quality = Provider::new("sharded-live-quality", 3);
    let index = build(cx, &root.join("initial"), 1, &fast, Some(&quality), ann).await;
    (
        NativeLiveShardedHybridIndex::new_with_source_offset(cx, index, 1).unwrap(),
        fast,
        quality,
    )
}

fn image(root: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    let mut pending = vec![root.to_path_buf()];
    let mut files = BTreeMap::new();
    while let Some(directory) = pending.pop() {
        for entry in fs::read_dir(directory).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                pending.push(path);
            } else {
                files.insert(
                    path.strip_prefix(root).unwrap().to_path_buf(),
                    fs::read(path).unwrap(),
                );
            }
        }
    }
    files
}

#[test]
fn sharded_change_feed_prepares_a_complete_repartition_before_advancing_the_offset() {
    let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
        .blocking_threads(0, 1)
        .build()
        .unwrap();
    let pool = runtime.blocking_handle().unwrap();
    let cx = runtime.request_cx_with_budget(asupersync::types::Budget::INFINITE);
    runtime.block_on(async {
        let root = tempfile::tempdir().unwrap();
        let (live, fast, quality) = Box::pin(fixture(&cx, root.path(), true)).await;
        let old = live.snapshot(&cx).await.unwrap();
        let before = image(old.index().vectors().directory());
        let limits = NativeChangeLimits {
            max_batch_documents: 1,
            ..Default::default()
        };
        let page = || {
            NativeChangeBatch::collect(
                &cx,
                1,
                [
                    Ok(NativeChange::Delete {
                        sequence: 2,
                        id: "b".into(),
                    }),
                    Ok(NativeChange::Upsert {
                        sequence: 3,
                        document: IndexableDocument::new("aa", "superseded"),
                    }),
                    Ok(NativeChange::Upsert {
                        sequence: 4,
                        document: IndexableDocument::new("aa", "arrival vertical"),
                    }),
                    Ok(NativeChange::Upsert {
                        sequence: 5,
                        document: IndexableDocument::new("a", "horizontal")
                            .with_metadata("version", "new"),
                    }),
                ],
                limits,
            )
            .unwrap()
        };
        assert!(
            NativeChangeBatch::collect(
                &cx,
                1,
                [Ok(NativeChange::Delete {
                    sequence: 3,
                    id: "b".into()
                }),],
                limits
            )
            .is_err()
        );
        assert!(
            NativeChangeBatch::collect(
                &cx,
                1,
                [Ok(NativeChange::Upsert {
                    sequence: 2,
                    document: IndexableDocument::new("x", "oversized")
                }),],
                NativeChangeLimits {
                    max_payload_bytes: 1,
                    ..limits
                }
            )
            .is_err()
        );
        let prepare = |name: &str, expected, nonce, size| {
            live.prepare_changes(
                &cx,
                expected,
                root.path().join(name),
                ArtifactGenerationIdentityV1::new(50, nonce).unwrap(),
                page(),
                size,
                pool.clone(),
            )
        };
        let foreign = ArtifactGenerationIdentityV1::new(1, [0x63; 16]).unwrap();
        for (name, expected, nonce, size) in [
            ("foreign", foreign, [0x64; 16], 1),
            ("reused", old.generation(), old.generation().nonce, 1),
            ("zero", old.generation(), [0x64; 16], 0),
        ] {
            assert!(
                Box::pin(prepare(name, expected, nonce, size))
                    .await
                    .is_err()
            );
            assert!(!root.path().join(name).exists());
        }
        assert_eq!(fast.documents.load(Ordering::SeqCst), 4);
        assert_eq!(quality.documents.load(Ordering::SeqCst), 4);
        let candidate = Box::pin(prepare("next", old.generation(), [0x64; 16], 1))
            .await
            .unwrap();
        assert!(Arc::ptr_eq(
            &old.index,
            &live.snapshot(&cx).await.unwrap().index
        ));
        assert_eq!(candidate.index().vectors().partitions().len(), 4);
        assert!(candidate.index().vectors().document("b").is_none());
        assert_eq!(fast.documents.load(Ordering::SeqCst), 5);
        assert_eq!(quality.documents.load(Ordering::SeqCst), 5);
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        candidate.index().seal_for_reopen(&cx).unwrap();
        assert!(Arc::ptr_eq(
            &old.index,
            &live.snapshot(&cx).await.unwrap().index
        ));
        let installed = live.install(&cx, &candidate).await.unwrap();
        assert_eq!(
            installed.generation(),
            ArtifactGenerationIdentityV1::new(50, [0x64; 16]).unwrap()
        );
        assert_eq!(old.source_offset(), Some(1));
        assert_eq!(candidate.source_offset(), Some(5));
        assert_eq!(installed.source_offset(), Some(5));
        assert_eq!(
            installed.index().vectors().document("a").unwrap().metadata["version"],
            "new"
        );
        let hits = live
            .search_refined(&cx, "arrival vertical", 4)
            .await
            .unwrap();
        assert_rows(&hits.snapshot, &hits.results);
        assert_eq!(hits.results[0].result.doc_id, "aa");
        assert!(
            installed
                .index()
                .lexical()
                .search(&cx, "legacytoken", 4)
                .await
                .unwrap()
                .is_empty()
        );
        assert!(
            Box::pin(prepare("replay", old.generation(), [0x65; 16], 2))
                .await
                .is_err()
        );
        assert!(!root.path().join("replay").exists());
        assert_eq!(image(old.index().vectors().directory()), before);
        assert!(old.index().vectors().document("b").is_some());
    });
}

#[test]
fn sharded_change_feed_refuses_late_failure_stale_preparation_and_stopped_workers() {
    let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
        .blocking_threads(0, 1)
        .build()
        .unwrap();
    let pool = runtime.blocking_handle().unwrap();
    let cx = runtime.request_cx_with_budget(asupersync::types::Budget::INFINITE);
    runtime.block_on(async {
        let root = tempfile::tempdir().unwrap();
        let (live, _, quality) = Box::pin(fixture(&cx, root.path(), false)).await;
        let old = live.snapshot(&cx).await.unwrap();
        let before = image(old.index().vectors().directory());
        let batch = |events| {
            NativeChangeBatch::collect(&cx, 1, events, NativeChangeLimits::default()).unwrap()
        };
        quality.fail_late.store(true, Ordering::SeqCst);
        let failing = batch(vec![Ok(NativeChange::Upsert {
            sequence: 2,
            document: IndexableDocument::new("z", "failuretoken vertical"),
        })]);
        assert!(
            Box::pin(live.apply_changes(
                &cx,
                old.generation(),
                root.path().join("failed"),
                ArtifactGenerationIdentityV1::new(2, [0x63; 16]).unwrap(),
                failing,
                1,
                pool.clone(),
            ))
            .await
            .is_err()
        );
        assert!(root.path().join("failed/shard-000000/fast.fsvi").is_file());
        assert!(!root.path().join("failed/lexical").exists());
        assert!(Arc::ptr_eq(
            &old.index,
            &live.snapshot(&cx).await.unwrap().index
        ));
        assert_eq!(image(old.index().vectors().directory()), before);
        quality.fail_late.store(false, Ordering::SeqCst);
        let candidate = Box::pin(live.prepare_changes(
            &cx,
            old.generation(),
            root.path().join("stale"),
            ArtifactGenerationIdentityV1::new(30, [0x64; 16]).unwrap(),
            batch(vec![
                Ok(NativeChange::Delete {
                    sequence: 2,
                    id: "b".into(),
                }),
                Ok(NativeChange::Delete {
                    sequence: 3,
                    id: "c".into(),
                }),
            ]),
            3,
            pool.clone(),
        ))
        .await
        .unwrap();
        let winner = Box::pin(live.apply_changes(
            &cx,
            old.generation(),
            root.path().join("winner"),
            ArtifactGenerationIdentityV1::new(20, [0x65; 16]).unwrap(),
            batch(vec![Ok(NativeChange::Delete {
                sequence: 2,
                id: "a".into(),
            })]),
            1,
            pool.clone(),
        ))
        .await
        .unwrap();
        assert!(live.install(&cx, &candidate).await.is_err());
        assert!(Arc::ptr_eq(
            &winner.index,
            &live.snapshot(&cx).await.unwrap().index
        ));
        assert!(winner.index().vectors().document("b").is_some());
        assert!(winner.index().vectors().document("a").is_none());
        let stopped = asupersync::runtime::blocking_pool::BlockingPool::new(0, 1);
        assert!(stopped.shutdown_and_wait(std::time::Duration::from_secs(10)));
        let next = NativeChangeBatch::collect(
            &cx,
            2,
            [Ok(NativeChange::Delete {
                sequence: 3,
                id: "b".into(),
            })],
            NativeChangeLimits::default(),
        )
        .unwrap();
        assert!(
            Box::pin(live.prepare_changes(
                &cx,
                winner.generation(),
                root.path().join("stopped"),
                ArtifactGenerationIdentityV1::new(21, [0x66; 16]).unwrap(),
                next,
                1,
                stopped.handle(),
            ))
            .await
            .is_err()
        );
        assert!(!root.path().join("stopped").exists());
        assert!(Arc::ptr_eq(
            &winner.index,
            &live.snapshot(&cx).await.unwrap().index
        ));
    });
}

#[test]
fn sharded_feed_checkpoint_survives_completion_migration_and_repartitioning() {
    let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
        .blocking_threads(0, 1)
        .build()
        .unwrap();
    let pool = runtime.blocking_handle().unwrap();
    let cx = runtime.request_cx_with_budget(asupersync::types::Budget::INFINITE);
    runtime.block_on(async {
        let root = tempfile::tempdir().unwrap();
        let fast = Provider::new("checkpoint-sharded-fast", 2);
        let initial = Box::pin(build(
            &cx,
            &root.path().join("initial"),
            20,
            &fast,
            None,
            false,
        ))
        .await;
        let live = NativeLiveShardedHybridIndex::new_with_source_offset(&cx, initial, 20).unwrap();
        let original = live.snapshot(&cx).await.unwrap();
        let completion = Box::pin(
            original
                .begin_quality_completion(
                    &cx,
                    root.path().join("quality"),
                    generation(21),
                    Provider::new("checkpoint-sharded-quality", 3),
                )
                .unwrap()
                .with_blocking_pool(pool.clone())
                .build(&cx, 3),
        )
        .await
        .unwrap();
        assert_eq!(completion.source_offset(), Some(20));
        let completed = live.install(&cx, &completion).await.unwrap();
        let migration = Box::pin(
            completed
                .begin_model_migration(
                    &cx,
                    root.path().join("models"),
                    generation(22),
                    Provider::new("replacement-sharded-fast", 2),
                    Some(Provider::new("replacement-sharded-quality", 3)),
                )
                .unwrap()
                .build(&cx, 1),
        )
        .await
        .unwrap();
        assert_eq!(migration.source_offset(), Some(20));
        let upgraded = live.install(&cx, &migration).await.unwrap();
        assert_eq!(upgraded.generation().sequence, 22);
        assert_eq!(upgraded.source_offset(), Some(20));
        assert_eq!(upgraded.index().vectors().partitions().len(), 4);
        let page = || {
            NativeChangeBatch::collect(
                &cx,
                20,
                [Ok(NativeChange::Delete {
                    sequence: 21,
                    id: "b".into(),
                })],
                NativeChangeLimits::default(),
            )
            .unwrap()
        };
        let next = ArtifactGenerationIdentityV1::new(40, [0x67; 16]).unwrap();
        let installed = Box::pin(live.apply_changes(
            &cx,
            upgraded.generation(),
            root.path().join("feed"),
            next,
            page(),
            2,
            pool.clone(),
        ))
        .await
        .unwrap();
        assert_eq!(installed.generation(), next);
        assert_eq!(installed.source_offset(), Some(21));
        assert!(installed.index().vectors().document("b").is_none());
        assert_eq!(original.source_offset(), Some(20));
        assert!(original.index().vectors().document("b").is_some());
        assert_refusal(
            Box::pin(live.prepare_changes(
                &cx,
                installed.generation(),
                root.path().join("replay"),
                ArtifactGenerationIdentityV1::new(41, [0x68; 16]).unwrap(),
                page(),
                2,
                pool.clone(),
            ))
            .await
            .unwrap_err(),
            "native_ann.feed.source_offset",
        );
        assert!(!root.path().join("replay").exists());
        // Even a general update with no source edits has no feed attestation.
        let edited = Box::pin(
            installed
                .begin_update(&cx, root.path().join("manual"), generation(41))
                .unwrap()
                .build(&cx, 3),
        )
        .await
        .unwrap();
        assert_eq!(edited.source_offset(), None);
        let edited = live.install(&cx, &edited).await.unwrap();
        let after_edit = NativeChangeBatch::collect(
            &cx,
            21,
            [Ok(NativeChange::Delete {
                sequence: 22,
                id: "a".into(),
            })],
            NativeChangeLimits::default(),
        )
        .unwrap();
        assert_refusal(
            Box::pin(live.prepare_changes(
                &cx,
                edited.generation(),
                root.path().join("unbound"),
                ArtifactGenerationIdentityV1::new(42, [0x69; 16]).unwrap(),
                after_edit,
                2,
                pool,
            ))
            .await
            .unwrap_err(),
            "native_ann.feed.source_offset",
        );
        assert!(!root.path().join("unbound").exists());
        assert_eq!(live.snapshot(&cx).await.unwrap().source_offset(), None);
    });
}

#[cfg(feature = "durability")]
#[test]
fn sharded_change_feed_repairs_before_preparation_and_converges_across_partition_sizes() {
    use frankensearch_durability::{
        CodecFacade, DefaultSymbolCodec, DurabilityConfig, DurabilityMetrics,
    };
    let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
        .blocking_threads(0, 1)
        .build()
        .unwrap();
    let pool = runtime.blocking_handle().unwrap();
    let cx = runtime.request_cx_with_budget(asupersync::types::Budget::INFINITE);
    let codec = CodecFacade::new(
        Arc::new(DefaultSymbolCodec),
        DurabilityConfig {
            symbol_size: 256,
            ..Default::default()
        },
        Arc::new(DurabilityMetrics::default()),
    )
    .unwrap();
    let limits = NativeChangeLimits::default();
    let payload = "λ\n".repeat(900);
    let page = NativeChangeBatch::collect(
        &cx,
        1,
        [
            Ok(NativeChange::Delete {
                sequence: 2,
                id: "b".into(),
            }),
            Ok(NativeChange::Upsert {
                sequence: 3,
                document: IndexableDocument::new("e", "renewed vertical")
                    .with_title("replacement")
                    .with_metadata("payload", &payload),
            }),
        ],
        limits,
    )
    .unwrap();
    let (receipt, wire) = page
        .protect(
            &cx,
            &codec,
            generation(1),
            ArtifactGenerationIdentityV1::new(30, [0x63; 16]).unwrap(),
        )
        .unwrap();
    assert!(wire.k_source > 5);
    let mut lossy = wire.source_symbols[2..].to_vec();
    lossy.extend(wire.repair_symbols.clone());
    lossy.reverse();
    lossy.push(lossy[0].clone());
    runtime.block_on(async {
        let left = tempfile::tempdir().unwrap();
        let right = tempfile::tempdir().unwrap();
        let (a, _, _) = Box::pin(fixture(&cx, left.path(), false)).await;
        let (b, fast, quality) = Box::pin(fixture(&cx, right.path(), false)).await;
        let prepare = |symbols, budget, size| {
            receipt.prepare_sharded(
                &cx,
                &b,
                right.path().join("next"),
                codec.clone(),
                symbols,
                budget,
                size,
                pool.clone(),
            )
        };
        let mut corrupt = wire.source_symbols.clone();
        corrupt[0].1[0] ^= 1;
        let mut conflicting = wire.source_symbols.clone();
        conflicting.push(corrupt[0].clone());
        let tight = NativeChangeLimits {
            max_payload_bytes: 10,
            ..limits
        };
        for (bad, budget, size) in [
            (wire.source_symbols[1..].to_vec(), limits, 3),
            (corrupt, limits, 3),
            (conflicting, limits, 3),
            (lossy.clone(), tight, 3),
            (lossy.clone(), limits, 0),
        ] {
            assert!(Box::pin(prepare(bad, budget, size)).await.is_err());
            assert!(!right.path().join("next").exists());
            assert_eq!(b.snapshot(&cx).await.unwrap().generation(), generation(1));
            assert_eq!(fast.documents.load(Ordering::SeqCst), 4);
            assert_eq!(quality.documents.load(Ordering::SeqCst), 4);
        }
        let candidate = Box::pin(prepare(lossy, limits, 3)).await.unwrap();
        assert_eq!(b.snapshot(&cx).await.unwrap().generation(), generation(1));
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        candidate.index().seal_for_reopen(&cx).unwrap();
        assert_eq!(b.snapshot(&cx).await.unwrap().generation(), generation(1));
        let repaired = b.install(&cx, &candidate).await.unwrap();
        let installed = Box::pin(receipt.apply_sharded(
            &cx,
            &a,
            left.path().join("next"),
            codec.clone(),
            wire.source_symbols.clone(),
            limits,
            1,
            pool.clone(),
        ))
        .await
        .unwrap();
        assert_eq!(repaired.generation(), receipt.successor());
        assert_eq!(repaired.generation(), installed.generation());
        assert_eq!(repaired.source_offset(), Some(3));
        assert_eq!(installed.source_offset(), Some(3));
        assert_eq!(receipt.after(), 1);
        assert_eq!(receipt.through(), 3);
        assert_eq!(repaired.index().vectors().partitions().len(), 2);
        assert_eq!(installed.index().vectors().partitions().len(), 4);
        let a_docs = installed
            .index()
            .vectors()
            .documents()
            .cloned()
            .collect::<Vec<_>>();
        let b_docs = repaired
            .index()
            .vectors()
            .documents()
            .cloned()
            .collect::<Vec<_>>();
        assert_eq!(
            serde_json::to_value(a_docs).unwrap(),
            serde_json::to_value(b_docs).unwrap()
        );
        for live in [&a, &b] {
            let hits = live
                .search_refined(&cx, "renewed vertical", 4)
                .await
                .unwrap();
            assert_rows(&hits.snapshot, &hits.results);
            assert_eq!(hits.results[0].result.doc_id, "e");
        }
        assert!(
            Box::pin(prepare(wire.source_symbols, limits, 3))
                .await
                .is_err()
        );
        assert_eq!(fast.documents.load(Ordering::SeqCst), 5);
        assert_eq!(quality.documents.load(Ordering::SeqCst), 5);
    });
}

#[test]
fn sharded_live_quality_completion_refines_after_repartition_and_refuses_stale_install() {
    run_test_with_cx(|cx| async move {
        let root = tempfile::tempdir().unwrap();
        let fast = Provider::new("completion-sharded-fast", 2);
        let quality = Provider::new("completion-sharded-quality", 3);
        let initial = Box::pin(build(&cx, &root.path().join("old"), 1, &fast, None, true)).await;
        let live = NativeLiveShardedHybridIndex::new(&cx, initial).unwrap();
        let old = live.snapshot(&cx).await.unwrap();
        let original = image(old.index().vectors().directory());
        let completed = Box::pin(
            old.begin_quality_completion(
                &cx,
                root.path().join("complete"),
                generation(2),
                quality.clone(),
            )
            .unwrap()
            .with_batch_size(1)
            .unwrap()
            .with_max_batch_input_bytes(64)
            .unwrap()
            .with_quality_storage(NativeBuildPrecision::F32, NativeBuildRetrieval::Exact)
            .unwrap()
            .build(&cx, 3),
        )
        .await
        .unwrap();
        let stale = Box::pin(
            old.begin_quality_completion(
                &cx,
                root.path().join("stale"),
                generation(4),
                quality.clone(),
            )
            .unwrap()
            .build(&cx, 1),
        )
        .await
        .unwrap();
        assert_eq!(fast.documents.load(Ordering::SeqCst), 4);
        assert_eq!(quality.documents.load(Ordering::SeqCst), 8);
        assert!(Arc::ptr_eq(
            &live.snapshot(&cx).await.unwrap().index,
            &old.index
        ));
        let before = old
            .index()
            .vectors()
            .search_fast(&cx, "vertical", 4)
            .await
            .unwrap();
        let installed = live.install(&cx, &completed).await.unwrap();
        assert_eq!(
            installed.index().vectors().partitions()[0]
                .documents()
                .len(),
            3
        );
        let after = installed
            .index()
            .vectors()
            .search_fast(&cx, "vertical", 4)
            .await
            .unwrap();
        assert_eq!(
            before
                .iter()
                .map(|hit| (&hit.doc_id, hit.score.to_bits()))
                .collect::<Vec<_>>(),
            after
                .iter()
                .map(|hit| (&hit.doc_id, hit.score.to_bits()))
                .collect::<Vec<_>>(),
        );
        let page = live.search_refined(&cx, "vertical", 4).await.unwrap();
        assert_eq!(page.results[0].result.doc_id, "b");
        assert!(
            page.results
                .iter()
                .any(|hit| hit.result.quality_score.is_some())
        );
        assert_rows(&page.snapshot, &page.results);
        let update = Box::pin(
            installed
                .begin_update(&cx, root.path().join("edited"), generation(3))
                .unwrap()
                .upsert_document(
                    IndexableDocument::new("a", "newtoken vertical")
                        .with_metadata("version", "new"),
                )
                .build(&cx, 2),
        )
        .await
        .unwrap();
        let current = live.install(&cx, &update).await.unwrap();
        assert!(
            matches!(live.install(&cx, &stale).await, Err(SearchError::InvalidConfig { field, .. }) if field == "native_ann.sharded_live.expected_current")
        );
        assert!(Arc::ptr_eq(
            &live.snapshot(&cx).await.unwrap().index,
            &current.index
        ));
        assert_eq!(
            current.index().vectors().document("a").unwrap().metadata["version"],
            "new"
        );
        assert_eq!(
            stale.index().vectors().document("a").unwrap().metadata["version"],
            "old"
        );
        assert!(old.index().vectors().quality().is_none());
        assert_eq!(image(old.index().vectors().directory()), original);
    });
}

#[test]
fn sharded_live_quality_completion_failure_never_installs_a_completed_prefix() {
    run_test_with_cx(|cx| async move {
        let root = tempfile::tempdir().unwrap();
        let fast = Provider::new("completion-failure-fast", 2);
        let quality = Provider::new("completion-failure-quality", 3);
        let initial = Box::pin(
            NativeIndexBuilder::new(root.path().join("old"), generation(1), fast.clone())
                .unwrap()
                .add_documents(sources())
                .add_document(IndexableDocument::new("z", "failuretoken vertical"))
                .build_sharded_hybrid(&cx, 2),
        )
        .await
        .unwrap();
        let live = NativeLiveShardedHybridIndex::new(&cx, initial).unwrap();
        let old = live.snapshot(&cx).await.unwrap();
        let original = image(old.index().vectors().directory());
        quality.fail_late.store(true, Ordering::SeqCst);
        let path = root.path().join("failed");
        let outcome = Box::pin(
            old.begin_quality_completion(&cx, &path, generation(2), quality.clone())
                .unwrap()
                .with_batch_size(1)
                .unwrap()
                .build(&cx, 2),
        )
        .await;
        assert!(outcome.is_err());
        assert_eq!(
            quality.documents.load(Ordering::SeqCst),
            5,
            "the final shard must exercise failure after completed earlier shards"
        );
        assert_eq!(fast.documents.load(Ordering::SeqCst), 5);
        assert!(!path.join("native.sharded-hybrid.json").exists());
        assert!(Arc::ptr_eq(
            &live.snapshot(&cx).await.unwrap().index,
            &old.index
        ));
        assert_eq!(image(old.index().vectors().directory()), original);
        assert_eq!(
            live.search(&cx, "legacytoken", 1).await.unwrap().results[0]
                .result
                .doc_id,
            "b"
        );
        quality.fail_late.store(false, Ordering::SeqCst);
        let completed = Box::pin(
            old.begin_quality_completion(
                &cx,
                root.path().join("retry"),
                generation(2),
                quality.clone(),
            )
            .unwrap()
            .build(&cx, 3),
        )
        .await
        .unwrap();
        let installed = live.install(&cx, &completed).await.unwrap();
        assert_eq!(installed.index().vectors().document_count(), 5);
        assert!(installed.index().vectors().quality().is_some());
        assert_eq!(fast.documents.load(Ordering::SeqCst), 5);
    });
}

fn assert_rows(snapshot: &NativeShardedSnapshot, hits: &[NativeShardedResult]) {
    let mut resolved = 0;
    for hit in hits {
        assert!(
            hit.result.index.is_none(),
            "a bare row is ambiguous across partitions"
        );
        assert!(
            snapshot
                .index()
                .vectors()
                .document(&hit.result.doc_id)
                .is_some()
        );
        for (row, quality) in [(hit.fast_row, false), (hit.quality_row, true)] {
            if let Some(row) = row {
                let partition = &snapshot.index().vectors().partitions()[row.shard];
                let tier = if quality {
                    partition.quality().unwrap()
                } else {
                    partition.fast()
                };
                assert_eq!(
                    tier.index
                        .owner
                        .doc_id_at(usize::try_from(row.physical_row).unwrap())
                        .unwrap(),
                    hit.result.doc_id
                );
                resolved += 1;
            }
        }
    }
    assert!(resolved > 0, "fixture must exercise physical provenance");
}

fn assert_refusal(error: SearchError, field: &str) {
    assert!(matches!(error, SearchError::InvalidConfig { field: actual, .. } if actual == field));
}

#[test]
fn repartitioned_install_keeps_old_phases_and_pages_on_their_original_owners() {
    run_test_with_cx(|cx| async move {
        fn send_sync<T: Send + Sync>() {}
        send_sync::<NativeLiveShardedHybridIndex>();
        send_sync::<NativeShardedSnapshot>();
        for ann in [false, true] {
            let root = tempfile::tempdir().unwrap();
            let (live, fast, quality) = fixture(&cx, root.path(), ann).await;
            let old = live.snapshot(&cx).await.unwrap();
            let old_image = image(old.index().vectors().directory());
            let old_page = live.search(&cx, "legacytoken", 4).await.unwrap();
            let mut phases = old.index().progressive(&cx, "legacytoken", 4).unwrap();
            let Some(NativeShardedSearchPhase::Initial { results, .. }) =
                phases.next_phase().await.unwrap()
            else {
                panic!("Initial must precede refinement");
            };
            assert!(results.iter().any(|hit| hit.result.doc_id == "b"));
            assert_rows(&old, &results);
            let candidate = old
                .begin_update(&cx, root.path().join("next"), generation(2))
                .unwrap()
                .delete_document("b")
                .upsert_documents([
                    IndexableDocument::new("a", "horizontal").with_metadata("version", "new"),
                    IndexableDocument::new("aa", "arrival vertical"),
                    IndexableDocument::new("c", "replacement vertical"),
                ])
                .with_batch_size(1)
                .unwrap()
                .with_max_batch_input_bytes(1024)
                .unwrap()
                .build(&cx, 1)
                .await
                .unwrap();
            assert_eq!(fast.documents.load(Ordering::SeqCst), 6);
            assert_eq!(quality.documents.load(Ordering::SeqCst), 6);
            assert!(Arc::ptr_eq(
                &live.snapshot(&cx).await.unwrap().index,
                &old.index
            ));
            assert_eq!(old.index().vectors().partitions().len(), 2);
            assert_eq!(candidate.index().vectors().partitions().len(), 4);
            let installed = live.install(&cx, &candidate).await.unwrap();
            assert_eq!(installed.generation(), generation(2));
            assert!(installed.index().vectors().document("b").is_none());
            assert_eq!(
                installed.index().vectors().document("a").unwrap().metadata["version"],
                "new"
            );
            assert_eq!(
                old.index().vectors().document("a").unwrap().metadata["version"],
                "old"
            );
            assert!(
                installed
                    .index()
                    .lexical()
                    .search(&cx, "legacytoken", 10)
                    .await
                    .unwrap()
                    .is_empty()
            );
            assert_eq!(
                old.index()
                    .lexical()
                    .search(&cx, "legacytoken", 10)
                    .await
                    .unwrap()
                    .len(),
                1
            );
            let before_fast = fast.queries.load(Ordering::SeqCst);
            let before_quality = quality.queries.load(Ordering::SeqCst);
            let fast_page = live.search(&cx, "vertical", 4).await.unwrap();
            assert_eq!(fast.queries.load(Ordering::SeqCst), before_fast + 1);
            assert_eq!(quality.queries.load(Ordering::SeqCst), before_quality);
            let quality_page = live.search_quality(&cx, "vertical", 4).await.unwrap();
            assert_eq!(fast.queries.load(Ordering::SeqCst), before_fast + 1);
            assert_eq!(quality.queries.load(Ordering::SeqCst), before_quality + 1);
            let refined_page = live.search_refined(&cx, "vertical", 4).await.unwrap();
            for page in [fast_page, quality_page, refined_page] {
                assert!(Arc::ptr_eq(&page.snapshot.index, &installed.index));
                assert!(page.results.iter().all(|hit| hit.result.doc_id != "b"));
                assert_rows(&page.snapshot, &page.results);
            }
            let Some(NativeShardedSearchPhase::Refined { results, .. }) =
                phases.next_phase().await.unwrap()
            else {
                panic!("old refinement must retain the original cohort");
            };
            assert!(results.iter().any(|hit| hit.result.doc_id == "b"));
            assert_rows(&old, &results);
            assert_rows(&old_page.snapshot, &old_page.results);
            assert_eq!(old_page.snapshot.generation(), generation(1));
            assert_eq!(image(old.index().vectors().directory()), old_image);
        }
    });
}

#[test]
fn newer_sequences_and_foreign_handles_cannot_overwrite_a_winning_update() {
    run_test_with_cx(|cx| async move {
        let root = tempfile::tempdir().unwrap();
        let (live, fast, quality) = fixture(&cx, root.path(), false).await;
        let old = live.snapshot(&cx).await.unwrap();
        let other = NativeLiveShardedHybridIndex::new(
            &cx,
            build(
                &cx,
                &root.path().join("other"),
                1,
                &fast,
                Some(&quality),
                false,
            )
            .await,
        )
        .unwrap();
        let foreign = other.snapshot(&cx).await.unwrap();
        assert_eq!(foreign.generation(), old.generation());
        assert_eq!(
            foreign
                .index()
                .vectors()
                .fast()
                .owner_witnesses()
                .collect::<Vec<_>>(),
            old.index()
                .vectors()
                .fast()
                .owner_witnesses()
                .collect::<Vec<_>>()
        );
        let winner = old
            .begin_update(&cx, root.path().join("winner"), generation(2))
            .unwrap()
            .upsert_document(IndexableDocument::new("winner", "horizontal"))
            .build(&cx, 3)
            .await
            .unwrap();
        let late = old
            .begin_update(&cx, root.path().join("late"), generation(9))
            .unwrap()
            .upsert_document(IndexableDocument::new("late", "vertical"))
            .build(&cx, 1)
            .await
            .unwrap();
        assert_refusal(
            other.install(&cx, &winner).await.unwrap_err(),
            "native_ann.sharded_live.expected_current",
        );
        assert!(Arc::ptr_eq(
            &other.snapshot(&cx).await.unwrap().index,
            &foreign.index
        ));
        let installed = live.install(&cx, &winner).await.unwrap();
        for candidate in [&late, &winner] {
            assert_refusal(
                live.install(&cx, candidate).await.unwrap_err(),
                "native_ann.sharded_live.expected_current",
            );
        }
        assert!(Arc::ptr_eq(
            &live.snapshot(&cx).await.unwrap().index,
            &installed.index
        ));
        assert!(installed.index().vectors().document("winner").is_some());
        assert!(installed.index().vectors().document("late").is_none());
        assert!(late.index().vectors().document("late").is_some());
        let rebased = installed
            .begin_update(&cx, root.path().join("rebased"), generation(10))
            .unwrap()
            .upsert_document(IndexableDocument::new("late", "vertical"))
            .build(&cx, 2)
            .await
            .unwrap();
        let current = live.install(&cx, &rebased).await.unwrap();
        assert!(current.index().vectors().document("winner").is_some());
        assert!(current.index().vectors().document("late").is_some());
    });
}

#[test]
fn pending_inference_and_builds_do_not_hold_the_selection_lock() {
    run_test_with_cx(|cx| async move {
        let root = tempfile::tempdir().unwrap();
        let (live, fast, quality) = fixture(&cx, root.path(), false).await;
        let old = live.snapshot(&cx).await.unwrap();
        let candidate = old
            .begin_update(&cx, root.path().join("next"), generation(2))
            .unwrap()
            .delete_document("b")
            .build(&cx, 1)
            .await
            .unwrap();
        fast.hold_queries.store(true, Ordering::SeqCst);
        let mut query = Box::pin(live.search(&cx, "vertical", 4));
        assert!(
            query
                .as_mut()
                .poll(&mut Context::from_waker(Waker::noop()))
                .is_pending()
        );
        let mut install = Box::pin(live.install(&cx, &candidate));
        let Poll::Ready(Ok(current)) = install
            .as_mut()
            .poll(&mut Context::from_waker(Waker::noop()))
        else {
            panic!("a pending query must not block the whole-cohort swap");
        };
        drop(install);
        fast.hold_queries.store(false, Ordering::SeqCst);
        let page = live.search_refined(&cx, "horizontal", 4).await.unwrap();
        assert!(Arc::ptr_eq(&page.snapshot.index, &current.index));
        assert!(page.results.iter().all(|hit| hit.result.doc_id != "b"));
        let before = fast.dropped.load(Ordering::SeqCst);
        drop(query);
        assert_eq!(fast.dropped.load(Ordering::SeqCst), before + 1);

        quality.hold_batches.store(true, Ordering::SeqCst);
        let update = current
            .begin_update(&cx, root.path().join("pending"), generation(3))
            .unwrap()
            .upsert_document(IndexableDocument::new("z", "vertical"));
        let mut building = Box::pin(update.build(&cx, 1));
        assert!(
            building
                .as_mut()
                .poll(&mut Context::from_waker(Waker::noop()))
                .is_pending()
        );
        let page = live.search_quality(&cx, "horizontal", 4).await.unwrap();
        assert!(Arc::ptr_eq(&page.snapshot.index, &current.index));
        let before = quality.dropped.load(Ordering::SeqCst);
        drop(building);
        assert_eq!(quality.dropped.load(Ordering::SeqCst), before + 1);
        assert!(
            !root
                .path()
                .join("pending/native.sharded-hybrid.json")
                .exists()
        );
        assert!(Arc::ptr_eq(
            &live.snapshot(&cx).await.unwrap().index,
            &current.index
        ));
    });
}

#[test]
fn cancelled_and_dropped_lock_waiters_preserve_selection_and_candidate() {
    run_test_with_cx(|cx| async move {
        let root = tempfile::tempdir().unwrap();
        let (live, _, _) = fixture(&cx, root.path(), false).await;
        let old = live.snapshot(&cx).await.unwrap();
        let candidate = old
            .begin_update(&cx, root.path().join("next"), generation(2))
            .unwrap()
            .delete_document("b")
            .build(&cx, 1)
            .await
            .unwrap();
        let held = live.current.write(&cx).await.unwrap();
        let mut reader = Box::pin(live.snapshot(&cx));
        assert!(
            reader
                .as_mut()
                .poll(&mut Context::from_waker(Waker::noop()))
                .is_pending()
        );
        drop(reader);
        let mut abandoned = Box::pin(live.install(&cx, &candidate));
        assert!(
            abandoned
                .as_mut()
                .poll(&mut Context::from_waker(Waker::noop()))
                .is_pending()
        );
        drop(abandoned);
        let mut cancelled = Box::pin(live.install(&cx, &candidate));
        assert!(
            cancelled
                .as_mut()
                .poll(&mut Context::from_waker(Waker::noop()))
                .is_pending()
        );
        cx.set_cancel_requested(true);
        assert!(matches!(
            cancelled
                .as_mut()
                .poll(&mut Context::from_waker(Waker::noop())),
            Poll::Ready(Err(SearchError::Cancelled { .. }))
        ));
        drop(cancelled);
        drop(held);
        cx.set_cancel_requested(false);
        assert!(Arc::ptr_eq(
            &live.snapshot(&cx).await.unwrap().index,
            &old.index
        ));
        live.install(&cx, &candidate).await.unwrap();
        cx.set_cancel_requested(true);
        assert!(matches!(
            live.snapshot(&cx).await,
            Err(SearchError::Cancelled { .. })
        ));
        assert!(matches!(
            live.install(&cx, &candidate).await,
            Err(SearchError::Cancelled { .. })
        ));
        cx.set_cancel_requested(false);
        assert_eq!(
            live.snapshot(&cx).await.unwrap().generation(),
            generation(2)
        );
    });
}

#[test]
fn late_required_partition_failure_returns_no_installable_prefix() {
    run_test_with_cx(|cx| async move {
        let root = tempfile::tempdir().unwrap();
        let (live, _, quality) = fixture(&cx, root.path(), true).await;
        let old = live.snapshot(&cx).await.unwrap();
        let before = image(old.index().vectors().directory());
        quality.fail_late.store(true, Ordering::SeqCst);
        let error = old
            .begin_update(&cx, root.path().join("failed"), generation(2))
            .unwrap()
            .upsert_document(IndexableDocument::new("z", "failuretoken vertical"))
            .build(&cx, 1)
            .await
            .unwrap_err();
        assert_refusal(error, "native_ann.sharded_live.fixture");
        assert!(
            root.path().join("failed/shard-000000/fast.fsvi").is_file(),
            "failure must follow a completed early partition"
        );
        assert!(
            !root
                .path()
                .join("failed/native.sharded-hybrid.json")
                .exists()
        );
        assert!(!root.path().join("failed/lexical").exists());
        assert!(Arc::ptr_eq(
            &live.snapshot(&cx).await.unwrap().index,
            &old.index
        ));
        assert_eq!(image(old.index().vectors().directory()), before);
        assert!(
            live.search_refined(&cx, "legacytoken", 4)
                .await
                .unwrap()
                .results
                .iter()
                .any(|hit| hit.result.doc_id == "b")
        );
        quality.fail_late.store(false, Ordering::SeqCst);
        let retry = old
            .begin_update(&cx, root.path().join("retry"), generation(2))
            .unwrap()
            .upsert_document(IndexableDocument::new("z", "failuretoken vertical"))
            .build(&cx, 1)
            .await
            .unwrap();
        assert!(
            live.install(&cx, &retry)
                .await
                .unwrap()
                .index()
                .vectors()
                .document("z")
                .is_some()
        );
    });
}

#[test]
fn invalid_generations_partition_sizes_and_empty_successors_keep_identity_contracts() {
    run_test_with_cx(|cx| async move {
        let root = tempfile::tempdir().unwrap();
        let (live, fast, quality) = fixture(&cx, root.path(), false).await;
        let old = live.snapshot(&cx).await.unwrap();
        let refused = root.path().join("refused");
        assert!(old.begin_update(&cx, &refused, generation(1)).is_err());
        assert!(
            old.begin_update(
                &cx,
                &refused,
                ArtifactGenerationIdentityV1::new(1, [0x63; 16]).unwrap()
            )
            .is_err()
        );
        assert!(
            old.begin_update(&cx, &refused, generation(2))
                .unwrap()
                .build(&cx, 0)
                .await
                .is_err()
        );
        assert!(!refused.exists());
        assert_eq!(fast.documents.load(Ordering::SeqCst), 4);
        assert_eq!(quality.documents.load(Ordering::SeqCst), 4);
        let changed_precision = old
            .begin_update(&cx, root.path().join("precision"), generation(2))
            .unwrap()
            .with_fast_storage(NativeBuildPrecision::F32, NativeBuildRetrieval::Exact)
            .with_quality_storage(NativeBuildPrecision::F32, NativeBuildRetrieval::Exact)
            .unwrap()
            .build(&cx, 1)
            .await
            .unwrap();
        assert_eq!(fast.documents.load(Ordering::SeqCst), 8);
        assert_eq!(quality.documents.load(Ordering::SeqCst), 4);
        let current = live.install(&cx, &changed_precision).await.unwrap();
        let mut delete_all = current
            .begin_update(&cx, root.path().join("empty"), generation(3))
            .unwrap();
        for document in sources() {
            delete_all = delete_all.delete_document(document.id);
        }
        let empty = delete_all.build(&cx, 3).await.unwrap();
        let empty = live.install(&cx, &empty).await.unwrap();
        assert_eq!(empty.index().vectors().document_count(), 0);
        assert_eq!(empty.index().vectors().partitions().len(), 1);
        assert!(empty.index().vectors().quality().is_some());
        assert!(
            live.search_refined(&cx, "vertical", 4)
                .await
                .unwrap()
                .results
                .is_empty()
        );
        assert_eq!(fast.documents.load(Ordering::SeqCst), 8);
        assert_eq!(quality.documents.load(Ordering::SeqCst), 4);
        assert_eq!(old.index().vectors().document_count(), 4);
    });
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn selected_activation_retains_models_and_rejects_stale_replay_after_repartitioning() {
    run_test_with_cx(|cx| async move {
        for ann in [false, true] {
            let root = tempfile::tempdir().unwrap();
            let (live, fast, quality) = fixture(&cx, root.path(), ann).await;
            let old = live.snapshot(&cx).await.unwrap();
            let path = root.path().join("selected");
            let candidate = old
                .begin_update(&cx, &path, generation(2))
                .unwrap()
                .delete_document("b")
                .upsert_document(IndexableDocument::new("new", "arrival vertical"))
                .build(&cx, 1)
                .await
                .unwrap();
            let receipt = candidate.index().seal_for_reopen(&cx).unwrap();
            drop(candidate);
            let before = image(&path);
            let counts = (
                fast.documents.load(Ordering::SeqCst),
                quality.documents.load(Ordering::SeqCst),
            );
            let limits = NativeShardedHybridReopenLimits::default();
            let selected = old
                .prepare_selected_with_source_offset(&cx, &path, &receipt, limits, 77)
                .await
                .unwrap();
            let late = old
                .prepare_selected(&cx, &path, &receipt, limits)
                .await
                .unwrap();
            assert_eq!(selected.source_offset(), Some(77));
            assert_eq!(late.source_offset(), None);
            assert_eq!(selected.index().vectors().partitions().len(), 4);
            for partition in selected.index().vectors().partitions() {
                let original = &old.index().vectors().partitions()[0];
                assert!(Arc::ptr_eq(
                    &partition.fast.embedder,
                    &original.fast.embedder
                ));
                assert!(Arc::ptr_eq(
                    &partition.quality.as_ref().unwrap().embedder,
                    &original.quality.as_ref().unwrap().embedder,
                ));
            }
            assert_eq!(fast.queries.load(Ordering::SeqCst), 0);
            assert_eq!(quality.queries.load(Ordering::SeqCst), 0);
            assert_eq!(
                (
                    fast.documents.load(Ordering::SeqCst),
                    quality.documents.load(Ordering::SeqCst),
                ),
                counts
            );
            assert!(Arc::ptr_eq(
                &live.snapshot(&cx).await.unwrap().index,
                &old.index
            ));
            let current = live.install(&cx, &selected).await.unwrap();
            assert_eq!(current.source_offset(), Some(77));
            assert_refusal(
                live.install(&cx, &late).await.unwrap_err(),
                "native_ann.sharded_live.expected_current",
            );
            assert!(Arc::ptr_eq(
                &live.snapshot(&cx).await.unwrap().index,
                &current.index
            ));
            let page = live.search_refined(&cx, "arrival", 4).await.unwrap();
            assert!(page.results.iter().any(|hit| hit.result.doc_id == "new"));
            assert!(page.results.iter().all(|hit| hit.result.doc_id != "b"));
            assert_rows(&page.snapshot, &page.results);
            assert!(old.index().vectors().document("b").is_some());
            assert_refusal(
                current
                    .prepare_selected(&cx, &path, &receipt, limits)
                    .await
                    .unwrap_err(),
                "native_ann.sharded_live.generation",
            );
            let restarted = NativeBuiltShardedHybridIndex::open_selected(
                &cx,
                &path,
                &receipt,
                fast.clone(),
                Some(quality.clone()),
                limits,
            )
            .await
            .unwrap();
            let restarted =
                NativeLiveShardedHybridIndex::new_with_source_offset(&cx, restarted, 77).unwrap();
            let page = restarted.search_quality(&cx, "arrival", 4).await.unwrap();
            assert_eq!(page.snapshot.generation(), current.generation());
            assert_eq!(page.snapshot.source_offset(), Some(77));
            assert_rows(&page.snapshot, &page.results);
            assert_eq!(image(&path), before);
        }
    });
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn selected_admission_requires_late_artifacts_and_aggregate_limits_before_installation() {
    run_test_with_cx(|cx| async move {
        let root = tempfile::tempdir().unwrap();
        let (live, fast, quality) = fixture(&cx, root.path(), true).await;
        let old = live.snapshot(&cx).await.unwrap();
        let path = root.path().join("selected");
        let candidate = old
            .begin_update(&cx, &path, generation(2))
            .unwrap()
            .upsert_document(IndexableDocument::new("z", "vertical"))
            .build(&cx, 1)
            .await
            .unwrap();
        let receipt = candidate.index().seal_for_reopen(&cx).unwrap();
        let last = candidate.index().vectors().partitions().last().unwrap();
        let artifacts = [
            last.fast().vector_path().to_path_buf(),
            last.fast().graph_path().unwrap().to_path_buf(),
            last.directory().join("native.source.jsonl"),
            path.join("lexical"),
        ];
        drop(candidate);
        let before = image(&path);
        let limits = NativeShardedHybridReopenLimits::default();
        for (ordinal, artifact) in artifacts.iter().enumerate() {
            let saved = root.path().join(format!("saved-artifact-{ordinal}"));
            fs::rename(artifact, &saved).unwrap();
            assert!(
                old.prepare_selected(&cx, &path, &receipt, limits)
                    .await
                    .is_err()
            );
            assert!(Arc::ptr_eq(
                &live.snapshot(&cx).await.unwrap().index,
                &old.index
            ));
            fs::rename(saved, artifact).unwrap();
        }
        let mut wrong = receipt;
        wrong.sha256[0] ^= 1;
        assert!(
            old.prepare_selected(&cx, &path, &wrong, limits)
                .await
                .is_err()
        );
        for fault in 0..3 {
            let mut limited = limits;
            match fault {
                0 => limited.vectors.max_documents = 4,
                1 => limited.vectors.max_shards = 1,
                _ => limited.vectors.max_artifact_bytes = 1,
            }
            assert!(
                old.prepare_selected(&cx, &path, &receipt, limited)
                    .await
                    .is_err()
            );
            assert!(Arc::ptr_eq(
                &live.snapshot(&cx).await.unwrap().index,
                &old.index
            ));
        }
        cx.set_cancel_requested(true);
        assert!(matches!(
            old.prepare_selected(&cx, root.path().join("not-created"), &receipt, limits)
                .await,
            Err(SearchError::Cancelled { .. })
        ));
        cx.set_cancel_requested(false);
        assert!(!root.path().join("not-created").exists());
        let counts = (
            fast.documents.load(Ordering::SeqCst),
            quality.documents.load(Ordering::SeqCst),
        );
        let selected = old
            .prepare_selected(&cx, &path, &receipt, limits)
            .await
            .unwrap();
        live.install(&cx, &selected).await.unwrap();
        assert_eq!(image(&path), before);
        assert_eq!(fast.queries.load(Ordering::SeqCst), 0);
        assert_eq!(quality.queries.load(Ordering::SeqCst), 0);
        assert_eq!(
            (
                fast.documents.load(Ordering::SeqCst),
                quality.documents.load(Ordering::SeqCst)
            ),
            counts
        );
    });
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn selected_topology_producer_and_rollback_failures_leave_the_complete_head_untouched() {
    run_test_with_cx(|cx| async move {
        let root = tempfile::tempdir().unwrap();
        let (live, fast, quality) = fixture(&cx, root.path(), false).await;
        let old = live.snapshot(&cx).await.unwrap();
        let old_receipt = old.index().seal_for_reopen(&cx).unwrap();
        let foreign = Provider::new("same-dimension-other-producer", 2);
        for (name, provider, required_quality) in [
            ("foreign", &foreign, Some(&quality)),
            ("missing-quality", &fast, None),
        ] {
            let path = root.path().join(name);
            let other = build(&cx, &path, 2, provider, required_quality, false).await;
            let receipt = other.seal_for_reopen(&cx).unwrap();
            drop(other);
            assert!(
                old.prepare_selected(
                    &cx,
                    &path,
                    &receipt,
                    NativeShardedHybridReopenLimits::default(),
                )
                .await
                .is_err()
            );
            assert!(Arc::ptr_eq(
                &live.snapshot(&cx).await.unwrap().index,
                &old.index
            ));
        }
        let candidate = old
            .begin_update(&cx, root.path().join("next"), generation(2))
            .unwrap()
            .delete_document("b")
            .build(&cx, 1)
            .await
            .unwrap();
        let current = live.install(&cx, &candidate).await.unwrap();
        assert_refusal(
            current
                .prepare_selected(
                    &cx,
                    old.index().vectors().directory(),
                    &old_receipt,
                    NativeShardedHybridReopenLimits::default(),
                )
                .await
                .unwrap_err(),
            "native_ann.sharded_live.generation",
        );
        assert!(Arc::ptr_eq(
            &live.snapshot(&cx).await.unwrap().index,
            &current.index
        ));
        assert!(current.index().vectors().document("b").is_none());
        assert!(old.index().vectors().document("b").is_some());
    });
}

#[test]
fn old_reranking_keeps_source_text_and_both_row_maps_after_live_replacement() {
    use crate::{RerankDocument, RerankScore, Reranker};
    use std::sync::Mutex;

    #[derive(Default)]
    struct Scorer {
        seen: Mutex<Vec<(String, String)>>,
    }
    impl Reranker for Scorer {
        fn id(&self) -> &'static str {
            "sharded-live-test-reranker"
        }
        fn model_name(&self) -> &str {
            self.id()
        }
        fn rerank<'a>(
            &'a self,
            _cx: &'a Cx,
            _query: &'a str,
            documents: &'a [RerankDocument],
        ) -> SearchFuture<'a, Vec<RerankScore>> {
            Box::pin(async move {
                *self.seen.lock().unwrap() = documents
                    .iter()
                    .map(|document| (document.doc_id.clone(), document.text.clone()))
                    .collect();
                Ok(documents
                    .iter()
                    .enumerate()
                    .map(|(original_rank, document)| RerankScore {
                        doc_id: document.doc_id.clone(),
                        original_rank,
                        score: if document.doc_id == "b" { 1.0 } else { 0.0 },
                        raw_logit: None,
                    })
                    .collect())
            })
        }
    }
    run_test_with_cx(|cx| async move {
        let root = tempfile::tempdir().unwrap();
        let (live, _, _) = fixture(&cx, root.path(), true).await;
        let old = live.snapshot(&cx).await.unwrap();
        let scorer = Scorer::default();
        let mut phases = old
            .index()
            .progressive_with_reranker(&cx, "vertical", 1, &scorer, 4)
            .unwrap();
        assert!(matches!(
            phases.next_phase().await.unwrap(),
            Some(NativeShardedSearchPhase::Initial { .. })
        ));
        assert!(matches!(
            phases.next_phase().await.unwrap(),
            Some(NativeShardedSearchPhase::Refined { .. })
        ));
        assert!(
            scorer.seen.lock().unwrap().is_empty(),
            "reranking must still be lazy"
        );
        let next = old
            .begin_update(&cx, root.path().join("next"), generation(2))
            .unwrap()
            .delete_document("b")
            .upsert_document(IndexableDocument::new("a", "replacement vertical"))
            .build(&cx, 1)
            .await
            .unwrap();
        let current = live.install(&cx, &next).await.unwrap();
        let Some(NativeShardedSearchPhase::Reranked {
            results, evaluated, ..
        }) = phases.next_phase().await.unwrap()
        else {
            panic!("retained rerank phase");
        };
        assert_eq!(evaluated, 4);
        assert_eq!(results[0].result.doc_id, "b");
        assert_rows(&old, &results);
        let seen: BTreeMap<_, _> = scorer.seen.lock().unwrap().iter().cloned().collect();
        assert_eq!(seen["a"], "horizontal");
        assert_eq!(seen["b"], "legacytoken vertical");
        assert!(current.index().vectors().document("b").is_none());
        assert_eq!(
            current.index().vectors().document("a").unwrap().content,
            "replacement vertical"
        );
        assert!(phases.next_phase().await.unwrap().is_none());
    });
}
