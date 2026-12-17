//! Public boundary for a host that already has a source log and a CPU pool.
//! Run this integration target in its own process. The last assertion checks
//! that no part of model load, change application or search activated Rayon.
#![cfg(feature = "native-runtime")]

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use frankensearch::native_ann::NativeSearchPhase;
use frankensearch::native_ann::builder::live::{
    NativeChange, NativeChangeBatch, NativeChangeLimits, NativeLiveHybridIndex,
};
use frankensearch::native_ann::builder::sharded::live::NativeLiveShardedHybridIndex;
use frankensearch::native_ann::builder::{NativeHybridReopenLimits, NativeIndexBuilder};
use frankensearch::{
    ArtifactGenerationIdentityV1, Embedder, IndexableDocument, NativeEmbedder,
    NativeEmbeddingModel, NativeReranker, RerankDocument, Reranker, SearchError,
};

// Independent reference token IDs from HuggingFace `tokenizers` for
// `MODEL_CONFORMANCE_TEXTS_V1` (exact tolerance = 0).
const MINILM_REFERENCE_TOKEN_IDS: [&[i64]; 4] = [
    &[101, 7592, 2088, 102],
    &[101, 21641, 3945, 4858, 3141, 4784, 102],
    &[
        101, 8909, 4765, 18095, 1042, 2015, 5737, 1035, 1058, 2475, 102,
    ],
    &[101, 15743, 7668, 5522, 102],
];

// Independent f64 reference from the MS MARCO cross-encoder parity corpus,
// paired with independent HuggingFace `tokenizers` (input_ids, token_type_ids).
// The int8 model uses the same logit tolerance as the registered driver tests.
const QUERY: &str = "how to fix a failing release workflow";
const DOCS: [(&str, &str, f64); 2] = [
    (
        "release",
        "the release pipeline builds cross platform binaries and uploads them to github",
        -9.808_567,
    ),
    (
        "fruit",
        "bananas are a good source of potassium and taste sweet",
        -11.332_987,
    ),
];
const SINGLE_PAIRS: [(&str, &str, f64); 2] = [
    (
        "what is the capital of france",
        "paris is the capital and most populous city of france",
        7.472_003,
    ),
    (
        "rust memory safety",
        "the borrow checker enforces ownership rules at compile time",
        -11.367_251,
    ),
];
const MS_MARCO_REFERENCE_TOKEN_PAIRS: [(&[i64], &[i64]); 4] = [
    (
        &[
            101, 2129, 2000, 8081, 1037, 7989, 2713, 2147, 12314, 102, 1996, 2713, 13117, 16473,
            2892, 4132, 8026, 12086, 1998, 2039, 11066, 2015, 2068, 2000, 21025, 2705, 12083, 102,
        ],
        &[
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        ],
    ),
    (
        &[
            101, 2129, 2000, 8081, 1037, 7989, 2713, 2147, 12314, 102, 26191, 2024, 1037, 2204,
            3120, 1997, 18044, 1998, 5510, 4086, 102,
        ],
        &[
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        ],
    ),
    (
        &[
            101, 2054, 2003, 1996, 3007, 1997, 2605, 102, 3000, 2003, 1996, 3007, 1998, 2087,
            20151, 2103, 1997, 2605, 102,
        ],
        &[0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    ),
    (
        &[
            101, 18399, 3638, 3808, 102, 1996, 17781, 4638, 2121, 16306, 2015, 6095, 3513, 2012,
            4012, 22090, 2051, 102,
        ],
        &[0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    ),
];

fn check_logit(case: usize, actual: Option<f32>, expected: f64) {
    let actual = f64::from(actual.expect("finite MS MARCO logit"));
    eprintln!("MS MARCO case={case} expected={expected} actual={actual}");
    assert!(
        (expected - actual).abs() < 0.6,
        "logit divergence at case {case}"
    );
}

#[test]
#[ignore = "requires pinned MINILM_FIXTURE_DIR and FRANKENSEARCH_RERANK_MODEL_DIR"]
fn native_runtime_change_feed_parity() {
    let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
        .blocking_threads(0, 1)
        .build()
        .unwrap();
    let pool = runtime.blocking_handle().unwrap();
    let cx = runtime.request_cx_with_budget(asupersync::types::Budget::INFINITE);
    let fixture = std::env::var_os("MINILM_FIXTURE_DIR").expect("MiniLM native fixture");
    let verified = |profile| {
        let model = runtime
            .block_on(NativeEmbedder::load_model_on_pool(
                &cx,
                &fixture,
                profile,
                pool.clone(),
            ))
            .unwrap();
        let texts = &frankensearch::embed::model_manifest::MODEL_CONFORMANCE_TEXTS_V1;
        for (idx, (text, expected_ids)) in texts.iter().zip(MINILM_REFERENCE_TOKEN_IDS).enumerate()
        {
            let observed_ids = model.tokenize_ids(text).unwrap();
            assert_eq!(
                observed_ids.as_slice(),
                expected_ids,
                "MiniLM token IDs mismatch at case {idx} ({profile:?})"
            );
        }
        let vectors = runtime.block_on(model.embed_batch(&cx, texts)).unwrap();
        let golden = &model.identity().unwrap().producer.golden_vectors;
        golden.verify_exact_f32(texts, &vectors).unwrap();
        eprintln!(
            "MiniLM vectors={} token_ids={} profile={profile:?} sha256={}",
            vectors.len(),
            MINILM_REFERENCE_TOKEN_IDS.len(),
            golden.vectors_sha256
        );
        model
    };
    // Both precisions use the same source weights. Free the int8 model before
    // building the F32 index so the consumer never holds three models at once.
    drop(verified(NativeEmbeddingModel::AllMiniLmL6V2));
    let embedder = Arc::new(verified(NativeEmbeddingModel::AllMiniLmL6V2F32));
    let reranker = runtime
        .block_on(NativeReranker::load_registered_on_pool(
            &cx,
            std::env::var_os("FRANKENSEARCH_RERANK_MODEL_DIR").expect("MS MARCO fixture"),
            pool.clone(),
        ))
        .unwrap();

    let root = tempfile::tempdir().unwrap();
    let cancel_cx = runtime.request_cx_with_budget(asupersync::types::Budget::INFINITE);
    runtime.block_on(async {
        for (idx, ((_, text, _), (expected_ids, expected_types))) in DOCS
            .into_iter()
            .zip(&MS_MARCO_REFERENCE_TOKEN_PAIRS[..2])
            .enumerate()
        {
            let (ids, types) = reranker.tokenize_pair_ids(QUERY, text).unwrap();
            assert_eq!(ids.as_slice(), *expected_ids, "MS MARCO pair {idx} ids");
            assert_eq!(
                types.as_slice(),
                *expected_types,
                "MS MARCO pair {idx} type_ids"
            );
        }
        for (idx, ((query, text, _), (expected_ids, expected_types))) in SINGLE_PAIRS
            .into_iter()
            .zip(&MS_MARCO_REFERENCE_TOKEN_PAIRS[2..])
            .enumerate()
        {
            let (ids, types) = reranker.tokenize_pair_ids(query, text).unwrap();
            assert_eq!(
                ids.as_slice(),
                *expected_ids,
                "MS MARCO pair {} ids",
                DOCS.len() + idx
            );
            assert_eq!(
                types.as_slice(),
                *expected_types,
                "MS MARCO pair {} type_ids",
                DOCS.len() + idx
            );
        }
        eprintln!(
            "MS MARCO token_pairs={} exact_match=true",
            MS_MARCO_REFERENCE_TOKEN_PAIRS.len()
        );

        let docs = DOCS.map(|(id, text, _)| RerankDocument {
            doc_id: id.to_owned(),
            text: text.to_owned(),
        });
        let ranked = reranker.rerank(&cx, QUERY, &docs).await.unwrap();
        assert_eq!(ranked.len(), docs.len());
        for (rank, (result, (id, _, expected))) in ranked.iter().zip(DOCS).enumerate() {
            assert_eq!(result.doc_id, id);
            check_logit(rank, result.raw_logit, expected);
        }
        for (index, (query, text, expected)) in SINGLE_PAIRS.into_iter().enumerate() {
            let single = [RerankDocument {
                doc_id: "single".into(),
                text: text.into(),
            }];
            let scores = reranker.rerank(&cx, query, &single).await.unwrap();
            assert_eq!(scores.len(), 1);
            check_logit(DOCS.len() + index, scores[0].raw_logit, expected);
        }

        let initial = ArtifactGenerationIdentityV1::new(100, [1; 16]).unwrap();
        let successor = ArtifactGenerationIdentityV1::new(101, [2; 16]).unwrap();
        let builder = NativeIndexBuilder::new(root.path().join("base"), initial, embedder.clone())
            .unwrap()
            .with_blocking_pool(pool.clone())
            .add_documents([
                IndexableDocument::new("removed", "retired document"),
                IndexableDocument::new(DOCS[1].0, DOCS[1].1),
            ]);
        let live = NativeLiveHybridIndex::new_with_source_offset(
            &cx,
            Box::pin(builder.build_hybrid(&cx)).await.unwrap(),
            20,
        )
        .unwrap();
        let old = live.snapshot(&cx).await.unwrap();
        assert_eq!(old.source_offset(), Some(20));
        let limits = NativeChangeLimits {
            max_batch_documents: 1,
            ..Default::default()
        };
        let page = |after| {
            NativeChangeBatch::collect(
                &cx,
                after,
                [
                    Ok(NativeChange::Delete {
                        sequence: 21,
                        id: "removed".into(),
                    }),
                    Ok(NativeChange::Upsert {
                        sequence: 22,
                        document: IndexableDocument::new(DOCS[0].0, DOCS[0].1)
                            .with_metadata("source", "λ\n".repeat(900)),
                    }),
                ],
                limits,
            )
        };
        assert!(page(19).is_err(), "a missing event must fail");
        assert!(
            NativeChangeBatch::collect(
                &cx,
                20,
                [
                    Ok(NativeChange::Delete {
                        sequence: 21,
                        id: "removed".into(),
                    }),
                    Ok(NativeChange::Delete {
                        sequence: 21,
                        id: "removed".into(),
                    }),
                ],
                limits,
            )
            .is_err(),
            "a duplicate sequence must fail"
        );
        assert!(
            NativeChangeBatch::collect(
                &cx,
                20,
                [
                    Ok(NativeChange::Delete {
                        sequence: 22,
                        id: "removed".into(),
                    }),
                    Ok(NativeChange::Delete {
                        sequence: 21,
                        id: "removed".into(),
                    }),
                ],
                limits,
            )
            .is_err(),
            "an out-of-order sequence must fail"
        );
        // Cancel a batch on the bounded 1-worker pool and verify capacity recovers cleanly.
        cancel_cx.cancel_fast(asupersync::CancelKind::User);
        let cancelled = live
            .prepare_changes(
                &cancel_cx,
                initial,
                root.path().join("cancelled-next"),
                ArtifactGenerationIdentityV1::new(105, [5; 16]).unwrap(),
                page(20).unwrap(),
                pool.clone(),
            )
            .await;
        assert!(matches!(cancelled, Err(SearchError::Cancelled { .. })));
        assert_eq!(live.snapshot(&cx).await.unwrap().generation(), initial);
        assert_eq!(live.snapshot(&cx).await.unwrap().source_offset(), Some(20));
        assert_eq!(pool.busy_threads(), 0);
        assert_eq!(pool.pending_count(), 0);

        let candidate = live
            .prepare_changes(
                &cx,
                initial,
                root.path().join("next"),
                successor,
                page(20).unwrap(),
                pool.clone(),
            )
            .await
            .unwrap();
        assert_eq!(live.snapshot(&cx).await.unwrap().generation(), initial);
        assert!(candidate.index().vectors().document(DOCS[0].0).is_some());
        assert_eq!(candidate.source_offset(), Some(22));
        assert_eq!(live.snapshot(&cx).await.unwrap().source_offset(), Some(20));
        // A durable host can seal this complete candidate before it advances
        // its live source offset. Use its one worker for sealing too.
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        let candidate = {
            let mut seal = cx
                .clone()
                .with_blocking_pool_handle(Some(pool.clone()))
                .spawn_blocking_drained(move |worker: frankensearch::Cx| {
                    let receipt = candidate.index().seal_for_reopen(&worker)?;
                    Ok::<_, frankensearch::SearchError>((candidate, receipt))
                })
                .unwrap();
            let (candidate, sealed) = seal.join().await.unwrap().unwrap();
            assert_ne!(sealed.byte_len, 0);
            candidate
        };
        assert_eq!(live.snapshot(&cx).await.unwrap().generation(), initial);
        let installed = live.install(&cx, &candidate).await.unwrap();
        assert_eq!(installed.generation(), successor);
        assert_eq!(installed.source_offset(), Some(22));
        assert_eq!(old.source_offset(), Some(20));
        assert!(old.index().vectors().document("removed").is_some());
        assert!(installed.index().vectors().document("removed").is_none());
        assert!(
            live.apply_changes(
                &cx,
                initial,
                root.path().join("replay"),
                ArtifactGenerationIdentityV1::new(102, [3; 16]).unwrap(),
                page(20).unwrap(),
                pool.clone()
            )
            .await
            .is_err()
        );
        assert!(!root.path().join("replay").exists());
        let mut query = installed
            .index()
            .progressive_with_reranker_on_pool(&cx, QUERY, 2, &reranker, 2, pool.clone())
            .unwrap();
        assert!(matches!(
            query.next_phase().await.unwrap(),
            Some(NativeSearchPhase::Initial { .. })
        ));
        let Some(NativeSearchPhase::Reranked {
            results, evaluated, ..
        }) = query.next_phase().await.unwrap()
        else {
            panic!("a reranked phase is required");
        };
        assert_eq!(evaluated, 2);
        assert_eq!(results.len(), 2);
        for (hit, expected) in results.iter().zip(&ranked) {
            assert_eq!(hit.doc_id, expected.doc_id);
            assert_eq!(hit.rerank_score, Some(expected.score));
        }
        assert!(query.next_phase().await.unwrap().is_none());

        let partitioned =
            NativeIndexBuilder::new(root.path().join("sharded-base"), initial, embedder.clone())
                .unwrap()
                .with_blocking_pool(pool.clone())
                .add_documents([
                    IndexableDocument::new("removed", "retired document"),
                    IndexableDocument::new(DOCS[1].0, DOCS[1].1),
                ]);
        let sharded = NativeLiveShardedHybridIndex::new_with_source_offset(
            &cx,
            Box::pin(partitioned.build_sharded_hybrid(&cx, 1))
                .await
                .unwrap(),
            20,
        )
        .unwrap();
        let pinned = sharded.snapshot(&cx).await.unwrap();
        assert_eq!(pinned.source_offset(), Some(20));
        assert_eq!(pinned.index().vectors().partitions().len(), 2);
        #[cfg(not(feature = "durability"))]
        let candidate = Box::pin(sharded.prepare_changes(
            &cx,
            initial,
            root.path().join("sharded-next"),
            successor,
            page(20).unwrap(),
            1,
            pool.clone(),
        ))
        .await
        .unwrap();
        #[cfg(feature = "durability")]
        let candidate = {
            use frankensearch::durability::{
                CodecFacade, DefaultSymbolCodec, DurabilityConfig, DurabilityMetrics,
            };

            let codec = CodecFacade::new(
                Arc::new(DefaultSymbolCodec),
                DurabilityConfig {
                    symbol_size: 256,
                    ..Default::default()
                },
                Arc::new(DurabilityMetrics::default()),
            )
            .unwrap();
            let batch = page(20).unwrap();
            let sender = codec.clone();
            let mut worker = cx
                .clone()
                .with_blocking_pool_handle(Some(pool.clone()))
                .spawn_blocking_drained(move |child| {
                    batch.protect(&child, &sender, initial, successor)
                })
                .unwrap();
            let (receipt, wire) = worker.join().await.unwrap().unwrap();
            assert!(wire.k_source > 5);
            let prepare = |symbols| {
                receipt.prepare_sharded(
                    &cx,
                    &sharded,
                    root.path().join("sharded-next"),
                    codec.clone(),
                    symbols,
                    limits,
                    1,
                    pool.clone(),
                )
            };
            let mut corrupt = wire.source_symbols.clone();
            corrupt[0].1[0] ^= 1;
            assert!(Box::pin(prepare(corrupt)).await.is_err());
            assert!(!root.path().join("sharded-next").exists());
            assert_eq!(
                sharded.snapshot(&cx).await.unwrap().source_offset(),
                Some(20)
            );
            let mut lossy = wire.source_symbols[2..].to_vec();
            lossy.extend(wire.repair_symbols);
            lossy.reverse();
            lossy.push(lossy[0].clone());
            Box::pin(prepare(lossy)).await.unwrap()
        };
        assert_eq!(sharded.snapshot(&cx).await.unwrap().generation(), initial);
        let next = sharded.install(&cx, &candidate).await.unwrap();
        assert_eq!(next.generation(), installed.generation());
        assert_eq!(next.source_offset(), Some(22));
        assert_eq!(pinned.source_offset(), Some(20));
        assert!(pinned.index().vectors().document("removed").is_some());
        assert!(next.index().vectors().document("removed").is_none());
        assert_eq!(
            next.index().vectors().document(DOCS[0].0).unwrap().metadata,
            installed
                .index()
                .vectors()
                .document(DOCS[0].0)
                .unwrap()
                .metadata
        );
        assert_eq!(
            next.index().vectors().document(DOCS[0].0).unwrap().content,
            DOCS[0].1
        );
        let mut query = next
            .index()
            .progressive_with_reranker_on_pool(&cx, QUERY, 2, &reranker, 2, pool.clone())
            .unwrap();
        assert!(query.next_phase().await.unwrap().is_some());
        let Some(frankensearch::native_ann::NativeShardedSearchPhase::Reranked {
            results,
            evaluated,
            ..
        }) = query.next_phase().await.unwrap()
        else {
            panic!("sharded reranking must deliver the complete updated candidate set");
        };
        assert_eq!(evaluated, 2);
        for (hit, expected) in results.iter().zip(&ranked) {
            assert_eq!(hit.result.doc_id, expected.doc_id);
            assert_eq!(hit.result.rerank_score, Some(expected.score));
        }
        assert_eq!(results.len(), ranked.len());
        assert!(query.next_phase().await.unwrap().is_none());
        #[cfg(feature = "durability")]
        eprintln!("RaptorQ corrupt=refused lost=2 duplicate=1 offset=22 reranked={evaluated}");
        assert!(
            Box::pin(sharded.apply_changes(
                &cx,
                initial,
                root.path().join("sharded-replay"),
                ArtifactGenerationIdentityV1::new(102, [3; 16]).unwrap(),
                page(20).unwrap(),
                1,
                pool.clone(),
            ))
            .await
            .is_err()
        );
        assert!(!root.path().join("sharded-replay").exists());

        // Upstream gap (offset jumps 22 -> 25) is refused until explicit resync,
        // after which contiguous feed ingestion resumes cleanly.
        let post_gap = NativeChangeBatch::collect(
            &cx,
            25,
            [Ok(NativeChange::Upsert {
                sequence: 26,
                document: IndexableDocument::new("resumed", SINGLE_PAIRS[0].1),
            })],
            limits,
        )
        .unwrap();
        let resync_gen = ArtifactGenerationIdentityV1::new(103, [4; 16]).unwrap();
        let resumed_gen = ArtifactGenerationIdentityV1::new(104, [6; 16]).unwrap();
        assert!(
            live.prepare_changes(
                &cx,
                successor,
                root.path().join("gap-refused"),
                resync_gen,
                post_gap,
                pool.clone(),
            )
            .await
            .is_err(),
            "upstream gap must be refused before explicit resync"
        );
        assert!(!root.path().join("gap-refused").exists());
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        {
            let resync_dir = root.path().join("resync-offset-25");
            let resync_built = Box::pin(
                NativeIndexBuilder::new(&resync_dir, resync_gen, embedder)
                    .unwrap()
                    .with_blocking_pool(pool.clone())
                    .add_documents([
                        IndexableDocument::new(DOCS[0].0, DOCS[0].1),
                        IndexableDocument::new(DOCS[1].0, DOCS[1].1),
                    ])
                    .build_hybrid(&cx),
            )
            .await
            .unwrap();
            let mut seal = cx
                .clone()
                .with_blocking_pool_handle(Some(pool.clone()))
                .spawn_blocking_drained(move |worker: frankensearch::Cx| {
                    resync_built.seal_for_reopen(&worker)
                })
                .unwrap();
            let receipt = seal.join().await.unwrap().unwrap();
            let current = live.snapshot(&cx).await.unwrap();
            let resync_candidate = Box::pin(current.prepare_selected_with_source_offset(
                &cx,
                &resync_dir,
                &receipt,
                NativeHybridReopenLimits::default(),
                25,
            ))
            .await
            .unwrap();
            let resynced = live.install(&cx, &resync_candidate).await.unwrap();
            assert_eq!(resynced.source_offset(), Some(25));
            let post_gap_resume = NativeChangeBatch::collect(
                &cx,
                25,
                [Ok(NativeChange::Upsert {
                    sequence: 26,
                    document: IndexableDocument::new("resumed", SINGLE_PAIRS[0].1),
                })],
                limits,
            )
            .unwrap();
            let resumed = live
                .apply_changes(
                    &cx,
                    resync_gen,
                    root.path().join("resumed-offset-26"),
                    resumed_gen,
                    post_gap_resume,
                    pool.clone(),
                )
                .await
                .unwrap();
            assert_eq!(resumed.generation(), resumed_gen);
            assert_eq!(resumed.source_offset(), Some(26));
            assert!(resumed.index().vectors().document("resumed").is_some());
        }
    });
    assert_eq!(pool.busy_threads(), 0);
    assert_eq!(pool.pending_count(), 0);
    assert!(runtime.shutdown_timeout(std::time::Duration::from_secs(5)));

    // A virgin Rayon registry reaches the deliberately refusing spawn hook.
    // An earlier global dispatch would already have claimed it. No worker is
    // created by this check. Keep it last, in this single-test binary.
    static REACHED: AtomicBool = AtomicBool::new(false);
    let probe = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .spawn_handler(|_| {
            REACHED.store(true, Ordering::SeqCst);
            Err(std::io::Error::other("intentional probe refusal"))
        })
        .build_global();
    assert!(
        probe.is_err() && REACHED.load(Ordering::SeqCst),
        "global Rayon pool used"
    );
}
