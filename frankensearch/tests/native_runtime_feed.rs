//! Public boundary for a host that already has a source log and a CPU pool.
//! Run this integration target in its own process. The last assertion checks
//! that no part of model load, change application or search activated Rayon.
#![cfg(feature = "native-runtime")]

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use frankensearch::native_ann::NativeSearchPhase;
use frankensearch::native_ann::builder::NativeIndexBuilder;
use frankensearch::native_ann::builder::live::{
    NativeChange, NativeChangeBatch, NativeChangeLimits, NativeLiveHybridIndex,
};
use frankensearch::{
    ArtifactGenerationIdentityV1, Embedder, IndexableDocument, NativeEmbedder,
    NativeEmbeddingModel, NativeReranker, RerankDocument, Reranker,
};

// Independent f64 reference from the MS MARCO cross-encoder parity corpus.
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
        let model = NativeEmbedder::load_model(&fixture, profile)
            .unwrap()
            .with_blocking_pool(pool.clone());
        let texts = &frankensearch::embed::model_manifest::MODEL_CONFORMANCE_TEXTS_V1;
        let vectors = runtime.block_on(model.embed_batch(&cx, texts)).unwrap();
        let golden = &model.identity().unwrap().producer.golden_vectors;
        golden.verify_exact_f32(texts, &vectors).unwrap();
        eprintln!(
            "MiniLM vectors={} profile={profile:?} sha256={}",
            vectors.len(),
            golden.vectors_sha256
        );
        model
    };
    // Both precisions use the same source weights. Free the int8 model before
    // building the F32 index so the consumer never holds three models at once.
    drop(verified(NativeEmbeddingModel::AllMiniLmL6V2));
    let embedder = Arc::new(verified(NativeEmbeddingModel::AllMiniLmL6V2F32));
    let reranker = NativeReranker::load_registered(
        std::env::var_os("FRANKENSEARCH_RERANK_MODEL_DIR").expect("MS MARCO fixture"),
    )
    .unwrap()
    .with_blocking_pool(pool.clone());

    let root = tempfile::tempdir().unwrap();
    runtime.block_on(async {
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

        let initial = ArtifactGenerationIdentityV1::new(20, [1; 16]).unwrap();
        let builder = NativeIndexBuilder::new(root.path().join("base"), initial, embedder)
            .unwrap()
            .with_blocking_pool(pool.clone())
            .add_documents([
                IndexableDocument::new("removed", "retired document"),
                IndexableDocument::new(DOCS[1].0, DOCS[1].1),
            ]);
        let live =
            NativeLiveHybridIndex::new(&cx, Box::pin(builder.build_hybrid(&cx)).await.unwrap())
                .unwrap();
        let old = live.snapshot(&cx).await.unwrap();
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
                        document: IndexableDocument::new(DOCS[0].0, DOCS[0].1),
                    }),
                ],
                limits,
            )
        };
        assert!(page(19).is_err(), "a missing event must fail");
        let installed = live
            .apply_changes(
                &cx,
                initial,
                root.path().join("next"),
                [2; 16],
                page(20).unwrap(),
                pool.clone(),
            )
            .await
            .unwrap();
        assert_eq!(installed.generation().sequence, 22);
        assert!(old.index().vectors().document("removed").is_some());
        assert!(installed.index().vectors().document("removed").is_none());
        assert!(
            live.apply_changes(
                &cx,
                initial,
                root.path().join("replay"),
                [3; 16],
                page(20).unwrap(),
                pool.clone()
            )
            .await
            .is_err()
        );
        assert!(!root.path().join("replay").exists());
        let mut query = installed
            .index()
            .progressive_with_reranker_on_pool(&cx, QUERY, 2, &reranker, 2, pool)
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
    });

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
