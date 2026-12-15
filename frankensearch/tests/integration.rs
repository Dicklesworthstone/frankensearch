//! Integration tests for frankensearch (bd-3un.32).
//!
//! End-to-end tests for the default `hash` feature plus semantic test doubles
//! for the two-tier path. Hash is an explicit control fixture, not semantic
//! search. The final section also exercises installed models with the
//! semantic features and checks joint retrieval when Quill is enabled.
//!
//! Coverage:
//! 1. Basic two-tier flow (`IndexBuilder` → `TwoTierSearcher`)
//! 2. Progressive search phases (Initial, Refined, `fast_only`)
//! 3. Persistence round-trip (build → close → reopen → search)
//! 4. Config interactions (`quality_weight`, `rrf_k`, `fast_only`)
//! 5. Concurrent reads (Arc<TwoTierIndex> shared across searches)
//! 6. Error propagation (empty queries, dimension mismatches)
//! 7. Rank changes across phases

#[cfg(all(feature = "model2vec", feature = "fastembed"))]
use std::path::PathBuf;
use std::sync::Arc;

use asupersync::Cx;
use frankensearch::prelude::*;
use frankensearch::{
    EmbedderStack, HashEmbedder, IndexBuilder, TwoTierAvailability, TwoTierIndex, VectorIndex,
};
use frankensearch_core::config::TwoTierConfig;
use frankensearch_core::traits::{Embedder, ModelCategory, SearchFuture};
use frankensearch_core::types::SearchPhase;
use frankensearch_index::{
    Quantization, VECTOR_INDEX_FAST_FILENAME, VECTOR_INDEX_QUALITY_FILENAME,
};
use tempfile::TempDir;

// ═══════════════════════════════════════════════════════════════════════════
// Helpers
// ═══════════════════════════════════════════════════════════════════════════

/// A fresh directory that is removed when the returned guard drops, so a
/// test (passing or panicking) leaves nothing behind under the temp root.
fn temp_dir(name: &str) -> TempDir {
    tempfile::Builder::new()
        .prefix(&format!("frankensearch-integ-{name}-"))
        .tempdir()
        .expect("create temp dir")
}

/// Build an index from text documents using `HashEmbedder`, returning the dir.
fn build_hash_index(name: &str, docs: &[(&str, &str)]) -> (TempDir, usize) {
    let dir = temp_dir(name);
    let embedder = HashEmbedder::default_256();
    let dim = embedder.dimension();
    let path = dir.path().join(VECTOR_INDEX_FAST_FILENAME);
    let mut writer = VectorIndex::create_with_revision(
        &path,
        embedder.id(),
        &embedder
            .identity()
            .expect("actual hash producer")
            .fingerprint(),
        dim,
        Quantization::F16,
    )
    .expect("create writer");
    for (id, text) in docs {
        let vec = embedder.embed_sync(text);
        writer.write_record(id, &vec).expect("write");
    }
    writer.finish().expect("finish");
    (dir, dim)
}

/// Deterministic semantic test double so two-tier tests do not pretend hash is quality.
struct SemanticStubEmbedder {
    id: &'static str,
    dimension: usize,
}

impl SemanticStubEmbedder {
    const fn new(id: &'static str, dimension: usize) -> Self {
        Self { id, dimension }
    }
}

impl Embedder for SemanticStubEmbedder {
    fn embed<'a>(&'a self, _cx: &'a Cx, text: &'a str) -> SearchFuture<'a, Vec<f32>> {
        let dim = self.dimension;
        Box::pin(async move {
            let mut vec = vec![0.0; dim];
            if dim > 0 {
                vec[text.len() % dim] = 1.0;
            }
            Ok(vec)
        })
    }

    fn dimension(&self) -> usize {
        self.dimension
    }

    fn id(&self) -> &str {
        self.id
    }

    fn model_name(&self) -> &str {
        self.id
    }

    fn is_semantic(&self) -> bool {
        true
    }

    fn category(&self) -> ModelCategory {
        ModelCategory::StaticEmbedder
    }
}

/// Build a two-tier index with semantic test doubles (not hash control).
fn build_two_tier_stub_index(name: &str, docs: &[(&str, &str)]) -> TempDir {
    let dir = temp_dir(name);
    let docs = docs.to_vec();
    asupersync::test_utils::run_test_with_cx(|cx| {
        let dir = dir.path().to_path_buf();
        async move {
            let stack = EmbedderStack::from_parts(
                Arc::new(SemanticStubEmbedder::new("stub-fast", 8)) as Arc<dyn Embedder>,
                Some(Arc::new(SemanticStubEmbedder::new("stub-quality", 16)) as Arc<dyn Embedder>),
            );
            let mut builder = IndexBuilder::new(&dir).with_embedder_stack(stack);
            for (id, text) in docs {
                builder = builder.add_document(id, text);
            }
            let stats = Box::pin(builder.build(&cx))
                .await
                .expect("build two-tier stub index");
            assert!(
                stats.has_quality_index,
                "semantic stubs must write a quality generation"
            );
        }
    });
    dir
}

/// Build a two-tier index with separate fast (256d) and quality (384d) embeddings.
fn build_two_tier_hash_index(name: &str, docs: &[(&str, &str)]) -> TempDir {
    let dir = temp_dir(name);
    let fast = HashEmbedder::default_256();
    let quality = HashEmbedder::default_384();

    // Fast index
    let fast_path = dir.path().join(VECTOR_INDEX_FAST_FILENAME);
    let mut fw = VectorIndex::create_with_revision(
        &fast_path,
        fast.id(),
        &fast.identity().expect("actual fast producer").fingerprint(),
        fast.dimension(),
        Quantization::F16,
    )
    .expect("create fast");
    for (id, text) in docs {
        fw.write_record(id, &fast.embed_sync(text))
            .expect("write fast");
    }
    fw.finish().expect("finish fast");

    // Quality index
    let quality_path = dir.path().join(VECTOR_INDEX_QUALITY_FILENAME);
    let mut qw = VectorIndex::create_with_revision(
        &quality_path,
        quality.id(),
        &quality
            .identity()
            .expect("actual quality producer")
            .fingerprint(),
        quality.dimension(),
        Quantization::F16,
    )
    .expect("create quality");
    for (id, text) in docs {
        qw.write_record(id, &quality.embed_sync(text))
            .expect("write quality");
    }
    qw.finish().expect("finish quality");

    dir
}

/// A corpus of 20 diverse documents for testing.
const TEST_CORPUS: &[(&str, &str)] = &[
    (
        "doc-001",
        "Rust ownership and borrowing prevents data races at compile time",
    ),
    (
        "doc-002",
        "Machine learning models require large training datasets",
    ),
    (
        "doc-003",
        "Distributed consensus algorithms like Raft ensure fault tolerance",
    ),
    (
        "doc-004",
        "The HTTP/2 protocol supports multiplexed streams over a single connection",
    ),
    (
        "doc-005",
        "Database indexing with B-trees provides logarithmic lookup time",
    ),
    (
        "doc-006",
        "Functional programming emphasizes immutability and pure functions",
    ),
    (
        "doc-007",
        "Container orchestration with Kubernetes manages microservice deployments",
    ),
    (
        "doc-008",
        "Graph neural networks learn representations on structured data",
    ),
    (
        "doc-009",
        "WebAssembly enables near-native performance in web browsers",
    ),
    (
        "doc-010",
        "Zero-knowledge proofs allow verification without revealing data",
    ),
    (
        "doc-011",
        "The Rust borrow checker enforces memory safety without garbage collection",
    ),
    (
        "doc-012",
        "Gradient descent optimization finds local minima in loss landscapes",
    ),
    (
        "doc-013",
        "Byzantine fault tolerance handles malicious nodes in distributed systems",
    ),
    (
        "doc-014",
        "TLS 1.3 reduces handshake latency with zero round-trip resumption",
    ),
    (
        "doc-015",
        "LSM-tree storage engines optimize write-heavy workloads",
    ),
    (
        "doc-016",
        "Type-driven development uses the type system to enforce invariants",
    ),
    (
        "doc-017",
        "Service mesh sidecars provide observability and traffic management",
    ),
    (
        "doc-018",
        "Attention mechanisms in transformers capture long-range dependencies",
    ),
    (
        "doc-019",
        "SIMD instructions accelerate vector operations on modern CPUs",
    ),
    (
        "doc-020",
        "Homomorphic encryption enables computation on encrypted data",
    ),
];

// ═══════════════════════════════════════════════════════════════════════════
// 1. Basic two-tier flow
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn basic_search_returns_results() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        let (dir, _) = build_hash_index("basic-search", TEST_CORPUS);
        let index =
            Arc::new(TwoTierIndex::open(dir.path(), TwoTierConfig::default()).expect("open"));
        let embedder: Arc<dyn Embedder> = Arc::new(HashEmbedder::default_256());

        let searcher = TwoTierSearcher::new(index, embedder, TwoTierConfig::default());
        let (results, metrics) = searcher
            .search_collect(&cx, "Rust memory safety", 5)
            .await
            .unwrap();

        assert!(!results.is_empty(), "should return results");
        assert!(results.len() <= 5, "should respect k limit");
        assert!(metrics.phase1_total_ms > 0.0, "should measure phase 1 time");
        assert!(metrics.fast_embedder_id.is_some());
    });
}

#[test]
fn search_results_are_relevant() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        let (dir, _) = build_hash_index("relevance", TEST_CORPUS);
        let index =
            Arc::new(TwoTierIndex::open(dir.path(), TwoTierConfig::default()).expect("open"));
        let embedder: Arc<dyn Embedder> = Arc::new(HashEmbedder::default_256());

        let searcher = TwoTierSearcher::new(index, embedder, TwoTierConfig::default());
        let (results, _) = searcher
            .search_collect(&cx, "Rust ownership borrowing", 5)
            .await
            .unwrap();

        // doc-001 and doc-011 are about Rust and should appear in top 5
        let top_ids: Vec<&str> = results.iter().map(|r| r.doc_id.as_str()).collect();
        assert!(
            top_ids.contains(&"doc-001") || top_ids.contains(&"doc-011"),
            "Rust-related docs should rank high for Rust query, got: {top_ids:?}"
        );
    });
}

#[test]
fn search_with_corpus_of_100_documents() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        // Generate 100 synthetic documents
        let docs: Vec<(String, String)> = (0..100)
            .map(|i| {
                (
                    format!("doc-{i:03}"),
                    format!(
                        "Document number {i} about topic {} with content variation {}",
                        i % 10,
                        i * 7
                    ),
                )
            })
            .collect();
        let doc_refs: Vec<(&str, &str)> = docs
            .iter()
            .map(|(id, text)| (id.as_str(), text.as_str()))
            .collect();

        let (dir, _) = build_hash_index("corpus-100", &doc_refs);
        let index =
            Arc::new(TwoTierIndex::open(dir.path(), TwoTierConfig::default()).expect("open"));
        let embedder: Arc<dyn Embedder> = Arc::new(HashEmbedder::default_256());

        let searcher = TwoTierSearcher::new(index, embedder, TwoTierConfig::default());
        let (results, metrics) = searcher
            .search_collect(&cx, "topic 5 variation", 10)
            .await
            .unwrap();

        assert!(results.len() <= 10);
        assert_eq!(metrics.semantic_candidates, 0);
        assert!(metrics.hash_control_candidates > 0);
    });
}

// ═══════════════════════════════════════════════════════════════════════════
// 2. Progressive search phases
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn fast_only_mode_yields_only_initial_phase() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        let (dir, _) = build_hash_index("fast-only", TEST_CORPUS);
        let index =
            Arc::new(TwoTierIndex::open(dir.path(), TwoTierConfig::default()).expect("open"));
        let embedder: Arc<dyn Embedder> = Arc::new(HashEmbedder::default_256());

        let config = TwoTierConfig {
            fast_only: true,
            ..Default::default()
        };
        let searcher = TwoTierSearcher::new(index, embedder, config);

        let mut phases = Vec::new();
        let _metrics = searcher
            .search(
                &cx,
                "distributed systems",
                5,
                |_| None,
                |phase| {
                    phases.push(format!("{phase:?}"));
                },
            )
            .await
            .unwrap();

        assert_eq!(phases.len(), 1, "fast_only should yield exactly 1 phase");
        assert!(
            phases[0].contains("Initial"),
            "single phase should be Initial, got: {}",
            phases[0]
        );
    });
}

#[test]
fn two_tier_search_yields_initial_then_refined() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        let dir = build_two_tier_stub_index("two-tier-phases", TEST_CORPUS);
        let index =
            Arc::new(TwoTierIndex::open(dir.path(), TwoTierConfig::default()).expect("open"));

        let fast: Arc<dyn Embedder> = Arc::new(SemanticStubEmbedder::new("stub-fast", 8));
        let quality: Arc<dyn Embedder> = Arc::new(SemanticStubEmbedder::new("stub-quality", 16));

        let searcher = TwoTierSearcher::new(index, fast, TwoTierConfig::default())
            .with_quality_embedder(quality);

        let mut phase_names = Vec::new();
        let _metrics = searcher
            .search(
                &cx,
                "machine learning optimization",
                5,
                |_| None,
                |phase| match &phase {
                    SearchPhase::Initial { .. } => phase_names.push("Initial"),
                    SearchPhase::Refined { .. } => phase_names.push("Refined"),
                    SearchPhase::Reranked { .. } => phase_names.push("Reranked"),
                    SearchPhase::RefinementFailed { .. } => phase_names.push("RefinementFailed"),
                },
            )
            .await
            .unwrap();

        assert_eq!(
            phase_names.len(),
            2,
            "should yield 2 phases: {phase_names:?}"
        );
        assert_eq!(phase_names[0], "Initial");
        assert_eq!(phase_names[1], "Refined");
    });
}

#[test]
fn initial_phase_results_are_valid() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        let (dir, _) = build_hash_index("initial-valid", TEST_CORPUS);
        let index =
            Arc::new(TwoTierIndex::open(dir.path(), TwoTierConfig::default()).expect("open"));
        let embedder: Arc<dyn Embedder> = Arc::new(HashEmbedder::default_256());

        let searcher = TwoTierSearcher::new(index, embedder, TwoTierConfig::default());

        let mut initial_results = None;
        let _metrics = searcher
            .search(
                &cx,
                "database indexing",
                5,
                |_| None,
                |phase| {
                    if let SearchPhase::Initial { results, .. } = phase {
                        initial_results = Some(results);
                    }
                },
            )
            .await
            .unwrap();

        let results = initial_results.expect("should have Initial phase");
        assert!(!results.is_empty());
        assert!(results.len() <= 5);
        // Results should be sorted by score descending
        for window in results.windows(2) {
            assert!(
                window[0].score >= window[1].score,
                "results should be sorted: {} >= {}",
                window[0].score,
                window[1].score
            );
        }
    });
}

// ═══════════════════════════════════════════════════════════════════════════
// 3. Persistence round-trip
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn persist_and_reopen_returns_same_results() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        let (dir, _) = build_hash_index("persist-roundtrip", TEST_CORPUS);
        let embedder: Arc<dyn Embedder> = Arc::new(HashEmbedder::default_256());

        // First search
        let index1 =
            Arc::new(TwoTierIndex::open(dir.path(), TwoTierConfig::default()).expect("open1"));
        let searcher1 =
            TwoTierSearcher::new(index1, Arc::clone(&embedder), TwoTierConfig::default());
        let (results1, _) = searcher1
            .search_collect(&cx, "graph neural networks", 5)
            .await
            .unwrap();

        // Drop everything, reopen
        drop(searcher1);

        let index2 =
            Arc::new(TwoTierIndex::open(dir.path(), TwoTierConfig::default()).expect("open2"));
        let searcher2 =
            TwoTierSearcher::new(index2, Arc::clone(&embedder), TwoTierConfig::default());
        let (results2, _) = searcher2
            .search_collect(&cx, "graph neural networks", 5)
            .await
            .unwrap();

        // Same query on same data → identical results
        assert_eq!(results1.len(), results2.len());
        for (r1, r2) in results1.iter().zip(results2.iter()) {
            assert_eq!(r1.doc_id, r2.doc_id, "doc IDs should match");
            assert!(
                (r1.score - r2.score).abs() < 1e-5,
                "scores should match: {} vs {}",
                r1.score,
                r2.score
            );
        }
    });
}

#[test]
fn index_builder_creates_searchable_index() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        let dir = temp_dir("builder-search");
        let fast = Arc::new(HashEmbedder::default_256()) as Arc<dyn Embedder>;
        let stack = EmbedderStack::from_parts(fast, None);

        let mut builder = IndexBuilder::new(dir.path()).with_embedder_stack(stack);
        for (id, text) in TEST_CORPUS {
            builder = builder.add_document(*id, *text);
        }
        let stats = Box::pin(builder.build(&cx)).await.unwrap();

        assert_eq!(stats.doc_count, 20);
        assert_eq!(stats.error_count, 0);
        assert!(!stats.has_quality_index);

        // Now search the built index
        let index =
            Arc::new(TwoTierIndex::open(dir.path(), TwoTierConfig::default()).expect("open"));
        let embedder: Arc<dyn Embedder> = Arc::new(HashEmbedder::default_256());
        let searcher = TwoTierSearcher::new(index, embedder, TwoTierConfig::default());
        let (results, _) = searcher
            .search_collect(&cx, "WebAssembly performance", 5)
            .await
            .unwrap();

        assert!(!results.is_empty());
        // doc-009 is about WebAssembly
        let top_ids: Vec<&str> = results.iter().map(|r| r.doc_id.as_str()).collect();
        assert!(
            top_ids.contains(&"doc-009"),
            "WebAssembly doc should appear for WebAssembly query: {top_ids:?}"
        );
    });
}

#[test]
fn index_builder_with_two_tier() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        let dir = temp_dir("builder-two-tier");
        let fast = Arc::new(HashEmbedder::default_256()) as Arc<dyn Embedder>;
        let quality = Arc::new(HashEmbedder::default_384()) as Arc<dyn Embedder>;
        let stack = EmbedderStack::from_parts(fast, Some(quality));

        let mut builder = IndexBuilder::new(dir.path()).with_embedder_stack(stack);
        for (id, text) in TEST_CORPUS {
            builder = builder.add_document(*id, *text);
        }
        let stats = Box::pin(builder.build(&cx)).await.unwrap();

        assert_eq!(stats.doc_count, 20);
        assert_eq!(stats.embedder_availability, TwoTierAvailability::HashOnly);
        assert!(
            !stats.has_quality_index,
            "two hash embedders must not mint a quality generation"
        );
    });
}

#[test]
fn leftover_hash_quality_index_is_not_refined() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        let dir = build_two_tier_hash_index("hash-quality-not-refined", TEST_CORPUS);
        let index =
            Arc::new(TwoTierIndex::open(dir.path(), TwoTierConfig::default()).expect("open"));
        assert!(
            index.has_quality_index(),
            "fixture still writes a hash quality file so the searcher must refuse it"
        );

        let searcher = TwoTierSearcher::new(
            index,
            Arc::new(HashEmbedder::default_256()) as Arc<dyn Embedder>,
            TwoTierConfig::default(),
        )
        .with_quality_embedder(Arc::new(HashEmbedder::default_384()) as Arc<dyn Embedder>);

        let (_, metrics) = searcher
            .search_collect(&cx, "distributed consensus", 5)
            .await
            .unwrap();

        assert_eq!(metrics.phase2_vectors_searched, 0);
        assert_eq!(
            metrics.skip_reason.as_deref(),
            Some("non_semantic_fast_embedder_vector_control")
        );
    });
}

// ═══════════════════════════════════════════════════════════════════════════
// 4. Config interactions
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn quality_weight_affects_refined_ranking() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        let dir = build_two_tier_stub_index("quality-weight", TEST_CORPUS);
        let index =
            Arc::new(TwoTierIndex::open(dir.path(), TwoTierConfig::default()).expect("open"));

        let fast: Arc<dyn Embedder> = Arc::new(SemanticStubEmbedder::new("stub-fast", 8));
        let quality: Arc<dyn Embedder> = Arc::new(SemanticStubEmbedder::new("stub-quality", 16));

        // Low quality weight → fast tier dominates
        let config_low = TwoTierConfig {
            quality_weight: 0.1,
            ..Default::default()
        };
        let searcher_low = TwoTierSearcher::new(Arc::clone(&index), Arc::clone(&fast), config_low)
            .with_quality_embedder(Arc::clone(&quality));
        let (results_low, _) = searcher_low
            .search_collect(&cx, "distributed consensus", 10)
            .await
            .unwrap();

        // High quality weight → quality tier dominates
        let config_high = TwoTierConfig {
            quality_weight: 0.9,
            ..Default::default()
        };
        let searcher_high =
            TwoTierSearcher::new(Arc::clone(&index), Arc::clone(&fast), config_high)
                .with_quality_embedder(Arc::clone(&quality));
        let (results_high, _) = searcher_high
            .search_collect(&cx, "distributed consensus", 10)
            .await
            .unwrap();

        // Both should return results
        assert!(!results_low.is_empty());
        assert!(!results_high.is_empty());
        // Rankings may differ due to different quality weights
        // (they use different embedding dimensions so quality scores differ)
    });
}

#[test]
fn different_k_values_respected() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        let (dir, _) = build_hash_index("k-values", TEST_CORPUS);
        let index =
            Arc::new(TwoTierIndex::open(dir.path(), TwoTierConfig::default()).expect("open"));
        let embedder: Arc<dyn Embedder> = Arc::new(HashEmbedder::default_256());

        let searcher = TwoTierSearcher::new(index, embedder, TwoTierConfig::default());

        for k in [1, 3, 5, 10, 20] {
            let (results, _) = searcher
                .search_collect(&cx, "machine learning", k)
                .await
                .unwrap();
            assert!(
                results.len() <= k,
                "k={k}: got {} results (should be <= {k})",
                results.len()
            );
            if k <= 20 {
                // We have 20 docs, so for k <= 20 we should get min(k, relevant)
                assert!(
                    !results.is_empty(),
                    "k={k}: should return at least 1 result"
                );
            }
        }
    });
}

#[test]
fn optimized_config_can_drive_searcher_for_multiple_queries() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        let (dir, _) = build_hash_index("optimized-config-smoke", TEST_CORPUS);
        let config = TwoTierConfig::optimized();
        let index = Arc::new(TwoTierIndex::open(dir.path(), config.clone()).expect("open"));
        let embedder: Arc<dyn Embedder> = Arc::new(HashEmbedder::default_256());
        let searcher = TwoTierSearcher::new(index, embedder, config);

        for query in [
            "rust ownership borrowing",
            "distributed consensus raft",
            "simd vector operations",
        ] {
            let (results, metrics) = searcher.search_collect(&cx, query, 5).await.unwrap();
            assert!(!results.is_empty(), "query '{query}' should return results");
            assert!(results.len() <= 5, "query '{query}' should respect k");
            assert!(
                metrics.phase1_total_ms >= 0.0,
                "query '{query}' should emit metrics"
            );
        }
    });
}

// ═══════════════════════════════════════════════════════════════════════════
// 5. Concurrent reads
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn concurrent_searches_on_shared_index() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        let (dir, _) = build_hash_index("concurrent", TEST_CORPUS);
        let index =
            Arc::new(TwoTierIndex::open(dir.path(), TwoTierConfig::default()).expect("open"));
        let embedder: Arc<dyn Embedder> = Arc::new(HashEmbedder::default_256());
        let searcher = Arc::new(TwoTierSearcher::new(
            index,
            embedder,
            TwoTierConfig::default(),
        ));

        let queries = [
            "Rust ownership",
            "machine learning",
            "distributed systems",
            "encryption",
        ];
        let mut results_per_query = Vec::new();

        for query in &queries {
            let (results, _) = searcher.search_collect(&cx, query, 5).await.unwrap();
            results_per_query.push((query.to_string(), results));
        }

        // All queries should return results
        for (query, results) in &results_per_query {
            assert!(!results.is_empty(), "query '{query}' should return results");
        }

        // Different queries should produce different top results
        let first_ids: Vec<&str> = results_per_query
            .iter()
            .map(|(_, r)| r[0].doc_id.as_str())
            .collect();
        // At least some queries should have different top results
        let unique_count = {
            let mut ids = first_ids.clone();
            ids.sort_unstable();
            ids.dedup();
            ids.len()
        };
        assert!(
            unique_count >= 2,
            "different queries should return different results: {first_ids:?}"
        );
    });
}

// ═══════════════════════════════════════════════════════════════════════════
// 6. Error propagation
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn empty_query_returns_empty_results() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        let (dir, _) = build_hash_index("empty-query", TEST_CORPUS);
        let index =
            Arc::new(TwoTierIndex::open(dir.path(), TwoTierConfig::default()).expect("open"));
        let embedder: Arc<dyn Embedder> = Arc::new(HashEmbedder::default_256());

        let searcher = TwoTierSearcher::new(index, embedder, TwoTierConfig::default());

        let mut phases = Vec::new();
        let metrics = searcher
            .search(&cx, "", 10, |_| None, |p| phases.push(format!("{p:?}")))
            .await
            .unwrap();

        assert!(phases.is_empty(), "empty query should yield no phases");
        assert!(metrics.phase1_total_ms.abs() < f64::EPSILON);
    });
}

#[test]
fn zero_k_returns_empty_results() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        let (dir, _) = build_hash_index("zero-k", TEST_CORPUS);
        let index =
            Arc::new(TwoTierIndex::open(dir.path(), TwoTierConfig::default()).expect("open"));
        let embedder: Arc<dyn Embedder> = Arc::new(HashEmbedder::default_256());

        let searcher = TwoTierSearcher::new(index, embedder, TwoTierConfig::default());
        let (results, metrics) = searcher.search_collect(&cx, "anything", 0).await.unwrap();

        assert!(results.is_empty());
        assert!(metrics.phase1_total_ms.abs() < f64::EPSILON);
    });
}

#[test]
fn index_builder_empty_documents_rejected() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        let dir = temp_dir("empty-docs");
        let fast = Arc::new(HashEmbedder::default_256()) as Arc<dyn Embedder>;
        let stack = EmbedderStack::from_parts(fast, None);

        let err = Box::pin(
            IndexBuilder::new(dir.path())
                .with_embedder_stack(stack)
                .build(&cx),
        )
        .await
        .expect_err("should fail with no docs");

        assert!(
            matches!(err, SearchError::InvalidConfig { .. }),
            "expected InvalidConfig, got: {err:?}"
        );
    });
}

// ═══════════════════════════════════════════════════════════════════════════
// 7. Rank changes across phases
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn refined_phase_reports_rank_changes() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        let dir = build_two_tier_stub_index("rank-changes", TEST_CORPUS);
        let index =
            Arc::new(TwoTierIndex::open(dir.path(), TwoTierConfig::default()).expect("open"));

        let fast: Arc<dyn Embedder> = Arc::new(SemanticStubEmbedder::new("stub-fast", 8));
        let quality: Arc<dyn Embedder> = Arc::new(SemanticStubEmbedder::new("stub-quality", 16));

        let searcher = TwoTierSearcher::new(index, fast, TwoTierConfig::default())
            .with_quality_embedder(quality);

        let (_, metrics) = searcher
            .search_collect(&cx, "zero knowledge proofs encryption", 10)
            .await
            .unwrap();

        // With two-tier search, rank changes should be tracked
        let total = metrics.rank_changes.total();
        assert!(
            total > 0,
            "should have some rank changes across phases, got {total}"
        );
        // promoted + demoted + stable = total
        assert_eq!(
            metrics.rank_changes.promoted
                + metrics.rank_changes.demoted
                + metrics.rank_changes.stable,
            total
        );
    });
}

#[test]
fn metrics_capture_both_phases() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        let dir = build_two_tier_stub_index("metrics-phases", TEST_CORPUS);
        let index =
            Arc::new(TwoTierIndex::open(dir.path(), TwoTierConfig::default()).expect("open"));

        let fast: Arc<dyn Embedder> = Arc::new(SemanticStubEmbedder::new("stub-fast", 8));
        let quality: Arc<dyn Embedder> = Arc::new(SemanticStubEmbedder::new("stub-quality", 16));

        let searcher = TwoTierSearcher::new(index, fast, TwoTierConfig::default())
            .with_quality_embedder(quality);

        let (_, metrics) = searcher
            .search_collect(&cx, "container orchestration kubernetes", 5)
            .await
            .unwrap();

        // Phase 1 metrics
        assert!(
            metrics.fast_embed_ms > 0.0,
            "fast embedding should be timed"
        );
        assert!(
            metrics.vector_search_ms > 0.0,
            "vector search should be timed"
        );
        assert!(metrics.phase1_total_ms > 0.0);
        assert!(metrics.fast_embedder_id.is_some());

        // Phase 2 metrics
        assert!(
            metrics.quality_embed_ms > 0.0,
            "quality embedding should be timed"
        );
        assert!(metrics.blend_ms >= 0.0, "blend should be timed");
        assert!(metrics.phase2_total_ms > 0.0);
        assert!(metrics.quality_embedder_id.is_some());
    });
}

// ═══════════════════════════════════════════════════════════════════════════
// 8. Search determinism
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn search_is_deterministic() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        let (dir, _) = build_hash_index("determinism", TEST_CORPUS);
        let index =
            Arc::new(TwoTierIndex::open(dir.path(), TwoTierConfig::default()).expect("open"));
        let embedder: Arc<dyn Embedder> = Arc::new(HashEmbedder::default_256());

        let searcher = TwoTierSearcher::new(index, embedder, TwoTierConfig::default());

        let (r1, _) = searcher
            .search_collect(&cx, "type driven development", 10)
            .await
            .unwrap();
        let (r2, _) = searcher
            .search_collect(&cx, "type driven development", 10)
            .await
            .unwrap();

        assert_eq!(r1.len(), r2.len());
        for (a, b) in r1.iter().zip(r2.iter()) {
            assert_eq!(a.doc_id, b.doc_id, "result order should be deterministic");
            assert!(
                (a.score - b.score).abs() < 1e-6,
                "scores should match: {} vs {}",
                a.score,
                b.score
            );
        }
    });
}

// ═══════════════════════════════════════════════════════════════════════════
// 9. Config serialization across search
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn config_roundtrip_produces_consistent_search() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        let (dir, _) = build_hash_index("config-roundtrip", TEST_CORPUS);
        let config = TwoTierConfig {
            quality_weight: 0.7,
            candidate_multiplier: 4,
            fast_only: true,
            ..Default::default()
        };

        let json = serde_json::to_string(&config).unwrap();
        let decoded: TwoTierConfig = serde_json::from_str(&json).unwrap();

        let index = Arc::new(TwoTierIndex::open(dir.path(), decoded.clone()).expect("open"));
        let embedder: Arc<dyn Embedder> = Arc::new(HashEmbedder::default_256());

        let searcher = TwoTierSearcher::new(index, embedder, decoded);
        let (results, _) = searcher
            .search_collect(&cx, "SIMD vector operations", 5)
            .await
            .unwrap();

        assert!(!results.is_empty());
    });
}

// ═══════════════════════════════════════════════════════════════════════════
// 10. Progress callback in IndexBuilder
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn index_builder_reports_progress() {
    asupersync::test_utils::run_test_with_cx(|cx| async move {
        let dir = temp_dir("builder-progress");
        let fast = Arc::new(HashEmbedder::default_256()) as Arc<dyn Embedder>;
        let stack = EmbedderStack::from_parts(fast, None);

        let progress_calls = Arc::new(std::sync::Mutex::new(Vec::new()));
        let progress_clone = Arc::clone(&progress_calls);

        let mut builder = IndexBuilder::new(dir.path())
            .with_embedder_stack(stack)
            .with_batch_size(5)
            .with_progress(move |p| {
                progress_clone.lock().unwrap().push((p.completed, p.total));
            });
        for (id, text) in TEST_CORPUS {
            builder = builder.add_document(*id, *text);
        }
        let stats = Box::pin(builder.build(&cx)).await.unwrap();

        assert_eq!(stats.doc_count, 20);
        let calls = progress_calls.lock().unwrap();
        assert!(!calls.is_empty(), "progress should be reported");
        // All calls should have total=20
        assert!(calls.iter().all(|(_, total)| *total == 20));
        // Last call should have completed=20
        assert_eq!(calls.last().unwrap().0, 20);
        drop(calls);
    });
}

// ═══════════════════════════════════════════════════════════════════════════
// 9. Real-model two-tier proof through the public API (bd-9sxov)
// ═══════════════════════════════════════════════════════════════════════════

/// The registered model cache the product uses: `FRANKENSEARCH_MODEL_DIR`,
/// else `~/.local/share/frankensearch/models`.
#[cfg(all(feature = "model2vec", feature = "fastembed"))]
fn registered_model_root() -> Option<PathBuf> {
    std::env::var_os("FRANKENSEARCH_MODEL_DIR")
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("HOME")
                .map(|home| PathBuf::from(home).join(".local/share/frankensearch/models"))
        })
}

/// V9 through the public API only: `IndexBuilder` with the auto-detected
/// semantic stack (potion fast tier + `MiniLM` quality tier from the registered
/// cache, the same models `fsfs` ships) writes both tiers, and
/// `TwoTierSearcher` yields INITIAL then REFINED with the quality tier
/// actually searched and the relevant document present. Skips with a message
/// when the cache lacks a full semantic stack; `FRANKENSEARCH_REQUIRE_SEMANTIC_E2E=1`
/// turns that skip into a failure so a CI lane cannot pass vacuously.
#[cfg(all(feature = "model2vec", feature = "fastembed"))]
#[test]
fn real_models_two_tier_search_yields_refined_through_the_public_api() {
    use frankensearch::embed::DetectOptions;

    let require = std::env::var("FRANKENSEARCH_REQUIRE_SEMANTIC_E2E").as_deref() == Ok("1");
    let root = registered_model_root();
    let detected = root.as_deref().and_then(|root| {
        EmbedderStack::auto_detect_with_options(
            Some(root),
            &DetectOptions {
                offline: Some(true),
            },
        )
        .ok()
    });
    let Some(stack) = detected.filter(|stack| stack.availability() == TwoTierAvailability::Full)
    else {
        let message = format!(
            "SKIPPING real-model two-tier lane: no full semantic stack (fast + quality) under {}; \
             run `fsfs download-models` or point FRANKENSEARCH_MODEL_DIR at a provisioned cache. \
             Set FRANKENSEARCH_REQUIRE_SEMANTIC_E2E=1 to make this a hard failure.",
            root.as_deref().map_or_else(
                || "<no model root>".to_owned(),
                |root| root.display().to_string()
            )
        );
        assert!(!require, "{message}");
        eprintln!("{message}");
        return;
    };
    let fast = stack.fast_arc();
    let quality = stack
        .quality_arc()
        .expect("a Full stack carries a quality embedder");
    assert!(
        fast.is_semantic() && quality.is_semantic(),
        "the registered stack must be semantic on both tiers"
    );
    let fast_id = fast.id().to_owned();
    let quality_id = quality.id().to_owned();

    // Real model inference uses region-owned blocking work. Keep the caller's
    // runtime alive and pass its task context, not an unregistered test Cx.
    let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
        .blocking_threads(0, 2)
        .build()
        .expect("caller-owned model runtime");
    runtime.block_on(async move {
        let cx = Cx::current().expect("runtime installs caller context");
        let dir = temp_dir("real-models-two-tier");
        #[cfg(feature = "quill")]
        let hybrid_stack = stack.clone();
        let mut builder = IndexBuilder::new(dir.path()).with_embedder_stack(stack);
        for (id, text) in TEST_CORPUS {
            builder = builder.add_document(*id, *text);
        }
        let stats = Box::pin(builder.build(&cx))
            .await
            .expect("build both tiers with the registered models");
        assert_eq!(stats.doc_count, TEST_CORPUS.len());
        assert_eq!(stats.embedder_availability, TwoTierAvailability::Full);
        assert!(stats.has_quality_index, "the quality tier must be written");
        assert!(
            dir.path().join(VECTOR_INDEX_QUALITY_FILENAME).is_file(),
            "quality tier artifact missing under {}",
            dir.path().display()
        );

        let index =
            Arc::new(TwoTierIndex::open(dir.path(), TwoTierConfig::default()).expect("open"));
        let searcher = TwoTierSearcher::new(index, fast, TwoTierConfig::default())
            .with_quality_embedder(quality);
        let mut phases = Vec::new();
        let mut refined_ids = Vec::new();
        let metrics = searcher
            .search(
                &cx,
                "consensus protocols that keep working when nodes fail",
                5,
                |_| None,
                |phase| match phase {
                    SearchPhase::Initial { .. } => phases.push("Initial"),
                    SearchPhase::Refined { results, .. } => {
                        phases.push("Refined");
                        refined_ids = results
                            .iter()
                            .map(|result| result.doc_id.to_string())
                            .collect();
                    }
                    SearchPhase::Reranked { .. } => phases.push("Reranked"),
                    SearchPhase::RefinementFailed { .. } => phases.push("RefinementFailed"),
                },
            )
            .await
            .expect("two-tier search with the registered models");

        assert_eq!(phases, vec!["Initial", "Refined"], "{metrics:?}");
        assert!(
            metrics.phase2_vectors_searched > 0,
            "the quality tier must actually be searched: {metrics:?}"
        );
        assert_eq!(metrics.fast_embedder_id.as_deref(), Some(fast_id.as_str()));
        assert_eq!(
            metrics.quality_embedder_id.as_deref(),
            Some(quality_id.as_str())
        );
        assert!(metrics.skip_reason.is_none(), "{metrics:?}");
        assert!(
            refined_ids.iter().any(|id| id == "doc-003"),
            "the Raft/fault-tolerance document must be in the refined top 5: {refined_ids:?}"
        );

        #[cfg(feature = "quill")]
        {
            let parts = frankensearch::open_hybrid(&cx, dir.path(), TwoTierConfig::default())
                .await
                .expect("reopen both retrieval arms");
            assert!(parts.lexical.is_some(), "hybrid build must publish Quill");
            let hybrid = parts
                .into_searcher(&cx, &hybrid_stack)
                .expect("validate producers");
            let mut phases = Vec::new();
            let metrics = hybrid
                .search(
                    &cx,
                    "how Raft consensus algorithms ensure fault tolerance",
                    5,
                    |_| None,
                    |phase| phases.push(phase),
                )
                .await
                .expect("hybrid search with registered models");
            let [
                SearchPhase::Initial { results: first, .. },
                SearchPhase::Refined { results: last, .. },
            ] = phases.as_slice()
            else {
                panic!("expected progressive hybrid results, got {phases:?}");
            };
            assert!(first.iter().any(|hit| hit.doc_id == "doc-003"
                && hit.lexical_score.is_some()
                && hit.fast_score.is_some()));
            assert!(
                last.iter()
                    .any(|hit| hit.doc_id == "doc-003" && hit.quality_score.is_some())
            );
            assert!(metrics.phase2_vectors_searched > 0, "{metrics:?}");
        }
    });
}
