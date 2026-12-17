//! External-consumer qualification suite for pre-scoring visibility scopes.
//!
//! Exercises the public `frankensearch` API across real persisted
//! `GenerationPublisherV1` publications, multi-tier HNSW graphs, registered
//! embedders, partitioned/reordered shard sets, cache warming, rebuilds, index
//! lag, cross-page revocation, empty scopes, unavailable policy providers, and
//! visible-document positive controls.

#![recursion_limit = "256"]
#![allow(clippy::too_many_lines)]

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use asupersync::Cx;
use asupersync::test_utils::run_test_with_cx;
use frankensearch::native_ann::builder::{
    NativeBuildPrecision, NativeBuildRetrieval, NativeIndexBuilder, NativeShardedVisibilityScope,
    NativeVisibilityCursor, NativeVisibilityPage, NativeVisibilityPageOptions,
    NativeVisibilityRevision, NativeVisibilityRevisionProvider, NativeVisibilityScope,
};
use frankensearch::native_ann::{NativeShardSet, NativeSourceWindow, NativeSourceWindowResult};
use frankensearch::{
    Embedder, IndexableDocument, ModelCategory, RerankDocument, RerankScore, Reranker,
    ScoredResult, SearchError, SearchFuture, SearchResult,
};
use frankensearch_core::generation::{
    ArtifactGenerationIdentityV1, EmbedderTierTag, EmbeddingArtifactIdentityV1,
    EmbeddingIdentityBundleV1, EmbeddingSpaceKindV1,
};
use frankensearch_index::native_hnsw::HnswParams;

const PROVIDER_SECRET: &str = "top-secret-policy-provider-internal-token-do-not-leak";
const HIDDEN_SECRET_TOKEN: &str = "classified-hidden-secret-never-visible-42";
const SOURCE_BUDGET: usize = 4 * 1024 * 1024;

#[cfg(target_os = "linux")]
mod persisted_helpers {
    use std::fs::{self, File, OpenOptions};
    use std::io::Write as _;
    use std::os::unix::fs::{DirBuilderExt as _, OpenOptionsExt as _};
    use std::path::Path;
    use std::sync::Arc;

    use asupersync::Cx;
    use frankensearch::native_ann::builder::{
        NativeBuildPrecision, NativeBuildRetrieval, NativeBuiltExactGeneration, NativeIndexBuilder,
    };
    use frankensearch::native_ann::{
        NativeGenerationReceipt, NativeGenerationSavedAttempt, NativeGenerationSnapshot,
    };
    use frankensearch::{
        Embedder, GenerationActivationV1, GenerationPublisherV1, IndexableDocument,
    };
    use frankensearch_core::generation::{
        ArtifactGenerationIdentityV1, CommitRange, EmbedderTierTag, GenerationAuthorityActionV1,
        GenerationRootSecurityProfileV1,
    };
    use frankensearch_index::generation_root::authority_publisher::{
        AUTHORITY_PUBLISHER_LOCK_BYTES_V1, ExpectedAuthorityPairV1, PublicationOutcomeV1,
    };
    use frankensearch_index::generation_root::generation_reader::{
        activation_manifest_path_v1, component_object_path_v1,
    };
    use frankensearch_index::generation_root::{
        GENERATION_ROOT_AUTHORITY_FILE_BYTES, GenerationRootAnchorLayout, QualifiedGenerationRoot,
    };
    use frankensearch_index::native_hnsw::HnswParams;

    pub const IMAGE_BUDGET: usize = 32 * 1024 * 1024;
    pub const PROFILE: GenerationRootSecurityProfileV1 =
        GenerationRootSecurityProfileV1::CooperativeLocal;

    pub fn qualified_tempdir() -> tempfile::TempDir {
        use std::os::unix::fs::PermissionsExt as _;

        let base = std::env::var_os("FRANKENSEARCH_TEST_TMPDIR")
            .or_else(|| std::env::var_os("HOME"))
            .expect("a qualified test directory or HOME is required");
        tempfile::Builder::new()
            .prefix("frankensearch-visibility-qual-")
            .permissions(fs::Permissions::from_mode(0o700))
            .tempdir_in(base)
            .unwrap()
    }

    pub fn create_root(path: &Path) -> QualifiedGenerationRoot {
        fs::DirBuilder::new().mode(0o700).create(path).unwrap();
        for (name, size) in [
            ("LOCK", AUTHORITY_PUBLISHER_LOCK_BYTES_V1),
            ("AUTHORITY", GENERATION_ROOT_AUTHORITY_FILE_BYTES),
        ] {
            let mut file = OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(path.join(name))
                .unwrap();
            file.write_all(&vec![0; usize::try_from(size).unwrap()])
                .unwrap();
            file.sync_all().unwrap();
        }
        File::open(path).unwrap().sync_all().unwrap();
        File::open(path.parent().unwrap())
            .unwrap()
            .sync_all()
            .unwrap();
        QualifiedGenerationRoot::admit(
            path,
            GenerationRootAnchorLayout::new(AUTHORITY_PUBLISHER_LOCK_BYTES_V1).unwrap(),
        )
        .expect("qualified Linux ext4/btrfs root is required")
    }

    pub async fn build_progressive_hnsw_generation(
        cx: &Cx,
        work: &Path,
        sequence: u64,
        nonce_byte: u8,
        fast: Arc<dyn Embedder>,
        quality: Arc<dyn Embedder>,
        docs: Vec<IndexableDocument>,
    ) -> NativeBuiltExactGeneration {
        let params = HnswParams::default();
        let retrieval = NativeBuildRetrieval::Hnsw { params, seed: 42 };
        let checkpoint = CommitRange {
            low: 1,
            high: sequence.saturating_add(10),
        };
        NativeIndexBuilder::new(
            work,
            ArtifactGenerationIdentityV1::new(sequence, [nonce_byte; 16]).unwrap(),
            fast,
        )
        .unwrap()
        .with_fast_storage(NativeBuildPrecision::F32, retrieval)
        .with_quality_embedder(quality)
        .unwrap()
        .with_quality_storage(NativeBuildPrecision::F32, retrieval)
        .unwrap()
        .add_documents(docs)
        .build_progressive_generation(cx, checkpoint, IMAGE_BUDGET)
        .await
        .unwrap()
    }

    pub async fn build_single_tier_generation(
        cx: &Cx,
        work: &Path,
        sequence: u64,
        nonce_byte: u8,
        embedder: Arc<dyn Embedder>,
        docs: Vec<IndexableDocument>,
    ) -> NativeBuiltExactGeneration {
        let checkpoint = CommitRange {
            low: 1,
            high: sequence.saturating_add(10),
        };
        NativeIndexBuilder::new(
            work,
            ArtifactGenerationIdentityV1::new(sequence, [nonce_byte; 16]).unwrap(),
            embedder,
        )
        .unwrap()
        .with_fast_storage(NativeBuildPrecision::F32, NativeBuildRetrieval::Exact)
        .add_documents(docs)
        .build_exact_generation(cx, EmbedderTierTag::Fast, checkpoint, IMAGE_BUDGET)
        .await
        .unwrap()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn publish_and_open(
        cx: &Cx,
        root: &QualifiedGenerationRoot,
        root_path: &Path,
        root_id: [u8; 16],
        receipt_path: &Path,
        built: &NativeBuiltExactGeneration,
        schema: &str,
        previous: Option<&NativeGenerationSnapshot>,
        tag: u8,
    ) -> (NativeGenerationReceipt, Arc<NativeGenerationSnapshot>) {
        let candidate = built
            .candidate(
                [tag; 16],
                previous.map(NativeGenerationSnapshot::authority),
                GenerationAuthorityActionV1::Activate,
                [tag; 32],
            )
            .unwrap();
        built.validate_candidate(cx, &candidate).unwrap();
        for (role, receipt) in candidate.manifest().components().iter() {
            root.stage_immutable_file(
                &component_object_path_v1(role, receipt.sha256).unwrap(),
                &built.component_bytes(role).unwrap(),
            )
            .unwrap();
        }
        root.stage_immutable_file(
            &activation_manifest_path_v1(candidate.authority().object_id).unwrap(),
            candidate.manifest_bytes(),
        )
        .unwrap();
        let mut publisher = GenerationPublisherV1::new(root, root_id, [tag; 16], PROFILE).unwrap();
        let attempt = publisher
            .prepare_attempt(
                &candidate,
                previous.map_or_else(ExpectedAuthorityPairV1::default, |snapshot| {
                    snapshot.retained_snapshot().authority_pair()
                }),
                [tag; 16],
                [tag; 16],
            )
            .unwrap();
        let receipt = NativeGenerationReceipt {
            schema: schema.to_owned(),
            root: root_path.to_path_buf(),
            root_id,
            profile: PROFILE.as_str().to_owned(),
            authority: candidate.authority().canonical_bytes().to_vec(),
            generation: built.binding().generation(),
            identity: built.binding().frozen_identity().clone(),
            tier: built.metadata().vector_artifacts[0].embedder_tier,
            quality_identity: built
                .quality_binding()
                .map(|binding| binding.frozen_identity().clone()),
            quality_documents: None,
            documents: built.metadata().total_documents,
            image_bytes: u64::try_from(IMAGE_BUDGET).unwrap(),
            attempt: Some(NativeGenerationSavedAttempt {
                writer_id: attempt.writer_id,
                attempt_id: attempt.attempt_id,
                expected_first: attempt
                    .expected
                    .first
                    .map(|slot| slot.authority.canonical_bytes().to_vec()),
                expected_second: attempt
                    .expected
                    .second
                    .map(|slot| slot.authority.canonical_bytes().to_vec()),
                idempotency_key: attempt.idempotency_key,
                requires_floor: false,
            }),
        };
        receipt.validate().unwrap();
        fs::write(receipt_path, serde_json::to_vec(&receipt).unwrap()).unwrap();
        let result = publisher
            .publish_prepared(
                cx,
                &candidate,
                &attempt,
                None,
                u64::try_from(IMAGE_BUDGET).unwrap(),
            )
            .unwrap();
        assert!(matches!(
            result.publication,
            PublicationOutcomeV1::Committed { .. }
        ));
        assert!(matches!(
            result.activation,
            Some(GenerationActivationV1::Installed(_))
        ));
        let loaded = NativeGenerationReceipt::read(receipt_path).unwrap();
        let snapshot = Arc::new(loaded.open(cx, IMAGE_BUDGET).unwrap());
        (loaded, snapshot)
    }
}

/// Deterministic two-tier semantic embedder whose vectors exercise genuine
/// HNSW neighborhoods, ties, and cross-generation mutations.
struct DeterministicTierEmbedder {
    identity: EmbeddingIdentityBundleV1,
    tier: EmbedderTierTag,
    calls: AtomicUsize,
}

impl DeterministicTierEmbedder {
    fn new(tier: EmbedderTierTag) -> Self {
        let quality = tier == EmbedderTierTag::Quality;
        let mut identity = EmbeddingIdentityBundleV1::explicit_test_model(
            if quality {
                "visibility-qual-quality"
            } else {
                "visibility-qual-fast"
            },
            4,
        );
        identity.space.kind = EmbeddingSpaceKindV1::Semantic;
        identity.space.hash_control = None;
        identity.space.artifact_manifest_fingerprint = if quality { "e" } else { "a" }.repeat(64);
        identity.space.artifacts = vec![EmbeddingArtifactIdentityV1 {
            role: "weights".to_owned(),
            sha256: if quality { "f" } else { "b" }.repeat(64),
            size: 1,
        }];
        identity.producer.space_fingerprint = identity.space.fingerprint();
        identity.validate().unwrap();
        Self {
            identity,
            tier,
            calls: AtomicUsize::new(0),
        }
    }

    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }

    fn reset_calls(&self) {
        self.calls.store(0, Ordering::SeqCst);
    }

    fn vector_for(&self, text: &str) -> Vec<f32> {
        let raw = if text.contains("hidden-super-neighbor") {
            // Near-perfect cosine alignment with the query vector; hidden docs
            // would dominate HNSW neighborhoods if not excluded before scoring.
            [0.999, 0.044, 0.0, 0.0]
        } else if text.contains("vec-boosted") {
            [0.99, 0.14, 0.0, 0.0]
        } else if text.contains("vec-tie") {
            // Exact vector tie across multiple eligible docs to exercise
            // deterministic tie-breaking across pages and reordered shards.
            if self.tier == EmbedderTierTag::Quality {
                [0.72, 0.69, 0.05, 0.0]
            } else {
                [0.80, 0.60, 0.0, 0.0]
            }
        } else if text.contains("vec-alpha") {
            if self.tier == EmbedderTierTag::Quality {
                [0.88, 0.45, 0.15, 0.0]
            } else {
                [0.92, 0.39, 0.0, 0.0]
            }
        } else if text.contains("vec-beta") {
            if self.tier == EmbedderTierTag::Quality {
                [0.95, 0.25, 0.19, 0.0]
            } else {
                [0.75, 0.66, 0.0, 0.0]
            }
        } else if text.contains("vec-gamma") {
            if self.tier == EmbedderTierTag::Quality {
                [0.60, 0.78, 0.18, 0.0]
            } else {
                [0.65, 0.76, 0.0, 0.0]
            }
        } else if text.contains("cohort") || text.contains("retry") {
            [1.0, 0.0, 0.0, 0.0]
        } else {
            [0.10, 0.20, 0.97, 0.0]
        };
        let norm = raw.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
        raw.into_iter().map(|v| v / norm).collect()
    }
}

impl Embedder for DeterministicTierEmbedder {
    fn identity(&self) -> SearchResult<&EmbeddingIdentityBundleV1> {
        Ok(&self.identity)
    }

    fn embed<'a>(&'a self, _cx: &'a Cx, text: &'a str) -> SearchFuture<'a, Vec<f32>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let vector = self.vector_for(text);
        Box::pin(async move { Ok(vector) })
    }

    fn dimension(&self) -> usize {
        4
    }

    fn id(&self) -> &str {
        &self.identity.space.logical_model_id
    }

    fn model_name(&self) -> &str {
        self.id()
    }

    fn is_semantic(&self) -> bool {
        true
    }

    fn category(&self) -> ModelCategory {
        ModelCategory::TransformerEmbedder
    }
}

/// Deterministic recording reranker that asserts no hidden text or ID ever
/// reaches cross-encoder scoring and computes scores deterministically from
/// eligible candidate text.
#[derive(Default)]
struct AuditingReranker {
    seen_ids: Mutex<Vec<String>>,
    seen_hidden: AtomicBool,
}

impl AuditingReranker {
    fn seen_ids(&self) -> Vec<String> {
        self.seen_ids.lock().unwrap().clone()
    }

    fn clear(&self) {
        self.seen_ids.lock().unwrap().clear();
        self.seen_hidden.store(false, Ordering::SeqCst);
    }

    fn saw_hidden(&self) -> bool {
        self.seen_hidden.load(Ordering::SeqCst)
    }
}

impl Reranker for AuditingReranker {
    fn rerank<'a>(
        &'a self,
        _cx: &'a Cx,
        _query: &'a str,
        documents: &'a [RerankDocument],
    ) -> SearchFuture<'a, Vec<RerankScore>> {
        Box::pin(async move {
            {
                let mut seen = self.seen_ids.lock().unwrap();
                for doc in documents {
                    seen.push(doc.doc_id.clone());
                }
            }
            let mut out = Vec::with_capacity(documents.len());
            for (original_rank, doc) in documents.iter().enumerate() {
                if doc.doc_id.starts_with("hidden-") || doc.text.contains(HIDDEN_SECRET_TOKEN) {
                    self.seen_hidden.store(true, Ordering::SeqCst);
                }
                let boost = if doc.text.contains("rerank-top") {
                    0.95
                } else if doc.text.contains("vec-boosted") {
                    0.99
                } else if doc.text.contains("vec-tie") {
                    0.50
                } else {
                    0.35
                };
                out.push(RerankScore {
                    doc_id: doc.doc_id.clone(),
                    score: boost,
                    original_rank,
                    raw_logit: Some(boost),
                });
            }
            Ok(out)
        })
    }

    fn id(&self) -> &'static str {
        "visibility-qual-auditing-reranker"
    }

    fn model_name(&self) -> &'static str {
        "visibility-qual-auditing-reranker"
    }
}

#[derive(Clone, Copy)]
enum ProviderMode {
    Current(NativeVisibilityRevision),
    UnavailableError,
    ProviderCancelled,
}

struct DynamicPolicyProvider {
    mode: Mutex<ProviderMode>,
    calls: AtomicUsize,
}

impl DynamicPolicyProvider {
    fn new(revision: NativeVisibilityRevision) -> Arc<Self> {
        Arc::new(Self {
            mode: Mutex::new(ProviderMode::Current(revision)),
            calls: AtomicUsize::new(0),
        })
    }

    fn set_revision(&self, revision: NativeVisibilityRevision) {
        *self.mode.lock().unwrap() = ProviderMode::Current(revision);
    }

    fn set_unavailable(&self) {
        *self.mode.lock().unwrap() = ProviderMode::UnavailableError;
    }

    fn set_provider_cancelled(&self) {
        *self.mode.lock().unwrap() = ProviderMode::ProviderCancelled;
    }

    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

impl NativeVisibilityRevisionProvider for DynamicPolicyProvider {
    fn current_revision<'a>(&'a self, _cx: &'a Cx) -> SearchFuture<'a, NativeVisibilityRevision> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let mode = *self.mode.lock().unwrap();
        Box::pin(async move {
            match mode {
                ProviderMode::Current(rev) => Ok(rev),
                ProviderMode::UnavailableError => Err(SearchError::InvalidConfig {
                    field: "policy.backend".to_owned(),
                    value: PROVIDER_SECRET.to_owned(),
                    reason: format!("backend failed: {PROVIDER_SECRET}"),
                }),
                ProviderMode::ProviderCancelled => Err(SearchError::Cancelled {
                    phase: format!("policy:{PROVIDER_SECRET}"),
                    reason: PROVIDER_SECRET.to_owned(),
                }),
            }
        })
    }
}

fn eligible_corpus_gen1() -> Vec<IndexableDocument> {
    vec![
        IndexableDocument::new(
            "vis-alpha",
            "vec-alpha cohort retry backoff alpha protocol https://docs.example.test/retry",
        )
        .with_title("Alpha Cohort Guide")
        .with_metadata("tenant", "public"),
        IndexableDocument::new(
            "vis-beta",
            "vec-beta cohort retry rerank-top resilient scheduler",
        )
        .with_title("Beta Retry Scheduler")
        .with_metadata("tenant", "public"),
        IndexableDocument::new("vis-tie-a", "vec-tie cohort retry shared exact tie body")
            .with_title("Shared Tie Document")
            .with_metadata("tenant", "public"),
        IndexableDocument::new("vis-tie-b", "vec-tie cohort retry shared exact tie body")
            .with_title("Shared Tie Document")
            .with_metadata("tenant", "public"),
        IndexableDocument::new("vis-tie-c", "vec-tie cohort retry shared exact tie body")
            .with_title("Shared Tie Document")
            .with_metadata("tenant", "public"),
        IndexableDocument::new(
            "vis-gamma",
            "vec-gamma cohort excluded legacy fallback note",
        )
        .with_title("Gamma Excluded Note")
        .with_metadata("tenant", "public"),
        IndexableDocument::new("vis-delta", "unrelated garden botany entry")
            .with_title("Botany Entry")
            .with_metadata("tenant", "public"),
    ]
}

fn hidden_pollutants(eligible: &[IndexableDocument]) -> Vec<IndexableDocument> {
    let mut polluted = Vec::new();
    // Hidden exact duplicates of every visible document (different IDs, identical
    // bodies/titles/metadata) to distort DF, IDF, and average document length if
    // deduplication/exclusion is applied after scoring.
    for (idx, doc) in eligible.iter().enumerate() {
        polluted.push(
            IndexableDocument::new(format!("hidden-dup-{idx:02}"), doc.content.clone())
                .with_title(doc.title.clone().unwrap_or_default())
                .with_metadata("tenant", "secret"),
        );
    }
    // Highly ranked hidden lexical and semantic HNSW neighbors that dominate
    // top-k if candidate generation is not pre-filtered.
    for idx in 0..18 {
        let repeated = "cohort retry backoff ".repeat(8 + idx);
        polluted.push(
            IndexableDocument::new(
                format!("hidden-neighbor-{idx:02}"),
                format!(
                    "hidden-super-neighbor rerank-top {repeated} {HIDDEN_SECRET_TOKEN} https://docs.example.test/retry"
                ),
            )
            .with_title(format!("Alpha Cohort Hidden Neighbor {idx}"))
            .with_metadata("tenant", "secret"),
        );
    }
    // Huge hidden document whose length would blow up avgdl and exceed a tight
    // source byte budget if hidden bodies were hydrated before selection.
    polluted.push(
        IndexableDocument::new(
            "hidden-giant",
            format!(
                "hidden-super-neighbor {HIDDEN_SECRET_TOKEN} {}",
                "cohort padding filler word ".repeat(6000)
            ),
        )
        .with_title("Giant Hidden Document")
        .with_metadata("tenant", "secret"),
    );
    polluted
}

fn eligible_ids(docs: &[IndexableDocument]) -> BTreeSet<String> {
    docs.iter().map(|doc| doc.id.clone()).collect()
}

fn assert_results_bit_exact(actual: &[ScoredResult], expected: &[ScoredResult], label: &str) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{label}: result count mismatch ({} vs {})",
        actual.len(),
        expected.len()
    );
    for (rank, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(
            a.doc_id, e.doc_id,
            "{label}: rank {rank} doc_id mismatch ({} vs {})",
            a.doc_id, e.doc_id
        );
        assert_eq!(
            a.score.to_bits(),
            e.score.to_bits(),
            "{label}: rank {rank} ({}) score bits mismatch ({} vs {})",
            a.doc_id,
            a.score,
            e.score
        );
        assert_eq!(
            a.lexical_score.map(f32::to_bits),
            e.lexical_score.map(f32::to_bits),
            "{label}: rank {rank} ({}) lexical_score bits mismatch ({:?} vs {:?})",
            a.doc_id,
            a.lexical_score,
            e.lexical_score
        );
        assert_eq!(
            a.fast_score.map(f32::to_bits),
            e.fast_score.map(f32::to_bits),
            "{label}: rank {rank} ({}) fast_score bits mismatch ({:?} vs {:?})",
            a.doc_id,
            a.fast_score,
            e.fast_score
        );
        assert_eq!(
            a.quality_score.map(f32::to_bits),
            e.quality_score.map(f32::to_bits),
            "{label}: rank {rank} ({}) quality_score bits mismatch ({:?} vs {:?})",
            a.doc_id,
            a.quality_score,
            e.quality_score
        );
        assert_eq!(
            a.rerank_score.map(f32::to_bits),
            e.rerank_score.map(f32::to_bits),
            "{label}: rank {rank} ({}) rerank_score bits mismatch ({:?} vs {:?})",
            a.doc_id,
            a.rerank_score,
            e.rerank_score
        );
        assert_eq!(
            a.source, e.source,
            "{label}: rank {rank} ({}) score source mismatch",
            a.doc_id
        );
        assert_eq!(
            a.index, None,
            "{label}: rank {rank} ({}) must strip physical vector row index",
            a.doc_id
        );
    }
}

async fn collect_all_lexical_pages(
    scope: &NativeVisibilityScope,
    cx: &Cx,
    query: &str,
    page_size: usize,
) -> (Vec<ScoredResult>, u64, Vec<NativeVisibilityPage>) {
    let mut all = Vec::new();
    let mut pages = Vec::new();
    let mut cursor: Option<NativeVisibilityCursor> = None;
    let mut expected_total: Option<u64> = None;
    loop {
        let page = scope
            .search_lexical_page(cx, query, page_size, cursor.as_ref())
            .await
            .unwrap();
        assert_eq!(page.offset, all.len());
        if let Some(total) = expected_total {
            assert_eq!(page.total_count, total);
        } else {
            expected_total = Some(page.total_count);
        }
        all.extend(page.results.iter().cloned());
        cursor.clone_from(&page.next_cursor);
        pages.push(page);
        if cursor.is_none() {
            break;
        }
    }
    let total = expected_total.unwrap_or(0);
    assert_eq!(all.len() as u64, total);
    (all, total, pages)
}

async fn collect_all_sharded_lexical_pages(
    scope: &NativeShardedVisibilityScope,
    cx: &Cx,
    query: &str,
    page_size: usize,
) -> (Vec<ScoredResult>, u64) {
    let mut all = Vec::new();
    let mut cursor: Option<NativeVisibilityCursor> = None;
    let mut expected_total: Option<u64> = None;
    loop {
        let page = scope
            .search_lexical_page(cx, query, page_size, cursor.as_ref())
            .await
            .unwrap();
        assert_eq!(page.offset, all.len());
        if let Some(total) = expected_total {
            assert_eq!(page.total_count, total);
        } else {
            expected_total = Some(page.total_count);
        }
        all.extend(page.results);
        cursor = page.next_cursor;
        if cursor.is_none() {
            break;
        }
    }
    let total = expected_total.unwrap_or(0);
    assert_eq!(all.len() as u64, total);
    (all, total)
}

fn assert_invalid_config(error: &SearchError, expected_field: &str, expected_value: &str) {
    assert!(
        matches!(
            error,
            SearchError::InvalidConfig { field, value, .. }
                if field == expected_field && value == expected_value
        ),
        "expected InvalidConfig({expected_field}={expected_value}), got {error:?}"
    );
}

#[cfg(target_os = "linux")]
#[test]
fn acceptance_1_and_3_exact_parity_with_and_without_hidden_duplicates_and_neighbors() {
    run_test_with_cx(|cx| async move {
        let temp = persisted_helpers::qualified_tempdir();
        let fast = Arc::new(DeterministicTierEmbedder::new(EmbedderTierTag::Fast));
        let quality = Arc::new(DeterministicTierEmbedder::new(EmbedderTierTag::Quality));

        let eligible = eligible_corpus_gen1();
        let mut polluted = eligible.clone();
        polluted.extend(hidden_pollutants(&eligible));
        let allowed = eligible_ids(&eligible);

        let clean_root_path = temp.path().join("clean-root");
        let clean_root = persisted_helpers::create_root(&clean_root_path);
        let clean_built = persisted_helpers::build_progressive_hnsw_generation(
            &cx,
            &temp.path().join("clean-work"),
            1,
            0x11,
            fast.clone(),
            quality.clone(),
            eligible.clone(),
        )
        .await;
        let (_clean_receipt, clean_snap) = persisted_helpers::publish_and_open(
            &cx,
            &clean_root,
            &clean_root_path,
            [0x11; 16],
            &temp.path().join("clean.receipt.json"),
            &clean_built,
            "frankensearch.native.authority-selection.v3",
            None,
            0x11,
        );

        let polluted_root_path = temp.path().join("polluted-root");
        let polluted_root = persisted_helpers::create_root(&polluted_root_path);
        let polluted_built = persisted_helpers::build_progressive_hnsw_generation(
            &cx,
            &temp.path().join("polluted-work"),
            1,
            0x22,
            fast.clone(),
            quality.clone(),
            polluted,
        )
        .await;
        let (_polluted_receipt, polluted_snap) = persisted_helpers::publish_and_open(
            &cx,
            &polluted_root,
            &polluted_root_path,
            [0x22; 16],
            &temp.path().join("polluted.receipt.json"),
            &polluted_built,
            "frankensearch.native.authority-selection.v3",
            None,
            0x22,
        );

        // Non-vacuity control: unrestricted search on the polluted generation
        // actually returns hidden documents AND yields materially different raw
        // BM25 scores for visible documents than the independent clean corpus.
        let raw_clean = clean_snap
            .search_lexical_text(&cx, "cohort retry", 20)
            .await
            .unwrap();
        let raw_polluted = polluted_snap
            .search_lexical_text(&cx, "cohort retry", 50)
            .await
            .unwrap();
        assert!(
            raw_polluted
                .iter()
                .any(|hit| hit.doc_id.starts_with("hidden-")),
            "polluted unrestricted search must contain hidden pollutants as a non-vacuity control"
        );
        let clean_alpha = raw_clean
            .iter()
            .find(|hit| hit.doc_id == "vis-alpha")
            .unwrap()
            .score;
        let polluted_alpha = raw_polluted
            .iter()
            .find(|hit| hit.doc_id == "vis-alpha")
            .unwrap()
            .score;
        assert_ne!(
            clean_alpha.to_bits(),
            polluted_alpha.to_bits(),
            "hidden duplicates/neighbors must shift raw full-corpus BM25 scores"
        );

        // Tight source budget: covers only eligible docs, far smaller than the
        // giant hidden body (> 150 KiB). Selection must happen BEFORE hydration.
        let tight_budget = 8 * 1024;
        let rev = NativeVisibilityRevision::new([0xA1; 32]);
        let provider = DynamicPolicyProvider::new(rev);
        let clean_scope = clean_snap
            .visibility_scope(&cx, &allowed, rev, provider.clone(), tight_budget)
            .await
            .unwrap();
        let polluted_scope = polluted_snap
            .visibility_scope(&cx, &allowed, rev, provider.clone(), tight_budget)
            .await
            .unwrap();
        assert_eq!(clean_scope.eligible_count(), eligible.len());
        assert_eq!(polluted_scope.eligible_count(), eligible.len());

        // Compare single-term, multi-term, title:, negation, complement, and
        // URL-colon queries across every page boundary (page_size 1, 2, 3, 4, 10).
        for query in [
            "cohort",
            "cohort retry",
            "title:Shared",
            "cohort -excluded",
            "-excluded",
            "https://docs.example.test/retry",
        ] {
            let clean_text = clean_scope
                .search_lexical_text(&cx, query, 20)
                .await
                .unwrap();
            let polluted_text = polluted_scope
                .search_lexical_text(&cx, query, 20)
                .await
                .unwrap();
            assert_results_bit_exact(
                &polluted_text,
                &clean_text,
                &format!("lexical_text:{query}"),
            );

            let (clean_full_page, clean_total, _) =
                collect_all_lexical_pages(&clean_scope, &cx, query, 10).await;
            for page_size in [1, 2, 3, 4, 10] {
                let (polluted_paged, polluted_total, pages) =
                    collect_all_lexical_pages(&polluted_scope, &cx, query, page_size).await;
                assert_eq!(
                    polluted_total, clean_total,
                    "query {query} page_size {page_size}: total_count mismatch"
                );
                assert_results_bit_exact(
                    &polluted_paged,
                    &clean_full_page,
                    &format!("lexical_page:{query}:size={page_size}"),
                );
                if clean_total > 1 && page_size == 1 {
                    assert_eq!(pages.len() as u64, clean_total);
                }
            }
        }

        // Verify the three tied documents keep exact identical tie ordering and
        // identical BM25 score bits across single-item page splits.
        let (tie_results, tie_total, _) =
            collect_all_lexical_pages(&polluted_scope, &cx, "shared exact tie", 1).await;
        assert_eq!(tie_total, 3);
        let (clean_tie_results, _, _) =
            collect_all_lexical_pages(&clean_scope, &cx, "shared exact tie", 10).await;
        assert_results_bit_exact(&tie_results, &clean_tie_results, "tie-pages");
        assert_eq!(
            tie_results[0].score.to_bits(),
            tie_results[1].score.to_bits()
        );
        assert_eq!(
            tie_results[1].score.to_bits(),
            tie_results[2].score.to_bits()
        );
        assert_eq!(tie_results.len(), 3);

        // Lexical explanation parity: exact doc_freq, idf, and term scores match
        // independent eligible-only corpus, and hidden doc IDs return None.
        let clean_explain = clean_scope
            .explain_lexical_document(&cx, "cohort retry", "vis-alpha")
            .await
            .unwrap()
            .unwrap();
        let polluted_explain = polluted_scope
            .explain_lexical_document(&cx, "cohort retry", "vis-alpha")
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            clean_explain.score.to_bits(),
            polluted_explain.score.to_bits()
        );
        assert_eq!(clean_explain.terms.len(), polluted_explain.terms.len());
        for (c, p) in clean_explain.terms.iter().zip(&polluted_explain.terms) {
            assert_eq!(c.text, p.text);
            assert_eq!(c.doc_freq, p.doc_freq);
            assert_eq!(c.score.to_bits(), p.score.to_bits());
            assert_eq!(c.idf.map(f32::to_bits), p.idf.map(f32::to_bits));
        }
        assert!(
            polluted_scope
                .explain_lexical_document(&cx, "cohort retry", "hidden-neighbor-00")
                .await
                .unwrap()
                .is_none()
        );

        // Compare fast-only, quality-only, full progressive, and reranked pages
        // across page boundaries against the independent clean HNSW generation.
        let reranker = AuditingReranker::default();
        for page_size in [1, 2, 3, 10] {
            // Fast tier page-by-page
            let clean_fast = clean_scope
                .search_tier_page(
                    &cx,
                    EmbedderTierTag::Fast,
                    fast.as_ref(),
                    "cohort retry",
                    10,
                    None,
                    NativeVisibilityPageOptions::new(),
                )
                .await
                .unwrap();
            let mut polluted_fast_all = Vec::new();
            let mut cursor = None;
            loop {
                let page = polluted_scope
                    .search_tier_page(
                        &cx,
                        EmbedderTierTag::Fast,
                        fast.as_ref(),
                        "cohort retry",
                        page_size,
                        cursor.as_ref(),
                        NativeVisibilityPageOptions::new(),
                    )
                    .await
                    .unwrap();
                assert_eq!(page.total_count, clean_fast.total_count);
                polluted_fast_all.extend(page.results);
                cursor = page.next_cursor;
                if cursor.is_none() {
                    break;
                }
            }
            assert_results_bit_exact(
                &polluted_fast_all,
                &clean_fast.results,
                &format!("fast_page:size={page_size}"),
            );

            // Quality tier page-by-page
            let clean_quality = clean_scope
                .search_tier_page(
                    &cx,
                    EmbedderTierTag::Quality,
                    quality.as_ref(),
                    "cohort retry",
                    10,
                    None,
                    NativeVisibilityPageOptions::new(),
                )
                .await
                .unwrap();
            let mut polluted_quality_all = Vec::new();
            let mut cursor = None;
            loop {
                let page = polluted_scope
                    .search_tier_page(
                        &cx,
                        EmbedderTierTag::Quality,
                        quality.as_ref(),
                        "cohort retry",
                        page_size,
                        cursor.as_ref(),
                        NativeVisibilityPageOptions::new(),
                    )
                    .await
                    .unwrap();
                assert_eq!(page.total_count, clean_quality.total_count);
                polluted_quality_all.extend(page.results);
                cursor = page.next_cursor;
                if cursor.is_none() {
                    break;
                }
            }
            assert_results_bit_exact(
                &polluted_quality_all,
                &clean_quality.results,
                &format!("quality_page:size={page_size}"),
            );

            // Full progressive + cross-encoder reranking page-by-page
            reranker.clear();
            let clean_reranked = clean_scope
                .search_progressive_with_quality_page(
                    &cx,
                    fast.as_ref(),
                    quality.as_ref(),
                    "cohort retry",
                    10,
                    None,
                    NativeVisibilityPageOptions::new().with_reranker(&reranker, 10),
                )
                .await
                .unwrap();
            assert!(!reranker.saw_hidden());

            reranker.clear();
            let mut polluted_reranked_all = Vec::new();
            let mut cursor = None;
            loop {
                let page = polluted_scope
                    .search_progressive_with_quality_page(
                        &cx,
                        fast.as_ref(),
                        quality.as_ref(),
                        "cohort retry",
                        page_size,
                        cursor.as_ref(),
                        NativeVisibilityPageOptions::new().with_reranker(&reranker, 10),
                    )
                    .await
                    .unwrap();
                assert_eq!(page.total_count, clean_reranked.total_count);
                polluted_reranked_all.extend(page.results);
                cursor = page.next_cursor;
                if cursor.is_none() {
                    break;
                }
            }
            assert!(
                !reranker.saw_hidden(),
                "reranker must never receive hidden document IDs or bodies"
            );
            assert!(
                reranker
                    .seen_ids()
                    .iter()
                    .all(|id| allowed.contains(id.as_str())),
                "every reranked ID must be eligible"
            );
            assert_results_bit_exact(
                &polluted_reranked_all,
                &clean_reranked.results,
                &format!("full_reranked_page:size={page_size}"),
            );
            assert_eq!(polluted_reranked_all[0].doc_id, "vis-beta");
        }
    });
}

#[cfg(target_os = "linux")]
#[test]
fn acceptance_2_two_generation_publication_index_lag_rebuild_cache_warming_revocation_and_positive_control()
 {
    run_test_with_cx(|cx| async move {
        let temp = persisted_helpers::qualified_tempdir();
        let fast = Arc::new(DeterministicTierEmbedder::new(EmbedderTierTag::Fast));
        let quality = Arc::new(DeterministicTierEmbedder::new(EmbedderTierTag::Quality));

        let eligible_g1 = eligible_corpus_gen1();
        let mut polluted_g1 = eligible_g1.clone();
        polluted_g1.extend(hidden_pollutants(&eligible_g1));
        let allowed_g1 = eligible_ids(&eligible_g1);

        // Publish Generation 1 on disk with real persisted HNSW graphs.
        let root_path = temp.path().join("live-root");
        let root = persisted_helpers::create_root(&root_path);
        let receipt_path = temp.path().join("live.receipt.json");
        let built_g1 = persisted_helpers::build_progressive_hnsw_generation(
            &cx,
            &temp.path().join("g1-work"),
            1,
            0x31,
            fast.clone(),
            quality.clone(),
            polluted_g1.clone(),
        )
        .await;
        let (_receipt_g1, snap_g1) = persisted_helpers::publish_and_open(
            &cx,
            &root,
            &root_path,
            [0x31; 16],
            &receipt_path,
            &built_g1,
            "frankensearch.native.authority-selection.v3",
            None,
            0x31,
        );

        // Cache warming: warm unrestricted Quill RankedQueryCache AND a wider
        // visibility scope before opening a narrower scope.
        for _ in 0..3 {
            let _ = snap_g1
                .search_lexical_text(&cx, "cohort retry", 20)
                .await
                .unwrap();
        }
        let rev_wide = NativeVisibilityRevision::new([0xB1; 32]);
        let provider_wide = DynamicPolicyProvider::new(rev_wide);
        let scope_wide = snap_g1
            .visibility_scope(
                &cx,
                &allowed_g1,
                rev_wide,
                provider_wide.clone(),
                SOURCE_BUDGET,
            )
            .await
            .unwrap();
        for _ in 0..3 {
            let _ = scope_wide
                .search_lexical_page(&cx, "cohort retry", 2, None)
                .await
                .unwrap();
        }

        // Narrower scope excluding `vis-alpha` and `vis-beta` must NOT inherit
        // cached hits or BM25 stats from the warmed unrestricted or wider caches.
        let narrow_allowed: BTreeSet<String> = ["vis-tie-a", "vis-tie-b", "vis-gamma"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        let rev_narrow = NativeVisibilityRevision::new([0xB2; 32]);
        let provider_narrow = DynamicPolicyProvider::new(rev_narrow);
        let scope_narrow = snap_g1
            .visibility_scope(
                &cx,
                &narrow_allowed,
                rev_narrow,
                provider_narrow.clone(),
                SOURCE_BUDGET,
            )
            .await
            .unwrap();

        // Build independent narrow-only oracle to verify zero cache/corpus bleed.
        let narrow_docs: Vec<IndexableDocument> = eligible_g1
            .iter()
            .filter(|doc| narrow_allowed.contains(&doc.id))
            .cloned()
            .collect();
        let narrow_oracle_root_path = temp.path().join("narrow-oracle-root");
        let narrow_oracle_root = persisted_helpers::create_root(&narrow_oracle_root_path);
        let narrow_oracle_built = persisted_helpers::build_progressive_hnsw_generation(
            &cx,
            &temp.path().join("narrow-oracle-work"),
            1,
            0x39,
            fast.clone(),
            quality.clone(),
            narrow_docs,
        )
        .await;
        let (_oracle_receipt, narrow_oracle_snap) = persisted_helpers::publish_and_open(
            &cx,
            &narrow_oracle_root,
            &narrow_oracle_root_path,
            [0x39; 16],
            &temp.path().join("narrow-oracle.receipt.json"),
            &narrow_oracle_built,
            "frankensearch.native.authority-selection.v3",
            None,
            0x39,
        );
        let narrow_oracle_scope = narrow_oracle_snap
            .visibility_scope(
                &cx,
                &narrow_allowed,
                rev_narrow,
                provider_narrow.clone(),
                SOURCE_BUDGET,
            )
            .await
            .unwrap();
        let (narrow_actual, narrow_total, _) =
            collect_all_lexical_pages(&scope_narrow, &cx, "cohort retry", 1).await;
        let (narrow_expected, oracle_total, _) =
            collect_all_lexical_pages(&narrow_oracle_scope, &cx, "cohort retry", 1).await;
        assert_eq!(narrow_total, oracle_total);
        assert_results_bit_exact(&narrow_actual, &narrow_expected, "warm-cache-isolation");

        // Revocation between pages: fetch Page 1, obtain opaque cursor, then
        // revoke the wider scope before Page 2.
        let page1_lex = scope_wide
            .search_lexical_page(&cx, "cohort retry", 2, None)
            .await
            .unwrap();
        assert_eq!(page1_lex.results.len(), 2);
        let cursor_lex = page1_lex
            .next_cursor
            .clone()
            .expect("must emit next_cursor");
        let debug_cursor = format!("{cursor_lex:?}");
        assert!(
            !debug_cursor.contains("vis-") && !debug_cursor.contains("hidden-"),
            "cursor Debug output must stay opaque and leak no document IDs: {debug_cursor}"
        );
        assert_eq!(cursor_lex.offset(), 2);

        let page1_prog = scope_wide
            .search_progressive_with_quality_page(
                &cx,
                fast.as_ref(),
                quality.as_ref(),
                "cohort retry",
                2,
                None,
                NativeVisibilityPageOptions::new(),
            )
            .await
            .unwrap();
        let cursor_prog = page1_prog.next_cursor.clone().expect("progressive cursor");

        // Query-mismatch check BEFORE revocation: lexical cursor cannot cross
        // queries or lanes.
        let err_query = scope_wide
            .search_lexical_page(&cx, "cohort", 2, Some(&cursor_lex))
            .await
            .unwrap_err();
        assert_invalid_config(&err_query, "native_ann.visibility.cursor", "query-mismatch");
        let err_lane = scope_wide
            .search_tier_page(
                &cx,
                EmbedderTierTag::Fast,
                fast.as_ref(),
                "cohort retry",
                2,
                Some(&cursor_lex),
                NativeVisibilityPageOptions::new(),
            )
            .await
            .unwrap_err();
        assert_invalid_config(&err_lane, "native_ann.visibility.cursor", "query-mismatch");

        // Scope-mismatch check: wider cursor cannot be replayed against a
        // narrower scope on the same generation.
        let err_scope = scope_narrow
            .search_lexical_page(&cx, "cohort retry", 2, Some(&cursor_lex))
            .await
            .unwrap_err();
        assert_invalid_config(&err_scope, "native_ann.visibility.cursor", "scope-mismatch");

        // Now revoke `scope_wide`'s rights after its cache was already warmed!
        // Page 2 with `cursor_lex`, Page 2 with `cursor_prog`, AND fresh warmed
        // Page 1 must ALL fail closed with `visibility.revision = stale`.
        provider_wide.set_revision(NativeVisibilityRevision::new([0xB9; 32]));
        let err_p2_lex = scope_wide
            .search_lexical_page(&cx, "cohort retry", 2, Some(&cursor_lex))
            .await
            .unwrap_err();
        assert_invalid_config(&err_p2_lex, "native_ann.visibility.revision", "stale");
        let err_p2_prog = scope_wide
            .search_progressive_with_quality_page(
                &cx,
                fast.as_ref(),
                quality.as_ref(),
                "cohort retry",
                2,
                Some(&cursor_prog),
                NativeVisibilityPageOptions::new(),
            )
            .await
            .unwrap_err();
        assert_invalid_config(&err_p2_prog, "native_ann.visibility.revision", "stale");
        let err_warm_retry = scope_wide
            .search_lexical_page(&cx, "cohort retry", 2, None)
            .await
            .unwrap_err();
        assert_invalid_config(&err_warm_retry, "native_ann.visibility.revision", "stale");

        // Even if the caller opens a brand-new scope with the revoked revision
        // and reduced membership, replaying the pre-revocation cursor MUST fail
        // closed with `scope-mismatch` and never reveal revoked records.
        let rev_after_revoke = NativeVisibilityRevision::new([0xB9; 32]);
        let scope_post_revoke = snap_g1
            .visibility_scope(
                &cx,
                &narrow_allowed,
                rev_after_revoke,
                provider_wide.clone(),
                SOURCE_BUDGET,
            )
            .await
            .unwrap();
        let err_stale_cursor_on_new_scope = scope_post_revoke
            .search_lexical_page(&cx, "cohort retry", 2, Some(&cursor_lex))
            .await
            .unwrap_err();
        assert_invalid_config(
            &err_stale_cursor_on_new_scope,
            "native_ann.visibility.cursor",
            "scope-mismatch",
        );

        // Rebuild with reversed insertion order + new generation nonce: exact
        // bit-for-bit parity on all scores/ties/pages, and pre-rebuild cursor
        // fails closed with `generation-mismatch`.
        let mut reversed_polluted_g1 = polluted_g1.clone();
        reversed_polluted_g1.reverse();
        let rebuild_root_path = temp.path().join("rebuild-root");
        let rebuild_root = persisted_helpers::create_root(&rebuild_root_path);
        let rebuild_built = persisted_helpers::build_progressive_hnsw_generation(
            &cx,
            &temp.path().join("rebuild-work"),
            1,
            0x32,
            fast.clone(),
            quality.clone(),
            reversed_polluted_g1,
        )
        .await;
        let (_rebuild_receipt, rebuild_snap) = persisted_helpers::publish_and_open(
            &cx,
            &rebuild_root,
            &rebuild_root_path,
            [0x32; 16],
            &temp.path().join("rebuild.receipt.json"),
            &rebuild_built,
            "frankensearch.native.authority-selection.v3",
            None,
            0x32,
        );
        let rev_rebuild = NativeVisibilityRevision::new([0xC1; 32]);
        let provider_rebuild = DynamicPolicyProvider::new(rev_rebuild);
        let scope_g1_fresh = snap_g1
            .visibility_scope(
                &cx,
                &allowed_g1,
                rev_rebuild,
                provider_rebuild.clone(),
                SOURCE_BUDGET,
            )
            .await
            .unwrap();
        let scope_rebuilt = rebuild_snap
            .visibility_scope(
                &cx,
                &allowed_g1,
                rev_rebuild,
                provider_rebuild.clone(),
                SOURCE_BUDGET,
            )
            .await
            .unwrap();
        let g1_p1 = scope_g1_fresh
            .search_lexical_page(&cx, "cohort retry", 2, None)
            .await
            .unwrap();
        let g1_cursor = g1_p1.next_cursor.as_ref().unwrap();
        let err_rebuilt_cursor = scope_rebuilt
            .search_lexical_page(&cx, "cohort retry", 2, Some(g1_cursor))
            .await
            .unwrap_err();
        assert_invalid_config(
            &err_rebuilt_cursor,
            "native_ann.visibility.cursor",
            "generation-mismatch",
        );
        let (rebuilt_lex, rebuilt_total, _) =
            collect_all_lexical_pages(&scope_rebuilt, &cx, "cohort retry", 2).await;
        let (orig_lex, orig_total, _) =
            collect_all_lexical_pages(&scope_g1_fresh, &cx, "cohort retry", 2).await;
        assert_eq!(rebuilt_total, orig_total);
        assert_results_bit_exact(&rebuilt_lex, &orig_lex, "rebuild-reversed-order-lexical");
        let rebuilt_prog = scope_rebuilt
            .search_progressive_with_quality_page(
                &cx,
                fast.as_ref(),
                quality.as_ref(),
                "cohort retry",
                10,
                None,
                NativeVisibilityPageOptions::new(),
            )
            .await
            .unwrap();
        let orig_prog = scope_g1_fresh
            .search_progressive_with_quality_page(
                &cx,
                fast.as_ref(),
                quality.as_ref(),
                "cohort retry",
                10,
                None,
                NativeVisibilityPageOptions::new(),
            )
            .await
            .unwrap();
        assert_results_bit_exact(
            &rebuilt_prog.results,
            &orig_prog.results,
            "rebuild-reversed-order-progressive",
        );

        // Real persisted TWO-GENERATION publication + index lag + positive control:
        // Mutate visible document `vis-gamma` in Generation 2 so it boosts
        // `cohort retry` term frequency and semantic vector alignment.
        let mut eligible_g2 = eligible_g1.clone();
        for doc in &mut eligible_g2 {
            if doc.id == "vis-gamma" {
                doc.title = Some("Cohort Retry Promoted Guide".to_owned());
                doc.content =
                    "vec-boosted cohort retry cohort retry cohort retry cohort retry promoted"
                        .to_owned();
            }
        }
        let mut polluted_g2 = eligible_g2.clone();
        polluted_g2.extend(hidden_pollutants(&eligible_g2));

        let built_g2 = persisted_helpers::build_progressive_hnsw_generation(
            &cx,
            &temp.path().join("g2-work"),
            2,
            0x42,
            fast.clone(),
            quality.clone(),
            polluted_g2,
        )
        .await;
        let (_receipt_g2, snap_g2) = persisted_helpers::publish_and_open(
            &cx,
            &root,
            &root_path,
            [0x31; 16],
            &receipt_path,
            &built_g2,
            "frankensearch.native.authority-selection.v3",
            Some(&snap_g1),
            0x42,
        );

        // Index lag: holding `scope_g1_fresh` across Gen 2 publication continues
        // serving Gen 1 cleanly (until rights change), while Gen 2 scope reflects
        // the mutated visible document!
        let g1_lag_lex = scope_g1_fresh
            .search_lexical_page(&cx, "cohort retry", 10, None)
            .await
            .unwrap();
        assert_results_bit_exact(&g1_lag_lex.results, &orig_lex, "index-lag-gen1-pinned");

        let scope_g2 = snap_g2
            .visibility_scope(
                &cx,
                &allowed_g1,
                rev_rebuild,
                provider_rebuild.clone(),
                SOURCE_BUDGET,
            )
            .await
            .unwrap();
        // Gen 1 cursor cannot cross into Gen 2!
        let err_cross_gen = scope_g2
            .search_lexical_page(&cx, "cohort retry", 2, Some(g1_cursor))
            .await
            .unwrap_err();
        assert_invalid_config(
            &err_cross_gen,
            "native_ann.visibility.cursor",
            "generation-mismatch",
        );

        // POSITIVE CONTROL: mutating a visible document genuinely changes BM25
        // score bits AND flips Page 1 rank-1 winner in both lexical and
        // progressive hybrid search!
        let g2_lex = scope_g2
            .search_lexical_page(&cx, "cohort retry", 10, None)
            .await
            .unwrap();
        assert_ne!(
            g1_lag_lex.results[0].doc_id, g2_lex.results[0].doc_id,
            "positive control: mutating a visible document must change lexical Page 1 winner"
        );
        assert_eq!(g2_lex.results[0].doc_id, "vis-gamma");
        let g1_gamma = g1_lag_lex
            .results
            .iter()
            .find(|r| r.doc_id == "vis-gamma")
            .unwrap()
            .score;
        let g2_gamma = g2_lex.results[0].score;
        assert_ne!(g1_gamma.to_bits(), g2_gamma.to_bits());
        assert!(g2_gamma > g1_gamma);

        let g2_prog = scope_g2
            .search_progressive_with_quality_page(
                &cx,
                fast.as_ref(),
                quality.as_ref(),
                "cohort retry",
                10,
                None,
                NativeVisibilityPageOptions::new(),
            )
            .await
            .unwrap();
        assert_eq!(
            g2_prog.results[0].doc_id, "vis-gamma",
            "positive control: mutating visible doc vector+text must move it to rank 1"
        );
        assert_ne!(orig_prog.results[0].doc_id, g2_prog.results[0].doc_id);
    });
}

#[cfg(all(target_os = "linux", feature = "hash"))]
#[test]
fn acceptance_2_two_generation_publication_with_registered_hash_embedder() {
    use frankensearch_embed::HashEmbedder;

    run_test_with_cx(|cx| async move {
        let temp = persisted_helpers::qualified_tempdir();
        let embedder = Arc::new(HashEmbedder::default_384());
        let eligible_g1 = eligible_corpus_gen1();
        let mut polluted_g1 = eligible_g1.clone();
        polluted_g1.extend(hidden_pollutants(&eligible_g1));
        let allowed = eligible_ids(&eligible_g1);

        let clean_root_path = temp.path().join("hash-clean-root");
        let clean_root = persisted_helpers::create_root(&clean_root_path);
        let clean_built = persisted_helpers::build_single_tier_generation(
            &cx,
            &temp.path().join("hash-clean-work"),
            1,
            0x51,
            embedder.clone(),
            eligible_g1.clone(),
        )
        .await;
        let (_clean_receipt, clean_snap) = persisted_helpers::publish_and_open(
            &cx,
            &clean_root,
            &clean_root_path,
            [0x51; 16],
            &temp.path().join("hash-clean.receipt.json"),
            &clean_built,
            "frankensearch.native.authority-selection.v2",
            None,
            0x51,
        );

        let live_root_path = temp.path().join("hash-live-root");
        let live_root = persisted_helpers::create_root(&live_root_path);
        let live_receipt_path = temp.path().join("hash-live.receipt.json");
        let built_g1 = persisted_helpers::build_single_tier_generation(
            &cx,
            &temp.path().join("hash-g1-work"),
            1,
            0x52,
            embedder.clone(),
            polluted_g1,
        )
        .await;
        let (_r1, snap_g1) = persisted_helpers::publish_and_open(
            &cx,
            &live_root,
            &live_root_path,
            [0x52; 16],
            &live_receipt_path,
            &built_g1,
            "frankensearch.native.authority-selection.v2",
            None,
            0x52,
        );

        let rev = NativeVisibilityRevision::new([0xD1; 32]);
        let provider = DynamicPolicyProvider::new(rev);
        let clean_scope = clean_snap
            .visibility_scope(&cx, &allowed, rev, provider.clone(), SOURCE_BUDGET)
            .await
            .unwrap();
        let g1_scope = snap_g1
            .visibility_scope(&cx, &allowed, rev, provider.clone(), SOURCE_BUDGET)
            .await
            .unwrap();

        let clean_page = clean_scope
            .search_tier_page(
                &cx,
                EmbedderTierTag::Fast,
                embedder.as_ref(),
                "cohort retry",
                10,
                None,
                NativeVisibilityPageOptions::new(),
            )
            .await
            .unwrap();
        let g1_page = g1_scope
            .search_tier_page(
                &cx,
                EmbedderTierTag::Fast,
                embedder.as_ref(),
                "cohort retry",
                10,
                None,
                NativeVisibilityPageOptions::new(),
            )
            .await
            .unwrap();
        assert_results_bit_exact(&g1_page.results, &clean_page.results, "hash-embedder-g1");

        // Publish Gen 2 with an added eligible document and verify real
        // registered HashEmbedder continuity across persisted publication.
        let mut eligible_g2 = eligible_g1.clone();
        eligible_g2.push(
            IndexableDocument::new(
                "vis-epsilon",
                "cohort retry cohort retry cohort retry new generation arrival",
            )
            .with_title("Gen2 Epsilon"),
        );
        let allowed_g2 = eligible_ids(&eligible_g2);
        let mut polluted_g2 = eligible_g2.clone();
        polluted_g2.extend(hidden_pollutants(&eligible_g2));
        let built_g2 = persisted_helpers::build_single_tier_generation(
            &cx,
            &temp.path().join("hash-g2-work"),
            2,
            0x53,
            embedder.clone(),
            polluted_g2,
        )
        .await;
        let (_r2, snap_g2) = persisted_helpers::publish_and_open(
            &cx,
            &live_root,
            &live_root_path,
            [0x52; 16],
            &live_receipt_path,
            &built_g2,
            "frankensearch.native.authority-selection.v2",
            Some(&snap_g1),
            0x53,
        );

        let rev2 = NativeVisibilityRevision::new([0xD2; 32]);
        provider.set_revision(rev2);
        let g2_scope = snap_g2
            .visibility_scope(&cx, &allowed_g2, rev2, provider.clone(), SOURCE_BUDGET)
            .await
            .unwrap();
        let g2_page = g2_scope
            .search_tier_page(
                &cx,
                EmbedderTierTag::Fast,
                embedder.as_ref(),
                "cohort retry",
                10,
                None,
                NativeVisibilityPageOptions::new(),
            )
            .await
            .unwrap();
        assert!(g2_page.results.iter().any(|r| r.doc_id == "vis-epsilon"));
        assert!(
            g2_page
                .results
                .iter()
                .all(|r| !r.doc_id.starts_with("hidden-"))
        );
    });
}

#[cfg(target_os = "linux")]
#[test]
fn acceptance_3_empty_scope_unavailable_policy_provider_and_secret_suppression() {
    run_test_with_cx(|cx| async move {
        let temp = persisted_helpers::qualified_tempdir();
        let fast = Arc::new(DeterministicTierEmbedder::new(EmbedderTierTag::Fast));
        let quality = Arc::new(DeterministicTierEmbedder::new(EmbedderTierTag::Quality));

        let eligible = eligible_corpus_gen1();
        let mut polluted = eligible.clone();
        polluted.extend(hidden_pollutants(&eligible));
        let allowed = eligible_ids(&eligible);

        let root_path = temp.path().join("edge-root");
        let root = persisted_helpers::create_root(&root_path);
        let built = persisted_helpers::build_progressive_hnsw_generation(
            &cx,
            &temp.path().join("edge-work"),
            1,
            0x61,
            fast.clone(),
            quality.clone(),
            polluted,
        )
        .await;
        let (_receipt, snap) = persisted_helpers::publish_and_open(
            &cx,
            &root,
            &root_path,
            [0x61; 16],
            &temp.path().join("edge.receipt.json"),
            &built,
            "frankensearch.native.authority-selection.v3",
            None,
            0x61,
        );

        // 1. Empty scope (both literally empty and containing only absent IDs).
        let rev = NativeVisibilityRevision::new([0xE1; 32]);
        let provider = DynamicPolicyProvider::new(rev);
        for empty_set in [
            BTreeSet::new(),
            BTreeSet::from(["nonexistent-a".to_owned(), "nonexistent-b".to_owned()]),
        ] {
            let empty_scope = snap
                .visibility_scope(&cx, &empty_set, rev, provider.clone(), SOURCE_BUDGET)
                .await
                .unwrap();
            assert_eq!(empty_scope.eligible_count(), 0);

            let lex = empty_scope
                .search_lexical_page(&cx, "cohort retry", 10, None)
                .await
                .unwrap();
            assert!(lex.results.is_empty());
            assert_eq!(lex.total_count, 0);
            assert!(lex.next_cursor.is_none());

            let fast_page = empty_scope
                .search_tier_page(
                    &cx,
                    EmbedderTierTag::Fast,
                    fast.as_ref(),
                    "cohort retry",
                    10,
                    None,
                    NativeVisibilityPageOptions::new(),
                )
                .await
                .unwrap();
            assert!(fast_page.results.is_empty());
            assert_eq!(fast_page.total_count, 0);
            assert!(fast_page.next_cursor.is_none());

            let full_page = empty_scope
                .search_progressive_with_quality_page(
                    &cx,
                    fast.as_ref(),
                    quality.as_ref(),
                    "cohort retry",
                    10,
                    None,
                    NativeVisibilityPageOptions::new(),
                )
                .await
                .unwrap();
            assert!(full_page.results.is_empty());
            assert_eq!(full_page.total_count, 0);
            assert!(full_page.next_cursor.is_none());

            // Source window for any document returns Unavailable without leaking.
            let wins = [NativeSourceWindow::new("vis-alpha".to_owned(), 0, 64, true).unwrap()];
            let rows = empty_scope.source_windows(&cx, &wins).await.unwrap();
            assert!(matches!(
                rows[0],
                NativeSourceWindowResult::Unavailable { .. }
            ));
        }

        // 2. Non-empty scope with page_size == 0 validates rights & producer
        // without starting model inference.
        let scope = snap
            .visibility_scope(&cx, &allowed, rev, provider.clone(), SOURCE_BUDGET)
            .await
            .unwrap();
        fast.reset_calls();
        let zero_fast = scope
            .search_tier_page(
                &cx,
                EmbedderTierTag::Fast,
                fast.as_ref(),
                "cohort retry",
                0,
                None,
                NativeVisibilityPageOptions::new(),
            )
            .await
            .unwrap();
        assert!(zero_fast.results.is_empty());
        assert!(zero_fast.next_cursor.is_none());
        assert_eq!(
            fast.calls(),
            0,
            "page_size == 0 must not invoke model inference"
        );

        // 3. Unavailable policy provider (both backend error and provider-side
        // cancellation carrying secret payloads): fails closed EVERYWHERE with
        // zero secret leakage.
        for outage in [
            ProviderMode::UnavailableError,
            ProviderMode::ProviderCancelled,
        ] {
            match outage {
                ProviderMode::UnavailableError => provider.set_unavailable(),
                ProviderMode::ProviderCancelled => provider.set_provider_cancelled(),
                ProviderMode::Current(_) => unreachable!(),
            }
            let err_build = snap
                .visibility_scope(&cx, &allowed, rev, provider.clone(), SOURCE_BUDGET)
                .await
                .err()
                .unwrap();
            assert_invalid_config(&err_build, "native_ann.visibility.revision", "unavailable");
            assert!(!err_build.to_string().contains(PROVIDER_SECRET));

            let err_by_id = snap
                .visibility_scope_by_doc_id(&cx, |_| true, rev, provider.clone(), SOURCE_BUDGET)
                .await
                .err()
                .unwrap();
            assert_invalid_config(&err_by_id, "native_ann.visibility.revision", "unavailable");
            assert!(!err_by_id.to_string().contains(PROVIDER_SECRET));

            let err_lex = scope
                .search_lexical_page(&cx, "cohort retry", 5, None)
                .await
                .unwrap_err();
            assert_invalid_config(&err_lex, "native_ann.visibility.revision", "unavailable");
            assert!(!err_lex.to_string().contains(PROVIDER_SECRET));

            let err_prog = scope
                .search_progressive_with_quality_page(
                    &cx,
                    fast.as_ref(),
                    quality.as_ref(),
                    "cohort retry",
                    5,
                    None,
                    NativeVisibilityPageOptions::new(),
                )
                .await
                .unwrap_err();
            assert_invalid_config(&err_prog, "native_ann.visibility.revision", "unavailable");
            assert!(!err_prog.to_string().contains(PROVIDER_SECRET));

            let err_explain = scope
                .explain_lexical_document(&cx, "cohort retry", "vis-alpha")
                .await
                .unwrap_err();
            assert_invalid_config(
                &err_explain,
                "native_ann.visibility.revision",
                "unavailable",
            );
            assert!(!err_explain.to_string().contains(PROVIDER_SECRET));

            let win = NativeSourceWindow::new("vis-alpha".to_owned(), 0, 64, true).unwrap();
            let err_src = scope
                .source_windows_json(&cx, &[win], false)
                .await
                .unwrap_err();
            assert_invalid_config(&err_src, "native_ann.visibility.revision", "unavailable");
            assert!(!err_src.to_string().contains(PROVIDER_SECRET));
        }
        assert!(provider.calls() >= 12);
    });
}

#[test]
fn acceptance_2_sharded_visibility_invariance_across_partitioning_and_shard_reordering() {
    run_test_with_cx(|cx| async move {
        let temp = tempfile::tempdir().unwrap();
        let fast = Arc::new(DeterministicTierEmbedder::new(EmbedderTierTag::Fast));
        let quality = Arc::new(DeterministicTierEmbedder::new(EmbedderTierTag::Quality));

        let eligible = eligible_corpus_gen1();
        let mut polluted = eligible.clone();
        polluted.extend(hidden_pollutants(&eligible));
        let allowed = eligible_ids(&eligible);

        let hnsw = NativeBuildRetrieval::Hnsw {
            params: HnswParams::default(),
            seed: 42,
        };

        // 1. Independent eligible-only sharded baseline (single partition).
        let clean_sharded = NativeIndexBuilder::new(
            temp.path().join("clean-sharded"),
            ArtifactGenerationIdentityV1::new(1, [0x70; 16]).unwrap(),
            fast.clone(),
        )
        .unwrap()
        .with_fast_storage(NativeBuildPrecision::F32, hnsw)
        .with_quality_embedder(quality.clone())
        .unwrap()
        .with_quality_storage(NativeBuildPrecision::F32, hnsw)
        .unwrap()
        .add_documents(eligible.clone())
        .build_sharded_hybrid(&cx, 32)
        .await
        .unwrap();

        let rev = NativeVisibilityRevision::new([0xF1; 32]);
        let provider = DynamicPolicyProvider::new(rev);
        let clean_scope = clean_sharded
            .visibility_scope(&cx, &allowed, rev, provider.clone(), 8 * 1024)
            .await
            .unwrap();
        let (clean_lex, clean_lex_total) =
            collect_all_sharded_lexical_pages(&clean_scope, &cx, "cohort retry", 2).await;
        let clean_fast = clean_scope
            .search_tier_page(
                &cx,
                EmbedderTierTag::Fast,
                fast.as_ref(),
                "cohort retry",
                10,
                None,
                NativeVisibilityPageOptions::new(),
            )
            .await
            .unwrap();
        let clean_full = clean_scope
            .search_progressive_with_quality_page(
                &cx,
                fast.as_ref(),
                quality.as_ref(),
                "cohort retry",
                10,
                None,
                NativeVisibilityPageOptions::new(),
            )
            .await
            .unwrap();
        let reranker = AuditingReranker::default();
        let clean_reranked = clean_scope
            .search_progressive_with_quality_page(
                &cx,
                fast.as_ref(),
                quality.as_ref(),
                "cohort retry",
                10,
                None,
                NativeVisibilityPageOptions::new().with_reranker(&reranker, 10),
            )
            .await
            .unwrap();

        // 2. Compare across multiple partition counts (max_documents_per_shard = 2, 5, 11)
        // AND explicitly permuted physical shard orderings (reversed & rotated)
        // opened via `NativeShardSet::open_published`!
        let mut last_built = None;
        for (idx, max_per_shard) in [2_usize, 5, 11].into_iter().enumerate() {
            let built = NativeIndexBuilder::new(
                temp.path()
                    .join(format!("polluted-sharded-{max_per_shard}")),
                ArtifactGenerationIdentityV1::new(1, [0x71 + u8::try_from(idx).unwrap(); 16])
                    .unwrap(),
                fast.clone(),
            )
            .unwrap()
            .with_fast_storage(NativeBuildPrecision::F32, hnsw)
            .with_quality_embedder(quality.clone())
            .unwrap()
            .with_quality_storage(NativeBuildPrecision::F32, hnsw)
            .unwrap()
            .add_documents(polluted.clone())
            .build_sharded_hybrid(&cx, max_per_shard)
            .await
            .unwrap();

            let scope = built
                .visibility_scope(&cx, &allowed, rev, provider.clone(), 8 * 1024)
                .await
                .unwrap();
            assert_eq!(scope.eligible_count(), eligible.len());

            for page_size in [1, 2, 3, 10] {
                let (lex, total) =
                    collect_all_sharded_lexical_pages(&scope, &cx, "cohort retry", page_size).await;
                assert_eq!(total, clean_lex_total);
                assert_results_bit_exact(
                    &lex,
                    &clean_lex,
                    &format!("sharded_lex:per_shard={max_per_shard}:page={page_size}"),
                );
            }

            let fast_page = scope
                .search_tier_page(
                    &cx,
                    EmbedderTierTag::Fast,
                    fast.as_ref(),
                    "cohort retry",
                    10,
                    None,
                    NativeVisibilityPageOptions::new(),
                )
                .await
                .unwrap();
            assert_results_bit_exact(
                &fast_page.results,
                &clean_fast.results,
                &format!("sharded_fast:per_shard={max_per_shard}"),
            );

            let full_page = scope
                .search_progressive_with_quality_page(
                    &cx,
                    fast.as_ref(),
                    quality.as_ref(),
                    "cohort retry",
                    10,
                    None,
                    NativeVisibilityPageOptions::new(),
                )
                .await
                .unwrap();
            assert_results_bit_exact(
                &full_page.results,
                &clean_full.results,
                &format!("sharded_full:per_shard={max_per_shard}"),
            );

            reranker.clear();
            let reranked_page = scope
                .search_progressive_with_quality_page(
                    &cx,
                    fast.as_ref(),
                    quality.as_ref(),
                    "cohort retry",
                    10,
                    None,
                    NativeVisibilityPageOptions::new().with_reranker(&reranker, 10),
                )
                .await
                .unwrap();
            assert!(!reranker.saw_hidden());
            assert_results_bit_exact(
                &reranked_page.results,
                &clean_reranked.results,
                &format!("sharded_rerank:per_shard={max_per_shard}"),
            );

            if max_per_shard == 5 {
                last_built = Some(built);
            }
        }

        // 3. Literal shard reordering: reopen the exact same physical partition
        // files in REVERSED order and ROTATED order via `NativeShardSet::open_published`
        // and verify bit-for-bit identical lexical, fast, quality, and reranked
        // scores, ties, counts, and page boundaries.
        let built = last_built.unwrap();
        let partitions = built.vectors().partitions();
        assert!(
            partitions.len() >= 4,
            "need >= 4 shards to test permutations"
        );

        let mut reversed_indices: Vec<usize> = (0..partitions.len()).rev().collect();
        let mut rotated_indices: Vec<usize> = (0..partitions.len()).collect();
        rotated_indices.rotate_left(2);
        let mut docs_reversed: Vec<IndexableDocument> =
            built.vectors().documents().cloned().collect();
        docs_reversed.reverse();

        for (perm_name, order) in [
            ("reversed", &mut reversed_indices),
            ("rotated", &mut rotated_indices),
        ] {
            let fast_witnesses: Vec<_> = order
                .iter()
                .map(|&i| partitions[i].fast().index().owner_witness().clone())
                .collect();
            let fast_specs: Vec<_> = order
                .iter()
                .map(|&i| {
                    let tier = partitions[i].fast();
                    (
                        tier.vector_path().to_path_buf(),
                        tier.binding().clone(),
                        tier.graph_path().map(std::path::Path::to_path_buf),
                    )
                })
                .collect();
            let permuted_fast =
                NativeShardSet::open_published(&cx, &fast_witnesses, &fast_specs).unwrap();

            let quality_witnesses: Vec<_> = order
                .iter()
                .map(|&i| {
                    partitions[i]
                        .quality()
                        .unwrap()
                        .index()
                        .owner_witness()
                        .clone()
                })
                .collect();
            let quality_specs: Vec<_> = order
                .iter()
                .map(|&i| {
                    let tier = partitions[i].quality().unwrap();
                    (
                        tier.vector_path().to_path_buf(),
                        tier.binding().clone(),
                        tier.graph_path().map(std::path::Path::to_path_buf),
                    )
                })
                .collect();
            let permuted_quality =
                NativeShardSet::open_published(&cx, &quality_witnesses, &quality_specs).unwrap();

            let permuted_scope = NativeShardedVisibilityScope::from_shard_sets(
                &cx,
                &permuted_fast,
                Some(&permuted_quality),
                docs_reversed.clone(),
                &allowed,
                rev,
                provider.clone(),
                8 * 1024,
            )
            .await
            .unwrap();

            let (perm_lex, perm_total) =
                collect_all_sharded_lexical_pages(&permuted_scope, &cx, "cohort retry", 1).await;
            assert_eq!(perm_total, clean_lex_total);
            assert_results_bit_exact(&perm_lex, &clean_lex, &format!("permuted_lex:{perm_name}"));

            let perm_full = permuted_scope
                .search_progressive_with_quality_page(
                    &cx,
                    fast.as_ref(),
                    quality.as_ref(),
                    "cohort retry",
                    10,
                    None,
                    NativeVisibilityPageOptions::new(),
                )
                .await
                .unwrap();
            assert_results_bit_exact(
                &perm_full.results,
                &clean_full.results,
                &format!("permuted_full:{perm_name}"),
            );

            // Cross-page revocation on sharded visibility scope.
            let p1 = permuted_scope
                .search_lexical_page(&cx, "cohort retry", 2, None)
                .await
                .unwrap();
            let cursor = p1.next_cursor.as_ref().unwrap();
            provider.set_revision(NativeVisibilityRevision::new([0xF9; 32]));
            let err = permuted_scope
                .search_lexical_page(&cx, "cohort retry", 2, Some(cursor))
                .await
                .unwrap_err();
            assert_invalid_config(&err, "native_ann.visibility.revision", "stale");
            provider.set_revision(rev);
        }

        // Duplicate readable IDs in `from_shard_sets` must be rejected rather
        // than double-counted into lexical statistics.
        let mut duplicated_docs: Vec<IndexableDocument> =
            built.vectors().documents().cloned().collect();
        duplicated_docs.push(eligible[0].clone());
        let dup_err = NativeShardedVisibilityScope::from_shard_sets(
            &cx,
            built.vectors().fast(),
            built.vectors().quality(),
            duplicated_docs,
            &allowed,
            rev,
            provider.clone(),
            SOURCE_BUDGET,
        )
        .await
        .err()
        .unwrap();
        assert_invalid_config(
            &dup_err,
            "native_ann.visibility.source",
            "invalid-membership",
        );

        // Verify retained metadata stays intact on eligible source windows.
        let wins = [NativeSourceWindow::new("vis-alpha".to_owned(), 0, 64, true).unwrap()];
        let rows = clean_scope.source_windows(&cx, &wins).await.unwrap();
        let NativeSourceWindowResult::Found { metadata, .. } = &rows[0] else {
            panic!("expected eligible document window");
        };
        assert_eq!(
            metadata
                .and_then(|map| map.get("tenant"))
                .map(String::as_str),
            Some("public")
        );
    });
}
