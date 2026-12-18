//! Exercise the fsfs bridge through real fixed-authority publications. The
//! deterministic providers control ranking and producer drift; they do not
//! replace root, receipt, vector, lexical, or source admission.

#![cfg(target_os = "linux")]

use std::fs::{self, File, OpenOptions};
use std::future::{Future as _, ready};
use std::io::Write as _;
use std::os::unix::fs::{DirBuilderExt as _, OpenOptionsExt as _};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::task::{Context, Poll, Waker};

use asupersync::Cx;
use asupersync::test_utils::run_test_with_cx;
use asupersync::time::{TimerDriverHandle, VirtualClock};
use frankensearch::native_ann::builder::{
    NativeBuildPrecision, NativeBuildRetrieval, NativeBuiltExactGeneration, NativeIndexBuilder,
};
use frankensearch::native_ann::{
    NativeGenerationReceipt, NativeGenerationSavedAttempt, NativeGenerationSnapshot,
};
use frankensearch::{GenerationActivationV1, GenerationPublisherV1, IndexableDocument};
use frankensearch_core::generation::{
    ArtifactGenerationIdentityV1, CommitRange, EmbedderTierTag, EmbeddingArtifactIdentityV1,
    EmbeddingIdentityBundleV1, EmbeddingSpaceKindV1, GenerationAuthorityActionV1,
    GenerationRootSecurityProfileV1,
};
use frankensearch_core::{Embedder, ModelCategory, SearchError, SearchFuture, SearchResult};
use frankensearch_index::generation_root::authority_publisher::{
    AUTHORITY_PUBLISHER_LOCK_BYTES_V1, ExpectedAuthorityPairV1, PublicationOutcomeV1,
};
use frankensearch_index::generation_root::generation_reader::{
    activation_manifest_path_v1, component_object_path_v1,
};
use frankensearch_index::generation_root::{
    GENERATION_ROOT_AUTHORITY_FILE_BYTES, GenerationRootAnchorLayout, QualifiedGenerationRoot,
};

use super::SNIPPET_CHARS;
use crate::runtime::FsfsRuntime;
use crate::{CliCommand, CliInput, FsfsConfig, OutputFormat};

#[path = "authority_search_explanation_tests.rs"]
mod explanation_tests;

#[path = "authority_diagnostics_tests.rs"]
mod diagnostics_tests;

#[path = "authority_delete_tests.rs"]
mod deletion_tests;

#[path = "authority_recovery_tests.rs"]
mod recovery_tests;

#[path = "authority_rollback_tests.rs"]
mod rollback_tests;

#[path = "authority_append_tests.rs"]
mod append_tests;

#[path = "authority_quality_completion_tests.rs"]
mod quality_completion_tests;

#[path = "authority_fast_completion_tests.rs"]
mod fast_completion_tests;

#[path = "authority_model_migration_tests.rs"]
mod model_migration_tests;

const IMAGE_BUDGET: usize = 16 * 1024 * 1024;
const ROOT_ID: [u8; 16] = [0x51; 16];
const PROFILE: GenerationRootSecurityProfileV1 = GenerationRootSecurityProfileV1::CooperativeLocal;

#[derive(Clone, Copy)]
enum Topology {
    Fast,
    Quality,
    Full,
    Partial,
}

struct Producer {
    identity: EmbeddingIdentityBundleV1,
    tier: EmbedderTierTag,
    calls: AtomicUsize,
    pending_query: bool,
}

impl Producer {
    fn new(tier: EmbedderTierTag) -> Self {
        let quality = tier == EmbedderTierTag::Quality;
        let mut identity = EmbeddingIdentityBundleV1::explicit_test_model(
            if quality {
                "fsfs-authority-quality"
            } else {
                "fsfs-authority-fast"
            },
            if quality { 3 } else { 2 },
        );
        identity.space.kind = EmbeddingSpaceKindV1::Semantic;
        identity.space.hash_control = None;
        identity.space.artifact_manifest_fingerprint = if quality { "c" } else { "a" }.repeat(64);
        identity.space.artifacts = vec![EmbeddingArtifactIdentityV1 {
            role: "weights".to_owned(),
            sha256: if quality { "d" } else { "b" }.repeat(64),
            size: 1,
        }];
        identity.producer.space_fingerprint = identity.space.fingerprint();
        identity.validate().unwrap();
        Self {
            identity,
            tier,
            calls: AtomicUsize::new(0),
            pending_query: false,
        }
    }

    fn reset(&self) {
        self.calls.store(0, Ordering::SeqCst);
    }

    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

impl Embedder for Producer {
    fn identity(&self) -> SearchResult<&EmbeddingIdentityBundleV1> {
        Ok(&self.identity)
    }

    fn embed<'a>(&'a self, _: &'a Cx, text: &'a str) -> SearchFuture<'a, Vec<f32>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Box::pin(async move {
            let query = text.contains("semantic-query");
            if query && self.pending_query {
                return std::future::pending().await;
            }
            Ok(if self.tier == EmbedderTierTag::Quality {
                if query || text.contains("quality-anchor") {
                    vec![1.0, 0.0, 0.0]
                } else {
                    vec![0.0, 1.0, 0.0]
                }
            } else if query || text.contains("fast-anchor") {
                vec![1.0, 0.0]
            } else if text.contains("ordinary-anchor") {
                vec![0.8, 0.6]
            } else if text.contains("garden") {
                vec![0.6, 0.8]
            } else {
                vec![0.0, 1.0]
            })
        })
    }

    fn dimension(&self) -> usize {
        if self.tier == EmbedderTierTag::Quality {
            3
        } else {
            2
        }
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

fn documents(version: &str) -> Vec<IndexableDocument> {
    [
        ("fast-leader", "fast-anchor retry guidance"),
        ("ordinary", "ordinary-anchor retry handling"),
        ("quality-leader", "quality-anchor retry resilience"),
        ("garden", "garden flower cultivation"),
    ]
    .into_iter()
    .map(|(id, content)| {
        IndexableDocument::new(id, content)
            .with_title(format!("retained {id}"))
            .with_metadata("version", version)
    })
    .collect()
}

fn create_root(path: &Path) -> QualifiedGenerationRoot {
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
    // Match the existing native publication tests: an unsupported filesystem
    // is a failure, not a skipped or synthetic root-admission success.
    QualifiedGenerationRoot::admit(
        path,
        GenerationRootAnchorLayout::new(AUTHORITY_PUBLISHER_LOCK_BYTES_V1).unwrap(),
    )
    .expect("qualified Linux ext4/btrfs root is required")
}

async fn build(
    cx: &Cx,
    work: &Path,
    topology: Topology,
    sequence: u8,
    producers: (&Arc<Producer>, &Arc<Producer>),
    source: Vec<IndexableDocument>,
) -> NativeBuiltExactGeneration {
    let (fast, quality) = producers;
    let primary: Arc<dyn Embedder> = if matches!(topology, Topology::Quality) {
        quality.clone()
    } else {
        fast.clone()
    };
    let mut builder = NativeIndexBuilder::new(
        work,
        ArtifactGenerationIdentityV1::new(u64::from(sequence), [sequence; 16]).unwrap(),
        primary,
    )
    .unwrap()
    .with_fast_storage(NativeBuildPrecision::F32, NativeBuildRetrieval::Exact)
    .add_documents(source);
    if matches!(topology, Topology::Full | Topology::Partial) {
        builder = builder
            .with_quality_embedder(quality.clone())
            .unwrap()
            .with_quality_storage(NativeBuildPrecision::F32, NativeBuildRetrieval::Exact)
            .unwrap();
    }
    let checkpoint = CommitRange {
        low: 1,
        high: u64::from(sequence) + 4,
    };
    match topology {
        Topology::Fast | Topology::Quality => {
            builder
                .build_exact_generation(
                    cx,
                    if matches!(topology, Topology::Quality) {
                        EmbedderTierTag::Quality
                    } else {
                        EmbedderTierTag::Fast
                    },
                    checkpoint,
                    IMAGE_BUDGET,
                )
                .await
        }
        Topology::Full => {
            builder
                .build_progressive_generation(cx, checkpoint, IMAGE_BUDGET)
                .await
        }
        Topology::Partial => {
            builder
                .build_partial_quality_generation(
                    cx,
                    checkpoint,
                    ["quality-leader".to_owned()],
                    IMAGE_BUDGET,
                )
                .await
        }
    }
    .unwrap()
}

#[allow(clippy::too_many_arguments)]
fn publish(
    cx: &Cx,
    root: &QualifiedGenerationRoot,
    root_path: &Path,
    receipt_path: &Path,
    built: &NativeBuiltExactGeneration,
    topology: Topology,
    previous: Option<&NativeGenerationSnapshot>,
    tag: u8,
) -> NativeGenerationReceipt {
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
    let mut publisher = GenerationPublisherV1::new(root, ROOT_ID, [tag; 16], PROFILE).unwrap();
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
        schema: match topology {
            Topology::Fast | Topology::Quality => "frankensearch.native.authority-selection.v2",
            Topology::Full => "frankensearch.native.authority-selection.v3",
            Topology::Partial => "frankensearch.native.authority-selection.v4",
        }
        .to_owned(),
        root: root_path.to_path_buf(),
        root_id: ROOT_ID,
        profile: PROFILE.as_str().to_owned(),
        authority: candidate.authority().canonical_bytes().to_vec(),
        generation: built.binding().generation(),
        identity: built.binding().frozen_identity().clone(),
        tier: built.metadata().vector_artifacts[0].embedder_tier,
        quality_identity: built
            .quality_binding()
            .map(|binding| binding.frozen_identity().clone()),
        quality_documents: matches!(topology, Topology::Partial).then_some(1),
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
    receipt.open(cx, IMAGE_BUDGET).unwrap();
    receipt
}

struct Fixture {
    parent: tempfile::TempDir,
    root: QualifiedGenerationRoot,
    root_path: PathBuf,
    receipt_path: PathBuf,
    receipt: NativeGenerationReceipt,
    fast: Arc<Producer>,
    quality: Arc<Producer>,
}

impl Fixture {
    async fn new(cx: &Cx, topology: Topology) -> Self {
        Self::with_documents(cx, topology, documents("original")).await
    }

    async fn with_documents(cx: &Cx, topology: Topology, source: Vec<IndexableDocument>) -> Self {
        use std::os::unix::fs::PermissionsExt as _;

        let base = std::env::var_os("FRANKENSEARCH_TEST_TMPDIR")
            .or_else(|| std::env::var_os("HOME"))
            .expect("a qualified test directory or HOME is required");
        let parent = tempfile::Builder::new()
            .prefix("frankensearch-fsfs-authority-")
            .permissions(fs::Permissions::from_mode(0o700))
            .tempdir_in(base)
            .unwrap();
        let root_path = parent.path().join("root");
        let root = create_root(&root_path);
        let fast = Arc::new(Producer::new(EmbedderTierTag::Fast));
        let quality = Arc::new(Producer::new(EmbedderTierTag::Quality));
        let built = build(
            cx,
            &parent.path().join("work"),
            topology,
            1,
            (&fast, &quality),
            source,
        )
        .await;
        let receipt_path = parent.path().join("selected.json");
        let receipt = publish(
            cx,
            &root,
            &root_path,
            &receipt_path,
            &built,
            topology,
            None,
            0x61,
        );
        fast.reset();
        quality.reset();
        Self {
            parent,
            root,
            root_path,
            receipt_path,
            receipt,
            fast,
            quality,
        }
    }

    fn runtime(&self, mode: Option<&str>, query: &str, limit: usize) -> FsfsRuntime {
        let mut config = FsfsConfig::default();
        config.search.default_limit = limit;
        config.search.quality_timeout_ms = 60_000;
        config.pressure.profile = crate::config::PressureProfile::Performance;
        FsfsRuntime::new(config).with_cli_input(CliInput {
            command: CliCommand::Search,
            query: Some(query.to_owned()),
            authority_receipt: Some(self.receipt_path.clone()),
            authority_mode: mode.map(str::to_owned),
            format: OutputFormat::Json,
            ..CliInput::default()
        })
    }
}

fn payload(bytes: &[u8]) -> serde_json::Value {
    let envelope: serde_json::Value = serde_json::from_slice(bytes).unwrap();
    assert!(envelope["data"].is_object(), "{envelope}");
    envelope["data"].clone()
}

fn run_with_virtual_time<F: std::future::Future<Output = ()>>(
    test: impl FnOnce(Cx, Arc<VirtualClock>, TimerDriverHandle) -> F,
) {
    let clock = Arc::new(VirtualClock::new());
    let timer = TimerDriverHandle::with_virtual_clock(Arc::clone(&clock));
    let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
        .with_timer_driver(timer.clone())
        .build()
        .unwrap();
    runtime.block_on(async {
        // Keep admission inline so each manual poll advances exactly as far
        // as the selected model or the explicitly driven timer.
        let cx = Cx::current().unwrap().with_blocking_pool_handle(None);
        let _ambient = Cx::set_current(Some(cx.clone()));
        test(cx, clock, timer).await;
    });
}

#[test]
fn default_authority_complement_uses_only_the_retained_lexical_inventory() {
    run_test_with_cx(|cx| async move {
        let fixture = Fixture::new(&cx, Topology::Full).await;
        let receipt = fixture.receipt_path.to_str().unwrap();
        let no_embeddings = |_| -> std::future::Ready<SearchResult<Arc<dyn Embedder>>> {
            panic!("an exclusion-only default search must not load an embedder");
        };
        for stream in [false, true] {
            let mut args = vec![
                "search",
                "-garden",
                "--authority-receipt",
                receipt,
                "--rerank",
            ];
            if stream {
                args.extend(["--stream", "--format", "jsonl"]);
            } else {
                args.extend(["--format", "json"]);
            }
            let mut runtime = fixture.runtime(None, "-garden", 4);
            runtime.cli_input = crate::parse_cli_args(args).unwrap();
            runtime.config.search.fast_only = true;
            runtime.config.indexing.fast_model = "unavailable".to_owned();
            runtime.config.indexing.quality_model = "unavailable".to_owned();
            let mut output = Vec::new();
            runtime
                .run_authority_search_with_writer_and_loader(&cx, &mut output, no_embeddings)
                .await
                .unwrap();
            let (page, results) = if stream {
                let frames = authority_frames(&output);
                assert_eq!(frames.len(), 6);
                assert_eq!(frames[1]["payload"]["stage"], "retrieve.lexical");
                assert_eq!(frames[5]["payload"]["status"], "completed");
                (
                    frames[1]["native_authority"].clone(),
                    frames[2..5]
                        .iter()
                        .map(|frame| frame["payload"]["item"].clone())
                        .collect::<Vec<_>>(),
                )
            } else {
                let page = payload(&output);
                let results = page["results"].as_array().unwrap().clone();
                (page, results)
            };
            assert_eq!(page["mode"], "lexical");
            assert_eq!(page["topology"], "full_progressive");
            assert_eq!(page["phase"], "initial");
            assert_eq!(page["rerank_requested"], true);
            assert_eq!(page["rerank_applied"], false);
            let mut ids: Vec<_> = results
                .iter()
                .map(|hit| {
                    assert!(hit["fast_score"].is_null() && hit["quality_score"].is_null());
                    hit["doc_id"].as_str().unwrap()
                })
                .collect();
            ids.sort_unstable();
            assert_eq!(ids, ["fast-leader", "ordinary", "quality-leader"]);

            // Explicit full still needs quality-capable policy.
            runtime.cli_input.authority_mode = Some("full".to_owned());
            let error = runtime
                .run_authority_search_with_writer_and_loader(&cx, &mut Vec::new(), no_embeddings)
                .await;
            assert!(error.is_err());
        }
    });
}

#[test]
fn authority_search_lexical_reads_retained_source_without_loading_models() {
    run_test_with_cx(|cx| async move {
        let fixture = Fixture::new(&cx, Topology::Full).await;
        let work = fixture.parent.path().join("work");
        fs::rename(&work, fixture.parent.path().join("retired-work")).unwrap();
        fs::create_dir(&work).unwrap();
        fs::write(work.join("fast-leader"), "untrusted replacement source").unwrap();
        let authority_before = fs::read(fixture.root_path.join("AUTHORITY")).unwrap();
        let mut output = Vec::new();
        let mut loads = 0;
        fixture
            .runtime(Some("lexical"), "guidance", 1)
            .run_authority_search_with_writer_and_loader(&cx, &mut output, |_| {
                loads += 1;
                ready(Ok(fixture.fast.clone() as Arc<dyn Embedder>))
            })
            .await
            .unwrap();
        let data = payload(&output);
        assert_eq!(data["mode"], "lexical");
        assert_eq!(data["topology"], "full_progressive");
        assert_eq!(
            data["authority"],
            serde_json::json!(fixture.receipt.authority)
        );
        assert_eq!(data["results"][0]["doc_id"], "fast-leader");
        assert_eq!(data["results"][0]["title"], "retained fast-leader");
        assert_eq!(data["results"][0]["metadata"]["version"], "original");
        assert!(
            data["results"][0]["snippet"]
                .as_str()
                .unwrap()
                .contains("fast-anchor retry guidance")
        );
        assert_eq!(loads, 0, "lexical search must never load either model");
        assert_eq!((fixture.fast.calls(), fixture.quality.calls()), (0, 0));
        assert_eq!(
            fs::read(fixture.root_path.join("AUTHORITY")).unwrap(),
            authority_before
        );
    });
}

#[test]
fn authority_display_hydrates_unicode_snippets_under_a_page_budget() {
    run_test_with_cx(|cx| async move {
        let prefix = "🦀".repeat(SNIPPET_CHARS);
        let content = format!(
            "{prefix} retained <afterpreview> & context {}",
            "filler ".repeat(1024)
        );
        let fixture = Fixture::with_documents(
            &cx,
            Topology::Fast,
            vec![IndexableDocument::new("a", content).with_title("document")],
        )
        .await;
        let (_, snapshot) = fixture
            .receipt
            .open_read_selection(&cx, None, IMAGE_BUDGET)
            .unwrap();
        let budget = "a".len() + prefix.len() + "document".len() + "{}".len();
        assert!(
            snapshot
                .source_documents_by_ids(&cx, &["a"], budget)
                .is_err()
        );
        let rows = snapshot
            .source_snippets_by_ids(&cx, &["a", "missing", "a"], SNIPPET_CHARS, budget * 2)
            .unwrap();
        assert_eq!(rows[0], rows[2]);
        assert!(rows[1].is_none());
        assert!(
            snapshot
                .source_snippets_by_ids(&cx, &["a", "a"], SNIPPET_CHARS, budget * 2 - 1)
                .is_err()
        );
        let mut runtime = fixture.runtime(Some("lexical"), "afterpreview", 1);
        runtime.cli_input.authority_max_source_bytes = Some(budget);
        let mut output = Vec::new();
        runtime
            .run_authority_search_with_writer_and_loader(&cx, &mut output, |_| async {
                panic!("lexical previews do not use a model")
            })
            .await
            .unwrap();
        let data = payload(&output);
        assert_eq!(data["returned_hits"], 1);
        assert_eq!(data["results"][0]["title"], "document");
        let excerpt = data["results"][0]["snippet"].as_str().unwrap();
        assert!(excerpt.contains("retained <afterpreview> & context"));
        assert!(excerpt.chars().count() <= SNIPPET_CHARS);
        let exact = "a".len() + excerpt.len() + "document".len() + "{}".len();
        let mut winners = snapshot
            .search_lexical_text(&cx, "afterpreview", 1)
            .await
            .unwrap();
        let winner = winners.pop().unwrap();
        let mut missing = winner.clone();
        missing.doc_id = "missing".into();
        let mut semantic_only = winner.clone();
        semantic_only.lexical_score = None;
        let mixed = [
            semantic_only.clone(),
            winner.clone(),
            missing,
            winner.clone(),
        ];
        let combined_budget = budget + exact * 2;
        let rows = snapshot
            .source_snippets_for_hits(&cx, "afterpreview", &mixed, SNIPPET_CHARS, combined_budget)
            .unwrap();
        assert_eq!(rows[0].as_ref().unwrap().snippet, prefix);
        assert_eq!(rows[1].as_ref().unwrap().snippet, excerpt);
        assert_eq!(rows[1], rows[3]);
        assert!(rows[2].is_none());
        assert!(
            snapshot
                .source_snippets_for_hits(
                    &cx,
                    "afterpreview",
                    &mixed,
                    SNIPPET_CHARS,
                    combined_budget - 1
                )
                .is_err()
        );
        let semantic_page = snapshot
            .source_snippets_for_hits(&cx, "afterpreview", &[semantic_only], SNIPPET_CHARS, budget)
            .unwrap();
        assert_eq!(semantic_page[0].as_ref().unwrap().snippet, prefix);
        // No body terms match this title query. Preserve the original prefix,
        // including non-token characters, with the same byte accounting.
        let title_only = snapshot
            .source_snippets_for_hits(&cx, "title:document", &[winner], SNIPPET_CHARS, budget)
            .unwrap();
        assert_eq!(title_only[0].as_ref().unwrap().snippet, prefix);
    });
}

#[test]
fn authority_filters_rank_only_matching_ids_in_every_lane_and_phase() {
    run_test_with_cx(|cx| async move {
        for topology in [Topology::Full, Topology::Partial] {
            let winner = "src/lib/selected.RS";
            let docs = vec![
                IndexableDocument::new(winner, "ordinary-anchor retry")
                    .with_metadata("path", "presentation-only.txt"),
                // Strong out-of-scope hits in each lane must not displace the
                // eligible hit. A stored path cannot impersonate its ID.
                IndexableDocument::new("vendor/lib/fast.rs", "fast-anchor retry ".repeat(200))
                    .with_metadata("path", winner),
                IndexableDocument::new("quality-leader", "quality-anchor retry"),
                IndexableDocument::new("src/lib/other.txt", "retry"),
            ];
            let fixture = Fixture::with_documents(&cx, topology, docs).await;
            let modes: &[&str] = match topology {
                Topology::Full => &["lexical", "fast", "quality", "full"],
                Topology::Partial => &["partial"],
                _ => unreachable!(),
            };
            for &mode in modes {
                for stream in [false, true] {
                    let text = if mode == "lexical" {
                        "retry"
                    } else {
                        "semantic-query"
                    };
                    let mut runtime = fixture.runtime(Some(mode), text, 1);
                    runtime.cli_input.filter = Some("path:SRC lib lang:rust ext:py".into());
                    runtime.cli_input.authority_max_source_bytes = Some(128);
                    runtime.cli_input.stream = stream;
                    if stream {
                        runtime.cli_input.format = OutputFormat::Jsonl;
                    }
                    let mut output = Vec::new();
                    runtime
                        .run_authority_search_with_writer_and_loader(&cx, &mut output, |tier| {
                            assert_ne!(mode, "lexical");
                            let producer: Arc<dyn Embedder> = match tier {
                                EmbedderTierTag::Fast => fixture.fast.clone(),
                                EmbedderTierTag::Quality => fixture.quality.clone(),
                            };
                            ready(Ok(producer))
                        })
                        .await
                        .unwrap();
                    let assert_scope = |page: &serde_json::Value| {
                        assert_eq!(page["total_documents"], 4);
                        assert_eq!(page["scope"]["eligible_documents"], 1);
                        assert_eq!(page["returned_hits"], 1);
                        if mode == "partial" {
                            assert_eq!(page["quality_coverage"]["quality_documents"], 1);
                            assert_eq!(page["candidates"]["quality"], 0);
                        }
                    };
                    let assert_hit = |hit: &serde_json::Value| {
                        assert_eq!(hit["doc_id"], winner);
                        assert_eq!(hit["source_path"], "presentation-only.txt");
                        assert_eq!(hit["snippet"], "ordinary-anchor retry");
                    };
                    if stream {
                        let mut pages = 0;
                        let mut hits = 0;
                        let frames: Vec<serde_json::Value> = std::str::from_utf8(&output)
                            .unwrap()
                            .lines()
                            .map(|line| serde_json::from_str(line).unwrap())
                            .collect();
                        for frame in &frames {
                            match frame["event"].as_str() {
                                Some("progress") => {
                                    assert_scope(&frame["native_authority"]);
                                    pages += 1;
                                }
                                Some("result") => {
                                    assert_hit(&frame["payload"]["item"]);
                                    hits += 1;
                                }
                                _ => {}
                            }
                        }
                        assert_eq!(
                            pages,
                            if matches!(mode, "full" | "partial") {
                                2
                            } else {
                                1
                            }
                        );
                        assert_eq!(hits, pages);
                        assert_eq!(frames.last().unwrap()["payload"]["status"], "completed");
                    } else {
                        let page = payload(&output);
                        assert_scope(&page);
                        assert_hit(&page["results"][0]);
                    }
                }
            }
        }
    });
}

#[test]
fn authority_search_default_table_and_csv_return_ranked_documents() {
    run_test_with_cx(|cx| async move {
        let docs = vec![
            IndexableDocument::new("notes/alpha.rs", "retry retry")
                .with_title("A, \"quoted\"\nnext\x1b[2J")
                .with_metadata("path", "src/a,b.rs"),
            IndexableDocument::new("notes/beta.rs", "retry briefly"),
        ];
        let fixture = Fixture::with_documents(&cx, Topology::Fast, docs).await;
        let mut runtime = fixture.runtime(Some("lexical"), "retry", 10);
        runtime.cli_input = crate::adapters::cli::parse_cli_args([
            "search",
            "retry",
            "--authority-mode",
            "lexical",
            "--authority-receipt",
            fixture.receipt_path.to_str().unwrap(),
        ])
        .unwrap();
        assert_eq!(runtime.cli_input.format, OutputFormat::Table);
        let no_model = |_| async { panic!("lexical display loaded a model") };
        let mut out = Vec::new();
        runtime
            .run_authority_search_with_writer_and_loader(&cx, &mut out, no_model)
            .await
            .unwrap();
        let table = std::str::from_utf8(&out).unwrap();
        assert!(table.contains("2 results for \"retry\""));
        assert!(table.contains("lexical / initial") && table.contains("current"));
        let fingerprint =
            super::super::sha256_digest_hex(fixture.receipt.authority().unwrap().fingerprint());
        assert!(table.contains(&fingerprint));
        assert!(table.contains("1. notes/") && table.contains("2. notes/"));
        assert!(table.contains("notes/alpha.rs") && table.contains("notes/beta.rs"));
        assert!(table.contains("[Lexical]") && table.contains("lexical="));
        assert!(table.contains("src/a,b.rs") && table.contains(r#""quoted"\nnext"#));
        assert!(!table.contains('\x1b') && !table.contains("data_json"));

        runtime.cli_input.format = OutputFormat::Csv;
        out.clear();
        runtime
            .run_authority_search_with_writer_and_loader(&cx, &mut out, no_model)
            .await
            .unwrap();
        let csv = std::str::from_utf8(&out).unwrap();
        let (header, rows) = csv.split_once('\n').unwrap();
        let header = header.to_owned();
        assert!(
            header.contains("authority_sha256")
                && header.contains("rank,doc_id,title,source_path,score,score_source")
        );
        assert_eq!(rows.matches(&fingerprint).count(), 2);
        assert!(rows.contains(",1,notes/") && rows.contains(",2,notes/"));
        assert!(rows.contains("\"A, \"\"quoted\"\"\nnext\x1b[2J\",\"src/a,b.rs\""));
        assert_eq!(rows.matches(",Lexical,").count(), 2);

        runtime.cli_input.filter = Some("path:missing".into());
        out.clear();
        runtime
            .run_authority_search_with_writer_and_loader(&cx, &mut out, no_model)
            .await
            .unwrap();
        assert_eq!(out, format!("{header}\n").as_bytes());
        runtime.cli_input.format = OutputFormat::Table;
        out.clear();
        runtime
            .run_authority_search_with_writer_and_loader(&cx, &mut out, no_model)
            .await
            .unwrap();
        let table = String::from_utf8(out).unwrap();
        assert!(table.contains("0 results") && table.contains("Eligible documents  0 of 2"));
    });
}

#[test]
fn authority_filter_rejects_unknown_grammar_and_admits_empty_membership() {
    run_test_with_cx(|cx| async move {
        let fixture = Fixture::new(&cx, Topology::Full).await;
        let mut runtime = fixture.runtime(Some("full"), "semantic-query", 1);
        runtime.cli_input.filter = Some("metadata:lang".into());
        let mut output = Vec::new();
        let result = runtime
            .run_authority_search_with_writer_and_loader(&cx, &mut output, |_| async {
                panic!("invalid filter loaded a model")
            })
            .await;
        assert!(
            matches!(result, Err(SearchError::InvalidConfig { field, .. }) if field == "cli.search.filter")
        );
        assert!(output.is_empty());

        runtime.cli_input.filter = Some("path:no-matching-id".into());
        runtime.cli_input.authority_max_source_bytes = Some(1);
        let mut loaded = Vec::new();
        runtime
            .run_authority_search_with_writer_and_loader(&cx, &mut output, |tier| {
                loaded.push(tier);
                let producer: Arc<dyn Embedder> = match tier {
                    EmbedderTierTag::Fast => fixture.fast.clone(),
                    EmbedderTierTag::Quality => fixture.quality.clone(),
                };
                ready(Ok(producer))
            })
            .await
            .unwrap();
        let page = payload(&output);
        assert_eq!(page["scope"]["eligible_documents"], 0);
        assert_eq!(page["results"], serde_json::json!([]));
        assert_eq!(loaded, [EmbedderTierTag::Fast, EmbedderTierTag::Quality]);
        assert_eq!((fixture.fast.calls(), fixture.quality.calls()), (0, 0));
    });
}

#[test]
fn authority_search_wrong_producer_fails_before_query_inference_or_output() {
    run_test_with_cx(|cx| async move {
        let fixture = Fixture::new(&cx, Topology::Fast).await;
        let mut foreign = Producer::new(EmbedderTierTag::Fast);
        foreign
            .identity
            .producer
            .implementation_revision
            .push_str("-foreign");
        foreign.identity.validate().unwrap();
        let foreign = Arc::new(foreign);
        let mut loaded = Vec::new();
        let mut output = Vec::new();
        let result = fixture
            .runtime(Some("fast"), "semantic-query", 1)
            .run_authority_search_with_writer_and_loader(&cx, &mut output, |tier| {
                loaded.push(tier);
                ready(Ok(foreign.clone() as Arc<dyn Embedder>))
            })
            .await;
        assert!(result.is_err());
        assert_eq!(loaded, vec![EmbedderTierTag::Fast]);
        assert_eq!(foreign.calls(), 0);
        assert!(
            output.is_empty(),
            "a rejected producer cannot publish a search phase"
        );
        fixture.receipt.open(&cx, IMAGE_BUDGET).unwrap();
    });
}

#[test]
fn authority_search_quality_only_loads_the_independent_quality_producer() {
    run_test_with_cx(|cx| async move {
        for topology in [Topology::Quality, Topology::Full] {
            let fixture = Fixture::new(&cx, topology).await;
            let mut loaded = Vec::new();
            let mut output = Vec::new();
            let mut runtime = fixture.runtime(Some("quality"), "semantic-query", 1);
            runtime.config.indexing.fast_model = "invalid-fast-model-must-not-be-consulted".into();
            runtime
                .run_authority_search_with_writer_and_loader(&cx, &mut output, |tier| {
                    assert_eq!(tier, EmbedderTierTag::Quality);
                    loaded.push(tier);
                    ready(Ok(fixture.quality.clone() as Arc<dyn Embedder>))
                })
                .await
                .unwrap();
            let data = payload(&output);
            assert_eq!(data["mode"], "quality");
            assert_eq!(data["results"][0]["doc_id"], "quality-leader");
            assert_eq!(loaded, vec![EmbedderTierTag::Quality]);
            assert_eq!((fixture.fast.calls(), fixture.quality.calls()), (0, 1));
        }
    });
}

#[test]
fn authority_search_full_refinement_finds_a_winner_outside_the_fast_page() {
    run_test_with_cx(|cx| async move {
        let fixture = Fixture::new(&cx, Topology::Full).await;
        let mut fast_output = Vec::new();
        fixture
            .runtime(Some("fast"), "semantic-query", 3)
            .run_authority_search_with_writer_and_loader(&cx, &mut fast_output, |tier| {
                assert_eq!(tier, EmbedderTierTag::Fast);
                ready(Ok(fixture.fast.clone() as Arc<dyn Embedder>))
            })
            .await
            .unwrap();
        let fast_data = payload(&fast_output);
        assert_eq!(fast_data["results"][0]["doc_id"], "fast-leader");
        assert_eq!(fast_data["results"].as_array().unwrap().len(), 3);
        assert!(
            fast_data["results"]
                .as_array()
                .unwrap()
                .iter()
                .all(|hit| hit["doc_id"] != "quality-leader")
        );
        fixture.fast.reset();
        let mut loaded = Vec::new();
        let mut output = Vec::new();
        fixture
            .runtime(None, "semantic-query", 1)
            .run_authority_search_with_writer_and_loader(&cx, &mut output, |tier| {
                loaded.push(tier);
                let producer: Arc<dyn Embedder> = match tier {
                    EmbedderTierTag::Fast => fixture.fast.clone(),
                    EmbedderTierTag::Quality => fixture.quality.clone(),
                };
                ready(Ok(producer))
            })
            .await
            .unwrap();
        let data = payload(&output);
        assert_eq!(data["mode"], "full");
        assert_eq!(data["phase"], "refined");
        assert_eq!(data["results"][0]["doc_id"], "quality-leader");
        assert_eq!(
            loaded,
            vec![EmbedderTierTag::Fast, EmbedderTierTag::Quality]
        );
        assert_eq!((fixture.fast.calls(), fixture.quality.calls()), (1, 1));
        assert_eq!(data["results"][0]["metadata"]["version"], "original");
    });
}

#[test]
fn authority_search_partial_coverage_refuses_complete_modes_before_loading() {
    run_test_with_cx(|cx| async move {
        let fixture = Fixture::new(&cx, Topology::Partial).await;
        for mode in ["full", "quality"] {
            let mut output = Vec::new();
            let mut loads = 0;
            let result = fixture
                .runtime(Some(mode), "semantic-query", 1)
                .run_authority_search_with_writer_and_loader(&cx, &mut output, |_| {
                    loads += 1;
                    ready(Ok(fixture.fast.clone() as Arc<dyn Embedder>))
                })
                .await;
            assert!(result.is_err(), "{mode}");
            assert_eq!(loads, 0, "topology refusal must precede model work");
            assert!(output.is_empty());
        }
        let mut output = Vec::new();
        fixture
            .runtime(None, "semantic-query", 1)
            .run_authority_search_with_writer_and_loader(&cx, &mut output, |tier| {
                assert_eq!(tier, EmbedderTierTag::Fast);
                ready(Ok(fixture.fast.clone() as Arc<dyn Embedder>))
            })
            .await
            .unwrap();
        let data = payload(&output);
        assert_eq!(data["mode"], "fast");
        assert_eq!(data["topology"], "partial_quality");
        assert_eq!(data["quality_coverage"]["quality_documents"], 1);
        assert_eq!(data["quality_coverage"]["total_documents"], 4);
        assert_eq!(data["quality_coverage"]["parts_per_million"], 250_000);
        assert_eq!(data["results"][0]["doc_id"], "fast-leader");
        assert_eq!(fixture.quality.calls(), 0);

        fixture.fast.reset();
        let mut loaded = Vec::new();
        let mut refined_output = Vec::new();
        fixture
            .runtime(Some("partial"), "semantic-query", 3)
            .run_authority_search_with_writer_and_loader(&cx, &mut refined_output, |tier| {
                loaded.push(tier);
                let producer: Arc<dyn Embedder> = match tier {
                    EmbedderTierTag::Fast => fixture.fast.clone(),
                    EmbedderTierTag::Quality => fixture.quality.clone(),
                };
                ready(Ok(producer))
            })
            .await
            .unwrap();
        let refined = payload(&refined_output);
        assert_eq!(refined["mode"], "partial");
        assert_eq!(refined["phase"], "refined");
        assert_eq!(refined["topology"], "partial_quality");
        assert_eq!(refined["quality_coverage"], data["quality_coverage"]);
        assert_eq!(refined["candidates"]["quality"], 1);
        let hits = refined["results"].as_array().unwrap();
        assert_eq!(hits.len(), 3);
        let quality_hit = hits
            .iter()
            .find(|hit| hit["doc_id"] == "quality-leader")
            .expect("explicit partial refinement must return its quality candidate");
        assert_eq!(quality_hit["quality_score"], 1.0);
        assert_eq!(quality_hit["metadata"]["version"], "original");
        assert_eq!(quality_hit["title"], "retained quality-leader");
        assert_eq!(
            loaded,
            vec![EmbedderTierTag::Fast, EmbedderTierTag::Quality]
        );
        assert_eq!((fixture.fast.calls(), fixture.quality.calls()), (1, 1));
    });
}

#[test]
fn authority_search_retains_its_admitted_generation_across_model_loading() {
    run_test_with_cx(|cx| async move {
        let fixture = Fixture::new(&cx, Topology::Fast).await;
        let selected = fixture.receipt.open(&cx, IMAGE_BUDGET).unwrap();
        let lexical_before = selected
            .explain_lexical_document(&cx, "guidance", "fast-leader")
            .unwrap()
            .unwrap();
        let successor = build(
            &cx,
            &fixture.parent.path().join("successor-work"),
            Topology::Fast,
            2,
            (&fixture.fast, &fixture.quality),
            vec![
                IndexableDocument::new("successor-only", "fast-anchor replacement body")
                    .with_metadata("version", "successor"),
            ],
        )
        .await;
        fixture.fast.reset();
        let successor_path = fixture.parent.path().join("successor.json");
        let mut successor_receipt = None;
        let mut output = Vec::new();
        let model = Arc::new(RerankProbe::new("fast-leader", RerankBehavior::Succeed));
        let mut runtime = fixture.runtime(Some("fast"), RERANK_QUERY, 1);
        runtime.cli_input.overrides.explain = Some(true);
        enable_authority_rerank(&mut runtime, model.clone());
        runtime
            .run_authority_search_with_writer_and_loader(&cx, &mut output, |tier| {
                assert_eq!(tier, EmbedderTierTag::Fast);
                assert!(successor_receipt.is_none());
                successor_receipt = Some(publish(
                    &cx,
                    &fixture.root,
                    &fixture.root_path,
                    &successor_path,
                    &successor,
                    Topology::Fast,
                    Some(&selected),
                    0x62,
                ));
                ready(Ok(fixture.fast.clone() as Arc<dyn Embedder>))
            })
            .await
            .unwrap();
        let data = payload(&output);
        assert_eq!(
            data["authority"],
            serde_json::json!(fixture.receipt.authority)
        );
        assert_eq!(data["phase"], "reranked");
        assert_eq!(data["explanation_scope"], "retrieval");
        assert_eq!(data["results"][0]["doc_id"], "fast-leader");
        assert_eq!(data["results"][0]["metadata"]["version"], "original");
        assert_eq!(data["results"][0]["explanation"]["phase"], "Initial");
        assert_eq!(
            data["results"][0]["explanation"]["final_score"],
            data["results"][0]["score"]
        );
        let lexical_after = selected
            .explain_lexical_document(&cx, "guidance", "fast-leader")
            .unwrap()
            .unwrap();
        assert_eq!(
            lexical_before.score.to_bits(),
            lexical_after.score.to_bits()
        );
        assert_eq!(lexical_before.terms.len(), lexical_after.terms.len());
        assert!(lexical_after.terms.iter().any(|term| {
            term.text == "guidance" && term.score > 0.0 && term.doc_freq == Some(1)
        }));
        assert!(
            selected
                .explain_lexical_document(&cx, "replacement", "successor-only")
                .unwrap()
                .is_none()
        );
        assert_eq!(model.calls.load(Ordering::SeqCst), 1);
        assert!(model.documents.lock().unwrap()[0].iter().all(|document| {
            document.doc_id != "successor-only" && !document.text.contains("replacement body")
        }));
        assert!(
            data["results"][0]["snippet"]
                .as_str()
                .unwrap()
                .contains("retry guidance")
        );

        // A new request must not discover the successor through the stale
        // receipt, even though the earlier admitted reader remains usable.
        let mut refused = Vec::new();
        let mut loads = 0;
        assert!(
            fixture
                .runtime(Some("fast"), "semantic-query", 1)
                .run_authority_search_with_writer_and_loader(&cx, &mut refused, |_| {
                    loads += 1;
                    ready(Ok(fixture.fast.clone() as Arc<dyn Embedder>))
                })
                .await
                .is_err()
        );
        assert_eq!(loads, 0);
        assert!(refused.is_empty());
        successor_receipt.unwrap().open(&cx, IMAGE_BUDGET).unwrap();
        let mut current = fixture.runtime(Some("fast"), "semantic-query", 1);
        current.cli_input.authority_receipt = Some(successor_path);
        let mut current_output = Vec::new();
        current
            .run_authority_search_with_writer_and_loader(&cx, &mut current_output, |_| {
                ready(Ok(fixture.fast.clone() as Arc<dyn Embedder>))
            })
            .await
            .unwrap();
        assert_eq!(
            payload(&current_output)["results"][0]["doc_id"],
            "successor-only"
        );
    });
}

#[test]
fn authority_search_reads_authenticated_history_with_one_total_budget() {
    run_test_with_cx(|cx| async move {
        let fixture = Fixture::new(&cx, Topology::Fast).await;
        let mut head = fixture.receipt.open(&cx, IMAGE_BUDGET).unwrap();
        let mut previous_path = fixture.receipt_path.clone();
        for (sequence, kind) in [(2, "retained_predecessor"), (3, "retained_ancestor")] {
            let built = build(
                &cx,
                &fixture.parent.path().join(format!("work-{sequence}")),
                Topology::Fast,
                sequence,
                (&fixture.fast, &fixture.quality),
                vec![IndexableDocument::new("new-only", "different source")],
            )
            .await;
            let head_path = fixture.parent.path().join(format!("head-{sequence}.json"));
            let receipt = publish(
                &cx,
                &fixture.root,
                &fixture.root_path,
                &head_path,
                &built,
                Topology::Fast,
                Some(&head),
                0x60 + sequence,
            );
            head = receipt.open(&cx, IMAGE_BUDGET).unwrap();
            let mut search = fixture.runtime(Some("fast"), "semantic-query", 1);
            search.cli_input.authority_current_receipt = Some(head_path.clone());
            // The head has no matching ID. Both membership and source must
            // come from the exact historical reader admitted for this request.
            search.cli_input.filter = Some("path:FAST".into());
            let mut output = Vec::new();
            search
                .run_authority_search_with_writer_and_loader(&cx, &mut output, |tier| {
                    assert_eq!(tier, EmbedderTierTag::Fast);
                    ready(Ok(fixture.fast.clone() as Arc<dyn Embedder>))
                })
                .await
                .unwrap();
            let page = payload(&output);
            assert_eq!(page["selection_kind"], kind);
            assert_eq!(page["scope"]["eligible_documents"], 1);
            assert_eq!(
                page["selected_history_of"],
                serde_json::json!(receipt.authority)
            );
            assert_eq!(
                page["authority"],
                serde_json::json!(fixture.receipt.authority)
            );
            assert_eq!(page["results"][0]["doc_id"], "fast-leader");
            assert_eq!(page["results"][0]["metadata"]["version"], "original");
            assert!(
                page["results"][0]["snippet"]
                    .as_str()
                    .unwrap()
                    .contains("retry guidance")
            );

            let head_bytes =
                usize::try_from(head.retained_snapshot().retained_image_bytes().unwrap()).unwrap();
            for (current_path, budget) in [(&head_path, head_bytes), (&previous_path, IMAGE_BUDGET)]
            {
                search.cli_input.authority_current_receipt = Some(current_path.clone());
                search.cli_input.authority_max_image_bytes = Some(budget);
                let mut refused = Vec::new();
                let mut loads = 0;
                assert!(
                    search
                        .run_authority_search_with_writer_and_loader(&cx, &mut refused, |_| {
                            loads += 1;
                            ready(Ok(fixture.fast.clone() as Arc<dyn Embedder>))
                        })
                        .await
                        .is_err()
                );
                assert_eq!(loads, 0);
                assert!(refused.is_empty());
            }
            previous_path = head_path;
        }
    });
}

#[test]
fn current_source_keywords_keep_filesystem_search_available_after_vector_loss() {
    run_test_with_cx(|cx| async move {
        let fixture = Fixture::new(&cx, Topology::Fast).await;
        let snapshot = fixture.receipt.open(&cx, IMAGE_BUDGET).unwrap();
        let no_model = |_| -> std::future::Ready<SearchResult<Arc<dyn Embedder>>> {
            panic!("authenticated source search cannot load an embedding model")
        };
        let mut runtime = fixture.runtime(Some("lexical"), "retry", 1);
        runtime.cli_input.filter = Some("path:ordinary".to_owned());
        runtime.cli_input.overrides.explain = Some(true);
        let mut output = Vec::new();
        runtime
            .run_authority_search_with_writer_and_loader(&cx, &mut output, no_model)
            .await
            .unwrap();
        let healthy = payload(&output);
        let vector = fixture
            .receipt
            .root
            .join(&snapshot.metadata().vector_artifacts[0].path);
        fs::rename(vector, fixture.parent.path().join("lost-vector")).unwrap();
        output.clear();
        assert!(
            runtime
                .run_authority_search_with_writer_and_loader(&cx, &mut output, no_model)
                .await
                .is_err()
        );
        assert!(output.is_empty());
        runtime.cli_input.authority_mode = Some("source-only".to_owned());
        runtime
            .run_authority_search_with_writer_and_loader(&cx, &mut output, no_model)
            .await
            .unwrap();
        let recovered = payload(&output);
        assert_eq!(recovered["authority"], healthy["authority"]);
        assert_eq!(recovered["results"], healthy["results"]);
        assert_eq!(recovered["scope"]["eligible_documents"], 1);
        assert_eq!(recovered["results"][0]["doc_id"], "ordinary");
        assert_eq!(recovered["results"][0]["title"], "retained ordinary");
        assert!(
            recovered["results"][0]["snippet"]
                .as_str()
                .unwrap()
                .contains("retry")
        );
        assert_eq!(recovered["source_admission"], "authenticated_source_only");
        assert_eq!(recovered["semantic_components_verified"], false);
        runtime.cli_input.stream = true;
        runtime.cli_input.format = OutputFormat::Jsonl;
        output.clear();
        runtime
            .run_authority_search_with_writer_and_loader(&cx, &mut output, no_model)
            .await
            .unwrap();
        let stream: Vec<serde_json::Value> = std::str::from_utf8(&output)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert!(
            stream
                .iter()
                .any(|frame| frame["native_authority"]["source_admission"]
                    == "authenticated_source_only")
        );
        assert_eq!(stream.last().unwrap()["event"], "terminal");
        runtime.cli_input.stream = false;
        runtime.cli_input.format = OutputFormat::Json;
        runtime.cli_input.authority_max_source_bytes = Some(1);
        output.clear();
        assert!(
            runtime
                .run_authority_search_with_writer_and_loader(&cx, &mut output, no_model)
                .await
                .is_err()
        );
        assert!(output.is_empty());
        runtime.cli_input.authority_max_source_bytes = None;
        runtime.cli_input.authority_current_receipt = Some(fixture.receipt_path.clone());
        assert!(
            runtime
                .run_authority_search_with_writer_and_loader(&cx, &mut output, no_model)
                .await
                .is_err()
        );
        assert!(output.is_empty());
    });
}

#[test]
fn authority_search_refuses_receipt_and_image_budget_before_loading_models() {
    run_test_with_cx(|cx| async move {
        let fixture = Fixture::new(&cx, Topology::Fast).await;
        let snapshot = fixture.receipt.open(&cx, IMAGE_BUDGET).unwrap();
        for forbidden_floor in [false, true] {
            let mut invalid = fixture.receipt.clone();
            if forbidden_floor {
                invalid.attempt.as_mut().unwrap().requires_floor = true;
            } else {
                invalid.profile = "unsupported-profile".to_owned();
            }
            assert!(matches!(
                invalid.admit_opened(&cx, Arc::clone(snapshot.retained_snapshot()), IMAGE_BUDGET,),
                Err(SearchError::InvalidConfig { .. })
            ));
        }
        let mut bounded = fixture.receipt.clone();
        bounded.image_bytes = bounded.authority().unwrap().manifest_len;
        bounded.validate().unwrap();
        assert!(
            bounded
                .admit_opened(&cx, Arc::clone(snapshot.retained_snapshot()), IMAGE_BUDGET,)
                .is_err()
        );
        let mut changed = fixture.receipt.clone();
        changed.documents += 1;
        changed.validate().unwrap();
        let changed_path = fixture.parent.path().join("wrong-count.json");
        fs::write(&changed_path, serde_json::to_vec(&changed).unwrap()).unwrap();
        for wrong_count in [false, true] {
            let mut runtime = fixture.runtime(Some("fast"), "semantic-query", 1);
            if wrong_count {
                runtime.cli_input.authority_receipt = Some(changed_path.clone());
            } else {
                runtime.cli_input.authority_max_image_bytes = Some(1);
            }
            let mut loads = 0;
            let mut output = Vec::new();
            assert!(
                runtime
                    .run_authority_search_with_writer_and_loader(&cx, &mut output, |_| {
                        loads += 1;
                        ready(Ok(fixture.fast.clone() as Arc<dyn Embedder>))
                    })
                    .await
                    .is_err()
            );
            assert_eq!(loads, 0);
            assert!(output.is_empty());
        }
        fixture.receipt.open(&cx, IMAGE_BUDGET).unwrap();
    });
}

#[test]
fn authority_search_source_budget_and_precancellation_never_publish_success() {
    run_test_with_cx(|cx| async move {
        let fixture = Fixture::new(&cx, Topology::Fast).await;
        let mut runtime = fixture.runtime(Some("lexical"), "guidance", 1);
        runtime.cli_input.authority_max_source_bytes = Some(1);
        let mut output = Vec::new();
        let mut loads = 0;
        assert!(
            runtime
                .run_authority_search_with_writer_and_loader(&cx, &mut output, |_| {
                    loads += 1;
                    ready(Ok(fixture.fast.clone() as Arc<dyn Embedder>))
                })
                .await
                .is_err()
        );
        assert_eq!(loads, 0);
        assert!(output.is_empty());
        cx.set_cancel_requested(true);
        let result = fixture
            .runtime(Some("fast"), "semantic-query", 1)
            .run_authority_search_with_writer_and_loader(&cx, &mut output, |_| {
                loads += 1;
                ready(Ok(fixture.fast.clone() as Arc<dyn Embedder>))
            })
            .await;
        cx.set_cancel_requested(false);
        assert!(matches!(result, Err(SearchError::Cancelled { .. })));
        assert_eq!(loads, 0);
        assert!(output.is_empty());
        fixture.receipt.open(&cx, IMAGE_BUDGET).unwrap();
    });
}

#[test]
fn authority_search_rejects_unsupported_runtime_policy_and_honors_quality_override() {
    run_test_with_cx(|cx| async move {
        let fixture = Fixture::new(&cx, Topology::Full).await;
        for policy in [
            "stream",
            "priors",
            "shadow",
            "fast_only",
            "deferred_quality",
            "hard_pause",
            "quality_circuit",
            "strict_profile",
            "degraded_profile",
            "profile_override",
        ] {
            let mut runtime = fixture.runtime(Some("full"), "semantic-query", 1);
            match policy {
                "stream" => runtime.cli_input.stream = true,
                "priors" => runtime.config.search.ranking_priors = true,
                "shadow" => runtime.config.search.shadow_mode = true,
                "fast_only" => runtime.config.search.fast_only = true,
                "deferred_quality" => {
                    runtime.config.pressure.degradation_override =
                        crate::config::DegradationOverrideMode::ForceEmbedDeferred;
                }
                "hard_pause" | "quality_circuit" => {
                    runtime.config.search.fast_only = true;
                    runtime.cli_input.overrides.fast_only = Some(false);
                    runtime.config.pressure.hard_pause_requested = policy == "hard_pause";
                    runtime.config.pressure.quality_circuit_open = policy == "quality_circuit";
                }
                "strict_profile" | "degraded_profile" => {
                    runtime.config.search.fast_only = true;
                    runtime.cli_input.overrides.fast_only = Some(false);
                    runtime.config.pressure.profile = if policy == "strict_profile" {
                        crate::config::PressureProfile::Strict
                    } else {
                        crate::config::PressureProfile::Degraded
                    };
                }
                "profile_override" => {
                    runtime.cli_input.overrides.profile =
                        Some(crate::config::PressureProfile::Strict);
                }
                _ => unreachable!("the policy matrix is exhaustive"),
            }
            let mut output = Vec::new();
            let mut loads = 0;
            let result = runtime
                .run_authority_search_with_writer_and_loader(&cx, &mut output, |_| {
                    loads += 1;
                    ready(Ok(fixture.fast.clone() as Arc<dyn Embedder>))
                })
                .await;
            assert!(
                matches!(result, Err(SearchError::InvalidConfig { .. })),
                "{policy}"
            );
            assert_eq!(loads, 0, "{policy} must be refused before model work");
            assert!(output.is_empty(), "{policy}");
        }
        let mut runtime = fixture.runtime(Some("full"), "semantic-query", 1);
        runtime.config.search.fast_only = true;
        runtime.cli_input.overrides.fast_only = Some(false);
        let mut output = Vec::new();
        let mut loaded = Vec::new();
        runtime
            .run_authority_search_with_writer_and_loader(&cx, &mut output, |tier| {
                loaded.push(tier);
                let producer: Arc<dyn Embedder> = match tier {
                    EmbedderTierTag::Fast => fixture.fast.clone(),
                    EmbedderTierTag::Quality => fixture.quality.clone(),
                };
                ready(Ok(producer))
            })
            .await
            .unwrap();
        assert_eq!(
            loaded,
            vec![EmbedderTierTag::Fast, EmbedderTierTag::Quality]
        );
        assert_eq!(payload(&output)["results"][0]["doc_id"], "quality-leader");
        assert_eq!((fixture.fast.calls(), fixture.quality.calls()), (1, 1));
    });
}

#[test]
fn authority_stream_flushes_initial_before_loading_quality_and_never_replays_fast() {
    use std::io;
    use std::sync::Mutex;

    #[derive(Default)]
    struct Transport {
        pending: Vec<u8>,
        flushed: Arc<Mutex<Vec<u8>>>,
    }

    impl io::Write for Transport {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            self.pending.extend_from_slice(bytes);
            Ok(bytes.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            self.flushed.lock().unwrap().append(&mut self.pending);
            Ok(())
        }
    }

    fn frames(bytes: &[u8]) -> Vec<serde_json::Value> {
        std::str::from_utf8(bytes)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    }

    run_test_with_cx(|cx| async move {
        for (topology, mode) in [(Topology::Full, "full"), (Topology::Partial, "partial")] {
            let fixture = Fixture::new(&cx, topology).await;
            for failure in [None, Some("load"), Some("identity")] {
                fixture.fast.reset();
                fixture.quality.reset();
                let mut runtime = fixture.runtime(Some(mode), "semantic-query", 1);
                runtime.cli_input.overrides.explain = Some(true);
                runtime.cli_input.stream = true;
                runtime.cli_input.format = OutputFormat::Jsonl;
                let mut wire = Transport::default();
                let flushed = Arc::clone(&wire.flushed);
                let mut quality_loads = 0;
                let result = runtime
                    .run_authority_search_with_writer_and_loader(&cx, &mut wire, |tier| {
                        if tier == EmbedderTierTag::Fast {
                            return ready(Ok(fixture.fast.clone() as Arc<dyn Embedder>));
                        }
                        quality_loads += 1;
                        let initial = frames(&flushed.lock().unwrap());
                        let events: Vec<_> = initial
                            .iter()
                            .map(|v| v["event"].as_str().unwrap())
                            .collect();
                        assert_eq!(events, ["started", "progress", "result"]);
                        assert_eq!(
                            initial[1]["native_authority"]["authority"],
                            serde_json::json!(fixture.receipt.authority)
                        );
                        assert_eq!(initial[1]["native_authority"]["phase"], "initial");
                        assert_eq!(initial[2]["payload"]["item"]["doc_id"], "fast-leader");
                        let item = &initial[2]["payload"]["item"];
                        assert_eq!(item["explanation"]["phase"], "Initial");
                        assert_eq!(item["explanation"]["final_score"], item["score"]);
                        assert!(item["explanation"]["components"].is_array());
                        assert_eq!(
                            initial[1]["native_authority"]["explanation_scope"],
                            "retrieval"
                        );
                        assert_eq!(fixture.quality.calls(), 0);
                        ready(match failure {
                            Some("load") => Err(SearchError::EmbedderUnavailable {
                                model: "quality".into(),
                                reason: "test load failure".into(),
                            }),
                            Some(_) => Ok(fixture.fast.clone() as Arc<dyn Embedder>),
                            None => Ok(fixture.quality.clone() as Arc<dyn Embedder>),
                        })
                    })
                    .await;
                assert_eq!(quality_loads, 1);
                assert_eq!(fixture.fast.calls(), 1);
                let all = frames(&flushed.lock().unwrap());
                for (seq, frame) in all.iter().enumerate() {
                    assert_eq!(frame["seq"], seq);
                    assert_eq!(frame["stream_id"], all[0]["stream_id"]);
                }
                let terminal = all.last().unwrap();
                assert_eq!(terminal["event"], "terminal");
                if failure.is_some() {
                    assert!(result.is_err());
                    assert_eq!(all.len(), 4);
                    assert_eq!(terminal["payload"]["status"], "failed");
                    assert_eq!(fixture.quality.calls(), 0);
                } else {
                    result.unwrap();
                    assert_eq!(all.len(), 6);
                    assert_eq!(all[3]["native_authority"]["phase"], "refined");
                    assert_eq!(
                        all[3]["native_authority"]["authority"],
                        all[1]["native_authority"]["authority"]
                    );
                    assert_eq!(all[4]["event"], "result");
                    let item = &all[4]["payload"]["item"];
                    assert_eq!(item["explanation"]["phase"], "Refined");
                    assert_eq!(item["explanation"]["final_score"], item["score"]);
                    assert_eq!(terminal["payload"]["status"], "completed");
                    assert_eq!(fixture.quality.calls(), 1);
                }
            }
        }
    });
}

#[test]
fn authority_fast_model_load_wakes_on_cancellation_and_drops_the_loader() {
    #[derive(Default)]
    struct WakeCount(AtomicUsize);

    impl std::task::Wake for WakeCount {
        fn wake(self: Arc<Self>) {
            self.wake_by_ref();
        }

        fn wake_by_ref(self: &Arc<Self>) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    struct LoadLifetime<'a>(&'a AtomicUsize);

    impl Drop for LoadLifetime<'_> {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    run_test_with_cx(|cx| async move {
        let fixture = Fixture::new(&cx, Topology::Full).await;
        for stream in [false, true] {
            let request = Cx::for_testing();
            let mut runtime = fixture.runtime(Some("full"), "semantic-query", 1);
            runtime.cli_input.stream = stream;
            if stream {
                runtime.cli_input.format = OutputFormat::Jsonl;
            }
            let mut output = Vec::new();
            let polls = AtomicUsize::new(0);
            let drops = AtomicUsize::new(0);
            let count = Arc::new(WakeCount::default());
            let waker = Waker::from(Arc::clone(&count));
            let mut task = Context::from_waker(&waker);
            let mut query = Box::pin(runtime.run_authority_search_with_writer_and_loader(
                &request,
                &mut output,
                |tier| {
                    assert_eq!(tier, EmbedderTierTag::Fast);
                    let lifetime = LoadLifetime(&drops);
                    let polls = &polls;
                    async move {
                        let _lifetime = lifetime;
                        std::future::poll_fn(|_| {
                            polls.fetch_add(1, Ordering::SeqCst);
                            Poll::Pending
                        })
                        .await
                    }
                },
            ));
            assert!(query.as_mut().poll(&mut task).is_pending());
            assert_eq!(polls.load(Ordering::SeqCst), 1);

            let wakes_before_cancel = count.0.load(Ordering::SeqCst);
            request.cancel_fast(asupersync::CancelKind::User);
            assert!(
                count.0.load(Ordering::SeqCst) > wakes_before_cancel,
                "cancellation must wake the request before it is polled again"
            );
            let Poll::Ready(Err(error)) = query.as_mut().poll(&mut task) else {
                panic!("cancelled fast-model acquisition must finish the request");
            };
            assert_eq!(polls.load(Ordering::SeqCst), 1);
            assert_eq!(drops.load(Ordering::SeqCst), 1);
            drop(query);
            if stream {
                let frames = authority_frames(&output);
                assert_eq!(frames.len(), 2);
                assert_eq!(frames[0]["event"], "started");
                assert_eq!(frames[1]["event"], "terminal");
                assert_eq!(frames[1]["payload"]["status"], "cancelled");
                assert_eq!(
                    frames[1]["payload"]["exit_code"],
                    crate::adapters::cli::exit_code::INTERRUPTED
                );
            } else {
                assert!(matches!(error, SearchError::Cancelled { .. }));
                assert!(output.is_empty());
            }
        }
        assert_eq!((fixture.fast.calls(), fixture.quality.calls()), (0, 0));
    });
}

#[test]
fn authority_search_quality_loading_obeys_the_virtual_deadline() {
    run_with_virtual_time(|cx, clock, timer| async move {
        let fixture = Fixture::new(&cx, Topology::Quality).await;
        let mut runtime = fixture.runtime(Some("quality"), "semantic-query", 1);
        runtime.config.search.quality_timeout_ms = 10;
        let mut output = Vec::new();
        let mut loads = 0;
        let mut query = Box::pin(runtime.run_authority_search_with_writer_and_loader(
            &cx,
            &mut output,
            |tier| {
                assert_eq!(tier, EmbedderTierTag::Quality);
                loads += 1;
                std::future::pending::<SearchResult<Arc<dyn Embedder>>>()
            },
        ));
        assert!(
            query
                .as_mut()
                .poll(&mut Context::from_waker(Waker::noop()))
                .is_pending()
        );
        assert_eq!(timer.pending_count(), 1);
        clock.advance(10_000_000);
        let _ = timer.process_timers();
        assert!(matches!(
            query.as_mut().poll(&mut Context::from_waker(Waker::noop())),
            Poll::Ready(Err(SearchError::SearchTimeout { budget_ms: 10, .. }))
        ));
        drop(query);
        assert_eq!(loads, 1);
        assert!(output.is_empty());
        assert!(timer.is_empty());
        assert!(!cx.is_cancel_requested());
        assert_eq!((fixture.fast.calls(), fixture.quality.calls()), (0, 0));
        fixture.receipt.open(&cx, IMAGE_BUDGET).unwrap();
    });
}

#[test]
fn authority_search_model_loading_initial_and_refinement_share_one_budget() {
    run_with_virtual_time(|cx, clock, timer| async move {
        let fixture = Fixture::new(&cx, Topology::Full).await;
        for pending_initial in [false, true] {
            let mut fast = Producer::new(EmbedderTierTag::Fast);
            fast.pending_query = pending_initial;
            let fast = Arc::new(fast);
            let mut quality = Producer::new(EmbedderTierTag::Quality);
            quality.pending_query = !pending_initial;
            let quality = Arc::new(quality);
            let mut runtime = fixture.runtime(Some("full"), "semantic-query", 1);
            runtime.config.search.quality_timeout_ms = 10;
            let mut output = Vec::new();
            let mut loaded = Vec::new();
            let mut query = Box::pin(runtime.run_authority_search_with_writer_and_loader(
                &cx,
                &mut output,
                |tier| {
                    loaded.push(tier);
                    let producer: Arc<dyn Embedder> = match tier {
                        EmbedderTierTag::Fast => fast.clone(),
                        EmbedderTierTag::Quality => {
                            // Cold startup spends nine of the ten milliseconds.
                            clock.advance(9_000_000);
                            quality.clone()
                        }
                    };
                    ready(Ok(producer))
                },
            ));
            assert!(
                query
                    .as_mut()
                    .poll(&mut Context::from_waker(Waker::noop()))
                    .is_pending()
            );
            assert_eq!(fast.calls(), 1);
            assert_eq!(quality.calls(), usize::from(!pending_initial));
            assert_eq!(timer.pending_count(), 1);
            clock.advance(999_999);
            let _ = timer.process_timers();
            assert!(
                query
                    .as_mut()
                    .poll(&mut Context::from_waker(Waker::noop()))
                    .is_pending()
            );
            clock.advance(1);
            let _ = timer.process_timers();
            assert!(matches!(
                query.as_mut().poll(&mut Context::from_waker(Waker::noop())),
                Poll::Ready(Err(SearchError::SearchTimeout { budget_ms: 10, .. }))
            ));
            drop(query);
            assert_eq!(
                loaded,
                vec![EmbedderTierTag::Fast, EmbedderTierTag::Quality]
            );
            assert!(output.is_empty());
            assert!(timer.is_empty());
            assert!(!cx.is_cancel_requested());
        }
    });
}

const RERANK_QUERY: &str = "semantic-query how can network failures be recovered";

#[derive(Clone, Copy)]
enum RerankBehavior {
    Succeed,
    Fail,
    Malformed,
    Pending,
    Cancel,
}

struct RerankProbe {
    preferred: &'static str,
    behavior: RerankBehavior,
    calls: AtomicUsize,
    documents: std::sync::Mutex<Vec<Vec<frankensearch_core::RerankDocument>>>,
    flushed: Option<Arc<std::sync::Mutex<Vec<u8>>>>,
}

impl RerankProbe {
    fn new(preferred: &'static str, behavior: RerankBehavior) -> Self {
        Self {
            preferred,
            behavior,
            calls: AtomicUsize::new(0),
            documents: std::sync::Mutex::new(Vec::new()),
            flushed: None,
        }
    }
}

impl frankensearch_core::Reranker for RerankProbe {
    fn id(&self) -> &'static str {
        "fsfs-authority-reranker"
    }

    fn model_name(&self) -> &str {
        self.id()
    }

    fn rerank<'a>(
        &'a self,
        cx: &'a Cx,
        _: &'a str,
        documents: &'a [frankensearch_core::RerankDocument],
    ) -> SearchFuture<'a, Vec<frankensearch_core::RerankScore>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.documents.lock().unwrap().push(documents.to_vec());
        if let Some(flushed) = &self.flushed {
            let frames = authority_frames(&flushed.lock().unwrap());
            assert_eq!(frames.last().unwrap()["event"], "result");
            assert!(
                frames
                    .iter()
                    .any(|frame| frame["native_authority"]["phase"] == "initial")
            );
            assert!(
                frames
                    .iter()
                    .all(|frame| frame["native_authority"]["phase"] != "reranked")
            );
        }
        Box::pin(async move {
            match self.behavior {
                RerankBehavior::Fail => {
                    return Err(SearchError::RerankFailed {
                        model: self.id().to_owned(),
                        source: "fixture rerank failure".into(),
                    });
                }
                RerankBehavior::Pending => std::future::pending::<()>().await,
                RerankBehavior::Cancel => cx.set_cancel_requested(true),
                RerankBehavior::Succeed | RerankBehavior::Malformed => {}
            }
            let mut scores: Vec<_> = documents
                .iter()
                .enumerate()
                .map(
                    |(original_rank, document)| frankensearch_core::RerankScore {
                        doc_id: document.doc_id.clone(),
                        score: if document.doc_id == self.preferred {
                            1.0
                        } else {
                            0.0
                        },
                        original_rank,
                        raw_logit: None,
                    },
                )
                .collect();
            if matches!(self.behavior, RerankBehavior::Malformed) {
                scores[0].doc_id = "foreign-document".to_owned();
            }
            scores.sort_by(|left, right| right.score.total_cmp(&left.score));
            Ok(scores)
        })
    }
}

fn enable_authority_rerank(runtime: &mut FsfsRuntime, model: Arc<RerankProbe>) {
    runtime.config.search.rerank = true;
    runtime.config.search.rerank_timeout_ms = 60_000;
    runtime.reranker = Arc::new(std::sync::OnceLock::from(crate::runtime::RerankerSlot(
        Some(model),
    )));
}

fn authority_frames(bytes: &[u8]) -> Vec<serde_json::Value> {
    std::str::from_utf8(bytes)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

#[derive(Default)]
struct RerankTransport {
    pending: Vec<u8>,
    flushed: Arc<std::sync::Mutex<Vec<u8>>>,
}

impl std::io::Write for RerankTransport {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.pending.extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.flushed.lock().unwrap().append(&mut self.pending);
        Ok(())
    }
}

#[test]
fn lexical_authority_reranks_a_filtered_window_without_embedding_models() {
    run_test_with_cx(|cx| async move {
        let docs = ["allowed-a", "allowed-b", "outside"]
            .into_iter()
            .map(|id| IndexableDocument::new(id, RERANK_QUERY).with_metadata("version", "original"))
            .collect();
        let fixture = Fixture::with_documents(&cx, Topology::Fast, docs).await;
        let mut runtime = fixture.runtime(Some("lexical"), RERANK_QUERY, 2);
        runtime.cli_input.filter = Some("path:allowed".to_owned());
        runtime.cli_input.overrides.explain = Some(true);
        let no_embeddings = |_| -> std::future::Ready<SearchResult<Arc<dyn Embedder>>> {
            panic!("lexical reranking loaded an embedding model")
        };

        let mut control = Vec::new();
        runtime
            .run_authority_search_with_writer_and_loader(&cx, &mut control, no_embeddings)
            .await
            .unwrap();
        let control = payload(&control);
        let previous = &control["results"][1];
        let preferred = match previous["doc_id"].as_str().unwrap() {
            "allowed-a" => "allowed-a",
            "allowed-b" => "allowed-b",
            other => panic!("unexpected scoped result {other}"),
        };
        let model = Arc::new(RerankProbe::new(preferred, RerankBehavior::Succeed));
        enable_authority_rerank(&mut runtime, model.clone());
        runtime.cli_input.overrides.limit = Some(1);
        let mut output = Vec::new();
        runtime
            .run_authority_search_with_writer_and_loader(&cx, &mut output, no_embeddings)
            .await
            .unwrap();
        let final_page = payload(&output);
        assert_eq!(final_page["mode"], "lexical");
        assert_eq!(final_page["phase"], "reranked");
        assert_eq!(final_page["rerank_requested"], true);
        assert_eq!(final_page["evaluated"], 2);
        assert_eq!(final_page["returned_hits"], 1);
        assert_eq!(final_page["authority"], control["authority"]);
        let hit = &final_page["results"][0];
        assert_eq!(hit["doc_id"], preferred);
        assert_eq!(hit["rerank_score"], 1.0);
        for key in [
            "score",
            "lexical_score",
            "explanation",
            "metadata",
            "snippet",
        ] {
            assert_eq!(hit[key], previous[key], "{key}");
        }
        {
            let documents = model.documents.lock().unwrap();
            assert_eq!(documents[0].len(), 2);
            assert!(documents[0].iter().all(|doc| {
                doc.doc_id.starts_with("allowed-") && doc.text.contains(RERANK_QUERY)
            }));
            drop(documents);
        }

        let mut wire = RerankTransport::default();
        let mut failing = RerankProbe::new(preferred, RerankBehavior::Malformed);
        failing.flushed = Some(Arc::clone(&wire.flushed));
        enable_authority_rerank(&mut runtime, Arc::new(failing));
        runtime.cli_input.stream = true;
        runtime.cli_input.format = OutputFormat::Jsonl;
        assert!(
            runtime
                .run_authority_search_with_writer_and_loader(&cx, &mut wire, no_embeddings)
                .await
                .is_err()
        );
        let frames = authority_frames(&wire.flushed.lock().unwrap());
        assert_eq!(frames.last().unwrap()["payload"]["status"], "failed");
        assert!(
            frames
                .iter()
                .all(|frame| frame["native_authority"]["phase"] != "reranked")
        );

        runtime.cli_input.stream = false;
        runtime.cli_input.format = OutputFormat::Json;
        runtime.reranker = Arc::new(std::sync::OnceLock::from(crate::runtime::RerankerSlot(
            None,
        )));
        for query in [
            "-absent",
            "zephyrium keplerite xenolith dubnium strontium yttrium erbium",
        ] {
            runtime.cli_input.query = Some(query.to_owned());
            let mut output = Vec::new();
            runtime
                .run_authority_search_with_writer_and_loader(&cx, &mut output, no_embeddings)
                .await
                .unwrap();
            assert_eq!(payload(&output)["phase"], "initial");
        }
        runtime.cli_input.stream = true;
        runtime.cli_input.format = OutputFormat::Jsonl;
        let mut empty = Vec::new();
        runtime
            .run_authority_search_with_writer_and_loader(&cx, &mut empty, no_embeddings)
            .await
            .unwrap();
        let frames = authority_frames(&empty);
        let events: Vec<_> = frames
            .iter()
            .map(|frame| frame["event"].as_str().unwrap())
            .collect();
        assert_eq!(events, ["started", "progress", "terminal"]);
        let evidence = &frames[1]["native_authority"];
        assert_eq!(evidence["phase"], "initial");
        assert_eq!(evidence["rerank_requested"], true);
        assert_eq!(evidence["rerank_applied"], false);
        assert_eq!(evidence["evaluated"], 0);
        assert_eq!(frames[2]["payload"]["status"], "completed");
    });
}

#[test]
fn authority_rerank_promotes_filtered_candidates_and_preserves_retrieval_evidence() {
    run_test_with_cx(|cx| async move {
        for (topology, mode) in [
            (Topology::Fast, "fast"),
            (Topology::Quality, "quality"),
            (Topology::Full, "full"),
            (Topology::Partial, "partial"),
        ] {
            let fixture = Fixture::new(&cx, topology).await;
            let preferred = if matches!(mode, "fast" | "partial") {
                "quality-leader"
            } else {
                "fast-leader"
            };
            let mut runtime = fixture.runtime(Some(mode), RERANK_QUERY, 2);
            runtime.cli_input.filter = Some("path:leader".to_owned());
            let load = |tier| {
                let producer: Arc<dyn Embedder> = match tier {
                    EmbedderTierTag::Fast => fixture.fast.clone(),
                    EmbedderTierTag::Quality => fixture.quality.clone(),
                };
                ready(Ok(producer))
            };
            let mut control = Vec::new();
            runtime
                .run_authority_search_with_writer_and_loader(&cx, &mut control, load)
                .await
                .unwrap();
            let control = payload(&control);
            assert_ne!(control["results"][0]["doc_id"], preferred);
            let previous = control["results"]
                .as_array()
                .unwrap()
                .iter()
                .find(|hit| hit["doc_id"] == preferred)
                .unwrap();

            fixture.fast.reset();
            fixture.quality.reset();
            let model = Arc::new(RerankProbe::new(preferred, RerankBehavior::Succeed));
            enable_authority_rerank(&mut runtime, model.clone());
            runtime.cli_input.overrides.limit = Some(1);
            // The direct runtime API must honor the CLI switch as well as the
            // merged config that the executable normally supplies.
            runtime.config.search.rerank = false;
            runtime.cli_input.overrides.rerank = Some(true);
            let mut output = Vec::new();
            runtime
                .run_authority_search_with_writer_and_loader(&cx, &mut output, load)
                .await
                .unwrap();
            let page = payload(&output);
            assert_eq!(page["phase"], "reranked");
            assert_eq!(page["rerank_applied"], true);
            assert_eq!(page["reranker"], "fsfs-authority-reranker");
            assert_eq!(page["rerank_window"], 2);
            assert_eq!(page["evaluated"], 2);
            assert_eq!(page["scope"]["eligible_documents"], 2);
            assert_eq!(page["total_documents"], 4);
            assert_eq!(page["returned_hits"], 1);
            assert_eq!(page["authority"], control["authority"]);
            assert_eq!(page["candidates"], control["candidates"]);
            assert_eq!(page["quality_coverage"], control["quality_coverage"]);
            let winner = &page["results"][0];
            assert_eq!(winner["doc_id"], preferred);
            assert_eq!(winner["rerank_score"], 1.0);
            assert_eq!(winner["metadata"]["version"], "original");
            for field in [
                "score",
                "fast_score",
                "quality_score",
                "lexical_score",
                "metadata",
                "explanation",
                "title",
                "snippet",
            ] {
                assert_eq!(winner[field], previous[field], "{mode}: {field}");
            }
            assert_eq!(model.calls.load(Ordering::SeqCst), 1);
            let observed = model.documents.lock().unwrap();
            assert_eq!(observed[0].len(), 2);
            assert!(observed[0].iter().all(|document| {
                document.doc_id.ends_with("leader")
                    && document.text.contains("retry")
                    && !document.text.contains("foreign")
            }));
            drop(observed);
            assert_eq!(
                fixture.fast.calls(),
                usize::from(mode != "quality"),
                "{mode}"
            );
            assert_eq!(
                fixture.quality.calls(),
                usize::from(mode != "fast"),
                "{mode}"
            );
        }
    });
}

#[test]
fn authority_rerank_stream_delivers_retrieval_before_scoring_and_keeps_failures_terminal() {
    run_test_with_cx(|cx| async move {
        for (topology, mode) in [
            (Topology::Fast, "fast"),
            (Topology::Quality, "quality"),
            (Topology::Full, "full"),
            (Topology::Partial, "partial"),
        ] {
            let fixture = Fixture::new(&cx, topology).await;
            for behavior in [
                RerankBehavior::Succeed,
                RerankBehavior::Fail,
                RerankBehavior::Malformed,
            ] {
                let mut wire = RerankTransport::default();
                let mut probe = RerankProbe::new("ordinary", behavior);
                probe.flushed = Some(Arc::clone(&wire.flushed));
                let model = Arc::new(probe);
                let mut runtime = fixture.runtime(Some(mode), RERANK_QUERY, 1);
                enable_authority_rerank(&mut runtime, model.clone());
                runtime.cli_input.stream = true;
                runtime.cli_input.format = OutputFormat::Jsonl;
                let result = runtime
                    .run_authority_search_with_writer_and_loader(&cx, &mut wire, |tier| {
                        let producer: Arc<dyn Embedder> = match tier {
                            EmbedderTierTag::Fast => fixture.fast.clone(),
                            EmbedderTierTag::Quality => fixture.quality.clone(),
                        };
                        ready(Ok(producer))
                    })
                    .await;
                let frames = authority_frames(&wire.flushed.lock().unwrap());
                assert_eq!(model.calls.load(Ordering::SeqCst), 1);
                assert_eq!(
                    frames
                        .iter()
                        .filter(|frame| frame["event"] == "terminal")
                        .count(),
                    1
                );
                let pages: Vec<_> = frames
                    .iter()
                    .filter(|frame| frame["event"] == "progress")
                    .collect();
                let phases: Vec<_> = pages
                    .iter()
                    .map(|frame| frame["native_authority"]["phase"].as_str().unwrap())
                    .collect();
                let mut expected = vec!["initial"];
                if matches!(mode, "full" | "partial") {
                    expected.push("refined");
                }
                let succeeded = matches!(behavior, RerankBehavior::Succeed);
                if succeeded {
                    result.unwrap();
                    expected.push("reranked");
                    assert_eq!(pages.last().unwrap()["payload"]["stage"], "rerank");
                    assert_eq!(
                        pages.last().unwrap()["native_authority"]["rerank_applied"],
                        true
                    );
                } else {
                    assert!(result.is_err());
                    assert!(
                        pages
                            .iter()
                            .all(|page| { page["native_authority"]["rerank_applied"] == false })
                    );
                }
                assert_eq!(phases, expected);
                for (seq, frame) in frames.iter().enumerate() {
                    assert_eq!(frame["seq"], seq);
                    assert_eq!(frame["stream_id"], frames[0]["stream_id"]);
                }
                for page in pages {
                    assert_eq!(
                        page["native_authority"]["authority"],
                        serde_json::json!(fixture.receipt.authority)
                    );
                }
                assert_eq!(
                    frames.last().unwrap()["payload"]["status"],
                    if succeeded { "completed" } else { "failed" }
                );
            }
        }
    });
}

#[test]
fn authority_rerank_admission_skips_non_rerank_shapes_and_refuses_missing_providers() {
    run_test_with_cx(|cx| async move {
        let fixture = Fixture::new(&cx, Topology::Fast).await;
        for case in [
            "missing",
            "missing_stream",
            "filter",
            "receipt",
            "empty",
            "complement",
            "disabled",
        ] {
            let mut runtime = fixture.runtime(Some("fast"), RERANK_QUERY, 1);
            runtime.config.search.rerank = true;
            runtime.reranker = Arc::new(std::sync::OnceLock::from(crate::runtime::RerankerSlot(
                None,
            )));
            match case {
                "filter" => runtime.cli_input.filter = Some("metadata:lang".to_owned()),
                "receipt" => {
                    runtime.cli_input.authority_receipt =
                        Some(fixture.parent.path().join("absent-receipt.json"));
                }
                "empty" => runtime.cli_input.filter = Some("path:no-such-document".to_owned()),
                "complement" => runtime.cli_input.query = Some("-garden".to_owned()),
                "disabled" => runtime.cli_input.overrides.rerank = Some(false),
                "missing_stream" => {
                    runtime.cli_input.stream = true;
                    runtime.cli_input.format = OutputFormat::Jsonl;
                }
                "missing" => {}
                _ => unreachable!(),
            }
            let mut output = Vec::new();
            let mut loads = 0;
            let result = runtime
                .run_authority_search_with_writer_and_loader(&cx, &mut output, |_| {
                    loads += 1;
                    ready(Ok(fixture.fast.clone() as Arc<dyn Embedder>))
                })
                .await;
            if matches!(case, "empty" | "complement" | "disabled") {
                result.unwrap();
                let page = payload(&output);
                assert_eq!(page["phase"], "initial");
                assert_ne!(page["rerank_applied"], true);
                if case != "disabled" {
                    assert_eq!(page["rerank_window"], 0);
                    assert_eq!(page["evaluated"], 0);
                }
                if case == "empty" {
                    assert_eq!(page["results"], serde_json::json!([]));
                }
            } else {
                let error = result.unwrap_err();
                if case == "missing_stream" {
                    let frames = authority_frames(&output);
                    assert_eq!(frames[1]["native_authority"]["phase"], "initial");
                    assert_eq!(frames[2]["event"], "result");
                    assert_eq!(frames.last().unwrap()["payload"]["status"], "failed");
                    assert_eq!(
                        frames
                            .iter()
                            .filter(|frame| frame["event"] == "terminal")
                            .count(),
                        1
                    );
                } else {
                    assert_eq!(
                        matches!(error, SearchError::RerankerUnavailable { .. }),
                        case == "missing"
                    );
                    assert!(output.is_empty(), "{case}");
                }
                assert_eq!(
                    loads,
                    usize::from(matches!(case, "missing" | "missing_stream")),
                    "{case}"
                );
            }
        }
    });
}

#[test]
fn authority_rerank_source_budget_and_provider_errors_never_publish_buffered_success() {
    run_test_with_cx(|cx| async move {
        let mut source = documents("original");
        source[1].content = format!("ordinary-anchor retry {}", "retained ".repeat(1_000));
        let fixture = Fixture::with_documents(&cx, Topology::Fast, source).await;
        for (behavior, source_budget) in [
            (RerankBehavior::Succeed, Some(512)),
            (RerankBehavior::Fail, None),
            (RerankBehavior::Malformed, None),
            (RerankBehavior::Cancel, None),
        ] {
            let model = Arc::new(RerankProbe::new("ordinary", behavior));
            let mut runtime = fixture.runtime(Some("fast"), RERANK_QUERY, 1);
            enable_authority_rerank(&mut runtime, model.clone());
            runtime.cli_input.authority_max_source_bytes = source_budget;
            let mut output = Vec::new();
            let result = runtime
                .run_authority_search_with_writer_and_loader(&cx, &mut output, |_| {
                    ready(Ok(fixture.fast.clone() as Arc<dyn Embedder>))
                })
                .await;
            cx.set_cancel_requested(false);
            assert!(result.is_err());
            assert!(output.is_empty());
            assert_eq!(
                model.calls.load(Ordering::SeqCst),
                usize::from(source_budget.is_none())
            );
            if matches!(behavior, RerankBehavior::Cancel) {
                assert!(matches!(result, Err(SearchError::Cancelled { .. })));
            }
        }
        fixture.receipt.open(&cx, IMAGE_BUDGET).unwrap();
    });
}

#[test]
fn authority_rerank_uses_its_own_deadline_after_quality_is_delivered() {
    run_with_virtual_time(|cx, clock, timer| async move {
        let fixture = Fixture::new(&cx, Topology::Full).await;
        let model = Arc::new(RerankProbe::new("ordinary", RerankBehavior::Pending));
        let mut runtime = fixture.runtime(Some("full"), RERANK_QUERY, 1);
        runtime.config.search.rerank = true;
        // Keep cold acquisition parked until both retrieval pages are flushed.
        let gate =
            asupersync::sync::OwnedMutexGuard::lock(Arc::clone(&runtime.reranker_load_gate), &cx)
                .await
                .unwrap();
        runtime.config.search.quality_timeout_ms = 5;
        runtime.config.search.rerank_timeout_ms = 20;
        runtime.cli_input.stream = true;
        runtime.cli_input.format = OutputFormat::Jsonl;
        let mut wire = RerankTransport::default();
        let flushed = Arc::clone(&wire.flushed);
        let mut query =
            Box::pin(
                runtime.run_authority_search_with_writer_and_loader(&cx, &mut wire, |tier| {
                    let producer: Arc<dyn Embedder> = match tier {
                        EmbedderTierTag::Fast => fixture.fast.clone(),
                        EmbedderTierTag::Quality => {
                            clock.advance(4_000_000);
                            fixture.quality.clone()
                        }
                    };
                    ready(Ok(producer))
                }),
            );
        assert!(
            query
                .as_mut()
                .poll(&mut Context::from_waker(Waker::noop()))
                .is_pending()
        );
        assert_eq!(model.calls.load(Ordering::SeqCst), 0);
        let before = authority_frames(&flushed.lock().unwrap());
        assert_eq!(before[1]["native_authority"]["phase"], "initial");
        assert_eq!(before[3]["native_authority"]["phase"], "refined");
        assert_eq!(timer.pending_count(), 1);

        // Time spent waiting for the shared loader must come out of the same
        // 20 ms budget as scoring. It does not use the old quality deadline.
        clock.advance(14_000_000);
        assert!(
            runtime
                .reranker
                .set(crate::runtime::RerankerSlot(Some(model.clone())))
                .is_ok()
        );
        drop(gate);
        assert!(
            query
                .as_mut()
                .poll(&mut Context::from_waker(Waker::noop()))
                .is_pending()
        );
        assert_eq!(model.calls.load(Ordering::SeqCst), 1);
        clock.advance(5_000_000);
        let _ = timer.process_timers();
        assert!(
            query
                .as_mut()
                .poll(&mut Context::from_waker(Waker::noop()))
                .is_pending()
        );
        clock.advance(1_000_000);
        let _ = timer.process_timers();
        assert!(
            query
                .as_mut()
                .poll(&mut Context::from_waker(Waker::noop()))
                .is_ready()
        );
        drop(query);
        let frames = authority_frames(&flushed.lock().unwrap());
        assert_eq!(frames.last().unwrap()["event"], "terminal");
        assert_eq!(frames.last().unwrap()["payload"]["status"], "failed");
        assert!(
            frames
                .iter()
                .all(|frame| frame["native_authority"]["phase"] != "reranked")
        );
        assert!(timer.is_empty());
        assert!(!cx.is_cancel_requested());
        assert_eq!((fixture.fast.calls(), fixture.quality.calls()), (1, 1));
        fixture.receipt.open(&cx, IMAGE_BUDGET).unwrap();
    });
}

#[test]
fn authority_visibility_scope_matches_independent_eligible_only_generation_and_isolates_bm25_and_explanations()
 {
    run_test_with_cx(|cx| async move {
        let eligible = vec![
            IndexableDocument::new("public/alpha.rs", "ordinary-anchor retry backoff alpha")
                .with_title("Public Alpha")
                .with_metadata("path", "public/alpha.rs"),
            IndexableDocument::new("public/beta.rs", "fast-anchor retry resilience beta")
                .with_title("Public Beta")
                .with_metadata("path", "public/beta.rs"),
            IndexableDocument::new("public/gamma.rs", "garden flower cultivation")
                .with_title("Public Gamma")
                .with_metadata("path", "public/gamma.rs"),
        ];
        let mut polluted = eligible.clone();
        // Hidden duplicates & heavily weighted hidden neighbors that alter
        // full-corpus BM25 DF/IDF and avgdl if not excluded before scoring.
        for idx in 0..8 {
            polluted.push(
                IndexableDocument::new(
                    format!("secret/hidden-dup-{idx}.rs"),
                    format!(
                        "fast-anchor quality-anchor {}",
                        "retry backoff resilience ".repeat(10 + idx)
                    ),
                )
                .with_title(format!("Secret Neighbor {idx}"))
                .with_metadata("path", format!("secret/hidden-dup-{idx}.rs")),
            );
        }

        let clean = Fixture::with_documents(&cx, Topology::Full, eligible).await;
        let dirty = Fixture::with_documents(&cx, Topology::Full, polluted).await;

        // First prove non-vacuity: ordinary `--filter path:public` (without
        // `--visibility-scope`) keeps full-corpus `total_documents == 11` and
        // different BM25 scores / doc_freq than the clean eligible-only index.
        let mut ordinary_rt = dirty.runtime(Some("lexical"), "retry", 10);
        ordinary_rt.cli_input.filter = Some("path:public".into());
        ordinary_rt.cli_input.overrides.explain = Some(true);
        let mut ordinary_out = Vec::new();
        ordinary_rt
            .run_authority_search_with_writer_and_loader(&cx, &mut ordinary_out, |_| async {
                panic!("lexical mode must not load embedders")
            })
            .await
            .unwrap();
        let ordinary_page = payload(&ordinary_out);
        assert_eq!(ordinary_page["total_documents"], 11);
        assert_eq!(ordinary_page["scope"]["eligible_documents"], 3);
        let ordinary_alpha_score = ordinary_page["results"]
            .as_array()
            .unwrap()
            .iter()
            .find(|hit| hit["doc_id"] == "public/alpha.rs")
            .unwrap()["score"]
            .as_f64()
            .unwrap();

        // Now run `--visibility-scope --filter path:public` on the polluted
        // generation and compare bit-for-bit against the clean eligible-only
        // generation across lexical, fast, quality, and full modes with explain!
        for mode in ["lexical", "fast", "quality", "full"] {
            let query = if mode == "lexical" {
                "retry"
            } else {
                "semantic-query retry"
            };
            let mut clean_rt = clean.runtime(Some(mode), query, 10);
            clean_rt.cli_input.visibility_scope = true;
            clean_rt.cli_input.overrides.explain = Some(true);
            let mut clean_out = Vec::new();
            clean_rt
                .run_authority_search_with_writer_and_loader(&cx, &mut clean_out, |tier| {
                    let producer: Arc<dyn Embedder> = match tier {
                        EmbedderTierTag::Fast => clean.fast.clone(),
                        EmbedderTierTag::Quality => clean.quality.clone(),
                    };
                    ready(Ok(producer))
                })
                .await
                .unwrap();
            let clean_page = payload(&clean_out);

            let mut dirty_rt = dirty.runtime(Some(mode), query, 10);
            dirty_rt.cli_input.filter = Some("path:public".into());
            dirty_rt.cli_input.visibility_scope = true;
            dirty_rt.cli_input.overrides.explain = Some(true);
            let mut dirty_out = Vec::new();
            dirty_rt
                .run_authority_search_with_writer_and_loader(&cx, &mut dirty_out, |tier| {
                    let producer: Arc<dyn Embedder> = match tier {
                        EmbedderTierTag::Fast => dirty.fast.clone(),
                        EmbedderTierTag::Quality => dirty.quality.clone(),
                    };
                    ready(Ok(producer))
                })
                .await
                .unwrap();
            let dirty_page = payload(&dirty_out);

            assert_eq!(dirty_page["total_documents"], 3);
            assert_eq!(dirty_page["scope"]["eligible_documents"], 3);
            assert_eq!(dirty_page["scope"]["pre_scoring_visibility"], true);
            assert_eq!(dirty_page["returned_hits"], clean_page["returned_hits"]);

            let clean_hits = clean_page["results"].as_array().unwrap();
            let dirty_hits = dirty_page["results"].as_array().unwrap();
            assert_eq!(dirty_hits.len(), clean_hits.len());
            for (d, c) in dirty_hits.iter().zip(clean_hits) {
                assert_eq!(d["doc_id"], c["doc_id"]);
                assert_eq!(
                    (d["score"].as_f64().unwrap() as f32).to_bits(),
                    (c["score"].as_f64().unwrap() as f32).to_bits(),
                    "mode {mode}: score bits must match independent eligible-only generation"
                );
                assert_eq!(d["lexical_score"], c["lexical_score"]);
                assert_eq!(d["fast_score"], c["fast_score"]);
                assert_eq!(d["quality_score"], c["quality_score"]);
                assert_eq!(d["explanation"], c["explanation"]);
            }

            if mode == "lexical" {
                let isolated_alpha_score = dirty_hits
                    .iter()
                    .find(|hit| hit["doc_id"] == "public/alpha.rs")
                    .unwrap()["score"]
                    .as_f64()
                    .unwrap();
                assert_ne!(
                    (ordinary_alpha_score as f32).to_bits(),
                    (isolated_alpha_score as f32).to_bits(),
                    "pre-scoring visibility scope must eliminate hidden-corpus BM25 skew"
                );
                let explanation: frankensearch_core::HitExplanation =
                    serde_json::from_value(dirty_hits[0]["explanation"].clone()).unwrap();
                let retry_term = explanation
                    .components
                    .iter()
                    .find_map(|component| match &component.source {
                        frankensearch_core::ExplainedSource::LexicalBm25 { terms } => {
                            terms.iter().find(|t| t.term == "retry")
                        }
                        _ => None,
                    })
                    .unwrap();
                assert_eq!(retry_term.doc_freq, Some(2));
            }
        }
    });
}

#[test]
fn authority_visibility_scope_revocation_and_unavailable_policy_provider_fail_closed() {
    use frankensearch::native_ann::builder::{
        NativeVisibilityRevision, NativeVisibilityRevisionProvider,
    };

    const SECRET_PROVIDER_MSG: &str = "secret-authority-policy-backend-token";

    struct SwitchableProvider {
        state: std::sync::Mutex<Result<NativeVisibilityRevision, &'static str>>,
    }

    impl NativeVisibilityRevisionProvider for SwitchableProvider {
        fn current_revision<'a>(&'a self, _: &'a Cx) -> SearchFuture<'a, NativeVisibilityRevision> {
            let state = *self.state.lock().unwrap();
            Box::pin(async move {
                match state {
                    Ok(rev) => Ok(rev),
                    Err(secret) => Err(SearchError::InvalidConfig {
                        field: "policy.provider".to_owned(),
                        value: secret.to_owned(),
                        reason: secret.to_owned(),
                    }),
                }
            })
        }
    }

    run_test_with_cx(|cx| async move {
        let fixture = Fixture::new(&cx, Topology::Full).await;
        let rev_current = NativeVisibilityRevision::new([0x33; 32]);
        let rev_stale = NativeVisibilityRevision::new([0x44; 32]);
        let provider = Arc::new(SwitchableProvider {
            state: std::sync::Mutex::new(Ok(rev_current)),
        });

        let mut runtime = fixture.runtime(Some("lexical"), "retry", 10);
        runtime.cli_input.visibility_scope = true;
        runtime.cli_input.filter = Some("path:ordinary".into());

        // Current revision succeeds.
        let mut out = Vec::new();
        runtime
            .run_authority_visibility_search_with_writer_and_loader(
                &cx,
                &mut out,
                rev_current,
                provider.clone(),
                |_| async { panic!("lexical mode must not load embedders") },
            )
            .await
            .unwrap();
        let ok_page = payload(&out);
        assert_eq!(ok_page["returned_hits"], 1);
        assert_eq!(ok_page["results"][0]["doc_id"], "ordinary");

        // Stale revision fails closed without releasing results.
        *provider.state.lock().unwrap() = Ok(rev_stale);
        let mut stale_out = Vec::new();
        let err_stale = runtime
            .run_authority_visibility_search_with_writer_and_loader(
                &cx,
                &mut stale_out,
                rev_current,
                provider.clone(),
                |_| async { panic!("lexical mode must not load embedders") },
            )
            .await
            .unwrap_err();
        assert!(matches!(
            err_stale,
            SearchError::InvalidConfig { ref field, ref value, .. }
                if field == "native_ann.visibility.revision" && value == "stale"
        ));
        assert!(stale_out.is_empty());

        // Unavailable policy provider fails closed without leaking secret detail.
        *provider.state.lock().unwrap() = Err(SECRET_PROVIDER_MSG);
        let mut unavail_out = Vec::new();
        let err_unavail = runtime
            .run_authority_visibility_search_with_writer_and_loader(
                &cx,
                &mut unavail_out,
                rev_current,
                provider.clone(),
                |_| async { panic!("lexical mode must not load embedders") },
            )
            .await
            .unwrap_err();
        assert!(matches!(
            err_unavail,
            SearchError::InvalidConfig { ref field, ref value, .. }
                if field == "native_ann.visibility.revision" && value == "unavailable"
        ));
        assert!(!err_unavail.to_string().contains(SECRET_PROVIDER_MSG));
        assert!(unavail_out.is_empty());
    });
}
