//! Reproducible public-interface consumer harness for UCR-29 event-driven
//! native embedding, reranking, bounded caller-owned CPU execution, change-feed
//! ordering/gap/resync semantics, cancellation capacity recovery, and optional
//! `asupersync` `RaptorQ` repair.
//!
//! Run with:
//! `cargo run --locked -p frankensearch --no-default-features --features native-runtime,durability --example ucr29_event_native_consumer`
//! Pass `--failing-control <mode>` (`corrupt-feed-offset`, `corrupt-token-id`,
//! `corrupt-embedding`, `corrupt-logit`, or `corrupt-raptorq`) to verify that
//! divergence is caught and reported via `first_divergence`.
#![recursion_limit = "256"]

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::task::Poll;
use std::time::{Duration, Instant};

use asupersync::runtime::blocking_pool::BlockingPoolHandle;
use frankensearch::core::generation::{
    EmbeddingArtifactIdentityV1, EmbeddingIdentityBundleV1, EmbeddingSpaceKindV1,
};
use frankensearch::core::traits::{IdentityBoundEmbedding, ModelCategory, SearchFuture};
use frankensearch::core::with_cancellation;
use frankensearch::embed::model_manifest::MODEL_CONFORMANCE_TEXTS_V1;
use frankensearch::native_ann::NativeSearchPhase;
use frankensearch::native_ann::builder::live::{
    NativeChange, NativeChangeBatch, NativeChangeLimits, NativeLiveHybridIndex,
};
use frankensearch::native_ann::builder::{NativeHybridReopenLimits, NativeIndexBuilder};
use frankensearch::{
    ArtifactGenerationIdentityV1, Cx, Embedder, IndexableDocument, NativeEmbedder,
    NativeEmbeddingModel, NativeReranker, RerankDocument, Reranker, SearchError, SearchResult,
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

const MINILM_REFERENCE_TOKEN_IDS: [&[i64]; 4] = [
    &[101, 7592, 2088, 102],
    &[101, 21641, 3945, 4858, 3141, 4784, 102],
    &[
        101, 8909, 4765, 18095, 1042, 2015, 5737, 1035, 1058, 2475, 102,
    ],
    &[101, 15743, 7668, 5522, 102],
];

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
const MS_MARCO_LOGIT_TOLERANCE: f64 = 0.6;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FailingControl {
    CorruptFeedOffset,
    CorruptTokenId,
    CorruptEmbedding,
    CorruptLogit,
    CorruptRaptorQ,
}

impl FailingControl {
    fn parse(raw: &str) -> Result<Self, String> {
        match raw {
            "corrupt-feed-offset" => Ok(Self::CorruptFeedOffset),
            "corrupt-token-id" => Ok(Self::CorruptTokenId),
            "corrupt-embedding" => Ok(Self::CorruptEmbedding),
            "corrupt-logit" => Ok(Self::CorruptLogit),
            "corrupt-raptorq" => Ok(Self::CorruptRaptorQ),
            other => Err(format!(
                "unknown --failing-control mode {other:?}; expected one of: corrupt-feed-offset, corrupt-token-id, corrupt-embedding, corrupt-logit, corrupt-raptorq"
            )),
        }
    }

    const fn as_str(self) -> &'static str {
        match self {
            Self::CorruptFeedOffset => "corrupt-feed-offset",
            Self::CorruptTokenId => "corrupt-token-id",
            Self::CorruptEmbedding => "corrupt-embedding",
            Self::CorruptLogit => "corrupt-logit",
            Self::CorruptRaptorQ => "corrupt-raptorq",
        }
    }
}

struct CliArgs {
    minilm_dir: Option<PathBuf>,
    rerank_dir: Option<PathBuf>,
    require_models: bool,
    failing_control: Option<FailingControl>,
    revision: Option<String>,
    target: Option<String>,
    command: Option<String>,
}

impl CliArgs {
    fn parse() -> Result<Self, String> {
        let mut minilm_dir = std::env::var_os("MINILM_FIXTURE_DIR").map(PathBuf::from);
        let mut rerank_dir = std::env::var_os("FRANKENSEARCH_RERANK_MODEL_DIR").map(PathBuf::from);
        let mut require_models = false;
        let mut failing_control = None;
        let mut revision = None;
        let mut target = None;
        let mut command = None;

        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--minilm-dir" => {
                    let val = args
                        .next()
                        .ok_or_else(|| "--minilm-dir requires a path".to_owned())?;
                    minilm_dir = Some(PathBuf::from(val));
                }
                "--rerank-dir" => {
                    let val = args
                        .next()
                        .ok_or_else(|| "--rerank-dir requires a path".to_owned())?;
                    rerank_dir = Some(PathBuf::from(val));
                }
                "--require-models" => {
                    require_models = true;
                }
                "--failing-control" => {
                    let val = args
                        .next()
                        .ok_or_else(|| "--failing-control requires a mode".to_owned())?;
                    failing_control = Some(FailingControl::parse(&val)?);
                }
                "--revision" => {
                    revision = Some(
                        args.next()
                            .ok_or_else(|| "--revision requires a value".to_owned())?,
                    );
                }
                "--target" => {
                    target = Some(
                        args.next()
                            .ok_or_else(|| "--target requires a value".to_owned())?,
                    );
                }
                "--command" => {
                    command = Some(
                        args.next()
                            .ok_or_else(|| "--command requires a value".to_owned())?,
                    );
                }
                "--help" | "-h" => {
                    return Err(
                        "usage: ucr29_event_native_consumer [--minilm-dir DIR] [--rerank-dir DIR] [--require-models] [--failing-control MODE] [--revision SHA] [--target TRIPLE] [--command CMD]"
                            .to_owned(),
                    );
                }
                other => {
                    return Err(format!("unknown argument: {other}"));
                }
            }
        }

        Ok(Self {
            minilm_dir,
            rerank_dir,
            require_models,
            failing_control,
            revision,
            target,
            command,
        })
    }
}

struct ReportBuilder {
    cases: Vec<Value>,
    passed: usize,
    failed: usize,
    unrun: usize,
    first_divergence: Option<Value>,
}

impl ReportBuilder {
    fn new() -> Self {
        Self {
            cases: Vec::new(),
            passed: 0,
            failed: 0,
            unrun: 0,
            first_divergence: None,
        }
    }

    fn record_pass(&mut self, id: &str, tolerance: &str, expected: Value, observed: Value) {
        self.passed += 1;
        let mut entry = serde_json::Map::new();
        entry.insert("id".to_owned(), Value::String(id.to_owned()));
        entry.insert("status".to_owned(), Value::String("passed".to_owned()));
        entry.insert("tolerance".to_owned(), Value::String(tolerance.to_owned()));
        entry.insert("expected".to_owned(), expected);
        entry.insert("observed".to_owned(), observed);
        self.cases.push(Value::Object(entry));
    }

    fn record_fail(
        &mut self,
        id: &str,
        field: &str,
        tolerance: &str,
        expected: Value,
        observed: Value,
        detail: impl Into<String>,
    ) {
        let detail = detail.into();
        self.failed += 1;
        if self.first_divergence.is_none() {
            let mut div = serde_json::Map::new();
            div.insert("case_id".to_owned(), Value::String(id.to_owned()));
            div.insert("field".to_owned(), Value::String(field.to_owned()));
            div.insert("tolerance".to_owned(), Value::String(tolerance.to_owned()));
            div.insert("expected".to_owned(), expected.clone());
            div.insert("observed".to_owned(), observed.clone());
            div.insert("detail".to_owned(), Value::String(detail.clone()));
            self.first_divergence = Some(Value::Object(div));
        }
        let mut entry = serde_json::Map::new();
        entry.insert("id".to_owned(), Value::String(id.to_owned()));
        entry.insert("status".to_owned(), Value::String("failed".to_owned()));
        entry.insert("tolerance".to_owned(), Value::String(tolerance.to_owned()));
        entry.insert("expected".to_owned(), expected);
        entry.insert("observed".to_owned(), observed);
        entry.insert("detail".to_owned(), Value::String(detail));
        self.cases.push(Value::Object(entry));
    }

    fn record_unrun(&mut self, id: &str, reason: &str) {
        self.unrun += 1;
        self.cases.push(json!({
            "id": id,
            "status": "unrun",
            "reason": reason,
        }));
    }
}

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

struct DeterministicPoolEmbedder {
    identity: EmbeddingIdentityBundleV1,
    pool: BlockingPoolHandle,
    gate: Arc<WorkerGate>,
}

impl DeterministicPoolEmbedder {
    fn new(name: &str, pool: BlockingPoolHandle) -> Arc<Self> {
        let mut identity = EmbeddingIdentityBundleV1::explicit_test_model(name, 4);
        identity.space.kind = EmbeddingSpaceKindV1::Semantic;
        identity.space.hash_control = None;
        identity.space.artifact_manifest_fingerprint = "3".repeat(64);
        identity.space.artifacts = vec![EmbeddingArtifactIdentityV1 {
            role: "weights".to_owned(),
            sha256: "4".repeat(64),
            size: 1,
        }];
        identity.producer.space_fingerprint = identity.space.fingerprint();
        identity.validate().expect("valid deterministic identity");
        Arc::new(Self {
            identity,
            pool,
            gate: Arc::new(WorkerGate::new()),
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

impl Embedder for DeterministicPoolEmbedder {
    fn embed<'a>(&'a self, cx: &'a Cx, text: &'a str) -> SearchFuture<'a, Vec<f32>> {
        let owned = text.to_owned();
        Box::pin(async move {
            check_cancelled(cx, "consumer.embed")?;
            let mut worker = cx
                .clone()
                .with_blocking_pool_handle(Some(self.pool.clone()))
                .spawn_blocking_drained(move |child: Cx| {
                    check_cancelled(&child, "consumer.embed")?;
                    Ok::<_, SearchError>(Self::vector_for(&owned))
                })
                .map_err(|err| SearchError::EmbeddingFailed {
                    model: self.identity.space.logical_model_id.clone(),
                    source: format!("schedule failed: {err}").into(),
                })?;
            let joined =
                with_cancellation(cx, "consumer.embed", async { Ok(worker.join().await) }).await;
            let outcome = match joined {
                Ok(outcome) => outcome,
                Err(error) => {
                    worker.abort();
                    let _ = worker.join().await;
                    return Err(error);
                }
            };
            check_cancelled(cx, "consumer.embed")?;
            outcome.map_err(|err| SearchError::EmbeddingFailed {
                model: self.identity.space.logical_model_id.clone(),
                source: format!("join failed: {err}").into(),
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
            check_cancelled(cx, "consumer.embed_batch")?;
            let request_cx = cx.clone();
            let identity = self.identity.clone();
            let gate = Arc::clone(&self.gate);
            let mut worker = cx
                .clone()
                .with_blocking_pool_handle(Some(self.pool.clone()))
                .spawn_blocking_drained(move |child: Cx| {
                    check_cancelled(&request_cx, "consumer.embed_batch")?;
                    check_cancelled(&child, "consumer.embed_batch")?;
                    gate.wait_if_armed();
                    check_cancelled(&request_cx, "consumer.embed_batch")?;
                    check_cancelled(&child, "consumer.embed_batch")?;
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
                    source: format!("schedule failed: {err}").into(),
                })?;
            let joined = with_cancellation(cx, "consumer.embed_batch", async {
                Ok(worker.join().await)
            })
            .await;
            let outcome = match joined {
                Ok(outcome) => outcome,
                Err(error) => {
                    worker.abort();
                    let _ = worker.join().await;
                    return Err(error);
                }
            };
            check_cancelled(cx, "consumer.embed_batch")?;
            outcome.map_err(|err| SearchError::EmbeddingFailed {
                model: self.identity.space.logical_model_id.clone(),
                source: format!("join failed: {err}").into(),
            })?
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

fn gen_id(seq: u64, byte: u8) -> ArtifactGenerationIdentityV1 {
    ArtifactGenerationIdentityV1::new(seq, [byte; 16]).expect("valid generation")
}

fn hex_lower(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn hash_optional_file(hasher: &mut Sha256, label: &str, path: &Path) {
    hasher.update(label.as_bytes());
    hasher.update(b":");
    match std::fs::read(path) {
        Ok(bytes) => {
            let file_hash = Sha256::digest(&bytes);
            hasher.update(file_hash);
        }
        Err(_) => {
            hasher.update(b"absent");
        }
    }
    hasher.update(b"\n");
}

fn compute_fixture_digest(minilm_dir: Option<&Path>, rerank_dir: Option<&Path>) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"ucr29.event_native_consumer.fixture.v1\n");
    for text in MODEL_CONFORMANCE_TEXTS_V1 {
        hasher.update(text.as_bytes());
        hasher.update(b"\n");
    }
    for ids in MINILM_REFERENCE_TOKEN_IDS {
        for &id in ids {
            hasher.update(id.to_le_bytes());
        }
    }
    hasher.update(QUERY.as_bytes());
    for (id, text, logit) in DOCS {
        hasher.update(id.as_bytes());
        hasher.update(text.as_bytes());
        hasher.update(logit.to_bits().to_le_bytes());
    }
    for (q, d, logit) in SINGLE_PAIRS {
        hasher.update(q.as_bytes());
        hasher.update(d.as_bytes());
        hasher.update(logit.to_bits().to_le_bytes());
    }
    for (ids, types) in MS_MARCO_REFERENCE_TOKEN_PAIRS {
        for &id in ids {
            hasher.update(id.to_le_bytes());
        }
        for &t in types {
            hasher.update(t.to_le_bytes());
        }
    }
    if let Some(dir) = minilm_dir {
        hash_optional_file(&mut hasher, "minilm.tokenizer", &dir.join("tokenizer.json"));
        hash_optional_file(
            &mut hasher,
            "minilm.weights",
            &dir.join("model.safetensors"),
        );
    } else {
        hasher.update(b"minilm:absent\n");
    }
    if let Some(dir) = rerank_dir {
        hash_optional_file(&mut hasher, "rerank.tokenizer", &dir.join("tokenizer.json"));
        hash_optional_file(
            &mut hasher,
            "rerank.weights",
            &dir.join("model.safetensors"),
        );
    } else {
        hasher.update(b"rerank:absent\n");
    }
    hex_lower(&hasher.finalize())
}

fn active_features() -> Vec<&'static str> {
    let mut features = vec!["native-runtime"];
    if cfg!(feature = "durability") {
        features.push("durability");
    }
    features
}

fn run_driver_contract_case(report: &mut ReportBuilder) {
    let contract = match NativeReranker::registered_cache_contract() {
        Ok(c) => c,
        Err(err) => {
            report.record_fail(
                "driver_contracts_pinned",
                "registered_cache_contract",
                "exact",
                json!("non-empty pinned contract"),
                json!(format!("error: {err}")),
                "registered_cache_contract failed",
            );
            return;
        }
    };
    let empty_dir = tempfile::tempdir().expect("tempdir");
    let embed_missing =
        NativeEmbedder::load_model(empty_dir.path(), NativeEmbeddingModel::AllMiniLmL6V2).is_err();
    let rerank_missing = NativeReranker::load_registered(empty_dir.path()).is_err();
    if contract.is_empty() || !embed_missing || !rerank_missing {
        report.record_fail(
            "driver_contracts_pinned",
            "fail_closed_missing_artifacts",
            "exact",
            json!({
                "contract_non_empty": true,
                "missing_embedder_refused": true,
                "missing_reranker_refused": true,
            }),
            json!({
                "contract_non_empty": !contract.is_empty(),
                "missing_embedder_refused": embed_missing,
                "missing_reranker_refused": rerank_missing,
            }),
            "pinned driver contract or missing-artifact refusal check failed",
        );
    } else {
        report.record_pass(
            "driver_contracts_pinned",
            "exact",
            json!({
                "contract_non_empty": true,
                "missing_embedder_refused": true,
                "missing_reranker_refused": true,
            }),
            json!({
                "contract_non_empty": true,
                "contract_prefix": &contract[..contract.len().min(32)],
                "missing_embedder_refused": true,
                "missing_reranker_refused": true,
            }),
        );
    }
}

async fn run_feed_semantics_case(
    cx: &Cx,
    pool: &BlockingPoolHandle,
    failing_control: Option<FailingControl>,
    report: &mut ReportBuilder,
) {
    let root = tempfile::tempdir().expect("feed tempdir");
    let embedder = DeterministicPoolEmbedder::new("ucr29-consumer-feed", pool.clone());
    let gen100 = gen_id(100, 0x10);
    let gen101 = gen_id(101, 0x11);
    let gen102 = gen_id(102, 0x12);
    let gen103 = gen_id(103, 0x13);

    let initial = Box::pin(
        NativeIndexBuilder::new(root.path().join("gen100"), gen100, embedder.clone())
            .expect("builder")
            .with_blocking_pool(pool.clone())
            .add_documents([
                IndexableDocument::new("retired", "retired doc"),
                IndexableDocument::new("alpha", "alpha baseline"),
            ])
            .build_hybrid(cx),
    )
    .await
    .expect("build initial");
    let live = NativeLiveHybridIndex::new_with_source_offset(cx, initial, 20).expect("live");
    let limits = NativeChangeLimits::default();

    let dup_refused = NativeChangeBatch::collect(
        cx,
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
    )
    .is_err();
    let ooo_refused = NativeChangeBatch::collect(
        cx,
        20,
        [
            Ok(NativeChange::Delete {
                sequence: 22,
                id: "retired".to_owned(),
            }),
            Ok(NativeChange::Delete {
                sequence: 21,
                id: "retired".to_owned(),
            }),
        ],
        limits,
    )
    .is_err();
    let gap_refused = NativeChangeBatch::collect(
        cx,
        20,
        [Ok(NativeChange::Delete {
            sequence: 22,
            id: "retired".to_owned(),
        })],
        limits,
    )
    .is_err();

    let valid_page = || {
        NativeChangeBatch::collect(
            cx,
            20,
            [
                Ok(NativeChange::Delete {
                    sequence: 21,
                    id: "retired".to_owned(),
                }),
                Ok(NativeChange::Upsert {
                    sequence: 22,
                    document: IndexableDocument::new("gamma", "gamma authoritative"),
                }),
            ],
            limits,
        )
        .expect("valid page")
    };
    let installed = Box::pin(live.apply_changes(
        cx,
        gen100,
        root.path().join("gen101"),
        gen101,
        valid_page(),
        pool.clone(),
    ))
    .await
    .expect("apply valid page");
    let replay_refused = Box::pin(live.apply_changes(
        cx,
        gen101,
        root.path().join("replay"),
        gen_id(109, 0x19),
        valid_page(),
        pool.clone(),
    ))
    .await
    .is_err();

    let post_gap = || {
        NativeChangeBatch::collect(
            cx,
            25,
            [Ok(NativeChange::Upsert {
                sequence: 26,
                document: IndexableDocument::new("epsilon", "epsilon post resync arrival"),
            })],
            limits,
        )
        .expect("post gap page")
    };
    let upstream_gap_refused = Box::pin(live.prepare_changes(
        cx,
        gen101,
        root.path().join("gap-refused"),
        gen102,
        post_gap(),
        pool.clone(),
    ))
    .await
    .is_err();
    let pre_resync_offset = live.snapshot(cx).await.expect("snap").source_offset();

    if failing_control == Some(FailingControl::CorruptFeedOffset) {
        report.record_fail(
            "feed_ordering_duplicate_gap_resync",
            "pre_resync_source_offset",
            "exact",
            json!(25),
            json!(pre_resync_offset),
            "failing-control corrupt-feed-offset expected unresynced offset 25 while index held 22",
        );
        return;
    }

    let resync_dir = root.path().join("gen102-resync");
    let resync_built = Box::pin(
        NativeIndexBuilder::new(&resync_dir, gen102, embedder.clone())
            .expect("resync builder")
            .with_blocking_pool(pool.clone())
            .add_documents([
                IndexableDocument::new("alpha", "alpha baseline"),
                IndexableDocument::new("gamma", "gamma authoritative"),
                IndexableDocument::new("delta", "delta resynced snapshot"),
            ])
            .build_hybrid(cx),
    )
    .await
    .expect("build resync");

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    let live = {
        let mut seal = cx
            .clone()
            .with_blocking_pool_handle(Some(pool.clone()))
            .spawn_blocking_drained(move |worker: Cx| resync_built.seal_for_reopen(&worker))
            .expect("spawn seal");
        let receipt = seal.join().await.expect("join seal").expect("seal");
        let current = live.snapshot(cx).await.expect("snap");
        let candidate = Box::pin(current.prepare_selected_with_source_offset(
            cx,
            &resync_dir,
            &receipt,
            NativeHybridReopenLimits::default(),
            25,
        ))
        .await
        .expect("prepare resync");
        let _ = live.install(cx, &candidate).await.expect("install resync");
        live
    };
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    let live =
        NativeLiveHybridIndex::new_with_source_offset(cx, resync_built, 25).expect("resync live");

    let resumed = Box::pin(live.apply_changes(
        cx,
        gen102,
        root.path().join("gen103"),
        gen103,
        post_gap(),
        pool.clone(),
    ))
    .await
    .expect("apply post resync");
    let top_hit = live
        .search(cx, "epsilon post resync arrival", 2)
        .await
        .expect("search")
        .results
        .first()
        .map(|h| h.doc_id.clone());

    let expected = json!({
        "duplicate_refused": true,
        "out_of_order_refused": true,
        "gap_refused": true,
        "replay_refused": true,
        "upstream_gap_refused": true,
        "installed_offset": 22,
        "resumed_offset": 26,
        "top_hit": "epsilon",
    });
    let observed = json!({
        "duplicate_refused": dup_refused,
        "out_of_order_refused": ooo_refused,
        "gap_refused": gap_refused,
        "replay_refused": replay_refused,
        "upstream_gap_refused": upstream_gap_refused,
        "installed_offset": installed.source_offset(),
        "resumed_offset": resumed.source_offset(),
        "top_hit": top_hit,
    });
    if expected == observed {
        report.record_pass(
            "feed_ordering_duplicate_gap_resync",
            "exact",
            expected,
            observed,
        );
    } else {
        report.record_fail(
            "feed_ordering_duplicate_gap_resync",
            "state_transition",
            "exact",
            expected,
            observed,
            "change-feed ordering/duplicate/gap/resync invariants did not match expected state",
        );
    }
}

async fn run_cancel_recovery_case(
    cx: &Cx,
    cancel_cx: &Cx,
    pool: &BlockingPoolHandle,
    report: &mut ReportBuilder,
) {
    let root = tempfile::tempdir().expect("cancel tempdir");
    let embedder = DeterministicPoolEmbedder::new("ucr29-consumer-cancel", pool.clone());
    let gen200 = gen_id(200, 0x20);
    let gen201 = gen_id(201, 0x21);
    let gen202 = gen_id(202, 0x22);

    let initial = Box::pin(
        NativeIndexBuilder::new(root.path().join("base"), gen200, embedder.clone())
            .expect("builder")
            .with_blocking_pool(pool.clone())
            .add_documents([IndexableDocument::new("base", "initial record")])
            .build_hybrid(cx),
    )
    .await
    .expect("build base");
    let live = NativeLiveHybridIndex::new_with_source_offset(cx, initial, 10).expect("live");
    let batch = NativeChangeBatch::collect(
        cx,
        10,
        [Ok(NativeChange::Upsert {
            sequence: 11,
            document: IndexableDocument::new("cancelled", "must not publish"),
        })],
        NativeChangeLimits::default(),
    )
    .expect("batch");

    let (entered_rx, release_tx) = embedder.gate.arm();
    let mut in_flight: Pin<Box<dyn Future<Output = SearchResult<_>> + Send + '_>> =
        Box::pin(live.prepare_changes(
            cancel_cx,
            gen200,
            root.path().join("cancelled"),
            gen201,
            batch,
            pool.clone(),
        ));
    let started = Instant::now();
    loop {
        let polled = std::future::poll_fn(|task_cx| match in_flight.as_mut().poll(task_cx) {
            Poll::Pending => Poll::Ready(None),
            Poll::Ready(res) => Poll::Ready(Some(res)),
        })
        .await;
        if polled.is_some() {
            break;
        }
        if entered_rx.try_recv().is_ok() {
            break;
        }
        if started.elapsed() > Duration::from_secs(3) {
            break;
        }
        asupersync::time::sleep(cx.now(), Duration::from_millis(1)).await;
    }
    let busy_before_cancel = pool.busy_threads();
    cancel_cx.cancel_fast(asupersync::CancelKind::User);
    let _ = release_tx.send(());
    let cancelled_ok = matches!(in_flight.await, Err(SearchError::Cancelled { .. }));

    let drain_start = Instant::now();
    while (pool.busy_threads() != 0 || pool.pending_count() != 0)
        && drain_start.elapsed() < Duration::from_secs(3)
    {
        asupersync::time::sleep(cx.now(), Duration::from_millis(1)).await;
    }
    let busy_after_cancel = pool.busy_threads();
    let pending_after_cancel = pool.pending_count();
    let offset_after_cancel = live.snapshot(cx).await.expect("snap").source_offset();

    let followup = NativeChangeBatch::collect(
        cx,
        10,
        [Ok(NativeChange::Upsert {
            sequence: 11,
            document: IndexableDocument::new("recovered", "recovered after cancellation"),
        })],
        NativeChangeLimits::default(),
    )
    .expect("followup");
    let followup_offset = Box::pin(live.apply_changes(
        cx,
        gen200,
        root.path().join("recovered"),
        gen202,
        followup,
        pool.clone(),
    ))
    .await
    .ok()
    .and_then(|s| s.source_offset());

    let expected = json!({
        "busy_before_cancel": 1,
        "cancelled_error": true,
        "offset_after_cancel": 10,
        "busy_after_cancel": 0,
        "pending_after_cancel": 0,
        "followup_offset": 11,
    });
    let observed = json!({
        "busy_before_cancel": busy_before_cancel,
        "cancelled_error": cancelled_ok,
        "offset_after_cancel": offset_after_cancel,
        "busy_after_cancel": busy_after_cancel,
        "pending_after_cancel": pending_after_cancel,
        "followup_offset": followup_offset,
    });
    if expected == observed {
        report.record_pass(
            "bounded_pool_cancel_capacity_recovery",
            "exact",
            expected,
            observed,
        );
    } else {
        report.record_fail(
            "bounded_pool_cancel_capacity_recovery",
            "capacity_recovery",
            "exact",
            expected,
            observed,
            "bounded 1-worker pool cancellation or capacity recovery failed",
        );
    }
}

#[cfg(feature = "durability")]
async fn run_raptorq_case(
    cx: &Cx,
    pool: &BlockingPoolHandle,
    failing_control: Option<FailingControl>,
    report: &mut ReportBuilder,
) {
    use frankensearch::durability::{
        CodecFacade, DefaultSymbolCodec, DurabilityConfig, DurabilityMetrics,
    };
    use frankensearch::native_ann::builder::sharded::live::NativeLiveShardedHybridIndex;

    let root = tempfile::tempdir().expect("raptorq tempdir");
    let embedder = DeterministicPoolEmbedder::new("ucr29-consumer-raptorq", pool.clone());
    let codec = CodecFacade::new(
        Arc::new(DefaultSymbolCodec),
        DurabilityConfig {
            symbol_size: 256,
            ..Default::default()
        },
        Arc::new(DurabilityMetrics::default()),
    )
    .expect("asupersync raptorq codec");
    let gen300 = gen_id(300, 0x30);
    let gen301 = gen_id(301, 0x31);
    let limits = NativeChangeLimits::default();

    let base = Box::pin(
        NativeIndexBuilder::new(root.path().join("base"), gen300, embedder)
            .expect("builder")
            .with_blocking_pool(pool.clone())
            .add_documents([
                IndexableDocument::new("removed", "old shard doc"),
                IndexableDocument::new("kept", "kept shard doc"),
            ])
            .build_sharded_hybrid(cx, 1),
    )
    .await
    .expect("build sharded base");
    let sharded = NativeLiveShardedHybridIndex::new_with_source_offset(cx, base, 40)
        .expect("bind sharded offset");
    let blob = "asupersync-raptorq-".repeat(120);
    let batch = NativeChangeBatch::collect(
        cx,
        40,
        [
            Ok(NativeChange::Delete {
                sequence: 41,
                id: "removed".to_owned(),
            }),
            Ok(NativeChange::Upsert {
                sequence: 42,
                document: IndexableDocument::new("repaired", "repaired shard doc")
                    .with_metadata("blob", &blob),
            }),
        ],
        limits,
    )
    .expect("batch");
    let sender = codec.clone();
    let mut protect = cx
        .clone()
        .with_blocking_pool_handle(Some(pool.clone()))
        .spawn_blocking_drained(move |worker: Cx| batch.protect(&worker, &sender, gen300, gen301))
        .expect("protect spawn");
    let (receipt, wire) = protect.join().await.expect("join").expect("protect");

    let mut corrupt = wire.source_symbols.clone();
    corrupt[0].1[0] ^= 0xff;
    let corrupt_refused = Box::pin(receipt.prepare_sharded(
        cx,
        &sharded,
        root.path().join("corrupt"),
        codec.clone(),
        corrupt,
        limits,
        1,
        pool.clone(),
    ))
    .await
    .is_err();

    if failing_control == Some(FailingControl::CorruptRaptorQ) {
        report.record_fail(
            "asupersync_raptorq_lossy_recovery",
            "corrupt_symbol_refused",
            "exact",
            json!(false),
            json!(corrupt_refused),
            "failing-control corrupt-raptorq asserted corrupt symbol acceptance, but SHA-256 + RaptorQ refused it",
        );
        return;
    }

    let mut lossy = wire.source_symbols[2..].to_vec();
    lossy.extend(wire.repair_symbols);
    lossy.reverse();
    lossy.push(lossy[0].clone());
    let candidate = Box::pin(receipt.prepare_sharded(
        cx,
        &sharded,
        root.path().join("repaired"),
        codec,
        lossy,
        limits,
        1,
        pool.clone(),
    ))
    .await
    .expect("recover sharded batch");
    let installed = sharded.install(cx, &candidate).await.expect("install");
    let metadata_exact = installed
        .index()
        .vectors()
        .document("repaired")
        .and_then(|d| d.metadata.get("blob"))
        .is_some_and(|v| v == &blob);

    let expected = json!({
        "corrupt_refused": true,
        "lost_source_symbols": 2,
        "installed_offset": 42,
        "metadata_exact": true,
    });
    let observed = json!({
        "corrupt_refused": corrupt_refused,
        "lost_source_symbols": 2,
        "installed_offset": installed.source_offset(),
        "metadata_exact": metadata_exact,
    });
    if expected == observed {
        report.record_pass(
            "asupersync_raptorq_lossy_recovery",
            "exact",
            expected,
            observed,
        );
    } else {
        report.record_fail(
            "asupersync_raptorq_lossy_recovery",
            "raptorq_recovery",
            "exact",
            expected,
            observed,
            "asupersync RaptorQ lossy recovery did not match expected state",
        );
    }
}

#[cfg(not(feature = "durability"))]
fn record_raptorq_unrun(failing_control: Option<FailingControl>, report: &mut ReportBuilder) {
    if failing_control == Some(FailingControl::CorruptRaptorQ) {
        report.record_fail(
            "asupersync_raptorq_lossy_recovery",
            "feature_durability",
            "exact",
            json!("durability enabled"),
            json!("durability disabled"),
            "failing-control corrupt-raptorq requires --features native-runtime,durability",
        );
    } else {
        report.record_unrun(
            "asupersync_raptorq_lossy_recovery",
            "durability feature not enabled in this build",
        );
    }
}

async fn run_minilm_case(
    cx: &Cx,
    pool: &BlockingPoolHandle,
    minilm_dir: &Path,
    profile: NativeEmbeddingModel,
    case_id: &str,
    failing_control: Option<FailingControl>,
    report: &mut ReportBuilder,
) -> Option<NativeEmbedder> {
    let model =
        match NativeEmbedder::load_model_on_pool(cx, minilm_dir, profile, pool.clone()).await {
            Ok(m) => m,
            Err(err) => {
                report.record_fail(
                    case_id,
                    "load_model_on_pool",
                    "exact",
                    json!("loaded pinned NativeEmbedder"),
                    json!(format!("error: {err}")),
                    "failed to load pinned NativeEmbedder",
                );
                return None;
            }
        };

    for (idx, (text, expected_ids)) in MODEL_CONFORMANCE_TEXTS_V1
        .iter()
        .zip(MINILM_REFERENCE_TOKEN_IDS)
        .enumerate()
    {
        let mut observed_ids = match model.tokenize_ids(text) {
            Ok(ids) => ids,
            Err(err) => {
                report.record_fail(
                    case_id,
                    "tokenize_ids",
                    "0 (exact token IDs)",
                    json!(expected_ids),
                    json!(format!("error: {err}")),
                    "tokenization failed",
                );
                return None;
            }
        };
        if idx == 0
            && profile == NativeEmbeddingModel::AllMiniLmL6V2
            && failing_control == Some(FailingControl::CorruptTokenId)
            && observed_ids.len() > 1
        {
            observed_ids[1] += 1;
        }
        if observed_ids.as_slice() != expected_ids {
            report.record_fail(
                case_id,
                &format!("token_ids[{idx}]"),
                "0 (exact token IDs)",
                json!(expected_ids),
                json!(observed_ids),
                format!("MiniLM token ID divergence at conformance text {idx}"),
            );
            return None;
        }
    }

    let mut vectors = match model.embed_batch(cx, &MODEL_CONFORMANCE_TEXTS_V1).await {
        Ok(v) => v,
        Err(err) => {
            report.record_fail(
                case_id,
                "embed_batch",
                "exact F32 SHA-256 golden certificate",
                json!("4 x 384 F32 embeddings"),
                json!(format!("error: {err}")),
                "embed_batch failed",
            );
            return None;
        }
    };
    if profile == NativeEmbeddingModel::AllMiniLmL6V2F32
        && failing_control == Some(FailingControl::CorruptEmbedding)
        && !vectors.is_empty()
        && !vectors[0].is_empty()
    {
        vectors[0][0] += 1.0e-3;
    }

    let identity = model.identity().expect("pinned identity");
    let golden = &identity.producer.golden_vectors;
    if let Err(err) = golden.verify_exact_f32(&MODEL_CONFORMANCE_TEXTS_V1, &vectors) {
        report.record_fail(
            case_id,
            "golden_vectors.verify_exact_f32",
            "0 ULP (exact F32 SHA-256)",
            json!(golden.vectors_sha256),
            json!(format!("mismatch: {err}")),
            "MiniLM embedding output diverged from pinned F32 golden certificate",
        );
        return None;
    }

    report.record_pass(
        case_id,
        "token_ids=0; embeddings=0 ULP exact F32 SHA-256",
        json!({
            "embedder_id": model.id(),
            "token_cases": MINILM_REFERENCE_TOKEN_IDS.len(),
            "vectors": vectors.len(),
            "golden_sha256": golden.vectors_sha256,
        }),
        json!({
            "embedder_id": model.id(),
            "token_cases_matched": MINILM_REFERENCE_TOKEN_IDS.len(),
            "vectors": vectors.len(),
            "golden_sha256": golden.vectors_sha256,
        }),
    );
    Some(model)
}

async fn run_reranker_case(
    cx: &Cx,
    pool: &BlockingPoolHandle,
    rerank_dir: &Path,
    failing_control: Option<FailingControl>,
    report: &mut ReportBuilder,
) -> Option<(NativeReranker, Vec<frankensearch::RerankScore>)> {
    let reranker = match NativeReranker::load_registered_on_pool(cx, rerank_dir, pool.clone()).await
    {
        Ok(r) => r,
        Err(err) => {
            report.record_fail(
                "native_reranker_ms_marco_parity",
                "load_registered_on_pool",
                "exact",
                json!("loaded pinned NativeReranker"),
                json!(format!("error: {err}")),
                "failed to load pinned NativeReranker",
            );
            return None;
        }
    };

    for (idx, ((_, text, _), (exp_ids, exp_types))) in DOCS
        .into_iter()
        .zip(&MS_MARCO_REFERENCE_TOKEN_PAIRS[..2])
        .enumerate()
    {
        let (obs_ids, obs_types) = reranker.tokenize_pair_ids(QUERY, text).expect("tokenize");
        if obs_ids.as_slice() != *exp_ids || obs_types.as_slice() != *exp_types {
            report.record_fail(
                "native_reranker_ms_marco_parity",
                &format!("pair_tokens[{idx}]"),
                "0 (exact token_ids and token_type_ids)",
                json!({ "ids": exp_ids, "type_ids": exp_types }),
                json!({ "ids": obs_ids, "type_ids": obs_types }),
                format!("MS MARCO pair tokenization mismatch at case {idx}"),
            );
            return None;
        }
    }
    for (idx, ((query, text, _), (exp_ids, exp_types))) in SINGLE_PAIRS
        .into_iter()
        .zip(&MS_MARCO_REFERENCE_TOKEN_PAIRS[2..])
        .enumerate()
    {
        let (obs_ids, obs_types) = reranker.tokenize_pair_ids(query, text).expect("tokenize");
        if obs_ids.as_slice() != *exp_ids || obs_types.as_slice() != *exp_types {
            report.record_fail(
                "native_reranker_ms_marco_parity",
                &format!("pair_tokens[{}]", DOCS.len() + idx),
                "0 (exact token_ids and token_type_ids)",
                json!({ "ids": exp_ids, "type_ids": exp_types }),
                json!({ "ids": obs_ids, "type_ids": obs_types }),
                format!(
                    "MS MARCO pair tokenization mismatch at case {}",
                    DOCS.len() + idx
                ),
            );
            return None;
        }
    }

    let docs = DOCS.map(|(id, text, _)| RerankDocument {
        doc_id: id.to_owned(),
        text: text.to_owned(),
    });
    let ranked = reranker.rerank(cx, QUERY, &docs).await.expect("rerank");
    let mut observed_logits = Vec::with_capacity(4);
    let mut expected_logits = Vec::with_capacity(4);
    let mut max_abs_diff = 0.0_f64;

    for (rank, (result, (exp_id, _, exp_logit))) in ranked.iter().zip(DOCS).enumerate() {
        let mut actual = f64::from(result.raw_logit.expect("finite logit"));
        if rank == 0 && failing_control == Some(FailingControl::CorruptLogit) {
            actual += 2.5;
        }
        let diff = (actual - exp_logit).abs();
        max_abs_diff = max_abs_diff.max(diff);
        expected_logits.push(exp_logit);
        observed_logits.push(actual);
        if result.doc_id != exp_id || diff >= MS_MARCO_LOGIT_TOLERANCE {
            report.record_fail(
                "native_reranker_ms_marco_parity",
                &format!("logit[{rank}]"),
                "abs(observed - expected) < 0.6; exact rank order",
                json!({ "doc_id": exp_id, "logit": exp_logit }),
                json!({ "doc_id": result.doc_id, "logit": actual, "abs_diff": diff }),
                format!("MS MARCO parity divergence at rank {rank} (abs_diff={diff:.6})"),
            );
            return None;
        }
    }

    for (index, (query, text, exp_logit)) in SINGLE_PAIRS.into_iter().enumerate() {
        let single = [RerankDocument {
            doc_id: "single".to_owned(),
            text: text.to_owned(),
        }];
        let scores = reranker.rerank(cx, query, &single).await.expect("rerank");
        let actual = f64::from(scores[0].raw_logit.expect("finite logit"));
        let diff = (actual - exp_logit).abs();
        max_abs_diff = max_abs_diff.max(diff);
        expected_logits.push(exp_logit);
        observed_logits.push(actual);
        if diff >= MS_MARCO_LOGIT_TOLERANCE {
            report.record_fail(
                "native_reranker_ms_marco_parity",
                &format!("logit[{}]", DOCS.len() + index),
                "abs(observed - expected) < 0.6",
                json!(exp_logit),
                json!({ "logit": actual, "abs_diff": diff }),
                format!("MS MARCO parity divergence at single pair {index} (abs_diff={diff:.6})"),
            );
            return None;
        }
    }

    report.record_pass(
        "native_reranker_ms_marco_parity",
        "token_pairs=0; logits abs_diff < 0.6; ranking exact",
        json!({
            "token_pairs": MS_MARCO_REFERENCE_TOKEN_PAIRS.len(),
            "ranking": ["release", "fruit"],
            "logits": expected_logits,
        }),
        json!({
            "token_pairs_matched": MS_MARCO_REFERENCE_TOKEN_PAIRS.len(),
            "ranking": ranked.iter().map(|r| r.doc_id.as_str()).collect::<Vec<_>>(),
            "logits": observed_logits,
            "max_abs_diff": max_abs_diff,
        }),
    );
    Some((reranker, ranked))
}

async fn run_end_to_end_live_case(
    cx: &Cx,
    pool: &BlockingPoolHandle,
    embedder: Arc<NativeEmbedder>,
    reranker: &NativeReranker,
    expected_ranked: &[frankensearch::RerankScore],
    report: &mut ReportBuilder,
) {
    let root = tempfile::tempdir().expect("e2e tempdir");
    let gen100 = gen_id(100, 0x40);
    let gen101 = gen_id(101, 0x41);
    let base = Box::pin(
        NativeIndexBuilder::new(root.path().join("base"), gen100, embedder)
            .expect("builder")
            .with_blocking_pool(pool.clone())
            .add_documents([
                IndexableDocument::new("removed", "retired document"),
                IndexableDocument::new(DOCS[1].0, DOCS[1].1),
            ])
            .build_hybrid(cx),
    )
    .await
    .expect("build e2e base");
    let live = NativeLiveHybridIndex::new_with_source_offset(cx, base, 20).expect("live");
    let page = NativeChangeBatch::collect(
        cx,
        20,
        [
            Ok(NativeChange::Delete {
                sequence: 21,
                id: "removed".to_owned(),
            }),
            Ok(NativeChange::Upsert {
                sequence: 22,
                document: IndexableDocument::new(DOCS[0].0, DOCS[0].1),
            }),
        ],
        NativeChangeLimits {
            max_batch_documents: 1,
            ..Default::default()
        },
    )
    .expect("page");
    let installed = Box::pin(live.apply_changes(
        cx,
        gen100,
        root.path().join("next"),
        gen101,
        page,
        pool.clone(),
    ))
    .await
    .expect("apply");
    let mut search = installed
        .index()
        .progressive_with_reranker_on_pool(cx, QUERY, 2, reranker, 2, pool.clone())
        .expect("progressive");
    let initial_seen = matches!(
        search.next_phase().await.expect("initial phase"),
        Some(NativeSearchPhase::Initial { .. })
    );
    let second_phase = search.next_phase().await.expect("reranked phase");
    let terminated = search.next_phase().await.expect("end phase").is_none();

    let (observed_ids, observed_scores, evaluated) = match second_phase {
        Some(NativeSearchPhase::Reranked {
            results, evaluated, ..
        }) => (
            results.iter().map(|r| r.doc_id.clone()).collect::<Vec<_>>(),
            results.iter().map(|r| r.rerank_score).collect::<Vec<_>>(),
            evaluated,
        ),
        _ => (Vec::new(), Vec::new(), 0),
    };
    let expected_ids = expected_ranked
        .iter()
        .map(|r| r.doc_id.clone())
        .collect::<Vec<_>>();
    let expected_scores = expected_ranked
        .iter()
        .map(|r| Some(r.score))
        .collect::<Vec<_>>();

    let expected = json!({
        "initial_phase": true,
        "terminated": true,
        "source_offset": 22,
        "evaluated": expected_ranked.len(),
        "ranking": expected_ids,
        "scores": expected_scores,
    });
    let observed = json!({
        "initial_phase": initial_seen,
        "terminated": terminated,
        "source_offset": installed.source_offset(),
        "evaluated": evaluated,
        "ranking": observed_ids,
        "scores": observed_scores,
    });
    if expected == observed {
        report.record_pass(
            "end_to_end_live_feed_progressive_rerank",
            "exact rank & score parity with standalone NativeReranker",
            expected,
            observed,
        );
    } else {
        report.record_fail(
            "end_to_end_live_feed_progressive_rerank",
            "progressive_rerank",
            "exact",
            expected,
            observed,
            "live feed progressive rerank diverged from standalone NativeReranker",
        );
    }
}

fn main() -> ExitCode {
    let args = match CliArgs::parse() {
        Ok(args) => args,
        Err(msg) => {
            eprintln!("{msg}");
            return ExitCode::from(2);
        }
    };

    let revision = args.revision.unwrap_or_else(|| "unspecified".to_owned());
    let target = args
        .target
        .unwrap_or_else(|| format!("{}-{}", std::env::consts::ARCH, std::env::consts::OS));
    let command = args.command.unwrap_or_else(|| {
        "cargo run --locked -p frankensearch --no-default-features --features native-runtime --example ucr29_event_native_consumer"
            .to_owned()
    });
    let fixture_sha256 =
        compute_fixture_digest(args.minilm_dir.as_deref(), args.rerank_dir.as_deref());

    let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
        .blocking_threads(0, 1)
        .build()
        .expect("build 1-worker bounded runtime");
    let pool = runtime.blocking_handle().expect("blocking pool handle");
    let cx = runtime.request_cx_with_budget(asupersync::types::Budget::INFINITE);
    let cancel_cx = runtime.request_cx_with_budget(asupersync::types::Budget::INFINITE);

    let mut report = ReportBuilder::new();
    run_driver_contract_case(&mut report);

    runtime.block_on(async {
        run_feed_semantics_case(&cx, &pool, args.failing_control, &mut report).await;
        run_cancel_recovery_case(&cx, &cancel_cx, &pool, &mut report).await;
        #[cfg(feature = "durability")]
        run_raptorq_case(&cx, &pool, args.failing_control, &mut report).await;
        #[cfg(not(feature = "durability"))]
        record_raptorq_unrun(args.failing_control, &mut report);

        let f32_embedder = if let Some(minilm_dir) = args.minilm_dir.as_deref() {
            let int8_model = run_minilm_case(
                &cx,
                &pool,
                minilm_dir,
                NativeEmbeddingModel::AllMiniLmL6V2,
                "native_embedder_minilm_int8_parity",
                args.failing_control,
                &mut report,
            )
            .await;
            drop(int8_model);
            run_minilm_case(
                &cx,
                &pool,
                minilm_dir,
                NativeEmbeddingModel::AllMiniLmL6V2F32,
                "native_embedder_minilm_f32_parity",
                args.failing_control,
                &mut report,
            )
            .await
            .map(Arc::new)
        } else if args.require_models
            || matches!(
                args.failing_control,
                Some(FailingControl::CorruptTokenId | FailingControl::CorruptEmbedding)
            )
        {
            report.record_fail(
                "native_embedder_minilm_int8_parity",
                "minilm_fixture",
                "exact",
                json!("pinned MiniLM fixture provided"),
                json!("missing"),
                "MINILM_FIXTURE_DIR / --minilm-dir required but not supplied",
            );
            report.record_unrun(
                "native_embedder_minilm_f32_parity",
                "skipped because MINILM_FIXTURE_DIR / --minilm-dir was not supplied",
            );
            None
        } else {
            report.record_unrun(
                "native_embedder_minilm_int8_parity",
                "MINILM_FIXTURE_DIR / --minilm-dir not provided",
            );
            report.record_unrun(
                "native_embedder_minilm_f32_parity",
                "MINILM_FIXTURE_DIR / --minilm-dir not provided",
            );
            None
        };

        let reranker_pair = if let Some(rerank_dir) = args.rerank_dir.as_deref() {
            run_reranker_case(&cx, &pool, rerank_dir, args.failing_control, &mut report).await
        } else if args.require_models || args.failing_control == Some(FailingControl::CorruptLogit)
        {
            report.record_fail(
                "native_reranker_ms_marco_parity",
                "rerank_fixture",
                "exact",
                json!("pinned MS MARCO fixture provided"),
                json!("missing"),
                "FRANKENSEARCH_RERANK_MODEL_DIR / --rerank-dir required but not supplied",
            );
            None
        } else {
            report.record_unrun(
                "native_reranker_ms_marco_parity",
                "FRANKENSEARCH_RERANK_MODEL_DIR / --rerank-dir not provided",
            );
            None
        };

        match (f32_embedder, reranker_pair) {
            (Some(embedder), Some((reranker, ranked))) => {
                run_end_to_end_live_case(&cx, &pool, embedder, &reranker, &ranked, &mut report)
                    .await;
            }
            _ => {
                report.record_unrun(
                    "end_to_end_live_feed_progressive_rerank",
                    "requires both verified MiniLM F32 embedder and MS MARCO reranker",
                );
            }
        }
    });

    let drained = pool.busy_threads() == 0
        && pool.pending_count() == 0
        && runtime.shutdown_timeout(Duration::from_secs(5));
    if drained {
        report.record_pass(
            "bounded_runtime_clean_shutdown",
            "exact",
            json!({ "busy_threads": 0, "pending_count": 0, "shutdown_drained": true }),
            json!({ "busy_threads": 0, "pending_count": 0, "shutdown_drained": true }),
        );
    } else {
        report.record_fail(
            "bounded_runtime_clean_shutdown",
            "shutdown_drained",
            "exact",
            json!(true),
            json!(false),
            "bounded 1-worker runtime failed to drain cleanly",
        );
    }

    let executed_ids: BTreeSet<&str> = report
        .cases
        .iter()
        .filter_map(|c| c.get("id").and_then(Value::as_str))
        .collect();
    debug_assert!(!executed_ids.is_empty());

    let payload = json!({
        "schema": "ucr29.event_native_consumer.v1",
        "revision": revision,
        "target": target,
        "features": active_features(),
        "command": command,
        "failing_control": args.failing_control.map(FailingControl::as_str),
        "fixture_sha256": fixture_sha256,
        "counts": {
            "passed": report.passed,
            "failed": report.failed,
            "unrun": report.unrun,
        },
        "first_divergence": report.first_divergence,
        "cases": report.cases,
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&payload).expect("serialize report")
    );

    if report.failed > 0 {
        ExitCode::from(1)
    } else {
        ExitCode::SUCCESS
    }
}
