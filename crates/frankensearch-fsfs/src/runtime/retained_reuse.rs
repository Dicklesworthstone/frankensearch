//! Reuse proven indexing work in a fresh complete generation.
//!
//! The ordinary indexer already revalidates source hashes and both producers
//! when resuming a checkpoint. Keep its observed inputs, copy the predecessor
//! to independent files, and feed that existing path rather than introduce a
//! second embedding cache. No serving artifact is opened for writing.
//!
//! Receipts bind every completed input, including the final batch, to the
//! running executable bytes and configuration that produced it on Linux. A
//! fresh Linux process can reuse that work only after the immutable selected
//! bundle is verified. Other platforms retain process-scoped reuse.
//! Mutable legacy roots use the same receipt compatibility rule, with a digest
//! binding the evidence to their actual serving artifacts under the publication
//! lease. They still pass through ordinary indexing and publication admission.

use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::{SystemTime, UNIX_EPOCH};

use asupersync::Cx;
use frankensearch_core::{SearchError, SearchResult};
use frankensearch_index::VectorIndex;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::{
    AdmittedEmbedder, BlueGreenEngine, CheckpointFileEntry, CheckpointReuse, CliCommand,
    FSFS_CHECKPOINT_FILE, FSFS_VECTOR_INDEX_FILE, FSFS_VECTOR_QUALITY_INDEX_FILE, FsfsIndexPayload,
    FsfsRuntime, INDEXING_CHECKPOINT_SCHEMA_VERSION, IndexCandidate, IndexSourcePolicy,
    IndexManifestEntry, IndexingCheckpoint, IngestionClass, SearchExecutionMode,
    checkpoint_entry_reuse, content_sha256_hex, file_matches_digest, retained_search_checkpoint,
    vector_checkpoint_reusable, vector_live_doc_ids, write_indexing_checkpoint,
};
use crate::generation_store::{
    COMPLETE_GENERATION_MANIFEST, CompleteGenerationStore, GenerationBuild, PublishedGeneration,
    is_quill_segment_name,
};

// This file is itself loaded through `#[path]`, so an unannotated child
// module would resolve beside it in `runtime/`, not in `runtime/retained_reuse/`.
#[path = "retained_reuse/append_input.rs"]
mod append_input;
pub(super) use append_input::{
    AppendDocument, NATIVE_INVENTORY_MAX_BYTES, NATIVE_INVENTORY_MAX_DOCUMENTS,
    encode_native_inventory, inventory_export_error, read_append_documents,
    read_native_append_edits,
};
#[path = "retained_reuse/configuration.rs"]
mod configuration;
#[path = "retained_reuse/execution.rs"]
mod execution;

const RECEIPT_FILE: &str = "FSFS-REUSE.json";
const RECEIPT_VERSION: u16 = 2;
const LEGACY_RECEIPT_FILE: &str = "FSFS-LEGACY-REUSE.json";
const LEGACY_RECEIPT_VERSION: u16 = 1;
const MAX_RECEIPT_BYTES: u64 = 64 * 1024 * 1024;
const MAX_COPY_DEPTH: usize = 64;
const MAX_COPY_ENTRIES: usize = 200_000;
// Each pending verification owns two file handles. Bound descriptors and the
// number of 64 KiB read buffers even when the caller supplies a large pool.
const MAX_COPY_VERIFICATIONS: usize = 32;
const MAX_LEGACY_ARTIFACT_BYTES: u64 = 64 * 1024 * 1024 * 1024;
static SESSION: OnceLock<String> = OnceLock::new();

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ReceiptSeed {
    CompleteGeneration,
    Legacy,
}

/// Caller-owned handoff for one interrupted, inactive source recovery build.
///
/// Save this before indexing starts and retain it in trusted storage. It binds
/// the store's original selection and candidate, indexing contract, execution
/// identity and source root. It is not a signature, an artifact inventory or a
/// completed-generation receipt: resume must validate every durable checkpoint
/// and current source/producer through the ordinary indexer again. Unsupported
/// executable proofs permit only same-process resume, never a pathname guess.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RetainedRebuildCheckpoint {
    schema_version: u16,
    generation_id: String,
    expected_selection_sha256: String,
    session: String,
    executable_sha256: Option<String>,
    indexing_contract_sha256: String,
    source_path_sha256: String,
}

impl RetainedRebuildCheckpoint {
    pub(super) async fn capture(
        cx: &Cx,
        runtime: &FsfsRuntime,
        build: &GenerationBuild,
    ) -> SearchResult<Self> {
        execution::prepare(cx).await?;
        let (generation_id, expected_selection_sha256) = build.rebuild_resume_receipt()?;
        Ok(Self {
            schema_version: 1,
            generation_id,
            expected_selection_sha256,
            session: session_id()?.to_owned(),
            executable_sha256: execution::fingerprint().map(str::to_owned),
            indexing_contract_sha256: indexing_contract_digest(runtime)?,
            source_path_sha256: rebuild_source_sha256(runtime)?,
        })
    }

    pub(super) async fn admit_scope(&self, cx: &Cx, runtime: &FsfsRuntime) -> SearchResult<()> {
        retained_search_checkpoint(cx)?;
        if self.schema_version != 1
            || !hex_digest(&self.expected_selection_sha256)
            || !hex_digest(&self.indexing_contract_sha256)
            || !hex_digest(&self.source_path_sha256)
            || self.session.is_empty()
            || self.session.len() > 128
            || self
                .executable_sha256
                .as_deref()
                .is_some_and(|value| !hex_digest(value))
        {
            return Err(reuse_error("invalid inactive source rebuild receipt"));
        }
        if self.indexing_contract_sha256 != indexing_contract_digest(runtime)?
            || self.source_path_sha256 != rebuild_source_sha256(runtime)?
        {
            return Err(reuse_error(
                "inactive rebuild source or indexing contract changed; start a new recovery build",
            ));
        }
        execution::prepare(cx).await?;
        let matches = match (self.executable_sha256.as_deref(), execution::fingerprint()) {
            (Some(expected), Some(actual)) => expected == actual,
            (None, None) => self.session == session_id()?,
            _ => false,
        };
        retained_search_checkpoint(cx)?;
        if !matches {
            return Err(reuse_error(
                "inactive rebuild execution identity is unproven or changed; start a new recovery build",
            ));
        }
        Ok(())
    }

    pub(super) fn resume(
        &self,
        cx: &Cx,
        store: &CompleteGenerationStore,
    ) -> SearchResult<GenerationBuild> {
        store.resume_recovery_rebuild(cx, &self.generation_id, &self.expected_selection_sha256)
    }
}

fn rebuild_source_sha256(runtime: &FsfsRuntime) -> SearchResult<String> {
    let source = fs::canonicalize(runtime.resolve_target_root()?)?;
    let mut hash = Sha256::new();
    hash.update(b"fsfs.inactive-source-rebuild.source-path.v1\0");
    hash.update(source.as_os_str().as_encoded_bytes());
    Ok(frankensearch_storage::ContentHasher::to_hex(
        &hash.finalize().into(),
    ))
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ReuseReceipt {
    version: u16,
    session: String,
    // Optional only so existing version-1 receipts remain readable and become
    // cold misses. Absence never grants cross-process reuse.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    executable_sha256: Option<String>,
    // Explicit versioned indexing-pipeline contract digest (bd-ky0j2).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    indexing_contract_sha256: Option<String>,
    configuration_sha256: String,
    checkpoint: IndexingCheckpoint,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct LegacyReuseReceipt {
    version: u16,
    receipt: ReuseReceipt,
    // Bind the receipt itself as well as the artifacts: changing a content
    // hash in otherwise valid JSON must not authorize stale vector reuse.
    state_sha256: String,
}

fn reuse_error(reason: &str) -> SearchError {
    SearchError::InvalidConfig {
        field: "complete_generation.reuse".to_owned(),
        value: String::new(),
        reason: reason.to_owned(),
    }
}

fn session_id() -> SearchResult<&'static str> {
    if let Some(session) = SESSION.get() {
        return Ok(session);
    }
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|_| reuse_error("cannot establish indexing session identity"))?;
    // A cooperative-process identity, not an authentication credential.
    let session = format!("{}-{:032x}", std::process::id(), now.as_nanos());
    Ok(SESSION.get_or_init(|| session))
}

fn configuration_digest(runtime: &FsfsRuntime) -> SearchResult<String> {
    configuration::digest(runtime.config())
}

fn indexing_contract_digest(runtime: &FsfsRuntime) -> SearchResult<String> {
    let contract = configuration::contract_digest(runtime.config())?;
    if matches!(
        runtime.indexing_primary_tier,
        super::IndexingPrimaryTier::Quality
    ) {
        // This topology is explicit indexing intent, not a query tuning knob
        // or a configuration field. Bind it into both incomplete-build and
        // completed-input receipts so a resume cannot reinterpret quality as
        // fast (or inherit it as a full indexing generation). Default fast
        // indexing retains its historical contract bytes.
        Ok(content_sha256_hex(
            format!("fsfs.indexing_primary.quality.v1\0{contract}").as_bytes(),
        ))
    } else {
        Ok(contract)
    }
}

fn open_regular(path: &Path) -> SearchResult<File> {
    if !fs::symlink_metadata(path)?.file_type().is_file() {
        return Err(reuse_error(
            "reuse input is not a regular, non-symlink file",
        ));
    }
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_NONBLOCK);
    }
    let file = options.open(path)?;
    if !file.metadata()?.is_file() {
        return Err(reuse_error("reuse input changed its filesystem type"));
    }
    Ok(file)
}

fn read_json<T: serde::de::DeserializeOwned>(cx: &Cx, path: &Path) -> SearchResult<T> {
    retained_search_checkpoint(cx)?;
    let file = open_regular(path)?;
    if file.metadata()?.len() > MAX_RECEIPT_BYTES {
        return Err(reuse_error("reuse input exceeds the 64 MiB limit"));
    }
    let mut bytes = Vec::new();
    file.take(MAX_RECEIPT_BYTES + 1).read_to_end(&mut bytes)?;
    retained_search_checkpoint(cx)?;
    if bytes.len() as u64 > MAX_RECEIPT_BYTES {
        return Err(reuse_error("reuse input grew beyond the 64 MiB limit"));
    }
    serde_json::from_slice(&bytes).map_err(|source| SearchError::SubsystemError {
        subsystem: "fsfs.complete_generation.reuse_receipt",
        source: Box::new(source),
    })
}

fn proven(entry: &CheckpointFileEntry) -> bool {
    entry.lexical_indexed && entry.semantic_indexed && hex_digest(&entry.content_hash_hex)
}

fn hex_digest(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|byte| byte.is_ascii_hexdigit())
}

fn compatible_execution(receipt: &ReuseReceipt, executable: Option<&str>, session: &str) -> bool {
    match (receipt.executable_sha256.as_deref(), executable) {
        (Some(expected), Some(actual)) => {
            expected.len() == 64
                && expected.bytes().all(|byte| byte.is_ascii_hexdigit())
                && expected == actual
        }
        (None, None) => receipt.session == session,
        // A failed or newly available proof is not permission to replace the
        // receipt's scope with a weaker one, even inside the same process.
        _ => false,
    }
}

fn compatible_contract_upgrade_execution(
    receipt: &ReuseReceipt,
    executable: Option<&str>,
    session: &str,
    expected_contract: &str,
) -> bool {
    if compatible_execution(receipt, executable, session) {
        return receipt
            .indexing_contract_sha256
            .as_deref()
            .is_none_or(|contract| contract == expected_contract);
    }
    match (
        receipt.executable_sha256.as_deref(),
        executable,
        receipt.indexing_contract_sha256.as_deref(),
    ) {
        (Some(recorded_exe), Some(actual_exe), Some(recorded_contract)) => {
            hex_digest(recorded_exe)
                && hex_digest(actual_exe)
                && hex_digest(recorded_contract)
                && recorded_contract == expected_contract
        }
        _ => false,
    }
}

fn compatible_receipt(runtime: &FsfsRuntime, receipt: &ReuseReceipt) -> SearchResult<bool> {
    if receipt.version != RECEIPT_VERSION {
        return Ok(false);
    }
    let expected_contract = indexing_contract_digest(runtime)?;
    // Historical receipts predate standalone quality builds. Under either
    // executable policy they cannot certify a quality primary without its
    // exact contract; otherwise copying them could inherit a fast artifact.
    if matches!(
        runtime.indexing_primary_tier,
        super::IndexingPrimaryTier::Quality
    ) && receipt.indexing_contract_sha256.as_deref() != Some(expected_contract.as_str())
    {
        return Ok(false);
    }
    let execution_ok = if runtime.contract_upgrade_reuse_enabled() {
        compatible_contract_upgrade_execution(
            receipt,
            execution::fingerprint(),
            session_id()?,
            &expected_contract,
        )
    } else {
        compatible_execution(receipt, execution::fingerprint(), session_id()?)
            && receipt
                .indexing_contract_sha256
                .as_deref()
                .is_none_or(|contract| contract == expected_contract)
    };
    Ok(execution_ok
        && receipt.configuration_sha256 == configuration_digest(runtime)?
        && receipt.checkpoint.target_root == runtime.resolve_target_root()?.display().to_string())
}

/// A completed quality tier changes only the deferred-work policy and its
/// resolved fast-only clamp. The historical source contract must equal the
/// current one with that policy restored before its receipt can describe the
/// completed state.
/// Completion never certifies a new source body, executable, or window plan.
pub(super) fn completed_quality_reuse_digests(
    runtime: &FsfsRuntime,
    session: &str,
    executable: Option<&str>,
    configuration: &str,
    indexing_contract: Option<&str>,
) -> SearchResult<Option<(String, String)>> {
    use crate::config::DegradationOverrideMode;

    if !matches!(
        runtime.config.pressure.degradation_override,
        DegradationOverrideMode::Auto | DegradationOverrideMode::ForceFull
    ) || runtime.quality_disabled_by_policy()
        || runtime.lexical_only_indexing
    {
        return Ok(None);
    }
    // Preserve the same fail-closed execution rule as ordinary reuse. An
    // executable upgrade may complete the retained producer-bound work, but
    // cannot re-attest its historical source pipeline under a new policy.
    let same_execution = match (executable, execution::fingerprint()) {
        (Some(expected), Some(actual)) => hex_digest(expected) && expected == actual,
        (None, None) => session == session_id()?,
        _ => false,
    };
    if !same_execution {
        return Ok(None);
    }
    let mut deferred = runtime.config.clone();
    deferred.pressure.degradation_override = DegradationOverrideMode::ForceEmbedDeferred;
    // Directly constructed runtimes defer through the override itself. CLI
    // resolution additionally clamps search.fast_only=true. Both forms can
    // own exact deferred inputs; require one whole historical digest pair,
    // never ignore the field in general or accept an explicit current clamp.
    for fast_only in [runtime.config.search.fast_only, true] {
        deferred.search.fast_only = fast_only;
        if configuration == configuration::digest(&deferred)?
            && indexing_contract == Some(configuration::contract_digest(&deferred)?.as_str())
        {
            return Ok(Some((
                configuration_digest(runtime)?,
                indexing_contract_digest(runtime)?,
            )));
        }
    }
    Ok(None)
}

/// Carry authenticated source evidence through quality completion without
/// reading source files. Only the exact deferred-to-completed contract
/// transition above can change its configuration scope; all source witnesses
/// and historical execution identity remain unchanged.
pub(super) async fn retain_completed_quality_inputs(
    cx: &Cx,
    runtime: &FsfsRuntime,
    predecessor: &PublishedGeneration,
    destination: &Path,
) -> SearchResult<()> {
    execution::prepare(cx).await?;
    super::retained_batch::retain_completed_quality_inputs(cx, runtime, predecessor, destination)?;
    Ok(())
}

impl FsfsRuntime {
    /// Execute the original indexer with an optional independently copied seed.
    /// The outer retained builder still owns model admission, source precommit,
    /// sealing, publication and cancellation. A failed candidate stays inert.
    /// Returns the build summary the legacy `fsfs index` command reports.
    #[cfg(all(test, unix, not(feature = "embedded-models")))]
    pub(super) async fn run_retained_index_with_reuse(
        &self,
        cx: &Cx,
        store: &CompleteGenerationStore,
        candidate_root: &Path,
    ) -> SearchResult<FsfsIndexPayload> {
        self.run_retained_index_with_progress(
            cx,
            store,
            candidate_root,
            false,
            super::RetainedBuildProducers::default(),
            |_| Ok(()),
        )
        .await
    }

    pub(super) async fn run_retained_index_with_progress<F>(
        &self,
        cx: &Cx,
        store: &CompleteGenerationStore,
        candidate_root: &Path,
        resumed: bool,
        mut admitted_producers: super::RetainedBuildProducers,
        on_progress: F,
    ) -> SearchResult<FsfsIndexPayload>
    where
        F: FnMut(&super::IndexingProgressSnapshot) -> SearchResult<()>,
    {
        execution::prepare(cx).await?;
        let seed = if resumed {
            None
        } else if let Some(evidence) = admitted_producers.legacy_evidence.take() {
            copy_legacy_seed(cx, self, store.root(), candidate_root, evidence)?
        } else {
            seed_candidate(cx, self, store, candidate_root)?
        };
        let seeded = seed.map(|(seed, _)| {
            let mut runtime = self.clone();
            runtime.receipt_seed = Some(seed);
            runtime
        });
        let runtime = seeded.as_ref().unwrap_or(self);
        let payload = Box::pin(runtime.run_one_shot_index_with_producers(
            cx,
            CliCommand::Index,
            on_progress,
            false,
            false,
            admitted_producers,
        ))
        .await?;
        Self::validate_search_generation_at_root(candidate_root, self.indexing_search_mode())?;
        let receipt = completed_receipt(self, candidate_root, &payload)?;
        write_receipt(cx, candidate_root, &receipt)?;
        Ok(payload)
    }
}

/// Given a validated completion checkpoint, prove that every row can be
/// carried without invoking either producer. Return the files
/// whose bytes were read so ordinary checkpoint validation can reuse the digests.
pub(super) async fn prove_two_tier_reuse_without_inference(
    cx: &Cx,
    index_root: &Path,
    candidates: &[IndexCandidate],
    source_policy: IndexSourcePolicy,
    checkpoint_and_manifests: (&IndexingCheckpoint, &BTreeMap<String, IndexManifestEntry>),
    producers: (&AdmittedEmbedder, &AdmittedEmbedder),
) -> SearchResult<Option<HashSet<String>>> {
    let (primary, quality) = producers;
    let (checkpoint, manifests) = checkpoint_and_manifests;
    if !checkpoint.content_skipped.is_empty() || checkpoint.files.len() != candidates.len() {
        return Ok(None);
    }
    let Ok(layout) = FsfsRuntime::resolve_lexical_engine(index_root) else {
        return Ok(None);
    };
    if layout.engine() != Some(BlueGreenEngine::Quill)
        || !layout.engine_dir().is_some_and(|dir| {
            matches!(FsfsRuntime::quill_engine_schema_is_stale(&dir), Ok(false))
        })
    {
        return Ok(None);
    }

    let read_ids = |path, admission: &AdmittedEmbedder| {
        let index = VectorIndex::open_read_only(&index_root.join(path)).ok()?;
        let embedder = admission.embedder();
        if !vector_checkpoint_reusable(
            &index,
            embedder.id(),
            &admission.identity.fingerprint(),
            embedder.dimension(),
        ) {
            return None;
        }
        vector_live_doc_ids(&index).ok()
    };
    let (Some(fast_ids), Some(quality_ids)) = (
        read_ids(FSFS_VECTOR_INDEX_FILE, primary),
        read_ids(FSFS_VECTOR_QUALITY_INDEX_FILE, quality),
    ) else {
        return Ok(None);
    };
    let mut expected_fast = HashSet::new();
    let mut expected_quality = HashSet::new();
    for candidate in candidates {
        retained_search_checkpoint(cx)?;
        let (Some(entry), Some(manifest)) = (
            checkpoint.files.get(&candidate.file_key),
            manifests.get(&candidate.file_key),
        ) else {
            return Ok(None);
        };
        let revision = i64::try_from(candidate.modified_ms).unwrap_or(i64::MAX);
        if !matches!(
            candidate.ingestion_class,
            IngestionClass::FullSemanticLexical | IngestionClass::LexicalOnly
        ) || entry.revision != revision
            || manifest.revision != revision
            || entry.canonical_lines.is_none()
            || !hex_digest(&entry.content_hash_hex)
            || checkpoint_entry_reuse(
                checkpoint,
                entry,
                manifest,
                candidate,
                &entry.content_hash_hex,
                primary.embedder().id(),
                primary.embedder().dimension(),
                false,
                &fast_ids,
            ) != CheckpointReuse::Complete
        {
            return Ok(None);
        }
        if candidate.ingestion_class == IngestionClass::FullSemanticLexical {
            expected_quality.insert(candidate.file_key.clone());
            if let Some(plan) = entry.fast_windows.as_ref() {
                expected_fast.extend(plan.row_ids(&candidate.file_key));
            } else {
                expected_fast.insert(candidate.file_key.clone());
            }
        }
    }
    if expected_quality.is_empty() || expected_quality != quality_ids || expected_fast != fast_ids {
        return Ok(None);
    }

    let mut digest_proven = HashSet::new();
    for candidate in candidates {
        retained_search_checkpoint(cx)?;
        let entry = &checkpoint.files[&candidate.file_key];
        if candidate.stamp.is_some() && candidate.stamp == entry.stamp {
            continue;
        }
        if !file_matches_digest(cx, candidate, Some(&entry.content_hash_hex), source_policy).await? {
            return Ok(None);
        }
        digest_proven.insert(candidate.file_key.clone());
    }
    Ok(Some(digest_proven))
}

pub(super) async fn prove_legacy_seed_without_inference(
    cx: &Cx,
    root: &Path,
    candidates: &[IndexCandidate],
    source_policy: IndexSourcePolicy,
    evidence: &LegacyReuseReceipt,
    producers: (&AdmittedEmbedder, &AdmittedEmbedder),
) -> SearchResult<bool> {
    let checkpoint = &evidence.receipt.checkpoint;
    let Some(manifests) = FsfsRuntime::read_checkpoint_manifest_generation(root, checkpoint)? else {
        return Ok(false);
    };
    Ok(prove_two_tier_reuse_without_inference(
        cx, root, candidates, source_policy, (checkpoint, &manifests), producers,
    )
    .await?
    .is_some())
}

fn completed_receipt(
    runtime: &FsfsRuntime,
    root: &Path,
    payload: &FsfsIndexPayload,
) -> SearchResult<ReuseReceipt> {
    let checkpoint = &payload.input_checkpoint;
    let final_state = &payload.generation;
    let primary = if matches!(
        runtime.indexing_primary_tier,
        super::IndexingPrimaryTier::Quality
    ) {
        if payload.vector_generation.is_some() || payload.quality_generation.is_none() {
            return Err(reuse_error(
                "quality-only source receipt requires a standalone quality generation",
            ));
        }
        payload.quality_generation.as_ref()
    } else {
        payload.vector_generation.as_ref()
    };
    let (vector_id, vector_dimension) = primary.map_or(
        (super::LEXICAL_ONLY_GENERATION_EMBEDDER_ID, 0),
        |generation| (generation.id.as_str(), generation.dimension),
    );
    if !final_state.generation_complete
        || !checkpoint.artifacts_durable
        || checkpoint.schema_version != INDEXING_CHECKPOINT_SCHEMA_VERSION
        || checkpoint.target_root != final_state.target_root
        || checkpoint.index_root != final_state.index_root
        || checkpoint.index_root != root.display().to_string()
        || checkpoint.embedder_id != vector_id
        || checkpoint.embedder_dimension != vector_dimension
    {
        return Err(reuse_error(
            "observed checkpoint does not belong to the completed candidate",
        ));
    }
    let manifests = FsfsRuntime::read_matching_manifest_generation(root)?
        .ok_or_else(|| reuse_error("completed candidate has no matching manifests"))?;
    if manifests.len() != checkpoint.files.len()
        || manifests.iter().any(|(key, manifest)| {
            !checkpoint.files.get(key).is_some_and(|entry| {
                entry.revision == manifest.revision
                    && entry.ingestion_class == manifest.ingestion_class
                    && entry.canonical_bytes == manifest.canonical_bytes
                    && entry.reason_code == manifest.reason_code
                    && (hex_digest(&entry.content_hash_hex)
                        // A metadata-only row records no source bytes. Keep it
                        // in the receipt as an uncovered member requiring stat/
                        // path recomputation, never as reusable content proof.
                        || (entry.ingestion_class == "metadata_only"
                            && entry.lexical_indexed
                            && !entry.semantic_indexed
                            && entry.content_hash_hex.is_empty()))
            })
        })
    {
        return Err(reuse_error(
            "completed input evidence does not cover its exact manifest",
        ));
    }
    if FsfsRuntime::read_checkpoint_manifest_generation(root, checkpoint)?.is_none() {
        return Err(reuse_error(
            "retained input evidence disagrees with final generation metadata",
        ));
    }
    Ok(ReuseReceipt {
        version: RECEIPT_VERSION,
        session: session_id()?.to_owned(),
        executable_sha256: execution::fingerprint().map(str::to_owned),
        indexing_contract_sha256: Some(indexing_contract_digest(runtime)?),
        configuration_sha256: configuration_digest(runtime)?,
        checkpoint: checkpoint.clone(),
    })
}

pub(super) async fn prepare_legacy_reuse(cx: &Cx) -> SearchResult<()> {
    execution::prepare(cx).await
}

/// Read only while holding the legacy publication lease, before any artifact
/// is opened for writing. An interruption checkpoint always wins, including
/// an unreadable one; old completion evidence must never resurrect its rows.
pub(super) fn legacy_checkpoint(
    cx: &Cx,
    runtime: &FsfsRuntime,
    root: &Path,
) -> SearchResult<Option<IndexingCheckpoint>> {
    retained_search_checkpoint(cx)?;
    if runtime.cli_input.full_reindex {
        return Ok(None);
    }
    Ok(admitted_legacy_evidence(cx, runtime, root)?.map(|evidence| evidence.receipt.checkpoint))
}

/// The completion evidence whose receipt still binds the root's artifacts.
pub(super) fn admitted_legacy_evidence(
    cx: &Cx,
    runtime: &FsfsRuntime,
    root: &Path,
) -> SearchResult<Option<LegacyReuseReceipt>> {
    let read = || -> SearchResult<Option<LegacyReuseReceipt>> {
        retained_search_checkpoint(cx)?;
        for excluded in [FSFS_CHECKPOINT_FILE, COMPLETE_GENERATION_MANIFEST] {
            match fs::symlink_metadata(root.join(excluded)) {
                Ok(_) => return Ok(None),
                Err(error) if error.kind() == ErrorKind::NotFound => {}
                Err(error) => return Err(error.into()),
            }
        }
        let path = root.join(LEGACY_RECEIPT_FILE);
        match fs::symlink_metadata(&path) {
            Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(error.into()),
            Ok(_) => {}
        }
        let evidence: LegacyReuseReceipt = read_json(cx, &path)?;
        let receipt = &evidence.receipt;
        if evidence.version != LEGACY_RECEIPT_VERSION
            || !compatible_receipt(runtime, receipt)?
            || receipt.checkpoint.index_root != root.display().to_string()
            || receipt.checkpoint.schema_version != INDEXING_CHECKPOINT_SCHEMA_VERSION
            || !receipt.checkpoint.artifacts_durable
            || super::checkpoint_has_deferred_semantic_rows(&receipt.checkpoint)
            || legacy_state_digest(cx, root, receipt)? != evidence.state_sha256
        {
            return Ok(None);
        }
        let Some(sentinel) = FsfsRuntime::read_index_sentinel(root)? else {
            return Ok(None);
        };
        if !sentinel.generation_complete
            || FsfsRuntime::read_checkpoint_manifest_generation(root, &receipt.checkpoint)?
                .is_none()
        {
            return Ok(None);
        }
        FsfsRuntime::validate_search_generation_at_root(root, SearchExecutionMode::Full)?;
        retained_search_checkpoint(cx)?;
        tracing::info!(
            covered_files = receipt.checkpoint.files.len(),
            "admitted completed legacy inputs; source hashes and active producers decide reuse"
        );
        Ok(Some(evidence))
    };
    match read() {
        Err(error @ SearchError::Cancelled { .. }) => Err(error),
        Err(error) => {
            tracing::warn!(%error, "completed legacy reuse evidence is unavailable; indexing starts cold");
            Ok(None)
        }
        result => result,
    }
}

/// Optimization evidence is published after successful generation admission,
/// with no live checkpoint left behind. Failure to save it is a cold next run,
/// not a reason to retract an already completed generation.
pub(super) fn retain_legacy_checkpoint(
    cx: &Cx,
    runtime: &FsfsRuntime,
    root: &Path,
    payload: &FsfsIndexPayload,
) -> SearchResult<()> {
    retain_or_start_cold(write_legacy_evidence(cx, root, || {
        completed_receipt(runtime, root, payload)
    }))
}

fn retain_or_start_cold(result: SearchResult<()>) -> SearchResult<()> {
    match result {
        Err(error @ SearchError::Cancelled { .. }) => Err(error),
        Err(error) => {
            tracing::warn!(%error, "could not retain completed legacy inputs; next indexing run starts cold");
            Ok(())
        }
        result => result,
    }
}

/// Bind `receipt` to the root's current serving artifacts and publish it.
/// The receipt is built only after the generation passed validation.
fn write_legacy_evidence(
    cx: &Cx,
    root: &Path,
    receipt: impl FnOnce() -> SearchResult<ReuseReceipt>,
) -> SearchResult<()> {
    retained_search_checkpoint(cx)?;
    crate::generation_store::reject_published_write(root)?;
    FsfsRuntime::validate_search_generation_at_root(root, SearchExecutionMode::Full)?;
    let receipt = receipt()?;
    let state_sha256 = legacy_state_digest(cx, root, &receipt)?;
    let evidence = LegacyReuseReceipt {
        version: LEGACY_RECEIPT_VERSION,
        receipt,
        state_sha256,
    };
    let bytes = serde_json::to_vec(&evidence).map_err(|source| SearchError::SubsystemError {
        subsystem: "fsfs.index.completed_reuse",
        source: Box::new(source),
    })?;
    if bytes.len() as u64 > MAX_RECEIPT_BYTES {
        return Err(reuse_error(
            "completed legacy input evidence exceeds its byte limit",
        ));
    }
    retained_search_checkpoint(cx)?;
    super::write_durable(root.join(LEGACY_RECEIPT_FILE), bytes)?;
    Ok(())
}

/// What a mutation of a completed legacy root (a watch session, `fsfs
/// delete`) keeps so that it can leave warm reuse evidence behind. Every
/// mutation changes the artifacts the completed receipt digests, so the next
/// `fsfs watch` or `fsfs index` used to re-embed every file (bd-oikhm,
/// bd-lsuub).
pub(super) struct ReuseLedger {
    index_root: PathBuf,
    /// The completed checkpoint admitted before the session mutated anything.
    admitted: IndexingCheckpoint,
    /// Sources whose rows the session replaced or removed: the SHA-256 of the
    /// bytes it indexed, or `None` from the first row change until that is
    /// known. A source left at `None` in the final membership blocks the
    /// evidence, since its rows may describe neither version.
    replaced: std::sync::Mutex<BTreeMap<String, Option<String>>>,
}

impl ReuseLedger {
    pub(super) fn index_root(&self) -> &Path {
        &self.index_root
    }

    fn replaced(&self) -> std::sync::MutexGuard<'_, BTreeMap<String, Option<String>>> {
        self.replaced
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Call before changing any row of `source`.
    pub(super) fn begin(&self, source: &str) {
        self.replaced().insert(source.to_owned(), None);
    }

    /// Call once every tier holds rows of the bytes hashed as `content_hash_hex`.
    pub(super) fn indexed(&self, source: &str, content_hash_hex: String) {
        self.replaced()
            .insert(source.to_owned(), Some(content_hash_hex));
    }
}

/// Admit the completed evidence a mutation starts from. `--full` does not
/// apply: a watch's startup pass has just written it. Hold the publication
/// lease from this call until the mutation owns its writers.
pub(super) fn reuse_ledger(
    cx: &Cx,
    runtime: &FsfsRuntime,
    root: &Path,
) -> SearchResult<Option<ReuseLedger>> {
    Ok(
        admitted_legacy_evidence(cx, runtime, root)?.map(|evidence| ReuseLedger {
            index_root: root.to_path_buf(),
            admitted: evidence.receipt.checkpoint,
            replaced: std::sync::Mutex::new(BTreeMap::new()),
        }),
    )
}

/// Leave completed evidence for the membership a mutation published.
/// Sources it never touched keep their admitted entries; replaced ones carry
/// the hash of the bytes it indexed; removed ones leave. A source whose rows
/// were only tombstoned keeps its entry, which can no longer be reused because
/// reuse requires its rows to be live. Call holding the publication lease,
/// after every writer of the mutation has been released.
pub(super) fn retain_mutated_checkpoint(
    cx: &Cx,
    runtime: &FsfsRuntime,
    ledger: &ReuseLedger,
) -> SearchResult<()> {
    let root = ledger.index_root();
    retain_or_start_cold(write_legacy_evidence(cx, root, || {
        let manifests = FsfsRuntime::read_matching_manifest_generation(root)?
            .ok_or_else(|| reuse_error("mutated generation has no matching manifests"))?;
        let sentinel = FsfsRuntime::read_index_sentinel(root)?
            .filter(|sentinel| sentinel.generation_complete)
            .ok_or_else(|| reuse_error("mutated generation is not complete"))?;
        let replaced = ledger.replaced();
        let mut checkpoint = ledger.admitted.clone();
        checkpoint.files = BTreeMap::new();
        for (key, manifest) in &manifests {
            let entry = match replaced.get(key) {
                Some(Some(content_hash_hex)) => CheckpointFileEntry {
                    revision: manifest.revision,
                    ingestion_class: manifest.ingestion_class.clone(),
                    canonical_bytes: manifest.canonical_bytes,
                    reason_code: manifest.reason_code.clone(),
                    lexical_indexed: true,
                    semantic_indexed: manifest.ingestion_class
                        == super::ingestion_class_label(super::IngestionClass::FullSemanticLexical),
                    content_hash_hex: content_hash_hex.clone(),
                    fast_windows: manifest.fast_windows.clone(),
                    canonical_lines: None,
                    stamp: None,
                },
                Some(None) => {
                    return Err(reuse_error(
                        "a mutated source was left between two versions",
                    ));
                }
                None => ledger
                    .admitted
                    .files
                    .get(key)
                    .filter(|entry| {
                        entry.revision == manifest.revision
                            && entry.ingestion_class == manifest.ingestion_class
                            && entry.canonical_bytes == manifest.canonical_bytes
                            && entry.reason_code == manifest.reason_code
                            && entry.fast_windows == manifest.fast_windows
                    })
                    .cloned()
                    .ok_or_else(|| {
                        reuse_error("membership changed outside the mutation's record")
                    })?,
            };
            checkpoint.files.insert(key.clone(), entry);
        }
        drop(replaced);
        checkpoint
            .source_hash_hex
            .clone_from(&sentinel.source_hash_hex);
        checkpoint.discovered_files = sentinel.discovered_files;
        checkpoint.skipped_files = sentinel.skipped_files;
        checkpoint.updated_at_ms = super::pressure_timestamp_ms();
        if FsfsRuntime::read_checkpoint_manifest_generation(root, &checkpoint)?.is_none() {
            return Err(reuse_error(
                "mutated evidence disagrees with its generation metadata",
            ));
        }
        Ok(ReuseReceipt {
            version: RECEIPT_VERSION,
            session: session_id()?.to_owned(),
            executable_sha256: execution::fingerprint().map(str::to_owned),
            indexing_contract_sha256: Some(indexing_contract_digest(runtime)?),
            configuration_sha256: configuration_digest(runtime)?,
            checkpoint,
        })
    }))
}

/// An optimization witness for a cooperative mutable root, not an immutable
/// generation seal. Include all selected lexical and vector bytes (including
/// WALs), membership manifests, CURRENT pointers, and the completion sentinel.
/// Cache/catalog/explain files cannot affect checkpoint reuse and are omitted.
fn legacy_state_digest(cx: &Cx, root: &Path, receipt: &ReuseReceipt) -> SearchResult<String> {
    retained_search_checkpoint(cx)?;
    let artifacts = legacy_artifacts(root)?;
    let bytes = serde_json::to_vec(receipt).map_err(|source| SearchError::SubsystemError {
        subsystem: "fsfs.index.completed_reuse",
        source: Box::new(source),
    })?;
    if bytes.len() as u64 > MAX_RECEIPT_BYTES {
        return Err(reuse_error(
            "completed legacy input evidence exceeds its byte limit",
        ));
    }
    let mut digest = Sha256::new();
    digest.update(b"fsfs.legacy_completed_reuse.v1\0");
    digest.update((bytes.len() as u64).to_le_bytes());
    digest.update(bytes);
    let mut stats = CopyStats::default();
    for path in artifacts {
        legacy_hash_artifact(cx, root, &path, 0, &mut stats, &mut digest)?;
    }
    retained_search_checkpoint(cx)?;
    Ok(super::sha256_digest_hex(digest.finalize()))
}

/// The paths of a legacy root's selected index, in digest order: CURRENT
/// pointers, the completion sentinel, the membership manifest, the vector
/// tiers (WALs included) and the active Quill engine. Some may be absent.
fn legacy_artifacts(root: &Path) -> SearchResult<[PathBuf; 6]> {
    if !fs::symlink_metadata(root)?.file_type().is_dir() {
        return Err(reuse_error(
            "legacy index root is not a non-symlink directory",
        ));
    }
    // This inspection path never adopts an orphan directory or repairs CURRENT.
    let layout = FsfsRuntime::resolve_sealed_lexical_engine(root)?;
    if layout.engine() != Some(super::BlueGreenEngine::Quill) {
        return Err(reuse_error(
            "completed legacy evidence requires a Quill generation",
        ));
    }
    let lexical = layout
        .engine_dir()
        .ok_or_else(|| reuse_error("completed legacy generation has no lexical directory"))?;
    if lexical == root || !lexical.starts_with(root) {
        return Err(reuse_error(
            "legacy lexical artifacts escape the index root",
        ));
    }
    if !fs::symlink_metadata(layout.lexical_root())?
        .file_type()
        .is_dir()
    {
        return Err(reuse_error(
            "legacy lexical root is not a non-symlink directory",
        ));
    }
    Ok([
        root.join(super::CURRENT_FILE_NAME),
        root.join("lexical").join(super::CURRENT_FILE_NAME),
        root.join(super::FSFS_SENTINEL_FILE),
        root.join(super::FSFS_LEXICAL_MANIFEST_FILE),
        root.join("vector"),
        lexical,
    ])
}

fn legacy_hash_artifact(
    cx: &Cx,
    root: &Path,
    path: &Path,
    depth: usize,
    stats: &mut CopyStats,
    digest: &mut Sha256,
) -> SearchResult<()> {
    retained_search_checkpoint(cx)?;
    if depth > MAX_COPY_DEPTH {
        return Err(reuse_error(
            "legacy artifact inventory exceeds its depth limit",
        ));
    }
    let label = path
        .strip_prefix(root)
        .ok()
        .and_then(Path::to_str)
        .ok_or_else(|| reuse_error("legacy artifact has an invalid relative path"))?;
    digest.update((label.len() as u64).to_le_bytes());
    digest.update(label.as_bytes());
    let metadata = match fs::symlink_metadata(path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == ErrorKind::NotFound => {
            digest.update([0]);
            return Ok(());
        }
        Err(error) => return Err(error.into()),
    };
    if metadata.is_dir() {
        digest.update([1]);
        let mut entries = collect_copy_entries(cx, fs::read_dir(path)?, stats)?;
        entries.sort_by_key(std::fs::DirEntry::file_name);
        for entry in entries {
            // Quill's writer admission record is cleared at release and is
            // not search data. Every other engine artifact participates.
            if entry.file_name() == "LOCK" && entry.file_type()?.is_file() {
                continue;
            }
            legacy_hash_artifact(cx, root, &entry.path(), depth + 1, stats, digest)?;
        }
        digest.update([2]);
        return Ok(());
    }
    if !metadata.is_file() {
        return Err(reuse_error(
            "legacy artifacts contain a symlink or special file",
        ));
    }
    digest.update([3]);
    let mut file = open_regular(path)?;
    let before = file.metadata()?;
    let expected = before.len();
    stats.bytes = stats
        .bytes
        .checked_add(expected)
        .filter(|&bytes| bytes <= MAX_LEGACY_ARTIFACT_BYTES)
        .ok_or_else(|| reuse_error("legacy artifacts exceed the reuse byte budget"))?;
    digest.update(expected.to_le_bytes());
    let mut buffer = vec![0_u8; 64 * 1024].into_boxed_slice();
    let mut observed = 0_u64;
    loop {
        retained_search_checkpoint(cx)?;
        let remaining = expected.saturating_sub(observed).saturating_add(1);
        let width = usize::try_from(remaining.min(buffer.len() as u64))
            .map_err(|_| reuse_error("legacy artifact read length overflow"))?;
        let count = file.read(&mut buffer[..width])?;
        if count == 0 {
            break;
        }
        observed = observed.saturating_add(count as u64);
        if observed > expected {
            return Err(reuse_error("legacy artifact grew while proving reuse"));
        }
        digest.update(&buffer[..count]);
    }
    let after = file.metadata()?;
    if observed != expected || after.len() != expected || before.modified()? != after.modified()? {
        return Err(reuse_error("legacy artifact changed while proving reuse"));
    }
    retained_search_checkpoint(cx)?;
    Ok(())
}

fn write_receipt(cx: &Cx, root: &Path, receipt: &ReuseReceipt) -> SearchResult<()> {
    retained_search_checkpoint(cx)?;
    let bytes = serde_json::to_vec(receipt).map_err(|source| SearchError::SubsystemError {
        subsystem: "fsfs.complete_generation.reuse_receipt",
        source: Box::new(source),
    })?;
    if bytes.len() as u64 > MAX_RECEIPT_BYTES {
        return Err(reuse_error(
            "retained input evidence exceeds the 64 MiB limit",
        ));
    }
    // The seed excludes its old receipt. Never overwrite a file whose origin
    // is unknown, and never put a live checkpoint into a sealed generation.
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(root.join(RECEIPT_FILE))?;
    file.write_all(&bytes)?;
    file.sync_all()?;
    File::open(root)?.sync_all()?;
    tracing::info!(
        cross_process_reuse = receipt.executable_sha256.is_some(),
        eligible_semantic_files = receipt
            .checkpoint
            .files
            .values()
            .filter(|entry| proven(entry))
            .count(),
        covered_files = receipt
            .checkpoint
            .files
            .values()
            .filter(|entry| !entry.content_hash_hex.is_empty())
            .count(),
        total_files = receipt.checkpoint.files.len(),
        "retained completed indexing input evidence; uncovered files require recomputation"
    );
    Ok(())
}

#[derive(Debug, Default)]
struct CopyStats {
    entries: usize,
    files: usize,
    bytes: u64,
    /// Subset of the logical totals above that required no data writes.
    cloned_files: usize,
    cloned_bytes: u64,
    /// Quill segments shared with the predecessor rather than copied.
    linked: usize,
    /// Each independent file's destination path, length and SHA-256, including
    /// clones. All are checked against the same sealed inventory.
    copied: Vec<(PathBuf, u64, [u8; 32])>,
}

impl CopyStats {
    /// Require the bytes read from `predecessor` to be the ones its sealed
    /// inventory names, then require it to be selected still.
    ///
    /// Its admission may have reused digests this process computed
    /// (`generation_store`), so the copy, which reads every byte, is what
    /// notices a predecessor that decayed on disk since. A segment the copy
    /// linked is read when the successor is sealed, which refuses a shared
    /// file that no longer matches the predecessor's sealed digest.
    fn confirm(
        &self,
        cx: &Cx,
        store: &CompleteGenerationStore,
        predecessor: &PublishedGeneration,
        destination: &Path,
    ) -> SearchResult<()> {
        let sealed = predecessor.sealed_artifacts()?;
        for (target, bytes, sha256) in &self.copied {
            let relative = target.strip_prefix(destination).ok().and_then(|path| {
                path.iter()
                    .map(std::ffi::OsStr::to_str)
                    .collect::<Option<Vec<_>>>()
            });
            let sealed_as = relative.and_then(|parts| sealed.get(&parts.join("/")));
            if sealed_as.is_none_or(|(sealed_bytes, sealed_sha256)| {
                sealed_bytes != bytes
                    || *sealed_sha256 != frankensearch_storage::ContentHasher::to_hex(sha256)
            }) {
                return Err(reuse_error(
                    "predecessor artifact differs from its sealed inventory",
                ));
            }
        }
        // The store lease excludes cooperating publication; this refuses an
        // out-of-protocol pointer change during the copy.
        if !store.is_selected(cx, predecessor)? {
            return Err(reuse_error(
                "selected predecessor changed while it was being copied",
            ));
        }
        Ok(())
    }
}

/// Read historical source identities from an admitted generation's sealed receipt.
/// The caller holds `store.begin()` and obtains this generation through `active`.
/// This does not authorize indexing reuse: deferred completion independently
/// checks retained canonical input and its queued producer, without applying
/// the current executable or pressure configuration to the historical input.
pub(super) fn completed_input_checkpoint(
    cx: &Cx,
    predecessor: &PublishedGeneration,
) -> SearchResult<IndexingCheckpoint> {
    let receipt: ReuseReceipt = read_json(cx, &predecessor.path().join(RECEIPT_FILE))?;
    if receipt.version != RECEIPT_VERSION
        || receipt.checkpoint.schema_version != INDEXING_CHECKPOINT_SCHEMA_VERSION
        || !receipt.checkpoint.artifacts_durable
        || receipt.checkpoint.index_root != predecessor.path().display().to_string()
    {
        return Err(reuse_error(
            "selected generation has no consistent completed source checkpoint",
        ));
    }
    Ok(receipt.checkpoint)
}

/// Copy a complete admitted predecessor for an explicit mutation, independently
/// of indexing-reuse evidence. The caller must hold `store.begin()` throughout
/// this operation and publish only through that build's predecessor check.
///
/// Unlike checkpoint reuse, deletion and compaction do not infer any new
/// embedding from source text. They preserve the copied producers and discard
/// the old indexing receipt, which cannot describe the changed membership.
pub(super) fn copy_selected_generation(
    cx: &Cx,
    runtime: &FsfsRuntime,
    store: &CompleteGenerationStore,
    destination: &Path,
) -> SearchResult<PublishedGeneration> {
    copy_selected_except(cx, runtime, store, destination, &[], None)
}

/// Delete and batch admission need the full membership map before allocating
/// a candidate. Bind that comparison to the exact pinned generation so staging
/// need not deserialize both manifests and build a second document map.
pub(super) struct MutationMembership<'a> {
    predecessor: &'a PublishedGeneration,
    pub(super) entries: BTreeMap<String, IndexManifestEntry>,
}

impl<'a> MutationMembership<'a> {
    pub(super) fn read(predecessor: &'a PublishedGeneration) -> SearchResult<Option<Self>> {
        let entries = FsfsRuntime::read_matching_manifest_generation(predecessor.path())?;
        Ok(entries.map(|entries| Self {
            predecessor,
            entries,
        }))
    }
}

fn copy_selected_except(
    cx: &Cx,
    runtime: &FsfsRuntime,
    store: &CompleteGenerationStore,
    destination: &Path,
    deferred: &[PathBuf],
    membership: Option<&MutationMembership<'_>>,
) -> SearchResult<PublishedGeneration> {
    retained_search_checkpoint(cx)?;
    let predecessor = store.active(cx)?.ok_or_else(|| {
        reuse_error("no complete generation has been published; index the store first")
    })?;
    FsfsRuntime::retained_generation_search_mode(predecessor.path())?;
    if FsfsRuntime::resolve_lexical_engine(predecessor.path())?.engine()
        == Some(frankensearch_quill::BlueGreenEngine::Tantivy)
    {
        // Ordinary search admission can migrate a legacy Tantivy root by
        // rereading source files. An explicit membership mutation must never
        // trigger that rebuild and silently reintroduce a deleted document.
        return Err(reuse_error(
            "complete-generation mutations require a Quill or vector-only bundle; rebuild the legacy lexical generation first",
        ));
    }
    let mut sentinel = FsfsRuntime::read_index_sentinel(predecessor.path())?
        .ok_or_else(|| reuse_error("selected generation has no sentinel"))?;
    // The full store admission above and CopyStats::confirm below still
    // authenticate the bytes of both manifests, even on the reuse path.
    if let Some(checked) = membership {
        if checked.predecessor != &predecessor {
            return Err(reuse_error(
                "selected predecessor changed after membership admission",
            ));
        }
    } else if FsfsRuntime::read_matching_manifest_generation(predecessor.path())?.is_none() {
        return Err(reuse_error(
            "selected generation has no matching membership manifests",
        ));
    }
    if !fs::symlink_metadata(destination)?.file_type().is_dir()
        || fs::read_dir(destination)?.next().transpose()?.is_some()
    {
        return Err(reuse_error(
            "mutation requires an empty, non-symlink candidate directory",
        ));
    }
    let mut stats = CopyStats::default();
    copy_tree_except(cx, predecessor.path(), destination, 0, &mut stats, deferred)?;
    stats.confirm(cx, store, &predecessor, destination)?;
    sentinel.index_root = destination.display().to_string();
    runtime.write_index_sentinel(destination, &sentinel)?;
    retained_search_checkpoint(cx)?;
    tracing::info!(
        predecessor = predecessor.id(),
        copied_files = stats.files - stats.cloned_files,
        copied_bytes = stats.bytes - stats.cloned_bytes,
        cloned_files = stats.cloned_files,
        cloned_bytes = stats.cloned_bytes,
        linked_segments = stats.linked,
        "copied complete generation for isolated mutation"
    );
    Ok(predecessor)
}

/// A cheap hint that a private vector copy has not been rewritten. This only
/// schedules a full digest comparison; matching metadata never authorizes
/// repair-symbol reuse by itself, including on coarse-timestamp filesystems.
#[cfg(unix)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CopiedVectorHint {
    device: u64,
    inode: u64,
    bytes: u64,
    modified_seconds: i64,
    modified_nanos: i64,
    changed_seconds: i64,
    changed_nanos: i64,
}

#[cfg(unix)]
impl CopiedVectorHint {
    fn of(metadata: &fs::Metadata) -> Self {
        use std::os::unix::fs::MetadataExt;

        Self {
            device: metadata.dev(),
            inode: metadata.ino(),
            bytes: metadata.len(),
            modified_seconds: metadata.mtime(),
            modified_nanos: metadata.mtime_nsec(),
            changed_seconds: metadata.ctime(),
            changed_nanos: metadata.ctime_nsec(),
        }
    }
}

/// A mutation which will regenerate or authenticate vector repair symbols.
/// Keep the build private until protection has run, so a caller cannot seal
/// the partial copy.
pub(super) struct ReprotectingBuild<'a> {
    build: GenerationBuild,
    store: &'a CompleteGenerationStore,
    predecessor: PublishedGeneration,
    #[cfg(unix)]
    copied_vectors: BTreeMap<&'static str, CopiedVectorHint>,
}

impl<'a> ReprotectingBuild<'a> {
    pub(super) fn copy(
        cx: &Cx,
        runtime: &FsfsRuntime,
        store: &'a CompleteGenerationStore,
        build: GenerationBuild,
        membership: Option<&MutationMembership<'_>>,
    ) -> SearchResult<Self> {
        let deferred = super::FSFS_VECTOR_GENERATION_FILES
            .map(|(_, tier)| super::FsviProtector::sidecar_path(&build.path().join(tier)));
        let predecessor =
            copy_selected_except(cx, runtime, store, build.path(), &deferred, membership)?;
        #[cfg(unix)]
        let copied_vectors = {
            let mut hints = BTreeMap::new();
            for (_, relative) in super::FSFS_VECTOR_GENERATION_FILES {
                retained_search_checkpoint(cx)?;
                match open_regular(&build.path().join(relative)) {
                    Ok(file) => {
                        hints.insert(relative, CopiedVectorHint::of(&file.metadata()?));
                    }
                    Err(SearchError::Io(error)) if error.kind() == ErrorKind::NotFound => {}
                    Err(error) => return Err(error),
                }
            }
            hints
        };
        Ok(Self {
            build,
            store,
            predecessor,
            #[cfg(unix)]
            copied_vectors,
        })
    }

    pub(super) fn path(&self) -> &Path {
        self.build.path()
    }

    pub(super) fn predecessor(&self) -> &PublishedGeneration {
        &self.predecessor
    }

    fn may_be_unchanged(&self, relative: &str, metadata: &fs::Metadata) -> bool {
        #[cfg(unix)]
        {
            self.copied_vectors
                .get(relative)
                .is_some_and(|hint| *hint == CopiedVectorHint::of(metadata))
        }
        #[cfg(not(unix))]
        {
            let _ = (relative, metadata);
            false
        }
    }

    /// Simulate colliding metadata without making it an integrity authority.
    #[cfg(all(test, unix, not(feature = "embedded-models")))]
    pub(super) fn refresh_copy_hint_for_test(
        &mut self,
        relative: &'static str,
    ) -> SearchResult<()> {
        let file = open_regular(&self.path().join(relative))?;
        self.copied_vectors
            .insert(relative, CopiedVectorHint::of(&file.metadata()?));
        Ok(())
    }

    pub(super) fn protect(
        self,
        cx: &Cx,
        reason: &str,
        sentinel: &mut super::IndexSentinel,
    ) -> SearchResult<GenerationBuild> {
        retained_search_checkpoint(cx)?;
        match super::fsfs_fsvi_protector() {
            Ok(protector) => self.protect_with_protector(cx, reason, sentinel, &protector),
            Err(error) => self.finish_protection(
                cx,
                sentinel,
                super::vector_protector_unavailable(reason, &error),
                None,
            ),
        }
    }

    pub(super) fn protect_with_protector(
        self,
        cx: &Cx,
        reason: &str,
        sentinel: &mut super::IndexSentinel,
        protector: &super::FsviProtector,
    ) -> SearchResult<GenerationBuild> {
        retained_search_checkpoint(cx)?;
        // Sealed bytes can faithfully contain stale or malformed symbols.
        // Authenticate copies first, then prove their complete source witness
        // against the actual candidate before granting an encoding exemption.
        // Rewritten tiers skip this pre-hash, avoiding an extra full read on
        // ordinary same-size updates. Hints are only a scheduling decision.
        let copied = self.restore_missing_sidecars(cx, true)?;
        let reused = matching_copied_sidecars(cx, self.path(), reason, &copied, protector)?;
        let failures =
            super::protect_vector_generations_except(self.path(), reason, &reused, protector);
        self.finish_protection(cx, sentinel, failures, Some(protector))
    }

    fn finish_protection(
        self,
        cx: &Cx,
        sentinel: &mut super::IndexSentinel,
        failures: Vec<String>,
        protector: Option<&super::FsviProtector>,
    ) -> SearchResult<GenerationBuild> {
        if !failures.is_empty() {
            if protector.is_some() {
                self.restore_missing_sidecars(cx, false)?;
            }
            // A rejected copy can remain after an atomic encoding failure.
            // Do not expose a build with known stale or malformed symbols.
            // With no verifier, leave deferred symbols absent rather than
            // copying a fallback that cannot be admitted.
            self.validate_failed_sidecars(cx, &failures, protector)?;
            for code in failures {
                if !sentinel.reason_codes.contains(&code) {
                    sentinel.reason_codes.push(code);
                }
            }
        }
        retained_search_checkpoint(cx)?;
        Ok(self.build)
    }

    fn validate_failed_sidecars(
        &self,
        cx: &Cx,
        failures: &[String],
        protector: Option<&super::FsviProtector>,
    ) -> SearchResult<()> {
        let unavailable = failures
            .iter()
            .any(|code| code == "vector.durability.protector_unavailable");
        let sealed = self.predecessor.sealed_artifacts()?;
        for (tier, relative) in super::FSFS_VECTOR_GENERATION_FILES {
            retained_search_checkpoint(cx)?;
            if !unavailable
                && !failures.contains(&format!("vector.durability.protect_failed.{tier}"))
            {
                continue;
            }
            let candidate = self.path().join(relative);
            let sidecar = super::FsviProtector::sidecar_path(&candidate);
            if !super::complete_cli::complete_entry_exists(&sidecar)? {
                continue;
            }
            let protector = protector.ok_or_else(|| {
                reuse_error(
                    "cannot retain unverified repair symbols while the protector is unavailable",
                )
            })?;
            validate_failed_tier_sidecar(
                cx,
                &candidate,
                &self.predecessor.path().join(relative),
                &sidecar,
                sealed.get(relative),
                protector,
            )?;
        }
        if !self.store.is_selected(cx, &self.predecessor)? {
            return Err(reuse_error(
                "selected predecessor changed during repair-symbol fallback",
            ));
        }
        Ok(())
    }

    /// Protection is best effort. A no-op compaction can leave a tier intact.
    /// Only that exact sealed tier may inherit its original repair symbols:
    /// repairing a changed tier with old symbols could undo a deletion.
    /// Returned tiers have authenticated copies, not yet source-match proofs.
    fn restore_missing_sidecars(
        &self,
        cx: &Cx,
        require_copy_hint: bool,
    ) -> SearchResult<Vec<&'static str>> {
        let mut candidates = Vec::new();
        for (_, relative) in super::FSFS_VECTOR_GENERATION_FILES {
            retained_search_checkpoint(cx)?;
            let tier = self.path().join(relative);
            if !super::complete_cli::complete_entry_exists(&tier)? {
                continue;
            }
            let file = open_regular(&tier)?;
            let metadata = file.metadata()?;
            if !require_copy_hint || self.may_be_unchanged(relative, &metadata) {
                candidates.push((relative, file, metadata.len()));
            }
        }
        if candidates.is_empty() {
            // The usual upsert rewrites both tiers. Do not even parse another
            // copy of the sealed inventory when no tier could reuse symbols.
            return Ok(Vec::new());
        }
        let sealed = self.predecessor.sealed_artifacts()?;
        let mut restored = CopyStats::default();
        let mut batch = CopyBatch::new(&mut restored);
        let mut copied = Vec::new();
        for (relative, file, candidate_bytes) in candidates {
            retained_search_checkpoint(cx)?;
            let Some((bytes, digest)) = sealed.get(relative) else {
                continue;
            };
            let sidecar = super::FsviProtector::sidecar_path(Path::new(relative));
            let target = self.path().join(&sidecar);
            if !sidecar
                .to_str()
                .is_some_and(|path| sealed.contains_key(path))
                || super::complete_cli::complete_entry_exists(&target)?
                || candidate_bytes != *bytes
            {
                continue;
            }
            let hash = stream_artifact(cx, &file, None, *bytes, &mut vec![0; 64 * 1024])?;
            if frankensearch_storage::ContentHasher::to_hex(&hash) != *digest {
                continue;
            }
            batch.copy_file(cx, &self.predecessor.path().join(sidecar), &target)?;
            copied.push(relative);
            if let Some(parent) = target.parent() {
                File::open(parent)?.sync_all()?;
            }
        }
        batch.verify(cx)?;
        if restored.files != 0 {
            restored.confirm(cx, self.store, &self.predecessor, self.path())?;
        }
        retained_search_checkpoint(cx)?;
        Ok(copied)
    }
}

/// Certify the source witness only after the caller has authenticated these
/// exact copied sidecars against the selected generation's sealed inventory.
/// Existing candidate sidecars outside `copied_tiers` never grant reuse.
fn matching_copied_sidecars(
    cx: &Cx,
    index_root: &Path,
    reason: &str,
    copied_tiers: &[&'static str],
    protector: &super::FsviProtector,
) -> SearchResult<Vec<&'static str>> {
    let mut reused = Vec::new();
    for &relative in copied_tiers {
        retained_search_checkpoint(cx)?;
        let tier = index_root.join(relative);
        let sidecar = super::FsviProtector::sidecar_path(&tier);
        match protector.sidecar_matches_source(&tier, &sidecar) {
            Ok(true) => reused.push(relative),
            Ok(false) => {}
            Err(error) => tracing::debug!(
                path = %tier.display(),
                error = %error,
                reason,
                "copied repair symbols could not be matched; regenerating protection"
            ),
        }
    }
    retained_search_checkpoint(cx)?;
    Ok(reused)
}

/// Failed atomic protection can leave either an old copy or newly complete
/// symbols whose final sync failed. A direct source match admits the latter.
/// If a candidate writer lock prevents matching, only the exact sealed source
/// may use its pinned predecessor as a surrogate; neither source may have
/// changed, and the retained sidecar must still match that source.
fn validate_failed_tier_sidecar(
    cx: &Cx,
    candidate: &Path,
    predecessor: &Path,
    sidecar: &Path,
    sealed_source: Option<&(u64, String)>,
    protector: &super::FsviProtector,
) -> SearchResult<()> {
    retained_search_checkpoint(cx)?;
    if matches!(
        protector.sidecar_matches_source(candidate, sidecar),
        Ok(true)
    ) {
        return retained_search_checkpoint(cx);
    }
    let (bytes, digest) = sealed_source.ok_or_else(|| {
        reuse_error("failed protection left repair symbols without a sealed source")
    })?;
    let mut buffer = vec![0; 64 * 1024];
    for source in [candidate, predecessor] {
        let file = open_regular(source)?;
        if file.metadata()?.len() != *bytes {
            return Err(reuse_error(
                "failed protection left repair symbols for a changed vector source",
            ));
        }
        let hash = stream_artifact(cx, &file, None, *bytes, &mut buffer)?;
        if frankensearch_storage::ContentHasher::to_hex(&hash) != *digest {
            return Err(reuse_error(
                "failed protection left repair symbols for a changed vector source",
            ));
        }
    }
    if !protector.sidecar_matches_source(predecessor, sidecar)? {
        return Err(reuse_error(
            "failed protection left repair symbols that do not match the sealed vector source",
        ));
    }
    retained_search_checkpoint(cx)
}

/// Must be called while the caller owns `store.begin()` and before opening any
/// candidate resources. Missing/incompatible evidence starts cold; malformed
/// evidence or damaged selection is an error, not permission to reuse data.
/// Reports the kind of receipt and the number of covered semantic files.
fn seed_candidate(
    cx: &Cx,
    runtime: &FsfsRuntime,
    store: &CompleteGenerationStore,
    destination: &Path,
) -> SearchResult<Option<(ReceiptSeed, usize)>> {
    retained_search_checkpoint(cx)?;
    if runtime.cli_input.full_reindex {
        return Ok(None);
    }
    let Some(predecessor) = store.active(cx)? else {
        return seed_candidate_from_legacy(cx, runtime, store.root(), destination);
    };
    let path = predecessor.path().join(RECEIPT_FILE);
    match fs::symlink_metadata(&path) {
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error.into()),
        Ok(_) => {}
    }
    let encoded: serde_json::Value = read_json(cx, &path)?;
    let version = encoded
        .get("version")
        .and_then(serde_json::Value::as_u64)
        .ok_or_else(|| reuse_error("reuse receipt has no valid version"))?;
    if version != u64::from(RECEIPT_VERSION) {
        return Ok(None);
    }
    let mut receipt: ReuseReceipt =
        serde_json::from_value(encoded).map_err(|source| SearchError::SubsystemError {
            subsystem: "fsfs.complete_generation.reuse_receipt",
            source: Box::new(source),
        })?;
    if !compatible_receipt(runtime, &receipt)? {
        return Ok(None);
    }
    let eligible = receipt
        .checkpoint
        .files
        .values()
        .filter(|entry| proven(entry))
        .count();
    // The build carries unchanged files forward, lexical-only ones included
    // (a lite store embeds nothing), so their lexical proof is reason enough
    // to seed: a watch observes them unchanged, a plain run checks digests.
    let carriable = receipt
        .checkpoint
        .files
        .values()
        .any(|entry| entry.lexical_indexed && hex_digest(&entry.content_hash_hex));
    if eligible == 0 && !carriable {
        return Ok(None);
    }
    if !receipt.checkpoint.artifacts_durable
        || receipt.checkpoint.schema_version != INDEXING_CHECKPOINT_SCHEMA_VERSION
        || FsfsRuntime::read_checkpoint_manifest_generation(
            predecessor.path(),
            &receipt.checkpoint,
        )?
        .is_none()
    {
        return Err(reuse_error(
            "retained checkpoint is inconsistent with its selected generation",
        ));
    }
    FsfsRuntime::validate_search_generation_at_root(
        predecessor.path(),
        runtime.indexing_search_mode(),
    )?;
    let mut sentinel = FsfsRuntime::read_index_sentinel(predecessor.path())?
        .ok_or_else(|| reuse_error("selected generation has no sentinel"))?;
    if !fs::symlink_metadata(destination)?.file_type().is_dir()
        || fs::read_dir(destination)?.next().transpose()?.is_some()
    {
        return Err(reuse_error(
            "reuse requires an empty, non-symlink candidate directory",
        ));
    }
    let mut stats = CopyStats::default();
    copy_tree(cx, predecessor.path(), destination, 0, &mut stats)?;
    stats.confirm(cx, store, &predecessor, destination)?;
    let label = destination.display().to_string();
    // Mixed deferred mutations retain canonical input, while the source
    // indexer consumes raw-source fences. Restore only independently proven
    // checkpoint bindings before unchanged rows bypass source preparation.
    super::deferred_quality::prepare_source_reuse(cx, runtime, &predecessor, &receipt.checkpoint)?;
    sentinel.index_root.clone_from(&label);
    receipt.checkpoint.index_root = label;
    runtime.write_index_sentinel(destination, &sentinel)?;
    write_indexing_checkpoint(destination, &receipt.checkpoint)?;
    File::open(destination)?.sync_all()?;
    tracing::info!(
        predecessor = predecessor.id(),
        seeded_across_process = receipt.session != session_id()?,
        eligible_semantic_files = eligible,
        copied_files = stats.files - stats.cloned_files,
        copied_bytes = stats.bytes - stats.cloned_bytes,
        cloned_files = stats.cloned_files,
        cloned_bytes = stats.cloned_bytes,
        linked_segments = stats.linked,
        "seeded isolated generation; ordinary source-hash and producer checks decide actual reuse"
    );
    Ok(Some((ReceiptSeed::CompleteGeneration, eligible)))
}

/// The first complete build in a directory that still holds a legacy index
/// converts it. When that index's completion receipt is compatible (same
/// executable and configuration) and still binds its artifacts, seed the
/// candidate with exactly those artifacts, so conversion carries unchanged
/// files instead of rebuilding them. The build's publication lease on the
/// store root is the legacy root's own lease: no legacy writer can change the
/// artifacts while they are read.
fn seed_candidate_from_legacy(
    cx: &Cx,
    runtime: &FsfsRuntime,
    root: &Path,
    destination: &Path,
) -> SearchResult<Option<(ReceiptSeed, usize)>> {
    let Some(evidence) = admitted_legacy_evidence(cx, runtime, root)? else {
        return Ok(None);
    };
    copy_legacy_seed(cx, runtime, root, destination, evidence)
}

// The evidence was admitted under the store's still-held publication lease.
// The candidate must independently match it even if legacy artifacts change
// outside that protocol before or during the copy.
fn copy_legacy_seed(
    cx: &Cx,
    runtime: &FsfsRuntime,
    root: &Path,
    destination: &Path,
    evidence: LegacyReuseReceipt,
) -> SearchResult<Option<(ReceiptSeed, usize)>> {
    if !fs::symlink_metadata(destination)?.file_type().is_dir()
        || fs::read_dir(destination)?.next().transpose()?.is_some()
    {
        return Err(reuse_error(
            "reuse requires an empty, non-symlink candidate directory",
        ));
    }
    let mut stats = CopyStats::default();
    let mut batch = CopyBatch::new(&mut stats);
    for source in legacy_artifacts(root)? {
        retained_search_checkpoint(cx)?;
        let relative = source
            .strip_prefix(root)
            .map_err(|_| reuse_error("legacy artifact escapes the index root"))?;
        let metadata = match fs::symlink_metadata(&source) {
            Ok(metadata) => metadata,
            Err(error) if error.kind() == ErrorKind::NotFound => continue,
            Err(error) => return Err(error.into()),
        };
        let target = destination.join(relative);
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent)?;
        }
        if metadata.is_dir() {
            fs::create_dir(&target)?;
            copy_tree_into(
                cx,
                &source,
                &target,
                relative.components().count(),
                &mut batch,
                &[],
            )?;
        } else if metadata.is_file() {
            batch.copy_file(cx, &source, &target)?;
        } else {
            return Err(reuse_error(
                "legacy index contains a symlink or special filesystem object",
            ));
        }
    }
    batch.verify(cx)?;
    // The copy holds exactly the bytes the receipt binds: its digest, taken
    // before the sentinel is rebased, equals the one admitted for the root.
    let receipt = evidence.receipt;
    if legacy_state_digest(cx, destination, &receipt)? != evidence.state_sha256 {
        return Err(reuse_error(
            "legacy index artifacts changed while they were copied",
        ));
    }
    let mut sentinel = FsfsRuntime::read_index_sentinel(destination)?
        .ok_or_else(|| reuse_error("legacy index has no sentinel"))?;
    let label = destination.display().to_string();
    sentinel.index_root.clone_from(&label);
    let mut checkpoint = receipt.checkpoint;
    checkpoint.index_root = label;
    let eligible = checkpoint
        .files
        .values()
        .filter(|entry| proven(entry))
        .count();
    runtime.write_index_sentinel(destination, &sentinel)?;
    write_indexing_checkpoint(destination, &checkpoint)?;
    File::open(destination)?.sync_all()?;
    tracing::info!(
        eligible_semantic_files = eligible,
        copied_files = stats.files - stats.cloned_files,
        copied_bytes = stats.bytes - stats.cloned_bytes,
        cloned_files = stats.cloned_files,
        cloned_bytes = stats.cloned_bytes,
        linked_segments = stats.linked,
        "seeded the first complete generation from the legacy index it converts"
    );
    Ok(Some((ReceiptSeed::Legacy, eligible)))
}

/// Charge entries while enumerating, including siblings awaiting recursion.
/// Collecting an unbounded directory before checking this budget would defeat
/// both the memory bound and cooperative cancellation. The iterator may read
/// one over-budget entry to distinguish an exact fit from overflow, but that
/// entry is never retained and no subsequent entry is requested.
fn collect_copy_entries<T, I>(cx: &Cx, mut source: I, stats: &mut CopyStats) -> SearchResult<Vec<T>>
where
    I: Iterator<Item = std::io::Result<T>>,
{
    let mut entries = Vec::new();
    loop {
        retained_search_checkpoint(cx)?;
        let next = source.next();
        // EOF and an iterator that returns data after cancellation are not
        // permission to return a successfully admitted inventory.
        retained_search_checkpoint(cx)?;
        let Some(entry) = next else { break };
        let entry = entry?;
        let charged = stats
            .entries
            .checked_add(1)
            .filter(|&count| count <= MAX_COPY_ENTRIES)
            .ok_or_else(|| reuse_error("predecessor copy exceeds its entry limit"))?;
        if entries.len() == entries.capacity() {
            let remaining = MAX_COPY_ENTRIES - stats.entries;
            let growth = entries.capacity().max(16).min(remaining);
            entries
                .try_reserve_exact(growth)
                .map_err(|_| reuse_error("cannot reserve bounded predecessor inventory"))?;
        }
        stats.entries = charged;
        entries.push(entry);
    }
    Ok(entries)
}

fn copy_tree(
    cx: &Cx,
    source: &Path,
    destination: &Path,
    depth: usize,
    stats: &mut CopyStats,
) -> SearchResult<()> {
    copy_tree_except(cx, source, destination, depth, stats, &[])
}

fn copy_tree_except(
    cx: &Cx,
    source: &Path,
    destination: &Path,
    depth: usize,
    stats: &mut CopyStats,
    deferred: &[PathBuf],
) -> SearchResult<()> {
    let mut batch = CopyBatch::new(stats);
    copy_tree_into(cx, source, destination, depth, &mut batch, deferred)?;
    batch.verify(cx)
}

fn copy_tree_into(
    cx: &Cx,
    source: &Path,
    destination: &Path,
    depth: usize,
    batch: &mut CopyBatch<'_>,
    deferred: &[PathBuf],
) -> SearchResult<()> {
    retained_search_checkpoint(cx)?;
    if depth > MAX_COPY_DEPTH || !fs::symlink_metadata(source)?.file_type().is_dir() {
        return Err(reuse_error(
            "invalid or excessively deep predecessor directory",
        ));
    }
    let mut entries = collect_copy_entries(cx, fs::read_dir(source)?, batch.stats)?;
    entries.sort_by_key(std::fs::DirEntry::file_name);
    for entry in entries {
        retained_search_checkpoint(cx)?;
        let name = entry.file_name();
        let file_type = entry.file_type()?;
        if !file_type.is_dir() && !file_type.is_file() {
            return Err(reuse_error(
                "predecessor contains a symlink or special filesystem object",
            ));
        }
        if depth == 0
            && [
                COMPLETE_GENERATION_MANIFEST,
                RECEIPT_FILE,
                LEGACY_RECEIPT_FILE,
                FSFS_CHECKPOINT_FILE,
            ]
            .iter()
            .any(|excluded| name == *excluded)
        {
            if !file_type.is_file() {
                return Err(reuse_error(
                    "generation control artifact is not a regular file",
                ));
            }
            continue;
        }
        let target = destination.join(&name);
        // Keep charging the listing budget and rejecting special files even
        // for the two exact repair paths a mutation will regenerate.
        if deferred.contains(&target) {
            if !file_type.is_file() {
                return Err(reuse_error("vector sidecar is not a regular file"));
            }
            continue;
        }
        if file_type.is_dir() {
            fs::create_dir(&target)?;
            copy_tree_into(cx, &entry.path(), &target, depth + 1, batch, deferred)?;
        } else {
            batch.copy_file(cx, &entry.path(), &target)?;
        }
    }
    File::open(destination)?.sync_all()?;
    Ok(())
}

/// Keep traversal, writes and durability barriers on the caller. Only these
/// bounded, already-private copies are read by the joined verification pass,
/// which remains synchronous work belonging to the caller's task and `Cx`.
struct CopyBatch<'a> {
    stats: &'a mut CopyStats,
    pending: Vec<CopyVerification>,
}

impl<'a> CopyBatch<'a> {
    const fn new(stats: &'a mut CopyStats) -> Self {
        Self {
            stats,
            pending: Vec::new(),
        }
    }

    /// Only immutable Quill segments may share an inode. Tombstones, mmap
    /// writes, catalogs and manifests must stay private to the candidate.
    fn copy_file(&mut self, cx: &Cx, source: &Path, target: &Path) -> SearchResult<()> {
        retained_search_checkpoint(cx)?;
        if target.file_name().is_some_and(is_quill_segment_name)
            && fs::hard_link(source, target).is_ok()
        {
            // A filesystem without hard links gets an independent copy.
            self.stats.linked += 1;
            return Ok(());
        }
        let input = open_regular(source)?;
        let metadata = input.metadata()?;
        let (output, cloned) = create_copy_target(&input, &metadata, target)?;
        self.pending.push(prepare_copy_verification(
            cx,
            input,
            &output,
            target,
            metadata.len(),
            cloned,
        )?);
        if self.pending.len() == MAX_COPY_VERIFICATIONS {
            self.verify(cx)?;
        }
        Ok(())
    }

    fn verify(&mut self, cx: &Cx) -> SearchResult<()> {
        retained_search_checkpoint(cx)?;
        // Indexed collection preserves walk order. Collecting Result<Vec<_>>
        // directly would let whichever worker fails first choose the error.
        let verified: Vec<_> = if self.pending.len() <= 1 {
            self.pending.iter().map(|copy| copy.verify(cx)).collect()
        } else {
            self.pending
                .par_iter()
                .map(|copy| copy.verify(cx))
                .collect()
        };
        for (copy, result) in self.pending.drain(..).zip(verified) {
            let sha256 = result?;
            self.stats.bytes = self
                .stats
                .bytes
                .checked_add(copy.expected)
                .ok_or_else(|| reuse_error("total copied artifact length overflow"))?;
            self.stats.copied.push((copy.target, copy.expected, sha256));
            self.stats.files += 1;
            if copy.cloned {
                self.stats.cloned_files += 1;
                self.stats.cloned_bytes += copy.expected;
            }
        }
        // All workers have joined, including on failure. Preserve the first
        // read error above; otherwise even cancellation after the last read
        // must refuse the candidate.
        retained_search_checkpoint(cx)
    }
}

struct CopyVerification {
    input: File,
    verification: File,
    target: PathBuf,
    expected: u64,
    source_digest: Option<[u8; 32]>,
    cloned: bool,
}

impl CopyVerification {
    fn verify(&self, cx: &Cx) -> SearchResult<[u8; 32]> {
        // Clones are atomic snapshots. Hash their actual bytes, bypassing the
        // digest memo, so confirm() continues to detect silent decay.
        let mut buffer = vec![0_u8; 64 * 1024].into_boxed_slice();
        let sha256 = stream_artifact(cx, &self.verification, None, self.expected, &mut buffer)?;
        if self.input.metadata()?.len() != self.expected {
            return Err(reuse_error(
                "predecessor artifact changed length during copying",
            ));
        }
        if self.source_digest.is_some_and(|digest| digest != sha256) {
            return Err(reuse_error(
                "copied artifact digest differs from its source stream",
            ));
        }
        Ok(sha256)
    }
}

/// Return an exclusive new file, either a complete copy-on-write snapshot or
/// empty and ready for a streamed copy. Only the clone attempt is optional.
fn create_copy_target(
    input: &File,
    metadata: &fs::Metadata,
    target: &Path,
) -> SearchResult<(File, bool)> {
    // APFS clones inherit mode bits. Keep the ordinary creation mode for
    // read-only sources so a later mutation can open its private copy.
    #[cfg(target_os = "macos")]
    {
        use rustix::fs::{CWD, CloneFlags, fclonefileat};
        use std::os::unix::fs::MetadataExt;

        if metadata.mode() & 0o600 == 0o600
            && fclonefileat(input, CWD, target, CloneFlags::NOOWNERCOPY).is_ok()
        {
            return Ok((open_regular(target)?, true));
        }
    }
    let output = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(target)?;
    #[cfg(all(
        target_os = "linux",
        not(any(target_arch = "sparc", target_arch = "sparc64"))
    ))]
    {
        // FICLONE shares data into our new writable inode without inheriting
        // source mode bits, so read-only predecessors can use it too.
        if rustix::fs::ioctl_ficlone(&output, input).is_ok() {
            return Ok((output, true));
        }
        // FICLONE operates on our open file without moving either offset.
        // Discard even a partial result without unlinking or reopening it.
        if output.metadata()?.len() != 0 {
            output.set_len(0)?;
        }
    }
    let _ = (input, metadata);
    Ok((output, false))
}

fn prepare_copy_verification(
    cx: &Cx,
    input: File,
    output: &File,
    target: &Path,
    expected: u64,
    cloned: bool,
) -> SearchResult<CopyVerification> {
    let source_digest = if cloned {
        None
    } else {
        let mut buffer = vec![0_u8; 64 * 1024].into_boxed_slice();
        Some(stream_artifact(
            cx,
            &input,
            Some(output),
            expected,
            &mut buffer,
        )?)
    };
    retained_search_checkpoint(cx)?;
    output.sync_all()?;
    let verification = open_regular(target)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let created = output.metadata()?;
        let opened = verification.metadata()?;
        if opened.nlink() != 1 || (opened.dev(), opened.ino()) != (created.dev(), created.ino()) {
            return Err(reuse_error("candidate artifact is not the private copy"));
        }
    }
    Ok(CopyVerification {
        input,
        verification,
        target: target.to_path_buf(),
        expected,
        source_digest,
        cloned,
    })
}

/// Hash exactly the admitted length, optionally streaming it to a new file.
fn stream_artifact(
    cx: &Cx,
    mut input: &File,
    mut output: Option<&File>,
    expected: u64,
    buffer: &mut [u8],
) -> SearchResult<[u8; 32]> {
    let mut copied = 0_u64;
    let mut digest = Sha256::new();
    loop {
        retained_search_checkpoint(cx)?;
        let count = input.read(buffer)?;
        if count == 0 {
            break;
        }
        copied = copied
            .checked_add(count as u64)
            .ok_or_else(|| reuse_error("copied artifact length overflow"))?;
        if copied > expected {
            return Err(reuse_error("artifact grew during copying"));
        }
        if let Some(file) = &mut output {
            file.write_all(&buffer[..count])?;
        }
        digest.update(&buffer[..count]);
    }
    if copied != expected || input.metadata()?.len() != expected {
        return Err(reuse_error("artifact changed length during copying"));
    }
    Ok(digest.finalize().into())
}

#[cfg(all(test, unix))]
mod copy_tests {
    use super::*;
    use asupersync::test_utils::run_test_with_cx;
    use frankensearch_core::LexicalWrite as _;
    use std::os::unix::fs::MetadataExt;

    fn inventory_fixture(
        parent: &Path,
        names: &[&str],
    ) -> (std::path::PathBuf, std::path::PathBuf) {
        let source = parent.join("source");
        let destination = parent.join("destination");
        fs::create_dir(&source).unwrap();
        fs::create_dir(&destination).unwrap();
        for name in names {
            let path = source.join(name);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, name.as_bytes()).unwrap();
        }
        (source, destination)
    }

    fn assert_entry_limit(result: SearchResult<()>) {
        assert!(
            matches!(result, Err(SearchError::InvalidConfig { field, reason, .. })
                if field == "complete_generation.reuse" && reason.contains("entry limit"))
        );
    }

    #[test]
    fn deferred_sidecars_are_exact_paths_and_still_consume_the_listing_budget() {
        run_test_with_cx(|cx| async move {
            let parent = tempfile::tempdir().unwrap();
            let (source, destination) = inventory_fixture(
                parent.path(),
                &[
                    "vector/index.fsvi.fec",
                    "other/index.fsvi.fec",
                    "vector/extra.fec",
                ],
            );
            let deferred = [destination.join("vector/index.fsvi.fec")];
            let mut stats = CopyStats::default();
            copy_tree_except(&cx, &source, &destination, 0, &mut stats, &deferred).unwrap();
            assert_eq!((stats.entries, stats.files), (5, 2));
            assert!(!deferred[0].exists());
            for relative in ["other/index.fsvi.fec", "vector/extra.fec"] {
                assert_eq!(
                    fs::read(destination.join(relative)).unwrap(),
                    relative.as_bytes()
                );
            }
        });
    }

    #[test]
    fn deferred_sidecars_still_reject_symlinks_and_directories() {
        run_test_with_cx(|cx| async move {
            for symlink in [true, false] {
                let parent = tempfile::tempdir().unwrap();
                let (source, destination) =
                    inventory_fixture(parent.path(), &[FSFS_VECTOR_INDEX_FILE]);
                let vector = source.join(FSFS_VECTOR_INDEX_FILE);
                let sidecar = super::super::FsviProtector::sidecar_path(&vector);
                if symlink {
                    std::os::unix::fs::symlink(&vector, &sidecar).unwrap();
                } else {
                    fs::create_dir(&sidecar).unwrap();
                }
                let deferred = [super::super::FsviProtector::sidecar_path(
                    &destination.join(FSFS_VECTOR_INDEX_FILE),
                )];
                let error = copy_tree_except(
                    &cx,
                    &source,
                    &destination,
                    0,
                    &mut CopyStats::default(),
                    &deferred,
                )
                .unwrap_err();
                assert!(matches!(error, SearchError::InvalidConfig { field, .. }
                    if field == "complete_generation.reuse"));
                assert!(!deferred[0].exists());
                assert_eq!(fs::read(vector).unwrap(), FSFS_VECTOR_INDEX_FILE.as_bytes());
            }
        });
    }

    #[test]
    fn copy_inventory_accepts_exact_budget_without_double_charging() {
        run_test_with_cx(|cx| async move {
            let parent = tempfile::tempdir().unwrap();
            let (source, destination) = inventory_fixture(parent.path(), &["b", "a"]);
            let mut stats = CopyStats {
                entries: MAX_COPY_ENTRIES - 2,
                ..CopyStats::default()
            };
            copy_tree(&cx, &source, &destination, 0, &mut stats).unwrap();
            assert_eq!(stats.entries, MAX_COPY_ENTRIES);
            assert_eq!(stats.files, 2);
            assert_eq!(stats.bytes, 2);
            for name in ["a", "b"] {
                assert_eq!(fs::read(destination.join(name)).unwrap(), name.as_bytes());
                assert_eq!(fs::read(source.join(name)).unwrap(), name.as_bytes());
            }
            // An empty directory remains legal when the global budget is full.
            let empty = parent.path().join("empty");
            fs::create_dir(&empty).unwrap();
            assert!(
                collect_copy_entries(&cx, fs::read_dir(empty).unwrap(), &mut stats)
                    .unwrap()
                    .is_empty()
            );
        });
    }

    #[test]
    fn copy_inventory_rejects_oversized_directory_before_creating_files() {
        run_test_with_cx(|cx| async move {
            let parent = tempfile::tempdir().unwrap();
            let (source, destination) = inventory_fixture(parent.path(), &["a", "b", "c"]);
            let mut stats = CopyStats {
                entries: MAX_COPY_ENTRIES - 2,
                ..CopyStats::default()
            };
            assert_entry_limit(copy_tree(&cx, &source, &destination, 0, &mut stats));
            assert_eq!(stats.entries, MAX_COPY_ENTRIES);
            assert_eq!(stats.files, 0);
            assert_eq!(stats.bytes, 0);
            assert_eq!(fs::read_dir(destination).unwrap().count(), 0);
            for name in ["a", "b", "c"] {
                assert_eq!(fs::read(source.join(name)).unwrap(), name.as_bytes());
            }
        });
    }

    #[test]
    fn copy_inventory_charges_pending_siblings_before_recursing() {
        run_test_with_cx(|cx| async move {
            let parent = tempfile::tempdir().unwrap();
            let (source, destination) = inventory_fixture(parent.path(), &["a/data"]);
            fs::create_dir(source.join("b")).unwrap();
            let mut stats = CopyStats {
                entries: MAX_COPY_ENTRIES - 2,
                ..CopyStats::default()
            };
            assert_entry_limit(copy_tree(&cx, &source, &destination, 0, &mut stats));
            // Both root directories have been charged before descending into
            // a. The child cannot steal the pending sibling's inventory slot.
            assert_eq!(stats.entries, MAX_COPY_ENTRIES);
            assert_eq!(stats.files, 0);
            assert_eq!(stats.bytes, 0);
            assert!(destination.join("a").is_dir());
            assert!(!destination.join("a/data").exists());
            assert!(!destination.join("b").exists());
            assert_eq!(fs::read(source.join("a/data")).unwrap(), b"a/data");
        });
    }

    #[test]
    fn copy_inventory_counts_excluded_generation_control_artifacts() {
        run_test_with_cx(|cx| async move {
            let parent = tempfile::tempdir().unwrap();
            let (source, destination) =
                inventory_fixture(parent.path(), &[COMPLETE_GENERATION_MANIFEST, "data"]);
            let mut stats = CopyStats {
                entries: MAX_COPY_ENTRIES - 1,
                ..CopyStats::default()
            };
            assert_entry_limit(copy_tree(&cx, &source, &destination, 0, &mut stats));
            assert_eq!(fs::read_dir(destination).unwrap().count(), 0);
            assert_eq!(stats.entries, MAX_COPY_ENTRIES);
            assert_eq!(stats.files, 0);
            assert!(source.join(COMPLETE_GENERATION_MANIFEST).is_file());
        });
    }

    #[test]
    fn copy_inventory_stops_unbounded_iterators_at_first_over_budget_entry() {
        run_test_with_cx(|cx| async move {
            let calls = std::cell::Cell::new(0_usize);
            let source = std::iter::from_fn(|| {
                calls.set(calls.get() + 1);
                Some(Ok(calls.get()))
            });
            let mut stats = CopyStats {
                entries: MAX_COPY_ENTRIES - 3,
                ..CopyStats::default()
            };
            assert_entry_limit(collect_copy_entries(&cx, source, &mut stats).map(|_| ()));
            assert_eq!(calls.get(), 4);
            assert_eq!(stats.entries, MAX_COPY_ENTRIES);
        });
    }

    #[test]
    fn copy_inventory_observes_cancellation_before_data_after_data_and_at_eof() {
        run_test_with_cx(|cx| async move {
            let calls = std::cell::Cell::new(0_usize);
            let source = std::iter::once_with(|| {
                calls.set(calls.get() + 1);
                Ok(7_u8)
            });
            cx.set_cancel_requested(true);
            let result = collect_copy_entries(&cx, source, &mut CopyStats::default());
            cx.set_cancel_requested(false);
            assert!(matches!(result, Err(SearchError::Cancelled { .. })));
            assert_eq!(calls.get(), 0);

            let mut stats = CopyStats::default();
            let source = std::iter::once_with(|| {
                cx.set_cancel_requested(true);
                Ok(7_u8)
            });
            let result = collect_copy_entries(&cx, source, &mut stats);
            cx.set_cancel_requested(false);
            assert!(matches!(result, Err(SearchError::Cancelled { .. })));
            assert_eq!(stats.entries, 0);

            let mut calls = 0;
            let source = std::iter::from_fn(|| {
                calls += 1;
                if calls == 1 {
                    Some(Ok(7_u8))
                } else {
                    cx.set_cancel_requested(true);
                    None
                }
            });
            let result = collect_copy_entries(&cx, source, &mut stats);
            cx.set_cancel_requested(false);
            assert!(matches!(result, Err(SearchError::Cancelled { .. })));
            assert_eq!(stats.entries, 1);
            assert_eq!(calls, 2);
        });
    }

    #[test]
    fn copy_inventory_propagates_listing_errors_without_reading_further() {
        run_test_with_cx(|cx| async move {
            let mut source = [
                Ok(1_u8),
                Err(std::io::Error::from(ErrorKind::PermissionDenied)),
                Ok(2),
            ]
            .into_iter();
            let mut stats = CopyStats::default();
            assert!(matches!(collect_copy_entries(&cx, &mut source, &mut stats),
                    Err(SearchError::Io(error)) if error.kind() == ErrorKind::PermissionDenied));
            assert_eq!(stats.entries, 1);
            assert_eq!(source.next().unwrap().unwrap(), 2);
        });
    }

    #[test]
    fn copy_inventory_counter_cannot_wrap_back_under_the_limit() {
        run_test_with_cx(|cx| async move {
            let mut stats = CopyStats {
                entries: usize::MAX,
                ..CopyStats::default()
            };
            assert_entry_limit(
                collect_copy_entries(&cx, std::iter::once(Ok(1_u8)), &mut stats).map(|_| ()),
            );
            assert_eq!(stats.entries, usize::MAX);
        });
    }

    #[test]
    fn copy_verification_batches_preserve_digests_and_walk_order() {
        run_test_with_cx(|cx| async move {
            let parent = tempfile::tempdir().unwrap();
            let source = parent.path().join("source");
            fs::create_dir(&source).unwrap();
            let count = MAX_COPY_VERIFICATIONS + 5;
            let mut expected = Vec::new();
            for index in 0..count {
                let directory = if index < count / 2 { "a" } else { "b" };
                let relative = PathBuf::from(format!("{directory}/{index:03}"));
                let path = source.join(&relative);
                fs::create_dir_all(path.parent().unwrap()).unwrap();
                let bytes = vec![u8::try_from(index).unwrap(); 64 * 1024 + index];
                fs::write(&path, &bytes).unwrap();
                expected.push((
                    relative,
                    bytes.len() as u64,
                    <[u8; 32]>::from(Sha256::digest(bytes)),
                ));
            }
            for workers in [1, 4] {
                let destination = parent.path().join(format!("copy-{workers}"));
                fs::create_dir(&destination).unwrap();
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(workers)
                    .build()
                    .unwrap();
                let mut stats = CopyStats::default();
                pool.install(|| copy_tree(&cx, &source, &destination, 0, &mut stats))
                    .unwrap();
                assert_eq!(stats.files, count);
                assert_eq!(stats.entries, count + 2);
                assert_eq!(
                    stats.bytes,
                    expected.iter().map(|(_, bytes, _)| bytes).sum::<u64>()
                );
                let actual: Vec<_> = stats
                    .copied
                    .iter()
                    .map(|(path, bytes, digest)| {
                        assert_ne!(
                            fs::metadata(path).unwrap().ino(),
                            fs::metadata(source.join(path.strip_prefix(&destination).unwrap()))
                                .unwrap()
                                .ino()
                        );
                        (
                            path.strip_prefix(&destination).unwrap().to_path_buf(),
                            *bytes,
                            *digest,
                        )
                    })
                    .collect();
                assert_eq!(actual, expected);
            }
        });
    }

    #[test]
    fn copy_verification_bounds_pending_handles_and_checks_streamed_bytes() {
        run_test_with_cx(|cx| async move {
            let parent = tempfile::tempdir().unwrap();
            let source = parent.path().join("source");
            fs::write(&source, b"original").unwrap();
            let mut stats = CopyStats::default();
            let mut batch = CopyBatch::new(&mut stats);
            for index in 0..MAX_COPY_VERIFICATIONS + 1 {
                batch
                    .copy_file(&cx, &source, &parent.path().join(format!("copy-{index}")))
                    .unwrap();
                assert_eq!(batch.pending.len(), (index + 1) % MAX_COPY_VERIFICATIONS);
            }
            assert_eq!(batch.stats.files, MAX_COPY_VERIFICATIONS);
            batch.verify(&cx).unwrap();
            assert_eq!(batch.stats.files, MAX_COPY_VERIFICATIONS + 1);
            assert!(batch.pending.is_empty());

            // Force an ordinary streamed copy. Damage its private target only
            // after the source stream was hashed and the file was synced.
            let target = parent.path().join("damaged");
            let output = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&target)
                .unwrap();
            batch.pending.push(
                prepare_copy_verification(
                    &cx,
                    open_regular(&source).unwrap(),
                    &output,
                    &target,
                    8,
                    false,
                )
                .unwrap(),
            );
            fs::write(&target, b"damaged!").unwrap();
            assert!(matches!(batch.verify(&cx),
                Err(SearchError::InvalidConfig { reason, .. })
                if reason.contains("differs from its source stream")));
            assert_eq!(batch.stats.files, MAX_COPY_VERIFICATIONS + 1);
            assert_eq!(fs::read(source).unwrap(), b"original");
        });
    }

    #[test]
    fn parallel_copy_verification_reports_first_error_and_observes_cancellation() {
        run_test_with_cx(|cx| async move {
            let parent = tempfile::tempdir().unwrap();
            let source = parent.path().join("source");
            fs::write(&source, b"original").unwrap();
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(4)
                .build()
                .unwrap();
            let queue = |name: &str, snapshot: &[u8]| {
                let target = parent.path().join(name);
                fs::write(&target, snapshot).unwrap();
                prepare_copy_verification(
                    &cx,
                    open_regular(&source).unwrap(),
                    &open_regular(&target).unwrap(),
                    &target,
                    8,
                    true,
                )
                .unwrap()
            };
            let mut stats = CopyStats::default();
            let mut batch = CopyBatch::new(&mut stats);
            batch.pending.push(queue("short", b"short"));
            batch.pending.push(queue("long", b"much too long"));
            let result = pool.install(|| batch.verify(&cx));
            assert!(matches!(result,
                Err(SearchError::InvalidConfig { reason, .. })
                if reason.contains("changed length")));
            assert_eq!(batch.stats.files, 0);

            batch.pending.push(queue("intact-a", b"original"));
            batch.pending.push(queue("intact-b", b"original"));
            cx.set_cancel_requested(true);
            let result = pool.install(|| batch.verify(&cx));
            cx.set_cancel_requested(false);
            assert!(matches!(result, Err(SearchError::Cancelled { .. })));
            assert_eq!(batch.stats.files, 0);
            // Refusal happened before a read. Retrying with the same open
            // handles succeeds, so no abandoned verifier is still using them.
            pool.install(|| batch.verify(&cx)).unwrap();
            assert_eq!(batch.stats.files, 2);
            assert!(batch.pending.is_empty());

            batch.pending.push(queue("source-change-a", b"original"));
            batch.pending.push(queue("source-change-b", b"original"));
            fs::write(&source, b"source grew").unwrap();
            let result = pool.install(|| batch.verify(&cx));
            assert!(matches!(result,
                Err(SearchError::InvalidConfig { reason, .. })
                if reason.contains("predecessor artifact changed length")));
            assert_eq!(batch.stats.files, 2);
        });
    }

    #[test]
    fn mutation_copy_refuses_legacy_lexical_migration_before_copying() {
        run_test_with_cx(|cx| async move {
            let parent = tempfile::tempdir().unwrap();
            let store = CompleteGenerationStore::create(&cx, parent.path()).unwrap();
            let first = store.begin(&cx).unwrap();
            let legacy =
                frankensearch_lexical::TantivyIndex::create(&first.path().join("lexical")).unwrap();
            legacy
                .index_document(
                    &cx,
                    &frankensearch_core::IndexableDocument::new(
                        "retained.md",
                        "retained legacy content",
                    ),
                )
                .await
                .unwrap();
            legacy.commit(&cx).await.unwrap();
            drop(legacy);
            let runtime = FsfsRuntime::new(crate::config::FsfsConfig::default());
            runtime
                .write_index_sentinel(first.path(), &super::super::IndexSentinel {
                    schema_version: 1,
                    generation_complete: true,
                    generated_at_ms: 1,
                    command: "index".to_owned(),
                    target_root: parent.path().display().to_string(),
                    index_root: first.path().display().to_string(),
                    discovered_files: 1,
                    indexed_files: 1,
                    skipped_files: 0,
                    reason_codes: vec![
                        super::super::REASON_VECTOR_FAST_TIER_SKIPPED_LEXICAL_ONLY.to_owned(),
                    ],
                    total_canonical_bytes: 23,
                    source_hash_hex: content_sha256_hex(b"retained legacy content"),
                    fast_window_max_per_file: 1,
                })
                .unwrap();
            let publication = first.publish(&cx, |_, _| Ok(())).unwrap();
            let crate::generation_store::GenerationPublication::Durable(predecessor) = publication
            else {
                panic!("fixture publication must be durable"); // ubs:ignore — cfg(test) assertion.
            };
            // Establish admission prerequisites before testing the migration
            // fence. A marker-only fixture would fail on missing topology first.
            assert_eq!(
                FsfsRuntime::retained_generation_search_mode(predecessor.path()).unwrap(),
                SearchExecutionMode::LexicalOnly
            );
            assert_eq!(
                FsfsRuntime::resolve_lexical_engine(predecessor.path())
                    .unwrap()
                    .engine(),
                Some(frankensearch_quill::BlueGreenEngine::Tantivy)
            );
            let build = store.begin(&cx).unwrap();
            let error = copy_selected_generation(&cx, &runtime, &store, build.path()).unwrap_err();
            assert!(
                matches!(&error, SearchError::InvalidConfig { field, reason, .. }
                if field == "complete_generation.reuse" && reason.contains("legacy lexical generation")),
                "{error:?}"
            );
            assert_eq!(fs::read_dir(build.path()).unwrap().count(), 0);
            assert_eq!(store.active(&cx).unwrap(), Some(predecessor));
        });
    }

    #[test]
    fn a_copy_refuses_predecessor_bytes_that_differ_from_the_sealed_inventory() {
        run_test_with_cx(|cx| async move {
            let parent = tempfile::tempdir().unwrap();
            let store = CompleteGenerationStore::create(&cx, &parent.path().join("store")).unwrap();
            let first = store.begin(&cx).unwrap();
            let segment = "lexical/quill-v1/seg-0123456789abcdef.fslx";
            fs::create_dir_all(first.path().join("lexical/quill-v1")).unwrap();
            fs::write(first.path().join(segment), b"segment!").unwrap();
            fs::create_dir(first.path().join("vector")).unwrap();
            fs::write(first.path().join("vector/fast.idx"), b"original").unwrap();
            let crate::generation_store::GenerationPublication::Durable(predecessor) =
                first.publish(&cx, |_, _| Ok(())).unwrap()
            else {
                panic!("fixture publication must be durable"); // ubs:ignore — cfg(test) assertion.
            };
            let seed = |name: &str| {
                let destination = parent.path().join(name);
                fs::create_dir(&destination).unwrap();
                let mut stats = CopyStats::default();
                copy_tree(&cx, predecessor.path(), &destination, 0, &mut stats).unwrap();
                stats
                    .confirm(&cx, &store, &predecessor, &destination)
                    .map(|()| (destination, stats))
            };
            let (intact, stats) = seed("intact").unwrap();
            assert_eq!((stats.files, stats.linked), (1, 1));
            let inode =
                |root: &Path, relative: &str| fs::metadata(root.join(relative)).unwrap().ino();
            assert_eq!(inode(&intact, segment), inode(predecessor.path(), segment));
            assert_ne!(
                inode(&intact, "vector/fast.idx"),
                inode(predecessor.path(), "vector/fast.idx")
            );

            // Bytes that decayed without a write keep the digest this process
            // remembered, so admission alone no longer notices them.
            let decay = |relative: &str, remembered: &[u8]| {
                let artifact = predecessor.path().join(relative);
                fs::write(&artifact, b"decayed!").unwrap();
                crate::generation_store::remember_digest_for_test(&artifact, remembered);
                assert_eq!(store.active(&cx).unwrap().as_ref(), Some(&predecessor));
            };
            decay("vector/fast.idx", b"original");
            let error = seed("copied").unwrap_err();
            assert!(matches!(error, SearchError::InvalidConfig { reason, .. }
                if reason.contains("differs from its sealed inventory")));
            fs::write(predecessor.path().join("vector/fast.idx"), b"original").unwrap();

            // The copy never reads a segment it links; sealing the successor
            // does, and refuses one that no longer matches the predecessor's
            // inventory. A remembered stamp is always older than the coarse
            // clock tick a link would share.
            decay(segment, b"segment!");
            std::thread::sleep(std::time::Duration::from_millis(150));
            let build = store.begin(&cx).unwrap();
            let mut stats = CopyStats::default();
            copy_tree(&cx, predecessor.path(), build.path(), 0, &mut stats).unwrap();
            stats
                .confirm(&cx, &store, &predecessor, build.path())
                .unwrap();
            let error = build.publish(&cx, |_, _| Ok(())).unwrap_err();
            assert!(
                matches!(&error, SearchError::IndexCorrupted { detail, .. }
                if detail == "a file shared with the predecessor differs from its sealed inventory"),
                "{error}"
            );
        });
    }

    #[test]
    fn clone_verification_hashes_the_snapshot_and_rejects_decay() {
        run_test_with_cx(|cx| async move {
            let parent = tempfile::tempdir().unwrap();
            let store = CompleteGenerationStore::create(&cx, &parent.path().join("store")).unwrap();
            let first = store.begin(&cx).unwrap();
            let mut bytes = vec![0x5a; 128 * 1024 + 7];
            fs::write(first.path().join("data"), &bytes).unwrap();
            let crate::generation_store::GenerationPublication::Durable(predecessor) =
                first.publish(&cx, |_, _| Ok(())).unwrap()
            else {
                panic!("fixture publication must be durable");
            };
            let expected = bytes.len() as u64;
            // Supply the snapshot directly so even a filesystem without
            // reflinks exercises the success path. Start the source at EOF:
            // trying to stream it again would fail the length check.
            let verify = |name: &str, snapshot: &[u8]| {
                use std::io::{Seek, SeekFrom};

                let destination = parent.path().join(name);
                fs::create_dir(&destination).unwrap();
                let target = destination.join("data");
                fs::write(&target, snapshot).unwrap();
                let mut input = open_regular(&predecessor.path().join("data"))?;
                input.seek(SeekFrom::End(0))?;
                let mut stats = CopyStats::default();
                let mut batch = CopyBatch::new(&mut stats);
                batch.pending.push(prepare_copy_verification(
                    &cx,
                    input,
                    &open_regular(&target)?,
                    &target,
                    expected,
                    true,
                )?);
                batch.verify(&cx)?;
                stats.confirm(&cx, &store, &predecessor, &destination)?;
                Ok::<_, SearchError>(stats)
            };
            let stats = verify("intact", &bytes).unwrap();
            assert_eq!((stats.cloned_files, stats.cloned_bytes), (1, expected));
            assert_eq!((stats.files, stats.bytes), (1, expected));
            bytes[128 * 1024] ^= 1;
            assert!(matches!(verify("decayed", &bytes),
                Err(SearchError::InvalidConfig { reason, .. })
                if reason.contains("differs from its sealed inventory")));
            assert!(matches!(verify("short", &bytes[..bytes.len() - 1]),
                Err(SearchError::InvalidConfig { reason, .. })
                if reason.contains("changed length")));
            bytes.push(0);
            assert!(matches!(verify("long", &bytes),
                Err(SearchError::InvalidConfig { reason, .. }) if reason.contains("grew")));
            cx.set_cancel_requested(true);
            let result = verify("cancelled", &bytes);
            cx.set_cancel_requested(false);
            assert!(matches!(result, Err(SearchError::Cancelled { .. })));
        });
    }

    #[test]
    fn read_only_predecessor_gets_a_writable_private_copy() {
        use std::os::unix::fs::PermissionsExt;

        run_test_with_cx(|cx| async move {
            let parent = tempfile::tempdir().unwrap();
            let source = parent.path().join("original");
            let target = parent.path().join("copy");
            fs::write(&source, b"read only").unwrap();
            fs::set_permissions(&source, fs::Permissions::from_mode(0o444)).unwrap();
            let mut stats = CopyStats::default();
            let mut batch = CopyBatch::new(&mut stats);
            batch.copy_file(&cx, &source, &target).unwrap();
            batch.verify(&cx).unwrap();
            #[cfg(target_os = "macos")]
            assert_eq!((stats.cloned_files, stats.cloned_bytes), (0, 0));
            assert_eq!(fs::read(&target).unwrap(), b"read only");
            assert_ne!(fs::metadata(&target).unwrap().mode() & 0o200, 0);
            fs::write(&target, b"changed").unwrap();
            assert_eq!(fs::read(&source).unwrap(), b"read only");
        });
    }

    #[cfg(all(
        target_os = "linux",
        not(any(target_arch = "sparc", target_arch = "sparc64"))
    ))]
    #[test]
    fn unsupported_clone_falls_back_to_verified_byte_copy() {
        use std::io::Seek as _;

        run_test_with_cx(|cx| async move {
            // A memfd cannot reflink into the destination filesystem. This
            // forces a real failed clone attempt even on reflink-capable hosts.
            let mut input = File::from(
                rustix::fs::memfd_create("fsfs-copy-fallback", rustix::fs::MemfdFlags::CLOEXEC)
                    .unwrap(),
            );
            let bytes = b"source bytes from an unsupported clone filesystem";
            input.write_all(bytes).unwrap();
            input.rewind().unwrap();
            let metadata = input.metadata().unwrap();
            let parent = tempfile::tempdir().unwrap();
            let target = parent.path().join("target");
            let (output, cloned) = create_copy_target(&input, &metadata, &target).unwrap();
            assert!(!cloned);
            let mut stats = CopyStats::default();
            let mut batch = CopyBatch::new(&mut stats);
            batch.pending.push(
                prepare_copy_verification(
                    &cx,
                    input.try_clone().unwrap(),
                    &output,
                    &target,
                    metadata.len(),
                    cloned,
                )
                .unwrap(),
            );
            batch.verify(&cx).unwrap();
            assert_eq!((stats.cloned_files, stats.cloned_bytes), (0, 0));
            assert_eq!((stats.files, stats.bytes), (1, bytes.len() as u64));
            assert_eq!(fs::read(&target).unwrap(), bytes);
            assert_eq!(stats.copied[0].2, <[u8; 32]>::from(Sha256::digest(bytes)));
            fs::write(target, b"candidate update").unwrap();
            input.rewind().unwrap();
            let mut original = Vec::new();
            input.read_to_end(&mut original).unwrap();
            assert_eq!(original, bytes);
        });
    }

    #[test]
    fn seed_copy_uses_independent_inodes_and_does_not_copy_control_artifacts() {
        run_test_with_cx(|cx| async move {
            let parent = tempfile::tempdir().unwrap();
            let source = parent.path().join("source");
            let destination = parent.path().join("destination");
            fs::create_dir_all(source.join("vector")).unwrap();
            fs::create_dir(&destination).unwrap();
            fs::write(source.join("vector/fast.idx"), b"original vector bytes").unwrap();
            for name in [
                RECEIPT_FILE,
                COMPLETE_GENERATION_MANIFEST,
                FSFS_CHECKPOINT_FILE,
            ] {
                fs::write(source.join(name), b"source-only control record").unwrap();
            }
            let mut stats = CopyStats::default();
            copy_tree(&cx, &source, &destination, 0, &mut stats).unwrap();
            let original = source.join("vector/fast.idx");
            let copied = destination.join("vector/fast.idx");
            assert_eq!(fs::read(&original).unwrap(), fs::read(&copied).unwrap());
            assert_ne!(
                fs::metadata(&original).unwrap().ino(),
                fs::metadata(&copied).unwrap().ino()
            );
            fs::write(copied, b"candidate mutation").unwrap();
            assert_eq!(fs::read(original).unwrap(), b"original vector bytes");
            assert_eq!(stats.files, 1);
            assert_eq!(stats.bytes, 21);
            for name in [
                RECEIPT_FILE,
                COMPLETE_GENERATION_MANIFEST,
                FSFS_CHECKPOINT_FILE,
            ] {
                assert!(!destination.join(name).exists());
                assert!(source.join(name).is_file());
            }
        });
    }

    #[test]
    fn seed_copy_refuses_existing_files_and_symlinks_without_overwriting_them() {
        run_test_with_cx(|cx| async move {
            let parent = tempfile::tempdir().unwrap();
            let source = parent.path().join("source");
            let destination = parent.path().join("destination");
            fs::create_dir(&source).unwrap();
            fs::create_dir(&destination).unwrap();
            fs::write(source.join("data"), b"source").unwrap();
            fs::write(destination.join("data"), b"independent evidence").unwrap();
            assert!(copy_tree(&cx, &source, &destination, 0, &mut CopyStats::default()).is_err());
            assert_eq!(
                fs::read(destination.join("data")).unwrap(),
                b"independent evidence"
            );
            let linked_target = parent.path().join("linked-target");
            std::os::unix::fs::symlink(source.join("data"), &linked_target).unwrap();
            let mut stats = CopyStats::default();
            let mut batch = CopyBatch::new(&mut stats);
            assert!(
                batch
                    .copy_file(&cx, &source.join("data"), &linked_target)
                    .is_err()
            );
            assert!(
                fs::symlink_metadata(&linked_target)
                    .unwrap()
                    .file_type()
                    .is_symlink()
            );
            assert_eq!(
                (
                    stats.files,
                    stats.bytes,
                    stats.cloned_files,
                    stats.cloned_bytes
                ),
                (0, 0, 0, 0)
            );
            assert_eq!(fs::read(source.join("data")).unwrap(), b"source");
            let links = parent.path().join("links");
            fs::create_dir(&links).unwrap();
            std::os::unix::fs::symlink(source.join("data"), links.join("linked")).unwrap();
            let empty = parent.path().join("empty");
            fs::create_dir(&empty).unwrap();
            assert!(copy_tree(&cx, &links, &empty, 0, &mut CopyStats::default()).is_err());
            assert_eq!(fs::read_dir(empty).unwrap().count(), 0);
            assert_eq!(fs::read(source.join("data")).unwrap(), b"source");
        });
    }

    #[test]
    fn cancelled_seed_does_not_allocate_files() {
        run_test_with_cx(|cx| async move {
            let parent = tempfile::tempdir().unwrap();
            let source = parent.path().join("source");
            let destination = parent.path().join("destination");
            fs::create_dir(&source).unwrap();
            fs::create_dir(&destination).unwrap();
            fs::write(source.join("data"), b"retained").unwrap();
            cx.set_cancel_requested(true);
            let result = copy_tree(&cx, &source, &destination, 0, &mut CopyStats::default());
            cx.set_cancel_requested(false);
            assert!(matches!(result, Err(SearchError::Cancelled { .. })));
            assert_eq!(fs::read_dir(destination).unwrap().count(), 0);
            assert_eq!(fs::read(source.join("data")).unwrap(), b"retained");
        });
    }

    #[test]
    fn receipt_reader_bounds_bytes_and_rejects_symlink_inputs() {
        run_test_with_cx(|cx| async move {
            let parent = tempfile::tempdir().unwrap();
            let large = parent.path().join("large");
            File::create(&large)
                .unwrap()
                .set_len(MAX_RECEIPT_BYTES + 1)
                .unwrap();
            assert!(matches!(
                read_json::<serde_json::Value>(&cx, &large),
                Err(SearchError::InvalidConfig { .. })
            ));
            let linked = parent.path().join("linked");
            std::os::unix::fs::symlink(&large, &linked).unwrap();
            assert!(matches!(
                read_json::<serde_json::Value>(&cx, &linked),
                Err(SearchError::InvalidConfig { .. })
            ));
        });
    }
}

#[cfg(all(test, unix, not(feature = "embedded-models")))]
mod generation_tests {
    use super::super::{CheckpointReuse, IndexCandidate, checkpoint_entry_reuse, source_stamp};
    use super::*;
    use crate::config::{IngestionClass, UpgradeReusePolicy};
    use crate::generation_store::{GenerationPublication, PublishedGeneration};
    use crate::{CliInput, FsfsConfig};
    use asupersync::test_utils::run_test_with_cx;
    use std::collections::HashSet;
    use std::path::PathBuf;

    fn fixture(parent: &Path, count: usize) -> (FsfsRuntime, PathBuf, PathBuf) {
        let source = parent.join("source");
        let root = parent.join("store");
        fs::create_dir_all(&source).unwrap();
        for number in 0..count {
            fs::write(
                source.join(format!("doc-{number}.md")),
                format!("sharedtoken document {number}"),
            )
            .unwrap();
        }
        let mut config = FsfsConfig::default();
        config.indexing.offline = true;
        config.indexing.quality_model.clear();
        config.indexing.embedding_batch_size = 1;
        config.search.fast_only = true;
        config.search.rerank = false;
        "{index_dir}/catalog.sqlite".clone_into(&mut config.storage.db_path);
        let runtime = FsfsRuntime::new(config).with_cli_input(CliInput {
            command: CliCommand::Index,
            target_path: Some(source.clone()),
            index_dir: Some(root.clone()),
            quiet: true,
            ..CliInput::default()
        });
        (runtime, source, root)
    }

    mod completed_batch_tests {
        use super::*;
        use frankensearch_core::{
            Canonicalizer, DefaultCanonicalizer, Embedder, EmbeddingIdentityBundleV1,
            ModelCategory, SearchFuture,
        };
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        #[derive(Default)]
        struct InferenceCounts {
            probes: AtomicUsize,
            documents: AtomicUsize,
            batches: AtomicUsize,
        }

        struct CountingEmbedder {
            id: &'static str,
            identity: EmbeddingIdentityBundleV1,
            counts: Arc<InferenceCounts>,
            dimension: usize,
            fail_after_documents: Option<usize>,
            fail_probe: bool,
            cancel_on_failure: bool,
        }

        impl CountingEmbedder {
            fn new(id: &'static str, dimension: usize, drift: bool) -> Self {
                let mut identity = EmbeddingIdentityBundleV1::explicit_test_model(
                    id,
                    u32::try_from(dimension).unwrap(),
                );
                if drift {
                    identity
                        .producer
                        .implementation_revision
                        .push_str("-changed");
                }
                identity.validate().unwrap();
                Self {
                    id,
                    identity,
                    counts: Arc::default(),
                    dimension,
                    fail_after_documents: None,
                    fail_probe: false,
                    cancel_on_failure: false,
                }
            }

            fn vector(&self, text: &str) -> Vec<f32> {
                let mut vector = vec![0.0; self.dimension];
                let slot = text.bytes().fold(0_usize, |sum, byte| {
                    (sum + usize::from(byte)) % self.dimension
                });
                vector[slot] = 1.0;
                vector
            }
        }

        impl Embedder for CountingEmbedder {
            fn identity(&self) -> SearchResult<&EmbeddingIdentityBundleV1> {
                Ok(&self.identity)
            }

            fn embed<'a>(&'a self, _cx: &'a Cx, text: &'a str) -> SearchFuture<'a, Vec<f32>> {
                Box::pin(async move {
                    if text == "probe" {
                        self.counts.probes.fetch_add(1, Ordering::SeqCst);
                        if self.fail_probe {
                            return Ok(Vec::new());
                        }
                    } else {
                        let previous = self.counts.documents.fetch_add(1, Ordering::SeqCst);
                        if self
                            .fail_after_documents
                            .is_some_and(|limit| previous >= limit)
                        {
                            if self.cancel_on_failure {
                                return Err(SearchError::Cancelled {
                                    phase: "test.fast_window_batch".to_owned(),
                                    reason: "cancel after one successful passage".to_owned(),
                                });
                            }
                            return Err(std::io::Error::from(ErrorKind::TimedOut).into());
                        }
                    }
                    Ok(self.vector(text))
                })
            }

            fn embed_batch<'a>(
                &'a self,
                cx: &'a Cx,
                texts: &'a [&'a str],
            ) -> SearchFuture<'a, Vec<Vec<f32>>> {
                Box::pin(async move {
                    self.counts.batches.fetch_add(1, Ordering::SeqCst);
                    let mut vectors = Vec::with_capacity(texts.len());
                    for text in texts {
                        vectors.push(self.embed(cx, text).await?);
                    }
                    Ok(vectors)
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

        struct RestoreEmbedders {
            fast: Option<Arc<dyn Embedder>>,
            quality: Option<Arc<dyn Embedder>>,
        }

        impl RestoreEmbedders {
            fn install(fast: Arc<dyn Embedder>, quality: Arc<dyn Embedder>) -> Self {
                let previous = Self {
                    fast: super::super::super::test_fast_embedder_override(),
                    quality: super::super::super::test_quality_embedder_override(),
                };
                super::super::super::set_test_fast_embedder(Some(fast));
                super::super::super::set_test_quality_embedder(Some(quality));
                previous
            }
        }

        impl Drop for RestoreEmbedders {
            fn drop(&mut self) {
                super::super::super::set_test_fast_embedder(self.fast.take());
                super::super::super::set_test_quality_embedder(self.quality.take());
            }
        }

        fn assert_index_calls(report: &serde_json::Value, fast: usize, quality: usize) {
            assert_eq!(report["fast_documents"], fast);
            assert_eq!(report["quality_documents"], quality);
            assert_eq!(report["fast_probes"], 1, "readiness probes still run");
            assert_eq!(
                report["quality_probes"], 1,
                "quality readiness remains independent"
            );
            assert_eq!(report["checkpoint_present"], false);
            assert_eq!(report["receipt_present"], true);
        }

        async fn run_counted_legacy(cx: &Cx, parent: &Path, operation: &str) -> serde_json::Value {
            run_counted_legacy_windows(cx, parent, operation, 1).await
        }

        /// The two-tier legacy runtime every counted run and watch session shares.
        fn two_tier_fixture(parent: &Path, max_windows: usize) -> (FsfsRuntime, PathBuf, PathBuf) {
            let (mut runtime, source, root) = fixture(parent, 0);
            runtime.config.indexing.fast_window_max_per_file = max_windows;
            runtime.config.search.fast_only = false;
            runtime.config.search.quality_timeout_ms = 5_000;
            "all-minilm-l6-v2".clone_into(&mut runtime.config.indexing.quality_model);
            (runtime, source, root)
        }

        async fn run_counted_legacy_windows(
            cx: &Cx,
            parent: &Path,
            operation: &str,
            max_windows: usize,
        ) -> serde_json::Value {
            let (mut runtime, source, root) = two_tier_fixture(parent, max_windows);
            if operation == "config_drift" {
                runtime.config.indexing.embedding_batch_size = 2;
            }
            if operation == "query_tuning" {
                runtime.config.search.default_limit = 1;
                runtime.config.search.explain = true;
                runtime.config.search.rerank = true;
                runtime.config.search.quality_weight = 0.25;
                runtime.config.search.rrf_k = 30.0;
                runtime.config.search.quality_timeout_ms = 10_000;
                runtime.config.search.rerank_timeout_ms = 5_000;
            }
            runtime.cli_input.full_reindex = operation == "force";
            if operation == "daemon" {
                runtime.cli_input.daemon_socket = Some(parent.join("daemon.sock"));
            }
            let fast = Arc::new(CountingEmbedder::new(
                "reuse-fast",
                4,
                operation == "fast_drift",
            ));
            let quality = Arc::new(CountingEmbedder::new(
                "reuse-quality",
                6,
                operation == "quality_drift",
            ));
            let _restore = RestoreEmbedders::install(fast.clone(), quality.clone());
            let payload = runtime
                .run_one_shot_index_scaffold_internal(
                    cx,
                    CliCommand::Index,
                    |_| Ok(()),
                    false,
                    true,
                )
                .await
                .unwrap();
            let serialized_payload = serde_json::to_value(&payload).unwrap();
            if max_windows == 1 {
                assert!(serialized_payload.get("fast_window_coverage").is_none());
            }
            let report = serde_json::json!({
                "fast_documents": fast.counts.documents.load(Ordering::SeqCst),
                "quality_documents": quality.counts.documents.load(Ordering::SeqCst),
                "fast_probes": fast.counts.probes.load(Ordering::SeqCst),
                "quality_probes": quality.counts.probes.load(Ordering::SeqCst),
                "checkpoint_present": root.join(FSFS_CHECKPOINT_FILE).exists(),
                "receipt_present": root.join(LEGACY_RECEIPT_FILE).exists(),
                "indexed_files": payload.generation.indexed_files,
                "fast_window_coverage": serialized_payload.get("fast_window_coverage"),
                "fast_rows": frankensearch_index::VectorIndex::open_read_only(
                    &root.join(super::super::super::FSFS_VECTOR_INDEX_FILE)
                ).unwrap().live_doc_ids().unwrap().len(),
            });
            assert!(payload.generation.generation_complete);
            assert_eq!(payload.generation.fast_window_max_per_file, max_windows);
            let manifests = FsfsRuntime::read_index_manifest(&root).unwrap().unwrap();
            for (relative, producer) in [
                (super::super::super::FSFS_VECTOR_INDEX_FILE, fast.as_ref()),
                (
                    super::super::super::FSFS_VECTOR_QUALITY_INDEX_FILE,
                    quality.as_ref(),
                ),
            ] {
                let index =
                    frankensearch_index::VectorIndex::open_read_only(&root.join(relative)).unwrap();
                assert_eq!(index.embedder_revision(), producer.identity.fingerprint());
                let mut expected_rows = std::collections::BTreeMap::new();
                for manifest in &manifests {
                    let text = fs::read_to_string(source.join(&manifest.file_key)).unwrap();
                    if relative == super::super::super::FSFS_VECTOR_INDEX_FILE {
                        if let Some(plan) = manifest.fast_windows.as_ref() {
                            let lexical =
                                super::super::super::LEXICAL_CANONICALIZER.canonicalize(&text);
                            for (id, passage) in plan
                                .row_ids(&manifest.file_key)
                                .into_iter()
                                .zip(plan.texts(&lexical).unwrap())
                            {
                                expected_rows.insert(id, producer.vector(passage));
                            }
                            continue;
                        }
                    }
                    expected_rows.insert(
                        manifest.file_key.clone(),
                        producer.vector(&DefaultCanonicalizer::default().canonicalize(&text)),
                    );
                }
                assert_eq!(
                    index.live_doc_ids().unwrap(),
                    expected_rows.keys().cloned().collect()
                );
                for row in 0..index.record_count() {
                    if !index.is_deleted(row) {
                        assert_eq!(
                            index.vector_at_f32(row).unwrap(),
                            expected_rows[index.doc_id_at(row).unwrap()],
                        );
                    }
                }
            }
            let lexical = FsfsRuntime::resolve_lexical_engine(&root)
                .unwrap()
                .engine_dir()
                .unwrap();
            let index = frankensearch_quill::QuillSearchIndex::open(
                cx,
                lexical,
                frankensearch_quill::QuillConfig::default(),
            )
            .await
            .unwrap();
            let hits = index.search_results(cx, "sharedtoken", 20).unwrap();
            assert_eq!(hits.len(), payload.generation.indexed_files);
            assert!(
                hits.iter()
                    .all(|hit| source.join(hit.doc_id.as_str()).is_file())
            );
            report
        }

        #[test]
        fn fast_window_index_reopens_reuses_and_reconciles_shrunk_and_removed_sources() {
            run_test_with_cx(|cx| async move {
                let parent = tempfile::tempdir().unwrap();
                let (_, source, root) = fixture(parent.path(), 2);
                let long = format!(
                    "sharedtoken {} subterranean irrigation at the far end",
                    "ordinary introduction ".repeat(600),
                );
                fs::write(source.join("doc-0.md"), &long).unwrap();
                let first = run_counted_legacy_windows(&cx, parent.path(), "index", 4).await;
                assert_index_calls(&first, 5, 2);
                assert_eq!(first["fast_rows"], 5);
                let coverage = &first["fast_window_coverage"];
                assert_eq!(coverage["source_files"], 2);
                assert_eq!(coverage["window_rows"], 5);
                assert_eq!(coverage["capped_files"], 1);
                assert!(
                    coverage["covered_characters"].as_u64().unwrap()
                        < coverage["total_characters"].as_u64().unwrap()
                );
                let receipt: LegacyReuseReceipt =
                    read_json(&cx, &root.join(LEGACY_RECEIPT_FILE)).unwrap();
                let plan = receipt.receipt.checkpoint.files["doc-0.md"]
                    .fast_windows
                    .as_ref()
                    .unwrap();
                assert_eq!(plan.windows.len(), 4);
                let entry = &receipt.receipt.checkpoint.files["doc-0.md"];
                let manifest = FsfsRuntime::read_matching_manifest_generation(&root)
                    .unwrap()
                    .unwrap()
                    .remove("doc-0.md")
                    .unwrap();
                let probe = IndexCandidate {
                    file_path: source.join("doc-0.md"),
                    file_key: "doc-0.md".to_owned(),
                    byte_len: fs::metadata(source.join("doc-0.md")).unwrap().len(),
                    modified_ms: u64::try_from(entry.revision).unwrap(),
                    ingestion_class: IngestionClass::FullSemanticLexical,
                    follow_symlinks: false,
                    observed_stamp: source_stamp(&fs::metadata(source.join("doc-0.md")).unwrap()),
                    stamp: None,
                };
                let mut live = plan.row_ids("doc-0.md").into_iter().collect::<HashSet<_>>();
                let reuse = |ids: &HashSet<String>| {
                    checkpoint_entry_reuse(
                        &receipt.receipt.checkpoint,
                        entry,
                        &manifest,
                        &probe,
                        &entry.content_hash_hex,
                        &receipt.receipt.checkpoint.embedder_id,
                        receipt.receipt.checkpoint.embedder_dimension,
                        false,
                        ids,
                    )
                };
                assert_eq!(reuse(&live), CheckpointReuse::Complete);
                live.remove(&plan.row_ids("doc-0.md")[1]);
                assert_eq!(reuse(&live), CheckpointReuse::LexicalOnly);
                let lexical = super::super::super::LEXICAL_CANONICALIZER.canonicalize(&long);
                assert!(
                    plan.texts(&lexical)
                        .unwrap()
                        .last()
                        .unwrap()
                        .contains("subterranean")
                );
                assert_index_calls(
                    &run_counted_legacy_windows(&cx, parent.path(), "index", 4).await,
                    0,
                    0,
                );
                fs::write(source.join("doc-0.md"), "sharedtoken short replacement").unwrap();
                let shrunk = run_counted_legacy_windows(&cx, parent.path(), "index", 4).await;
                assert_index_calls(&shrunk, 1, 1);
                assert_eq!(shrunk["fast_rows"], 2);
                fs::rename(source.join("doc-0.md"), parent.path().join("removed.md")).unwrap();
                let removed = run_counted_legacy_windows(&cx, parent.path(), "index", 4).await;
                assert_index_calls(&removed, 0, 0);
                assert_eq!(removed["fast_rows"], 1);
                assert_eq!(removed["indexed_files"], 1);
            });
        }

        #[test]
        fn fast_window_policy_changes_rebuild_and_default_restores_exact_prefix_rows() {
            run_test_with_cx(|cx| async move {
                let parent = tempfile::tempdir().unwrap();
                let (_, source, root) = fixture(parent.path(), 2);
                fs::write(
                    source.join("doc-0.md"),
                    format!(
                        "sharedtoken ```rust\n{}\n``` deep tail",
                        "let x = 1;\n".repeat(900)
                    ),
                )
                .unwrap();
                assert_index_calls(
                    &run_counted_legacy_windows(&cx, parent.path(), "index", 4).await,
                    5,
                    2,
                );
                assert_index_calls(
                    &run_counted_legacy_windows(&cx, parent.path(), "index", 2).await,
                    3,
                    2,
                );
                let prefix = run_counted_legacy(&cx, parent.path(), "index").await;
                assert_index_calls(&prefix, 2, 2);
                assert_eq!(prefix["fast_rows"], 2);
                assert!(prefix["fast_window_coverage"].is_null());
                assert!(
                    FsfsRuntime::read_index_manifest(&root)
                        .unwrap()
                        .unwrap()
                        .iter()
                        .all(|entry| entry.fast_windows.is_none())
                );
                assert_index_calls(&run_counted_legacy(&cx, parent.path(), "index").await, 0, 0);
            });
        }

        #[test]
        fn fast_window_later_batch_failure_never_publishes_a_partial_source() {
            run_test_with_cx(|cx| async move {
                let parent = tempfile::tempdir().unwrap();
                let (mut runtime, source, root) = fixture(parent.path(), 1);
                runtime.config.indexing.fast_window_max_per_file = 4;
                fs::write(
                    source.join("doc-0.md"),
                    format!("sharedtoken {} deep tail", "long introduction ".repeat(500)),
                )
                .unwrap();
                let mut fast = CountingEmbedder::new("reuse-fast", 4, false);
                fast.fail_after_documents = Some(1);
                let _restore = RestoreEmbedders::install(
                    Arc::new(fast),
                    Arc::new(CountingEmbedder::new("reuse-quality", 6, false)),
                );
                let payload = runtime
                    .run_one_shot_index_scaffold_internal(
                        &cx,
                        CliCommand::Index,
                        |_| Ok(()),
                        false,
                        true,
                    )
                    .await
                    .unwrap();
                assert!(!payload.generation.generation_complete);
                assert_eq!(payload.semantic_deferred_files, 1);
                assert_eq!(payload.semantic_indexed_files, 0);
                assert!(!payload.input_checkpoint.files["doc-0.md"].semantic_indexed);
                assert!(!root.join(LEGACY_RECEIPT_FILE).exists());
                let index = frankensearch_index::VectorIndex::open_read_only(
                    &root.join(super::super::super::FSFS_VECTOR_INDEX_FILE),
                )
                .unwrap();
                assert!(index.live_doc_ids().unwrap().is_empty());
            });
        }

        #[test]
        fn fast_windows_of_short_files_share_one_batch() {
            run_test_with_cx(|cx| async move {
                let parent = tempfile::tempdir().unwrap();
                let (mut runtime, _, root) = fixture(parent.path(), 5);
                runtime.config.indexing.fast_window_max_per_file = 4;
                runtime.config.indexing.embedding_batch_size = 8;
                let fast = Arc::new(CountingEmbedder::new("reuse-fast", 4, false));
                let _restore = RestoreEmbedders::install(
                    fast.clone(),
                    Arc::new(CountingEmbedder::new("reuse-quality", 6, false)),
                );
                let payload = runtime
                    .run_one_shot_index_scaffold_internal(
                        &cx,
                        CliCommand::Index,
                        |_| Ok(()),
                        false,
                        true,
                    )
                    .await
                    .unwrap();
                assert_eq!(payload.semantic_indexed_files, 5);
                assert_eq!(fast.counts.documents.load(Ordering::SeqCst), 5);
                assert_eq!(
                    fast.counts.batches.load(Ordering::SeqCst),
                    1,
                    "five one-window files fit one batch"
                );
                let index = frankensearch_index::VectorIndex::open_read_only(
                    &root.join(super::super::super::FSFS_VECTOR_INDEX_FILE),
                )
                .unwrap();
                assert_eq!(index.live_doc_ids().unwrap().len(), 5);
            });
        }

        #[test]
        fn fast_window_batch_failure_defers_every_file_it_touched() {
            run_test_with_cx(|cx| async move {
                let parent = tempfile::tempdir().unwrap();
                let (mut runtime, source, root) = fixture(parent.path(), 3);
                runtime.config.indexing.fast_window_max_per_file = 4;
                runtime.config.indexing.embedding_batch_size = 3;
                // Windows [doc-0: 1][doc-1: 4][doc-2: 1] pack as
                // [0, 1, 1] [1, 1, 2]: doc-1 spans both batches.
                fs::write(
                    source.join("doc-1.md"),
                    format!("sharedtoken {} deep tail", "long introduction ".repeat(500)),
                )
                .unwrap();
                let mut fast = CountingEmbedder::new("reuse-fast", 4, false);
                fast.fail_after_documents = Some(3);
                let _restore = RestoreEmbedders::install(
                    Arc::new(fast),
                    Arc::new(CountingEmbedder::new("reuse-quality", 6, false)),
                );
                let payload = runtime
                    .run_one_shot_index_scaffold_internal(
                        &cx,
                        CliCommand::Index,
                        |_| Ok(()),
                        false,
                        true,
                    )
                    .await
                    .unwrap();
                assert!(!payload.generation.generation_complete);
                assert_eq!(payload.semantic_indexed_files, 1);
                assert_eq!(payload.semantic_deferred_files, 2);
                let files = &payload.input_checkpoint.files;
                assert!(files["doc-0.md"].semantic_indexed);
                assert!(!files["doc-1.md"].semantic_indexed);
                assert!(!files["doc-2.md"].semantic_indexed);
                let index = frankensearch_index::VectorIndex::open_read_only(
                    &root.join(super::super::super::FSFS_VECTOR_INDEX_FILE),
                )
                .unwrap();
                assert_eq!(
                    index.live_doc_ids().unwrap(),
                    HashSet::from(["doc-0.md".to_owned()])
                );
            });
        }

        #[test]
        fn fast_window_cancelled_batch_keeps_checkpoint_incomplete_and_wal_empty() {
            run_test_with_cx(|cx| async move {
                let parent = tempfile::tempdir().unwrap();
                let (mut runtime, source, root) = fixture(parent.path(), 1);
                runtime.config.indexing.fast_window_max_per_file = 4;
                fs::write(
                    source.join("doc-0.md"),
                    format!("sharedtoken {} deep tail", "long introduction ".repeat(500)),
                )
                .unwrap();
                let mut fast = CountingEmbedder::new("reuse-fast", 4, false);
                fast.fail_after_documents = Some(1);
                fast.cancel_on_failure = true;
                let _restore = RestoreEmbedders::install(
                    Arc::new(fast),
                    Arc::new(CountingEmbedder::new("reuse-quality", 6, false)),
                );
                let result = runtime
                    .run_one_shot_index_scaffold_internal(
                        &cx,
                        CliCommand::Index,
                        |_| Ok(()),
                        false,
                        true,
                    )
                    .await;
                assert!(matches!(result, Err(SearchError::Cancelled { .. })));
                let checkpoint: IndexingCheckpoint =
                    read_json(&cx, &root.join(FSFS_CHECKPOINT_FILE)).unwrap();
                assert!(!checkpoint.artifacts_durable);
                assert!(
                    checkpoint
                        .files
                        .values()
                        .all(|entry| !entry.semantic_indexed)
                );
                assert!(!root.join(LEGACY_RECEIPT_FILE).exists());
                let index = frankensearch_index::VectorIndex::open_read_only(
                    &root.join(super::super::super::FSFS_VECTOR_INDEX_FILE),
                )
                .unwrap();
                assert!(index.live_doc_ids().unwrap().is_empty());
            });
        }

        /// A warm query daemon maps both generations under the reader side of
        /// the map lock until asked to exit. An unchanged re-index must ask,
        /// then reuse both tiers, rather than be refused and rebuild them.
        #[cfg(unix)]
        #[test]
        fn completed_legacy_reuse_quiesces_a_query_daemon_holding_the_generations() {
            use std::io::BufRead;
            use std::os::unix::net::{UnixListener, UnixStream};

            run_test_with_cx(|cx| async move {
                let parent = tempfile::tempdir_in("/tmp").unwrap();
                let (_, _, root) = fixture(parent.path(), 2);
                assert_index_calls(&run_counted_legacy(&cx, parent.path(), "index").await, 2, 2);

                let socket = parent.path().join("daemon.sock");
                let listener = UnixListener::bind(&socket).unwrap();
                let readers = [
                    super::super::super::FSFS_VECTOR_INDEX_FILE,
                    super::super::super::FSFS_VECTOR_QUALITY_INDEX_FILE,
                ]
                .map(|relative| {
                    frankensearch_index::VectorIndex::open_read_only(&root.join(relative)).unwrap()
                });
                let daemon = std::thread::spawn(move || {
                    let (stream, _) = listener.accept().unwrap();
                    let mut request = String::new();
                    std::io::BufReader::new(stream)
                        .read_line(&mut request)
                        .unwrap();
                    drop(readers);
                    request
                });

                let report = run_counted_legacy(&cx, parent.path(), "daemon").await;
                if !daemon.is_finished() {
                    // Unblock the stand-in so a refused run fails, not hangs.
                    let _ = UnixStream::connect(&socket);
                }
                assert_eq!(daemon.join().unwrap(), ":shutdown\n");
                assert_index_calls(&report, 0, 0);
            });
        }

        /// One windowed watch session that rewrites `name` to `text`, observed
        /// at the file's pre-edit mtime so only its content hash can tell the
        /// two versions apart. `retain` selects a clean exit's evidence.
        #[allow(clippy::future_not_send)]
        async fn watch_edit(cx: &Cx, parent: &Path, name: &str, text: &str, retain: bool) {
            let (mut runtime, source, _) = two_tier_fixture(parent, 2);
            runtime.cli_input.command = CliCommand::Watch;
            let fast = Arc::new(CountingEmbedder::new("reuse-fast", 4, false));
            let quality = Arc::new(CountingEmbedder::new("reuse-quality", 6, false));
            let _restore = RestoreEmbedders::install(fast.clone(), quality.clone());
            let (pipeline, vector_index) = runtime.build_live_ingest_pipeline(cx).await.unwrap();
            let reuse = pipeline.reuse_ledger();
            assert!(
                reuse.is_some(),
                "the completed generation's evidence is admitted"
            );
            let path = source.join(name);
            let revision = i64::try_from(super::super::super::system_time_to_ms(
                fs::metadata(&path).unwrap().modified().unwrap(),
            ))
            .unwrap();
            fs::write(&path, text).unwrap();
            let edit = [crate::watcher::WatchIngestOp::Upsert {
                file_key: path.display().to_string(),
                revision,
                ingestion_class: IngestionClass::FullSemanticLexical,
            }];
            assert_eq!(
                crate::watcher::WatchIngestPipeline::apply_batch(&pipeline, cx, &edit)
                    .await
                    .unwrap(),
                1
            );
            assert_eq!(fast.counts.documents.load(Ordering::SeqCst), 1);
            assert_eq!(quality.counts.documents.load(Ordering::SeqCst), 1);
            let session = super::super::super::LiveWatchSession {
                quality_vector_index: pipeline.quality_vector_handle(),
                watcher: crate::watcher::FsWatcher::new(
                    vec![source],
                    runtime.config.discovery.clone(),
                    Arc::new(pipeline),
                ),
                vector_index: Some(vector_index),
                reuse,
            };
            // The production exit order: stop, compact both WALs, then evidence.
            runtime
                .finalize_shutdown(
                    cx,
                    crate::shutdown::ShutdownReason::UserRequest,
                    session.vector_index.as_ref(),
                    session.quality_vector_index.as_ref(),
                )
                .await
                .unwrap();
            if retain {
                runtime.retain_watch_session_reuse(cx, session).unwrap();
            }
        }

        #[test]
        fn clean_watch_exit_leaves_warm_evidence_for_what_it_did_not_change() {
            run_test_with_cx(|cx| async move {
                let parent = tempfile::tempdir().unwrap();
                let (_, source, _) = fixture(parent.path(), 3);
                let index = || run_counted_legacy_windows(&cx, parent.path(), "index", 2);
                assert_index_calls(&index().await, 3, 3);

                // Without evidence, one watched edit costs the next start
                // every file (bd-oikhm).
                Box::pin(watch_edit(
                    &cx,
                    parent.path(),
                    "doc-1.md",
                    "sharedtoken watched one",
                    false,
                ))
                .await;
                assert_index_calls(&index().await, 3, 3);

                Box::pin(watch_edit(
                    &cx,
                    parent.path(),
                    "doc-2.md",
                    "sharedtoken watched two",
                    true,
                ))
                .await;
                assert_index_calls(&index().await, 0, 0);

                // Restoring the pre-watch bytes and mtime must re-embed: the
                // rows hold the watched version, which has the same length and
                // window plan. The counted run checks every row against the
                // text on disk.
                let path = source.join("doc-0.md");
                let before = fs::read(&path).unwrap();
                let modified = fs::metadata(&path).unwrap().modified().unwrap();
                Box::pin(watch_edit(
                    &cx,
                    parent.path(),
                    "doc-0.md",
                    "sharedtoken documenu 0",
                    true,
                ))
                .await;
                fs::write(&path, &before).unwrap();
                File::options()
                    .write(true)
                    .open(&path)
                    .unwrap()
                    .set_times(std::fs::FileTimes::new().set_modified(modified))
                    .unwrap();
                assert_index_calls(&index().await, 1, 1);
                assert_index_calls(&index().await, 0, 0);
            });
        }

        /// A delete keeps the evidence for every other file: the next index
        /// re-embeds only the removed source, which is still on disk.
        #[test]
        fn delete_keeps_warm_evidence_for_the_files_it_did_not_remove() {
            run_test_with_cx(|cx| async move {
                for max_windows in [1, 2] {
                    let parent = tempfile::tempdir().unwrap();
                    fixture(parent.path(), 3);
                    let index =
                        || run_counted_legacy_windows(&cx, parent.path(), "index", max_windows);
                    assert_index_calls(&index().await, 3, 3);
                    let (mut runtime, _, _) = two_tier_fixture(parent.path(), max_windows);
                    runtime.cli_input.command = CliCommand::Delete;
                    // As on the command line: delete names no tree.
                    runtime.cli_input.target_path = None;
                    runtime.cli_input.delete_ids = vec!["doc-1.md".to_owned()];
                    runtime.cli_input.format = crate::OutputFormat::Json;
                    Box::pin(runtime.run_delete_command(&cx)).await.unwrap();
                    assert_index_calls(&index().await, 1, 1);
                    assert_index_calls(&index().await, 0, 0);
                }
            });
        }

        #[test]
        fn completed_legacy_reuse_skips_both_tiers_and_reconciles_changed_membership() {
            run_test_with_cx(|cx| async move {
                let parent = tempfile::tempdir().unwrap();
                let (_, source, _) = fixture(parent.path(), 2);
                assert_index_calls(&run_counted_legacy(&cx, parent.path(), "index").await, 2, 2);
                assert_index_calls(&run_counted_legacy(&cx, parent.path(), "index").await, 0, 0);
                assert_index_calls(&run_counted_legacy(&cx, parent.path(), "force").await, 2, 2);

                let path = source.join("doc-0.md");
                let before = fs::metadata(&path).unwrap();
                fs::write(&path, "sharedtoken revision 0").unwrap();
                File::options()
                    .write(true)
                    .open(&path)
                    .unwrap()
                    .set_times(std::fs::FileTimes::new().set_modified(before.modified().unwrap()))
                    .unwrap();
                assert_eq!(fs::metadata(&path).unwrap().len(), before.len());
                assert_eq!(
                    fs::metadata(&path).unwrap().modified().unwrap(),
                    before.modified().unwrap()
                );
                assert_index_calls(&run_counted_legacy(&cx, parent.path(), "index").await, 1, 1);

                // Move outside discovery instead of deleting the fixture.
                fs::rename(&path, parent.path().join("retired.md")).unwrap();
                let removed = run_counted_legacy(&cx, parent.path(), "index").await;
                assert_index_calls(&removed, 0, 0);
                assert_eq!(removed["indexed_files"], 1);
                fs::write(source.join("added.md"), "sharedtoken newly added content").unwrap();
                assert_index_calls(&run_counted_legacy(&cx, parent.path(), "index").await, 1, 1);
            });
        }

        #[test]
        fn failed_migration_probes_preserve_legacy_search_routing() {
            run_test_with_cx(|cx| async move {
                for fail_fast in [true, false] {
                    let failed_tier = if fail_fast { "fast" } else { "quality" };
                    let parent = tempfile::tempdir().unwrap();
                    fixture(parent.path(), 2);
                    assert_index_calls(&run_counted_legacy(&cx, parent.path(), "index").await, 2, 2);
                    let (runtime, source, root) = two_tier_fixture(parent.path(), 1);
                    let runtime = runtime.with_contract_upgrade_reuse(true);
                    let receipt_path = root.join(LEGACY_RECEIPT_FILE);
                    let receipt = fs::read(&receipt_path).unwrap();
                    // New membership cannot carry completely, so probes are
                    // still required before the first candidate is allocated.
                    let added = source.join("added.md");
                    fs::write(&added, "sharedtoken new document").unwrap();
                    let mut fast = CountingEmbedder::new("reuse-fast", 4, false);
                    let mut quality = CountingEmbedder::new("reuse-quality", 6, false);
                    fast.fail_probe = fail_fast;
                    quality.fail_probe = !fail_fast;
                    let original = RestoreEmbedders::install(Arc::new(fast), Arc::new(quality));
                    assert!(matches!(
                        runtime.rebuild_retained_generation(&cx, &root).await,
                        Err(SearchError::InvalidConfig { field, value, .. })
                            if field == "semantic.embedding_output" && value == "empty"
                    ));
                    let mut search = runtime.clone();
                    search.cli_input.command = CliCommand::Search;
                    assert!(
                        search.complete_generation_command_root(false).unwrap().is_none(),
                        "failed {failed_tier} probe redirected the legacy search route"
                    );
                    assert_eq!(fs::read(receipt_path).unwrap(), receipt);
                    drop(original);
                    fs::rename(added, parent.path().join("unused.md")).unwrap();

                    let fast = Arc::new(CountingEmbedder::new("reuse-fast", 4, false));
                    let quality = Arc::new(CountingEmbedder::new("reuse-quality", 6, false));
                    let _restore = RestoreEmbedders::install(fast.clone(), quality.clone());
                    let legacy = search
                        .execute_search_payload(&cx, "sharedtoken", 10)
                        .await
                        .unwrap();
                    assert_eq!(legacy.hits.len(), 2);
                    fast.counts.probes.store(0, Ordering::SeqCst);
                    quality.counts.probes.store(0, Ordering::SeqCst);
                    fast.counts.documents.store(0, Ordering::SeqCst);
                    quality.counts.documents.store(0, Ordering::SeqCst);
                    publish(&runtime, &cx, &root).await;
                    assert_eq!(fast.counts.probes.load(Ordering::SeqCst), 0);
                    assert_eq!(quality.counts.probes.load(Ordering::SeqCst), 0);
                    assert_eq!(fast.counts.documents.load(Ordering::SeqCst), 0);
                    assert_eq!(quality.counts.documents.load(Ordering::SeqCst), 0);
                }
            });
        }

        #[test]
        fn invalid_migration_discovery_leaves_the_legacy_index_searchable() {
            run_test_with_cx(|cx| async move {
                for relative_ignore in [".ignore", "nested/.ignore"] {
                    let parent = tempfile::tempdir().unwrap();
                    fixture(parent.path(), 2);
                    assert_index_calls(&run_counted_legacy(&cx, parent.path(), "index").await, 2, 2);
                    let (runtime, source, root) = two_tier_fixture(parent.path(), 1);
                    let runtime = runtime.with_contract_upgrade_reuse(true);
                    let fast = Arc::new(CountingEmbedder::new("reuse-fast", 4, false));
                    let quality = Arc::new(CountingEmbedder::new("reuse-quality", 6, false));
                    let _restore = RestoreEmbedders::install(fast.clone(), quality.clone());
                    let artifacts = [
                        LEGACY_RECEIPT_FILE,
                        super::super::super::FSFS_VECTOR_INDEX_FILE,
                        super::super::super::FSFS_VECTOR_QUALITY_INDEX_FILE,
                    ]
                    .map(|name| (name, fs::read(root.join(name)).unwrap()));
                    let mut search = runtime.clone();
                    search.cli_input.command = CliCommand::Search;
                    let before = search
                        .execute_search_payload(&cx, "sharedtoken", 10)
                        .await
                        .unwrap();

                    let ignore = source.join(relative_ignore);
                    fs::create_dir_all(ignore.parent().unwrap()).unwrap();
                    fs::write(&ignore, "private[9-0].md\n").unwrap();
                    assert!(matches!(
                        runtime.rebuild_retained_generation(&cx, &root).await,
                        Err(SearchError::InvalidConfig { field, .. }) if field == "discovery.ignore_rules"
                    ));
                    assert!(
                        search.complete_generation_command_root(false).unwrap().is_none(),
                        "{relative_ignore} redirected a previously searchable legacy index"
                    );
                    assert!(!root.join("generations").exists());
                    for (name, expected) in &artifacts {
                        assert_eq!(&fs::read(root.join(name)).unwrap(), expected, "{name}");
                    }
                    let after = search
                        .execute_search_payload(&cx, "sharedtoken", 10)
                        .await
                        .unwrap();
                    let ranking = |payload: &super::super::super::SearchPayload| {
                        payload
                            .hits
                            .iter()
                            .map(|hit| (hit.path.clone(), hit.score.to_bits()))
                            .collect::<Vec<_>>()
                    };
                    assert_eq!(before.hits.len(), 2);
                    assert_eq!(ranking(&after), ranking(&before));

                    fs::rename(ignore, parent.path().join("rejected-ignore")).unwrap();
                    let migrated = publish(&runtime, &cx, &root).await;
                    assert_eq!(search.complete_generation_command_root(false).unwrap(), Some(root));
                    for (name, expected) in artifacts.iter().skip(1) {
                        assert_eq!(&fs::read(migrated.path().join(name)).unwrap(), expected, "{name}");
                    }
                    assert_eq!(fast.counts.documents.load(Ordering::SeqCst), 0);
                    assert_eq!(quality.counts.documents.load(Ordering::SeqCst), 0);
                }
            });
        }

        #[test]
        fn aborted_first_migration_keeps_foreground_legacy_search_and_explain() {
            use crate::runtime::{InterfaceMode, SearchExecutionFlags, SearchExecutionMode};

            run_test_with_cx(|cx| async move {
                let parent = tempfile::tempdir().unwrap();
                fixture(parent.path(), 2);
                assert_index_calls(&run_counted_legacy(&cx, parent.path(), "index").await, 2, 2);
                let (runtime, _, root) = two_tier_fixture(parent.path(), 1);
                let runtime = runtime.with_contract_upgrade_reuse(true);
                let fast = Arc::new(CountingEmbedder::new("reuse-fast", 4, false));
                let quality = Arc::new(CountingEmbedder::new("reuse-quality", 6, false));
                let _restore = RestoreEmbedders::install(fast.clone(), quality.clone());
                let receipt = fs::read(root.join(LEGACY_RECEIPT_FILE)).unwrap();
                let error = runtime
                    .rebuild_retained_generation_with_precommit(&cx, &root, |_| {
                        Err(SearchError::Cancelled {
                            phase: "test.migration.precommit".to_owned(),
                            reason: "abort after sealing the first candidate".to_owned(),
                        })
                    })
                    .await
                    .unwrap_err();
                assert!(matches!(error, SearchError::Cancelled { phase, .. }
                    if phase == "test.migration.precommit"));
                assert!(root.join("generations").is_dir());
                let pointer = root.join(crate::generation_store::COMPLETE_GENERATION_POINTER);
                assert!(!pointer.exists());
                assert_eq!(fs::read(root.join(LEGACY_RECEIPT_FILE)).unwrap(), receipt);
                assert_eq!(fast.counts.probes.load(Ordering::SeqCst), 0);
                assert_eq!(quality.counts.probes.load(Ordering::SeqCst), 0);

                let mut search = runtime.clone();
                search.cli_input.command = CliCommand::Search;
                search.cli_input.query = Some("sharedtoken".to_owned());
                search
                    .run_mode_with_complete_generations(
                        &cx, super::super::super::InterfaceMode::Cli, None, false,
                    )
                    .await
                    .unwrap();
                let mut explain = search.clone();
                explain.cli_input.command = CliCommand::Explain;
                explain.cli_input.result_id = Some("1".to_owned());
                explain
                    .run_mode_with_complete_generations(
                        &cx, super::super::super::InterfaceMode::Cli, None, false,
                    )
                    .await
                    .unwrap();

                for command in [CliCommand::AppendBatch, CliCommand::Daemon] {
                    let mut writer = runtime.clone();
                    writer.cli_input.command = command;
                    assert_eq!(writer.complete_generation_command_root(false).unwrap(), Some(root.clone()));
                }

                // Capture resources on the legacy route before the successful retry.
                // This request will finish after a request on the new route.
                search.cli_input.query = Some("-absenttoken".to_owned());
                let mut late_resources = search
                    .prepare_search_execution_resources(&cx, SearchExecutionMode::LexicalOnly)
                    .await
                    .unwrap();
                fast.counts.probes.store(0, Ordering::SeqCst);
                quality.counts.probes.store(0, Ordering::SeqCst);
                let migrated = publish(&runtime, &cx, &root).await;
                assert_eq!(fast.counts.probes.load(Ordering::SeqCst), 0);
                assert_eq!(quality.counts.probes.load(Ordering::SeqCst), 0);
                let store = CompleteGenerationStore::open(&cx, &root).unwrap();
                let retention = store.plan_retention(&cx, 2).unwrap();
                assert_eq!(retention.active.as_deref(), Some(migrated.id()));
                assert!(retention.retained.is_empty());
                assert_eq!(retention.reclaimable.len(), 1);
                assert!(retention.reclaimable[0].sealed);
                assert_eq!(fs::read(root.join(LEGACY_RECEIPT_FILE)).unwrap(), receipt);

                let query = search.cli_input.query.as_deref().unwrap();
                let limit = search.config.search.default_limit;
                search
                    .run_mode_with_complete_generations(&cx, InterfaceMode::Cli, None, false)
                    .await
                    .unwrap();
                let mut retained = search.open_retained_search(&cx, &root).await.unwrap();
                retained
                    .runtime
                    .enable_complete_generation_explanations(&root, &retained.generation)
                    .unwrap();
                let key = search
                    .search_cache_key(query, limit, SearchExecutionMode::LexicalOnly)
                    .unwrap();
                let fingerprint = &retained.resources.generation_fingerprint;
                assert!(retained.runtime.try_load_search_payload_cache(&key, fingerprint).unwrap().is_some());

                let late = search
                    .execute_search_phase_artifacts_with_mode_using_resources(
                        &cx,
                        query,
                        limit,
                        SearchExecutionMode::LexicalOnly,
                        &mut late_resources,
                        SearchExecutionFlags {
                            include_snippets: true,
                            persist_explain_session: true,
                        },
                        None,
                    )
                    .await
                    .unwrap();
                let late: Vec<_> = late.into_iter().map(|artifact| artifact.payload).collect();
                let legacy_fingerprint = &late_resources.generation_fingerprint;
                search.write_search_payload_cache(&key, &late, legacy_fingerprint).unwrap();
                let legacy_context = FsfsRuntime::load_explain_session_at_root(&root).unwrap().unwrap();
                assert_eq!(legacy_context.query, query);
                assert!(legacy_context.complete_generation.is_none());
                assert!(search.try_load_search_payload_cache(&key, legacy_fingerprint).unwrap().is_some());

                let mut explanation = Vec::new();
                let explained = explain.run_complete_generation_explain_with_writer(&cx, &root, &mut explanation).await;
                let warm = retained.runtime.try_load_search_payload_cache(&key, fingerprint).unwrap().is_some();
                assert!(explained.is_ok() && warm,
                    "late legacy writes must preserve the selected generation's explanation and cache: explain={explained:?}, warm={warm}");

                let saved_pointer = parent.path().join("published-pointer");
                fs::rename(&pointer, &saved_pointer).unwrap();
                for corrupt in [false, true] {
                    if corrupt {
                        fs::write(&pointer, "damaged selection").unwrap();
                    }
                    assert!(search.run_mode_with_complete_generations(
                        &cx, super::super::super::InterfaceMode::Cli, None, false,
                    ).await.is_err());
                }
                fs::rename(&pointer, parent.path().join("damaged-pointer")).unwrap();
                fs::rename(saved_pointer, pointer).unwrap();
                assert_eq!(store.active(&cx).unwrap(), Some(migrated));
            });
        }

        #[test]
        fn an_mtime_only_change_keeps_vectors_and_records_the_new_revision() {
            run_test_with_cx(|cx| async move {
                let parent = tempfile::tempdir().unwrap();
                let (_, source, root) = fixture(parent.path(), 2);
                assert_index_calls(&run_counted_legacy(&cx, parent.path(), "index").await, 2, 2);

                let path = source.join("doc-0.md");
                let before_modified = fs::metadata(&path).unwrap().modified().unwrap();
                let before_revision = FsfsRuntime::read_matching_manifest_generation(&root)
                    .unwrap()
                    .unwrap()["doc-0.md"]
                    .revision;
                let touched_modified = before_modified + std::time::Duration::from_secs(60);
                File::options()
                    .write(true)
                    .open(&path)
                    .unwrap()
                    .set_times(std::fs::FileTimes::new().set_modified(touched_modified))
                    .unwrap();
                let expected_revision = i64::try_from(super::super::super::system_time_to_ms(
                    fs::metadata(&path).unwrap().modified().unwrap(),
                ))
                .unwrap();
                assert!(expected_revision > before_revision);

                let touched = run_counted_legacy(&cx, parent.path(), "index").await;
                assert_index_calls(&touched, 0, 0);
                assert_eq!(touched["indexed_files"], 2);
                let after_revision = FsfsRuntime::read_matching_manifest_generation(&root)
                    .unwrap()
                    .unwrap()["doc-0.md"]
                    .revision;
                assert_eq!(after_revision, expected_revision);

                fs::write(&path, "sharedtoken edited after touch").unwrap();
                let edited = run_counted_legacy(&cx, parent.path(), "index").await;
                assert_index_calls(&edited, 1, 1);
            });
        }

        #[test]
        fn completed_legacy_reuse_revalidates_configuration_and_independent_producers() {
            run_test_with_cx(|cx| async move {
                let parent = tempfile::tempdir().unwrap();
                fixture(parent.path(), 2);
                for (operation, fast, quality) in [
                    ("index", 2, 2),
                    ("config_drift", 2, 2),
                    ("config_drift", 0, 0),
                    ("index", 2, 2),
                    ("quality_drift", 0, 2),
                    ("index", 0, 2),
                    ("fast_drift", 2, 2),
                    ("fast_drift", 0, 0),
                ] {
                    let report = run_counted_legacy(&cx, parent.path(), operation).await;
                    assert_index_calls(&report, fast, quality);
                }
            });
        }

        #[test]
        fn completed_legacy_reuse_rejects_mutated_artifacts_and_input_evidence() {
            run_test_with_cx(|cx| async move {
                for mutation in [
                    "vector",
                    "lexical",
                    "lexical_ghost",
                    "receipt",
                    "malformed",
                    "version",
                    "executable",
                ] {
                    let parent = tempfile::tempdir().unwrap();
                    let (_, source, root) = fixture(parent.path(), 2);
                    assert_index_calls(
                        &run_counted_legacy(&cx, parent.path(), "index").await,
                        2,
                        2,
                    );
                    let evidence_path = root.join(LEGACY_RECEIPT_FILE);
                    match mutation {
                        "vector" => {
                            let mut index = frankensearch_index::VectorIndex::open(
                                &root.join(super::super::super::FSFS_VECTOR_INDEX_FILE),
                            )
                            .unwrap();
                            index.soft_delete_batch(&["doc-0.md"]).unwrap();
                        }
                        "lexical" | "lexical_ghost" => {
                            let lexical = FsfsRuntime::resolve_lexical_engine(&root)
                                .unwrap()
                                .engine_dir()
                                .unwrap();
                            let index = frankensearch_quill::QuillIndex::create(
                                &cx,
                                lexical,
                                frankensearch_quill::QuillConfig::default(),
                            )
                            .await
                            .unwrap();
                            if mutation == "lexical" {
                                // Rewrite a live row: remove it before adding
                                // different stored content under the same id.
                                assert!(index.delete_document(&cx, "doc-0.md").await.unwrap());
                                index.commit(&cx).await.unwrap();
                            }
                            index
                                .index_document(
                                    &cx,
                                    &frankensearch_core::IndexableDocument::new(
                                        if mutation == "lexical_ghost" {
                                            "ghost.md"
                                        } else {
                                            "doc-0.md"
                                        },
                                        "sharedtoken different stored lexical content",
                                    ),
                                )
                                .await
                                .unwrap();
                            index.commit(&cx).await.unwrap();
                        }
                        "malformed" => fs::write(&evidence_path, b"{truncated").unwrap(),
                        _ => {
                            let mut evidence: LegacyReuseReceipt =
                                read_json(&cx, &evidence_path).unwrap();
                            match mutation {
                                "receipt" => {
                                    let path = source.join("doc-0.md");
                                    let modified = fs::metadata(&path).unwrap().modified().unwrap();
                                    let replacement = b"sharedtoken revision 0";
                                    fs::write(&path, replacement).unwrap();
                                    File::options()
                                        .write(true)
                                        .open(&path)
                                        .unwrap()
                                        .set_times(std::fs::FileTimes::new().set_modified(modified))
                                        .unwrap();
                                    evidence
                                        .receipt
                                        .checkpoint
                                        .files
                                        .get_mut("doc-0.md")
                                        .unwrap()
                                        .content_hash_hex = content_sha256_hex(replacement);
                                }
                                "version" => evidence.version += 1,
                                "executable" => {
                                    evidence.receipt.executable_sha256 = Some("0".repeat(64));
                                    // Even a self-consistent artifact witness cannot
                                    // grant reuse under another compiled producer.
                                    evidence.state_sha256 =
                                        legacy_state_digest(&cx, &root, &evidence.receipt).unwrap();
                                }
                                _ => unreachable!(),
                            }
                            fs::write(&evidence_path, serde_json::to_vec(&evidence).unwrap())
                                .unwrap();
                        }
                    }
                    let rebuilt = run_counted_legacy(&cx, parent.path(), "index").await;
                    assert_index_calls(&rebuilt, 2, 2);
                    let warm = run_counted_legacy(&cx, parent.path(), "index").await;
                    assert_index_calls(&warm, 0, 0);
                }
            });
        }

        #[test]
        fn completed_legacy_force_removes_uncheckpointed_lexical_rows() {
            run_test_with_cx(|cx| async move {
                let parent = tempfile::tempdir().unwrap();
                let (_, _, root) = fixture(parent.path(), 2);
                run_counted_legacy(&cx, parent.path(), "index").await;
                let lexical = FsfsRuntime::resolve_lexical_engine(&root)
                    .unwrap()
                    .engine_dir()
                    .unwrap();
                let index = frankensearch_quill::QuillIndex::create(
                    &cx,
                    lexical,
                    frankensearch_quill::QuillConfig::default(),
                )
                .await
                .unwrap();
                index
                    .index_document(
                        &cx,
                        &frankensearch_core::IndexableDocument::new(
                            "ghost.md",
                            "sharedtoken ghost",
                        ),
                    )
                    .await
                    .unwrap();
                index.commit(&cx).await.unwrap();
                assert_eq!(
                    index.search_results(&cx, "sharedtoken", 20).unwrap().len(),
                    3
                );
                drop(index);
                let evidence: LegacyReuseReceipt =
                    read_json(&cx, &root.join(LEGACY_RECEIPT_FILE)).unwrap();
                let mut interrupted = evidence.receipt.checkpoint;
                interrupted.artifacts_durable = false;
                write_indexing_checkpoint(&root, &interrupted).unwrap();
                assert_index_calls(&run_counted_legacy(&cx, parent.path(), "force").await, 2, 2);
            });
        }

        /// Use fresh producer instances for each run. The execution helper's
        /// restart suite independently proves the cross-process boundary; these
        /// controls exercise both tiers and the final, previously omitted batch.
        async fn run_counted(cx: &Cx, parent: &Path, operation: &str) -> serde_json::Value {
            let (mut runtime, source, root) = fixture(parent, 0);
            let compatible_operation = operation.strip_prefix("compatible-");
            if compatible_operation.is_some() {
                runtime = runtime.with_contract_upgrade_reuse(true);
            }
            let operation = compatible_operation.unwrap_or(operation);
            runtime.config.search.fast_only = false;
            runtime.config.search.quality_timeout_ms = 5_000;
            "all-minilm-l6-v2".clone_into(&mut runtime.config.indexing.quality_model);
            if operation == "query_tuning" {
                runtime.config.search.default_limit = 1;
                runtime.config.search.explain = true;
                runtime.config.search.rerank = true;
                runtime.config.search.quality_weight = 0.25;
                runtime.config.search.rrf_k = 30.0;
                runtime.config.search.quality_timeout_ms = 10_000;
                runtime.config.search.rerank_timeout_ms = 5_000;
            }
            runtime.cli_input.full_reindex = operation == "force";
            let fast = Arc::new(CountingEmbedder::new(
                "reuse-fast",
                4,
                operation == "fast_drift",
            ));
            let quality = Arc::new(CountingEmbedder::new(
                "reuse-quality",
                6,
                operation == "quality_drift",
            ));
            let _restore = RestoreEmbedders::install(fast.clone(), quality.clone());
            let generation = if operation == "append" {
                let input = parent.join("append.jsonl");
                fs::write(
                    &input,
                    "{\"id\":\"doc-0.md\",\"text\":\"appended replacement body\"}\n",
                )
                .unwrap();
                runtime.cli_input.command = CliCommand::AppendBatch;
                runtime.cli_input.input_file = Some(input);
                let (publication, count) =
                    runtime.append_retained_generation(cx, &root).await.unwrap();
                assert_eq!(count, 1);
                let Some(GenerationPublication::Durable(generation)) = publication else {
                    panic!("append must publish durably"); // ubs:ignore — cfg(test) assertion.
                };
                generation
            } else if operation == "compact" {
                runtime.cli_input.command = CliCommand::Compact;
                let store = CompleteGenerationStore::open(cx, &root).unwrap();
                let predecessor = store.active(cx).unwrap().unwrap();
                let allocations = fs::read_dir(root.join("generations")).unwrap().count();
                let (publication, stats) = runtime
                    .compact_retained_generation(cx, &root)
                    .await
                    .unwrap();
                match publication {
                    Some(GenerationPublication::Durable(generation)) => generation,
                    None => {
                        assert_eq!(stats["already_compacted"], true);
                        assert_eq!(store.active(cx).unwrap(), Some(predecessor.clone()));
                        assert_eq!(
                            fs::read_dir(root.join("generations")).unwrap().count(),
                            allocations,
                            "no-op compaction must not allocate a successor"
                        );
                        predecessor
                    }
                    Some(_) => panic!("compaction must publish durably"),
                }
            } else if operation == "delete" {
                runtime.cli_input.command = CliCommand::Delete;
                runtime.cli_input.delete_ids = vec!["doc-0.md".to_owned()];
                let (publication, count) =
                    runtime.delete_retained_generation(cx, &root).await.unwrap();
                assert_eq!(count, 1);
                let Some(GenerationPublication::Durable(generation)) = publication else {
                    panic!("deletion must publish durably");
                };
                generation
            } else {
                publish(&runtime, cx, &root).await
            };
            let report = serde_json::json!({
                "generation": generation.id(),
                "fast_documents": fast.counts.documents.load(Ordering::SeqCst),
                "quality_documents": quality.counts.documents.load(Ordering::SeqCst),
                "fast_probes": fast.counts.probes.load(Ordering::SeqCst),
                "quality_probes": quality.counts.probes.load(Ordering::SeqCst),
                "fast_identity": fast.identity.fingerprint(),
                "quality_identity": quality.identity.fingerprint(),
                "checkpoint_present": generation.path().join(FSFS_CHECKPOINT_FILE).exists(),
                "receipt_present": generation.path().join(RECEIPT_FILE).exists(),
            });
            if operation != "append" {
                for (relative, producer) in [
                    (super::super::super::FSFS_VECTOR_INDEX_FILE, fast.as_ref()),
                    (
                        super::super::super::FSFS_VECTOR_QUALITY_INDEX_FILE,
                        quality.as_ref(),
                    ),
                ] {
                    let index = frankensearch_index::VectorIndex::open_read_only(
                        &generation.path().join(relative),
                    )
                    .unwrap();
                    assert_eq!(index.embedder_revision(), producer.identity.fingerprint());
                    if operation == "delete" {
                        assert_eq!(
                            index.live_doc_ids().unwrap(),
                            std::collections::HashSet::from(["doc-1.md".to_owned()])
                        );
                    } else {
                        assert_eq!(index.live_doc_ids().unwrap().len(), 2);
                    }
                    for row in 0..index.record_count() {
                        let text =
                            fs::read_to_string(source.join(index.doc_id_at(row).unwrap())).unwrap();
                        let expected =
                            producer.vector(&DefaultCanonicalizer::default().canonicalize(&text));
                        assert_eq!(index.vector_at_f32(row).unwrap(), expected);
                    }
                }
                let mut reader = runtime.open_retained_search(cx, &root).await.unwrap();
                let phases = reader.search(cx, "sharedtoken", 10).await.unwrap();
                assert_eq!(
                    phases.last().unwrap().hits.len(),
                    if operation == "delete" { 1 } else { 2 }
                );
            }
            report
        }

        #[test]
        fn completed_two_tier_compaction_preserves_warm_inputs() {
            run_test_with_cx(|cx| async move {
                let parent = tempfile::tempdir().unwrap();
                let (_, source, _) = fixture(parent.path(), 2);
                assert_index_calls(&run_counted(&cx, parent.path(), "index").await, 2, 2);
                let unchanged = run_counted(&cx, parent.path(), "index").await;
                assert_index_calls(&unchanged, 0, 0);
                let compact = run_counted(&cx, parent.path(), "compact").await;
                assert_eq!(compact["generation"], unchanged["generation"]);
                assert_eq!(compact["fast_documents"], 0);
                assert_eq!(compact["quality_documents"], 0);
                assert_eq!(compact["fast_probes"], 0);
                assert_eq!(compact["quality_probes"], 0);
                assert_eq!(
                    compact["checkpoint_present"],
                    unchanged["checkpoint_present"]
                );
                assert_eq!(compact["receipt_present"], true);
                assert_index_calls(&run_counted(&cx, parent.path(), "index").await, 0, 0);
                fs::write(
                    source.join("doc-0.md"),
                    "sharedtoken changed after compaction",
                )
                .unwrap();
                assert_index_calls(&run_counted(&cx, parent.path(), "index").await, 1, 1);
            });
        }

        #[test]
        fn completed_two_tier_deletion_preserves_only_surviving_warm_inputs() {
            run_test_with_cx(|cx| async move {
                let parent = tempfile::tempdir().unwrap();
                fixture(parent.path(), 2);
                assert_index_calls(&run_counted(&cx, parent.path(), "index").await, 2, 2);
                let deleted = run_counted(&cx, parent.path(), "delete").await;
                assert_eq!(deleted["fast_documents"], 0);
                assert_eq!(deleted["quality_documents"], 0);
                assert_eq!(deleted["fast_probes"], 0);
                assert_eq!(deleted["quality_probes"], 0);
                assert_eq!(deleted["checkpoint_present"], false);
                assert_eq!(deleted["receipt_present"], true);
                // Deletion leaves the source intact. Only that removed row
                // needs inference when a later source index restores it.
                assert_index_calls(&run_counted(&cx, parent.path(), "index").await, 1, 1);
                assert_index_calls(&run_counted(&cx, parent.path(), "index").await, 0, 0);
            });
        }

        #[test]
        fn query_policy_tuning_reuses_both_layouts_without_hiding_source_changes() {
            run_test_with_cx(|cx| async move {
                for retained in [false, true] {
                    let parent = tempfile::tempdir().unwrap();
                    let (_, source, _) = fixture(parent.path(), 2);
                    let run = |operation: &'static str| {
                        let cx = &cx;
                        let parent = parent.path();
                        async move {
                            if retained {
                                run_counted(cx, parent, operation).await
                            } else {
                                run_counted_legacy(cx, parent, operation).await
                            }
                        }
                    };
                    assert_index_calls(&run("index").await, 2, 2);
                    assert_index_calls(&run("query_tuning").await, 0, 0);
                    assert_index_calls(&run("index").await, 0, 0);
                    fs::write(
                        source.join("doc-0.md"),
                        "sharedtoken changed after query tuning",
                    )
                    .unwrap();
                    assert_index_calls(&run("query_tuning").await, 1, 1);
                    assert_index_calls(&run("force").await, 2, 2);
                }
            });
        }

        #[test]
        fn completed_two_tier_final_batch_reuses_and_force_recomputes_all_inputs() {
            run_test_with_cx(|cx| async move {
                let parent = tempfile::tempdir().unwrap();
                let (_, source, _) = fixture(parent.path(), 2);
                let first = run_counted(&cx, parent.path(), "index").await;
                assert_index_calls(&first, 2, 2);
                let unchanged = run_counted(&cx, parent.path(), "index").await;
                assert_index_calls(&unchanged, 0, 0);
                assert_ne!(
                    first["generation"], unchanged["generation"],
                    "reuse still publishes an isolated successor"
                );
                let forced = run_counted(&cx, parent.path(), "force").await;
                assert_index_calls(&forced, 2, 2);

                let path = source.join("doc-0.md");
                let before = fs::metadata(&path).unwrap();
                fs::write(&path, "sharedtoken revision 0").unwrap();
                File::options()
                    .write(true)
                    .open(&path)
                    .unwrap()
                    .set_times(std::fs::FileTimes::new().set_modified(before.modified().unwrap()))
                    .unwrap();
                assert_eq!(fs::metadata(&path).unwrap().len(), before.len());
                assert_eq!(
                    fs::metadata(&path).unwrap().modified().unwrap(),
                    before.modified().unwrap()
                );
                let changed = run_counted(&cx, parent.path(), "index").await;
                assert_index_calls(&changed, 1, 1);
                let warm = run_counted(&cx, parent.path(), "index").await;
                assert_index_calls(&warm, 0, 0);
            });
        }

        #[test]
        fn compatible_two_tier_build_skips_all_inference_only_for_unchanged_inputs() {
            run_test_with_cx(|cx| async move {
                let parent = tempfile::tempdir().unwrap();
                let (_, source, _) = fixture(parent.path(), 2);
                let run = |operation| run_counted(&cx, parent.path(), operation);
                let cold = run("compatible-index").await;
                assert_index_calls(&cold, 2, 2);
                let warm = run("compatible-index").await;
                assert_eq!(warm["fast_documents"], 0);
                assert_eq!(warm["quality_documents"], 0);
                assert_eq!(warm["fast_probes"], 0);
                assert_eq!(warm["quality_probes"], 0);
                assert_ne!(cold["generation"], warm["generation"]);
                assert_index_calls(&run("index").await, 0, 0);

                let changed = source.join("doc-0.md");
                let modified = fs::metadata(&changed).unwrap().modified().unwrap();
                fs::write(&changed, "sharedtoken revision 0").unwrap();
                File::options()
                    .write(true)
                    .open(&changed)
                    .unwrap()
                    .set_times(std::fs::FileTimes::new().set_modified(modified))
                    .unwrap();
                assert_index_calls(&run("compatible-index").await, 1, 1);
                assert_index_calls(&run("compatible-force").await, 2, 2);
                let drift = run("compatible-quality_drift").await;
                assert_index_calls(&drift, 0, 2);
            });
        }

        #[cfg(feature = "semantic-support")]
        #[test]
        fn ordinary_quality_only_index_reuses_only_its_own_primary_topology() {
            run_test_with_cx(|cx| async move {
                let parent = tempfile::tempdir().unwrap();
                let (mut runtime, source, root) = fixture(parent.path(), 2);
                runtime.config.search.fast_only = false;
                "unused-invalid-fast-producer".clone_into(&mut runtime.config.indexing.fast_model);
                "all-minilm-l6-v2".clone_into(&mut runtime.config.indexing.quality_model);
                let mut input = runtime.cli_input.clone();
                input.quality_only = true;
                let runtime = runtime.with_cli_input(input);
                let fast = Arc::new(CountingEmbedder::new("reuse-fast", 4, false));
                let quality = Arc::new(CountingEmbedder::new("reuse-quality", 6, false));
                let _restore = RestoreEmbedders::install(fast.clone(), quality.clone());

                let first = publish(&runtime, &cx, &root).await;
                assert!(
                    !first
                        .path()
                        .join(super::super::super::FSFS_VECTOR_INDEX_FILE)
                        .exists()
                );
                assert!(
                    first
                        .path()
                        .join(super::super::super::FSFS_VECTOR_QUALITY_INDEX_FILE)
                        .is_file()
                );
                assert_eq!(quality.counts.documents.load(Ordering::SeqCst), 2);
                assert_eq!(quality.counts.probes.load(Ordering::SeqCst), 1);
                assert_eq!(fast.counts.documents.load(Ordering::SeqCst), 0);
                assert_eq!(fast.counts.probes.load(Ordering::SeqCst), 0);
                let mut receipt: ReuseReceipt =
                    read_json(&cx, &first.path().join(RECEIPT_FILE)).unwrap();
                assert!(compatible_receipt(&runtime, &receipt).unwrap());
                let mut fast_input = runtime.cli_input.clone();
                fast_input.quality_only = false;
                let fast_primary = runtime.clone().with_cli_input(fast_input);
                assert!(!compatible_receipt(&fast_primary, &receipt).unwrap());
                receipt.indexing_contract_sha256 =
                    Some(indexing_contract_digest(&fast_primary).unwrap());
                assert!(!compatible_receipt(&runtime, &receipt).unwrap());
                receipt.indexing_contract_sha256 = None;
                assert!(!compatible_receipt(&runtime, &receipt).unwrap());
                let contract_upgrade = runtime.clone().with_contract_upgrade_reuse(true);
                assert!(!compatible_receipt(&contract_upgrade, &receipt).unwrap());

                quality.counts.documents.store(0, Ordering::SeqCst);
                quality.counts.probes.store(0, Ordering::SeqCst);
                let second = publish(&runtime, &cx, &root).await;
                assert_ne!(first.id(), second.id());
                assert_eq!(quality.counts.documents.load(Ordering::SeqCst), 0);
                assert_eq!(quality.counts.probes.load(Ordering::SeqCst), 1);
                assert_eq!(fast.counts.probes.load(Ordering::SeqCst), 0);

                fs::write(
                    source.join("doc-0.md"),
                    "sharedtoken changed quality source",
                )
                .unwrap();
                publish(&runtime, &cx, &root).await;
                assert_eq!(quality.counts.documents.load(Ordering::SeqCst), 1);
                assert_eq!(fast.counts.documents.load(Ordering::SeqCst), 0);
                quality.counts.documents.store(0, Ordering::SeqCst);
                let mut forced = runtime;
                forced.cli_input.full_reindex = true;
                publish(&forced, &cx, &root).await;
                assert_eq!(quality.counts.documents.load(Ordering::SeqCst), 2);
            });
        }

        #[cfg(feature = "semantic-support")]
        #[test]
        fn ordinary_quality_only_index_admits_required_model_before_creating_store() {
            run_test_with_cx(|cx| async move {
                let parent = tempfile::tempdir().unwrap();
                let (mut runtime, _, root) = fixture(parent.path(), 0);
                runtime.config.search.fast_only = false;
                "unused-invalid-fast-producer".clone_into(&mut runtime.config.indexing.fast_model);
                "all-minilm-l6-v2".clone_into(&mut runtime.config.indexing.quality_model);
                let mut input = runtime.cli_input.clone();
                input.quality_only = true;
                let runtime = runtime.with_cli_input(input);
                let fast = Arc::new(CountingEmbedder::new("reuse-fast", 4, false));
                let quality = Arc::new(CountingEmbedder::new("reuse-quality", 6, false));
                let _restore = RestoreEmbedders::install(fast.clone(), quality.clone());
                super::super::super::set_test_quality_embedder(None);
                assert!(matches!(
                    runtime.rebuild_retained_generation(&cx, &root).await,
                    Err(SearchError::EmbedderUnavailable { .. })
                ));
                assert!(!root.exists());
                assert_eq!(fast.counts.probes.load(Ordering::SeqCst), 0);

                super::super::super::set_test_quality_embedder(Some(quality.clone()));
                let empty = publish(&runtime, &cx, &root).await;
                assert!(
                    !empty
                        .path()
                        .join(super::super::super::FSFS_VECTOR_INDEX_FILE)
                        .exists()
                );
                let vectors = frankensearch_index::VectorIndex::open_read_only(
                    &empty
                        .path()
                        .join(super::super::super::FSFS_VECTOR_QUALITY_INDEX_FILE),
                )
                .unwrap();
                assert_eq!(vectors.record_count(), 0);
                assert_eq!(quality.counts.documents.load(Ordering::SeqCst), 0);
                assert_eq!(quality.counts.probes.load(Ordering::SeqCst), 1);
                assert_eq!(fast.counts.probes.load(Ordering::SeqCst), 0);
            });
        }

        #[test]
        fn independent_producer_drift_and_append_invalidate_only_incompatible_reuse() {
            run_test_with_cx(|cx| async move {
                let parent = tempfile::tempdir().unwrap();
                fixture(parent.path(), 2);
                let first = run_counted(&cx, parent.path(), "index").await;
                let quality_changed = run_counted(&cx, parent.path(), "quality_drift").await;
                assert_index_calls(&quality_changed, 0, 2);
                assert_eq!(first["fast_identity"], quality_changed["fast_identity"]);
                assert_ne!(
                    first["quality_identity"],
                    quality_changed["quality_identity"]
                );
                // Return to the original quality producer, then change only fast.
                let restored = run_counted(&cx, parent.path(), "index").await;
                assert_index_calls(&restored, 0, 2);
                let fast_changed = run_counted(&cx, parent.path(), "fast_drift").await;
                assert_index_calls(&fast_changed, 2, 2);
                assert_ne!(restored["fast_identity"], fast_changed["fast_identity"]);
                assert_eq!(
                    restored["quality_identity"],
                    fast_changed["quality_identity"]
                );
                let restored = run_counted(&cx, parent.path(), "index").await;
                assert_index_calls(&restored, 2, 2);
                let appended = run_counted(&cx, parent.path(), "append").await;
                assert_eq!(appended["fast_documents"], 1);
                assert_eq!(appended["quality_documents"], 1);
                assert_eq!(
                    appended["receipt_present"], true,
                    "untouched rows retain their authenticated source evidence"
                );
                let rebuilt = run_counted(&cx, parent.path(), "index").await;
                assert_index_calls(&rebuilt, 1, 1);
                let reused = run_counted(&cx, parent.path(), "index").await;
                assert_index_calls(&reused, 0, 0);
            });
        }
    }

    async fn publish(runtime: &FsfsRuntime, cx: &Cx, root: &Path) -> PublishedGeneration {
        match runtime.rebuild_retained_generation(cx, root).await.unwrap() {
            GenerationPublication::Durable(generation) => generation,
            other @ GenerationPublication::VisibleButDurabilityUncertain { .. } => {
                panic!("expected durable publication: {other:?}") // ubs:ignore — cfg(test) assertion.
            }
        }
    }

    fn candidate(runtime: &FsfsRuntime, path: &Path) -> FsfsRuntime {
        let mut input = runtime.cli_input.clone();
        input.index_dir = Some(path.to_path_buf());
        runtime.clone().with_cli_input(input)
    }

    fn publish_receipt_variant(
        cx: &Cx,
        runtime: &FsfsRuntime,
        root: &Path,
        receipt_bytes: Option<&[u8]>,
    ) -> PublishedGeneration {
        let store = CompleteGenerationStore::open(cx, root).unwrap();
        let build = store.begin(cx).unwrap();
        let next = candidate(runtime, build.path());
        copy_selected_generation(cx, &next, &store, build.path()).unwrap();
        if let Some(bytes) = receipt_bytes {
            fs::write(build.path().join(RECEIPT_FILE), bytes).unwrap();
        }
        // The fixture deliberately seals an unusable optimization receipt in
        // an otherwise valid generation. It never tampers with a sealed bundle.
        let publication = build
            .publish(cx, |_, path| {
                FsfsRuntime::validate_search_generation_at_root(path, SearchExecutionMode::Full)
            })
            .unwrap();
        let GenerationPublication::Durable(generation) = publication else {
            panic!("fixture publication must be durable"); // ubs:ignore — cfg(test) assertion.
        };
        generation
    }

    #[test]
    fn missing_or_unsupported_receipts_start_cold_and_malformed_receipts_refuse() {
        run_test_with_cx(|cx| async move {
            for (encoded, malformed) in [
                (None, false),
                (
                    Some(&b"{\"version\":1,\"session\":\"historical\"}"[..]),
                    false,
                ),
                (Some(&b"{\"version\":3}"[..]), false),
                (Some(&b"not json"[..]), true),
                (Some(&b"{\"version\":2}"[..]), true),
            ] {
                let parent = tempfile::tempdir().unwrap();
                let (runtime, _, root) = fixture(parent.path(), 2);
                publish(&runtime, &cx, &root).await;
                let selected = publish_receipt_variant(&cx, &runtime, &root, encoded);
                let store = CompleteGenerationStore::open(&cx, &root).unwrap();
                let build = store.begin(&cx).unwrap();
                let next = candidate(&runtime, build.path());
                let result = seed_candidate(&cx, &next, &store, build.path());
                if malformed {
                    assert!(
                        result.is_err(),
                        "invalid current evidence must not be accepted"
                    );
                } else {
                    assert_eq!(
                        result.unwrap(),
                        None,
                        "unsupported evidence grants no reuse"
                    );
                }
                assert_eq!(fs::read_dir(build.path()).unwrap().count(), 0);
                assert_eq!(store.active(&cx).unwrap(), Some(selected));
            }
        });
    }

    #[test]
    fn cancelled_reuse_and_existing_interruption_checkpoint_never_get_overwritten() {
        run_test_with_cx(|cx| async move {
            let parent = tempfile::tempdir().unwrap();
            let (runtime, _, root) = fixture(parent.path(), 2);
            let selected = publish(&runtime, &cx, &root).await;
            let store = CompleteGenerationStore::open(&cx, &root).unwrap();
            let build = store.begin(&cx).unwrap();
            let next = candidate(&runtime, build.path());
            cx.set_cancel_requested(true);
            assert!(matches!(
                seed_candidate(&cx, &next, &store, build.path()),
                Err(SearchError::Cancelled { .. }),
            ));
            assert_eq!(fs::read_dir(build.path()).unwrap().count(), 0);
            cx.set_cancel_requested(false);
            let checkpoint = build.path().join(FSFS_CHECKPOINT_FILE);
            fs::write(&checkpoint, b"existing interrupted work").unwrap();
            assert!(seed_candidate(&cx, &next, &store, build.path()).is_err());
            assert_eq!(fs::read(&checkpoint).unwrap(), b"existing interrupted work");
            assert_eq!(fs::read_dir(build.path()).unwrap().count(), 1);
            assert_eq!(store.active(&cx).unwrap(), Some(selected));
        });
    }

    #[test]
    fn completed_input_evidence_covers_the_final_uncheckpointed_batch() {
        run_test_with_cx(|cx| async move {
            let parent = tempfile::tempdir().unwrap();
            let (runtime, _, root) = fixture(parent.path(), 2);
            let generation = publish(&runtime, &cx, &root).await;
            let receipt: ReuseReceipt =
                read_json(&cx, &generation.path().join(RECEIPT_FILE)).unwrap();
            assert_eq!(receipt.checkpoint.files.len(), 2);
            assert_eq!(
                receipt
                    .checkpoint
                    .files
                    .values()
                    .filter(|entry| proven(entry))
                    .count(),
                2
            );
            for (key, entry) in &receipt.checkpoint.files {
                assert_eq!(
                    entry.content_hash_hex,
                    content_sha256_hex(
                        &fs::read(Path::new(&receipt.checkpoint.target_root).join(key),).unwrap()
                    )
                );
                assert!(entry.semantic_indexed);
                assert!(entry.lexical_indexed);
            }
            assert!(!generation.path().join(FSFS_CHECKPOINT_FILE).exists());
            assert!(
                FsfsRuntime::read_checkpoint_manifest_generation(
                    generation.path(),
                    &receipt.checkpoint
                )
                .unwrap()
                .is_some()
            );
        });
    }

    #[test]
    fn reuse_seed_rebases_checkpoint_without_mutating_retained_generation() {
        run_test_with_cx(|cx| async move {
            let parent = tempfile::tempdir().unwrap();
            let (runtime, _, root) = fixture(parent.path(), 4);
            let predecessor = publish(&runtime, &cx, &root).await;
            let store = CompleteGenerationStore::open(&cx, &root).unwrap();
            let build = store.begin(&cx).unwrap();
            let next = candidate(&runtime, build.path());
            assert_eq!(
                seed_candidate(&cx, &next, &store, build.path()).unwrap(),
                Some((ReceiptSeed::CompleteGeneration, 4))
            );
            let checkpoint: IndexingCheckpoint =
                read_json(&cx, &build.path().join(FSFS_CHECKPOINT_FILE)).unwrap();
            assert_eq!(checkpoint.index_root, build.path().display().to_string());
            assert!(
                FsfsRuntime::read_checkpoint_manifest_generation(build.path(), &checkpoint)
                    .unwrap()
                    .is_some()
            );
            assert!(!build.path().join(COMPLETE_GENERATION_MANIFEST).exists());
            assert!(!build.path().join(RECEIPT_FILE).exists());
            assert_eq!(store.active(&cx).unwrap(), Some(predecessor.clone()));
            assert_eq!(
                FsfsRuntime::read_index_sentinel(predecessor.path())
                    .unwrap()
                    .unwrap()
                    .index_root,
                predecessor.path().display().to_string()
            );
        });
    }

    #[test]
    fn receipt_requires_matching_execution_configuration_and_source_and_full_bypasses_it() {
        run_test_with_cx(|cx| async move {
            let parent = tempfile::tempdir().unwrap();
            let (runtime, _, root) = fixture(parent.path(), 4);
            let predecessor = publish(&runtime, &cx, &root).await;
            let mut receipt: ReuseReceipt =
                read_json(&cx, &predecessor.path().join(RECEIPT_FILE)).unwrap();
            assert!(compatible_receipt(&runtime, &receipt).unwrap());
            let executable = receipt.executable_sha256.clone();
            if let Some(digest) = receipt.executable_sha256.as_mut() {
                digest.push('x');
            } else {
                receipt.session.push('x');
            }
            assert!(!compatible_receipt(&runtime, &receipt).unwrap());
            receipt.executable_sha256 = executable;
            session_id().unwrap().clone_into(&mut receipt.session);
            receipt.configuration_sha256.push('x');
            assert!(!compatible_receipt(&runtime, &receipt).unwrap());
            receipt.configuration_sha256 = configuration_digest(&runtime).unwrap();
            // Watching afterwards indexes nothing differently; a setting that
            // changes what is indexed still refuses the receipt.
            let mut watching = runtime.clone();
            watching.config.indexing.watch_mode = !runtime.config.indexing.watch_mode;
            assert!(compatible_receipt(&watching, &receipt).unwrap());
            let mut rewindowed = runtime.clone();
            rewindowed.config.indexing.fast_window_max_per_file += 1;
            assert!(!compatible_receipt(&rewindowed, &receipt).unwrap());
            receipt.checkpoint.target_root.push('x');
            assert!(!compatible_receipt(&runtime, &receipt).unwrap());
            let store = CompleteGenerationStore::open(&cx, &root).unwrap();
            let build = store.begin(&cx).unwrap();
            let mut next = candidate(&runtime, build.path());
            next.cli_input.full_reindex = true;
            assert_eq!(
                seed_candidate(&cx, &next, &store, build.path()).unwrap(),
                None
            );
            assert_eq!(fs::read_dir(build.path()).unwrap().count(), 0);
            assert_eq!(store.active(&cx).unwrap(), Some(predecessor));
        });
    }

    #[test]
    fn execution_scope_never_downgrades_and_old_receipts_are_cold_not_corrupt() {
        run_test_with_cx(|cx| async move {
            let parent = tempfile::tempdir().unwrap();
            let (runtime, _, root) = fixture(parent.path(), 4);
            let predecessor = publish(&runtime, &cx, &root).await;
            let mut receipt: ReuseReceipt =
                read_json(&cx, &predecessor.path().join(RECEIPT_FILE)).unwrap();
            let digest = "a".repeat(64);
            receipt.executable_sha256 = Some(digest.clone());
            assert!(compatible_execution(
                &receipt,
                Some(&digest),
                "another process"
            ));
            assert!(!compatible_execution(
                &receipt,
                Some(&"b".repeat(64)),
                &receipt.session
            ));
            assert!(!compatible_execution(&receipt, None, &receipt.session));
            receipt.executable_sha256 = None;
            assert!(compatible_execution(&receipt, None, &receipt.session));
            assert!(!compatible_execution(&receipt, None, "another process"));
            assert!(!compatible_execution(
                &receipt,
                Some(&digest),
                &receipt.session
            ));
            receipt.version = 1;
            let legacy = serde_json::to_vec(&receipt).unwrap();
            let decoded: ReuseReceipt = serde_json::from_slice(&legacy).unwrap();
            assert!(decoded.executable_sha256.is_none());
            assert!(!compatible_receipt(&runtime, &decoded).unwrap());
            assert_eq!(
                CompleteGenerationStore::open(&cx, &root)
                    .unwrap()
                    .active(&cx)
                    .unwrap(),
                Some(predecessor)
            );
        });
    }

    #[test]
    fn upgrade_reuse_runtime_uses_resolved_config_and_keeps_builder_coherent() {
        let mut config = FsfsConfig::default();
        config.indexing.upgrade_reuse = UpgradeReusePolicy::CompatibleContract;
        let runtime = FsfsRuntime::new(config);
        assert!(runtime.contract_upgrade_reuse_enabled());
        let disabled = runtime.with_contract_upgrade_reuse(false);
        assert!(!disabled.contract_upgrade_reuse_enabled());
        assert_eq!(
            disabled.config().indexing.upgrade_reuse,
            UpgradeReusePolicy::SameExecutable
        );
        let enabled = disabled.with_contract_upgrade_reuse(true);
        assert!(enabled.contract_upgrade_reuse_enabled());
        assert_eq!(
            enabled.config().indexing.upgrade_reuse,
            UpgradeReusePolicy::CompatibleContract
        );
    }

    #[test]
    fn contract_upgrade_reuse_admits_changed_executable_when_contract_matches_and_rejects_contract_drift()
     {
        run_test_with_cx(|cx| async move {
            let parent = tempfile::tempdir().unwrap();
            let (runtime, _, root) = fixture(parent.path(), 4);
            let predecessor = publish(&runtime, &cx, &root).await;
            let mut receipt: ReuseReceipt =
                read_json(&cx, &predecessor.path().join(RECEIPT_FILE)).unwrap();
            let expected_contract = indexing_contract_digest(&runtime).unwrap();
            assert_eq!(
                receipt.indexing_contract_sha256.as_deref(),
                Some(expected_contract.as_str())
            );
            assert!(!runtime.contract_upgrade_reuse_enabled());

            // Simulate a binary upgrade: executable_sha256 changes to another valid 64-hex
            // digest while indexing_contract_sha256 and configuration_sha256 remain identical.
            let upgraded_exe = "f".repeat(64);
            receipt.executable_sha256 = Some("a".repeat(64));
            receipt.session = "previous-process-session".to_owned();

            // Strict default rejects changed executable_sha256.
            assert!(!compatible_execution(
                &receipt,
                Some(&upgraded_exe),
                "current-process-session"
            ));
            assert!(!compatible_receipt(&runtime, &receipt).unwrap());

            // Contract-upgrade reuse admits changed executable_sha256 when contract matches.
            assert!(compatible_contract_upgrade_execution(
                &receipt,
                Some(&upgraded_exe),
                "current-process-session",
                &expected_contract
            ));
            let upgrade_runtime = runtime.clone().with_contract_upgrade_reuse(true);
            assert!(upgrade_runtime.contract_upgrade_reuse_enabled());
            if execution::fingerprint().is_some() {
                assert!(compatible_receipt(&upgrade_runtime, &receipt).unwrap());
            }

            // Contract drift or missing executable proof is always rejected even with
            // contract_upgrade_reuse enabled.
            assert!(!compatible_contract_upgrade_execution(
                &receipt,
                Some(&upgraded_exe),
                "current-process-session",
                &"c".repeat(64)
            ));
            assert!(!compatible_contract_upgrade_execution(
                &receipt,
                None,
                "current-process-session",
                &expected_contract
            ));
            receipt.indexing_contract_sha256 = Some("d".repeat(64));
            assert!(!compatible_receipt(&upgrade_runtime, &receipt).unwrap());
            assert!(!compatible_receipt(&runtime, &receipt).unwrap());
        });
    }

    #[test]
    fn source_hash_not_metadata_decides_semantic_reuse() {
        run_test_with_cx(|cx| async move {
            let parent = tempfile::tempdir().unwrap();
            let (runtime, source, root) = fixture(parent.path(), 4);
            let generation = publish(&runtime, &cx, &root).await;
            let receipt: ReuseReceipt =
                read_json(&cx, &generation.path().join(RECEIPT_FILE)).unwrap();
            let (key, entry) = receipt.checkpoint.files.first_key_value().unwrap();
            let manifests = FsfsRuntime::read_matching_manifest_generation(generation.path())
                .unwrap()
                .unwrap();
            let manifest = &manifests[key];
            let path = source.join("doc-0.md");
            let original_modified = fs::metadata(&path).unwrap().modified().unwrap();
            let probe = IndexCandidate {
                file_path: path.clone(),
                file_key: key.clone(),
                byte_len: fs::metadata(&path).unwrap().len(),
                modified_ms: u64::try_from(entry.revision).unwrap(),
                ingestion_class: IngestionClass::FullSemanticLexical,
                follow_symlinks: false,
                observed_stamp: source_stamp(&fs::metadata(&path).unwrap()),
                stamp: None,
            };
            let live_ids = HashSet::from([key.clone()]);
            let classify = |hash: &str| {
                checkpoint_entry_reuse(
                    &receipt.checkpoint,
                    entry,
                    manifest,
                    &probe,
                    hash,
                    &receipt.checkpoint.embedder_id,
                    receipt.checkpoint.embedder_dimension,
                    false,
                    &live_ids,
                )
            };
            assert_eq!(
                classify(&content_sha256_hex(&fs::read(&path).unwrap())),
                CheckpointReuse::Complete
            );
            fs::write(&path, b"changed input document").unwrap();
            File::options()
                .write(true)
                .open(&path)
                .unwrap()
                .set_times(std::fs::FileTimes::new().set_modified(original_modified))
                .unwrap();
            assert_ne!(
                classify(&content_sha256_hex(&fs::read(path).unwrap())),
                CheckpointReuse::Complete
            );
            assert_eq!(
                CompleteGenerationStore::open(&cx, &root)
                    .unwrap()
                    .active(&cx)
                    .unwrap(),
                Some(generation)
            );
        });
    }

    #[test]
    fn seeded_rebuild_reconciles_additions_removals_and_changes_while_old_reader_is_open() {
        run_test_with_cx(|cx| async move {
            let parent = tempfile::tempdir().unwrap();
            let (runtime, source, root) = fixture(parent.path(), 4);
            let first = publish(&runtime, &cx, &root).await;
            let mut pinned = runtime.open_retained_search(&cx, &root).await.unwrap();
            fs::write(
                source.join("doc-0.md"),
                "sharedtoken changed first document",
            )
            .unwrap();
            fs::rename(
                source.join("doc-1.md"),
                parent.path().join("outside-source.md"),
            )
            .unwrap();
            fs::write(source.join("doc-4.md"), "sharedtoken new fourth document").unwrap();
            let second = publish(&runtime, &cx, &root).await;
            assert_ne!(first.id(), second.id());
            assert_eq!(
                pinned
                    .search(&cx, "sharedtoken", 10)
                    .await
                    .unwrap()
                    .last()
                    .unwrap()
                    .hits
                    .len(),
                4
            );
            let mut current = runtime.open_retained_search(&cx, &root).await.unwrap();
            let phases = current.search(&cx, "sharedtoken", 10).await.unwrap();
            let hits = &phases.last().unwrap().hits;
            assert_eq!(hits.len(), 4);
            assert!(hits.iter().any(|hit| hit.path.ends_with("doc-4.md")));
            assert!(!hits.iter().any(|hit| hit.path.ends_with("doc-1.md")));
            assert_eq!(
                CompleteGenerationStore::open(&cx, &root)
                    .unwrap()
                    .active(&cx)
                    .unwrap(),
                Some(second)
            );
            assert!(first.path().is_dir());
        });
    }
}
