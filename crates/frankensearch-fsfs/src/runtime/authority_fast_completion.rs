//! Add a fast tier to one trusted quality-only native authority.
//!
//! Inputs come from retained source. Existing quality vectors, precision and
//! retrieval stay fixed; only fast document inference runs. The admitted full
//! successor is published against the original authority after its recovery
//! receipt is durable.

use std::fs;
use std::future::Future;
use std::io::{self, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use asupersync::Cx;
use frankensearch::native_ann::builder::NativeBuiltExactGeneration;
use frankensearch::native_ann::{
    NativeGenerationPublication, NativeGenerationReceipt, NativeGenerationSnapshot,
    NativeGenerationTopology, publish_native_generation,
};
use frankensearch_core::generation::GenerationAuthorityActionV1;
use frankensearch_core::{Embedder, EmbedderTierTag, SearchError, SearchResult, with_cancellation};
use frankensearch_index::generation_root::authority_publisher::{
    AUTHORITY_PUBLISHER_LOCK_BYTES_V1, WriterIdentityV1,
};
use frankensearch_index::generation_root::{GenerationRootAnchorLayout, QualifiedGenerationRoot};
use frankensearch_index::vector_cohort::VectorCohortCoverage;
use sha2::{Digest as _, Sha256};

use super::authority_delete::{new_destination, new_generation};
use super::authority_recovery::authority_delivery_failure;
use super::authority_search::{DEFAULT_IMAGE_BYTES, DEFAULT_SOURCE_BYTES};
use super::{
    FsfsRuntime, IndexRunControl, WorkloadClass, iso_timestamp_now, retained_search_checkpoint,
    sha256_digest_hex,
};
use crate::adapters::format_emitter::{
    emit_envelope, meta_for_format, terminal_safe, with_buffered_output,
};
use crate::config::DegradationOverrideMode;
use crate::output_schema::OutputEnvelope;
use crate::{CliCommand, CliInput, OutputFormat};

pub(super) const MAX_DOCUMENTS: usize = 100_000;
pub(super) const MAX_BATCH_INPUT_BYTES: usize = 16 * 1024 * 1024;

fn refused(field: &str, reason: &str) -> SearchError {
    SearchError::InvalidConfig {
        field: format!("index.authority_fast_{field}"),
        value: "native_receipt".to_owned(),
        reason: reason.to_owned(),
    }
}

fn authority_error(error: impl std::error::Error + Send + Sync + 'static) -> SearchError {
    SearchError::SubsystemError {
        subsystem: "fsfs_authority_fast_completion",
        source: Box::new(error),
    }
}

/// One pinned source cut for retained indexing. Neither completion nor model
/// migration can obtain a different parent after asynchronous model work.
pub(super) struct RetainedIndexBuild {
    pub(super) receipt: NativeGenerationReceipt,
    root: QualifiedGenerationRoot,
    pub(super) snapshot: NativeGenerationSnapshot,
    pub(super) work: PathBuf,
    pub(super) output_receipt: PathBuf,
    pub(super) sequence: u64,
    pub(super) authority_sequence: u64,
}

impl FsfsRuntime {
    #[allow(clippy::future_not_send)]
    pub(super) async fn run_authority_fast_completion(&self, cx: &Cx) -> SearchResult<()> {
        let load = |tier| self.load_authority_model(cx, tier);
        self.run_authority_fast_completion_with_writer_and_loader(cx, &mut io::stdout(), load)
            .await
    }

    #[allow(clippy::future_not_send)]
    pub(super) async fn run_authority_fast_completion_with_writer_and_loader<W, F, Fut>(
        &self,
        cx: &Cx,
        writer: &mut W,
        mut load: F,
    ) -> SearchResult<()>
    where
        W: Write,
        F: FnMut(EmbedderTierTag) -> Fut,
        Fut: Future<Output = SearchResult<Arc<dyn Embedder>>>,
    {
        self.cli_input.validate_authority_selection()?;
        self.cli_input.validate_fast_completion()?;
        retained_search_checkpoint(cx)?;
        if self.cli_input.command != CliCommand::Index || !self.cli_input.complete_fast {
            return Err(refused(
                "operation",
                "use index --complete-fast with a trusted receipt",
            ));
        }
        self.validate_authority_fast_policy()?;
        let batch_size = self.config.indexing.embedding_batch_size;
        if !(1..=MAX_DOCUMENTS).contains(&batch_size) {
            return Err(refused(
                "batch_size",
                "embedding batch size must be 1..=100000",
            ));
        }
        let started = Instant::now();
        let max_image_bytes = self
            .cli_input
            .authority_max_image_bytes
            .unwrap_or(DEFAULT_IMAGE_BYTES);
        let max_source_bytes = self
            .cli_input
            .authority_max_source_bytes
            .unwrap_or(DEFAULT_SOURCE_BYTES);
        let input = self.cli_input.clone();
        let context = cx.clone();
        let prepare = move || prepare_retained_build(&context, &input, max_source_bytes);
        let prepared = if cx.blocking_pool_handle().is_some() {
            Self::search_blocking(cx, prepare).await??
        } else {
            prepare()?
        };

        // Receipt, topology, source, destination and sequence refusals all
        // precede producer loading and creation of inactive work files.
        let mut control = IndexRunControl::new(&self.config)?;
        control.admit_work(cx, "authority_fast.fast_model").await?;
        let fast = with_cancellation(
            cx,
            "fsfs.authority_fast.fast_model",
            load(EmbedderTierTag::Fast),
        )
        .await?;
        control
            .admit_work(cx, "authority_fast.quality_model")
            .await?;
        let quality = with_cancellation(
            cx,
            "fsfs.authority_fast.quality_model",
            load(EmbedderTierTag::Quality),
        )
        .await?;
        control.admit_work(cx, "authority_fast.prepare").await?;
        let context = cx.clone();
        let plan = move || {
            let completion = prepared
                .snapshot
                .begin_fast_completion(
                    &context,
                    &prepared.work,
                    new_generation(prepared.sequence)?,
                    fast,
                    quality,
                    max_source_bytes,
                )?
                .with_batch_size(batch_size)?
                .with_max_batch_input_bytes(MAX_BATCH_INPUT_BYTES)?;
            Ok::<_, SearchError>((prepared, completion))
        };
        let (prepared, mut completion) = if cx.blocking_pool_handle().is_some() {
            Self::search_blocking(cx, plan).await??
        } else {
            plan()?
        };
        if let Some(pool) = self
            .search_blocking_pool
            .clone()
            .or_else(|| cx.blocking_pool_handle())
        {
            completion = completion.with_blocking_pool(pool);
        }
        let workload = self
            .workload_scheduler
            .acquire(cx, WorkloadClass::Embed)
            .await?;
        let built = Box::pin(completion.build(cx, max_image_bytes)).await?;
        drop(workload);
        control.admit_work(cx, "authority_fast.publish").await?;
        // Do not cancel a worker join after a durable commit and lose its
        // outcome. The common publisher owns the synchronous commit boundary.
        let report = publish_completion(cx, &prepared, &built, max_image_bytes)?;
        let outcome = report.clone();
        let elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
        with_buffered_output(writer, |writer| {
            if self.cli_input.format == OutputFormat::Table {
                writeln!(
                    writer,
                    "Completed fast tier: added {} vectors; reused {} quality vectors ({})",
                    report["fast_documents_added"],
                    report["quality_vectors_reused"],
                    report["topology"].as_str().unwrap_or_default()
                )?;
                writeln!(
                    writer,
                    "Publication: {}; generation {}",
                    report["publication"].as_str().unwrap_or_default(),
                    report["generation"]["sequence"]
                )?;
                writeln!(
                    writer,
                    "Selection receipt: {}",
                    terminal_safe(&prepared.output_receipt.to_string_lossy())
                )?;
                return Ok(());
            }
            emit_envelope(
                &OutputEnvelope::success(
                    report,
                    meta_for_format("index", self.cli_input.format).with_duration_ms(elapsed_ms),
                    iso_timestamp_now(),
                ),
                self.cli_input.format,
                writer,
            )
        })
        .map_err(|source| {
            authority_delivery_failure(
                source,
                outcome,
                &prepared.output_receipt,
                "Native fast completion committed, but its result could not be delivered.",
            )
        })
    }

    fn validate_authority_fast_policy(&self) -> SearchResult<()> {
        let policy = self
            .cli_input
            .overrides
            .degradation_override
            .unwrap_or(self.config.pressure.degradation_override);
        if !matches!(
            policy,
            DegradationOverrideMode::Auto | DegradationOverrideMode::ForceFull
        ) || self
            .cli_input
            .overrides
            .fast_only
            .unwrap_or(self.config.search.fast_only)
            || !self
                .cli_input
                .overrides
                .profile
                .unwrap_or(self.config.pressure.profile)
                .quality_enabled()
            || self
                .cli_input
                .overrides
                .hard_pause_requested
                .unwrap_or(self.config.pressure.hard_pause_requested)
            || self
                .cli_input
                .overrides
                .quality_circuit_open
                .unwrap_or(self.config.pressure.quality_circuit_open)
        {
            return Err(refused(
                "policy",
                "fast completion requires a profile that permits both producers, --no-fast-only, and no deferred-quality, hard-pause or quality-circuit policy",
            ));
        }
        Ok(())
    }
}

pub(super) fn prepare_retained_build(
    cx: &Cx,
    input: &CliInput,
    max_source_bytes: usize,
) -> SearchResult<RetainedIndexBuild> {
    retained_search_checkpoint(cx)?;
    let receipt = NativeGenerationReceipt::read(
        input
            .authority_receipt
            .as_deref()
            .ok_or_else(|| refused("receipt", "a trusted receipt is required"))?,
    )?;
    if input.complete_fast && receipt.topology() != NativeGenerationTopology::QualityOnly {
        return Err(refused(
            "topology",
            "fast completion requires a quality-only generation",
        ));
    }
    let root = QualifiedGenerationRoot::admit(
        &receipt.root,
        GenerationRootAnchorLayout::new(AUTHORITY_PUBLISHER_LOCK_BYTES_V1)
            .map_err(authority_error)?,
    )
    .map_err(authority_error)?;
    let snapshot = receipt.open_on_root(
        cx,
        &root,
        input
            .authority_max_image_bytes
            .unwrap_or(DEFAULT_IMAGE_BYTES),
    )?;
    if snapshot.retained_snapshot().selected_history_of().is_some()
        || snapshot.authority() != receipt.authority()?
    {
        return Err(refused(
            "selection",
            "retained indexing requires the exact current authority",
        ));
    }
    let authority_sequence = snapshot
        .authority()
        .next_sequence()
        .map_err(authority_error)?;
    let sequence = receipt.generation.sequence.checked_add(1).ok_or_else(|| {
        refused(
            "generation",
            "the artifact generation sequence is exhausted",
        )
    })?;
    let work =
        new_destination(input.authority_work_dir.as_deref().ok_or_else(|| {
            refused("work_dir", "--authority-work-dir must name a new directory")
        })?)?;
    let output_receipt =
        new_destination(input.authority_output_receipt.as_deref().ok_or_else(|| {
            refused(
                "output_receipt",
                "--authority-output-receipt must name a new file",
            )
        })?)?;
    let canonical_root = fs::canonicalize(&receipt.root)?;
    for (left, right) in [
        (&work, &output_receipt),
        (&work, &canonical_root),
        (&output_receipt, &canonical_root),
    ] {
        if left.starts_with(right) || right.starts_with(left) {
            return Err(refused(
                "destinations",
                "root, work directory and output receipt must be disjoint",
            ));
        }
    }
    check_retained_build_source(cx, &receipt, &snapshot, max_source_bytes)?;
    Ok(RetainedIndexBuild {
        receipt,
        root,
        snapshot,
        work,
        output_receipt,
        sequence,
        authority_sequence,
    })
}

/// Doctor and the writer must agree whether the retained inputs fit the
/// migration limits. Neither may truncate a document or omit an ID.
pub(super) fn check_retained_build_source(
    cx: &Cx,
    receipt: &NativeGenerationReceipt,
    snapshot: &NativeGenerationSnapshot,
    max_source_bytes: usize,
) -> SearchResult<u64> {
    if receipt.documents > MAX_DOCUMENTS as u64 {
        return Err(refused(
            "source",
            "retained source exceeds 100000 documents",
        ));
    }
    let documents = snapshot.source_documents(cx, max_source_bytes)?;
    if u64::try_from(documents.len()).unwrap_or(u64::MAX) != receipt.documents {
        return Err(refused(
            "source",
            "retained source does not cover the selected generation",
        ));
    }
    for document in &documents {
        retained_search_checkpoint(cx)?;
        if document.content.len() > MAX_BATCH_INPUT_BYTES {
            return Err(refused(
                "source",
                "a retained document exceeds the 16 MiB inference input limit; retained indexing never truncates stored content",
            ));
        }
    }
    drop(documents);
    retained_search_checkpoint(cx)?;
    Ok(receipt.documents)
}

fn publish_completion(
    cx: &Cx,
    prepared: &RetainedIndexBuild,
    built: &NativeBuiltExactGeneration,
    max_image_bytes: usize,
) -> SearchResult<serde_json::Value> {
    retained_search_checkpoint(cx)?;
    let quality_identity = built
        .quality_binding()
        .ok_or_else(|| {
            refused(
                "successor",
                "the completed generation requires a quality tier",
            )
        })?
        .frozen_identity();
    let fast_identity = built.binding().frozen_identity();
    if quality_identity != &prepared.receipt.identity
        || fast_identity.identity.input != quality_identity.identity.input
        || fast_identity.identity.space.kind != quality_identity.identity.space.kind
        || built.binding().generation().sequence != prepared.sequence
        || built.metadata().total_documents != prepared.receipt.documents
        || built.metadata().commit_range != prepared.snapshot.metadata().commit_range
        || built.metadata().vector_artifacts[0].embedder_tier != EmbedderTierTag::Fast
        || built.coverage() != VectorCohortCoverage::Complete
        || built.quality_retrieval_configuration()
            != Some(prepared.snapshot.retrieval_configuration())
    {
        return Err(refused(
            "successor",
            "the candidate changed its retained quality producer, source, storage or retrieval contract",
        ));
    }
    let selected = publish_retained_build(
        cx,
        prepared,
        built,
        max_image_bytes,
        b"frankensearch.fsfs.authority-fast-completion.v1",
    )?;
    Ok(serde_json::json!({
        "backend": "native_authority",
        "operation": "complete-fast",
        "publication": "committed",
        "serving": "activated",
        "generation_changed": true,
        "documents": selected.documents,
        "topology_before": prepared.receipt.topology_name(),
        "topology": selected.topology_name(),
        "fast_documents_added": selected.documents,
        "quality_vectors_reused": selected.documents,
        "generation": selected.generation,
        "authority_sequence": prepared.authority_sequence,
        "authority_sha256": sha256_digest_hex(Sha256::digest(&selected.authority)),
        "source_checkpoint": &prepared.snapshot.metadata().commit_range,
        "receipt": &prepared.output_receipt,
        "output_receipt_written": true,
    }))
}

pub(super) fn publish_retained_build(
    cx: &Cx,
    prepared: &RetainedIndexBuild,
    built: &NativeBuiltExactGeneration,
    max_image_bytes: usize,
    domain: &'static [u8],
) -> SearchResult<NativeGenerationReceipt> {
    retained_search_checkpoint(cx)?;
    let identity = WriterIdentityV1::for_current_process().map_err(authority_error)?;
    let object_id = new_generation(1)?.nonce;
    let mut fence = Sha256::new();
    fence.update(domain);
    fence.update(identity.writer_id);
    fence.update(identity.nonce);
    fence.update(object_id);
    let candidate = built
        .candidate(
            object_id,
            Some(prepared.snapshot.authority()),
            GenerationAuthorityActionV1::Activate,
            fence.finalize().into(),
        )
        .map_err(authority_error)?;
    let previous = prepared.snapshot.retained_snapshot().manifest();
    if candidate.manifest().document_set_sha256() != previous.document_set_sha256()
        || candidate.manifest().components().lexical != previous.components().lexical
        || candidate.manifest().source_checkpoint_sha256() != previous.source_checkpoint_sha256()
    {
        return Err(refused(
            "source",
            "retained indexing must preserve the source cohort, checkpoint and lexical image",
        ));
    }
    if candidate.owned_image_bytes() > u64::try_from(max_image_bytes).unwrap_or(u64::MAX) {
        return Err(refused(
            "image_budget",
            "the complete candidate exceeds the encoded-image budget",
        ));
    }
    if prepared.receipt.quality_documents.is_some() {
        let preview = built.preview_candidate(cx, &candidate)?;
        if preview.partial_quality_document_ids(cx)?
            != prepared.snapshot.partial_quality_document_ids(cx)?
        {
            return Err(refused(
                "coverage",
                "model migration changed the retained quality subset",
            ));
        }
    }
    let published = publish_native_generation(
        cx,
        &NativeGenerationPublication {
            root: &prepared.root,
            root_path: &prepared.receipt.root,
            receipt_path: &prepared.output_receipt,
            built,
            candidate: &candidate,
            root_id: prepared.receipt.root_id,
            expected: prepared.snapshot.retained_snapshot().authority_pair(),
            writer_id: identity.writer_id,
            attempt_id: new_generation(1)?.nonce,
            idempotency_key: new_generation(1)?.nonce,
            max_image_bytes,
            reconcile_unknown: true,
        },
    )
    .map_err(|error| {
        super::authority_recovery::recovery_failure(
            authority_error(error),
            &prepared.output_receipt,
        )
    })?;
    Ok(published.receipt)
}
