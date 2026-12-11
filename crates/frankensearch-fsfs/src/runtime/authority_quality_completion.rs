//! Complete missing quality coverage from one trusted native authority.
//!
//! The retained source and fast vectors stay fixed. Only missing quality rows
//! require inference. An optional document limit checkpoints partial coverage;
//! the fully admitted successor is published against the exact predecessor
//! authority after its recovery receipt is durable.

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

const MAX_DOCUMENTS: usize = 100_000;
const MAX_BATCH_INPUT_BYTES: usize = 16 * 1024 * 1024;

fn refused(field: &str, reason: &str) -> SearchError {
    SearchError::InvalidConfig {
        field: format!("index.authority_quality_{field}"),
        value: "native_receipt".to_owned(),
        reason: reason.to_owned(),
    }
}

fn authority_error(error: impl std::error::Error + Send + Sync + 'static) -> SearchError {
    SearchError::SubsystemError {
        subsystem: "fsfs_authority_quality_completion",
        source: Box::new(error),
    }
}

struct PreparedCompletion {
    receipt: NativeGenerationReceipt,
    root: QualifiedGenerationRoot,
    snapshot: NativeGenerationSnapshot,
    work: PathBuf,
    output_receipt: PathBuf,
    sequence: u64,
    authority_sequence: u64,
    previous_quality_ids: Vec<String>,
    expected_quality_documents: u64,
}

impl FsfsRuntime {
    #[allow(clippy::future_not_send)]
    pub(super) async fn run_authority_quality_completion(&self, cx: &Cx) -> SearchResult<()> {
        let load = |tier| async move {
            let mut runtime = self.clone();
            // Provisioning is an independent explicit operation. Completion
            // admits installed producers against the retained source contract.
            runtime.config.indexing.offline = true;
            let load = move || match tier {
                EmbedderTierTag::Fast => runtime.resolve_fast_embedder(),
                EmbedderTierTag::Quality => runtime.resolve_quality_embedder()?.ok_or_else(|| {
                    SearchError::EmbedderUnavailable {
                        model: runtime.config.indexing.quality_model.clone(),
                        reason: "quality completion requires an installed quality producer"
                            .to_owned(),
                    }
                }),
            };
            if cx.blocking_pool_handle().is_some() {
                Self::search_blocking(cx, load).await?
            } else {
                load()
            }
        };
        self.run_authority_quality_completion_with_writer_and_loader(cx, &mut io::stdout(), load)
            .await
    }

    #[allow(clippy::future_not_send, clippy::too_many_lines)]
    pub(super) async fn run_authority_quality_completion_with_writer_and_loader<W, F, Fut>(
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
        self.cli_input.validate_quality_completion()?;
        retained_search_checkpoint(cx)?;
        if self.cli_input.command != CliCommand::Index || !self.cli_input.complete_quality {
            return Err(refused(
                "operation",
                "use index --complete-quality with a trusted receipt",
            ));
        }
        self.validate_authority_quality_policy()?;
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
        let prepare = move || prepare_completion(&context, &input, max_source_bytes);
        let prepared = if cx.blocking_pool_handle().is_some() {
            Self::search_blocking(cx, prepare).await??
        } else {
            prepare()?
        };

        // All receipt, topology, source, destination and sequence refusals
        // precede model acquisition and creation of inactive work files.
        let mut control = IndexRunControl::new(&self.config)?;
        control
            .admit_work(cx, "authority_quality.fast_model")
            .await?;
        let fast = with_cancellation(
            cx,
            "fsfs.authority_quality.fast_model",
            load(EmbedderTierTag::Fast),
        )
        .await?;
        control
            .admit_work(cx, "authority_quality.quality_model")
            .await?;
        let quality = with_cancellation(
            cx,
            "fsfs.authority_quality.quality_model",
            load(EmbedderTierTag::Quality),
        )
        .await?;
        control.admit_work(cx, "authority_quality.prepare").await?;
        let context = cx.clone();
        let plan = move || {
            let completion = prepared
                .snapshot
                .begin_quality_completion(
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
        let built = if let Some(limit) = self.cli_input.authority_max_new_quality_documents {
            Box::pin(completion.build_next_batch(cx, limit, max_image_bytes)).await?
        } else {
            Box::pin(completion.build(cx, max_image_bytes)).await?
        };
        drop(workload);
        control.admit_work(cx, "authority_quality.publish").await?;
        // Keep the commit boundary synchronous. Cancellation of a worker join
        // after durable publication must not hide the committed selection.
        let report = publish_completion(cx, &prepared, &built, max_image_bytes)?;
        let outcome = report.clone();
        let elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
        with_buffered_output(writer, |writer| {
            if self.cli_input.format == OutputFormat::Table {
                writeln!(
                    writer,
                    "Quality coverage: added {} vectors; {} of {} documents covered, {} remaining ({})",
                    report["quality_documents_added"],
                    report["quality_documents"],
                    report["documents"],
                    report["quality_documents_remaining"],
                    report["topology"].as_str().unwrap_or_default(),
                )?;
                writeln!(
                    writer,
                    "Publication: {}; generation {}",
                    report["publication"].as_str().unwrap_or_default(),
                    report["generation"]["sequence"],
                )?;
                writeln!(
                    writer,
                    "Selection receipt: {}",
                    terminal_safe(&prepared.output_receipt.to_string_lossy()),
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
                "Native quality completion committed, but its result could not be delivered.",
            )
        })
    }

    fn validate_authority_quality_policy(&self) -> SearchResult<()> {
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
                "quality completion requires a profile that permits quality, --no-fast-only, and no deferred-quality, hard-pause or quality-circuit policy",
            ));
        }
        Ok(())
    }
}

fn prepare_completion(
    cx: &Cx,
    input: &CliInput,
    max_source_bytes: usize,
) -> SearchResult<PreparedCompletion> {
    retained_search_checkpoint(cx)?;
    let receipt = NativeGenerationReceipt::read(
        input
            .authority_receipt
            .as_deref()
            .ok_or_else(|| refused("receipt", "a trusted receipt is required"))?,
    )?;
    if !matches!(
        receipt.topology(),
        NativeGenerationTopology::FastOnly | NativeGenerationTopology::PartialQuality { .. }
    ) {
        return Err(refused(
            "topology",
            "quality completion requires a fast-only or partial-quality generation",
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
            "completion requires the exact current authority",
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
    if receipt.documents > MAX_DOCUMENTS as u64 {
        return Err(refused(
            "source",
            "retained source exceeds 100000 documents",
        ));
    }
    // Source admission is bounded and must precede both loaders. The builder
    // retains its own view of this same immutable source after producer checks.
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
                "a retained document exceeds the 16 MiB inference input limit; completion never truncates stored content",
            ));
        }
    }
    let previous_quality_ids = match snapshot.topology() {
        NativeGenerationTopology::FastOnly => Vec::new(),
        NativeGenerationTopology::PartialQuality { .. } => {
            snapshot.partial_quality_document_ids(cx)?
        }
        NativeGenerationTopology::QualityOnly | NativeGenerationTopology::FullProgressive => {
            return Err(refused(
                "topology",
                "quality completion requires incomplete coverage",
            ));
        }
    };
    let quality_documents_before = u64::try_from(previous_quality_ids.len()).unwrap_or(u64::MAX);
    let missing = receipt
        .documents
        .checked_sub(quality_documents_before)
        .ok_or_else(|| refused("source", "quality coverage exceeds the retained source"))?;
    let expected_quality_documents = if let Some(limit) = input.authority_max_new_quality_documents
    {
        if !documents
            .iter()
            .any(|document| previous_quality_ids.binary_search(&document.id).is_err())
        {
            return Err(refused(
                "source",
                "a quality batch requires at least one uncovered source document",
            ));
        }
        quality_documents_before + missing.min(u64::try_from(limit).unwrap_or(u64::MAX))
    } else {
        receipt.documents
    };
    drop(documents);
    retained_search_checkpoint(cx)?;
    Ok(PreparedCompletion {
        receipt,
        root,
        snapshot,
        work,
        output_receipt,
        sequence,
        authority_sequence,
        previous_quality_ids,
        expected_quality_documents,
    })
}

fn publish_completion(
    cx: &Cx,
    prepared: &PreparedCompletion,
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
    let expected_coverage = if prepared.expected_quality_documents == prepared.receipt.documents {
        VectorCohortCoverage::Complete
    } else {
        VectorCohortCoverage::PartialQuality
    };
    if built.binding().frozen_identity() != &prepared.receipt.identity
        || prepared
            .receipt
            .quality_identity
            .as_ref()
            .is_some_and(|expected| expected != quality_identity)
        || built.binding().generation().sequence != prepared.sequence
        || built.metadata().total_documents != prepared.receipt.documents
        || built.metadata().commit_range != prepared.snapshot.metadata().commit_range
        || built.metadata().vector_artifacts[0].embedder_tier != EmbedderTierTag::Fast
        || built.coverage() != expected_coverage
        || built.retrieval_configuration() != prepared.snapshot.retrieval_configuration()
        || (prepared.receipt.quality_identity.is_some()
            && built.quality_retrieval_configuration()
                != prepared.snapshot.quality_retrieval_configuration())
    {
        return Err(refused(
            "successor",
            "the candidate changed its retained producers, source, storage or retrieval contract",
        ));
    }
    let identity = WriterIdentityV1::for_current_process().map_err(authority_error)?;
    let object_id = new_generation(1)?.nonce;
    let mut fence = Sha256::new();
    fence.update(b"frankensearch.fsfs.authority-quality-completion.v1");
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
    {
        return Err(refused(
            "source",
            "quality completion must preserve the exact source cohort and lexical image",
        ));
    }
    let quality_documents = if built.coverage() == VectorCohortCoverage::PartialQuality {
        // Physical vector counts may include tombstones. Admit the candidate
        // and prove live membership before staging any publication objects.
        let preview = built.preview_candidate(cx, &candidate)?;
        let ids = preview.partial_quality_document_ids(cx)?;
        // A larger count alone could hide a dropped retained row.
        if ids.len() <= prepared.previous_quality_ids.len()
            || prepared
                .previous_quality_ids
                .iter()
                .any(|id| ids.binary_search(id).is_err())
        {
            return Err(refused(
                "successor",
                "partial quality completion must add coverage and retain every existing quality row",
            ));
        }
        u64::try_from(ids.len()).unwrap_or(u64::MAX)
    } else {
        // Fast primary + quality binding + complete coverage above require a
        // full successor. The shared publisher admits its exact images before
        // staging, including the complete source/quality membership join.
        prepared.receipt.documents
    };
    if quality_documents != prepared.expected_quality_documents {
        return Err(refused(
            "successor",
            "quality coverage does not match the requested completion batch",
        ));
    }
    let published = publish_native_generation(
        cx,
        NativeGenerationPublication {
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
    .map_err(authority_error)?;
    let selected = published.receipt;
    let quality_documents_before =
        u64::try_from(prepared.previous_quality_ids.len()).unwrap_or(u64::MAX);
    Ok(serde_json::json!({
        "backend": "native_authority",
        "operation": "complete-quality",
        "publication": "committed",
        "serving": "activated",
        "generation_changed": true,
        "documents": selected.documents,
        "topology_before": prepared.receipt.topology_name(),
        "topology": selected.topology_name(),
        "quality_documents_before": quality_documents_before,
        "quality_documents": quality_documents,
        "quality_documents_added": quality_documents - quality_documents_before,
        "quality_documents_remaining": selected.documents - quality_documents,
        "quality_complete": selected.topology() == NativeGenerationTopology::FullProgressive,
        "fast_vectors_reused": selected.documents,
        "generation": selected.generation,
        "authority_sequence": prepared.authority_sequence,
        "authority_sha256": sha256_digest_hex(Sha256::digest(&selected.authority)),
        "source_checkpoint": &prepared.snapshot.metadata().commit_range,
        "receipt": &prepared.output_receipt,
        "output_receipt_written": true,
    }))
}
