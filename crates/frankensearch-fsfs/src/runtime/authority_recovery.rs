//! Reconcile publication receipts or explicitly repair retained native vectors.
//!
//! The synchronous reconciliation boundary preserves commit knowledge even if
//! reader admission or result delivery subsequently fails. Recovery never
//! adopts a successor in place of the exact receipted attempt. Repair separately
//! builds an immutable successor from authenticated source and vectors without
//! requiring the selected ANN image, model inference, or source-body export.

use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use asupersync::Cx;
use frankensearch::native_ann::builder::{NativeBuildRetrieval, NativeBuiltExactGeneration};
use frankensearch::native_ann::{
    NativeGenerationPublication, NativeGenerationReceipt, NativeGenerationTopology,
    NativeGenerationVectorSource, publish_native_generation, recover_native_generation,
};
use frankensearch_core::generation::{GenerationAuthorityActionV1, GenerationComponentRole};
use frankensearch_core::{SearchError, SearchResult};
use frankensearch_index::generation_root::authority_publisher::{
    AUTHORITY_PUBLISHER_LOCK_BYTES_V1, WriterIdentityV1,
};
use frankensearch_index::generation_root::{GenerationRootAnchorLayout, QualifiedGenerationRoot};
use frankensearch_index::native_hnsw::HnswParams;
use frankensearch_index::vector_cohort::VectorCohortCoverage;
use sha2::{Digest as _, Sha256};

use super::authority_delete::{new_destination, new_generation};
use super::authority_search::DEFAULT_IMAGE_BYTES;
use super::{
    FsfsRuntime, IndexRunControl, WorkloadClass, iso_timestamp_now, retained_search_checkpoint,
    sha256_digest_hex,
};
use crate::adapters::format_emitter::{
    emit_envelope, meta_for_format, terminal_safe, with_buffered_output,
};
use crate::config::DegradationOverrideMode;
use crate::output_schema::{
    OutputEnvelope, OutputError, OutputErrorCode, exit_code_for, output_error_from,
};
use crate::{CliCommand, CliInput, OutputFormat};

fn repair_refused(field: &str, reason: &str) -> SearchError {
    SearchError::InvalidConfig {
        field: format!("repair.authority_{field}"),
        value: "native_receipt".to_owned(),
        reason: reason.to_owned(),
    }
}

fn repair_error(error: impl std::error::Error + Send + Sync + 'static) -> SearchError {
    SearchError::SubsystemError {
        subsystem: "fsfs_authority_repair",
        source: Box::new(error),
    }
}

struct PreparedRepair {
    receipt: NativeGenerationReceipt,
    root: QualifiedGenerationRoot,
    source: NativeGenerationVectorSource,
    work: PathBuf,
    output_receipt: PathBuf,
    sequence: u64,
    authority_sequence: u64,
    primary_policy: NativeBuildRetrieval,
    quality_policy: Option<NativeBuildRetrieval>,
}

/// Preserve a native operation's publication knowledge and its explicit local
/// receipt locator through ordinary public error rendering. This does not mark
/// an error as already emitted: the process still owns its error output.
#[derive(Debug)]
pub(crate) struct AuthorityOperationError {
    output: OutputError,
    source: SearchError,
}

impl AuthorityOperationError {
    pub(crate) fn output_error(&self) -> OutputError {
        self.output.clone()
    }
}

impl std::fmt::Display for AuthorityOperationError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("native authority operation requires its retained outcome")
    }
}

impl std::error::Error for AuthorityOperationError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.source)
    }
}

fn with_receipt(mut report: serde_json::Value, receipt: &Path) -> serde_json::Value {
    report["receipt"] = serde_json::json!(receipt);
    report
}

fn preserve_outcome(source: SearchError, output: OutputError) -> SearchError {
    SearchError::SubsystemError {
        subsystem: "fsfs_authority_operation",
        source: Box::new(AuthorityOperationError { output, source }),
    }
}

/// Attach the caller's actual input receipt path to a typed library outcome.
/// This is a recovery locator, not a claim that the referenced attempt won.
pub(super) fn recovery_failure(source: SearchError, receipt: &Path) -> SearchError {
    let mut output = output_error_from(&source);
    if let Some(report) = output.authority_publication.take() {
        output.authority_publication = Some(with_receipt(report, receipt));
    }
    output.suggestion = Some(format!(
        "Reconcile this exact saved attempt with fsfs recover --authority-receipt PATH before retrying a mutation. Receipt: {}",
        terminal_safe(&receipt.to_string_lossy()),
    ));
    preserve_outcome(source, output)
}

pub(super) fn authority_delivery_failure(
    source: SearchError,
    report: serde_json::Value,
    receipt: &Path,
    message: &'static str,
) -> SearchError {
    let mut report = with_receipt(report, receipt);
    report["reason"] = serde_json::json!("result_delivery_failed");
    let mut output = OutputError::new(
        OutputErrorCode::SUBSYSTEM_ERROR,
        message,
        exit_code_for(&source),
    )
    .with_suggestion(format!(
        "Use fsfs recover --authority-receipt PATH to inspect the same saved attempt. Receipt: {}",
        terminal_safe(&receipt.to_string_lossy()),
    ));
    output.authority_publication = Some(report);
    preserve_outcome(source, output)
}

impl FsfsRuntime {
    #[allow(clippy::future_not_send)]
    pub(super) async fn run_authority_repair(&self, cx: &Cx) -> SearchResult<()> {
        self.run_authority_repair_with_writer(cx, &mut io::stdout())
            .await
    }

    #[allow(clippy::future_not_send, clippy::too_many_lines)]
    pub(super) async fn run_authority_repair_with_writer<W: Write>(
        &self,
        cx: &Cx,
        writer: &mut W,
    ) -> SearchResult<()> {
        self.cli_input.validate_authority_selection()?;
        retained_search_checkpoint(cx)?;
        if self.cli_input.command != CliCommand::Repair {
            return Err(repair_refused(
                "operation",
                "use repair with a trusted authority receipt",
            ));
        }
        if self.config.pressure.degradation_override == DegradationOverrideMode::ForcePaused
            || self
                .cli_input
                .overrides
                .hard_pause_requested
                .unwrap_or(self.config.pressure.hard_pause_requested)
        {
            return Err(repair_refused(
                "policy",
                "authority repair requires writes to be enabled and no hard-pause policy",
            ));
        }
        let started = Instant::now();
        let max_image_bytes = self
            .cli_input
            .authority_max_image_bytes
            .unwrap_or(DEFAULT_IMAGE_BYTES);
        let mut control = IndexRunControl::new(&self.config)?;
        control.admit_work(cx, "authority_repair.prepare").await?;
        let workload = self
            .workload_scheduler
            .acquire(cx, WorkloadClass::Ingest)
            .await?;
        let input = self.cli_input.clone();
        let context = cx.clone();
        let prepare = move || prepare_repair(&context, &input, max_image_bytes);
        let prepared = if cx.blocking_pool_handle().is_some() {
            Self::search_blocking(cx, prepare).await??
        } else {
            prepare()?
        };
        control.admit_work(cx, "authority_repair.build").await?;
        let context = cx.clone();
        let rebuild = move || {
            // This source capability admits actual source/vector images but
            // never opens the damaged ANN or exports document bodies.
            let built = prepared.source.rebuild(
                &context,
                &prepared.work,
                new_generation(prepared.sequence)?,
                prepared.primary_policy,
                prepared.quality_policy,
                max_image_bytes,
            )?;
            retained_search_checkpoint(&context)?;
            Ok::<_, SearchError>((prepared, built))
        };
        let (prepared, built) = if cx.blocking_pool_handle().is_some() {
            Self::search_blocking(cx, rebuild).await??
        } else {
            rebuild()?
        };
        drop(workload);
        control.admit_work(cx, "authority_repair.publish").await?;
        // Publication remains synchronous: a cancelled worker join must never
        // hide a known commit. The recovery receipt is durable before the CAS.
        let report = publish_repair(cx, &prepared, &built, max_image_bytes)?;
        let outcome = report.clone();
        let elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
        with_buffered_output(writer, |writer| {
            if self.cli_input.format == OutputFormat::Table {
                writeln!(
                    writer,
                    "Repaired native authority: {} documents ({})",
                    report["documents"],
                    report["topology"].as_str().unwrap_or_default(),
                )?;
                writeln!(
                    writer,
                    "Publication: committed; generation {}; retained vectors reused without model inference",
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
                    meta_for_format("repair", self.cli_input.format).with_duration_ms(elapsed_ms),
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
                "Native authority repair committed, but its result could not be delivered.",
            )
        })
    }

    pub(super) fn run_authority_recover(&self, cx: &Cx) -> SearchResult<()> {
        self.run_authority_recover_with_writer(cx, &mut io::stdout())
    }

    pub(super) fn run_authority_recover_with_writer<W: Write>(
        &self,
        cx: &Cx,
        writer: &mut W,
    ) -> SearchResult<()> {
        self.cli_input.validate_authority_selection()?;
        retained_search_checkpoint(cx)?;
        // Reconciliation can durably complete or clear the original LOCK
        // attempt frame, so the explicit pause policy still governs this write.
        if self.config.pressure.degradation_override
            == crate::config::DegradationOverrideMode::ForcePaused
        {
            return Err(super::degradation_refusal(
                self.config.pressure.degradation_override,
                "reconciling an index publication",
            ));
        }
        let receipt_path = self.cli_input.authority_receipt.as_deref().ok_or_else(|| {
            SearchError::InvalidConfig {
                field: "recover.authority_receipt".to_owned(),
                value: String::new(),
                reason: "native recovery requires --authority-receipt PATH".to_owned(),
            }
        })?;
        let started = Instant::now();
        let receipt = NativeGenerationReceipt::read(receipt_path)?;
        // Do not put this operation behind a cancellable join: reconciliation
        // may complete the original publication before the caller is resumed.
        let recovered = recover_native_generation(
            cx,
            &receipt,
            self.cli_input
                .authority_max_image_bytes
                .unwrap_or(DEFAULT_IMAGE_BYTES),
        )
        .map_err(|error| {
            recovery_failure(
                SearchError::SubsystemError {
                    subsystem: "fsfs_authority_recovery",
                    source: Box::new(error),
                },
                receipt_path,
            )
        })?;
        let mut report = with_receipt(recovered.report(), receipt_path);
        report["backend"] = serde_json::json!("native_authority");
        report["operation"] = serde_json::json!("recover");
        report["generation"] = serde_json::json!(receipt.generation);
        report["generation_changed"] = serde_json::json!(false);
        report["model_inference"] = serde_json::json!(false);
        // Preserve the protocol result before serialization consumes the
        // success payload. No checkpoint follows a known reconciliation.
        let outcome = report.clone();
        let elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
        with_buffered_output(writer, |writer| {
            if self.cli_input.format == OutputFormat::Table {
                writeln!(writer, "Native authority recovery")?;
                writeln!(
                    writer,
                    "Publication: {}; reconciliation: {}; serving: {}",
                    report["publication"].as_str().unwrap_or("unknown"),
                    report["reconciliation"].as_str().unwrap_or("unknown"),
                    report["serving"].as_str().unwrap_or("not_activated"),
                )?;
                writeln!(
                    writer,
                    "Receipt: {}",
                    terminal_safe(&receipt_path.to_string_lossy()),
                )?;
                if recovered.snapshot.is_some() {
                    writeln!(writer, "The exact receipted generation was admitted.")?;
                } else {
                    writeln!(
                        writer,
                        "No reader was activated; this recovery did not publish a new generation."
                    )?;
                }
                return Ok(());
            }
            emit_envelope(
                &OutputEnvelope::success(
                    report,
                    meta_for_format("recover", self.cli_input.format).with_duration_ms(elapsed_ms),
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
                receipt_path,
                "Native authority recovery finished, but its result could not be delivered.",
            )
        })
    }
}

fn repair_policy(
    requested: &str,
    seed: Option<u64>,
    field: &str,
) -> SearchResult<NativeBuildRetrieval> {
    match (requested, seed) {
        ("exact", None) => Ok(NativeBuildRetrieval::Exact),
        ("hnsw", Some(seed)) => Ok(NativeBuildRetrieval::Hnsw {
            params: HnswParams::default(),
            seed,
        }),
        ("exact", Some(_)) => Err(repair_refused(field, "exact repair forbids an HNSW seed")),
        ("hnsw", None) => Err(repair_refused(
            field,
            "HNSW repair requires an explicit seed",
        )),
        _ => Err(repair_refused(
            field,
            "repair retrieval must be exact or hnsw",
        )),
    }
}

fn prepare_repair(
    cx: &Cx,
    input: &CliInput,
    max_image_bytes: usize,
) -> SearchResult<PreparedRepair> {
    retained_search_checkpoint(cx)?;
    let receipt = NativeGenerationReceipt::read(
        input
            .authority_receipt
            .as_deref()
            .ok_or_else(|| repair_refused("receipt", "a trusted receipt is required"))?,
    )?;
    let requested = input
        .authority_repair_retrieval
        .as_deref()
        .ok_or_else(|| repair_refused("retrieval", "--repair-retrieval exact|hnsw is required"))?;
    let primary_policy = repair_policy(requested, input.authority_repair_hnsw_seed, "retrieval")?;
    let quality_policy = if receipt.quality_identity.is_some() {
        let requested = input
            .authority_repair_quality_retrieval
            .as_deref()
            .unwrap_or(requested);
        let seed = if requested == "hnsw" {
            input
                .authority_repair_quality_hnsw_seed
                .or(input.authority_repair_hnsw_seed)
        } else {
            input.authority_repair_quality_hnsw_seed
        };
        Some(repair_policy(requested, seed, "quality_retrieval")?)
    } else {
        if input.authority_repair_quality_retrieval.is_some()
            || input.authority_repair_quality_hnsw_seed.is_some()
        {
            return Err(repair_refused(
                "quality_retrieval",
                "quality repair policy and seed require a two-tier selection",
            ));
        }
        None
    };
    let sequence = receipt.generation.sequence.checked_add(1).ok_or_else(|| {
        repair_refused(
            "generation",
            "the artifact generation sequence is exhausted",
        )
    })?;
    let work = new_destination(input.authority_work_dir.as_deref().ok_or_else(|| {
        repair_refused("work_dir", "--authority-work-dir must name a new directory")
    })?)?;
    let output_receipt =
        new_destination(input.authority_output_receipt.as_deref().ok_or_else(|| {
            repair_refused(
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
            return Err(repair_refused(
                "destinations",
                "root, work directory and output receipt must be disjoint",
            ));
        }
    }
    let root = QualifiedGenerationRoot::admit(
        &receipt.root,
        GenerationRootAnchorLayout::new(AUTHORITY_PUBLISHER_LOCK_BYTES_V1).map_err(repair_error)?,
    )
    .map_err(repair_error)?;
    // This is an expected-current source/vector open, never an ordinary reader
    // open. A missing or corrupt ANN cannot prevent an otherwise valid repair.
    let source = receipt.open_recovery_vectors_on_root(cx, &root, max_image_bytes)?;
    let authority_sequence = source
        .source()
        .authority()
        .next_sequence()
        .map_err(repair_error)?;
    Ok(PreparedRepair {
        receipt,
        root,
        source,
        work,
        output_receipt,
        sequence,
        authority_sequence,
        primary_policy,
        quality_policy,
    })
}

#[allow(clippy::too_many_lines)]
fn publish_repair(
    cx: &Cx,
    prepared: &PreparedRepair,
    built: &NativeBuiltExactGeneration,
    max_image_bytes: usize,
) -> SearchResult<serde_json::Value> {
    retained_search_checkpoint(cx)?;
    let source = prepared.source.source();
    let retained = source.retained_source();
    let coverage = match source.topology() {
        NativeGenerationTopology::PartialQuality { .. } => VectorCohortCoverage::PartialQuality,
        _ => VectorCohortCoverage::Complete,
    };
    if built.binding().generation().sequence != prepared.sequence
        || built.binding().frozen_identity() != &prepared.receipt.identity
        || built
            .quality_binding()
            .map(|binding| binding.frozen_identity())
            != prepared.receipt.quality_identity.as_ref()
        || built.metadata().vector_artifacts[0].embedder_tier != source.tier()
        || built.metadata().commit_range != source.metadata().commit_range
        || built.metadata().total_documents != source.metadata().total_documents
        || built.coverage() != coverage
        || built.retrieval_configuration() != prepared.primary_policy
        || built.quality_retrieval_configuration() != prepared.quality_policy
    {
        return Err(repair_refused(
            "successor",
            "repair must preserve source, coverage and producer identities in a newer generation with the requested retrieval policies",
        ));
    }
    let identity = WriterIdentityV1::for_current_process().map_err(repair_error)?;
    let object_id = new_generation(1)?.nonce;
    let mut fence = Sha256::new();
    fence.update(b"frankensearch.fsfs.authority-repair.v1");
    fence.update(identity.writer_id);
    fence.update(identity.nonce);
    fence.update(object_id);
    let candidate = built
        .candidate(
            object_id,
            Some(source.authority()),
            GenerationAuthorityActionV1::Repair,
            fence.finalize().into(),
        )
        .map_err(repair_error)?;
    if candidate.manifest().document_set_sha256() != retained.manifest().document_set_sha256()
        || candidate.manifest().source_checkpoint_sha256()
            != retained.manifest().source_checkpoint_sha256()
    {
        return Err(repair_refused(
            "source",
            "repair must preserve the complete authenticated document set and source checkpoint",
        ));
    }
    if coverage == VectorCohortCoverage::PartialQuality {
        let quality_ids = source.partial_quality_document_ids(cx)?;
        let preview = built.preview_candidate(cx, &candidate)?;
        if preview.partial_quality_document_ids(cx)? != quality_ids {
            return Err(repair_refused(
                "coverage",
                "repair must preserve the exact authenticated quality subset",
            ));
        }
    }
    if candidate
        .manifest()
        .components()
        .ann
        .is_some_and(|ann| Some(ann) == retained.manifest().components().ann)
    {
        return Err(repair_refused(
            "ann",
            "repair must use a new ANN object address",
        ));
    }
    if built.component_bytes(GenerationComponentRole::Lexical) != Some(retained.lexical_bytes()) {
        return Err(repair_refused(
            "source",
            "retained-vector repair must preserve exact Quill bytes",
        ));
    }
    if candidate.owned_image_bytes() > u64::try_from(max_image_bytes).unwrap_or(u64::MAX) {
        return Err(repair_refused(
            "image_budget",
            "complete repair generation exceeds the encoded-image budget",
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
            root_id: retained.root_id(),
            expected: retained.authority_pair(),
            writer_id: identity.writer_id,
            attempt_id: new_generation(1)?.nonce,
            idempotency_key: new_generation(1)?.nonce,
            max_image_bytes,
            reconcile_unknown: true,
        },
    )
    .map_err(|error| recovery_failure(repair_error(error), &prepared.output_receipt))?;
    let selected = published.receipt;
    let quality_documents = match selected.topology() {
        NativeGenerationTopology::FastOnly => 0,
        NativeGenerationTopology::QualityOnly | NativeGenerationTopology::FullProgressive => {
            selected.documents
        }
        NativeGenerationTopology::PartialQuality {
            quality_documents, ..
        } => quality_documents,
    };
    let (primary_retrieval, primary_hnsw_seed) = repair_policy_report(prepared.primary_policy);
    let (quality_retrieval, quality_hnsw_seed) = prepared
        .quality_policy
        .map(repair_policy_report)
        .map_or((None, None), |(policy, seed)| (Some(policy), seed));
    Ok(serde_json::json!({
        "backend": "native_authority",
        "operation": "repair",
        "source": "authenticated_retained_vectors",
        "vectors_reused": true,
        "model_inference": false,
        "publication": "committed",
        "serving": "activated",
        "generation_changed": true,
        "documents": selected.documents,
        "topology_before": prepared.receipt.topology_name(),
        "topology": selected.topology_name(),
        "quality_documents": quality_documents,
        "generation": selected.generation,
        "authority_sequence": prepared.authority_sequence,
        "authority": &selected.authority,
        "authority_sha256": sha256_digest_hex(Sha256::digest(&selected.authority)),
        "root_id": selected.root_id,
        "source_checkpoint": &source.metadata().commit_range,
        "primary_retrieval": primary_retrieval,
        "quality_retrieval": quality_retrieval,
        "primary_hnsw_seed": primary_hnsw_seed,
        "quality_hnsw_seed": quality_hnsw_seed,
        "receipt": &prepared.output_receipt,
        "output_receipt_written": true,
    }))
}

const fn repair_policy_report(policy: NativeBuildRetrieval) -> (&'static str, Option<u64>) {
    match policy {
        NativeBuildRetrieval::Exact => ("exact", None),
        NativeBuildRetrieval::Hnsw { seed, .. } => ("hnsw", Some(seed)),
    }
}
