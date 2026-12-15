//! Reconcile publication receipts or explicitly repair a native generation.
//!
//! The synchronous reconciliation boundary preserves commit knowledge even if
//! reader admission or result delivery subsequently fails. Recovery never
//! adopts a successor in place of the exact receipted attempt. Repair separately
//! builds an immutable successor from authenticated source and vectors without
//! requiring the selected ANN image. The default reuses retained vector bits;
//! explicit source repair reembeds bounded retained inputs with matching local
//! producers when vector images are damaged too. Explicit quality completion
//! admits retained source separately and rebuilds both tiers with full coverage.

use std::fs;
use std::future::Future;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use asupersync::Cx;
use frankensearch::IndexableDocument;
use frankensearch::native_ann::builder::{
    NativeBuildPrecision, NativeBuildRetrieval, NativeBuiltExactGeneration, NativeIndexBuilder,
};
use frankensearch::native_ann::{
    NativeGenerationPublication, NativeGenerationQualityCompletionSource, NativeGenerationReceipt,
    NativeGenerationSource, NativeGenerationTopology, NativeGenerationVectorSource,
    publish_native_generation, recover_native_generation,
};
use frankensearch_core::generation::{
    FrozenEmbeddingIdentityBundleV1, GenerationAuthorityActionV1, GenerationComponentRole,
    GenerationManifest, QuantizationFormat,
};
use frankensearch_core::{Embedder, EmbedderTierTag, SearchError, SearchResult, with_cancellation};
use frankensearch_index::generation_root::authority_publisher::{
    AUTHORITY_PUBLISHER_LOCK_BYTES_V1, WriterIdentityV1,
};
use frankensearch_index::generation_root::generation_reader::OpenedGenerationSourceV1;
use frankensearch_index::generation_root::{GenerationRootAnchorLayout, QualifiedGenerationRoot};
use frankensearch_index::native_hnsw::HnswParams;
use frankensearch_index::vector_cohort::VectorCohortCoverage;
use sha2::{Digest as _, Sha256};

use super::authority_delete::{new_destination, new_generation};
use super::authority_search::{DEFAULT_IMAGE_BYTES, DEFAULT_SOURCE_BYTES};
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

const MAX_REPAIR_DOCUMENTS: usize = 100_000;
const MAX_REPAIR_BATCH_INPUT_BYTES: usize = 16 * 1024 * 1024;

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
    source: RepairSource,
    work: PathBuf,
    output_receipt: PathBuf,
    sequence: u64,
    authority_sequence: u64,
    primary_policy: NativeBuildRetrieval,
    quality_policy: Option<NativeBuildRetrieval>,
}

enum RepairSource {
    Vectors(NativeGenerationVectorSource),
    Documents {
        source: NativeGenerationSource,
        documents: Vec<IndexableDocument>,
    },
    CompleteQuality {
        source: NativeGenerationQualityCompletionSource,
        documents: Vec<IndexableDocument>,
    },
}

impl RepairSource {
    fn facts(&self, cx: &Cx) -> SearchResult<RepairSourceFacts<'_>> {
        match self {
            Self::Vectors(source) => RepairSourceFacts::preserving(cx, source.source()),
            Self::Documents { source, .. } => RepairSourceFacts::preserving(cx, source),
            Self::CompleteQuality { source, .. } => Ok(RepairSourceFacts {
                retained: source.retained_source(),
                metadata: source.metadata(),
                tier: EmbedderTierTag::Fast,
                // This describes the explicitly requested successor, not the
                // health or recoverable membership of the damaged predecessor.
                coverage: VectorCohortCoverage::Complete,
                quality_document_ids: None,
            }),
        }
    }

    const fn vectors_reused(&self) -> bool {
        matches!(self, Self::Vectors(_))
    }

    const fn quality_completed(&self) -> bool {
        matches!(self, Self::CompleteQuality { .. })
    }
}

struct RepairSourceFacts<'a> {
    retained: &'a Arc<OpenedGenerationSourceV1>,
    metadata: &'a GenerationManifest,
    tier: EmbedderTierTag,
    coverage: VectorCohortCoverage,
    quality_document_ids: Option<Vec<String>>,
}

impl<'a> RepairSourceFacts<'a> {
    fn preserving(cx: &Cx, source: &'a NativeGenerationSource) -> SearchResult<Self> {
        let (coverage, quality_document_ids) = match source.topology() {
            NativeGenerationTopology::PartialQuality { .. } => (
                VectorCohortCoverage::PartialQuality,
                Some(source.partial_quality_document_ids(cx)?),
            ),
            _ => (VectorCohortCoverage::Complete, None),
        };
        Ok(Self {
            retained: source.retained_source(),
            metadata: source.metadata(),
            tier: source.tier(),
            coverage,
            quality_document_ids,
        })
    }
}

/// Preserve a native operation's publication knowledge and its explicit local
/// receipt locator through ordinary public error rendering. This does not mark
/// an error as already emitted: the process still owns its error output.
#[derive(Debug)]
pub struct AuthorityOperationError {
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
    /// Load one installed producer for a native mutation or its doctor check. The
    /// selection must remain usable even when the other tier is unavailable.
    #[allow(clippy::future_not_send)]
    pub(super) async fn load_authority_model(
        &self,
        cx: &Cx,
        tier: EmbedderTierTag,
    ) -> SearchResult<Arc<dyn Embedder>> {
        if !self.cli_input.installed_authority_models_only() {
            return Err(repair_refused(
                "selection",
                "loading an installed producer requires an explicit native authority selection",
            ));
        }
        let mut runtime = self.clone();
        runtime.config.indexing.offline = true;
        runtime.config.pressure.degradation_override = runtime
            .cli_input
            .overrides
            .degradation_override
            .unwrap_or(runtime.config.pressure.degradation_override);
        let load = move || match tier {
            EmbedderTierTag::Fast => runtime.resolve_fast_embedder(),
            EmbedderTierTag::Quality => runtime.resolve_quality_embedder()?.ok_or_else(|| {
                SearchError::EmbedderUnavailable {
                    model: runtime.config.indexing.quality_model.clone(),
                    reason: "this authority update requires an installed quality producer"
                        .to_owned(),
                }
            }),
        };
        if cx.blocking_pool_handle().is_some() {
            Self::search_blocking(cx, load).await?
        } else {
            load()
        }
    }

    #[allow(clippy::future_not_send)]
    pub(super) async fn run_authority_repair(&self, cx: &Cx) -> SearchResult<()> {
        self.run_authority_repair_with_writer(cx, &mut io::stdout())
            .await
    }

    #[allow(clippy::future_not_send)]
    pub(super) async fn run_authority_repair_with_writer<W: Write>(
        &self,
        cx: &Cx,
        writer: &mut W,
    ) -> SearchResult<()> {
        let load = |tier| self.load_authority_model(cx, tier);
        Box::pin(self.run_authority_repair_with_writer_and_loader(cx, writer, load)).await
    }

    #[allow(clippy::future_not_send, clippy::too_many_lines)]
    pub(super) async fn run_authority_repair_with_writer_and_loader<W, F, Fut>(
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
        retained_search_checkpoint(cx)?;
        if self.cli_input.command != CliCommand::Repair {
            return Err(repair_refused(
                "operation",
                "use repair with a trusted authority receipt",
            ));
        }
        if self
            .cli_input
            .overrides
            .degradation_override
            .unwrap_or(self.config.pressure.degradation_override)
            == DegradationOverrideMode::ForcePaused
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
        drop(workload);
        let (prepared, built) = if prepared.source.vectors_reused() {
            control.admit_work(cx, "authority_repair.build").await?;
            let workload = self
                .workload_scheduler
                .acquire(cx, WorkloadClass::Ingest)
                .await?;
            let context = cx.clone();
            let restore_from_vectors = move || {
                let RepairSource::Vectors(source) = &prepared.source else {
                    return Err(repair_refused("source", "retained vectors are required"));
                };
                // This source capability admits actual source/vector images
                // without opening the damaged ANN or exporting document bodies.
                let built = source.rebuild(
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
            let rebuilt = if cx.blocking_pool_handle().is_some() {
                Self::search_blocking(cx, restore_from_vectors).await??
            } else {
                restore_from_vectors()?
            };
            drop(workload);
            rebuilt
        } else {
            Box::pin(self.rebuild_authority_source(
                cx,
                prepared,
                &mut control,
                &mut load,
                max_image_bytes,
            ))
            .await?
        };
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
                    "Publication: committed; generation {}",
                    report["generation"]["sequence"],
                )?;
                if prepared.source.vectors_reused() {
                    writeln!(writer, "Retained vectors reused without model inference.")?;
                } else {
                    writeln!(
                        writer,
                        "Vectors rebuilt from retained source with matching producers."
                    )?;
                }
                if prepared.source.quality_completed() {
                    writeln!(
                        writer,
                        "Quality coverage completed for every retained document."
                    )?;
                }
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

    #[allow(clippy::future_not_send, clippy::too_many_lines)]
    async fn rebuild_authority_source<F, Fut>(
        &self,
        cx: &Cx,
        mut prepared: PreparedRepair,
        control: &mut IndexRunControl,
        load: &mut F,
        max_image_bytes: usize,
    ) -> SearchResult<(PreparedRepair, NativeBuiltExactGeneration)>
    where
        F: FnMut(EmbedderTierTag) -> Fut,
        Fut: Future<Output = SearchResult<Arc<dyn Embedder>>>,
    {
        self.validate_source_repair_policy(&prepared.receipt)?;
        let batch_size = self.config.indexing.embedding_batch_size;
        if !(1..=MAX_REPAIR_DOCUMENTS).contains(&batch_size) {
            return Err(repair_refused(
                "batch_size",
                "embedding batch size must be 1..=100000",
            ));
        }
        let primary_precision = repair_precision(&prepared.receipt.identity)?;
        let quality_precision = prepared
            .receipt
            .quality_identity
            .as_ref()
            .map(repair_precision)
            .transpose()?;
        let (source_checkpoint, quality_ids) = {
            let facts = prepared.source.facts(cx)?;
            (
                facts.metadata.commit_range.clone(),
                facts.quality_document_ids,
            )
        };
        control
            .admit_work(cx, "authority_repair.primary_model")
            .await?;
        let primary = with_cancellation(
            cx,
            "fsfs.authority_repair.primary_model",
            load(prepared.receipt.tier),
        )
        .await?;
        retained_search_checkpoint(cx)?;
        admit_repair_model(&prepared.receipt.identity, primary.as_ref())?;
        let quality = if let Some(identity) = &prepared.receipt.quality_identity {
            control
                .admit_work(cx, "authority_repair.quality_model")
                .await?;
            let provider = with_cancellation(
                cx,
                "fsfs.authority_repair.quality_model",
                load(EmbedderTierTag::Quality),
            )
            .await?;
            retained_search_checkpoint(cx)?;
            admit_repair_model(identity, provider.as_ref())?;
            Some(provider)
        } else {
            None
        };
        // Loading another provider cannot change an already admitted producer
        // before the builder freezes it. Recheck both together before staging.
        admit_repair_models(&prepared.receipt, primary.as_ref(), quality.as_deref())?;
        retained_search_checkpoint(cx)?;
        let documents = match &mut prepared.source {
            RepairSource::Documents { documents, .. }
            | RepairSource::CompleteQuality { documents, .. } => documents,
            RepairSource::Vectors(_) => {
                return Err(repair_refused(
                    "source",
                    "retained source documents are required",
                ));
            }
        };
        let mut builder = NativeIndexBuilder::new(
            &prepared.work,
            new_generation(prepared.sequence)?,
            Arc::clone(&primary),
        )?
        .with_batch_size(batch_size)?
        .with_max_batch_input_bytes(MAX_REPAIR_BATCH_INPUT_BYTES)?
        .with_fast_storage(primary_precision, prepared.primary_policy)
        .add_documents(std::mem::take(documents));
        if let Some(provider) = &quality {
            builder = builder
                .with_quality_embedder(Arc::clone(provider))?
                .with_quality_storage(
                    quality_precision
                        .ok_or_else(|| repair_refused("precision", "missing quality precision"))?,
                    prepared
                        .quality_policy
                        .ok_or_else(|| repair_refused("retrieval", "missing quality retrieval"))?,
                )?;
        }
        if let Some(pool) = self
            .search_blocking_pool
            .clone()
            .or_else(|| cx.blocking_pool_handle())
        {
            builder = builder.with_blocking_pool(pool);
        }
        control
            .admit_work(cx, "authority_repair.source_build")
            .await?;
        let workload = self
            .workload_scheduler
            .acquire(cx, WorkloadClass::Embed)
            .await?;
        let built = if let Some(ids) = quality_ids {
            Box::pin(builder.build_partial_quality_generation(
                cx,
                source_checkpoint,
                ids,
                max_image_bytes,
            ))
            .await?
        } else if quality.is_some() {
            Box::pin(builder.build_progressive_generation(cx, source_checkpoint, max_image_bytes))
                .await?
        } else {
            Box::pin(builder.build_exact_generation(
                cx,
                prepared.receipt.tier,
                source_checkpoint,
                max_image_bytes,
            ))
            .await?
        };
        drop(workload);
        retained_search_checkpoint(cx)?;
        admit_repair_models(&prepared.receipt, primary.as_ref(), quality.as_deref())?;
        Ok((prepared, built))
    }

    fn validate_source_repair_policy(&self, receipt: &NativeGenerationReceipt) -> SearchResult<()> {
        let policy = self
            .cli_input
            .overrides
            .degradation_override
            .unwrap_or(self.config.pressure.degradation_override);
        if matches!(
            policy,
            DegradationOverrideMode::ForcePaused
                | DegradationOverrideMode::ForceMetadataOnly
                | DegradationOverrideMode::ForceLexicalOnly
        ) {
            return Err(repair_refused(
                "policy",
                "source repair requires semantic inference to be enabled",
            ));
        }
        let needs_quality =
            receipt.tier == EmbedderTierTag::Quality || receipt.quality_identity.is_some();
        if needs_quality
            && (policy == DegradationOverrideMode::ForceEmbedDeferred
                || self.indexing_quality_deferral.is_some()
                || self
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
                    .quality_circuit_open
                    .unwrap_or(self.config.pressure.quality_circuit_open))
        {
            return Err(repair_refused(
                "policy",
                "source repair must preserve its quality tier; quality inference cannot be disabled, deferred or circuit-open",
            ));
        }
        Ok(())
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

#[allow(clippy::too_many_lines)]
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
    // Recovery capabilities never admit the damaged derived images they
    // replace. Each keeps the exact source and originally observed authority.
    let source = if input.authority_repair_from_source {
        if receipt.documents > MAX_REPAIR_DOCUMENTS as u64 {
            return Err(repair_refused(
                "source",
                "retained source exceeds 100000 documents",
            ));
        }
        let max_source_bytes = input
            .authority_max_source_bytes
            .unwrap_or(DEFAULT_SOURCE_BYTES);
        let source = if input.complete_quality {
            let source = open_quality_completion_source(cx, &root, &receipt, max_image_bytes)?;
            // Refuse exhausted publication sequences before exporting bodies.
            source.authority().next_sequence().map_err(repair_error)?;
            let documents = source.source_documents(cx, max_source_bytes)?;
            RepairSource::CompleteQuality { source, documents }
        } else {
            let source = receipt.open_recovery_source_on_root(cx, &root, max_image_bytes)?;
            source.authority().next_sequence().map_err(repair_error)?;
            let documents = source.source_documents(cx, max_source_bytes)?;
            RepairSource::Documents { source, documents }
        };
        let documents = match &source {
            RepairSource::Documents { documents, .. }
            | RepairSource::CompleteQuality { documents, .. } => documents,
            RepairSource::Vectors(_) => {
                return Err(repair_refused(
                    "source",
                    "source repair requires retained documents",
                ));
            }
        };
        if u64::try_from(documents.len()).unwrap_or(u64::MAX) != receipt.documents {
            return Err(repair_refused(
                "source",
                "retained source does not cover the selected generation",
            ));
        }
        for document in documents {
            retained_search_checkpoint(cx)?;
            if document.content.len() > MAX_REPAIR_BATCH_INPUT_BYTES {
                return Err(repair_refused(
                    "source",
                    "a retained document exceeds the 16 MiB inference input limit; repair never truncates stored content",
                ));
            }
        }
        source
    } else {
        RepairSource::Vectors(receipt.open_recovery_vectors_on_root(cx, &root, max_image_bytes)?)
    };
    let authority_sequence = source
        .facts(cx)?
        .retained
        .head()
        .authority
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

fn open_quality_completion_source(
    cx: &Cx,
    root: &QualifiedGenerationRoot,
    receipt: &NativeGenerationReceipt,
    max_image_bytes: usize,
) -> SearchResult<NativeGenerationQualityCompletionSource> {
    if receipt.quality_documents.is_none() || receipt.tier != EmbedderTierTag::Fast {
        return Err(repair_refused(
            "quality_completion",
            "quality-completing source repair requires a partial-quality selection",
        ));
    }
    let (opened, budget) =
        receipt.open_recovery_source_images_on_root(cx, root, max_image_bytes)?;
    let quality = receipt.quality_binding()?.ok_or_else(|| {
        repair_refused(
            "identity",
            "partial-quality repair requires its quality identity",
        )
    })?;
    let source = NativeGenerationQualityCompletionSource::admit(
        cx,
        opened,
        &receipt.binding()?,
        &quality,
        budget,
    );
    retained_search_checkpoint(cx)?;
    let source = source?;
    if source.metadata().total_documents != receipt.documents {
        return Err(repair_refused(
            "source",
            "retained source does not cover the selected generation",
        ));
    }
    Ok(source)
}

fn repair_precision(
    identity: &FrozenEmbeddingIdentityBundleV1,
) -> SearchResult<NativeBuildPrecision> {
    match identity.identity.storage.quantization {
        QuantizationFormat::F32 => Ok(NativeBuildPrecision::F32),
        QuantizationFormat::F16 => Ok(NativeBuildPrecision::F16),
        _ => Err(repair_refused(
            "precision",
            "source repair requires retained F32 or F16 persistence",
        )),
    }
}

fn admit_repair_model(
    expected: &FrozenEmbeddingIdentityBundleV1,
    model: &dyn Embedder,
) -> SearchResult<()> {
    let mut identity = model.identity()?.clone();
    identity.validate()?;
    if usize::try_from(identity.space.dimension).ok() != Some(model.dimension()) {
        return Err(repair_refused(
            "identity",
            "the repair provider dimension differs from its complete identity",
        ));
    }
    // Providers advertise their raw output encoding. Rebuilding preserves the
    // selected persistent precision without relaxing producer, space or input
    // identity. Prepared retained content is never reinterpreted or migrated.
    "fsvi-v2".clone_into(&mut identity.storage.format);
    identity.storage.quantization = expected.identity.storage.quantization;
    "little-endian".clone_into(&mut identity.storage.endianness);
    if &identity.freeze()? != expected {
        return Err(repair_refused(
            "identity",
            "source repair requires the exact selected producer and prepared-input identity",
        ));
    }
    Ok(())
}

fn admit_repair_models(
    receipt: &NativeGenerationReceipt,
    primary: &dyn Embedder,
    quality: Option<&dyn Embedder>,
) -> SearchResult<()> {
    admit_repair_model(&receipt.identity, primary)?;
    match (&receipt.quality_identity, quality) {
        (Some(identity), Some(provider)) => admit_repair_model(identity, provider),
        (None, None) => Ok(()),
        _ => Err(repair_refused(
            "identity",
            "repair providers must match the selected tier topology",
        )),
    }
}

#[allow(clippy::too_many_lines)]
fn publish_repair(
    cx: &Cx,
    prepared: &PreparedRepair,
    built: &NativeBuiltExactGeneration,
    max_image_bytes: usize,
) -> SearchResult<serde_json::Value> {
    retained_search_checkpoint(cx)?;
    let source = prepared.source.facts(cx)?;
    let retained = source.retained;
    if built.binding().generation().sequence != prepared.sequence
        || built.binding().frozen_identity() != &prepared.receipt.identity
        || built
            .quality_binding()
            .map(|binding| binding.frozen_identity())
            != prepared.receipt.quality_identity.as_ref()
        || built.metadata().vector_artifacts[0].embedder_tier != source.tier
        || built.metadata().commit_range != source.metadata.commit_range
        || built.metadata().total_documents != source.metadata.total_documents
        || built.coverage() != source.coverage
        || built.retrieval_configuration() != prepared.primary_policy
        || built.quality_retrieval_configuration() != prepared.quality_policy
    {
        return Err(repair_refused(
            "successor",
            "repair must preserve source and producer identities in a newer generation with the requested coverage and retrieval policies",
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
            Some(retained.head().authority),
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
    if let Some(quality_ids) = &source.quality_document_ids {
        let preview = built.preview_candidate(cx, &candidate)?;
        if &preview.partial_quality_document_ids(cx)? != quality_ids {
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
    if prepared.source.vectors_reused()
        && built.component_bytes(GenerationComponentRole::Lexical) != Some(retained.lexical_bytes())
    {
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
        &NativeGenerationPublication {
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
    let vectors_reused = prepared.source.vectors_reused();
    Ok(serde_json::json!({
        "backend": "native_authority",
        "operation": "repair",
        "source": if vectors_reused { "authenticated_retained_vectors" } else { "authenticated_retained_source" },
        "vectors_reused": vectors_reused,
        "quality_completed": prepared.source.quality_completed(),
        "model_inference": !vectors_reused && selected.documents != 0,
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
        "source_checkpoint": &source.metadata.commit_range,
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
