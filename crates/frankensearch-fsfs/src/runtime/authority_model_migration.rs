//! Replace producers from an intact native authority's retained inputs.
//! Ordinary updates and source repair still require the original identities.

use std::future::Future;
use std::io::{self, Write};
use std::sync::Arc;
use std::time::Instant;

use asupersync::Cx;
use frankensearch::native_ann::NativeGenerationReceipt;
use frankensearch::native_ann::builder::{
    NativeBuiltExactGeneration, NativeIndexUpdate, NativePartialQualityUpdate,
};
use frankensearch_core::generation::{EmbeddingSpaceKindV1, FrozenEmbeddingIdentityBundleV1};
use frankensearch_core::recovery_plan::SemanticReadiness;
use frankensearch_core::traits::ModelTier;
use frankensearch_core::{Embedder, EmbedderTierTag, SearchError, SearchResult, with_cancellation};
use frankensearch_index::vector_cohort::VectorCohortCoverage;
use serde::Serialize;
use sha2::{Digest as _, Sha256};

use super::authority_delete::new_generation;
use super::authority_fast_completion::{
    MAX_BATCH_INPUT_BYTES, MAX_DOCUMENTS, RetainedIndexBuild, prepare_retained_build,
    publish_retained_build,
};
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
use crate::{CliCommand, OutputFormat};

fn refused(reason: &str) -> SearchError {
    SearchError::InvalidConfig {
        field: "index.authority_migrate_model".into(),
        value: "native_receipt".into(),
        reason: reason.into(),
    }
}

struct Target {
    provider: Arc<dyn Embedder>,
    raw_fingerprint: String,
    binding: FrozenEmbeddingIdentityBundleV1,
}

impl Target {
    fn admit(
        provider: Arc<dyn Embedder>,
        previous: &FrozenEmbeddingIdentityBundleV1,
    ) -> SearchResult<Self> {
        let target = Self::inspect(provider, previous)?;
        if target.binding.identity.input != previous.identity.input {
            return Err(refused(
                "each replacement must accept its tier's retained prepared-input contract",
            ));
        }
        Ok(target)
    }

    fn inspect(
        provider: Arc<dyn Embedder>,
        previous: &FrozenEmbeddingIdentityBundleV1,
    ) -> SearchResult<Self> {
        let mut identity = provider.identity()?.clone();
        identity.validate()?;
        if !provider.is_semantic()
            || identity.space.kind != EmbeddingSpaceKindV1::Semantic
            || usize::try_from(identity.space.dimension).ok() != Some(provider.dimension())
        {
            return Err(refused(
                "each replacement must be a semantic producer with a verified dimension",
            ));
        }
        // Pin the raw producer before normalizing just the FSVI persistence
        // fields. Retain each tier's own precision, including F16.
        let raw_fingerprint = identity.fingerprint();
        "fsvi-v2".clone_into(&mut identity.storage.format);
        identity.storage.quantization = previous.identity.storage.quantization;
        "little-endian".clone_into(&mut identity.storage.endianness);
        Ok(Self {
            provider,
            raw_fingerprint,
            binding: identity.freeze()?,
        })
    }

    fn verify(&self) -> SearchResult<()> {
        let identity = self.provider.identity()?;
        identity.validate()?;
        if identity.fingerprint() != self.raw_fingerprint
            || !self.provider.is_semantic()
            || usize::try_from(identity.space.dimension).ok() != Some(self.provider.dimension())
        {
            return Err(refused(
                "a selected producer changed during model migration",
            ));
        }
        Ok(())
    }
}

struct Targets {
    primary: Target,
    quality: Option<Target>,
}

enum Plan {
    Complete(NativeIndexUpdate),
    Partial(NativePartialQualityUpdate),
}

impl Targets {
    fn verify(&self) -> SearchResult<()> {
        self.primary.verify()?;
        if let Some(quality) = &self.quality {
            quality.verify()?;
        }
        Ok(())
    }

    fn plan(
        &self,
        cx: &Cx,
        base: &RetainedIndexBuild,
        batch_size: usize,
        max_source_bytes: usize,
    ) -> SearchResult<Plan> {
        self.verify()?;
        let primary = Arc::clone(&self.primary.provider);
        let quality = self.quality.as_ref().map(|q| Arc::clone(&q.provider));
        let generation = new_generation(base.sequence)?;
        if base.receipt.quality_documents.is_some() {
            let update = base
                .snapshot
                .begin_partial_quality_model_migration(
                    cx,
                    &base.work,
                    generation,
                    primary,
                    quality.ok_or_else(|| refused("partial coverage requires a quality model"))?,
                    max_source_bytes,
                )?
                .with_batch_size(batch_size)?
                .with_max_batch_input_bytes(MAX_BATCH_INPUT_BYTES)?;
            Ok(Plan::Partial(update))
        } else {
            let update = base
                .snapshot
                .begin_model_migration(
                    cx,
                    &base.work,
                    generation,
                    primary,
                    quality,
                    max_source_bytes,
                )?
                .with_batch_size(batch_size)?
                .with_max_batch_input_bytes(MAX_BATCH_INPUT_BYTES)?;
            Ok(Plan::Complete(update))
        }
    }

    fn validate_successor(
        &self,
        base: &RetainedIndexBuild,
        built: &NativeBuiltExactGeneration,
    ) -> SearchResult<()> {
        self.verify()?;
        let coverage = if base.receipt.quality_documents.is_some() {
            VectorCohortCoverage::PartialQuality
        } else {
            VectorCohortCoverage::Complete
        };
        if built.binding().frozen_identity() != &self.primary.binding
            || built.quality_binding().map(|b| b.frozen_identity())
                != self.quality.as_ref().map(|q| &q.binding)
            || built.binding().generation().sequence != base.sequence
            || built.metadata().total_documents != base.receipt.documents
            || built.metadata().commit_range != base.snapshot.metadata().commit_range
            || built.metadata().vector_artifacts[0].embedder_tier != base.receipt.tier
            || built.coverage() != coverage
            || built.retrieval_configuration() != base.snapshot.retrieval_configuration()
            || built.quality_retrieval_configuration()
                != base.snapshot.quality_retrieval_configuration()
        {
            return Err(refused(
                "migration changed the admitted producer, source, coverage or retrieval contract",
            ));
        }
        Ok(())
    }
}

#[derive(Serialize, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum ModelComparison {
    Unchanged,
    Reembed,
    InputChanged,
    Unavailable,
}

impl ModelComparison {
    const fn description(self) -> &'static str {
        match self {
            Self::Unchanged => "unchanged",
            Self::Reembed => "producer changed, re-embedding required",
            Self::InputChanged => "prepared input changed",
            Self::Unavailable => "producer unavailable",
        }
    }
}

#[derive(Serialize)]
struct TierCheck {
    tier: &'static str,
    documents: u64,
    comparison: ModelComparison,
    #[serde(skip_serializing_if = "Option::is_none")]
    configured_identity_sha256: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reason_code: Option<&'static str>,
}

/// The authority commits the entire selected generation, including source
/// and coverage. Each normalized target contributes one fixed-width SHA-256
/// fingerprint in receipt order. Paths and configuration labels are irrelevant.
fn migration_digest<'a>(
    receipt: &NativeGenerationReceipt,
    targets: impl IntoIterator<Item = &'a str>,
) -> String {
    let mut hash = Sha256::new();
    hash.update(b"frankensearch.fsfs.authority-migration-check.v1");
    hash.update(receipt.root_id);
    hash.update(Sha256::digest(&receipt.authority));
    for fingerprint in targets {
        hash.update(fingerprint.as_bytes());
    }
    sha256_digest_hex(hash.finalize())
}

/// Keep the proposed operation separate from a completed migration report.
/// Neither a successful load nor matching fingerprints prove a query succeeded.
#[derive(Serialize)]
pub(super) struct MigrationCheck {
    tiers: Vec<TierCheck>,
    next_step: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    migration_sha256: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    argv_template: Option<Vec<String>>,
}

impl MigrationCheck {
    pub(super) fn write_table(&self, writer: &mut impl Write) -> SearchResult<()> {
        for check in &self.tiers {
            writeln!(
                writer,
                "{} model {} ({} documents)",
                check.tier,
                check.comparison.description(),
                check.documents
            )?;
            if let Some(code) = check.reason_code {
                writeln!(writer, "  {code}")?;
            }
        }
        writeln!(writer, "{}", self.next_step)?;
        if let Some(args) = &self.argv_template {
            writeln!(writer, "  {}", args.join(" "))?;
        }
        Ok(())
    }

    fn from_tiers(
        receipt: &NativeGenerationReceipt,
        tiers: Vec<TierCheck>,
        image_budget: usize,
        source_budget: usize,
    ) -> Self {
        let has = |comparison| tiers.iter().any(|check| check.comparison == comparison);
        let mut argv_template = None;
        let mut migration_sha256 = None;
        let next_step = if has(ModelComparison::InputChanged) {
            "Rebuild from freshly prepared source or restore the original producers. The retained inputs are incompatible."
        } else if has(ModelComparison::Unavailable) {
            "Verify the configured local models and their installation, then repeat the check."
        } else if tiers.iter().all(|check| check.documents == 0) {
            "The index has no live documents. Supply source documents before testing semantic retrieval."
        } else if has(ModelComparison::Reembed) {
            // A receipt path or configuration value may contain private text or
            // shell syntax. Never interpolate one into a diagnostic command.
            let digest = migration_digest(
                receipt,
                tiers
                    .iter()
                    .filter_map(|tier| tier.configured_identity_sha256.as_deref()),
            );
            let mut args = [
                "fsfs",
                "index",
                "--migrate-model",
                "--authority-receipt",
                "CURRENT_RECEIPT",
                "--authority-work-dir",
                "NEW_WORK_DIR",
                "--authority-output-receipt",
                "NEW_RECEIPT",
                "--offline",
                "--no-fast-only",
                "--authority-migration-sha256",
            ]
            .into_iter()
            .map(str::to_owned)
            .collect::<Vec<_>>();
            args.extend([
                digest.clone(),
                "--authority-max-image-bytes".to_owned(),
                image_budget.to_string(),
                "--authority-max-source-bytes".to_owned(),
                source_budget.to_string(),
            ]);
            migration_sha256 = Some(digest);
            argv_template = Some(args);
            "To migrate, use the same configuration and current receipt with new work and output paths. Unchanged tiers reuse their vectors."
        } else {
            "All installed producer identities match. No model migration is needed."
        };
        Self {
            tiers,
            next_step,
            migration_sha256,
            argv_template,
        }
    }
}

impl FsfsRuntime {
    fn validate_migration_preflight(&self) -> SearchResult<()> {
        let overrides = &self.cli_input.overrides;
        let policy = overrides
            .degradation_override
            .unwrap_or(self.config.pressure.degradation_override);
        if matches!(
            policy,
            DegradationOverrideMode::ForcePaused
                | DegradationOverrideMode::ForceMetadataOnly
                | DegradationOverrideMode::ForceLexicalOnly
        ) || overrides
            .hard_pause_requested
            .unwrap_or(self.config.pressure.hard_pause_requested)
        {
            return Err(refused(
                "migration requires writes and semantic inference to be enabled",
            ));
        }
        if !(1..=MAX_DOCUMENTS).contains(&self.config.indexing.embedding_batch_size) {
            return Err(refused("embedding batch size must be 1..=100000"));
        }
        Ok(())
    }

    fn validate_migration_quality(&self, receipt: &NativeGenerationReceipt) -> SearchResult<()> {
        let overrides = &self.cli_input.overrides;
        let policy = overrides
            .degradation_override
            .unwrap_or(self.config.pressure.degradation_override);
        if (receipt.tier == EmbedderTierTag::Quality || receipt.quality_identity.is_some())
            && (policy == DegradationOverrideMode::ForceEmbedDeferred
                || self.indexing_quality_deferral.is_some()
                || overrides.fast_only.unwrap_or(self.config.search.fast_only)
                || !overrides
                    .profile
                    .unwrap_or(self.config.pressure.profile)
                    .quality_enabled()
                || overrides
                    .quality_circuit_open
                    .unwrap_or(self.config.pressure.quality_circuit_open))
        {
            return Err(refused(
                "migration of this authority requires its quality tier to be enabled. Use --no-fast-only with a quality-enabled profile and clear quality deferral",
            ));
        }
        Ok(())
    }

    #[allow(clippy::future_not_send)]
    pub(super) async fn check_authority_models<F, Fut>(
        &self,
        cx: &Cx,
        receipt: &NativeGenerationReceipt,
        mut load: F,
    ) -> SearchResult<MigrationCheck>
    where
        F: FnMut(EmbedderTierTag) -> Fut,
        Fut: Future<Output = SearchResult<Arc<dyn Embedder>>>,
    {
        self.validate_migration_preflight()?;
        self.validate_migration_quality(receipt)?;
        let mut tiers = Vec::with_capacity(2);
        let primary = (receipt.tier, &receipt.identity, receipt.documents);
        let quality = receipt.quality_identity.as_ref().map(|identity| {
            (
                EmbedderTierTag::Quality,
                identity,
                receipt.quality_documents.unwrap_or(receipt.documents),
            )
        });
        for (tag, previous, documents) in std::iter::once(primary).chain(quality) {
            retained_search_checkpoint(cx)?;
            let (tier, role) = match tag {
                EmbedderTierTag::Fast => ("fast", ModelTier::Fast),
                EmbedderTierTag::Quality => ("quality", ModelTier::Quality),
            };
            let result = with_cancellation(cx, "fsfs.authority_doctor.model", load(tag))
                .await
                .and_then(|provider| {
                    let target = Target::inspect(provider, previous)?;
                    target.verify()?;
                    Ok(target)
                });
            retained_search_checkpoint(cx)?;
            let (comparison, configured_identity_sha256, reason_code) = match result {
                Ok(target) => {
                    let comparison = if target.binding.identity.input != previous.identity.input {
                        ModelComparison::InputChanged
                    } else if target.binding == *previous {
                        ModelComparison::Unchanged
                    } else {
                        ModelComparison::Reembed
                    };
                    let reason = (comparison != ModelComparison::Unchanged)
                        .then_some(SemanticReadiness::IdentityMismatch.state_code());
                    (comparison, Some(target.binding.fingerprint), reason)
                }
                Err(error @ SearchError::Cancelled { .. }) => return Err(error),
                Err(error) => (
                    ModelComparison::Unavailable,
                    None,
                    Some(Self::doctor_model_error_readiness(&error, role).state_code()),
                ),
            };
            tiers.push(TierCheck {
                tier,
                documents,
                comparison,
                configured_identity_sha256,
                reason_code,
            });
        }
        Ok(MigrationCheck::from_tiers(
            receipt,
            tiers,
            self.cli_input
                .authority_max_image_bytes
                .unwrap_or(DEFAULT_IMAGE_BYTES),
            self.cli_input
                .authority_max_source_bytes
                .unwrap_or(DEFAULT_SOURCE_BYTES),
        ))
    }

    #[allow(clippy::future_not_send)]
    pub(super) async fn run_authority_model_migration(&self, cx: &Cx) -> SearchResult<()> {
        Box::pin(
            self.migrate_authority_with_loader(cx, &mut io::stdout(), |tier| {
                self.load_authority_model(cx, tier)
            }),
        )
        .await
    }

    #[allow(clippy::future_not_send)]
    pub(super) async fn migrate_authority_with_loader<W, F, Fut>(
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
        let input = self.cli_input.clone();
        if input.command != CliCommand::Index || !input.migrate_model {
            return Err(refused(
                "explicit index --migrate-model authorization is required",
            ));
        }
        self.validate_migration_preflight()?;
        let batch_size = self.config.indexing.embedding_batch_size;
        let started = Instant::now();
        let max_image_bytes = input
            .authority_max_image_bytes
            .unwrap_or(DEFAULT_IMAGE_BYTES);
        let max_source_bytes = input
            .authority_max_source_bytes
            .unwrap_or(DEFAULT_SOURCE_BYTES);
        let mut control = IndexRunControl::new(&self.config)?;
        control
            .admit_work(cx, "authority_migration.preflight")
            .await?;
        let context = cx.clone();
        let prepare = move || prepare_retained_build(&context, &input, max_source_bytes);
        let base = if cx.blocking_pool_handle().is_some() {
            Self::search_blocking(cx, prepare).await??
        } else {
            prepare()?
        };
        self.validate_migration_quality(&base.receipt)?;
        control
            .admit_work(cx, "authority_migration.primary")
            .await?;
        let primary = Target::admit(
            with_cancellation(
                cx,
                "fsfs.authority_migration.primary",
                load(base.receipt.tier),
            )
            .await?,
            &base.receipt.identity,
        )?;
        let quality = if let Some(identity) = &base.receipt.quality_identity {
            control
                .admit_work(cx, "authority_migration.quality")
                .await?;
            Some(Target::admit(
                with_cancellation(
                    cx,
                    "fsfs.authority_migration.quality",
                    load(EmbedderTierTag::Quality),
                )
                .await?,
                identity,
            )?)
        } else {
            None
        };
        let digest = migration_digest(
            &base.receipt,
            std::iter::once(primary.binding.fingerprint.as_str())
                .chain(quality.as_ref().map(|q| q.binding.fingerprint.as_str())),
        );
        if self
            .cli_input
            .authority_migration_sha256
            .as_ref()
            .is_some_and(|expected| *expected != digest)
        {
            return Err(refused(
                "the selected authority or installed producers changed since the migration check. Repeat doctor --authority-check-models before migrating",
            ));
        }
        if primary.binding == base.receipt.identity
            && quality.as_ref().map(|q| &q.binding) == base.receipt.quality_identity.as_ref()
        {
            return Err(refused(
                "the selected generation already uses the configured models",
            ));
        }
        let targets = Targets { primary, quality };
        control
            .admit_work(cx, "authority_migration.prepare")
            .await?;
        let context = cx.clone();
        let prepare_plan = move || {
            let plan = targets.plan(&context, &base, batch_size, max_source_bytes)?;
            Ok::<_, SearchError>((base, targets, plan))
        };
        let (base, targets, plan) = if cx.blocking_pool_handle().is_some() {
            Self::search_blocking(cx, prepare_plan).await??
        } else {
            prepare_plan()?
        };
        let workload = self
            .workload_scheduler
            .acquire(cx, WorkloadClass::Embed)
            .await?;
        let pool = self
            .search_blocking_pool
            .clone()
            .or_else(|| cx.blocking_pool_handle());
        let source = base.snapshot.metadata().commit_range.clone();
        let built = match plan {
            Plan::Partial(mut update) => {
                if let Some(pool) = pool {
                    update = update.with_blocking_pool(pool);
                }
                Box::pin(update.build(cx, source, max_image_bytes)).await?
            }
            Plan::Complete(mut update) => {
                if let Some(pool) = pool {
                    update = update.with_blocking_pool(pool);
                }
                if targets.quality.is_some() {
                    Box::pin(update.build_progressive_generation(cx, source, max_image_bytes))
                        .await?
                } else {
                    Box::pin(update.build_exact_generation(
                        cx,
                        base.receipt.tier,
                        source,
                        max_image_bytes,
                    ))
                    .await?
                }
            }
        };
        drop(workload);
        control
            .admit_work(cx, "authority_migration.publish")
            .await?;
        targets.validate_successor(&base, &built)?;
        // Keep publication synchronous. A delivery failure after this point
        // carries the exact committed receipt, never an invitation to retry.
        let selected = publish_retained_build(
            cx,
            &base,
            &built,
            max_image_bytes,
            b"frankensearch.fsfs.authority-model-migration.v1",
        )?;
        let mut report = migration_report(&base, &selected);
        report["migration_sha256"] = serde_json::Value::String(digest);
        let elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
        with_buffered_output(writer, |writer| {
            if self.cli_input.format == OutputFormat::Table {
                writeln!(
                    writer,
                    "Migrated native models for {} documents ({})",
                    selected.documents,
                    selected.topology_name()
                )?;
                writeln!(
                    writer,
                    "Re-embedded {} fast and {} quality vectors",
                    report["fast_vectors_rebuilt"], report["quality_vectors_rebuilt"]
                )?;
                writeln!(
                    writer,
                    "Selection receipt: {}",
                    terminal_safe(&base.output_receipt.to_string_lossy())
                )?;
                return Ok(());
            }
            emit_envelope(
                &OutputEnvelope::success(
                    report.clone(),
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
                report,
                &base.output_receipt,
                "Native model migration committed, but its result could not be delivered.",
            )
        })
    }
}

fn migration_report(
    base: &RetainedIndexBuild,
    selected: &NativeGenerationReceipt,
) -> serde_json::Value {
    let previous = &base.receipt;
    let fast = previous.tier == EmbedderTierTag::Fast;
    let fast_rows = if fast { selected.documents } else { 0 };
    let quality_rows = if fast && selected.quality_identity.is_none() {
        0
    } else {
        selected.quality_documents.unwrap_or(selected.documents)
    };
    let primary_changed = selected.identity != previous.identity;
    let quality_changed = if fast {
        selected.quality_identity != previous.quality_identity
    } else {
        primary_changed
    };
    let fast_rebuilt = if primary_changed { fast_rows } else { 0 };
    let quality_rebuilt = if quality_changed { quality_rows } else { 0 };
    serde_json::json!({
        "backend": "native_authority",
        "operation": "migrate-model",
        "publication": "committed",
        "serving": "activated",
        "generation_changed": true,
        "documents": selected.documents,
        "quality_documents": quality_rows,
        "topology": selected.topology_name(),
        "generation": selected.generation,
        "fast_vectors_rebuilt": fast_rebuilt,
        "quality_vectors_rebuilt": quality_rebuilt,
        "fast_vectors_reused": fast_rows - fast_rebuilt,
        "quality_vectors_reused": quality_rows - quality_rebuilt,
        "primary_identity_before": previous.identity.fingerprint,
        "primary_identity": selected.identity.fingerprint,
        "quality_identity_before": previous.quality_identity.as_ref().map(|i| &i.fingerprint),
        "quality_identity": selected.quality_identity.as_ref().map(|i| &i.fingerprint),
        "authority_sequence": base.authority_sequence,
        "authority_sha256": sha256_digest_hex(Sha256::digest(&selected.authority)),
        "source_checkpoint": &base.snapshot.metadata().commit_range,
        "receipt": &base.output_receipt,
        "output_receipt_written": true,
    })
}
