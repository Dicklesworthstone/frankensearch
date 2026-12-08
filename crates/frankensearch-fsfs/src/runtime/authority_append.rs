//! Source-aware upserts and deletions against one explicitly selected native authority.
//!
//! The source is already prepared for the retained producers. Admission never
//! truncates it, discovers a catalog, or substitutes a different embedding
//! identity. Both tiers, source, lexical image and graph policies advance in one
//! immutable candidate; its recovery receipt is durable before publication.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::future::Future;
use std::io::{self, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use asupersync::Cx;
use frankensearch::IndexableDocument;
use frankensearch::native_ann::builder::{
    NativeBuiltExactGeneration, NativeGenerationDeletion, NativeIndexUpdate,
    NativePartialQualityUpdate,
};
use frankensearch::native_ann::{
    NativeGenerationPublication, NativeGenerationReceipt, NativeGenerationSnapshot,
    NativeGenerationTopology, publish_native_generation,
};
use frankensearch_core::generation::{CanonicalDocsetV1, CommitRange, GenerationAuthorityActionV1};
use frankensearch_core::{
    Embedder, EmbedderTierTag, SearchError, SearchResult, fnv1a_hash, with_cancellation,
};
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
    FsfsRuntime, IndexRunControl, WorkloadClass, iso_timestamp_now, retained_reuse,
    retained_search_checkpoint, sha256_digest_hex,
};
use crate::adapters::format_emitter::{
    emit_envelope, meta_for_format, terminal_safe, with_buffered_output,
};
use crate::config::DegradationOverrideMode;
use crate::output_schema::OutputEnvelope;
use crate::{CliInput, OutputFormat};

const MAX_DOCUMENTS: usize = 100_000;
const MAX_BATCH_INPUT_BYTES: usize = 16 * 1024 * 1024;

fn refused(field: &str, reason: &str) -> SearchError {
    SearchError::InvalidConfig {
        field: format!("append_batch.authority_{field}"),
        value: "native_receipt".to_owned(),
        reason: reason.to_owned(),
    }
}

fn authority_error(error: impl std::error::Error + Send + Sync + 'static) -> SearchError {
    SearchError::SubsystemError {
        subsystem: "fsfs_authority_append",
        source: Box::new(error),
    }
}

struct AppendBase {
    receipt: NativeGenerationReceipt,
    root: QualifiedGenerationRoot,
    snapshot: NativeGenerationSnapshot,
    work: PathBuf,
    output_receipt: PathBuf,
    source: CommitRange,
    sequence: u64,
    authority_sequence: u64,
    replace_source: bool,
    allow_coverage_transition: bool,
}

impl AppendBase {
    fn surviving_quality_ids(
        &self,
        cx: &Cx,
        removed: &BTreeSet<String>,
        total: u64,
    ) -> SearchResult<Option<Vec<String>>> {
        if self.receipt.quality_documents.is_none() {
            return Ok(None);
        }
        let mut covered = self.snapshot.partial_quality_document_ids(cx)?;
        covered.retain(|id| !removed.contains(id));
        let count = u64::try_from(covered.len()).map_err(authority_error)?;
        if !self.allow_coverage_transition && (count == 0 || count >= total) {
            return Err(refused(
                "coverage",
                "the source update would change partial-quality topology; explicitly allow it with --authority-allow-coverage-transition",
            ));
        }
        Ok(Some(covered))
    }
}

struct PreparedAppend {
    base: AppendBase,
    documents: BTreeMap<String, IndexableDocument>,
    document_set: [u8; 32],
    quality_ids: Option<Vec<String>>,
    appended: usize,
    updated: usize,
    total: u64,
    removed_ids: BTreeSet<String>,
    requires_models: bool,
}

impl PreparedAppend {
    fn remains_partial(&self) -> bool {
        self.quality_ids.as_ref().is_some_and(|ids| {
            !ids.is_empty() && u64::try_from(ids.len()).unwrap_or(u64::MAX) < self.total
        })
    }
}

enum AppendBuild {
    Deletion(NativeGenerationDeletion),
    Complete(NativeIndexUpdate),
    Partial(NativePartialQualityUpdate),
}

impl FsfsRuntime {
    #[allow(clippy::future_not_send)]
    pub(super) async fn run_authority_append(&self, cx: &Cx) -> SearchResult<()> {
        let load = |tier| async move {
            let mut runtime = self.clone();
            // This mutation uses installed producers. It cannot acquire a new
            // model while holding an explicitly selected generation as its base.
            runtime.config.indexing.offline = true;
            let load = move || match tier {
                EmbedderTierTag::Fast => runtime.resolve_fast_embedder(),
                EmbedderTierTag::Quality => runtime.resolve_quality_embedder()?.ok_or_else(|| {
                    SearchError::EmbedderUnavailable {
                        model: runtime.config.indexing.quality_model.clone(),
                        reason:
                            "the selected authority update requires its retained quality producer"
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
        self.run_authority_append_with_writer_and_loader(cx, &mut io::stdout(), load)
            .await
    }

    #[allow(clippy::future_not_send, clippy::too_many_lines)]
    pub(super) async fn run_authority_append_with_writer_and_loader<W, F, Fut>(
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
            return Err(refused(
                "policy",
                "the selected native generation requires content and its semantic tiers; the configured pressure override forbids this update",
            ));
        }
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
        let prepare = move || prepare_base(&context, &input);
        let base = if cx.blocking_pool_handle().is_some() {
            Self::search_blocking(cx, prepare).await??
        } else {
            prepare()?
        };
        let needs_quality = base.receipt.tier == EmbedderTierTag::Quality
            || base.receipt.quality_identity.is_some();
        let quality_models_deferred = needs_quality
            && (policy == DegradationOverrideMode::ForceEmbedDeferred
                || self
                    .cli_input
                    .overrides
                    .fast_only
                    .unwrap_or(self.config.search.fast_only));
        let quality_policy_error = || {
            refused(
                "policy",
                "the retained quality tier must stay synchronized; fast-only or deferred-quality policy forbids loading its producer",
            )
        };
        // Read and validate the entire batch and merged source before loading
        // any producer or creating an inactive work directory.
        let edits = retained_reuse::read_native_append_edits(cx, self).await?;
        let context = cx.clone();
        let prepare = move || prepare_documents(&context, base, edits, max_source_bytes);
        let prepared = if cx.blocking_pool_handle().is_some() {
            Self::search_blocking(cx, prepare).await??
        } else {
            prepare()?
        };
        if quality_models_deferred && prepared.requires_models {
            return Err(quality_policy_error());
        }
        // A mutation feed can advance a source checkpoint without changing any
        // documents. An empty replacement also publishes, clearing its cohort.
        let changed = self.cli_input.authority_mutations
            || prepared.base.replace_source
            || !prepared.documents.is_empty();
        let receipt_path = if changed {
            prepared.base.output_receipt.clone()
        } else {
            self.cli_input
                .authority_receipt
                .as_ref()
                .ok_or_else(|| refused("receipt", "a trusted receipt is required"))?
                .clone()
        };
        let report = if changed {
            let mut control = IndexRunControl::new(&self.config)?;
            let requires_models = prepared.requires_models;
            let primary = if requires_models {
                control
                    .admit_work(cx, "authority_append.primary_model")
                    .await?;
                Some(
                    with_cancellation(
                        cx,
                        "fsfs.authority_append.primary_model",
                        load(prepared.base.receipt.tier),
                    )
                    .await?,
                )
            } else {
                None
            };
            retained_search_checkpoint(cx)?;
            let quality = if requires_models && prepared.base.receipt.quality_identity.is_some() {
                control
                    .admit_work(cx, "authority_append.quality_model")
                    .await?;
                Some(
                    with_cancellation(
                        cx,
                        "fsfs.authority_append.quality_model",
                        load(EmbedderTierTag::Quality),
                    )
                    .await?,
                )
            } else {
                None
            };
            control.admit_work(cx, "authority_append.build").await?;
            let context = cx.clone();
            let plan = move || {
                prepare_build(
                    &context,
                    prepared,
                    primary,
                    quality,
                    batch_size,
                    max_source_bytes,
                )
            };
            let (prepared, build) = if cx.blocking_pool_handle().is_some() {
                Self::search_blocking(cx, plan).await??
            } else {
                plan()?
            };
            let source = prepared.base.source.clone();
            let workload = if requires_models {
                Some(
                    self.workload_scheduler
                        .acquire(cx, WorkloadClass::Embed)
                        .await?,
                )
            } else {
                None
            };
            let built = match build {
                AppendBuild::Deletion(deletion) if prepared.base.allow_coverage_transition => {
                    Box::pin(deletion.build_with_realized_coverage(cx, source, max_image_bytes))
                        .await?
                }
                AppendBuild::Deletion(deletion) => {
                    Box::pin(deletion.build(cx, source, max_image_bytes)).await?
                }
                AppendBuild::Partial(update) if prepared.base.allow_coverage_transition => {
                    Box::pin(update.build_with_realized_coverage(cx, source, max_image_bytes))
                        .await?
                }
                AppendBuild::Partial(update) => {
                    Box::pin(update.build(cx, source, max_image_bytes)).await?
                }
                AppendBuild::Complete(update)
                    if prepared.base.receipt.quality_identity.is_some() =>
                {
                    Box::pin(update.build_progressive_generation(cx, source, max_image_bytes))
                        .await?
                }
                AppendBuild::Complete(update) => {
                    Box::pin(update.build_exact_generation(
                        cx,
                        prepared.base.receipt.tier,
                        source,
                        max_image_bytes,
                    ))
                    .await?
                }
            };
            drop(workload);
            control.admit_work(cx, "authority_append.publish").await?;
            // The synchronous publication boundary retains known commit state;
            // a cancellable worker join must never hide a completed publication.
            publish_candidate(cx, &prepared, &built, max_image_bytes)?
        } else {
            report(&prepared, &prepared.base.receipt, &receipt_path, false)
        };
        let outcome = report.clone();
        let elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
        let delivered = with_buffered_output(writer, |writer| {
            if self.cli_input.format == OutputFormat::Table {
                writeln!(
                    writer,
                    "Appended {} documents; updated {}; deleted {}; {} total ({})",
                    report["appended"],
                    report["updated"],
                    report["deleted"],
                    report["documents"],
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
                    terminal_safe(&receipt_path.to_string_lossy())
                )?;
                return Ok(());
            }
            emit_envelope(
                &OutputEnvelope::success(
                    report,
                    meta_for_format("append-batch", self.cli_input.format)
                        .with_duration_ms(elapsed_ms),
                    iso_timestamp_now(),
                ),
                self.cli_input.format,
                writer,
            )
        });
        if changed {
            delivered.map_err(|source| {
                authority_delivery_failure(
                    source,
                    outcome,
                    &receipt_path,
                    "Native source update committed, but its result could not be delivered.",
                )
            })
        } else {
            delivered
        }
    }
}

fn prepare_base(cx: &Cx, input: &CliInput) -> SearchResult<AppendBase> {
    input.validate_authority_selection()?;
    retained_search_checkpoint(cx)?;
    let receipt = NativeGenerationReceipt::read(
        input
            .authority_receipt
            .as_deref()
            .ok_or_else(|| refused("receipt", "a trusted receipt is required"))?,
    )?;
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
    if input.authority_allow_coverage_transition && receipt.quality_documents.is_none() {
        return Err(refused(
            "coverage",
            "coverage transition requires a partial-quality predecessor",
        ));
    }
    let source = CommitRange {
        low: snapshot.metadata().commit_range.low,
        high: input
            .authority_source_high
            .ok_or_else(|| refused("source_high", "--authority-source-high is required"))?,
    };
    if source.high < snapshot.metadata().commit_range.high
        || source
            .high
            .checked_sub(source.low)
            .and_then(|span| span.checked_add(1))
            .is_none()
    {
        return Err(refused(
            "source_high",
            "the source checkpoint must be valid and cannot move backward",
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
    Ok(AppendBase {
        receipt,
        root,
        snapshot,
        work,
        output_receipt,
        source,
        sequence,
        authority_sequence,
        replace_source: input.authority_replace_source,
        allow_coverage_transition: input.authority_allow_coverage_transition,
    })
}

fn prepare_documents(
    cx: &Cx,
    base: AppendBase,
    edits: BTreeMap<String, Option<IndexableDocument>>,
    max_source_bytes: usize,
) -> SearchResult<PreparedAppend> {
    let previous = base.snapshot.source_documents(cx, max_source_bytes)?;
    let previous_by_id: BTreeMap<_, _> = previous
        .iter()
        .map(|document| (document.id.as_str(), document))
        .collect();
    let mut removed_ids = BTreeSet::new();
    let mut documents = BTreeMap::new();
    let mut appended = 0;
    let mut updated = 0;
    let mut requires_models = false;
    // An inventory lists unchanged survivors alongside edits. Ordinary upserts
    // count every submitted existing ID as an update.
    for (id, document) in edits {
        retained_search_checkpoint(cx)?;
        let Some(document) = document else {
            if previous_by_id.contains_key(id.as_str()) {
                removed_ids.insert(id);
            }
            continue;
        };
        if let Some(retained) = previous_by_id.get(id.as_str()) {
            let changed_body = retained.content != document.content;
            if !base.replace_source
                || changed_body
                || retained.title != document.title
                || retained.metadata != document.metadata
            {
                updated += 1;
            }
            requires_models |= changed_body;
        } else {
            appended += 1;
            requires_models = true;
        }
        documents.insert(id, document);
    }
    if base.replace_source {
        removed_ids.extend(
            previous_by_id
                .keys()
                .copied()
                .filter(|id| !documents.contains_key(*id))
                .map(str::to_owned),
        );
    }
    let mut ids = Vec::new();
    let mut remaining = max_source_bytes;
    // This limit is applied to the complete successor on every append. Small
    // batches cannot gradually exceed the source budget across publications.
    for document in previous
        .iter()
        .filter(|old| !documents.contains_key(&old.id) && !removed_ids.contains(&old.id))
        .chain(documents.values())
    {
        retained_search_checkpoint(cx)?;
        if ids.len() >= MAX_DOCUMENTS || document.content.len() > MAX_BATCH_INPUT_BYTES {
            return Err(refused(
                "source",
                "the final source exceeds the document or prepared-content limit",
            ));
        }
        let metadata: BTreeMap<_, _> = document.metadata.iter().collect();
        let encoded_metadata = serde_json::to_vec(&metadata).map_err(authority_error)?;
        for bytes in [
            document.id.len(),
            document.content.len(),
            document.title.as_ref().map_or(0, String::len),
            encoded_metadata.len(),
        ] {
            remaining = remaining.checked_sub(bytes).ok_or_else(|| {
                refused(
                    "source",
                    "the complete successor exceeds --authority-max-source-bytes",
                )
            })?;
        }
        ids.push((fnv1a_hash(document.id.as_bytes()), document.id.as_str()));
    }
    ids.sort_unstable();
    let total = u64::try_from(ids.len()).map_err(authority_error)?;
    let document_set =
        CanonicalDocsetV1::from_ordered_live_documents(ids.into_iter().map(|(_, id)| id))
            .map_err(authority_error)?
            .digest();
    let quality_ids = base.surviving_quality_ids(cx, &removed_ids, total)?;
    retained_search_checkpoint(cx)?;
    Ok(PreparedAppend {
        base,
        documents,
        document_set,
        quality_ids,
        appended,
        updated,
        total,
        removed_ids,
        requires_models,
    })
}

fn prepare_build(
    cx: &Cx,
    mut prepared: PreparedAppend,
    primary: Option<Arc<dyn Embedder>>,
    quality: Option<Arc<dyn Embedder>>,
    batch_size: usize,
    max_source_bytes: usize,
) -> SearchResult<(PreparedAppend, AppendBuild)> {
    retained_search_checkpoint(cx)?;
    let base = &prepared.base;
    let generation = new_generation(base.sequence)?;
    if !prepared.requires_models {
        let deletion = base
            .snapshot
            .begin_deletion(cx, &base.work, generation, max_source_bytes)?
            .delete_documents(prepared.removed_ids.iter().cloned());
        let deletion = if prepared.updated == 0 {
            prepared.documents.clear();
            deletion
        } else {
            let documents = std::mem::take(&mut prepared.documents)
                .into_values()
                .collect();
            if base.replace_source {
                deletion.replace_surviving_source(cx, documents)?
            } else {
                deletion.update_surviving_source(cx, documents)?
            }
        };
        return Ok((prepared, AppendBuild::Deletion(deletion)));
    }
    let primary = primary.ok_or_else(|| {
        refused(
            "producer",
            "source upserts require their retained primary producer",
        )
    })?;
    let build = if prepared.quality_ids.is_some() {
        let quality = quality.ok_or_else(|| {
            refused(
                "producer",
                "partial quality requires its independent quality producer",
            )
        })?;
        let update = base
            .snapshot
            .begin_partial_quality_update(
                cx,
                &base.work,
                generation,
                primary,
                quality,
                max_source_bytes,
            )?
            .with_batch_size(batch_size)?
            .with_max_batch_input_bytes(MAX_BATCH_INPUT_BYTES)?;
        let documents = std::mem::take(&mut prepared.documents).into_values();
        let update = if base.replace_source {
            update.replace_documents(cx, documents)?
        } else {
            let mut update = update.upsert_documents(documents);
            for id in &prepared.removed_ids {
                retained_search_checkpoint(cx)?;
                update = update.delete_document(id.clone());
            }
            update
        };
        AppendBuild::Partial(update)
    } else {
        let update = if let Some(quality) = quality {
            base.snapshot.begin_progressive_update(
                cx,
                &base.work,
                generation,
                primary,
                quality,
                max_source_bytes,
            )?
        } else {
            base.snapshot
                .begin_update(cx, &base.work, generation, primary, max_source_bytes)?
        };
        let update = update
            .with_batch_size(batch_size)?
            .with_max_batch_input_bytes(MAX_BATCH_INPUT_BYTES)?;
        let documents = std::mem::take(&mut prepared.documents).into_values();
        AppendBuild::Complete(if base.replace_source {
            update.replace_documents(cx, documents)?
        } else {
            let mut update = update.upsert_documents(documents);
            for id in &prepared.removed_ids {
                retained_search_checkpoint(cx)?;
                update = update.delete_document(id.clone());
            }
            update
        })
    };
    Ok((prepared, build))
}

fn publish_candidate(
    cx: &Cx,
    prepared: &PreparedAppend,
    built: &NativeBuiltExactGeneration,
    max_image_bytes: usize,
) -> SearchResult<serde_json::Value> {
    retained_search_checkpoint(cx)?;
    let base = &prepared.base;
    let expected_coverage = if prepared.remains_partial() {
        VectorCohortCoverage::PartialQuality
    } else {
        VectorCohortCoverage::Complete
    };
    let expected_quality = if prepared.quality_ids.as_ref().is_some_and(Vec::is_empty) {
        None
    } else {
        base.receipt.quality_identity.as_ref()
    };
    if built.binding().frozen_identity() != &base.receipt.identity
        || built
            .quality_binding()
            .map(|binding| binding.frozen_identity())
            != expected_quality
        || built.metadata().total_documents != prepared.total
        || built.metadata().commit_range != base.source
        || built.metadata().vector_artifacts[0].embedder_tier != base.receipt.tier
        || built.coverage() != expected_coverage
        || built.retrieval_configuration() != base.snapshot.retrieval_configuration()
        || built.quality_retrieval_configuration()
            != expected_quality.and(base.snapshot.quality_retrieval_configuration())
    {
        return Err(refused(
            "successor",
            "the candidate changed its retained producer, topology, source or retrieval contract",
        ));
    }
    let identity = WriterIdentityV1::for_current_process().map_err(authority_error)?;
    let object_id = new_generation(1)?.nonce;
    let mut fence = Sha256::new();
    fence.update(b"frankensearch.fsfs.authority-append.v1");
    fence.update(identity.writer_id);
    fence.update(identity.nonce);
    fence.update(object_id);
    let candidate = built
        .candidate(
            object_id,
            Some(base.snapshot.authority()),
            GenerationAuthorityActionV1::Activate,
            fence.finalize().into(),
        )
        .map_err(authority_error)?;
    if candidate.manifest().document_set_sha256() != prepared.document_set {
        return Err(refused(
            "membership",
            "the candidate changed the admitted successor document IDs",
        ));
    }
    if prepared.remains_partial()
        && let Some(expected) = &prepared.quality_ids
    {
        let preview = built.preview_candidate(cx, &candidate)?;
        if &preview.partial_quality_document_ids(cx)? != expected {
            return Err(refused(
                "coverage",
                "the candidate changed retained quality membership",
            ));
        }
    }
    let published = publish_native_generation(
        cx,
        NativeGenerationPublication {
            root: &base.root,
            root_path: &base.receipt.root,
            receipt_path: &base.output_receipt,
            built,
            candidate: &candidate,
            root_id: base.receipt.root_id,
            expected: base.snapshot.retained_snapshot().authority_pair(),
            writer_id: identity.writer_id,
            attempt_id: new_generation(1)?.nonce,
            idempotency_key: new_generation(1)?.nonce,
            max_image_bytes,
            reconcile_unknown: true,
        },
    )
    .map_err(authority_error)?;
    Ok(report(
        prepared,
        &published.receipt,
        &base.output_receipt,
        true,
    ))
}

fn report(
    prepared: &PreparedAppend,
    selected: &NativeGenerationReceipt,
    path: &std::path::Path,
    changed: bool,
) -> serde_json::Value {
    let quality_documents = match selected.topology() {
        NativeGenerationTopology::FastOnly => 0,
        NativeGenerationTopology::QualityOnly | NativeGenerationTopology::FullProgressive => {
            selected.documents
        }
        NativeGenerationTopology::PartialQuality {
            quality_documents, ..
        } => quality_documents,
    };
    serde_json::json!({
        "backend": "native_authority",
        "operation": "append-batch",
        "publication": if changed { "committed" } else { "unchanged" },
        "serving": "activated",
        "generation_changed": changed,
        "appended": prepared.appended,
        "updated": prepared.updated,
        "deleted": prepared.removed_ids.len(),
        "edited_ids": prepared.appended + prepared.updated + prepared.removed_ids.len(),
        "source_replaced": prepared.base.replace_source,
        "documents": selected.documents,
        "topology_before": prepared.base.receipt.topology_name(),
        "topology": selected.topology_name(),
        "quality_documents": quality_documents,
        "generation": selected.generation,
        "authority_sequence": if changed { prepared.base.authority_sequence } else { prepared.base.snapshot.authority().sequence },
        "authority_sha256": sha256_digest_hex(Sha256::digest(&selected.authority)),
        "source_checkpoint": if changed { &prepared.base.source } else { &prepared.base.snapshot.metadata().commit_range },
        "receipt": path,
        "output_receipt_written": changed,
        "model_execution": if prepared.requires_models { "admitted" } else { "not_required" },
    })
}
