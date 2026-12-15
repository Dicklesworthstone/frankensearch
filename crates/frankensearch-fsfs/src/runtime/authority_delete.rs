//! Model-free deletion from an explicitly selected immutable native generation.
//!
//! Retained source and independent vector owners determine membership. A
//! deletion builds a new closure, saves its recovery receipt, and publishes with
//! the originally observed physical authority pair. Existing readers retain
//! their original components and source.

use std::collections::BTreeSet;
use std::fs::{self, File};
use std::io::{self, Read as _, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use asupersync::Cx;
use frankensearch::native_ann::builder::NativeBuiltExactGeneration;
use frankensearch::native_ann::{
    NativeGenerationPublication, NativeGenerationReceipt, NativeGenerationSnapshot,
    NativeGenerationTopology, publish_native_generation,
};
use frankensearch_core::generation::{
    ArtifactGenerationIdentityV1, CanonicalDocsetV1, CommitRange, GenerationAuthorityActionV1,
};
use frankensearch_core::{SearchError, SearchResult};
use frankensearch_index::generation_root::authority_publisher::{
    AUTHORITY_PUBLISHER_LOCK_BYTES_V1, WriterIdentityV1,
};
use frankensearch_index::generation_root::{GenerationRootAnchorLayout, QualifiedGenerationRoot};
use frankensearch_index::vector_cohort::VectorCohortCoverage;
use serde::Serialize;
use sha2::{Digest as _, Sha256};

use super::authority_search::{DEFAULT_IMAGE_BYTES, DEFAULT_SOURCE_BYTES};
use super::{FsfsRuntime, iso_timestamp_now, retained_search_checkpoint, sha256_digest_hex};
use crate::adapters::format_emitter::{emit_envelope, meta_for_format, with_buffered_output};
use crate::output_schema::{OutputEnvelope, OutputError, OutputErrorCode, exit_code_for};
use crate::{CliInput, OutputFormat};

fn refused(field: &str, reason: &str) -> SearchError {
    SearchError::InvalidConfig {
        field: format!("delete.authority_{field}"),
        value: "native_receipt".to_owned(),
        reason: reason.to_owned(),
    }
}

fn authority_error(error: impl std::error::Error + Send + Sync + 'static) -> SearchError {
    SearchError::SubsystemError {
        subsystem: "fsfs_authority_delete",
        source: Box::new(error),
    }
}

struct PreparedDelete {
    receipt: NativeGenerationReceipt,
    root: QualifiedGenerationRoot,
    snapshot: NativeGenerationSnapshot,
    work: PathBuf,
    output_receipt: PathBuf,
    source: CommitRange,
    targets: BTreeSet<String>,
    surviving_docset: [u8; 32],
    remaining: u64,
    quality_ids: Option<Vec<String>>,
    sequence: u64,
}

#[derive(Serialize)]
struct DeleteReport {
    backend: &'static str,
    publication: &'static str,
    generation_changed: bool,
    deleted: usize,
    remaining: u64,
    topology_before: String,
    topology: String,
    quality_documents: u64,
    generation: ArtifactGenerationIdentityV1,
    authority_sha256: String,
    source_checkpoint: CommitRange,
    receipt: PathBuf,
    output_receipt_written: bool,
    model_inference: bool,
}

/// Result transport failed after the exact successor was committed and opened.
/// Its recovery information must survive the ordinary public error mapping.
#[derive(Debug)]
pub struct CommittedDeleteDeliveryError {
    receipt: PathBuf,
    generation: ArtifactGenerationIdentityV1,
    authority_sha256: String,
    source: SearchError,
}

impl CommittedDeleteDeliveryError {
    pub(crate) fn output_error(&self) -> OutputError {
        let mut output = OutputError::new(
            OutputErrorCode::SUBSYSTEM_ERROR,
            "Deletion committed, but its result could not be delivered.",
            exit_code_for(&self.source),
        )
        .with_suggestion(format!(
            "Inspect the saved authority receipt before another mutation: {}",
            crate::adapters::format_emitter::terminal_safe(&self.receipt.to_string_lossy()),
        ));
        output.authority_publication = Some(serde_json::json!({
            "publication": "committed",
            "serving": "activated",
            "reason": "result_delivery_failed",
            "receipt": self.receipt,
            "generation": self.generation,
            "authority_sha256": self.authority_sha256,
        }));
        output
    }
}

impl std::fmt::Display for CommittedDeleteDeliveryError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("native deletion committed; result delivery failed")
    }
}

impl std::error::Error for CommittedDeleteDeliveryError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.source)
    }
}

impl FsfsRuntime {
    #[allow(clippy::future_not_send)]
    pub(super) async fn run_authority_delete(&self, cx: &Cx) -> SearchResult<()> {
        self.run_authority_delete_with_writer(cx, &mut io::stdout())
            .await
    }

    #[allow(clippy::future_not_send)]
    pub(super) async fn run_authority_delete_with_writer<W: Write>(
        &self,
        cx: &Cx,
        writer: &mut W,
    ) -> SearchResult<()> {
        self.cli_input.validate_authority_selection()?;
        retained_search_checkpoint(cx)?;
        if self.config.pressure.degradation_override
            == crate::config::DegradationOverrideMode::ForcePaused
        {
            return Err(super::degradation_refusal(
                self.config.pressure.degradation_override,
                "writing to the index",
            ));
        }
        let started = Instant::now();
        let input = self.cli_input.clone();
        let context = cx.clone();
        let prepare = move || prepare(&context, &input);
        let prepared = if cx.blocking_pool_handle().is_some() {
            Self::search_blocking(cx, prepare).await??
        } else {
            prepare()?
        };
        let report = if prepared.targets.is_empty() {
            report(
                &prepared.receipt,
                &prepared.receipt,
                &prepared.snapshot.metadata().commit_range,
                0,
                self.cli_input
                    .authority_receipt
                    .as_ref()
                    .ok_or_else(|| refused("receipt", "a trusted receipt is required"))?
                    .clone(),
                false,
            )
        } else {
            Box::pin(self.publish_authority_deletion(cx, prepared)).await?
        };
        let elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
        // Do not turn a committed publication into an apparent cancellation.
        // The receipt was synced before authority changed, even if output fails.
        let committed = report.generation_changed.then(|| {
            (
                report.receipt.clone(),
                report.generation,
                report.authority_sha256.clone(),
            )
        });
        let delivered = with_buffered_output(writer, |writer| {
            if self.cli_input.format == OutputFormat::Table {
                writeln!(
                    writer,
                    "Deleted {} documents; {} remain ({})",
                    report.deleted, report.remaining, report.topology,
                )?;
                writeln!(
                    writer,
                    "Publication: {}; generation {}; authority {}",
                    report.publication, report.generation.sequence, report.authority_sha256,
                )?;
                writeln!(
                    writer,
                    "Selection receipt: {}",
                    crate::adapters::format_emitter::terminal_safe(
                        &report.receipt.to_string_lossy()
                    ),
                )?;
                return Ok(());
            }
            emit_envelope(
                &OutputEnvelope::success(
                    report,
                    meta_for_format("delete", self.cli_input.format).with_duration_ms(elapsed_ms),
                    iso_timestamp_now(),
                ),
                self.cli_input.format,
                writer,
            )
        });
        match (delivered, committed) {
            (Err(source), Some((receipt, generation, authority_sha256))) => {
                Err(SearchError::SubsystemError {
                    subsystem: "fsfs_authority_delete_delivery",
                    source: Box::new(CommittedDeleteDeliveryError {
                        receipt,
                        generation,
                        authority_sha256,
                        source,
                    }),
                })
            }
            (result, _) => result,
        }
    }

    async fn publish_authority_deletion(
        &self,
        cx: &Cx,
        prepared: PreparedDelete,
    ) -> SearchResult<DeleteReport> {
        let max_source_bytes = self
            .cli_input
            .authority_max_source_bytes
            .unwrap_or(DEFAULT_SOURCE_BYTES);
        let max_image_bytes = self
            .cli_input
            .authority_max_image_bytes
            .unwrap_or(DEFAULT_IMAGE_BYTES);
        let allow_transition = self.cli_input.authority_allow_coverage_transition;
        let context = cx.clone();
        // Retain the same physical root and snapshot across preparation,
        // asynchronous component construction, and publication.
        let prepare_deletion = move || {
            let deletion = prepared.snapshot.begin_deletion(
                &context,
                &prepared.work,
                new_generation(prepared.sequence)?,
                max_source_bytes,
            )?;
            let deletion = deletion.delete_documents(prepared.targets.iter().cloned());
            Ok::<_, SearchError>((prepared, deletion))
        };
        let (prepared, deletion) = if cx.blocking_pool_handle().is_some() {
            Self::search_blocking(cx, prepare_deletion).await??
        } else {
            prepare_deletion()?
        };
        let built = if allow_transition {
            Box::pin(deletion.build_with_realized_coverage(
                cx,
                prepared.source.clone(),
                max_image_bytes,
            ))
            .await?
        } else {
            Box::pin(deletion.build(cx, prepared.source.clone(), max_image_bytes)).await?
        };
        // Publication is a synchronous bounded critical section, matching the
        // native command. A cancellable join after AUTHORITY changes could hide
        // an acknowledged committed result.
        publish_candidate(cx, prepared, &built, max_image_bytes)
    }
}

fn publish_candidate(
    cx: &Cx,
    prepared: PreparedDelete,
    built: &NativeBuiltExactGeneration,
    max_image_bytes: usize,
) -> SearchResult<DeleteReport> {
    retained_search_checkpoint(cx)?;
    let expected_quality = if prepared.quality_ids.as_ref().is_some_and(Vec::is_empty) {
        None
    } else {
        prepared.receipt.quality_identity.as_ref()
    };
    let partial = prepared.quality_ids.as_ref().is_some_and(|ids| {
        !ids.is_empty() && u64::try_from(ids.len()).unwrap_or(u64::MAX) < prepared.remaining
    });
    let expected_coverage = if partial {
        VectorCohortCoverage::PartialQuality
    } else {
        VectorCohortCoverage::Complete
    };
    if built.binding().frozen_identity() != &prepared.receipt.identity
        || built
            .quality_binding()
            .map(|binding| binding.frozen_identity())
            != expected_quality
        || built.metadata().total_documents != prepared.remaining
        || built.metadata().commit_range != prepared.source
        || built.metadata().vector_artifacts[0].embedder_tier != prepared.receipt.tier
        || built.coverage() != expected_coverage
        || built.retrieval_configuration() != prepared.snapshot.retrieval_configuration()
        || built.quality_retrieval_configuration()
            != expected_quality.and_then(|_| prepared.snapshot.quality_retrieval_configuration())
    {
        return Err(refused(
            "successor",
            "the deletion candidate changed its retained producer, topology, source or retrieval contract",
        ));
    }
    let identity = WriterIdentityV1::for_current_process().map_err(authority_error)?;
    let object_id = new_generation(1)?.nonce;
    let mut fence = Sha256::new();
    fence.update(b"frankensearch.fsfs.authority-delete.v1");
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
    if candidate.manifest().document_set_sha256() != prepared.surviving_docset {
        return Err(refused(
            "membership",
            "the deletion candidate changed surviving IDs",
        ));
    }
    let preview = built.preview_candidate(cx, &candidate)?;
    if partial && Some(preview.partial_quality_document_ids(cx)?) != prepared.quality_ids {
        return Err(refused(
            "coverage",
            "the deletion candidate changed surviving quality membership",
        ));
    }
    drop(preview);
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
    .map_err(|error| SearchError::SubsystemError {
        subsystem: "fsfs_authority_publication",
        source: Box::new(error),
    })?;
    Ok(report(
        &prepared.receipt,
        &published.receipt,
        &prepared.source,
        prepared.targets.len(),
        prepared.output_receipt,
        true,
    ))
}

fn report(
    previous: &NativeGenerationReceipt,
    selected: &NativeGenerationReceipt,
    source: &CommitRange,
    deleted: usize,
    receipt: PathBuf,
    changed: bool,
) -> DeleteReport {
    DeleteReport {
        backend: "native_authority",
        publication: if changed { "committed" } else { "unchanged" },
        generation_changed: changed,
        deleted,
        remaining: selected.documents,
        topology_before: previous.topology_name().to_owned(),
        topology: selected.topology_name().to_owned(),
        quality_documents: match selected.topology() {
            NativeGenerationTopology::FastOnly => 0,
            NativeGenerationTopology::QualityOnly | NativeGenerationTopology::FullProgressive => {
                selected.documents
            }
            NativeGenerationTopology::PartialQuality {
                quality_documents, ..
            } => quality_documents,
        },
        generation: selected.generation,
        authority_sha256: sha256_digest_hex(Sha256::digest(&selected.authority)),
        source_checkpoint: source.clone(),
        receipt,
        output_receipt_written: changed,
        model_inference: false,
    }
}

fn prepare(cx: &Cx, input: &CliInput) -> SearchResult<PreparedDelete> {
    input.validate_authority_selection()?;
    retained_search_checkpoint(cx)?;
    let receipt_path = input
        .authority_receipt
        .as_deref()
        .ok_or_else(|| refused("receipt", "a trusted receipt is required"))?;
    if input.delete_ids.is_empty()
        || input
            .delete_ids
            .iter()
            .any(|id| id.trim().is_empty() || id.contains('\0') || id.len() > usize::from(u16::MAX))
    {
        return Err(refused(
            "ids",
            "supply nonblank, NUL-free literal document IDs or prefixes of at most 65535 bytes",
        ));
    }
    let receipt = NativeGenerationReceipt::read(receipt_path)?;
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
    let high = input
        .authority_source_high
        .ok_or_else(|| refused("source_high", "--authority-source-high is required"))?;
    let source = CommitRange {
        low: snapshot.metadata().commit_range.low,
        high,
    };
    if high < snapshot.metadata().commit_range.high
        || high
            .checked_sub(source.low)
            .and_then(|span| span.checked_add(1))
            .is_none()
    {
        return Err(refused(
            "source_high",
            "the source checkpoint must be valid and cannot move behind the retained checkpoint",
        ));
    }
    snapshot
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
    let documents = snapshot.source_documents(
        cx,
        input
            .authority_max_source_bytes
            .unwrap_or(DEFAULT_SOURCE_BYTES),
    )?;
    let selectors: BTreeSet<_> = input.delete_ids.iter().map(String::as_str).collect();
    let mut targets = BTreeSet::new();
    let mut remaining_ids = Vec::new();
    for document in documents {
        retained_search_checkpoint(cx)?;
        let selected = if input.delete_prefix {
            selectors
                .iter()
                .any(|prefix| document.id.starts_with(prefix))
        } else {
            selectors.contains(document.id.as_str())
        };
        if selected {
            targets.insert(document.id);
        } else {
            remaining_ids.push(document.id);
        }
    }
    // Retained source follows the primary owner's physical (hash, ID) order.
    // Tombstoning preserves that order; lexical sorting would change the
    // canonical document-set digest even when every survivor is correct.
    let remaining = u64::try_from(remaining_ids.len()).map_err(authority_error)?;
    let surviving_docset = CanonicalDocsetV1::from_ordered_live_documents(remaining_ids)
        .map_err(authority_error)?
        .digest();
    let quality_ids = if receipt.quality_documents.is_some() {
        let ids: Vec<_> = snapshot
            .partial_quality_document_ids(cx)?
            .into_iter()
            .filter(|id| !targets.contains(id))
            .collect();
        if !input.authority_allow_coverage_transition
            && (ids.is_empty() || u64::try_from(ids.len()).unwrap_or(u64::MAX) >= remaining)
        {
            return Err(refused(
                "coverage",
                "deletion would change partial-quality topology; explicitly allow it with --authority-allow-coverage-transition",
            ));
        }
        Some(ids)
    } else {
        if input.authority_allow_coverage_transition {
            return Err(refused(
                "coverage",
                "coverage transition requires a partial-quality predecessor",
            ));
        }
        None
    };
    retained_search_checkpoint(cx)?;
    Ok(PreparedDelete {
        receipt,
        root,
        snapshot,
        work,
        output_receipt,
        source,
        targets,
        surviving_docset,
        remaining,
        quality_ids,
        sequence,
    })
}

pub(super) fn new_generation(sequence: u64) -> SearchResult<ArtifactGenerationIdentityV1> {
    // Qualified-root admission has already refused unsupported platforms.
    let mut nonce = [0_u8; 16];
    File::open("/dev/urandom")?.read_exact(&mut nonce)?;
    ArtifactGenerationIdentityV1::new(sequence, nonce).map_err(authority_error)
}

pub(super) fn new_destination(path: &Path) -> SearchResult<PathBuf> {
    let name = path
        .file_name()
        .ok_or_else(|| refused("destination", "a new leaf name is required"))?;
    let parent = fs::canonicalize(
        path.parent()
            .filter(|path| !path.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new(".")),
    )?;
    for ancestor in parent.ancestors() {
        for marker in [
            "AUTHORITY",
            "FSFS-BUNDLE.json",
            "native.hybrid.json",
            "native.snapshot.json",
            "native.sharded.json",
            "native.sharded-hybrid.json",
            "native.keyword.json",
        ] {
            match fs::symlink_metadata(ancestor.join(marker)) {
                Ok(_) => {
                    return Err(refused(
                        "destination",
                        "choose a destination outside every sealed index",
                    ));
                }
                Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                Err(error) => return Err(error.into()),
            }
        }
    }
    let destination = parent.join(name);
    match fs::symlink_metadata(&destination) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(destination),
        Err(error) => Err(error.into()),
        Ok(_) => Err(refused(
            "destination",
            "existing work directories and receipts are never overwritten",
        )),
    }
}
