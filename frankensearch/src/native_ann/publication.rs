//! Shared fixed-authority publication for native and fsfs product commands.
//!
//! This is the native component/receipt adapter around `GenerationPublisherV1`.
//! It does not implement another authority protocol. The exact recovery receipt
//! is durable before publication, and commit knowledge remains distinct from
//! reader activation and output delivery.

use std::error::Error;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use frankensearch_core::generation::GenerationComponentRole;
use frankensearch_fusion::generation_publication::{
    GenerationActivationV1, GenerationCandidateV1, GenerationPublisherV1,
};
use frankensearch_index::generation_root::authority_publisher::{
    AUTHORITY_PUBLISHER_LOCK_BYTES_V1, AttemptPermitV1, ExpectedAuthorityPairV1,
    PublicationOutcomeV1, ReconcileOutcomeV1, WriterIdentityV1,
};
use frankensearch_index::generation_root::generation_reader::{
    activation_manifest_path_v1, component_object_path_v1,
};
use frankensearch_index::generation_root::{
    GenerationFileExpectation, GenerationRootAnchorLayout, GenerationRootObjectWitness,
    QualifiedGenerationRoot,
};
use frankensearch_index::vector_cohort::VectorCohortCoverage;
use frankensearch_quill::{DEFAULT_SCHEMA, QuillConfig};

use super::builder::NativeBuiltExactGeneration;
use super::generation::admit_components_with_coverage;
use super::{
    NativeGenerationPreview, NativeGenerationReceipt, NativeGenerationSavedAttempt,
    NativeGenerationSnapshot, NativeGenerationTopology, checkpoint, invalid,
};
use crate::{Cx, SearchResult};

/// Exact inputs for staging and publishing one already built native candidate.
///
/// Source/checkpoint, producer migration and topology-change policy belong to
/// the caller's typed build operation. This adapter independently admits the
/// candidate's actual images, derives its receipt, fences the original physical
/// authority pair, and never follows a newly observed winner.
pub struct NativeGenerationPublication<'a> {
    /// Retained physical root whose fixed anchors will be used.
    pub root: &'a QualifiedGenerationRoot,
    /// Absolute receipt locator for that same physical root.
    pub root_path: &'a Path,
    /// New receipt file outside every sealed index and outside the root.
    pub receipt_path: &'a Path,
    /// Complete, owned and independently joined component images.
    pub built: &'a NativeBuiltExactGeneration,
    /// Exact activation candidate derived from `built`.
    pub candidate: &'a GenerationCandidateV1,
    /// Immutable root identity from the selected predecessor, or fresh genesis.
    pub root_id: [u8; 16],
    /// Original physical authority slots; never replace these after a race.
    pub expected: ExpectedAuthorityPairV1,
    /// Current writer identity.
    pub writer_id: [u8; 16],
    /// Fresh attempt identity persisted before authority mutation.
    pub attempt_id: [u8; 16],
    /// Fresh idempotency identity retained for exact reconciliation.
    pub idempotency_key: [u8; 16],
    /// Aggregate encoded component and activation-manifest budget.
    pub max_image_bytes: usize,
    /// Reconcile an uncertain attempt once; never republish it.
    pub reconcile_unknown: bool,
}

/// A committed generation whose exact native readers were also admitted.
pub struct NativePublishedGeneration {
    /// Durable selection/recovery receipt, shared with the native executable.
    pub receipt: NativeGenerationReceipt,
    /// Readers of the exact candidate, not a subsequently observed winner.
    pub snapshot: Arc<NativeGenerationSnapshot>,
}

/// A resolved saved publication attempt, with exact readers when still current.
///
/// A superseded commit remains committed, but does not activate the newer head.
/// A proven unperformed attempt does not require candidate component images.
pub struct NativeRecoveredGeneration {
    /// Validated selection and original publication inputs.
    pub receipt: NativeGenerationReceipt,
    /// Original writer, candidate, expected physical slots and idempotency key.
    pub attempt: AttemptPermitV1,
    /// Exact verdict from the qualified root's existing reconciliation protocol.
    pub outcome: ReconcileOutcomeV1,
    /// Readers of this receipt's candidate, only for a current admitted commit.
    pub snapshot: Option<Arc<NativeGenerationSnapshot>>,
}

impl NativeRecoveredGeneration {
    /// Stable recovery state without an executable-specific schema or event.
    #[must_use]
    pub fn report(&self) -> serde_json::Value {
        let (publication, serving) = match self.outcome {
            ReconcileOutcomeV1::Committed { .. } => (
                "committed",
                if self.snapshot.is_some() {
                    "activated"
                } else {
                    "not_activated"
                },
            ),
            ReconcileOutcomeV1::NotCommitted => ("not_committed", "not_activated"),
            ReconcileOutcomeV1::CommittedThenSuperseded { .. } => ("committed", "superseded"),
            ReconcileOutcomeV1::StillUnknown(_)
            | ReconcileOutcomeV1::Fork { .. }
            | ReconcileOutcomeV1::RepairRequired(_) => ("unknown", "not_activated"),
        };
        let mut report = serde_json::json!({
            "publication": publication,
            "serving": serving,
            "root": self.receipt.root,
            "root_id": self.receipt.root_id,
            "authority": self.receipt.authority,
            "attempt": attempt_report(&self.attempt),
        });
        annotate_reconciliation(&mut report, &self.outcome);
        report
    }
}

#[derive(Debug)]
struct PublicationFailure {
    publication: &'static str,
    serving: &'static str,
    reason: &'static str,
    receipt: Option<NativeGenerationReceipt>,
    recovery_receipt: Option<PathBuf>,
    attempt: Option<AttemptPermitV1>,
    reconciliation: Option<ReconcileOutcomeV1>,
    source: Option<Box<dyn Error + Send + Sync>>,
}

/// Publication knowledge retained even when a command cannot activate readers.
///
/// `not_committed` is safe to retry only from a newly admitted selection.
/// `unknown` requires reconciliation of the saved attempt; `committed` must
/// never be reported as an unperformed mutation. Display and [`Self::report`]
/// contain bounded reason codes rather than arbitrary infrastructure messages.
#[derive(Debug)]
pub struct NativePublicationError(Box<PublicationFailure>);

impl NativePublicationError {
    fn before(reason: &'static str, source: impl Error + Send + Sync + 'static) -> Self {
        Self(Box::new(PublicationFailure {
            publication: "not_committed",
            serving: "not_activated",
            reason,
            receipt: None,
            recovery_receipt: None,
            attempt: None,
            reconciliation: None,
            source: Some(Box::new(source)),
        }))
    }

    fn outcome(
        receipt: &NativeGenerationReceipt,
        publication: &'static str,
        reason: &'static str,
        attempt: Option<AttemptPermitV1>,
    ) -> Self {
        Self(Box::new(PublicationFailure {
            publication,
            serving: "not_activated",
            reason,
            receipt: Some(receipt.clone()),
            recovery_receipt: None,
            attempt,
            reconciliation: None,
            source: None,
        }))
    }

    /// Known commit status: `not_committed`, `committed`, or `unknown`.
    #[must_use]
    pub const fn publication(&self) -> &'static str {
        self.0.publication
    }

    /// Reader status: `not_activated` or `superseded`.
    #[must_use]
    pub const fn serving(&self) -> &'static str {
        self.0.serving
    }

    /// Stable bounded diagnostic code, without source/provider contents.
    #[must_use]
    pub const fn reason(&self) -> &'static str {
        self.0.reason
    }

    /// Candidate receipt when publication has reached the prepared attempt.
    #[must_use]
    pub fn receipt(&self) -> Option<&NativeGenerationReceipt> {
        self.0.receipt.as_ref()
    }

    /// A recovery path only after the complete receipt and its parent synced.
    #[must_use]
    pub fn recovery_receipt(&self) -> Option<&Path> {
        self.0.recovery_receipt.as_deref()
    }

    /// Exact uncertain attempt, if reconciliation is required.
    #[must_use]
    pub const fn attempt(&self) -> Option<&AttemptPermitV1> {
        self.0.attempt.as_ref()
    }

    /// The single attempted reconciliation's outcome, when available.
    #[must_use]
    pub const fn reconciliation(&self) -> Option<&ReconcileOutcomeV1> {
        self.0.reconciliation.as_ref()
    }

    /// Structured state for the host's ordinary error envelope.
    ///
    /// No executable-specific schema is attached. Receipt paths are explicit
    /// local recovery locators; callers exporting telemetry must redact them.
    #[must_use]
    pub fn report(&self) -> serde_json::Value {
        let mut report = serde_json::json!({
            "publication": self.publication(),
            "serving": self.serving(),
            "reason": self.reason(),
        });
        if let Some(receipt) = self.receipt() {
            report["root"] = serde_json::json!(receipt.root);
            report["root_id"] = serde_json::json!(receipt.root_id);
            report["authority"] = serde_json::json!(receipt.authority);
        }
        if let Some(path) = self.recovery_receipt() {
            report["receipt"] = serde_json::json!(path);
        }
        if let Some(attempt) = self.attempt() {
            report["attempt"] = attempt_report(attempt);
        }
        if let Some(outcome) = self.reconciliation() {
            annotate_reconciliation(&mut report, outcome);
        }
        report
    }
}

impl fmt::Display for NativePublicationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "native publication {}; serving {}; {}",
            self.publication(),
            self.serving(),
            self.reason(),
        )?;
        if self.recovery_receipt().is_some() {
            formatter.write_str(
                "; use the saved authority receipt to inspect or reconcile before retrying",
            )?;
        }
        Ok(())
    }
}

impl Error for NativePublicationError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        self.0
            .source
            .as_deref()
            .map(|source| source as &(dyn Error + 'static))
    }
}

/// Reconcile one saved publication attempt and admit its exact current readers.
///
/// This uses the existing authority protocol once, without rebuilding,
/// republishing, changing a receipt, loading models, or following a newer head.
/// One qualified physical root is retained across reconciliation and reader
/// admission. Once reconciliation starts, its verdict is preserved even if
/// cancellation or an admission failure prevents serving the committed image.
/// Root I/O is synchronous; callers must not discard the outcome through a
/// cancellable worker join after the operation begins.
///
/// # Errors
/// Reports pre-operation refusals as unknown, because this invocation cannot
/// infer whether the saved attempt committed. Unresolved, fork and repair
/// outcomes retain the exact attempt; reader admission failures preserve a
/// proven commit separately from activation.
pub fn recover_native_generation(
    cx: &Cx,
    receipt: &NativeGenerationReceipt,
    max_image_bytes: usize,
) -> Result<NativeRecoveredGeneration, NativePublicationError> {
    let attempt = receipt
        .recovery_attempt()
        .map_err(|source| recovery_refused(receipt, None, "recovery_receipt_refused", source))?;
    checkpoint(cx, "native_ann.recovery.prepare").map_err(|source| {
        recovery_refused(receipt, Some(attempt), "recovery_preflight_refused", source)
    })?;
    let layout =
        GenerationRootAnchorLayout::new(AUTHORITY_PUBLISHER_LOCK_BYTES_V1).map_err(|source| {
            recovery_refused(receipt, Some(attempt), "root_admission_refused", source)
        })?;
    let root = QualifiedGenerationRoot::admit(&receipt.root, layout).map_err(|source| {
        recovery_refused(receipt, Some(attempt), "root_admission_refused", source)
    })?;
    let writer = WriterIdentityV1::for_current_process().map_err(|source| {
        recovery_refused(receipt, Some(attempt), "writer_admission_refused", source)
    })?;
    let publisher = root
        .authority_publisher(
            receipt.root_id,
            writer.writer_id,
            NativeGenerationReceipt::PROFILE,
        )
        .map_err(|source| {
            recovery_refused(
                receipt,
                Some(attempt),
                "publisher_admission_refused",
                source,
            )
        })?;
    checkpoint(cx, "native_ann.recovery.reconcile").map_err(|source| {
        recovery_refused(receipt, Some(attempt), "recovery_preflight_refused", source)
    })?;
    let outcome = publisher.reconcile(&attempt, None).map_err(|source| {
        recovery_refused(receipt, Some(attempt), "reconciliation_failed", source)
    })?;
    let snapshot = match outcome {
        ReconcileOutcomeV1::Committed { .. } => {
            let snapshot = receipt
                .open_on_root(cx, &root, max_image_bytes)
                .map_err(|source| {
                    let mut error = NativePublicationError::outcome(
                        receipt,
                        "committed",
                        "snapshot_activation_deferred_or_refused",
                        Some(attempt),
                    );
                    error.0.reconciliation = Some(outcome);
                    error.0.source = Some(Box::new(source));
                    error
                })?;
            Some(Arc::new(snapshot))
        }
        ReconcileOutcomeV1::NotCommitted | ReconcileOutcomeV1::CommittedThenSuperseded { .. } => {
            None
        }
        ReconcileOutcomeV1::StillUnknown(_)
        | ReconcileOutcomeV1::Fork { .. }
        | ReconcileOutcomeV1::RepairRequired(_) => {
            let reason = match outcome {
                ReconcileOutcomeV1::StillUnknown(_) => "reconciliation_required",
                ReconcileOutcomeV1::Fork { .. } => "authority_fork",
                _ => "authority_repair_required",
            };
            let mut error =
                NativePublicationError::outcome(receipt, "unknown", reason, Some(attempt));
            error.0.reconciliation = Some(outcome);
            return Err(error);
        }
    };
    Ok(NativeRecoveredGeneration {
        receipt: receipt.clone(),
        attempt,
        outcome,
        snapshot,
    })
}

fn recovery_refused(
    receipt: &NativeGenerationReceipt,
    attempt: Option<AttemptPermitV1>,
    reason: &'static str,
    source: impl Error + Send + Sync + 'static,
) -> NativePublicationError {
    let mut error = NativePublicationError::outcome(receipt, "unknown", reason, attempt);
    error.0.source = Some(Box::new(source));
    error
}

/// Stage, durably save the exact recovery receipt, publish once and admit readers.
///
/// The request's candidate is checked against the builder's retained images
/// before any write. The receipt is derived from those same images; callers
/// cannot supply mismatched identities or counts. Existing files and losing
/// candidates remain intact. No model is loaded and no runtime is created.
/// Root/receipt I/O is synchronous and belongs on the caller's blocking lane.
///
/// # Errors
/// Refuses candidate/root/receipt mismatch, invalid attempts, cancellation,
/// existing receipt destinations, budget or staging errors. After a durable
/// receipt, every failure retains its exact recovery path and commit knowledge.
pub fn publish_native_generation(
    cx: &Cx,
    request: NativeGenerationPublication<'_>,
) -> Result<NativePublishedGeneration, NativePublicationError> {
    let before = |source| NativePublicationError::before("candidate_admission_refused", source);
    checkpoint(cx, "native_ann.publication.prepare").map_err(before)?;
    validate_root_locator(request.root, request.root_path)
        .map_err(|error| NativePublicationError::before("root_locator_refused", error))?;
    let receipt_path = super::receipt::new_receipt_path(request.receipt_path)
        .map_err(|error| NativePublicationError::before("receipt_destination_refused", error))?;
    if request.candidate.owned_image_bytes()
        > u64::try_from(request.max_image_bytes).unwrap_or(u64::MAX)
        || request.max_image_bytes == 0
    {
        return Err(before(invalid(
            "publication.budget",
            "encoded-image-limit",
            "complete generation exceeds the encoded-image budget",
        )));
    }
    let preview = request
        .built
        .preview_candidate(cx, request.candidate)
        .map_err(before)?;
    let mut publisher = GenerationPublisherV1::new(
        request.root,
        request.root_id,
        request.writer_id,
        NativeGenerationReceipt::PROFILE,
    )
    .map_err(|error| NativePublicationError::before("publisher_admission_refused", error))?;
    let attempt = publisher
        .prepare_attempt(
            request.candidate,
            request.expected,
            request.attempt_id,
            request.idempotency_key,
        )
        .map_err(|error| NativePublicationError::before("attempt_admission_refused", error))?;
    let receipt = receipt_from_build(&request, &attempt, preview.topology()).map_err(before)?;
    drop(preview);
    let encoded = receipt.encoded().map_err(before)?;
    for (role, component) in request.candidate.manifest().components().iter() {
        checkpoint(cx, "native_ann.publication.stage").map_err(before)?;
        let bytes = request.built.component_bytes(role).ok_or_else(|| {
            before(invalid(
                "publication.component",
                "missing",
                "the generation builder omitted a declared component",
            ))
        })?;
        let path = component_object_path_v1(role, component.sha256)
            .map_err(|error| NativePublicationError::before("component_staging_refused", error))?;
        request
            .root
            .stage_immutable_file(&path, &bytes)
            .map_err(|error| NativePublicationError::before("component_staging_refused", error))?;
    }
    checkpoint(cx, "native_ann.publication.manifest").map_err(before)?;
    let path = activation_manifest_path_v1(request.candidate.authority().object_id)
        .map_err(|error| NativePublicationError::before("manifest_staging_refused", error))?;
    request
        .root
        .stage_immutable_file(&path, request.candidate.manifest_bytes())
        .map_err(|error| NativePublicationError::before("manifest_staging_refused", error))?;
    request
        .root
        .revalidate()
        .map_err(|error| NativePublicationError::before("root_revalidation_refused", error))?;
    super::receipt::write_encoded_receipt(&receipt_path, &encoded)
        .map_err(|error| NativePublicationError::before("receipt_persistence_failed", error))?;
    // No failure before this point may advertise a durable recovery receipt.
    let snapshot = publish_and_admit(
        cx,
        &mut publisher,
        request.candidate,
        &attempt,
        &receipt,
        request.max_image_bytes,
        request.reconcile_unknown,
    )
    .map_err(|mut error| {
        error.0.recovery_receipt = Some(receipt_path);
        error
    })?;
    Ok(NativePublishedGeneration {
        receipt,
        snapshot: Arc::new(snapshot),
    })
}

/// Publish an already staged, receipt-backed candidate, including a rollback.
///
/// The caller must persist `receipt` before this operation. Unlike the complete
/// builder adapter, this entry point independently admits the staged native
/// component closure against every receipt identity before authority mutation.
/// It does not stage components or write a receipt. Use the complete adapter for
/// normal builds and deletions.
///
/// # Errors
/// Refuses mismatched receipt/candidate/attempt/physical-root facts and invalid
/// native images before publishing, then preserves typed publication outcomes.
#[allow(clippy::too_many_arguments)]
pub fn publish_prepared_native_generation(
    cx: &Cx,
    root: &QualifiedGenerationRoot,
    candidate: &GenerationCandidateV1,
    attempt: &AttemptPermitV1,
    receipt: &NativeGenerationReceipt,
    max_image_bytes: usize,
    reconcile_unknown: bool,
) -> Result<NativeGenerationSnapshot, NativePublicationError> {
    validate_prepared(cx, root, candidate, attempt, receipt, max_image_bytes)
        .map_err(|source| NativePublicationError::before("candidate_admission_refused", source))?;
    // Construct the existing protocol owner here so a caller cannot supply a
    // publisher bound to a different physical root than the admitted receipt.
    let mut publisher = GenerationPublisherV1::new(
        root,
        receipt.root_id,
        attempt.writer_id,
        NativeGenerationReceipt::PROFILE,
    )
    .map_err(|source| NativePublicationError::before("publisher_admission_refused", source))?;
    publish_and_admit(
        cx,
        &mut publisher,
        candidate,
        attempt,
        receipt,
        max_image_bytes,
        reconcile_unknown,
    )
}

fn receipt_from_build(
    request: &NativeGenerationPublication<'_>,
    attempt: &AttemptPermitV1,
    topology: NativeGenerationTopology,
) -> SearchResult<NativeGenerationReceipt> {
    let built = request.built;
    let partial = built.coverage() == VectorCohortCoverage::PartialQuality;
    let receipt = NativeGenerationReceipt {
        schema: if partial {
            NativeGenerationReceipt::PARTIAL_QUALITY_SCHEMA
        } else if built.quality_binding().is_some() {
            NativeGenerationReceipt::PROGRESSIVE_SCHEMA
        } else {
            NativeGenerationReceipt::EXACT_SCHEMA
        }
        .to_owned(),
        root: request.root_path.to_path_buf(),
        root_id: request.root_id,
        profile: NativeGenerationReceipt::PROFILE.as_str().to_owned(),
        authority: request.candidate.authority().canonical_bytes().to_vec(),
        generation: built.binding().generation(),
        identity: built.binding().frozen_identity().clone(),
        tier: built.metadata().vector_artifacts[0].embedder_tier,
        quality_identity: built
            .quality_binding()
            .map(|binding| binding.frozen_identity().clone()),
        // Artifact vector_count includes tombstoned rows after deletion. Only
        // the admitted live owner proves the actual surviving quality subset.
        quality_documents: match topology {
            NativeGenerationTopology::PartialQuality {
                quality_documents, ..
            } => Some(quality_documents),
            _ => None,
        },
        documents: built.metadata().total_documents,
        image_bytes: request.candidate.owned_image_bytes(),
        attempt: Some(NativeGenerationSavedAttempt::from_permit(attempt, false)),
    };
    receipt.validate()?;
    Ok(receipt)
}

fn validate_root_locator(root: &QualifiedGenerationRoot, path: &Path) -> SearchResult<()> {
    if !path.is_absolute() {
        return Err(invalid(
            "publication.root",
            "relative-path",
            "the publication receipt requires an absolute root locator",
        ));
    }
    root.revalidate().map_err(root_error)?;
    let located = QualifiedGenerationRoot::admit(path, root.anchor_layout()).map_err(root_error)?;
    let expected = root.anchor_witnesses();
    let actual = located.anchor_witnesses();
    if !same_object(expected.root(), actual.root())
        || !same_object(expected.lock(), actual.lock())
        || !same_object(expected.authority(), actual.authority())
    {
        return Err(invalid(
            "publication.root",
            "different-physical-root",
            "the receipt locator does not name the retained publication root",
        ));
    }
    Ok(())
}

fn same_object(left: GenerationRootObjectWitness, right: GenerationRootObjectWitness) -> bool {
    left.device() == right.device()
        && left.inode() == right.inode()
        && left.mode() == right.mode()
        && left.uid() == right.uid()
        && left.gid() == right.gid()
        && left.mount_identity() == right.mount_identity()
        && left.filesystem() == right.filesystem()
}

fn validate_prepared(
    cx: &Cx,
    root: &QualifiedGenerationRoot,
    candidate: &GenerationCandidateV1,
    attempt: &AttemptPermitV1,
    receipt: &NativeGenerationReceipt,
    max_image_bytes: usize,
) -> SearchResult<()> {
    checkpoint(cx, "native_ann.publication.prepared")?;
    receipt.validate()?;
    validate_root_locator(root, &receipt.root)?;
    if receipt.authority()? != candidate.authority()
        || receipt.generation != candidate.manifest().generation()
        || receipt.image_bytes != candidate.owned_image_bytes()
        || receipt.recovery_attempt()? != *attempt
        || receipt.image_bytes > u64::try_from(max_image_bytes).unwrap_or(u64::MAX)
    {
        return Err(invalid(
            "publication.receipt",
            "candidate-mismatch",
            "the prepared receipt must describe the exact candidate and attempt",
        ));
    }
    let image = |role| -> SearchResult<Arc<[u8]>> {
        checkpoint(cx, "native_ann.publication.component")?;
        let component = candidate
            .manifest()
            .components()
            .iter()
            .find_map(|(declared_role, component)| (declared_role == role).then_some(component))
            .ok_or_else(|| invalid("publication.component", "missing", "missing component"))?;
        let path = component_object_path_v1(role, component.sha256).map_err(root_error)?;
        let expectation =
            GenerationFileExpectation::immutable(component.byte_len, component.sha256)
                .map_err(root_error)?;
        Ok(root
            .admit_file(&path, expectation)
            .map_err(root_error)?
            .bytes())
    };
    let readers = admit_components_with_coverage(
        cx,
        candidate.manifest(),
        &receipt.binding()?,
        receipt.quality_binding()?.as_ref(),
        DEFAULT_SCHEMA,
        QuillConfig::default(),
        [
            image(GenerationComponentRole::Vector)?,
            image(GenerationComponentRole::Lexical)?,
            image(GenerationComponentRole::Metadata)?,
        ],
        candidate
            .manifest()
            .components()
            .ann
            .map(|_| image(GenerationComponentRole::Ann))
            .transpose()?,
        if receipt.quality_documents.is_some() {
            VectorCohortCoverage::PartialQuality
        } else {
            VectorCohortCoverage::Complete
        },
        max_image_bytes,
    )?;
    let preview = NativeGenerationPreview::new(candidate.authority(), readers);
    if preview.topology() != receipt.topology()
        || preview.metadata().total_documents != receipt.documents
    {
        return Err(invalid(
            "publication.receipt",
            "topology-mismatch",
            "the receipt differs from the admitted native component closure",
        ));
    }
    Ok(())
}

fn root_error(
    source: frankensearch_index::generation_root::GenerationRootError,
) -> crate::SearchError {
    crate::SearchError::SubsystemError {
        subsystem: "native_generation_publication.root",
        source: Box::new(source),
    }
}

fn publish_and_admit(
    cx: &Cx,
    publisher: &mut GenerationPublisherV1<'_>,
    candidate: &GenerationCandidateV1,
    attempt: &AttemptPermitV1,
    receipt: &NativeGenerationReceipt,
    max_image_bytes: usize,
    reconcile_unknown: bool,
) -> Result<NativeGenerationSnapshot, NativePublicationError> {
    let budget = u64::try_from(max_image_bytes).unwrap_or(u64::MAX);
    let result = publisher
        .publish_prepared(cx, candidate, attempt, None, budget)
        .map_err(|source| {
            let mut error = NativePublicationError::outcome(
                receipt,
                "not_committed",
                "publication_preflight_refused",
                None,
            );
            error.0.source = Some(Box::new(source));
            error
        })?;
    let activation = match result.publication {
        PublicationOutcomeV1::NotCommitted(_) => {
            return Err(NativePublicationError::outcome(
                receipt,
                "not_committed",
                "publication_not_committed",
                None,
            ));
        }
        PublicationOutcomeV1::CommitOutcomeUnknown(permit) if reconcile_unknown => {
            let unresolved = || {
                NativePublicationError::outcome(
                    receipt,
                    "unknown",
                    "reconciliation_required",
                    Some(permit),
                )
            };
            let reconciled = publisher
                .reconcile_pending_with_budget(cx, None, budget)
                .map_err(|_| unresolved())?
                .ok_or_else(unresolved)?;
            if matches!(
                reconciled.reconciliation,
                ReconcileOutcomeV1::Committed { .. }
            ) {
                reconciled.activation
            } else {
                let mut error = unresolved();
                error.0.reconciliation = Some(reconciled.reconciliation);
                match reconciled.reconciliation {
                    ReconcileOutcomeV1::NotCommitted => error.0.publication = "not_committed",
                    ReconcileOutcomeV1::CommittedThenSuperseded { .. } => {
                        error.0.publication = "committed";
                        error.0.serving = "superseded";
                    }
                    _ => {}
                }
                return Err(error);
            }
        }
        PublicationOutcomeV1::CommitOutcomeUnknown(permit) => {
            return Err(NativePublicationError::outcome(
                receipt,
                "unknown",
                "reconciliation_required",
                Some(permit),
            ));
        }
        PublicationOutcomeV1::Committed { .. } => result.activation,
    };
    let Some(GenerationActivationV1::Installed(opened)) = activation else {
        return Err(NativePublicationError::outcome(
            receipt,
            "committed",
            "snapshot_activation_deferred_or_refused",
            None,
        ));
    };
    receipt
        .admit_opened(cx, opened, max_image_bytes)
        .map_err(|_| {
            NativePublicationError::outcome(receipt, "committed", "engine_admission_refused", None)
        })
}

fn attempt_report(permit: &AttemptPermitV1) -> serde_json::Value {
    serde_json::json!({
        "root_id": permit.root_id, "writer_id": permit.writer_id,
        "attempt_id": permit.attempt_id, "target_slot": permit.target_slot,
        "candidate": permit.candidate.canonical_bytes().as_slice(),
        "expected_first": permit.expected.first.map(|slot| slot.authority.canonical_bytes().to_vec()),
        "expected_second": permit.expected.second.map(|slot| slot.authority.canonical_bytes().to_vec()),
        "stage": format!("{:?}", permit.stage), "idempotency_key": permit.idempotency_key,
    })
}

fn annotate_reconciliation(report: &mut serde_json::Value, outcome: &ReconcileOutcomeV1) {
    let code = match outcome {
        ReconcileOutcomeV1::Committed { .. } => "committed",
        ReconcileOutcomeV1::NotCommitted => "not_committed",
        ReconcileOutcomeV1::StillUnknown(current) => {
            report["attempt"] = attempt_report(current);
            "still_unknown"
        }
        ReconcileOutcomeV1::Fork { observed } => {
            report["observed_authority"] =
                serde_json::json!(observed.authority.canonical_bytes().as_slice());
            "fork"
        }
        ReconcileOutcomeV1::RepairRequired(_) => "repair_required",
        ReconcileOutcomeV1::CommittedThenSuperseded { head } => {
            report["current_authority"] =
                serde_json::json!(head.authority.canonical_bytes().as_slice());
            "committed_then_superseded"
        }
    };
    report["reconciliation"] = serde_json::json!(code);
}
