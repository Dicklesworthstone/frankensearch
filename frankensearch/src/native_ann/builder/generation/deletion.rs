//! Successor generations derived from retained vectors and exact source bodies.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use asupersync::runtime::blocking_pool::BlockingPoolHandle;

use frankensearch_core::generation::{
    ArtifactGenerationIdentityV1, CanonicalDocsetV1, CommitRange, EmbedderTierTag,
    ExactComponentReceiptV1, ExactGenerationComponentsV1,
    GENERATION_ACTIVATION_MANIFEST_MAX_BYTES_V2, GenerationComponentRole, InvariantKind,
    SourceCheckpointV1, VectorArtifact, compute_manifest_hash, require_valid, validate_manifest,
};
use frankensearch_index::ValidatedFsviBytes;
use frankensearch_index::ann_cohort::{ANN_COHORT_HEADER_BYTES_V1, NativeAnnCohortV1};
use frankensearch_index::exact_component_adapters::{
    ann_component_receipt, vector_component_receipt,
};
use frankensearch_index::generation_root::generation_reader::{
    OpenedGenerationSnapshotV1, component_object_name_v1,
};
use frankensearch_index::native_hnsw::{NativeHnswGenerationReceiptV2, ValidatedNativeHnsw};
use frankensearch_index::vector_cohort::{
    ExactVectorCohortV1, VECTOR_COHORT_HEADER_BYTES_V1, VectorCohortCoverage,
};

use super::{
    NativeBuildRetrieval, NativeBuiltExactGeneration, build_metadata, capture_ann_image,
    checkpoint, hybrid, image_budget_error, invalid, lower_hex, remaining_budget, timestamp_millis,
};
use crate::native_ann::generation::{
    NATIVE_QUALITY_ANN_RECEIPT_KEY, NATIVE_QUALITY_COVERAGE_KEY, NATIVE_QUALITY_DOCUMENT_IDS_KEY,
    encode_partial_quality_document_ids,
};
use crate::native_ann::{NativeGenerationSnapshot, NativeGenerationTopology, NativeWorker};
use crate::{Cx, IndexableDocument, SearchResult};

/// Remove documents or edit their title and metadata without loading models.
///
/// Only an authenticated retained snapshot can create this plan. Surviving
/// documents keep their exact IDs and bodies. Each tier preserves its complete
/// frozen identity and storage policy. When source documents remain,
/// deletions tombstone matching live rows without rewriting stored vectors.
/// An empty source instead has a zero-row vector image per required tier. The
/// new Quill image contains only surviving source records, including titles and
/// metadata.
/// Each exact/HNSW policy is inherited independently from the selected owner.
///
/// Preparation exports the retained source within the caller's payload budget
/// and pins the original authority. Build writes only a fresh private directory.
/// The result still requires ordinary candidate admission and expected-authority
/// publication; preparing or building it never changes the selected generation.
/// Retained predecessors still contain their original rows.
pub struct NativeGenerationDeletion {
    authority: Arc<OpenedGenerationSnapshotV1>,
    directory: PathBuf,
    generation: ArtifactGenerationIdentityV1,
    source: CommitRange,
    primary: Arc<ValidatedFsviBytes>,
    quality: Option<Arc<ValidatedFsviBytes>>,
    documents: Vec<IndexableDocument>,
    max_source_bytes: usize,
    deleted: BTreeSet<String>,
    tier: EmbedderTierTag,
    retrieval: NativeBuildRetrieval,
    quality_retrieval: Option<NativeBuildRetrieval>,
    coverage: VectorCohortCoverage,
    blocking_pool: Option<BlockingPoolHandle>,
}

impl NativeGenerationDeletion {
    #[allow(clippy::too_many_arguments)]
    pub(in crate::native_ann) fn from_authority(
        cx: &Cx,
        directory: impl AsRef<Path>,
        generation: ArtifactGenerationIdentityV1,
        snapshot: &NativeGenerationSnapshot,
        max_source_bytes: usize,
        primary: Arc<ValidatedFsviBytes>,
        quality: Option<Arc<ValidatedFsviBytes>>,
    ) -> SearchResult<Self> {
        checkpoint(cx, "native_ann.deletion.prepare")?;
        generation.validate()?;
        if snapshot.retained_snapshot().selected_history_of().is_some() {
            return Err(invalid(
                "deletion.authority",
                "reopened-predecessor",
                "deletions require the snapshot's originally selected authority pair",
            ));
        }
        if generation.sequence <= primary.witness().generation.sequence {
            return Err(invalid(
                "deletion.generation",
                "not-newer",
                "a deletion requires a strictly higher generation sequence",
            ));
        }
        let progressive = matches!(
            snapshot.topology(),
            NativeGenerationTopology::FullProgressive
                | NativeGenerationTopology::PartialQuality { .. }
        );
        if quality.is_some() != progressive
            || snapshot.quality_retrieval_configuration().is_some() != progressive
            || quality
                .as_ref()
                .is_some_and(|owner| owner.witness().generation != primary.witness().generation)
        {
            return Err(invalid(
                "deletion.inventory",
                "topology",
                "retained vector owners and policies must match the selected topology",
            ));
        }
        if let Some(pool) = cx.blocking_pool_handle() {
            NativeWorker::BUILD.require_pool(cx, &pool)?;
        }
        let directory = directory.as_ref();
        let directory = if directory.is_absolute() {
            directory.to_path_buf()
        } else {
            std::env::current_dir()?.join(directory)
        };
        let mut documents = snapshot.source_documents(cx, max_source_bytes)?;
        documents.sort_by(|left, right| left.id.cmp(&right.id));
        // Source export already joins each live primary ID to retained Quill.
        // Check both independent owners as well, before any work directory exists.
        validate_source_membership(cx, &primary, &documents, true)?;
        if let Some(owner) = &quality {
            validate_source_membership(
                cx,
                owner,
                &documents,
                snapshot.topology() == NativeGenerationTopology::FullProgressive,
            )?;
        }
        checkpoint(cx, "native_ann.deletion.prepared")?;
        Ok(Self {
            authority: Arc::clone(snapshot.retained_snapshot()),
            directory,
            generation,
            source: snapshot.metadata().commit_range.clone(),
            primary,
            quality,
            documents,
            max_source_bytes,
            deleted: BTreeSet::new(),
            tier: snapshot.tier(),
            retrieval: snapshot.retrieval_configuration(),
            quality_retrieval: snapshot.quality_retrieval_configuration(),
            blocking_pool: None,
            coverage: match snapshot.topology() {
                NativeGenerationTopology::PartialQuality { .. } => {
                    VectorCohortCoverage::PartialQuality
                }
                _ => VectorCohortCoverage::Complete,
            },
        })
    }

    /// Finalize vectors and graphs on this caller's existing blocking pool.
    ///
    /// Without an override, build uses the pool inherited through its Cx.
    /// Source validation and asynchronous Quill population stay on the caller.
    /// The pool owner must remain alive and drain its workers. A stopped pool
    /// fails before files are created; shutdown during submission never causes
    /// native vector or graph work to run on the async executor.
    ///
    /// Dropping queued work prevents it from starting. Running work observes
    /// child cancellation and can only leave unselected private files. Its
    /// owned predecessor pin outlives that work even if the caller is dropped.
    #[must_use]
    pub fn with_blocking_pool(mut self, pool: BlockingPoolHandle) -> Self {
        self.blocking_pool = Some(pool);
        self
    }

    fn build_pool(&self, cx: &Cx) -> SearchResult<Option<BlockingPoolHandle>> {
        checkpoint(cx, "native_ann.deletion.pool_admission")?;
        let pool = self
            .blocking_pool
            .clone()
            .or_else(|| cx.blocking_pool_handle());
        if let Some(pool) = &pool {
            NativeWorker::BUILD.require_pool(cx, pool)?;
        }
        Ok(pool)
    }

    /// Remove an ID from retained source and every tier that covers it.
    ///
    /// Repeated IDs are idempotent and absent IDs are no-ops. Build refuses an
    /// empty identifier before creating files. An old reader keeps its old rows.
    #[must_use]
    pub fn delete_document(mut self, id: impl Into<String>) -> Self {
        self.deleted.insert(id.into());
        self
    }

    /// Remove identifiers with the same semantics as [`Self::delete_document`].
    #[must_use]
    pub fn delete_documents<I, S>(self, ids: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        ids.into_iter().fold(self, Self::delete_document)
    }

    /// Replace the titles and metadata of the complete surviving source.
    ///
    /// Call after selecting deletions. Each surviving ID must occur exactly once
    /// with byte-identical content. The original snapshot and planned vector
    /// membership remain pinned while the successor lexical image is rebuilt.
    ///
    /// # Errors
    /// Refuses cancellation, a different ID or body, or a final source that
    /// exceeds the payload budget supplied when preparing this plan.
    pub fn replace_surviving_source(
        self,
        cx: &Cx,
        documents: Vec<IndexableDocument>,
    ) -> SearchResult<Self> {
        self.apply_retained_source_edits(cx, documents, true)
    }

    /// Replace title and metadata on a subset of the surviving documents.
    ///
    /// Each supplied ID must be live, unique, and accompanied by its exact
    /// retained body. Omitted survivors keep all their fields. The source
    /// budget covers the complete successor, including those omitted records.
    ///
    /// # Errors
    /// Refuses cancellation, unknown, deleted or repeated IDs, changed bodies,
    /// and successors that exceed the source budget. No files are created.
    pub fn update_surviving_source(
        self,
        cx: &Cx,
        documents: Vec<IndexableDocument>,
    ) -> SearchResult<Self> {
        self.apply_retained_source_edits(cx, documents, false)
    }

    fn apply_retained_source_edits(
        mut self,
        cx: &Cx,
        mut documents: Vec<IndexableDocument>,
        require_all: bool,
    ) -> SearchResult<Self> {
        checkpoint(cx, "native_ann.deletion.replace_source")?;
        let membership_error = || {
            invalid(
                "deletion.source_update",
                "membership",
                if require_all {
                    "the replacement must contain each surviving document ID exactly once"
                } else {
                    "each edited ID must identify a distinct surviving document"
                },
            )
        };
        if documents.len() > self.documents.len() {
            return Err(membership_error());
        }
        documents.sort_unstable_by(|left, right| left.id.cmp(&right.id));
        let mut edits = documents.into_iter().peekable();
        let mut remaining = self.max_source_bytes;
        for document in &mut self.documents {
            checkpoint(cx, "native_ann.deletion.replace_document")?;
            if self.deleted.contains(&document.id) {
                continue;
            }
            if let Some(edit) = edits.next_if(|edit| edit.id == document.id) {
                if edit.content != document.content {
                    return Err(invalid(
                        "deletion.source_update",
                        "changed-body",
                        "changed document bodies require their retained embedding producer",
                    ));
                }
                document.title = edit.title;
                document.metadata = edit.metadata;
            } else if require_all || edits.peek().is_some_and(|edit| edit.id < document.id) {
                return Err(membership_error());
            }
            let metadata_bytes = serde_json::to_vec(&document.metadata)
                .map_err(|error| invalid("deletion.source_update", "metadata", &error.to_string()))?
                .len();
            remaining = [
                document.id.len(),
                document.content.len(),
                document.title.as_ref().map_or(0, String::len),
                metadata_bytes,
            ]
            .into_iter()
            .try_fold(remaining, usize::checked_sub)
            .ok_or_else(|| {
                invalid(
                    "deletion.source_update",
                    "source-budget",
                    "the replacement exceeds the complete source payload budget",
                )
            })?;
        }
        if edits.next().is_some() {
            return Err(membership_error());
        }
        checkpoint(cx, "native_ann.deletion.replacement_validated")?;
        Ok(self)
    }

    /// Build a successor while preserving the selected tier topology.
    ///
    /// A partial quality owner must remain a nonempty proper subset of the
    /// surviving source. Use [`Self::build_with_realized_coverage`] to explicitly
    /// admit a boundary transition. Complete single- and two-tier generations
    /// may become empty while retaining their full embedding identities.
    ///
    /// Vector copying, admission, graph construction and graph persistence use
    /// the explicitly selected or Cx-inherited blocking pool. Without a pool,
    /// those operations run synchronously on the caller's execution lane.
    /// Source preflight and asynchronous Quill population stay on the caller.
    /// All stages observe cancellation. The image budget bounds encoded
    /// components, including the reserved activation manifest; it does not
    /// bound parsed graph memory or work files. Failed or abandoned builds may
    /// leave an unselected private directory and never publish a generation.
    ///
    /// # Errors
    /// Refuses empty IDs, invalid or backward source ranges, partial coverage
    /// boundaries, existing directories, image-budget exhaustion, invalid
    /// retained rows, unavailable workers, graph/lexical/receipt failures, I/O
    /// errors or cancellation.
    pub async fn build(
        self,
        cx: &Cx,
        source: CommitRange,
        max_image_bytes: usize,
    ) -> SearchResult<NativeBuiltExactGeneration> {
        Box::pin(self.build_with_coverage_policy(cx, source, max_image_bytes, false)).await
    }

    /// Build the topology actually left by deleting retained quality membership.
    ///
    /// For a partial predecessor, no surviving quality IDs yields fast-only;
    /// coverage of every surviving source ID yields complete progressive; a
    /// proper subset stays partial. Empty source becomes fast-only. A dropped
    /// quality owner contributes no vector, graph, policy or metadata entry.
    /// No surviving ID can gain coverage or acquire a newly inferred vector.
    /// Nonpartial predecessors keep their selected topology.
    ///
    /// # Errors
    /// Has the same errors and execution-lane contract as [`Self::build`], except
    /// that partial coverage boundaries are explicitly permitted.
    pub async fn build_with_realized_coverage(
        self,
        cx: &Cx,
        source: CommitRange,
        max_image_bytes: usize,
    ) -> SearchResult<NativeBuiltExactGeneration> {
        Box::pin(self.build_with_coverage_policy(cx, source, max_image_bytes, true)).await
    }

    #[allow(clippy::too_many_lines)]
    async fn build_with_coverage_policy(
        mut self,
        cx: &Cx,
        source: CommitRange,
        max_image_bytes: usize,
        realize_coverage: bool,
    ) -> SearchResult<NativeBuiltExactGeneration> {
        checkpoint(cx, "native_ann.deletion.build")?;
        let pool = self.build_pool(cx)?;
        if source
            .high
            .checked_sub(source.low)
            .and_then(|span| span.checked_add(1))
            .is_none()
            || source.low < self.source.low
            || source.high < self.source.high
        {
            return Err(invalid(
                "deletion.source",
                "invalid-or-backward",
                "deletions require a representable, nondecreasing source range",
            ));
        }
        if self.deleted.contains("") {
            return Err(invalid(
                "deletion.document_id",
                "empty",
                "deletions require nonempty document IDs",
            ));
        }
        let authority_pin = Arc::clone(&self.authority);
        let mut documents = Vec::new();
        for document in self.documents {
            checkpoint(cx, "native_ann.deletion.source")?;
            if !self.deleted.contains(&document.id) {
                documents.push(document);
            }
        }
        if self.coverage == VectorCohortCoverage::PartialQuality {
            let quality = self.quality.as_ref().ok_or_else(|| {
                invalid(
                    "deletion.inventory",
                    "missing-quality",
                    "a partial generation must retain its admitted quality owner",
                )
            })?;
            let mut covered = 0_usize;
            for physical in 0..quality.record_count() {
                checkpoint(cx, "native_ann.deletion.quality_membership")?;
                let row = quality.row(physical)?;
                if row.flags().is_live() && !self.deleted.contains(row.doc_id()) {
                    covered = covered.checked_add(1).ok_or_else(image_budget_error)?;
                }
            }
            if realize_coverage && covered == 0 {
                self.quality = None;
                self.quality_retrieval = None;
                self.coverage = VectorCohortCoverage::Complete;
            } else if realize_coverage && covered == documents.len() {
                self.coverage = VectorCohortCoverage::Complete;
            } else if covered == 0 || covered >= documents.len() {
                return Err(invalid(
                    "deletion.coverage",
                    "boundary",
                    "partial deletions must preserve a nonempty proper subset unless realized coverage is requested",
                ));
            }
        }
        self.documents = documents;
        let source_checkpoint = SourceCheckpointV1::derive(&source);
        // All retained source, vector and authority ownership travels with the
        // job. A dropped caller cannot release those pins while a worker drains.
        let finish =
            move |worker: &Cx| self.prepare_vectors(worker, source_checkpoint, max_image_bytes);
        let (retained, sealed) = match pool {
            Some(pool) => Box::pin(NativeWorker::BUILD.run(cx, pool, finish)).await?,
            None => finish(cx)?,
        };
        let SealedDeletionVectors {
            primary,
            quality,
            cohort,
            vector,
            primary_receipt,
            vector_receipt,
            documents_receipt,
            primary_graph,
            quality_graph,
            ann,
            ann_receipt,
            lexical_budget,
            directory,
            started,
        } = sealed;
        let ordered = ordered_sources(cx, &primary, &retained.documents)?;
        let (writer, reader, _seal) =
            hybrid::create_lexical(cx, &directory.join("lexical"), ordered).await?;
        hybrid::cohort::validate(cx, &reader, &retained.documents)?;
        checkpoint(cx, "native_ann.deletion.lexical")?;
        let snapshot = writer.snapshot()?;
        let image = snapshot
            .export_exact_image(cx, source_checkpoint, lexical_budget)
            .map_err(|error| invalid("deletion.lexical", "image", &error.to_string()))?;
        let lexical = image.bytes();
        let lexical_receipt = image.receipt().clone();
        let mut metadata = build_metadata(
            primary.identity_binding(),
            retained.tier,
            source,
            started,
            primary.witness().record_count,
            &primary_receipt,
            &lexical_receipt,
            primary_graph.as_ref().map(|(_, receipt)| receipt),
        )?;
        if let Some(cohort) = &cohort {
            let quality_receipt = cohort.quality_receipt();
            let quality_binding = cohort.quality().identity_binding();
            metadata.vector_artifacts[0].path =
                format!("fast/{}", metadata.vector_artifacts[0].path);
            metadata.embedders.insert(
                "quality".to_owned(),
                quality_binding.frozen_identity().clone(),
            );
            metadata.vector_artifacts.push(VectorArtifact {
                path: format!(
                    "quality/{}",
                    component_object_name_v1(
                        GenerationComponentRole::Vector,
                        quality_receipt.bytes.sha256,
                    )
                ),
                size_bytes: quality_receipt.bytes.byte_len,
                checksum: lower_hex(&quality_receipt.bytes.sha256),
                vector_count: cohort.quality().witness().record_count,
                dimension: quality_binding.frozen_identity().identity.space.dimension,
                embedder_tier: EmbedderTierTag::Quality,
            });
            let physical_rows = primary
                .witness()
                .record_count
                .checked_add(cohort.quality().witness().record_count)
                .ok_or_else(image_budget_error)?;
            for invariant in &mut metadata.activation_invariants {
                if let InvariantKind::VectorCountConsistency { expected_total } =
                    &mut invariant.kind
                {
                    *expected_total = physical_rows;
                    "Retained physical vector rows, including tombstones, match each admitted tier"
                        .clone_into(&mut invariant.description);
                }
            }
            if let Some((_, receipt)) = &quality_graph {
                metadata.metadata.insert(
                    NATIVE_QUALITY_ANN_RECEIPT_KEY.to_owned(),
                    serde_json::to_string(receipt).map_err(|error| {
                        invalid("deletion.ann", "serialization", &error.to_string())
                    })?,
                );
            }
            if retained.coverage == VectorCohortCoverage::PartialQuality {
                metadata.metadata.insert(
                    NATIVE_QUALITY_COVERAGE_KEY.to_owned(),
                    "partial_quality".to_owned(),
                );
                metadata.metadata.insert(
                    NATIVE_QUALITY_DOCUMENT_IDS_KEY.to_owned(),
                    encode_partial_quality_document_ids(cx, cohort.quality())?,
                );
            }
            metadata.manifest_hash = compute_manifest_hash(&metadata)?;
            require_valid(&validate_manifest(&metadata))?;
        }
        let metadata_bytes: Arc<[u8]> = serde_json::to_vec(&metadata)
            .map_err(|error| invalid("deletion.metadata", "serialization", &error.to_string()))?
            .into();
        let metadata_budget = remaining_budget(lexical_budget, lexical.len())?;
        if metadata_bytes.len() > metadata_budget {
            return Err(image_budget_error());
        }
        let metadata_receipt = ExactComponentReceiptV1::for_metadata_manifest(
            &metadata,
            &metadata_bytes,
            &documents_receipt,
        )
        .map_err(|error| invalid("deletion.metadata", "receipt", &error.to_string()))?;
        let components = ExactGenerationComponentsV1::admit(
            vector_receipt,
            lexical_receipt,
            ann_receipt,
            metadata_receipt,
        )
        .map_err(|error| invalid("deletion.components", "join", &error.to_string()))?;
        checkpoint(cx, "native_ann.deletion.complete")?;
        // Keep the original publication pin through the entire component join.
        drop(authority_pin);
        Ok(NativeBuiltExactGeneration {
            binding: primary.identity_binding().clone(),
            quality_binding: quality
                .as_ref()
                .map(|owner| owner.identity_binding().clone()),
            metadata,
            components,
            vector,
            ann,
            lexical,
            metadata_bytes,
            retrieval: retained.retrieval,
            quality_retrieval: retained.quality_retrieval,
            coverage: retained.coverage,
            max_image_bytes,
        })
    }
    // This entire native finalization stage is synchronous, so it can run on
    // the established worker without creating a runtime or polling Quill there.
    #[allow(clippy::too_many_lines)]
    fn prepare_vectors(
        self,
        cx: &Cx,
        source_checkpoint: SourceCheckpointV1,
        max_image_bytes: usize,
    ) -> SearchResult<(Self, SealedDeletionVectors)> {
        checkpoint(cx, "native_ann.deletion.finalize_vectors")?;
        let component_budget =
            remaining_budget(max_image_bytes, GENERATION_ACTIVATION_MANIFEST_MAX_BYTES_V2)?;
        let rebind = |owner: &ValidatedFsviBytes, budget| {
            if self.documents.is_empty() {
                owner.empty_successor(cx, self.generation, budget)
            } else {
                owner.rebind_generation_with_deletions(cx, self.generation, &self.deleted, budget)
            }
        };
        let primary_budget = if self.quality.is_some() {
            remaining_budget(component_budget, VECTOR_COHORT_HEADER_BYTES_V1)?
        } else {
            component_budget
        };
        if let Some(quality) = &self.quality
            && !self.documents.is_empty()
            && quality.owned_byte_len()
                > remaining_budget(primary_budget, self.primary.owned_byte_len())?
        {
            return Err(image_budget_error());
        }
        let primary = Arc::new(rebind(&self.primary, primary_budget)?);
        let quality = self
            .quality
            .as_ref()
            .map(|owner| {
                let budget = remaining_budget(primary_budget, primary.owned_byte_len())?;
                rebind(owner, budget).map(Arc::new)
            })
            .transpose()?;
        let cohort = quality
            .as_ref()
            .map(|owner| {
                ExactVectorCohortV1::build_with_coverage(
                    cx,
                    (primary.identity_binding(), primary.owned_bytes()),
                    (owner.identity_binding(), owner.owned_bytes()),
                    source_checkpoint,
                    self.coverage,
                    component_budget,
                )
            })
            .transpose()?;
        let vector = cohort
            .as_ref()
            .map_or_else(|| primary.owned_bytes(), ExactVectorCohortV1::bytes);
        let mut identifiers = Vec::new();
        identifiers
            .try_reserve_exact(primary.live_count())
            .map_err(|_| image_budget_error())?;
        for physical in 0..primary.record_count() {
            checkpoint(cx, "native_ann.deletion.vector_document")?;
            let row = primary.row(physical)?;
            if row.flags().is_live() {
                identifiers.push(row.doc_id().to_owned());
            }
        }
        let primary_receipt = vector_component_receipt(
            primary.witness(),
            identifiers.iter().map(String::as_str),
            source_checkpoint,
        )
        .map_err(|error| invalid("deletion.vector", "receipt", &error.to_string()))?;
        let vector_receipt = cohort.as_ref().map_or_else(
            || primary_receipt.clone(),
            |cohort| cohort.receipt().clone(),
        );
        let documents_receipt =
            CanonicalDocsetV1::from_ordered_live_documents(identifiers.iter().cloned())
                .map_err(|error| invalid("deletion.source", "receipt", &error.to_string()))?;
        let has_graph = matches!(self.retrieval, NativeBuildRetrieval::Hnsw { .. })
            || self
                .quality_retrieval
                .is_some_and(|policy| matches!(policy, NativeBuildRetrieval::Hnsw { .. }));
        let ann_budget = remaining_budget(component_budget, vector.len())?;
        let graph_budget = if cohort.is_some() && has_graph {
            remaining_budget(ann_budget, ANN_COHORT_HEADER_BYTES_V1)?
        } else {
            ann_budget
        };
        let started = timestamp_millis()?;
        checkpoint(cx, "native_ann.deletion.create")?;
        // Never adopt or truncate an existing directory, including a symlink.
        std::fs::create_dir(&self.directory)?;
        let directory = std::fs::canonicalize(&self.directory)?;
        let primary_graph = build_graph(
            cx,
            Arc::clone(&primary),
            self.retrieval,
            &directory.join("primary.fshnsw"),
            graph_budget,
        )?;
        let quality_graph = quality
            .as_ref()
            .zip(self.quality_retrieval)
            .map(|(owner, policy)| {
                build_graph(
                    cx,
                    Arc::clone(owner),
                    policy,
                    &directory.join("quality.fshnsw"),
                    remaining_budget(
                        graph_budget,
                        primary_graph.as_ref().map_or(0, |(bytes, _)| bytes.len()),
                    )?,
                )
            })
            .transpose()?
            .flatten();
        let (ann, ann_receipt) = if let Some(cohort) = &cohort
            && has_graph
        {
            let graphs = NativeAnnCohortV1::build(
                cx,
                cohort,
                primary_graph
                    .as_ref()
                    .map(|(bytes, receipt)| (receipt, Arc::clone(bytes))),
                quality_graph
                    .as_ref()
                    .map(|(bytes, receipt)| (receipt, Arc::clone(bytes))),
                ann_budget,
            )?;
            (Some(graphs.bytes()), Some(graphs.receipt().clone()))
        } else {
            let receipt = primary_graph
                .as_ref()
                .map(|(_, receipt)| {
                    ann_component_receipt(
                        receipt,
                        identifiers.iter().map(String::as_str),
                        source_checkpoint,
                    )
                    .map_err(|error| invalid("deletion.ann", "receipt", &error.to_string()))
                })
                .transpose()?;
            (
                primary_graph.as_ref().map(|(bytes, _)| Arc::clone(bytes)),
                receipt,
            )
        };
        let lexical_budget =
            remaining_budget(ann_budget, ann.as_ref().map_or(0, |bytes| bytes.len()))?;
        Ok((
            self,
            SealedDeletionVectors {
                primary,
                quality,
                cohort,
                vector,
                primary_receipt,
                vector_receipt,
                documents_receipt,
                primary_graph,
                quality_graph,
                ann,
                ann_receipt,
                lexical_budget,
                directory,
                started,
            },
        ))
    }
}

struct SealedDeletionVectors {
    primary: Arc<ValidatedFsviBytes>,
    quality: Option<Arc<ValidatedFsviBytes>>,
    cohort: Option<ExactVectorCohortV1>,
    vector: Arc<[u8]>,
    primary_receipt: ExactComponentReceiptV1,
    vector_receipt: ExactComponentReceiptV1,
    documents_receipt: CanonicalDocsetV1,
    primary_graph: Option<(Arc<[u8]>, NativeHnswGenerationReceiptV2)>,
    quality_graph: Option<(Arc<[u8]>, NativeHnswGenerationReceiptV2)>,
    ann: Option<Arc<[u8]>>,
    ann_receipt: Option<ExactComponentReceiptV1>,
    lexical_budget: usize,
    directory: PathBuf,
    started: u64,
}

fn validate_source_membership(
    cx: &Cx,
    owner: &ValidatedFsviBytes,
    documents: &[IndexableDocument],
    complete: bool,
) -> SearchResult<()> {
    if complete && owner.live_count() != documents.len() {
        return Err(invalid(
            "deletion.source",
            "cardinality",
            "the live primary source cohort must match its retained owner",
        ));
    }
    for physical in 0..owner.record_count() {
        checkpoint(cx, "native_ann.deletion.source_membership")?;
        let row = owner.row(physical)?;
        if row.flags().is_live()
            && documents
                .binary_search_by(|document| document.id.as_str().cmp(row.doc_id()))
                .is_err()
        {
            return Err(invalid(
                "deletion.source",
                "membership",
                "each retained live vector must belong to the authenticated source cohort",
            ));
        }
    }
    Ok(())
}

fn ordered_sources<'a>(
    cx: &Cx,
    owner: &ValidatedFsviBytes,
    documents: &'a [IndexableDocument],
) -> SearchResult<Vec<&'a IndexableDocument>> {
    validate_source_membership(cx, owner, documents, true)?;
    let mut ordered = Vec::new();
    ordered
        .try_reserve_exact(owner.live_count())
        .map_err(|_| image_budget_error())?;
    for physical in 0..owner.record_count() {
        checkpoint(cx, "native_ann.deletion.source_order")?;
        let row = owner.row(physical)?;
        if row.flags().is_live() {
            let position = documents
                .binary_search_by(|document| document.id.as_str().cmp(row.doc_id()))
                .map_err(|_| {
                    invalid(
                        "deletion.source",
                        "membership",
                        "each surviving vector must retain its complete source document",
                    )
                })?;
            ordered.push(&documents[position]);
        }
    }
    Ok(ordered)
}

fn build_graph(
    cx: &Cx,
    owner: Arc<ValidatedFsviBytes>,
    policy: NativeBuildRetrieval,
    path: &Path,
    budget: usize,
) -> SearchResult<Option<(Arc<[u8]>, NativeHnswGenerationReceiptV2)>> {
    let NativeBuildRetrieval::Hnsw { params, seed } = policy else {
        return Ok(None);
    };
    checkpoint(cx, "native_ann.deletion.graph")?;
    let graph = ValidatedNativeHnsw::build(cx, Arc::clone(&owner), params, seed)?;
    checkpoint(cx, "native_ann.deletion.graph_save")?;
    let receipt = graph.save(path)?;
    checkpoint(cx, "native_ann.deletion.graph_saved")?;
    capture_ann_image(cx, path, &receipt, owner, budget).map(Some)
}
