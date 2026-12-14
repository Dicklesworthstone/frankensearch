//! Authenticated retained source for replacing damaged derived components.
//!
//! This route admits the selected metadata and complete Quill source cohort
//! without opening a vector or ANN image. A dedicated reader supports explicit
//! keyword queries over this selected source. Publishing a replacement requires
//! building and admitting a new complete generation.

use std::collections::{BTreeMap, BTreeSet, BinaryHeap};
use std::sync::Arc;

use frankensearch_core::generation::{
    ActivationManifest, AuthorityRefV1, CanonicalDocsetV1, EmbedderTierTag,
    ExactComponentReceiptV1, GenerationComponentRole, GenerationManifest, InvariantKind,
    SourceCheckpointV1, validate_manifest,
};
use frankensearch_index::exact_component_adapters::vector_component_receipt;
use frankensearch_index::generation_root::generation_reader::{
    OpenedGenerationSourceV1, OpenedGenerationVectorSourceV1, component_object_name_v1,
};
use frankensearch_index::vector_cohort::{ExactVectorCohortV1, VectorCohortCoverage};
use frankensearch_index::{FsviV2IdentityBinding, ValidatedFsviBytes};
use frankensearch_quill::{
    DEFAULT_SCHEMA, KeeperSnapshot, QuillConfig, QuillIndexError, QuillSnapshotIndex,
};
use sha2::{Digest as _, Sha256};

use super::{
    NATIVE_QUALITY_COVERAGE_KEY, NativeGenerationTopology, checkpoint,
    declared_partial_quality_document_ids, lower_hex, refused, validate_artifact_metadata,
};
use crate::{Cx, IndexableDocument, LexicalRead, ScoredResult, SearchResult};

mod keyword_display;

/// IDHASH iteration is unordered. Keep only the smallest qualifying IDs as
/// borrowed slices into the pinned image, then hydrate the selected rows.
pub(super) fn read_source_page(
    cx: &Cx,
    lexical: &QuillSnapshotIndex,
    after_id: Option<&str>,
    limit: usize,
    mut remaining: usize,
) -> SearchResult<Vec<IndexableDocument>> {
    checkpoint(cx, "native_ann.generation.source_page")?;
    if limit == 0 {
        return Err(refused("source", "empty-page-limit"));
    }
    let snapshot = lexical
        .snapshot()
        .map_err(|_| refused("source", "lexical-snapshot"))?;
    if snapshot.schema() != DEFAULT_SCHEMA {
        return Err(refused("source", "unsupported-schema"));
    }
    let mut page = BinaryHeap::new();
    for segment in snapshot.segments() {
        let ids = segment
            .live_document_ids()
            .map_err(|_| refused("source", "invalid-lexical-identity"))?;
        for id in ids {
            checkpoint(cx, "native_ann.generation.source_page_id")?;
            if after_id.is_some_and(|cursor| id <= cursor) {
                continue;
            }
            if page.len() < limit {
                page.try_reserve(1)
                    .map_err(|_| refused("source", "allocation-failed"))?;
                page.push(id);
            } else if let Some(mut last) = page.peek_mut()
                && id < *last
            {
                *last = id;
            }
        }
    }
    if page.len() > remaining {
        return Err(refused("source", "stored-payload-limit"));
    }
    let fields = SourceComponents::source_fields()?;
    let mut documents = Vec::new();
    documents
        .try_reserve_exact(page.len())
        .map_err(|_| refused("source", "allocation-failed"))?;
    for id in page.into_sorted_vec() {
        documents.push(super::CompositeReaders::read_source_fields(
            lexical,
            cx,
            &snapshot,
            fields,
            id,
            &mut remaining,
            super::SourceContent::Complete,
        )?);
    }
    checkpoint(cx, "native_ann.generation.source_page_complete")?;
    Ok(documents)
}

/// Authenticated source from an explicitly selected, possibly damaged generation.
///
/// The fixed-authority capability authenticates the exact metadata and lexical
/// images. Admission additionally proves their source checkpoint, complete
/// ordered live document set, counts and caller-selected frozen identities.
/// The vector and ANN components are not opened or certified. In particular,
/// this handle cannot become a [`super::NativeGenerationSnapshot`], issue a
/// query, or silently repair an ordinary snapshot open.
///
/// A repair exports bounded source documents, builds new independently admitted
/// components, and publishes against [`Self::retained_source`]'s captured pair.
/// Keeping this value retains the original immutable source even if another
/// writer publishes while the replacement is being built.
pub struct NativeGenerationSource {
    authority: Arc<OpenedGenerationSourceV1>,
    components: SourceComponents,
    primary: FsviV2IdentityBinding,
    quality: Option<FsviV2IdentityBinding>,
    tier: EmbedderTierTag,
    topology: NativeGenerationTopology,
}

/// Read-only keyword search over the receipt-selected current Quill and metadata images.
/// This capability retains the authenticated corpus even across a later publication.
pub struct NativeGenerationKeywordReader {
    source: NativeGenerationSource,
}

impl NativeGenerationKeywordReader {
    pub(in crate::native_ann) fn new(source: NativeGenerationSource) -> Self {
        Self { source }
    }

    /// Physical authority selected when the reader was opened.
    #[must_use]
    pub fn authority(&self) -> AuthorityRefV1 {
        self.source.authority()
    }

    /// Number of authenticated live documents in this Quill image.
    #[must_use]
    pub fn document_count(&self) -> usize {
        usize::try_from(self.source.metadata().total_documents).unwrap_or(usize::MAX)
    }

    pub(in crate::native_ann) fn lexical(&self) -> &dyn LexicalRead {
        &self.source.components.lexical
    }

    pub(in crate::native_ann) fn has_live_document(&self, id: &str) -> SearchResult<bool> {
        let snapshot = self
            .source
            .components
            .lexical
            .snapshot()
            .map_err(|_| refused("source-keywords", "lexical-snapshot-failed"))?;
        Ok(snapshot
            .resolve_document_id(id)
            .map_err(|_| refused("source-keywords", "invalid-lexical-identity"))?
            .is_some())
    }

    /// Search the admitted Quill image and hydrate its BM25 winners.
    ///
    /// # Errors
    /// Propagates parser, admission, cancellation and hydration errors.
    pub async fn search(&self, cx: &Cx, query: &str, k: usize) -> SearchResult<Vec<ScoredResult>> {
        super::keywords::search(
            cx,
            self.lexical(),
            query,
            k.min(self.document_count()),
            |id| self.has_live_document(id),
        )
        .await
    }

    /// Select eligible original documents, then retrieve the top matching BM25 hits.
    /// Exact IDs and a literal prefix constrain which stored fields consume the
    /// cumulative source budget. Scores use corpus-wide statistics.
    ///
    /// # Errors
    /// Propagates field decoding, budget, query, hydration and cancellation errors.
    #[allow(clippy::too_many_arguments)]
    pub async fn search_filtered(
        &self,
        cx: &Cx,
        query: &str,
        k: usize,
        ids: Option<&BTreeSet<String>>,
        prefix: Option<&str>,
        max_source_bytes: usize,
        matches: impl FnMut(&IndexableDocument) -> bool,
    ) -> SearchResult<(Vec<ScoredResult>, usize)> {
        let allowed = self.select_ids(cx, ids, prefix, max_source_bytes, matches)?;
        let eligible = allowed.len();
        let hits = self.search_ids(cx, query, k, allowed).await?;
        Ok((hits, eligible))
    }

    /// Capture the live IDs matching an original-document predicate. The supplied
    /// ID and prefix constraints apply before reading any stored fields.
    ///
    /// # Errors
    /// Refuses invalid stored fields, exhausted cumulative budgets and cancellation.
    pub fn select_ids(
        &self,
        cx: &Cx,
        ids: Option<&BTreeSet<String>>,
        prefix: Option<&str>,
        max_source_bytes: usize,
        mut matches: impl FnMut(&IndexableDocument) -> bool,
    ) -> SearchResult<Arc<BTreeSet<String>>> {
        let mut allowed = BTreeSet::new();
        self.source
            .components
            .visit_documents(cx, ids, prefix, max_source_bytes, |doc| {
                if matches(&doc) {
                    allowed.insert(doc.id);
                }
                Ok(())
            })?;
        Ok(Arc::new(allowed))
    }

    /// Rank the live documents in an ID set, preserving corpus-wide BM25 scores.
    /// A warm caller may share the same admitted membership across requests.
    ///
    /// # Errors
    /// Returns lexical search, hydration and cancellation errors.
    pub async fn search_ids(
        &self,
        cx: &Cx,
        query: &str,
        k: usize,
        allowed: Arc<BTreeSet<String>>,
    ) -> SearchResult<Vec<ScoredResult>> {
        let k = k.min(allowed.len());
        let scoped = crate::native_ann::builder::scope::keyword_scope(self, allowed);
        super::keywords::search(cx, &scoped, query, k, |id| self.has_live_document(id)).await
    }

    /// Read the originals of requested live IDs on this pinned reader. Missing
    /// IDs are omitted and all selected stored fields share one byte budget.
    ///
    /// # Errors
    /// Returns field decoding, budget and cancellation errors before exposing rows.
    pub fn source_documents_for_ids(
        &self,
        cx: &Cx,
        ids: &BTreeSet<String>,
        max_source_bytes: usize,
    ) -> SearchResult<BTreeMap<String, IndexableDocument>> {
        let mut documents = BTreeMap::new();
        self.source
            .components
            .visit_documents(cx, Some(ids), None, max_source_bytes, |doc| {
                documents.insert(doc.id.clone(), doc);
                Ok(())
            })?;
        Ok(documents)
    }
}

/// Authenticated source for explicitly rebuilding partial quality as full coverage.
///
/// Admission proves the complete retained source and both independently expected
/// producer identities. The selected metadata must declare partial quality, but
/// neither vector owner nor its ANN image is opened. In particular, this capability
/// does not authenticate the old live quality membership or expose a topology
/// claiming that those rows are healthy. Historical physical vector counts are
/// never interpreted as proof of that membership.
///
/// This is an explicit alternative to subset-preserving repair when the selected
/// vectors are damaged. The caller must re-embed every source document in both
/// tiers, admit the new full generation, and publish against the captured pair in
/// [`Self::retained_source`]. This handle has no search or vector-reuse interface
/// and cannot be converted into a [`super::NativeGenerationSnapshot`].
pub struct NativeGenerationQualityCompletionSource {
    authority: Arc<OpenedGenerationSourceV1>,
    components: SourceComponents,
    primary: FsviV2IdentityBinding,
    quality: FsviV2IdentityBinding,
}

/// Authenticated retained vectors and source for repair without model inference.
///
/// The source and every independently identified vector tier are fully admitted,
/// including exact physical rows, independently checked live membership, source
/// checkpoint and metadata. Explicit partial admission retains a proper quality
/// subset of the complete fast and lexical corpus. The selected ANN image may
/// be missing or corrupt and is never read. This capability consequently has no
/// search interface or conversion to
/// an ordinary generation snapshot.
///
/// [`Self::rebuild`] preserves the source image and the exact stored vector bits
/// in a fresh artifact generation, then builds the explicitly requested graphs.
/// It requires no embedder, model installation, source export or document
/// inference. Publication remains a separate expected-pair operation.
pub struct NativeGenerationVectorSource {
    authority: Arc<OpenedGenerationVectorSourceV1>,
    source: NativeGenerationSource,
    primary: Arc<ValidatedFsviBytes>,
    quality: Option<Arc<ValidatedFsviBytes>>,
}

impl NativeGenerationVectorSource {
    /// Admit healthy retained vectors without admitting their damaged accelerator.
    ///
    /// The complete expected bindings must come from the caller's trusted
    /// selection, independently for each tier. Encoded source and vector bytes
    /// share one image budget; the absent or damaged ANN image consumes none.
    ///
    /// # Errors
    /// Refuses vector corruption, generation/identity/coverage/metadata mismatch,
    /// source admission failure, image budget overflow and cancellation.
    pub fn admit(
        cx: &Cx,
        authority: Arc<OpenedGenerationVectorSourceV1>,
        primary: &FsviV2IdentityBinding,
        quality: Option<&FsviV2IdentityBinding>,
        tier: EmbedderTierTag,
        max_image_bytes: usize,
    ) -> SearchResult<Self> {
        Self::admit_with_coverage(
            cx,
            authority,
            primary,
            quality,
            tier,
            VectorCohortCoverage::Complete,
            max_image_bytes,
        )
    }

    /// Admit a healthy complete fast owner and its retained proper quality subset.
    ///
    /// The independently expected bindings and actual FSVC v2 live rows must
    /// agree with the authenticated source metadata. Partial coverage is never
    /// inferred from a count or accepted by ordinary complete admission. This
    /// capability can rebuild damaged ANN images without filling or changing
    /// the selected quality subset, and does not admit the damaged accelerator.
    ///
    /// # Errors
    /// Refuses complete or malformed coverage, foreign identities, corrupt
    /// vectors/source, inconsistent metadata, image limits and cancellation.
    pub fn admit_partial_quality(
        cx: &Cx,
        authority: Arc<OpenedGenerationVectorSourceV1>,
        fast: &FsviV2IdentityBinding,
        quality: &FsviV2IdentityBinding,
        max_image_bytes: usize,
    ) -> SearchResult<Self> {
        Self::admit_with_coverage(
            cx,
            authority,
            fast,
            Some(quality),
            EmbedderTierTag::Fast,
            VectorCohortCoverage::PartialQuality,
            max_image_bytes,
        )
    }

    fn admit_with_coverage(
        cx: &Cx,
        authority: Arc<OpenedGenerationVectorSourceV1>,
        primary: &FsviV2IdentityBinding,
        quality: Option<&FsviV2IdentityBinding>,
        tier: EmbedderTierTag,
        coverage: VectorCohortCoverage,
        max_image_bytes: usize,
    ) -> SearchResult<Self> {
        checkpoint(cx, "native_ann.generation.vector_recovery_admit")?;
        if authority.retained_image_bytes() > u64::try_from(max_image_bytes).unwrap_or(u64::MAX) {
            return Err(refused("vector-recovery", "encoded-image-limit"));
        }
        let mut components = admit_source_components_with_coverage(
            cx,
            authority.source().manifest(),
            primary,
            quality,
            tier,
            authority.source().lexical_bytes(),
            &authority.source().metadata_bytes(),
            coverage,
            max_image_bytes,
        )?;
        let checkpoint_value = SourceCheckpointV1::derive(&components.metadata.commit_range);
        let activation = authority.source().manifest();
        let vector_bytes = authority.vector_bytes();
        let cohort = quality
            .map(|quality| {
                ExactVectorCohortV1::admit_with_coverage(
                    cx,
                    Arc::clone(&vector_bytes),
                    primary,
                    quality,
                    checkpoint_value,
                    coverage,
                    max_image_bytes,
                )
            })
            .transpose()?;
        let owner = if let Some(cohort) = &cohort {
            Arc::clone(cohort.fast())
        } else {
            let admitted = ValidatedFsviBytes::from_arc(vector_bytes, primary);
            checkpoint(cx, "native_ann.generation.vector_recovery_owner")?;
            Arc::new(admitted.map_err(|_| refused("vector-recovery", "invalid-vector-image"))?)
        };
        let mut identifiers = Vec::new();
        for physical in 0..owner.record_count() {
            checkpoint(cx, "native_ann.generation.vector_recovery_row")?;
            let row = owner.row(physical)?;
            if row.flags().is_live() {
                identifiers.push(row.doc_id().to_owned());
            }
        }
        let primary_receipt = vector_component_receipt(
            owner.witness(),
            identifiers.iter().map(String::as_str),
            checkpoint_value,
        )
        .map_err(|_| refused("vector-recovery", "invalid-live-document-set"))?;
        let vector_receipt = cohort
            .as_ref()
            .map_or(&primary_receipt, ExactVectorCohortV1::receipt);
        if vector_receipt.bytes != activation.components().vector
            || vector_receipt.docset_digest != activation.document_set_sha256()
            || vector_receipt.live_document_count != components.metadata.total_documents
        {
            return Err(refused("vector-recovery", "selected-vector-mismatch"));
        }
        let documents = CanonicalDocsetV1::from_ordered_live_documents(identifiers)
            .map_err(|_| refused("vector-recovery", "invalid-live-document-set"))?;
        let metadata_bytes = authority.source().metadata_bytes();
        let metadata_receipt = ExactComponentReceiptV1::for_metadata_manifest(
            &components.metadata,
            &metadata_bytes,
            &documents,
        )
        .map_err(|_| refused("vector-recovery", "metadata-document-set-mismatch"))?;
        metadata_receipt
            .verify_metadata_manifest(&components.metadata, &metadata_bytes)
            .map_err(|_| refused("vector-recovery", "metadata-receipt-mismatch"))?;
        validate_artifact_metadata(
            &components.metadata,
            primary,
            activation,
            &owner,
            &primary_receipt,
            quality.zip(cohort.as_ref()).map(|(binding, cohort)| {
                (binding, cohort.quality().as_ref(), cohort.quality_receipt())
            }),
        )?;
        let topology = match (cohort.as_ref(), coverage, tier) {
            (Some(cohort), VectorCohortCoverage::PartialQuality, _) => {
                let mut quality_document_ids = Vec::new();
                for physical in 0..cohort.quality().record_count() {
                    checkpoint(cx, "native_ann.generation.vector_recovery_quality_row")?;
                    let row = cohort.quality().row(physical)?;
                    if row.flags().is_live() {
                        quality_document_ids.push(row.doc_id().to_owned());
                    }
                }
                quality_document_ids.sort_unstable();
                if components
                    .partial_quality_document_ids
                    .as_ref()
                    .is_some_and(|declared| declared != &quality_document_ids)
                {
                    return Err(refused("vector-recovery", "quality-membership-mismatch"));
                }
                // Older partial generations can prove membership with healthy
                // retained owners even when their metadata has no source-only
                // recovery declaration. Never infer it from a physical count.
                components.partial_quality_document_ids = Some(quality_document_ids);
                let quality_documents = cohort.quality_receipt().live_document_count;
                let total_documents = cohort.fast_receipt().live_document_count;
                let coverage_ppm = u32::try_from(
                    u128::from(quality_documents) * 1_000_000 / u128::from(total_documents),
                )
                .map_err(|_| refused("vector-recovery", "quality-coverage-overflow"))?;
                NativeGenerationTopology::PartialQuality {
                    quality_documents,
                    total_documents,
                    coverage_ppm,
                }
            }
            (Some(_), VectorCohortCoverage::Complete, _) => {
                NativeGenerationTopology::FullProgressive
            }
            (None, _, EmbedderTierTag::Quality) => NativeGenerationTopology::QualityOnly,
            (None, _, EmbedderTierTag::Fast) => NativeGenerationTopology::FastOnly,
        };
        let source = NativeGenerationSource {
            authority: Arc::clone(authority.source()),
            components,
            primary: primary.clone(),
            quality: quality.cloned(),
            tier,
            topology,
        };
        let quality = cohort.as_ref().map(|cohort| Arc::clone(cohort.quality()));
        checkpoint(cx, "native_ann.generation.vector_recovery_ready")?;
        Ok(Self {
            authority,
            source,
            primary: owner,
            quality,
        })
    }

    /// Authenticated source, identities and original publication expectation.
    #[must_use]
    pub const fn source(&self) -> &NativeGenerationSource {
        &self.source
    }

    pub(in crate::native_ann) fn into_source(self) -> NativeGenerationSource {
        self.source
    }

    /// Exact qualified source/vector capability retained by this repair.
    #[must_use]
    pub const fn retained_vector_source(&self) -> &Arc<OpenedGenerationVectorSourceV1> {
        &self.authority
    }

    pub(in crate::native_ann) const fn primary_owner(&self) -> &Arc<ValidatedFsviBytes> {
        &self.primary
    }

    pub(in crate::native_ann) const fn quality_owner(&self) -> Option<&Arc<ValidatedFsviBytes>> {
        self.quality.as_ref()
    }
}

impl NativeGenerationSource {
    /// Admit the source selected by an explicit recovery authority capability.
    ///
    /// The bindings must come from the caller's expected selection; no producer
    /// is inferred from damaged vector bytes or substituted from metadata.
    /// `quality` is present only for a complete fast-plus-quality topology.
    /// Image admission is bounded independently from later source extraction.
    ///
    /// # Errors
    /// Refuses identity, generation, topology, source or metadata inconsistencies,
    /// malformed lexical images, image budget overflow and cancellation.
    pub fn admit(
        cx: &Cx,
        authority: Arc<OpenedGenerationSourceV1>,
        primary: &FsviV2IdentityBinding,
        quality: Option<&FsviV2IdentityBinding>,
        tier: EmbedderTierTag,
        max_image_bytes: usize,
    ) -> SearchResult<Self> {
        checkpoint(cx, "native_ann.generation.recovery_admit")?;
        if authority.retained_image_bytes() > u64::try_from(max_image_bytes).unwrap_or(u64::MAX) {
            return Err(refused("source-recovery", "encoded-image-limit"));
        }
        let components = admit_source_components(
            cx,
            authority.manifest(),
            primary,
            quality,
            tier,
            authority.lexical_bytes(),
            &authority.metadata_bytes(),
            max_image_bytes,
        )?;
        checkpoint(cx, "native_ann.generation.recovery_ready")?;
        Ok(Self {
            authority,
            components,
            primary: primary.clone(),
            quality: quality.cloned(),
            tier,
            topology: if quality.is_some() {
                NativeGenerationTopology::FullProgressive
            } else {
                match tier {
                    EmbedderTierTag::Fast => NativeGenerationTopology::FastOnly,
                    EmbedderTierTag::Quality => NativeGenerationTopology::QualityOnly,
                }
            },
        })
    }

    /// Admit a partial-quality source without opening either vector tier.
    ///
    /// Both independent bindings come from the caller's trusted selection. The
    /// selected metadata must authenticate a canonical proper subset of quality
    /// document IDs, and every declared ID must belong to the retained live
    /// lexical corpus. Older partial metadata without this declaration cannot
    /// authorize subset-preserving source repair. Healthy retained vectors or
    /// explicit full quality completion remain separate recovery capabilities.
    ///
    /// This handle certifies source and intended membership, never vector
    /// health. Rebuild both tiers with the returned source documents and exact
    /// [`Self::partial_quality_document_ids`], then admit the complete successor
    /// before expected-pair publication. No old vector bits are reusable here.
    ///
    /// # Errors
    /// Refuses missing, malformed or foreign membership, complete topology,
    /// identity/generation/source disagreement, image limits and cancellation.
    pub fn admit_partial_quality(
        cx: &Cx,
        authority: Arc<OpenedGenerationSourceV1>,
        fast: &FsviV2IdentityBinding,
        quality: &FsviV2IdentityBinding,
        max_image_bytes: usize,
    ) -> SearchResult<Self> {
        checkpoint(cx, "native_ann.generation.partial_source_admit")?;
        if authority.retained_image_bytes() > u64::try_from(max_image_bytes).unwrap_or(u64::MAX) {
            return Err(refused("source-recovery", "encoded-image-limit"));
        }
        let components = admit_source_components_with_coverage(
            cx,
            authority.manifest(),
            fast,
            Some(quality),
            EmbedderTierTag::Fast,
            authority.lexical_bytes(),
            &authority.metadata_bytes(),
            VectorCohortCoverage::PartialQuality,
            max_image_bytes,
        )?;
        let topology = components.partial_quality_topology()?;
        checkpoint(cx, "native_ann.generation.partial_source_ready")?;
        Ok(Self {
            authority,
            components,
            primary: fast.clone(),
            quality: Some(quality.clone()),
            tier: EmbedderTierTag::Fast,
            topology,
        })
    }

    /// Original source capability, including the exact publication expectation.
    #[must_use]
    pub const fn retained_source(&self) -> &Arc<OpenedGenerationSourceV1> {
        &self.authority
    }

    /// Exact authority selected for this recovery.
    #[must_use]
    pub fn authority(&self) -> AuthorityRefV1 {
        self.authority.head().authority
    }

    /// Authenticated intended topology; this is not a claim of healthy vectors.
    #[must_use]
    pub const fn topology(&self) -> NativeGenerationTopology {
        self.topology
    }

    /// Primary tier selected by the caller and authenticated metadata.
    #[must_use]
    pub const fn tier(&self) -> EmbedderTierTag {
        self.tier
    }

    /// Complete authenticated metadata of the damaged selection.
    /// Its vector/ANN descriptions are historical claims, not admitted images.
    #[must_use]
    pub const fn metadata(&self) -> &GenerationManifest {
        &self.components.metadata
    }

    /// Exact expected primary identity and original artifact generation.
    #[must_use]
    pub const fn binding(&self) -> &FsviV2IdentityBinding {
        &self.primary
    }

    /// Independent expected quality binding for a two-tier generation.
    #[must_use]
    pub const fn quality_binding(&self) -> Option<&FsviV2IdentityBinding> {
        self.quality.as_ref()
    }

    /// Exact authenticated quality membership for a partial source repair.
    ///
    /// IDs are returned in canonical lexicographic order. Membership is proven
    /// by the source metadata or independently admitted retained vector rows;
    /// historical physical vector counts alone never establish it.
    ///
    /// # Errors
    /// Refuses nonpartial topology, absent membership, allocation failure or
    /// cancellation without returning a partial list.
    pub fn partial_quality_document_ids(&self, cx: &Cx) -> SearchResult<Vec<String>> {
        checkpoint(cx, "native_ann.generation.partial_source_ids")?;
        if !matches!(
            self.topology,
            NativeGenerationTopology::PartialQuality { .. }
        ) {
            return Err(refused("source-recovery", "partial-quality-required"));
        }
        let declared = self
            .components
            .partial_quality_document_ids
            .as_ref()
            .ok_or_else(|| refused("source-recovery", "quality-membership-required"))?;
        let mut identifiers = Vec::new();
        identifiers
            .try_reserve_exact(declared.len())
            .map_err(|_| refused("source-recovery", "source-allocation-failed"))?;
        for id in declared {
            checkpoint(cx, "native_ann.generation.partial_source_id")?;
            identifiers.push(id.clone());
        }
        checkpoint(cx, "native_ann.generation.partial_source_ids_complete")?;
        Ok(identifiers)
    }

    /// Recover all live documents in authenticated lexical generation order.
    ///
    /// The byte limit covers the aggregate stored IDs, content, titles and
    /// canonical metadata payloads before decoding or allocating those fields.
    /// Holes and tombstones are omitted; the complete admitted live count must
    /// be recovered. No partial source collection is returned on failure.
    ///
    /// # Errors
    /// Refuses malformed or missing stored fields, noncanonical metadata,
    /// count mismatches, source budget overflow, allocation failure and cancellation.
    pub fn source_documents(
        &self,
        cx: &Cx,
        max_source_bytes: usize,
    ) -> SearchResult<Vec<IndexableDocument>> {
        self.components.source_documents(cx, max_source_bytes)
    }

    pub(in crate::native_ann) fn source_document_page(
        &self,
        cx: &Cx,
        after_id: Option<&str>,
        limit: usize,
        max_source_bytes: usize,
    ) -> SearchResult<Vec<IndexableDocument>> {
        read_source_page(
            cx,
            &self.components.lexical,
            after_id,
            limit,
            max_source_bytes,
        )
    }

    /// Recover one exact live ID from the authenticated lexical source.
    ///
    /// Only the selected document's stored fields count against the source
    /// budget. The complete source image and live document set were admitted
    /// before this lookup, independently of the derived vector and ANN images.
    ///
    /// # Errors
    /// Refuses cancellation, invalid stored fields, and insufficient budget.
    pub fn source_document(
        &self,
        cx: &Cx,
        id: &str,
        mut max_source_bytes: usize,
    ) -> SearchResult<Option<IndexableDocument>> {
        checkpoint(cx, "native_ann.generation.recovery_source")?;
        let snapshot = self
            .components
            .lexical
            .snapshot()
            .map_err(|_| refused("source-recovery", "lexical-snapshot-failed"))?;
        let resolved = snapshot
            .resolve_document_id(id)
            .map_err(|_| refused("source-recovery", "invalid-lexical-identity"))?;
        let document = resolved
            .map(|resolved| {
                self.components.read_source_document(
                    cx,
                    resolved.global_docid,
                    id,
                    SourceComponents::source_fields()?,
                    &mut max_source_bytes,
                )
            })
            .transpose()?;
        checkpoint(cx, "native_ann.generation.recovery_source_complete")?;
        Ok(document)
    }
}

impl NativeGenerationQualityCompletionSource {
    /// Admit a selected partial-quality source for an explicit full rebuild.
    ///
    /// Both bindings must come independently from the caller's trusted selection.
    /// Source admission reads only the selected metadata and complete Quill image;
    /// missing or damaged vectors and graphs do not become searchable or reusable.
    /// Ordinary [`NativeGenerationSource::admit`] continues to refuse partial
    /// metadata, so this coverage expansion is never an implicit repair fallback.
    ///
    /// # Errors
    /// Refuses complete or single-tier metadata, foreign identities, generation
    /// disagreement, invalid source/metadata, image limits and cancellation.
    pub fn admit(
        cx: &Cx,
        authority: Arc<OpenedGenerationSourceV1>,
        fast: &FsviV2IdentityBinding,
        quality: &FsviV2IdentityBinding,
        max_image_bytes: usize,
    ) -> SearchResult<Self> {
        checkpoint(cx, "native_ann.generation.quality_completion_source_admit")?;
        if authority.retained_image_bytes() > u64::try_from(max_image_bytes).unwrap_or(u64::MAX) {
            return Err(refused("source-recovery", "encoded-image-limit"));
        }
        let components = admit_source_components_with_coverage(
            cx,
            authority.manifest(),
            fast,
            Some(quality),
            EmbedderTierTag::Fast,
            authority.lexical_bytes(),
            &authority.metadata_bytes(),
            VectorCohortCoverage::PartialQuality,
            max_image_bytes,
        )?;
        checkpoint(cx, "native_ann.generation.quality_completion_source_ready")?;
        Ok(Self {
            authority,
            components,
            primary: fast.clone(),
            quality: quality.clone(),
        })
    }

    /// Exact retained source capability and captured publication expectation.
    #[must_use]
    pub const fn retained_source(&self) -> &Arc<OpenedGenerationSourceV1> {
        &self.authority
    }

    /// Exact authority selected for this explicit coverage-expanding recovery.
    #[must_use]
    pub fn authority(&self) -> AuthorityRefV1 {
        self.authority.head().authority
    }

    /// Authenticated source metadata, including its unchanged source checkpoint.
    /// Vector and ANN descriptions remain historical claims, not admitted images
    /// or evidence of the old live quality membership.
    #[must_use]
    pub const fn metadata(&self) -> &GenerationManifest {
        &self.components.metadata
    }

    /// Independently expected fast identity and original artifact generation.
    #[must_use]
    pub const fn binding(&self) -> &FsviV2IdentityBinding {
        &self.primary
    }

    /// Independently expected quality identity and original artifact generation.
    #[must_use]
    pub const fn quality_binding(&self) -> &FsviV2IdentityBinding {
        &self.quality
    }

    /// Recover every live source document for inference in both replacement tiers.
    ///
    /// The complete authenticated lexical census, source fields and metadata must
    /// fit the byte budget. No source subset escapes on failure or cancellation.
    ///
    /// # Errors
    /// Refuses invalid stored fields, noncanonical metadata, count mismatches,
    /// source budget overflow, allocation failure and cancellation.
    pub fn source_documents(
        &self,
        cx: &Cx,
        max_source_bytes: usize,
    ) -> SearchResult<Vec<IndexableDocument>> {
        self.components.source_documents(cx, max_source_bytes)
    }
}

struct SourceComponents {
    metadata: GenerationManifest,
    lexical: QuillSnapshotIndex,
    partial_quality_document_ids: Option<Vec<String>>,
}

#[allow(clippy::too_many_arguments)]
fn admit_source_components(
    cx: &Cx,
    activation: &ActivationManifest,
    primary: &FsviV2IdentityBinding,
    quality: Option<&FsviV2IdentityBinding>,
    tier: EmbedderTierTag,
    lexical_bytes: Arc<[u8]>,
    metadata_bytes: &[u8],
    max_image_bytes: usize,
) -> SearchResult<SourceComponents> {
    admit_source_components_with_coverage(
        cx,
        activation,
        primary,
        quality,
        tier,
        lexical_bytes,
        metadata_bytes,
        VectorCohortCoverage::Complete,
        max_image_bytes,
    )
}

// Partial metadata is admitted for retained-vector repair, explicit full quality
// completion, or subset-preserving source recovery with declared membership.
// Present membership is checked even when a caller intends full completion.
#[allow(clippy::too_many_arguments)]
fn admit_source_components_with_coverage(
    cx: &Cx,
    activation: &ActivationManifest,
    primary: &FsviV2IdentityBinding,
    quality: Option<&FsviV2IdentityBinding>,
    tier: EmbedderTierTag,
    lexical_bytes: Arc<[u8]>,
    metadata_bytes: &[u8],
    coverage: VectorCohortCoverage,
    max_image_bytes: usize,
) -> SearchResult<SourceComponents> {
    checkpoint(cx, "native_ann.generation.recovery_components")?;
    if coverage == VectorCohortCoverage::PartialQuality && quality.is_none() {
        return Err(refused("source-recovery", "missing-quality-binding"));
    }
    if activation.generation() != primary.generation()
        || quality.is_some_and(|binding| binding.generation() != activation.generation())
    {
        return Err(refused("source-recovery", "generation-mismatch"));
    }
    if let Some(quality) = quality {
        let primary_identity = &primary.frozen_identity().identity;
        let quality_identity = &quality.frozen_identity().identity;
        if tier != EmbedderTierTag::Fast
            || primary_identity.input.doc_id_semantics != quality_identity.input.doc_id_semantics
            || primary_identity.space.kind != quality_identity.space.kind
        {
            return Err(refused("source-recovery", "incompatible-tier-contracts"));
        }
    }
    let total = activation
        .canonical_bytes()
        .len()
        .checked_add(lexical_bytes.len())
        .and_then(|total| total.checked_add(metadata_bytes.len()));
    if total.is_none_or(|total| total > max_image_bytes) {
        return Err(refused("source-recovery", "encoded-image-limit"));
    }
    let declared = activation.components();
    for (image, receipt) in [
        (lexical_bytes.as_ref(), declared.lexical),
        (metadata_bytes, declared.metadata),
    ] {
        let mut digest = Sha256::new();
        for chunk in image.chunks(1024 * 1024) {
            checkpoint(cx, "native_ann.generation.recovery_hash")?;
            digest.update(chunk);
        }
        if u64::try_from(image.len()).ok() != Some(receipt.byte_len)
            || <[u8; 32]>::from(digest.finalize()) != receipt.sha256
        {
            return Err(refused("source-recovery", "component-image-mismatch"));
        }
    }
    checkpoint(cx, "native_ann.generation.recovery_metadata")?;
    let metadata: GenerationManifest = serde_json::from_slice(metadata_bytes)
        .map_err(|_| refused("source-recovery", "invalid-metadata-json"))?;
    if coverage == VectorCohortCoverage::Complete
        && metadata.metadata.contains_key(NATIVE_QUALITY_COVERAGE_KEY)
    {
        // This recovery builder always re-embeds every source in every tier.
        // It has no explicit quality-subset membership/reuse contract, and must
        // not silently turn a partial generation into a complete one.
        return Err(refused(
            "source-recovery",
            "partial-quality-repair-unsupported",
        ));
    }
    let declared_coverage = metadata
        .metadata
        .get(NATIVE_QUALITY_COVERAGE_KEY)
        .map(String::as_str);
    if !matches!(
        (coverage, declared_coverage),
        (VectorCohortCoverage::Complete, None)
            | (
                VectorCohortCoverage::PartialQuality,
                Some("partial_quality")
            )
    ) {
        return Err(refused(
            "source-recovery",
            "quality-coverage-contract-mismatch",
        ));
    }
    let partial_quality_document_ids = declared_partial_quality_document_ids(cx, &metadata)?;
    let tier_count = if quality.is_some() { 2 } else { 1 };
    if metadata.vector_artifacts.len() != tier_count
        || metadata.lexical_artifacts.len() != 1
        || metadata.embedders.len() != tier_count
        || !metadata.repair_descriptors.is_empty()
        || !validate_manifest(&metadata).is_valid()
        || metadata.generation_id != activation.generation().fingerprint()
    {
        return Err(refused("source-recovery", "invalid-metadata-contract"));
    }
    let lexical_artifact = &metadata.lexical_artifacts[0];
    if lexical_artifact.document_count != metadata.total_documents
        || lexical_artifact.size_bytes != declared.lexical.byte_len
        || lexical_artifact.checksum != lower_hex(&declared.lexical.sha256)
        || lexical_artifact.path
            != component_object_name_v1(GenerationComponentRole::Lexical, declared.lexical.sha256)
    {
        return Err(refused("source-recovery", "lexical-metadata-mismatch"));
    }
    let mut physical_rows = 0u64;
    for (position, (binding, expected_tier)) in std::iter::once((primary, tier))
        .chain(quality.map(|binding| (binding, EmbedderTierTag::Quality)))
        .enumerate()
    {
        let artifact = &metadata.vector_artifacts[position];
        let name = match expected_tier {
            EmbedderTierTag::Fast => "fast",
            EmbedderTierTag::Quality => "quality",
        };
        let minimum_rows = if position == 1 && coverage == VectorCohortCoverage::PartialQuality {
            1
        } else {
            metadata.total_documents
        };
        if artifact.embedder_tier != expected_tier
            || metadata.embedders.get(name) != Some(binding.frozen_identity())
            || usize::try_from(artifact.dimension).ok() != Some(binding.dimension())
            || artifact.vector_count < minimum_rows
            || (quality.is_none()
                && (artifact.size_bytes != declared.vector.byte_len
                    || artifact.checksum != lower_hex(&declared.vector.sha256)))
        {
            return Err(refused("source-recovery", "expected-identity-mismatch"));
        }
        physical_rows = physical_rows
            .checked_add(artifact.vector_count)
            .ok_or_else(|| refused("source-recovery", "record-count-overflow"))?;
    }
    for invariant in &metadata.activation_invariants {
        match &invariant.kind {
            InvariantKind::AllArtifactsVerified | InvariantKind::EmbedderRevisionMatch => {}
            InvariantKind::VectorCountConsistency { expected_total }
                if *expected_total == physical_rows => {}
            _ => {
                return Err(refused(
                    "source-recovery",
                    "unsupported-activation-predicate",
                ));
            }
        }
    }
    let source = SourceCheckpointV1::derive(&metadata.commit_range);
    if source.to_bytes() != activation.source_checkpoint_sha256() {
        return Err(refused("source-recovery", "source-checkpoint-mismatch"));
    }
    let receipt = ExactComponentReceiptV1 {
        role: GenerationComponentRole::Lexical,
        bytes: declared.lexical,
        docset_digest: activation.document_set_sha256(),
        live_document_count: metadata.total_documents,
        source_checkpoint: source.to_bytes(),
    };
    // This independently enumerates every live IDMAP row and checks the exact
    // ordered docset and count. A source subset cannot become repair authority.
    let admitted = KeeperSnapshot::from_exact_image(
        cx,
        lexical_bytes,
        DEFAULT_SCHEMA,
        source,
        &receipt,
        max_image_bytes,
    );
    checkpoint(cx, "native_ann.generation.recovery_lexical")?;
    let lexical = admitted.map_err(|_| refused("source-recovery", "lexical-admission-failed"))?;
    if let Some(identifiers) = &partial_quality_document_ids {
        for id in identifiers {
            checkpoint(cx, "native_ann.generation.recovery_quality_member")?;
            if lexical
                .resolve_document_id(id)
                .map_err(|_| refused("source-recovery", "quality-membership-lookup-failed"))?
                .is_none()
            {
                return Err(refused("source-recovery", "quality-membership-foreign-id"));
            }
        }
    }
    let reader = QuillSnapshotIndex::new(cx, lexical, QuillConfig::default());
    checkpoint(cx, "native_ann.generation.recovery_reader")?;
    let lexical = reader.map_err(|_| refused("source-recovery", "lexical-reader-failed"))?;
    #[cfg(feature = "native-runtime")]
    let lexical = lexical.with_serial_queries();
    Ok(SourceComponents {
        metadata,
        lexical,
        partial_quality_document_ids,
    })
}

impl SourceComponents {
    fn partial_quality_topology(&self) -> SearchResult<NativeGenerationTopology> {
        let identifiers = self
            .partial_quality_document_ids
            .as_ref()
            .ok_or_else(|| refused("source-recovery", "quality-membership-required"))?;
        let quality_documents = u64::try_from(identifiers.len())
            .map_err(|_| refused("source-recovery", "quality-coverage-overflow"))?;
        let total_documents = self.metadata.total_documents;
        if quality_documents == 0 || quality_documents >= total_documents {
            return Err(refused("source-recovery", "quality-membership-not-partial"));
        }
        let coverage_ppm =
            u32::try_from(u128::from(quality_documents) * 1_000_000 / u128::from(total_documents))
                .map_err(|_| refused("source-recovery", "quality-coverage-overflow"))?;
        Ok(NativeGenerationTopology::PartialQuality {
            quality_documents,
            total_documents,
            coverage_ppm,
        })
    }

    fn source_documents(
        &self,
        cx: &Cx,
        max_source_bytes: usize,
    ) -> SearchResult<Vec<IndexableDocument>> {
        checkpoint(cx, "native_ann.generation.recovery_source")?;
        let mut documents = Vec::new();
        let count = usize::try_from(self.metadata.total_documents)
            .map_err(|_| refused("source-recovery", "live-count-overflow"))?;
        if count > max_source_bytes {
            return Err(refused("source-recovery", "stored-payload-limit"));
        }
        documents
            .try_reserve_exact(count)
            .map_err(|_| refused("source-recovery", "source-allocation-failed"))?;
        self.visit_documents(cx, None, None, max_source_bytes, |doc| {
            documents.push(doc);
            Ok(())
        })?;
        if documents.len() != count {
            return Err(refused("source-recovery", "live-count-mismatch"));
        }
        Ok(documents)
    }

    fn visit_documents(
        &self,
        cx: &Cx,
        ids: Option<&BTreeSet<String>>,
        prefix: Option<&str>,
        mut remaining: usize,
        mut visit: impl FnMut(IndexableDocument) -> SearchResult<()>,
    ) -> SearchResult<()> {
        checkpoint(cx, "native_ann.generation.recovery_source")?;
        let snapshot = self
            .lexical
            .snapshot()
            .map_err(|_| refused("source-recovery", "lexical-snapshot-failed"))?;
        if snapshot.doc_count() != self.metadata.total_documents {
            return Err(refused("source-recovery", "live-count-mismatch"));
        }
        let prefix = prefix.unwrap_or_default();
        let fields = Self::source_fields()?;
        let mut read = |global_id, id: &str| {
            visit(self.read_source_document(cx, global_id, id, fields, &mut remaining)?)
        };
        if let Some(ids) = ids {
            for id in ids {
                checkpoint(cx, "native_ann.generation.recovery_source_row")?;
                if id.starts_with(prefix)
                    && let Some(row) = snapshot
                        .resolve_document_id(id)
                        .map_err(|_| refused("source-recovery", "invalid-lexical-identity"))?
                {
                    read(row.global_docid, id)?;
                }
            }
        } else {
            for segment in snapshot.segments() {
                let manifest = segment.manifest();
                for global_id in manifest.docid_lo..manifest.docid_hi {
                    checkpoint(cx, "native_ann.generation.recovery_source_row")?;
                    let global_id = u32::try_from(global_id)
                        .map_err(|_| refused("source-recovery", "invalid-document-id"))?;
                    if let Some(id) = segment.materialize_document_id(global_id)
                        && id.starts_with(prefix)
                    {
                        read(global_id, &id)?;
                    }
                }
            }
        }
        checkpoint(cx, "native_ann.generation.recovery_source_complete")
    }

    fn source_fields() -> SearchResult<[u16; 4]> {
        let mut fields = [0; 4];
        for (field, name) in fields
            .iter_mut()
            .zip(["id", "content", "title", "metadata_json"])
        {
            *field = DEFAULT_SCHEMA
                .fields
                .iter()
                .find(|field| field.name == name && field.stored)
                .ok_or_else(|| refused("source-recovery", "unsupported-schema"))?
                .id;
        }
        Ok(fields)
    }

    fn read_source_document(
        &self,
        cx: &Cx,
        global_id: u32,
        id: &str,
        fields: [u16; 4],
        remaining: &mut usize,
    ) -> SearchResult<IndexableDocument> {
        let mut values: [Vec<u8>; 4] = std::array::from_fn(|_| Vec::new());
        for (value, field) in values.iter_mut().zip(fields) {
            checkpoint(cx, "native_ann.generation.recovery_source_field")?;
            let bytes = self
                .lexical
                .stored_field_value_bounded(field, global_id, *remaining)
                .map_err(|error| match error {
                    QuillIndexError::StoredFieldBudgetExceeded { .. } => {
                        refused("source-recovery", "stored-payload-limit")
                    }
                    _ => refused("source-recovery", "invalid-stored-field"),
                })?
                .ok_or_else(|| refused("source-recovery", "missing-stored-field"))?;
            *remaining = remaining
                .checked_sub(bytes.len())
                .ok_or_else(|| refused("source-recovery", "stored-payload-limit"))?;
            *value = bytes;
        }
        let [stored_id, content, title, metadata_json] = values;
        let stored_id = String::from_utf8(stored_id)
            .map_err(|_| refused("source-recovery", "invalid-stored-utf8"))?;
        if stored_id != id {
            return Err(refused("source-recovery", "stored-id-mismatch"));
        }
        let content = String::from_utf8(content)
            .map_err(|_| refused("source-recovery", "invalid-stored-utf8"))?;
        let title = String::from_utf8(title)
            .map_err(|_| refused("source-recovery", "invalid-stored-utf8"))?;
        let metadata: BTreeMap<String, String> = serde_json::from_slice(&metadata_json)
            .map_err(|_| refused("source-recovery", "invalid-source-metadata"))?;
        if serde_json::to_vec(&metadata)
            .map_err(|_| refused("source-recovery", "invalid-source-metadata"))?
            != metadata_json
        {
            return Err(refused("source-recovery", "noncanonical-source-metadata"));
        }
        Ok(IndexableDocument {
            id: stored_id,
            content,
            title: (!title.is_empty()).then_some(title),
            metadata: metadata.into_iter().collect(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::super::NATIVE_QUALITY_DOCUMENT_IDS_KEY;
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use frankensearch_core::generation::{
        ActivationManifestV2, ArtifactGenerationIdentityV1, CanonicalDocsetV1, CommitRange,
        EmbeddingArtifactIdentityV1, EmbeddingIdentityBundleV1, EmbeddingSpaceKindV1,
        GenerationAuthorityActionV1, GenerationComponentReceiptV1, compute_manifest_hash,
    };
    use frankensearch_core::traits::{ModelCategory, SearchFuture};

    use crate::native_ann::builder::{
        NativeBuildPrecision, NativeBuildRetrieval, NativeBuiltExactGeneration, NativeIndexBuilder,
    };
    use crate::{Embedder, GenerationCandidateV1, SearchError};

    const BUDGET: usize = 16 * 1024 * 1024;

    struct Provider {
        identity: EmbeddingIdentityBundleV1,
        calls: AtomicUsize,
    }

    impl Provider {
        fn new(name: &str, dimension: u32) -> Self {
            let mut identity = EmbeddingIdentityBundleV1::explicit_test_model(name, dimension);
            identity.space.kind = EmbeddingSpaceKindV1::Semantic;
            identity.space.hash_control = None;
            identity.space.artifact_manifest_fingerprint = "a".repeat(64);
            identity.space.artifacts = vec![EmbeddingArtifactIdentityV1 {
                role: "weights".to_owned(),
                sha256: "b".repeat(64),
                size: 1,
            }];
            identity.producer.space_fingerprint = identity.space.fingerprint();
            identity
                .validate()
                .expect("valid synthetic semantic identity");
            Self {
                identity,
                calls: AtomicUsize::new(0),
            }
        }
    }

    impl Embedder for Provider {
        fn embed<'a>(&'a self, _: &'a Cx, _: &'a str) -> SearchFuture<'a, Vec<f32>> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Box::pin(async move {
                let mut vector = vec![0.0; self.dimension()];
                vector[0] = 1.0;
                Ok(vector)
            })
        }

        fn identity(&self) -> SearchResult<&EmbeddingIdentityBundleV1> {
            Ok(&self.identity)
        }

        fn dimension(&self) -> usize {
            usize::try_from(self.identity.space.dimension).unwrap()
        }

        fn id(&self) -> &str {
            &self.identity.space.logical_model_id
        }

        fn model_name(&self) -> &str {
            self.id()
        }

        fn is_semantic(&self) -> bool {
            true
        }

        fn category(&self) -> ModelCategory {
            ModelCategory::TransformerEmbedder
        }
    }

    struct Fixture {
        directory: tempfile::TempDir,
        built: NativeBuiltExactGeneration,
        candidate: GenerationCandidateV1,
        primary: Arc<Provider>,
        quality: Arc<Provider>,
        tier: EmbedderTierTag,
    }

    impl Fixture {
        fn admit(&self, cx: &Cx, budget: usize) -> SearchResult<SourceComponents> {
            self.admit_images(
                cx,
                self.candidate.manifest(),
                self.built
                    .component_bytes(GenerationComponentRole::Lexical)
                    .unwrap(),
                &self
                    .built
                    .component_bytes(GenerationComponentRole::Metadata)
                    .unwrap(),
                budget,
            )
        }

        fn admit_images(
            &self,
            cx: &Cx,
            manifest: &ActivationManifest,
            lexical: Arc<[u8]>,
            metadata: &[u8],
            budget: usize,
        ) -> SearchResult<SourceComponents> {
            admit_source_components(
                cx,
                manifest,
                self.built.binding(),
                self.built.quality_binding(),
                self.tier,
                lexical,
                metadata,
                budget,
            )
        }

        fn admit_for_completion(&self, cx: &Cx, budget: usize) -> SearchResult<SourceComponents> {
            admit_source_components_with_coverage(
                cx,
                self.candidate.manifest(),
                self.built.binding(),
                self.built.quality_binding(),
                EmbedderTierTag::Fast,
                self.built
                    .component_bytes(GenerationComponentRole::Lexical)
                    .unwrap(),
                &self
                    .built
                    .component_bytes(GenerationComponentRole::Metadata)
                    .unwrap(),
                VectorCohortCoverage::PartialQuality,
                budget,
            )
        }
    }

    async fn fixture(cx: &Cx, tier: EmbedderTierTag, full: bool) -> Fixture {
        fixture_with_policies(
            cx,
            tier,
            full,
            NativeBuildRetrieval::Exact,
            NativeBuildRetrieval::Exact,
            false,
        )
        .await
    }

    async fn fixture_with_policies(
        cx: &Cx,
        tier: EmbedderTierTag,
        full: bool,
        primary_policy: NativeBuildRetrieval,
        quality_policy: NativeBuildRetrieval,
        empty: bool,
    ) -> Fixture {
        fixture_with_coverage(
            cx,
            tier,
            full,
            primary_policy,
            quality_policy,
            empty,
            VectorCohortCoverage::Complete,
        )
        .await
    }

    async fn fixture_with_coverage(
        cx: &Cx,
        tier: EmbedderTierTag,
        full: bool,
        primary_policy: NativeBuildRetrieval,
        quality_policy: NativeBuildRetrieval,
        empty: bool,
        coverage: VectorCohortCoverage,
    ) -> Fixture {
        let directory = tempfile::tempdir().unwrap();
        let primary = Arc::new(Provider::new("source-primary", 2));
        let quality = Arc::new(Provider::new("source-quality", 3));
        let mut builder = NativeIndexBuilder::new(
            directory.path().join("build"),
            ArtifactGenerationIdentityV1::new(7, [0x31; 16]).unwrap(),
            primary.clone(),
        )
        .unwrap()
        .with_fast_storage(NativeBuildPrecision::F16, primary_policy);
        if !empty {
            builder = builder
                .add_document(
                    IndexableDocument::new("alpha", "recover α unchanged")
                        .with_title("Retained title")
                        .with_metadata("z", "last")
                        .with_metadata("a", "first"),
                )
                .add_document(IndexableDocument::new("beta", "another document"));
        }
        if full {
            builder = builder
                .with_quality_embedder(quality.clone())
                .unwrap()
                .with_quality_storage(NativeBuildPrecision::F32, quality_policy)
                .unwrap();
        }
        let source = CommitRange { low: 3, high: 9 };
        let built = if coverage == VectorCohortCoverage::PartialQuality {
            builder
                .build_partial_quality_generation(cx, source, ["alpha".to_owned()], BUDGET)
                .await
        } else if full {
            builder
                .build_progressive_generation(cx, source, BUDGET)
                .await
        } else {
            builder
                .build_exact_generation(cx, tier, source, BUDGET)
                .await
        }
        .expect("authenticated source fixture");
        let candidate = built
            .candidate(
                [0x32; 16],
                None,
                GenerationAuthorityActionV1::Activate,
                [0x33; 32],
            )
            .unwrap();
        primary.calls.store(0, Ordering::SeqCst);
        quality.calls.store(0, Ordering::SeqCst);
        Fixture {
            directory,
            built,
            candidate,
            primary,
            quality,
            tier,
        }
    }

    fn reseal(
        fixture: &Fixture,
        metadata: &[u8],
        source: [u8; 32],
        docset: [u8; 32],
    ) -> ActivationManifest {
        let mut components = fixture.candidate.manifest().components();
        components.metadata = GenerationComponentReceiptV1 {
            byte_len: u64::try_from(metadata.len()).unwrap(),
            sha256: Sha256::digest(metadata).into(),
        };
        ActivationManifest::V2(
            ActivationManifestV2::new(
                1,
                None,
                GenerationAuthorityActionV1::Activate,
                fixture.built.binding().generation(),
                [0x33; 32],
                source,
                docset,
                components,
            )
            .unwrap(),
        )
    }

    #[test]
    fn partial_quality_source_cannot_be_repaired_as_complete_coverage() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let fixture = fixture(&cx, EmbedderTierTag::Fast, true).await;
            let mut metadata = fixture.built.metadata().clone();
            metadata.metadata.insert(
                NATIVE_QUALITY_COVERAGE_KEY.to_owned(),
                "partial_quality".to_owned(),
            );
            metadata.manifest_hash =
                frankensearch_core::generation::compute_manifest_hash(&metadata).unwrap();
            let metadata = serde_json::to_vec(&metadata).unwrap();
            let manifest = reseal(
                &fixture,
                &metadata,
                fixture.candidate.manifest().source_checkpoint_sha256(),
                fixture.candidate.manifest().document_set_sha256(),
            );
            let error = fixture
                .admit_images(
                    &cx,
                    &manifest,
                    fixture
                        .built
                        .component_bytes(GenerationComponentRole::Lexical)
                        .unwrap(),
                    &metadata,
                    BUDGET,
                )
                .err()
                .expect("source-only repair cannot invent full quality membership");
            assert!(
                matches!(error, crate::SearchError::InvalidConfig { value, .. }
                if value == "partial-quality-repair-unsupported")
            );
            assert_eq!(fixture.primary.calls.load(Ordering::SeqCst), 0);
            assert_eq!(fixture.quality.calls.load(Ordering::SeqCst), 0);
        });
    }

    #[test]
    fn partial_source_repair_requires_canonical_authenticated_live_membership() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let fixture = fixture_with_coverage(
                &cx,
                EmbedderTierTag::Fast,
                true,
                NativeBuildRetrieval::Exact,
                NativeBuildRetrieval::Exact,
                false,
                VectorCohortCoverage::PartialQuality,
            )
            .await;
            let lexical = fixture
                .built
                .component_bytes(GenerationComponentRole::Lexical)
                .unwrap();
            let selected = fixture.candidate.manifest();
            for encoded in [
                None,
                Some("null"),
                Some("{}"),
                Some("not-json"),
                Some("[1]"),
                Some("[]"),
                Some("[\"\"]"),
                Some("[\"alpha\",\"alpha\"]"),
                Some("[\"beta\",\"alpha\"]"),
                Some("[\"alpha\",\"beta\"]"),
                Some("[ \"alpha\" ]"),
                Some("[\"not-in-source\"]"),
            ] {
                let mut metadata = fixture.built.metadata().clone();
                if let Some(encoded) = encoded {
                    metadata.metadata.insert(
                        NATIVE_QUALITY_DOCUMENT_IDS_KEY.to_owned(),
                        encoded.to_owned(),
                    );
                } else {
                    metadata.metadata.remove(NATIVE_QUALITY_DOCUMENT_IDS_KEY);
                }
                metadata.manifest_hash = compute_manifest_hash(&metadata).unwrap();
                let metadata = serde_json::to_vec(&metadata).unwrap();
                let manifest = reseal(
                    &fixture,
                    &metadata,
                    selected.source_checkpoint_sha256(),
                    selected.document_set_sha256(),
                );
                let source = admit_source_components_with_coverage(
                    &cx,
                    &manifest,
                    fixture.built.binding(),
                    fixture.built.quality_binding(),
                    EmbedderTierTag::Fast,
                    Arc::clone(&lexical),
                    &metadata,
                    VectorCohortCoverage::PartialQuality,
                    BUDGET,
                );
                if encoded.is_none() {
                    // Missing older metadata may still authorize explicit full
                    // completion, but cannot claim the lost partial membership.
                    assert!(matches!(
                        source.unwrap().partial_quality_topology(),
                        Err(SearchError::InvalidConfig { value, .. })
                            if value == "quality-membership-required"
                    ));
                } else if encoded == Some("[\"not-in-source\"]") {
                    assert!(matches!(
                        source,
                        Err(SearchError::InvalidConfig { value, .. })
                            if value == "quality-membership-foreign-id"
                    ));
                } else {
                    assert!(source.is_err(), "malformed membership {encoded:?}");
                }
            }

            // Even a syntactically valid live subset cannot replace authenticated
            // membership without changing the selected metadata receipt.
            let mut changed = fixture.built.metadata().clone();
            changed.metadata.insert(
                NATIVE_QUALITY_DOCUMENT_IDS_KEY.to_owned(),
                "[\"beta\"]".to_owned(),
            );
            changed.manifest_hash = compute_manifest_hash(&changed).unwrap();
            assert!(matches!(
                admit_source_components_with_coverage(
                    &cx,
                    selected,
                    fixture.built.binding(),
                    fixture.built.quality_binding(),
                    EmbedderTierTag::Fast,
                    lexical,
                    &serde_json::to_vec(&changed).unwrap(),
                    VectorCohortCoverage::PartialQuality,
                    BUDGET,
                ),
                Err(SearchError::InvalidConfig { value, .. })
                    if value == "component-image-mismatch"
            ));
            let valid = fixture.admit_for_completion(&cx, BUDGET).unwrap();
            assert_eq!(
                valid.partial_quality_document_ids.as_deref(),
                Some(["alpha".to_owned()].as_slice()),
            );
            assert_eq!(
                valid.partial_quality_topology().unwrap(),
                NativeGenerationTopology::PartialQuality {
                    quality_documents: 1,
                    total_documents: 2,
                    coverage_ppm: 500_000,
                }
            );
            assert_eq!(fixture.primary.calls.load(Ordering::SeqCst), 0);
            assert_eq!(fixture.quality.calls.load(Ordering::SeqCst), 0);
        });
    }

    #[test]
    fn partial_completion_source_survives_derived_image_damage_without_query_admission() {
        use frankensearch_index::native_hnsw::HnswParams;

        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let policy = NativeBuildRetrieval::Hnsw {
                params: HnswParams::default(),
                seed: 17,
            };
            let fixture = fixture_with_coverage(
                &cx,
                EmbedderTierTag::Fast,
                true,
                policy,
                policy,
                false,
                VectorCohortCoverage::PartialQuality,
            )
            .await;
            assert!(matches!(
                fixture.admit(&cx, BUDGET),
                Err(SearchError::InvalidConfig { value, .. })
                    if value == "partial-quality-repair-unsupported"
            ));
            let selected = fixture.candidate.manifest();
            let lexical = fixture
                .built
                .component_bytes(GenerationComponentRole::Lexical)
                .unwrap();
            let metadata = fixture
                .built
                .component_bytes(GenerationComponentRole::Metadata)
                .unwrap();
            let exact_image_budget =
                selected.canonical_bytes().len() + lexical.len() + metadata.len();
            for role in [
                GenerationComponentRole::Vector,
                GenerationComponentRole::Ann,
            ] {
                let mut vector = fixture
                    .built
                    .component_bytes(GenerationComponentRole::Vector)
                    .unwrap()
                    .to_vec();
                let mut ann = fixture
                    .built
                    .component_bytes(GenerationComponentRole::Ann)
                    .unwrap()
                    .to_vec();
                match role {
                    GenerationComponentRole::Vector => vector[0] ^= 1,
                    GenerationComponentRole::Ann => ann[0] ^= 1,
                    _ => unreachable!(),
                }
                assert!(
                    super::super::admit_components_with_coverage(
                        &cx,
                        selected,
                        fixture.built.binding(),
                        fixture.built.quality_binding(),
                        DEFAULT_SCHEMA,
                        QuillConfig::default(),
                        [vector.into(), Arc::clone(&lexical), Arc::clone(&metadata)],
                        Some(ann.into()),
                        VectorCohortCoverage::PartialQuality,
                        BUDGET,
                    )
                    .is_err(),
                    "damaged derived images never become queryable"
                );
                let source = fixture
                    .admit_for_completion(&cx, exact_image_budget)
                    .unwrap();
                let documents = source.source_documents(&cx, BUDGET).unwrap();
                assert_eq!(documents.len(), 2);
                let alpha = documents.iter().find(|doc| doc.id == "alpha").unwrap();
                assert_eq!(alpha.content, "recover α unchanged");
                assert_eq!(alpha.title.as_deref(), Some("Retained title"));
                assert_eq!(alpha.metadata["a"], "first");
                assert_eq!(alpha.metadata["z"], "last");
                let beta = documents.iter().find(|doc| doc.id == "beta").unwrap();
                assert_eq!(beta.content, "another document");
                assert!(beta.title.is_none());
                assert!(beta.metadata.is_empty());
                assert_eq!(
                    CanonicalDocsetV1::from_ordered_live_documents(
                        documents.iter().map(|document| document.id.as_str()),
                    )
                    .unwrap()
                    .digest(),
                    selected.document_set_sha256(),
                );
            }
            assert!(
                fixture
                    .admit_for_completion(&cx, exact_image_budget - 1)
                    .is_err()
            );
            assert_eq!(fixture.primary.calls.load(Ordering::SeqCst), 0);
            assert_eq!(fixture.quality.calls.load(Ordering::SeqCst), 0);
        });
    }

    #[test]
    fn partial_completion_source_requires_partial_metadata_and_independent_identities() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            for (tier, full) in [
                (EmbedderTierTag::Fast, false),
                (EmbedderTierTag::Quality, false),
                (EmbedderTierTag::Fast, true),
            ] {
                let complete = fixture(&cx, tier, full).await;
                assert!(complete.admit_for_completion(&cx, BUDGET).is_err());
            }
            let fixture = fixture_with_coverage(
                &cx,
                EmbedderTierTag::Fast,
                true,
                NativeBuildRetrieval::Exact,
                NativeBuildRetrieval::Exact,
                false,
                VectorCohortCoverage::PartialQuality,
            )
            .await;
            let lexical = fixture
                .built
                .component_bytes(GenerationComponentRole::Lexical)
                .unwrap();
            let metadata = fixture
                .built
                .component_bytes(GenerationComponentRole::Metadata)
                .unwrap();
            let fast = fixture.built.binding();
            let quality = fixture.built.quality_binding().unwrap();
            for replace_quality in [false, true] {
                let original = if replace_quality { quality } else { fast };
                let mut identity = original.frozen_identity().identity.clone();
                identity
                    .producer
                    .implementation_revision
                    .push_str("-foreign");
                let foreign =
                    FsviV2IdentityBinding::new(original.generation(), identity.freeze().unwrap())
                        .unwrap();
                let admitted = admit_source_components_with_coverage(
                    &cx,
                    fixture.candidate.manifest(),
                    if replace_quality { fast } else { &foreign },
                    Some(if replace_quality { &foreign } else { quality }),
                    EmbedderTierTag::Fast,
                    Arc::clone(&lexical),
                    &metadata,
                    VectorCohortCoverage::PartialQuality,
                    BUDGET,
                );
                assert!(matches!(
                    admitted,
                    Err(SearchError::InvalidConfig { value, .. })
                        if value == "expected-identity-mismatch"
                ));
            }
            for marker in [None, Some("unknown")] {
                let mut changed = fixture.built.metadata().clone();
                if let Some(marker) = marker {
                    changed
                        .metadata
                        .insert(NATIVE_QUALITY_COVERAGE_KEY.to_owned(), marker.to_owned());
                } else {
                    changed.metadata.remove(NATIVE_QUALITY_COVERAGE_KEY);
                }
                changed.manifest_hash = compute_manifest_hash(&changed).unwrap();
                let changed = serde_json::to_vec(&changed).unwrap();
                let manifest = reseal(
                    &fixture,
                    &changed,
                    fixture.candidate.manifest().source_checkpoint_sha256(),
                    fixture.candidate.manifest().document_set_sha256(),
                );
                assert!(matches!(
                    admit_source_components_with_coverage(
                        &cx,
                        &manifest,
                        fast,
                        Some(quality),
                        EmbedderTierTag::Fast,
                        Arc::clone(&lexical),
                        &changed,
                        VectorCohortCoverage::PartialQuality,
                        BUDGET,
                    ),
                    Err(SearchError::InvalidConfig { value, .. })
                        if value == "quality-coverage-contract-mismatch"
                ));
            }
            assert_eq!(fixture.primary.calls.load(Ordering::SeqCst), 0);
            assert_eq!(fixture.quality.calls.load(Ordering::SeqCst), 0);
        });
    }

    #[test]
    fn partial_completion_source_preserves_exact_source_checks_budgets_and_cancellation() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let fixture = fixture_with_coverage(
                &cx,
                EmbedderTierTag::Fast,
                true,
                NativeBuildRetrieval::Exact,
                NativeBuildRetrieval::Exact,
                false,
                VectorCohortCoverage::PartialQuality,
            )
            .await;
            let lexical = fixture
                .built
                .component_bytes(GenerationComponentRole::Lexical)
                .unwrap();
            let metadata = fixture
                .built
                .component_bytes(GenerationComponentRole::Metadata)
                .unwrap();
            let selected = fixture.candidate.manifest();
            for (source, docset) in [
                ([0x91; 32], selected.document_set_sha256()),
                (selected.source_checkpoint_sha256(), [0x92; 32]),
            ] {
                let manifest = reseal(&fixture, &metadata, source, docset);
                assert!(
                    admit_source_components_with_coverage(
                        &cx,
                        &manifest,
                        fixture.built.binding(),
                        fixture.built.quality_binding(),
                        EmbedderTierTag::Fast,
                        Arc::clone(&lexical),
                        &metadata,
                        VectorCohortCoverage::PartialQuality,
                        BUDGET,
                    )
                    .is_err()
                );
            }
            let mut damaged_lexical = lexical.to_vec();
            damaged_lexical[0] ^= 1;
            assert!(
                admit_source_components_with_coverage(
                    &cx,
                    selected,
                    fixture.built.binding(),
                    fixture.built.quality_binding(),
                    EmbedderTierTag::Fast,
                    damaged_lexical.into(),
                    &metadata,
                    VectorCohortCoverage::PartialQuality,
                    BUDGET,
                )
                .is_err()
            );
            let source = fixture.admit_for_completion(&cx, BUDGET).unwrap();
            let documents = source.source_documents(&cx, BUDGET).unwrap();
            let exact_source_bytes: usize = documents
                .iter()
                .map(|document| {
                    let metadata: BTreeMap<_, _> = document.metadata.iter().collect();
                    document.id.len()
                        + document.content.len()
                        + document.title.as_ref().map_or(0, String::len)
                        + serde_json::to_vec(&metadata).unwrap().len()
                })
                .sum();
            assert_eq!(
                source
                    .source_documents(&cx, exact_source_bytes)
                    .unwrap()
                    .len(),
                2
            );
            assert!(
                source
                    .source_documents(&cx, exact_source_bytes - 1)
                    .is_err()
            );
            cx.set_cancel_requested(true);
            assert!(matches!(
                fixture.admit_for_completion(&cx, 0),
                Err(SearchError::Cancelled { .. })
            ));
            assert!(matches!(
                source.source_documents(&cx, 0),
                Err(SearchError::Cancelled { .. })
            ));
            cx.set_cancel_requested(false);
            assert_eq!(source.source_documents(&cx, BUDGET).unwrap().len(), 2);
            assert_eq!(fixture.primary.calls.load(Ordering::SeqCst), 0);
            assert_eq!(fixture.quality.calls.load(Ordering::SeqCst), 0);
        });
    }

    #[test]
    fn source_admission_recovers_every_field_for_each_supported_topology_without_providers() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            for (tier, full) in [
                (EmbedderTierTag::Fast, false),
                (EmbedderTierTag::Quality, false),
                (EmbedderTierTag::Fast, true),
            ] {
                let fixture = fixture(&cx, tier, full).await;
                let images = fixture.candidate.manifest().components();
                let exact_budget = fixture.candidate.manifest_bytes().len()
                    + usize::try_from(images.lexical.byte_len + images.metadata.byte_len).unwrap();
                let admitted = fixture.admit(&cx, exact_budget).unwrap();
                assert!(fixture.admit(&cx, exact_budget - 1).is_err());
                let documents = admitted.source_documents(&cx, BUDGET).unwrap();
                assert_eq!(documents.len(), 2);
                let alpha = documents
                    .iter()
                    .find(|document| document.id == "alpha")
                    .unwrap();
                let beta = documents
                    .iter()
                    .find(|document| document.id == "beta")
                    .unwrap();
                // NativeGenerationSource::source_document_page is this call on
                // its admitted components' lexical image.
                let lexical = &admitted.lexical;
                let beta_bytes = beta.id.len() + beta.content.len() + 2; // empty metadata object
                let page = read_source_page(&cx, lexical, Some("az"), 1, beta_bytes).unwrap();
                assert_eq!(page.len(), 1);
                assert_eq!(page[0].id, beta.id);
                assert_eq!(page[0].content, beta.content);
                assert!(read_source_page(&cx, lexical, Some("alpha"), 1, beta_bytes - 1).is_err());
                assert!(
                    read_source_page(&cx, lexical, Some("beta"), 1, 0)
                        .unwrap()
                        .is_empty()
                );
                let both = read_source_page(&cx, lexical, None, 3, BUDGET).unwrap();
                assert_eq!(
                    both.iter().map(|doc| doc.id.as_str()).collect::<Vec<_>>(),
                    ["alpha", "beta"]
                );
                assert!(read_source_page(&cx, lexical, None, 0, BUDGET).is_err());
                assert_eq!(alpha.content, "recover α unchanged");
                assert_eq!(alpha.title.as_deref(), Some("Retained title"));
                assert_eq!(alpha.metadata["a"], "first");
                assert_eq!(alpha.metadata["z"], "last");
                assert_eq!(beta.content, "another document");
                assert!(beta.title.is_none());
                assert!(beta.metadata.is_empty());
                assert_eq!(
                    CanonicalDocsetV1::from_ordered_live_documents(
                        documents.iter().map(|document| document.id.as_str()),
                    )
                    .unwrap()
                    .digest(),
                    fixture.candidate.manifest().document_set_sha256(),
                );
                let exact_source_bytes: usize = documents
                    .iter()
                    .map(|document| {
                        let metadata: BTreeMap<_, _> = document.metadata.iter().collect();
                        document.id.len()
                            + document.content.len()
                            + document.title.as_ref().map_or(0, String::len)
                            + serde_json::to_vec(&metadata).unwrap().len()
                    })
                    .sum();
                assert_eq!(
                    admitted
                        .source_documents(&cx, exact_source_bytes)
                        .unwrap()
                        .len(),
                    2
                );
                assert!(
                    admitted
                        .source_documents(&cx, exact_source_bytes - 1)
                        .is_err()
                );
                assert_eq!(fixture.primary.calls.load(Ordering::SeqCst), 0);
                assert_eq!(fixture.quality.calls.load(Ordering::SeqCst), 0);
            }
        });
    }

    #[test]
    fn source_admission_refuses_foreign_producers_and_authenticated_source_mismatches() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let fixture = fixture(&cx, EmbedderTierTag::Fast, true).await;
            let lexical = fixture
                .built
                .component_bytes(GenerationComponentRole::Lexical)
                .unwrap();
            let metadata = fixture
                .built
                .component_bytes(GenerationComponentRole::Metadata)
                .unwrap();
            let selected = fixture.candidate.manifest();
            for binding in [
                fixture.built.binding(),
                fixture.built.quality_binding().unwrap(),
            ] {
                let mut identity = binding.frozen_identity().identity.clone();
                identity
                    .producer
                    .implementation_revision
                    .push_str("-foreign");
                let foreign =
                    FsviV2IdentityBinding::new(binding.generation(), identity.freeze().unwrap())
                        .unwrap();
                let (primary, quality) =
                    if binding.dimension() == fixture.built.binding().dimension() {
                        (&foreign, fixture.built.quality_binding())
                    } else {
                        (fixture.built.binding(), Some(&foreign))
                    };
                assert!(
                    admit_source_components(
                        &cx,
                        selected,
                        primary,
                        quality,
                        fixture.tier,
                        Arc::clone(&lexical),
                        &metadata,
                        BUDGET,
                    )
                    .is_err()
                );
            }
            for (source, docset) in [
                ([0x91; 32], selected.document_set_sha256()),
                (selected.source_checkpoint_sha256(), [0x92; 32]),
            ] {
                let manifest = reseal(&fixture, &metadata, source, docset);
                assert!(
                    fixture
                        .admit_images(&cx, &manifest, Arc::clone(&lexical), &metadata, BUDGET)
                        .is_err()
                );
            }
            let mut wrong_count = fixture.built.metadata().clone();
            wrong_count.total_documents = 1;
            wrong_count.lexical_artifacts[0].document_count = 1;
            wrong_count.manifest_hash = compute_manifest_hash(&wrong_count).unwrap();
            let wrong_count: Arc<[u8]> = serde_json::to_vec(&wrong_count).unwrap().into();
            let manifest = reseal(
                &fixture,
                &wrong_count,
                selected.source_checkpoint_sha256(),
                selected.document_set_sha256(),
            );
            assert!(
                fixture
                    .admit_images(&cx, &manifest, Arc::clone(&lexical), &wrong_count, BUDGET)
                    .is_err()
            );
            let mut corrupt_lexical = lexical.to_vec();
            corrupt_lexical[0] ^= 1;
            assert!(
                fixture
                    .admit_images(&cx, selected, corrupt_lexical.into(), &metadata, BUDGET)
                    .is_err()
            );
            assert_eq!(fixture.primary.calls.load(Ordering::SeqCst), 0);
            assert_eq!(fixture.quality.calls.load(Ordering::SeqCst), 0);
        });
    }

    #[test]
    fn source_recovery_cancellation_precedes_budget_refusals_and_returns_no_partial_documents() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let fixture = fixture(&cx, EmbedderTierTag::Fast, false).await;
            let admitted = fixture.admit(&cx, BUDGET).unwrap();
            cx.set_cancel_requested(true);
            assert!(matches!(
                fixture.admit(&cx, 0),
                Err(SearchError::Cancelled { .. })
            ));
            assert!(matches!(
                admitted.source_documents(&cx, 0),
                Err(SearchError::Cancelled { .. })
            ));
            cx.set_cancel_requested(false);
            assert_eq!(admitted.source_documents(&cx, BUDGET).unwrap().len(), 2);
            assert_eq!(fixture.primary.calls.load(Ordering::SeqCst), 0);
        });
    }

    #[cfg(target_os = "linux")]
    mod vector_rebuild {
        use super::*;
        use std::fs::{self, File, OpenOptions};
        use std::io::Write as _;
        use std::os::unix::fs::{OpenOptionsExt as _, PermissionsExt as _};

        use frankensearch_core::generation::{
            GenerationRootSecurityProfileV1, LocalAntiRollbackFloorStoreV1,
        };
        use frankensearch_index::generation_root::authority_publisher::{
            AUTHORITY_PUBLISHER_LOCK_BYTES_V1, AntiRollbackFloorProviderV1,
            ExpectedAuthorityPairV1, PublicationOutcomeV1,
        };
        use frankensearch_index::generation_root::generation_reader::{
            SnapshotHealthV1, SnapshotOpenOutcomeV1, SourceOpenOutcomeV1,
            VectorSourceOpenOutcomeV1, activation_manifest_path_v1, component_object_path_v1,
        };
        use frankensearch_index::generation_root::{
            GENERATION_ROOT_AUTHORITY_FILE_BYTES, GenerationRootAnchorLayout,
            QualifiedGenerationRoot,
        };
        use frankensearch_index::native_hnsw::HnswParams;

        use crate::native_ann::NativeGenerationSnapshot;
        use crate::{
            GenerationActivationV1, GenerationPublicationErrorV1, GenerationPublicationResultV1,
            GenerationPublisherV1,
        };

        const ROOT_ID: [u8; 16] = [0xb1; 16];
        const PROFILE: GenerationRootSecurityProfileV1 =
            GenerationRootSecurityProfileV1::CooperativeLocal;

        fn hnsw(seed: u64) -> NativeBuildRetrieval {
            NativeBuildRetrieval::Hnsw {
                params: HnswParams {
                    m: 4,
                    m0: 8,
                    ef_construction: 32,
                    ef_search: 32,
                },
                seed,
            }
        }

        fn root() -> (tempfile::TempDir, QualifiedGenerationRoot) {
            let directory = tempfile::Builder::new()
                .prefix(".frankensearch-vector-recovery-")
                .permissions(fs::Permissions::from_mode(0o700))
                .tempdir_in(std::env::var_os("HOME").unwrap())
                .unwrap();
            for (name, size) in [
                ("LOCK", AUTHORITY_PUBLISHER_LOCK_BYTES_V1),
                ("AUTHORITY", GENERATION_ROOT_AUTHORITY_FILE_BYTES),
            ] {
                let mut file = OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .mode(0o600)
                    .open(directory.path().join(name))
                    .unwrap();
                file.write_all(&vec![0; usize::try_from(size).unwrap()])
                    .unwrap();
                file.sync_all().unwrap();
            }
            File::open(directory.path()).unwrap().sync_all().unwrap();
            File::open(directory.path().parent().unwrap())
                .unwrap()
                .sync_all()
                .unwrap();
            let root = QualifiedGenerationRoot::admit(
                directory.path(),
                GenerationRootAnchorLayout::new(AUTHORITY_PUBLISHER_LOCK_BYTES_V1).unwrap(),
            )
            .unwrap();
            (directory, root)
        }

        fn publish(
            cx: &Cx,
            root: &QualifiedGenerationRoot,
            built: &NativeBuiltExactGeneration,
            candidate: &GenerationCandidateV1,
            expected: ExpectedAuthorityPairV1,
            profile: GenerationRootSecurityProfileV1,
            floor: Option<&dyn AntiRollbackFloorProviderV1>,
        ) -> Result<GenerationPublicationResultV1, GenerationPublicationErrorV1> {
            for (role, receipt) in candidate.manifest().components().iter() {
                root.stage_immutable_file(
                    &component_object_path_v1(role, receipt.sha256).unwrap(),
                    &built.component_bytes(role).unwrap(),
                )
                .unwrap();
            }
            root.stage_immutable_file(
                &activation_manifest_path_v1(candidate.authority().object_id).unwrap(),
                candidate.manifest_bytes(),
            )
            .unwrap();
            let mut publisher = GenerationPublisherV1::new(root, ROOT_ID, [0xb2; 16], profile)?;
            let attempt = publisher.prepare_attempt(
                candidate,
                expected,
                candidate.authority().object_id,
                candidate.authority().object_id,
            )?;
            publisher.publish_prepared(cx, candidate, &attempt, floor, BUDGET as u64)
        }

        fn open_source(
            cx: &Cx,
            root: &QualifiedGenerationRoot,
            fixture: &Fixture,
            profile: GenerationRootSecurityProfileV1,
            floor: Option<&dyn AntiRollbackFloorProviderV1>,
        ) -> NativeGenerationVectorSource {
            let VectorSourceOpenOutcomeV1::Opened(opened) = root
                .open_expected_generation_vector_source_for_recovery_with_budget(
                    ROOT_ID,
                    profile,
                    floor,
                    fixture.candidate.authority(),
                    fixture.built.binding().generation(),
                    BUDGET as u64,
                )
                .unwrap()
            else {
                panic!("intact selected source and vectors must remain recoverable");
            };
            let exact_budget = usize::try_from(opened.retained_image_bytes()).unwrap();
            assert!(
                NativeGenerationVectorSource::admit(
                    cx,
                    Arc::clone(&opened),
                    fixture.built.binding(),
                    fixture.built.quality_binding(),
                    fixture.tier,
                    exact_budget - 1,
                )
                .is_err()
            );
            NativeGenerationVectorSource::admit(
                cx,
                opened,
                fixture.built.binding(),
                fixture.built.quality_binding(),
                fixture.tier,
                exact_budget,
            )
            .unwrap()
        }

        fn damage(path: &std::path::Path, bytes: &[u8]) {
            fs::set_permissions(path, fs::Permissions::from_mode(0o600)).unwrap();
            fs::write(path, bytes).unwrap();
            fs::set_permissions(path, fs::Permissions::from_mode(0o400)).unwrap();
        }

        fn unchanged_rows(old: &ValidatedFsviBytes, new: &ValidatedFsviBytes) {
            assert_eq!(
                old.identity_binding().frozen_identity(),
                new.identity_binding().frozen_identity()
            );
            assert_eq!(old.record_count(), new.record_count());
            assert!(
                new.identity_binding().generation().sequence
                    > old.identity_binding().generation().sequence
            );
            for physical in 0..old.record_count() {
                let old = old.row(physical).unwrap();
                let new = new.row(physical).unwrap();
                assert_eq!(old.doc_id(), new.doc_id());
                assert_eq!(old.flags(), new.flags());
                assert_eq!(old.vector_bytes(), new.vector_bytes());
            }
        }

        #[test]
        fn partial_source_repair_preserves_coverage_after_both_derived_images_are_damaged() {
            asupersync::test_utils::run_test_with_cx(|cx| async move {
                let fixture = fixture_with_coverage(
                    &cx,
                    EmbedderTierTag::Fast,
                    true,
                    hnsw(11),
                    hnsw(29),
                    false,
                    VectorCohortCoverage::PartialQuality,
                )
                .await;
                let (directory, root) = root();
                let published = publish(
                    &cx,
                    &root,
                    &fixture.built,
                    &fixture.candidate,
                    ExpectedAuthorityPairV1::default(),
                    PROFILE,
                    None,
                )
                .unwrap();
                assert!(matches!(
                    published.publication,
                    PublicationOutcomeV1::Committed { .. }
                ));
                let Some(GenerationActivationV1::Installed(opened)) = published.activation else {
                    panic!("the partial fixture must publish a complete component closure");
                };
                let expected = opened.authority_pair();
                drop(opened);
                let selected = fixture.candidate.manifest();
                let components = selected.components();
                let vector_path = directory.path().join(component_object_name_v1(
                    GenerationComponentRole::Vector,
                    components.vector.sha256,
                ));
                let ann_path = directory.path().join(component_object_name_v1(
                    GenerationComponentRole::Ann,
                    components.ann.unwrap().sha256,
                ));
                damage(&vector_path, b"damaged partial vectors");
                damage(&ann_path, b"damaged partial graphs");
                let original_authority = fs::read(directory.path().join("AUTHORITY")).unwrap();
                assert!(matches!(
                    root.open_expected_generation_snapshot_with_budget(
                        ROOT_ID,
                        PROFILE,
                        None,
                        fixture.candidate.authority(),
                        BUDGET as u64,
                    )
                    .unwrap(),
                    SnapshotOpenOutcomeV1::Refused(_)
                ));
                let SourceOpenOutcomeV1::Opened(opened) = root
                    .open_expected_generation_source_for_recovery_with_budget(
                        ROOT_ID,
                        PROFILE,
                        None,
                        fixture.candidate.authority(),
                        fixture.built.binding().generation(),
                        BUDGET as u64,
                    )
                    .unwrap()
                else {
                    panic!("healthy selected source remains recoverable without derived images");
                };
                let image_budget = usize::try_from(opened.retained_image_bytes()).unwrap();
                let quality_binding = fixture.built.quality_binding().unwrap();
                assert!(matches!(
                    NativeGenerationSource::admit_partial_quality(
                        &cx,
                        Arc::clone(&opened),
                        fixture.built.binding(),
                        quality_binding,
                        image_budget - 1,
                    ),
                    Err(SearchError::InvalidConfig { value, .. })
                        if value == "encoded-image-limit"
                ));
                let source = NativeGenerationSource::admit_partial_quality(
                    &cx,
                    Arc::clone(&opened),
                    fixture.built.binding(),
                    quality_binding,
                    image_budget,
                )
                .unwrap();
                assert_eq!(source.retained_source().authority_pair(), expected);
                assert_eq!(
                    source.topology(),
                    NativeGenerationTopology::PartialQuality {
                        quality_documents: 1,
                        total_documents: 2,
                        coverage_ppm: 500_000,
                    }
                );
                assert_eq!(source.partial_quality_document_ids(&cx).unwrap(), ["alpha"]);
                assert!(source.source_documents(&cx, 1).is_err());
                cx.set_cancel_requested(true);
                assert!(matches!(
                    NativeGenerationSource::admit_partial_quality(
                        &cx,
                        opened,
                        fixture.built.binding(),
                        quality_binding,
                        0,
                    ),
                    Err(SearchError::Cancelled { .. })
                ));
                assert!(matches!(
                    source.partial_quality_document_ids(&cx),
                    Err(SearchError::Cancelled { .. })
                ));
                assert!(matches!(
                    source.source_documents(&cx, 0),
                    Err(SearchError::Cancelled { .. })
                ));
                cx.set_cancel_requested(false);
                assert_eq!(fixture.primary.calls.load(Ordering::SeqCst), 0);
                assert_eq!(fixture.quality.calls.load(Ordering::SeqCst), 0);
                assert_eq!(
                    fs::read(directory.path().join("AUTHORITY")).unwrap(),
                    original_authority
                );

                let documents = source.source_documents(&cx, BUDGET).unwrap();
                let repaired = NativeIndexBuilder::new(
                    fixture.directory.path().join("partial-source-repair"),
                    ArtifactGenerationIdentityV1::new(8, [0xc6; 16]).unwrap(),
                    fixture.primary.clone(),
                )
                .unwrap()
                .add_documents(documents)
                .with_fast_storage(NativeBuildPrecision::F16, hnsw(101))
                .with_quality_embedder(fixture.quality.clone())
                .unwrap()
                .with_quality_storage(NativeBuildPrecision::F32, hnsw(131))
                .unwrap()
                .build_partial_quality_generation(
                    &cx,
                    source.metadata().commit_range.clone(),
                    source.partial_quality_document_ids(&cx).unwrap(),
                    BUDGET,
                )
                .await
                .unwrap();
                assert_eq!(fixture.primary.calls.load(Ordering::SeqCst), 2);
                assert_eq!(fixture.quality.calls.load(Ordering::SeqCst), 1);
                let candidate = repaired
                    .candidate(
                        [0xc7; 16],
                        Some(fixture.candidate.authority()),
                        GenerationAuthorityActionV1::Repair,
                        [0xc8; 32],
                    )
                    .unwrap();
                assert_eq!(
                    candidate.manifest().document_set_sha256(),
                    selected.document_set_sha256()
                );
                assert_eq!(
                    candidate.manifest().source_checkpoint_sha256(),
                    selected.source_checkpoint_sha256()
                );
                repaired.validate_candidate(&cx, &candidate).unwrap();
                let outcome =
                    publish(&cx, &root, &repaired, &candidate, expected, PROFILE, None).unwrap();
                assert!(matches!(
                    outcome.publication,
                    PublicationOutcomeV1::Committed { .. }
                ));
                let Some(GenerationActivationV1::Installed(opened)) = outcome.activation else {
                    panic!("repaired partial generation must publish");
                };
                drop(opened);
                let SnapshotOpenOutcomeV1::Opened(opened) = root
                    .open_expected_generation_snapshot_with_budget(
                        ROOT_ID,
                        PROFILE,
                        None,
                        candidate.authority(),
                        BUDGET as u64,
                    )
                    .unwrap()
                else {
                    panic!("the repaired partial generation must reopen");
                };
                let reader = NativeGenerationSnapshot::admit_partial_quality(
                    &cx,
                    opened,
                    repaired.binding(),
                    repaired.quality_binding().unwrap(),
                    DEFAULT_SCHEMA,
                    QuillConfig::default(),
                    BUDGET,
                )
                .unwrap();
                assert_eq!(reader.topology(), source.topology());
                assert_eq!(reader.partial_quality_document_ids(&cx).unwrap(), ["alpha"]);
                assert_eq!(reader.source_documents(&cx, BUDGET).unwrap().len(), 2);
                assert_eq!(fs::read(&vector_path).unwrap(), b"damaged partial vectors");
                assert_eq!(fs::read(&ann_path).unwrap(), b"damaged partial graphs");
            });
        }

        #[test]
        fn damaged_graph_repair_preserves_vectors_and_source_and_publishes_every_topology() {
            asupersync::test_utils::run_test_with_cx(|cx| async move {
                for (tier, full, empty, externally_anchored) in [
                    (EmbedderTierTag::Fast, false, false, false),
                    (EmbedderTierTag::Quality, false, false, false),
                    (EmbedderTierTag::Fast, true, false, false),
                    (EmbedderTierTag::Fast, true, true, false),
                    (EmbedderTierTag::Fast, false, false, true),
                    (EmbedderTierTag::Quality, false, false, true),
                    (EmbedderTierTag::Fast, true, false, true),
                    (EmbedderTierTag::Fast, true, true, true),
                ] {
                    let fixture =
                        fixture_with_policies(&cx, tier, full, hnsw(11), hnsw(29), empty).await;
                    let (directory, root) = root();
                    let external_floor = externally_anchored.then(|| {
                        LocalAntiRollbackFloorStoreV1::open(
                            fixture.directory.path().join("external-floor"),
                        )
                        .unwrap()
                    });
                    let floor = external_floor
                        .as_ref()
                        .map(|floor| floor as &dyn AntiRollbackFloorProviderV1);
                    let profile = if externally_anchored {
                        GenerationRootSecurityProfileV1::RequiredExternal
                    } else {
                        PROFILE
                    };
                    // Bootstrap the previously unselected root with the real
                    // external CAS. All subsequent reads and repair publication
                    // require that floor; recovery never weakens its profile.
                    let published = publish(
                        &cx,
                        &root,
                        &fixture.built,
                        &fixture.candidate,
                        ExpectedAuthorityPairV1::default(),
                        PROFILE,
                        floor,
                    )
                    .unwrap();
                    assert!(matches!(
                        published.publication,
                        PublicationOutcomeV1::Committed { .. }
                    ));
                    let Some(GenerationActivationV1::Installed(initial)) = published.activation
                    else {
                        panic!("initial generation must be queryable");
                    };
                    let expected = initial.authority_pair();
                    drop(initial);
                    let original = fixture.candidate.manifest().components();
                    let graph_path = directory.path().join(component_object_name_v1(
                        GenerationComponentRole::Ann,
                        original.ann.unwrap().sha256,
                    ));
                    damage(&graph_path, b"damaged retained accelerator");
                    let authority_before = fs::read(directory.path().join("AUTHORITY")).unwrap();
                    assert!(matches!(
                        root.open_expected_generation_snapshot_with_budget(
                            ROOT_ID,
                            profile,
                            floor,
                            fixture.candidate.authority(),
                            BUDGET as u64,
                        )
                        .unwrap(),
                        SnapshotOpenOutcomeV1::Refused(_)
                    ));
                    let source = open_source(&cx, &root, &fixture, profile, floor);
                    assert_eq!(source.source().retained_source().authority_pair(), expected);
                    assert_eq!(source.source().retained_source().profile(), profile);
                    let initial_floor = external_floor
                        .as_ref()
                        .map(|floor| floor.load(ROOT_ID).unwrap().unwrap());
                    assert_eq!(source.source().retained_source().floor(), initial_floor);
                    let preserved: Vec<_> = original
                        .iter()
                        .filter(|(role, _)| *role != GenerationComponentRole::Ann)
                        .map(|(role, receipt)| {
                            let path = directory
                                .path()
                                .join(component_object_name_v1(role, receipt.sha256));
                            let bytes = fs::read(&path).unwrap();
                            (path, bytes)
                        })
                        .collect();
                    let generation = ArtifactGenerationIdentityV1::new(8, [0xc1; 16]).unwrap();
                    assert!(matches!(source.rebuild(
                        &cx, fixture.directory.path().join("repeated-graph"), generation,
                        hnsw(11), full.then_some(hnsw(29)), BUDGET,
                    ), Err(SearchError::InvalidConfig { value, .. }) if value == "same-retained-object"));
                    assert_eq!(
                        fs::read(directory.path().join("AUTHORITY")).unwrap(),
                        authority_before
                    );
                    let repaired = source
                        .rebuild(
                            &cx,
                            fixture.directory.path().join("fresh-graphs"),
                            generation,
                            hnsw(101),
                            full.then_some(hnsw(131)),
                            BUDGET,
                        )
                        .unwrap();
                    assert_eq!(
                        repaired
                            .component_bytes(GenerationComponentRole::Lexical)
                            .unwrap(),
                        fixture
                            .built
                            .component_bytes(GenerationComponentRole::Lexical)
                            .unwrap()
                    );
                    assert_eq!(
                        repaired.metadata().commit_range,
                        fixture.built.metadata().commit_range
                    );
                    assert_eq!(
                        repaired.metadata().total_documents,
                        if empty { 0 } else { 2 }
                    );
                    let vector = repaired
                        .component_bytes(GenerationComponentRole::Vector)
                        .unwrap();
                    if let Some(quality) = repaired.quality_binding() {
                        let cohort = ExactVectorCohortV1::admit(
                            &cx,
                            vector,
                            repaired.binding(),
                            quality,
                            SourceCheckpointV1::derive(&repaired.metadata().commit_range),
                            BUDGET,
                        )
                        .unwrap();
                        unchanged_rows(source.primary_owner(), cohort.fast());
                        unchanged_rows(source.quality_owner().unwrap(), cohort.quality());
                    } else {
                        let owner =
                            ValidatedFsviBytes::from_arc(vector, repaired.binding()).unwrap();
                        unchanged_rows(source.primary_owner(), &owner);
                    }
                    let candidate = repaired
                        .candidate(
                            [0xc2; 16],
                            Some(fixture.candidate.authority()),
                            GenerationAuthorityActionV1::Repair,
                            [0xc3; 32],
                        )
                        .unwrap();
                    assert_eq!(
                        candidate.manifest().source_checkpoint_sha256(),
                        fixture.candidate.manifest().source_checkpoint_sha256()
                    );
                    assert_eq!(
                        candidate.manifest().document_set_sha256(),
                        fixture.candidate.manifest().document_set_sha256()
                    );
                    assert_ne!(candidate.manifest().components().ann, original.ann);
                    repaired.validate_candidate(&cx, &candidate).unwrap();
                    assert_eq!(fixture.primary.calls.load(Ordering::SeqCst), 0);
                    assert_eq!(fixture.quality.calls.load(Ordering::SeqCst), 0);
                    let published = publish(
                        &cx,
                        &root,
                        &repaired,
                        &candidate,
                        expected,
                        source.source().retained_source().profile(),
                        floor,
                    )
                    .unwrap();
                    assert!(matches!(
                        published.publication,
                        PublicationOutcomeV1::Committed { .. }
                    ));
                    let Some(GenerationActivationV1::Installed(opened)) = published.activation
                    else {
                        panic!("repaired generation must install a complete snapshot");
                    };
                    assert_eq!(opened.profile(), profile);
                    if externally_anchored {
                        let receipt = opened
                            .floor()
                            .expect("repair retains its external CAS receipt");
                        assert_eq!(receipt.authority, candidate.authority());
                        assert_eq!(receipt.cas_version, initial_floor.unwrap().cas_version + 1);
                        assert_eq!(
                            opened.health(),
                            SnapshotHealthV1::ExternallyAnchored {
                                cas_version: receipt.cas_version
                            }
                        );
                    }
                    drop(opened);
                    let reopened_root = QualifiedGenerationRoot::admit(
                        directory.path(),
                        GenerationRootAnchorLayout::new(AUTHORITY_PUBLISHER_LOCK_BYTES_V1).unwrap(),
                    )
                    .unwrap();
                    let reopened_floor = external_floor.as_ref().map(|floor| {
                        LocalAntiRollbackFloorStoreV1::open(floor.directory()).unwrap()
                    });
                    let SnapshotOpenOutcomeV1::Opened(opened) = reopened_root
                        .open_expected_generation_snapshot_with_budget(
                            ROOT_ID,
                            profile,
                            reopened_floor
                                .as_ref()
                                .map(|floor| floor as &dyn AntiRollbackFloorProviderV1),
                            candidate.authority(),
                            BUDGET as u64,
                        )
                        .unwrap()
                    else {
                        panic!("a fresh root and floor provider must admit the published repair");
                    };
                    let reader = if let Some(quality) = repaired.quality_binding() {
                        NativeGenerationSnapshot::admit_progressive(
                            &cx,
                            opened,
                            repaired.binding(),
                            quality,
                            DEFAULT_SCHEMA,
                            QuillConfig::default(),
                            BUDGET,
                        )
                    } else {
                        NativeGenerationSnapshot::admit_exact(
                            &cx,
                            opened,
                            repaired.binding(),
                            DEFAULT_SCHEMA,
                            QuillConfig::default(),
                            BUDGET,
                        )
                    }
                    .unwrap();
                    assert_eq!(
                        reader.source_documents(&cx, BUDGET).unwrap().len(),
                        if empty { 0 } else { 2 }
                    );
                    if !empty {
                        let hits = if full {
                            reader
                                .search_refined_text(
                                    &cx,
                                    fixture.primary.as_ref(),
                                    fixture.quality.as_ref(),
                                    "recover",
                                    2,
                                )
                                .await
                        } else if tier == EmbedderTierTag::Quality {
                            reader
                                .search_quality_text(&cx, fixture.primary.as_ref(), "recover", 2)
                                .await
                        } else {
                            reader
                                .search_text(&cx, fixture.primary.as_ref(), "recover", 2)
                                .await
                        }
                        .unwrap();
                        assert_eq!(hits.len(), 2);
                        assert!(hits.iter().any(|hit| hit.doc_id == "alpha"));
                    }
                    assert_eq!(
                        fs::read(&graph_path).unwrap(),
                        b"damaged retained accelerator"
                    );
                    for (path, bytes) in preserved {
                        assert_eq!(
                            fs::read(path).unwrap(),
                            bytes,
                            "repair preserves incumbent source and vector bytes"
                        );
                    }
                    assert_eq!(source.source().retained_source().floor(), initial_floor);
                    // A second complete build cannot use its captured old physical pair
                    // after the first repair wins, even when its content is otherwise valid.
                    let stale = repaired
                        .candidate(
                            [0xc4; 16],
                            Some(fixture.candidate.authority()),
                            GenerationAuthorityActionV1::Repair,
                            [0xc5; 32],
                        )
                        .unwrap();
                    let selected_after = fs::read(directory.path().join("AUTHORITY")).unwrap();
                    let floor_after = external_floor
                        .as_ref()
                        .map(|floor| floor.load(ROOT_ID).unwrap());
                    if let Ok(result) =
                        publish(&cx, &root, &repaired, &stale, expected, profile, floor)
                    {
                        assert!(matches!(
                            result.publication,
                            PublicationOutcomeV1::NotCommitted(_)
                        ));
                    }
                    assert_eq!(
                        fs::read(directory.path().join("AUTHORITY")).unwrap(),
                        selected_after
                    );
                    assert_eq!(
                        external_floor
                            .as_ref()
                            .map(|floor| floor.load(ROOT_ID).unwrap()),
                        floor_after
                    );
                }
            });
        }

        #[test]
        fn retained_vectors_support_exact_and_independent_graph_policies_without_models() {
            asupersync::test_utils::run_test_with_cx(|cx| async move {
                let fixture = fixture(&cx, EmbedderTierTag::Fast, true).await;
                let (_directory, root) = root();
                publish(
                    &cx,
                    &root,
                    &fixture.built,
                    &fixture.candidate,
                    ExpectedAuthorityPairV1::default(),
                    PROFILE,
                    None,
                )
                .unwrap();
                let source = open_source(&cx, &root, &fixture, PROFILE, None);
                for (index, primary, quality) in [
                    (0, NativeBuildRetrieval::Exact, NativeBuildRetrieval::Exact),
                    (1, NativeBuildRetrieval::Exact, hnsw(0)),
                    (2, hnsw(2), NativeBuildRetrieval::Exact),
                ] {
                    let generation = ArtifactGenerationIdentityV1::new(8, [0xd1; 16]).unwrap();
                    let built = source
                        .rebuild(
                            &cx,
                            fixture.directory.path().join(format!("mixed-{index}")),
                            generation,
                            primary,
                            Some(quality),
                            BUDGET,
                        )
                        .unwrap();
                    assert_eq!(built.retrieval_configuration(), primary);
                    assert_eq!(built.quality_retrieval_configuration(), Some(quality));
                    let candidate = built
                        .candidate(
                            [0xd2; 16],
                            Some(fixture.candidate.authority()),
                            GenerationAuthorityActionV1::Repair,
                            [0xd3; 32],
                        )
                        .unwrap();
                    built.validate_candidate(&cx, &candidate).unwrap();
                    assert_eq!(
                        built
                            .component_bytes(GenerationComponentRole::Lexical)
                            .unwrap(),
                        fixture
                            .built
                            .component_bytes(GenerationComponentRole::Lexical)
                            .unwrap()
                    );
                    assert_eq!(candidate.manifest().components().ann.is_some(), index != 0);
                    if index == 0 {
                        // The factory reserves a maximum canonical activation header;
                        // the remaining budget is exactly the encoded component closure.
                        let exact = usize::try_from(candidate.manifest().components().iter().map(|(_, receipt)| receipt.byte_len).sum::<u64>()).unwrap()
                            + frankensearch_core::generation::GENERATION_ACTIVATION_MANIFEST_MAX_BYTES_V2;
                        let bounded = source
                            .rebuild(
                                &cx,
                                fixture.directory.path().join("exact-output-budget"),
                                generation,
                                primary,
                                Some(quality),
                                exact,
                            )
                            .unwrap();
                        bounded
                            .validate_candidate(
                                &cx,
                                &bounded
                                    .candidate(
                                        [0xd4; 16],
                                        Some(fixture.candidate.authority()),
                                        GenerationAuthorityActionV1::Repair,
                                        [0xd5; 32],
                                    )
                                    .unwrap(),
                            )
                            .unwrap();
                    }
                }
                assert_eq!(fixture.primary.calls.load(Ordering::SeqCst), 0);
                assert_eq!(fixture.quality.calls.load(Ordering::SeqCst), 0);
            });
        }

        #[test]
        fn vector_recovery_preflight_and_new_admission_fail_without_partial_publication() {
            asupersync::test_utils::run_test_with_cx(|cx| async move {
                let fixture = fixture(&cx, EmbedderTierTag::Fast, true).await;
                let (directory, root) = root();
                publish(
                    &cx,
                    &root,
                    &fixture.built,
                    &fixture.candidate,
                    ExpectedAuthorityPairV1::default(),
                    PROFILE,
                    None,
                )
                .unwrap();
                let source = open_source(&cx, &root, &fixture, PROFILE, None);
                let authority = fs::read(directory.path().join("AUTHORITY")).unwrap();
                let generation = ArtifactGenerationIdentityV1::new(8, [0xe1; 16]).unwrap();
                let path = fixture.directory.path().join("refused-work");
                for (generation, quality, budget) in [
                    (generation, Some(NativeBuildRetrieval::Exact), 0),
                    (
                        fixture.built.binding().generation(),
                        Some(NativeBuildRetrieval::Exact),
                        BUDGET,
                    ),
                    (generation, None, BUDGET),
                ] {
                    assert!(
                        source
                            .rebuild(
                                &cx,
                                &path,
                                generation,
                                NativeBuildRetrieval::Exact,
                                quality,
                                budget
                            )
                            .is_err()
                    );
                    assert!(!path.exists());
                }
                cx.set_cancel_requested(true);
                assert!(matches!(
                    source.rebuild(
                        &cx,
                        &path,
                        generation,
                        NativeBuildRetrieval::Exact,
                        Some(NativeBuildRetrieval::Exact),
                        0
                    ),
                    Err(SearchError::Cancelled { .. })
                ));
                cx.set_cancel_requested(false);
                assert!(!path.exists());
                let vector_path = directory.path().join(component_object_name_v1(
                    GenerationComponentRole::Vector,
                    fixture.candidate.manifest().components().vector.sha256,
                ));
                damage(&vector_path, b"damaged retained vector");
                assert!(!matches!(
                    root.open_expected_generation_vector_source_for_recovery_with_budget(
                        ROOT_ID,
                        PROFILE,
                        None,
                        fixture.candidate.authority(),
                        fixture.built.binding().generation(),
                        BUDGET as u64,
                    ),
                    Ok(VectorSourceOpenOutcomeV1::Opened(_))
                ));
                // A capability owns the bytes it already authenticated. It never
                // reopens a subsequently damaged vector pathname during repair.
                let built = source
                    .rebuild(
                        &cx,
                        &path,
                        generation,
                        NativeBuildRetrieval::Exact,
                        Some(NativeBuildRetrieval::Exact),
                        BUDGET,
                    )
                    .unwrap();
                built
                    .validate_candidate(
                        &cx,
                        &built
                            .candidate(
                                [0xe2; 16],
                                Some(fixture.candidate.authority()),
                                GenerationAuthorityActionV1::Repair,
                                [0xe3; 32],
                            )
                            .unwrap(),
                    )
                    .unwrap();
                assert_eq!(
                    fs::read(directory.path().join("AUTHORITY")).unwrap(),
                    authority
                );
                assert_eq!(fs::read(&vector_path).unwrap(), b"damaged retained vector");
                assert_eq!(fixture.primary.calls.load(Ordering::SeqCst), 0);
                assert_eq!(fixture.quality.calls.load(Ordering::SeqCst), 0);
            });
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn selected_source_survives_damaged_vectors_without_admitting_a_partial_search_snapshot() {
        use std::fs::{self, File, OpenOptions};
        use std::io::Write as _;
        use std::os::unix::fs::{OpenOptionsExt as _, PermissionsExt as _};

        use frankensearch_core::generation::GenerationRootSecurityProfileV1;
        use frankensearch_index::generation_root::authority_publisher::{
            AUTHORITY_PUBLISHER_LOCK_BYTES_V1, ExpectedAuthorityPairV1, PublicationOutcomeV1,
        };
        use frankensearch_index::generation_root::generation_reader::{
            SnapshotOpenOutcomeV1, SourceOpenOutcomeV1, activation_manifest_path_v1,
            component_object_path_v1,
        };
        use frankensearch_index::generation_root::{
            GENERATION_ROOT_AUTHORITY_FILE_BYTES, GenerationRootAnchorLayout,
            QualifiedGenerationRoot,
        };

        use crate::{GenerationActivationV1, GenerationPublisherV1};

        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let fixture = fixture(&cx, EmbedderTierTag::Fast, true).await;
            // Qualified roots require the ordinary persistent filesystem rather
            // than a possible tmpfs test directory.
            let directory = tempfile::Builder::new()
                .prefix(".frankensearch-source-recovery-")
                .permissions(fs::Permissions::from_mode(0o700))
                .tempdir_in(std::env::var_os("HOME").unwrap())
                .unwrap();
            for (name, size) in [
                ("LOCK", AUTHORITY_PUBLISHER_LOCK_BYTES_V1),
                ("AUTHORITY", GENERATION_ROOT_AUTHORITY_FILE_BYTES),
            ] {
                let mut file = OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .mode(0o600)
                    .open(directory.path().join(name))
                    .unwrap();
                file.write_all(&vec![0; usize::try_from(size).unwrap()])
                    .unwrap();
                file.sync_all().unwrap();
            }
            File::open(directory.path()).unwrap().sync_all().unwrap();
            File::open(directory.path().parent().unwrap())
                .unwrap()
                .sync_all()
                .unwrap();
            let root = QualifiedGenerationRoot::admit(
                directory.path(),
                GenerationRootAnchorLayout::new(AUTHORITY_PUBLISHER_LOCK_BYTES_V1).unwrap(),
            )
            .expect("qualified test root");
            for (role, receipt) in fixture.candidate.manifest().components().iter() {
                root.stage_immutable_file(
                    &component_object_path_v1(role, receipt.sha256).unwrap(),
                    &fixture.built.component_bytes(role).unwrap(),
                )
                .unwrap();
            }
            root.stage_immutable_file(
                &activation_manifest_path_v1(fixture.candidate.authority().object_id).unwrap(),
                fixture.candidate.manifest_bytes(),
            )
            .unwrap();
            let profile = GenerationRootSecurityProfileV1::CooperativeLocal;
            let root_id = [0xa1; 16];
            let mut publisher =
                GenerationPublisherV1::new(&root, root_id, [0xa2; 16], profile).unwrap();
            let attempt = publisher
                .prepare_attempt(
                    &fixture.candidate,
                    ExpectedAuthorityPairV1::default(),
                    [0xa3; 16],
                    [0xa4; 16],
                )
                .unwrap();
            let outcome = publisher
                .publish_prepared(&cx, &fixture.candidate, &attempt, None, BUDGET as u64)
                .unwrap();
            assert!(matches!(
                outcome.publication,
                PublicationOutcomeV1::Committed { .. }
            ));
            let Some(GenerationActivationV1::Installed(complete)) = outcome.activation else {
                panic!("fixture publication must admit a complete generation");
            };
            let original_pair = complete.authority_pair();
            drop(complete);
            let receipts = fixture.candidate.manifest().components();
            let vector_path = directory.path().join(component_object_name_v1(
                GenerationComponentRole::Vector,
                receipts.vector.sha256,
            ));
            fs::set_permissions(&vector_path, fs::Permissions::from_mode(0o600)).unwrap();
            fs::write(&vector_path, b"damaged retained vector").unwrap();
            fs::set_permissions(&vector_path, fs::Permissions::from_mode(0o400)).unwrap();
            assert!(matches!(
                root.open_expected_generation_snapshot_with_budget(
                    root_id,
                    profile,
                    None,
                    fixture.candidate.authority(),
                    BUDGET as u64,
                )
                .unwrap(),
                SnapshotOpenOutcomeV1::Refused(_)
            ));
            let SourceOpenOutcomeV1::Opened(opened) = root
                .open_expected_generation_source_for_recovery_with_budget(
                    root_id,
                    profile,
                    None,
                    fixture.candidate.authority(),
                    fixture.built.binding().generation(),
                    BUDGET as u64,
                )
                .unwrap()
            else {
                panic!("intact authenticated source must remain recoverable");
            };
            let source = NativeGenerationSource::admit(
                &cx,
                opened,
                fixture.built.binding(),
                fixture.built.quality_binding(),
                fixture.tier,
                BUDGET,
            )
            .unwrap();
            assert_eq!(source.authority(), fixture.candidate.authority());
            assert_eq!(source.retained_source().authority_pair(), original_pair);
            assert_eq!(source.topology(), NativeGenerationTopology::FullProgressive);
            assert_eq!(source.tier(), EmbedderTierTag::Fast);
            assert_eq!(
                source.binding().frozen_identity(),
                fixture.built.binding().frozen_identity()
            );
            assert_eq!(source.quality_binding().unwrap().dimension(), 3);
            assert_eq!(source.metadata().total_documents, 2);
            assert_eq!(
                source
                    .source_documents(&cx, BUDGET)
                    .unwrap()
                    .iter()
                    .find(|document| document.id == "alpha")
                    .unwrap()
                    .title
                    .as_deref(),
                Some("Retained title")
            );
            assert_eq!(fs::read(&vector_path).unwrap(), b"damaged retained vector");
            let metadata_path = directory.path().join(component_object_name_v1(
                GenerationComponentRole::Metadata,
                receipts.metadata.sha256,
            ));
            fs::set_permissions(&metadata_path, fs::Permissions::from_mode(0o600)).unwrap();
            fs::write(&metadata_path, b"damaged later metadata").unwrap();
            fs::set_permissions(&metadata_path, fs::Permissions::from_mode(0o400)).unwrap();
            assert!(!matches!(
                root.open_expected_generation_source_for_recovery_with_budget(
                    root_id,
                    profile,
                    None,
                    fixture.candidate.authority(),
                    fixture.built.binding().generation(),
                    BUDGET as u64,
                ),
                Ok(SourceOpenOutcomeV1::Opened(_))
            ));
            // Source recovery keeps the bytes it admitted, without reopening a
            // now-damaged pathname or manufacturing a current search reader.
            assert_eq!(source.source_documents(&cx, BUDGET).unwrap().len(), 2);
            assert_eq!(fixture.primary.calls.load(Ordering::SeqCst), 0);
            assert_eq!(fixture.quality.calls.load(Ordering::SeqCst), 0);
        });
    }
}
