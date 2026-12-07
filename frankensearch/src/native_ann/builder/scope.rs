//! Source-scoped retrieval over one complete, immutable native hybrid cohort.
//!
//! Restrict candidates before vector normalization, lexical RRF, winner
//! hydration and reranking. Filtering a displayed page instead would both leak
//! disallowed candidates to later stages and underfill selective queries.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use asupersync::runtime::blocking_pool::BlockingPoolHandle;
use frankensearch_core::generation::{
    AuthorityRefV1, EmbedderTierTag, GenerationComponentReceiptsV2,
};
use frankensearch_index::FsviV2IdentityBinding;

use super::NativeBuiltHybridIndex;
use super::sharded::NativeBuiltShardedHybridIndex;
use crate::native_ann::{
    NativeGenerationPreview, NativeGenerationSnapshot, NativeGenerationTopology,
    NativeProgressiveSearch, NativeSearchPhase, checkpoint, invalid,
};
use crate::{
    Cx, Embedder, IndexableDocument, LexicalCandidateBatch, LexicalHydrationContext, LexicalRead,
    Reranker, ScoreSource, ScoredResult, SearchFuture, SearchResult,
};

type ScopedText<'a> = dyn Fn(&str) -> Option<String> + Send + Sync + 'a;

/// Source scopes over complete partitioned vector and global lexical cohorts.
pub mod sharded;

/// A reusable query scope frozen from the source documents of one retained build.
///
/// The predicate runs once per source document during construction, not during
/// query widening or later phases. The scope borrows the exact built/reopened
/// cohort; it cannot be transferred to a newer live generation by document ID.
/// Hold a live snapshot and call `snapshot.index().scope(...)` to scope that pin.
/// Scope membership, source text and row coordinates remain on that snapshot.
///
/// Both vector tiers and lexical candidates are filtered BEFORE fusion. ANN
/// widening uses the existing physical-row policy; lexical widening uses the
/// same private, unrefreshable Quill reader up to the complete corpus bound.
/// Only the final lexical batch's pin reaches hydration. Small ANN beams remain
/// approximate; this does not certify recall or change whole-corpus BM25 stats.
/// Very selective lexical queries may examine the full matching corpus.
///
/// This is query scoping, not revocation of an already-issued capability: a
/// previously retained scope deliberately keeps its original membership. It
/// does not hide the underlying corpus from code that already owns the index.
/// Keep the existing immutable-file/retention contract while readers live.
pub struct NativeScopedHybridIndex<'a> {
    index: &'a NativeBuiltHybridIndex,
    lexical: ScopedLexical<'a>,
    text: Box<ScopedText<'a>>,
}

/// An owned source scope over one authority-admitted native generation.
///
/// The handle retains the admitted vector and lexical images, bounded source
/// documents for the initial selection, and its eligible IDs. Later publication,
/// activation, rollback or pathname changes cannot alter this scope. Narrowing
/// shares those original images and source documents and can only remove IDs.
///
/// Candidates are restricted before fusion and winner hydration. Very selective
/// lexical queries may examine the full matching corpus; native HNSW retrieval
/// retains its existing approximate recall and physical-row semantics. This is
/// query scoping, not revocation of a previously issued reader or scope.
pub struct NativeScopedGenerationSnapshot {
    query: NativeGenerationQueryScope,
    documents: Arc<BTreeMap<String, IndexableDocument>>,
}

/// Search membership frozen from the live document IDs of one admitted generation.
///
/// Building this scope reads only row identifiers. Stored fields remain on the
/// snapshot and can be fetched separately for the returned hits.
pub struct NativeGenerationQueryScope {
    snapshot: Arc<NativeGenerationSnapshot>,
    lexical: ScopedLexical<'static>,
}

/// A fixed source scope over one exact unpublished generation preview.
///
/// The predicate is frozen once over the candidate's bounded source inventory.
/// Its production lexical adapter and both semantic candidate pools enforce
/// membership before fusion and hydration. This is prospective query validation,
/// not a selected authority or permission to publish. Empty scopes cannot serve
/// as successful semantic validation and return a typed preview refusal.
pub struct NativeScopedGenerationPreview {
    preview: Arc<NativeGenerationPreview>,
    lexical: ScopedLexical<'static>,
}

/// Fully prepared source membership for one exact unpublished candidate.
///
/// Construction reads the candidate's actual admitted component images and
/// evaluates its predicate before publication. This opaque value retains the
/// complete bounded source inventory and membership, but cannot search until
/// [`Self::bind`] supplies that exact authority-admitted snapshot. Binding does
/// not export source, evaluate a predicate, or observe cancellation.
pub struct PreparedNativeGenerationScope {
    authority: AuthorityRefV1,
    components: GenerationComponentReceiptsV2,
    binding: FsviV2IdentityBinding,
    tier: EmbedderTierTag,
    membership: GenerationScopeMembership,
}

struct GenerationScopeMembership {
    documents: Arc<BTreeMap<String, IndexableDocument>>,
    allowed: Arc<BTreeSet<String>>,
}

fn prepare_generation_membership(
    cx: &Cx,
    source: Vec<IndexableDocument>,
    mut accept: impl FnMut(&IndexableDocument) -> SearchResult<bool>,
) -> SearchResult<GenerationScopeMembership> {
    let mut documents = BTreeMap::new();
    let mut allowed = BTreeSet::new();
    for document in source {
        checkpoint(cx, "native_ann.generation_scope.document")?;
        let accepted = accept(&document);
        checkpoint(cx, "native_ann.generation_scope.document_complete")?;
        if accepted? {
            allowed.insert(document.id.clone());
        }
        if documents.insert(document.id.clone(), document).is_some() {
            return Err(invalid(
                "scope.source",
                "duplicate-id",
                "the retained source inventory must contain unique document IDs",
            ));
        }
    }
    checkpoint(cx, "native_ann.generation_scope.complete")?;
    Ok(GenerationScopeMembership {
        documents: Arc::new(documents),
        allowed: Arc::new(allowed),
    })
}

impl PreparedNativeGenerationScope {
    pub(super) fn from_source(
        cx: &Cx,
        authority: AuthorityRefV1,
        components: GenerationComponentReceiptsV2,
        binding: FsviV2IdentityBinding,
        tier: EmbedderTierTag,
        source: Vec<IndexableDocument>,
        accept: impl FnMut(&IndexableDocument) -> SearchResult<bool>,
    ) -> SearchResult<Self> {
        Ok(Self {
            authority,
            components,
            binding,
            tier,
            membership: prepare_generation_membership(cx, source, accept)?,
        })
    }

    /// Bind the precomputed scope to the exact admitted publication result.
    ///
    /// The complete authority reference, component receipts, artifact generation,
    /// tier and frozen embedding/storage identity must agree. Equality of document
    /// IDs or generation sequence alone never authorizes reuse. Every source and
    /// predicate operation is already complete; this step only checks retained
    /// identities and moves the prepared maps into a searchable scope.
    ///
    /// There is deliberately no cancellation checkpoint: a caller may bind a
    /// known committed publication even if cancellation arrived after commit.
    /// A mismatch after publication must be reported as committed but not
    /// activated, preserving the durable receipt and previous serving selection.
    ///
    /// # Errors
    /// Refuses a snapshot that does not select this exact prepared candidate.
    pub fn bind(
        self,
        snapshot: Arc<NativeGenerationSnapshot>,
    ) -> SearchResult<NativeScopedGenerationSnapshot> {
        let manifest = snapshot.retained_snapshot().manifest();
        let tier_name = match self.tier {
            EmbedderTierTag::Fast => "fast",
            EmbedderTierTag::Quality => "quality",
        };
        if snapshot.authority() != self.authority
            || manifest.generation() != self.binding.generation()
            || manifest.components() != self.components
            || snapshot.tier() != self.tier
            || snapshot.metadata().embedders.get(tier_name) != Some(self.binding.frozen_identity())
        {
            return Err(invalid(
                "scope.prepared",
                "candidate-mismatch",
                "prepared source membership belongs to a different authority candidate",
            ));
        }
        Ok(NativeScopedGenerationSnapshot::from_membership(
            snapshot,
            self.membership,
        ))
    }
}

impl NativeGenerationSnapshot {
    /// Select live document IDs before lexical ranking, vector retrieval and fusion.
    /// The predicate runs once per live row. Only matching IDs are retained.
    /// This also supports schemas without the canonical stored source fields.
    ///
    /// # Errors
    /// Propagates cancellation, invalid rows or inconsistent live counts.
    pub fn scope_by_doc_id(
        self: &Arc<Self>,
        cx: &Cx,
        mut accept: impl FnMut(&str) -> bool,
    ) -> SearchResult<NativeGenerationQueryScope> {
        let mut allowed = BTreeSet::new();
        self.scope_readers().visit_live_ids(cx, |id| {
            if accept(id) {
                allowed.insert(id.to_owned());
            }
            Ok(())
        })?;
        Ok(NativeGenerationQueryScope::new(
            Arc::clone(self),
            Arc::new(allowed),
        ))
    }

    /// Freeze a source predicate over this exact retained authority generation.
    ///
    /// The complete source export must fit `max_source_bytes` before the first
    /// predicate is invoked. The budget covers raw stored source fields, with
    /// the same semantics as [`Self::source_documents`], not total process RSS.
    /// No provider runs and no pathname is reopened. The predicate is evaluated
    /// once per source document and is not retained; it need not be Send.
    ///
    /// # Errors
    /// Rejects an unsupported source schema, budget exhaustion, invalid source
    /// data, predicate errors and cancellation without returning a partial scope.
    /// Predicate panics are not intercepted.
    pub fn scope(
        self: &Arc<Self>,
        cx: &Cx,
        max_source_bytes: usize,
        accept: impl FnMut(&IndexableDocument) -> SearchResult<bool>,
    ) -> SearchResult<NativeScopedGenerationSnapshot> {
        self.scope_with_ids(cx, None, max_source_bytes, accept)
    }

    /// Freeze a predicate over the live members of an optional exact ID set.
    /// With IDs supplied, only those documents' stored fields consume the
    /// source budget. The full retained corpus still determines lexical ranks.
    /// A missing or deleted ID is ineligible. An empty set selects no rows.
    ///
    /// # Errors
    /// Propagates source, budget, cancellation and predicate errors before
    /// returning a scope. No predicate runs until all selected fields fit.
    pub fn scope_with_ids(
        self: &Arc<Self>,
        cx: &Cx,
        ids: Option<&BTreeSet<String>>,
        max_source_bytes: usize,
        accept: impl FnMut(&IndexableDocument) -> SearchResult<bool>,
    ) -> SearchResult<NativeScopedGenerationSnapshot> {
        self.scope_with_id_selection(cx, ids, None, max_source_bytes, accept)
    }

    /// Restrict source reads to live IDs matching an optional literal prefix
    /// and exact set before evaluating the predicate. With a prefix alone,
    /// only the vector row IDs are scanned across the complete generation.
    /// The byte budget covers only matching stored source fields. Lexical
    /// scoring retains its original corpus statistics.
    ///
    /// # Errors
    /// Refuses invalid source, budget exhaustion, cancellation and predicate
    /// failures. All matching source fields must fit before any predicate runs.
    pub fn scope_with_id_selection(
        self: &Arc<Self>,
        cx: &Cx,
        ids: Option<&BTreeSet<String>>,
        id_prefix: Option<&str>,
        max_source_bytes: usize,
        accept: impl FnMut(&IndexableDocument) -> SearchResult<bool>,
    ) -> SearchResult<NativeScopedGenerationSnapshot> {
        checkpoint(cx, "native_ann.generation_scope.start")?;
        let source = self
            .scope_readers()
            .scope_documents(cx, ids, id_prefix, max_source_bytes)?;
        let membership = prepare_generation_membership(cx, source, accept)?;
        Ok(NativeScopedGenerationSnapshot::from_membership(
            Arc::clone(self),
            membership,
        ))
    }
}

impl NativeGenerationPreview {
    /// Freeze a fixed source predicate over this exact unpublished candidate.
    ///
    /// The complete retained source must fit `max_source_bytes` before invoking
    /// any predicate. Membership never changes during query widening or model
    /// execution, and neither construction nor querying can publish a head.
    ///
    /// # Errors
    /// Refuses invalid or oversized source, predicate failure and cancellation
    /// without returning a partial scope. Predicate panics are not intercepted.
    pub fn scope(
        self: &Arc<Self>,
        cx: &Cx,
        max_source_bytes: usize,
        accept: impl FnMut(&IndexableDocument) -> SearchResult<bool>,
    ) -> SearchResult<NativeScopedGenerationPreview> {
        self.scope_with_ids(cx, None, max_source_bytes, accept)
    }

    /// Preview a predicate using the same exact ID selection and source budget
    /// as [`NativeGenerationSnapshot::scope_with_ids`].
    ///
    /// # Errors
    /// Refuses invalid source, budget exhaustion, cancellation and predicate errors.
    pub fn scope_with_ids(
        self: &Arc<Self>,
        cx: &Cx,
        ids: Option<&BTreeSet<String>>,
        max_source_bytes: usize,
        accept: impl FnMut(&IndexableDocument) -> SearchResult<bool>,
    ) -> SearchResult<NativeScopedGenerationPreview> {
        self.scope_with_id_selection(cx, ids, None, max_source_bytes, accept)
    }

    /// Preview the same literal prefix, exact ID intersection and source
    /// budget as [`NativeGenerationSnapshot::scope_with_id_selection`].
    ///
    /// # Errors
    /// Refuses invalid source, budget exhaustion, cancellation and predicate
    /// failures. All matching source fields must fit before any predicate runs.
    pub fn scope_with_id_selection(
        self: &Arc<Self>,
        cx: &Cx,
        ids: Option<&BTreeSet<String>>,
        id_prefix: Option<&str>,
        max_source_bytes: usize,
        accept: impl FnMut(&IndexableDocument) -> SearchResult<bool>,
    ) -> SearchResult<NativeScopedGenerationPreview> {
        checkpoint(cx, "native_ann.generation_preview_scope.start")?;
        let source = self
            .scope_readers()
            .scope_documents(cx, ids, id_prefix, max_source_bytes)?;
        let membership = prepare_generation_membership(cx, source, accept)?;
        Ok(NativeScopedGenerationPreview {
            preview: Arc::clone(self),
            lexical: ScopedLexical {
                index: ScopeSource::Preview {
                    preview: Arc::clone(self),
                    documents: membership.documents,
                },
                allowed: membership.allowed,
            },
        })
    }
}

impl NativeScopedGenerationPreview {
    /// Lazily preview one selected tier inside this candidate's fixed scope.
    ///
    /// Only that owner and producer participate. The returned query can attach
    /// bounded retained-source reranking without reevaluating the predicate or
    /// reading a mutable source path. A supplied pool owns vector traversal.
    ///
    /// # Errors
    /// Refuses an absent tier, no-op preview, producer disagreement, invalid
    /// budget or cancellation. Every configured stage must be consumed to
    /// establish successful preview execution.
    pub fn search_tier_progressive<'a>(
        &'a self,
        cx: &'a Cx,
        tier: EmbedderTierTag,
        embedder: &'a dyn Embedder,
        text: &'a str,
        k: usize,
        pool: Option<BlockingPoolHandle>,
    ) -> SearchResult<NativeProgressiveSearch<'a>> {
        checkpoint(cx, "native_ann.generation_preview_scope.tier_query")?;
        crate::native_ann::generation::require_query_tier(self.preview.topology(), tier)?;
        self.preview.scoped_progressive(
            cx,
            embedder,
            None,
            tier == EmbedderTierTag::Quality,
            &self.lexical,
            text,
            k,
            Arc::clone(&self.lexical.allowed),
            pool,
        )
    }

    /// Prospective candidate identity; no claim of current publication.
    #[must_use]
    pub fn candidate_authority(&self) -> AuthorityRefV1 {
        self.preview.candidate_authority()
    }

    /// Number of eligible source documents, not query matches.
    #[must_use]
    pub fn len(&self) -> usize {
        self.lexical.allowed.len()
    }

    /// Whether semantic validation would be a no-op for this fixed filter.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.lexical.allowed.is_empty()
    }

    /// Resolve an eligible source document from the original candidate image.
    #[must_use]
    pub fn document(&self, id: &str) -> Option<&IndexableDocument> {
        if self.lexical.allowed.contains(id) {
            self.lexical.index.cached_document(id)
        } else {
            None
        }
    }

    /// Execute the primary provider within this exact candidate's fixed scope.
    /// Quality-only candidates preserve quality score provenance.
    ///
    /// # Errors
    /// Refuses a no-op preview, producer/embedding disagreement, retrieval or
    /// hydration failure, or cancellation. No fallback or publication occurs.
    pub async fn search_text(
        &self,
        cx: &Cx,
        embedder: &dyn Embedder,
        text: &str,
        k: usize,
    ) -> SearchResult<Vec<ScoredResult>> {
        let mut results = collect(self.preview.scoped_progressive(
            cx,
            embedder,
            None,
            false,
            &self.lexical,
            text,
            k,
            Arc::clone(&self.lexical.allowed),
            None,
        )?)
        .await?;
        if self.preview.topology() == NativeGenerationTopology::QualityOnly {
            quality_provenance(cx, &mut results)?;
        }
        Ok(results)
    }

    /// Preview the fixed scope with vector traversal on the caller's pool.
    /// Frozen membership and the admitted owner travel together to the worker;
    /// source predicates are never evaluated during traversal.
    ///
    /// # Errors
    /// Has the refusals of [`Self::search_text`], plus pool failures without
    /// inline fallback. No candidate is published by this operation.
    pub async fn search_text_with_pool(
        &self,
        cx: &Cx,
        embedder: &dyn Embedder,
        text: &str,
        k: usize,
        pool: BlockingPoolHandle,
    ) -> SearchResult<Vec<ScoredResult>> {
        let mut results = collect(self.preview.scoped_progressive(
            cx,
            embedder,
            None,
            false,
            &self.lexical,
            text,
            k,
            Arc::clone(&self.lexical.allowed),
            Some(pool),
        )?)
        .await?;
        if self.preview.topology() == NativeGenerationTopology::QualityOnly {
            quality_provenance(cx, &mut results)?;
        }
        Ok(results)
    }

    /// Execute quality directly without requiring or invoking the fast model.
    /// Membership is applied before retrieval, fusion and winner hydration.
    ///
    /// # Errors
    /// Refuses no-op previews, missing quality, provider/embedding mismatch,
    /// retrieval/hydration failure and cancellation.
    pub async fn search_quality_text(
        &self,
        cx: &Cx,
        embedder: &dyn Embedder,
        text: &str,
        k: usize,
    ) -> SearchResult<Vec<ScoredResult>> {
        let mut results = collect(self.preview.scoped_progressive(
            cx,
            embedder,
            None,
            true,
            &self.lexical,
            text,
            k,
            Arc::clone(&self.lexical.allowed),
            None,
        )?)
        .await?;
        quality_provenance(cx, &mut results)?;
        Ok(results)
    }

    /// Preview quality directly within this fixed scope on the caller's pool.
    /// No fast inference runs, and quality scores keep their original owner.
    ///
    /// # Errors
    /// Has the refusals of [`Self::search_quality_text`], plus pool failures.
    pub async fn search_quality_text_with_pool(
        &self,
        cx: &Cx,
        embedder: &dyn Embedder,
        text: &str,
        k: usize,
        pool: BlockingPoolHandle,
    ) -> SearchResult<Vec<ScoredResult>> {
        let mut results = collect(self.preview.scoped_progressive(
            cx,
            embedder,
            None,
            true,
            &self.lexical,
            text,
            k,
            Arc::clone(&self.lexical.allowed),
            Some(pool),
        )?)
        .await?;
        quality_provenance(cx, &mut results)?;
        Ok(results)
    }

    /// Execute both selected producers and collect successful refinement.
    /// A failed quality phase returns an error rather than an Initial-only page.
    ///
    /// # Errors
    /// Refuses no-op previews, absent tiers, provider/embedding disagreement,
    /// phase/hydration failures and cancellation.
    pub async fn search_refined_text(
        &self,
        cx: &Cx,
        fast: &dyn Embedder,
        quality: &dyn Embedder,
        text: &str,
        k: usize,
    ) -> SearchResult<Vec<ScoredResult>> {
        collect(self.search_progressive_with_quality(cx, fast, quality, text, k)?).await
    }

    /// Preview both scoped tiers with vector traversals on the caller's pool.
    /// An Initial-only page is never returned as successful refinement.
    ///
    /// # Errors
    /// Has the refusals of [`Self::search_refined_text`], plus pool failures.
    pub async fn search_refined_text_with_pool(
        &self,
        cx: &Cx,
        fast: &dyn Embedder,
        quality: &dyn Embedder,
        text: &str,
        k: usize,
        pool: BlockingPoolHandle,
    ) -> SearchResult<Vec<ScoredResult>> {
        collect(self.search_progressive_with_quality_and_pool(cx, fast, quality, text, k, pool)?)
            .await
    }

    /// Lazily preview Initial and Refined using the same frozen membership.
    /// Complete validation requires successful consumption of refinement.
    ///
    /// # Errors
    /// Refuses no-op previews, absent tiers, provider mismatch and cancellation.
    pub fn search_progressive_with_quality<'a>(
        &'a self,
        cx: &'a Cx,
        fast: &'a dyn Embedder,
        quality: &'a dyn Embedder,
        text: &'a str,
        k: usize,
    ) -> SearchResult<NativeProgressiveSearch<'a>> {
        self.preview.scoped_progressive(
            cx,
            fast,
            Some(quality),
            false,
            &self.lexical,
            text,
            k,
            Arc::clone(&self.lexical.allowed),
            None,
        )
    }

    /// Lazily preview both scoped tiers with vector traversal on the caller's
    /// pool, retaining tuning and bounded candidate-source reranking.
    ///
    /// # Errors
    /// Has the admission refusals of [`Self::search_progressive_with_quality`].
    /// Phase execution additionally propagates pool failures and cancellation.
    pub fn search_progressive_with_quality_and_pool<'a>(
        &'a self,
        cx: &'a Cx,
        fast: &'a dyn Embedder,
        quality: &'a dyn Embedder,
        text: &'a str,
        k: usize,
        pool: BlockingPoolHandle,
    ) -> SearchResult<NativeProgressiveSearch<'a>> {
        self.preview.scoped_progressive(
            cx,
            fast,
            Some(quality),
            false,
            &self.lexical,
            text,
            k,
            Arc::clone(&self.lexical.allowed),
            Some(pool),
        )
    }

    /// Explicitly preview partial-quality refinement inside this frozen scope.
    /// Membership applies to both semantic owners and the retained lexical view.
    ///
    /// # Errors
    /// Refuses a non-partial topology, no-op preview, changed producer, invalid
    /// query policy or cancellation. Full-progressive preview remains strict.
    pub fn search_progressive_with_partial_quality<'a>(
        &'a self,
        cx: &'a Cx,
        fast: &'a dyn Embedder,
        quality: &'a dyn Embedder,
        text: &'a str,
        k: usize,
    ) -> SearchResult<NativeProgressiveSearch<'a>> {
        self.preview.scoped_partial_quality_progressive(
            cx,
            fast,
            quality,
            &self.lexical,
            text,
            k,
            Arc::clone(&self.lexical.allowed),
            None,
        )
    }

    /// Preview scoped partial refinement with traversal on the caller's pool.
    ///
    /// # Errors
    /// Has the refusals of [`Self::search_progressive_with_partial_quality`],
    /// plus pool errors without inline fallback.
    pub fn search_progressive_with_partial_quality_and_pool<'a>(
        &'a self,
        cx: &'a Cx,
        fast: &'a dyn Embedder,
        quality: &'a dyn Embedder,
        text: &'a str,
        k: usize,
        pool: BlockingPoolHandle,
    ) -> SearchResult<NativeProgressiveSearch<'a>> {
        self.preview.scoped_partial_quality_progressive(
            cx,
            fast,
            quality,
            &self.lexical,
            text,
            k,
            Arc::clone(&self.lexical.allowed),
            Some(pool),
        )
    }
}

pub(in crate::native_ann) fn quality_provenance(
    cx: &Cx,
    results: &mut [ScoredResult],
) -> SearchResult<()> {
    for result in results {
        checkpoint(cx, "native_ann.generation_scope.quality_result")?;
        if let Some(score) = result.fast_score.take() {
            result.quality_score = Some(score);
        }
        if result.source == ScoreSource::SemanticFast {
            result.source = ScoreSource::SemanticQuality;
        }
    }
    Ok(())
}

impl NativeGenerationQueryScope {
    /// Lazily query exactly one tier inside this retained generation's scope.
    ///
    /// Membership is frozen before retrieval, fusion, hydration and optional
    /// retained-source reranking. No other producer is needed or invoked;
    /// quality results keep quality provenance throughout every phase. A
    /// supplied caller pool owns vector traversal without inline fallback.
    ///
    /// # Errors
    /// Refuses an absent tier, producer mismatch, invalid budgets or
    /// cancellation, including zero-limit and empty-scope requests. Polling a
    /// phase additionally propagates retrieval, hydration and rerank failures.
    pub fn search_tier_progressive<'a>(
        &'a self,
        cx: &'a Cx,
        tier: EmbedderTierTag,
        embedder: &'a dyn Embedder,
        text: &'a str,
        k: usize,
        pool: Option<BlockingPoolHandle>,
    ) -> SearchResult<NativeProgressiveSearch<'a>> {
        checkpoint(cx, "native_ann.generation_scope.tier_query")?;
        crate::native_ann::generation::require_query_tier(self.snapshot.topology(), tier)?;
        let allowed = Arc::clone(&self.lexical.allowed);
        match pool {
            Some(pool) => self.snapshot.scoped_progressive_on_pool(
                cx,
                embedder,
                None,
                tier == EmbedderTierTag::Quality,
                &self.lexical,
                text,
                k,
                allowed,
                pool,
            ),
            None if tier == EmbedderTierTag::Quality => self.snapshot.scoped_quality_progressive(
                cx,
                embedder,
                &self.lexical,
                text,
                k,
                allowed,
            ),
            None => self
                .snapshot
                .scoped_progressive(cx, embedder, &self.lexical, text, k, allowed),
        }
    }

    fn new(snapshot: Arc<NativeGenerationSnapshot>, allowed: Arc<BTreeSet<String>>) -> Self {
        Self {
            lexical: ScopedLexical {
                index: ScopeSource::Authority(Arc::clone(&snapshot)),
                allowed,
            },
            snapshot,
        }
    }

    /// Start a scoped fast search and bind its retained quality owner after Initial.
    /// Both phases use the same ID membership and lexical candidate window.
    ///
    /// # Errors
    /// Refuses single-tier generations, mismatched producers and cancellation.
    pub fn search_progressive_with_deferred_quality<'a>(
        &'a self,
        cx: &'a Cx,
        fast: &'a dyn Embedder,
        text: &'a str,
        k: usize,
        pool: Option<BlockingPoolHandle>,
    ) -> SearchResult<NativeProgressiveSearch<'a>> {
        let quality = self.snapshot.deferred_quality_owner()?;
        Ok(self
            .search_tier_progressive(cx, EmbedderTierTag::Fast, fast, text, k, pool)?
            .with_deferred_quality(quality))
    }

    /// Number of source documents eligible in this scope, not query matches.
    #[must_use]
    pub fn len(&self) -> usize {
        self.lexical.allowed.len()
    }

    /// Whether no source document is eligible.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.lexical.allowed.is_empty()
    }

    /// Retrieve keyword candidates within this scope for retained-source reranking.
    /// Membership is enforced before the window limit.
    ///
    /// # Errors
    /// Has the retrieval and cancellation errors of [`Self::search_lexical_text`].
    pub async fn lexical_rerank_window<'a>(
        &'a self,
        cx: &Cx,
        text: &str,
        k: usize,
    ) -> SearchResult<crate::native_ann::NativeLexicalRerankWindow<'a>> {
        self.snapshot
            .scoped_lexical_rerank_window(cx, &self.lexical, text, k.min(self.len()))
            .await
    }

    /// Search this frozen source scope using only retained lexical scores.
    ///
    /// Membership is applied before the result limit, including when excluded
    /// documents occupy the entire initial candidate window. The immutable
    /// Quill reader may widen through the complete cohort to fill a selective
    /// scope; only the final window's snapshot is used for winner hydration.
    /// No model, vector scoring, source export or predicate evaluation runs.
    /// Returned results retain raw BM25 scores and have no vector addresses or
    /// semantic scores. Empty scopes and zero limits still check cancellation.
    ///
    /// # Errors
    /// Propagates lexical query, hydration and cancellation failures, or an
    /// inconsistent result outside the retained live cohort or frozen scope.
    pub async fn search_lexical_text(
        &self,
        cx: &Cx,
        text: &str,
        k: usize,
    ) -> SearchResult<Vec<ScoredResult>> {
        self.snapshot
            .scoped_lexical_text(cx, &self.lexical, text, k.min(self.len()))
            .await
    }
}

impl NativeScopedGenerationSnapshot {
    /// Borrow the frozen ID membership for retrieval, including deferred quality.
    /// The source-backed scope continues to own its stored documents.
    #[must_use]
    pub const fn query_scope(&self) -> &NativeGenerationQueryScope {
        &self.query
    }

    /// Search one tier inside the frozen source membership.
    ///
    /// # Errors
    /// Propagates the identity, topology, budget and cancellation errors of
    /// [`NativeGenerationQueryScope::search_tier_progressive`].
    pub fn search_tier_progressive<'a>(
        &'a self,
        cx: &'a Cx,
        tier: EmbedderTierTag,
        embedder: &'a dyn Embedder,
        text: &'a str,
        k: usize,
        pool: Option<BlockingPoolHandle>,
    ) -> SearchResult<NativeProgressiveSearch<'a>> {
        self.query
            .search_tier_progressive(cx, tier, embedder, text, k, pool)
    }

    fn from_membership(
        snapshot: Arc<NativeGenerationSnapshot>,
        membership: GenerationScopeMembership,
    ) -> Self {
        Self {
            query: NativeGenerationQueryScope::new(snapshot, membership.allowed),
            documents: membership.documents,
        }
    }

    /// Number of source documents eligible in this scope, not query matches.
    #[must_use]
    pub fn len(&self) -> usize {
        self.query.len()
    }

    /// Whether no source document is eligible.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.query.is_empty()
    }

    /// Resolve an eligible document from this scope's original source inventory.
    #[must_use]
    pub fn document(&self, id: &str) -> Option<&IndexableDocument> {
        if self.query.lexical.allowed.contains(id) {
            self.documents.get(id)
        } else {
            None
        }
    }

    /// Intersect this scope with another fallible source predicate.
    ///
    /// Only currently eligible documents are visited. The complete original
    /// source inventory and immutable reader are shared without another export,
    /// budget charge, pathname lookup or provider call. An empty scope never
    /// invokes the predicate, and the original scope remains usable on failure.
    ///
    /// # Errors
    /// Propagates predicate errors and cancellation without returning a partial
    /// scope. Predicate panics are not intercepted.
    pub fn narrow(
        &self,
        cx: &Cx,
        mut accept: impl FnMut(&IndexableDocument) -> SearchResult<bool>,
    ) -> SearchResult<Self> {
        checkpoint(cx, "native_ann.generation_scope.narrow")?;
        let mut allowed = BTreeSet::new();
        for id in self.query.lexical.allowed.iter() {
            checkpoint(cx, "native_ann.generation_scope.narrow_document")?;
            let document = self.documents.get(id).ok_or_else(|| {
                invalid(
                    "scope.source",
                    "missing-document",
                    "scope membership must belong to its retained source inventory",
                )
            })?;
            let accepted = accept(document);
            checkpoint(cx, "native_ann.generation_scope.narrow_document_complete")?;
            if accepted? {
                allowed.insert(id.clone());
            }
        }
        checkpoint(cx, "native_ann.generation_scope.narrow_complete")?;
        Ok(Self {
            query: NativeGenerationQueryScope::new(
                Arc::clone(&self.query.snapshot),
                Arc::new(allowed),
            ),
            documents: Arc::clone(&self.documents),
        })
    }

    /// Search the selected vector tier and lexical reader within this scope.
    ///
    /// The actual producer is admitted even for empty scopes and zero-result
    /// requests; those requests skip inference. Quality generations retain
    /// quality score provenance without requiring or executing a fast model.
    /// No predicate is invoked during retrieval or hydration.
    ///
    /// # Errors
    /// Propagates producer admission, retrieval, hydration and cancellation
    /// errors. A failed semantic arm never becomes lexical-only success.
    pub async fn search_text(
        &self,
        cx: &Cx,
        embedder: &dyn Embedder,
        text: &str,
        k: usize,
    ) -> SearchResult<Vec<ScoredResult>> {
        let mut results = collect(self.query.snapshot.scoped_progressive(
            cx,
            embedder,
            &self.query.lexical,
            text,
            k.min(self.len()),
            Arc::clone(&self.query.lexical.allowed),
        )?)
        .await?;
        if self.query.snapshot.tier() == EmbedderTierTag::Quality {
            for result in &mut results {
                checkpoint(cx, "native_ann.generation_scope.quality_result")?;
                if let Some(score) = result.fast_score.take() {
                    result.quality_score = Some(score);
                }
                if result.source == ScoreSource::SemanticFast {
                    result.source = ScoreSource::SemanticQuality;
                }
            }
        }
        Ok(results)
    }

    /// Search this retained scope with vector traversal on the caller's pool.
    /// The immutable vector owner and frozen membership remain bound to the
    /// same admitted generation throughout execution and hydration.
    ///
    /// # Errors
    /// Has the refusals of [`Self::search_text`], plus pool failures without
    /// inline fallback. Empty requests still admit the producer normally.
    pub async fn search_text_with_pool(
        &self,
        cx: &Cx,
        embedder: &dyn Embedder,
        text: &str,
        k: usize,
        pool: BlockingPoolHandle,
    ) -> SearchResult<Vec<ScoredResult>> {
        let mut results = collect(self.query.snapshot.scoped_progressive_on_pool(
            cx,
            embedder,
            None,
            false,
            &self.query.lexical,
            text,
            k,
            Arc::clone(&self.query.lexical.allowed),
            pool,
        )?)
        .await?;
        if self.query.snapshot.tier() == EmbedderTierTag::Quality {
            quality_provenance(cx, &mut results)?;
        }
        Ok(results)
    }

    /// Search only the admitted quality owner and lexical reader in this scope.
    ///
    /// Both quality-only and complete progressive generations are supported.
    /// The fast provider is never required or invoked. Scope membership applies
    /// before vector selection, lexical fusion and winner hydration; returned
    /// physical indices belong to the quality owner.
    ///
    /// # Errors
    /// Refuses absent quality, producer disagreement, retrieval or hydration
    /// failure and cancellation, including ordinary admission for empty scopes.
    pub async fn search_quality_text(
        &self,
        cx: &Cx,
        embedder: &dyn Embedder,
        text: &str,
        k: usize,
    ) -> SearchResult<Vec<ScoredResult>> {
        let mut results = collect(self.query.snapshot.scoped_quality_progressive(
            cx,
            embedder,
            &self.query.lexical,
            text,
            k,
            Arc::clone(&self.query.lexical.allowed),
        )?)
        .await?;
        for result in &mut results {
            checkpoint(cx, "native_ann.generation_scope.quality_result")?;
            if let Some(score) = result.fast_score.take() {
                result.quality_score = Some(score);
            }
            if result.source == ScoreSource::SemanticFast {
                result.source = ScoreSource::SemanticQuality;
            }
        }
        Ok(results)
    }

    /// Query only the scoped quality owner on the caller's pool. Frozen
    /// membership applies before selection, fusion and hydration.
    ///
    /// # Errors
    /// Has the refusals of [`Self::search_quality_text`], plus pool failures.
    /// Fast inference is never required or used as a fallback.
    pub async fn search_quality_text_with_pool(
        &self,
        cx: &Cx,
        embedder: &dyn Embedder,
        text: &str,
        k: usize,
        pool: BlockingPoolHandle,
    ) -> SearchResult<Vec<ScoredResult>> {
        let mut results = collect(self.query.snapshot.scoped_progressive_on_pool(
            cx,
            embedder,
            None,
            true,
            &self.query.lexical,
            text,
            k,
            Arc::clone(&self.query.lexical.allowed),
            pool,
        )?)
        .await?;
        quality_provenance(cx, &mut results)?;
        Ok(results)
    }

    /// Retrieve both independently admitted vector tiers within this scope.
    ///
    /// Quality searches its complete eligible owner and may promote a document
    /// outside the initial fast window. Both vector pools and the lexical pool
    /// use this same frozen membership before fusion or winner hydration. A
    /// required quality failure is returned instead of an Initial-only page.
    ///
    /// # Errors
    /// Refuses missing tiers, either changed producer, inference or retrieval
    /// failure, invalid hydration and cancellation.
    pub async fn search_refined_text(
        &self,
        cx: &Cx,
        fast: &dyn Embedder,
        quality: &dyn Embedder,
        text: &str,
        k: usize,
    ) -> SearchResult<Vec<ScoredResult>> {
        collect(self.search_progressive_with_quality(cx, fast, quality, text, k)?).await
    }

    /// Retrieve both scoped tiers with vector traversals on the caller's pool.
    /// Both independent arms must succeed before the refined page is delivered.
    ///
    /// # Errors
    /// Has the refusals of [`Self::search_refined_text`], plus pool failures.
    pub async fn search_refined_text_with_pool(
        &self,
        cx: &Cx,
        fast: &dyn Embedder,
        quality: &dyn Embedder,
        text: &str,
        k: usize,
        pool: BlockingPoolHandle,
    ) -> SearchResult<Vec<ScoredResult>> {
        collect(self.search_progressive_with_quality_and_pool(cx, fast, quality, text, k, pool)?)
            .await
    }

    /// Lazily emit scoped Initial and Refined phases from the same retained cohort.
    ///
    /// Both producers are admitted before inference, even for an empty scope or
    /// zero-result request. Quality inference begins only when refinement is
    /// requested. Dropping the stream leaves the scope and its source pin intact.
    ///
    /// # Errors
    /// Refuses absent tiers, producer disagreement, invalid budgets or cancellation.
    pub fn search_progressive_with_quality<'a>(
        &'a self,
        cx: &'a Cx,
        fast: &'a dyn Embedder,
        quality: &'a dyn Embedder,
        text: &'a str,
        k: usize,
    ) -> SearchResult<NativeProgressiveSearch<'a>> {
        self.query.snapshot.scoped_progressive_with_quality(
            cx,
            fast,
            quality,
            &self.query.lexical,
            text,
            k,
            Arc::clone(&self.query.lexical.allowed),
        )
    }

    /// Lazily emit both scoped phases with vector traversal on the caller's
    /// pool. Quality remains deferred until refinement is requested, and the
    /// query retains ordinary tuning and candidate-source reranking.
    ///
    /// # Errors
    /// Has the admission refusals of [`Self::search_progressive_with_quality`].
    /// Phase execution additionally propagates pool failures and cancellation.
    pub fn search_progressive_with_quality_and_pool<'a>(
        &'a self,
        cx: &'a Cx,
        fast: &'a dyn Embedder,
        quality: &'a dyn Embedder,
        text: &'a str,
        k: usize,
        pool: BlockingPoolHandle,
    ) -> SearchResult<NativeProgressiveSearch<'a>> {
        self.query.snapshot.scoped_progressive_on_pool(
            cx,
            fast,
            Some(quality),
            false,
            &self.query.lexical,
            text,
            k,
            Arc::clone(&self.query.lexical.allowed),
            pool,
        )
    }

    /// Explicitly refine this scope using the admitted quality subset.
    ///
    /// The complete fast/lexical scope remains eligible even where quality has
    /// no row. Quality retrieval independently adds eligible covered documents.
    /// The same source membership applies before retrieval limits and fusion.
    ///
    /// # Errors
    /// Refuses non-partial topology, changed producer, invalid query policy or
    /// cancellation. Construction starts no inference, including quality work.
    pub fn search_progressive_with_partial_quality<'a>(
        &'a self,
        cx: &'a Cx,
        fast: &'a dyn Embedder,
        quality: &'a dyn Embedder,
        text: &'a str,
        k: usize,
    ) -> SearchResult<NativeProgressiveSearch<'a>> {
        self.query.snapshot.scoped_partial_quality_progressive(
            cx,
            fast,
            quality,
            &self.query.lexical,
            text,
            k,
            Arc::clone(&self.query.lexical.allowed),
            None,
        )
    }

    /// Query scoped partial refinement with traversal on the caller's pool.
    ///
    /// # Errors
    /// Has the refusals of [`Self::search_progressive_with_partial_quality`],
    /// plus pool errors. Both owner and scope remain pinned through delivery.
    pub fn search_progressive_with_partial_quality_and_pool<'a>(
        &'a self,
        cx: &'a Cx,
        fast: &'a dyn Embedder,
        quality: &'a dyn Embedder,
        text: &'a str,
        k: usize,
        pool: BlockingPoolHandle,
    ) -> SearchResult<NativeProgressiveSearch<'a>> {
        self.query.snapshot.scoped_partial_quality_progressive(
            cx,
            fast,
            quality,
            &self.query.lexical,
            text,
            k,
            Arc::clone(&self.query.lexical.allowed),
            Some(pool),
        )
    }

    /// Search the frozen source membership using retained lexical scores.
    ///
    /// # Errors
    /// Propagates retrieval, hydration and cancellation errors from
    /// [`NativeGenerationQueryScope::search_lexical_text`].
    pub async fn search_lexical_text(
        &self,
        cx: &Cx,
        text: &str,
        k: usize,
    ) -> SearchResult<Vec<ScoredResult>> {
        self.query.search_lexical_text(cx, text, k).await
    }
}

impl NativeBuiltHybridIndex {
    /// Freeze scope membership from retained IDs, content, titles and metadata.
    ///
    /// A fallible predicate allows a policy/source lookup failure to abort scope
    /// construction rather than accidentally become an unrestricted query. The
    /// predicate is not retained and need not be Send. No provider runs or files
    /// are reopened. Reuse the returned scope for multiple queries on this cohort.
    ///
    /// # Errors
    /// Propagates predicate errors and cancellation, without returning a partial
    /// scope. Predicate panics are not intercepted.
    pub fn scope(
        &self,
        cx: &Cx,
        mut accept: impl FnMut(&IndexableDocument) -> SearchResult<bool>,
    ) -> SearchResult<NativeScopedHybridIndex<'_>> {
        checkpoint(cx, "native_ann.scope.start")?;
        let mut allowed = BTreeSet::new();
        for document in self.vectors().documents() {
            checkpoint(cx, "native_ann.scope.document")?;
            let accepted = accept(document);
            checkpoint(cx, "native_ann.scope.document_complete")?;
            if accepted? {
                allowed.insert(document.id.clone());
            }
        }
        let allowed = Arc::new(allowed);
        let text_ids = Arc::clone(&allowed);
        let text = Box::new(move |id: &str| {
            if text_ids.contains(id) {
                self.vectors()
                    .document(id)
                    .map(|document| document.content.clone())
            } else {
                None
            }
        });
        checkpoint(cx, "native_ann.scope.complete")?;
        Ok(NativeScopedHybridIndex {
            index: self,
            lexical: ScopedLexical {
                index: ScopeSource::Single(self),
                allowed,
            },
            text,
        })
    }
}

impl NativeScopedHybridIndex<'_> {
    /// Number of source documents eligible in this scope, not query matches.
    #[must_use]
    pub fn len(&self) -> usize {
        self.lexical.allowed.len()
    }

    /// Whether no source document is eligible.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.lexical.allowed.is_empty()
    }

    /// Resolve only an eligible document from the original retained source cohort.
    #[must_use]
    pub fn document(&self, id: &str) -> Option<&IndexableDocument> {
        if self.lexical.allowed.contains(id) {
            self.index.vectors().document(id)
        } else {
            None
        }
    }

    /// Prepare scoped Initial and optional independent quality refinement.
    ///
    /// Uses the ordinary native phase engine, row semantics, hydration validation
    /// and cancellation behavior. Candidate counts describe eligible pools, not
    /// rejected rows examined while widening. Empty scopes skip inference but
    /// still admit every configured identity. No scope predicate is called here.
    ///
    /// # Errors
    /// Propagates native identity, topology, candidate-budget and cancellation errors.
    pub fn progressive<'a>(
        &'a self,
        cx: &'a Cx,
        text: &'a str,
        k: usize,
    ) -> SearchResult<NativeProgressiveSearch<'a>> {
        let vectors = self.index.vectors();
        let fast = vectors.fast();
        fast.index()
            .search_hybrid_progressive(
                cx,
                fast.embedder(),
                vectors
                    .quality()
                    .map(|tier| (tier.index(), tier.embedder())),
                &self.lexical,
                text,
                k,
            )?
            .with_allowed_documents(&self.lexical.allowed)
    }

    /// Prepare scoped progressive retrieval with retained vector traversal on
    /// the caller-owned blocking pool.
    ///
    /// # Errors
    /// Refuses invalid candidate budgets, identity mismatches, or cancellation.
    pub fn progressive_with_pool<'a>(
        &'a self,
        cx: &'a Cx,
        text: &'a str,
        k: usize,
        pool: BlockingPoolHandle,
    ) -> SearchResult<NativeProgressiveSearch<'a>> {
        let vectors = self.index.vectors();
        let fast = vectors.fast();
        fast.index
            .search_hybrid_progressive_with_pool(
                cx,
                fast.embedder(),
                vectors.quality().map(|tier| (&tier.index, tier.embedder())),
                &self.lexical,
                text,
                k,
                pool,
            )?
            .with_allowed_documents_arc(Arc::clone(&self.lexical.allowed))
    }

    /// Retrieve one selected tier and lazily rerank its scoped source window.
    ///
    /// Only the selected model runs. Membership is frozen before retrieval,
    /// and excluded source bodies never reach the cross-encoder. Quality scores
    /// and physical rows remain attached to the quality owner in every phase.
    /// The optional caller pool retains the same selected owner and membership.
    ///
    /// # Errors
    /// Refuses missing quality or invalid selected-owner identity before empty
    /// scopes or zero-k work, and propagates ordinary rerank admission errors.
    #[allow(clippy::too_many_arguments)]
    pub fn progressive_tier_with_reranker<'a>(
        &'a self,
        cx: &'a Cx,
        text: &'a str,
        k: usize,
        selected: EmbedderTierTag,
        reranker: &'a dyn Reranker,
        window: usize,
        pool: Option<BlockingPoolHandle>,
    ) -> SearchResult<NativeProgressiveSearch<'a>> {
        let quality = selected == EmbedderTierTag::Quality;
        let query = match pool {
            Some(pool) => self.primary_with_pool(cx, text, k, quality, pool)?,
            None => self.primary(cx, text, k, quality)?,
        };
        let query = if quality {
            query.with_quality_primary()
        } else {
            query
        };
        query.with_reranker(reranker, self.text.as_ref(), window)
    }

    /// Add lazy reranking of scoped candidates using their retained source text.
    ///
    /// Excluded documents never enter the rerank window, even when their global
    /// retrieval scores are higher. The same ordinary rerank response checks
    /// preserve scores and physical rows with their originating documents.
    ///
    /// # Errors
    /// Combines scoped progressive admission and native rerank configuration errors.
    pub fn progressive_with_reranker<'a>(
        &'a self,
        cx: &'a Cx,
        text: &'a str,
        k: usize,
        reranker: &'a dyn Reranker,
        window: usize,
    ) -> SearchResult<NativeProgressiveSearch<'a>> {
        self.progressive(cx, text, k)?
            .with_reranker(reranker, self.text.as_ref(), window)
    }

    /// Pool-aware scoped progressive retrieval plus retained-source reranking.
    ///
    /// # Errors
    /// Combines scoped progressive admission and native rerank configuration errors.
    pub fn progressive_with_reranker_on_pool<'a>(
        &'a self,
        cx: &'a Cx,
        text: &'a str,
        k: usize,
        reranker: &'a dyn Reranker,
        window: usize,
        pool: BlockingPoolHandle,
    ) -> SearchResult<NativeProgressiveSearch<'a>> {
        self.progressive_with_pool(cx, text, k, pool)?
            .with_reranker(reranker, self.text.as_ref(), window)
    }

    /// Scoped fast-plus-lexical search; never starts the quality provider.
    ///
    /// # Errors
    /// Propagates native retrieval, lexical expansion, hydration and cancellation errors.
    pub async fn search(&self, cx: &Cx, text: &str, k: usize) -> SearchResult<Vec<ScoredResult>> {
        collect(self.primary(cx, text, k, false)?).await
    }

    /// Pool-aware scoped fast-plus-lexical search; never starts the quality provider.
    ///
    /// # Errors
    /// Propagates native retrieval, lexical expansion, hydration and cancellation errors.
    pub async fn search_with_pool(
        &self,
        cx: &Cx,
        text: &str,
        k: usize,
        pool: BlockingPoolHandle,
    ) -> SearchResult<Vec<ScoredResult>> {
        collect(self.primary_with_pool(cx, text, k, false, pool)?).await
    }

    /// Collect the scoped progressive pipeline, requiring configured refinement.
    ///
    /// This runs Initial then quality refinement, retaining the original scoped
    /// fast and lexical pools. A configured quality failure is an error, not an
    /// unannounced Initial-only fallback. Use `progressive` for early delivery.
    ///
    /// # Errors
    /// Propagates every required phase's errors, including refinement failure.
    pub async fn search_refined(
        &self,
        cx: &Cx,
        text: &str,
        k: usize,
    ) -> SearchResult<Vec<ScoredResult>> {
        collect(self.progressive(cx, text, k)?).await
    }

    /// Pool-aware collection of the scoped progressive pipeline, requiring configured refinement.
    ///
    /// # Errors
    /// Propagates every required phase's errors, including refinement failure.
    pub async fn search_refined_with_pool(
        &self,
        cx: &Cx,
        text: &str,
        k: usize,
        pool: BlockingPoolHandle,
    ) -> SearchResult<Vec<ScoredResult>> {
        collect(self.progressive_with_pool(cx, text, k, pool)?).await
    }

    /// Scoped quality-primary retrieval, without running the fast model.
    /// Returned indices belong to the quality owner; hash controls stay nonsemantic.
    ///
    /// # Errors
    /// Refuses an absent quality tier and propagates retrieval/hydration errors.
    pub async fn search_quality(
        &self,
        cx: &Cx,
        text: &str,
        k: usize,
    ) -> SearchResult<Vec<ScoredResult>> {
        let mut results = collect(self.primary(cx, text, k, true)?).await?;
        for result in &mut results {
            checkpoint(cx, "native_ann.scope.quality_result")?;
            if let Some(score) = result.fast_score.take() {
                result.quality_score = Some(score);
            }
            if result.source == ScoreSource::SemanticFast {
                result.source = ScoreSource::SemanticQuality;
            }
        }
        Ok(results)
    }

    /// Pool-aware scoped quality-primary retrieval, without running the fast model.
    ///
    /// # Errors
    /// Refuses an absent quality tier and propagates retrieval/hydration errors.
    pub async fn search_quality_with_pool(
        &self,
        cx: &Cx,
        text: &str,
        k: usize,
        pool: BlockingPoolHandle,
    ) -> SearchResult<Vec<ScoredResult>> {
        let mut results = collect(self.primary_with_pool(cx, text, k, true, pool)?).await?;
        for result in &mut results {
            checkpoint(cx, "native_ann.scope.quality_pool_result")?;
            if let Some(score) = result.fast_score.take() {
                result.quality_score = Some(score);
            }
            if result.source == ScoreSource::SemanticFast {
                result.source = ScoreSource::SemanticQuality;
            }
        }
        Ok(results)
    }

    fn primary<'a>(
        &'a self,
        cx: &'a Cx,
        text: &'a str,
        k: usize,
        quality: bool,
    ) -> SearchResult<NativeProgressiveSearch<'a>> {
        checkpoint(cx, "native_ann.scope.primary")?;
        let vectors = self.index.vectors();
        let tier = if quality {
            vectors.quality().ok_or_else(|| {
                invalid(
                    "scope.quality",
                    "absent",
                    "quality-primary search requires a quality tier",
                )
            })?
        } else {
            vectors.fast()
        };
        tier.index()
            .search_hybrid_progressive(cx, tier.embedder(), None, &self.lexical, text, k)?
            .with_allowed_documents_arc(Arc::clone(&self.lexical.allowed))
    }

    fn primary_with_pool<'a>(
        &'a self,
        cx: &'a Cx,
        text: &'a str,
        k: usize,
        quality: bool,
        pool: BlockingPoolHandle,
    ) -> SearchResult<NativeProgressiveSearch<'a>> {
        checkpoint(cx, "native_ann.scope.primary_pool")?;
        let vectors = self.index.vectors();
        let tier = if quality {
            vectors.quality().ok_or_else(|| {
                invalid(
                    "scope.quality",
                    "absent",
                    "quality-primary search requires a quality tier",
                )
            })?
        } else {
            vectors.fast()
        };
        tier.index
            .search_hybrid_progressive_with_pool(
                cx,
                tier.embedder(),
                None,
                &self.lexical,
                text,
                k,
                pool,
            )?
            .with_allowed_documents_arc(Arc::clone(&self.lexical.allowed))
    }
}

async fn collect(mut stream: NativeProgressiveSearch<'_>) -> SearchResult<Vec<ScoredResult>> {
    let mut page = Vec::new();
    while let Some(phase) = stream.next_phase().await? {
        page = match phase {
            NativeSearchPhase::Initial { results, .. }
            | NativeSearchPhase::Refined { results, .. }
            | NativeSearchPhase::Reranked { results, .. } => results,
            NativeSearchPhase::RefinementFailed { error, .. }
            | NativeSearchPhase::RerankFailed { error, .. } => return Err(error),
        };
    }
    Ok(page)
}

// This adapter can ONLY wrap the private unrefreshable reader belonging to a
// complete built/reopened cohort. Do not generalize it to arbitrary LexicalRead:
// repeated search_candidates calls on a mutable reader could mix generations.
#[derive(Clone)]
enum ScopeSource<'a> {
    Keywords(&'a crate::native_ann::NativeGenerationKeywordReader),
    Single(&'a NativeBuiltHybridIndex),
    Sharded(&'a NativeBuiltShardedHybridIndex),
    Authority(Arc<NativeGenerationSnapshot>),
    Preview {
        preview: Arc<NativeGenerationPreview>,
        documents: Arc<BTreeMap<String, IndexableDocument>>,
    },
}

impl ScopeSource<'_> {
    fn lexical(&self) -> &dyn LexicalRead {
        match self {
            Self::Keywords(reader) => reader.lexical(),
            Self::Single(index) => index.lexical(),
            Self::Sharded(index) => index.lexical(),
            Self::Authority(snapshot) => snapshot.scoped_lexical(),
            Self::Preview { preview, .. } => preview.scoped_lexical(),
        }
    }

    // All lexical windows are global. A selective source cache neither bounds
    // how deep to refill nor proves a noneligible global candidate is invalid.
    fn document_count(&self) -> SearchResult<usize> {
        let count = match self {
            Self::Keywords(reader) => return Ok(reader.document_count()),
            Self::Single(index) => return Ok(index.vectors().documents().len()),
            Self::Sharded(index) => return Ok(index.vectors().document_count()),
            Self::Authority(snapshot) => snapshot.metadata().total_documents,
            Self::Preview { preview, .. } => preview.metadata().total_documents,
        };
        usize::try_from(count)
            .map_err(|_| invalid("scope.source", "count-overflow", "live count exceeds usize"))
    }

    fn has_live_document(&self, id: &str) -> SearchResult<bool> {
        match self {
            Self::Keywords(reader) => reader.has_live_document(id),
            Self::Authority(snapshot) => snapshot.scope_readers().has_live_document(id),
            Self::Preview { preview, .. } => preview.scope_readers().has_live_document(id),
            Self::Single(_) | Self::Sharded(_) => Ok(self.cached_document(id).is_some()),
        }
    }

    fn cached_document(&self, id: &str) -> Option<&IndexableDocument> {
        match self {
            Self::Single(index) => index.vectors().document(id),
            Self::Sharded(index) => index.vectors().document(id),
            Self::Authority(_) | Self::Keywords(_) => None,
            Self::Preview { documents, .. } => documents.get(id),
        }
    }
}

// The closed source enum is intentional: arbitrary refreshable lexical readers
// cannot enter this adapter. Every variant retains an admitted, immutable cohort.
struct ScopedLexical<'a> {
    index: ScopeSource<'a>,
    allowed: Arc<BTreeSet<String>>,
}

pub(in crate::native_ann) fn keyword_scope(
    reader: &crate::native_ann::NativeGenerationKeywordReader,
    allowed: BTreeSet<String>,
) -> impl LexicalRead + '_ {
    ScopedLexical {
        index: ScopeSource::Keywords(reader),
        allowed: Arc::new(allowed),
    }
}

impl LexicalRead for ScopedLexical<'_> {
    fn match_all_query(&self) -> &str {
        self.index.lexical().match_all_query()
    }

    fn query_text<'q>(&self, query: &'q str) -> std::borrow::Cow<'q, str> {
        self.index.lexical().query_text(query)
    }

    fn search<'a>(
        &'a self,
        cx: &'a Cx,
        text: &'a str,
        limit: usize,
    ) -> SearchFuture<'a, Vec<ScoredResult>> {
        Box::pin(async move {
            let batch = self.search_candidates(cx, text, limit).await?;
            let (mut results, context) = batch.into_parts();
            if context.is_some() {
                self.hydrate_candidates(cx, context.as_ref(), &mut results)
                    .await?;
            }
            Ok(results)
        })
    }

    fn search_candidates<'a>(
        &'a self,
        cx: &'a Cx,
        text: &'a str,
        limit: usize,
    ) -> SearchFuture<'a, LexicalCandidateBatch> {
        Box::pin(async move {
            checkpoint(cx, "native_ann.scope.lexical_start")?;
            let target = limit.min(self.allowed.len());
            if target == 0 {
                return Ok(LexicalCandidateBatch::eager(Vec::new()));
            }
            let ceiling = self.index.document_count()?;
            let mut width = limit.min(ceiling);
            loop {
                checkpoint(cx, "native_ann.scope.lexical_window")?;
                let response = self
                    .index
                    .lexical()
                    .search_candidates(cx, text, width)
                    .await;
                checkpoint(cx, "native_ann.scope.lexical_response")?;
                let batch = response?;
                let count = batch.results().len();
                if count > width {
                    return Err(invalid(
                        "scope.lexical",
                        "overfull",
                        "lexical response exceeds its window",
                    ));
                }
                let mut seen = BTreeSet::new();
                for result in batch.results() {
                    checkpoint(cx, "native_ann.scope.lexical_candidate")?;
                    if !result.score.is_finite()
                        || !self.index.has_live_document(result.doc_id.as_str())?
                        || !seen.insert(result.doc_id.as_str())
                    {
                        return Err(invalid(
                            "scope.lexical",
                            "invalid-candidate",
                            "lexical candidates must be finite, unique members of the retained source cohort",
                        ));
                    }
                }
                drop(seen);
                let (results, context) = batch.into_parts();
                let mut eligible = Vec::new();
                for result in results {
                    checkpoint(cx, "native_ann.scope.lexical_filter")?;
                    if self.allowed.contains(result.doc_id.as_str()) && eligible.len() < target {
                        eligible.push(result);
                    }
                }
                if eligible.len() == target || count < width || width == ceiling {
                    checkpoint(cx, "native_ann.scope.lexical_complete")?;
                    return Ok(match context {
                        Some(pin) => LexicalCandidateBatch::deferred(eligible, pin),
                        None => LexicalCandidateBatch::eager(eligible),
                    });
                }
                // Discard the entire earlier window and its pin. The next query
                // still uses the SAME immutable Quill reader. Never append ranks
                // from overlapping windows or transfer a pin to another reader.
                width = width.saturating_mul(2).max(width + 1).min(ceiling);
            }
        })
    }

    fn hydrate_candidates<'a>(
        &'a self,
        cx: &'a Cx,
        context: Option<&'a LexicalHydrationContext>,
        results: &'a mut [ScoredResult],
    ) -> SearchFuture<'a, ()> {
        Box::pin(async move {
            checkpoint(cx, "native_ann.scope.hydration")?;
            for result in results
                .iter()
                .filter(|result| result.lexical_score.is_some())
            {
                checkpoint(cx, "native_ann.scope.hydration_member")?;
                if !self.allowed.contains(result.doc_id.as_str()) {
                    return Err(invalid(
                        "scope.hydration",
                        "excluded",
                        "winner is outside its frozen scope",
                    ));
                }
            }
            let response = self
                .index
                .lexical()
                .hydrate_candidates(cx, context, results)
                .await;
            checkpoint(cx, "native_ann.scope.hydration_complete")?;
            response
        })
    }

    fn doc_count(&self) -> SearchResult<usize> {
        Ok(self.allowed.len())
    }
}

#[cfg(test)]
mod tests {
    mod query_exclusion_tests;
    mod sharded_tests;

    use super::*;
    use std::future::Future;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::task::{Context, Poll, Waker};

    use frankensearch_core::generation::{
        ArtifactGenerationIdentityV1, EmbeddingArtifactIdentityV1, EmbeddingIdentityBundleV1,
        EmbeddingSpaceKindV1,
    };
    use frankensearch_core::traits::{IdentityBoundEmbedding, RerankDocument, RerankScore};
    use frankensearch_index::native_hnsw::HnswParams;

    use crate::native_ann::builder::live::NativeLiveHybridIndex;
    use crate::native_ann::builder::{
        NativeBuildPrecision, NativeBuildRetrieval, NativeIndexBuilder,
    };
    use crate::{Embedder, ModelCategory, SearchError};

    struct Provider {
        identity: EmbeddingIdentityBundleV1,
        foreign: EmbeddingIdentityBundleV1,
        advertise_foreign: AtomicBool,
        queries: AtomicUsize,
        query_texts: Mutex<Vec<String>>,
        drops: AtomicUsize,
        hold: AtomicBool,
        fail: AtomicBool,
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
            identity.validate().unwrap();
            let mut foreign = identity.clone();
            foreign.producer.backend = "foreign".to_owned();
            Self {
                identity,
                foreign,
                advertise_foreign: AtomicBool::new(false),
                queries: AtomicUsize::new(0),
                query_texts: Mutex::new(Vec::new()),
                drops: AtomicUsize::new(0),
                hold: AtomicBool::new(false),
                fail: AtomicBool::new(false),
            }
        }

        fn values(&self, text: &str) -> Vec<f32> {
            let quality = self.dimension() == 3;
            let score = if text.contains("private") {
                2.0
            } else if text.contains("fast") {
                // Include the fast winner in the quality pool, below its winner.
                // Otherwise both one-sided winners keep normalized score 1.0,
                // and the documented ID tie-break correctly prefers a-fast.
                if quality { 0.6 } else { 1.0 }
            } else if text.contains("middle") {
                if quality { 0.5 } else { 0.75 }
            } else if text.contains("near") {
                if quality { 0.75 } else { 0.5 }
            } else if text.contains("quality") {
                if quality { 1.0 } else { 0.0 }
            } else {
                1.0
            };
            let mut values = vec![0.0; self.dimension()];
            values[0] = score;
            // Stored rows may have zero query score but never zero vector norm.
            values[1] = if score <= 0.0 { 1.0 } else { 0.0 };
            values
        }
    }

    struct DropCount<'a>(&'a AtomicUsize);
    impl Drop for DropCount<'_> {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    impl Embedder for Provider {
        fn embed<'a>(&'a self, _cx: &'a Cx, text: &'a str) -> SearchFuture<'a, Vec<f32>> {
            Box::pin(async move { Ok(self.values(text)) })
        }
        fn embed_batch_bound<'a>(
            &'a self,
            _cx: &'a Cx,
            texts: &'a [&'a str],
        ) -> SearchFuture<'a, Vec<IdentityBoundEmbedding>> {
            Box::pin(async move {
                Ok(texts
                    .iter()
                    .map(|text| IdentityBoundEmbedding {
                        values: self.values(text),
                        identity: self.identity.clone(),
                    })
                    .collect())
            })
        }
        fn embed_bound<'a>(
            &'a self,
            _cx: &'a Cx,
            text: &'a str,
        ) -> SearchFuture<'a, IdentityBoundEmbedding> {
            Box::pin(async move {
                self.queries.fetch_add(1, Ordering::SeqCst);
                self.query_texts.lock().unwrap().push(text.to_owned());
                let _drop = DropCount(&self.drops);
                if self.hold.load(Ordering::SeqCst) {
                    return std::future::pending().await;
                }
                if self.fail.load(Ordering::SeqCst) {
                    return Err(invalid("scope.test_provider", "failed", "quality failed"));
                }
                let mut values = vec![0.0; self.dimension()];
                values[0] = 1.0;
                Ok(IdentityBoundEmbedding {
                    values,
                    identity: self.identity.clone(),
                })
            })
        }
        fn identity(&self) -> SearchResult<&EmbeddingIdentityBundleV1> {
            Ok(if self.advertise_foreign.load(Ordering::SeqCst) {
                &self.foreign
            } else {
                &self.identity
            })
        }
        fn id(&self) -> &str {
            &self.identity.space.logical_model_id
        }
        fn bound_batch_is_native(&self) -> bool {
            true
        }
        fn model_name(&self) -> &str {
            self.id()
        }
        fn dimension(&self) -> usize {
            usize::try_from(self.identity.space.dimension).unwrap()
        }
        fn is_ready(&self) -> bool {
            true
        }
        fn is_semantic(&self) -> bool {
            true
        }
        fn category(&self) -> ModelCategory {
            ModelCategory::TransformerEmbedder
        }
    }

    fn generation(sequence: u64) -> ArtifactGenerationIdentityV1 {
        ArtifactGenerationIdentityV1::new(sequence, [0x65; 16]).unwrap()
    }

    fn documents() -> Vec<IndexableDocument> {
        let mut documents: Vec<_> = (0..24)
            .map(|i| {
                IndexableDocument::new(format!("private-{i:02}"), "needle private")
                    .with_metadata("scope", "private")
            })
            .collect();
        for (id, kind) in [
            ("a-fast", "fast"),
            ("b-middle", "middle"),
            ("c-near", "near"),
            ("d-quality", "quality"),
        ] {
            documents.push(
                IndexableDocument::new(id, format!("needle {kind} {}", "padding ".repeat(24)))
                    .with_title(format!("retained {id}"))
                    .with_metadata("scope", "public"),
            );
        }
        documents
    }

    fn public(document: &IndexableDocument) -> bool {
        document
            .metadata
            .get("scope")
            .is_some_and(|scope| scope == "public")
    }

    async fn build(
        cx: &Cx,
        path: &std::path::Path,
        ann: bool,
        fast: &Arc<Provider>,
        quality: Option<&Arc<Provider>>,
    ) -> NativeBuiltHybridIndex {
        let mut builder = NativeIndexBuilder::new(path, generation(1), fast.clone())
            .unwrap()
            .add_documents(documents())
            .with_fast_storage(
                NativeBuildPrecision::F16,
                if ann {
                    NativeBuildRetrieval::Hnsw {
                        params: HnswParams {
                            ef_search: 1,
                            ..HnswParams::default()
                        },
                        seed: 7,
                    }
                } else {
                    NativeBuildRetrieval::Exact
                },
            );
        if let Some(quality) = quality {
            builder = builder
                .with_quality_embedder(quality.clone())
                .unwrap()
                .with_quality_storage(NativeBuildPrecision::F32, NativeBuildRetrieval::Exact)
                .unwrap();
        }
        builder.build_hybrid(cx).await.unwrap()
    }

    fn assert_row(index: &NativeBuiltHybridIndex, result: &ScoredResult, quality_primary: bool) {
        if let Some(row) = result.index {
            let tier = if quality_primary || result.fast_score.is_none() {
                index.vectors().quality().unwrap()
            } else {
                index.vectors().fast()
            };
            assert_eq!(
                tier.index()
                    .owner
                    .doc_id_at(usize::try_from(row).unwrap())
                    .unwrap(),
                result.doc_id.as_str()
            );
        }
    }

    #[test]
    fn selective_scopes_refill_lexical_and_vector_pools_before_fusion() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            for ann in [false, true] {
                let directory = tempfile::tempdir().unwrap();
                let fast = Arc::new(Provider::new("fast", 2));
                let quality = Arc::new(Provider::new("quality", 3));
                let index = build(
                    &cx,
                    &directory.path().join("index"),
                    ann,
                    &fast,
                    Some(&quality),
                )
                .await;
                let scope = index.scope(&cx, |document| Ok(public(document))).unwrap();
                assert_eq!(scope.len(), 4);
                assert!(!scope.is_empty());
                assert!(scope.document("private-00").is_none());
                let full = index
                    .lexical()
                    .search_candidates(&cx, "needle", 28)
                    .await
                    .unwrap();
                assert_eq!(full.results().len(), 28);
                assert!(
                    full.results()[..3]
                        .iter()
                        .all(|r| r.doc_id.starts_with("private-"))
                );
                let expected: Vec<_> = full
                    .results()
                    .iter()
                    .filter(|r| scope.document(r.doc_id.as_str()).is_some())
                    .take(3)
                    .map(|r| (r.doc_id.clone(), r.score.to_bits()))
                    .collect();
                let filtered = scope
                    .lexical
                    .search_candidates(&cx, "needle", 3)
                    .await
                    .unwrap();
                assert_eq!(
                    filtered
                        .results()
                        .iter()
                        .map(|r| (r.doc_id.clone(), r.score.to_bits()))
                        .collect::<Vec<_>>(),
                    expected
                );
                assert!(filtered.is_deferred());
                let unfiltered = index
                    .vectors()
                    .fast()
                    .search(&cx, "needle", 3)
                    .await
                    .unwrap();
                assert!(unfiltered.iter().all(|r| r.doc_id.starts_with("private-")));
                let hits = scope.search(&cx, "needle", 3).await.unwrap();
                assert_eq!(
                    hits.len(),
                    3,
                    "post-filtering the global window would return nothing"
                );
                for hit in &hits {
                    assert!(scope.document(hit.doc_id.as_str()).is_some());
                    assert!(hit.lexical_score.is_some() && hit.metadata.is_some());
                    assert_row(&index, hit, false);
                }
                let all = scope
                    .lexical
                    .search_candidates(&cx, "needle", 100)
                    .await
                    .unwrap();
                assert_eq!(all.results().len(), 4);
                assert!(
                    scope
                        .lexical
                        .search_candidates(&cx, "absentterm", 3)
                        .await
                        .unwrap()
                        .results()
                        .is_empty()
                );
            }
        });
    }

    #[test]
    fn quality_retrieves_a_scoped_winner_outside_the_scoped_fast_pool() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let fast = Arc::new(Provider::new("fast", 2));
            let quality = Arc::new(Provider::new("quality", 3));
            let index = build(
                &cx,
                &directory.path().join("index"),
                true,
                &fast,
                Some(&quality),
            )
            .await;
            let scope = index.scope(&cx, |document| Ok(public(document))).unwrap();
            let mut stream = scope.progressive(&cx, "absentterm", 1).unwrap();
            let NativeSearchPhase::Initial {
                results,
                candidates,
            } = stream.next_phase().await.unwrap().unwrap()
            else {
                panic!("initial");
            };
            assert_eq!(results[0].doc_id, "a-fast");
            assert_eq!(candidates.fast, 3);
            assert_eq!(quality.queries.load(Ordering::SeqCst), 0);
            let NativeSearchPhase::Refined {
                results,
                candidates,
            } = stream.next_phase().await.unwrap().unwrap()
            else {
                panic!("refined");
            };
            assert_eq!(results[0].doc_id, "d-quality");
            assert_eq!(results[0].quality_score, Some(1.0));
            assert_eq!(results[0].fast_score, Some(0.0));
            assert_eq!(candidates.quality, 3);
            assert_eq!(candidates.lexical, 0);
            assert_row(&index, &results[0], false);
            assert!(stream.is_finished());
            let fast_calls = fast.queries.load(Ordering::SeqCst);
            let quality_only = scope.search_quality(&cx, "absentterm", 1).await.unwrap();
            assert_eq!(quality_only[0].doc_id, "d-quality");
            assert!(quality_only[0].fast_score.is_none());
            assert_eq!(quality_only[0].quality_score, Some(1.0));
            assert_row(&index, &quality_only[0], true);
            assert_eq!(fast.queries.load(Ordering::SeqCst), fast_calls);
        });
    }

    #[test]
    fn all_document_scope_matches_existing_fast_quality_and_refined_results() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let fast = Arc::new(Provider::new("fast", 2));
            let quality = Arc::new(Provider::new("quality", 3));
            let index = build(
                &cx,
                &directory.path().join("index"),
                false,
                &fast,
                Some(&quality),
            )
            .await;
            let scope = index.scope(&cx, |_| Ok(true)).unwrap();
            for k in [0, 1, 5, 40] {
                for (scoped, original) in [
                    (
                        scope.search(&cx, "needle", k).await,
                        index.search(&cx, "needle", k).await,
                    ),
                    (
                        scope.search_refined(&cx, "needle", k).await,
                        index.search_refined(&cx, "needle", k).await,
                    ),
                    (
                        scope.search_quality(&cx, "needle", k).await,
                        index.search_quality(&cx, "needle", k).await,
                    ),
                ] {
                    assert_eq!(
                        serde_json::to_value(scoped.unwrap()).unwrap(),
                        serde_json::to_value(original.unwrap()).unwrap()
                    );
                }
            }
        });
    }

    struct RerankProbe {
        inputs: Mutex<Vec<RerankDocument>>,
    }
    impl Reranker for RerankProbe {
        fn rerank<'a>(
            &'a self,
            _cx: &'a Cx,
            _query: &'a str,
            docs: &'a [RerankDocument],
        ) -> SearchFuture<'a, Vec<RerankScore>> {
            Box::pin(async move {
                *self.inputs.lock().unwrap() = docs.to_vec();
                Ok(docs
                    .iter()
                    .enumerate()
                    .map(|(original_rank, doc)| RerankScore {
                        doc_id: doc.doc_id.clone(),
                        original_rank,
                        raw_logit: None,
                        score: if doc.doc_id == "d-quality" { 1.0 } else { 0.0 },
                    })
                    .collect())
            })
        }
        #[allow(clippy::unnecessary_literal_bound)]
        fn id(&self) -> &str {
            "scoped-reranker"
        }
        fn model_name(&self) -> &str {
            self.id()
        }
    }

    #[test]
    fn reranking_only_receives_eligible_retained_source_documents() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let fast = Arc::new(Provider::new("fast", 2));
            let index = build(&cx, &directory.path().join("index"), false, &fast, None).await;
            let scope = index.scope(&cx, |document| Ok(public(document))).unwrap();
            let probe = RerankProbe {
                inputs: Mutex::new(Vec::new()),
            };
            let mut stream = scope
                .progressive_with_reranker(&cx, "needle", 1, &probe, 4)
                .unwrap();
            assert!(stream.next_phase().await.unwrap().is_some());
            assert!(probe.inputs.lock().unwrap().is_empty());
            let NativeSearchPhase::Reranked {
                results, evaluated, ..
            } = stream.next_phase().await.unwrap().unwrap()
            else {
                panic!("reranked");
            };
            assert_eq!(evaluated, 4);
            assert_eq!(results[0].doc_id, "d-quality");
            assert_eq!(results[0].fast_score, Some(0.0));
            assert_row(&index, &results[0], false);
            let inputs = probe.inputs.lock().unwrap();
            assert_eq!(inputs.len(), 4);
            for input in inputs.iter() {
                assert_eq!(input.text, scope.document(&input.doc_id).unwrap().content);
                assert!(!input.doc_id.starts_with("private-"));
            }
        });
    }

    #[test]
    fn empty_scopes_skip_inference_without_bypassing_identity_or_topology_admission() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let fast = Arc::new(Provider::new("fast", 2));
            let quality = Arc::new(Provider::new("quality", 3));
            let index = build(
                &cx,
                &directory.path().join("index"),
                false,
                &fast,
                Some(&quality),
            )
            .await;
            let empty = index.scope(&cx, |_| Ok(false)).unwrap();
            assert!(empty.is_empty());
            assert!(
                empty
                    .search_refined(&cx, "needle", 5)
                    .await
                    .unwrap()
                    .is_empty()
            );
            assert!(
                empty
                    .search_quality(&cx, "needle", 5)
                    .await
                    .unwrap()
                    .is_empty()
            );
            assert_eq!(fast.queries.load(Ordering::SeqCst), 0);
            assert_eq!(quality.queries.load(Ordering::SeqCst), 0);
            quality.advertise_foreign.store(true, Ordering::SeqCst);
            assert!(empty.progressive(&cx, "needle", 0).is_err());
            assert_eq!(quality.queries.load(Ordering::SeqCst), 0);
            let fast_only =
                build(&cx, &directory.path().join("fast-only"), false, &fast, None).await;
            assert!(
                fast_only
                    .scope(&cx, |_| Ok(false))
                    .unwrap()
                    .search_quality(&cx, "needle", 0)
                    .await
                    .is_err()
            );
        });
    }

    #[test]
    fn scope_predicate_failures_and_cancellation_never_return_a_partial_scope() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let fast = Arc::new(Provider::new("fast", 2));
            let index = build(&cx, &directory.path().join("index"), false, &fast, None).await;
            let mut calls = 0;
            let result = index.scope(&cx, |_| {
                calls += 1;
                if calls == 3 {
                    Err(invalid("scope.test_policy", "failed", "lookup failed"))
                } else {
                    Ok(true)
                }
            });
            assert!(result.is_err());
            assert_eq!(calls, 3);
            let result = index.scope(&cx, |_| {
                cx.set_cancel_requested(true);
                Ok(true)
            });
            assert!(matches!(result, Err(SearchError::Cancelled { .. })));
            assert_eq!(fast.queries.load(Ordering::SeqCst), 0);
            cx.set_cancel_requested(false);
        });
    }

    #[test]
    fn failed_and_abandoned_refinement_never_escape_the_original_scope() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let fast = Arc::new(Provider::new("fast", 2));
            let quality = Arc::new(Provider::new("quality", 3));
            let index = build(
                &cx,
                &directory.path().join("index"),
                false,
                &fast,
                Some(&quality),
            )
            .await;
            let scope = index.scope(&cx, |document| Ok(public(document))).unwrap();
            quality.fail.store(true, Ordering::SeqCst);
            assert!(scope.search_refined(&cx, "needle", 1).await.is_err());
            let mut stream = scope.progressive(&cx, "needle", 1).unwrap();
            let NativeSearchPhase::Initial { results, .. } =
                stream.next_phase().await.unwrap().unwrap()
            else {
                panic!("initial");
            };
            let before = serde_json::to_value(&results).unwrap();
            let NativeSearchPhase::RefinementFailed {
                initial_results, ..
            } = stream.next_phase().await.unwrap().unwrap()
            else {
                panic!("failure");
            };
            assert_eq!(serde_json::to_value(initial_results).unwrap(), before);
            quality.fail.store(false, Ordering::SeqCst);
            quality.hold.store(true, Ordering::SeqCst);
            let mut stream = scope.progressive(&cx, "needle", 1).unwrap();
            assert!(stream.next_phase().await.unwrap().is_some());
            let drops = quality.drops.load(Ordering::SeqCst);
            let mut future = Box::pin(stream.next_phase());
            assert!(matches!(
                future
                    .as_mut()
                    .poll(&mut Context::from_waker(Waker::noop())),
                Poll::Pending
            ));
            drop(future);
            assert_eq!(quality.drops.load(Ordering::SeqCst), drops + 1);
            assert!(stream.is_finished());
            assert!(stream.next_phase().await.unwrap().is_none());
        });
    }

    #[test]
    fn live_replacement_does_not_rebind_an_existing_scope_or_reevaluate_its_policy() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().unwrap();
            let fast = Arc::new(Provider::new("fast", 2));
            let quality = Arc::new(Provider::new("quality", 3));
            let index = build(
                &cx,
                &directory.path().join("old"),
                false,
                &fast,
                Some(&quality),
            )
            .await;
            let live = NativeLiveHybridIndex::new(&cx, index).unwrap();
            let pin = live.snapshot(&cx).await.unwrap();
            let calls = AtomicUsize::new(0);
            let scope = pin
                .index()
                .scope(&cx, |document| {
                    calls.fetch_add(1, Ordering::SeqCst);
                    Ok(public(document))
                })
                .unwrap();
            assert_eq!(calls.load(Ordering::SeqCst), 28);
            let before = scope.search_refined(&cx, "needle", 4).await.unwrap();
            let candidate = pin
                .begin_update(&cx, directory.path().join("next"), generation(2))
                .unwrap()
                .upsert_document(
                    IndexableDocument::new("d-quality", "needle private")
                        .with_metadata("scope", "private"),
                )
                .upsert_document(
                    IndexableDocument::new("fresh", "needle fast").with_metadata("scope", "public"),
                )
                .build(&cx)
                .await
                .unwrap();
            let next = live.install(&cx, &candidate).await.unwrap();
            let next_scope = next
                .index()
                .scope(&cx, |document| Ok(public(document)))
                .unwrap();
            assert!(scope.document("d-quality").is_some());
            assert!(scope.document("fresh").is_none());
            assert!(next_scope.document("d-quality").is_none());
            assert!(next_scope.document("fresh").is_some());
            let after = scope.search_refined(&cx, "needle", 4).await.unwrap();
            assert_eq!(
                serde_json::to_value(before).unwrap(),
                serde_json::to_value(&after).unwrap()
            );
            assert_eq!(calls.load(Ordering::SeqCst), 28);
            for hit in &after {
                assert_row(pin.index(), hit, false);
            }
            let current = next_scope.search_refined(&cx, "needle", 4).await.unwrap();
            assert_eq!(current.len(), 4);
            assert!(
                current
                    .iter()
                    .all(|hit| next_scope.document(hit.doc_id.as_str()).is_some())
            );
        });
    }
}
