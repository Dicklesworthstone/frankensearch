//! Native build-to-query integration with a privately owned Quill lexical arm.

use std::path::Path;
use std::sync::Arc;

use asupersync::runtime::blocking_pool::BlockingPoolHandle;
use frankensearch_core::ParsedQuery;
use frankensearch_core::generation::EmbedderTierTag;
use frankensearch_quill::{QuillConfig, QuillIndex, QuillSearchIndex};

use super::super::{checkpoint, invalid};
use super::{NativeBuiltIndex, NativeIndexBuilder};
use crate::native_ann::NativeProgressiveSearch;
use crate::{
    Cx, IndexableDocument, LexicalRead, LexicalWrite, Reranker, ScoredResult, SearchResult,
};

pub(super) mod cohort;
pub(super) mod snapshot;
use snapshot::LexicalSeal;
pub use snapshot::NativeHybridReopenLimits;

impl NativeIndexBuilder {
    /// Build native fast/quality vectors and Quill from the same owned documents.
    ///
    /// All arms are required and must finish before any hybrid handle is returned.
    /// Quill uses deterministic single-shard bulk ingest and is finalized once.
    /// Before returning, open a read-only Quill publication while the private
    /// writer still holds its lease, then release that writer. Serving never
    /// retains a writer lease or refreshes lexical independently of the vectors.
    ///
    /// This consumes the prepared content exactly as [`Self::build`] does and
    /// adds native lexical indexing of the complete original documents. It does
    /// not adopt an existing lexical directory or accept an unrelated reader.
    /// The source cohort is retained for final cross-encoder input. No CURRENT
    /// pointer or durable composite-generation manifest is published.
    ///
    /// # Errors
    /// Propagates vector build, lexical create/index/finalize, membership and
    /// cancellation errors. Failures may leave an unselected directory but never
    /// produce a partial hybrid success or overwrite an older generation.
    pub async fn build_hybrid(self, cx: &Cx) -> SearchResult<NativeBuiltHybridIndex> {
        let vectors = Box::pin(self.build(cx)).await?;
        let path = vectors.directory.join("lexical");
        let (lexical, reader, seal) = create_lexical(cx, &path, vectors.documents.iter()).await?;
        let built = NativeBuiltHybridIndex::from_readers(cx, vectors, reader, seal)?;
        drop(lexical);
        Ok(built)
    }
}

// One global lexical population for either contiguous or partitioned vectors.
// Return the writer too: callers keep its lease through exact source admission.
// Iterating references avoids a second copy of all source bodies for shards.
pub(super) async fn create_lexical<'a>(
    cx: &Cx,
    path: &Path,
    documents: impl IntoIterator<Item = &'a IndexableDocument>,
) -> SearchResult<(QuillIndex, QuillSearchIndex, LexicalSeal)> {
    checkpoint(cx, "native_ann.builder.lexical_start")?;
    std::fs::create_dir(path)?;
    let response = Box::pin(QuillIndex::create(
        cx,
        path,
        QuillConfig {
            bulk_load_mode: true,
            deterministic_ingest: true,
            max_ingest_shards: 1,
            ..QuillConfig::default()
        },
    ))
    .await;
    checkpoint(cx, "native_ann.builder.lexical_created")?;
    let lexical = response?;
    let mut count = 0_usize;
    for document in documents {
        checkpoint(cx, "native_ann.builder.lexical_document")?;
        let response = LexicalWrite::index_document(&lexical, cx, document).await;
        checkpoint(cx, "native_ann.builder.lexical_document_complete")?;
        response?;
        count = count.checked_add(1).ok_or_else(|| {
            invalid(
                "builder.lexical_membership",
                "overflow",
                "source count overflowed",
            )
        })?;
    }
    let response = Box::pin(lexical.finish_bulk_load(cx)).await;
    checkpoint(cx, "native_ann.builder.lexical_finalized")?;
    response?;
    if LexicalRead::doc_count(&lexical)? != count {
        return Err(invalid(
            "builder.lexical_membership",
            "cardinality",
            "Quill must contain the complete source cohort",
        ));
    }
    // Capture while the writer still excludes publication, not later at seal.
    let seal = LexicalSeal::capture(cx, path, lexical.search_snapshot()?.keeper_generation())?;
    let response = Box::pin(QuillSearchIndex::open(cx, path, QuillConfig::default())).await;
    checkpoint(cx, "native_ann.builder.lexical_reader")?;
    Ok((lexical, response?, seal))
}

type SourceTextLookup = dyn Fn(&str) -> Option<String> + Send + Sync;

/// Complete process-local native hybrid generation built from one source cohort.
///
/// Vector tiers retain their producing models; Quill is read-only and never
/// exposed for independent refresh. No writer lease is retained after building.
/// Every progressive phase borrows this same object. Final reranking resolves
/// text from its owned source documents, not a closure over mutable/current files.
/// This enforces build-time cohort ownership, not a durable cross-process
/// publication protocol or an attestation for externally supplied artifacts.
/// [`Self::seal_for_reopen`] selects this exact lexical/source/vector cohort for
/// [`Self::open_selected`]. Keep its directory trusted and immutable throughout
/// sealing, reopening and the lifetime of Quill's mapped readers. An independent
/// writer's append-only publication does not refresh an already-retained view.
/// Build and selected reopen also compare every live lexical document's stored
/// ID, content, title and metadata with the retained source cohort. This census
/// adds full-cohort read work at admission, not at each query; equal counts and
/// generation numbers alone do not prove a common source cut.
pub struct NativeBuiltHybridIndex {
    vectors: NativeBuiltIndex,
    lexical: QuillSearchIndex,
    lexical_seal: LexicalSeal,
    text: Box<SourceTextLookup>,
}

impl NativeBuiltHybridIndex {
    // Both callers are private, completed build/reopen paths. Do not expose an
    // arbitrary lexical+vector constructor that could bypass cohort admission.
    fn from_readers(
        cx: &Cx,
        vectors: NativeBuiltIndex,
        lexical: QuillSearchIndex,
        lexical_seal: LexicalSeal,
    ) -> SearchResult<Self> {
        #[cfg(feature = "native-runtime")]
        let lexical = lexical.with_serial_queries();
        if LexicalRead::doc_count(&lexical)? != vectors.documents.len()
            || lexical.keeper_generation() != lexical_seal.generation()
        {
            return Err(invalid(
                "builder.lexical_membership",
                "cardinality",
                "the sealed lexical reader must contain the complete source cohort",
            ));
        }
        cohort::validate(cx, &lexical, &vectors.documents)?;
        let source = Arc::clone(&vectors.documents);
        let text = Box::new(move |id: &str| {
            source
                .binary_search_by(|document| document.id.as_str().cmp(id))
                .ok()
                .map(|position| source[position].content.clone())
        });
        checkpoint(cx, "native_ann.builder.hybrid_complete")?;
        Ok(Self {
            vectors,
            lexical,
            lexical_seal,
            text,
        })
    }

    /// Read-only native tiers and exact source documents used for this build.
    #[must_use]
    pub const fn vectors(&self) -> &NativeBuiltIndex {
        &self.vectors
    }

    /// Read-only lexical access. No writer, commit or replacement API is exposed.
    #[must_use]
    pub fn lexical(&self) -> &dyn LexicalRead {
        &self.lexical
    }

    /// Fast-plus-lexical search with the producing model and pinned hydration.
    ///
    /// # Errors
    /// Propagates native hybrid admission, inference, lexical and cancellation errors.
    pub async fn search(&self, cx: &Cx, text: &str, k: usize) -> SearchResult<Vec<ScoredResult>> {
        let fast = self.vectors.fast();
        if ParsedQuery::parse(text).has_negations() {
            return fast
                .index()
                .search_hybrid_progressive(cx, fast.embedder(), None, &self.lexical, text, k)?
                .with_immutable_query()
                .collect()
                .await;
        }
        fast.index()
            .search_hybrid_text(cx, fast.embedder(), &self.lexical, text, k)
            .await
    }

    /// Fast-plus-lexical search with retained vector traversal on the caller pool.
    ///
    /// Inference, lexical scoring and hydration retain the ordinary async path;
    /// only native/exact vector traversal is placed on the supplied blocking pool.
    ///
    /// # Errors
    /// Propagates embedding, native retrieval, lexical, fusion and hydration errors.
    pub async fn search_with_pool(
        &self,
        cx: &Cx,
        text: &str,
        k: usize,
        pool: BlockingPoolHandle,
    ) -> SearchResult<Vec<ScoredResult>> {
        let fast = self.vectors.fast();
        if ParsedQuery::parse(text).has_negations() {
            return fast
                .index
                .search_hybrid_progressive_with_pool(
                    cx,
                    fast.embedder(),
                    None,
                    &self.lexical,
                    text,
                    k,
                    pool,
                )?
                .with_immutable_query()
                .collect()
                .await;
        }
        fast.index
            .search_hybrid_text_with_pool(cx, fast.embedder(), &self.lexical, text, k, pool)
            .await
    }

    /// Independent fast and quality retrieval, blended with lexical candidates.
    /// A generation built without quality performs its declared fast-only search;
    /// a configured quality failure never triggers an inference fallback here.
    ///
    /// # Errors
    /// Propagates all configured retrieval and hydration errors.
    pub async fn search_refined(
        &self,
        cx: &Cx,
        text: &str,
        k: usize,
    ) -> SearchResult<Vec<ScoredResult>> {
        if ParsedQuery::parse(text).has_negations() {
            return self.progressive(cx, text, k)?.collect().await;
        }
        let fast = self.vectors.fast();
        match self.vectors.quality() {
            Some(quality) => {
                fast.index()
                    .search_hybrid_refined_text(
                        cx,
                        fast.embedder(),
                        (quality.index(), quality.embedder()),
                        &self.lexical,
                        text,
                        k,
                    )
                    .await
            }
            None => self.search(cx, text, k).await,
        }
    }

    /// Refined two-tier hybrid search with both retained traversals on the pool.
    ///
    /// # Errors
    /// Propagates all configured retrieval and hydration errors.
    pub async fn search_refined_with_pool(
        &self,
        cx: &Cx,
        text: &str,
        k: usize,
        pool: BlockingPoolHandle,
    ) -> SearchResult<Vec<ScoredResult>> {
        if ParsedQuery::parse(text).has_negations() {
            return self
                .progressive_with_pool(cx, text, k, pool)?
                .collect()
                .await;
        }
        let fast = self.vectors.fast();
        match self.vectors.quality() {
            Some(quality) => {
                fast.index
                    .search_hybrid_refined_text_with_pool(
                        cx,
                        fast.embedder(),
                        (&quality.index, quality.embedder()),
                        &self.lexical,
                        text,
                        k,
                        pool,
                    )
                    .await
            }
            None => self.search_with_pool(cx, text, k, pool).await,
        }
    }

    /// Primary quality-plus-lexical retrieval without running the fast model.
    ///
    /// # Errors
    /// Refuses a missing quality tier; otherwise propagates native quality errors.
    pub async fn search_quality(
        &self,
        cx: &Cx,
        text: &str,
        k: usize,
    ) -> SearchResult<Vec<ScoredResult>> {
        checkpoint(cx, "native_ann.builder.quality_query")?;
        let quality = self.vectors.quality().ok_or_else(|| {
            invalid(
                "builder.quality",
                "absent",
                "quality-primary search requires a built quality tier",
            )
        })?;
        if ParsedQuery::parse(text).has_negations() {
            let mut results = quality
                .index()
                .search_hybrid_progressive(cx, quality.embedder(), None, &self.lexical, text, k)?
                .with_immutable_query()
                .collect()
                .await?;
            super::scope::quality_provenance(cx, &mut results)?;
            return Ok(results);
        }
        quality
            .index()
            .search_hybrid_quality_text(cx, quality.embedder(), &self.lexical, text, k)
            .await
    }

    /// Quality-primary hybrid search with retained traversal on the caller pool.
    ///
    /// # Errors
    /// Refuses a missing quality tier; otherwise propagates native quality errors.
    pub async fn search_quality_with_pool(
        &self,
        cx: &Cx,
        text: &str,
        k: usize,
        pool: BlockingPoolHandle,
    ) -> SearchResult<Vec<ScoredResult>> {
        checkpoint(cx, "native_ann.builder.quality_pool_query")?;
        let quality = self.vectors.quality().ok_or_else(|| {
            invalid(
                "builder.quality",
                "absent",
                "quality-primary search requires a built quality tier",
            )
        })?;
        if ParsedQuery::parse(text).has_negations() {
            let mut results = quality
                .index
                .search_hybrid_progressive_with_pool(
                    cx,
                    quality.embedder(),
                    None,
                    &self.lexical,
                    text,
                    k,
                    pool,
                )?
                .with_immutable_query()
                .collect()
                .await?;
            super::scope::quality_provenance(cx, &mut results)?;
            return Ok(results);
        }
        quality
            .index
            .search_hybrid_quality_text_with_pool(
                cx,
                quality.embedder(),
                &self.lexical,
                text,
                k,
                pool,
            )
            .await
    }

    /// Prepare the existing lazy native phase sequence without provider work.
    ///
    /// # Errors
    /// Refuses invalid query topology, identity, candidate budget or cancellation.
    pub fn progressive<'a>(
        &'a self,
        cx: &'a Cx,
        text: &'a str,
        k: usize,
    ) -> SearchResult<NativeProgressiveSearch<'a>> {
        let fast = self.vectors.fast();
        fast.index()
            .search_hybrid_progressive(
                cx,
                fast.embedder(),
                self.vectors
                    .quality()
                    .map(|quality| (quality.index(), quality.embedder())),
                &self.lexical,
                text,
                k,
            )
            .map(NativeProgressiveSearch::with_immutable_query)
    }

    /// Prepare progressive native retrieval with retained vector traversal on
    /// the caller-owned blocking pool.
    ///
    /// # Errors
    /// Refuses invalid query topology, identity, candidate budget or cancellation.
    pub fn progressive_with_pool<'a>(
        &'a self,
        cx: &'a Cx,
        text: &'a str,
        k: usize,
        pool: BlockingPoolHandle,
    ) -> SearchResult<NativeProgressiveSearch<'a>> {
        let fast = self.vectors.fast();
        fast.index
            .search_hybrid_progressive_with_pool(
                cx,
                fast.embedder(),
                self.vectors
                    .quality()
                    .map(|quality| (&quality.index, quality.embedder())),
                &self.lexical,
                text,
                k,
                pool,
            )
            .map(NativeProgressiveSearch::with_immutable_query)
    }

    /// Retrieve one selected tier and lazily rerank its retained source window.
    ///
    /// Only the selected producer runs. Quality-primary results keep quality
    /// scores and owner-local rows in every phase, including rerank failures.
    /// The optional caller pool owns vector traversal; no runtime is created.
    /// Dropping after Initial starts no text resolution or cross-encoder work.
    ///
    /// # Errors
    /// Refuses missing quality or invalid selected-owner admission even for
    /// zero-k requests, and propagates rerank-window and cancellation errors.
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
        checkpoint(cx, "native_ann.builder.primary_rerank")?;
        let tier = match selected {
            EmbedderTierTag::Fast => self.vectors.fast(),
            EmbedderTierTag::Quality => self.vectors.quality().ok_or_else(|| {
                invalid(
                    "builder.quality",
                    "absent",
                    "quality-primary search requires a built quality tier",
                )
            })?,
        };
        let query = match pool {
            Some(pool) => tier.index.search_hybrid_progressive_with_pool(
                cx,
                tier.embedder(),
                None,
                &self.lexical,
                text,
                k,
                pool,
            )?,
            None => tier.index().search_hybrid_progressive(
                cx,
                tier.embedder(),
                None,
                &self.lexical,
                text,
                k,
            )?,
        }
        .with_immutable_query();
        let query = if selected == EmbedderTierTag::Quality {
            query.with_quality_primary()
        } else {
            query
        };
        query.with_reranker(reranker, self.text.as_ref(), window)
    }

    /// Prepare lazy native retrieval and cross-encoder reranking using the EXACT
    /// source content from this build. The caller supplies only the reranker,
    /// never a "latest text" resolver that could silently change document versions.
    /// `window` may exceed the displayed `k` so undisplayed candidates can win.
    /// Text resolution and inference begin only when the final phase is requested.
    ///
    /// # Errors
    /// Combines [`Self::progressive`] admission and native rerank configuration errors.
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

    /// Pool-aware variant of progressive retrieval plus retained-source reranking.
    ///
    /// # Errors
    /// Combines [`Self::progressive_with_pool`] admission and native rerank configuration errors.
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
}

#[cfg(test)]
mod tests;
