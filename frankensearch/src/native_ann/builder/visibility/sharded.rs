//! Revocable, eligible-only visibility search across partitioned native shards.
//!
//! A sharded visibility scope deduplicates readable source documents across
//! partitions into a single private in-memory Quill publication ordered solely
//! by `(fnv1a_hash(doc_id), doc_id)`, and switches every admitted vector shard
//! to exact retrieval without copying vector slabs. Because membership is
//! tested before every dot product and ties break by `(score desc, doc_id asc)`,
//! ordered identifiers, exact BM25 and vector scores, ties, total counts, and
//! page boundaries are invariant to shard boundaries, shard counts, and shard
//! ordering. Physical shard ordinals and row offsets are never exported.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use asupersync::runtime::blocking_pool::BlockingPoolHandle;
use frankensearch_core::generation::{ArtifactGenerationIdentityV1, EmbedderTierTag};
use frankensearch_core::with_cancellation;
use frankensearch_quill::{QuillScoreExplanation, QuillSearchSession};
use sha2::{Digest, Sha256};

use super::{
    NativeVisibilityCursor, NativeVisibilityPage, NativeVisibilityPageOptions,
    NativeVisibilityRevision, NativeVisibilityRevisionProvider, VisibilityText,
    build_private_lexical, compute_query_binding, compute_scope_binding, execute_lexical_page,
    require_current, validate_cursor,
};
use crate::native_ann::builder::sharded::NativeBuiltShardedHybridIndex;
use crate::native_ann::hybrid::immutable_candidates;
use crate::native_ann::{
    NativeSearchPhase, NativeShardSet, NativeShardedProgressiveSearch, NativeShardedResult,
    NativeShardedSearchPhase, NativeSourceWindow, NativeSourceWindowResult, checkpoint, invalid,
};
use crate::{
    Cx, Embedder, IndexableDocument, LexicalRead, Reranker, ScoreSource, ScoredResult, SearchResult,
};

fn source_bytes(document: &IndexableDocument) -> SearchResult<usize> {
    let canonical_metadata: BTreeMap<&str, &str> = document
        .metadata
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();
    let metadata_bytes = serde_json::to_vec(&canonical_metadata)
        .map_err(|_| {
            invalid(
                "visibility.source",
                "invalid-metadata",
                "cannot encode document metadata",
            )
        })?
        .len();
    document
        .id
        .len()
        .checked_add(document.content.len())
        .and_then(|total| total.checked_add(document.title.as_deref().map_or(0, str::len)))
        .and_then(|total| total.checked_add(metadata_bytes))
        .ok_or_else(|| {
            invalid(
                "visibility.source",
                "stored-payload-limit",
                "selected source byte count overflowed",
            )
        })
}

fn shard_inventory_identity(fast: &NativeShardSet, quality: Option<&NativeShardSet>) -> [u8; 32] {
    // Sort witness digests so shard-order-only permutations do not alias across
    // unrelated corpora while each concrete shard inventory still carries its
    // exact partition witnesses.
    let mut hasher = Sha256::new();
    hasher.update(b"frankensearch.visibility.sharded-inventory.v1\0");
    let mut fast_witnesses: Vec<[u8; 32]> = fast
        .owner_witnesses()
        .map(|witness| witness.whole_image_sha256)
        .collect();
    fast_witnesses.sort_unstable();
    hasher.update((fast_witnesses.len() as u64).to_le_bytes());
    for digest in fast_witnesses {
        hasher.update(digest);
    }
    match quality {
        Some(quality) => {
            hasher.update([1]);
            let mut quality_witnesses: Vec<[u8; 32]> = quality
                .owner_witnesses()
                .map(|witness| witness.whole_image_sha256)
                .collect();
            quality_witnesses.sort_unstable();
            hasher.update((quality_witnesses.len() as u64).to_le_bytes());
            for digest in quality_witnesses {
                hasher.update(digest);
            }
        }
        None => hasher.update([0]),
    }
    hasher.finalize().into()
}

/// Revocable, eligible-only visibility scope over a partitioned native shard inventory.
///
/// Exposes no physical shard ordinals, physical row indices, raw shard sets, or
/// shared result caches. Every query, page continuation, explanation, and source
/// window revalidates current rights before work and before delivery.
pub struct NativeShardedVisibilityScope {
    fast: NativeShardSet,
    quality: Option<NativeShardSet>,
    lexical: QuillSearchSession,
    allowed: Arc<BTreeSet<String>>,
    documents: Arc<BTreeMap<String, IndexableDocument>>,
    text: Box<VisibilityText>,
    revision: NativeVisibilityRevision,
    generation: ArtifactGenerationIdentityV1,
    scope_binding: [u8; 32],
    provider: Arc<dyn NativeVisibilityRevisionProvider>,
}

impl NativeBuiltShardedHybridIndex {
    /// Build an eligible-only revocable visibility scope across every partition.
    ///
    /// Only live readable documents matching `allowed_ids` are copied into the
    /// private in-memory lexical publication and charged against
    /// `max_source_bytes`. Vector shards switch to exact retrieval without
    /// copying vector slabs.
    ///
    /// # Errors
    /// Refuses stale or unavailable rights before reading source and before
    /// returning the scope, cancellation, source-budget exhaustion, or private
    /// lexical construction failures.
    pub async fn visibility_scope(
        &self,
        cx: &Cx,
        allowed_ids: &BTreeSet<String>,
        revision: NativeVisibilityRevision,
        provider: Arc<dyn NativeVisibilityRevisionProvider>,
        max_source_bytes: usize,
    ) -> SearchResult<NativeShardedVisibilityScope> {
        NativeShardedVisibilityScope::from_shard_sets(
            cx,
            self.vectors().fast(),
            self.vectors().quality(),
            self.vectors().documents().cloned(),
            allowed_ids,
            revision,
            provider,
            max_source_bytes,
        )
        .await
    }
}

impl NativeShardedVisibilityScope {
    /// Construct a sharded visibility scope directly from admitted shard sets
    /// and their corresponding source records.
    ///
    /// Every document admitted into the scope must have a live vector row in
    /// `fast`; missing or deleted `allowed_ids` contribute no document and
    /// consume zero `max_source_bytes`. Duplicate source records for the same
    /// readable ID are rejected so counts and term frequencies are always
    /// computed over unique readable identities.
    ///
    /// # Errors
    /// Refuses stale or unavailable rights before and after construction,
    /// cancellation, source-budget exhaustion, duplicate readable identities,
    /// or mismatched shard generations.
    #[allow(clippy::too_many_arguments)]
    pub async fn from_shard_sets(
        cx: &Cx,
        fast: &NativeShardSet,
        quality: Option<&NativeShardSet>,
        source_documents: impl IntoIterator<Item = IndexableDocument>,
        allowed_ids: &BTreeSet<String>,
        revision: NativeVisibilityRevision,
        provider: Arc<dyn NativeVisibilityRevisionProvider>,
        max_source_bytes: usize,
    ) -> SearchResult<Self> {
        require_current(cx, revision, provider.as_ref()).await?;
        let prepared: SearchResult<_> = async {
            checkpoint(cx, "native_ann.sharded_visibility.start")?;
            let generation = fast
                .owner_witnesses()
                .next()
                .ok_or_else(|| {
                    invalid(
                        "visibility.shards",
                        "empty-inventory",
                        "a sharded visibility scope requires at least one admitted shard",
                    )
                })?
                .generation;
            if let Some(quality) = quality {
                let quality_gen = quality
                    .owner_witnesses()
                    .next()
                    .ok_or_else(|| {
                        invalid(
                            "visibility.shards",
                            "empty-quality-inventory",
                            "a configured quality tier requires at least one admitted shard",
                        )
                    })?
                    .generation;
                if quality_gen != generation {
                    return Err(invalid(
                        "visibility.shards",
                        "generation-mismatch",
                        "fast and quality shard inventories must share one generation",
                    ));
                }
            }
            let exact_fast = fast.with_exact_retrieval(cx)?;
            let exact_quality = quality
                .map(|shards| shards.with_exact_retrieval(cx))
                .transpose()?;
            let mut remaining_bytes = max_source_bytes;
            let mut documents = BTreeMap::<String, IndexableDocument>::new();
            for document in source_documents {
                checkpoint(cx, "native_ann.sharded_visibility.source")?;
                if !allowed_ids.contains(&document.id) {
                    continue;
                }
                if !exact_fast.contains_live_doc(&document.id)? {
                    continue;
                }
                let bytes = source_bytes(&document)?;
                remaining_bytes = remaining_bytes.checked_sub(bytes).ok_or_else(|| {
                    invalid(
                        "visibility.source",
                        "stored-payload-limit",
                        "selected eligible source exceeds max_source_bytes",
                    )
                })?;
                if documents.insert(document.id.clone(), document).is_some() {
                    return Err(invalid(
                        "visibility.source",
                        "invalid-membership",
                        "selected source must contain unique eligible live document IDs",
                    ));
                }
            }
            let (lexical, allowed, documents, text) = build_private_lexical(cx, documents).await?;
            let inventory_digest = shard_inventory_identity(&exact_fast, exact_quality.as_ref());
            let scope_binding = compute_scope_binding(
                "sharded-generation",
                &inventory_digest,
                generation,
                revision,
                allowed.as_ref(),
            );
            Ok((
                exact_fast,
                exact_quality,
                lexical,
                allowed,
                documents,
                text,
                generation,
                scope_binding,
            ))
        }
        .await;
        require_current(cx, revision, provider.as_ref()).await?;
        let (fast, quality, lexical, allowed, documents, text, generation, scope_binding) =
            prepared?;
        Ok(Self {
            fast,
            quality,
            lexical,
            allowed,
            documents,
            text,
            revision,
            generation,
            scope_binding,
            provider,
        })
    }

    /// Number of deduplicated live readable documents in this sharded scope.
    #[must_use]
    pub fn eligible_count(&self) -> usize {
        self.allowed.len()
    }

    async fn require_current(&self, cx: &Cx) -> SearchResult<()> {
        require_current(cx, self.revision, self.provider.as_ref()).await
    }

    fn cursor_offset(
        &self,
        cursor: Option<&NativeVisibilityCursor>,
        query_binding: [u8; 32],
    ) -> SearchResult<usize> {
        validate_cursor(
            cursor,
            self.generation,
            self.revision,
            self.scope_binding,
            query_binding,
        )
    }

    fn make_cursor(&self, query_binding: [u8; 32], next_offset: usize) -> NativeVisibilityCursor {
        NativeVisibilityCursor {
            generation: self.generation,
            revision: self.revision,
            scope_binding: self.scope_binding,
            query_binding,
            next_offset,
        }
    }

    fn sanitize_scored(&self, results: &mut [ScoredResult]) -> SearchResult<()> {
        for result in results {
            if !self.allowed.contains(result.doc_id.as_str()) {
                return Err(invalid(
                    "visibility.results",
                    "ineligible-document",
                    "a visibility result must belong to the selected live source",
                ));
            }
            result.index = None;
        }
        Ok(())
    }

    fn sanitize_sharded(
        &self,
        results: Vec<NativeShardedResult>,
    ) -> SearchResult<Vec<ScoredResult>> {
        let mut out = Vec::with_capacity(results.len());
        for entry in results {
            let mut result = entry.result;
            if !self.allowed.contains(result.doc_id.as_str()) {
                return Err(invalid(
                    "visibility.results",
                    "ineligible-document",
                    "a sharded visibility result must belong to the selected live source",
                ));
            }
            result.index = None;
            out.push(result);
        }
        Ok(out)
    }

    fn prepare_phase(&self, phase: NativeShardedSearchPhase) -> SearchResult<NativeSearchPhase> {
        match phase {
            NativeShardedSearchPhase::Initial {
                results,
                candidates,
            } => Ok(NativeSearchPhase::Initial {
                results: self.sanitize_sharded(results)?,
                candidates,
            }),
            NativeShardedSearchPhase::Refined {
                results,
                candidates,
            } => Ok(NativeSearchPhase::Refined {
                results: self.sanitize_sharded(results)?,
                candidates,
            }),
            NativeShardedSearchPhase::Reranked {
                results,
                candidates,
                evaluated,
            } => Ok(NativeSearchPhase::Reranked {
                results: self.sanitize_sharded(results)?,
                candidates,
                evaluated,
            }),
            NativeShardedSearchPhase::RefinementFailed { error, .. }
            | NativeShardedSearchPhase::RerankFailed { error, .. } => Err(error),
        }
    }

    fn resolve_source_windows<'a>(
        &'a self,
        cx: &Cx,
        windows: &'a [NativeSourceWindow],
    ) -> SearchResult<Vec<NativeSourceWindowResult<'a>>> {
        NativeSourceWindow::validate_many(windows)?;
        let mut rows = Vec::with_capacity(windows.len());
        for window in windows {
            checkpoint(cx, "native_ann.sharded_visibility.source_window")?;
            rows.push(window.resolve(self.documents.get(window.doc_id()))?);
        }
        Ok(rows)
    }

    /// Fetch bounded content windows from the retained eligible source.
    ///
    /// # Errors
    /// Same rights, window, UTF-8, and aggregate response bounds as
    /// [`super::NativeVisibilityScope::source_windows`].
    pub async fn source_windows<'a>(
        &'a self,
        cx: &'a Cx,
        windows: &'a [NativeSourceWindow],
    ) -> SearchResult<Vec<NativeSourceWindowResult<'a>>> {
        self.require_current(cx).await?;
        let outcome = (|| {
            let rows = self.resolve_source_windows(cx, windows)?;
            NativeSourceWindow::encode_reply(&rows, false)?;
            Ok(rows)
        })();
        self.require_current(cx).await?;
        outcome
    }

    /// Fetch retained eligible source as one bounded JSON array with a newline.
    ///
    /// # Errors
    /// Same rights, window, UTF-8, and aggregate response bounds as
    /// [`super::NativeVisibilityScope::source_windows_json`].
    pub async fn source_windows_json(
        &self,
        cx: &Cx,
        windows: &[NativeSourceWindow],
        pretty: bool,
    ) -> SearchResult<Vec<u8>> {
        self.require_current(cx).await?;
        let outcome = self
            .resolve_source_windows(cx, windows)
            .and_then(|rows| NativeSourceWindow::encode_reply(&rows, pretty));
        self.require_current(cx).await?;
        outcome
    }

    /// Explain lexical BM25 scoring strictly within this scope's private
    /// eligible-only lexical publication.
    ///
    /// # Errors
    /// Refuses stale or unavailable rights before work and before delivery,
    /// cancellation, or lexical explanation failures.
    pub async fn explain_lexical_document(
        &self,
        cx: &Cx,
        text: &str,
        document_id: &str,
    ) -> SearchResult<Option<QuillScoreExplanation>> {
        self.require_current(cx).await?;
        let outcome = if !self.allowed.contains(document_id) {
            Ok(None)
        } else {
            let rendered = LexicalRead::query_text(&self.lexical, text);
            self.lexical
                .explain_document(cx, &rendered, document_id)
                .map_err(Into::into)
        };
        self.require_current(cx).await?;
        outcome
    }

    async fn lexical_all_uncached(
        &self,
        cx: &Cx,
        text: &str,
        k: usize,
    ) -> SearchResult<Vec<ScoredResult>> {
        let limit = k.min(self.allowed.len());
        if limit == 0 {
            checkpoint(cx, "native_ann.sharded_visibility.lexical_empty")?;
            return Ok(Vec::new());
        }
        let batch = immutable_candidates(cx, &self.lexical, text, limit).await?;
        let (mut results, context) = batch.into_parts();
        if results.len() > limit {
            return Err(invalid(
                "visibility.lexical",
                "overfull-response",
                "private lexical search exceeded requested limit",
            ));
        }
        let mut seen = BTreeSet::new();
        for hit in &results {
            if !hit.score.is_finite()
                || hit.lexical_score.map(f32::to_bits) != Some(hit.score.to_bits())
                || hit.source != ScoreSource::Lexical
                || !self.allowed.contains(hit.doc_id.as_str())
                || !seen.insert(hit.doc_id.as_str())
            {
                return Err(invalid(
                    "visibility.lexical",
                    "invalid-hit",
                    "private lexical search returned an invalid or ineligible hit",
                ));
            }
        }
        self.lexical
            .hydrate_candidates(cx, context.as_ref(), &mut results)
            .await?;
        self.sanitize_scored(&mut results)?;
        Ok(results)
    }

    /// Search the private eligible-only lexical corpus without a model.
    ///
    /// # Errors
    /// Refuses stale or unavailable rights before work and before delivery,
    /// cancellation, lexical failures, or an inconsistent eligible result.
    pub async fn search_lexical_text(
        &self,
        cx: &Cx,
        text: &str,
        k: usize,
    ) -> SearchResult<Vec<ScoredResult>> {
        self.require_current(cx).await?;
        let outcome = with_cancellation(
            cx,
            "native_ann.sharded_visibility.lexical",
            self.lexical_all_uncached(cx, text, k),
        )
        .await;
        self.require_current(cx).await?;
        outcome
    }

    /// Search one revocable page of the private eligible-only lexical corpus
    /// with exact eligible `total_count` and an opaque scope-bound cursor.
    ///
    /// # Errors
    /// Refuses stale or unavailable rights before work and before delivery,
    /// invalid/mismatched cursors, cancellation, or lexical failures.
    pub async fn search_lexical_page(
        &self,
        cx: &Cx,
        text: &str,
        page_size: usize,
        cursor: Option<&NativeVisibilityCursor>,
    ) -> SearchResult<NativeVisibilityPage> {
        self.require_current(cx).await?;
        let query_binding = compute_query_binding("lexical", text, &[], None, false, None);
        let offset = self.cursor_offset(cursor, query_binding)?;
        let outcome = with_cancellation(cx, "native_ann.sharded_visibility.lexical_page", async {
            let (mut results, total_count) = execute_lexical_page(
                cx,
                &self.lexical,
                self.allowed.as_ref(),
                text,
                page_size,
                offset,
                || self.lexical_all_uncached(cx, text, self.allowed.len()),
            )
            .await?;
            self.sanitize_scored(&mut results)?;
            let next_offset = offset.saturating_add(results.len());
            let next_cursor = (page_size > 0
                && u64::try_from(next_offset).is_ok_and(|next| next < total_count))
            .then(|| self.make_cursor(query_binding, next_offset));
            Ok(NativeVisibilityPage {
                results,
                total_count,
                offset,
                next_cursor,
            })
        })
        .await;
        self.require_current(cx).await?;
        outcome
    }

    fn stream<'a>(
        &'a self,
        cx: &'a Cx,
        inner: NativeShardedProgressiveSearch<'a>,
    ) -> NativeShardedVisibilitySearch<'a> {
        NativeShardedVisibilitySearch {
            scope: self,
            cx,
            inner,
            started: false,
            finished: false,
        }
    }

    /// Prepare a revocable fast-only or quality-only hybrid query across exact shards.
    ///
    /// # Errors
    /// Refuses stale or unavailable rights, cancellation, absent tiers, or
    /// producer identity mismatches.
    #[allow(clippy::too_many_arguments)]
    pub async fn search_tier_progressive<'a>(
        &'a self,
        cx: &'a Cx,
        tier: EmbedderTierTag,
        embedder: &'a dyn Embedder,
        text: &'a str,
        k: usize,
        pool: Option<BlockingPoolHandle>,
    ) -> SearchResult<NativeShardedVisibilitySearch<'a>> {
        self.require_current(cx).await?;
        let inner: SearchResult<_> = (|| {
            let (shards, quality_primary) = match tier {
                EmbedderTierTag::Fast => (&self.fast, false),
                EmbedderTierTag::Quality => {
                    let shards = self.quality.as_ref().ok_or_else(|| {
                        invalid(
                            "visibility.shards.quality",
                            "absent",
                            "quality shard inventory was not configured",
                        )
                    })?;
                    (shards, true)
                }
            };
            let k = k.min(self.allowed.len());
            let query = match pool {
                Some(pool) => shards.search_hybrid_progressive_with_pool(
                    cx,
                    embedder,
                    None,
                    &self.lexical,
                    text,
                    k,
                    pool,
                )?,
                None => {
                    shards.search_hybrid_progressive(cx, embedder, None, &self.lexical, text, k)?
                }
            };
            let query = if quality_primary {
                query.with_quality_primary()
            } else {
                query
            };
            query.with_allowed_documents_arc(Arc::clone(&self.allowed))
        })();
        self.require_current(cx).await?;
        Ok(self.stream(cx, inner?))
    }

    /// Prepare a revocable full progressive fast+quality query across exact shards.
    ///
    /// # Errors
    /// Refuses stale or unavailable rights, cancellation, absent quality tier,
    /// or producer identity mismatches.
    #[allow(clippy::too_many_arguments)]
    pub async fn search_progressive_with_quality<'a>(
        &'a self,
        cx: &'a Cx,
        fast: &'a dyn Embedder,
        quality: &'a dyn Embedder,
        text: &'a str,
        k: usize,
        pool: Option<BlockingPoolHandle>,
    ) -> SearchResult<NativeShardedVisibilitySearch<'a>> {
        self.require_current(cx).await?;
        let inner: SearchResult<_> = (|| {
            let quality_shards = self.quality.as_ref().ok_or_else(|| {
                invalid(
                    "visibility.shards.quality",
                    "absent",
                    "quality shard inventory was not configured",
                )
            })?;
            let k = k.min(self.allowed.len());
            let query = match pool {
                Some(pool) => self.fast.search_hybrid_progressive_with_pool(
                    cx,
                    fast,
                    Some((quality_shards, quality)),
                    &self.lexical,
                    text,
                    k,
                    pool,
                )?,
                None => self.fast.search_hybrid_progressive(
                    cx,
                    fast,
                    Some((quality_shards, quality)),
                    &self.lexical,
                    text,
                    k,
                )?,
            };
            query.with_allowed_documents_arc(Arc::clone(&self.allowed))
        })();
        self.require_current(cx).await?;
        Ok(self.stream(cx, inner?))
    }

    /// Execute one revocable page of a fast-only or quality-only hybrid query
    /// across exact shards, with optional eligible-only reranking.
    ///
    /// # Errors
    /// Refuses stale or unavailable rights, invalid/mismatched cursors,
    /// cancellation, absent tiers, or query failures.
    #[allow(clippy::too_many_arguments)]
    pub async fn search_tier_page(
        &self,
        cx: &Cx,
        tier: EmbedderTierTag,
        embedder: &dyn Embedder,
        text: &str,
        page_size: usize,
        cursor: Option<&NativeVisibilityCursor>,
        options: NativeVisibilityPageOptions<'_>,
    ) -> SearchResult<NativeVisibilityPage> {
        self.require_current(cx).await?;
        let identity = embedder.identity()?;
        let lane = match tier {
            EmbedderTierTag::Fast => "sharded:tier:fast",
            EmbedderTierTag::Quality => "sharded:tier:quality",
        };
        let producer_fp = identity.producer.fingerprint();
        let query_binding = compute_query_binding(
            lane,
            text,
            &[producer_fp.as_str()],
            options
                .reranker
                .map(|(reranker, top_k)| (reranker.id(), top_k)),
            options.explanations,
            options.candidate_multiplier,
        );
        let offset = self.cursor_offset(cursor, query_binding)?;
        let limit = if page_size == 0 {
            0
        } else {
            self.allowed.len()
        };
        let stream = self
            .search_tier_progressive(cx, tier, embedder, text, limit, options.pool)
            .await?;
        self.finish_progressive_page(
            cx,
            stream,
            page_size,
            offset,
            query_binding,
            options.reranker,
            options.explanations,
            options.candidate_multiplier,
        )
        .await
    }

    /// Execute one revocable page of full progressive fast+quality retrieval
    /// across exact shards, with optional eligible-only reranking.
    ///
    /// # Errors
    /// Refuses stale or unavailable rights, invalid/mismatched cursors,
    /// cancellation, absent quality tier, or query failures.
    #[allow(clippy::too_many_arguments)]
    pub async fn search_progressive_with_quality_page(
        &self,
        cx: &Cx,
        fast: &dyn Embedder,
        quality: &dyn Embedder,
        text: &str,
        page_size: usize,
        cursor: Option<&NativeVisibilityCursor>,
        options: NativeVisibilityPageOptions<'_>,
    ) -> SearchResult<NativeVisibilityPage> {
        self.require_current(cx).await?;
        let fast_id = fast.identity()?;
        let quality_id = quality.identity()?;
        let fast_fp = fast_id.producer.fingerprint();
        let quality_fp = quality_id.producer.fingerprint();
        let query_binding = compute_query_binding(
            "sharded:progressive:full",
            text,
            &[fast_fp.as_str(), quality_fp.as_str()],
            options
                .reranker
                .map(|(reranker, top_k)| (reranker.id(), top_k)),
            options.explanations,
            options.candidate_multiplier,
        );
        let offset = self.cursor_offset(cursor, query_binding)?;
        let limit = if page_size == 0 {
            0
        } else {
            self.allowed.len()
        };
        let stream = self
            .search_progressive_with_quality(cx, fast, quality, text, limit, options.pool)
            .await?;
        self.finish_progressive_page(
            cx,
            stream,
            page_size,
            offset,
            query_binding,
            options.reranker,
            options.explanations,
            options.candidate_multiplier,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn finish_progressive_page<'a>(
        &self,
        cx: &Cx,
        mut stream: NativeShardedVisibilitySearch<'a>,
        page_size: usize,
        offset: usize,
        query_binding: [u8; 32],
        reranker: Option<(&'a dyn Reranker, usize)>,
        explanations: bool,
        candidate_multiplier: Option<usize>,
    ) -> SearchResult<NativeVisibilityPage> {
        if explanations {
            return Err(invalid(
                "visibility.sharded.explanations",
                "unsupported",
                "sharded progressive visibility queries do not support retrieval explanations",
            ));
        }
        if let Some(multiplier) = candidate_multiplier {
            stream = stream.with_candidate_multiplier(multiplier)?;
        }
        if let Some((reranker, top_k)) = reranker {
            stream = stream.with_reranker(reranker, top_k)?;
        }
        let all = stream.collect().await?;
        self.require_current(cx).await?;
        let total_count = u64::try_from(all.len()).unwrap_or(u64::MAX);
        let mut results: Vec<ScoredResult> = if page_size == 0 || offset >= all.len() {
            Vec::new()
        } else {
            all.into_iter().skip(offset).take(page_size).collect()
        };
        self.sanitize_scored(&mut results)?;
        let next_offset = offset.saturating_add(results.len());
        let next_cursor = (page_size > 0
            && u64::try_from(next_offset).is_ok_and(|next| next < total_count))
        .then(|| self.make_cursor(query_binding, next_offset));
        Ok(NativeVisibilityPage {
            results,
            total_count,
            offset,
            next_cursor,
        })
    }
}

/// Lazy sharded progressive visibility stream whose every phase revalidates
/// current rights and strips physical shard/row coordinates.
pub struct NativeShardedVisibilitySearch<'a> {
    scope: &'a NativeShardedVisibilityScope,
    cx: &'a Cx,
    inner: NativeShardedProgressiveSearch<'a>,
    started: bool,
    finished: bool,
}

impl<'a> NativeShardedVisibilitySearch<'a> {
    /// Attach lazy reranking using only this scope's retained eligible text.
    ///
    /// # Errors
    /// Refuses invalid reranking configuration or changes after execution starts.
    pub fn with_reranker(mut self, reranker: &'a dyn Reranker, top_k: usize) -> SearchResult<Self> {
        self.inner = self
            .inner
            .with_reranker(reranker, self.scope.text.as_ref(), top_k)?;
        Ok(self)
    }

    /// Set the candidate budget multiplier before executing the query.
    ///
    /// # Errors
    /// Refuses invalid multipliers or changes after execution starts.
    pub fn with_candidate_multiplier(mut self, multiplier: usize) -> SearchResult<Self> {
        self.inner = self.inner.with_candidate_multiplier(multiplier)?;
        Ok(self)
    }

    /// Whether the stream has completed or become permanently terminal.
    #[must_use]
    pub const fn is_finished(&self) -> bool {
        self.finished
    }

    /// Execute one phase only while the scope's revision remains current.
    ///
    /// # Errors
    /// Refuses stale/unavailable rights, cancellation, and sharded query failures.
    pub async fn next_phase(&mut self) -> SearchResult<Option<NativeSearchPhase>> {
        if self.finished {
            return Ok(None);
        }
        self.started = true;
        self.finished = true;
        self.scope.require_current(self.cx).await?;
        let outcome = with_cancellation(
            self.cx,
            "native_ann.sharded_visibility.phase",
            self.inner.next_phase(),
        )
        .await
        .and_then(|phase| {
            phase
                .map(|phase| self.scope.prepare_phase(phase))
                .transpose()
        });
        self.scope.require_current(self.cx).await?;
        let phase = outcome?;
        self.finished = phase.is_none() || self.inner.is_finished();
        Ok(phase)
    }

    /// Return the final successful page after all guarded phases complete.
    ///
    /// # Errors
    /// Refuses an already-started stream and propagates any phase failure.
    pub async fn collect(mut self) -> SearchResult<Vec<ScoredResult>> {
        if self.started {
            return Err(invalid(
                "visibility.collect",
                "already-started",
                "collect requires an unstarted visibility query",
            ));
        }
        let mut results = Vec::new();
        while let Some(phase) = self.next_phase().await? {
            match phase {
                NativeSearchPhase::Initial { results: next, .. }
                | NativeSearchPhase::Refined { results: next, .. }
                | NativeSearchPhase::Reranked { results: next, .. } => results = next,
                NativeSearchPhase::RefinementFailed { error, .. }
                | NativeSearchPhase::RerankFailed { error, .. } => return Err(error),
            }
        }
        Ok(results)
    }
}
