//! Revocable, eligible-only search over an already admitted native generation.
//!
//! A visibility scope builds a private lexical publication from the selected
//! live source documents. BM25 statistics, lexical ranking and hydration use
//! only that publication. Both vector tiers use the original retained FSVI
//! owners with exact retrieval, testing membership before each dot product.
//! The original generation's complete artifact admission remains in force.
//!
//! The caller supplies authorization: the revision must bind the principal,
//! current rights and the supplied membership. The revision provider must
//! change its answer when those rights change and fail when it cannot establish
//! current rights. A generation receipt alone does not authorize document IDs.
//! Every query, source fetch and delivered phase checks that this revision is
//! still current.
//!
//! Given identical admitted topology, eligible source, retained vectors and query producers,
//! excluded documents cannot change the lexical statistics or candidate scores
//! and rankings of this scope. Vector row coordinates are not exported. This
//! contract does not hide execution time or memory use, make model training
//! independent of excluded documents, or retract previously delivered results.
//! There is no shared result cache or unguarded source-reader escape hatch.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use asupersync::runtime::blocking_pool::BlockingPoolHandle;
use frankensearch_core::generation::EmbedderTierTag;
use frankensearch_core::with_cancellation;
use frankensearch_quill::{QuillConfig, QuillIndex, QuillSearchSession};

use crate::native_ann::{
    NativeGenerationSnapshot, NativeProgressiveSearch, NativeSearchPhase, NativeSourceWindow,
    NativeSourceWindowResult, checkpoint, invalid,
};
use crate::{
    Cx, Embedder, IndexableDocument, LexicalRead, LexicalWrite, Reranker, ScoredResult,
    SearchFuture, SearchResult,
};

type VisibilityText = dyn Fn(&str) -> Option<String> + Send + Sync;

/// Opaque caller-owned revision of a principal's rights and selected membership.
///
/// This value is compared for equality, never interpreted as a timestamp or
/// authentication token. A caller must not reuse it for different rights or a
/// different principal, and must invalidate it when those rights change.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct NativeVisibilityRevision([u8; 32]);

impl NativeVisibilityRevision {
    /// Wrap an application-defined revision without exposing its contents.
    #[must_use]
    pub const fn new(revision: [u8; 32]) -> Self {
        Self(revision)
    }
}

/// The application's current authorization revision for this scope's principal.
///
/// The provider is trusted application input. It must bind the same principal,
/// rights and membership as the revision supplied to `visibility_scope`, and
/// fail when current authorization cannot be established. Calls are raced with
/// cancellation, including providers that do not poll the supplied context.
/// Provider failures, including cancellation of the provider's own work, become
/// a bounded unavailable-revision error. Their messages are not returned to
/// search callers. Cancellation of the supplied `Cx` remains a cancellation.
pub trait NativeVisibilityRevisionProvider: Send + Sync {
    /// Resolve the current revision, or fail closed when it is unavailable.
    fn current_revision<'a>(&'a self, cx: &'a Cx) -> SearchFuture<'a, NativeVisibilityRevision>;
}

/// An immutable eligible corpus with current-rights checks on every query.
///
/// Construction retains an exact view of the admitted generation and a private
/// immutable Quill publication containing only selected live source documents.
/// An ID absent from that retained generation contributes no document. Source
/// selection precedes body hydration and the source-byte budget applies only to
/// selected documents. It is not a bound on the private index's memory use.
///
/// This type intentionally exposes neither its underlying generation nor raw
/// source or lexical readers. Its revision provider remains authoritative even
/// after the generation is superseded. Construct a new scope for changed rights.
pub struct NativeVisibilityScope {
    snapshot: Arc<NativeGenerationSnapshot>,
    lexical: QuillSearchSession,
    allowed: Arc<BTreeSet<String>>,
    documents: Arc<BTreeMap<String, IndexableDocument>>,
    text: Box<VisibilityText>,
    revision: NativeVisibilityRevision,
    provider: Arc<dyn NativeVisibilityRevisionProvider>,
}

impl NativeGenerationSnapshot {
    /// Build an eligible-only search corpus under a current authorization revision.
    ///
    /// Only the selected live documents are hydrated, in deterministic ID order.
    /// `max_source_bytes` bounds their serialized stored fields, including IDs,
    /// titles and metadata. Excluded bodies do not consume this allowance. The
    /// private lexical writer is dropped after its immutable reader is pinned.
    /// Building that reader is proportional to eligible source size; provide an
    /// appropriate execution lane for this construction work.
    ///
    /// # Errors
    /// Refuses stale or unavailable rights before reading source and before
    /// returning the scope, cancellation, source-budget exhaustion, invalid
    /// retained source and private lexical-index construction failures.
    pub async fn visibility_scope(
        self: &Arc<Self>,
        cx: &Cx,
        allowed_ids: &BTreeSet<String>,
        revision: NativeVisibilityRevision,
        provider: Arc<dyn NativeVisibilityRevisionProvider>,
        max_source_bytes: usize,
    ) -> SearchResult<NativeVisibilityScope> {
        require_current(cx, revision, provider.as_ref()).await?;
        let prepared: SearchResult<_> = async {
            let source = self.scope_readers().scope_documents(
                cx,
                Some(allowed_ids),
                None,
                max_source_bytes,
            )?;
            let mut documents = BTreeMap::<String, IndexableDocument>::new();
            for document in source {
                checkpoint(cx, "native_ann.visibility.source")?;
                if !allowed_ids.contains(&document.id)
                    || documents.insert(document.id.clone(), document).is_some()
                {
                    return Err(invalid(
                        "visibility.source",
                        "invalid-membership",
                        "selected source must contain unique eligible live document IDs",
                    ));
                }
            }
            let index = QuillIndex::in_memory(QuillConfig {
                deterministic_ingest: true,
                max_ingest_shards: 1,
                ..QuillConfig::default()
            })?;
            // Native generations feed Quill in FSVI (hash, ID) order. Quill
            // uses those ordinals to break ties, including at the k boundary.
            // Derive that order solely from eligible IDs. The stable sort
            // preserves the BTreeMap's exact ID order on hash collisions.
            let mut ordered: Vec<_> = documents.values().collect();
            ordered.sort_by_cached_key(|doc| frankensearch_core::fnv1a_hash(doc.id.as_bytes()));
            for document in ordered {
                checkpoint(cx, "native_ann.visibility.lexical")?;
                LexicalWrite::index_document(&index, cx, document).await?;
            }
            LexicalWrite::commit(&index, cx).await?;
            let lexical = index.pin_search(cx)?.with_serial_queries();
            if LexicalRead::doc_count(&lexical)? != documents.len() {
                return Err(invalid(
                    "visibility.lexical",
                    "document-count-mismatch",
                    "private lexical publication must contain exactly the eligible source",
                ));
            }
            let allowed = Arc::new(documents.keys().cloned().collect());
            let documents = Arc::new(documents);
            let rerank_documents = Arc::clone(&documents);
            let text: Box<VisibilityText> = Box::new(move |id: &str| {
                rerank_documents
                    .get(id)
                    .map(|document| document.content.clone())
            });
            let snapshot = Arc::new(self.with_exact_retrieval(cx)?);
            Ok((snapshot, lexical, allowed, documents, text))
        }
        .await;
        // Revalidate even when construction failed: source diagnostics must not
        // take precedence over rights that changed during that construction.
        require_current(cx, revision, provider.as_ref()).await?;
        let (snapshot, lexical, allowed, documents, text) = prepared?;
        Ok(NativeVisibilityScope {
            snapshot,
            lexical,
            allowed,
            documents,
            text,
            revision,
            provider,
        })
    }
}

impl NativeVisibilityScope {
    async fn require_current(&self, cx: &Cx) -> SearchResult<()> {
        require_current(cx, self.revision, self.provider.as_ref()).await
    }

    fn resolve_source_windows<'a>(
        &'a self,
        cx: &Cx,
        windows: &'a [NativeSourceWindow],
    ) -> SearchResult<Vec<NativeSourceWindowResult<'a>>> {
        NativeSourceWindow::validate_many(windows)?;
        let mut rows = Vec::with_capacity(windows.len());
        for window in windows {
            checkpoint(cx, "native_ann.visibility.source_window")?;
            rows.push(window.resolve(self.documents.get(window.doc_id()))?);
        }
        Ok(rows)
    }

    /// Fetch bounded content windows from the retained eligible source.
    ///
    /// Each result borrows only the requested content slice and optional display
    /// fields. Input order and duplicate requests are preserved. Excluded,
    /// absent and deleted IDs all return `Unavailable`, without consulting
    /// their source or validating their offsets against a hidden document.
    /// No source pathname, model or mutable generation head is consulted.
    ///
    /// The shared [`NativeSourceWindow`] limits apply: at most 32 requests,
    /// at most 64 KiB of content per window, and at most 1 MiB for the compact
    /// JSON array including its newline. Complete titles and metadata are
    /// included only when requested and consume that aggregate encoded limit.
    /// A host adding its own wire envelope must bound that complete envelope
    /// separately. Use [`Self::source_windows_json`] to receive already bounded
    /// JSON bytes. Previously delivered source cannot be retracted.
    ///
    /// # Errors
    /// Refuses stale or unavailable rights before any source lookup and after
    /// preparing the complete response, including on lookup or encoding errors.
    /// Also refuses cancellation, invalid window values or UTF-8 offsets, and
    /// aggregate encoded-response overflow. No partial collection is returned.
    pub async fn source_windows<'a>(
        &'a self,
        cx: &Cx,
        windows: &'a [NativeSourceWindow],
    ) -> SearchResult<Vec<NativeSourceWindowResult<'a>>> {
        self.require_current(cx).await?;
        let outcome = (|| {
            let rows = self.resolve_source_windows(cx, windows)?;
            // Bound metadata and repeated rows as well as body slices before
            // returning borrowed values that a host could otherwise expand.
            NativeSourceWindow::encode_reply(&rows, false)?;
            Ok(rows)
        })();
        self.require_current(cx).await?;
        outcome
    }

    /// Fetch retained eligible source as one bounded JSON array with a newline.
    ///
    /// This has the same selection, ordering, UTF-8 and metadata semantics as
    /// [`Self::source_windows`]. The complete requested representation, including
    /// pretty-print expansion when `pretty` is true, must fit the shared 1 MiB
    /// response limit. Encoding completes before the final rights check; no
    /// response bytes or rendering callbacks are released before that check.
    ///
    /// # Errors
    /// Refuses stale or unavailable rights, cancellation, invalid windows or
    /// encoding overflow as for [`Self::source_windows`]. Failures release no
    /// partial response, and a final rights failure takes precedence over a
    /// window or encoding failure.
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

    fn prepare_results(&self, results: &mut [ScoredResult]) -> SearchResult<()> {
        for result in results {
            if !self.allowed.contains(result.doc_id.as_str()) {
                return Err(invalid(
                    "visibility.results",
                    "ineligible-document",
                    "a visibility result must belong to the selected live source",
                ));
            }
            // Full-corpus physical row offsets can reveal excluded insertion
            // structure even when every returned score and document is eligible.
            result.index = None;
        }
        Ok(())
    }

    fn prepare_phase(&self, phase: NativeSearchPhase) -> SearchResult<NativeSearchPhase> {
        match phase {
            NativeSearchPhase::Initial {
                mut results,
                candidates,
            } => {
                self.prepare_results(&mut results)?;
                Ok(NativeSearchPhase::Initial {
                    results,
                    candidates,
                })
            }
            NativeSearchPhase::Refined {
                mut results,
                candidates,
            } => {
                self.prepare_results(&mut results)?;
                Ok(NativeSearchPhase::Refined {
                    results,
                    candidates,
                })
            }
            NativeSearchPhase::Reranked {
                mut results,
                candidates,
                evaluated,
            } => {
                self.prepare_results(&mut results)?;
                Ok(NativeSearchPhase::Reranked {
                    results,
                    candidates,
                    evaluated,
                })
            }
            NativeSearchPhase::RefinementFailed { error, .. }
            | NativeSearchPhase::RerankFailed { error, .. } => Err(error),
        }
    }

    fn stream<'a>(
        &'a self,
        cx: &'a Cx,
        inner: NativeProgressiveSearch<'a>,
    ) -> NativeVisibilitySearch<'a> {
        NativeVisibilitySearch {
            scope: self,
            cx,
            inner,
            started: false,
            finished: false,
        }
    }

    /// Search the private eligible-only lexical corpus without a model.
    ///
    /// # Errors
    /// Refuses stale or unavailable rights before work and before delivery,
    /// cancellation, lexical failures or an inconsistent eligible result.
    pub async fn search_lexical_text(
        &self,
        cx: &Cx,
        text: &str,
        k: usize,
    ) -> SearchResult<Vec<ScoredResult>> {
        self.require_current(cx).await?;
        let outcome = with_cancellation(cx, "native_ann.visibility.lexical", async {
            self.snapshot
                .scoped_lexical_text(cx, &self.lexical, text, k.min(self.allowed.len()))
                .await
        })
        .await
        .and_then(|mut results| {
            self.prepare_results(&mut results)?;
            Ok(results)
        });
        self.require_current(cx).await?;
        outcome
    }

    /// Prepare an explicitly selected fast-only or quality-only hybrid query.
    ///
    /// Both candidate retrieval and BM25 statistics are restricted to eligible
    /// documents. No model inference starts until `next_phase` is polled. A
    /// supplied pool is the caller's pool; no runtime or worker pool is created.
    ///
    /// # Errors
    /// Refuses stale or unavailable rights, cancellation, an absent tier or a
    /// query producer incompatible with the admitted retained vector identity.
    #[allow(clippy::too_many_arguments)]
    pub async fn search_tier_progressive<'a>(
        &'a self,
        cx: &'a Cx,
        tier: EmbedderTierTag,
        embedder: &'a dyn Embedder,
        text: &'a str,
        k: usize,
        pool: Option<BlockingPoolHandle>,
    ) -> SearchResult<NativeVisibilitySearch<'a>> {
        self.require_current(cx).await?;
        let inner: SearchResult<_> = (|| {
            crate::native_ann::generation::require_query_tier(self.snapshot.topology(), tier)?;
            let allowed = Arc::clone(&self.allowed);
            match (tier, pool) {
                (EmbedderTierTag::Fast, None) => {
                    self.snapshot
                        .scoped_progressive(cx, embedder, &self.lexical, text, k, allowed)
                }
                (EmbedderTierTag::Quality, None) => self.snapshot.scoped_quality_progressive(
                    cx,
                    embedder,
                    &self.lexical,
                    text,
                    k,
                    allowed,
                ),
                (_, Some(pool)) => self.snapshot.scoped_progressive_on_pool(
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
            }
        })();
        self.require_current(cx).await?;
        Ok(self.stream(cx, inner?))
    }

    /// Prepare full progressive fast and quality retrieval from the private corpus.
    ///
    /// # Errors
    /// Has the rights and identity failures of `search_tier_progressive`, and
    /// requires the retained generation's complete progressive topology.
    #[allow(clippy::too_many_arguments)]
    pub async fn search_progressive_with_quality<'a>(
        &'a self,
        cx: &'a Cx,
        fast: &'a dyn Embedder,
        quality: &'a dyn Embedder,
        text: &'a str,
        k: usize,
        pool: Option<BlockingPoolHandle>,
    ) -> SearchResult<NativeVisibilitySearch<'a>> {
        self.require_current(cx).await?;
        let allowed = Arc::clone(&self.allowed);
        let inner = match pool {
            Some(pool) => self.snapshot.scoped_progressive_on_pool(
                cx,
                fast,
                Some(quality),
                false,
                &self.lexical,
                text,
                k,
                allowed,
                pool,
            ),
            None => self.snapshot.scoped_progressive_with_quality(
                cx,
                fast,
                quality,
                &self.lexical,
                text,
                k,
                allowed,
            ),
        };
        self.require_current(cx).await?;
        Ok(self.stream(cx, inner?))
    }

    /// Prepare explicit progressive retrieval with incomplete quality coverage.
    ///
    /// Missing quality rows retain the native partial-quality scoring policy.
    /// Membership is checked before scoring every present row in both tiers.
    ///
    /// # Errors
    /// Has the rights and identity failures of `search_tier_progressive`, and
    /// requires an explicitly admitted partial-quality generation.
    #[allow(clippy::too_many_arguments)]
    pub async fn search_progressive_with_partial_quality<'a>(
        &'a self,
        cx: &'a Cx,
        fast: &'a dyn Embedder,
        quality: &'a dyn Embedder,
        text: &'a str,
        k: usize,
        pool: Option<BlockingPoolHandle>,
    ) -> SearchResult<NativeVisibilitySearch<'a>> {
        self.require_current(cx).await?;
        let inner = self.snapshot.scoped_partial_quality_progressive(
            cx,
            fast,
            quality,
            &self.lexical,
            text,
            k,
            Arc::clone(&self.allowed),
            pool,
        );
        self.require_current(cx).await?;
        Ok(self.stream(cx, inner?))
    }
}

/// A lazy progressive query whose every phase revalidates current rights.
///
/// Cancellation, provider failure, stale rights, query failure or dropping a
/// polled `next_phase` future makes this stream permanently terminal. Failed
/// quality refinement and reranking return errors; they never release a saved
/// earlier page as a fallback. A completed earlier page cannot be retracted.
pub struct NativeVisibilitySearch<'a> {
    scope: &'a NativeVisibilityScope,
    cx: &'a Cx,
    inner: NativeProgressiveSearch<'a>,
    started: bool,
    finished: bool,
}

impl<'a> NativeVisibilitySearch<'a> {
    /// Attach lazy reranking using only this scope's retained eligible text.
    ///
    /// # Errors
    /// Refuses invalid reranking configuration or changes after query execution.
    pub fn with_reranker(mut self, reranker: &'a dyn Reranker, top_k: usize) -> SearchResult<Self> {
        self.inner = self
            .inner
            .with_reranker(reranker, self.scope.text.as_ref(), top_k)?;
        Ok(self)
    }

    /// Include native score explanations computed from eligible candidates.
    ///
    /// # Errors
    /// Refuses configuration changes after query execution has started.
    pub fn with_explanations(mut self, enabled: bool) -> SearchResult<Self> {
        self.inner = self.inner.with_explanations(enabled)?;
        Ok(self)
    }

    /// Set the candidate budget multiplier before executing the query.
    ///
    /// # Errors
    /// Refuses invalid multipliers or changes after query execution has started.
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
    /// The stream is marked terminal before the first authorization await, so
    /// dropping a pending revision lookup cannot leave a retryable query. The
    /// postcheck runs even when inner refinement or reranking failed.
    ///
    /// # Errors
    /// Refuses stale/unavailable rights, cancellation and native query failures.
    /// No results or fallback page accompany an error.
    pub async fn next_phase(&mut self) -> SearchResult<Option<NativeSearchPhase>> {
        if self.finished {
            return Ok(None);
        }
        self.started = true;
        self.finished = true;
        self.scope.require_current(self.cx).await?;
        let outcome = with_cancellation(
            self.cx,
            "native_ann.visibility.phase",
            self.inner.next_phase(),
        )
        .await
        .and_then(|phase| {
            phase
                .map(|phase| self.scope.prepare_phase(phase))
                .transpose()
        });
        // Sanitize winners and process inner failures before the last rights
        // check. Neither a fallback page nor an obsolete error bypasses it.
        self.scope.require_current(self.cx).await?;
        let phase = outcome?;
        self.finished = phase.is_none() || self.inner.is_finished();
        Ok(phase)
    }

    /// Return the final successful page after all guarded phases complete.
    ///
    /// # Errors
    /// Refuses an already-started stream. Propagates any phase failure without
    /// returning an earlier successful page.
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

async fn require_current(
    cx: &Cx,
    expected: NativeVisibilityRevision,
    provider: &dyn NativeVisibilityRevisionProvider,
) -> SearchResult<()> {
    checkpoint(cx, "native_ann.visibility.revision")?;
    // Treat the provider's result as data so its error payload cannot impersonate
    // a cancellation error produced by the caller's own context.
    let outcome = with_cancellation(cx, "native_ann.visibility.revision", async {
        Ok(provider.current_revision(cx).await)
    })
    .await?;
    checkpoint(cx, "native_ann.visibility.revision_complete")?;
    let revision = outcome.map_err(|_| {
        invalid(
            "visibility.revision",
            "unavailable",
            "current authorization revision is unavailable",
        )
    })?;
    if revision != expected {
        return Err(invalid(
            "visibility.revision",
            "stale",
            "the visibility scope's authorization revision is no longer current",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SearchError;
    use std::future::{Future, pending};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::task::{Context, Poll, Wake, Waker};

    const REVISION: NativeVisibilityRevision = NativeVisibilityRevision::new([0x42; 32]);
    const PROVIDER_SECRET: &str = "private-authorization-provider-detail";

    #[derive(Clone, Copy)]
    enum Reply {
        Revision(NativeVisibilityRevision),
        Failure,
        ProviderCancelled,
    }

    struct StaticRevision {
        reply: Reply,
        calls: AtomicUsize,
    }

    impl StaticRevision {
        fn new(reply: Reply) -> Self {
            Self {
                reply,
                calls: AtomicUsize::new(0),
            }
        }
    }

    impl NativeVisibilityRevisionProvider for StaticRevision {
        fn current_revision<'a>(&'a self, _: &'a Cx) -> SearchFuture<'a, NativeVisibilityRevision> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Box::pin(async move {
                match self.reply {
                    Reply::Revision(revision) => Ok(revision),
                    Reply::Failure => Err(invalid(
                        "test.visibility_provider",
                        PROVIDER_SECRET,
                        PROVIDER_SECRET,
                    )),
                    Reply::ProviderCancelled => Err(SearchError::Cancelled {
                        phase: PROVIDER_SECRET.to_owned(),
                        reason: PROVIDER_SECRET.to_owned(),
                    }),
                }
            })
        }
    }

    fn assert_revision_error(error: &SearchError, expected_value: &str) {
        assert!(matches!(
            error,
            SearchError::InvalidConfig { field, value, .. }
                if field == "native_ann.visibility.revision" && value == expected_value
        ));
    }

    #[test]
    fn revision_requires_the_exact_current_value() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let current = StaticRevision::new(Reply::Revision(REVISION));
            require_current(&cx, REVISION, &current).await.unwrap();
            assert_eq!(current.calls.load(Ordering::SeqCst), 1);

            let stale =
                StaticRevision::new(Reply::Revision(NativeVisibilityRevision::new([0x43; 32])));
            let error = require_current(&cx, REVISION, &stale).await.unwrap_err();
            assert_revision_error(&error, "stale");
            assert_eq!(stale.calls.load(Ordering::SeqCst), 1);
        });
    }

    #[test]
    fn revision_provider_errors_and_provider_cancellation_are_bounded_unavailable() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            for reply in [Reply::Failure, Reply::ProviderCancelled] {
                let provider = StaticRevision::new(reply);
                let error = require_current(&cx, REVISION, &provider).await.unwrap_err();
                assert_revision_error(&error, "unavailable");
                assert!(!error.to_string().contains(PROVIDER_SECRET));
                assert_eq!(provider.calls.load(Ordering::SeqCst), 1);
                assert!(!cx.is_cancel_requested());
            }
        });
    }

    #[derive(Default)]
    struct ParkedRevision {
        entered: AtomicUsize,
        dropped: AtomicUsize,
    }

    struct DropCount<'a>(&'a AtomicUsize);

    impl Drop for DropCount<'_> {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    impl NativeVisibilityRevisionProvider for ParkedRevision {
        fn current_revision<'a>(&'a self, _: &'a Cx) -> SearchFuture<'a, NativeVisibilityRevision> {
            Box::pin(async move {
                self.entered.fetch_add(1, Ordering::SeqCst);
                let _drop = DropCount(&self.dropped);
                pending().await
            })
        }
    }

    #[derive(Default)]
    struct WakeCount(AtomicUsize);

    impl Wake for WakeCount {
        fn wake(self: Arc<Self>) {
            self.wake_by_ref();
        }

        fn wake_by_ref(self: &Arc<Self>) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    #[test]
    fn pending_revision_wakes_on_caller_cancellation_and_drops_uncooperative_provider() {
        let cx = Cx::for_testing();
        let provider = ParkedRevision::default();
        let counter = Arc::new(WakeCount::default());
        let waker = Waker::from(Arc::clone(&counter));
        let mut task = Context::from_waker(&waker);
        let mut lookup = Box::pin(require_current(&cx, REVISION, &provider));

        assert!(lookup.as_mut().poll(&mut task).is_pending());
        assert_eq!(provider.entered.load(Ordering::SeqCst), 1);
        let wakes_before_cancel = counter.0.load(Ordering::SeqCst);
        cx.cancel_fast(asupersync::CancelKind::User);
        // Check the wake before repolling: polling manually must not conceal a
        // missing cancellation wake registration around a parked provider.
        assert!(counter.0.load(Ordering::SeqCst) > wakes_before_cancel);
        assert!(matches!(
            lookup.as_mut().poll(&mut task),
            Poll::Ready(Err(SearchError::Cancelled { .. }))
        ));
        assert_eq!(provider.dropped.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn already_cancelled_revision_check_does_not_invoke_the_provider() {
        let cx = Cx::for_testing();
        let provider = StaticRevision::new(Reply::Revision(REVISION));
        cx.set_cancel_requested(true);
        let mut task = Context::from_waker(Waker::noop());
        let mut lookup = Box::pin(require_current(&cx, REVISION, &provider));
        assert!(matches!(
            lookup.as_mut().poll(&mut task),
            Poll::Ready(Err(SearchError::Cancelled { .. }))
        ));
        assert_eq!(provider.calls.load(Ordering::SeqCst), 0);
    }
}
