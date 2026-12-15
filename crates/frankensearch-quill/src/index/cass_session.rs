//! Pinned CASS message search over the native Quill reader.

use std::sync::Arc;

mod stored;
pub use stored::CassStoredMessage;

use asupersync::Cx;
use frankensearch_core::{
    LexicalCandidateBatch, LexicalHydrationContext, LexicalRead, ScoredResult, SearchError,
    SearchFuture, SearchResult,
};

use super::{
    MetadataProjection, QuillIndexError, QuillScoreExplanation, QuillSearchResult,
    QuillSearchSession, check_cancel, quill_hydrate_candidates,
};
use crate::query::{CassQueryFilters, CassQueryParser, CassQueryParserConfigError};

/// The CASS message query language bound to one Quill publication.
///
/// Native pages accept agent, workspace, source and timestamp filters. As a
/// [`LexicalRead`] this runs CASS free-text search for a hybrid searcher's
/// lexical arm. Hydrated results carry stored agent, workspace, source and
/// message locator metadata. Fetch the display preview with [`Self::stored_message`].
/// Structured filters are supplied per native request.
#[derive(Clone)]
pub struct CassSearchSession {
    session: QuillSearchSession,
    parser: CassQueryParser,
}

impl QuillSearchSession {
    /// Select CASS query syntax and validate its required fields once.
    ///
    /// # Errors
    /// Returns a schema binding error if this publication cannot execute CASS queries.
    pub fn into_cass(self) -> Result<CassSearchSession, CassQueryParserConfigError> {
        let parser = CassQueryParser::new(self.reader.schema)?;
        Ok(CassSearchSession {
            session: self,
            parser,
        })
    }
}

impl CassSearchSession {
    /// Access stored fields and document identities on the publication that produced a page.
    #[must_use]
    pub fn publication(&self) -> &QuillSearchSession {
        &self.session
    }

    /// Read the stored message fields for one live external identity.
    ///
    /// Text borrows this session's pinned publication. The byte limit covers
    /// all returned columns together, including eight bytes per numeric value.
    /// A missing or deleted identity returns `None`.
    ///
    /// # Errors
    /// Propagates cancellation, malformed columns and insufficient byte budget.
    pub fn stored_message(
        &self,
        cx: &Cx,
        document_id: &str,
        max_bytes: usize,
    ) -> Result<Option<CassStoredMessage<'_>>, QuillIndexError> {
        check_cancel(cx, "CASS stored message")?;
        let snapshot = &self.session.snapshot;
        let result = snapshot
            .resolve_document_id(document_id)?
            .map(|docid| CassStoredMessage::read(snapshot, docid, max_bytes, true))
            .transpose()?;
        check_cancel(cx, "CASS stored message")?;
        Ok(result)
    }

    /// Rank a CASS query with structured filters and optional exact count.
    ///
    /// Empty text browses all messages satisfying the filters. Parser recovery
    /// diagnostics are attached to the returned page, including count-only pages.
    ///
    /// # Errors
    /// Propagates cancellation, query lowering, collection and storage errors.
    pub fn search_paginated(
        &self,
        cx: &Cx,
        query: &str,
        filters: &CassQueryFilters,
        limit: usize,
        offset: usize,
        exact_count: bool,
    ) -> Result<QuillSearchResult, QuillIndexError> {
        check_cancel(cx, "CASS search")?;
        let parsed = self.parser.parse(query, filters);
        let mut page = self.session.search_preparsed_paginated(
            cx,
            &parsed.query,
            limit,
            offset,
            exact_count,
        )?;
        page.diagnostics = parsed.diagnostics;
        Ok(page)
    }

    /// Collect every matching message ordinal without scoring or truncating it.
    ///
    /// Resolve ordinals with [`Self::publication`] to keep their generation.
    ///
    /// # Errors
    /// Propagates cancellation, query lowering, cursor, allocation and storage errors.
    pub fn collect_docids(
        &self,
        cx: &Cx,
        query: &str,
        filters: &CassQueryFilters,
    ) -> Result<Vec<u32>, QuillIndexError> {
        check_cancel(cx, "CASS document IDs")?;
        let parsed = self.parser.parse(query, filters);
        self.session.collect_preparsed_docids(cx, &parsed.query)
    }

    /// Explain the score for a message under the same CASS query and filters as ranking.
    ///
    /// A missing message or one excluded by the query returns `None`.
    ///
    /// # Errors
    /// Propagates cancellation, query lowering, scoring and storage errors.
    pub fn explain_document(
        &self,
        cx: &Cx,
        query: &str,
        filters: &CassQueryFilters,
        document_id: &str,
    ) -> Result<Option<QuillScoreExplanation>, QuillIndexError> {
        check_cancel(cx, "CASS explanation")?;
        let parsed = self.parser.parse(query, filters);
        self.session.reader.explain_preparsed_document_on(
            cx,
            &parsed.query,
            document_id,
            self.session.snapshot.as_ref(),
        )
    }

    fn lexical_results(
        &self,
        cx: &Cx,
        query: &str,
        limit: usize,
        hydrate_metadata: bool,
    ) -> Result<Vec<ScoredResult>, QuillIndexError> {
        check_cancel(cx, "CASS search")?;
        if limit == 0 {
            return Ok(Vec::new());
        }
        let page =
            self.search_paginated(cx, query, &CassQueryFilters::default(), limit, 0, false)?;
        self.session.snapshot.materialize_scored_page(
            cx,
            &page,
            hydrate_metadata.then_some(MetadataProjection::CassMessage),
            #[cfg(feature = "conformance-internals")]
            &self.session.reader.conformance_controller,
        )
    }
}

impl LexicalRead for CassSearchSession {
    fn match_all_query(&self) -> &'static str {
        ""
    }

    fn pin_search<'a>(&'a self, cx: &'a Cx) -> SearchFuture<'a, Option<Arc<dyn LexicalRead>>> {
        Box::pin(async move {
            check_cancel(cx, "pin CASS search").map_err(SearchError::from)?;
            Ok(Some(Arc::new(self.clone()) as Arc<dyn LexicalRead>))
        })
    }

    fn search<'a>(
        &'a self,
        cx: &'a Cx,
        query: &'a str,
        limit: usize,
    ) -> SearchFuture<'a, Vec<ScoredResult>> {
        Box::pin(async move {
            self.lexical_results(cx, query, limit, true)
                .map_err(SearchError::from)
        })
    }

    fn search_candidates<'a>(
        &'a self,
        cx: &'a Cx,
        query: &'a str,
        limit: usize,
    ) -> SearchFuture<'a, LexicalCandidateBatch> {
        Box::pin(async move {
            let results = self.lexical_results(cx, query, limit, false)?;
            Ok(Arc::clone(&self.session.snapshot).deferred_batch(
                results,
                #[cfg(feature = "conformance-internals")]
                Arc::clone(&self.session.reader.conformance_controller),
            ))
        })
    }

    fn hydrate_candidates<'a>(
        &'a self,
        cx: &'a Cx,
        context: Option<&'a LexicalHydrationContext>,
        results: &'a mut [ScoredResult],
    ) -> SearchFuture<'a, ()> {
        quill_hydrate_candidates(
            cx,
            context,
            results,
            Some(&self.session.snapshot),
            MetadataProjection::CassMessage,
        )
    }

    fn metadata_for_documents<'a>(
        &'a self,
        cx: &'a Cx,
        document_ids: &'a [&str],
    ) -> SearchFuture<'a, Vec<Option<Arc<serde_json::Value>>>> {
        Box::pin(async move {
            self.session
                .metadata_for_documents_with(cx, document_ids, MetadataProjection::CassMessage)
                .map_err(SearchError::from)
        })
    }

    fn doc_count(&self) -> SearchResult<usize> {
        LexicalRead::doc_count(&self.session)
    }
}
