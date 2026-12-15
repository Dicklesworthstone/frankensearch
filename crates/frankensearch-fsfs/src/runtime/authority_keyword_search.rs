//! Keyword-only recovery for a current filesystem authority.
use super::{
    Arc, AuthorityMode, AuthorityPage, Cx, FsfsRuntime, NativeGenerationKeywordReader,
    NativeGenerationReceipt, NativeGenerationSnapshot, ScoredResult, SearchFilterExpr,
    SearchResult, authority_payload, retained_search_checkpoint,
};
use frankensearch::native_ann::NativeSourceSnippet;
use frankensearch_core::generation::AuthorityRefV1;
use frankensearch_quill::QuillScoreExplanation;

#[derive(Clone, Copy)]
pub(super) enum AuthorityRead<'a> {
    Complete(&'a NativeGenerationSnapshot),
    Keywords(
        &'a NativeGenerationKeywordReader,
        &'a NativeGenerationReceipt,
    ),
}

impl AuthorityRead<'_> {
    pub(super) fn authority(self) -> AuthorityRefV1 {
        match self {
            Self::Complete(snapshot) => snapshot.authority(),
            Self::Keywords(reader, _) => reader.authority(),
        }
    }

    pub(super) fn total_documents(self) -> u64 {
        match self {
            Self::Complete(snapshot) => snapshot.metadata().total_documents,
            Self::Keywords(_, receipt) => receipt.documents,
        }
    }

    pub(super) fn generation(self) -> u64 {
        match self {
            Self::Complete(snapshot) => {
                snapshot
                    .retained_snapshot()
                    .manifest()
                    .generation()
                    .sequence
            }
            Self::Keywords(_, receipt) => receipt.generation.sequence,
        }
    }

    pub(super) fn selected_history_of(self) -> Option<AuthorityRefV1> {
        match self {
            Self::Complete(snapshot) => snapshot.retained_snapshot().selected_history_of(),
            Self::Keywords(..) => None,
        }
    }

    pub(super) fn source_snippets_for_hits(
        self,
        cx: &Cx,
        query: &str,
        hits: &[ScoredResult],
        chars: usize,
        bytes: usize,
    ) -> SearchResult<Vec<Option<NativeSourceSnippet>>> {
        match self {
            Self::Complete(snapshot) => {
                snapshot.source_snippets_for_hits(cx, query, hits, chars, bytes)
            }
            Self::Keywords(reader, _) => {
                reader.source_snippets_for_hits(cx, query, hits, chars, bytes)
            }
        }
    }

    pub(super) fn explain_lexical_document(
        self,
        cx: &Cx,
        query: &str,
        id: &str,
    ) -> SearchResult<Option<QuillScoreExplanation>> {
        match self {
            Self::Complete(snapshot) => snapshot.explain_lexical_document(cx, query, id),
            Self::Keywords(reader, _) => reader.explain_lexical_document(cx, query, id),
        }
    }
}

impl FsfsRuntime {
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn execute_source_keywords(
        &self,
        cx: &Cx,
        receipt: &NativeGenerationReceipt,
        query: &str,
        filter: Option<SearchFilterExpr>,
        max_image_bytes: usize,
        max_source_bytes: usize,
        explain: bool,
        mut publish: impl FnMut(AuthorityPage, AuthorityRead<'_>) -> SearchResult<()>,
    ) -> SearchResult<()> {
        let context = cx.clone();
        let selected = receipt.clone();
        let open = move || selected.open_current_keywords(&context, max_image_bytes);
        let reader = Arc::new(if cx.blocking_pool_handle().is_some() {
            Self::search_blocking(cx, open).await??
        } else {
            open()?
        });
        let requested = self
            .cli_input
            .overrides
            .limit
            .unwrap_or(self.config.search.default_limit);
        let limit = if requested == 0 {
            reader.document_count()
        } else {
            requested
        };
        let (results, eligible) = if let Some(filter) = filter {
            let (results, count) = reader
                .search_by_doc_id(cx, query, limit, |id| filter.matches_doc_id(id))
                .await?;
            (results, Some(count))
        } else {
            (reader.search(cx, query, limit).await?, None)
        };
        let selected = receipt.clone();
        let context = cx.clone();
        let text = query.to_owned();
        let retained = Arc::clone(&reader);
        let hydrate = move || {
            authority_payload(
                &context,
                &selected,
                AuthorityRead::Keywords(&retained, &selected),
                &text,
                AuthorityMode::Lexical,
                "initial",
                results,
                None,
                max_source_bytes,
                eligible,
                explain,
            )
        };
        let page = if cx.blocking_pool_handle().is_some() {
            Self::search_blocking(cx, hydrate).await??
        } else {
            hydrate()?
        };
        retained_search_checkpoint(cx)?;
        publish(page, AuthorityRead::Keywords(&reader, receipt))
    }
}
