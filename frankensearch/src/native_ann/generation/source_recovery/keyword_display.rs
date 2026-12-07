//! Display and filesystem scoping over one pinned source-only keyword reader.
use super::super::{CompositeReaders, NativeSourceSnippet, SourceContent, fill_ranked_excerpts};
use super::*;
use frankensearch_quill::QuillScoreExplanation;

impl NativeGenerationKeywordReader {
    /// Rank only documents whose exact, case-sensitive ID matches the predicate.
    /// Filtering inspects live IDs without reading stored bodies or metadata.
    ///
    /// # Errors
    /// Propagates identity lookup, query, hydration and cancellation errors.
    pub async fn search_by_doc_id(
        &self,
        cx: &Cx,
        query: &str,
        k: usize,
        mut matches: impl FnMut(&str) -> bool,
    ) -> SearchResult<(Vec<ScoredResult>, usize)> {
        checkpoint(cx, "native_ann.generation.source_keyword_ids")?;
        let snapshot = self
            .source
            .components
            .lexical
            .snapshot()
            .map_err(|_| refused("source-keywords", "lexical-snapshot-failed"))?;
        let mut allowed = BTreeSet::new();
        for segment in snapshot.segments() {
            let ids = segment
                .live_document_ids()
                .map_err(|_| refused("source-keywords", "invalid-lexical-identity"))?;
            for id in ids {
                checkpoint(cx, "native_ann.generation.source_keyword_id")?;
                if matches(id) {
                    allowed.insert(id.to_owned());
                }
            }
        }
        let count = allowed.len();
        let scoped = crate::native_ann::builder::scope::keyword_scope(self, allowed);
        let results = super::super::keywords::search(cx, &scoped, query, k.min(count), |id| {
            self.has_live_document(id)
        })
        .await?;
        Ok((results, count))
    }

    /// Hydrate query-relevant excerpts, titles and metadata under a cumulative
    /// stored-field budget. Absent document IDs retain their output slots.
    ///
    /// # Errors
    /// Propagates invalid stored fields, exhausted budgets and cancellation.
    pub fn source_snippets_for_hits(
        &self,
        cx: &Cx,
        query: &str,
        hits: &[ScoredResult],
        max_chars: usize,
        mut remaining_bytes: usize,
    ) -> SearchResult<Vec<Option<NativeSourceSnippet>>> {
        checkpoint(cx, "native_ann.generation.source_keyword_display")?;
        let lexical = &self.source.components.lexical;
        let snapshot = lexical
            .snapshot()
            .map_err(|_| refused("source-keywords", "lexical-snapshot-failed"))?;
        let fields = SourceComponents::source_fields()?;
        let mut rows = Vec::new();
        rows.try_reserve_exact(hits.len())
            .map_err(|_| refused("source", "allocation-failed"))?;
        for hit in hits {
            checkpoint(cx, "native_ann.generation.source_row")?;
            let id = hit.doc_id.as_str();
            if self.has_live_document(id)? {
                let content = if hit.lexical_score.is_some() {
                    SourceContent::DeferredExcerpt
                } else {
                    SourceContent::Prefix(max_chars)
                };
                let doc = CompositeReaders::read_source_fields(
                    lexical,
                    cx,
                    &snapshot,
                    fields,
                    id,
                    &mut remaining_bytes,
                    content,
                )?;
                rows.push(Some(NativeSourceSnippet {
                    id: doc.id,
                    snippet: doc.content,
                    title: doc.title,
                    metadata: doc.metadata,
                }));
            } else {
                rows.push(None);
            }
        }
        fill_ranked_excerpts(
            cx,
            lexical,
            query,
            hits,
            &mut rows,
            max_chars,
            remaining_bytes,
        )?;
        Ok(rows)
    }

    /// Explain the BM25 contribution of a document on the same retained reader.
    ///
    /// # Errors
    /// Propagates lexical query errors, resource limits and cancellation.
    pub fn explain_lexical_document(
        &self,
        cx: &Cx,
        text: &str,
        document_id: &str,
    ) -> SearchResult<Option<QuillScoreExplanation>> {
        checkpoint(cx, "native_ann.generation.lexical_explanation")?;
        let lexical = &self.source.components.lexical;
        let explanation = lexical.explain_document(cx, &lexical.query_text(text), document_id);
        checkpoint(cx, "native_ann.generation.lexical_explanation_complete")?;
        explanation.map_err(Into::into)
    }
}
