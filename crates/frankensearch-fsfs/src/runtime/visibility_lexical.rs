//! Ephemeral pre-scoring eligible-only lexical index for `fsfs search --visibility-scope`.
//!
//! Reads only live documents matching `SearchFilterExpr` from the pinned
//! `QuillSearchIndex` snapshot, deduplicates readable identities, sorts them by
//! `(fnv1a_hash(doc_id), doc_id)` (matching `NativeVisibilityScope`), and builds
//! an isolated in-memory `QuillSearchIndex`. BM25 document count, average length,
//! term frequencies, ties, query exclusions, snippets, and reranker inputs then
//! depend strictly on eligible documents with zero influence from hidden records.

use std::collections::{BTreeMap, BTreeSet};

use asupersync::Cx;
use frankensearch_core::{IndexableDocument, LexicalWrite, SearchError, SearchResult, fnv1a_hash};
use frankensearch_quill::{
    DEFAULT_SCHEMA, QuillConfig, QuillIndex, QuillSearchIndex, SegmentStatsProvider,
};

use super::{SearchFilterExpr, retained_search_checkpoint};

fn scope_error(detail: &'static str) -> SearchError {
    SearchError::InvalidConfig {
        field: "search.visibility_scope".to_owned(),
        value: "lexical".to_owned(),
        reason: detail.to_owned(),
    }
}

/// Build an ephemeral eligible-only `QuillSearchIndex` containing only live
/// documents from `source` whose document ID matches `filter`.
pub(super) async fn build_visibility_scoped_lexical_index(
    cx: &Cx,
    source: &QuillSearchIndex,
    filter: &SearchFilterExpr,
) -> SearchResult<QuillSearchIndex> {
    retained_search_checkpoint(cx)?;
    let snapshot = source.snapshot()?;
    if snapshot.schema() != DEFAULT_SCHEMA {
        return Err(scope_error(
            "pre-scoring visibility scope requires the canonical fsfs lexical schema",
        ));
    }
    let mut field_ids = [0_u16; 4];
    for (slot, name) in field_ids
        .iter_mut()
        .zip(["id", "content", "title", "metadata_json"])
    {
        *slot = DEFAULT_SCHEMA
            .fields
            .iter()
            .find(|field| field.name == name && field.stored)
            .ok_or_else(|| scope_error("lexical schema is missing required stored source fields"))?
            .id;
    }

    // Deduplicate readable live IDs BEFORE reading any stored bodies or computing stats.
    let mut eligible_ids = BTreeSet::new();
    for segment in snapshot.segments() {
        let ids = segment.live_document_ids()?;
        for id in ids {
            retained_search_checkpoint(cx)?;
            if filter.matches_doc_id(id) {
                eligible_ids.insert(id.to_owned());
            }
        }
    }

    let mut documents = Vec::with_capacity(eligible_ids.len());
    for doc_id in &eligible_ids {
        retained_search_checkpoint(cx)?;
        let Some(resolved) = snapshot.resolve_document_id(doc_id)? else {
            continue;
        };
        let id_bytes = source
            .stored_field_value(field_ids[0], resolved.global_docid)?
            .ok_or_else(|| scope_error("eligible document is missing stored id"))?;
        let id = String::from_utf8(id_bytes)
            .map_err(|_| scope_error("eligible document has non-UTF-8 stored id"))?;
        if id != *doc_id {
            return Err(scope_error(
                "stored document id disagrees with live index id",
            ));
        }
        let content_bytes = source
            .stored_field_value(field_ids[1], resolved.global_docid)?
            .ok_or_else(|| scope_error("eligible document is missing stored content"))?;
        let content = String::from_utf8(content_bytes)
            .map_err(|_| scope_error("eligible document has non-UTF-8 stored content"))?;
        let title = match source.stored_field_value(field_ids[2], resolved.global_docid)? {
            Some(bytes) => {
                let text = String::from_utf8(bytes)
                    .map_err(|_| scope_error("eligible document has non-UTF-8 stored title"))?;
                (!text.is_empty()).then_some(text)
            }
            None => None,
        };
        let metadata: BTreeMap<String, String> =
            match source.stored_field_value(field_ids[3], resolved.global_docid)? {
                Some(bytes) if !bytes.is_empty() => serde_json::from_slice(&bytes)
                    .map_err(|_| scope_error("eligible document has invalid stored metadata"))?,
                _ => BTreeMap::new(),
            };
        documents.push(IndexableDocument {
            id,
            content,
            title,
            metadata: metadata.into_iter().collect(),
        });
    }

    // Order eligible documents identically to NativeVisibilityScope: FSVI
    // (fnv1a_hash(id), id) order so tie ordinals match an independent corpus.
    documents.sort_by_cached_key(|doc| fnv1a_hash(doc.id.as_bytes()));

    let expected_count = documents.len();
    let index = QuillIndex::in_memory(QuillConfig {
        deterministic_ingest: true,
        max_ingest_shards: 1,
        ..QuillConfig::default()
    })?;
    for document in &documents {
        retained_search_checkpoint(cx)?;
        LexicalWrite::index_document(&index, cx, document).await?;
    }
    LexicalWrite::commit(&index, cx).await?;
    let scoped = index.into_in_memory_search_index(cx)?.with_serial_queries();
    let actual_count = SegmentStatsProvider::segment_stats(&scoped)?.live_docs;
    if actual_count != expected_count {
        return Err(scope_error(
            "private visibility lexical index count disagrees with eligible live documents",
        ));
    }
    Ok(scoped)
}
