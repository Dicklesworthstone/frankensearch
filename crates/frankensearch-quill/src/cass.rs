//! Native CASS profile surface for Quill-backed indexes.
//!
//! The CASS lexical profile historically lived only in the Tantivy backend
//! (`frankensearch-lexical::cass_compat`). Quill already owns the parts that
//! actually needed an engine — [`crate::schema::CASS_SEMANTIC_SCHEMA`], the
//! [`crate::schema::Analyzer::CassHyphenNormalize`] and
//! [`crate::schema::Analyzer::CassPrefixNormalize`] pipelines, and
//! [`crate::query::CassQueryParser`] — so this module carries only the
//! remaining engine-independent pieces: the ingest document shape, the
//! derived-column rules, and the on-disk namespacing that lets an index
//! declare which schema and primary-key generation produced it.
//!
//! # Why the schema sentinel changes
//!
//! A Quill index is FSLX; it cannot read Tantivy segment files at all. Any
//! consumer moving from the Tantivy CASS backend to this one must rebuild,
//! and [`CASS_SCHEMA_HASH`] is exactly the mechanism that makes that rebuild
//! automatic rather than a corrupt read: a consumer stores the sentinel beside
//! its index and calls [`cass_schema_hash_matches`] on open. A changed
//! sentinel means "rebuild in a new generation". The older directory remains
//! intact while the caller builds and validates its replacement.
//!
//! Applications retaining an existing `v9-quill` generation can explicitly
//! select [`legacy_v9`] for its directory and document identities. Its Unicode
//! tokenizer sentinel still requires a rebuild of pre-Unicode postings; keeping
//! primary keys does not make indexes written by an older analyzer compatible.

use std::path::{Path, PathBuf};

use crate::index::SchemaDocument;
use crate::scribe::cass_generate_edge_ngrams;

/// Schema generation namespace for Quill-backed CASS indexes.
///
/// `v8` names the Tantivy-era on-disk generation. `v9-quill` used ambiguous
/// delimiter-separated primary keys, so it must also be rebuilt rather than
/// mixed with this generation's length-prefixed identities. `v10-quill` had
/// ASCII-only word runs; v11 requires Unicode-aware postings.
pub const CASS_SCHEMA_VERSION: &str = "v11-quill";

/// Rebuild sentinel recorded beside a CASS index.
///
/// It is a descriptive marker rather than a computed digest, matching the
/// incumbent contract: consumers compare it verbatim and rebuild on any
/// difference. It names the engine because the engine determines the on-disk
/// format, the primary-key encoding because it controls upsert/delete
/// identity, and the analyzer family because a tokenizer change silently
/// invalidates every posting. The native analyzer tags fence old segments;
/// this application-level sentinel additionally fences document identities.
pub const CASS_SCHEMA_HASH: &str = "quill-fslx-schema-v11-identity-v1-length-prefixed-unicode-hyphen-cjk-bigrams-bounded-content-prefix-preview-stored-content-external";

/// Longest preview retained in the stored `preview` column, in characters.
pub const PREVIEW_MAX_CHARS: usize = 400;

/// Largest content prefix fed to the edge-ngram column, in bytes.
pub const CONTENT_PREFIX_MAX_BYTES: usize = 4 * 1024;

/// Whether a stored sentinel names this exact schema generation.
///
/// Any difference — older generation, Tantivy-era generation, or corruption —
/// answers `false`, which callers treat as "rebuild".
#[must_use]
pub fn cass_schema_hash_matches(stored: &str) -> bool {
    stored == CASS_SCHEMA_HASH
}

/// Resolve (and create) the schema-qualified index directory beneath `base`.
///
/// Namespacing by schema generation is what lets a rebuild land beside the old
/// index instead of on top of it, so a half-finished migration never leaves a
/// consumer pointing at mixed-generation segments.
///
/// # Errors
///
/// Returns the underlying I/O error when the directory cannot be created.
pub fn cass_index_dir(base: &Path) -> std::io::Result<PathBuf> {
    let dir = base.join("index").join(CASS_SCHEMA_VERSION);
    std::fs::create_dir_all(&dir)?;
    Ok(dir)
}

/// Explicit access to an existing `v9-quill` identity generation.
///
/// A caller can retain its v9 directory and primary keys while rebuilding the
/// derived index with Unicode word runs. The sentinel and native analyzer tags
/// deliberately reject the original ASCII-only generation. Every writer,
/// upsert, and deletion must use this same identity policy; accepting these
/// keys while writing length-prefixed identities would duplicate messages.
///
/// This policy deliberately retains v9's delimiter-based identities, including
/// their historical ambiguities. Migration to the default length-prefixed
/// identities remains a separate, explicit generation rebuild.
pub mod legacy_v9 {
    use super::{CassConversationKey, CassDocument, Path, PathBuf, SchemaDocument};

    /// Directory generation used by CASS before the identity migration.
    pub const CASS_SCHEMA_VERSION: &str = "v9-quill";

    /// Unicode tokenizer sentinel, retaining the v9 primary-key policy.
    /// The original v9 sentinel must trigger a full derived-index rebuild.
    pub const CASS_SCHEMA_HASH: &str = "quill-fslx-schema-v9-unicode-hyphen-cjk-bigrams-bounded-content-prefix-preview-stored-content-external";

    /// Whether `stored` names the retained v9 schema and identity policy.
    #[must_use]
    pub fn cass_schema_hash_matches(stored: &str) -> bool {
        stored == CASS_SCHEMA_HASH
    }

    /// Resolve and create the retained v9 index directory.
    ///
    /// # Errors
    ///
    /// Returns the underlying I/O error when the directory cannot be created.
    pub fn cass_index_dir(base: &Path) -> std::io::Result<PathBuf> {
        let dir = base.join("index").join(CASS_SCHEMA_VERSION);
        std::fs::create_dir_all(&dir)?;
        Ok(dir)
    }

    /// Reproduce a v9 primary key for reads, upserts, and deletions.
    #[must_use]
    pub fn cass_document_identity(
        source_id: &str,
        conversation: CassConversationKey<'_>,
        msg_idx: u64,
    ) -> String {
        let path = conversation.source_path;
        conversation.id.map_or_else(
            || format!("{source_id}#{path}#{msg_idx}"),
            |id| format!("{source_id}#{path}#{id}#{msg_idx}"),
        )
    }

    /// Project unchanged CASS columns using the retained v9 primary key.
    #[must_use]
    pub fn to_schema_document(document: &CassDocument) -> SchemaDocument {
        document.to_schema_document_with_identity(cass_document_identity(
            &document.source_id,
            CassConversationKey::for_document(document.as_ref()),
            document.msg_idx,
        ))
    }
}

/// Segment-count threshold at which a CASS index wants compaction.
pub const CASS_MERGE_SEGMENT_THRESHOLD: usize = 4;

/// Minimum interval between CASS compactions, in milliseconds.
pub const CASS_MERGE_COOLDOWN_MS: i64 = 300_000;

/// Whether a CASS index currently wants compaction, and why.
///
/// Mirrors the incumbent's shape and thresholds so a consumer's merge policy
/// does not silently change meaning across the engine swap. `last_merge_ts` and
/// `ms_since_last_merge` are supplied by the caller because Quill does not own
/// a global merge clock: a negative `ms_since_last_merge` means "never merged",
/// which the cooldown treats as elapsed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CassMergeStatus {
    /// Live segment count in the published snapshot.
    pub segment_count: usize,
    /// Epoch milliseconds of the last compaction, or 0 if never.
    pub last_merge_ts: i64,
    /// Milliseconds since the last compaction, negative if never.
    pub ms_since_last_merge: i64,
    /// Segment count at or above which compaction is wanted.
    pub merge_threshold: usize,
    /// Minimum interval between compactions.
    pub cooldown_ms: i64,
}

impl CassMergeStatus {
    /// Whether the segment count has reached the threshold and the cooldown has
    /// elapsed.
    #[must_use]
    pub const fn should_merge(&self) -> bool {
        self.segment_count >= self.merge_threshold
            && (self.ms_since_last_merge < 0 || self.ms_since_last_merge >= self.cooldown_ms)
    }

    /// Build a status from a live segment count and merge clock.
    #[must_use]
    pub const fn new(segment_count: usize, last_merge_ts: i64, now_ms: i64) -> Self {
        Self {
            segment_count,
            last_merge_ts,
            ms_since_last_merge: if last_merge_ts > 0 {
                now_ms - last_merge_ts
            } else {
                -1
            },
            merge_threshold: CASS_MERGE_SEGMENT_THRESHOLD,
            cooldown_ms: CASS_MERGE_COOLDOWN_MS,
        }
    }
}

/// One CASS message, owned.
///
/// The field set mirrors the incumbent ingest DTO exactly. The three derived
/// columns (`title_prefix`, `content_prefix`, `preview`) are deliberately
/// absent: they are computed at index time by [`CassDerivedColumns::derive`],
/// so a caller cannot desynchronize them from the source text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CassDocument {
    /// Agent that produced the session.
    pub agent: String,
    /// Normalized workspace identifier.
    pub workspace: Option<String>,
    /// Workspace string exactly as observed.
    pub workspace_original: Option<String>,
    /// Absolute path of the source transcript.
    pub source_path: String,
    /// Zero-based message ordinal within its conversation.
    pub msg_idx: u64,
    /// Message timestamp, seconds since the Unix epoch.
    pub created_at: Option<i64>,
    /// Conversation title, when the transcript carries one.
    pub title: Option<String>,
    /// Message body.
    pub content: String,
    /// Durable source identifier.
    pub source_id: String,
    /// Origin classification (local, imported, federated, ...).
    pub origin_kind: String,
    /// Origin host for federated sources.
    pub origin_host: Option<String>,
    /// Conversation grouping key.
    pub conversation_id: Option<i64>,
}

/// One CASS message, borrowed.
///
/// Ingest paths take this form so a caller streaming from its own store never
/// has to clone message bodies just to hand them to the indexer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CassDocumentRef<'a> {
    /// Agent that produced the session.
    pub agent: &'a str,
    /// Normalized workspace identifier.
    pub workspace: Option<&'a str>,
    /// Workspace string exactly as observed.
    pub workspace_original: Option<&'a str>,
    /// Absolute path of the source transcript.
    pub source_path: &'a str,
    /// Zero-based message ordinal within its conversation.
    pub msg_idx: u64,
    /// Message timestamp, seconds since the Unix epoch.
    pub created_at: Option<i64>,
    /// Conversation title, when the transcript carries one.
    pub title: Option<&'a str>,
    /// Message body.
    pub content: &'a str,
    /// Durable source identifier.
    pub source_id: &'a str,
    /// Origin classification (local, imported, federated, ...).
    pub origin_kind: &'a str,
    /// Origin host for federated sources.
    pub origin_host: Option<&'a str>,
    /// Conversation grouping key.
    pub conversation_id: Option<i64>,
}

impl CassDocument {
    /// Borrow this document without copying any field.
    #[must_use]
    pub fn as_ref(&self) -> CassDocumentRef<'_> {
        CassDocumentRef {
            agent: &self.agent,
            workspace: self.workspace.as_deref(),
            workspace_original: self.workspace_original.as_deref(),
            source_path: &self.source_path,
            msg_idx: self.msg_idx,
            created_at: self.created_at,
            title: self.title.as_deref(),
            content: &self.content,
            source_id: &self.source_id,
            origin_kind: &self.origin_kind,
            origin_host: self.origin_host.as_deref(),
            conversation_id: self.conversation_id,
        }
    }
}

/// Canonical CASS document identity.
///
/// # Why this is conversation-scoped
///
/// The Tantivy-era identity was `"{source_id}#{msg_idx}"`. That is NOT unique:
/// `source_id` is the *source*, not the conversation — every locally-discovered
/// conversation shares `LOCAL_SOURCE_ID` — so message 0 of every local
/// conversation collides on `"local#0"`. Tantivy tolerated it because a
/// document id there is an ordinary field with no uniqueness constraint. Quill
/// treats the document id as a primary key and refuses duplicates, which is how
/// the collision surfaced at all.
///
/// The transcript path and, when assigned, `conversation_id` together
/// discriminate conversations. Every component is kept verbatim: source and
/// path strings are length-prefixed in UTF-8 bytes, and the conversation id
/// carries an explicit `some`/`none` tag. Raw separator concatenation is not
/// injective: path `/a#7` with no id would collide with path `/a` and id `7`.
/// Such collisions can overwrite or delete a different conversation during
/// upsert/delete, even when the documents arrive in separate batches.
///
/// Identity version 1 is
/// `cass:1:<source byte length>:<source>:<path byte length>:<path>:none:<ordinal>`
/// or the same prefix followed by `some:<signed id>:<ordinal>`. Lengths and
/// integers use canonical decimal; consumers must treat the result as opaque.
/// The separate [`CASS_SCHEMA_VERSION`] and [`CASS_SCHEMA_HASH`] require a
/// rebuild of older Quill CASS indexes before this encoding is used.
#[must_use]
pub fn cass_document_identity(
    source_id: &str,
    conversation: CassConversationKey<'_>,
    msg_idx: u64,
) -> String {
    let path = conversation.source_path;
    conversation.id.map_or_else(
        || {
            format!(
                "cass:1:{}:{source_id}:{}:{path}:none:{msg_idx}",
                source_id.len(),
                path.len()
            )
        },
        |id| {
            format!(
                "cass:1:{}:{source_id}:{}:{path}:some:{id}:{msg_idx}",
                source_id.len(),
                path.len()
            )
        },
    )
}

/// What discriminates one conversation from another within a source.
///
/// Both axes are carried rather than one: the transcript path alone collides
/// when a single file holds several conversations, and the assigned id alone
/// collides when a caller reuses one id across conversations. Neither is
/// individually guaranteed, so the identity uses the path always and the id
/// additionally whenever the store has assigned one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CassConversationKey<'a> {
    /// Absolute transcript path, always present.
    pub source_path: &'a str,
    /// The store's assigned conversation id, when it has one.
    pub id: Option<i64>,
}

impl<'a> CassConversationKey<'a> {
    /// The discriminator for `document`.
    #[must_use]
    pub const fn for_document(document: CassDocumentRef<'a>) -> Self {
        Self {
            source_path: document.source_path,
            id: document.conversation_id,
        }
    }

    /// A discriminator from explicit parts.
    #[must_use]
    pub const fn new(source_path: &'a str, id: Option<i64>) -> Self {
        Self { source_path, id }
    }
}

/// The three columns computed from a document rather than supplied with it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CassDerivedColumns {
    /// Edge n-grams over the title, empty when the document has no title.
    pub title_prefix: String,
    /// Edge n-grams over a bounded content prefix.
    pub content_prefix: String,
    /// Character-bounded, ellipsized content preview.
    pub preview: String,
    /// `conversation_id` in the canonical encoding for its stored column.
    ///
    /// The field is `I64 { indexed: false, fast: false }` with `stored: true`.
    /// Scribe validates a stored numeric column as exactly eight little-endian
    /// bytes, so this is the required encoding rather than a chosen one: a
    /// friendlier base-10 rendering is refused at accumulation with
    /// `InvalidNumericBytes`. Owned here so the borrowed value slices have
    /// something to point at.
    pub conversation_id_bytes: Option<[u8; 8]>,
}

impl CassDerivedColumns {
    /// Compute every derived column for one document.
    #[must_use]
    pub fn derive(document: CassDocumentRef<'_>) -> Self {
        let (content_prefix, preview) = cass_build_content_prefix_and_preview(document.content);
        Self {
            title_prefix: document
                .title
                .map_or_else(String::new, cass_generate_edge_ngrams),
            content_prefix,
            preview,
            conversation_id_bytes: document.conversation_id.map(i64::to_le_bytes),
        }
    }
}

/// Field ordinals of [`crate::schema::CASS_SEMANTIC_SCHEMA`], by name.
///
/// The ordinals are fixed by the compiled descriptor, so the CASS profile needs
/// no runtime field-handle lookup: this replaces the incumbent `CassFields`
/// struct outright. They are named rather than inlined so a schema reordering
/// is a compile-time edit in one place instead of a silent column swap.
pub mod field {
    /// `agent`, keyword.
    pub const AGENT: u16 = 0;
    /// `workspace`, keyword.
    pub const WORKSPACE: u16 = 1;
    /// `workspace_original`, stored only.
    pub const WORKSPACE_ORIGINAL: u16 = 2;
    /// `source_path`, stored only.
    pub const SOURCE_PATH: u16 = 3;
    /// `msg_idx`, indexed unsigned.
    pub const MSG_IDX: u16 = 4;
    /// `created_at`, indexed and fast signed.
    pub const CREATED_AT: u16 = 5;
    /// `title`, hyphen-normalized text.
    pub const TITLE: u16 = 6;
    /// `content`, hyphen-normalized text.
    pub const CONTENT: u16 = 7;
    /// `title_prefix`, prefix-normalized text.
    pub const TITLE_PREFIX: u16 = 8;
    /// `content_prefix`, prefix-normalized text.
    pub const CONTENT_PREFIX: u16 = 9;
    /// `preview`, stored only.
    pub const PREVIEW: u16 = 10;
    /// `source_id`, keyword.
    pub const SOURCE_ID: u16 = 11;
    /// `origin_kind`, keyword.
    pub const ORIGIN_KIND: u16 = 12;
    /// `origin_host`, keyword.
    pub const ORIGIN_HOST: u16 = 13;
    /// `conversation_id`, stored signed.
    pub const CONVERSATION_ID: u16 = 14;
}

/// The complete column set for one CASS document, ready for accumulation.
///
/// This is the value-construction half of CASS ingest, deliberately separated
/// from the ingest pipeline so it can be built and asserted on without a live
/// index. Text and byte columns borrow — from the document for source columns
/// and from [`CassDerivedColumns`] for derived ones — so building these copies
/// nothing.
///
/// Absent optional columns are omitted rather than written as empty strings: an
/// empty keyword is a real, matchable term, so writing one would make
/// "no workspace recorded" indistinguishable from "workspace is the empty
/// string" at query time.
#[derive(Debug, Clone)]
pub struct CassFieldValues<'a> {
    /// Analyzed and keyword text columns.
    pub indexed: Vec<crate::scribe::IndexedFieldValue<'a>>,
    /// Numeric columns.
    pub numeric: Vec<crate::scribe::IndexedNumericValue>,
    /// Stored-only byte columns.
    pub stored: Vec<crate::scribe::StoredFieldValue<'a>>,
}

impl<'a> CassFieldValues<'a> {
    /// Build every column for `document`, borrowing derived text from `derived`.
    #[must_use]
    pub fn build(document: CassDocumentRef<'a>, derived: &'a CassDerivedColumns) -> Self {
        use crate::scribe::{IndexedFieldValue, IndexedNumericValue, StoredFieldValue};

        let mut indexed = Vec::with_capacity(10);
        let mut numeric = Vec::with_capacity(2);
        let mut stored = Vec::with_capacity(4);

        indexed.push(IndexedFieldValue::new(field::AGENT, document.agent));
        indexed.push(IndexedFieldValue::new(field::SOURCE_ID, document.source_id));
        indexed.push(IndexedFieldValue::new(
            field::ORIGIN_KIND,
            document.origin_kind,
        ));
        indexed.push(IndexedFieldValue::new(field::CONTENT, document.content));
        indexed.push(IndexedFieldValue::new(
            field::CONTENT_PREFIX,
            &derived.content_prefix,
        ));
        if let Some(workspace) = document.workspace {
            indexed.push(IndexedFieldValue::new(field::WORKSPACE, workspace));
        }
        if let Some(origin_host) = document.origin_host {
            indexed.push(IndexedFieldValue::new(field::ORIGIN_HOST, origin_host));
        }
        if let Some(title) = document.title {
            indexed.push(IndexedFieldValue::new(field::TITLE, title));
            indexed.push(IndexedFieldValue::new(
                field::TITLE_PREFIX,
                &derived.title_prefix,
            ));
        }

        numeric.push(IndexedNumericValue::u64(field::MSG_IDX, document.msg_idx));
        if let Some(created_at) = document.created_at {
            numeric.push(IndexedNumericValue::i64(field::CREATED_AT, created_at));
        }

        stored.push(StoredFieldValue::new(
            field::SOURCE_PATH,
            document.source_path.as_bytes(),
        ));
        stored.push(StoredFieldValue::new(
            field::PREVIEW,
            derived.preview.as_bytes(),
        ));
        if let Some(workspace_original) = document.workspace_original {
            stored.push(StoredFieldValue::new(
                field::WORKSPACE_ORIGINAL,
                workspace_original.as_bytes(),
            ));
        }
        if let Some(conversation_id) = derived.conversation_id_bytes.as_ref() {
            stored.push(StoredFieldValue::new(
                field::CONVERSATION_ID,
                conversation_id,
            ));
        }

        Self {
            indexed,
            numeric,
            stored,
        }
    }
}

impl CassDocument {
    /// Project onto the owned form Quill ingests.
    ///
    /// This derives the computed columns and copies every value, because
    /// [`SchemaDocument`] owns its columns while [`CassFieldValues`] borrows
    /// them. A caller that already holds its documents in memory for the whole
    /// batch can skip the copy by building [`CassFieldValues`] directly.
    #[must_use]
    pub fn to_schema_document(&self) -> SchemaDocument {
        self.to_schema_document_with_identity(cass_document_identity(
            &self.source_id,
            CassConversationKey::for_document(self.as_ref()),
            self.msg_idx,
        ))
    }

    fn to_schema_document_with_identity(&self, id: String) -> SchemaDocument {
        let derived = CassDerivedColumns::derive(self.as_ref());
        let values = CassFieldValues::build(self.as_ref(), &derived);
        SchemaDocument {
            id,
            indexed: values
                .indexed
                .iter()
                .map(|value| (value.field_ord, value.text.to_owned()))
                .collect(),
            numeric: values
                .numeric
                .iter()
                .map(|value| (value.field_ord, value.value))
                .collect(),
            stored: values
                .stored
                .iter()
                .map(|value| (value.field_ord, value.bytes.to_vec()))
                .collect(),
        }
    }
}

/// Build the edge-ngram content prefix and the stored preview together.
///
/// They are returned as a pair because both read the same content and must
/// agree about it; computing them apart is how a prefix column drifts from the
/// preview a user is shown.
#[must_use]
pub fn cass_build_content_prefix_and_preview(content: &str) -> (String, String) {
    (
        cass_generate_edge_ngrams(cass_prefix_source(content, CONTENT_PREFIX_MAX_BYTES)),
        cass_build_preview(content, PREVIEW_MAX_CHARS),
    )
}

/// The largest char-boundary prefix of `content` that is at most `max_bytes`.
///
/// UTF-8 scalars are at most four bytes, so the boundary at or below
/// `max_bytes` is at most three bytes below it: the backward walk terminates
/// in at most four steps regardless of input length.
#[must_use]
pub fn cass_prefix_source(content: &str, max_bytes: usize) -> &str {
    if content.len() <= max_bytes {
        return content;
    }
    let mut end = max_bytes;
    while !content.is_char_boundary(end) {
        end -= 1;
    }
    &content[..end]
}

/// Character-bounded preview, ellipsized only when it actually truncates.
#[must_use]
pub fn cass_build_preview(content: &str, max_chars: usize) -> String {
    let mut cut = content.len();
    for (count, (byte_idx, _)) in content.char_indices().enumerate() {
        if count == max_chars {
            cut = byte_idx;
            break;
        }
    }
    let truncated = cut < content.len();
    let mut out = String::with_capacity(cut + if truncated { '…'.len_utf8() } else { 0 });
    out.push_str(&content[..cut]);
    if truncated {
        out.push('…');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_document(
        source_id: &str,
        msg_idx: u64,
        agent: &str,
        title: &str,
        content: &str,
    ) -> CassDocument {
        CassDocument {
            agent: agent.to_owned(),
            workspace: Some("frankensearch".to_owned()),
            workspace_original: Some("FrankenSearch".to_owned()),
            source_path: format!("/transcripts/{source_id}.jsonl"),
            msg_idx,
            created_at: Some(1_700_000_000 + i64::try_from(msg_idx).expect("fixture ordinal")),
            title: Some(title.to_owned()),
            content: content.to_owned(),
            source_id: source_id.to_owned(),
            origin_kind: "local".to_owned(),
            origin_host: None,
            conversation_id: Some(42),
        }
    }

    /// A conversation at the incumbent's per-conversation indexing cap must be
    /// admitted, not refused.
    ///
    /// cass truncates a conversation's indexed body at 8 MiB and indexes the
    /// truncated text. Quill's admission refuses rather than truncates, so if
    /// its budget were tighter than that cap, migrating a real corpus would
    /// fail on the first large conversation — and fail the whole batch, not
    /// just that document. This pins that the incumbent's ceiling is inside
    /// Quill's admission.
    #[test]
    fn a_conversation_at_the_incumbent_content_cap_is_admitted() {
        const CAP_BYTES: usize = 8 * 1024 * 1024;

        // Realistic token mix rather than one repeated word: a single repeated
        // term would collapse to one dictionary entry and understate the term
        // bucket pressure a real 8 MiB conversation applies.
        let mut content = String::with_capacity(CAP_BYTES + 16);
        let mut ordinal = 0_u32;
        while content.len() < CAP_BYTES {
            use std::fmt::Write as _;
            let _ = write!(content, "token{:07} ", ordinal % 100_000);
            ordinal += 1;
        }

        asupersync::test_utils::run_test_with_cx(move |cx| async move {
            let directory = tempfile::tempdir().expect("cass index directory");
            let index = crate::index::QuillIndex::create_with_schema(
                &cx,
                directory.path(),
                crate::schema::CASS_SEMANTIC_SCHEMA,
                crate::QuillConfig::default(),
            )
            .await
            .expect("create a CASS-schema index");

            let document = sample_document("bulk", 0, "claude", "a very long session", &content)
                .to_schema_document();
            index
                .index_schema_documents(&cx, std::slice::from_ref(&document))
                .await
                .expect("a conversation at the incumbent cap must be admitted");
            index.commit(&cx).await.expect("publish the large document");

            let reader = crate::index::QuillSearchIndex::open_with_schema(
                &cx,
                directory.path(),
                crate::schema::CASS_SEMANTIC_SCHEMA,
                crate::QuillConfig::default(),
            )
            .await
            .expect("open the reader");
            assert_eq!(reader.doc_count().expect("doc count"), 1);

            let parser = crate::query::CassQueryParser::new(crate::schema::CASS_SEMANTIC_SCHEMA)
                .expect("build the CASS parser");
            let parsed = parser.parse("token0000042", &crate::query::CassQueryFilters::default());
            let result = reader
                .search_preparsed_paginated(&cx, &parsed.query, 10, 0, true)
                .expect("search the large document");
            assert_eq!(
                result.total_count,
                Some(1),
                "a term from deep inside the capped body must still be findable"
            );
        });
    }

    /// Ingest and query throughput for the CASS schema path.
    ///
    /// Opt-in (`--ignored`) and release-only to be meaningful. This is a
    /// measurement probe, not a gate: it asserts nothing about timing, it only
    /// reports, so it can never fail the suite for being run on a loaded box.
    #[test]
    #[ignore = "measurement probe; run explicitly under --release --ignored"]
    fn cass_schema_ingest_and_query_throughput() {
        use std::time::Instant;

        const DOCUMENTS: usize = 20_000;
        const BATCH: usize = 500;

        // Deterministic pseudo-random text: a fixed LCG so the corpus is the
        // same on every run and two measurements are comparable.
        let vocabulary: Vec<String> = (0..4096).map(|index| format!("term{index:04}")).collect();
        let mut seed = 0x2545_F491_4F6C_DD1D_u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let agents = ["claude", "codex", "gemini", "local"];
        let corpus: Vec<CassDocument> = (0..DOCUMENTS)
            .map(|index| {
                let content = (0..120)
                    .map(|_| {
                        vocabulary[usize::try_from(next() % 4096).expect("vocabulary index")]
                            .as_str()
                    })
                    .collect::<Vec<_>>()
                    .join(" ");
                sample_document(
                    &format!("session{:05}", index / 50),
                    u64::try_from(index).expect("ordinal"),
                    agents[index % agents.len()],
                    "measurement session",
                    &content,
                )
            })
            .collect();
        let content_bytes: usize = corpus.iter().map(|document| document.content.len()).sum();

        asupersync::test_utils::run_test_with_cx(move |cx| async move {
            let directory = tempfile::tempdir().expect("cass index directory");
            let index = crate::index::QuillIndex::create_with_schema(
                &cx,
                directory.path(),
                crate::schema::CASS_SEMANTIC_SCHEMA,
                crate::QuillConfig::default(),
            )
            .await
            .expect("create a CASS-schema index");

            let projection_start = Instant::now();
            let projected: Vec<SchemaDocument> = corpus
                .iter()
                .map(CassDocument::to_schema_document)
                .collect();
            let projection = projection_start.elapsed();

            let ingest_start = Instant::now();
            for batch in projected.chunks(BATCH) {
                index
                    .index_schema_documents(&cx, batch)
                    .await
                    .expect("ingest a CASS batch");
            }
            let accumulate = ingest_start.elapsed();
            index.commit(&cx).await.expect("publish the CASS corpus");
            let ingest_total = ingest_start.elapsed();

            let reader = crate::index::QuillSearchIndex::open_with_schema(
                &cx,
                directory.path(),
                crate::schema::CASS_SEMANTIC_SCHEMA,
                crate::QuillConfig::default(),
            )
            .await
            .expect("open a CASS-schema reader");
            let parser = crate::query::CassQueryParser::new(crate::schema::CASS_SEMANTIC_SCHEMA)
                .expect("build the CASS query parser");
            let filters = crate::query::CassQueryFilters::default();

            let mut latencies = Vec::new();
            let mut hits = 0_u64;
            for round in 0..500_usize {
                let raw = format!("term{:04} term{:04}", round % 4096, (round * 7) % 4096);
                let parsed = parser.parse(&raw, &filters);
                let start = Instant::now();
                let result = reader
                    .search_preparsed_paginated(&cx, &parsed.query, 10, 0, false)
                    .expect("query the CASS corpus");
                latencies.push(start.elapsed());
                hits += result.hits.len() as u64;
            }
            latencies.sort_unstable();

            let mib = content_bytes as f64 / (1024.0 * 1024.0);
            println!("--- CASS schema path, {DOCUMENTS} docs, {mib:.1} MiB content ---");
            println!(
                "projection  {:>8.2?}  ({:.0} docs/s)",
                projection,
                DOCUMENTS as f64 / projection.as_secs_f64()
            );
            println!(
                "accumulate  {:>8.2?}  ({:.0} docs/s, {:.1} MiB/s)",
                accumulate,
                DOCUMENTS as f64 / accumulate.as_secs_f64(),
                mib / accumulate.as_secs_f64()
            );
            println!(
                "ingest+commit {:>6.2?}  ({:.0} docs/s, {:.1} MiB/s)",
                ingest_total,
                DOCUMENTS as f64 / ingest_total.as_secs_f64(),
                mib / ingest_total.as_secs_f64()
            );
            println!(
                "query p50 {:>8.2?}  p99 {:>8.2?}  max {:>8.2?}  ({hits} hits over 500 queries)",
                latencies[latencies.len() / 2],
                latencies[latencies.len() * 99 / 100],
                latencies[latencies.len() - 1],
            );
        });
    }

    /// A CASS-schema index must ingest and answer queries through the same
    /// writer the shipping five-field shape uses.
    ///
    /// This is the end-to-end claim the whole schema-document path exists to
    /// support: an index whose schema is wider than `IndexableDocument` can
    /// describe still routes through Quill's admission, accumulation, commit,
    /// and search. It asserts a field-scoped match *and* a field-scoped
    /// non-match, so a lowering that ignored field scope entirely would fail
    /// here rather than pass by accident.
    #[test]
    fn cass_schema_index_ingests_and_searches_end_to_end() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().expect("cass index directory");
            let index = crate::index::QuillIndex::create_with_schema(
                &cx,
                directory.path(),
                crate::schema::CASS_SEMANTIC_SCHEMA,
                crate::QuillConfig::default(),
            )
            .await
            .expect("create a CASS-schema index");

            let documents = [
                sample_document(
                    "alpha",
                    0,
                    "claude",
                    "Borrow checker session",
                    "the borrow checker rejected this lifetime in rustc",
                ),
                sample_document(
                    "beta",
                    1,
                    "codex",
                    "Tokenizer throughput",
                    "tokenizer throughput regressed on long input in rustc",
                ),
            ]
            .iter()
            .map(CassDocument::to_schema_document)
            .collect::<Vec<_>>();

            index
                .index_schema_documents(&cx, &documents)
                .await
                .expect("ingest CASS documents");
            index.commit(&cx).await.expect("publish CASS documents");

            // Read through the shipping reader rather than the writer handle:
            // that is the path a consumer actually uses, and it additionally
            // proves the CASS schema survives a reopen from disk.
            let reader = crate::index::QuillSearchIndex::open_with_schema(
                &cx,
                directory.path(),
                crate::schema::CASS_SEMANTIC_SCHEMA,
                crate::QuillConfig::default(),
            )
            .await
            .expect("open a CASS-schema reader");

            let parser = crate::query::CassQueryParser::new(crate::schema::CASS_SEMANTIC_SCHEMA)
                .expect("build the CASS query parser");
            let filters = crate::query::CassQueryFilters::default();

            // `lifetime` appears in exactly one document, and in neither
            // title, so a match here is attributable to the content column.
            let parsed = parser.parse("lifetime", &filters);
            let hit = reader
                .search_preparsed_paginated(&cx, &parsed.query, 10, 0, true)
                .expect("search the CASS index");
            assert_eq!(
                hit.total_count,
                Some(1),
                "exactly one document mentions a lifetime"
            );
            assert_eq!(hit.doc_count, 2, "both documents are published and live");

            // `rustc` is in both documents, so the agent filter is the only
            // thing that can change this count. Asserting all three of
            // unfiltered / matching / non-matching is what distinguishes a
            // filter that restricts from one that is silently ignored (which
            // would answer 2 every time) or always refuses (0 every time).
            let shared = parser.parse("rustc", &filters);
            let shared_hit = reader
                .search_preparsed_paginated(&cx, &shared.query, 10, 0, true)
                .expect("search the CASS index for a shared term");
            assert_eq!(
                shared_hit.total_count,
                Some(2),
                "both documents mention rustc"
            );

            let by_agent = crate::query::CassQueryFilters {
                agents: vec!["codex".to_owned()],
                ..Default::default()
            };
            let scoped = parser.parse("rustc", &by_agent);
            let scoped_hit = reader
                .search_preparsed_paginated(&cx, &scoped.query, 10, 0, true)
                .expect("search the CASS index by agent");
            assert_eq!(
                scoped_hit.total_count,
                Some(1),
                "the agent filter must restrict a term both documents carry"
            );

            let by_absent_agent = crate::query::CassQueryFilters {
                agents: vec!["nobody".to_owned()],
                ..Default::default()
            };
            let absent = parser.parse("rustc", &by_absent_agent);
            let absent_hit = reader
                .search_preparsed_paginated(&cx, &absent.query, 10, 0, true)
                .expect("search the CASS index for an absent agent");
            assert_eq!(
                absent_hit.total_count,
                Some(0),
                "an agent that produced nothing must match nothing"
            );
        });
    }

    fn assert_multilingual_matches(
        cx: &asupersync::Cx,
        reader: &crate::QuillSearchIndex,
        labels: &std::collections::BTreeMap<String, String>,
        raw: &str,
        expected: &[&str],
    ) {
        use std::collections::BTreeSet;

        let parser = crate::query::CassQueryParser::new(crate::schema::CASS_SEMANTIC_SCHEMA)
            .expect("CASS parser");
        let parsed = parser.parse(raw, &crate::query::CassQueryFilters::default());
        let expected: BTreeSet<_> = expected.iter().map(|label| (*label).to_owned()).collect();
        for exact_count in [false, true] {
            let result = reader
                .search_preparsed_paginated(cx, &parsed.query, labels.len() + 1, 0, exact_count)
                .unwrap_or_else(|error| panic!("query {raw:?}, exact={exact_count}: {error}"));
            let actual: BTreeSet<_> = result
                .hits
                .iter()
                .map(|hit| {
                    labels
                        .get(&hit.document_id)
                        .expect("every hit has a fixture identity")
                        .clone()
                })
                .collect();
            assert_eq!(actual, expected, "query {raw:?}, exact={exact_count}");
            assert_eq!(result.hits.len(), expected.len(), "no duplicate hits");
            if exact_count {
                assert_eq!(
                    result.total_count,
                    Some(u64::try_from(expected.len()).expect("fixture count")),
                    "query {raw:?}: exact count"
                );
            }
        }
    }

    /// Expected identities are source labels, independent of the analyzer.
    /// Unicode words retain their letters, while disconnected, reversed,
    /// cross-field and decomposed-mark fragments must not match.
    #[test]
    fn cass_multilingual_retrieval_uses_original_analyzer_positions() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let deep = format!(
                "{} kérlek segits markerkeep",
                "filler ".repeat(CONTENT_PREFIX_MAX_BYTES / 7 + 2)
            );
            let fixtures = [
                ("hungarian", "review", "kérlek segits markerkeep"),
                ("uppercase", "review", "KÉRLEK segits markerkeep"),
                ("accent_collision", "review", "körlek segits markerkeep"),
                ("space_collision", "review", "k rlek segits markerkeep"),
                ("longer_word", "review", "kérlekkel segits markerkeep"),
                ("separated", "review", "k elsewhere rlek segits markerkeep"),
                ("reversed", "review", "rlek k segits markerkeep"),
                ("different_fields", "k", "rlek segits markerkeep"),
                ("decomposed", "review", "ke\u{301}rlek segits markernfd"),
                ("decomposed_gap", "review", "ke elsewhere rlek"),
                ("decomposed_fields", "ke", "rlek"),
                ("singleton_exact", "review", "éx"),
                ("singleton_long", "review", "éxray"),
                ("singleton_interior", "review", "axray"),
                ("at_prefix_limit", "review", "éabcdefghijklmnopqrs"),
                (
                    "at_prefix_limit_long",
                    "review",
                    "éabcdefghijklmnopqrssuffix",
                ),
                ("beyond_prefix_limit", "review", "ézyxwvutsrqponmlkjihg"),
                (
                    "beyond_prefix_limit_long",
                    "review",
                    "ézyxwvutsrqponmlkjihgsuffix",
                ),
                ("french", "review", "élève déjà naïve façade"),
                ("german", "review", "über Straße schön"),
                ("punctuation", "review", "pré-commit l'été"),
                ("dotted_i", "review", "İSTANBUL"),
                ("ascii_i", "review", "istanbul"),
                ("kelvin_sign", "review", "\u{212A}elvin"),
                ("ascii_kelvin", "review", "kelvin"),
                ("cafe", "review", "café"),
                ("cafe_compound", "review", "caféteria"),
                ("cafeteria", "review", "cafeteria"),
                ("cjk", "review", "東京 大阪 中文测试"),
                ("cjk_long", "review", "東京都"),
                ("cjk_split", "review", "東é京"),
                ("cjk_decoy", "review", "東西 京北"),
                ("cjk_fields", "東", "京"),
                ("code", "review", "async-runtime foo_bar alpha"),
                ("flag", "", "cargo --locked"),
                ("flag_gap", "", "cargo build --locked"),
                ("flag_reversed", "", "locked cargo"),
                ("flag_split", "cargo", "locked"),
                ("flag_prefix", "", "cargo --lockedfile"),
                ("flag_compound", "", "cargo --no-default-features"),
                ("flag_words", "", "cargo no default features"),
                ("literal_or", "review", "or markeroperator"),
                ("literal_not", "review", "not markeroperator"),
                ("unrelated", "review", "plain unrelated text"),
                ("deep_content", "review", deep.as_str()),
            ];
            let directory = tempfile::tempdir().expect("multilingual CASS index");
            let config = crate::QuillConfig {
                deterministic_ingest: true,
                tier_fanout: usize::MAX,
                max_visibility_lag_ms: u64::MAX,
                ..crate::QuillConfig::default()
            };
            let writer = crate::QuillIndex::create_with_schema(
                &cx,
                directory.path(),
                crate::schema::CASS_SEMANTIC_SCHEMA,
                config.clone(),
            )
            .await
            .expect("create legacy-analyzer index");
            let documents: Vec<_> = fixtures
                .iter()
                .enumerate()
                .map(|(ordinal, (label, title, content))| {
                    sample_document(
                        label,
                        u64::try_from(ordinal).expect("fixture ordinal"),
                        "codex",
                        title,
                        content,
                    )
                    .to_schema_document()
                })
                .collect();
            let labels: std::collections::BTreeMap<_, _> = documents
                .iter()
                .zip(fixtures.iter())
                .map(|(document, (label, _, _))| (document.id.clone(), (*label).to_owned()))
                .collect();
            for batch in documents.chunks(7) {
                writer
                    .index_schema_documents(&cx, batch)
                    .await
                    .expect("index original source text");
                writer.commit(&cx).await.expect("seal fixture batch");
            }
            drop(writer);
            let reader = crate::QuillSearchIndex::open_with_schema(
                &cx,
                directory.path(),
                crate::schema::CASS_SEMANTIC_SCHEMA,
                config,
            )
            .await
            .expect("reopen without changing the index format");

            let exact = ["hungarian", "uppercase", "deep_content"];
            let word = ["hungarian", "uppercase", "deep_content", "longer_word"];
            for raw in [
                "kérlek",
                "KÉRLEK",
                "kér*",
                "kérl*",
                "kérlek*",
                "kérlek AND markerkeep",
            ] {
                assert_multilingual_matches(&cx, &reader, &labels, raw, &word);
            }
            for raw in ["\"kérlek\"", "\"kérlek segits\"", "\"KÉRLEK, segits\""] {
                assert_multilingual_matches(&cx, &reader, &labels, raw, &exact);
            }
            for (raw, expected) in [
                ("ke\u{301}rlek", &["decomposed"][..]),
                ("ke\u{301}r*", &["decomposed"][..]),
                ("\"ke\u{301}rlek\"", &["decomposed"][..]),
                ("éx", &["singleton_exact", "singleton_long"][..]),
                ("éx*", &["singleton_exact", "singleton_long"][..]),
                ("\"éx\"", &["singleton_exact"][..]),
                ("xé", &[][..]),
                ("xé*", &[][..]),
                (
                    "éabcdefghijklmnopqrs",
                    &["at_prefix_limit", "at_prefix_limit_long"][..],
                ),
                ("\"éabcdefghijklmnopqrs\"", &["at_prefix_limit"][..]),
                ("ézyxwvutsrqponmlkjihg", &["beyond_prefix_limit"][..]),
                (
                    "ézyxwvutsrqponmlkjihg*",
                    &["beyond_prefix_limit", "beyond_prefix_limit_long"][..],
                ),
                ("élève", &["french"][..]),
                ("\"élève déjà\"", &["french"][..]),
                ("façade", &["french"][..]),
                ("über", &["german"][..]),
                ("STRAẞE", &["german"][..]),
                ("schön", &["german"][..]),
                ("\"pré-commit\"", &["punctuation"][..]),
                ("İSTANBUL", &["dotted_i"][..]),
                ("İSTAN*", &["dotted_i"][..]),
                ("istanbul", &["ascii_i"][..]),
                ("\u{212A}elvin", &["kelvin_sign", "ascii_kelvin"][..]),
                ("kelvin", &["kelvin_sign", "ascii_kelvin"][..]),
                ("café*", &["cafe", "cafe_compound"][..]),
                ("\"café\"", &["cafe"][..]),
                ("東京", &["cjk", "cjk_long"][..]),
                ("\"東京\"", &["cjk", "cjk_long"][..]),
                ("中文测试", &["cjk"][..]),
                ("東é京", &["cjk_split"][..]),
                ("\"東é京\"", &["cjk_split"][..]),
                ("async", &["code"][..]),
                ("foo_bar", &["code"][..]),
                (r#""cargo --locked""#, &["flag"][..]),
                (r#""cargo--locked""#, &["flag"][..]),
                (
                    r#""--locked""#,
                    &["flag", "flag_gap", "flag_reversed", "flag_split"][..],
                ),
                (r#""cargo --no-default-features""#, &["flag_compound"][..]),
                (
                    r#"cargo NOT "cargo --locked""#,
                    &[
                        "flag_gap",
                        "flag_reversed",
                        "flag_split",
                        "flag_prefix",
                        "flag_compound",
                        "flag_words",
                    ][..],
                ),
                (r#"cargo OR "--""#, &[][..]),
                ("éOR", &[][..]),
                ("\"éOR\"", &[][..]),
                ("éNOT", &[][..]),
                ("\"éNOT\"", &[][..]),
                ("kérlek AND NOT markerkeep", &[][..]),
                ("(kérlek OR Straße) AND NOT markerkeep", &["german"][..]),
            ] {
                assert_multilingual_matches(&cx, &reader, &labels, raw, expected);
            }

            let complement: Vec<_> = fixtures
                .iter()
                .map(|(label, _, _)| *label)
                .filter(|label| !word.contains(label))
                .collect();
            assert_multilingual_matches(&cx, &reader, &labels, "NOT kérlek", &complement);
            let all: Vec<_> = fixtures.iter().map(|(label, _, _)| *label).collect();
            for raw in ["", " \t\n", "NOT absentasciiword"] {
                assert_multilingual_matches(&cx, &reader, &labels, raw, &all);
            }
        });
    }

    /// An explicit prefix searches the full positional fields, including
    /// completions outside both historical edge-ngram bounds. The plain term
    /// keeps its existing exact/edge-ngram behavior.
    #[test]
    fn explicit_ascii_prefixes_search_complete_fields_with_filters_and_pagination() {
        use std::collections::BTreeSet;

        const PREFIX: &str = "authenticationmiddleware";
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            assert!(PREFIX.len() > 20);
            let directory = tempfile::tempdir().expect("ASCII prefix index");
            let config = crate::QuillConfig {
                deterministic_ingest: true,
                max_ingest_shards: 1,
                tier_fanout: usize::MAX,
                max_visibility_lag_ms: u64::MAX,
                ..crate::QuillConfig::default()
            };
            let writer = crate::QuillIndex::create_with_schema(
                &cx,
                directory.path(),
                crate::schema::CASS_SEMANTIC_SCHEMA,
                config.clone(),
            )
            .await
            .expect("create ASCII prefix writer");
            let padding = "padding ".repeat(CONTENT_PREFIX_MAX_BYTES / 8 + 1);
            let mut documents: Vec<_> = (0_u64..80)
                .map(|ordinal| {
                    let content = format!("sharedmarker {padding}{PREFIX}{ordinal:04}");
                    assert!(
                        !cass_build_content_prefix_and_preview(&content)
                            .0
                            .contains("auth"),
                        "the required match must lie beyond the prefix column"
                    );
                    sample_document(
                        "ascii-prefix",
                        ordinal,
                        if ordinal % 2 == 0 { "codex" } else { "claude" },
                        "fixture",
                        &content,
                    )
                    .to_schema_document()
                })
                .collect();
            for (ordinal, title, content) in [
                (80, format!("{PREFIX}-component"), "sharedmarker".to_owned()),
                (81, "fixture".to_owned(), format!("sharedmarker {PREFIX}")),
                (
                    82,
                    "fixture".to_owned(),
                    format!("sharedmarker not{PREFIX}"),
                ),
                (
                    83,
                    "fixture".to_owned(),
                    "sharedmarker authentication middleware".to_owned(),
                ),
            ] {
                documents.push(
                    sample_document("ascii-prefix", ordinal, "codex", &title, &content)
                        .to_schema_document(),
                );
            }
            for batch in documents.chunks(40) {
                writer
                    .index_schema_documents(&cx, batch)
                    .await
                    .expect("index prefix batch");
                writer.commit(&cx).await.expect("seal prefix batch");
            }
            let parser = crate::query::CassQueryParser::new(crate::schema::CASS_SEMANTIC_SCHEMA)
                .expect("CASS parser");
            let defaults = crate::query::CassQueryFilters::default();
            let scoped = crate::query::CassQueryFilters {
                agents: vec!["codex".to_owned()],
                created_from: Some(1_700_000_020),
                created_to: Some(1_700_000_060),
                ..Default::default()
            };
            let selected: BTreeSet<_> = documents[..82].iter().map(|doc| doc.id.clone()).collect();
            let filtered: BTreeSet<_> = (20..=60)
                .step_by(2)
                .map(|ordinal| documents[ordinal].id.clone())
                .collect();
            let excluded: BTreeSet<_> = documents[82..].iter().map(|doc| doc.id.clone()).collect();
            let exact = BTreeSet::from([documents[80].id.clone(), documents[81].id.clone()]);
            let compound = BTreeSet::from([documents[80].id.clone()]);
            let two_words = BTreeSet::from([documents[83].id.clone()]);
            let empty = BTreeSet::new();
            let single_character: BTreeSet<_> = selected
                .iter()
                .cloned()
                .chain(std::iter::once(documents[83].id.clone()))
                .collect();
            for after_merge in [false, true] {
                let reader = crate::QuillSearchIndex::open_with_schema(
                    &cx,
                    directory.path(),
                    crate::schema::CASS_SEMANTIC_SCHEMA,
                    config.clone(),
                )
                .await
                .expect("reopen ASCII prefix index");
                for (raw, filters, expected) in [
                    (format!("{PREFIX}*"), &defaults, &selected),
                    ("authenticationm*".to_owned(), &defaults, &selected),
                    ("auth*".to_owned(), &defaults, &single_character),
                    ("a*".to_owned(), &defaults, &single_character),
                    (format!("{}*", PREFIX.to_uppercase()), &defaults, &selected),
                    (format!("{PREFIX}-*"), &defaults, &compound),
                    ("authentication--mid*".to_owned(), &defaults, &two_words),
                    (
                        "authentication--middleware".to_owned(),
                        &defaults,
                        &two_words,
                    ),
                    ("middleware-".to_owned(), &defaults, &two_words),
                    ("middleware--authentication".to_owned(), &defaults, &empty),
                    (
                        "middleware- NOT authentication--mid*".to_owned(),
                        &defaults,
                        &empty,
                    ),
                    (format!("{PREFIX}*"), &scoped, &filtered),
                    ("auth*".to_owned(), &scoped, &filtered),
                    ("a*".to_owned(), &scoped, &filtered),
                    (format!("sharedmarker NOT {PREFIX}*"), &defaults, &excluded),
                    (PREFIX.to_owned(), &defaults, &exact),
                    (format!("\"{PREFIX}*\""), &defaults, &exact),
                ] {
                    let parsed = parser.parse(&raw, filters);
                    for exact_count in [false, true] {
                        let result = reader
                            .search_preparsed_paginated(
                                &cx,
                                &parsed.query,
                                documents.len(),
                                0,
                                exact_count,
                            )
                            .expect("complete ASCII prefix result");
                        let actual: BTreeSet<_> = result
                            .hits
                            .iter()
                            .map(|hit| hit.document_id.clone())
                            .collect();
                        assert_eq!(&actual, expected, "{raw:?}, merged={after_merge}");
                        assert_eq!(
                            result.hits.len(),
                            expected.len(),
                            "prefix union cannot duplicate rows"
                        );
                        assert_eq!(
                            result.total_count,
                            exact_count.then(|| u64::try_from(expected.len()).expect("count"))
                        );
                        let offset = result.hits.len().min(51);
                        let end = result.hits.len().min(offset + 17);
                        let page = reader
                            .search_preparsed_paginated(&cx, &parsed.query, 17, offset, exact_count)
                            .expect("complete ASCII prefix page");
                        assert_eq!(page.hits.as_ref(), &result.hits[offset..end]);
                        assert_eq!(page.total_count, result.total_count);
                    }
                }
                drop(reader);
                if !after_merge {
                    let snapshot = writer.snapshot().expect("unmerged prefix snapshot");
                    assert!(snapshot.segments().len() >= 2);
                    let inputs: Vec<_> = snapshot
                        .segments()
                        .iter()
                        .map(|segment| segment.manifest().segment_id)
                        .collect();
                    let mut output = 0x0C0A_7300_u64;
                    while inputs.contains(&output) {
                        output += 1;
                    }
                    drop(snapshot);
                    writer
                        .concat_merge(&cx, &inputs, output, 1_700_000_000)
                        .await
                        .expect("merge ASCII prefix index");
                }
            }
        });
    }

    /// Prefix completion must not inherit the generic parser's 50-term cap,
    /// depend on the bounded prefix column, or lose phrase positions. Merging
    /// changes dictionary layout but must preserve membership and pagination.
    #[test]
    fn cass_multilingual_prefixes_are_complete_and_positional_across_merge() {
        use std::collections::BTreeSet;

        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().expect("CASS prefix completeness index");
            let config = crate::QuillConfig {
                deterministic_ingest: true,
                max_ingest_shards: 1,
                tier_fanout: usize::MAX,
                max_visibility_lag_ms: u64::MAX,
                ..crate::QuillConfig::default()
            };
            let writer = crate::QuillIndex::create_with_schema(
                &cx,
                directory.path(),
                crate::schema::CASS_SEMANTIC_SCHEMA,
                config.clone(),
            )
            .await
            .expect("create prefix completeness writer");
            let mut documents: Vec<_> = (0_u64..128)
                .map(|ordinal| {
                    let content = if ordinal == 127 {
                        format!(
                            "{} kér{ordinal:04} selected",
                            "filler ".repeat(CONTENT_PREFIX_MAX_BYTES / 7 + 2)
                        )
                    } else if ordinal == 0 {
                        "kér0000 kér0001 selected".to_owned()
                    } else {
                        format!("kér{ordinal:04} selected")
                    };
                    sample_document(
                        &format!("prefix-{ordinal:03}"),
                        ordinal,
                        "codex",
                        "fixture",
                        &content,
                    )
                    .to_schema_document()
                })
                .collect();
            let selected: BTreeSet<_> = documents
                .iter()
                .map(|document| document.id.clone())
                .collect();
            for (label, title, content) in [
                ("separated-prefix", "fixture", "k elsewhere r0000"),
                ("reversed-prefix", "fixture", "r0001 k"),
                ("cross-field-prefix", "k", "r0002"),
            ] {
                documents
                    .push(sample_document(label, 0, "codex", title, content).to_schema_document());
            }
            let all: BTreeSet<_> = documents
                .iter()
                .map(|document| document.id.clone())
                .collect();
            // Only the decoys contain a standalone token beginning with r.
            let ascii_prefix_decoys: BTreeSet<_> = all.difference(&selected).cloned().collect();
            let no_matches = BTreeSet::new();
            for batch in documents.chunks(64) {
                writer
                    .index_schema_documents(&cx, batch)
                    .await
                    .expect("index prefix batch");
                writer.commit(&cx).await.expect("seal prefix batch");
            }
            let parser = crate::query::CassQueryParser::new(crate::schema::CASS_SEMANTIC_SCHEMA)
                .expect("CASS parser");
            for after_merge in [false, true] {
                let reader = crate::QuillSearchIndex::open_with_schema(
                    &cx,
                    directory.path(),
                    crate::schema::CASS_SEMANTIC_SCHEMA,
                    config.clone(),
                )
                .await
                .expect("open prefix snapshot");
                for (raw, expected) in [
                    ("kér", &selected),
                    ("kér*", &selected),
                    ("KÉR*", &selected),
                    ("*ér*", &selected),
                    ("ér*", &no_matches),
                    ("r*", &ascii_prefix_decoys),
                    ("selected OR r*", &all),
                ] {
                    let parsed = parser.parse(raw, &crate::query::CassQueryFilters::default());
                    for exact_count in [false, true] {
                        let result = reader
                            .search_preparsed_paginated(
                                &cx,
                                &parsed.query,
                                documents.len(),
                                0,
                                exact_count,
                            )
                            .expect("complete CASS prefix search");
                        let actual: BTreeSet<_> = result
                            .hits
                            .iter()
                            .map(|hit| hit.document_id.clone())
                            .collect();
                        assert_eq!(actual, *expected, "{raw:?}, merged={after_merge}");
                        assert_eq!(
                            result.hits.len(),
                            expected.len(),
                            "completion unions must not duplicate rows"
                        );
                        if exact_count {
                            assert_eq!(
                                result.total_count,
                                Some(u64::try_from(expected.len()).expect("fixture count"))
                            );
                        }
                        let page = reader
                            .search_preparsed_paginated(&cx, &parsed.query, 23, 51, exact_count)
                            .expect("page beyond the old 50-completion limit");
                        let start = 51.min(result.hits.len());
                        let end = 74.min(result.hits.len());
                        assert_eq!(
                            page.hits.as_ref(),
                            &result.hits[start..end],
                            "stable prefix pagination"
                        );
                        if exact_count {
                            assert_eq!(page.total_count, result.total_count);
                        }
                    }
                }
                drop(reader);
                if !after_merge {
                    let snapshot = writer.snapshot().expect("prefix segment snapshot");
                    assert!(snapshot.segments().len() >= 2);
                    let inputs: Vec<_> = snapshot
                        .segments()
                        .iter()
                        .map(|segment| segment.manifest().segment_id)
                        .collect();
                    let mut output = 0x0C0A_7100_u64;
                    while inputs.contains(&output) {
                        output += 1;
                    }
                    drop(snapshot);
                    writer
                        .concat_merge(&cx, &inputs, output, 1_700_000_000)
                        .await
                        .expect("merge prefix dictionaries");
                    assert_eq!(
                        writer.snapshot().expect("merged snapshot").segments().len(),
                        1
                    );
                }
            }
        });
    }

    /// The documented limit is per field and per immutable leaf. At the
    /// boundary all completions are searchable; the next completion refuses
    /// the whole query, including complements and otherwise successful ORs.
    #[test]
    fn cass_multilingual_prefix_budget_is_complete_or_errors_without_partial_results() {
        use std::collections::BTreeSet;

        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().expect("CASS prefix budget index");
            let config = crate::QuillConfig {
                deterministic_ingest: true,
                max_ingest_shards: 1,
                tier_fanout: usize::MAX,
                max_visibility_lag_ms: u64::MAX,
                ..crate::QuillConfig::default()
            };
            let writer = crate::QuillIndex::create_with_schema(
                &cx,
                directory.path(),
                crate::schema::CASS_SEMANTIC_SCHEMA,
                config.clone(),
            )
            .await
            .expect("create prefix budget writer");
            // Give each prefix its own indexed words so every query reaches the
            // same per-field completion boundary against whole Unicode tokens.
            let documents: Vec<_> = (0_u64..1_025)
                .map(|ordinal| {
                    sample_document(
                        "prefix-budget",
                        ordinal,
                        "codex",
                        "fixture",
                        &format!("kér{ordinal:04} ér{ordinal:04} r{ordinal:04} selected"),
                    )
                    .to_schema_document()
                })
                .collect();
            // Seed the scalar accumulator, then keep batches below the bulk
            // parallel route so the boundary is exercised in a single leaf.
            writer
                .index_schema_documents(&cx, &documents[..1])
                .await
                .expect("seed prefix corpus");
            for batch in documents[1..1_024].chunks(64) {
                writer
                    .index_schema_documents(&cx, batch)
                    .await
                    .expect("index bounded prefix batch");
            }
            writer
                .commit(&cx)
                .await
                .expect("seal exactly 1024 completions");
            assert_eq!(
                writer
                    .snapshot()
                    .expect("boundary snapshot")
                    .segments()
                    .len(),
                1
            );
            let parser = crate::query::CassQueryParser::new(crate::schema::CASS_SEMANTIC_SCHEMA)
                .expect("CASS parser");
            for count in [1_024, 1_025] {
                if count == 1_025 {
                    writer
                        .index_schema_documents(&cx, &documents[1_024..])
                        .await
                        .expect("add one distinct completion");
                    writer
                        .commit(&cx)
                        .await
                        .expect("seal the second prefix leaf");
                    assert_eq!(
                        writer
                            .snapshot()
                            .expect("two-leaf snapshot")
                            .segments()
                            .len(),
                        2
                    );
                }
                let reader = crate::QuillSearchIndex::open_with_schema(
                    &cx,
                    directory.path(),
                    crate::schema::CASS_SEMANTIC_SCHEMA,
                    config.clone(),
                )
                .await
                .expect("read per-leaf prefix boundary");
                let expected: BTreeSet<_> = documents[..count]
                    .iter()
                    .map(|document| document.id.clone())
                    .collect();
                for raw in ["kér", "kér*", "ér*", "r*"] {
                    let parsed = parser.parse(raw, &crate::query::CassQueryFilters::default());
                    let result = reader
                        .search_preparsed_paginated(&cx, &parsed.query, count + 1, 0, true)
                        .expect("all per-leaf completions within the bound must be returned");
                    let actual: BTreeSet<_> = result
                        .hits
                        .iter()
                        .map(|hit| hit.document_id.clone())
                        .collect();
                    assert_eq!(actual, expected, "{raw:?}, corpus={count}");
                    assert_eq!(
                        result.total_count,
                        Some(u64::try_from(count).expect("fixture count"))
                    );
                }
            }
            let snapshot = writer.snapshot().expect("pre-merge budget snapshot");
            let inputs: Vec<_> = snapshot
                .segments()
                .iter()
                .map(|segment| segment.manifest().segment_id)
                .collect();
            let mut output = 0x0C0A_7200_u64;
            while inputs.contains(&output) {
                output += 1;
            }
            drop(snapshot);
            writer
                .concat_merge(&cx, &inputs, output, 1_700_000_001)
                .await
                .expect("merge to 1025 completions in one leaf");
            assert_eq!(
                writer
                    .snapshot()
                    .expect("over-budget snapshot")
                    .segments()
                    .len(),
                1
            );
            let reader = crate::QuillSearchIndex::open_with_schema(
                &cx,
                directory.path(),
                crate::schema::CASS_SEMANTIC_SCHEMA,
                config,
            )
            .await
            .expect("open over-budget prefix leaf");
            for raw in [
                "kér",
                "kér*",
                "ér*",
                "NOT kér*",
                "NOT NOT kér*",
                "selected OR kér*",
                "selected OR NOT kér*",
                "absentfixedterm AND kér*",
                "r*",
                "NOT r*",
                "selected OR r*",
                "selected OR NOT r*",
                "absentfixedterm AND r*",
            ] {
                let parsed = parser.parse(raw, &crate::query::CassQueryFilters::default());
                for exact_count in [false, true] {
                    let error = reader
                        .search_preparsed_paginated(&cx, &parsed.query, 10, 0, exact_count)
                        .expect_err(
                            "over-budget prefix must never yield partial results or match-all",
                        );
                    assert!(
                        matches!(
                            &error,
                            crate::QuillIndexError::Dictionary(
                                crate::TermDictionaryError::GlobExpansionLimitExceeded {
                                    field_ord: field::CONTENT,
                                    limit: 1_024,
                                    actual: 1_025,
                                }
                            )
                        ),
                        "{raw:?}, exact={exact_count}: {error}"
                    );
                }
            }
            let quoted = parser.parse("\"kér\"", &crate::query::CassQueryFilters::default());
            let exact = reader
                .search_preparsed_paginated(&cx, &quoted.query, 10, 0, true)
                .expect("exact phrases do not expand prefixes");
            assert!(exact.hits.is_empty());
            assert_eq!(exact.total_count, Some(0));
        });
    }

    #[test]
    fn cass_multilingual_unrepresentable_input_cannot_browse_or_invert_to_all() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().expect("fail-closed CASS index");
            let writer = crate::QuillIndex::create_with_schema(
                &cx,
                directory.path(),
                crate::schema::CASS_SEMANTIC_SCHEMA,
                crate::QuillConfig::default(),
            )
            .await
            .expect("create CASS writer");
            let documents = [
                sample_document("matching", 0, "codex", "review", "alpha kérlek")
                    .to_schema_document(),
                sample_document("other", 1, "claude", "review", "unrelated document")
                    .to_schema_document(),
            ];
            writer
                .index_schema_documents(&cx, &documents)
                .await
                .expect("index fail-closed fixture");
            writer.commit(&cx).await.expect("publish fixture");
            let reader = crate::QuillSearchIndex::open_with_schema(
                &cx,
                directory.path(),
                crate::schema::CASS_SEMANTIC_SCHEMA,
                crate::QuillConfig::default(),
            )
            .await
            .expect("open fail-closed reader");
            let parser = crate::query::CassQueryParser::new(crate::schema::CASS_SEMANTIC_SCHEMA)
                .expect("CASS parser");
            let default_filters = crate::query::CassQueryFilters::default();
            let scoped = crate::query::CassQueryFilters {
                agents: vec!["codex".to_owned()],
                ..Default::default()
            };
            for raw in [
                "\u{301}",
                "\"\u{301}\"",
                "\u{301}*",
                "😀",
                "!!!",
                "\"!!!\"",
                "\"\"",
                "*",
                "***",
                "AND",
                "OR",
                "NOT",
                "()",
                "NOT \u{301}",
                "NOT 😀",
                "NOT !!!",
                "NOT \"\"",
                r#""alpha ***""#,
                r#"alpha OR "* kérlek""#,
                r#"NOT "alpha ** kérlek""#,
                "alpha OR NOT \u{301}",
                "alpha AND 😀",
                "alpha OR 😀",
                "NOT (alpha OR \u{301})",
                "alpha AND ()",
                "alpha OR (AND OR NOT)",
                "NOT (alpha AND ())",
                "(alpha OR ()) AND kérlek",
                "alpha (( ))",
                "alpha AND (",
                "*ke\u{301}rlek",
                "*ke\u{301}rlek*",
                "ké*東rlek",
                "NOT *ke\u{301}rlek",
            ] {
                for filters in [&default_filters, &scoped] {
                    let parsed = parser.parse(raw, filters);
                    assert!(
                        !parsed.diagnostics.is_empty(),
                        "{raw:?}: unsupported or empty operands require an explanation"
                    );
                    let result = reader
                        .search_preparsed_paginated(&cx, &parsed.query, 10, 0, true)
                        .unwrap_or_else(|error| panic!("fail-closed query {raw:?}: {error}"));
                    assert!(result.hits.is_empty(), "{raw:?}: must not return documents");
                    assert_eq!(result.total_count, Some(0), "{raw:?}: count must be zero");
                }
            }
        });
    }

    /// Opt-in large-index measurement. The quoted ASCII-fragment A/A controls
    /// and equivalent quoted accented query measure normalization overhead.
    /// The implicit-prefix query is a separate workload, not an equivalent
    /// exact-query comparison. No speedup against an older binary is claimed.
    /// Corpus construction is streamed in small batches.
    ///
    /// `CASS_MULTILINGUAL_PERF_DOCS=100000` (default) or 1000000; run with:
    /// ```sh
    /// cargo test -p frankensearch-quill --release cass_multilingual_query_scaling -- --ignored --nocapture
    /// ```
    #[test]
    #[ignore = "large-index measurement; run explicitly under --release --ignored"]
    fn cass_multilingual_query_scaling() {
        use std::collections::BTreeSet;
        use std::time::Instant;

        let parse_count = |name: &str, default: usize| {
            std::env::var(name)
                .map_or(Ok(default), |raw| raw.parse::<usize>())
                .unwrap_or_else(|error| panic!("{name} must be an integer: {error}"))
        };
        let document_count = parse_count("CASS_MULTILINGUAL_PERF_DOCS", 100_000);
        let rounds = parse_count("CASS_MULTILINGUAL_PERF_ROUNDS", 31);
        assert!((100..=1_000_000).contains(&document_count));
        assert!((5..=10_000).contains(&rounds));

        asupersync::test_utils::run_test_with_cx(move |cx| async move {
            let directory = tempfile::tempdir().expect("large multilingual index");
            let config = crate::QuillConfig {
                deterministic_ingest: true,
                max_ingest_shards: 1,
                tier_fanout: usize::MAX,
                max_visibility_lag_ms: u64::MAX,
                ..crate::QuillConfig::default()
            };
            let writer = crate::QuillIndex::create_with_schema(
                &cx,
                directory.path(),
                crate::schema::CASS_SEMANTIC_SCHEMA,
                config.clone(),
            )
            .await
            .expect("create scalable CASS index");
            let ingest_started = Instant::now();
            let mut expected_ids = BTreeSet::new();
            for start in (0..document_count).step_by(500) {
                let end = (start + 500).min(document_count);
                let mut batch = Vec::with_capacity(end - start);
                for ordinal in start..end {
                    let words = match ordinal % 100 {
                        0 => "kérlek markerselected",
                        1..=10 => "k unrelated rlek markerseparated",
                        11..=20 => "rlek k markerreversed",
                        21..=25 => "東京 中文测试",
                        26..=30 => "café Straße façade",
                        _ => "normal conversation source code content",
                    };
                    let content = format!(
                        "session token{:04} revision{:03} {words}",
                        ordinal % 4_096,
                        (ordinal * 7) % 251
                    );
                    let document = sample_document(
                        "multilingual-perf",
                        u64::try_from(ordinal).expect("benchmark ordinal"),
                        if ordinal % 2 == 0 { "codex" } else { "claude" },
                        "measurement session",
                        &content,
                    )
                    .to_schema_document();
                    if ordinal % 100 == 0 {
                        expected_ids.insert(document.id.clone());
                    }
                    batch.push(document);
                }
                writer
                    .index_schema_documents(&cx, &batch)
                    .await
                    .expect("ingest streamed multilingual batch");
                if end % 10_000 == 0 || end == document_count {
                    writer.commit(&cx).await.expect("seal streamed corpus");
                }
            }
            let ingest_elapsed = ingest_started.elapsed();
            let segments = writer
                .snapshot()
                .expect("published benchmark")
                .segments()
                .len();
            drop(writer);

            let reader = crate::QuillSearchIndex::open_with_schema(
                &cx,
                directory.path(),
                crate::schema::CASS_SEMANTIC_SCHEMA,
                config,
            )
            .await
            .expect("reopen scalable CASS index");
            assert_eq!(
                reader.doc_count().expect("benchmark document count"),
                u64::try_from(document_count).expect("benchmark count")
            );
            let parser = crate::query::CassQueryParser::new(crate::schema::CASS_SEMANTIC_SCHEMA)
                .expect("CASS parser");
            let filters = crate::query::CassQueryFilters::default();
            let queries = [
                ("aligned_phrase", "\"k rlek\""),
                ("aligned_phrase_repeat", "\"k rlek\""),
                ("accented_phrase", "\"kérlek\""),
                ("accented_word", "kérlek"),
                ("ascii_control", "markerselected"),
            ];

            // Check the whole independent identity set before measuring a small
            // ranked page. Equal counts alone could hide offset or false-positive
            // errors, especially in the frequent one-letter-fragment decoys.
            let mut first_full_count_ms = Vec::with_capacity(queries.len());
            let mut aligned_hits = None;
            for (name, raw) in queries {
                let started = Instant::now();
                let parsed = parser.parse(raw, &filters);
                let result = reader
                    .search_preparsed_paginated(&cx, &parsed.query, expected_ids.len() + 1, 0, true)
                    .expect("validate complete benchmark result set");
                first_full_count_ms.push(started.elapsed().as_secs_f64() * 1_000.0);
                let actual: BTreeSet<_> = result
                    .hits
                    .iter()
                    .map(|hit| hit.document_id.clone())
                    .collect();
                assert_eq!(actual, expected_ids, "benchmark query {name}");
                assert_eq!(
                    result.total_count,
                    Some(u64::try_from(expected_ids.len()).expect("match count")),
                    "benchmark exact count {name}"
                );
                if name == "aligned_phrase" {
                    aligned_hits = Some(result.hits.clone());
                } else if name == "accented_phrase" {
                    assert_eq!(
                        Some(&result.hits),
                        aligned_hits.as_ref(),
                        "equivalent quoted queries must retain order and scores"
                    );
                }
            }

            let mut samples: Vec<Vec<std::time::Duration>> =
                queries.iter().map(|_| Vec::with_capacity(rounds)).collect();
            for round in 0..rounds {
                // Rotate the first query to avoid always favoring one arm's
                // cache warmth. Both A/A controls use the live parser and index.
                for turn in 0..queries.len() {
                    let query_index = (round + turn) % queries.len();
                    let started = Instant::now();
                    let parsed = parser.parse(queries[query_index].1, &filters);
                    let result = reader
                        .search_preparsed_paginated(&cx, &parsed.query, 20, 0, false)
                        .expect("measure multilingual query");
                    samples[query_index].push(started.elapsed());
                    assert_eq!(result.hits.len(), expected_ids.len().min(20));
                    let _ = std::hint::black_box(result);
                }
            }
            for sample in &mut samples {
                sample.sort_unstable();
            }
            let measurements: Vec<_> = queries
                .iter()
                .enumerate()
                .map(|(index, (name, raw))| {
                    let sample = &samples[index];
                    serde_json::json!({
                        "name": name,
                        "query": raw,
                        "first_full_count_ms": first_full_count_ms[index],
                        "warm_p50_us": sample[rounds / 2].as_secs_f64() * 1_000_000.0,
                        "warm_p95_us": sample[rounds * 95 / 100].as_secs_f64() * 1_000_000.0,
                        "warm_max_us": sample[rounds - 1].as_secs_f64() * 1_000_000.0,
                    })
                })
                .collect();
            println!(
                "{}",
                serde_json::json!({
                    "probe": "cass_multilingual_query_scaling",
                    "documents": document_count,
                    "segments": segments,
                    "expected_matches": expected_ids.len(),
                    "rounds": rounds,
                    "ingest_ms": ingest_elapsed.as_secs_f64() * 1_000.0,
                    "aligned_repeat_over_aligned_p50": samples[1][rounds / 2].as_secs_f64()
                        / samples[0][rounds / 2].as_secs_f64(),
                    "accented_phrase_over_aligned_p50": samples[2][rounds / 2].as_secs_f64()
                        / samples[0][rounds / 2].as_secs_f64(),
                    "measurements": measurements,
                })
            );
        });
    }

    /// A word with an accented Latin letter must find the document it came from.
    ///
    /// The index and query analyzer retain Unicode word runs, lowercase their
    /// complete text (including the dotted-I expansion), and split repeated
    /// hyphens consistently. An absent word still matches nothing.
    #[test]
    fn cass_accented_latin_words_match_complete_indexed_words() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().expect("cass index directory");
            let index = crate::index::QuillIndex::create_with_schema(
                &cx,
                directory.path(),
                crate::schema::CASS_SEMANTIC_SCHEMA,
                crate::QuillConfig::default(),
            )
            .await
            .expect("create a CASS-schema index");
            let documents = [
                sample_document(
                    "hu",
                    0,
                    "claude",
                    "Mentés",
                    "Kérlek ellenőrizd a mentést İstanbulban",
                ),
                sample_document("en", 1, "codex", "Backup", "please check the backup"),
            ]
            .iter()
            .map(CassDocument::to_schema_document)
            .collect::<Vec<_>>();
            index
                .index_schema_documents(&cx, &documents)
                .await
                .expect("ingest CASS documents");
            index.commit(&cx).await.expect("publish CASS documents");
            let reader = crate::index::QuillSearchIndex::open_with_schema(
                &cx,
                directory.path(),
                crate::schema::CASS_SEMANTIC_SCHEMA,
                crate::QuillConfig::default(),
            )
            .await
            .expect("open a CASS-schema reader");
            let parser = crate::query::CassQueryParser::new(crate::schema::CASS_SEMANTIC_SCHEMA)
                .expect("build the CASS query parser");
            let filters = crate::query::CassQueryFilters::default();

            for (query, expected) in [
                ("kérlek", 1),
                ("Kérlek", 1),
                ("ellenőrizd", 1),
                ("mentést", 1),
                ("İstanbulban", 1),
                ("kérlek--mentést", 1),
                ("\"kérlek ellenőrizd\"", 1),
                ("\"ellenőrizd kérlek\"", 0),
                ("kér*", 1),
                ("kérlek AND backup", 0),
                ("kérlek OR backup", 2),
                ("please", 1),
                ("привет", 0),
            ] {
                let parsed = parser.parse(query, &filters);
                let hit = reader
                    .search_preparsed_paginated(&cx, &parsed.query, 10, 0, true)
                    .expect("search the CASS index");
                assert_eq!(hit.total_count, Some(expected), "query {query:?}");
            }
        });
    }

    /// GH cass#586: indexing, publishing, reopening, and searching must retain
    /// Unicode words in both borrowed ingest and the query analyzer.
    #[test]
    fn cass_unicode_word_runs_survive_persistence_and_lexical_queries() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let long_prefix = "проверкадлинногоназваниясервера";
            assert!(long_prefix.chars().count() > 20);
            let deep = format!(
                "{} {long_prefix}завершена",
                "filler ".repeat(CONTENT_PREFIX_MAX_BYTES / 7 + 2)
            );
            let expanding_case = "İ".repeat(128);
            let fixtures = [
                ("ru_user", "Проверь сервер и перезапусти nginx"),
                ("ru_assistant", "Сервер перезапущен, nginx отвечает 200."),
                ("ru_greeting", "Привет, как дела? Hello world"),
                ("compound", "СЕВЕРО-ЗАПАДНЫЙ"),
                ("ukrainian", "Український пошук"),
                ("arabic", "مرحبا بالعالم"),
                ("greek", "ΚΟΣΜΟΣ ΟΣ"),
                ("mixed_cjk", "сервер東京"),
                ("ascii_decoy", "server privet"),
                ("deep", deep.as_str()),
                ("case_expansion", expanding_case.as_str()),
            ];
            let directory = tempfile::tempdir().expect("Unicode CASS directory");
            let config = crate::QuillConfig {
                deterministic_ingest: true,
                tier_fanout: usize::MAX,
                max_visibility_lag_ms: u64::MAX,
                ..crate::QuillConfig::default()
            };
            let writer = crate::QuillIndex::create_with_schema(
                &cx,
                directory.path(),
                crate::schema::CASS_SEMANTIC_SCHEMA,
                config.clone(),
            )
            .await
            .expect("create Unicode index");
            let documents = fixtures
                .iter()
                .enumerate()
                .map(|(ordinal, (label, content))| {
                    sample_document(
                        label,
                        u64::try_from(ordinal).expect("fixture ordinal"),
                        "claude",
                        "",
                        content,
                    )
                    .to_schema_document()
                })
                .collect::<Vec<_>>();
            let labels = documents
                .iter()
                .zip(&fixtures)
                .map(|(document, (label, _))| (document.id.clone(), (*label).to_owned()))
                .collect();
            writer
                .index_schema_documents(&cx, &documents)
                .await
                .expect("index Unicode documents");
            writer.commit(&cx).await.expect("publish Unicode documents");
            drop(writer);
            let reader = crate::QuillSearchIndex::open_with_schema(
                &cx,
                directory.path(),
                crate::schema::CASS_SEMANTIC_SCHEMA,
                config,
            )
            .await
            .expect("reopen persisted Unicode index");
            for (raw, expected) in [
                ("сервер", &["ru_user", "ru_assistant", "mixed_cjk"][..]),
                ("СЕРВЕР", &["ru_user", "ru_assistant", "mixed_cjk"]),
                ("серв*", &["ru_user", "ru_assistant", "mixed_cjk"]),
                ("*ервер", &["ru_user", "ru_assistant", "mixed_cjk"]),
                ("*ерв*", &["ru_user", "ru_assistant", "mixed_cjk", "deep"]),
                ("се*вер", &["ru_user", "ru_assistant", "mixed_cjk"]),
                ("привет", &["ru_greeting"]),
                ("\"проверь сервер\"", &["ru_user"]),
                ("\"сервер проверь\"", &[]),
                ("сервер AND nginx", &["ru_user", "ru_assistant"]),
                ("сервер NOT проверь", &["ru_assistant", "mixed_cjk"]),
                ("сервер東京", &["mixed_cjk"]),
                ("東京серв*", &["mixed_cjk"]),
                ("северо-западный", &["compound"]),
                ("северо", &["compound"]),
                ("западный", &["compound"]),
                ("УКРАЇНСЬКИЙ", &["ukrainian"]),
                ("مرحبا", &["arabic"]),
                ("ΚΟΣΜΟΣ", &["greek"]),
                ("\"ΟΣ\"", &["greek"]),
                ("nginx", &["ru_user", "ru_assistant"]),
                ("Hello", &["ru_greeting"]),
            ] {
                assert_multilingual_matches(&cx, &reader, &labels, raw, expected);
            }
            assert_multilingual_matches(
                &cx,
                &reader,
                &labels,
                &format!("{long_prefix}*"),
                &["deep"],
            );
            assert_multilingual_matches(
                &cx,
                &reader,
                &labels,
                &format!("\"{expanding_case}\""),
                &["case_expansion"],
            );
        });
    }

    /// Exercise the real positional and Boolean scorers, including documents
    /// that the illustrative all-fields/prefix-fragment conjunction admitted.
    #[test]
    fn cass_unicode_queries_keep_field_scope_phrases_and_boolean_semantics() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().expect("CASS fixture directory");
            let index = crate::index::QuillIndex::create_with_schema(
                &cx,
                directory.path(),
                crate::schema::CASS_SEMANTIC_SCHEMA,
                crate::QuillConfig::default(),
            )
            .await
            .expect("create CASS index");
            let rows = [
                (
                    "Mentés",
                    "Kérlek nézd ellenőrizd a mentést İstanbulban 日本語",
                ),
                ("Backup", "please check backup"),
                ("", "k unrelated rlek n intervening zd"),
                ("k", "rlek 日本語"),
                ("", "k rleking 日本語"),
                ("", "nézd kérlek"),
                ("", "Straße déjà zażółć příliš"),
                ("", "STRASSE istanbul"),
                ("", "İstanbul"),
                ("", "ke\u{301}rlek"),
                ("", "café"),
                ("", "cafeteria"),
                ("kérlek nézd", "other content"),
                ("", "unrelated"),
            ];
            let documents = rows
                .iter()
                .enumerate()
                .map(|(ordinal, (title, content))| {
                    sample_document(
                        &format!("source-{ordinal}"),
                        u64::try_from(ordinal).expect("fixture ordinal"),
                        if ordinal == 0 { "cláude" } else { "codex" },
                        title,
                        content,
                    )
                    .to_schema_document()
                })
                .collect::<Vec<_>>();
            let ids = documents
                .iter()
                .enumerate()
                .map(|(ordinal, document)| (document.id.clone(), ordinal))
                .collect::<std::collections::BTreeMap<_, _>>();
            index
                .index_schema_documents(&cx, &documents)
                .await
                .expect("index fixture");
            index.commit(&cx).await.expect("seal fixture");
            drop(index);
            let reader = crate::index::QuillSearchIndex::open_with_schema(
                &cx,
                directory.path(),
                crate::schema::CASS_SEMANTIC_SCHEMA,
                crate::QuillConfig::default(),
            )
            .await
            .expect("reopen unchanged durable index");
            let parser = crate::query::CassQueryParser::new(crate::schema::CASS_SEMANTIC_SCHEMA)
                .expect("CASS parser");
            let filters = crate::query::CassQueryFilters::default();
            let check =
                |raw: &str, filters: &crate::query::CassQueryFilters, expected: &[usize]| {
                    let parsed = parser.parse(raw, filters);
                    let result = reader
                        .search_preparsed_paginated(&cx, &parsed.query, rows.len(), 0, true)
                        .expect("query must execute without a scorer error");
                    let mut actual = result
                        .hits
                        .iter()
                        .map(|hit| *ids.get(&hit.document_id).expect("known fixture identity"))
                        .collect::<Vec<_>>();
                    actual.sort_unstable();
                    assert_eq!(actual, expected, "query {raw:?}");
                    assert_eq!(
                        result.total_count,
                        Some(u64::try_from(expected.len()).expect("fixture count")),
                        "count {raw:?}"
                    );
                };
            for (raw, expected) in [
                // Complete Unicode words must not match ASCII fragments in
                // rows 2–4, even when those fragments happen to be adjacent.
                ("kérlek", &[0, 5, 12][..]),
                ("KÉRLEK", &[0, 5, 12]),
                ("\"kérlek\"", &[0, 5, 12]),
                ("\"kérlek nézd\"", &[0, 12]),
                ("\"nézd kérlek\"", &[5]),
                ("\"kérlek 日本語\"", &[0]),
                (
                    "NOT \"kérlek nézd\"",
                    &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13],
                ),
                (
                    "NOT \"nézd kérlek\"",
                    &[0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13],
                ),
                (
                    "NOT \"kérlek backup\"",
                    &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13],
                ),
                ("backup AND NOT \"kérlek nézd\"", &[1]),
                ("kér*", &[0, 5, 12]),
                ("kérl*", &[0, 5, 12]),
                ("(kérlek OR backup) NOT mentés", &[1, 5, 12]),
                ("NOT NOT kérlek", &[0, 5, 12]),
                ("backup AND NOT kérlek", &[1]),
                (r#"kérlek AND"kérlek nézd""#, &[0, 12]),
                (r#"backup oR"kérlek nézd""#, &[0, 1, 12]),
                (r#"kérlek NOT"kérlek nézd""#, &[5]),
                (
                    r#"NOT"kérlek nézd""#,
                    &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13],
                ),
                (r#""NOT kérlek nézd""#, &[]),
                ("backup OR kérlek AND mentés", &[0, 1]),
                ("Straße", &[6]),
                ("STRAẞE", &[6]),
                ("STRASSE", &[7]),
                ("DÉJÀ", &[6]),
                ("ZAŻÓŁĆ", &[6]),
                ("PŘÍLIŠ", &[6]),
                ("İstanbul", &[0, 8]),
                ("İstan*", &[0, 8]),
                ("istanbul", &[7]),
                ("ke\u{301}rlek", &[9]),
                ("café", &[10]),
                ("café*", &[10]),
                ("\"café\"", &[10]),
                ("*érlek", &[0, 5, 12]),
                ("kér*lek", &[0, 5, 12]),
                ("*kérlek*", &[0, 5, 12]),
                ("\"ké*rlek\"", &[]),
                ("\"ké*rlek nézd\"", &[]),
                ("привет", &[]),
                ("éß", &[]),
                ("🚀", &[]),
                ("🚀*", &[]),
                ("!***", &[]),
                ("\"🚀*\"", &[]),
                ("...", &[]),
                ("\"\"", &[]),
                ("backup AND \"\"", &[]),
                ("kérlek AND \"\"", &[]),
                ("kérlek AND \" \"", &[]),
                ("backup OR \"\"", &[]),
                ("backup AND NOT \"\"", &[]),
                ("backup AND 🚀", &[]),
                ("backup OR 🚀", &[]),
                ("\"backup éß\"", &[]),
                ("please", &[1]),
                ("caf*", &[10, 11]),
            ] {
                check(raw, &filters, expected);
            }
            let scoped = crate::query::CassQueryFilters {
                agents: vec!["cláude".to_owned()],
                ..Default::default()
            };
            check("kérlek", &scoped, &[0]);
            check("🚀", &scoped, &[]);
            check("", &scoped, &[0]);
            check(" \t\u{2003}", &scoped, &[0]);
            check("*", &scoped, &[]);

            let nested = |depth| format!("{}kérlek{}", "(".repeat(depth), ")".repeat(depth));
            check(&nested(128), &scoped, &[0]);
            check(&nested(129), &scoped, &[]);
            check(&format!("backup OR {}", nested(129)), &filters, &[]);
            check(&format!("NOT {}", nested(129)), &filters, &[]);

            // Reject the entire expression on resource/length refusal: OR
            // cannot hide it and NOT must not turn refusal into match-all.
            let oversized = format!("{}ébackup", "a".repeat(257));
            let trailing_oversized = format!("backupé{}", "a".repeat(257));
            let expansion = "aé".repeat(257);
            let overlong = format!("backup{}é", " ".repeat(10_000));
            for hostile in [&oversized, &trailing_oversized, &expansion, &overlong] {
                for raw in [
                    hostile.clone(),
                    format!("NOT {hostile}"),
                    format!("backup OR {hostile}"),
                    format!("\"{hostile}\""),
                ] {
                    check(&raw, &filters, &[]);
                }
            }
            for phrase in [
                format!("\"{} café\"", "x".repeat(257)),
                format!("\"café {}\"", "x".repeat(257)),
                format!("\"é {}\"", "x".repeat(257)),
            ] {
                for raw in [
                    phrase.clone(),
                    format!("backup OR {phrase}"),
                    format!("NOT {phrase}"),
                ] {
                    check(&raw, &filters, &[]);
                }
            }
        });
    }

    /// Mixed ASCII/CJK operands must retain every indexed run. Removing ASCII
    /// broadens abc東京 and invents a 京大 token in 東京abc大阪, including
    /// when the caller uses either operand to exclude documents.
    #[test]
    fn cass_mixed_ascii_cjk_operands_preserve_indexed_runs() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().expect("mixed-script CASS directory");
            let index = crate::index::QuillIndex::create_with_schema(
                &cx,
                directory.path(),
                crate::schema::CASS_SEMANTIC_SCHEMA,
                crate::QuillConfig::default(),
            )
            .await
            .expect("create mixed-script CASS index");
            let rows = [
                ("", "backup abc東京"),
                ("", "backup 東京"),
                ("abc", "backup 東京"),
                ("", "backup 東京abc大阪"),
                ("", "backup 東京xyz大阪"),
                ("", "backup 東京大阪"),
                ("", "backup 東京abcdef大阪"),
                ("東京", "backup abc大阪"),
                ("", "backup foo東京bar大阪baz"),
                ("", "backup foo東京qux大阪baz"),
                ("", "backup 42東京7大阪9"),
                ("abc東京", "backup"),
                ("", "abc搜索def"),
                ("abc 搜索 deferred", ""),
                ("", "搜索"),
                ("abc", "搜索 def"),
                ("", "abcd 搜索 def"),
                ("", "abc def"),
                ("", "abc 搜索 xyzdef"),
                ("", "def 搜索 abc"),
            ];
            let documents = rows
                .iter()
                .enumerate()
                .map(|(ordinal, (title, content))| {
                    sample_document(
                        &format!("mixed-{ordinal}"),
                        u64::try_from(ordinal).expect("fixture ordinal"),
                        "codex",
                        title,
                        content,
                    )
                    .to_schema_document()
                })
                .collect::<Vec<_>>();
            let ids = documents
                .iter()
                .enumerate()
                .map(|(ordinal, document)| (document.id.clone(), ordinal))
                .collect::<std::collections::BTreeMap<_, _>>();
            index
                .index_schema_documents(&cx, &documents)
                .await
                .expect("index mixed scripts");
            index.commit(&cx).await.expect("seal mixed scripts");
            drop(index);
            let reader = crate::index::QuillSearchIndex::open_with_schema(
                &cx,
                directory.path(),
                crate::schema::CASS_SEMANTIC_SCHEMA,
                crate::QuillConfig::default(),
            )
            .await
            .expect("reopen mixed-script index");
            let parser = crate::query::CassQueryParser::new(crate::schema::CASS_SEMANTIC_SCHEMA)
                .expect("CASS parser");
            let filters = crate::query::CassQueryFilters::default();
            let search = |raw: &str| {
                let parsed = parser.parse(raw, &filters);
                assert!(parsed.diagnostics.is_empty(), "valid mixed operand {raw:?}");
                reader
                    .search_preparsed_paginated(&cx, &parsed.query, rows.len(), 0, true)
                    .expect("search mixed scripts")
            };
            for (raw, expected) in [
                ("abc東京", &[0, 3, 11][..]),
                ("ABC東京", &[0, 3, 11]),
                ("abc-東京", &[0, 3, 11]),
                ("東京abc大阪", &[3]),
                ("東京abc", &[0, 3, 6, 11]),
                ("東京abc*", &[0, 3, 6, 11]),
                ("東京ab*", &[0, 3, 6, 11]),
                // CJK tails retain the legacy bigram expansion policy.
                ("abc東京*", &[0, 3, 11]),
                ("\"東京abc\"", &[0, 3, 11]),
                ("\"東京abc大阪\"", &[3]),
                ("foo東京bar大阪baz", &[8]),
                ("42東京7大阪9", &[10]),
                ("搜索", &[12, 13, 14, 15, 16, 18, 19]),
                ("abc搜索def", &[12, 13, 19]),
                ("abc東京 AND 大阪", &[3]),
                ("abc東京 OR foo", &[0, 3, 8, 9, 11]),
                ("NOT NOT 東京abc大阪", &[3]),
                ("backup NOT abc東京", &[1, 2, 4, 5, 6, 7, 8, 9, 10]),
                (
                    "backup NOT 東京abc大阪",
                    &[0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11],
                ),
                // Pure-CJK and separate operands keep their legacy contract.
                ("東京大阪", &[5]),
                ("\"東京 大阪\"", &[3, 4, 5, 6, 7, 8, 9, 10]),
                ("\"東京 abc 大阪\"", &[3, 6, 7]),
            ] {
                let result = search(raw);
                let mut actual = result
                    .hits
                    .iter()
                    .map(|hit| ids[&hit.document_id])
                    .collect::<Vec<_>>();
                actual.sort_unstable();
                assert_eq!(actual, expected, "mixed-script query {raw:?}");
                assert_eq!(
                    result.total_count,
                    Some(u64::try_from(expected.len()).expect("fixture count")),
                    "mixed-script count {raw:?}"
                );
            }
            let positive = search("backup")
                .hits
                .iter()
                .map(|hit| (hit.document_id.clone(), hit.score.to_bits()))
                .collect::<std::collections::BTreeMap<_, _>>();
            for raw in ["backup NOT abc東京", "backup NOT 東京abc大阪"] {
                for hit in search(raw).hits.iter() {
                    assert_eq!(hit.score.to_bits(), positive[&hit.document_id], "{raw:?}");
                }
            }
            for raw in [
                "*abc東京",
                "ab*東京",
                "backup OR *abc東京",
                "backup NOT *abc東京",
            ] {
                let parsed = parser.parse(raw, &filters);
                assert!(
                    parsed.query.is_empty(),
                    "unsupported mixed wildcard {raw:?}"
                );
                assert!(!parsed.diagnostics.is_empty(), "refused query {raw:?}");
            }
        });
    }

    /// A date-filtered query must keep working once a sealed segment holds a
    /// tombstone (frankensearch#49, cass GH #499).
    ///
    /// cass revises a message by upserting it under its stable identity, which
    /// tombstones the old row inside the segment it was sealed in. cass's
    /// `--since`/`--days` window is a NUMERIC range leaf over `created_at`,
    /// composed in a Boolean with the query's term leaves. Before the fix the
    /// range leaf was scored on the segment's at-seal row count while the term
    /// leaves used its live count, and the Boolean refused to compose them
    /// ("Boolean children belong to different segment domains"). The
    /// unfiltered control, the in-window counts (every live match, never the
    /// tombstoned original), and the empty out-of-window result mean a fix
    /// that dropped the range leaf or resurrected tombstones fails here too.
    #[test]
    fn date_filtered_query_survives_a_tombstone_in_a_sealed_segment() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            // cass's production settings: no engine tier merge and no
            // lag-driven publication. With the defaults a commit may merge or
            // compact the segment and drop the tombstone before any query
            // runs, which is how a first version of this test passed on the
            // unfixed engine.
            let config = crate::QuillConfig {
                tier_fanout: usize::MAX,
                max_visibility_lag_ms: u64::MAX,
                ..crate::QuillConfig::default()
            };
            let directory = tempfile::tempdir().expect("cass index directory");
            let index = crate::index::QuillIndex::create_with_schema(
                &cx,
                directory.path(),
                crate::schema::CASS_SEMANTIC_SCHEMA,
                config.clone(),
            )
            .await
            .expect("create a CASS-schema index");

            // One tombstone in 40 rows (2.5%) stays far below the default
            // compaction_tombstone_density (20%), like the reporter's large
            // segments with thousands of scattered tombstones.
            let sealed = (0..40_u64)
                .map(|msg_idx| {
                    sample_document(
                        "gh499",
                        msg_idx,
                        "codex",
                        "Tombstone probe",
                        &format!("window probe original {msg_idx}"),
                    )
                    .to_schema_document()
                })
                .collect::<Vec<_>>();
            index
                .index_schema_documents(&cx, &sealed)
                .await
                .expect("ingest the first generation");
            index.commit(&cx).await.expect("seal the first generation");

            // Revise message 20 under its stable identity, as cass does for an
            // edited message: its sealed row becomes a tombstone.
            let revised = [sample_document(
                "gh499",
                20,
                "codex",
                "Tombstone probe",
                "window probe revised",
            )
            .to_schema_document()];
            index
                .upsert_schema_documents(&cx, &revised)
                .await
                .expect("upsert a sealed identity");
            index.commit(&cx).await.expect("publish the revision");

            // Guard the fixture itself: without a surviving tombstone in a
            // sealed segment this test cannot observe the defect.
            let snapshot = index.snapshot().expect("published snapshot");
            let tombstones: u64 = snapshot
                .segments()
                .iter()
                .map(|segment| segment.tombstone_count())
                .sum();
            assert!(
                tombstones >= 1,
                "the fixture must leave a tombstone in a sealed segment"
            );

            let reader = crate::index::QuillSearchIndex::open_with_schema(
                &cx,
                directory.path(),
                crate::schema::CASS_SEMANTIC_SCHEMA,
                config,
            )
            .await
            .expect("open a CASS-schema reader");
            let parser = crate::query::CassQueryParser::new(crate::schema::CASS_SEMANTIC_SCHEMA)
                .expect("build the CASS query parser");
            let count = |text: &str, filters: &crate::query::CassQueryFilters| {
                let parsed = parser.parse(text, filters);
                reader
                    .search_preparsed_paginated(&cx, &parsed.query, 10, 0, true)
                    .map(|page| page.total_count)
            };

            let unfiltered = crate::query::CassQueryFilters::default();
            assert_eq!(
                count("probe", &unfiltered).expect("unfiltered search"),
                Some(40),
                "forty live messages mention probe"
            );

            // created_at is 1_700_000_000 + msg_idx, so this window holds
            // messages 10..=39. It must cover only part of the sealed segment:
            // a range over every row is lowered as a whole-segment match and
            // never reaches the range scorer, which is how the first two
            // versions of this test passed on the unfixed engine.
            let in_window = crate::query::CassQueryFilters {
                created_from: Some(1_700_000_010),
                created_to: Some(1_800_000_000),
                ..Default::default()
            };
            assert_eq!(
                count("probe", &in_window)
                    .expect("a date filter over a tombstoned sealed segment must not fail"),
                Some(30),
                "the window holds messages 10..=39"
            );
            assert_eq!(
                count("original", &in_window).expect("windowed search for originals"),
                Some(29),
                "the tombstoned original must stay invisible inside the window"
            );
            assert_eq!(
                count("revised", &in_window).expect("windowed search for the revision"),
                Some(1),
                "the revision is live inside the window"
            );

            let out_of_window = crate::query::CassQueryFilters {
                created_from: Some(1_800_000_000),
                ..Default::default()
            };
            assert_eq!(
                count("probe", &out_of_window).expect("out-of-window search"),
                Some(0),
                "a window after every message must match nothing"
            );
        });
    }

    /// A disjunction under a conjunction must return every match in every
    /// segment layout. cass's metamorphic oracle (`tests/search_metamorphic.rs`)
    /// saw `(kiwiword OR limeword) AND mangoword` miss one conversation's
    /// `limeword AND mangoword` rows in one indexing run and not in another,
    /// so the answer depended on insertion order or commit boundaries. The
    /// corpus replays that oracle (eighteen sessions of ten messages, seeded
    /// terms); every layout re-indexes it, and every nested query's hits must
    /// equal the set-algebra answer.
    #[test]
    fn nested_disjunction_under_conjunction_matches_set_algebra_in_every_layout() {
        use std::collections::BTreeSet;

        const TERMS: [&str; 5] = ["kiwiword", "limeword", "mangoword", "plumword", "pearword"];
        fn next(state: &mut u64) -> u64 {
            *state ^= *state << 13;
            *state ^= *state >> 7;
            *state ^= *state << 17;
            *state
        }

        // (session, index, term indices), exactly as the cass oracle draws them.
        let mut messages: Vec<(u64, u64, Vec<usize>)> = Vec::new();
        for session in 0..18_u64 {
            let mut rng =
                0x9E37_79B9_7F4A_7C15_u64 ^ (session + 1).wrapping_mul(0x2545_F491_4F6C_DD1D);
            for index in 0..10_u64 {
                let terms = if index == 0 {
                    Vec::new()
                } else {
                    (0..TERMS.len())
                        .filter(|_| next(&mut rng) % 100 < 40)
                        .collect()
                };
                messages.push((session, index, terms));
            }
        }
        // A revision keeps the message's terms, so every expected answer is
        // unchanged; it only leaves a tombstone in the sealed segment.
        let document = |position: usize, revised: bool| {
            let (session, index, terms) = &messages[position];
            let words: Vec<&str> = terms.iter().map(|term| TERMS[*term]).collect();
            let suffix = if revised { " revisedcopy" } else { "" };
            sample_document(
                &format!("s{session:02}"),
                *index,
                "codex",
                &format!("msgid{} note", session * 100),
                &format!(
                    "msgid{} note {}{suffix}",
                    session * 100 + index,
                    words.join(" ")
                ),
            )
            .to_schema_document()
        };
        let message_by_identity: std::collections::BTreeMap<String, u64> = messages
            .iter()
            .enumerate()
            .map(|(position, (session, index, _))| {
                (document(position, false).id, session * 100 + index)
            })
            .collect();

        // Each layout is a list of commits; each commit a list of positions.
        let all: Vec<usize> = (0..messages.len()).collect();
        let session_of = |position: &usize| messages[*position].0;
        let mut layouts: Vec<(String, Vec<Vec<usize>>)> = vec![
            ("single".to_owned(), vec![all.clone()]),
            (
                "reversed".to_owned(),
                vec![all.iter().rev().copied().collect()],
            ),
            (
                "per-session".to_owned(),
                (0..18_u64)
                    .map(|session| {
                        all.iter()
                            .copied()
                            .filter(|position| session_of(position) == session)
                            .collect()
                    })
                    .collect(),
            ),
            (
                "chunks-64".to_owned(),
                all.chunks(64).map(<[usize]>::to_vec).collect(),
            ),
            (
                "session16-last".to_owned(),
                vec![
                    all.iter()
                        .copied()
                        .filter(|p| session_of(p) != 16)
                        .collect(),
                    all.iter()
                        .copied()
                        .filter(|p| session_of(p) == 16)
                        .collect(),
                ],
            ),
            (
                "session16-alone-before-17".to_owned(),
                vec![
                    all.iter().copied().filter(|p| session_of(p) < 16).collect(),
                    all.iter()
                        .copied()
                        .filter(|p| session_of(p) == 16)
                        .collect(),
                    all.iter()
                        .copied()
                        .filter(|p| session_of(p) == 17)
                        .collect(),
                ],
            ),
        ];
        for seed in 1..=4_u64 {
            let mut shuffled = all.clone();
            let mut rng = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
            for i in (1..shuffled.len()).rev() {
                let bound = u64::try_from(i + 1).expect("bound");
                let j = usize::try_from(next(&mut rng) % bound).expect("index");
                shuffled.swap(i, j);
            }
            layouts.push((format!("shuffled-{seed}"), vec![shuffled.clone()]));
            layouts.push((
                format!("shuffled-{seed}-chunks-40"),
                shuffled.chunks(40).map(<[usize]>::to_vec).collect(),
            ));
        }
        // The same layouts again with revisions after the last commit: each
        // revised position is upserted under its stable identity, which
        // tombstones its sealed row (cass does this for an edited message and
        // on some reconcile paths).
        let session16_head: Vec<usize> = all
            .iter()
            .copied()
            .filter(|p| session_of(p) == 16 && messages[*p].1 < 4)
            .collect();
        let revisions: Vec<(&str, Vec<usize>)> = vec![
            ("first-1", all[..1].to_vec()),
            ("first-4", all[..4].to_vec()),
            ("first-10", all[..10].to_vec()),
            ("session16-head", session16_head),
            ("every-7th", all.iter().copied().step_by(7).collect()),
        ];
        // Each layout also runs with its committed segments concat-merged into
        // one before any revision, as cass's staged rebuild folds shards.
        let plain = layouts.clone();
        /// Name, commits (positions per commit), concat-merge, revisions.
        type Layout = (String, Vec<Vec<usize>>, bool, Vec<usize>);
        let mut layouts: Vec<Layout> = Vec::new();
        for (name, commits) in &plain {
            let merges: &[bool] = if commits.len() > 1 {
                &[false, true]
            } else {
                &[false]
            };
            for &merge in merges {
                let base = if merge {
                    format!("{name}+merged")
                } else {
                    name.clone()
                };
                layouts.push((base.clone(), commits.clone(), merge, Vec::new()));
                for (revision, positions) in &revisions {
                    layouts.push((
                        format!("{base}+revise-{revision}"),
                        commits.clone(),
                        merge,
                        positions.clone(),
                    ));
                }
            }
        }

        // Every `(a OR b) AND c` and `c AND (a OR b)` over distinct terms.
        let mut queries: Vec<(String, BTreeSet<u64>)> = Vec::new();
        for c in 0..TERMS.len() {
            for a in 0..TERMS.len() {
                for b in (a + 1)..TERMS.len() {
                    if a == c || b == c {
                        continue;
                    }
                    let expected: BTreeSet<u64> = messages
                        .iter()
                        .filter(|(_, _, terms)| {
                            (terms.contains(&a) || terms.contains(&b)) && terms.contains(&c)
                        })
                        .map(|(session, index, _)| session * 100 + index)
                        .collect();
                    let (ta, tb, tc) = (TERMS[a], TERMS[b], TERMS[c]);
                    queries.push((format!("({ta} OR {tb}) AND {tc}"), expected.clone()));
                    queries.push((format!("{tc} AND ({ta} OR {tb})"), expected));
                }
            }
        }

        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let config = crate::QuillConfig {
                tier_fanout: usize::MAX,
                max_visibility_lag_ms: u64::MAX,
                ..crate::QuillConfig::default()
            };
            let parser = crate::query::CassQueryParser::new(crate::schema::CASS_SEMANTIC_SCHEMA)
                .expect("build the CASS query parser");
            let mut failures = Vec::new();
            for (name, commits, merge, revised) in &layouts {
                let directory = tempfile::tempdir().expect("index directory");
                let index = crate::index::QuillIndex::create_with_schema(
                    &cx,
                    directory.path(),
                    crate::schema::CASS_SEMANTIC_SCHEMA,
                    config.clone(),
                )
                .await
                .expect("create a CASS-schema index");
                for commit in commits {
                    let batch: Vec<_> = commit
                        .iter()
                        .map(|position| document(*position, false))
                        .collect();
                    index
                        .index_schema_documents(&cx, &batch)
                        .await
                        .expect("ingest a batch");
                    index.commit(&cx).await.expect("commit a batch");
                }
                if *merge {
                    let inputs: Vec<u64> = index
                        .snapshot()
                        .expect("snapshot")
                        .segments()
                        .iter()
                        .map(|segment| segment.manifest().segment_id)
                        .collect();
                    let mut output = 0x0C0A_7000_u64;
                    while inputs.contains(&output) {
                        output += 1;
                    }
                    index
                        .concat_merge(&cx, &inputs, output, 1_700_000_000)
                        .await
                        .expect("concat-merge every committed segment");
                }
                if !revised.is_empty() {
                    let batch: Vec<_> = revised
                        .iter()
                        .map(|position| document(*position, true))
                        .collect();
                    index
                        .upsert_schema_documents(&cx, &batch)
                        .await
                        .expect("upsert revisions");
                    index.commit(&cx).await.expect("publish revisions");
                }
                let snapshot = index.snapshot().expect("snapshot");
                let segments = snapshot.segments().len();
                let tombstones: u64 = snapshot
                    .segments()
                    .iter()
                    .map(|segment| segment.tombstone_count())
                    .sum();
                let reader = crate::index::QuillSearchIndex::open_with_schema(
                    &cx,
                    directory.path(),
                    crate::schema::CASS_SEMANTIC_SCHEMA,
                    config.clone(),
                )
                .await
                .expect("open a CASS-schema reader");
                // cass fetches limit * 3 / 2 without an exact count first.
                for ((query, expected), exact) in queries
                    .iter()
                    .flat_map(|query| [(query, false), (query, true)])
                {
                    let parsed = parser.parse(query, &crate::query::CassQueryFilters::default());
                    let page = reader
                        .search_preparsed_paginated(&cx, &parsed.query, 1500, 0, exact)
                        .expect("search");
                    let got: BTreeSet<u64> = page
                        .hits
                        .iter()
                        .map(|hit| {
                            *message_by_identity
                                .get(&hit.document_id)
                                .expect("result must identify a source message")
                        })
                        .collect();
                    let expected_count = u64::try_from(expected.len()).expect("count");
                    let count_ok = !exact || page.total_count == Some(expected_count);
                    if &got != expected || !count_ok {
                        failures.push(format!(
                            "{name} ({segments} segments, {tombstones} tombstones, exact={exact}) {query}: missing {:?}, unexpected {:?}, total_count {:?} vs {}",
                            expected.difference(&got).collect::<Vec<_>>(),
                            got.difference(expected).collect::<Vec<_>>(),
                            page.total_count,
                            expected.len()
                        ));
                    }
                }
            }
            assert!(
                failures.is_empty(),
                "{} wrong answers:\n{}",
                failures.len(),
                failures.join("\n")
            );
        });
    }

    #[test]
    fn preview_is_character_bounded_and_only_ellipsizes_when_truncating() {
        assert_eq!(cass_build_preview("abc", 400), "abc");
        assert_eq!(cass_build_preview("abcdef", 3), "abc…");
        // Exactly at the bound must NOT gain an ellipsis: a preview that
        // claims truncation it did not perform is a lie to the reader.
        assert_eq!(cass_build_preview("abc", 3), "abc");
        // Multi-byte scalars count as one character, not one byte.
        let wide = "日本語のテキスト";
        assert_eq!(cass_build_preview(wide, 3), "日本語…");
        assert_eq!(cass_build_preview("", 5), "");
    }

    #[test]
    fn prefix_source_never_splits_a_scalar_and_is_bounded() {
        assert_eq!(cass_prefix_source("abcdef", 100), "abcdef");
        assert_eq!(cass_prefix_source("abcdef", 3), "abc");
        // "日" is three bytes, so a four-byte bound must fall back to one
        // scalar rather than slicing the second one in half.
        let wide = "日本";
        let cut = cass_prefix_source(wide, 4);
        assert_eq!(cut, "日");
        assert!(wide.is_char_boundary(cut.len()));
        // Every bound from 0..=len must land on a boundary.
        for bound in 0..=wide.len() {
            let slice = cass_prefix_source(wide, bound);
            assert!(wide.is_char_boundary(slice.len()), "bound {bound}");
            assert!(slice.len() <= bound);
        }
    }

    #[test]
    fn derived_columns_come_from_the_document_and_title_absence_is_empty() {
        let document = CassDocument {
            agent: "claude".to_owned(),
            workspace: Some("/repo".to_owned()),
            workspace_original: Some("/repo".to_owned()),
            source_path: "/tmp/session.jsonl".to_owned(),
            msg_idx: 7,
            created_at: Some(1_700_000_000),
            title: Some("hello world".to_owned()),
            content: "searchable content here".to_owned(),
            source_id: "local".to_owned(),
            origin_kind: "local".to_owned(),
            origin_host: None,
            conversation_id: Some(3),
        };
        let derived = CassDerivedColumns::derive(document.as_ref());
        assert!(derived.title_prefix.contains("he"));
        assert!(derived.content_prefix.contains("se"));
        assert_eq!(derived.preview, "searchable content here");

        let untitled = CassDocument {
            title: None,
            ..document
        };
        let derived = CassDerivedColumns::derive(untitled.as_ref());
        assert!(
            derived.title_prefix.is_empty(),
            "an absent title must contribute no prefix terms, not the string \"None\""
        );
    }

    #[test]
    fn schema_sentinel_rejects_previous_identity_and_tantivy_generations() {
        assert!(cass_schema_hash_matches(CASS_SCHEMA_HASH));
        assert!(
            !cass_schema_hash_matches(
                "quill-fslx-schema-v10-identity-v1-length-prefixed-hyphen-cjk-bigrams-bounded-content-prefix-preview-stored-content-external"
            ),
            "ASCII-only postings must force a Unicode rebuild"
        );
        assert!(
            !cass_schema_hash_matches(
                "quill-fslx-schema-v9-hyphen-cjk-bigrams-bounded-content-prefix-preview-stored-content-external"
            ),
            "ambiguous Quill primary keys must force a rebuild"
        );
        assert!(
            !cass_schema_hash_matches(
                "tantivy-schema-v8-hyphen-cjk-bigrams-bounded-content-prefix-preview-stored-content-external"
            ),
            "the Tantivy-era sentinel must force a rebuild, never be accepted as current"
        );
        assert!(!cass_schema_hash_matches(""));
    }

    #[test]
    fn legacy_v9_requires_unicode_rebuild_and_preserves_identity_and_columns() {
        use CassConversationKey as Key;

        assert_eq!(legacy_v9::CASS_SCHEMA_VERSION, "v9-quill");
        assert_eq!(
            legacy_v9::CASS_SCHEMA_HASH,
            "quill-fslx-schema-v9-unicode-hyphen-cjk-bigrams-bounded-content-prefix-preview-stored-content-external"
        );
        assert!(!legacy_v9::cass_schema_hash_matches(
            "quill-fslx-schema-v9-hyphen-cjk-bigrams-bounded-content-prefix-preview-stored-content-external"
        ));
        assert!(legacy_v9::cass_schema_hash_matches(
            legacy_v9::CASS_SCHEMA_HASH
        ));
        assert!(!legacy_v9::cass_schema_hash_matches(CASS_SCHEMA_HASH));
        assert!(!cass_schema_hash_matches(legacy_v9::CASS_SCHEMA_HASH));
        assert!(!legacy_v9::cass_schema_hash_matches(""));
        assert!(!legacy_v9::cass_schema_hash_matches(
            "tantivy-schema-v8-hyphen-cjk-bigrams-bounded-content-prefix-preview-stored-content-external"
        ));
        for (source, path, conversation_id, ordinal, expected) in [
            ("local", "/a.jsonl", None, 0, "local#/a.jsonl#0"),
            ("local", "/a.jsonl", Some(7), 1, "local#/a.jsonl#7#1"),
            ("café", "/é.jsonl", Some(-3), 9, "café#/é.jsonl#-3#9"),
            ("source#part", "/a#7", None, 0, "source#part#/a#7#0"),
        ] {
            assert_eq!(
                legacy_v9::cass_document_identity(source, Key::new(path, conversation_id), ordinal),
                expected
            );
        }
        let document = sample_document("legacy", 4, "codex", "pré-commit", "kérlek café");
        let current = document.to_schema_document();
        let retained = legacy_v9::to_schema_document(&document);
        assert_eq!(retained.id, "legacy#/transcripts/legacy.jsonl#42#4");
        assert_ne!(retained.id, current.id);
        assert_eq!(retained.indexed, current.indexed);
        assert_eq!(retained.numeric, current.numeric);
        assert_eq!(retained.stored, current.stored);
    }

    /// Seed independently spelled v9 primary keys, then exercise the new
    /// query path and the explicit retained-identity writer against those keys.
    /// A writer that silently adopts v10 would leave duplicate/stale messages.
    #[test]
    fn legacy_v9_reopens_upserts_and_deletes_without_changing_generation() {
        use std::collections::BTreeSet;

        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().expect("retained CASS generation root");
            let legacy_path = legacy_v9::cass_index_dir(directory.path()).expect("v9 directory");
            assert_eq!(legacy_path, directory.path().join("index/v9-quill"));
            let config = crate::QuillConfig {
                deterministic_ingest: true,
                max_ingest_shards: 1,
                tier_fanout: usize::MAX,
                max_visibility_lag_ms: u64::MAX,
                ..crate::QuillConfig::default()
            };
            let mut documents = [
                sample_document("legacy", 0, "codex", "review", "kérlek original markerkeep"),
                sample_document(
                    "legacy",
                    1,
                    "codex",
                    "review",
                    "backup unaffected markerkeep",
                ),
            ];
            documents[0].source_path = "/archive/one.jsonl".to_owned();
            documents[0].conversation_id = Some(7);
            documents[1].source_path = "/archive/two.jsonl".to_owned();
            documents[1].conversation_id = None;
            let identities = [
                "legacy#/archive/one.jsonl#7#0",
                "legacy#/archive/two.jsonl#1",
            ];
            let mut persisted: Vec<_> = documents
                .iter()
                .map(CassDocument::to_schema_document)
                .collect();
            for (document, identity) in persisted.iter_mut().zip(identities) {
                document.id = identity.to_owned();
            }
            let writer = crate::QuillIndex::create_with_schema(
                &cx,
                &legacy_path,
                crate::schema::CASS_SEMANTIC_SCHEMA,
                config.clone(),
            )
            .await
            .expect("create original v9 generation");
            writer
                .index_schema_documents(&cx, &persisted)
                .await
                .expect("seed original v9 primary keys");
            writer.commit(&cx).await.expect("seal original generation");
            drop(writer);

            let parser = crate::query::CassQueryParser::new(crate::schema::CASS_SEMANTIC_SCHEMA)
                .expect("corrected CASS parser");
            let query_ids = |reader: &crate::QuillSearchIndex, raw: &str| {
                let parsed = parser.parse(raw, &crate::query::CassQueryFilters::default());
                let result = reader
                    .search_preparsed_paginated(&cx, &parsed.query, 10, 0, true)
                    .expect("search retained generation");
                assert_eq!(
                    result.total_count,
                    Some(u64::try_from(result.hits.len()).expect("small result count"))
                );
                result
                    .hits
                    .iter()
                    .map(|hit| hit.document_id.clone())
                    .collect::<BTreeSet<_>>()
            };
            let reader = crate::QuillSearchIndex::open_with_schema(
                &cx,
                &legacy_path,
                crate::schema::CASS_SEMANTIC_SCHEMA,
                config.clone(),
            )
            .await
            .expect("read existing v9 index without rebuilding");
            assert_eq!(
                query_ids(&reader, "kérlek"),
                BTreeSet::from([identities[0].to_owned()])
            );
            assert_eq!(reader.doc_count().expect("original count"), 2);
            drop(reader);

            let writer = crate::QuillIndex::open_with_schema(
                &cx,
                &legacy_path,
                crate::schema::CASS_SEMANTIC_SCHEMA,
                config.clone(),
            )
            .await
            .expect("retain writer generation");
            documents[0].content = "kérlek revised markerkeep".to_owned();
            writer
                .upsert_schema_documents(&cx, &[legacy_v9::to_schema_document(&documents[0])])
                .await
                .expect("revise the existing v9 primary key");
            writer.commit(&cx).await.expect("publish v9 revision");
            drop(writer);

            let reader = crate::QuillSearchIndex::open_with_schema(
                &cx,
                &legacy_path,
                crate::schema::CASS_SEMANTIC_SCHEMA,
                config.clone(),
            )
            .await
            .expect("read revised v9 generation");
            assert_eq!(reader.doc_count().expect("revision count"), 2);
            assert_eq!(
                query_ids(&reader, "revised"),
                BTreeSet::from([identities[0].to_owned()])
            );
            assert!(query_ids(&reader, "original").is_empty());
            assert_eq!(
                query_ids(&reader, "unaffected"),
                BTreeSet::from([identities[1].to_owned()])
            );
            drop(reader);

            let writer = crate::QuillIndex::open_with_schema(
                &cx,
                &legacy_path,
                crate::schema::CASS_SEMANTIC_SCHEMA,
                config.clone(),
            )
            .await
            .expect("open retained generation for deletion");
            let identity = legacy_v9::cass_document_identity(
                &documents[0].source_id,
                CassConversationKey::for_document(documents[0].as_ref()),
                documents[0].msg_idx,
            );
            assert!(
                writer
                    .delete_document(&cx, &identity)
                    .await
                    .expect("delete revised v9 key")
            );
            drop(writer);
            let reader = crate::QuillSearchIndex::open_with_schema(
                &cx,
                &legacy_path,
                crate::schema::CASS_SEMANTIC_SCHEMA,
                config,
            )
            .await
            .expect("read v9 generation after deletion");
            assert_eq!(reader.doc_count().expect("deletion count"), 1);
            assert!(query_ids(&reader, "kérlek").is_empty());
            assert_eq!(
                query_ids(&reader, "markerkeep"),
                BTreeSet::from([identities[1].to_owned()])
            );
            assert!(!directory.path().join("index/v11-quill").exists());
        });
    }

    #[test]
    fn identity_upgrade_uses_a_new_directory_and_preserves_the_old_generation() {
        let base = tempfile::tempdir().expect("CASS generation root");
        let previous = base.path().join("index").join("v9-quill");
        std::fs::create_dir_all(&previous).expect("create previous CASS generation");
        let previous_manifest = previous.join("MANIFEST");
        let sentinel = b"retained previous generation";
        std::fs::write(&previous_manifest, sentinel).expect("retain previous manifest");

        let current = cass_index_dir(base.path()).expect("create current CASS generation");
        assert_eq!(current, base.path().join("index").join("v11-quill"));
        assert_ne!(current, previous);
        assert!(current.is_dir());
        assert_eq!(
            std::fs::read(&previous_manifest).expect("previous manifest remains readable"),
            sentinel
        );
    }

    /// The ported derivation must be byte-identical to the incumbent.
    ///
    /// `preview` and `content_prefix` are persisted columns: any divergence
    /// silently changes what a rebuilt index matches and what a user is shown,
    /// and would do so without failing anything else. Parity is checked
    /// against the shipped Tantivy implementation rather than against
    /// hand-written expectations, so the assertion cannot drift with it.
    ///
    /// Only `cass_build_preview` is reachable — the incumbent keeps its prefix
    /// walk private — so the prefix boundary rule is pinned separately by
    /// `prefix_source_never_splits_a_scalar_and_is_bounded`, which checks every
    /// bound in `0..=len` rather than sampling.
    #[cfg(feature = "tantivy-oracle")]
    #[test]
    fn derivation_is_byte_identical_to_the_tantivy_incumbent() {
        use frankensearch_lexical::cass_compat::cass_build_preview as oracle_preview;

        let samples = [
            "",
            "a",
            "short content",
            "日本語のテキストとascii mixed",
            "hyphen-joined words and CamelCase Tokens",
            &"x".repeat(10_000),
            &"日".repeat(3_000),
        ];
        for sample in samples {
            assert_eq!(
                cass_build_preview(sample, PREVIEW_MAX_CHARS),
                oracle_preview(sample, PREVIEW_MAX_CHARS),
                "preview diverged for {} bytes",
                sample.len()
            );
        }
    }

    /// Every emitted ordinal must exist in the compiled schema with a matching
    /// storage shape, and absent optionals must emit nothing at all.
    ///
    /// The ordinals are hand-written constants, so nothing else stops
    /// `field::TITLE` from drifting onto the `content` column after a schema
    /// edit — this checks each one against the descriptor by name rather than
    /// trusting the constants.
    #[test]
    fn field_values_match_the_compiled_schema_and_omit_absent_columns() {
        use crate::schema::{CASS_SEMANTIC_SCHEMA, FieldKind};

        let named = |ordinal: u16| {
            CASS_SEMANTIC_SCHEMA
                .fields
                .iter()
                .find(|field| field.id == ordinal)
                .unwrap_or_else(|| panic!("ordinal {ordinal} is absent from the CASS schema"))
        };
        assert_eq!(named(field::AGENT).name, "agent");
        assert_eq!(named(field::CONTENT).name, "content");
        assert_eq!(named(field::TITLE).name, "title");
        assert_eq!(named(field::TITLE_PREFIX).name, "title_prefix");
        assert_eq!(named(field::CONTENT_PREFIX).name, "content_prefix");
        assert_eq!(named(field::PREVIEW).name, "preview");
        assert_eq!(named(field::MSG_IDX).name, "msg_idx");
        assert_eq!(named(field::CREATED_AT).name, "created_at");
        assert_eq!(named(field::CONVERSATION_ID).name, "conversation_id");
        assert_eq!(named(field::SOURCE_PATH).name, "source_path");
        assert_eq!(named(field::WORKSPACE).name, "workspace");
        assert_eq!(named(field::WORKSPACE_ORIGINAL).name, "workspace_original");
        assert_eq!(named(field::SOURCE_ID).name, "source_id");
        assert_eq!(named(field::ORIGIN_KIND).name, "origin_kind");
        assert_eq!(named(field::ORIGIN_HOST).name, "origin_host");

        let full = CassDocument {
            agent: "claude".to_owned(),
            workspace: Some("/repo".to_owned()),
            workspace_original: Some("/Repo".to_owned()),
            source_path: "/tmp/s.jsonl".to_owned(),
            msg_idx: 7,
            created_at: Some(1_700_000_000),
            title: Some("a title".to_owned()),
            content: "body text".to_owned(),
            source_id: "local".to_owned(),
            origin_kind: "local".to_owned(),
            origin_host: Some("host".to_owned()),
            conversation_id: Some(-3),
        };
        let derived = CassDerivedColumns::derive(full.as_ref());
        let values = CassFieldValues::build(full.as_ref(), &derived);

        // Every emitted column must be a real, correctly-shaped schema field.
        for value in &values.indexed {
            let field = named(value.field_ord);
            assert!(
                matches!(field.kind, FieldKind::Keyword | FieldKind::Text { .. }),
                "{} is not an indexable column",
                field.name
            );
        }
        for value in &values.numeric {
            let field = named(value.field_ord);
            assert!(
                matches!(field.kind, FieldKind::I64 { .. } | FieldKind::U64 { .. }),
                "{} is not numeric",
                field.name
            );
            assert!(
                field.kind.has_numeric_column(),
                "{} owns no numeric column, so it must be written as stored bytes",
                field.name
            );
        }
        for value in &values.stored {
            assert!(named(value.field_ord).stored, "column is not stored");
        }
        // A signed conversation id must survive as readable text.
        // Canonical little-endian, which is what Scribe validates a stored
        // numeric column against; a negative value must round-trip.
        assert_eq!(derived.conversation_id_bytes, Some((-3_i64).to_le_bytes()));
        assert_eq!(
            derived.conversation_id_bytes.map(i64::from_le_bytes),
            Some(-3)
        );

        // Absent optionals emit nothing: an empty keyword is a matchable term,
        // so writing one would make "absent" indistinguishable from "empty".
        let sparse = CassDocument {
            workspace: None,
            workspace_original: None,
            title: None,
            created_at: None,
            origin_host: None,
            conversation_id: None,
            ..full
        };
        let sparse_derived = CassDerivedColumns::derive(sparse.as_ref());
        let sparse_values = CassFieldValues::build(sparse.as_ref(), &sparse_derived);
        for absent in [
            field::WORKSPACE,
            field::TITLE,
            field::TITLE_PREFIX,
            field::ORIGIN_HOST,
        ] {
            assert!(
                !sparse_values
                    .indexed
                    .iter()
                    .any(|value| value.field_ord == absent),
                "absent optional {absent} must not be written"
            );
        }
        assert!(
            !sparse_values
                .numeric
                .iter()
                .any(|value| value.field_ord == field::CREATED_AT)
        );
        for absent in [field::WORKSPACE_ORIGINAL, field::CONVERSATION_ID] {
            assert!(
                !sparse_values
                    .stored
                    .iter()
                    .any(|value| value.field_ord == absent)
            );
        }
        // Required columns are still present in the sparse case.
        assert!(
            sparse_values
                .indexed
                .iter()
                .any(|value| value.field_ord == field::CONTENT)
        );
        assert!(
            sparse_values
                .numeric
                .iter()
                .any(|value| value.field_ord == field::MSG_IDX)
        );
    }

    /// Identity must discriminate source, conversation, AND ordinal.
    ///
    /// The conversation axis is the one that matters most here: every locally
    /// discovered conversation shares one `source_id`, so an identity built
    /// only from source and ordinal collides on message 0 of every local
    /// conversation. Tantivy tolerated that; Quill refuses it as a duplicate
    /// primary key, which is exactly the bug this shape prevents.
    #[test]
    fn document_identity_discriminates_source_conversation_and_ordinal() {
        use CassConversationKey as Key;
        assert_eq!(
            cass_document_identity("local", Key::new("/a.jsonl", Some(7)), 0),
            "cass:1:5:local:8:/a.jsonl:some:7:0"
        );

        assert_ne!(
            cass_document_identity("local", Key::new("/a.jsonl", Some(1)), 1),
            cass_document_identity("remote", Key::new("/a.jsonl", Some(1)), 1),
            "identity must not collide across sources"
        );
        assert_ne!(
            cass_document_identity("local", Key::new("/a.jsonl", Some(1)), 0),
            cass_document_identity("local", Key::new("/b.jsonl", Some(1)), 0),
            "message 0 of two conversations in ONE source, sharing a reused id, must not collide"
        );
        assert_ne!(
            cass_document_identity("local", Key::new("/a.jsonl", Some(1)), 0),
            cass_document_identity("local", Key::new("/a.jsonl", Some(1)), 1),
            "identity must not collide across ordinals"
        );
        // Without an assigned conversation id the transcript path carries the
        // same discrimination.
        assert_ne!(
            cass_document_identity("local", Key::new("/a.jsonl", None), 0),
            cass_document_identity("local", Key::new("/b.jsonl", None), 0),
            "message 0 of two unassigned conversations must not collide"
        );
    }

    #[test]
    fn document_identity_cannot_confuse_delimiters_or_an_absent_conversation_id() {
        use CassConversationKey as Key;

        assert_ne!(
            cass_document_identity("local", Key::new("/a#7", None), 0),
            cass_document_identity("local", Key::new("/a", Some(7)), 0),
            "a path suffix is not an assigned conversation id"
        );
        assert_ne!(
            cass_document_identity("remote#/a", Key::new("/b", Some(7)), 0),
            cass_document_identity("remote", Key::new("/a#/b", Some(7)), 0),
            "source and path must have unambiguous boundaries"
        );

        let mut identities = std::collections::BTreeSet::new();
        for source in ["", "local", "local#/a", "local:/a", "日#本", "cass:1:"] {
            for path in ["", "/a", "/a#7", "/a#-7", "/a:1", "/a#0#", "/日本:🙂"] {
                for conversation in [
                    None,
                    Some(i64::MIN),
                    Some(-7),
                    Some(0),
                    Some(7),
                    Some(i64::MAX),
                ] {
                    for ordinal in [0, 1, u64::MAX] {
                        assert!(
                            identities.insert(cass_document_identity(
                                source,
                                Key::new(path, conversation),
                                ordinal,
                            )),
                            "distinct source/path/optional-id/ordinal tuples must never collide"
                        );
                    }
                }
            }
        }
        assert_eq!(identities.len(), 756);
    }

    /// Both historical collision classes must survive the real persistent
    /// primary-key lifecycle. Querying through newly opened readers catches
    /// lost postings or wrong tombstones, not just duplicate string outputs.
    #[test]
    fn colliding_legacy_identities_remain_independent_through_upsert_delete_and_reopen() {
        use std::collections::BTreeSet;

        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let root = tempfile::tempdir().expect("CASS identity index");
            let previous = legacy_v9::cass_index_dir(root.path()).unwrap();
            let config = crate::QuillConfig {
                deterministic_ingest: true,
                compaction_tombstone_density: 1.0,
                tier_fanout: usize::MAX,
                max_visibility_lag_ms: u64::MAX,
                ..crate::QuillConfig::default()
            };
            let mut documents = [
                sample_document("local", 0, "codex", "identity", "shared original KÉRLEK"),
                sample_document("local", 0, "codex", "identity", "shared original kérlek"),
                sample_document("remote#/a", 0, "codex", "identity", "shared original third"),
                sample_document("remote", 0, "codex", "identity", "shared original fourth"),
            ];
            documents[0].source_path = "/a#7".to_owned();
            documents[0].conversation_id = None;
            documents[1].source_path = "/a".to_owned();
            documents[1].conversation_id = Some(7);
            documents[2].source_path = "/b".to_owned();
            documents[3].source_path = "/a#/b".to_owned();
            let old: Vec<_> = documents
                .iter()
                .map(legacy_v9::to_schema_document)
                .collect();
            assert_eq!(old[0].id, old[1].id);
            assert_eq!(old[2].id, old[3].id);
            let writer = crate::QuillIndex::create_with_schema(
                &cx,
                &previous,
                crate::schema::CASS_SEMANTIC_SCHEMA,
                config.clone(),
            )
            .await
            .unwrap();
            let collision = writer.index_schema_documents(&cx, &old).await.unwrap_err();
            assert!(collision.to_string().contains("duplicate live document id"));
            assert!(!writer.has_uncommitted_changes());
            writer.index_schema_documents(&cx, &old[..1]).await.unwrap();
            writer.commit(&cx).await.unwrap();
            drop(writer);
            let manifest = previous.join("MANIFEST");
            let original = std::fs::read(&manifest).unwrap();

            // Rebuild from the original messages beside the old index. A
            // projection of the legacy row alone cannot recover both keys.
            let directory = cass_index_dir(root.path()).unwrap();
            let projected: Vec<_> = documents
                .iter()
                .map(CassDocument::to_schema_document)
                .collect();
            let identities: Vec<_> = projected
                .iter()
                .map(|document| document.id.clone())
                .collect();

            let writer = crate::QuillIndex::create_with_schema(
                &cx,
                &directory,
                crate::schema::CASS_SEMANTIC_SCHEMA,
                config.clone(),
            )
            .await
            .expect("create CASS writer");
            writer
                .index_schema_documents(&cx, &projected)
                .await
                .expect("distinct conversations must be admitted in the same batch");
            writer.commit(&cx).await.expect("publish original messages");
            drop(writer);

            let parser = crate::query::CassQueryParser::new(crate::schema::CASS_SEMANTIC_SCHEMA)
                .expect("CASS parser");
            let query = |reader: &crate::QuillSearchIndex, text: &str| {
                let parsed = parser.parse(text, &crate::query::CassQueryFilters::default());
                let page = reader
                    .search_preparsed_paginated(&cx, &parsed.query, 10, 0, true)
                    .expect("search retained CASS messages");
                assert_eq!(page.total_count, Some(page.hits.len() as u64));
                page.hits
                    .iter()
                    .map(|hit| hit.document_id.clone())
                    .collect::<BTreeSet<_>>()
            };
            let original_reader = crate::QuillSearchIndex::open_with_schema(
                &cx,
                &directory,
                crate::schema::CASS_SEMANTIC_SCHEMA,
                config.clone(),
            )
            .await
            .expect("reopen original generation");
            let all_ids: BTreeSet<_> = identities.iter().cloned().collect();
            assert_eq!(query(&original_reader, "shared"), all_ids);
            let accented = BTreeSet::from([identities[0].clone(), identities[1].clone()]);
            assert_eq!(query(&original_reader, "kérlek"), accented);

            let writer = crate::QuillIndex::open_with_schema(
                &cx,
                &directory,
                crate::schema::CASS_SEMANTIC_SCHEMA,
                config.clone(),
            )
            .await
            .expect("reopen writer for revisions");
            documents[0].content = "shared revised first".to_owned();
            documents[2].content = "shared revised third".to_owned();
            writer
                .upsert_schema_documents(
                    &cx,
                    &[
                        documents[0].to_schema_document(),
                        documents[2].to_schema_document(),
                    ],
                )
                .await
                .expect("revise only the selected conversations");
            writer.commit(&cx).await.expect("publish revised messages");
            drop(writer);

            let revised_reader = crate::QuillSearchIndex::open_with_schema(
                &cx,
                &directory,
                crate::schema::CASS_SEMANTIC_SCHEMA,
                config.clone(),
            )
            .await
            .expect("reopen revised generation");
            let changed_ids = BTreeSet::from([identities[0].clone(), identities[2].clone()]);
            let unchanged_ids = BTreeSet::from([identities[1].clone(), identities[3].clone()]);
            assert_eq!(query(&revised_reader, "shared"), all_ids);
            assert_eq!(query(&revised_reader, "revised"), changed_ids);
            assert_eq!(query(&revised_reader, "original"), unchanged_ids);
            assert_eq!(query(&original_reader, "original"), all_ids);
            let survivor = BTreeSet::from([identities[1].clone()]);
            assert_eq!(query(&revised_reader, "KÉR*"), survivor);

            let writer = crate::QuillIndex::open_with_schema(
                &cx,
                &directory,
                crate::schema::CASS_SEMANTIC_SCHEMA,
                config.clone(),
            )
            .await
            .expect("reopen writer for deletions");
            assert_eq!(
                writer
                    .delete_documents(&cx, &[&identities[0], &identities[2]])
                    .await
                    .expect("delete only the selected conversations"),
                2
            );
            assert!(
                !writer
                    .delete_document(&cx, &identities[0])
                    .await
                    .expect("repeated deletion is a no-op")
            );
            drop(writer);

            let deleted_reader = crate::QuillSearchIndex::open_with_schema(
                &cx,
                &directory,
                crate::schema::CASS_SEMANTIC_SCHEMA,
                config.clone(),
            )
            .await
            .expect("reopen after targeted deletion");
            assert_eq!(query(&deleted_reader, "shared"), unchanged_ids);
            assert!(query(&deleted_reader, "revised").is_empty());
            assert_eq!(query(&revised_reader, "revised"), changed_ids);
            assert_eq!(query(&deleted_reader, "KÉRLEK"), survivor);
            assert_eq!(query(&original_reader, "KÉRLEK"), accented);
            assert_eq!(std::fs::read(&manifest).unwrap(), original);
            let retained = crate::QuillSearchIndex::open_with_schema(
                &cx,
                &previous,
                crate::schema::CASS_SEMANTIC_SCHEMA,
                config,
            )
            .await
            .unwrap();
            assert_eq!(
                query(&retained, "KÉRLEK"),
                BTreeSet::from([old[0].id.clone()])
            );
        });
    }

    /// A batch of conversations from one source must be ingestable.
    ///
    /// This is the regression test for the real defect: under the old
    /// source-scoped identity every conversation's message 0 was `local#0`, so
    /// a multi-conversation local batch was refused outright.
    #[test]
    fn a_multi_conversation_local_batch_has_unique_identities() {
        let documents: Vec<CassDocument> = (0..4)
            .flat_map(|conversation| {
                (0..3).map(move |msg_idx| {
                    let mut document = sample_document("local", msg_idx, "claude", "t", "body");
                    document.conversation_id = Some(conversation);
                    document
                })
            })
            .collect();
        let identities: std::collections::BTreeSet<String> = documents
            .iter()
            .map(|document| document.to_schema_document().id)
            .collect();
        assert_eq!(
            identities.len(),
            documents.len(),
            "every message in a multi-conversation local batch needs its own identity"
        );
    }
}
