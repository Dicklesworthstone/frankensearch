//! Deterministic lexical indexing pipeline model for fsfs.
//!
//! This module provides a backend-agnostic lexical pipeline contract covering:
//! - text chunking and tokenization for mixed prose/code corpora
//! - initial and incremental index mutation planning
//! - explicit update/delete behavior on change and reclassification
//! - measurable throughput/latency target contracts

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};

use asupersync::Cx;
use compact_str::CompactString;
use frankensearch_core::parsed_query::normalize_query_negations;
use frankensearch_core::{IndexableDocument, LexicalWrite, SearchError, SearchResult};
use frankensearch_quill::{
    DEFAULT_SCHEMA, QuillIndex, QuillMutation, indexable_document_content_hash,
};
pub use frankensearch_quill::{
    ParallelIngestTerminal, QuillObservedUpsert, QuillScaleoutRoute, QuillScaleoutWitness,
};
use tracing::debug;

use crate::config::IngestionClass;

mod flush_queue;
use flush_queue::FlushProgress;

/// Query text for the Quill lexical lane.
///
/// Quill's parser reads `word:` at the start of a term as a field prefix and
/// drops the fragment when no such field exists, so `HashMap::new`, `std::io`,
/// `https://…` or `TODO:` matched nothing at all. Every colon is escaped except
/// one that ends a real field name at the start of a term (`title:rust`);
/// quoted phrases are already literal. Recognized phrase-negation keywords
/// use Quill's uppercase spelling and bare Boolean-word exclusions are quoted
/// without changing positive text.
#[must_use]
pub fn lexical_query_text(query: &str) -> Cow<'_, str> {
    match normalize_query_negations(query) {
        Cow::Borrowed(query) => {
            frankensearch_quill::escape_unknown_field_colons(query, DEFAULT_SCHEMA)
        }
        Cow::Owned(query) => Cow::Owned(
            frankensearch_quill::escape_unknown_field_colons(&query, DEFAULT_SCHEMA).into_owned(),
        ),
    }
}

/// Default expected throughput for initial lexical indexing (docs/sec).
pub const TARGET_INITIAL_DOCS_PER_SECOND: u32 = 20_000;
/// Target p95 latency for incremental lexical updates (milliseconds).
pub const TARGET_INCREMENTAL_P95_LATENCY_MS: u32 = 25;
/// Default expected throughput for incremental lexical updates (updates/sec).
pub const TARGET_INCREMENTAL_UPDATES_PER_SECOND: u32 = 5_000;

/// Performance contract for lexical indexing workloads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LexicalPerformanceTargets {
    pub initial_docs_per_second: u32,
    pub incremental_updates_per_second: u32,
    pub incremental_p95_latency_ms: u32,
}

impl Default for LexicalPerformanceTargets {
    fn default() -> Self {
        Self {
            initial_docs_per_second: TARGET_INITIAL_DOCS_PER_SECOND,
            incremental_updates_per_second: TARGET_INCREMENTAL_UPDATES_PER_SECOND,
            incremental_p95_latency_ms: TARGET_INCREMENTAL_P95_LATENCY_MS,
        }
    }
}

impl LexicalPerformanceTargets {
    #[must_use]
    pub const fn meets_contract(
        self,
        observed_initial_docs_per_second: u32,
        observed_incremental_updates_per_second: u32,
        observed_incremental_p95_latency_ms: u32,
    ) -> bool {
        observed_initial_docs_per_second >= self.initial_docs_per_second
            && observed_incremental_updates_per_second >= self.incremental_updates_per_second
            && observed_incremental_p95_latency_ms <= self.incremental_p95_latency_ms
    }
}

/// Chunking policy for lexical indexing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LexicalChunkPolicy {
    /// Maximum UTF-8 character span per chunk.
    pub max_chars: usize,
    /// Character overlap between adjacent chunks.
    pub overlap_chars: usize,
}

impl Default for LexicalChunkPolicy {
    fn default() -> Self {
        Self {
            max_chars: 768,
            overlap_chars: 96,
        }
    }
}

/// A chunk emitted by the lexical chunker.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LexicalChunk {
    pub ordinal: u32,
    pub byte_start: usize,
    pub byte_end: usize,
    pub text: String,
    pub token_count: usize,
}

/// Token span produced by deterministic lexical tokenization.
///
/// `text` is a [`CompactString`]: lexical tokens (code identifiers, prose words,
/// short paths) are almost always <=24 bytes, so they live inline with zero heap
/// allocation. The per-token lowercase heap alloc was the dominant emission cost
/// (see the `tokenize_ascii_ab` bench); SSO removes it for the common case while
/// `CompactString` remains a drop-in `&str` (`Deref`/`as_str`/`PartialEq<&str>`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LexicalToken {
    pub text: CompactString,
    pub line: u32,
    pub byte_start: usize,
    pub byte_end: usize,
}

/// Build a lowercased token text directly into a [`CompactString`], preserving the
/// exact ASCII-only lowercasing of `str::to_ascii_lowercase` (`make_ascii_lowercase`
/// touches only bytes `0x41..=0x5A`, so UTF-8 multi-byte sequences are untouched and
/// the result is byte-identical for any input). Short tokens never touch the heap.
#[inline]
fn lower_token_text(slice: &str) -> CompactString {
    let mut text = CompactString::new(slice);
    text.as_mut_str().make_ascii_lowercase();
    text
}

impl LexicalChunkPolicy {
    /// Chunk and tokenize a UTF-8 document using deterministic overlap rules.
    #[must_use]
    pub fn chunk_text(self, text: &str) -> Vec<LexicalChunk> {
        if text.is_empty() {
            return Vec::new();
        }

        let max_chars = self.max_chars.max(1);
        let overlap_chars = self.overlap_chars.min(max_chars.saturating_sub(1));

        let mut chunks = Vec::new();
        let mut start = 0usize;
        let mut ordinal = 0_u32;

        while start < text.len() {
            let raw_end = start.saturating_add(max_chars);
            let mut end = if raw_end >= text.len() {
                text.len()
            } else {
                floor_char_boundary(text, raw_end)
            };
            if end <= start {
                end = ceil_char_boundary(text, raw_end.min(text.len()));
            }
            if end <= start {
                break;
            }

            let chunk_text = text[start..end].to_owned();
            let token_count = count_lexical_tokens(&chunk_text);
            chunks.push(LexicalChunk {
                ordinal,
                byte_start: start,
                byte_end: end,
                text: chunk_text,
                token_count,
            });
            ordinal = ordinal.saturating_add(1);

            if end == text.len() {
                break;
            }
            let mut next_start = floor_char_boundary(text, end.saturating_sub(overlap_chars));
            if next_start <= start {
                next_start = end;
            }
            start = next_start;
        }

        chunks
    }
}

/// Count tokens in text without allocating strings.
///
/// ASCII text (the common case for code/docs) takes a byte-loop fast path that
/// skips `chars()` UTF-8 decoding. Bit-identical to the `chars()` path: for an
/// ASCII byte `b`, `is_token_byte(b) == is_token_char(b as char)`
/// (`char::is_alphanumeric` matches `u8::is_ascii_alphanumeric` on ASCII, and the
/// punctuation set is the same). Non-ASCII text falls back to the Unicode-aware
/// `chars()` path unchanged.
#[must_use]
pub fn count_lexical_tokens(text: &str) -> usize {
    if text.is_ascii() {
        // 256-byte class table (one load per byte) + branchless transition counting:
        // a token ends at every token→non-token transition (`prev & !cur`), removing
        // both the multi-op `is_token_byte` and the data-dependent `in_token` branch
        // that mispredicts on every token boundary. `TOKEN_BYTE[b] == is_token_byte(b)`
        // by construction, so this is bit-identical to the scalar byte path.
        let mut count = 0usize;
        let mut prev = 0u8;
        for &b in text.as_bytes() {
            let cur = TOKEN_BYTE[b as usize];
            count += (prev & !cur) as usize;
            prev = cur;
        }
        return count + prev as usize;
    }

    let mut count = 0;
    let mut in_token = false;
    for ch in text.chars() {
        if is_token_char(ch) {
            if !in_token {
                in_token = true;
            }
        } else if in_token {
            in_token = false;
            count += 1;
        }
    }
    if in_token {
        count += 1;
    }
    count
}

/// Split text into lexical tokens while preserving code/path-like identifiers.
#[must_use]
pub fn tokenize_lexical(text: &str) -> Vec<LexicalToken> {
    // ASCII byte fast path (the common case: code, English prose). For all-ASCII
    // text the byte index equals the char index and `TOKEN_BYTE` equals
    // `is_token_char` for every byte, so the emitted tokens (text/line/offsets)
    // are bit-identical — it just skips the UTF-8 decode + Unicode `is_alphanumeric`
    // per char (~1.1-1.17×, `tokenize_ascii_ab` bench). Mirrors the sibling
    // `count_lexical_tokens` ASCII fast path.
    if text.is_ascii() {
        return tokenize_lexical_ascii(text);
    }

    let mut tokens = Vec::new();
    let mut token_start: Option<usize> = None;
    let mut line = 1_u32;
    let mut token_line = 1_u32;

    for (idx, ch) in text.char_indices() {
        if is_token_char(ch) {
            if token_start.is_none() {
                token_start = Some(idx);
                token_line = line;
            }
        } else if let Some(start) = token_start.take() {
            tokens.push(LexicalToken {
                text: lower_token_text(&text[start..idx]),
                line: token_line,
                byte_start: start,
                byte_end: idx,
            });
        }

        if ch == '\n' {
            line = line.saturating_add(1);
        }
    }

    if let Some(start) = token_start {
        tokens.push(LexicalToken {
            text: lower_token_text(&text[start..]),
            line: token_line,
            byte_start: start,
            byte_end: text.len(),
        });
    }

    tokens
}

/// ASCII fast path for [`tokenize_lexical`]. Only called when `text.is_ascii()`,
/// where byte index == char index and `TOKEN_BYTE[b]` == `is_token_char(b as char)`
/// for every byte, so the output is bit-identical to the char-based path — it just
/// avoids per-char UTF-8 decoding and the Unicode `is_alphanumeric` predicate.
fn tokenize_lexical_ascii(text: &str) -> Vec<LexicalToken> {
    let bytes = text.as_bytes();
    let mut tokens = Vec::new();
    let mut token_start: Option<usize> = None;
    let mut line = 1_u32;
    let mut token_line = 1_u32;

    for (idx, &b) in bytes.iter().enumerate() {
        if TOKEN_BYTE[b as usize] == 1 {
            if token_start.is_none() {
                token_start = Some(idx);
                token_line = line;
            }
        } else if let Some(start) = token_start.take() {
            tokens.push(LexicalToken {
                text: lower_token_text(&text[start..idx]),
                line: token_line,
                byte_start: start,
                byte_end: idx,
            });
        }

        if b == b'\n' {
            line = line.saturating_add(1);
        }
    }

    if let Some(start) = token_start {
        tokens.push(LexicalToken {
            text: lower_token_text(&text[start..]),
            line: token_line,
            byte_start: start,
            byte_end: text.len(),
        });
    }

    tokens
}

#[must_use]
fn is_token_char(ch: char) -> bool {
    ch.is_alphanumeric() || matches!(ch, '_' | '-' | '.' | '/' | ':')
}

/// ASCII-only `is_token_char` for the `count_lexical_tokens` byte fast path.
/// Equals `is_token_char(b as char)` for every ASCII byte `b`.
#[inline]
const fn is_token_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.' | b'/' | b':')
}

/// Byte→token-class lookup table (`1` = token byte) for the `count_lexical_tokens`
/// ASCII fast path. Built from [`is_token_byte`] at compile time, so it is exactly
/// equal to the scalar predicate for every byte (bit-identical token counts).
#[allow(
    clippy::cast_possible_truncation,
    reason = "the loop bounds prove every index fits in u8"
)]
const TOKEN_BYTE: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut i = 0usize;
    while i < 256 {
        t[i] = is_token_byte(i as u8) as u8;
        i += 1;
    }
    t
};

fn floor_char_boundary(text: &str, index: usize) -> usize {
    let mut idx = index.min(text.len());
    while idx > 0 && !text.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn ceil_char_boundary(text: &str, index: usize) -> usize {
    let mut idx = index.min(text.len());
    while idx < text.len() && !text.is_char_boundary(idx) {
        idx += 1;
    }
    idx
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LexicalMutationKind {
    Upsert,
    Delete,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LexicalMutation {
    pub doc_id: String,
    pub revision: u64,
    pub ingestion_class: IngestionClass,
    pub change: LexicalMutationKind,
    pub text: Option<String>,
    pub title: Option<String>,
    pub metadata: HashMap<String, String>,
    pub reason: String,
}

impl LexicalMutation {
    #[must_use]
    pub fn upsert(
        doc_id: impl Into<String>,
        revision: u64,
        ingestion_class: IngestionClass,
        text: impl Into<String>,
        reason: impl Into<String>,
    ) -> Self {
        Self {
            doc_id: doc_id.into(),
            revision,
            ingestion_class,
            change: LexicalMutationKind::Upsert,
            text: Some(text.into()),
            title: None,
            metadata: std::collections::HashMap::new(),
            reason: reason.into(),
        }
    }

    #[must_use]
    pub fn delete(
        doc_id: impl Into<String>,
        revision: u64,
        ingestion_class: IngestionClass,
        reason: impl Into<String>,
    ) -> Self {
        Self {
            doc_id: doc_id.into(),
            revision,
            ingestion_class,
            change: LexicalMutationKind::Delete,
            text: None,
            title: None,
            metadata: HashMap::new(),
            reason: reason.into(),
        }
    }

    #[must_use]
    pub fn with_title(mut self, title: impl Into<String>) -> Self {
        self.title = Some(title.into());
        self
    }

    #[must_use]
    pub fn with_metadata(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.metadata.insert(key.into(), value.into());
        self
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LexicalAction {
    Upsert {
        doc_id: String,
        revision: u64,
        title: Option<String>,
        metadata: HashMap<String, String>,
        chunks: Vec<LexicalChunk>,
    },
    Delete {
        doc_id: String,
        revision: u64,
        reason: String,
    },
    Skip {
        doc_id: String,
        revision: u64,
        reason: String,
    },
}

/// Materialized document bodies must outlive Quill's borrowed mutation batch.
enum PreparedQuillMutation<'a> {
    Upsert(IndexableDocument),
    Delete(&'a str),
}

impl LexicalAction {
    fn prepare_quill(&self) -> Option<PreparedQuillMutation<'_>> {
        match self {
            Self::Upsert {
                doc_id,
                title,
                metadata,
                chunks,
                ..
            } => {
                let content = chunks_into_index_content(chunks.clone());
                let mut document = IndexableDocument::new(doc_id.clone(), content);
                document.title.clone_from(title);
                document.metadata.clone_from(metadata);
                Some(PreparedQuillMutation::Upsert(document))
            }
            Self::Delete { doc_id, .. } => Some(PreparedQuillMutation::Delete(doc_id)),
            Self::Skip { .. } => None,
        }
    }
}

/// Index backend contract used by `LexicalPipeline`.
pub trait LexicalIndexBackend {
    /// Apply a planned lexical action.
    ///
    /// # Errors
    ///
    /// Returns backend-specific errors while persisting the lexical action.
    fn apply(&mut self, action: LexicalAction) -> SearchResult<()>;
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InMemoryLexicalEntry {
    pub revision: u64,
    pub chunks: Vec<LexicalChunk>,
}

/// In-memory lexical backend used for deterministic tests and dry-runs.
#[derive(Debug, Clone, Default)]
pub struct InMemoryLexicalBackend {
    entries: BTreeMap<String, InMemoryLexicalEntry>,
}

impl InMemoryLexicalBackend {
    #[must_use]
    pub fn get(&self, doc_id: &str) -> Option<&InMemoryLexicalEntry> {
        self.entries.get(doc_id)
    }

    #[must_use]
    pub fn contains(&self, doc_id: &str) -> bool {
        self.entries.contains_key(doc_id)
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

impl LexicalIndexBackend for InMemoryLexicalBackend {
    fn apply(&mut self, action: LexicalAction) -> SearchResult<()> {
        match action {
            LexicalAction::Upsert {
                doc_id,
                revision,
                chunks,
                ..
            } => {
                self.entries
                    .insert(doc_id, InMemoryLexicalEntry { revision, chunks });
            }
            LexicalAction::Delete { doc_id, .. } => {
                self.entries.remove(&doc_id);
            }
            LexicalAction::Skip { .. } => {}
        }
        Ok(())
    }
}

/// Quill adapter for the deterministic lexical mutation planner.
///
/// Planning remains synchronous and backend-neutral. Actions are staged so a
/// caller can flush one bounded batch through Quill's async API while
/// preserving planner order across upsert and delete barriers.
pub struct QuillLexicalBackend<'a> {
    index: &'a QuillIndex,
    pending: Vec<LexicalAction>,
    scaleout_witnesses: Vec<QuillScaleoutWitness>,
}

/// Classification totals from one crash-resumable Quill flush.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct QuillResumeStats {
    /// Durable IDHASH miss; a new row was staged.
    pub absent: u64,
    /// Durable IDMAP hash matched; the existing docid was preserved.
    pub unchanged: u64,
    /// A published row required an upsert: its hash differed, or pending
    /// mutations made the published hash unsafe to use for a no-op decision.
    pub changed: u64,
    /// A stale durable identifier was tombstoned.
    pub deleted: u64,
}

impl<'a> QuillLexicalBackend<'a> {
    #[must_use]
    pub const fn new(index: &'a QuillIndex) -> Self {
        Self {
            index,
            pending: Vec::new(),
            scaleout_witnesses: Vec::new(),
        }
    }

    #[must_use]
    pub const fn pending_len(&self) -> usize {
        self.pending.len()
    }

    /// Return the `run_seq` of the most recent unconsumed scaleout witness, if
    /// any batch entered the Quill accumulation driver during prior flushes.
    #[must_use]
    pub fn latest_scaleout_run_seq(&self) -> Option<u64> {
        self.scaleout_witnesses
            .last()
            .map(|witness| witness.run_seq)
    }

    /// Consume and return the run-scoped [`QuillScaleoutWitness`] matching
    /// `run_seq`, leaving any other unconsumed witnesses intact.
    ///
    /// Consume-once: a second call with the same `run_seq` returns `None`.
    pub fn take_scaleout_witness(&mut self, run_seq: u64) -> Option<QuillScaleoutWitness> {
        self.scaleout_witnesses
            .iter()
            .position(|witness| witness.run_seq == run_seq)
            .map(|index| self.scaleout_witnesses.remove(index))
    }

    /// Consume and return all retained [`QuillScaleoutWitness`] values in exact
    /// batch execution order across upsert and delete barriers.
    ///
    /// Consume-once: a second call without another flush returns an empty `Vec`.
    pub fn take_scaleout_witnesses(&mut self) -> Vec<QuillScaleoutWitness> {
        std::mem::take(&mut self.scaleout_witnesses)
    }

    /// Flush every planned action in order through Quill.
    ///
    /// Contiguous upserts share one `upsert_documents_observed` call. Each
    /// contiguous run of deletes publishes one atomic Quill generation after
    /// all preceding upserts, preserving planner order across runs.
    ///
    /// Errors, cancellation, and dropping the future retain unacknowledged
    /// actions in planner order. A failed backend call may have partially
    /// applied its batch, so retry is at-least-once, not exactly-once. A
    /// successful flush still requires the caller's normal commit barrier;
    /// this in-memory queue is not a durable journal.
    ///
    /// # Errors
    ///
    /// Returns the typed Quill failure converted to the workspace search error.
    pub async fn flush(&mut self, cx: &Cx) -> SearchResult<()> {
        self.flush_inner(cx, false).await.map(|_| ())
    }

    /// Flush planned actions while preserving exact durable rows on restart.
    ///
    /// Each upsert probes Quill's published IDHASH. An equal IDMAP content
    /// witness is skipped only when the index has no uncommitted changes and
    /// this flush has not already mutated that identifier. Otherwise an upsert
    /// is submitted, preserving the order of repeated updates and delete barriers.
    /// Truly unchanged documents retain their original Q1 docids.
    ///
    /// # Errors
    ///
    /// Returns typed Quill identity, hashing, indexing, or deletion failures.
    pub async fn flush_resumable(&mut self, cx: &Cx) -> SearchResult<QuillResumeStats> {
        self.flush_inner(cx, true).await
    }

    /// Admit a mixed batch in an unpublished generation in one Quill
    /// transaction. The candidate owner finishes the bulk load before sealing
    /// its bundle. Admission and sealing failures leave the bundle unpublished.
    /// Homogeneous batches use the ordinary bulk writer and delete paths.
    pub(crate) async fn flush_unpublished(&mut self, cx: &Cx) -> SearchResult<()> {
        lexical_flush_checkpoint(cx)?;
        let has_upsert = self
            .pending
            .iter()
            .any(|action| matches!(action, LexicalAction::Upsert { .. }));
        let has_delete = self
            .pending
            .iter()
            .any(|action| matches!(action, LexicalAction::Delete { .. }));
        if !has_upsert || !has_delete {
            return self.flush(cx).await;
        }
        let mut prepared = Vec::new();
        for action in &self.pending {
            lexical_flush_checkpoint(cx)?;
            if let Some(mutation) = action.prepare_quill() {
                prepared.push(mutation);
            }
        }
        let operations = prepared
            .iter()
            .map(|mutation| match mutation {
                PreparedQuillMutation::Upsert(document) => QuillMutation::Upsert(document),
                PreparedQuillMutation::Delete(id) => QuillMutation::Delete(id),
            })
            .collect::<Vec<_>>();
        self.index.apply_mutations_visible(cx, &operations).await?;
        self.pending.clear();
        Ok(())
    }

    async fn flush_inner(&mut self, cx: &Cx, resumable: bool) -> SearchResult<QuillResumeStats> {
        lexical_flush_checkpoint(cx)?;
        let mut progress = FlushProgress::new(&mut self.pending);
        let mut documents = Vec::new();
        let mut stats = QuillResumeStats::default();
        let mut mutated_ids = HashSet::new();

        let mut cursor = 0;
        while cursor < progress.actions().len() {
            lexical_flush_checkpoint(cx)?;
            let offset = cursor;
            cursor += 1;
            // Keep the original action until its write is acknowledged. In
            // particular, dropping this future at an await must not lose work.
            match progress.actions()[offset].prepare_quill() {
                Some(PreparedQuillMutation::Upsert(document)) => {
                    if resumable {
                        let candidate_hash = indexable_document_content_hash(&document)?;
                        // A published witness cannot describe a preceding
                        // change still in this batch or an uncommitted flush.
                        // In particular A -> B -> A is not an unchanged A.
                        let can_skip = !mutated_ids.contains(&document.id)
                            && !self.index.has_uncommitted_changes();
                        match self.index.document_witness(&document.id)? {
                            Some(witness) if can_skip && witness.content_hash == candidate_hash => {
                                stats.unchanged = stats.unchanged.saturating_add(1);
                                continue;
                            }
                            Some(_) => {
                                stats.changed = stats.changed.saturating_add(1);
                            }
                            None => {
                                stats.absent = stats.absent.saturating_add(1);
                            }
                        }
                        mutated_ids.insert(document.id.clone());
                    }
                    documents.push(document);
                }
                Some(PreparedQuillMutation::Delete(_)) => {
                    if !documents.is_empty() {
                        let observed = self.index.upsert_documents_observed(cx, &documents).await;
                        record_observed_upsert(&mut self.scaleout_witnesses, observed)?;
                        documents.clear();
                    }
                    if self.index.has_uncommitted_changes() {
                        LexicalWrite::commit(self.index, cx).await?;
                    }
                    // The upsert prefix has crossed its publication barrier.
                    // An interrupted deletion run must retain every ID in the
                    // run, including when publication has an unknown outcome.
                    progress.acknowledge_through(offset);
                    let mut ids = Vec::new();
                    for action in &progress.actions()[offset..] {
                        let LexicalAction::Delete { doc_id, .. } = action else {
                            break;
                        };
                        lexical_flush_checkpoint(cx)?;
                        ids.push(doc_id.as_str());
                    }
                    cursor = offset + ids.len();
                    let deleted = self.index.delete_documents(cx, &ids).await?;
                    stats.deleted = stats.deleted.saturating_add(deleted as u64);
                    if resumable {
                        mutated_ids.extend(ids.into_iter().map(str::to_owned));
                    }
                    progress.acknowledge_through(cursor);
                }
                None => {}
            }
        }
        if !documents.is_empty() {
            let observed = self.index.upsert_documents_observed(cx, &documents).await;
            record_observed_upsert(&mut self.scaleout_witnesses, observed)?;
        }
        // Quill may publish replacements here; new rows can remain staged.
        // The caller still owns the final commit barrier for pending writes.
        progress.acknowledge_through(progress.actions().len());
        Ok(stats)
    }
}

fn record_observed_upsert(
    scaleout_witnesses: &mut Vec<QuillScaleoutWitness>,
    mut observed: frankensearch_quill::QuillObservedUpsert,
) -> SearchResult<()> {
    if let Some(witness) = observed.take_witness() {
        scaleout_witnesses.push(witness);
    }
    observed.result.map_err(SearchError::from)
}

fn lexical_flush_checkpoint(cx: &Cx) -> SearchResult<()> {
    cx.checkpoint().map_err(|error| SearchError::Cancelled {
        phase: "fsfs.lexical.flush".to_owned(),
        reason: cx
            .cancel_reason()
            .map_or_else(|| error.to_string(), |reason| reason.to_string()),
    })
}

/// Rebuild the text the planned chunks cover, each byte exactly once.
///
/// Adjacent chunks overlap by the policy's overlap span. Concatenating their
/// texts would index and store every overlap twice (inflating BM25 term
/// frequencies and document length) and split a word wherever a chunk ends
/// inside it, so each later chunk contributes only what follows its
/// predecessor's end.
fn chunks_into_index_content(chunks: Vec<LexicalChunk>) -> String {
    let mut chunks = chunks.into_iter();
    let Some(first) = chunks.next() else {
        return String::new();
    };
    let mut covered_end = first.byte_end;
    let mut content = first.text;
    for chunk in chunks {
        // Both offsets are char boundaries of the body, so the difference is
        // one inside `chunk.text`, which is exactly that body slice.
        let skip = covered_end.saturating_sub(chunk.byte_start);
        if let Some(rest) = chunk.text.get(skip..) {
            content.push_str(rest);
        }
        covered_end = covered_end.max(chunk.byte_end);
    }
    content
}

impl LexicalIndexBackend for QuillLexicalBackend<'_> {
    fn apply(&mut self, action: LexicalAction) -> SearchResult<()> {
        self.pending.push(action);
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LexicalBatchStats {
    pub planned: u64,
    pub upserted: u64,
    pub deleted: u64,
    pub skipped: u64,
    pub emitted_chunks: u64,
    pub emitted_tokens: u64,
}

impl LexicalBatchStats {
    fn record_action(&mut self, action: &LexicalAction) {
        self.planned = self.planned.saturating_add(1);
        match action {
            LexicalAction::Upsert { chunks, .. } => {
                self.upserted = self.upserted.saturating_add(1);
                self.emitted_chunks = self.emitted_chunks.saturating_add(chunks.len() as u64);
                self.emitted_tokens = self
                    .emitted_tokens
                    .saturating_add(chunks.iter().map(|chunk| chunk.token_count as u64).sum());
            }
            LexicalAction::Delete { .. } => {
                self.deleted = self.deleted.saturating_add(1);
            }
            LexicalAction::Skip { .. } => {
                self.skipped = self.skipped.saturating_add(1);
            }
        }
    }
}

/// Backend-agnostic lexical indexing orchestrator.
#[derive(Debug, Clone)]
pub struct LexicalPipeline<B: LexicalIndexBackend> {
    chunk_policy: LexicalChunkPolicy,
    performance_targets: LexicalPerformanceTargets,
    backend: B,
}

impl<B: LexicalIndexBackend> LexicalPipeline<B> {
    #[must_use]
    pub fn new(backend: B) -> Self {
        Self {
            chunk_policy: LexicalChunkPolicy::default(),
            performance_targets: LexicalPerformanceTargets::default(),
            backend,
        }
    }

    #[must_use]
    pub const fn with_chunk_policy(mut self, chunk_policy: LexicalChunkPolicy) -> Self {
        self.chunk_policy = chunk_policy;
        self
    }

    #[must_use]
    pub const fn with_performance_targets(
        mut self,
        performance_targets: LexicalPerformanceTargets,
    ) -> Self {
        self.performance_targets = performance_targets;
        self
    }

    #[must_use]
    pub const fn chunk_policy(&self) -> LexicalChunkPolicy {
        self.chunk_policy
    }

    #[must_use]
    pub const fn performance_targets(&self) -> LexicalPerformanceTargets {
        self.performance_targets
    }

    #[must_use]
    pub const fn backend(&self) -> &B {
        &self.backend
    }

    #[must_use]
    pub const fn backend_mut(&mut self) -> &mut B {
        &mut self.backend
    }

    #[must_use]
    pub fn into_backend(self) -> B {
        self.backend
    }

    /// Index initial corpus rows.
    ///
    /// # Errors
    ///
    /// Returns an error if a mutation is invalid or backend application fails.
    pub fn apply_initial(&mut self, docs: &[LexicalMutation]) -> SearchResult<LexicalBatchStats> {
        self.apply_mutations(docs)
    }

    /// Apply incremental lexical updates/deletes/reclassifications.
    ///
    /// # Errors
    ///
    /// Returns an error if a mutation is invalid or backend application fails.
    pub fn apply_incremental(
        &mut self,
        updates: &[LexicalMutation],
    ) -> SearchResult<LexicalBatchStats> {
        self.apply_mutations(updates)
    }

    /// Map a mutation to a deterministic lexical action.
    ///
    /// # Errors
    ///
    /// Returns an error when mutation fields fail validation.
    pub fn plan_action(&self, mutation: &LexicalMutation) -> SearchResult<LexicalAction> {
        ensure_doc_id(&mutation.doc_id)?;

        if mutation.change == LexicalMutationKind::Delete {
            return Ok(LexicalAction::Delete {
                doc_id: mutation.doc_id.clone(),
                revision: mutation.revision,
                reason: mutation.reason.clone(),
            });
        }

        if mutation.ingestion_class == IngestionClass::Skip {
            return Ok(LexicalAction::Delete {
                doc_id: mutation.doc_id.clone(),
                revision: mutation.revision,
                reason: "reclassified_non_lexical".to_owned(),
            });
        }

        // A metadata-only file stays findable by its path and, through the
        // title, its name; its content is never indexed.
        let body = if mutation.ingestion_class == IngestionClass::MetadataOnly {
            mutation.doc_id.as_str()
        } else {
            mutation.text.as_deref().unwrap_or_default()
        };
        if body.trim().is_empty() {
            return Ok(LexicalAction::Delete {
                doc_id: mutation.doc_id.clone(),
                revision: mutation.revision,
                reason: "empty_text".to_owned(),
            });
        }

        let chunks = self.chunk_policy.chunk_text(body);
        if chunks.is_empty() {
            return Ok(LexicalAction::Skip {
                doc_id: mutation.doc_id.clone(),
                revision: mutation.revision,
                reason: "no_chunks_emitted".to_owned(),
            });
        }

        Ok(LexicalAction::Upsert {
            doc_id: mutation.doc_id.clone(),
            revision: mutation.revision,
            title: mutation.title.clone(),
            metadata: mutation.metadata.clone(),
            chunks,
        })
    }

    fn apply_mutations(&mut self, updates: &[LexicalMutation]) -> SearchResult<LexicalBatchStats> {
        let mut stats = LexicalBatchStats::default();

        for mutation in updates {
            let action = self.plan_action(mutation)?;
            stats.record_action(&action);

            match &action {
                LexicalAction::Upsert {
                    doc_id,
                    revision,
                    chunks,
                    ..
                } => {
                    debug!(
                        target: "frankensearch.fsfs.lexical",
                        doc_id,
                        revision,
                        chunks = chunks.len(),
                        reason = mutation.reason,
                        "lexical upsert applied"
                    );
                }
                LexicalAction::Delete {
                    doc_id,
                    revision,
                    reason,
                } => {
                    debug!(
                        target: "frankensearch.fsfs.lexical",
                        doc_id,
                        revision,
                        reason,
                        "lexical delete applied"
                    );
                }
                LexicalAction::Skip {
                    doc_id,
                    revision,
                    reason,
                } => {
                    debug!(
                        target: "frankensearch.fsfs.lexical",
                        doc_id,
                        revision,
                        reason,
                        "lexical mutation skipped"
                    );
                }
            }

            self.backend.apply(action)?;
        }

        Ok(stats)
    }
}

fn ensure_doc_id(doc_id: &str) -> SearchResult<()> {
    if doc_id.trim().is_empty() {
        return Err(SearchError::InvalidConfig {
            field: "lexical.doc_id".to_owned(),
            value: doc_id.to_owned(),
            reason: "must not be empty".to_owned(),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use asupersync::test_utils::run_test_with_cx;
    use frankensearch_core::SearchError;
    use frankensearch_quill::{QuillConfig, QuillIndex, SegmentStatsProvider};

    use super::{
        InMemoryLexicalBackend, LexicalAction, LexicalChunkPolicy, LexicalIndexBackend,
        LexicalMutation, LexicalPerformanceTargets, LexicalPipeline, QuillLexicalBackend,
        TARGET_INCREMENTAL_P95_LATENCY_MS, TARGET_INCREMENTAL_UPDATES_PER_SECOND,
        TARGET_INITIAL_DOCS_PER_SECOND, chunks_into_index_content, tokenize_lexical,
    };
    use crate::config::IngestionClass;

    #[test]
    fn tokenize_lexical_preserves_code_and_path_tokens() {
        let tokens = tokenize_lexical("src/main.rs -> fn run_fast(x: i32) { return x; }");
        let token_texts: Vec<&str> = tokens.iter().map(|token| token.text.as_str()).collect();
        assert!(token_texts.contains(&"src/main.rs"));
        assert!(token_texts.contains(&"run_fast"));
        assert!(token_texts.contains(&"i32"));
    }

    #[test]
    fn chunk_policy_is_deterministic_with_overlap() {
        let policy = LexicalChunkPolicy {
            max_chars: 10,
            overlap_chars: 3,
        };
        let text = "abcdefghijklmnopqrstuvwxyz";
        let chunks = policy.chunk_text(text);
        assert_eq!(chunks.len(), 4);
        assert_eq!(chunks[0].byte_start, 0);
        assert_eq!(chunks[0].byte_end, 10);
        assert_eq!(chunks[1].byte_start, 7);
        assert_eq!(chunks[1].byte_end, 17);
    }

    #[test]
    fn quill_content_is_projected_from_planned_chunks() {
        let policy = LexicalChunkPolicy {
            max_chars: 10,
            overlap_chars: 3,
        };
        let chunks = policy.chunk_text("abcdefghijklmnopqrstuvwxyz");
        assert!(chunks.len() > 1, "the fixture must cross chunk boundaries");
        // Overlapping spans are indexed once, with no seam inserted.
        assert_eq!(
            chunks_into_index_content(chunks),
            "abcdefghijklmnopqrstuvwxyz"
        );

        // Multi-byte text whose cuts fall back to char boundaries, and the
        // default policy on a word longer than a chunk.
        let multibyte = format!("appendnovel α {} tail", "β".repeat(450));
        for policy in [policy, LexicalChunkPolicy::default()] {
            let chunks = policy.chunk_text(&multibyte);
            assert!(chunks.len() > 1);
            assert_eq!(chunks_into_index_content(chunks), multibyte);
        }
    }

    #[test]
    fn lexical_query_text_escapes_colons_that_name_no_field() {
        for (query, expected) in [
            ("HashMap::new", r"HashMap\:\:new"),
            ("std::io::Result", r"std\:\:io\:\:Result"),
            ("https://sqlite.org", r"https\://sqlite.org"),
            ("TODO: flaky", r"TODO\: flaky"),
            ("lang:rust", r"lang\:rust"),
            // A real field keeps its prefix, also after a group or negation.
            ("title:rust", "title:rust"),
            ("(title:rust) -content:beta", "(title:rust) -content:beta"),
            // `title::x` is not a field prefix; a quoted phrase is literal.
            ("title::x", r"title\:\:x"),
            ("\"std::io\" error", "\"std::io\" error"),
            // An escape the user already wrote is kept as is.
            (r"a\:b", r"a\:b"),
        ] {
            assert_eq!(super::lexical_query_text(query), expected, "{query}");
        }
        assert!(matches!(
            super::lexical_query_text("plain query"),
            std::borrow::Cow::Borrowed(_)
        ));
    }

    #[test]
    fn lexical_query_text_normalizes_phrase_exclusions_without_rewriting_positives() {
        for (query, expected) in [
            (
                r#"HashMap::new not "internal secret""#,
                r#"HashMap\:\:new NOT "internal secret""#,
            ),
            (
                r"\-literal nOt 'secret phrase'",
                r"\-literal NOT 'secret phrase'",
            ),
            (
                r#"title:"not \"secret\"" Not "outside secret""#,
                r#"title:"not \"secret\"" NOT "outside secret""#,
            ),
            (
                "needle -AND -OR -NOT -absent",
                "needle -\"AND\" -\"OR\" -\"NOT\" -absent",
            ),
            (
                r#"title:"-AND" \-OR -NOT HashMap::new"#,
                r#"title:"-AND" \-OR -"NOT" HashMap\:\:new"#,
            ),
        ] {
            assert_eq!(super::lexical_query_text(query), expected, "{query}");
        }
        for query in [
            r#"needle NOT "secret""#,
            r#""say not \"secret\"""#,
            r#"title:'not "secret"'"#,
            r"\-literal",
            "this is not excluded",
            r#""-AND" title:'-OR' \-NOT --AND -ORganic"#,
        ] {
            assert!(
                matches!(
                    super::lexical_query_text(query),
                    std::borrow::Cow::Borrowed(value) if value == query
                ),
                "{query}",
            );
        }
    }

    #[test]
    fn reclassification_to_skip_emits_delete_action() {
        let pipeline = LexicalPipeline::new(InMemoryLexicalBackend::default());
        let mutation = LexicalMutation::upsert(
            "doc-a",
            2,
            IngestionClass::Skip,
            "still has text",
            "policy downgrade",
        );
        let action = pipeline.plan_action(&mutation).expect("plan action");
        assert!(matches!(action, LexicalAction::Delete { .. }));
    }

    #[test]
    fn metadata_only_indexes_the_path_never_the_content() {
        let pipeline = LexicalPipeline::new(InMemoryLexicalBackend::default());
        let mutation = LexicalMutation::upsert(
            "dist/vendor/minified.js",
            2,
            IngestionClass::MetadataOnly,
            "var quokka=1;",
            "policy downgrade",
        )
        .with_title("minified.js");
        let action = pipeline.plan_action(&mutation).expect("plan action");
        let LexicalAction::Upsert { title, chunks, .. } = action else {
            panic!("a metadata-only file keeps a lexical row, got {action:?}");
        };
        assert_eq!(title.as_deref(), Some("minified.js"));
        assert_eq!(chunks_into_index_content(chunks), "dist/vendor/minified.js");
    }

    #[test]
    fn pipeline_supports_initial_and_incremental_updates() {
        let mut pipeline = LexicalPipeline::new(InMemoryLexicalBackend::default());

        let initial = [LexicalMutation::upsert(
            "doc-a",
            1,
            IngestionClass::FullSemanticLexical,
            "rust async structured concurrency",
            "initial ingest",
        )];
        let initial_stats = pipeline.apply_initial(&initial).expect("initial apply");
        assert_eq!(initial_stats.upserted, 1);
        assert!(pipeline.backend().contains("doc-a"));
        assert_eq!(
            pipeline.backend().get("doc-a").expect("entry").revision,
            1,
            "initial revision should be tracked"
        );

        let update = [LexicalMutation::upsert(
            "doc-a",
            2,
            IngestionClass::LexicalOnly,
            "updated lexical payload",
            "file changed",
        )];
        let update_stats = pipeline
            .apply_incremental(&update)
            .expect("incremental upsert");
        assert_eq!(update_stats.upserted, 1);
        assert_eq!(
            pipeline.backend().get("doc-a").expect("entry").revision,
            2,
            "incremental update should advance revision"
        );

        let reclassify = [LexicalMutation::upsert(
            "doc-a",
            3,
            IngestionClass::Skip,
            "text ignored",
            "policy reclassification",
        )];
        let delete_stats = pipeline
            .apply_incremental(&reclassify)
            .expect("incremental delete");
        assert_eq!(delete_stats.deleted, 1);
        assert!(!pipeline.backend().contains("doc-a"));
    }

    #[test]
    fn lexical_flush_stops_at_checkpoint_when_cancelled() {
        run_test_with_cx(|cx| async move {
            let index = QuillIndex::in_memory(QuillConfig {
                max_ingest_shards: 1,
                deterministic_ingest: true,
                ..QuillConfig::default()
            })
            .expect("create in-memory Quill index");
            let mut pipeline = LexicalPipeline::new(QuillLexicalBackend::new(&index));
            pipeline
                .apply_initial(&[LexicalMutation::upsert(
                    "doc-cancel",
                    1,
                    IngestionClass::FullSemanticLexical,
                    "cancel body",
                    "cancel",
                )])
                .expect("plan cancelled flush");
            assert_eq!(pipeline.backend().pending_len(), 1);

            cx.cancel_with(asupersync::CancelKind::User, Some("lexical flush cancel"));
            let error = pipeline
                .backend_mut()
                .flush(&cx)
                .await
                .expect_err("cancelled flush must not apply pending actions");
            assert!(
                matches!(error, SearchError::Cancelled { ref phase, .. } if phase == "fsfs.lexical.flush"),
                "expected lexical flush checkpoint cancel, got {error:?}"
            );
            assert_eq!(
                pipeline.backend().pending_len(),
                1,
                "cancel before drain must leave pending actions in place"
            );
        });
    }

    #[test]
    fn quill_flush_retains_rejected_suffix_after_published_delete() {
        for resumable in [false, true] {
            run_test_with_cx(move |cx| async move {
                let index = QuillIndex::in_memory(QuillConfig {
                    max_ingest_shards: 1,
                    deterministic_ingest: true,
                    ..QuillConfig::default()
                })
                .expect("create in-memory Quill index");
                let mut pipeline = LexicalPipeline::new(QuillLexicalBackend::new(&index));
                let class = IngestionClass::FullSemanticLexical;
                pipeline
                    .apply_initial(&[
                        LexicalMutation::upsert("published", 1, class, "alpha", "initial"),
                        LexicalMutation::upsert("sibling", 1, class, "alpha", "initial"),
                        LexicalMutation::delete("published", 2, class, "removed"),
                        LexicalMutation::delete("sibling", 2, class, "removed"),
                    ])
                    .expect("plan mixed batch");
                // Exercise the public backend boundary directly: the planner
                // rejects empty IDs itself, but the backend queues actions and
                // learns about this rejection from the real Quill write call.
                pipeline
                    .backend_mut()
                    .apply(LexicalAction::Upsert {
                        doc_id: String::new(),
                        revision: 1,
                        title: None,
                        metadata: std::collections::HashMap::new(),
                        chunks: LexicalChunkPolicy::default().chunk_text("invalid"),
                    })
                    .expect("queue malformed backend action");
                pipeline
                    .apply_incremental(&[LexicalMutation::upsert(
                        "later", 1, class, "beta", "initial",
                    )])
                    .expect("queue later valid action");
                let rejected_suffix = pipeline.backend().pending[4..].to_vec();

                for _ in 0..2 {
                    let result = if resumable {
                        pipeline
                            .backend_mut()
                            .flush_resumable(&cx)
                            .await
                            .map(|_| ())
                    } else {
                        pipeline.backend_mut().flush(&cx).await
                    };
                    let error = result.expect_err("Quill must reject an empty document ID");
                    assert!(
                        error.to_string().contains("document id must be nonempty"),
                        "expected actual Quill admission failure, got {error:?}"
                    );
                    assert_eq!(
                        pipeline.backend().pending,
                        rejected_suffix,
                        "retain the rejected suffix in order on initial failure and retry"
                    );
                    assert_eq!(
                        index
                            .segment_stats()
                            .expect("read published stats")
                            .live_docs,
                        0,
                        "the earlier delete is published and the rejected rows remain absent"
                    );
                    assert!(
                        index
                            .search_doc_ids(&cx, "alpha", 10)
                            .expect("query deleted row")
                            .is_empty()
                    );
                }
            });
        }
    }

    #[test]
    fn quill_deletion_run_publishes_once_and_reopens_with_only_survivors() {
        run_test_with_cx(|cx| async move {
            let root = tempfile::tempdir().expect("create delete fixture");
            let path = root.path().join("lexical");
            let config = QuillConfig {
                max_ingest_shards: 1,
                deterministic_ingest: true,
                ..QuillConfig::default()
            };
            let index = QuillIndex::create(&cx, &path, config.clone())
                .await
                .expect("create durable index");
            let class = IngestionClass::LexicalOnly;
            let mut pipeline = LexicalPipeline::new(QuillLexicalBackend::new(&index));
            let initial = ["keep", "first", "second"].map(|id| {
                LexicalMutation::upsert(id, 1, class, "common searchable text", "initial")
            });
            pipeline.apply_initial(&initial).unwrap();
            pipeline.backend_mut().flush(&cx).await.unwrap();
            index.commit(&cx).await.unwrap();
            let before = index.segment_stats().unwrap().published_generation;
            let pinned = index.pin_search(&cx).unwrap();

            let deletions = ["first", "missing", "first", "second"]
                .map(|id| LexicalMutation::delete(id, 2, class, "removed"));
            pipeline.apply_incremental(&deletions).unwrap();
            let stats = pipeline.backend_mut().flush_resumable(&cx).await.unwrap();
            assert_eq!(stats.deleted, 2);
            assert_eq!(
                index.segment_stats().unwrap().published_generation,
                before + 1
            );
            assert_eq!(
                pinned
                    .search_paginated(&cx, "common", 10, 0, true)
                    .unwrap()
                    .hits
                    .len(),
                3
            );

            pipeline.apply_incremental(&deletions).unwrap();
            pipeline.backend_mut().flush(&cx).await.unwrap();
            assert_eq!(
                index.segment_stats().unwrap().published_generation,
                before + 1
            );
            drop(pipeline);
            drop(pinned);
            drop(index);
            let reopened = QuillIndex::open(&cx, &path, config).await.unwrap();
            let hits = reopened.search_doc_ids(&cx, "common", 10).unwrap();
            assert_eq!(hits.len(), 1);
            assert_eq!(hits[0].document_id, "keep");
        });
    }

    #[test]
    fn mixed_candidate_keeps_its_durable_predecessor_until_sealed() {
        run_test_with_cx(|cx| async move {
            let root = tempfile::tempdir().unwrap();
            let path = root.path().join("lexical");
            let config = QuillConfig {
                bulk_load_mode: true,
                deterministic_ingest: true,
                max_ingest_shards: 1,
                delta_budget_bytes: usize::MAX,
                max_visibility_lag_ms: u64::MAX,
                ..QuillConfig::default()
            };
            let index = QuillIndex::create(&cx, &path, config.clone())
                .await
                .unwrap();
            let class = IngestionClass::LexicalOnly;
            let mut pipeline = LexicalPipeline::new(QuillLexicalBackend::new(&index));
            let initial = ["old", "rewrite"]
                .map(|id| LexicalMutation::upsert(id, 1, class, "predecessor", "initial"));
            pipeline.apply_initial(&initial).unwrap();
            pipeline.backend_mut().flush(&cx).await.unwrap();
            index.commit(&cx).await.unwrap();
            let before = index.segment_stats().unwrap().published_generation;
            let changes = [
                LexicalMutation::upsert("new", 2, class, "successor", "new"),
                LexicalMutation::delete("old", 2, class, "removed"),
                LexicalMutation::upsert("rewrite", 2, class, "discarded", "changed"),
                LexicalMutation::delete("rewrite", 3, class, "removed"),
                LexicalMutation::upsert("rewrite", 4, class, "successor", "recreated"),
            ];
            pipeline.apply_incremental(&changes).unwrap();
            pipeline.backend_mut().flush_unpublished(&cx).await.unwrap();
            assert_eq!(pipeline.backend().pending_len(), 0);
            assert_eq!(index.search_doc_ids(&cx, "successor", 10).unwrap().len(), 2);
            assert!(
                index
                    .search_doc_ids(&cx, "discarded", 10)
                    .unwrap()
                    .is_empty()
            );
            assert!(
                index
                    .search_doc_ids(&cx, "predecessor", 10)
                    .unwrap()
                    .is_empty()
            );

            let durable = frankensearch_quill::QuillSearchIndex::open(&cx, &path, config.clone())
                .await
                .unwrap();
            assert_eq!(
                durable.segment_stats().unwrap().published_generation,
                before
            );
            assert_eq!(
                durable
                    .search_doc_ids(&cx, "predecessor", 10)
                    .unwrap()
                    .len(),
                2
            );
            assert!(
                durable
                    .search_doc_ids(&cx, "successor", 10)
                    .unwrap()
                    .is_empty()
            );
            index.finish_bulk_load(&cx).await.unwrap();
            drop(pipeline);
            drop(index);
            let reopened = frankensearch_quill::QuillSearchIndex::open(&cx, &path, config)
                .await
                .unwrap();
            assert!(
                reopened
                    .search_doc_ids(&cx, "predecessor", 10)
                    .unwrap()
                    .is_empty()
            );
            assert!(
                reopened
                    .search_doc_ids(&cx, "discarded", 10)
                    .unwrap()
                    .is_empty()
            );
            let hits = reopened.search_doc_ids(&cx, "successor", 10).unwrap();
            let mut ids = hits
                .iter()
                .map(|hit| hit.document_id.as_str())
                .collect::<Vec<_>>();
            ids.sort_unstable();
            assert_eq!(ids, ["new", "rewrite"]);
        });
    }

    #[test]
    fn rejected_mixed_candidate_leaves_earlier_deletions_pending() {
        run_test_with_cx(|cx| async move {
            let index = QuillIndex::in_memory(QuillConfig::default()).unwrap();
            let class = IngestionClass::LexicalOnly;
            let mut pipeline = LexicalPipeline::new(QuillLexicalBackend::new(&index));
            let original = LexicalMutation::upsert("old", 1, class, "original", "initial");
            pipeline.apply_initial(&[original]).unwrap();
            pipeline.backend_mut().flush(&cx).await.unwrap();
            index.commit(&cx).await.unwrap();
            let before = index.segment_stats().unwrap().published_generation;
            let deletion = LexicalMutation::delete("old", 2, class, "removed");
            pipeline.apply_incremental(&[deletion]).unwrap();
            pipeline
                .backend_mut()
                .apply(LexicalAction::Upsert {
                    doc_id: String::new(),
                    revision: 2,
                    title: None,
                    metadata: std::collections::HashMap::new(),
                    chunks: LexicalChunkPolicy::default().chunk_text("invalid"),
                })
                .unwrap();
            let error = pipeline
                .backend_mut()
                .flush_unpublished(&cx)
                .await
                .unwrap_err();
            assert!(
                error.to_string().contains("document id must be nonempty"),
                "{error}"
            );
            assert_eq!(pipeline.backend().pending_len(), 2);
            assert_eq!(index.segment_stats().unwrap().published_generation, before);
            let hits = index.search_doc_ids(&cx, "original", 10).unwrap();
            assert_eq!(hits.len(), 1);
            assert_eq!(hits[0].document_id, "old");
        });
    }

    #[test]
    fn quill_backend_flushes_planned_upserts_and_deletes() {
        run_test_with_cx(|cx| async move {
            let index = QuillIndex::in_memory(QuillConfig {
                max_ingest_shards: 1,
                deterministic_ingest: true,
                ..QuillConfig::default()
            })
            .expect("create in-memory Quill index");
            let backend = QuillLexicalBackend::new(&index);
            let mut pipeline = LexicalPipeline::new(backend);
            let mutations = [
                LexicalMutation::upsert(
                    "doc-a",
                    1,
                    IngestionClass::FullSemanticLexical,
                    "alpha lexical body",
                    "initial",
                )
                .with_title("Alpha")
                .with_metadata("source", "test"),
                LexicalMutation::upsert(
                    "doc-b",
                    1,
                    IngestionClass::LexicalOnly,
                    "beta lexical body",
                    "initial",
                ),
            ];
            let stats = pipeline
                .apply_initial(&mutations)
                .expect("plan Quill batch");
            assert_eq!(stats.upserted, 2);
            assert_eq!(pipeline.backend().pending_len(), 2);
            pipeline
                .backend_mut()
                .flush(&cx)
                .await
                .expect("flush Quill batch");
            index.commit(&cx).await.expect("commit Quill batch");
            assert_eq!(
                index
                    .segment_stats()
                    .expect("read committed Quill segment stats")
                    .live_docs,
                2
            );
            assert_eq!(
                index
                    .search_doc_ids(&cx, "alpha", 10)
                    .expect("query Quill")
                    .iter()
                    .map(|hit| hit.document_id.clone())
                    .collect::<Vec<_>>(),
                vec!["doc-a"]
            );

            let update = [LexicalMutation::upsert(
                "doc-a",
                2,
                IngestionClass::FullSemanticLexical,
                "gamma replacement body",
                "changed",
            )];
            pipeline
                .apply_incremental(&update)
                .expect("plan Quill update");
            pipeline
                .backend_mut()
                .flush(&cx)
                .await
                .expect("flush Quill update");
            index.commit(&cx).await.expect("commit Quill update");
            assert!(
                index
                    .search_doc_ids(&cx, "alpha", 10)
                    .expect("query replaced Quill text")
                    .is_empty()
            );
            assert_eq!(
                index
                    .search_doc_ids(&cx, "gamma", 10)
                    .expect("query updated Quill text")
                    .iter()
                    .map(|hit| hit.document_id.clone())
                    .collect::<Vec<_>>(),
                vec!["doc-a"]
            );

            let delete = [LexicalMutation::delete(
                "doc-a",
                3,
                IngestionClass::FullSemanticLexical,
                "removed",
            )];
            let stats = pipeline
                .apply_incremental(&delete)
                .expect("plan Quill delete");
            assert_eq!(stats.deleted, 1);
            pipeline
                .backend_mut()
                .flush(&cx)
                .await
                .expect("flush Quill delete");
            index.commit(&cx).await.expect("commit Quill delete");
            assert!(
                index
                    .search_doc_ids(&cx, "alpha", 10)
                    .expect("query deleted Quill document")
                    .is_empty()
            );

            let mixed = [
                LexicalMutation::upsert(
                    "doc-c",
                    4,
                    IngestionClass::FullSemanticLexical,
                    "delta replacement body",
                    "mixed barrier",
                ),
                LexicalMutation::delete("doc-b", 4, IngestionClass::LexicalOnly, "mixed barrier"),
            ];
            pipeline
                .apply_incremental(&mixed)
                .expect("plan mixed Quill barrier");
            pipeline
                .backend_mut()
                .flush_resumable(&cx)
                .await
                .expect("flush upsert before delete barrier");
            assert_eq!(
                index
                    .search_doc_ids(&cx, "delta", 10)
                    .expect("query mixed upsert")
                    .iter()
                    .map(|hit| hit.document_id.clone())
                    .collect::<Vec<_>>(),
                vec!["doc-c"]
            );
            assert!(
                index
                    .search_doc_ids(&cx, "beta", 10)
                    .expect("query mixed delete")
                    .is_empty()
            );

            let staged = [LexicalMutation::upsert(
                "doc-d",
                5,
                IngestionClass::FullSemanticLexical,
                "epsilon pending body",
                "cross-flush barrier",
            )];
            pipeline
                .apply_incremental(&staged)
                .expect("plan cross-flush upsert");
            pipeline
                .backend_mut()
                .flush_resumable(&cx)
                .await
                .expect("stage cross-flush upsert");
            assert!(index.has_uncommitted_changes());

            let cross_flush_delete = [LexicalMutation::delete(
                "doc-c",
                6,
                IngestionClass::FullSemanticLexical,
                "cross-flush barrier",
            )];
            pipeline
                .apply_incremental(&cross_flush_delete)
                .expect("plan cross-flush delete");
            pipeline
                .backend_mut()
                .flush_resumable(&cx)
                .await
                .expect("commit prior upsert before cross-flush delete");
            assert!(
                index
                    .search_doc_ids(&cx, "delta", 10)
                    .expect("query cross-flush delete")
                    .is_empty()
            );
            assert_eq!(
                index
                    .search_doc_ids(&cx, "epsilon", 10)
                    .expect("query cross-flush upsert")
                    .iter()
                    .map(|hit| hit.document_id.clone())
                    .collect::<Vec<_>>(),
                vec!["doc-d"]
            );
        });
    }

    #[test]
    fn quill_resumable_flush_preserves_equal_docid_and_replaces_hash_mismatch() {
        run_test_with_cx(|cx| async move {
            let index = QuillIndex::in_memory(QuillConfig {
                max_ingest_shards: 1,
                deterministic_ingest: true,
                ..QuillConfig::default()
            })
            .expect("create resumable Quill fixture");
            let mut pipeline = LexicalPipeline::new(QuillLexicalBackend::new(&index));
            let initial = [
                LexicalMutation::upsert(
                    "stable",
                    1,
                    IngestionClass::FullSemanticLexical,
                    "common stable body",
                    "initial",
                ),
                LexicalMutation::upsert(
                    "changed",
                    1,
                    IngestionClass::FullSemanticLexical,
                    "common old body",
                    "initial",
                ),
            ];
            pipeline.apply_initial(&initial).expect("plan initial rows");
            pipeline
                .backend_mut()
                .flush(&cx)
                .await
                .expect("flush initial rows");
            index.commit(&cx).await.expect("commit initial rows");
            let stable_before = index
                .document_witness("stable")
                .expect("probe stable row")
                .expect("stable row");
            let changed_before = index
                .document_witness("changed")
                .expect("probe changed row")
                .expect("changed row");

            let resumed = [
                initial[0].clone(),
                LexicalMutation::upsert(
                    "changed",
                    2,
                    IngestionClass::FullSemanticLexical,
                    "common replacement body",
                    "resume_changed",
                ),
                LexicalMutation::upsert(
                    "absent",
                    1,
                    IngestionClass::FullSemanticLexical,
                    "common new body",
                    "resume_absent",
                ),
            ];
            pipeline.apply_initial(&resumed).expect("plan resumed rows");
            let resume_stats = pipeline
                .backend_mut()
                .flush_resumable(&cx)
                .await
                .expect("classify resumed rows");
            assert_eq!(resume_stats.unchanged, 1);
            assert_eq!(resume_stats.changed, 1);
            assert_eq!(resume_stats.absent, 1);
            assert_eq!(resume_stats.deleted, 0);
            index.commit(&cx).await.expect("commit resumed rows");

            let stable_after = index
                .document_witness("stable")
                .expect("probe stable row after resume")
                .expect("stable row after resume");
            let changed_after = index
                .document_witness("changed")
                .expect("probe changed row after resume")
                .expect("changed row after resume");
            assert_eq!(
                stable_after, stable_before,
                "equal content must preserve both docid and IDMAP hash"
            );
            assert_ne!(
                changed_after.global_docid, changed_before.global_docid,
                "hash mismatch must allocate a fresh Q1 docid"
            );
            assert_ne!(changed_after.content_hash, changed_before.content_hash);
            assert!(
                index
                    .search_doc_ids(&cx, "old", 10)
                    .expect("query tombstoned content")
                    .is_empty()
            );
            assert_eq!(
                index
                    .search_doc_ids(&cx, "replacement", 10)
                    .expect("query replacement content")
                    .iter()
                    .map(|hit| hit.document_id.clone())
                    .collect::<Vec<_>>(),
                vec!["changed"]
            );
        });
    }

    #[test]
    fn quill_resumable_bulk_reopens_each_cadence_with_result_equivalence() {
        run_test_with_cx(|cx| async move {
            let documents = (0..7)
                .map(|ordinal| {
                    LexicalMutation::upsert(
                        format!("doc-{ordinal}"),
                        1,
                        IngestionClass::FullSemanticLexical,
                        format!("common crash resumable document {ordinal}"),
                        "bulk_fixture",
                    )
                })
                .collect::<Vec<_>>();
            let config = || QuillConfig {
                max_ingest_shards: 1,
                deterministic_ingest: true,
                scribe_shard_budget_bytes: 1,
                bulk_load_mode: true,
                bulk_publish_segment_cadence: 2,
                tier_fanout: 8,
                ..QuillConfig::default()
            };

            for published_prefix in [2_usize, 4, 6] {
                let root = tempfile::tempdir().expect("bulk cadence root");
                let resumed_path = root.path().join("resumed");
                let control_path = root.path().join("control");
                let partial = QuillIndex::create(&cx, &resumed_path, config())
                    .await
                    .expect("create partial bulk index");
                let mut partial_pipeline = LexicalPipeline::new(QuillLexicalBackend::new(&partial));
                partial_pipeline
                    .apply_initial(&documents[..published_prefix])
                    .expect("plan partial prefix");
                partial_pipeline
                    .backend_mut()
                    .flush(&cx)
                    .await
                    .expect("flush partial prefix");
                assert_eq!(
                    partial
                        .doc_count()
                        .expect("partial bulk count is authoritative"),
                    u64::try_from(published_prefix).expect("prefix fits u64"),
                    "prefix={published_prefix}: cadence publication must be durable"
                );
                let prefix_witnesses = documents[..published_prefix]
                    .iter()
                    .map(|document| {
                        partial
                            .document_witness(&document.doc_id)
                            .expect("probe prefix")
                            .expect("published prefix row")
                    })
                    .collect::<Vec<_>>();
                drop(partial_pipeline);
                drop(partial);

                let resumed = QuillIndex::open(&cx, &resumed_path, config())
                    .await
                    .expect("reopen partial bulk index");
                let mut resumed_pipeline = LexicalPipeline::new(QuillLexicalBackend::new(&resumed));
                resumed_pipeline
                    .apply_initial(&documents)
                    .expect("plan resumed corpus");
                let stats = resumed_pipeline
                    .backend_mut()
                    .flush_resumable(&cx)
                    .await
                    .expect("resume corpus through IDHASH");
                assert_eq!(
                    stats.unchanged,
                    u64::try_from(published_prefix).expect("prefix fits u64")
                );
                assert_eq!(
                    stats.absent,
                    u64::try_from(documents.len() - published_prefix).expect("suffix fits u64")
                );
                assert_eq!(stats.changed, 0);
                drop(resumed_pipeline);
                resumed
                    .finish_bulk_load(&cx)
                    .await
                    .expect("finish resumed bulk index");
                for (document, expected) in
                    documents[..published_prefix].iter().zip(prefix_witnesses)
                {
                    assert_eq!(
                        resumed
                            .document_witness(&document.doc_id)
                            .expect("probe resumed prefix")
                            .expect("resumed prefix row"),
                        expected,
                        "prefix={published_prefix}: unchanged row must retain its docid"
                    );
                }

                let control = QuillIndex::create(&cx, &control_path, config())
                    .await
                    .expect("create uninterrupted control");
                let mut control_pipeline = LexicalPipeline::new(QuillLexicalBackend::new(&control));
                control_pipeline
                    .apply_initial(&documents)
                    .expect("plan control corpus");
                control_pipeline
                    .backend_mut()
                    .flush(&cx)
                    .await
                    .expect("flush control corpus");
                drop(control_pipeline);
                control
                    .finish_bulk_load(&cx)
                    .await
                    .expect("finish control corpus");

                let result_artifact = |index: &QuillIndex| {
                    index
                        .search_doc_ids(&cx, "common", documents.len())
                        .expect("query result artifact")
                        .iter()
                        .map(|hit| (hit.document_id.clone(), hit.score.to_bits()))
                        .collect::<Vec<_>>()
                };
                assert_eq!(
                    result_artifact(&resumed),
                    result_artifact(&control),
                    "prefix={published_prefix}: resumed and uninterrupted results must match"
                );
            }
        });
    }

    #[test]
    #[ignore = "release-perf contract gate; run explicitly on an isolated RCH worker"]
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        clippy::cast_sign_loss
    )]
    fn quill_backend_meets_fsfs_throughput_contract() {
        // The ranked visibility probe fans out through Rayon. A thread-local
        // subscriber override does not reach those workers, so install the
        // no-op subscriber before `run_test_with_cx` can initialize tracing.
        // Otherwise per-segment INFO output becomes part of the timed workload.
        tracing::subscriber::set_global_default(tracing::subscriber::NoSubscriber::default())
            .expect("install quiet subscriber for isolated performance contract");
        tracing::subscriber::with_default(tracing::subscriber::NoSubscriber::default(), || {
            run_test_with_cx(|cx| async move {
                const INITIAL_DOCS: usize = 20_000;
                const INITIAL_BATCH: usize = 256;
                const UPDATE_DOCS: usize = 5_000;
                const UPDATE_BATCH: usize = 50;

                let initial_mutations = (0..INITIAL_DOCS)
                    .map(|ordinal| {
                        LexicalMutation::upsert(
                            format!("bulk-{ordinal:05}"),
                            1,
                            IngestionClass::FullSemanticLexical,
                            format!("bulk contract document {ordinal:05} sharedterm"),
                            "contract_initial",
                        )
                    })
                    .collect::<Vec<_>>();
                let contract_root = tempfile::tempdir().expect("create contract index root");
                let bulk_index = QuillIndex::create(
                    &cx,
                    contract_root.path().join("bulk"),
                    QuillConfig {
                        bulk_load_mode: true,
                        ..QuillConfig::default()
                    },
                )
                .await
                .expect("create bulk contract index");
                let mut bulk_pipeline = LexicalPipeline::new(QuillLexicalBackend::new(&bulk_index));
                let initial_start = Instant::now();
                for batch in initial_mutations.chunks(INITIAL_BATCH) {
                    bulk_pipeline
                        .apply_initial(batch)
                        .expect("plan initial contract batch");
                    bulk_pipeline
                        .backend_mut()
                        .flush(&cx)
                        .await
                        .expect("flush initial contract batch");
                }
                bulk_index
                    .finish_bulk_load(&cx)
                    .await
                    .expect("finish bulk contract index");
                let initial_elapsed = initial_start.elapsed();
                assert_eq!(
                    bulk_index
                        .segment_stats()
                        .expect("read completed bulk Quill segment stats")
                        .live_docs,
                    INITIAL_DOCS
                );

                let watch_index = QuillIndex::create(
                    &cx,
                    contract_root.path().join("watch"),
                    QuillConfig {
                        max_ingest_shards: 1,
                        deterministic_ingest: true,
                        ..QuillConfig::default()
                    },
                )
                .await
                .expect("create watch contract index");
                let mut watch_pipeline =
                    LexicalPipeline::new(QuillLexicalBackend::new(&watch_index));
                let seed = (0..UPDATE_DOCS)
                    .map(|ordinal| {
                        LexicalMutation::upsert(
                            format!("watch-{ordinal:05}"),
                            1,
                            IngestionClass::FullSemanticLexical,
                            format!("watch seed document {ordinal:05}"),
                            "contract_seed",
                        )
                    })
                    .collect::<Vec<_>>();
                watch_pipeline
                    .apply_initial(&seed)
                    .expect("plan watch seed");
                watch_pipeline
                    .backend_mut()
                    .flush(&cx)
                    .await
                    .expect("flush watch seed");
                watch_index.commit(&cx).await.expect("commit watch seed");

                let updates = (0..UPDATE_DOCS)
                    .map(|ordinal| {
                        LexicalMutation::upsert(
                            format!("watch-{ordinal:05}"),
                            2,
                            IngestionClass::FullSemanticLexical,
                            format!("watch updated document {ordinal:05} searchabletoken"),
                            "contract_update",
                        )
                    })
                    .collect::<Vec<_>>();
                let mut batch_latencies = Vec::with_capacity(UPDATE_DOCS / UPDATE_BATCH);
                let update_start = Instant::now();
                for batch in updates.chunks(UPDATE_BATCH) {
                    let batch_start = Instant::now();
                    watch_pipeline
                        .apply_incremental(batch)
                        .expect("plan watch contract batch");
                    watch_pipeline
                        .backend_mut()
                        .flush(&cx)
                        .await
                        .expect("flush watch contract batch");
                    watch_index
                        .commit(&cx)
                        .await
                        .expect("commit watch contract batch");
                    assert!(
                        !watch_index
                            .search_doc_ids(&cx, "searchabletoken", 1)
                            .expect("probe update visibility")
                            .is_empty()
                    );
                    batch_latencies.push(batch_start.elapsed());
                }
                let update_elapsed = update_start.elapsed();

                batch_latencies.sort_unstable();
                let p95_index = batch_latencies
                    .len()
                    .saturating_mul(95)
                    .div_ceil(100)
                    .saturating_sub(1);
                let p95_latency = batch_latencies
                    .get(p95_index)
                    .copied()
                    .expect("contract run records update batches");
                // Every document in a watch batch becomes searchable only after the
                // batch publication barrier, so the full batch latency is the honest
                // update-to-searchable latency for each member of that batch.
                let p95_update_to_searchable_ms = p95_latency.as_secs_f64() * 1_000.0;
                let initial_rate = INITIAL_DOCS as f64 / initial_elapsed.as_secs_f64();
                let update_rate = UPDATE_DOCS as f64 / update_elapsed.as_secs_f64();
                let observed_initial = initial_rate.floor().clamp(0.0, f64::from(u32::MAX)) as u32;
                let observed_updates = update_rate.floor().clamp(0.0, f64::from(u32::MAX)) as u32;
                let observed_p95 = p95_update_to_searchable_ms
                    .ceil()
                    .clamp(0.0, f64::from(u32::MAX)) as u32;
                eprintln!(
                    "Quill fsfs contract: initial={observed_initial} docs/s updates={observed_updates} updates/s update-to-searchable-p95={p95_update_to_searchable_ms:.3} ms"
                );
                assert!(
                    LexicalPerformanceTargets::default().meets_contract(
                        observed_initial,
                        observed_updates,
                        observed_p95,
                    ),
                    "Quill adapter missed the 20k/5k/25ms fsfs contract"
                );
            });
        });
    }

    #[test]
    fn empty_text_upsert_is_planned_as_delete() {
        let pipeline = LexicalPipeline::new(InMemoryLexicalBackend::default());
        let mutation = LexicalMutation::upsert(
            "doc-empty",
            7,
            IngestionClass::FullSemanticLexical,
            "   \n\t",
            "empty payload",
        );
        let action = pipeline.plan_action(&mutation).expect("plan action");
        assert!(matches!(action, LexicalAction::Delete { .. }));
    }

    // ── Tokenizer edge cases ─────────────────────────────────────────

    #[test]
    fn tokenize_empty_string_returns_no_tokens() {
        assert!(tokenize_lexical("").is_empty());
    }

    #[test]
    fn tokenize_only_delimiters_returns_no_tokens() {
        assert!(tokenize_lexical("   !@# $%^ &*() ").is_empty());
    }

    #[test]
    fn tokenize_tracks_line_numbers() {
        let tokens = tokenize_lexical("first\nsecond\nthird");
        assert_eq!(tokens[0].line, 1);
        assert_eq!(tokens[0].text, "first");
        assert_eq!(tokens[1].line, 2);
        assert_eq!(tokens[1].text, "second");
        assert_eq!(tokens[2].line, 3);
        assert_eq!(tokens[2].text, "third");
    }

    #[test]
    fn tokenize_lowercases_output() {
        let tokens = tokenize_lexical("FooBar BAZZZ");
        assert_eq!(tokens[0].text, "foobar");
        assert_eq!(tokens[1].text, "bazzz");
    }

    #[test]
    fn tokenize_preserves_path_separators_and_colons() {
        let tokens = tokenize_lexical("http://example.com:8080/path");
        assert_eq!(tokens.len(), 1);
        assert_eq!(tokens[0].text, "http://example.com:8080/path");
    }

    #[test]
    fn count_lexical_tokens_matches_tokenize_lexical() {
        let inputs = [
            "",
            "hello world",
            "src/main.rs -> fn run_fast(x: i32) { return x; }",
            "   !@# $%^ &*() ",
            "multiline\ntext\n\nwith\tgaps",
        ];
        for input in inputs {
            let count = super::count_lexical_tokens(input);
            let tokens = tokenize_lexical(input);
            assert_eq!(count, tokens.len(), "Mismatch for input: {input:?}");
        }
    }

    /// The ASCII byte fast path must match the Unicode `chars()` reference for
    /// every input — including non-ASCII (which must take the fallback).
    #[test]
    fn count_lexical_tokens_ascii_fastpath_matches_chars() {
        // Reference: the pure chars() state machine (no fast path).
        fn reference(text: &str) -> usize {
            let mut count = 0;
            let mut in_token = false;
            for ch in text.chars() {
                if super::is_token_char(ch) {
                    in_token = true;
                } else if in_token {
                    in_token = false;
                    count += 1;
                }
            }
            count + usize::from(in_token)
        }
        let inputs = [
            "",
            "a",
            "hello world",
            "src/main.rs -> fn run_fast(x: i32) { return x; }",
            "   !@# $%^ &*() ",
            "trailing token",
            "leading.token/sep:colon-dash_underscore",
            "café résumé naïve",       // non-ASCII letters → fallback
            "日本語 トークン test123", // mixed CJK + ASCII → fallback
            "emoji 🚀 then word",
        ];
        for input in inputs {
            assert_eq!(
                super::count_lexical_tokens(input),
                reference(input),
                "fast path diverged from chars() reference for {input:?}"
            );
        }
    }

    // ── Chunker edge cases ──────────────────────────────────────────

    #[test]
    fn chunk_empty_text_returns_no_chunks() {
        let policy = LexicalChunkPolicy::default();
        assert!(policy.chunk_text("").is_empty());
    }

    #[test]
    fn chunk_text_shorter_than_max_returns_single_chunk() {
        let policy = LexicalChunkPolicy {
            max_chars: 100,
            overlap_chars: 10,
        };
        let chunks = policy.chunk_text("hello world");
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].text, "hello world");
        assert_eq!(chunks[0].ordinal, 0);
    }

    #[test]
    fn chunk_single_character() {
        let policy = LexicalChunkPolicy {
            max_chars: 10,
            overlap_chars: 3,
        };
        let chunks = policy.chunk_text("x");
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].text, "x");
    }

    #[test]
    fn chunk_multibyte_utf8_does_not_split_codepoints() {
        let policy = LexicalChunkPolicy {
            max_chars: 5,
            overlap_chars: 1,
        };
        // Each emoji is 4 bytes
        let text = "\u{1F600}\u{1F601}\u{1F602}\u{1F603}";
        let chunks = policy.chunk_text(text);
        // Should produce chunks without panicking on char boundaries
        assert!(!chunks.is_empty());
        for chunk in &chunks {
            // Verify each chunk is valid UTF-8 (implicit from String type)
            assert!(!chunk.text.is_empty());
        }
    }

    #[test]
    fn chunk_ordinals_are_sequential() {
        let policy = LexicalChunkPolicy {
            max_chars: 5,
            overlap_chars: 1,
        };
        let chunks = policy.chunk_text("abcdefghijklmnopqrstuvwxyz");
        for (i, chunk) in chunks.iter().enumerate() {
            assert_eq!(chunk.ordinal, u32::try_from(i).unwrap());
        }
    }

    // ── plan_action edge cases ──────────────────────────────────────

    #[test]
    fn plan_action_rejects_empty_doc_id() {
        let pipeline = LexicalPipeline::new(InMemoryLexicalBackend::default());
        let mutation = LexicalMutation::upsert(
            "  ",
            1,
            IngestionClass::FullSemanticLexical,
            "some text",
            "test",
        );
        let error = pipeline.plan_action(&mutation).unwrap_err();
        assert!(
            matches!(error, frankensearch_core::SearchError::InvalidConfig { ref field, .. } if field == "lexical.doc_id"),
            "expected InvalidConfig for doc_id, got {error:?}"
        );
    }

    #[test]
    fn plan_action_delete_mutation_produces_delete_action() {
        let pipeline = LexicalPipeline::new(InMemoryLexicalBackend::default());
        let mutation =
            LexicalMutation::delete("doc-x", 5, IngestionClass::FullSemanticLexical, "removed");
        let action = pipeline.plan_action(&mutation).expect("plan");
        assert!(
            matches!(action, LexicalAction::Delete { ref doc_id, revision: 5, .. } if doc_id == "doc-x")
        );
    }

    #[test]
    fn plan_action_none_text_treated_as_empty() {
        let pipeline = LexicalPipeline::new(InMemoryLexicalBackend::default());
        let mutation = LexicalMutation {
            doc_id: "doc-none".into(),
            revision: 1,
            ingestion_class: IngestionClass::FullSemanticLexical,
            change: super::LexicalMutationKind::Upsert,
            text: None,
            title: None,
            metadata: std::collections::HashMap::new(),
            reason: "test".to_owned(),
        };
        let action = pipeline.plan_action(&mutation).expect("plan");
        assert!(
            matches!(action, LexicalAction::Delete { ref reason, .. } if reason == "empty_text")
        );
    }

    // ── Batch stats tracking ────────────────────────────────────────

    #[test]
    fn batch_stats_track_mixed_mutations() {
        let mut pipeline = LexicalPipeline::new(InMemoryLexicalBackend::default());
        let mutations = [
            LexicalMutation::upsert(
                "doc-a",
                1,
                IngestionClass::FullSemanticLexical,
                "hello world",
                "add",
            ),
            LexicalMutation::upsert(
                "doc-b",
                1,
                IngestionClass::FullSemanticLexical,
                "foo bar",
                "add",
            ),
            LexicalMutation::delete("doc-a", 2, IngestionClass::FullSemanticLexical, "remove"),
            LexicalMutation::upsert("doc-c", 1, IngestionClass::Skip, "ignored", "skip class"),
        ];
        let stats = pipeline.apply_initial(&mutations).expect("apply");
        assert_eq!(stats.planned, 4);
        assert_eq!(stats.upserted, 2);
        assert_eq!(stats.deleted, 2); // explicit delete + skip-class reclassification
        assert!(stats.emitted_chunks > 0);
        assert!(stats.emitted_tokens > 0);
    }

    // ── meets_contract failure cases ────────────────────────────────

    #[test]
    fn meets_contract_fails_when_below_throughput() {
        let targets = LexicalPerformanceTargets::default();
        assert!(!targets.meets_contract(100, 100, 5)); // initial too low
        assert!(!targets.meets_contract(100_000, 100, 5)); // incremental too low
        assert!(!targets.meets_contract(100_000, 100_000, 1000)); // latency too high
    }

    // ── InMemoryLexicalBackend ──────────────────────────────────────

    #[test]
    fn in_memory_backend_len_and_is_empty() {
        let mut pipeline = LexicalPipeline::new(InMemoryLexicalBackend::default());
        assert!(pipeline.backend().is_empty());
        assert_eq!(pipeline.backend().len(), 0);

        let mutations = [LexicalMutation::upsert(
            "doc-a",
            1,
            IngestionClass::FullSemanticLexical,
            "text",
            "add",
        )];
        pipeline.apply_initial(&mutations).expect("apply");
        assert!(!pipeline.backend().is_empty());
        assert_eq!(pipeline.backend().len(), 1);
    }

    // ── Builder pattern ─────────────────────────────────────────────

    #[test]
    fn pipeline_builder_applies_custom_policy_and_targets() {
        let policy = LexicalChunkPolicy {
            max_chars: 256,
            overlap_chars: 32,
        };
        let targets = LexicalPerformanceTargets {
            initial_docs_per_second: 50_000,
            incremental_updates_per_second: 10_000,
            incremental_p95_latency_ms: 10,
        };
        let pipeline = LexicalPipeline::new(InMemoryLexicalBackend::default())
            .with_chunk_policy(policy)
            .with_performance_targets(targets);
        assert_eq!(pipeline.chunk_policy().max_chars, 256);
        assert_eq!(
            pipeline.performance_targets().initial_docs_per_second,
            50_000
        );
    }

    // ── Original tests continue ─────────────────────────────────────

    #[test]
    fn performance_targets_have_expected_defaults() {
        let targets = LexicalPerformanceTargets::default();
        assert_eq!(
            targets.initial_docs_per_second,
            TARGET_INITIAL_DOCS_PER_SECOND
        );
        assert_eq!(
            targets.incremental_updates_per_second,
            TARGET_INCREMENTAL_UPDATES_PER_SECOND
        );
        assert_eq!(
            targets.incremental_p95_latency_ms,
            TARGET_INCREMENTAL_P95_LATENCY_MS
        );
        assert!(targets.meets_contract(
            TARGET_INITIAL_DOCS_PER_SECOND + 1_000,
            TARGET_INCREMENTAL_UPDATES_PER_SECOND + 500,
            TARGET_INCREMENTAL_P95_LATENCY_MS.saturating_sub(5),
        ));
    }

    #[test]
    fn quill_lexical_backend_binds_scaleout_witnesses_across_parallel_serial_barriers_and_errors() {
        use asupersync::Cx;
        use frankensearch_quill::{ParallelIngestTerminal, QuillScaleoutRoute};

        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let index = QuillIndex::in_memory(frankensearch_quill::QuillConfig {
                max_ingest_shards: 4,
                max_visibility_lag_ms: 60_000,
                scribe_shard_budget_bytes: 512 * 1024 * 1024,
                ..frankensearch_quill::QuillConfig::default()
            })
            .expect("in-memory QuillIndex for scaleout witness test");
            let mut pipeline = LexicalPipeline::new(QuillLexicalBackend::new(&index));

            // 1. Parallel SharedNothing batch (256 docs with substantial token payload).
            let heavy_text = "alpha beta gamma delta epsilon zeta eta theta ".repeat(256);
            let parallel_mutations = (0..256)
                .map(|ordinal| {
                    LexicalMutation::upsert(
                        format!("scaleout-doc-{ordinal:04}"),
                        1,
                        IngestionClass::FullSemanticLexical,
                        heavy_text.clone(),
                        "initial_index",
                    )
                })
                .collect::<Vec<_>>();
            pipeline
                .apply_initial(&parallel_mutations)
                .expect("plan parallel batch");
            pipeline
                .backend_mut()
                .flush(&cx)
                .await
                .expect("flush parallel batch");

            let run_seq_1 = pipeline
                .backend()
                .latest_scaleout_run_seq()
                .expect("parallel batch must record a run_seq");
            let witness_1 = pipeline
                .backend_mut()
                .take_scaleout_witness(run_seq_1)
                .expect("consume witness_1 by run_seq");
            assert!(
                pipeline
                    .backend_mut()
                    .take_scaleout_witness(run_seq_1)
                    .is_none(),
                "take_scaleout_witness must be consume-once"
            );
            assert_eq!(witness_1.run_seq, run_seq_1);
            assert!(
                witness_1.pool_threads >= 2,
                "expected multi-thread Rayon pool, got {witness_1:?}"
            );
            assert!(
                witness_1.started_shards >= 2,
                "expected multi-shard fan-out, got {witness_1:?}"
            );
            assert_eq!(witness_1.completed_shards, witness_1.started_shards);
            assert!(
                witness_1.peak_shards_in_flight >= 2,
                "expected real multi-shard overlap, got {witness_1:?}"
            );
            assert!(
                witness_1.distinct_worker_slots >= 2,
                "expected multiple Rayon workers, got {witness_1:?}"
            );
            assert!(!witness_1.shared_nothing_declined);
            assert_eq!(witness_1.route, Some(QuillScaleoutRoute::SharedNothing));
            assert_eq!(
                witness_1.accumulation_terminal,
                ParallelIngestTerminal::FanoutCompleted
            );
            assert_eq!(witness_1.parallel_fanout(), Some(witness_1));

            // 2. Multi-batch flush across a Delete barrier + serial route (< 128 docs).
            let barrier_mutations = vec![
                LexicalMutation::upsert(
                    "serial-before-delete",
                    2,
                    IngestionClass::FullSemanticLexical,
                    "short serial text before delete barrier",
                    "incremental_upsert",
                ),
                LexicalMutation::delete(
                    "scaleout-doc-0000",
                    2,
                    IngestionClass::Skip,
                    "explicit_delete",
                ),
                LexicalMutation::upsert(
                    "serial-after-delete",
                    2,
                    IngestionClass::FullSemanticLexical,
                    "short serial text after delete barrier",
                    "incremental_upsert",
                ),
            ];
            pipeline
                .apply_incremental(&barrier_mutations)
                .expect("plan barrier mutations");
            let resume_stats = pipeline
                .backend_mut()
                .flush_resumable(&cx)
                .await
                .expect("flush barrier mutations");
            assert_eq!(resume_stats.absent, 2);
            assert_eq!(resume_stats.deleted, 1);

            let barrier_witnesses = pipeline.backend_mut().take_scaleout_witnesses();
            assert_eq!(
                barrier_witnesses.len(),
                2,
                "delete barrier must preserve both upsert batch witnesses in order"
            );
            assert!(
                pipeline.backend_mut().take_scaleout_witnesses().is_empty(),
                "take_scaleout_witnesses must be consume-once"
            );
            assert!(barrier_witnesses[0].run_seq > witness_1.run_seq);
            assert!(barrier_witnesses[1].run_seq > barrier_witnesses[0].run_seq);
            for witness in &barrier_witnesses {
                assert!(witness.shared_nothing_declined);
                assert_eq!(witness.started_shards, 0);
                assert_eq!(witness.completed_shards, 0);
                assert_eq!(witness.peak_shards_in_flight, 0);
                assert_eq!(witness.route, Some(QuillScaleoutRoute::Serial));
                assert_eq!(
                    witness.accumulation_terminal,
                    ParallelIngestTerminal::SerialCompleted
                );
                assert!(witness.parallel_fanout().is_none());
            }

            // 3. Replacing an uncommitted revision is a successful upsert,
            // including publication of the pending revision before replacement.
            let replacement = [LexicalMutation::upsert(
                "serial-after-delete",
                3,
                IngestionClass::FullSemanticLexical,
                "replacementtoken",
                "replace_uncommitted_revision",
            )];
            pipeline
                .apply_incremental(&replacement)
                .expect("plan replacement of uncommitted revision");
            pipeline
                .backend_mut()
                .flush(&cx)
                .await
                .expect("replace uncommitted revision");
            let replacement_witnesses = pipeline.backend_mut().take_scaleout_witnesses();
            assert_eq!(replacement_witnesses.len(), 1);
            assert!(replacement_witnesses[0].run_seq > barrier_witnesses[1].run_seq);
            assert_eq!(
                replacement_witnesses[0].accumulation_terminal,
                ParallelIngestTerminal::SerialCompleted
            );
            assert_eq!(
                index
                    .search_doc_ids(&cx, "replacementtoken", 10)
                    .expect("query replacement")
                    .iter()
                    .map(|hit| hit.document_id.as_str())
                    .collect::<Vec<_>>(),
                vec!["serial-after-delete"]
            );
            assert!(
                index
                    .search_doc_ids(&cx, r#""short serial text after delete barrier""#, 10)
                    .expect("query replaced content")
                    .is_empty()
            );
            assert!(!index.has_uncommitted_changes());

            // 4. A genuinely invalid ID reaches the accumulation driver's
            // rejection through the public backend boundary. The planner
            // rejects this shape itself, so queue it directly as in the
            // rejected-suffix regression above.
            pipeline
                .backend_mut()
                .apply(LexicalAction::Upsert {
                    doc_id: String::new(),
                    revision: 4,
                    title: None,
                    metadata: std::collections::HashMap::new(),
                    chunks: LexicalChunkPolicy::default().chunk_text("invalid"),
                })
                .expect("queue malformed backend action");
            let flush_err = pipeline.backend_mut().flush(&cx).await;
            assert!(
                flush_err.is_err(),
                "an empty doc_id must fail Quill admission"
            );
            assert!(
                flush_err
                    .unwrap_err()
                    .to_string()
                    .contains("document id must be nonempty")
            );
            let aborted_witnesses = pipeline.backend_mut().take_scaleout_witnesses();
            assert_eq!(aborted_witnesses.len(), 1);
            assert!(aborted_witnesses[0].run_seq > barrier_witnesses[1].run_seq);
            assert!(aborted_witnesses[0].run_seq > replacement_witnesses[0].run_seq);
            assert_eq!(
                aborted_witnesses[0].accumulation_terminal,
                ParallelIngestTerminal::Aborted
            );
            assert!(aborted_witnesses[0].route.is_none());
            assert!(aborted_witnesses[0].parallel_fanout().is_none());

            // 5. Pre-driver cancellation produces no witness.
            let cancelled_cx = Cx::for_testing();
            cancelled_cx.set_cancel_requested(true);
            let pre_cancel_err = pipeline.backend_mut().flush(&cancelled_cx).await;
            assert!(matches!(pre_cancel_err, Err(SearchError::Cancelled { .. })));
            assert!(pipeline.backend_mut().take_scaleout_witnesses().is_empty());
        });
    }
}
