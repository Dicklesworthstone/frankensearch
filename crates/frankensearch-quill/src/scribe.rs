//! Scribe ingest pipeline.
//!
//! Tokenization, per-shard arenas, columnar accumulation, and segment flush
//! land behind this module in the Quill E1 milestones.
//!
//! Milestones `bd-quill-e1-scribe-bejd.3` and `.4` provide the per-shard
//! foundations the rest of Scribe builds on:
//!
//! - [`ByteArena`]: chunked bump storage with reset-and-reuse (chunk capacity
//!   is retained across flush cycles so steady-state ingest does not touch the
//!   global allocator).
//! - [`TermInterner`]: composite-key interner mapping
//!   `(field_ord, term bytes)` to dense local `u32` ids. Keys are stored once,
//!   as the exact on-disk TERMDICT composite key (big-endian `field_ord`
//!   prefix + term bytes, FSLX §5.1), so [`TermInterner::sorted_ids`] yields
//!   ids in precisely the order the dictionary serializer needs.
//! - Budget accounting ([`TermInterner::bytes_used`]) that feeds the shard
//!   flush trigger (`QuillConfig::scribe_shard_budget_bytes`).
//! - [`FrankensearchTokenizer`]: the allocation-reusing portable-SIMD path for
//!   the shipping `SimpleTokenizer + LowerCaser` semantics.
//! - [`CassAnalyzer`]: the native CASS hyphen/CJK analyzer family plus the
//!   matching edge-prefix and bounded-preview helpers.
//! - [`ColumnarAccumulator`]: schema-driven, per-field `SoA` token columns plus
//!   raw document lengths and their Tantivy-compatible fieldnorm bytes.
//!
//! Invariants:
//! - No per-token heap allocation on the intern hot path: an existing term
//!   costs one hash + one arena byte-compare; a new term costs one bump copy.
//! - Term ids are assigned in first-insertion order and are deterministic for
//!   a given ingest order (hasher choice never influences ids or output —
//!   collision buckets only affect probe cost).
//! - `CompactString`/owned allocation happens only at dictionary-build time,
//!   never per token.
//! - Document ordinals in the accumulator are shard-lease-relative and
//!   strictly ascending. Segment build is responsible for the one-time global
//!   docid rebase.
//! - Every indexed string field has parallel term-id and doc-ordinal columns;
//!   only fields whose descriptor enables positions allocate a position
//!   column.

use std::collections::HashMap;
use std::convert::Infallible;
use std::hash::{BuildHasher, BuildHasherDefault, Hasher};
use std::ops::Range;

use frankensearch_core::DocId;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use thiserror::Error;
use wide::u8x32;

use crate::contract::fieldnorm_to_id;
use crate::delta::DeltaSnapshot;
use crate::error::QuillError;
use crate::grimoire::{
    ByteSpan, EncodedTermDictionary, MAX_TERM_BYTES, TermDictionaryError, TermInput, TermMetadata,
    TermSectionLengths,
};
use crate::quiver::{
    BlockMaxError, BorrowedStoredMetaSection, DocLenCodecError, DocLenFieldInput,
    EncodedDocLenSection, EncodedIdHashSection, EncodedIdMapSection, EncodedNumericSection,
    EncodedPositionList, EncodedPostingList, EncodedStatsSection, EncodedStoredMetaSection,
    FieldStats, IdHashCodecError, IdMapCodecError, IdMapEntryInput, NumericCodecError,
    NumericEntry, NumericFieldInput, NumericValue, PositionCodecError, PositionListLimits, Posting,
    StatsCodecError, StoredMetaCodecError, StoredMetaFieldInput,
};
use crate::schema::{Analyzer as AnalyzerKind, FieldKind, SchemaDescriptor};
#[cfg(feature = "bench-internals")]
use crate::segment::SectionInput;
use crate::segment::{
    EncodedSegment, PlannedSection, SectionKind, SegmentAssembler, SegmentHeaderInput,
};

/// Default arena chunk size. 1 MiB amortizes chunk-vector growth while
/// keeping per-shard reset cheap; term corpora that exceed it simply add
/// chunks (each retained across [`ByteArena::reset`]).
pub const DEFAULT_ARENA_CHUNK_BYTES: usize = 1 << 20;

/// Composite dictionary key prefix width: big-endian `field_ord: u16`
/// (FSLX §5.1). Big-endian so raw byte comparison equals `(field, term)`
/// lexicographic order.
pub const FIELD_PREFIX_BYTES: usize = 2;

/// Number of document ordinals in one Keeper lease (Q1 §§3, 5).
///
/// Accumulator ordinals are offsets within one lease, so the valid domain is
/// `0..DOC_ORDS_PER_LEASE`. Crossing the boundary forces a segment cut before
/// a later stage rebases the offsets to global document IDs.
pub const DOC_ORDS_PER_LEASE: u32 = 1 << 16;

#[cfg(test)]
std::thread_local! {
    static SORTED_IDS_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
fn reset_sorted_ids_calls() {
    SORTED_IDS_CALLS.with(|calls| calls.set(0));
}

#[cfg(test)]
fn sorted_ids_calls() -> usize {
    SORTED_IDS_CALLS.with(std::cell::Cell::get)
}

/// One token emitted by a Quill analyzer.
///
/// Offsets are half-open byte offsets into the original input. Positions are
/// `u32` end to end, matching the on-disk postings contract and making
/// truncation impossible at the analyzer/accumulator boundary.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AnalyzedToken {
    /// Normalized token text.
    pub text: String,
    /// Logical token position, starting at zero.
    pub position: u32,
    /// Source byte offset of the first token byte.
    pub offset_from: usize,
    /// Source byte offset immediately after the token.
    pub offset_to: usize,
    /// Position span. The default analyzer always emits one.
    pub position_length: usize,
}

/// Borrowed normalized token emitted directly into an ingest consumer.
///
/// The default tokenizer uses the original input slice when an ASCII token is
/// already lowercase, and its retained scratch only when normalization changes
/// bytes. The view is valid only for the duration of the sink call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AnalyzedTokenRef<'a> {
    /// Normalized token text.
    pub text: &'a str,
    /// Logical token position, starting at zero.
    pub position: u32,
    /// Source byte offset of the first token byte.
    pub offset_from: usize,
    /// Source byte offset immediately after the token.
    pub offset_to: usize,
    /// Position span. The default analyzer always emits one.
    pub position_length: usize,
}

impl<'a> From<&'a AnalyzedToken> for AnalyzedTokenRef<'a> {
    fn from(token: &'a AnalyzedToken) -> Self {
        Self {
            text: token.text.as_str(),
            position: token.position,
            offset_from: token.offset_from,
            offset_to: token.offset_to,
            position_length: token.position_length,
        }
    }
}

/// Allocation-free callback surface shared by scalar and future SIMD/CASS
/// analyzer families.
///
/// The token reference is valid only for the duration of the callback. An
/// implementation may reuse one scratch token for the complete stream. The
/// trait is sealed because Quill relies on every implementation preserving
/// the `u32` token-count and stable-support invariants while appending without
/// a staging allocation.
pub trait TokenAnalyzer: sealed::Sealed {
    /// Whether this family implements the requested schema pipeline.
    ///
    /// This answer must remain stable for the lifetime of the implementation.
    /// A family may support several kinds so one accumulator can serve mixed
    /// schemas such as [`crate::schema::CASS_SEMANTIC_SCHEMA`].
    fn supports(&self, analyzer: AnalyzerKind) -> bool;

    /// Analyze `text` in source order and call `sink` once per emitted token.
    ///
    /// Callers invoke this only for kinds accepted by [`Self::supports`].
    fn analyze(&mut self, analyzer: AnalyzerKind, text: &str, sink: &mut dyn FnMut(&AnalyzedToken));

    /// Analyze directly into a consumer that does not require owned token text.
    ///
    /// The default bridge preserves custom analyzer behavior. Analyzer
    /// families with a borrowed fast path override this method so unchanged
    /// input bytes can flow straight into the term interner.
    fn analyze_borrowed(
        &mut self,
        analyzer: AnalyzerKind,
        text: &str,
        sink: &mut dyn for<'token> FnMut(AnalyzedTokenRef<'token>),
    ) {
        self.analyze(analyzer, text, &mut |token| sink(token.into()));
    }

    /// Retained analyzer scratch included in RSS/reuse diagnostics.
    fn bytes_reserved(&self) -> usize {
        0
    }

    /// Reset logical analyzer state while retaining reusable scratch.
    fn reset(&mut self) {}
}

mod sealed {
    pub trait Sealed {}
}

/// Token-admission accounting returned by [`analyze_admitted`].
///
/// Query lowering needs the oversized count to distinguish genuinely empty
/// analysis from an unmatchable required/phrase clause. Document ingest uses
/// `admitted_tokens` for fieldnorms and statistics.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AnalysisReport {
    /// Tokens emitted by the analyzer before global length admission.
    pub raw_tokens: usize,
    /// Tokens whose normalized text was at most [`MAX_TERM_BYTES`].
    pub admitted_tokens: usize,
    /// Tokens rejected solely for exceeding [`MAX_TERM_BYTES`].
    pub oversized_tokens: usize,
}

/// A requested pipeline is absent from an injected analyzer family.
#[derive(Debug, Clone, Copy, Error, PartialEq, Eq)]
#[error("analyzer family does not implement {analyzer:?}")]
pub struct UnsupportedAnalysis {
    /// Requested schema analyzer.
    pub analyzer: AnalyzerKind,
}

/// Analyze and apply Quill's global 65,530-byte term admission rule.
///
/// Filtering happens after analysis, so retained tokens keep their original
/// positions even when an oversized predecessor is dropped.
///
/// # Errors
///
/// Returns [`UnsupportedAnalysis`] when the family does not implement
/// `analyzer_kind`; the sink is not called in that case.
pub fn analyze_admitted<A: TokenAnalyzer + ?Sized>(
    analyzer: &mut A,
    analyzer_kind: AnalyzerKind,
    text: &str,
    sink: &mut dyn FnMut(&AnalyzedToken),
) -> Result<AnalysisReport, UnsupportedAnalysis> {
    if !analyzer.supports(analyzer_kind) {
        return Err(UnsupportedAnalysis {
            analyzer: analyzer_kind,
        });
    }
    let mut report = AnalysisReport::default();
    analyzer.analyze(analyzer_kind, text, &mut |token| {
        report.raw_tokens += 1;
        if token.text.len() > MAX_TERM_BYTES {
            report.oversized_tokens += 1;
            tracing::warn!(
                token_bytes = token.text.len(),
                max_token_bytes = MAX_TERM_BYTES,
                position = token.position,
                "Quill dropped an oversized analyzed token"
            );
            return;
        }
        report.admitted_tokens += 1;
        sink(token);
    });
    Ok(report)
}

/// Analyze directly into a borrowed consumer and apply the global term limit.
///
/// This is the ingest form of [`analyze_admitted`]. It preserves the same
/// report and position-gap semantics while allowing unchanged normalized text
/// to bypass analyzer-owned string construction.
fn analyze_admitted_borrowed<A: TokenAnalyzer + ?Sized>(
    analyzer: &mut A,
    analyzer_kind: AnalyzerKind,
    text: &str,
    sink: &mut dyn for<'token> FnMut(AnalyzedTokenRef<'token>),
) -> Result<AnalysisReport, UnsupportedAnalysis> {
    if !analyzer.supports(analyzer_kind) {
        return Err(UnsupportedAnalysis {
            analyzer: analyzer_kind,
        });
    }
    let mut report = AnalysisReport::default();
    analyzer.analyze_borrowed(analyzer_kind, text, &mut |token| {
        report.raw_tokens += 1;
        if token.text.len() > MAX_TERM_BYTES {
            report.oversized_tokens += 1;
            tracing::warn!(
                token_bytes = token.text.len(),
                max_token_bytes = MAX_TERM_BYTES,
                position = token.position,
                "Quill dropped an oversized analyzed token"
            );
            return;
        }
        report.admitted_tokens += 1;
        sink(token);
    });
    Ok(report)
}

/// Default implementation of the shipping frankensearch analyzer.
///
/// This fuses Tantivy's `SimpleTokenizer` and `LowerCaser`: split on
/// non-alphanumeric Unicode scalar values, ASCII-lowercase in place, and use
/// the full Unicode lowercase expansion otherwise. It deliberately does not
/// enforce [`MAX_TERM_BYTES`]; admission belongs to document/query consumers
/// so a dropped document token retains its position gap.
///
/// Token boundaries are found by a one-pass 32-byte portable SIMD classifier,
/// falling back to the scalar char-walk only at non-ASCII scalars and the short
/// tail. `wide` lowers the same safe code to the available SSE2/AVX2, NEON, or
/// wasm SIMD implementation without exposing architecture intrinsics here. The
/// emitted stream is byte-parity-identical to
/// [`analyze_default_scalar_reference`] — the retained scalar oracle — which
/// the tokenizer parity tests pin. The quill crate root remains
/// `#![forbid(unsafe_code)]`.
#[derive(Debug, Clone, Default)]
pub struct FrankensearchTokenizer {
    token: AnalyzedToken,
    /// Test-only discriminator for callers that accidentally cross the owned
    /// compatibility bridge when the borrowed token stream is sufficient.
    #[cfg(test)]
    owned_bridge_calls: usize,
}

impl sealed::Sealed for FrankensearchTokenizer {}

/// Legacy one-pass 8-byte SWAR comparison retained for exact-parity tests and
/// the same-binary tokenizer microbenchmark.
#[cfg(any(test, feature = "bench-internals"))]
#[derive(Debug, Clone, Default)]
pub struct BoundaryMaskTokenizer {
    token: AnalyzedToken,
}

#[cfg(any(test, feature = "bench-internals"))]
impl sealed::Sealed for BoundaryMaskTokenizer {}

#[inline]
fn tokenizer_next_char(text: &str, offset: usize) -> Option<(char, usize)> {
    let remaining = text.get(offset..)?;
    let first = *remaining.as_bytes().first()?;
    if first.is_ascii() {
        Some((char::from(first), offset + 1))
    } else {
        let ch = remaining.chars().next()?;
        Some((ch, offset + ch.len_utf8()))
    }
}

#[inline]
fn tokenizer_is_alphanumeric(ch: char) -> bool {
    if ch.is_ascii() {
        ch.is_ascii_alphanumeric()
    } else {
        ch.is_alphanumeric()
    }
}

#[inline]
fn next_token_position(position: u32) -> u32 {
    position
        .checked_add(1)
        .expect("analyzed token position exceeds the u32 contract")
}

/// Bytes classified per 64-bit SWAR word.
#[cfg(any(test, feature = "bench-internals"))]
const SWAR_LANES: usize = 8;
/// SWAR broadcast of the byte `0x01` into every lane.
#[cfg(any(test, feature = "bench-internals"))]
const SWAR_ONES: u64 = 0x0101_0101_0101_0101;
/// SWAR broadcast of the byte `0x80` (per-lane high bit) into every lane.
#[cfg(any(test, feature = "bench-internals"))]
const SWAR_HIGH: u64 = 0x8080_8080_8080_8080;

/// Bytes classified by the portable SIMD tokenizer in one pass.
const SIMD_TOKENIZER_LANES: usize = 32;

/// Maximum source-byte progress between cancellable analyzer checkpoints.
///
/// A tokenizer must also poll while finding a boundary: an oversized token,
/// CJK run, or delimiter-only source might never reach a token callback.
pub(crate) const ANALYSIS_CHECKPOINT_BYTES: usize = 4 * 1024;

#[inline]
pub(crate) fn analysis_checkpoint<E>(
    offset: usize,
    next: &mut usize,
    checkpoint: &impl Fn() -> Result<(), E>,
) -> Result<(), E> {
    if offset >= *next {
        checkpoint()?;
        *next = offset.saturating_add(ANALYSIS_CHECKPOINT_BYTES);
    }
    Ok(())
}

/// Return bit `lane` for ASCII alphanumeric and non-ASCII bytes in one chunk.
///
/// The caller guarantees that the complete 32-byte chunk is in bounds. A local
/// array keeps the load safe and lets `wide` select the best portable vector
/// representation for the compilation target.
#[inline]
fn simd_tokenizer_masks(bytes: &[u8], at: usize) -> (u32, u32) {
    let mut chunk = [0_u8; SIMD_TOKENIZER_LANES];
    chunk.copy_from_slice(&bytes[at..at + SIMD_TOKENIZER_LANES]);
    let lanes = u8x32::from(chunk);
    let digits = lanes.simd_ge(b'0') & lanes.simd_le(b'9');
    let uppercase = lanes.simd_ge(b'A') & lanes.simd_le(b'Z');
    let lowercase = lanes.simd_ge(b'a') & lanes.simd_le(b'z');
    let alphanumeric = (digits | uppercase | lowercase).to_bitmask();
    let non_ascii = lanes.simd_ge(0x80).to_bitmask();
    (alphanumeric, non_ascii)
}

/// Per-lane marker (`0x80` in the lane) where `lo <= byte <= hi`.
///
/// Correct for lanes whose byte is `< 0x80`, with `lo <= 128` and `hi < 128`.
/// The compare is borrow-safe *per lane*: each lane's guard (top) bit is forced
/// before the broadcast threshold is subtracted, so every lane stays in
/// `[1, 255]` (`0x80 + byte - threshold`, `byte < 0x80`, `threshold <= 128`) and
/// no borrow ever crosses a lane boundary — unlike the bare Bit-Twiddling-Hacks
/// `hasless`, whose subtraction lets a low lane's underflow corrupt the next
/// lane's marker. Lanes holding a byte `>= 0x80` produce an unspecified marker;
/// every caller pairs this with an explicit high-bit test so a non-ASCII lane
/// terminates the span before its marker is consulted.
#[inline]
#[cfg(any(test, feature = "bench-internals"))]
const fn swar_range_mark(word: u64, lo: u64, hi: u64) -> u64 {
    let guarded = word | SWAR_HIGH;
    // 0x80 in each lane whose byte is >= lo.
    let ge_lo = guarded.wrapping_sub(SWAR_ONES.wrapping_mul(lo)) & SWAR_HIGH;
    // 0x80 in each lane whose byte is > hi (i.e. >= hi + 1).
    let gt_hi = guarded.wrapping_sub(SWAR_ONES.wrapping_mul(hi + 1)) & SWAR_HIGH;
    // In range iff at-or-above lo and not above hi.
    ge_lo & !gt_hi
}

/// Per-lane marker (`0x80` in the lane) where the ASCII byte is `[0-9A-Za-z]`.
///
/// This is the SWAR equivalent of [`u8::is_ascii_alphanumeric`] and therefore of
/// [`tokenizer_is_alphanumeric`] for ASCII scalar values. See
/// [`swar_range_mark`] for the non-ASCII lane caveat.
#[inline]
#[cfg(any(test, feature = "bench-internals"))]
const fn swar_ascii_alnum_mark(word: u64) -> u64 {
    swar_range_mark(word, b'0' as u64, b'9' as u64)
        | swar_range_mark(word, b'A' as u64, b'Z' as u64)
        | swar_range_mark(word, b'a' as u64, b'z' as u64)
}

/// Load the eight bytes at `at` as a little-endian word so lane 0 is the byte at
/// the lowest offset. The caller guarantees `at + SWAR_LANES <= bytes.len()`.
#[inline]
#[cfg(any(test, feature = "bench-internals"))]
fn swar_load(bytes: &[u8], at: usize) -> u64 {
    let mut lanes = [0_u8; SWAR_LANES];
    lanes.copy_from_slice(&bytes[at..at + SWAR_LANES]);
    u64::from_le_bytes(lanes)
}

#[cfg(any(test, feature = "bench-internals"))]
impl TokenAnalyzer for BoundaryMaskTokenizer {
    fn supports(&self, analyzer: AnalyzerKind) -> bool {
        analyzer == AnalyzerKind::FrankensearchDefault
    }

    fn analyze(
        &mut self,
        analyzer: AnalyzerKind,
        text: &str,
        sink: &mut dyn FnMut(&AnalyzedToken),
    ) {
        debug_assert_eq!(analyzer, AnalyzerKind::FrankensearchDefault);
        const NO_TOKEN: usize = usize::MAX;
        let bytes = text.as_bytes();
        let len = text.len();
        let mut cursor = 0;
        let mut position = 0_u32;
        let mut offset_from = NO_TOKEN;
        let mut all_ascii = true;

        while cursor < len {
            if cursor + SWAR_LANES <= len {
                let word = swar_load(bytes, cursor);
                if word & SWAR_HIGH == 0 {
                    let alnum = swar_ascii_alnum_mark(word);
                    let prior_lane = if offset_from == NO_TOKEN { 0 } else { 0x80 };
                    let mut transitions = alnum ^ ((alnum << 8) | prior_lane);
                    while transitions != 0 {
                        let lane = (transitions.trailing_zeros() as usize) / SWAR_LANES;
                        let lane_mark = 0x80_u64 << (lane * SWAR_LANES);
                        let at = cursor + lane;
                        transitions &= !lane_mark;

                        if alnum & lane_mark != 0 {
                            debug_assert_eq!(offset_from, NO_TOKEN);
                            offset_from = at;
                            all_ascii = true;
                        } else {
                            debug_assert_ne!(offset_from, NO_TOKEN);
                            self.token.text.clear();
                            let source = &text[offset_from..at];
                            if all_ascii {
                                self.token.text.push_str(source);
                                self.token.text.make_ascii_lowercase();
                            } else {
                                for source_char in source.chars() {
                                    self.token.text.extend(source_char.to_lowercase());
                                }
                            }
                            self.token.position = position;
                            self.token.offset_from = offset_from;
                            self.token.offset_to = at;
                            self.token.position_length = 1;
                            sink(&self.token);

                            position = next_token_position(position);
                            offset_from = NO_TOKEN;
                        }
                    }
                    cursor += SWAR_LANES;
                    continue;
                }
            }

            let Some((ch, next)) = tokenizer_next_char(text, cursor) else {
                break;
            };
            if tokenizer_is_alphanumeric(ch) {
                if offset_from == NO_TOKEN {
                    offset_from = cursor;
                    all_ascii = ch.is_ascii();
                } else {
                    all_ascii &= ch.is_ascii();
                }
            } else if offset_from != NO_TOKEN {
                self.token.text.clear();
                let source = &text[offset_from..cursor];
                if all_ascii {
                    self.token.text.push_str(source);
                    self.token.text.make_ascii_lowercase();
                } else {
                    for source_char in source.chars() {
                        self.token.text.extend(source_char.to_lowercase());
                    }
                }
                self.token.position = position;
                self.token.offset_from = offset_from;
                self.token.offset_to = cursor;
                self.token.position_length = 1;
                sink(&self.token);

                position = next_token_position(position);
                offset_from = NO_TOKEN;
            }
            cursor = next;
        }

        if offset_from != NO_TOKEN {
            self.token.text.clear();
            let source = &text[offset_from..len];
            if all_ascii {
                self.token.text.push_str(source);
                self.token.text.make_ascii_lowercase();
            } else {
                for source_char in source.chars() {
                    self.token.text.extend(source_char.to_lowercase());
                }
            }
            self.token.position = position;
            self.token.offset_from = offset_from;
            self.token.offset_to = len;
            self.token.position_length = 1;
            sink(&self.token);
        }
    }

    fn bytes_reserved(&self) -> usize {
        self.token.text.capacity()
    }

    fn reset(&mut self) {
        self.token.text.clear();
        self.token.position = 0;
        self.token.offset_from = 0;
        self.token.offset_to = 0;
        self.token.position_length = 0;
    }
}

#[inline]
fn emit_normalized_token<E>(
    scratch: &mut String,
    source: &str,
    all_ascii: bool,
    position: u32,
    offset_from: usize,
    offset_to: usize,
    checkpoint: &impl Fn() -> Result<(), E>,
    sink: &mut dyn for<'token> FnMut(AnalyzedTokenRef<'token>) -> Result<(), E>,
) -> Result<(), E> {
    let mut unchanged_ascii = all_ascii;
    if all_ascii {
        for chunk in source.as_bytes().chunks(ANALYSIS_CHECKPOINT_BYTES) {
            if source.len() > ANALYSIS_CHECKPOINT_BYTES {
                checkpoint()?;
            }
            if chunk.iter().any(u8::is_ascii_uppercase) {
                unchanged_ascii = false;
                break;
            }
        }
    }
    if unchanged_ascii {
        return sink(AnalyzedTokenRef {
            text: source,
            position,
            offset_from,
            offset_to,
            position_length: 1,
        });
    }

    scratch.clear();
    if all_ascii {
        for start in (0..source.len()).step_by(ANALYSIS_CHECKPOINT_BYTES) {
            if source.len() > ANALYSIS_CHECKPOINT_BYTES {
                checkpoint()?;
            }
            let end = start
                .saturating_add(ANALYSIS_CHECKPOINT_BYTES)
                .min(source.len());
            let scratch_start = scratch.len();
            scratch.push_str(&source[start..end]);
            scratch[scratch_start..].make_ascii_lowercase();
        }
    } else {
        let mut next_checkpoint = ANALYSIS_CHECKPOINT_BYTES;
        for (offset, source_char) in source.char_indices() {
            analysis_checkpoint(offset, &mut next_checkpoint, checkpoint)?;
            scratch.extend(source_char.to_lowercase());
        }
    }
    sink(AnalyzedTokenRef {
        text: scratch.as_str(),
        position,
        offset_from,
        offset_to,
        position_length: 1,
    })
}

impl FrankensearchTokenizer {
    fn analyze_default_borrowed_with_checkpoint<E>(
        &mut self,
        text: &str,
        checkpoint: &impl Fn() -> Result<(), E>,
        sink: &mut dyn for<'token> FnMut(AnalyzedTokenRef<'token>) -> Result<(), E>,
    ) -> Result<(), E> {
        const NO_TOKEN: usize = usize::MAX;
        let bytes = text.as_bytes();
        let len = text.len();
        let mut cursor = 0;
        let mut position = 0_u32;
        let mut offset_from = NO_TOKEN;
        let mut all_ascii = true;
        let mut next_checkpoint = 0;

        while cursor < len {
            analysis_checkpoint(cursor, &mut next_checkpoint, checkpoint)?;
            if cursor + SIMD_TOKENIZER_LANES <= len {
                let (alphanumeric, non_ascii) = simd_tokenizer_masks(bytes, cursor);
                let ascii_lanes = if non_ascii == 0 {
                    SIMD_TOKENIZER_LANES
                } else {
                    non_ascii.trailing_zeros() as usize
                };
                if ascii_lanes != 0 {
                    let valid = if ascii_lanes == SIMD_TOKENIZER_LANES {
                        u32::MAX
                    } else {
                        (1_u32 << ascii_lanes) - 1
                    };
                    let alphanumeric = alphanumeric & valid;
                    let prior_lane = u32::from(offset_from != NO_TOKEN);
                    let mut transitions =
                        (alphanumeric ^ ((alphanumeric << 1) | prior_lane)) & valid;
                    while transitions != 0 {
                        let lane = transitions.trailing_zeros() as usize;
                        let lane_mark = 1_u32 << lane;
                        let at = cursor + lane;
                        transitions &= !lane_mark;

                        if alphanumeric & lane_mark != 0 {
                            debug_assert_eq!(offset_from, NO_TOKEN);
                            offset_from = at;
                            all_ascii = true;
                        } else {
                            debug_assert_ne!(offset_from, NO_TOKEN);
                            let source = &text[offset_from..at];
                            emit_normalized_token(
                                &mut self.token.text,
                                source,
                                all_ascii,
                                position,
                                offset_from,
                                at,
                                checkpoint,
                                sink,
                            )?;

                            position = next_token_position(position);
                            offset_from = NO_TOKEN;
                        }
                    }
                    cursor += ascii_lanes;
                    if ascii_lanes == SIMD_TOKENIZER_LANES {
                        continue;
                    }
                }
            }

            let Some((ch, next)) = tokenizer_next_char(text, cursor) else {
                break;
            };
            if tokenizer_is_alphanumeric(ch) {
                if offset_from == NO_TOKEN {
                    offset_from = cursor;
                    all_ascii = ch.is_ascii();
                } else {
                    all_ascii &= ch.is_ascii();
                }
            } else if offset_from != NO_TOKEN {
                let source = &text[offset_from..cursor];
                emit_normalized_token(
                    &mut self.token.text,
                    source,
                    all_ascii,
                    position,
                    offset_from,
                    cursor,
                    checkpoint,
                    sink,
                )?;

                position = next_token_position(position);
                offset_from = NO_TOKEN;
            }
            cursor = next;
        }

        if offset_from != NO_TOKEN {
            let source = &text[offset_from..len];
            emit_normalized_token(
                &mut self.token.text,
                source,
                all_ascii,
                position,
                offset_from,
                len,
                checkpoint,
                sink,
            )?;
        }
        checkpoint()
    }

    /// Analyze with bounded cancellation points while preserving the ordinary
    /// borrowed stream, including normalization and CJK expansion.
    pub(crate) fn analyze_borrowed_with_checkpoint<E>(
        &mut self,
        analyzer: AnalyzerKind,
        text: &str,
        checkpoint: &impl Fn() -> Result<(), E>,
        sink: &mut dyn for<'token> FnMut(AnalyzedTokenRef<'token>) -> Result<(), E>,
    ) -> Result<(), E> {
        debug_assert!(self.supports(analyzer));
        if analyzer == AnalyzerKind::FrankensearchDefault {
            return self.analyze_default_borrowed_with_checkpoint(text, checkpoint, sink);
        }
        let mut delta = 0_u32;
        self.analyze_default_borrowed_with_checkpoint(text, checkpoint, &mut |token| {
            let mut is_cjk = !token.text.is_empty();
            let mut next_checkpoint = ANALYSIS_CHECKPOINT_BYTES;
            for (offset, character) in token.text.char_indices() {
                analysis_checkpoint(offset, &mut next_checkpoint, checkpoint)?;
                if !is_cass_cjk(character) {
                    is_cjk = false;
                    break;
                }
            }
            if !is_cjk {
                let mut out = token;
                out.position = out
                    .position
                    .checked_add(delta)
                    .expect("analyzed token position exceeds the u32 contract");
                return sink(out);
            }
            let mut bounds = Vec::new();
            let mut next_checkpoint = ANALYSIS_CHECKPOINT_BYTES;
            for (offset, _) in token.text.char_indices() {
                analysis_checkpoint(offset, &mut next_checkpoint, checkpoint)?;
                bounds.push(offset);
            }
            bounds.push(token.text.len());
            if bounds.len() <= 2 {
                let mut out = token;
                out.position = out
                    .position
                    .checked_add(delta)
                    .expect("analyzed token position exceeds the u32 contract");
                return sink(out);
            }
            let pairs = bounds.len() - 2;
            let mut next_checkpoint = ANALYSIS_CHECKPOINT_BYTES;
            for pair in 0..pairs {
                analysis_checkpoint(bounds[pair], &mut next_checkpoint, checkpoint)?;
                let pos = token
                    .position
                    .checked_add(delta)
                    .and_then(|v| v.checked_add(u32::try_from(pair).ok()?))
                    .expect("analyzed token position exceeds the u32 contract");
                sink(AnalyzedTokenRef {
                    text: &token.text[bounds[pair]..bounds[pair + 2]],
                    position: pos,
                    offset_from: token.offset_from + bounds[pair],
                    offset_to: token.offset_from + bounds[pair + 2],
                    position_length: 1,
                })?;
            }
            delta = delta
                .checked_add(u32::try_from(pairs - 1).expect("CJK run exceeds u32"))
                .expect("analyzed token position exceeds the u32 contract");
            Ok(())
        })
    }
}

impl TokenAnalyzer for FrankensearchTokenizer {
    fn supports(&self, analyzer: AnalyzerKind) -> bool {
        matches!(
            analyzer,
            AnalyzerKind::FrankensearchDefault | AnalyzerKind::FrankensearchCjkBigrams
        )
    }

    fn analyze(
        &mut self,
        analyzer: AnalyzerKind,
        text: &str,
        sink: &mut dyn FnMut(&AnalyzedToken),
    ) {
        #[cfg(test)]
        {
            self.owned_bridge_calls += 1;
        }
        let mut owned = AnalyzedToken::default();
        self.analyze_borrowed(analyzer, text, &mut |token| {
            owned.text.clear();
            owned.text.push_str(token.text);
            owned.position = token.position;
            owned.offset_from = token.offset_from;
            owned.offset_to = token.offset_to;
            owned.position_length = token.position_length;
            sink(&owned);
        });
    }

    fn analyze_borrowed(
        &mut self,
        analyzer: AnalyzerKind,
        text: &str,
        sink: &mut dyn for<'token> FnMut(AnalyzedTokenRef<'token>),
    ) {
        let result = self.analyze_borrowed_with_checkpoint(
            analyzer,
            text,
            &|| Ok::<(), Infallible>(()),
            &mut |token| {
                sink(token);
                Ok(())
            },
        );
        match result {
            Ok(()) => {}
            Err(never) => match never {},
        }
    }

    fn bytes_reserved(&self) -> usize {
        self.token.text.capacity()
    }
    fn reset(&mut self) {
        self.token.text.clear();
        self.token.position = 0;
        self.token.offset_from = 0;
        self.token.offset_to = 0;
        self.token.position_length = 0;
    }
}

#[cfg(test)]
impl FrankensearchTokenizer {
    pub(crate) const fn owned_bridge_calls(&self) -> usize {
        self.owned_bridge_calls
    }
}

/// Pure scalar char-walk reference for the default frankensearch analyzer.
///
/// This is the byte-parity oracle for the SWAR fast path in
/// [`FrankensearchTokenizer::analyze`] (bd-quill-e1-scribe-bejd.1): it walks one
/// Unicode scalar value at a time with no register-width classification, so the
/// two implementations share no boundary-finding code and a divergence in
/// either is caught by diffing their streams. It is also the A/B baseline arm in
/// the `tokenizer_simd_ab` bench. Emission (slice, lowercase-path selection,
/// position/offset assignment) is identical to the production analyzer.
#[cfg(any(test, feature = "bench-internals"))]
pub fn analyze_default_scalar_reference(text: &str, sink: &mut dyn FnMut(&AnalyzedToken)) {
    let mut token = AnalyzedToken::default();
    let mut cursor = 0;
    let mut position = 0_u32;

    while let Some((ch, next_cursor)) = tokenizer_next_char(text, cursor) {
        if !tokenizer_is_alphanumeric(ch) {
            cursor = next_cursor;
            continue;
        }

        let offset_from = cursor;
        let mut offset_to = next_cursor;
        let mut resume_at = next_cursor;
        let mut all_ascii = ch.is_ascii();
        while let Some((next_ch, after_next)) = tokenizer_next_char(text, resume_at) {
            if !tokenizer_is_alphanumeric(next_ch) {
                resume_at = after_next;
                break;
            }
            all_ascii &= next_ch.is_ascii();
            offset_to = after_next;
            resume_at = after_next;
        }

        token.text.clear();
        let source = &text[offset_from..offset_to];
        if all_ascii {
            token.text.push_str(source);
            token.text.make_ascii_lowercase();
        } else {
            for source_char in source.chars() {
                token.text.extend(source_char.to_lowercase());
            }
        }
        token.position = position;
        token.offset_from = offset_from;
        token.offset_to = offset_to;
        token.position_length = 1;
        sink(&token);

        position = next_token_position(position);
        cursor = resume_at;
    }
}

/// Maximum token length retained by the native CASS analyzer pipeline.
///
/// The shipping CASS analyzer retains exactly 256 UTF-8 bytes and drops 257.
/// This inclusive boundary intentionally differs from Tantivy's strict
/// `RemoveLongFilter::limit(256)` predicate and is much smaller than Quill's
/// global [`MAX_TERM_BYTES`] admission ceiling.
pub const CASS_MAX_TOKEN_BYTES: usize = 256;

/// Maximum Unicode-scalar prefix length generated for CASS prefix fields.
pub const CASS_MAX_EDGE_NGRAM_CHARS: usize = 20;

/// Native implementation of the two CASS analyzer pipelines.
///
/// [`AnalyzerKind::CassHyphenNormalize`] applies the shipping
/// `CassTokenizer -> HyphenDecompose -> CjkBigramDecompose ->
/// CassNormalizeAndLimit` stages. [`AnalyzerKind::CassPrefixNormalize`] omits
/// only hyphen decomposition. One scratch token is reused for the complete
/// stream; compound alternatives, parts, and CJK bigrams are sent directly to
/// the callback without a staging allocation.
#[derive(Debug, Clone, Default)]
pub struct CassAnalyzer {
    token: AnalyzedToken,
}

impl sealed::Sealed for CassAnalyzer {}

/// Every analyzer pipeline compiled into this build, in one family.
///
/// `ColumnarAccumulator` is generic over its analyzer but monomorphizes to a
/// single type per accumulator, so a family that answers `supports` for only
/// one kind cannot ingest a schema that mixes pipelines —
/// [`crate::schema::CASS_SEMANTIC_SCHEMA`] analyzes `title`/`content` with the
/// CASS hyphen pipeline and the `_prefix` columns with the CASS prefix
/// pipeline. This family is the default ingest analyzer so every compiled
/// descriptor is indexable.
///
/// Dispatch is per analyzed FIELD VALUE, not per token: the kind is a
/// parameter of `analyze`/`analyze_borrowed`, which each tokenize a whole
/// field. `analyze_borrowed` is forwarded rather than inherited so the default
/// pipeline keeps its borrowed fast path into the term interner — inheriting
/// the trait's owned-token bridge would silently regress shipping ingest.
#[derive(Debug, Clone, Default)]
pub struct CompiledAnalyzerFamily {
    default: FrankensearchTokenizer,
    cass: CassAnalyzer,
}

impl sealed::Sealed for CompiledAnalyzerFamily {}

impl TokenAnalyzer for CompiledAnalyzerFamily {
    fn supports(&self, analyzer: AnalyzerKind) -> bool {
        match analyzer {
            AnalyzerKind::FrankensearchDefault | AnalyzerKind::FrankensearchCjkBigrams => {
                self.default.supports(analyzer)
            }
            AnalyzerKind::CassHyphenNormalize | AnalyzerKind::CassPrefixNormalize => {
                self.cass.supports(analyzer)
            }
        }
    }

    fn analyze(
        &mut self,
        analyzer: AnalyzerKind,
        text: &str,
        sink: &mut dyn FnMut(&AnalyzedToken),
    ) {
        match analyzer {
            AnalyzerKind::FrankensearchDefault | AnalyzerKind::FrankensearchCjkBigrams => {
                self.default.analyze(analyzer, text, sink);
            }
            AnalyzerKind::CassHyphenNormalize | AnalyzerKind::CassPrefixNormalize => {
                self.cass.analyze(analyzer, text, sink);
            }
        }
    }

    fn analyze_borrowed(
        &mut self,
        analyzer: AnalyzerKind,
        text: &str,
        sink: &mut dyn for<'token> FnMut(AnalyzedTokenRef<'token>),
    ) {
        match analyzer {
            AnalyzerKind::FrankensearchDefault | AnalyzerKind::FrankensearchCjkBigrams => {
                self.default.analyze_borrowed(analyzer, text, sink);
            }
            AnalyzerKind::CassHyphenNormalize | AnalyzerKind::CassPrefixNormalize => {
                self.cass.analyze_borrowed(analyzer, text, sink);
            }
        }
    }

    fn bytes_reserved(&self) -> usize {
        self.default
            .bytes_reserved()
            .saturating_add(self.cass.bytes_reserved())
    }

    fn reset(&mut self) {
        self.default.reset();
        self.cass.reset();
    }
}

/// Exact CJK ranges recognized by the incumbent CASS tokenizer.
///
/// Keep this predicate shared inside Quill: broadening it to later Unicode
/// extensions would change durable term bytes and therefore requires an
/// explicit language-contract revision.
#[inline]
pub(crate) fn is_cass_cjk(ch: char) -> bool {
    matches!(
        ch,
        '\u{4E00}'..='\u{9FFF}'
            | '\u{3400}'..='\u{4DBF}'
            | '\u{3040}'..='\u{309F}'
            | '\u{30A0}'..='\u{30FF}'
            | '\u{AC00}'..='\u{D7AF}'
            | '\u{3100}'..='\u{312F}'
            | '\u{3300}'..='\u{33FF}'
            | '\u{F900}'..='\u{FAFF}'
            | '\u{20000}'..='\u{2A6DF}'
    )
}

#[inline]
pub(crate) fn is_cass_word(ch: char) -> bool {
    ch.is_alphanumeric() && !is_cass_cjk(ch)
}

fn cass_word_token_end(text: &str, mut cursor: usize) -> usize {
    let mut end = cursor;
    let mut last_was_alphanumeric = false;

    while let Some((ch, next_cursor)) = tokenizer_next_char(text, cursor) {
        if is_cass_word(ch) {
            end = next_cursor;
            cursor = next_cursor;
            last_was_alphanumeric = true;
            continue;
        }
        if ch == '-'
            && last_was_alphanumeric
            && let Some((next_ch, _)) = tokenizer_next_char(text, next_cursor)
            && is_cass_word(next_ch)
        {
            end = next_cursor;
            cursor = next_cursor;
            last_was_alphanumeric = false;
            continue;
        }
        break;
    }
    end
}

fn cass_cjk_token_end(text: &str, mut cursor: usize) -> usize {
    let mut end = cursor;
    while let Some((ch, next_cursor)) = tokenizer_next_char(text, cursor) {
        if !is_cass_cjk(ch) {
            break;
        }
        end = next_cursor;
        cursor = next_cursor;
    }
    end
}

/// Byte-indexed [`cass_word_token_end`] for the borrowed ingest path, which
/// also reports whether lowercasing can change the token.
///
/// ASCII stays on the byte scanner; a high byte decodes one complete Unicode
/// scalar. CJK remains a separate run so its bigram boundaries do not change.
fn cass_word_token_end_bytes<E>(
    text: &str,
    start: usize,
    checkpoint: &impl Fn() -> Result<(), E>,
) -> Result<(usize, bool), E> {
    let bytes = text.as_bytes();
    let mut cursor = start;
    let mut end = start;
    let mut last_was_alphanumeric = false;
    let mut needs_lowercase = false;
    let mut next_checkpoint = start.saturating_add(ANALYSIS_CHECKPOINT_BYTES);
    while let Some(&byte) = bytes.get(cursor) {
        analysis_checkpoint(cursor, &mut next_checkpoint, checkpoint)?;
        if byte.is_ascii_alphanumeric() {
            needs_lowercase |= byte.is_ascii_uppercase();
            cursor += 1;
            end = cursor;
            last_was_alphanumeric = true;
            continue;
        }
        if !byte.is_ascii()
            && let Some((ch, next_cursor)) = tokenizer_next_char(text, cursor)
            && is_cass_word(ch)
        {
            needs_lowercase |= ch.to_lowercase().ne(std::iter::once(ch));
            cursor = next_cursor;
            end = cursor;
            last_was_alphanumeric = true;
            continue;
        }
        if byte == b'-'
            && last_was_alphanumeric
            && tokenizer_next_char(text, cursor + 1).is_some_and(|(ch, _)| is_cass_word(ch))
        {
            cursor += 1;
            end = cursor;
            last_was_alphanumeric = false;
            continue;
        }
        break;
    }
    Ok((end, needs_lowercase))
}

/// Borrowed [`CassAnalyzer::emit_normalized`]: drop a source longer than
/// [`CASS_MAX_TOKEN_BYTES`], else emit `source` itself when lowercasing would
/// not change it and its lowercased copy in `scratch` otherwise.
/// `needs_lowercase` may over-report; it must
/// never under-report.
#[inline]
fn emit_cass_normalized_borrowed<E>(
    scratch: &mut String,
    source: &str,
    needs_lowercase: bool,
    position: u32,
    offset_from: usize,
    offset_to: usize,
    sink: &mut dyn for<'token> FnMut(AnalyzedTokenRef<'token>) -> Result<(), E>,
) -> Result<(), E> {
    if source.len() > CASS_MAX_TOKEN_BYTES {
        return Ok(());
    }
    let text = if needs_lowercase {
        scratch.clear();
        if source.is_ascii() {
            scratch.push_str(source);
            scratch.make_ascii_lowercase();
        } else {
            scratch.push_str(&source.to_lowercase());
        }
        scratch.as_str()
    } else {
        source
    };
    sink(AnalyzedTokenRef {
        text,
        position,
        offset_from,
        offset_to,
        position_length: 1,
    })
}

impl CassAnalyzer {
    /// Borrowed form of [`TokenAnalyzer::analyze`] for ingest: the same token
    /// stream (text, positions, offsets, drops) with each token borrowed from
    /// `text` unless Unicode lowercasing changes it. The owned
    /// [`TokenAnalyzer::analyze`] remains the char-walk reference.
    pub(crate) fn analyze_borrowed_with_checkpoint<E>(
        &mut self,
        analyzer: AnalyzerKind,
        text: &str,
        checkpoint: &impl Fn() -> Result<(), E>,
        sink: &mut dyn for<'token> FnMut(AnalyzedTokenRef<'token>) -> Result<(), E>,
    ) -> Result<(), E> {
        debug_assert!(self.supports(analyzer));
        let bytes = text.as_bytes();
        let mut cursor = 0;
        let mut position = 0_u32;
        let mut next_checkpoint = 0;

        while let Some(&byte) = bytes.get(cursor) {
            analysis_checkpoint(cursor, &mut next_checkpoint, checkpoint)?;
            let offset_to = if byte.is_ascii_alphanumeric()
                || (!byte.is_ascii()
                    && tokenizer_next_char(text, cursor).is_some_and(|(ch, _)| is_cass_word(ch)))
            {
                let (offset_to, needs_lowercase) =
                    cass_word_token_end_bytes(text, cursor, checkpoint)?;
                self.emit_word_borrowed(
                    analyzer,
                    &text[cursor..offset_to],
                    needs_lowercase,
                    position,
                    cursor,
                    offset_to,
                    checkpoint,
                    sink,
                )?;
                offset_to
            } else if byte.is_ascii() {
                cursor += 1;
                continue;
            } else {
                let Some((ch, next_cursor)) = tokenizer_next_char(text, cursor) else {
                    break;
                };
                if !is_cass_cjk(ch) {
                    cursor = next_cursor;
                    continue;
                }
                let mut offset_to = next_cursor;
                let mut next_cjk_checkpoint = cursor.saturating_add(ANALYSIS_CHECKPOINT_BYTES);
                while let Some((next_character, end)) = tokenizer_next_char(text, offset_to) {
                    analysis_checkpoint(offset_to, &mut next_cjk_checkpoint, checkpoint)?;
                    if !is_cass_cjk(next_character) {
                        break;
                    }
                    offset_to = end;
                }
                self.emit_cjk_borrowed(
                    &text[cursor..offset_to],
                    position,
                    cursor,
                    offset_to,
                    checkpoint,
                    sink,
                )?;
                offset_to
            };
            position = next_token_position(position);
            cursor = offset_to;
        }
        checkpoint()
    }

    /// Borrowed [`Self::emit_word`]. A part's lowercase flag is the whole
    /// compound's, which can only over-report.
    fn emit_word_borrowed<E>(
        &mut self,
        analyzer: AnalyzerKind,
        source: &str,
        needs_lowercase: bool,
        position: u32,
        offset_from: usize,
        offset_to: usize,
        checkpoint: &impl Fn() -> Result<(), E>,
        sink: &mut dyn for<'token> FnMut(AnalyzedTokenRef<'token>) -> Result<(), E>,
    ) -> Result<(), E> {
        emit_cass_normalized_borrowed(
            &mut self.token.text,
            source,
            needs_lowercase,
            position,
            offset_from,
            offset_to,
            sink,
        )?;
        if analyzer != AnalyzerKind::CassHyphenNormalize {
            return Ok(());
        }
        // A huge compound or part must not hide cancellation while `split`
        // searches for its next hyphen. The compound is emitted first, and
        // parts retain its position and complete source range as before.
        let mut part_start = 0;
        let mut next_checkpoint = ANALYSIS_CHECKPOINT_BYTES;
        for (offset, byte) in source.bytes().enumerate() {
            analysis_checkpoint(offset, &mut next_checkpoint, checkpoint)?;
            if byte != b'-' {
                continue;
            }
            let part = &source[part_start..offset];
            part_start = offset + 1;
            if part.is_empty() {
                continue;
            }
            emit_cass_normalized_borrowed(
                &mut self.token.text,
                part,
                needs_lowercase,
                position,
                offset_from,
                offset_to,
                sink,
            )?;
        }
        if part_start != 0 && part_start < source.len() {
            emit_cass_normalized_borrowed(
                &mut self.token.text,
                &source[part_start..],
                needs_lowercase,
                position,
                offset_from,
                offset_to,
                sink,
            )?;
        }
        Ok(())
    }

    /// Borrowed [`Self::emit_cjk`]. Adjacent scalars are adjacent in `source`,
    /// so every bigram is a source slice; a run holds no ASCII byte, so ASCII
    /// lowercasing never changes it.
    fn emit_cjk_borrowed<E>(
        &mut self,
        source: &str,
        position: u32,
        offset_from: usize,
        offset_to: usize,
        checkpoint: &impl Fn() -> Result<(), E>,
        sink: &mut dyn for<'token> FnMut(AnalyzedTokenRef<'token>) -> Result<(), E>,
    ) -> Result<(), E> {
        let mut scalars = source.char_indices();
        let Some((mut left_at, _)) = scalars.next() else {
            return Ok(());
        };
        let Some((mut right_at, mut right)) = scalars.next() else {
            return emit_cass_normalized_borrowed(
                &mut self.token.text,
                source,
                false,
                position,
                offset_from,
                offset_to,
                sink,
            );
        };

        let mut next_checkpoint = ANALYSIS_CHECKPOINT_BYTES;
        loop {
            analysis_checkpoint(left_at, &mut next_checkpoint, checkpoint)?;
            sink(AnalyzedTokenRef {
                text: &source[left_at..right_at + right.len_utf8()],
                position,
                offset_from,
                offset_to,
                position_length: 1,
            })?;

            left_at = right_at;
            let Some((next_at, next)) = scalars.next() else {
                break;
            };
            right_at = next_at;
            right = next;
        }
        Ok(())
    }

    fn emit_normalized(
        &mut self,
        source: &str,
        position: u32,
        offset_from: usize,
        offset_to: usize,
        sink: &mut dyn FnMut(&AnalyzedToken),
    ) {
        if source.len() > CASS_MAX_TOKEN_BYTES {
            return;
        }
        self.token.text.clear();
        if source.is_ascii() {
            self.token.text.push_str(source);
            self.token.text.make_ascii_lowercase();
        } else {
            self.token.text.push_str(&source.to_lowercase());
        }
        self.token.position = position;
        self.token.offset_from = offset_from;
        self.token.offset_to = offset_to;
        self.token.position_length = 1;
        sink(&self.token);
    }

    fn emit_cjk(
        &mut self,
        source: &str,
        position: u32,
        offset_from: usize,
        offset_to: usize,
        sink: &mut dyn FnMut(&AnalyzedToken),
    ) {
        let mut chars = source.chars();
        let Some(mut left) = chars.next() else {
            return;
        };
        let Some(mut right) = chars.next() else {
            self.emit_normalized(source, position, offset_from, offset_to, sink);
            return;
        };

        loop {
            self.token.text.clear();
            self.token.text.push(left);
            self.token.text.push(right);
            self.token.position = position;
            self.token.offset_from = offset_from;
            self.token.offset_to = offset_to;
            self.token.position_length = 1;
            sink(&self.token);

            left = right;
            let Some(next) = chars.next() else {
                break;
            };
            right = next;
        }
    }

    fn emit_word(
        &mut self,
        analyzer: AnalyzerKind,
        source: &str,
        position: u32,
        offset_from: usize,
        offset_to: usize,
        sink: &mut dyn FnMut(&AnalyzedToken),
    ) {
        self.emit_normalized(source, position, offset_from, offset_to, sink);
        if analyzer != AnalyzerKind::CassHyphenNormalize || !source.contains('-') {
            return;
        }
        for part in source.split('-').filter(|part| !part.is_empty()) {
            self.emit_normalized(part, position, offset_from, offset_to, sink);
        }
    }
}

impl TokenAnalyzer for CassAnalyzer {
    fn supports(&self, analyzer: AnalyzerKind) -> bool {
        matches!(
            analyzer,
            AnalyzerKind::CassHyphenNormalize | AnalyzerKind::CassPrefixNormalize
        )
    }

    fn analyze(
        &mut self,
        analyzer: AnalyzerKind,
        text: &str,
        sink: &mut dyn FnMut(&AnalyzedToken),
    ) {
        debug_assert!(self.supports(analyzer));
        let mut cursor = 0;
        let mut position = 0_u32;

        while let Some((ch, next_cursor)) = tokenizer_next_char(text, cursor) {
            let (offset_to, is_cjk) = if is_cass_word(ch) {
                (cass_word_token_end(text, cursor), false)
            } else if is_cass_cjk(ch) {
                (cass_cjk_token_end(text, next_cursor), true)
            } else {
                cursor = next_cursor;
                continue;
            };
            let source = &text[cursor..offset_to];
            if is_cjk {
                self.emit_cjk(source, position, cursor, offset_to, sink);
            } else {
                self.emit_word(analyzer, source, position, cursor, offset_to, sink);
            }
            position = next_token_position(position);
            cursor = offset_to;
        }
    }

    fn analyze_borrowed(
        &mut self,
        analyzer: AnalyzerKind,
        text: &str,
        sink: &mut dyn for<'token> FnMut(AnalyzedTokenRef<'token>),
    ) {
        let result = self.analyze_borrowed_with_checkpoint(
            analyzer,
            text,
            &|| Ok::<(), Infallible>(()),
            &mut |token| {
                sink(token);
                Ok(())
            },
        );
        match result {
            Ok(()) => {}
            Err(never) => match never {},
        }
    }

    fn bytes_reserved(&self) -> usize {
        self.token.text.capacity()
    }

    fn reset(&mut self) {
        self.token.text.clear();
        self.token.position = 0;
        self.token.offset_from = 0;
        self.token.offset_to = 0;
        self.token.position_length = 0;
    }
}

/// The CASS ingest route before [`CassAnalyzer`] overrode
/// [`TokenAnalyzer::analyze_borrowed`].
///
/// CASS kinds run the owned char-walk [`TokenAnalyzer::analyze`] and
/// re-borrow each token through the trait's owned-token bridge, and every
/// other kind forwards to [`CompiledAnalyzerFamily`]. Retained as the
/// same-binary ingest A/B incumbent and as the byte-identity oracle in tests.
#[cfg(any(test, feature = "bench-internals"))]
#[derive(Debug, Clone, Default)]
pub struct OwnedBridgeCassFamily {
    family: CompiledAnalyzerFamily,
}

#[cfg(any(test, feature = "bench-internals"))]
impl sealed::Sealed for OwnedBridgeCassFamily {}

#[cfg(any(test, feature = "bench-internals"))]
impl TokenAnalyzer for OwnedBridgeCassFamily {
    fn supports(&self, analyzer: AnalyzerKind) -> bool {
        self.family.supports(analyzer)
    }

    fn analyze(
        &mut self,
        analyzer: AnalyzerKind,
        text: &str,
        sink: &mut dyn FnMut(&AnalyzedToken),
    ) {
        self.family.analyze(analyzer, text, sink);
    }

    fn analyze_borrowed(
        &mut self,
        analyzer: AnalyzerKind,
        text: &str,
        sink: &mut dyn for<'token> FnMut(AnalyzedTokenRef<'token>),
    ) {
        match analyzer {
            AnalyzerKind::FrankensearchDefault | AnalyzerKind::FrankensearchCjkBigrams => {
                self.family.analyze_borrowed(analyzer, text, sink);
            }
            AnalyzerKind::CassHyphenNormalize | AnalyzerKind::CassPrefixNormalize => {
                self.family
                    .cass
                    .analyze(analyzer, text, &mut |token| sink(token.into()));
            }
        }
    }

    fn bytes_reserved(&self) -> usize {
        self.family.bytes_reserved()
    }

    fn reset(&mut self) {
        self.family.reset();
    }
}

fn push_cass_prefix(out: &mut String, prefix: &str) {
    if !out.is_empty() {
        out.push(' ');
    }
    out.push_str(prefix);
}

/// Generate the shipping CASS edge-prefix field value.
///
/// Every alphanumeric word contributes prefixes of 2 through 20 Unicode
/// scalar values, in word and prefix-length order, separated by one ASCII
/// space. Source case is preserved; the prefix analyzer lowercases later.
#[must_use]
pub fn cass_generate_edge_ngrams(text: &str) -> String {
    const MAX_BOUNDARIES: usize = CASS_MAX_EDGE_NGRAM_CHARS + 1;
    let mut prefixes = String::with_capacity(text.len().saturating_mul(2));
    for word in text.split(|ch: char| !ch.is_alphanumeric()) {
        if word.is_ascii() {
            let upper = word.len().min(CASS_MAX_EDGE_NGRAM_CHARS);
            for end in 2..=upper {
                push_cass_prefix(&mut prefixes, &word[..end]);
            }
            continue;
        }

        let mut boundaries = [0_usize; MAX_BOUNDARIES];
        let mut boundary_count = 0;
        for (byte_index, _) in word.char_indices() {
            if boundary_count == MAX_BOUNDARIES {
                break;
            }
            boundaries[boundary_count] = byte_index;
            boundary_count += 1;
        }
        if boundary_count < MAX_BOUNDARIES {
            boundaries[boundary_count] = word.len();
            boundary_count += 1;
        }
        if boundary_count < 3 {
            continue;
        }
        for &end in &boundaries[2..boundary_count] {
            push_cass_prefix(&mut prefixes, &word[..end]);
        }
    }
    prefixes
}

/// Return a Unicode-scalar-bounded CASS preview.
///
/// The first `max_chars` scalar values are copied byte-for-byte and `…` is
/// appended exactly when additional input remains.
#[must_use]
pub fn cass_build_preview(content: &str, max_chars: usize) -> String {
    let mut cut = content.len();
    for (count, (byte_index, _)) in content.char_indices().enumerate() {
        if count == max_chars {
            cut = byte_index;
            break;
        }
    }
    let truncated = cut < content.len();
    let mut preview = String::with_capacity(cut + if truncated { '…'.len_utf8() } else { 0 });
    preview.push_str(&content[..cut]);
    if truncated {
        preview.push('…');
    }
    preview
}

/// A span into a [`ByteArena`]: which chunk, where, how long.
///
/// 12 bytes, `Copy`; the interner keeps one per term.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArenaSpan {
    chunk: u32,
    offset: u32,
    len: u32,
}

/// Chunked bump allocator for raw bytes.
///
/// Not a general allocator: append-only between resets, no per-item free.
/// [`reset`](Self::reset) retains every standard chunk at full capacity so a
/// steady-state flush cycle performs zero global allocations.
#[derive(Debug)]
pub struct ByteArena {
    chunks: Vec<Vec<u8>>,
    chunk_size: usize,
    /// Index of the chunk currently accepting writes.
    active: usize,
    /// Running sum of every chunk's capacity, so [`Self::bytes_reserved`] is
    /// O(1) instead of re-summing every chunk per call. This is the sibling of
    /// `TermInterner::running_bytes_used` (bd-w4j5) on the *reserved* path,
    /// which that fix left as an O(chunks) scan. Exact rather than
    /// approximate: `push` only ever grows capacity by appending a whole new
    /// chunk (the `needs_new` guard means `extend_from_slice` always fits an
    /// existing chunk).
    ///
    /// Every site that changes chunk capacity must maintain this, and there
    /// are exactly four: the three `chunks.push` calls in [`Self::push`]
    /// (oversized chunk, lazy first chunk, next standard chunk) and the
    /// `retain` in [`Self::reset`], which drops chunks and therefore
    /// recomputes. The `debug_assert_eq!` in [`Self::bytes_reserved`] is the
    /// backstop that catches a missed site.
    running_bytes_reserved: usize,
}

/// Hand-written so the running counter is recomputed rather than copied.
///
/// `Vec::clone` allocates exactly `len`, so a cloned chunk's capacity is not
/// the source chunk's — a derived `Clone` would carry the source's
/// `running_bytes_reserved` onto containers that reserve a different amount
/// and `bytes_reserved` would report the wrong number for the rest of the
/// clone's life. Cloning is off the hot path (it is not per document), so the
/// O(chunks) recompute here costs nothing that matters.
impl Clone for ByteArena {
    fn clone(&self) -> Self {
        let chunks = self.chunks.clone();
        let running_bytes_reserved = chunks.iter().map(Vec::capacity).sum();
        Self {
            chunks,
            chunk_size: self.chunk_size,
            active: self.active,
            running_bytes_reserved,
        }
    }
}

impl ByteArena {
    /// Create an arena with the given chunk size (min 4 KiB to bound the
    /// chunk-vector length on adversarial configs).
    #[must_use]
    pub fn with_chunk_size(chunk_size: usize) -> Self {
        let chunk_size = chunk_size.max(4096);
        // Chunks are allocated lazily on first `push`, so nothing is reserved
        // yet and the running counter starts at zero.
        Self {
            chunks: Vec::new(),
            chunk_size,
            active: 0,
            running_bytes_reserved: 0,
        }
    }

    /// Copy `bytes` into the arena, returning its span.
    ///
    /// Oversized inputs (longer than the chunk size) get a dedicated
    /// exactly-sized chunk; the previously active chunk stays active so its
    /// remaining capacity is not wasted.
    ///
    /// # Panics
    /// Panics if chunk count, offset, or span length overflow `u32` — at the
    /// 64 MiB shard budget these are unreachable by orders of magnitude.
    pub fn push(&mut self, bytes: &[u8]) -> ArenaSpan {
        if bytes.len() > self.chunk_size {
            let mut chunk = Vec::with_capacity(bytes.len());
            chunk.extend_from_slice(bytes);
            self.running_bytes_reserved =
                self.running_bytes_reserved.saturating_add(chunk.capacity());
            self.chunks.push(chunk);
            let idx = self.chunks.len() - 1;
            return ArenaSpan {
                chunk: u32::try_from(idx).expect("arena chunk count exceeds u32"),
                offset: 0,
                len: u32::try_from(bytes.len()).expect("arena span exceeds u32"),
            };
        }
        if self.chunks.is_empty() {
            // Lazy first chunk: this is a capacity change like any other, so it
            // must be folded into the running counter or `bytes_reserved` would
            // report 0 for a non-empty arena.
            let chunk = Vec::with_capacity(self.chunk_size);
            self.running_bytes_reserved =
                self.running_bytes_reserved.saturating_add(chunk.capacity());
            self.chunks.push(chunk);
            self.active = 0;
        }
        let needs_new = {
            let chunk = &self.chunks[self.active];
            chunk.len() + bytes.len() > chunk.capacity()
        };
        if needs_new {
            // Find or create the next reusable standard chunk. Dedicated
            // oversized chunks (capacity != chunk_size) are skipped.
            let mut next = self.active + 1;
            while next < self.chunks.len() && self.chunks[next].capacity() != self.chunk_size {
                next += 1;
            }
            if next == self.chunks.len() {
                let chunk = Vec::with_capacity(self.chunk_size);
                self.running_bytes_reserved =
                    self.running_bytes_reserved.saturating_add(chunk.capacity());
                self.chunks.push(chunk);
            }
            self.active = next;
        }
        let chunk_idx = self.active;
        let chunk = &mut self.chunks[chunk_idx];
        let offset = chunk.len();
        chunk.extend_from_slice(bytes);
        ArenaSpan {
            chunk: u32::try_from(chunk_idx).expect("arena chunk count exceeds u32"),
            offset: u32::try_from(offset).expect("arena offset exceeds u32"),
            len: u32::try_from(bytes.len()).expect("arena span exceeds u32"),
        }
    }

    /// Resolve a span to its bytes.
    ///
    /// # Panics
    /// Panics if the span does not belong to this arena (spans are only ever
    /// produced by [`push`](Self::push) on the same arena; crossing arenas is
    /// a programming error, not a recoverable state).
    #[must_use]
    pub fn resolve(&self, span: ArenaSpan) -> &[u8] {
        let chunk = &self.chunks[span.chunk as usize];
        &chunk[span.offset as usize..span.offset as usize + span.len as usize]
    }

    /// Bytes currently stored (sum of chunk lengths).
    #[must_use]
    pub fn bytes_used(&self) -> usize {
        self.chunks.iter().map(Vec::len).sum()
    }

    /// Bytes currently reserved (sum of chunk capacities) — the RSS-relevant
    /// figure reported in flush-cycle tracing.
    #[must_use]
    pub fn bytes_reserved(&self) -> usize {
        debug_assert_eq!(
            self.running_bytes_reserved,
            self.chunks.iter().map(Vec::capacity).sum::<usize>(),
            "arena running reserved drifted from the chunk capacity sum"
        );
        self.running_bytes_reserved
    }

    /// Number of chunks (soak tests assert this stabilizes across cycles).
    #[must_use]
    pub fn chunk_count(&self) -> usize {
        self.chunks.len()
    }

    /// Clear all content, retaining standard-chunk capacity. Dedicated
    /// oversized chunks are dropped (they are corpus outliers by definition;
    /// retaining them would ratchet RSS on pathological inputs).
    pub fn reset(&mut self) {
        self.chunks.retain(|c| c.capacity() == self.chunk_size);
        // `retain` drops the dedicated oversized chunks, so recompute rather
        // than track the deletions. Reset is once per flush cycle, not per
        // document, so an O(chunks) pass here is off the hot path — and
        // skipping it would leave `running_bytes_reserved` counting capacity
        // that was just freed, permanently over-reporting reserved bytes.
        self.running_bytes_reserved = self.chunks.iter().map(Vec::capacity).sum();
        for chunk in &mut self.chunks {
            chunk.clear();
        }
        self.active = 0;
    }
}

impl Default for ByteArena {
    fn default() -> Self {
        Self::with_chunk_size(DEFAULT_ARENA_CHUNK_BYTES)
    }
}

/// One interned term as seen from the `buckets` map: the dense id plus an
/// inline copy of the term's arena span.
///
/// The span is deliberately duplicated from `spans[id]` (P8 locality lever,
/// bd-e8h-w2-interner-arena-x9s38): the per-token hot path (`find_in_bucket`
/// → `matches`) verifies key bytes straight from the map entry, removing the
/// dependent `spans[id]` load — a random-access cache miss per repeated
/// token sitting on the longest load chain (map entry → span → arena bytes).
/// `spans` remains the id → span source of truth for the resolve APIs
/// (`composite_key`, `field_and_term`, `sorted_ids`).
///
/// INVARIANT (span-mirror): `entry.span == spans[entry.id as usize]` for
/// every entry reachable from `buckets`. Both are written exactly once,
/// together, in `intern_accounted`; spans are never mutated afterwards (the
/// arena is append-only between resets, and `reset` clears both containers).
#[derive(Debug, Clone, Copy)]
struct BucketEntry {
    id: u32,
    span: ArenaSpan,
}

/// Collision bucket: hash → interned entry/entries. The `Many` arm is
/// exercised only on 64-bit hash collisions (or by tests injecting a
/// degenerate hasher).
#[derive(Debug, Clone)]
enum Bucket {
    One(BucketEntry),
    Many(Vec<BucketEntry>),
}

pub(crate) const TERM_BUCKET_BYTES_ESTIMATE: usize = 40;

// Flush-accounting contract (byte-identity obligation): the estimate feeds
// `running_bytes_used` — the shard flush trigger — and delta.rs's seal
// check, so it must stay numerically identical across `Bucket` layout
// changes or segment boundaries (and therefore on-disk bytes) would drift.
// The niche layout keeps `Bucket` at 24 bytes with `BucketEntry` inline
// (16-byte payload beside the `Vec` niche), the same size as the pre-P8
// `One(u32) | Many(Vec<u32>)` shape. If this assert fires, do NOT relax it:
// keep the constant at 40 and re-derive flush parity evidence.
//
// The constant is pinned rather than derived so that 32-bit targets (wasm32),
// where `Bucket` is smaller, flush at the same boundaries and write the same
// bytes as 64-bit hosts. The layout witness below holds where it was measured.
#[cfg(target_pointer_width = "64")]
const _: () = assert!(8 + std::mem::size_of::<Bucket>() + 8 == TERM_BUCKET_BYTES_ESTIMATE);

/// Identity [`Hasher`] for the interner's `buckets` map.
///
/// INVARIANT (key-is-already-a-hash): every key of `buckets` is a finalized
/// 64-bit hash — the output of [`TermInterner::hash_parts`] (default: ahash
/// over the composite `(field_ord, term)` key). Its only producers are
/// `find`/`find_in_bucket`/`intern_accounted`, each of which computes the
/// key via `hash_parts` immediately before the map operation. Re-hashing
/// that u64 through the std map's `SipHash` was pure waste (~4.3% of the QG-2
/// quill ingest arm: `hash_one::<&u64>` + sip `Hasher::write`; P1 profile
/// card, bd-e8h-w2-u64-hasher-swap-vcfft).
///
/// Do NOT reuse this type for maps whose keys are not already uniformly
/// distributed hash outputs (sequential ids, pointers, lengths): identity
/// hashing such keys would degrade hashbrown's probe behavior. Under the
/// test-injected constant hasher every term collapses into one
/// `Bucket::Many` entry, so the degenerate path stays exercised. The map
/// hasher cannot affect on-disk bytes: TERMDICT order comes from
/// [`TermInterner::sorted_ids`] (a byte sort), and the only whole-map reads
/// (`bytes_reserved`, `clear`) are order-independent.
#[derive(Clone, Copy, Debug, Default)]
struct PrehashedKeyHasher(u64);

impl Hasher for PrehashedKeyHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write_u64(&mut self, key: u64) {
        self.0 = key;
    }

    fn write(&mut self, bytes: &[u8]) {
        // Only u64 keys (which use `write_u64`) are expected; fold any other
        // input so the hasher stays total rather than silently truncating.
        for &byte in bytes {
            self.0 = self.0.rotate_left(8) ^ u64::from(byte);
        }
    }
}

/// Per-shard composite-key term interner.
///
/// Keys are `(field_ord, term bytes)`, stored once in the arena as the
/// on-disk composite form (BE field prefix + term bytes). Ids are dense u32s
/// in first-insertion order.
///
/// The hasher is generic (default [`ahash::RandomState`] — in-memory only;
/// durable hashing elsewhere in Quill is xxh3 by contract, FSLX §2). Tests
/// inject a constant hasher to force every key through the `Many`
/// verification path.
#[derive(Debug)]
pub struct TermInterner<S: BuildHasher = ahash::RandomState> {
    arena: ByteArena,
    spans: Vec<ArenaSpan>,
    /// hash → term id(s), keyed by the ALREADY-FINALIZED `hash_parts` output,
    /// so the map hasher is the no-op [`PrehashedKeyHasher`] (see its
    /// key-is-already-a-hash invariant note).
    buckets: HashMap<u64, Bucket, BuildHasherDefault<PrehashedKeyHasher>>,
    hasher: S,
    /// Scratch buffer for composite-key assembly (reused, never shrunk).
    key_scratch: Vec<u8>,
    /// Running sum of every `intern_accounted` increment, so [`Self::bytes_used`]
    /// is O(1) instead of re-summing the arena chunks and every bucket per call
    /// (profile-directed, bd-w4j5: `should_flush` re-called `bytes_used` once per
    /// ingested document). Exactly equals the former recompute because each
    /// increment already accounts for the arena key, span, and bucket bytes.
    running_bytes_used: usize,
    /// Retained capacity of `Bucket::Many` collision-entry vectors.
    ///
    /// Maintaining this total at the two mutation sites keeps
    /// [`Self::bytes_reserved`] exact without scanning every distinct term
    /// after every ingested document.
    running_collision_bytes_reserved: usize,
}

impl<S: BuildHasher + Clone> Clone for TermInterner<S> {
    fn clone(&self) -> Self {
        let buckets = self.buckets.clone();
        // `Vec::clone` is allowed to choose a different capacity, so copy the
        // logical cache from the cloned collision vectors rather than from the
        // source interner.
        let running_collision_bytes_reserved =
            buckets.values().fold(0_usize, |reserved, bucket| {
                let bucket_reserved = match bucket {
                    Bucket::One(_) => 0,
                    Bucket::Many(entries) => entries
                        .capacity()
                        .saturating_mul(std::mem::size_of::<BucketEntry>()),
                };
                reserved.saturating_add(bucket_reserved)
            });
        Self {
            arena: self.arena.clone(),
            spans: self.spans.clone(),
            buckets,
            hasher: self.hasher.clone(),
            key_scratch: self.key_scratch.clone(),
            running_bytes_used: self.running_bytes_used,
            running_collision_bytes_reserved,
        }
    }
}

impl TermInterner<ahash::RandomState> {
    #[must_use]
    pub fn new() -> Self {
        Self::with_hasher(ahash::RandomState::new())
    }

    #[must_use]
    pub(crate) fn with_arena_chunk_size(arena_chunk_size: usize) -> Self {
        Self::with_hasher_and_arena_chunk_size(ahash::RandomState::new(), arena_chunk_size)
    }
}

impl Default for TermInterner<ahash::RandomState> {
    fn default() -> Self {
        Self::new()
    }
}

impl<S: BuildHasher> TermInterner<S> {
    #[must_use]
    pub fn with_hasher(hasher: S) -> Self {
        Self::with_hasher_and_arena_chunk_size(hasher, DEFAULT_ARENA_CHUNK_BYTES)
    }

    fn with_hasher_and_arena_chunk_size(hasher: S, arena_chunk_size: usize) -> Self {
        Self {
            arena: ByteArena::with_chunk_size(arena_chunk_size),
            spans: Vec::new(),
            buckets: HashMap::default(),
            hasher,
            key_scratch: Vec::with_capacity(64),
            running_bytes_used: 0,
            running_collision_bytes_reserved: 0,
        }
    }

    fn hash_parts(&self, field_ord: u16, term: &[u8]) -> u64 {
        let mut h = self.hasher.build_hasher();
        h.write(&field_ord.to_be_bytes());
        h.write(term);
        h.finish()
    }

    /// Verify a candidate's key bytes against `(field_ord, term)`.
    ///
    /// Takes the span (from the bucket entry's inline copy) rather than an
    /// id so the hit path never touches `spans` (see [`BucketEntry`]).
    fn matches(&self, span: ArenaSpan, field_ord: u16, term: &[u8]) -> bool {
        let key = self.arena.resolve(span);
        key.len() == FIELD_PREFIX_BYTES + term.len()
            && key[..FIELD_PREFIX_BYTES] == field_ord.to_be_bytes()
            && key[FIELD_PREFIX_BYTES..] == *term
    }

    fn find_in_bucket(&self, hash: u64, field_ord: u16, term: &[u8]) -> Option<u32> {
        match self.buckets.get(&hash)? {
            Bucket::One(entry) => self
                .matches(entry.span, field_ord, term)
                .then_some(entry.id),
            Bucket::Many(entries) => entries
                .iter()
                .find(|entry| self.matches(entry.span, field_ord, term))
                .map(|entry| entry.id),
        }
    }

    /// Find an existing composite term without mutating the interner.
    pub(crate) fn find(&self, field_ord: u16, term: &[u8]) -> Option<u32> {
        let hash = self.hash_parts(field_ord, term);
        self.find_in_bucket(hash, field_ord, term)
    }

    /// Intern `(field_ord, term)`, returning the dense local id.
    ///
    /// Hot path: existing terms cost one hash + one arena compare and perform
    /// zero allocations (the prefix and term bytes are hashed directly;
    /// composite-key scratch is populated only for a new term).
    ///
    /// # Panics
    /// Panics if the number of distinct terms exceeds `u32` — unreachable
    /// under the shard budget.
    pub fn intern(&mut self, field_ord: u16, term: &[u8]) -> u32 {
        self.intern_accounted(field_ord, term).0
    }

    /// Intern a term and return its exact increment to [`Self::bytes_used`].
    ///
    /// The delta segment uses the increment to keep its seal check O(1). The
    /// normal Scribe path needs only the dense id and uses [`Self::intern`].
    pub(crate) fn intern_accounted(&mut self, field_ord: u16, term: &[u8]) -> (u32, usize) {
        let hash = self.hash_parts(field_ord, term);
        if let Some(id) = self.find_in_bucket(hash, field_ord, term) {
            return (id, 0);
        }

        self.key_scratch.clear();
        self.key_scratch.extend_from_slice(&field_ord.to_be_bytes());
        self.key_scratch.extend_from_slice(term);

        // New term: copy the composite key into the arena, assign the next id.
        let span = self.arena.push(&self.key_scratch);
        let id = u32::try_from(self.spans.len()).expect("term id space exceeds u32");
        self.spans.push(span);
        // Written together with `spans` — the span-mirror invariant
        // (`entry.span == spans[entry.id]`, see [`BucketEntry`]) holds here
        // by construction and is never mutated afterwards.
        let entry = BucketEntry { id, span };
        // `bucket_bytes` (first tuple element) feeds `running_bytes_used`,
        // the shard flush trigger: its values are PINNED to the pre-P8
        // id-only increments (u32-based) as a byte-identity contract — the
        // real entry is larger, but changing these numbers would move flush
        // boundaries and thus on-disk segment bytes. The `reserved` deltas
        // (second element) are RSS diagnostics only and use the real
        // `BucketEntry` size.
        let (bucket_bytes, collision_reserved_delta) = match self.buckets.entry(hash) {
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert(Bucket::One(entry));
                (TERM_BUCKET_BYTES_ESTIMATE, 0)
            }
            std::collections::hash_map::Entry::Occupied(mut o) => match o.get_mut() {
                Bucket::One(existing) => {
                    let existing = *existing;
                    let entries = vec![existing, entry];
                    let reserved = entries
                        .capacity()
                        .saturating_mul(std::mem::size_of::<BucketEntry>());
                    *o.get_mut() = Bucket::Many(entries);
                    (2 * std::mem::size_of::<u32>(), reserved)
                }
                Bucket::Many(entries) => {
                    let capacity_before = entries.capacity();
                    entries.push(entry);
                    let reserved_delta = entries
                        .capacity()
                        .saturating_sub(capacity_before)
                        .saturating_mul(std::mem::size_of::<BucketEntry>());
                    (std::mem::size_of::<u32>(), reserved_delta)
                }
            },
        };
        self.running_collision_bytes_reserved = self
            .running_collision_bytes_reserved
            .saturating_add(collision_reserved_delta);
        let added_bytes = FIELD_PREFIX_BYTES
            .saturating_add(term.len())
            .saturating_add(std::mem::size_of::<ArenaSpan>())
            .saturating_add(bucket_bytes);
        self.running_bytes_used = self.running_bytes_used.saturating_add(added_bytes);
        (id, added_bytes)
    }

    /// Number of distinct interned terms.
    #[must_use]
    pub fn len(&self) -> usize {
        self.spans.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.spans.is_empty()
    }

    /// Resolve an id to its composite key (BE field prefix + term bytes).
    ///
    /// # Panics
    /// Panics on an id not produced by this interner instance.
    #[must_use]
    pub fn composite_key(&self, id: u32) -> &[u8] {
        self.arena.resolve(self.spans[id as usize])
    }

    /// Resolve an id to `(field_ord, term bytes)`.
    ///
    /// # Panics
    /// Panics on an id not produced by this interner instance.
    #[must_use]
    pub fn field_and_term(&self, id: u32) -> (u16, &[u8]) {
        let key = self.composite_key(id);
        let field = u16::from_be_bytes([key[0], key[1]]);
        (field, &key[FIELD_PREFIX_BYTES..])
    }

    /// Ids sorted by composite key bytes — exactly the on-disk TERMDICT order
    /// (FSLX §5.1: the BE field prefix makes byte order equal (field, term)
    /// order). Used by flushes and immutable snapshot caches to materialize
    /// canonical term order. Large buckets use an in-place MSD radix
    /// partition so shared prefixes are inspected once per byte instead of by
    /// every comparison; small buckets finish with the comparison sorter to
    /// avoid clearing a 257-way histogram for a handful of ids.
    ///
    /// # Panics
    /// Panics if the id space exceeds `u32` (unreachable; see [`Self::intern`]).
    #[must_use]
    pub fn sorted_ids(&self) -> Vec<u32> {
        #[cfg(test)]
        SORTED_IDS_CALLS.with(|calls| calls.set(calls.get().saturating_add(1)));
        let mut ids: Vec<u32> =
            (0..u32::try_from(self.spans.len()).expect("term id space exceeds u32")).collect();
        self.sort_ids_msd(&mut ids);
        ids
    }

    fn sort_ids_msd(&self, ids: &mut [u32]) {
        const RADIX: usize = 257;
        const SMALL_BUCKET: usize = 24;

        if ids.len() < 2 {
            return;
        }

        let mut pending = Vec::with_capacity(64);
        pending.push((0_usize, ids.len(), 0_usize));
        let mut counts = [0_usize; RADIX];
        let mut starts = [0_usize; RADIX];
        let mut next = [0_usize; RADIX];

        while let Some((lo, hi, depth)) = pending.pop() {
            if hi - lo <= SMALL_BUCKET {
                ids[lo..hi]
                    .sort_unstable_by(|a, b| self.composite_key(*a).cmp(self.composite_key(*b)));
                continue;
            }

            counts.fill(0);
            for &id in &ids[lo..hi] {
                let digit = self
                    .composite_key(id)
                    .get(depth)
                    .map_or(0, |byte| usize::from(*byte) + 1);
                counts[digit] += 1;
            }

            let mut cursor = lo;
            for bucket in 0..RADIX {
                starts[bucket] = cursor;
                next[bucket] = cursor;
                cursor += counts[bucket];
            }
            debug_assert_eq!(cursor, hi);

            // American-flag partitioning: every swap fills one destination
            // slot, so the pass is linear and needs no second id array.
            for bucket in 0..RADIX {
                let end = starts[bucket] + counts[bucket];
                while next[bucket] < end {
                    let source = next[bucket];
                    let id = ids[source];
                    let destination_bucket = self
                        .composite_key(id)
                        .get(depth)
                        .map_or(0, |byte| usize::from(*byte) + 1);
                    if destination_bucket == bucket {
                        next[bucket] += 1;
                    } else {
                        let destination = next[destination_bucket];
                        debug_assert!(
                            destination < starts[destination_bucket] + counts[destination_bucket]
                        );
                        ids.swap(source, destination);
                        next[destination_bucket] += 1;
                    }
                }
            }

            // Bucket zero is the end-of-key sentinel and is already final.
            // Push in reverse so low-byte buckets are processed first, keeping
            // the traversal deterministic even though the partition is not.
            for bucket in (1..RADIX).rev() {
                if counts[bucket] > 1 {
                    pending.push((starts[bucket], starts[bucket] + counts[bucket], depth + 1));
                }
            }
        }
    }

    /// Approximate live bytes held, for the shard flush trigger.
    ///
    /// This deliberately uses lengths rather than capacities: reset retains
    /// allocations for reuse, and counting those retained capacities as live
    /// would make every post-flush document immediately flush again. Use
    /// [`Self::bytes_reserved`] for RSS diagnostics.
    #[must_use]
    pub fn bytes_used(&self) -> usize {
        self.running_bytes_used
    }

    /// Complete retained interner allocation for RSS/reuse diagnostics.
    #[must_use]
    pub fn bytes_reserved(&self) -> usize {
        self.arena
            .bytes_reserved()
            .saturating_add(
                self.spans
                    .capacity()
                    .saturating_mul(std::mem::size_of::<ArenaSpan>()),
            )
            .saturating_add(
                self.buckets
                    .capacity()
                    .saturating_mul(TERM_BUCKET_BYTES_ESTIMATE),
            )
            .saturating_add(self.key_scratch.capacity())
            .saturating_add(self.running_collision_bytes_reserved)
    }

    /// Reset for the next flush cycle: clears terms, retains arena chunk and
    /// container capacity (steady-state cycles allocate nothing).
    pub fn reset(&mut self) {
        self.arena.reset();
        self.spans.clear();
        self.buckets.clear();
        self.key_scratch.clear();
        self.running_bytes_used = 0;
        self.running_collision_bytes_reserved = 0;
    }

    /// Arena diagnostics for flush-cycle tracing:
    /// `(bytes_used, bytes_reserved, chunk_count)`.
    #[must_use]
    pub fn arena_stats(&self) -> (usize, usize, usize) {
        (
            self.arena.bytes_used(),
            self.arena.bytes_reserved(),
            self.arena.chunk_count(),
        )
    }
}

/// One indexed string value supplied for a document.
///
/// Values may name only [`FieldKind::Keyword`] or [`FieldKind::Text`] fields.
/// Omitted indexed string fields receive a zero document length and fieldnorm.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndexedFieldValue<'a> {
    /// Stable schema field ordinal.
    pub field_ord: u16,
    /// Borrowed source text.
    pub text: &'a str,
}

impl<'a> IndexedFieldValue<'a> {
    /// Construct a borrowed indexed field value.
    #[must_use]
    pub const fn new(field_ord: u16, text: &'a str) -> Self {
        Self { field_ord, text }
    }
}

/// One opaque stored-field value supplied for a document.
///
/// Values are retained byte-for-byte for FSLX STOREDMETA. Indexed string
/// fields marked `stored` normally derive these bytes directly from their
/// [`IndexedFieldValue`]; this explicit form supplies stored-only and numeric
/// fields, or a stored indexed field that is intentionally not indexed for one
/// document.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StoredFieldValue<'a> {
    /// Stable schema field ordinal.
    pub field_ord: u16,
    /// Borrowed opaque bytes.
    pub bytes: &'a [u8],
}

impl<'a> StoredFieldValue<'a> {
    /// Construct a borrowed stored-field value.
    #[must_use]
    pub const fn new(field_ord: u16, bytes: &'a [u8]) -> Self {
        Self { field_ord, bytes }
    }
}

/// One schema-typed indexed-or-fast numeric value supplied for a document.
///
/// Numeric values are retained in a dedicated typed column for NUMERIC. When
/// the descriptor also sets `stored=true`, Scribe writes the same canonical
/// eight little-endian bytes into STOREDMETA automatically.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndexedNumericValue {
    /// Stable schema field ordinal.
    pub field_ord: u16,
    /// Signed or unsigned value matching the field descriptor.
    pub value: NumericValue,
}

impl IndexedNumericValue {
    /// Construct one signed indexed value.
    #[must_use]
    pub const fn i64(field_ord: u16, value: i64) -> Self {
        Self {
            field_ord,
            value: NumericValue::I64(value),
        }
    }

    /// Construct one unsigned indexed value.
    #[must_use]
    pub const fn u64(field_ord: u16, value: u64) -> Self {
        Self {
            field_ord,
            value: NumericValue::U64(value),
        }
    }
}

/// Typed validation failures from [`ColumnarAccumulator::add_document`].
#[derive(Debug, Clone, Error, PartialEq, Eq)]
pub enum AccumulatorError {
    /// A lease-relative ordinal cannot name a document in another lease.
    #[error(
        "document ordinal {doc_ord} is outside the lease-relative range 0..{DOC_ORDS_PER_LEASE}"
    )]
    DocumentOutsideLease {
        /// Rejected lease-relative ordinal.
        doc_ord: u32,
    },
    /// Document ordinals must ascend within one shard lease.
    #[error("document ordinal {current} is not greater than prior ordinal {previous}")]
    OutOfOrderDocument {
        /// Last completed document ordinal.
        previous: u32,
        /// Rejected ordinal.
        current: u32,
    },
    /// More documents were supplied than the public u32 counter can express.
    #[error("columnar accumulator document count exceeds u32")]
    TooManyDocuments,
    /// A value named no field in the validated dense descriptor.
    #[error("unknown schema field ordinal {field_ord}")]
    UnknownField {
        /// Rejected field ordinal.
        field_ord: u16,
    },
    /// A document supplied the same indexed field more than once.
    #[error("document {doc_ord} supplies field {field_ord} more than once")]
    DuplicateField {
        /// Current shard-relative document ordinal.
        doc_ord: u32,
        /// Repeated field ordinal.
        field_ord: u16,
    },
    /// A string value named a numeric or stored-only field.
    #[error("field {field_ord} ({field_name}) is not an indexed string field")]
    NonStringField {
        /// Rejected field ordinal.
        field_ord: u16,
        /// Stable schema field name.
        field_name: &'static str,
    },
    /// A typed numeric value named a string or stored-only field.
    #[error("field {field_ord} ({field_name}) is not numeric")]
    NonNumericField {
        /// Rejected field ordinal.
        field_ord: u16,
        /// Stable schema field name.
        field_name: &'static str,
    },
    /// A typed numeric value named a field with no NUMERIC column.
    #[error("numeric field {field_ord} ({field_name}) is neither indexed nor fast")]
    NonIndexedNumericField {
        /// Rejected field ordinal.
        field_ord: u16,
        /// Stable schema field name.
        field_name: &'static str,
    },
    /// An in-memory numeric tag disagreed with the schema descriptor.
    #[error("numeric field {field_ord} ({field_name}) expects {expected}, got {actual}")]
    NumericTypeMismatch {
        /// Rejected field ordinal.
        field_ord: u16,
        /// Stable schema field name.
        field_name: &'static str,
        /// Schema type name.
        expected: &'static str,
        /// Supplied type name.
        actual: &'static str,
    },
    /// Opaque bytes used as a numeric value must be exactly one scalar wide.
    #[error(
        "numeric field {field_ord} ({field_name}) has {actual} stored bytes, expected {expected}"
    )]
    InvalidNumericBytes {
        /// Rejected field ordinal.
        field_ord: u16,
        /// Stable schema field name.
        field_name: &'static str,
        /// Required byte width.
        expected: usize,
        /// Supplied byte width.
        actual: usize,
    },
    /// The schema requested an analyzer that has not landed in Scribe yet.
    #[error("field {field_ord} ({field_name}) requires unsupported analyzer {analyzer:?}")]
    UnsupportedAnalyzer {
        /// Rejected field ordinal.
        field_ord: u16,
        /// Stable schema field name.
        field_name: &'static str,
        /// Requested schema pipeline.
        analyzer: AnalyzerKind,
    },
    /// Source length exceeded the u32 position proof used by the accumulator.
    #[error("field {field_ord} source is {bytes} bytes and exceeds the u32 position domain")]
    SourceTooLarge {
        /// Rejected field ordinal.
        field_ord: u16,
        /// Source byte length.
        bytes: usize,
    },
    /// A value named a field whose descriptor does not store original bytes.
    #[error("field {field_ord} ({field_name}) is not stored")]
    NonStoredField {
        /// Rejected field ordinal.
        field_ord: u16,
        /// Stable schema field name.
        field_name: &'static str,
    },
    /// One stored value cannot be represented by the durable u32 offsets.
    #[error("stored field {field_ord} value is {bytes} bytes and exceeds the u32 offset domain")]
    StoredValueTooLarge {
        /// Rejected field ordinal.
        field_ord: u16,
        /// Rejected byte length.
        bytes: usize,
    },
    /// Appending a value would make one field blob exceed the durable u32 domain.
    #[error(
        "stored field {field_ord} blob cannot append {appended} bytes to its current {current} bytes"
    )]
    StoredBlobTooLarge {
        /// Rejected field ordinal.
        field_ord: u16,
        /// Current accumulated blob length.
        current: usize,
        /// Candidate value length.
        appended: usize,
    },
}

/// Completion report for one atomically accumulated document.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DocumentAccumulation {
    /// Admitted indexed token occurrences across all supplied fields.
    pub admitted_tokens: u64,
    /// Tokens dropped by the global 65,530-byte admission rule.
    pub oversized_tokens: u64,
    /// Complete retained accumulator footprint after the document.
    pub bytes_reserved: usize,
    /// Live logical accumulator footprint after the document.
    pub bytes_used: usize,
}

/// Per-field structure-of-arrays token and document-length columns.
///
/// `term_ids`, `doc_ords`, and (when present) `positions` are parallel. The
/// document-length and fieldnorm columns align with
/// [`ColumnarAccumulator::document_ords`] rather than with token rows.
#[derive(Debug)]
pub struct FieldTokenColumns {
    field_ord: u16,
    term_ids: Vec<u32>,
    doc_ords: Vec<u32>,
    positions: Option<Vec<u32>>,
    document_lengths: Vec<u32>,
    fieldnorm_ids: Vec<u8>,
    total_tokens: u64,
}

impl FieldTokenColumns {
    fn new(field_ord: u16, positions: bool) -> Self {
        Self {
            field_ord,
            term_ids: Vec::new(),
            doc_ords: Vec::new(),
            positions: positions.then(Vec::new),
            document_lengths: Vec::new(),
            fieldnorm_ids: Vec::new(),
            total_tokens: 0,
        }
    }

    /// Stable schema field ordinal represented by these columns.
    #[must_use]
    pub const fn field_ord(&self) -> u16 {
        self.field_ord
    }

    /// Local composite term IDs in document/token order.
    #[must_use]
    pub fn term_ids(&self) -> &[u32] {
        &self.term_ids
    }

    /// Shard-lease-relative document ordinals parallel to [`Self::term_ids`].
    #[must_use]
    pub fn doc_ords(&self) -> &[u32] {
        &self.doc_ords
    }

    /// Positions parallel to token rows, or `None` when the schema does not
    /// persist positions for this field.
    #[must_use]
    pub fn positions(&self) -> Option<&[u32]> {
        self.positions.as_deref()
    }

    /// Exact admitted token count for each completed document.
    #[must_use]
    pub fn document_lengths(&self) -> &[u32] {
        &self.document_lengths
    }

    /// Tantivy-compatible quantized fieldnorm for each completed document.
    #[must_use]
    pub fn fieldnorm_ids(&self) -> &[u8] {
        &self.fieldnorm_ids
    }

    /// Exact token total used by FSLX STATS/avgdl.
    #[must_use]
    pub const fn total_tokens(&self) -> u64 {
        self.total_tokens
    }

    /// Number of admitted token triples for this field.
    #[must_use]
    pub fn len(&self) -> usize {
        self.term_ids.len()
    }

    /// Whether this field has no token triples.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.term_ids.is_empty()
    }

    fn append_token(&mut self, term_id: u32, doc_ord: u32, position: u32) {
        self.term_ids.push(term_id);
        self.doc_ords.push(doc_ord);
        if let Some(positions) = &mut self.positions {
            positions.push(position);
        }
    }

    fn begin_document(&mut self) {
        self.document_lengths.push(0);
        self.fieldnorm_ids.push(fieldnorm_to_id(0));
    }

    fn finish_document_field(&mut self, length: u32) {
        let raw = self
            .document_lengths
            .last_mut()
            .expect("begin_document creates the document-length slot");
        *raw = length;
        let fieldnorm = self
            .fieldnorm_ids
            .last_mut()
            .expect("begin_document creates the fieldnorm slot");
        *fieldnorm = fieldnorm_to_id(length);
        self.total_tokens += u64::from(length);
    }

    fn bytes_reserved(&self) -> usize {
        let u32_bytes = std::mem::size_of::<u32>();
        self.term_ids
            .capacity()
            .saturating_mul(u32_bytes)
            .saturating_add(self.doc_ords.capacity().saturating_mul(u32_bytes))
            .saturating_add(self.positions.as_ref().map_or(0, |positions| {
                positions.capacity().saturating_mul(u32_bytes)
            }))
            .saturating_add(self.document_lengths.capacity().saturating_mul(u32_bytes))
            .saturating_add(self.fieldnorm_ids.capacity())
    }

    fn bytes_used(&self) -> usize {
        let u32_bytes = std::mem::size_of::<u32>();
        self.term_ids
            .len()
            .saturating_mul(u32_bytes)
            .saturating_add(self.doc_ords.len().saturating_mul(u32_bytes))
            .saturating_add(
                self.positions
                    .as_ref()
                    .map_or(0, |positions| positions.len().saturating_mul(u32_bytes)),
            )
            .saturating_add(self.document_lengths.len().saturating_mul(u32_bytes))
            .saturating_add(self.fieldnorm_ids.len())
    }

    fn reset(&mut self) {
        self.term_ids.clear();
        self.doc_ords.clear();
        if let Some(positions) = &mut self.positions {
            positions.clear();
        }
        self.document_lengths.clear();
        self.fieldnorm_ids.clear();
        self.total_tokens = 0;
    }
}

/// One schema-ordered column of opaque stored values.
///
/// Offsets align with completed documents rather than lease ordinals. A
/// separate presence byte preserves the distinction between an absent value
/// and a present empty byte string; the FSLX writer packs those bytes into the
/// STOREDMETA presence bitmap.
#[derive(Debug)]
pub struct StoredFieldColumns {
    field_ord: u16,
    offsets: Vec<u32>,
    present: Vec<u8>,
    blob: Vec<u8>,
}

impl StoredFieldColumns {
    fn new(field_ord: u16) -> Self {
        Self {
            field_ord,
            offsets: vec![0],
            present: Vec::new(),
            blob: Vec::new(),
        }
    }

    /// Stable schema field ordinal.
    #[must_use]
    pub const fn field_ord(&self) -> u16 {
        self.field_ord
    }

    /// Number of completed documents represented by this column.
    #[must_use]
    pub fn document_count(&self) -> usize {
        self.present.len()
    }

    /// Monotone blob offsets, with exactly `document_count + 1` entries.
    #[must_use]
    pub fn offsets(&self) -> &[u32] {
        &self.offsets
    }

    /// One canonical `0`/`1` presence byte per completed document.
    #[must_use]
    pub fn presence(&self) -> &[u8] {
        &self.present
    }

    /// Concatenated opaque value bytes.
    #[must_use]
    pub fn blob(&self) -> &[u8] {
        &self.blob
    }

    /// Borrow one value by completed-document index.
    ///
    /// `None` means the document index is out of range or the field was
    /// absent. `Some(&[])` is a present empty value.
    #[must_use]
    pub fn value(&self, document_index: usize) -> Option<&[u8]> {
        if self.present.get(document_index).copied()? == 0 {
            return None;
        }
        let start = usize::try_from(*self.offsets.get(document_index)?).ok()?;
        let end = usize::try_from(*self.offsets.get(document_index + 1)?).ok()?;
        self.blob.get(start..end)
    }

    fn can_append_len(&self, value_len: Option<usize>) -> bool {
        value_len.is_none_or(|bytes| {
            self.blob
                .len()
                .checked_add(bytes)
                .is_some_and(|len| u32::try_from(len).is_ok())
        })
    }

    fn append_document(&mut self, value: Option<&[u8]>) {
        self.present.push(u8::from(value.is_some()));
        if let Some(bytes) = value {
            self.blob.extend_from_slice(bytes);
        }
        self.offsets.push(
            u32::try_from(self.blob.len())
                .expect("stored blob append was validated before accumulator mutation"),
        );
    }

    fn bytes_reserved(&self) -> usize {
        self.offsets
            .capacity()
            .saturating_mul(std::mem::size_of::<u32>())
            .saturating_add(self.present.capacity())
            .saturating_add(self.blob.capacity())
    }

    fn bytes_used(&self) -> usize {
        self.offsets
            .len()
            .saturating_mul(std::mem::size_of::<u32>())
            .saturating_add(self.present.len())
            .saturating_add(self.blob.len())
    }

    fn reset(&mut self) {
        self.offsets.clear();
        self.offsets.push(0);
        self.present.clear();
        self.blob.clear();
    }
}

/// One schema-ordered indexed-or-fast numeric column.
///
/// Values align with completed documents, not sparse lease ordinals. `None`
/// represents an absent optional value or a segment-range hole introduced when
/// Scribe seals sparse local ordinals.
#[derive(Debug)]
pub struct NumericFieldColumns {
    field_ord: u16,
    values: Vec<Option<NumericValue>>,
}

impl NumericFieldColumns {
    fn new(field_ord: u16) -> Self {
        Self {
            field_ord,
            values: Vec::new(),
        }
    }

    /// Stable schema field ordinal.
    #[must_use]
    pub const fn field_ord(&self) -> u16 {
        self.field_ord
    }

    /// One optional typed value per completed document.
    #[must_use]
    pub fn values(&self) -> &[Option<NumericValue>] {
        &self.values
    }

    fn append_document(&mut self, value: Option<NumericValue>) {
        self.values.push(value);
    }

    fn bytes_reserved(&self) -> usize {
        self.values
            .capacity()
            .saturating_mul(std::mem::size_of::<Option<NumericValue>>())
    }

    fn bytes_used(&self) -> usize {
        self.values
            .len()
            .saturating_mul(std::mem::size_of::<Option<NumericValue>>())
    }

    fn reset(&mut self) {
        self.values.clear();
    }
}

/// Schema-driven shard-local columnar token accumulator.
///
/// A complete document is validated before any column is changed. Indexed
/// fields are then processed in schema order (not caller order), making local
/// term-ID assignment deterministic. The supplied `doc_ord` remains relative
/// to its Keeper lease until the flush/seal stage rebases it.
#[derive(Debug)]
pub struct ColumnarAccumulator<A = CompiledAnalyzerFamily> {
    schema: SchemaDescriptor,
    terms: TermInterner,
    fields: Vec<FieldTokenColumns>,
    numeric_fields: Vec<NumericFieldColumns>,
    stored_fields: Vec<StoredFieldColumns>,
    document_ords: Vec<u32>,
    seen_fields: Vec<bool>,
    last_doc_ord: Option<u32>,
    analyzer: A,
}

impl ColumnarAccumulator<CompiledAnalyzerFamily> {
    /// Create an empty accumulator for a validated compile-time schema.
    ///
    /// # Errors
    ///
    /// Returns [`QuillError::InvalidDescriptor`] when `schema` violates the
    /// dense-ID and field-shape invariants, or [`QuillError::Resource`] when
    /// the default family does not implement every requested analyzer.
    pub fn new(schema: SchemaDescriptor) -> Result<Self, QuillError> {
        Self::with_analyzer(schema, CompiledAnalyzerFamily::default())
    }

    /// Create an empty accumulator whose term arena is sized for one bounded
    /// shared-nothing worker rather than the scalar one-mebibyte default.
    ///
    /// Logical accounting and flush boundaries are independent of arena
    /// capacity. This constructor lets the caller share scalar arena slack
    /// across a wide parallel generation, subject to `ByteArena`'s 4 KiB
    /// per-arena floor.
    pub(crate) fn with_arena_chunk_size(
        schema: SchemaDescriptor,
        arena_chunk_size: usize,
    ) -> Result<Self, QuillError> {
        Self::with_analyzer_and_arena_chunk_size(
            schema,
            CompiledAnalyzerFamily::default(),
            arena_chunk_size,
        )
    }
}

impl<A: TokenAnalyzer> ColumnarAccumulator<A> {
    /// Create an empty accumulator with an injected analyzer implementation.
    ///
    /// This is the stable scalar/SIMD swap seam. One family may advertise
    /// several [`AnalyzerKind`] values, and implementations of a given kind
    /// must emit the same token stream. A schema field requesting a missing
    /// kind is rejected atomically at construction.
    ///
    /// # Errors
    ///
    /// Returns [`QuillError::InvalidDescriptor`] when `schema` violates the
    /// dense-ID and field-shape invariants, or [`QuillError::Resource`] when
    /// the injected family does not implement every requested analyzer.
    pub fn with_analyzer(schema: SchemaDescriptor, analyzer: A) -> Result<Self, QuillError> {
        Self::with_analyzer_and_arena_chunk_size(schema, analyzer, DEFAULT_ARENA_CHUNK_BYTES)
    }

    fn with_analyzer_and_arena_chunk_size(
        schema: SchemaDescriptor,
        analyzer: A,
        arena_chunk_size: usize,
    ) -> Result<Self, QuillError> {
        schema.validate()?;
        if let Some((field, requested)) = schema.fields.iter().find_map(|field| {
            let FieldKind::Text {
                analyzer: requested,
                ..
            } = field.kind
            else {
                return None;
            };
            (!analyzer.supports(requested)).then_some((field, requested))
        }) {
            return Err(QuillError::Resource {
                resource: "analyzer pipeline",
                detail: format!(
                    "field {} ({}) requests unavailable analyzer {requested:?}",
                    field.id, field.name
                ),
            });
        }
        let fields = schema
            .fields
            .iter()
            .filter_map(|field| match field.kind {
                FieldKind::Keyword => Some(FieldTokenColumns::new(field.id, false)),
                FieldKind::Text { positions, .. } => {
                    Some(FieldTokenColumns::new(field.id, positions))
                }
                FieldKind::StoredOnly | FieldKind::I64 { .. } | FieldKind::U64 { .. } => None,
            })
            .collect();
        let numeric_fields = schema
            .fields
            .iter()
            .filter_map(|field| match field.kind {
                kind if kind.has_numeric_column() => Some(NumericFieldColumns::new(field.id)),
                _ => None,
            })
            .collect();
        let stored_fields = schema
            .fields
            .iter()
            .filter(|field| field.stored)
            .map(|field| StoredFieldColumns::new(field.id))
            .collect();
        Ok(Self {
            schema,
            terms: TermInterner::with_arena_chunk_size(arena_chunk_size),
            fields,
            numeric_fields,
            stored_fields,
            document_ords: Vec::new(),
            seen_fields: vec![false; schema.fields.len()],
            last_doc_ord: None,
            analyzer,
        })
    }

    /// Add one complete document.
    ///
    /// `values` may be in any order; Scribe processes them in schema order.
    /// Missing indexed string fields receive length/norm zero. A keyword uses
    /// raw exact bytes and emits one token even when empty. Analyzed text uses
    /// the descriptor's analyzer and the global term admission rule.
    ///
    /// # Errors
    ///
    /// Returns a typed validation error before mutating any column when the
    /// document ordinal, field set, field kind, analyzer, or source-size proof
    /// is invalid.
    pub fn add_document(
        &mut self,
        doc_ord: u32,
        values: &[IndexedFieldValue<'_>],
    ) -> Result<DocumentAccumulation, AccumulatorError> {
        self.add_document_with_values(doc_ord, values, &[], &[])
    }

    /// Add one complete document with explicit opaque stored values.
    ///
    /// Indexed string values whose descriptors set `stored=true` are retained
    /// automatically. `stored_values` supplies stored-only/numeric fields, or
    /// a stored indexed field omitted from `values`. Naming the same field in
    /// both slices is rejected rather than admitting divergent indexed and
    /// stored bytes.
    ///
    /// # Errors
    ///
    /// Returns a typed validation error before mutating any column when the
    /// document ordinal, either field set, field shape, analyzer, source-size
    /// proof, or durable stored-blob bound is invalid.
    pub fn add_document_with_stored(
        &mut self,
        doc_ord: u32,
        values: &[IndexedFieldValue<'_>],
        stored_values: &[StoredFieldValue<'_>],
    ) -> Result<DocumentAccumulation, AccumulatorError> {
        self.add_document_with_values(doc_ord, values, &[], stored_values)
    }

    /// Add one complete document with typed indexed-or-fast numeric values.
    ///
    /// Numeric fields marked `stored` automatically retain the exact canonical
    /// little-endian scalar bytes. Missing numeric fields remain absent.
    ///
    /// # Errors
    ///
    /// Returns a typed validation error before mutating any column when the
    /// document ordinal, field set, numeric type, analyzer, or durable bounds
    /// are invalid.
    pub fn add_document_with_numeric(
        &mut self,
        doc_ord: u32,
        values: &[IndexedFieldValue<'_>],
        numeric_values: &[IndexedNumericValue],
    ) -> Result<DocumentAccumulation, AccumulatorError> {
        self.add_document_with_values(doc_ord, values, numeric_values, &[])
    }

    /// Add one complete document with typed numeric and opaque stored values.
    ///
    /// A field may appear in only one input slice. For a stored
    /// indexed-or-fast numeric field, prefer `numeric_values`: Scribe derives
    /// its canonical stored bytes automatically. `stored_values` remains
    /// accepted for such a field when the bytes are exactly one schema-typed
    /// little-endian scalar.
    ///
    /// # Errors
    ///
    /// Returns a typed validation error before mutating any column when the
    /// document ordinal, any field set, numeric type/width, analyzer, source
    /// size, or durable stored-blob bound is invalid.
    pub fn add_document_with_values(
        &mut self,
        doc_ord: u32,
        values: &[IndexedFieldValue<'_>],
        numeric_values: &[IndexedNumericValue],
        stored_values: &[StoredFieldValue<'_>],
    ) -> Result<DocumentAccumulation, AccumulatorError> {
        let accumulate_span = tracing::info_span!(
            target: crate::tracing_conventions::TARGET,
            crate::tracing_conventions::SCRIBE_ACCUMULATE,
            phase = "accumulate",
            doc_count = self.document_ords.len(),
            doc_ord,
            result_count = tracing::field::Empty,
            admitted_tokens = tracing::field::Empty,
            oversized_tokens = tracing::field::Empty,
            token_count = tracing::field::Empty,
            arena_bytes_used_high_water = tracing::field::Empty,
            arena_bytes_reserved_high_water = tracing::field::Empty,
            duration_us = tracing::field::Empty,
        );
        let _accumulate_timer = crate::tracing_conventions::StageTimer::new(&accumulate_span);
        let _accumulate_entered = accumulate_span.enter();
        if doc_ord >= DOC_ORDS_PER_LEASE {
            return Err(AccumulatorError::DocumentOutsideLease { doc_ord });
        }
        if let Some(previous) = self.last_doc_ord
            && doc_ord <= previous
        {
            return Err(AccumulatorError::OutOfOrderDocument {
                previous,
                current: doc_ord,
            });
        }
        if self.document_ords.len() == u32::MAX as usize {
            return Err(AccumulatorError::TooManyDocuments);
        }

        self.validate_document_values(doc_ord, values, numeric_values, stored_values)?;

        for field in &self.stored_fields {
            let value_len = stored_values
                .iter()
                .find(|value| value.field_ord == field.field_ord)
                .map(|value| value.bytes.len())
                .or_else(|| {
                    values
                        .iter()
                        .find(|value| value.field_ord == field.field_ord)
                        .map(|value| value.text.len())
                })
                .or_else(|| {
                    numeric_values
                        .iter()
                        .find(|value| value.field_ord == field.field_ord)
                        .map(|_| std::mem::size_of::<u64>())
                });
            if !field.can_append_len(value_len) {
                return Err(AccumulatorError::StoredBlobTooLarge {
                    field_ord: field.field_ord,
                    current: field.blob.len(),
                    appended: value_len.unwrap_or(0),
                });
            }
        }

        for field in &mut self.fields {
            field.begin_document();
        }

        let mut admitted_tokens = 0_u64;
        let mut oversized_tokens = 0_u64;
        for field_index in 0..self.fields.len() {
            let field_ord = self.fields[field_index].field_ord;
            let Some(value) = values.iter().find(|value| value.field_ord == field_ord) else {
                continue;
            };
            let descriptor = self.schema.fields[usize::from(field_ord)];
            let (length, dropped) = match descriptor.kind {
                FieldKind::Keyword => {
                    if value.text.len() > MAX_TERM_BYTES {
                        tracing::warn!(
                            field_ord,
                            token_bytes = value.text.len(),
                            max_token_bytes = MAX_TERM_BYTES,
                            "Quill dropped an oversized keyword token"
                        );
                        (0, 1)
                    } else {
                        let term_id = self.terms.intern(field_ord, value.text.as_bytes());
                        self.fields[field_index].append_token(term_id, doc_ord, 0);
                        (1, 0)
                    }
                }
                FieldKind::Text { analyzer, .. } => {
                    debug_assert!(self.analyzer.supports(analyzer));
                    let terms = &mut self.terms;
                    let column = &mut self.fields[field_index];
                    let report = {
                        let tokenize_span = tracing::info_span!(
                            target: crate::tracing_conventions::TARGET,
                            crate::tracing_conventions::SCRIBE_TOKENIZE,
                            phase = "tokenize",
                            field_ord,
                            source_bytes = value.text.len(),
                            result_count = tracing::field::Empty,
                            oversized_tokens = tracing::field::Empty,
                            analyzer_bytes_reserved = tracing::field::Empty,
                            duration_us = tracing::field::Empty,
                        );
                        let _tokenize_timer =
                            crate::tracing_conventions::StageTimer::new(&tokenize_span);
                        let _tokenize_entered = tokenize_span.enter();
                        let report = analyze_admitted_borrowed(
                            &mut self.analyzer,
                            analyzer,
                            value.text,
                            &mut |token| {
                                let term_id = terms.intern(field_ord, token.text.as_bytes());
                                column.append_token(term_id, doc_ord, token.position);
                            },
                        )
                        .expect("document validation checked analyzer-family support");
                        tokenize_span.record(
                            "result_count",
                            u64::try_from(report.admitted_tokens).unwrap_or(u64::MAX),
                        );
                        tokenize_span.record(
                            "oversized_tokens",
                            u64::try_from(report.oversized_tokens).unwrap_or(u64::MAX),
                        );
                        tokenize_span.record(
                            "analyzer_bytes_reserved",
                            u64::try_from(self.analyzer.bytes_reserved()).unwrap_or(u64::MAX),
                        );
                        report
                    };
                    (
                        u32::try_from(report.admitted_tokens)
                            .expect("validated source length bounds admitted token count to u32"),
                        u64::try_from(report.oversized_tokens)
                            .expect("token count always fits u64"),
                    )
                }
                FieldKind::StoredOnly | FieldKind::I64 { .. } | FieldKind::U64 { .. } => {
                    unreachable!("constructor excludes non-string fields from token columns")
                }
            };
            self.fields[field_index].finish_document_field(length);
            admitted_tokens += u64::from(length);
            oversized_tokens += dropped;
        }

        let schema_fields = self.schema.fields;
        for field in &mut self.numeric_fields {
            let value = numeric_values
                .iter()
                .find(|value| value.field_ord == field.field_ord)
                .map(|value| value.value)
                .or_else(|| {
                    stored_values
                        .iter()
                        .find(|value| value.field_ord == field.field_ord)
                        .and_then(|value| {
                            numeric_value_from_le_bytes(
                                schema_fields[usize::from(field.field_ord)].kind,
                                value.bytes,
                            )
                        })
                });
            field.append_document(value);
        }

        for field in &mut self.stored_fields {
            if let Some(value) = numeric_values
                .iter()
                .find(|value| value.field_ord == field.field_ord)
            {
                let bytes = value.value.to_le_bytes();
                field.append_document(Some(&bytes));
                continue;
            }
            let value = stored_values
                .iter()
                .find(|value| value.field_ord == field.field_ord)
                .map(|value| value.bytes)
                .or_else(|| {
                    values
                        .iter()
                        .find(|value| value.field_ord == field.field_ord)
                        .map(|value| value.text.as_bytes())
                });
            field.append_document(value);
        }

        self.document_ords.push(doc_ord);
        self.last_doc_ord = Some(doc_ord);
        let arena_bytes_used = self.bytes_used();
        let arena_bytes_reserved = self.bytes_reserved();
        accumulate_span.record(
            "doc_count",
            u64::try_from(self.document_ords.len()).unwrap_or(u64::MAX),
        );
        accumulate_span.record("result_count", 1_u64);
        accumulate_span.record("admitted_tokens", admitted_tokens);
        accumulate_span.record("oversized_tokens", oversized_tokens);
        accumulate_span.record(
            "token_count",
            u64::try_from(self.token_count()).unwrap_or(u64::MAX),
        );
        accumulate_span.record(
            "arena_bytes_used_high_water",
            u64::try_from(arena_bytes_used).unwrap_or(u64::MAX),
        );
        accumulate_span.record(
            "arena_bytes_reserved_high_water",
            u64::try_from(arena_bytes_reserved).unwrap_or(u64::MAX),
        );
        tracing::info!(
            target: crate::tracing_conventions::TARGET,
            phase = "accumulate.complete",
            doc_count = self.document_ords.len(),
            admitted_tokens,
            oversized_tokens,
            arena_bytes_used,
            arena_bytes_reserved,
            "scalar document accumulated"
        );
        Ok(DocumentAccumulation {
            admitted_tokens,
            oversized_tokens,
            bytes_reserved: arena_bytes_reserved,
            bytes_used: arena_bytes_used,
        })
    }

    /// Validate field payloads without accumulating a document.
    ///
    /// This shares all schema, field uniqueness, scalar width, and per-value
    /// size checks with ingestion. It changes only reusable validation scratch.
    /// Document ordering and aggregate stored-column bounds belong to the
    /// accumulator transaction and are checked by `add_document_with_values`.
    ///
    /// # Errors
    ///
    /// Returns the same field validation errors as [`Self::add_document_with_values`].
    pub(crate) fn validate_document_values(
        &mut self,
        doc_ord: u32,
        values: &[IndexedFieldValue<'_>],
        numeric_values: &[IndexedNumericValue],
        stored_values: &[StoredFieldValue<'_>],
    ) -> Result<(), AccumulatorError> {
        self.seen_fields.fill(false);
        for value in values {
            let field_index = usize::from(value.field_ord);
            let Some(field) = self.schema.fields.get(field_index) else {
                return Err(AccumulatorError::UnknownField {
                    field_ord: value.field_ord,
                });
            };
            if field.id != value.field_ord {
                return Err(AccumulatorError::UnknownField {
                    field_ord: value.field_ord,
                });
            }
            if std::mem::replace(&mut self.seen_fields[field_index], true) {
                return Err(AccumulatorError::DuplicateField {
                    doc_ord,
                    field_ord: value.field_ord,
                });
            }
            match field.kind {
                FieldKind::Keyword => {}
                FieldKind::Text { analyzer, .. } if self.analyzer.supports(analyzer) => {}
                FieldKind::Text { analyzer, .. } => {
                    return Err(AccumulatorError::UnsupportedAnalyzer {
                        field_ord: field.id,
                        field_name: field.name,
                        analyzer,
                    });
                }
                FieldKind::StoredOnly | FieldKind::I64 { .. } | FieldKind::U64 { .. } => {
                    return Err(AccumulatorError::NonStringField {
                        field_ord: field.id,
                        field_name: field.name,
                    });
                }
            }
            if u32::try_from(value.text.len()).is_err() {
                return Err(AccumulatorError::SourceTooLarge {
                    field_ord: field.id,
                    bytes: value.text.len(),
                });
            }
        }

        for value in numeric_values {
            let field_index = usize::from(value.field_ord);
            let Some(field) = self.schema.fields.get(field_index) else {
                return Err(AccumulatorError::UnknownField {
                    field_ord: value.field_ord,
                });
            };
            if field.id != value.field_ord {
                return Err(AccumulatorError::UnknownField {
                    field_ord: value.field_ord,
                });
            }
            if std::mem::replace(&mut self.seen_fields[field_index], true) {
                return Err(AccumulatorError::DuplicateField {
                    doc_ord,
                    field_ord: value.field_ord,
                });
            }
            match (field.kind, value.value) {
                (FieldKind::I64 { indexed, fast }, NumericValue::I64(_)) if indexed || fast => {}
                (FieldKind::U64 { indexed, fast }, NumericValue::U64(_)) if indexed || fast => {}
                (
                    FieldKind::I64 {
                        indexed: false,
                        fast: false,
                    }
                    | FieldKind::U64 {
                        indexed: false,
                        fast: false,
                    },
                    _,
                ) => {
                    return Err(AccumulatorError::NonIndexedNumericField {
                        field_ord: field.id,
                        field_name: field.name,
                    });
                }
                (FieldKind::I64 { .. }, actual) => {
                    return Err(AccumulatorError::NumericTypeMismatch {
                        field_ord: field.id,
                        field_name: field.name,
                        expected: "i64",
                        actual: numeric_value_type_name(actual),
                    });
                }
                (FieldKind::U64 { .. }, actual) => {
                    return Err(AccumulatorError::NumericTypeMismatch {
                        field_ord: field.id,
                        field_name: field.name,
                        expected: "u64",
                        actual: numeric_value_type_name(actual),
                    });
                }
                _ => {
                    return Err(AccumulatorError::NonNumericField {
                        field_ord: field.id,
                        field_name: field.name,
                    });
                }
            }
        }

        for value in stored_values {
            let field_index = usize::from(value.field_ord);
            let Some(field) = self.schema.fields.get(field_index) else {
                return Err(AccumulatorError::UnknownField {
                    field_ord: value.field_ord,
                });
            };
            if field.id != value.field_ord {
                return Err(AccumulatorError::UnknownField {
                    field_ord: value.field_ord,
                });
            }
            if std::mem::replace(&mut self.seen_fields[field_index], true) {
                return Err(AccumulatorError::DuplicateField {
                    doc_ord,
                    field_ord: value.field_ord,
                });
            }
            if !field.stored {
                return Err(AccumulatorError::NonStoredField {
                    field_ord: field.id,
                    field_name: field.name,
                });
            }
            if matches!(field.kind, FieldKind::I64 { .. } | FieldKind::U64 { .. })
                && value.bytes.len() != std::mem::size_of::<u64>()
            {
                return Err(AccumulatorError::InvalidNumericBytes {
                    field_ord: field.id,
                    field_name: field.name,
                    expected: std::mem::size_of::<u64>(),
                    actual: value.bytes.len(),
                });
            }
            if u32::try_from(value.bytes.len()).is_err() {
                return Err(AccumulatorError::StoredValueTooLarge {
                    field_ord: field.id,
                    bytes: value.bytes.len(),
                });
            }
        }

        Ok(())
    }

    /// Validated schema associated with the accumulator.
    #[must_use]
    pub const fn schema(&self) -> SchemaDescriptor {
        self.schema
    }

    /// Composite field-namespaced term interner.
    #[must_use]
    pub const fn terms(&self) -> &TermInterner {
        &self.terms
    }

    /// Indexed string field columns in stable schema order.
    #[must_use]
    pub fn fields(&self) -> &[FieldTokenColumns] {
        &self.fields
    }

    /// Look up one indexed string field's columns.
    #[must_use]
    pub fn field(&self, field_ord: u16) -> Option<&FieldTokenColumns> {
        self.fields
            .binary_search_by_key(&field_ord, FieldTokenColumns::field_ord)
            .ok()
            .map(|index| &self.fields[index])
    }

    /// Indexed numeric field columns in stable schema order.
    #[must_use]
    pub fn numeric_fields(&self) -> &[NumericFieldColumns] {
        &self.numeric_fields
    }

    /// Look up one indexed-or-fast numeric field's typed column.
    #[must_use]
    pub fn numeric_field(&self, field_ord: u16) -> Option<&NumericFieldColumns> {
        self.numeric_fields
            .binary_search_by_key(&field_ord, NumericFieldColumns::field_ord)
            .ok()
            .map(|index| &self.numeric_fields[index])
    }

    /// Stored-field columns in stable schema order.
    #[must_use]
    pub fn stored_fields(&self) -> &[StoredFieldColumns] {
        &self.stored_fields
    }

    /// Look up one stored-field column.
    #[must_use]
    pub fn stored_field(&self, field_ord: u16) -> Option<&StoredFieldColumns> {
        self.stored_fields
            .binary_search_by_key(&field_ord, StoredFieldColumns::field_ord)
            .ok()
            .map(|index| &self.stored_fields[index])
    }

    /// Completed shard-relative document ordinals. Per-field length/norm
    /// columns align with this slice.
    #[must_use]
    pub fn document_ords(&self) -> &[u32] {
        &self.document_ords
    }

    /// First completed local document ordinal, if any.
    #[must_use]
    pub fn first_doc_ord(&self) -> Option<u32> {
        self.document_ords.first().copied()
    }

    /// Last completed local document ordinal, if any.
    #[must_use]
    pub const fn last_doc_ord(&self) -> Option<u32> {
        self.last_doc_ord
    }

    /// Number of completed documents.
    #[must_use]
    pub fn document_count(&self) -> usize {
        self.document_ords.len()
    }

    /// Total admitted token triples across indexed string fields.
    #[must_use]
    pub fn token_count(&self) -> usize {
        self.fields.iter().map(FieldTokenColumns::len).sum()
    }

    /// Complete retained footprint for RSS and reuse diagnostics.
    #[must_use]
    pub fn bytes_reserved(&self) -> usize {
        self.terms
            .bytes_reserved()
            .saturating_add(
                self.fields
                    .capacity()
                    .saturating_mul(std::mem::size_of::<FieldTokenColumns>()),
            )
            .saturating_add(
                self.fields
                    .iter()
                    .map(FieldTokenColumns::bytes_reserved)
                    .fold(0, usize::saturating_add),
            )
            .saturating_add(
                self.numeric_fields
                    .capacity()
                    .saturating_mul(std::mem::size_of::<NumericFieldColumns>()),
            )
            .saturating_add(
                self.numeric_fields
                    .iter()
                    .map(NumericFieldColumns::bytes_reserved)
                    .fold(0, usize::saturating_add),
            )
            .saturating_add(
                self.stored_fields
                    .capacity()
                    .saturating_mul(std::mem::size_of::<StoredFieldColumns>()),
            )
            .saturating_add(
                self.stored_fields
                    .iter()
                    .map(StoredFieldColumns::bytes_reserved)
                    .fold(0, usize::saturating_add),
            )
            .saturating_add(
                self.document_ords
                    .capacity()
                    .saturating_mul(std::mem::size_of::<u32>()),
            )
            .saturating_add(self.seen_fields.capacity().div_ceil(8))
            .saturating_add(self.analyzer.bytes_reserved())
    }

    /// Live logical footprint used by the post-document flush trigger.
    ///
    /// Retained spare capacity is excluded so a reset shard can refill the
    /// same allocation instead of degenerating into one-document segments.
    #[must_use]
    pub fn bytes_used(&self) -> usize {
        self.terms
            .bytes_used()
            .saturating_add(
                self.fields
                    .len()
                    .saturating_mul(std::mem::size_of::<FieldTokenColumns>()),
            )
            .saturating_add(
                self.fields
                    .iter()
                    .map(FieldTokenColumns::bytes_used)
                    .fold(0, usize::saturating_add),
            )
            .saturating_add(
                self.numeric_fields
                    .len()
                    .saturating_mul(std::mem::size_of::<NumericFieldColumns>()),
            )
            .saturating_add(
                self.numeric_fields
                    .iter()
                    .map(NumericFieldColumns::bytes_used)
                    .fold(0, usize::saturating_add),
            )
            .saturating_add(
                self.stored_fields
                    .len()
                    .saturating_mul(std::mem::size_of::<StoredFieldColumns>()),
            )
            .saturating_add(
                self.stored_fields
                    .iter()
                    .map(StoredFieldColumns::bytes_used)
                    .fold(0, usize::saturating_add),
            )
            .saturating_add(
                self.document_ords
                    .len()
                    .saturating_mul(std::mem::size_of::<u32>()),
            )
            .saturating_add(self.seen_fields.len().div_ceil(8))
    }

    /// Whether a completed document has carried the retained footprint to or
    /// beyond the configured shard budget.
    #[must_use]
    pub fn should_flush(&self, budget_bytes: usize) -> bool {
        !self.document_ords.is_empty() && self.bytes_used() >= budget_bytes
    }

    /// Clear logical contents for the next flush cycle while retaining normal
    /// vector, arena, hash-map, and tokenizer scratch capacity.
    pub fn reset(&mut self) {
        self.terms.reset();
        for field in &mut self.fields {
            field.reset();
        }
        for field in &mut self.numeric_fields {
            field.reset();
        }
        for field in &mut self.stored_fields {
            field.reset();
        }
        self.document_ords.clear();
        self.seen_fields.fill(false);
        self.last_doc_ord = None;
        self.analyzer.reset();
    }
}

fn numeric_value_type_name(value: NumericValue) -> &'static str {
    match value {
        NumericValue::I64(_) => "i64",
        NumericValue::U64(_) => "u64",
    }
}

fn numeric_value_from_le_bytes(kind: FieldKind, bytes: &[u8]) -> Option<NumericValue> {
    let bytes: [u8; 8] = bytes.try_into().ok()?;
    match kind {
        FieldKind::I64 { .. } => Some(NumericValue::I64(i64::from_le_bytes(bytes))),
        FieldKind::U64 { .. } => Some(NumericValue::U64(u64::from_le_bytes(bytes))),
        FieldKind::Keyword | FieldKind::Text { .. } | FieldKind::StoredOnly => None,
    }
}

/// One external-identity row supplied when an accumulator is sealed.
///
/// Scribe deliberately keeps document identifiers out of its token columns.
/// The ordinal makes the sidecar self-checking: positional alignment alone
/// cannot silently attach an identifier to the wrong accumulated document.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FlushDocumentInput<'a> {
    /// Shard-lease-relative document ordinal.
    pub doc_ord: u32,
    /// Non-empty external document identifier.
    pub document_id: &'a str,
    /// Unseeded xxh3-64 witness of canonical document content.
    pub content_hash: u64,
}

impl<'a> FlushDocumentInput<'a> {
    /// Construct a row from an externally computed content witness.
    #[must_use]
    pub const fn new(doc_ord: u32, document_id: &'a str, content_hash: u64) -> Self {
        Self {
            doc_ord,
            document_id,
            content_hash,
        }
    }

    /// Construct a row while hashing canonical document content.
    #[must_use]
    pub fn from_canonical_content(
        doc_ord: u32,
        document_id: &'a str,
        canonical_content: &[u8],
    ) -> Self {
        let entry = IdMapEntryInput::from_canonical_content(document_id, canonical_content);
        Self::new(doc_ord, entry.document_id, entry.content_hash)
    }
}

/// Fixed metadata and identity sidecar for one deterministic accumulator seal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FlushSegmentInput<'a> {
    /// Collision-checked immutable segment identifier.
    pub segment_id: u64,
    /// Global document ID corresponding to shard-local ordinal zero.
    pub lease_docid_base: u64,
    /// Informational creation timestamp persisted in the segment header.
    pub created_unix_s: i64,
    /// Packed engine version persisted in the segment header.
    pub engine_version: u32,
    /// One identity row per completed accumulator document, in the same order.
    pub documents: &'a [FlushDocumentInput<'a>],
}

/// Fixed metadata for sealing one immutable Delta epoch.
///
/// Delta owns its lease, live identity rows, and canonical per-document seal
/// sidecars, so callers supply only the values persisted in the FSLX header.
/// Supplying these values explicitly also makes Delta and accumulator seals
/// byte-comparable under deterministic tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeltaFlushInput {
    /// Collision-checked immutable segment identifier.
    pub segment_id: u64,
    /// Informational creation timestamp persisted in the segment header.
    pub created_unix_s: i64,
    /// Packed engine version persisted in the segment header.
    pub engine_version: u32,
}

/// Execution strategy for the stable radix partition used during a Scribe flush.
///
/// [`FlushMode::Automatic`] preserves the shipping behavior and may use Rayon
/// once the token-row count crosses the parallel chunk boundary.
/// [`FlushMode::Scalar`] enters the serial radix implementation directly: it
/// does not query Rayon or construct a parallel iterator. The explicit scalar
/// mode is the deterministic G1a reference path; later optimized strategies can
/// be added here without changing the accumulator or segment APIs.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum FlushMode {
    /// Select the existing row-count- and worker-aware implementation.
    #[default]
    Automatic,
    /// Force the stable single-threaded radix implementation.
    Scalar,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum StoredMetaBuildMode {
    #[default]
    Borrowed,
    #[cfg(feature = "bench-internals")]
    Staged,
}

/// Where an accumulator seal finds a posting's fieldnorm id for BLOCKMAX.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FieldnormLookup {
    /// The per-document columns of [`build_fieldnorm_columns`].
    Column,
    /// `fieldnorm_to_id` of the DOCLEN length at every posting: the former
    /// lookup, kept as the same-binary benchmark and test incumbent.
    #[cfg(any(test, feature = "bench-internals"))]
    PerPosting,
}

/// Typed failures from [`flush_accumulator`].
#[derive(Debug, Error)]
pub enum FlushError {
    /// Empty immutable segments are not produced by the shard flush path.
    #[error("cannot flush an empty Scribe accumulator")]
    EmptyAccumulator,
    /// Q1 R1 requires every shard lease to begin on its 65,536-doc boundary.
    #[error(
        "lease document base {lease_docid_base} is not aligned to {DOC_ORDS_PER_LEASE} documents"
    )]
    MisalignedLeaseBase {
        /// Rejected global lease base.
        lease_docid_base: u64,
    },
    /// The external identity sidecar must be one-for-one with completed docs.
    #[error("flush identity sidecar has {actual} rows, expected {expected}")]
    DocumentCountMismatch {
        /// Completed accumulator document count.
        expected: usize,
        /// Supplied sidecar row count.
        actual: usize,
    },
    /// An identity row drifted from its accumulator document.
    #[error(
        "flush identity row {index} names local ordinal {actual}, expected accumulator ordinal {expected}"
    )]
    DocumentOrdinalMismatch {
        /// Completed-document index.
        index: usize,
        /// Accumulator ordinal at this index.
        expected: u32,
        /// Sidecar ordinal at this index.
        actual: u32,
    },
    /// Every live Delta identity must retain its canonical IDMAP witness.
    #[error("live Delta document {global_docid} has no canonical content hash")]
    MissingDeltaContentHash {
        /// Global document identifier whose seal sidecar is incomplete.
        global_docid: u32,
    },
    /// Every live Delta row must retain one raw length per indexed string field.
    #[error("live Delta document {global_docid} has no raw length for field {field_ord}")]
    MissingDeltaFieldLength {
        /// Indexed string field ordinal.
        field_ord: u16,
        /// Global document identifier whose seal sidecar is incomplete.
        global_docid: u32,
    },
    /// Rebase would leave the FSLX u32 global-document domain.
    #[error(
        "local document ordinal {doc_ord} rebased from lease base {lease_docid_base} exceeds u32"
    )]
    DocumentIdOverflow {
        /// Supplied lease base.
        lease_docid_base: u64,
        /// Rejected local ordinal.
        doc_ord: u32,
    },
    /// A private accumulator column invariant failed before durable bytes existed.
    #[error("invalid token column for field {field_ord}: {detail}")]
    InvalidTokenColumn {
        /// Stable schema field ordinal.
        field_ord: u16,
        /// Stable invariant name.
        detail: &'static str,
    },
    /// A token row referenced no term in the accumulator interner.
    #[error("field {field_ord} token row references out-of-range local term id {term_id}")]
    TermIdOutOfRange {
        /// Stable schema field ordinal.
        field_ord: u16,
        /// Rejected local term id.
        term_id: u32,
    },
    /// Every interned term must own at least one admitted token row.
    #[error("interned local term id {term_id} has no token rows")]
    TermHasNoRows {
        /// Orphaned local term id.
        term_id: u32,
    },
    /// Stable scatter relies on per-field source rows ascending by document.
    #[error("term {term_id} rows descend at partition index {index}: {previous} then {current}")]
    NonAscendingTermDocuments {
        /// Dense local term id.
        term_id: u32,
        /// Index within the term partition.
        index: usize,
        /// Prior local document ordinal.
        previous: u32,
        /// Current local document ordinal.
        current: u32,
    },
    /// One term frequency exceeded the durable u32 field.
    #[error("term {term_id} frequency for local document {doc_ord} exceeds u32")]
    TermFrequencyOverflow {
        /// Dense local term id.
        term_id: u32,
        /// Local document ordinal.
        doc_ord: u32,
    },
    /// Position deltas must not go backwards within one posting.
    #[error(
        "term {term_id} positions descend in local document {doc_ord}: {previous} then {current}"
    )]
    NonAscendingPositions {
        /// Dense local term id.
        term_id: u32,
        /// Local document ordinal.
        doc_ord: u32,
        /// Prior absolute token position.
        previous: u32,
        /// Current absolute token position.
        current: u32,
    },
    /// Checked host or durable-size arithmetic overflowed.
    #[error("Scribe flush arithmetic overflow while computing {field}")]
    ArithmeticOverflow {
        /// Stable computation name.
        field: &'static str,
    },
    /// A fallible flush allocation could not be satisfied.
    #[error("unable to reserve {count} entries for Scribe flush {resource}")]
    Allocation {
        /// Stable allocation purpose.
        resource: &'static str,
        /// Requested entries or bytes.
        count: usize,
    },
    /// POSTINGS/BLOCKMAX encoding failed.
    #[error("Scribe POSTINGS/BLOCKMAX encoding failed: {0}")]
    BlockMax(#[from] BlockMaxError),
    /// POSITIONS encoding failed.
    #[error("Scribe POSITIONS encoding failed: {0}")]
    Positions(#[from] PositionCodecError),
    /// TERMDICT encoding failed.
    #[error("Scribe TERMDICT encoding failed: {0}")]
    TermDictionary(#[from] TermDictionaryError),
    /// DOCLEN encoding failed.
    #[error("Scribe DOCLEN encoding failed: {0}")]
    DocLen(#[from] DocLenCodecError),
    /// IDMAP encoding failed.
    #[error("Scribe IDMAP encoding failed: {0}")]
    IdMap(#[from] IdMapCodecError),
    /// IDHASH encoding failed.
    #[error("Scribe IDHASH encoding failed: {0}")]
    IdHash(#[from] IdHashCodecError),
    /// NUMERIC encoding failed.
    #[error("Scribe NUMERIC encoding failed: {0}")]
    Numeric(#[from] NumericCodecError),
    /// STOREDMETA encoding failed.
    #[error("Scribe STOREDMETA encoding failed: {0}")]
    StoredMeta(#[from] StoredMetaCodecError),
    /// STATS encoding failed.
    #[error("Scribe STATS encoding failed: {0}")]
    Stats(#[from] StatsCodecError),
    /// Final FSLX framing failed.
    #[error("Scribe segment framing failed: {0}")]
    Segment(#[from] QuillError),
}

#[cfg(test)]
const RADIX_DIGIT_BUCKETS: usize = 1 << 16;
const PARALLEL_RADIX_ROWS_PER_CHUNK: usize = 4_096;
// One cumulative end per term replaces two range endpoints. Halve the table
// budget to preserve the existing fan-out cutoff for wide vocabularies.
const MAX_PARALLEL_RADIX_RANGE_BYTES: usize = 32 * 1024 * 1024;

type DocLenColumns = (Vec<u16>, Vec<Vec<Option<u32>>>);

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct FlushTokenRow {
    term_id: u32,
    doc_ord: u32,
    position: u32,
}

/// Logical row consumed by the posting builder. The owning range identifies
/// the term. Positions always reach the codec at full width.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct TermOccurrence {
    doc_ord: u32,
    position: u32,
}

impl From<FlushTokenRow> for TermOccurrence {
    fn from(row: FlushTokenRow) -> Self {
        Self {
            doc_ord: row.doc_ord,
            position: row.position,
        }
    }
}

/// Choose a lossless representation independently for every contiguous
/// chunk. A lease ordinal fits in 16 bits. Most text also has short positions,
/// and positionless fields (including CASS prefixes) contribute only zeros.
/// Only the chunks containing large positions need the full u32 width.
#[derive(Debug)]
enum Occurrences<D, P, W> {
    ZeroPositions(D),
    Short(P),
    Wide(W),
}

type OccurrenceBuffer = Occurrences<Vec<u16>, Vec<[u16; 2]>, Vec<TermOccurrence>>;
type OccurrenceSlice<'a> = Occurrences<&'a [u16], &'a [[u16; 2]], &'a [TermOccurrence]>;

impl OccurrenceBuffer {
    fn get(&self, range: Range<usize>) -> Option<OccurrenceSlice<'_>> {
        Some(match self {
            Self::ZeroPositions(rows) => Occurrences::ZeroPositions(rows.get(range)?),
            Self::Short(rows) => Occurrences::Short(rows.get(range)?),
            Self::Wide(rows) => Occurrences::Wide(rows.get(range)?),
        })
    }
}

impl OccurrenceSlice<'_> {
    fn len(&self) -> usize {
        match self {
            Self::ZeroPositions(rows) => rows.len(),
            Self::Short(rows) => rows.len(),
            Self::Wide(rows) => rows.len(),
        }
    }

    fn iter(&self) -> impl Iterator<Item = TermOccurrence> {
        (0..self.len()).map(|i| match self {
            Self::ZeroPositions(rows) => TermOccurrence {
                doc_ord: u32::from(rows[i]),
                position: 0,
            },
            Self::Short(rows) => TermOccurrence {
                doc_ord: u32::from(rows[i][0]),
                position: u32::from(rows[i][1]),
            },
            Self::Wide(rows) => rows[i],
        })
    }
}

#[derive(Debug)]
struct RadixPartition {
    rows: OccurrenceBuffer,
    /// Dense cumulative ends. Start of term i is the preceding term's end.
    ends: Vec<usize>,
}

/// A stable radix partition kept as one [`RadixPartition`] per contiguous
/// chunk of the flush row order. A term's rows, in source order, are its range
/// in each chunk in turn, so the chunks are never merged into one more copy.
#[derive(Debug)]
struct ChunkedRadixPartition {
    chunks: Vec<RadixPartition>,
}

impl ChunkedRadixPartition {
    /// Replace `slices` with `term_id`'s non-empty row slices in source order.
    fn term_slices<'a>(
        &'a self,
        term_id: u32,
        slices: &mut Vec<OccurrenceSlice<'a>>,
    ) -> Result<(), FlushError> {
        let index = usize::try_from(term_id).map_err(|_| FlushError::ArithmeticOverflow {
            field: "local term host index",
        })?;
        slices.clear();
        for chunk in &self.chunks {
            let &end = chunk
                .ends
                .get(index)
                .ok_or(FlushError::TermHasNoRows { term_id })?;
            let start = if index == 0 { 0 } else { chunk.ends[index - 1] };
            if start == end {
                continue;
            }
            let rows = chunk
                .rows
                .get(start..end)
                .ok_or(FlushError::ArithmeticOverflow {
                    field: "radix chunk row range",
                })?;
            slices.try_reserve(1).map_err(|_| FlushError::Allocation {
                resource: "radix chunk term slices",
                count: self.chunks.len(),
            })?;
            slices.push(rows);
        }
        Ok(())
    }
}

/// A contiguous run of one field's parallel token columns. Concatenating the
/// accumulator's fields in order gives the flush row order.
#[derive(Clone, Copy, Debug)]
struct FlushTokenSpan<'a> {
    term_ids: &'a [u32],
    doc_ords: &'a [u32],
    positions: Option<&'a [u32]>,
}

impl<'a> FlushTokenSpan<'a> {
    fn of_field(field: &'a FieldTokenColumns) -> Self {
        Self {
            term_ids: field.term_ids(),
            doc_ords: field.doc_ords(),
            positions: field.positions(),
        }
    }

    fn len(&self) -> usize {
        self.term_ids.len()
    }

    /// Rows `range` of this span. The columns are equal length (checked by
    /// [`validate_flush_rows`] before any span is cut).
    fn slice(&self, range: Range<usize>) -> Option<Self> {
        Some(Self {
            term_ids: self.term_ids.get(range.clone())?,
            doc_ords: self.doc_ords.get(range.clone())?,
            positions: match self.positions {
                Some(positions) => Some(positions.get(range)?),
                None => None,
            },
        })
    }

    /// The span's rows, read from the columns without being collected.
    fn rows(self) -> impl Iterator<Item = FlushTokenRow> + Clone + 'a {
        let positions = self.positions;
        self.term_ids.iter().zip(self.doc_ords).enumerate().map(
            move |(index, (&term_id, &doc_ord))| FlushTokenRow {
                term_id,
                doc_ord,
                position: positions.map_or(0, |positions| positions[index]),
            },
        )
    }
}

/// Seal one shard accumulator into a complete deterministic FSLX mini-segment.
///
/// The accumulator is borrowed and is never reset by this function. A caller
/// may therefore publish the returned bytes first and clear the shard only
/// after Keeper makes the generation durable. Token rows are stably radix
/// partitioned by dense local term id, read straight from the accumulator's
/// columns, so the seal holds one sorted copy of the rows beside the columns
/// it must keep. Each chunk uses two, four or eight bytes per row according
/// to its actual position range. The posting builder streams these slices
/// directly, without materializing a widened copy.
///
/// # Errors
///
/// Returns [`FlushError`] for sidecar drift, rebase overflow, accumulator
/// invariant failure, codec failure, or final segment-framing failure.
pub fn flush_accumulator<A: TokenAnalyzer>(
    accumulator: &ColumnarAccumulator<A>,
    input: FlushSegmentInput<'_>,
) -> Result<EncodedSegment, FlushError> {
    flush_accumulator_with_mode(accumulator, input, FlushMode::Automatic)
}

/// Seal one shard accumulator using an explicit radix execution strategy.
///
/// This is the strategy-stable entry point for callers that require the scalar
/// reference implementation. [`FlushMode::Scalar`] bypasses every Rayon-aware
/// helper and enters the serial stable radix partition directly. All modes
/// produce the same canonical FSLX bytes for the same accumulator and metadata.
///
/// # Errors
///
/// Returns [`FlushError`] under the same conditions as [`flush_accumulator`].
pub fn flush_accumulator_with_mode<A: TokenAnalyzer>(
    accumulator: &ColumnarAccumulator<A>,
    input: FlushSegmentInput<'_>,
    mode: FlushMode,
) -> Result<EncodedSegment, FlushError> {
    flush_accumulator_with_stored_meta_mode(
        accumulator,
        input,
        mode,
        StoredMetaBuildMode::Borrowed,
        FieldnormLookup::Column,
    )
}

/// Seal one shard with the former materialized STOREDMETA section.
///
/// This benchmark-only control retains the shipping radix and segment
/// assembler while restoring the full intermediate STOREDMETA byte image.
///
/// # Errors
///
/// Returns [`FlushError`] under the same conditions as [`flush_accumulator`].
#[cfg(feature = "bench-internals")]
pub fn flush_accumulator_with_staged_stored_meta<A: TokenAnalyzer>(
    accumulator: &ColumnarAccumulator<A>,
    input: FlushSegmentInput<'_>,
    mode: FlushMode,
) -> Result<EncodedSegment, FlushError> {
    flush_accumulator_with_stored_meta_mode(
        accumulator,
        input,
        mode,
        StoredMetaBuildMode::Staged,
        FieldnormLookup::Column,
    )
}

/// Seal one shard with the former per-posting BLOCKMAX fieldnorm lookup.
///
/// This benchmark-only control binary-searches the fieldnorm table for every
/// posting, as seals did before the per-document fieldnorm columns.
///
/// # Errors
///
/// Returns [`FlushError`] under the same conditions as [`flush_accumulator`].
#[cfg(feature = "bench-internals")]
pub fn flush_accumulator_with_per_posting_fieldnorms<A: TokenAnalyzer>(
    accumulator: &ColumnarAccumulator<A>,
    input: FlushSegmentInput<'_>,
    mode: FlushMode,
) -> Result<EncodedSegment, FlushError> {
    flush_accumulator_with_stored_meta_mode(
        accumulator,
        input,
        mode,
        StoredMetaBuildMode::Borrowed,
        FieldnormLookup::PerPosting,
    )
}

fn flush_accumulator_with_stored_meta_mode<A: TokenAnalyzer>(
    accumulator: &ColumnarAccumulator<A>,
    input: FlushSegmentInput<'_>,
    mode: FlushMode,
    stored_meta_mode: StoredMetaBuildMode,
    fieldnorm_lookup: FieldnormLookup,
) -> Result<EncodedSegment, FlushError> {
    let flush_span = tracing::info_span!(
        target: crate::tracing_conventions::TARGET,
        crate::tracing_conventions::SCRIBE_FLUSH,
        phase = "flush",
        doc_count = accumulator.document_count(),
        token_count = accumulator.token_count(),
        arena_bytes_used = accumulator.bytes_used(),
        arena_bytes_reserved = accumulator.bytes_reserved(),
        arena_bytes_used_high_water = accumulator.bytes_used(),
        arena_bytes_reserved_high_water = accumulator.bytes_reserved(),
        term_count = accumulator.terms().len(),
        result_count = tracing::field::Empty,
        output_bytes = tracing::field::Empty,
        duration_us = tracing::field::Empty,
        mode = ?mode,
        stored_meta_mode = ?stored_meta_mode,
    );
    let _flush_timer = crate::tracing_conventions::StageTimer::new(&flush_span);
    let _flush_entered = flush_span.enter();
    let first_doc_ord = accumulator
        .first_doc_ord()
        .ok_or(FlushError::EmptyAccumulator)?;
    let last_doc_ord = accumulator
        .last_doc_ord()
        .ok_or(FlushError::EmptyAccumulator)?;
    let schema = accumulator.schema();
    if !input
        .lease_docid_base
        .is_multiple_of(u64::from(DOC_ORDS_PER_LEASE))
    {
        return Err(FlushError::MisalignedLeaseBase {
            lease_docid_base: input.lease_docid_base,
        });
    }

    validate_flush_documents(accumulator.document_ords(), input.documents)?;
    let docid_lo = rebase_doc_id(input.lease_docid_base, first_doc_ord)?;
    let last_docid = rebase_doc_id(input.lease_docid_base, last_doc_ord)?;
    let docid_hi = last_docid
        .checked_add(1)
        .ok_or(FlushError::ArithmeticOverflow {
            field: "exclusive document high bound",
        })?;
    let span =
        usize::try_from(docid_hi - docid_lo).map_err(|_| FlushError::ArithmeticOverflow {
            field: "document span host size",
        })?;
    let doc_count = u32::try_from(accumulator.document_count()).map_err(|_| {
        FlushError::ArithmeticOverflow {
            field: "segment document count",
        }
    })?;

    let (expected_field_ords, doclen_columns) =
        build_doclen_columns(accumulator, first_doc_ord, span)?;
    let fieldnorm_columns = match fieldnorm_lookup {
        FieldnormLookup::Column => Some(build_fieldnorm_columns(&doclen_columns)?),
        #[cfg(any(test, feature = "bench-internals"))]
        FieldnormLookup::PerPosting => None,
    };
    let (postings_bytes, positions_bytes, blockmax_bytes, term_inputs) = {
        let partition = partition_flush_rows(accumulator, mode)?;
        encode_ordered_term_streams(
            accumulator,
            &partition,
            input.lease_docid_base,
            docid_lo,
            &doclen_columns,
            fieldnorm_columns.as_deref(),
        )?
        // The encoded streams borrow only the accumulator's term dictionary.
        // Release all partition rows before constructing the other sections
        // and the complete segment, while retaining the accumulator for retry.
    };

    let doclen_inputs = expected_field_ords
        .iter()
        .copied()
        .zip(&doclen_columns)
        .map(|(field_ord, values)| DocLenFieldInput::new(field_ord, values))
        .collect::<Vec<_>>();
    let doclen =
        EncodedDocLenSection::encode(docid_lo, docid_hi, &expected_field_ords, &doclen_inputs)?;

    let id_map_inputs = build_id_map_inputs(
        input.documents,
        first_doc_ord,
        span,
        accumulator.document_ords(),
    )?;
    let id_map = EncodedIdMapSection::encode(docid_lo, docid_hi, &id_map_inputs)?;
    let id_hash = EncodedIdHashSection::encode(id_map.section()?)?;

    let numeric = if accumulator.numeric_fields().is_empty() {
        None
    } else {
        Some(EncodedNumericSection::encode_accumulator(
            schema,
            docid_lo,
            docid_hi,
            input.lease_docid_base,
            accumulator,
        )?)
    };

    let stored_meta = if accumulator.stored_fields().is_empty() {
        None
    } else {
        Some(match stored_meta_mode {
            StoredMetaBuildMode::Borrowed => {
                AccumulatorStoredMeta::Borrowed(BorrowedStoredMetaSection::encode_accumulator(
                    docid_lo,
                    docid_hi,
                    input.lease_docid_base,
                    accumulator,
                )?)
            }
            #[cfg(feature = "bench-internals")]
            StoredMetaBuildMode::Staged => {
                AccumulatorStoredMeta::Staged(EncodedStoredMetaSection::encode_accumulator(
                    docid_lo,
                    docid_hi,
                    input.lease_docid_base,
                    accumulator,
                )?)
            }
        })
    };
    let stats_rows = accumulator
        .fields()
        .iter()
        .map(|field| FieldStats::new(field.field_ord(), field.total_tokens(), doc_count))
        .collect::<Vec<_>>();
    let stats = EncodedStatsSection::encode(&expected_field_ords, &stats_rows, doc_count)?;
    let segment_input = DeltaFlushInput {
        segment_id: input.segment_id,
        created_unix_s: input.created_unix_s,
        engine_version: input.engine_version,
    };
    let term_streams = (postings_bytes, positions_bytes, blockmax_bytes, term_inputs);
    let encoded = match stored_meta.as_ref() {
        #[cfg(feature = "bench-internals")]
        Some(AccumulatorStoredMeta::Staged(section)) => encode_canonical_segment_staged(
            segment_input,
            schema,
            docid_lo,
            docid_hi,
            doc_count,
            term_streams,
            &doclen,
            &id_map,
            &id_hash,
            numeric.as_ref(),
            Some(section),
            &stats,
        )?,
        _ => encode_canonical_segment(
            segment_input,
            schema,
            docid_lo,
            docid_hi,
            doc_count,
            term_streams,
            &doclen,
            &id_map,
            &id_hash,
            numeric.as_ref(),
            stored_meta.as_ref().map(AccumulatorStoredMeta::source),
            &stats,
        )?,
    };
    flush_span.record("result_count", u64::from(doc_count));
    flush_span.record("output_bytes", encoded.file_len());
    Ok(encoded)
}

/// Seal one immutable Delta epoch into the canonical FSLX mini-segment format.
///
/// Delta chains are already grouped by term, so this path skips only Scribe's
/// token-row radix partition. It sorts terms by the shared interner's canonical
/// composite bytes, folds Delta-local tombstones into holes, and then enters
/// the same posting/block-max append and final section assembly used by
/// [`flush_accumulator`]. The snapshot is borrowed for the complete build and
/// remains independently publishable until Keeper makes the returned bytes
/// durable.
///
/// # Errors
///
/// Returns [`FlushError`] when a live Delta row lacks a required seal sidecar,
/// when an immutable Delta invariant is inconsistent, or when any canonical
/// section codec rejects the lowered rows.
pub fn flush_delta_snapshot(
    snapshot: &DeltaSnapshot,
    input: DeltaFlushInput,
) -> Result<Option<EncodedSegment>, FlushError> {
    let mut live_documents = Vec::new();
    live_documents
        .try_reserve_exact(snapshot.live_document_count())
        .map_err(|_| FlushError::Allocation {
            resource: "live Delta document table",
            count: snapshot.live_document_count(),
        })?;
    live_documents.extend(snapshot.live_documents());
    let Some(&(first_docid, _)) = live_documents.first() else {
        return Ok(None);
    };
    let &(last_docid, _) = live_documents
        .last()
        .expect("a nonempty live Delta document table has a final row");
    let docid_lo = u64::from(first_docid);
    let docid_hi = u64::from(last_docid)
        .checked_add(1)
        .ok_or(FlushError::ArithmeticOverflow {
            field: "exclusive Delta document high bound",
        })?;
    let span =
        usize::try_from(docid_hi - docid_lo).map_err(|_| FlushError::ArithmeticOverflow {
            field: "Delta document span host size",
        })?;
    let doc_count =
        u32::try_from(live_documents.len()).map_err(|_| FlushError::ArithmeticOverflow {
            field: "Delta segment document count",
        })?;
    let schema = snapshot.schema();

    let (expected_field_ords, doclen_columns, stats_rows) =
        build_delta_doclen_and_stats(snapshot, &live_documents, docid_lo, span, doc_count)?;
    let term_streams =
        encode_delta_term_streams(snapshot, docid_lo, &expected_field_ords, &doclen_columns)?;
    let doclen_inputs = expected_field_ords
        .iter()
        .copied()
        .zip(&doclen_columns)
        .map(|(field_ord, values)| DocLenFieldInput::new(field_ord, values))
        .collect::<Vec<_>>();
    let doclen =
        EncodedDocLenSection::encode(docid_lo, docid_hi, &expected_field_ords, &doclen_inputs)?;

    let id_map_inputs = build_delta_id_map_inputs(snapshot, &live_documents, docid_lo, span)?;
    let id_map = EncodedIdMapSection::encode(docid_lo, docid_hi, &id_map_inputs)?;
    let id_hash = EncodedIdHashSection::encode(id_map.section()?)?;
    let numeric = encode_delta_numeric(snapshot, &live_documents, docid_lo, docid_hi)?;
    let stored_meta =
        encode_delta_stored_meta(snapshot, &live_documents, docid_lo, docid_hi, span)?;
    let stats = EncodedStatsSection::encode(&expected_field_ords, &stats_rows, doc_count)?;

    encode_canonical_segment(
        input,
        schema,
        docid_lo,
        docid_hi,
        doc_count,
        term_streams,
        &doclen,
        &id_map,
        &id_hash,
        numeric.as_ref(),
        stored_meta
            .as_ref()
            .map(|stored_meta| StoredMetaSource::Encoded(stored_meta.as_bytes())),
        &stats,
    )
    .map(Some)
}

type LiveDeltaDocument<'a> = (u32, &'a DocId);
type DeltaDoclenAndStats = (Vec<u16>, Vec<Vec<Option<u32>>>, Vec<FieldStats>);

fn build_delta_doclen_and_stats(
    snapshot: &DeltaSnapshot,
    live_documents: &[LiveDeltaDocument<'_>],
    docid_lo: u64,
    span: usize,
    doc_count: u32,
) -> Result<DeltaDoclenAndStats, FlushError> {
    let mut field_ords = Vec::new();
    let indexed_field_count = snapshot
        .schema()
        .fields
        .iter()
        .filter(|field| matches!(field.kind, FieldKind::Keyword | FieldKind::Text { .. }))
        .count();
    field_ords
        .try_reserve_exact(indexed_field_count)
        .map_err(|_| FlushError::Allocation {
            resource: "Delta DOCLEN field ordinals",
            count: indexed_field_count,
        })?;
    let mut columns = Vec::new();
    columns
        .try_reserve_exact(indexed_field_count)
        .map_err(|_| FlushError::Allocation {
            resource: "Delta DOCLEN columns",
            count: indexed_field_count,
        })?;
    let mut stats_rows = Vec::new();
    stats_rows
        .try_reserve_exact(indexed_field_count)
        .map_err(|_| FlushError::Allocation {
            resource: "Delta STATS rows",
            count: indexed_field_count,
        })?;

    for field in snapshot
        .schema()
        .fields
        .iter()
        .filter(|field| matches!(field.kind, FieldKind::Keyword | FieldKind::Text { .. }))
    {
        let mut column = filled_vec(span, None, "Delta DOCLEN span")?;
        let mut total_tokens = 0_u64;
        for &(global_docid, _) in live_documents {
            let relative = u64::from(global_docid).checked_sub(docid_lo).ok_or(
                FlushError::ArithmeticOverflow {
                    field: "Delta DOCLEN relative document index",
                },
            )?;
            let relative =
                usize::try_from(relative).map_err(|_| FlushError::ArithmeticOverflow {
                    field: "Delta DOCLEN relative document host index",
                })?;
            let raw_length = snapshot
                .segment()
                .raw_field_length(field.id, global_docid)
                .ok_or(FlushError::MissingDeltaFieldLength {
                    field_ord: field.id,
                    global_docid,
                })?;
            let slot = column
                .get_mut(relative)
                .ok_or(FlushError::ArithmeticOverflow {
                    field: "Delta DOCLEN document span",
                })?;
            *slot = Some(raw_length);
            total_tokens = total_tokens.checked_add(u64::from(raw_length)).ok_or(
                FlushError::ArithmeticOverflow {
                    field: "Delta STATS token numerator",
                },
            )?;
        }
        field_ords.push(field.id);
        columns.push(column);
        stats_rows.push(FieldStats::new(field.id, total_tokens, doc_count));
    }
    Ok((field_ords, columns, stats_rows))
}

fn build_delta_id_map_inputs<'a>(
    snapshot: &'a DeltaSnapshot,
    live_documents: &[LiveDeltaDocument<'a>],
    docid_lo: u64,
    span: usize,
) -> Result<Vec<Option<IdMapEntryInput<'a>>>, FlushError> {
    let mut entries = filled_vec(span, None, "Delta IDMAP span")?;
    for &(global_docid, document_id) in live_documents {
        let relative = u64::from(global_docid).checked_sub(docid_lo).ok_or(
            FlushError::ArithmeticOverflow {
                field: "Delta IDMAP relative document index",
            },
        )?;
        let relative = usize::try_from(relative).map_err(|_| FlushError::ArithmeticOverflow {
            field: "Delta IDMAP relative document host index",
        })?;
        let content_hash = snapshot
            .content_hash(global_docid)
            .ok_or(FlushError::MissingDeltaContentHash { global_docid })?;
        let slot = entries
            .get_mut(relative)
            .ok_or(FlushError::ArithmeticOverflow {
                field: "Delta IDMAP document span",
            })?;
        *slot = Some(IdMapEntryInput::new(document_id.as_str(), content_hash));
    }
    Ok(entries)
}

fn encode_delta_numeric(
    snapshot: &DeltaSnapshot,
    live_documents: &[LiveDeltaDocument<'_>],
    docid_lo: u64,
    docid_hi: u64,
) -> Result<Option<EncodedNumericSection>, FlushError> {
    let numeric_fields = snapshot
        .schema()
        .fields
        .iter()
        .filter(|field| field.kind.has_numeric_column())
        .collect::<Vec<_>>();
    if numeric_fields.is_empty() {
        return Ok(None);
    }

    let mut columns = Vec::new();
    columns
        .try_reserve_exact(numeric_fields.len())
        .map_err(|_| FlushError::Allocation {
            resource: "Delta NUMERIC columns",
            count: numeric_fields.len(),
        })?;
    for field in &numeric_fields {
        let mut entries = Vec::new();
        entries
            .try_reserve_exact(live_documents.len())
            .map_err(|_| FlushError::Allocation {
                resource: "Delta NUMERIC entries",
                count: live_documents.len(),
            })?;
        for &(global_docid, _) in live_documents {
            let Some(value) = snapshot.numeric_value(field.id, global_docid) else {
                continue;
            };
            entries.push(match value {
                NumericValue::I64(value) => NumericEntry::i64(value, global_docid),
                NumericValue::U64(value) => NumericEntry::u64(value, global_docid),
            });
        }
        columns.push(entries);
    }
    let inputs = numeric_fields
        .iter()
        .zip(&columns)
        .map(|(field, entries)| NumericFieldInput::new(field.id, entries))
        .collect::<Vec<_>>();
    Ok(Some(EncodedNumericSection::encode(
        snapshot.schema(),
        docid_lo,
        docid_hi,
        &inputs,
    )?))
}

fn encode_delta_stored_meta<'a>(
    snapshot: &'a DeltaSnapshot,
    live_documents: &[LiveDeltaDocument<'a>],
    docid_lo: u64,
    docid_hi: u64,
    span: usize,
) -> Result<Option<EncodedStoredMetaSection>, FlushError> {
    let stored_fields = snapshot
        .schema()
        .fields
        .iter()
        .filter(|field| field.stored)
        .collect::<Vec<_>>();
    if stored_fields.is_empty() {
        return Ok(None);
    }

    let mut columns = Vec::new();
    columns
        .try_reserve_exact(stored_fields.len())
        .map_err(|_| FlushError::Allocation {
            resource: "Delta STOREDMETA columns",
            count: stored_fields.len(),
        })?;
    for field in &stored_fields {
        let mut values = filled_vec(span, None, "Delta STOREDMETA span")?;
        for &(global_docid, _) in live_documents {
            let relative = u64::from(global_docid).checked_sub(docid_lo).ok_or(
                FlushError::ArithmeticOverflow {
                    field: "Delta STOREDMETA relative document index",
                },
            )?;
            let relative =
                usize::try_from(relative).map_err(|_| FlushError::ArithmeticOverflow {
                    field: "Delta STOREDMETA relative document host index",
                })?;
            let slot = values
                .get_mut(relative)
                .ok_or(FlushError::ArithmeticOverflow {
                    field: "Delta STOREDMETA document span",
                })?;
            *slot = snapshot.stored_value(field.id, global_docid);
        }
        columns.push(values);
    }
    let expected_field_ords = stored_fields
        .iter()
        .map(|field| field.id)
        .collect::<Vec<_>>();
    let inputs = stored_fields
        .iter()
        .zip(&columns)
        .map(|(field, values)| StoredMetaFieldInput::new(field.id, values))
        .collect::<Vec<_>>();
    Ok(Some(EncodedStoredMetaSection::encode(
        docid_lo,
        docid_hi,
        &expected_field_ords,
        &inputs,
    )?))
}

enum AccumulatorStoredMeta<'a> {
    Borrowed(BorrowedStoredMetaSection<'a>),
    #[cfg(feature = "bench-internals")]
    Staged(EncodedStoredMetaSection),
}

impl<'a> AccumulatorStoredMeta<'a> {
    fn source<'view>(&'view self) -> StoredMetaSource<'view, 'a> {
        match self {
            Self::Borrowed(section) => StoredMetaSource::Borrowed(section),
            #[cfg(feature = "bench-internals")]
            Self::Staged(section) => StoredMetaSource::Encoded(section.as_bytes()),
        }
    }
}

#[derive(Clone, Copy)]
enum StoredMetaSource<'view, 'data> {
    Encoded(&'view [u8]),
    Borrowed(&'view BorrowedStoredMetaSection<'data>),
}

impl StoredMetaSource<'_, '_> {
    fn len(self) -> usize {
        match self {
            Self::Encoded(bytes) => bytes.len(),
            Self::Borrowed(section) => section.len(),
        }
    }

    fn write_into(self, output: &mut Vec<u8>) {
        match self {
            Self::Encoded(bytes) => output.extend_from_slice(bytes),
            Self::Borrowed(section) => section.write_into(output),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_canonical_segment(
    input: DeltaFlushInput,
    schema: SchemaDescriptor,
    docid_lo: u64,
    docid_hi: u64,
    doc_count: u32,
    term_streams: OrderedTermStreams<'_>,
    doclen: &EncodedDocLenSection,
    id_map: &EncodedIdMapSection,
    id_hash: &EncodedIdHashSection,
    numeric: Option<&EncodedNumericSection>,
    stored_meta: Option<StoredMetaSource<'_, '_>>,
    stats: &EncodedStatsSection,
) -> Result<EncodedSegment, FlushError> {
    let (postings_bytes, positions_bytes, blockmax_bytes, term_inputs) = term_streams;
    let term_sections = TermSectionLengths {
        postings: durable_len(&postings_bytes, "POSTINGS length")?,
        positions: schema_has_positions(schema)
            .then(|| durable_len(&positions_bytes, "POSITIONS length"))
            .transpose()?,
        blockmax: durable_len(&blockmax_bytes, "BLOCKMAX length")?,
    };
    let termdict = EncodedTermDictionary::encode_sorted(schema, term_sections, &term_inputs)?;

    let mut planned = Vec::new();
    planned
        .try_reserve_exact(10)
        .map_err(|_| FlushError::Allocation {
            resource: "section plan",
            count: 10,
        })?;
    planned.push(PlannedSection::new(
        SectionKind::TERMDICT,
        termdict.as_bytes().len(),
    ));
    planned.push(PlannedSection::new(
        SectionKind::POSTINGS,
        postings_bytes.len(),
    ));
    if schema_has_positions(schema) {
        planned.push(PlannedSection::new(
            SectionKind::POSITIONS,
            positions_bytes.len(),
        ));
    }
    planned.push(PlannedSection::new(
        SectionKind::BLOCKMAX,
        blockmax_bytes.len(),
    ));
    planned.push(PlannedSection::new(
        SectionKind::DOCLEN,
        doclen.as_bytes().len(),
    ));
    planned.push(PlannedSection::new(
        SectionKind::IDMAP,
        id_map.as_bytes().len(),
    ));
    planned.push(PlannedSection::new(
        SectionKind::IDHASH,
        id_hash.as_bytes().len(),
    ));
    if let Some(numeric) = numeric {
        planned.push(PlannedSection::new(
            SectionKind::NUMERIC,
            numeric.as_bytes().len(),
        ));
    }
    if let Some(stored_meta) = stored_meta {
        planned.push(PlannedSection::new(
            SectionKind::STOREDMETA,
            stored_meta.len(),
        ));
    }
    planned.push(PlannedSection::new(
        SectionKind::STATS,
        stats.as_bytes().len(),
    ));

    let mut assembler = SegmentAssembler::new(
        SegmentHeaderInput {
            segment_id: input.segment_id,
            schema,
            docid_lo,
            docid_hi,
            doc_count,
            created_unix_s: input.created_unix_s,
            engine_version: input.engine_version,
        },
        &planned,
    )?;
    assembler.copy_section(SectionKind::TERMDICT, termdict.as_bytes())?;
    assembler.copy_section(SectionKind::POSTINGS, &postings_bytes)?;
    if schema_has_positions(schema) {
        assembler.copy_section(SectionKind::POSITIONS, &positions_bytes)?;
    }
    assembler.copy_section(SectionKind::BLOCKMAX, &blockmax_bytes)?;
    assembler.copy_section(SectionKind::DOCLEN, doclen.as_bytes())?;
    assembler.copy_section(SectionKind::IDMAP, id_map.as_bytes())?;
    assembler.copy_section(SectionKind::IDHASH, id_hash.as_bytes())?;
    if let Some(numeric) = numeric {
        assembler.copy_section(SectionKind::NUMERIC, numeric.as_bytes())?;
    }
    if let Some(stored_meta) = stored_meta {
        assembler.write_section(SectionKind::STOREDMETA, |output| {
            stored_meta.write_into(output);
        })?;
    }
    assembler.copy_section(SectionKind::STATS, stats.as_bytes())?;
    assembler.finish().map_err(FlushError::from)
}

/// Exact pre-borrowed-emission writer retained only as a same-invocation
/// benchmark incumbent. It materializes STOREDMETA and then copies every
/// section through `EncodedSegment::encode`, matching the former shipping
/// composition rather than sharing the candidate's final assembler.
#[cfg(feature = "bench-internals")]
#[allow(clippy::too_many_arguments)]
fn encode_canonical_segment_staged(
    input: DeltaFlushInput,
    schema: SchemaDescriptor,
    docid_lo: u64,
    docid_hi: u64,
    doc_count: u32,
    term_streams: OrderedTermStreams<'_>,
    doclen: &EncodedDocLenSection,
    id_map: &EncodedIdMapSection,
    id_hash: &EncodedIdHashSection,
    numeric: Option<&EncodedNumericSection>,
    stored_meta: Option<&EncodedStoredMetaSection>,
    stats: &EncodedStatsSection,
) -> Result<EncodedSegment, FlushError> {
    let (postings_bytes, positions_bytes, blockmax_bytes, term_inputs) = term_streams;
    let term_sections = TermSectionLengths {
        postings: durable_len(&postings_bytes, "POSTINGS length")?,
        positions: schema_has_positions(schema)
            .then(|| durable_len(&positions_bytes, "POSITIONS length"))
            .transpose()?,
        blockmax: durable_len(&blockmax_bytes, "BLOCKMAX length")?,
    };
    let termdict = EncodedTermDictionary::encode_sorted(schema, term_sections, &term_inputs)?;

    let mut sections = Vec::new();
    sections
        .try_reserve_exact(10)
        .map_err(|_| FlushError::Allocation {
            resource: "staged section inputs",
            count: 10,
        })?;
    sections.push(SectionInput::new(
        SectionKind::TERMDICT,
        termdict.as_bytes(),
    ));
    sections.push(SectionInput::new(SectionKind::POSTINGS, &postings_bytes));
    if schema_has_positions(schema) {
        sections.push(SectionInput::new(SectionKind::POSITIONS, &positions_bytes));
    }
    sections.push(SectionInput::new(SectionKind::BLOCKMAX, &blockmax_bytes));
    sections.push(SectionInput::new(SectionKind::DOCLEN, doclen.as_bytes()));
    sections.push(SectionInput::new(SectionKind::IDMAP, id_map.as_bytes()));
    sections.push(SectionInput::new(SectionKind::IDHASH, id_hash.as_bytes()));
    if let Some(numeric) = numeric {
        sections.push(SectionInput::new(SectionKind::NUMERIC, numeric.as_bytes()));
    }
    if let Some(stored_meta) = stored_meta {
        sections.push(SectionInput::new(
            SectionKind::STOREDMETA,
            stored_meta.as_bytes(),
        ));
    }
    sections.push(SectionInput::new(SectionKind::STATS, stats.as_bytes()));

    EncodedSegment::encode(
        SegmentHeaderInput {
            segment_id: input.segment_id,
            schema,
            docid_lo,
            docid_hi,
            doc_count,
            created_unix_s: input.created_unix_s,
            engine_version: input.engine_version,
        },
        &sections,
    )
    .map_err(FlushError::from)
}

fn schema_has_positions(schema: SchemaDescriptor) -> bool {
    schema.fields.iter().any(|field| {
        matches!(
            field.kind,
            FieldKind::Text {
                positions: true,
                ..
            }
        )
    })
}

fn validate_flush_documents(
    document_ords: &[u32],
    documents: &[FlushDocumentInput<'_>],
) -> Result<(), FlushError> {
    if documents.len() != document_ords.len() {
        return Err(FlushError::DocumentCountMismatch {
            expected: document_ords.len(),
            actual: documents.len(),
        });
    }
    for (index, (&expected, document)) in document_ords.iter().zip(documents).enumerate() {
        if document.doc_ord != expected {
            return Err(FlushError::DocumentOrdinalMismatch {
                index,
                expected,
                actual: document.doc_ord,
            });
        }
    }
    Ok(())
}

fn rebase_doc_id(lease_docid_base: u64, doc_ord: u32) -> Result<u64, FlushError> {
    let docid =
        lease_docid_base
            .checked_add(u64::from(doc_ord))
            .ok_or(FlushError::DocumentIdOverflow {
                lease_docid_base,
                doc_ord,
            })?;
    if docid > u64::from(u32::MAX) {
        return Err(FlushError::DocumentIdOverflow {
            lease_docid_base,
            doc_ord,
        });
    }
    Ok(docid)
}

fn durable_len(bytes: &[u8], field: &'static str) -> Result<u64, FlushError> {
    u64::try_from(bytes.len()).map_err(|_| FlushError::ArithmeticOverflow { field })
}

fn build_doclen_columns<A: TokenAnalyzer>(
    accumulator: &ColumnarAccumulator<A>,
    first_doc_ord: u32,
    span: usize,
) -> Result<DocLenColumns, FlushError> {
    let document_ords = accumulator.document_ords();
    let mut field_ords = Vec::new();
    let mut columns = Vec::new();
    field_ords
        .try_reserve_exact(accumulator.fields().len())
        .map_err(|_| FlushError::Allocation {
            resource: "DOCLEN field ordinals",
            count: accumulator.fields().len(),
        })?;
    columns
        .try_reserve_exact(accumulator.fields().len())
        .map_err(|_| FlushError::Allocation {
            resource: "DOCLEN columns",
            count: accumulator.fields().len(),
        })?;

    for field in accumulator.fields() {
        if field.document_lengths().len() != document_ords.len()
            || field.fieldnorm_ids().len() != document_ords.len()
        {
            return Err(FlushError::InvalidTokenColumn {
                field_ord: field.field_ord(),
                detail: "document-length/fieldnorm row count drift",
            });
        }
        let mut column = filled_vec(span, None, "DOCLEN span")?;
        for (index, (&doc_ord, &length)) in document_ords
            .iter()
            .zip(field.document_lengths())
            .enumerate()
        {
            let relative = doc_ord.checked_sub(first_doc_ord).ok_or_else(|| {
                FlushError::InvalidTokenColumn {
                    field_ord: field.field_ord(),
                    detail: "document ordinal precedes segment lower bound",
                }
            })?;
            let relative =
                usize::try_from(relative).map_err(|_| FlushError::ArithmeticOverflow {
                    field: "DOCLEN relative document index",
                })?;
            let slot = column
                .get_mut(relative)
                .ok_or_else(|| FlushError::InvalidTokenColumn {
                    field_ord: field.field_ord(),
                    detail: "document ordinal exceeds segment span",
                })?;
            *slot = Some(length);
            if field.fieldnorm_ids()[index] != fieldnorm_to_id(length) {
                return Err(FlushError::InvalidTokenColumn {
                    field_ord: field.field_ord(),
                    detail: "fieldnorm disagrees with raw document length",
                });
            }
        }
        field_ords.push(field.field_ord());
        columns.push(column);
    }
    Ok((field_ords, columns))
}

/// Every DOCLEN column mapped slot for slot through `fieldnorm_to_id`, holes
/// staying `None`: BLOCKMAX then reads a posting's fieldnorm id by index
/// instead of searching the fieldnorm table once per posting, which repeats
/// the same search for every term a document holds.
fn build_fieldnorm_columns(
    doclen_columns: &[Vec<Option<u32>>],
) -> Result<Vec<Vec<Option<u8>>>, FlushError> {
    let mut columns = Vec::new();
    columns
        .try_reserve_exact(doclen_columns.len())
        .map_err(|_| FlushError::Allocation {
            resource: "fieldnorm columns",
            count: doclen_columns.len(),
        })?;
    for doclens in doclen_columns {
        let mut column = Vec::new();
        column
            .try_reserve_exact(doclens.len())
            .map_err(|_| FlushError::Allocation {
                resource: "fieldnorm span",
                count: doclens.len(),
            })?;
        column.extend(doclens.iter().map(|length| length.map(fieldnorm_to_id)));
        columns.push(column);
    }
    Ok(columns)
}

fn build_id_map_inputs<'a>(
    documents: &'a [FlushDocumentInput<'a>],
    first_doc_ord: u32,
    span: usize,
    document_ords: &[u32],
) -> Result<Vec<Option<IdMapEntryInput<'a>>>, FlushError> {
    let mut entries = filled_vec(span, None, "IDMAP span")?;
    for (&doc_ord, document) in document_ords.iter().zip(documents) {
        let relative =
            doc_ord
                .checked_sub(first_doc_ord)
                .ok_or(FlushError::ArithmeticOverflow {
                    field: "IDMAP relative document index",
                })?;
        let relative = usize::try_from(relative).map_err(|_| FlushError::ArithmeticOverflow {
            field: "IDMAP relative document host index",
        })?;
        let slot = entries
            .get_mut(relative)
            .ok_or(FlushError::ArithmeticOverflow {
                field: "IDMAP document span",
            })?;
        *slot = Some(IdMapEntryInput::new(
            document.document_id,
            document.content_hash,
        ));
    }
    Ok(entries)
}

/// Check every token row the seal partitions, in flush row order, and return
/// how many there are. The rows are not collected: the partition reads them
/// straight from the accumulator's columns.
fn validate_flush_rows<A: TokenAnalyzer>(
    accumulator: &ColumnarAccumulator<A>,
) -> Result<usize, FlushError> {
    let mut row_count = 0_usize;
    for field in accumulator.fields() {
        if field.term_ids().len() != field.doc_ords().len()
            || field
                .positions()
                .is_some_and(|positions| positions.len() != field.term_ids().len())
        {
            return Err(FlushError::InvalidTokenColumn {
                field_ord: field.field_ord(),
                detail: "parallel token column length drift",
            });
        }
        let mut previous_doc = None;
        let mut completed_index = 0_usize;
        for index in 0..field.term_ids().len() {
            let term_id = field.term_ids()[index];
            let doc_ord = field.doc_ords()[index];
            if usize::try_from(term_id).map_or(true, |id| id >= accumulator.terms().len()) {
                return Err(FlushError::TermIdOutOfRange {
                    field_ord: field.field_ord(),
                    term_id,
                });
            }
            if accumulator.terms().field_and_term(term_id).0 != field.field_ord() {
                return Err(FlushError::InvalidTokenColumn {
                    field_ord: field.field_ord(),
                    detail: "term interner field namespace drift",
                });
            }
            if previous_doc.is_some_and(|previous| doc_ord < previous) {
                return Err(FlushError::InvalidTokenColumn {
                    field_ord: field.field_ord(),
                    detail: "token document ordinals descend",
                });
            }
            while accumulator
                .document_ords()
                .get(completed_index)
                .is_some_and(|completed| *completed < doc_ord)
            {
                completed_index += 1;
            }
            if accumulator.document_ords().get(completed_index) != Some(&doc_ord) {
                return Err(FlushError::InvalidTokenColumn {
                    field_ord: field.field_ord(),
                    detail: "token references an incomplete document",
                });
            }
            previous_doc = Some(doc_ord);
        }
        row_count = row_count.checked_add(field.term_ids().len()).ok_or(
            FlushError::ArithmeticOverflow {
                field: "token row count",
            },
        )?;
    }
    Ok(row_count)
}

/// Validate the accumulator's token rows and stably partition them by term.
/// [`FlushMode::Scalar`] partitions the whole row order as one chunk.
fn partition_flush_rows<A: TokenAnalyzer>(
    accumulator: &ColumnarAccumulator<A>,
    mode: FlushMode,
) -> Result<ChunkedRadixPartition, FlushError> {
    let row_count = validate_flush_rows(accumulator)?;
    let mut spans = Vec::new();
    spans
        .try_reserve_exact(accumulator.fields().len())
        .map_err(|_| FlushError::Allocation {
            resource: "token column spans",
            count: accumulator.fields().len(),
        })?;
    spans.extend(accumulator.fields().iter().map(FlushTokenSpan::of_field));
    let chunk_count = match mode {
        #[cfg(feature = "parallel")]
        FlushMode::Automatic => rayon::current_num_threads()
            .min(row_count.div_ceil(PARALLEL_RADIX_ROWS_PER_CHUNK))
            .max(1),
        #[cfg(not(feature = "parallel"))]
        FlushMode::Automatic => {
            let _ = PARALLEL_RADIX_ROWS_PER_CHUNK;
            1
        }
        FlushMode::Scalar => 1,
    };
    stable_radix_partition_spans(&spans, row_count, accumulator.terms().len(), chunk_count)
}

/// The spans holding rows `start..end` of the concatenation of `spans`.
fn flush_token_spans<'a>(
    spans: &[FlushTokenSpan<'a>],
    start: usize,
    end: usize,
) -> Result<Vec<FlushTokenSpan<'a>>, FlushError> {
    let mut chunk = Vec::new();
    let mut span_start = 0_usize;
    for span in spans {
        let span_end =
            span_start
                .checked_add(span.len())
                .ok_or(FlushError::ArithmeticOverflow {
                    field: "token span row range",
                })?;
        let from = start.max(span_start);
        let to = end.min(span_end);
        if from < to {
            let part = span.slice(from - span_start..to - span_start).ok_or(
                FlushError::InvalidTokenColumn {
                    field_ord: 0,
                    detail: "parallel token column length drift",
                },
            )?;
            chunk.try_reserve(1).map_err(|_| FlushError::Allocation {
                resource: "radix chunk token spans",
                count: spans.len(),
            })?;
            chunk.push(part);
        }
        span_start = span_end;
    }
    if start > end || end > span_start {
        return Err(FlushError::ArithmeticOverflow {
            field: "radix chunk row range",
        });
    }
    Ok(chunk)
}

/// Stably partition the rows of `spans` (`row_count` in all) by dense term id,
/// as `chunk_count` contiguous chunks partitioned in parallel. Each chunk is
/// sorted straight from its column spans into its own output, so no row-order
/// copy, per-thread copy or merged copy of the rows is ever made.
fn stable_radix_partition_spans(
    spans: &[FlushTokenSpan<'_>],
    row_count: usize,
    term_count: usize,
    chunk_count: usize,
) -> Result<ChunkedRadixPartition, FlushError> {
    let chunk_count = chunk_count.max(1).min(row_count.max(1));
    let local_range_bytes = chunk_count
        .checked_mul(term_count)
        .and_then(|count| count.checked_mul(std::mem::size_of::<usize>()));
    let chunk_count =
        if local_range_bytes.is_none_or(|bytes| bytes > MAX_PARALLEL_RADIX_RANGE_BYTES) {
            1
        } else {
            chunk_count
        };
    let chunk_len = row_count.div_ceil(chunk_count).max(1);
    let chunk_total = row_count.div_ceil(chunk_len).max(1);
    let partition_chunk = |chunk: usize| -> Result<RadixPartition, FlushError> {
        let start = chunk
            .checked_mul(chunk_len)
            .ok_or(FlushError::ArithmeticOverflow {
                field: "radix chunk start",
            })?;
        let end = start.saturating_add(chunk_len).min(row_count);
        let chunk_spans = flush_token_spans(spans, start, end)?;
        stable_radix_partition_rows(
            chunk_spans.iter().copied().flat_map(FlushTokenSpan::rows),
            end - start,
            term_count,
        )
    };
    let chunks = if chunk_total == 1 {
        vec![partition_chunk(0)?]
    } else {
        #[cfg(feature = "parallel")]
        {
            (0..chunk_total)
                .into_par_iter()
                .map(partition_chunk)
                .collect::<Result<Vec<_>, FlushError>>()?
        }
        #[cfg(not(feature = "parallel"))]
        {
            (0..chunk_total)
                .map(partition_chunk)
                .collect::<Result<Vec<_>, FlushError>>()?
        }
    };
    Ok(ChunkedRadixPartition { chunks })
}

/// Stably partition one chunk in two passes over the borrowed columns.
/// The histogram also establishes the row width before any rows are stored.
/// The same array serves as counts, write cursors, then cumulative ends.
fn stable_radix_partition_rows<I>(
    rows: I,
    row_count: usize,
    term_count: usize,
) -> Result<RadixPartition, FlushError>
where
    I: Iterator<Item = FlushTokenRow> + Clone,
{
    let mut ends = filled_vec(term_count, 0_usize, "radix term ends")?;
    let mut doc_bits = 0;
    let mut position_bits = 0;
    for row in rows.clone() {
        let term_id = usize::try_from(row.term_id).map_err(|_| FlushError::TermIdOutOfRange {
            field_ord: 0,
            term_id: row.term_id,
        })?;
        let count = ends.get_mut(term_id).ok_or(FlushError::TermIdOutOfRange {
            field_ord: 0,
            term_id: row.term_id,
        })?;
        *count = count.checked_add(1).ok_or(FlushError::ArithmeticOverflow {
            field: "radix histogram count",
        })?;
        doc_bits |= row.doc_ord;
        position_bits |= row.position;
    }

    let mut cursor = 0_usize;
    for end in &mut ends {
        let count = std::mem::replace(end, cursor);
        cursor = cursor
            .checked_add(count)
            .ok_or(FlushError::ArithmeticOverflow {
                field: "radix prefix sum",
            })?;
    }
    if cursor != row_count {
        return Err(FlushError::ArithmeticOverflow {
            field: "radix prefix coverage",
        });
    }

    let sorted = if u16::try_from(doc_bits | position_bits).is_err() {
        Occurrences::Wide(scatter_occurrences(rows, row_count, &mut ends, |row| {
            Ok(TermOccurrence::from(row))
        })?)
    } else if position_bits == 0 {
        Occurrences::ZeroPositions(scatter_occurrences(rows, row_count, &mut ends, |row| {
            compact_component(row.doc_ord)
        })?)
    } else {
        Occurrences::Short(scatter_occurrences(rows, row_count, &mut ends, |row| {
            Ok([
                compact_component(row.doc_ord)?,
                compact_component(row.position)?,
            ])
        })?)
    };
    if ends.last().copied().unwrap_or(0) != row_count || !ends.is_sorted() {
        return Err(FlushError::ArithmeticOverflow {
            field: "radix partition coverage",
        });
    }
    Ok(RadixPartition { rows: sorted, ends })
}

fn compact_component(value: u32) -> Result<u16, FlushError> {
    u16::try_from(value).map_err(|_| FlushError::ArithmeticOverflow {
        field: "radix compact occurrence",
    })
}

/// Scatter directly into the chosen width. Stepping each cursor in source
/// order preserves equal-term document and position order, even at chunk cuts.
fn scatter_occurrences<T: Default + Clone>(
    rows: impl Iterator<Item = FlushTokenRow>,
    row_count: usize,
    ends: &mut [usize],
    pack: impl Fn(FlushTokenRow) -> Result<T, FlushError>,
) -> Result<Vec<T>, FlushError> {
    let mut output = filled_vec(row_count, T::default(), "radix output")?;
    for row in rows {
        let destination =
            ends.get_mut(row.term_id as usize)
                .ok_or(FlushError::TermIdOutOfRange {
                    field_ord: 0,
                    term_id: row.term_id,
                })?;
        let slot = output
            .get_mut(*destination)
            .ok_or(FlushError::ArithmeticOverflow {
                field: "radix scatter destination",
            })?;
        *slot = pack(row)?;
        *destination += 1;
    }
    Ok(output)
}

type OrderedTermStreams<'a> = (Vec<u8>, Vec<u8>, Vec<u8>, Vec<TermInput<'a>>);

fn encode_ordered_term_streams<'a, A: TokenAnalyzer>(
    accumulator: &'a ColumnarAccumulator<A>,
    partition: &ChunkedRadixPartition,
    lease_docid_base: u64,
    docid_lo: u64,
    doclen_columns: &[Vec<Option<u32>>],
    fieldnorm_columns: Option<&[Vec<Option<u8>>]>,
) -> Result<OrderedTermStreams<'a>, FlushError> {
    let sorted_ids = accumulator.terms().sorted_ids();
    let mut postings_bytes = Vec::new();
    let mut positions_bytes = Vec::new();
    let mut blockmax_bytes = Vec::new();
    let mut inputs = Vec::new();
    inputs
        .try_reserve_exact(sorted_ids.len())
        .map_err(|_| FlushError::Allocation {
            resource: "TERMDICT inputs",
            count: sorted_ids.len(),
        })?;
    let mut rows = Vec::new();

    for term_id_u32 in sorted_ids {
        partition.term_slices(term_id_u32, &mut rows)?;
        if rows.is_empty() {
            return Err(FlushError::TermHasNoRows {
                term_id: term_id_u32,
            });
        }
        let field_ord = accumulator.terms().field_and_term(term_id_u32).0;
        let field_index = accumulator
            .fields()
            .binary_search_by_key(&field_ord, FieldTokenColumns::field_ord)
            .map_err(|_| FlushError::InvalidTokenColumn {
                field_ord,
                detail: "term references a non-indexed field",
            })?;
        let field = &accumulator.fields()[field_index];
        let (postings, positions) = build_term_rows(
            term_id_u32,
            &rows,
            lease_docid_base,
            field.positions().is_some(),
        )?;
        let field_doclens =
            doclen_columns
                .get(field_index)
                .ok_or(FlushError::InvalidTokenColumn {
                    field_ord,
                    detail: "missing DOCLEN source column",
                })?;
        let (field_ord, term) = accumulator.terms().field_and_term(term_id_u32);
        if let Some(fieldnorm_columns) = fieldnorm_columns {
            let field_fieldnorms =
                fieldnorm_columns
                    .get(field_index)
                    .ok_or(FlushError::InvalidTokenColumn {
                        field_ord,
                        detail: "missing fieldnorm source column",
                    })?;
            append_canonical_term(
                &mut postings_bytes,
                &mut positions_bytes,
                &mut blockmax_bytes,
                &mut inputs,
                field_ord,
                term,
                &postings,
                positions.as_deref(),
                |global_docid| span_column_value(field_fieldnorms, docid_lo, global_docid),
            )?;
        } else {
            append_canonical_term(
                &mut postings_bytes,
                &mut positions_bytes,
                &mut blockmax_bytes,
                &mut inputs,
                field_ord,
                term,
                &postings,
                positions.as_deref(),
                |global_docid| {
                    span_column_value(field_doclens, docid_lo, global_docid).map(fieldnorm_to_id)
                },
            )?;
        }
    }
    Ok((postings_bytes, positions_bytes, blockmax_bytes, inputs))
}

/// The value `column`, indexed from `docid_lo` like DOCLEN, holds for
/// `global_docid`; `None` outside the span or at a hole.
fn span_column_value<T: Copy>(column: &[Option<T>], docid_lo: u64, global_docid: u32) -> Option<T> {
    let relative = u64::from(global_docid).checked_sub(docid_lo)?;
    let relative = usize::try_from(relative).ok()?;
    column.get(relative).copied().flatten()
}

fn encode_delta_term_streams<'a>(
    snapshot: &'a DeltaSnapshot,
    docid_lo: u64,
    expected_field_ords: &[u16],
    doclen_columns: &[Vec<Option<u32>>],
) -> Result<OrderedTermStreams<'a>, FlushError> {
    let term_count = snapshot.segment().term_count();
    let mut postings_bytes = Vec::new();
    let mut positions_bytes = Vec::new();
    let mut blockmax_bytes = Vec::new();
    let mut inputs = Vec::new();
    inputs
        .try_reserve_exact(term_count)
        .map_err(|_| FlushError::Allocation {
            resource: "Delta TERMDICT inputs",
            count: term_count,
        })?;

    for term in snapshot.ordered_terms() {
        let field_ord = term.field_ord();
        let field_index = expected_field_ords.binary_search(&field_ord).map_err(|_| {
            FlushError::InvalidTokenColumn {
                field_ord,
                detail: "Delta term references a non-indexed field",
            }
        })?;
        let field_doclens =
            doclen_columns
                .get(field_index)
                .ok_or(FlushError::InvalidTokenColumn {
                    field_ord,
                    detail: "missing Delta DOCLEN source column",
                })?;
        let stores_positions = snapshot
            .schema()
            .fields
            .get(usize::from(field_ord))
            .is_some_and(|field| {
                matches!(
                    field.kind,
                    FieldKind::Text {
                        positions: true,
                        ..
                    }
                )
            });
        let live_doc_freq = term.live_doc_freq();
        if live_doc_freq == 0 {
            continue;
        }
        let mut postings = Vec::new();
        postings
            .try_reserve_exact(live_doc_freq)
            .map_err(|_| FlushError::Allocation {
                resource: "Delta term postings",
                count: live_doc_freq,
            })?;
        let mut positions = stores_positions.then(Vec::new);
        for posting in term.postings() {
            if !term.is_live(posting) {
                continue;
            }
            postings.push(Posting::new(posting.global_docid, posting.frequency));
            if let Some(values) = &mut positions {
                let count = usize::try_from(posting.frequency).map_err(|_| {
                    FlushError::ArithmeticOverflow {
                        field: "Delta term position count",
                    }
                })?;
                values
                    .try_reserve(count)
                    .map_err(|_| FlushError::Allocation {
                        resource: "Delta term positions",
                        count,
                    })?;
                let resolved = term
                    .positions(posting)
                    .ok_or(FlushError::InvalidTokenColumn {
                        field_ord,
                        detail: "position-indexed live Delta posting omitted positions",
                    })?;
                values.extend(resolved);
            }
        }
        append_canonical_term(
            &mut postings_bytes,
            &mut positions_bytes,
            &mut blockmax_bytes,
            &mut inputs,
            field_ord,
            term.term(),
            &postings,
            positions.as_deref(),
            |global_docid| {
                span_column_value(field_doclens, docid_lo, global_docid).map(fieldnorm_to_id)
            },
        )?;
    }
    Ok((postings_bytes, positions_bytes, blockmax_bytes, inputs))
}

/// `fieldnorm_for_doc` yields a posting's BLOCKMAX fieldnorm id, `None` for a
/// document without a DOCLEN length in this field.
#[allow(clippy::too_many_arguments)]
fn append_canonical_term<'a, F>(
    postings_bytes: &mut Vec<u8>,
    positions_bytes: &mut Vec<u8>,
    blockmax_bytes: &mut Vec<u8>,
    inputs: &mut Vec<TermInput<'a>>,
    field_ord: u16,
    term: &'a [u8],
    postings: &[Posting],
    positions: Option<&[u32]>,
    fieldnorm_for_doc: F,
) -> Result<(), FlushError>
where
    F: FnMut(u32) -> Option<u8>,
{
    let (encoded_postings, encoded_blockmax) =
        EncodedPostingList::encode_with_block_max(postings, fieldnorm_for_doc)?;
    let positions_span = if let Some(values) = positions {
        let start = positions_bytes.len();
        let offset = durable_len(positions_bytes, "POSITIONS span")?;
        EncodedPositionList::append_with_limits(
            positions_bytes,
            postings,
            values,
            PositionListLimits::default(),
        )?;
        Some(ByteSpan::new(
            offset,
            durable_len(&positions_bytes[start..], "POSITIONS span")?,
        ))
    } else {
        None
    };
    let postings_span = append_span(postings_bytes, encoded_postings.as_bytes(), "POSTINGS span")?;
    let blockmax_span = append_span(blockmax_bytes, encoded_blockmax.as_bytes(), "BLOCKMAX span")?;
    let doc_freq = encoded_postings.doc_freq();
    let metadata = positions_span.map_or_else(
        || TermMetadata::without_positions(doc_freq, postings_span, blockmax_span),
        |positions_span| {
            TermMetadata::with_positions(doc_freq, postings_span, positions_span, blockmax_span)
        },
    );
    inputs.push(TermInput::new(field_ord, term, metadata));
    Ok(())
}

/// Build one term's postings (and positions) from its row slices, which are
/// the term's rows in source order when read one after another.
fn build_term_rows(
    term_id: u32,
    slices: &[OccurrenceSlice<'_>],
    lease_docid_base: u64,
    stores_positions: bool,
) -> Result<(Vec<Posting>, Option<Vec<u32>>), FlushError> {
    let rows = || slices.iter().flat_map(OccurrenceSlice::iter);
    let row_count = slices.iter().map(OccurrenceSlice::len).sum::<usize>();
    let mut posting_count = 0_usize;
    let mut previous_doc = None;
    for row in rows() {
        if previous_doc != Some(row.doc_ord) {
            posting_count += 1;
            previous_doc = Some(row.doc_ord);
        }
    }
    let posting_count = posting_count.max(1);
    let mut postings = Vec::new();
    postings
        .try_reserve_exact(posting_count)
        .map_err(|_| FlushError::Allocation {
            resource: "term postings",
            count: posting_count,
        })?;
    let mut positions = if stores_positions {
        let mut values = Vec::new();
        values
            .try_reserve_exact(row_count)
            .map_err(|_| FlushError::Allocation {
                resource: "term positions",
                count: row_count,
            })?;
        Some(values)
    } else {
        None
    };
    let first = rows().next().ok_or(FlushError::TermHasNoRows { term_id })?;
    let mut current_doc = first.doc_ord;
    let mut frequency = 0_u32;
    let mut previous_position = None;
    for (index, row) in rows().enumerate() {
        if row.doc_ord < current_doc {
            return Err(FlushError::NonAscendingTermDocuments {
                term_id,
                index,
                previous: current_doc,
                current: row.doc_ord,
            });
        }
        if row.doc_ord != current_doc {
            postings.push(Posting::new(
                u32::try_from(rebase_doc_id(lease_docid_base, current_doc)?).map_err(|_| {
                    FlushError::DocumentIdOverflow {
                        lease_docid_base,
                        doc_ord: current_doc,
                    }
                })?,
                frequency,
            ));
            current_doc = row.doc_ord;
            frequency = 0;
            previous_position = None;
        }
        if let Some(previous) = previous_position
            && row.position < previous
        {
            return Err(FlushError::NonAscendingPositions {
                term_id,
                doc_ord: row.doc_ord,
                previous,
                current: row.position,
            });
        }
        frequency = frequency
            .checked_add(1)
            .ok_or(FlushError::TermFrequencyOverflow {
                term_id,
                doc_ord: row.doc_ord,
            })?;
        if let Some(positions) = &mut positions {
            positions.push(row.position);
            previous_position = Some(row.position);
        }
    }
    postings.push(Posting::new(
        u32::try_from(rebase_doc_id(lease_docid_base, current_doc)?).map_err(|_| {
            FlushError::DocumentIdOverflow {
                lease_docid_base,
                doc_ord: current_doc,
            }
        })?,
        frequency,
    ));
    Ok((postings, positions))
}

fn append_span(
    output: &mut Vec<u8>,
    bytes: &[u8],
    field: &'static str,
) -> Result<ByteSpan, FlushError> {
    let offset = durable_len(output, field)?;
    output
        .try_reserve(bytes.len())
        .map_err(|_| FlushError::Allocation {
            resource: field,
            count: bytes.len(),
        })?;
    output.extend_from_slice(bytes);
    Ok(ByteSpan::new(offset, durable_len(bytes, field)?))
}

fn filled_vec<T: Clone>(
    len: usize,
    value: T,
    resource: &'static str,
) -> Result<Vec<T>, FlushError> {
    let mut output = Vec::new();
    output
        .try_reserve_exact(len)
        .map_err(|_| FlushError::Allocation {
            resource,
            count: len,
        })?;
    output.resize(len, value);
    Ok(output)
}

// ---------------------------------------------------------------------------
// Q1 docid allocation and shard routing (bd-quill-e1-scribe-bejd.6)
// ---------------------------------------------------------------------------

/// Width of one docid lease block in global docids (Q1 §2).
///
/// Exactly one tombstone `chunk_id` of 65,536 contiguous docids. A lease never
/// crosses a block boundary, and its ordinals are relative to the block base.
pub const DOCID_LEASE_BLOCK: u64 = DOC_ORDS_PER_LEASE as u64;

/// One recorded lease grant in the allocator's append-only session log.
///
/// The log is the deterministic witness replay suites compare: two sessions
/// fed the same routed batch sequence must produce identical grant vectors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LeaseGrant {
    /// Zero-based shard that received the lease.
    pub shard: usize,
    /// Global docid at ordinal zero of the lease's block (always
    /// 65,536-aligned); the value spans report as [`DocIdSpan::lease_base`].
    pub lease_base: u64,
    /// First ordinal of the block the lease covers: the session watermark's
    /// offset inside the block, zero for every lease after a block boundary.
    pub first_ord: u32,
    /// Monotone grant sequence within the allocator session.
    pub grant_seq: u64,
}

impl LeaseGrant {
    /// Global docid of the first document the lease can issue.
    #[must_use]
    pub const fn first_docid(&self) -> u64 {
        self.lease_base + self.first_ord as u64
    }
}

/// One contiguous run of docids allocated inside a single lease block.
///
/// A span never crosses a lease boundary (Q1 R1); when a batch exhausts a
/// lease mid-batch the allocator ends the span, cuts, and continues in a
/// freshly granted lease. Every span after the first in one batch therefore
/// starts at ordinal zero of a new lease, and the ingest driver MUST seal the
/// accumulator before starting it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DocIdSpan {
    /// Global docid of the lease block's ordinal zero. This is the value the
    /// flush stage consumes as [`FlushSegmentInput::lease_docid_base`].
    pub lease_base: u64,
    /// First allocated lease-relative ordinal.
    pub ord_start: u32,
    /// Number of consecutive ordinals allocated.
    pub len: u32,
}

impl DocIdSpan {
    /// Global docid of the first document in the span.
    #[must_use]
    pub const fn global_first(&self) -> u64 {
        self.lease_base + self.ord_start as u64
    }

    /// Global docid one past the last document in the span.
    #[must_use]
    pub const fn global_end(&self) -> u64 {
        self.lease_base + self.ord_start as u64 + self.len as u64
    }
}

/// Docids allocated for one routed batch, as one or more lease-local spans.
///
/// Most batches fit the shard's live lease and yield exactly one span. A
/// batch that crosses a lease boundary yields multiple spans; the driver must
/// perform the R1 segment cut between consecutive spans.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchDocIds {
    spans: Vec<DocIdSpan>,
}

impl BatchDocIds {
    /// Allocated spans in allocation order; never empty.
    #[must_use]
    pub fn spans(&self) -> &[DocIdSpan] {
        &self.spans
    }

    /// Whether the batch crossed a lease boundary (an R1 cut is required
    /// before each span after the first).
    #[must_use]
    pub fn crossed_lease(&self) -> bool {
        self.spans.len() > 1
    }

    /// Total docids allocated across all spans.
    #[must_use]
    pub fn len(&self) -> u64 {
        self.spans.iter().map(|span| u64::from(span.len)).sum()
    }

    /// Whether the batch allocated no docids. Always false for a successful
    /// allocation; provided for exhaustive match ergonomics.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.spans.is_empty()
    }
}

/// Per-grant burn accounting emitted when an allocator session ends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LeaseBurnRecord {
    /// Zero-based shard that held the lease.
    pub shard: usize,
    /// Global docid at ordinal zero of the lease's block.
    pub lease_base: u64,
    /// Docids consumed by documents before the session ended.
    pub used: u32,
    /// Claimed docids never issued (never reusable — Q1-d). Zero for the
    /// frontier lease, which reserves only what it issues.
    pub burned: u32,
}

/// Whole-session lease accounting returned by [`DocIdAllocator::end_session`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct LeaseBurnReport {
    /// One record per grant in grant order.
    pub records: Vec<LeaseBurnRecord>,
    /// Total docids the session's leases reserved (`total_used + total_burned`).
    pub total_leased: u64,
    /// Total docids consumed by documents.
    pub total_used: u64,
    /// Total docids burned: reserved lease tails never issued (Q1-d).
    pub total_burned: u64,
    /// Watermark the next session must open from; never decreases.
    pub final_watermark: u64,
}

/// Typed failures from [`DocIdAllocator`].
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum DocIdAllocatorError {
    /// An allocator must serve at least one shard.
    #[error("shard count must be at least one")]
    ZeroShards,
    /// The shard id is outside the session's configured shard count.
    #[error("shard {shard} is outside the configured shard count {shard_count}")]
    UnknownShard {
        /// Rejected shard id.
        shard: usize,
        /// Session shard count.
        shard_count: usize,
    },
    /// Empty batches must not reach docid allocation.
    #[error("cannot allocate docids for an empty batch")]
    EmptyAllocation,
    /// The u32 payload domain is exhausted; deep compaction (reserved, not
    /// implemented at 1.0) is the documented escape hatch (Q1 §2).
    #[error("docid space exhausted: lease block base {base} would leave the u32 payload domain")]
    DocIdSpaceExhausted {
        /// Block base that could not be granted.
        base: u64,
    },
    /// The session was ended; its lease tails are burned and no further
    /// docids may issue from it (Q1-d).
    #[error("allocator session is closed; its lease tails are burned")]
    SessionClosed,
}

/// Per-shard live lease state.
#[derive(Debug, Clone, Copy)]
struct ShardLease {
    base_docid: u64,
    next_ord: u32,
}

/// Keeper-side monotone docid allocator implementing the Q1 lease discipline
/// (`docs/contracts/quill-q1-docid-discipline.md` §2).
///
/// One allocator serves one writer session. It opens from the manifest's
/// persisted `docid_high_watermark` and never issues a docid below it. A
/// shard's lease starts at the watermark (or the next block boundary, see
/// below), may grow to the end of its [`DOCID_LEASE_BLOCK`], and is reused
/// across watch-mode batches.
///
/// Only the *frontier* lease — the most recently granted one — reserves
/// lazily: nothing lies above it, so it reserves exactly what it issues and
/// the watermark is the exact allocation frontier. Before another shard's
/// lease may start, the frontier lease claims the rest of its block, so
/// concurrently live leases stay disjoint. When the session ends, the
/// claimed but unissued tail of every other live lease is burned, never
/// reused (Q1-d); the frontier lease burns nothing. A session that writes
/// through one shard therefore burns nothing at all. Short sessions (one per
/// fsfs watch publication, delete, or append; an incremental library indexer)
/// used to burn up to a block each, which merges stored as dense DOCLEN/IDMAP
/// holes (bd-k07zw, #41) and which exhausts the u32 docid space after 65,536
/// sessions.
///
/// The watermark advances when docids are reserved, so a crash mid-session
/// lands recovery on a watermark that covers every docid reserved before the
/// last publish — no end-of-session manifest write is required for safety.
/// Docids reserved after the last publish appear in no published artifact.
/// The value to persist at the next manifest publish is [`Self::watermark`].
#[derive(Debug)]
pub struct DocIdAllocator {
    shard_count: usize,
    next_unreserved: u64,
    /// Shard holding the frontier lease, which ends at `next_unreserved`.
    frontier_shard: Option<usize>,
    grant_seq: u64,
    leases: Vec<Option<ShardLease>>,
    grants: Vec<LeaseGrant>,
    open: bool,
    trace_grants: bool,
}

impl DocIdAllocator {
    pub(crate) fn speculative_clone(&self) -> Self {
        Self {
            shard_count: self.shard_count,
            next_unreserved: self.next_unreserved,
            frontier_shard: self.frontier_shard,
            grant_seq: self.grant_seq,
            leases: self.leases.clone(),
            grants: self.grants.clone(),
            open: self.open,
            trace_grants: false,
        }
    }

    pub(crate) fn commit_speculative_grants(&mut self, prior_grant_count: usize) {
        debug_assert!(prior_grant_count <= self.grants.len());
        self.trace_grants = true;
        if let Some(committed) = self.grants.get(prior_grant_count..) {
            for grant in committed {
                Self::trace_grant(*grant);
            }
        }
    }

    /// Open a session allocator at the manifest's persisted watermark.
    ///
    /// The first lease starts exactly at the watermark, inside its block when
    /// the watermark is not block-aligned; nothing is skipped. The Keeper
    /// manifest validator guarantees the watermark is at or above every
    /// published docid, so the lease can collide with no live document.
    ///
    /// # Errors
    ///
    /// Returns [`DocIdAllocatorError::ZeroShards`] for a zero shard count.
    pub fn open(manifest_watermark: u64, shard_count: usize) -> Result<Self, DocIdAllocatorError> {
        if shard_count == 0 {
            return Err(DocIdAllocatorError::ZeroShards);
        }
        Ok(Self {
            shard_count,
            next_unreserved: manifest_watermark,
            frontier_shard: None,
            grant_seq: 0,
            leases: vec![None; shard_count],
            grants: Vec::new(),
            open: true,
            trace_grants: true,
        })
    }

    /// Number of shards this session allocates for.
    #[must_use]
    pub const fn shard_count(&self) -> usize {
        self.shard_count
    }

    /// Watermark to persist in the manifest at the next publish.
    ///
    /// The first docid no lease has reserved. It advances as the frontier
    /// lease issues docids, and to a block end when the frontier lease claims
    /// its block for another shard's grant. It never decreases, so persisting
    /// it at any point preserves Q1-d across crashes.
    #[must_use]
    pub const fn watermark(&self) -> u64 {
        self.next_unreserved
    }

    /// Append-only log of every lease grant this session, in grant order.
    #[must_use]
    pub fn lease_grants(&self) -> &[LeaseGrant] {
        &self.grants
    }

    /// Live lease state of one shard as `(lease_base, next_free_ordinal)`, or
    /// `None` when the shard holds no lease yet.
    #[must_use]
    pub fn live_lease(&self, shard: usize) -> Option<(u64, u32)> {
        self.leases
            .get(shard)
            .and_then(|lease| lease.map(|live| (live.base_docid, live.next_ord)))
    }

    /// Docids [`Self::alloc_batch`] can issue to `shard` as one span, without
    /// an R1 cut: the rest of the shard's live lease, or of the block a fresh
    /// lease would start in. Zero once the docid space is exhausted.
    #[must_use]
    pub fn contiguous_capacity(&self, shard: usize) -> u32 {
        if let Some(lease) = self.leases.get(shard).copied().flatten()
            && lease.next_ord < DOC_ORDS_PER_LEASE
        {
            return DOC_ORDS_PER_LEASE - lease.next_ord;
        }
        let start = self.next_grant_start(shard);
        if start > u64::from(u32::MAX) {
            return 0;
        }
        u32::try_from(DOCID_LEASE_BLOCK - start % DOCID_LEASE_BLOCK).unwrap_or(0)
    }

    /// Allocate `count` docids for one batch routed to `shard`.
    ///
    /// Docids issue from the shard's live lease when one exists (watch-mode
    /// batch reuse); an exhausted or missing lease triggers a fresh grant.
    /// Spans never cross a lease boundary (R1): a batch larger than the
    /// remaining lease tail yields multiple spans, each after the first
    /// starting at ordinal zero of a newly granted lease.
    ///
    /// # Errors
    ///
    /// Returns [`DocIdAllocatorError`] for an unknown shard, an empty batch,
    /// a closed session, or u32 docid-space exhaustion.
    pub fn alloc_batch(
        &mut self,
        shard: usize,
        count: u32,
    ) -> Result<BatchDocIds, DocIdAllocatorError> {
        self.ensure_usable(shard)?;
        if count == 0 {
            return Err(DocIdAllocatorError::EmptyAllocation);
        }
        let mut remaining = count;
        let mut spans = Vec::new();
        while remaining > 0 {
            let lease = self.ensure_lease(shard)?;
            let free = DOC_ORDS_PER_LEASE - lease.next_ord;
            let take = free.min(remaining);
            let span = DocIdSpan {
                lease_base: lease.base_docid,
                ord_start: lease.next_ord,
                len: take,
            };
            lease.next_ord += take;
            remaining -= take;
            spans.push(span);
            if self.frontier_shard == Some(shard) {
                self.next_unreserved = span.global_end();
            }
        }
        Ok(BatchDocIds { spans })
    }

    /// Allocate one fresh global docid for `shard` (the upsert path: allocate
    /// a new docid, then tombstone the old one found via the IDHASH probe).
    ///
    /// # Errors
    ///
    /// Returns the same typed failures as [`Self::alloc_batch`].
    pub fn alloc_one(&mut self, shard: usize) -> Result<u64, DocIdAllocatorError> {
        let batch = self.alloc_batch(shard, 1)?;
        Ok(batch.spans[0].global_first())
    }

    /// End the session: burn the claimed but unissued tail of every live
    /// lease except the frontier lease (Q1-d) and return whole-session lease
    /// accounting. The allocator is closed; further allocation returns
    /// [`DocIdAllocatorError::SessionClosed`].
    #[must_use]
    pub fn end_session(&mut self) -> LeaseBurnReport {
        self.open = false;
        let mut report = LeaseBurnReport {
            final_watermark: self.next_unreserved,
            ..LeaseBurnReport::default()
        };
        for grant in &self.grants {
            let live = self.leases[grant.shard].filter(|live| live.base_docid == grant.lease_base);
            // A grant that is not the shard's live lease was necessarily
            // exhausted in place before its successor was granted.
            let issued_end = live.map_or(DOC_ORDS_PER_LEASE, |live| live.next_ord);
            let used = issued_end - grant.first_ord;
            let burned = if live.is_some() && self.frontier_shard != Some(grant.shard) {
                DOC_ORDS_PER_LEASE - issued_end
            } else {
                0
            };
            report.records.push(LeaseBurnRecord {
                shard: grant.shard,
                lease_base: grant.lease_base,
                used,
                burned,
            });
            report.total_leased += u64::from(used) + u64::from(burned);
            report.total_used += u64::from(used);
            report.total_burned += u64::from(burned);
        }
        report
    }

    /// First docid of the next lease granted to `shard`. A frontier lease
    /// held by another shard first claims the rest of its block, so the new
    /// lease starts at the next block boundary; otherwise it starts exactly
    /// at the watermark.
    const fn next_grant_start(&self, shard: usize) -> u64 {
        let offset = self.next_unreserved % DOCID_LEASE_BLOCK;
        match self.frontier_shard {
            Some(frontier) if frontier != shard && offset != 0 => {
                self.next_unreserved - offset + DOCID_LEASE_BLOCK
            }
            _ => self.next_unreserved,
        }
    }

    fn ensure_usable(&self, shard: usize) -> Result<(), DocIdAllocatorError> {
        if !self.open {
            return Err(DocIdAllocatorError::SessionClosed);
        }
        if shard >= self.shard_count {
            return Err(DocIdAllocatorError::UnknownShard {
                shard,
                shard_count: self.shard_count,
            });
        }
        Ok(())
    }

    fn ensure_lease(&mut self, shard: usize) -> Result<&mut ShardLease, DocIdAllocatorError> {
        let needs_grant =
            self.leases[shard].is_none_or(|lease| lease.next_ord == DOC_ORDS_PER_LEASE);
        if needs_grant {
            self.grant_lease(shard)?;
        }
        Ok(self.leases[shard].as_mut().expect("lease just granted"))
    }

    fn grant_lease(&mut self, shard: usize) -> Result<(), DocIdAllocatorError> {
        let start = self.next_grant_start(shard);
        let offset = start % DOCID_LEASE_BLOCK;
        let base = start - offset;
        if base > u64::from(u32::MAX) - (DOCID_LEASE_BLOCK - 1) {
            return Err(DocIdAllocatorError::DocIdSpaceExhausted { base });
        }
        let first_ord =
            u32::try_from(offset).map_err(|_| DocIdAllocatorError::DocIdSpaceExhausted { base })?;
        let grant = LeaseGrant {
            shard,
            lease_base: base,
            first_ord,
            grant_seq: self.grant_seq,
        };
        self.grant_seq += 1;
        self.next_unreserved = start;
        self.frontier_shard = Some(shard);
        self.leases[shard] = Some(ShardLease {
            base_docid: base,
            next_ord: first_ord,
        });
        self.grants.push(grant);
        if self.trace_grants {
            Self::trace_grant(grant);
        }
        Ok(())
    }

    fn trace_grant(grant: LeaseGrant) {
        tracing::trace!(
            target: crate::tracing_conventions::TARGET,
            phase = "scribe.docid_lease_grant",
            shard_id = grant.shard,
            grant_seq = grant.grant_seq,
            lease_base = grant.lease_base,
            first_ord = grant.first_ord,
            "docid lease granted"
        );
    }
}

/// Typed failures from [`ShardRouter`].
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum ShardRouterError {
    /// A router must have at least one shard.
    #[error("shard count must be at least one")]
    ZeroShards,
    /// The requested shard count exceeds the configured clamp.
    #[error("shard count {requested} exceeds the configured maximum {max}")]
    TooManyShards {
        /// Requested shard count.
        requested: usize,
        /// Configured `max_ingest_shards` clamp.
        max: usize,
    },
}

/// Round-robin-by-batch shard router (Q1 §7, plan §5).
///
/// Whole batches of `IndexableDocument`s fan across `W` shard workers —
/// routing is by batch, never by document hash, so each batch keeps source
/// locality and its docids stay contiguous inside the shard's lease. In
/// `deterministic_ingest` mode the config resolves the shard count to one, so
/// docid assignment is a pure function of ingest order (`LabRuntime` suites and
/// replay rely on this).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardRouter {
    shard_count: usize,
    next_shard: usize,
}

impl ShardRouter {
    /// Build a router over `shard_count` workers, clamped by the configured
    /// `max_ingest_shards`.
    ///
    /// # Errors
    ///
    /// Returns [`ShardRouterError::ZeroShards`] for zero shards and
    /// [`ShardRouterError::TooManyShards`] above the configured clamp.
    pub fn new(shard_count: usize, max_ingest_shards: usize) -> Result<Self, ShardRouterError> {
        if shard_count == 0 {
            return Err(ShardRouterError::ZeroShards);
        }
        if shard_count > max_ingest_shards {
            return Err(ShardRouterError::TooManyShards {
                requested: shard_count,
                max: max_ingest_shards,
            });
        }
        Ok(Self {
            shard_count,
            next_shard: 0,
        })
    }

    /// Build a router from engine config plus an externally detected
    /// parallelism count. `deterministic_ingest` resolves to a single shard;
    /// otherwise the count is clamped to `1..=max_ingest_shards`.
    #[must_use]
    pub fn from_config(config: &crate::config::QuillConfig, detected_parallelism: usize) -> Self {
        Self {
            shard_count: config.resolved_ingest_shards(detected_parallelism),
            next_shard: 0,
        }
    }

    /// Shard that receives the next batch; advances the round-robin cursor.
    pub fn route_batch(&mut self) -> usize {
        let shard = self.next_shard;
        self.next_shard = (self.next_shard + 1) % self.shard_count;
        shard
    }

    /// Number of shard workers batches fan across.
    #[must_use]
    pub const fn shard_count(&self) -> usize {
        self.shard_count
    }

    /// Whether routing is deterministic-by-construction (single shard), as
    /// resolved from `deterministic_ingest`.
    #[must_use]
    pub const fn is_deterministic(&self) -> bool {
        self.shard_count == 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::delta::{DeltaFieldNorm, DeltaSegment, DeltaTermPosting};
    use crate::grimoire::TermDictionary;
    use crate::quiver::{IdHashSection, IdMapSection, PositionList, PostingList, StatsSection};
    use crate::schema::{CASS_SEMANTIC_SCHEMA, DEFAULT_SCHEMA, FSFS_CHUNK_SCHEMA, FieldDescriptor};
    use crate::segment::SegmentReader;
    #[cfg(feature = "tantivy-oracle")]
    use frankensearch_lexical::tantivy_crate::tokenizer::TokenStream;
    #[cfg(feature = "tantivy-oracle")]
    use serde_json::Value;
    use std::hash::BuildHasherDefault;

    #[cfg(feature = "tantivy-oracle")]
    const LANGUAGE_CONTRACT_FIXTURE: &str =
        include_str!("../../../tests/fixtures/quill_language_contract.json");
    #[cfg(feature = "tantivy-oracle")]
    const SHARED_CORPUS_FIXTURE: &str = include_str!("../../../tests/fixtures/corpus.json");

    /// Degenerate hasher: every key hashes to 0, forcing every intern through
    /// the `Many` collision-verification path.
    #[derive(Default)]
    struct ConstHasher;
    impl Hasher for ConstHasher {
        fn finish(&self) -> u64 {
            0
        }
        fn write(&mut self, _bytes: &[u8]) {}
    }
    type ConstBuild = BuildHasherDefault<ConstHasher>;

    fn rescanned_term_interner_bytes_reserved<S: BuildHasher>(interner: &TermInterner<S>) -> usize {
        let collision_ids = interner
            .buckets
            .values()
            .map(|bucket| match bucket {
                Bucket::One(_) => 0,
                Bucket::Many(entries) => entries.capacity() * std::mem::size_of::<BucketEntry>(),
            })
            .sum::<usize>();
        interner
            .arena
            .bytes_reserved()
            .saturating_add(
                interner
                    .spans
                    .capacity()
                    .saturating_mul(std::mem::size_of::<ArenaSpan>()),
            )
            .saturating_add(
                interner
                    .buckets
                    .capacity()
                    .saturating_mul(TERM_BUCKET_BYTES_ESTIMATE),
            )
            .saturating_add(interner.key_scratch.capacity())
            .saturating_add(collision_ids)
    }

    const MIXED_POSITION_FIELDS: [FieldDescriptor; 4] = [
        FieldDescriptor {
            id: 0,
            name: "key",
            kind: FieldKind::Keyword,
            stored: false,
        },
        FieldDescriptor {
            id: 1,
            name: "with_positions",
            kind: FieldKind::Text {
                analyzer: AnalyzerKind::FrankensearchDefault,
                positions: true,
            },
            stored: false,
        },
        FieldDescriptor {
            id: 2,
            name: "without_positions",
            kind: FieldKind::Text {
                analyzer: AnalyzerKind::FrankensearchDefault,
                positions: false,
            },
            stored: false,
        },
        FieldDescriptor {
            id: 3,
            name: "stored",
            kind: FieldKind::StoredOnly,
            stored: true,
        },
    ];
    const MIXED_POSITION_SCHEMA: SchemaDescriptor = SchemaDescriptor {
        name: "scribe-mixed-positions-v1",
        fields: &MIXED_POSITION_FIELDS,
    };

    const DELTA_STREAMING_FIELDS: [FieldDescriptor; 1] = [FieldDescriptor {
        id: 0,
        name: "term",
        kind: FieldKind::Keyword,
        stored: false,
    }];
    const DELTA_STREAMING_SCHEMA: SchemaDescriptor = SchemaDescriptor {
        name: "scribe-delta-streaming-v1",
        fields: &DELTA_STREAMING_FIELDS,
    };

    fn delta_streaming_snapshot() -> DeltaSnapshot {
        let mut delta = DeltaSegment::new(DELTA_STREAMING_SCHEMA, 0, usize::MAX)
            .expect("valid Delta streaming fixture");
        let first_norms = [DeltaFieldNorm {
            field_ord: 0,
            raw_length: 2,
            fieldnorm_id: fieldnorm_to_id(2),
        }];
        let first_postings = [
            DeltaTermPosting {
                field_ord: 0,
                term: b"zeta",
                frequency: 1,
                positions: None,
            },
            DeltaTermPosting {
                field_ord: 0,
                term: b"alpha",
                frequency: 1,
                positions: None,
            },
        ];
        delta
            .apply_document_with_values(
                0,
                DocId::from("delta-first"),
                0x11,
                &first_norms,
                &first_postings,
                &[],
                &[],
            )
            .expect("first Delta fixture document");

        let second_norms = [DeltaFieldNorm {
            field_ord: 0,
            raw_length: 1,
            fieldnorm_id: fieldnorm_to_id(1),
        }];
        let second_postings = [DeltaTermPosting {
            field_ord: 0,
            term: b"beta",
            frequency: 1,
            positions: None,
        }];
        delta
            .apply_document_with_values(
                1,
                DocId::from("delta-second"),
                0x22,
                &second_norms,
                &second_postings,
                &[],
                &[],
            )
            .expect("second Delta fixture document");
        delta.freeze(7)
    }

    const UNSUPPORTED_ANALYZER_FIELDS: [FieldDescriptor; 1] = [FieldDescriptor {
        id: 0,
        name: "cass_text",
        kind: FieldKind::Text {
            analyzer: AnalyzerKind::CassHyphenNormalize,
            positions: true,
        },
        stored: false,
    }];
    const UNSUPPORTED_ANALYZER_SCHEMA: SchemaDescriptor = SchemaDescriptor {
        name: "scribe-unsupported-analyzer-v1",
        fields: &UNSUPPORTED_ANALYZER_FIELDS,
    };

    const INDEXED_NUMERIC_FIELDS: [FieldDescriptor; 1] = [FieldDescriptor {
        id: 0,
        name: "sequence",
        kind: FieldKind::U64 {
            indexed: true,
            fast: false,
        },
        stored: true,
    }];
    const INDEXED_NUMERIC_SCHEMA: SchemaDescriptor = SchemaDescriptor {
        name: "scribe-indexed-numeric-v1",
        fields: &INDEXED_NUMERIC_FIELDS,
    };

    const FAST_ONLY_NUMERIC_FIELDS: [FieldDescriptor; 1] = [FieldDescriptor {
        id: 0,
        name: "fast_sequence",
        kind: FieldKind::U64 {
            indexed: false,
            fast: true,
        },
        stored: false,
    }];
    const FAST_ONLY_NUMERIC_SCHEMA: SchemaDescriptor = SchemaDescriptor {
        name: "scribe-fast-only-numeric-v1",
        fields: &FAST_ONLY_NUMERIC_FIELDS,
    };

    const SIGNED_UNSIGNED_NUMERIC_FIELDS: [FieldDescriptor; 2] = [
        FieldDescriptor {
            id: 0,
            name: "created_at",
            kind: FieldKind::I64 {
                indexed: true,
                fast: false,
            },
            stored: false,
        },
        FieldDescriptor {
            id: 1,
            name: "sequence",
            kind: FieldKind::U64 {
                indexed: true,
                fast: false,
            },
            stored: false,
        },
    ];
    const SIGNED_UNSIGNED_NUMERIC_SCHEMA: SchemaDescriptor = SchemaDescriptor {
        name: "scribe-signed-unsigned-numeric-v1",
        fields: &SIGNED_UNSIGNED_NUMERIC_FIELDS,
    };

    #[derive(Debug, Default)]
    struct SamePositionAnalyzer;

    impl sealed::Sealed for SamePositionAnalyzer {}

    impl TokenAnalyzer for SamePositionAnalyzer {
        // Covers both Frankensearch analyzers so it can stand in for the
        // shipping schema whichever of them its text fields select.
        fn supports(&self, analyzer: AnalyzerKind) -> bool {
            matches!(
                analyzer,
                AnalyzerKind::FrankensearchDefault | AnalyzerKind::FrankensearchCjkBigrams
            )
        }

        fn analyze(
            &mut self,
            analyzer: AnalyzerKind,
            text: &str,
            sink: &mut dyn FnMut(&AnalyzedToken),
        ) {
            assert!(self.supports(analyzer), "{analyzer:?}");
            for token_text in ["compound", "part"] {
                sink(&AnalyzedToken {
                    text: token_text.to_owned(),
                    position: 0,
                    offset_from: 0,
                    offset_to: text.len(),
                    position_length: 1,
                });
            }
        }
    }

    #[derive(Debug, Default)]
    struct MixedCassAnalyzer;

    impl sealed::Sealed for MixedCassAnalyzer {}

    impl TokenAnalyzer for MixedCassAnalyzer {
        fn supports(&self, analyzer: AnalyzerKind) -> bool {
            matches!(
                analyzer,
                AnalyzerKind::CassHyphenNormalize | AnalyzerKind::CassPrefixNormalize
            )
        }

        fn analyze(
            &mut self,
            analyzer: AnalyzerKind,
            text: &str,
            sink: &mut dyn FnMut(&AnalyzedToken),
        ) {
            let (token_text, position) = match analyzer {
                AnalyzerKind::CassHyphenNormalize => ("hyphen-dispatch", 7),
                AnalyzerKind::CassPrefixNormalize => ("prefix-dispatch", 11),
                AnalyzerKind::FrankensearchDefault | AnalyzerKind::FrankensearchCjkBigrams => {
                    unreachable!("fixture does not advertise the default analyzers")
                }
            };
            sink(&AnalyzedToken {
                text: token_text.to_owned(),
                position,
                offset_from: 0,
                offset_to: text.len(),
                position_length: 1,
            });
        }
    }

    #[derive(Debug)]
    struct DeterministicRng(u64);

    impl DeterministicRng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn choose(&mut self, upper: usize) -> usize {
            usize::try_from(self.next() % u64::try_from(upper).expect("small choice bound"))
                .expect("bounded random choice fits usize")
        }
    }

    fn randomized_text(rng: &mut DeterministicRng) -> String {
        const WORDS: [&str; 8] = [
            "Alpha", "BETA", "Rust2024", "ÉCLAIR", "東京", "needle", "tail", "z9",
        ];
        const SEPARATORS: [&str; 5] = [" ", "-", "/", "...", "_"];
        let count = rng.choose(12);
        let mut text = String::new();
        for index in 0..count {
            if index != 0 {
                text.push_str(SEPARATORS[rng.choose(SEPARATORS.len())]);
            }
            text.push_str(WORDS[rng.choose(WORDS.len())]);
        }
        text
    }

    fn phrase_matches(field: &FieldTokenColumns, doc_ord: u32, phrase_term_ids: &[u32]) -> bool {
        let Some(positions) = field.positions() else {
            return false;
        };
        let Some(first_term) = phrase_term_ids.first() else {
            return false;
        };
        field
            .term_ids()
            .iter()
            .zip(field.doc_ords())
            .zip(positions)
            .filter(|((term_id, row_doc), _)| {
                u32::eq(*term_id, first_term) && u32::eq(*row_doc, &doc_ord)
            })
            .any(|(_, start_position)| {
                phrase_term_ids
                    .iter()
                    .enumerate()
                    .skip(1)
                    .all(|(offset, term_id)| {
                        let expected_position = start_position.saturating_add(
                            u32::try_from(offset).expect("test phrase length fits u32"),
                        );
                        field
                            .term_ids()
                            .iter()
                            .zip(field.doc_ords())
                            .zip(positions)
                            .any(|((row_term, row_doc), row_position)| {
                                u32::eq(row_term, term_id)
                                    && u32::eq(row_doc, &doc_ord)
                                    && u32::eq(row_position, &expected_position)
                            })
                    })
            })
    }

    fn analyzed_tokens(text: &str) -> Vec<AnalyzedToken> {
        let mut analyzer = FrankensearchTokenizer::default();
        let mut tokens = Vec::new();
        analyzer.analyze(AnalyzerKind::FrankensearchDefault, text, &mut |token| {
            tokens.push(token.clone());
        });
        tokens
    }

    #[test]
    fn default_cjk_bigrams_split_unspaced_runs() {
        let mut analyzer = FrankensearchTokenizer::default();
        let mut terms = Vec::new();
        analyzer.analyze(
            AnalyzerKind::FrankensearchCjkBigrams,
            "Rust 日本語 搜索引擎",
            &mut |t| terms.push((t.text.clone(), t.position)),
        );
        assert_eq!(
            terms,
            vec![
                ("rust".into(), 0),
                ("日本".into(), 1),
                ("本語".into(), 2),
                ("搜索".into(), 3),
                ("索引".into(), 4),
                ("引擎".into(), 5)
            ]
        );
    }

    #[test]
    fn borrowed_default_reuses_normalized_input_and_scratches_changed_tokens() {
        let text = "lowercase123 MIXED ÜBER";
        let input_start = text.as_ptr() as usize;
        let input_end = input_start + text.len();
        let mut analyzer = FrankensearchTokenizer::default();
        let mut observed = Vec::new();
        analyzer.analyze_borrowed(AnalyzerKind::FrankensearchDefault, text, &mut |token| {
            let token_start = token.text.as_ptr() as usize;
            observed.push((
                token.text.to_owned(),
                token.offset_from,
                token.offset_to,
                (input_start..input_end).contains(&token_start),
            ));
        });

        assert_eq!(
            observed,
            vec![
                ("lowercase123".to_owned(), 0, 12, true),
                ("mixed".to_owned(), 13, 18, false),
                ("über".to_owned(), 19, 24, false),
            ]
        );
    }

    fn checkpointed_analysis_stream(
        kind: AnalyzerKind,
        source: &str,
        checkpoint: &impl Fn() -> Result<(), &'static str>,
    ) -> Result<Vec<AnalyzedToken>, &'static str> {
        let mut tokens = Vec::new();
        let mut sink = |token: AnalyzedTokenRef<'_>| {
            tokens.push(owned_analyzed_token(token));
            Ok(())
        };
        match kind {
            AnalyzerKind::FrankensearchDefault | AnalyzerKind::FrankensearchCjkBigrams => {
                FrankensearchTokenizer::default()
                    .analyze_borrowed_with_checkpoint(kind, source, checkpoint, &mut sink)?;
            }
            AnalyzerKind::CassHyphenNormalize | AnalyzerKind::CassPrefixNormalize => {
                CassAnalyzer::default()
                    .analyze_borrowed_with_checkpoint(kind, source, checkpoint, &mut sink)?;
            }
        }
        Ok(tokens)
    }

    #[test]
    fn checkpointed_analysis_matches_independent_scalar_and_cass_streams() {
        let source = format!(
            "{} {} {} {} {} final",
            "MiXeD".repeat(2_000),
            "ÄİΣ".repeat(1_500),
            "error-HANDLING-".repeat(1_000),
            "検索日本語".repeat(600),
            "! \t".repeat(2_000),
        );
        for kind in [
            AnalyzerKind::FrankensearchDefault,
            AnalyzerKind::CassHyphenNormalize,
            AnalyzerKind::CassPrefixNormalize,
        ] {
            let mut expected = Vec::new();
            if kind == AnalyzerKind::FrankensearchDefault {
                analyze_default_scalar_reference(&source, &mut |token| {
                    expected.push(token.clone());
                });
            } else {
                // The owned CASS implementation retains its independent
                // char-walk and decomposition reference.
                CassAnalyzer::default().analyze(kind, &source, &mut |token| {
                    expected.push(token.clone());
                });
            }
            let polls = std::cell::Cell::new(0);
            let observed = checkpointed_analysis_stream(kind, &source, &|| {
                polls.set(polls.get() + 1);
                Ok(())
            })
            .expect("uninterrupted checked analysis");
            assert!(polls.get() > 8, "the fixture must cross source chunks");
            assert_eq!(observed, expected, "analyzer {kind:?}");
        }
    }

    #[test]
    fn checkpointed_analysis_cjk_positions_survive_long_runs() {
        let source = format!("head {} tail", "搜".repeat(5_000));
        let tokens = checkpointed_analysis_stream(
            AnalyzerKind::FrankensearchCjkBigrams,
            &source,
            &|| Ok(()),
        )
        .expect("checked CJK analysis");
        assert_eq!(tokens.len(), 5_001);
        assert_eq!(tokens[0].text, "head");
        for (pair, token) in tokens[1..5_000].iter().enumerate() {
            assert_eq!(token.text, "搜搜");
            assert_eq!(token.position, u32::try_from(pair + 1).unwrap());
            assert_eq!(token.offset_from, 5 + pair * 3);
            assert_eq!(token.offset_to, 5 + (pair + 2) * 3);
            assert_eq!(token.position_length, 1);
        }
        assert_eq!(tokens[5_000].text, "tail");
        assert_eq!(tokens[5_000].position, 5_000);
        assert_eq!(tokens[5_000].offset_from, 15_006);
    }

    #[test]
    fn checkpointed_analysis_interrupts_inside_tokens_and_ignored_source() {
        for kind in [
            AnalyzerKind::FrankensearchDefault,
            AnalyzerKind::FrankensearchCjkBigrams,
            AnalyzerKind::CassHyphenNormalize,
            AnalyzerKind::CassPrefixNormalize,
        ] {
            for unit in ["lower", "UPPER", "ÄİΣ", "搜", "! ", "left-RIGHT-"] {
                let source = unit.repeat(16_384);
                let polls = std::cell::Cell::new(0);
                let result = checkpointed_analysis_stream(kind, &source, &|| {
                    let ordinal = polls.get() + 1;
                    polls.set(ordinal);
                    if ordinal == 3 {
                        Err("cancelled")
                    } else {
                        Ok(())
                    }
                });
                assert_eq!(result, Err("cancelled"), "{kind:?} {unit:?}");
                assert_eq!(polls.get(), 3, "must stop at the failed checkpoint");
            }
        }
    }

    fn boundary_mask_tokens(text: &str) -> Vec<AnalyzedToken> {
        let mut analyzer = BoundaryMaskTokenizer::default();
        let mut tokens = Vec::new();
        analyzer.analyze(AnalyzerKind::FrankensearchDefault, text, &mut |token| {
            tokens.push(token.clone());
        });
        tokens
    }

    #[cfg(feature = "tantivy-oracle")]
    fn incumbent_tokens(text: &str) -> Vec<AnalyzedToken> {
        let mut analyzer = frankensearch_lexical::default_tokenizer_for_bench();
        let mut stream = analyzer.token_stream(text);
        let mut tokens = Vec::new();
        while stream.advance() {
            let token = stream.token();
            tokens.push(AnalyzedToken {
                text: token.text.clone(),
                position: u32::try_from(token.position)
                    .expect("shipping tokenizer position fits Quill u32 contract"),
                offset_from: token.offset_from,
                offset_to: token.offset_to,
                position_length: token.position_length,
            });
        }
        tokens
    }

    #[cfg(feature = "tantivy-oracle")]
    fn cass_tokens(analyzer_kind: AnalyzerKind, text: &str) -> Vec<AnalyzedToken> {
        let mut analyzer = CassAnalyzer::default();
        let mut tokens = Vec::new();
        analyzer.analyze(analyzer_kind, text, &mut |token| tokens.push(token.clone()));
        tokens
    }

    #[cfg(feature = "tantivy-oracle")]
    fn incumbent_cass_tokens(analyzer_kind: AnalyzerKind, text: &str) -> Vec<AnalyzedToken> {
        let mut index = frankensearch_lexical::tantivy_crate::Index::create_in_ram(
            frankensearch_lexical::cass_compat::cass_build_schema(),
        );
        frankensearch_lexical::cass_compat::cass_ensure_tokenizer(&mut index);
        let tokenizer_name = match analyzer_kind {
            AnalyzerKind::CassHyphenNormalize => "hyphen_normalize",
            AnalyzerKind::CassPrefixNormalize => "prefix_normalize",
            AnalyzerKind::FrankensearchDefault | AnalyzerKind::FrankensearchCjkBigrams => {
                unreachable!("CASS incumbent helper requires a CASS analyzer")
            }
        };
        let mut analyzer = index
            .tokenizers()
            .get(tokenizer_name)
            .expect("shipping CASS tokenizer is registered");
        let mut stream = analyzer.token_stream(text);
        let mut tokens = Vec::new();
        while stream.advance() {
            let token = stream.token();
            tokens.push(AnalyzedToken {
                text: token.text.clone(),
                position: u32::try_from(token.position)
                    .expect("shipping CASS tokenizer position fits Quill u32 contract"),
                offset_from: token.offset_from,
                offset_to: token.offset_to,
                position_length: token.position_length,
            });
        }
        tokens
    }

    #[cfg(feature = "tantivy-oracle")]
    fn fixture_input(case: &Value) -> String {
        if let Some(input) = case.get("input").and_then(Value::as_str) {
            return input.to_owned();
        }
        let generated = case
            .get("generated_input")
            .and_then(Value::as_object)
            .expect("analyzer fixture must contain input or generated_input");
        let repeat = generated
            .get("repeat")
            .and_then(Value::as_str)
            .expect("generated analyzer input must name repeat text");
        let count = ["count", "count_bytes", "count_chars"]
            .into_iter()
            .find_map(|key| generated.get(key).and_then(Value::as_u64))
            .expect("generated analyzer input must contain a repeat count");
        repeat.repeat(usize::try_from(count).expect("fixture repeat count fits usize"))
    }

    #[cfg(feature = "tantivy-oracle")]
    fn expected_fixture_tokens(case: &Value) -> Option<Vec<AnalyzedToken>> {
        case.get("expected_tokens")?.as_array().map(|tokens| {
            tokens
                .iter()
                .map(|token| AnalyzedToken {
                    text: token["text"]
                        .as_str()
                        .expect("fixture token text")
                        .to_owned(),
                    position: token["position"]
                        .as_u64()
                        .and_then(|value| u32::try_from(value).ok())
                        .expect("fixture token position fits u32"),
                    offset_from: token["offset_from"]
                        .as_u64()
                        .and_then(|value| usize::try_from(value).ok())
                        .expect("fixture token start fits usize"),
                    offset_to: token["offset_to"]
                        .as_u64()
                        .and_then(|value| usize::try_from(value).ok())
                        .expect("fixture token end fits usize"),
                    position_length: token["position_length"]
                        .as_u64()
                        .and_then(|value| usize::try_from(value).ok())
                        .expect("fixture token position length fits usize"),
                })
                .collect()
        })
    }

    #[cfg(feature = "tantivy-oracle")]
    #[test]
    fn scalar_reference_executes_fixture_and_matches_shipping_incumbent() {
        let fixture: Value = serde_json::from_str(LANGUAGE_CONTRACT_FIXTURE)
            .expect("language contract fixture is valid JSON");
        let cases = fixture["analyzer_cases"]
            .as_array()
            .expect("language contract analyzer_cases is an array");
        let mut executed = 0_u32;
        for case in cases {
            if case["analyzer"] != "frankensearch_default" {
                continue;
            }
            executed += 1;
            let case_id = case["id"].as_str().expect("analyzer case has an id");
            let input = fixture_input(case);
            let actual = analyzed_tokens(&input);
            assert_eq!(
                actual,
                incumbent_tokens(&input),
                "Quill token bytes diverged from the shipping incumbent for {case_id}"
            );
            if let Some(expected) = expected_fixture_tokens(case) {
                assert_eq!(actual, expected, "fixture golden diverged for {case_id}");
            }

            if let Some(admission) = case.get("token_admission").and_then(Value::as_str) {
                let mut analyzer = FrankensearchTokenizer::default();
                let mut admitted = Vec::new();
                let report = analyze_admitted(
                    &mut analyzer,
                    AnalyzerKind::FrankensearchDefault,
                    &input,
                    &mut |token| admitted.push(token.clone()),
                )
                .expect("default family supports the fixture analyzer");
                let kept = admission == "kept";
                assert!(kept || admission == "dropped", "{case_id}: {admission}");
                if kept {
                    assert_eq!(report.admitted_tokens, 1, "{case_id}");
                    assert_eq!(report.oversized_tokens, 0, "{case_id}");
                    assert_eq!(admitted.len(), 1, "{case_id}");
                } else {
                    assert_eq!(report.admitted_tokens, 0, "{case_id}");
                    assert_eq!(report.oversized_tokens, 1, "{case_id}");
                    assert!(admitted.is_empty(), "{case_id}");
                }
            }
        }
        assert_eq!(executed, 6, "all default-analyzer fixtures must execute");
    }

    fn scalar_reference_tokens(text: &str) -> Vec<AnalyzedToken> {
        let mut tokens = Vec::new();
        analyze_default_scalar_reference(text, &mut |token| tokens.push(token.clone()));
        tokens
    }

    #[test]
    fn swar_ascii_alnum_mark_matches_scalar_for_every_ascii_byte_in_every_lane() {
        // The garbage-marker caveat only covers bytes >= 0x80; every ASCII lane
        // must classify exactly like `u8::is_ascii_alphanumeric`, with a
        // non-alnum filler in the other lanes to catch cross-lane borrow bleed.
        for lane in 0..SWAR_LANES {
            for byte in 0_u8..=0x7F {
                let mut lanes = [b'.'; SWAR_LANES];
                lanes[lane] = byte;
                let word = u64::from_le_bytes(lanes);
                let marked = (swar_ascii_alnum_mark(word) >> (lane * 8)) & 0x80 != 0;
                assert_eq!(
                    marked,
                    byte.is_ascii_alphanumeric(),
                    "lane {lane} byte {byte:#04x} misclassified"
                );
            }
        }
    }

    #[test]
    fn swar_ascii_alnum_mark_matches_scalar_on_random_ascii_words() {
        // Every lane of a fully random ASCII word must agree with the scalar
        // classifier — this is the cross-lane contamination guard.
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        for _ in 0..8192 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let word = state & 0x7F7F_7F7F_7F7F_7F7F; // force ASCII lanes
            let mark = swar_ascii_alnum_mark(word);
            for lane in 0..SWAR_LANES {
                let byte = u8::try_from((word >> (lane * 8)) & 0xFF).expect("masked to a byte");
                let marked = (mark >> (lane * 8)) & 0x80 != 0;
                assert_eq!(
                    marked,
                    byte.is_ascii_alphanumeric(),
                    "byte {byte:#04x} in lane {lane} misclassified"
                );
            }
        }
    }

    /// Inputs engineered so tokens and non-ASCII bytes land at every offset
    /// relative to the 8-byte SWAR window: token runs of length 6..=17 straddle
    /// the first/second word boundary, and multi-byte scalar values appear at
    /// lane 7 (window edge), lane 0 of the next window, and mid-window.
    const LANE_EDGE_CASES: &[&str] = &[
        "",
        "a",
        "aa",
        "aaaaaaa",           // 7-byte token: entirely inside the tail path
        "aaaaaaaa",          // exactly one full window
        "aaaaaaaaa",         // one full window + tail
        "aaaaaaaaaaaaaaa",   // 15
        "aaaaaaaaaaaaaaaa",  // 16 (two full windows)
        "aaaaaaaaaaaaaaaaa", // 17
        "       a",          // 7 separators then alnum at lane 7
        "        a",         // 8 separators then alnum at lane 0 of the next window
        "aaaaaaa a",         // token ends exactly at the window edge
        "POL-358",
        "camelCase snake_case_name",
        "café",
        "aaaaaaaé",  // 7 ASCII alnum + a 2-byte scalar starting at lane 7
        "aaaaaaaaé", // 8 ASCII alnum + a 2-byte scalar at lane 0 of the next window
        "aaaaaaa😀", // 4-byte scalar (separator) straddling the window edge
        "aaaaaa中b", // 3-byte alnum scalar mid-window continues the token
        "Ω123",
        "搜索引擎",
        "a搜b索c",
        "———",
        "\u{0}\u{1}mix\u{7f}end",
    ];

    #[test]
    fn swar_default_matches_scalar_reference_on_lane_edge_cases() {
        for &case in LANE_EDGE_CASES {
            let shipping = analyzed_tokens(case);
            assert_eq!(shipping, scalar_reference_tokens(case));
            assert_eq!(
                boundary_mask_tokens(case),
                shipping,
                "boundary-mask candidate diverged from shipping SWAR for {case:?}"
            );
        }
    }

    #[cfg(feature = "tantivy-oracle")]
    #[test]
    fn swar_default_matches_shipping_incumbent_on_lane_edge_cases() {
        for &case in LANE_EDGE_CASES {
            assert_eq!(
                analyzed_tokens(case),
                incumbent_tokens(case),
                "SWAR analyzer diverged from the shipping tokenizer for {case:?}"
            );
        }
    }

    #[test]
    fn swar_default_matches_scalar_reference_on_random_corpus() {
        // Deterministic xorshift corpus mixing ASCII alnum/separators with
        // 2/3/4-byte scalar values (both alphanumeric and separator classes) at
        // random lengths so tokens straddle SWAR lane edges at every offset.
        const ALPHABET: &[char] = &[
            'a', 'z', 'A', 'Z', '0', '9', '_', ' ', '-', '.', '/', '\n', '\t', 'é', 'Ω', 'ß', 'İ',
            '中', '搜', '索', 'テ', '검', '—', '，', '😀', '𠀀',
        ];
        let alphabet_len = u64::try_from(ALPHABET.len()).expect("alphabet length fits u64");
        let mut state = 0x2545_F491_4F6C_DD1D_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for _ in 0..4000 {
            let raw_len = usize::try_from(next() % 48).expect("length fits usize");
            let mut input = String::new();
            for _ in 0..raw_len {
                let idx = usize::try_from(next() % alphabet_len).expect("index fits usize");
                input.push(ALPHABET[idx]);
            }
            assert_eq!(
                boundary_mask_tokens(&input),
                analyzed_tokens(&input),
                "boundary-mask candidate diverged from shipping SWAR for {input:?}"
            );
            assert_eq!(
                analyzed_tokens(&input),
                scalar_reference_tokens(&input),
                "boundary-mask analyzer diverged from the scalar char-walk reference for {input:?}"
            );
        }
    }

    #[cfg(feature = "tantivy-oracle")]
    #[test]
    fn native_cass_executes_fixture_and_matches_shipping_incumbent() {
        let fixture: Value = serde_json::from_str(LANGUAGE_CONTRACT_FIXTURE)
            .expect("language contract fixture is valid JSON");
        let cases = fixture["analyzer_cases"]
            .as_array()
            .expect("language contract analyzer_cases is an array");
        let mut executed = 0_u32;
        for case in cases {
            let analyzer_kind = match case["analyzer"].as_str() {
                Some("hyphen_normalize") => AnalyzerKind::CassHyphenNormalize,
                Some("prefix_normalize") => AnalyzerKind::CassPrefixNormalize,
                Some("frankensearch_default") => continue,
                Some(other) => panic!("unhandled language-contract analyzer {other}"),
                None => panic!("analyzer fixture has no analyzer name"),
            };
            executed += 1;
            let case_id = case["id"].as_str().expect("analyzer case has an id");
            let input = fixture_input(case);
            let actual = cass_tokens(analyzer_kind, &input);
            assert_eq!(
                actual,
                incumbent_cass_tokens(analyzer_kind, &input),
                "native CASS stream diverged from the shipping incumbent for {case_id}"
            );
            if let Some(expected) = expected_fixture_tokens(case) {
                assert_eq!(actual, expected, "fixture golden diverged for {case_id}");
            }
            if let Some(expected_count) = case.get("expected_token_count").and_then(Value::as_u64) {
                assert_eq!(
                    actual.len(),
                    usize::try_from(expected_count).expect("fixture token count fits usize"),
                    "{case_id}"
                );
            }
            if let Some(expected_bytes) = case.get("expected_token_bytes").and_then(Value::as_u64) {
                assert_eq!(
                    actual.first().map(|token| token.text.len()),
                    Some(usize::try_from(expected_bytes).expect("fixture byte count fits usize")),
                    "{case_id}"
                );
            }
            if let Some(repeat) = case.get("expected_token_repeat").and_then(Value::as_str) {
                let expected_byte = repeat.as_bytes().first().copied();
                assert!(
                    repeat.len() == 1
                        && actual.first().is_some_and(|token| {
                            token
                                .text
                                .as_bytes()
                                .iter()
                                .all(|byte| Some(*byte) == expected_byte)
                        }),
                    "{case_id}"
                );
            }
        }
        assert_eq!(executed, 8, "all CASS analyzer fixtures must execute");
    }

    #[cfg(feature = "tantivy-oracle")]
    #[test]
    fn native_cass_matches_incumbent_at_token_boundaries_and_script_edges() {
        for analyzer_kind in [
            AnalyzerKind::CassHyphenNormalize,
            AnalyzerKind::CassPrefixNormalize,
        ] {
            for input in [
                "",
                "-abc abc- a--b a-b a1-b2",
                "ASCII_123/next",
                "搜",
                "搜索引擎",
                "かなカナ",
                "한글검색",
                "𠀀𠀁",
                "東京かな한글",
                "A搜索B",
                "éclair",
            ] {
                assert_eq!(
                    cass_tokens(analyzer_kind, input),
                    incumbent_cass_tokens(analyzer_kind, input),
                    "analyzer={analyzer_kind:?} input={input:?}"
                );
            }
        }
    }

    #[cfg(feature = "tantivy-oracle")]
    #[test]
    fn generated_prefix_pipeline_matches_incumbent_composition() {
        for input in [
            "",
            "Hello, happy tax payer!",
            "bd-q3fy foo_bar baz-qux",
            "abc-123 -- def",
            "Hello搜索World",
            "foo搜索-barあいう123",
            "café 𠀀 token",
            "multi---dash and trailing- hyphen",
        ] {
            let generated = cass_generate_edge_ngrams(input);
            let prefix_tokens = cass_tokens(AnalyzerKind::CassPrefixNormalize, &generated);
            assert_eq!(
                prefix_tokens,
                incumbent_cass_tokens(AnalyzerKind::CassPrefixNormalize, &generated),
                "generated prefix stream diverged for input={input:?}"
            );
            assert_eq!(
                prefix_tokens,
                cass_tokens(AnalyzerKind::CassHyphenNormalize, &generated),
                "generated prefixes must not require hyphen decomposition for input={input:?}"
            );
        }
    }

    #[cfg(feature = "tantivy-oracle")]
    #[test]
    fn native_cass_matches_incumbent_across_shared_fixture_corpus() {
        let fixture: Value = serde_json::from_str(SHARED_CORPUS_FIXTURE)
            .expect("shared corpus fixture is valid JSON");
        let documents = fixture["documents"]
            .as_array()
            .expect("shared corpus documents are an array");
        assert_eq!(
            documents.len(),
            120,
            "the complete pinned corpus must execute"
        );
        for document in documents {
            let doc_id = document["doc_id"].as_str().expect("fixture document id");
            for field_name in ["title", "content"] {
                let text = document[field_name].as_str().expect("fixture text field");
                assert_eq!(
                    cass_tokens(AnalyzerKind::CassHyphenNormalize, text),
                    incumbent_cass_tokens(AnalyzerKind::CassHyphenNormalize, text),
                    "doc={doc_id} field={field_name}"
                );

                let generated = cass_generate_edge_ngrams(text);
                assert_eq!(
                    cass_tokens(AnalyzerKind::CassPrefixNormalize, &generated),
                    incumbent_cass_tokens(AnalyzerKind::CassPrefixNormalize, &generated),
                    "generated prefix doc={doc_id} field={field_name}"
                );
                assert_eq!(
                    cass_build_preview(text, 400),
                    frankensearch_lexical::cass_compat::cass_build_preview_slow(text, 400),
                    "preview doc={doc_id} field={field_name}"
                );
            }
        }
    }

    #[cfg(feature = "tantivy-oracle")]
    #[test]
    fn seeded_cass_differential_matches_incumbent_and_named_slow_oracles() {
        const SEED: u64 = 0xE102_CA55_5C12_1BE5;
        const ATOMS: [&str; 15] = [
            "A", "z9", "-", "--", " ", "_", "/", "搜", "索", "かな", "한글", "𠀀", "é", "🙂", "123",
        ];
        let mut rng = DeterministicRng(SEED);
        for case in 0..128_u32 {
            let mut input = String::new();
            for _ in 0..rng.choose(48) {
                input.push_str(ATOMS[rng.choose(ATOMS.len())]);
            }

            let mut offset = 0;
            let mut native_walk = 0_u64;
            while let Some((ch, next)) = tokenizer_next_char(&input, offset) {
                native_walk = native_walk.wrapping_add(u64::from(ch as u32));
                offset = next;
            }
            assert_eq!(
                native_walk,
                frankensearch_lexical::cass_compat::cass_char_walk_slow(&input),
                "seed={SEED:#x} case={case} input={input:?}"
            );

            let native_cjk = if input.is_empty() || !input.chars().all(is_cass_cjk) {
                None
            } else {
                let chars: Vec<char> = input.chars().collect();
                (chars.len() >= 2).then_some(chars)
            };
            assert_eq!(
                native_cjk,
                frankensearch_lexical::cass_compat::cass_cjk_collect_slow(&input),
                "seed={SEED:#x} case={case} input={input:?}"
            );

            for analyzer_kind in [
                AnalyzerKind::CassHyphenNormalize,
                AnalyzerKind::CassPrefixNormalize,
            ] {
                assert_eq!(
                    cass_tokens(analyzer_kind, &input),
                    incumbent_cass_tokens(analyzer_kind, &input),
                    "seed={SEED:#x} case={case} analyzer={analyzer_kind:?} input={input:?}"
                );
            }
            assert_eq!(
                cass_generate_edge_ngrams(&input),
                frankensearch_lexical::cass_compat::cass_generate_edge_ngrams_slow(&input),
                "seed={SEED:#x} case={case} input={input:?}"
            );
            let preview_bound = rng.choose(32);
            assert_eq!(
                cass_build_preview(&input, preview_bound),
                frankensearch_lexical::cass_compat::cass_build_preview_slow(&input, preview_bound),
                "seed={SEED:#x} case={case} max_chars={preview_bound} input={input:?}"
            );
        }
    }

    #[cfg(feature = "tantivy-oracle")]
    #[test]
    fn cass_cjk_range_endpoints_and_neighbors_match_slow_oracle() {
        const RANGES: [(u32, u32); 9] = [
            (0x4E00, 0x9FFF),
            (0x3400, 0x4DBF),
            (0x3040, 0x309F),
            (0x30A0, 0x30FF),
            (0xAC00, 0xD7AF),
            (0x3100, 0x312F),
            (0x3300, 0x33FF),
            (0xF900, 0xFAFF),
            (0x20000, 0x2A6DF),
        ];
        for (start, end) in RANGES {
            assert!(is_cass_cjk(
                char::from_u32(start).expect("valid range start")
            ));
            assert!(is_cass_cjk(char::from_u32(end).expect("valid range end")));
            for codepoint in [start - 1, start, end, end + 1] {
                let Some(ch) = char::from_u32(codepoint) else {
                    continue;
                };
                let input = ch.to_string().repeat(2);
                assert_eq!(
                    is_cass_cjk(ch),
                    frankensearch_lexical::cass_compat::cass_cjk_collect_slow(&input).is_some(),
                    "codepoint=U+{codepoint:04X}"
                );
                assert_eq!(
                    cass_tokens(AnalyzerKind::CassHyphenNormalize, &input),
                    incumbent_cass_tokens(AnalyzerKind::CassHyphenNormalize, &input),
                    "codepoint=U+{codepoint:04X}"
                );
            }
        }
    }

    #[cfg(feature = "tantivy-oracle")]
    #[test]
    fn cass_filter_order_preserves_parts_bigrams_and_position_gaps() {
        let oversized_compound = format!("{}-{}", "A".repeat(130), "B".repeat(130));
        let compound_tokens = cass_tokens(AnalyzerKind::CassHyphenNormalize, &oversized_compound);
        assert_eq!(
            compound_tokens,
            incumbent_cass_tokens(AnalyzerKind::CassHyphenNormalize, &oversized_compound)
        );
        assert_eq!(compound_tokens.len(), 2);
        assert!(compound_tokens.iter().all(|token| token.position == 0));
        assert_eq!(compound_tokens[0].text, "a".repeat(130));
        assert_eq!(compound_tokens[1].text, "b".repeat(130));

        let long_cjk = "搜".repeat(100);
        let cjk_tokens = cass_tokens(AnalyzerKind::CassHyphenNormalize, &long_cjk);
        assert_eq!(
            cjk_tokens,
            incumbent_cass_tokens(AnalyzerKind::CassHyphenNormalize, &long_cjk)
        );
        assert_eq!(cjk_tokens.len(), 99);
        assert!(cjk_tokens.iter().all(|token| token.text == "搜搜"));

        let exact_limit = "X".repeat(CASS_MAX_TOKEN_BYTES);
        let limit_tokens = cass_tokens(AnalyzerKind::CassHyphenNormalize, &exact_limit);
        assert_eq!(
            limit_tokens,
            incumbent_cass_tokens(AnalyzerKind::CassHyphenNormalize, &exact_limit)
        );
        assert_eq!(limit_tokens.len(), 1);
        assert_eq!(limit_tokens[0].text, "x".repeat(CASS_MAX_TOKEN_BYTES));

        let dropped_then_kept = format!("{} ok", "X".repeat(CASS_MAX_TOKEN_BYTES + 1));
        let gap_tokens = cass_tokens(AnalyzerKind::CassHyphenNormalize, &dropped_then_kept);
        assert_eq!(
            gap_tokens,
            incumbent_cass_tokens(AnalyzerKind::CassHyphenNormalize, &dropped_then_kept)
        );
        assert_eq!(gap_tokens.len(), 1);
        assert_eq!(gap_tokens[0].text, "ok");
        assert_eq!(gap_tokens[0].position, 1);
    }

    #[cfg(feature = "tantivy-oracle")]
    #[test]
    fn cass_helpers_execute_contract_fixture_and_match_slow_oracles() {
        let fixture: Value = serde_json::from_str(LANGUAGE_CONTRACT_FIXTURE)
            .expect("language contract fixture is valid JSON");
        let cases = fixture["helper_cases"]
            .as_array()
            .expect("language contract helper_cases is an array");
        let mut executed = 0_u32;
        for case in cases {
            let case_id = case["id"].as_str().expect("helper case has an id");
            let input = fixture_input(case);
            match case["helper"].as_str() {
                Some("cass_generate_edge_ngrams") => {
                    executed += 1;
                    let actual = cass_generate_edge_ngrams(&input);
                    assert_eq!(
                        actual,
                        frankensearch_lexical::cass_compat::cass_generate_edge_ngrams_slow(&input),
                        "{case_id}"
                    );
                    if let Some(expected) = case.get("expected").and_then(Value::as_str) {
                        assert_eq!(actual, expected, "{case_id}");
                    }
                    if let Some(expected_last) =
                        case.get("last_expected_prefix").and_then(Value::as_str)
                    {
                        assert_eq!(actual.split_whitespace().next_back(), Some(expected_last));
                    }
                    if let Some(expected_count) =
                        case.get("expected_prefix_count").and_then(Value::as_u64)
                    {
                        assert_eq!(
                            actual.split_whitespace().count(),
                            usize::try_from(expected_count)
                                .expect("fixture prefix count fits usize"),
                            "{case_id}"
                        );
                    }
                }
                Some("cass_build_preview") => {
                    executed += 1;
                    let max_chars = case["max_chars"]
                        .as_u64()
                        .and_then(|value| usize::try_from(value).ok())
                        .expect("preview fixture bound fits usize");
                    let actual = cass_build_preview(&input, max_chars);
                    assert_eq!(
                        actual,
                        frankensearch_lexical::cass_compat::cass_build_preview_slow(
                            &input, max_chars
                        ),
                        "{case_id}"
                    );
                    assert_eq!(
                        actual,
                        case["expected"].as_str().expect("preview expected value"),
                        "{case_id}"
                    );
                }
                Some("truncate_query") => {}
                Some(other) => panic!("unhandled language-contract helper {other} in {case_id}"),
                None => panic!("helper fixture {case_id} has no helper name"),
            }
        }
        assert_eq!(executed, 5, "all native CASS helper fixtures must execute");
    }

    #[cfg(feature = "tantivy-oracle")]
    #[test]
    fn cass_helper_boundaries_match_slow_oracles() {
        let inputs = [
            String::new(),
            "a".to_owned(),
            "é".to_owned(),
            "é".repeat(20),
            "é".repeat(21),
            "hello,世界/한글".to_owned(),
        ];
        for input in &inputs {
            assert_eq!(
                cass_generate_edge_ngrams(input),
                frankensearch_lexical::cass_compat::cass_generate_edge_ngrams_slow(input),
                "input={input:?}"
            );
            for max_chars in [0, 1, 2, 19, 20, 21, 64] {
                assert_eq!(
                    cass_build_preview(input, max_chars),
                    frankensearch_lexical::cass_compat::cass_build_preview_slow(input, max_chars),
                    "input={input:?} max_chars={max_chars}"
                );
            }
        }
    }

    #[test]
    fn cass_analyzer_reset_retains_reusable_scratch() {
        let mut analyzer = CassAnalyzer::default();
        analyzer.analyze(
            AnalyzerKind::CassHyphenNormalize,
            &"A".repeat(CASS_MAX_TOKEN_BYTES),
            &mut |_| {},
        );
        let retained = analyzer.bytes_reserved();
        assert!(retained >= CASS_MAX_TOKEN_BYTES);
        analyzer.reset();
        assert_eq!(analyzer.bytes_reserved(), retained);
        analyzer.analyze(AnalyzerKind::CassPrefixNormalize, "short", &mut |_| {});
        assert_eq!(analyzer.bytes_reserved(), retained);
    }

    fn owned_analyzed_token(token: AnalyzedTokenRef<'_>) -> AnalyzedToken {
        AnalyzedToken {
            text: token.text.to_owned(),
            position: token.position,
            offset_from: token.offset_from,
            offset_to: token.offset_to,
            position_length: token.position_length,
        }
    }

    #[test]
    fn cass_unicode_words_preserve_case_mapping_positions_and_source_offsets() {
        let source = "СЕРВЕР nginx-Сервер 東京";
        let mut tokens = Vec::new();
        CassAnalyzer::default().analyze_borrowed(
            AnalyzerKind::CassHyphenNormalize,
            source,
            &mut |token| tokens.push(owned_analyzed_token(token)),
        );
        let observed = tokens
            .iter()
            .map(|token| {
                (
                    token.text.as_str(),
                    token.position,
                    token.offset_from,
                    token.offset_to,
                    token.position_length,
                )
            })
            .collect::<Vec<_>>();
        assert_eq!(
            observed,
            [
                ("сервер", 0, 0, 12, 1),
                ("nginx-сервер", 1, 13, 31, 1),
                ("nginx", 1, 13, 31, 1),
                ("сервер", 1, 13, 31, 1),
                ("東京", 2, 32, 38, 1),
            ]
        );
        for kind in [
            AnalyzerKind::CassHyphenNormalize,
            AnalyzerKind::CassPrefixNormalize,
        ] {
            let mut tokens = Vec::new();
            CassAnalyzer::default().analyze_borrowed(
                kind,
                // Keep the Kelvin sign distinct from ASCII K in the input.
                "ПРИВІТ Ελληνικά ΟΣ İ ǅ \u{212A} مرحبا שלום ١٢٣ abcРус123",
                &mut |token| tokens.push(owned_analyzed_token(token)),
            );
            assert_eq!(
                tokens
                    .iter()
                    .map(|token| token.text.as_str())
                    .collect::<Vec<_>>(),
                [
                    "привіт",
                    "ελληνικά",
                    "ος",
                    "i\u{307}",
                    "ǆ",
                    "k",
                    "مرحبا",
                    "שלום",
                    "١٢٣",
                    "abcрус123",
                ]
            );
        }
    }

    #[test]
    fn cass_unicode_token_limit_counts_source_bytes_before_lowercase_expansion() {
        for kind in [
            AnalyzerKind::CassHyphenNormalize,
            AnalyzerKind::CassPrefixNormalize,
        ] {
            let source = format!(
                "{} {} {} tail",
                "Я".repeat(128),
                "Я".repeat(129),
                "İ".repeat(128)
            );
            let mut tokens = Vec::new();
            CassAnalyzer::default().analyze_borrowed(kind, &source, &mut |token| {
                tokens.push(owned_analyzed_token(token));
            });
            assert_eq!(tokens.len(), 3);
            assert_eq!(tokens[0].text, "я".repeat(128));
            assert_eq!(tokens[0].position, 0);
            assert_eq!(tokens[1].text, "i\u{307}".repeat(128));
            assert_eq!(tokens[1].position, 2);
            assert_eq!(tokens[1].offset_to - tokens[1].offset_from, 256);
            assert_eq!(tokens[2].text, "tail");
            assert_eq!(tokens[2].position, 3);
        }
    }

    #[test]
    fn cass_borrowed_ingest_stream_matches_owned_char_walk() {
        // The borrowed ingest stream must be the owned char-walk stream token
        // for token (text, position, offsets, length), for both CASS kinds:
        // hyphen-join edges, ASCII case, CJK runs (one scalar, BMP, 4-byte
        // Extension B), Unicode words and separators, and the 256-byte
        // retention edge for whole tokens, compounds and their parts.
        const SEED: u64 = 0xCA55_B0BB_0012_0001;
        const ATOMS: [&str; 33] = [
            "a",
            "Z",
            "q7",
            "Ab",
            "ID",
            "x9Y",
            "-",
            "--",
            " ",
            "_",
            ".",
            "/",
            "\n",
            "搜",
            "索",
            "かな",
            "한글",
            "\u{20000}",
            "\u{3400}",
            "é",
            "Größe",
            "🙂",
            "—",
            "123",
            "x-Y",
            "Ω",
            "СЕРВЕР",
            "привіт",
            "İ",
            "ΟΣ",
            "ǅ",
            "مرحبا",
            "١٢٣",
        ];
        let mut inputs: Vec<String> = [
            "",
            "-",
            "a",
            "A",
            "a-",
            "-a",
            "a-b",
            "a--b",
            "A-b-C",
            "a-b-",
            "-a-b",
            "a1-B2-c3 x",
            "a-é",
            "é-a",
            "ab-搜",
            "搜-ab",
            "搜",
            "搜索引擎",
            "A搜索B",
            "abc搜索def",
            "Größe",
            "ÉCLAIR",
            "東京かな한글",
            "\u{20000}\u{20001}\u{2A6DF}",
            "mix\u{20000}東京\u{2A700}tail",
            "BD-Q3FY search",
            "He Hel Hell Hello he",
            "nginx-Сервер Привет-мир",
            "ОС-СЕРВЕР ΟΣ-ΟΣ İ-ǅ",
            "я東京сервер-検索مرحبا",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        for len in [
            CASS_MAX_TOKEN_BYTES - 1,
            CASS_MAX_TOKEN_BYTES,
            CASS_MAX_TOKEN_BYTES + 1,
        ] {
            inputs.push("x".repeat(len));
            inputs.push(format!("{} ok", "X".repeat(len)));
            // An oversized compound whose parts are retained, and a compound
            // whose own leading part is oversized.
            inputs.push(format!(
                "{}-{}",
                "a".repeat(len / 2 + 1),
                "B".repeat(len / 2 + 1)
            ));
            inputs.push(format!("{}-b c", "A".repeat(len)));
        }
        let mut rng = DeterministicRng(SEED);
        for _ in 0..512 {
            let mut input = String::new();
            for _ in 0..rng.choose(64) {
                input.push_str(ATOMS[rng.choose(ATOMS.len())]);
            }
            inputs.push(input);
        }

        // One analyzer per route across every input, as one accumulator reuses
        // it, so retained scratch cannot leak from one field into the next.
        let mut borrowed_analyzer = CassAnalyzer::default();
        let mut family = CompiledAnalyzerFamily::default();
        let mut tokens = 0_usize;
        for input in &inputs {
            for kind in [
                AnalyzerKind::CassHyphenNormalize,
                AnalyzerKind::CassPrefixNormalize,
            ] {
                let mut owned = Vec::new();
                CassAnalyzer::default().analyze(kind, input, &mut |token| {
                    owned.push(token.clone());
                });
                let mut borrowed = Vec::new();
                borrowed_analyzer.analyze_borrowed(kind, input, &mut |token| {
                    borrowed.push(owned_analyzed_token(token));
                });
                let mut via_family = Vec::new();
                family.analyze_borrowed(kind, input, &mut |token| {
                    via_family.push(owned_analyzed_token(token));
                });
                assert_eq!(borrowed, owned, "{kind:?} input={input:?}");
                assert_eq!(via_family, owned, "family {kind:?} input={input:?}");
                tokens += owned.len();
            }
        }
        assert!(tokens > 10_000, "the corpus must exercise the analyzer");
    }

    #[test]
    fn cass_borrowed_ingest_borrows_unchanged_tokens_and_scratches_lowercased_ones() {
        let text = "lower UPPER low-dash Mixed-Case 搜索 搜";
        let input = text.as_ptr() as usize..text.as_ptr() as usize + text.len();
        let mut analyzer = CassAnalyzer::default();
        let mut observed = Vec::new();
        analyzer.analyze_borrowed(AnalyzerKind::CassHyphenNormalize, text, &mut |token| {
            observed.push((
                token.text.to_owned(),
                token.position,
                input.contains(&(token.text.as_ptr() as usize)),
            ));
        });
        assert_eq!(
            observed,
            [
                ("lower", 0, true),
                ("upper", 1, false),
                ("low-dash", 2, true),
                ("low", 2, true),
                ("dash", 2, true),
                ("mixed-case", 3, false),
                ("mixed", 3, false),
                ("case", 3, false),
                ("搜索", 4, true),
                ("搜", 5, true),
            ]
            .map(|(text, position, borrowed)| (text.to_owned(), position, borrowed))
        );
    }

    #[test]
    fn cass_borrowed_ingest_seals_the_owned_bridge_bytes() {
        // A CASS accumulator on the shipping family must intern the same terms
        // in the same order and fill the same token, position, length and
        // fieldnorm columns as one on the owned-bridge incumbent, and both
        // must seal byte-identical segments under both radix modes.
        use crate::cass::{CassDerivedColumns, CassDocument, CassFieldValues};
        const WORDS: [&str; 16] = [
            "search",
            "Index",
            "BD-Q3FY",
            "rust-lang",
            "x",
            "ÉCLAIR",
            "搜索引擎",
            "搜",
            "Größe",
            "a--b",
            "-lead",
            "trail-",
            "README.md",
            "🙂",
            "snake_case",
            "\u{20000}\u{20001}",
        ];
        const SEPARATORS: [&str; 5] = [" ", "\n", ", ", "/", "-"];
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .expect("four-thread flush pool");
        for seed in 0..3_u64 {
            let mut rng = DeterministicRng(0xCA55_1A9E_5EED_0001 ^ seed.wrapping_mul(0x9E37_79B9));
            let documents: Vec<CassDocument> = (0..200_u64)
                .map(|msg_idx| {
                    let mut content = String::new();
                    for word in 0..=rng.choose(120) {
                        if word != 0 {
                            content.push_str(SEPARATORS[rng.choose(SEPARATORS.len())]);
                        }
                        content.push_str(WORDS[rng.choose(WORDS.len())]);
                    }
                    if rng.choose(20) == 0 {
                        content.push(' ');
                        content.push_str(&"Q".repeat(CASS_MAX_TOKEN_BYTES - 1 + rng.choose(3)));
                    }
                    CassDocument {
                        agent: "codex".to_owned(),
                        workspace: Some("/data/projects/demo".to_owned()),
                        workspace_original: None,
                        source_path: format!("/tmp/session-{seed}.jsonl"),
                        msg_idx,
                        created_at: Some(
                            1_700_000_000_000 + i64::try_from(msg_idx).expect("small index"),
                        ),
                        title: (msg_idx % 7 == 0)
                            .then(|| format!("Title {}", WORDS[rng.choose(WORDS.len())])),
                        content,
                        source_id: "local".to_owned(),
                        origin_kind: "local".to_owned(),
                        origin_host: None,
                        conversation_id: Some(i64::try_from(seed).expect("small seed")),
                    }
                })
                .collect();

            let mut shipping =
                ColumnarAccumulator::new(CASS_SEMANTIC_SCHEMA).expect("shipping CASS accumulator");
            let mut incumbent = ColumnarAccumulator::with_analyzer(
                CASS_SEMANTIC_SCHEMA,
                OwnedBridgeCassFamily::default(),
            )
            .expect("owned-bridge CASS accumulator");
            let mut ids = Vec::new();
            for (ordinal, document) in documents.iter().enumerate() {
                let derived = CassDerivedColumns::derive(document.as_ref());
                let values = CassFieldValues::build(document.as_ref(), &derived);
                let doc_ord = u32::try_from(ordinal).expect("small ordinal");
                let candidate = shipping
                    .add_document_with_values(
                        doc_ord,
                        &values.indexed,
                        &values.numeric,
                        &values.stored,
                    )
                    .expect("shipping accumulates");
                let reference = incumbent
                    .add_document_with_values(
                        doc_ord,
                        &values.indexed,
                        &values.numeric,
                        &values.stored,
                    )
                    .expect("incumbent accumulates");
                assert_eq!(candidate.admitted_tokens, reference.admitted_tokens);
                assert_eq!(candidate.oversized_tokens, reference.oversized_tokens);
                assert_eq!(candidate.bytes_used, reference.bytes_used);
                // Only analyzer scratch differs: it now grows for lowercased
                // tokens alone, never past the incumbent's.
                assert!(candidate.bytes_reserved <= reference.bytes_reserved);
                ids.push(document.to_schema_document().id);
            }

            let term_count = u32::try_from(shipping.terms().len()).expect("small term table");
            assert_eq!(shipping.terms().len(), incumbent.terms().len());
            for id in 0..term_count {
                assert_eq!(
                    shipping.terms().composite_key(id),
                    incumbent.terms().composite_key(id),
                    "seed {seed}: term {id}"
                );
            }
            assert_eq!(shipping.fields().len(), incumbent.fields().len());
            for (candidate, reference) in shipping.fields().iter().zip(incumbent.fields()) {
                let field = candidate.field_ord();
                assert_eq!(field, reference.field_ord());
                assert_eq!(candidate.term_ids(), reference.term_ids(), "field {field}");
                assert_eq!(candidate.doc_ords(), reference.doc_ords(), "field {field}");
                assert_eq!(
                    candidate.positions(),
                    reference.positions(),
                    "field {field}"
                );
                assert_eq!(
                    candidate.document_lengths(),
                    reference.document_lengths(),
                    "field {field}"
                );
                assert_eq!(
                    candidate.fieldnorm_ids(),
                    reference.fieldnorm_ids(),
                    "field {field}"
                );
                assert_eq!(candidate.total_tokens(), reference.total_tokens());
            }
            for term in [b"bd-q3fy".as_slice(), b"q3fy", "搜索".as_bytes(), b"index"] {
                assert!(
                    shipping.terms().find(7, term).is_some(),
                    "seed {seed}: compounds, parts, CJK bigrams and lowercased words \
                     must be indexed ({term:?})"
                );
            }

            let flush_docs: Vec<FlushDocumentInput<'_>> = ids
                .iter()
                .enumerate()
                .map(|(ordinal, id)| {
                    FlushDocumentInput::from_canonical_content(
                        u32::try_from(ordinal).expect("small ordinal"),
                        id,
                        id.as_bytes(),
                    )
                })
                .collect();
            let input = FlushSegmentInput {
                segment_id: 0x0ca5_5b0b | seed,
                lease_docid_base: 3 * 65_536,
                created_unix_s: 1_700_000_000,
                engine_version: 0x0001_0002,
                documents: &flush_docs,
            };
            for mode in [FlushMode::Scalar, FlushMode::Automatic] {
                let candidate = pool
                    .install(|| flush_accumulator_with_mode(&shipping, input, mode))
                    .expect("shipping seal");
                let reference = pool
                    .install(|| flush_accumulator_with_mode(&incumbent, input, mode))
                    .expect("incumbent seal");
                assert_eq!(
                    candidate.as_bytes(),
                    reference.as_bytes(),
                    "seed {seed} {mode:?}: borrowed CASS ingest must seal the incumbent bytes"
                );
                SegmentReader::from_bytes(candidate.as_bytes(), CASS_SEMANTIC_SCHEMA)
                    .expect("CASS segment reopens")
                    .verify()
                    .expect("CASS segment witnesses verify");
            }
        }
    }

    #[test]
    #[should_panic(expected = "analyzed token position exceeds the u32 contract")]
    fn tokenizer_position_increment_cannot_saturate() {
        let _ = next_token_position(u32::MAX);
    }

    #[test]
    fn admission_drops_oversized_token_without_collapsing_position_gap() {
        let oversized = "X".repeat(MAX_TERM_BYTES + 1);
        let input = format!("head {oversized} tail");
        let mut analyzer = FrankensearchTokenizer::default();
        let mut admitted = Vec::new();
        let report = analyze_admitted(
            &mut analyzer,
            AnalyzerKind::FrankensearchDefault,
            &input,
            &mut |token| admitted.push((token.text.clone(), token.position)),
        )
        .expect("default family supports default analysis");
        assert_eq!(
            report,
            AnalysisReport {
                raw_tokens: 3,
                admitted_tokens: 2,
                oversized_tokens: 1,
            }
        );
        assert_eq!(
            admitted,
            vec![("head".to_owned(), 0), ("tail".to_owned(), 2)]
        );

        let maximum = "X".repeat(MAX_TERM_BYTES);
        let mut maximum_tokens = Vec::new();
        let maximum_report = analyze_admitted(
            &mut analyzer,
            AnalyzerKind::FrankensearchDefault,
            &maximum,
            &mut |token| maximum_tokens.push(token.text.len()),
        )
        .expect("default family supports default analysis");
        assert_eq!(maximum_report.admitted_tokens, 1);
        assert_eq!(maximum_report.oversized_tokens, 0);
        assert_eq!(maximum_tokens, vec![MAX_TERM_BYTES]);

        let lowercase_expands = "İ".repeat(MAX_TERM_BYTES / 3 + 1);
        assert!(lowercase_expands.len() < MAX_TERM_BYTES);
        let expansion_report = analyze_admitted(
            &mut analyzer,
            AnalyzerKind::FrankensearchDefault,
            &lowercase_expands,
            &mut |_| {},
        )
        .expect("default family supports default analysis");
        assert_eq!(expansion_report.raw_tokens, 1);
        assert_eq!(expansion_report.admitted_tokens, 0);
        assert_eq!(expansion_report.oversized_tokens, 1);
    }

    #[test]
    fn injected_analyzer_preserves_same_position_duplicate_tokens() {
        let mut accumulator =
            ColumnarAccumulator::with_analyzer(DEFAULT_SCHEMA, SamePositionAnalyzer)
                .expect("valid schema and injected analyzer");
        accumulator
            .add_document(0, &[IndexedFieldValue::new(1, "compound-part")])
            .expect("injected analysis accumulates");
        let content = accumulator.field(1).expect("content column");
        assert_eq!(content.positions(), Some([0, 0].as_slice()));
        assert_eq!(content.document_lengths(), &[2]);
        assert_ne!(content.term_ids()[0], content.term_ids()[1]);
        assert_eq!(
            accumulator.terms().field_and_term(content.term_ids()[0]),
            (1, b"compound".as_slice())
        );
        assert_eq!(
            accumulator.terms().field_and_term(content.term_ids()[1]),
            (1, b"part".as_slice())
        );
    }

    #[test]
    fn analyzer_family_dispatches_each_kind_in_a_mixed_schema() {
        let mut accumulator =
            ColumnarAccumulator::with_analyzer(CASS_SEMANTIC_SCHEMA, MixedCassAnalyzer)
                .expect("mixed CASS analyzer family covers the complete schema");
        accumulator
            .add_document(
                0,
                &[
                    IndexedFieldValue::new(6, "hyphen source"),
                    IndexedFieldValue::new(8, "prefix source"),
                ],
            )
            .expect("both analyzer kinds dispatch through one family");

        let hyphen = accumulator.field(6).expect("title column");
        let prefix = accumulator.field(8).expect("title_prefix column");
        assert_eq!(hyphen.positions(), Some([7].as_slice()));
        assert_eq!(prefix.positions(), None);
        assert_eq!(hyphen.document_lengths(), &[1]);
        assert_eq!(prefix.document_lengths(), &[1]);
        assert_eq!(
            accumulator.terms().field_and_term(hyphen.term_ids()[0]),
            (6, b"hyphen-dispatch".as_slice())
        );
        assert_eq!(
            accumulator.terms().field_and_term(prefix.term_ids()[0]),
            (8, b"prefix-dispatch".as_slice())
        );

        let mut default = FrankensearchTokenizer::default();
        assert_eq!(
            analyze_admitted(
                &mut default,
                AnalyzerKind::CassHyphenNormalize,
                "unsupported",
                &mut |_| {},
            ),
            Err(UnsupportedAnalysis {
                analyzer: AnalyzerKind::CassHyphenNormalize,
            })
        );
    }

    #[test]
    fn native_cass_family_accumulates_alternatives_and_prefixes() {
        let mut accumulator =
            ColumnarAccumulator::with_analyzer(CASS_SEMANTIC_SCHEMA, CassAnalyzer::default())
                .expect("native CASS family covers the complete semantic schema");
        let report = accumulator
            .add_document(
                0,
                &[
                    IndexedFieldValue::new(6, "BD-Q3FY search"),
                    IndexedFieldValue::new(8, "BD-Q3FY"),
                ],
            )
            .expect("native CASS analysis accumulates");
        assert_eq!(report.admitted_tokens, 5);
        assert_eq!(report.oversized_tokens, 0);

        let title = accumulator.field(6).expect("title column");
        let title_prefix = accumulator.field(8).expect("title prefix column");
        assert_eq!(title.positions(), Some([0, 0, 0, 1].as_slice()));
        assert_eq!(title.document_lengths(), &[4]);
        assert_eq!(title_prefix.positions(), None);
        assert_eq!(title_prefix.document_lengths(), &[1]);

        let term_id = |field_ord: u16, term: &[u8]| {
            (0..u32::try_from(accumulator.terms().len()).expect("small term table"))
                .find(|id| accumulator.terms().field_and_term(*id) == (field_ord, term))
                .expect("expected CASS term is interned")
        };
        let compound = term_id(6, b"bd-q3fy");
        let left = term_id(6, b"bd");
        let right = term_id(6, b"q3fy");
        let search = term_id(6, b"search");
        // E1 owns the position-column contract. The production phrase-scorer
        // differential that consumes these alternatives belongs to E4.5.
        assert!(phrase_matches(title, 0, &[compound, search]));
        assert!(phrase_matches(title, 0, &[left, search]));
        assert!(phrase_matches(title, 0, &[right, search]));
        assert!(!phrase_matches(title, 0, &[left, right]));
        assert_eq!(
            accumulator
                .terms()
                .field_and_term(title_prefix.term_ids()[0]),
            (8, b"bd-q3fy".as_slice())
        );
    }

    #[test]
    fn accumulator_columns_fieldnorms_and_namespacing_are_schema_driven() {
        let mut accumulator = ColumnarAccumulator::new(DEFAULT_SCHEMA).expect("valid schema");
        let report = accumulator
            .add_document(
                3,
                &[
                    IndexedFieldValue::new(2, "Rust"),
                    IndexedFieldValue::new(0, ""),
                    IndexedFieldValue::new(1, "Rust POL-358"),
                ],
            )
            .expect("document accumulates");
        assert_eq!(report.admitted_tokens, 5);
        assert_eq!(report.oversized_tokens, 0);
        assert_eq!(accumulator.document_ords(), &[3]);
        assert_eq!(accumulator.token_count(), 5);

        let id = accumulator.field(0).expect("id column");
        assert_eq!(id.doc_ords(), &[3]);
        assert_eq!(id.positions(), None);
        assert_eq!(id.document_lengths(), &[1]);
        assert_eq!(id.fieldnorm_ids(), &[fieldnorm_to_id(1)]);

        let content = accumulator.field(1).expect("content column");
        assert_eq!(content.doc_ords(), &[3, 3, 3]);
        assert_eq!(content.positions(), Some([0, 1, 2].as_slice()));
        assert_eq!(content.document_lengths(), &[3]);
        assert_eq!(content.fieldnorm_ids(), &[fieldnorm_to_id(3)]);
        assert_eq!(content.total_tokens(), 3);

        let title = accumulator.field(2).expect("title column");
        assert_eq!(title.doc_ords(), &[3]);
        assert_eq!(title.positions(), Some([0].as_slice()));
        assert_eq!(title.document_lengths(), &[1]);

        let content_rust = content.term_ids()[0];
        let title_rust = title.term_ids()[0];
        assert_ne!(content_rust, title_rust);
        assert_eq!(
            accumulator.terms().field_and_term(content_rust),
            (1, b"rust".as_slice())
        );
        assert_eq!(
            accumulator.terms().field_and_term(title_rust),
            (2, b"rust".as_slice())
        );
        assert_eq!(
            accumulator.terms().field_and_term(id.term_ids()[0]),
            (0, b"".as_slice()),
            "an empty keyword is one legal raw token"
        );

        accumulator
            .add_document(7, &[IndexedFieldValue::new(1, "---")])
            .expect("gapped ordinal accumulates");
        assert_eq!(accumulator.document_ords(), &[3, 7]);
        for field in accumulator.fields() {
            assert_eq!(field.document_lengths().len(), 2);
            assert_eq!(field.fieldnorm_ids().len(), 2);
        }
        assert_eq!(
            accumulator.field(0).expect("id").document_lengths(),
            &[1, 0]
        );
        assert_eq!(
            accumulator.field(1).expect("content").document_lengths(),
            &[3, 0]
        );
        assert_eq!(
            accumulator.field(2).expect("title").document_lengths(),
            &[1, 0]
        );
    }

    #[test]
    fn positional_and_nonpositional_fields_have_exactly_their_schema_columns() {
        let mut accumulator =
            ColumnarAccumulator::new(MIXED_POSITION_SCHEMA).expect("valid schema");
        accumulator
            .add_document(
                11,
                &[
                    IndexedFieldValue::new(2, "same term"),
                    IndexedFieldValue::new(1, "same term"),
                    IndexedFieldValue::new(0, "key"),
                ],
            )
            .expect("document accumulates");

        let positioned = accumulator.field(1).expect("positioned field");
        let unpositioned = accumulator.field(2).expect("unpositioned field");
        assert_eq!(positioned.len(), 2);
        assert_eq!(unpositioned.len(), 2);
        assert_eq!(positioned.doc_ords(), unpositioned.doc_ords());
        assert_eq!(positioned.positions(), Some([0, 1].as_slice()));
        assert_eq!(unpositioned.positions(), None);
        assert_eq!(positioned.document_lengths(), &[2]);
        assert_eq!(unpositioned.document_lengths(), &[2]);
        assert_eq!(positioned.fieldnorm_ids(), unpositioned.fieldnorm_ids());
        assert!(accumulator.field(3).is_none(), "stored-only has no columns");
    }

    #[test]
    fn stored_columns_preserve_opaque_absent_and_present_empty_values() {
        let mut accumulator = ColumnarAccumulator::new(DEFAULT_SCHEMA).expect("valid schema");
        let ordinal = 41_u64.to_le_bytes();
        accumulator
            .add_document_with_stored(
                5,
                &[
                    IndexedFieldValue::new(0, "doc-a"),
                    IndexedFieldValue::new(1, "body"),
                    IndexedFieldValue::new(2, ""),
                ],
                &[
                    StoredFieldValue::new(3, b""),
                    StoredFieldValue::new(4, &ordinal),
                ],
            )
            .expect("first document accumulates");
        accumulator
            .add_document_with_stored(
                8,
                &[
                    IndexedFieldValue::new(0, "doc-b"),
                    IndexedFieldValue::new(1, ""),
                ],
                &[],
            )
            .expect("second document accumulates");

        assert_eq!(
            accumulator
                .stored_fields()
                .iter()
                .map(StoredFieldColumns::field_ord)
                .collect::<Vec<_>>(),
            [0, 1, 2, 3, 4]
        );
        let ids = accumulator.stored_field(0).expect("stored id");
        assert_eq!(ids.value(0), Some(b"doc-a".as_slice()));
        assert_eq!(ids.value(1), Some(b"doc-b".as_slice()));
        let titles = accumulator.stored_field(2).expect("stored title");
        assert_eq!(titles.value(0), Some(b"".as_slice()));
        assert_eq!(titles.value(1), None);
        let metadata = accumulator.stored_field(3).expect("stored metadata");
        assert_eq!(metadata.value(0), Some(b"".as_slice()));
        assert_eq!(metadata.value(1), None);
        assert_eq!(metadata.presence(), &[1, 0]);
        assert_eq!(metadata.offsets(), &[0, 0, 0]);
        assert_eq!(
            accumulator
                .stored_field(4)
                .expect("stored ordinal")
                .value(0),
            Some(ordinal.as_slice())
        );
    }

    #[test]
    fn stored_columns_follow_each_shipped_descriptor_without_name_hardcoding() {
        fn assert_stored_fields<A: TokenAnalyzer>(
            accumulator: &ColumnarAccumulator<A>,
            expected: &[u16],
        ) {
            assert_eq!(
                accumulator
                    .stored_fields()
                    .iter()
                    .map(StoredFieldColumns::field_ord)
                    .collect::<Vec<_>>(),
                expected,
                "schema={} should derive stored ordinals only from descriptors",
                accumulator.schema().name
            );
        }

        let default = ColumnarAccumulator::new(DEFAULT_SCHEMA).expect("valid default schema");
        assert_stored_fields(&default, &[0, 1, 2, 3, 4]);

        let fsfs = ColumnarAccumulator::new(FSFS_CHUNK_SCHEMA).expect("valid FSFS schema");
        assert_stored_fields(&fsfs, &[0, 1, 2, 3, 4, 5, 7]);

        let cass =
            ColumnarAccumulator::with_analyzer(CASS_SEMANTIC_SCHEMA, CassAnalyzer::default())
                .expect("native analyzer covers the CASS descriptor");
        assert_stored_fields(&cass, &[0, 1, 2, 3, 4, 5, 6, 10, 11, 12, 13, 14]);
    }

    #[test]
    fn stored_input_validation_is_atomic_and_rejects_divergent_duplicates() {
        let mut unstored = ColumnarAccumulator::new(MIXED_POSITION_SCHEMA).expect("valid schema");
        assert_eq!(
            unstored.add_document_with_stored(1, &[], &[StoredFieldValue::new(0, b"not stored")],),
            Err(AccumulatorError::NonStoredField {
                field_ord: 0,
                field_name: "key",
            })
        );
        assert_eq!(unstored.document_count(), 0);
        assert!(unstored.terms().is_empty());
        assert_eq!(
            unstored
                .stored_field(3)
                .expect("stored-only column")
                .document_count(),
            0
        );

        let mut duplicate = ColumnarAccumulator::new(DEFAULT_SCHEMA).expect("valid schema");
        assert_eq!(
            duplicate.add_document_with_stored(
                2,
                &[IndexedFieldValue::new(0, "indexed")],
                &[StoredFieldValue::new(0, b"different stored bytes")],
            ),
            Err(AccumulatorError::DuplicateField {
                doc_ord: 2,
                field_ord: 0,
            })
        );
        assert_eq!(duplicate.document_count(), 0);
        assert!(duplicate.terms().is_empty());
        for field in duplicate.stored_fields() {
            assert_eq!(field.document_count(), 0);
            assert_eq!(field.offsets(), &[0]);
        }
    }

    #[test]
    fn numeric_input_is_typed_stored_and_validation_is_atomic() {
        let mut accumulator =
            ColumnarAccumulator::new(INDEXED_NUMERIC_SCHEMA).expect("valid numeric schema");
        let high_unsigned = (1_u64 << 63) + 17;
        accumulator
            .add_document_with_numeric(3, &[], &[IndexedNumericValue::u64(0, high_unsigned)])
            .expect("typed unsigned value accumulates");

        assert_eq!(accumulator.document_ords(), &[3]);
        assert_eq!(
            accumulator
                .numeric_field(0)
                .expect("indexed numeric column")
                .values(),
            &[Some(NumericValue::U64(high_unsigned))]
        );
        assert_eq!(
            accumulator
                .stored_field(0)
                .expect("stored numeric column")
                .value(0),
            Some(high_unsigned.to_le_bytes().as_slice())
        );

        assert_eq!(
            accumulator.add_document_with_numeric(4, &[], &[IndexedNumericValue::i64(0, -1)]),
            Err(AccumulatorError::NumericTypeMismatch {
                field_ord: 0,
                field_name: "sequence",
                expected: "u64",
                actual: "i64",
            })
        );
        assert_eq!(
            accumulator.add_document_with_stored(4, &[], &[StoredFieldValue::new(0, &[1, 2, 3])],),
            Err(AccumulatorError::InvalidNumericBytes {
                field_ord: 0,
                field_name: "sequence",
                expected: 8,
                actual: 3,
            })
        );
        assert_eq!(
            accumulator.add_document_with_values(
                4,
                &[],
                &[IndexedNumericValue::u64(0, 9)],
                &[StoredFieldValue::new(0, &9_u64.to_le_bytes())],
            ),
            Err(AccumulatorError::DuplicateField {
                doc_ord: 4,
                field_ord: 0,
            })
        );

        assert_eq!(accumulator.document_ords(), &[3]);
        assert_eq!(
            accumulator
                .numeric_field(0)
                .expect("indexed numeric column")
                .values(),
            &[Some(NumericValue::U64(high_unsigned))]
        );
        let stored = accumulator.stored_field(0).expect("stored numeric column");
        assert_eq!(stored.document_count(), 1);
        assert_eq!(
            stored.value(0),
            Some(high_unsigned.to_le_bytes().as_slice())
        );

        let next = 42_u64;
        accumulator
            .add_document_with_stored(4, &[], &[StoredFieldValue::new(0, &next.to_le_bytes())])
            .expect("rejected document did not advance accumulator state");
        assert_eq!(accumulator.document_ords(), &[3, 4]);
        assert_eq!(
            accumulator
                .numeric_field(0)
                .expect("indexed numeric column")
                .values(),
            &[
                Some(NumericValue::U64(high_unsigned)),
                Some(NumericValue::U64(next)),
            ]
        );
    }

    #[test]
    fn sparse_numeric_seal_rebases_both_types_through_u32_max() {
        let mut accumulator = ColumnarAccumulator::new(SIGNED_UNSIGNED_NUMERIC_SCHEMA)
            .expect("valid signed/unsigned numeric schema");
        accumulator
            .add_document_with_numeric(
                0,
                &[],
                &[
                    IndexedNumericValue::i64(0, -7),
                    IndexedNumericValue::u64(1, 0),
                ],
            )
            .expect("first sparse numeric document accumulates");
        accumulator
            .add_document_with_numeric(17, &[], &[IndexedNumericValue::i64(0, i64::MAX)])
            .expect("middle sparse numeric document accumulates");
        accumulator
            .add_document_with_numeric(
                DOC_ORDS_PER_LEASE - 1,
                &[],
                &[
                    IndexedNumericValue::i64(0, i64::MIN),
                    IndexedNumericValue::u64(1, u64::MAX),
                ],
            )
            .expect("lease-boundary numeric document accumulates");

        let documents = [
            FlushDocumentInput::new(0, "first", 1),
            FlushDocumentInput::new(17, "middle", 2),
            FlushDocumentInput::new(DOC_ORDS_PER_LEASE - 1, "last", 3),
        ];
        let lease_docid_base = (1_u64 << 32) - u64::from(DOC_ORDS_PER_LEASE);
        let encoded = flush_accumulator(
            &accumulator,
            FlushSegmentInput {
                segment_id: 91,
                lease_docid_base,
                created_unix_s: 0,
                engine_version: 0,
                documents: &documents,
            },
        )
        .expect("sparse signed/unsigned segment seals");
        let reader =
            SegmentReader::from_owned(encoded.into_bytes(), SIGNED_UNSIGNED_NUMERIC_SCHEMA)
                .expect("sparse signed/unsigned segment reopens");
        assert_eq!(reader.header().docid_lo, lease_docid_base);
        assert_eq!(reader.header().docid_hi, 1_u64 << 32);
        let numeric_bytes = reader
            .section(SectionKind::NUMERIC)
            .expect("NUMERIC checksum verifies")
            .expect("numeric schema requires NUMERIC");
        let section = crate::quiver::NumericSection::parse(
            numeric_bytes,
            SIGNED_UNSIGNED_NUMERIC_SCHEMA,
            lease_docid_base,
            1_u64 << 32,
        )
        .expect("sparse NUMERIC payload validates");
        let base_docid = u32::try_from(lease_docid_base).expect("lease base fits u32");
        assert_eq!(
            section
                .field(0)
                .expect("signed field")
                .entries()
                .collect::<Vec<_>>(),
            vec![
                crate::quiver::NumericEntry::i64(i64::MIN, u32::MAX),
                crate::quiver::NumericEntry::i64(-7, base_docid),
                crate::quiver::NumericEntry::i64(i64::MAX, base_docid + 17),
            ]
        );
        assert_eq!(
            section
                .field(1)
                .expect("unsigned field")
                .entries()
                .collect::<Vec<_>>(),
            vec![
                crate::quiver::NumericEntry::u64(0, base_docid),
                crate::quiver::NumericEntry::u64(u64::MAX, u32::MAX),
            ]
        );
    }

    #[test]
    fn randomized_accumulation_preserves_all_parallel_column_invariants() {
        const SEEDS: [u64; 12] = [
            1,
            0x9e37_79b9_7f4a_7c15,
            0xd1b5_4a32_d192_ed03,
            0x94d0_49bb_1331_11eb,
            0x2545_f491_4f6c_dd1d,
            0x1234_5678_9abc_def0,
            0x0fed_cba9_8765_4321,
            0xa076_1d64_78bd_642f,
            0xe703_7ed1_a0b4_28db,
            0x8ebc_6af0_9c88_c6e3,
            0x5899_65cc_7537_4cc3,
            u64::MAX,
        ];

        for seed in SEEDS {
            let mut rng = DeterministicRng(seed);
            let mut accumulator =
                ColumnarAccumulator::new(MIXED_POSITION_SCHEMA).expect("valid schema");
            let mut expected_doc_ords = Vec::new();
            let mut expected_lengths = [Vec::new(), Vec::new(), Vec::new()];
            let mut next_doc_ord = u32::try_from(rng.choose(4)).expect("small ordinal");

            for _ in 0..96 {
                let keyword = (rng.choose(4) != 0).then(|| randomized_text(&mut rng));
                let positioned = (rng.choose(5) != 0).then(|| randomized_text(&mut rng));
                let unpositioned = (rng.choose(3) != 0).then(|| randomized_text(&mut rng));

                let mut owned_values = Vec::new();
                if let Some(text) = keyword {
                    expected_lengths[0].push(1);
                    owned_values.push((0_u16, text));
                } else {
                    expected_lengths[0].push(0);
                }
                if let Some(text) = positioned {
                    expected_lengths[1].push(
                        u32::try_from(analyzed_tokens(&text).len()).expect("small token count"),
                    );
                    owned_values.push((1_u16, text));
                } else {
                    expected_lengths[1].push(0);
                }
                if let Some(text) = unpositioned {
                    expected_lengths[2].push(
                        u32::try_from(analyzed_tokens(&text).len()).expect("small token count"),
                    );
                    owned_values.push((2_u16, text));
                } else {
                    expected_lengths[2].push(0);
                }
                if owned_values.len() > 1 {
                    let swap_with = rng.choose(owned_values.len());
                    owned_values.swap(0, swap_with);
                }
                let values: Vec<_> = owned_values
                    .iter()
                    .map(|(field_ord, text)| IndexedFieldValue::new(*field_ord, text))
                    .collect();

                expected_doc_ords.push(next_doc_ord);
                accumulator
                    .add_document(next_doc_ord, &values)
                    .expect("generated document accumulates");
                next_doc_ord += u32::try_from(rng.choose(3) + 1).expect("small ordinal step");
            }

            assert_eq!(
                accumulator.document_ords(),
                expected_doc_ords,
                "seed={seed:#x} document ordinals"
            );
            for (field_index, expected) in expected_lengths.iter().enumerate() {
                let field_ord = u16::try_from(field_index).expect("small field index");
                let field = accumulator
                    .field(field_ord)
                    .expect("generated field column");
                assert_eq!(
                    field.term_ids().len(),
                    field.doc_ords().len(),
                    "seed={seed:#x} field={field_ord} term/doc parallelism"
                );
                if let Some(positions) = field.positions() {
                    assert_eq!(
                        positions.len(),
                        field.term_ids().len(),
                        "seed={seed:#x} field={field_ord} position parallelism"
                    );
                }
                assert_eq!(
                    field.document_lengths(),
                    expected,
                    "seed={seed:#x} field={field_ord} document lengths"
                );
                let expected_norms: Vec<_> =
                    expected.iter().copied().map(fieldnorm_to_id).collect();
                assert_eq!(
                    field.fieldnorm_ids(),
                    expected_norms,
                    "seed={seed:#x} field={field_ord} fieldnorms"
                );
                assert_eq!(
                    field.total_tokens(),
                    expected.iter().copied().map(u64::from).sum::<u64>(),
                    "seed={seed:#x} field={field_ord} total tokens"
                );
                assert!(
                    field.doc_ords().windows(2).all(|pair| pair[0] <= pair[1]),
                    "seed={seed:#x} field={field_ord} row order"
                );

                for ((doc_ord, expected_length), doc_index) in
                    expected_doc_ords.iter().zip(expected).zip(0_usize..)
                {
                    let rows: Vec<_> = field
                        .doc_ords()
                        .iter()
                        .enumerate()
                        .filter_map(|(row, row_doc)| (row_doc == doc_ord).then_some(row))
                        .collect();
                    assert_eq!(
                        rows.len(),
                        usize::try_from(*expected_length).expect("generated length fits usize"),
                        "seed={seed:#x} field={field_ord} doc_index={doc_index}"
                    );
                    if let Some(positions) = field.positions() {
                        for (expected_position, row) in rows.into_iter().enumerate() {
                            assert_eq!(
                                positions[row],
                                u32::try_from(expected_position).expect("small generated position"),
                                "seed={seed:#x} field={field_ord} doc_index={doc_index}"
                            );
                        }
                    }
                }

                for term_id in field.term_ids() {
                    assert_eq!(
                        accumulator.terms().field_and_term(*term_id).0,
                        field_ord,
                        "seed={seed:#x} field={field_ord} term namespace"
                    );
                }
            }
            assert_eq!(
                accumulator.token_count(),
                expected_lengths
                    .iter()
                    .flatten()
                    .map(|length| usize::try_from(*length).expect("generated length fits usize"))
                    .sum::<usize>(),
                "seed={seed:#x} total token count"
            );
            tracing::info!(
                seed,
                documents = accumulator.document_count(),
                tokens = accumulator.token_count(),
                bytes_reserved = accumulator.bytes_reserved(),
                "Scribe randomized accumulation invariant case passed"
            );
        }
    }

    #[test]
    fn intern_roundtrip_and_dense_ids() {
        let mut interner = TermInterner::new();
        let a = interner.intern(0, b"alpha");
        let b = interner.intern(0, b"beta");
        let a2 = interner.intern(0, b"alpha");
        assert_eq!(a, 0);
        assert_eq!(b, 1);
        assert_eq!(a2, a, "re-intern must return the same id");
        assert_eq!(interner.len(), 2);
        assert_eq!(interner.field_and_term(a), (0, b"alpha".as_slice()));
        assert_eq!(interner.field_and_term(b), (0, b"beta".as_slice()));
    }

    #[test]
    fn same_term_different_field_is_distinct() {
        let mut interner = TermInterner::new();
        let content = interner.intern(0, b"rust");
        let title = interner.intern(1, b"rust");
        assert_ne!(content, title, "field namespacing must separate terms");
        assert_eq!(interner.field_and_term(content), (0, b"rust".as_slice()));
        assert_eq!(interner.field_and_term(title), (1, b"rust".as_slice()));
    }

    #[test]
    fn sorted_ids_match_composite_byte_order_and_field_grouping() {
        let mut interner = TermInterner::new();
        // Insert deliberately out of (field, term) order.
        let ids = [
            interner.intern(1, b"zebra"),
            interner.intern(0, b"zebra"),
            interner.intern(1, b"alpha"),
            interner.intern(0, b"alpha"),
            interner.intern(258, b"alpha"), // field 0x0102: BE prefix ordering test
        ];
        assert_eq!(ids.len(), 5);
        let sorted = interner.sorted_ids();
        let keys: Vec<Vec<u8>> = sorted
            .iter()
            .map(|id| interner.composite_key(*id).to_vec())
            .collect();
        let mut expect = keys.clone();
        expect.sort();
        assert_eq!(keys, expect, "sorted_ids must equal raw byte order");
        // Field grouping: all field-0 keys precede field-1, which precede 258.
        let fields: Vec<u16> = sorted
            .iter()
            .map(|id| interner.field_and_term(*id).0)
            .collect();
        assert_eq!(fields, vec![0, 0, 1, 1, 258]);
    }

    #[test]
    fn msd_sorted_ids_match_comparison_oracle_on_shared_prefixes() {
        let mut interner = TermInterner::new();
        let mut rng = DeterministicRng(0x6d73_642d_7465_726d);
        for ordinal in (0_u32..4_096).rev() {
            let field_ord = u16::try_from(rng.choose(513)).expect("bounded field ordinal");
            let mut term = vec![b'a'; rng.choose(96)];
            term.extend_from_slice(&rng.next().to_be_bytes());
            term.extend_from_slice(&ordinal.to_be_bytes());
            interner.intern(field_ord, &term);
        }
        interner.intern(0, b"");
        interner.intern(0, b"a");
        interner.intern(0, b"a\0");
        interner.intern(u16::MAX, b"\xff");

        let actual = interner.sorted_ids();
        let mut expected =
            (0..u32::try_from(interner.len()).expect("bounded term count")).collect::<Vec<_>>();
        expected
            .sort_unstable_by(|a, b| interner.composite_key(*a).cmp(interner.composite_key(*b)));
        assert_eq!(actual, expected);
    }

    #[test]
    fn collision_path_verifies_bytes() {
        // Every key collides: correctness must come from byte verification.
        let mut interner: TermInterner<ConstBuild> =
            TermInterner::with_hasher(ConstBuild::default());
        let mut ids = Vec::new();
        for i in 0..200u32 {
            let term = format!("term-{i:03}");
            ids.push(interner.intern((i % 3) as u16, term.as_bytes()));
        }
        // Re-intern everything; ids must be stable.
        for i in 0..200u32 {
            let term = format!("term-{i:03}");
            assert_eq!(
                interner.intern((i % 3) as u16, term.as_bytes()),
                ids[i as usize]
            );
        }
        assert_eq!(interner.len(), 200);
        let sorted = interner.sorted_ids();
        assert_eq!(sorted.len(), 200);
        let keys: Vec<Vec<u8>> = sorted
            .iter()
            .map(|id| interner.composite_key(*id).to_vec())
            .collect();
        assert!(keys.windows(2).all(|w| w[0] < w[1]), "strict byte order");
    }

    #[test]
    fn collision_bucket_growth_reports_exact_live_byte_increments() {
        let mut interner: TermInterner<ConstBuild> =
            TermInterner::with_hasher(ConstBuild::default());
        let mut ids = Vec::new();
        for (field_ord, term) in [(0, b"alpha".as_slice()), (1, b"beta"), (2, b"gamma")] {
            let before = interner.bytes_used();
            let (id, added_bytes) = interner.intern_accounted(field_ord, term);
            assert_eq!(interner.bytes_used() - before, added_bytes);
            ids.push(id);
        }
        assert_eq!(interner.find(0, b"alpha"), Some(ids[0]));
        assert_eq!(interner.find(1, b"beta"), Some(ids[1]));
        assert_eq!(interner.find(2, b"gamma"), Some(ids[2]));

        let before_duplicate = interner.bytes_used();
        let (duplicate, duplicate_bytes) = interner.intern_accounted(1, b"beta");
        assert_eq!(duplicate, ids[1]);
        assert_eq!(duplicate_bytes, 0);
        assert_eq!(interner.bytes_used(), before_duplicate);
    }

    #[test]
    fn collision_bucket_reserved_bytes_match_full_rescan() {
        let mut interner: TermInterner<ConstBuild> =
            TermInterner::with_hasher(ConstBuild::default());
        assert_eq!(
            interner.bytes_reserved(),
            rescanned_term_interner_bytes_reserved(&interner)
        );

        for i in 0..257_u32 {
            let term = format!("collision-reservation-{i:03}");
            interner.intern((i % 5) as u16, term.as_bytes());
            assert_eq!(
                interner.bytes_reserved(),
                rescanned_term_interner_bytes_reserved(&interner),
                "cached collision capacity diverged after insertion {i}"
            );
        }

        let before_duplicate = interner.bytes_reserved();
        assert_eq!(
            interner.intern(3, b"collision-reservation-003"),
            3,
            "duplicate lookup must retain its original id"
        );
        assert_eq!(interner.bytes_reserved(), before_duplicate);
        assert_eq!(
            interner.bytes_reserved(),
            rescanned_term_interner_bytes_reserved(&interner)
        );

        let cloned = interner.clone();
        assert_eq!(
            cloned.bytes_reserved(),
            rescanned_term_interner_bytes_reserved(&cloned),
            "clone must recompute capacities through its cloned containers"
        );

        interner.reset();
        assert_eq!(
            interner.bytes_reserved(),
            rescanned_term_interner_bytes_reserved(&interner),
            "reset drops collision vectors while retaining outer containers"
        );
    }

    /// Pins the span-mirror invariant documented on [`BucketEntry`]:
    /// `entry.span == spans[entry.id]` for every entry reachable from
    /// `buckets`, across One buckets, forced `Many` collisions, duplicates,
    /// and reset/reuse cycles. If an insert path ever stores a stale or
    /// wrong span inline, `matches` would verify against the wrong key
    /// bytes and dedup would silently break — this test catches the
    /// mirror drift directly.
    #[test]
    fn bucket_entries_mirror_spans_across_collisions_and_reset() {
        fn assert_span_mirror<S: BuildHasher>(interner: &TermInterner<S>) {
            let mut seen = 0_usize;
            for bucket in interner.buckets.values() {
                match bucket {
                    Bucket::One(entry) => {
                        assert_eq!(
                            entry.span, interner.spans[entry.id as usize],
                            "One-bucket entry span diverged from spans[{}]",
                            entry.id
                        );
                        seen += 1;
                    }
                    Bucket::Many(entries) => {
                        for entry in entries {
                            assert_eq!(
                                entry.span, interner.spans[entry.id as usize],
                                "Many-bucket entry span diverged from spans[{}]",
                                entry.id
                            );
                            seen += 1;
                        }
                    }
                }
            }
            assert_eq!(
                seen,
                interner.len(),
                "every interned id must appear exactly once across buckets"
            );
        }

        // Normal hasher: One-dominant buckets, duplicates on the hit path.
        let mut interner = TermInterner::new();
        for i in 0..500_u32 {
            let term = format!("mirror-{i:03}");
            let first = interner.intern((i % 4) as u16, term.as_bytes());
            let again = interner.intern((i % 4) as u16, term.as_bytes());
            assert_eq!(first, again, "duplicate intern must dedup via the mirror");
        }
        assert_span_mirror(&interner);

        // Reset drops both containers together; reuse re-establishes the
        // mirror against fresh arena spans.
        interner.reset();
        assert_span_mirror(&interner);
        for i in 0..100_u32 {
            let term = format!("post-reset-{i:03}");
            interner.intern(0, term.as_bytes());
        }
        assert_span_mirror(&interner);

        // Constant hasher: every key rides the Many verification path.
        let mut colliding: TermInterner<ConstBuild> =
            TermInterner::with_hasher(ConstBuild::default());
        for i in 0..200_u32 {
            let term = format!("mirror-collide-{i:03}");
            colliding.intern((i % 3) as u16, term.as_bytes());
        }
        assert_span_mirror(&colliding);
    }

    #[test]
    fn budget_accounting_is_monotone_and_bounded() {
        let mut interner = TermInterner::new();
        let long = vec![b'x'; MAX_TERM_BYTES];
        interner.intern(0, &long);
        let after_long = interner.bytes_used();
        interner.intern(0, b"z");
        let mut prev = interner.bytes_used();
        assert!(
            prev >= after_long,
            "reusing scratch for a shorter key must not reduce live bytes"
        );
        let mut term_bytes_total = long.len() + b"z".len() + 2 * FIELD_PREFIX_BYTES;
        for i in 0..5000u32 {
            let term = format!("budget-term-{i}");
            term_bytes_total += term.len() + FIELD_PREFIX_BYTES;
            interner.intern(0, term.as_bytes());
            let now = interner.bytes_used();
            assert!(now >= prev, "bytes_used must be monotone under inserts");
            prev = now;
        }
        // Accounting must at least cover the raw key bytes and stay within an
        // order of magnitude (approximation contract documented on bytes_used;
        // arena reservation rounds up to chunk granularity).
        assert!(prev >= term_bytes_total, "must cover raw key bytes");
        assert!(
            prev <= term_bytes_total.max(DEFAULT_ARENA_CHUNK_BYTES) * 10,
            "accounting should not wildly overestimate: {prev} vs {term_bytes_total}"
        );
    }

    #[test]
    fn empty_arena_reserves_nothing_until_first_write() {
        let mut arena = ByteArena::with_chunk_size(DEFAULT_ARENA_CHUNK_BYTES);
        assert_eq!(arena.bytes_used(), 0);
        assert_eq!(arena.bytes_reserved(), 0);
        assert_eq!(arena.chunk_count(), 0);

        arena.reset();
        assert_eq!(arena.bytes_reserved(), 0);
        assert_eq!(arena.chunk_count(), 0);

        let span = arena.push(b"first-term");
        assert_eq!(arena.resolve(span), b"first-term");
        assert_eq!(arena.bytes_reserved(), DEFAULT_ARENA_CHUNK_BYTES);
        assert_eq!(arena.chunk_count(), 1);
    }

    #[test]
    fn oversized_terms_get_dedicated_chunks_and_reset_drops_them() {
        let mut arena = ByteArena::with_chunk_size(4096);
        let big = vec![0xAB; 100_000];
        let span = arena.push(&big);
        assert_eq!(arena.resolve(span), big.as_slice());
        // Standard chunk still usable after the oversized insert.
        let small = arena.push(b"small");
        assert_eq!(arena.resolve(small), b"small");
        let chunks_with_big = arena.chunk_count();
        arena.reset();
        assert!(
            arena.chunk_count() < chunks_with_big,
            "reset must drop dedicated oversized chunks (RSS ratchet guard)"
        );
        assert_eq!(arena.bytes_used(), 0);
    }

    #[test]
    fn reset_reuse_is_allocation_stable_across_cycles() {
        // Soak: after the first cycle establishes capacity, later identical
        // cycles must not grow reserved bytes or chunk count (the no-leak /
        // RSS-stability contract). Logs per-cycle stats for diagnosis.
        let mut interner = TermInterner::new();
        let mut reserved_after_cycle = Vec::new();
        for cycle in 0..8 {
            for i in 0..20_000u32 {
                let term = format!("cycle-term-{i}");
                interner.intern((i % 4) as u16, term.as_bytes());
            }
            let (used, reserved, chunks) = interner.arena_stats();
            tracing::info!(
                cycle,
                used,
                reserved,
                chunks,
                terms = interner.len(),
                "soak cycle"
            );
            reserved_after_cycle.push((reserved, chunks));
            interner.reset();
            assert_eq!(interner.len(), 0);
            assert!(interner.is_empty());
        }
        let (first_reserved, first_chunks) = reserved_after_cycle[1];
        for (i, (reserved, chunks)) in reserved_after_cycle.iter().enumerate().skip(2) {
            assert_eq!(
                (*reserved, *chunks),
                (first_reserved, first_chunks),
                "cycle {i} changed arena footprint — allocation not stable"
            );
        }
    }

    #[test]
    fn empty_term_and_empty_interner_edges() {
        let mut interner = TermInterner::new();
        assert!(interner.is_empty());
        assert!(interner.sorted_ids().is_empty());
        // Empty term bytes are legal at this layer (the tokenizer never emits
        // them, but the interner must not corrupt on them).
        let id = interner.intern(7, b"");
        assert_eq!(interner.field_and_term(id), (7, b"".as_slice()));
        assert_eq!(interner.intern(7, b""), id);
    }

    #[test]
    fn fieldnorm_columns_retain_exact_lengths_and_quantized_boundaries() {
        assert_eq!(fieldnorm_to_id(40), 40);
        assert_eq!(fieldnorm_to_id(41), 40);
        assert_eq!(fieldnorm_to_id(42), 41);

        let counts = [0_u32, 1, 40, 41, 42, 100];
        let mut accumulator = ColumnarAccumulator::new(DEFAULT_SCHEMA).expect("valid schema");
        for (doc_ord, count) in counts.into_iter().enumerate() {
            let text = "word ".repeat(count as usize);
            accumulator
                .add_document(
                    u32::try_from(doc_ord).expect("small doc ordinal"),
                    &[IndexedFieldValue::new(1, &text)],
                )
                .expect("document accumulates");
        }
        let content = accumulator.field(1).expect("content field");
        assert_eq!(content.document_lengths(), &counts);
        let expected_ids: Vec<u8> = counts.into_iter().map(fieldnorm_to_id).collect();
        assert_eq!(content.fieldnorm_ids(), expected_ids);
        assert_eq!(
            content.total_tokens(),
            counts.into_iter().map(u64::from).sum::<u64>()
        );
    }

    #[test]
    fn document_validation_is_atomic_and_ordinals_are_strictly_ascending() {
        let mut accumulator = ColumnarAccumulator::new(DEFAULT_SCHEMA).expect("valid schema");
        assert!(matches!(
            accumulator.add_document(
                4,
                &[
                    IndexedFieldValue::new(1, "first"),
                    IndexedFieldValue::new(1, "duplicate"),
                ],
            ),
            Err(AccumulatorError::DuplicateField {
                doc_ord: 4,
                field_ord: 1
            })
        ));
        assert_eq!(accumulator.document_count(), 0);
        assert_eq!(accumulator.token_count(), 0);
        assert!(accumulator.terms().is_empty());

        assert!(matches!(
            accumulator.add_document(4, &[IndexedFieldValue::new(99, "unknown")]),
            Err(AccumulatorError::UnknownField { field_ord: 99 })
        ));
        assert!(matches!(
            accumulator.add_document(4, &[IndexedFieldValue::new(3, "stored")]),
            Err(AccumulatorError::NonStringField {
                field_ord: 3,
                field_name: "metadata_json"
            })
        ));
        assert_eq!(accumulator.document_count(), 0);

        accumulator
            .add_document(4, &[IndexedFieldValue::new(1, "valid")])
            .expect("first valid document");
        let token_count = accumulator.token_count();
        assert!(matches!(
            accumulator.add_document(4, &[]),
            Err(AccumulatorError::OutOfOrderDocument {
                previous: 4,
                current: 4
            })
        ));
        assert!(matches!(
            accumulator.add_document(3, &[]),
            Err(AccumulatorError::OutOfOrderDocument {
                previous: 4,
                current: 3
            })
        ));
        assert_eq!(accumulator.document_count(), 1);
        assert_eq!(accumulator.token_count(), token_count);

        // The analyzer-availability guard is bound to the FAMILY, not to the
        // accumulator: `ColumnarAccumulator::new` now uses
        // `CompiledAnalyzerFamily`, which implements every compiled pipeline so
        // that CASS-schema indexes are ingestable. The refusal therefore has to
        // be exercised through a deliberately narrow family — the default-only
        // tokenizer — which is what a caller supplying its own analyzer gets.
        assert!(matches!(
            ColumnarAccumulator::with_analyzer(
                UNSUPPORTED_ANALYZER_SCHEMA,
                FrankensearchTokenizer::default()
            ),
            Err(QuillError::Resource {
                resource: "analyzer pipeline",
                detail,
            })
                if detail.contains("field 0 (cass_text)")
                    && detail.contains("CassHyphenNormalize")
        ));
        // The complete family accepts the same schema, which is the point of
        // the change: no compiled descriptor is unindexable.
        assert!(ColumnarAccumulator::new(UNSUPPORTED_ANALYZER_SCHEMA).is_ok());
    }

    #[test]
    fn lease_relative_document_ordinal_boundary_is_enforced_atomically() {
        let mut at_boundary = ColumnarAccumulator::new(DEFAULT_SCHEMA).expect("valid schema");
        at_boundary
            .add_document(
                DOC_ORDS_PER_LEASE - 1,
                &[IndexedFieldValue::new(1, "last legal document")],
            )
            .expect("last lease-relative ordinal is valid");
        assert_eq!(at_boundary.document_ords(), &[DOC_ORDS_PER_LEASE - 1]);

        let mut outside = ColumnarAccumulator::new(DEFAULT_SCHEMA).expect("valid schema");
        assert_eq!(
            outside.add_document(
                DOC_ORDS_PER_LEASE,
                &[IndexedFieldValue::new(1, "must not mutate")],
            ),
            Err(AccumulatorError::DocumentOutsideLease {
                doc_ord: DOC_ORDS_PER_LEASE,
            })
        );
        assert_eq!(outside.document_count(), 0);
        assert_eq!(outside.token_count(), 0);
        assert!(outside.terms().is_empty());
    }

    #[test]
    fn oversized_document_token_is_not_counted_but_keeps_following_position() {
        let oversized = "x".repeat(MAX_TERM_BYTES + 1);
        let text = format!("head {oversized} tail");
        let mut accumulator = ColumnarAccumulator::new(DEFAULT_SCHEMA).expect("valid schema");
        let report = accumulator
            .add_document(0, &[IndexedFieldValue::new(1, &text)])
            .expect("document accumulates");
        assert_eq!(report.admitted_tokens, 2);
        assert_eq!(report.oversized_tokens, 1);
        let content = accumulator.field(1).expect("content field");
        assert_eq!(content.positions(), Some([0, 2].as_slice()));
        assert_eq!(content.document_lengths(), &[2]);
        assert_eq!(content.fieldnorm_ids(), &[fieldnorm_to_id(2)]);
        assert_eq!(content.total_tokens(), 2);
    }

    #[test]
    fn near_two_mib_document_preserves_u32_phrase_tail_positions() {
        const TARGET_BYTES: usize = 2 * 1024 * 1024;
        // Exactly 32 bytes: the 65,535 repeats put `needle` at position 65,535
        // and `tail` at 65,536, so a u16 position would wrap across the phrase.
        const FILLER: &str = "abcdefghijklmnopqrstuvwxyz01234 ";
        const TAIL: &str = "needle tail";
        let repeats = (TARGET_BYTES - TAIL.len()) / FILLER.len();
        let mut text = String::with_capacity(repeats * FILLER.len() + TAIL.len());
        for _ in 0..repeats {
            text.push_str(FILLER);
        }
        text.push_str(TAIL);
        assert!(text.len() <= TARGET_BYTES);
        assert!(TARGET_BYTES - text.len() < FILLER.len());
        assert_eq!(repeats, usize::from(u16::MAX));

        let mut accumulator = ColumnarAccumulator::new(DEFAULT_SCHEMA).expect("valid schema");
        accumulator
            .add_document(17, &[IndexedFieldValue::new(1, &text)])
            .expect("large document accumulates");
        let content = accumulator.field(1).expect("content field");
        let positions = content.positions().expect("content stores positions");
        let expected_needle = u32::try_from(repeats).expect("fixture position fits u32");
        assert_eq!(
            &positions[positions.len() - 2..],
            &[expected_needle, expected_needle + 1]
        );
        assert_eq!(positions[positions.len() - 2], u32::from(u16::MAX));
        assert!(positions[positions.len() - 1] > u32::from(u16::MAX));
        assert_eq!(&content.doc_ords()[content.len() - 2..], &[17, 17]);
        let needle_id = content.term_ids()[content.len() - 2];
        let tail_id = content.term_ids()[content.len() - 1];
        assert_eq!(
            accumulator.terms().field_and_term(needle_id),
            (1, b"needle".as_slice())
        );
        assert_eq!(
            accumulator.terms().field_and_term(tail_id),
            (1, b"tail".as_slice())
        );
        assert_eq!(
            content.document_lengths(),
            &[u32::try_from(repeats + 2).expect("fixture count fits u32")]
        );
        assert!(
            phrase_matches(content, 17, &[needle_id, tail_id]),
            "tail phrase must match beyond the u16 position boundary"
        );
        assert!(
            !phrase_matches(content, 17, &[tail_id, needle_id]),
            "reversed tail phrase must not match"
        );
    }

    #[test]
    fn low_cardinality_columns_count_toward_budget_and_reset_reuses_capacity() {
        let text = "x ".repeat(20_000);
        let mut accumulator = ColumnarAccumulator::new(DEFAULT_SCHEMA).expect("valid schema");
        let baseline = accumulator.bytes_reserved();
        let first = accumulator
            .add_document(0, &[IndexedFieldValue::new(1, &text)])
            .expect("first cycle");
        assert!(first.bytes_reserved > baseline + 20_000 * 8);
        assert!(accumulator.should_flush(first.bytes_used));
        assert!(!accumulator.should_flush(first.bytes_used + 1));
        let retained = first.bytes_reserved;
        let live = first.bytes_used;

        accumulator.reset();
        assert_eq!(accumulator.document_count(), 0);
        assert_eq!(accumulator.token_count(), 0);
        assert!(accumulator.terms().is_empty());
        for field in accumulator.fields() {
            assert!(field.document_lengths().is_empty());
            assert!(field.fieldnorm_ids().is_empty());
        }
        for field in accumulator.stored_fields() {
            assert_eq!(field.document_count(), 0);
            assert_eq!(field.offsets(), &[0]);
            assert!(field.presence().is_empty());
            assert!(field.blob().is_empty());
        }
        assert_eq!(accumulator.bytes_reserved(), retained);
        assert!(
            !accumulator.should_flush(live),
            "retained spare capacity must not force one-document flush cycles"
        );

        let second = accumulator
            .add_document(0, &[IndexedFieldValue::new(1, &text)])
            .expect("second cycle");
        assert_eq!(second.bytes_reserved, retained);
        assert_eq!(second.bytes_used, live);
        assert!(accumulator.should_flush(live));
    }

    #[test]
    fn shorter_final_token_cannot_reduce_accumulator_live_bytes() {
        let long = "x".repeat(MAX_TERM_BYTES);
        let mut accumulator = ColumnarAccumulator::new(DEFAULT_SCHEMA).expect("valid schema");
        let after_long = accumulator
            .add_document(0, &[IndexedFieldValue::new(1, &long)])
            .expect("maximum admitted token accumulates")
            .bytes_used;
        let after_short = accumulator
            .add_document(1, &[IndexedFieldValue::new(1, "y")])
            .expect("shorter token accumulates")
            .bytes_used;
        assert!(
            after_short >= after_long,
            "reusable analyzer scratch must not make live accounting decrease"
        );
    }

    #[test]
    fn budget_includes_outer_field_column_allocation() {
        let accumulator = ColumnarAccumulator::new(DEFAULT_SCHEMA).expect("valid schema");
        let outer_fields = accumulator
            .fields
            .capacity()
            .saturating_mul(std::mem::size_of::<FieldTokenColumns>());
        assert!(outer_fields > 0);
        let outer_stored_fields = accumulator
            .stored_fields
            .capacity()
            .saturating_mul(std::mem::size_of::<StoredFieldColumns>());
        assert!(outer_stored_fields > 0);
        let outer_numeric_fields = accumulator
            .numeric_fields
            .capacity()
            .saturating_mul(std::mem::size_of::<NumericFieldColumns>());
        assert!(outer_numeric_fields > 0);
        let exact_components = accumulator
            .terms
            .bytes_reserved()
            .saturating_add(outer_fields)
            .saturating_add(
                accumulator
                    .fields
                    .iter()
                    .map(FieldTokenColumns::bytes_reserved)
                    .sum::<usize>(),
            )
            .saturating_add(outer_stored_fields)
            .saturating_add(
                accumulator
                    .stored_fields
                    .iter()
                    .map(StoredFieldColumns::bytes_reserved)
                    .sum::<usize>(),
            )
            .saturating_add(outer_numeric_fields)
            .saturating_add(
                accumulator
                    .numeric_fields
                    .iter()
                    .map(NumericFieldColumns::bytes_reserved)
                    .sum::<usize>(),
            )
            .saturating_add(
                accumulator
                    .document_ords
                    .capacity()
                    .saturating_mul(std::mem::size_of::<u32>()),
            )
            .saturating_add(accumulator.seen_fields.capacity().div_ceil(8))
            .saturating_add(accumulator.analyzer.bytes_reserved());
        assert_eq!(accumulator.bytes_reserved(), exact_components);
    }

    #[test]
    fn delta_flush_reuses_a_primed_snapshot_term_order_without_byte_drift() {
        let input = DeltaFlushInput {
            segment_id: 0xfeed_beef,
            created_unix_s: 1_700_000_000,
            engine_version: 0x0001_0002,
        };
        let canonical = flush_delta_snapshot(&delta_streaming_snapshot(), input)
            .expect("unprimed Delta flush")
            .expect("nonempty Delta snapshot seals");

        let snapshot = delta_streaming_snapshot();
        reset_sorted_ids_calls();
        let primed_terms = snapshot
            .ordered_terms()
            .map(|term| term.term().to_vec())
            .collect::<Vec<_>>();
        assert_eq!(
            primed_terms,
            [b"alpha".to_vec(), b"beta".to_vec(), b"zeta".to_vec()]
        );
        assert_eq!(
            sorted_ids_calls(),
            1,
            "priming must build the immutable snapshot's one canonical ID order"
        );

        let streamed = flush_delta_snapshot(&snapshot, input)
            .expect("primed Delta flush")
            .expect("nonempty primed Delta snapshot seals");
        assert_eq!(streamed.as_bytes(), canonical.as_bytes());
        assert_eq!(
            sorted_ids_calls(),
            1,
            "a primed Delta flush must reuse the cached IDs instead of sorting a second full view"
        );
    }

    #[test]
    fn radix_flush_is_byte_identical_and_reopens_every_section() {
        crate::quiver::reset_stored_meta_materializations();
        let mut accumulator =
            ColumnarAccumulator::new(MIXED_POSITION_SCHEMA).expect("valid mixed schema");
        accumulator
            .add_document_with_stored(
                2,
                &[
                    IndexedFieldValue::new(0, "doc-a"),
                    IndexedFieldValue::new(1, "alpha beta alpha"),
                    IndexedFieldValue::new(2, "alpha alpha"),
                ],
                &[StoredFieldValue::new(3, b"stored-a")],
            )
            .expect("first sparse document accumulates");
        accumulator
            .add_document_with_stored(
                5,
                &[
                    IndexedFieldValue::new(0, "doc-b"),
                    IndexedFieldValue::new(1, "beta alpha"),
                    IndexedFieldValue::new(2, "gamma"),
                ],
                &[StoredFieldValue::new(3, b"stored-b")],
            )
            .expect("second sparse document accumulates");
        let identities = [
            FlushDocumentInput::from_canonical_content(2, "doc-a", b"canonical-a"),
            FlushDocumentInput::from_canonical_content(5, "doc-b", b"canonical-b"),
        ];
        let input = FlushSegmentInput {
            segment_id: 0xfeed_beef,
            lease_docid_base: 65_536,
            created_unix_s: 1_700_000_000,
            engine_version: 0x0001_0002,
            documents: &identities,
        };

        let first = flush_accumulator(&accumulator, input).expect("first flush");
        let second = flush_accumulator(&accumulator, input).expect("second flush");
        assert_eq!(
            crate::quiver::stored_meta_materializations(),
            0,
            "shipping accumulator flush must emit borrowed STOREDMETA directly"
        );
        let owned_control = EncodedStoredMetaSection::encode_accumulator(
            65_538,
            65_542,
            input.lease_docid_base,
            &accumulator,
        )
        .expect("the former owned STOREDMETA control still encodes");
        assert_eq!(crate::quiver::stored_meta_materializations(), 1);
        assert_eq!(first.as_bytes(), second.as_bytes());
        assert_eq!(accumulator.document_ords(), &[2, 5]);

        let reader = SegmentReader::from_bytes(first.as_bytes(), MIXED_POSITION_SCHEMA)
            .expect("segment reopens");
        reader.verify().expect("all section witnesses verify");
        assert_eq!(reader.header().docid_lo, 65_538);
        assert_eq!(reader.header().docid_hi, 65_542);
        assert_eq!(reader.header().doc_count, 2);
        let postings_bytes = reader
            .section(SectionKind::POSTINGS)
            .expect("POSTINGS checksum")
            .expect("POSTINGS required");
        let positions_bytes = reader
            .section(SectionKind::POSITIONS)
            .expect("POSITIONS checksum")
            .expect("POSITIONS required");
        let blockmax_bytes = reader
            .section(SectionKind::BLOCKMAX)
            .expect("BLOCKMAX checksum")
            .expect("BLOCKMAX required");
        let sections = TermSectionLengths {
            postings: u64::try_from(postings_bytes.len()).expect("POSTINGS length"),
            positions: Some(u64::try_from(positions_bytes.len()).expect("POSITIONS length")),
            blockmax: u64::try_from(blockmax_bytes.len()).expect("BLOCKMAX length"),
        };
        let dictionary = TermDictionary::parse(
            reader
                .section(SectionKind::TERMDICT)
                .expect("TERMDICT checksum")
                .expect("TERMDICT required"),
            MIXED_POSITION_SCHEMA,
            sections,
        )
        .expect("TERMDICT reopens");
        assert_eq!(dictionary.term_count() as usize, accumulator.terms().len());

        for term_id in 0..u32::try_from(accumulator.terms().len()).expect("term count fits u32") {
            let (field_ord, term) = accumulator.terms().field_and_term(term_id);
            let field = accumulator
                .fields()
                .iter()
                .find(|field| field.field_ord() == field_ord)
                .expect("term field exists");
            let mut expected_runs = Vec::<(u32, u32, Vec<u32>)>::new();
            for index in 0..field.term_ids().len() {
                if field.term_ids()[index] != term_id {
                    continue;
                }
                let doc_id =
                    u32::try_from(input.lease_docid_base + u64::from(field.doc_ords()[index]))
                        .expect("fixture document id fits u32");
                if let Some((previous_doc, frequency, run_positions)) = expected_runs.last_mut()
                    && *previous_doc == doc_id
                {
                    *frequency += 1;
                    if let Some(positions) = field.positions() {
                        run_positions.push(positions[index]);
                    }
                } else {
                    expected_runs.push((
                        doc_id,
                        1,
                        field
                            .positions()
                            .map_or_else(Vec::new, |positions| vec![positions[index]]),
                    ));
                }
            }
            let entry = dictionary
                .lookup(field_ord, term)
                .expect("term lookup is valid")
                .expect("every interned term is emitted");
            assert_eq!(
                entry.metadata.doc_freq,
                u32::try_from(expected_runs.len()).expect("fixture doc frequency fits u32"),
                "doc_freq drift for field {field_ord} term {:?}",
                String::from_utf8_lossy(term)
            );
            let posting_start =
                usize::try_from(entry.metadata.postings.offset).expect("posting offset");
            let posting_end = posting_start
                + usize::try_from(entry.metadata.postings.len).expect("posting length");
            let posting_list = PostingList::parse(
                &postings_bytes[posting_start..posting_end],
                entry.metadata.doc_freq,
            )
            .expect("posting list reopens");
            let decoded = posting_list.decode_all().expect("posting list decodes");
            let expected_postings = expected_runs
                .iter()
                .map(|(doc_id, frequency, _)| Posting::new(*doc_id, *frequency))
                .collect::<Vec<_>>();
            assert_eq!(
                decoded,
                expected_postings,
                "posting drift for field {field_ord} term {:?}",
                String::from_utf8_lossy(term)
            );
            if field.positions().is_some() {
                let position_span = entry.metadata.positions.expect("position span required");
                let position_start =
                    usize::try_from(position_span.offset).expect("position offset");
                let position_end =
                    position_start + usize::try_from(position_span.len).expect("position length");
                let position_list = PositionList::parse(
                    &positions_bytes[position_start..position_end],
                    &posting_list,
                )
                .expect("position list reopens");
                for (ordinal, (_, _, expected_positions)) in expected_runs.iter().enumerate() {
                    let actual_positions = position_list
                        .positions_for_ordinal(
                            u32::try_from(ordinal).expect("fixture posting ordinal fits u32"),
                        )
                        .expect("position run exists")
                        .collect::<Result<Vec<_>, _>>()
                        .expect("position run decodes");
                    assert_eq!(actual_positions, *expected_positions);
                }
            } else {
                assert!(entry.metadata.positions.is_none());
            }
        }

        let alpha = dictionary
            .lookup(1, b"alpha")
            .expect("alpha lookup")
            .expect("alpha exists");
        assert_eq!(alpha.metadata.doc_freq, 2);
        let posting_start =
            usize::try_from(alpha.metadata.postings.offset).expect("posting offset");
        let posting_end =
            posting_start + usize::try_from(alpha.metadata.postings.len).expect("posting length");
        let postings = PostingList::parse(
            &postings_bytes[posting_start..posting_end],
            alpha.metadata.doc_freq,
        )
        .expect("alpha postings reopen");
        assert_eq!(
            postings.decode_all().expect("alpha postings decode"),
            [Posting::new(65_538, 2), Posting::new(65_541, 1)]
        );
        let position_span = alpha.metadata.positions.expect("alpha stores positions");
        let position_start = usize::try_from(position_span.offset).expect("position offset");
        let position_end =
            position_start + usize::try_from(position_span.len).expect("position length");
        let positions =
            PositionList::parse(&positions_bytes[position_start..position_end], &postings)
                .expect("alpha positions reopen");
        assert_eq!(
            positions
                .positions_for_ordinal(0)
                .expect("first alpha run")
                .collect::<Result<Vec<_>, _>>()
                .expect("first alpha positions"),
            [0, 2]
        );
        assert_eq!(
            positions
                .positions_for_ordinal(1)
                .expect("second alpha run")
                .collect::<Result<Vec<_>, _>>()
                .expect("second alpha positions"),
            [1]
        );

        let basic_alpha = dictionary
            .lookup(2, b"alpha")
            .expect("positionless alpha lookup")
            .expect("positionless alpha exists");
        let basic_start =
            usize::try_from(basic_alpha.metadata.postings.offset).expect("Basic posting offset");
        let basic_end = basic_start
            + usize::try_from(basic_alpha.metadata.postings.len).expect("Basic posting length");
        let basic_postings = PostingList::parse(
            &postings_bytes[basic_start..basic_end],
            basic_alpha.metadata.doc_freq,
        )
        .expect("Basic postings reopen");
        assert_eq!(
            basic_postings.decode_all().expect("Basic postings decode"),
            [Posting::new(65_538, 2)],
            "positionless text preserves term frequency without storing position lists"
        );
        let positionless = accumulator.field(2).expect("positionless field");
        assert_eq!(
            positionless.document_lengths(),
            &[2, 1],
            "Basic postings still retain complete token counts for fieldnorms"
        );

        let id_map = IdMapSection::parse(
            reader
                .section(SectionKind::IDMAP)
                .expect("IDMAP checksum")
                .expect("IDMAP required"),
            65_538,
            65_542,
        )
        .expect("IDMAP reopens");
        assert_eq!(id_map.get(65_538).expect("first id").document_id(), "doc-a");
        assert!(!id_map.contains(65_539));
        assert!(!id_map.contains(65_540));
        assert_eq!(
            id_map.get(65_541).expect("second id").document_id(),
            "doc-b"
        );
        let id_hash = IdHashSection::parse(
            reader
                .section(SectionKind::IDHASH)
                .expect("IDHASH checksum")
                .expect("IDHASH required"),
            id_map,
        )
        .expect("IDHASH reopens");
        assert_eq!(id_hash.lookup("doc-a"), Some(65_538));
        assert_eq!(id_hash.lookup("doc-b"), Some(65_541));

        let stats = StatsSection::parse(
            reader
                .section(SectionKind::STATS)
                .expect("STATS checksum")
                .expect("STATS required"),
            &[0, 1, 2],
            2,
        )
        .expect("STATS reopens");
        assert_eq!(stats.field(0), Some(FieldStats::new(0, 2, 2)));
        assert_eq!(stats.field(1), Some(FieldStats::new(1, 5, 2)));
        assert_eq!(stats.field(2), Some(FieldStats::new(2, 3, 2)));

        let stored = crate::quiver::StoredMetaSection::parse(
            reader
                .section(SectionKind::STOREDMETA)
                .expect("STOREDMETA checksum")
                .expect("STOREDMETA required"),
            65_538,
            65_542,
            &[3],
        )
        .expect("STOREDMETA reopens");
        let stored_field = stored.field(3).expect("stored field");
        assert_eq!(stored_field.get(65_538), Some(b"stored-a".as_slice()));
        assert_eq!(stored_field.get(65_539), None);
        assert_eq!(stored_field.get(65_541), Some(b"stored-b".as_slice()));
        assert_eq!(
            reader
                .section(SectionKind::STOREDMETA)
                .expect("STOREDMETA checksum")
                .expect("STOREDMETA required"),
            owned_control.as_bytes(),
            "borrowed shipping emission must remain byte-identical to the owned control"
        );
    }

    // ── E1.8: Scribe unit/property tests (tokenizer/CASS parity, accumulator
    //          invariants, radix-flush determinism). E2E ingest round-trip and
    //          the LabRuntime cancellation leak-oracle live in
    //          `crates/frankensearch-quill/tests/scribe_e2e.rs`.

    /// First token-stream divergence as `(source byte offset, lane index mod 32)`
    /// so a failing lane-edge sweep case pinpoints the straddling boundary.
    #[cfg(feature = "tantivy-oracle")]
    fn first_divergent_offset(a: &[AnalyzedToken], b: &[AnalyzedToken]) -> Option<(usize, usize)> {
        for (ta, tb) in a.iter().zip(b.iter()) {
            if ta != tb {
                return Some((ta.offset_from, ta.offset_from % 32));
            }
        }
        if a.len() == b.len() {
            return None;
        }
        let shared = a.len().min(b.len());
        let off = a
            .get(shared)
            .or_else(|| b.get(shared))
            .map_or(0, |token| token.offset_from);
        Some((off, off % 32))
    }

    #[cfg(feature = "tantivy-oracle")]
    #[test]
    fn e18_tokenizer_lane_edge_sweep_1_to_129_bytes_matches_scalar_and_incumbent() {
        // Sweep a separator (hence a token start AND end) across every byte
        // offset for inputs sized 1..=129 bytes, so a token boundary lands at
        // every 8/16/32-byte SWAR lane edge. Parity vs the scalar char-walk
        // oracle on every case; vs the shipping incumbent on the lane-edge
        // subset to bound tokenizer-construction cost.
        for len in 1..=129usize {
            for sep_pos in 0..len {
                let input: String = (0..len)
                    .map(|i| if i == sep_pos { ' ' } else { 'a' })
                    .collect();
                let swar = analyzed_tokens(&input);
                let scalar = scalar_reference_tokens(&input);
                if let Some((off, lane)) = first_divergent_offset(&swar, &scalar) {
                    panic!(
                        "len={len} sep_pos={sep_pos}: SWAR diverged from the scalar reference at byte offset {off} (lane {lane}) for {input:?}"
                    );
                }
                if sep_pos % 8 == 0 {
                    let incumbent = incumbent_tokens(&input);
                    if let Some((off, lane)) = first_divergent_offset(&swar, &incumbent) {
                        panic!(
                            "len={len} sep_pos={sep_pos}: SWAR diverged from the shipping incumbent at byte offset {off} (lane {lane}) for {input:?}"
                        );
                    }
                }
            }
        }

        // Multi-byte scalars (2/3/4 bytes) straddling every lane edge.
        for mb in ['é', '中', '𠀀'] {
            for pad in 0..40usize {
                let mut input = "a".repeat(pad);
                input.push(mb);
                input.push_str("bb");
                let swar = analyzed_tokens(&input);
                let scalar = scalar_reference_tokens(&input);
                if let Some((off, lane)) = first_divergent_offset(&swar, &scalar) {
                    panic!(
                        "mb={mb:?} pad={pad}: SWAR diverged from the scalar reference at byte offset {off} (lane {lane}) for {input:?}"
                    );
                }
            }
        }
    }

    #[cfg(feature = "tantivy-oracle")]
    #[test]
    fn e18_cass_family_parity_including_cjk_extension_b() {
        // CJK Extension-B (U+20000..=U+2A6DF, 4-byte UTF-8) is inside
        // `is_cass_cjk`, so the native CASS families must bigram-decompose it
        // exactly like the shipping incumbent. Mix Ext-B with ASCII, hyphens,
        // and BMP CJK so hyphen-normalize and prefix-normalize both exercise it.
        let cases = [
            "\u{20000}\u{20001}\u{2A6DF}",
            "alpha-\u{20000}\u{20001}",
            "\u{20000}beta\u{4E00}\u{20002}",
            "POL-358 \u{20000}\u{20001} gamma",
            "\u{20000}-\u{20001}-code",
            "mix\u{20000}東京\u{2A700}tail",
        ];
        for kind in [
            AnalyzerKind::CassHyphenNormalize,
            AnalyzerKind::CassPrefixNormalize,
        ] {
            for case in cases {
                assert_eq!(
                    cass_tokens(kind, case),
                    incumbent_cass_tokens(kind, case),
                    "native CASS {kind:?} diverged from the shipping incumbent for {case:?}"
                );
            }
        }
    }

    #[test]
    fn e18_accumulator_invariants_hold_under_randomized_doc_streams() {
        // Randomized ascending-doc-ord streams must keep every parallel column
        // aligned, doc ords monotonic, and the reset-reuse contract intact
        // (logical state cleared, scratch capacity retained).
        let mut rng = DeterministicRng(0x1f9a_c3d7_5e21_0b46);
        for _round in 0..64 {
            let mut accumulator =
                ColumnarAccumulator::new(MIXED_POSITION_SCHEMA).expect("valid mixed schema");
            let doc_count = 1 + rng.choose(24);
            let mut previous: Option<u32> = None;
            let mut expected_docs = 0_u32;
            let mut expected_tokens = 0_usize;
            for _ in 0..doc_count {
                let doc_ord =
                    previous.map_or(0, |prev| prev + 1 + u32::try_from(rng.choose(4)).unwrap());
                previous = Some(doc_ord);
                let keyword = randomized_text(&mut rng);
                let positional = randomized_text(&mut rng);
                let plain = randomized_text(&mut rng);
                let accumulation = accumulator
                    .add_document_with_stored(
                        doc_ord,
                        &[
                            IndexedFieldValue::new(0, &keyword),
                            IndexedFieldValue::new(1, &positional),
                            IndexedFieldValue::new(2, &plain),
                        ],
                        &[StoredFieldValue::new(3, keyword.as_bytes())],
                    )
                    .expect("randomized document accumulates");
                expected_docs += 1;
                expected_tokens += usize::try_from(accumulation.admitted_tokens).unwrap();
            }

            assert_eq!(
                accumulator.document_count(),
                usize::try_from(expected_docs).unwrap()
            );
            assert_eq!(accumulator.token_count(), expected_tokens);
            let ords = accumulator.document_ords();
            assert!(
                ords.windows(2).all(|pair| pair[0] < pair[1]),
                "document ords must be strictly ascending: {ords:?}"
            );
            for field in accumulator.fields() {
                let rows = field.term_ids().len();
                assert_eq!(field.doc_ords().len(), rows, "doc_ords column width drift");
                assert!(
                    field.fieldnorm_ids().len() <= accumulator.document_count(),
                    "fieldnorm ids cannot exceed one per document"
                );
                if let Some(positions) = field.positions() {
                    assert_eq!(positions.len(), rows, "positions column width drift");
                }
                assert!(
                    field.doc_ords().windows(2).all(|pair| pair[0] <= pair[1]),
                    "per-field doc ords must be non-decreasing"
                );
            }
            assert!(accumulator.bytes_reserved() >= accumulator.bytes_used());

            // Reset-reuse: logical state clears, scratch capacity is retained,
            // and the accumulator is immediately usable again.
            let reserved_before = accumulator.bytes_reserved();
            accumulator.reset();
            assert_eq!(accumulator.document_count(), 0);
            assert_eq!(accumulator.token_count(), 0);
            assert!(accumulator.document_ords().is_empty());
            assert!(
                accumulator.bytes_reserved() >= reserved_before / 2,
                "reset must retain most scratch capacity for reuse"
            );
            accumulator
                .add_document(0, &[IndexedFieldValue::new(1, "reuse after reset")])
                .expect("accumulator is reusable after reset");
            assert_eq!(accumulator.document_count(), 1);
        }
    }

    #[test]
    fn e18_radix_flush_is_deterministic_across_100_seeds() {
        // Same accumulator input -> byte-identical segment, and the Automatic
        // (possibly Rayon) path matches the serial Scalar reference, over 100
        // randomized seeds spanning the parallel-radix row-count threshold.
        for seed in 0..100_u64 {
            let mut rng = DeterministicRng(0xd1b5_4f00_a37e_c119 ^ seed.wrapping_mul(0x9E37_79B9));
            let mut accumulator =
                ColumnarAccumulator::new(MIXED_POSITION_SCHEMA).expect("valid mixed schema");
            let doc_count = 4 + rng.choose(28);
            let mut identities = Vec::with_capacity(doc_count);
            let mut doc_ord = 0_u32;
            for index in 0..doc_count {
                doc_ord += u32::try_from(rng.choose(3)).unwrap();
                let keyword = format!("doc-{seed}-{index}");
                let positional = randomized_text(&mut rng);
                let plain = randomized_text(&mut rng);
                accumulator
                    .add_document_with_stored(
                        doc_ord,
                        &[
                            IndexedFieldValue::new(0, &keyword),
                            IndexedFieldValue::new(1, &positional),
                            IndexedFieldValue::new(2, &plain),
                        ],
                        &[StoredFieldValue::new(3, positional.as_bytes())],
                    )
                    .expect("seeded document accumulates");
                identities.push((doc_ord, keyword));
                doc_ord += 1;
            }
            let flush_docs: Vec<FlushDocumentInput<'_>> = identities
                .iter()
                .map(|(ord, id)| {
                    FlushDocumentInput::from_canonical_content(*ord, id, id.as_bytes())
                })
                .collect();
            let input = FlushSegmentInput {
                segment_id: 0x5EED_0000 | seed,
                lease_docid_base: 65_536,
                created_unix_s: 1_700_000_000,
                engine_version: 0x0001_0002,
                documents: &flush_docs,
            };

            let scalar_a = flush_accumulator_with_mode(&accumulator, input, FlushMode::Scalar)
                .expect("scalar flush a");
            let scalar_b = flush_accumulator_with_mode(&accumulator, input, FlushMode::Scalar)
                .expect("scalar flush b");
            assert_eq!(
                scalar_a.as_bytes(),
                scalar_b.as_bytes(),
                "seed {seed}: repeated scalar flush must be byte-identical"
            );
            let automatic = flush_accumulator_with_mode(&accumulator, input, FlushMode::Automatic)
                .expect("automatic flush");
            assert_eq!(
                automatic.as_bytes(),
                scalar_a.as_bytes(),
                "seed {seed}: automatic radix flush must match the scalar reference"
            );
            SegmentReader::from_bytes(automatic.as_bytes(), MIXED_POSITION_SCHEMA)
                .expect("seeded segment reopens")
                .verify()
                .expect("seeded segment witnesses verify");
        }
    }

    #[test]
    fn fieldnorm_columns_seal_the_per_posting_lookup_bytes() {
        // The per-document fieldnorm columns must seal exactly the bytes of
        // the former per-posting `fieldnorm_to_id` lookup: sparse document
        // ordinals (DOCLEN holes), lengths past the linear fieldnorm buckets,
        // terms spanning several 128-posting BLOCKMAX blocks, and positional
        // and non-positional fields, under both radix modes.
        const WORDS: [&str; 4] = ["hot", "warm", "cold", "rare"];
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .expect("four-thread flush pool");
        for seed in 0..4_u64 {
            let mut rng = DeterministicRng(0x6f1e_1d0c_0b0a_0901 ^ seed.wrapping_mul(0x9E37_79B9));
            let mut accumulator =
                ColumnarAccumulator::new(MIXED_POSITION_SCHEMA).expect("valid mixed schema");
            let mut identities = Vec::new();
            let mut doc_ord = u32::try_from(1 + rng.choose(50)).expect("small first ordinal");
            for index in 0..300 {
                let keyword = format!("doc-{seed}-{index}");
                let mut positional = String::from("hot");
                for _ in 0..rng.choose(400) {
                    positional.push(' ');
                    positional.push_str(WORDS[rng.choose(WORDS.len())]);
                }
                let plain = format!("{} hot", randomized_text(&mut rng));
                let values = [
                    IndexedFieldValue::new(0, &keyword),
                    IndexedFieldValue::new(1, &positional),
                    IndexedFieldValue::new(2, &plain),
                ];
                // Every fifth document leaves the non-positional field out.
                let present = if rng.choose(5) == 0 { 2 } else { 3 };
                accumulator
                    .add_document(doc_ord, &values[..present])
                    .expect("seeded document accumulates");
                identities.push((doc_ord, keyword));
                doc_ord += 1 + u32::try_from(rng.choose(4)).expect("small ordinal gap");
            }

            let first_doc_ord = accumulator.first_doc_ord().expect("non-empty fixture");
            let last_doc_ord = accumulator.last_doc_ord().expect("non-empty fixture");
            let span = usize::try_from(last_doc_ord - first_doc_ord + 1).expect("span fits usize");
            let (_, doclen_columns) = build_doclen_columns(&accumulator, first_doc_ord, span)
                .expect("fixture DOCLEN columns");
            let fieldnorm_columns =
                build_fieldnorm_columns(&doclen_columns).expect("fixture fieldnorm columns");
            assert!(
                doclen_columns.iter().flatten().any(Option::is_none),
                "seed {seed}: the fixture must leave DOCLEN holes"
            );
            assert!(
                doclen_columns
                    .iter()
                    .flatten()
                    .flatten()
                    .any(|&length| u32::from(fieldnorm_to_id(length)) != length),
                "seed {seed}: the fixture must reach the nonlinear fieldnorm buckets"
            );
            for (doclens, fieldnorms) in doclen_columns.iter().zip(&fieldnorm_columns) {
                let expected: Vec<Option<u8>> = doclens
                    .iter()
                    .map(|length| length.map(fieldnorm_to_id))
                    .collect();
                assert_eq!(fieldnorms, &expected, "seed {seed}: fieldnorm column drift");
            }

            let flush_docs: Vec<FlushDocumentInput<'_>> = identities
                .iter()
                .map(|(ord, id)| {
                    FlushDocumentInput::from_canonical_content(*ord, id, id.as_bytes())
                })
                .collect();
            let input = FlushSegmentInput {
                segment_id: 0x00f1_e1d0 | seed,
                lease_docid_base: 2 * 65_536,
                created_unix_s: 1_700_000_000,
                engine_version: 0x0001_0002,
                documents: &flush_docs,
            };
            for mode in [FlushMode::Scalar, FlushMode::Automatic] {
                let seal = |lookup| {
                    pool.install(|| {
                        flush_accumulator_with_stored_meta_mode(
                            &accumulator,
                            input,
                            mode,
                            StoredMetaBuildMode::Borrowed,
                            lookup,
                        )
                    })
                    .expect("seeded seal")
                };
                let column = seal(FieldnormLookup::Column);
                let per_posting = seal(FieldnormLookup::PerPosting);
                assert_eq!(
                    column.as_bytes(),
                    per_posting.as_bytes(),
                    "seed {seed} {mode:?}: fieldnorm columns must seal the per-posting bytes"
                );
                SegmentReader::from_bytes(column.as_bytes(), MIXED_POSITION_SCHEMA)
                    .expect("seeded segment reopens")
                    .verify()
                    .expect("seeded segment witnesses verify");
            }
        }
    }

    #[test]
    fn e18_e2e_ingest_roundtrip_reopens_idmap_doclens_and_postings() {
        // Full accumulate -> flush -> reopen round-trip over a randomized 40-doc
        // corpus: every document id round-trips through IDMAP, each indexed field
        // reopens its DOCLEN, and every interned term's POSTINGS decode with the
        // exact recorded doc_freq. (The 2-doc exhaustive exact-position readback
        // is `radix_flush_is_byte_identical_and_reopens_every_section`; this
        // covers scale + randomization.)
        let mut rng = DeterministicRng(0x00e2_e0e2_face_1234);
        let mut accumulator =
            ColumnarAccumulator::new(MIXED_POSITION_SCHEMA).expect("valid mixed schema");
        let doc_count = 40_usize;
        let lease_base = 65_536_u64;
        let mut doc_ord = 0_u32;
        let mut identities = Vec::with_capacity(doc_count);
        for index in 0..doc_count {
            doc_ord += u32::try_from(rng.choose(3)).unwrap();
            let id = format!("e2e-doc-{index}");
            accumulator
                .add_document_with_stored(
                    doc_ord,
                    &[
                        IndexedFieldValue::new(0, &id),
                        IndexedFieldValue::new(1, &randomized_text(&mut rng)),
                        IndexedFieldValue::new(2, &randomized_text(&mut rng)),
                    ],
                    &[StoredFieldValue::new(3, id.as_bytes())],
                )
                .expect("e2e document accumulates");
            identities.push((doc_ord, id));
            doc_ord += 1;
        }
        let flush_docs: Vec<FlushDocumentInput<'_>> = identities
            .iter()
            .map(|(ord, id)| FlushDocumentInput::from_canonical_content(*ord, id, id.as_bytes()))
            .collect();
        let input = FlushSegmentInput {
            segment_id: 0x00E2_E000,
            lease_docid_base: lease_base,
            created_unix_s: 1_700_000_000,
            engine_version: 0x0001_0002,
            documents: &flush_docs,
        };
        let segment = flush_accumulator(&accumulator, input).expect("e2e flush");
        let reader = SegmentReader::from_bytes(segment.as_bytes(), MIXED_POSITION_SCHEMA)
            .expect("segment reopens");
        reader.verify().expect("all section witnesses verify");
        assert_eq!(
            reader.header().doc_count,
            u32::try_from(doc_count).expect("doc count fits u32")
        );

        // IDMAP: every ingested document id round-trips at its global docid.
        let id_map = IdMapSection::parse(
            reader
                .section(SectionKind::IDMAP)
                .expect("IDMAP checksum")
                .expect("IDMAP required"),
            reader.header().docid_lo,
            reader.header().docid_hi,
        )
        .expect("IDMAP reopens");
        for (ord, id) in &identities {
            let global = lease_base + u64::from(*ord);
            assert_eq!(
                id_map.get(global).expect("id present").document_id(),
                id.as_str(),
                "IDMAP round-trip drift at global docid {global}"
            );
        }

        // DOCLEN: reopens (verify() already checked its witness) with the
        // always-populated keyword field present, and returns a fieldnorm for
        // every ingested keyword document. The fieldnorm array is indexed over
        // the dense global-docid range, so its length tracks the range span, not
        // the sparse document count.
        let doclen = crate::quiver::DocLenSection::parse(
            reader
                .section(SectionKind::DOCLEN)
                .expect("DOCLEN checksum")
                .expect("DOCLEN required"),
            reader.header().docid_lo,
            reader.header().docid_hi,
            &[0, 1, 2],
        )
        .expect("DOCLEN reopens");
        let keyword_doclen = doclen.field(0).expect("keyword field DOCLEN reopens");
        for (ord, _) in &identities {
            let global = lease_base + u64::from(*ord);
            assert!(
                keyword_doclen.fieldnorm_id(global).is_some(),
                "keyword fieldnorm missing for global docid {global}"
            );
        }

        // POSTINGS: every interned term decodes with the recorded doc_freq.
        let postings_bytes = reader
            .section(SectionKind::POSTINGS)
            .expect("POSTINGS checksum")
            .expect("POSTINGS required");
        let positions_bytes = reader
            .section(SectionKind::POSITIONS)
            .expect("POSITIONS checksum")
            .expect("POSITIONS required");
        let blockmax_bytes = reader
            .section(SectionKind::BLOCKMAX)
            .expect("BLOCKMAX checksum")
            .expect("BLOCKMAX required");
        let dictionary = TermDictionary::parse(
            reader
                .section(SectionKind::TERMDICT)
                .expect("TERMDICT checksum")
                .expect("TERMDICT required"),
            MIXED_POSITION_SCHEMA,
            TermSectionLengths {
                postings: u64::try_from(postings_bytes.len()).expect("POSTINGS length"),
                positions: Some(u64::try_from(positions_bytes.len()).expect("POSITIONS length")),
                blockmax: u64::try_from(blockmax_bytes.len()).expect("BLOCKMAX length"),
            },
        )
        .expect("TERMDICT reopens");
        assert_eq!(dictionary.term_count() as usize, accumulator.terms().len());
        for term_id in 0..u32::try_from(accumulator.terms().len()).expect("term count fits u32") {
            let (field_ord, term) = accumulator.terms().field_and_term(term_id);
            let metadata = dictionary
                .lookup(field_ord, term)
                .expect("term lookup is valid")
                .expect("every interned term is emitted")
                .metadata;
            let start = usize::try_from(metadata.postings.offset).expect("posting offset");
            let end = start + usize::try_from(metadata.postings.len).expect("posting length");
            let posting_list = PostingList::parse(&postings_bytes[start..end], metadata.doc_freq)
                .expect("posting list reopens");
            assert_eq!(
                posting_list.decode_all().expect("postings decode").len(),
                usize::try_from(metadata.doc_freq).expect("doc freq fits usize"),
                "doc_freq drift for field {field_ord} term {:?}",
                String::from_utf8_lossy(term)
            );
        }
    }

    #[test]
    fn e18_cancelled_commit_seals_no_segment_and_leaves_no_temp_files() {
        // Leak oracle: a batch is ingested (accumulated in memory), then the
        // seal/commit is cancelled mid-flight. commit() must return Cancelled and
        // publish nothing — no `seg-*.fslx` and no staged temp file in the index
        // directory; the accumulator arenas drop when the index drops. (The
        // manifest-slot variant is
        // keeper::tests::invalid_or_cancelled_proposal_creates_no_manifest_slot.)
        use crate::index::{QuillIndex, QuillIndexError};
        use frankensearch_core::IndexableDocument;

        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let directory = tempfile::tempdir().expect("temp index directory");
            let index =
                QuillIndex::create(&cx, directory.path(), crate::config::QuillConfig::default())
                    .await
                    .expect("create shipping-schema index");
            let documents = [
                IndexableDocument::new("cancel-a", "alpha beta gamma alpha"),
                IndexableDocument::new("cancel-b", "delta epsilon delta"),
            ];
            index
                .index_documents(&cx, &documents)
                .await
                .expect("uncancelled ingest accumulates the batch");

            cx.set_cancel_requested(true);
            let cancelled = matches!(
                index.commit(&cx).await,
                Err(QuillIndexError::Cancelled { .. })
            );
            assert!(cancelled, "cancelled commit must return Cancelled");

            let mut artifacts = Vec::new();
            for entry in std::fs::read_dir(directory.path()).expect("read index directory") {
                let entry = entry.expect("directory entry");
                let name = entry.file_name().to_string_lossy().into_owned();
                if name.starts_with("seg-") || name.contains(".tmp") {
                    artifacts.push(name);
                }
            }
            assert!(
                artifacts.is_empty(),
                "cancelled commit sealed or staged segment artifacts: {artifacts:?}"
            );
        });
    }

    #[test]
    fn scalar_and_automatic_flush_are_byte_identical_at_parallel_row_boundary() {
        assert_eq!(FlushMode::default(), FlushMode::Automatic);
        let automatic_pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .expect("four-thread automatic flush pool");

        for row_count in [
            PARALLEL_RADIX_ROWS_PER_CHUNK - 1,
            PARALLEL_RADIX_ROWS_PER_CHUNK,
            PARALLEL_RADIX_ROWS_PER_CHUNK + 1,
        ] {
            let text = "boundary ".repeat(row_count);
            let mut accumulator =
                ColumnarAccumulator::new(MIXED_POSITION_SCHEMA).expect("valid schema");
            accumulator
                .add_document(0, &[IndexedFieldValue::new(1, &text)])
                .expect("boundary document accumulates");
            assert_eq!(accumulator.token_count(), row_count);

            let identities = [FlushDocumentInput::from_canonical_content(
                0,
                "boundary-doc",
                text.as_bytes(),
            )];
            let input = FlushSegmentInput {
                segment_id: u64::try_from(row_count).expect("row count fits u64"),
                lease_docid_base: 0,
                created_unix_s: 0,
                engine_version: 0,
                documents: &identities,
            };
            let automatic = automatic_pool
                .install(|| flush_accumulator(&accumulator, input))
                .expect("automatic flush");
            let scalar = flush_accumulator_with_mode(&accumulator, input, FlushMode::Scalar)
                .expect("scalar flush");

            assert_eq!(
                scalar.as_bytes(),
                automatic.as_bytes(),
                "canonical bytes drift at {row_count} token rows"
            );
        }
    }

    #[test]
    fn mixed_width_seal_matches_scalar_and_unpartitioned_position_bytes() {
        // One positional term spans short and wide chunks. The second field
        // has the same term with no positions, so the last two chunks can
        // omit positions entirely. Scalar sealing sees one wide chunk.
        let text = "hot ".repeat(65_537);
        let mut accumulator =
            ColumnarAccumulator::new(MIXED_POSITION_SCHEMA).expect("valid mixed schema");
        accumulator
            .add_document(
                7,
                &[
                    IndexedFieldValue::new(1, &text),
                    IndexedFieldValue::new(2, &text),
                ],
            )
            .expect("mixed document");
        let documents = [FlushDocumentInput::from_canonical_content(
            7,
            "d",
            text.as_bytes(),
        )];
        let input = FlushSegmentInput {
            segment_id: 1,
            lease_docid_base: 0,
            created_unix_s: 0,
            engine_version: 0,
            documents: &documents,
        };
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .expect("four-thread seal pool");
        let automatic = pool
            .install(|| flush_accumulator(&accumulator, input))
            .expect("automatic seal");
        let scalar = flush_accumulator_with_mode(&accumulator, input, FlushMode::Scalar)
            .expect("scalar seal");
        assert_eq!(automatic.as_bytes(), scalar.as_bytes());
        let reader = SegmentReader::from_bytes(automatic.as_bytes(), MIXED_POSITION_SCHEMA)
            .expect("reopen mixed seal");
        reader.verify().expect("all section witnesses verify");
        let original = accumulator.fields()[1]
            .positions()
            .expect("source positions");
        assert_eq!(original.last(), Some(&65_536));
        let expected = EncodedPositionList::encode(&[Posting::new(7, 65_537)], original)
            .expect("encode directly from the original u32 column");
        assert_eq!(
            reader
                .section(SectionKind::POSITIONS)
                .expect("checksum")
                .expect("positions section"),
            expected.as_bytes()
        );
    }

    #[test]
    fn wide_term_flush_preserves_bytes_and_accumulator_after_failed_seal() {
        use std::fmt::Write as _;

        // One high-digit bucket owns almost every row, although the vocabulary
        // crosses the 16-bit boundary. The frequent term also crosses chunks.
        let mut text = String::from("hot ");
        for term in 0..RADIX_DIGIT_BUCKETS {
            write!(&mut text, "t{term} hot hot hot ").expect("write to String");
        }
        let mut accumulator =
            ColumnarAccumulator::new(MIXED_POSITION_SCHEMA).expect("valid mixed schema");
        accumulator
            .add_document_with_stored(
                2,
                &[
                    IndexedFieldValue::new(0, "wide-first"),
                    IndexedFieldValue::new(1, &text),
                    IndexedFieldValue::new(2, "hot hot"),
                ],
                &[StoredFieldValue::new(3, b"stored-first")],
            )
            .expect("wide-vocabulary document accumulates");
        accumulator
            .add_document_with_stored(
                5,
                &[
                    IndexedFieldValue::new(0, "wide-second"),
                    IndexedFieldValue::new(1, "hot t65535 hot"),
                    IndexedFieldValue::new(2, "hot"),
                ],
                &[StoredFieldValue::new(3, b"stored-second")],
            )
            .expect("second sparse document accumulates");
        assert!(accumulator.terms().len() > RADIX_DIGIT_BUCKETS);
        let token_count = accumulator.token_count();
        let reserved_bytes = accumulator.bytes_reserved();
        let identities = [
            FlushDocumentInput::from_canonical_content(2, "wide-first", text.as_bytes()),
            FlushDocumentInput::from_canonical_content(5, "wide-second", b"hot t65535 hot"),
        ];
        let input = FlushSegmentInput {
            segment_id: 0x0006_5537,
            lease_docid_base: 65_536,
            created_unix_s: 1_700_000_000,
            engine_version: 0x0001_0002,
            documents: &identities,
        };
        let scalar = flush_accumulator_with_mode(&accumulator, input, FlushMode::Scalar)
            .expect("scalar wide-vocabulary flush");

        // Duplicate external IDs fail after the token partition and streams
        // have been built. The original accumulator must remain retryable.
        let duplicates = [
            FlushDocumentInput::new(2, "duplicate", 1),
            FlushDocumentInput::new(5, "duplicate", 2),
        ];
        assert!(matches!(
            flush_accumulator_with_mode(
                &accumulator,
                FlushSegmentInput {
                    documents: &duplicates,
                    ..input
                },
                FlushMode::Scalar,
            ),
            Err(FlushError::IdHash(
                IdHashCodecError::DuplicateDocumentId { .. }
            ))
        ));
        let retried = flush_accumulator_with_mode(&accumulator, input, FlushMode::Scalar)
            .expect("retry after a failed wide-vocabulary seal");
        assert_eq!(retried.as_bytes(), scalar.as_bytes());

        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .expect("four-thread flush pool");
        let automatic = pool
            .install(|| flush_accumulator(&accumulator, input))
            .expect("automatic wide-vocabulary flush");
        assert_eq!(automatic.as_bytes(), scalar.as_bytes());
        assert_eq!(accumulator.document_ords(), &[2, 5]);
        assert_eq!(accumulator.token_count(), token_count);
        assert_eq!(accumulator.bytes_reserved(), reserved_bytes);
        let reader = SegmentReader::from_bytes(automatic.as_bytes(), MIXED_POSITION_SCHEMA)
            .expect("wide-vocabulary segment reopens");
        reader.verify().expect("all section witnesses verify");
        assert_eq!(reader.header().doc_count, 2);
        assert_eq!(reader.header().docid_lo, 65_538);
        assert_eq!(reader.header().docid_hi, 65_542);
    }

    struct ReconstructedPartition {
        rows: Vec<FlushTokenRow>,
        ranges: Vec<Range<usize>>,
    }

    /// Partition `rows` through the seal's span partitioner, presented as
    /// consecutive column spans of `span_lens` rows (the rest in a final
    /// span), and flatten the chunks back into one term-ordered row list.
    fn partition_rows_in_spans(
        rows: &[FlushTokenRow],
        span_lens: &[usize],
        term_count: usize,
        chunk_count: usize,
    ) -> Result<ReconstructedPartition, FlushError> {
        let term_ids = rows.iter().map(|row| row.term_id).collect::<Vec<_>>();
        let doc_ords = rows.iter().map(|row| row.doc_ord).collect::<Vec<_>>();
        let positions = rows.iter().map(|row| row.position).collect::<Vec<_>>();
        let whole = FlushTokenSpan {
            term_ids: &term_ids,
            doc_ords: &doc_ords,
            positions: Some(&positions),
        };
        let mut spans = Vec::new();
        let mut start = 0_usize;
        for &len in span_lens {
            let end = start.saturating_add(len).min(rows.len());
            spans.push(whole.slice(start..end).expect("test span within rows"));
            start = end;
        }
        spans.push(whole.slice(start..rows.len()).expect("final test span"));
        let partition = stable_radix_partition_spans(&spans, rows.len(), term_count, chunk_count)?;
        let mut flattened = Vec::new();
        let mut ranges = Vec::new();
        let mut slices = Vec::new();
        for term_id in 0..term_count {
            let term_id = u32::try_from(term_id).expect("test term id fits u32");
            partition.term_slices(term_id, &mut slices)?;
            let start = flattened.len();
            for slice in &slices {
                flattened.extend(slice.iter().map(|row| FlushTokenRow {
                    term_id,
                    doc_ord: row.doc_ord,
                    position: row.position,
                }));
            }
            ranges.push(start..flattened.len());
        }
        Ok(ReconstructedPartition {
            rows: flattened,
            ranges,
        })
    }

    fn partition_rows_with_chunks(
        rows: &[FlushTokenRow],
        term_count: usize,
        chunk_count: usize,
    ) -> Result<ReconstructedPartition, FlushError> {
        partition_rows_in_spans(rows, &[], term_count, chunk_count)
    }

    fn partition_rows(
        rows: &[FlushTokenRow],
        term_count: usize,
    ) -> Result<ReconstructedPartition, FlushError> {
        let chunk_count = rayon::current_num_threads()
            .min(rows.len().div_ceil(PARALLEL_RADIX_ROWS_PER_CHUNK))
            .max(1);
        partition_rows_with_chunks(rows, term_count, chunk_count)
    }

    #[test]
    fn chunked_span_partition_matches_a_stable_sort_across_span_and_chunk_cuts() {
        assert_eq!(std::mem::size_of::<TermOccurrence>(), 8);
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            seed >> 33
        };
        for term_count in [1_usize, 17, 65_536, 65_537, 200_003] {
            let source = (0_u32..9_001)
                .map(|ordinal| FlushTokenRow {
                    term_id: u32::try_from(
                        next() % u64::try_from(term_count).expect("term count fits u64"),
                    )
                    .expect("bounded seeded term id"),
                    doc_ord: ordinal / 7,
                    position: ordinal,
                })
                .collect::<Vec<_>>();
            let mut expected = source.clone();
            expected.sort_by_key(|row| row.term_id);
            // Span cuts that fall inside chunks, on chunk edges and as empty spans.
            for span_lens in [
                &[][..],
                &[1, 0, 2_250, 2_251, 4_000][..],
                &[4_500, 4_501][..],
            ] {
                for chunk_count in 1..=5 {
                    let partition =
                        partition_rows_in_spans(&source, span_lens, term_count, chunk_count)
                            .expect("span partition");
                    assert_eq!(
                        partition.rows, expected,
                        "terms {term_count}, spans {span_lens:?}, chunks {chunk_count}"
                    );
                    let mut cursor = 0_usize;
                    for (term_id, range) in partition.ranges.iter().enumerate() {
                        assert_eq!(range.start, cursor);
                        assert!(
                            partition.rows[range.clone()]
                                .iter()
                                .all(|row| row.term_id as usize == term_id)
                        );
                        cursor = range.end;
                    }
                    assert_eq!(cursor, source.len());
                }
            }
        }

        // A span without positions reads every row's position as zero, as the
        // row-collecting seal did for position-less fields.
        let term_ids = [3_u32, 1, 3, 0];
        let doc_ords = [0_u32, 0, 1, 2];
        let spans = [FlushTokenSpan {
            term_ids: &term_ids,
            doc_ords: &doc_ords,
            positions: None,
        }];
        let partition = stable_radix_partition_spans(&spans, 4, 4, 2).expect("position-less");
        let mut slices = Vec::new();
        partition
            .term_slices(3, &mut slices)
            .expect("term 3 slices");
        assert_eq!(
            slices
                .iter()
                .flat_map(OccurrenceSlice::iter)
                .collect::<Vec<_>>(),
            [
                TermOccurrence {
                    doc_ord: 0,
                    position: 0,
                },
                TermOccurrence {
                    doc_ord: 1,
                    position: 0,
                },
            ]
        );

        // An out-of-range term id is still refused before anything is sorted.
        let bad = [FlushTokenRow {
            term_id: 9,
            doc_ord: 0,
            position: 0,
        }];
        assert!(matches!(
            partition_rows_in_spans(&bad, &[], 9, 1),
            Err(FlushError::TermIdOutOfRange { term_id: 9, .. })
        ));
    }

    #[test]
    fn one_term_streams_across_zero_short_and_wide_chunks_without_losing_positions() {
        // Same term and document, with a repeated position and a crossing of
        // the 16-bit boundary at a chunk cut. Term IDs on either side are empty.
        let term_ids = [1; 6];
        let doc_ords = [DOC_ORDS_PER_LEASE - 1; 6];
        let positions = [0, 0, 1, 65_535, 65_536, u32::MAX];
        let span = FlushTokenSpan {
            term_ids: &term_ids,
            doc_ords: &doc_ords,
            positions: Some(&positions),
        };
        let partition = stable_radix_partition_spans(&[span], 6, 3, 3).expect("three chunks");
        let [first, second, third] = partition.chunks.as_slice() else {
            panic!("expected three chunks");
        };
        assert!(
            matches!(&first.rows, Occurrences::ZeroPositions(v) if std::mem::size_of_val(v.as_slice()) == 4)
        );
        assert!(
            matches!(&second.rows, Occurrences::Short(v) if std::mem::size_of_val(v.as_slice()) == 8)
        );
        assert!(
            matches!(&third.rows, Occurrences::Wide(v) if std::mem::size_of_val(v.as_slice()) == 16)
        );
        for chunk in &partition.chunks {
            assert_eq!(chunk.ends, [0, 2, 2]);
        }
        let mut slices = Vec::new();
        partition.term_slices(1, &mut slices).expect("term slices");
        let last_lease = (1_u64 << 32) - u64::from(DOC_ORDS_PER_LEASE);
        let (postings, actual) = build_term_rows(1, &slices, last_lease, true)
            .expect("full-width positions from mixed chunks");
        assert_eq!(postings, [Posting::new(u32::MAX, 6)]);
        assert_eq!(actual.as_deref(), Some(positions.as_slice()));
        partition.term_slices(2, &mut slices).expect("empty term");
        assert!(slices.is_empty());
    }

    #[test]
    fn wide_term_partition_preserves_skewed_rows_across_span_and_chunk_cuts() {
        let term_count = RADIX_DIGIT_BUCKETS + 1;
        let row_count = 4 * RADIX_DIGIT_BUCKETS + 1;
        let source = (0..u32::try_from(row_count).expect("row count fits u32"))
            .map(|ordinal| FlushTokenRow {
                term_id: if ordinal.is_multiple_of(4) {
                    ordinal / 4
                } else {
                    0
                },
                doc_ord: ordinal / 8,
                position: ordinal % 8,
            })
            .collect::<Vec<_>>();
        assert_eq!(
            source.iter().filter(|row| row.term_id >= 65_536).count(),
            1,
            "the former high-digit scratch would hold all but one token row"
        );
        let mut expected = source.clone();
        expected.sort_by_key(|row| row.term_id);
        let span_lens = [0, 3, RADIX_DIGIT_BUCKETS, 1, RADIX_DIGIT_BUCKETS - 2];
        for chunk_count in [1, 2, 4] {
            let partition = partition_rows_in_spans(&source, &span_lens, term_count, chunk_count)
                .expect("skewed wide-vocabulary partition");
            assert_eq!(partition.rows, expected, "chunks {chunk_count}");
            let mut cursor = 0;
            for (term_id, range) in partition.ranges.iter().enumerate() {
                assert_eq!(range.start, cursor);
                assert!(
                    partition.rows[range.clone()]
                        .iter()
                        .all(|row| row.term_id as usize == term_id)
                );
                cursor = range.end;
            }
            assert_eq!(cursor, source.len());
        }
    }

    #[test]
    fn wide_term_partition_handles_empty_ranges_and_rejects_row_count_drift() {
        let term_count = RADIX_DIGIT_BUCKETS + 1;
        let empty = stable_radix_partition_rows(std::iter::empty(), 0, term_count)
            .expect("empty wide-vocabulary partition");
        assert!(matches!(&empty.rows, Occurrences::ZeroPositions(v) if v.is_empty()));
        assert_eq!(empty.ends.len(), term_count);
        assert!(empty.ends.iter().all(|&end| end == 0));

        let rows = [
            FlushTokenRow {
                term_id: 65_536,
                doc_ord: 0,
                position: 3,
            },
            FlushTokenRow {
                term_id: 65_536,
                doc_ord: 0,
                position: 5,
            },
        ];
        let partition = stable_radix_partition_rows(rows.into_iter(), rows.len(), term_count)
            .expect("one populated high term");
        assert_eq!(
            partition
                .rows
                .get(0..2)
                .expect("term rows")
                .iter()
                .collect::<Vec<_>>(),
            rows.map(TermOccurrence::from)
        );
        assert!(
            partition.ends[..RADIX_DIGIT_BUCKETS]
                .iter()
                .all(|&end| end == 0)
        );
        assert_eq!(partition.ends[RADIX_DIGIT_BUCKETS], 2);
        for incorrect_count in [0, 1, 3] {
            assert!(matches!(
                stable_radix_partition_rows(rows.into_iter(), incorrect_count, term_count),
                Err(FlushError::ArithmeticOverflow {
                    field: "radix prefix coverage"
                })
            ));
        }
        assert!(matches!(
            stable_radix_partition_rows(rows.into_iter(), rows.len(), RADIX_DIGIT_BUCKETS),
            Err(FlushError::TermIdOutOfRange {
                term_id: 65_536,
                ..
            })
        ));
    }

    #[test]
    fn radix_partition_preserves_equal_term_source_order_in_both_widths() {
        let one_pass = partition_rows(
            &[
                FlushTokenRow {
                    term_id: 2,
                    doc_ord: 1,
                    position: 7,
                },
                FlushTokenRow {
                    term_id: 0,
                    doc_ord: 2,
                    position: 8,
                },
                FlushTokenRow {
                    term_id: 2,
                    doc_ord: 3,
                    position: 9,
                },
            ],
            3,
        )
        .expect("one-pass radix partition");
        assert_eq!(
            one_pass.rows,
            [
                FlushTokenRow {
                    term_id: 0,
                    doc_ord: 2,
                    position: 8,
                },
                FlushTokenRow {
                    term_id: 2,
                    doc_ord: 1,
                    position: 7,
                },
                FlushTokenRow {
                    term_id: 2,
                    doc_ord: 3,
                    position: 9,
                },
            ]
        );

        let wide_terms = partition_rows(
            &[
                FlushTokenRow {
                    term_id: 65_536,
                    doc_ord: 4,
                    position: 1,
                },
                FlushTokenRow {
                    term_id: 1,
                    doc_ord: 5,
                    position: 2,
                },
                FlushTokenRow {
                    term_id: 65_536,
                    doc_ord: 6,
                    position: 3,
                },
                FlushTokenRow {
                    term_id: 65_535,
                    doc_ord: 7,
                    position: 4,
                },
            ],
            65_537,
        )
        .expect("wide-vocabulary partition");
        assert_eq!(
            wide_terms
                .rows
                .iter()
                .map(|row| (row.term_id, row.doc_ord))
                .collect::<Vec<_>>(),
            [(1, 5), (65_535, 7), (65_536, 4), (65_536, 6)]
        );

        let source = (0_u32..10_000)
            .map(|ordinal| FlushTokenRow {
                term_id: ordinal % 17,
                doc_ord: ordinal,
                position: ordinal,
            })
            .collect::<Vec<_>>();
        let serial =
            partition_rows_with_chunks(&source, 17, 1).expect("serial reference partition");
        let parallel =
            partition_rows_with_chunks(&source, 17, 4).expect("four-chunk parallel partition");
        assert_eq!(parallel.rows, serial.rows);
        assert_eq!(parallel.ranges, serial.ranges);

        let mut seed = 0x7f4a_7c15_d2b7_4407_u64;
        let mut high_cardinality_source = Vec::new();
        for ordinal in 0_u32..12_000 {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let term_id = if ordinal == 0 {
                65_536
            } else {
                u32::try_from(seed % 65_537).expect("bounded seeded term id")
            };
            high_cardinality_source.push(FlushTokenRow {
                term_id,
                doc_ord: ordinal,
                position: ordinal,
            });
        }
        let high_cardinality_serial =
            partition_rows_with_chunks(&high_cardinality_source, 65_537, 1)
                .expect("wide-vocabulary serial reference partition");
        let high_cardinality_parallel =
            partition_rows_with_chunks(&high_cardinality_source, 65_537, 4)
                .expect("wide-vocabulary four-chunk parallel partition");
        assert_eq!(high_cardinality_parallel.rows, high_cardinality_serial.rows);
        assert_eq!(
            high_cardinality_parallel.ranges,
            high_cardinality_serial.ranges
        );
    }

    #[test]
    fn flush_rejects_sidecar_drift_duplicates_and_docid_overflow() {
        let empty = ColumnarAccumulator::new(MIXED_POSITION_SCHEMA).expect("valid schema");
        assert!(matches!(
            flush_accumulator(
                &empty,
                FlushSegmentInput {
                    segment_id: 1,
                    lease_docid_base: 0,
                    created_unix_s: 0,
                    engine_version: 0,
                    documents: &[],
                }
            ),
            Err(FlushError::EmptyAccumulator)
        ));

        let mut accumulator =
            ColumnarAccumulator::new(MIXED_POSITION_SCHEMA).expect("valid schema");
        accumulator
            .add_document(7, &[IndexedFieldValue::new(1, "same")])
            .expect("first document");
        accumulator
            .add_document(9, &[IndexedFieldValue::new(1, "same")])
            .expect("second document");
        let one_identity = [FlushDocumentInput::new(7, "only-one", 1)];
        assert!(matches!(
            flush_accumulator(
                &accumulator,
                FlushSegmentInput {
                    segment_id: 2,
                    lease_docid_base: 0,
                    created_unix_s: 0,
                    engine_version: 0,
                    documents: &one_identity,
                }
            ),
            Err(FlushError::DocumentCountMismatch {
                expected: 2,
                actual: 1
            })
        ));
        let drifted = [
            FlushDocumentInput::new(7, "first", 1),
            FlushDocumentInput::new(8, "second", 2),
        ];
        assert!(matches!(
            flush_accumulator(
                &accumulator,
                FlushSegmentInput {
                    segment_id: 3,
                    lease_docid_base: 0,
                    created_unix_s: 0,
                    engine_version: 0,
                    documents: &drifted,
                }
            ),
            Err(FlushError::DocumentOrdinalMismatch {
                index: 1,
                expected: 9,
                actual: 8
            })
        ));
        let duplicates = [
            FlushDocumentInput::new(7, "duplicate", 1),
            FlushDocumentInput::new(9, "duplicate", 2),
        ];
        assert!(matches!(
            flush_accumulator(
                &accumulator,
                FlushSegmentInput {
                    segment_id: 4,
                    lease_docid_base: 0,
                    created_unix_s: 0,
                    engine_version: 0,
                    documents: &duplicates,
                }
            ),
            Err(FlushError::IdHash(
                IdHashCodecError::DuplicateDocumentId { .. }
            ))
        ));
        let valid = [
            FlushDocumentInput::new(7, "first", 1),
            FlushDocumentInput::new(9, "second", 2),
        ];
        assert!(matches!(
            flush_accumulator(
                &accumulator,
                FlushSegmentInput {
                    segment_id: 5,
                    lease_docid_base: 1,
                    created_unix_s: 0,
                    engine_version: 0,
                    documents: &valid,
                }
            ),
            Err(FlushError::MisalignedLeaseBase {
                lease_docid_base: 1
            })
        ));
        assert!(matches!(
            flush_accumulator(
                &accumulator,
                FlushSegmentInput {
                    segment_id: 6,
                    lease_docid_base: 1_u64 << 32,
                    created_unix_s: 0,
                    engine_version: 0,
                    documents: &valid,
                }
            ),
            Err(FlushError::DocumentIdOverflow { doc_ord: 7, .. })
        ));

        let mut boundary =
            ColumnarAccumulator::new(MIXED_POSITION_SCHEMA).expect("valid boundary schema");
        boundary
            .add_document(
                DOC_ORDS_PER_LEASE - 1,
                &[IndexedFieldValue::new(1, "last global document")],
            )
            .expect("last lease ordinal accumulates");
        let boundary_identity = [FlushDocumentInput::new(
            DOC_ORDS_PER_LEASE - 1,
            "last-global-document",
            4,
        )];
        let boundary_segment = flush_accumulator(
            &boundary,
            FlushSegmentInput {
                segment_id: 7,
                lease_docid_base: (1_u64 << 32) - u64::from(DOC_ORDS_PER_LEASE),
                created_unix_s: 0,
                engine_version: 0,
                documents: &boundary_identity,
            },
        )
        .expect("u32::MAX remains a valid posting docid");
        assert_eq!(boundary_segment.header().docid_lo, u64::from(u32::MAX));
        assert_eq!(boundary_segment.header().docid_hi, 1_u64 << 32);

        let mut numeric =
            ColumnarAccumulator::new(INDEXED_NUMERIC_SCHEMA).expect("valid numeric schema");
        numeric
            .add_document_with_stored(0, &[], &[StoredFieldValue::new(0, &42_u64.to_le_bytes())])
            .expect("numeric stored bytes accumulate");
        let numeric_identity = [FlushDocumentInput::new(0, "numeric", 3)];
        let numeric_segment = flush_accumulator(
            &numeric,
            FlushSegmentInput {
                segment_id: 8,
                lease_docid_base: 0,
                created_unix_s: 0,
                engine_version: 0,
                documents: &numeric_identity,
            },
        )
        .expect("indexed numeric field seals");
        let numeric_reader = crate::segment::SegmentReader::from_owned(
            numeric_segment.into_bytes(),
            INDEXED_NUMERIC_SCHEMA,
        )
        .expect("numeric segment reopens");
        let numeric_bytes = numeric_reader
            .section(SectionKind::NUMERIC)
            .expect("NUMERIC checksum verifies")
            .expect("indexed numeric schema requires NUMERIC");
        let numeric_section =
            crate::quiver::NumericSection::parse(numeric_bytes, INDEXED_NUMERIC_SCHEMA, 0, 1)
                .expect("NUMERIC payload validates");
        assert_eq!(
            numeric_section
                .field(0)
                .expect("sequence field")
                .entries()
                .collect::<Vec<_>>(),
            vec![crate::quiver::NumericEntry::u64(42, 0)]
        );
    }

    #[test]
    fn fast_only_unstored_numeric_seals_sparse_column() {
        let mut accumulator = ColumnarAccumulator::new(FAST_ONLY_NUMERIC_SCHEMA)
            .expect("valid fast-only numeric schema");
        accumulator
            .add_document_with_numeric(0, &[], &[IndexedNumericValue::u64(0, u64::MAX)])
            .expect("fast-only value accumulates");
        accumulator
            .add_document_with_numeric(17, &[], &[])
            .expect("missing fast-only value accumulates");
        assert!(accumulator.stored_fields().is_empty());

        let documents = [
            FlushDocumentInput::new(0, "present", 1),
            FlushDocumentInput::new(17, "missing", 2),
        ];
        let encoded = flush_accumulator(
            &accumulator,
            FlushSegmentInput {
                segment_id: 9,
                lease_docid_base: 0,
                created_unix_s: 0,
                engine_version: 0,
                documents: &documents,
            },
        )
        .expect("fast-only unstored field seals");
        let reader = SegmentReader::from_owned(encoded.into_bytes(), FAST_ONLY_NUMERIC_SCHEMA)
            .expect("fast-only segment reopens");
        assert!(
            reader
                .section(SectionKind::STOREDMETA)
                .expect("section lookup")
                .is_none()
        );
        let numeric = reader
            .section(SectionKind::NUMERIC)
            .expect("NUMERIC checksum")
            .expect("fast-only schema requires NUMERIC");
        let section =
            crate::quiver::NumericSection::parse(numeric, FAST_ONLY_NUMERIC_SCHEMA, 0, 18)
                .expect("fast-only NUMERIC validates");
        assert_eq!(
            section
                .field(0)
                .expect("fast-only column")
                .entries()
                .collect::<Vec<_>>(),
            vec![crate::quiver::NumericEntry::u64(u64::MAX, 0)]
        );
    }

    // ------------------------------------------------------------------
    // Q1 docid allocator + shard router (bd-quill-e1-scribe-bejd.6)
    // ------------------------------------------------------------------

    /// Tiny deterministic xorshift64* PRNG for property-style tests (no dev
    /// dependency; the seed pins the schedule).
    struct XorShift(u64);

    impl XorShift {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }

        fn below(&mut self, bound: u64) -> u64 {
            self.next() % bound
        }
    }

    #[test]
    fn allocator_grants_aligned_disjoint_leases_and_tracks_watermark() {
        let mut allocator = DocIdAllocator::open(0, 2).expect("two-shard session opens");
        assert_eq!(allocator.watermark(), 0);
        let first = allocator
            .alloc_batch(0, 10)
            .expect("shard 0 batch allocates");
        let second = allocator
            .alloc_batch(1, 20)
            .expect("shard 1 batch allocates");
        assert_eq!(first.spans().len(), 1);
        assert_eq!(second.spans().len(), 1);
        let (a, b) = (first.spans()[0], second.spans()[0]);
        assert_eq!(a.lease_base, 0);
        assert_eq!(b.lease_base, DOCID_LEASE_BLOCK);
        assert_eq!(a.ord_start, 0);
        assert_eq!(b.ord_start, 0);
        // Shard 1's grant made shard 0 claim the rest of block 0, so the
        // concurrently live leases are disjoint. Shard 1 holds the frontier
        // lease, which reserves only what it issued.
        assert!(a.global_end() <= b.lease_base);
        assert_eq!(allocator.watermark(), DOCID_LEASE_BLOCK + 20);
        assert_eq!(
            allocator.lease_grants(),
            &[
                LeaseGrant {
                    shard: 0,
                    lease_base: 0,
                    first_ord: 0,
                    grant_seq: 0,
                },
                LeaseGrant {
                    shard: 1,
                    lease_base: DOCID_LEASE_BLOCK,
                    first_ord: 0,
                    grant_seq: 1,
                },
            ]
        );
    }

    #[test]
    fn single_shard_session_opens_at_unaligned_watermark_without_burning() {
        // 70_000 sits inside block 1. The lease starts there, inside the
        // block, and reserves only what it issues.
        let mut allocator = DocIdAllocator::open(70_000, 1).expect("unaligned watermark opens");
        assert_eq!(allocator.watermark(), 70_000);
        assert_eq!(
            allocator.contiguous_capacity(0),
            2 * DOC_ORDS_PER_LEASE - 70_000
        );
        let batch = allocator.alloc_batch(0, 3).expect("batch allocates");
        let span = batch.spans()[0];
        assert_eq!(span.lease_base, DOCID_LEASE_BLOCK);
        assert_eq!(span.global_first(), 70_000);
        assert_eq!(allocator.watermark(), 70_003);
        let report = allocator.end_session();
        assert_eq!(report.total_burned, 0);
        assert_eq!(report.total_used, 3);
        assert_eq!(report.total_leased, 3);
        assert_eq!(report.final_watermark, 70_003);
        assert_eq!(
            report.records,
            [LeaseBurnRecord {
                shard: 0,
                lease_base: DOCID_LEASE_BLOCK,
                used: 3,
                burned: 0,
            }]
        );
    }

    #[test]
    fn frontier_lease_claims_its_block_before_another_shard_grants() {
        let mut allocator = DocIdAllocator::open(70_000, 2).expect("unaligned watermark opens");
        let first = allocator.alloc_batch(0, 3).expect("shard 0 allocates");
        assert_eq!(first.spans()[0].global_first(), 70_000);
        // Shard 0 holds the frontier lease: it reserved only what it issued.
        assert_eq!(allocator.watermark(), 70_003);
        assert_eq!(allocator.contiguous_capacity(1), DOC_ORDS_PER_LEASE);
        let second = allocator.alloc_batch(1, 3).expect("shard 1 allocates");
        // Shard 1's grant made shard 0 claim the rest of block 1.
        assert_eq!(second.spans()[0].global_first(), 2 * DOCID_LEASE_BLOCK);
        assert_eq!(allocator.watermark(), 2 * DOCID_LEASE_BLOCK + 3);
        // Shard 0 keeps issuing inside its claimed block without moving the
        // watermark past shard 1's frontier lease.
        let third = allocator.alloc_batch(0, 4).expect("shard 0 continues");
        assert_eq!(third.spans()[0].global_first(), 70_003);
        assert_eq!(allocator.watermark(), 2 * DOCID_LEASE_BLOCK + 3);
        assert_eq!(
            allocator.lease_grants()[0],
            LeaseGrant {
                shard: 0,
                lease_base: DOCID_LEASE_BLOCK,
                first_ord: 70_000 - DOC_ORDS_PER_LEASE,
                grant_seq: 0,
            }
        );
        let report = allocator.end_session();
        // Only the non-frontier lease burns its claimed tail.
        assert_eq!(report.records[0].used, 7);
        assert_eq!(
            u64::from(report.records[0].burned),
            2 * DOCID_LEASE_BLOCK - 70_007
        );
        assert_eq!((report.records[1].used, report.records[1].burned), (3, 0));
        assert_eq!(report.total_used + report.total_burned, report.total_leased);
        assert_eq!(report.final_watermark, 2 * DOCID_LEASE_BLOCK + 3);
    }

    #[test]
    fn short_multi_shard_session_through_one_shard_burns_nothing() {
        // #41: an incremental indexer publishing a few documents per session
        // used to move the watermark past a whole lease every time.
        let mut watermark = 0;
        for session in 1..=4_u64 {
            let mut allocator = DocIdAllocator::open(watermark, 8).expect("session opens");
            allocator.alloc_batch(0, 3).expect("one small batch");
            let report = allocator.end_session();
            assert_eq!(report.total_burned, 0);
            assert_eq!(report.final_watermark, 3 * session);
            watermark = report.final_watermark;
        }
    }

    #[test]
    fn consecutive_single_shard_sessions_issue_contiguous_docids() {
        // bd-k07zw: every short writer session (watch publication, delete,
        // append) used to start a fresh 65,536-docid block, and merges
        // materialized each burned tail as dense DOCLEN/IDMAP holes.
        let mut watermark = 2_017;
        for _ in 0..5 {
            let mut allocator = DocIdAllocator::open(watermark, 1).expect("session opens");
            let docid = allocator.alloc_one(0).expect("one upsert");
            assert_eq!(
                docid, watermark,
                "the session must continue at the frontier"
            );
            let report = allocator.end_session();
            assert_eq!(report.total_burned, 0);
            assert_eq!(report.final_watermark, watermark + 1);
            watermark = report.final_watermark;
        }
        assert_eq!(watermark, 2_022);
    }

    #[test]
    fn allocator_reuses_live_lease_across_watch_mode_batches() {
        let mut allocator = DocIdAllocator::open(0, 1).expect("session opens");
        let first = allocator.alloc_batch(0, 7).expect("first batch");
        let second = allocator.alloc_batch(0, 9).expect("second batch");
        assert_eq!(first.spans()[0].lease_base, second.spans()[0].lease_base);
        assert_eq!(second.spans()[0].ord_start, 7);
        assert_eq!(allocator.lease_grants().len(), 1);
        assert_eq!(allocator.watermark(), 16);
    }

    #[test]
    fn r1_batch_crossing_lease_boundary_cuts_into_fresh_lease() {
        let mut allocator = DocIdAllocator::open(0, 1).expect("session opens");
        let fill = DOC_ORDS_PER_LEASE - 6;
        let head = allocator.alloc_batch(0, fill).expect("head fills lease");
        assert_eq!(head.spans()[0].len, fill);
        let crossing = allocator
            .alloc_batch(0, 10)
            .expect("crossing batch allocates");
        assert!(crossing.crossed_lease());
        assert_eq!(crossing.len(), 10);
        let spans = crossing.spans();
        assert_eq!(spans.len(), 2);
        // Span 1 finishes the current lease; span 2 opens a fresh lease at
        // ordinal zero, so the driver can seal between them (R1).
        assert_eq!(spans[0].lease_base, 0);
        assert_eq!((spans[0].ord_start, spans[0].len), (fill, 6));
        assert_eq!(spans[0].global_end(), DOCID_LEASE_BLOCK);
        assert_eq!(spans[1].lease_base, DOCID_LEASE_BLOCK);
        assert_eq!((spans[1].ord_start, spans[1].len), (0, 4));
        // No span ever straddles a block boundary.
        for span in spans {
            assert_eq!(
                span.lease_base / DOCID_LEASE_BLOCK,
                (span.global_end() - 1) / DOCID_LEASE_BLOCK
            );
        }
    }

    #[test]
    fn lease_disjointness_under_concurrent_sessions_property() {
        let mut rng = XorShift(0x5EED_5EED_5EED_5EED);
        let mut watermark = 0;
        let mut handed_out = std::collections::HashSet::new();
        let mut total_allocated = 0_u64;
        for session in 0..8_u64 {
            let shard_count = 1 + usize::try_from(rng.below(4)).unwrap();
            let mut allocator =
                DocIdAllocator::open(watermark, shard_count).expect("session opens");
            let mut session_allocated = 0_u64;
            // Simulate concurrent shard sessions holding leases at once:
            // interleave batches across shards without ending any lease.
            for _round in 0..40 {
                let shard = usize::try_from(rng.below(shard_count as u64)).unwrap();
                let count = 1 + u32::try_from(rng.below(2_000)).unwrap();
                let batch = allocator
                    .alloc_batch(shard, count)
                    .expect("batch allocates");
                for span in batch.spans() {
                    for offset in 0..u64::from(span.len) {
                        let docid = span.global_first() + offset;
                        assert!(
                            handed_out.insert(docid),
                            "session {session} reissued docid {docid}"
                        );
                        total_allocated += 1;
                        session_allocated += 1;
                    }
                }
            }
            // Every grant inside one session lies in its own block, at or
            // above the watermark the session opened from.
            let grants = allocator.lease_grants();
            for (i, a) in grants.iter().enumerate() {
                assert!(
                    a.first_docid() >= watermark,
                    "session {session} grant {a:?}"
                );
                for b in &grants[i + 1..] {
                    assert_ne!(
                        a.lease_base, b.lease_base,
                        "session {session} grants overlap: {a:?} vs {b:?}"
                    );
                }
            }
            // Simultaneously live leases never share a block.
            let live: Vec<u64> = (0..shard_count)
                .filter_map(|shard| allocator.live_lease(shard).map(|(base, _)| base))
                .collect();
            let mut unique = live.clone();
            unique.sort_unstable();
            unique.dedup();
            assert_eq!(live.len(), unique.len(), "live leases overlap");
            let report = allocator.end_session();
            assert_eq!(report.total_used, session_allocated);
            assert_eq!(report.total_used + report.total_burned, report.total_leased);
            // Only non-frontier live leases burn, at most one tail each.
            let burning_leases = live.len().saturating_sub(1) as u64;
            assert!(report.total_burned <= burning_leases * (DOCID_LEASE_BLOCK - 1));
            if shard_count == 1 {
                assert_eq!(
                    report.total_burned, 0,
                    "the frontier lease reserves on issue"
                );
                assert_eq!(report.final_watermark, watermark + session_allocated);
            }
            assert!(report.final_watermark >= watermark);
            watermark = report.final_watermark;
        }
        assert_eq!(handed_out.len() as u64, total_allocated);
    }

    #[test]
    fn burn_on_end_accounting_and_burned_tail_never_reused() {
        let mut allocator = DocIdAllocator::open(0, 2).expect("session opens");
        allocator.alloc_batch(0, 10).expect("shard 0 partial lease");
        allocator
            .alloc_batch(1, DOC_ORDS_PER_LEASE)
            .expect("shard 1 fills a lease");
        allocator
            .alloc_batch(1, 5)
            .expect("shard 1 opens a second lease");
        let report = allocator.end_session();
        assert_eq!(report.records.len(), 3);
        assert_eq!(
            (report.records[0].used, report.records[0].burned),
            (10, DOC_ORDS_PER_LEASE - 10)
        );
        assert_eq!(
            (report.records[1].used, report.records[1].burned),
            (DOC_ORDS_PER_LEASE, 0)
        );
        // Shard 1's second lease is the frontier lease: it burns nothing.
        assert_eq!((report.records[2].used, report.records[2].burned), (5, 0));
        assert_eq!(report.total_leased, 2 * DOCID_LEASE_BLOCK + 5);
        assert_eq!(report.total_used, DOCID_LEASE_BLOCK + 15);
        assert_eq!(report.total_burned, u64::from(DOC_ORDS_PER_LEASE - 10));
        assert_eq!(report.final_watermark, 2 * DOCID_LEASE_BLOCK + 5);

        // The next session opens at the watermark: shard 0's burned tail is
        // gone, and every docid it issues lies above everything issued here.
        let mut next = DocIdAllocator::open(report.final_watermark, 2).expect("next session");
        let batch = next.alloc_batch(0, 1).expect("next session allocates");
        assert_eq!(batch.spans()[0].global_first(), 2 * DOCID_LEASE_BLOCK + 5);
    }

    #[test]
    fn upsert_path_allocates_fresh_monotone_docids() {
        let mut allocator = DocIdAllocator::open(0, 1).expect("session opens");
        let original = allocator.alloc_one(0).expect("original docid");
        let replacement = allocator.alloc_one(0).expect("upsert docid");
        assert!(replacement > original);
        assert_eq!(replacement, original + 1);
    }

    #[test]
    fn closed_session_and_invalid_requests_are_typed_errors() {
        let mut allocator = DocIdAllocator::open(0, 1).expect("session opens");
        assert_eq!(
            allocator.alloc_batch(0, 0),
            Err(DocIdAllocatorError::EmptyAllocation)
        );
        assert_eq!(
            allocator.alloc_batch(7, 1),
            Err(DocIdAllocatorError::UnknownShard {
                shard: 7,
                shard_count: 1,
            })
        );
        let _report = allocator.end_session();
        assert_eq!(
            allocator.alloc_batch(0, 1),
            Err(DocIdAllocatorError::SessionClosed)
        );
        assert_eq!(
            DocIdAllocator::open(0, 0).map(|a| a.watermark()),
            Err(DocIdAllocatorError::ZeroShards)
        );
    }

    #[test]
    fn docid_space_exhaustion_is_a_typed_error() {
        // Largest legal aligned base: block starting at u32::MAX - 65_535.
        let last_base = u64::from(u32::MAX) - (DOCID_LEASE_BLOCK - 1);
        assert_eq!(last_base % DOCID_LEASE_BLOCK, 0);
        let mut allocator = DocIdAllocator::open(last_base, 2).expect("final block opens");
        allocator
            .alloc_batch(0, 1)
            .expect("last legal lease grants");
        assert_eq!(
            allocator.alloc_batch(1, 1),
            Err(DocIdAllocatorError::DocIdSpaceExhausted {
                base: last_base + DOCID_LEASE_BLOCK,
            })
        );
        assert_eq!(allocator.contiguous_capacity(1), 0);

        // A single shard issues up to the very last u32 docid.
        let last_docid = u64::from(u32::MAX);
        let mut single = DocIdAllocator::open(last_docid, 1).expect("last docid opens");
        assert_eq!(single.contiguous_capacity(0), 1);
        assert_eq!(single.alloc_one(0), Ok(last_docid));
        assert_eq!(single.contiguous_capacity(0), 0);
        assert_eq!(
            single.alloc_one(0),
            Err(DocIdAllocatorError::DocIdSpaceExhausted {
                base: last_docid + 1,
            })
        );
    }

    #[test]
    fn router_cycles_batches_round_robin() {
        let mut router = ShardRouter::new(3, 8).expect("three-shard router");
        let order: Vec<usize> = (0..7).map(|_| router.route_batch()).collect();
        assert_eq!(order, [0, 1, 2, 0, 1, 2, 0]);
        assert!(!router.is_deterministic());
    }

    #[test]
    fn router_config_resolution_and_clamps() {
        let config = crate::config::QuillConfig::default();
        let router = ShardRouter::from_config(&config, 128);
        assert_eq!(router.shard_count(), config.max_ingest_shards);

        let deterministic = crate::config::QuillConfig {
            deterministic_ingest: true,
            ..crate::config::QuillConfig::default()
        };
        let mut router = ShardRouter::from_config(&deterministic, 16);
        assert!(router.is_deterministic());
        assert_eq!(router.shard_count(), 1);
        assert_eq!(router.route_batch(), 0);
        assert_eq!(router.route_batch(), 0);

        assert_eq!(
            ShardRouter::new(0, 8).map(|router| router.shard_count()),
            Err(ShardRouterError::ZeroShards)
        );
        assert_eq!(
            ShardRouter::new(9, 8).map(|router| router.shard_count()),
            Err(ShardRouterError::TooManyShards {
                requested: 9,
                max: 8,
            })
        );
    }

    /// Drive a fixed document stream through router + allocator + accumulator
    /// + flush, returning the sealed bytes and the lease-grant witness log.
    fn replay_deterministic_segments() -> (Vec<u8>, Vec<LeaseGrant>) {
        let docs: Vec<(String, String)> = (0..48)
            .map(|i| {
                (
                    format!("doc-{i:03}"),
                    format!("alpha beta gamma delta document number {i}"),
                )
            })
            .collect();
        let config = crate::config::QuillConfig {
            deterministic_ingest: true,
            ..crate::config::QuillConfig::default()
        };
        let mut router = ShardRouter::from_config(&config, 8);
        let mut allocator = DocIdAllocator::open(0, router.shard_count()).expect("allocator opens");
        let mut accumulator =
            ColumnarAccumulator::new(MIXED_POSITION_SCHEMA).expect("valid schema");
        let mut identities = Vec::new();
        // Arbitrary batching must not perturb docid assignment in
        // deterministic mode: route three uneven batches.
        for batch in [&docs[..10], &docs[10..37], &docs[37..]] {
            let shard = router.route_batch();
            let ids = allocator
                .alloc_batch(shard, u32::try_from(batch.len()).unwrap())
                .expect("batch docids allocate");
            assert_eq!(ids.spans().len(), 1);
            let span = ids.spans()[0];
            for (offset, (id, content)) in batch.iter().enumerate() {
                let doc_ord = span.ord_start + u32::try_from(offset).unwrap();
                accumulator
                    .add_document_with_stored(
                        doc_ord,
                        &[
                            IndexedFieldValue::new(0, id.as_str()),
                            IndexedFieldValue::new(1, content.as_str()),
                        ],
                        &[StoredFieldValue::new(3, content.as_bytes())],
                    )
                    .expect("document accumulates");
                identities.push(FlushDocumentInput::from_canonical_content(
                    doc_ord,
                    id,
                    content.as_bytes(),
                ));
            }
        }
        let input = FlushSegmentInput {
            segment_id: 42,
            lease_docid_base: 0,
            created_unix_s: 1_700_000_000,
            engine_version: 0,
            documents: &identities,
        };
        let segment = flush_accumulator(&accumulator, input).expect("segment seals");
        (segment.into_bytes(), allocator.lease_grants().to_vec())
    }

    #[test]
    fn deterministic_replay_produces_byte_identical_segments_and_grant_logs() {
        let (first_bytes, first_grants) = replay_deterministic_segments();
        let (second_bytes, second_grants) = replay_deterministic_segments();
        assert_eq!(first_grants, second_grants);
        assert_eq!(first_bytes, second_bytes);
        // Single-shard deterministic ingest assigns docids as a pure function
        // of ingest order: 48 docs from block zero.
        let reader = SegmentReader::from_bytes(&first_bytes, MIXED_POSITION_SCHEMA)
            .expect("segment reopens");
        assert_eq!(reader.header().docid_lo, 0);
        assert_eq!(reader.header().docid_hi, 48);
    }
}
