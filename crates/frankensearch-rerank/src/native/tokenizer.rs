//! Pure-Rust `HuggingFace` `tokenizer.json` driver for `native-runtime`.
//!
//! Runs BERT `WordPiece` (`all-MiniLM-L6-v2`, `ms-marco-MiniLM-L-6-v2`) and
//! XLM-R `SentencePiece` `Unigram` (`paraphrase-multilingual-MiniLM-L12-v2`)
//! completely serially on the caller's thread with zero `rayon`, `onig`,
//! `esaxx-rs`, or C/C++ build dependencies.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use serde::Deserialize;
use unicode_categories::UnicodeCategories;
use unicode_normalization::UnicodeNormalization;
use unicode_segmentation::UnicodeSegmentation;

/// Score penalty for unknown characters in `Unigram` Viterbi decoding
/// (matches `K_UNK_PENALTY` in `tokenizers` / `SentencePiece`).
const UNIGRAM_UNK_PENALTY: f64 = 10.0;

/// Padding strategy matching `HuggingFace` `tokenizer.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
pub enum PaddingStrategy {
    #[default]
    BatchLongest,
    Fixed(usize),
}

/// Padding direction matching `HuggingFace` `tokenizer.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
pub enum PaddingDirection {
    Left,
    #[default]
    Right,
}

/// Padding configuration parsed from `tokenizer.json` and applied serially.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct PaddingParams {
    #[serde(default)]
    pub strategy: PaddingStrategy,
    #[serde(default)]
    pub direction: PaddingDirection,
    #[serde(default)]
    pub pad_to_multiple_of: Option<usize>,
    #[serde(default)]
    pub pad_id: u32,
    #[serde(default)]
    pub pad_type_id: u32,
}

impl Default for PaddingParams {
    fn default() -> Self {
        Self {
            strategy: PaddingStrategy::BatchLongest,
            direction: PaddingDirection::Right,
            pad_to_multiple_of: None,
            pad_id: 0,
            pad_type_id: 0,
        }
    }
}

/// Truncation direction matching `HuggingFace` `tokenizer.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
pub enum TruncationDirection {
    Left,
    #[default]
    Right,
}

/// Truncation strategy matching `HuggingFace` `tokenizer.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
pub enum TruncationStrategy {
    #[default]
    LongestFirst,
    OnlyFirst,
    OnlySecond,
}

/// Truncation parameters matching `HuggingFace` `tokenizer.json`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct TruncationParams {
    #[serde(default)]
    pub direction: TruncationDirection,
    pub max_length: usize,
    #[serde(default)]
    pub strategy: TruncationStrategy,
    #[serde(default)]
    pub stride: usize,
}

impl Default for TruncationParams {
    fn default() -> Self {
        Self {
            direction: TruncationDirection::Right,
            max_length: 512,
            strategy: TruncationStrategy::LongestFirst,
            stride: 0,
        }
    }
}

/// Encoded token and segment-type IDs produced by [`NativeTokenizer`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NativeEncoding {
    ids: Vec<u32>,
    type_ids: Vec<u32>,
}

impl NativeEncoding {
    #[must_use]
    pub fn get_ids(&self) -> &[u32] {
        &self.ids
    }

    #[must_use]
    pub fn get_type_ids(&self) -> &[u32] {
        &self.type_ids
    }
}

/// Input accepted by [`NativeTokenizer::encode`]: either one text or a pair.
pub enum EncodeInput<'a> {
    Single(&'a str),
    Dual(&'a str, &'a str),
}

impl<'a> From<&'a str> for EncodeInput<'a> {
    fn from(text: &'a str) -> Self {
        Self::Single(text)
    }
}

impl<'a> From<(&'a str, &'a str)> for EncodeInput<'a> {
    fn from((first, second): (&'a str, &'a str)) -> Self {
        Self::Dual(first, second)
    }
}

/// Pure-Rust tokenizer loaded directly from a `HuggingFace` `tokenizer.json`.
#[derive(Debug, Clone)]
pub struct NativeTokenizer {
    added_non_normalized: Vec<AddedToken>,
    added_normalized: Vec<AddedToken>,
    normalizer: Option<NormalizerSpec>,
    pre_tokenizer: Option<PreTokenizerSpec>,
    model: ModelEngine,
    post_processor: Option<PostProcessorSpec>,
    truncation: Option<TruncationParams>,
    padding: Option<PaddingParams>,
}

impl NativeTokenizer {
    /// Load and parse a `HuggingFace` `tokenizer.json` file from disk.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, String> {
        let bytes = fs::read(path.as_ref())
            .map_err(|err| format!("failed to read {}: {err}", path.as_ref().display()))?;
        Self::from_bytes(&bytes)
    }

    /// Parse a `HuggingFace` `tokenizer.json` from raw UTF-8 JSON bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let raw: RawTokenizerJson = serde_json::from_slice(bytes)
            .map_err(|err| format!("invalid tokenizer.json: {err}"))?;
        Self::from_raw(raw)
    }

    /// Parse a `HuggingFace` `tokenizer.json` from a JSON string.
    #[cfg(test)]
    pub fn from_str_json(json: &str) -> Result<Self, String> {
        Self::from_bytes(json.as_bytes())
    }

    fn from_raw(raw: RawTokenizerJson) -> Result<Self, String> {
        let normalizer = raw.normalizer.map(NormalizerSpec::from_raw).transpose()?;
        let pre_tokenizer = raw
            .pre_tokenizer
            .map(PreTokenizerSpec::from_raw)
            .transpose()?;
        let model = ModelEngine::from_raw(raw.model)?;
        let post_processor = raw
            .post_processor
            .map(PostProcessorSpec::from_raw)
            .transpose()?;

        let mut added_non_normalized = Vec::new();
        let mut added_normalized = Vec::new();
        for token in raw.added_tokens {
            if token.content.is_empty() {
                continue;
            }
            if token.normalized {
                added_normalized.push(token);
            } else {
                added_non_normalized.push(token);
            }
        }
        // Longest-first order ensures deterministic leftmost-longest splitting
        // when one added token is a prefix of another.
        let sort_added = |list: &mut Vec<AddedToken>| {
            list.sort_by(|lhs, rhs| {
                rhs.content
                    .len()
                    .cmp(&lhs.content.len())
                    .then_with(|| lhs.id.cmp(&rhs.id))
            });
        };
        sort_added(&mut added_non_normalized);
        sort_added(&mut added_normalized);

        Ok(Self {
            added_non_normalized,
            added_normalized,
            normalizer,
            pre_tokenizer,
            model,
            post_processor,
            truncation: raw.truncation,
            padding: raw.padding,
        })
    }

    // Signature intentionally mirrors `tokenizers::Tokenizer::with_truncation`
    // so call sites stay identical across `native` and `native-runtime`.
    #[allow(clippy::unnecessary_wraps)]
    pub fn with_truncation(
        &mut self,
        truncation: Option<TruncationParams>,
    ) -> Result<&mut Self, String> {
        self.truncation = truncation;
        Ok(self)
    }

    #[must_use]
    pub fn get_padding(&self) -> Option<&PaddingParams> {
        self.padding.as_ref()
    }

    pub fn with_padding(&mut self, padding: Option<PaddingParams>) -> &mut Self {
        self.padding = padding;
        self
    }

    /// Encode a single text or a `(query, document)` pair into token and type IDs.
    pub fn encode<'a>(
        &self,
        input: impl Into<EncodeInput<'a>>,
        add_special_tokens: bool,
    ) -> Result<NativeEncoding, String> {
        let (mut seq_a, mut seq_b) = match input.into() {
            EncodeInput::Single(text) => (self.encode_sequence(text)?, None),
            EncodeInput::Dual(first, second) => (
                self.encode_sequence(first)?,
                Some(self.encode_sequence(second)?),
            ),
        };

        let is_pair = seq_b.is_some();
        let added_specials = if add_special_tokens {
            self.post_processor
                .as_ref()
                .map_or(0, |proc| proc.added_tokens(is_pair))
        } else {
            0
        };

        if let Some(trunc) = &self.truncation {
            let max_content = trunc.max_length.saturating_sub(added_specials);
            truncate_sequences(
                &mut seq_a,
                seq_b.as_mut(),
                max_content,
                trunc.strategy,
                trunc.direction,
            )?;
        }

        let (mut ids, mut type_ids) = if add_special_tokens {
            if let Some(proc) = &self.post_processor {
                proc.process(&seq_a, seq_b.as_deref())?
            } else {
                assemble_plain(&seq_a, seq_b.as_deref())
            }
        } else {
            assemble_plain(&seq_a, seq_b.as_deref())
        };

        if let Some(padding) = &self.padding {
            apply_padding_u32(&mut ids, &mut type_ids, padding);
        }

        Ok(NativeEncoding { ids, type_ids })
    }

    fn encode_sequence(&self, text: &str) -> Result<Vec<u32>, String> {
        if text.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = Vec::new();
        // Split around non-normalized added tokens first.
        let non_norm_segments = split_added_tokens(text, &self.added_non_normalized);
        for segment in non_norm_segments {
            match segment {
                SplitSegment::TokenId(id) => out.push(id),
                SplitSegment::Text(raw_slice) => {
                    if raw_slice.is_empty() {
                        continue;
                    }
                    let normalized = self
                        .normalizer
                        .as_ref()
                        .map_or_else(|| raw_slice.to_owned(), |norm| norm.normalize(raw_slice));
                    if normalized.is_empty() {
                        continue;
                    }
                    let norm_segments = split_added_tokens(&normalized, &self.added_normalized);
                    for norm_seg in norm_segments {
                        match norm_seg {
                            SplitSegment::TokenId(id) => out.push(id),
                            SplitSegment::Text(norm_slice) => {
                                if norm_slice.is_empty() {
                                    continue;
                                }
                                let pieces = self.pre_tokenizer.as_ref().map_or_else(
                                    || vec![norm_slice.to_owned()],
                                    |pre| pre.pre_tokenize(norm_slice),
                                );
                                for piece in pieces {
                                    if piece.is_empty() {
                                        continue;
                                    }
                                    self.model.tokenize_into(&piece, &mut out)?;
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(out)
    }
}

fn assemble_plain(seq_a: &[u32], seq_b: Option<&[u32]>) -> (Vec<u32>, Vec<u32>) {
    let total = seq_a.len() + seq_b.map_or(0, <[u32]>::len);
    let mut ids = Vec::with_capacity(total);
    let mut type_ids = Vec::with_capacity(total);
    ids.extend_from_slice(seq_a);
    type_ids.resize(seq_a.len(), 0);
    if let Some(b) = seq_b {
        ids.extend_from_slice(b);
        type_ids.resize(total, 1);
    }
    (ids, type_ids)
}

fn apply_padding_u32(ids: &mut Vec<u32>, type_ids: &mut Vec<u32>, padding: &PaddingParams) {
    let target = match padding.strategy {
        PaddingStrategy::BatchLongest => ids.len(),
        PaddingStrategy::Fixed(size) => size,
    };
    let target = padding
        .pad_to_multiple_of
        .filter(|&v| v != 0)
        .map_or(target, |multiple| {
            target
                .checked_next_multiple_of(multiple)
                .unwrap_or(usize::MAX)
        });
    let count = target.saturating_sub(ids.len());
    if count == 0 {
        return;
    }
    for (values, pad_val) in [(ids, padding.pad_id), (type_ids, padding.pad_type_id)] {
        values.resize(values.len() + count, pad_val);
        if matches!(padding.direction, PaddingDirection::Left) {
            values.rotate_right(count);
        }
    }
}

fn truncate_vec(values: &mut Vec<u32>, keep: usize, direction: TruncationDirection) {
    if values.len() <= keep {
        return;
    }
    match direction {
        TruncationDirection::Right => values.truncate(keep),
        TruncationDirection::Left => {
            let drop_count = values.len() - keep;
            values.drain(..drop_count);
        }
    }
}

fn truncate_sequences(
    seq_a: &mut Vec<u32>,
    mut seq_b: Option<&mut Vec<u32>>,
    max_length: usize,
    strategy: TruncationStrategy,
    direction: TruncationDirection,
) -> Result<(), String> {
    if max_length == 0 {
        seq_a.clear();
        if let Some(b) = seq_b.as_mut() {
            b.clear();
        }
        return Ok(());
    }

    let total_length = seq_a.len() + seq_b.as_ref().map_or(0, |b| b.len());
    if total_length <= max_length {
        return Ok(());
    }
    let to_remove = total_length - max_length;

    match strategy {
        TruncationStrategy::LongestFirst => {
            if let Some(b) = seq_b.as_mut() {
                let mut n1 = seq_a.len();
                let mut n2 = b.len();
                let mut swapped = false;
                if n1 > n2 {
                    swapped = true;
                    std::mem::swap(&mut n1, &mut n2);
                }
                if n1 > max_length {
                    n2 = n1;
                } else {
                    n2 = n1.max(max_length - n1);
                }
                if n1 + n2 > max_length {
                    n1 = max_length / 2;
                    n2 = n1 + max_length % 2;
                }
                if swapped {
                    std::mem::swap(&mut n1, &mut n2);
                }
                truncate_vec(seq_a, n1, direction);
                truncate_vec(b, n2, direction);
            } else {
                truncate_vec(seq_a, total_length - to_remove, direction);
            }
        }
        TruncationStrategy::OnlyFirst => {
            if seq_a.len() > to_remove {
                let keep = seq_a.len() - to_remove;
                truncate_vec(seq_a, keep, direction);
            } else {
                return Err("sequence too short to satisfy OnlyFirst truncation".to_owned());
            }
        }
        TruncationStrategy::OnlySecond => {
            let Some(b) = seq_b.as_mut() else {
                return Err("second sequence not provided for OnlySecond truncation".to_owned());
            };
            if b.len() > to_remove {
                let keep = b.len() - to_remove;
                truncate_vec(b, keep, direction);
            } else {
                return Err("second sequence too short to satisfy OnlySecond truncation".to_owned());
            }
        }
    }
    Ok(())
}

// ─── Added Tokens ───────────────────────────────────────────────────────────

#[derive(Debug, Clone, Deserialize)]
#[allow(clippy::struct_excessive_bools)]
struct AddedToken {
    id: u32,
    content: String,
    #[serde(default)]
    single_word: bool,
    #[serde(default)]
    lstrip: bool,
    #[serde(default)]
    rstrip: bool,
    #[serde(default)]
    normalized: bool,
}

enum SplitSegment<'a> {
    Text(&'a str),
    TokenId(u32),
}

fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

fn split_added_tokens<'a>(text: &'a str, tokens: &[AddedToken]) -> Vec<SplitSegment<'a>> {
    if tokens.is_empty() || text.is_empty() {
        return vec![SplitSegment::Text(text)];
    }

    let mut out = Vec::new();
    let mut cursor = 0_usize;
    let mut scan = 0_usize;

    while scan < text.len() {
        let mut matched: Option<(usize, usize, u32)> = None;
        for token in tokens {
            if !text[scan..].starts_with(&token.content) {
                continue;
            }
            let match_end = scan + token.content.len();
            if token.single_word {
                let prev_word = text[..scan].chars().next_back().is_some_and(is_word_char);
                let next_word = text[match_end..].chars().next().is_some_and(is_word_char);
                if prev_word || next_word {
                    continue;
                }
            }
            let mut span_start = scan;
            if token.lstrip {
                let trimmed = text[cursor..span_start].trim_end_matches(char::is_whitespace);
                span_start = cursor + trimmed.len();
            }
            let mut span_end = match_end;
            if token.rstrip {
                let rest = &text[span_end..];
                let trimmed = rest.trim_start_matches(char::is_whitespace);
                span_end += rest.len() - trimmed.len();
            }
            matched = Some((span_start, span_end, token.id));
            break;
        }

        if let Some((span_start, span_end, id)) = matched {
            if span_start > cursor {
                out.push(SplitSegment::Text(&text[cursor..span_start]));
            }
            out.push(SplitSegment::TokenId(id));
            cursor = span_end;
            scan = span_end;
        } else {
            let step = text[scan..].chars().next().map_or(1, char::len_utf8);
            scan += step;
        }
    }

    if cursor < text.len() {
        out.push(SplitSegment::Text(&text[cursor..]));
    }
    out
}

// ─── Raw JSON Schema ────────────────────────────────────────────────────────

#[derive(Debug, Deserialize)]
struct RawTokenizerJson {
    #[serde(default)]
    truncation: Option<TruncationParams>,
    #[serde(default)]
    padding: Option<PaddingParams>,
    #[serde(default)]
    added_tokens: Vec<AddedToken>,
    #[serde(default)]
    normalizer: Option<serde_json::Value>,
    #[serde(default)]
    pre_tokenizer: Option<serde_json::Value>,
    #[serde(default)]
    post_processor: Option<serde_json::Value>,
    model: serde_json::Value,
}

// ─── Normalizers ────────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
enum NormalizerSpec {
    Bert {
        clean_text: bool,
        handle_chinese_chars: bool,
        strip_accents: Option<bool>,
        lowercase: bool,
    },
    Precompiled(PrecompiledNormalizer),
    Sequence(Vec<Self>),
    Lowercase,
    Nfd,
    Nfc,
    Nfkd,
    Nfkc,
    StripAccents,
    Strip {
        strip_left: bool,
        strip_right: bool,
    },
    Replace {
        pattern: String,
        content: String,
    },
}

impl NormalizerSpec {
    fn from_raw(value: serde_json::Value) -> Result<Self, String> {
        let typ = value
            .get("type")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| "normalizer missing type field".to_owned())?;
        match typ {
            "BertNormalizer" => {
                #[derive(Deserialize)]
                struct RawBert {
                    #[serde(default = "default_true")]
                    clean_text: bool,
                    #[serde(default = "default_true")]
                    handle_chinese_chars: bool,
                    #[serde(default)]
                    strip_accents: Option<bool>,
                    #[serde(default = "default_true")]
                    lowercase: bool,
                }
                let raw: RawBert = serde_json::from_value(value)
                    .map_err(|err| format!("invalid BertNormalizer: {err}"))?;
                Ok(Self::Bert {
                    clean_text: raw.clean_text,
                    handle_chinese_chars: raw.handle_chinese_chars,
                    strip_accents: raw.strip_accents,
                    lowercase: raw.lowercase,
                })
            }
            "Precompiled" => {
                let encoded = value
                    .get("precompiled_charsmap")
                    .and_then(serde_json::Value::as_str)
                    .ok_or_else(|| {
                        "Precompiled normalizer missing precompiled_charsmap".to_owned()
                    })?;
                let bytes = decode_base64(encoded)?;
                let precompiled = PrecompiledNormalizer::from_bytes(&bytes)?;
                Ok(Self::Precompiled(precompiled))
            }
            "Sequence" => {
                let list = value
                    .get("normalizers")
                    .and_then(serde_json::Value::as_array)
                    .ok_or_else(|| "Sequence normalizer missing normalizers array".to_owned())?;
                let mut children = Vec::with_capacity(list.len());
                for item in list {
                    children.push(Self::from_raw(item.clone())?);
                }
                Ok(Self::Sequence(children))
            }
            "Lowercase" => Ok(Self::Lowercase),
            "NFD" => Ok(Self::Nfd),
            "NFC" => Ok(Self::Nfc),
            "NFKD" => Ok(Self::Nfkd),
            "NFKC" => Ok(Self::Nfkc),
            "StripAccents" => Ok(Self::StripAccents),
            "Strip" => {
                let strip_left = value
                    .get("strip_left")
                    .and_then(serde_json::Value::as_bool)
                    .unwrap_or(true);
                let strip_right = value
                    .get("strip_right")
                    .and_then(serde_json::Value::as_bool)
                    .unwrap_or(true);
                Ok(Self::Strip {
                    strip_left,
                    strip_right,
                })
            }
            "Replace" => {
                let pattern = value
                    .get("pattern")
                    .and_then(|p| p.get("String"))
                    .and_then(serde_json::Value::as_str)
                    .ok_or_else(|| {
                        "Replace normalizer only supports literal String patterns".to_owned()
                    })?
                    .to_owned();
                let content = value
                    .get("content")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                Ok(Self::Replace { pattern, content })
            }
            other => Err(format!(
                "unsupported normalizer type in native-runtime: {other}"
            )),
        }
    }

    fn normalize(&self, input: &str) -> String {
        match self {
            Self::Bert {
                clean_text,
                handle_chinese_chars,
                strip_accents,
                lowercase,
            } => bert_normalize(
                input,
                *clean_text,
                *handle_chinese_chars,
                *strip_accents,
                *lowercase,
            ),
            Self::Precompiled(precompiled) => precompiled.normalize_string(input),
            Self::Sequence(children) => {
                let mut current = input.to_owned();
                for child in children {
                    current = child.normalize(&current);
                }
                current
            }
            Self::Lowercase => input.to_lowercase(),
            Self::Nfd => input.nfd().collect(),
            Self::Nfc => input.nfc().collect(),
            Self::Nfkd => input.nfkd().collect(),
            Self::Nfkc => input.nfkc().collect(),
            Self::StripAccents => input.nfd().filter(|c| !c.is_mark_nonspacing()).collect(),
            Self::Strip {
                strip_left,
                strip_right,
            } => {
                let s = if *strip_left {
                    input.trim_start()
                } else {
                    input
                };
                let s = if *strip_right { s.trim_end() } else { s };
                s.to_owned()
            }
            Self::Replace { pattern, content } => input.replace(pattern.as_str(), content),
        }
    }
}

const fn default_true() -> bool {
    true
}

fn bert_is_whitespace(c: char) -> bool {
    matches!(c, '\t' | '\n' | '\r') || c.is_whitespace()
}

fn bert_is_control(c: char) -> bool {
    if matches!(c, '\t' | '\n' | '\r') {
        false
    } else {
        c.is_other()
    }
}

fn is_chinese_char(c: char) -> bool {
    matches!(
        c as u32,
        0x4E00..=0x9FFF
            | 0x3400..=0x4DBF
            | 0x20000..=0x2A6DF
            | 0x2A700..=0x2B73F
            | 0x2B740..=0x2B81F
            | 0x2B920..=0x2CEAF
            | 0xF900..=0xFAFF
            | 0x2F800..=0x2FA1F
    )
}

fn bert_normalize(
    input: &str,
    clean_text: bool,
    handle_chinese_chars: bool,
    strip_accents: Option<bool>,
    lowercase: bool,
) -> String {
    let mut s = String::with_capacity(input.len());
    if clean_text {
        for c in input.chars() {
            if c == '\0' || c == '\u{fffd}' || bert_is_control(c) {
                continue;
            }
            if bert_is_whitespace(c) {
                s.push(' ');
            } else {
                s.push(c);
            }
        }
    } else {
        s.push_str(input);
    }

    if handle_chinese_chars {
        let mut spaced = String::with_capacity(s.len());
        for c in s.chars() {
            if is_chinese_char(c) {
                spaced.push(' ');
                spaced.push(c);
                spaced.push(' ');
            } else {
                spaced.push(c);
            }
        }
        s = spaced;
    }

    let do_strip = strip_accents.unwrap_or(lowercase);
    if do_strip {
        s = s.nfd().filter(|c| !c.is_mark_nonspacing()).collect();
    }
    if lowercase {
        s = s.to_lowercase();
    }
    s
}

// ─── SentencePiece Precompiled Double-Array Trie Normalizer ─────────────────

#[derive(Debug, Clone)]
struct PrecompiledNormalizer {
    trie: Vec<u32>,
    normalized: String,
}

impl PrecompiledNormalizer {
    fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 4 {
            return Err("precompiled_charsmap truncated before header".to_owned());
        }
        let trie_bytes = u32::from_le_bytes(
            bytes[0..4]
                .try_into()
                .map_err(|_| "invalid precompiled_charsmap header".to_owned())?,
        ) as usize;
        if trie_bytes % 4 != 0 || bytes.len() < 4 + trie_bytes {
            return Err("invalid precompiled_charsmap trie length".to_owned());
        }
        let trie_len = trie_bytes / 4;
        let mut trie = Vec::with_capacity(trie_len);
        for chunk in bytes[4..4 + trie_bytes].as_chunks::<4>().0 {
            trie.push(u32::from_le_bytes(*chunk));
        }
        let normalized = String::from_utf8(bytes[4 + trie_bytes..].to_vec())
            .map_err(|err| format!("precompiled_charsmap normalized table not UTF-8: {err}"))?;
        Ok(Self { trie, normalized })
    }

    fn common_prefix_first(&self, key: &[u8]) -> Option<usize> {
        if self.trie.is_empty() {
            return None;
        }
        let mut node_pos = 0_usize;
        let mut unit = *self.trie.get(node_pos)? as usize;
        node_pos ^= darts_offset(unit);
        for &byte in key {
            if byte == 0 {
                break;
            }
            node_pos ^= usize::from(byte);
            unit = *self.trie.get(node_pos)? as usize;
            if darts_label(unit) != usize::from(byte) {
                return None;
            }
            node_pos ^= darts_offset(unit);
            if darts_has_leaf(unit) {
                let leaf = *self.trie.get(node_pos)? as usize;
                return Some(darts_value(leaf));
            }
        }
        None
    }

    fn transform(&self, chunk: &str) -> Option<&str> {
        let start = self.common_prefix_first(chunk.as_bytes())?;
        if start >= self.normalized.len() {
            return None;
        }
        let rest = &self.normalized.as_bytes()[start..];
        let len = rest.iter().position(|&b| b == 0).unwrap_or(rest.len());
        self.normalized.get(start..start + len)
    }

    fn normalize_string(&self, original: &str) -> String {
        let mut out = String::with_capacity(original.len());
        for grapheme in original.graphemes(true) {
            if grapheme.len() < 6
                && let Some(norm) = self.transform(grapheme)
            {
                out.push_str(norm);
                continue;
            }
            for (char_index, ch) in grapheme.char_indices() {
                let part = &grapheme[char_index..char_index + ch.len_utf8()];
                if let Some(norm) = self.transform(part) {
                    out.push_str(norm);
                } else {
                    out.push(ch);
                }
            }
        }
        out
    }
}

const fn darts_has_leaf(unit: usize) -> bool {
    ((unit >> 8) & 1) == 1
}

const fn darts_value(unit: usize) -> usize {
    unit & ((1_usize << 31) - 1)
}

const fn darts_label(unit: usize) -> usize {
    unit & ((1_usize << 31) | 0xFF)
}

const fn darts_offset(unit: usize) -> usize {
    (unit >> 10) << ((unit & (1_usize << 9)) >> 6)
}

fn decode_base64(input: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity((input.len() / 4) * 3);
    let mut buf = [0_u8; 4];
    let mut count = 0_usize;
    let mut padding = 0_usize;

    for byte in input.bytes() {
        if byte.is_ascii_whitespace() {
            continue;
        }
        if byte == b'=' {
            padding += 1;
            buf[count] = 0;
        } else {
            if padding > 0 {
                return Err("unexpected base64 data after padding".to_owned());
            }
            let val = match byte {
                b'A'..=b'Z' => byte - b'A',
                b'a'..=b'z' => byte - b'a' + 26,
                b'0'..=b'9' => byte - b'0' + 52,
                b'+' => 62,
                b'/' => 63,
                other => return Err(format!("invalid base64 byte: 0x{other:02x}")),
            };
            buf[count] = val;
        }
        count += 1;
        if count == 4 {
            out.push((buf[0] << 2) | (buf[1] >> 4));
            if padding < 2 {
                out.push((buf[1] << 4) | (buf[2] >> 2));
            }
            if padding == 0 {
                out.push((buf[2] << 6) | buf[3]);
            }
            count = 0;
            padding = 0;
        }
    }
    if count != 0 {
        return Err("truncated base64 block".to_owned());
    }
    Ok(out)
}

// ─── Pre-Tokenizers ─────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
enum MetaspacePrepend {
    First,
    Never,
    Always,
}

#[derive(Debug, Clone)]
enum PreTokenizerSpec {
    Bert,
    WhitespaceSplit,
    Metaspace {
        replacement: char,
        prepend_scheme: MetaspacePrepend,
        split: bool,
    },
    Sequence(Vec<Self>),
}

impl PreTokenizerSpec {
    fn from_raw(value: serde_json::Value) -> Result<Self, String> {
        let typ = value
            .get("type")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| "pre_tokenizer missing type field".to_owned())?;
        match typ {
            "BertPreTokenizer" => Ok(Self::Bert),
            "WhitespaceSplit" => Ok(Self::WhitespaceSplit),
            "Metaspace" => {
                #[derive(Deserialize)]
                struct RawMetaspace {
                    #[serde(default = "default_metaspace_char")]
                    replacement: char,
                    #[serde(default)]
                    add_prefix_space: Option<bool>,
                    #[serde(default)]
                    prepend_scheme: Option<MetaspacePrepend>,
                    #[serde(default = "default_true")]
                    split: bool,
                }
                let raw: RawMetaspace = serde_json::from_value(value)
                    .map_err(|err| format!("invalid Metaspace pre_tokenizer: {err}"))?;
                let prepend_scheme = match (raw.prepend_scheme, raw.add_prefix_space) {
                    (Some(scheme), _) => scheme,
                    (None, Some(false)) => MetaspacePrepend::Never,
                    (None, _) => MetaspacePrepend::Always,
                };
                Ok(Self::Metaspace {
                    replacement: raw.replacement,
                    prepend_scheme,
                    split: raw.split,
                })
            }
            "Sequence" => {
                let list = value
                    .get("pretokenizers")
                    .and_then(serde_json::Value::as_array)
                    .ok_or_else(|| {
                        "Sequence pre_tokenizer missing pretokenizers array".to_owned()
                    })?;
                let mut children = Vec::with_capacity(list.len());
                for item in list {
                    children.push(Self::from_raw(item.clone())?);
                }
                Ok(Self::Sequence(children))
            }
            other => Err(format!(
                "unsupported pre_tokenizer type in native-runtime: {other}"
            )),
        }
    }

    fn pre_tokenize(&self, input: &str) -> Vec<String> {
        let mut pieces = vec![(input.to_owned(), true)];
        self.apply_to_pieces(&mut pieces);
        pieces
            .into_iter()
            .map(|(text, _)| text)
            .filter(|text| !text.is_empty())
            .collect()
    }

    fn apply_to_pieces(&self, pieces: &mut Vec<(String, bool)>) {
        match self {
            Self::Bert => {
                let mut next = Vec::new();
                for (piece, is_first_origin) in pieces.drain(..) {
                    let mut first = is_first_origin;
                    for ws_part in piece.split(char::is_whitespace) {
                        if ws_part.is_empty() {
                            first = false;
                            continue;
                        }
                        let mut seg_start = 0_usize;
                        for (idx, ch) in ws_part.char_indices() {
                            if is_bert_punc(ch) {
                                if idx > seg_start {
                                    next.push((ws_part[seg_start..idx].to_owned(), first));
                                    first = false;
                                }
                                next.push((ch.to_string(), first));
                                first = false;
                                seg_start = idx + ch.len_utf8();
                            }
                        }
                        if seg_start < ws_part.len() {
                            next.push((ws_part[seg_start..].to_owned(), first));
                            first = false;
                        }
                    }
                }
                *pieces = next;
            }
            Self::WhitespaceSplit => {
                let mut next = Vec::new();
                for (piece, is_first_origin) in pieces.drain(..) {
                    let mut byte_pos = 0_usize;
                    let mut in_word = false;
                    let mut start = 0_usize;
                    for (idx, ch) in piece.char_indices() {
                        if ch.is_whitespace() {
                            if in_word {
                                next.push((
                                    piece[start..idx].to_owned(),
                                    is_first_origin && start == 0,
                                ));
                                in_word = false;
                            }
                        } else if !in_word {
                            start = idx;
                            in_word = true;
                        }
                        byte_pos = idx + ch.len_utf8();
                    }
                    if in_word {
                        next.push((
                            piece[start..byte_pos].to_owned(),
                            is_first_origin && start == 0,
                        ));
                    }
                }
                *pieces = next;
            }
            Self::Metaspace {
                replacement,
                prepend_scheme,
                split,
            } => {
                let rep = replacement.to_string();
                let mut next = Vec::new();
                for (piece, is_first_origin) in pieces.drain(..) {
                    let mut transformed = piece.replace(' ', &rep);
                    let should_prepend = match prepend_scheme {
                        MetaspacePrepend::Always => !transformed.starts_with(*replacement),
                        MetaspacePrepend::First => {
                            is_first_origin && !transformed.starts_with(*replacement)
                        }
                        MetaspacePrepend::Never => false,
                    };
                    if should_prepend {
                        transformed.insert(0, *replacement);
                    }
                    if *split {
                        let mut seg_start = 0_usize;
                        let mut first = is_first_origin;
                        for (idx, ch) in transformed.char_indices() {
                            if ch == *replacement && idx > seg_start {
                                next.push((transformed[seg_start..idx].to_owned(), first));
                                first = false;
                                seg_start = idx;
                            }
                        }
                        if seg_start < transformed.len() {
                            next.push((transformed[seg_start..].to_owned(), first));
                        }
                    } else {
                        next.push((transformed, is_first_origin));
                    }
                }
                *pieces = next;
            }
            Self::Sequence(children) => {
                for child in children {
                    child.apply_to_pieces(pieces);
                }
            }
        }
    }
}

const fn default_metaspace_char() -> char {
    '\u{2581}'
}

fn is_bert_punc(c: char) -> bool {
    c.is_ascii_punctuation() || c.is_punctuation()
}

// ─── Subword Models (WordPiece & Unigram) ───────────────────────────────────

#[derive(Debug, Clone)]
enum ModelEngine {
    WordPiece {
        vocab: HashMap<String, u32>,
        unk_id: u32,
        continuing_subword_prefix: String,
        max_input_chars_per_word: usize,
    },
    Unigram(UnigramModel),
}

impl ModelEngine {
    fn from_raw(value: serde_json::Value) -> Result<Self, String> {
        let typ = value
            .get("type")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| "model missing type field".to_owned())?;
        match typ {
            "WordPiece" => {
                #[derive(Deserialize)]
                struct RawWordPiece {
                    vocab: HashMap<String, u32>,
                    #[serde(default = "default_unk_token")]
                    unk_token: String,
                    #[serde(default = "default_wp_prefix")]
                    continuing_subword_prefix: String,
                    #[serde(default = "default_max_input_chars")]
                    max_input_chars_per_word: usize,
                }
                let raw: RawWordPiece = serde_json::from_value(value)
                    .map_err(|err| format!("invalid WordPiece model: {err}"))?;
                let unk_id = *raw.vocab.get(&raw.unk_token).ok_or_else(|| {
                    format!("WordPiece unk_token {:?} missing from vocab", raw.unk_token)
                })?;
                Ok(Self::WordPiece {
                    vocab: raw.vocab,
                    unk_id,
                    continuing_subword_prefix: raw.continuing_subword_prefix,
                    max_input_chars_per_word: raw.max_input_chars_per_word,
                })
            }
            "Unigram" => {
                #[derive(Deserialize)]
                struct RawUnigram {
                    vocab: Vec<(String, f64)>,
                    #[serde(default)]
                    unk_id: Option<usize>,
                }
                let raw: RawUnigram = serde_json::from_value(value)
                    .map_err(|err| format!("invalid Unigram model: {err}"))?;
                Ok(Self::Unigram(UnigramModel::new(raw.vocab, raw.unk_id)?))
            }
            other => Err(format!(
                "unsupported tokenizer model type in native-runtime: {other}"
            )),
        }
    }

    fn tokenize_into(&self, piece: &str, out: &mut Vec<u32>) -> Result<(), String> {
        match self {
            Self::WordPiece {
                vocab,
                unk_id,
                continuing_subword_prefix,
                max_input_chars_per_word,
            } => {
                if piece.chars().count() > *max_input_chars_per_word {
                    out.push(*unk_id);
                    return Ok(());
                }
                let mut start = 0_usize;
                let mut sub_ids = Vec::new();
                let mut scratch = String::new();
                while start < piece.len() {
                    let mut end = piece.len();
                    let mut found: Option<u32> = None;
                    while start < end {
                        let candidate = if start == 0 {
                            &piece[start..end]
                        } else {
                            scratch.clear();
                            scratch.push_str(continuing_subword_prefix);
                            scratch.push_str(&piece[start..end]);
                            scratch.as_str()
                        };
                        if let Some(&id) = vocab.get(candidate) {
                            found = Some(id);
                            break;
                        }
                        let step = piece[start..end]
                            .chars()
                            .next_back()
                            .map_or(1, char::len_utf8);
                        end -= step;
                    }
                    if let Some(id) = found {
                        sub_ids.push(id);
                        start = end;
                    } else {
                        out.push(*unk_id);
                        return Ok(());
                    }
                }
                out.extend(sub_ids);
                Ok(())
            }
            Self::Unigram(model) => model.tokenize_into(piece, out),
        }
    }
}

fn default_unk_token() -> String {
    "[UNK]".to_owned()
}

fn default_wp_prefix() -> String {
    "##".to_owned()
}

const fn default_max_input_chars() -> usize {
    100
}

#[derive(Debug, Clone)]
struct UnigramTrie {
    first: Vec<u32>,
    labels: Vec<u8>,
    targets: Vec<u32>,
    piece: Vec<u32>,
}

impl UnigramTrie {
    fn build(vocab: &[(String, f64)]) -> Self {
        let mut sorted: Vec<(&[u8], u32)> = vocab
            .iter()
            .enumerate()
            .filter(|(_, (token, _))| !token.is_empty())
            .map(|(id, (token, _))| (token.as_bytes(), u32::try_from(id).expect("vocab fits u32")))
            .collect();
        sorted.sort_unstable_by(|lhs, rhs| lhs.0.cmp(rhs.0).then_with(|| lhs.1.cmp(&rhs.1)));

        let mut first = vec![0_u32];
        let mut labels = Vec::new();
        let mut targets = Vec::new();
        let mut piece = vec![0_u32];
        // Queue of (range_start, range_end, depth) in BFS order to build compact CSR trie.
        let mut queue = std::collections::VecDeque::new();
        queue.push_back((0_usize, sorted.len(), 0_usize, 0_usize));

        while let Some((lo, hi, depth, node_idx)) = queue.pop_front() {
            let mut cursor = lo;
            // Record exact piece ID if entries terminate at this depth (first/smallest ID wins).
            while cursor < hi && sorted[cursor].0.len() == depth {
                if piece[node_idx] == 0 {
                    piece[node_idx] = sorted[cursor].1 + 1;
                }
                cursor += 1;
            }
            while cursor < hi {
                let label = sorted[cursor].0[depth];
                let group_start = cursor;
                while cursor < hi && sorted[cursor].0[depth] == label {
                    cursor += 1;
                }
                let child_idx = piece.len();
                piece.push(0);
                labels.push(label);
                targets.push(u32::try_from(child_idx).expect("trie node fits u32"));
                queue.push_back((group_start, cursor, depth + 1, child_idx));
            }
            first.push(u32::try_from(labels.len()).expect("trie edge fits u32"));
        }

        Self {
            first,
            labels,
            targets,
            piece,
        }
    }

    fn child(&self, node: u32, label: u8) -> Option<u32> {
        let lo = self.first[node as usize] as usize;
        let hi = self.first[node as usize + 1] as usize;
        self.labels[lo..hi]
            .binary_search(&label)
            .ok()
            .map(|offset| self.targets[lo + offset])
    }

    fn piece_id(&self, node: u32) -> Option<u32> {
        self.piece[node as usize].checked_sub(1)
    }
}

#[derive(Debug, Clone)]
struct UnigramModel {
    vocab: Vec<(String, f64)>,
    trie: UnigramTrie,
    min_score: f64,
    unk_id: Option<u32>,
}

impl UnigramModel {
    fn new(vocab: Vec<(String, f64)>, unk_id: Option<usize>) -> Result<Self, String> {
        if let Some(id) = unk_id
            && id >= vocab.len()
        {
            return Err("Unigram unk_id outside vocabulary".to_owned());
        }
        if u32::try_from(vocab.len()).is_err() {
            return Err("Unigram vocabulary exceeds u32 capacity".to_owned());
        }
        let mut min_score = f64::INFINITY;
        for (_, score) in &vocab {
            if *score < min_score {
                min_score = *score;
            }
        }
        let trie = UnigramTrie::build(&vocab);
        let unk_id = unk_id.map(|id| u32::try_from(id).expect("validated"));
        Ok(Self {
            vocab,
            trie,
            min_score,
            unk_id,
        })
    }

    fn tokenize_into(&self, sentence: &str, out: &mut Vec<u32>) -> Result<(), String> {
        #[derive(Clone, Default)]
        struct BestNode {
            id: u32,
            score: f64,
            starts_at: Option<usize>,
        }

        if sentence.is_empty() {
            return Ok(());
        }
        let size = sentence.len();
        let bytes = sentence.as_bytes();
        let unk_score = self.min_score - UNIGRAM_UNK_PENALTY;
        let mut best = vec![BestNode::default(); size + 1];
        let mut starts_at = 0_usize;

        while starts_at < size {
            let base_score = best[starts_at].score;
            let mut has_single_node = false;
            let mblen = sentence[starts_at..]
                .chars()
                .next()
                .map_or(1, char::len_utf8);
            let mut node = 0_u32;
            for (length, &label) in (1_usize..).zip(&bytes[starts_at..]) {
                let Some(child) = self.trie.child(node, label) else {
                    break;
                };
                node = child;
                let Some(id) = self.trie.piece_id(node) else {
                    continue;
                };
                let target = &mut best[starts_at + length];
                let candidate = self.vocab[id as usize].1 + base_score;
                if target.starts_at.is_none() || candidate > target.score {
                    target.score = candidate;
                    target.starts_at = Some(starts_at);
                    target.id = id;
                }
                if !has_single_node && length == mblen {
                    has_single_node = true;
                }
            }
            if !has_single_node {
                let unk_id = self
                    .unk_id
                    .ok_or_else(|| "Unigram missing unk_id for unknown character".to_owned())?;
                let target = &mut best[starts_at + mblen];
                let candidate = unk_score + base_score;
                if target.starts_at.is_none() || candidate > target.score {
                    target.score = candidate;
                    target.starts_at = Some(starts_at);
                    target.id = unk_id;
                }
            }
            starts_at += mblen;
        }

        // Backtrack and fuse consecutive unknown pieces (matching `fuse_unk = true`).
        let mut ends_at = size;
        let mut rev_ids = Vec::new();
        let mut in_unk = false;
        while ends_at > 0 {
            let node = &best[ends_at];
            let prev = node
                .starts_at
                .ok_or_else(|| "Unigram lattice backtrack failed".to_owned())?;
            if Some(node.id) == self.unk_id {
                if !in_unk {
                    rev_ids.push(node.id);
                    in_unk = true;
                }
            } else {
                in_unk = false;
                rev_ids.push(node.id);
            }
            ends_at = prev;
        }
        rev_ids.reverse();
        out.extend(rev_ids);
        Ok(())
    }
}

// ─── Post-Processors ────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
enum TemplatePiece {
    SpecialToken { id: String, type_id: u32 },
    SequenceA { type_id: u32 },
    SequenceB { type_id: u32 },
}

#[derive(Debug, Clone)]
enum PostProcessorSpec {
    Template {
        single: Vec<TemplatePiece>,
        pair: Vec<TemplatePiece>,
        special_tokens: HashMap<String, Vec<u32>>,
    },
    Bert {
        cls_id: u32,
        sep_id: u32,
    },
}

impl PostProcessorSpec {
    fn from_raw(value: serde_json::Value) -> Result<Self, String> {
        let typ = value
            .get("type")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| "post_processor missing type field".to_owned())?;
        match typ {
            "TemplateProcessing" => {
                #[derive(Deserialize)]
                struct RawSpecial {
                    ids: Vec<u32>,
                }
                #[derive(Deserialize)]
                enum RawPiece {
                    SpecialToken { id: String, type_id: u32 },
                    Sequence { id: String, type_id: u32 },
                }
                #[derive(Deserialize)]
                struct RawTemplate {
                    single: Vec<RawPiece>,
                    pair: Vec<RawPiece>,
                    special_tokens: HashMap<String, RawSpecial>,
                }
                let raw: RawTemplate = serde_json::from_value(value)
                    .map_err(|err| format!("invalid TemplateProcessing: {err}"))?;
                let parse_pieces = |pieces: Vec<RawPiece>| -> Result<Vec<TemplatePiece>, String> {
                    pieces
                        .into_iter()
                        .map(|piece| match piece {
                            RawPiece::SpecialToken { id, type_id } => {
                                Ok(TemplatePiece::SpecialToken { id, type_id })
                            }
                            RawPiece::Sequence { id, type_id } => match id.as_str() {
                                "A" => Ok(TemplatePiece::SequenceA { type_id }),
                                "B" => Ok(TemplatePiece::SequenceB { type_id }),
                                other => Err(format!("unknown template sequence id {other:?}")),
                            },
                        })
                        .collect()
                };
                let special_tokens = raw
                    .special_tokens
                    .into_iter()
                    .map(|(key, val)| (key, val.ids))
                    .collect();
                Ok(Self::Template {
                    single: parse_pieces(raw.single)?,
                    pair: parse_pieces(raw.pair)?,
                    special_tokens,
                })
            }
            "BertProcessing" => {
                #[derive(Deserialize)]
                struct RawBertProc {
                    sep: (String, u32),
                    cls: (String, u32),
                }
                let raw: RawBertProc = serde_json::from_value(value)
                    .map_err(|err| format!("invalid BertProcessing: {err}"))?;
                Ok(Self::Bert {
                    cls_id: raw.cls.1,
                    sep_id: raw.sep.1,
                })
            }
            other => Err(format!(
                "unsupported post_processor type in native-runtime: {other}"
            )),
        }
    }

    fn added_tokens(&self, is_pair: bool) -> usize {
        match self {
            Self::Template {
                single,
                pair,
                special_tokens,
            } => {
                let template = if is_pair { pair } else { single };
                template
                    .iter()
                    .filter_map(|piece| match piece {
                        TemplatePiece::SpecialToken { id, .. } => {
                            special_tokens.get(id).map(Vec::len)
                        }
                        _ => None,
                    })
                    .sum()
            }
            Self::Bert { .. } => {
                if is_pair {
                    3
                } else {
                    2
                }
            }
        }
    }

    fn process(
        &self,
        seq_a: &[u32],
        seq_b: Option<&[u32]>,
    ) -> Result<(Vec<u32>, Vec<u32>), String> {
        match self {
            Self::Template {
                single,
                pair,
                special_tokens,
            } => {
                let template = if seq_b.is_some() { pair } else { single };
                let mut ids = Vec::with_capacity(seq_a.len() + seq_b.map_or(0, <[u32]>::len) + 4);
                let mut type_ids = Vec::with_capacity(ids.capacity());
                for piece in template {
                    match piece {
                        TemplatePiece::SpecialToken { id, type_id } => {
                            let spec_ids = special_tokens.get(id).ok_or_else(|| {
                                format!("missing special token {id:?} in template")
                            })?;
                            ids.extend_from_slice(spec_ids);
                            type_ids.resize(ids.len(), *type_id);
                        }
                        TemplatePiece::SequenceA { type_id } => {
                            ids.extend_from_slice(seq_a);
                            type_ids.resize(ids.len(), *type_id);
                        }
                        TemplatePiece::SequenceB { type_id } => {
                            if let Some(b) = seq_b {
                                ids.extend_from_slice(b);
                                type_ids.resize(ids.len(), *type_id);
                            }
                        }
                    }
                }
                Ok((ids, type_ids))
            }
            Self::Bert { cls_id, sep_id } => {
                let mut ids = Vec::with_capacity(seq_a.len() + seq_b.map_or(0, <[u32]>::len) + 3);
                let mut type_ids = Vec::with_capacity(ids.capacity());
                ids.push(*cls_id);
                type_ids.push(0);
                ids.extend_from_slice(seq_a);
                type_ids.resize(ids.len(), 0);
                ids.push(*sep_id);
                type_ids.push(0);
                if let Some(b) = seq_b {
                    ids.extend_from_slice(b);
                    type_ids.resize(ids.len(), 1);
                    ids.push(*sep_id);
                    type_ids.push(1);
                }
                Ok((ids, type_ids))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_bert_json() -> String {
        serde_json::json!({
            "version": "1.0",
            "truncation": {
                "max_length": 16,
                "strategy": "LongestFirst",
                "stride": 0
            },
            "padding": {
                "strategy": { "Fixed": 12 },
                "direction": "Right",
                "pad_to_multiple_of": null,
                "pad_id": 0,
                "pad_type_id": 0,
                "pad_token": "[PAD]"
            },
            "added_tokens": [
                {"id": 0, "special": true, "content": "[PAD]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false},
                {"id": 100, "special": true, "content": "[UNK]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false},
                {"id": 101, "special": true, "content": "[CLS]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false},
                {"id": 102, "special": true, "content": "[SEP]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false},
                {"id": 103, "special": true, "content": "[MASK]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false}
            ],
            "normalizer": {
                "type": "BertNormalizer",
                "clean_text": true,
                "handle_chinese_chars": true,
                "strip_accents": null,
                "lowercase": true
            },
            "pre_tokenizer": {
                "type": "BertPreTokenizer"
            },
            "post_processor": {
                "type": "TemplateProcessing",
                "single": [
                    {"SpecialToken": {"id": "[CLS]", "type_id": 0}},
                    {"Sequence": {"id": "A", "type_id": 0}},
                    {"SpecialToken": {"id": "[SEP]", "type_id": 0}}
                ],
                "pair": [
                    {"SpecialToken": {"id": "[CLS]", "type_id": 0}},
                    {"Sequence": {"id": "A", "type_id": 0}},
                    {"SpecialToken": {"id": "[SEP]", "type_id": 0}},
                    {"Sequence": {"id": "B", "type_id": 1}},
                    {"SpecialToken": {"id": "[SEP]", "type_id": 1}}
                ],
                "special_tokens": {
                    "[CLS]": {"id": "[CLS]", "ids": [101], "tokens": ["[CLS]"]},
                    "[SEP]": {"id": "[SEP]", "ids": [102], "tokens": ["[SEP]"]}
                }
            },
            "model": {
                "type": "WordPiece",
                "unk_token": "[UNK]",
                "continuing_subword_prefix": "##",
                "max_input_chars_per_word": 12,
                "vocab": {
                    "[PAD]": 0,
                    "[UNK]": 100,
                    "[CLS]": 101,
                    "[SEP]": 102,
                    "[MASK]": 103,
                    "cafe": 200,
                    "rust": 201,
                    "##ing": 202,
                    "!": 203,
                    "?": 204,
                    "中": 205,
                    "文": 206,
                    "hello": 207,
                    "world": 208,
                    "search": 209,
                    "##er": 210
                }
            }
        })
        .to_string()
    }

    #[test]
    fn wordpiece_matches_hf_tokenizers_bit_for_bit_single_and_pair() {
        let json = synthetic_bert_json();
        let mut native = NativeTokenizer::from_str_json(&json).unwrap();
        let mut reference = tokenizers::Tokenizer::from_bytes(json.as_bytes()).unwrap();

        for disable_padding in [false, true] {
            if disable_padding {
                native.with_padding(None);
                reference.with_padding(None);
            }
            for max_len in [8_usize, 16] {
                native
                    .with_truncation(Some(TruncationParams {
                        max_length: max_len,
                        ..Default::default()
                    }))
                    .unwrap();
                reference
                    .with_truncation(Some(tokenizers::TruncationParams {
                        max_length: max_len,
                        ..Default::default()
                    }))
                    .unwrap();

                let single_cases = [
                    "",
                    "Café! RUSTING? 中文",
                    "hello\t\n\r\0\u{fffd}world [MASK] searcher",
                    "supercalifragilisticexpialidocious hello",
                    "rusting rusting rusting rusting rusting rusting rusting rusting",
                ];
                for text in single_cases {
                    let obs = native.encode(text, true).unwrap();
                    let exp = reference.encode(text, true).unwrap();
                    assert_eq!(
                        obs.get_ids(),
                        exp.get_ids(),
                        "single ids mismatch for {text:?} (pad={disable_padding}, max_len={max_len})"
                    );
                    assert_eq!(
                        obs.get_type_ids(),
                        exp.get_type_ids(),
                        "single type_ids mismatch for {text:?}"
                    );
                }

                let pair_cases = [
                    ("hello world", "Café! 中文 searcher"),
                    (
                        "rusting rusting rusting rusting rusting",
                        "hello world searcher rusting",
                    ),
                    ("", "hello"),
                    ("rusting", ""),
                ];
                for (q, d) in pair_cases {
                    let obs = native.encode((q, d), true).unwrap();
                    let exp = reference.encode((q, d), true).unwrap();
                    assert_eq!(
                        obs.get_ids(),
                        exp.get_ids(),
                        "pair ids mismatch for ({q:?}, {d:?}) (pad={disable_padding}, max_len={max_len})"
                    );
                    assert_eq!(
                        obs.get_type_ids(),
                        exp.get_type_ids(),
                        "pair type_ids mismatch for ({q:?}, {d:?})"
                    );
                }
            }
        }
    }

    #[test]
    fn unigram_matches_hf_tokenizers_bit_for_bit() {
        let json = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {"id": 0, "special": true, "content": "<s>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false},
                {"id": 1, "special": true, "content": "<pad>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false},
                {"id": 2, "special": true, "content": "</s>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false},
                {"id": 3, "special": true, "content": "<unk>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false},
                {"id": 9, "special": true, "content": "<mask>", "single_word": false, "lstrip": true, "rstrip": false, "normalized": false}
            ],
            "normalizer": { "type": "NFKC" },
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    { "type": "WhitespaceSplit" },
                    { "type": "Metaspace", "replacement": "\u{2581}", "add_prefix_space": true }
                ]
            },
            "post_processor": {
                "type": "TemplateProcessing",
                "single": [
                    {"SpecialToken": {"id": "<s>", "type_id": 0}},
                    {"Sequence": {"id": "A", "type_id": 0}},
                    {"SpecialToken": {"id": "</s>", "type_id": 0}}
                ],
                "pair": [
                    {"SpecialToken": {"id": "<s>", "type_id": 0}},
                    {"Sequence": {"id": "A", "type_id": 0}},
                    {"SpecialToken": {"id": "</s>", "type_id": 0}},
                    {"SpecialToken": {"id": "</s>", "type_id": 0}},
                    {"Sequence": {"id": "B", "type_id": 0}},
                    {"SpecialToken": {"id": "</s>", "type_id": 0}}
                ],
                "special_tokens": {
                    "<s>": {"id": "<s>", "ids": [0], "tokens": ["<s>"]},
                    "</s>": {"id": "</s>", "ids": [2], "tokens": ["</s>"]}
                }
            },
            "model": {
                "type": "Unigram",
                "unk_id": 3,
                "vocab": [
                    ["<s>", 0.0],
                    ["<pad>", 0.0],
                    ["</s>", 0.0],
                    ["<unk>", 0.0],
                    ["\u{2581}", -2.5],
                    ["\u{2581}ab", -1.0],
                    ["a", -2.0],
                    ["b", -2.0],
                    ["c", -2.0]
                ]
            }
        })
        .to_string();

        let native = NativeTokenizer::from_str_json(&json).unwrap();
        let reference = tokenizers::Tokenizer::from_bytes(json.as_bytes()).unwrap();
        for text in ["", "ab", "ab c", "ab xyz c", "ab   <mask> c"] {
            let obs = native.encode(text, true).unwrap();
            let exp = reference.encode(text, true).unwrap();
            assert_eq!(
                obs.get_ids(),
                exp.get_ids(),
                "unigram mismatch for {text:?}"
            );
            assert_eq!(obs.get_type_ids(), exp.get_type_ids());
        }
    }

    #[test]
    #[ignore = "requires MINILM_FIXTURE_DIR, FRANKENSEARCH_RERANK_MODEL_DIR, and/or MULTILINGUAL_MINILM_FIXTURE_DIR"]
    fn real_model_tokenizers_match_hf_tokenizers_bit_for_bit() {
        let mut checked = 0_usize;
        for (var, max_length) in [
            ("MINILM_FIXTURE_DIR", 256_usize),
            ("FRANKENSEARCH_RERANK_MODEL_DIR", 512_usize),
            ("MULTILINGUAL_MINILM_FIXTURE_DIR", 512_usize),
        ] {
            let Some(dir) = std::env::var_os(var) else {
                continue;
            };
            let path = Path::new(&dir).join("tokenizer.json");
            let mut native = NativeTokenizer::from_file(&path).unwrap();
            let mut reference = tokenizers::Tokenizer::from_file(&path).unwrap();
            native.with_padding(None);
            reference.with_padding(None);
            native
                .with_truncation(Some(TruncationParams {
                    max_length,
                    ..Default::default()
                }))
                .unwrap();
            reference
                .with_truncation(Some(tokenizers::TruncationParams {
                    max_length,
                    ..Default::default()
                }))
                .unwrap();

            for text in frankensearch_embed::model_manifest::MODEL_CONFORMANCE_TEXTS_V1 {
                let obs = native.encode(text, true).unwrap();
                let exp = reference.encode(text, true).unwrap();
                assert_eq!(obs.get_ids(), exp.get_ids(), "{var}: {text:?}");
                assert_eq!(obs.get_type_ids(), exp.get_type_ids(), "{var}: {text:?}");
                eprintln!("{var} single text={text:?} ids={:?}", exp.get_ids());
            }
            for (q, d) in [
                (
                    "how to fix a failing release workflow",
                    "the release pipeline builds cross platform binaries and uploads them to github",
                ),
                (
                    "how to fix a failing release workflow",
                    "bananas are a good source of potassium and taste sweet",
                ),
                (
                    "what is the capital of france",
                    "paris is the capital and most populous city of france",
                ),
                (
                    "rust memory safety",
                    "the borrow checker enforces ownership rules at compile time",
                ),
                (
                    "Café résumé naïve 中文",
                    "Rust borrow checker — zero-cost abstractions!",
                ),
            ] {
                let obs = native.encode((q, d), true).unwrap();
                let exp = reference.encode((q, d), true).unwrap();
                assert_eq!(obs.get_ids(), exp.get_ids(), "{var} pair ({q:?}, {d:?})");
                assert_eq!(obs.get_type_ids(), exp.get_type_ids(), "{var} pair");
                eprintln!(
                    "{var} pair q={q:?} ids={:?} type_ids={:?}",
                    exp.get_ids(),
                    exp.get_type_ids()
                );
            }
            checked += 1;
        }
        assert!(
            checked > 0,
            "set MINILM_FIXTURE_DIR, FRANKENSEARCH_RERANK_MODEL_DIR, or MULTILINGUAL_MINILM_FIXTURE_DIR"
        );
    }
}
