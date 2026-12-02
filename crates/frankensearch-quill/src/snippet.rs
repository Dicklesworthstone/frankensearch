//! Native snippet generation over already-analyzed query terms.
//!
//! The kernel deliberately mirrors the pinned Tantivy 0.26.1 behavior used by
//! the incumbent lexical engine: token offsets are byte offsets, fragment
//! scores sum one document-frequency weight per matching token occurrence, and
//! equal-score fragments prefer the earliest (then shortest) window. Source
//! text is escaped before trusted caller-configured highlight tags are added.
//!
//! Retrieving the source text is intentionally outside this module. Some Quill
//! schemas retain content in `STOREDMETA`; others require their host to supply
//! canonical source bytes. The E7 integration layer owns that distinction.

use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::convert::Infallible;
use std::ops::Range;

use crate::grimoire::MAX_TERM_BYTES;
use crate::schema::Analyzer;
use crate::scribe::{
    ANALYSIS_CHECKPOINT_BYTES, AnalyzedTokenRef, CassAnalyzer, FrankensearchTokenizer,
    analysis_checkpoint,
};

/// Incumbent `search_with_snippets` window default.
pub const DEFAULT_SNIPPET_MAX_CHARS: usize = 200;

/// Rendering controls for native snippet generation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SnippetConfig {
    /// Maximum token-fragment byte span.
    ///
    /// The name preserves the incumbent API, but the pinned behavior compares
    /// tokenizer byte offsets. A single token may exceed this value because
    /// fragment boundaries never split a token.
    pub max_chars: usize,
    /// Trusted markup inserted immediately before a highlighted range.
    pub highlight_prefix: String,
    /// Trusted markup inserted immediately after a highlighted range.
    pub highlight_postfix: String,
}

impl Default for SnippetConfig {
    fn default() -> Self {
        Self {
            max_chars: DEFAULT_SNIPPET_MAX_CHARS,
            highlight_prefix: "<b>".to_owned(),
            highlight_postfix: "</b>".to_owned(),
        }
    }
}

/// One already-analyzed query term used to score and highlight snippets.
///
/// Callers supply terms after query analysis and expansion. The document
/// frequency is the snapshot-wide frequency for the same field; it produces
/// the incumbent weight `1 / (1 + document_frequency)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SnippetTerm {
    /// Normalized term text emitted by the field analyzer.
    pub text: String,
    /// Snapshot-wide document frequency for this field and term.
    pub document_frequency: u64,
}

impl SnippetTerm {
    /// Construct one post-analysis snippet term.
    pub fn new(text: impl Into<String>, document_frequency: u64) -> Self {
        Self {
            text: text.into(),
            document_frequency,
        }
    }
}

#[derive(Debug, Clone)]
enum BuiltInAnalyzer {
    FrankensearchDefault(FrankensearchTokenizer),
    FrankensearchCjkBigrams(FrankensearchTokenizer),
    CassHyphenNormalize(CassAnalyzer),
    CassPrefixNormalize(CassAnalyzer),
}

impl BuiltInAnalyzer {
    fn new(kind: Analyzer) -> Self {
        match kind {
            Analyzer::FrankensearchDefault => {
                Self::FrankensearchDefault(FrankensearchTokenizer::default())
            }
            Analyzer::FrankensearchCjkBigrams => {
                Self::FrankensearchCjkBigrams(FrankensearchTokenizer::default())
            }
            Analyzer::CassHyphenNormalize => Self::CassHyphenNormalize(CassAnalyzer::default()),
            Analyzer::CassPrefixNormalize => Self::CassPrefixNormalize(CassAnalyzer::default()),
        }
    }

    fn analyze_with_checkpoint<E>(
        &mut self,
        text: &str,
        checkpoint: &impl Fn() -> Result<(), E>,
        sink: &mut dyn for<'token> FnMut(AnalyzedTokenRef<'token>) -> Result<(), E>,
    ) -> Result<(), E> {
        match self {
            Self::FrankensearchDefault(analyzer) => analyzer.analyze_borrowed_with_checkpoint(
                Analyzer::FrankensearchDefault,
                text,
                checkpoint,
                sink,
            ),
            Self::FrankensearchCjkBigrams(analyzer) => analyzer.analyze_borrowed_with_checkpoint(
                Analyzer::FrankensearchCjkBigrams,
                text,
                checkpoint,
                sink,
            ),
            Self::CassHyphenNormalize(analyzer) => analyzer.analyze_borrowed_with_checkpoint(
                Analyzer::CassHyphenNormalize,
                text,
                checkpoint,
                sink,
            ),
            Self::CassPrefixNormalize(analyzer) => analyzer.analyze_borrowed_with_checkpoint(
                Analyzer::CassPrefixNormalize,
                text,
                checkpoint,
                sink,
            ),
        }
    }
}

/// Reusable analyzer-driven snippet generator for one compiled query.
///
/// Construction owns and deduplicates the post-analysis terms once. The same
/// generator can then render every winning document without rebuilding the
/// term map or leaking analyzer state across documents.
#[derive(Debug, Clone)]
pub struct SnippetGenerator {
    analyzer: BuiltInAnalyzer,
    term_weights: BTreeMap<String, f32>,
    config: SnippetConfig,
}

impl SnippetGenerator {
    /// Compile a generator from post-analysis terms and their document counts.
    ///
    /// Empty terms and terms absent from the snapshot (`document_frequency ==
    /// 0`) are ignored, matching the incumbent query-term extraction path.
    /// Duplicate term text is retained once with its greatest valid weight.
    #[must_use]
    pub fn new(
        analyzer: Analyzer,
        terms: impl IntoIterator<Item = SnippetTerm>,
        config: SnippetConfig,
    ) -> Self {
        let mut term_weights = BTreeMap::<String, f32>::new();
        for term in terms {
            if term.text.is_empty() || term.document_frequency == 0 {
                continue;
            }
            let weight = 1.0 / (1.0 + term.document_frequency as f32);
            term_weights
                .entry(term.text)
                .and_modify(|current| *current = current.max(weight))
                .or_insert(weight);
        }
        Self {
            analyzer: BuiltInAnalyzer::new(analyzer),
            term_weights,
            config,
        }
    }

    /// Generate an oracle-compatible highlighted snippet.
    ///
    /// Returns `None` when the source is empty or none of the supplied terms
    /// occurs in the source field. This is the behavior used by the incumbent
    /// `search_with_snippets` wrapper.
    pub fn snippet(&mut self, source: &str) -> Option<String> {
        infallible(self.snippet_with_checkpoint(source, &|| Ok::<(), Infallible>(())))
    }

    /// Generate a highlighted snippet, falling back to an escaped prefix.
    ///
    /// This explicit variant serves preview callers that want useful text when
    /// a document matched another field. Keeping the fallback out of
    /// [`Self::snippet`] preserves exact incumbent search behavior.
    pub fn snippet_or_prefix(&mut self, source: &str) -> Option<String> {
        infallible(self.snippet_or_prefix_with_checkpoint(source, &|| Ok::<(), Infallible>(())))
    }

    /// Request-scoped generation shares the exact standalone snippet kernel.
    /// A failed checkpoint drops every partially selected or rendered fragment.
    pub(crate) fn snippet_with_checkpoint<E>(
        &mut self,
        source: &str,
        checkpoint: &impl Fn() -> Result<(), E>,
    ) -> Result<Option<String>, E> {
        self.generate_with_checkpoint(source, MissingMatch::None, checkpoint)
    }

    pub(crate) fn snippet_or_prefix_with_checkpoint<E>(
        &mut self,
        source: &str,
        checkpoint: &impl Fn() -> Result<(), E>,
    ) -> Result<Option<String>, E> {
        self.generate_with_checkpoint(source, MissingMatch::Prefix, checkpoint)
    }

    fn generate_with_checkpoint<E>(
        &mut self,
        source: &str,
        missing_match: MissingMatch,
        checkpoint: &impl Fn() -> Result<(), E>,
    ) -> Result<Option<String>, E> {
        let source = trim_with_checkpoint(source, checkpoint)?;
        if source.is_empty() {
            return Ok(None);
        }

        let (best, fallback_stop) = self.best_fragment_with_checkpoint(source, checkpoint)?;
        let max_chars = self.config.max_chars;
        if let Some(fragment) = best {
            return render_fragment(source, &fragment, &self.config, checkpoint).map(Some);
        }
        if missing_match == MissingMatch::None {
            return Ok(None);
        }

        let stop = if source.len() <= max_chars {
            source.len()
        } else if fallback_stop == 0 {
            prefix_char_boundary(source, max_chars)
        } else {
            fallback_stop
        };
        if stop == 0 {
            return Ok(None);
        }
        let mut escaped = String::new();
        push_escaped_html(&mut escaped, &source[..stop], checkpoint)?;
        checkpoint()?;
        Ok(Some(escaped))
    }

    /// Select a plain source slice for consumers that handle their own escaping.
    /// Keep short bodies intact and use the original prefix if no body term matches.
    #[cfg(test)]
    fn plain_excerpt<'s>(&mut self, source: &'s str, char_limit: usize) -> &'s str {
        infallible(
            self.plain_excerpt_with_checkpoint(source, char_limit, &|| Ok::<(), Infallible>(())),
        )
    }

    pub(crate) fn plain_excerpt_with_checkpoint<'s, E>(
        &mut self,
        source: &'s str,
        char_limit: usize,
        checkpoint: &impl Fn() -> Result<(), E>,
    ) -> Result<&'s str, E> {
        checkpoint()?;
        let fits = source.len() <= char_limit
            || (source.len() <= char_limit.saturating_mul(4)
                && prefix_chars_with_checkpoint(source, char_limit, checkpoint)? == source.len());
        let selected = if fits || char_limit == 0 || self.term_weights.is_empty() {
            source
        } else {
            // Preserve the existing source window while polling within it.
            const SCAN_BYTES: usize = 64 * 1024;
            let trimmed = trim_with_checkpoint(
                &source[..prefix_char_boundary(source, SCAN_BYTES)],
                checkpoint,
            )?;
            self.best_fragment_with_checkpoint(trimmed, checkpoint)?
                .0
                .map_or(source, |fragment| {
                    &trimmed[fragment.start_offset..fragment.stop_offset]
                })
        };
        let end = prefix_chars_with_checkpoint(selected, char_limit, checkpoint)?;
        checkpoint()?;
        Ok(&selected[..end])
    }

    fn best_fragment_with_checkpoint<E>(
        &mut self,
        source: &str,
        checkpoint: &impl Fn() -> Result<(), E>,
    ) -> Result<(Option<FragmentCandidate>, usize), E> {
        let mut current = FragmentCandidate::new(0);
        let mut best = None;
        let mut fallback_stop = 0;
        let max_chars = self.config.max_chars;
        let term_weights = &self.term_weights;

        self.analyzer
            .analyze_with_checkpoint(source, checkpoint, &mut |token| {
                debug_assert!(token.offset_from <= token.offset_to);
                debug_assert!(source.is_char_boundary(token.offset_from));
                debug_assert!(source.is_char_boundary(token.offset_to));

                if token.offset_to <= max_chars {
                    fallback_stop = token.offset_to;
                }
                if token.offset_to.saturating_sub(current.start_offset) > max_chars {
                    let completed =
                        std::mem::replace(&mut current, FragmentCandidate::new(token.offset_from));
                    retain_better_candidate(&mut best, completed);
                }
                current.add_token(token, term_weights, token.text.len() <= MAX_TERM_BYTES);
                Ok(())
            })?;
        retain_better_candidate(&mut best, current);
        Ok((best, fallback_stop))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MissingMatch {
    None,
    Prefix,
}

#[derive(Debug)]
struct FragmentCandidate {
    score: f32,
    start_offset: usize,
    stop_offset: usize,
    highlighted: Vec<Range<usize>>,
}

impl FragmentCandidate {
    fn new(start_offset: usize) -> Self {
        Self {
            score: 0.0,
            start_offset,
            stop_offset: start_offset,
            highlighted: Vec::new(),
        }
    }

    fn add_token(
        &mut self,
        token: AnalyzedTokenRef<'_>,
        terms: &BTreeMap<String, f32>,
        score_eligible: bool,
    ) {
        self.stop_offset = token.offset_to;
        if score_eligible && let Some(score) = terms.get(token.text) {
            self.score += score;
            self.highlighted.push(token.offset_from..token.offset_to);
        }
    }
}

fn retain_better_candidate(best: &mut Option<FragmentCandidate>, candidate: FragmentCandidate) {
    if candidate.score <= 0.0 {
        return;
    }
    if best
        .as_ref()
        .is_none_or(|current| compare_candidates(&candidate, current) == Ordering::Greater)
    {
        *best = Some(candidate);
    }
}

fn compare_candidates(left: &FragmentCandidate, right: &FragmentCandidate) -> Ordering {
    left.score
        .total_cmp(&right.score)
        .then_with(|| right.start_offset.cmp(&left.start_offset))
        .then_with(|| right.stop_offset.cmp(&left.stop_offset))
}

fn render_fragment<E>(
    source: &str,
    fragment: &FragmentCandidate,
    config: &SnippetConfig,
    checkpoint: &impl Fn() -> Result<(), E>,
) -> Result<String, E> {
    checkpoint()?;
    let text = &source[fragment.start_offset..fragment.stop_offset];
    let relative = fragment
        .highlighted
        .iter()
        .map(|range| range.start - fragment.start_offset..range.end - fragment.start_offset);
    let highlighted = collapse_overlapping_ranges(relative);
    let mut output = String::new();
    let mut cursor = 0;
    for range in highlighted {
        checkpoint()?;
        let (start, end) = (range.start, range.end);
        push_escaped_html(&mut output, &text[cursor..start], checkpoint)?;
        output.push_str(&config.highlight_prefix);
        push_escaped_html(&mut output, &text[start..end], checkpoint)?;
        output.push_str(&config.highlight_postfix);
        cursor = end;
    }
    push_escaped_html(&mut output, &text[cursor..], checkpoint)?;
    checkpoint()?;
    Ok(output)
}

fn collapse_overlapping_ranges(
    ranges: impl IntoIterator<Item = Range<usize>>,
) -> Vec<Range<usize>> {
    let mut ranges = ranges.into_iter().collect::<Vec<_>>();
    ranges.sort_unstable_by_key(|range| (range.start, range.end));
    ranges.dedup();

    let mut collapsed = Vec::<Range<usize>>::with_capacity(ranges.len());
    for range in ranges {
        if let Some(last) = collapsed.last_mut()
            && last.end > range.start
        {
            last.end = last.end.max(range.end);
        } else {
            collapsed.push(range);
        }
    }
    collapsed
}

fn prefix_char_boundary(text: &str, max_bytes: usize) -> usize {
    let mut boundary = max_bytes.min(text.len());
    while !text.is_char_boundary(boundary) {
        boundary -= 1;
    }
    boundary
}

fn push_escaped_html<E>(
    output: &mut String,
    text: &str,
    checkpoint: &impl Fn() -> Result<(), E>,
) -> Result<(), E> {
    let mut next_checkpoint = ANALYSIS_CHECKPOINT_BYTES;
    for (offset, character) in text.char_indices() {
        analysis_checkpoint(offset, &mut next_checkpoint, checkpoint)?;
        match character {
            '"' => output.push_str("&quot;"),
            '&' => output.push_str("&amp;"),
            '\'' => output.push_str("&#x27;"),
            '<' => output.push_str("&lt;"),
            '>' => output.push_str("&gt;"),
            _ => output.push(character),
        }
    }
    Ok(())
}

fn infallible<T>(result: Result<T, Infallible>) -> T {
    match result {
        Ok(value) => value,
        Err(never) => match never {},
    }
}

fn trim_with_checkpoint<'s, E>(
    source: &'s str,
    checkpoint: &impl Fn() -> Result<(), E>,
) -> Result<&'s str, E> {
    checkpoint()?;
    let mut start = 0;
    let mut next_checkpoint = ANALYSIS_CHECKPOINT_BYTES;
    for (offset, character) in source.char_indices() {
        analysis_checkpoint(offset, &mut next_checkpoint, checkpoint)?;
        if !character.is_whitespace() {
            break;
        }
        start = offset + character.len_utf8();
    }
    let mut end = source.len();
    let mut next_checkpoint = ANALYSIS_CHECKPOINT_BYTES;
    for (offset, character) in source[start..].char_indices().rev() {
        analysis_checkpoint(
            source.len() - start - offset,
            &mut next_checkpoint,
            checkpoint,
        )?;
        if !character.is_whitespace() {
            break;
        }
        end = start + offset;
    }
    Ok(&source[start..end])
}

fn prefix_chars_with_checkpoint<E>(
    source: &str,
    char_limit: usize,
    checkpoint: &impl Fn() -> Result<(), E>,
) -> Result<usize, E> {
    let mut next_checkpoint = ANALYSIS_CHECKPOINT_BYTES;
    for (ordinal, (offset, _)) in source.char_indices().enumerate() {
        analysis_checkpoint(offset, &mut next_checkpoint, checkpoint)?;
        if ordinal == char_limit {
            return Ok(offset);
        }
    }
    Ok(source.len())
}

#[cfg(test)]
mod tests {
    use super::{
        DEFAULT_SNIPPET_MAX_CHARS, FragmentCandidate, SnippetConfig, SnippetGenerator, SnippetTerm,
        collapse_overlapping_ranges, compare_candidates,
    };
    use crate::schema::Analyzer;
    #[cfg(feature = "tantivy-oracle")]
    use frankensearch_core::{IndexableDocument, LexicalWrite};
    #[cfg(feature = "tantivy-oracle")]
    use frankensearch_lexical::{SnippetConfig as OracleSnippetConfig, TantivyIndex};
    #[cfg(feature = "tantivy-oracle")]
    use std::collections::BTreeMap;

    fn terms(entries: &[(&str, u64)]) -> Vec<SnippetTerm> {
        entries
            .iter()
            .map(|(text, frequency)| SnippetTerm::new(*text, *frequency))
            .collect()
    }

    fn generator(
        analyzer: Analyzer,
        entries: &[(&str, u64)],
        max_chars: usize,
    ) -> SnippetGenerator {
        SnippetGenerator::new(
            analyzer,
            terms(entries),
            SnippetConfig {
                max_chars,
                ..SnippetConfig::default()
            },
        )
    }

    #[test]
    fn config_defaults_match_incumbent_api() {
        let config = SnippetConfig::default();
        assert_eq!(config.max_chars, DEFAULT_SNIPPET_MAX_CHARS);
        assert_eq!(config.highlight_prefix, "<b>");
        assert_eq!(config.highlight_postfix, "</b>");
    }

    #[test]
    fn unicode_window_uses_valid_token_byte_offsets() {
        let mut generator = generator(Analyzer::FrankensearchDefault, &[("éé", 1)], 6);
        assert_eq!(generator.snippet("éé alpha").as_deref(), Some("<b>éé</b>"));
    }

    #[test]
    fn plain_excerpts_preserve_source_and_bound_uninterrupted_analysis() {
        let mut generator = generator(Analyzer::FrankensearchDefault, &[("needle", 1)], 32);
        let prefix = "🦀".repeat(40);
        let source = format!("{prefix} code <needle> & text, end");
        assert_eq!(
            generator.plain_excerpt(&source, 32),
            "code <needle> & text, end"
        );
        assert_eq!(generator.plain_excerpt(&prefix, 3), "🦀🦀🦀");
        assert_eq!(generator.plain_excerpt(&source, 0), "");
        let short = "🦀🦀🦀🦀🦀 <needle>.";
        assert_eq!(generator.plain_excerpt(short, short.chars().count()), short);
        let distant = format!("{}needle", "pad ".repeat(17_000));
        assert_eq!(generator.plain_excerpt(&distant, 12), "pad pad pad ");
    }

    #[test]
    fn document_frequency_weights_choose_the_rare_term_window() {
        let mut generator = generator(
            Analyzer::FrankensearchDefault,
            &[("common", 2), ("rust", 1)],
            12,
        );
        assert_eq!(
            generator.snippet("common alpha beta gamma rust").as_deref(),
            Some("<b>rust</b>")
        );
    }

    #[test]
    fn repeated_occurrences_each_contribute_to_fragment_score() {
        let mut generator = generator(
            Analyzer::FrankensearchDefault,
            &[("rare", 1), ("common", 3)],
            20,
        );
        assert_eq!(
            generator
                .snippet("rare xxxxxxxxxxxxxxxxxxxxxxxxxxxxxx common common common")
                .as_deref(),
            Some("<b>common</b> <b>common</b> <b>common</b>")
        );
    }

    #[test]
    fn candidate_ties_prefer_earlier_then_shorter_windows() {
        let earlier = FragmentCandidate {
            score: 1.0,
            start_offset: 2,
            stop_offset: 12,
            highlighted: Vec::new(),
        };
        let later = FragmentCandidate {
            score: 1.0,
            start_offset: 3,
            stop_offset: 8,
            highlighted: Vec::new(),
        };
        assert!(compare_candidates(&earlier, &later).is_gt());

        let shorter = FragmentCandidate {
            score: 1.0,
            start_offset: 2,
            stop_offset: 9,
            highlighted: Vec::new(),
        };
        assert!(compare_candidates(&shorter, &earlier).is_gt());
    }

    #[test]
    fn overlap_collapses_but_adjacency_remains_separate() {
        assert_eq!(
            collapse_overlapping_ranges([0..4, 0..4, 2..6, 6..8]),
            vec![0..6, 6..8]
        );
    }

    #[test]
    fn cass_same_span_alternatives_render_one_highlight() {
        let mut generator = generator(
            Analyzer::CassHyphenNormalize,
            &[("error-handling", 1), ("error", 1), ("handling", 1)],
            200,
        );
        assert_eq!(
            generator.snippet("error-handling").as_deref(),
            Some("<b>error-handling</b>")
        );
    }

    #[test]
    fn source_is_minimally_escaped_and_custom_tags_are_verbatim() {
        let config = SnippetConfig {
            max_chars: 200,
            highlight_prefix: "<em>".to_owned(),
            highlight_postfix: "</em>".to_owned(),
        };
        let mut generator = SnippetGenerator::new(
            Analyzer::FrankensearchDefault,
            terms(&[
                ("rust", 1),
                ("café", 1),
                ("quote", 1),
                ("single", 1),
                ("end", 1),
            ]),
            config,
        );
        assert_eq!(
            generator
                .snippet("Rust & <tag> café \"quote\" 'single' end")
                .as_deref(),
            Some(
                "<em>Rust</em> &amp; &lt;tag&gt; <em>café</em> &quot;<em>quote</em>&quot; &#x27;<em>single</em>&#x27; <em>end</em>"
            )
        );
    }

    #[test]
    fn exact_mode_and_explicit_prefix_fallback_remain_distinct() {
        let mut missing_generator = generator(Analyzer::FrankensearchDefault, &[("missing", 1)], 6);
        assert_eq!(missing_generator.snippet("alpha beta gamma"), None);
        assert_eq!(
            missing_generator
                .snippet_or_prefix("alpha beta gamma")
                .as_deref(),
            Some("alpha")
        );

        assert_eq!(missing_generator.snippet(" <&> "), None);
        assert_eq!(
            missing_generator.snippet_or_prefix(" <&> ").as_deref(),
            Some("&lt;&amp;&gt;")
        );
        let mut whole_prefix = generator(Analyzer::FrankensearchDefault, &[("missing", 1)], 7);
        assert_eq!(
            whole_prefix.snippet_or_prefix("(alpha)").as_deref(),
            Some("(alpha)")
        );
        assert_eq!(missing_generator.snippet_or_prefix("   "), None);
    }

    #[cfg(feature = "tantivy-oracle")]
    #[test]
    fn oversized_nonmatch_still_advances_oracle_fragment_geometry() {
        use frankensearch_lexical::tantivy_crate::{
            schema::Field, snippet::SnippetGenerator as TantivySnippetGenerator,
        };

        let source = format!("hit {}", "x".repeat(crate::grimoire::MAX_TERM_BYTES + 1));
        let max_chars = source.len();
        let oracle = TantivySnippetGenerator::new(
            BTreeMap::from([("hit".to_owned(), 0.5)]),
            frankensearch_lexical::default_tokenizer_for_bench(),
            Field::from_field_id(0),
            max_chars,
        );
        let oracle_html = oracle.snippet(&source).to_html();

        let mut native = generator(Analyzer::FrankensearchDefault, &[("hit", 1)], max_chars);
        assert_eq!(
            native.snippet(&source).as_deref(),
            Some(oracle_html.as_str())
        );
    }

    #[test]
    fn token_boundaries_win_over_zero_or_short_budgets() {
        let mut matched = generator(Analyzer::FrankensearchDefault, &[("alphabet", 1)], 0);
        assert_eq!(
            matched.snippet("alphabet").as_deref(),
            Some("<b>alphabet</b>")
        );

        let mut missing = generator(Analyzer::FrankensearchDefault, &[("missing", 1)], 3);
        assert_eq!(missing.snippet_or_prefix("éé alpha").as_deref(), Some("é"));
        let mut zero = generator(Analyzer::FrankensearchDefault, &[("missing", 1)], 0);
        assert_eq!(zero.snippet_or_prefix("alphabet"), None);
    }

    #[test]
    fn generator_reuse_does_not_leak_fragment_state() {
        let mut generator = generator(Analyzer::FrankensearchDefault, &[("rust", 1)], 8);
        assert_eq!(
            generator.snippet("rust alpha").as_deref(),
            Some("<b>rust</b>")
        );
        assert_eq!(generator.snippet("alpha beta"), None);
        assert_eq!(
            generator.snippet("gamma rust").as_deref(),
            Some("<b>rust</b>")
        );
    }

    #[test]
    fn checked_snippets_preserve_late_matches_without_truncating_source() {
        let source = format!("{} target", "X".repeat(80_000));
        for analyzer in [
            Analyzer::FrankensearchDefault,
            Analyzer::FrankensearchCjkBigrams,
            Analyzer::CassHyphenNormalize,
            Analyzer::CassPrefixNormalize,
        ] {
            let mut generator = generator(analyzer, &[("target", 1)], 200);
            let polls = std::cell::Cell::new(0);
            let snippet = generator
                .snippet_with_checkpoint(&source, &|| {
                    polls.set(polls.get() + 1);
                    Ok::<(), &'static str>(())
                })
                .expect("checked late match");
            assert_eq!(snippet.as_deref(), Some("<b>target</b>"), "{analyzer:?}");
            assert!(polls.get() > 16, "a long token must poll before emission");
        }
    }

    #[test]
    fn checked_snippets_cancel_inside_one_source_and_remain_reusable() {
        let sources = [
            format!("{} target", "X".repeat(80_000)),
            format!("{} target", "搜".repeat(30_000)),
            format!("{}target", "\u{2003}".repeat(30_000)),
            format!("target{}", "\u{2003}".repeat(30_000)),
            "! ".repeat(40_000),
            "\u{2003}".repeat(30_000),
        ];
        for analyzer in [
            Analyzer::FrankensearchDefault,
            Analyzer::FrankensearchCjkBigrams,
            Analyzer::CassHyphenNormalize,
            Analyzer::CassPrefixNormalize,
        ] {
            let mut generator = generator(analyzer, &[("target", 1)], 200);
            for source in &sources {
                let expected = generator.snippet(source);
                let polls = std::cell::Cell::new(0);
                let cancelled = generator.snippet_with_checkpoint(source, &|| {
                    let ordinal = polls.get() + 1;
                    polls.set(ordinal);
                    if ordinal == 3 {
                        Err("cancelled")
                    } else {
                        Ok(())
                    }
                });
                assert_eq!(cancelled, Err("cancelled"), "{analyzer:?}");
                assert_eq!(polls.get(), 3);
                assert_eq!(
                    generator.snippet(source),
                    expected,
                    "retry after cancellation"
                );
            }
        }
    }

    #[test]
    fn checked_snippets_discard_a_cancelled_rendered_fragment() {
        let source = "target & <tag> ".repeat(1_000);
        let mut generator = generator(
            Analyzer::FrankensearchDefault,
            &[("target", 1)],
            source.len(),
        );
        let polls = std::cell::Cell::new(0_u64);
        let expected = generator
            .snippet_with_checkpoint(&source, &|| {
                polls.set(polls.get() + 1);
                Ok::<(), &'static str>(())
            })
            .expect("complete checked render");
        assert!(
            polls.get() > 1_000,
            "the complete render visits every highlight"
        );
        let fail_at = polls.get() - 1;
        polls.set(0);
        let cancelled = generator.snippet_with_checkpoint(&source, &|| {
            let ordinal = polls.get() + 1;
            polls.set(ordinal);
            if ordinal == fail_at {
                Err("render cancelled")
            } else {
                Ok(())
            }
        });
        assert_eq!(cancelled, Err("render cancelled"));
        assert_eq!(polls.get(), fail_at);
        assert_eq!(generator.snippet(&source), expected);
    }

    #[cfg(feature = "tantivy-oracle")]
    #[test]
    fn native_output_matches_pinned_tantivy_oracle() {
        const TARGET: &str = "common alpha beta gamma rust";
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let index = TantivyIndex::in_memory().expect("create Tantivy oracle");
            index
                .index_documents(
                    &cx,
                    &[
                        IndexableDocument::new("target", TARGET),
                        IndexableDocument::new("common-only", "common elsewhere"),
                    ],
                )
                .await
                .expect("index oracle documents");
            index.commit(&cx).await.expect("commit oracle documents");

            let oracle = index
                .search_with_snippets(
                    &cx,
                    "rust common",
                    10,
                    &OracleSnippetConfig {
                        max_chars: 12,
                        highlight_prefix: "<b>".to_owned(),
                        highlight_postfix: "</b>".to_owned(),
                    },
                )
                .expect("run oracle snippet search")
                .into_iter()
                .find(|hit| hit.doc_id == "target")
                .and_then(|hit| hit.snippet)
                .expect("target oracle snippet");

            let mut native = generator(
                Analyzer::FrankensearchDefault,
                &[("common", 2), ("rust", 1)],
                12,
            );
            assert_eq!(native.snippet(TARGET).as_deref(), Some(oracle.as_str()));
        });
    }
}
