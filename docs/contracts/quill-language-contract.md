# Quill Language and Scoring Contract

**Contract version** 1.0.7

**Owning bead:** `bd-quill-e0-contracts-j53p.1`

**Oracle:** Tantivy 0.27.0 (crates.io registry), pinned by `Cargo.lock`
**Contract fixture** `tests/fixtures/quill_language_contract.json` (1.0.5)

**Amendment 1.0.7** distinguishes the monotonic batch publication trigger,
the host's idle polling cadence and the MANIFEST wall clock in §9. The
language, scoring rules and pinned fixture are unchanged.

**Amendment 1.0.6** updates the CASS analyzer and rebuild instructions in
§§3.3 and 4.6 for the Unicode generations. The pinned fixture retains its
original bytes and version. For Unicode term and identity checks use the
reader-specific tests in §4.6.

**Amendment 1.0.1:** Corrects the default-parser duplicate fixture to match the pinned grammar's pre-analysis stable deduplication of exact raw siblings. Programmatically constructed scoring duplicates remain distinct in the post-parse canonicalizer.

**Amendment 1.0.2:** Pins the E5 mixed-residency execution surface: string and numeric ranges and sets, bounded globs, exact-count pagination, and scoreless global-id collection now execute identically across Delta, sealed, and mixed snapshots with invariant physical scoring history.

**Amendment 1.0.3:** Advances the current executable oracle identity to the `Cargo.lock`-pinned Tantivy 0.27.0 dependency after the complete language-contract fixture passed against that linked implementation. Source-specific 0.26.1 behavior and defect-provenance references below remain historical evidence and are not relabeled.

**Amendment 1.0.4 (GOLDEN-CHANGE).** The workspace pin moved to Tantivy 0.26.2 in `5434417f`. The fixture loader now checks the linked library's version. Both CASS adapters changed mixed ASCII/CJK retrieval in `981c65fc`. For `abc搜索def`, the old tree searched only for `搜索`. The amended tree requires exact `abc`, exact `搜索`, and a final `def` prefix together in the title or together in the content. On the 20-document regression corpus, both engines returned the same seven documents for `搜索` and the same three for `abc搜索def`. The four exclusions isolate a missing ASCII term, fragments split across fields, a longer first token, and a suffix-only match.

**Amendment 1.0.5.** The workspace pin moved from Tantivy 0.26.2 to the crates.io 0.27.0 release, whose `lru` dependency carries the RUSTSEC-2026-0253 fix. The oracle wrapper needed no source change. Upstream BM25 (`src/query/bm25.rs`), the fieldnorm code table and the simple, lowercase, remove-long and ASCII-folding tokenizers are byte-identical between the two releases. Scoring traversal did change: 0.27.0's buffered union drops an exhausted term with an order-preserving `retain` where 0.26.2 used `swap_remove`, so after one term of a disjunction runs out the remaining per-term scores can be summed in a different order and the f32 score can move by one unit in the last place. Block-WAND gains a single-scorer path, pure term conjunctions gain a block-max intersection path, and the query grammar changes escape handling, boost parsing and boolean-expression aggregation; `field:*` now parses as an existence query. Quill's Argus scorers follow both summation changes. Its buffered union drains clauses in vector order and then retains the survivors in order, at refill and at a seek past the horizon. A ranked root that is a pure conjunction of two or more frequency terms (no SHOULD, no exclusion, no removed AllScorer) adds the leader's score and then each secondary in turn, as 0.27.0's `block_wand_intersection` does. Every other conjunction keeps `(left + right) + sum(others)`. Block-WAND's own term union still swap-removes exhausted scorers and stably re-sorts in 0.27.0, so Quill's ranked doc-major term union is unchanged. No fixture record changed: only the oracle version and this contract version moved. The earlier git `0.27.0` pre-release generation named in 1.0.3 is a different artifact and remains historical.

This document defines what “the same results as Tantivy” means for Quill. It is normative for the used lexical surface in `COMPREHENSIVE_PLAN_FOR_THE_QUILL_LEXICAL_ENGINE.md` §3.1, §5, and §8. Quill code does not merge past gate G0 unless its scalar reference path satisfies this contract. The lexical-crate loader currently executes schema, analyzer, helper, and BM25 operation-order goldens and structurally validates the other records; the G1/G2 differential runner is responsible for executing canonical query trees, lifecycle rows, and cross-engine result comparisons.

The conformance target is the observable behavior of frankensearch, not every Tantivy API. Analyzer behavior is pinned to the shipping scalar implementations. Query and scoring behavior is pinned to the shipping adapters plus the Tantivy source identified above. Intentional departures belong in `docs/contracts/quill-divergence-register.md`; an unclassified departure is a failure.

## 1. Normative sources and precedence

When sources disagree, apply this order:

1. This versioned contract and its executable fixtures.
2. Shipping frankensearch behavior in:
   - `crates/frankensearch-lexical/src/lib.rs`
   - `crates/frankensearch-lexical/src/cass_compat.rs`
   - `crates/frankensearch-core/src/traits.rs`
3. The pinned Tantivy version for scoring, Boolean `Occur`, parser-default, and token-admission semantics.
4. The comprehensive Quill plan.

The fixture distinguishes harvested queries from constructed boundary cases and records source paths or source facts for that query-class corpus. Analyzer and scoring rows are constructed contract vectors whose normative source is this section plus the pinned implementation named above. A later source discovery that contradicts a fixture requires a contract-version amendment, not a silent code change.

Two clarifications supersede older planning prose:

- `avgdl` is raw `total_num_tokens / total_num_docs`. Only a document’s `|d|` is decoded from its one-byte fieldnorm. Averaging decoded fieldnorm buckets is wrong and changes scores.
- Tantivy scoring statistics include deleted documents until their segment is merged. Tombstones suppress matches, but `N`, term document frequency, and total token counts remain the sealed-segment values until compaction.

## 2. Used-surface coverage

Every §3.1 row has at least one fixture ID in the executable `surface_coverage` table.

| Surface | Normative behavior |
|---|---|
| Schema | `id`: stored exact text (`Basic` postings); `content` and `title`: stored text using `frankensearch_default` with frequencies, positions, and fieldnorms; `metadata_json`: stored-only text; `ord`: stored fast `u64`. |
| Analyzers | `frankensearch_default`, `hyphen_normalize`, `prefix_normalize`, edge-prefix generation, and preview generation. |
| Queries | Term, Boolean, phrase, typed string/`i64`/`u64` range, typed string/`i64`/`u64` set, bounded glob-derived term matching, all-docs, boost, and the default lenient parser. |
| Collectors | Top-k plus offset, exact count, id-set collection, and count-free top-k where applicable. |
| Scoring | BM25 constants/formula, fieldnorm quantization, title boost, fixed f32 accumulation, and deterministic tie order. |
| Writer | Add, batch add, upsert, delete, clear, commit/seal, and cancellation taxonomy. |
| Reader | Immediate snapshot visibility for Quill, live document count, and stable doc-ID materialization. |
| Snippets | Default value 200, enforced by Tantivy against UTF-8 byte offsets at token boundaries despite the upstream `max_num_chars` name; configured tags and exact output comparison. |
| Durability | Checksummed FSLX segments/manifests, path safety, repair integration, and tombstone-aware open. |
| Errors | `IndexNotFound`, `Cancelled`, `InvalidConfig`, I/O/corruption, and `SubsystemError { subsystem: "quill" }`. |
| Concurrency | `Send + Sync`, `Cx` on operations, and an immediately-ready fusion read future. |

Anything in plan §3.2 is out of contract until added here with fixtures.

## 3. Analyzer contract

### 3.1 Token record

Analyzer equality is exact equality of the ordered token stream:

```text
(text: UTF-8 string, position: usize, offset_from: byte index,
 offset_to: byte index, position_length: usize)
```

Offsets are half-open byte ranges into the original input. Position duplicates are legal. Quill must not normalize, coalesce, or reorder duplicate-position alternatives.

### 3.2 Default analyzer

`frankensearch_default` is the shipping `FrankensearchTokenizer`:

- Split on characters for which `char::is_alphanumeric` is false.
- Lowercase ASCII in place and apply the full `char::to_lowercase` expansion for non-ASCII.
- Start positions at zero and increment once per emitted token.
- Preserve source byte offsets even when lowercasing changes the output byte length.
- Do not apply an analyzer-local length filter.

The Quill SIMD path may classify pure-ASCII spans in wide lanes. Encountering a high byte falls back to the scalar char walk for the affected span. SIMD and scalar streams must be byte-identical.

### 3.3 CASS analyzer family

The shipping `hyphen_normalize` pipeline is:

```text
CassTokenizer
  -> HyphenDecompose
  -> CjkBigramDecompose
  -> CassNormalizeAndLimit
```

`CassTokenizer` emits either:

- Unicode alphanumeric runs outside the CJK ranges, with a single interior hyphen retained between two such alphanumerics, or
- contiguous runs in the exact CJK ranges listed in `cass_compat.rs`.

`HyphenDecompose` replaces an interior-hyphen token with the compound followed by each non-empty part. All alternatives retain the compound’s position, full source offsets, and position length.

`CjkBigramDecompose` replaces an all-CJK token of at least two characters with overlapping bigrams in source order. A single CJK character remains a unigram; non-CJK tokens pass through. All generated bigrams retain the source token’s position and full offsets.

`CassNormalizeAndLimit` measures each token's UTF-8 length **before**
lowercasing. It keeps 256 bytes and drops 257. Each retained scalar uses
Unicode lowercase mapping, including expansions. For example, 128 copies of
`İ` occupy 256 input bytes and yield 128 copies of `i` plus the combining
dot above. The resulting 384 bytes are valid. Positions and offsets still
refer to the source text.

The `prefix_normalize` pipeline omits `HyphenDecompose` because its input is generated whitespace-separated edge prefixes:

```text
CassTokenizer -> CjkBigramDecompose -> CassNormalizeAndLimit
```

Edge-prefix generation emits every prefix of length 2 through 20 Unicode scalar values for each alphanumeric word, in word and prefix-length order, separated by one ASCII space. Preview generation returns the first `max_chars` Unicode scalar values and appends `…` iff input remains.

### 3.4 Oversized terms

Tantivy 0.26.1 defines `MAX_TOKEN_LEN = u16::MAX - 5 = 65_530` bytes. Its postings writer admits an indexed token of exactly 65,530 bytes and drops a 65,531-byte token with a warning. Tantivy’s `QueryParser` does not repeat that check. Quill deliberately applies the 65,530-byte admission rule on both document and query analysis so a term cannot be accepted on only one side; this symmetric query-side check is an explicit Quill hardening amendment, not a claim about Tantivy internals. Ordinary frankensearch string queries are already capped at 10,000 characters, so the query-side boundary is reachable only through lower-level query construction. This limit is distinct from CASS’s analyzer-local 256-byte limit.

The hardening must preserve oracle result semantics, not merely erase the token: a standalone oversized term, required oversized clause, or phrase containing one lowers to `Empty`/match-none; an unmatchable optional `Should` or excluding `MustNot` may be removed only while valid sibling semantics remain intact. Dropped document tokens preserve subsequent position gaps. The AST/diagnostic classification and executable G1 shape proof are tracked by `bd-quill-e0-contracts-j53p.8`; until it lands, the rule is a G0 target and not an accepted divergence.

## 4. Query grammar contract

### 4.1 Canonical fixture AST

Fixtures use an engine-neutral JSON AST. Nodes are `Empty`, `All`, `Term`, `Phrase`, `PhrasePrefix`, typed `Range`, `Set`, `Glob`, `Boost`, or `Boolean`; `RangeI64` is the concrete CASS timestamp-range tag. Boolean children carry `Must`, `Should`, or `MustNot`. Default-parser and CASS `Term`/`Phrase` nodes list their ordered field/boost expansion explicitly; direct-Boolean semantic fixtures use synthetic unfielded terms. `Boolean.children` preserves construction order, while §5.4 separately defines runtime scorer order. Implementations may use different internal types but must canonicalize to the fixture tree. Classification matrices are represented as separate `Glob` cases, never as several inputs packed into one pseudo-tree.

### 4.2 Default lenient parser

The default parser searches unfielded literals across `[content, title]` and multiplies title literal/BM25 contributions by `2.0`. Its conjunction default is false, so adjacent plain fragments are a disjunction. It otherwise inherits the pinned Tantivy 0.26.1 query grammar: explicit `AND` binds tighter than `OR`; parentheses group; `+`/`-` set `Must`/`MustNot`; fields use `field:value`; `^` boosts a leaf or group; quoted literals support slop and phrase-prefix forms; typed fields support ranges and sets; and `*` denotes all documents. Regex and fuzzy parsing are not enabled by the shipping adapter.

```text
query        := expression
expression   := fragment ((AND | OR | whitespace) fragment)*
fragment     := ['+' | '-' | 'NOT'] (literal | group | field_fragment) ['^' boost]
default join := OR; explicit AND has precedence over OR
```

Every unfielded literal fragment is analyzed independently for each default field; a field-qualified literal is analyzed only for that field. Zero emitted tokens remove that field branch, one token makes a `Term`, and two or more tokens make a slop-zero `Phrase` even when the fragment was not quoted. Quoting therefore controls grammar grouping, not the token-count-to-query-node rule; a quoted one-token fragment is still a `Term`. Typed ranges, sets, and `All` bypass literal analysis and do not inherit the title literal boost.

Before field analysis, the default parser mirrors the pinned grammar's raw-syntax rewrite: at every Boolean level it recursively rewrites clause children, stably retains the first exact `(optional occurrence, syntax child)` pair, and flattens an implicitly occurring singleton group while transferring any explicit inner occurrence. The rewrite deliberately does not enter a non-identity `Boost`, so `(rust rust)^2` retains both scorers while bare `rust rust` scores one. Syntax identity is pre-analysis identity: case and quote delimiter remain significant, while parentheses and identity boosts do not. This parser-only rule is separate from post-parse `canonicalize_query`; programmatically constructed positive/scoring duplicates remain distinct there because the oracle's BM25 sum-union scores each branch (bd-quill-duel-ast-dedup-7hsu). Exact `MustNot` canonicalization and stable `Must`/`Should`/`MustNot` grouping belong to that later pass, and probe-cheap cursor sharing belongs to the planner.

Boosts have one finite-score safety exception to the pinned grammar (DIV-005): a syntactically valid boost that cannot be represented as a finite non-negative `f32` is diagnosed as `InvalidBoost` and recovered as the unboosted branch; its parser syntax key likewise treats the boost as absent. Individually finite nested boosts whose cumulative product becomes non-finite fail deterministically during lowering. Exact Tantivy score-bit parity excludes two registered classes: this non-finite class, and the summation-association envelope (DIV-007). Quill fuses each unfielded term's `[content, 2.0×title]` expansion into one summed contribution per term while the pinned grammar accumulates two interleaved clauses per term, so composite queries (eight-plus leaves, or a boost over the multi-field expansion, or unspliceable mixed-occur nesting) may differ by at most 2 ULP with identical result sets — a bounded, typed tolerance (`ScoreEpsilon`/`SummationAssociation`, owner ruling bd-55mvg), never a membership change. All other shapes, including pure-disjunctive nesting spliced by the Should-flatten, remain bit-exact.

Lenient mode recovers as much input as possible. Semantic failures such as an unknown field are diagnosed and their invalid branch is dropped while valid siblings remain. Syntax recovery may retain a repaired branch—for example, an unterminated quote can still yield a term—with a diagnostic. An all-negative AST is diagnosed and receives an `All` clause so it has complement semantics. The current adapter records diagnostics through tracing. Empty or whitespace-only input returns no results.

Queries are capped at 10,000 Unicode scalar values. Truncation selects the first 10,000 characters and therefore always ends at a UTF-8 boundary. This is a character contract, not a byte contract, and applies consistently to the Tantivy and FTS5 lexical adapters.

### 4.3 CASS Boolean grammar

CASS uses implicit `AND`; explicit `AND`/`&&`; explicit `OR`/`||`; `NOT` or a leading `-`; and parentheses. Since frankensearch-quill 0.3.3 the native parser uses standard precedence (NOT, then AND, then OR):

```text
query      := or_expr
or_expr    := and_expr ((OR | ||) and_expr)*
and_expr   := unary ((AND | && | implicit_whitespace) unary)*
unary      := (NOT | '-')* primary
primary    := term | quoted_phrase | '(' or_expr ')'
```

For example, `auth OR token AND cache` means `auth OR (token AND cache)`, and `(auth OR token) AND cache` groups explicitly. A `(` opens a group only at the start of a word, and a `)` closes one only while a group is open, so code such as `foo(bar)` remains one term. An unclosed nonempty group is closed at the end of the query with a `SyntaxRecovery` diagnostic. An empty or operator-only group rejects the complete CASS expression, including under `AND`, `OR`, or `NOT`; it is never dropped from its parent. Negation is parity-based: an odd number of adjacent negators negates and `NOT NOT a` is `a`.

**Historical divergence (cass #52, resolved on main by frankensearch #56).** The older Tantivy CASS builder and native parser before 0.3.3 made OR bind tighter than AND, treated parentheses as term characters, and made repeated negators idempotent. Both current adapters implement the standard grammar above. The result-set differential includes mixed precedence, grouping and negation parity; `cass_parser_precedence_matches_set_algebra_over_the_oracle` pins those semantics.

In a conjunction, a negative is a raw top-level `MustNot`, so `auth AND NOT deprecated` is `Must(auth) + MustNot(deprecated)` and does not gain an `All` score. A negation used as a positive-valued OR operand is wrapped as `Must(All) + MustNot(primary)`. A standalone negative has the same complement target shape; the shipping CASS builder anchors every non-empty all-negative root with `Must(All)` while leaving mixed positive conjunctions unanchored. Sanitization preserves alphanumerics, `*`, `"`, and `-`, replacing other characters with spaces.

### 4.4 Boolean `Occur` semantics

- A Boolean node containing only `Should` children requires at least one match.
- If a positive `Must` child is present, ordinary `Should` children are optional: they affect score but do not gate matching.
- `Should` plus `MustNot`, with no positive `Must`, still requires at least one `Should` match. A raw `MustNot`-only Boolean node matches nothing; parser lowering adds `Must(All)` when complement semantics are intended.
- `MustNot` filters matches and contributes no score.
- Within an `Occur` group, clause construction order is stable. Across groups, score evaluation follows Tantivy’s scorer tree rather than raw parse order: the required aggregate is evaluated before the optional `Should` aggregate. Quill must match the oracle’s f32 evaluation order for each Boolean shape.

These rules are pinned independently of the parser because query planners also construct Boolean trees directly.

### 4.5 Phrase, range, glob, and CJK rules

- Ordinary default and CASS phrases require exact adjacent positions (slop zero) in `content` or `title`. An explicit default-parser `~n` suffix uses slop `n`, and a trailing phrase `*` creates a phrase-prefix query. A CJK phrase in the CASS path falls back to the compound bigram query used by shipping.
- Inside a quoted ASCII CASS phrase, leading, trailing, or repeated hyphens separate indexed tokens. `"cargo --locked"` requires `cargo` followed immediately by the exact term `locked` in one field. A single hyphen between alphanumerics stays inside the compound, so `"cargo --no-default-features"` requires the indexed `no-default-features` token.
- `created_at` filters use inclusive i64 lower and upper bounds; either side may be unbounded. Shipping inserts the FAST-field range as a `Must` query, whose matched `ConstScorer` contributes `1.0`; “filter” describes its selection role, not a scoreless implementation.
- `CassWildcardPattern` classifies terms as `Exact`, `Prefix`, `Suffix`, `Substring`, or `Complex`. Bare exact terms issue exact `TermQuery` clauses over `title`, `content`, `title_prefix`, and `content_prefix`; the prefix fields contain only prefixes of 2 through 20 Unicode scalar values and the content prefix column covers only the first 4 KiB. An `Exact` term of length 2 through 20 can therefore match a longer indexed word through a prefix field. Explicit ASCII trailing-wildcard queries instead expand against the complete positional `title` and `content` dictionaries: `a*`, prefixes longer than 20 characters, and occurrences beyond 4 KiB are supported without rebuilding the index. They use the existing singleton phrase-prefix constant scorer per matching field and the existing complete-or-error limit of 1,024 distinct expansions per field and immutable segment. Overflow refuses the whole query before returning hits, including under negation, disjunction, or an unmatched required operand. Bare-term behavior and quoted-star normalization are unchanged. Suffix, substring, and complex `*` patterns issue anchor-free `RegexQuery` clauses over `content` and `title`: Tantivy FST regexes already match the complete term and reject explicit `^`/`$` assertions. If either field's regex construction fails, the complete CASS query fails closed to match-none instead of dropping the operand. Regex expansion is unbounded in the shipping path and each matching field uses Tantivy's constant scorer; introducing a bound requires a `GlobExpansionLimit` divergence. The sanitizer does not preserve `?`, so `?` is not a shipping wildcard operator.
- Pure CJK terms expand into overlapping bigrams. Every bigram is `Must` and may match any searchable field (`title`, `content`, `title_prefix`, `content_prefix`). A single CJK character remains a unigram and can match an indexed single-character run. Mixed ASCII alphanumeric and CJK operands use the analyzer's separate runs and require all their terms in one title or content field. A final ASCII fragment can qualify for prefix expansion as described in §4.6.
- Empty/whitespace CASS input produces `All`, after which any supplied filters still apply. Nonempty input without a searchable operand refuses the complete query, including under negation. Star-only and operator-only inputs are not browse requests; see §4.6.

### 4.6 CASS Unicode queries and index migration (cass #548)

**Rebuild ASCII-only indexes from the original messages.** The old
[query workaround](https://github.com/Dicklesworthstone/frankensearch/pull/74)
searched for adjacent fragments. Current readers expect Unicode postings.
Changing a marker or reusing an old term dictionary loses matches.

The analyzer maps `KÉRLEK` to the single term `kérlek`. Adjacent `k rlek`
cannot satisfy it. Composed `é` and decomposed `e` followed by U+0301
can produce different terms. A combining mark outside the alphanumeric
class separates runs. Lowercasing preserves the difference between
`Straße` and `STRASSE`. Exact agent, workspace and source filters keep
their original values.

Quoted phrases require the indexed positions in one field. For mixed CJK
operands, keep the distinct runs in that field. For example, `東é京`
has three runs. Joining the two CJK characters would introduce a spurious
`東京` bigram. The pure CJK behavior is described in §4.5.

Unquoted `kér*`, `*érlek`, `kér*lek` and `*kérlek*` can all match
`kérlek`. A trailing prefix searches the complete title and content
dictionaries. Bare operands also have the 2–20 scalar edge prefixes
described in §4.5. An interior star in a quoted phrase is invalid.

For prefix expansion both adapters admit at most 1,024 distinct completions per target field and
index leaf. They include every completion within this limit, including matches
beyond the old generated-prefix coverage. Encountering a 1,025th completion
refuses the complete search, including under OR or NOT; it never returns a
truncated result set. Quill reports the typed dictionary expansion-limit error,
and Tantivy rejects query weight construction after checking all segments.
The limit is deliberately per leaf, so a merge can make a formerly admissible
query exceed the limit and return an explicit error. Quill's work admission
includes the larger expansion bound and reuses query-local document-frequency
statistics. This policy is selected by the CASS text analyzer; default-schema
phrase prefixes retain their pinned Tantivy 50-completion truncation contract.

Reject the complete expression when a required operand has no indexed
terms or a quoted phrase contains an interior wildcard. Apply this under
OR, NOT and repeated negation so an invalid operand cannot turn a
complement into every document. Empty quotes, empty or operator-only
groups, punctuation-only, emoji-only, star-only and operator-only inputs
cannot browse.
Only genuinely blank/whitespace input remains an intentional browse request,
with the caller's structured filters still applied. Valid negative ASCII or
accented operands retain ordinary complement semantics.

The Tantivy adapter wraps CASS phrase scorers with exact monotone seeking
because the pinned scorer's approximate seek rejects valid exclusion
candidates before its current document (bd-nqeb4). Retain native phrase weights,
positions, scores and explanations; do not catch scorer panics or substitute
weaker term conjunctions.

Normalization admits at most 256 analyzed fragments per operand or expanded
phrase and retains the analyzer's inclusive 256-byte token boundary. Reject
filtered required tokens and excessive expansion instead of compacting a
phrase or retaining only part of a conjunction. For nonblank queries with a
non-ASCII character outside the CJK ranges, the normalization preflight
refuses the complete expression above 10,000 Unicode scalar values.
Quill reports refusal through parser diagnostics; the compatibility builder
logs construction failure. Before recursive parsing, both adapters enforce a
128-group nesting limit, including for ASCII queries.

#### Choose the reader and key policy before rebuilding

| Reader | Directory below the chosen root | Document key |
|---|---|---|
| Native Quill `cass` | `index/v11-quill` | `cass_document_identity` length-prefixes the UTF-8 source and path, tags an optional signed conversation ID as `none` or `some`, and appends the message ordinal. |
| Explicit Quill `cass::legacy_v9` | `index/v9-quill` | `source#path#ordinal` or `source#path#id#ordinal`. The directory name stayed the same when the Unicode sentinel changed. |
| Tantivy `cass_compat` | `index/v9-unicode` | `source#ordinal`. Two conversations from one source can share ordinal zero. The gauntlet uses this projection for compatibility comparisons. |

With the same source and ordinal, path `/a#7` without an ID and path
`/a` with ID 7 collide under the Quill v9 policy. Native v11 keeps them
distinct. If the target key repeats, stop before replaying updates or
deletes. Rebuild with v11 when independent message mutation is required.
Compatibility comparisons alone cannot verify v11 identity.

1. Compare the saved sentinel with the selected module's
   `cass_schema_hash_matches`. Quill v9 Unicode and v11 share the field
   schema. The application must check the key policy before opening either
   directory. For Tantivy, both reader and writer reject a malformed or
   incompatible `schema_hash.json` with `cass.index_directory`. A reader can
   also open an unmarked external index with compatible fields. This cannot
   prove tokenizer provenance. Require a verified sentinel before migration
   or writing. Keep the original directory and its reader together.
2. Pick a separate empty root, including when retaining the v9 directory
   name. Reindex canonical messages with the chosen document projection.
   Use the same key function for ingest, upsert and delete. A stored
   preview or a truncated prefix column cannot reconstruct the source.
3. Commit and reopen the new generation. Compare source counts and keys,
   case and accent probes, mixed CJK, phrase, prefix and glob results.
   On a disposable pair of distinct Quill keys, update one and delete it,
   then reopen and verify the other's content and identity. The Tantivy
   adapter exposes no per-message upsert or delete. Rebuild from the edited
   source and compare the actual matches before projecting hits onto
   `source#ordinal`. Switch readers and writers together only after
   validation. Keep the old selection for rollback.

Run the reader checks from the repository root.

```sh
cargo test --locked -p frankensearch-quill --lib -- cass_unicode_ legacy_v9_ schema_sentinel_rejects identity_upgrade_ colliding_legacy_identities_ a_multi_conversation_local_batch
cargo test --locked -p frankensearch-lexical --lib -- unicode_words_index_and_search_roundtrip unicode_fragment_limits cass_mixed_ascii_cjk cass_regex_globs cass_writer_open_preserves cass_unicode_rebuild cass_reader_searches_unmarked
```

## 5. Scoring and statistics contract

### 5.1 Formula and constants

For term frequency `f`, term document frequency `n`, corpus document count `N`, decoded document length `|d|`, and raw average field length `avgdl`:

```text
k1 = 1.2
b  = 0.75
idf = ln(1 + (N - n + 0.5) / (n + 0.5))
norm = k1 * (1 - b + b * |d| / avgdl)
weight = idf * (1 + k1)
tf_factor = f / (f + norm)
term_score = weight * tf_factor
```

All contract arithmetic is f32 in the displayed Tantivy operation order. In particular, do not algebraically reassociate the score to `idf * (f * (1 + k1) / (f + norm))`; that produces different low bits. Do not replace `(1.0 + x).ln()` with `ln_1p` or use FMA in contract mode.

For a phrase, Tantivy sums the per-term IDFs left-to-right in phrase-term order, multiplies that sum by `1 + k1`, and uses the number of phrase occurrences in the document as `f` in the same tf factor. Phrase score is not the sum of independently scored term queries.

### 5.2 Field length and `avgdl`

Each document stores one fieldnorm byte. `|d|` is `id_to_fieldnorm(byte)` using the complete table and functions vendored in `crates/frankensearch-lexical/src/quill_contract.rs`.

`avgdl` is **not** the mean of decoded fieldnorms. It is:

```text
total_num_tokens(field) as f32 / total_num_docs as f32
```

The 256-entry tf cache is built by combining every decoded per-document fieldnorm with that raw `avgdl`.

### 5.3 Deletes and scoring statistics

Tantivy’s scorer sums sealed segment statistics. Until merge/compaction:

- `N` is the sum of segment `max_doc`, including tombstoned documents.
- `total_num_tokens` includes tokens from tombstoned documents.
- term document frequency includes tombstoned documents.
- tombstones are excluded from matching and result collection.

After compaction, statistics are re-derived from retained live documents. The public live `doc_count` is separate from BM25’s pre-compaction `N` and must not be substituted into the formula.

### 5.4 Multi-field accumulation and ties

For default-parser literal/BM25 contributions, per-field scores use `content = 1.0` and `title = 2.0`; typed ranges, sets, and `All` are not field-boosted by that setting. The shipping CASS builder applies no field boost: `title`, `content`, `title_prefix`, and `content_prefix` are all `1.0` unless a future query node explicitly says otherwise. Scores are summed using the oracle scorer-tree order in f32. For an intersection, Tantivy stable-sorts required scorers by ascending runtime `Scorer::cost()`, then evaluates `left + right + sum(others)` in that order; equal-cost scorers retain construction order. Optional and exclusion aggregates are composed around that required scorer. Contract mode performs scalar score accumulation even if SIMD is used for decode and gather.

The Tantivy oracle's result order is the total order:

1. score descending via `f32::total_cmp`;
2. `DocAddress` ascending, lexicographically by `(segment_ord, segment-local doc_id)`.

Quill's native tie key is its global u32 docid. The differential comparator preserves each engine's native order for the primary comparison and records the oracle `DocAddress` for every hit; it must never collapse that address to the segment-local docid. A difference confined to an exactly equal-score group is classified as `TieOrder`, including a top-k boundary difference only when an expanded oracle tie group proves that every substituted document has the identical score. Any other order or cutoff difference fails `RankExact`.

## 6. Behavioral, collector, and runtime contract

- Upsert is delete-by-external-ID followed by add, with the new document becoming the sole visible version after publication.
- Delete removes matches immediately from the published snapshot; scoring statistics follow §5.3 until compaction.
- `delete_all` leaves a valid empty index.
- `doc_count` reports live documents.
- `limit = 0` returns no hits without invoking Tantivy’s nonzero-limit collector; a counted request still reports the exact total. Offset pagination returns page-local ranks starting at zero plus the exact total count when requested.
- Count-free top-k may skip exact-count work only when the caller did not request a count; rankings must match the counted path.
- Id-set collection is unscored and order-insensitive.
- Snippet defaults pass `200` to Tantivy and use `<b>…</b>` tags. Observable window enforcement compares tokenizer byte offsets, then cuts only at token boundaries; it is not a Unicode-scalar budget. Non-ASCII HTML is fixture-compared exactly. Any accepted tie-window difference requires a Divergence Register entry.
- Missing index maps to `IndexNotFound`; cancellation maps to `Cancelled`; corrupt/invalid input never panics and uses the shared error taxonomy with subsystem `quill`.
- The read path is synchronous under an immediately-ready `SearchFuture`, because fusion polls lexical work inside a Rayon join. It remains `Send + Sync` and does not create a runtime.
- Durable open validates checksums and path ownership. Repair/quarantine policy does not silently return partial results.

## 7. Conformance classes

### 7.1 RankExact

For equal-statistics configurations:

- identical result IDs and native top-k order, including Tantivy's full `DocAddress` tie-break;
- identical count, pagination, and behavioral outputs;
- bit-identical contract-mode BM25 factor/score outputs when Quill and Tantivy are compared in the same process/platform.

RankExact is the default gate for single-segment and otherwise equal-statistics fixtures. Persisted cross-platform artifacts do not use a universal bit pin for values containing `f32::ln`; they compare engines on the executing platform and then apply `ScoreEpsilon` when platform libm is the only classified cause.

### 7.2 ScoreEpsilon

For layouts where the oracle’s own segment geometry changes floating-point scores:

- result sets are identical;
- relative score delta is at most `1e-4`, using `abs(a-b) / max(abs(a), abs(b), 1e-12)`;
- rank flips occur only within the same deterministic epsilon component. Components are the maximal connected runs in oracle total-order: adjacent oracle scores share an edge when their relative delta is at most `1e-4`, and connected components are assigned before examining Quill order;
- the artifact records why RankExact was not applicable.

Every comparison is classified as exactly one of `RankExact`, `ScoreEpsilon`, or a reviewed Divergence Register entry. “Close enough” without a classification fails the gate.

## 8. Fixture maintenance

`tests/fixtures/quill_language_contract.json` contains:

- exact analyzer token streams and helper outputs;
- canonical parse trees for identifier, short-keyword, natural-language, phrase, Boolean, glob, typed range, and typed set classes;
- scoring/statistics cases;
- behavioral cases for every §3.1 row;
- a query-class corpus that labels genuinely harvested rows separately from constructed Boolean, glob, range, set, and boundary probes;
- `engine::tests::e55_mixed_residency_conformance_is_exact` plus its ignored seeded sibling, which execute the complete E5 mixed-residency query/collector matrix and mutation witnesses.

Fixture IDs are stable and additive. Editing expected behavior requires a contract-version bump and a rationale. The lexical crate test loads the JSON, rejects duplicate or dangling IDs, verifies required query/analyzer classes, introspects the shipping schema, executes analyzer/helper/BM25-order goldens, and proves every §3.1 surface row has coverage. Canonical parse trees, lifecycle rows, deleted-stat transitions, and end-to-end ranking cases remain inputs to the downstream Quill differential runner rather than claims of execution by this loader.

## 9. Update visibility contract (cross-process freshness)

**Owning bead:** `bd-quill-duel-visibility-contract-9rk3`. Bet Q3's "searchable immediately" (plan §6.3) is true **in-process only**: the delta segment (E5) is process-local memory, so the flagship topology — an `fsfs index --watch` daemon plus separate `fsfs search` CLI invocations — observes only sealed **and published** segments: commit-cadence freshness, exactly like the tantivy incumbent. This section pins that truth so no metric, gate, or claim may silently conflate the two topologies.

### 9.1 Visibility classes (normative)

- **InProcess visibility.** A new snapshot sharing the writer's publication sees a successful `index_documents_visible` batch on return. Ordinary staged `index_documents` rows wait for publication. Existing pins retain their old view.
- **CrossProcess visibility.** A fresh or refreshed disk reader sees the generation it opens (§6.2 of the FSLX registry). This also applies to an independently opened disk reader in the writer's process. An already open reader needs a refresh or reopen.

### 9.2 `max_visibility_lag_ms` (publication trigger)

The writer tracks the age of pending work with a process-local monotonic
`Instant`. At an eligible batch boundary, elapsed time **at least**
`QuillConfig::max_visibility_lag_ms` (default 1,000 ms) triggers a seal and
publication. Subsecond limits apply at millisecond precision. Zero is invalid.
`u64::MAX` disables age-triggered publication. Byte budgets, bulk cadence,
atomic replacements and explicit commits retain their own publication rules.

| Operation | When the writer checks age |
|---|---|
| Ordinary serial and parallel ingest | After a nonempty batch stages work, when automatic publication is allowed. A long batch can run past the threshold. |
| Writer-owned visible mutations | After private analysis of a changing batch, before exposing it. The age starts with the first such batch and carries across subsequent unsealed batches. A due seal includes the new batch. |
| `index.commit_if_visibility_due(cx).await?` | At the host's request under the writer lock. Returns false for a clean, young or age-disabled writer. An interrupted proposal requires explicit resolution. |
| `index.commit(cx).await?` | Unconditional barrier for the owning writer. Use this before an idle interval or shutdown when another process must see accepted changes. |

Quill runs no idle timer. Without another eligible operation the previous
MANIFEST can remain current indefinitely. A host can call
`commit_if_visibility_due` on its supervised timer. Tick scheduling, writer
contention, I/O and reader refresh all affect observed latency. Check
publication after an error before replaying documents, since maintenance can
fail after the content was committed.

`fsfs flush` confirms durability of the selected complete generation. It
leaves the selection and watch queue alone. The legacy lexical route commits
its own Quill index or requests an acknowledgement from its live writer.
Neither route publishes an unrelated standalone writer's pending rows.

### 9.3 Freshness surfacing

`segment_stats()` exposes `published_generation` and `live_writer`. Its
`last_publish_unix` field comes from the optional MANIFEST v2
`last_publish_unix_s` witness.
`SegmentStats::visibility_barrier_due` compares wall-clock seconds since
publication against a caller-supplied duration. It returns false without
pending changes, true with pending changes and no stamp, and treats clock
rollback as zero elapsed time. This advisory check can be true immediately
after an idle writer accepts its first change. It cannot measure pending age
or cause publication.

Report quarantine state using `degraded`, `quarantined_segments`,
`estimated_missing_docs` and `unknown_missing_doc_segments`. A disk reader
must never advertise a writer's uncommitted changes as durably published.

### 9.4 Honest-topology measurement rule

Any update-to-searchable latency claim (QG-3 in `quill-perf-gates.toml`) must be measured in **both** topologies: (a) in-process reader (delta-visible), and (b) fresh-process reader (publish-visible). Publishing only the in-process number as "the" freshness figure is a contract violation: it is the topology almost no deployment runs.

### 9.5 Visibility is not durability

A published process-local Delta epoch is visible but uncommitted. A process
failure may therefore lose that epoch even after its FSLX bytes have been
fsynced and installed under their canonical segment name: the segment becomes
durable authority only when a successor MANIFEST references it. Recovery must
ignore an installed-but-unreferenced segment. The loss window lasts until
publication succeeds, including idle time after the age threshold passes.

A successful seal uses one ordered transition: retain the frozen Delta, build
and fsync the segment, install it, durably publish the successor MANIFEST, then
atomically replace the process-local view with `(new Keeper, replacement
Deltas)`. No cancellation point is allowed between durable MANIFEST authority
and the local epoch swap. Readers that already pinned the old epoch retain the
old Delta; later readers see the sealed Keeper. Thus seal publication has no
visibility gap even though visibility and durability remain distinct states.

### 9.6 Unrepairable-segment quarantine

`QuillConfig::quarantine_on_unrepairable` is false by default. A
durability-enabled library writer therefore preserves the hard open error and
does not mutate an unrepairable segment. The fsfs watch topology enables the
policy because it also owns the mandatory recovery loop: the corrupt FSLX and
repair sidecar are atomically retained under `.quarantine` names, a durable
successor MANIFEST omits the segment, and the watcher synchronously runs the
index-freshness audit before it starts. Every `MissingLexical` finding becomes
an `EnqueueReindex` action; watcher startup fails closed unless the post-reindex
audit is clean. Search-only readers never perform this mutation. Once a
quarantine exists they open the retained healthy generation, log the degraded
state on every open, and expose it through doctor, status, and JSON search
freshness metadata.

The public scorer and collectors execute the currently supported query tree
(`All`, term, exact phrase, Boolean, boost, string and numeric range, string and
numeric set, and bounded glob) over Keeper leaves and every frozen Delta leaf
through one composite BM25 statistics snapshot. Range, set, and each matching
glob field contribute their finite inherited boost exactly once per matching
document. Set values and expanded terms are deduplicated before scoring. Glob
expansion is planned snapshot-globally per field in byte-lexicographic order;
the configured expansion limit applies once to that unique field-term set, not
once per residency leaf. Winners are globally merged and external IDs are
materialized from either residency. The seal guarantee therefore means
continuous query findability, ranking, counts, pagination, and doc-set
membership, not merely continuous internal residency.

The E5 mixed-state conformance corpus holds logical rows, Q1 leaf boundaries,
sealed tombstone history, composite BM25 `N`, field token totals, and term
document frequencies fixed while transitioning from all live rows in Delta,
through one sealed plus one Delta leaf, to all sealed leaves. Every supported
query class runs through full ranking, pagination, exact counting, and
scoreless global-id collection. Rank, score bits, external IDs, native global
IDs, diagnostics, counts, and statistics must be identical in all three
states. Delta upsert, sealed-row replacement, and delete-then-readd histories
are mandatory fixture mutations. A larger deterministic corpus repeats the
same matrix as a seeded, seed-logged nightly test.

Once FSLX construction has produced a complete proposal, the writer retains
the canonical bytes, a zero-timestamp successor MANIFEST, the complete
replacement-Delta table, and the prepared local swap as one pending
transaction. Every currently published non-source shard must appear through
the private-lineage rebind of that exact frozen epoch in the replacement
table; omission and an earlier freeze of the same mutable shard are rejected
before construction so a seal cannot make newer Delta rows disappear. All other
writer mutations are rejected until that transaction finishes. Segment
reconciliation or temp write/fsync/install runs under one
writer mutation guard, so a dropped await cannot race its retry or create a
second temp after the exact canonical segment won. A cancellation before
MANIFEST publication leaves the old Delta visible; `resume_pending_delta_seal`
reuses the retained bytes and logical MANIFEST exactly. Keeper alone stamps the
MANIFEST timestamp and normalizes it when reconciling an ambiguous prior
publication. After MANIFEST success, the local swap and writer-counter advance
contain no await or cancellation checkpoint.

Dropping the seal future during the earlier FSLX-build await is also safe: no
filesystem authority or local visibility has changed. The original seal
request may be submitted again when the caller retained, or can reconstruct,
its sealed and replacement-Delta inputs. The resumable pending-transaction
state begins only after those canonical bytes and the successor proposal have
been retained; calling `resume_pending_delta_seal` before that point correctly
reports that no proposal awaits reconciliation.
