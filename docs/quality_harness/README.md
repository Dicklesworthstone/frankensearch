# Search-quality BEIR harness (pure Python)

This is the historical Python experiment harness behind
[`SEARCH_QUALITY_FINDINGS.md`](../SEARCH_QUALITY_FINDINGS.md) and the July 2026
`search-QUALITY` entries in `../NEGATIVE_EVIDENCE.md`. It evaluates real BEIR
qrels with `model2vec` and the `rank_bm25` BM25Okapi proxy. It does not execute
Tantivy, Quill, Rust fusion, or `fsfs`; its quality deltas are not product proof.

Current Rust defaults are RRF (`TwoTierConfig::default()`), with pool-min-max
available as an option. Adaptive NQC weighting is default-on in the library
searchers after warm-up, but is not wired into `fsfs`'s separate orchestrator.
Use the existing Rust quality work under `bd-quill-e6-gauntlet-scale-rm3q.7` to
validate actual serving paths before promoting an experimental default.

## Product evaluation through `fsfs`

Two scripts here drive a built `fsfs` binary through `fsfs serve`, so their
numbers are the product's (Quill, both vector tiers, fusion, blending). They
use the Python 3.10+ standard library and POSIX pipes.

- `fsfs_beir_product_eval.py`: BEIR prose (SciFact, NFCorpus, ArguAna, ...).
- `fsfs_code_product_eval.py`: code search judged by this repo's history.
  `code_queries.jsonl` holds the frozen 253 queries (closed-bead titles; the
  relevant documents are the Rust files changed by commits naming the bead).
  Materialize the tree into a new directory and index it. Run `ablate`
  (lexical, Initial and Refined), `rerank` (Refined and reranked at depth 10)
  or `compare` arms that each name their own binary, index and config.
  The historical default run on be75d713 reported lexical 0.569,
  Initial 0.305 and Refined 0.348 nDCG@10. Earlier scripts could substitute
  Initial for an absent or empty Refined page. Those aggregates alone cannot
  establish phase coverage.

The default comparison requires successful replies matching the query and
mode, ordered phases and actual reranker application where requested.
The model, candidate budget, score count, nonincreasing scores and ranked
paths must support an applied rerank. A scored head can extend beyond the
returned page. An empty Refined ranking earns zero. Missing stages or
service errors invalidate the comparison and return exit 2. The rerank
comparison uses depth ten, including recall. The other commands request
100 hits.

The `rerank` command reports two different comparisons. Ordinary Refined
versus reranked measures the effect of switching on the feature. That
switch can widen the candidate pool, so even a timeout can leave a
different page from the ordinary request. To isolate reordering, the
evaluator also reconstructs the same request's original page from the
scored candidates' `original_rank` values. It reports this second comparison
only when every requested page can be reconstructed. Look for
`pre_rerank_pages` in the summary and `pre_rerank_grades` in the request
records. A skipped reranker never counts as an applied rerank.

Use `--delivered` on an evaluation command to measure the page a user
received. A failed refinement retains Initial. An explicit service error
contributes zero in that report. All judged queries stay in the denominator.
The delivered report omits significance tests. A malformed, truncated or
unmatched response invalidates either mode. Both v45 and v47 echo the query
and mode without a request ID, so the evaluator sends one request at a time.
It limits each frame to 16 MiB and each request to 120 seconds.

Send the dataset text unchanged. The reply envelope must echo it exactly.
Each result page must instead match the query the product prepared for
search. The evaluator checks the same control-character, fragment-spacing
and 4,096-character rules as `FsfsRuntime::normalize_search_query`.
Whitespace inside a quoted phrase can change its meaning. A simple split
and join gives a different answer on 50 ArguAna test queries.

Save stderr separately as JSONL. It includes hashed query IDs, phase counts,
policy and model fingerprints, warm-up status and reason codes. Each measured
reply includes sorted positive `ideal_grades`, `grades` in returned order by
phase and a digest of each ordered list of document IDs. An empty list means
the phase ran and found nothing. An absent key means the phase was missing.
Check `rerank_applied` before crediting the reranker. Exclude warm-ups and pair
the remaining rows by query ID within each lane. Use opaque arm labels.

For a completed lane, `delivered_ndcg10` includes fallback pages and counts
service errors as zero. The `requested` field counts observed and missing
target stages. Its `ndcg10_bounds` give each missing stage zero at the lower
end and one at the upper end, always dividing by the full request count.
For A minus B, subtract B's upper bound from A's lower bound and vice versa.
These bounds describe missing data. The paired bootstrap describes variation
under query resampling. Shared relevant files can make those queries dependent.

### Check the corpus and index

Build a complete generation in a separate index directory. For code, point
`--tree` at the dedicated materialized tree. For BEIR, keep `corpus.jsonl`
alongside the queries and test judgments. Run the evaluators from this
checkout so they can use the upgrade checker's generation verifier in
`scripts/`.

Before and after each arm, the evaluator checks the selected generation,
artifact sizes and SHA-256 digests, both index manifests and each source hash
in `FSFS-REUSE.json`. It checks unjudged files too, since they compete with
relevant results. Code trees may contain unjudged blank files that indexing
skips. Returned paths must belong to the verified corpus before conversion
to document IDs. Legacy stores without a pointer or per-file hashes cannot
establish identity. Rebuild those stores in a fresh directory for scoring.
These checks apply to `--delivered` too.

The arm header reports `verified_documents`, the digest of the filename to
SHA-256 mapping (`corpus_sha256`), the `FSFS-CURRENT` digest
(`selection_sha256`), `stored_fast_window_max_per_file` and
`indexed_with_hash`. A search configuration alone cannot tell you which
window cap the indexer used.

### Run the checks

The default host gate includes the protocol tests. Run them alone from the
repository root with `QUALITY_GATE_STAGES=product-eval scripts/quality-gate.sh`.
For independent replies from an installed product, set `FSFS_EVAL_BINARY`
and `QUALITY_GATE_MODEL_DIR` before running the same command. The offline
test needs Potion, MiniLM and the MS MARCO reranker. A supplied binary
checks evaluator behavior and carries no claim about the checkout's build.
It prints the location of its temporary store and raw synthetic evidence.
The five documents and single judgment check accounting only. The test
also checks fast-only and empty-model refusals for both evaluators, including
a paired comparison with one incomplete arm. Rerank timing goes to stderr
with the other request evidence, even when scoring fails.

Use a fresh output directory for BEIR materialization. Document IDs must
be single filenames and existing documents are never overwritten.
The BEIR evaluator checks which positively judged document IDs appear in
`corpus.jsonl`. The `corpus_coverage` record counts queries
missing any relevant document and the subset missing every relevant document.
For example, five of the 1,406 queries in the published ArguAna test split
have no target in its 8,674-document corpus. They remain in the denominator.
Missing upstream targets stay distinct from documents present in the source
but absent from the selected index. The latter invalidate the run.

Both use the same metrics and paired bootstrap (10,000 resamples, seed
20260922). Decide a comparison before running it, include a control arm that
must come out at 0.0000 when a change should be neutral somewhere, and do not
retune on these judgments.

## SciFact on fsfs 1.13.1

On 2026-12-17 UTC we ran `ablate` offline on the Linux x86-64 release
at `8bb81d0c`, with `indexing.fast_window_max_per_file = 128` and default
deadlines. The [SciFact archive](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip)
had SHA-256 `536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165`.
All 5,183 documents were indexed. The 5,958 windows covered every canonical
character. The test split had 339 positive judgments on 300 queries.

| Stage | Completed | nDCG@10 | MRR@10 | Recall@100 |
|---|---:|---:|---:|---:|
| Lexical | 300 | 0.6526 | 0.6153 | 0.8742 |
| Initial | 300 | 0.5901 | 0.5496 | 0.9197 |
| Refined | 300 | 0.6918 | 0.6568 | 0.9560 |

Relative to lexical, Initial lost 0.0626 nDCG@10. Refined gained 0.0391
(descriptive paired query interval +0.0175 to +0.0612), with 72 wins,
203 ties and 25 losses. These results cover this release and corpus only.

The first run stopped after 137 pairs because the evaluator expected raw
text on the result pages. Queries 637 and 1395 each contain a double space.
Both gained over lexical after refinement (+0.2976 and +0.5000). Initial
tied lexical on both. The complete replay matched the ordered document IDs
of all 411 earlier pages. Only the complete run contributes to the table.
Two further runs of the full arm matched all 600 Initial and Refined pages.

## NFCorpus on fsfs 1.13.1

On 2026-12-17 UTC we repeated the offline SciFact procedure on
[NFCorpus](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nfcorpus.zip)
(archive SHA-256 `efe5be03f8c5b86a5870102d0599d227c8c6e2484328e68c6522560385671b0b`).
The 4,203 windows covered all 5,779,224 canonical characters in 3,633
documents. All 12,334 positive test judgments had a target in the corpus.
Each of two repeat runs at depth 100 matched all 646 ordered Initial
and Refined pages from the first run.

| Stage | Completed | nDCG@10 | MRR@10 | Recall@100 |
|---|---:|---:|---:|---:|
| Lexical | 323 | 0.3051 | 0.5157 | 0.2346 |
| Initial | 323 | 0.2930 | 0.4869 | 0.2392 |
| Refined | 323 | 0.3428 | 0.5567 | 0.3107 |

Relative to lexical, Initial lost 0.0121 nDCG@10. Refined gained 0.0378
(128 wins, 139 ties, 56 losses). With linear gains for the 11,758 grade-one
and 576 grade-two judgments, the Refined gain was 0.0380. The table uses
`2^grade − 1`. The descriptive 95% paired query interval for the Refined
gain (+0.0248 to +0.0514) ignores shared judgments. Connecting queries
that share a relevant document puts 318 of 323 in one component.

At depth ten on this shared host, all 323 calls with `--rerank` reached
the default 300 ms reranking timeout. The evaluator refused the strict
comparison. Ordinary Refined delivered 0.3403 nDCG@10 and the fallback
delivered 0.3394. The ordered pages differed for 244 queries. The run
provides no estimate of completed reranking quality.

We repeated both depth-ten requests with the same binary, models, index
and query order. We allowed 60 seconds each for refinement and reranking.
All 323 requests in each arm completed. The ordered pages matched the
earlier run for all 323 ordinary searches and all 323 comparisons of
the order before reranking against the timeout fallback.

| Depth-ten results | nDCG@10 | MRR@10 | Recall@10 |
|---|---:|---:|---:|
| Ordinary Refined | 0.3403 | 0.5654 | 0.1663 |
| Same request before reranking | 0.3394 | 0.5537 | 0.1669 |
| After reranking | 0.3583 | 0.5844 | 0.1690 |

Enabling reranking gained 0.0180 nDCG@10 over ordinary Refined (113 wins,
127 ties, 83 losses). Reordering the wider pool gained 0.0189 over its own
starting order (112 wins, 121 ties, 90 losses). The descriptive 95%
paired query intervals were +0.0053 to +0.0307 and +0.0059 to +0.0321,
respectively. The same 318-query component limits both comparisons.
On this shared host the reranked requests took 2.03 seconds at the median
and 4.76 seconds at p95. The longer deadlines measure completed reranking
on this workload. The shipping default remains 300 ms for reranking.

## Code search on fsfs 1.13.1

The frozen judgments and the tree searched here have different revisions.
In a full checkout, run these commands from `docs/quality_harness` with
a fresh output path to reproduce the 253 queries byte for byte.

```bash
python3 -B fsfs_code_product_eval.py build --rev 6e9ca0d1 --out rebuilt.jsonl
cmp code_queries.jsonl rebuilt.jsonl
```

That commit has 579 candidate Rust files. The query file has SHA-256
`325571680b84d717a2d397474ae0c8f6ea9ee561200f0cf9e8c781e25c680cb3`.
This match establishes a reproducible input. The original index selection
and phase coverage remain unknown. Building judgments at `be75d713`
instead gives 261 queries, consistent with the record in `6060b0f8`.
The builder reads closed issues from the selected commit. A later
checkout can include newly closed issues for the same historical files.

On 2026-12-17 UTC we ran the default Linux x86-64 release at `8bb81d0c`
offline with potion-multilingual-128M and all-MiniLM-L6-v2. Use
`fsfs_code_product_eval.py materialize --rev be75d713 --out TREE`, then
index that tree twice with separate stores. The only setting in each TOML
file was `indexing.fast_window_max_per_file` set to 1 or 128. Run `ablate`
on each store with the frozen `code_queries.jsonl`, then `compare` with
the prefix store followed by the window store twice. Keep the default
search deadlines for this comparison.

Both indexes included 581 of 582 files and all 164 judged targets.
`crates/frankensearch-rerank/src/test_api.rs` contained only a newline.
The 11,878 windows covered 21,370,742 of 26,917,490 canonical characters.
All 25 files at the 128-window limit had gaps. Each lexical and full
run answered 253 queries at depth 100. Every full request produced
Initial and Refined. The two window arms agreed on the ordered IDs
of all 506 pages. Lexical rankings were identical across indexes.

| Refined nDCG@10 contrast | Mean difference | Descriptive 95% paired query interval |
|---|---:|---:|
| Windows minus lexical (primary) | +0.0044 | −0.0315 to +0.0403 |
| Windows minus prefix | +0.2577 | +0.2113 to +0.3057 |

Against lexical, windows won on 95 queries, tied on 71 and lost on 87.
Connecting queries that share any relevant file produces 17 components.
The largest contains 229 queries. Excluding it leaves 24 queries where
Refined averaged 0.4932 against 0.6838 lexical. The query intervals ignore
that dependence and cannot establish equivalence or a general advantage.

The earlier September window experiment reported 579 files and Refined
nDCG@10 of 0.349 with prefixes and 0.581 with windows, versus 0.590 lexical.
Its per-request phase coverage is unknown. The release run above measures
the frozen queries on a different binary and file selection.

We also compared ordinary Refined with `--rerank` (MS MARCO MiniLM L6 v2)
on the windowed index with a request limit of ten. The host was shared.
Both arms completed refinement on every request at both settings.

| Deadlines | Rerank applied | Ordinary nDCG@10 | Delivered with reranking enabled | Recall@10 ordinary / enabled |
|---|---:|---:|---:|---:|
| Default, 300 ms for reranking | 0/253 | 0.5851 | 0.5983 (fallback) | 0.7025 / 0.7194 |
| Quality and reranking each 60 s | 253/253 | 0.5851 | 0.5176 | 0.7025 / 0.6324 |

Every default rerank timed out. The strict comparison was refused. The
unobserved rerank mean is bounded only by [0, 1]. Even the fallback
pages differed from ordinary Refined on 252 of 253 ordered lists.
Enabling the feature can widen the candidate pool from ten to thirty.

With the longer deadlines, enabling the feature lost 0.0675 nDCG@10
(descriptive query interval −0.1088 to −0.0260), with 85 wins, 55 ties
and 113 losses. The collector used for these runs predates the same-request
control above. These numbers measure the whole switch. They cannot isolate
the cross-encoder's effect on a fixed pool.

A follow-up used the same signed binary, index and 60-second settings.
The evaluator reconstructed the top ten before reranking from the
`original_rank` of each scored candidate. Ten complete batches covered
the first 190 queries in order, excluding one warm-up per process.
All 190 reconstructed orders matched their earlier timeout fallbacks.
Both ordinary and reranked orders also matched the earlier long run.

Host memory exhaustion interrupted the repeat. We excluded the interrupted
attempts and refused a full same-request comparison. With 63 pairs missing
and each unobserved nDCG@10 in [0, 1], the mean change from reordering
alone could range from −0.3129 to +0.1853 (bounds rounded outward).
The default-deadline row above still describes a separate run.

## Historical reproduction environment

These scripts require a separate Python research environment with `model2vec`,
`rank_bm25`, `numpy`, and `snowballstemmer`. They are not part of the Cargo build
or its release gate. From this directory, download BEIR corpora into fresh
directories (do not overwrite existing datasets):

```bash
for ds in scifact nfcorpus arguana scidocs; do
  curl -fSL -A 'frankensearch-quality-harness (+https://github.com/Dicklesworthstone/frankensearch)' \
    "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/$ds.zip" -o "$ds.zip"
  unzip -n "$ds.zip"
done
```

## Run
```bash
python3 beir_eval.py scifact nfcorpus arguana scidocs
```
Reports per corpus: nDCG@10 for the dense tier (model2vec `potion-retrieval-32M` cosine),
the lexical proxy (`rank_bm25` BM25Okapi), and their Python RRF hybrid, plus
`hybrid_ge_best`. That field is an observed comparison, not a guaranteed invariant.

## Historical baseline (2026-07-12, scifact, lowercase ASCII-alphanumeric tokenization)
dense 0.6331 · lexical 0.6523 · hybrid 0.6695 (+0.0172 over best single) · hybrid≥best ✓ —
records hybrid ≥ best single tier for that experiment, with lexical the stronger
tier. The scripts tokenize with `[a-z0-9]+`; they do not use the production
tokenizer. Stem/stop analysis and candidate-pool variants below are further
proxy experiments, not measurements of the Rust quality kernels.

## Stem/stop proxy experiment (`stem_stop.py`)

This script adds Python Snowball English stemming and a fixed stopword set to
the ASCII tokenizer and `rank_bm25` scoring. The historical result (2026-07-12,
300 SciFact queries, nDCG@10) was lexical 0.6523→0.6873 (+5.4%) and hybrid
0.6725→0.6970 (+3.6%). It measures that Python analyzer change. Matching a stemmer
name is not proof of Tantivy tokenizer/scoring parity or Quill conformance;
those require the pinned live oracle and actual Rust execution. These historical
numbers have not been rerun as part of the September documentation correction.
