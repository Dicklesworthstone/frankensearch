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
  Materialize the tree at a revision, index it, then `ablate` (lexical vs
  Initial vs Refined) or `compare` arms that each name their own binary, index
  and config. The historical default run on be75d713 reported lexical 0.569,
  Initial 0.305 and Refined 0.348 nDCG@10. Earlier scripts could substitute
  Initial for an absent or empty Refined page. Those aggregates alone cannot
  establish phase coverage.

The default comparison requires successful replies matching the query and
mode, ordered phases and actual reranker application where requested.
The model, candidate budget, score count and ranked paths must support an
applied rerank. A scored head can extend beyond the returned page. An
empty Refined ranking earns zero. Missing stages or service errors invalidate
the comparison and return exit 2. The rerank comparison uses depth ten,
including recall. The other commands request 100 hits.

Use `--delivered` on an evaluation command to measure the page a user
received. A failed refinement retains Initial. An explicit service error
contributes zero in that report. All judged queries stay in the denominator.
The delivered report omits significance tests. A malformed, truncated or
unmatched response invalidates either mode. Both v45 and v47 echo the query
and mode without a request ID, so the evaluator sends one request at a time.
It limits each frame to 16 MiB and each request to 120 seconds.

Save stderr separately as JSONL. It includes hashed query IDs, phase counts,
policy and model fingerprints, warm-up status and reason codes. Use opaque
arm labels. The selection digest covers FSFS-CURRENT when present. A null
digest denotes a legacy root with no such pointer. Keep an independent
corpus and index manifest for a decision run. Run the protocol checks from
the repository root with
`python3 -B -m unittest discover -s docs/quality_harness -p 'test_fsfs_product_eval.py'`.

To compare both evaluators with independent replies from an installed binary,
set `FSFS_EVAL_BINARY` and `FRANKENSEARCH_MODEL_DIR` before running the same
command. The offline test needs Potion, MiniLM and the MS MARCO reranker.
It prints the location of its temporary store and raw synthetic evidence.
The five documents and single judgment check accounting only. The test
also checks fast-only and empty-model refusals for both evaluators, including
a paired comparison with one incomplete arm. Rerank timing goes to stderr
with the other request evidence, even when scoring fails.

Use a fresh output directory for BEIR materialization. Document IDs must
be single filenames and existing documents are never overwritten.

Both use the same metrics and paired bootstrap (10,000 resamples, seed
20260922). Decide a comparison before running it, include a control arm that
must come out at 0.0000 when a change should be neutral somewhere, and do not
retune on these judgments.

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
