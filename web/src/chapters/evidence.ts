import { beir, latency } from "../facts";
import { repo } from "../layout";
import { chapterClose, chapterOpen, copy, escape, figure, section, type Chapter, type Refs } from "../parts";

export const evidence: Chapter = {
  id: "evidence",
  number: "05",
  label: "Evidence",
  short: "Evidence",
  colour: "#ff8f6b",
  title: "Measured, *misses included*.",
  thesis:
    "Ranking quality is measured through the shipped `fsfs` binary on public BEIR datasets, with paired bootstrap confidence intervals. Latency comes from committed receipts that name the machine and the corpus. Experiments that lost are written down too: the negative-evidence log has more than 450 entries.",
  sections: [
    ["quality", "Ranking quality"],
    ["latency", "Latency"],
    ["quill", "Keyword engine"],
    ["misses", "What didn’t work"],
  ],
};

const MAX = 0.75;
const quality = figure({
  name: "beir",
  todo: "Compare the three stages on each dataset.",
  kind: "measured",
  note: `nDCG@10 on held-out BEIR test queries through the release \`fsfs\` binary with default settings, 2026-09-22, measured by [the BEIR evaluation harness](${repo}/blob/main/docs/quality_harness/fsfs_beir_product_eval.py). Higher is better.`,
  body: `<div class="beir">${beir
    .map(
      (b) =>
        `<div class="set"><p class="set-name"><b>${b.corpus}</b><small>${b.docs.toLocaleString("en-US")} documents · ${b.queries.toLocaleString("en-US")} queries</small></p>${(
          [
            ["Keyword only", b.lexical, "kw"],
            ["Initial", b.initial, "mn"],
            ["Refined", b.refined, "both"],
          ] as const
        )
          .map(
            ([label, v, cls]) =>
              `<div class="hbar ${cls}"><span>${label}</span><i style="--w:${(v / MAX) * 100}%"></i><b class="num">${v.toFixed(3)}</b></div>`,
          )
          .join("")}</div>`,
    )
    .join("")}</div><p class="legend"><span class="src keyword">Keyword only (Quill BM25)</span><span class="src meaning">Initial (BM25 + fast model)</span><span class="src both">Refined (+ quality model)</span></p>`,
});

const lo = Math.log10(0.01);
const hi = Math.log10(20);
const at = (ms: number) => ((Math.log10(ms) - lo) / (hi - lo)) * 100;
const latencyFig = figure({
  name: "latency",
  todo: "Read the median time of each stage.",
  kind: "measured",
  note: "Medians from the committed receipts library-two-tier-latency-20260903 and fsfs-latency-20260903: release build, AMD Ryzen Threadripper PRO 5975WX, potion-multilingual-128M and all-MiniLM-L6-v2, 1,000 documents (659 KB), 50 timed queries. Refinement ran on 40 of them; keyword search alone answered the 10 short-keyword queries. The RRF row is a benchmark from the performance ledger. Log scale.",
  body: `<div class="lat">${latency
    .map(
      ([what, p50, detail, ms]) =>
        `<div class="lrow${/delivered|daemon/.test(what) ? " key" : ""}"><p><b>${escape(what)}</b><small>${escape(detail)}</small></p><span class="track"><i style="--w:${at(ms)}%"></i></span><b class="num">${p50}</b></div>`,
    )
    .join("")}<div class="lat-axis" aria-hidden="true"><span style="left:${at(0.01)}%">0.01 ms</span><span style="left:${at(0.1)}%">0.1</span><span style="left:${at(1)}%">1</span><span style="left:${at(10)}%">10 ms</span></div></div>`,
});

const misses: [date: string, title: string, text: string][] = [
  [
    "2026-09-22",
    "Reranking stays opt-in",
    "The cross-encoder raised nDCG@10 on NFCorpus by 0.016, did nothing significant on SciFact and lowered ArguAna by 0.013. It also costs hundreds of milliseconds, so it is off by default.",
  ],
  [
    "2026-06-26",
    "ANN is not the default",
    "HNSW against an exact parallel scan at 10,000 documents traded recall for latency without a clear win. Approximate search stays behind a feature flag for larger corpora.",
  ],
  [
    "2026-06-26",
    "Four accumulators, 49% slower",
    "Unrolling the f16 dot product into four accumulators was neutral at 256 dimensions and 1.49× slower at 384. The single accumulator stays, with the measurement beside it.",
  ],
  [
    "2026-06-27",
    "A faster parser that ranked differently",
    "A shortcut for plain queries was 16 to 20 times faster to set up but did not rank exactly like the reference parser. Reverted.",
  ],
];

export const renderEvidence = (ref: Refs) =>
  chapterOpen(evidence) +
  section({
    id: "quality",
    eyebrow: "Ranking quality",
    title: "Better than keywords, *after refinement*.",
    kicker:
      "Refined beats keyword-only BM25 on all three datasets, significantly on each. The first pass alone is mixed: worse on SciFact, level on NFCorpus, better on ArguAna. That is what the second pass is for.",
    more: ["The evaluation in the manual", "Quality and Evaluation Discipline"],
    body: quality,
    ref,
  }) +
  section({
    id: "latency",
    eyebrow: "Latency",
    title: "Where the *milliseconds* go.",
    kicker:
      "The first ranking is ready in 0.40 ms. The quality model’s 5 ms embedding is most of the rest. The README’s design budgets were 15 ms and 150 ms; the receipts beat both by a wide margin. With no daemon running, a cold `fsfs search` took a median 0.75 s in a later measurement that has no receipt yet, nearly all of it start-up. So fsfs keeps a query daemon warm for ten idle minutes.",
    more: ["Every receipt", "Baseline Performance Envelope (Reference)"],
    body: latencyFig,
    ref,
  }) +
  section({
    id: "quill",
    eyebrow: "Keyword engine",
    title: "Its own BM25, *checked against Tantivy*.",
    kicker:
      "Keyword search runs on Quill, a BM25 engine written for frankensearch in Rust with `#![forbid(unsafe_code)]`. Tantivy stays in the repository as the reference: a differential harness, the Quill gauntlet, compares Quill’s results with a pinned Tantivy 0.26.2. Keyword segments are verified when opened, and one that fails is quarantined and rebuilt from your files.",
    more: ["Architecture", "Architecture Breakdown"],
    body: `<ul class="facts reveal"><li><b class="num">0</b><span>lines of unsafe code allowed in Quill</span></li><li><b class="num">0.26.2</b><span>the Tantivy release it is checked against</span></li><li><b class="num">2×</b><span>weight for a match in the file name</span></li></ul>`,
    layout: "split",
    ref,
  }) +
  section({
    id: "misses",
    eyebrow: "Negative results",
    title: "What *didn’t* work.",
    kicker: `Experiments that lost are written down with their numbers, so nobody runs them twice. These four come from the negative-evidence log and the README’s evaluation. [Read NEGATIVE_EVIDENCE.md](${repo}/blob/main/docs/NEGATIVE_EVIDENCE.md).`,
    body: `<ul class="misses">${misses
      .map(
        ([date, t, text]) =>
          `<li class="reveal"><time datetime="${date}">${date}</time><h4>${escape(t)}</h4><p>${copy(text)}</p></li>`,
      )
      .join("")}</ul>`,
    ref,
  }) +
  chapterClose;
