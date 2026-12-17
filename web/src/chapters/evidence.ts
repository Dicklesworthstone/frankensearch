import { beir, latency } from "../facts";
import { repo } from "../layout";
import { chapterClose, chapterOpen, escape, figure, section, type Chapter, type Refs } from "../parts";

/** Relative nDCG@10 gain of the refined ranking over keyword-only BM25. */
const gain = (b: (typeof beir)[number]) => (b.refined / b.lexical - 1) * 100;
const best = beir.reduce((a, b) => (gain(b) > gain(a) ? b : a));

export const evidence: Chapter = {
  id: "evidence",
  number: "06",
  label: "Evidence",
  short: "Evidence",
  colour: "#ff8f6b",
  title: "Every claim, *measured*.",
  thesis:
    "Ranking quality is measured through the shipped `fsfs` binary on public BEIR datasets, and every latency figure comes from a committed receipt that names the machine.",
  glance: [
    [`+${Math.round(gain(best))}%`, `nDCG@10 over BM25 on ${best.corpus}, after refinement`],
    [beir.reduce((n, b) => n + b.queries, 0).toLocaleString("en-US"), `held-out test queries across ${beir.length} public datasets`],
    ["0.40 ms", "to the first ranking, from a committed receipt"],
  ],
  sections: [
    ["quality", "Ranking quality"],
    ["latency", "Latency"],
    ["quill", "Keyword engine"],
  ],
};

const MAX = 0.75;
const quality = figure({
  name: "beir",
  todo: "Refined ranking against keyword-only BM25, per dataset.",
  kind: "measured",
  note: `Historical nDCG@10 on held-out BEIR queries through the release \`fsfs\` binary on September 22, 2026. The original runs don’t show how often refinement finished. [How the current evaluator checks each phase](${repo}/blob/main/docs/quality_harness/README.md).`,
  body: `<div class="beir">${beir
    .map(
      (b) =>
        `<div class="set"><p class="set-name"><b>${b.corpus}</b><small>${b.docs.toLocaleString("en-US")} documents · ${b.queries.toLocaleString("en-US")} queries</small><span class="gain num">+${gain(b).toFixed(1)}%</span></p>${(
          [
            ["Keyword only", b.lexical, "kw"],
            ["frankensearch", b.refined, "both"],
          ] as const
        )
          .map(
            ([label, v, cls]) =>
              `<div class="hbar ${cls}"><span>${label}</span><i style="--w:${(v / MAX) * 100}%"></i><b class="num">${v.toFixed(3)}</b></div>`,
          )
          .join("")}</div>`,
    )
    .join("")}</div><p class="legend"><span class="src keyword">Keyword only (Quill BM25)</span><span class="src both">frankensearch, refined</span></p>`,
});

const lo = Math.log10(0.01);
const hi = Math.log10(20);
const at = (ms: number) => ((Math.log10(ms) - lo) / (hi - lo)) * 100;
const latencyFig = figure({
  name: "latency",
  todo: "Read the median time of each stage.",
  kind: "measured",
  note: "Medians from the committed receipts library-two-tier-latency-20260903 and fsfs-latency-20260903: release build, AMD Ryzen Threadripper PRO 5975WX, potion-multilingual-128M and all-MiniLM-L6-v2, 1,000 documents (659 KB), 50 timed queries. The RRF row is a benchmark from the performance ledger. Log scale.",
  body: `<div class="lat">${latency
    .map(
      ([what, p50, detail, ms]) =>
        `<div class="lrow${/delivered|daemon/.test(what) ? " key" : ""}"><p><b>${escape(what)}</b><small>${escape(detail)}</small></p><span class="track"><i style="--w:${at(ms)}%"></i></span><b class="num">${p50}</b></div>`,
    )
    .join("")}<div class="lat-axis" aria-hidden="true"><span style="left:${at(0.01)}%">0.01 ms</span><span style="left:${at(0.1)}%">0.1</span><span style="left:${at(1)}%">1</span><span style="left:${at(10)}%">10 ms</span></div></div>`,
});

export const renderEvidence = (ref: Refs) =>
  chapterOpen(evidence) +
  section({
    id: "quality",
    eyebrow: "Ranking quality",
    title: "Keyword and hybrid rankings *on BEIR*.",
    kicker: "The September experiment reported higher refined scores than keyword-only BM25 on all three datasets. Initial results trailed BM25 on two of them.",
    more: ["The evaluation in the manual", "Quality and Evaluation Discipline"],
    body: quality,
    ref,
  }) +
  section({
    id: "latency",
    eyebrow: "Latency",
    title: "Where the *milliseconds* go.",
    kicker:
      "A first ranking in 0.40 ms and a refined one in 5.5 ms, far inside the 15 ms and 150 ms design budgets. fsfs keeps a query daemon warm, so searches skip start-up.",
    more: ["Every receipt", "Baseline Performance Envelope (Reference)"],
    body: latencyFig,
    ref,
  }) +
  section({
    id: "quill",
    eyebrow: "Keyword engine",
    title: "Its own BM25, *checked against Tantivy*.",
    kicker:
      "Quill is a BM25 engine written for frankensearch with `#![forbid(unsafe_code)]`. A differential harness checks its results against a pinned Tantivy, and a segment that fails its check on open is rebuilt from your files.",
    more: ["Architecture", "Architecture Breakdown"],
    body: `<ul class="facts reveal"><li><b class="num">0</b><span>lines of unsafe code allowed in Quill</span></li><li><b class="num">0.26.2</b><span>the Tantivy release it is checked against</span></li><li><b class="num">2×</b><span>weight for a match in the file name</span></li></ul>`,
    layout: "split",
    ref,
  }) +
  chapterClose;
