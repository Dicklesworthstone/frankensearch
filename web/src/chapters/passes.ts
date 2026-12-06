import { budgets, classify as classifyQuery, FULL, NAMES } from "../figures/classify";
import type { FusedRank } from "../client/bridge";
import { merged, merger, parts, readout, type Doc } from "../figures/fuse";
import { key, row, SLOW, terms, type Recorded } from "../hits";
import { chapterClose, chapterOpen, escape, figure, icon, range, section, type Chapter, type Refs } from "../parts";
import data from "../recorded/searches.json";
import { latency } from "../facts";

export const passes: Chapter = {
  id: "passes",
  number: "02",
  label: "How a search runs",
  short: "Two passes",
  colour: "#c4f135",
  title: "Fast first, *better second*.",
  thesis:
    "The first pass merges a keyword index with a small, quick embedding model. A larger model then re-ranks the leaders, and the first answer is yours while the second is on its way.",
  glance: [
    ["0.40 ms", "to the first ranking, library median"],
    ["5.5 ms", "to the refined one, both phases"],
    ["3 of 3", "BEIR sets ranked better than BM25 alone, after refining"],
  ],
  sections: [
    ["pipeline", "The whole path"],
    ["classify", "Read the query"],
    ["fuse", "Merge two rankings"],
    ["refine", "Refine the leaders"],
  ],
};

const queries = data.queries as Recorded[];
const short = (path: string) => path.split("/").slice(-2).join("/");

/* ---------- The whole path ---------- */
const ms = (what: string) => latency.find(([w]) => w === what)![1];
// [x, y, width, colour class, title, detail]
const short2 = (v: string) => v.replace(" ms", "");
const NODES: [number, number, number, string, string, string][] = [
  [0, 112, 170, "q", "Query", "sorted by string rules"],
  [214, 30, 210, "kw", "Quill BM25", `keywords · ${ms("Keyword search (Quill BM25)")}`],
  [214, 194, 210, "mn", "potion-multilingual", `embed ${short2(ms("Embed the query, fast model"))} + search ${ms("Vector search, fast tier")}`],
  [470, 112, 150, "fu", "RRF merge", "by position"],
  [820, 112, 200, "ql", "all-MiniLM-L6-v2", `embed ${ms("Embed the query, quality model")}, re-score`],
];
const node = ([x, y, w, cls, head, detail]: (typeof NODES)[number]) =>
  `<g class="node ${cls}"><rect x="${x}" y="${y}" width="${w}" height="76" rx="14"/><text x="${x + 16}" y="${y + 33}" class="t">${escape(head)}</text><text x="${x + 16}" y="${y + 55}" class="d">${escape(detail)}</text></g>`;
const out = (x: number, cls: string, label: string, time: string) =>
  `<g class="out ${cls}"><rect x="${x}" y="118" width="124" height="64" rx="32"/><text x="${x + 62}" y="144" class="l">${label}</text><text x="${x + 62}" y="166" class="v">${time}</text></g>`;
const WIRES = {
  kw: "M170 150 C196 150 190 68 214 68",
  mn: "M170 150 C196 150 190 232 214 232",
  on: "M620 150 H660 M784 150 H820 M1020 150 H1040",
};
const pipeline = figure({
  name: "pipeline",
  todo: "Follow one query through both passes.",
  kind: "measured",
  note: "Stage times are medians from the committed library receipt: 1,000 documents, warm, release build. The quality model embeds the query once and re-scores only the leading candidates, so the second pass costs about one model call.",
  body: `<div class="pipe"><svg viewBox="0 0 1170 300" aria-hidden="true" class="pipe-map">
<path class="wire kw" d="${WIRES.kw} M424 68 C450 68 444 150 470 150"/><path class="wire mn" d="${WIRES.mn} M424 232 C450 232 444 150 470 150"/><path class="wire on" d="${WIRES.on}"/>
<circle class="pulse kw" r="4.5" style="offset-path:path('${WIRES.kw} H424 C450 68 444 150 470 150 H1040')"/><circle class="pulse mn" r="4.5" style="offset-path:path('${WIRES.mn} H424 C450 232 444 150 470 150 H1040')"/>
${NODES.map(node).join("")}${out(660, "first", "Initial", ms("First ranking delivered"))}${out(1040, "second", "Refined", ms("Refined ranking delivered"))}
<text x="722" y="214" class="note">your code has a ranking</text><text x="1102" y="214" class="note">a better one replaces it</text>
<text x="312" y="290" class="phase">Phase 1 · keyword and meaning, merged</text><text x="930" y="290" class="phase">Phase 2 · a stronger model</text></svg>
<ol class="pipe-steps"><li class="q"><b>Query</b><span>Classified by plain string rules</span></li><li class="pair"><span class="kw"><b>Quill BM25</b><span>Keyword index, ${ms("Keyword search (Quill BM25)")}</span></span><span class="mn"><b>potion-multilingual</b><span>Embed ${ms("Embed the query, fast model")}, search ${ms("Vector search, fast tier")}</span></span></li><li class="fu"><b>RRF merge</b><span>By position</span></li><li class="out first"><b>Initial · ${ms("First ranking delivered")}</b><span>Your code has a ranking</span></li><li class="ql"><b>all-MiniLM-L6-v2</b><span>Embed ${ms("Embed the query, quality model")}, re-score the leaders</span></li><li class="out second"><b>Refined · ${ms("Refined ranking delivered")}</b><span>A better ranking replaces it</span></li></ol></div>`,
});

/* ---------- Classifier ---------- */
const examples = [
  "TwoTierSearcher",
  "src/retry.rs",
  "bd-123",
  "quality_timeout_ms",
  "rank fusion",
  "how does retry backoff work",
  "fn search",
];
// First paint shows what the figure computes for the first example, so nothing changes when it starts.
const firstClass = classifyQuery(examples[0]!);
const [firstLex, firstSem] = budgets(firstClass.cls);
const classify = figure({
  name: "classify",
  todo: "Type a query, or pick one.",
  kind: "live",
  note: "The same rules as `QueryClass::classify` in frankensearch-core, run in your browser. The budgets are the library’s `TwoTierSearcher` at 10 results and the default candidate multiplier of 3. fsfs uses the same classes with its own, wider fan-outs, and adds a low-confidence class that leans on keywords.",
  body: `<div class="classify"><label class="qfield"><span class="sr">Query to classify</span><input type="text" value="${escape(examples[0]!)}" maxlength="120" autocomplete="off" spellcheck="false" data-q></label>
<div class="chips seg" role="group" aria-label="Example queries" data-examples>${examples
    .map((q) => `<button type="button" data-q="${escape(q)}">${escape(q)}</button>`)
    .join("")}</div>
<div class="verdict" aria-live="polite"><p class="micro">Class</p><p class="class" data-class>${NAMES[firstClass.cls]}</p><p class="why" data-why>${escape(firstClass.why)}</p></div>
<div class="budget"><div class="bud keyword"><span>Keyword candidates</span><b class="num" data-lex>${firstLex}</b><i style="--w:${(firstLex / FULL) * 100}%"></i></div><div class="bud meaning"><span>Meaning candidates</span><b class="num" data-sem>${firstSem}</b><i style="--w:${(firstSem / FULL) * 100}%"></i></div></div></div>`,
});

/* ---------- RRF ---------- */
const fuseQuery = queries.find((q) => q.label === "Merging two rankings")!;
const fuseHits = fuseQuery.initial;
const listOf = (side: "lex" | "sem") =>
  fuseHits
    .filter((h) => h[side] !== null)
    .sort((a, b) => a[side]! - b[side]!)
    .map(
      (h) =>
        `<li data-key="${escape(key(h))}" class="${h.both ? "both" : ""}"><span class="num">${h[side]! + 1}</span><span class="name" title="${escape(h.path)}">${escape(short(h.path))}</span></li>`,
    )
    .join("");
/** The figure's eight documents: fsfs's first ranking for one recorded search, with each one's places in its two lists. */
export const fuseDocs: Doc[] = fuseHits.map((h) => ({ k: key(h), p: short(h.path), l: h.lex, s: h.sem }));
/** The fusion figure, first drawn at K = 60 from `rrf_fuse`'s answer, which the build asks of the engine (src/build.ts). */
const fuse = (hits: FusedRank[]) => {
  const ranked = merged(fuseDocs, hits);
  const top = ranked[0]!.v;
  return figure({
    name: "fuse",
    todo: "Drag K and watch the merged order.",
    kind: "live",
    note: `The eight documents fsfs returned for “${fuseQuery.q}”, at their real places in each list; gaps in a list belong to files that didn’t make the final eight. Each K is merged by frankensearch’s own \`rrf_fuse\`, compiled to WebAssembly and run in your browser. At K = 60, its scores equal fsfs’s own to six decimal places.`,
    body: `<div class="fuse" data-hits="${escape(JSON.stringify(fuseDocs))}">
<div class="fuse-controls">${range("k", "K", 1, 200, 1, 60, "60")}<div class="fuse-how"><p class="formula">score = <span class="kw">1 / (K + keyword rank)</span> + <span class="mn">1 / (K + meaning rank)</span></p><p class="by" data-by><span class="reserve"><span class="now">${merger(null)}</span><span class="ghost" aria-hidden="true">${merger(0.55)}</span></span></p></div></div>
<div class="fuse-grid"><div class="col"><p class="micro kw">Keyword ranking</p><ol class="ranks">${listOf("lex")}</ol></div><div class="col"><p class="micro mn">Meaning ranking</p><ol class="ranks">${listOf("sem")}</ol></div>
<div class="col merged"><p class="micro">Merged</p><ol class="bars" data-merged>${ranked
    .map(
      (m, i) =>
        `<li data-key="${escape(m.d.k)}"><span class="num rk">${i + 1}</span><span class="name">${escape(m.d.p)}</span><span class="bar" style="${parts(m, 60, top)}"><i class="kw"></i><i class="mn"></i></span><b class="num">${m.v.toFixed(6)}</b></li>`,
    )
    .join("")}</ol></div></div>
<p class="readout" data-readout aria-live="polite">${readout(ranked, 60)}</p></div>`,
  });
};

/* ---------- Refine: the result list, as it changes ---------- */
const shown = queries.findIndex((q) => q.label === "Merging two rankings");
const listed = queries[shown]!;
const words = terms(listed.q);
const refine = figure({
  name: "replay",
  todo: "Watch the first ranking land, then the refined one.",
  kind: "recorded",
  className: "replay",
  note: `Real fsfs ${data.fsfs} output over ${data.corpus.files} files of this repository, on an ${data.host.replace(", macOS", "")} through fsfs’s warm query daemon. Times are when the calling process received each phase; that clock moves in steps of about 11 ms. Replayed ${SLOW}× slower.`,
  body: `<div class="seg chips" role="group" aria-label="Recorded searches" data-seg="query">${queries
    .map((q, i) => `<button type="button" data-v="${i}" aria-pressed="${i === shown}">${escape(q.label)}</button>`)
    .join("")}</div>
<div class="qbar">${icon("search")}<span class="q-text">${escape(listed.q)}</span><span class="clock num" data-clock><span>${listed.ms.refined.toFixed(1)} ms</span></span></div>
<div class="phases"><div class="track"><i class="fill"></i><span class="tick initial" style="left:${(listed.ms.initial / (listed.ms.refined * 1.25)) * 100}%"><span>Initial</span><b>${Math.round(listed.ms.initial)} ms</b></span><span class="tick refined" style="left:${(listed.ms.refined / (listed.ms.refined * 1.25)) * 100}%"><span>Refined</span><b>${Math.round(listed.ms.refined)} ms</b></span></div><button type="button" class="btn sm" data-again>${icon("redo")}Replay</button></div>
<ol class="hits" aria-label="Results">${listed.refined.map((h, i) => row(h, i + 1, words)).join("")}</ol>
<p class="sr" role="status" data-status></p>
<p class="legend"><span class="src keyword">keyword</span><span class="src meaning">meaning</span><span class="src both">both</span><span class="moved"><span class="mv up">↑2</span> promoted by refinement</span><span class="moved"><span class="mv new">new</span> added by refinement</span></p>`,
});

export const renderPasses = (ref: Refs, fused: FusedRank[]) =>
  chapterOpen(passes) +
  section({
    id: "pipeline",
    eyebrow: "The whole path",
    title: "One query, *two answers*.",
    kicker: "Two searches run side by side and merge into a first ranking, yours before the second pass starts. A stronger model then re-ranks the leaders.",
    more: ["Architecture", "Architecture Breakdown"],
    body: pipeline,
    ref,
  }) +
  section({
    id: "classify",
    eyebrow: "Step 1 · Read the query",
    title: "Names get keywords. *Questions get meaning.*",
    kicker:
      "An identifier such as `TwoTierSearcher` gets more keyword candidates; a question of four or more words gets more meaning candidates. Plain string rules, no model.",
    more: ["Query lifecycle", "Query Lifecycle (Detailed)"],
    body: classify,
    layout: "split",
    ref,
  }) +
  section({
    id: "fuse",
    eyebrow: "Step 2 · Merge two rankings",
    title: "Merge by *position*.",
    kicker:
      "A BM25 score of 15 and a cosine of 0.83 can’t be compared, so reciprocal rank fusion uses positions: each list adds `1 / (K + rank)`. Files both searches found rise to the top.",
    more: ["Reciprocal rank fusion", "1. Reciprocal Rank Fusion (RRF)"],
    body: fuse(fused),
    ref,
  }) +
  section({
    id: "refine",
    eyebrow: "Step 3 · Refine the leaders",
    title: "A second opinion *on the top results*.",
    kicker:
      "The quality model re-scores the leaders and carries up to 70% of the blend. On this search it lifted `rrf.rs`, the file that does the merging, into fourth place.",
    more: ["Score blending", "2. Two-Tier Score Blending"],
    body: refine,
    ref,
  }) +
  chapterClose;
