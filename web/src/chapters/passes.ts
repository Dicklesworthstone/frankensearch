import { budgets, classify as classifyQuery, FULL, NAMES } from "../figures/classify";
import { order, readout, type Doc } from "../figures/fuse";
import { key, row, SLOW, terms, type Recorded } from "../hits";
import { chapterClose, chapterOpen, copy, escape, figure, icon, range, section, seg, type Chapter, type Refs } from "../parts";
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
    "The first pass merges a keyword index with a small, quick embedding model. The second asks a larger model about the leaders and re-ranks them; if it is slow or broken, you keep the first.",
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
    ["fallback", "When a stage fails"],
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
// The figure's data, and its first paint at K = 60, from the same functions it runs in the browser.
const fuseDocs: Doc[] = fuseHits.map((h) => ({ k: key(h), p: short(h.path), l: h.lex, s: h.sem }));
const merged = order(fuseDocs, 60);
const top = merged[0]!.v;
/** A list's part of a bar, as a percentage of the leader's whole score. */
const part = (rank: number | null) => (rank !== null ? (1 / (60 + rank + 1) / top) * 100 : 0);
const fuse = figure({
  name: "fuse",
  todo: "Drag K and watch the merged order.",
  kind: "live",
  note: `The eight documents fsfs returned for “${fuseQuery.q}”, with their real positions in each list; gaps in a list belong to files that didn’t make the final eight. At K = 60, these merged scores equal fsfs’s own to six decimal places.`,
  body: `<div class="fuse" data-hits="${escape(JSON.stringify(fuseDocs))}">
<div class="fuse-controls">${range("k", "K", 1, 200, 1, 60, "60")}<p class="formula">score = <span class="kw">1 / (K + keyword rank)</span> + <span class="mn">1 / (K + meaning rank)</span></p></div>
<div class="fuse-grid"><div class="col"><p class="micro kw">Keyword ranking</p><ol class="ranks">${listOf("lex")}</ol></div><div class="col"><p class="micro mn">Meaning ranking</p><ol class="ranks">${listOf("sem")}</ol></div>
<div class="col merged"><p class="micro">Merged</p><ol class="bars" data-merged>${merged
    .map(
      ({ d, v }, i) =>
        `<li data-key="${escape(d.k)}"><span class="num rk">${i + 1}</span><span class="name">${escape(d.p)}</span><span class="bar"><i class="kw" style="width:${part(d.l)}%"></i><i class="mn" style="width:${part(d.s)}%"></i></span><b class="num">${v.toFixed(6)}</b></li>`,
    )
    .join("")}</ol></div></div>
<p class="readout" data-readout aria-live="polite">${readout(fuseDocs, 60)}</p></div>`,
});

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

/* ---------- Failures ---------- */
type Event = [t: string, phase: string, text: string, tone?: "ok" | "warn" | "bad"];
const scenarios: [id: string, label: string, events: Event[], outcome: string][] = [
  [
    "normal",
    "Everything works",
    [
      ["0.4 ms", "Initial", "Keyword and fast-model rankings merged with RRF.", "ok"],
      ["5.5 ms", "Refined", "MiniLM re-scored the leaders; its score was blended with the fast one (0.7 to 0.3 on a short file) and merged again.", "ok"],
    ],
    "Two rankings. On all three BEIR sets the second scores higher than the first.",
  ],
  [
    "slow",
    "Quality model too slow",
    [
      ["0.4 ms", "Initial", "Delivered as usual.", "ok"],
      ["500 ms", "RefinementFailed", "`error: SearchTimeout`. The default `quality_timeout_ms` is 500.", "warn"],
    ],
    "The caller already holds the Initial results and is told why there is no second ranking.",
  ],
  [
    "missing",
    "No quality model",
    [
      ["0.4 ms", "Initial", "Delivered as usual.", "ok"],
      ["", "Skipped", "`skip_reason = \"no_quality_embedder\"`. `fsfs doctor` reports `semantic.quality_generation` as a warning.", "warn"],
    ],
    "Search works on the first tier until you install the model and re-index.",
  ],
  [
    "fast",
    "Fast-only by choice",
    [
      ["0.4 ms", "Initial", "Delivered as usual.", "ok"],
      ["", "Skipped", "`skip_reason = \"fast_only\"`, set with `--fast-only` or `FRANKENSEARCH_FAST_ONLY=true`.", "ok"],
    ],
    "The lowest latency, at the quality of the first pass.",
  ],
  [
    "lexical",
    "Keyword index fails",
    [
      ["", "Initial", "The vector tiers answer alone; the keyword source contributes nothing.", "warn"],
      ["", "Refined", "Refinement proceeds on the vector candidates.", "ok"],
    ],
    "A broken keyword index lowers ranking quality, and the search still answers.",
  ],
  [
    "vectors",
    "Fast model fails",
    [
      ["", "Initial", "In the library: keyword results only.", "warn"],
      ["", "Error", "fsfs is stricter. Its hybrid modes require an admitted vector generation and the matching fast model, so it returns a typed error; keyword-only search has to be asked for.", "bad"],
    ],
    "No silent downgrade in the shipped CLI.",
  ],
];
const fallback = figure({
  name: "fallback",
  todo: "Break one stage and see what the caller receives.",
  kind: "example",
  note: "From the README’s failure table. Times are the library’s measured medians and the default deadline.",
  body: `${seg(
    "panel",
    "Scenario",
    scenarios.map(([id, label]) => [id, label]),
    "normal",
  )}${scenarios
    .map(
      ([id, , events, outcome], i) =>
        `<div class="events" data-panel="${id}"${i ? " hidden" : ""}><ol>${events
          .map(
            ([t, phase, text, tone]) =>
              `<li class="${tone ?? ""}"><span class="t num">${t || "·"}</span><b>${escape(phase)}</b><p>${copy(text)}</p></li>`,
          )
          .join("")}</ol><p class="outcome">${copy(outcome)}</p></div>`,
    )
    .join("")}`,
});

export const renderPasses = (ref: Refs) =>
  chapterOpen(passes) +
  section({
    id: "pipeline",
    eyebrow: "The whole path",
    title: "One query, *two answers*.",
    kicker: "Two searches run side by side and merge into a first ranking. A stronger model then re-ranks the leaders.",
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
    body: fuse,
    ref,
  }) +
  section({
    id: "refine",
    eyebrow: "Step 3 · Refine the leaders",
    title: "A second opinion *on the top results*.",
    kicker:
      "The quality model re-scores the leaders and its score is blended 70/30 with the fast one (less on long files). Here the first pass missed `rrf.rs`, the file that does the merging; refinement put it fourth.",
    more: ["Score blending", "2. Two-Tier Score Blending"],
    body: refine,
    ref,
  }) +
  section({
    id: "fallback",
    eyebrow: "When a stage fails",
    title: "The first answer *stays*.",
    kicker:
      "The first ranking is delivered before the expensive work starts, so a slow or missing model costs the refinement and nothing else. Every failure has a typed reason.",
    more: ["Failure modes", "Failure Modes and Degradation Behavior"],
    body: fallback,
    layout: "split",
    ref,
  }) +
  chapterClose;
