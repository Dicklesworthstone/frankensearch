import { budgets, classify as classifyQuery, FULL, NAMES } from "../figures/classify";
import { order, readout, type Doc } from "../figures/fuse";
import { key, source, type Hit, type Recorded } from "../hits";
import { chapterClose, chapterOpen, copy, escape, figure, range, read, section, seg, type Chapter, type Refs } from "../parts";
import data from "../recorded/searches.json";

export const passes: Chapter = {
  id: "passes",
  number: "01",
  label: "How a search runs",
  short: "Two passes",
  colour: "#c4f135",
  title: "Fast first, *better second*.",
  thesis:
    "Every search has two passes. The first merges what a keyword index and a small, quick embedding model found, and returns it. The second asks a larger model about the leaders and re-ranks them. If the second pass is slow or broken, you still have the first.",
  sections: [
    ["classify", "Read the query"],
    ["fuse", "Merge two rankings"],
    ["refine", "Refine the leaders"],
    ["fallback", "When a stage fails"],
  ],
};

const queries = data.queries as Recorded[];
const short = (path: string) => path.split("/").slice(-2).join("/");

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
  note: "The same rules as `QueryClass::classify` in frankensearch-core, run in your browser. The budgets assume a 10-result search and the default candidate multiplier of 3.",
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

/* ---------- Refine: Initial against Refined ---------- */
const ROW = 34;
function slope(q: Recorded, shown: boolean) {
  const after = new Map(q.refined.map((h, i) => [key(h), i]));
  const before = new Map(q.initial.map((h, i) => [key(h), i]));
  const n = Math.max(q.initial.length, q.refined.length);
  const height = n * ROW;
  const lines = q.initial
    .map((h, i) => {
      const j = after.get(key(h));
      const y1 = i * ROW + ROW / 2;
      if (j === undefined) return `<path class="gone" d="M0 ${y1}h18"/>`;
      const y2 = j * ROW + ROW / 2;
      // Only climbs are marked: a newcomer above pushes everything else down one place.
      const cls = j < i ? "up" : "same";
      return `<path class="${cls}" d="M0 ${y1}C50 ${y1} 50 ${y2} 100 ${y2}"/>`;
    })
    .join("");
  const side = (hits: Hit[], other: Map<string, number>, right: boolean) =>
    hits
      .map((h, i) => {
        const s = source(h);
        const fresh = right && !other.has(key(h));
        const gone = !right && !after.has(key(h));
        return `<li class="${fresh ? "fresh" : ""}${gone ? "gone" : ""}"><span class="dot ${s}" title="${s}"></span><span class="name">${escape(short(h.path))}</span>${fresh ? '<span class="tagnew">new</span>' : ""}</li>`;
      })
      .join("");
  return `<div class="slope" data-panel="${escape(q.label)}"${shown ? "" : " hidden"}><div class="slope-col"><p class="micro">Initial · ${Math.round(q.ms.initial)} ms</p><ol style="--row:${ROW}px">${side(q.initial, after, false)}</ol></div><svg viewBox="0 0 100 ${height}" preserveAspectRatio="none" style="--rows:${n}" aria-hidden="true">${lines}</svg><div class="slope-col"><p class="micro">Refined · ${Math.round(q.ms.refined)} ms</p><ol style="--row:${ROW}px">${side(q.refined, before, true)}</ol></div></div>`;
}
const changed = queries.filter((q) => q.refined.some((h, i) => key(h) !== key(q.initial[i] ?? h)));
const refine = figure({
  name: "slope",
  todo: "Pick a search to compare its two rankings.",
  kind: "recorded",
  note: "Recorded with the replay above. A dot’s colour is the search that found the file: amber for keyword, cyan for meaning, lime for both. Lime lines are files the quality model promoted; a file marked new entered the ranking in the second pass.",
  body: `${seg(
    "panel",
    "Recorded search",
    changed.map((q) => [q.label, q.label]),
    "Merging two rankings",
  )}${changed.map((q) => slope(q, q.label === "Merging two rankings")).join("")}`,
});

/* ---------- Failures ---------- */
type Event = [t: string, phase: string, text: string, tone?: "ok" | "warn" | "bad"];
const scenarios: [id: string, label: string, events: Event[], outcome: string][] = [
  [
    "normal",
    "Everything works",
    [
      ["0.4 ms", "Initial", "Keyword and fast-model rankings merged with RRF.", "ok"],
      ["5.5 ms", "Refined", "MiniLM re-scored the leaders; blended 0.7 quality, 0.3 fast; merged again.", "ok"],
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
    id: "classify",
    eyebrow: "Step 1 · Read the query",
    title: "Names get keywords. *Questions get meaning.*",
    kicker:
      "Before searching, frankensearch decides what kind of query it has. An identifier such as `TwoTierSearcher` or `bd-123` doubles the keyword budget and halves the meaning budget; a question of four or more words does the reverse. The rules are plain string checks; no model is involved.",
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
      "A BM25 score of 15 and a cosine similarity of 0.83 can’t be compared. Reciprocal rank fusion ignores both numbers and uses positions: each list a document appears in adds `1 / (K + rank)`, with ranks counted from 1. Documents that both searches found rise to the top, and ties break the same way every time.",
    more: ["Reciprocal rank fusion", "1. Reciprocal Rank Fusion (RRF)"],
    body: fuse,
    ref,
  }) +
  section({
    id: "refine",
    eyebrow: "Step 3 · Refine the leaders",
    title: "A second opinion *on the top results*.",
    kicker:
      "The quality model (all-MiniLM-L6-v2, 384 dimensions) embeds the query and re-scores the leading candidates. Its score is blended 70/30 with the fast model’s, and the lists are merged again. Asked to “merge ranked lists from keyword search and vector search”, the first pass missed `rrf.rs`, the file that does exactly that. Refinement put it fourth.",
    more: ["Score blending", "2. Two-Tier Score Blending"],
    body: refine,
    ref,
  }) +
  section({
    id: "fallback",
    eyebrow: "When a stage fails",
    title: "The first answer *stays*.",
    kicker:
      "Each failure has a defined outcome and a typed reason. The first ranking is delivered before the expensive work starts, so a slow or missing model costs you the refinement and nothing else.",
    more: ["Failure modes", "Failure Modes and Degradation Behavior"],
    body: fallback,
    layout: "split",
    ref,
  }) +
  chapterClose;
