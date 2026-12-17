import { SCAN, type Precision } from "../client/bridge";
import { PRECISION_SET } from "../client/examples";
import { code } from "../facts";
import { PRECISION_CHIPS, rows, STATE } from "../figures/precision";
import { EXAMPLE, laneStyle, posOf, readings } from "../figures/windows";
import { repo } from "../layout";
import { chapterClose, chapterOpen, escape, figure, icon, range, read, section, seg, type Chapter, type Refs } from "../parts";

export const windows: Chapter = {
  id: "windows",
  number: "03",
  label: "Long files",
  short: "Long files",
  colour: "#5ad7e6",
  title: "Meaning from *all through* a file.",
  thesis:
    "The fast tier ranks each file by its best matching passage. By default it embeds up to 128 windows per file. On very long files, some text between windows can go unembedded.",
  glance: [
    ["128", "overlapping windows per file, at most"],
    [`${code.prefix.refined.toFixed(2)} → ${code.windows.refined.toFixed(2)}`, "nDCG@10 on code, refined: one opening vector → windows"],
    [code.recall.windows.toFixed(2), `recall@100 with windows; keywords alone ${code.recall.keyword.toFixed(2)}`],
  ],
  sections: [
    ["planner", "How a file is cut"],
    ["code", "Measured on code"],
    ["precision", "Smaller vectors"],
  ],
};

// First paint: the traits.rs example at the full cap, drawn with the figure's own functions.
const first = readings(EXAMPLE, 128);
const chars = EXAMPLE.toLocaleString("en-US");
const planner = figure({
  name: "windows",
  todo: "Change the file’s length and the window cap.",
  kind: "live",
  note: `The plan is fsfs’s own \`plan_for_chars\`, ported line for line. Lengths count the text fsfs indexes, with whitespace collapsed and markup stripped: \`traits.rs\` is ${chars} characters, the file in the [recorded explanation](#explain) further down.`,
  body: `<div class="planner"><div class="planner-controls">${seg(
    "preset",
    "Example file",
    [
      ["1800", "A short note"],
      [String(EXAMPLE), "traits.rs"],
      ["230000", "A 230 KB design doc"],
    ],
    String(EXAMPLE),
  )}${range("length", "File length", 0, 100, 0.1, Number(posOf(EXAMPLE).toFixed(1)), `${chars} characters`)}${range(
    "cap",
    "Window cap",
    1,
    128,
    1,
    128,
    "128 windows",
  )}</div>
<div class="filebar" aria-hidden="true"><div class="ruler"><span>0</span><span data-end>${chars}</span></div><div class="lanes${first.gap > 0 ? " gappy" : ""}" data-lanes>${first.windows
    .map((w, i) => `<i class="${i % 2 ? "b" : "a"}" style="${laneStyle(w, EXAMPLE)}"></i>`)
    .join("")}</div></div>
<div class="reads">${read("count", "Windows", first.count)}${read("cover", "Text embedded", first.cover)}${read("size", "Window size", first.size, "characters")}${read("whole", "Fully embedded up to", first.whole, "characters")}</div>
<p class="sr" aria-live="polite" data-said></p></div>`,
});

const lift = Math.round((code.windows.refined / code.prefix.refined - 1) * 100);
const pair = (title: string, badge: string, rows: [label: string, value: number, cls: string][], max: number, digits: number) =>
  `<div class="set"><p class="set-name"><b>${title}</b><span class="gain num">${badge}</span></p>${rows
    .map(([label, v, cls]) => `<div class="hbar ${cls}"><span>${label}</span><i style="--w:${(v / max) * 100}%"></i><b class="num">${v.toFixed(digits)}</b></div>`)
    .join("")}</div>`;
const chart = figure({
  name: "codeeval",
  todo: "What windows add on a real code base.",
  kind: "measured",
  note: `fsfs 1.13.1 searched ${code.files} Rust files. All ${code.queries} queries completed both phases. Keyword-only nDCG@10 was ${code.keyword.toFixed(3)}. Most queries shared relevant files, and keyword search led on the 24 outside the largest group. [Results and method](${repo}/blob/main/docs/quality_harness/README.md#code-search-on-fsfs-1131).`,
  body: `<div class="beir code">${pair(
    "Ranking quality, nDCG@10",
    `+${lift}%`,
    [
      ["One vector per file", code.prefix.refined, "dim"],
      ["Up to 128 windows", code.windows.refined, "both"],
    ],
    0.7,
    3,
  )}${pair(
    "Relevant files found, recall@100",
    `+${Math.round((code.recall.windows - code.recall.keyword) * 100)} pts`,
    [
      ["Keyword only", code.recall.keyword, "kw"],
      ["Hybrid with windows", code.recall.windows, "both"],
    ],
    1,
    2,
  )}</div>`,
});

/* ---------- Precision: the same answers from smaller vectors ---------- */
const asked = PRECISION_SET.source.length + PRECISION_SET.std.length;
const { kept } = PRECISION_SET;
/** The figure, first drawn from the build's rankings of its example questions (src/build.ts). */
const precision = (answers: Precision[], items: number, modelMb: number) => {
  const first = answers[0]!;
  // JSON in a script element: only "<" could end it early.
  const data = JSON.stringify(answers.map(({ q, top, names, bytes }) => ({ q, top, names, bytes }))).replaceAll("<", "\\u003c");
  const firsts = Math.min(kept.f16.first, kept.int8.first, kept.fourBit.first);
  return figure({
    name: "precision",
    todo: "Ask a question, then compare the four precisions.",
    kind: "live",
    note: `The Rust standard library’s ${items.toLocaleString("en-US")} items, each embedded as ${first.dimension} numbers by potion-base-8M. The f32 row ranks the vectors exactly as the model wrote them. The f16 row is frankensearch-index’s own search over the vectors it stores. The int8 and 4-bit rows scan one-byte and half-byte copies first, then score the ${SCAN.limit * SCAN.mult} leaders in f16. Each dot is one of the top 10: lit when f32 has that result in the same place, amber when f32 ranks it elsewhere, red when f32’s top 10 lacks it.`,
    body: `<div class="prec"><script type="application/json" data-answers>${data}</script>
<div class="prec-q"><label class="qbox">${icon("search")}<span class="sr">A question for the Rust standard library</span><input type="search" value="${escape(first.q)}" placeholder="Ask the Rust standard library" maxlength="160" autocomplete="off" spellcheck="false" enterkeyhint="search" data-q></label><button type="button" class="btn go sm" data-load>${icon("down")}<span class="lg">Load the model · ${modelMb} MB</span><span class="sm">Load · ${modelMb} MB</span></button></div>
<div class="chips seg live-chips" role="group" aria-label="Example questions" data-examples>${PRECISION_CHIPS.map((q) => `<button type="button" data-q="${escape(q)}">${escape(q)}</button>`).join("")}</div>
<p class="prec-state" data-state aria-live="polite"><span class="reserve"><span class="now">${STATE.built}</span><span class="ghost" aria-hidden="true">${STATE.built}</span></span></p>
<div class="prec-table"><p class="prec-head" aria-hidden="true"><span>Each number</span><span>The ${items.toLocaleString("en-US")} vectors</span><span>Top 10 for “<span data-asked>${escape(first.q)}</span>”, against f32</span></p>
<ol class="prec-rows" data-rows>${rows(first)}</ol></div>
<p class="prec-key" aria-hidden="true"><span><i class="same"></i>Same place as f32</span><span><i class="moved"></i>Another place</span><span><i class="new"></i>Not in f32’s top 10</span></p>
<ul class="prec-tally"><li><b class="num">${kept.f16.ten} / ${asked}</b><span>questions where f16 returned the same ten results as f32</span></li><li><b class="num">${firsts} / ${asked}</b><span>with the same first result, at all three smaller precisions</span></li><li><b class="num">½</b><span>the bytes, stored in f16</span></li></ul></div>`,
  });
};

export const renderWindows = (ref: Refs, answers: Precision[], items: number, modelMb: number) =>
  chapterOpen(windows) +
  section({
    id: "planner",
    eyebrow: "Fast windows",
    title: "Up to 128 windows *per file*.",
    kicker:
      "Each window is 2,000 characters and overlaps the next by 200. Past 128 windows, the first and last stay and the rest spread evenly.",
    more: ["Fast windows in the manual", "Fast semantic windows (on by default)"],
    body: planner,
    ref,
  }) +
  section({
    id: "code",
    eyebrow: "Measured on code",
    title: "What windows added *on this codebase*.",
    kicker: `On ${code.queries} judged queries, windows raised refined nDCG@10 from ${code.prefix.refined.toFixed(2)} to ${code.windows.refined.toFixed(2)} compared with embedding just the opening. The top 100 also included more relevant files on average than keyword search alone.`,
    body: chart,
    layout: "split",
    ref,
  }) +
  section({
    id: "precision",
    eyebrow: "Smaller vectors",
    title: "Smaller vectors, *same answers*.",
    // src/live.test.ts holds "every time": f16 kept the ten results and the first one on every question.
    kicker: `Windows mean more vectors to keep. frankensearch stores each number in 2 bytes instead of 4, so its vectors take half the space, and the answers hold: on ${asked} questions, f16 returned the same ten results as full precision every time, with the same one first.`,
    body: precision(answers, items, modelMb),
    ref,
  }) +
  chapterClose;
