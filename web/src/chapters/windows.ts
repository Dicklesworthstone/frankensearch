import { code } from "../facts";
import { EXAMPLE, laneStyle, posOf, prefixStyle, readings } from "../figures/windows";
import { repo } from "../layout";
import { chapterClose, chapterOpen, figure, range, read, section, seg, type Chapter, type Refs } from "../parts";

export const windows: Chapter = {
  id: "windows",
  number: "02",
  label: "Long files",
  short: "Long files",
  colour: "#5ad7e6",
  title: "Meaning from *every part* of a file.",
  thesis:
    "One vector holds at most 2,000 characters, so a vector made from a file’s opening knows nothing about page twelve. fsfs embeds every part of a long file and ranks it by its best window. On by default.",
  glance: [
    ["128", "overlapping windows per file, at most"],
    [`${code.prefix.refined.toFixed(2)} → ${code.windows.refined.toFixed(2)}`, "nDCG@10 on code, refined: one opening vector → windows"],
    [code.recall.windows.toFixed(2), `recall@100 with windows; keywords alone ${code.recall.keyword.toFixed(2)}`],
  ],
  sections: [
    ["planner", "How a file is cut"],
    ["code", "Measured on code"],
  ],
};

// First paint: the traits.rs example at the full cap, drawn with the figure's own functions.
const first = readings(EXAMPLE, 128);
const chars = EXAMPLE.toLocaleString("en-US");
const planner = figure({
  name: "windows",
  todo: "Change the file’s length and the window cap.",
  kind: "live",
  note: `The plan is fsfs’s own \`plan_for_chars\`, ported line for line. Lengths count the text fsfs indexes, with whitespace collapsed and markup stripped: for \`traits.rs\` that is ${chars} characters, which gives the quality weight of ${first.weight} in the [recorded explanation](#explain) in chapter 4.`,
  body: `<div class="planner"><div class="planner-controls">${seg(
    "preset",
    "Example file",
    [
      ["1800", "A short note"],
      [String(EXAMPLE), "traits.rs"],
      ["1200000", "A 1.2 MB design doc"],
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
    .join("")}</div><div class="prefix" data-prefix style="${prefixStyle(EXAMPLE)}"><span>quality model’s prefix</span></div></div>
<div class="reads">${read("count", "Windows", first.count)}${read("cover", "Characters embedded", first.cover)}${read("gap", "Not embedded", first.missing)}${read("weight", "Quality weight in the blend", first.weight, "of 0.7")}</div>
<p class="sr" aria-live="polite" data-said></p></div>`,
});

const bars: [label: string, value: number, cls: string][] = [
  ["Keyword only (BM25)", code.keyword, "kw"],
  ["Hybrid, prefix only · Initial", code.prefix.initial, "dim"],
  ["Hybrid, prefix only · Refined", code.prefix.refined, "dim"],
  ["Hybrid, 128 windows · Initial", code.windows.initial, "mn"],
  ["Hybrid, 128 windows · Refined", code.windows.refined, "both"],
];
const chart = figure({
  name: "codeeval",
  todo: "Compare hybrid search with and without windows.",
  kind: "measured",
  note: `nDCG@10 on ${code.queries} judged code queries over a ${code.cost.files}-file, ${code.cost.treeMb} MB tree, measured by [the code evaluation harness](${repo}/blob/main/docs/quality_harness/fsfs_code_product_eval.py). The two windowed results sit inside the confidence interval of keyword search. Recall@100 is ${code.recall.windows} with windows against ${code.recall.keyword} for keywords.`,
  body: `<div class="hbars">${bars
    .map(
      ([label, v, cls]) =>
        `<div class="hbar ${cls}"><span>${label}</span><i style="--w:${(v / 0.7) * 100}%"></i><b class="num">${v.toFixed(3)}</b></div>`,
    )
    .join("")}<div class="axis" aria-hidden="true"><span>0</span><span>0.35</span><span>0.70</span></div></div>
<div class="costs"><p class="micro">What windows cost on that tree</p><ul><li><b class="num">${code.cost.indexMb[0]} → ${code.cost.indexMb[1]} MB</b>index size</li><li><b class="num">${code.cost.buildS[0]} → ${code.cost.buildS[1]} s</b>cold build</li><li><b class="num">${code.cost.searchMs[0]} → ${code.cost.searchMs[1]} ms</b>search, both phases</li></ul></div>`,
});

export const renderWindows = (ref: Refs) =>
  chapterOpen(windows) +
  section({
    id: "planner",
    eyebrow: "Fast windows",
    title: "Up to 128 windows *per file*.",
    kicker:
      "Windows are 2,000 characters with 200 of overlap. Past the cap, the first and last stay and the rest spread evenly, with any gap recorded. The quality model still sees one prefix, so its share of the blend shrinks on long files.",
    more: ["Fast windows in the manual", "Fast semantic windows (on by default)"],
    body: planner,
    ref,
  }) +
  section({
    id: "code",
    eyebrow: "Measured on code",
    title: "Why hybrid is *the default*.",
    kicker:
      "From each file’s opening alone, hybrid search scored 0.35 on code; keyword search scored 0.59. With windows it reaches 0.58 and finds more of the relevant files. On short BEIR abstracts, windows change almost nothing.",
    body: chart,
    layout: "split",
    ref,
  }) +
  chapterClose;
