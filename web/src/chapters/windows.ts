import { code } from "../facts";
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
    "Embedding models read about 2,000 characters at a time, so a vector made from the start of a file knows nothing about page twelve. fsfs embeds each file as overlapping windows, up to 128 of them, and ranks the file by its best window. It’s on by default.",
  sections: [
    ["planner", "How a file is cut"],
    ["code", "Measured on code"],
  ],
};

/** The file-length slider is logarithmic: 0..100 maps to 500..2,000,000 characters. */
export const LENGTH = { min: 500, max: 2_000_000 };
const lengthAt = (p: number) => Math.round(LENGTH.min * (LENGTH.max / LENGTH.min) ** (p / 100));
const posOf = (chars: number) => (Math.log(chars / LENGTH.min) / Math.log(LENGTH.max / LENGTH.min)) * 100;

const planner = figure({
  name: "windows",
  todo: "Change the file’s length and the window cap.",
  kind: "live",
  note: "The plan is fsfs’s own `plan_for_chars`, ported line for line. Lengths count the file’s text after whitespace is collapsed: for `traits.rs` that is 90,873 characters, which gives the same quality weight, 0.015, as the [recorded explanation](#explain) in chapter 4.",
  body: `<div class="planner"><div class="planner-controls">${seg(
    "preset",
    "Example file",
    [
      ["1800", "A short note"],
      ["90873", "traits.rs"],
      ["1200000", "A 1.2 MB design doc"],
    ],
    "90873",
  )}${range("length", "File length", 0, 100, 0.1, Number(posOf(90873).toFixed(1)), "90,873 characters")}${range(
    "cap",
    "Window cap",
    1,
    128,
    1,
    128,
    "128 windows",
  )}</div>
<div class="filebar" aria-hidden="true"><div class="ruler"><span>0</span><span data-end>90,873</span></div><div class="lanes" data-lanes></div><div class="prefix" data-prefix><span>quality model reads this much</span></div></div>
<div class="reads">${read("count", "Windows", "51")}${read("cover", "Characters embedded", "100%")}${read("gap", "Not embedded", "0")}${read("weight", "Quality weight in the blend", "0.015", "of 0.7")}</div>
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
      "Windows are 2,000 characters long and overlap by 200. Past the cap, fsfs keeps the first and last windows and spreads the rest evenly; the gaps are recorded, so the index never claims coverage it doesn’t have. The quality model still reads one 2,000-character prefix, so on a long file its share of the blend shrinks to match.",
    more: ["Fast windows in the manual", "Fast semantic windows (on by default)"],
    body: planner,
    ref,
  }) +
  section({
    id: "code",
    eyebrow: "Measured on code",
    title: "Why hybrid is *the default*.",
    kicker:
      "With vectors of file openings only, hybrid search scored far below plain keyword search on code. With windows it matches keyword search and finds more of the relevant files. On BEIR’s abstract-length documents, windows move Refined by less than 0.002.",
    body: chart,
    layout: "split",
    ref,
  }) +
  chapterClose;

export const forTests = { lengthAt, posOf };
