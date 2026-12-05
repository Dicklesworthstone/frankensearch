import { repo } from "../layout";
import { chapterClose, chapterOpen, escape, figure, section, seg, type Chapter, type Refs } from "../parts";
import explain from "../recorded/explain.json";
import formats from "../recorded/formats.json";

export const agents: Chapter = {
  id: "agents",
  number: "04",
  label: "For agents",
  short: "Agents",
  colour: "#ffb347",
  title: "Output an agent *can act on*.",
  thesis:
    "Coding agents call `fsfs` like any other command and get stable field names, a stream that delivers the first ranking before the second exists, and the arithmetic behind any result.",
  glance: [
    ["6", "output shapes, from a terminal table to compact TOON"],
    [`${Math.round((formats.ten.compact / formats.ten.json) * 100)}%`, "the size of full JSON that `--compact` sends, at ten hits"],
    ["4", "error fields an agent can act on: code, setting, exit status, next step"],
  ],
  sections: [
    ["formats", "Output formats"],
    ["explain", "Explanations"],
    ["errors", "Errors"],
  ],
};

const n = (v: number) => v.toLocaleString("en-US");
const bytes = (s: string) => new TextEncoder().encode(s).length;
const shapes: [id: keyof typeof formats, label: string, flag: string, wrap?: boolean][] = [
  ["table", "Table", "(default in a terminal)"],
  ["json", "JSON", "--format json"],
  ["jsonl", "JSONL stream", "--stream --format jsonl", true],
  ["toon", "TOON", "--format toon"],
  ["compact", "Compact JSON", "--format json --compact", true],
  ["compact_toon", "Compact TOON", "--format toon --compact"],
];
const widest = Math.max(...shapes.map(([id]) => bytes(formats[id] as string)));
const formatFig = figure({
  name: "formats",
  todo: "Switch between output formats.",
  kind: "recorded",
  note: `Recorded with \`fsfs search "${formats.query}" --limit 3\`. At ten hits, compact JSON is ${n(formats.ten.compact)} bytes against ${n(formats.ten.json)} for full JSON. The JSONL stream shown here was a replay from the daemon’s cache, and says so in its second line.`,
  body: `${seg(
    "panel",
    "Output format",
    shapes.map(([id, label]) => [id, label]),
    "json",
  )}${shapes
    .map(([id, , flag, wrap]) => {
      const text = formats[id] as string;
      return `<div class="shape" data-panel="${id}"${id === "json" ? "" : " hidden"}><p class="shape-head"><code>${escape(flag)}</code><span class="size"><i style="--w:${(bytes(text) / widest) * 100}%"></i><b class="num">${n(bytes(text))} bytes</b></span></p><pre class="out${wrap ? " wrap" : ""}" tabindex="0"><code>${escape(text.trimEnd())}</code></pre></div>`;
    })
    .join("")}`,
});

/* ---------- Explain ---------- */
const r = explain.ranking;
const lexical = r.components.find((c) => c.source === "lexical_bm25")!;
const fast = r.components.find((c) => c.source === "semantic_fast")!;
const quality = r.components.find((c) => c.source === "semantic_quality")!;
const words = (lexical.terms ?? []).filter((t) => t.field === "content" && t.score > 0);
const top = Math.max(...words.map((t) => t.score));
const byFreq = [...words].sort((a, b) => a.doc_freq - b.doc_freq);
const rare = byFreq[0]!;
const common = byFreq.at(-1)!;
const k = r.fusion.rrf.k;
const picture = `<div class="why"><p class="why-doc"><span class="micro">Result ID 1</span><b>${escape(r.doc_id)}</b><span class="num">final score ${r.final_score.toFixed(6)}</span></p><div class="why-grid">
<section class="why-col kw"><h4>Keyword · BM25 <b class="num">${lexical.raw_score.toFixed(2)}</b></h4><ul class="terms">${words
  .map(
    (t) =>
      `<li><span class="w">${escape(t.term)}</span><span class="bar"><i style="--w:${(t.score / top) * 100}%"></i></span><b class="num">${t.score.toFixed(2)}</b><small class="num">${n(t.doc_freq)} files</small></li>`,
  )
  .join("")}</ul><p class="why-note">Rare words count most: “${escape(rare.term)}” appears in ${n(rare.doc_freq)} files, “${escape(common.term)}” in ${n(common.doc_freq)}.</p></section>
<section class="why-col mn"><h4>Meaning</h4><dl class="tiers"><div><dt>Fast model</dt><dd><b class="num">${fast.normalized_score!.toFixed(3)}</b><small>weight ${fast.weight.toFixed(3)}</small></dd></div><div><dt>Quality model</dt><dd><b class="num">${quality.normalized_score!.toFixed(3)}</b><small>weight ${quality.weight.toFixed(3)}</small></dd></div><div class="sum"><dt>Blend</dt><dd><b class="num">${r.fusion.semantic_score.toFixed(3)}</b></dd></div></dl><p class="why-note">The quality weight is ${quality.weight.toFixed(3)} instead of 0.7: the quality model gets one 2,000-character prefix, about ${Math.round((quality.weight / 0.7) * 100)}% of the text the fast windows cover in this long file.</p></section>
<section class="why-col fuse"><h4>Merge · RRF, K = ${k}</h4><dl class="tiers"><div><dt>Keyword rank ${r.fusion.lexical_rank + 1}</dt><dd><b class="num">${r.fusion.rrf.lexical.toFixed(6)}</b><small>1 / (${k} + ${r.fusion.lexical_rank + 1})</small></dd></div><div><dt>Meaning rank ${r.fusion.semantic_rank + 1}</dt><dd><b class="num">${r.fusion.rrf.vector.toFixed(6)}</b><small>1 / (${k} + ${r.fusion.semantic_rank + 1})</small></dd></div><div class="sum"><dt>Score</dt><dd><b class="num">${r.fusion.fused_score.toFixed(6)}</b></dd></div></dl><p class="why-note">Found by both searches, so it outranks files that one search placed first.</p></section></div></div>`;
const explainFig = figure({
  name: "explain",
  todo: "Read how one result was scored.",
  kind: "recorded",
  note: "Recorded with `fsfs explain 1` after a `--limit 10` search for “refuse to mix vectors from two different embedding models”. A larger limit gathers more candidates, which is why its order can differ from the eight-result replay at the top of the page. The picture is drawn from the JSON form of the same explanation.",
  body: `${seg(
    "panel",
    "View",
    [
      ["picture", "Picture"],
      ["text", "fsfs explain output"],
    ],
    "picture",
  )}<div data-panel="picture">${picture}</div><div data-panel="text" hidden><pre class="out" tabindex="0"><code>${escape(explain.table.trimEnd())}</code></pre></div>`,
});

/* ---------- Errors ---------- */
const error = JSON.parse(formats.error) as { error: Record<string, string | number> };
// A suggestion is advice ending in a command; the callout shows the command.
const callouts: [field: string, text: string, line: "first" | "last"][] = [
  ["code", "A stable code to branch on.", "first"],
  ["field", "The setting at fault.", "first"],
  ["exit_code", "The process exit status, for scripts.", "first"],
  ["suggestion", "What to run next.", "last"],
];
const errorFig = figure({
  name: "errors",
  todo: "Read an error the way an agent does.",
  kind: "recorded",
  note: "Recorded by searching a directory with no index in it, with `--format json`.",
  body: `<div class="errshow"><pre class="out wrap" tabindex="0"><code>${escape(formats.error.trimEnd())}</code></pre><ul class="callouts">${callouts
    .map(([f, text, line]) => {
      const value = error.error[f];
      if (value === undefined) throw new Error(`The recorded error has no "${f}" field.`);
      const lines = String(value).split("\n");
      return `<li><code>${f}</code><b>${escape((line === "last" ? lines.at(-1) : lines[0])!)}</b><span>${escape(text)}</span></li>`;
    })
    .join("")}</ul></div>`,
});

export const renderAgents = (ref: Refs) =>
  chapterOpen(agents) +
  section({
    id: "formats",
    eyebrow: "Output formats",
    title: "One answer, *six shapes*.",
    kicker:
      "`--format` picks table, JSON, JSONL, TOON or CSV; `--stream` sends each phase as it lands; `--compact` keeps only id, path, score, rank, snippet and line. Full payloads carry a version, `v`.",
    more: ["Which format to use", "Which output format should agents use?"],
    body: formatFig,
    ref,
  }) +
  section({
    id: "explain",
    eyebrow: "Explanations",
    title: "Every score, *taken apart*.",
    kicker:
      "`fsfs explain 1` takes a result apart: each word’s BM25 share, both models’ similarity and weight, and the merge. `fsfs search --explain` attaches it to every hit.",
    more: ["Explain in the manual", "CLI At A Glance"],
    body: explainFig,
    ref,
  }) +
  section({
    id: "errors",
    eyebrow: "Errors",
    title: "Failures that say *what to do next*.",
    kicker: `Errors come in the same envelope as results, so an agent can branch on the code and run the suggested next command. See the [Claude Code tutorial](${repo}/blob/main/docs/tutorials/searching-from-claude-code.md).`,
    body: errorFig,
    layout: "split",
    ref,
  }) +
  chapterClose;

