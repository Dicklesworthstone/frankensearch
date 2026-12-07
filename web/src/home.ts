import { agents, renderAgents } from "./chapters/agents";
import { live, renderLive, type Live } from "./chapters/live";
import { evidence, renderEvidence } from "./chapters/evidence";
import { passes, renderPasses } from "./chapters/passes";
import { renderStart, start } from "./chapters/start";
import { renderTrust, trust } from "./chapters/trust";
import { renderWindows, windows } from "./chapters/windows";
import { version } from "./docs";
import { install } from "./facts";
import { tally } from "./figures/map";
import { SLOW, type Recorded } from "./hits";
import { repo } from "./layout";
import { media } from "./media";
import { command, copy, escape, icon, title, type Refs } from "./parts";
import map from "./recorded/map.json";
import data from "./recorded/searches.json";

export const chapters = [live, passes, windows, trust, agents, evidence, start];

export const homeNav = chapters
  .map(
    (c) =>
      `<a href="#${c.id}" data-spy="${c.id}" style="--chapter:${c.colour}"><span class="joint" aria-hidden="true"></span>${c.short}</a>`,
  )
  .join("");


const queries = data.queries as Recorded[];
const first = queries[0]!;

/** The four numbers under the hero. Each opens the part of the page that backs it. */
const stats: [n: string, label: string, note: string, to: string][] = [
  ["0.40 ms", "first ranking", "Median, library, 1,000 documents, keyword and meaning merged.", "#latency"],
  ["5.5 ms", "refined ranking", "Median with the quality model re-scoring the leaders.", "#latency"],
  ["3 of 3", "BEIR sets improved", "Refined beats keyword-only search on SciFact, NFCorpus and ArguAna.", "#quality"],
  ["0", "API keys required", "Indexing and search run on your machine. Documents never leave it.", "#start"],
];

/** The first frame of the map, drawn by `bun run stills`, shown until the canvas takes over. */
function poster() {
  const wide = media("map.webp");
  const tall = media("map-tall.webp");
  if (!wide) return "";
  return `<picture>${tall ? `<source media="(max-width: 999px)" srcset="${tall}">` : ""}<img src="${wide}" alt="" width="1920" height="992" fetchpriority="high" decoding="async"></picture>`;
}

const t = tally(first);
/**
 * The console replays recorded searches, and its query line is a search box: a question typed there is asked of the
 * page's engine, which lights the files that hold the answers (figures/map.ts). `data-wasm` is the engine's download,
 * in MB, for the line that says it is starting.
 */
const hero = (l: Live) => `
<section class="hero" aria-labelledby="hero-title" data-fig="map" data-phase="refined" data-wasm="${(l.wasmGzip / 1e6).toFixed(1)}">
<div class="scene">${poster()}<canvas aria-hidden="true"></canvas><div class="labels" aria-hidden="true"></div><div class="tip" hidden></div></div>
<div class="wrap hero-copy"><p class="pill"><span class="joint on" aria-hidden="true"></span>Hybrid search for Rust<i></i><span class="pill-v">fsfs ${version}</span></p>
<h1 class="d1" id="hero-title">${title("Find it without knowing *what it’s called*.")}</h1>
<p class="lede">frankensearch ranks files by their words and their meaning, on your own machine. It answers twice: a first ranking right away, then a better one from a stronger model milliseconds later.</p>
<div class="cta"><a class="btn go" href="#live">Try it in your browser${icon("down")}</a><a class="btn" href="#start">${icon("terminal")}Install fsfs</a></div>
${command(install, "Copy the install command")}</div>
<div class="wrap console-wrap"><div class="console">
<div class="console-pick"><p class="micro">Replay a recorded search</p><div class="seg chips" role="group" aria-label="Recorded searches" data-seg="query">${queries
  .map((q, i) => `<button type="button" data-v="${i}" aria-pressed="${i === 0}">${escape(q.label)}</button>`)
  .join("")}</div></div>
<div class="console-run"><p class="qline">${icon("search")}<span class="ask-field"><label class="sr" for="hero-ask">Ask frankensearch’s source a question</label><input type="search" id="hero-ask" data-ask placeholder="Ask your own question" maxlength="160" autocomplete="off" spellcheck="false" enterkeyhint="search" aria-describedby="hero-ask-how"><span class="q-text">${escape(first.q)}</span></span><span class="clock num" data-clock><span>${first.ms.refined.toFixed(1)} ms</span></span><span class="sr" id="hero-ask-how">Searches in your browser and lights the files that answer on the map. Escape goes back to the recorded searches.</span></p>
<div class="phases"><div class="track"><i class="fill"></i><span class="tick initial" style="left:${(first.ms.initial / (first.ms.refined * 1.25)) * 100}%"><span>Initial</span><b>${Math.round(first.ms.initial)} ms</b></span><span class="tick refined" style="left:${(first.ms.refined / (first.ms.refined * 1.25)) * 100}%"><span>Refined</span><b>${Math.round(first.ms.refined)} ms</b></span></div><button type="button" class="again" data-again aria-label="Replay this search">${icon("redo")}${icon("cross")}</button></div></div>
<div class="console-out"><p class="tally"><b class="num" data-tally="results">${t.results}</b> <span data-tally="noun">${t.results === 1 ? "result" : "results"}</span> <span data-tally="moved">${[t.promoted && `${t.promoted} promoted`, t.added && `${t.added} new`].filter(Boolean).join(" · ") || "order held"}</span></p>
<div class="tallybar" aria-hidden="true"><i data-bar="both" style="flex-grow:${t.both}"></i><i data-bar="keyword" style="flex-grow:${t.keyword}"></i><i data-bar="meaning" style="flex-grow:${t.meaning}"></i></div>
<p class="tallykeys"><span class="both"><b data-tally="both">${t.both}</b> both</span><span class="keyword"><b data-tally="keyword">${t.keyword}</b> keyword</span><span class="meaning"><b data-tally="meaning">${t.meaning}</b> meaning</span><button type="button" class="add-meaning" data-add-meaning>Add meaning · ${Math.round(l.model.bytes / 1e6)} MB</button></p></div>
<button type="button" class="console-pause" data-pause aria-pressed="false" aria-label="Pause the map">${icon("pause")}${icon("play")}</button></div>
<p class="console-note">${copy(
  `Every dot is one of the ${map.files.length} files in this repository, placed by its fsfs embedding; colour is the crate it lives in. Drag to turn it. Each chip replays a recorded fsfs ${data.fsfs} search, ${SLOW}× slower. Type your own question and frankensearch’s first pass answers it in your browser, over the ${l.items.toLocaleString("en-US")} documented functions and types in its source.`,
)}<span class="sr" role="status" data-status></span></p></div>
</section>
<div class="wrap"><ul class="stats">${stats
  .map(([n, label, note, to]) => `<li><a href="${to}"><b class="num">${n}</b><strong>${label}</strong><span>${note}</span></a></li>`)
  .join("")}</ul></div>`;

const ways: [icon: Parameters<typeof icon>[0], title: string, text: string, cmd: string][] = [
  ["box", "In your Rust app", "Index your own documents; every search comes back twice, first and refined. No Tokio needed.", "cargo add frankensearch --features hybrid"],
  ["terminal", "For coding agents", "Agents describe what code does. `--compact` keeps answers small; `fsfs explain` shows why a file ranked.", 'fsfs search "where do we retry failed uploads" --compact'],
  ["book", "On your own files", "Index notes, docs and source; `fsfs watch` makes an edit searchable within seconds.", 'fsfs index ~/notes && fsfs search "that idea about caching"'],
];

/** What each tool finds. A mark is yes, no, or a short qualification. */
type Mark = true | false | string;
const TOOLS = ["ripgrep", "ctags, IDE", "fsfs"];
const CAN: [can: string, marks: [Mark, Mark, Mark]][] = [
  ["Exact words and identifiers", [true, "symbols", true]],
  ["Related words: “retry” finds “backoff”", [false, false, true]],
  ["A question in plain English", [false, false, true]],
  ["Results ranked by relevance", [false, false, true]],
  ["Why a result ranked where it did", [false, false, "fsfs explain"]],
  ["Output built for agents", ["--json", false, "JSON, stream, TOON"]],
];
const mark = (m: Mark) =>
  m === true
    ? `<span class="m yes">${icon("check")}<span class="sr">yes</span></span>`
    : m === false
      ? `<span class="m no">${icon("cross")}<span class="sr">no</span></span>`
      : `<span class="m note">${escape(m)}</span>`;

const fits = (ref: Refs) => `
<section class="sec fits" id="fits" aria-labelledby="fits-title"><div class="wrap"><div class="sec-head wide reveal"><div><p class="kick small"><span class="joint on" aria-hidden="true"></span>Who it’s for</p><h2 class="d3" id="fits-title">${title("Where it *fits*.")}</h2><p class="kicker">For software that finds things in local text: code, notes, chat logs, mail, agent memory. Already the search inside six public tools.</p></div><a class="more" href="#users">See the tools${icon("right")}</a></div>
<div class="ways">${ways
  .map(
    ([ic, t, text, cmd]) =>
      `<article class="way reveal"><span class="way-icon" aria-hidden="true">${icon(ic)}</span><h3>${escape(t)}</h3><p>${copy(text)}</p>${command(cmd)}</article>`,
  )
  .join("")}</div>
<div class="matrix reveal"><p class="micro">Pick the right tool</p><div class="table"><table><thead><tr><th scope="col"><span class="sr">What you need</span></th>${TOOLS.map(
  (t, i) => `<th scope="col"${i === TOOLS.length - 1 ? ' class="us"' : ""}>${escape(t)}</th>`,
).join("")}</tr></thead><tbody>${CAN.map(
  ([can, marks]) =>
    `<tr><th scope="row">${escape(can)}</th>${marks.map((m, i) => `<td${i === marks.length - 1 ? ' class="us"' : ""}>${mark(m)}</td>`).join("")}</tr>`,
).join("")}</tbody></table></div><p class="aside">${copy(
  `Keep \`rg\` for exact matches. Use \`fsfs\` when you know what you want but not what it’s called. [The manual compares them](${ref("Why Not Just grep/ripgrep/ctags?")}).`,
)}</p></div></div></section>`;

const close = () => `
<section class="closer" aria-labelledby="close-title"><div class="lab" aria-hidden="true"></div><div class="wrap reveal"><p class="kick"><span class="joint on" aria-hidden="true"></span>MIT license with an OpenAI/Anthropic rider</p><h2 class="d2" id="close-title">${title("Search your files *by what they mean*.")}</h2><p class="lede">Install fsfs, index a folder, ask it a question in your own words. If you build in Rust, the same engine is one dependency away.</p><div class="cta"><a class="btn go" href="#start">Install fsfs${icon("down")}</a><a class="btn" href="/docs/">${icon("book")}Read the manual</a><a class="btn" href="${repo}">${icon("star")}Star on GitHub</a></div></div></section>`;

export function home(ref: Refs, l: Live) {
  return (
    hero(l) +
    renderLive(ref, l) +
    fits(ref) +
    renderPasses(ref, l.ahead.fuse) +
    renderWindows(ref, l.ahead.precision, l.std.items, Math.round(l.model.bytes / 1e6)) +
    renderTrust(ref, l.ahead.identity) +
    renderAgents(ref) +
    renderEvidence(ref) +
    renderStart(ref) +
    close()
  );
}
