import { agents, renderAgents } from "./chapters/agents";
import { evidence, renderEvidence } from "./chapters/evidence";
import { passes, renderPasses } from "./chapters/passes";
import { renderStart, start } from "./chapters/start";
import { renderTrust, trust } from "./chapters/trust";
import { renderWindows, windows } from "./chapters/windows";
import { version } from "./docs";
import { install } from "./facts";
import { SLOW } from "./figures/replay";
import { row, terms, type Recorded } from "./hits";
import { repo } from "./layout";
import { command, copy, escape, icon, title, type Refs } from "./parts";
import data from "./recorded/searches.json";

export const chapters = [passes, windows, trust, agents, evidence, start];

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
  ["0", "cloud services or API keys", "Indexing and search run on your machine. Documents never leave it.", "#start"],
];

const hero = () => `
<section class="hero" aria-labelledby="hero-title"><div class="lab" aria-hidden="true"></div><div class="wrap hero-grid">
<div class="hero-copy"><p class="pill"><span class="joint on" aria-hidden="true"></span>Hybrid search for Rust<i></i>fsfs ${version}</p>
<h1 class="d1" id="hero-title">${title("Find it without knowing *what it’s called*.")}</h1>
<p class="lede">frankensearch searches by keyword and by meaning at once, on your own machine. It answers twice: a first ranking right away, then a better one from a stronger model a few milliseconds later. Use it as a Rust library, or point the <code>fsfs</code> command at a folder and search it from a terminal or a coding agent.</p>
<div class="cta"><a class="btn go" href="#start">Install fsfs${icon("down")}</a><a class="btn" href="/docs/">${icon("book")}Read the manual</a></div>
${command(install, "Copy the install command")}</div>
<figure class="fig replay" id="fig-replay" data-fig="replay" data-phase="refined">
<header class="fig-head"><p class="todo">Pick a search to replay it.</p><span class="tagged recorded">Recorded output</span></header>
<div class="fig-body"><div class="seg chips" role="group" aria-label="Recorded searches" data-seg="query">${queries
  .map((q, i) => `<button type="button" data-v="${i}" aria-pressed="${i === 0}">${escape(q.label)}</button>`)
  .join("")}</div>
<div class="qbar">${icon("search")}<span class="q-text">${escape(first.q)}</span><span class="clock num" data-clock>${first.ms.refined.toFixed(1)} ms</span></div>
<div class="phases"><div class="track"><i class="fill"></i><span class="tick initial" style="left:${(first.ms.initial / (first.ms.refined * 1.25)) * 100}%"><span>Initial</span><b>${Math.round(first.ms.initial)} ms</b></span><span class="tick refined" style="left:${(first.ms.refined / (first.ms.refined * 1.25)) * 100}%"><span>Refined</span><b>${Math.round(first.ms.refined)} ms</b></span></div><button type="button" class="btn sm" data-again>${icon("redo")}Replay</button></div>
<ol class="hits" aria-label="Results">${first.refined.map((h, i) => row(h, i + 1, terms(first.q))).join("")}</ol>
<p class="sr" role="status" data-status></p>
<p class="legend"><span class="src keyword">keyword</span><span class="src meaning">meaning</span><span class="src both">both</span><span class="moved"><span class="mv up">↑2</span> promoted by refinement</span><span class="moved"><span class="mv new">new</span> added by refinement</span></p></div>
<figcaption class="fig-foot">${copy(
  `Real fsfs ${data.fsfs} output over ${data.corpus.files} files of this repository, on an ${data.host.replace(", macOS", "")} through fsfs’s warm query daemon. Times are when the calling process received each phase, and that clock moves in steps of about 11 ms. The replay runs ${SLOW}× slower than real time.`,
)}</figcaption></figure></div>
<div class="wrap"><ul class="stats">${stats
  .map(([n, label, note, to]) => `<li><a href="${to}"><b class="num">${n}</b><strong>${label}</strong><span>${note}</span></a></li>`)
  .join("")}</ul></div></section>`;

const ways: [title: string, text: string, cmd: string][] = [
  [
    "In your Rust app",
    "Add the crate, index your own documents, and get each search back in two phases: the first ranking, then the refined one. The async API takes the caller’s context and stops cleanly on cancellation. It doesn’t need Tokio.",
    "cargo add frankensearch --features hybrid",
  ],
  [
    "For coding agents",
    "Agents find code by describing what it does. `--compact` output is about a third the size of full JSON, every hit carries a line number, and `fsfs explain 1` shows why a result ranked where it did.",
    'fsfs search "where do we retry failed uploads" --compact',
  ],
  [
    "On your own files",
    "Index notes, docs and source once, then keep the index current with `fsfs watch`. An edited file is searchable from another shell within seconds.",
    "fsfs index ~/notes && fsfs search \"that idea about caching\"",
  ],
];

const tools: [tool: string, good: string, gap: string][] = [
  ["grep, ripgrep", "Exact text and regular expressions, very fast", "No notion that “retry” and “backoff” are related"],
  ["ctags, an IDE index", "Jumping to a known symbol", "Doesn’t rank documents by relevance"],
  ["frankensearch", "Ranking by words and meaning, with a first answer at once", "Heavier: about 621 MB of models and an index to keep"],
];

const fits = (ref: Refs) => `
<section class="sec fits" id="fits" aria-labelledby="fits-title"><div class="wrap"><div class="sec-head wide reveal"><div><p class="kick small"><span class="joint on" aria-hidden="true"></span>Who it’s for</p><h2 class="d3" id="fits-title">${title("Where it *fits*.")}</h2><p class="kicker">For software that has to find things in local text: code, notes, chat logs, mail, agent memory. It is already the search engine inside six public tools.</p></div><a class="more" href="#users">See the tools${icon("right")}</a></div>
<div class="ways">${ways
  .map(
    ([t, text, cmd]) =>
      `<article class="way reveal"><h3>${escape(t)}</h3><p>${copy(text)}</p>${command(cmd)}</article>`,
  )
  .join("")}</div>
<div class="tools-table reveal"><p class="micro">Pick the right tool</p><div class="table"><table><thead><tr><th scope="col">Tool</th><th scope="col">Good at</th><th scope="col">Where it stops</th></tr></thead><tbody>${tools
  .map(
    ([tool, good, gap], i) =>
      `<tr${i === tools.length - 1 ? ' class="us"' : ""}><th scope="row">${escape(tool)}</th><td>${escape(good)}</td><td>${escape(gap)}</td></tr>`,
  )
  .join("")}</tbody></table></div><p class="aside">${copy(
  `Keep \`rg\` for exact matches. Use \`fsfs\` when you know what you want but not what it’s called. [The manual compares them](${ref("Why Not Just grep/ripgrep/ctags?")}).`,
)}</p></div></div></section>`;

const close = () => `
<section class="closer" aria-labelledby="close-title"><div class="lab" aria-hidden="true"></div><div class="wrap reveal"><p class="kick"><span class="joint on" aria-hidden="true"></span>Open source · MIT with an OpenAI/Anthropic rider</p><h2 class="d2" id="close-title">${title("Search your files *by what they mean*.")}</h2><p class="lede">Install fsfs, index a folder, ask it a question in your own words. If you build in Rust, the same engine is one dependency away.</p><div class="cta"><a class="btn go" href="#start">Install fsfs${icon("down")}</a><a class="btn" href="/docs/">${icon("book")}Read the manual</a><a class="btn" href="${repo}">${icon("star")}Star on GitHub</a></div></div></section>`;

export function home(ref: Refs) {
  return (
    hero() +
    fits(ref) +
    renderPasses(ref) +
    renderWindows(ref) +
    renderTrust(ref) +
    renderAgents(ref) +
    renderEvidence(ref) +
    renderStart(ref) +
    close()
  );
}
