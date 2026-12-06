import type { FusedRank, Identity, Precision, Ranks, Reply } from "../client/bridge";
import { COLLECTIONS, FILES } from "../client/collections";
import { BOARD, EXAMPLES, OWN_SET } from "../client/examples";
import type { Config } from "../client/connection";
import { boardBody, COLL, list, running, summary, took, type Column } from "../figures/live";
import { chapterClose, chapterOpen, escape, figure, icon, type Chapter, type Refs } from "../parts";

/** What the build hands the live demo: where the engine, the collections and the model are served. */
export interface Live {
  worker: string;
  wasm: string;
  wasmGzip: number;
  /** frankensearch's source: the collection the demo opens with. */
  corpus: string;
  items: number;
  crates: number;
  /** The Rust standard library, fetched when a reader opens it. */
  std: { url: string; items: number };
  model: { id: string; bytes: number; files: { name: string; size: number; parts: string[] }[] };
  /** The engine's answer to the first example question, asked at build time (src/build.ts). */
  first: Reply;
  /** The examples board's ranks, asked at build time with the model loaded, in boardRows() order. */
  board: Ranks[];
  /** What the other figures draw first, asked of the same engine at build time (src/build.ts). */
  ahead: { fuse: FusedRank[]; identity: Record<string, Identity>; precision: Precision[] };
}

export const live: Chapter = {
  id: "live",
  number: "01",
  label: "Live in your browser",
  short: "Try it",
  colour: "#c4f135",
  title: "The real engine, *right here*.",
  thesis:
    "This is frankensearch itself, compiled to WebAssembly: the same Quill index, model loader and fusion that ship in the crate. Ask its own source, the Rust standard library or your own files a question, by name or in plain words, and open any hybrid result to see how it scored.",
  glance: [],
  sections: [],
};

const column = (key: Column, name: string, how: string, rows: string, time: string) =>
  `<section class="lcol ${key}" data-colwrap="${key}" aria-label="${name} results"><header><span class="dot" aria-hidden="true"></span><b>${name}</b><small>${how}</small><span class="lt num" data-t="${key}">${time}</span></header><ol data-col="${key}">${rows}</ol></section>`;
const chips = (c: keyof typeof EXAMPLES, on: boolean) =>
  `<div class="chips seg live-chips" role="group" aria-label="Example questions" data-examples="${c}"${on ? "" : " hidden"}>${EXAMPLES[c].map(({ q }) => `<button type="button" data-q="${escape(q)}">${escape(q)}</button>`).join("")}</div>`;
const MB = (bytes: number) => `${fmt(bytes / 1e6)} MB`;
const fmt = (n: number) => n.toLocaleString("en-US");

export const renderLive = (ref: Refs, l: Live) => {
  const mb = (l.model.bytes / 1e6).toFixed(0);
  // The page holds the engine's answer to the first question before the engine has started, unseen
  // (data-pending; see home.css), so the demo has its final size from the first paint and nothing moves
  // when the engine draws that answer itself. Timings are the reader's own: the ones here only size the
  // unseen text, at values typical of a browser (a first search takes 5 to 9 ms on a laptop).
  const first = { ...l.first, ms: { lexical: 8, embed: 0, vector: 0, fuse: 0 } };
  const times = took(first, false);
  const col = (key: Column, name: string, how: string) => column(key, name, how, list(first, key, false), times[key]);
  const counts = { source: `${fmt(l.items)} items`, std: `${fmt(l.std.items)} items`, files: `<span class="lg">never uploaded</span><span class="sm">local only</span>` };
  const collections = `<div class="seg live-coll" role="group" aria-label="Collection" data-seg="collection">${COLLECTIONS.map(
    (c) =>
      `<button type="button" data-v="${c}" aria-pressed="${c === "source"}"><b><span class="lg">${escape(COLL[c].name)}</span><span class="sm">${escape(COLL[c].short)}</span></b><small>${counts[c]}</small></button>`,
  ).join("")}</div>`;
  const pickers = `<div class="chips seg live-chips files-ctl" role="group" aria-label="Your files" data-examples="files" hidden><button type="button" data-pick="files">${icon("file")}Choose files</button><button type="button" data-pick="folder">${icon("folder")}Choose a folder</button><button type="button" data-paste>${icon("paste")}Paste text</button><span class="files-sum" data-files-sum aria-live="polite"></span></div>
<input type="file" multiple hidden data-pick-input="files" tabindex="-1"><input type="file" webkitdirectory multiple hidden data-pick-input="folder" tabindex="-1">`;
  const dropzone = `<div class="drop" data-drop hidden><div class="drop-in"><span class="drop-icon" aria-hidden="true">${icon("upload")}</span><p class="gate-t">Search your own files</p><p>Drop files or a whole folder here, or choose them. Your browser reads them and frankensearch indexes them on this page: nothing is uploaded. Text files up to ${MB(FILES.maxFileBytes)} each, ${MB(FILES.maxTotalBytes)} in all; long ones are cut into 2,000-character windows, as fsfs cuts them, so every part can be found.</p>
<div class="drop-go"><button type="button" class="btn go" data-pick="files">${icon("file")}Choose files</button><button type="button" class="btn" data-pick="folder">${icon("folder")}Choose a folder</button><button type="button" class="btn" data-paste>${icon("paste")}Paste text</button></div>
<form class="paste" data-paste-form hidden><label class="sr" for="live-paste">Text to search</label><textarea id="live-paste" rows="6" spellcheck="false" placeholder="Paste notes, an article, a log, a chapter…"></textarea><div class="drop-go"><button type="submit" class="btn go sm">${icon("search")}Search this text</button><button type="button" class="btn sm" data-paste-cancel>Cancel</button></div></form>
<p class="drop-msg" data-drop-msg aria-live="polite"></p></div></div>`;
  const demo = figure({
    name: "live",
    todo: COLL.source.todo,
    kind: "live",
    className: "livefig",
    note: `Everything above runs on this page, in a Web Worker: the real Quill engine indexes each collection, and the registered potion-base-8M model, loaded through the same manifest check as the native build, embeds it. frankensearch’s source is ${fmt(l.items)} documented functions and types from ${l.crates} of its crates. The standard library is ${fmt(l.std.items)} stable methods and functions, each with the first paragraph of its docs. Your own files never leave your browser. This is the first pass; fsfs adds the quality model’s refinement on top. Rust standard library documentation excerpts © The Rust Project Developers, [MIT](https://github.com/rust-lang/rust/blob/master/LICENSE-MIT) or [Apache-2.0](https://github.com/rust-lang/rust/blob/master/LICENSE-APACHE).`,
    ref,
    body: `<div class="live" data-worker data-collection="source" data-pending>
${collections}
<div class="live-q"><label class="qbox">${icon("search")}<span class="sr" data-label>${escape(COLL.source.label)}</span><input type="search" value="${escape(EXAMPLES.source[0]!.q)}" placeholder="${escape(COLL.source.placeholder)}" maxlength="160" autocomplete="off" spellcheck="false" enterkeyhint="search" data-input></label><span class="qclass" data-class aria-live="polite"></span></div>
${chips("source", true)}${chips("std", false)}${pickers}
<div class="live-state" data-state aria-live="polite"><span class="lstep on" data-stage="engine"><i></i><span data-msg="engine"><span class="reserve"><span>Starting the engine, ${(l.wasmGzip / 1e6).toFixed(1)} MB of WebAssembly</span><span class="ghost" aria-hidden="true">${running(l.items, 50)}</span></span></span></span><span class="lstep" data-stage="model"><i></i><span data-msg="model">Meaning model not loaded</span></span></div>
<div class="seg live-tabs" role="group" aria-label="Column" data-seg="col"><button type="button" data-v="lexical" aria-pressed="false">Keyword</button><button type="button" data-v="semantic" aria-pressed="false">Meaning</button><button type="button" data-v="fused" aria-pressed="true">Hybrid</button></div>
<div class="live-cols" data-show="fused">${col("lexical", "Keyword", "Quill BM25")}${col("semantic", "Meaning", "potion-base-8M")}${col("fused", "Hybrid", "reciprocal rank fusion")}
<div class="gate" data-gate><p class="gate-t">Add meaning</p><p>Load the ${escape(l.model.id)} model (${mb} MB, once) to search by what things do, then watch hybrid search find what keywords miss.</p><button type="button" class="btn go" data-load>${icon("down")}Load the model · ${mb} MB</button><span class="bar" aria-hidden="true"><i data-progress></i></span></div>
${dropzone}</div>
<p class="live-sum" data-sum><span>${summary(first, false)}</span></p>
<noscript><p class="note">This demo runs frankensearch in your browser and needs JavaScript.</p></noscript></div>`,
  });

  // The examples board: the build's ranks until the reader's engine has asked the same questions.
  const board = figure({
    name: "board",
    todo: "Descriptions and names: each search, on the same twelve questions.",
    kind: "live",
    className: "boardfig",
    note: `Examples, not a benchmark: twelve questions about the Rust standard library, each with one right answer, chosen to show the two ways people ask. A number is where that search put the answer in its top ${BOARD.limit}; an empty chip means it was not there. Hybrid search keeps what each side gets right. Across ${OWN_SET.questions.length} questions about frankensearch’s own source, written before any was asked, hybrid search put the right answer first for ${OWN_SET.first.hybrid}, keyword search for ${OWN_SET.first.keyword} and meaning search for ${OWN_SET.first.meaning}.`,
    ref,
    body: `<div class="board" data-board>
<div class="board-key" aria-hidden="true"><span><i class="ckw"></i>Keyword</span><span><i class="cmn"></i>Meaning</span><span><i class="chy"></i>Hybrid</span><span><i class="cmiss"></i>Not in the top ${BOARD.limit}</span></div>
<div class="board-grid">${BOARD.groups
      .map(
        (g, i) =>
          `<table class="btable"><caption><b>${escape(g.title)}</b><small>${escape(g.note)}</small></caption><thead><tr><th scope="col">Question <span>· right answer</span></th><th scope="col" class="ckw">Keyword</th><th scope="col" class="cmn">Meaning</th><th scope="col" class="chy">Hybrid</th></tr></thead><tbody data-group="${i}">${boardBody(i, l.board)}</tbody></table>`,
      )
      .join("")}</div>
<p class="board-state" data-board-state><span class="reserve"><span class="now">Ranked by the same engine when this page was built. Load the model above and your browser asks all twelve itself.</span><span class="ghost" aria-hidden="true">Asked just now in your browser: 12 searches in 88.8 ms.</span></span></p></div>`,
  });
  const glance: Chapter["glance"] = [
    [fmt(l.items + l.std.items), "documented items in two ready collections, plus any files you add"],
    [`${(l.wasmGzip / 1e6).toFixed(1)} MB`, "of WebAssembly: Quill, the model loader, vector search and fusion"],
    ["0", "servers involved: every search runs in your browser"],
  ];
  // Where the page's one engine connection finds the worker, the engine, the collections and the model
  // (client/connection.ts). Every figure that asks the engine something reads it.
  const config: Config = { worker: l.worker, wasm: l.wasm, corpus: l.corpus, std: l.std.url, model: l.model };
  const engine = `<script type="application/json" id="engine-config">${JSON.stringify(config).replaceAll("<", "\\u003c")}</script>`;
  // The demo follows the opener directly: this chapter is the thing itself, not an explanation of it.
  return (
    engine +
    chapterOpen({ ...live, glance }) +
    `<section class="sec live-sec" id="try" aria-label="Search with frankensearch"><div class="wrap">${demo}${board}</div></section>` +
    chapterClose
  );
};
