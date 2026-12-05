import { list, running, summary, took, type Column, type Reply } from "../figures/live";
import { chapterClose, chapterOpen, escape, figure, icon, type Chapter, type Refs } from "../parts";

/** What the build hands the live demo: where the engine, the corpus and the model are served. */
export interface Live {
  worker: string;
  wasm: string;
  wasmGzip: number;
  corpus: string;
  items: number;
  crates: number;
  model: { id: string; bytes: number; files: { name: string; size: number; parts: string[] }[] };
  /** The engine's answer to the first example question, asked at build time (src/build.ts). */
  first: Reply;
}

export const live: Chapter = {
  id: "live",
  number: "01",
  label: "Live in your browser",
  short: "Try it",
  colour: "#c4f135",
  title: "The real engine, *right here*.",
  thesis:
    "This is frankensearch itself, compiled to WebAssembly: the same Quill index, model loader and fusion that ship in the crate. Describe what a piece of code does and watch hybrid search find it in the project’s own source.",
  glance: [],
  sections: [],
};

/** Questions a reader might ask of the codebase. Most name no identifier in it. The first is asked at build time too. */
export const EXAMPLES = [
  "stop work when the caller cancels",
  "combine keyword and vector results",
  "recover after a crash",
  "make sure two processes don't write at once",
  "retry with a growing delay",
  "rrf_fuse",
];

const column = (key: Column, name: string, how: string, rows: string, time: string) =>
  `<section class="lcol ${key}" data-colwrap="${key}" aria-label="${name} results"><header><span class="dot" aria-hidden="true"></span><b>${name}</b><small>${how}</small><span class="lt num" data-t="${key}">${time}</span></header><ol data-col="${key}">${rows}</ol></section>`;

export const renderLive = (ref: Refs, l: Live) => {
  const mb = (l.model.bytes / 1e6).toFixed(0);
  // The page holds the engine's answer to the first question before the engine has started, unseen
  // (data-pending; see home.css), so the demo has its final size from the first paint and nothing moves
  // when the engine draws that answer itself. Timings are the reader's own: the ones here only size the
  // unseen text, at values typical of a browser (a first search takes 5 to 9 ms on a laptop).
  const first = { ...l.first, ms: { lexical: 8, embed: 0, vector: 0, fuse: 0 } };
  const times = took(first, false);
  const col = (key: Column, name: string, how: string) => column(key, name, how, list(first, key, false), times[key]);
  const demo = figure({
    name: "live",
    todo: "Ask frankensearch’s own source a question.",
    kind: "live",
    className: "livefig",
    note: `Everything above runs on this page: ${l.items.toLocaleString("en-US")} documented functions and types from ${l.crates} of frankensearch’s crates, indexed by the real Quill engine in a Web Worker. The meaning model is the registered potion-base-8M, loaded through the same manifest check as the native build. This is the first pass; fsfs adds the quality model’s refinement on top. Each result links to its source line.`,
    ref,
    body: `<div class="live" data-worker="${escape(l.worker)}" data-wasm="${escape(l.wasm)}" data-corpus="${escape(l.corpus)}" data-model="${escape(JSON.stringify(l.model))}" data-pending>
<div class="live-q"><label class="qbox">${icon("search")}<span class="sr">Search frankensearch’s source</span><input type="search" value="${escape(EXAMPLES[0]!)}" maxlength="160" autocomplete="off" spellcheck="false" enterkeyhint="search" data-input></label><span class="qclass" data-class aria-live="polite"></span></div>
<div class="chips seg live-chips" role="group" aria-label="Example questions" data-examples>${EXAMPLES.map((q) => `<button type="button" data-q="${escape(q)}">${escape(q)}</button>`).join("")}</div>
<div class="live-state" data-state aria-live="polite"><span class="lstep on" data-stage="engine"><i></i><span data-msg="engine"><span class="reserve"><span>Starting the engine, ${(l.wasmGzip / 1e6).toFixed(1)} MB of WebAssembly</span><span class="ghost" aria-hidden="true">${running(l.items, 50)}</span></span></span></span><span class="lstep" data-stage="model"><i></i><span data-msg="model">Meaning model not loaded</span></span></div>
<div class="seg live-tabs" role="group" aria-label="Column" data-seg="col"><button type="button" data-v="lexical" aria-pressed="false">Keyword</button><button type="button" data-v="semantic" aria-pressed="false">Meaning</button><button type="button" data-v="fused" aria-pressed="true">Hybrid</button></div>
<div class="live-cols" data-show="fused">${col("lexical", "Keyword", "Quill BM25")}${col("semantic", "Meaning", "potion-base-8M")}${col("fused", "Hybrid", "reciprocal rank fusion")}
<div class="gate" data-gate><p class="gate-t">Add meaning</p><p>Load the ${escape(l.model.id)} model (${mb} MB, once) to search by what the code does, then watch hybrid search find what keywords miss.</p><button type="button" class="btn go" data-load>${icon("down")}Load the model · ${mb} MB</button><span class="bar" aria-hidden="true"><i data-progress></i></span></div></div>
<p class="live-sum" data-sum><span>${summary(first, false)}</span></p>
<noscript><p class="note">This demo runs frankensearch in your browser and needs JavaScript.</p></noscript></div>`,
  });
  const glance: Chapter["glance"] = [
    [l.items.toLocaleString("en-US"), "documented functions and types from the source, indexed on this page"],
    [`${(l.wasmGzip / 1e6).toFixed(1)} MB`, "of WebAssembly: Quill, the model loader, vector search and fusion"],
    ["0", "servers involved: every search runs in your browser"],
  ];
  // The demo follows the opener directly: this chapter is the thing itself, not an explanation of it.
  return chapterOpen({ ...live, glance }) + `<section class="sec live-sec" id="try" aria-label="Search frankensearch’s source"><div class="wrap">${demo}</div></section>` + chapterClose;
};
