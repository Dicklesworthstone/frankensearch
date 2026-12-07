/**
 * The live demo: frankensearch's own engine, in a Web Worker, searching one of three collections (its own
 * source, the Rust standard library, the reader's own files), with any hybrid result taken apart on request.
 * It also runs the examples board under the demo once the model is loaded.
 * It starts the page's engine as it mounts (client/connection.ts); the worker is src/client/engine.ts and the
 * engine web/wasm.
 */
import { escape, icon } from "../parts";
import type { Explained, Hit, Ranks, Reply } from "../client/bridge";
import { COLLECTIONS, FILES, leftOut, SKIP_DIR, type CollectionId } from "../client/collections";
import { collection as indexed, config, loadModel, onModel, ready, start, type Ask } from "../client/connection";
import type { Loaded, Picked, Read } from "../client/engine";
import { BOARD, boardRows, EXAMPLES, type Row } from "../client/examples";
import { $, $$, fmt, segment, setText, time, visible } from "./lib";

export type { Reply };
export type Column = "lexical" | "semantic" | "fused";

const CLASS: Record<string, string> = { Identifier: "Identifier", ShortKeyword: "Short keyword", NaturalLanguage: "Question", Empty: "Empty" };
export const LIMIT = 6;
/** Reciprocal rank fusion's constant. */
export const RRF_K = 60;

/** How the demo names each collection, and what its search box asks for. */
export const COLL: Record<CollectionId, { name: string; short: string; todo: string; label: string; placeholder: string }> = {
  source: {
    name: "frankensearch’s source",
    short: "Its source",
    todo: "Ask frankensearch’s own source a question.",
    label: "Search frankensearch’s source",
    placeholder: "Describe what some code does, or type a name",
  },
  std: {
    name: "Rust standard library",
    short: "Rust std",
    todo: "Ask the Rust standard library a question.",
    label: "Search the Rust standard library",
    placeholder: "Describe what you want to do, or type a name",
  },
  files: {
    name: "Your own files",
    short: "Your files",
    todo: "Search your own files, right here.",
    label: "Search your files",
    placeholder: "Ask your files anything",
  },
};

/** Quill escapes a snippet's text and marks matched terms with U+0001…U+0002. */
const NAMED: Record<string, string> = { lt: "<", gt: ">", quot: '"', apos: "'", amp: "&" };
const unescape = (s: string) =>
  s.replace(/&(#x[0-9a-f]+|#\d+|lt|gt|quot|apos|amp);/gi, (whole, e: string) =>
    e[0] === "#" ? String.fromCodePoint(Number.parseInt(e.slice(e[1] === "x" || e[1] === "X" ? 2 : 1), e[1] === "x" || e[1] === "X" ? 16 : 10)) : (NAMED[e.toLowerCase()] ?? whole),
  );
const highlight = (s: string) =>
  escape(unescape(s).replace(/\s+/g, " ").trim())
    .replace(/\u0001/g, "<mark>")
    .replace(/\u0002/g, "</mark>");
const plural = (n: number, one: string, many = `${one}s`) => `${fmt(n)} ${n === 1 ? one : many}`;

// What the demo draws for an answer. The build draws its first answer with these too (chapters/live.ts),
// so that the page holds the same rows, at the same size, before the engine has started. The HTML is written as the
// browser writes it back (hidden=""), so draw() can see that the engine's first answer is the build's.
const row = (h: Hit, i: number, key: Column, meaning: boolean) => {
  const sources =
    key === "fused"
      ? `<span class="prov">${h.lexicalRank != null ? `<i class="by-kw">keyword #${h.lexicalRank + 1}</i>` : ""}${h.semanticRank != null ? `<i class="by-mn">meaning #${h.semanticRank + 1}</i>` : ""}${h.lexicalRank == null && meaning ? '<i class="only">meaning only</i>' : ""}<span class="why-hint">Why here?</span></span>`
      : `<span class="sc num">${key === "lexical" ? fmt(h.score, 2) : fmt(h.score, 3)}</span>`;
  const text = h.snippet && /\u0001/.test(h.snippet) ? highlight(h.snippet) : escape(h.blurb.slice(0, 170)) + (h.blurb.length > 170 ? "…" : "");
  const body = `<span class="rk num">${i + 1}</span><span class="lt-main"><span class="lt-title">${h.kind ? `<span class="kind">${escape(h.kind)}</span>` : ""}<b>${escape(h.name)}</b>${h.tag ? `<span class="crate">${escape(h.tag)}</span>` : ""}</span><span class="lt-snip">${text}</span>${sources}</span>`;
  // A hybrid result opens its breakdown; the others link to the item itself, when it has a home on the web.
  if (key === "fused")
    return `<li data-id="${h.id}"><button type="button" class="lhit" aria-expanded="false" aria-controls="why-${h.id}" data-why="${h.id}">${body}</button><div class="lwhy" id="why-${h.id}" role="region" aria-label="Why ${escape(h.name)} ranks here" hidden=""></div></li>`;
  return h.href
    ? `<li data-id="${h.id}"><a class="lhit" href="${escape(h.href)}" target="_blank" rel="noopener">${body}</a></li>`
    : `<li data-id="${h.id}"><div class="lhit">${body}</div></li>`;
};
/** One column's list. */
export const list = (r: Reply, key: Column, meaning: boolean) =>
  r[key].length
    ? r[key].map((h, i) => row(h, i, key, meaning)).join("")
    : `<li class="none">${key === "semantic" && !meaning ? "" : key === "lexical" ? "No document contains these words." : "No results."}</li>`;
/** The time in each column's header. */
export const took = (r: Reply, meaning: boolean): Record<Column, string> => ({
  lexical: time(r.ms.lexical),
  semantic: meaning ? time(r.ms.embed + r.ms.vector) : "",
  fused: time(r.ms.lexical + r.ms.embed + r.ms.vector + r.ms.fuse),
});
/** The line under the columns. */
export function summary(r: Reply, meaning: boolean) {
  const missed = r.fused.filter((h) => h.lexicalRank == null).length;
  const total = r.ms.lexical + r.ms.embed + r.ms.vector + r.ms.fuse;
  return meaning
    ? missed
      ? `<b>${missed} of the top ${r.fused.length}</b> came from meaning alone; keyword search did not return ${missed === 1 ? "it" : "them"}. The whole search took <b>${time(total)}</b> in your browser. Open any hybrid result to see its score taken apart.`
      : `Keyword and meaning agree on this one. The whole search took <b>${time(total)}</b> in your browser. Open any hybrid result to see its score taken apart.`
    : `Keyword search took <b>${time(r.ms.lexical)}</b> over ${plural(r.lexicalTotal, "candidate")}. Load the meaning model to search by intent.`;
}
/** A time at least as wide as any that time() writes as under 100 ms ("4" is Inter's widest digit). */
const WIDEST = { lexical: 44.4, embed: 0, vector: 0, fuse: 0 };
/**
 * The line under the columns, in a slot as tall as the same line with the widest time (the .reserve pattern, see
 * home.css). The time differs from run to run and from one keystroke to the next, and on a phone a narrower one let the
 * line wrap one line shorter, moving everything below the demo.
 */
export const summaryLine = (r: Reply, meaning: boolean) =>
  `<span class="reserve"><span>${summary(r, meaning)}</span><span class="ghost" aria-hidden="true">${summary({ ...r, ms: WIDEST }, meaning)}</span></span>`;
/** The engine's report once it has started, for frankensearch's source. */
export const running = (items: number, indexMs: number) => `Engine running: ${fmt(items)} items indexed by Quill in ${fmt(indexMs)} ms`;

/* ---------- One hybrid result, taken apart ---------- */

const FIELD: Record<string, string> = { content: "text", title: "title" };
/** The breakdown of one fused hit: BM25 by term, the meaning similarity, and the fusion arithmetic. */
export function why(h: Hit, x: Explained, r: Reply, meaning: boolean, k = RRF_K) {
  const kr = h.lexicalRank;
  const mr = h.semanticRank;
  const kw = kr != null ? 1 / (k + kr + 1) : 0;
  const mn = mr != null ? 1 / (k + mr + 1) : 0;
  // The largest a fused score can be: first in both lists.
  const full = 2 / (k + 1);
  const terms = x.terms.filter((t) => t.score > 0);
  const top = Math.max(...terms.map((t) => t.score), 1e-9);
  const bm25 = h.lexicalScore ?? x.score;
  // Rare words weigh most: the rarest and the most common word matched in the text, by how many documents hold them.
  const counted = terms.filter((t) => t.docFreq != null && t.field !== "title").sort((a, b) => a.docFreq! - b.docFreq!);
  const rare = counted[0];
  const common = counted.at(-1);
  const weigh =
    rare && common && rare.term !== common.term && rare.docFreq !== common.docFreq
      ? ` Rare words weigh most: “${escape(rare.term)}” is in ${plural(rare.docFreq!, "document")}, “${escape(common.term)}” in ${fmt(common.docFreq!)}.`
      : "";
  const named = terms.some((t) => t.field === "title") ? " Words in the name count double." : "";
  const keyword = terms.length
    ? `<ul class="terms">${terms
        .map(
          (t) =>
            `<li><span class="w" title="${escape(t.term)}">${escape(t.term)}</span><span class="bar"><i style="--w:${((t.score / top) * 100).toFixed(1)}%"></i></span><b class="num">${fmt(t.score, 2)}</b><small>${FIELD[t.field] ?? escape(t.field)}</small></li>`,
        )
        .join("")}</ul><p class="why-note">${kr != null ? `Rank ${kr + 1} of ${fmt(r.lexicalTotal)} keyword candidates.` : `Below the ${fmt(r.lexicalTotal)} keyword candidates.`}${weigh}${named}</p>`
    : `<p class="why-note">None of the query’s words are in it, so keyword search cannot see it.</p>`;
  const sim = h.semanticScore;
  const meaningPart = !meaning
    ? `<p class="why-note">Load the model and meaning search adds its own rank.</p>`
    : mr != null && sim != null
      ? `<span class="sim bar" aria-hidden="true"><i style="--w:${(Math.max(0, sim) * 100).toFixed(1)}%"></i></span><p class="why-note">Rank ${mr + 1} of the ${fmt(r.semanticTotal)} closest in meaning: the cosine similarity of the query’s vector and this text’s.</p>`
      : `<p class="why-note">Not among the ${fmt(r.semanticTotal)} closest in meaning.</p>`;
  const share = (label: string, rank: number | null | undefined, v: number) =>
    `<div><dt>${label} ${rank != null ? `rank ${rank + 1}` : "<small>not returned</small>"}</dt><dd><b class="num">${v ? v.toFixed(6) : "0"}</b><small>${rank != null ? `1 / (${k} + ${rank + 1})` : "no share"}</small></dd></div>`;
  const said =
    kr != null && mr != null
      ? "Both searches returned it, so both shares count."
      : mr != null
        ? "Only meaning search returned it: keyword search alone would never show it."
        : meaning
          ? "Only keyword search returned it."
          : "Keyword search alone, until the model is loaded.";
  return `<div class="lwhy-grid">
<section class="why-col kw"><h4>Keyword · BM25 <b class="num">${fmt(bm25, 2)}</b></h4>${keyword}</section>
<section class="why-col mn"><h4>Meaning · cosine${meaning && sim != null && mr != null ? ` <b class="num">${fmt(sim, 3)}</b>` : ""}</h4>${meaningPart}</section>
<section class="why-col fuse"><h4>Merge · RRF, K = ${k}</h4><span class="rrf" aria-hidden="true"><i class="ckw" style="--w:${((kw / full) * 100).toFixed(2)}%"></i><i class="cmn" style="--w:${((mn / full) * 100).toFixed(2)}%"></i></span><dl class="tiers">${share("Keyword", kr, kw)}${share("Meaning", mr, mn)}<div class="sum"><dt>Fused score</dt><dd><b class="num">${h.score.toFixed(6)}</b></dd></div></dl><p class="why-note">${said}</p></section>
</div>${h.href ? `<a class="btn sm lwhy-src" href="${escape(h.href)}" target="_blank" rel="noopener">${icon("out")}Open ${escape(h.name)}</a>` : ""}`;
}

/* ---------- The examples board ---------- */

const rankChip = (r: number | null, limit: number) =>
  r == null
    ? `<span class="rank miss"><span class="sr">not in the top ${limit}</span></span>`
    : `<span class="rank${r <= 3 ? " podium" : ""}">${r}</span>`;
/** One group's rows, with the ranks the engine gave (`ranks` follows boardRows()). */
export function boardBody(group: number, ranks: Ranks[]) {
  const offset = BOARD.groups.slice(0, group).reduce((n, g) => n + g.rows.length, 0);
  return BOARD.groups[group]!.rows.map((row: Row, i) => {
    const r = ranks[offset + i]!;
    // A name asked as itself needs no second line.
    const answer = row.q === row.target ? "" : `<code class="ba">${escape(row.target)}</code>`;
    return `<tr><th scope="row"><span class="bq">${escape(row.q)}</span>${answer}</th><td class="ckw">${rankChip(r.keyword, BOARD.limit)}</td><td class="cmn">${rankChip(r.meaning, BOARD.limit)}</td><td class="chy">${rankChip(r.hybrid, BOARD.limit)}</td></tr>`;
  }).join("");
}

/* ---------- The page ---------- */

export default function mount(root: HTMLElement) {
  // Not `.live`: the figure's "Interactive" tag carries that class too.
  const box = $("[data-worker]", root);
  const input = $<HTMLInputElement>("[data-input]", box);
  const label = $("[data-label]", box);
  const todo = $(".todo", root);
  const cls = $("[data-class]", box);
  const cols = $(".live-cols", box);
  const gate = $("[data-gate]", box);
  const load = $<HTMLButtonElement>("[data-load]", box);
  const bar = $("[data-progress]", box);
  const sum = $("[data-sum]", box);
  const drop = $("[data-drop]", box);
  const dropMsg = $("[data-drop-msg]", box);
  const paste = $<HTMLFormElement>("[data-paste-form]", box);
  const filesSum = $("[data-files-sum]", box);
  const msg = (step: string, text: string, state: "on" | "done" | "bad" | "" = "done") => {
    $(`[data-msg="${step}"]`, box).textContent = text;
    $(`[data-stage="${step}"]`, box).className = `lstep ${state}`;
  };
  // Requests wait for the engine, which this demo starts below. They wait on its start, not on `ready`: an engine
  // that could not start never makes `ready`, and a file picked then would say it was being read forever.
  const ask: Ask = (request, progress) => start().then(() => ready.then((a) => a(request, progress)));
  const model = config().model;
  /** Each collection's two status lines: the engine's and the model's. */
  const status: Record<CollectionId, { engine: [string, "on" | "done" | "bad" | ""]; model: string }> = {
    // The build's message sits in a slot sized for the engine's report (see chapters/live.ts): its visible half.
    source: { engine: [$('[data-msg="engine"] .reserve > span', box).textContent ?? "", "on"], model: "" },
    std: { engine: ["Fetching the Rust standard library…", "on"], model: "" },
    files: { engine: ["Drop files here: your browser reads them, nothing is uploaded", ""], model: "" },
  };
  const loading: Partial<Record<CollectionId, Promise<void>>> = {};
  let collection: CollectionId = "source";
  let booted = false;
  let meaning = false;
  let modelId = model.id;
  let files = 0;
  let asked = 0;
  let shown: Reply | null = null;
  /** What was typed in each collection, so switching back finds it again. */
  const typed: Record<CollectionId, string> = { source: input.value, std: EXAMPLES.std[0]!.q, files: "" };

  function showStatus() {
    const s = status[collection];
    msg("engine", s.engine[0], s.engine[1]);
    // The model's light blinks only while this collection is still on its way to being embedded.
    if (meaning) msg("model", s.model || `${modelId} loaded`, s.model || s.engine[1] !== "on" ? "done" : "on");
  }
  const embedded = (c: CollectionId, docs: number, ms: number) => {
    const what = c === "files" ? plural(docs, "window") : plural(docs, "item");
    status[c].model = `${modelId}: ${what} embedded in ${fmt(ms)} ms`;
  };
  function settle(c: CollectionId, r: Loaded) {
    if (r.embedMs != null) embedded(c, r.docs, r.embedMs);
  }

  /** Indexes a collection the first time it is needed (another figure may have asked for it first). */
  function ensure(c: CollectionId) {
    if (c === "files") return Promise.resolve();
    return (loading[c] ??= indexed(c).then(
      (r) => {
        status[c].engine = [c === "source" ? running(r.docs, r.indexMs) : `${fmt(r.docs)} items from the Rust standard library indexed by Quill in ${fmt(r.indexMs)} ms`, "done"];
        settle(c, r);
        if (c === collection) showStatus();
      },
      (error: Error) => {
        status[c].engine = [`${COLL[c].name} did not load: ${error.message}`, "bad"];
        delete loading[c];
        if (c === collection) showStatus();
        throw error;
      },
    ));
  }

  /** What each column and the summary were last given, so that an answer like the one on show is not drawn again. */
  let written: Partial<Record<Column | "sum", string>> = {};
  function draw(r: Reply) {
    shown = r;
    setText(cls, CLASS[r.class] ?? r.class);
    cls.dataset.cls = r.class;
    const times = took(r, meaning);
    // A keystroke often gives the same list as the one before (a word not yet finished matches nothing new). Written
    // again, the list was built, laid out and painted again for nothing; it is left as it is, unless a breakdown is open
    // or a row is lit, which a new drawing has always closed and cleared.
    const again = !!cols.querySelector('li.lit, [aria-expanded="true"]');
    for (const key of ["lexical", "semantic", "fused"] as const) {
      const html = list(r, key, meaning);
      const ol = $(`[data-col="${key}"]`, box);
      // The engine's first answer is the one the build drew under it, unseen (data-pending), as the page opens on the
      // build's question: a list that reads the same is the one already there. (It came as the reader scrolled to the
      // demo, and was parsed, restyled and laid out again for nothing.)
      if (written[key] === undefined && !again && ol.innerHTML === html) written[key] = html;
      if (again || html !== written[key]) ol.innerHTML = written[key] = html;
      setText($(`[data-t="${key}"]`, box), times[key]);
    }
    const line = summaryLine(r, meaning);
    if (line !== written.sum) sum.innerHTML = written.sum = line;
    // The build's unseen answer is replaced: show the columns.
    delete box.dataset.pending;
    box.classList.add("settled");
  }
  /** Empties the columns, the build's unseen answer included (its times stand in for the reader's). */
  function clear(note = "") {
    shown = null;
    written = {};
    for (const ol of $$("[data-col]", box)) ol.innerHTML = "";
    for (const t of $$("[data-t]", box)) t.textContent = "";
    sum.textContent = note;
    cls.textContent = "";
    delete box.dataset.pending;
  }

  async function run() {
    if (!booted) return;
    const c = collection;
    const mine = ++asked;
    const q = input.value.trim();
    if (c === "files" && !files) return clear();
    if (!q) return clear(c === "files" ? `${plural(files, "file")} ready. Ask a question above.` : "");
    try {
      await ensure(c);
    } catch {
      return;
    }
    // Typed on while the collection was being indexed: only the latest question is asked.
    if (mine !== asked || c !== collection) return;
    let r: Reply;
    try {
      r = await ask<Reply>({ op: "search", collection: c, q, limit: LIMIT, k: RRF_K });
    } catch (error) {
      // The last answer was to another question: it goes.
      if (mine === asked && c === collection) clear(`The search did not run: ${(error as Error).message}`);
      return;
    }
    if (mine === asked && c === collection) draw(r);
  }
  // Every keystroke asks at once. The engine answers in a millisecond or two, one question at a time, and an answer to
  // anything but the latest question is not drawn, so a pause after each keystroke only made every answer wait for it.
  input.addEventListener("input", () => {
    typed[collection] = input.value;
    void run();
  });
  for (const group of $$("[data-examples]", box))
    group.addEventListener("click", (e) => {
      const b = (e.target as HTMLElement).closest<HTMLButtonElement>("button[data-q]");
      if (!b) return;
      input.value = typed[collection] = b.dataset.q!;
      void run();
    });

  /* ---------- Collections ---------- */
  function show(c: CollectionId) {
    collection = c;
    box.dataset.collection = c;
    box.classList.remove("settled");
    todo.textContent = COLL[c].todo;
    label.textContent = COLL[c].label;
    input.placeholder = COLL[c].placeholder;
    input.value = typed[c];
    for (const g of $$<HTMLElement>("[data-examples]", box)) g.hidden = g.dataset.examples !== c;
    drop.hidden = !(c === "files" && !files);
    if (c === "files" && !files) paste.hidden = true;
    showStatus();
    clear();
    void run();
  }
  const pick = segment(box, "collection", (v) => show(v as CollectionId));

  /* ---------- Your own files ---------- */
  const inputs = { files: $<HTMLInputElement>('[data-pick-input="files"]', box), folder: $<HTMLInputElement>('[data-pick-input="folder"]', box) };
  /**
   * Why nothing was read. The drop zone says it; while it is hidden behind files read before, which stay, the
   * status line says it instead.
   */
  function nothing(text: string) {
    dropMsg.textContent = text;
    status.files.engine = files ? [text, "bad"] : ["Drop text files here: your browser reads them, nothing is uploaded", ""];
    showStatus();
  }
  async function read(list: Picked[], from: string) {
    if (collection !== "files") pick("files");
    const usable = list.filter((p) => !leftOut(p.path));
    if (!usable.length) return nothing(`Nothing to read in ${from}.`);
    box.classList.add("ingesting");
    status.files.engine = [`Reading ${plural(usable.length, "file")} in this tab…`, "on"];
    showStatus();
    try {
      const r = await ask<Read>({ op: "files", files: usable });
      const skipped = r.skipped.binary + r.skipped.large + r.skipped.over + r.skipped.many;
      const skips = [
        r.skipped.binary && `${fmt(r.skipped.binary)} not text`,
        r.skipped.large && `${fmt(r.skipped.large)} over 1 MB`,
        r.skipped.over && `${fmt(r.skipped.over)} past the 10 MB total`,
        r.skipped.many && `${fmt(r.skipped.many)} past the first ${fmt(FILES.maxFiles)} files`,
      ]
        .filter(Boolean)
        .join(", ");
      if (!r.docs) return nothing(`None of ${from} could be read as text${skips ? ` (${skips})` : ""}.`);
      files = r.files;
      status.files.engine = [`${plural(r.files, "file")} cut into ${plural(r.docs, "window")} and indexed by Quill in ${fmt(r.indexMs)} ms`, "done"];
      settle("files", r);
      filesSum.textContent = `${plural(r.files, "file")} · ${fmt(r.chars)} characters${skipped ? ` · skipped ${skips}` : ""}`;
      dropMsg.textContent = "";
      drop.hidden = true;
      paste.hidden = true;
      showStatus();
      input.focus();
      void run();
    } catch (error) {
      status.files.engine = [`Your files did not load: ${(error as Error).message}`, "bad"];
      showStatus();
    } finally {
      box.classList.remove("ingesting");
    }
  }
  const picked = (input: HTMLInputElement) => [...(input.files ?? [])].map((file) => ({ path: file.webkitRelativePath || file.name, file }));
  inputs.files.addEventListener("change", () => void read(picked(inputs.files), "these files").finally(() => (inputs.files.value = "")));
  inputs.folder.addEventListener("change", () => void read(picked(inputs.folder), "this folder").finally(() => (inputs.folder.value = "")));
  box.addEventListener("click", (e) => {
    const t = e.target as HTMLElement;
    const b = t.closest<HTMLButtonElement>("[data-pick]");
    if (b) inputs[b.dataset.pick as "files" | "folder"].click();
    if (t.closest("[data-paste]")) {
      drop.hidden = false;
      paste.hidden = false;
      $("textarea", paste).focus();
    }
    if (t.closest("[data-paste-cancel]")) {
      paste.hidden = true;
      drop.hidden = !!files;
    }
  });
  paste.addEventListener("submit", (e) => {
    e.preventDefault();
    const text = $<HTMLTextAreaElement>("textarea", paste).value;
    if (text.trim()) void read([{ path: "Pasted text", file: new Blob([text], { type: "text/plain" }) }], "the pasted text");
  });
  // Files dropped anywhere on the demo open "Your own files". Folders are walked here; the worker reads the files.
  const hasFiles = (e: DragEvent) => e.dataTransfer?.types.includes("Files") ?? false;
  box.addEventListener("dragover", (e) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    box.classList.add("dragging");
  });
  box.addEventListener("dragleave", (e) => {
    if (!box.contains(e.relatedTarget as Node | null)) box.classList.remove("dragging");
  });
  box.addEventListener("drop", async (e) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    box.classList.remove("dragging");
    const entries = [...(e.dataTransfer?.items ?? [])].map((i) => i.webkitGetAsEntry?.()).filter((x): x is FileSystemEntry => !!x);
    const out: Picked[] = [];
    if (entries.length) for (const entry of entries) await walk(entry, "", out);
    else for (const file of e.dataTransfer?.files ?? []) out.push({ path: file.name, file });
    void read(out, entries.some((x) => x.isDirectory) ? "this folder" : "these files");
  });

  /* ---------- A hybrid result, taken apart ---------- */
  const fused = $('[data-col="fused"]', box);
  fused.addEventListener("click", async (e) => {
    const b = (e.target as HTMLElement).closest<HTMLButtonElement>("button[data-why]");
    if (!b || !shown) return;
    const panel = $(`#why-${b.dataset.why}`, fused);
    const open = b.getAttribute("aria-expanded") === "true";
    // One at a time.
    for (const other of $$<HTMLButtonElement>('button[aria-expanded="true"]', fused)) {
      other.setAttribute("aria-expanded", "false");
      $(`#why-${other.dataset.why}`, fused).hidden = true;
    }
    if (open) return;
    const r = shown;
    const h = r.fused.find((x) => x.id === b.dataset.why)!;
    let x: Explained;
    try {
      x = await ask<Explained>({ op: "explain", collection: r.collection, q: r.q, id: h.id });
    } catch {
      // Only a stopped engine fails here, and the status line says so.
      return;
    }
    if (shown !== r) return;
    panel.innerHTML = why(h, x, r, meaning);
    panel.hidden = false;
    b.setAttribute("aria-expanded", "true");
  });
  fused.addEventListener("keydown", (e) => {
    if (e.key !== "Escape") return;
    const b = $<HTMLButtonElement>('button[aria-expanded="true"]', fused);
    if (!b) return;
    b.click();
    b.focus();
  });

  // The same document lights up in every column.
  cols.addEventListener("pointerover", (e) => {
    const id = (e.target as HTMLElement).closest<HTMLElement>("li[data-id]")?.dataset.id ?? "";
    for (const li of $$("li[data-id]", cols)) li.classList.toggle("lit", li.dataset.id === id);
  });
  cols.addEventListener("pointerleave", () => {
    for (const li of $$("li.lit", cols)) li.classList.remove("lit");
  });
  // On a phone the columns take turns.
  segment(box, "col", (v) => (cols.dataset.show = v));

  /* ---------- The model ---------- */
  const board = examples(document.getElementById("fig-board"), ask, ensure);
  // The page loads the model once, for every figure: whichever the reader asks first, this demo follows along.
  load.addEventListener("click", () => void loadModel().catch(() => {}));
  // The status lines are a live region. While the model downloads it is busy, so a screen reader hears how the load
  // ended, not every tenth of a megabyte (which it would also hear while the reader is in the hero's console).
  const region = $("[data-state]", box);
  onModel((e) => {
    if (e.type === "start") {
      load.disabled = true;
      gate.classList.add("busy");
      region.setAttribute("aria-busy", "true");
      msg("model", `Fetching ${model.id}…`, "on");
    } else if (e.type === "progress") {
      bar.style.transform = `scaleX(${e.loaded / e.total})`;
      $('[data-msg="model"]', box).textContent = `Fetching ${model.id}: ${fmt(e.loaded / 1e6, 1)} of ${fmt(e.total / 1e6, 1)} MB`;
    } else if (e.type === "error") {
      region.removeAttribute("aria-busy");
      msg("model", `The model did not load: ${e.error.message}`, "bad");
      load.disabled = false;
      gate.classList.remove("busy");
    } else {
      region.removeAttribute("aria-busy");
      const r = e.result;
      meaning = true;
      modelId = r.id;
      for (const [c, x] of Object.entries(r.embedded) as [CollectionId, { docs: number; ms: number }][]) embedded(c, x.docs, x.ms);
      // The first report says how the model got in.
      const first = r.embedded[collection];
      if (first) status[collection].model = `${r.id} admitted by its pinned manifest in ${fmt(r.ms)} ms; ${collection === "files" ? plural(first.docs, "window") : plural(first.docs, "item")} embedded in ${fmt(first.ms)} ms`;
      box.classList.add("meaning");
      cols.classList.add("meaning");
      gate.hidden = true;
      showStatus();
      void run().then(() => board?.ready());
    }
  });

  void (async () => {
    try {
      // The demo opens on frankensearch's source, which it asks for as soon as the engine is up.
      await start("source");
    } catch (error) {
      // Every collection says so, whichever the reader turns to, and there is nothing to load the model into.
      for (const c of COLLECTIONS) status[c].engine = [`The engine did not start: ${(error as Error).message}`, "bad"];
      load.disabled = true;
      clear();
      return showStatus();
    }
    booted = true;
    box.classList.add("ready");
    try {
      // A collection that does not load says so itself (ensure).
      await ensure(collection);
    } catch {
      return clear();
    }
    await run();
  })();
}

/** Walks a dropped folder, leaving out the folders inside it that SKIP_DIR names, into files with their paths. */
async function walk(entry: FileSystemEntry, path: string, out: Picked[]): Promise<void> {
  if (out.length > 5_000) return;
  if (entry.isFile) {
    const file = await new Promise<File>((resolve, reject) => (entry as FileSystemFileEntry).file(resolve, reject));
    out.push({ path: path + file.name, file });
    return;
  }
  // The dropped folder itself is read whatever its name; below it, each folder's own name is tested (its parents were).
  if (!entry.isDirectory || (path && SKIP_DIR.test(`${entry.name}/`))) return;
  const reader = (entry as FileSystemDirectoryEntry).createReader();
  for (;;) {
    const batch = await new Promise<FileSystemEntry[]>((resolve, reject) => reader.readEntries(resolve, reject));
    if (!batch.length) break;
    for (const e of batch) await walk(e, `${path}${entry.name}/`, out);
  }
}

/**
 * The examples board: the build drew the engine's ranks; once the model is loaded and the board comes near, the
 * reader's own engine asks the same questions of the Rust standard library and draws its answers over them.
 */
function examples(fig: HTMLElement | null, ask: Ask, ensure: (c: CollectionId) => Promise<void>) {
  if (!fig) return null;
  const el = $("[data-board]", fig);
  const state = $("[data-board-state] .now", fig);
  let model = false;
  let near = false;
  let done = false;
  const go = async () => {
    if (done || !model || !near) return;
    done = true;
    io.disconnect();
    state.textContent = "Asking all twelve in your browser…";
    try {
      await ensure(BOARD.collection);
      const r = await ask<{ ranks: Ranks[]; ms: number }>({ op: "ranks", collection: BOARD.collection, rows: boardRows().map(({ q, target }) => ({ q, target })), limit: BOARD.limit, k: RRF_K });
      BOARD.groups.forEach((_, g) => ($(`[data-group="${g}"]`, el).innerHTML = boardBody(g, r.ranks)));
      el.classList.add("live");
      state.textContent = `Asked just now in your browser: ${plural(r.ranks.length, "search", "searches")} in ${fmt(r.ms, 1)} ms.`;
    } catch (error) {
      state.textContent = `The board did not run: ${(error as Error).message}`;
    }
  };
  const io = visible(fig, (shown) => {
    near = shown;
    void go();
  });
  return {
    ready() {
      model = true;
      void go();
    },
  };
}
