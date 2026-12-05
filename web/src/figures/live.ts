/**
 * The live demo: frankensearch's own engine, in a Web Worker, searching the project's source.
 * See src/client/engine.ts for the worker and web/wasm for the engine.
 */
import { escape } from "../parts";
import type { Request } from "../client/engine";
import { $, $$, fmt, segment } from "./lib";

type Hit = { id: string; title: string; crate: string; path: string; line: number; snippet: string | null; text: string; score: number; lexicalRank?: number | null; semanticRank?: number | null };
export type Reply = { q: string; class: string; ms: { lexical: number; embed: number; vector: number; fuse: number }; lexical: Hit[]; semantic: Hit[]; fused: Hit[]; lexicalTotal: number; semanticTotal: number };
export type Column = "lexical" | "semantic" | "fused";

const REPO = "https://github.com/Dicklesworthstone/frankensearch/blob/main/";
const CLASS: Record<string, string> = { Identifier: "Identifier", ShortKeyword: "Short keyword", NaturalLanguage: "Question", Empty: "Empty" };
export const LIMIT = 6;
/** Reciprocal rank fusion's constant. */
export const RRF_K = 60;

/** A message channel to the worker, one promise per request. */
function connect(url: string) {
  const worker = new Worker(url, { type: "module" });
  let next = 0;
  const waiting = new Map<number, { resolve: (v: any) => void; reject: (e: Error) => void; progress?: (p: { loaded: number; total: number }) => void }>();
  worker.addEventListener("message", (e: MessageEvent) => {
    const { id, ok, result, error, progress } = e.data;
    const w = waiting.get(id);
    if (!w) return;
    if (progress) return w.progress?.(progress);
    waiting.delete(id);
    ok ? w.resolve(result) : w.reject(new Error(error));
  });
  return <T>(request: Request, progress?: (p: { loaded: number; total: number }) => void) =>
    new Promise<T>((resolve, reject) => {
      const id = next++;
      waiting.set(id, { resolve, reject, progress });
      worker.postMessage({ id, request });
    });
}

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
/** The doc comment, without the signature that leads the indexed text. */
const doc = (text: string) => text.slice(text.indexOf(". ") + 2);
// The browser's clock steps in tenths of a millisecond on most pages, so faster work reads as zero.
const time = (ms: number) => (ms < 0.1 ? "< 0.1 ms" : ms < 1 ? `${fmt(ms, 2)} ms` : `${fmt(ms, 1)} ms`);

// What the demo draws for an answer. The build draws its first answer with these too (chapters/live.ts),
// so that the page holds the same rows, at the same size, before the engine has started.
const row = (h: Hit, i: number, key: Column, meaning: boolean) => {
  const [kind, ...name] = h.title.split(" ");
  const sources =
    key === "fused"
      ? `<span class="prov">${h.lexicalRank != null ? `<i class="by-kw">keyword #${h.lexicalRank + 1}</i>` : ""}${h.semanticRank != null ? `<i class="by-mn">meaning #${h.semanticRank + 1}</i>` : ""}${h.lexicalRank == null && meaning ? '<i class="only">meaning only</i>' : ""}</span>`
      : `<span class="sc num">${key === "lexical" ? fmt(h.score, 2) : fmt(h.score, 3)}</span>`;
  const text = h.snippet && /\u0001/.test(h.snippet) ? highlight(h.snippet) : escape(doc(h.text).slice(0, 170)) + (doc(h.text).length > 170 ? "…" : "");
  return `<li data-id="${h.id}"><a href="${REPO}${escape(h.path)}#L${h.line}" target="_blank" rel="noopener"><span class="rk num">${i + 1}</span><span class="lt-main"><span class="lt-title"><span class="kind">${escape(kind!)}</span><b>${escape(name.join(" "))}</b><span class="crate">${escape(h.crate)}</span></span><span class="lt-snip">${text}</span>${sources}</span></a></li>`;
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
      ? `<b>${missed} of the top ${r.fused.length}</b> came from meaning alone; keyword search did not return them. The whole search took <b>${time(total)}</b> in your browser.`
      : `Keyword and meaning agree on this one. The whole search took <b>${time(total)}</b> in your browser.`
    : `Keyword search took <b>${time(r.ms.lexical)}</b> over ${fmt(r.lexicalTotal)} candidate${r.lexicalTotal === 1 ? "" : "s"}. Load the meaning model to search by intent.`;
}
/** The engine's report once it has started. */
export const running = (items: number, indexMs: number) => `Engine running: ${fmt(items)} items indexed by Quill in ${fmt(indexMs)} ms`;

export default function mount(root: HTMLElement) {
  // Not `.live`: the figure's "Interactive" tag carries that class too.
  const box = $("[data-worker]", root);
  const input = $<HTMLInputElement>("[data-input]", box);
  const cls = $("[data-class]", box);
  const cols = $(".live-cols", box);
  const gate = $("[data-gate]", box);
  const load = $<HTMLButtonElement>("[data-load]", box);
  const bar = $("[data-progress]", box);
  const sum = $("[data-sum]", box);
  const msg = (step: string, text: string, state: "on" | "done" | "bad" = "done") => {
    $(`[data-msg="${step}"]`, box).textContent = text;
    $(`[data-stage="${step}"]`, box).className = `lstep ${state}`;
  };
  const ask = connect(box.dataset.worker!);
  const model = JSON.parse(box.dataset.model!) as { id: string; bytes: number; files: { name: string; size: number; parts: string[] }[] };
  let ready = false;
  let meaning = false;
  let asked = 0;

  function draw(r: Reply) {
    cls.textContent = CLASS[r.class] ?? r.class;
    cls.dataset.cls = r.class;
    const times = took(r, meaning);
    for (const key of ["lexical", "semantic", "fused"] as const) {
      $(`[data-col="${key}"]`, box).innerHTML = list(r, key, meaning);
      $(`[data-t="${key}"]`, box).textContent = times[key];
    }
    sum.innerHTML = summary(r, meaning);
    // The build's unseen answer is replaced: show the columns.
    delete box.dataset.pending;
  }
  /** Empties the columns, the build's unseen answer included (its times stand in for the reader's). */
  function clear() {
    for (const ol of $$("[data-col]", box)) ol.innerHTML = "";
    if ("pending" in box.dataset) for (const t of $$("[data-t]", box)) t.textContent = "";
    sum.textContent = "";
    cls.textContent = "";
    delete box.dataset.pending;
  }

  async function run() {
    if (!ready) return;
    const q = input.value.trim();
    const mine = ++asked;
    if (!q) return clear();
    const r = await ask<Reply>({ op: "search", q, limit: LIMIT, k: RRF_K });
    if (mine === asked) draw(r);
  }
  let timer = 0;
  input.addEventListener("input", () => {
    clearTimeout(timer);
    timer = window.setTimeout(run, 40);
  });
  $("[data-examples]", box).addEventListener("click", (e) => {
    const b = (e.target as HTMLElement).closest<HTMLButtonElement>("button[data-q]");
    if (!b) return;
    input.value = b.dataset.q!;
    void run();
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

  load.addEventListener("click", async () => {
    load.disabled = true;
    gate.classList.add("busy");
    msg("model", `Fetching ${model.id}…`, "on");
    try {
      const r = await ask<{ id: string; dimension: number; ms: number; fetchMs: number; embedMs: number; docs: number }>({ op: "model", files: model.files }, ({ loaded, total }) => {
        bar.style.transform = `scaleX(${loaded / total})`;
        $('[data-msg="model"]', box).textContent = `Fetching ${model.id}: ${fmt(loaded / 1e6, 1)} of ${fmt(total / 1e6, 1)} MB`;
      });
      meaning = true;
      cols.classList.add("meaning");
      gate.hidden = true;
      msg("model", `${r.id} admitted by its pinned manifest in ${fmt(r.ms)} ms; ${fmt(r.docs)} items embedded in ${fmt(r.embedMs)} ms`);
      await run();
    } catch (error) {
      msg("model", `The model did not load: ${(error as Error).message}`, "bad");
      load.disabled = false;
      gate.classList.remove("busy");
    }
  });

  void (async () => {
    try {
      const r = await ask<{ items: number; loadMs: number; indexMs: number }>({ op: "boot", wasm: box.dataset.wasm!, corpus: box.dataset.corpus! });
      ready = true;
      box.classList.add("ready");
      msg("engine", running(r.items, r.indexMs));
      await run();
    } catch (error) {
      clear();
      msg("engine", `The engine did not start: ${(error as Error).message}`, "bad");
    }
  })();
}
