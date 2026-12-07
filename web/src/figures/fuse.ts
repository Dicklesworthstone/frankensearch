/**
 * The fusion figure: the eight documents fsfs returned for one recorded search, at their real places in its keyword and
 * meaning lists, merged at the K the reader picks. Each merge is frankensearch's own `rrf_fuse`, run by the page's
 * engine (client/connection.ts, web/wasm/src/figures.rs); the build drew the first one, at K = 60, with the same engine.
 */
import type { FusedRank, Ranked } from "../client/bridge";
import { ready, start, type Ask } from "../client/connection";
import { escape } from "../parts";
import { $, $$, calm, setText, slider, time } from "./lib";

/** A recorded hit: its key, its short path, and its 0-based place in the keyword and meaning lists. */
export type Doc = { k: string; p: string; l: number | null; s: number | null };
/** One merged document, best first: its fused score. */
export type Merged = { d: Doc; v: number };

/**
 * The two lists `rrf_fuse` merges, best first. A place none of the eight holds belongs to a file that missed the final
 * eight; a stand-in holds it, so every document keeps its recorded rank. fsfs recorded places, not scores, so scores
 * that fall with the place stand in for them: they order any exact tie between two keyword results as BM25 would.
 */
export function lists(docs: Doc[]) {
  const side = (place: (d: Doc) => number | null, name: string): Ranked[] => {
    const placed = docs.filter((d) => place(d) !== null);
    const n = Math.max(-1, ...placed.map((d) => place(d)!)) + 1;
    return Array.from({ length: n }, (_, r) => ({ id: placed.find((d) => place(d) === r)?.k ?? `(${name} ${r + 1})`, score: n - r }));
  };
  return { lexical: side((d) => d.l, "keyword"), semantic: side((d) => d.s, "meaning") };
}
/** The eight, in the order `rrf_fuse` returned them among the stand-ins. */
export function merged(docs: Doc[], hits: FusedRank[]): Merged[] {
  const byKey = new Map(docs.map((d) => [d.k, d]));
  return hits.filter((h) => byKey.has(h.id)).map((h) => ({ d: byKey.get(h.id)!, v: h.score }));
}

/** One list's share of a fused score: 1 / (K + rank), ranks counted from 1. */
export const share = (place: number | null, k: number) => (place !== null ? 1 / (k + place + 1) : 0);
/**
 * The same merge in JavaScript, drawn only when the page's engine could not start: `rrf_fuse`'s scores and its order
 * (higher score, then found by both lists, then the higher keyword score, then the id). src/live.test.ts holds it to
 * the engine at every K the slider offers.
 */
export const order = (docs: Doc[], k: number): Merged[] =>
  docs
    .map((d) => ({ d, v: share(d.s, k) + share(d.l, k) }))
    .sort(
      (a, b) =>
        b.v - a.v ||
        Number(b.d.l !== null && b.d.s !== null) - Number(a.d.l !== null && a.d.s !== null) ||
        (a.d.l ?? Infinity) - (b.d.l ?? Infinity) ||
        (a.d.k < b.d.k ? -1 : a.d.k > b.d.k ? 1 : 0),
    );

/** One sentence on what K did to the merged order. Drawn by the build for K = 60 and by the figure after. */
export function readout(ranked: Merged[], k: number) {
  const inBoth = ({ d }: Merged) => d.l !== null && d.s !== null;
  const both = ranked.filter(inBoth).length;
  if (ranked.slice(0, both).every(inBoth))
    return `At K = ${k}, the ${both} documents found by both searches hold the top ${both} places. First is <b>${escape(ranked[0]!.d.p)}</b>.`;
  // Some single-list document sits among the top `both` places, above a document both searches found.
  const climber = ranked.find((r) => !inBoth(r))!.d;
  return `At K = ${k}, a single first place in one list outweighs a pair of lower places, so <b>${escape(climber.p)}</b> climbs above a document that both searches found.`;
}

/** A merged row's bar: each list's share of the leader's score, as the scale of its segment. */
export const parts = ({ d }: Merged, k: number, top: number) => `--a:${(share(d.l, k) / top).toFixed(4)};--b:${(share(d.s, k) / top).toFixed(4)}`;
/** Who merged the lists on show: the engine in this browser, the same engine when the page was built, or neither. */
export const merger = (ms: number | null | "starting" | "js") =>
  ms === null
    ? "Merged by <code>rrf_fuse</code> when this page was built"
    : ms === "starting"
      ? "Starting the engine…"
      : ms === "js"
        ? "Merged in JavaScript: the engine did not start"
        : `Merged by <code>rrf_fuse</code> in your browser in ${escape(time(ms))}`;

export default function mount(root: HTMLElement) {
  const box = $(".fuse", root);
  const docs = JSON.parse(box.dataset.hits!) as Doc[];
  const { lexical, semantic } = lists(docs);
  const list = $("[data-merged]", root);
  const said = $("[data-readout]", root);
  /** What the readout says: the build's, at first. */
  let reading = said.innerHTML;
  const by = $("[data-by] .now", root);
  const rows = new Map($$("li", list).map((li) => [li.dataset.key!, li]));
  let shown = [...rows.keys()];
  const highlight = (key: string | null) => {
    for (const li of $$("[data-key]", box)) li.classList.toggle("lit", li.dataset.key === key);
  };
  box.addEventListener("pointerover", (e) => highlight((e.target as HTMLElement).closest<HTMLElement>("[data-key]")?.dataset.key ?? null));
  box.addEventListener("pointerleave", () => highlight(null));

  const draw = (ranked: Merged[], k: number, ms: number | "js") => {
    const top = ranked[0]!.v;
    // Only what changed is written: the engine's first merge, as the figure mounts below the view, gives the build's
    // ranks, bars and scores, and rewriting all eight rows restyled and laid them out for nothing.
    ranked.forEach((m, i) => {
      const li = rows.get(m.d.k)!;
      setText($(".rk", li), String(i + 1));
      const bar = $(".bar", li);
      const style = parts(m, k, top);
      if (bar.getAttribute("style") !== style) bar.setAttribute("style", style);
      setText($("b", li), m.v.toFixed(6));
    });
    const next = ranked.map((m) => m.d.k);
    if (next.join() !== shown.join()) {
      list.replaceChildren(...next.map((key) => rows.get(key)!));
      // Each row slides from its old place. Rows are all one height, so a place is a row's own height: no layout read.
      if (!calm())
        next.forEach((key, i) => {
          const dy = shown.indexOf(key) - i;
          if (dy) rows.get(key)!.animate([{ transform: `translateY(${dy * 100}%)` }, { transform: "none" }], { duration: 380, easing: "cubic-bezier(.2,.8,.2,1)" });
        });
      shown = next;
    }
    // The readout is a live region: it is written only when it says something new. The engine's first merge, made as
    // the figure mounts (well before it is in view), says what the build's did, and a screen reader would hear it.
    const text = readout(ranked, k);
    if (text !== reading) said.innerHTML = reading = text;
    by.innerHTML = merger(ms);
  };

  // Every merge the reader asks for is rrf_fuse's, run by the page's engine: one in flight at a time, and a drag that
  // outruns the engine merges its latest K next. Until the engine is up, the list waits for it (the reader moving K
  // starts it, if nothing has); only an engine that could not start leaves the merge to JavaScript.
  let ask: Ask | null = null;
  let failed = false;
  let busy = false;
  let wanted: number | null = null;
  const merge = async (k: number) => {
    if (failed) return draw(order(docs, k), k, "js");
    if (!ask || busy) {
      wanted = k;
      if (!ask) by.textContent = merger("starting");
      return;
    }
    busy = true;
    try {
      const r = await ask<{ hits: FusedRank[]; ms: number }>({ op: "fuse", lexical, semantic, limit: lexical.length + semantic.length, k });
      draw(merged(docs, r.hits), k, r.ms);
    } catch {
      draw(order(docs, k), k, "js");
    }
    busy = false;
    if (wanted !== null) {
      const next = wanted;
      wanted = null;
      void merge(next);
    }
  };
  const begin = () =>
    void start().catch(() => {
      failed = true;
      if (wanted !== null) void merge(wanted);
    });
  const k = slider(root, "k", (v) => String(v), (v) => {
    begin();
    void merge(v);
  });
  // Once the engine is up, it merges the K on show again (the build's, or one picked while it started), so what the
  // figure shows is this browser's own merge.
  void ready.then((a) => {
    ask = a;
    wanted = null;
    void merge(Number(k.input.value));
  });
}
