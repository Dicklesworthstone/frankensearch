/**
 * How to talk to the engine (web/wasm/src/lib.rs: text in, JSON out) and the search reply in the shape the
 * page draws. Shared by the worker (engine.ts) and the build, which asks the live demo's first question
 * ahead of time (src/build.ts) so the demo can hold its final size before the engine starts on the page.
 * It lives apart from engine.ts because that file is the worker itself: importing it would install the
 * worker's message handler in the build.
 */

export interface Item {
  title: string;
  crate: string;
  path: string;
  line: number;
  text: string;
}
export type Exports = Record<string, (n: number) => number> & { memory: WebAssembly.Memory };
export type Call = (name: string, text?: string) => any;

/** One engine call: text in, JSON out. */
export function caller(exports: Exports): Call {
  const encoder = new TextEncoder();
  const decoder = new TextDecoder();
  return (name, text = "") => {
    const bytes = encoder.encode(text);
    // Size the input first: it may grow memory, which detaches any view taken before.
    const at = exports.fs_input!(bytes.length);
    new Uint8Array(exports.memory.buffer, at, bytes.length).set(bytes);
    const status = exports[name]!(0);
    const reply = JSON.parse(decoder.decode(new Uint8Array(exports.memory.buffer, exports.fs_output_ptr!(0), exports.fs_output_len!(0))));
    if (status !== 0) throw new Error(reply.error ?? `${name} failed`);
    return reply;
  };
}

/** Indexes the corpus: each item's position is its id. */
export const index = (call: Call, items: Item[]) =>
  call("fs_index", JSON.stringify({ docs: items.map((it, i) => ({ id: String(i), title: it.title, text: it.text })) }));

/** A search, with each hit's item attached so the page only has to draw. */
export function search(call: Call, items: Item[], q: string, limit: number, k: number) {
  const r = call("fs_search", JSON.stringify({ q, limit, k }));
  const item = (id: string) => {
    const it = items[Number(id)]!;
    return { id, title: it.title, crate: it.crate, path: it.path, line: it.line, snippet: r.snippets[id] ?? null, text: it.text };
  };
  return {
    q,
    class: r.class,
    budgets: r.budgets,
    ms: r.ms,
    lexicalTotal: r.lexicalTotal,
    semanticTotal: r.semanticTotal,
    lexical: r.lexical.map((h: { id: string; score: number }) => ({ ...item(h.id), score: h.score })),
    semantic: r.semantic.map((h: { id: string; score: number }) => ({ ...item(h.id), score: h.score })),
    fused: r.fused.map((h: { id: string; score: number; lexicalRank: number | null; semanticRank: number | null }) => ({ ...item(h.id), score: h.score, lexicalRank: h.lexicalRank, semanticRank: h.semanticRank })),
  };
}
