/**
 * How to talk to the engine (web/wasm/src/lib.rs: text in, JSON out) and the search reply in the shape the
 * page draws. Shared by the worker (engine.ts) and the build, which asks the live demo's first question
 * ahead of time and fills in the examples board (src/build.ts), so the demo holds its final size before the
 * engine starts on the page. It lives apart from engine.ts because that file is the worker itself: importing
 * it would install the worker's message handler in the build.
 */
import type { CollectionId, Doc } from "./collections";

export type { CollectionId, Doc };
export type Exports = Record<string, (n: number) => number> & { memory: WebAssembly.Memory };
export type Call = (name: string, text?: string) => any;

/** One result as the page draws it: the document's row, its snippet and its scores. */
export type Hit = Omit<Doc, "title" | "text"> & {
  id: string;
  snippet: string | null;
  score: number;
  lexicalRank?: number | null;
  semanticRank?: number | null;
  /** BM25, when keyword search returned it. */
  lexicalScore?: number | null;
  /** Cosine similarity, when meaning search returned it. */
  semanticScore?: number | null;
};
export type Reply = {
  collection: CollectionId;
  q: string;
  class: string;
  /** How many candidates each side was allowed: the query's class sets them. */
  budgets: { lexical: number; semantic: number };
  ms: { lexical: number; embed: number; vector: number; fuse: number };
  lexical: Hit[];
  semantic: Hit[];
  fused: Hit[];
  lexicalTotal: number;
  semanticTotal: number;
};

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

/** Indexes one collection, replacing what it held: each document's position is its id. */
export const index = (call: Call, collection: CollectionId, docs: Doc[]) =>
  call("fs_index", JSON.stringify({ collection, docs: docs.map((d, i) => ({ id: String(i), title: d.title, text: d.text })) })) as { docs: number; ms: number };

/** Embeds every document of one collection with the loaded model. */
export const embed = (call: Call, collection: CollectionId) => call("fs_embed_all", JSON.stringify({ collection })) as { docs: number; ms: number };

/** A search, with each hit's row attached so the page only has to draw. */
export function search(call: Call, collection: CollectionId, docs: Doc[], q: string, limit: number, k: number): Reply {
  const r = call("fs_search", JSON.stringify({ collection, q, limit, k }));
  const row = (h: { id: string; score: number }) => {
    const { title: _t, text: _x, ...shown } = docs[Number(h.id)]!;
    return { ...shown, id: h.id, score: h.score, snippet: (r.snippets[h.id] as string | undefined) ?? null };
  };
  return {
    collection,
    q,
    class: r.class,
    budgets: r.budgets,
    ms: r.ms,
    lexicalTotal: r.lexicalTotal,
    semanticTotal: r.semanticTotal,
    lexical: r.lexical.map(row),
    semantic: r.semantic.map(row),
    fused: r.fused.map((h: { id: string; score: number; lexicalRank: number | null; semanticRank: number | null; lexicalScore: number | null; semanticScore: number | null }) => ({
      ...row(h),
      lexicalRank: h.lexicalRank,
      semanticRank: h.semanticRank,
      lexicalScore: h.lexicalScore,
      semanticScore: h.semanticScore,
    })),
  };
}

/** One document's BM25 score, split by query term and field: the same prepared query the search scored. */
export type Explained = { score: number; terms: { term: string; field: string; score: number; docFreq: number | null; idf: number | null }[] };
export const explain = (call: Call, collection: CollectionId, q: string, id: string) =>
  call("fs_explain", JSON.stringify({ collection, q, id })) as Explained;

/** Where one question's right answer ranks in each list: 1-based, or null when it is not in the top `limit`. */
export type Ranks = { keyword: number | null; meaning: number | null; hybrid: number | null };
export function ranks(call: Call, collection: CollectionId, docs: Doc[], rows: { q: string; target: string }[], limit: number, k: number) {
  const started = performance.now();
  const out = rows.map(({ q, target }) => {
    const r = call("fs_search", JSON.stringify({ collection, q, limit, k }));
    const at = (list: { id: string }[]) => {
      const i = list.findIndex((h) => docs[Number(h.id)]!.title === target);
      return i < 0 ? null : i + 1;
    };
    return { keyword: at(r.lexical), meaning: at(r.semantic), hybrid: at(r.fused) } satisfies Ranks;
  });
  return { ranks: out, ms: performance.now() - started };
}
