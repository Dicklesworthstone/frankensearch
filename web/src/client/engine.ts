/// <reference lib="webworker" />
/**
 * The page's engine worker: frankensearch's own engine (web/wasm, compiled to wasm32-wasip1) behind a
 * message channel, so indexing, reading files and loading the model never block the page. The page runs one,
 * shared by every figure that asks the engine something (client/connection.ts).
 *
 * The engine keeps each collection apart (frankensearch's source, the Rust standard library, the reader's
 * own files), so switching between them costs nothing once each is indexed. The reader's files are read
 * here, from the File objects the page hands over: nothing leaves the browser.
 *
 * The engine sees a WASI filesystem with one directory, /model, kept in memory. The model's files are
 * fetched, joined from their parts and placed there; the engine then admits them exactly as a native
 * build would (pinned SHA-256, golden-vector certificate) before it embeds anything.
 */
import { ConsoleStdout, Directory, File, OpenFile, PreopenDirectory, WASI } from "@bjorn3/browser_wasi_shim";
import type { Item as SourceItem } from "../corpus";
import type { StdItem } from "../std";
import { caller, embed, explain, fuse, identity, index, precision, ranks, search, type Call, type Exports, type Ranked } from "./bridge";
import { asText, fromFile, fromSource, fromStd, FILES, type CollectionId, type Doc } from "./collections";

export type ModelFile = { name: string; size: number; parts: string[] };
/** A file picked, dropped or pasted on the page, with its path inside a picked folder. */
export type Picked = { path: string; file: Blob };
export type Request =
  | { op: "boot"; wasm: string }
  | { op: "load"; collection: "source" | "std"; url: string }
  | { op: "files"; files: Picked[] }
  | { op: "model"; files: ModelFile[] }
  | { op: "search"; collection: CollectionId; q: string; limit: number; k: number }
  | { op: "explain"; collection: CollectionId; q: string; id: string }
  | { op: "ranks"; collection: CollectionId; rows: { q: string; target: string }[]; limit: number; k: number }
  | { op: "fuse"; lexical: Ranked[]; semantic: Ranked[]; limit: number; k: number }
  | { op: "identity"; index: string; query: string }
  | { op: "precision"; collection: CollectionId; q: string };

/** What indexing a collection reports; `embedMs` once the model has embedded it. */
export type Loaded = { docs: number; fetchMs: number; indexMs: number; embedMs: number | null };
/** What reading the reader's files reports. */
export type Read = Loaded & {
  files: number;
  chars: number;
  /** Not text; over the size of one file; past the total size; past the number of files. */
  skipped: { binary: number; large: number; over: number; many: number };
};

const scope = self as unknown as DedicatedWorkerGlobalScope;
const model = new Directory(new Map());
const docs: Partial<Record<CollectionId, Doc[]>> = {};
let modelLoaded = false;
/** One engine call: text in, JSON out (see bridge.ts). */
let call: Call;
/** The engine's start. The model and the reader's files can arrive before it has finished, so they wait for it. */
let booting: Promise<unknown> | undefined;
const booted = () => booting ?? Promise.reject(new Error("the engine has not been started"));

async function boot(wasm: string) {
  const started = performance.now();
  const stdio = [new OpenFile(new File([])), ConsoleStdout.lineBuffered((l) => console.log(l)), ConsoleStdout.lineBuffered((l) => console.warn(l))];
  // The shim logs every file lookup unless told otherwise.
  const wasi = new WASI([], [], [...stdio, new PreopenDirectory("/model", model.contents)], { debug: false });
  const instance = await WebAssembly.instantiate(await WebAssembly.compileStreaming(fetch(wasm)), { wasi_snapshot_preview1: wasi.wasiImport });
  wasi.initialize(instance as unknown as { exports: { memory: WebAssembly.Memory; _initialize?: () => unknown } });
  call = caller(instance.exports as Exports);
  return { loadMs: performance.now() - started };
}

/** Indexes a collection, and embeds it at once if the model is already loaded. */
function put(collection: CollectionId, list: Doc[], fetchMs: number): Loaded {
  // Recorded once the engine holds it: the rows a search reply names are looked up here, and the model embeds
  // every collection recorded.
  const indexed = index(call, collection, list);
  docs[collection] = list;
  const embedded = modelLoaded ? embed(call, collection) : null;
  return { docs: list.length, fetchMs, indexMs: indexed.ms, embedMs: embedded?.ms ?? null };
}

/** `early`: started before the page asked (see below); it lets the engine's own reply go out before indexing holds the worker. */
async function load(collection: "source" | "std", url: string, early = false) {
  const started = performance.now();
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  const raw = await res.json();
  const list = collection === "source" ? (raw as SourceItem[]).map(fromSource) : (raw as StdItem[]).map(fromStd);
  await booted();
  if (early) await new Promise((resolve) => setTimeout(resolve));
  return put(collection, list, performance.now() - started);
}

/** Reads the reader's text files, cuts them into windows and indexes them as the "files" collection. */
async function readFiles(files: Picked[]): Promise<Read> {
  const started = performance.now();
  const skipped = { binary: 0, large: 0, over: 0, many: 0 };
  const list: Doc[] = [];
  let total = 0;
  let read = 0;
  let chars = 0;
  for (const { path, file } of files) {
    if (file.size > FILES.maxFileBytes) {
      skipped.large++;
      continue;
    }
    if (read >= FILES.maxFiles) {
      skipped.many++;
      continue;
    }
    if (total + file.size > FILES.maxTotalBytes) {
      skipped.over++;
      continue;
    }
    const text = file.size ? asText(new Uint8Array(await file.arrayBuffer())) : "";
    if (text === null) {
      skipped.binary++;
      continue;
    }
    if (!text.trim()) continue;
    total += file.size;
    read++;
    chars += text.length;
    list.push(...fromFile(path, text));
  }
  // Nothing readable: the files already indexed, if any, stay.
  if (!list.length) return { docs: 0, fetchMs: performance.now() - started, indexMs: 0, embedMs: null, files: 0, chars: 0, skipped };
  const readMs = performance.now() - started;
  await booted();
  return { ...put("files", list, readMs), files: read, chars, skipped };
}

async function loadModel(files: ModelFile[], progress: (loaded: number, total: number) => void) {
  const total = files.reduce((n, f) => n + f.size, 0);
  let loaded = 0;
  const started = performance.now();
  for (const file of files) {
    const bytes = new Uint8Array(file.size);
    let at = 0;
    for (const part of file.parts) {
      const res = await fetch(part);
      if (!res.ok || !res.body) throw new Error(`${part}: HTTP ${res.status}`);
      const reader = res.body.getReader();
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        bytes.set(value, at);
        at += value.length;
        loaded += value.length;
        progress(loaded, total);
      }
    }
    model.contents.set(file.name, new File(bytes, { readonly: true }));
  }
  const fetchMs = performance.now() - started;
  await booted();
  const admitted = call("fs_load_model", "/model") as { id: string; dimension: number; ms: number };
  modelLoaded = true;
  // Every collection indexed so far is embedded now; any indexed later embeds itself (put).
  const embedded: Partial<Record<CollectionId, { docs: number; ms: number }>> = {};
  for (const c of Object.keys(docs) as CollectionId[]) embedded[c] = embed(call, c);
  return { ...admitted, fetchMs, embedded };
}

/*
 * The page names the engine, and the collection it will ask for first, in this worker's own address (its fragment, which
 * is not fetched; see connection.ts), so that both start as soon as this script has run. The page posts its first
 * request as it creates the worker, but the browser holds a message to a worker until the page's own thread has heard
 * that the worker's script has run, and on a busy phone that came tens of milliseconds later. The requests, when they
 * arrive, wait for the work already under way: what they get is what they would have started themselves.
 */
const early = new Map<string, Promise<Loaded>>();
const loadKey = (collection: string, url: string) => `${collection} ${url}`;
{
  const hint = new URLSearchParams(location.hash.slice(1));
  const wasm = hint.get("wasm");
  if (wasm) {
    booting = boot(wasm);
    // Its failure is reported to the request that asks for it.
    booting.catch(() => {});
    const first = hint.get("first");
    const url = hint.get("url");
    if ((first === "source" || first === "std") && url) {
      const loaded = load(first, url, true);
      loaded.catch(() => {});
      early.set(loadKey(first, url), loaded);
    }
  }
}
/** A collection's load: the one already under way for it, once, or a new one (a failed load can be asked again). */
function loadOnce(collection: "source" | "std", url: string) {
  const key = loadKey(collection, url);
  const started = early.get(key);
  early.delete(key);
  return started ?? load(collection, url);
}

const listOf = (collection: CollectionId) => {
  const list = docs[collection];
  if (!list) throw new Error(`nothing is indexed in ${collection}`);
  return list;
};

scope.addEventListener("message", async (event: MessageEvent<{ id: number; request: Request }>) => {
  const { id, request: r } = event.data;
  try {
    let result: unknown;
    if (r.op === "boot") result = await (booting ??= boot(r.wasm));
    else if (r.op === "load") result = await loadOnce(r.collection, r.url);
    else if (r.op === "files") result = await readFiles(r.files);
    else if (r.op === "model") result = await loadModel(r.files, (loaded, total) => scope.postMessage({ id, progress: { loaded, total } }));
    else if (r.op === "search") result = search(call, r.collection, listOf(r.collection), r.q, r.limit, r.k);
    else if (r.op === "explain") result = explain(call, r.collection, r.q, r.id);
    else if (r.op === "ranks") result = ranks(call, r.collection, listOf(r.collection), r.rows, r.limit, r.k);
    else if (r.op === "fuse") result = fuse(call, r.lexical, r.semantic, r.limit, r.k);
    else if (r.op === "identity") result = identity(call, r.index, r.query);
    else result = precision(call, r.collection, listOf(r.collection), r.q);
    scope.postMessage({ id, ok: true, result });
  } catch (error) {
    scope.postMessage({ id, ok: false, error: error instanceof Error ? error.message : String(error) });
  }
});
