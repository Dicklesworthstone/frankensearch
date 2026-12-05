/// <reference lib="webworker" />
/**
 * The live demo's worker: frankensearch's own engine (web/wasm, compiled to wasm32-wasip1) behind a
 * message channel, so indexing and model loading never block the page.
 *
 * The engine sees a WASI filesystem with one directory, /model, kept in memory. The model's files are
 * fetched, joined from their parts and placed there; the engine then admits them exactly as a native
 * build would (pinned SHA-256, golden-vector certificate) before it embeds anything.
 */
import { ConsoleStdout, Directory, File, OpenFile, PreopenDirectory, WASI } from "@bjorn3/browser_wasi_shim";
import { caller, index, search, type Call, type Exports, type Item } from "./bridge";

export type { Item };
export type Request =
  | { op: "boot"; wasm: string; corpus: string }
  | { op: "model"; files: { name: string; size: number; parts: string[] }[] }
  | { op: "search"; q: string; limit: number; k: number }
  | { op: "explain"; q: string; id: string };

const scope = self as unknown as DedicatedWorkerGlobalScope;
const model = new Directory(new Map());
let items: Item[] = [];
/** One engine call: text in, JSON out (see bridge.ts). */
let call: Call;

async function boot(wasm: string, corpus: string) {
  const started = performance.now();
  const stdio = [new OpenFile(new File([])), ConsoleStdout.lineBuffered((l) => console.log(l)), ConsoleStdout.lineBuffered((l) => console.warn(l))];
  // The shim logs every file lookup unless told otherwise.
  const wasi = new WASI([], [], [...stdio, new PreopenDirectory("/model", model.contents)], { debug: false });
  const [module, list] = await Promise.all([
    WebAssembly.compileStreaming(fetch(wasm)),
    fetch(corpus).then((r) => r.json() as Promise<Item[]>),
  ]);
  const instance = await WebAssembly.instantiate(module, { wasi_snapshot_preview1: wasi.wasiImport });
  wasi.initialize(instance as unknown as { exports: { memory: WebAssembly.Memory; _initialize?: () => unknown } });
  call = caller(instance.exports as Exports);
  items = list;
  const loaded = performance.now() - started;
  const indexed = index(call, items);
  return { items: items.length, loadMs: loaded, indexMs: indexed.ms };
}

async function loadModel(files: { name: string; size: number; parts: string[] }[], progress: (loaded: number, total: number) => void) {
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
  const admitted = call("fs_load_model", "/model");
  const embedded = call("fs_embed_all");
  return { ...admitted, fetchMs, embedMs: embedded.ms, docs: embedded.docs };
}

scope.addEventListener("message", async (event: MessageEvent<{ id: number; request: Request }>) => {
  const { id, request } = event.data;
  try {
    let result: unknown;
    if (request.op === "boot") result = await boot(request.wasm, request.corpus);
    else if (request.op === "model") result = await loadModel(request.files, (loaded, total) => scope.postMessage({ id, progress: { loaded, total } }));
    else if (request.op === "search") result = search(call, items, request.q, request.limit, request.k);
    else result = call("fs_explain", JSON.stringify({ q: request.q, id: request.id }));
    scope.postMessage({ id, ok: true, result });
  } catch (error) {
    scope.postMessage({ id, ok: false, error: error instanceof Error ? error.message : String(error) });
  }
});
