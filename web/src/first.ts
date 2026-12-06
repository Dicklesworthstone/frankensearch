/**
 * The live demo's first question, asked at build time of the same engine.wasm, collection and WASI shim the
 * page uses. The page draws this answer unseen, so the demo already has its final size while the engine
 * starts in the browser; the engine then draws the same answer over it (see figures/live.ts).
 * src/build.ts asks it together with the examples board (askAhead); this is the same question on its own.
 */
import { ConsoleStdout, File, OpenFile, PreopenDirectory, WASI } from "@bjorn3/browser_wasi_shim";
import { caller, index, search, type CollectionId, type Doc, type Exports } from "./client/bridge";

export function firstAnswer(wasm: BufferSource, collection: CollectionId, docs: Doc[], q: string, limit: number, k: number) {
  const wasi = new WASI([], [], [new OpenFile(new File([])), ConsoleStdout.lineBuffered(() => {}), ConsoleStdout.lineBuffered(() => {}), new PreopenDirectory("/model", new Map())], { debug: false });
  const instance = new WebAssembly.Instance(new WebAssembly.Module(wasm), { wasi_snapshot_preview1: wasi.wasiImport });
  wasi.initialize(instance as never);
  const call = caller(instance.exports as Exports);
  index(call, collection, docs);
  return search(call, collection, docs, q, limit, k);
}
