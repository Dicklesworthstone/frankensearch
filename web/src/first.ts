/**
 * The live demo's first question, asked at build time of the same engine.wasm, corpus and WASI shim the
 * page uses. The page draws this answer unseen, so the demo already has its final size while the engine
 * starts in the browser; the engine then draws the same answer over it (see figures/live.ts).
 */
import { ConsoleStdout, File, OpenFile, PreopenDirectory, WASI } from "@bjorn3/browser_wasi_shim";
import { caller, index, search, type Exports, type Item } from "./client/bridge";

export function firstAnswer(wasm: BufferSource, items: Item[], q: string, limit: number, k: number) {
  const wasi = new WASI([], [], [new OpenFile(new File([])), ConsoleStdout.lineBuffered(() => {}), ConsoleStdout.lineBuffered(() => {}), new PreopenDirectory("/model", new Map())], { debug: false });
  const instance = new WebAssembly.Instance(new WebAssembly.Module(wasm), { wasi_snapshot_preview1: wasi.wasiImport });
  wasi.initialize(instance as never);
  const call = caller(instance.exports as Exports);
  index(call, items);
  return search(call, items, q, limit, k);
}
