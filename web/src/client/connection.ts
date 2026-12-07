/**
 * The page's one connection to frankensearch's engine: one Web Worker (engine.ts) running one engine.wasm, shared by
 * every figure that asks it something. The build writes where the worker, the engine, the collections and the model
 * are served into one JSON element (#engine-config, see chapters/live.ts).
 *
 * Starting the engine fetches and compiles several megabytes, so nothing here starts it on its own. The live demo
 * starts it as it mounts, which is when it comes near the view (client/home.ts); another figure starts it only when
 * the reader works one of its controls. Figures that only need an engine someone else started wait on `ready`,
 * which never starts it, and draw what the build drew until then.
 */
import type { Loaded, ModelFile, Request } from "./engine";

export type Progress = (p: { loaded: number; total: number }) => void;
export type Ask = <T>(request: Request, progress?: Progress) => Promise<T>;
export interface Config {
  worker: string;
  wasm: string;
  /** frankensearch's source and the Rust standard library, each fetched the first time it is needed. */
  corpus: string;
  std: string;
  model: { id: string; bytes: number; files: ModelFile[] };
}
/** What loading the model reports: the model, how long each step took, and the collections it embedded. */
export type ModelLoaded = {
  id: string;
  dimension: number;
  ms: number;
  fetchMs: number;
  embedded: Partial<Record<"source" | "std" | "files", { docs: number; ms: number }>>;
};
export type ModelEvent =
  | { type: "start" }
  | { type: "progress"; loaded: number; total: number }
  | { type: "done"; result: ModelLoaded }
  | { type: "error"; error: Error };

let settings: Config | undefined;
export const config = (): Config => (settings ??= JSON.parse(document.getElementById("engine-config")!.textContent!) as Config);

/**
 * A message channel to the worker, one promise per request. The worker's address carries, in its fragment (which is not
 * fetched, so the script is the same file, cached the same way), the engine to start and the collection the page will
 * ask for first: the worker starts on both as soon as its script has run, before the page's first message reaches it
 * (see engine.ts).
 */
function connect(url: string, first?: "source" | "std"): Ask {
  const c = config();
  const hint = new URLSearchParams({ wasm: c.wasm });
  if (first) {
    hint.set("first", first);
    hint.set("url", first === "source" ? c.corpus : c.std);
  }
  const worker = new Worker(`${url}#${hint}`, { type: "module" });
  let next = 0;
  const waiting = new Map<number, { resolve: (v: any) => void; reject: (e: Error) => void; progress?: Progress }>();
  worker.addEventListener("message", (e: MessageEvent) => {
    const { id, ok, result, error, progress } = e.data;
    const w = waiting.get(id);
    if (!w) return;
    if (progress) return w.progress?.(progress);
    waiting.delete(id);
    ok ? w.resolve(result) : w.reject(new Error(error));
  });
  // A worker whose script did not load, or that died, answers nothing: every request, waiting or new, fails instead.
  let dead: Error | null = null;
  worker.addEventListener("error", (e: ErrorEvent) => {
    e.preventDefault();
    dead ??= new Error(e.message || "the engine’s worker did not load");
    for (const w of waiting.values()) w.reject(dead);
    waiting.clear();
  });
  return <T>(request: Request, progress?: Progress) =>
    new Promise<T>((resolve, reject) => {
      if (dead) return reject(dead);
      const id = next++;
      waiting.set(id, { resolve, reject, progress });
      worker.postMessage({ id, request });
    });
}

let channel: Ask | undefined;
let booting: Promise<{ loadMs: number }> | undefined;
let booted: (ask: Ask) => void;
/** The engine, once it has started; never starts it. A figure that waits here keeps the build's drawing until then. */
export const ready = new Promise<Ask>((resolve) => (booted = resolve));
/** Whether anything has started the engine yet. */
export const started = () => booting !== undefined;
/** Why the engine did not start, once its start has failed. */
let failure: Error | undefined;

/**
 * Starts the worker and the engine in it, once: every later call returns the first one's promise. A caller that asks
 * for a collection as soon as the engine is up names it (`first`): the worker fetches it while the engine compiles and
 * indexes it as the engine comes up, and collection() then gets that load.
 */
export function start(first?: "source" | "std") {
  return (booting ??= (async () => {
    const ask = (channel = connect(config().worker, first));
    try {
      const r = await ask<{ loadMs: number }>({ op: "boot", wasm: config().wasm });
      booted(ask);
      return r;
    } catch (error) {
      failure = error as Error;
      throw error;
    }
  })());
}

const collections: Partial<Record<"source" | "std", Promise<Loaded>>> = {};
/** Indexes one of the ready collections the first time anything needs it; a failed load can be asked again. */
export function collection(c: "source" | "std") {
  return (collections[c] ??= ready
    .then((ask) => ask<Loaded>({ op: "load", collection: c, url: c === "source" ? config().corpus : config().std }))
    .catch((error: Error) => {
      delete collections[c];
      throw error;
    }));
}

/* ---------- The meaning model: loaded once, for every figure, by whichever the reader asks first ---------- */
let loading: Promise<ModelLoaded> | undefined;
let last: ModelEvent | undefined;
let progressed: ModelEvent | undefined;
const listeners = new Set<(e: ModelEvent) => void>();
const tell = (e: ModelEvent) => {
  for (const l of listeners) l(e);
};
// On a fast connection the worker reports the download several times between two frames (about 480 reports for the
// whole model), and each report rewrites three or four elements of the page that only the next frame shows. So the
// listeners hear the latest report once, in that frame's callbacks, before it is drawn: each frame shows the same as if
// every report had been written at once. A report still waiting when the load ends is heard first, keeping the order.
let reporting = 0;
const emit = (e: ModelEvent) => {
  if (e.type === "progress") {
    progressed = e;
    reporting ||= requestAnimationFrame(() => {
      reporting = 0;
      tell(progressed!);
    });
    return;
  }
  if (reporting) {
    cancelAnimationFrame(reporting);
    reporting = 0;
    if (progressed) tell(progressed);
  }
  last = e;
  tell(e);
};
/**
 * Calls `listener` with every step of the model's load from now on, after catching it up: a load under way reports
 * its start and its latest progress, a finished one its result.
 */
export function onModel(listener: (e: ModelEvent) => void) {
  listeners.add(listener);
  if (last) listener(last);
  if (last?.type === "start" && progressed) listener(progressed);
}
/** The model, once it is loaded; never loads it. */
export const model = new Promise<ModelLoaded>((resolve) => onModel((e) => e.type === "done" && resolve(e.result)));

/** Loads the meaning model, once (the reader asked for it, so it starts the engine if nothing has). A failed load can be asked again. */
export function loadModel() {
  return (loading ??= (async () => {
    progressed = undefined;
    emit({ type: "start" });
    try {
      // Sent right behind the engine's start, not after it: the worker fetches the model while the engine compiles,
      // and admits it once the engine is up (an engine that fails to start fails this too).
      const engine = start();
      engine.catch(() => {});
      // An engine that has already failed to start has nothing to admit the model into: the load fails now, rather
      // than after the worker has fetched the whole model.
      if (failure) throw failure;
      const result = await channel!<ModelLoaded>({ op: "model", files: config().model.files }, ({ loaded, total }) => emit({ type: "progress", loaded, total }));
      await engine;
      emit({ type: "done", result });
      return result;
    } catch (error) {
      loading = undefined;
      emit({ type: "error", error: error as Error });
      throw error;
    }
  })());
}
