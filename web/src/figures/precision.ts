/**
 * The vector-precision figure: one question about the Rust standard library, ranked from the model's own f32 vectors,
 * from the f16 vectors frankensearch stores, and from int8 and 4-bit first scans that f16 then re-scores. Each row shows
 * the bytes that precision takes and whether its top 10 is f32's. The rankings are frankensearch-index's own
 * (web/wasm/src/figures.rs): the build ranked the example questions; once the meaning model is loaded on the page,
 * the reader's engine ranks any question.
 */
import { FORMATS, type Format, type Precision } from "../client/bridge";
import { collection, loadModel, model, onModel, ready, type Ask } from "../client/connection";
import { escape } from "../parts";
import { $, fmt, time } from "./lib";

/** The collection the figure asks. */
export const PRECISION_COLLECTION = "std";
/** The example questions; the build ranks each one, so they answer before the model is loaded. The first is shown first. */
export const PRECISION_CHIPS = ["read a whole file into a string", "remove an element quickly without keeping the order", "sort by a key", "HashMap::entry"];
/** How each precision is named, and what it does. */
export const FORMAT: Record<Format, { name: string; size: string; role: string }> = {
  f32: { name: "f32", size: "4 bytes", role: "as the model writes them" },
  f16: { name: "f16", size: "2 bytes", role: "what frankensearch stores" },
  int8: { name: "int8", size: "1 byte", role: "a first scan, then f16" },
  fourBit: { name: "4-bit", size: "½ byte", role: "a first scan, then f16" },
};

/** A precision's top 10 against f32's: how many of the ten it shares, and whether it puts the same one first. */
export function against(p: Precision, f: Format) {
  const ref = p.top.f32;
  return { ten: p.top[f].filter((id) => ref.includes(id)).length, first: p.top[f][0] === ref[0], same: p.top[f].join() === ref.join() };
}
const MB = (bytes: number) => `${fmt(bytes / 1e6, 1)} MB`;

/** The four rows for one answer. */
export function rows(p: Precision) {
  const ref = p.top.f32;
  return FORMATS.map((f) => {
    const { name, size, role } = FORMAT[f];
    const a = against(p, f);
    const dots = p.top[f]
      .map((id, i) => {
        const at = ref.indexOf(id);
        const cls = f === "f32" ? "ref" : at === i ? "same" : at >= 0 ? "moved" : "new";
        return `<i class="${cls}" title="${i + 1}. ${escape(p.names[id] ?? "")}"></i>`;
      })
      .join("");
    const verdict =
      f === "f32"
        ? `<span class="pv ref">the reference</span>`
        : `<span class="pv${a.ten === ref.length ? " ok" : ""}">${a.ten === ref.length ? `same ${ref.length}` : `${a.ten} of ${ref.length}`}</span><span class="pv${a.first ? " ok" : ""}">${a.first ? "same first" : "new first"}</span>`;
    const said =
      f === "f32"
        ? `the reference ranking`
        : `${a.ten} of f32’s top ${ref.length}${a.same ? ", in the same order" : ""}; ${a.first ? "the same" : "a different"} first result`;
    return `<li class="prow ${f}"><span class="pname"><b>${name}</b><small>${size} a number · ${role}</small></span><span class="pbar" aria-hidden="true"><i style="--s:${(p.bytes[f] / p.bytes.f32).toFixed(4)}"></i></span><b class="pbytes num">${MB(p.bytes[f])}</b><span class="pdots" aria-hidden="true">${dots}</span><span class="pverdict" aria-hidden="true">${verdict}</span><span class="sr">${name}, ${MB(p.bytes[f])}: ${said}.</span></li>`;
  }).join("");
}

/** The status line, in each of its states. The build draws the first. */
export const STATE = {
  built: "Ranked by the same engine when this page was built. Load the model to rank your own question.",
  ask: "Load the model to rank your own question.",
  index: "Indexing the Rust standard library in your browser…",
  fetch: (loaded: number, total: number) => `Fetching the model: ${fmt(loaded / 1e6, 1)} of ${fmt(total / 1e6, 1)} MB`,
  live: (p: Precision) => `Ranked four ways in your browser in ${time(FORMATS.reduce((s, f) => s + p.ms[f], p.ms.embed))}.`,
  failed: (e: Error) => `The ranking did not run: ${e.message}`,
};

export default function mount(root: HTMLElement) {
  const built = JSON.parse($("[data-answers]", root).textContent!) as Precision[];
  const input = $<HTMLInputElement>("input[data-q]", root);
  const list = $("[data-rows]", root);
  // The status line is a live region. While the model downloads, and until this figure's first ranking with it is
  // up, it is busy: a screen reader hears where that ended, not every tenth of a megabyte on the way.
  const region = $("[data-state]", root);
  const busy = (on: boolean) => (on ? region.setAttribute("aria-busy", "true") : region.removeAttribute("aria-busy"));
  const state = $(".now", region);
  const load = $<HTMLButtonElement>("[data-load]", root);
  const name = $("[data-asked]", root);
  let ask: Ask | null = null;
  let asked = 0;
  /** The model is loaded and the standard library is being indexed for it: the latest question is ranked after. */
  let indexing = false;
  const draw = (p: Precision) => {
    list.innerHTML = rows(p);
    name.textContent = p.q;
  };
  const run = async () => {
    const q = input.value.trim();
    const mine = ++asked;
    if (!ask) {
      const b = built.find((x) => x.q === q);
      if (b) draw(b);
      state.textContent = indexing ? STATE.index : b ? STATE.built : STATE.ask;
      return;
    }
    if (!q) return;
    try {
      const p = await ask<Precision>({ op: "precision", collection: PRECISION_COLLECTION, q });
      if (mine !== asked) return;
      draw(p);
      state.textContent = STATE.live(p);
    } catch (error) {
      if (mine === asked) state.textContent = STATE.failed(error as Error);
    }
  };
  // Every keystroke asks at once: an answer to anything but the latest question is not drawn.
  input.addEventListener("input", () => void run());
  $("[data-examples]", root).addEventListener("click", (e) => {
    const b = (e.target as HTMLElement).closest<HTMLButtonElement>("button[data-q]");
    if (!b) return;
    input.value = b.dataset.q!;
    void run();
  });
  // The model is the page's: loaded here or in the live demo, it serves both.
  load.addEventListener("click", () => void loadModel().catch(() => {}));
  onModel((e) => {
    if (e.type === "start") {
      load.disabled = true;
      busy(true);
    } else if (e.type === "progress") state.textContent = STATE.fetch(e.loaded, e.total);
    else if (e.type === "error") {
      load.disabled = false;
      state.textContent = STATE.failed(e.error);
      busy(false);
    }
  });
  void model.then(async () => {
    load.hidden = true;
    indexing = true;
    busy(true);
    state.textContent = STATE.index;
    try {
      const a = await ready;
      await collection(PRECISION_COLLECTION);
      ask = a;
    } catch (error) {
      indexing = false;
      state.textContent = STATE.failed(error as Error);
      return busy(false);
    }
    indexing = false;
    await run();
    busy(false);
  });
}
