/**
 * fsfs's fast-window plan (`plan_for_chars` in runtime/semantic_windows.rs) and the quality
 * weight it implies (`quality_weight_share`), drawn over a bar that stands for the file.
 */
import { $, $$, fmt, segment, slider } from "./lib";

export const WINDOW = 2000;
export const OVERLAP = 200;
const STRIDE = WINDOW - OVERLAP;
export const QUALITY_CHARS = 2000;
export const QUALITY_WEIGHT = 0.7;

export type Range = { start: number; end: number };
export function plan(chars: number, cap: number): Range[] {
  const lastStart = Math.max(0, chars - WINDOW);
  const natural = Math.ceil(lastStart / STRIDE) + 1;
  const count = Math.min(natural, cap);
  const out: Range[] = [];
  for (let i = 0; i < count; i++) {
    // Integer division, as in the Rust: spread `count` windows over the natural positions.
    const n = count <= 1 ? 0 : Math.floor((i * (natural - 1)) / (count - 1));
    const start = Math.min(n * STRIDE, lastStart);
    out.push({ start, end: Math.min(start + WINDOW, chars) });
  }
  return out;
}
/** Characters inside at least one window. Overlap counts once. */
export function covered(windows: Range[]) {
  let total = 0;
  let reach = 0;
  for (const w of windows) {
    total += Math.max(0, w.end - Math.max(w.start, reach));
    reach = Math.max(reach, w.end);
  }
  return total;
}
export const share = (cover: number) => (cover > QUALITY_CHARS ? QUALITY_CHARS / cover : 1);

const LENGTH = { min: 500, max: 2_000_000 };
const lengthAt = (p: number) => Math.round(LENGTH.min * (LENGTH.max / LENGTH.min) ** (p / 100));
const posOf = (chars: number) => (Math.log(chars / LENGTH.min) / Math.log(LENGTH.max / LENGTH.min)) * 100;

export default function mount(root: HTMLElement) {
  const lanes = $("[data-lanes]", root);
  const prefix = $("[data-prefix]", root);
  const end = $("[data-end]", root);
  const said = $("[data-said]", root);
  const reads = Object.fromEntries($$("[data-read]", root).map((r) => [r.dataset.read!, $("b", r)]));
  let chars = 90873;
  let cap = 128;
  let timer = 0;
  const draw = () => {
    const ws = plan(chars, cap);
    const cover = covered(ws);
    const gap = chars - cover;
    const weight = QUALITY_WEIGHT * share(cover);
    end.textContent = fmt(chars);
    // Past a few hundred marks, individual windows blur together; the bar still shows where they fall.
    lanes.replaceChildren(
      ...ws.map((w, i) => {
        const el = document.createElement("i");
        el.style.left = `${(w.start / chars) * 100}%`;
        el.style.width = `max(2px, ${((w.end - w.start) / chars) * 100}%)`;
        el.className = i % 2 ? "b" : "a";
        return el;
      }),
    );
    lanes.classList.toggle("gappy", gap > 0);
    prefix.style.width = `max(3px, ${(Math.min(QUALITY_CHARS, chars) / chars) * 100}%)`;
    reads.count!.textContent = fmt(ws.length);
    reads.cover!.textContent = `${fmt((cover / chars) * 100, cover === chars ? 0 : 1)}%`;
    reads.gap!.textContent = gap ? `${fmt(gap)} chars` : "0";
    reads.weight!.textContent = weight.toFixed(weight < 0.01 ? 4 : 3);
    root.dataset.gap = gap > 0 ? "yes" : "no";
    clearTimeout(timer);
    timer = window.setTimeout(() => {
      said.textContent = `${fmt(ws.length)} windows cover ${fmt((cover / chars) * 100, 1)}% of ${fmt(chars)} characters. Quality weight ${weight.toFixed(3)}.`;
    }, 400);
  };
  // A preset sets an exact length; the slider's own positions are rounded.
  const near = (p: number) => Math.abs(posOf(chars) - p) < 0.06;
  const length = slider(root, "length", (p) => `${fmt(near(p) ? chars : lengthAt(p))} characters`, (p) => {
    if (!near(p)) chars = lengthAt(p);
    draw();
  });
  slider(root, "cap", (v) => `${v} ${v === 1 ? "window (prefix only)" : "windows"}`, (v) => {
    cap = v;
    draw();
  });
  segment(root, "preset", (v) => {
    chars = Number(v);
    length.input.value = posOf(chars).toFixed(1);
    length.update();
  });
  length.input.addEventListener("input", () => {
    for (const b of $$("[data-seg='preset'] button", root)) b.setAttribute("aria-pressed", "false");
  });
  draw();
}
