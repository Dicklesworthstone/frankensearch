/**
 * fsfs's fast-window plan (`plan_for_chars` in runtime/semantic_windows.rs), drawn over a bar
 * that stands for the file.
 */
import { $, $$, fmt, segment, slider } from "./lib";

export const WINDOW = 2000;
export const OVERLAP = 200;
const STRIDE = WINDOW - OVERLAP;
/** The quality model's input and full blend weight. The tests use them to check the plan against fsfs's recorded weight. */
export const QUALITY_CHARS = 2000;
export const QUALITY_WEIGHT = 0.7;
/** crates/frankensearch-core/src/traits.rs as fsfs indexed it for the recorded explanation. */
export const EXAMPLE = 90_872;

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
/**
 * The longest file a cap embeds end to end. The first `cap - 1` windows sit at their natural places and the last is
 * pinned to the file's end, so it can start up to one overlap past the natural place after them.
 */
export const wholeUpTo = (cap: number) => (cap <= 1 ? WINDOW : (cap - 1) * STRIDE + WINDOW + OVERLAP);

/** The file-length slider is logarithmic: 0..100 maps to 500..2,000,000 characters. */
export const LENGTH = { min: 500, max: 2_000_000 };
export const lengthAt = (p: number) => Math.round(LENGTH.min * (LENGTH.max / LENGTH.min) ** (p / 100));
export const posOf = (chars: number) => (Math.log(chars / LENGTH.min) / Math.log(LENGTH.max / LENGTH.min)) * 100;

/** Everything the figure prints for one length and cap. The build draws the first state with it. */
export function readings(chars: number, cap: number) {
  const windows = plan(chars, cap);
  const cover = covered(windows);
  const gap = chars - cover;
  // Rounded down, so a file with a gap never reads as 100%.
  const percent = cover === chars ? "100" : fmt(Math.floor((cover / chars) * 1000) / 10, 1);
  return {
    windows,
    gap,
    count: fmt(windows.length),
    cover: `${percent}%`,
    // A file shorter than one window is one window of its own length.
    size: fmt(Math.max(...windows.map((w) => w.end - w.start))),
    whole: fmt(wholeUpTo(cap)),
    said: `${fmt(windows.length)} windows cover ${percent}% of ${fmt(chars)} characters. At this cap, files up to ${fmt(wholeUpTo(cap))} characters are embedded end to end.`,
  };
}
/** Where a window sits on the bar. Past a few hundred, windows blur together; the bar still shows where they fall. */
export const laneStyle = (w: Range, chars: number) =>
  `left:${(w.start / chars) * 100}%;width:max(2px, ${((w.end - w.start) / chars) * 100}%)`;

export default function mount(root: HTMLElement) {
  const lanes = $("[data-lanes]", root);
  const end = $("[data-end]", root);
  const said = $("[data-said]", root);
  const reads = Object.fromEntries($$("[data-read]", root).map((r) => [r.dataset.read!, $("b", r)]));
  let chars = EXAMPLE;
  let cap = 128;
  let timer = 0;
  const draw = () => {
    const r = readings(chars, cap);
    end.textContent = fmt(chars);
    lanes.replaceChildren(
      ...r.windows.map((w, i) => {
        const el = document.createElement("i");
        el.className = i % 2 ? "b" : "a";
        el.setAttribute("style", laneStyle(w, chars));
        return el;
      }),
    );
    lanes.classList.toggle("gappy", r.gap > 0);
    reads.count!.textContent = r.count;
    reads.cover!.textContent = r.cover;
    reads.size!.textContent = r.size;
    reads.whole!.textContent = r.whole;
    clearTimeout(timer);
    timer = window.setTimeout(() => (said.textContent = r.said), 400);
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
