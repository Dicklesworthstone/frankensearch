/**
 * The hero: this repository's files, placed by their fsfs embeddings, with a recorded search played
 * over them. Initial lights the files the first pass returned; Refined re-ranks them, each at the
 * time fsfs delivered it (slowed down so the change can be followed).
 */
import { key, SLOW, source, type Hit, type Recorded, type Source } from "../hits";
import map from "../recorded/map.json";
import searches from "../recorded/searches.json";
import { $, $$, calm, clamp, fmt, nearby, segment, setText, visible } from "./lib";

const queries = searches.queries as Recorded[];
/** How long a finished search stays up before the next one plays, when nobody has picked one. */
const HOLD = 6500;

type Point = [x: number, y: number, z: number, group: number, windows: number];
const points = map.points as Point[];
const edges = map.edges as [number, number][];
const index = new Map(map.files.map((f, i) => [f, i]));
/** Crate colours: quiet, so the three search colours stand out against them. */
const GROUP = ["#8fb8a4", "#9aa7d6", "#c7b28a", "#86b7c9", "#b59ad0", "#a9c38a", "#d39aa6", "#8fc4b2", "#c9a2c8", "#b8bf86", "#9dbad9", "#d2b48c", "#a4c3a0", "#c79a86", "#a0a8b8", "#e4e8de"];
const SOURCE: Record<Source, string> = { keyword: "#ffb347", meaning: "#5ad7e6", both: "#c4f135" };
const TAU = Math.PI * 2;
// What each frame reads per file and never changes, worked out once: its place in the map, its dot's radius before
// perspective, and its crate's colour. Also the neighbour pairs, flat. (The numbers are the ones the drawing used
// to work out in every frame, so it draws the same.)
const xyz = new Float64Array(points.length * 3);
const dot = new Float64Array(points.length);
const tint = points.map(([x, y, z, group, windows], i) => {
  xyz.set([x, y, z], i * 3);
  dot[i] = 1.3 + Math.sqrt(windows) * 0.38;
  return GROUP[group % GROUP.length]!;
});
const pairs = Int32Array.from(edges.flat());
/** How far the eye is from the map's centre on a wide screen, in map units. Near enough that the near side of the map
 * comes forward and the far side falls back: a dot at the front is drawn about 2.6 times the size of one at the back. */
const EYE = 2.6;
/** Where the map's centre sits on a wide screen, as a fraction of the hero's width and height. The poster's crop
 * (object-position in home.css) and the share cards' art (stills.ts) put it in the same place. */
export const WIDE_CENTRE = { x: 0.62, y: 0.43 };
/** The neighbour lines' colour, and its quieter form while a search is lit. */
const EDGE = "rgba(196, 241, 53, 0.13)";
const EDGE_SEARCHING = "rgba(196, 241, 53, 0.09)";
export const short = (path: string) => path.slice(path.lastIndexOf("/") + 1);
export const crate = (i: number) => map.groups[points[i]![3]]!.name;

/** The files a ranking lit, best rank first, one entry per file. */
function lit(hits: Hit[]) {
  const seen = new Map<number, { rank: number; src: Source; hit: Hit }>();
  hits.forEach((h, rank) => {
    const i = index.get(h.path);
    if (i !== undefined && !seen.has(i)) seen.set(i, { rank, src: source(h), hit: h });
  });
  return seen;
}

/** What the console shows once a search has been refined. */
export function tally(q: Recorded) {
  const before = new Map(q.initial.map((h, i) => [key(h), i]));
  const moved = q.refined.map((h, i) => before.get(key(h)) ?? Infinity).map((was, i) => (was === Infinity ? "new" : was > i ? "up" : ""));
  const by = (s: Source) => q.refined.filter((h) => source(h) === s).length;
  return {
    results: q.refined.length,
    promoted: moved.filter((m) => m === "up").length,
    added: moved.filter((m) => m === "new").length,
    keyword: by("keyword"),
    meaning: by("meaning"),
    both: by("both"),
  };
}

export default function mount(root: HTMLElement) {
  const scene = $(".scene", root);
  const canvas = $<HTMLCanvasElement>("canvas", scene);
  const ctx = canvas.getContext("2d")!;
  const labels = $(".labels", scene);
  const tip = $(".tip", scene);
  const text = $(".q-text", root);
  const clock = $("[data-clock] > span", root);
  const fill = $(".track .fill", root);
  const ticks = { initial: $(".tick.initial", root), refined: $(".tick.refined", root) };
  const status = $("[data-status]", root);
  const pause = $<HTMLButtonElement>("[data-pause]", root);
  const out = Object.fromEntries($$("[data-tally]", root).map((el) => [el.dataset.tally!, el]));
  const bars = Object.fromEntries($$("[data-bar]", root).map((el) => [el.dataset.bar!, el]));
  const still = new URLSearchParams(location.search).get("still");

  /* ---------- Camera ---------- */
  let width = 0;
  let height = 0;
  let ratio = 1;
  let yaw = 0.6;
  let pitch = 0.38;
  let spin = calm() || still ? 0 : 0.045;
  // On a wide screen the map fills the hero, behind the copy, the header and the console. Labels keep out of those
  // places (see place()): in scene pixels, left of `left`, above `top` and below `bottom`.
  const copy = $(".hero-copy", root);
  const panel = $(".console", root);
  const keep = { left: -Infinity, top: -Infinity, bottom: Infinity };
  const resize = () => {
    const box = scene.getBoundingClientRect();
    ratio = Math.min(devicePixelRatio || 1, 2);
    width = box.width;
    height = box.height;
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
    if (width < 1000) {
      [keep.left, keep.top, keep.bottom] = [-Infinity, -Infinity, Infinity];
      return;
    }
    // The headline's own box is as wide as its widest allowed line; its words end sooner.
    let right = 0;
    for (const el of copy.children) {
      const r = el.tagName === "H1" ? measureText(el) : el.getBoundingClientRect();
      right = Math.max(right, r.right);
    }
    // (A copy or console that isn't shown, as in the stills, keeps nothing out.)
    const bar = panel.getBoundingClientRect();
    keep.left = right ? right - box.left + 16 : -Infinity;
    keep.top = parseFloat(getComputedStyle(document.documentElement).getPropertyValue("--top")) + 10 || 74;
    keep.bottom = bar.height ? bar.top - box.top - 10 : Infinity;
  };
  const measureText = (el: Element) => {
    const range = document.createRange();
    range.selectNodeContents(el);
    return range.getBoundingClientRect();
  };
  new ResizeObserver(() => {
    resize();
    draw();
  }).observe(scene);
  resize();

  /* ---------- State of the search being shown ---------- */
  let shown: ReturnType<typeof lit> = new Map();
  let previous = new Map<number, number>();
  let phase: "idle" | "waiting" | "initial" | "refined" = "idle";
  let since = performance.now();

  const projected = new Float32Array(points.length * 4); // x, y, depth, scale
  const order = points.map((_, i) => i);
  /** How much larger the dots and lines are drawn: on a wide screen in step with the map's radius (against 360 px), on a
   * phone a little. */
  let zoom = 1;
  function project() {
    const wide = width >= 1000;
    // Wide: the centre sits right of middle, where the poster's crop puts it (object-position in home.css), and the
    // map spans most of the hero's height, passing behind the copy's edge and the console.
    const cx = wide ? width * WIDE_CENTRE.x : width * 0.5;
    const cy = wide ? height * WIDE_CENTRE.y : height * 0.5;
    // A phone keeps its map's size and depth: the faster a label's file crosses the screen, the more often the label
    // moves to a new whole pixel, and on a phone each move costs a style recalc and rebuilds the page's layers (a
    // map 10% larger moved its labels 25% more often).
    const radius = wide ? Math.min(width * 0.36, height * 0.5) : Math.min(width, height) * 0.4;
    const eye = wide ? EYE : 3.4;
    zoom = wide ? clamp((radius / 360) ** 0.8, 1, 1.45) : 1.05;
    const [sy, cyw, sp, cp] = [Math.sin(yaw), Math.cos(yaw), Math.sin(pitch), Math.cos(pitch)];
    for (let i = 0; i < points.length; i++) {
      const x = xyz[i * 3]!;
      const y = xyz[i * 3 + 1]!;
      const z = xyz[i * 3 + 2]!;
      const x1 = x * cyw + z * sy;
      const z1 = -x * sy + z * cyw;
      const y1 = y * cp - z1 * sp;
      const z2 = y * sp + z1 * cp;
      const s = eye / (eye - z2);
      projected[i * 4] = cx + x1 * radius * s;
      projected[i * 4 + 1] = cy + y1 * radius * s;
      projected[i * 4 + 2] = z2;
      projected[i * 4 + 3] = s;
    }
    // Back to front. From one frame to the next only a few files change places, so an insertion sort over last
    // frame's order does little work. Like the built-in sort it is stable, so it gives the same order.
    for (let i = 1; i < order.length; i++) {
      const f = order[i]!;
      const depth = projected[f * 4 + 2]!;
      let j = i - 1;
      for (; j >= 0 && projected[order[j]! * 4 + 2]! > depth; j--) order[j + 1] = order[j]!;
      order[j + 1] = f;
    }
  }

  // A soft round light per colour, drawn once and stamped.
  const sprites = new Map<string, HTMLCanvasElement>();
  const glow = (colour: string) => {
    let c = sprites.get(colour);
    if (!c) {
      c = document.createElement("canvas");
      c.width = c.height = 64;
      const g = c.getContext("2d")!;
      const grad = g.createRadialGradient(32, 32, 0, 32, 32, 32);
      grad.addColorStop(0, colour);
      grad.addColorStop(0.25, colour + "aa");
      grad.addColorStop(1, colour + "00");
      g.fillStyle = grad;
      g.fillRect(0, 0, 64, 64);
      sprites.set(colour, c);
    }
    return c;
  };

  // What the last drawing was drawn from. A frame that would draw the same picture again (the map held still by the
  // pause button, by reduced motion or by ?still, its rings settled) leaves the canvas as it is.
  const drawn = { yaw: NaN, pitch: NaN, width: 0, height: 0, ratio: 0, shown, searching: false, fade: NaN };
  const same = (now: number) =>
    yaw === drawn.yaw &&
    pitch === drawn.pitch &&
    width === drawn.width &&
    height === drawn.height &&
    ratio === drawn.ratio &&
    shown === drawn.shown &&
    (phase !== "idle") === drawn.searching &&
    clamp((now - since) / 500, 0, 1) === drawn.fade;
  // A canvas whose GPU context was lost comes back blank: the next frame draws it again.
  canvas.addEventListener("contextrestored", () => (drawn.yaw = NaN));

  function draw(now = performance.now()) {
    project();
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, width, height);
    const searching = phase !== "idle";
    const fade = clamp((now - since) / 500, 0, 1);
    drawn.yaw = yaw;
    drawn.pitch = pitch;
    drawn.width = width;
    drawn.height = height;
    drawn.ratio = ratio;
    drawn.shown = shown;
    drawn.searching = searching;
    drawn.fade = fade;

    // Each file's two nearest neighbours in the original 256 dimensions, as one path. (Drawn in three bands of depth,
    // fainter at the back, the lines cost a phone 10 to 14 ms of script a second more, as three strokes or as three
    // paths; the dots carry the depth instead.)
    ctx.lineWidth = 0.8 * zoom;
    ctx.strokeStyle = searching ? EDGE_SEARCHING : EDGE;
    ctx.beginPath();
    for (let e = 0; e < pairs.length; e += 2) {
      const a = pairs[e]!;
      const b = pairs[e + 1]!;
      ctx.moveTo(projected[a * 4]!, projected[a * 4 + 1]!);
      ctx.lineTo(projected[b * 4]!, projected[b * 4 + 1]!);
    }
    ctx.stroke();

    // The colour last set: neighbours in depth are often of one crate, and setting the same colour again still costs a
    // call into the canvas.
    let fill = "";
    for (const i of order) {
      const px = projected[i * 4]!;
      const py = projected[i * 4 + 1]!;
      const s = projected[i * 4 + 3]!;
      const hit = shown.get(i);
      const r = dot[i]! * s * zoom;
      if (hit) {
        const colour = SOURCE[hit.src];
        const size = (26 + (8 - Math.min(hit.rank, 8)) * 3) * s * zoom * (0.6 + 0.4 * fade);
        ctx.globalAlpha = 0.85;
        ctx.drawImage(glow(colour), px - size / 2, py - size / 2, size, size);
        ctx.globalAlpha = 1;
        ctx.fillStyle = fill = "#f4f8f0";
        ctx.beginPath();
        ctx.arc(px, py, r + 1.6, 0, TAU);
        ctx.fill();
        // A ring that settles as the phase lands.
        ctx.strokeStyle = colour;
        ctx.lineWidth = 1.4;
        ctx.globalAlpha = 1 - fade * 0.55;
        ctx.beginPath();
        ctx.arc(px, py, r + 5 + (1 - fade) * 16, 0, TAU);
        ctx.stroke();
        ctx.globalAlpha = 1;
      } else {
        // Depth fog: the far side of the map dims.
        const near = clamp((projected[i * 4 + 2]! + 1.1) / 2.2, 0, 1);
        ctx.globalAlpha = (0.24 + near * 0.76) * (searching ? 0.72 : 1);
        if (tint[i] !== fill) ctx.fillStyle = fill = tint[i]!;
        ctx.beginPath();
        ctx.arc(px, py, r, 0, TAU);
        ctx.fill();
      }
    }
    ctx.globalAlpha = 1;
    place();
  }

  /* ---------- Labels that follow their files ---------- */
  const MAX_LABELS = () => (width < 640 ? 3 : 5);
  // Sizes are read once per set of labels, so following the files never forces a layout. They are read when the
  // browser has laid the new labels out anyway: a ResizeObserver reports them after the frame's layout and before
  // it is painted, and they are placed then, in the frame they appear in. (Read straight after the labels were
  // added, the sizes made the browser lay out the page early, in the middle of the replay's frame.)
  /** Each label, its file, its size, the whole-pixel place it was last given, and whether it is hidden. */
  let tags: { el: HTMLElement; i: number; w: number; h: number; x: number; y: number; off: boolean }[] = [];
  let sized = false;
  const measure = new ResizeObserver(() => {
    measure.disconnect();
    for (const t of tags) [t.w, t.h] = [t.el.offsetWidth, t.el.offsetHeight];
    sized = true;
    place();
  });
  function setLabels(late = 0) {
    const top = [...shown.entries()].sort((a, b) => a[1].rank - b[1].rank).slice(0, MAX_LABELS());
    const els = top.map(([i, { rank, src }]) => {
      const el = document.createElement("div");
      el.className = `tag ${src}`;
      // Labels drawn late, as a replay catches up, are as far into their entrance as they would have been.
      if (late) el.style.animationDelay = `${-late}ms`;
      const was = previous.get(i);
      const move = phase === "refined" ? (was === undefined ? "new" : was > rank ? `↑${was - rank}` : "") : "";
      el.innerHTML = `<b class="num">${rank + 1}</b><span>${short(map.files[i]!)}</span><i></i>${move ? `<em>${move}</em>` : ""}`;
      return el;
    });
    labels.replaceChildren(...els);
    tags = els.map((el, n) => ({ el, i: top[n]![0], w: 0, h: 0, x: NaN, y: NaN, off: false }));
    measure.disconnect();
    sized = !els.length;
    for (const el of els) measure.observe(el);
  }
  function place() {
    if (!sized) return;
    const boxes: [number, number, number, number][] = [];
    for (const tag of tags) {
      const { el, i, w, h } = tag;
      let x = projected[i * 4]! + 14;
      let y = projected[i * 4 + 1]! - h / 2;
      if (x + w > width - 8) x = projected[i * 4]! - 14 - w;
      x = clamp(x, 8, Math.max(8, width - w - 8));
      // Step down, then up, until the label clears the ones already placed.
      for (let n = 0; n < 8 && boxes.some(([bx, by, bw, bh]) => x < bx + bw && bx < x + w && y < by + bh + 4 && by < y + h + 4); n++)
        y += (n % 2 ? -1 : 1) * (n + 1) * (h + 4);
      // A file that has turned behind the copy, or a label that would sit under the header or the console, waits
      // hidden until it comes back out. The class changes only when that does.
      const off = projected[i * 4]! < keep.left || x < keep.left - 6 || y < keep.top || y + h > keep.bottom;
      if (off !== tag.off) el.classList.toggle("off", (tag.off = off));
      if (off) continue;
      boxes.push([x, y, w, h]);
      // A label sits on whole pixels, so in most frames it hasn't moved: then nothing is written (a write would
      // still be parsed, though the browser would see the same value and do nothing more).
      const [rx, ry] = [Math.round(x), Math.round(y)];
      if (rx === tag.x && ry === tag.y) continue;
      [tag.x, tag.y] = [rx, ry];
      el.style.transform = `translate(${rx}px, ${ry}px)`;
    }
  }

  /* ---------- The replay ---------- */
  let current = 0;
  let run = 0;
  let auto = !calm() && !still;
  let held = 0;
  const scale = (q: Recorded) => q.ms.refined * 1.25;
  /** `late`: how long ago the phase began, when a replay catches up after the hero was out of view. */
  function show(next: typeof phase, q: Recorded, late = 0) {
    phase = next;
    since = performance.now() - late;
    root.dataset.phase = next;
    if (next === "initial") {
      shown = lit(q.initial);
      previous = new Map();
    } else if (next === "refined") {
      previous = new Map([...lit(q.initial)].map(([i, v]) => [i, v.rank]));
      shown = lit(q.refined);
    } else {
      shown = new Map();
    }
    setLabels(late);
  }
  function finish(q: Recorded) {
    const t = tally(q);
    out.results!.textContent = String(t.results);
    out.moved!.textContent = [t.promoted && `${t.promoted} promoted`, t.added && `${t.added} new`].filter(Boolean).join(" · ") || "order held";
    for (const s of ["keyword", "meaning", "both"] as const) {
      bars[s]!.style.flexGrow = String(t[s]);
      out[s]!.textContent = String(t[s]);
    }
    status.textContent = `Refined at ${fmt(q.ms.refined)} ms: ${out.moved!.textContent}`;
  }
  async function play(i: number) {
    const mine = ++run;
    current = i;
    const q = queries[i]!;
    text.textContent = q.q;
    const end = scale(q);
    ticks.initial.style.left = `${(q.ms.initial / end) * 100}%`;
    ticks.refined.style.left = `${(q.ms.refined / end) * 100}%`;
    $("b", ticks.initial).textContent = `${fmt(q.ms.initial)} ms`;
    $("b", ticks.refined).textContent = `${fmt(q.ms.refined)} ms`;
    show("waiting", q);
    status.textContent = `Searching for “${q.q}”`;
    const quick = calm();
    const start = performance.now();
    let stage = 0;
    // Resolves with how long ago the replay ended: more than zero only when it ended out of view.
    const overdue = await new Promise<number>((done) => {
      // Far from the view the replay stops drawing (see `range` below). Its first frame back (`caught`)
      // lands every phase that came due meanwhile, each dated to when it would have been drawn.
      const frame = (now: number, caught = false) => {
        if (mine !== run) return done(0);
        if (!range.near) return range.wait(() => frame(performance.now(), true));
        const ms = quick ? end : Math.min(end, (now - start) / SLOW);
        const late = (at: number) => (caught ? Math.max(0, now - start - (quick ? 0 : at * SLOW)) : 0);
        fill.style.transform = `scaleX(${ms / end})`;
        setText(clock, `${fmt(Math.min(ms, q.ms.refined), 1)} ms`);
        if (stage === 0 && ms >= q.ms.initial) {
          stage = 1;
          show("initial", q, late(q.ms.initial));
          status.textContent = `Initial: ${q.initial.length} results at ${fmt(q.ms.initial)} ms`;
        }
        if (stage === 1 && ms >= q.ms.refined) {
          stage = 2;
          show("refined", q, late(q.ms.refined));
          finish(q);
        }
        if (ms >= end) return done(late(end));
        requestAnimationFrame(frame);
      };
      requestAnimationFrame(frame);
    });
    if (mine !== run || !auto) return;
    clearTimeout(held);
    held = window.setTimeout(() => {
      const next = () => {
        if (mine === run && auto) choose(String((current + 1) % queries.length));
      };
      if (away) queued = next;
      else next();
    }, HOLD - overdue);
  }
  // On a phone a query takes one line or two, so a new search can change the hero's height and move
  // the page under a reader further down. While the hero is out of view the next search waits, and
  // starts when the hero is back.
  let away = false;
  let queued: (() => void) | null = null;
  visible(root, (on) => {
    away = !on;
    if (!on || !queued) return;
    const next = queued;
    queued = null;
    next();
  });
  // A replay running when the reader leaves stops a screen away from the view, and catches up when the hero
  // comes back that close: before it can be seen, so the reader finds it where it would have been.
  const range = nearby(root);
  const choose = segment(root, "query", (v) => void play(Number(v)));
  // Picking a search by hand ends the tour through the others; the map keeps turning.
  const stopTour = () => {
    auto = false;
    clearTimeout(held);
  };
  const group = $("[data-seg='query']", root);
  group.addEventListener("pointerdown", stopTour);
  group.addEventListener("keydown", stopTour);
  // The pause button stops all motion: the turning map and the tour.
  const setPaused = (paused: boolean) => {
    pause.setAttribute("aria-pressed", String(paused));
    pause.setAttribute("aria-label", paused ? "Play the map" : "Pause the map");
    spin = paused || calm() ? 0 : 0.045;
  };
  setPaused(calm());
  pause.addEventListener("click", () => {
    const paused = pause.getAttribute("aria-pressed") !== "true";
    setPaused(paused);
    auto = !paused && !calm();
    if (auto) choose(String((current + 1) % queries.length));
    else clearTimeout(held);
  });
  $("[data-again]", root).addEventListener("click", () => void play(current));

  /* ---------- Pointer: a tooltip, and a drag turns the map ---------- */
  let drag: { x: number; y: number; yaw: number; pitch: number } | null = null;
  const nearest = (x: number, y: number) => {
    let best = -1;
    let bestD = 14 * 14;
    for (let i = 0; i < points.length; i++) {
      const d = (projected[i * 4]! - x) ** 2 + (projected[i * 4 + 1]! - y) ** 2;
      if (d < bestD) [best, bestD] = [i, d];
    }
    return best;
  };
  canvas.addEventListener("pointerdown", (e) => {
    drag = { x: e.clientX, y: e.clientY, yaw, pitch };
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener("pointerup", () => (drag = null));
  canvas.addEventListener("pointercancel", () => (drag = null));
  // The tip sits by its file, kept inside the scene, so placing it needs its size. That is the size the browser last
  // laid it out at, which a ResizeObserver reports after layout and before paint: when new text changes the size, the
  // tip is placed again before that frame is drawn. (Read straight after the text was set, the size made the browser
  // lay out the page early, in every pointer move.)
  let tipW = 0;
  let tipH = 0;
  let tipAt = [0, 0];
  const placeTip = () => {
    const x = clamp(tipAt[0]! + 16, 8, width - tipW - 8);
    const y = clamp(tipAt[1]! - tipH - 12, 8, height - tipH - 8);
    tip.style.transform = `translate(${x}px, ${y}px)`;
  };
  new ResizeObserver(() => {
    if (tip.hidden) return;
    [tipW, tipH] = [tip.offsetWidth, tip.offsetHeight];
    placeTip();
  }).observe(tip);
  canvas.addEventListener("pointermove", (e) => {
    const box = canvas.getBoundingClientRect();
    if (drag) {
      yaw = drag.yaw + (e.clientX - drag.x) * 0.006;
      pitch = clamp(drag.pitch + (e.clientY - drag.y) * 0.004, -0.2, 1.1);
      if (!looping) draw();
      tip.hidden = true;
      return;
    }
    const i = nearest(e.clientX - box.left, e.clientY - box.top);
    tip.hidden = i < 0;
    if (i < 0) return;
    const path = map.files[i]!;
    tip.innerHTML = `<b>${short(path)}</b><span>${path.slice(0, path.length - short(path).length)}</span><small>${crate(i)} · ${points[i]![4]} window${points[i]![4] === 1 ? "" : "s"}</small>`;
    tipAt = [projected[i * 4]!, projected[i * 4 + 1]!];
    placeTip();
  });
  canvas.addEventListener("pointerleave", () => (tip.hidden = true));

  /* ---------- The loop runs only while the hero is on screen ---------- */
  let looping = false;
  let last = performance.now();
  const loop = (now: number) => {
    if (!looping) return;
    yaw += spin * Math.min(0.05, (now - last) / 1000);
    last = now;
    if (!same(now)) draw(now);
    requestAnimationFrame(loop);
  };
  const start = () => {
    if (looping) return;
    looping = true;
    last = performance.now();
    requestAnimationFrame(loop);
  };
  visible(scene, (on) => (on && !document.hidden ? start() : (looping = false)));
  document.addEventListener("visibilitychange", () => (document.hidden ? (looping = false) : start()));

  // Stills for the share cards and the first frame: ?still=<query>:<phase> holds one picture.
  if (still) {
    const [q, p] = still.split(":");
    const qi = Number(q) || 0;
    if (p === "initial" || p === "refined") {
      play(qi);
      run++;
      show("initial", queries[qi]!);
      if (p === "refined") show("refined", queries[qi]!);
      finish(queries[qi]!);
    }
    draw(since + 1000);
    root.dataset.live = "";
    return;
  }
  root.dataset.live = "";
  choose("0");
}
