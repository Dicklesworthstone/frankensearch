/**
 * The hero: this repository's files, placed by their fsfs embeddings, with a recorded search played
 * over them. Initial lights the files the first pass returned; Refined re-ranks them, each at the
 * time fsfs delivered it (slowed down so the change can be followed).
 *
 * The console's query line is also a search box. A question typed there goes to the page's engine
 * (client/connection.ts, started on the reader's first focus or keystroke there, never before) and lights
 * the files that hold its answers, until Escape, the clear button or a chip goes back to the replays.
 */
import type { ModelEvent } from "../client/connection";
import type { Reply } from "../client/bridge";
import { key, SLOW, source, type Hit, type Recorded, type Source } from "../hits";
import map from "../recorded/map.json";
import searches from "../recorded/searches.json";
import { $, $$, calm, clamp, fmt, nearby, segment, setText, time, visible } from "./lib";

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

/** The map's file for a path in this repository; undefined when the map holds no such file. */
export const fileOf = (path: string) => index.get(path);

/** The files a ranking lit, best rank first, one entry per file, each lit at `at` (a performance.now() time). */
export function lit(hits: Hit[], at = 0) {
  const seen = new Map<number, { rank: number; src: Source; hit: Hit; at: number }>();
  hits.forEach((h, rank) => {
    const i = index.get(h.path);
    if (i !== undefined && !seen.has(i)) seen.set(i, { rank, src: source(h), hit: h, at });
  });
  return seen;
}

/**
 * How the hero asks the reader's question: for as many results as each recorded search holds, merged at the live
 * demo's K (RRF_K in live.ts, which fsfs uses too). Kept here so the first screen loads none of the demo's code.
 */
export const ASK = { limit: 8, k: 60 } as const;

/** A live answer's merged results as a recorded search lists its hits, so they light the map the same way. */
export function asRecorded(r: Reply): Hit[] {
  return r.fused.flatMap((h) => {
    if (!h.path) return [];
    const lex = h.lexicalRank ?? null;
    const sem = h.semanticRank ?? null;
    return [{ path: h.path, line: null, score: h.score, snippet: "", lex, sem, both: lex !== null && sem !== null }];
  });
}

/** What the console shows for a live answer: its results, and how many came from both searches, keyword or meaning. */
export function liveTally(r: Reply) {
  const hits = asRecorded(r);
  const by = (s: Source) => hits.filter((h) => source(h) === s).length;
  return { results: r.fused.length, keyword: by("keyword"), meaning: by("meaning"), both: by("both") };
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
  const label = { initial: $("span", ticks.initial), refined: $("span", ticks.refined) };
  const status = $("[data-status]", root);
  const pause = $<HTMLButtonElement>("[data-pause]", root);
  const again = $<HTMLButtonElement>("[data-again]", root);
  const ask = $<HTMLInputElement>("[data-ask]", root);
  const addMeaning = $<HTMLButtonElement>("[data-add-meaning]", root);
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
  // "live": the reader's own question, answered in this browser.
  let phase: "idle" | "waiting" | "initial" | "refined" | "live" = "idle";
  // When the newest of the lit files was lit; until half a second after it, their rings are still settling.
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
        // Each file settles from when it was lit: in a replay all of a phase's files at once; as a reader types, only
        // the files a new answer adds.
        const fade = clamp((now - hit.at) / 500, 0, 1);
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
  /**
   * Each label, its file, what it says (`says`), its size, the whole-pixel place it was last given, and whether it
   * is hidden.
   */
  let tags: { el: HTMLElement; i: number; says: string; w: number; h: number; x: number; y: number; off: boolean }[] = [];
  let sized = false;
  const measure = new ResizeObserver(() => {
    measure.disconnect();
    for (const t of tags) if (!t.w) [t.w, t.h] = [t.el.offsetWidth, t.el.offsetHeight];
    sized = true;
    place();
  });
  /** `keep`: a label that would say what it says already stays as it is (as a reader types, most of them do). */
  function setLabels(late = 0, keep = false) {
    const top = [...shown.entries()].sort((a, b) => a[1].rank - b[1].rank).slice(0, MAX_LABELS());
    const next = top.map(([i, { rank, src }]) => {
      const was = previous.get(i);
      const move = phase === "refined" ? (was === undefined ? "new" : was > rank ? `↑${was - rank}` : "") : "";
      const html = `<b class="num">${rank + 1}</b><span>${short(map.files[i]!)}</span><i></i>${move ? `<em>${move}</em>` : ""}`;
      const says = `${src} ${html}`;
      const same = keep && tags.find((t) => t.i === i && t.says === says);
      if (same) return same;
      const el = document.createElement("div");
      el.className = `tag ${src}`;
      // Labels drawn late, as a replay catches up, are as far into their entrance as they would have been.
      if (late) el.style.animationDelay = `${-late}ms`;
      el.innerHTML = html;
      return { el, i, says, w: 0, h: 0, x: NaN, y: NaN, off: false };
    });
    for (const t of tags) if (!next.includes(t)) t.el.remove();
    for (const t of next) if (!t.el.parentNode) labels.append(t.el);
    tags = next;
    measure.disconnect();
    const fresh = next.filter((t) => !t.w);
    sized = !fresh.length;
    for (const t of fresh) measure.observe(t.el);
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
  /** Whether the console replays recorded searches or answers the reader's own question (see below). */
  let mode: "replay" | "live" = "replay";
  const scale = (q: Recorded) => q.ms.refined * 1.25;
  /** `late`: how long ago the phase began, when a replay catches up after the hero was out of view. */
  function show(next: typeof phase, q: Recorded, late = 0) {
    phase = next;
    since = performance.now() - late;
    root.dataset.phase = next;
    if (next === "initial") {
      shown = lit(q.initial, since);
      previous = new Map();
    } else if (next === "refined") {
      previous = new Map([...lit(q.initial)].map(([i, v]) => [i, v.rank]));
      shown = lit(q.refined, since);
    } else {
      shown = new Map();
    }
    setLabels(late);
  }
  /** The count of results, and the word after it: "1 result", "8 results". `null`: no answer yet. */
  const count = (n: number | null) => {
    out.results!.textContent = n === null ? "…" : String(n);
    out.noun!.textContent = n === 1 ? "result" : "results";
  };
  /** The recorded search whose tally the console shows: the last to finish (the build drew the first one's). */
  let tallied = queries[0]!;
  function showTally(q: Recorded) {
    tallied = q;
    const t = tally(q);
    count(t.results);
    out.moved!.textContent = [t.promoted && `${t.promoted} promoted`, t.added && `${t.added} new`].filter(Boolean).join(" · ") || "order held";
    for (const s of ["keyword", "meaning", "both"] as const) {
      bars[s]!.style.flexGrow = String(t[s]);
      out[s]!.textContent = String(t[s]);
    }
  }
  function finish(q: Recorded) {
    showTally(q);
    status.textContent = `Refined at ${fmt(q.ms.refined)} ms: ${out.moved!.textContent}`;
  }
  async function play(i: number) {
    if (mode === "live") quit();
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
      if (away || focused) queued = next;
      else next();
    }, HOLD - overdue);
  }
  // On a phone a query takes one line or two, so a new search can change the hero's height and move
  // the page under a reader further down. While the hero is out of view the next search waits, and
  // starts when the hero is back. It also waits while the reader is in the search box, where the next
  // search would change the text under their cursor.
  let away = false;
  let focused = false;
  let queued: (() => void) | null = null;
  const release = () => {
    if (away || focused || !queued) return;
    const next = queued;
    queued = null;
    next();
  };
  visible(root, (on) => {
    away = !on;
    release();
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
    // While the reader's own question is up, the tour waits to go on until they go back to it.
    if (auto && mode === "replay") choose(String((current + 1) % queries.length));
    else clearTimeout(held);
  });
  // Replays this search; with the reader's own question up, clears it and goes back to the replays.
  again.addEventListener("click", () => (mode === "live" ? back() : void play(current)));

  /* ---------- The reader's own question, answered in this browser ---------- */
  // Nothing here starts the engine until the reader is in the search box: focus or a first keystroke there imports
  // the page's engine connection, starts the engine and indexes frankensearch's source. Until then the first screen
  // fetches nothing for it (a phone's first screen measured so in the site's performance passes).
  type Engine = typeof import("../client/connection");
  let connecting: Promise<Engine> | undefined;
  /** Whether the engine is running with the source indexed, and what went wrong if the last question failed. */
  let up = false;
  let trouble = "";
  const wake = () =>
    (connecting ??= import("../client/connection").then((c) => {
      c.onModel(heard);
      return c;
    }));
  /** Starts the engine (once for the page) and indexes the source (once); `up` from then on. */
  const engineUp = async (c: Engine) => {
    await c.start("source");
    await c.collection("source");
    if (!up) {
      up = true;
      say();
    }
  };
  /** The answer on show, and whether the meaning model was loaded when it was asked. */
  let answer: { r: Reply; q: string; meaning: boolean } | null = null;
  let meaning = false;
  /** The model's load as the console last heard it, wherever on the page it was asked for. */
  let loading: { loaded: number; total: number } | null = null;
  let modelTrouble = "";
  let asked = 0;
  let telling = 0;
  const wasmMB = root.dataset.wasm ?? "";
  const MB = (bytes: number) => fmt(bytes / 1e6);

  /** Leaves the replays: the replay under way stops, and the console waits for the reader's answer. */
  function enter() {
    mode = "live";
    root.dataset.mode = "live";
    run++;
    clearTimeout(held);
    queued = null;
    for (const b of $$("button", group)) b.setAttribute("aria-pressed", "false");
    label.initial.textContent = "Your browser";
    $("b", ticks.refined).textContent = "in fsfs";
    // The browser runs the first pass; the refined pass is fsfs's, on the replays.
    ticks.initial.style.left = "40%";
    ticks.refined.style.left = "80%";
    again.setAttribute("aria-label", "Clear your question and go back to the recorded searches");
    answer = null;
    paint(null);
  }
  /** Back to the replays' console: the caller plays one. */
  function quit() {
    mode = "replay";
    delete root.dataset.mode;
    asked++;
    clearTimeout(telling);
    ask.value = "";
    answer = null;
    label.initial.textContent = "Initial";
    again.setAttribute("aria-label", "Replay this search");
    // The console shows the last replay's tally again, as before the reader typed, until the next replay lands its
    // own: a recorded search never sits under the reader's answer, or under a line about the engine or the model.
    showTally(tallied);
  }
  /**
   * Escape, the clear button, or leaving an empty box: the replays come back as they were, the last one playing again
   * and the tour going on from it if it was running.
   */
  function back() {
    if (mode !== "live") return;
    quit();
    choose(String(current));
  }

  /** Lights the files that hold an answer's results, or none. A file the last answer lit the same way stays as it was. */
  function paint(hits: Hit[] | null) {
    const before = shown;
    const now = performance.now();
    // Reduced motion: the files are lit as they end up, with no ring settling.
    shown = hits ? lit(hits, calm() ? now - 1000 : now) : new Map();
    for (const [i, v] of shown) {
      const was = before.get(i);
      if (was && was.src === v.src && phase === "live") v.at = was.at;
    }
    phase = hits ? "live" : "idle";
    root.dataset.phase = phase;
    previous = new Map();
    since = Math.max(-Infinity, ...[...shown.values()].map((v) => v.at));
    if (!shown.size) since = now;
    setLabels(0, true);
    const t = answer ? liveTally(answer.r) : null;
    count(t ? t.results : null);
    for (const s of ["keyword", "meaning", "both"] as const) {
      bars[s]!.style.flexGrow = String(t?.[s] ?? 0);
      out[s]!.textContent = t ? String(t[s]) : "–";
    }
    const ms = answer ? answer.r.ms.lexical + answer.r.ms.embed + answer.r.ms.vector + answer.r.ms.fuse : 0;
    setText(clock, answer ? time(ms) : "");
    $("b", ticks.initial).textContent = answer ? time(ms) : "…";
    fill.style.transform = `scaleX(${answer ? 0.4 : 0})`;
    say();
  }
  /** The line under the count: where the answer came from, or what the console is waiting for. */
  function say() {
    if (mode !== "live") return;
    const q = ask.value.trim();
    const line =
      trouble ||
      (!q
        ? "Type a question"
        : !answer
          ? up
            ? "Searching in your browser"
            : `Starting the engine: ${wasmMB} MB`
          : loading
            ? `Loading meaning: ${MB(loading.loaded)} of ${MB(loading.total)} MB`
            : modelTrouble ||
              (answer.meaning ? "Ranked in your browser" : answer.r.fused.length ? "By keyword, in your browser" : "Nothing matches these words"));
    setText(out.moved!, line);
  }
  /** Tells a screen reader the answer, once the reader pauses: not at every keystroke. */
  function announce(text: string) {
    clearTimeout(telling);
    telling = window.setTimeout(() => (status.textContent = text), 700);
  }

  async function search() {
    const mine = ++asked;
    const q = ask.value.trim();
    // A later keystroke, or a return to the replays, makes this answer moot.
    const wanted = () => mine === asked && mode === "live";
    if (!q) {
      answer = null;
      return paint(null);
    }
    if (answer?.q === q && answer.meaning === meaning) return;
    say();
    if (!up) announce("Starting frankensearch in your browser");
    let r: Reply;
    try {
      const c = await wake();
      await engineUp(c);
      trouble = "";
      if (!wanted()) return;
      const asking = meaning;
      r = await (await c.ready)<Reply>({ op: "search", collection: "source", q, limit: ASK.limit, k: ASK.k });
      if (!wanted()) return;
      answer = { r, q, meaning: asking };
    } catch (error) {
      if (!wanted()) return;
      trouble = up ? "The search did not run" : "The engine did not start";
      answer = null;
      paint(null);
      return announce(`${trouble}: ${(error as Error).message}`);
    }
    paint(asRecorded(r));
    const t = liveTally(r);
    const first = r.fused[0];
    const ms = time(r.ms.lexical + r.ms.embed + r.ms.vector + r.ms.fuse);
    announce(
      t.results
        ? `${t.results} ${t.results === 1 ? "result" : "results"}, ${answer.meaning ? "keyword and meaning" : "by keyword"}, in your browser in ${ms}. First: ${first!.kind} ${first!.name}, in ${short(first!.path ?? "")}.`
        : "Nothing matches these words in your browser.",
    );
  }

  /** The meaning model, loaded once for the whole page: by this console, the live demo or another figure. */
  function heard(e: ModelEvent) {
    if (e.type === "start") {
      loading = { loaded: 0, total: 1 };
      modelTrouble = "";
      addMeaning.disabled = true;
    } else if (e.type === "progress") {
      loading = { loaded: e.loaded, total: e.total };
      addMeaning.style.setProperty("--p", (e.loaded / e.total).toFixed(3));
    } else if (e.type === "error") {
      loading = null;
      modelTrouble = "The model did not load";
      addMeaning.disabled = false;
      addMeaning.style.setProperty("--p", "0");
    } else {
      loading = null;
      meaning = true;
      root.dataset.meaning = "";
      if (mode === "live") void search();
    }
    say();
  }
  addMeaning.addEventListener("click", () => {
    void wake()
      .then((c) => c.loadModel())
      .catch(() => {});
  });

  // In the box is intent enough: the engine starts now, so it is often up before the first keystroke lands.
  const intent = () => {
    focused = true;
    void wake()
      .then(engineUp)
      .catch(() => {});
  };
  ask.addEventListener("focus", intent);
  // The search icon and the clock are part of the box too.
  $(".qline", root).addEventListener("click", (e) => e.target !== ask && ask.focus());
  ask.addEventListener("blur", () => {
    focused = false;
    if (mode === "live" && !ask.value.trim()) back();
    release();
  });
  // Every keystroke asks at once: the engine answers in a millisecond or two, and an answer to anything but the latest
  // question is not drawn (search), so a pause after each keystroke only made every answer wait for it.
  ask.addEventListener("input", () => {
    if (mode !== "live") enter();
    void search();
  });
  ask.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && mode === "live") {
      // The browser would clear the box itself; going back clears it.
      e.preventDefault();
      back();
    } else if (e.key === "Enter") {
      if (mode === "live") void search();
      // On a touch screen the keyboard goes, so the map and the console can be seen.
      if (matchMedia("(pointer: coarse)").matches) ask.blur();
    }
  });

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
  // A reader quick enough to be in the box, or to have typed, before this script ran is answered as if it had been.
  if (document.activeElement === ask) intent();
  if (ask.value.trim()) {
    enter();
    void search();
  } else choose("0");
}
