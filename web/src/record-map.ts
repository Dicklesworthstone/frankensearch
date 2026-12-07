/**
 * Records the meaning map: every file in an fsfs index, placed in 3-D by its embedding.
 *
 *   bun src/record-map.ts <fsfs-index-dir>                # writes src/recorded/map.json
 *   bun src/record-map.ts --append <fsfs-index-dir>...    # adds the files map.json lacks, moving none
 *
 * Each file's vector is the mean of its fast-model window vectors (potion, 256 dimensions) read
 * from the generation's index.fsvi. t-SNE lays the files out so that files with similar vectors
 * sit together; nothing about a file's name or folder goes into its position. The two nearest
 * neighbours of each file, measured in the original 256 dimensions, become the faint lines.
 *
 * A full recording starts t-SNE over and moves every file, and with them the hero's picture and the
 * share cards (src/stills.ts). --append keeps every file where it is and adds each file the map
 * lacks at the mean place of its three nearest neighbours, weighted by how alike they are, with
 * lines to the nearest two. Give it stores that hold the new files and the map's own (the index the
 * map was recorded from and one of just the new files will do). Crate colours keep their order.
 */
import { readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";

const args = process.argv.slice(2);
const append = args[0] === "--append";
const stores = append ? args.slice(1) : args.slice(0, 1);
if (!stores.length) throw new Error("Usage: bun src/record-map.ts [--append] <fsfs-index-dir>...");
const out = resolve(import.meta.dir, "recorded/map.json");

/* ---------- FSVI (layout in crates/frankensearch-index/src/lib.rs) ---------- */
/** Every file's window vectors, summed, from the current generation of an fsfs store. */
function read(store: string) {
  const current = readFileSync(join(store, "FSFS-CURRENT"), "utf8").trim();
  const generation = readdirSync(join(store, "generations")).find((g) => current.includes(g)) ?? current;
  const vectors = join(store, "generations", generation, "vector", "index.fsvi");
  const bytes = new Uint8Array(readFileSync(vectors));
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const utf8 = new TextDecoder();
  if (utf8.decode(bytes.subarray(0, 4)) !== "FSVI") throw new Error(`${vectors} is not an FSVI file`);
  let at = 6;
  const idLen = view.getUint16(at, true);
  const embedder = utf8.decode(bytes.subarray(at + 2, at + 2 + idLen));
  at += 2 + idLen;
  at += 2 + view.getUint16(at, true);
  const dim = view.getUint32(at, true);
  const quantization = view.getUint8(at + 4);
  const count = Number(view.getBigUint64(at + 8, true));
  const slab = Number(view.getBigUint64(at + 16, true));
  const table = at + 28;
  const strings = table + count * 16;
  const elem = quantization === 1 ? 2 : 4;

  // Window rows are "<file>\0fsfs-window-v1:<n>"; row 0 is the file itself.
  const sums = new Map<string, { sum: Float64Array; windows: number }>();
  for (let i = 0; i < count; i++) {
    const r = table + i * 16;
    const off = view.getUint32(r + 8, true);
    const len = view.getUint16(r + 12, true);
    const file = utf8.decode(bytes.subarray(strings + off, strings + off + len)).split("\0")[0]!;
    const entry = sums.get(file) ?? { sum: new Float64Array(dim), windows: 0 };
    const base = slab + i * dim * elem;
    for (let d = 0; d < dim; d++)
      entry.sum[d]! += elem === 2 ? view.getFloat16(base + d * 2, true) : view.getFloat32(base + d * 4, true);
    entry.windows++;
    sums.set(file, entry);
  }
  return { embedder, dim, count, sums };
}
const unitOf = (s: Float64Array) => {
  const norm = Math.hypot(...s) || 1;
  return Float64Array.from(s, (x) => x / norm);
};
const cos = (a: Float64Array, b: Float64Array) => {
  let t = 0;
  for (let d = 0; d < a.length; d++) t += a[d]! * b[d]!;
  return t;
};
const round = (x: number) => Math.round(x * 1000) / 1000;
/** The crate (or top folder) a file lives in. Used only for colour, never for position. */
const groupOf = (path: string) => {
  const parts = path.split("/");
  if (parts[0] === "crates" && parts[1]) return parts[1].replace(/^frankensearch-/, "");
  if (parts.length === 1) return "root";
  return parts[0]!;
};

/* ---------- --append: add the files the map lacks, moving none ---------- */
if (append) {
  const map = JSON.parse(readFileSync(out, "utf8")) as {
    embedder: string;
    dimension: number;
    windows: number;
    groups: { name: string; files: number }[];
    files: string[];
    points: number[][];
    edges: [number, number][];
  };
  // The first store to hold a file gives its vector.
  const sums = new Map<string, { sum: Float64Array; windows: number }>();
  for (const store of stores) {
    const s = read(store);
    if (s.embedder !== map.embedder || s.dim !== map.dimension)
      throw new Error(`${store} holds ${s.embedder} (${s.dim} dimensions); the map was recorded from ${map.embedder} (${map.dimension})`);
    for (const [f, e] of s.sums) if (!sums.has(f)) sums.set(f, e);
  }
  const placed = map.files.flatMap((f, i) => (sums.has(f) ? [{ i, unit: unitOf(sums.get(f)!.sum) }] : []));
  // Neighbours found among a few of the map's files would put a new file in the wrong place.
  if (placed.length < map.files.length * 0.9)
    throw new Error(`the stores hold ${placed.length} of the map's ${map.files.length} files; add the store the map was recorded from`);
  const on = new Set(map.files);
  const fresh = [...sums.keys()].filter((f) => !on.has(f)).sort();
  for (const f of fresh) {
    const unit = unitOf(sums.get(f)!.sum);
    const near = placed
      .map(({ i, unit: u }) => ({ i, c: cos(unit, u) }))
      .sort((a, b) => b.c - a.c)
      .slice(0, 3);
    const weight = near.reduce((s, { c }) => s + Math.max(c, 0), 0) || 1;
    const place = [0, 1, 2].map((k) => round(near.reduce((s, { i, c }) => s + map.points[i]![k]! * Math.max(c, 0), 0) / weight));
    let group = map.groups.findIndex((g) => g.name === groupOf(f));
    if (group < 0) group = map.groups.push({ name: groupOf(f), files: 0 }) - 1;
    map.groups[group]!.files++;
    const i = map.files.push(f) - 1;
    const windows = sums.get(f)!.windows;
    map.points.push([...place, group, windows]);
    map.windows += windows;
    for (const { i: j } of near.slice(0, 2)) map.edges.push([j, i]);
    placed.push({ i, unit });
    console.log(`${f}: beside ${near.map(({ i: j, c }) => `${map.files[j]} (${c.toFixed(3)})`).join(", ")}`);
  }
  writeFileSync(out, JSON.stringify(map));
  console.log(`Wrote ${out}: ${fresh.length} file(s) added, ${map.files.length} files, ${map.windows} windows.`);
  process.exit(0);
}

const { embedder, dim, count, sums } = read(stores[0]!);
const files = [...sums.keys()].sort();
const unit = files.map((f) => unitOf(sums.get(f)!.sum));
const n = files.length;
const sim = Array.from({ length: n }, (_, i) => Float64Array.from({ length: n }, (_, j) => cos(unit[i]!, unit[j]!)));

/* ---------- t-SNE in three dimensions, seeded so the map is the same every run ---------- */
let seed = 0x5eed;
const random = () => {
  seed = (seed + 0x6d2b79f5) | 0;
  let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
};
const PERPLEXITY = 24;
const P = Array.from({ length: n }, () => new Float64Array(n));
for (let i = 0; i < n; i++) {
  // Squared distance between unit vectors is 2 - 2·cos.
  const dist = Float64Array.from(sim[i]!, (c) => 2 - 2 * c);
  let lo = 0;
  let hi = Infinity;
  let beta = 1;
  for (let step = 0; step < 60; step++) {
    let sum = 0;
    let weighted = 0;
    for (let j = 0; j < n; j++) {
      if (j === i) continue;
      const p = Math.exp(-dist[j]! * beta);
      P[i]![j] = p;
      sum += p;
      weighted += p * dist[j]!;
    }
    const entropy = Math.log(sum) + (beta * weighted) / sum;
    for (let j = 0; j < n; j++) P[i]![j]! /= sum;
    const gap = entropy - Math.log(PERPLEXITY);
    if (Math.abs(gap) < 1e-5) break;
    if (gap > 0) {
      lo = beta;
      beta = hi === Infinity ? beta * 2 : (beta + hi) / 2;
    } else {
      hi = beta;
      beta = (beta + lo) / 2;
    }
  }
}
for (let i = 0; i < n; i++)
  for (let j = i + 1; j < n; j++) {
    const p = Math.max((P[i]![j]! + P[j]![i]!) / (2 * n), 1e-12);
    P[i]![j] = p;
    P[j]![i] = p;
  }
const D = 3;
const Y = Array.from({ length: n }, () => Float64Array.from({ length: D }, () => (random() - 0.5) * 1e-2));
const step = Array.from({ length: n }, () => new Float64Array(D));
const gains = Array.from({ length: n }, () => new Float64Array(D).fill(1));
const num = Array.from({ length: n }, () => new Float64Array(n));
const grads = Array.from({ length: n }, () => new Float64Array(D));
// A rate scaled to the number of points (n / exaggeration) keeps a small map from overshooting.
const RATE = Math.max(n / 12, 10);
for (let iter = 0; iter < 1000; iter++) {
  const exaggerate = iter < 250 ? 12 : 1;
  const momentum = iter < 250 ? 0.5 : 0.8;
  let zsum = 0;
  for (let i = 0; i < n; i++)
    for (let j = i + 1; j < n; j++) {
      let d2 = 0;
      for (let k = 0; k < D; k++) d2 += (Y[i]![k]! - Y[j]![k]!) ** 2;
      const q = 1 / (1 + d2);
      num[i]![j] = q;
      num[j]![i] = q;
      zsum += 2 * q;
    }
  // Every gradient from the same positions, then every move.
  for (let i = 0; i < n; i++) {
    const grad = grads[i]!.fill(0);
    for (let j = 0; j < n; j++) {
      if (i === j) continue;
      const mult = 4 * (exaggerate * P[i]![j]! - num[i]![j]! / zsum) * num[i]![j]!;
      for (let k = 0; k < D; k++) grad[k]! += mult * (Y[i]![k]! - Y[j]![k]!);
    }
  }
  for (let i = 0; i < n; i++)
    for (let k = 0; k < D; k++) {
      const g = grads[i]![k]!;
      const same = Math.sign(g) === Math.sign(step[i]![k]!);
      gains[i]![k] = Math.max(0.01, same ? gains[i]![k]! * 0.8 : gains[i]![k]! + 0.2);
      step[i]![k] = momentum * step[i]![k]! - RATE * gains[i]![k]! * g;
      Y[i]![k]! += step[i]![k]!;
    }
  // Keep the cloud centred.
  for (let k = 0; k < D; k++) {
    const mean = Y.reduce((s, y) => s + y[k]!, 0) / n;
    for (const y of Y) y[k]! -= mean;
  }
}
// Scale so the farthest file sits on the unit sphere.
const radii = Y.map((y) => Math.hypot(...y)).sort((a, b) => a - b);
if (!radii.every(Number.isFinite)) throw new Error("t-SNE diverged");
console.log(`radius: median ${radii[n >> 1]!.toFixed(3)}, 99th ${radii[Math.floor(n * 0.99)]!.toFixed(3)}, max ${radii.at(-1)!.toFixed(3)}`);
// t-SNE leaves a few loners far out; scale to the 95th percentile and draw the loners in, so the
// clusters fill the picture. Directions are kept, so every file stays beside its neighbours.
const reach = radii[Math.floor(n * 0.95)]!;
for (const y of Y) {
  const r = Math.hypot(...y) / reach;
  const pulled = r <= 1 ? r : 1 + (r - 1) * 0.3;
  for (let k = 0; k < D; k++) y[k] = (y[k]! / reach) * (r > 0 ? pulled / r : 1);
}

/* ---------- Groups and neighbours ---------- */
const counts = new Map<string, number>();
for (const f of files) counts.set(groupOf(f), (counts.get(groupOf(f)) ?? 0) + 1);
const groups = [...counts.entries()].sort((a, b) => b[1] - a[1]).map(([g, c]) => ({ name: g, files: c }));
const groupIndex = new Map(groups.map((g, i) => [g.name, i]));
const edges: [number, number][] = [];
const seen = new Set<string>();
for (let i = 0; i < n; i++) {
  const near = [...sim[i]!.keys()].filter((j) => j !== i).sort((a, b) => sim[i]![b]! - sim[i]![a]!).slice(0, 2);
  for (const j of near) {
    const k = i < j ? `${i}-${j}` : `${j}-${i}`;
    if (!seen.has(k)) {
      seen.add(k);
      edges.push(i < j ? [i, j] : [j, i]);
    }
  }
}

writeFileSync(
  out,
  JSON.stringify({
    embedder,
    dimension: dim,
    windows: count,
    perplexity: PERPLEXITY,
    groups,
    files,
    // [x, y, z, group, windows]
    points: files.map((f, i) => [...[...Y[i]!].map(round), groupIndex.get(groupOf(f))!, sums.get(f)!.windows]),
    edges,
  }),
);
console.log(`Wrote ${out}: ${n} files, ${count} windows, ${groups.length} groups, ${edges.length} neighbour lines.`);
