import { cpSync, existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { ConsoleStdout, File, OpenFile, PreopenDirectory, WASI } from "@bjorn3/browser_wasi_shim";
import type { Live } from "./chapters/live";
import { caller, embed, fuse, identity, index, precision, ranks, search, type Exports } from "./client/bridge";
import { fromSource, fromStd } from "./client/collections";
import { BOARD, boardRows, EXAMPLES } from "./client/examples";
import { corpus } from "./corpus";
import { docsDock, docsPage, manual, readme, ref, version } from "./docs";
import { fuseDocs } from "./chapters/passes";
import { lists } from "./figures/fuse";
import { CANDIDATES, INDEX_MODEL } from "./figures/identity";
import { LIMIT, RRF_K } from "./figures/live";
import { PRECISION_CHIPS, PRECISION_COLLECTION } from "./figures/precision";
import { home, homeNav } from "./home";
import { hashed } from "./media";
import { fetchModel, serveModel } from "./models";
import { stdCorpus } from "./std";
import { origin, shell, type Shell } from "./layout";
import { icon, title } from "./parts";

const root = resolve(import.meta.dir, "..");
const out = join(root, "out");
// Pagefind leaves content-addressed shards from earlier runs in its output directory.
rmSync(out, { recursive: true, force: true });

function emit(path: string, data: string | Uint8Array) {
  const dest = join(out, path);
  mkdirSync(dirname(dest), { recursive: true });
  writeFileSync(dest, data);
}
const hash = (data: string | Uint8Array) => Bun.hash(data).toString(16).padStart(16, "0").slice(0, 10);
const versions = new Map<string, string>();
/** A static file's address, with its content hash so that a deploy never mixes two versions. */
function asset(file: string) {
  hashed.add(file);
  if (!versions.has(file)) versions.set(file, `${file}?v=${hash(readFileSync(join(root, "static", file)))}`);
  return versions.get(file)!;
}

/* ---------- Scripts ---------- */
const bundle = await Bun.build({
  entrypoints: [join(root, "src/client/home.ts")],
  target: "browser",
  format: "esm",
  splitting: true,
  minify: true,
  naming: { entry: "[name]-[hash].[ext]", chunk: "[name]-[hash].[ext]" },
});
if (!bundle.success) throw new AggregateError(bundle.logs, "The figures did not bundle");
let client = "";
for (const file of bundle.outputs) {
  const path = `/assets/${file.path.replace(/^\.?\//, "")}`;
  if (file.kind === "entry-point") client = path;
  emit(path, new Uint8Array(await file.arrayBuffer()));
}

/* ---------- The live demo: engine, worker, corpus and model ---------- */
// The worker is bundled on its own: it shares no chunks with the page.
const workerBundle = await Bun.build({
  entrypoints: [join(root, "src/client/engine.ts")],
  target: "browser",
  format: "esm",
  minify: true,
  naming: { entry: "[name]-[hash].[ext]" },
});
if (!workerBundle.success) throw new AggregateError(workerBundle.logs, "The engine worker did not bundle");
const workerFile = workerBundle.outputs.find((f) => f.kind === "entry-point")!;
const worker = `/assets/${workerFile.path.replace(/^\.?\//, "")}`;
emit(worker, new Uint8Array(await workerFile.arrayBuffer()));
const engineBytes = readFileSync(join(root, "wasm/pkg/engine.wasm"));
const wasm = `/assets/engine-${hash(engineBytes)}.wasm`;
emit(wasm, engineBytes);
const items = corpus();
const corpusJson = JSON.stringify(items);
const corpusPath = `/assets/corpus-${hash(corpusJson)}.json`;
emit(corpusPath, corpusJson);
// The Rust standard library, fetched only when a reader opens it (or the examples board runs).
const stdItems = stdCorpus();
const stdJson = JSON.stringify(stdItems);
const stdPath = `/assets/std-${hash(stdJson)}.json`;
emit(stdPath, stdJson);
const served = await serveModel(emit);
/**
 * Asked now of the same engine.wasm, collections, model and WASI shim the page uses:
 * - the demo's first question, before any model is loaded, as the page first answers it. The page draws this
 *   answer unseen, so the demo already has its final size while the engine starts in the browser; the engine
 *   then draws the same answer over it (see figures/live.ts);
 * - the examples board, with the model loaded, which the page shows until the reader's own engine has run it;
 * - what the smaller figures draw first: the fusion figure's merge at K = 60, every identity panel's comparison and
 *   verdict, and the precision figure's rankings of its example questions.
 */
async function askAhead(wasm: BufferSource) {
  const files = new Map();
  const wasi = new WASI([], [], [new OpenFile(new File([])), ConsoleStdout.lineBuffered(() => {}), ConsoleStdout.lineBuffered(() => {}), new PreopenDirectory("/model", files)], { debug: false });
  const instance = new WebAssembly.Instance(new WebAssembly.Module(wasm), { wasi_snapshot_preview1: wasi.wasiImport });
  wasi.initialize(instance as never);
  const call = caller(instance.exports as Exports);
  const source = items.map(fromSource);
  index(call, "source", source);
  const first = search(call, "source", source, EXAMPLES.source[0]!.q, LIMIT, RRF_K);
  const merge = lists(fuseDocs);
  const fused = fuse(call, merge.lexical, merge.semantic, merge.lexical.length + merge.semantic.length, RRF_K).hits;
  const identities = Object.fromEntries(CANDIDATES.map((c) => [c.id, identity(call, INDEX_MODEL, c.id)]));
  for (const { file, bytes } of (await fetchModel()).files) files.set(file.name, new File(bytes, { readonly: true }));
  call("fs_load_model", "/model");
  const std = stdItems.map(fromStd);
  index(call, "std", std);
  embed(call, "std");
  const board = ranks(call, "std", std, boardRows(), BOARD.limit, RRF_K).ranks;
  // The board's headings say what each group shows; a change to the engine or the docs must not quietly break that.
  boardRows().forEach((row, i) => {
    const got = board[i]!;
    const words = BOARD.groups[0]!.rows.includes(row);
    const weak = (r: number | null) => r === null || r > 3;
    if (got.hybrid === null || got.hybrid > 3 || !weak(words ? got.keyword : got.meaning))
      throw new Error(`The examples board no longer holds for "${row.q}": ${JSON.stringify(got)}`);
  });
  const precise = PRECISION_CHIPS.map((q) => precision(call, PRECISION_COLLECTION, std, q));
  return { first, board, ahead: { fuse: fused, identity: identities, precision: precise } };
}
const ahead = await askAhead(engineBytes);
const liveAssets: Live = {
  worker,
  wasm,
  wasmGzip: Bun.gzipSync(new Uint8Array(engineBytes)).length,
  corpus: corpusPath,
  items: items.length,
  crates: new Set(items.map((i) => i.crate)).size,
  std: { url: stdPath, items: stdItems.length },
  model: { id: served.id, bytes: served.bytes, files: served.files },
  first: ahead.first,
  board: ahead.board,
  ahead: ahead.ahead,
};

/* ---------- Pages ---------- */
/** A page's link-preview card (1200×630) and its 1200×600 version for X, drawn by `bun run stills`. */
const CARDS = {
  home: "frankensearch: Find it without knowing what it’s called. Two questions about the Rust standard library, one in plain words and one an exact name, each with where keyword, meaning and hybrid search ranked the right answer; beside them, a map of this repository’s files with one recorded search lit up and ranked.",
  docs: "The frankensearch manual: every command, flag and receipt, with a searchable contents list.",
};
function share(card: keyof typeof CARDS): Shell["share"] {
  const file = (name: string) => {
    const path = `/media/share/${name}.jpg`;
    const disk = join(root, path);
    if (!existsSync(disk)) return path;
    hashed.add(path);
    return `${path}?v=${hash(readFileSync(disk))}`;
  };
  return { src: file(card), wide: file(`${card}-wide`), alt: CARDS[card] };
}
// The edge can strip the asset ETag from HTML. Give browsers a second
// validator fixed at build time, scoped to the rendered pages only.
const builtAt = new Date().toUTCString();
const pageHeaders: string[] = [];
const page = (o: Omit<Shell, "version" | "share">, card: keyof typeof CARDS) => {
  emit(`${o.path}index.html`, shell({ ...o, share: share(card), version: asset }));
  pageHeaders.push(o.path, `  Last-Modified: ${builtAt}`);
};
// The class is set before the first paint, so content waits for its entrance only where scripts run.
const js = `<script>document.documentElement.classList.add("js")</script>`;

page({
  path: "/",
  title: "frankensearch · Hybrid local search for Rust",
  body: home(ref, liveAssets),
  nav: homeNav,
  head: `${js}<link rel="stylesheet" href="${asset("/home.css")}"><link rel="modulepreload" href="${client}"><script type="module" src="${client}" onerror="document.documentElement.classList.remove('js')"></script>`,
}, "home");
page({
  path: "/docs/",
  title: "Manual",
  description: `The frankensearch and fsfs ${version} manual: installation, commands, configuration, the library API, receipts and limits.`,
  body: docsPage(),
  dock: docsDock,
  head: js,
  solid: true,
}, "docs");
const missing = `<div class="wrap simple"><p class="kick"><span class="joint" aria-hidden="true"></span>404</p><h1 class="d2">${title("No such *page*.")}</h1><p class="lede">Nothing is published at this address. Start from the overview or the manual.</p><div class="cta"><a class="btn go" href="/">Overview</a><a class="btn" href="/docs/">${icon("book")}Manual</a></div></div>`;
emit("404.html", shell({ path: "/404/", share: share("home"), title: "Page not found", body: missing, head: js, solid: true, version: asset }));

/* ---------- Files ---------- */
cpSync(join(root, "static"), out, { recursive: true });
cpSync(join(root, "media"), join(out, "media"), { recursive: true, filter: (from) => !from.endsWith(".DS_Store") });
emit("media/illustration.webp", readFileSync(join(root, "../frankensearch_illustration.webp")));
emit("README.md", readme);
for (const [font, pkg, file] of [
  ["inter-latin", "inter", "inter-latin-opsz-normal"],
  ["mono-latin", "jetbrains-mono", "jetbrains-mono-latin-wght-normal"],
] as const) {
  const dir = join(root, "node_modules/@fontsource-variable", pkg);
  emit(`fonts/${font}.woff2`, readFileSync(join(dir, "files", `${file}.woff2`)));
  emit(`fonts/${pkg}-license.txt`, readFileSync(join(dir, "LICENSE")));
}
emit(
  "sitemap.xml",
  `<?xml version="1.0" encoding="UTF-8"?><urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">${["/", "/docs/"]
    .map((p) => `<url><loc>${origin}${p}</loc></url>`)
    .join("")}</urlset>`,
);
emit("robots.txt", `User-agent: *\nAllow: /\nSitemap: ${origin}/sitemap.xml\n`);
// Read by hosts that take a headers file. Scripts under /assets have a content hash in their names;
// the fonts change only when the pinned @fontsource versions in package.json do.
emit(
  "_headers",
  [
    "/*",
    "  X-Content-Type-Options: nosniff",
    "  Referrer-Policy: strict-origin-when-cross-origin",
    "  Content-Security-Policy: frame-ancestors 'none'",
    ...pageHeaders,
    "/assets/*",
    "  Cache-Control: public, max-age=31536000, immutable",
    "/fonts/*",
    "  Cache-Control: public, max-age=31536000, immutable",
    // One directory per pinned model revision, whose files never change.
    "/models/*",
    "  Cache-Control: public, max-age=31536000, immutable",
    // The stylesheets, site.js and the pictures the pages link with ?v=<content hash>: a new version has a new
    // address, so a browser need not ask again on the next visit. (Left to the host's default, must-revalidate,
    // each stylesheet cost a round trip before a returning reader's first paint.) Files linked without a hash,
    // such as the manual's illustration, keep the default.
    ...[...hashed].sort().flatMap((path) => [path, "  Cache-Control: public, max-age=31536000, immutable"]),
    "",
  ].join("\n"),
);
console.log(`Built the overview and the manual (fsfs ${version}, ${manual.headings.length} headings).`);
