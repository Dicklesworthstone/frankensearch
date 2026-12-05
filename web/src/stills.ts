/**
 * Draws the pictures that must exist before a browser can draw anything, from a local build:
 *
 *   media/map.webp, media/map-tall.webp       the hero map's first frame, wide and phone
 *   media/share/<page>.jpg, <page>-wide.jpg   link-preview cards, 1200×630 and 1200×600 (X)
 *
 *   bun run build && bun run stills && bun run build
 *
 * The map in every picture is the live figure, photographed in headless Chrome with ?still=…,
 * which holds one frame: the same files, the same recorded search, the site's own fonts.
 */
import { mkdirSync, statSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { chromium, type Page } from "playwright-core";
import { manual, version } from "./docs";
import { beir, latency } from "./facts";
import { tally } from "./figures/map";
import type { Recorded } from "./hits";
import { escape, mark } from "./layout";
import map from "./recorded/map.json";
import searches from "./recorded/searches.json";

const root = resolve(import.meta.dir, "..");
const out = join(root, "out");
const media = join(root, "media");
const share = join(media, "share");
// Working pictures for the cards; the next build clears out/.
const art = join(out, ".art");
mkdirSync(share, { recursive: true });
mkdirSync(art, { recursive: true });

const server = Bun.serve({
  port: 0,
  hostname: "127.0.0.1",
  fetch(req) {
    let path = join(out, decodeURIComponent(new URL(req.url).pathname));
    if (statSync(path, { throwIfNoEntry: false })?.isDirectory()) path = join(path, "index.html");
    // The cards are set with setContent, so the fonts they load are cross-origin.
    return statSync(path, { throwIfNoEntry: false })?.isFile()
      ? new Response(Bun.file(path), { headers: { "access-control-allow-origin": "*" } })
      : new Response("Not found", { status: 404 });
  },
});
const base = `http://127.0.0.1:${server.port}`;
const browser = await chromium.launch({ channel: "chrome" });

/* ---------- The map, alone ---------- */
const alone = `header.top,.hero-copy,.console-wrap,.skip,.stats,main>:not(.hero),footer{display:none!important}
body::after,.scene::after{display:none!important}html,body{background:#060806!important}
.scene img{display:none!important}.scene canvas{transition:none!important}`;
/** Opens the home page with only the map showing, holding the frame `still` names. */
async function photograph(w: number, h: number, scale: number, still: string, css = "") {
  const page = await browser.newPage({ viewport: { width: w, height: h }, deviceScaleFactor: scale, isMobile: w < 640 });
  await page.goto(`${base}/?still=${still}`, { waitUntil: "load" });
  await page.addStyleTag({ content: alone + css });
  await page.waitForSelector(".hero[data-live]");
  await page.evaluate(() => document.fonts.ready);
  await page.waitForTimeout(900);
  return page;
}
const webp = async (page: Page, png: Buffer, path: string, quality: number) => {
  const data = await page.evaluate(
    async ([src, q]) => {
      const img = new Image();
      img.src = `data:image/png;base64,${src}`;
      await img.decode();
      const c = document.createElement("canvas");
      c.width = img.width;
      c.height = img.height;
      c.getContext("2d")!.drawImage(img, 0, 0);
      return c.toDataURL("image/webp", q).split(",")[1]!;
    },
    [png.toString("base64"), quality] as const,
  );
  writeFileSync(path, Buffer.from(data, "base64"));
};

// The hero's first frame: no search lit yet, as the live map starts.
// The wide one is the whole hero at 1920×992; the phone one is the scene box at 540 wide.
for (const [name, w, h, scale, css] of [
  ["map", 1920, 992, 1, `.hero{min-height:992px!important;height:992px}`],
  ["map-tall", 540, 1100, 2, ""],
] as const) {
  const page = await photograph(w, h, scale, "0", css);
  const scene = page.locator(".scene");
  await webp(page, await scene.screenshot({ type: "png" }), join(media, `${name}.webp`), 0.82);
  const box = await scene.boundingBox();
  await page.close();
  console.log(`${name}.webp ${Math.round(box!.width)}×${Math.round(box!.height)}`, `${(statSync(join(media, `${name}.webp`)).size / 1024).toFixed(0)} KB`);
}

// Card art: the first recorded search, refined, with its labels.
for (const h of [630, 600]) {
  const page = await photograph(1200, h, 2, "0:refined", `.hero{min-height:${h}px!important;height:${h}px}`);
  await page.screenshot({ path: join(art, `map-${h}.png`), type: "png" });
  await page.close();
}

/* ---------- Cards ---------- */
const queries = searches.queries as Recorded[];
const q = queries[0]!;
const t = tally(q);
const sections = manual.headings.filter((x) => x.level === 2);
const first = latency.find(([what]) => what === "First ranking delivered")!;
const refined = latency.find(([what]) => what === "Refined ranking delivered")!;
const better = beir.filter((b) => b.refined > b.lexical).length;

const css = `@font-face{font-family:Inter;src:url(${base}/fonts/inter-latin.woff2);font-weight:100 900}@font-face{font-family:Mono;src:url(${base}/fonts/mono-latin.woff2);font-weight:100 800}
*{box-sizing:border-box;margin:0;padding:0}body{width:1200px;overflow:hidden;background:#060806;color:#fff;font-family:Inter;-webkit-font-smoothing:antialiased}
.card{position:relative;width:1200px;height:var(--h);overflow:hidden;background:radial-gradient(760px 560px at 72% 44%,rgb(196 241 53/.09),transparent 70%),radial-gradient(520px 380px at 96% 6%,rgb(90 215 230/.08),transparent 70%),#060806}
.card::before{content:"";position:absolute;inset:0;background:linear-gradient(rgb(214 255 190/.035) 1px,transparent 1px) 0 0/56px 56px,linear-gradient(90deg,rgb(214 255 190/.035) 1px,transparent 1px) 0 0/56px 56px;-webkit-mask:radial-gradient(760px 520px at 74% 46%,#000,transparent 78%)}
.art{position:absolute;inset:0;width:1200px;height:var(--h)}
.veil{position:absolute;inset:0;background:linear-gradient(90deg,#060806 3%,rgb(6 8 6/.94) 30%,rgb(6 8 6/.5) 46%,transparent 60%),linear-gradient(0deg,rgb(6 8 6/.92),transparent 30%),linear-gradient(180deg,rgb(6 8 6/.7),transparent 18%)}
.brand{position:absolute;left:64px;top:48px;display:flex;align-items:center;gap:14px;font-size:30px;font-weight:780;letter-spacing:-.035em}
.brand .mark{width:46px;height:46px;fill:none;stroke-linecap:round}.mark .glass,.mark .handle{stroke:#c4f135}.mark .glass{stroke-width:2.4}.mark .handle{stroke-width:3}.mark .seam,.mark .stitch{stroke:#5ad7e6;stroke-width:1.4}
.where{position:absolute;right:54px;top:52px;font:500 19px Mono;color:rgb(255 255 255/.84);padding:8px 15px;border:1px solid rgb(255 255 255/.16);border-radius:12px;background:rgb(6 8 6/.7)}
.eyebrow{display:flex;align-items:center;gap:13px;font:600 18px/1.2 Mono;letter-spacing:.14em;text-transform:uppercase;color:#c4f135}
.eyebrow::before{content:"";width:11px;height:11px;border-radius:50%;background:#c4f135;box-shadow:0 0 0 5px rgb(196 241 53/.2)}
h1{margin-top:22px;font-weight:800;letter-spacing:-.055em;line-height:.95;text-shadow:0 6px 40px rgb(6 8 6/.85)}
h1 em{font-style:normal;background:linear-gradient(100deg,#e4ff7a,#c4f135 45%,#5ad7e6 115%);-webkit-background-clip:text;color:transparent;padding:0 .06em .12em 0;margin-right:-.06em;text-shadow:none}
.foot{position:absolute;left:64px;display:flex;gap:12px}
.chip{font:600 18px/1 Mono;padding:12px 16px;border-radius:13px;border:1px solid rgb(196 241 53/.34);background:rgb(16 24 8/.88);color:#e3f7b0}
.chip b{color:#c4f135}
.line{position:absolute;inset:auto 0 0;height:7px;background:linear-gradient(90deg,#ffb347,#c4f135 26%,#5ad7e6 50%,#b49cff 74%,#ff8f6b)}
.tick{position:absolute;width:20px;height:20px;border:2px solid rgb(255 255 255/.18)}
.tick.a{left:24px;top:24px;border-right:0;border-bottom:0}.tick.b{right:24px;top:24px;border-left:0;border-bottom:0}`;

const frame = (h: number, inner: string) =>
  `<div class="card" style="--h:${h}px">${inner}<i class="tick a"></i><i class="tick b"></i><div class="brand">${mark}frankensearch</div><span class="where">frankensearch.com</span><i class="line"></i></div>`;

const home = (h: number) =>
  frame(
    h,
    `<style>.copy{position:absolute;left:64px;top:${h > 615 ? 134 : 122}px;width:700px}h1{font-size:${h > 615 ? 90 : 86}px}
.foot .chip{font-size:16px;padding:11px 14px}
.hud{position:absolute;right:54px;bottom:${h > 615 ? 50 : 40}px;width:330px;font:500 15px/1.45 Mono;color:#e6f0e0;padding:11px 15px;border:1px solid rgb(255 255 255/.15);border-radius:13px;background:rgb(6 8 6/.84)}
.hud q{display:block;color:#fff;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;quotes:"“" "”"}.hud b{color:#c4f135}.hud i{font-style:normal;color:#5ad7e6}</style>
<img class="art" src="${base}/.art/map-${h}.png"><div class="veil"></div>
<div class="copy"><p class="eyebrow">Hybrid search for Rust</p><h1>Find it without<br>knowing <em>what</em><br><em>it’s called</em>.</h1></div>
<div class="foot" style="bottom:${h > 615 ? 50 : 40}px"><span class="chip"><b>${first[1]}</b> first ranking</span><span class="chip"><b>${refined[1]}</b> refined</span><span class="chip"><b>${better}/${beir.length}</b> BEIR sets better</span></div>
<span class="hud"><q>${escape(q.q)}</q><b>${t.results} results</b> · <i>${[t.promoted && `${t.promoted} promoted`, t.added && `${t.added} new`].filter(Boolean).join(", ") || "order held"} after refining</i></span>`,
  );

const docs = (h: number) =>
  frame(
    h,
    `<style>.copy{position:absolute;left:64px;top:${h > 615 ? 142 : 128}px;width:620px}h1{font-size:80px}
.sub{margin-top:22px;font-size:27px;line-height:1.36;font-weight:450;letter-spacing:-.018em;color:#cfdac8;width:540px}
.art{opacity:.5}
.toc{position:absolute;right:54px;top:${h > 615 ? 118 : 110}px;width:430px;padding:16px 18px 10px;border:1px solid rgb(214 255 190/.16);border-radius:20px;background:linear-gradient(180deg,rgb(18 24 14/.92),rgb(8 11 8/.94));box-shadow:0 40px 80px -30px #000}
.find{display:flex;align-items:center;gap:12px;height:48px;padding:0 14px;border:1px solid rgb(214 255 190/.16);border-radius:12px;background:#070a06;font-size:19px;color:#96a291}
.find svg{width:20px;height:20px;color:#c4f135}.find kbd{margin-left:auto;font:500 15px Mono;padding:2px 8px;border:1px solid rgb(214 255 190/.2);border-radius:6px}
.toc ol{list-style:none;margin-top:12px}.toc li{display:flex;align-items:center;gap:12px;height:${h > 615 ? 38 : 35}px;padding:0 10px;border-left:2px solid rgb(214 255 190/.12);font-size:18px;color:#b4bfae;white-space:nowrap;overflow:hidden}
.toc li.on{border-color:#c4f135;color:#c4f135;background:rgb(196 241 53/.07)}.toc li small{margin-left:auto;font:500 14px Mono;color:#7b8777}</style>
<img class="art" src="${base}/.art/map-${h}.png"><div class="veil"></div>
<div class="copy"><p class="eyebrow">The manual · fsfs ${version}</p><h1>Every command, flag and <em>receipt</em>.</h1><p class="sub">Install, search, configure, embed the library, and read the measurements behind every claim.</p></div>
<div class="toc"><p class="find"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="11" cy="11" r="7"/><path d="m20 20-3.6-3.6"/></svg>Search the manual<kbd>/</kbd></p><ol>${sections
      .slice(0, h > 615 ? 8 : 7)
      .map((s, i) => `<li${i === 2 ? ' class="on"' : ""}>${escape(s.text)}</li>`)
      .join("")}</ol></div>
<div class="foot" style="bottom:${h > 615 ? 50 : 40}px"><span class="chip"><b>${sections.length}</b> sections</span><span class="chip"><b>${manual.headings.length}</b> headings, searchable</span></div>`,
  );

const cards: [name: string, html: string, h: number][] = [
  ["home", home(630), 630],
  ["home-wide", home(600), 600],
  ["docs", docs(630), 630],
  ["docs-wide", docs(600), 600],
];
const page = await browser.newPage({ viewport: { width: 1200, height: 630 }, deviceScaleFactor: 1 });
for (const [name, html, h] of cards) {
  await page.setViewportSize({ width: 1200, height: h });
  await page.setContent(`<!doctype html><meta charset="utf-8"><style>${css}</style>${html}`, { waitUntil: "load" });
  await page.evaluate(async () => {
    await document.fonts.ready;
    await Promise.all([...document.images].map((i) => i.decode()));
  });
  // After a viewport change the compositor can lag a frame behind; a stale frame shows the last card.
  await page.waitForTimeout(250);
  const path = join(share, `${name}.jpg`);
  await page.screenshot({ path, type: "jpeg", quality: 88 });
  console.log(`share/${name}.jpg`, `${(statSync(path).size / 1024).toFixed(0)} KB`);
}
await browser.close();
server.stop();
console.log(`Drawn from ${map.files.length} files and “${q.q}”. Run \`bun run build\` so the pages pick up the new pictures.`);
