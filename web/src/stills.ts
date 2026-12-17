/**
 * Draws the pictures that must exist before a browser can draw anything, from a local build:
 *
 *   media/map.webp, media/map-tall.webp       the hero map's first frame, wide and phone
 *   media/share/<page>.jpg, <page>-wide.jpg   link-preview cards, 1200×630 and 1200×600 (X)
 *
 *   bun run build && bun run stills && bun run build
 *
 * The map in every picture is the live figure, photographed in headless Chrome with ?still=…,
 * which holds one frame: the same files, the same recorded search, the site's own fonts. The home card's
 * ranks are read off the built page's examples board, which the build asked of the engine itself.
 */
import { mkdirSync, statSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { chromium, type Page } from "playwright-core";
import { manual, version } from "./docs";
import { latency } from "./facts";
import { WIDE_CENTRE } from "./figures/map";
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
// Match the browser selected for the local smoke test.
const browser = await chromium.launch({ channel: process.env.CHROME_CHANNEL ?? "chrome" });

/* ---------- The map, alone ---------- */
// The phone layout fades the map's edges with a mask and tucks the map up under the copy; the poster is drawn without
// either (with no copy above it, the tuck would put the box's top edge outside the hero), and the page masks both.
const alone = `header.top,.hero-copy,.console-wrap,.skip,.stats,main>:not(.hero),footer{display:none!important}
body::after,.scene::after{display:none!important}html,body{background:#060806!important}
.scene{-webkit-mask-image:none!important;mask-image:none!important;margin-top:0!important}
.scene img{display:none!important}.scene canvas{transition:none!important}`;
/**
 * Opens the home page with only the map showing, holding the frame `still` names. The styles are in place before the
 * page's scripts run, so the map measures its box and its labels as they will be photographed.
 */
async function photograph(w: number, h: number, scale: number, still: string, css = "") {
  const page = await browser.newPage({ viewport: { width: w, height: h }, deviceScaleFactor: scale, isMobile: w < 640 });
  await page.addInitScript((content: string) => {
    const style = document.createElement("style");
    style.textContent = content;
    new MutationObserver((_, watch) => {
      if (!document.head) return;
      document.head.append(style);
      watch.disconnect();
    }).observe(document, { childList: true, subtree: true });
  }, alone + css);
  await page.goto(`${base}/?still=${still}`, { waitUntil: "load" });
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

/* ---------- The examples board, as the build ranked it ---------- */
interface BoardRow {
  group: number;
  q: string;
  /** The right answer, when the question is not the name itself. */
  answer: string | null;
  /** Keyword, meaning, hybrid: the right answer's rank, or null when it was not in the list. */
  ranks: [number | null, number | null, number | null];
}
// Card art: the first recorded search, refined. Its labels keep their ranks and drop the file names: the card's words
// are the board's. The map is drawn as the wide hero draws it, in a 1000×700 box placed so that its centre lands at
// (x, y × the card's height), with a transparent page behind it so the card sets the light. The box's left edge fades
// out under the veil (`.art` below).
const ART = { x: 840, y: 0.48, width: 1000, height: 700 };
let board: { rows: BoardRow[] } | null = null;
for (const h of [630, 600]) {
  const left = ART.x - WIDE_CENTRE.x * ART.width;
  const top = Math.round(ART.y * h - WIDE_CENTRE.y * ART.height);
  const page = await photograph(
    1200,
    h,
    2,
    "0:refined",
    `.hero{min-height:${h}px!important;height:${h}px}html,body,.hero{background:transparent!important}
.scene{inset:${top}px auto auto ${left}px!important;width:${ART.width}px!important;height:${ART.height}px!important}
.tag{gap:6px;padding:4px 9px 4px 4px;font-size:14px}.tag b{min-width:26px;height:26px;font-size:14px}.tag span,.tag em{display:none}`,
  );
  await page.screenshot({ path: join(art, `map-${h}.png`), type: "png", omitBackground: true });
  // The manual's card shows the map as a backdrop only: no labels.
  await page.addStyleTag({ content: ".labels{display:none!important}" });
  await page.waitForTimeout(100);
  await page.screenshot({ path: join(art, `map-${h}-quiet.png`), type: "png", omitBackground: true });
  board ??= await page.evaluate(() => ({
    rows: [...document.querySelectorAll<HTMLTableRowElement>("#fig-board tbody tr")].map((tr) => ({
      group: Number(tr.parentElement!.dataset.group),
      q: tr.querySelector(".bq")!.textContent!,
      answer: tr.querySelector(".ba")?.textContent ?? null,
      ranks: [...tr.querySelectorAll(".rank")].map((r) => (r.classList.contains("miss") ? null : Number(r.textContent))) as BoardRow["ranks"],
    })),
  }));
  await page.close();
}
if (!board || board.rows.length < 2) throw new Error("The built page has no examples board to draw the card from");
/**
 * One row from each half of the board: a question in plain words that keyword search missed (meaning's strength),
 * and an exact name that meaning search missed (keyword's). Of those, the one hybrid search ranked best, then the
 * shortest, so it reads in a thumbnail.
 */
const pick = (group: number, weak: 0 | 1) => {
  const rows = board!.rows.filter((r) => r.group === group && r.ranks[2] !== null);
  const missed = rows.filter((r) => r.ranks[weak] === null);
  const pool = missed.length ? missed : rows;
  return pool.sort((a, b) => a.ranks[2]! - b.ranks[2]! || a.q.length - b.q.length)[0]!;
};
const shown = [pick(0, 0), pick(1, 1)];

/* ---------- Cards ---------- */
const sections = manual.headings.filter((x) => x.level === 2);
const first = latency.find(([what]) => what === "First ranking delivered")!;
const refined = latency.find(([what]) => what === "Refined ranking delivered")!;

const css = `@font-face{font-family:Inter;src:url(${base}/fonts/inter-latin.woff2);font-weight:100 900}@font-face{font-family:Mono;src:url(${base}/fonts/mono-latin.woff2);font-weight:100 800}
*{box-sizing:border-box;margin:0;padding:0}body{width:1200px;overflow:hidden;background:#060806;color:#fff;font-family:Inter;-webkit-font-smoothing:antialiased}
.card{position:relative;width:1200px;height:var(--h);overflow:hidden;background:radial-gradient(640px 520px at 74% 48%,rgb(196 241 53/.11),transparent 70%),radial-gradient(520px 380px at 100% 0%,rgb(90 215 230/.12),transparent 70%),radial-gradient(520px 360px at 6% 100%,rgb(180 156 255/.07),transparent 70%),#060806}
.card::before{content:"";position:absolute;inset:0;background:linear-gradient(rgb(214 255 190/.04) 1px,transparent 1px) 0 0/56px 56px,linear-gradient(90deg,rgb(214 255 190/.04) 1px,transparent 1px) 0 0/56px 56px;-webkit-mask:radial-gradient(700px 520px at 76% 46%,#000,transparent 78%)}
.art{position:absolute;inset:0;width:1200px;height:var(--h);-webkit-mask-image:linear-gradient(90deg,transparent 40%,#000 52%)}
.veil{position:absolute;inset:0;background:linear-gradient(90deg,#060806 0%,rgb(6 8 6/.9) 38%,rgb(6 8 6/.35) 52%,transparent 64%)}
.brand{position:absolute;left:64px;top:46px;display:flex;align-items:center;gap:14px;font-size:31px;font-weight:780;letter-spacing:-.035em}
.brand .mark{width:46px;height:46px;fill:none;stroke-linecap:round}.mark .glass,.mark .handle{stroke:#c4f135}.mark .glass{stroke-width:2.4}.mark .handle{stroke-width:3}.mark .seam,.mark .stitch{stroke:#5ad7e6;stroke-width:1.4}
.where{position:absolute;right:52px;top:50px;font:500 19px Mono;color:rgb(255 255 255/.86);padding:8px 15px;border:1px solid rgb(255 255 255/.16);border-radius:12px;background:rgb(6 8 6/.72)}
.eyebrow{display:flex;align-items:center;gap:13px;font:600 18px/1.2 Mono;letter-spacing:.14em;text-transform:uppercase;color:#c4f135}
.eyebrow::before{content:"";width:11px;height:11px;border-radius:50%;background:#c4f135;box-shadow:0 0 0 5px rgb(196 241 53/.2)}
h1{font-weight:800;letter-spacing:-.056em;line-height:.94;text-shadow:0 6px 40px rgb(6 8 6/.85)}
h1 em{font-style:normal;background:linear-gradient(100deg,#e4ff7a,#c4f135 45%,#5ad7e6 115%);-webkit-background-clip:text;color:transparent;padding:0 .06em .12em 0;margin-right:-.06em;text-shadow:none}
.panel{position:absolute;border:1px solid rgb(214 255 190/.17);border-radius:22px;background:linear-gradient(180deg,rgb(19 26 15/.95),rgb(8 11 8/.97));box-shadow:inset 0 1px 0 rgb(255 255 255/.06),0 40px 80px -30px #000}
.micro{font:600 13.5px/1 Mono;letter-spacing:.13em;text-transform:uppercase;color:#96a291}
.foot{position:absolute;left:64px;display:flex;gap:12px}
.chip{font:600 18px/1 Mono;padding:12px 16px;border-radius:13px;border:1px solid rgb(196 241 53/.34);background:rgb(16 24 8/.88);color:#e3f7b0}
.chip b{color:#c4f135}
.line{position:absolute;inset:auto 0 0;height:7px;background:linear-gradient(90deg,#ffb347,#c4f135 26%,#5ad7e6 50%,#b49cff 74%,#ff8f6b)}
.tick{position:absolute;width:20px;height:20px;border:2px solid rgb(255 255 255/.18)}
.tick.a{left:24px;top:24px;border-right:0;border-bottom:0}.tick.b{right:24px;top:24px;border-left:0;border-bottom:0}`;

const frame = (h: number, inner: string) =>
  `<div class="card" style="--h:${h}px">${inner}<i class="tick a"></i><i class="tick b"></i><div class="brand">${mark}frankensearch</div><span class="where">frankensearch.com</span><i class="line"></i></div>`;

/** A rank as the board draws it: a number, filled when it is in the top three; dashed and empty when it is a miss. */
const chip = (r: number | null, kind: "k" | "m" | "h") =>
  r === null ? `<span class="rk miss"></span>` : `<span class="rk ${kind}${r <= 3 ? " top" : ""}">${r}</span>`;

const home = (h: number) => {
  const tall = h > 615;
  const rows = shown
    .map(
      (r) =>
        `<div class="row"><div class="ask">${r.answer ? `<b>“${escape(r.q)}”</b><code>${escape(r.answer)}</code>` : `<b class="name">${escape(r.q)}</b>`}</div>${chip(r.ranks[0], "k")}${chip(r.ranks[1], "m")}${chip(r.ranks[2], "h")}</div>`,
    )
    .join("");
  return frame(
    h,
    `<style>.copy{position:absolute;left:64px;top:${tall ? 122 : 114}px;width:620px}h1{font-size:${tall ? 80 : 76}px}
.board{left:64px;top:${tall ? 372 : 352}px;width:600px;padding:16px 24px 8px}
.twice{left:auto;right:52px;bottom:${tall ? 34 : 30}px}
.board::after{content:"";position:absolute;right:20px;top:12px;bottom:12px;width:96px;border-radius:15px;background:rgb(196 241 53/.07);box-shadow:inset 0 0 0 1px rgb(196 241 53/.16)}
.head,.row{position:relative;z-index:1;display:grid;grid-template-columns:minmax(0,1fr) 96px 96px 96px;align-items:center;justify-items:center}
.head{height:34px}.head .micro:first-child{justify-self:start}
.head .k{color:#ffb347}.head .m{color:#5ad7e6}.head .h{color:#c4f135}
.row{height:${tall ? 80 : 76}px;border-top:1px solid rgb(214 255 190/.11)}
.ask{justify-self:start;display:grid;gap:5px}.ask b{font-size:29px;font-weight:680;letter-spacing:-.025em;color:#fff;white-space:nowrap}
.ask b.name{font:650 27px Mono;letter-spacing:-.03em}.ask code{font:500 17px Mono;color:#96a291}
.rk{display:grid;place-items:center;width:62px;height:50px;border-radius:13px;border:2px solid transparent;font:750 27px Mono}
.rk.k{color:#ffb347;background:rgb(255 179 71/.1)}.rk.m{color:#5ad7e6;background:rgb(90 215 230/.1)}.rk.h{color:#c4f135;background:rgb(196 241 53/.14)}
.rk.k.top{background:rgb(255 179 71/.2);border-color:rgb(255 179 71/.55)}.rk.m.top{background:rgb(90 215 230/.2);border-color:rgb(90 215 230/.55)}
.rk.h.top{color:#0b1102;background:#c4f135;border-color:#c4f135;box-shadow:0 0 30px -6px rgb(196 241 53/.85)}
.rk.miss{border:2px dashed rgb(214 255 190/.32)}</style>
<img class="art" src="${base}/.art/map-${h}.png"><div class="veil"></div>
<div class="copy"><h1>Find it without<br>knowing <em>what</em><br><em>it’s called</em>.</h1></div>
<div class="panel board"><div class="head"><span class="micro">Rank of the right answer</span><span class="micro k">Keyword</span><span class="micro m">Meaning</span><span class="micro h">Hybrid</span></div>${rows}</div>
<div class="foot twice"><span class="chip"><b>${first[1]}</b> first ranking</span><span class="chip"><b>${refined[1]}</b> refined</span></div>`,
  );
};

const docs = (h: number) => {
  const tall = h > 615;
  return frame(
    h,
    `<style>.copy{position:absolute;left:64px;top:${tall ? 138 : 126}px;width:600px}h1{margin-top:20px;font-size:${tall ? 80 : 76}px}
.sub{margin-top:24px;font-size:27px;line-height:1.36;font-weight:450;letter-spacing:-.018em;color:#cfdac8;width:560px;text-wrap:balance}
.art{opacity:.55}
.toc{right:52px;top:${tall ? 114 : 108}px;width:452px;padding:16px 18px 12px}
.find{display:flex;align-items:center;gap:12px;height:50px;padding:0 14px;border:1px solid rgb(214 255 190/.17);border-radius:13px;background:#070a06;font-size:19px;color:#96a291}
.find svg{width:20px;height:20px;color:#c4f135}.find kbd{margin-left:auto;font:500 15px Mono;padding:2px 8px;border:1px solid rgb(214 255 190/.2);border-radius:6px}
.toc .micro{margin:16px 0 8px 2px}
.toc ol{list-style:none}.toc li{display:flex;align-items:center;gap:12px;height:${tall ? 39 : 36}px;padding:0 12px;border-left:2px solid rgb(214 255 190/.12);font-size:18.5px;color:#b4bfae;white-space:nowrap;overflow:hidden}
.toc li.on{border-color:#c4f135;color:#c4f135;background:rgb(196 241 53/.08)}</style>
<img class="art" src="${base}/.art/map-${h}-quiet.png"><div class="veil"></div>
<div class="copy"><p class="eyebrow">The manual · fsfs ${version}</p><h1>Every command, flag and <em>receipt</em>.</h1><p class="sub">Install, search, configure, embed the library, and read the measurements behind every claim.</p></div>
<div class="panel toc"><p class="find"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="11" cy="11" r="7"/><path d="m20 20-3.6-3.6"/></svg>Search the manual<kbd>/</kbd></p><p class="micro">Contents · ${sections.length} sections</p><ol>${sections
      .slice(0, tall ? 8 : 7)
      .map((s, i) => `<li${i === 2 ? ' class="on"' : ""}>${escape(s.text)}</li>`)
      .join("")}</ol></div>
<div class="foot" style="bottom:${tall ? 50 : 42}px"><span class="chip"><b>${manual.headings.length}</b> headings, searchable</span></div>`,
  );
};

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
const said = shown.map((r) => `“${r.q}” (keyword ${r.ranks[0] ?? "miss"}, meaning ${r.ranks[1] ?? "miss"}, hybrid ${r.ranks[2]})`).join(" and ");
console.log(`Drawn from ${map.files.length} files, “${searches.queries[0]!.q}”, and the board's ${said}. Run \`bun run build\` so the pages pick up the new pictures.`);
