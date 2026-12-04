/**
 * Draws the link-preview card (media/share/home.jpg, 1200 × 630) in headless Chrome,
 * with the site's own fonts and a real recorded result list. Run after `bun src/build.ts`.
 */
import { mkdirSync } from "node:fs";
import { join, resolve } from "node:path";
import { chromium } from "playwright-core";
import { key, row, terms, type Recorded } from "./hits";
import { mark } from "./layout";
import data from "./recorded/searches.json";

const root = resolve(import.meta.dir, "..");
const out = join(root, "out");
const q = (data.queries as Recorded[])[0]!;
const before = new Map(q.initial.map((h, i) => [key(h), i]));
const list = q.refined
  .slice(0, 6)
  .map((h, i) => {
    let html = row(h, i + 1, terms(q.q));
    const was = before.get(key(h));
    const mv = was === undefined ? '<span class="mv new">new</span>' : was > i ? `<span class="mv up">↑${was - i}</span>` : "";
    return html.replace('<span class="mv" data-mv></span>', mv);
  })
  .join("");

const html = `<!doctype html><html><head><meta charset="utf-8"><link rel="stylesheet" href="/site.css"><link rel="stylesheet" href="/home.css"><style>
html,body{margin:0;width:1200px;height:630px;overflow:hidden;background:#060806}
body::after{display:none}
.card{position:relative;isolation:isolate;display:grid;grid-template-columns:520px 1fr;gap:44px;width:1200px;height:630px;padding:58px 56px;box-sizing:border-box}
.brand{font-size:24px;gap:12px}.brand .mark{width:38px;height:38px}
h1{margin:34px 0 0;font-size:62px}
p.sub{margin:22px 0 0;font-size:21px;line-height:1.5;color:var(--soft)}
.tags{display:flex;gap:10px;margin-top:30px}
.tags span{padding:7px 12px;border-radius:999px;border:1px solid var(--line-2);font-family:var(--mono);font-size:13px;color:var(--soft)}
.panel{align-self:center;border:1px solid var(--line-2);border-radius:20px;background:var(--ink-1);padding:18px;box-shadow:0 40px 80px -30px rgba(0,0,0,.8)}
.qbar{min-height:48px}
.panel .phases{margin:12px 0 10px}
ol.hits{min-height:0}
.hit{height:56px}
</style></head><body><div class="card"><div class="lab"></div><div><a class="brand">${mark}<span>frankensearch</span></a>
<h1 class="d1">Find it without knowing <em class="g">what it’s called</em>.</h1>
<p class="sub">Hybrid keyword and meaning search for Rust, on your own machine. A first ranking at once, a better one milliseconds later.</p>
<div class="tags"><span>Rust library</span><span>fsfs CLI</span><span>MIT + rider</span></div></div>
<div class="panel replay" data-phase="refined"><div class="qbar"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><circle cx="11" cy="11" r="7"/><path d="m20 20-3.6-3.6"/></svg><span class="q-text">${q.q}</span></div>
<div class="phases"><div class="track"><i class="fill"></i><span class="tick initial" style="left:${(q.ms.initial / (q.ms.refined * 1.25)) * 100}%"><span>Initial</span></span><span class="tick refined" style="left:80%"><span>Refined</span></span></div></div>
<ol class="hits">${list}</ol></div></div></body></html>`;

const server = Bun.serve({
  port: 0,
  async fetch(req) {
    const path = new URL(req.url).pathname;
    if (path === "/") return new Response(html, { headers: { "content-type": "text/html; charset=utf-8" } });
    const file = Bun.file(join(out, path));
    return (await file.exists()) ? new Response(file) : new Response("missing", { status: 404 });
  },
});
const browser = await chromium.launch({ channel: "chrome" });
const page = await browser.newPage({ viewport: { width: 1200, height: 630 }, deviceScaleFactor: 1 });
await page.goto(`http://localhost:${server.port}/`);
await page.evaluate(() => document.fonts.ready);
mkdirSync(join(root, "media/share"), { recursive: true });
await page.screenshot({ path: join(root, "media/share/home.jpg"), type: "jpeg", quality: 90 });
await browser.close();
server.stop();
console.log("Wrote media/share/home.jpg");
