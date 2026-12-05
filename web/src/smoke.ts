/**
 * Loads the built site in headless Chrome at desktop and phone sizes and fails on console errors,
 * sideways scrolling, or a figure that didn't start. `bun src/smoke.ts [screenshot-dir]` also saves
 * full-page screenshots, cut into screen-height slices.
 */
import { mkdirSync } from "node:fs";
import { join, resolve } from "node:path";
import { chromium } from "playwright-core";

const root = resolve(import.meta.dir, "..");
const out = join(root, "out");
const shots = process.argv[2];
const server = Bun.serve({
  port: 0,
  async fetch(req) {
    let path = decodeURIComponent(new URL(req.url).pathname);
    if (path.endsWith("/")) path += "index.html";
    const file = Bun.file(join(out, path));
    if (await file.exists()) return new Response(file);
    return new Response(Bun.file(join(out, "404.html")), { status: 404, headers: { "content-type": "text/html" } });
  },
});
const base = `http://localhost:${server.port}`;
const browser = await chromium.launch({ channel: "chrome" });
const sizes = [
  { name: "desktop", width: 1440, height: 900, mobile: false },
  { name: "tablet", width: 820, height: 1180, mobile: true },
  { name: "phone", width: 390, height: 844, mobile: true },
  { name: "small", width: 320, height: 640, mobile: true },
];
const problems: string[] = [];
for (const size of sizes) {
  const context = await browser.newContext({
    viewport: { width: size.width, height: size.height },
    deviceScaleFactor: size.mobile ? 2 : 1,
    isMobile: size.mobile,
    hasTouch: size.mobile,
    reducedMotion: "no-preference",
  });
  for (const path of ["/", "/docs/", "/nope/"]) {
    const page = await context.newPage();
    page.on("console", (m) => {
      if (m.type() === "error" && !(path === "/nope/" && /404/.test(m.text()))) problems.push(`${size.name} ${path}: ${m.text()}`);
    });
    page.on("pageerror", (e) => problems.push(`${size.name} ${path}: ${e.message}`));
    await page.goto(base + path, { waitUntil: "networkidle" });
    // Scroll through so every figure loads and every entrance plays.
    const height = await page.evaluate(() => document.documentElement.scrollHeight);
    for (let y = 0; y < height; y += size.height * 0.8) {
      await page.evaluate((top) => window.scrollTo(0, top), y);
      await page.waitForTimeout(120);
    }
    await page.waitForTimeout(2600);
    // On a phone, a too-wide page widens the layout viewport itself, so innerWidth grows with it.
    // Compare against the width the device was given.
    const report = await page.evaluate((width) => ({
      overflow: Math.max(document.documentElement.scrollWidth, innerWidth) - width,
      waiting: [...document.querySelectorAll<HTMLElement>("[data-fig]")]
        .filter((f) => f.dataset.fig && !("ready" in f.dataset) && !f.querySelector(".noscript"))
        .map((f) => f.dataset.fig),
      broken: [...document.querySelectorAll(".noscript")].length,
      wide: [...document.querySelectorAll<HTMLElement>("body *")]
        .filter((el) => {
          const r = el.getBoundingClientRect();
          return r.width > 0 && r.right > width + 1 && getComputedStyle(el).position !== "fixed";
        })
        .slice(0, 5)
        .map((el) => `${el.tagName.toLowerCase()}.${el.className}`),
    }), size.width);
    const dynamic = ["map", "live", "replay", "classify", "fuse", "fallback", "windows", "identity", "generations", "formats", "explain"];
    // The live demo: the engine starts and answers; on the desktop pass, the model loads too.
    if (path === "/") {
      const engine = await page
        // Not pending: the rows are the engine's own drawing, not the build's unseen first answer.
        .waitForSelector("#fig-live [data-worker].ready:not([data-pending])", { timeout: 30000 })
        .then(() => page.locator('#fig-live [data-col="lexical"] li[data-id]').count())
        .catch(() => -1);
      if (engine <= 0) problems.push(`${size.name} /: the live engine did not start or returned nothing`);
      if (size.name === "desktop" && engine > 0) {
        await page.locator("#fig-live [data-load]").click();
        const meaning = await page
          .waitForSelector("#fig-live .live-cols.meaning", { timeout: 60000 })
          .then(() => page.locator('#fig-live [data-col="semantic"] li[data-id]').count())
          .catch(() => -1);
        if (meaning <= 0) problems.push("desktop /: the meaning model did not load or returned nothing");
      }
    }
    const notStarted = report.waiting.filter((f) => dynamic.includes(f!));
    if (report.overflow > 0) problems.push(`${size.name} ${path}: scrolls sideways by ${report.overflow}px (${report.wide.join(", ")})`);
    if (notStarted.length) problems.push(`${size.name} ${path}: figures not started: ${notStarted.join(", ")}`);
    if (report.broken) problems.push(`${size.name} ${path}: ${report.broken} figure(s) failed`);
    if (shots) {
      const dir = join(shots, size.name);
      mkdirSync(dir, { recursive: true });
      const name = path === "/" ? "home" : path.replaceAll("/", "");
      await page.evaluate(() => window.scrollTo(0, 0));
      await page.waitForTimeout(200);
      const total = await page.evaluate(() => document.documentElement.scrollHeight);
      const step = size.height;
      const limit = path === "/docs/" ? 3 : 40;
      for (let i = 0, y = 0; y < total && i < limit; i++, y += step) {
        await page.evaluate((top) => window.scrollTo(0, top), y);
        await page.waitForTimeout(260);
        await page.screenshot({ path: join(dir, `${name}-${String(i).padStart(2, "0")}.png`) });
      }
    }
    await page.close();
  }
  await context.close();
}
await browser.close();
server.stop();
if (problems.length) {
  console.error(problems.join("\n"));
  process.exit(1);
}
console.log(`Smoke test passed at ${sizes.map((s) => s.width).join(", ")} px.`);
