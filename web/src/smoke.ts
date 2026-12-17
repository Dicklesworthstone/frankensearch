/**
 * Loads the built site in headless Chrome at desktop and phone sizes and fails on console errors,
 * sideways scrolling, or a figure that didn't start. `bun src/smoke.ts [screenshot-dir]` also saves
 * full-page screenshots, cut into screen-height slices.
 */
import { mkdirSync } from "node:fs";
import { join, resolve } from "node:path";
import { chromium, type Page } from "playwright-core";
import { HERO_ONE } from "./client/examples";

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
// Use CHROME_CHANNEL=chromium on hosts with Playwright's pinned browser.
const browser = await chromium.launch({ channel: process.env.CHROME_CHANNEL ?? "chrome" });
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
    // What the page's live regions say, region by region, unless the region is busy (a screen reader waits then).
    // Counted from the start, so a figure that speaks as it mounts, unasked, is caught too.
    await page.addInitScript(() => {
      const said: Record<string, number> = ((window as unknown as { said: Record<string, number> }).said = {});
      addEventListener("DOMContentLoaded", () => {
        for (const el of document.querySelectorAll("[aria-live]:not([aria-live=off]), [role=status]")) {
          const name = el.closest("[data-fig]")?.getAttribute("data-fig") + " " + (el.getAttribute("class") ?? "");
          new MutationObserver(() => {
            if (!el.closest("[aria-busy=true]")) said[name] = (said[name] ?? 0) + 1;
          }).observe(el, { childList: true, characterData: true, subtree: true });
        }
      });
    });
    const spoken = () => page.evaluate(() => ({ ...(window as unknown as { said: Record<string, number> }).said }));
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
      // The precision figure's question box, beside its load button: room for a question, not a few letters.
      precisionBox: document.querySelector("#fig-precision input[data-q]")?.getBoundingClientRect().width ?? null,
      wide: [...document.querySelectorAll<HTMLElement>("body *")]
        .filter((el) => {
          const r = el.getBoundingClientRect();
          return r.width > 0 && r.right > width + 1 && getComputedStyle(el).position !== "fixed";
        })
        .slice(0, 5)
        .map((el) => `${el.tagName.toLowerCase()}.${el.className}`),
    }), size.width);
    const dynamic = ["map", "live", "replay", "classify", "fuse", "windows", "precision", "identity", "generations", "formats", "explain"];
    // The live demo: the engine starts and answers; on the desktop pass, the model loads too.
    if (path === "/") {
      const engine = await page
        // Not pending: the rows are the engine's own drawing, not the build's unseen first answer.
        .waitForSelector("#fig-live [data-worker].ready:not([data-pending])", { timeout: 30000 })
        .then(() => page.locator('#fig-live [data-col="lexical"] li[data-id]').count())
        .catch(() => -1);
      if (engine <= 0) problems.push(`${size.name} /: the live engine did not start or returned nothing`);
      if (size.name === "desktop" && engine > 0) {
        // The engine has merged the fusion figure's lists again as it mounted, unasked: its live readout said nothing.
        const readout = (await spoken())["fuse readout"];
        if (readout) problems.push(`desktop /: the fusion figure's readout spoke ${readout} time(s) before K moved`);
        const before = await spoken();
        await page.locator("#fig-live [data-load]").click();
        const meaning = await page
          .waitForSelector("#fig-live .live-cols.meaning", { timeout: 60000 })
          .then(() => page.locator('#fig-live [data-col="semantic"] li[data-id]').count())
          .catch(() => -1);
        if (meaning <= 0) problems.push("desktop /: the meaning model did not load or returned nothing");
        // The other figures share that engine and that model: each now answers from this browser. (The precision
        // figure's "Indexing … in your browser" is not an answer.)
        for (const [fig, sel, answer] of [
          ["fuse", "#fig-fuse [data-by] .now", /in your browser/],
          ["identity", "#fig-identity [data-by] .now", /in your browser/],
          ["precision", "#fig-precision [data-state] .now", /^Ranked .* in your browser/],
        ] as const) {
          const answered = await page
            .waitForFunction(([s, a]) => new RegExp(a).test(document.querySelector(s)?.textContent ?? ""), [sel, answer.source] as const, { timeout: 30000 })
            .then(() => true)
            .catch(() => false);
          if (!answered) problems.push(`desktop /: the ${fig} figure did not answer from the page's engine`);
        }
        // The model's download (31 MB, in some hundreds of pieces) is told once in each live region, when it ends: not
        // piece by piece.
        const after = await spoken();
        for (const [region, n] of Object.entries(after))
          if (n - (before[region] ?? 0) > 6) problems.push(`desktop /: the "${region}" live region spoke ${n - (before[region] ?? 0)} times while the model loaded`);
      }
    }
    const notStarted = report.waiting.filter((f) => dynamic.includes(f!));
    if (report.overflow > 0) problems.push(`${size.name} ${path}: scrolls sideways by ${report.overflow}px (${report.wide.join(", ")})`);
    if (notStarted.length) problems.push(`${size.name} ${path}: figures not started: ${notStarted.join(", ")}`);
    if (report.broken) problems.push(`${size.name} ${path}: ${report.broken} figure(s) failed`);
    if (report.precisionBox !== null && report.precisionBox < 100) problems.push(`${size.name} ${path}: the precision figure's question box is ${Math.round(report.precisionBox)} px wide`);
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

/* ---------- The hero's own question ---------- */
// On a phone, the first screen fetches nothing for the engine; a question typed in the hero's console starts it, is
// answered in the browser and lights files on the map; Escape goes back to the replays. On a desktop too.
for (const size of [sizes[2]!, sizes[0]!]) {
  const context = await browser.newContext({
    viewport: { width: size.width, height: size.height },
    deviceScaleFactor: size.mobile ? 2 : 1,
    isMobile: size.mobile,
    hasTouch: size.mobile,
  });
  const page = await context.newPage();
  const said = (what: string) => problems.push(`hero ${size.name}: ${what}`);
  page.on("pageerror", (e) => said(e.message));
  const engine: string[] = [];
  page.on("request", (r) => /\.wasm$|\/assets\/(engine|corpus)-/.test(r.url()) && engine.push(r.url()));
  await page.goto(base + "/", { waitUntil: "networkidle" });
  await page.waitForTimeout(1500);
  if (size.mobile && engine.length) said(`the first screen fetched ${engine.join(", ")}`);
  const hero = page.locator(".hero");
  const box = hero.locator("[data-ask]");
  await box.click();
  await box.pressSequentially("stop work when the caller cancels", { delay: 20 });
  const lit = await page
    .waitForFunction(() => document.querySelector(".hero")?.getAttribute("data-phase") === "live" && document.querySelectorAll(".hero .labels .tag").length > 0, null, { timeout: 30000 })
    .then(() => true)
    .catch(() => false);
  if (!lit) said(`a typed question lit no files ("${await hero.locator('[data-tally="moved"]').innerText()}")`);
  else if (!/in your browser/.test(await hero.locator('[data-tally="moved"]').innerText())) said("the answer does not say it ran in the browser");
  if (lit && !(await hero.locator("[data-add-meaning]").isVisible())) said("the console does not offer to add meaning");
  // One result is "1 result" (src/live.test.ts holds that this question has exactly one before the model).
  await box.fill(HERO_ONE);
  const tally = () => hero.locator(".tally").evaluate((el) => el.textContent!.replace(/\s+/g, " ").trim());
  const one = await page
    .waitForFunction(() => document.querySelector('.hero [data-tally="results"]')?.textContent === "1", null, { timeout: 10000 })
    .then(tally)
    .catch(tally);
  if (!/^1 result (?!s)/.test(one)) said(`a question with one answer reads "${one}"`);
  await box.press("Escape");
  const back = await page
    .waitForFunction(() => document.querySelector(".hero")?.getAttribute("data-phase") !== "live" && !!document.querySelector('.hero [data-seg="query"] [aria-pressed="true"]'), null, { timeout: 10000 })
    .then(() => true)
    .catch(() => false);
  if (!back) said("Escape did not go back to the replays");
  // Back at the replays, the console says what a replay found, not what the reader's question did.
  else {
    const now = `${await tally()} | ${(await hero.locator(".tallykeys b").allInnerTexts()).join(" ")}`;
    if (/browser|question|engine|meaning|Nothing|…|–/.test(now)) said(`back at the replays, the console still reads "${now}"`);
  }
  await context.close();
}

/* ---------- The live demo when something fails, or arrives out of order ---------- */
{
  const context = await browser.newContext({ viewport: { width: 1440, height: 900 } });
  const engineLine = '#fig-live [data-msg="engine"]';
  const open = async (route?: (page: Page) => Promise<unknown>) => {
    const page = await context.newPage();
    page.on("pageerror", (e) => problems.push(`live demo: ${e.message}`));
    await route?.(page);
    await page.goto(base + "/", { waitUntil: "load" });
    await page.evaluate(() => document.querySelector("#fig-live")!.scrollIntoView());
    return page;
  };
  const said = (page: Page) => page.locator(engineLine).innerText();

  // The worker's script does not load: the demo says the engine did not start, in whichever collection is open.
  let page = await open((p) => p.route(/\/assets\/engine-[^/]+\.js$/, (r) => r.fulfill({ status: 404, body: "" })));
  if (!(await page.waitForSelector('#fig-live [data-stage="engine"].bad', { timeout: 15000 }).catch(() => null)))
    problems.push(`live demo: a worker that did not load left "${await said(page)}"`);
  await page.locator('#fig-live [data-seg="collection"] [data-v="std"]').click();
  if (!/did not start/.test(await said(page))) problems.push(`live demo: after a failed start, the standard library says "${await said(page)}"`);
  // A file picked then is not read, and the demo says so instead of reading it forever.
  await page.locator('#fig-live [data-seg="collection"] [data-v="files"]').click();
  await page.setInputFiles('#fig-live [data-pick-input="files"]', [{ name: "notes.md", mimeType: "text/markdown", buffer: Buffer.from("The lighthouse keeper logs every ship.") }]);
  if (!(await page.waitForFunction((sel) => /did not load/.test(document.querySelector(sel)!.textContent!), engineLine, { timeout: 10000 }).catch(() => null)))
    problems.push(`live demo: a file picked after a failed start left "${await said(page)}"`);
  await page.close();

  // The engine's WebAssembly does not load: the model, asked for after that, fails at once instead of downloading
  // in full first.
  page = await open((p) => p.route(/\/assets\/engine-[^/]+\.wasm$/, (r) => r.fulfill({ status: 404, body: "" })));
  const fetched: string[] = [];
  page.on("request", (r) => /\/models\//.test(r.url()) && fetched.push(r.url()));
  await page.waitForSelector('#fig-live [data-stage="engine"].bad', { timeout: 15000 }).catch(() => null);
  await page.locator("#fig-precision").scrollIntoViewIfNeeded();
  await page.waitForSelector("#fig-precision[data-ready]", { timeout: 15000 });
  await page.locator("#fig-precision [data-load]").click();
  const refused = await page
    .waitForFunction(() => /did not run/.test(document.querySelector("#fig-precision [data-state] .now")!.textContent!), null, { timeout: 15000 })
    .then(() => true)
    .catch(() => false);
  if (!refused || fetched.length) problems.push(`live demo: with no engine, the model ${refused ? "failed" : "did not fail"} after fetching ${fetched.length} file(s)`);
  await page.close();

  // The model arrives before the engine has started (a cached model, a new engine): it waits for the engine.
  page = await open((p) =>
    p.route(/\/assets\/engine-[^/]+\.wasm$/, async (r) => {
      await Bun.sleep(2500);
      await r.continue();
    }),
  );
  await page.locator("#fig-live [data-load]").click();
  const meaning = await page
    .waitForSelector('#fig-live .live-cols.meaning [data-col="semantic"] li[data-id]', { timeout: 60000 })
    .then(() => true)
    .catch(() => false);
  if (!meaning) problems.push(`live demo: the model, loaded before the engine started, said "${await page.locator('#fig-live [data-msg="model"]').innerText()}"`);

  // The reader's files: read, then a second pick with nothing readable in it says so where it can be seen.
  const pickFiles = (files: { name: string; buffer: Buffer }[]) =>
    page.setInputFiles('#fig-live [data-pick-input="files"]', files.map((f) => ({ ...f, mimeType: "application/octet-stream" })));
  await page.locator('#fig-live [data-seg="collection"] [data-v="files"]').click();
  await pickFiles([{ name: "notes.md", buffer: Buffer.from("The lighthouse keeper logs every passing ship in a red ledger.") }]);
  await page.waitForFunction((sel) => /indexed by Quill/.test(document.querySelector(sel)!.textContent!), engineLine, { timeout: 15000 }).catch(() => null);
  await pickFiles([{ name: "picture.png", buffer: Buffer.from([0x89, 0x50, 0x4e, 0x47, 0, 0, 0, 13]) }]);
  await page.waitForFunction((sel) => !/^Reading/.test(document.querySelector(sel)!.textContent!), engineLine, { timeout: 15000 }).catch(() => null);
  if (!/could be read as text/.test(await said(page))) problems.push(`live demo: a pick with nothing readable left "${await said(page)}"`);
  await page.locator("#fig-live [data-input]").fill("lighthouse");
  if (!(await page.waitForSelector('#fig-live [data-col="fused"] li[data-id]', { timeout: 15000 }).catch(() => null)))
    problems.push("live demo: the files read first were no longer searchable");
  await page.close();

  // The precision figure, with the model in and the standard library still on its way: a question asked then waits
  // for the library, and the figure does not ask for the model it has just loaded.
  page = await open((p) =>
    p.route(/\/assets\/std-[^/]+\.json$/, async (r) => {
      await Bun.sleep(3000);
      await r.continue();
    }),
  );
  await page.locator("#fig-precision").scrollIntoViewIfNeeded();
  await page.waitForSelector("#fig-precision[data-ready]", { timeout: 15000 });
  await page.locator("#fig-precision [data-load]").click();
  await page.waitForSelector("#fig-precision [data-load][hidden]", { state: "attached", timeout: 60000 });
  await page.locator("#fig-precision input[data-q]").fill("sort a list by one field");
  await page.waitForTimeout(300);
  const precision = await page.locator("#fig-precision [data-state] .now").innerText();
  if (!/^Indexing/.test(precision)) problems.push(`precision: a question asked while the library was indexed read "${precision}"`);
  const ranked = await page
    .waitForFunction(() => /^Ranked/.test(document.querySelector("#fig-precision [data-state] .now")!.textContent!) && document.querySelector("#fig-precision [data-asked]")!.textContent === "sort a list by one field", null, { timeout: 30000 })
    .then(() => true)
    .catch(() => false);
  if (!ranked) problems.push("precision: the question asked while the library was indexed was not ranked once it was");
  await context.close();
}
await browser.close();
server.stop();
if (problems.length) {
  console.error(problems.join("\n"));
  process.exit(1);
}
console.log(`Smoke test passed at ${sizes.map((s) => s.width).join(", ")} px.`);
