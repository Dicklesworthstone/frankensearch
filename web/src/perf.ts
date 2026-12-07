/**
 * Measures how smooth the built site is, so a change can be judged by numbers rather than by eye.
 *
 *   bun run build && bun src/perf.ts [runs=3] [report.json] [--trace dir] [--site dir] [--net fast4g|slow4g]
 *
 * Two profiles: a desktop (1440×900) as is, and a phone (390×844, 3×) with the CPU throttled 4×.
 * Each run measures, in order:
 *   load    FCP, LCP, cumulative layout shift, total blocking time, long tasks
 *   idle    the hero map on screen for 3 s: frame intervals and main-thread busy time
 *   scroll  the whole home page under wheel input: frame intervals, long animation frames and
 *           the scripts behind them, and main-thread time by kind (script, layout, style)
 *   live    the live demo: keystroke to results drawn, over the example queries
 *   docs    the manual scrolled the same way
 *   hero    the hero console's own question, in a fresh page: focus to the first answer lit (the engine starts on that
 *           focus on a phone), the last keystroke to its answer lit, then keystroke to lit with the engine warm
 * Frame intervals come from requestAnimationFrame, so they show the main thread's frames: a long
 * interval is a frame the page could not produce on time. With --trace, the first run of each profile
 * also writes a Chrome trace of the home-page scroll for paint and raster attribution.
 */
import { mkdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { brotliCompressSync, constants } from "node:zlib";
import { chromium, type CDPSession, type Page } from "playwright-core";

const root = resolve(import.meta.dir, "..");
const args = process.argv.slice(2);
const flag = (name: string) => (args.includes(name) ? args[args.indexOf(name) + 1] : undefined);
// --site <dir> measures another build (say, a copy of out/ taken before a change), so two builds can be
// measured turn about in the same minutes: on a busy machine, runs taken at different times don't compare.
const out = resolve(flag("--site") ?? join(root, "out"));
const runs = Number(args.find((a) => /^\d+$/.test(a)) ?? 3);
const report = args.find((a) => a.endsWith(".json"));
const traceDir = flag("--trace");
// For attribution: --profile phone runs one profile; --quick stops after the home-page scroll;
// --css adds a stylesheet before the page's own scripts run (to switch one effect off at a time).
const only = flag("--profile");
const quick = args.includes("--quick");
const extraCss = flag("--css");
// --net fast4g|slow4g throttles the network as DevTools' presets do (latency per request, shared bandwidth), and the
// server then sends text, scripts, JSON and the engine's wasm brotli-compressed at the quality frankensearch.com's host
// uses (sizes within 1% of production's), so the bytes on the wire are the real ones. Localhost otherwise: HTTP/1.1,
// six connections, no server-side priorities.
const NETS = {
  fast4g: { latency: 60 * 2.75, downloadThroughput: (9e6 / 8) * 0.9, uploadThroughput: (1.5e6 / 8) * 0.9 },
  slow4g: { latency: 150 * 3.75, downloadThroughput: (1.6e6 / 8) * 0.9, uploadThroughput: (750e3 / 8) * 0.9 },
} as const;
const net = flag("--net") as keyof typeof NETS | undefined;
if (net && !NETS[net]) throw new Error(`--net ${net}: fast4g or slow4g`);
const compressed = new Map<string, Uint8Array<ArrayBuffer>>();
const brotli = (path: string) => {
  let body = compressed.get(path);
  if (!body) compressed.set(path, (body = new Uint8Array(brotliCompressSync(readFileSync(path), { params: { [constants.BROTLI_PARAM_QUALITY]: 4 } }))));
  return body;
};

const server = Bun.serve({
  port: 0,
  fetch(req) {
    let path = join(out, decodeURIComponent(new URL(req.url).pathname));
    if (statSync(path, { throwIfNoEntry: false })?.isDirectory()) path = join(path, "index.html");
    const found = statSync(path, { throwIfNoEntry: false })?.isFile();
    if (!found) path = join(out, "404.html");
    const file = Bun.file(path);
    if (net && /^(text\/|application\/(json|wasm|javascript)|image\/svg)/.test(file.type) && /\bbr\b/.test(req.headers.get("accept-encoding") ?? ""))
      return new Response(brotli(path), { status: found ? 200 : 404, headers: { "content-type": file.type, "content-encoding": "br" } });
    return new Response(file, { status: found ? 200 : 404 });
  },
});
const base = `http://localhost:${server.port}`;
const browser = await chromium.launch({ channel: "chrome", args: ["--use-gl=angle", "--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist"] });

const PROFILES = [
  { name: "desktop", width: 1440, height: 900, scale: 1, mobile: false, cpu: 1 },
  { name: "phone", width: 390, height: 844, scale: 3, mobile: true, cpu: 4 },
] as const;

/** Observers installed before any of the page's own scripts run. */
function observe() {
  const w = window as any;
  w.__perf = { shifts: [], longtasks: [], loafs: [], lcp: 0, fcp: 0 };
  const watch = (type: string, f: (e: any) => void, extra = {}) => {
    try {
      new PerformanceObserver((l) => l.getEntries().forEach(f)).observe({ type, buffered: true, ...extra });
    } catch {}
  };
  watch("layout-shift", (e) => {
    if (!e.hadRecentInput)
      w.__perf.shifts.push({ t: e.startTime, v: e.value, sources: (e.sources ?? []).map((s: any) => (s.node ? `${s.node.nodeName}.${String(s.node.className ?? "").slice(0, 40)}` : "?")) });
  });
  watch("longtask", (e) => w.__perf.longtasks.push({ t: e.startTime, d: e.duration }));
  watch("largest-contentful-paint", (e) => (w.__perf.lcp = e.startTime));
  watch("paint", (e) => e.name === "first-contentful-paint" && (w.__perf.fcp = e.startTime));
  watch("long-animation-frame", (e) =>
    w.__perf.loafs.push({
      t: e.startTime,
      d: e.duration,
      blocking: e.blockingDuration,
      render: e.renderStart ? e.startTime + e.duration - e.renderStart : 0,
      style: e.styleAndLayoutStart ? e.startTime + e.duration - e.styleAndLayoutStart : 0,
      scripts: (e.scripts ?? []).map((s: any) => ({ src: String(s.sourceURL ?? "").replace(/^.*\//, ""), fn: s.sourceFunctionName || s.invoker, d: s.duration, layout: s.forcedStyleAndLayoutDuration })),
    }),
  );
}

/**
 * Records requestAnimationFrame timestamps until stopped. Each recording has its own number: the last
 * callback of a stopped recording can still be pending when the next one starts, and with a shared flag
 * it would carry on beside the new one, logging every frame twice.
 */
const startFrames = (page: Page) =>
  page.evaluate(() => {
    const w = window as any;
    w.__frames = [];
    const mine = (w.__recording = (w.__recording ?? 0) + 1);
    const tick = (t: number) => {
      if (w.__recording !== mine) return;
      w.__frames.push(t);
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  });
const stopFrames = (page: Page) =>
  page.evaluate(() => {
    const w = window as any;
    w.__recording++;
    const f: number[] = w.__frames;
    return f.slice(1).map((t, i) => t - f[i]!);
  });

const metrics = async (cdp: CDPSession) =>
  Object.fromEntries(((await cdp.send("Performance.getMetrics")).metrics as { name: string; value: number }[]).map((m) => [m.name, m.value]));
const busy = (a: Record<string, number>, b: Record<string, number>) => ({
  task: (b.TaskDuration! - a.TaskDuration!) * 1e3,
  script: (b.ScriptDuration! - a.ScriptDuration!) * 1e3,
  layout: (b.LayoutDuration! - a.LayoutDuration!) * 1e3,
  style: (b.RecalcStyleDuration! - a.RecalcStyleDuration!) * 1e3,
  // Counts of work, unlike durations, hardly move when other processes load the machine.
  layouts: b.LayoutCount! - a.LayoutCount!,
  recalcs: b.RecalcStyleCount! - a.RecalcStyleCount!,
});

/** Wheels from the top of the page to the bottom at a brisk, steady reading pace. */
async function wheel(page: Page, step: number) {
  const total = await page.evaluate(() => document.documentElement.scrollHeight - innerHeight);
  await page.mouse.move(200, 300);
  for (let y = 0; y < total; y += step) {
    await page.mouse.wheel(0, step);
    await page.waitForTimeout(16);
  }
  await page.waitForTimeout(400);
}

type Run = Record<string, any>;
async function measure(profile: (typeof PROFILES)[number], trace: boolean): Promise<Run> {
  const context = await browser.newContext({
    viewport: { width: profile.width, height: profile.height },
    deviceScaleFactor: profile.scale,
    isMobile: profile.mobile,
    hasTouch: profile.mobile,
    reducedMotion: "no-preference",
  });
  await context.addInitScript(observe);
  if (extraCss)
    await context.addInitScript((css: string) => {
      document.addEventListener("DOMContentLoaded", () => document.head.append(Object.assign(document.createElement("style"), { textContent: css })));
    }, extraCss);
  const page = await context.newPage();
  const cdp = await context.newCDPSession(page);
  await cdp.send("Performance.enable");
  if (profile.cpu > 1) await cdp.send("Emulation.setCPUThrottlingRate", { rate: profile.cpu });
  if (net) {
    await cdp.send("Network.enable");
    await cdp.send("Network.emulateNetworkConditions", { offline: false, ...NETS[net] });
  }
  const run: Run = {};

  // Load.
  await page.goto(base + "/", { waitUntil: "load" });
  await page.waitForTimeout(3000);
  const load = await page.evaluate(() => (window as any).__perf);
  run.load = {
    fcp: load.fcp,
    lcp: load.lcp,
    cls: load.shifts.reduce((n: number, s: any) => n + s.v, 0),
    shifts: load.shifts,
    tbt: load.longtasks.reduce((n: number, l: any) => n + Math.max(0, l.d - 50), 0),
    longtasks: load.longtasks.length,
  };

  // The hero at rest.
  let m0 = await metrics(cdp);
  await startFrames(page);
  await page.waitForTimeout(3000);
  run.idle = { frames: await stopFrames(page), busy: busy(m0, await metrics(cdp)), seconds: 3 };

  // Scroll the home page.
  await page.evaluate(() => {
    (window as any).__perf.loafs = [];
    (window as any).__perf.longtasks = [];
  });
  if (trace)
    await cdp.send("Tracing.start", {
      traceConfig: { includedCategories: ["devtools.timeline", "disabled-by-default-devtools.timeline", "disabled-by-default-devtools.timeline.frame", "v8.execute", "blink", "cc", "gpu"] },
      transferMode: "ReturnAsStream",
    });
  m0 = await metrics(cdp);
  await startFrames(page);
  const started = Date.now();
  await wheel(page, profile.mobile ? 90 : 120);
  const scrollFrames = await stopFrames(page);
  const scrolled = await page.evaluate(() => ({ loafs: (window as any).__perf.loafs, longtasks: (window as any).__perf.longtasks, shifts: (window as any).__perf.shifts }));
  run.scroll = { frames: scrollFrames, busy: busy(m0, await metrics(cdp)), seconds: (Date.now() - started) / 1000, loafs: scrolled.loafs, longtasks: scrolled.longtasks, shiftsAfterLoad: scrolled.shifts.slice(load.shifts.length) };
  if (trace && traceDir) {
    const done = new Promise<string>((resolve) => cdp.once("Tracing.tracingComplete", (e: any) => resolve(e.stream)));
    await cdp.send("Tracing.end");
    const stream = await done;
    let data = "";
    for (;;) {
      const chunk = (await cdp.send("IO.read", { handle: stream })) as { data: string; eof: boolean };
      data += chunk.data;
      if (chunk.eof) break;
    }
    mkdirSync(traceDir, { recursive: true });
    writeFileSync(join(traceDir, `scroll-${profile.name}.json`), data);
  }

  if (quick) {
    await context.close();
    return run;
  }

  // The live demo: keystroke to results drawn.
  await page.evaluate(() => document.getElementById("live")!.scrollIntoView());
  await page.waitForSelector("#fig-live [data-worker].ready", { timeout: 60000 });
  const latencies: number[] = [];
  for (const q of ["stop work when the caller cancels", "recover after a crash", "rrf_fuse"]) {
    await page.locator("#fig-live [data-input]").fill("");
    await page.waitForTimeout(200);
    await page.evaluate(() => {
      const w = window as any;
      const list = document.querySelector('#fig-live [data-col="fused"]')!;
      w.__typed = [];
      w.__drawn = [];
      document.querySelector("#fig-live [data-input]")!.addEventListener("input", () => w.__typed.push(performance.now()), { capture: true });
      new MutationObserver(() => w.__drawn.push(performance.now())).observe(list, { childList: true });
    });
    await page.locator("#fig-live [data-input]").pressSequentially(q, { delay: 35 });
    await page.waitForTimeout(600);
    const { typed, drawn } = await page.evaluate(() => ({ typed: (window as any).__typed as number[], drawn: (window as any).__drawn as number[] }));
    // The last keystroke to the last drawing: what a reader waits for when they stop typing.
    if (typed.length && drawn.length) latencies.push(drawn.at(-1)! - typed.at(-1)!);
  }
  run.live = { keystrokeToResults: latencies };

  // The manual (below), then the hero's own question in a fresh page.
  await page.goto(base + "/docs/", { waitUntil: "load" });
  await page.waitForTimeout(1500);
  const docsLoad = await page.evaluate(() => (window as any).__perf);
  m0 = await metrics(cdp);
  await startFrames(page);
  const docsStarted = Date.now();
  await wheel(page, profile.mobile ? 90 : 120);
  run.docs = {
    lcp: docsLoad.lcp,
    cls: docsLoad.shifts.reduce((n: number, s: any) => n + s.v, 0),
    frames: await stopFrames(page),
    busy: busy(m0, await metrics(cdp)),
    seconds: (Date.now() - docsStarted) / 1000,
  };

  // The hero's own question, in a page of its own so that nothing before it has started the engine (on a phone; a
  // desktop's live demo starts it as the page loads). The console lights an answer's files by setting
  // data-phase="live" on the hero, once per answer: that is "lit" here, as the fused list's mutation is "drawn" above.
  await page.goto(base + "/", { waitUntil: "load" });
  await page.waitForTimeout(2500);
  // Builds from before the console took questions (content round 4) have no box: no hero phase for them, so they can
  // still be measured against today's for the other phases.
  if (!(await page.locator("#hero-ask").count())) {
    await context.close();
    return run;
  }
  await page.evaluate(() => {
    const w = window as any;
    w.__hero = { focus: 0, typed: [], lit: [] };
    const box = document.getElementById("hero-ask")!;
    box.addEventListener("focus", () => (w.__hero.focus ||= performance.now()));
    box.addEventListener("input", () => w.__hero.typed.push(performance.now()), { capture: true });
    const hero = document.querySelector(".hero")!;
    new MutationObserver(() => hero.getAttribute("data-phase") === "live" && w.__hero.lit.push(performance.now())).observe(hero, { attributes: true, attributeFilter: ["data-phase"] });
  });
  const heroBox = page.locator("#hero-ask");
  const litAfterLastKey = () =>
    page
      .waitForFunction(() => {
        const h = (window as any).__hero;
        return h.lit.length > 0 && h.typed.length > 0 && h.lit.at(-1) > h.typed.at(-1);
      }, null, { timeout: 30000 })
      .then(() => page.waitForTimeout(400))
      .then(() => page.evaluate(() => (window as any).__hero as { focus: number; typed: number[]; lit: number[] }));
  // Cold: the box is focused and a question typed straight away.
  await heroBox.click();
  await heroBox.pressSequentially("stop work when the caller cancels", { delay: 35 });
  const cold = await litAfterLastKey();
  const heroWarm: number[] = [];
  for (const q of ["recover after a crash", "rrf_fuse", "stop work when the caller cancels"]) {
    await heroBox.fill("");
    await page.waitForTimeout(300);
    await page.evaluate(() => Object.assign((window as any).__hero, { typed: [], lit: [] }));
    await heroBox.pressSequentially(q, { delay: 35 });
    const h = await litAfterLastKey();
    heroWarm.push(h.lit.at(-1)! - h.typed.at(-1)!);
  }
  run.hero = { focusToFirstLit: cold.lit[0]! - cold.focus, coldLastKeyToLit: cold.lit.at(-1)! - cold.typed.at(-1)!, keystrokeToLit: heroWarm };
  await context.close();
  return run;
}

/** Percentiles and the share of frames that missed the 60 Hz deadline by a visible margin. */
function frameStats(intervals: number[]) {
  const s = [...intervals].sort((a, b) => a - b);
  const q = (p: number) => s[Math.min(s.length - 1, Math.floor(p * s.length))] ?? 0;
  return {
    frames: s.length,
    p50: +q(0.5).toFixed(1),
    p95: +q(0.95).toFixed(1),
    p99: +q(0.99).toFixed(1),
    max: +(s.at(-1) ?? 0).toFixed(1),
    over25: +((s.filter((x) => x > 25).length / Math.max(1, s.length)) * 100).toFixed(2),
    over50: +((s.filter((x) => x > 50).length / Math.max(1, s.length)) * 100).toFixed(2),
  };
}
const median = (xs: number[]) => {
  const s = [...xs].sort((a, b) => a - b);
  return s.length ? +s[Math.floor(s.length / 2)]!.toFixed(1) : 0;
};
const r1 = (x: number) => +x.toFixed(1);

const summary: Record<string, any> = {};
const raw: Record<string, Run[]> = {};
for (const profile of PROFILES.filter((p) => !only || p.name === only)) {
  raw[profile.name] = [];
  for (let i = 0; i < runs; i++) {
    const run = await measure(profile, i === 0 && !!traceDir);
    raw[profile.name]!.push(run);
    console.log(`${profile.name} run ${i + 1}/${runs}: lcp ${r1(run.load.lcp)} ms, cls ${run.load.cls.toFixed(4)}, scroll p95 ${frameStats(run.scroll.frames).p95} ms`);
  }
  const rs = raw[profile.name]!;
  const scripts = new Map<string, { d: number; n: number; layout: number }>();
  for (const r of rs)
    for (const loaf of r.scroll.loafs)
      for (const s of loaf.scripts) {
        const k = `${s.src} ${s.fn}`;
        const v = scripts.get(k) ?? { d: 0, n: 0, layout: 0 };
        v.d += s.d;
        v.n++;
        v.layout += s.layout ?? 0;
        scripts.set(k, v);
      }
  summary[profile.name] = {
    load: {
      fcp: median(rs.map((r) => r.load.fcp)),
      lcp: median(rs.map((r) => r.load.lcp)),
      cls: +median(rs.map((r) => r.load.cls * 1000)) / 1000,
      tbt: median(rs.map((r) => r.load.tbt)),
      longtasks: median(rs.map((r) => r.load.longtasks)),
      shiftSources: [...new Set(rs.flatMap((r) => r.load.shifts.flatMap((s: any) => s.sources)))].slice(0, 8),
    },
    idle: { ...frameStats(rs.flatMap((r) => r.idle.frames)), busyPerSecond: median(rs.map((r) => r.idle.busy.task / r.idle.seconds)), scriptPerSecond: median(rs.map((r) => r.idle.busy.script / r.idle.seconds)), layoutsPerSecond: median(rs.map((r) => r.idle.busy.layouts / r.idle.seconds)), recalcsPerSecond: median(rs.map((r) => r.idle.busy.recalcs / r.idle.seconds)) },
    scroll: {
      ...frameStats(rs.flatMap((r) => r.scroll.frames)),
      longAnimationFrames: median(rs.map((r) => r.scroll.loafs.length)),
      longTasks: median(rs.map((r) => r.scroll.longtasks.length)),
      busyPerSecond: median(rs.map((r) => r.scroll.busy.task / r.scroll.seconds)),
      scriptPerSecond: median(rs.map((r) => r.scroll.busy.script / r.scroll.seconds)),
      layoutPerSecond: median(rs.map((r) => r.scroll.busy.layout / r.scroll.seconds)),
      stylePerSecond: median(rs.map((r) => r.scroll.busy.style / r.scroll.seconds)),
      layoutsPerFrame: median(rs.map((r) => (r.scroll.busy.layouts / Math.max(1, r.scroll.frames.length)) * 10)) / 10,
      recalcsPerFrame: median(rs.map((r) => (r.scroll.busy.recalcs / Math.max(1, r.scroll.frames.length)) * 10)) / 10,
      shiftsDuringScroll: median(rs.map((r) => r.scroll.shiftsAfterLoad.length)),
      topScripts: [...scripts.entries()].sort((a, b) => b[1].d - a[1].d).slice(0, 8).map(([k, v]) => ({ script: k, totalMs: r1(v.d / rs.length), calls: Math.round(v.n / rs.length), forcedLayoutMs: r1(v.layout / rs.length) })),
    },
    ...(quick
      ? {}
      : {
          live: { keystrokeToResults: frameStats(rs.flatMap((r) => r.live.keystrokeToResults)) },
          docs: { lcp: median(rs.map((r) => r.docs.lcp)), cls: +median(rs.map((r) => r.docs.cls * 1000)) / 1000, ...frameStats(rs.flatMap((r) => r.docs.frames)), busyPerSecond: median(rs.map((r) => r.docs.busy.task / r.docs.seconds)) },
          ...(rs.every((r) => r.hero)
            ? {
                hero: {
                  focusToFirstLit: median(rs.map((r) => r.hero.focusToFirstLit)),
                  coldLastKeyToLit: median(rs.map((r) => r.hero.coldLastKeyToLit)),
                  keystrokeToLit: frameStats(rs.flatMap((r) => r.hero.keystrokeToLit)),
                },
              }
            : {}),
        }),
  };
}
await browser.close();
server.stop();
console.log(JSON.stringify(summary, null, 2));
if (report) writeFileSync(report, JSON.stringify({ summary, raw }, null, 1));
