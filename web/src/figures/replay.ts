/**
 * The result list of a recorded fsfs search, played back. The Initial ranking lands, then the Refined
 * one reorders it, each at the time fsfs delivered it (slowed down so the reorder can be followed).
 */
import { key, row, SLOW, terms, type Recorded } from "../hits";
import data from "../recorded/searches.json";
import { $, $$, calm, fmt, segment, visible } from "./lib";

const queries = data.queries as Recorded[];

export default function mount(root: HTMLElement) {
  const list = $("ol.hits", root);
  const text = $(".q-text", root);
  const track = $(".track", root);
  const fill = $(".track .fill", root);
  const clock = $("[data-clock]", root);
  const status = $("[data-status]", root);
  const again = $<HTMLButtonElement>("[data-again]", root);
  const ticks = { initial: $(".tick.initial", root), refined: $(".tick.refined", root) };
  // The search the page drew first is the one that plays first.
  const first = $("[data-seg='query'] [aria-pressed='true']", root)?.dataset.v ?? "0";
  let current = queries[Number(first)]!;
  let run = 0;
  let playing = false;

  const scale = (q: Recorded) => q.ms.refined * 1.25;
  function place(q: Recorded) {
    const end = scale(q);
    ticks.initial.style.left = `${(q.ms.initial / end) * 100}%`;
    ticks.refined.style.left = `${(q.ms.refined / end) * 100}%`;
    $("b", ticks.initial).textContent = `${fmt(q.ms.initial)} ms`;
    $("b", ticks.refined).textContent = `${fmt(q.ms.refined)} ms`;
  }

  /** `late`: how long ago this ranking landed, when a replay catches up after the figure was out of view. */
  function draw(hits: Recorded["initial"], words: string[], before?: Map<string, number>, late = 0) {
    const old = new Map($$("li.hit", list).map((li) => [li.dataset.key!, li]));
    const first = new Map([...old].map(([k, li]) => [k, li.getBoundingClientRect().top]));
    const rows = hits.map((h, i) => {
      const k = key(h);
      let li = old.get(k);
      if (!li) {
        const t = document.createElement("template");
        t.innerHTML = row(h, i + 1, words);
        li = t.content.firstElementChild as HTMLElement;
        if (before) li.classList.add("entered");
        // Drawn late, a newcomer is as far into its highlight as it would have been.
        if (before && late) li.style.animationDelay = `${-late}ms`;
      }
      $(".rk", li).textContent = String(i + 1);
      const mv = $("[data-mv]", li);
      const was = before?.get(k);
      mv.className = "mv";
      mv.textContent = "";
      if (before && was === undefined) {
        mv.textContent = "new";
        mv.classList.add("new");
      } else if (before && was !== undefined && was > i) {
        // Promotions only: a file pushed down by a newcomer hasn't been judged worse.
        mv.textContent = `↑${was - i}`;
        mv.classList.add("up");
      }
      return li;
    });
    list.replaceChildren(...rows);
    if (calm()) return;
    for (const li of rows) {
      const from = first.get(li.dataset.key!);
      if (from === undefined) continue;
      const dy = from - li.getBoundingClientRect().top;
      if (Math.abs(dy) < 1) continue;
      li.animate([{ transform: `translateY(${dy}px)` }, { transform: "none" }], {
        duration: 620,
        easing: "cubic-bezier(.2,.8,.2,1)",
        delay: -late,
      });
    }
  }

  async function play(q: Recorded) {
    const mine = ++run;
    playing = true;
    root.dataset.phase = "waiting";
    current = q;
    text.textContent = q.q;
    place(q);
    const words = terms(q.q);
    list.replaceChildren();
    status.textContent = `Searching for “${q.q}”`;
    const end = scale(q);
    const quick = calm();
    const start = performance.now();
    let stage = 0;
    await new Promise<void>((done) => {
      // Far from the view the replay stops drawing (see `far` below). Its first frame back (`caught`) lands
      // the rankings that came due meanwhile, each dated to when it would have been drawn.
      const frame = (now: number, caught = false) => {
        if (mine !== run) return done();
        if (far) return void (parked = () => frame(performance.now(), true));
        const ms = quick ? end : Math.min(end, (now - start) / SLOW);
        fill.style.transform = `scaleX(${ms / end})`;
        clock.textContent = `${fmt(Math.min(ms, q.ms.refined), 1)} ms`;
        if (stage === 0 && ms >= q.ms.initial) {
          stage = 1;
          root.dataset.phase = "initial";
          draw(q.initial, words);
          status.textContent = `Initial: ${q.initial.length} results at ${fmt(q.ms.initial)} ms`;
        }
        if (stage === 1 && ms >= q.ms.refined) {
          stage = 2;
          root.dataset.phase = "refined";
          const before = new Map(q.initial.map((h, i) => [key(h), i]));
          draw(q.refined, words, before, caught ? Math.max(0, now - start - (quick ? 0 : q.ms.refined * SLOW)) : 0);
          const up = q.refined.filter((h, i) => (before.get(key(h)) ?? Infinity) > i).length;
          status.textContent = up
            ? `Refined at ${fmt(q.ms.refined)} ms: ${up} result${up === 1 ? "" : "s"} promoted or new`
            : `Refined at ${fmt(q.ms.refined)} ms: the order held`;
        }
        if (ms >= end) return done();
        requestAnimationFrame(frame);
      };
      requestAnimationFrame(frame);
    });
    if (mine === run) playing = false;
  }

  // A replay running when the reader moves on stops a screen away from the view, and catches up when the
  // figure comes back that close: before it can be seen, so the reader finds it where it would have been.
  let far = false;
  let parked: (() => void) | null = null;
  visible(
    root,
    (near) => {
      far = !near;
      if (far || !parked) return;
      const resume = parked;
      parked = null;
      resume();
    },
    "100% 0px",
  );
  const choose = segment(root, "query", (v) => void play(queries[Number(v)]!));
  again.addEventListener("click", () => void play(current));
  track.setAttribute("aria-hidden", "true");
  // Plays once, the first time the figure is on screen.
  let started = false;
  const io = visible(root, (shown) => {
    if (!shown || started) return;
    started = true;
    io.disconnect();
    if (!playing) choose(first);
  });
}
