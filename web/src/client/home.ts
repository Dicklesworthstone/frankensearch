/** The home page's behaviour: entrances, the chapter marker, and figures that load as they come near. */

type Module = { default: (root: HTMLElement) => void };
const panels = () => import("../figures/panels");
const figures: Record<string, () => Promise<Module>> = {
  map: () => import("../figures/map"),
  replay: () => import("../figures/replay"),
  live: () => import("../figures/live"),
  classify: () => import("../figures/classify"),
  fuse: () => import("../figures/fuse"),
  windows: () => import("../figures/windows"),
  identity: () => import("../figures/identity"),
  precision: () => import("../figures/precision"),
  generations: () => import("../figures/steps"),
  formats: panels,
  explain: panels,
};

async function mount(el: HTMLElement) {
  const load = figures[el.dataset.fig!];
  if (!load) return;
  try {
    (await load()).default(el);
    el.dataset.ready = "";
  } catch (error) {
    console.error(`Figure ${el.dataset.fig} did not start`, error);
    const note = document.createElement("p");
    note.className = "noscript";
    note.textContent = "This figure didn’t load. Reloading the page usually brings it back.";
    el.append(note);
  }
}

// While the page stays where it opened (the reader at the top, watching the hero), the figures and entrances far below
// the view are taken out of the two observers below that wait for them. An observer works out every target it holds in
// every frame in which anything on the page changes, and the hero map changes every frame; these can't come near
// until the page moves. The first scroll or resize puts them back from its event, which the browser fires before it
// works out that frame's intersections, so each is still reported in the frame it would have been. (They go back at
// the end of their observer's list, where they were: only the last of its targets, in page order, are taken out.)
// If the page above them shrinks instead, a gate watching the nearest of them puts them back half a screen early.
const parked: [IntersectionObserver, Element][] = [];
let settled = false;
let gate: IntersectionObserver | undefined;
// When the page last scrolled or resized before anything was parked. (A phone gets a resize as the page opens.)
let moved = -1;
const unpark = () => {
  settled = true;
  removeEventListener("scroll", onMove);
  removeEventListener("resize", onMove);
  gate?.disconnect();
  for (const [io, el] of parked.splice(0)) io.observe(el);
};
const onMove = (e: Event) => (parked.length ? unpark() : (moved = e.timeStamp));
addEventListener("scroll", onMove, { passive: true });
addEventListener("resize", onMove);
/**
 * Called with an observer's first report, which holds every target it was given (`held`), in page order. Nothing is
 * parked if the page has moved since the report was worked out: its places would be out of date.
 */
function park(io: IntersectionObserver, entries: IntersectionObserverEntry[], held: number) {
  if (settled || entries.length !== held || moved >= entries[0]!.time) return;
  // More than a screen beyond the farthest an observer here looks (900 px below the view).
  const far = innerHeight * 2 + 900;
  const from = entries.findIndex((e) => e.boundingClientRect.top > far);
  const rest = from < 0 ? [] : entries.slice(from);
  if (!rest.length || rest.some((e) => e.isIntersecting || e.boundingClientRect.top <= far)) return;
  for (const e of rest) {
    io.unobserve(e.target);
    parked.push([io, e.target]);
  }
  // Its margin reaches half a screen past the farthest the observers look; the targets start a screen past it.
  gate ??= new IntersectionObserver((entries) => entries.some((e) => e.isIntersecting) && unpark(), {
    rootMargin: `0px 0px ${Math.round(innerHeight / 2) + 900}px 0px`,
  });
  gate.observe(rest.reduce((a, b) => (b.boundingClientRect.top < a.boundingClientRect.top ? b : a)).target);
}
// Once both observers have reported, with nothing parked there is nothing left to listen for.
let reports = 2;
const reported = (io: IntersectionObserver, entries: IntersectionObserverEntry[], held: number) => {
  park(io, entries, held);
  if (--reports === 0 && !parked.length) unpark();
};

const figs = document.querySelectorAll<HTMLElement>("[data-fig]");
let nearFirst = true;
const near = new IntersectionObserver(
  (entries) => {
    for (const e of entries) {
      if (!e.isIntersecting) continue;
      near.unobserve(e.target);
      void mount(e.target as HTMLElement);
    }
    if (nearFirst) reported(near, entries, figs.length);
    nearFirst = false;
  },
  { rootMargin: "900px 0px" },
);
for (const el of figs) near.observe(el);

const entering = document.querySelectorAll(".reveal, .fig");
let shownFirst = true;
const shown = new IntersectionObserver(
  (entries) => {
    for (const e of entries) {
      if (!e.isIntersecting) continue;
      shown.unobserve(e.target);
      e.target.classList.add("seen");
    }
    if (shownFirst) reported(shown, entries, entering.length);
    shownFirst = false;
  },
  { rootMargin: "0px 0px -6% 0px", threshold: 0.02 },
);
for (const el of entering) shown.observe(el);

// Endless animations hold still while out of view (data-away, see home.css) and go on from there when they
// come back. Off screen, the browser would still restyle and lay out the pipeline's pulses every frame, and
// restyle the demo's loading light in every frame the hero draws.
const loops = new IntersectionObserver((entries) => {
  for (const e of entries) e.target.toggleAttribute("data-away", !e.isIntersecting);
});
for (const el of document.querySelectorAll(".pipe-map, .live-state")) loops.observe(el);

// Marks the chapter being read in the header: the one that spans a line 42% of the way down the view.
const spies = [...document.querySelectorAll<HTMLElement>("[data-spy]")];
const chapters = [...document.querySelectorAll<HTMLElement>("[data-chapter]")];
let current = "";
const mark = (hit: HTMLElement | undefined) => {
  const id = hit?.dataset.chapter ?? "";
  if (id === current) return;
  current = id;
  for (const a of spies) {
    if (a.dataset.spy === id) a.setAttribute("aria-current", "true");
    else a.removeAttribute("aria-current");
  }
};
// Once as the page starts, so a page opened partway down is marked before it is first drawn.
const line = innerHeight * 0.42;
mark(
  chapters.find((c) => {
    const box = c.getBoundingClientRect();
    return box.top <= line && box.bottom > line;
  }),
);
// Then an observer whose root is that line reports each chapter as it comes to span it or stops, so no script reads
// a position while the page scrolls (read in each frame, the chapters' boxes made the browser lay out the page early
// whenever a figure had just changed it). Where two chapters meet on the line, the lower one is the one being read.
// (The browser puts the line on a whole pixel, so where 42% falls between pixels the marker can change up to a
// pixel of scrolling away from where the comparison above would change it.)
const spanning = new Set<Element>();
const reading = new IntersectionObserver(
  (entries) => {
    for (const e of entries) {
      if (e.isIntersecting) spanning.add(e.target);
      else spanning.delete(e.target);
    }
    mark(chapters.findLast((c) => spanning.has(c)));
  },
  { rootMargin: "-42% 0px -58% 0px" },
);
for (const c of chapters) reading.observe(c);
