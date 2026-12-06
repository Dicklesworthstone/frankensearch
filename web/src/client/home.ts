/** The home page's behaviour: entrances, the chapter marker, and figures that load as they come near. */

type Module = { default: (root: HTMLElement) => void };
const panels = () => import("../figures/panels");
const figures: Record<string, () => Promise<Module>> = {
  map: () => import("../figures/map"),
  replay: () => import("../figures/replay"),
  live: () => import("../figures/live"),
  classify: () => import("../figures/classify"),
  fuse: () => import("../figures/fuse"),
  fallback: panels,
  windows: () => import("../figures/windows"),
  identity: panels,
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

const near = new IntersectionObserver(
  (entries) => {
    for (const e of entries) {
      if (!e.isIntersecting) continue;
      near.unobserve(e.target);
      void mount(e.target as HTMLElement);
    }
  },
  { rootMargin: "900px 0px" },
);
for (const el of document.querySelectorAll<HTMLElement>("[data-fig]")) near.observe(el);

const shown = new IntersectionObserver(
  (entries) => {
    for (const e of entries) {
      if (!e.isIntersecting) continue;
      shown.unobserve(e.target);
      e.target.classList.add("seen");
    }
  },
  { rootMargin: "0px 0px -6% 0px", threshold: 0.02 },
);
for (const el of document.querySelectorAll(".reveal, .fig")) shown.observe(el);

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
