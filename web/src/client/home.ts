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

// Marks the chapter being read in the header.
const spies = [...document.querySelectorAll<HTMLElement>("[data-spy]")];
const chapters = [...document.querySelectorAll<HTMLElement>("[data-chapter]")];
let current = "";
let queued = 0;
const spy = () => {
  queued = 0;
  const line = innerHeight * 0.42;
  const hit = chapters.find((c) => {
    const box = c.getBoundingClientRect();
    return box.top <= line && box.bottom > line;
  });
  const id = hit?.dataset.chapter ?? "";
  if (id === current) return;
  current = id;
  for (const a of spies) {
    if (a.dataset.spy === id) a.setAttribute("aria-current", "true");
    else a.removeAttribute("aria-current");
  }
};
addEventListener("scroll", () => (queued ||= requestAnimationFrame(spy)), { passive: true });
spy();
