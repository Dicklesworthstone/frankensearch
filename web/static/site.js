const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];

function el(tag, attributes = {}, ...children) {
  const node = document.createElement(tag);
  for (const [name, value] of Object.entries(attributes))
    if (value !== undefined && value !== false) node.setAttribute(name, value === true ? "" : value);
  node.append(...children.filter((c) => c !== undefined));
  return node;
}
const SEARCH_ICON =
  '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" aria-hidden="true"><circle cx="11" cy="11" r="7"/><path d="m20 20-3.6-3.6"/></svg>';

/* ---------- Header ---------- */
const bar = $(".progress i");
// Where the browser ties the bar to the scroll (site.css), the script sets the same value only once the page
// has been still for a moment: under the animation, setting it in every frame (or after every wheel step) cost a
// style pass for nothing seen. That value is what shows wherever the animation doesn't run, screenshots taken
// with animations switched off included.
const tied = CSS.supports("animation-timeline", "scroll()");
let queued = 0;
let still = 0;
function progress() {
  queued = 0;
  const room = document.documentElement.scrollHeight - innerHeight;
  if (bar) bar.style.transform = `scaleX(${room > 0 ? Math.min(1, scrollY / room) : 0})`;
}
function settle() {
  clearTimeout(still);
  still = setTimeout(progress, 100);
}
if (tied) settle();
else progress();
// Where the browser also says when a scroll has ended, the moment of stillness is timed from then, and no script runs
// while the page scrolls: a listener called for every scroll event, setting a timer each time, was most of the script
// a phone ran as the page scrolled.
if (tied && "onscrollend" in window) addEventListener("scrollend", settle, { passive: true });
else addEventListener("scroll", tied ? settle : () => (queued ||= requestAnimationFrame(progress)), { passive: true });
// The header turns solid once the page is scrolled more than 24 px. A pixel placed just above that line tells, as it
// leaves the view or comes back, so nothing reads the scroll position while the page scrolls: read in each frame,
// it made the browser restyle and lay out the page early whenever an animation or a figure had just changed it.
document.body.classList.toggle("scrolled", scrollY > 24);
const edge = el("i", { "aria-hidden": "true", style: "position:absolute;top:23px;left:0;width:1px;height:1px;visibility:hidden;pointer-events:none" });
document.body.append(edge);
new IntersectionObserver(([e]) => document.body.classList.toggle("scrolled", !e.isIntersecting)).observe(edge);

const menu = $(".menu");
if (menu) {
  addEventListener("click", (event) => {
    if (menu.open && (!menu.contains(event.target) || event.target.closest("a"))) menu.open = false;
  });
  addEventListener("keydown", (event) => {
    if (event.key !== "Escape" || !menu.open) return;
    menu.open = false;
    $("summary", menu).focus();
  });
}

/* ---------- Copy buttons ---------- */
// Each button's resting label and pending reset, so a second click before the reset can't make "Copied" stick.
const resting = new WeakMap();
let announcer;
// Screen readers announce a change to a live region, so the text lands a moment after the region
// exists, and clearing it first lets a second "Copied" be heard too.
function announce(text) {
  announcer ??= document.body.appendChild(el("p", { class: "sr", role: "status" }));
  announcer.textContent = "";
  setTimeout(() => (announcer.textContent = text), 60);
}
async function copyText(button, text) {
  const label = $("span", button) ?? button;
  const state = resting.get(button) ?? { text: label.textContent, timer: 0 };
  resting.set(button, state);
  clearTimeout(state.timer);
  try {
    await navigator.clipboard.writeText(text);
    label.textContent = "Copied";
    button.classList.add("done");
    announce("Copied to the clipboard");
  } catch {
    label.textContent = "Select and copy";
    announce("Couldn’t copy. Select the text and copy it.");
  }
  state.timer = setTimeout(() => {
    label.textContent = state.text;
    button.classList.remove("done");
  }, 1600);
}
for (const button of $$(".cmd .copy")) button.addEventListener("click", () => copyText(button, button.dataset.copy));
for (const button of $$(".code .copy")) {
  button.hidden = false;
  button.addEventListener("click", () => copyText(button, $("code", button.parentElement).textContent));
}

/* ---------- Search (Pagefind over the manual) ---------- */
let engine;
let attempts = 0;
// Some browsers remember a failed module fetch for the life of the page, so each retry asks for a new address.
function pagefind() {
  engine ??= import(`/pagefind/pagefind.js${attempts ? `?r=${attempts}` : ""}`).then(async (module) => {
    await module.options({ excerptLength: 22 });
    await module.init();
    return module;
  });
  return engine;
}
async function find(term) {
  try {
    const module = await pagefind();
    const response = await module.search(term);
    const docs = await Promise.all(response.results.slice(0, 4).map((r) => r.data()));
    // One page holds the whole manual, so its sections are the results. Pagefind lists them in page
    // order. Rank them instead: a query word in the heading first, then the strongest single match
    // (a sum would favour long sections that mention everything). Skip the page's own entry.
    const words = term.toLowerCase().split(/\W+/).filter((w) => w.length > 2 && !QUIET.has(w));
    const score = (s) =>
      (words.some((w) => s.title.toLowerCase().includes(w)) ? 1000 : 0) +
      Math.max(0, ...(s.weighted_locations ?? []).map((w) => w.balanced_score ?? w.weight ?? 0));
    const sections = (d) =>
      (d.sub_results ?? [])
        .filter((s) => s.url.includes("#"))
        .map((s) => [s, score(s)])
        .sort((a, b) => b[1] - a[1])
        .map(([s]) => s);
    return docs
      .flatMap((d) => {
        const ranked = sections(d);
        return ranked.length ? ranked : [d];
      })
      .slice(0, 12);
  } catch (error) {
    engine = undefined;
    attempts++;
    throw error;
  }
}
// Pagefind marks every query word it finds, "a" and "the" included; those marks only add noise.
const QUIET = new Set("a an and are as at be by for from how in is it of on or that the this to was what when where which with".split(" "));
/** Pagefind escapes the source text and wraps matching words in mark elements. */
function excerpt(html) {
  const fragment = document.createDocumentFragment();
  const decoder = document.createElement("textarea");
  let parent = fragment;
  for (const part of html.split(/(<\/?mark>)/i)) {
    if (part === "<mark>") {
      parent = document.createElement("mark");
      fragment.append(parent);
    } else if (part === "</mark>") {
      if (parent !== fragment && QUIET.has(parent.textContent.toLowerCase().replace(/[^a-z]/g, ""))) parent.replaceWith(parent.textContent);
      parent = fragment;
    } else {
      decoder.innerHTML = part.replaceAll("<", "&lt;").replaceAll(">", "&gt;");
      parent.append(document.createTextNode(decoder.value));
    }
  }
  return fragment;
}
function hit(result) {
  const text = el("p");
  text.append(excerpt(result.excerpt || ""));
  return el(
    "a",
    { class: "match", href: result.url },
    el("span", { class: "where" }, "Manual"),
    el("strong", {}, result.title || result.meta?.title || "Manual"),
    text,
  );
}
function failure(retry) {
  const again = el("button", { type: "button", class: "btn sm go" }, "Try again");
  again.addEventListener("click", retry);
  return el("div", {}, el("p", { class: "note" }, "The search index could not be fetched."), el("div", { class: "btnrow" }, again));
}

let palette;
function buildPalette() {
  const input = el("input", {
    type: "search",
    "aria-label": "Search the manual",
    role: "combobox",
    "aria-expanded": "true",
    "aria-controls": "palette-hits",
    "aria-autocomplete": "list",
    placeholder: "Search the manual",
    autocomplete: "off",
    spellcheck: "false",
    maxlength: "200",
  });
  // Not .hit/.hits: the overview's result replay already styles those names.
  const hits = el("div", { class: "found", id: "palette-hits", role: "listbox", "aria-label": "Results" });
  const q = el("div", { class: "q" });
  q.innerHTML = SEARCH_ICON;
  q.append(input);
  const close = el("button", { type: "button", class: "esc", "aria-label": "Close search" }, matchMedia("(hover: none)").matches ? "Close" : "Esc");
  q.append(close);
  const key = (k, what) => el("span", {}, el("kbd", {}, k), ` ${what}`);
  const all = el("a", { href: "/docs/" }, "Open the manual");
  const dialog = el("dialog", { class: "palette", "aria-label": "Search the manual" }, q, hits, el("div", { class: "keys" }, key("↑ ↓", "choose"), key("↵", "open"), all));
  document.body.append(dialog);
  let revision = 0;
  let timer = 0;
  let active = -1;
  const options = () => $$(".match", hits);
  const choose = (i) => {
    const list = options();
    if (!list.length) return;
    active = (i + list.length) % list.length;
    list.forEach((o, j) => o.setAttribute("aria-selected", String(j === active)));
    input.setAttribute("aria-activedescendant", list[active].id);
    list[active].scrollIntoView({ block: "nearest" });
  };
  const show = (nodes) => {
    hits.replaceChildren(...nodes);
    options().forEach((o, i) => {
      o.id = `hit-${i}`;
      o.setAttribute("role", "option");
      o.setAttribute("aria-selected", "false");
      o.tabIndex = -1;
      o.addEventListener("pointermove", () => {
        if (active !== i) choose(i);
      });
    });
    active = -1;
    if (options().length) choose(0);
    else input.removeAttribute("aria-activedescendant");
  };
  const idle = () => {
    const row = el("div", { class: "suggest" });
    for (const term of ["fast windows", "watch", "explain", "rerank", "compact", "proxy", "fast-only", "recover"]) {
      const b = el("button", { type: "button" }, term);
      b.addEventListener("click", () => {
        input.value = term;
        input.focus();
        run();
      });
      row.append(b);
    }
    show([el("p", { class: "note" }, "Every command, setting and receipt in the manual."), row]);
  };
  async function search(term, mine) {
    show([el("p", { class: "note" }, "Searching…")]);
    try {
      const results = await find(term);
      if (mine !== revision) return;
      show(results.length ? results.map(hit) : [el("p", { class: "note" }, "Nothing matches. Try a shorter phrase.")]);
    } catch {
      if (mine === revision) show([failure(run)]);
    }
  }
  function run() {
    const term = input.value.trim();
    const mine = ++revision;
    clearTimeout(timer);
    if (!term) return idle();
    timer = setTimeout(() => search(term, mine), 130);
  }
  input.addEventListener("input", run);
  input.addEventListener("keydown", (e) => {
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      choose(active + (e.key === "ArrowDown" ? 1 : -1));
    } else if (e.key === "Escape") {
      e.preventDefault();
      dialog.close();
    } else if (e.key === "Enter") {
      e.preventDefault();
      options()[active]?.click();
    }
  });
  hits.addEventListener("click", (e) => {
    if (e.target.closest(".match")) dialog.close();
  });
  close.addEventListener("click", () => dialog.close());
  dialog.addEventListener("click", (e) => {
    if (e.target === dialog) dialog.close();
  });
  idle();
  return { dialog, input };
}
function openPalette() {
  palette ??= buildPalette();
  if (palette.dialog.open) return;
  palette.dialog.showModal();
  palette.input.focus();
  palette.input.select();
  void pagefind().catch(() => {});
}
for (const link of $$("[data-palette]"))
  link.addEventListener("click", (e) => {
    if (e.metaKey || e.ctrlKey || e.shiftKey || e.button) return;
    e.preventDefault();
    openPalette();
  });
addEventListener("keydown", (e) => {
  const slash = e.key === "/" && !e.altKey && !e.metaKey && !e.ctrlKey && !e.shiftKey;
  const k = e.key.toLowerCase() === "k" && (e.metaKey || e.ctrlKey) && !e.altKey && !e.shiftKey;
  if (!slash && !k) return;
  if (slash && e.target.closest?.("input, textarea, select, [contenteditable]")) return;
  e.preventDefault();
  openPalette();
});

/* ---------- Manual ---------- */
const rail = $(".rail.toc");
if (rail) {
  const links = $$("a", rail);
  const marks = links.map((a) => document.getElementById(decodeURIComponent(a.hash.slice(1))));
  let now = -1;
  // Marks section i and keeps its link in the rail's view. Everything is read before anything is written: read after
  // the mark moved, the boxes made the browser restyle early (the mark changes colours only, so they read the same).
  const show = (i) => {
    if (i === now) return;
    let to;
    if (i >= 0) {
      const b = rail.getBoundingClientRect();
      const l = links[i].getBoundingClientRect();
      if (l.top < b.top + 40 || l.bottom > b.bottom - 60) to = rail.scrollTop + l.top - b.top - b.height * 0.35;
    }
    links[now]?.removeAttribute("aria-current");
    links[i]?.setAttribute("aria-current", "true");
    now = i;
    if (to !== undefined) rail.scrollTop = to;
  };
  // The section being read is the last whose heading has reached 150 px from the top of the view. Headings stand in
  // page order, so it is found by walking from the section marked: a step as the page scrolls, more for a jump.
  const read = () => {
    let i = now;
    while (i >= 0 && marks[i].getBoundingClientRect().top > 150) i--;
    while (marks[i + 1] && marks[i + 1].getBoundingClientRect().top <= 150) i++;
    return i;
  };
  // Once as the page starts, then as headings cross that line: an observer whose root runs from far above the view
  // down to the line sees each heading as it passes it either way, so no script reads a position while the page
  // scrolls (read in each frame, the headings' boxes made the browser restyle the page early).
  // It watches two headings, the marked section's and the next: the section being read changes only as one of those
  // two crosses the line. Watching every heading cost the browser a check of each in every frame of a scroll (on a
  // phone, for a rail it hides). A jump can cross many at once, so at a crossing the line is read from the boxes and
  // the two to watch are picked again.
  show(read());
  let crossing;
  const watched = new Set();
  const follow = () => {
    const pair = [marks[now], marks[now + 1]].filter(Boolean);
    for (const h of watched)
      if (!pair.includes(h)) {
        crossing.unobserve(h);
        watched.delete(h);
      }
    for (const h of pair)
      if (!watched.has(h)) {
        crossing.observe(h);
        watched.add(h);
      }
  };
  const watch = () => {
    crossing?.disconnect();
    watched.clear();
    crossing = new IntersectionObserver(
      (entries) => {
        // A heading just watched reports where it stands: unless one is on the other side of the line than the mark
        // says, nothing has crossed.
        if (entries.every((e) => e.isIntersecting === marks.indexOf(e.target) <= now)) return;
        show(read());
        follow();
      },
      { rootMargin: `1000000px 0px ${150 - innerHeight}px 0px` },
    );
    follow();
  };
  watch();
  addEventListener("resize", watch);
}

// Phones: the manual's contents in a sheet above the dock, opened at the section being read.
let sheet;
for (const opener of $$("[data-sheet]"))
  opener.addEventListener("click", (e) => {
    e.preventDefault();
    if (!sheet) {
      const close = el("button", { type: "button", class: "btn sm" }, "Close");
      sheet = el("dialog", { class: "sheet", "aria-label": "Contents" }, el("header", {}, "Contents", close), el("nav", { "aria-label": "Contents" }));
      close.addEventListener("click", () => sheet.close());
      sheet.addEventListener("click", (event) => {
        if (event.target === sheet || event.target.closest("a")) sheet.close();
      });
      document.body.append(sheet);
    }
    // Copied at each opening, so the current section is marked as it is now.
    const nav = $("nav", sheet);
    nav.replaceChildren(...$$(".rail.toc nav a").map((a) => a.cloneNode(true)));
    sheet.showModal();
    const here = $("a[aria-current]", nav);
    if (here) nav.scrollTop = here.offsetTop - nav.clientHeight / 2 + here.offsetHeight / 2;
  });
