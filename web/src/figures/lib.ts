/** Small helpers shared by the figures. Nothing here runs until a figure mounts. */

export const $ = <T extends Element = HTMLElement>(sel: string, root: ParentNode = document) => root.querySelector<T>(sel)!;
export const $$ = <T extends Element = HTMLElement>(sel: string, root: ParentNode = document) => [
  ...root.querySelectorAll<T>(sel),
];
export const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));
export const calm = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
// One formatter per number of digits, made once: toLocaleString with options builds a new one on every call, and
// a replay's clock formats a number in every frame. The text is the same (toLocaleString is defined as this).
const formats = new Map<number, Intl.NumberFormat>();
export const fmt = (v: number, digits = 0) => {
  let f = formats.get(digits);
  if (!f) formats.set(digits, (f = new Intl.NumberFormat("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits })));
  return f.format(v);
};
// The browser's clock steps in tenths of a millisecond on most pages, so faster work reads as zero.
export const time = (ms: number) => (ms < 0.1 ? "< 0.1 ms" : ms < 1 ? `${fmt(ms, 2)} ms` : `${fmt(ms, 1)} ms`);

/**
 * Sets the text of an element that holds one text node by rewriting that node, as a replay's clock does in every
 * frame. textContent would put a new node in its place, and the browser would build the text's box again and
 * restyle it before laying it out. The text on screen is the same either way.
 * A text that gains or loses a character does get a new node: a clock is set right-aligned, so going from "9.9 ms"
 * to "10.0 ms" moves where its text starts, and the browser counts a node it has moved as a layout shift. A new
 * node is new content, not a moved one. (It happens a few times a replay, not in every frame.)
 */
export function setText(el: Element, text: string) {
  const node = el.firstChild;
  if (!text || !node || node !== el.lastChild || node.nodeType !== Node.TEXT_NODE || (node as Text).length !== text.length) el.textContent = text;
  else if ((node as Text).data !== text) (node as Text).data = text;
}

/**
 * Sets the markup inside an element only if it would change what is there. The markup is parsed into a detached copy
 * (no style, no layout) and compared node by node, so markup that the browser would write back differently (an SVG
 * path closed with "/>", say) still counts as the same. Written over with the same nodes, a panel was restyled, laid
 * out and repainted whole for nothing.
 */
export function setHTML(el: Element, html: string) {
  const fresh = el.cloneNode(false) as Element;
  fresh.innerHTML = html;
  if (!fresh.isEqualNode(el)) el.replaceChildren(...fresh.childNodes);
}

/** Calls `on` with the pressed value whenever a segmented control changes. */
export function segment(root: HTMLElement, name: string, on: (value: string) => void) {
  const group = $(`[data-seg="${name}"]`, root);
  const buttons = $$<HTMLButtonElement>("button", group);
  const press = (value: string) => {
    for (const b of buttons) b.setAttribute("aria-pressed", String(b.dataset.v === value));
    on(value);
  };
  group.addEventListener("click", (e) => {
    const b = (e.target as HTMLElement).closest<HTMLButtonElement>("button[data-v]");
    if (b && b.getAttribute("aria-pressed") !== "true") press(b.dataset.v!);
  });
  // Arrow keys move along the group, as in a toolbar.
  group.addEventListener("keydown", (e) => {
    if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
    const i = buttons.indexOf(document.activeElement as HTMLButtonElement);
    if (i < 0) return;
    e.preventDefault();
    const next = buttons[(i + (e.key === "ArrowRight" ? 1 : buttons.length - 1)) % buttons.length]!;
    next.focus();
    press(next.dataset.v!);
  });
  return press;
}

/** A range input with its printed value. `show` turns the number into the label. */
export function slider(root: HTMLElement, name: string, show: (v: number) => string, on: (v: number) => void) {
  const label = $(`[data-range="${name}"]`, root);
  const input = $<HTMLInputElement>("input", label);
  const out = $("output", label);
  const min = Number(input.min);
  const max = Number(input.max);
  const update = () => {
    const v = Number(input.value);
    input.style.setProperty("--p", `${((v - min) / (max - min)) * 100}%`);
    out.textContent = show(v);
    input.setAttribute("aria-valuetext", show(v));
    on(v);
  };
  input.addEventListener("input", update);
  return {
    input,
    set(v: number) {
      input.value = String(v);
      update();
    },
    update,
  };
}

/** Runs `on(true)` when the element comes into view and `on(false)` when it leaves. */
export function visible(el: Element, on: (shown: boolean) => void) {
  const io = new IntersectionObserver((entries) => {
    for (const e of entries) on(e.isIntersecting);
  });
  io.observe(el);
  return io;
}

/**
 * Whether an element is within a screen of the view. `wait(go)` runs `go` once it is again: as the observer
 * sees it near, or in the first frame of a jump straight to it, before that frame is drawn.
 * Figures use it to stop drawing far from the view and catch up before they can be seen.
 */
export function nearby(el: Element) {
  let near = true;
  // The scroll positions at which the element is near, taken when it went out of range: no layout to read.
  let from = 0;
  let to = 0;
  let waiting: (() => void) | null = null;
  let frame = 0;
  const arrive = () => {
    near = true;
    removeEventListener("scroll", scrolled);
    cancelAnimationFrame(frame);
    frame = 0;
    const go = waiting;
    waiting = null;
    go?.();
  };
  const look = () => {
    frame = 0;
    if (scrollY > from && scrollY < to) arrive();
  };
  // The position is read in an animation frame callback, after the figures have drawn that frame, not in the scroll
  // event: read there, it made the browser restyle (and often lay out) the page before the frame's animations had
  // moved, and then a second time for them. Either way `go` runs before the frame is drawn.
  const scrolled = () => (frame ||= requestAnimationFrame(look));
  new IntersectionObserver(
    ([e]) => {
      if (e!.isIntersecting) return arrive();
      near = false;
      const top = e!.boundingClientRect.top + scrollY;
      from = top - 2 * innerHeight;
      to = top + e!.boundingClientRect.height + innerHeight;
    },
    { rootMargin: "100% 0px" },
  ).observe(el);
  return {
    get near() {
      return near;
    },
    wait(go: () => void) {
      waiting = go;
      addEventListener("scroll", scrolled, { passive: true });
    },
  };
}

export const wait = (ms: number) => new Promise<void>((r) => setTimeout(r, ms));
