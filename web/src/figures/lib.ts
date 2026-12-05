/** Small helpers shared by the figures. Nothing here runs until a figure mounts. */

export const $ = <T extends Element = HTMLElement>(sel: string, root: ParentNode = document) => root.querySelector<T>(sel)!;
export const $$ = <T extends Element = HTMLElement>(sel: string, root: ParentNode = document) => [
  ...root.querySelectorAll<T>(sel),
];
export const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));
export const calm = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
export const fmt = (v: number, digits = 0) =>
  v.toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits });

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
 * sees it near, or in the scroll event of a jump straight to it, which comes before that frame is drawn.
 * Figures use it to stop drawing far from the view and catch up before they can be seen.
 */
export function nearby(el: Element) {
  let near = true;
  // The scroll positions at which the element is near, taken when it went out of range: no layout to read.
  let from = 0;
  let to = 0;
  let waiting: (() => void) | null = null;
  const arrive = () => {
    near = true;
    removeEventListener("scroll", look);
    const go = waiting;
    waiting = null;
    go?.();
  };
  const look = () => {
    if (scrollY > from && scrollY < to) arrive();
  };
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
      addEventListener("scroll", look, { passive: true });
    },
  };
}

export const wait = (ms: number) => new Promise<void>((r) => setTimeout(r, ms));
