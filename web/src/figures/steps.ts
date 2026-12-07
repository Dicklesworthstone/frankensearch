/** A stepper: numbered steps on one side, the selected step's picture and text on the other. */
import { $, $$, setText } from "./lib";

export default function mount(root: HTMLElement) {
  const buttons = $$<HTMLButtonElement>("[data-step]", root);
  const panels = $$("[data-panel]", root);
  const prev = $<HTMLButtonElement>("[data-prev]", root);
  const next = $<HTMLButtonElement>("[data-next]", root);
  const where = $("[data-where]", root);
  let at = 0;
  // Only what changed is written: the first show(0), as the figure mounts below the view, finds the build's first step
  // already shown, and rewriting it restyled every step and laid out the counter for nothing.
  const show = (i: number, focus = false) => {
    at = Math.max(0, Math.min(panels.length - 1, i));
    panels.forEach((p, j) => {
      if (p.hidden !== (j !== at)) p.hidden = j !== at;
    });
    buttons.forEach((b, j) => {
      if (b.getAttribute("aria-pressed") !== String(j === at)) b.setAttribute("aria-pressed", String(j === at));
    });
    if (prev.disabled !== (at === 0)) prev.disabled = at === 0;
    if (next.disabled !== (at === panels.length - 1)) next.disabled = at === panels.length - 1;
    setText(where, `${at + 1} / ${panels.length}`);
    if (focus) buttons[at]!.focus();
  };
  for (const b of buttons) b.addEventListener("click", () => show(Number(b.dataset.step)));
  prev.addEventListener("click", () => show(at - 1));
  next.addEventListener("click", () => show(at + 1));
  root.addEventListener("keydown", (e) => {
    if (!(e.target as HTMLElement).closest("[data-step]")) return;
    if (e.key === "ArrowDown" || e.key === "ArrowRight") {
      e.preventDefault();
      show(at + 1, true);
    } else if (e.key === "ArrowUp" || e.key === "ArrowLeft") {
      e.preventDefault();
      show(at - 1, true);
    }
  });
  show(0);
}
