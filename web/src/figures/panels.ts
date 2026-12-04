/** A segmented control that shows one of several server-drawn panels. */
import { $$, segment } from "./lib";

export default function mount(root: HTMLElement) {
  const panels = $$("[data-panel]", root).filter((p) => p.parentElement?.closest("[data-panel]") === null);
  segment(root, "panel", (value) => {
    for (const p of panels) p.hidden = p.dataset.panel !== value;
  });
}
