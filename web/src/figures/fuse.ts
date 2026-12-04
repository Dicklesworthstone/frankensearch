/** Reciprocal rank fusion over recorded ranks: score = Σ 1 / (K + rank + 1), ranks counted from 0. */
import { escape } from "../parts";
import { $, $$, calm, slider } from "./lib";

type Doc = { k: string; p: string; l: number | null; s: number | null };
export const rrf = (d: Doc, k: number) => (d.l !== null ? 1 / (k + d.l + 1) : 0) + (d.s !== null ? 1 / (k + d.s + 1) : 0);
/** fsfs breaks ties deterministically; here the original order stands in for its tie-break. */
export const order = (docs: Doc[], k: number) =>
  docs.map((d, i) => ({ d, i, v: rrf(d, k) })).sort((a, b) => b.v - a.v || a.i - b.i);

export default function mount(root: HTMLElement) {
  const box = $(".fuse", root);
  const docs = JSON.parse(box.dataset.hits!) as Doc[];
  const list = $("[data-merged]", root);
  const readout = $("[data-readout]", root);
  const rows = new Map($$("li", list).map((li) => [li.dataset.key!, li]));
  const highlight = (key: string | null) => {
    for (const li of $$("[data-key]", box)) li.classList.toggle("lit", li.dataset.key === key);
  };
  box.addEventListener("pointerover", (e) => highlight((e.target as HTMLElement).closest<HTMLElement>("[data-key]")?.dataset.key ?? null));
  box.addEventListener("pointerleave", () => highlight(null));

  const draw = (k: number) => {
    const ranked = order(docs, k);
    const max = ranked[0]!.v;
    const first = new Map([...rows].map(([key, li]) => [key, li.getBoundingClientRect().top]));
    ranked.forEach(({ d, v }, i) => {
      const li = rows.get(d.k)!;
      $(".rk", li).textContent = String(i + 1);
      const [kw, mn] = $$("i", li);
      kw!.style.width = `${((d.l !== null ? 1 / (k + d.l + 1) : 0) / max) * 100}%`;
      mn!.style.width = `${((d.s !== null ? 1 / (k + d.s + 1) : 0) / max) * 100}%`;
      $("b", li).textContent = v.toFixed(6);
    });
    list.replaceChildren(...ranked.map(({ d }) => rows.get(d.k)!));
    if (!calm())
      for (const [key, li] of rows) {
        const dy = first.get(key)! - li.getBoundingClientRect().top;
        if (Math.abs(dy) > 1)
          li.animate([{ transform: `translateY(${dy}px)` }, { transform: "none" }], { duration: 380, easing: "cubic-bezier(.2,.8,.2,1)" });
      }
    const both = ranked.filter(({ d }) => d.l !== null && d.s !== null).length;
    const lead = ranked.slice(0, both).every(({ d }) => d.l !== null && d.s !== null);
    const top = ranked[0]!.d;
    readout.innerHTML = lead
      ? `At K = ${k}, the ${both} documents found by both searches hold the top ${both} places. First is <b>${escape(top.p)}</b>.`
      : `At K = ${k}, a single first place in one list outweighs a pair of lower places, so <b>${escape(
          ranked.find(({ d }) => d.l === null || d.s === null)!.d.p,
        )}</b> climbs above a document that both searches found.`;
  };
  slider(root, "k", (v) => String(v), draw);
}
