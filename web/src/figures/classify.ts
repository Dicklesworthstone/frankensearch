/** The query classifier from frankensearch-core (`QueryClass::classify`), with the candidate budgets it sets. */
import { $, $$, setText } from "./lib";

export type QueryClass = "Empty" | "Identifier" | "ShortKeyword" | "NaturalLanguage";

/** Which rule decided the class, in the order the Rust code tries them. */
export function classify(query: string): { cls: QueryClass; why: string } {
  const s = query.trim();
  if (!s) return { cls: "Empty", why: "Nothing to search for." };
  if (!/\s/u.test(s)) {
    if (/[/\\.]|::/.test(s)) return { cls: "Identifier", why: "No spaces, and it contains a path separator, a dot or ::." };
    if (s.includes("_")) return { cls: "Identifier", why: "No spaces, and it contains an underscore (snake_case)." };
    let lower = false;
    let upper = false;
    let firstUpper = false;
    let restLower = true;
    [...s].forEach((c, i) => {
      const l = /\p{Lowercase}/u.test(c);
      const u = /\p{Uppercase}/u.test(c);
      lower ||= l;
      upper ||= u;
      if (i === 0) firstUpper = u;
      else if (!l) restLower = false;
    });
    if (lower && upper && !(firstUpper && restLower))
      return { cls: "Identifier", why: "No spaces, and it mixes upper and lower case (camelCase or PascalCase)." };
    const dash = s.lastIndexOf("-");
    if (dash > 0 && dash < s.length - 1) {
      const prefix = s.slice(0, dash);
      const suffix = s.slice(dash + 1);
      if (/^[0-9]+$/.test(suffix) && /^[A-Za-z0-9_-]+$/.test(prefix))
        return { cls: "Identifier", why: "Shaped like an issue ID: a name, a hyphen, then digits." };
    }
  }
  if (/^(fn|struct|impl) /.test(s)) return { cls: "Identifier", why: "It starts with fn, struct or impl." };
  const words = s.split(/\s+/u).length;
  return words <= 3
    ? { cls: "ShortKeyword", why: `${words === 1 ? "One word" : `${words} words`}: up to three is a short keyword query.` }
    : { cls: "NaturalLanguage", why: `${words} words: four or more reads as a question in plain language.` };
}

export const NAMES: Record<QueryClass, string> = {
  Empty: "Empty",
  Identifier: "Identifier",
  ShortKeyword: "Short keyword",
  NaturalLanguage: "Natural language",
};
/** [keyword, meaning] multipliers from `lexical_budget_multiplier` and `semantic_budget_multiplier`. */
export const MULTIPLIERS: Record<QueryClass, [number, number]> = {
  Empty: [0, 0],
  Identifier: [2, 0.5],
  ShortKeyword: [1, 1],
  NaturalLanguage: [0.5, 2],
};
/** 10 results × the default candidate multiplier of 3. */
const BASE = 30;
/** The largest budget any class sets, which fills a bar. */
export const FULL = BASE * 2;
/** [keyword, meaning] candidate counts for a class. */
export const budgets = (cls: QueryClass) =>
  MULTIPLIERS[cls].map((m) => (m > 0 ? Math.ceil(BASE * m) : 0)) as [number, number];

export default function mount(root: HTMLElement) {
  const input = $<HTMLInputElement>("[data-q]", root);
  const name = $("[data-class]", root);
  const why = $("[data-why]", root);
  const lex = $("[data-lex]", root);
  const sem = $("[data-sem]", root);
  const bars = $$(".bud i", root);
  const width = (bar: HTMLElement, w: string) => {
    if (bar.style.getPropertyValue("--w") !== w) bar.style.setProperty("--w", w);
  };
  // Only what changed is written. The first update, as the figure mounts below the view, finds the build's verdict
  // for the build's query already there: rewritten, it was restyled, laid out and repainted for nothing (and read out
  // again by a screen reader, the verdict being a live region).
  const update = () => {
    const { cls, why: reason } = classify(input.value);
    const [l, s] = budgets(cls);
    setText(name, NAMES[cls]);
    setText(why, reason);
    setText(lex, String(l));
    setText(sem, String(s));
    width(bars[0]!, `${(l / FULL) * 100}%`);
    width(bars[1]!, `${(s / FULL) * 100}%`);
  };
  input.addEventListener("input", update);
  $("[data-examples]", root).addEventListener("click", (e) => {
    const b = (e.target as HTMLElement).closest<HTMLButtonElement>("button[data-q]");
    if (!b) return;
    input.value = b.dataset.q!;
    update();
  });
  update();
}
