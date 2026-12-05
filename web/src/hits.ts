/** One result row, drawn the same way on the server (first paint) and in the browser (the replay). */
import { escape } from "./parts";

export interface Hit {
  path: string;
  line: number | null;
  score: number;
  snippet: string;
  lex: number | null;
  sem: number | null;
  both: boolean;
}
export interface Recorded {
  q: string;
  label: string;
  initial: Hit[];
  refined: Hit[];
  ms: { initial: number; refined: number };
}

/** How much slower than real time the recorded searches replay. 22 ms becomes about 1.5 s. */
export const SLOW = 70;

export type Source = "both" | "keyword" | "meaning";
export const source = (h: Hit): Source => (h.both ? "both" : h.lex !== null && h.lex !== undefined ? "keyword" : "meaning");
export const key = (h: Hit) => `${h.path}:${h.line ?? ""}`;

const STOP = new Set(
  "a an and are as at be by did do does for from how in is it of on or the to was what when where which who why with".split(" "),
);
/** The words of a query worth marking in a snippet. Identifiers stay whole. */
export function terms(q: string) {
  return [...new Set(q.toLowerCase().split(/[^a-z0-9_]+/))].filter((t) => t.length > 2 && !STOP.has(t));
}

/** A snippet with the query's words marked, the way the keyword tier sees them. */
export function marked(snippet: string, words: string[]) {
  const text = snippet.replace(/\s+/g, " ").trim();
  if (!words.length) return escape(text);
  // Matched on the raw text and escaped piece by piece, so a query word such as "amp" can't land inside an entity.
  const pattern = new RegExp(`\\b(${words.map((w) => w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|")})\\b`, "i");
  return text
    .split(pattern)
    .map((part, i) => (i % 2 ? `<mark>${escape(part)}</mark>` : escape(part)))
    .join("");
}

export function row(h: Hit, rank: number, words: string[]) {
  const slash = h.path.lastIndexOf("/");
  const dir = slash >= 0 ? h.path.slice(0, slash + 1) : "";
  const file = h.path.slice(slash + 1);
  const s = source(h);
  return `<li class="hit" data-key="${escape(key(h))}" data-src="${s}"><span class="rk num">${rank}</span><div class="hit-main"><p class="hit-path"><span class="dir">${escape(dir)}</span><b>${escape(file)}</b>${h.line ? `<span class="ln">:${h.line}</span>` : ""}</p><p class="hit-snip">${marked(h.snippet, words)}</p></div><span class="src ${s}">${s}</span><span class="mv" data-mv></span></li>`;
}
