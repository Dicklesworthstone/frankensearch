/** The manual: the repository's README, rendered as one page with a contents rail. */
import MarkdownIt from "markdown-it";
import { readFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { repo } from "./layout";
import { escape, icon, title } from "./parts";

const root = resolve(import.meta.dir, "../..");
export const readme = readFileSync(join(root, "README.md"), "utf8");

/** GitHub's heading anchors, so that links written for GitHub land in the same place here. */
function slugger() {
  const seen = new Map<string, number>();
  return (text: string) => {
    const base = text
      .toLowerCase()
      .replace(/[^\p{L}\p{M}\p{N}\p{Pc}\- ]/gu, "")
      .replace(/ /g, "-");
    const n = seen.get(base);
    seen.set(base, (n ?? -1) + 1);
    return n === undefined ? base : `${base}-${n + 1}`;
  };
}

const md = new MarkdownIt({ html: true, linkify: false, typographer: false });
const blob = `${repo}/blob/main/`;
/** Links and images written relative to the repository point at GitHub, except the picture, which is served here. */
function rewrite(href: string) {
  if (/^(https?:|mailto:|#)/.test(href)) return href;
  if (href === "frankensearch_illustration.webp") return "/media/illustration.webp";
  return blob + href.replace(/^\.\//, "");
}
md.core.ruler.push("site_links", (state) => {
  for (const token of state.tokens) {
    for (const child of token.children ?? []) {
      if (child.type === "link_open") child.attrSet("href", rewrite(String(child.attrGet("href") ?? "")));
      if (child.type === "link_open" && /^https?:/.test(String(child.attrGet("href") ?? ""))) child.attrSet("rel", "noopener");
      if (child.type === "image") child.attrSet("src", rewrite(String(child.attrGet("src") ?? "")));
    }
  }
});
md.renderer.rules.fence = (tokens, i) => {
  const t = tokens[i]!;
  const lang = t.info.trim().split(/[\s,]/)[0] ?? "";
  const code = t.content.replace(/\n$/, "");
  return `<div class="code"${lang ? ` data-lang="${escape(lang)}"` : ""}><pre tabindex="0"><code>${escape(code)}</code></pre><button type="button" class="copy" hidden>Copy</button></div>`;
};
// Tables scroll sideways on narrow screens, so the wrapper takes focus for keyboard scrolling.
md.renderer.rules.table_open = () => '<div class="table" tabindex="0"><table>';
md.renderer.rules.table_close = () => "</table></div>";

export interface Heading {
  level: 2 | 3;
  text: string;
  id: string;
}

/** The text between the README's title block and its own table of contents is replaced by this page's header. */
function body(source: string) {
  const start = source.indexOf("\n## Install In One Line");
  if (start < 0) throw new Error("README.md no longer has an 'Install In One Line' section.");
  return source.slice(start);
}

export function render(source = readme) {
  const tokens = md.parse(body(source), {});
  const slug = slugger();
  const headings: Heading[] = [];
  // Slugs for the README's own headings before the cut, so that numbering of repeats matches GitHub.
  // A `#` line inside a code fence is a comment, not a heading.
  let fenced = false;
  for (const line of source.slice(0, source.indexOf("\n## Install In One Line")).split("\n")) {
    if (/^\s*(```|~~~)/.test(line)) fenced = !fenced;
    const m = fenced ? null : line.match(/^#{1,6} (.+)$/);
    if (m) slug(m[1]!.replace(/`/g, ""));
  }
  // Release history and the registry can name older versions. Only the
  // binary tag linked from the installation table identifies this build.
  let builds = false;
  const releases = new Set<string>();
  const prefix = repo + "/releases/tag/v";
  for (let i = 0; i < tokens.length; i++) {
    const t = tokens[i]!;
    if (builds && t.type === "inline") {
      for (const child of t.children ?? []) {
        if (child.type !== "link_open") continue;
        const href = child.attrGet("href");
        if (typeof href !== "string" || !href.startsWith(prefix)) continue;
        const tag = href.slice(prefix.length);
        if (/^\d+\.\d+\.\d+$/.test(tag)) releases.add(tag);
      }
    }
    if (t.type !== "heading_open") continue;
    const text = tokens[i + 1]!.children!.map((c) => c.content).join("");
    builds = text === "Choose the right build";
    const id = slug(text);
    t.attrSet("id", id);
    const level = Number(t.tag.slice(1));
    if (level === 2 || level === 3) headings.push({ level, text, id });
  }
  if (releases.size !== 1) throw new Error("Expected one fsfs release tag under 'Choose the right build'.");
  return { html: md.renderer.render(tokens, md.options, {}), headings, version: [...releases][0]! };
}

export const manual = render();
const byText = new Map(manual.headings.map((h) => [h.text, h.id]));
/** The address of a section of the manual, by its heading. A heading that has gone away fails the build. */
export function ref(heading: string) {
  const id = byText.get(heading);
  if (!id) throw new Error(`The manual has no heading "${heading}".`);
  return `/docs/#${id}`;
}

export const version = manual.version;

export function docsPage() {
  const toc = manual.headings
    .map((h) => `<a href="#${h.id}"${h.level === 3 ? ' class="h3"' : ""}>${escape(h.text)}</a>`)
    .join("");
  const top = manual.headings.filter((h) => h.level === 2);
  return `<div class="reader"><article class="reading" data-pagefind-body><header><p class="kick"><span class="joint on" aria-hidden="true"></span>The manual · fsfs ${version}</p><h1 class="d2" data-pagefind-meta="title">${title("The *manual*.")}</h1><p class="lede">The project README, with every command, flag, receipt and limit. It is the same text as on <a class="txt" href="${repo}#readme">GitHub</a>; this copy adds a contents list and search.</p><div class="cta" data-pagefind-ignore><a class="btn go" href="#install-in-one-line">Install${icon("down")}</a><a class="btn" href="/docs/" data-palette>${icon("search")}Search the manual</a></div></header><details class="inline-toc" id="contents" data-pagefind-ignore><summary>Contents<small>${top.length} sections</small></summary><div>${top
    .map((h) => `<a href="#${h.id}">${escape(h.text)}</a>`)
    .join("")}</div></details><div class="prose">${manual.html}</div></article><aside class="rail toc" data-pagefind-ignore><p class="micro">On this page</p><nav aria-label="Manual contents">${toc}</nav></aside></div>`;
}

export const docsDock = `<li><a href="#contents" data-sheet>${icon("list")}Contents</a></li><li><a href="/docs/" data-palette>${icon("search")}Search</a></li><li><a href="/">${icon("home")}Overview</a></li><li><a href="${repo}">${icon("out")}GitHub</a></li>`;
