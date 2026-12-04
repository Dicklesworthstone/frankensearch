import { escape, icon } from "./parts";

export { escape };

export const origin = "https://frankensearch.com";
/** Where this build is served. Link previews are fetched from here; the canonical address is always `origin`. */
export const host = process.env.SITE_ORIGIN?.replace(/\/$/, "") || origin;
export const repo = "https://github.com/Dicklesworthstone/frankensearch";
export const crate = "https://crates.io/crates/frankensearch";

/** The mark: a lens with a stitched scar across it. */
export const mark = `<svg class="mark" viewBox="0 0 32 32" aria-hidden="true"><circle class="glass" cx="13" cy="13" r="9.2"/><path class="handle" d="m20.200 20.200 7.300 7.300"/><path class="seam" d="M6.400 13.600h13.200"/><path class="stitch" d="M8.800 11v5.200M13 11v5.200M17.200 11v5.200"/></svg>`;

export interface Shell {
  title: string;
  path: string;
  body: string;
  description?: string;
  /** The middle of the header: the chapters of the home page, or the site's sections. */
  nav?: string;
  dock?: string;
  head?: string;
  solid?: boolean;
  /** Pages Pagefind should index carry their body in `data-pagefind-body`. */
  share: { src: string; wide?: string; alt: string };
  version: (file: string) => string;
}

const DESCRIPTION =
  "Hybrid search for your own machine. frankensearch ranks files by their words and their meaning, returns a first ranking at once and refines it a few milliseconds later. A Rust library and the fsfs command-line tool.";

const site = (path: string, inMenu = false) =>
  [
    ["/", "Overview"],
    ["/docs/", "Manual"],
  ]
    .filter(([to]) => !(inMenu && path === "" && to === "/"))
    .map(
      ([to, label]) =>
        `<a href="${to}"${path === to || (to === "/docs/" && path.startsWith("/docs/")) ? ' aria-current="page"' : ""}><span class="joint" aria-hidden="true"></span>${label}</a>`,
    )
    .join("");

export function shell(o: Shell) {
  const description = o.description ?? DESCRIPTION;
  const full = o.path === "/" ? o.title : `${o.title} · frankensearch`;
  return `<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover"><meta name="theme-color" content="#060806"><title>${escape(full)}</title><meta name="description" content="${escape(description)}"><link rel="canonical" href="${origin + o.path}"><meta property="og:type" content="website"><meta property="og:site_name" content="frankensearch"><meta property="og:title" content="${escape(full)}"><meta property="og:description" content="${escape(description)}"><meta property="og:url" content="${host + o.path}"><meta property="og:image" content="${host + o.share.src}"><meta property="og:image:type" content="image/jpeg"><meta property="og:image:width" content="1200"><meta property="og:image:height" content="630"><meta property="og:image:alt" content="${escape(o.share.alt)}"><meta name="twitter:card" content="summary_large_image"><meta name="twitter:title" content="${escape(full)}"><meta name="twitter:description" content="${escape(description)}"><meta name="twitter:image" content="${host + (o.share.wide ?? o.share.src)}"><meta name="twitter:image:alt" content="${escape(o.share.alt)}"><link rel="icon" href="/icon.svg" type="image/svg+xml"><link rel="preload" href="/fonts/inter-latin.woff2" as="font" type="font/woff2" crossorigin><link rel="stylesheet" href="${o.version("/site.css")}">${o.head ?? ""}<script type="module" src="${o.version("/site.js")}"></script></head>
<body class="${[o.solid && "solid", o.dock && "docked"].filter(Boolean).join(" ")}"><a class="skip" href="#main">Skip to content</a><header class="top"><div class="bar"><a href="/" class="brand" aria-label="frankensearch home">${mark}<span>frankensearch</span></a><nav class="chapters" aria-label="${o.nav ? "Chapters" : "Site"}">${o.nav ?? site(o.path)}</nav><div class="tools"><a class="find" href="/docs/" data-palette aria-label="Search the manual">${icon("search")}<span>Search</span><kbd>/</kbd></a><a class="btn go sm" href="${repo}">GitHub${icon("out")}</a><details class="menu"><summary aria-label="Menu">${icon("menu")}</summary><nav aria-label="Menu">${o.nav ? o.nav + site("", true) : site(o.path, true)}<a class="btn go" href="${repo}">GitHub${icon("out")}</a></nav></details></div></div><span class="progress" aria-hidden="true"><i></i></span></header>
<main id="main">${o.body}</main><footer class="end"><div class="wrap"><a href="/" class="brand">${mark}<span>frankensearch</span></a><span>Hybrid search for your own machine.</span><a href="/docs/">Manual</a><a href="${repo}/blob/main/CHANGELOG.md">Changelog</a><a href="${crate}">crates.io</a><a href="${repo}">GitHub</a><a href="${repo}/blob/main/LICENSE">MIT license with an OpenAI/Anthropic rider</a></div></footer>${o.dock ? `<nav class="dock" aria-label="Quick navigation"><ul>${o.dock}</ul></nav>` : ""}</body></html>`;
}
