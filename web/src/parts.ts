export const escape = (s: string) =>
  s
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");

/** Where a section of the manual is published. Filled in by the build from README.md. */
export type Refs = (heading: string) => string;

/**
 * The tag on a figure says how far to trust it:
 * live: computed in the browser with the engine's own formulas.
 * recorded: real fsfs output, replayed.
 * measured: numbers from committed receipts or the README.
 * example: an illustration of behaviour the docs describe.
 */
export type Kind = "live" | "recorded" | "measured" | "example";
const KIND: Record<Kind, string> = {
  live: "Interactive",
  recorded: "Recorded output",
  measured: "Measured",
  example: "Worked example",
};

export const icon = (name: keyof typeof ICONS) =>
  `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${ICONS[name]}</svg>`;
const ICONS = {
  search: '<circle cx="11" cy="11" r="7"/><path d="m20 20-3.6-3.6"/>',
  down: '<path d="M12 5v14M6 13l6 6 6-6"/>',
  right: '<path d="M5 12h14M13 6l6 6-6 6"/>',
  left: '<path d="M19 12H5M11 6l-6 6 6 6"/>',
  out: '<path d="M8 6h10v10M18 6 6 18"/>',
  pause: '<path d="M9 5v14M15 5v14"/>',
  play: '<path d="M8 5.5v13l10.5-6.5z"/>',
  redo: '<path d="M4 12a8 8 0 1 0 2.6-5.9M4 4v5h5"/>',
  menu: '<path d="M4 8h16M4 16h16"/>',
  star: '<path d="m12 3.6 2.6 5.3 5.8.8-4.2 4.1 1 5.8-5.2-2.7-5.2 2.7 1-5.8-4.2-4.1 5.8-.8z"/>',
  copy: '<rect x="8" y="8" width="12" height="12" rx="2.5"/><path d="M16 8V6a2 2 0 0 0-2-2H6a2 2 0 0 0-2 2v8a2 2 0 0 0 2 2h2"/>',
  check: '<path d="m5 12.5 4.5 4.5L19 7.5"/>',
  cross: '<path d="M6 6l12 12M18 6 6 18"/>',
  book: '<path d="M4 5a2 2 0 0 1 2-2h13v15H6a2 2 0 0 0-2 2zM4 19a2 2 0 0 0 2 2h13v-3"/>',
  list: '<path d="M8 6h12M8 12h12M8 18h12M4 6h.01M4 12h.01M4 18h.01"/>',
  home: '<path d="m4 11 8-7 8 7v9H4zM10 20v-6h4v6"/>',
  box: '<path d="m12 3 8 4.5v9L12 21l-8-4.5v-9z"/><path d="m4 7.5 8 4.5 8-4.5M12 12v9"/>',
  terminal: '<rect x="3" y="4" width="18" height="16" rx="3"/><path d="m7 9 3 3-3 3M13 15h4"/>',
  file: '<path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/><path d="M14 3v5h5"/>',
  folder: '<path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/>',
  paste: '<rect x="6" y="4" width="12" height="17" rx="2"/><path d="M9 4V3h6v1M9 10h6M9 14h4"/>',
  upload: '<path d="M12 16V4M6 10l6-6 6 6M4 20h16"/>',
} as const;

/** A heading with one phrase picked out: `Search that answers *twice*.` */
export const title = (s: string) => escape(s).replace(/\*(.+?)\*/g, '<em class="g">$1</em>');

/** Inline copy: `code`, **bold** and [links](url). Links that start with § open a section of the manual. */
export const copy = (s: string, ref?: Refs) =>
  escape(s)
    // Short spans such as `--compact` stay on one line; long commands may wrap.
    .replace(/`(.+?)`/g, (_, c: string) => (c.length > 28 ? `<code class="long">${c}</code>` : `<code>${c}</code>`))
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/\[(.+?)\]\((.+?)\)/g, (_, text, to) => {
      const href = to.startsWith("§") ? ref!(to.slice(1)) : to;
      return `<a class="txt" href="${href}">${text}</a>`;
    });

export interface Chapter {
  id: string;
  number: string;
  label: string;
  short: string;
  colour: string;
  title: string;
  thesis: string;
  /** The chapter in three numbers: [value, what it measures], each one sourced in the chapter below. */
  glance: [value: string, label: string][];
  sections: [id: string, label: string][];
}

export const chapterOpen = (c: Chapter) => `
<div class="chapter" data-chapter="${c.id}" style="--chapter:${c.colour}">
<section class="opener" aria-labelledby="${c.id}-title"><div class="wrap" id="${c.id}"><div class="reveal">
<p class="kick"><span class="joint on" aria-hidden="true"></span><span class="num">${c.number}</span>${escape(c.label)}</p>
<h2 class="d2" id="${c.id}-title">${title(c.title)}</h2><p class="lede">${copy(c.thesis)}</p>
${c.glance.length ? `<ul class="glance">${c.glance.map(([v, label]) => `<li><b class="num">${escape(v)}</b><span>${copy(label)}</span></li>`).join("")}</ul>` : ""}
${c.sections.length ? `<ul class="opener-index">${c.sections.map(([id, label]) => `<li><a href="#${id}">${escape(label)}</a></li>`).join("")}</ul>` : ""}</div><span class="opener-num" aria-hidden="true">${c.number}</span></div></section>`;
export const chapterClose = "</div>";

export function section(o: {
  id: string;
  eyebrow: string;
  title: string;
  kicker?: string;
  /** Where the manual goes into it: what the link says, and the README heading it opens. */
  more?: [text: string, heading: string];
  body: string;
  layout?: "wide" | "split";
  ref: Refs;
}) {
  const head = `<p class="kick small"><span class="joint on" aria-hidden="true"></span>${escape(o.eyebrow)}</p><h3 class="d3" id="${o.id}-title">${title(o.title)}</h3>`;
  const more = o.more ? `<a class="more" href="${o.ref(o.more[1])}">${escape(o.more[0])}${icon("right")}</a>` : "";
  const kicker = o.kicker ? `<p class="kicker">${copy(o.kicker, o.ref)}</p>` : "";
  return o.layout === "split"
    ? `<section class="sec split" id="${o.id}" aria-labelledby="${o.id}-title"><div class="wrap split-grid"><div class="sec-head reveal">${head}${kicker}${more}</div><div class="sec-body">${o.body}</div></div></section>`
    : `<section class="sec" id="${o.id}" aria-labelledby="${o.id}-title"><div class="wrap"><div class="sec-head wide reveal"><div>${head}${kicker}</div>${more}</div><div class="sec-body">${o.body}</div></div></section>`;
}

/** A figure: one line that says what to do with it, the thing itself, and a footnote where one helps. */
export function figure(o: {
  name: string;
  todo: string;
  kind?: Kind;
  note?: string;
  body: string;
  className?: string;
  ref?: Refs;
}) {
  return `<figure class="fig reveal ${o.className ?? ""}" id="fig-${o.name}" data-fig="${o.name}">
<header class="fig-head"><p class="todo">${escape(o.todo)}</p>${o.kind ? `<span class="tagged ${o.kind}">${KIND[o.kind]}</span>` : ""}</header>
<div class="fig-body">${o.body}</div>${o.note ? `
<figcaption class="fig-foot">${copy(o.note, o.ref)}</figcaption>` : ""}</figure>`;
}

export const seg = (name: string, label: string, options: [value: string, text: string][], on: string) =>
  `<div class="seg" role="group" aria-label="${escape(label)}" data-seg="${name}">${options
    .map(([v, text]) => `<button type="button" data-v="${v}" aria-pressed="${v === on}">${escape(text)}</button>`)
    .join("")}</div>`;

export const range = (
  name: string,
  label: string,
  min: number,
  max: number,
  step: number,
  value: number,
  shown: string,
) =>
  `<label class="range" data-range="${name}"><span><b>${escape(label)}</b><output aria-live="off">${escape(shown)}</output></span><input type="range" aria-label="${escape(label)}" min="${min}" max="${max}" step="${step}" value="${value}" style="--p:${((value - min) / (max - min)) * 100}%"></label>`;

export const toggle = (name: string, label: string, on = false) =>
  `<button type="button" class="toggle" data-toggle="${name}" aria-pressed="${on}"><i></i>${escape(label)}</button>`;

export const read = (name: string, label: string, value: string, note = "") =>
  `<div class="read" data-read="${name}"><small>${escape(label)}</small><b>${escape(value)}</b>${note ? `<span>${copy(note)}</span>` : ""}</div>`;

/** A shell command with a copy button. The text is ours; it is escaped all the same. */
export const command = (text: string, label = "Copy command") =>
  `<div class="cmd"><pre tabindex="0"><code>${escape(text)}</code></pre><button type="button" class="copy" data-copy="${escape(text)}" aria-label="${escape(label)}">${icon("copy")}<span>Copy</span></button></div>`;
