/**
 * The live demo's collections: frankensearch's own source, the Rust standard library, and the reader's own files.
 * For each, how an item becomes one of the engine's documents (a title, which BM25 weights double, and a text the
 * model embeds) and what its result row shows. Shared by the worker, the page and the build.
 */
import type { Item as SourceItem } from "../corpus";
import { plan, type Range } from "../figures/windows";
import type { StdItem } from "../std";

export type CollectionId = "source" | "std" | "files";
export const COLLECTIONS: CollectionId[] = ["source", "std", "files"];

/** One document, as the engine indexes it and the page draws it. */
export interface Doc {
  /** Indexed as the title. */
  title: string;
  /** Indexed and embedded. */
  text: string;
  /** The small word before the name: `fn`, `struct`, a file's extension. */
  kind: string;
  name: string;
  /** The badge after the name: the crate, the module, where a window sits in its file. */
  tag: string;
  /** Where the row links; empty for the reader's own files, which stay on their machine. */
  href: string;
  /** What the row shows when the snippet marks no words. */
  blurb: string;
  /** frankensearch's source only: the file in this repository that holds the item, which the hero's map lights. */
  path?: string;
}

export const REPO = "https://github.com/Dicklesworthstone/frankensearch/blob/main/";
/** Where the standard library's items are published (the same as STD_URL in ../std.ts, which reads files). */
export const STD_DOCS = "https://doc.rust-lang.org/std/";

/** frankensearch's source: `fn rrf_fuse`, its signature and doc comment, linked to its line on GitHub. */
export function fromSource(it: SourceItem): Doc {
  const [kind, ...name] = it.title.split(" ");
  return {
    title: it.title,
    text: it.text,
    kind: kind!,
    name: name.join(" "),
    tag: it.crate,
    href: `${REPO}${it.path}#L${it.line}`,
    // The indexed text leads with the signature, then ". ", then the doc comment.
    blurb: it.text.slice(it.text.indexOf(". ") + 2),
    path: it.path,
  };
}

/** The standard library: `Vec::dedup`, its signature and the first paragraph of its docs. */
export function fromStd(it: StdItem): Doc {
  const module = it.module.split("::");
  return {
    title: it.title,
    text: it.sig ? `${it.sig}. ${it.doc}` : it.doc,
    kind: "fn",
    name: it.title,
    // The module's last part; items at the root are the primitive types' methods.
    tag: module.length > 1 ? module.at(-1)! : "primitive",
    href: STD_DOCS + it.url,
    blurb: it.doc,
  };
}

/* ---------- Your own files ---------- */

/** What the demo reads from a reader's machine: text files, within these sizes. */
export const FILES = {
  /** A larger file is skipped. */
  maxFileBytes: 1_000_000,
  /** Files past this total are skipped. */
  maxTotalBytes: 10_000_000,
  maxFiles: 2_000,
};
/** Folders a picked or dropped folder's walk leaves out: version control, dependencies and build output. */
export const SKIP_DIR = /(^|\/)(\.[^/]*|node_modules|target)\//;
/**
 * Whether a picked file sits in a folder the walk leaves out. `path` starts with the folder the reader chose, which
 * is read whatever its name (`.notes`, `target`): only the folders inside it are tested.
 */
export const leftOut = (path: string) => SKIP_DIR.test(path.slice(path.indexOf("/") + 1));

/**
 * A file's windows, cut as fsfs cuts a file for its fast model (`plan_for_chars`: 2,000 characters, 200 of
 * them shared with the next window), with no cap on their number, so every part of the file can be found.
 * Positions count characters (code points), as fsfs does.
 */
export function windowsOf(text: string): (Range & { text: string })[] {
  // Most text has no characters outside the Basic Multilingual Plane: there, code points are UTF-16 units.
  const points = /[\uD800-\uDFFF]/.test(text) ? Array.from(text) : null;
  const chars = points ? points.length : text.length;
  const slice = (a: number, b: number) => (points ? points.slice(a, b).join("") : text.slice(a, b));
  return plan(chars, Number.POSITIVE_INFINITY).map((w) => ({ ...w, text: slice(w.start, w.end) }));
}

/** One file's documents: one per window, titled with the file's path. */
export function fromFile(path: string, text: string): Doc[] {
  // The engine marks the words a snippet matched with U+0001 and U+0002 (figures/live.ts draws them): a file's own
  // (a FIX log separates its fields with U+0001) would be drawn as marks. They become spaces, one for one.
  const parts = windowsOf(text.replace(/[\u0001\u0002]/g, " "));
  const name = path.split("/").pop()!;
  const ext = name.includes(".") ? name.split(".").pop()!.toLowerCase().slice(0, 6) : "txt";
  return parts.map((w, i) => ({
    title: path,
    text: w.text,
    kind: ext,
    name: path,
    tag: parts.length > 1 ? `part ${i + 1} of ${parts.length}` : "",
    href: "",
    blurb: w.text.slice(0, 220),
  }));
}

/**
 * Whether bytes read from a file are text, and the text if so: UTF-8 (a byte-order mark is fine) with no NUL bytes.
 * Images, archives and compiled files fail one test or the other.
 */
export function asText(bytes: Uint8Array): string | null {
  if (bytes.subarray(0, 8192).includes(0)) return null;
  try {
    return new TextDecoder("utf-8", { fatal: true }).decode(bytes);
  } catch {
    return null;
  }
}
