/**
 * The live demo's second collection: the Rust standard library, read at build time from rustdoc's HTML as
 * rustup installs it (the rust-docs component). Documentation excerpts © The Rust Project Developers,
 * MIT or Apache-2.0; the demo's footnote says so and links both licences.
 *
 * One item per stable, documented inherent method, trait method (from the trait's own page) and free
 * function: what a programmer would type (`Vec::dedup`), its signature and the first paragraph of its
 * docs. Trait impls on types and "methods from Deref" are left out: they repeat docs that already have a
 * home (Vec's slice methods live on `slice`, `clone` lives on `Clone`). Nightly-only and deprecated items
 * are dropped. Families that repeat the same methods (the twelve integer types, the integer atomics,
 * f32 and f64) keep one item per method name, from a representative type.
 *
 * The docs come from one pinned toolchain, so the collection, and every rank the page states about it, is
 * the same on every build. Set RUST_STD_DOCS to read another copy of the same docs.
 *
 *   bun src/std.ts      prints the collection's size and a few items
 */
import { existsSync, readFileSync, readdirSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";

/** The toolchain whose std docs the collection is read from (`rustup component add rust-docs --toolchain …`). */
export const TOOLCHAIN = "nightly-2026-09-21";
/** Where each item's `url` is published. */
export const STD_URL = "https://doc.rust-lang.org/std/";

export interface StdItem {
  /** What a programmer would type: `Vec::dedup`, `str::split_whitespace`, `fs::read_to_string`. */
  title: string;
  /** Module path, e.g. `std::vec`. */
  module: string;
  /** Signature without `pub`/`const` and without its where clause; empty if it would not fit cleanly. */
  sig: string;
  /** First paragraph of the docs, plain text. */
  doc: string;
  /** Relative to STD_URL, with the item's anchor. */
  url: string;
}

/** The pinned toolchain's std docs, or RUST_STD_DOCS. */
export function stdDocs(): string {
  if (process.env.RUST_STD_DOCS) return process.env.RUST_STD_DOCS;
  const toolchains = join(process.env.RUSTUP_HOME ?? join(homedir(), ".rustup"), "toolchains");
  const name = existsSync(toolchains) ? readdirSync(toolchains).find((d) => d.startsWith(`${TOOLCHAIN}-`)) : undefined;
  const dir = name && join(toolchains, name, "share/doc/rust/html/std");
  if (!dir || !existsSync(join(dir, "index.html")))
    throw new Error(`The Rust std collection is read from the ${TOOLCHAIN} docs: rustup toolchain install ${TOOLCHAIN} --component rust-docs (or set RUST_STD_DOCS)`);
  return dir;
}

/** Never indexed: nightly-only or platform-intrinsic modules. */
const SKIP_MODULES = /^(intrinsics|simd|arch|autodiff|offload|unsafe_binder|field|async_iter|range|bstr|random|from|view|f16|f128|assert_matches|pat)(\/|$)/;

/** Representative order for repeated families: the first page that has a method name keeps it. */
const FAMILIES: string[][] = [
  ["u32", "i64", "u8", "usize", "u64", "i32", "u16", "u128", "i8", "i16", "i128", "isize"].map((t) => `primitive.${t}.html`),
  ["f64", "f32"].map((t) => `primitive.${t}.html`),
  ["AtomicUsize", "AtomicU64", "AtomicI64", "AtomicU32", "AtomicI32", "AtomicIsize", "AtomicU8", "AtomicI8", "AtomicU16", "AtomicI16"].map((t) => `sync/atomic/struct.${t}.html`),
];

const ENTITIES: Record<string, string> = { amp: "&", lt: "<", gt: ">", quot: '"', apos: "'", nbsp: " " };
const decode = (s: string) =>
  s.replace(/&(#x[0-9a-fA-F]+|#\d+|[a-z]+);/g, (m, e: string) =>
    e[0] === "#" ? String.fromCodePoint(e[1] === "x" ? parseInt(e.slice(2), 16) : Number(e.slice(1))) : (ENTITIES[e] ?? m),
  );
const text = (html: string) => decode(html.replace(/<wbr>/g, "").replace(/<[^>]+>/g, "")).replace(/\s+/g, " ").trim();
const noWhere = (html: string) => html.replace(/<div class="where">[\s\S]*?<\/div>/g, "");
const signature = (html: string) => {
  // `ⓘ` is rustdoc's notable-traits tooltip button, not part of the signature.
  const s = text(noWhere(html).replace(/<a [^>]*class="tooltip"[^>]*>[\s\S]*?<\/a>/g, ""))
    .replace(/\s*ⓘ/g, "")
    .replace(/^pub(\([^)]*\))? /, "")
    .replace(/^const /, "")
    .replace(/ (const|const unsafe) fn /, " fn ");
  return s.length <= 160 ? s : "";
};
/** First <p> of the first docblock at or after `from`. */
function firstParagraph(html: string, from = 0): string {
  const at = html.indexOf('<div class="docblock">', from);
  if (at < 0) return "";
  const m = /<p>([\s\S]*?)<\/p>/.exec(html.slice(at));
  return m ? text(m[1]!) : "";
}
const unstable = (html: string) => /class="stab (unstable|deprecated)"/.test(html);

/** Strips `impl<...>` and returns the implemented-on type, e.g. `Vec<T, A>`, `[T]`, `u32`. */
function selfType(header: string): string {
  let s = header.replace(/^(unsafe )?impl/, "");
  if (s.startsWith("<")) {
    let depth = 0;
    for (let i = 0; i < s.length; i++) {
      if (s[i] === "<") depth++;
      else if (s[i] === ">" && s[i - 1] !== "-") depth--;
      if (depth === 0) {
        s = s.slice(i + 1);
        break;
      }
    }
  }
  return s.trim();
}

interface Raw extends StdItem {
  typeName: string;
  page: string;
  method: string;
}

/** Inherent methods of a struct, enum, union or primitive page. */
function typeMethods(page: string, html: string, module: string): Raw[] {
  const kind = page.split("/").pop()!.split(".")[0]!;
  const name = page.split("/").pop()!.split(".")[1]!;
  if (kind === "primitive" && ["tuple", "unit", "never", "reference", "fn"].includes(name)) return [];
  const decl = html.indexOf("item-decl");
  const firstH2 = html.indexOf("<h2", decl > 0 ? decl : 0);
  const topDoc = html.indexOf('class="toggle top-doc"');
  if (unstable(html.slice(decl > 0 ? decl : 0, topDoc > 0 ? topDoc : firstH2))) return [];
  const start = html.indexOf('id="implementations-list"');
  if (start < 0) return [];
  const end = html.indexOf("<h2", start);
  const region = html.slice(start, end < 0 ? html.length : end);
  const accept = (self: string) => {
    if (kind !== "primitive") return self === name || self.startsWith(`${name}<`);
    if (name === "slice") return /^\[[^;]*\]$/.test(self);
    if (name === "array") return /^\[.*; .*\]$/.test(self);
    if (name === "pointer") return /^\*(const|mut) /.test(self);
    return self === name;
  };
  const out: Raw[] = [];
  let ok = false;
  for (const chunk of region.split('<section id="').slice(1)) {
    const id = chunk.slice(0, chunk.indexOf('"'));
    if (id.startsWith("impl-")) {
      const h3 = /<h3 class="code-header">([\s\S]*?)<\/h3>/.exec(chunk);
      ok = !!h3 && accept(selfType(text(noWhere(h3[1]!))));
      continue;
    }
    if (!ok || !id.startsWith("method.")) continue;
    const h4 = /<h4 class="code-header">([\s\S]*?)<\/h4>/.exec(chunk);
    if (!h4) continue;
    const docAt = chunk.indexOf('<div class="docblock">');
    if (unstable(chunk.slice(0, docAt < 0 ? chunk.length : docAt))) continue;
    const doc = firstParagraph(chunk);
    if (!doc) continue;
    const method = id.slice("method.".length).replace(/-\d+$/, "");
    // NonZero, Wrapping, Saturating, Box... repeat a method once per impl block (`abs`, `abs-1`, ...): keep the first.
    if (out.some((o) => o.method === method)) continue;
    out.push({ title: `${name}::${method}`, module, sig: signature(h4[1]!), doc, url: `${page}#${id}`, typeName: name, page, method });
  }
  return out;
}

/** Required and provided methods on a trait's own page. */
function traitMethods(page: string, html: string, module: string): Raw[] {
  const name = page.split("/").pop()!.split(".")[1]!;
  const decl = html.indexOf("item-decl");
  const topDoc = html.indexOf('class="toggle top-doc"');
  if (unstable(html.slice(decl, topDoc > decl ? topDoc : html.indexOf("<h2", decl)))) return [];
  const out: Raw[] = [];
  for (const sec of ["required-methods", "provided-methods"]) {
    const start = html.indexOf(`<h2 id="${sec}"`);
    if (start < 0) continue;
    const end = html.indexOf("<h2", start + 4);
    const region = html.slice(start, end < 0 ? html.length : end);
    for (const chunk of region.split('<section id="').slice(1)) {
      const id = chunk.slice(0, chunk.indexOf('"'));
      if (!/^(ty)?method\./.test(id)) continue;
      const h4 = /<h4 class="code-header">([\s\S]*?)<\/h4>/.exec(chunk);
      if (!h4) continue;
      const docAt = chunk.indexOf('<div class="docblock">');
      if (unstable(chunk.slice(0, docAt < 0 ? chunk.length : docAt))) continue;
      const doc = firstParagraph(chunk);
      if (!doc) continue;
      const method = id.replace(/^(ty)?method\./, "").replace(/-\d+$/, "");
      out.push({ title: `${name}::${method}`, module, sig: signature(h4[1]!), doc, url: `${page}#${id}`, typeName: name, page, method });
    }
  }
  return out;
}

/** A free function's own page. */
function freeFunction(page: string, html: string, module: string): Raw[] {
  const name = page.split("/").pop()!.split(".")[1]!;
  const decl = /<pre class="rust item-decl"><code>([\s\S]*?)<\/code><\/pre>/.exec(html);
  if (!decl) return [];
  const after = decl.index + decl[0].length;
  const topDoc = html.indexOf('class="toggle top-doc"', after);
  if (unstable(html.slice(after, topDoc > 0 ? topDoc : html.indexOf("<h2", after)))) return [];
  const doc = firstParagraph(html, after);
  if (!doc) return [];
  // `fs::chown` would read as std::fs; platform functions keep their platform: `unix::fs::chown`.
  const last = module.startsWith("std::os::") ? module.slice("std::os::".length) : module.split("::").pop()!;
  // A free function has a page of its own; methods are anchors on their type's or trait's page.
  return [{ title: `${last}::${name}`, module, sig: signature(decl[1]!), doc, url: page, typeName: last, page, method: name }];
}

function extract(dir: string): Raw[] {
  const raw: Raw[] = [];
  // Sorted, so the walk (and the collection) is the same on every file system.
  for (const page of [...new Bun.Glob("**/*.html").scanSync(dir)].sort()) {
    const kind = page.split("/").pop()!.split(".")[0]!;
    if (!["struct", "enum", "union", "primitive", "trait", "fn"].includes(kind)) continue;
    if (SKIP_MODULES.test(page)) continue;
    const at = page.lastIndexOf("/");
    const module = ["std", ...(at > 0 ? page.slice(0, at).split("/") : [])].join("::");
    const html = readFileSync(join(dir, page), "utf8");
    if (kind === "trait") raw.push(...traitMethods(page, html, module));
    else if (kind === "fn") raw.push(...freeFunction(page, html, module));
    else raw.push(...typeMethods(page, html, module));
  }
  return raw;
}

/** Re-exported pages (collections::HashMap and collections::hash_map::HashMap) appear twice: keep the shorter URL. */
function dedupeReexports(raw: Raw[]): Raw[] {
  const best = new Map<string, Raw>();
  for (const r of raw) {
    const key = `${r.title}\u0000${r.doc}\u0000${r.sig}`;
    const have = best.get(key);
    if (!have || r.url.length < have.url.length || (r.url.length === have.url.length && r.url < have.url)) best.set(key, r);
  }
  return [...best.values()];
}

/** In each family, a method name is kept only from the first page (in representative order) that has it. */
function dedupeFamilies(raw: Raw[]): Raw[] {
  const famOf = new Map<string, { fam: number; order: number }>();
  FAMILIES.forEach((pages, fam) => pages.forEach((p, order) => famOf.set(p, { fam, order })));
  const winner = new Map<string, number>();
  for (const r of raw) {
    const f = famOf.get(r.page);
    if (f) winner.set(`${f.fam}:${r.method}`, Math.min(winner.get(`${f.fam}:${r.method}`) ?? Infinity, f.order));
  }
  const seen = new Set<string>();
  return raw.filter((r) => {
    const f = famOf.get(r.page);
    if (!f) return true;
    const key = `${f.fam}:${r.method}`;
    if (winner.get(key) !== f.order || seen.has(key)) return false;
    seen.add(key);
    return true;
  });
}

/** Type names used in more than one module (IntoIter, Iter, Drain...) get their module's last segment. */
function disambiguate(items: Raw[]): void {
  const modulesOf = new Map<string, Set<string>>();
  for (const r of items) {
    if (r.page.includes("/fn.")) continue;
    (modulesOf.get(r.typeName) ?? modulesOf.set(r.typeName, new Set()).get(r.typeName)!).add(r.module);
  }
  for (const r of items) {
    if (r.page.includes("/fn.") || r.page.startsWith("primitive.")) continue;
    if ((modulesOf.get(r.typeName)?.size ?? 0) > 1) r.title = `${r.module.split("::").pop()}::${r.title}`;
  }
  // Free functions whose `last::name` repeats across modules get the whole path after `std::`.
  const count = new Map<string, number>();
  for (const r of items) count.set(r.title, (count.get(r.title) ?? 0) + 1);
  for (const r of items) if (r.page.includes("/fn.") && count.get(r.title)! > 1) r.title = `${r.module.replace(/^std::/, "")}::${r.method}`;
  // Still repeated (os::unix::fs::OpenOptionsExt and os::windows::fs::OpenOptionsExt): the whole path.
  count.clear();
  for (const r of items) count.set(r.title, (count.get(r.title) ?? 0) + 1);
  for (const r of items) {
    if (count.get(r.title)! > 1 && !r.page.includes("/fn.")) r.title = `${r.module.replace(/^std::/, "")}::${r.typeName}::${r.method}`;
  }
}

/** The collection, sorted by URL. */
export function stdCorpus(dir = stdDocs()): StdItem[] {
  const kept = dedupeFamilies(dedupeReexports(extract(dir)));
  disambiguate(kept);
  kept.sort((a, b) => a.url.localeCompare(b.url));
  return kept.map(({ title, module, sig, doc, url }) => ({ title, module, sig, doc, url }));
}

if (import.meta.main) {
  const items = stdCorpus();
  const json = JSON.stringify(items);
  console.log(`${items.length} items, ${(json.length / 1024).toFixed(0)} KB JSON, ${(Bun.gzipSync(json).length / 1024).toFixed(0)} KB gzipped`);
  for (const t of ["Vec::dedup", "str::split_whitespace", "fs::read_to_string", "HashMap::entry", "Path::extension"])
    console.log(items.find((i) => i.title === t) ?? `MISSING ${t}`);
}
