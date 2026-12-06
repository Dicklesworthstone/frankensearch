/**
 * The live demo's corpus: every documented public function and type in frankensearch's shipping crates,
 * read from the source at build time. Each entry is one item: its name (indexed as the title, which BM25
 * weights double), its signature and its doc comment.
 */
import { readFileSync } from "node:fs";
import { join, resolve } from "node:path";

const repo = resolve(import.meta.dir, "../..");
/** Crates that ship in the library or fsfs. The conformance gauntlet, ops console and TUI are left out. */
const CRATES = ["core", "embed", "index", "lexical", "quill", "fusion", "rerank", "storage", "durability", "fsfs"];

export interface Item {
  /** `kind name`, e.g. `fn rrf_fuse`. */
  title: string;
  crate: string;
  path: string;
  line: number;
  /** Signature line, then the doc comment, as indexed. */
  text: string;
}

/** Functions and types; constants and modules read as labels more than as code to find. */
const ITEM = /^pub (?:async )?(?:const )?(?:unsafe )?(fn|struct|enum|trait|type) ([A-Za-z_][A-Za-z0-9_]*)/;
/** A doc comment shorter than this is a label ("Returns the count."), not a description. */
const MIN_DOC = 60;
/** Markdown in doc comments: code spans, links and emphasis read as their words. */
const plain = (s: string) =>
  s
    .replace(/\[`?([^\]`]+)`?\]\([^)]*\)/g, "$1")
    .replace(/\[`?([^\]`]+)`?\]/g, "$1")
    .replace(/`/g, "")
    .replace(/\*\*?([^*]+)\*\*?/g, "$1")
    .replace(/\s+/g, " ")
    .trim();

/** How many square brackets a line leaves open, not counting those inside string literals. */
const depth = (line: string) => {
  let n = 0;
  let quoted = false;
  for (let i = 0; i < line.length; i++) {
    const c = line[i];
    if (quoted) {
      if (c === "\\") i++;
      else if (c === '"') quoted = false;
    } else if (c === '"') quoted = true;
    else if (c === "[") n++;
    else if (c === "]") n--;
  }
  return n;
};

export function corpus(): Item[] {
  const items: Item[] = [];
  for (const crate of CRATES) {
    const dir = join(repo, "crates", `frankensearch-${crate}`, "src");
    for (const file of new Bun.Glob("**/*.rs").scanSync(dir)) {
      if (/(^|\/)(tests?|benches?)(\/|\.rs$)|_tests?\.rs$|bench/.test(file)) continue;
      const lines = readFileSync(join(dir, file), "utf8").split("\n");
      let doc: string[] = [];
      let inTests = false;
      /** Brackets still open in an attribute that spans lines, such as `#[instrument(\n  skip(a),\n)]`. */
      let open = 0;
      lines.forEach((raw, i) => {
        const line = raw.trim();
        if (line.startsWith("#[cfg(test)]")) inTests = true;
        if (inTests) return;
        if (open > 0) return void (open += depth(line));
        if (line.startsWith("///")) return void doc.push(line.slice(3).trim());
        if (line.startsWith("#[")) return void (open = depth(line));
        if (line === "") return;
        const m = line.match(ITEM);
        const text = plain(doc.join(" "));
        if (m && text.length >= MIN_DOC) {
          const signature = line.replace(/\s*\{\s*$/, "").replace(/\s+/g, " ").slice(0, 160);
          items.push({
            title: `${m[1]} ${m[2]}`,
            crate,
            path: `crates/frankensearch-${crate}/src/${file}`,
            line: i + 1,
            text: `${signature}. ${text.slice(0, 520)}`,
          });
        }
        doc = [];
      });
    }
  }
  return items;
}

if (import.meta.main) {
  const items = corpus();
  const bytes = JSON.stringify(items).length;
  const by = Object.entries(Object.groupBy(items, (i) => i.crate)).map(([c, v]) => `${c} ${v!.length}`);
  console.log(`${items.length} items, ${(bytes / 1024).toFixed(0)} KB JSON: ${by.join(", ")}`);
  for (const i of items.filter((i) => /rrf_fuse|fn checkpoint|repair/.test(i.title)).slice(0, 3)) console.log(i);
}
