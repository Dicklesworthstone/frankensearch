/**
 * The live demo runs frankensearch's own engine on the page. These tests run that same engine.wasm, through
 * the same WASI shim and bridge the page uses, over the same collections and model, and hold the page's
 * examples to it: every chip's answer, every row of the examples board, and the count in the board's footnote.
 */
import { describe, expect, test } from "bun:test";
import { existsSync, readFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { ConsoleStdout, File, OpenFile, PreopenDirectory, WASI } from "@bjorn3/browser_wasi_shim";
import { caller, embed, explain, index, ranks, search, type Exports } from "./client/bridge";
import { asText, fromFile, fromSource, fromStd, leftOut, windowsOf } from "./client/collections";
import { BOARD, boardRows, EXAMPLES, OWN_SET } from "./client/examples";
import { corpus } from "./corpus";
import { LIMIT, RRF_K } from "./figures/live";
import { OVERLAP, plan, WINDOW } from "./figures/windows";
import { fetchModel, manifest } from "./models";
import { stdCorpus, stdDocs } from "./std";

const web = resolve(import.meta.dir, "..");
const items = corpus();
const stdItems = stdCorpus();
const model = manifest();
const source = items.map(fromSource);
const std = stdItems.map(fromStd);

describe("the corpus", () => {
  test("is a real slice of the source: every item points at its own line", () => {
    expect(items.length).toBeGreaterThan(1500);
    for (const it of items) {
      const line = readFileSync(join(web, "..", it.path), "utf8").split("\n")[it.line - 1]!;
      expect(line).toContain(it.title.split(" ")[1]!);
    }
  });

  test("keeps items that sit behind an attribute spread over several lines", () => {
    // `#[allow(\n  clippy::...,\n)]` above `pub fn rrf_fuse` used to hide it, and eight others with it.
    expect(items.some((it) => it.title === "fn rrf_fuse" && it.path.endsWith("fusion/src/rrf.rs"))).toBe(true);
  });
});

describe("the standard library collection", () => {
  test("is well formed: unique titles, a signature or docs for each, and links into doc.rust-lang.org/std", () => {
    expect(stdItems.length).toBeGreaterThan(2000);
    expect(new Set(stdItems.map((it) => it.title)).size).toBe(stdItems.length);
    for (const it of stdItems) {
      expect(it.title).toMatch(/^\w+(::\w+)+$/);
      expect(it.module).toStartWith("std");
      expect(it.doc.length).toBeGreaterThan(0);
      // Plain text: no markup or entities left over from the HTML (a type such as Cow<str> is fine).
      expect(it.doc).not.toMatch(/<\/?(a|code|span|p|div|em|strong|br|pre)\b[^>]*>|&(lt|gt|amp|quot|#\d+);/);
      expect(it.url).not.toMatch(/^https?:|^\//);
    }
  });

  test("every link lands on its item: a method's anchor is on its page, a function is its own page", () => {
    const dir = stdDocs();
    const pages = new Map<string, string>();
    const page = (p: string) => pages.get(p) ?? pages.set(p, readFileSync(join(dir, p), "utf8")).get(p)!;
    for (const it of stdItems) {
      const [path, anchor] = it.url.split("#") as [string, string | undefined];
      expect(existsSync(join(dir, path))).toBe(true);
      const name = it.title.split("::").at(-1)!;
      if (anchor) {
        expect(anchor).toMatch(new RegExp(`^(ty)?method\\.${name}$`));
        expect(page(path)).toContain(`id="${anchor}"`);
      } else {
        expect(path).toEndWith(`/fn.${name}.html`);
      }
    }
  });
});

describe("your own files", () => {
  test("are cut into windows exactly as fsfs's plan_for_chars cuts them, with no cap", () => {
    for (const chars of [0, 1, 1_999, 2_000, 2_001, 3_800, 3_801, 5_000, 90_872, 1_000_000]) {
      const text = "abcdefghij".repeat(Math.ceil(chars / 10)).slice(0, chars);
      const windows = windowsOf(text);
      expect(windows.map(({ start, end }) => ({ start, end }))).toEqual(plan(chars, Number.POSITIVE_INFINITY));
      expect(windows[0]!.start).toBe(0);
      expect(windows.at(-1)!.end).toBe(chars);
      windows.forEach((w, i) => {
        expect(w.text).toBe(text.slice(w.start, w.end));
        expect(w.end - w.start).toBeLessThanOrEqual(WINDOW);
        // Each window shares at least the overlap with the next, so nothing between them is lost.
        if (i > 0) expect(windows[i - 1]!.end - w.start).toBeGreaterThanOrEqual(Math.min(OVERLAP, chars));
      });
    }
    // fsfs's own numbers: 5,000 characters make windows at 0, 1,800 and 3,000 (the last is pinned to the end).
    expect(windowsOf("x".repeat(5_000)).map((w) => w.start)).toEqual([0, 1_800, 3_000]);
  });

  test("count characters, not UTF-16 units, as fsfs does", () => {
    const text = "😀".repeat(2_500);
    const windows = windowsOf(text);
    expect(windows.map(({ start, end }) => [start, end])).toEqual([[0, 2_000], [500, 2_500]]);
    expect(Array.from(windows[0]!.text).length).toBe(2_000);
    expect(windows[1]!.text).toBe("😀".repeat(2_000));
  });

  test("name each window by its file and place, and read only text", () => {
    const docs = fromFile("notes/plan.md", "word ".repeat(1_000));
    expect(docs.map((d) => d.tag)).toEqual(["part 1 of 3", "part 2 of 3", "part 3 of 3"]);
    expect(docs.every((d) => d.title === "notes/plan.md" && d.kind === "md" && d.href === "")).toBe(true);
    expect(fromFile("short.txt", "one line")[0]!.tag).toBe("");
    // A byte-order mark is read and dropped.
    expect(asText(new TextEncoder().encode("\uFEFFplain text, ok"))).toBe("plain text, ok");
    expect(asText(new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x00, 0x1a]))).toBeNull();
    expect(asText(new Uint8Array([0x66, 0xff, 0xfe, 0x67]))).toBeNull();
  });

  test("keep no U+0001 or U+0002 of their own: the engine marks matched words with them", () => {
    // A FIX log separates its fields with U+0001. Each becomes a space, so the windows fall where they did.
    const log = "8=FIX.4.2\u00019=65\u000135=A\u0002".repeat(300);
    const docs = fromFile("orders.log", log);
    expect(docs.map((d) => d.text).join("")).not.toMatch(/[\u0001\u0002]/);
    expect(docs.length).toBe(windowsOf(log).length);
    expect(docs[0]!.text.slice(0, 18)).toBe("8=FIX.4.2 9=65 35=");
  });

  test("leave out version control, dependencies and build output inside a chosen folder, not the folder itself", () => {
    for (const path of ["notes/.git/HEAD", "app/node_modules/x/index.js", "crate/target/debug/out.txt", "a/b/.cache/c.txt"]) expect(leftOut(path)).toBe(true);
    // A folder the reader chose is read whatever its name; so is a single file.
    for (const path of [".notes/today.md", "target/report.txt", "node_modules/readme.md", "notes/plan.md", ".env", "Pasted text"]) expect(leftOut(path)).toBe(false);
  });
});

// The engine, as the page runs it: both ready collections indexed, then the registered potion-base-8M model
// (verified against the Rust manifest's SHA-256s, fetched once and cached) loaded and embedding them.
const files = new Map();
const wasi = new WASI([], [], [new OpenFile(new File([])), ConsoleStdout.lineBuffered(() => {}), ConsoleStdout.lineBuffered(() => {}), new PreopenDirectory("/model", files)], { debug: false });
const instance = new WebAssembly.Instance(new WebAssembly.Module(readFileSync(join(web, "wasm/pkg/engine.wasm"))), { wasi_snapshot_preview1: wasi.wasiImport });
wasi.initialize(instance as never);
const call = caller(instance.exports as Exports);
index(call, "source", source);
index(call, "std", std);
// Keyword search runs before the model is loaded, as it does on the page.
const beforeModel = search(call, "source", source, "rrf_fuse", LIMIT, RRF_K);
for (const { file, bytes } of (await fetchModel(model)).files) files.set(file.name, new File(bytes, { readonly: true }));
const loaded = call("fs_load_model", "/model");
embed(call, "source");
embed(call, "std");

describe("the engine", () => {
  test("finds a name by keyword before the model is loaded", () => {
    expect(beforeModel.class).toBe("Identifier");
    expect(beforeModel.semantic).toEqual([]);
    expect(source[Number(beforeModel.lexical[0]!.id)]!.title).toStartWith("fn rrf_fuse");
  });

  test("passes a query through Quill's query_text first, so a path such as HashMap::entry finds keyword hits", () => {
    for (const q of ["HashMap::entry", "fs::metadata", "Path::extension"]) {
      const r = search(call, "std", std, q, LIMIT, RRF_K);
      expect(r.lexicalTotal).toBeGreaterThan(0);
      expect(std[Number(r.lexical[0]!.id)]!.title).toBe(q);
    }
  });

  test("admits the registered model and finds intent that keyword search does not return", () => {
    expect(loaded.id).toBe("potion-base-8m");
    const r = search(call, "source", source, "stop work when the caller cancels", LIMIT, RRF_K);
    expect(r.class).toBe("NaturalLanguage");
    expect(source[Number(r.fused[0]!.id)]!.title).toBe("fn with_cancellation");
    expect(r.fused.some((h) => h.lexicalRank == null)).toBe(true);
  });

  for (const c of ["source", "std"] as const)
    for (const { q, target } of EXAMPLES[c])
      test(`the chip "${q}" puts ${target} in the hybrid top 3 (${c})`, () => {
        const docs = c === "source" ? source : std;
        const r = search(call, c, docs, q, LIMIT, RRF_K);
        expect(r.fused.slice(0, 3).map((h) => docs[Number(h.id)]!.title)).toContain(target);
      });

  test("every row of the examples board ranks exactly as the board says", () => {
    const got = ranks(call, BOARD.collection === "std" ? "std" : "source", std, boardRows(), BOARD.limit, RRF_K).ranks;
    const want = boardRows().map(({ keyword, meaning, hybrid }) => ({ keyword, meaning, hybrid }));
    expect(got).toEqual(want);
    // And each group shows what its heading says: hybrid finds every answer in its top 3, the weak side does not.
    const weak = (r: number | null) => r === null || r > 3;
    for (const row of BOARD.groups[0]!.rows) expect(row.hybrid! <= 3 && weak(row.keyword)).toBe(true);
    for (const row of BOARD.groups[1]!.rows) expect(row.hybrid! <= 3 && weak(row.meaning)).toBe(true);
  });

  test("the board's footnote: first place on the fifteen questions about the source", () => {
    const first = { hybrid: 0, keyword: 0, meaning: 0 };
    for (const { q, target, path } of OWN_SET.questions) {
      const r = call("fs_search", JSON.stringify({ collection: "source", q, limit: 10, k: RRF_K }));
      const right = (h: { id: string } | undefined) => {
        const it = h && items[Number(h.id)];
        return !!it && it.title === target && (!path || it.path.includes(path));
      };
      if (right(r.fused[0])) first.hybrid++;
      if (right(r.lexical[0])) first.keyword++;
      if (right(r.semantic[0])) first.meaning++;
    }
    expect(first).toEqual(OWN_SET.first);
  });

  test("a hybrid result taken apart adds up: BM25 by word to its keyword score, 1/(K + rank) to its fused score", () => {
    for (const [c, docs] of [["source", source], ["std", std]] as const)
      for (const { q } of EXAMPLES[c]) {
        const r = search(call, c, docs, q, LIMIT, RRF_K);
        for (const h of r.fused) {
          const share = (rank: number | null | undefined) => (rank == null ? 0 : 1 / (RRF_K + rank + 1));
          expect(Math.abs(share(h.lexicalRank) + share(h.semanticRank) - h.score)).toBeLessThan(1e-9);
          if (h.lexicalRank == null) continue;
          const x = explain(call, c, q, h.id);
          const sum = x.terms.reduce((s, t) => s + t.score, 0);
          expect(Math.abs(sum - h.lexicalScore!)).toBeLessThan(1e-3);
          expect(Math.abs(x.score - h.lexicalScore!)).toBeLessThan(1e-3);
        }
      }
  });

  test("finds a passage deep inside a long file of your own", () => {
    const filler = "The quick brown fox jumps over the lazy dog. ".repeat(2_000);
    const text = `${filler}The lighthouse keeper logs every passing ship in a red ledger. ${filler}`;
    const docs = fromFile("long/story.txt", text);
    index(call, "files", docs);
    embed(call, "files");
    const r = search(call, "files", docs, "lighthouse ledger", LIMIT, RRF_K);
    const at = text.indexOf("lighthouse");
    const hit = windowsOf(text)[Number(r.fused[0]!.id)]!;
    expect(hit.start <= at && at < hit.end).toBe(true);
    expect(r.fused[0]!.tag).toMatch(/^part \d+ of \d+$/);
  });

  test("marks only the matched words in a snippet of a file that had control characters of its own", () => {
    const docs = fromFile("orders.log", "8=FIX.4.2\u000135=D\u000158=lighthouse order\u0002\u000110=128\u0001");
    index(call, "files", docs);
    const r = search(call, "files", docs, "lighthouse", LIMIT, RRF_K);
    const snippet = r.fused[0]!.snippet!;
    expect([...snippet.matchAll(/\u0001([^\u0001\u0002]*)\u0002/g)].map((m) => m[1])).toEqual(["lighthouse"]);
    expect(snippet.replace(/\u0001lighthouse\u0002/, "")).not.toMatch(/[\u0001\u0002]/);
  });
});
