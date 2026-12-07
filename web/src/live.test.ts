/**
 * The live demo runs frankensearch's own engine on the page. These tests run that same engine.wasm, through
 * the same WASI shim and bridge the page uses, over the same collections and model, and hold the page's
 * examples to it: every chip's answer, every row of the examples board, and the count in the board's footnote.
 * The smaller figures ask the same engine too, and so do their tests: the fusion figure's merge, the identity
 * figure's fields and verdicts, and the precision figure's sizes and its 91 questions.
 */
import { describe, expect, test } from "bun:test";
import { existsSync, readFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { ConsoleStdout, File, OpenFile, PreopenDirectory, WASI } from "@bjorn3/browser_wasi_shim";
import { caller, embed, explain, FORMATS, fuse, identity, index, precision, ranks, search, SCAN, type Exports } from "./client/bridge";
import { asText, fromFile, fromSource, fromStd, leftOut, windowsOf } from "./client/collections";
import { BOARD, boardRows, EXAMPLES, HERO_ONE, OWN_SET, PRECISION_SET } from "./client/examples";
import { fuseDocs } from "./chapters/passes";
import { lists, merged, order, readout, type Doc } from "./figures/fuse";
import { CANDIDATES, FIELDS, INDEX_MODEL } from "./figures/identity";
import { against, PRECISION_CHIPS, PRECISION_COLLECTION } from "./figures/precision";
import { ASK, asRecorded, fileOf, lit, liveTally } from "./figures/map";
import map from "./recorded/map.json";
import { key, type Recorded } from "./hits";
import recorded from "./recorded/searches.json";
import { corpus } from "./corpus";
import { LIMIT, RRF_K, summary, summaryLine } from "./figures/live";
import { time } from "./figures/lib";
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
// The hero's console asks the same way, before the reader adds meaning and after.
const HERO_Q = "stop work when the caller cancels";
const heroKeyword = search(call, "source", source, HERO_Q, ASK.limit, ASK.k);
const heroOne = search(call, "source", source, HERO_ONE, ASK.limit, ASK.k);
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

describe("the hero's own question", () => {
  test("every item in frankensearch's source lights its own file on the map", () => {
    const files = new Set<string>();
    items.forEach((it, n) => {
      // The engine's rows carry the item's path (fromSource), and the map holds that file: re-record map.json
      // (src/record-map.ts) when a new source file appears.
      expect(source[n]!.path).toBe(it.path);
      const i = fileOf(it.path);
      expect(i, `${it.path} is not on the map`).toBeDefined();
      expect(map.files[i!]).toBe(it.path);
      files.add(it.path);
    });
    expect(items.length).toBeGreaterThan(1500);
    expect(files.size).toBeGreaterThan(150);
  });

  test("asks as the live demo merges, for as many results as each recorded search holds", () => {
    expect(ASK.k).toBe(RRF_K);
    for (const q of recorded.queries as Recorded[]) {
      expect(q.initial.length).toBe(ASK.limit);
      expect(q.refined.length).toBe(ASK.limit);
    }
  });

  test("before the model, every result is a keyword result, and each lights a file on the map", () => {
    const hits = asRecorded(heroKeyword);
    expect(heroKeyword.fused.length).toBe(ASK.limit);
    expect(hits.length).toBe(heroKeyword.fused.length);
    expect(liveTally(heroKeyword)).toEqual({ results: ASK.limit, keyword: ASK.limit, meaning: 0, both: 0 });
    const files = lit(hits);
    expect(files.size).toBeGreaterThan(1);
    // One entry per file, at its best rank, and no file twice.
    expect([...files.values()].every((f) => f.src === "keyword")).toBe(true);
    expect(new Set([...files.keys()]).size).toBe(files.size);
    expect(Math.min(...[...files.values()].map((f) => f.rank))).toBe(0);
  });

  test("before the model, the question smoke.ts types to see \"1 result\" has exactly one", () => {
    expect(liveTally(heroOne)).toEqual({ results: 1, keyword: 1, meaning: 0, both: 0 });
    expect(lit(asRecorded(heroOne)).size).toBe(1);
  });

  test("with the model, meaning joins in: the files light by keyword, meaning or both, and the answer changes", () => {
    const r = search(call, "source", source, HERO_Q, ASK.limit, ASK.k);
    const t = liveTally(r);
    expect(t.results).toBe(ASK.limit);
    expect(t.both + t.keyword + t.meaning).toBe(ASK.limit);
    expect(t.both).toBeGreaterThan(0);
    expect(t.meaning).toBeGreaterThan(0);
    // Meaning puts with_cancellation first; keyword alone did not.
    expect(source[Number(r.fused[0]!.id)]!.title).toBe("fn with_cancellation");
    expect(source[Number(heroKeyword.fused[0]!.id)]!.title).not.toBe("fn with_cancellation");
    const first = lit(asRecorded(r));
    const top = [...first].find(([, f]) => f.rank === 0)!;
    expect(map.files[top[0]]).toEndWith("/cancellation.rs");
  });
});

describe("the fusion figure", () => {
  // rrf_fuse over the figure's two lists, the eight documents back in its order.
  const real = (docs: Doc[], k: number) => {
    const { lexical, semantic } = lists(docs);
    return merged(docs, fuse(call, lexical, semantic, lexical.length + semantic.length, k).hits);
  };
  const docsOf = (q: Recorded) => q.initial.map((h) => ({ k: key(h), p: h.path, l: h.lex, s: h.sem }));

  test("at K = 60, rrf_fuse puts every recorded search's first ranking in fsfs's order, with fsfs's scores to six decimals", () => {
    for (const q of recorded.queries as Recorded[]) {
      const got = real(docsOf(q), 60);
      expect(got.map((m) => m.d.k)).toEqual(q.initial.map(key));
      got.forEach((m, i) => expect(m.v).toBeCloseTo(q.initial[i]!.score, 6));
    }
  });

  test("its JavaScript stand-in, drawn before the engine starts, merges exactly as rrf_fuse at every K the slider offers", () => {
    for (const q of recorded.queries as Recorded[])
      for (let k = 1; k <= 200; k++) {
        const docs = docsOf(q);
        const got = real(docs, k);
        const js = order(docs, k);
        expect(js.map((m) => m.d.k)).toEqual(got.map((m) => m.d.k));
        js.forEach((m, i) => expect(m.v).toBe(got[i]!.v));
      }
  });

  test("dragging K reorders the figure's eight: a small K lets a single first place climb", () => {
    expect(readout(real(fuseDocs, 60), 60)).toContain("the 3 documents found by both searches hold the top 3 places");
    const climbs = Array.from({ length: 200 }, (_, i) => i + 1).filter((k) => readout(real(fuseDocs, k), k).includes("climbs above"));
    expect(climbs.length).toBeGreaterThan(0);
    expect(climbs[0]).toBe(1);
  });
});

describe("the identity figure", () => {
  const check = (query: string) => identity(call, INDEX_MODEL, query);

  test("lists every field of EmbeddingSpaceIdentityV1 a model records: the 16 the chapter's opener counts", () => {
    const fields = check(INDEX_MODEL).fields.filter((f) => f !== "schema_version");
    expect(FIELDS.map(([f]) => f).sort()).toEqual([...fields].sort());
    expect(FIELDS.length).toBe(16);
  });

  test("the same model is admitted as the same producer", () => {
    const r = check(INDEX_MODEL);
    expect(r.differs).toEqual([]);
    expect(r.verdict).toEqual({ admitted: true, basis: "same_producer" });
  });

  test("the same weights through another adapter: three fingerprints differ, the dimension matches, and it is refused", () => {
    const r = check("other-adapter");
    expect([...r.differs].sort()).toEqual(["artifact_manifest_fingerprint", "input_contract_fingerprint", "model_config_fingerprint"]);
    expect(r.dimension).toEqual({ index: 256, query: 256 });
    expect(r.verdict.admitted).toBe(false);
  });

  test("potion-base-8M, the live demo's model, has the same 256 dimensions and is refused", () => {
    const r = check("potion-base-8m");
    expect(r.dimension).toEqual({ index: 256, query: 256 });
    expect(r.differs).toContain("tokenizer_fingerprint");
    expect(r.differs).not.toContain("dimension");
    expect(r.verdict.admitted).toBe(false);
    expect(loaded.id).toBe("potion-base-8m");
  });

  test("potion-base-32M has 512 dimensions, so even a dimension check rejects it", () => {
    const r = check("potion-base-32m");
    expect(r.dimension.query).toBe(512);
    expect(r.differs).toContain("dimension");
    expect(r.verdict.admitted).toBe(false);
  });

  test("the hash embedder takes text in through the same input adapter, and everything that makes a model differs", () => {
    const r = check("hash-256");
    expect(r.differs).not.toContain("input_contract_fingerprint");
    for (const f of ["kind", "logical_model_id", "pooling", "tokenizer_fingerprint", "artifacts"]) expect(r.differs).toContain(f);
    expect(r.dimension.query).toBe(256);
    expect(r.verdict.admitted).toBe(false);
  });

  test("every refusal is the typed space-identity error, naming two different space fingerprints", () => {
    for (const c of CANDIDATES.slice(1)) {
      const r = check(c.id);
      expect(r.verdict).toMatchObject({ admitted: false, code: "invalid_config", field: "query_embedding.fast.space_identity" });
      expect(r.space.query).not.toBe(r.space.index);
    }
  });
});

describe("the precision figure", () => {
  test("f16 vectors take half the bytes of f32, int8 a quarter and 4-bit an eighth, at 256 numbers each", () => {
    const p = precision(call, PRECISION_COLLECTION, std, PRECISION_CHIPS[0]!);
    expect(p.dimension).toBe(256);
    expect(p.bytes.f32).toBe(std.length * 256 * 4);
    expect(p.bytes.f16 * 2).toBe(p.bytes.f32);
    expect(p.bytes.int8 * 4).toBe(p.bytes.f32);
    expect(p.bytes.fourBit * 8).toBe(p.bytes.f32);
    for (const f of FORMATS) expect(p.top[f].length).toBe(SCAN.limit);
  });

  test("its 91 questions: the fifteen about frankensearch's source, two more, and 74 about the Rust standard library", () => {
    expect(PRECISION_SET.source).toEqual([...OWN_SET.questions.map((x) => x.q), "recover after a crash", "rrf_fuse"]);
    expect(PRECISION_SET.std.length).toBe(74);
    expect(new Set(PRECISION_SET.std).size).toBe(74);
    for (const row of boardRows()) expect(PRECISION_SET.std).toContain(row.q);
  });

  test("on all 91, each smaller precision keeps f32's ten results and its first one as often as the figure says", () => {
    const kept = { f16: { ten: 0, first: 0 }, int8: { ten: 0, first: 0 }, fourBit: { ten: 0, first: 0 } };
    for (const [c, docs, qs] of [["source", source, PRECISION_SET.source], ["std", std, PRECISION_SET.std]] as const)
      for (const q of qs) {
        const p = precision(call, c, docs, q);
        for (const f of ["f16", "int8", "fourBit"] as const) {
          const a = against(p, f);
          if (a.ten === SCAN.limit) kept[f].ten++;
          if (a.first) kept[f].first++;
        }
      }
    expect(kept).toEqual(PRECISION_SET.kept);
    // The section's kicker: f16 kept the ten results, and the first one, every time.
    const asked = PRECISION_SET.source.length + PRECISION_SET.std.length;
    expect(asked).toBe(91);
    expect(PRECISION_SET.kept.f16).toEqual({ ten: asked, first: asked });
    // The figure's tally: the same first result at all three smaller precisions, on every question.
    expect(Math.min(...Object.values(PRECISION_SET.kept).map((x) => x.first))).toBe(asked);
  });
});

describe("the live demo's summary line", () => {
  // Its slot is as tall as the same line with the widest time (figures/live.ts, summaryLine), so that the line's height
  // does not follow the reader's timings. That holds while every time it can show is no wider than "44.4 ms".
  test("writes every time it shows as under 100 ms in at most four digits and a point, so a four-character stand-in covers them", () => {
    // From 99.95 ms, time() writes "100.0 ms".
    expect(time(99.95)).toBe("100.0 ms");
    for (let hundredths = 0; hundredths < 9_995; hundredths++) {
      const t = time(hundredths / 100);
      // "< 0.1 ms" aside, which is narrower than "44.4 ms" in the page's type (measured at 37 widths, 300-1920 px).
      if (t === "< 0.1 ms") continue;
      expect(t).toMatch(/^(0\.\d\d|\d\.\d|\d\d\.\d) ms$/);
      expect(t.length - " ms".length).toBeLessThanOrEqual(4);
    }
    expect(time(44.4)).toBe("44.4 ms");
  });

  test("shows the engine's own line, over an unseen copy that differs only in its times", () => {
    const meaningful = search(call, "source", source, "stop work when the caller cancels", LIMIT, RRF_K);
    for (const [r, meaning] of [[beforeModel, false], [meaningful, true], [{ ...meaningful, fused: meaningful.fused.filter((h) => h.lexicalRank != null) }, true]] as const) {
      const line = summaryLine(r, meaning);
      const [open, middle, close] = ['<span class="reserve"><span>', '</span><span class="ghost" aria-hidden="true">', "</span></span>"];
      expect(line.startsWith(open) && line.endsWith(close)).toBe(true);
      const [shown, ghost] = line.slice(open.length, -close.length).split(middle);
      expect(shown).toBe(summary(r, meaning));
      expect(ghost).toBe(summary({ ...r, ms: { lexical: 44.4, embed: 0, vector: 0, fuse: 0 } }, meaning));
      // Only the times differ.
      const untimed = (s: string) => s.replace(/<b>(< 0\.1|[\d.,]+) ms<\/b>/g, "<b>T</b>");
      expect(untimed(ghost!)).toBe(untimed(shown!));
    }
  });
});
