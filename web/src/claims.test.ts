/**
 * The page presents some numbers as exact reproductions of fsfs. These tests hold it to that:
 * if a port drifts from the Rust code or a recording changes, the build that ships the claim fails.
 */
import { describe, expect, test } from "bun:test";
import { render } from "./docs";
import { users } from "./facts";
import { budgets, classify, type QueryClass } from "./figures/classify";
import { share } from "./figures/fuse";
import { tally } from "./figures/map";
import map from "./recorded/map.json";
import { EXAMPLE, QUALITY_CHARS, QUALITY_WEIGHT, covered, plan, readings, wholeUpTo } from "./figures/windows";
import type { Recorded } from "./hits";
import explain from "./recorded/explain.json";
import data from "./recorded/searches.json";

const queries = data.queries as Recorded[];

test("the install table selects the binary tag independently of crate and historical versions", () => {
  const tag = (v: string) => `[fsfs ${v}](https://github.com/Dicklesworthstone/frankensearch/releases/tag/v${v})`;
  const page = (links: string) => `# Search
## Install In One Line
fsfs 1.2.3 release
### Choose the right build
[crate](https://crates.io/crates/frankensearch-fsfs/2.0.0) ${links}
## History
${tag("1.2.3")}`;
  expect(render(page(tag("2.1.7"))).version).toBe("2.1.7");
  expect(() => render(page(""))).toThrow("one fsfs release tag");
  expect(() => render(page(tag("2.1.7") + tag("2.1.8")))).toThrow("one fsfs release tag");
});

describe("reciprocal rank fusion", () => {
  test("K = 60 reproduces every recorded first-pass score to six decimals (the figure's JavaScript merge)", () => {
    let checked = 0;
    for (const q of queries)
      for (const h of q.initial) {
        expect(share(h.lex, 60) + share(h.sem, 60)).toBeCloseTo(h.score, 6);
        checked++;
      }
    expect(checked).toBeGreaterThan(20);
  });

  test("the explained result's merge arithmetic matches 1 / (K + rank), ranks from 1", () => {
    const f = explain.ranking.fusion;
    expect(f.rrf.k).toBe(60);
    expect(1 / (60 + f.lexical_rank + 1)).toBeCloseTo(f.rrf.lexical, 9);
    expect(1 / (60 + f.semantic_rank + 1)).toBeCloseTo(f.rrf.vector, 9);
    expect(f.rrf.lexical + f.rrf.vector).toBeCloseTo(f.fused_score, 9);
  });
});

describe("fast windows", () => {
  test("traits.rs gets 51 windows and exactly the recorded quality weight", () => {
    const windows = plan(EXAMPLE, 128);
    expect(windows.length).toBe(51);
    expect(covered(windows)).toBe(EXAMPLE);
    // fsfs computes the share and the weight in f32; the recording pins the length to the character.
    const f = Math.fround;
    const weight = f(f(QUALITY_CHARS / covered(windows)) * f(QUALITY_WEIGHT));
    const quality = explain.ranking.components.find((c) => c.source === "semantic_quality")!;
    expect(weight).toBe(quality.weight);
  });

  test("every cap embeds a file end to end up to its stated length, and no longer file", () => {
    const whole = (chars: number, cap: number) => covered(plan(chars, cap)) === chars;
    for (let cap = 1; cap <= 128; cap++) {
      const most = wholeUpTo(cap);
      for (let chars = 1; chars <= most; chars += 97) expect(whole(chars, cap)).toBe(true);
      expect(whole(most, cap)).toBe(true);
      for (let chars = most + 1; chars <= most + 12_000; chars += 13) expect(whole(chars, cap)).toBe(false);
    }
    expect(wholeUpTo(128)).toBe(230_800);
  });

  test("the 230 KB preset fills all 128 windows and embeds every character", () => {
    const r = readings(230_000, 128);
    expect(r.windows.length).toBe(128);
    expect(r.cover).toBe("100%");
    expect(r.size).toBe("2,000");
    expect(readings(1_800, 128).size).toBe("1,800");
  });

  test("a long file is capped, keeping the first and last windows", () => {
    const windows = plan(1_200_000, 128);
    expect(windows.length).toBe(128);
    expect(windows[0]!.start).toBe(0);
    expect(windows.at(-1)!.end).toBe(1_200_000);
  });
});

describe("query classifier", () => {
  const cases: [string, QueryClass][] = [
    ["TwoTierSearcher", "Identifier"],
    ["src/retry.rs", "Identifier"],
    ["bd-123", "Identifier"],
    ["quality_timeout_ms", "Identifier"],
    ["fn search", "Identifier"],
    ["Hello", "ShortKeyword"],
    ["rank fusion", "ShortKeyword"],
    ["how does retry backoff work", "NaturalLanguage"],
    ["   ", "Empty"],
  ];
  for (const [q, cls] of cases) test(`"${q}" is ${cls}`, () => expect(classify(q).cls).toBe(cls));

  test("an identifier doubles the keyword budget and halves the meaning budget", () => {
    expect(budgets("ShortKeyword")).toEqual([30, 30]);
    expect(budgets("Identifier")).toEqual([60, 15]);
    expect(budgets("NaturalLanguage")).toEqual([15, 60]);
  });
});

describe("the meaning map", () => {
  test("every file a recorded search returned is on the map", () => {
    const files = new Set(map.files);
    for (const q of queries) for (const h of [...q.initial, ...q.refined]) expect(files.has(h.path)).toBe(true);
  });

  test("one point per file, inside the drawing, with real neighbours", () => {
    expect(map.points.length).toBe(map.files.length);
    for (const [x, y, z, group, windows] of map.points as number[][]) {
      expect(Math.hypot(x!, y!, z!)).toBeLessThan(1.5);
      expect(map.groups[group!]).toBeDefined();
      expect(windows).toBeGreaterThanOrEqual(1);
    }
    for (const [a, b] of map.edges as number[][]) expect(a !== b && a! < map.files.length && b! < map.files.length).toBe(true);
  });

  test("the console's tally adds up to the refined ranking", () => {
    for (const q of queries) {
      const t = tally(q);
      expect(t.keyword + t.meaning + t.both).toBe(q.refined.length);
      expect(t.results).toBe(q.refined.length);
    }
  });
});

describe("statements in the copy", () => {
  test("refinement lifts rrf.rs, absent from the first ranking, into fourth place", () => {
    const q = queries.find((q) => q.label === "Merging two rankings")!;
    const isRrf = (h: { path: string }) => h.path.endsWith("/rrf.rs");
    expect(q.initial.some(isRrf)).toBe(false);
    expect(q.refined.findIndex(isRrf)).toBe(3);
  });

  test("six public tools are listed", () => expect(users.length).toBe(6));
});
