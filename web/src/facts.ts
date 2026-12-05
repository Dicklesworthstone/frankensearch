/** The one-line installer from the README. */
export const install =
  "curl -fsSL https://raw.githubusercontent.com/Dicklesworthstone/frankensearch/main/install.sh | bash -s -- --easy-mode";

/**
 * Every number the home page states, with where it comes from. Change a number here
 * only when its source changes.
 */

/** README § "Quality and Evaluation Discipline": nDCG@10 through the fsfs product, 2026-09-22. */
export const beir = [
  { corpus: "SciFact", docs: 5183, queries: 300, lexical: 0.653, initial: 0.59, refined: 0.689 },
  { corpus: "NFCorpus", docs: 3633, queries: 323, lexical: 0.301, initial: 0.291, refined: 0.332 },
  { corpus: "ArguAna", docs: 8674, queries: 1406, lexical: 0.315, initial: 0.336, refined: 0.363 },
];

/** README § "Fast semantic windows": 253 judged code queries, docs/quality_harness/fsfs_code_product_eval.py. */
export const code = {
  queries: 253,
  keyword: 0.59,
  prefix: { initial: 0.31, refined: 0.349 },
  windows: { initial: 0.577, refined: 0.581 },
  recall: { windows: 0.93, keyword: 0.89 },
  cost: { indexMb: [89, 106], buildS: [23, 28], searchMs: [21, 26], files: 579, treeMb: 35 },
};

/**
 * README § "Baseline Performance Envelope": committed receipts
 * docs/evidence/perf/library-two-tier-latency-20260903-thinkstation1.json and fsfs-latency-20260903-thinkstation1.json,
 * AMD Ryzen Threadripper PRO 5975WX, 1,000 documents / 659 KB. The receipts win where the README's table
 * disagrees with them (the daemon's p95). The RRF row is the 2026-07-04 benchmark in docs/PERF_LEDGER.md.
 */
export const latency: [what: string, p50: string, detail: string, ms: number][] = [
  ["Embed the query, fast model", "0.10 ms", "potion-multilingual-128M, p95 0.17 ms", 0.1],
  ["Keyword search (Quill BM25)", "0.23 ms", "1,000 documents, p95 0.38 ms", 0.23],
  ["Vector search, fast tier", "0.07 ms", "top 10 of 1,000; 0.29 ms on 10,000", 0.07],
  ["Merge with RRF", "0.023 ms", "1,000 + 1,000 candidates", 0.023],
  ["First ranking delivered", "0.40 ms", "library, warm; p95 0.58 ms, p99 2.4 ms", 0.4],
  ["Embed the query, quality model", "5.1 ms", "all-MiniLM-L6-v2, p95 6.1 ms", 5.1],
  ["Refined ranking delivered", "5.5 ms", "library, both phases; p95 6.8 ms", 5.5],
  ["fsfs search through its daemon", "12.7 ms", "whole command, both phases; p95 14.6 ms", 12.7],
];

/** Public projects whose Cargo.toml depends on frankensearch (checked 2026-12-04). */
export const users: [name: string, repo: string, text: string][] = [
  [
    "cass",
    "coding_agent_session_search",
    "Searches the session history of coding agents (Claude Code, Codex, Cursor, Gemini and more) in one timeline.",
  ],
  ["mcp_agent_mail", "mcp_agent_mail_rust", "Messaging, inboxes and file leases for teams of coding agents, with a searchable archive."],
  ["ee", "eidetic_engine_cli", "Durable local memory for coding agents, with `ee search` to recall earlier decisions."],
  ["frankenterm", "frankenterm", "A terminal platform for swarms of coding agents that captures and searches pane output."],
  ["xf", "xf", "Searches your X (Twitter) data archive from the command line."],
  ["skillranker", "skillranker", "Ranks agent skills for the next step from the live session."],
];
