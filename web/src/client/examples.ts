/**
 * The live demo's example questions, each with the one answer it is there to find, and the examples board under
 * the demo. Every one is held to the real engine by src/live.test.ts: each chip's answer is in the hybrid top 3,
 * and each board row ranks exactly as written here.
 */
import type { CollectionId } from "./collections";

export interface Example {
  q: string;
  /** The title of the document the question is about. */
  target: string;
}

/** Each collection's example chips. The first is asked as the collection opens (and, for the source, at build time). */
export const EXAMPLES: Record<CollectionId, Example[]> = {
  source: [
    { q: "stop work when the caller cancels", target: "fn with_cancellation" },
    { q: "combine keyword and vector results", target: "fn rrf_fuse_for_vector_lane" },
    { q: "retry with a growing delay", target: "fn backoff_delay" },
    { q: "let a language model rewrite the search query", target: "fn expand_query" },
    { q: "inverse document frequency", target: "fn idf" },
    { q: "with_cancellation", target: "fn with_cancellation" },
  ],
  std: [
    { q: "split text on spaces", target: "str::split_whitespace" },
    { q: "delete a folder and everything in it", target: "fs::remove_dir_all" },
    { q: "how do I join paths", target: "Path::join" },
    { q: "glue a list of strings together with a separator", target: "slice::join" },
    { q: "HashMap::entry", target: "HashMap::entry" },
    { q: "Path::extension", target: "Path::extension" },
  ],
  files: [],
};

/** A board row: the ranks are the engine's, at the board's limit (null: not in that list). */
export interface Row extends Example {
  keyword: number | null;
  meaning: number | null;
  hybrid: number | null;
}

export interface Board {
  collection: CollectionId;
  limit: number;
  groups: { id: string; title: string; note: string; rows: Row[] }[];
}

/** "Descriptions and names": everyday questions about the Rust standard library, asked of all three searches. */
export const BOARD: Board = {
  collection: "std",
  /** Each list is this long; a rank past it is a miss. */
  limit: 10,
  groups: [
    {
      id: "words",
      title: "Described in plain words",
      note: "Keyword search misses these or ranks them low.",
      rows: [
        { q: "absolute value", target: "i64::abs", keyword: null, meaning: 1, hybrid: 2 },
        { q: "terminate the program", target: "process::exit", keyword: null, meaning: 1, hybrid: 3 },
        { q: "delete a folder and everything in it", target: "fs::remove_dir_all", keyword: null, meaning: 1, hybrid: 3 },
        { q: "split text on spaces", target: "str::split_whitespace", keyword: 5, meaning: 1, hybrid: 1 },
        { q: "delete a file", target: "fs::remove_file", keyword: 6, meaning: 1, hybrid: 1 },
        { q: "how do I join paths", target: "Path::join", keyword: 6, meaning: 3, hybrid: 2 },
      ],
    },
    {
      id: "names",
      title: "Exact names",
      note: "Meaning search misses these or ranks them low.",
      rows: [
        { q: "HashMap::entry", target: "HashMap::entry", keyword: 1, meaning: null, hybrid: 1 },
        { q: "Path::extension", target: "Path::extension", keyword: 1, meaning: null, hybrid: 1 },
        { q: "BTreeMap::range", target: "BTreeMap::range", keyword: 1, meaning: null, hybrid: 2 },
        { q: "fs::metadata", target: "fs::metadata", keyword: 1, meaning: 8, hybrid: 1 },
        { q: "rsplit_once", target: "str::rsplit_once", keyword: 1, meaning: 8, hybrid: 1 },
        { q: "dedup", target: "Vec::dedup", keyword: 1, meaning: 6, hybrid: 1 },
      ],
    },
  ],
};
/** The board's rows in order. */
export const boardRows = () => BOARD.groups.flatMap((g) => g.rows);

/**
 * Fifteen questions about frankensearch's own source, each with its one right answer, written before any of them
 * was asked of the engine. The board's footnote states how often each search put the answer first.
 */
export const OWN_SET = {
  questions: [
    { q: "stop work when the caller cancels", target: "fn with_cancellation" },
    { q: "combine keyword and vector results", target: "fn rrf_fuse_for_vector_lane" },
    { q: "make sure two processes don't write at once", target: "struct LockSentinel" },
    { q: "retry with a growing delay", target: "fn backoff_delay" },
    { q: "give newer files a higher score", target: "fn recency_multiplier" },
    { q: "let a language model rewrite the search query", target: "fn expand_query" },
    { q: "check a file for corruption using its sidecar", target: "fn verify", path: "durability/src/fsvi_protector.rs" },
    { q: "map each float to a single byte", target: "fn quantize" },
    { q: "decide whether a query looks like a name or a sentence", target: "fn classify", path: "core/src/query_class.rs" },
    { q: "is the index out of date", target: "fn is_stale" },
    { q: "how do I cancel queued work", target: "fn cancel_work" },
    { q: "inverse document frequency", target: "fn idf" },
    { q: "with_cancellation", target: "fn with_cancellation" },
    { q: "backoff_delay", target: "fn backoff_delay" },
    { q: "embed_sync", target: "fn embed_sync" },
  ] as (Example & { path?: string })[],
  /** At limit 10, how many answers each search put first. */
  first: { hybrid: 9, keyword: 5, meaning: 5 },
};
