import { version } from "../docs";
import { install, users } from "../facts";
import { crate } from "../layout";
import { chapterClose, chapterOpen, command, copy, escape, figure, icon, section, type Chapter, type Refs } from "../parts";

export const start: Chapter = {
  id: "start",
  number: "06",
  label: "Get started",
  short: "Start",
  colour: "#c4f135",
  title: "Running in *four steps*.",
  thesis:
    "Install fsfs, fetch the two models, index a folder, search it. Or add the crate and build the same engine into your own program.",
  glance: [
    ["621 MB", "of models, fetched and checked once"],
    ["2", "platforms with full archives: Linux x86-64, Apple Silicon"],
    [String(users.length), "public tools already built on it"],
  ],
  sections: [
    ["install", "Install fsfs"],
    ["library", "Use the library"],
    ["users", "Who uses it"],
  ],
};

const steps: [label: string, cmd: string, note: string][] = [
  ["Install", "", "Verifies every archive’s checksum before it replaces a binary."],
  [
    "Fetch the models",
    "fsfs download-models potion-multilingual-128m\nfsfs download-models all-minilm-l6-v2",
    "About 621 MB, pinned and checked. Add `--verify` to check them again later.",
  ],
  ["Index a folder", "fsfs index ./my-project", "A one-shot build. `fsfs watch` keeps it current instead."],
  ["Search", 'fsfs search "how does retry backoff work" --limit 5', "Add `--format json`, `--stream` or `--compact` for scripts and agents."],
];

const platforms = figure({
  name: "platforms",
  todo: "Check your platform.",
  note: "Full archives include both search models’ loaders; lite archives search by keyword only and are installed only when asked for with `--lite`. Elsewhere, `install.sh --native` builds from source with a Rust nightly toolchain.",
  body: `<table class="plat"><thead><tr><th scope="col">Platform</th><th scope="col">fsfs ${version} archive</th></tr></thead><tbody><tr><th scope="row">Linux x86-64 (glibc 2.39+, Ubuntu 24.04 and later)</th><td class="yes">Full</td></tr><tr><th scope="row">macOS, Apple Silicon</th><td class="yes">Full</td></tr><tr><th scope="row">Linux x86-64 or ARM64 (musl)</th><td>Lite</td></tr><tr><th scope="row">macOS, Intel</th><td>Lite, or build with <code>--native</code></td></tr><tr><th scope="row">Windows</th><td class="no">No archive yet</td></tr></tbody></table>`,
});

const features: [flag: string, what: string][] = [
  ["semantic", "The two embedding tiers, no keyword index"],
  ["hybrid", "Embeddings plus the Quill keyword index. Start here."],
  ["persistent", "Hybrid, plus durable metadata and an embedding queue"],
  ["durable", "Persistent, plus repair sidecars for the index files"],
  ["full", "Durable, plus reranking, ANN, model download and more (FTS5 is full-fts5)"],
];
const example = `use frankensearch::{EmbedderStack, IndexBuilder, TwoTierConfig, TwoTierIndex, TwoTierSearcher};

// Verified models from ./models; refuses to fall back to the hash control.
let stack = EmbedderStack::auto_detect_semantic_with(Some(Path::new("./models")))?;
IndexBuilder::new("./my_index")
    .with_embedder_stack(stack.clone())
    .add_document("doc-1", "Rust ownership and borrowing")
    .add_document("doc-2", "Structured concurrency with asupersync")
    .build(&cx)
    .await?;

let index = Arc::new(TwoTierIndex::open(Path::new("./my_index"), TwoTierConfig::default())?);
let mut searcher = TwoTierSearcher::new(index, stack.fast_arc(), TwoTierConfig::default());
if let Some(quality) = stack.quality_arc() {
    searcher = searcher.with_quality_embedder(quality);
}
let (results, metrics) = searcher.search_collect(&cx, "ownership rules", 10).await?;`;
const library = `<div class="lib"><div class="feat"><p class="micro">Feature flags</p>${command("cargo add frankensearch --features hybrid")}<dl>${features
  .map(([f, what]) => `<div><dt><code>${f}</code></dt><dd>${escape(what)}</dd></div>`)
  .join("")}</dl><p class="aside">${copy(
  "The default feature set is `hash` only: no downloads, for tests. The workspace builds with Rust nightly, edition 2024.",
)}</p></div><div class="code-card"><p class="micro">Index and search</p><div class="code" data-lang="rust"><pre tabindex="0"><code>${escape(example)}</code></pre><button type="button" class="copy" hidden>Copy</button></div><p class="aside">${copy(
  "Abridged from the README. An integration test runs the same path with the real models. `cx` is the asupersync capability context your program passes in.",
)}</p></div></div>`;

export const renderStart = (ref: Refs) =>
  chapterOpen(start) +
  section({
    id: "install",
    eyebrow: "fsfs, the command-line tool",
    title: "Install, index, *search*.",
    kicker: "One script installs fsfs and sets up the model cache. After the first search, a background daemon answers, and exits after ten idle minutes.",
    more: ["Install options", "Install In One Line"],
    body: `<ol class="quick reveal">${steps
      .map(
        ([label, cmd, note], i) =>
          `<li><p class="step-label"><span class="num">${i + 1}</span>${escape(label)}</p>${command(cmd || install)}<p class="aside">${copy(note)}</p></li>`,
      )
      .join("")}</ol>${platforms}`,
    ref,
  }) +
  section({
    id: "library",
    eyebrow: "frankensearch, the Rust crate",
    title: "The same engine, *in your program*.",
    kicker: `[frankensearch on crates.io](${crate}) runs on asupersync rather than Tokio: your program owns the runtime and passes in a context that carries cancellation.`,
    more: ["Library quickstart", "Library Integration Quickstart (Rust)"],
    body: library,
    ref,
  }) +
  section({
    id: "users",
    eyebrow: "Who uses it",
    title: "Already inside *six tools*.",
    kicker: "Public projects whose search runs on frankensearch. Improvements to the engine reach all of them.",
    body: `<ul class="users">${users
      .map(
        ([name, slug, text]) =>
          `<li class="reveal"><a href="https://github.com/Dicklesworthstone/${slug}"><b>${escape(name)}</b><span>${copy(text)}</span><small>${icon("out")}github.com/Dicklesworthstone/${escape(slug)}</small></a></li>`,
      )
      .join("")}</ul>`,
    ref,
  }) +
  chapterClose;

