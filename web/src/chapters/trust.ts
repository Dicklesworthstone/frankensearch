import { chapterClose, chapterOpen, copy, escape, figure, icon, section, seg, type Chapter, type Refs } from "../parts";

export const trust: Chapter = {
  id: "trust",
  number: "03",
  label: "Index integrity",
  short: "Integrity",
  colour: "#b49cff",
  title: "It refuses *to guess*.",
  thesis:
    "Vectors from two different models look alike and mean nothing together. A half-written index looks fine until a search reads the missing half. frankensearch records exactly which model produced every vector, publishes an index only as a complete set of files, and keeps repair data beside the vectors.",
  sections: [
    ["identity", "Model identity"],
    ["generations", "Complete generations"],
  ],
};

/* ---------- Identity ---------- */
const FIELDS: [id: string, label: string][] = [
  ["model", "Model ID"],
  ["revision", "Revision"],
  ["tokenizer", "Tokenizer"],
  ["vocabulary", "Vocabulary"],
  ["pooling", "Pooling and normalization"],
  ["dimension", "Dimension"],
  ["input", "Input contract (adapter)"],
  ["kind", "Kind"],
];
type Candidate = { id: string; label: string; what: string; differs: string[]; dim: number };
const candidates: Candidate[] = [
  { id: "same", label: "potion-multilingual-128M", what: "The model that built the index.", differs: [], dim: 256 },
  {
    id: "older",
    label: "Same model, fsfs 1.9 adapter",
    what: "Identical weights read through the adapter of an older release. fsfs 1.10.0 changed it, and old indexes needed a rebuild.",
    differs: ["input"],
    dim: 256,
  },
  {
    id: "base8",
    label: "potion-base-8M",
    what: "A smaller registered Model2Vec model with the same 256 dimensions.",
    differs: ["model", "revision", "tokenizer", "vocabulary"],
    dim: 256,
  },
  {
    id: "base32",
    label: "potion-base-32M",
    what: "Another registered fast model, with 512 dimensions.",
    differs: ["model", "revision", "tokenizer", "vocabulary", "dimension"],
    dim: 512,
  },
  {
    id: "hash",
    label: "A 256-dimension hash embedder",
    what: "The FNV hashing control used in tests. It has no notion of meaning.",
    differs: ["model", "revision", "tokenizer", "vocabulary", "pooling", "input", "kind"],
    dim: 256,
  },
];
const panel = (c: Candidate, i: number) => {
  const refused = c.differs.length > 0;
  const dimOnly = c.dim === 256;
  return `<div class="idcheck" data-panel="${c.id}"${i ? " hidden" : ""}><p class="who">${copy(c.what)}</p><table class="fields"><thead><tr><th scope="col">Field</th><th scope="col">Index</th><th scope="col">Query model</th></tr></thead><tbody>${FIELDS.map(
    ([id, label]) => {
      const bad = c.differs.includes(id);
      return `<tr class="${bad ? "bad" : "ok"}"><th scope="row">${label}</th><td>${icon("check")}<span class="sr">recorded</span></td><td>${bad ? `${icon("cross")}<span>differs</span>` : `${icon("check")}<span>matches</span>`}</td></tr>`;
    },
  ).join("")}</tbody></table><div class="verdicts"><p class="v ${dimOnly ? "pass" : "fail"}"><small>A dimension check alone</small><b>${dimOnly ? "Accepts" : "Rejects"}</b></p><p class="v ${refused ? "fail" : "pass"} ours"><small>frankensearch</small><b>${refused ? "Refuses" : "Searches"}</b></p></div>${
    refused
      ? `<p class="err">${escape(`${c.differs.length} of ${FIELDS.length} fields differ. The search returns a typed error and the index is left untouched; rebuild it with the new model to switch.`)}</p>`
      : `<p class="err ok">Every field matches, so the query vector and the index share one vector space.</p>`
  }</div>`;
};
const identity = figure({
  name: "identity",
  todo: "Point a different model at an index built with potion-multilingual-128M.",
  kind: "example",
  note: "Field names follow `EmbeddingSpaceIdentityV1` in frankensearch-core, which also fingerprints the artifact files and the query and document instructions. Its rule: equality is exact, and names, folder names and dimension-only matches never establish compatibility.",
  body: `${seg(
    "panel",
    "Query model",
    candidates.map((c) => [c.id, c.label]),
    "same",
  )}${candidates.map(panel).join("")}`,
});

/* ---------- Generations ---------- */
type Gen = { id: string; state: "sealed" | "building" | "abandoned" | "gone" | "repaired"; reader?: string; current?: boolean; prev?: boolean; hurt?: boolean };
type Step = { title: string; text: string; gens: Gen[]; cmd?: string };
const steps: Step[] = [
  {
    title: "Index a folder",
    cmd: "fsfs index ~/notes",
    text: "fsfs writes keyword segments, both vector tiers and the catalog into a new generation, seals it, then points `FSFS-CURRENT` at it.",
    gens: [{ id: "g1", state: "sealed", current: true }],
  },
  {
    title: "A search starts",
    cmd: "fsfs search \"cache eviction\"",
    text: "The search pins g1 for every phase, including the snippets it reads. Nothing that happens next can change what it sees.",
    gens: [{ id: "g1", state: "sealed", current: true, reader: "search A" }],
  },
  {
    title: "You edit a file",
    cmd: "fsfs watch ~/notes",
    text: "The watcher builds g2 beside g1, sharing the keyword segments that didn’t change. Readers can’t select an unsealed generation, so no one sees half of it.",
    gens: [
      { id: "g1", state: "sealed", current: true, reader: "search A" },
      { id: "g2", state: "building" },
    ],
  },
  {
    title: "g2 is published",
    text: "g2 is sealed and `FSFS-CURRENT` switches to it in one step. New searches use g2; search A finishes on g1. The edit is searchable from another process within seconds.",
    gens: [
      { id: "g1", state: "sealed", prev: true, reader: "search A" },
      { id: "g2", state: "sealed", current: true, reader: "search B" },
    ],
  },
  {
    title: "A build crashes",
    text: "The machine loses power while g3 is being written. g3 was never sealed, so it was never selectable: searches carry on with g2.",
    gens: [
      { id: "g1", state: "sealed", prev: true },
      { id: "g2", state: "sealed", current: true },
      { id: "g3", state: "abandoned" },
    ],
  },
  {
    title: "Old generations go",
    text: "The next publication keeps the current generation and its predecessor, the rollback target for `fsfs search --previous`. It removes older ones and abandoned builds, but never a generation that a live reader in any process still holds.",
    gens: [
      { id: "g2", state: "sealed", prev: true },
      { id: "g4", state: "sealed", current: true },
    ],
  },
  {
    title: "Bytes go bad on disk",
    cmd: "fsfs doctor",
    text: "Both vector files carry RaptorQ repair sidecars (`index.fsvi.fec`, `quality.fsvi.fec`). `fsfs doctor` checks them and reports the damage.",
    gens: [
      { id: "g2", state: "sealed", prev: true },
      { id: "g4", state: "sealed", current: true, hurt: true },
    ],
  },
  {
    title: "Repaired",
    cmd: "fsfs compact",
    text: "`fsfs compact` restores the drifted vectors from the sidecar before it merges. Keyword segments carry no sidecar because they rebuild from your files in seconds: a segment that fails its check on open is quarantined and its documents are indexed again.",
    gens: [
      { id: "g4", state: "sealed", prev: true },
      { id: "g5", state: "repaired", current: true },
    ],
  },
];
const LAYERS = ["keyword", "fast", "quality", "catalog"];
const gen = (g: Gen) =>
  `<div class="gen ${g.state}${g.current ? " current" : ""}${g.hurt ? " hurt" : ""}"><p class="gid"><b>${g.id}</b><span>${
    g.state === "building" ? "building" : g.state === "abandoned" ? "unsealed" : g.current ? "current" : g.prev ? "previous" : "sealed"
  }</span></p><ul>${LAYERS.map((l) => `<li class="${l}">${l}</li>`).join("")}</ul>${g.reader ? `<p class="holder">${escape(g.reader)}</p>` : ""}</div>`;
const generations = figure({
  name: "generations",
  todo: "Step through an index’s life.",
  kind: "example",
  note: "Generation names are illustrative. Each step describes behaviour documented in the README’s “Complete generations” section, which is the default for new indexes on Linux and macOS.",
  body: `<div class="steps" data-steps><ol class="step-list">${steps
    .map(
      (s, i) =>
        `<li><button type="button" data-step="${i}" aria-pressed="${i === 0}"><span class="num">${i + 1}</span>${escape(s.title)}</button></li>`,
    )
    .join("")}</ol><div class="step-view">${steps
    .map(
      (s, i) =>
        `<div class="step" data-panel="${i}"${i ? " hidden" : ""}><div class="store" aria-hidden="true"><p class="pointer">FSFS-CURRENT ${icon("right")} <b>${s.gens.find((g) => g.current)?.id ?? ""}</b></p><div class="gens">${s.gens.map(gen).join("")}</div></div><div class="step-text">${s.cmd ? `<p class="cmdline"><code>$ ${escape(s.cmd)}</code></p>` : ""}<p>${copy(s.text)}</p></div></div>`,
    )
    .join("")}<div class="step-nav"><button type="button" class="btn sm" data-prev disabled>${icon("left")}Back</button><span class="num" data-where>1 / ${steps.length}</span><button type="button" class="btn sm go" data-next>Next${icon("right")}</button></div></div></div>`,
});

export const renderTrust = (ref: Refs) =>
  chapterOpen(trust) +
  section({
    id: "identity",
    eyebrow: "Model identity",
    title: "The exact model, *or no search*.",
    kicker:
      "Each vector file records the full identity of the model that wrote it: name, revision, tokenizer, vocabulary, pooling, normalization, dimension and the input rules around it. A query vector is compared with the index only when every field matches. A model with the same dimension but different weights produces numbers that look valid and rank nonsense, so it is refused.",
    more: ["Model choices in the manual", "Opt-in smaller fast models"],
    body: identity,
    ref,
  }) +
  section({
    id: "generations",
    eyebrow: "Complete generations",
    title: "A whole index, *or the last one*.",
    kicker:
      "An index is published as one sealed bundle: keyword segments, both vector tiers and the catalog. A pointer file switches to a new bundle only after it is complete, so a search running in another process during `fsfs watch` always sees one consistent generation, and a crash mid-build leaves the previous one in service.",
    more: ["Complete generations", "Complete generations (the default for new indexes)"],
    body: generations,
    ref,
  }) +
  chapterClose;
