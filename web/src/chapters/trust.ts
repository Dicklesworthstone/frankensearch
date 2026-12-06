import type { Identity } from "../client/bridge";
import { CANDIDATES, checker, FIELDS, panelBody } from "../figures/identity";
import { chapterClose, chapterOpen, copy, escape, figure, icon, section, seg, type Chapter, type Refs } from "../parts";

export const trust: Chapter = {
  id: "trust",
  number: "04",
  label: "Index integrity",
  short: "Integrity",
  colour: "#b49cff",
  title: "Right model, *whole index*.",
  thesis:
    "Every search uses the exact model that built its index and reads a complete index. A new build goes live in one step, once every part of it is sealed.",
  glance: [
    [String(FIELDS.length), "identity fields checked, from tokenizer to pooling"],
    ["0", "half-built indexes a search can open"],
    ["2", "repair sidecars, one per vector tier"],
  ],
  sections: [
    ["identity", "Model identity"],
    ["generations", "Complete generations"],
  ],
};

/* ---------- Identity ---------- */
/** Every panel, drawn from frankensearch-core's answer for each candidate, which the build asks of the engine (src/build.ts). */
const identity = (answers: Record<string, Identity>) =>
  figure({
    name: "identity",
    todo: "Point a different model at an index built with potion-multilingual-128M.",
    kind: "live",
    note: "Every field and every verdict comes from frankensearch-core’s own check, compiled to WebAssembly and run on each model’s registered identity. The fields are those of `EmbeddingSpaceIdentityV1`; together they make the space fingerprint, and a query searches only an index whose fingerprint it matches exactly. Names, folder names and a matching dimension never count.",
    body: `${seg(
      "panel",
      "Query model",
      CANDIDATES.map((c) => [c.id, c.label]),
      CANDIDATES[0]!.id,
    )}${CANDIDATES.map((c, i) => `<div class="idcheck" data-panel="${c.id}"${i ? " hidden" : ""}>${panelBody(c, answers[c.id]!)}</div>`).join("")}<p class="by" data-by><span class="reserve"><span class="now">${checker(null)}</span><span class="ghost" aria-hidden="true">${checker(0.55)}</span></span></p>`,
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
    text: "The watcher builds g2 beside g1, sharing the keyword segments that didn’t change. Searches only select sealed generations, so every reader sees a whole index.",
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
    text: "The machine loses power while g3 is being written. Searches carry on with g2, untouched, because g3 was never sealed.",
    gens: [
      { id: "g1", state: "sealed", prev: true },
      { id: "g2", state: "sealed", current: true },
      { id: "g3", state: "abandoned" },
    ],
  },
  {
    title: "Old generations go",
    text: "Each publication keeps the current generation and the one before it, for `fsfs search --previous`. Older ones and abandoned builds go once no reader in any process holds them.",
    gens: [
      { id: "g2", state: "sealed", prev: true },
      { id: "g4", state: "sealed", current: true },
    ],
  },
  {
    title: "Bytes go bad on disk",
    cmd: "fsfs doctor",
    text: "Both vector files carry RaptorQ repair sidecars (`index.fsvi.fec`, `quality.fsvi.fec`). `fsfs doctor` checks them and finds what needs repair.",
    gens: [
      { id: "g2", state: "sealed", prev: true },
      { id: "g4", state: "sealed", current: true, hurt: true },
    ],
  },
  {
    title: "Repaired",
    cmd: "fsfs compact",
    text: "`fsfs compact` restores the damaged vectors from the sidecar before it merges. Keyword segments rebuild from your files in seconds: one that fails its check on open is set aside and its documents indexed again.",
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

export const renderTrust = (ref: Refs, identities: Record<string, Identity>) =>
  chapterOpen(trust) +
  section({
    id: "identity",
    eyebrow: "Model identity",
    title: "One model, *one vector space*.",
    kicker:
      "Each vector file records the full identity of the model that wrote it, and a query must match every field. Query and index always share one vector space.",
    more: ["Model choices in the manual", "Opt-in smaller fast models"],
    body: identity(identities),
    ref,
  }) +
  section({
    id: "generations",
    eyebrow: "Complete generations",
    title: "Every search reads *a whole index*.",
    kicker:
      "Keyword segments, both vector tiers and the catalog are sealed as one bundle. A pointer switches to it in one step, and the previous bundle answers until then.",
    more: ["Complete generations", "Complete generations (the default for new indexes)"],
    body: generations,
    ref,
  }) +
  chapterClose;
