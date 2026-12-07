/**
 * The identity figure: point another model at an index built with potion-multilingual-128M, and see every field of
 * the two models' `EmbeddingSpaceIdentityV1` compared and frankensearch's verdict. The comparison and the verdict are
 * frankensearch-core's own (web/wasm/src/figures.rs): the build drew every panel with the engine, and once the page's
 * engine has started, the panel the reader picks is checked again in the browser.
 */
import type { Identity } from "../client/bridge";
import { ready, start, type Ask } from "../client/connection";
import { copy, escape, icon } from "../parts";
import { $, $$, segment, setHTML, time } from "./lib";

/** The model that built the index. */
export const INDEX_MODEL = "potion-multilingual-128m";
export type Candidate = { id: string; label: string; what: string };
/** The query models the reader can pick: `id` names a registered identity (figures.rs `registered`). */
export const CANDIDATES: Candidate[] = [
  { id: "potion-multilingual-128m", label: "potion-multilingual-128M", what: "The model that built the index." },
  {
    id: "other-adapter",
    label: "Same weights, other adapter",
    what: "The same weights and tokenizer, but each document is cut into 2,000-character windows before the model reads it. The vectors look right and would rank wrong.",
  },
  { id: "potion-base-8m", label: "potion-base-8M", what: "A smaller registered Model2Vec model with the same 256 dimensions. It is the one this page’s live demo runs." },
  { id: "potion-base-32m", label: "potion-base-32M", what: "Another registered Model2Vec model, with 512 dimensions." },
  { id: "hash-256", label: "A 256-dimension hash embedder", what: "The FNV hashing control used in tests. It has no notion of meaning." },
];

/** `EmbeddingSpaceIdentityV1`'s fields, in three groups. src/live.test.ts holds this list to the struct the engine returns. */
export const GROUPS: [group: string, fields: [field: string, label: string][]][] = [
  [
    "Model",
    [
      ["logical_model_id", "Model ID"],
      ["immutable_revision", "Revision"],
      ["kind", "Kind"],
      ["artifacts", "Model files"],
      ["artifact_manifest_fingerprint", "Model contract"],
      ["model_config_fingerprint", "Model config"],
    ],
  ],
  [
    "Text in",
    [
      ["tokenizer_fingerprint", "Tokenizer"],
      ["vocabulary_fingerprint", "Vocabulary"],
      ["model_preprocessing", "Preprocessing"],
      ["sequence_policy", "Truncation"],
      ["query_instruction", "Query instruction"],
      ["document_instruction", "Document instruction"],
      ["input_contract_fingerprint", "Input adapter"],
    ],
  ],
  [
    "Vectors out",
    [
      ["pooling", "Pooling"],
      ["output_normalization", "Normalization"],
      ["dimension", "Dimension"],
    ],
  ],
];
export const FIELDS = GROUPS.flatMap(([, fields]) => fields);

/** A space fingerprint, as short as a commit hash. */
const short = (fingerprint: string) => fingerprint.slice(0, 8);
/** Who gave the verdict on show: the engine in this browser, or the same engine when the page was built. */
export const checker = (ms: number | null) =>
  ms === null ? "Checked by frankensearch-core when this page was built." : `Checked by frankensearch-core in your browser in ${time(ms)}.`;

/** The inside of one candidate's panel. */
export function panelBody(c: Candidate, r: Identity) {
  const bad = new Set(r.differs);
  const differ = FIELDS.filter(([field]) => bad.has(field)).length;
  const dimOnly = r.dimension.index === r.dimension.query;
  const groups = GROUPS.map(
    ([group, fields]) =>
      `<div class="idgroup"><p class="micro">${group}</p><ul class="fields" aria-label="${group}: the query model against the index">${fields
        .map(([field, label]) => {
          const no = bad.has(field);
          return `<li class="${no ? "bad" : "ok"}">${icon(no ? "cross" : "check")}<span>${label}</span><span class="sr">${no ? "differs" : "matches"}</span></li>`;
        })
        .join("")}</ul></div>`,
  ).join("");
  const v = r.verdict;
  const said = v.admitted
    ? `<p class="err ok">Every field matches, so the query and the index share one vector space: <code>${short(r.space.query)}</code>. Admitted as <code>${escape(v.basis)}</code>.</p>`
    : `<p class="err">${differ} of ${FIELDS.length} fields differ, so the vector spaces differ too: <code>${short(r.space.index)}</code> for the index, <code>${short(r.space.query)}</code> for the query. The search stops with <code>${escape(v.code)}</code> and the index stays as it is; rebuild it with the new model to switch.</p>`;
  return `<p class="who">${copy(c.what)}</p><div class="idgroups">${groups}</div><div class="verdicts"><p class="v ${dimOnly ? "pass" : "fail"}"><small>A dimension check alone</small><b>${dimOnly ? "Accepts" : "Rejects"}</b></p><p class="v ${v.admitted ? "pass" : "fail"} ours"><small>frankensearch</small><b>${v.admitted ? "Searches" : "Refuses"}</b></p></div>${said}`;
}

export default function mount(root: HTMLElement) {
  const panels = $$("[data-panel]", root);
  const by = $("[data-by] .now", root);
  /** How long the engine took to check each candidate it has checked. */
  const answered = new Map<string, number | null>();
  let ask: Ask | null = null;
  let current = CANDIDATES[0]!.id;
  /** Asks the engine about the candidate on show, once each: the answer never changes within a page. */
  const check = async () => {
    const id = current;
    if (!ask || answered.has(id)) return;
    answered.set(id, null);
    try {
      const r = await ask<Identity>({ op: "identity", index: INDEX_MODEL, query: id });
      // The first check, made as the figure mounts below the view, is the build's (the same fields from the same
      // engine), so its panel is usually there already.
      setHTML($(`[data-panel="${id}"]`, root), panelBody(CANDIDATES.find((c) => c.id === id)!, r));
      answered.set(id, r.ms);
      if (id === current) by.textContent = checker(r.ms);
    } catch {
      answered.delete(id);
    }
  };
  segment(root, "panel", (value) => {
    current = value;
    for (const p of panels) p.hidden = p.dataset.panel !== value;
    by.textContent = checker(answered.get(value) ?? null);
    // The reader is working the figure: the engine may start now, if nothing has started it yet.
    void start().catch(() => {});
    void check();
  });
  void ready.then((a) => {
    ask = a;
    void check();
  });
}
