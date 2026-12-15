# fsfs explanation payloads and CLI output

## Reading a live explanation

Use the [wire v2 schema](../schemas/fsfs-explanation-wire-v2.schema.json)
for the current source build. It accepts the successful `fsfs explain R0
--format json` envelope, its `data` value, or an entire `event="explain"`
stream frame. The outer CLI envelope still has `v=1`, and the query stream
still uses `fsfs.stream.query.v1`. The nested explanation identifies itself
as `fsfs.explanation.wire.v2`. Check that tag before interpreting a recording.
Older binaries can report `fsfs.explanation.payload.v1` on live output that
differs from the v1 fixture envelope described below.

| Command | Where to read the evidence |
|---|---|
| `fsfs search retry --explain --format json` | `data.explanations[path]` is a ranking. Validate it against `$defs/ranking`. Read the shared plan and optional outcome at `data.execution_plan` and `data.skip_reason`. |
| `fsfs explain R0 --format json` | `data.ranking` and `data.policy_decisions` describe the saved hit. The follow-up command uses the search's plan even when invoked with different flags. |
| `fsfs search retry --explain --stream --format jsonl` | On a complete generation, read `payload.explanation` in each explain frame after the returned ranking. For a legacy store, run search and follow-up explain separately. |

For direct and daemon-backed searches, the planner records its selected mode,
reason code, intent confidence in thousandths, and quality-stage directive.
The decision uses the planner's mode label (for example, `lexical_only`)
and that intent confidence. Its metadata records
`quality_enabled` as a string boolean, `quality_reason_code`, and the actual
`skip_reason` when present. An enabled stage can still time out. A saved
session without plan evidence yields an empty decision list. A follow-up
command cannot infer a historical decision from today's settings.

Live `trace` and `ranking.rank_movement` are null. Each component carries a
bounded confidence and numeric score breakdown. Lexical components can
include per-field `terms`. Each entry names the analyzed `term`, its
`field` and its `score`, with optional `doc_freq` and `idf`. A field can
appear with zero contribution. For example, a filename match can give
`title` a positive score while `content` has a score of zero. Check the
scores to identify contributors. The hit's snippet is display text and
may omit the matching term. The wire format supplies no source offsets
or mapping from normalized characters back to file bytes.

`fusion.rrf` records the lexical and joint vector contributions before
reranking. Raw lexical fallback tails omit that object. Fusion ranks are
zero-based. A missing lexical rank or score is null. Absent semantic or
hash-control inputs are omitted, and a hash-control generation uses only
the hash fields for vector evidence.

Run the offline CLI and stream checks from the repository root.

```bash
cargo test --locked -p frankensearch-fsfs --test explanation_payload_contract
```

## Version 1 fixture contract

Issue: `bd-2hz.5.4`  
Parent: `bd-2hz.5`

## Goal

Define a deterministic, machine-readable explanation payload that unifies:

- ranking explanation breakdowns
- policy decision explanations
- transport parity across CLI JSON, CLI TOON, and TUI explainability panels

This contract builds on the library-level explanation primitives from `bd-11n`
(`HitExplanation`, `ScoreComponent`, `ExplainedSource`, rank movement semantics)
and specifies the fsfs-facing payload surface.

## Normative Terms

- `MUST`: required for conformance
- `SHOULD`: expected default unless explicitly justified
- `MUST NOT`: forbidden behavior

## Version 1 envelope requirements

The v1 decision fixture carries `kind` and `v`. Its payload includes

- `schema_version` (`fsfs.explanation.payload.v1`)
- `query` (normalized query text used for planning/execution)
- optional `trace` linkage (`trace_id`, `event_id`, optional causal IDs)
- `ranking` block
- `policy_decisions[]` block

## Ranking Block Requirements

`ranking` MUST include:

- `doc_id`
- `final_score`
- `phase` (`Initial|Refined`)
- `reason_code`
- `confidence_per_mille` (0..1000)
- component breakdown rows in stable order

Optional ranking fields:

- `rank_movement` (phase-1 to phase-2 movement snapshot)
- `fusion` context (lexical/semantic source metadata)

Each component row MUST include:

- source enum (`lexical_bm25|semantic_fast|semantic_quality|semantic_blend|graph|rerank|hash_control|hash_control_blend`)
- summary string
- raw and normalized scores
- RRF contribution and blend weight
- bounded confidence score (`0..1000`)

## Policy Decision Block Requirements

`policy_decisions[]` MUST carry explicit domain + reason context.

Required fields per decision:

- `domain` (`query_intent|retrieval_budget|query_execution|degradation|discovery`)
- `decision`
- `reason_code`
- `confidence_per_mille` (0..1000)
- `summary`
- `metadata` (string map for machine replay and diagnostics)

## Transport Parity Rules

For equivalent payload input:

- CLI JSON MUST preserve all schema fields losslessly.
- CLI TOON MUST preserve stable enum labels and reason/confidence fields.
- TUI panel projection MUST preserve semantic meaning and reason-code visibility.

## Reason-Code and Confidence Constraints

- `reason_code` values MUST follow canonical fsfs naming conventions.
- `confidence_per_mille` fields MUST be clamped to `[0, 1000]`.
- Unknown policy domains MUST be rejected by schema validation.

## Validation Artifacts

- `schemas/fsfs-explanation-payload-v1.schema.json`
- `schemas/fixtures/fsfs-explanation-payload-contract-v1.json`
- `schemas/fixtures/fsfs-explanation-payload-decision-v1.json`
- `schemas/fixtures-invalid/fsfs-explanation-payload-invalid-*.json`
- `scripts/check_fsfs_explanation_payload_contract.sh`

## Validation Command

```bash
scripts/check_fsfs_explanation_payload_contract.sh --mode all
```
