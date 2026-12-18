# fsfs Streaming Query Protocol Contract (NDJSON + TOON)

Issue: `bd-2hz.6.4`  
Parent: `bd-2hz.6`

## Goal

Define deterministic machine protocol semantics for `fsfs search --stream` in both NDJSON and TOON formats.

## Event Taxonomy (Normative)

Every stream frame MUST be one of:

- `started`: first frame of a stream (`seq = 0`), carrying `stream_id`, `query`,
  `format`, and, when a readable vector generation exists,
  `vector_generation_id`, `vector_generation_is_hash` and `semantic_admitted`
- `progress`: pipeline progress update
- `result`: ranked search result item
- `explain`: explainability payload for a result
- `warning`: non-fatal warning
- `terminal`: final stream outcome + retry/exit policy

These names are stable and versioned by `schema_version = "fsfs.stream.query.v1"`.

The Started frame's generation identity describes the inspected index;
`semantic_admitted` is true only when the request already has an admitted
semantic provider. A direct cold query starts before provider admission and
reports false at that point. Its later result phases report actual execution.
A readable non-hash vector file alone does not establish runnable semantics.

Read `started.payload.skip_reason` when a search is expected to stop after
Initial. The field is optional. A fast-only policy reports `fast_only` for an
ordinary semantic query. A planner downgrade such as `query_low_confidence`
takes precedence, including on cache hits. A lexical complement reports
`lexical_complement`. Explicit lexical-only and quality-only searches report
`lexical_only` and `quality_only` respectively when those modes are active.
Use the phase progress and terminal frames to determine what actually ran.
An attempted refinement can still fail after the stream starts.

### Phase progress reason codes

Each delivered result phase is announced by one `progress` frame before its
`result` frames. Its `payload.reason_code` identifies the phase:

| `reason_code` | `payload.stage` | Meaning |
|---|---|---|
| `query.stream.initial_ready` | `retrieve.fast` (`retrieve.hash_control` for a hash control generation) | Initial results follow |
| `query.stream.refined_ready` | `retrieve.quality` | Quality-refined results follow |
| `query.stream.refinement_failed` | `retrieve.refinement_failed` | Refinement failed or timed out; the Initial results stand |

A daemon-served stream that replays a cached answer emits a progress frame
with `stage = cache` and `reason_code = daemon_cache_hit` before the replayed
phases.

When the caller requested reranking (`--rerank` or `search.rerank`), each phase
that carries a rerank outcome emits one more progress frame after its phase
frame and before its `result` frames: `stage = rerank`, `reason_code` from the
stage (`query.stage.rerank.applied` or a `query.stage.rerank.disabled.*` /
failure code), `completed_units` = hits the cross-encoder scored and
`total_units` = the head budget. Streams without a rerank request carry no
such frame.

Two optional fields on the frame carry evidence for the current phase.
These fields have the same meaning in direct and daemon-forwarded searches
and in JSONL and TOON.

- When quality refinement exceeds its deadline, the retrieval progress
  frame includes `quality_timeout` with `budget_ms`, `elapsed_ms` and
  `reason_code`. An expanded query can retain the timeout alongside the
  available rankings. Use `--quality-timeout-ms` to change this budget.
- On a result that the cross-encoder scored, `rerank.score` is its relevance
  in the inclusive range 0 to 1. Compare `rerank.original_rank` with
  `payload.rank` to see how the result moved. Both are one-based. The
  previous rank can exceed the requested page size. `payload.item.score`
  remains the retrieval score. Unscored results omit `rerank`. The stream
  omits raw logits and off-page scores. A rerank timeout is reported on the
  rerank progress frame and has its own `--rerank-timeout-ms` budget.

For example, a result with `payload.rank` equal to 3 and
`"rerank":{"score":0.75,"original_rank":5}` moved up two positions.

## Frame Envelope

Each frame MUST include:

- `v` (integer protocol version)
- `schema_version` (stable string)
- `stream_id` (stable stream correlation id)
- `seq` (monotonic per-stream sequence)
- `ts` (RFC3339 UTC)
- `command` (`search`)
- event payload (`started|progress|result|explain|warning|terminal`)

## Transport Semantics

### NDJSON mode (`--format jsonl`)

- One JSON object per line
- Each emitted frame ends with a single newline (`\n`)
- Line boundaries are frame boundaries

### TOON mode (`--format toon`)

- Frames are emitted with record-separator framing:
  - byte `0x1E` (RS) prefix
  - TOON payload bytes
  - trailing newline (`\n`)
- RS is the canonical frame boundary marker (TOON payload may be multi-line)

## Terminal + Retry Semantics

Terminal payload MUST include deterministic process-level semantics:

- `status`: `completed | failed | cancelled`
- `exit_code`: deterministic mapping from canonical error mapping
- `failure_category` (for failed/cancelled):
  - `config | index | model | resource | io | internal`
- `retry`:
  - `none`
  - `retry_after_ms { delay_ms, next_attempt, max_attempts }`
  - `retry_exhausted { exhausted_after }`

Rules:

- `completed` MUST use `exit_code = 0`, and MUST NOT carry retry guidance
- `cancelled` MUST use interrupted exit code (`130`) and retry `none`
- `failed` MUST use non-zero exit code and include failure category + error payload
- A terminal is the final record: no ordinary command envelope may follow it.
- After a partial write or flush failure, stop writing and do not replay or
  fall back to another query. A terminal cannot be guaranteed on a broken pipe.

## Exit/Fault Categorization Policy

`SearchError` classes map deterministically to categories and retryability:

- `config`: invalid config, query parse
- `index`: index not found/corrupt/version/dimension mismatch
- `model`: embedder/reranker/model availability and inference failures
- `resource`: timeout, insufficient responses, queue pressure, cancellation
- `io`: io/hash/durability-disabled
- `internal`: subsystem errors

Retry guidance is allowed only for retryable classes and bounded by retry budget.

## CLI Policy

- `--stream` is valid only for the `search` command
- `--stream` defaults to NDJSON if format is unspecified
- `--stream` only supports `jsonl` and `toon` formats

## Conformance Expectations

Implementations MUST prove with tests:

1. NDJSON frame roundtrip correctness
2. TOON frame roundtrip correctness (including ambiguous string tokens)
3. Terminal invariant validation
4. Deterministic failure category + retry guidance mapping
5. CLI stream-mode format/command guardrails
