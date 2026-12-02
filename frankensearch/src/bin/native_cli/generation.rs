//! Executable build, fixed-authority publication, and retained hybrid search.
//!
//! Staging creates a fresh private root under a trusted parent. The existing
//! qualified-root publisher independently admits and syncs every staged image
//! before changing AUTHORITY. An external receipt pins the exact authority and
//! vector identity for subsequent processes; it never discovers a replacement.

use std::collections::BTreeSet;
use std::error::Error;
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use asupersync::runtime::RuntimeBuilder;
use asupersync::runtime::blocking_pool::BlockingPoolHandle;
use frankensearch::native_ann::builder::deadline::NativeSearchDeadline;
use frankensearch::native_ann::builder::scope::NativeScopedGenerationSnapshot;
use frankensearch::native_ann::builder::{
    NativeBuildPrecision, NativeBuildRetrieval, NativeBuiltExactGeneration, NativeIndexBuilder,
};
use frankensearch::native_ann::{
    NativeGenerationReceipt as Receipt, NativeGenerationSavedAttempt as SavedAttempt,
    NativeGenerationSnapshot, NativeGenerationTopology, NativeProgressiveSearch, NativeSearchPhase,
};
use frankensearch::{
    Cx, Embedder, GenerationActivationV1, GenerationCandidateV1, GenerationPublisherV1,
    IndexableDocument, ScoredResult, SearchError,
};
#[cfg(test)]
use frankensearch_core::generation::{ArtifactGenerationIdentityV1, AuthoritySlotV1};
use frankensearch_core::generation::{
    AuthorityRefV1, CanonicalDocsetV1, CommitRange, EmbedderTierTag,
    FrozenEmbeddingIdentityBundleV1, GenerationAuthorityActionV1, GenerationRootSecurityProfileV1,
    QuantizationFormat,
};
use frankensearch_index::FsviV2IdentityBinding;
use frankensearch_index::generation_root::authority_publisher::{
    AUTHORITY_PUBLISHER_LOCK_BYTES_V1, AttemptPermitV1, ExpectedAuthorityPairV1,
    PublicationOutcomeV1, ReconcileOutcomeV1, WriterIdentityV1,
};
use frankensearch_index::generation_root::generation_reader::{
    SnapshotOpenOutcomeV1, activation_manifest_path_v1, component_object_path_v1,
};
use frankensearch_index::generation_root::{
    GENERATION_ROOT_AUTHORITY_FILE_BYTES, GenerationRootAnchorLayout, GenerationRootObjectWitness,
    QualifiedGenerationRoot,
};
use frankensearch_index::native_hnsw::HnswParams;
use frankensearch_index::vector_cohort::VectorCohortCoverage;
use serde::Deserialize;
use sha2::{Digest as _, Sha256};

use super::{
    DocumentInput, MAX_DOCUMENTS, MAX_INPUT_BYTES, MAX_RECEIPT_BYTES, MAX_RECORD_BYTES, Models,
    Result, SCHEMA, bad, emit, encode, execution_context, filter::Filter, models, new_generation,
    new_path, positive as number, query, query_cache, read_documents, serve::source,
    update as mutations, validate_query, value,
};

const RECEIPT_SCHEMA: &str = Receipt::EXACT_SCHEMA;

#[path = "authority_model_activation.rs"]
mod model_activation;

#[path = "authority_reindex.rs"]
mod reindex;

#[path = "authority_quality_completion.rs"]
mod quality_completion;

#[path = "authority_fast_completion.rs"]
mod fast_completion;

#[path = "authority_repair.rs"]
mod repair;

#[path = "authority_query.rs"]
mod query_controls;

const PROGRESSIVE_RECEIPT_SCHEMA: &str = Receipt::PROGRESSIVE_SCHEMA;
const PARTIAL_QUALITY_RECEIPT_SCHEMA: &str = Receipt::PARTIAL_QUALITY_SCHEMA;
#[cfg(test)]
const SELECTION_ONLY_RECEIPT_SCHEMA: &str = Receipt::SELECTION_ONLY_SCHEMA;
const DEFAULT_IMAGE_BYTES: usize = 256 * 1024 * 1024;
const MAX_AUTHORITY_MUTATIONS: usize = 1_000;
const MAX_HISTORY_HOPS: u64 = Receipt::MAX_HISTORY_HOPS;
const PROFILE: GenerationRootSecurityProfileV1 = Receipt::PROFILE;
const HELP: &str = "Fixed AUTHORITY search (explicit fast, quality, full, or partial topology)\n\n\
  authority-index --root NEW_ROOT --work-dir NEW_DIR --receipt NEW_JSON\n\
      --tier fast|quality|full|partial --source-low N --source-high N --cooperative-local\n\
      [--quality-ids '[\"document-a\",\"document-b\"]' (required for partial)]\n\
      [--input JSONL] [--model-dir DIR] [--batch-size N]\n\
      [--quality-backend onnx|native-int8|native-f32|native-multilingual]\n\
      [--quality-model-dir DIR] [--retrieval exact|hnsw] [--quality-retrieval exact|hnsw]\n\
      [--max-image-bytes N]\n\n\
  authority-complete-quality --from-receipt INCOMPLETE_JSON --work-dir NEW_DIR --receipt NEW_JSON\n\
      [--quality-ids '[\"document-a\",\"document-b\"]' (complete successor subset)]\n\
      [--max-new-quality-documents N (automatic next batch; excludes --quality-ids)]\n\
      [--model-dir DIR] [--quality-backend BACKEND] [--quality-model-dir DIR]\n\
      [--retrieval exact|hnsw] [--batch-size N] [--max-source-bytes N]\n\
      [--max-image-bytes N]\n\n\
  authority-complete-fast --from-receipt QUALITY_JSON --work-dir NEW_DIR --receipt NEW_JSON\n\
      [--model-dir DIR] [--quality-backend BACKEND] [--quality-model-dir DIR]\n\
      [--retrieval exact|hnsw] [--batch-size N] [--max-source-bytes N]\n\
      [--max-image-bytes N]\n\n\
  authority-rebuild --from-receipt OLD_JSON --work-dir NEW_DIR --receipt NEW_JSON\n\
      (--source-low N --source-high N [--input JSONL] | --retained-source)\n\
      [--max-source-bytes N] [--batch-size N]\n\
      [--model-dir DIR] [--quality-backend BACKEND] [--quality-model-dir DIR]\n\
      [--migrate-model] [--retrieval exact|hnsw] [--quality-retrieval exact|hnsw]\n\
      [--max-image-bytes N]\n\
      [--query TEXT --rollback-receipt NEW_JSON [--mode partial]\n\
       [--filter JSON] [--limit N] [--stream] [--timeout-ms N]\n\
       [--full-query JSON] [--reranker-dir DIR] [--rerank-window N]]\n\n\
  authority-update --from-receipt OLD_JSON --work-dir NEW_DIR --receipt NEW_JSON\n\
      --source-low N --source-high N [--input JSONL] [--replace-source]\n\
      [--allow-coverage-transition]\n\
      [--max-source-bytes N] [--batch-size N] [--max-image-bytes N]\n\
      [--model-dir DIR] [--quality-backend BACKEND] [--quality-model-dir DIR]\n\n\
  authority-repair --from-receipt DAMAGED_JSON --work-dir NEW_DIR --receipt NEW_JSON\n\
      --retrieval exact|hnsw [--quality-retrieval exact|hnsw] [--reuse-vectors]\n\
      [--complete-quality] [--migrate-model]\n\
      [--hnsw-seed N] [--quality-hnsw-seed N]\n\
      [--model-dir DIR] [--quality-backend BACKEND]\n\
      [--quality-model-dir DIR] [--batch-size N] [--max-source-bytes N]\n\
      [--max-image-bytes N]\n\n\
  authority-search --receipt JSON --query TEXT [--limit N] [--lexical-only]\n\
      [--current-receipt CURRENT_JSON]\n\
      [--model-dir DIR] [--quality-backend BACKEND] [--quality-model-dir DIR]\n\
      [--mode fast|quality|full|partial|lexical] [--stream] [--filter JSON] [--timeout-ms N]\n\
      [--full-query JSON] [--reranker-dir DIR] [--rerank-window N]\n\
      [--max-source-bytes N] [--max-image-bytes N]\n\n\
  authority-export --receipt JSON [--current-receipt CURRENT_JSON]\n\
      [--max-source-bytes N] [--max-image-bytes N]\n\n\
  authority-fetch --receipt JSON --doc-id ID [--offset-bytes N] [--max-bytes N]\n\
      [--current-receipt CURRENT_JSON]\n\
      [--include-metadata] [--filter JSON] [--max-source-bytes N]\n\
      [--max-image-bytes N]\n\n\
  authority-serve --receipt JSON [--limit N] [--allow-activation] [--allow-updates]\n\
      [--current-receipt CURRENT_JSON]\n\
      [--allow-model-activation]\n\
      [--lexical-only] [--timeout-ms N] [--query-cache-entries N]\n\
      [--full-query JSON] [--reranker-dir DIR] [--rerank-window N]\n\
      [--model-dir DIR] [--quality-backend BACKEND] [--quality-model-dir DIR]\n\
      [--filter JSON] [--max-source-bytes N] [--max-image-bytes N] [--batch-size N]\n\n\
  authority-recover --receipt JSON [--max-image-bytes N]\n\n\
  authority-rollback --from-receipt CURRENT_JSON --target-receipt PREDECESSOR_JSON\n\
      --receipt NEW_JSON [--allow-damaged-current] [--max-image-bytes N]\n\n\
This route builds one or two FSVI v2 tiers plus a retained Quill image.\n\
Full generations bind both producers and complete document coverage to one\n\
authority. Full search independently retrieves quality candidates, including\n\
documents absent from fast results. --stream emits Initial then Refined from\n\
the same retained generation. --mode fast or quality loads only that producer.\n\
Full generations support independently bound exact or native HNSW tiers.\n\
Search timeouts are total query budgets of 1..600000 milliseconds after startup\n\
admission and model loading. All query stages share one deadline; output delivery\n\
does not turn a completed final page into a timeout. A warm request's timeout_ms\n\
can shorten the server's --timeout-ms ceiling. A timed-out query leaves the\n\
retained authority and warm models available for subsequent requests.\n\
--full-query uses the ordinary CLI's validated fusion, candidate and graph-beam\n\
settings for full and explicit partial mode. Reranking requires a local --reranker-dir;\n\
its window defaults to 50 (1..1000). Only final eligible candidate source is\n\
read, bounded by --max-source-bytes, from the same retained authority. Streaming\n\
delivers Initial, Refined and, when performed, Reranked; buffered search requires\n\
every configured stage to succeed. The original timeout also covers reranking.\n\
Partial tuning searches the complete fast tier and only the covered quality rows.\n\
Reranking also supports\n\
fast-only and quality-only requests: streaming emits Initial or Quality, then\n\
Reranked when a nonempty eligible window is scored. Only the chosen embedding\n\
producer is queried; its scores and row ownership survive final ranking.\n\
Lexical requests skip reranking. Request tuning requires request_overrides:true\n\
in the server --full-query and an envelope {\"op\":\"search\",\"request\":{...},\n\
\"full_query\":{...}}. Overrides cannot increase server candidate, beam or rerank\n\
limits, change models/source scope, or extend its timeout ceiling.\n\
For index, rebuild and repair, --retrieval sets the shared policy. In full or\n\
partial generations, --quality-retrieval overrides it for the quality tier.\n\
Rebuild with only --quality-retrieval retains the prior primary configuration.\n\
New tiers default to exact. Sharded authority cohorts remain unsupported.\n\
authority-complete-fast upgrades a quality-only generation to full progressive\n\
search using its retained source. Only the new fast tier is embedded. Existing\n\
quality vectors, producer identity, precision and retrieval policy are preserved.\n\
The source checkpoint and document set stay unchanged. --retrieval selects only\n\
the new fast tier; quality policy overrides and source edits are refused.\n\
--tier partial requires --quality-ids with a nonempty proper subset of source IDs.\n\
Fast vectors and stored source cover every document; quality vectors cover exactly\n\
the selected IDs. Failed inference aborts the build without dropping requested IDs.\n\
Partial receipts use a distinct schema and authenticate actual quality coverage.\n\
They default to fast search; --mode partial explicitly enables quality refinement,\n\
including streaming, filters, deadlines and optional reranking. Full and direct\n\
quality modes require complete coverage and refuse partial generations. Results\n\
report quality document counts and coverage. Full-query tuning remains full-only.\n\
Partial generations support search, fetch, serve, attempt recovery and retained\n\
rollback. Updates preserve surviving covered IDs; new/uncovered IDs stay fast-only.\n\
Removing all covered or all uncovered IDs refuses before model loading/staging.\n\
Graph repair with --reuse-vectors preserves the exact subset. Partial rebuilds\n\
with --retained-source keep the source and covered IDs; fresh input replaces the\n\
source inventory, keeps only surviving covered IDs, and leaves new IDs fast-only.\n\
Empty or complete surviving quality coverage refuses before model loading.\n\
Both partial rebuild routes retain prepared-input contracts and tier precision;\n\
--migrate-model permits independent producer replacement. Rebuild --query requires\n\
--retained-source and explicit --mode partial, preserving the exact covered subset\n\
through preview and replay.\n\
Source-only partial repair preserves authenticated subset membership; older\n\
metadata without membership requires healthy vectors or explicit --complete-quality.\n\
Granted warm model activation\n\
preserves the exact partial source and covered IDs. Explicit quality\n\
completion accepts fast-only or partial sources. --quality-ids checkpoints a\n\
larger proper subset, retaining every covered ID. --max-new-quality-documents\n\
instead selects at most N missing IDs in lexicographic order, preserving existing\n\
vectors and completing full coverage on the final batch. Resume from its new\n\
receipt; --batch-size separately bounds each provider request. Omit both selection\n\
options to complete all rows.\n\
Warm sessions accept mode=partial and explicit activation of quality backfills.\n\
New indexes use exact retrieval unless --retrieval hnsw explicitly selects ANN.\n\
The selected ANN graph and its source identity are authenticated by AUTHORITY;\n\
missing or invalid graphs fail admission without substituting exact retrieval.\n\
Quality-only generations load and query their quality model directly. Models\n\
are local-only; unavailable or mismatched models fail without substitution.\n\
Source-low/high identify the inclusive source checkpoint supplied by the caller.\n\
Roots, work directories and receipts must be new, separate locations.\n\
Rebuild retains the selected root, topology and security profile, replaces the whole\n\
source cohort, and requires a new work directory and receipt outside the root.\n\
Source boundaries cannot regress. A change to either producer requires --migrate-model.\n\
With --retained-source, rebuild reads complete stored documents from the admitted\n\
generation and preserves its source checkpoint, without reading JSONL or stdin.\n\
This excludes --input and --source-low/high. --max-source-bytes bounds retained\n\
source for this mode, fresh partial rebuild reuse, and updates, defaulting to\n\
256 MiB of raw stored source bytes. Fresh nonpartial rebuilds accept this option\n\
only with --query, where it bounds query source reads.\n\
The existing 100000-document and 16 MiB encoded-record limits still apply.\n\
Rebuild inherits each tier's admitted retrieval policy, HNSW parameters and seed.\n\
Retained-source rebuilds preserve each tier's persisted F16 or F32 precision.\n\
An explicit --retrieval selects exact or default HNSW for every stored tier.\n\
Concurrent publication refuses the captured old selection; retry explicitly\n\
from the winning receipt. Rebuild never edits the old generation's images.\n\
Update applies bounded upsert/delete JSONL to the retained source, with the last\n\
operation for each ID winning. A batch whose final operations are all deletions\n\
loads no embedding models. It copies retained vector bytes, removes the selected\n\
live rows, and rebuilds the surviving lexical source and any declared graphs.\n\
Empty deltas and empty replacement inventories also need no models.\n\
With --replace-source, input instead contains ordinary index documents defining\n\
the complete successor inventory. Omitted IDs are deleted; duplicate IDs refuse.\n\
Unchanged content reuses its independently admitted vectors in either mode.\n\
Updates preserve the selected producers, topology, precision, and retrieval policy. Only changed or new\n\
content is embedded; complete vector, graph, and Quill images are still produced.\n\
The final cohort satisfies the combined encoded-source limits. Deleting every\n\
document publishes a complete empty generation that later updates can populate,\n\
except partial quality updates, which require --allow-coverage-transition when\n\
the surviving quality subset becomes empty or complete. This explicit option\n\
derives fast-only, full, or partial coverage from retained membership; it never\n\
embeds previously uncovered documents into quality. Empty successors are fast-only.\n\
Updates require nonbackward source checkpoints and a new work directory/receipt.\n\
Use rebuild for producer or retrieval changes. Update never changes old images.\n\
Repair explicitly admits the selected control state, metadata and complete stored\n\
source even when vector or ANN images are damaged or missing. It needs no healthy\n\
ancestor and never serves damaged images. Source-only repair rebuilds every stored tier\n\
with the selected producer identities, precision, source checkpoint and document\n\
fields, then publishes a complete higher-sequence Repair successor. Explicit\n\
--migrate-model permits locally selected replacement producers while preserving each\n\
tier's prepared-input contract and persisted precision. Both repair\n\
routes require explicit --retrieval exact or hnsw; old images remain untouched.\n\
With --reuse-vectors, repair instead requires intact authenticated vectors and\n\
never loads models. It preserves exact vector values and Quill bytes without\n\
exporting the corpus or running inference. This route preserves a partial subset\n\
only when both vector owners authenticate. Source-only partial repair instead\n\
uses authenticated quality membership in metadata, embedding every fast document\n\
and only the original quality subset. Historical metadata without membership\n\
requires healthy --reuse-vectors or explicit --complete-quality. The latter\n\
rebuilds full coverage even when the original partial vectors are damaged.\n\
For primary HNSW supply --hnsw-seed. A quality graph accepts its own\n\
--quality-hnsw-seed, required when the primary uses exact retrieval. If both\n\
tiers use HNSW they may share the primary seed. Choose fresh seeds to give\n\
the repaired graph a new immutable address before staging.\n\
Seed flags require HNSW, and --reuse-vectors excludes model directory/backend\n\
options, --complete-quality and --migrate-model. Repair accepts no replacement\n\
input or source advancement. Topology changes require explicit partial completion.\n\
Damaged source, control state, unsafe root entries or a competing head refuse.\n\
The root and its trusted parent must satisfy the qualified-root Linux ext4/btrfs\n\
contract. Unsupported filesystems fail before indexing. Cooperative-local is\n\
explicit: this command does not provide an external anti-rollback service.\n\
The receipt is durably written before publication and selects exactly one\n\
authority; its existence alone is not proof that publication committed.\n\
It also preserves the complete original attempt for recovery after a crash.\n\
authority-recover reconciles that attempt without republishing or loading models.\n\
authority-rollback restores an authenticated retained ancestor of a healthy\n\
current generation. It publishes a new higher authority sequence using the\n\
target's original images, producer and source checkpoint, without inference.\n\
Both receipts must name the same root and security profile. The target restores\n\
its original tier topology and exact quality coverage, including when undoing\n\
quality completion or an explicit coverage transition. It must be linked by\n\
exact retained manifests, with at most 1024 predecessor links.\n\
The new receipt is outside the root and supports authority-recover after a crash.\n\
Rollback normally admits the complete current generation. Explicit\n\
--allow-damaged-current instead authenticates its exact control state and\n\
manifest ancestry, then fully admits the selected healthy ancestor. It recovers\n\
from damaged or missing current and intermediate component images without serving\n\
them. Corrupt control anchors, ancestry manifests, unsafe root entries, or pending\n\
publication still refuse. Its image budget covers every retained manifest and\n\
the target components; the ancestry walk remains bounded to 1024 links.\n\
Recovery reports commit knowledge separately from bounded reader admission.\n\
Rebuild --query requires --migrate-model and --rollback-receipt. This offline\n\
identity-recovery path binds a typed RecoveryPlan to the exact old/candidate\n\
authorities, source, producers and request. Partial recovery also binds the actual\n\
quality subset's count and digest and retains partial coverage after success.\n\
It previews a nonempty semantic query before publication, replays it once after\n\
publication, and attempts one\n\
higher-sequence rollback on replay failure. Cancellation or uncertain publication\n\
keeps its actual outcome and receipts; neither grants permission to republish.\n\
The original filter, fusion/candidate/beam policy and retained reranker are used\n\
for both preview and replay and are bound into the recovery request digest.\n\
--timeout-ms bounds each complete query independently: one budget for preview\n\
and a fresh equal budget for replay. Build, publication and rollback are outside\n\
these query budgets. Preview timeout never publishes; replay timeout attempts\n\
the same expected-old rollback as another query failure. Full-query tuning\n\
requires a full generation; reranking also supports single-tier recovery.\n\
Every requested rerank must succeed in both preview and replay.\n\
Publication failures report not_committed, unknown, or committed separately\n\
from serving activation. Existing roots and authority heads are never replaced\n\
by authority-index. Search refuses a head different from the receipt.\n\
Search/fetch/serve may explicitly read an authenticated retained ancestor\n\
with --receipt HISTORICAL_JSON --current-receipt CURRENT_JSON. Both complete\n\
generations and intermediate manifests share the combined image budget.\n\
Traversal follows exact predecessor references for at most 1024 links; missing\n\
or corrupt ancestry refuses, without affecting ordinary current-head reads.\n\
The target may have different producers or topology; semantic reads load its\n\
models. Historical sessions are read-only and exclude every activation/update\n\
grant. Responses identify the retained target and its authenticating current\n\
authority. No publication, arbitrary history discovery or damaged-current\n\
fallback occurs. A warm historical reader stays on that target after publication.\n\
The default encoded-image budget is 256 MiB, checked before component reads.\n\
authority-serve retains one admitted generation and its local models for bounded\n\
JSONL requests. --query-cache-entries enables an in-memory bound query embedding\n\
cache of 1..1024 entries per producer; 0 (the default) disables it. Cache keys\n\
include the exact query and full producer/input identity. Oversized queries or\n\
vectors bypass it, and document/update inference always uses uncached models.\n\
Data activation and updates retain query embeddings while retrieval uses the\n\
new snapshot. Quality completion retains the fast cache and adds a separate\n\
quality cache. Model activation installs fresh caches only after admission;\n\
failed activation preserves the previous caches. Enabled caching excludes\n\
--lexical-only. Query/filter text and embeddings are never written to disk.\n\
Requests use {\"id\":\"q1\",\"query\":\"text\",\"limit\":10} and may select\n\
\"mode\":\"fast\"|\"quality\"|\"full\"|\"partial\" and \"stream\":true. Full is the default for\n\
a full generation. Streaming emits each requested semantic stage and an optional\n\
final Reranked frame; empty or exclusion-only pools skip the scorer. It never follows a new\n\
authority implicitly. With --allow-activation, an explicit request may select a\n\
new receipt: {\"op\":\"activate\",\"receipt\":\"/absolute/new.json\",\n\
\"expected_authority\":[...the current ready/results authority bytes...]}.\n\
Activation keeps the same qualified root, topology and security profile. Semantic\n\
sessions also require the same producers; lexical sessions have no loaded models.\n\
It admits the complete currently selected successor before swapping readers;\n\
rejection retains the previous reader and returns a bounded failed response.\n\
Authority sequence must advance, including rollback to older artifact generations.\n\
With --allow-model-activation, op=activate_model can install a published model\n\
migration using an exact receipt, expected_authority and explicit local model\n\
paths. All selected producers, images and fixed scope are validated before the\n\
swap; failure retains the old complete selection. Topology and prepared-input\n\
contracts stay fixed. No model is downloaded and no new authority is published.\n\
Partial model activation also requires the exact source checkpoint, full source,\n\
Quill image and authenticated quality-covered IDs; it cannot expand coverage.\n\
The same grant accepts op=activate_rollback with the exact receipt and\n\
expected_authority to adopt an already published authority-rollback. Its current\n\
authenticated manifest must declare rollback. The restored topology, source and\n\
quality coverage replace the serving selection together; the primary tier and\n\
prepared-input contracts stay fixed. Matching producers and their query caches\n\
are retained, and fast-only restoration drops both quality handles. Missing or\n\
changed producers require explicit local model paths for only those tiers.\n\
Omit model options when all required producers can be retained. Admission, scope,\n\
loading or concurrent-head failure preserves every previous serving field.\n\
The same grant accepts op=activate_quality_completion for an already published\n\
authority-complete-quality successor of a fast-only or partial session. Each\n\
partial successor must preserve all covered IDs and expand actual membership.\n\
It retains the fast\n\
model and loads only the explicitly selected quality model, using quality_backend\n\
and quality_model_dir for native quality or model_dir for ONNX. The exact fast\n\
identity, retrieval policy, source checkpoint, document set and Quill image must\n\
match the serving generation. Partial successors keep explicit partial retrieval;\n\
full/quality queries become available after full coverage admission and a final\n\
current-head check. Failure keeps the previous serving selection.\n\
With both --allow-updates and --allow-model-activation, op=complete_quality\n\
builds, publishes and installs quality coverage directly in the warm session.\n\
Supply expected_authority, new absolute work_dir and new_receipt paths. Optional\n\
quality_ids is the complete desired covered subset: nonempty, unique, strictly\n\
larger than current coverage, retaining every covered ID. Alternatively,\n\
max_new_quality_documents bounds the next missing IDs in lexicographic order\n\
and automatically completes full coverage on the final batch. The two selectors\n\
are exclusive; omit both for full completion. Null and zero limits are refused.\n\
Source documents and their checkpoint stay retained.\n\
A fast-only session loads only the explicitly selected local quality model:\n\
quality_backend plus quality_model_dir for native quality, or model_dir for ONNX.\n\
A partial session retains both model instances and rejects replacement model\n\
options. Fast vectors are always reused; previously covered quality vectors and\n\
query caches are retained. Optional retrieval=exact|hnsw selects quality retrieval;\n\
otherwise existing quality policy is retained. Fast retrieval stays unchanged.\n\
The request inherits --batch-size, source/image budgets and the fixed filter.\n\
Replies report publication and serving separately. Partial coverage advertises\n\
fast/partial/lexical; full/quality become available only after complete admission.\n\
Explicit --lexical-only on authority-search/serve runs retained Quill keyword\n\
search without loading or invoking a model. It excludes model options. With\n\
--allow-updates, it accepts only final deletions, including empty checkpoint\n\
advances and empty replacement inventories; final upserts are refused. Ready and\n\
update replies advertise update_operations. Source fetch and granted activation\n\
remain available. The complete authority still must pass component admission. Results report mode/retrieval\n\
lexical and raw BM25 scores. Warm requests may choose mode=lexical; a lexical\n\
session refuses fast/quality/full. There is no automatic fallback after a model error.\n\
With --allow-updates, an explicit update request can publish and serve a successor\n\
using the retained model: op=update, expected_authority, work_dir, new_receipt,\n\
source_low, source_high, and exactly one of changes (upsert/delete objects) or\n\
documents (the complete replacement inventory). Destinations must be new\n\
absolute paths. At most 1000 mutations or documents fit within the 1 MiB request\n\
budget. Empty changes advance the checkpoint; empty documents clear a complete\n\
cohort. --batch-size requires this flag. Partial updates retain their covered IDs\n\
and require a nonempty proper quality subset by default. On a partial selection,\n\
allow_coverage_transition=true explicitly permits full, fast-only, or empty\n\
successors derived from surviving coverage. It never embeds newly covered IDs.\n\
The session retains its fast model/cache and drops the quality model/cache only\n\
when no covered IDs survive. Replies advertise the successor's query modes.\n\
Updates retain producer, precision and retrieval policy. They save a recovery\n\
receipt before publication, compare the original authority pair, and install the\n\
exact admitted successor. They report publication separately from reader activation.\n\
Queries retain the old selection after refusal or unresolved publication; further\n\
writes require the retained authority to remain current with no unresolved attempt.\n\
Search/fetch/serve --filter accepts exact IDs, a literal id_prefix, and string-valued\n\
metadata. Every present constraint must match the retained source document.\n\
Search requests may include a filter object; it intersects the server's fixed\n\
filter and cannot widen it. Membership filters vector and lexical candidates\n\
before fusion. Hybrid queries, including empty scopes, require the selected producer.\n\
Filtered source export is bounded by --max-source-bytes (default 256 MiB).\n\
Exact IDs and literal ID prefixes restrict stored-field reads before metadata\n\
filtering. A metadata-only filter inspects the complete source.\n\
The fixed server scope stays on its retained generation. Activation and updates\n\
prepare its successor membership before changing selection or publication.\n\
Unfiltered queries do not export source.\n\
authority-export writes the complete selected source as ordinary index JSONL.\n\
It validates the full inventory before writing stdout and loads no models.\n\
--max-source-bytes bounds both raw source and encoded output, with the index\n\
input limits also enforced. Empty selections emit zero records. Current complete\n\
topologies can export with damaged vectors or graphs through authenticated source.\n\
Partial selections can do the same when metadata authenticates their exact\n\
quality membership. Older partial metadata without that proof still requires\n\
healthy vectors; a damaged graph is allowed. Historical export requires healthy\n\
current and target selections and normal ancestry admission.\n\
authority-fetch reads one selected document window without loading a model.\n\
Its receipt selects the exact current authority unless --current-receipt selects\n\
its authenticated predecessor explicitly. Offsets default to\n\
zero, max-bytes to 8192 (allowed 4..65536), and metadata is opt-in. The source\n\
budget covers that document's full stored fields before copying, not the corpus.\n\
Read-only source requests use op=fetch, expected_authority, and documents with\n\
doc_id, offset_bytes, max_bytes and include_metadata. The exact retained authority\n\
must match before source lookup. Requests allow up to 32 UTF-8 windows, at most\n\
64 KiB each; the complete encoded reply is limited to 1 MiB. Fixed and request\n\
filters restrict source access.\n\
Unfiltered fetch materializes only distinct requested documents, bounded by\n\
--max-source-bytes; no model runs and no current path or authority is reopened.\n\
Requests are limited to 1 MiB; oversized input or output failure ends the session.\n\
Send quit/exit or close stdin to stop. Reads block on the owning execution lane.\n\
Work files remain available after completion or failure. Stdout is JSON.\n";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Command {
    Index,
    CompleteQuality,
    CompleteFast,
    Rebuild,
    Update,
    Repair,
    Search,
    Fetch,
    Export,
    Serve,
    Recover,
    Rollback,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
enum QueryMode {
    Fast,
    Quality,
    Full,
    Partial,
    Lexical,
}

impl QueryMode {
    const fn is_progressive(self) -> bool {
        matches!(self, Self::Full | Self::Partial)
    }

    const fn as_str(self) -> &'static str {
        match self {
            Self::Fast => "fast",
            Self::Quality => "quality",
            Self::Full => "full",
            Self::Partial => "partial",
            Self::Lexical => "lexical",
        }
    }
}

#[expect(
    clippy::struct_excessive_bools,
    reason = "Mirrors independent CLI switches; parsing checks command and consent conflicts"
)]
struct Options {
    command: Command,
    root: Option<PathBuf>,
    work: Option<PathBuf>,
    receipt: PathBuf,
    current_receipt: Option<PathBuf>,
    from_receipt: Option<PathBuf>,
    target_receipt: Option<PathBuf>,
    rollback_receipt: Option<PathBuf>,
    input: Option<PathBuf>,
    models: Option<PathBuf>,
    quality: models::QualityOptions,
    tier: Option<EmbedderTierTag>,
    progressive: bool,
    partial_quality: bool,
    quality_ids: Option<Vec<String>>,
    max_new_quality_documents: Option<usize>,
    mode: Option<QueryMode>,
    stream: bool,
    timeout_ms: Option<u64>,
    full_query: Option<query::FullQuery>,
    reranker_dir: Option<PathBuf>,
    rerank_window: usize,
    query_cache: query_cache::Config,
    retrieval: Option<NativeBuildRetrieval>,
    quality_retrieval: Option<NativeBuildRetrieval>,
    repair_vectors: repair::RetainedVectorOptions,
    source_low: Option<u64>,
    source_high: Option<u64>,
    query: Option<String>,
    doc_id: Option<String>,
    offset_bytes: usize,
    max_bytes: usize,
    include_metadata: bool,
    lexical_only: bool,
    filter: Option<Filter>,
    limit: usize,
    batch_size: usize,
    max_image_bytes: usize,
    max_source_bytes: usize,
    max_source_bytes_explicit: bool,
    cooperative_local: bool,
    migrate_model: bool,
    complete_quality: bool,
    retained_source: bool,
    replace_source: bool,
    allow_coverage_transition: bool,
    allow_activation: bool,
    allow_model_activation: bool,
    allow_updates: bool,
    allow_damaged_current: bool,
}

pub fn is_command(command: &str) -> bool {
    matches!(
        command,
        "authority-index"
            | "authority-complete-quality"
            | "authority-complete-fast"
            | "authority-rebuild"
            | "authority-update"
            | "authority-repair"
            | "authority-search"
            | "authority-fetch"
            | "authority-export"
            | "authority-serve"
            | "authority-recover"
            | "authority-rollback"
    )
}

impl Options {
    fn parse(args: impl IntoIterator<Item = String>) -> Result<Option<Self>> {
        let mut args = args.into_iter();
        let command = match args.next().as_deref() {
            Some("authority-index") => Command::Index,
            Some("authority-complete-quality") => Command::CompleteQuality,
            Some("authority-complete-fast") => Command::CompleteFast,
            Some("authority-rebuild") => Command::Rebuild,
            Some("authority-update") => Command::Update,
            Some("authority-repair") => Command::Repair,
            Some("authority-search") => Command::Search,
            Some("authority-fetch") => Command::Fetch,
            Some("authority-export") => Command::Export,
            Some("authority-serve") => Command::Serve,
            Some("authority-recover") => Command::Recover,
            Some("authority-rollback") => Command::Rollback,
            _ => return Err(bad("unknown authority command")),
        };
        let mut options = Self {
            command,
            root: None,
            work: None,
            receipt: PathBuf::new(),
            current_receipt: None,
            from_receipt: None,
            target_receipt: None,
            rollback_receipt: None,
            input: None,
            models: None,
            quality: models::QualityOptions::default(),
            tier: None,
            progressive: false,
            partial_quality: false,
            quality_ids: None,
            max_new_quality_documents: None,
            mode: None,
            stream: false,
            timeout_ms: None,
            full_query: None,
            reranker_dir: None,
            rerank_window: 50,
            query_cache: query_cache::Config::default(),
            retrieval: None,
            quality_retrieval: None,
            repair_vectors: repair::RetainedVectorOptions::default(),
            source_low: None,
            source_high: None,
            query: None,
            doc_id: None,
            offset_bytes: 0,
            max_bytes: 8 * 1024,
            include_metadata: false,
            lexical_only: false,
            filter: None,
            limit: 10,
            batch_size: 64,
            max_image_bytes: DEFAULT_IMAGE_BYTES,
            max_source_bytes: MAX_INPUT_BYTES,
            max_source_bytes_explicit: false,
            cooperative_local: false,
            migrate_model: false,
            complete_quality: false,
            retained_source: false,
            replace_source: false,
            allow_coverage_transition: false,
            allow_activation: false,
            allow_model_activation: false,
            allow_updates: false,
            allow_damaged_current: false,
        };
        let mut seen = BTreeSet::new();
        while let Some(flag) = args.next() {
            if matches!(flag.as_str(), "--help" | "-h") {
                return Ok(None);
            }
            if !seen.insert(flag.clone()) {
                return Err(bad("an option may only be supplied once"));
            }
            match flag.as_str() {
                "--receipt" => options.receipt = PathBuf::from(value(&mut args)?),
                "--current-receipt"
                    if matches!(
                        command,
                        Command::Search | Command::Fetch | Command::Export | Command::Serve
                    ) =>
                {
                    options.current_receipt = Some(PathBuf::from(value(&mut args)?));
                }
                "--from-receipt"
                    if matches!(
                        command,
                        Command::Rebuild
                            | Command::CompleteQuality
                            | Command::CompleteFast
                            | Command::Update
                            | Command::Repair
                            | Command::Rollback
                    ) =>
                {
                    options.from_receipt = Some(PathBuf::from(value(&mut args)?));
                }
                "--target-receipt" if command == Command::Rollback => {
                    options.target_receipt = Some(PathBuf::from(value(&mut args)?));
                }
                "--rollback-receipt" if command == Command::Rebuild => {
                    options.rollback_receipt = Some(PathBuf::from(value(&mut args)?));
                }
                "--allow-damaged-current" if command == Command::Rollback => {
                    options.allow_damaged_current = true;
                }
                "--migrate-model" if matches!(command, Command::Rebuild | Command::Repair) => {
                    options.migrate_model = true;
                }
                "--complete-quality" if command == Command::Repair => {
                    options.complete_quality = true;
                }
                "--retained-source" if command == Command::Rebuild => {
                    options.retained_source = true;
                }
                "--replace-source" if command == Command::Update => {
                    options.replace_source = true;
                }
                "--allow-coverage-transition" if command == Command::Update => {
                    options.allow_coverage_transition = true;
                }
                "--max-source-bytes"
                    if matches!(
                        command,
                        Command::Rebuild
                            | Command::CompleteQuality
                            | Command::CompleteFast
                            | Command::Update
                            | Command::Repair
                            | Command::Search
                            | Command::Fetch
                            | Command::Export
                            | Command::Serve
                    ) =>
                {
                    options.max_source_bytes = number(&value(&mut args)?, usize::MAX)?;
                    options.max_source_bytes_explicit = true;
                }
                "--filter"
                    if matches!(
                        command,
                        Command::Search | Command::Fetch | Command::Serve | Command::Rebuild
                    ) =>
                {
                    options.filter = Some(Filter::parse(&value(&mut args)?)?);
                }
                "--allow-activation" if command == Command::Serve => {
                    options.allow_activation = true;
                }
                "--allow-updates" if command == Command::Serve => options.allow_updates = true,
                "--allow-model-activation" if command == Command::Serve => {
                    options.allow_model_activation = true;
                }
                "--lexical-only" if matches!(command, Command::Search | Command::Serve) => {
                    options.lexical_only = true;
                }
                "--model-dir"
                    if !matches!(
                        command,
                        Command::Fetch | Command::Export | Command::Recover | Command::Rollback
                    ) =>
                {
                    options.models = Some(PathBuf::from(value(&mut args)?));
                }
                "--quality-backend"
                    if !matches!(
                        command,
                        Command::Fetch | Command::Export | Command::Recover | Command::Rollback
                    ) =>
                {
                    options.quality.backend =
                        Some(models::QualityBackend::parse(&value(&mut args)?)?);
                }
                "--quality-model-dir"
                    if !matches!(
                        command,
                        Command::Fetch | Command::Export | Command::Recover | Command::Rollback
                    ) =>
                {
                    options.quality.directory = Some(PathBuf::from(value(&mut args)?));
                }
                "--max-image-bytes" => {
                    options.max_image_bytes = number(&value(&mut args)?, usize::MAX)?;
                }
                "--root" if command == Command::Index => {
                    options.root = Some(PathBuf::from(value(&mut args)?));
                }
                "--work-dir"
                    if matches!(
                        command,
                        Command::Index
                            | Command::CompleteQuality
                            | Command::CompleteFast
                            | Command::Rebuild
                            | Command::Update
                            | Command::Repair
                    ) =>
                {
                    options.work = Some(PathBuf::from(value(&mut args)?));
                }
                "--input"
                    if matches!(command, Command::Index | Command::Rebuild | Command::Update) =>
                {
                    options.input = Some(PathBuf::from(value(&mut args)?));
                }
                "--tier" if command == Command::Index => {
                    options.tier = Some(match value(&mut args)?.as_str() {
                        "fast" => EmbedderTierTag::Fast,
                        "quality" => EmbedderTierTag::Quality,
                        "full" => {
                            options.progressive = true;
                            EmbedderTierTag::Fast
                        }
                        "partial" => {
                            options.partial_quality = true;
                            EmbedderTierTag::Fast
                        }
                        _ => {
                            return Err(bad(
                                "authority tier must be fast, quality, full, or partial",
                            ));
                        }
                    });
                }
                "--quality-ids" if matches!(command, Command::Index | Command::CompleteQuality) => {
                    let encoded = value(&mut args)?;
                    if encoded.len() > MAX_RECORD_BYTES {
                        return Err(bad("quality ID selection exceeds the encoded-record limit"));
                    }
                    let ids: Vec<String> = serde_json::from_str(&encoded)
                        .map_err(|_| bad("--quality-ids requires a JSON array of document IDs"))?;
                    let unique: BTreeSet<_> = ids.iter().collect();
                    if ids.is_empty()
                        || ids.len() > MAX_DOCUMENTS
                        || unique.len() != ids.len()
                        || ids
                            .iter()
                            .any(|id| id.trim().is_empty() || id.contains('\0'))
                    {
                        return Err(bad(
                            "quality IDs must be nonempty, unique, NUL-free document IDs",
                        ));
                    }
                    options.quality_ids = Some(ids);
                }
                "--max-new-quality-documents" if command == Command::CompleteQuality => {
                    options.max_new_quality_documents =
                        Some(number(&value(&mut args)?, MAX_DOCUMENTS)?);
                }
                "--source-low"
                    if matches!(command, Command::Index | Command::Rebuild | Command::Update) =>
                {
                    options.source_low = Some(source_sequence(&value(&mut args)?)?);
                }
                "--source-high"
                    if matches!(command, Command::Index | Command::Rebuild | Command::Update) =>
                {
                    options.source_high = Some(source_sequence(&value(&mut args)?)?);
                }
                "--batch-size"
                    if matches!(
                        command,
                        Command::Index
                            | Command::CompleteQuality
                            | Command::CompleteFast
                            | Command::Rebuild
                            | Command::Update
                            | Command::Repair
                            | Command::Serve
                    ) =>
                {
                    options.batch_size = number(&value(&mut args)?, MAX_DOCUMENTS)?;
                }
                "--retrieval" | "--quality-retrieval"
                    if matches!(command, Command::Index | Command::Rebuild | Command::Repair)
                        || (matches!(
                            command,
                            Command::CompleteQuality | Command::CompleteFast
                        ) && flag == "--retrieval") =>
                {
                    let policy = match value(&mut args)?.as_str() {
                        "exact" => NativeBuildRetrieval::Exact,
                        "hnsw" => NativeBuildRetrieval::Hnsw {
                            params: HnswParams::default(),
                            seed: 42,
                        },
                        _ => return Err(bad("authority retrieval must be exact or hnsw")),
                    };
                    if flag == "--quality-retrieval" {
                        options.quality_retrieval = Some(policy);
                    } else {
                        options.retrieval = Some(policy);
                    }
                }
                "--reuse-vectors" if command == Command::Repair => {
                    options.repair_vectors.reuse_vectors = true;
                }
                "--hnsw-seed" if command == Command::Repair => {
                    options.repair_vectors.primary_seed = Some(
                        value(&mut args)?
                            .parse()
                            .map_err(|_| bad("HNSW seed must be an unsigned 64-bit integer"))?,
                    );
                }
                "--quality-hnsw-seed" if command == Command::Repair => {
                    options.repair_vectors.quality_seed =
                        Some(value(&mut args)?.parse().map_err(|_| {
                            bad("quality HNSW seed must be an unsigned 64-bit integer")
                        })?);
                }
                "--cooperative-local" if command == Command::Index => {
                    options.cooperative_local = true;
                }
                "--query" if matches!(command, Command::Search | Command::Rebuild) => {
                    options.query = Some(value(&mut args)?);
                }
                "--doc-id" if command == Command::Fetch => {
                    options.doc_id = Some(value(&mut args)?);
                }
                "--offset-bytes" if command == Command::Fetch => {
                    options.offset_bytes = value(&mut args)?
                        .parse()
                        .map_err(|_| bad("fetch offset must be an unsigned byte count"))?;
                }
                "--max-bytes" if command == Command::Fetch => {
                    options.max_bytes = number(&value(&mut args)?, source::MAX_CONTENT_BYTES)?;
                }
                "--include-metadata" if command == Command::Fetch => {
                    options.include_metadata = true;
                }
                "--limit"
                    if matches!(command, Command::Search | Command::Serve | Command::Rebuild) =>
                {
                    options.limit = number(&value(&mut args)?, 1_000)?;
                }
                "--timeout-ms"
                    if matches!(command, Command::Search | Command::Serve | Command::Rebuild) =>
                {
                    options.timeout_ms =
                        Some(value(&mut args)?.parse().map_err(|_| {
                            bad("query timeout must be an unsigned millisecond count")
                        })?);
                    query::validate_timeout(options.timeout_ms)?;
                }
                "--query-cache-entries" if command == Command::Serve => {
                    options.query_cache = query_cache::Config::parse(&value(&mut args)?)?;
                }
                "--full-query"
                    if matches!(command, Command::Search | Command::Serve | Command::Rebuild) =>
                {
                    options.full_query = Some(query::FullQuery::parse(&value(&mut args)?)?);
                }
                "--reranker-dir"
                    if matches!(command, Command::Search | Command::Serve | Command::Rebuild) =>
                {
                    options.reranker_dir = Some(PathBuf::from(value(&mut args)?));
                }
                "--rerank-window"
                    if matches!(command, Command::Search | Command::Serve | Command::Rebuild) =>
                {
                    options.rerank_window = number(&value(&mut args)?, 1_000)?;
                }
                "--mode" if matches!(command, Command::Search | Command::Rebuild) => {
                    options.mode = Some(match value(&mut args)?.as_str() {
                        "fast" => QueryMode::Fast,
                        "quality" => QueryMode::Quality,
                        "full" => QueryMode::Full,
                        "partial" => QueryMode::Partial,
                        "lexical" => QueryMode::Lexical,
                        _ => {
                            return Err(bad(
                                "authority search mode must be fast, quality, full, partial, or lexical",
                            ));
                        }
                    });
                }
                "--stream" if matches!(command, Command::Search | Command::Rebuild) => {
                    options.stream = true;
                }
                _ => return Err(bad("unknown or inapplicable authority option")),
            }
        }
        if options.receipt.as_os_str().is_empty() {
            return Err(bad("authority commands require --receipt"));
        }
        if options.current_receipt.is_some()
            && (options.allow_activation || options.allow_model_activation || options.allow_updates)
        {
            return Err(bad(
                "--current-receipt selects a read-only predecessor and excludes activation and update grants",
            ));
        }
        if options.lexical_only && options.mode.is_some_and(|mode| mode != QueryMode::Lexical) {
            return Err(bad("--lexical-only conflicts with a semantic --mode"));
        }
        options.lexical_only |= options.mode == Some(QueryMode::Lexical);
        if options.lexical_only
            && (options.models.is_some()
                || options.quality.backend.is_some()
                || options.quality.directory.is_some()
                || options.full_query.is_some()
                || options.reranker_dir.is_some()
                || options.query_cache.enabled()
                || seen.contains("--rerank-window")
                || options.allow_model_activation)
        {
            return Err(bad(
                "--lexical-only excludes model options, query caching, full-query tuning, reranking, and model activation",
            ));
        }
        if seen.contains("--rerank-window") && options.reranker_dir.is_none() {
            return Err(bad("--rerank-window requires --reranker-dir"));
        }
        if command == Command::Search
            && options.mode.is_some_and(|mode| !mode.is_progressive())
            && options.full_query.is_some()
        {
            return Err(bad(
                "full-query tuning requires --mode full or --mode partial",
            ));
        }
        match command {
            Command::Index => {
                if options.root.is_none() || options.work.is_none() || !options.cooperative_local {
                    return Err(bad(
                        "authority-index requires --root, --work-dir, and --cooperative-local",
                    ));
                }
                let tier = options
                    .tier
                    .ok_or_else(|| bad("authority-index requires --tier"))?;
                if options.partial_quality != options.quality_ids.is_some() {
                    return Err(bad("--tier partial and --quality-ids require each other"));
                }
                options
                    .validate_quality_retrieval(options.progressive || options.partial_quality)?;
                options.quality.validate_usage(
                    tier == EmbedderTierTag::Quality
                        || options.progressive
                        || options.partial_quality,
                )?;
                options.source_cut()?;
            }
            Command::Search => validate_query(
                options
                    .query
                    .as_deref()
                    .ok_or_else(|| bad("authority-search requires --query"))?,
            )?,
            Command::Fetch => {
                options.fetch_document()?;
            }
            Command::CompleteQuality => {
                if options.from_receipt.is_none() || options.work.is_none() {
                    return Err(bad(
                        "authority-complete-quality requires --from-receipt and --work-dir",
                    ));
                }
                if options.quality_ids.is_some() && options.max_new_quality_documents.is_some() {
                    return Err(bad(
                        "--quality-ids and --max-new-quality-documents cannot be combined",
                    ));
                }
                options.quality.validate_usage(true)?;
            }
            Command::CompleteFast => {
                if options.from_receipt.is_none() || options.work.is_none() {
                    return Err(bad(
                        "authority-complete-fast requires --from-receipt and --work-dir",
                    ));
                }
                options.quality.validate_usage(true)?;
            }
            Command::Rebuild => {
                if options.from_receipt.is_none() || options.work.is_none() {
                    return Err(bad(
                        "authority-rebuild requires --from-receipt and --work-dir",
                    ));
                }
                if let Some(query) = &options.query {
                    validate_query(query)?;
                    if !options.migrate_model || options.rollback_receipt.is_none() {
                        return Err(bad(
                            "authority-rebuild --query requires --migrate-model and --rollback-receipt",
                        ));
                    }
                    if options.mode.is_some()
                        && (options.mode != Some(QueryMode::Partial) || !options.retained_source)
                    {
                        return Err(bad(
                            "authority-rebuild --mode requires partial and --retained-source",
                        ));
                    }
                } else if options.rollback_receipt.is_some()
                    || options.mode.is_some()
                    || options.filter.is_some()
                    || options.stream
                    || options.timeout_ms.is_some()
                    || options.full_query.is_some()
                    || options.reranker_dir.is_some()
                    || seen.contains("--limit")
                {
                    return Err(bad(
                        "rebuild query policy, stream and rollback options require --query",
                    ));
                }
                if options.retained_source {
                    if options.input.is_some()
                        || options.source_low.is_some()
                        || options.source_high.is_some()
                    {
                        return Err(bad(
                            "--retained-source excludes --input, --source-low, and --source-high",
                        ));
                    }
                } else {
                    // A partial replacement still reads retained source for
                    // reuse. Resolve this option's applicability from the
                    // authenticated predecessor receipt before root/input I/O.
                    options.source_cut()?;
                }
            }
            Command::Update => {
                if options.from_receipt.is_none() || options.work.is_none() {
                    return Err(bad(
                        "authority-update requires --from-receipt and --work-dir",
                    ));
                }
                options.source_cut()?;
            }
            Command::Repair => {
                if options.from_receipt.is_none() || options.work.is_none() {
                    return Err(bad(
                        "authority-repair requires --from-receipt and --work-dir",
                    ));
                }
                repair::validate_options(&options)?;
            }
            Command::Rollback => {
                if options.from_receipt.is_none() || options.target_receipt.is_none() {
                    return Err(bad(
                        "authority-rollback requires --from-receipt and --target-receipt",
                    ));
                }
            }
            Command::Serve => {
                if !options.allow_updates && seen.contains("--batch-size") {
                    return Err(bad("authority-serve --batch-size requires --allow-updates"));
                }
            }
            Command::Recover | Command::Export => {}
        }
        Ok(Some(options))
    }

    fn fetch_document(&self) -> Result<source::DocumentRequest> {
        source::DocumentRequest::new(
            self.doc_id
                .clone()
                .ok_or_else(|| bad("authority-fetch requires --doc-id"))?,
            self.offset_bytes,
            self.max_bytes,
            self.include_metadata,
        )
    }

    fn build_retrieval(&self, previous: Option<NativeBuildRetrieval>) -> NativeBuildRetrieval {
        self.retrieval.or(previous).unwrap_or_default()
    }

    fn build_quality_retrieval(
        &self,
        previous: Option<NativeBuildRetrieval>,
    ) -> NativeBuildRetrieval {
        self.quality_retrieval
            .or(self.retrieval)
            .or(previous)
            .unwrap_or_default()
    }

    fn validate_quality_retrieval(&self, two_tiers: bool) -> Result<()> {
        if self.quality_retrieval.is_some() && !two_tiers {
            return Err(bad("--quality-retrieval requires a two-tier selection"));
        }
        Ok(())
    }

    fn rebuild_source_cut(&self, previous: &CommitRange) -> Result<CommitRange> {
        if self.retained_source {
            Ok(previous.clone())
        } else {
            self.source_cut()
        }
    }

    fn source_cut(&self) -> Result<CommitRange> {
        let low = self
            .source_low
            .ok_or_else(|| bad("authority builds require --source-low"))?;
        let high = self
            .source_high
            .ok_or_else(|| bad("authority builds require --source-high"))?;
        if high
            .checked_sub(low)
            .and_then(|span| span.checked_add(1))
            .is_none()
        {
            return Err(bad(
                "source checkpoint must be a nonempty representable inclusive range",
            ));
        }
        Ok(CommitRange { low, high })
    }
}

fn source_sequence(text: &str) -> Result<u64> {
    text.parse()
        .map_err(|_| bad("source sequence must be an unsigned 64-bit integer"))
}

fn retrieval_name(configuration: NativeBuildRetrieval) -> &'static str {
    match configuration {
        NativeBuildRetrieval::Hnsw { .. } => "hnsw",
        NativeBuildRetrieval::Exact => "exact",
    }
}

fn annotate_retrieval(
    response: &mut serde_json::Value,
    primary_tier: EmbedderTierTag,
    primary: NativeBuildRetrieval,
    quality: Option<NativeBuildRetrieval>,
    query_mode: Option<QueryMode>,
) {
    let primary = retrieval_name(primary);
    let quality = quality.map(retrieval_name);
    let selected = match query_mode {
        Some(QueryMode::Lexical) => "lexical",
        Some(QueryMode::Fast) => primary,
        Some(QueryMode::Quality) => quality.unwrap_or(primary),
        Some(QueryMode::Full | QueryMode::Partial) | None => {
            if quality.is_some_and(|quality| quality != primary) {
                "mixed"
            } else {
                primary
            }
        }
    };
    response["retrieval"] = serde_json::json!(selected);
    let mut tiers = serde_json::Map::new();
    tiers.insert(
        match primary_tier {
            EmbedderTierTag::Fast => "fast",
            EmbedderTierTag::Quality => "quality",
        }
        .to_owned(),
        serde_json::json!(primary),
    );
    if let Some(quality) = quality {
        tiers.insert("quality".to_owned(), serde_json::json!(quality));
    }
    response["retrieval_by_tier"] = serde_json::Value::Object(tiers);
}

fn annotate_snapshot_retrieval(
    response: &mut serde_json::Value,
    snapshot: &NativeGenerationSnapshot,
    query_mode: Option<QueryMode>,
) {
    annotate_retrieval(
        response,
        snapshot.tier(),
        snapshot.retrieval_configuration(),
        snapshot.quality_retrieval_configuration(),
        query_mode,
    );
    if let NativeGenerationTopology::PartialQuality {
        quality_documents,
        total_documents,
        coverage_ppm,
    } = snapshot.topology()
    {
        response["quality_coverage"] = serde_json::json!({
            "kind": "partial_quality", "quality_documents": quality_documents,
            "total_documents": total_documents, "parts_per_million": coverage_ppm,
        });
    }
}

// Query modes are a CLI policy; receipt validation and retained admission are
// shared with facade consumers such as fsfs.
trait ReceiptQueryMode {
    fn warm_model_mode(&self, lexical_only: bool) -> QueryMode;
    fn query_mode(&self, requested: Option<QueryMode>) -> Result<QueryMode>;
}

impl ReceiptQueryMode for Receipt {
    // A warm partial selection retains both producers for explicit refinement
    // while continuing to serve fast queries by default.
    fn warm_model_mode(&self, lexical_only: bool) -> QueryMode {
        if lexical_only {
            return QueryMode::Lexical;
        }
        match self.topology() {
            NativeGenerationTopology::FastOnly => QueryMode::Fast,
            NativeGenerationTopology::QualityOnly => QueryMode::Quality,
            NativeGenerationTopology::FullProgressive => QueryMode::Full,
            NativeGenerationTopology::PartialQuality { .. } => QueryMode::Partial,
        }
    }

    fn query_mode(&self, requested: Option<QueryMode>) -> Result<QueryMode> {
        let default = match self.topology() {
            NativeGenerationTopology::FastOnly => QueryMode::Fast,
            NativeGenerationTopology::QualityOnly => QueryMode::Quality,
            NativeGenerationTopology::FullProgressive => QueryMode::Full,
            NativeGenerationTopology::PartialQuality { .. } => QueryMode::Fast,
        };
        let mode = requested.unwrap_or(default);
        if self.quality_documents.is_some() {
            return match mode {
                QueryMode::Fast | QueryMode::Lexical | QueryMode::Partial => Ok(mode),
                QueryMode::Full | QueryMode::Quality => {
                    Err(serve_refused("complete_quality_coverage_required"))
                }
            };
        }
        if mode == QueryMode::Partial {
            return Err(serve_refused("partial_quality_topology_required"));
        }
        if mode == QueryMode::Lexical || mode == default || self.quality_identity.is_some() {
            Ok(mode)
        } else {
            Err(serve_refused("query_tier_unavailable"))
        }
    }
}

/// Preserve the executable's stable history-refusal protocol while delegating
/// the entire trusted selection and snapshot admission to the shared facade.
fn open_read_selection(
    cx: &Cx,
    receipt: &Receipt,
    current_receipt: Option<&Path>,
    max_image_bytes: usize,
) -> Result<(QualifiedGenerationRoot, Arc<NativeGenerationSnapshot>)> {
    receipt
        .open_read_selection(cx, current_receipt, max_image_bytes)
        .map_err(|error| {
            if let SearchError::InvalidConfig { field, value, .. } = &error {
                if field == "native_ann.receipt.selection" {
                    let code = match value.as_str() {
                        "historical_root_mismatch" => Some("historical_root_mismatch"),
                        "historical_target_is_current" => Some("historical_target_is_current"),
                        "historical_image_budget_exceeded" => {
                            Some("historical_image_budget_exceeded")
                        }
                        "historical_target_unavailable" => Some("historical_target_unavailable"),
                        _ => None,
                    };
                    if let Some(code) = code {
                        return serve_refused(code);
                    }
                }
            }
            Box::new(error) as Box<dyn Error + Send + Sync>
        })
}

fn history_image_budget(current: &NativeGenerationSnapshot, max_image_bytes: usize) -> Result<u64> {
    let retained = current.retained_snapshot();
    retained
        .retained_image_bytes()
        .and_then(|used| u64::try_from(max_image_bytes).ok()?.checked_sub(used))
        .filter(|remaining| *remaining > 0)
        .ok_or_else(|| serve_refused("historical_image_budget_exceeded"))
}

fn annotate_selection(response: &mut serde_json::Value, snapshot: &NativeGenerationSnapshot) {
    let retained = snapshot.retained_snapshot();
    if let Some(current) = retained.selected_history_of() {
        response["selected_history_of"] = serde_json::json!(current.canonical_bytes().as_slice());
        if retained.selected_predecessor_of().is_some() {
            response["selection_kind"] = serde_json::json!("retained_predecessor");
            response["selected_predecessor_of"] =
                serde_json::json!(current.canonical_bytes().as_slice());
        } else {
            response["selection_kind"] = serde_json::json!("retained_ancestor");
        }
    }
}

fn checkpoint(cx: &Cx) -> Result<()> {
    if cx.checkpoint().is_err() || cx.is_cancel_requested() {
        return Err(Box::new(SearchError::Cancelled {
            phase: "native_cli.authority".to_owned(),
            reason: "cancellation requested".to_owned(),
        }));
    }
    Ok(())
}

fn admit_root(path: &Path) -> Result<QualifiedGenerationRoot> {
    QualifiedGenerationRoot::admit(
        path,
        GenerationRootAnchorLayout::new(AUTHORITY_PUBLISHER_LOCK_BYTES_V1)?,
    )
    .map_err(Into::into)
}

fn create_file(path: &Path, mode: u32) -> Result<File> {
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options.mode(mode);
    }
    #[cfg(not(unix))]
    let _ = mode;
    options.open(path).map_err(Into::into)
}

fn create_root(path: &Path) -> Result<QualifiedGenerationRoot> {
    let mut builder = fs::DirBuilder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt as _;
        builder.mode(0o700);
    }
    builder.create(path)?;
    for (name, len) in [
        ("LOCK", AUTHORITY_PUBLISHER_LOCK_BYTES_V1),
        ("AUTHORITY", GENERATION_ROOT_AUTHORITY_FILE_BYTES),
    ] {
        let mut file = create_file(&path.join(name), 0o600)?;
        file.write_all(&vec![0; usize::try_from(len)?])?;
        file.sync_all()?;
    }
    File::open(path)?.sync_all()?;
    File::open(path.parent().ok_or_else(|| bad("root parent is missing"))?)?.sync_all()?;
    admit_root(path)
}

#[cfg(all(test, target_os = "linux"))]
fn write_immutable(cx: &Cx, path: &Path, bytes: &[u8]) -> Result<()> {
    checkpoint(cx)?;
    let mut file = create_file(path, 0o400)?;
    for chunk in bytes.chunks(1024 * 1024) {
        checkpoint(cx)?;
        file.write_all(chunk)?;
    }
    file.sync_all()?;
    Ok(())
}

fn separate_destinations(paths: &[&Path]) -> Result<()> {
    for (index, path) in paths.iter().enumerate() {
        for other in &paths[index + 1..] {
            if path.starts_with(other) || other.starts_with(path) {
                return Err(bad("root, work directory and receipt must not overlap"));
            }
        }
    }
    Ok(())
}

fn save_receipt(receipt: &Receipt, path: &Path) -> Result<()> {
    receipt.validate()?;
    let bytes = encode(receipt, MAX_RECEIPT_BYTES)?;
    super::write_new_receipt(path, |file| file.write_all(&bytes))?;
    Ok(())
}

#[derive(Debug)]
struct PublicationFailure(serde_json::Value);

impl fmt::Display for PublicationFailure {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("fixed-authority publication did not complete serving activation")
    }
}

impl Error for PublicationFailure {}

pub fn publication_failure(error: &(dyn Error + 'static)) -> Option<serde_json::Value> {
    error
        .downcast_ref::<PublicationFailure>()
        .map(|error| error.0.clone())
}

fn attempt_report(permit: &AttemptPermitV1) -> serde_json::Value {
    serde_json::json!({
        "root_id": permit.root_id, "writer_id": permit.writer_id,
        "attempt_id": permit.attempt_id, "target_slot": permit.target_slot,
        "candidate": permit.candidate.canonical_bytes().as_slice(),
        "expected_first": permit.expected.first.map(|slot| slot.authority.canonical_bytes().to_vec()),
        "expected_second": permit.expected.second.map(|slot| slot.authority.canonical_bytes().to_vec()),
        "stage": format!("{:?}", permit.stage), "idempotency_key": permit.idempotency_key,
    })
}

fn publication_error(
    receipt: &Receipt,
    publication: &str,
    serving: &str,
    reason: &str,
    attempt: Option<&AttemptPermitV1>,
) -> Box<dyn Error + Send + Sync> {
    let mut payload = serde_json::json!({
        "schema": SCHEMA, "ok": false, "event": "publication",
        "publication": publication, "serving": serving, "reason": reason,
        "root": receipt.root, "root_id": receipt.root_id, "authority": receipt.authority,
    });
    if let Some(permit) = attempt {
        payload["attempt"] = attempt_report(permit);
    }
    Box::new(PublicationFailure(payload))
}

struct PublishedGeneration {
    receipt: Receipt,
    snapshot: Arc<NativeGenerationSnapshot>,
    scope: Option<NativeScopedGenerationSnapshot>,
}

#[derive(Clone, Copy)]
struct PublicationOptions<'a> {
    max_image_bytes: usize,
    scope: Option<(&'a Filter, usize)>,
    reconcile_unknown: bool,
}

struct PreparedPublication {
    candidate: GenerationCandidateV1,
    root_id: [u8; 16],
    expected: ExpectedAuthorityPairV1,
    writer: WriterIdentityV1,
}

impl PublicationOptions<'_> {
    fn unscoped(max_image_bytes: usize) -> Self {
        Self {
            max_image_bytes,
            scope: None,
            reconcile_unknown: false,
        }
    }
}

fn stage_and_publish(
    cx: &Cx,
    root: &QualifiedGenerationRoot,
    root_path: &Path,
    receipt_path: &Path,
    built: &NativeBuiltExactGeneration,
    predecessor: Option<&NativeGenerationSnapshot>,
    options: PublicationOptions<'_>,
) -> Result<PublishedGeneration> {
    let prepared = prepare_publication(built, predecessor, options.max_image_bytes)?;
    stage_prepared_and_publish(cx, root, root_path, receipt_path, built, prepared, options)
}

fn prepare_publication(
    built: &NativeBuiltExactGeneration,
    predecessor: Option<&NativeGenerationSnapshot>,
    max_image_bytes: usize,
) -> Result<PreparedPublication> {
    prepare_publication_with_intent(
        built,
        predecessor,
        max_image_bytes,
        PublicationIntent::PreserveTopology,
    )
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PublicationIntent {
    PreserveTopology,
    CompleteQuality,
    CompleteFast,
    BackfillQuality,
    RebuildPartialQuality,
    ReplacePartialQualitySource,
    UpdatePartialQualityCoverage,
}

fn prepare_publication_with_intent(
    built: &NativeBuiltExactGeneration,
    predecessor: Option<&NativeGenerationSnapshot>,
    max_image_bytes: usize,
    intent: PublicationIntent,
) -> Result<PreparedPublication> {
    if intent != PublicationIntent::PreserveTopology && predecessor.is_none() {
        return Err(bad(
            "explicit tier maintenance requires its selected predecessor",
        ));
    }
    let (root_id, expected, previous) = match predecessor {
        Some(snapshot) => {
            if snapshot.retained_snapshot().selected_history_of().is_some() {
                return Err(serve_refused("update_base_is_selected_predecessor"));
            }
            validate_successor_source(
                &snapshot.metadata().commit_range,
                &built.metadata().commit_range,
            )?;
            let topology_matches = match intent {
                PublicationIntent::PreserveTopology => match snapshot.topology() {
                    NativeGenerationTopology::FullProgressive => {
                        built.quality_binding().is_some()
                            && built.coverage() == VectorCohortCoverage::Complete
                    }
                    NativeGenerationTopology::FastOnly | NativeGenerationTopology::QualityOnly => {
                        built.quality_binding().is_none()
                    }
                    NativeGenerationTopology::PartialQuality { .. } => {
                        built.coverage() == VectorCohortCoverage::PartialQuality
                            && snapshot.metadata().embedders.get("fast")
                                == Some(built.binding().frozen_identity())
                            && built.quality_binding().is_some_and(|binding| {
                                snapshot.metadata().embedders.get("quality")
                                    == Some(binding.frozen_identity())
                            })
                    }
                },
                PublicationIntent::CompleteQuality | PublicationIntent::BackfillQuality => {
                    let expected_coverage = if intent == PublicationIntent::BackfillQuality {
                        VectorCohortCoverage::PartialQuality
                    } else {
                        VectorCohortCoverage::Complete
                    };
                    let quality_identity_matches = match snapshot.topology() {
                        NativeGenerationTopology::FastOnly => true,
                        NativeGenerationTopology::PartialQuality { .. } => {
                            built.quality_binding().is_some_and(|binding| {
                                snapshot.metadata().embedders.get("quality")
                                    == Some(binding.frozen_identity())
                            })
                        }
                        NativeGenerationTopology::QualityOnly
                        | NativeGenerationTopology::FullProgressive => false,
                    };
                    quality_identity_matches
                        && built.quality_binding().is_some()
                        && built.coverage() == expected_coverage
                        && built.binding().frozen_identity()
                            == snapshot.metadata().embedders.get("fast").ok_or_else(|| {
                                bad("quality completion requires the retained fast identity")
                            })?
                        && built.metadata().commit_range == snapshot.metadata().commit_range
                        && built.metadata().total_documents == snapshot.metadata().total_documents
                }
                PublicationIntent::CompleteFast => {
                    snapshot.topology() == NativeGenerationTopology::QualityOnly
                        && built.coverage() == VectorCohortCoverage::Complete
                        && built.quality_binding().is_some_and(|binding| {
                            snapshot
                                .metadata()
                                .embedders
                                .get("quality")
                                .is_some_and(|previous| {
                                    previous == binding.frozen_identity()
                                        && previous.identity.input
                                            == built.binding().frozen_identity().identity.input
                                        && previous.identity.space.kind
                                            == built.binding().frozen_identity().identity.space.kind
                                })
                        })
                        && built.quality_retrieval_configuration()
                            == Some(snapshot.retrieval_configuration())
                        && built.metadata().commit_range == snapshot.metadata().commit_range
                        && built.metadata().total_documents == snapshot.metadata().total_documents
                }
                PublicationIntent::RebuildPartialQuality
                | PublicationIntent::ReplacePartialQualitySource => {
                    matches!(
                        snapshot.topology(),
                        NativeGenerationTopology::PartialQuality { .. }
                    ) && built.coverage() == VectorCohortCoverage::PartialQuality
                        && snapshot
                            .metadata()
                            .embedders
                            .get("fast")
                            .is_some_and(|previous| {
                                previous.identity.input
                                    == built.binding().frozen_identity().identity.input
                            })
                        && built.quality_binding().is_some_and(|binding| {
                            snapshot
                                .metadata()
                                .embedders
                                .get("quality")
                                .is_some_and(|previous| {
                                    previous.identity.input
                                        == binding.frozen_identity().identity.input
                                })
                        })
                        && (intent == PublicationIntent::ReplacePartialQualitySource
                            || (built.metadata().commit_range == snapshot.metadata().commit_range
                                && built.metadata().total_documents
                                    == snapshot.metadata().total_documents))
                }
                PublicationIntent::UpdatePartialQualityCoverage => {
                    matches!(
                        snapshot.topology(),
                        NativeGenerationTopology::PartialQuality { .. }
                    ) && snapshot.metadata().embedders.get("fast")
                        == Some(built.binding().frozen_identity())
                        && built.quality_binding().is_none_or(|binding| {
                            snapshot.metadata().embedders.get("quality")
                                == Some(binding.frozen_identity())
                        })
                }
            };
            let primary_tier = if intent == PublicationIntent::CompleteFast {
                EmbedderTierTag::Fast
            } else {
                snapshot.tier()
            };
            if built.binding().generation().sequence
                <= snapshot
                    .retained_snapshot()
                    .manifest()
                    .generation()
                    .sequence
                || built.metadata().vector_artifacts[0].embedder_tier != primary_tier
                || !topology_matches
            {
                return Err(bad(
                    "a rebuild must advance the artifact generation and preserve its tier",
                ));
            }
            (
                snapshot.retained_snapshot().root_id(),
                snapshot.retained_snapshot().authority_pair(),
                Some(snapshot.authority()),
            )
        }
        None => (
            new_generation(1)?.nonce,
            ExpectedAuthorityPairV1::default(),
            None,
        ),
    };
    let writer = WriterIdentityV1::for_current_process()?;
    let object_id = new_generation(1)?.nonce;
    let mut hasher = Sha256::new();
    hasher.update(b"frankensearch.native.authority-build.v1");
    hasher.update(writer.writer_id);
    hasher.update(writer.nonce);
    hasher.update(object_id);
    let candidate = built.candidate(
        object_id,
        previous,
        GenerationAuthorityActionV1::Activate,
        hasher.finalize().into(),
    )?;
    if matches!(
        intent,
        PublicationIntent::CompleteQuality
            | PublicationIntent::CompleteFast
            | PublicationIntent::BackfillQuality
            | PublicationIntent::RebuildPartialQuality
    ) {
        let previous = predecessor
            .ok_or_else(|| bad("tier maintenance requires its selected predecessor"))?
            .retained_snapshot()
            .manifest();
        if candidate.manifest().document_set_sha256() != previous.document_set_sha256()
            || candidate.manifest().components().lexical != previous.components().lexical
        {
            return Err(bad(
                "tier maintenance must preserve the exact source cohort and lexical image",
            ));
        }
    }
    if candidate.owned_image_bytes() > u64::try_from(max_image_bytes)? {
        return Err(bad("complete generation exceeds the encoded-image budget"));
    }
    Ok(PreparedPublication {
        candidate,
        root_id,
        expected,
        writer,
    })
}

fn prepare_partial_quality_rebuild(
    cx: &Cx,
    built: &NativeBuiltExactGeneration,
    predecessor: &NativeGenerationSnapshot,
    max_image_bytes: usize,
) -> Result<PreparedPublication> {
    checkpoint(cx)?;
    let prepared = prepare_publication_with_intent(
        built,
        Some(predecessor),
        max_image_bytes,
        PublicationIntent::RebuildPartialQuality,
    )?;
    // Metadata counts do not identify a covered subset. Authenticate the actual
    // candidate vector owners before staging, then require the retained IDs.
    let preview = built.preview_candidate(cx, &prepared.candidate)?;
    if preview.partial_quality_document_ids(cx)? != predecessor.partial_quality_document_ids(cx)? {
        return Err(serve_refused("partial_quality_rebuild_coverage_mismatch"));
    }
    checkpoint(cx)?;
    Ok(prepared)
}

/// Admission facts derived from a complete replacement inventory, before model
/// loading. Counts alone cannot prove that a quality subset was preserved.
struct PartialSourceRebuild {
    documents: CanonicalDocsetV1,
    quality_document_ids: Vec<String>,
}

impl PartialSourceRebuild {
    fn prepare(
        cx: &Cx,
        predecessor: &NativeGenerationSnapshot,
        documents: &[IndexableDocument],
    ) -> Result<Self> {
        let mut ids = BTreeSet::new();
        for document in documents {
            checkpoint(cx)?;
            if !ids.insert(document.id.as_str()) {
                return Err(serve_refused("partial_quality_rebuild_duplicate_source"));
            }
        }
        let quality_document_ids: Vec<_> = predecessor
            .partial_quality_document_ids(cx)?
            .into_iter()
            .filter(|id| ids.contains(id.as_str()))
            .collect();
        if quality_document_ids.is_empty() || quality_document_ids.len() >= ids.len() {
            return Err(serve_refused(
                "partial_quality_rebuild_requires_partial_coverage",
            ));
        }
        // Canonical generation digests preserve physical row order. FSVI orders
        // rows by (document hash, document ID), not lexicographic source ID.
        let mut ordered_ids = Vec::with_capacity(ids.len());
        for id in ids {
            checkpoint(cx)?;
            ordered_ids.push((frankensearch_core::fnv1a_hash(id.as_bytes()), id));
        }
        ordered_ids.sort_unstable();
        let documents = CanonicalDocsetV1::from_ordered_live_documents(
            ordered_ids.into_iter().map(|(_, id)| id),
        )?;
        checkpoint(cx)?;
        Ok(Self {
            documents,
            quality_document_ids,
        })
    }
}

fn prepare_partial_quality_source_rebuild(
    cx: &Cx,
    built: &NativeBuiltExactGeneration,
    predecessor: &NativeGenerationSnapshot,
    expected: &PartialSourceRebuild,
    max_image_bytes: usize,
) -> Result<PreparedPublication> {
    checkpoint(cx)?;
    let prepared = prepare_publication_with_intent(
        built,
        Some(predecessor),
        max_image_bytes,
        PublicationIntent::ReplacePartialQualitySource,
    )?;
    if prepared.candidate.manifest().document_set_sha256() != expected.documents.digest()
        || built.metadata().total_documents != u64::try_from(expected.documents.len())?
    {
        return Err(serve_refused("partial_quality_rebuild_source_mismatch"));
    }
    let preview = built.preview_candidate(cx, &prepared.candidate)?;
    if preview.partial_quality_document_ids(cx)? != expected.quality_document_ids {
        return Err(serve_refused("partial_quality_rebuild_coverage_mismatch"));
    }
    checkpoint(cx)?;
    Ok(prepared)
}

fn prepare_partial_quality_completion(
    cx: &Cx,
    built: &NativeBuiltExactGeneration,
    predecessor: &NativeGenerationSnapshot,
    max_image_bytes: usize,
) -> Result<PreparedPublication> {
    checkpoint(cx)?;
    let prepared = prepare_publication_with_intent(
        built,
        Some(predecessor),
        max_image_bytes,
        PublicationIntent::BackfillQuality,
    )?;
    let previous_ids = match predecessor.topology() {
        NativeGenerationTopology::FastOnly => Vec::new(),
        NativeGenerationTopology::PartialQuality { .. } => {
            predecessor.partial_quality_document_ids(cx)?
        }
        NativeGenerationTopology::QualityOnly | NativeGenerationTopology::FullProgressive => {
            return Err(serve_refused(
                "quality_backfill_requires_incomplete_quality",
            ));
        }
    };
    // Authenticate actual membership before staging. Larger counts alone do
    // not prove that every previously covered document remains represented.
    let preview = built.preview_candidate(cx, &prepared.candidate)?;
    let next_ids = preview.partial_quality_document_ids(cx)?;
    if next_ids.len() <= previous_ids.len()
        || previous_ids
            .iter()
            .any(|id| next_ids.binary_search(id).is_err())
    {
        return Err(serve_refused("quality_backfill_coverage_not_expanded"));
    }
    if preview.retrieval_configuration() != predecessor.retrieval_configuration() {
        return Err(serve_refused("quality_backfill_fast_retrieval_mismatch"));
    }
    checkpoint(cx)?;
    Ok(prepared)
}

fn prepare_update_coverage_transition(
    cx: &Cx,
    built: &NativeBuiltExactGeneration,
    predecessor: &NativeGenerationSnapshot,
    expected_quality_ids: &[String],
    max_source_bytes: usize,
    max_image_bytes: usize,
) -> Result<PreparedPublication> {
    checkpoint(cx)?;
    let prepared = prepare_publication_with_intent(
        built,
        Some(predecessor),
        max_image_bytes,
        PublicationIntent::UpdatePartialQualityCoverage,
    )?;
    // Compare the admitted candidate's actual membership with the surviving
    // predecessor IDs captured during source preflight. Counts alone cannot
    // authorize a different subset or promote previously uncovered documents.
    let preview = built.preview_candidate(cx, &prepared.candidate)?;
    let membership_matches = match preview.topology() {
        NativeGenerationTopology::FastOnly => expected_quality_ids.is_empty(),
        NativeGenerationTopology::FullProgressive => {
            let mut ids: Vec<_> = preview
                .source_documents(cx, max_source_bytes)?
                .into_iter()
                .map(|document| document.id)
                .collect();
            ids.sort_unstable();
            !ids.is_empty() && ids == expected_quality_ids
        }
        NativeGenerationTopology::PartialQuality { .. } => {
            preview.partial_quality_document_ids(cx)? == expected_quality_ids
        }
        NativeGenerationTopology::QualityOnly => false,
    };
    if !membership_matches {
        return Err(serve_refused("partial_quality_update_coverage_mismatch"));
    }
    if preview.retrieval_configuration() != predecessor.retrieval_configuration()
        || (!expected_quality_ids.is_empty()
            && preview.quality_retrieval_configuration()
                != predecessor.quality_retrieval_configuration())
    {
        return Err(serve_refused("partial_quality_update_retrieval_mismatch"));
    }
    checkpoint(cx)?;
    Ok(prepared)
}

fn stage_prepared_and_publish(
    cx: &Cx,
    root: &QualifiedGenerationRoot,
    root_path: &Path,
    receipt_path: &Path,
    built: &NativeBuiltExactGeneration,
    prepared: PreparedPublication,
    options: PublicationOptions<'_>,
) -> Result<PublishedGeneration> {
    let max_image_bytes = options.max_image_bytes;
    let PreparedPublication {
        candidate,
        root_id,
        expected,
        writer,
    } = prepared;
    // Scope preparation uses the actual completed images, including stored
    // metadata encoding. Any budget or predicate refusal precedes publication.
    let prepared_scope = if let Some((filter, budget)) = options.scope {
        Some(built.prepare_scope_with_id_selection(
            cx,
            &candidate,
            filter.ids(),
            filter.id_prefix(),
            budget,
            |document| Ok(filter.matches(document)),
        )?)
    } else {
        built.validate_candidate(cx, &candidate)?;
        None
    };
    let mut publisher = GenerationPublisherV1::new(root, root_id, writer.writer_id, PROFILE)?;
    let attempt = publisher.prepare_attempt(
        &candidate,
        expected,
        new_generation(1)?.nonce,
        new_generation(1)?.nonce,
    )?;
    let receipt = Receipt {
        schema: if built.coverage() == VectorCohortCoverage::PartialQuality {
            PARTIAL_QUALITY_RECEIPT_SCHEMA
        } else if built.quality_binding().is_some() {
            PROGRESSIVE_RECEIPT_SCHEMA
        } else {
            RECEIPT_SCHEMA
        }
        .to_owned(),
        root: root_path.to_path_buf(),
        root_id,
        profile: PROFILE.as_str().to_owned(),
        authority: candidate.authority().canonical_bytes().to_vec(),
        generation: built.binding().generation(),
        identity: built.binding().frozen_identity().clone(),
        tier: built.metadata().vector_artifacts[0].embedder_tier,
        quality_identity: built
            .quality_binding()
            .map(|binding| binding.frozen_identity().clone()),
        quality_documents: if built.coverage() == VectorCohortCoverage::PartialQuality {
            Some(
                built
                    .metadata()
                    .vector_artifacts
                    .iter()
                    .find(|artifact| artifact.embedder_tier == EmbedderTierTag::Quality)
                    .ok_or_else(|| bad("partial generation is missing its quality artifact"))?
                    .vector_count,
            )
        } else {
            None
        },
        documents: built.metadata().total_documents,
        image_bytes: candidate.owned_image_bytes(),
        attempt: Some(SavedAttempt::from_permit(&attempt, false)),
    };
    // Freeze the recovery/selection inputs before any authority mutation.
    // Encoding is also preflighted before writing any candidate object.
    receipt.validate()?;
    encode(&receipt, MAX_RECEIPT_BYTES)?;
    for (role, component) in candidate.manifest().components().iter() {
        checkpoint(cx)?;
        let bytes = built
            .component_bytes(role)
            .ok_or_else(|| bad("the generation builder omitted a declared component"))?;
        root.stage_immutable_file(&component_object_path_v1(role, component.sha256)?, &bytes)?;
    }
    checkpoint(cx)?;
    root.stage_immutable_file(
        &activation_manifest_path_v1(candidate.authority().object_id)?,
        candidate.manifest_bytes(),
    )?;
    root.revalidate()?;
    save_receipt(&receipt, receipt_path)?;
    let snapshot = publish_and_admit_with_reconciliation(
        cx,
        &mut publisher,
        &candidate,
        &attempt,
        &receipt,
        max_image_bytes,
        options.reconcile_unknown,
    )
    .map_err(|mut error| {
        // Only this boundary follows a successfully synced recovery receipt.
        // Earlier staging failures must not advertise a usable saved attempt.
        if let Some(failure) = error.downcast_mut::<PublicationFailure>() {
            failure.0["receipt"] = serde_json::json!(receipt_path);
        }
        error
    })?;
    let snapshot = Arc::new(snapshot);
    // Binding only checks the sealed candidate identity; source, membership,
    // budgets and predicates are already complete. It performs no checkpoint.
    let scope = prepared_scope
        .map(|prepared| prepared.bind(Arc::clone(&snapshot)))
        .transpose()
        .map_err(|_| {
            let mut error = publication_error(
                &receipt,
                "committed",
                "not_activated",
                "prepared_scope_binding_refused",
                None,
            );
            if let Some(failure) = error.downcast_mut::<PublicationFailure>() {
                failure.0["receipt"] = serde_json::json!(receipt_path);
            }
            error
        })?;
    Ok(PublishedGeneration {
        receipt,
        snapshot,
        scope,
    })
}

fn publish_and_admit(
    cx: &Cx,
    publisher: &mut GenerationPublisherV1<'_>,
    candidate: &GenerationCandidateV1,
    attempt: &AttemptPermitV1,
    receipt: &Receipt,
    max_image_bytes: usize,
) -> Result<NativeGenerationSnapshot> {
    publish_and_admit_with_reconciliation(
        cx,
        publisher,
        candidate,
        attempt,
        receipt,
        max_image_bytes,
        false,
    )
}

fn publish_and_admit_with_reconciliation(
    cx: &Cx,
    publisher: &mut GenerationPublisherV1<'_>,
    candidate: &GenerationCandidateV1,
    attempt: &AttemptPermitV1,
    receipt: &Receipt,
    max_image_bytes: usize,
    reconcile_unknown: bool,
) -> Result<NativeGenerationSnapshot> {
    let result = publisher
        .publish_prepared(
            cx,
            candidate,
            attempt,
            None,
            u64::try_from(max_image_bytes)?,
        )
        .map_err(|error| {
            let reason = if reconcile_unknown {
                "publication_preflight_refused".to_owned()
            } else {
                error.to_string()
            };
            publication_error(receipt, "not_committed", "not_activated", &reason, None)
        })?;
    let activation = match result.publication {
        PublicationOutcomeV1::NotCommitted(reason) => {
            let reason = if reconcile_unknown {
                "publication_not_committed".to_owned()
            } else {
                format!("{reason:?}")
            };
            return Err(publication_error(
                receipt,
                "not_committed",
                "not_activated",
                &reason,
                None,
            ));
        }
        PublicationOutcomeV1::CommitOutcomeUnknown(permit) if reconcile_unknown => {
            // Exactly one reconciliation of this pending attempt. Never publish
            // again, follow a successor, or replay against an unresolved head.
            let reconciled = publisher
                .reconcile_pending_with_budget(cx, None, u64::try_from(max_image_bytes)?)
                .map_err(|_| {
                    publication_error(
                        receipt,
                        "unknown",
                        "not_activated",
                        "reconciliation_required",
                        Some(&permit),
                    )
                })?
                .ok_or_else(|| {
                    publication_error(
                        receipt,
                        "unknown",
                        "not_activated",
                        "reconciliation_required",
                        Some(&permit),
                    )
                })?;
            if matches!(
                reconciled.reconciliation,
                ReconcileOutcomeV1::Committed { .. }
            ) {
                reconciled.activation
            } else {
                let mut report =
                    reconciliation_report(receipt, &permit, &reconciled.reconciliation);
                report["ok"] = serde_json::json!(false);
                // The typed reconciliation code is sufficient. An infrastructure
                // error's Display body is not part of the recovery protocol.
                if let Some(fields) = report.as_object_mut() {
                    fields.remove("reason");
                }
                return Err(Box::new(PublicationFailure(report)));
            }
        }
        PublicationOutcomeV1::CommitOutcomeUnknown(permit) => {
            return Err(publication_error(
                receipt,
                "unknown",
                "not_activated",
                "reconciliation_required",
                Some(&permit),
            ));
        }
        PublicationOutcomeV1::Committed { .. } => result.activation,
    };
    let Some(GenerationActivationV1::Installed(opened)) = activation else {
        return Err(publication_error(
            receipt,
            "committed",
            "not_activated",
            "snapshot_activation_deferred_or_refused",
            None,
        ));
    };
    receipt
        .admit_opened(cx, opened, max_image_bytes)
        .map_err(|_| {
            publication_error(
                receipt,
                "committed",
                "not_activated",
                "engine_admission_refused",
                None,
            )
        })
}

async fn index(
    cx: &Cx,
    options: &Options,
    output: &mut impl Write,
    pool: Option<BlockingPoolHandle>,
) -> Result<()> {
    Box::pin(index_with_loader(cx, options, output, |mode| {
        load_authority_models(cx, options, mode, pool)
    }))
    .await
}

async fn index_with_loader<F>(
    cx: &Cx,
    options: &Options,
    output: &mut impl Write,
    load_models: F,
) -> Result<()>
where
    F: FnOnce(QueryMode) -> Result<Models>,
{
    checkpoint(cx)?;
    let root_path = new_path(options.root.as_deref().ok_or_else(|| bad("missing root"))?)?;
    let work_path = new_path(
        options
            .work
            .as_deref()
            .ok_or_else(|| bad("missing work directory"))?,
    )?;
    let receipt_path = new_path(&options.receipt)?;
    separate_destinations(&[&root_path, &work_path, &receipt_path])?;
    // Qualification is before input/model work, including unsupported filesystems.
    let root = create_root(&root_path)?;
    let documents = match &options.input {
        Some(path) => read_documents(&mut BufReader::new(File::open(path)?))?,
        None => read_documents(&mut io::stdin().lock())?,
    };
    if options.partial_quality {
        // Model startup may verify a producer by running inference. Reject
        // invalid source membership before entering either model constructor.
        let ids = options
            .quality_ids
            .as_deref()
            .ok_or_else(|| bad("partial generation requires quality IDs"))?;
        let selected: BTreeSet<_> = ids.iter().map(String::as_str).collect();
        let source: BTreeSet<_> = documents
            .iter()
            .map(|document| document.id.as_str())
            .collect();
        if selected.is_empty()
            || selected.len() != ids.len()
            || selected.len() >= source.len()
            || !selected.is_subset(&source)
        {
            return Err(bad(
                "quality IDs must be unique and select a nonempty proper subset of the complete source",
            ));
        }
    }
    let tier = options.tier.ok_or_else(|| bad("missing tier"))?;
    let mode = if options.progressive || options.partial_quality {
        QueryMode::Full
    } else if tier == EmbedderTierTag::Quality {
        QueryMode::Quality
    } else {
        QueryMode::Fast
    };
    let loaded = load_models(mode)?;
    let mut builder = NativeIndexBuilder::new(&work_path, new_generation(1)?, loaded.fast)?
        .with_batch_size(options.batch_size)?
        .with_max_batch_input_bytes(MAX_RECORD_BYTES)?
        .with_fast_storage(NativeBuildPrecision::F32, options.build_retrieval(None))
        .add_documents(documents);
    if let Some(quality) = loaded.quality {
        builder = builder
            .with_quality_embedder(quality)?
            .with_quality_storage(
                NativeBuildPrecision::F32,
                options.build_quality_retrieval(None),
            )?;
    }
    let built = if options.partial_quality {
        builder
            .build_partial_quality_generation(
                cx,
                options.source_cut()?,
                options
                    .quality_ids
                    .clone()
                    .ok_or_else(|| bad("partial generation requires quality IDs"))?,
                options.max_image_bytes,
            )
            .await?
    } else if options.progressive {
        builder
            .build_progressive_generation(cx, options.source_cut()?, options.max_image_bytes)
            .await?
    } else {
        builder
            .build_exact_generation(cx, tier, options.source_cut()?, options.max_image_bytes)
            .await?
    };
    let PublishedGeneration { receipt, .. } = stage_and_publish(
        cx,
        &root,
        &root_path,
        &receipt_path,
        &built,
        None,
        PublicationOptions::unscoped(options.max_image_bytes),
    )?;
    emit_indexed(
        output,
        &receipt,
        &receipt_path,
        built.retrieval_configuration(),
        built.quality_retrieval_configuration(),
    )
}

fn emit_indexed(
    output: &mut impl Write,
    receipt: &Receipt,
    receipt_path: &Path,
    retrieval: NativeBuildRetrieval,
    quality_retrieval: Option<NativeBuildRetrieval>,
) -> Result<()> {
    let mut report = serde_json::json!({
        "schema": SCHEMA, "ok": true, "event": "indexed", "publication": "committed",
        "serving": "activated", "receipt": receipt_path, "selection": receipt,
    });
    annotate_retrieval(
        &mut report,
        receipt.tier,
        retrieval,
        quality_retrieval,
        None,
    );
    emit(output, &report).map_err(|_| {
        publication_error(
            receipt,
            "committed",
            "activated",
            "result_delivery_failed",
            None,
        )
    })
}

fn validate_successor_source(previous: &CommitRange, source: &CommitRange) -> Result<()> {
    if source.low < previous.low || source.high < previous.high {
        return Err(bad(
            "a successor cannot move either source checkpoint boundary backward; rollback requires a distinct activation",
        ));
    }
    Ok(())
}

fn retained_rebuild_documents(
    cx: &Cx,
    snapshot: &NativeGenerationSnapshot,
    max_source_bytes: usize,
) -> Result<Vec<IndexableDocument>> {
    checkpoint(cx)?;
    if snapshot.metadata().total_documents > u64::try_from(MAX_DOCUMENTS)? {
        return Err(bad("retained source exceeds the 100000-document limit"));
    }
    let documents = snapshot.source_documents(cx, max_source_bytes)?;
    validate_retained_documents(cx, &documents)?;
    Ok(documents)
}

fn validate_retained_documents(cx: &Cx, documents: &[IndexableDocument]) -> Result<()> {
    visit_retained_records(cx, documents, |_| Ok(()))
}

fn visit_retained_records(
    cx: &Cx,
    documents: &[IndexableDocument],
    mut accept: impl FnMut(&[u8]) -> Result<()>,
) -> Result<()> {
    checkpoint(cx)?;
    if documents.len() > MAX_DOCUMENTS {
        return Err(bad("retained source exceeds the 100000-document limit"));
    }
    let mut ids = BTreeSet::new();
    for document in documents {
        checkpoint(cx)?;
        if document.id.trim().is_empty()
            || document.id.contains('\0')
            || document.id.len() > usize::from(u16::MAX)
            || !ids.insert(document.id.clone())
        {
            return Err(bad(
                "retained source IDs must be unique, nonblank, NUL-free, and at most 65535 bytes",
            ));
        }
        // Apply the CLI's JSONL record bound to the complete decoded document,
        // including escaping and a newline, before model loading or inference.
        let record = encode(document, MAX_RECORD_BYTES)
            .map_err(|_| bad("retained source exceeds the 16 MiB encoded-record limit"))?;
        accept(&record)?;
    }
    checkpoint(cx)?;
    Ok(())
}

fn export(cx: &Cx, options: &Options, output: &mut impl Write) -> Result<()> {
    checkpoint(cx)?;
    let receipt = Receipt::read(&options.receipt)?;
    if receipt.documents > u64::try_from(MAX_DOCUMENTS)? {
        return Err(bad("retained source exceeds the 100000-document limit"));
    }
    let documents = if options.current_receipt.is_some() {
        // Historical selection requires a complete authenticated ancestry.
        let (_root, snapshot) = open_read_selection(
            cx,
            &receipt,
            options.current_receipt.as_deref(),
            options.max_image_bytes,
        )?;
        snapshot.source_documents(cx, options.max_source_bytes)?
    } else {
        let root = admit_root(&receipt.root)?;
        repair::export_documents(
            cx,
            &root,
            &receipt,
            options.max_image_bytes,
            options.max_source_bytes,
        )?
    };
    write_export(cx, &documents, options.max_source_bytes, output)
}

pub fn write_export(
    cx: &Cx,
    documents: &[IndexableDocument],
    max_bytes: usize,
    output: &mut impl Write,
) -> Result<()> {
    // The reader must never mistake a budget or ID failure late in the
    // inventory for a valid shorter rescan. Stage at most one CLI input stream.
    let mut jsonl = Vec::new();
    let limit = max_bytes.min(MAX_INPUT_BYTES);
    visit_retained_records(cx, documents, |record| {
        if record.len() > limit - jsonl.len() {
            return Err(bad("export exceeds the encoded source byte limit"));
        }
        jsonl.extend_from_slice(record);
        Ok(())
    })?;
    checkpoint(cx)?;
    output.write_all(&jsonl)?;
    output.flush()?;
    Ok(())
}

fn rebuild_identity(
    expected: &FrozenEmbeddingIdentityBundleV1,
    model: &dyn Embedder,
    migrate_model: bool,
    retained_source: bool,
) -> Result<FrozenEmbeddingIdentityBundleV1> {
    let mut identity = model.identity()?.clone();
    identity.validate()?;
    if usize::try_from(identity.space.dimension)? != model.dimension() {
        return Err(bad(
            "the rebuild provider dimension disagrees with its complete identity",
        ));
    }
    // Retained rebuilds preserve each tier's persisted precision, including
    // generations written through the library with F16. Fresh input rebuilds
    // use the CLI's F32 encoding. The provider's raw storage label does not
    // determine whether its mathematical/producer/input identity can be reused.
    "fsvi-v2".clone_into(&mut identity.storage.format);
    identity.storage.quantization = if retained_source {
        expected.identity.storage.quantization
    } else {
        QuantizationFormat::F32
    };
    "little-endian".clone_into(&mut identity.storage.endianness);
    let frozen = identity.freeze()?;
    if !migrate_model && &frozen != expected {
        return Err(bad(
            "the rebuild producer differs from the selected generation; an intentional full-cohort migration requires --migrate-model",
        ));
    }
    if retained_source && frozen.identity.input != expected.identity.input {
        return Err(bad(
            "retained source cannot migrate its prepared-input contract; changing that contract requires a complete generation built from freshly prepared input",
        ));
    }
    Ok(frozen)
}

fn rebuild_precision(identity: &FrozenEmbeddingIdentityBundleV1) -> Result<NativeBuildPrecision> {
    match identity.identity.storage.quantization {
        QuantizationFormat::F32 => Ok(NativeBuildPrecision::F32),
        QuantizationFormat::F16 => Ok(NativeBuildPrecision::F16),
        _ => Err(bad(
            "the rebuild requires an F32 or F16 persistence encoding",
        )),
    }
}

async fn rebuild(
    cx: &Cx,
    options: &Options,
    output: &mut impl Write,
    pool: Option<BlockingPoolHandle>,
) -> Result<()> {
    let context = execution_context(cx, pool)?;
    Box::pin(rebuild_with_loader(&context, options, output, |mode| {
        load_authority_models(&context, options, mode, context.blocking_pool_handle())
    }))
    .await
}

async fn rebuild_with_loader<F>(
    cx: &Cx,
    options: &Options,
    output: &mut impl Write,
    mut load_models: F,
) -> Result<()>
where
    F: FnMut(QueryMode) -> Result<Models>,
{
    checkpoint(cx)?;
    let selected = Receipt::read(
        options
            .from_receipt
            .as_deref()
            .ok_or_else(|| bad("missing predecessor receipt"))?,
    )?;
    let partial_quality = selected.quality_documents.is_some();
    if options.max_source_bytes_explicit
        && !partial_quality
        && !options.retained_source
        && options.query.is_none()
    {
        return Err(bad(
            "--max-source-bytes requires partial quality, --retained-source, or --query",
        ));
    }
    options.validate_quality_retrieval(selected.quality_identity.is_some())?;
    options.quality.validate_usage(
        selected.tier == EmbedderTierTag::Quality || selected.quality_identity.is_some(),
    )?;
    if options.query.is_some() {
        query_controls::validate_startup(options, reindex::query_mode(&selected, options)?)?;
    }
    let work_path = new_path(
        options
            .work
            .as_deref()
            .ok_or_else(|| bad("missing work directory"))?,
    )?;
    let receipt_path = new_path(&options.receipt)?;
    let rollback_path = options
        .rollback_receipt
        .as_deref()
        .map(new_path)
        .transpose()?;
    let mut destinations = vec![
        selected.root.as_path(),
        work_path.as_path(),
        receipt_path.as_path(),
    ];
    if let Some(path) = &rollback_path {
        destinations.push(path.as_path());
    }
    separate_destinations(&destinations)?;
    let root = admit_root(&selected.root)?;
    // Select once, before input or model work, and keep that reader alive until
    // publication finishes. A competitor can win while we build; its head is
    // never substituted into this captured expected pair.
    let snapshot = selected.open_on_root(cx, &root, options.max_image_bytes)?;
    snapshot.authority().next_sequence()?;
    let retrieval = options.build_retrieval(Some(snapshot.retrieval_configuration()));
    let quality_retrieval = snapshot
        .quality_retrieval_configuration()
        .map(|previous| options.build_quality_retrieval(Some(previous)));
    let source = options.rebuild_source_cut(&snapshot.metadata().commit_range)?;
    validate_successor_source(&snapshot.metadata().commit_range, &source)?;
    let sequence = selected
        .generation
        .sequence
        .checked_add(1)
        .ok_or_else(|| bad("the artifact generation sequence is exhausted"))?;
    if partial_quality && !options.retained_source {
        // Replacement still derives reuse from the admitted old source. Admit
        // that source budget before loading models, just as retained rebuilds do.
        drop(retained_rebuild_documents(
            cx,
            &snapshot,
            options.max_source_bytes,
        )?);
    }
    let documents = if options.retained_source {
        retained_rebuild_documents(cx, &snapshot, options.max_source_bytes)?
    } else {
        match &options.input {
            Some(path) => read_documents(&mut BufReader::new(File::open(path)?))?,
            None => read_documents(&mut io::stdin().lock())?,
        }
    };
    let replacement = if partial_quality && !options.retained_source {
        Some(PartialSourceRebuild::prepare(cx, &snapshot, &documents)?)
    } else {
        None
    };
    let loaded = load_models(if partial_quality {
        QueryMode::Full
    } else {
        selected.query_mode(None)?
    })?;
    let expected_identity = rebuild_identity(
        &selected.identity,
        loaded.fast.as_ref(),
        options.migrate_model,
        options.retained_source || partial_quality,
    )?;
    let expected_quality = match (&selected.quality_identity, &loaded.quality) {
        (Some(identity), Some(model)) => Some(rebuild_identity(
            identity,
            model.as_ref(),
            options.migrate_model,
            options.retained_source || partial_quality,
        )?),
        (None, None) => None,
        _ => {
            return Err(bad(
                "the rebuild providers do not match the selected topology",
            ));
        }
    };
    if options.query.is_some() {
        if !options.migrate_model || rollback_path.is_none() {
            return Err(serve_refused("reindex_query_authorization_required"));
        }
        if documents.is_empty() {
            return Err(serve_refused("reindex_query_nonempty_source_required"));
        }
        if expected_identity == selected.identity && expected_quality == selected.quality_identity {
            return Err(serve_refused("reindex_query_identity_change_required"));
        }
    }
    let generation = new_generation(sequence)?;
    let built = if partial_quality {
        // Both routes retain independent producer/input/storage admission and
        // predecessor membership. Fresh source replaces the complete inventory;
        // only covered IDs still present in it retain quality membership.
        let quality = loaded.quality.as_ref().ok_or_else(|| {
            bad("partial rebuild requires its independently supplied quality provider")
        })?;
        let migration = if options.migrate_model {
            snapshot.begin_partial_quality_model_migration(
                cx,
                &work_path,
                generation,
                Arc::clone(&loaded.fast),
                Arc::clone(quality),
                options.max_source_bytes,
            )?
        } else {
            snapshot.begin_partial_quality_update(
                cx,
                &work_path,
                generation,
                Arc::clone(&loaded.fast),
                Arc::clone(quality),
                options.max_source_bytes,
            )?
        };
        let migration = if replacement.is_some() {
            migration.replace_documents(cx, documents)?
        } else {
            drop(documents);
            migration
        };
        let migration = migration
            .with_batch_size(options.batch_size)?
            .with_max_batch_input_bytes(MAX_RECORD_BYTES)?
            .with_fast_storage(rebuild_precision(&expected_identity)?, retrieval)
            .with_quality_storage(
                rebuild_precision(expected_quality.as_ref().ok_or_else(|| {
                    bad("partial rebuild requires its independent quality identity")
                })?)?,
                quality_retrieval.ok_or_else(|| {
                    bad("partial rebuild requires its independent quality retrieval policy")
                })?,
            )?;
        Box::pin(migration.build(cx, source, options.max_image_bytes)).await?
    } else if options.retained_source && options.migrate_model {
        // Source preflight above applies CLI record/ID bounds before loading
        // models. The update exports from the same retained reader and keeps
        // the original authority pair pinned through completion/publication.
        drop(documents);
        let mut migration = snapshot
            .begin_model_migration(
                cx,
                &work_path,
                generation,
                Arc::clone(&loaded.fast),
                loaded.quality.clone(),
                options.max_source_bytes,
            )?
            .with_batch_size(options.batch_size)?
            .with_max_batch_input_bytes(MAX_RECORD_BYTES)?
            .with_fast_storage(rebuild_precision(&expected_identity)?, retrieval);
        if let Some(identity) = &expected_quality {
            migration = migration.with_quality_storage(
                rebuild_precision(identity)?,
                quality_retrieval
                    .ok_or_else(|| bad("the full generation has no quality retrieval policy"))?,
            )?;
        }
        if expected_quality.is_some() {
            Box::pin(migration.build_progressive_generation(cx, source, options.max_image_bytes))
                .await?
        } else {
            Box::pin(migration.build_exact_generation(
                cx,
                selected.tier,
                source,
                options.max_image_bytes,
            ))
            .await?
        }
    } else {
        let mut builder =
            NativeIndexBuilder::new(&work_path, generation, Arc::clone(&loaded.fast))?
                .with_batch_size(options.batch_size)?
                .with_max_batch_input_bytes(MAX_RECORD_BYTES)?
                .with_fast_storage(rebuild_precision(&expected_identity)?, retrieval)
                .add_documents(documents);
        if let (Some(quality), Some(identity)) = (&loaded.quality, &expected_quality) {
            builder = builder
                .with_quality_embedder(Arc::clone(quality))?
                .with_quality_storage(
                    rebuild_precision(identity)?,
                    quality_retrieval.ok_or_else(|| {
                        bad("the full generation has no quality retrieval policy")
                    })?,
                )?;
        }
        if expected_quality.is_some() {
            Box::pin(builder.build_progressive_generation(cx, source, options.max_image_bytes))
                .await?
        } else {
            Box::pin(builder.build_exact_generation(
                cx,
                selected.tier,
                source,
                options.max_image_bytes,
            ))
            .await?
        }
    };
    if built.binding().frozen_identity() != &expected_identity
        || built
            .quality_binding()
            .map(FsviV2IdentityBinding::frozen_identity)
            != expected_quality.as_ref()
    {
        return Err(bad("the provider changed after rebuild identity admission"));
    }
    if options.query.is_some() {
        return Box::pin(reindex::execute(
            cx, options, &root, &selected, &snapshot, &built, &loaded, output,
        ))
        .await;
    }
    let PublishedGeneration { receipt, .. } = if partial_quality {
        let prepared = if let Some(replacement) = &replacement {
            prepare_partial_quality_source_rebuild(
                cx,
                &built,
                &snapshot,
                replacement,
                options.max_image_bytes,
            )?
        } else {
            prepare_partial_quality_rebuild(cx, &built, &snapshot, options.max_image_bytes)?
        };
        stage_prepared_and_publish(
            cx,
            &root,
            &selected.root,
            &receipt_path,
            &built,
            prepared,
            PublicationOptions::unscoped(options.max_image_bytes),
        )?
    } else {
        stage_and_publish(
            cx,
            &root,
            &selected.root,
            &receipt_path,
            &built,
            Some(&snapshot),
            PublicationOptions::unscoped(options.max_image_bytes),
        )?
    };
    let mut report = serde_json::json!({
        "schema": SCHEMA, "ok": true, "event": "rebuilt", "publication": "committed",
        "serving": "activated", "receipt": receipt_path,
        "source": if options.retained_source { "retained_generation" } else { "input" },
        "replaces": selected.authority,
        "model_migrated": receipt.identity != selected.identity || receipt.quality_identity != selected.quality_identity,
        "selection": receipt,
    });
    annotate_retrieval(
        &mut report,
        receipt.tier,
        built.retrieval_configuration(),
        built.quality_retrieval_configuration(),
        None,
    );
    emit(output, &report).map_err(|_| {
        publication_error(
            &receipt,
            "committed",
            "activated",
            "result_delivery_failed",
            None,
        )
    })
}

async fn update_generation(
    cx: &Cx,
    options: &Options,
    output: &mut impl Write,
    pool: Option<BlockingPoolHandle>,
) -> Result<()> {
    let context = execution_context(cx, pool)?;
    Box::pin(update_generation_with_loader(
        &context,
        options,
        output,
        |tier| {
            // A full update loads the two producers independently. Fast
            // admission must not consume the quality backend's options.
            let fast_options = models::QualityOptions::default();
            models::load_single(
                &context,
                options.models.as_deref(),
                tier,
                if tier == EmbedderTierTag::Fast {
                    &fast_options
                } else {
                    &options.quality
                },
                context.blocking_pool_handle(),
            )
        },
    ))
    .await
}

#[derive(Clone, Copy)]
struct AuthorityUpdateLimits {
    batch_size: usize,
    max_source_bytes: usize,
}

struct AuthorityUpdateSpec {
    work: PathBuf,
    receipt: PathBuf,
    source: CommitRange,
    limits: AuthorityUpdateLimits,
    max_image_bytes: usize,
    replace_source: bool,
    allow_coverage_transition: bool,
}

struct PreparedAuthorityUpdate {
    spec: AuthorityUpdateSpec,
    sequence: u64,
    edits: mutations::Edits,
    document_count: usize,
    quality_document_ids: Option<Vec<String>>,
}

impl PreparedAuthorityUpdate {
    /// Classification follows validated last-operation-wins canonicalization.
    /// An empty replacement inventory also removes only existing documents.
    fn deletions_only(&self) -> bool {
        self.edits.values().all(Option::is_none)
    }
}

fn prepare_authority_update<F>(
    cx: &Cx,
    selected: &Receipt,
    snapshot: &NativeGenerationSnapshot,
    mut spec: AuthorityUpdateSpec,
    read_edits: F,
) -> Result<PreparedAuthorityUpdate>
where
    F: FnOnce() -> Result<mutations::Edits>,
{
    checkpoint(cx)?;
    if snapshot.retained_snapshot().selected_history_of().is_some()
        || snapshot.authority() != selected.authority()?
    {
        return Err(serve_refused("update_base_is_selected_predecessor"));
    }
    if spec.allow_coverage_transition && selected.quality_documents.is_none() {
        return Err(serve_refused(
            "coverage_transition_requires_partial_quality",
        ));
    }
    if spec.limits.batch_size == 0
        || spec.limits.batch_size > MAX_DOCUMENTS
        || spec.limits.max_source_bytes == 0
        || spec.max_image_bytes == 0
    {
        return Err(serve_refused("invalid_update_limits"));
    }
    if spec
        .source
        .high
        .checked_sub(spec.source.low)
        .and_then(|span| span.checked_add(1))
        .is_none()
    {
        return Err(serve_refused("invalid_source_checkpoint"));
    }
    snapshot.authority().next_sequence()?;
    validate_successor_source(&snapshot.metadata().commit_range, &spec.source)
        .map_err(|_| serve_refused("backward_source_checkpoint"))?;
    let sequence = selected
        .generation
        .sequence
        .checked_add(1)
        .ok_or_else(|| bad("the artifact generation sequence is exhausted"))?;
    spec.work = new_path(&spec.work)?;
    spec.receipt = new_path(&spec.receipt)?;
    separate_destinations(&[&selected.root, &spec.work, &spec.receipt])?;
    let documents = retained_rebuild_documents(cx, snapshot, spec.limits.max_source_bytes)?;
    let mut edits = read_edits()?;
    if spec.replace_source {
        for previous in &documents {
            checkpoint(cx)?;
            edits.entry(previous.id.clone()).or_insert(None);
        }
    }
    let document_count = mutations::validate_final_source(cx, &documents, &edits)?;
    let quality_document_ids = if selected.quality_documents.is_some() {
        let covered = snapshot.partial_quality_document_ids(cx)?;
        let remaining: Vec<_> = covered
            .into_iter()
            .filter(|id| !matches!(edits.get(id.as_str()), Some(None)))
            .collect();
        if !spec.allow_coverage_transition
            && (remaining.is_empty() || remaining.len() >= document_count)
        {
            return Err(serve_refused(
                "partial_quality_update_requires_partial_coverage",
            ));
        }
        Some(remaining)
    } else {
        None
    };
    // The library prepares reuse from the same immutable image. Let these
    // preflight bodies go before loading a model or materializing that source.
    checkpoint(cx)?;
    Ok(PreparedAuthorityUpdate {
        spec,
        sequence,
        edits,
        document_count,
        quality_document_ids,
    })
}

async fn build_and_publish_update(
    cx: &Cx,
    root: &QualifiedGenerationRoot,
    selected: &Receipt,
    snapshot: &NativeGenerationSnapshot,
    prepared: PreparedAuthorityUpdate,
    loaded: Option<&Models>,
    scope: Option<(&Filter, usize)>,
) -> Result<PublishedGeneration> {
    let PreparedAuthorityUpdate {
        spec,
        sequence,
        edits,
        document_count,
        quality_document_ids,
    } = prepared;
    // A semantic server must still be able to serve its successor. Cold
    // deletion and explicitly lexical sessions have no provider to admit.
    if let Some(loaded) = loaded {
        admit_serving_models(selected, loaded)?;
    }
    let built = if edits.values().all(Option::is_none) {
        let mut transaction = snapshot.begin_deletion(
            cx,
            &spec.work,
            new_generation(sequence)?,
            spec.limits.max_source_bytes,
        )?;
        for id in edits.into_keys() {
            checkpoint(cx)?;
            transaction = transaction.delete_document(id);
        }
        if spec.allow_coverage_transition {
            Box::pin(transaction.build_with_realized_coverage(
                cx,
                spec.source,
                spec.max_image_bytes,
            ))
            .await?
        } else {
            Box::pin(transaction.build(cx, spec.source, spec.max_image_bytes)).await?
        }
    } else if selected.quality_documents.is_some() {
        let loaded = loaded.ok_or_else(|| serve_refused("update_requires_models"))?;
        let quality = loaded
            .quality
            .as_ref()
            .ok_or_else(|| bad("partial update requires its retained quality provider"))?;
        let mut transaction = snapshot
            .begin_partial_quality_update(
                cx,
                &spec.work,
                new_generation(sequence)?,
                Arc::clone(&loaded.fast),
                Arc::clone(quality),
                spec.limits.max_source_bytes,
            )?
            .with_batch_size(spec.limits.batch_size)?
            .with_max_batch_input_bytes(MAX_RECORD_BYTES)?;
        if spec.replace_source {
            transaction = transaction.replace_documents(cx, edits.into_values().flatten())?;
        } else {
            for (id, document) in edits {
                checkpoint(cx)?;
                transaction = match document {
                    Some(document) => transaction.upsert_document(document),
                    None => transaction.delete_document(id),
                };
            }
        }
        if spec.allow_coverage_transition {
            Box::pin(transaction.build_with_realized_coverage(
                cx,
                spec.source,
                spec.max_image_bytes,
            ))
            .await?
        } else {
            Box::pin(transaction.build(cx, spec.source, spec.max_image_bytes)).await?
        }
    } else {
        let loaded = loaded.ok_or_else(|| serve_refused("update_requires_models"))?;
        let transaction = if let Some(quality) = &loaded.quality {
            snapshot.begin_progressive_update(
                cx,
                &spec.work,
                new_generation(sequence)?,
                Arc::clone(&loaded.fast),
                Arc::clone(quality),
                spec.limits.max_source_bytes,
            )?
        } else {
            snapshot.begin_update(
                cx,
                &spec.work,
                new_generation(sequence)?,
                Arc::clone(&loaded.fast),
                spec.limits.max_source_bytes,
            )?
        };
        let mut transaction = transaction
            .with_batch_size(spec.limits.batch_size)?
            .with_max_batch_input_bytes(MAX_RECORD_BYTES)?;
        if spec.replace_source {
            transaction = transaction.replace_documents(cx, edits.into_values().flatten())?;
        } else {
            for (id, document) in edits {
                checkpoint(cx)?;
                transaction = match document {
                    Some(document) => transaction.upsert_document(document),
                    None => transaction.delete_document(id),
                };
            }
        }
        if selected.quality_identity.is_some() {
            Box::pin(transaction.build_progressive_generation(
                cx,
                spec.source,
                spec.max_image_bytes,
            ))
            .await?
        } else {
            Box::pin(transaction.build_exact_generation(
                cx,
                selected.tier,
                spec.source,
                spec.max_image_bytes,
            ))
            .await?
        }
    };
    let expected_quality_identity = if spec.allow_coverage_transition
        && quality_document_ids.as_ref().is_some_and(Vec::is_empty)
    {
        None
    } else {
        selected.quality_identity.as_ref()
    };
    if built.binding().frozen_identity() != &selected.identity
        || built
            .quality_binding()
            .map(FsviV2IdentityBinding::frozen_identity)
            != expected_quality_identity
    {
        return Err(bad(
            "the built update changed its admitted embedding identity",
        ));
    }
    if built.metadata().total_documents != u64::try_from(document_count)? {
        return Err(bad(
            "the built update differs from its admitted source cohort",
        ));
    }
    let publication = if spec.allow_coverage_transition {
        let expected_ids = quality_document_ids
            .as_deref()
            .ok_or_else(|| serve_refused("coverage_transition_requires_partial_quality"))?;
        prepare_update_coverage_transition(
            cx,
            &built,
            snapshot,
            expected_ids,
            spec.limits.max_source_bytes,
            spec.max_image_bytes,
        )?
    } else {
        prepare_publication(&built, Some(snapshot), spec.max_image_bytes)?
    };
    stage_prepared_and_publish(
        cx,
        root,
        &selected.root,
        &spec.receipt,
        &built,
        publication,
        PublicationOptions {
            max_image_bytes: spec.max_image_bytes,
            scope,
            reconcile_unknown: false,
        },
    )
}

async fn update_generation_with_loader<F>(
    cx: &Cx,
    options: &Options,
    output: &mut impl Write,
    mut load_model: F,
) -> Result<()>
where
    F: FnMut(EmbedderTierTag) -> Result<Arc<dyn Embedder>>,
{
    checkpoint(cx)?;
    let selected = Receipt::read(
        options
            .from_receipt
            .as_deref()
            .ok_or_else(|| bad("missing predecessor receipt"))?,
    )?;
    options.quality.validate_usage(
        selected.tier == EmbedderTierTag::Quality || selected.quality_identity.is_some(),
    )?;
    let root = admit_root(&selected.root)?;
    // Admit the receipt's exact current selection before reading input or
    // loading a model, and retain that expected authority through publication.
    let snapshot = selected.open_on_root(cx, &root, options.max_image_bytes)?;
    let prepared = prepare_authority_update(
        cx,
        &selected,
        &snapshot,
        AuthorityUpdateSpec {
            work: options
                .work
                .clone()
                .ok_or_else(|| bad("missing work directory"))?,
            receipt: options.receipt.clone(),
            source: options.source_cut()?,
            limits: AuthorityUpdateLimits {
                batch_size: options.batch_size,
                max_source_bytes: options.max_source_bytes,
            },
            max_image_bytes: options.max_image_bytes,
            replace_source: options.replace_source,
            allow_coverage_transition: options.allow_coverage_transition,
        },
        || match &options.input {
            Some(path) => mutations::read_update_input(
                &mut BufReader::new(File::open(path)?),
                options.replace_source,
            ),
            None => mutations::read_update_input(&mut io::stdin().lock(), options.replace_source),
        },
    )?;
    let document_count = prepared.document_count;
    let edit_count = prepared.edits.len();
    let receipt_path = prepared.spec.receipt.clone();
    checkpoint(cx)?;
    let loaded = if prepared.deletions_only() {
        None
    } else {
        Some(Models {
            fast: load_model(selected.tier)?,
            quality: if selected.quality_identity.is_some() {
                Some(load_model(EmbedderTierTag::Quality)?)
            } else {
                None
            },
        })
    };
    let published = Box::pin(build_and_publish_update(
        cx,
        &root,
        &selected,
        &snapshot,
        prepared,
        loaded.as_ref(),
        None,
    ))
    .await?;
    let receipt = published.receipt;
    let mut report = serde_json::json!({
        "schema": SCHEMA, "ok": true, "event": "updated", "publication": "committed",
        "serving": "activated", "receipt": receipt_path, "replaces": selected.authority,
        "documents": document_count, "edited_ids": edit_count, "selection": receipt,
    });
    annotate_snapshot_retrieval(&mut report, &published.snapshot, None);
    emit(output, &report).map_err(|_| {
        publication_error(
            &receipt,
            "committed",
            "activated",
            "result_delivery_failed",
            None,
        )
    })
}

fn rollback(cx: &Cx, options: &Options, output: &mut impl Write) -> Result<()> {
    checkpoint(cx)?;
    let selected = Receipt::read(
        options
            .from_receipt
            .as_deref()
            .ok_or_else(|| bad("missing current receipt"))?,
    )?;
    let target = Receipt::read(
        options
            .target_receipt
            .as_deref()
            .ok_or_else(|| bad("missing rollback target receipt"))?,
    )?;
    if selected.root != target.root
        || selected.root_id != target.root_id
        || selected.profile != target.profile
    {
        return Err(bad(
            "rollback receipts must select the same root and security profile",
        ));
    }
    // Quality completion and explicit coverage transitions can change topology.
    // Restore the target's independently admitted tiers rather than requiring
    // the current shape. The exact ancestry walk and target admission below
    // still verify every producer, component and coverage claim before staging.
    let receipt_path = new_path(&options.receipt)?;
    separate_destinations(&[&selected.root, &receipt_path])?;
    let root = admit_root(&selected.root)?;
    let expected_current = selected.authority()?;
    expected_current.next_sequence()?;
    // The default route still requires a complete current reader. Recovery is
    // an explicit alternative, never a fallback from a failed ordinary open.
    let current = if options.allow_damaged_current {
        None
    } else {
        Some(selected.open_on_root(cx, &root, options.max_image_bytes)?)
    };
    checkpoint(cx)?;
    let target_budget = u64::try_from(options.max_image_bytes)?.min(target.image_bytes);
    let opened = match &current {
        Some(current) => root.open_historical_generation_snapshot_with_budget(
            current.retained_snapshot(),
            target.authority()?,
            MAX_HISTORY_HOPS,
            history_image_budget(current, options.max_image_bytes)?,
        )?,
        None => {
            // Charge the current and intermediate control manifests plus the
            // target's complete images against one cap. The target receipt's
            // narrower image bound is independently enforced during admission.
            root.open_historical_generation_for_recovery_with_budget(
                selected.root_id,
                expected_current,
                selected.generation,
                target.authority()?,
                MAX_HISTORY_HOPS,
                u64::try_from(options.max_image_bytes)?,
            )?
        }
    };
    checkpoint(cx)?;
    let SnapshotOpenOutcomeV1::Opened(opened) = opened else {
        return Err(bad(&format!(
            "rollback target admission refused: {opened:?}"
        )));
    };
    let predecessor = target.admit_opened(cx, opened, usize::try_from(target_budget)?)?;
    let writer = WriterIdentityV1::for_current_process()?;
    let object_id = new_generation(1)?.nonce;
    let mut hasher = Sha256::new();
    hasher.update(b"frankensearch.native.authority-rollback.v1");
    hasher.update(writer.writer_id);
    hasher.update(writer.nonce);
    hasher.update(object_id);
    let fence = hasher.finalize().into();
    let candidate = match &current {
        Some(current) => predecessor.rollback_candidate(cx, current, object_id, fence)?,
        None => predecessor.rollback_selected_predecessor_candidate(cx, object_id, fence)?,
    };
    if candidate.owned_image_bytes() > u64::try_from(options.max_image_bytes)? {
        return Err(bad("rollback generation exceeds the encoded-image budget"));
    }
    let mut publisher =
        GenerationPublisherV1::new(&root, selected.root_id, writer.writer_id, PROFILE)?;
    let attempt = publisher.prepare_attempt(
        &candidate,
        // The target snapshot carries the actual current pair that authorized
        // predecessor selection, even when current components were unreadable.
        predecessor.retained_snapshot().authority_pair(),
        new_generation(1)?.nonce,
        new_generation(1)?.nonce,
    )?;
    let receipt = Receipt {
        schema: if target.quality_documents.is_some() {
            PARTIAL_QUALITY_RECEIPT_SCHEMA
        } else if target.quality_identity.is_some() {
            PROGRESSIVE_RECEIPT_SCHEMA
        } else {
            RECEIPT_SCHEMA
        }
        .to_owned(),
        root: selected.root.clone(),
        root_id: selected.root_id,
        profile: selected.profile.clone(),
        authority: candidate.authority().canonical_bytes().to_vec(),
        generation: target.generation,
        identity: target.identity.clone(),
        tier: target.tier,
        quality_identity: target.quality_identity.clone(),
        quality_documents: target.quality_documents,
        documents: target.documents,
        // The new activation manifest can be larger than the target's old
        // genesis manifest even though every component image is unchanged.
        image_bytes: candidate.owned_image_bytes(),
        attempt: Some(SavedAttempt::from_permit(&attempt, false)),
    };
    receipt.validate()?;
    encode(&receipt, MAX_RECEIPT_BYTES)?;
    checkpoint(cx)?;
    // The target's exact component objects were independently admitted above.
    // Only this new activation manifest is staged; no component is rewritten.
    root.stage_immutable_file(
        &activation_manifest_path_v1(candidate.authority().object_id)?,
        candidate.manifest_bytes(),
    )?;
    root.revalidate()?;
    save_receipt(&receipt, &receipt_path)?;
    publish_and_admit(
        cx,
        &mut publisher,
        &candidate,
        &attempt,
        &receipt,
        options.max_image_bytes,
    )?;
    let mut report = serde_json::json!({
        "schema": SCHEMA, "ok": true, "event": "rolled_back", "publication": "committed",
        "serving": "activated", "receipt": receipt_path, "replaces": selected.authority,
        "restores": target.authority,
        "current_admission": if options.allow_damaged_current {
            "control_manifest_only"
        } else {
            "complete_generation"
        },
        "selection": receipt,
    });
    annotate_snapshot_retrieval(&mut report, &predecessor, None);
    emit(output, &report).map_err(|_| {
        publication_error(
            &receipt,
            "committed",
            "activated",
            "result_delivery_failed",
            None,
        )
    })
}

fn load_authority_models(
    cx: &Cx,
    options: &Options,
    mode: QueryMode,
    pool: Option<BlockingPoolHandle>,
) -> Result<Models> {
    if mode == QueryMode::Lexical {
        return Err(serve_refused("lexical_requires_model_free_execution"));
    }
    if matches!(mode, QueryMode::Full | QueryMode::Partial) {
        models::load(cx, options.models.as_deref(), true, &options.quality, pool)
    } else {
        let tier = if mode == QueryMode::Quality {
            EmbedderTierTag::Quality
        } else {
            EmbedderTierTag::Fast
        };
        Ok(Models {
            fast: models::load_single(cx, options.models.as_deref(), tier, &options.quality, pool)?,
            quality: None,
        })
    }
}

struct QueryPlan<'a> {
    text: &'a str,
    limit: usize,
    mode: QueryMode,
    stream: bool,
    deadline: Option<&'a NativeSearchDeadline>,
    policy: Option<&'a query::Policy>,
    max_source_bytes: usize,
}

/// Execute against one retained generation and deliver each completed phase
/// before beginning the next. An output failure drops the lazy query immediately.
async fn query_admitted<F>(
    cx: &Cx,
    snapshot: &NativeGenerationSnapshot,
    scope: Option<&NativeScopedGenerationSnapshot>,
    loaded: &Models,
    plan: QueryPlan<'_>,
    mut deliver: F,
) -> Result<()>
where
    F: FnMut(&'static str, &[ScoredResult]) -> Result<()>,
{
    if plan.mode == QueryMode::Lexical {
        return Err(serve_refused("lexical_requires_model_free_execution"));
    }
    let selection = query_controls::RetainedQuery::new(snapshot, scope, plan.policy);
    if matches!(plan.mode, QueryMode::Full | QueryMode::Partial) {
        let quality = loaded
            .quality
            .as_deref()
            .ok_or_else(|| serve_refused("quality_provider_missing"))?;
        if plan.mode == QueryMode::Partial
            || plan.stream
            || plan.policy.is_some_and(query_controls::configured)
        {
            let query = query::within(cx, plan.deadline, async {
                let search = if plan.mode == QueryMode::Partial {
                    selection.partial_progressive(
                        cx,
                        loaded.fast.as_ref(),
                        quality,
                        plan.text,
                        plan.limit,
                    )?
                } else {
                    selection.progressive(
                        cx,
                        loaded.fast.as_ref(),
                        quality,
                        plan.text,
                        plan.limit,
                    )?
                };
                match plan.policy {
                    Some(policy) => {
                        query_controls::configure(search, policy, plan.max_source_bytes)
                    }
                    None => Ok(search),
                }
            })
            .await?;
            Box::pin(deliver_progressive(cx, query, &plan, false, &mut deliver)).await?;
        } else {
            let results = query::within(cx, plan.deadline, async {
                selection
                    .refined(cx, loaded.fast.as_ref(), quality, plan.text, plan.limit)
                    .await
            })
            .await?;
            deliver("refined", &results)?;
        }
    } else if let Some(policy) = plan.policy.filter(|policy| policy.rerank.is_some()) {
        let tier = if plan.mode == QueryMode::Quality {
            EmbedderTierTag::Quality
        } else {
            EmbedderTierTag::Fast
        };
        let embedder = if plan.mode == QueryMode::Quality {
            loaded
                .quality
                .as_deref()
                .unwrap_or_else(|| loaded.fast.as_ref())
        } else {
            loaded.fast.as_ref()
        };
        let mut search = query::within(cx, plan.deadline, async {
            let search = selection.tier_progressive(cx, tier, embedder, plan.text, plan.limit)?;
            query_controls::configure_reranker(search, policy, plan.max_source_bytes)
        })
        .await?;
        let mut buffered = None;
        // The retained iterator owns both phases. Deliver Initial/Quality
        // before starting reranking; a failed output abandons the lazy stage.
        while !search.is_finished() {
            let Some(phase) = Box::pin(query::within(cx, plan.deadline, async {
                Ok(search.next_phase().await?)
            }))
            .await?
            else {
                break;
            };
            let (name, results) = match phase {
                NativeSearchPhase::Initial { results, .. } => (
                    if plan.mode == QueryMode::Quality {
                        "quality"
                    } else {
                        "initial"
                    },
                    results,
                ),
                NativeSearchPhase::Reranked { results, .. } => ("reranked", results),
                NativeSearchPhase::RerankFailed { error, .. }
                | NativeSearchPhase::RefinementFailed { error, .. } => return Err(error.into()),
                NativeSearchPhase::Refined { .. } => {
                    return Err(serve_refused("unexpected_single_tier_refinement"));
                }
            };
            if plan.stream {
                deliver(name, &results)?;
            } else {
                buffered = Some((name, results));
            }
        }
        if !plan.stream {
            let (phase, results) =
                buffered.ok_or_else(|| serve_refused("missing_tier_query_phase"))?;
            deliver(phase, &results)?;
        }
    } else {
        let (phase, results) = query::within(cx, plan.deadline, async {
            Ok(if plan.mode == QueryMode::Quality {
                let quality = loaded
                    .quality
                    .as_deref()
                    .unwrap_or_else(|| loaded.fast.as_ref());
                (
                    "quality",
                    selection
                        .quality(cx, quality, plan.text, plan.limit)
                        .await?,
                )
            } else {
                (
                    "initial",
                    selection
                        .fast(cx, loaded.fast.as_ref(), plan.text, plan.limit)
                        .await?,
                )
            })
        })
        .await?;
        deliver(phase, &results)?;
    }
    Ok(())
}

/// Deliver the remaining phases of a two-tier query. A cold one-shot stream
/// has already delivered Initial and may have exhausted an empty scope.
async fn deliver_progressive(
    cx: &Cx,
    mut query: NativeProgressiveSearch<'_>,
    plan: &QueryPlan<'_>,
    mut empty_initial_without_refinement: bool,
    deliver: &mut impl FnMut(&'static str, &[ScoredResult]) -> Result<()>,
) -> Result<()> {
    let mut buffered = None;
    // Do not poll again after a terminal phase was delivered: slow
    // output must not retroactively reject a completed final page.
    while !query.is_finished() {
        let Some(phase) = Box::pin(query::within(cx, plan.deadline, async {
            Ok(query.next_phase().await?)
        }))
        .await?
        else {
            break;
        };
        let (name, results) = match phase {
            NativeSearchPhase::Initial { results, .. } => {
                empty_initial_without_refinement = results.is_empty();
                ("initial", results)
            }
            NativeSearchPhase::Refined { results, .. } => {
                empty_initial_without_refinement = false;
                ("refined", results)
            }
            NativeSearchPhase::RefinementFailed { error, .. }
            | NativeSearchPhase::RerankFailed { error, .. } => return Err(error.into()),
            NativeSearchPhase::Reranked { results, .. } => {
                empty_initial_without_refinement = false;
                ("reranked", results)
            }
        };
        if plan.stream {
            deliver(name, &results)?;
        } else {
            buffered = Some((name, results));
        }
    }
    if empty_initial_without_refinement {
        // A zero-sized scope admits both identities, then the native
        // iterator completes after empty Initial without inference.
        // Finish the CLI's two-frame contract on a persistent stream.
        // Native computation is already complete. Delivering its
        // synthetic final frame must not recheck elapsed output time.
        checkpoint(cx)?;
        if plan.stream {
            deliver("refined", &[])?;
        } else {
            buffered = Some(("refined", Vec::new()));
        }
    }
    if !plan.stream {
        let (phase, results) = buffered.ok_or_else(|| serve_refused("missing_full_query_phase"))?;
        deliver(phase, &results)?;
    }
    Ok(())
}

async fn search(
    cx: &Cx,
    options: &Options,
    output: &mut impl Write,
    pool: Option<BlockingPoolHandle>,
) -> Result<()> {
    let context = execution_context(cx, pool)?;
    Box::pin(search_with_loader(&context, options, output, |tier| {
        let fast_options = models::QualityOptions::default();
        models::load_single(
            &context,
            options.models.as_deref(),
            tier,
            if tier == EmbedderTierTag::Fast {
                &fast_options
            } else {
                &options.quality
            },
            context.blocking_pool_handle(),
        )
    }))
    .await
}

async fn search_with_loader<F>(
    cx: &Cx,
    options: &Options,
    output: &mut impl Write,
    mut load_model: F,
) -> Result<()>
where
    F: FnMut(EmbedderTierTag) -> Result<Arc<dyn Embedder>>,
{
    checkpoint(cx)?;
    let query = options
        .query
        .as_deref()
        .ok_or_else(|| bad("missing query"))?;
    validate_query(query)?;
    let receipt = Receipt::read(&options.receipt)?;
    let mode = receipt.query_mode(if options.lexical_only {
        Some(QueryMode::Lexical)
    } else {
        options.mode
    })?;
    query_controls::validate_startup(options, mode)?;
    options.quality.validate_usage(matches!(
        mode,
        QueryMode::Quality | QueryMode::Full | QueryMode::Partial
    ))?;
    let (_, snapshot) = open_read_selection(
        cx,
        &receipt,
        options.current_receipt.as_deref(),
        options.max_image_bytes,
    )?;
    // Source bounds and filter admission precede model loading. The scope owns
    // the same admitted generation that supplies every vector and lexical hit.
    let scope = prepare_scope(
        cx,
        &snapshot,
        options.filter.as_ref(),
        options.max_source_bytes,
    )?;
    let cold_quality = options.stream && mode.is_progressive();
    let loaded = if mode == QueryMode::Lexical {
        AuthorityModels::Lexical
    } else {
        Models {
            fast: load_model(if mode == QueryMode::Quality {
                EmbedderTierTag::Quality
            } else {
                EmbedderTierTag::Fast
            })?,
            quality: if mode.is_progressive() && !cold_quality {
                Some(load_model(EmbedderTierTag::Quality)?)
            } else {
                None
            },
        }
        .into()
    };
    // Admitting the images, scope and initial models is startup. A streaming
    // two-tier query loads quality under this deadline after Initial flushes.
    let policy = query_controls::load_policy(cx, options)?;
    let deadline = policy.start(cx, None)?;
    let plan = QueryPlan {
        text: query,
        limit: options.limit,
        mode,
        stream: options.stream,
        deadline: deadline.as_ref(),
        policy: Some(&policy),
        max_source_bytes: options.max_source_bytes,
    };
    let mut deliver = |phase: &'static str, results: &[ScoredResult]| {
        let mut response = serde_json::json!({
            "schema": SCHEMA, "ok": true, "event": "results",
            "tier": mode.as_str(), "mode": mode.as_str(), "topology": receipt.topology_name(),
            "phase": phase, "generation": receipt.generation,
            "authority": snapshot.authority().canonical_bytes().as_slice(),
            "profile": receipt.profile, "results": results,
        });
        annotate_snapshot_retrieval(&mut response, &snapshot, Some(mode));
        annotate_selection(&mut response, &snapshot);
        annotate_scope(
            &mut response,
            scope.as_ref().map(NativeScopedGenerationSnapshot::len),
        );
        annotate_execution(&mut response, mode);
        query_controls::annotate(&policy, mode, &mut response);
        emit(output, &response)
    };
    if cold_quality {
        // Declared before the iterator so the provider lives through every phase.
        let owned_quality;
        let fast = loaded.models()?.fast.as_ref();
        let mut search = query::within(cx, plan.deadline, async {
            let selection =
                query_controls::RetainedQuery::new(&snapshot, scope.as_ref(), Some(&policy));
            let search = selection.deferred_progressive(cx, fast, plan.text, plan.limit)?;
            query_controls::configure(search, &policy, plan.max_source_bytes)
        })
        .await?;
        let empty_initial = {
            let Some(NativeSearchPhase::Initial { results, .. }) =
                Box::pin(query::within(cx, plan.deadline, async {
                    Ok(search.next_phase().await?)
                }))
                .await?
            else {
                return Err(serve_refused("missing_initial_query_phase"));
            };
            deliver("initial", &results)?;
            results.is_empty()
        };
        // A failed Initial write never reaches the loader. Admission, cold
        // loading and refinement share the original absolute query deadline.
        owned_quality = query::within(cx, plan.deadline, async {
            checkpoint(cx)?;
            load_model(EmbedderTierTag::Quality)
        })
        .await?;
        query::within(cx, plan.deadline, async {
            Ok(search.bind_deferred_quality(owned_quality.as_ref())?)
        })
        .await?;
        Box::pin(deliver_progressive(
            cx,
            search,
            &plan,
            empty_initial,
            &mut deliver,
        ))
        .await
    } else {
        Box::pin(query_selected(
            cx,
            &snapshot,
            scope.as_ref(),
            &loaded,
            plan,
            deliver,
        ))
        .await
    }
}

fn fetch(cx: &Cx, options: &Options, output: &mut impl Write) -> Result<()> {
    checkpoint(cx)?;
    let window = options.fetch_document()?;
    if let Some(filter) = &options.filter {
        filter.validate()?;
    }
    let receipt = Receipt::read(&options.receipt)?;
    // Fresh-process admission must select this exact receipt. Never follow a
    // newer authority, load a model, or interpret the document ID as a path.
    let (_, snapshot) = open_read_selection(
        cx,
        &receipt,
        options.current_receipt.as_deref(),
        options.max_image_bytes,
    )?;
    let document = snapshot.source_document(cx, window.doc_id(), options.max_source_bytes)?;
    let mut response = serde_json::json!({
        "schema": SCHEMA, "event": "terminal", "operation": "fetch",
        "status": "complete", "ok": true, "partial_results": false,
        "request": 1, "id": null, "seq": 0,
        "authority": snapshot.authority().canonical_bytes().as_slice(),
        "generation": snapshot.retained_snapshot().manifest().generation(),
        "tier": snapshot.tier(), "profile": receipt.profile,
        "source": "retained_snapshot",
    });
    annotate_snapshot_retrieval(&mut response, &snapshot, None);
    annotate_selection(&mut response, &snapshot);
    if options.filter.is_some() {
        response["scope"] = serde_json::json!({ "filtered": true });
    }
    // Borrow only this selected document's fields into the shared UTF-8 window
    // renderer. The source budget bounds its complete stored fields before
    // copying; the response bound includes metadata, authority and escaping.
    let bytes = source::render_documents(
        cx,
        std::slice::from_ref(&window),
        options.filter.as_ref(),
        None,
        |_| document.as_ref(),
        &response,
    )?;
    checkpoint(cx)?;
    output.write_all(&bytes)?;
    output.flush()?;
    Ok(())
}

fn prepare_scope(
    cx: &Cx,
    snapshot: &Arc<NativeGenerationSnapshot>,
    filter: Option<&Filter>,
    max_source_bytes: usize,
) -> Result<Option<NativeScopedGenerationSnapshot>> {
    checkpoint(cx)?;
    let Some(filter) = filter else {
        // Keep the unfiltered path free of source scans or allocations.
        return Ok(None);
    };
    filter.validate()?;
    Ok(Some(snapshot.scope_with_id_selection(
        cx,
        filter.ids(),
        filter.id_prefix(),
        max_source_bytes,
        |document| Ok(filter.matches(document)),
    )?))
}

fn annotate_scope(response: &mut serde_json::Value, eligible_documents: Option<usize>) {
    if let Some(eligible_documents) = eligible_documents {
        response["scope"] = serde_json::json!({
            "filtered": true, "eligible_documents": eligible_documents,
        });
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct AuthoritySearchRequest {
    id: Option<String>,
    query: String,
    limit: Option<usize>,
    mode: Option<QueryMode>,
    timeout_ms: Option<u64>,
    #[serde(default)]
    stream: bool,
    filter: Option<Filter>,
}

/// Explicit execution policy. A missing or failed model never selects lexical
/// execution; that choice must come from startup options or a query request.
#[derive(Clone)]
enum AuthorityModels {
    Semantic(Models),
    Lexical,
}

impl From<Models> for AuthorityModels {
    fn from(models: Models) -> Self {
        Self::Semantic(models)
    }
}

impl AuthorityModels {
    const fn is_lexical(&self) -> bool {
        matches!(self, Self::Lexical)
    }

    fn models(&self) -> Result<&Models> {
        match self {
            Self::Semantic(models) => Ok(models),
            Self::Lexical => Err(serve_refused("semantic_search_disabled")),
        }
    }

    fn primary_only(&self) -> Result<Self> {
        Ok(Self::Semantic(Models {
            fast: Arc::clone(&self.models()?.fast),
            quality: None,
        }))
    }

    fn admit(&self, receipt: &Receipt) -> Result<()> {
        match self {
            Self::Semantic(models) => admit_serving_models(receipt, models),
            Self::Lexical => Ok(()),
        }
    }

    /// Revalidate only the producers used by this admitted query mode. The
    /// session's startup and publication paths still admit the whole selection.
    fn admit_query(&self, receipt: &Receipt, mode: QueryMode) -> Result<()> {
        match mode {
            QueryMode::Lexical => Ok(()),
            QueryMode::Full | QueryMode::Partial => admit_serving_models(receipt, self.models()?),
            QueryMode::Fast => admit_serving_model(&receipt.identity, self.models()?.fast.as_ref()),
            QueryMode::Quality => {
                let models = self.models()?;
                match (&receipt.quality_identity, &models.quality) {
                    (Some(identity), Some(model)) => admit_serving_model(identity, model.as_ref()),
                    // A quality-only generation stores its sole producer in
                    // the primary slot; full generations require both slots.
                    (None, None) if receipt.tier == EmbedderTierTag::Quality => {
                        admit_serving_model(&receipt.identity, models.fast.as_ref())
                    }
                    _ => Err(serve_refused("session_provider_topology_mismatch")),
                }
            }
        }
    }

    fn query_mode(&self, receipt: &Receipt, requested: Option<QueryMode>) -> Result<QueryMode> {
        let mode = if self.is_lexical() {
            requested.unwrap_or(QueryMode::Lexical)
        } else {
            receipt.query_mode(requested)?
        };
        if mode != QueryMode::Lexical && self.is_lexical() {
            return Err(serve_refused("semantic_search_disabled"));
        }
        receipt.query_mode(Some(mode))
    }
}

async fn query_selected<F>(
    cx: &Cx,
    snapshot: &NativeGenerationSnapshot,
    scope: Option<&NativeScopedGenerationSnapshot>,
    models: &AuthorityModels,
    plan: QueryPlan<'_>,
    mut deliver: F,
) -> Result<()>
where
    F: FnMut(&'static str, &[frankensearch::ScoredResult]) -> Result<()>,
{
    if plan.mode == QueryMode::Lexical {
        let results = query::within(cx, plan.deadline, async {
            Ok(match scope {
                Some(scope) => scope.search_lexical_text(cx, plan.text, plan.limit).await?,
                None => {
                    snapshot
                        .search_lexical_text(cx, plan.text, plan.limit)
                        .await?
                }
            })
        })
        .await?;
        checkpoint(cx)?;
        deliver("lexical", &results)
    } else {
        query_admitted(cx, snapshot, scope, models.models()?, plan, deliver).await
    }
}

fn annotate_execution(response: &mut serde_json::Value, mode: QueryMode) {
    response["mode"] = serde_json::json!(mode.as_str());
    // Every authority reader still admits its complete component closure.
    // Query execution is separate from whether its stored bytes were verified.
    response["semantic_components_verified"] = serde_json::json!(true);
    if response["event"] == "results" && mode == QueryMode::Lexical {
        response["semantic_used"] = serde_json::json!(false);
    }
    if mode == QueryMode::Lexical {
        response["phase"] = serde_json::json!("lexical");
        response["retrieval"] = serde_json::json!("lexical");
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct AuthorityActivateRequest {
    op: String,
    id: Option<String>,
    receipt: PathBuf,
    expected_authority: Vec<u8>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct AuthorityUpdateRequest {
    op: String,
    id: Option<String>,
    expected_authority: Vec<u8>,
    work_dir: PathBuf,
    new_receipt: PathBuf,
    source_low: u64,
    source_high: u64,
    #[serde(default)]
    allow_coverage_transition: bool,
    #[serde(default, deserialize_with = "super::serve::supplied_array")]
    changes: Option<Vec<mutations::Mutation>>,
    #[serde(default, deserialize_with = "super::serve::supplied_array")]
    documents: Option<Vec<DocumentInput>>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct AuthorityFetchRequest {
    op: String,
    id: Option<String>,
    expected_authority: Vec<u8>,
    documents: Vec<source::DocumentRequest>,
    filter: Option<Filter>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum AuthorityRequest {
    Search(AuthoritySearchRequest),
    TunedSearch(query_controls::SearchEnvelope),
    ModelActivation(model_activation::Request),
    CompleteQuality(quality_completion::Request),
    Activate(AuthorityActivateRequest),
    Update(AuthorityUpdateRequest),
    Fetch(AuthorityFetchRequest),
}

#[derive(Debug)]
struct AuthorityServeRefusal(&'static str);

impl fmt::Display for AuthorityServeRefusal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "authority serving refused: {}", self.0)
    }
}

impl Error for AuthorityServeRefusal {}

fn serve_refused(code: &'static str) -> Box<dyn Error + Send + Sync> {
    Box::new(AuthorityServeRefusal(code))
}

fn same_security_object(
    first: GenerationRootObjectWitness,
    second: GenerationRootObjectWitness,
) -> bool {
    first.device() == second.device()
        && first.inode() == second.inode()
        && first.mode() == second.mode()
        && first.uid() == second.uid()
        && first.gid() == second.gid()
        && first.mount_identity() == second.mount_identity()
        && first.filesystem() == second.filesystem()
}

fn same_query_contract(
    first: &FrozenEmbeddingIdentityBundleV1,
    second: &FrozenEmbeddingIdentityBundleV1,
) -> bool {
    first.identity.space == second.identity.space
        && first.identity.producer == second.identity.producer
        && first.identity.input == second.identity.input
}

fn admit_serving_model(
    expected: &FrozenEmbeddingIdentityBundleV1,
    model: &dyn Embedder,
) -> Result<()> {
    let identity = match model.identity() {
        Ok(identity) => identity,
        Err(error @ SearchError::Cancelled { .. }) => return Err(Box::new(error)),
        Err(_) => return Err(serve_refused("producer_identity_unavailable")),
    };
    identity
        .validate()
        .map_err(|_| serve_refused("producer_identity_invalid"))?;
    // Queries carry in-memory vectors. Persisted F16/F32 encoding may change
    // between admitted generations without changing their query producer.
    let expected = &expected.identity;
    if identity.space != expected.space
        || identity.producer != expected.producer
        || identity.input != expected.input
        || usize::try_from(identity.space.dimension).ok() != Some(model.dimension())
    {
        return Err(serve_refused("producer_identity_mismatch"));
    }
    Ok(())
}

fn admit_serving_models(receipt: &Receipt, loaded: &Models) -> Result<()> {
    admit_serving_model(&receipt.identity, loaded.fast.as_ref())?;
    match (&receipt.quality_identity, &loaded.quality) {
        (Some(identity), Some(model)) => admit_serving_model(identity, model.as_ref()),
        (None, None) => Ok(()),
        _ => Err(serve_refused("session_provider_topology_mismatch")),
    }
}

/// One admitted search/model selection. Request execution owns this whole
/// value; no selected component or model is rediscovered between query stages.
struct AuthoritySession {
    root: QualifiedGenerationRoot,
    receipt: Receipt,
    snapshot: Arc<NativeGenerationSnapshot>,
    models: AuthorityModels,
    // Keep document inference on the raw providers, including the builder's
    // singleton fallback. Only query execution sees the optional cache wrappers.
    cached_query_models: Option<AuthorityModels>,
    query_cache: query_cache::Config,
    default_limit: usize,
    max_image_bytes: usize,
    max_source_bytes: usize,
    fixed_filter: Option<Filter>,
    scope: Option<NativeScopedGenerationSnapshot>,
    allow_activation: bool,
    allow_model_activation: bool,
    update_limits: Option<AuthorityUpdateLimits>,
    query_policy: query::Policy,
}

impl AuthoritySession {
    fn new(
        cx: &Cx,
        root: QualifiedGenerationRoot,
        receipt: Receipt,
        snapshot: impl Into<Arc<NativeGenerationSnapshot>>,
        models: impl Into<AuthorityModels>,
        limits: (usize, usize),
        allow_activation: bool,
    ) -> Result<Self> {
        checkpoint(cx)?;
        let snapshot = snapshot.into();
        let models = models.into();
        receipt.validate()?;
        let retained = snapshot.retained_snapshot();
        let anchors = root.anchor_witnesses();
        let old_anchors = retained.anchor_witnesses();
        let budget = u64::try_from(limits.1)?;
        let image_bytes = retained.manifest().components().iter().try_fold(
            u64::try_from(retained.manifest_bytes().len())?,
            |total, (_, component)| total.checked_add(component.byte_len),
        );
        let tier_name = match receipt.tier {
            EmbedderTierTag::Fast => "fast",
            EmbedderTierTag::Quality => "quality",
        };
        if limits.0 == 0
            || limits.0 > 1_000
            || limits.1 == 0
            || image_bytes.is_none_or(|bytes| bytes > receipt.image_bytes)
            || retained
                .retained_image_bytes()
                .is_none_or(|bytes| bytes > budget)
            || retained.root_id() != receipt.root_id
            || (retained.selected_history_of().is_some() && allow_activation)
            || retained.profile().as_str() != receipt.profile
            || snapshot.authority() != receipt.authority()?
            || snapshot.topology() != receipt.topology()
            || snapshot.metadata().total_documents != receipt.documents
            || snapshot.metadata().embedders.get(tier_name) != Some(&receipt.identity)
            || receipt.quality_identity.as_ref().is_some_and(|quality| {
                snapshot.metadata().embedders.get("quality") != Some(quality)
            })
            || !same_security_object(root.witness(), retained.root_witness())
            || !same_security_object(anchors.lock(), old_anchors.lock())
            || !same_security_object(anchors.authority(), old_anchors.authority())
        {
            return Err(serve_refused("session_selection_mismatch"));
        }
        models.admit(&receipt)?;
        checkpoint(cx)?;
        Ok(Self {
            root,
            receipt,
            snapshot,
            models,
            cached_query_models: None,
            query_cache: query_cache::Config::default(),
            default_limit: limits.0,
            max_image_bytes: limits.1,
            max_source_bytes: MAX_INPUT_BYTES,
            fixed_filter: None,
            scope: None,
            allow_activation,
            allow_model_activation: false,
            update_limits: None,
            query_policy: query::Policy::default(),
        })
    }

    fn with_query_cache(mut self, cx: &Cx, cache: query_cache::Config) -> Result<Self> {
        checkpoint(cx)?;
        let cached = if cache.enabled() {
            Some(AuthorityModels::Semantic(
                cache.wrap(cx, self.models.models()?.clone())?,
            ))
        } else {
            None
        };
        checkpoint(cx)?;
        self.query_cache = cache;
        self.cached_query_models = cached;
        Ok(self)
    }

    fn query_models(&self) -> &AuthorityModels {
        self.cached_query_models.as_ref().unwrap_or(&self.models)
    }

    /// Prepare the next query providers without changing the serving selection.
    /// A quality completion retains the exact warm fast cache; model migration
    /// receives fresh caches even if a provider keeps its display name.
    fn cache_replacement_models(
        &self,
        cx: &Cx,
        models: &Models,
        retain_fast: bool,
    ) -> Result<Option<AuthorityModels>> {
        checkpoint(cx)?;
        if !self.query_cache.enabled() {
            return Ok(None);
        }
        let fast = if retain_fast {
            Arc::clone(&self.query_models().models()?.fast)
        } else {
            self.query_cache
                .wrap_embedder(cx, Arc::clone(&models.fast))?
        };
        let quality = models
            .quality
            .as_ref()
            .map(|model| self.query_cache.wrap_embedder(cx, Arc::clone(model)))
            .transpose()?;
        checkpoint(cx)?;
        Ok(Some(AuthorityModels::Semantic(Models { fast, quality })))
    }

    fn with_updates(mut self, batch_size: usize, max_source_bytes: usize) -> Result<Self> {
        self.require_current_selection()?;
        if batch_size == 0 || batch_size > MAX_DOCUMENTS || max_source_bytes == 0 {
            return Err(serve_refused("invalid_update_limits"));
        }
        self.update_limits = Some(AuthorityUpdateLimits {
            batch_size,
            max_source_bytes,
        });
        Ok(self)
    }

    fn require_current_selection(&self) -> Result<()> {
        if self
            .snapshot
            .retained_snapshot()
            .selected_history_of()
            .is_some()
        {
            return Err(serve_refused("historical_selection_read_only"));
        }
        Ok(())
    }

    #[cfg(all(test, target_os = "linux"))]
    fn with_filter(
        mut self,
        cx: &Cx,
        filter: Option<Filter>,
        max_source_bytes: usize,
    ) -> Result<Self> {
        if max_source_bytes == 0 {
            return Err(serve_refused("invalid_source_budget"));
        }
        let scope = prepare_scope(cx, &self.snapshot, filter.as_ref(), max_source_bytes)?;
        checkpoint(cx)?;
        self.scope = scope;
        self.fixed_filter = filter;
        self.max_source_bytes = max_source_bytes;
        Ok(self)
    }

    fn response(
        &self,
        event: &'static str,
        ok: bool,
        request: Option<u64>,
        id: Option<&str>,
    ) -> serde_json::Value {
        let mut response = serde_json::json!({
            "schema": SCHEMA, "event": event, "ok": ok, "request": request, "id": id,
            "authority": self.snapshot.authority().canonical_bytes().as_slice(),
            "generation": self.receipt.generation, "profile": self.receipt.profile,
            "tier": self.snapshot.tier(),
            "topology": self.receipt.topology_name(),
        });
        annotate_snapshot_retrieval(&mut response, &self.snapshot, None);
        annotate_selection(&mut response, &self.snapshot);
        annotate_scope(
            &mut response,
            self.scope.as_ref().map(NativeScopedGenerationSnapshot::len),
        );
        if self.models.is_lexical() {
            annotate_execution(&mut response, QueryMode::Lexical);
        }
        response
    }

    /// Project capabilities from the admitted selection. This stays infallible
    /// because publication replies use it after the durable commit.
    fn annotate_query_capabilities(&self, response: &mut serde_json::Value) {
        let semantic = !self.models.is_lexical();
        let topology = self.receipt.topology();
        let (default_mode, modes): (&str, &[&str]) = if !semantic {
            ("lexical", &["lexical"])
        } else {
            match topology {
                NativeGenerationTopology::FastOnly => ("fast", &["fast", "lexical"]),
                NativeGenerationTopology::QualityOnly => ("quality", &["quality", "lexical"]),
                NativeGenerationTopology::FullProgressive => {
                    ("full", &["fast", "quality", "full", "lexical"])
                }
                NativeGenerationTopology::PartialQuality { .. } => {
                    ("fast", &["fast", "partial", "lexical"])
                }
            }
        };
        response["query_modes"] = serde_json::json!(modes);
        response["default_mode"] = serde_json::json!(default_mode);
        // A granted policy stays available across model activation, but a
        // successor with only one vector tier cannot execute two-tier tuning.
        let two_tier = semantic && self.receipt.quality_identity.is_some();
        response["query_tuning_enabled"] =
            serde_json::json!(two_tier && self.query_policy.query_overrides_enabled());
        response["progressive_available"] = serde_json::json!(
            semantic
                && (self.receipt.quality_identity.is_some() || self.query_policy.rerank.is_some())
        );
        let incomplete = matches!(
            topology,
            NativeGenerationTopology::FastOnly | NativeGenerationTopology::PartialQuality { .. }
        );
        let completion = semantic && incomplete && self.allow_model_activation;
        response["quality_completion_activation_enabled"] = serde_json::json!(completion);
        response["rollback_activation_enabled"] =
            serde_json::json!(semantic && self.allow_model_activation);
        response["quality_completion_enabled"] =
            serde_json::json!(completion && self.update_limits.is_some());
        response["update_operations"] = if self.update_limits.is_none() {
            serde_json::json!([])
        } else if semantic {
            serde_json::json!(["upsert", "delete"])
        } else {
            serde_json::json!(["delete"])
        };
        response["coverage_transition_enabled"] = serde_json::json!(
            self.update_limits.is_some()
                && matches!(topology, NativeGenerationTopology::PartialQuality { .. })
        );
        response["full_mode_reranker"] = serde_json::json!(
            self.query_policy
                .rerank
                .as_ref()
                .filter(|_| topology == NativeGenerationTopology::FullProgressive)
                .map(|rerank| rerank.model.id())
        );
        response["rerank_modes"] = if self.query_policy.rerank.is_some() {
            serde_json::json!(
                modes
                    .iter()
                    .filter(|mode| **mode != "lexical")
                    .collect::<Vec<_>>()
            )
        } else {
            serde_json::json!([])
        };
    }

    fn failure(
        &self,
        ordinal: u64,
        id: Option<&str>,
        error: &(dyn Error + 'static),
        default_code: &'static str,
    ) -> serde_json::Value {
        let mut response = self.response("failed", false, Some(ordinal), id);
        response["status"] = serde_json::json!("failed");
        response["code"] = serde_json::json!(
            error
                .downcast_ref::<AuthorityServeRefusal>()
                .map_or(default_code, |error| error.0)
        );
        if let Some(SearchError::SearchTimeout {
            elapsed_ms,
            budget_ms,
        }) = error.downcast_ref::<SearchError>()
        {
            response["status"] = serde_json::json!("timed_out");
            response["code"] = serde_json::json!("search_timeout");
            response["elapsed_ms"] = serde_json::json!(elapsed_ms);
            response["budget_ms"] = serde_json::json!(budget_ms);
        }
        // Never forward provider error bodies, model paths, receipt JSON, or
        // unvalidated request IDs into the persistent protocol.
        response
    }

    fn update_failure(
        &self,
        ordinal: u64,
        id: Option<&str>,
        error: &(dyn Error + 'static),
    ) -> serde_json::Value {
        let mut response = self.failure(ordinal, id, error, "update_refused");
        response["publication"] = serde_json::json!("not_committed");
        response["serving"] = serde_json::json!("not_activated");
        if let Some(failure) = publication_failure(error) {
            // This is the private publisher outcome, not provider/request text.
            // Keep the retained serving authority separate from the candidate.
            response["code"] = serde_json::json!("update_publication_failed");
            response["publication"] = failure["publication"].clone();
            response["serving"] = failure["serving"].clone();
            response["candidate_authority"] = failure["authority"].clone();
            if let Some(receipt) = failure.get("receipt") {
                response["receipt"] = receipt.clone();
            }
            if let Some(attempt) = failure.get("attempt") {
                response["attempt"] = attempt.clone();
            }
        }
        response
    }

    async fn query(
        &self,
        cx: &Cx,
        request: &AuthoritySearchRequest,
        ordinal: u64,
        output: &mut impl Write,
    ) -> Result<()> {
        self.query_with_policy(cx, request, ordinal, output, &self.query_policy)
            .await
    }

    async fn query_with_policy(
        &self,
        cx: &Cx,
        request: &AuthoritySearchRequest,
        ordinal: u64,
        output: &mut impl Write,
        policy: &query::Policy,
    ) -> Result<()> {
        checkpoint(cx)?;
        super::serve::validate_id(request.id.as_deref())
            .map_err(|_| serve_refused("invalid_request_id"))?;
        validate_query(&request.query).map_err(|_| serve_refused("invalid_query"))?;
        let limit = request.limit.unwrap_or(self.default_limit);
        if limit == 0 || limit > 1_000 {
            return Err(serve_refused("invalid_limit"));
        }
        let mode = self.models.query_mode(&self.receipt, request.mode)?;
        // Validate before any provider or source work. An override can only
        // shorten a configured server budget, never disable or extend it.
        policy
            .effective_ms(request.timeout_ms)
            .map_err(|_| serve_refused("invalid_timeout"))?;
        let deadline = policy.start(cx, request.timeout_ms)?;
        if mode != QueryMode::Lexical {
            // Preserve the protocol's typed admission refusal before expiry;
            // the outer boundary still rejects late synchronous admission.
            query::within(cx, deadline.as_ref(), async {
                Ok(self.models.admit_query(&self.receipt, mode))
            })
            .await??;
        }
        if let Some(filter) = &request.filter {
            filter
                .validate()
                .map_err(|_| serve_refused("invalid_filter"))?;
        }
        // Narrow the owner's frozen membership; never substitute a request
        // scope for it. Without a fixed filter, only filtered requests export
        // bounded source. No request can mutate the session's retained scope.
        let narrowed = query::within(cx, deadline.as_ref(), async {
            Ok(match (self.scope.as_ref(), request.filter.as_ref()) {
                (Some(scope), Some(filter)) => {
                    Some(scope.narrow(cx, |document| Ok(filter.matches(document)))?)
                }
                (None, Some(filter)) => {
                    prepare_scope(cx, &self.snapshot, Some(filter), self.max_source_bytes)?
                }
                _ => None,
            })
        })
        .await?;
        let scope = narrowed.as_ref().or(self.scope.as_ref());
        // NativeGenerationSnapshot independently checks the producer before
        // inference and the actual bound output afterward, including zero hits.
        query_selected(
            cx,
            &self.snapshot,
            scope,
            self.query_models(),
            QueryPlan {
                text: &request.query,
                limit,
                mode,
                stream: request.stream,
                deadline: deadline.as_ref(),
                policy: Some(policy),
                max_source_bytes: self.max_source_bytes,
            },
            |phase, results| {
                let mut response =
                    self.response("results", true, Some(ordinal), request.id.as_deref());
                response["results"] = serde_json::json!(results);
                response["mode"] = serde_json::json!(mode.as_str());
                response["phase"] = serde_json::json!(phase);
                annotate_snapshot_retrieval(&mut response, &self.snapshot, Some(mode));
                annotate_execution(&mut response, mode);
                query_controls::annotate(policy, mode, &mut response);
                annotate_scope(
                    &mut response,
                    scope.map(NativeScopedGenerationSnapshot::len),
                );
                emit(output, &response).map_err(|_| serve_refused("result_delivery_failed"))
            },
        )
        .await?;
        checkpoint(cx)
    }

    fn fetch(&self, cx: &Cx, request: &AuthorityFetchRequest, ordinal: u64) -> Result<Vec<u8>> {
        checkpoint(cx)?;
        super::serve::validate_id(request.id.as_deref())
            .map_err(|_| serve_refused("invalid_request_id"))?;
        if request.op != "fetch" {
            return Err(serve_refused("invalid_fetch_request"));
        }
        let expected = AuthorityRefV1::from_canonical_bytes(&request.expected_authority)
            .map_err(|_| serve_refused("invalid_expected_authority"))?;
        // Artifact identity alone is insufficient: rollback can select the same
        // component images under a different authority. Fence every source read
        // before looking up a document or evaluating its source predicate.
        if expected != self.snapshot.authority() {
            return Err(serve_refused("stale_expected_authority"));
        }
        source::validate_windows(&request.documents)
            .map_err(|_| serve_refused("invalid_fetch_windows"))?;
        if let Some(filter) = &request.filter {
            filter
                .validate()
                .map_err(|_| serve_refused("invalid_filter"))?;
        }
        let mut response = self.response("terminal", true, Some(ordinal), request.id.as_deref());
        response["operation"] = serde_json::json!("fetch");
        response["status"] = serde_json::json!("complete");
        response["partial_results"] = serde_json::json!(false);
        response["seq"] = serde_json::json!(0);
        response["source"] = serde_json::json!("retained_snapshot");
        if self.scope.is_some() || request.filter.is_some() {
            // A selective source lookup does not enumerate the entire request
            // scope, so do not label a window count as global eligibility.
            response["scope"] = serde_json::json!({ "filtered": true });
        }
        if let Some(scope) = &self.scope {
            // The fixed membership and its source documents were prepared
            // with this exact retained authority. Excluded IDs remain
            // unavailable without reading their fields or checking their offsets.
            source::render_documents(
                cx,
                &request.documents,
                request.filter.as_ref(),
                None,
                |id| scope.document(id),
                &response,
            )
        } else {
            // Read only requested live IDs, once per distinct document. Preserve
            // window order and duplicates in the borrowed renderer, not by
            // duplicating complete source allocations or charging them twice.
            let ids = request
                .documents
                .iter()
                .map(source::DocumentRequest::doc_id)
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect::<Vec<_>>();
            let documents =
                self.snapshot
                    .source_documents_by_ids(cx, &ids, self.max_source_bytes)?;
            source::render_documents(
                cx,
                &request.documents,
                request.filter.as_ref(),
                None,
                |id| {
                    documents
                        .iter()
                        .flatten()
                        .find(|document| document.id == id)
                },
                &response,
            )
        }
    }

    async fn update(
        &mut self,
        cx: &Cx,
        request: AuthorityUpdateRequest,
    ) -> Result<serde_json::Value> {
        checkpoint(cx)?;
        self.require_current_selection()?;
        let limits = self
            .update_limits
            .ok_or_else(|| serve_refused("updates_disabled"))?;
        super::serve::validate_id(request.id.as_deref())
            .map_err(|_| serve_refused("invalid_request_id"))?;
        if request.op != "update" {
            return Err(serve_refused("invalid_update_request"));
        }
        for path in [&request.work_dir, &request.new_receipt] {
            if !path.is_absolute()
                || path
                    .to_str()
                    .is_none_or(|text| text.len() > 4096 || text.contains('\0'))
            {
                return Err(serve_refused("invalid_update_request"));
            }
        }
        let expected = AuthorityRefV1::from_canonical_bytes(&request.expected_authority)
            .map_err(|_| serve_refused("invalid_expected_authority"))?;
        if expected != self.snapshot.authority() {
            return Err(serve_refused("stale_expected_authority"));
        }
        let (edits, replace_source) = match (request.changes, request.documents) {
            (Some(changes), None) => {
                if changes.len() > MAX_AUTHORITY_MUTATIONS {
                    return Err(serve_refused("update_mutation_limit"));
                }
                (
                    mutations::from_mutations(changes)
                        .map_err(|_| serve_refused("invalid_update_mutations"))?,
                    false,
                )
            }
            (None, Some(documents)) => {
                if documents.len() > MAX_AUTHORITY_MUTATIONS {
                    return Err(serve_refused("update_mutation_limit"));
                }
                let mut ids = BTreeSet::new();
                let mut edits = mutations::Edits::new();
                for document in documents {
                    checkpoint(cx)?;
                    let document = document
                        .into_document(&mut ids)
                        .map_err(|_| serve_refused("invalid_update_documents"))?;
                    edits.insert(document.id.clone(), Some(document));
                }
                (edits, true)
            }
            _ => return Err(serve_refused("invalid_update_input")),
        };
        if self.models.is_lexical() && edits.values().any(Option::is_some) {
            return Err(serve_refused("lexical_updates_require_deletions"));
        }
        // A warm reader can intentionally outlive the head. Confirm that it is
        // still the exact writable base without adopting any refreshed pair.
        // The opener also refuses an unresolved previous publication attempt.
        let current = self
            .receipt
            .open_on_root(cx, &self.root, self.max_image_bytes)
            .map_err(|error| {
                if matches!(error, SearchError::Cancelled { .. }) {
                    Box::new(error) as Box<dyn Error + Send + Sync>
                } else {
                    serve_refused("update_base_not_current")
                }
            })?;
        if current.retained_snapshot().selected_history_of().is_some()
            || current.retained_snapshot().authority_pair()
                != self.snapshot.retained_snapshot().authority_pair()
        {
            return Err(serve_refused("update_base_changed"));
        }
        drop(current);
        let prepared = prepare_authority_update(
            cx,
            &self.receipt,
            &self.snapshot,
            AuthorityUpdateSpec {
                work: request.work_dir,
                receipt: request.new_receipt,
                source: CommitRange {
                    low: request.source_low,
                    high: request.source_high,
                },
                limits,
                max_image_bytes: self.max_image_bytes,
                replace_source,
                allow_coverage_transition: request.allow_coverage_transition,
            },
            || Ok(edits),
        )?;
        // Prepare the entire serving provider selection before any publication.
        // A partial-to-fast transition retires both quality handles while
        // preserving the exact warm fast cache. Other transitions keep both
        // independently admitted providers and their existing query caches.
        let successor_models = if !self.models.is_lexical()
            && prepared.spec.allow_coverage_transition
            && prepared
                .quality_document_ids
                .as_ref()
                .is_some_and(Vec::is_empty)
        {
            Some((
                self.models.primary_only()?,
                self.cached_query_models
                    .as_ref()
                    .map(AuthorityModels::primary_only)
                    .transpose()?,
            ))
        } else {
            None
        };
        let document_count = prepared.document_count;
        let edit_count = prepared.edits.len();
        let receipt_path = prepared.spec.receipt.clone();
        let published = Box::pin(build_and_publish_update(
            cx,
            &self.root,
            &self.receipt,
            &self.snapshot,
            prepared,
            match &self.models {
                AuthorityModels::Semantic(models) => Some(models),
                AuthorityModels::Lexical => None,
            },
            self.fixed_filter
                .as_ref()
                .map(|filter| (filter, self.max_source_bytes)),
        ))
        .await?;
        // This is the exact admitted result returned by publication. Do not
        // reopen the head, revalidate mutable paths, or checkpoint after commit.
        // The request loop owns the reader, scope and providers until terminal
        // acknowledgement; no query can observe a mixed selection.
        self.receipt = published.receipt;
        self.snapshot = published.snapshot;
        self.scope = published.scope;
        if let Some((models, cached_query_models)) = successor_models {
            self.models = models;
            self.cached_query_models = cached_query_models;
        }
        let mut response = self.response("updated", true, None, request.id.as_deref());
        response["publication"] = serde_json::json!("committed");
        response["serving"] = serde_json::json!("activated");
        response["previous_authority"] = serde_json::json!(expected.canonical_bytes().as_slice());
        response["receipt"] = serde_json::json!(receipt_path);
        response["selection"] = serde_json::json!(self.receipt);
        response["documents"] = serde_json::json!(document_count);
        response["edited_ids"] = serde_json::json!(edit_count);
        self.annotate_query_capabilities(&mut response);
        Ok(response)
    }

    fn activate(&mut self, cx: &Cx, request: &AuthorityActivateRequest) -> Result<()> {
        checkpoint(cx)?;
        self.require_current_selection()?;
        if !self.allow_activation {
            return Err(serve_refused("activation_disabled"));
        }
        super::serve::validate_id(request.id.as_deref())
            .map_err(|_| serve_refused("invalid_request_id"))?;
        if request.op != "activate" || !request.receipt.is_absolute() {
            return Err(serve_refused("invalid_activation_request"));
        }
        let expected = AuthorityRefV1::from_canonical_bytes(&request.expected_authority)
            .map_err(|_| serve_refused("invalid_expected_authority"))?;
        if expected != self.snapshot.authority() {
            return Err(serve_refused("stale_expected_authority"));
        }
        let candidate = Receipt::read(&request.receipt)
            .map_err(|_| serve_refused("invalid_activation_receipt"))?;
        if candidate.root != self.receipt.root
            || candidate.root_id != self.receipt.root_id
            || candidate.profile != self.receipt.profile
            || !candidate.same_topology(&self.receipt)
        {
            return Err(serve_refused("activation_root_or_tier_mismatch"));
        }
        if candidate.authority()?.sequence <= self.snapshot.authority().sequence {
            return Err(serve_refused("activation_not_newer"));
        }
        let same_quality = match (&candidate.quality_identity, &self.receipt.quality_identity) {
            (Some(first), Some(second)) => same_query_contract(first, second),
            (None, None) => true,
            _ => false,
        };
        if !self.models.is_lexical()
            && (!same_query_contract(&candidate.identity, &self.receipt.identity) || !same_quality)
        {
            return Err(serve_refused("activation_producer_mismatch"));
        }
        self.models.admit(&candidate)?;
        checkpoint(cx)?;
        // The receipt selects an authority on the original qualified physical
        // root. Never reopen the candidate's root pathname or adopt a copy.
        let snapshot = Arc::new(
            candidate
                .open_on_root(cx, &self.root, self.max_image_bytes)
                .map_err(|_| serve_refused("activation_admission_failed"))?,
        );
        self.models.admit(&candidate)?;
        // Re-evaluate the fixed policy against the new retained source before
        // installing any part of the selection. A budget or source failure
        // leaves both the old reader and its old membership intact.
        let scope = prepare_scope(
            cx,
            &snapshot,
            self.fixed_filter.as_ref(),
            self.max_source_bytes,
        );
        checkpoint(cx)?;
        let scope = scope.map_err(|_| serve_refused("activation_scope_failed"))?;
        checkpoint(cx)?;
        // All fallible work is complete. The request loop owns both fields and
        // cannot serve a query between these assignments.
        self.snapshot = snapshot;
        self.scope = scope;
        self.receipt = candidate;
        Ok(())
    }
}

fn emit_authority_response(output: &mut impl Write, response: &serde_json::Value) -> Result<()> {
    emit(output, response).map_err(|error| {
        if response.get("publication").is_none() {
            return error;
        }
        // A broken output channel ends the session. Preserve the known effect
        // instead of replacing committed/unknown with an ordinary I/O failure.
        let mut payload = response.clone();
        payload["ok"] = serde_json::json!(false);
        payload["event"] = serde_json::json!("publication");
        payload["reason"] = serde_json::json!("result_delivery_failed");
        Box::new(PublicationFailure(payload)) as Box<dyn Error + Send + Sync>
    })
}

async fn serve_session(
    cx: &Cx,
    session: &mut AuthoritySession,
    input: &mut impl BufRead,
    output: &mut impl Write,
) -> Result<()> {
    checkpoint(cx)?;
    session.models.admit(&session.receipt)?;
    let mut ready = session.response("ready", true, None, None);
    ready["documents"] = serde_json::json!(session.receipt.documents);
    ready["activation_enabled"] = serde_json::json!(session.allow_activation);
    ready["model_activation_enabled"] = serde_json::json!(session.allow_model_activation);
    session.annotate_query_capabilities(&mut ready);
    ready["updates_enabled"] = serde_json::json!(session.update_limits.is_some());
    ready["fetch_enabled"] = serde_json::json!(true);
    ready["max_fetch_documents"] = serde_json::json!(source::MAX_DOCUMENTS);
    ready["max_fetch_content_bytes"] = serde_json::json!(source::MAX_CONTENT_BYTES);
    ready["max_fetch_response_bytes"] = serde_json::json!(source::MAX_RESPONSE_BYTES);
    if let Some(limits) = session.update_limits {
        ready["max_mutations"] = serde_json::json!(MAX_AUTHORITY_MUTATIONS);
        ready["update_batch_size"] = serde_json::json!(limits.batch_size);
        ready["max_source_bytes"] = serde_json::json!(limits.max_source_bytes);
    }
    ready["default_limit"] = serde_json::json!(session.default_limit);
    ready["maximum_timeout_ms"] = serde_json::json!(session.query_policy.maximum_ms());
    ready["query_cache_entries"] = serde_json::json!(session.query_cache.entries());
    ready["rerank_window"] = serde_json::json!(
        session
            .query_policy
            .rerank
            .as_ref()
            .map(|rerank| rerank.window)
    );
    let policy_mode = session.receipt.warm_model_mode(session.models.is_lexical());
    query_controls::annotate(&session.query_policy, policy_mode, &mut ready);
    ready["max_source_bytes"] = serde_json::json!(session.max_source_bytes);
    ready["max_request_bytes"] = serde_json::json!(super::serve::MAX_REQUEST_BYTES);
    emit(output, &ready)?;
    let mut record = Vec::new();
    let mut ordinal = 0_u64;
    while super::serve::read_request(cx, input, &mut record)? {
        ordinal = ordinal
            .checked_add(1)
            .ok_or_else(|| serve_refused("request_ordinal_exhausted"))?;
        let Ok(request) = serde_json::from_slice::<AuthorityRequest>(record.trim_ascii()) else {
            emit(
                output,
                &session.failure(
                    ordinal,
                    None,
                    serve_refused("invalid_request").as_ref(),
                    "invalid_request",
                ),
            )?;
            continue;
        };
        let (id, result, is_update) = match request {
            AuthorityRequest::Search(request) => {
                let id = request
                    .id
                    .clone()
                    .filter(|id| super::serve::validate_id(Some(id)).is_ok());
                let result = session
                    .query(cx, &request, ordinal, output)
                    .await
                    .map(|()| None);
                (id, result, false)
            }
            AuthorityRequest::TunedSearch(request) => {
                let id = request
                    .request
                    .id
                    .clone()
                    .filter(|id| super::serve::validate_id(Some(id)).is_ok());
                let result = query_controls::execute(session, cx, &request, ordinal, output)
                    .await
                    .map(|()| None);
                (id, result, false)
            }
            AuthorityRequest::ModelActivation(request) => {
                let id = request
                    .id
                    .clone()
                    .filter(|id| super::serve::validate_id(Some(id)).is_ok());
                let previous = session.snapshot.authority();
                let completes_quality = request.completes_quality();
                let restores_rollback = request.restores_rollback();
                let result = session.activate_model(cx, &request).map(|activation| {
                    let mut response = session.response(
                        if completes_quality {
                            "quality_completion_activated"
                        } else if restores_rollback {
                            "rollback_activated"
                        } else {
                            "model_activated"
                        },
                        true,
                        Some(ordinal),
                        id.as_deref(),
                    );
                    response["operation"] = serde_json::json!(request.operation());
                    response["serving"] = serde_json::json!("activated");
                    response["previous_authority"] =
                        serde_json::json!(previous.canonical_bytes().as_slice());
                    response["documents"] = serde_json::json!(session.receipt.documents);
                    response["models_loaded"] = serde_json::json!(activation.models_loaded);
                    if completes_quality {
                        response["fast_model_retained"] = serde_json::json!(true);
                    }
                    if restores_rollback {
                        response["primary_model_retained"] =
                            serde_json::json!(activation.primary_retained);
                        response["quality_model_retained"] =
                            serde_json::json!(activation.quality_retained);
                    }
                    session.annotate_query_capabilities(&mut response);
                    Some(response)
                });
                (id, result, false)
            }
            AuthorityRequest::Activate(request) => {
                let id = request
                    .id
                    .clone()
                    .filter(|id| super::serve::validate_id(Some(id)).is_ok());
                let previous = session.snapshot.authority();
                let result = session.activate(cx, &request).map(|()| {
                    let mut response =
                        session.response("activated", true, Some(ordinal), id.as_deref());
                    response["previous_authority"] =
                        serde_json::json!(previous.canonical_bytes().as_slice());
                    response["documents"] = serde_json::json!(session.receipt.documents);
                    Some(response)
                });
                (id, result, false)
            }
            AuthorityRequest::CompleteQuality(request) => {
                let id = request
                    .id
                    .clone()
                    .filter(|id| super::serve::validate_id(Some(id)).is_ok());
                let result =
                    Box::pin(session.complete_quality(cx, request))
                        .await
                        .map(|mut response| {
                            response["request"] = serde_json::json!(ordinal);
                            Some(response)
                        });
                (id, result, true)
            }
            AuthorityRequest::Update(request) => {
                let id = request
                    .id
                    .clone()
                    .filter(|id| super::serve::validate_id(Some(id)).is_ok());
                let result = Box::pin(session.update(cx, request))
                    .await
                    .map(|mut response| {
                        response["request"] = serde_json::json!(ordinal);
                        Some(response)
                    });
                (id, result, true)
            }
            AuthorityRequest::Fetch(request) => {
                let id = request
                    .id
                    .as_deref()
                    .filter(|id| super::serve::validate_id(Some(id)).is_ok());
                let result = session.fetch(cx, &request, ordinal);
                checkpoint(cx)?;
                match result {
                    Ok(bytes) => {
                        // The complete authority envelope and borrowed source
                        // windows already fit the encoded response budget. A
                        // partial write ends serving without a second frame.
                        output.write_all(&bytes)?;
                        output.flush()?;
                    }
                    Err(error) => {
                        if error
                            .downcast_ref::<SearchError>()
                            .is_some_and(|error| matches!(error, SearchError::Cancelled { .. }))
                        {
                            return Err(error);
                        }
                        let mut response =
                            session.failure(ordinal, id, error.as_ref(), "fetch_refused");
                        response["operation"] = serde_json::json!("fetch");
                        response["partial_results"] = serde_json::json!(false);
                        emit(output, &response)?;
                    }
                }
                continue;
            }
        };
        // Writer requests may already have committed, or returned a typed
        // uncertain outcome. Neither can be erased by a late cancellation.
        if !is_update {
            checkpoint(cx)?;
        }
        match result {
            Ok(Some(response)) => emit_authority_response(output, &response)?,
            Ok(None) => {}
            Err(error) => {
                if error
                    .downcast_ref::<SearchError>()
                    .is_some_and(|error| matches!(error, SearchError::Cancelled { .. }))
                    || error
                        .downcast_ref::<AuthorityServeRefusal>()
                        .is_some_and(|error| error.0 == "result_delivery_failed")
                {
                    return Err(error);
                }
                let response = if is_update {
                    session.update_failure(ordinal, id.as_deref(), error.as_ref())
                } else {
                    session.failure(
                        ordinal,
                        id.as_deref(),
                        error.as_ref(),
                        "query_or_activation_refused",
                    )
                };
                emit_authority_response(output, &response)?;
            }
        }
    }
    Ok(())
}

async fn serve(
    cx: &Cx,
    options: &Options,
    output: &mut impl Write,
    pool: Option<BlockingPoolHandle>,
) -> Result<()> {
    let receipt = Receipt::read(&options.receipt)?;
    let model_mode = receipt.warm_model_mode(options.lexical_only);
    query_controls::validate_startup(options, model_mode)?;
    options.quality.validate_usage(
        receipt.tier == EmbedderTierTag::Quality || receipt.quality_identity.is_some(),
    )?;
    let (root, snapshot) = open_read_selection(
        cx,
        &receipt,
        options.current_receipt.as_deref(),
        options.max_image_bytes,
    )?;
    let scope = prepare_scope(
        cx,
        &snapshot,
        options.filter.as_ref(),
        options.max_source_bytes,
    )?;
    // Complete image and source-scope admission precede model loading. Both
    // producers and retained images remain warm until explicit activation/exit.
    let loaded = if options.lexical_only {
        AuthorityModels::Lexical
    } else {
        load_authority_models(cx, options, model_mode, pool)?.into()
    };
    let mut session = AuthoritySession::new(
        cx,
        root,
        receipt,
        snapshot,
        loaded,
        (options.limit, options.max_image_bytes),
        options.allow_activation,
    )?
    .with_query_cache(cx, options.query_cache)?;
    if options.allow_updates {
        session = session.with_updates(options.batch_size, options.max_source_bytes)?;
    }
    if options.allow_model_activation {
        // A partial session may explicitly adopt a completed quality tier.
        // Ordinary model activation keeps its own topology guard, and partial
        // updates preserve membership independently of this activation grant.
        session.require_current_selection()?;
        session.models.models()?;
        session.allow_model_activation = true;
    }
    session.scope = scope;
    session.fixed_filter = options.filter.clone();
    session.max_source_bytes = options.max_source_bytes;
    session.query_policy = query_controls::load_policy(cx, options)?;
    serve_session(cx, &mut session, &mut io::stdin().lock(), output).await
}

fn reconciliation_report(
    receipt: &Receipt,
    permit: &AttemptPermitV1,
    outcome: &ReconcileOutcomeV1,
) -> serde_json::Value {
    let (publication, reconciliation, serving, resolved) = match outcome {
        ReconcileOutcomeV1::Committed { .. } => ("committed", "committed", "not_activated", true),
        ReconcileOutcomeV1::NotCommitted => {
            ("not_committed", "not_committed", "not_activated", true)
        }
        ReconcileOutcomeV1::StillUnknown(_) => ("unknown", "still_unknown", "not_activated", false),
        ReconcileOutcomeV1::Fork { .. } => ("unknown", "fork", "not_activated", false),
        ReconcileOutcomeV1::RepairRequired(_) => {
            ("unknown", "repair_required", "not_activated", false)
        }
        ReconcileOutcomeV1::CommittedThenSuperseded { .. } => {
            ("committed", "committed_then_superseded", "superseded", true)
        }
    };
    let mut report = serde_json::json!({
        "schema": SCHEMA, "ok": resolved, "event": "recovered",
        "publication": publication, "reconciliation": reconciliation, "serving": serving,
        "root": receipt.root, "root_id": receipt.root_id,
        "authority": receipt.authority, "attempt": attempt_report(permit),
    });
    match outcome {
        ReconcileOutcomeV1::Fork { observed } => {
            report["observed_authority"] =
                serde_json::json!(observed.authority.canonical_bytes().as_slice());
        }
        ReconcileOutcomeV1::RepairRequired(error) => {
            report["reason"] = serde_json::json!(error.to_string());
        }
        ReconcileOutcomeV1::CommittedThenSuperseded { head } => {
            report["current_authority"] =
                serde_json::json!(head.authority.canonical_bytes().as_slice());
        }
        ReconcileOutcomeV1::StillUnknown(current) => {
            report["attempt"] = attempt_report(current);
        }
        ReconcileOutcomeV1::Committed { .. } | ReconcileOutcomeV1::NotCommitted => {}
    }
    report
}

fn emit_recovery(output: &mut impl Write, mut report: serde_json::Value) -> Result<()> {
    if report["ok"] != true {
        return Err(Box::new(PublicationFailure(report)));
    }
    emit(output, &report).map_err(|_| {
        report["ok"] = serde_json::json!(false);
        report["reason"] = serde_json::json!("result_delivery_failed");
        Box::new(PublicationFailure(report)) as Box<dyn Error + Send + Sync>
    })
}

fn recover(cx: &Cx, options: &Options, output: &mut impl Write) -> Result<()> {
    let receipt = Receipt::read(&options.receipt)?;
    let permit = receipt.recovery_attempt()?;
    checkpoint(cx)?;
    let root = admit_root(&receipt.root)?;
    let writer = WriterIdentityV1::for_current_process()?;
    let publisher = root.authority_publisher(receipt.root_id, writer.writer_id, PROFILE)?;
    checkpoint(cx)?;
    // Reconcile the original exact attempt. Never publish, infer a new attempt,
    // or load models here. Reader admission is separate and remains bounded.
    let outcome = publisher.reconcile(&permit, None).map_err(|error| {
        publication_error(
            &receipt,
            "unknown",
            "not_activated",
            &error.to_string(),
            Some(&permit),
        )
    })?;
    let mut report = reconciliation_report(&receipt, &permit, &outcome);
    if matches!(outcome, ReconcileOutcomeV1::Committed { .. }) {
        match receipt.open(cx, options.max_image_bytes) {
            Ok(snapshot) => {
                report["serving"] = serde_json::json!("activated");
                annotate_snapshot_retrieval(&mut report, &snapshot, None);
            }
            Err(error) => {
                report["ok"] = serde_json::json!(false);
                report["reason"] = serde_json::json!("snapshot_activation_deferred_or_refused");
                report["detail"] = serde_json::json!(error.to_string());
            }
        }
    }
    emit_recovery(output, report)
}

pub fn run(args: Vec<String>) -> Result<()> {
    let Some(options) = Options::parse(args)? else {
        io::stdout().lock().write_all(HELP.as_bytes())?;
        return Ok(());
    };
    if !cfg!(target_os = "linux") {
        return Err(bad(
            "authority commands require the qualified Linux root provider",
        ));
    }
    let runtime = RuntimeBuilder::current_thread()
        .blocking_threads(0, 2)
        .build()?;
    let pool = runtime.blocking_handle();
    runtime.block_on(async move {
        let cx = Cx::current().ok_or_else(|| bad("runtime did not install a root context"))?;
        let cx = execution_context(&cx, pool.clone())?;
        let mut output = io::stdout().lock();
        match options.command {
            Command::Index => Box::pin(index(&cx, &options, &mut output, pool)).await,
            Command::CompleteQuality => {
                Box::pin(quality_completion::run(&cx, &options, &mut output, pool)).await
            }
            Command::CompleteFast => {
                Box::pin(fast_completion::run(&cx, &options, &mut output, pool)).await
            }
            Command::Rebuild => Box::pin(rebuild(&cx, &options, &mut output, pool)).await,
            Command::Update => Box::pin(update_generation(&cx, &options, &mut output, pool)).await,
            Command::Repair => Box::pin(repair::run(&cx, &options, &mut output, pool)).await,
            Command::Search => Box::pin(search(&cx, &options, &mut output, pool)).await,
            Command::Fetch => fetch(&cx, &options, &mut output),
            Command::Export => export(&cx, &options, &mut output),
            Command::Serve => Box::pin(serve(&cx, &options, &mut output, pool)).await,
            Command::Recover => recover(&cx, &options, &mut output),
            Command::Rollback => rollback(&cx, &options, &mut output),
        }
    })
}

#[cfg(test)]
mod export_tests {
    use super::*;

    #[test]
    fn export_is_model_free_and_rejects_search_and_write_options() {
        let args = ["authority-export", "--receipt", "selected.json"];
        assert!(is_command(args[0]));
        assert_eq!(
            Options::parse(args.map(str::to_owned))
                .unwrap()
                .unwrap()
                .command,
            Command::Export
        );
        for extra in [
            ["--filter", "{}"],
            ["--model-dir", "models"],
            ["--quality-backend", "native-f32"],
            ["--work-dir", "candidate"],
            ["--doc-id", "one"],
        ] {
            assert!(Options::parse(args.into_iter().chain(extra).map(str::to_owned)).is_err());
        }
    }

    #[test]
    fn export_validates_even_the_final_record_before_delivering_reindexable_jsonl() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let documents = vec![
                IndexableDocument::new("one", "first\nsecond").with_metadata("language", "日本語"),
                IndexableDocument::new("two", "last"),
            ];
            let mut output = Vec::new();
            write_export(&cx, &documents, MAX_INPUT_BYTES, &mut output).unwrap();
            let expected = output.len();
            let roundtrip = read_documents(&mut std::io::Cursor::new(&output)).unwrap();
            assert_eq!(
                serde_json::to_value(&roundtrip).unwrap(),
                serde_json::to_value(&documents).unwrap()
            );
            output.clear();
            assert!(write_export(&cx, &documents, expected - 1, &mut output).is_err());
            assert!(output.is_empty());
            let mut duplicate = documents.clone();
            duplicate[1].id.clone_from(&documents[0].id);
            assert!(write_export(&cx, &duplicate, MAX_INPUT_BYTES, &mut output).is_err());
            assert!(output.is_empty());
            write_export(&cx, &[], 0, &mut output).unwrap();
            assert!(output.is_empty());
        });
    }
}

#[cfg(test)]
#[path = "generation_tests.rs"]
mod tests;
