# Native search with revocable document visibility

With the `quill` feature, an admitted `Arc<NativeGenerationSnapshot>` can build
a `NativeVisibilityScope`. The host supplies the document IDs the principal may
read, an opaque revision identifying those rights and that membership, and a
fallible provider of the current revision. The scope checks the revision before
work and immediately before delivering results or retained source. A changed or
unavailable revision fails the operation.

The public types are exported from `frankensearch::native_ann::builder`:

- `NativeVisibilityRevision`
- `NativeVisibilityRevisionProvider`
- `NativeVisibilityScope`
- `NativeVisibilitySearch`
- `NativeVisibilityCursor`
- `NativeVisibilityPage`
- `NativeVisibilityPageOptions`
- `NativeShardedVisibilityScope`
- `NativeShardedVisibilitySearch`

## Build the readable corpus

```rust,no_run
use std::collections::BTreeSet;
use std::sync::Arc;

use frankensearch::{Cx, ScoredResult, SearchResult};
use frankensearch::native_ann::NativeGenerationSnapshot;
use frankensearch::native_ann::builder::{
    NativeVisibilityRevision, NativeVisibilityRevisionProvider,
};

async fn search_readable_documents(
    snapshot: &Arc<NativeGenerationSnapshot>,
    cx: &Cx,
    readable_ids: &BTreeSet<String>,
    authorized_revision: NativeVisibilityRevision,
    current_rights: Arc<dyn NativeVisibilityRevisionProvider>,
    query: &str,
) -> SearchResult<Vec<ScoredResult>> {
    let scope = snapshot.visibility_scope(
        cx,
        readable_ids,
        authorized_revision,
        current_rights,
        8 * 1024 * 1024,
    ).await?;
    scope.search_lexical_text(cx, query, 20).await
}
```

The host must derive `readable_ids` from its authorization policy. Constructing
a revision with `NativeVisibilityRevision::new([u8; 32])` does not authenticate
those IDs. The revision must bind the principal, current rights, and selected
membership; the provider must change it when any relevant authorization changes
and return an error if it cannot establish current rights. Checking only the
generation number or returning a constant revision does not provide revocation.

Selection happens before source hydration. The byte limit covers the selected
documents' serialized stored fields, including IDs, titles, content, and
metadata. Hidden bodies do not consume it. Missing or deleted selected IDs add
no document. The limit is not a bound on total private-index memory.

The constructor builds a private in-memory Quill index and pins its reader.
It orders readable documents by the FSVI hash of the document ID, then by
the full ID on a collision. This matches an independent native build of the
readable corpus, including ties at the result limit. Excluded rows contribute
neither ordinals nor BM25 statistics. Reuse a scope while its authorization
revision stays current. Construct a new scope when membership or rights
change.

## Query and deliver guarded phases

`search_tier_progressive` selects a fast-only or quality-only hybrid query.
`search_progressive_with_quality` independently retrieves both complete tiers.
`search_progressive_with_partial_quality` explicitly selects the existing
partial-quality contract. These factories accept an optional caller-owned
blocking pool and return a lazy `NativeVisibilitySearch`.

Call `next_phase().await` to deliver progressive results, or `collect().await`
to require the final successful page. `with_reranker` supplies only retained
readable source text to the reranker. `with_explanations` and
`with_candidate_multiplier` configure the existing native phase engine before
execution. No model inference starts until the stream is polled.

Both vector tiers use an exact view of the already admitted FSVI owners.
Membership is tested before computing each vector score, and excluded documents
never enter candidate normalization, fusion, or reranking. Successful phase
counts describe the actual readable candidate pools. Returned `ScoredResult`
values have no physical vector `index`; original full-corpus row positions are
not part of this API's output.

Every phase checks current rights before work and after result preparation,
including when inference or reranking fails. Stale rights, unavailable rights,
caller cancellation, and query failures release no fallback page. Dropping a
polled, pending phase leaves the stream terminal. A previously delivered page
cannot be retracted; the host is responsible for its subsequent use.

Authorization lookups are cancellation-aware even when the provider itself
does not poll `Cx`. Provider error messages are replaced with a bounded
unavailable-revision error. Cancellation from the caller's `Cx` remains a
cancellation. Synchronous work cannot be preempted; construction and queries
still need an appropriate execution lane.

## Revocable pagination, explanations, and sharded inventories

`NativeVisibilityScope` also exposes:

- `NativeGenerationSnapshot::visibility_scope_by_doc_id`: filters live document IDs
  under a checked revision before hydrating any source body.
- `eligible_count()`: exact number of deduplicated live documents readable in this scope.
- `explain_lexical_document(cx, query, doc_id)`: explains BM25 term contributions
  strictly against the scope's private eligible-only lexical publication; hidden
  and missing document IDs both return `Ok(None)`.
- `search_lexical_page`, `search_tier_page`, `search_progressive_with_quality_page`,
  and `search_progressive_with_partial_quality_page`: return a `NativeVisibilityPage`
  containing `results` (`index == None`), exact eligible `total_count`, `offset`,
  and an optional opaque `NativeVisibilityCursor`.

`NativeVisibilityCursor` stores no document IDs, scores, or physical row
coordinates. It cryptographically binds the snapshot generation, authorization
revision, scope membership, and query specification (lane, query text, producer
fingerprints, reranker, explanation flag, and candidate multiplier). Any
revocation, membership change, generation rebuild, or query mismatch fails
closed without revealing previously visible records.

For partitioned inventories, `NativeBuiltShardedHybridIndex::visibility_scope`
and `NativeShardedVisibilityScope::from_shard_sets` deduplicate eligible live
documents into a single private in-memory lexical publication ordered by
`(fnv1a_hash(doc_id), doc_id)` and switch every vector shard to exact retrieval
(`NativeShardSet::with_exact_retrieval`) without copying vector slabs. Because
membership is checked before each dot product and ties break by
`(score desc, doc_id asc)`, ordered identifiers, exact BM25 and vector scores,
ties, total counts, and page boundaries remain invariant across shard
repartitioning and shard reordering. Physical shard ordinals and row indices are
never exported.

## `fsfs search --visibility-scope`

In `fsfs`, ordinary `--filter` queries keep their existing full-corpus lexical
statistics for backward compatibility. Passing `--visibility-scope` opts into
pre-scoring visibility isolation:

- **Authority search (`--authority-receipt ... --visibility-scope`)**: routes
  through `NativeGenerationSnapshot::visibility_scope_by_doc_id`, isolating
  lexical BM25 statistics, exact vector candidates, cross-encoder reranking text,
  retrieval explanations (`doc_freq`, `idf`), and snippet hydration to eligible
  documents, and reports `"scope": { "pre_scoring_visibility": true, ... }` with
  `"total_documents"` equal to the eligible count. Programmatic callers can also
  pass a revocable `NativeVisibilityRevisionProvider` directly to
  `run_authority_visibility_search_with_writer_and_loader`.
- **Ordinary CLI and daemon search (`search --visibility-scope`)**: constructs an
  ephemeral deduplicated eligible-only in-memory lexical index before BM25
  scoring and explicitly bypasses both the shared on-disk `query_cache/` and the
  daemon `hot_cache` (neither reading nor writing scoped answers into shared
  caches).

`--visibility-scope` scopes search statistics and candidate retrieval to the
supplied filter/membership predicate; it does not replace an application's
authentication or policy-decision service.

## Fetch readable source for display or RAG

Search and source retrieval use the same revocable scope. After selecting a hit,
pass its document ID to `source_windows` for borrowed fields, or to
`source_windows_json` for a complete JSON array followed by a newline. Both
methods check current rights before source lookup and again after preparing the
whole response. A final rights failure also takes precedence over an invalid
window or an oversized response, so neither method releases partial results or
source diagnostics under stale rights.

```rust,no_run
use frankensearch::{Cx, SearchResult};
use frankensearch::native_ann::NativeSourceWindow;
use frankensearch::native_ann::builder::NativeVisibilityScope;

async fn fetch_readable_excerpt(
    scope: &NativeVisibilityScope,
    cx: &Cx,
    document_id: &str,
    offset_bytes: usize,
) -> SearchResult<Vec<u8>> {
    let windows = [NativeSourceWindow::new(
        document_id.to_owned(),
        offset_bytes,
        8 * 1024,
        true, // Include the readable document's complete title and metadata.
    )?];
    scope.source_windows_json(cx, &windows, false).await
}
```

The window contracts are exported from `frankensearch::native_ann`. Each request
contains a literal `doc_id`, a byte offset, a content-byte limit, and an explicit
metadata flag. `Found` results contain the UTF-8 content slice, its start and end
byte offsets, the readable document's total content bytes, and the next offset
when more content remains. The start must be a UTF-8 boundary within the body;
the end rounds down to a boundary. The minimum four-byte window always allows
progress through the next Unicode scalar. An offset at the end returns an empty
slice without a next offset. Follow `next_offset_bytes` to request another
independently authorized page.

Input order and duplicate windows are preserved. An excluded, missing, or
deleted ID returns the same `Unavailable { doc_id }` representation; its offset
is never tested against hidden source. Titles and metadata are omitted unless
`include_metadata` is true. When requested, they are complete fields from the
readable document and follow the same whole-document authorization policy.

Each call accepts 1–32 windows, each with a 4–65,536 byte content limit. IDs must
be nonblank, NUL-free, at most 65,535 bytes each and at most 64 KiB in aggregate.
The complete JSON array, including its newline, must fit 1 MiB. Repeated content,
titles, metadata, JSON escaping, and pretty-print whitespace consume that limit.
`source_windows` enforces the compact representation's cap before returning
borrowed values; `source_windows_json` enforces the actual requested compact or
pretty representation before its final rights check. A host adding a wire
envelope must separately bound the complete envelope, for example with
`NativeSourceWindow::encode_reply`.

Fetches read the selected live source retained during scope construction. They
do not reopen source paths, inspect excluded bodies, load a model, or follow a
new generation head. Moving or replacing the original root pathname cannot
replace those bytes. A returned window or JSON reply cannot be retracted after
delivery; the host remains responsible for later caching, rendering, or use by
a language model.

## Guarantees and boundaries

For the same admitted tier topology, readable source, retained vectors, and
query producers, adding or changing excluded documents cannot change the
scope's lexical statistics, candidate scores, or result ranking. The scope
exposes no raw source reader, unguarded lexical reader, underlying snapshot, or
shared result cache.

This is whole-document authorization. A readable document's metadata is
returned as stored, so the host must apply any required field-level redaction
before indexing. The contract does not hide timing or memory usage, make model
training or vector quantization independent of hidden documents, or replace
the host's authorization service. Topology admission is still observable:
requesting a missing tier or using the wrong complete/partial API fails even
for an empty scope or zero result limit.

The ordinary `scope` methods and `fsfs` `--filter` queries without
`--visibility-scope` retain their existing frozen membership and full-corpus
lexical statistics. Applications requiring the pre-scoring semantics described
here must select `visibility_scope` (in Rust) or `fsfs search --visibility-scope`
explicitly. Neither the library nor `fsfs` adds an external authentication or
policy-decision service.

## Exact views preserve persisted generation policy

`NativeGenerationSnapshot::with_exact_retrieval(&cx)` is also available
independently. It retains both vector owners, lexical data, admitted authority,
and complete/partial coverage without reopening, copying, rebuilding, or
reembedding artifacts. The original handle continues using its original
retrieval strategy.

The exact view reports exact execution through `retrieval_mode()`, while
`retrieval_configuration()` and `quality_retrieval_configuration()` retain the
authenticated construction policies used by later updates. A declared corrupt
or missing ANN artifact still prevents initial generation admission; the exact
view is not a way to bypass that admission.
