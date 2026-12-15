//! Explicit keyword-only search over authenticated native source/Quill snapshots.
//! An opted-in controller can replace the process-local reader between requests.
//! Every admitted reader authenticates its own source and Quill publication.

use std::collections::BTreeSet;

use super::serve::activation::{Request as Control, read_successor};
use super::serve::{source, warm_update};
use frankensearch::native_ann::builder::NativeHybridReopenLimits;
use frankensearch::native_ann::builder::sharded::{
    NativeBuiltShardedHybridIndex, NativeShardedHybridReopenLimits,
};
use frankensearch::{LexicalRead, SearchError};
use frankensearch_core::ParsedQuery;
use frankensearch_core::parsed_query::{normalize_query_negations, quote_query_phrase};
use frankensearch_quill::QuillSearchIndex;

use super::{
    ArtifactGenerationIdentityV1, BufRead, Cx, Deserialize, GenerationComponentReceiptV1,
    IndexableDocument, MAX_DOCUMENTS, MAX_INPUT_BYTES, MAX_RECORD_BYTES, NativeBuiltHybridIndex,
    Options, Result, SCHEMA, SELECTION_SCHEMA, Selection, Write, bad, emit, filter, query, serve,
    sharded, validate_query,
};

fn limits() -> NativeHybridReopenLimits {
    let mut limits = NativeHybridReopenLimits::default();
    limits.vectors.max_documents = MAX_DOCUMENTS;
    limits.vectors.max_source_bytes = MAX_INPUT_BYTES as u64;
    limits.vectors.max_document_bytes = MAX_RECORD_BYTES as u64;
    limits
}

pub(super) async fn build(
    cx: &Cx,
    directory: &std::path::Path,
    generation: ArtifactGenerationIdentityV1,
    documents: Vec<IndexableDocument>,
) -> Result<Selection> {
    let count = documents.len();
    let snapshot = frankensearch::native_ann::builder::keyword::build(
        cx,
        directory,
        generation,
        documents,
        limits(),
    )
    .await?;
    checkpoint(cx)?;
    Ok(Selection {
        schema: super::KEYWORD_SELECTION_SCHEMA.to_owned(),
        directory: directory.to_owned(),
        generation,
        snapshot: super::SnapshotReceipt {
            byte_len: snapshot.byte_len,
            sha256: snapshot.sha256,
        },
        documents: count,
        fast_producer: String::new(),
        quality_producer: None,
    })
}

pub(super) struct Opened {
    keyword_directory: Option<std::path::PathBuf>,
    pub(super) generation: ArtifactGenerationIdentityV1,
    reader: QuillSearchIndex,
    documents: Vec<IndexableDocument>,
    layout: &'static str,
}

fn checkpoint(cx: &Cx) -> Result<()> {
    cx.checkpoint().map_err(|error| SearchError::Cancelled {
        phase: "native_cli.lexical".to_owned(),
        reason: error.to_string(),
    })?;
    Ok(())
}

pub(super) async fn verified_documents(
    cx: &Cx,
    selection: &Selection,
) -> Result<Vec<IndexableDocument>> {
    Ok(Opened::open(cx, selection).await?.documents)
}

impl Opened {
    pub(super) async fn open(cx: &Cx, selection: &Selection) -> Result<Self> {
        checkpoint(cx)?;
        let expected = GenerationComponentReceiptV1 {
            byte_len: selection.snapshot.byte_len,
            sha256: selection.snapshot.sha256,
        };
        let (generation, reader, documents, layout, keyword_directory) =
            match selection.schema.as_str() {
                super::KEYWORD_SELECTION_SCHEMA => {
                    let directory = std::fs::canonicalize(&selection.directory)?;
                    let (generation, reader, documents) =
                        frankensearch::native_ann::builder::keyword::open_selected(
                            cx,
                            &selection.directory,
                            &expected,
                            limits(),
                        )
                        .await?;
                    (generation, reader, documents, "keyword", Some(directory))
                }
                SELECTION_SCHEMA => {
                    let limits = limits();
                    let (generation, reader, documents) =
                        NativeBuiltHybridIndex::open_selected_lexical(
                            cx,
                            &selection.directory,
                            &expected,
                            limits,
                        )
                        .await?;
                    (generation, reader, documents, "single", None)
                }
                sharded::SELECTION_SCHEMA => {
                    let mut limits = NativeShardedHybridReopenLimits::default();
                    limits.vectors.max_documents = MAX_DOCUMENTS;
                    limits.vectors.max_artifact_bytes = MAX_INPUT_BYTES as u64;
                    limits.vectors.partition.max_documents = MAX_DOCUMENTS;
                    limits.vectors.partition.max_source_bytes = MAX_INPUT_BYTES as u64;
                    limits.vectors.partition.max_document_bytes = MAX_RECORD_BYTES as u64;
                    let (generation, reader, documents) =
                        NativeBuiltShardedHybridIndex::open_selected_lexical(
                            cx,
                            &selection.directory,
                            &expected,
                            limits,
                        )
                        .await?;
                    (generation, reader, documents, "sharded", None)
                }
                _ => {
                    return Err(bad(
                        "unknown keyword selection layout; no discovery or fallback",
                    ));
                }
            };
        if generation != selection.generation || documents.len() != selection.documents {
            return Err(bad(
                "keyword snapshot differs from the trusted receipt's generation or count",
            ));
        }
        checkpoint(cx)?;
        Ok(Self {
            keyword_directory,
            generation,
            reader,
            documents,
            layout,
        })
    }

    pub(super) fn keyword_source(&self) -> Option<(&std::path::Path, &[IndexableDocument])> {
        self.keyword_directory
            .as_deref()
            .map(|path| (path, self.documents.as_slice()))
    }

    async fn apply_control(
        &mut self,
        cx: &Cx,
        request: &Control,
        allow_activation: bool,
    ) -> Result<()> {
        serve::validate_id(request.id())?;
        if let Control::Activate {
            receipt,
            expected_generation,
            ..
        } = request
        {
            if !allow_activation {
                return Err(bad(
                    "activation is disabled; start serve with --allow-activation",
                ));
            }
            checkpoint(cx)?;
            let selection = read_successor(receipt, *expected_generation, self.generation)?;
            // The loop exclusively owns this reader between requests. Admit both
            // search and source before swapping, with no cancellation point after it.
            let next = Self::open(cx, &selection).await?;
            checkpoint(cx)?;
            *self = next;
        }
        Ok(())
    }

    fn document(&self, id: &str) -> Option<&IndexableDocument> {
        let ordinal = self
            .documents
            .binary_search_by(|doc| doc.id.as_str().cmp(id))
            .ok()?;
        self.documents.get(ordinal)
    }

    async fn search(
        &self,
        cx: &Cx,
        text: &str,
        limit: usize,
        filters: filter::Filters<'_>,
    ) -> Result<serde_json::Value> {
        checkpoint(cx)?;
        validate_query(text)?;
        if limit == 0 || limit > 1_000 {
            return Err(bad("keyword result limit must be between 1 and 1000"));
        }
        for filter in filters.iter().flatten() {
            filter.validate()?;
        }
        let parsed = ParsedQuery::parse(text);
        let mut excluded = BTreeSet::new();
        if parsed.has_negations() && !self.documents.is_empty() {
            // This reader is private to this admitted immutable source cohort.
            // Match the same term/phrase normalization as native hybrid search,
            // collecting complete membership before any candidate cutoff.
            let query = parsed
                .negative_terms
                .iter()
                .map(|term| match term.as_str() {
                    "AND" | "OR" | "NOT" => quote_query_phrase(term),
                    _ => self.reader.query_text(term).into_owned(),
                })
                .chain(
                    parsed
                        .negative_phrases
                        .iter()
                        .map(|phrase| quote_query_phrase(phrase)),
                )
                .collect::<Vec<_>>()
                .join(" OR ");
            if query.chars().count() > frankensearch_quill::query::MAX_QUERY_LENGTH {
                return Err(bad(
                    "keyword exclusion query exceeds the lexical parser's query length bound",
                ));
            }
            let session = self.reader.pin_search(cx)?;
            for ordinal in session.collect_docids(cx, &query)? {
                checkpoint(cx)?;
                let id = session.materialize_document_id(ordinal).ok_or_else(|| {
                    bad("keyword exclusion returned an unresolved document ordinal")
                })?;
                let id = id.to_string();
                if self.document(&id).is_none() || !excluded.insert(id) {
                    return Err(bad(
                        "keyword exclusion membership is not a unique retained source set",
                    ));
                }
            }
        }
        let allowed = if filters.iter().any(Option::is_some) {
            let mut allowed = BTreeSet::new();
            for document in &self.documents {
                checkpoint(cx)?;
                // A request may narrow a fixed server scope, never replace it.
                if filters
                    .iter()
                    .flatten()
                    .all(|filter| filter.matches(document))
                {
                    allowed.insert(document.id.as_str());
                }
            }
            Some(allowed)
        } else {
            None
        };
        let eligible = allowed.as_ref().map_or(self.documents.len(), BTreeSet::len);
        let target = limit.min(eligible);
        let mut results = Vec::new();
        if target != 0 {
            let normalized = normalize_query_negations(text);
            let query_text = self.reader.query_text(&normalized);
            if query_text.chars().count() > frankensearch_quill::query::MAX_QUERY_LENGTH {
                return Err(bad(
                    "normalized keyword query exceeds the lexical parser's query length bound",
                ));
            }
            // The reader belongs to this immutable receipt. Grow the ranked prefix only
            // when exclusions or filters leave it underfilled. Reuse the winning batch's
            // hydration context so the selected document IDs and scores stay paired.
            let mut width = target;
            let context = loop {
                let batch = self
                    .reader
                    .search_candidates(cx, &query_text, width)
                    .await?;
                checkpoint(cx)?;
                let (candidates, context) = batch.into_parts();
                let returned = candidates.len();
                if returned > width {
                    return Err(bad(
                        "keyword candidate response exceeds its declared window",
                    ));
                }
                results.clear();
                let mut seen = BTreeSet::new();
                for candidate in candidates {
                    checkpoint(cx)?;
                    let document = self.document(&candidate.doc_id).ok_or_else(|| {
                        bad("keyword candidate does not belong to the selected source")
                    })?;
                    if !candidate.score.is_finite() || !seen.insert(document.id.as_str()) {
                        return Err(bad(
                            "keyword candidates must be finite unique members of the selected source",
                        ));
                    }
                    if results.len() < target
                        && !excluded.contains(document.id.as_str())
                        && allowed
                            .as_ref()
                            .is_none_or(|ids| ids.contains(document.id.as_str()))
                    {
                        results.push(candidate);
                    }
                }
                if results.len() == target || returned < width || width == self.documents.len() {
                    break context;
                }
                width = width.saturating_mul(2).min(self.documents.len());
            };
            let identities = results
                .iter()
                .map(|hit| (hit.doc_id.clone(), hit.score.to_bits()))
                .collect::<Vec<_>>();
            self.reader
                .hydrate_candidates(cx, context.as_ref(), &mut results)
                .await?;
            checkpoint(cx)?;
            for (result, (id, score)) in results.iter_mut().zip(identities) {
                if result.doc_id != id || result.score.to_bits() != score {
                    return Err(bad(
                        "keyword hydration changed the selected document or raw score",
                    ));
                }
                // No semantic image was admitted. Never advertise a bare row as
                // a physical vector address, even if a backend supplies an index.
                result.index = None;
            }
        }
        checkpoint(cx)?;
        let mut payload = serde_json::json!({
            "schema": SCHEMA, "ok": true, "event": "results", "phase": "lexical",
            "generation": self.generation, "source_layout": self.layout,
            "retrieval": "lexical", "semantic_components_verified": false,
            "results": results,
        });
        if allowed.is_some() {
            payload["scope"] = serde_json::json!({
                "filtered": true, "eligible_documents": eligible,
            });
        }
        Ok(payload)
    }
}

pub async fn execute(cx: &Cx, options: &Options, output: &mut impl Write) -> Result<()> {
    checkpoint(cx)?;
    let selection = Selection::read(&options.receipt)?;
    // Explicit keyword selection bypasses model startup, not integrity checks.
    // Admission is startup work outside the query deadline, as in hybrid search.
    let index = Opened::open(cx, &selection).await?;
    let policy = query::Policy::new(cx, options.timeout_ms)?;
    execute_opened(cx, options, &index, &policy, output).await
}

async fn execute_opened(
    cx: &Cx,
    options: &Options,
    index: &Opened,
    policy: &query::Policy,
    output: &mut impl Write,
) -> Result<()> {
    let text = options
        .query
        .as_deref()
        .ok_or_else(|| bad("keyword search requires --query"))?;
    validate_query(text)?;
    if options.stream {
        let request = serve::Request {
            id: None,
            query: text.to_owned(),
            mode: None,
            limit: Some(options.limit),
            filter: None,
            timeout_ms: None,
        };
        return stream_one(
            cx,
            index,
            &request,
            1,
            options.limit,
            options.filter.as_ref(),
            policy,
            output,
        )
        .await
        .map_err(|failure| match failure {
            serve::Failure::Query(error) | serve::Failure::Delivery(error) => error,
        });
    }
    let deadline = policy.start(cx, None)?;
    let page = query::within(
        cx,
        deadline.as_ref(),
        index.search(cx, text, options.limit, [None, options.filter.as_ref()]),
    )
    .await?;
    emit(output, &page)
}

/// Share request validation, sequencing, bounded delivery and deadline policy
/// with the ordinary server. Query errors are fully reported but remain typed
/// for the one-shot CLI; a warm session may continue after them. Delivery errors
/// are never converted into recoverable query errors or followed by more JSON.
#[allow(clippy::too_many_arguments)]
async fn stream_one<W: Write>(
    cx: &Cx,
    index: &Opened,
    request: &serve::Request,
    ordinal: u64,
    default_limit: usize,
    base_filter: Option<&filter::Filter>,
    policy: &query::Policy,
    output: &mut W,
) -> std::result::Result<(), serve::Failure> {
    use serve::Failure::{Delivery, Query};

    let id = request
        .id
        .as_deref()
        .filter(|id| serve::validate_id(Some(id)).is_ok());
    let mut frames = serve::Frames::new(output, ordinal, id, index.generation);
    let result = async {
        checkpoint(cx).map_err(Query)?;
        request.validate().map_err(Query)?;
        if request.mode.is_some() || policy.rerank.is_some() {
            return Err(Query(bad(
                "keyword-only queries cannot request semantic modes or reranking",
            )));
        }
        let limit = request.limit.unwrap_or(default_limit);
        let deadline = policy.start(cx, request.timeout_ms).map_err(Query)?;
        frames
            .send(serde_json::json!({
                "ok": true, "event": "started", "mode": "lexical", "limit": limit,
                "retrieval": "lexical", "source_layout": index.layout,
                "semantic_components_verified": false,
            }))
            .map_err(Delivery)?;
        let page = query::within(
            cx,
            deadline.as_ref(),
            index.search(
                cx,
                &request.query,
                limit,
                [base_filter, request.filter.as_ref()],
            ),
        )
        .await
        .map_err(Query)?;
        frames.send(page).map_err(Delivery)?;
        // Results are already delivered. No late cancel/timeout can retract
        // that success; a broken terminal write is solely a delivery failure.
        frames
            .send(serde_json::json!({
                "event": "terminal", "ok": true, "status": "complete",
                "partial_results": false, "retrieval": "lexical",
                "semantic_components_verified": false,
            }))
            .map_err(Delivery)
    }
    .await;
    match result {
        Err(Query(error)) => {
            let mut terminal = query::failure(error.as_ref());
            terminal["event"] = serde_json::json!("terminal");
            terminal["ok"] = serde_json::json!(false);
            terminal["partial_results"] = serde_json::json!(false);
            terminal["retrieval"] = serde_json::json!("lexical");
            terminal["semantic_components_verified"] = serde_json::json!(false);
            frames.send(terminal).map_err(Delivery)?;
            Err(Query(error))
        }
        other => other,
    }
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Message {
    Search(serve::Request),
    Fetch(source::Request),
    Control(Control),
    Update(warm_update::Request),
}

pub async fn serve_with_io<R: BufRead, W: Write>(
    cx: &Cx,
    options: &Options,
    input: &mut R,
    output: &mut W,
) -> Result<()> {
    checkpoint(cx)?;
    if options.allow_model_migration {
        return Err(bad("keyword-only serving does not accept model migrations"));
    }
    let selection = Selection::read(&options.receipt)?;
    // Requests retain this exact reader until a granted activation fully admits a successor.
    let mut index = Opened::open(cx, &selection).await?;
    let policy = query::Policy::new(cx, options.timeout_ms)?;
    run_opened(
        cx,
        &mut index,
        serve::Controls {
            activation: options.activation == serve::ActivationPermission::Enabled,
            updates: options.allow_updates,
        },
        input,
        output,
        options.limit,
        options.filter.as_ref(),
        &policy,
    )
    .await
}

fn describe(
    index: &Opened,
    controls: serve::Controls,
    base_filter: Option<&filter::Filter>,
    policy: &query::Policy,
) -> serde_json::Value {
    let updates = controls.updates && index.keyword_source().is_some();
    serde_json::json!({
        "schema": SCHEMA, "ok": true, "generation": index.generation,
        "documents": index.documents.len(), "source_layout": index.layout,
        "retrieval": "lexical", "semantic_components_verified": false,
        "selection_policy": if controls.activation { "explicit_activation" } else if updates { "explicit_updates" } else { "fixed_snapshot" },
        "activation_enabled": controls.activation, "activation_scope": "process_local",
        "updates_enabled": updates, "updates_granted": controls.updates, "default_filter_applied": base_filter.is_some(),
        "maximum_timeout_ms": policy.maximum_ms(),
        "source_fetch_supported": true,
        "source_fetch_max_documents": source::MAX_DOCUMENTS,
        "source_fetch_max_content_bytes": source::MAX_CONTENT_BYTES,
        "source_fetch_max_response_bytes": source::MAX_RESPONSE_BYTES,
    })
}

#[allow(clippy::too_many_arguments)]
async fn run_opened<R: BufRead, W: Write>(
    cx: &Cx,
    index: &mut Opened,
    controls: serve::Controls,
    input: &mut R,
    output: &mut W,
    default_limit: usize,
    base_filter: Option<&filter::Filter>,
    policy: &query::Policy,
) -> Result<()> {
    checkpoint(cx)?;
    if default_limit == 0 || default_limit > 1_000 || policy.rerank.is_some() {
        return Err(bad("invalid keyword server limit or unsupported reranker"));
    }
    if let Some(filter) = base_filter {
        filter.validate()?;
    }
    let mut ready = describe(index, controls, base_filter, policy);
    ready["event"] = serde_json::json!("ready");
    emit(output, &ready)?;
    let mut record = Vec::new();
    let mut ordinal = 0_u64;
    while serve::read_request(cx, input, &mut record)? {
        ordinal = ordinal
            .checked_add(1)
            .ok_or_else(|| bad("request ordinal exhausted"))?;
        let message = match serde_json::from_slice::<Message>(record.trim_ascii()) {
            Ok(message) => message,
            Err(error) => {
                let mut frames = serve::Frames::new(output, ordinal, None, index.generation);
                frames.send(serde_json::json!({
                    "event": "terminal", "ok": false, "status": "failed",
                    "partial_results": false, "retrieval": "lexical",
                    "semantic_components_verified": false,
                    "error": format!("invalid keyword request ({:?} at column {}); expected a keyword search, fetch, status, update or activate operation", error.classify(), error.column()),
                }))?;
                continue;
            }
        };
        match message {
            Message::Update(request) => {
                warm_update::execute_keyword(index, cx, request, ordinal, controls.updates, output)
                    .await?;
            }
            Message::Fetch(request) => {
                // Share the hybrid server's complete source protocol and byte
                // limits, using this already-admitted model-free source owner.
                source::execute(
                    cx,
                    index.generation,
                    &request,
                    ordinal,
                    base_filter,
                    policy,
                    |id| index.document(id),
                    output,
                )
                .await?;
            }
            Message::Search(request) => {
                match stream_one(
                    cx,
                    index,
                    &request,
                    ordinal,
                    default_limit,
                    base_filter,
                    policy,
                    output,
                )
                .await
                {
                    Ok(()) | Err(serve::Failure::Query(_)) => {}
                    Err(serve::Failure::Delivery(error)) => return Err(error),
                }
            }
            Message::Control(control) => {
                let previous = index.generation;
                let mut payload = match index.apply_control(cx, &control, controls.activation).await
                {
                    Ok(()) => {
                        let mut status = describe(index, controls, base_filter, policy);
                        status["status"] = serde_json::json!("complete");
                        status
                    }
                    Err(error) => {
                        let mut failure = query::failure(error.as_ref());
                        failure["ok"] = serde_json::json!(false);
                        failure
                    }
                };
                payload["event"] = serde_json::json!("terminal");
                payload["operation"] = serde_json::json!(control.operation());
                payload["retrieval"] = serde_json::json!("lexical");
                payload["semantic_components_verified"] = serde_json::json!(false);
                payload["partial_results"] = serde_json::json!(false);
                payload["previous_generation"] = serde_json::json!(previous);
                payload["selection_changed"] = serde_json::json!(previous != index.generation);
                let id = control
                    .id()
                    .filter(|id| serve::validate_id(Some(id)).is_ok());
                serve::Frames::new(output, ordinal, id, index.generation).send(payload)?;
            }
        }
    }
    Ok(())
}

#[cfg(all(test, any(target_os = "linux", target_os = "macos")))]
#[path = "lexical_tests.rs"]
mod tests;

#[cfg(all(test, any(target_os = "linux", target_os = "macos")))]
#[path = "lexical_source_tests.rs"]
mod source_tests;
