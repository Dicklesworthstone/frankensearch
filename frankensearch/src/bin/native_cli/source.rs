//! Bounded source retrieval from the exact snapshot that produced a result.
//!
//! No document ID is interpreted as a path. Hybrid and keyword-only serving
//! supply their retained source lookup, not a new read of the current filesystem.

use frankensearch::native_ann::NativeSourceWindowResult;
use serde::{Deserialize, Serialize};

use crate::{
    ArtifactGenerationIdentityV1, Cx, IndexableDocument, Result, SCHEMA, Write, bad, encode,
    filter, query, serve,
};

pub use frankensearch::native_ann::NativeSourceWindow as DocumentRequest;

pub const MAX_DOCUMENTS: usize = DocumentRequest::MAX_DOCUMENTS;
pub const MAX_CONTENT_BYTES: usize = DocumentRequest::MAX_CONTENT_BYTES;
pub const MAX_RESPONSE_BYTES: usize = DocumentRequest::MAX_RESPONSE_BYTES;

/// The expected generation is mandatory: a later live selection must not answer
/// a request for the text behind an earlier search result, even for the same ID.
#[derive(Debug, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum Request {
    Fetch {
        id: Option<String>,
        expected_generation: ArtifactGenerationIdentityV1,
        documents: Vec<DocumentRequest>,
        filter: Option<filter::Filter>,
        timeout_ms: Option<u64>,
    },
}

impl Request {
    pub fn id(&self) -> Option<&str> {
        let Self::Fetch { id, .. } = self;
        id.as_deref()
    }

    fn validate(&self) -> Result<()> {
        let Self::Fetch {
            expected_generation,
            documents,
            filter,
            timeout_ms,
            ..
        } = self;
        serve::validate_id(self.id())?;
        expected_generation.validate()?;
        query::validate_timeout(*timeout_ms)?;
        DocumentRequest::validate_many(documents)?;
        if let Some(filter) = filter {
            filter.validate()?;
        }
        Ok(())
    }
}

#[derive(Serialize)]
struct Response<'a> {
    schema: &'static str,
    event: &'static str,
    operation: &'static str,
    status: &'static str,
    ok: bool,
    partial_results: bool,
    request: u64,
    id: Option<&'a str>,
    seq: u64,
    generation: ArtifactGenerationIdentityV1,
    source: &'static str,
}

#[derive(Serialize)]
struct DocumentFrame<'a, T> {
    #[serde(flatten)]
    envelope: T,
    documents: Vec<NativeSourceWindowResult<'a>>,
}

fn checkpoint(cx: &Cx) -> Result<()> {
    cx.checkpoint()
        .map_err(|_| frankensearch::SearchError::Cancelled {
            phase: "native_cli.source".to_owned(),
            reason: "source retrieval cancelled".to_owned(),
        })?;
    Ok(())
}

fn render<'a>(
    cx: &Cx,
    generation: ArtifactGenerationIdentityV1,
    request: &'a Request,
    ordinal: u64,
    base_filter: Option<&filter::Filter>,
    lookup: impl Fn(&str) -> Option<&'a IndexableDocument>,
) -> Result<Vec<u8>> {
    checkpoint(cx)?;
    request.validate()?;
    let Request::Fetch {
        expected_generation,
        documents,
        filter,
        ..
    } = request;
    if *expected_generation != generation {
        return Err(bad(
            "fetch expected_generation differs from the retained snapshot; search again or use the original selection",
        ));
    }
    render_documents(
        cx,
        documents,
        filter.as_ref(),
        base_filter,
        lookup,
        &Response {
            schema: SCHEMA,
            event: "terminal",
            operation: "fetch",
            status: "complete",
            ok: true,
            partial_results: false,
            request: ordinal,
            id: request.id(),
            seq: 0,
            generation,
            source: "retained_snapshot",
        },
    )
}

/// Fetch from the authenticated source in a single or sharded immutable receipt.
pub fn fetch_selected(cx: &Cx, options: &crate::Options, output: &mut impl Write) -> Result<()> {
    checkpoint(cx)?;
    DocumentRequest::validate_many(&options.fetch_windows)?;
    let selection = crate::Selection::read(&options.receipt)?;
    let selected = crate::update::source_selection(cx, &selection)?;
    let ids = options
        .fetch_windows
        .iter()
        .map(DocumentRequest::doc_id)
        .collect();
    let documents = selected.read_ids(cx, &ids)?;
    let envelope = Response {
        schema: SCHEMA,
        event: "terminal",
        operation: "fetch",
        status: "complete",
        ok: true,
        partial_results: false,
        request: 1,
        id: None,
        seq: 0,
        generation: selection.generation,
        source: "retained_snapshot",
    };
    let bytes = render_documents(
        cx,
        &options.fetch_windows,
        options.filter.as_ref(),
        None,
        |id| {
            documents
                .binary_search_by(|doc| doc.id.as_str().cmp(id))
                .ok()
                .map(|ordinal| &documents[ordinal])
        },
        &envelope,
    )?;
    checkpoint(cx)?;
    output.write_all(&bytes)?;
    output.flush()?;
    Ok(())
}

/// Render borrowed source windows and their selection envelope in one bounded
/// buffer. Both serving protocols validate their own generation/authority fence
/// before calling this helper; no source body is cloned into a JSON value.
pub fn render_documents<'a>(
    cx: &Cx,
    documents: &'a [DocumentRequest],
    request_filter: Option<&filter::Filter>,
    base_filter: Option<&filter::Filter>,
    lookup: impl Fn(&str) -> Option<&'a IndexableDocument>,
    envelope: &impl Serialize,
) -> Result<Vec<u8>> {
    checkpoint(cx)?;
    DocumentRequest::validate_many(documents)?;
    for filter in [base_filter, request_filter].into_iter().flatten() {
        filter.validate()?;
    }
    let mut responses = Vec::with_capacity(documents.len());
    for window in documents {
        checkpoint(cx)?;
        let document = lookup(window.doc_id());
        checkpoint(cx)?;
        let document = document.filter(|document| {
            [base_filter, request_filter]
                .into_iter()
                .flatten()
                .all(|filter| filter.matches(document))
        });
        responses.push(window.resolve(document)?);
    }
    checkpoint(cx)?;
    // Borrow source bodies and metadata directly into the bounded encoder.
    let outcome = DocumentRequest::encode_reply(
        &DocumentFrame {
            envelope,
            documents: responses,
        },
        false,
    );
    checkpoint(cx)?;
    outcome.map_err(Into::into)
}

/// Execute on one already-pinned source owner. The server retains that owner
/// through delivery; no worker, model call, source reopen or live refresh occurs.
/// Errors are one terminal frame. A failed write/flush stops serving without a
/// second frame, since some bytes may already be visible.
#[allow(clippy::too_many_arguments)]
pub async fn execute<'a, W: Write>(
    cx: &Cx,
    generation: ArtifactGenerationIdentityV1,
    request: &'a Request,
    ordinal: u64,
    base_filter: Option<&filter::Filter>,
    policy: &query::Policy,
    lookup: impl Fn(&str) -> Option<&'a IndexableDocument>,
    output: &mut W,
) -> Result<()> {
    let result = async {
        checkpoint(cx)?;
        request.validate()?;
        let Request::Fetch { timeout_ms, .. } = request;
        let deadline = policy.start(cx, *timeout_ms)?;
        query::within(cx, deadline.as_ref(), async {
            render(cx, generation, request, ordinal, base_filter, lookup)
        })
        .await
    }
    .await;
    let bytes = match result {
        Ok(bytes) => bytes,
        Err(error) => {
            let mut payload = query::failure(error.as_ref());
            payload["schema"] = serde_json::json!(SCHEMA);
            payload["event"] = serde_json::json!("terminal");
            payload["operation"] = serde_json::json!("fetch");
            payload["ok"] = serde_json::json!(false);
            payload["partial_results"] = serde_json::json!(false);
            payload["generation"] = serde_json::json!(generation);
            payload["request"] = serde_json::json!(ordinal);
            payload["id"] = serde_json::json!(
                request
                    .id()
                    .filter(|id| serve::validate_id(Some(id)).is_ok())
            );
            payload["seq"] = serde_json::json!(0);
            encode(&payload, MAX_RESPONSE_BYTES)?
        }
    };
    // Delivery is outside the deadline. No post-write checkpoint can describe
    // a successfully delivered frame as cancelled or rolled back.
    output.write_all(&bytes)?;
    output.flush()?;
    Ok(())
}

#[cfg(test)]
#[path = "source/tests.rs"]
mod tests;
