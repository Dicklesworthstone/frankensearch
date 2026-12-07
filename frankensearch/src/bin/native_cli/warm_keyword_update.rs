//! Build from the pinned keyword source and publish a recoverable receipt before
//! swapping the reader. The stdio loop owns the predecessor throughout the edit.
use std::borrow::Cow;

use super::{Progress, Request, UpdateInput, checkpoint, destinations, validate_id};
use crate::{Cx, Result, Write, bad, emit, lexical::Opened, update};

pub(crate) async fn execute<W: Write>(
    index: &mut Opened,
    cx: &Cx,
    request: Request,
    ordinal: u64,
    allowed: bool,
    output: &mut W,
) -> Result<()> {
    let Request::Update {
        id,
        expected_generation,
        index_dir,
        new_receipt,
        changes,
        documents,
        shard_size,
    } = request;
    let mut progress = Progress::default();
    let result: Result<serde_json::Value> = async {
        checkpoint(cx)?;
        validate_id(id.as_deref())?;
        if !allowed {
            return Err(bad("updates are disabled; start serve with --allow-updates for a trusted writing controller"));
        }
        progress.admit(expected_generation, index.generation)?;
        let (source_dir, source) = index.keyword_source().ok_or_else(|| bad(
            "a keyword update requires a standalone keyword receipt; hybrid receipts must preserve their semantic layout",
        ))?;
        update::validate_partition_policy(false, shard_size)?;
        let edits = (UpdateInput { changes, documents }).into_edits(cx, source)?;
        update::validate_final_source(cx, source, &edits)?;
        let edited_ids = edits.len();
        let (directory, receipt) = destinations(source_dir, &index_dir, &new_receipt)?;
        let generation = progress.successor(expected_generation, &receipt)?;
        progress.stage = "building";
        let selection = update::keyword_update::build_successor(
            cx, &directory, generation, source.iter().map(Cow::Borrowed), edits,
        ).await?;
        progress.stage = "reopening";
        let next = Opened::open(cx, &selection).await?;
        checkpoint(cx)?;
        progress.publish(&selection, &receipt)?;
        // Cancellation in this interval leaves a durable, explicitly selectable
        // receipt. No request can interleave or mutate our exact predecessor.
        checkpoint(cx)?;
        *index = next;
        progress.stage = "installed";
        Ok(serde_json::json!({
            "ok": true, "status": "complete", "generation": generation,
            "previous_generation": expected_generation, "selection_changed": true,
            "receipt": receipt, "receipt_state": "durable", "selection": selection,
            "edited_ids": edited_ids, "stage": "installed",
        }))
    }.await;
    let mut payload = progress.terminal(result, ordinal, id.as_deref());
    payload["generation"] = serde_json::json!(index.generation);
    payload["retrieval"] = serde_json::json!("lexical");
    payload["semantic_components_verified"] = serde_json::json!(false);
    emit(output, &payload)
}
