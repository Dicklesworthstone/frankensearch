//! Opt-in source transactions using the live handle's original models and pin.
//! A completed candidate is sealed and its NEW receipt synced before process-
//! local installation. Neither persistence nor installation is ever rolled back
//! by a later error. This does not implement a durable CURRENT authority or GC.

use frankensearch::SearchError;
use frankensearch::native_ann::builder::live::NativeHybridSnapshot;

#[cfg(test)]
use super::NativeLiveHybridIndex;
use super::validate_id;
use crate::{
    ArtifactGenerationIdentityV1, Cx, Deserialize, DocumentInput, Path, PathBuf, Result, SCHEMA,
    Selection, Write, bad, emit, fs, live, new_generation, new_path, query, save_selection,
    sharded, update,
};

pub(super) const MAX_MUTATIONS: usize = 1_000;
const BATCH_SIZE: usize = 16;

#[derive(Debug, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub(crate) enum Request {
    Update {
        id: Option<String>,
        expected_generation: ArtifactGenerationIdentityV1,
        index_dir: PathBuf,
        new_receipt: PathBuf,
        #[serde(default, deserialize_with = "super::supplied_array")]
        changes: Option<Vec<update::Mutation>>,
        #[serde(default, deserialize_with = "super::supplied_array")]
        documents: Option<Vec<DocumentInput>>,
        shard_size: Option<usize>,
    },
}

struct UpdateInput {
    changes: Option<Vec<update::Mutation>>,
    documents: Option<Vec<DocumentInput>>,
}

impl UpdateInput {
    fn into_edits<'a>(
        self,
        cx: &Cx,
        previous: impl IntoIterator<Item = &'a crate::IndexableDocument>,
    ) -> Result<update::Edits> {
        match (self.changes, self.documents) {
            (Some(changes), None) => {
                if changes.is_empty() || changes.len() > MAX_MUTATIONS {
                    return Err(bad("an update must contain between 1 and 1000 mutations"));
                }
                update::from_mutations(changes)
            }
            (None, Some(documents)) => {
                if documents.len() > MAX_MUTATIONS {
                    return Err(bad(
                        "a replacement inventory may contain at most 1000 documents",
                    ));
                }
                let mut ids = std::collections::BTreeSet::new();
                let mut edits = update::Edits::new();
                for document in documents {
                    checkpoint(cx)?;
                    let document = document.into_document(&mut ids)?;
                    edits.insert(document.id.clone(), Some(document));
                }
                update::remove_omitted_source(cx, previous, &mut edits)?;
                Ok(edits)
            }
            _ => Err(bad(
                "an update requires exactly one changes or documents array",
            )),
        }
    }
}

struct Prepared {
    candidate: live::Candidate,
    selection: Selection,
    receipt: PathBuf,
    edited_ids: usize,
}

/// Track effects before a fallible operation, not only after it succeeds. An
/// incomplete receipt write may have exposed bytes even when sync returned Err.
struct Progress {
    stage: &'static str,
    previous: Option<ArtifactGenerationIdentityV1>,
    candidate: Option<ArtifactGenerationIdentityV1>,
    receipt: Option<PathBuf>,
    receipt_state: &'static str,
}

impl Default for Progress {
    fn default() -> Self {
        Self {
            stage: "admission",
            previous: None,
            candidate: None,
            receipt: None,
            receipt_state: "not_started",
        }
    }
}

fn checkpoint(cx: &Cx) -> Result<()> {
    cx.checkpoint().map_err(|error| SearchError::Cancelled {
        phase: "native_cli.warm_update".to_owned(),
        reason: error.to_string(),
    })?;
    Ok(())
}

fn validate_destination(path: &Path) -> Result<()> {
    let text = path
        .to_str()
        .ok_or_else(|| bad("update destinations must be UTF-8"))?;
    if !path.is_absolute() || text.len() > 4096 || text.contains('\0') {
        return Err(bad(
            "update destinations must be absolute, NUL-free paths of at most 4096 bytes",
        ));
    }
    Ok(())
}

fn destinations(old_root: &Path, directory: &Path, receipt: &Path) -> Result<(PathBuf, PathBuf)> {
    validate_destination(directory)?;
    validate_destination(receipt)?;
    let directory = new_path(directory)?;
    let receipt = new_path(receipt)?;
    if directory.starts_with(old_root)
        || receipt.starts_with(old_root)
        || directory.starts_with(&receipt)
        || receipt.starts_with(&directory)
    {
        return Err(bad(
            "update destinations must be outside the predecessor and must not overlap",
        ));
    }
    Ok((directory, receipt))
}

impl Progress {
    fn admit(
        &mut self,
        expected: ArtifactGenerationIdentityV1,
        current: ArtifactGenerationIdentityV1,
    ) -> Result<()> {
        expected.validate()?;
        self.previous = Some(current);
        if expected != current {
            return Err(bad(
                "expected_generation does not match the serving snapshot; no update started",
            ));
        }
        Ok(())
    }

    fn successor(
        &mut self,
        expected: ArtifactGenerationIdentityV1,
        receipt: &Path,
    ) -> Result<ArtifactGenerationIdentityV1> {
        let sequence = expected
            .sequence
            .checked_add(1)
            .ok_or_else(|| bad("generation sequence exhausted"))?;
        let generation = new_generation(sequence)?;
        self.candidate = Some(generation);
        self.receipt = Some(receipt.to_path_buf());
        Ok(generation)
    }

    fn publish(&mut self, selection: &Selection, receipt: &Path) -> Result<()> {
        self.stage = "writing_receipt";
        self.receipt_state = "uncertain";
        save_selection(selection, receipt)?;
        self.receipt_state = "durable";
        self.stage = "installing";
        Ok(())
    }

    fn terminal(
        &self,
        result: Result<serde_json::Value>,
        ordinal: u64,
        id: Option<&str>,
    ) -> serde_json::Value {
        let mut payload = match result {
            Ok(payload) => payload,
            Err(error) => {
                let mut payload = query::failure(error.as_ref());
                payload["ok"] = serde_json::json!(false);
                payload["stage"] = serde_json::json!(self.stage);
                payload["previous_generation"] = serde_json::json!(self.previous);
                payload["candidate_generation"] = serde_json::json!(self.candidate);
                payload["receipt"] = serde_json::json!(self.receipt);
                payload["receipt_state"] = serde_json::json!(self.receipt_state);
                payload["saved_not_installed"] = serde_json::json!(self.receipt_state == "durable");
                // Describes this request's effects, not a claim that no other owner
                // changed the shared live handle while it was preparing the update.
                payload["selection_changed"] = serde_json::json!(false);
                payload
            }
        };
        payload["schema"] = serde_json::json!(SCHEMA);
        payload["event"] = serde_json::json!("terminal");
        payload["operation"] = serde_json::json!("update");
        payload["request"] = serde_json::json!(ordinal);
        payload["id"] = serde_json::json!(id.filter(|id| validate_id(Some(id)).is_ok()));
        payload["seq"] = serde_json::json!(0);
        payload["partial_results"] = serde_json::json!(false);
        payload["activation_scope"] = serde_json::json!("process_local");
        payload
    }
}

#[path = "warm_keyword_update.rs"]
mod keyword;
pub(crate) use keyword::execute as execute_keyword;

#[allow(clippy::too_many_arguments)]
async fn prepare(
    base: &NativeHybridSnapshot,
    cx: &Cx,
    expected: ArtifactGenerationIdentityV1,
    directory: &Path,
    receipt: &Path,
    input: UpdateInput,
    progress: &mut Progress,
) -> Result<Prepared> {
    let base = live::Snapshot::Single(base.clone());
    prepare_with_partition(
        &base, cx, expected, directory, receipt, input, None, progress,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn prepare_with_partition(
    base: &live::Snapshot,
    cx: &Cx,
    expected: ArtifactGenerationIdentityV1,
    directory: &Path,
    receipt: &Path,
    input: UpdateInput,
    shard_size: Option<usize>,
    progress: &mut Progress,
) -> Result<Prepared> {
    checkpoint(cx)?;
    progress.admit(expected, base.generation())?;
    update::validate_partition_policy(matches!(base, live::Snapshot::Sharded(_)), shard_size)?;
    // Validate every operation, including overwritten entries, before touching
    // any path or starting a model. Final-cohort limits also apply to growth.
    let edits = input.into_edits(cx, update::cohort_documents(base.index()))?;
    let count = update::validate_final_cohort(cx, base.index(), &edits)?;
    if let Some(size) = shard_size {
        sharded::validate_size(size, count)?;
    }
    let old_root = fs::canonicalize(update::source_directory(base.index()))?;
    let (directory, receipt) = destinations(&old_root, directory, receipt)?;
    let generation = progress.successor(expected, &receipt)?;
    let edited_ids = edits.len();
    // No receipt is read and no model is loaded here. The original snapshot
    // supplies the only models, sources, precision and graph policy permitted.
    progress.stage = "building";
    let candidate = base
        .prepare_update(cx, &directory, generation, edits, BATCH_SIZE, shard_size)
        .await?;
    checkpoint(cx)?;
    progress.stage = "sealing";
    let selection = update::seal_selection(cx, candidate.index())?;
    checkpoint(cx)?;
    progress.stage = "sealed";
    Ok(Prepared {
        candidate,
        selection,
        receipt,
        edited_ids,
    })
}

async fn commit<'l>(
    prepared: &Prepared,
    live: impl Into<live::Live<'l>> + Send,
    cx: &Cx,
    progress: &mut Progress,
) -> Result<live::Snapshot> {
    let live = live.into();
    checkpoint(cx)?;
    progress.publish(&prepared.selection, &prepared.receipt)?;
    // Installation has its own final cancellation checkpoint and exact-Arc
    // predecessor comparison. Saving a receipt does not authorize a stale edit.
    // Failure here leaves a complete saved candidate, never a claimed rollback.
    let installed = live.install(cx, &prepared.candidate).await?;
    progress.stage = "installed";
    // No checkpoint follows this visible effect, including before the response.
    Ok(installed)
}

pub(super) async fn execute<'l, W: Write>(
    live: impl Into<live::Live<'l>> + Send,
    cx: &Cx,
    request: Request,
    ordinal: u64,
    allowed: bool,
    output: &mut W,
) -> Result<()> {
    let live = live.into();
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
        let base = live.snapshot(cx).await?;
        let input = UpdateInput { changes, documents };
        let prepared = match &base {
            live::Snapshot::Single(base) => {
                update::validate_partition_policy(false, shard_size)?;
                prepare(
                    base, cx, expected_generation, &index_dir, &new_receipt, input, &mut progress,
                ).await?
            }
            live::Snapshot::Sharded(_) => {
                prepare_with_partition(
                    &base, cx, expected_generation, &index_dir, &new_receipt, input,
                    shard_size, &mut progress,
                ).await?
            }
        };
        let installed = commit(&prepared, live, cx, &mut progress).await?;
        let mut payload = serde_json::json!({
            "ok": true, "status": "complete", "generation": installed.generation(),
            "previous_generation": base.generation(), "selection_changed": true,
            "receipt": prepared.receipt, "receipt_state": "durable",
            "selection": prepared.selection, "edited_ids": prepared.edited_ids,
            "stage": "installed",
        });
        installed.index().annotate(&mut payload);
        Ok(payload)
    }.await;
    // A lost acknowledgement is reconciled through status plus the named receipt.
    emit(output, &progress.terminal(result, ordinal, id.as_deref()))
}

#[cfg(all(test, any(target_os = "linux", target_os = "macos")))]
#[path = "warm_update_tests.rs"]
mod tests;

#[cfg(all(test, any(target_os = "linux", target_os = "macos")))]
#[path = "warm_update_sharded_tests.rs"]
mod sharded_tests;
