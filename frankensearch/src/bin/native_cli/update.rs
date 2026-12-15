//! Incremental inference into a new selected native hybrid cohort. The original
//! receipt, source text, vectors, graphs and Quill publication remain untouched.

use std::collections::{BTreeMap, BTreeSet};

use frankensearch::native_ann::builder::NativeHybridReopenLimits;
use frankensearch::native_ann::builder::sharded::{
    NativeBuiltShardedHybridIndex, NativeShardedHybridReopenLimits,
};

use super::{
    BlockingPoolHandle, BufRead, BufReader, Cx, Deserialize, File, GenerationComponentReceiptV1,
    HashMap, IndexableDocument, MAX_DOCUMENTS, MAX_INPUT_BYTES, MAX_RECORD_BYTES, Models,
    NativeBuiltHybridIndex, Options, Path, Read, Result, SCHEMA, SELECTION_SCHEMA, Selection,
    SnapshotReceipt, Write, bad, build_with_generation, cohort, emit, encode, execution_context,
    fs, io, models, new_generation, new_path, save_selection, sharded,
};

#[path = "keyword_update.rs"]
pub(super) mod keyword_update;

pub type Edits = BTreeMap<String, Option<IndexableDocument>>;

#[derive(Debug, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum Mutation {
    Upsert {
        id: String,
        content: String,
        title: Option<String>,
        #[serde(default)]
        metadata: HashMap<String, String>,
    },
    Delete {
        id: String,
    },
}

fn admit_mutation(edits: &mut Edits, mutation: Mutation) -> Result<()> {
    let (id, document) = match mutation {
        Mutation::Upsert {
            id,
            content,
            title,
            metadata,
        } => {
            let mut document = IndexableDocument::new(id.clone(), content);
            document.title = title;
            document.metadata = metadata;
            (id, Some(document))
        }
        Mutation::Delete { id } => (id, None),
    };
    if id.trim().is_empty() || id.contains('\0') || id.len() > usize::from(u16::MAX) {
        return Err(bad(
            "update IDs must be nonblank, NUL-free, and at most 65535 bytes",
        ));
    }
    edits.insert(id, document);
    if edits.len() > MAX_DOCUMENTS {
        return Err(bad("update exceeds the distinct edited-document limit"));
    }
    Ok(())
}

/// The stdio server bounds the complete request before decoding this array.
/// Reuse the JSONL command's validation and last-edit-wins semantics, including
/// validation of overwritten records, rather than a second mutation language.
pub fn from_mutations(mutations: Vec<Mutation>) -> Result<Edits> {
    let mut edits = BTreeMap::new();
    for mutation in mutations {
        admit_mutation(&mut edits, mutation)?;
    }
    Ok(edits)
}

pub fn read_edits(reader: &mut impl BufRead) -> Result<Edits> {
    let mut edits = BTreeMap::new();
    let mut line = Vec::new();
    let mut total = 0_usize;
    let mut ordinal = 0_usize;
    loop {
        line.clear();
        let count = (&mut *reader)
            .take(MAX_RECORD_BYTES as u64 + 1)
            .read_until(b'\n', &mut line)?;
        if count == 0 {
            return Ok(edits);
        }
        ordinal += 1;
        total = total
            .checked_add(count)
            .ok_or_else(|| bad("update byte count overflow"))?;
        if line.len() > MAX_RECORD_BYTES || total > MAX_INPUT_BYTES {
            return Err(bad("update exceeds its record or total input byte limit"));
        }
        if line.iter().all(u8::is_ascii_whitespace) {
            continue;
        }
        let mutation: Mutation = serde_json::from_slice(&line).map_err(|error| {
            bad(&format!(
                "invalid update on line {ordinal} ({:?} at column {})",
                error.classify(),
                error.column(),
            ))
        })?;
        admit_mutation(&mut edits, mutation)?;
    }
}

/// Replacement reads ordinary index documents, so duplicates and mutation records
/// fail before opening a model or constructing any part of the successor.
pub fn read_update_input(reader: &mut impl BufRead, replace_source: bool) -> Result<Edits> {
    if replace_source {
        Ok(super::read_documents(reader)?
            .into_iter()
            .map(|document| (document.id.clone(), Some(document)))
            .collect())
    } else {
        read_edits(reader)
    }
}

/// Convert a complete inventory into changes against exactly this retained
/// predecessor. In particular, an empty inventory removes all previous IDs.
pub fn remove_omitted_documents(
    cx: &Cx,
    index: cohort::Index<'_>,
    edits: &mut Edits,
) -> Result<()> {
    remove_omitted_source(cx, cohort_documents(index), edits)
}

pub(super) fn remove_omitted_source<'a>(
    cx: &Cx,
    documents: impl IntoIterator<Item = &'a IndexableDocument>,
    edits: &mut Edits,
) -> Result<()> {
    for document in documents {
        update_checkpoint(cx)?;
        edits.entry(document.id.clone()).or_insert(None);
    }
    Ok(())
}

pub(super) fn cohort_documents<'a>(
    index: cohort::Index<'a>,
) -> Box<dyn Iterator<Item = &'a IndexableDocument> + 'a> {
    match index {
        cohort::Index::Single(index) => Box::new(index.vectors().documents().iter()),
        cohort::Index::Sharded(index) => Box::new(index.vectors().documents()),
    }
}

// Bound the final retained source cohort, not just the delta. Repeated updates
// must not evade the CLI's source limits by adding a bounded batch every time.
pub fn validate_final_cohort<'a>(
    cx: &Cx,
    index: impl Into<cohort::Index<'a>>,
    edits: &Edits,
) -> Result<usize> {
    validate_final_source(cx, cohort_documents(index.into()), edits)
}

/// Apply the same final-cohort limits to retained hybrid and authority sources.
/// Only document IDs are retained while accounting for the merged source; the
/// source bodies and edits remain borrowed, including for sharded inventories.
pub fn validate_final_source<'a>(
    cx: &Cx,
    documents: impl IntoIterator<Item = &'a IndexableDocument>,
    edits: &Edits,
) -> Result<usize> {
    update_checkpoint(cx)?;
    let mut retained_ids = BTreeSet::new();
    let mut count = 0_usize;
    let mut bytes = 0_usize;
    let mut admit = |document: &IndexableDocument| -> Result<()> {
        cx.checkpoint()
            .map_err(|error| frankensearch::SearchError::Cancelled {
                phase: "native_cli.update".to_owned(),
                reason: error.to_string(),
            })?;
        let encoded = encode(document, MAX_RECORD_BYTES)?;
        count += 1;
        bytes = bytes
            .checked_add(encoded.len())
            .ok_or_else(|| bad("source byte count overflow"))?;
        if count > MAX_DOCUMENTS || bytes > MAX_INPUT_BYTES {
            return Err(bad(
                "the final source cohort exceeds the document or encoded-byte limit",
            ));
        }
        Ok(())
    };
    for previous in documents {
        update_checkpoint(cx)?;
        if !retained_ids.insert(previous.id.as_str()) {
            return Err(bad("the retained source contains a duplicate document ID"));
        }
        match edits.get(&previous.id) {
            Some(Some(document)) => admit(document)?,
            Some(None) => {}
            None => admit(previous)?,
        }
    }
    for (id, document) in edits {
        update_checkpoint(cx)?;
        if !retained_ids.contains(id.as_str())
            && let Some(document) = document
        {
            admit(document)?;
        }
    }
    update_checkpoint(cx)?;
    Ok(count)
}

/// Partition policy is explicit for each sharded transaction. The original
/// requested capacity is not encoded by occupied partition lengths, especially
/// after delete-all, so never guess a capacity from the first partition.
pub fn validate_partition_policy(sharded: bool, size: Option<usize>) -> Result<()> {
    match (sharded, size) {
        (true, Some(size)) => super::sharded::validate_size(size, 0),
        (true, None) => Err(bad("a sharded update requires an explicit shard size")),
        (false, None) => Ok(()),
        (false, Some(_)) => Err(bad("shard size cannot change an ordinary update's layout")),
    }
}

pub fn source_directory(index: cohort::Index<'_>) -> &Path {
    match index {
        cohort::Index::Single(index) => index.vectors().directory(),
        cohort::Index::Sharded(index) => index.vectors().directory(),
    }
}

/// Persist the completed hybrid inventory, never a vector-only child. Both
/// command and warm transactions obtain their receipt from this same boundary.
pub fn seal_selection(cx: &Cx, index: cohort::Index<'_>) -> Result<Selection> {
    update_checkpoint(cx)?;
    let (fast_producer, quality_producer) = index.producers()?;
    let (schema, snapshot) = match index {
        cohort::Index::Single(index) => (SELECTION_SCHEMA, index.seal_for_reopen(cx)?),
        cohort::Index::Sharded(index) => (sharded::SELECTION_SCHEMA, index.seal_for_reopen(cx)?),
    };
    update_checkpoint(cx)?;
    Ok(Selection {
        schema: schema.to_owned(),
        directory: source_directory(index).to_path_buf(),
        generation: index.generation(),
        snapshot: SnapshotReceipt {
            byte_len: snapshot.byte_len,
            sha256: snapshot.sha256,
        },
        documents: index.document_count(),
        fast_producer,
        quality_producer,
    })
}

pub async fn apply_sharded(
    cx: &Cx,
    previous: &Selection,
    index: &NativeBuiltShardedHybridIndex,
    directory: &Path,
    edits: Edits,
    batch_size: usize,
    shard_size: usize,
) -> Result<(NativeBuiltShardedHybridIndex, Selection)> {
    update_checkpoint(cx)?;
    if previous.schema != sharded::SELECTION_SCHEMA
        || index.vectors().generation() != previous.generation
        || index.vectors().document_count() != previous.documents
        || cohort::Index::Sharded(index).producers()?
            != (
                previous.fast_producer.clone(),
                previous.quality_producer.clone(),
            )
    {
        return Err(bad(
            "update source does not match the selected sharded predecessor",
        ));
    }
    let count = validate_final_cohort(cx, index, &edits)?;
    sharded::validate_size(shard_size, count)?;
    let sequence = previous
        .generation
        .sequence
        .checked_add(1)
        .ok_or_else(|| bad("generation sequence exhausted"))?;
    let mut transaction = index
        .begin_update(cx, directory, new_generation(sequence)?)?
        .with_batch_size(batch_size)?
        .with_max_batch_input_bytes(MAX_RECORD_BYTES)?;
    for (id, document) in edits {
        update_checkpoint(cx)?;
        transaction = match document {
            Some(document) => transaction.upsert_document(document),
            None => transaction.delete_document(id),
        };
    }
    // Reuse is by source identity, content and per-tier producer/precision,
    // independent of changes to shard boundaries. Global Quill is rebuilt.
    let successor = transaction.build_sharded_hybrid(cx, shard_size).await?;
    let selection = seal_selection(cx, (&successor).into())?;
    Ok((successor, selection))
}

fn update_checkpoint(cx: &Cx) -> Result<()> {
    cx.checkpoint()
        .map_err(|error| frankensearch::SearchError::Cancelled {
            phase: "native_cli.update".to_owned(),
            reason: error.to_string(),
        })?;
    Ok(())
}

pub async fn apply(
    cx: &Cx,
    previous: &Selection,
    index: &NativeBuiltHybridIndex,
    directory: &Path,
    edits: Edits,
    batch_size: usize,
) -> Result<(NativeBuiltHybridIndex, Selection)> {
    if index.vectors().fast().index().owner_witness().generation != previous.generation {
        return Err(bad("update source does not match the selected predecessor"));
    }
    validate_final_cohort(cx, index, &edits)?;
    let sequence = previous
        .generation
        .sequence
        .checked_add(1)
        .ok_or_else(|| bad("generation sequence exhausted"))?;
    let generation = new_generation(sequence)?;
    let mut update = index
        .begin_update(cx, directory, generation)?
        .with_batch_size(batch_size)?
        .with_max_batch_input_bytes(MAX_RECORD_BYTES)?;
    for (id, document) in edits {
        update = match document {
            Some(document) => update.upsert_document(document),
            None => update.delete_document(id),
        };
    }
    // The library owns exact per-tier reuse and rebuilds the complete Quill
    // cohort. No raw-vector copy, partial-tier publication or new merge path.
    let successor = update.build_hybrid(cx).await?;
    let snapshot = successor.seal_for_reopen(cx)?;
    let selection = Selection {
        schema: SELECTION_SCHEMA.to_owned(),
        directory: successor.vectors().directory().to_path_buf(),
        generation,
        snapshot: SnapshotReceipt {
            byte_len: snapshot.byte_len,
            sha256: snapshot.sha256,
        },
        documents: successor.vectors().documents().len(),
        fast_producer: previous.fast_producer.clone(),
        quality_producer: previous.quality_producer.clone(),
    };
    Ok((successor, selection))
}

pub async fn execute(
    cx: &Cx,
    options: &Options,
    output: &mut impl Write,
    pool: Option<BlockingPoolHandle>,
) -> Result<()> {
    let context = if options.lexical_only {
        cx.clone()
    } else {
        execution_context(cx, pool)?
    };
    let cx = &context;
    let pool = cx.blocking_pool_handle();
    execute_with_loader(cx, options, output, |root, quality| {
        models::load(cx, root, quality, &options.quality, pool)
    })
    .await
}

async fn execute_with_loader<F>(
    cx: &Cx,
    options: &Options,
    output: &mut impl Write,
    load: F,
) -> Result<()>
where
    F: FnOnce(Option<&Path>, bool) -> Result<Models>,
{
    update_checkpoint(cx)?;
    let previous = Selection::read(&options.receipt)?;
    let keyword = previous.schema == super::KEYWORD_SELECTION_SCHEMA;
    if keyword != options.lexical_only {
        return Err(bad(
            "--lexical-only is required for a keyword update and conflicts with a semantic predecessor",
        ));
    }
    validate_partition_policy(
        previous.schema == sharded::SELECTION_SCHEMA,
        options.shard_size,
    )?;
    let old_root = fs::canonicalize(&previous.directory)?;
    let directory = new_path(
        options
            .directory
            .as_deref()
            .ok_or_else(|| bad("missing new index directory"))?,
    )?;
    let receipt = new_path(
        options
            .new_receipt
            .as_deref()
            .ok_or_else(|| bad("missing --new-receipt"))?,
    )?;
    if directory.starts_with(&old_root)
        || receipt.starts_with(&old_root)
        || directory.starts_with(&receipt)
        || receipt.starts_with(&directory)
    {
        return Err(bad(
            "new destinations must be outside the predecessor and must not overlap",
        ));
    }
    let mut edits = match &options.input {
        Some(path) => read_update_input(
            &mut BufReader::new(File::open(path)?),
            options.replace_source,
        )?,
        None => read_update_input(&mut io::stdin().lock(), options.replace_source)?,
    };
    update_checkpoint(cx)?;
    let (edited_ids, selection) = if keyword {
        keyword_update::apply(cx, &previous, &directory, edits, options.replace_source).await?
    } else {
        let models = load(
            options.models.as_deref(),
            previous.quality_producer.is_some(),
        )?;
        let index = sharded::Opened::open(cx, &previous, models).await?;
        if options.replace_source {
            remove_omitted_documents(cx, index.borrow(), &mut edits)?;
        }
        let edited_ids = edits.len();
        let selection = match &index {
            sharded::Opened::Single(index) => {
                apply(cx, &previous, index, &directory, edits, options.batch_size)
                    .await?
                    .1
            }
            sharded::Opened::Sharded(index) => {
                apply_sharded(
                    cx,
                    &previous,
                    index,
                    &directory,
                    edits,
                    options.batch_size,
                    options
                        .shard_size
                        .ok_or_else(|| bad("missing shard size"))?,
                )
                .await?
                .1
            }
        };
        (edited_ids, selection)
    };
    update_checkpoint(cx)?;
    save_selection(&selection, &receipt)?;
    emit(
        output,
        &serde_json::json!({
            "schema": SCHEMA, "ok": true, "event": "updated",
            "predecessor": previous.generation, "edited_ids": edited_ids,
            "receipt": receipt, "selection": selection,
        }),
    )
}

/// Rebuild every search artifact from the authenticated retained source stream.
/// This is deliberately distinct from update: no original model or search owner
/// is required, no vectors are reused, and every new row binds its actual producer.
pub async fn rebuild(
    cx: &Cx,
    options: &Options,
    output: &mut impl Write,
    pool: Option<BlockingPoolHandle>,
) -> Result<()> {
    let context = if options.lexical_only {
        cx.clone()
    } else {
        execution_context(cx, pool)?
    };
    let cx = &context;
    let pool = cx.blocking_pool_handle();
    rebuild_with_loader(cx, options, output, |root, quality| {
        models::load(cx, root, quality, &options.quality, pool)
    })
    .await
}

async fn rebuild_with_loader<F>(
    cx: &Cx,
    options: &Options,
    output: &mut impl Write,
    load: F,
) -> Result<()>
where
    F: FnOnce(Option<&Path>, bool) -> Result<Models>,
{
    rebuild_checkpoint(cx)?;
    let previous = Selection::read(&options.receipt)?;
    // Receipt schema selects the source format, never a failed ordinary open.
    // Do not infer the originally requested capacity from occupied partitions.
    match (previous.schema.as_str(), options.shard_size) {
        (sharded::SELECTION_SCHEMA, Some(size)) => {
            sharded::validate_size(size, previous.documents)?;
        }
        (sharded::SELECTION_SCHEMA, None) if !options.lexical_only => {
            return Err(bad("a sharded rebuild requires an explicit --shard-size"));
        }
        (super::KEYWORD_SELECTION_SCHEMA, Some(size)) => {
            sharded::validate_size(size, previous.documents)?;
        }
        (SELECTION_SCHEMA | sharded::SELECTION_SCHEMA | super::KEYWORD_SELECTION_SCHEMA, None) => {}
        (SELECTION_SCHEMA, Some(_)) => {
            return Err(bad("shard size cannot change an ordinary rebuild's layout"));
        }
        _ => return Err(bad("unsupported rebuild source layout")),
    }
    let old_root = fs::canonicalize(&previous.directory)?;
    let directory = new_path(
        options
            .directory
            .as_deref()
            .ok_or_else(|| bad("missing new index directory"))?,
    )?;
    let receipt = new_path(
        options
            .new_receipt
            .as_deref()
            .ok_or_else(|| bad("missing --new-receipt"))?,
    )?;
    if directory.starts_with(&old_root)
        || receipt.starts_with(&old_root)
        || directory.starts_with(&receipt)
        || receipt.starts_with(&directory)
    {
        return Err(bad(
            "new destinations must be outside the predecessor and must not overlap",
        ));
    }
    // Authenticate all source bytes before model loading, inference or candidate
    // creation. Do not attempt ordinary reopen first: it must reject the very
    // missing/corrupt derived artifacts this explicit rebuild is meant to replace.
    let documents = recover_documents(cx, &previous)?;
    if let Some(size) = options.shard_size {
        sharded::validate_size(size, documents.len())?;
    }
    let sequence = previous
        .generation
        .sequence
        .checked_add(1)
        .ok_or_else(|| bad("generation sequence exhausted"))?;
    let generation = new_generation(sequence)?;
    rebuild_checkpoint(cx)?;
    let selection = if options.lexical_only {
        super::lexical::build(cx, &directory, generation, documents).await?
    } else {
        // Like a fresh index, rebuild explicitly chooses a new model/storage policy.
        // Both tiers are required by default, even if the old cohort was fast-only.
        let models = load(options.models.as_deref(), !options.fast_only)?;
        rebuild_checkpoint(cx)?;
        if models.quality.is_some() == options.fast_only {
            return Err(bad(
                "loaded model topology disagrees with the explicit rebuild policy",
            ));
        }
        if let Some(size) = options.shard_size {
            sharded::build_with_generation(
                cx, options, &directory, generation, documents, models, size,
            )
            .await?
            .1
        } else {
            build_with_generation(cx, options, &directory, generation, documents, models)
                .await?
                .1
        }
    };
    // A cancelled seal can leave inert evidence, but must not get a success
    // receipt. No cancellation point follows saving the caller-visible receipt.
    rebuild_checkpoint(cx)?;
    save_selection(&selection, &receipt)?;
    emit(
        output,
        &serde_json::json!({
            "schema": SCHEMA, "ok": true, "event": "rebuilt",
            "predecessor": previous.generation,
            "recovery": "authenticated_retained_source",
            "vectors_reused": false,
            "receipt": receipt, "selection": selection,
        }),
    )
}

/// Authenticate the complete receipt-selected original fields without opening derived indexes.
pub fn selected_source(cx: &Cx, selection: &Selection) -> Result<Vec<IndexableDocument>> {
    Ok(source_selection(cx, selection)?.read(cx)?)
}

pub(super) fn source_selection(
    cx: &Cx,
    selection: &Selection,
) -> Result<frankensearch::native_ann::builder::NativeSourceSelection> {
    let mut limits = NativeHybridReopenLimits::default();
    limits.vectors.max_source_bytes = MAX_INPUT_BYTES as u64;
    limits.vectors.max_document_bytes = MAX_RECORD_BYTES as u64;
    limits.vectors.max_documents = MAX_DOCUMENTS;
    let expected = GenerationComponentReceiptV1 {
        byte_len: selection.snapshot.byte_len,
        sha256: selection.snapshot.sha256,
    };
    let source = match selection.schema.as_str() {
        super::KEYWORD_SELECTION_SCHEMA => {
            frankensearch::native_ann::builder::keyword::select_source(
                cx,
                &selection.directory,
                &expected,
                limits.vectors,
            )?
        }
        SELECTION_SCHEMA => {
            NativeBuiltHybridIndex::select_source(cx, &selection.directory, &expected, limits)?
        }
        sharded::SELECTION_SCHEMA => {
            let mut sharded_limits = NativeShardedHybridReopenLimits::default();
            sharded_limits.vectors.partition = limits.vectors;
            sharded_limits.vectors.max_documents = selection.documents.min(MAX_DOCUMENTS);
            // Charge ALL selected encoded sources and descriptors, not a new
            // 256 MiB allowance for each partition. This precedes source decoding.
            sharded_limits.vectors.max_artifact_bytes = MAX_INPUT_BYTES as u64;
            NativeBuiltShardedHybridIndex::select_source(
                cx,
                &selection.directory,
                &expected,
                sharded_limits,
            )?
        }
        _ => return Err(bad("unsupported rebuild source layout")),
    };
    if source.generation() != selection.generation || source.document_count() != selection.documents
    {
        return Err(bad(
            "recovered source differs from the trusted selection's generation or count",
        ));
    }
    Ok(source)
}

fn recover_documents(cx: &Cx, selection: &Selection) -> Result<Vec<IndexableDocument>> {
    let documents = selected_source(cx, selection)?;
    // A library snapshot can use a broader source-ID contract than this CLI.
    // Reject it explicitly instead of silently dropping or renaming documents.
    let mut bytes = 0_usize;
    for document in &documents {
        rebuild_checkpoint(cx)?;
        if document.id.trim().is_empty()
            || document.id.contains('\0')
            || document.id.len() > usize::from(u16::MAX)
        {
            return Err(bad(
                "recovered IDs must be nonblank, NUL-free, and at most 65535 bytes",
            ));
        }
        let encoded = encode(document, MAX_RECORD_BYTES)?;
        bytes = bytes
            .checked_add(encoded.len())
            .ok_or_else(|| bad("source byte count overflow"))?;
        if bytes > MAX_INPUT_BYTES {
            return Err(bad("the recovered source exceeds the encoded-byte limit"));
        }
    }
    rebuild_checkpoint(cx)?;
    Ok(documents)
}

fn rebuild_checkpoint(cx: &Cx) -> Result<()> {
    cx.checkpoint()
        .map_err(|_| frankensearch::SearchError::Cancelled {
            phase: "native_cli.rebuild".to_owned(),
            reason: "source rebuild cancelled".to_owned(),
        })?;
    Ok(())
}

#[cfg(all(test, any(target_os = "linux", target_os = "macos")))]
#[path = "rebuild_tests.rs"]
mod rebuild_tests;

#[cfg(all(test, any(target_os = "linux", target_os = "macos")))]
#[path = "rebuild_keyword_tests.rs"]
mod rebuild_keyword_tests;

#[cfg(all(test, any(target_os = "linux", target_os = "macos")))]
#[path = "rebuild_sharded_tests.rs"]
mod rebuild_sharded_tests;

#[cfg(all(test, any(target_os = "linux", target_os = "macos")))]
#[path = "update_sharded_tests.rs"]
pub mod sharded_tests;
