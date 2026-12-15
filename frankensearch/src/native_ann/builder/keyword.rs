//! Model-free Quill indexing with receipt-selected source recovery.

use std::io::Write;
use std::path::Path;

use frankensearch_core::generation::{ArtifactGenerationIdentityV1, GenerationComponentReceiptV1};
use frankensearch_quill::QuillSearchIndex;
use serde::{Deserialize, Serialize};

use super::hybrid::{cohort, create_lexical, snapshot::LexicalSeal};
use super::snapshot::{
    Artifact, SOURCE_FILE, SelectedSource, checked_directory, create_private_new, read_selected,
    require_seal_platform, sync_directory, write_sources,
};
use super::{NativeHybridReopenLimits, NativeReopenLimits, NativeSourceSelection};
use crate::native_ann::{checkpoint, invalid};
use crate::{Cx, IndexableDocument, SearchResult};

const DESCRIPTOR: &str = "native.keyword.json";
const SCHEMA: &str = "frankensearch.native-keyword-snapshot.v1";
const MAX_DESCRIPTOR_BYTES: u64 = 32 * 1024 * 1024;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Snapshot {
    schema: String,
    generation: ArtifactGenerationIdentityV1,
    documents: u64,
    source: Artifact,
    lexical: LexicalSeal,
}

/// Index original documents in a new directory and return the receipt selecting this publication.
///
/// The receipt binds the keyword index and retained sources without requiring an embedding model.
///
/// # Errors
/// Fails on invalid or duplicate IDs, invalid generation or limits, unsupported
/// platforms, an occupied destination, cancellation, I/O or verification failure.
/// A failed build may leave an unselected directory.
pub async fn build(
    cx: &Cx,
    directory: &Path,
    generation: ArtifactGenerationIdentityV1,
    mut documents: Vec<IndexableDocument>,
    limits: NativeHybridReopenLimits,
) -> SearchResult<GenerationComponentReceiptV1> {
    checkpoint(cx, "native_ann.keyword.build")?;
    generation.validate()?;
    require_seal_platform()?;
    limits.validate()?;
    documents.sort_by(|left, right| left.id.cmp(&right.id));
    if documents.len() > limits.vectors.max_documents
        || documents.iter().any(|document| document.id.is_empty())
        || documents.windows(2).any(|pair| pair[0].id == pair[1].id)
    {
        return Err(invalid(
            "keyword.documents",
            "invalid",
            "expected a bounded cohort with distinct nonempty IDs",
        ));
    }
    let directory = super::sharded::new_root(directory)?;
    std::fs::create_dir(&directory)?;
    let lexical_dir = directory.join("lexical");
    let source = write_sources(
        cx,
        &directory.join(SOURCE_FILE),
        &documents,
        Some(limits.vectors),
    )?;
    let (writer, reader, lexical) = create_lexical(cx, &lexical_dir, &documents).await?;
    cohort::validate(cx, &reader, &documents)?;
    lexical.verify(cx, &lexical_dir, limits, true)?;
    let snapshot = Snapshot {
        schema: SCHEMA.to_owned(),
        generation,
        documents: documents.len() as u64,
        source,
        lexical,
    };
    let bytes = serde_json::to_vec(&snapshot).map_err(|_| {
        invalid(
            "keyword.descriptor",
            "encoding",
            "could not encode keyword descriptor",
        )
    })?;
    if bytes.len() as u64 > MAX_DESCRIPTOR_BYTES {
        return Err(invalid(
            "keyword.descriptor",
            "size",
            "keyword descriptor exceeds its byte limit",
        ));
    }
    checkpoint(cx, "native_ann.keyword.seal")?;
    let mut file = create_private_new(&directory.join(DESCRIPTOR))?;
    file.write_all(&bytes)?;
    file.sync_all()?;
    sync_directory(&lexical_dir)?;
    sync_directory(&directory)?;
    if let Some(parent) = directory.parent() {
        sync_directory(parent)?;
    }
    drop(writer);
    Ok(Artifact::from_bytes(&bytes).receipt())
}

fn selected(
    cx: &Cx,
    directory: &Path,
    expected: &GenerationComponentReceiptV1,
    limits: NativeReopenLimits,
) -> SearchResult<(Snapshot, NativeSourceSelection)> {
    limits.validate()?;
    let bytes = read_selected(
        cx,
        &directory.join(DESCRIPTOR),
        Artifact {
            byte_len: expected.byte_len,
            sha256: expected.sha256,
        },
        MAX_DESCRIPTOR_BYTES,
    )?;
    let snapshot: Snapshot = serde_json::from_slice(&bytes).map_err(|_| {
        invalid(
            "keyword.descriptor",
            "schema",
            "malformed keyword descriptor",
        )
    })?;
    if snapshot.schema != SCHEMA {
        return Err(invalid(
            "keyword.descriptor",
            "schema",
            "unsupported keyword snapshot schema",
        ));
    }
    snapshot.generation.validate()?;
    let count = usize::try_from(snapshot.documents)
        .ok()
        .filter(|count| *count <= limits.max_documents)
        .ok_or_else(|| {
            invalid(
                "keyword.documents",
                "size",
                "selected document count exceeds its limit",
            )
        })?;
    snapshot.source.validate()?;
    if snapshot.source.byte_len > limits.max_source_bytes {
        return Err(invalid(
            "keyword.source",
            "size",
            "source exceeds the selected limit",
        ));
    }
    let source = SelectedSource::keyword(
        directory.to_owned(),
        snapshot.source,
        count,
        snapshot.generation,
    );
    Ok((snapshot, NativeSourceSelection::one(source, limits)))
}

/// Recover the original documents for export or a subsequent semantic build, even after loss of Quill files.
///
/// # Errors
/// Propagates selection failures and errors verifying or reading the entire
/// retained source, including resource exhaustion and cancellation.
pub fn recover_selected_source(
    cx: &Cx,
    directory: &Path,
    expected: &GenerationComponentReceiptV1,
    limits: NativeReopenLimits,
) -> SearchResult<(ArtifactGenerationIdentityV1, Vec<IndexableDocument>)> {
    let selection = select_source(cx, directory, expected, limits)?;
    Ok((selection.generation(), selection.read(cx)?))
}

/// Select retained keyword source for complete, exact-ID, or paged reads.
///
/// # Errors
/// Fails on cancellation, invalid limits, an inaccessible directory or a
/// missing, malformed or mismatched keyword descriptor.
pub fn select_source(
    cx: &Cx,
    directory: &Path,
    expected: &GenerationComponentReceiptV1,
    limits: NativeReopenLimits,
) -> SearchResult<NativeSourceSelection> {
    let directory = checked_directory(directory)?;
    let (_, selection) = selected(cx, &directory, expected, limits)?;
    Ok(selection)
}

/// Open a read-only keyword index after verifying its publication and original document fields.
///
/// # Errors
/// Returns selection, source verification, Quill, resource or cancellation
/// errors. Opening fails if the lexical publication differs from the source.
pub async fn open_selected(
    cx: &Cx,
    directory: &Path,
    expected: &GenerationComponentReceiptV1,
    limits: NativeHybridReopenLimits,
) -> SearchResult<(
    ArtifactGenerationIdentityV1,
    QuillSearchIndex,
    Vec<IndexableDocument>,
)> {
    limits.validate()?;
    let directory = checked_directory(directory)?;
    let (snapshot, selection) = selected(cx, &directory, expected, limits.vectors)?;
    let documents = selection.read(cx)?;
    let reader = snapshot
        .lexical
        .open_source_verified(cx, &directory.join("lexical"), &documents, limits)
        .await?;
    Ok((snapshot.generation, reader, documents))
}

#[cfg(all(test, any(target_os = "linux", target_os = "macos")))]
mod tests {
    use super::*;

    #[test]
    fn bounded_keyword_snapshots_bind_their_own_sorted_sources() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let tmp = tempfile::tempdir().unwrap();
            let generation = ArtifactGenerationIdentityV1::new(1, [31; 16]).unwrap();
            let limits = NativeHybridReopenLimits::default();
            let input = || {
                vec![
                    IndexableDocument::new("z", "exact source"),
                    IndexableDocument::new("a", "東京"),
                ]
            };
            let mut too_small = limits;
            too_small.vectors.max_document_bytes = 8;
            let partial = tmp.path().join("partial");
            assert!(
                build(&cx, &partial, generation, input(), too_small)
                    .await
                    .is_err()
            );
            assert!(!partial.join(DESCRIPTOR).exists());

            let directory = tmp.path().join("one");
            let receipt = build(&cx, &directory, generation, input(), limits)
                .await
                .unwrap();
            let mut wrong = receipt;
            wrong.sha256[0] ^= 0xff;
            assert!(recover_selected_source(&cx, &directory, &wrong, limits.vectors).is_err());
            assert!(
                build(&cx, &directory.join("nested"), generation, input(), limits)
                    .await
                    .is_err()
            );
            let (actual, docs) =
                recover_selected_source(&cx, &directory, &receipt, limits.vectors).unwrap();
            assert_eq!(actual, generation);
            assert_eq!(docs[0].id, "a");
            assert_eq!(docs[1].content, "exact source");
            let mut low = limits.vectors;
            low.max_documents = 1;
            assert!(recover_selected_source(&cx, &directory, &receipt, low).is_err());
        });
    }
}
