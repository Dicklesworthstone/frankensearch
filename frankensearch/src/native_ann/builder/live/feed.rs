//! Host-driven, contiguous change feeds. No directory walk, watcher, background
//! consumer or process-global queue. A host acknowledges a page only after
//! receiving the installed snapshot and manages its own durable checkpoint.

use std::path::Path;

use asupersync::runtime::blocking_pool::BlockingPoolHandle;
use frankensearch_core::generation::ArtifactGenerationIdentityV1;

use super::{NativeHybridCandidate, NativeHybridSnapshot, NativeLiveHybridIndex};
use crate::native_ann::builder::{NativeIndexBuilder, NativeIndexUpdate};
use crate::native_ann::{NativeWorker, checkpoint, invalid};
use crate::{Cx, IndexableDocument, SearchResult};

/// One committed source edit. Sequences are contiguous within one feed.
/// A rename is a deletion and an upsert in the same atomic page.
#[cfg_attr(feature = "durability", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "durability",
    serde(deny_unknown_fields, tag = "op", rename_all = "snake_case")
)]
pub enum NativeChange {
    /// Replace every source field, including title and metadata.
    Upsert {
        /// One greater than the preceding offset.
        sequence: u64,
        /// Complete prepared document, with the producer's original input contract.
        document: IndexableDocument,
    },
    /// Remove this ID from lexical, semantic and reranking inputs.
    Delete {
        /// One greater than the preceding offset.
        sequence: u64,
        /// A missing ID is an idempotent deletion.
        id: String,
    },
}

/// Admission and inference budgets for a single, caller-owned page.
#[derive(Debug, Clone, Copy)]
pub struct NativeChangeLimits {
    /// Events before coalescing repeated IDs.
    pub max_events: usize,
    /// Sum of input UTF-8 bytes, including IDs, title and metadata keys and values.
    /// This excludes container overhead and the retained predecessor.
    pub max_payload_bytes: usize,
    /// Maximum document count per model request.
    pub max_batch_documents: usize,
    /// Maximum prepared content bytes per model request. Also applies to
    /// individual retained documents, as in the ordinary incremental builder.
    pub max_batch_input_bytes: usize,
}

impl Default for NativeChangeLimits {
    fn default() -> Self {
        Self {
            max_events: 4096,
            max_payload_bytes: 16 * 1024 * 1024,
            max_batch_documents: 64,
            max_batch_input_bytes: 1024 * 1024,
        }
    }
}

/// A nonempty, validated page. Cannot be fabricated by deserializing a cursor.
/// The last edit for each ID wins, but every event consumes admission budget.
pub struct NativeChangeBatch {
    pub(super) after: u64,
    pub(super) through: u64,
    pub(super) limits: NativeChangeLimits,
    pub(super) events: Vec<NativeChange>,
}

impl NativeChangeBatch {
    /// Admit one finite page from the host, without trusting iterator size hints.
    /// The first event must follow `after` exactly. A read failure, oversized
    /// page or sequence hole rejects the entire page, including its valid prefix.
    /// Consumption stops at the first error or first event beyond the count cap.
    ///
    /// # Errors
    /// Refuses cancellation, empty pages, zero limits, invalid IDs, replay,
    /// skipped or exhausted offsets, and over-budget input before any inference.
    pub fn collect(
        cx: &Cx,
        after: u64,
        events: impl IntoIterator<Item = SearchResult<NativeChange>>,
        limits: NativeChangeLimits,
    ) -> SearchResult<Self> {
        checkpoint(cx, "native_ann.feed.begin")?;
        if [
            limits.max_events,
            limits.max_payload_bytes,
            limits.max_batch_documents,
            limits.max_batch_input_bytes,
        ]
        .contains(&0)
        {
            return Err(invalid(
                "feed.limits",
                "zero",
                "all change limits must be positive",
            ));
        }
        let mut through = after;
        let mut remaining = limits.max_payload_bytes;
        let mut accepted = Vec::new();
        for event in events {
            checkpoint(cx, "native_ann.feed.event")?;
            let event = event?;
            if accepted.len() == limits.max_events {
                return Err(invalid(
                    "feed.events",
                    "limit",
                    "split the page at a source boundary",
                ));
            }
            let (sequence, id) = match &event {
                NativeChange::Upsert { sequence, document } => (*sequence, &document.id),
                NativeChange::Delete { sequence, id } => (*sequence, id),
            };
            if through.checked_add(1) != Some(sequence) {
                return Err(invalid(
                    "feed.sequence",
                    "discontinuity",
                    "refuse a gap, duplicate, replay or wrap in the change feed",
                ));
            }
            if id.is_empty() {
                return Err(invalid(
                    "feed.id",
                    "empty",
                    "every event requires a document ID",
                ));
            }
            let mut charge = |bytes: usize| {
                remaining = remaining.checked_sub(bytes).ok_or_else(|| {
                    invalid(
                        "feed.payload",
                        "limit",
                        "the change page exceeds its payload budget",
                    )
                })?;
                Ok::<_, crate::SearchError>(())
            };
            charge(id.len())?;
            if let NativeChange::Upsert { document, .. } = &event {
                charge(document.content.len())?;
                charge(document.title.as_ref().map_or(0, String::len))?;
                for (key, value) in &document.metadata {
                    charge(key.len())?;
                    charge(value.len())?;
                }
            }
            accepted.push(event);
            through = sequence;
        }
        checkpoint(cx, "native_ann.feed.end")?;
        if accepted.is_empty() {
            return Err(invalid(
                "feed.events",
                "empty",
                "an empty page cannot advance the cursor",
            ));
        }
        Ok(Self {
            after,
            through,
            limits,
            events: accepted,
        })
    }

    /// Source offset immediately before this page.
    #[must_use]
    pub const fn after(&self) -> u64 {
        self.after
    }

    /// Last admitted offset. This alone is not an acknowledgement.
    #[must_use]
    pub const fn through(&self) -> u64 {
        self.through
    }

    pub(in crate::native_ann::builder) fn check_source_offset(
        &self,
        source_offset: Option<u64>,
    ) -> SearchResult<()> {
        if source_offset != Some(self.after) {
            return Err(invalid(
                "feed.source_offset",
                if source_offset.is_some() {
                    "stale"
                } else {
                    "unbound"
                },
                "the page must follow an explicitly bound source checkpoint",
            ));
        }
        Ok(())
    }

    pub(in crate::native_ann::builder) fn validate_successor(
        expected: ArtifactGenerationIdentityV1,
        successor: ArtifactGenerationIdentityV1,
    ) -> SearchResult<()> {
        expected.validate()?;
        successor.validate()?;
        if successor.sequence <= expected.sequence {
            return Err(invalid(
                "feed.generation",
                "not-newer",
                "the successor artifact generation must be strictly newer",
            ));
        }
        if successor.nonce == expected.nonce {
            return Err(invalid(
                "feed.nonce",
                "reused",
                "supply a fresh generation nonce",
            ));
        }
        Ok(())
    }

    // Both ordinary and sharded consumers merge the admitted source edits on
    // the supplied worker, before any asynchronous model request is started.
    pub(in crate::native_ann::builder) fn prepare_update(
        self,
        cx: &Cx,
        update: NativeIndexUpdate,
        pool: BlockingPoolHandle,
    ) -> SearchResult<NativeIndexBuilder> {
        let mut update = update
            .with_blocking_pool(pool)
            .with_batch_size(self.limits.max_batch_documents)?
            .with_max_batch_input_bytes(self.limits.max_batch_input_bytes)?;
        for event in self.events {
            checkpoint(cx, "native_ann.feed.merge")?;
            update = match event {
                NativeChange::Upsert { document, .. } => update.upsert_document(document),
                NativeChange::Delete { id, .. } => update.delete_document(id),
            };
        }
        update.prepare(cx)
    }
}

impl NativeLiveHybridIndex {
    /// Build one event page as a complete candidate while retaining the selected
    /// source offset. The caller may inspect and seal the candidate, durably
    /// publish it through its existing authority, then install and acknowledge it.
    ///
    /// Bootstrap with [`Self::new_with_source_offset`] at the source snapshot's
    /// high-water mark and use this method for subsequent source writes. Supply
    /// the exact predecessor artifact identity, a strictly newer successor with
    /// a fresh nonce and a new work directory. Artifact generation sequences and
    /// source offsets are independent: quality completion and model migration
    /// may advance the former while preserving the latter. The page must follow
    /// the retained source offset exactly. General source edits clear that offset.
    /// Readers holding old snapshots keep their original reranking inputs.
    /// Preparation returns the exact predecessor pin needed by `install`.
    /// An intervening update makes installation fail, even if this candidate
    /// has a greater sequence. The host must serialize its durable publication
    /// with installation or reconcile a lost installation race before serving
    /// or acknowledging that durable selection.
    ///
    /// Use the same pool when constructing the asynchronous native producers.
    /// The source merge and vector finalization run on caller-owned workers.
    /// Model inference is incremental. Quill and vector artifacts are still
    /// sealed for the full successor. No worker can install a candidate.
    ///
    /// # Errors
    /// Propagates stale selection, cancellation, stopped pool, source, required
    /// model or build failures. On error do not acknowledge the page. Private
    /// output files may remain. Preparation never advances the live selection.
    pub async fn prepare_changes(
        &self,
        cx: &Cx,
        expected: ArtifactGenerationIdentityV1,
        directory: impl AsRef<Path>,
        successor: ArtifactGenerationIdentityV1,
        batch: NativeChangeBatch,
        pool: BlockingPoolHandle,
    ) -> SearchResult<NativeHybridCandidate> {
        let base = self.snapshot(cx).await?;
        if expected != base.generation() {
            return Err(invalid(
                "feed.predecessor",
                "stale",
                "the page must follow this exact selected source generation",
            ));
        }
        batch.check_source_offset(base.source_offset())?;
        NativeChangeBatch::validate_successor(expected, successor)?;
        let source_offset = batch.through();
        let directory = directory.as_ref().to_owned();
        let original = base.clone();
        let builder = NativeWorker::BUILD
            .run(cx, pool.clone(), move |worker| {
                let update = original
                    .index()
                    .begin_update(worker, directory, successor)?;
                batch.prepare_update(worker, update, pool)
            })
            .await?;
        let built = Box::pin(builder.build_hybrid(cx)).await?;
        let mut candidate = NativeHybridCandidate::new(cx, base, built)?;
        candidate.next.source_offset = Some(source_offset);
        Ok(candidate)
    }

    /// Prepare and immediately install one page in this process.
    ///
    /// Use [`Self::prepare_changes`] when durable publication must precede live
    /// installation. This convenience operation returns the selected snapshot
    /// without publishing a disk authority or acknowledging a durable source.
    ///
    /// # Errors
    /// Propagates preparation or exact-predecessor installation failure. Every
    /// error leaves the live selection unchanged by this operation.
    pub async fn apply_changes(
        &self,
        cx: &Cx,
        expected: ArtifactGenerationIdentityV1,
        directory: impl AsRef<Path>,
        successor: ArtifactGenerationIdentityV1,
        batch: NativeChangeBatch,
        pool: BlockingPoolHandle,
    ) -> SearchResult<NativeHybridSnapshot> {
        let candidate =
            Box::pin(self.prepare_changes(cx, expected, directory, successor, batch, pool)).await?;
        self.install(cx, &candidate).await
    }
}
