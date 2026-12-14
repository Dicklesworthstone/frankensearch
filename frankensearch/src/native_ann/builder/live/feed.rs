//! Host-driven, contiguous change feeds. No directory walk, watcher, background
//! consumer or process-global queue. A host acknowledges a page only after
//! receiving the installed snapshot and manages its own durable checkpoint.

use std::path::Path;

use asupersync::runtime::blocking_pool::BlockingPoolHandle;
use frankensearch_core::generation::ArtifactGenerationIdentityV1;

use super::{NativeHybridCandidate, NativeHybridSnapshot, NativeLiveHybridIndex};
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

    /// Last admitted offset. This alone is not an acknowledgement.
    #[must_use]
    pub const fn through(&self) -> u64 {
        self.through
    }
}

impl NativeLiveHybridIndex {
    /// Consume one event page using the host's bounded pool and atomically
    /// select the resulting complete source, vector and Quill cohort.
    ///
    /// In this process-local protocol, the generation sequence **is** the last
    /// consumed offset. Bootstrap at the source snapshot's high-water mark and
    /// use this method for all subsequent source writes. Supply the exact
    /// predecessor identity, a fresh successor nonce and a new work directory.
    /// Readers holding old snapshots keep their original reranking inputs.
    ///
    /// Use the same pool when constructing the asynchronous native producers.
    /// The source merge and vector finalization run on caller-owned workers.
    /// Model inference is incremental. Quill and vector artifacts are still
    /// sealed for the full successor. No worker can install a candidate.
    ///
    /// # Errors
    /// Propagates stale selection, cancellation, stopped pool, source, required
    /// model or build failures. On error do not acknowledge the page. Private
    /// output files may remain. This does not publish a disk authority.
    pub async fn apply_changes(
        &self,
        cx: &Cx,
        expected: ArtifactGenerationIdentityV1,
        directory: impl AsRef<Path>,
        nonce: [u8; 16],
        batch: NativeChangeBatch,
        pool: BlockingPoolHandle,
    ) -> SearchResult<NativeHybridSnapshot> {
        let base = self.snapshot(cx).await?;
        if expected != base.generation() || batch.after != expected.sequence {
            return Err(invalid(
                "feed.predecessor",
                "stale",
                "the page must follow this exact selected source generation",
            ));
        }
        if nonce == expected.nonce {
            return Err(invalid(
                "feed.nonce",
                "reused",
                "supply a fresh generation nonce",
            ));
        }
        let next = ArtifactGenerationIdentityV1::new(batch.through, nonce)?;
        let directory = directory.as_ref().to_owned();
        let original = base.clone();
        let builder = NativeWorker::BUILD
            .run(cx, pool.clone(), move |worker| {
                let mut update = original
                    .index()
                    .begin_update(worker, directory, next)?
                    .with_blocking_pool(pool)
                    .with_batch_size(batch.limits.max_batch_documents)?
                    .with_max_batch_input_bytes(batch.limits.max_batch_input_bytes)?;
                for event in batch.events {
                    checkpoint(worker, "native_ann.feed.merge")?;
                    update = match event {
                        NativeChange::Upsert { document, .. } => update.upsert_document(document),
                        NativeChange::Delete { id, .. } => update.delete_document(id),
                    };
                }
                update.prepare(worker)
            })
            .await?;
        let built = Box::pin(builder.build_hybrid(cx)).await?;
        let candidate = NativeHybridCandidate::new(cx, base, built)?;
        self.install(cx, &candidate).await
    }
}
