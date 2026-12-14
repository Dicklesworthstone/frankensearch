//! Process-local selection of complete partitioned native hybrid generations.
//!
//! A query owns one source/vector/graph/global-Quill snapshot through every
//! phase. Repartitioning is prepared through the existing update builder, never
//! by independently swapping shard sets or a lexical reader. Installation is a
//! short, cancel-aware exact-predecessor comparison; preparation holds no lock.
//!
//! This is not durable publication, a rollback floor, or disk retention. Keep
//! mapped Quill files immutable and present while any snapshot lives. Sealing
//! and externally selecting a receipt remain the caller's responsibility. The
//! caller owns the runtime and any blocking pool used by change-feed preparation.
//!
//! ```ignore
//! use frankensearch::native_ann::builder::sharded::live::NativeLiveShardedHybridIndex;
//!
//! // initial is a complete built or explicitly reopened sharded hybrid cohort.
//! let live = NativeLiveShardedHybridIndex::new(&cx, initial)?;
//! let old = live.snapshot(&cx).await?;
//! let candidate = old.begin_update(&cx, &new_directory, next_generation)?
//!     .upsert_document(revised_document)
//!     .delete_document("obsolete-id")
//!     .with_batch_size(16)?
//!     .build(&cx, 5_000).await?;
//! // Optionally seal and persist its receipt using the caller's authority.
//! // That persistence alone does not change this live handle.
//! let installed = live.install(&cx, &candidate).await?;
//! // old still owns its original sources, models, graphs, Quill and row maps.
//! let page = live.search_refined(&cx, "retry failed requests", 10).await?;
//! // Interpret both physical coordinates through page.snapshot, not live.
//! ```

use std::fmt;
use std::path::Path;
use std::sync::Arc;

use asupersync::runtime::blocking_pool::BlockingPoolHandle;
use asupersync::sync::{RwLock, RwLockError};
use frankensearch_core::generation::{ArtifactGenerationIdentityV1, GenerationComponentReceiptV1};

use super::super::live::NativeChangeBatch;
use super::super::{
    NativeBuildPrecision, NativeBuildRetrieval, NativeIndexQualityCompletion, NativeIndexUpdate,
};
use super::{
    NativeBuiltShardedHybridIndex, NativeBuiltShardedIndex, NativeShardedHybridReopenLimits,
};
use crate::native_ann::{NativeShardedResult, NativeWorker, checkpoint, invalid};
use crate::{Cx, IndexableDocument, SearchError, SearchResult};

mod migration;
pub use migration::NativeLiveShardedMigration;

/// Live selection of an entire admitted source/vector/Quill partition inventory.
///
/// Share this handle with `Arc`. Snapshot acquisition clones only one owner;
/// inference, graph work, hydration, building and destruction never hold the
/// selection lock. The caller schedules concurrent work through its own runtime.
#[derive(Debug)]
pub struct NativeLiveShardedHybridIndex {
    current: RwLock<NativeShardedSnapshot>,
}

/// Owned pin of the complete generation, including both physical shard maps.
///
/// Obtain this once for progressive/reranked queries and keep it through all
/// phases and row interpretation. A replacement may change every shard ordinal;
/// a result's `fast_row`/`quality_row` belongs to THIS snapshot, not the live head.
#[derive(Clone)]
pub struct NativeShardedSnapshot {
    index: Arc<NativeBuiltShardedHybridIndex>,
    source_offset: Option<u64>,
}

impl fmt::Debug for NativeShardedSnapshot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NativeShardedSnapshot")
            .field("generation", &self.generation())
            .field("source_offset", &self.source_offset)
            .field("partitions", &self.index.vectors().partitions().len())
            .field("documents", &self.index.vectors().document_count())
            .finish_non_exhaustive()
    }
}

/// Ranked results and the retained owners needed to resolve their shard rows.
#[derive(Debug)]
pub struct NativeShardedResults {
    /// The complete generation that actually ran this query.
    pub snapshot: NativeShardedSnapshot,
    /// Global rankings with independently scoped fast/quality shard coordinates.
    pub results: Vec<NativeShardedResult>,
}

/// Fully built successor bound to the exact live predecessor used to prepare it.
///
/// Fields are private. A caller cannot install a vector-only build, replace a
/// candidate's predecessor, or turn a rejected candidate into a newer transaction
/// by editing its generation number. Refusal does not consume the candidate.
#[derive(Debug)]
pub struct NativeShardedCandidate {
    base: NativeShardedSnapshot,
    next: NativeShardedSnapshot,
}

/// Source edits against one retained complete sharded predecessor.
///
/// This delegates to `NativeIndexUpdate`: reuse follows source ID/content and
/// each original producer/precision, not the previous partition or physical row.
/// Only a complete hybrid build can become an installable candidate.
pub struct NativeLiveShardedUpdate {
    base: NativeShardedSnapshot,
    update: NativeIndexUpdate,
}

/// Quality completion tied to one exact fast-only sharded live predecessor.
///
/// Every source and fast vector stays fixed, even when successor partition
/// boundaries change. Only a complete two-tier/global-Quill cohort becomes an
/// installable candidate; installation compares the original predecessor pin.
pub struct NativeLiveShardedQualityCompletion {
    base: NativeShardedSnapshot,
    completion: NativeIndexQualityCompletion,
}

impl NativeLiveShardedHybridIndex {
    /// Select an already built or explicitly reopened complete initial cohort.
    /// No discovery, inference, file writes or background work occurs. This does
    /// not bind a source checkpoint; use [`Self::new_with_source_offset`] for an
    /// explicitly authorized feed bootstrap or restore.
    ///
    /// # Errors
    /// Returns cancellation before the live handle exists.
    pub fn new(cx: &Cx, initial: NativeBuiltShardedHybridIndex) -> SearchResult<Self> {
        checkpoint(cx, "native_ann.sharded_live.new")?;
        Ok(Self {
            current: RwLock::new(NativeShardedSnapshot {
                index: Arc::new(initial),
                source_offset: None,
            }),
        })
    }

    /// Bind the complete partition inventory to a host-authorized feed checkpoint.
    ///
    /// The host must establish that every source event through `source_offset`
    /// is reflected by this cohort. On reopen, restore the offset saved with the
    /// trusted generation receipt. Artifact sequences do not imply source-log
    /// coverage. This process-local binding neither publishes nor acknowledges.
    ///
    /// # Errors
    /// Returns cancellation before the live handle exists.
    pub fn new_with_source_offset(
        cx: &Cx,
        initial: NativeBuiltShardedHybridIndex,
        source_offset: u64,
    ) -> SearchResult<Self> {
        checkpoint(cx, "native_ann.sharded_live.new")?;
        Ok(Self {
            current: RwLock::new(NativeShardedSnapshot {
                index: Arc::new(initial),
                source_offset: Some(source_offset),
            }),
        })
    }

    /// Pin one complete generation, releasing the lock before returning.
    ///
    /// # Errors
    /// Returns cancellation or selection-lock errors. Dropped pending reads
    /// neither retain a lock nor modify the live selection.
    pub async fn snapshot(&self, cx: &Cx) -> SearchResult<NativeShardedSnapshot> {
        checkpoint(cx, "native_ann.sharded_live.snapshot")?;
        let current = self.current.read(cx).await.map_err(lock_error)?;
        checkpoint(cx, "native_ann.sharded_live.snapshot_acquired")?;
        let snapshot = (*current).clone();
        drop(current);
        Ok(snapshot)
    }

    /// Build one contiguous event page across all successor partitions and the
    /// global lexical index, leaving this handle's source offset selected.
    ///
    /// Bootstrap with [`Self::new_with_source_offset`] at the complete source
    /// snapshot's high-water mark. Supply the exact predecessor artifact identity,
    /// a strictly newer successor with a fresh nonce, and a fresh directory.
    /// Artifact sequences are independent of source offsets: completion and model
    /// migration preserve the retained offset while advancing artifact generation.
    /// The page must follow that offset exactly; general source edits clear it.
    /// The positive partition size may change. Source ID and content determine
    /// vector reuse across the new boundaries, and the last edit for each ID wins.
    /// The caller's pool performs source merging and vector/graph finalization.
    /// Bind asynchronous native producers to the same pool for inference.
    ///
    /// The returned candidate can be inspected, sealed and durably published
    /// before [`Self::install`] advances this handle. The host must serialize
    /// publication with installation or reconcile an installation race before
    /// serving or acknowledging a newly published generation. A concurrent
    /// source update makes this candidate stale through its exact predecessor pin.
    ///
    /// # Errors
    /// Refuses stale selection, replay, invalid partition or page limits, stopped
    /// pools, source/producer drift, required-tier failures and cancellation.
    /// Failed private output files may remain. No successful prefix is selected.
    #[allow(clippy::too_many_arguments)]
    pub async fn prepare_changes(
        &self,
        cx: &Cx,
        expected: ArtifactGenerationIdentityV1,
        directory: impl AsRef<Path>,
        successor: ArtifactGenerationIdentityV1,
        batch: NativeChangeBatch,
        max_documents_per_shard: usize,
        pool: BlockingPoolHandle,
    ) -> SearchResult<NativeShardedCandidate> {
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
        if max_documents_per_shard == 0 {
            return Err(super::rejected(
                "partition_size",
                "partition size must be positive",
            ));
        }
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
        let built = Box::pin(builder.build_sharded_hybrid(cx, max_documents_per_shard)).await?;
        let mut candidate = NativeShardedCandidate::new(cx, base, built)?;
        candidate.next.source_offset = Some(source_offset);
        Ok(candidate)
    }

    /// Prepare and install a complete event page on this process-local handle.
    ///
    /// For durable publication before installation, use [`Self::prepare_changes`]
    /// and finish with [`Self::install`]. No disk authority or durable source
    /// acknowledgement is written by this convenience operation.
    ///
    /// # Errors
    /// Propagates preparation and installation errors. A late failure in any
    /// partition or global lexical build leaves the selected cohort unchanged.
    #[allow(clippy::too_many_arguments)]
    pub async fn apply_changes(
        &self,
        cx: &Cx,
        expected: ArtifactGenerationIdentityV1,
        directory: impl AsRef<Path>,
        successor: ArtifactGenerationIdentityV1,
        batch: NativeChangeBatch,
        max_documents_per_shard: usize,
        pool: BlockingPoolHandle,
    ) -> SearchResult<NativeShardedSnapshot> {
        let candidate = Box::pin(self.prepare_changes(
            cx,
            expected,
            directory,
            successor,
            batch,
            max_documents_per_shard,
            pool,
        ))
        .await?;
        self.install(cx, &candidate).await
    }

    /// Install the complete candidate only if its exact predecessor is current.
    ///
    /// Sequence ordering alone never authorizes discarding another writer's
    /// edits. A candidate from another live handle is refused even if both heads
    /// have identical generations and bytes. Build again from a fresh snapshot
    /// after a stale refusal; do not relabel the old candidate.
    ///
    /// The final checkpoint precedes the swap. There is no cancellation point
    /// after visible installation, and the old owner is dropped after unlocking.
    /// Existing snapshots keep serving their original files and row coordinates.
    /// This does not publish a durable pointer or permit deleting old files.
    ///
    /// # Errors
    /// Returns cancellation, lock failure or stale/foreign predecessor refusal.
    pub async fn install(
        &self,
        cx: &Cx,
        candidate: &NativeShardedCandidate,
    ) -> SearchResult<NativeShardedSnapshot> {
        checkpoint(cx, "native_ann.sharded_live.install")?;
        let mut current = self.current.write(cx).await.map_err(lock_error)?;
        checkpoint(cx, "native_ann.sharded_live.install_acquired")?;
        if !Arc::ptr_eq(&current.index, &candidate.base.index) {
            return Err(invalid(
                "sharded_live.expected_current",
                "stale-or-foreign",
                "the candidate must retain this live handle's exact current predecessor",
            ));
        }
        checkpoint(cx, "native_ann.sharded_live.install_commit")?;
        let installed = candidate.next.clone();
        let previous = std::mem::replace(&mut *current, installed.clone());
        drop(current);
        drop(previous);
        Ok(installed)
    }

    /// Fast-plus-global-lexical search with its originating snapshot.
    ///
    /// # Errors
    /// Propagates snapshot acquisition and complete sharded search errors.
    pub async fn search(
        &self,
        cx: &Cx,
        text: &str,
        k: usize,
    ) -> SearchResult<NativeShardedResults> {
        let snapshot = self.snapshot(cx).await?;
        let results = snapshot.index.search(cx, text, k).await?;
        Ok(NativeShardedResults { snapshot, results })
    }

    /// Independent fast/quality retrieval and global lexical fusion on one pin.
    ///
    /// # Errors
    /// Propagates all configured tier, lexical, hydration and cancellation errors.
    pub async fn search_refined(
        &self,
        cx: &Cx,
        text: &str,
        k: usize,
    ) -> SearchResult<NativeShardedResults> {
        let snapshot = self.snapshot(cx).await?;
        let results = snapshot.index.search_refined(cx, text, k).await?;
        Ok(NativeShardedResults { snapshot, results })
    }

    /// Quality-primary search, without fast inference, on one retained cohort.
    ///
    /// # Errors
    /// Refuses absent quality and propagates acquisition and query failures.
    pub async fn search_quality(
        &self,
        cx: &Cx,
        text: &str,
        k: usize,
    ) -> SearchResult<NativeShardedResults> {
        let snapshot = self.snapshot(cx).await?;
        let results = snapshot.index.search_quality(cx, text, k).await?;
        Ok(NativeShardedResults { snapshot, results })
    }
}

impl NativeShardedSnapshot {
    /// The complete read-only cohort for progressive phases and row resolution.
    #[must_use]
    pub fn index(&self) -> &NativeBuiltShardedHybridIndex {
        &self.index
    }

    /// Full generation identity shared by all partitions, including its nonce.
    #[must_use]
    pub fn generation(&self) -> ArtifactGenerationIdentityV1 {
        self.index.vectors().generation()
    }

    /// Source-feed checkpoint established for this exact complete inventory.
    ///
    /// Quality completion and model migration retain it; general source edits and
    /// selected replacements clear it. Persist it independently from the artifact
    /// identity when the host durably selects a feed candidate.
    #[must_use]
    pub const fn source_offset(&self) -> Option<u64> {
        self.source_offset
    }

    /// Stage source edits against this exact predecessor without locking selection.
    ///
    /// Uses the existing sharded update admission, including every partition's
    /// original producer, membership and inherited storage policy. Use the
    /// explicit [`Self::begin_model_migration`] operation to change models or
    /// tier topology while keeping this live handle. General source updates clear
    /// the feed checkpoint even when their edit set is empty.
    ///
    /// # Errors
    /// Propagates generation, producer, membership, policy and cancellation errors.
    pub fn begin_update(
        &self,
        cx: &Cx,
        directory: impl AsRef<Path>,
        generation: ArtifactGenerationIdentityV1,
    ) -> SearchResult<NativeLiveShardedUpdate> {
        let update = self.index.begin_update(cx, directory, generation)?;
        Ok(NativeLiveShardedUpdate {
            base: self.clone(),
            update,
        })
    }

    /// Add quality to this complete fast-only inventory without fast inference.
    ///
    /// Source fields, fast precision and native graph parameters remain fixed
    /// across every partition. The new quality model must accept the retained
    /// prepared-input contract and semantic/control kind. Preparation performs
    /// no inference or filesystem staging and holds no serving-selection lock.
    ///
    /// # Errors
    /// Refuses existing quality, a non-newer generation, incompatible providers,
    /// mixed retained policies, inconsistent source membership or cancellation.
    pub fn begin_quality_completion(
        &self,
        cx: &Cx,
        directory: impl AsRef<Path>,
        generation: ArtifactGenerationIdentityV1,
        quality_provider: Arc<dyn crate::Embedder>,
    ) -> SearchResult<NativeLiveShardedQualityCompletion> {
        let completion =
            self.index
                .begin_quality_completion(cx, directory, generation, quality_provider)?;
        Ok(NativeLiveShardedQualityCompletion {
            base: self.clone(),
            completion,
        })
    }

    /// Prepare an externally selected complete successor with the retained models.
    ///
    /// The caller supplies the original trusted hybrid receipt, not a digest
    /// computed from an unknown directory. Every partition, configured graph,
    /// source record and global lexical artifact passes the existing strict
    /// selected-reopen admission, including aggregate resource limits and the
    /// lexical/source census. Missing ANN never becomes exact fallback.
    ///
    /// Reuses the actual retained model instances and performs no inference,
    /// file mutation, repair, discovery or loading of replacement models. The
    /// complete old selection remains available while admission suspends or
    /// fails. Preparation alone cannot activate a generation; install still
    /// compares this same predecessor pin, even if another writer won meanwhile.
    /// Partition count, boundaries and storage policy may change; original
    /// producing identities and required quality presence may not.
    ///
    /// The receipt authorizes selected bytes, not external publication lineage.
    /// Durable writer fencing, rollback floors and file retention remain with
    /// the caller. Filesystem and graph work are synchronous on the polling lane;
    /// the caller owns blocking/CPU placement. This method spawns no worker.
    ///
    /// # Errors
    /// Propagates strict reopen/admission errors, cancellation and resource
    /// limits; refuses non-newer generations and any producing identity change.
    pub async fn prepare_selected(
        &self,
        cx: &Cx,
        directory: impl AsRef<Path> + Send,
        expected: &GenerationComponentReceiptV1,
        limits: NativeShardedHybridReopenLimits,
    ) -> SearchResult<NativeShardedCandidate> {
        checkpoint(cx, "native_ann.sharded_live.prepare_selected")?;
        let original = &self.index.vectors().partitions()[0];
        let next = NativeBuiltShardedHybridIndex::open_selected(
            cx,
            directory,
            expected,
            Arc::clone(&original.fast.embedder),
            original
                .quality
                .as_ref()
                .map(|tier| Arc::clone(&tier.embedder)),
            limits,
        )
        .await?;
        NativeShardedCandidate::new(cx, self.clone(), next)
    }

    /// Reopen a host-selected generation with its independently trusted checkpoint.
    ///
    /// The host authority must bind `source_offset` to the complete generation
    /// selected by `expected`; a hybrid seal alone does not attest to source-log
    /// coverage. Admission and the exact predecessor installation fence are the
    /// same as [`Self::prepare_selected`], which clears an unspecified checkpoint.
    ///
    /// # Errors
    /// Propagates complete selected-reopen and successor-admission errors.
    pub async fn prepare_selected_with_source_offset(
        &self,
        cx: &Cx,
        directory: impl AsRef<Path> + Send,
        expected: &GenerationComponentReceiptV1,
        limits: NativeShardedHybridReopenLimits,
        source_offset: u64,
    ) -> SearchResult<NativeShardedCandidate> {
        let mut candidate = self
            .prepare_selected(cx, directory, expected, limits)
            .await?;
        candidate.next.source_offset = Some(source_offset);
        Ok(candidate)
    }
}

impl NativeShardedCandidate {
    fn new(
        cx: &Cx,
        base: NativeShardedSnapshot,
        next: NativeBuiltShardedHybridIndex,
    ) -> SearchResult<Self> {
        checkpoint(cx, "native_ann.sharded_live.admit_successor")?;
        let before = base.index.vectors();
        let after = next.vectors();
        if after.generation().sequence <= base.generation().sequence {
            return Err(invalid(
                "sharded_live.generation",
                "not-newer",
                "a live successor requires a strictly higher generation sequence",
            ));
        }
        if before.quality().is_some() != after.quality().is_some() {
            return Err(invalid(
                "sharded_live.topology",
                "changed",
                "live replacement must preserve required vector-tier topology",
            ));
        }
        validate_producers(cx, before, after)?;
        checkpoint(cx, "native_ann.sharded_live.successor_ready")?;
        Ok(Self {
            base,
            next: NativeShardedSnapshot {
                index: Arc::new(next),
                source_offset: None,
            },
        })
    }

    /// Source checkpoint to persist with this candidate's trusted generation receipt.
    #[must_use]
    pub const fn source_offset(&self) -> Option<u64> {
        self.next.source_offset
    }

    /// Query or seal the complete candidate without selecting it.
    /// Sealing returns the existing hybrid receipt; it does not activate this pin.
    #[must_use]
    pub fn index(&self) -> &NativeBuiltShardedHybridIndex {
        self.next.index()
    }
}

fn validate_producers(
    cx: &Cx,
    before: &NativeBuiltShardedIndex,
    after: &NativeBuiltShardedIndex,
) -> SearchResult<()> {
    // Complete typed cohorts already require one identity-bearing partition
    // and matching per-tier identities across their inventories. Compare the
    // captured producing identity, never a new same-dimensional model's name.
    let first = &before.partitions()[0];
    let fast = first.fast.producer_identity.fingerprint();
    let quality = first
        .quality
        .as_ref()
        .map(|tier| tier.producer_identity.fingerprint());
    for partition in after.partitions() {
        checkpoint(cx, "native_ann.sharded_live.producer_join")?;
        if partition.fast.producer_identity.fingerprint() != fast
            || partition
                .quality
                .as_ref()
                .map(|tier| tier.producer_identity.fingerprint())
                != quality
        {
            return Err(invalid(
                "sharded_live.producer",
                "changed",
                "every successor partition must preserve both original producing identities",
            ));
        }
    }
    Ok(())
}

impl NativeLiveShardedUpdate {
    /// Replace a complete source record; the last edit for an ID wins.
    #[must_use]
    pub fn upsert_document(mut self, document: IndexableDocument) -> Self {
        self.update = self.update.upsert_document(document);
        self
    }

    /// Apply complete-document upserts in iteration order.
    #[must_use]
    pub fn upsert_documents(
        mut self,
        documents: impl IntoIterator<Item = IndexableDocument>,
    ) -> Self {
        self.update = self.update.upsert_documents(documents);
        self
    }

    /// Remove an ID from every successor component, leaving old snapshots intact.
    #[must_use]
    pub fn delete_document(mut self, id: impl Into<String>) -> Self {
        self.update = self.update.delete_document(id);
        self
    }

    /// Bound changed-document inference batches.
    ///
    /// # Errors
    /// Refuses zero before building or installing anything.
    pub fn with_batch_size(mut self, size: usize) -> SearchResult<Self> {
        self.update = self.update.with_batch_size(size)?;
        Ok(self)
    }

    /// Bound prepared input bytes under the existing update preflight policy.
    ///
    /// # Errors
    /// Refuses zero. Oversized surviving sources fail before candidate creation.
    pub fn with_max_batch_input_bytes(mut self, max_bytes: usize) -> SearchResult<Self> {
        self.update = self.update.with_max_batch_input_bytes(max_bytes)?;
        Ok(self)
    }

    /// Change fast storage/retrieval, not its model. Precision changes re-embed it.
    #[must_use]
    pub fn with_fast_storage(
        mut self,
        precision: NativeBuildPrecision,
        retrieval: NativeBuildRetrieval,
    ) -> Self {
        self.update = self.update.with_fast_storage(precision, retrieval);
        self
    }

    /// Change quality storage/retrieval while preserving required tier presence.
    ///
    /// # Errors
    /// Refuses a quality policy on a fast-only cohort.
    pub fn with_quality_storage(
        mut self,
        precision: NativeBuildPrecision,
        retrieval: NativeBuildRetrieval,
    ) -> SearchResult<Self> {
        self.update = self.update.with_quality_storage(precision, retrieval)?;
        Ok(self)
    }

    /// Build every successor partition and one global Quill index before admission.
    ///
    /// The explicit positive partition size may differ from the predecessor's.
    /// Reuse follows source IDs across changed boundaries. Inference is incremental;
    /// artifact writes and lexical construction remain full-cohort work. A late
    /// failure or dropped future leaves no installable prefix and never selects it.
    /// Finish with `NativeLiveShardedHybridIndex::install`, which rechecks staleness.
    ///
    /// # Errors
    /// Propagates partition limits, source, required-tier, lexical and cancellation
    /// errors. Failed new directories remain for inspection and are not overwritten.
    pub async fn build(
        self,
        cx: &Cx,
        max_documents_per_shard: usize,
    ) -> SearchResult<NativeShardedCandidate> {
        let next = Box::pin(
            self.update
                .build_sharded_hybrid(cx, max_documents_per_shard),
        )
        .await?;
        NativeShardedCandidate::new(cx, self.base, next)
    }
}

impl NativeLiveShardedQualityCompletion {
    /// Bound the new quality model's document inference batches.
    ///
    /// # Errors
    /// Refuses a zero batch size before building anything.
    pub fn with_batch_size(mut self, size: usize) -> SearchResult<Self> {
        self.completion = self.completion.with_batch_size(size)?;
        Ok(self)
    }

    /// Bound prepared bytes submitted to the quality model in each batch.
    ///
    /// # Errors
    /// Refuses zero; oversized sources fail build before candidate staging.
    pub fn with_max_batch_input_bytes(mut self, max_bytes: usize) -> SearchResult<Self> {
        self.completion = self.completion.with_max_batch_input_bytes(max_bytes)?;
        Ok(self)
    }

    /// Configure the new quality tier without changing any fast partition.
    ///
    /// # Errors
    /// Propagates invalid quality storage configuration.
    pub fn with_quality_storage(
        mut self,
        precision: NativeBuildPrecision,
        retrieval: NativeBuildRetrieval,
    ) -> SearchResult<Self> {
        self.completion = self.completion.with_quality_storage(precision, retrieval)?;
        Ok(self)
    }

    /// Finalize vector and graph images on the caller's existing blocking pool.
    #[must_use]
    pub fn with_blocking_pool(
        mut self,
        pool: asupersync::runtime::blocking_pool::BlockingPoolHandle,
    ) -> Self {
        self.completion = self.completion.with_blocking_pool(pool);
        self
    }

    /// Build every quality row and one global lexical population before admission.
    ///
    /// The positive partition size may differ from the predecessor's. Fast
    /// reuse follows exact source IDs across boundaries; no fast storage or
    /// model can change. Failure or cancellation returns no installable prefix.
    /// Finish with [`NativeLiveShardedHybridIndex::install`], which refuses the
    /// candidate if another source update won while quality was being built.
    ///
    /// # Errors
    /// Propagates partition limits, required quality, artifact, lexical and cancellation errors.
    pub async fn build(
        self,
        cx: &Cx,
        max_documents_per_shard: usize,
    ) -> SearchResult<NativeShardedCandidate> {
        let next = Box::pin(
            self.completion
                .build_sharded_hybrid(cx, max_documents_per_shard),
        )
        .await?;
        checkpoint(cx, "native_ann.sharded_live.quality_completion_ready")?;
        let source_offset = self.base.source_offset;
        Ok(NativeShardedCandidate {
            base: self.base,
            next: NativeShardedSnapshot {
                index: Arc::new(next),
                source_offset,
            },
        })
    }
}

fn lock_error(error: RwLockError) -> SearchError {
    match error {
        RwLockError::Cancelled => SearchError::Cancelled {
            phase: "native_ann.sharded_live.lock".to_owned(),
            reason: "cancelled while acquiring the sharded generation selection".to_owned(),
        },
        error => invalid("sharded_live.lock", "acquisition", &error.to_string()),
    }
}

#[cfg(test)]
mod tests;
