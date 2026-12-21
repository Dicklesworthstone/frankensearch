use std::io::{self, Read};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use asupersync::Cx;
use frankensearch_core::generation::{EmbeddingIdentityBundleV1, QuantizationFormat};
use frankensearch_core::{
    Canonicalizer, Embedder, IdentityBoundEmbedding, SearchError, SearchResult, with_cancellation,
};
use fsqlite::AsyncConnection;
use fsqlite_types::value::SqliteValue;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::Storage;
use crate::connection::map_storage_error;
use crate::content_hash::{ContentHasher, record_content_hash};
use crate::document::{DocumentRecord, EmbeddingStatus, upsert_document};
use crate::document_content::{
    read_document_content, upsert_document_content, verify_document_text,
};
use crate::job_queue::{
    ClaimOutcome, ClaimedJob, EnqueueOutcome, EnqueueRequest, PersistentJobQueue, enqueue_inner,
};
use crate::schema::row_i64;

const PIPELINE_SUBSYSTEM: &str = "storage_pipeline";
const CORRELATION_METADATA_KEY: &str = "correlation_id";
const MAX_CONTENT_PREVIEW_CHARS: usize = 400;
const MAX_SOURCE_FILE_BYTES: usize = 2 * 1024 * 1024;
// Keep several large retained bodies from multiplying a native request's
// residency. An individual larger document still runs intact on its own.
const MAX_NATIVE_BATCH_INPUT_BYTES: usize = 2 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IngestRequest {
    pub doc_id: String,
    pub text: String,
    pub source_path: Option<String>,
    pub metadata: Option<Value>,
    pub correlation_id: Option<String>,
    pub enqueue_quality: bool,
}

impl IngestRequest {
    #[must_use]
    pub fn new(doc_id: impl Into<String>, text: impl Into<String>) -> Self {
        Self {
            doc_id: doc_id.into(),
            text: text.into(),
            source_path: None,
            metadata: None,
            correlation_id: None,
            enqueue_quality: true,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum IngestAction {
    New,
    Updated,
    Unchanged,
    Skipped { reason: String },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IngestResult {
    pub doc_id: String,
    pub action: IngestAction,
    pub fast_job_enqueued: bool,
    pub quality_job_enqueued: bool,
    pub correlation_id: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct BatchIngestResult {
    pub requested: usize,
    pub inserted: usize,
    pub updated: usize,
    pub unchanged: usize,
    pub skipped: usize,
    pub fast_jobs_enqueued: usize,
    pub quality_jobs_enqueued: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PipelineConfig {
    pub fast_priority: i32,
    pub quality_priority: i32,
    pub process_batch_size: usize,
    pub worker_idle_sleep_ms: u64,
    pub worker_max_idle_cycles: Option<usize>,
}

impl Default for PipelineConfig {
    fn default() -> Self {
        Self {
            fast_priority: 1,
            quality_priority: 0,
            process_batch_size: 32,
            worker_idle_sleep_ms: 25,
            worker_max_idle_cycles: Some(1),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct BatchProcessResult {
    pub jobs_claimed: usize,
    pub jobs_completed: usize,
    pub jobs_failed: usize,
    pub jobs_skipped: usize,
    /// Local attempts whose claim or document version was superseded.
    pub jobs_suppressed: usize,
    pub terminal_failures: usize,
    pub embed_time: Duration,
    pub total_time: Duration,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct WorkerReport {
    pub reclaimed_on_startup: usize,
    pub batches_processed: usize,
    pub jobs_completed: usize,
    pub jobs_failed: usize,
    pub jobs_skipped: usize,
    pub jobs_suppressed: usize,
    pub idle_cycles: usize,
    pub terminal_failures_encountered: usize,
}

#[derive(Debug, Default)]
pub struct PipelineMetrics {
    pub total_ingest_calls: AtomicU64,
    pub total_ingest_inserted: AtomicU64,
    pub total_ingest_updated: AtomicU64,
    pub total_ingest_unchanged: AtomicU64,
    pub total_ingest_skipped: AtomicU64,
    pub total_jobs_claimed: AtomicU64,
    pub total_jobs_completed: AtomicU64,
    pub total_jobs_failed: AtomicU64,
    pub total_jobs_skipped: AtomicU64,
    pub total_jobs_suppressed: AtomicU64,
    pub total_embed_time_us: AtomicU64,
    pub total_reclaimed: AtomicU64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct PipelineMetricsSnapshot {
    pub total_ingest_calls: u64,
    pub total_ingest_inserted: u64,
    pub total_ingest_updated: u64,
    pub total_ingest_unchanged: u64,
    pub total_ingest_skipped: u64,
    pub total_jobs_claimed: u64,
    pub total_jobs_completed: u64,
    pub total_jobs_failed: u64,
    pub total_jobs_skipped: u64,
    pub total_jobs_suppressed: u64,
    pub total_embed_time_us: u64,
    pub total_reclaimed: u64,
}

impl PipelineMetrics {
    #[must_use]
    pub fn snapshot(&self) -> PipelineMetricsSnapshot {
        PipelineMetricsSnapshot {
            total_ingest_calls: self.total_ingest_calls.load(Ordering::Relaxed),
            total_ingest_inserted: self.total_ingest_inserted.load(Ordering::Relaxed),
            total_ingest_updated: self.total_ingest_updated.load(Ordering::Relaxed),
            total_ingest_unchanged: self.total_ingest_unchanged.load(Ordering::Relaxed),
            total_ingest_skipped: self.total_ingest_skipped.load(Ordering::Relaxed),
            total_jobs_claimed: self.total_jobs_claimed.load(Ordering::Relaxed),
            total_jobs_completed: self.total_jobs_completed.load(Ordering::Relaxed),
            total_jobs_failed: self.total_jobs_failed.load(Ordering::Relaxed),
            total_jobs_skipped: self.total_jobs_skipped.load(Ordering::Relaxed),
            total_jobs_suppressed: self.total_jobs_suppressed.load(Ordering::Relaxed),
            total_embed_time_us: self.total_embed_time_us.load(Ordering::Relaxed),
            total_reclaimed: self.total_reclaimed.load(Ordering::Relaxed),
        }
    }
}

/// An embedding response bound to its queue attempt and input revision.
///
/// The sink must acquire its writer lock before calling
/// [`Self::persist_if_current`] and keep that lock through the supplied write.
///
/// Checking only before acquiring the lock is insufficient: a newer worker
/// could write while the old worker waits, after which the old append would
/// overwrite the newer coordinates. The under-lock check makes sink writes
/// follow claim ownership even when inference and lock acquisition finish out
/// of order. Every writer to the same sink must use the same serialization.
///
/// This is not a transaction across the database and vector store. The queue
/// transaction ends before the write callback starts. An input can change
/// after admission, or a successful sink write can precede a failed catalog
/// completion; those bytes cannot be rolled back by this request. Catalog
/// completion therefore has a separate claim/revision fence.
pub struct ClaimedEmbeddingWrite<'a> {
    cx: &'a Cx,
    queue: &'a PersistentJobQueue,
    claim: &'a ClaimedJob,
    document_hash: &'a [u8; 32],
    embedding: &'a IdentityBoundEmbedding,
}

impl std::fmt::Debug for ClaimedEmbeddingWrite<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ClaimedEmbeddingWrite")
            .field("job_id", &self.claim.job_id)
            .field("claim_epoch", &self.claim.claim_epoch)
            .finish_non_exhaustive()
    }
}

impl<'a> ClaimedEmbeddingWrite<'a> {
    /// Bind a response to its original attempt and the document hash captured
    /// before inference. Construction performs no I/O or publication. The
    /// caller must have admitted the actual response against its producer;
    /// the sink additionally admits it against its own retained generation.
    #[must_use]
    pub const fn new(
        cx: &'a Cx,
        queue: &'a PersistentJobQueue,
        claim: &'a ClaimedJob,
        document_hash: &'a [u8; 32],
        embedding: &'a IdentityBoundEmbedding,
    ) -> Self {
        Self {
            cx,
            queue,
            claim,
            document_hash,
            embedding,
        }
    }

    #[must_use]
    pub fn doc_id(&self) -> &str {
        &self.claim.doc_id
    }

    #[must_use]
    pub fn embedder_id(&self) -> &str {
        &self.claim.embedder_id
    }

    /// Revalidate this attempt while the caller holds the sink's writer lock,
    /// then invoke `write` with that borrowed writer and the original response.
    /// The writer borrow must come from the sink's held serialization guard;
    /// it remains borrowed through the callback. Lost or superseded attempts
    /// do not invoke `write`; errors and cancellation propagate without
    /// completing or failing the job.
    ///
    /// No storage transaction is held across `write`, so a sink callback may
    /// use storage without nesting inside this method's claim transaction.
    pub fn persist_if_current<W>(
        &self,
        writer: &mut W,
        write: impl FnOnce(&mut W, &IdentityBoundEmbedding) -> SearchResult<()>,
    ) -> SearchResult<ClaimOutcome<()>> {
        pipeline_checkpoint(self.cx, "storage.pipeline.sink_admission")?;
        let ownership = self
            .queue
            .check_claim(self.claim, Some(self.document_hash))?;
        pipeline_checkpoint(self.cx, "storage.pipeline.sink_admitted")?;
        match ownership {
            ClaimOutcome::Applied(_) => {
                self.embedding.validate()?;
                write(writer, self.embedding)?;
                Ok(ClaimOutcome::Applied(()))
            }
            ClaimOutcome::LostClaim => Ok(ClaimOutcome::LostClaim),
            ClaimOutcome::Superseded => Ok(ClaimOutcome::Superseded),
        }
    }
}

pub trait EmbeddingVectorSink: Send + Sync {
    /// Persist an actual identity-bound response for its still-current attempt.
    ///
    /// Implementations MUST acquire their write-serialization lock first,
    /// invoke [`ClaimedEmbeddingWrite::persist_if_current`] under that lock,
    /// and perform the complete write inside its callback before unlocking.
    /// Returning a lost/superseded outcome must leave vector bytes unchanged.
    /// The callback must also admit the complete response identity against the
    /// retained index generation: the operational model name is not identity.
    ///
    /// The request prevents delayed old attempts from overwriting a newer
    /// serialized write. It does not make an external sink transactional with
    /// catalog completion or undo bytes after a failed write/commit.
    fn persist(&self, request: &ClaimedEmbeddingWrite<'_>) -> SearchResult<ClaimOutcome<()>>;
}

#[derive(Debug, Default)]
pub struct InMemoryVectorSink {
    entries: Mutex<Vec<PersistedEmbedding>>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PersistedEmbedding {
    pub doc_id: String,
    pub embedder_id: String,
    pub embedding: IdentityBoundEmbedding,
}

impl InMemoryVectorSink {
    #[must_use]
    pub fn entries(&self) -> Vec<PersistedEmbedding> {
        self.entries
            .lock()
            .unwrap_or_else(|poisoned| {
                tracing::warn!(
                    target: "frankensearch.pipeline",
                    "vector sink lock poisoned; using recovered state"
                );
                poisoned.into_inner()
            })
            .clone()
    }
}

impl EmbeddingVectorSink for InMemoryVectorSink {
    fn persist(&self, request: &ClaimedEmbeddingWrite<'_>) -> SearchResult<ClaimOutcome<()>> {
        let mut entries = self.entries.lock().unwrap_or_else(|poisoned| {
            tracing::warn!(
                target: "frankensearch.pipeline",
                "vector sink lock poisoned; using recovered state"
            );
            poisoned.into_inner()
        });
        request.persist_if_current(&mut *entries, |entries, embedding| {
            entries.push(PersistedEmbedding {
                doc_id: request.doc_id().to_owned(),
                embedder_id: request.embedder_id().to_owned(),
                embedding: embedding.clone(),
            });
            Ok(())
        })
    }
}

pub struct StorageBackedJobRunner {
    storage: Arc<Storage>,
    queue: Arc<PersistentJobQueue>,
    canonicalizer: Arc<dyn Canonicalizer>,
    fast_embedder: Arc<dyn Embedder>,
    quality_embedder: Option<Arc<dyn Embedder>>,
    vector_sink: Arc<dyn EmbeddingVectorSink>,
    config: PipelineConfig,
    metrics: Arc<PipelineMetrics>,
}

/// One admitted input and the exact queue attempt that may publish its response.
struct PreparedEmbeddingJob<'a> {
    claim: &'a ClaimedJob,
    content_hash: [u8; 32],
    text: String,
    correlation_id: String,
    started: Instant,
    embedder: Arc<dyn Embedder>,
}

impl std::fmt::Debug for StorageBackedJobRunner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StorageBackedJobRunner")
            .field("config", &self.config)
            .field("fast_embedder_id", &self.fast_embedder.id())
            .field(
                "quality_embedder_id",
                &self.quality_embedder.as_ref().map(|embedder| embedder.id()),
            )
            .finish_non_exhaustive()
    }
}

impl StorageBackedJobRunner {
    #[must_use]
    pub fn new(
        storage: Arc<Storage>,
        queue: Arc<PersistentJobQueue>,
        canonicalizer: Arc<dyn Canonicalizer>,
        fast_embedder: Arc<dyn Embedder>,
        vector_sink: Arc<dyn EmbeddingVectorSink>,
    ) -> Self {
        Self {
            storage,
            queue,
            canonicalizer,
            fast_embedder,
            quality_embedder: None,
            vector_sink,
            config: PipelineConfig::default(),
            metrics: Arc::new(PipelineMetrics::default()),
        }
    }

    #[must_use]
    pub fn with_quality_embedder(mut self, quality_embedder: Arc<dyn Embedder>) -> Self {
        self.quality_embedder = Some(quality_embedder);
        self
    }

    #[must_use]
    pub fn with_config(mut self, config: PipelineConfig) -> Self {
        self.config = config;
        self
    }

    #[must_use]
    pub fn with_metrics(mut self, metrics: Arc<PipelineMetrics>) -> Self {
        self.metrics = metrics;
        self
    }

    #[must_use]
    pub const fn config(&self) -> &PipelineConfig {
        &self.config
    }

    #[must_use]
    pub fn metrics(&self) -> &PipelineMetrics {
        self.metrics.as_ref()
    }

    /// Canonicalize source text once, then retain and enqueue that exact input.
    /// Call [`Self::ingest_canonical`] when the caller has already prepared the
    /// embedding text with its indexing canonicalizer.
    pub fn ingest(&self, mut request: IngestRequest) -> SearchResult<IngestResult> {
        ensure_non_empty(&request.doc_id, "doc_id")?;
        request.text = self.canonicalizer.canonicalize(&request.text);
        self.ingest_canonical(request)
    }

    /// Retain and enqueue caller-prepared canonical embedding text unchanged.
    ///
    /// The caller owns source decoding and must use the canonicalization profile
    /// associated with its index and producer. Canonicalization is not idempotent:
    /// a second pass can strip operators and link syntax
    /// preserved inside fenced code. The supplied text therefore supplies both
    /// the persisted input and its deduplication hash without another transform.
    /// All document, queue, backpressure, and empty-input rules are shared with
    /// [`Self::ingest`]; workers read the retained input without canonicalizing it.
    #[allow(clippy::too_many_lines)]
    pub fn ingest_canonical(&self, request: IngestRequest) -> SearchResult<IngestResult> {
        ensure_non_empty(&request.doc_id, "doc_id")?;
        let correlation_id = resolve_correlation_id(&request.doc_id, request.correlation_id);

        self.metrics
            .total_ingest_calls
            .fetch_add(1, Ordering::Relaxed);

        let canonical_text = request.text;
        if canonical_text.trim().is_empty() {
            self.metrics
                .total_ingest_skipped
                .fetch_add(1, Ordering::Relaxed);
            tracing::info!(
                target: "frankensearch.storage.pipeline",
                stage = "ingest",
                doc_id = %request.doc_id,
                correlation_id = %correlation_id,
                action = "skip_empty_canonical_text",
                "document ingest skipped"
            );
            return Ok(IngestResult {
                doc_id: request.doc_id,
                action: IngestAction::Skipped {
                    reason: "empty_canonical_text".to_owned(),
                },
                fast_job_enqueued: false,
                quality_job_enqueued: false,
                correlation_id,
            });
        }

        /* Backpressure check moved inside transaction for TOCTOU safety */

        let now_ms = unix_timestamp_ms()?;
        let content_hash = ContentHasher::hash(&canonical_text);
        // Reuse the digest for the hex form instead of running SHA-256 a second time
        // (`hash_hex` would re-hash `canonical_text`). Byte-identical hex, one hash per doc.
        let content_hash_hex = ContentHasher::to_hex(&content_hash);
        let preview = truncate_chars(&canonical_text, MAX_CONTENT_PREVIEW_CHARS);
        // ASCII fast-path: for ASCII text the char count equals the byte length, and `str::is_ascii`
        // is a SIMD byte scan far cheaper than `chars().count()`'s per-char count. Non-ASCII falls
        // back. Identical result for every input (`content_char_len_matches_slow`).
        let content_length = content_char_len(&canonical_text);
        let metadata = Some(with_correlation_metadata(request.metadata, &correlation_id));
        let document = DocumentRecord {
            doc_id: request.doc_id.clone(),
            source_path: request.source_path,
            content_preview: preview,
            content_hash,
            content_length,
            created_at: now_ms,
            updated_at: now_ms,
            metadata,
        };
        let fast_embedder_id = self.fast_embedder.id().to_owned();
        let maybe_quality_embedder_id = self
            .quality_embedder
            .as_ref()
            .map(|embedder| embedder.id().to_owned());

        let quality_requested = request.enqueue_quality
            && maybe_quality_embedder_id.as_deref() != Some(fast_embedder_id.as_str());

        let tx_result = self.storage.transaction(|conn| {
            let fast_dedup =
                dedup_state_for_doc(conn, &request.doc_id, &content_hash, &fast_embedder_id)?;
            let quality_dedup = if quality_requested {
                if let Some(quality_embedder_id) = maybe_quality_embedder_id.as_deref() {
                    Some(dedup_state_for_doc(
                        conn,
                        &request.doc_id,
                        &content_hash,
                        quality_embedder_id,
                    )?)
                } else {
                    None
                }
            } else {
                None
            };

            let fast_needs_enqueue = fast_dedup.state != DedupState::Unchanged;
            let quality_needs_enqueue =
                quality_dedup.is_some_and(|q| q.state != DedupState::Unchanged);

            if !fast_needs_enqueue && !quality_needs_enqueue {
                upsert_document(conn, &document)?;
                // Re-ingestion also backfills legacy preview-only records,
                // without duplicating already active or completed jobs.
                upsert_document_content(conn, &document, &canonical_text)?;
                return Ok(IngestTxResult {
                    action: IngestAction::Unchanged,
                    fast_job_enqueued: false,
                    quality_job_enqueued: false,
                });
            }

            let ready_params = [SqliteValue::Integer(now_ms)];
            // Avoid `SELECT COUNT(*) FROM embedding_jobs WHERE status = 'pending' AND submitted_at <= ?1`
            // until upstream fsqlite fixes its partial-index COUNT(*) conjunct double-count bug on
            // `idx_jobs_pending` (WHERE status = 'pending'), which dropped `submitted_at <= ?1`.
            let ready_rows = conn.query_with_params_sync(
                "SELECT COALESCE(SUM(CASE WHEN submitted_at <= ?1 THEN 1 ELSE 0 END), 0) \
                 FROM embedding_jobs WHERE status = 'pending';",
                &ready_params,
            )
                .map_err(map_storage_error)?;
            let ready_pending = if let Some(row) = ready_rows.first() {
                usize::try_from(row_i64(row, 0, "embedding_jobs.ready_pending")?)
                    .unwrap_or(usize::MAX)
            } else {
                0
            };

            if ready_pending > self.queue.config().backpressure_threshold {
                return Err(SearchError::QueueFull {
                    pending: ready_pending,
                    capacity: self.queue.config().backpressure_threshold,
                });
            }

            upsert_document(conn, &document)?;
            upsert_document_content(conn, &document, &canonical_text)?;

            if fast_dedup.state == DedupState::Changed {
                reset_embedding_status(conn, &request.doc_id)?;
            }

            let _ = record_content_hash(conn, &content_hash_hex, &request.doc_id, now_ms)?;

            let fast_job_enqueued = if fast_needs_enqueue {
                let fast_request = EnqueueRequest::new(
                    request.doc_id.clone(),
                    fast_embedder_id.clone(),
                    content_hash,
                    self.config.fast_priority,
                );
                let fast_outcome =
                    enqueue_inner(conn, &fast_request, now_ms, self.queue.config().max_retries)?;
                matches!(
                    fast_outcome,
                    EnqueueOutcome::Inserted | EnqueueOutcome::Replaced
                )
            } else {
                false
            };

            let mut quality_job_enqueued = false;
            if quality_needs_enqueue {
                if let Some(quality_embedder_id) = maybe_quality_embedder_id.as_ref() {
                    let quality_request = EnqueueRequest::new(
                        request.doc_id.clone(),
                        quality_embedder_id.clone(),
                        content_hash,
                        self.config.quality_priority,
                    );
                    let quality_outcome = enqueue_inner(
                        conn,
                        &quality_request,
                        now_ms,
                        self.queue.config().max_retries,
                    )?;
                    quality_job_enqueued = matches!(
                        quality_outcome,
                        EnqueueOutcome::Inserted | EnqueueOutcome::Replaced
                    );
                }
            }

            let action = match fast_dedup.state {
                DedupState::New => IngestAction::New,
                DedupState::Changed => IngestAction::Updated,
                DedupState::Unchanged => IngestAction::Unchanged,
            };

            Ok(IngestTxResult {
                action,
                fast_job_enqueued,
                quality_job_enqueued,
            })
        })?;

        self.record_ingest_metrics(&tx_result);

        tracing::info!(
            target: "frankensearch.storage.pipeline",
            stage = "ingest",
            event = "document_ingested",
            doc_id = %request.doc_id,
            correlation_id = %correlation_id,
            action = %ingest_action_name(&tx_result.action),
            content_hash = %content_hash_hex,
            fast_job_enqueued = tx_result.fast_job_enqueued,
            quality_job_enqueued = tx_result.quality_job_enqueued,
            "document ingest completed"
        );

        Ok(IngestResult {
            doc_id: request.doc_id,
            action: tx_result.action,
            fast_job_enqueued: tx_result.fast_job_enqueued,
            quality_job_enqueued: tx_result.quality_job_enqueued,
            correlation_id,
        })
    }

    pub fn ingest_batch(&self, requests: &[IngestRequest]) -> SearchResult<BatchIngestResult> {
        let mut summary = BatchIngestResult {
            requested: requests.len(),
            ..BatchIngestResult::default()
        };
        for request in requests {
            let result = self.ingest(request.clone())?;
            match result.action {
                IngestAction::New => summary.inserted += 1,
                IngestAction::Updated => summary.updated += 1,
                IngestAction::Unchanged => summary.unchanged += 1,
                IngestAction::Skipped { .. } => summary.skipped += 1,
            }
            if result.fast_job_enqueued {
                summary.fast_jobs_enqueued += 1;
            }
            if result.quality_job_enqueued {
                summary.quality_jobs_enqueued += 1;
            }
        }
        Ok(summary)
    }

    /// Process a bounded set of claimed jobs, using native bound batches when
    /// the selected producer declares them equivalent to its single operation.
    ///
    /// Only consecutive jobs for the same producer are grouped, preserving
    /// queue priority and input order. Each response still passes its own
    /// claim, input-revision, identity and sink-admission checks. Input-specific
    /// batch failures are split through the same producer so healthy neighbors
    /// can complete; protocol and identity refusals never trigger that fallback.
    #[allow(clippy::too_many_lines, clippy::future_not_send)]
    pub async fn process_batch(
        &self,
        cx: &Cx,
        worker_id: &str,
    ) -> SearchResult<BatchProcessResult> {
        ensure_non_empty(worker_id, "worker_id")?;
        pipeline_checkpoint(cx, "storage.pipeline.process_batch")?;
        let total_start = Instant::now();
        let claimed = self
            .queue
            .claim_batch(worker_id, self.config.process_batch_size)?;
        let mut result = BatchProcessResult {
            jobs_claimed: claimed.len(),
            ..BatchProcessResult::default()
        };

        if claimed.is_empty() {
            result.total_time = total_start.elapsed();
            return Ok(result);
        }

        self.metrics
            .total_jobs_claimed
            .fetch_add(usize_to_u64(claimed.len()), Ordering::Relaxed);

        let embed_start = Instant::now();
        let mut cursor = 0;
        let mut carried: Option<PreparedEmbeddingJob<'_>> = None;
        while carried.is_some() || cursor < claimed.len() {
            let first = if let Some(first) = carried.take() {
                first
            } else {
                let job = &claimed[cursor];
                cursor += 1;
                let Some(first) = self.prepare_embedding_job(cx, worker_id, job, &mut result)?
                else {
                    continue;
                };
                first
            };
            let job = first.claim;
            let embedder = Arc::clone(&first.embedder);
            if !embedder.bound_batch_is_native() {
                let response = embed_for_persistence(cx, embedder.as_ref(), &first.text).await;
                self.finish_embedding_job(cx, worker_id, &first, response.as_ref(), &mut result)?;
                continue;
            }

            // Do not reorder priorities or combine independently selected
            // producers. The queue's bounded claim set also bounds residency.
            let mut prepared_bytes = first.text.len();
            let mut prepared = vec![first];
            while let Some(next) = claimed.get(cursor)
                && next.embedder_id == job.embedder_id
                && prepared_bytes < MAX_NATIVE_BATCH_INPUT_BYTES
            {
                cursor += 1;
                if let Some(next) = self.prepare_embedding_job(cx, worker_id, next, &mut result)? {
                    let combined = prepared_bytes.saturating_add(next.text.len());
                    if combined > MAX_NATIVE_BATCH_INPUT_BYTES {
                        carried = Some(next);
                        break;
                    }
                    prepared_bytes = combined;
                    prepared.push(next);
                }
            }
            // Preparing a later source can take time or invoke a custom
            // canonicalizer. Recheck every earlier attempt before batching
            // its retained input, as well as again after inference.
            let mut admitted = Vec::with_capacity(prepared.len());
            for job in prepared {
                pipeline_checkpoint(cx, "storage.pipeline.batch_admission")?;
                if record_claim_outcome(
                    job.claim,
                    self.queue.check_claim(job.claim, Some(&job.content_hash))?,
                    &mut result,
                )
                .is_some()
                {
                    admitted.push(job);
                }
            }
            if admitted.is_empty() {
                continue;
            }
            let texts: Vec<_> = admitted.iter().map(|job| job.text.as_str()).collect();
            let mut owned = vec![true; admitted.len()];
            let responses = embed_batch_for_persistence(cx, embedder.as_ref(), &texts, |slot| {
                pipeline_checkpoint(cx, "storage.pipeline.batch_attempt_admission")?;
                let job = &admitted[slot];
                if owned[slot] {
                    owned[slot] = record_claim_outcome(
                        job.claim,
                        self.queue.check_claim(job.claim, Some(&job.content_hash))?,
                        &mut result,
                    )
                    .is_some();
                }
                Ok(owned[slot])
            })
            .await;
            match responses {
                Ok(responses) => {
                    for (job, response) in admitted.iter().zip(&responses) {
                        if let Some(response) = response {
                            self.finish_embedding_job(
                                cx,
                                worker_id,
                                job,
                                response.as_ref(),
                                &mut result,
                            )?;
                        }
                    }
                }
                Err(BatchInferenceError::Admission(error)) => return Err(error),
                Err(BatchInferenceError::Inference(error @ SearchError::Cancelled { .. })) => {
                    return Err(error);
                }
                Err(BatchInferenceError::Inference(error)) => {
                    for (job, owned) in admitted.iter().zip(&owned) {
                        if *owned {
                            self.finish_embedding_job(
                                cx,
                                worker_id,
                                job,
                                Err(&error),
                                &mut result,
                            )?;
                        }
                    }
                }
            }
        }

        result.embed_time = embed_start.elapsed();
        result.total_time = total_start.elapsed();
        self.record_process_metrics(&result);
        Ok(result)
    }

    #[allow(clippy::too_many_lines)]
    fn prepare_embedding_job<'a>(
        &self,
        cx: &Cx,
        worker_id: &str,
        job: &'a ClaimedJob,
        result: &mut BatchProcessResult,
    ) -> SearchResult<Option<PreparedEmbeddingJob<'a>>> {
        pipeline_checkpoint(cx, "storage.pipeline.process_batch")?;
        let started = Instant::now();
        // Claimed batches may outlive their leases while an earlier item
        // awaits inference. Bind this exact attempt to the current catalog
        // hash before resolving a producer or reading embedding input.
        let Some(doc) = record_claim_outcome(job, self.queue.check_claim(job, None)?, result)
        else {
            return Ok(None);
        };
        let correlation_id = extract_correlation_id(doc.metadata.as_ref())
            .unwrap_or_else(|| fallback_correlation_id(&job.doc_id));
        let input =
            resolve_embedding_text(self.storage.connection(), self.canonicalizer.as_ref(), &doc);
        pipeline_checkpoint(cx, "storage.pipeline.input_admitted")?;
        let text = match input {
            Ok(text) => text,
            Err(error) => {
                if self.handle_job_failure(job, &doc.content_hash, &error, result)? {
                    tracing::warn!(
                        target: "frankensearch.storage.pipeline",
                        stage = "resolve_input",
                        worker_id,
                        doc_id = %job.doc_id,
                        error = %error,
                        "exact embedding input unavailable; no vector was persisted"
                    );
                }
                return Ok(None);
            }
        };
        let skip = if text.trim().is_empty() {
            Some(("empty content preview", "empty_content_preview"))
        } else if is_hash_embedder(&job.embedder_id) {
            Some((
                "hash embeddings computed on-the-fly",
                "hash_embedder_on_the_fly",
            ))
        } else {
            None
        };
        if let Some((skip_reason, reason)) = skip {
            if record_claim_outcome(
                job,
                self.queue.skip(job, &doc.content_hash, skip_reason)?,
                result,
            )
            .is_some()
            {
                result.jobs_skipped += 1;
                tracing::info!(
                    target: "frankensearch.storage.pipeline",
                    stage = "process_batch",
                    worker_id,
                    correlation_id = %correlation_id,
                    doc_id = %job.doc_id,
                    embedder_id = %job.embedder_id,
                    reason,
                    "embedding job skipped"
                );
            }
            return Ok(None);
        }
        let embedder = match self.embedder_for_id(&job.embedder_id) {
            Ok(embedder) => embedder,
            Err(error) => {
                if self.handle_job_failure(job, &doc.content_hash, &error, result)? {
                    tracing::warn!(
                        target: "frankensearch.storage.pipeline",
                        stage = "process_batch",
                        worker_id,
                        doc_id = %job.doc_id,
                        embedder_id = %job.embedder_id,
                        error = %error,
                        "failed to resolve embedder for queued job"
                    );
                }
                return Ok(None);
            }
        };
        Ok(Some(PreparedEmbeddingJob {
            claim: job,
            content_hash: doc.content_hash,
            text,
            correlation_id,
            started,
            embedder,
        }))
    }

    #[allow(clippy::too_many_lines)]
    fn finish_embedding_job(
        &self,
        cx: &Cx,
        worker_id: &str,
        prepared: &PreparedEmbeddingJob<'_>,
        response: Result<&IdentityBoundEmbedding, &SearchError>,
        result: &mut BatchProcessResult,
    ) -> SearchResult<()> {
        pipeline_checkpoint(cx, "storage.pipeline.embedding_admitted")?;
        if let Err(SearchError::Cancelled { phase, reason }) = response {
            return Err(SearchError::Cancelled {
                phase: phase.clone(),
                reason: reason.clone(),
            });
        }
        let job = prepared.claim;
        let content_hash = &prepared.content_hash;
        let correlation_id = &prepared.correlation_id;
        // Cancellation wins before stale attempts are retired. A late success
        // or failure cannot complete or fail a successor's work.
        if record_claim_outcome(
            job,
            self.queue.check_claim(job, Some(content_hash))?,
            result,
        )
        .is_none()
        {
            return Ok(());
        }
        let embedding = match response {
            Ok(embedding) => embedding,
            Err(error) => {
                if self.handle_job_failure(job, content_hash, error, result)? {
                    tracing::warn!(
                        target: "frankensearch.storage.pipeline",
                        stage = "embed",
                        worker_id,
                        correlation_id = %correlation_id,
                        doc_id = %job.doc_id,
                        embedder_id = %job.embedder_id,
                        error = %error,
                        "embedding inference failed"
                    );
                }
                return Ok(());
            }
        };
        // Reject unusable rows before any sink sees them (bd-tqhc).
        let norm_sq: f32 = embedding.values.iter().map(|value| value * value).sum();
        if embedding.values.iter().any(|value| !value.is_finite())
            || norm_sq == 0.0
            || !norm_sq.is_finite()
        {
            let error = SearchError::InvalidConfig {
                field: "embedding".to_owned(),
                value: "<unusable vector>".to_owned(),
                reason: "embedding must be finite with non-zero norm; refusing to persist \
                         an unsearchable record"
                    .to_owned(),
            };
            if self.handle_job_failure(job, content_hash, &error, result)? {
                tracing::warn!(
                    target: "frankensearch.storage.pipeline",
                    stage = "validate",
                    worker_id,
                    correlation_id = %correlation_id,
                    doc_id = %job.doc_id,
                    embedder_id = %job.embedder_id,
                    "embedder produced an unusable (zero-norm or non-finite) vector; \
                     job failed without persisting"
                );
            }
            return Ok(());
        }

        pipeline_checkpoint(cx, "storage.pipeline.persist")?;
        let request = ClaimedEmbeddingWrite::new(cx, &self.queue, job, content_hash, embedding);
        // Recheck the exact attempt under the sink's writer lock, not only
        // before waiting for it.
        let write_result = self.vector_sink.persist(&request);
        // A synchronous sink can cancel even while returning success or an
        // ordinary error. Already-written bytes cannot be rolled back.
        pipeline_checkpoint(cx, "storage.pipeline.persisted")?;
        let outcome = match write_result {
            Ok(outcome) => outcome,
            Err(error) => {
                if matches!(error, SearchError::Cancelled { .. }) {
                    return Err(error);
                }
                if self.handle_job_failure(job, content_hash, &error, result)? {
                    tracing::warn!(
                        target: "frankensearch.storage.pipeline",
                        stage = "persist",
                        worker_id,
                        correlation_id = %correlation_id,
                        doc_id = %job.doc_id,
                        embedder_id = %job.embedder_id,
                        error = %error,
                        "embedding persistence failed"
                    );
                }
                return Ok(());
            }
        };
        if record_claim_outcome(job, outcome, result).is_none() {
            return Ok(());
        }
        // The external sink is not transactional with catalog completion.
        if record_claim_outcome(job, self.queue.complete(job, content_hash)?, result).is_none() {
            return Ok(());
        }
        result.jobs_completed += 1;
        tracing::info!(
            target: "frankensearch.storage.pipeline",
            stage = "complete",
            event = "job_completed",
            worker_id,
            correlation_id = %correlation_id,
            job_id = job.job_id,
            doc_id = %job.doc_id,
            embedder_id = %job.embedder_id,
            duration_ms = duration_as_u64(prepared.started.elapsed().as_millis()),
            "embedding job completed"
        );
        Ok(())
    }

    #[allow(clippy::future_not_send)]
    pub async fn run_worker(
        &self,
        cx: &Cx,
        worker_id: &str,
        shutdown: &AtomicBool,
    ) -> SearchResult<WorkerReport> {
        ensure_non_empty(worker_id, "worker_id")?;

        let reclaimed = self.queue.reclaim_stale_jobs()?;
        self.metrics
            .total_reclaimed
            .fetch_add(usize_to_u64(reclaimed), Ordering::Relaxed);
        if reclaimed > 0 {
            tracing::warn!(
                target: "frankensearch.storage.pipeline",
                stage = "startup",
                event = "crash_recovery",
                worker_id,
                recovered_job_count = reclaimed,
                "reclaimed stale embedding jobs on worker startup"
            );
        }

        let mut report = WorkerReport {
            reclaimed_on_startup: reclaimed,
            ..WorkerReport::default()
        };
        let mut idle_cycles = 0_usize;

        while !shutdown.load(Ordering::Relaxed) {
            pipeline_checkpoint(cx, "storage.pipeline.run_worker")?;
            let batch = self.process_batch(cx, worker_id).await?;
            if batch.jobs_claimed == 0 {
                idle_cycles += 1;
                report.idle_cycles = idle_cycles;
                if self
                    .config
                    .worker_max_idle_cycles
                    .is_some_and(|limit| idle_cycles >= limit)
                {
                    break;
                }
                asupersync::time::sleep(
                    cx.now(),
                    Duration::from_millis(self.config.worker_idle_sleep_ms),
                )
                .await;
                continue;
            }

            idle_cycles = 0;
            report.batches_processed += 1;
            report.jobs_completed += batch.jobs_completed;
            report.jobs_failed += batch.jobs_failed;
            report.jobs_skipped += batch.jobs_skipped;
            report.jobs_suppressed += batch.jobs_suppressed;
            report.terminal_failures_encountered += batch.terminal_failures;
        }

        tracing::info!(
            target: "frankensearch.storage.pipeline",
            stage = "worker_exit",
            worker_id,
            reclaimed_on_startup = report.reclaimed_on_startup,
            batches_processed = report.batches_processed,
            jobs_completed = report.jobs_completed,
            jobs_failed = report.jobs_failed,
            jobs_skipped = report.jobs_skipped,
            jobs_suppressed = report.jobs_suppressed,
            terminal_failures_encountered = report.terminal_failures_encountered,
            idle_cycles = report.idle_cycles,
            "storage-backed embedding worker exited"
        );

        Ok(report)
    }

    fn embedder_for_id(&self, embedder_id: &str) -> SearchResult<Arc<dyn Embedder>> {
        if self.fast_embedder.id() == embedder_id {
            return Ok(Arc::clone(&self.fast_embedder));
        }
        if let Some(quality) = self.quality_embedder.as_ref()
            && quality.id() == embedder_id
        {
            return Ok(Arc::clone(quality));
        }
        Err(pipeline_error(format!(
            "no embedder configured for queued embedder_id {embedder_id:?}"
        )))
    }

    /// Record a failure only while this exact attempt still owns the current
    /// document version. Queue and catalog updates commit together; database
    /// errors propagate without being reclassified as terminal job failures.
    /// Returns whether the failure was applied, rather than locally suppressed.
    fn handle_job_failure(
        &self,
        job: &crate::ClaimedJob,
        document_hash: &[u8; 32],
        error: &SearchError,
        result: &mut BatchProcessResult,
    ) -> SearchResult<bool> {
        let outcome = self.queue.fail(job, document_hash, &error.to_string())?;
        let Some(failure) = record_claim_outcome(job, outcome, result) else {
            return Ok(false);
        };
        result.jobs_failed += 1;
        if matches!(failure, crate::job_queue::FailResult::TerminalFailed { .. }) {
            result.terminal_failures += 1;
        }
        Ok(true)
    }

    fn record_ingest_metrics(&self, tx_result: &IngestTxResult) {
        match tx_result.action {
            IngestAction::New => {
                self.metrics
                    .total_ingest_inserted
                    .fetch_add(1, Ordering::Relaxed);
            }
            IngestAction::Updated => {
                self.metrics
                    .total_ingest_updated
                    .fetch_add(1, Ordering::Relaxed);
            }
            IngestAction::Unchanged => {
                self.metrics
                    .total_ingest_unchanged
                    .fetch_add(1, Ordering::Relaxed);
            }
            IngestAction::Skipped { .. } => {
                self.metrics
                    .total_ingest_skipped
                    .fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    fn record_process_metrics(&self, result: &BatchProcessResult) {
        self.metrics
            .total_jobs_completed
            .fetch_add(usize_to_u64(result.jobs_completed), Ordering::Relaxed);
        self.metrics
            .total_jobs_failed
            .fetch_add(usize_to_u64(result.jobs_failed), Ordering::Relaxed);
        self.metrics
            .total_jobs_skipped
            .fetch_add(usize_to_u64(result.jobs_skipped), Ordering::Relaxed);
        self.metrics
            .total_jobs_suppressed
            .fetch_add(usize_to_u64(result.jobs_suppressed), Ordering::Relaxed);

        let embed_time_us = duration_as_u64(result.embed_time.as_micros());
        self.metrics
            .total_embed_time_us
            .fetch_add(embed_time_us, Ordering::Relaxed);
    }
}

fn record_claim_outcome<T>(
    job: &crate::ClaimedJob,
    outcome: ClaimOutcome<T>,
    result: &mut BatchProcessResult,
) -> Option<T> {
    let reason = match outcome {
        ClaimOutcome::Applied(value) => return Some(value),
        ClaimOutcome::LostClaim => "claim_lost",
        ClaimOutcome::Superseded => "attempt_superseded",
    };
    result.jobs_suppressed += 1;
    tracing::info!(
        target: "frankensearch.storage.pipeline",
        stage = "claim_admission",
        worker_id = %job.worker_id,
        job_id = job.job_id,
        claim_epoch = job.claim_epoch,
        doc_id = %job.doc_id,
        embedder_id = %job.embedder_id,
        reason,
        "embedding attempt suppressed without changing newer work"
    );
    None
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DedupState {
    New,
    Changed,
    Unchanged,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DedupCheckResult {
    state: DedupState,
    had_existing_row: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct IngestTxResult {
    action: IngestAction,
    fast_job_enqueued: bool,
    quality_job_enqueued: bool,
}

fn dedup_state_for_doc(
    conn: &AsyncConnection,
    doc_id: &str,
    new_hash: &[u8; 32],
    embedder_id: &str,
) -> SearchResult<DedupCheckResult> {
    let params = [
        SqliteValue::Text(doc_id.to_owned().into()),
        SqliteValue::Text(embedder_id.to_owned().into()),
    ];
    // A known obsolete attempt does not cover the catalog's current revision.
    // Otherwise an external catalog update followed by ingest would skip the
    // replacement, and the worker would retire the sole remaining stale job.
    // Unknown legacy hashes still bind to the current document before inference.
    let rows = conn
        .query_with_params_sync(
            "SELECT d.content_hash, e.status, j.job_id \
     FROM documents d \
     LEFT JOIN embedding_status e \
       ON d.doc_id = e.doc_id AND e.embedder_id = ?2 \
     LEFT JOIN embedding_jobs j \
       ON d.doc_id = j.doc_id \
      AND j.embedder_id = ?2 \
      AND j.status IN ('pending', 'processing') \
      AND (j.content_hash IS NULL OR j.content_hash = d.content_hash) \
     WHERE d.doc_id = ?1 \
     LIMIT 1;",
            &params,
        )
        .map_err(map_storage_error)?;
    let Some(row) = rows.first() else {
        return Ok(DedupCheckResult {
            state: DedupState::New,
            had_existing_row: false,
        });
    };

    let existing_hash = row_blob_32(row, 0, "documents.content_hash")?;
    if &existing_hash != new_hash {
        return Ok(DedupCheckResult {
            state: DedupState::Changed,
            had_existing_row: true,
        });
    }

    let raw_status = row_optional_text(row, 1)?;
    let status = raw_status.as_deref().and_then(EmbeddingStatus::from_str);
    let has_active_job = match row.get(2) {
        Some(SqliteValue::Integer(_)) => true,
        Some(SqliteValue::Null) | None => false,
        Some(other) => {
            return Err(pipeline_error(format!(
                "unexpected type for dedup active-job flag: {other:?}"
            )));
        }
    };
    let state = if has_active_job {
        DedupState::Unchanged
    } else {
        match status {
            Some(EmbeddingStatus::Embedded | EmbeddingStatus::Skipped) => DedupState::Unchanged,
            Some(EmbeddingStatus::Pending | EmbeddingStatus::Failed) | None => DedupState::New,
        }
    };

    Ok(DedupCheckResult {
        state,
        had_existing_row: true,
    })
}

fn reset_embedding_status(conn: &AsyncConnection, doc_id: &str) -> SearchResult<()> {
    let params = [SqliteValue::Text(doc_id.to_owned().into())];
    conn.execute_with_params_sync("DELETE FROM embedding_status WHERE doc_id = ?1;", &params)
        .map_err(map_storage_error)?;
    Ok(())
}

fn with_correlation_metadata(metadata: Option<Value>, correlation_id: &str) -> Value {
    let mut object = match metadata {
        Some(Value::Object(map)) => map,
        Some(other) => {
            let mut map = Map::new();
            map.insert("payload".to_owned(), other);
            map
        }
        None => Map::new(),
    };
    object.insert(
        CORRELATION_METADATA_KEY.to_owned(),
        Value::String(correlation_id.to_owned()),
    );
    Value::Object(object)
}

fn extract_correlation_id(metadata: Option<&Value>) -> Option<String> {
    metadata?
        .as_object()?
        .get(CORRELATION_METADATA_KEY)?
        .as_str()
        .map(ToOwned::to_owned)
}

fn resolve_correlation_id(doc_id: &str, correlation_id: Option<String>) -> String {
    match correlation_id {
        Some(correlation_id) if !correlation_id.trim().is_empty() => correlation_id,
        _ => fallback_correlation_id(doc_id),
    }
}

fn fallback_correlation_id(doc_id: &str) -> String {
    let millis = unix_timestamp_ms().unwrap_or(0);
    format!("ingest-{doc_id}-{millis}")
}

fn ingest_action_name(action: &IngestAction) -> &'static str {
    match action {
        IngestAction::New => "new",
        IngestAction::Updated => "updated",
        IngestAction::Unchanged => "unchanged",
        IngestAction::Skipped { .. } => "skipped",
    }
}

fn ensure_non_empty(value: &str, field: &str) -> SearchResult<()> {
    if value.trim().is_empty() {
        return Err(pipeline_error(format!("{field} must not be empty")));
    }
    Ok(())
}

fn pipeline_error(message: impl Into<String>) -> SearchError {
    SearchError::SubsystemError {
        subsystem: PIPELINE_SUBSYSTEM,
        source: Box::new(io::Error::other(message.into())),
    }
}

fn is_hash_embedder(embedder_id: &str) -> bool {
    frankensearch_core::is_hash_generation_id(embedder_id)
}

/// Resolve the exact canonical input, not merely a plausible source of text.
///
/// New ingests retain their canonical bytes in the catalog transaction. Older
/// rows may be recovered from a complete preview or a bounded external file,
/// but only if both the digest and character count match the captured revision.
/// Retained content is already canonical: re-running a changed canonicalizer
/// here would silently change the input associated with that revision.
fn resolve_embedding_text(
    conn: &AsyncConnection,
    canonicalizer: &dyn Canonicalizer,
    doc: &DocumentRecord,
) -> SearchResult<String> {
    if let Some(text) = read_document_content(conn, doc)? {
        return Ok(text);
    }
    if verify_document_text(doc, &doc.content_preview).is_ok() {
        return Ok(doc.content_preview.clone());
    }
    let path = doc.source_path.as_deref().ok_or_else(|| {
        pipeline_error(format!(
            "full canonical input for {} was not retained; re-ingest the document",
            doc.doc_id
        ))
    })?;
    let raw = read_source_text_with_limit(path, MAX_SOURCE_FILE_BYTES).map_err(|error| {
        pipeline_error(format!(
            "cannot recover full canonical input for {}: {error}",
            doc.doc_id
        ))
    })?;
    let text = canonicalizer.canonicalize(&raw);
    verify_document_text(doc, &text)?;
    Ok(text)
}

fn read_source_text_with_limit(path: &str, max_bytes: usize) -> io::Result<String> {
    let max_bytes_u64 = u64::try_from(max_bytes).unwrap_or(u64::MAX);
    let metadata = std::fs::metadata(path)?;
    if metadata.len() > max_bytes_u64 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("source file exceeds {max_bytes} bytes"),
        ));
    }

    let initial_capacity = usize::try_from(metadata.len())
        .unwrap_or(max_bytes)
        .min(max_bytes);
    let mut bytes = Vec::with_capacity(initial_capacity);
    let file = std::fs::File::open(path)?;
    file.take(max_bytes_u64.saturating_add(1))
        .read_to_end(&mut bytes)?;
    if bytes.len() > max_bytes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("source file exceeds {max_bytes} bytes"),
        ));
    }

    String::from_utf8(bytes).map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))
}

/// Truncate to the first `max_chars` characters.
///
/// `char_indices().nth(max_chars)` finds the byte offset of the `max_chars`-th char while walking
/// AT MOST `max_chars + 1` chars, so a long document truncated to a short preview no longer decodes
/// the whole string just to learn it is over the limit (the former `chars().count()` walked every
/// char, then `take(max_chars)` walked again). Byte-identical for every input
/// (`truncate_chars_matches_slow`).
#[doc(hidden)]
#[must_use]
pub fn truncate_chars(value: &str, max_chars: usize) -> String {
    match value.char_indices().nth(max_chars) {
        Some((byte_idx, _)) => value[..byte_idx].to_owned(),
        None => value.to_owned(),
    }
}

/// Pre-lever truncation (`chars().count()` then `take`), retained for the same-binary A/B and the
/// byte-identity parity test.
#[cfg(any(test, feature = "bench-internals"))]
#[doc(hidden)]
#[must_use]
pub fn truncate_chars_slow(value: &str, max_chars: usize) -> String {
    if value.chars().count() <= max_chars {
        return value.to_owned();
    }
    value.chars().take(max_chars).collect()
}

/// Character count with an ASCII fast-path (`is_ascii` ⇒ byte length). Byte-identical to
/// `chars().count()` for every input (`content_char_len_matches_slow`).
#[doc(hidden)]
#[must_use]
pub fn content_char_len(text: &str) -> usize {
    if text.is_ascii() {
        text.len()
    } else {
        text.chars().count()
    }
}

/// Pre-lever char count (`chars().count()`), retained for the same-binary A/B and the parity test.
#[cfg(any(test, feature = "bench-internals"))]
#[doc(hidden)]
#[must_use]
pub fn content_char_len_slow(text: &str) -> usize {
    text.chars().count()
}

fn unix_timestamp_ms() -> SearchResult<i64> {
    let duration = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(map_storage_error)?;
    i64::try_from(duration.as_millis())
        .map_err(|_| pipeline_error("system timestamp overflowed i64 milliseconds"))
}

fn row_optional_text(row: &fsqlite::Row, index: usize) -> SearchResult<Option<String>> {
    match row.get(index) {
        Some(SqliteValue::Text(value)) => Ok(Some(value.to_string())),
        Some(SqliteValue::Null) | None => Ok(None),
        Some(other) => Err(pipeline_error(format!(
            "unexpected optional text column type at index {index}: {other:?}"
        ))),
    }
}

fn row_blob_32(row: &fsqlite::Row, index: usize, field: &str) -> SearchResult<[u8; 32]> {
    let bytes = match row.get(index) {
        Some(SqliteValue::Blob(value)) => value,
        Some(other) => {
            return Err(pipeline_error(format!(
                "unexpected type for {field}: {other:?}"
            )));
        }
        None => return Err(pipeline_error(format!("missing column for {field}"))),
    };

    if bytes.len() != 32 {
        return Err(pipeline_error(format!(
            "{field} expected 32 bytes, found {}",
            bytes.len()
        )));
    }

    let mut out = [0_u8; 32];
    out.copy_from_slice(bytes);
    Ok(out)
}

fn pipeline_checkpoint(cx: &Cx, phase: &'static str) -> SearchResult<()> {
    cx.checkpoint().map_err(|error| SearchError::Cancelled {
        phase: phase.to_owned(),
        reason: cx
            .cancel_reason()
            .map_or_else(|| error.to_string(), |reason| reason.to_string()),
    })
}

/// Admit each real response independently of an embedder's implementation of
/// `embed_bound`: custom and remote providers may override that method. The
/// queue's operational model name cannot establish embedding compatibility.
async fn embed_for_persistence(
    cx: &Cx,
    embedder: &dyn Embedder,
    text: &str,
) -> SearchResult<IdentityBoundEmbedding> {
    pipeline_checkpoint(cx, "storage.pipeline.embed")?;
    let (expected, dimension) = capture_persistence_producer(embedder)?;

    // A remote/custom provider may park without checking the caller's context
    // or retaining its waker. Cancellation must still wake this worker and
    // drop its owned inference before leaving the claim to lease recovery.
    let response = with_cancellation(
        cx,
        "storage.pipeline.inference",
        embedder.embed_bound(cx, text),
    )
    .await;
    // Cancellation dominates both a successful response and a provider error.
    // A cancelled worker must not persist, fail, or complete a claimed job.
    pipeline_checkpoint(cx, "storage.pipeline.embed_complete")?;
    let bound = admit_persistence_embedding(response?, &expected)?;
    validate_persistence_producer(embedder, &expected, dimension)?;
    Ok(bound)
}

/// Native batching changes inference width, never response or job authority.
/// Cardinality and producer drift invalidate the entire batch before writes;
/// a malformed individual response is accounted for only against its own job.
/// An input-specific provider error is bisected through the same bound method
/// under one captured identity, with at most `2 * texts.len() - 1` attempts.
/// `None` marks a slot whose claim/input lost authority before a split attempt;
/// its caller has already recorded suppression, and must not account it again.
#[allow(clippy::future_not_send)] // Admission uses the worker's thread-local storage connection.
async fn embed_batch_for_persistence(
    cx: &Cx,
    embedder: &dyn Embedder,
    texts: &[&str],
    mut admit: impl FnMut(usize) -> SearchResult<bool>,
) -> Result<Vec<Option<SearchResult<IdentityBoundEmbedding>>>, BatchInferenceError> {
    pipeline_checkpoint(cx, "storage.pipeline.embed_batch")?;
    let (expected, dimension) = capture_persistence_producer(embedder)?;
    let mut outcomes: Vec<Option<SearchResult<IdentityBoundEmbedding>>> =
        std::iter::repeat_with(|| None).take(texts.len()).collect();
    let mut pending = vec![(0..texts.len()).collect::<Vec<_>>()];
    while let Some(slots) = pending.pop() {
        pipeline_checkpoint(cx, "storage.pipeline.batch_inference")?;
        let mut current = Vec::with_capacity(slots.len());
        for slot in slots {
            if admit(slot).map_err(BatchInferenceError::Admission)? {
                current.push(slot);
            }
        }
        if current.is_empty() {
            continue;
        }
        validate_persistence_producer(embedder, &expected, dimension)?;
        pipeline_checkpoint(cx, "storage.pipeline.batch_inference")?;
        let inputs: Vec<_> = current.iter().map(|&slot| texts[slot]).collect();
        let response = with_cancellation(
            cx,
            "storage.pipeline.batch_inference",
            embedder.embed_batch_bound(cx, &inputs),
        )
        .await;
        pipeline_checkpoint(cx, "storage.pipeline.embed_batch_complete")?;
        if let Err(error @ SearchError::Cancelled { .. }) = response {
            return Err(error.into());
        }
        // Revalidate even an ordinary failure BEFORE deciding to split. A
        // provider cannot fail under one identity and retry under another.
        validate_persistence_producer(embedder, &expected, dimension)?;
        pipeline_checkpoint(cx, "storage.pipeline.embed_batch_complete")?;
        let bound = match response {
            Ok(bound) => bound,
            Err(error) if splittable_persistence_batch_error(&error) => {
                if current.len() == 1 {
                    outcomes[current[0]] = Some(Err(error));
                } else {
                    let right = current.split_off(current.len() / 2);
                    pending.push(right);
                    pending.push(current);
                }
                continue;
            }
            Err(error) => return Err(error.into()),
        };
        if bound.len() != current.len() {
            return Err(SearchError::InvalidConfig {
                field: "storage_pipeline.embedding_batch".to_owned(),
                value: "cardinality".to_owned(),
                reason: "a native bound batch must return exactly one response per input"
                    .to_owned(),
            }
            .into());
        }
        for (slot, embedding) in current.into_iter().zip(bound) {
            pipeline_checkpoint(cx, "storage.pipeline.batch_response")?;
            outcomes[slot] = Some(admit_persistence_embedding(embedding, &expected));
        }
    }
    Ok(outcomes)
}

#[derive(Debug)]
enum BatchInferenceError {
    // Queue/read failures must propagate, not fail every job as though a
    // provider rejected its input. Cancellation keeps its original type too.
    Admission(SearchError),
    Inference(SearchError),
}

impl From<SearchError> for BatchInferenceError {
    fn from(error: SearchError) -> Self {
        Self::Inference(error)
    }
}

fn splittable_persistence_batch_error(error: &SearchError) -> bool {
    matches!(
        error,
        SearchError::EmbeddingFailed { .. } | SearchError::DimensionMismatch { .. }
    ) || matches!(error, SearchError::InvalidConfig { field, .. }
            if field == "identity_bound_embedding.values")
}

fn capture_persistence_producer(
    embedder: &dyn Embedder,
) -> SearchResult<(EmbeddingIdentityBundleV1, usize)> {
    let expected = embedder.identity()?.clone();
    expected.validate()?;
    let dimension =
        usize::try_from(expected.space.dimension).map_err(|_| SearchError::InvalidConfig {
            field: "storage_pipeline.embedding_identity".to_owned(),
            value: "dimension".to_owned(),
            reason: "declared embedding dimension does not fit usize".to_owned(),
        })?;
    if dimension != embedder.dimension()
        || expected.storage.quantization != QuantizationFormat::F32
        || !expected.storage.format.starts_with("in-memory-")
        || !matches!(
            expected.storage.endianness.as_str(),
            "native-f32-values" | "native-test-only"
        )
    {
        return Err(SearchError::InvalidConfig {
            field: "storage_pipeline.embedding_identity".to_owned(),
            value: "output_contract".to_owned(),
            reason:
                "provider must declare matching dimensions and an in-memory f32 output contract"
                    .to_owned(),
        });
    }
    Ok((expected, dimension))
}

fn admit_persistence_embedding(
    bound: IdentityBoundEmbedding,
    expected: &EmbeddingIdentityBundleV1,
) -> SearchResult<IdentityBoundEmbedding> {
    bound.validate()?;
    if &bound.identity != expected {
        return Err(SearchError::InvalidConfig {
            field: "storage_pipeline.embedding_identity".to_owned(),
            value: "response_mismatch".to_owned(),
            reason: "embedding response belongs to a different space or producer".to_owned(),
        });
    }
    Ok(bound)
}

fn validate_persistence_producer(
    embedder: &dyn Embedder,
    expected: &EmbeddingIdentityBundleV1,
    dimension: usize,
) -> SearchResult<()> {
    if embedder.identity()? != expected || embedder.dimension() != dimension {
        return Err(SearchError::InvalidConfig {
            field: "storage_pipeline.embedding_identity".to_owned(),
            value: "producer_changed".to_owned(),
            reason: "provider changed its declared identity during inference".to_owned(),
        });
    }
    Ok(())
}

fn usize_to_u64(value: usize) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

fn duration_as_u64(value: u128) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::collections::HashSet;
    use std::io::Write;
    use std::marker::PhantomData;
    use std::rc::Rc;
    use std::sync::atomic::{AtomicBool, AtomicUsize};
    use std::sync::{Arc, Mutex};

    use frankensearch_core::canonicalize::DefaultCanonicalizer;
    use frankensearch_core::traits::{ModelCategory, SearchFuture};
    use frankensearch_core::{EmbeddingIdentityBundleV1, IdentityBoundEmbedding};

    use crate::job_queue::{FailResult, JobQueueConfig};

    use super::*;

    mod revision_dedup {
        use super::*;

        fn replace_catalog(runner: &StorageBackedJobRunner, id: &str, text: &str) {
            let text = runner.canonicalizer.canonicalize(text);
            let mut doc = runner.storage.get_document(id).unwrap().unwrap();
            doc.content_preview = truncate_chars(&text, MAX_CONTENT_PREVIEW_CHARS);
            doc.content_hash = ContentHasher::hash(&text);
            doc.content_length = content_char_len(&text);
            // Exercise the supported catalog API rather than the pipeline's
            // atomic catalog-and-queue update, which already notices changes.
            assert!(runner.storage.upsert_document(&doc).unwrap());
        }

        fn jobs(runner: &StorageBackedJobRunner) -> Vec<Vec<SqliteValue>> {
            runner
                .storage
                .connection()
                .query_sync(
                    "SELECT job_id, doc_id, embedder_id, status, content_hash, claim_epoch \
                     FROM embedding_jobs ORDER BY job_id;",
                )
                .unwrap()
                .iter()
                .map(|row| {
                    (0..6)
                        .map(|column| row.get(column).unwrap().clone())
                        .collect()
                })
                .collect()
        }

        #[test]
        fn obsolete_pending_job_does_not_suppress_the_current_revision() {
            for quality in [false, true] {
                asupersync::test_utils::run_test_with_cx(|cx| async move {
                    let sink = Arc::new(InMemoryVectorSink::default());
                    let (runner, probe) = make_claim_probe_runner(quality, false, sink.clone());
                    runner
                        .ingest(IngestRequest::new("revision", "old body"))
                        .unwrap();
                    replace_catalog(&runner, "revision", "current body");

                    let result = runner
                        .ingest(IngestRequest::new("revision", "current body"))
                        .unwrap();
                    assert_eq!(result.fast_job_enqueued, !quality);
                    assert_eq!(result.quality_job_enqueued, quality);
                    assert_eq!(runner.queue.queue_depth().unwrap().pending, 1);

                    let processed = runner.process_batch(&cx, "worker").await.unwrap();
                    assert_eq!(processed.jobs_completed, 1);
                    assert_eq!(processed.jobs_suppressed + processed.jobs_failed, 0);
                    assert_eq!(probe.inputs.lock().unwrap().as_slice(), ["current body"]);
                    assert_eq!(sink.entries().len(), 1);
                    assert_catalog_status(&runner, probe.id, EmbeddingStatus::Embedded);
                });
            }
        }

        #[test]
        fn obsolete_processing_job_keeps_its_fence_but_not_enqueue_authority() {
            for quality in [false, true] {
                asupersync::test_utils::run_test_with_cx(|cx| async move {
                    let sink = Arc::new(InMemoryVectorSink::default());
                    let (runner, probe) = make_claim_probe_runner(quality, false, sink.clone());
                    runner
                        .ingest(IngestRequest::new("inflight", "old body"))
                        .unwrap();
                    let old = runner
                        .queue
                        .claim_batch("old-worker", 1)
                        .unwrap()
                        .pop()
                        .unwrap();
                    replace_catalog(&runner, "inflight", "current body");

                    let result = runner
                        .ingest(IngestRequest::new("inflight", "current body"))
                        .unwrap();
                    assert_eq!(result.fast_job_enqueued, !quality);
                    assert_eq!(result.quality_job_enqueued, quality);
                    let depth = runner.queue.queue_depth().unwrap();
                    assert_eq!(depth.pending, 1);
                    assert_eq!(depth.processing, 1);
                    assert!(
                        runner
                            .queue
                            .claim_batch("new-worker", 1)
                            .unwrap()
                            .is_empty()
                    );

                    assert_eq!(
                        runner
                            .queue
                            .complete(&old, &old.content_hash.unwrap())
                            .unwrap(),
                        ClaimOutcome::Superseded
                    );
                    let processed = runner.process_batch(&cx, "new-worker").await.unwrap();
                    assert_eq!(processed.jobs_completed, 1);
                    assert_eq!(probe.inputs.lock().unwrap().as_slice(), ["current body"]);
                    assert_eq!(sink.entries().len(), 1);
                    assert_eq!(
                        runner
                            .queue
                            .complete(&old, &old.content_hash.unwrap())
                            .unwrap(),
                        ClaimOutcome::LostClaim
                    );
                });
            }
        }

        #[test]
        fn current_replacement_is_deduplicated_beside_obsolete_processing_work() {
            for quality in [false, true] {
                let sink = Arc::new(InMemoryVectorSink::default());
                let (runner, probe) = make_claim_probe_runner(quality, false, sink);
                runner
                    .ingest(IngestRequest::new("mixed", "old body"))
                    .unwrap();
                assert_eq!(runner.queue.claim_batch("old-worker", 1).unwrap().len(), 1);
                replace_catalog(&runner, "mixed", "current body");
                let hash = ContentHasher::hash("current body");
                assert!(runner.queue.enqueue("mixed", probe.id, &hash, 0).unwrap());
                let before = jobs(&runner);

                let result = runner
                    .ingest(IngestRequest::new("mixed", "current body"))
                    .unwrap();
                assert!(!result.fast_job_enqueued);
                assert!(!result.quality_job_enqueued);
                assert_eq!(jobs(&runner), before, "neither attempt may be replaced");
            }
        }

        #[test]
        fn legacy_unknown_hash_still_covers_the_captured_document() {
            for quality in [false, true] {
                asupersync::test_utils::run_test_with_cx(|cx| async move {
                    let sink = Arc::new(InMemoryVectorSink::default());
                    let (runner, probe) = make_claim_probe_runner(quality, false, sink.clone());
                    runner
                        .ingest(IngestRequest::new("legacy", "legacy body"))
                        .unwrap();
                    runner
                        .storage
                        .connection()
                        .execute_sync("UPDATE embedding_jobs SET content_hash = NULL;")
                        .unwrap();
                    let before = jobs(&runner);
                    let result = runner
                        .ingest(IngestRequest::new("legacy", "legacy body"))
                        .unwrap();
                    assert!(!result.fast_job_enqueued);
                    assert!(!result.quality_job_enqueued);
                    assert_eq!(jobs(&runner), before);
                    let processed = runner.process_batch(&cx, "worker").await.unwrap();
                    assert_eq!(processed.jobs_completed, 1);
                    assert_eq!(probe.inputs.lock().unwrap().as_slice(), ["legacy body"]);
                    assert_eq!(sink.entries().len(), 1);
                });
            }
        }

        #[test]
        fn current_terminal_catalog_state_remains_authoritative() {
            for skipped in [false, true] {
                let sink = Arc::new(InMemoryVectorSink::default());
                let (runner, probe) = make_claim_probe_runner(false, false, sink);
                runner
                    .ingest(IngestRequest::new("finished", "old body"))
                    .unwrap();
                replace_catalog(&runner, "finished", "current body");
                if skipped {
                    runner
                        .storage
                        .mark_skipped("finished", probe.id, "deliberate skip")
                        .unwrap();
                } else {
                    runner.storage.mark_embedded("finished", probe.id).unwrap();
                }
                let before = jobs(&runner);
                let result = runner
                    .ingest(IngestRequest::new("finished", "current body"))
                    .unwrap();
                assert_eq!(result.action, IngestAction::Unchanged);
                assert!(!result.fast_job_enqueued);
                assert_eq!(jobs(&runner), before);
                assert_catalog_status(
                    &runner,
                    probe.id,
                    if skipped {
                        EmbeddingStatus::Skipped
                    } else {
                        EmbeddingStatus::Embedded
                    },
                );
            }
        }
    }

    mod canonical_input {
        use super::*;

        fn long_input() -> String {
            "Unicode café 数据 searchable document content. ".repeat(40)
        }

        fn forget_retained_input(runner: &StorageBackedJobRunner, id: &str) {
            runner
                .storage
                .connection()
                .execute_with_params_sync(
                    "DELETE FROM document_contents WHERE doc_id = ?1;",
                    &[SqliteValue::Text(id.to_owned().into())],
                )
                .unwrap();
        }

        #[test]
        fn full_input_reaches_both_tiers_without_an_external_source() {
            for quality in [false, true] {
                asupersync::test_utils::run_test_with_cx(|cx| async move {
                    let sink = Arc::new(InMemoryVectorSink::default());
                    let (runner, probe) = make_claim_probe_runner(quality, false, sink.clone());
                    let raw = long_input();
                    let expected = runner.canonicalizer.canonicalize(&raw);
                    assert!(content_char_len(&expected) > MAX_CONTENT_PREVIEW_CHARS);
                    runner
                        .ingest(IngestRequest::new("full-input", raw))
                        .unwrap();
                    let doc = runner.storage.get_document("full-input").unwrap().unwrap();
                    assert_eq!(
                        content_char_len(&doc.content_preview),
                        MAX_CONTENT_PREVIEW_CHARS
                    );
                    assert_eq!(
                        read_document_content(runner.storage.connection(), &doc).unwrap(),
                        Some(expected.clone())
                    );
                    let result = runner.process_batch(&cx, "worker").await.unwrap();
                    assert_eq!(result.jobs_completed, 1);
                    assert_eq!(*probe.inputs.lock().unwrap(), vec![expected]);
                    assert_eq!(sink.entries().len(), 1);
                });
            }
        }

        #[test]
        fn retained_input_survives_source_edits_and_disappearance() {
            for move_source in [false, true] {
                asupersync::test_utils::run_test_with_cx(|cx| async move {
                    let dir = tempfile::tempdir().unwrap();
                    let path = dir.path().join("source.txt");
                    let raw = long_input();
                    std::fs::write(&path, &raw).unwrap();
                    let sink = Arc::new(InMemoryVectorSink::default());
                    let (runner, probe) = make_claim_probe_runner(false, false, sink.clone());
                    let expected = runner.canonicalizer.canonicalize(&raw);
                    let mut request = IngestRequest::new("source-edit", raw);
                    request.source_path = Some(path.to_string_lossy().into_owned());
                    runner.ingest(request).unwrap();
                    if move_source {
                        std::fs::rename(&path, dir.path().join("moved.txt")).unwrap();
                    } else {
                        std::fs::write(&path, "a completely different revision").unwrap();
                    }
                    let result = runner.process_batch(&cx, "worker").await.unwrap();
                    assert_eq!(result.jobs_completed, 1);
                    assert_eq!(*probe.inputs.lock().unwrap(), vec![expected]);
                    assert_eq!(sink.entries().len(), 1);
                });
            }
        }

        #[test]
        fn unchanged_ingest_backfills_retained_input_without_duplicate_jobs() {
            let sink = Arc::new(InMemoryVectorSink::default());
            let (runner, _) = make_claim_probe_runner(false, false, sink);
            let request = IngestRequest::new("backfill", long_input());
            runner.ingest(request.clone()).unwrap();
            forget_retained_input(&runner, "backfill");
            let doc = runner.storage.get_document("backfill").unwrap().unwrap();
            assert_eq!(
                read_document_content(runner.storage.connection(), &doc).unwrap(),
                None
            );
            let result = runner.ingest(request.clone()).unwrap();
            assert_eq!(result.action, IngestAction::Unchanged);
            assert!(!result.fast_job_enqueued);
            assert!(!result.quality_job_enqueued);
            assert_eq!(runner.queue.queue_depth().unwrap().pending, 1);
            assert_eq!(
                read_document_content(runner.storage.connection(), &doc).unwrap(),
                Some(runner.canonicalizer.canonicalize(&request.text))
            );
        }

        #[test]
        fn metadata_edits_preserve_input_and_new_revisions_do_not_reuse_it() {
            let sink = Arc::new(InMemoryVectorSink::default());
            let (runner, _) = make_claim_probe_runner(false, false, sink);
            let raw = long_input();
            let expected = runner.canonicalizer.canonicalize(&raw);
            runner.ingest(IngestRequest::new("revision", raw)).unwrap();
            let original = runner.storage.get_document("revision").unwrap().unwrap();
            let mut edited = original.clone();
            edited.metadata = Some(serde_json::json!({"tag": "changed"}));
            runner.storage.upsert_document(&edited).unwrap();
            assert_eq!(
                read_document_content(runner.storage.connection(), &edited).unwrap(),
                Some(expected.clone())
            );
            let replacement = "replacement canonical text";
            edited.content_hash = ContentHasher::hash(replacement);
            edited.content_length = content_char_len(replacement);
            edited.content_preview = replacement.to_owned();
            edited.updated_at += 1;
            runner.storage.upsert_document(&edited).unwrap();
            assert_eq!(
                read_document_content(runner.storage.connection(), &edited).unwrap(),
                None
            );
            assert!(
                runner
                    .storage
                    .set_document_content("revision", &expected)
                    .is_err()
            );
            assert_eq!(
                read_document_content(runner.storage.connection(), &edited).unwrap(),
                None
            );
        }

        #[test]
        fn corrupt_retained_input_is_not_hidden_by_a_valid_preview() {
            for corrupt in [
                SqliteValue::Text("corrupt input".to_owned().into()),
                SqliteValue::Blob(vec![0].into()),
            ] {
                asupersync::test_utils::run_test_with_cx(|cx| async move {
                    let sink = Arc::new(InMemoryVectorSink::default());
                    let (runner, probe) = make_claim_probe_runner(false, false, sink.clone());
                    runner
                        .ingest(IngestRequest::new("corrupt", "complete valid preview"))
                        .unwrap();
                    runner.storage.connection().execute_with_params_sync(
                        "UPDATE document_contents SET canonical_text = ?1 WHERE doc_id = 'corrupt';",
                        &[corrupt],
                    ).unwrap();
                    let result = runner.process_batch(&cx, "worker").await.unwrap();
                    assert_eq!(result.jobs_failed, 1);
                    assert_eq!(result.jobs_completed, 0);
                    assert!(probe.inputs.lock().unwrap().is_empty());
                    assert!(sink.entries().is_empty());
                    assert_eq!(
                        runner
                            .storage
                            .count_by_status("fast-tier")
                            .unwrap()
                            .embedded,
                        0
                    );
                });
            }
        }

        #[test]
        fn enqueue_error_rolls_back_new_input_and_preserves_the_previous_revision() {
            let sink = Arc::new(InMemoryVectorSink::default());
            let (runner, _) = make_claim_probe_runner(false, false, sink);
            let raw = long_input();
            let expected = runner.canonicalizer.canonicalize(&raw);
            runner
                .ingest(IngestRequest::new("atomic-input", raw))
                .unwrap();
            let before = runner
                .storage
                .get_document("atomic-input")
                .unwrap()
                .unwrap();
            // Dedup reads do not use max_retries. This fails only the enqueue
            // INSERT, after document and retained-input writes have occurred.
            runner.storage.connection().execute_sync(
                "ALTER TABLE embedding_jobs RENAME COLUMN max_retries TO unavailable_max_retries;",
            ).unwrap();
            assert!(
                runner
                    .ingest(IngestRequest::new("atomic-input", "new revision"))
                    .is_err()
            );
            runner.storage.connection().execute_sync(
                "ALTER TABLE embedding_jobs RENAME COLUMN unavailable_max_retries TO max_retries;",
            ).unwrap();
            assert_eq!(
                runner.storage.get_document("atomic-input").unwrap(),
                Some(before.clone())
            );
            assert_eq!(
                read_document_content(runner.storage.connection(), &before).unwrap(),
                Some(expected)
            );
            let claimed = runner.queue.claim_batch("worker", 1).unwrap();
            assert_eq!(claimed.len(), 1);
            assert_eq!(claimed[0].content_hash, Some(before.content_hash));
        }

        #[test]
        #[allow(clippy::arc_with_non_send_sync)]
        fn full_input_survives_database_close_and_reopen() {
            asupersync::test_utils::run_test_with_cx(|cx| async move {
                let dir = tempfile::tempdir().unwrap();
                let db_path = dir.path().join("retained.sqlite3");
                let sink = Arc::new(InMemoryVectorSink::default());
                let probe = Arc::new(ClaimProbeEmbedder {
                    id: "fast-tier",
                    identity: EmbeddingIdentityBundleV1::explicit_test_model("fast-tier", 2),
                    inputs: Mutex::new(Vec::new()),
                    values: Mutex::new(vec![0.6, 0.8]),
                    fail_next: AtomicBool::new(false),
                });
                let open_runner = || {
                    let storage = Arc::new(
                        Storage::open(crate::connection::StorageConfig {
                            db_path: db_path.clone(),
                            ..crate::connection::StorageConfig::default()
                        })
                        .unwrap(),
                    );
                    let queue = Arc::new(PersistentJobQueue::new(
                        storage.clone(),
                        JobQueueConfig::default(),
                    ));
                    StorageBackedJobRunner::new(
                        storage,
                        queue,
                        Arc::new(DefaultCanonicalizer::default()),
                        probe.clone(),
                        sink.clone(),
                    )
                };
                let expected = DefaultCanonicalizer::default().canonicalize(&long_input());
                {
                    let runner = open_runner();
                    runner
                        .ingest(IngestRequest::new("reopen", long_input()))
                        .unwrap();
                }
                let runner = open_runner();
                let result = runner.process_batch(&cx, "after-restart").await.unwrap();
                assert_eq!(result.jobs_completed, 1);
                assert_eq!(*probe.inputs.lock().unwrap(), vec![expected]);
                assert_eq!(sink.entries().len(), 1);
            });
        }

        #[test]
        fn legacy_complete_preview_is_admitted_but_a_truncated_preview_is_not() {
            for raw in ["complete preview".to_owned(), long_input()] {
                asupersync::test_utils::run_test_with_cx(|cx| async move {
                    let sink = Arc::new(InMemoryVectorSink::default());
                    let (runner, probe) = make_claim_probe_runner(false, false, sink.clone());
                    let expected = runner.canonicalizer.canonicalize(&raw);
                    runner
                        .ingest(IngestRequest::new("legacy-preview", raw))
                        .unwrap();
                    forget_retained_input(&runner, "legacy-preview");
                    let result = runner.process_batch(&cx, "worker").await.unwrap();
                    if content_char_len(&expected) <= MAX_CONTENT_PREVIEW_CHARS {
                        assert_eq!(result.jobs_completed, 1);
                        assert_eq!(*probe.inputs.lock().unwrap(), vec![expected]);
                        assert_eq!(sink.entries().len(), 1);
                    } else {
                        assert_eq!(result.jobs_completed, 0);
                        assert_eq!(result.jobs_failed, 1);
                        assert!(probe.inputs.lock().unwrap().is_empty());
                        assert!(sink.entries().is_empty());
                    }
                });
            }
        }

        #[test]
        fn legacy_file_is_admitted_only_for_the_captured_canonical_revision() {
            for changed in [false, true] {
                asupersync::test_utils::run_test_with_cx(|cx| async move {
                    let dir = tempfile::tempdir().unwrap();
                    let path = dir.path().join("legacy.txt");
                    let raw = long_input();
                    std::fs::write(&path, &raw).unwrap();
                    let sink = Arc::new(InMemoryVectorSink::default());
                    let (runner, probe) = make_claim_probe_runner(false, false, sink.clone());
                    let expected = runner.canonicalizer.canonicalize(&raw);
                    let mut request = IngestRequest::new("legacy-file", raw);
                    request.source_path = Some(path.to_string_lossy().into_owned());
                    runner.ingest(request).unwrap();
                    forget_retained_input(&runner, "legacy-file");
                    if changed {
                        // Preserve length to prove admission checks the digest,
                        // not just the display preview or character count.
                        std::fs::write(&path, expected.replace("searchable", "unfindable"))
                            .unwrap();
                    }
                    let result = runner.process_batch(&cx, "worker").await.unwrap();
                    if changed {
                        assert_eq!(result.jobs_failed, 1);
                        assert_eq!(result.jobs_completed, 0);
                        assert!(probe.inputs.lock().unwrap().is_empty());
                        assert!(sink.entries().is_empty());
                    } else {
                        assert_eq!(result.jobs_completed, 1);
                        assert_eq!(*probe.inputs.lock().unwrap(), vec![expected]);
                    }
                });
            }
        }

        #[test]
        fn legacy_unreadable_input_exhausts_retries_without_persisting_a_preview() {
            asupersync::test_utils::run_test_with_cx(|cx| async move {
                let dir = tempfile::tempdir().unwrap();
                let sink = Arc::new(InMemoryVectorSink::default());
                let (runner, probe) = make_claim_probe_runner(false, false, sink.clone());
                let mut request = IngestRequest::new("unreadable", long_input());
                request.source_path =
                    Some(dir.path().join("absent.txt").to_string_lossy().into_owned());
                runner.ingest(request).unwrap();
                forget_retained_input(&runner, "unreadable");
                for attempt in 0..=runner.queue.config().max_retries {
                    let result = runner.process_batch(&cx, "worker").await.unwrap();
                    assert_eq!(result.jobs_claimed, 1);
                    assert_eq!(result.jobs_failed, 1);
                    assert_eq!(result.jobs_completed, 0);
                    assert_eq!(
                        result.terminal_failures,
                        usize::from(attempt == runner.queue.config().max_retries)
                    );
                }
                assert_eq!(runner.queue.queue_depth().unwrap().failed, 1);
                assert!(probe.inputs.lock().unwrap().is_empty());
                assert!(sink.entries().is_empty());
            });
        }

        #[test]
        fn canonical_content_rejects_a_forged_payload_before_any_write() {
            let sink = Arc::new(InMemoryVectorSink::default());
            let (runner, _) = make_claim_probe_runner(false, false, sink);
            runner
                .ingest(IngestRequest::new("payload", "original payload"))
                .unwrap();
            let doc = runner.storage.get_document("payload").unwrap().unwrap();
            let before = read_document_content(runner.storage.connection(), &doc).unwrap();
            assert!(
                upsert_document_content(runner.storage.connection(), &doc, "forged payload")
                    .is_err()
            );
            assert_eq!(
                read_document_content(runner.storage.connection(), &doc).unwrap(),
                before
            );
        }
    }

    #[derive(Debug)]
    struct StubEmbedder {
        id: &'static str,
        dim: usize,
        identity: EmbeddingIdentityBundleV1,
        fail_on_substring: Option<&'static str>,
        fill: f32,
    }

    impl StubEmbedder {
        fn new(
            id: &'static str,
            dim: usize,
            fail_on_substring: Option<&'static str>,
            fill: f32,
        ) -> Self {
            Self {
                id,
                dim,
                identity: EmbeddingIdentityBundleV1::explicit_test_model(
                    id,
                    u32::try_from(dim).expect("test dimension fits u32"),
                ),
                fail_on_substring,
                fill,
            }
        }
    }

    impl Embedder for StubEmbedder {
        fn identity(&self) -> SearchResult<&EmbeddingIdentityBundleV1> {
            Ok(&self.identity)
        }

        fn embed<'a>(&'a self, _cx: &'a Cx, text: &'a str) -> SearchFuture<'a, Vec<f32>> {
            let should_fail = self
                .fail_on_substring
                .is_some_and(|needle| text.contains(needle));
            let dim = self.dim;
            let fill = self.fill;
            let model_id = self.id.to_owned();
            Box::pin(async move {
                if should_fail {
                    return Err(SearchError::EmbeddingFailed {
                        model: model_id,
                        source: Box::new(io::Error::other("stub embedder failure")),
                    });
                }
                Ok(vec![fill; dim])
            })
        }

        fn dimension(&self) -> usize {
            self.dim
        }

        fn id(&self) -> &str {
            self.id
        }

        fn model_name(&self) -> &str {
            self.id
        }

        fn is_semantic(&self) -> bool {
            !is_hash_embedder(self.id)
        }

        fn category(&self) -> ModelCategory {
            if is_hash_embedder(self.id) {
                ModelCategory::HashEmbedder
            } else {
                ModelCategory::StaticEmbedder
            }
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum BoundBehavior {
        Valid,
        MissingIdentity,
        ForeignIdentity,
        WrongDimension,
        NonFinite,
        Infinite,
        ProducerDrift,
        CancelWithSuccess,
        CancelWithFailure,
        CancelWithTypedFailure,
    }

    struct BoundProbeEmbedder {
        id: &'static str,
        identity: EmbeddingIdentityBundleV1,
        foreign: EmbeddingIdentityBundleV1,
        behavior: BoundBehavior,
        drifted: AtomicBool,
        raw_calls: AtomicUsize,
        bound_calls: AtomicUsize,
    }

    impl BoundProbeEmbedder {
        fn new(id: &'static str, behavior: BoundBehavior) -> Self {
            Self {
                id,
                identity: EmbeddingIdentityBundleV1::explicit_test_model(id, 2),
                foreign: EmbeddingIdentityBundleV1::explicit_test_model("foreign-producer", 2),
                behavior,
                drifted: AtomicBool::new(false),
                raw_calls: AtomicUsize::new(0),
                bound_calls: AtomicUsize::new(0),
            }
        }
    }

    impl Embedder for BoundProbeEmbedder {
        fn embed<'a>(&'a self, _cx: &'a Cx, _text: &'a str) -> SearchFuture<'a, Vec<f32>> {
            self.raw_calls.fetch_add(1, Ordering::SeqCst);
            Box::pin(async { panic!("storage persistence must call the actual bound operation") })
        }

        fn embed_bound<'a>(
            &'a self,
            cx: &'a Cx,
            _text: &'a str,
        ) -> SearchFuture<'a, IdentityBoundEmbedding> {
            self.bound_calls.fetch_add(1, Ordering::SeqCst);
            Box::pin(async move {
                let mut values = vec![0.6, 0.8];
                match self.behavior {
                    BoundBehavior::WrongDimension => {
                        values.pop();
                    }
                    BoundBehavior::NonFinite => values[0] = f32::NAN,
                    BoundBehavior::Infinite => values[0] = f32::INFINITY,
                    BoundBehavior::ProducerDrift => self.drifted.store(true, Ordering::SeqCst),
                    BoundBehavior::CancelWithSuccess
                    | BoundBehavior::CancelWithFailure
                    | BoundBehavior::CancelWithTypedFailure => {
                        cx.cancel_with(
                            asupersync::CancelKind::User,
                            Some("bound inference cancelled"),
                        );
                        if self.behavior == BoundBehavior::CancelWithFailure {
                            return Err(SearchError::EmbeddingFailed {
                                model: self.id.to_owned(),
                                source: io::Error::other("late non-cancellation inference error")
                                    .into(),
                            });
                        }
                        if self.behavior == BoundBehavior::CancelWithTypedFailure {
                            return Err(SearchError::Cancelled {
                                phase: "test.bound_inference".to_owned(),
                                reason: "provider returned cancellation".to_owned(),
                            });
                        }
                    }
                    BoundBehavior::Valid
                    | BoundBehavior::MissingIdentity
                    | BoundBehavior::ForeignIdentity => {}
                }
                Ok(IdentityBoundEmbedding {
                    values,
                    identity: if self.behavior == BoundBehavior::ForeignIdentity {
                        self.foreign.clone()
                    } else {
                        self.identity.clone()
                    },
                })
            })
        }

        fn identity(&self) -> SearchResult<&EmbeddingIdentityBundleV1> {
            if self.behavior == BoundBehavior::MissingIdentity {
                return Err(SearchError::InvalidConfig {
                    field: "embedder.identity".to_owned(),
                    value: self.id.to_owned(),
                    reason: "test producer has no declared identity".to_owned(),
                });
            }
            Ok(if self.drifted.load(Ordering::SeqCst) {
                &self.foreign
            } else {
                &self.identity
            })
        }

        fn dimension(&self) -> usize {
            2
        }

        fn id(&self) -> &'static str {
            self.id
        }

        fn model_name(&self) -> &'static str {
            self.id
        }

        fn is_semantic(&self) -> bool {
            true
        }

        fn category(&self) -> ModelCategory {
            ModelCategory::StaticEmbedder
        }
    }

    fn make_bound_probe_runner(
        behavior: BoundBehavior,
        quality: bool,
    ) -> (
        StorageBackedJobRunner,
        Arc<BoundProbeEmbedder>,
        Arc<InMemoryVectorSink>,
    ) {
        let id = if quality { "quality-tier" } else { "fast-tier" };
        let probe = Arc::new(BoundProbeEmbedder::new(id, behavior));
        let selected: Arc<dyn Embedder> = probe.clone();
        let sink = Arc::new(InMemoryVectorSink::default());
        let (fast, quality) = if quality {
            // Hash-tier work is intentionally not queued, isolating the
            // quality job's publication and cancellation side effects.
            let hash: Arc<dyn Embedder> = Arc::new(StubEmbedder::new("fnv1a-384", 2, None, 1.0));
            (hash, Some(selected))
        } else {
            (selected, None)
        };
        let runner = make_runner(
            JobQueueConfig {
                max_retries: 0,
                ..JobQueueConfig::default()
            },
            PipelineConfig::default(),
            fast,
            quality,
            Arc::clone(&sink),
        );
        (runner, probe, sink)
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum ClaimHookStage {
        Inference,
        BeforePersistenceLock,
        Persistence,
    }

    type ClaimHook = (ClaimHookStage, Box<dyn FnOnce()>);

    thread_local! {
        // Storage is intentionally not Send. Keep the interleaving on the
        // test executor's thread instead of weakening the producer/sink traits.
        static CLAIM_HOOK: RefCell<Option<ClaimHook>> = const { RefCell::new(None) };
    }

    struct ScopedClaimHook(PhantomData<Rc<()>>);

    impl ScopedClaimHook {
        fn install(stage: ClaimHookStage, hook: impl FnOnce() + 'static) -> Self {
            CLAIM_HOOK.with(|slot| {
                let mut slot = slot.borrow_mut();
                assert!(slot.is_none(), "claim hooks must not overlap");
                *slot = Some((stage, Box::new(hook)));
            });
            Self(PhantomData)
        }
    }

    impl Drop for ScopedClaimHook {
        fn drop(&mut self) {
            // Also clear an unconsumed callback during a failed assertion.
            CLAIM_HOOK.with(|slot| {
                slot.borrow_mut().take();
            });
        }
    }

    fn run_claim_hook(stage: ClaimHookStage) {
        let hook = CLAIM_HOOK.with(|slot| {
            let mut slot = slot.borrow_mut();
            if slot
                .as_ref()
                .is_some_and(|(selected, _)| *selected == stage)
            {
                slot.take()
            } else {
                None
            }
        });
        if let Some((_, hook)) = hook {
            hook();
        }
    }

    struct ClaimProbeEmbedder {
        id: &'static str,
        identity: EmbeddingIdentityBundleV1,
        inputs: Mutex<Vec<String>>,
        values: Mutex<Vec<f32>>,
        fail_next: AtomicBool,
    }

    impl Embedder for ClaimProbeEmbedder {
        fn identity(&self) -> SearchResult<&EmbeddingIdentityBundleV1> {
            Ok(&self.identity)
        }

        fn embed<'a>(&'a self, _cx: &'a Cx, _text: &'a str) -> SearchFuture<'a, Vec<f32>> {
            Box::pin(async { panic!("the runner must use the actual bound operation") })
        }

        fn embed_bound<'a>(
            &'a self,
            _cx: &'a Cx,
            text: &'a str,
        ) -> SearchFuture<'a, IdentityBoundEmbedding> {
            Box::pin(async move {
                self.inputs.lock().unwrap().push(text.to_owned());
                let values = self.values.lock().unwrap().clone();
                run_claim_hook(ClaimHookStage::Inference);
                if self.fail_next.swap(false, Ordering::SeqCst) {
                    return Err(SearchError::EmbeddingFailed {
                        model: self.id.to_owned(),
                        source: io::Error::other("late inference failure").into(),
                    });
                }
                Ok(IdentityBoundEmbedding {
                    values,
                    identity: self.identity.clone(),
                })
            })
        }

        fn dimension(&self) -> usize {
            2
        }

        fn id(&self) -> &str {
            self.id
        }

        fn model_name(&self) -> &str {
            self.id
        }

        fn is_semantic(&self) -> bool {
            true
        }

        fn category(&self) -> ModelCategory {
            ModelCategory::StaticEmbedder
        }
    }

    #[derive(Default)]
    struct ClaimProbeSink {
        stored: InMemoryVectorSink,
        fail_next: AtomicBool,
    }

    impl EmbeddingVectorSink for ClaimProbeSink {
        fn persist(&self, request: &ClaimedEmbeddingWrite<'_>) -> SearchResult<ClaimOutcome<()>> {
            run_claim_hook(ClaimHookStage::BeforePersistenceLock);
            let outcome = self.stored.persist(request)?;
            if !matches!(outcome, ClaimOutcome::Applied(())) {
                return Ok(outcome);
            }
            run_claim_hook(ClaimHookStage::Persistence);
            if self.fail_next.swap(false, Ordering::SeqCst) {
                return Err(SearchError::EmbeddingFailed {
                    model: request.embedder_id().to_owned(),
                    source: io::Error::other("sink failed after its independent write").into(),
                });
            }
            Ok(outcome)
        }
    }

    #[allow(clippy::arc_with_non_send_sync)]
    fn make_claim_probe_runner(
        quality: bool,
        fail_inference: bool,
        sink: Arc<dyn EmbeddingVectorSink>,
    ) -> (Rc<StorageBackedJobRunner>, Arc<ClaimProbeEmbedder>) {
        let id = if quality { "quality-tier" } else { "fast-tier" };
        let probe = Arc::new(ClaimProbeEmbedder {
            id,
            identity: EmbeddingIdentityBundleV1::explicit_test_model(id, 2),
            inputs: Mutex::new(Vec::new()),
            values: Mutex::new(vec![0.6, 0.8]),
            fail_next: AtomicBool::new(fail_inference),
        });
        let storage = Arc::new(Storage::open_in_memory().unwrap());
        let queue = Arc::new(PersistentJobQueue::new(
            Arc::clone(&storage),
            JobQueueConfig {
                retry_base_delay_ms: 0,
                ..JobQueueConfig::default()
            },
        ));
        let fast: Arc<dyn Embedder> = if quality {
            Arc::new(StubEmbedder::new("fnv1a-384", 2, None, 1.0))
        } else {
            probe.clone()
        };
        let mut runner = StorageBackedJobRunner::new(
            storage,
            queue,
            Arc::new(DefaultCanonicalizer::default()),
            fast,
            sink,
        );
        if quality {
            runner = runner.with_quality_embedder(probe.clone());
        }
        (Rc::new(runner), probe)
    }

    fn expire_processing_document(runner: &StorageBackedJobRunner, doc_id: &str) {
        assert_eq!(
            runner
                .storage
                .connection()
                .execute_with_params_sync(
                    "UPDATE embedding_jobs SET started_at = 0 \
                     WHERE doc_id = ?1 AND status = 'processing';",
                    &[SqliteValue::Text(doc_id.to_owned().into())],
                )
                .unwrap(),
            1,
        );
        assert_eq!(runner.queue.reclaim_stale_jobs().unwrap(), 1);
    }

    fn assert_only_suppressed(result: &BatchProcessResult, count: usize) {
        assert_eq!(result.jobs_claimed, count);
        assert_eq!(result.jobs_suppressed, count);
        assert_eq!(result.jobs_completed, 0);
        assert_eq!(result.jobs_failed, 0);
        assert_eq!(result.jobs_skipped, 0);
        assert_eq!(result.terminal_failures, 0);
    }

    fn assert_catalog_status(runner: &StorageBackedJobRunner, id: &str, status: EmbeddingStatus) {
        let counts = runner.storage.count_by_status(id).unwrap();
        assert_eq!(
            counts.pending,
            u64::from(status == EmbeddingStatus::Pending)
        );
        assert_eq!(
            counts.embedded,
            u64::from(status == EmbeddingStatus::Embedded)
        );
        assert_eq!(counts.failed, u64::from(status == EmbeddingStatus::Failed));
        assert_eq!(
            counts.skipped,
            u64::from(status == EmbeddingStatus::Skipped)
        );
    }

    #[allow(clippy::arc_with_non_send_sync)]
    fn make_runner(
        queue_config: JobQueueConfig,
        pipeline_config: PipelineConfig,
        fast_embedder: Arc<dyn Embedder>,
        quality_embedder: Option<Arc<dyn Embedder>>,
        sink: Arc<InMemoryVectorSink>,
    ) -> StorageBackedJobRunner {
        let storage = Arc::new(Storage::open_in_memory().expect("storage should open"));
        let queue = Arc::new(PersistentJobQueue::new(Arc::clone(&storage), queue_config));
        let canonicalizer: Arc<dyn Canonicalizer> = Arc::new(DefaultCanonicalizer::default());
        let mut runner =
            StorageBackedJobRunner::new(storage, queue, canonicalizer, fast_embedder, sink)
                .with_config(pipeline_config);
        if let Some(quality_embedder) = quality_embedder {
            runner = runner.with_quality_embedder(quality_embedder);
        }
        runner
    }

    mod native_batch {
        use std::future::Future;
        use std::task::{Context, Poll, Wake, Waker};

        use super::*;

        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        enum Fault {
            None,
            ForeignIdentity,
            WrongDimension,
            NonFinite,
            ZeroNorm,
            TooFew,
            TooMany,
            ProducerDrift,
            ProducerDriftWithFailure,
            IdentityFailure,
            ProviderFailure,
            InvalidValuesError,
            Park,
        }

        struct BatchProbe {
            id: &'static str,
            dimension: usize,
            native: bool,
            fault: Fault,
            identity: EmbeddingIdentityBundleV1,
            foreign: EmbeddingIdentityBundleV1,
            drifted: AtomicBool,
            single_calls: AtomicUsize,
            batches: Mutex<Vec<Vec<String>>>,
            dropped: AtomicUsize,
        }

        impl BatchProbe {
            fn new(id: &'static str, dimension: usize, native: bool, fault: Fault) -> Self {
                let dimension_u32 = u32::try_from(dimension).unwrap();
                Self {
                    id,
                    dimension,
                    native,
                    fault,
                    identity: EmbeddingIdentityBundleV1::explicit_test_model(id, dimension_u32),
                    foreign: EmbeddingIdentityBundleV1::explicit_test_model(
                        "foreign-batch-producer",
                        dimension_u32,
                    ),
                    drifted: AtomicBool::new(false),
                    single_calls: AtomicUsize::new(0),
                    batches: Mutex::new(Vec::new()),
                    dropped: AtomicUsize::new(0),
                }
            }

            fn response(&self, text: &str) -> IdentityBoundEmbedding {
                IdentityBoundEmbedding {
                    values: vec![
                        f32::from(u16::try_from(text.len() % 1000 + 1).unwrap());
                        self.dimension
                    ],
                    identity: self.identity.clone(),
                }
            }
        }

        struct DropProbe<'a>(&'a AtomicUsize);

        impl Drop for DropProbe<'_> {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }

        impl Embedder for BatchProbe {
            fn embed<'a>(&'a self, _cx: &'a Cx, _text: &'a str) -> SearchFuture<'a, Vec<f32>> {
                Box::pin(async { panic!("durable workers must never bypass bound inference") })
            }

            fn embed_bound<'a>(
                &'a self,
                _cx: &'a Cx,
                text: &'a str,
            ) -> SearchFuture<'a, IdentityBoundEmbedding> {
                assert!(!self.native, "native work must use one batch operation");
                self.single_calls.fetch_add(1, Ordering::SeqCst);
                Box::pin(async move { Ok(self.response(text)) })
            }

            fn embed_batch_bound<'a>(
                &'a self,
                _cx: &'a Cx,
                texts: &'a [&'a str],
            ) -> SearchFuture<'a, Vec<IdentityBoundEmbedding>> {
                assert!(
                    self.native,
                    "a single-operation override must remain authoritative"
                );
                Box::pin(async move {
                    self.batches
                        .lock()
                        .unwrap()
                        .push(texts.iter().map(|text| (*text).to_owned()).collect());
                    run_claim_hook(ClaimHookStage::Inference);
                    if self.fault == Fault::Park {
                        // Deliberately does not check Cx or register a waker.
                        let _drop = DropProbe(&self.dropped);
                        return std::future::pending().await;
                    }
                    if self.fault == Fault::ProducerDriftWithFailure {
                        self.drifted.store(true, Ordering::SeqCst);
                    }
                    let has_damaged = texts.iter().any(|text| text.contains("damaged"));
                    if has_damaged && self.fault == Fault::IdentityFailure {
                        return Err(SearchError::UnverifiableRemoteSpace {
                            producer: self.id.to_owned(),
                            reason: "provider refused the admitted identity".to_owned(),
                        });
                    }
                    if has_damaged && self.fault == Fault::InvalidValuesError {
                        // The default bound-batch contract validates values
                        // all-or-error, before returning any neighboring rows.
                        return Err(SearchError::InvalidConfig {
                            field: "identity_bound_embedding.values".to_owned(),
                            value: "non-finite coordinate".to_owned(),
                            reason: "input-specific malformed vector".to_owned(),
                        });
                    }
                    if has_damaged
                        && matches!(
                            self.fault,
                            Fault::ProviderFailure | Fault::ProducerDriftWithFailure
                        )
                    {
                        return Err(SearchError::EmbeddingFailed {
                            model: self.id.to_owned(),
                            source: io::Error::other("native batch failed").into(),
                        });
                    }
                    let mut responses: Vec<_> =
                        texts.iter().map(|text| self.response(text)).collect();
                    for (text, response) in texts.iter().zip(&mut responses) {
                        if text.contains("damaged") {
                            match self.fault {
                                Fault::ForeignIdentity => response.identity = self.foreign.clone(),
                                Fault::WrongDimension => {
                                    response.values.pop();
                                }
                                Fault::NonFinite => response.values[0] = f32::NAN,
                                Fault::ZeroNorm => response.values.fill(0.0),
                                _ => {}
                            }
                        }
                    }
                    match self.fault {
                        Fault::TooFew => {
                            responses.pop();
                        }
                        Fault::TooMany => responses.push(self.response("extra")),
                        Fault::ProducerDrift => self.drifted.store(true, Ordering::SeqCst),
                        _ => {}
                    }
                    Ok(responses)
                })
            }

            fn bound_batch_is_native(&self) -> bool {
                self.native
            }

            fn identity(&self) -> SearchResult<&EmbeddingIdentityBundleV1> {
                Ok(if self.drifted.load(Ordering::SeqCst) {
                    &self.foreign
                } else {
                    &self.identity
                })
            }

            fn dimension(&self) -> usize {
                self.dimension
            }
            fn id(&self) -> &str {
                self.id
            }
            fn model_name(&self) -> &str {
                self.id
            }
            fn is_semantic(&self) -> bool {
                true
            }
            fn category(&self) -> ModelCategory {
                ModelCategory::StaticEmbedder
            }
        }

        #[allow(clippy::arc_with_non_send_sync)]
        fn runner_for(
            quality: bool,
            fault: Fault,
            sink: Arc<dyn EmbeddingVectorSink>,
            max_retries: u32,
        ) -> (Rc<StorageBackedJobRunner>, Arc<BatchProbe>) {
            let probe = Arc::new(BatchProbe::new(
                if quality {
                    "quality-batch"
                } else {
                    "fast-batch"
                },
                2,
                true,
                fault,
            ));
            let storage = Arc::new(Storage::open_in_memory().unwrap());
            let queue = Arc::new(PersistentJobQueue::new(
                storage.clone(),
                JobQueueConfig {
                    max_retries,
                    retry_base_delay_ms: 0,
                    ..JobQueueConfig::default()
                },
            ));
            let fast: Arc<dyn Embedder> = if quality {
                Arc::new(StubEmbedder::new("fnv1a-384", 2, None, 1.0))
            } else {
                probe.clone()
            };
            let mut runner = StorageBackedJobRunner::new(
                storage,
                queue,
                Arc::new(DefaultCanonicalizer::default()),
                fast,
                sink,
            );
            if quality {
                runner = runner.with_quality_embedder(probe.clone());
            }
            (Rc::new(runner), probe)
        }

        fn ingest_three(runner: &StorageBackedJobRunner) {
            for (id, text) in [
                ("first", "first input"),
                ("damaged", "damaged input"),
                ("last", "last input"),
            ] {
                runner.ingest(IngestRequest::new(id, text)).unwrap();
            }
        }

        #[test]
        fn native_batches_preserve_full_inputs_tier_identity_and_claim_bound() {
            for fast_native in [false, true] {
                for batch_size in [4, 32] {
                    asupersync::test_utils::run_test_with_cx(|cx| async move {
                        let fast =
                            Arc::new(BatchProbe::new("fast-batch", 2, fast_native, Fault::None));
                        let quality =
                            Arc::new(BatchProbe::new("quality-batch", 3, true, Fault::None));
                        let sink = Arc::new(InMemoryVectorSink::default());
                        let runner = make_runner(
                            JobQueueConfig::default(),
                            PipelineConfig {
                                process_batch_size: batch_size,
                                ..PipelineConfig::default()
                            },
                            fast.clone(),
                            Some(quality.clone()),
                            sink.clone(),
                        );
                        let inputs: Vec<_> = (0..5)
                            .map(|index| {
                                let text = format!(
                                    "document {index}: {}",
                                    "retained café 東京 searchable content ".repeat(30 + index)
                                );
                                let canonical = runner.canonicalizer.canonicalize(&text);
                                assert!(canonical.chars().count() > MAX_CONTENT_PREVIEW_CHARS);
                                let id = format!("doc-{index}");
                                runner.ingest(IngestRequest::new(&id, text)).unwrap();
                                (id, canonical)
                            })
                            .collect();
                        let mut completed = 0;
                        loop {
                            let result = runner.process_batch(&cx, "native-worker").await.unwrap();
                            assert!(result.jobs_claimed <= batch_size);
                            assert_eq!(
                                result.jobs_failed + result.jobs_skipped + result.jobs_suppressed,
                                0
                            );
                            completed += result.jobs_completed;
                            if result.jobs_claimed == 0 {
                                break;
                            }
                        }
                        assert_eq!(completed, 10);
                        assert_eq!(runner.queue.queue_depth().unwrap().completed, 10);
                        let entries = sink.entries();
                        assert_eq!(entries.len(), 10);
                        for probe in [&fast, &quality] {
                            let batches = probe.batches.lock().unwrap();
                            assert!(
                                batches
                                    .iter()
                                    .all(|batch| !batch.is_empty() && batch.len() <= batch_size)
                            );
                            if probe.native {
                                assert_eq!(probe.single_calls.load(Ordering::SeqCst), 0);
                                assert_eq!(batches.iter().flatten().count(), inputs.len());
                                if batch_size == 32 {
                                    assert_eq!(batches.len(), 1);
                                }
                                for (_, text) in &inputs {
                                    assert_eq!(
                                        batches
                                            .iter()
                                            .flatten()
                                            .filter(|input| *input == text)
                                            .count(),
                                        1
                                    );
                                }
                            } else {
                                assert!(batches.is_empty());
                                assert_eq!(probe.single_calls.load(Ordering::SeqCst), inputs.len());
                            }
                            drop(batches);
                            for (id, text) in &inputs {
                                let row = entries
                                    .iter()
                                    .find(|row| row.doc_id == *id && row.embedder_id == probe.id)
                                    .unwrap();
                                assert_eq!(row.embedding, probe.response(text));
                            }
                        }
                    });
                }
            }
        }

        #[test]
        fn native_batch_admits_rows_individually_and_refuses_ambiguous_batches() {
            for quality in [false, true] {
                for fault in [
                    Fault::ForeignIdentity,
                    Fault::WrongDimension,
                    Fault::NonFinite,
                    Fault::ZeroNorm,
                    Fault::TooFew,
                    Fault::TooMany,
                    Fault::ProducerDrift,
                    Fault::ProducerDriftWithFailure,
                    Fault::IdentityFailure,
                    Fault::ProviderFailure,
                    Fault::InvalidValuesError,
                ] {
                    asupersync::test_utils::run_test_with_cx(|cx| async move {
                        let sink = Arc::new(InMemoryVectorSink::default());
                        let (runner, probe) = runner_for(quality, fault, sink.clone(), 0);
                        ingest_three(&runner);
                        let result = runner.process_batch(&cx, "native-worker").await.unwrap();
                        let split =
                            matches!(fault, Fault::ProviderFailure | Fault::InvalidValuesError);
                        let per_row = split
                            || matches!(
                                fault,
                                Fault::ForeignIdentity
                                    | Fault::WrongDimension
                                    | Fault::NonFinite
                                    | Fault::ZeroNorm
                            );
                        let failed = if per_row { 1 } else { 3 };
                        assert_eq!(result.jobs_claimed, 3);
                        assert_eq!(result.jobs_failed, failed, "{fault:?}");
                        assert_eq!(result.terminal_failures, failed);
                        assert_eq!(result.jobs_completed, 3 - failed);
                        assert_eq!(result.jobs_suppressed + result.jobs_skipped, 0);
                        let entries = sink.entries();
                        assert_eq!(entries.len(), 3 - failed);
                        assert!(entries.iter().all(|row| row.doc_id != "damaged"));
                        let calls = probe.batches.lock().unwrap().len();
                        if split {
                            assert!(
                                calls > 1 && calls <= 5,
                                "splitting isolates the bad input within 2n-1 calls"
                            );
                        } else {
                            assert_eq!(
                                calls, 1,
                                "identity/protocol refusal must never retry: {fault:?}"
                            );
                        }
                        assert_eq!(probe.single_calls.load(Ordering::SeqCst), 0);
                        let depth = runner.queue.queue_depth().unwrap();
                        assert_eq!(depth.failed, failed);
                        assert_eq!(depth.completed, 3 - failed);
                        assert_eq!(depth.pending + depth.processing, 0);
                    });
                }
            }
        }

        #[test]
        fn native_batch_bounds_retained_input_bytes_without_truncating_large_documents() {
            asupersync::test_utils::run_test_with_cx(|cx| async move {
                let sink = Arc::new(InMemoryVectorSink::default());
                let (runner, probe) = runner_for(false, Fault::None, sink.clone(), 0);
                let inputs: Vec<_> = [
                    MAX_NATIVE_BATCH_INPUT_BYTES / 2,
                    MAX_NATIVE_BATCH_INPUT_BYTES / 2,
                    MAX_NATIVE_BATCH_INPUT_BYTES + 1,
                    10,
                ]
                .into_iter()
                .enumerate()
                .map(|(index, length)| {
                    let id = format!("large-{index}");
                    let text = format!("{id} {}", "x".repeat(length));
                    runner
                        .ingest_canonical(IngestRequest::new(&id, &text))
                        .unwrap();
                    (id, text)
                })
                .collect();
                let result = runner.process_batch(&cx, "native-worker").await.unwrap();
                assert_eq!(result.jobs_completed, inputs.len());
                assert_eq!(
                    result.jobs_failed + result.jobs_skipped + result.jobs_suppressed,
                    0
                );
                let batches = probe.batches.lock().unwrap();
                assert!(batches.len() > 1);
                for batch in batches.iter() {
                    let bytes: usize = batch.iter().map(String::len).sum();
                    assert!(bytes <= MAX_NATIVE_BATCH_INPUT_BYTES || batch.len() == 1);
                }
                let entries = sink.entries();
                for (id, text) in &inputs {
                    assert_eq!(
                        batches
                            .iter()
                            .flatten()
                            .filter(|input| *input == text)
                            .count(),
                        1
                    );
                    let row = entries.iter().find(|row| row.doc_id == *id).unwrap();
                    assert_eq!(row.embedding, probe.response(text));
                }
            });
        }

        #[test]
        fn native_batch_suppresses_only_the_superseded_claim_or_input() {
            for quality in [false, true] {
                for replace_document in [false, true] {
                    for fault in [Fault::None, Fault::ProviderFailure] {
                        asupersync::test_utils::run_test_with_cx(|cx| async move {
                            let sink = Arc::new(InMemoryVectorSink::default());
                            // The expired attempt must return to pending so the hook can claim it.
                            let (runner, probe) = runner_for(quality, fault, sink.clone(), 1);
                            ingest_three(&runner);
                            let successor = Rc::new(RefCell::new(None));
                            let hook_runner = Rc::clone(&runner);
                            let hook_successor = Rc::clone(&successor);
                            let _hook =
                                ScopedClaimHook::install(ClaimHookStage::Inference, move || {
                                    if replace_document {
                                        hook_runner
                                            .ingest(IngestRequest::new(
                                                "damaged",
                                                "replacement input",
                                            ))
                                            .unwrap();
                                    }
                                    expire_processing_document(&hook_runner, "damaged");
                                    let mut claims =
                                        hook_runner.queue.claim_batch("successor", 1).unwrap();
                                    assert_eq!(claims.len(), 1);
                                    assert_eq!(claims[0].doc_id, "damaged");
                                    *hook_successor.borrow_mut() = claims.pop();
                                });
                            let result = runner.process_batch(&cx, "native-worker").await.unwrap();
                            assert_eq!(result.jobs_claimed, 3);
                            assert_eq!(result.jobs_completed, 2);
                            assert_eq!(result.jobs_suppressed, 1);
                            assert_eq!(
                                result.jobs_failed + result.jobs_skipped + result.terminal_failures,
                                0
                            );
                            let entries = sink.entries();
                            assert_eq!(entries.len(), 2);
                            assert!(entries.iter().all(|row| row.doc_id != "damaged"));
                            let batches = probe.batches.lock().unwrap();
                            if fault == Fault::None {
                                assert_eq!(batches.len(), 1);
                            } else {
                                assert!((2..=3).contains(&batches.len()));
                            }
                            assert!(
                                batches
                                    .iter()
                                    .skip(1)
                                    .flatten()
                                    .all(|text| text != "damaged input"
                                        && text != "replacement input"),
                                "split retries must not infer a superseded attempt or its successor's input"
                            );
                            drop(batches);
                            let successor = successor.borrow();
                            let claim = successor.as_ref().unwrap();
                            assert!(matches!(
                                runner
                                    .queue
                                    .check_claim(claim, claim.content_hash.as_ref())
                                    .unwrap(),
                                ClaimOutcome::Applied(_)
                            ));
                            assert_eq!(runner.queue.queue_depth().unwrap().processing, 1);
                        });
                    }
                }
            }
        }

        #[test]
        fn native_batch_keeps_admission_errors_separate_from_provider_failures() {
            asupersync::test_utils::run_test_with_cx(|cx| async move {
                let probe = BatchProbe::new("fast-batch", 2, true, Fault::ProviderFailure);
                let mut admissions = 0;
                let response = embed_batch_for_persistence(
                    &cx,
                    &probe,
                    &["first input", "damaged input", "last input"],
                    |_| {
                        admissions += 1;
                        if admissions > 3 {
                            Err(SearchError::Io(io::Error::other(
                                "queue unavailable during retry admission",
                            )))
                        } else {
                            Ok(true)
                        }
                    },
                )
                .await;
                assert!(matches!(
                    response,
                    Err(BatchInferenceError::Admission(SearchError::Io(_)))
                ));
                assert_eq!(
                    probe.batches.lock().unwrap().len(),
                    1,
                    "queue errors cannot become provider retries"
                );
            });
        }

        #[derive(Default)]
        struct CountingWake(AtomicUsize);

        impl Wake for CountingWake {
            fn wake(self: Arc<Self>) {
                self.wake_by_ref();
            }
            fn wake_by_ref(self: &Arc<Self>) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }

        #[test]
        fn native_batch_cancellation_wakes_and_drops_parked_inference_without_mutation() {
            for quality in [false, true] {
                asupersync::test_utils::run_test_with_cx(|cx| async move {
                    let sink = Arc::new(InMemoryVectorSink::default());
                    let (runner, probe) = runner_for(quality, Fault::Park, sink.clone(), 0);
                    ingest_three(&runner);
                    let counter = Arc::new(CountingWake::default());
                    let waker = Waker::from(Arc::clone(&counter));
                    let mut context = Context::from_waker(&waker);
                    let mut work = Box::pin(runner.process_batch(&cx, "native-worker"));
                    assert!(work.as_mut().poll(&mut context).is_pending());
                    assert_eq!(probe.batches.lock().unwrap().len(), 1);
                    let before = counter.0.load(Ordering::SeqCst);
                    cx.cancel_with(asupersync::CancelKind::User, Some("cancel native batch"));
                    assert!(
                        counter.0.load(Ordering::SeqCst) > before,
                        "cancellation must wake the worker without provider cooperation"
                    );
                    assert!(matches!(
                        work.as_mut().poll(&mut context),
                        Poll::Ready(Err(SearchError::Cancelled { .. }))
                    ));
                    assert_eq!(probe.dropped.load(Ordering::SeqCst), 1);
                    assert_eq!(probe.batches.lock().unwrap().len(), 1);
                    assert!(sink.entries().is_empty());
                    let depth = runner.queue.queue_depth().unwrap();
                    assert_eq!(depth.processing, 3);
                    assert_eq!(
                        depth.pending + depth.failed + depth.completed + depth.skipped,
                        0
                    );
                });
            }
        }

        #[test]
        fn native_batch_sink_cancellation_stops_before_later_responses() {
            for quality in [false, true] {
                asupersync::test_utils::run_test_with_cx(|cx| async move {
                    let sink = Arc::new(ClaimProbeSink::default());
                    let (runner, probe) = runner_for(quality, Fault::None, sink.clone(), 0);
                    ingest_three(&runner);
                    let hook_cx = cx.clone();
                    let _hook = ScopedClaimHook::install(ClaimHookStage::Persistence, move || {
                        hook_cx.cancel_with(
                            asupersync::CancelKind::User,
                            Some("cancel during first batch write"),
                        );
                    });
                    assert!(matches!(
                        runner.process_batch(&cx, "native-worker").await,
                        Err(SearchError::Cancelled { .. })
                    ));
                    assert_eq!(probe.batches.lock().unwrap().len(), 1);
                    assert_eq!(
                        sink.stored.entries().len(),
                        1,
                        "bytes already accepted are recoverable, but later responses must not be written"
                    );
                    let depth = runner.queue.queue_depth().unwrap();
                    assert_eq!(depth.processing, 3);
                    assert_eq!(
                        depth.pending + depth.failed + depth.completed + depth.skipped,
                        0
                    );
                });
            }
        }
    }

    #[test]
    fn prepared_ingest_preserves_code_input_and_requeues_operator_only_edits() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let sink = Arc::new(InMemoryVectorSink::default());
            let (runner, probe) = make_claim_probe_runner(false, false, sink.clone());
            let raw = "# Example\n```rust\nlet result = left * right;\nlet reference = \"[label](destination)\";\n```";
            let first = "Example [code: rust] let result = left * right; let reference = \"[label](destination)\";";
            let second = "Example [code: rust] let result = left ** right; let reference = \"[label](destination)\";";
            let canonicalizer = DefaultCanonicalizer::default();
            assert_eq!(canonicalizer.canonicalize(raw), first);
            assert_ne!(canonicalizer.canonicalize(first), first);
            assert_eq!(
                canonicalizer.canonicalize(first),
                canonicalizer.canonicalize(second),
                "a second pass would erase the edit before queue deduplication"
            );

            let inserted = runner.ingest(IngestRequest::new("code", raw)).unwrap();
            assert_eq!(inserted.action, IngestAction::New);
            assert_eq!(
                runner
                    .process_batch(&cx, "first")
                    .await
                    .unwrap()
                    .jobs_completed,
                1
            );
            assert_eq!(probe.inputs.lock().unwrap().as_slice(), [first]);

            let unchanged = runner
                .ingest_canonical(IngestRequest::new("code", first))
                .unwrap();
            assert_eq!(unchanged.action, IngestAction::Unchanged);
            assert!(!unchanged.fast_job_enqueued);
            assert_eq!(
                runner
                    .process_batch(&cx, "unchanged")
                    .await
                    .unwrap()
                    .jobs_claimed,
                0
            );

            let changed = runner
                .ingest_canonical(IngestRequest::new("code", second))
                .unwrap();
            assert_eq!(changed.action, IngestAction::Updated);
            assert!(changed.fast_job_enqueued);
            let document = runner.storage.get_document("code").unwrap().unwrap();
            assert_eq!(document.content_hash, ContentHasher::hash(second));
            assert_eq!(
                runner
                    .storage
                    .get_document_content("code")
                    .unwrap()
                    .as_deref(),
                Some(second)
            );
            assert_eq!(
                runner
                    .process_batch(&cx, "changed")
                    .await
                    .unwrap()
                    .jobs_completed,
                1
            );
            assert_eq!(probe.inputs.lock().unwrap().as_slice(), [first, second]);
            assert_eq!(
                sink.entries().len(),
                2,
                "the changed input must reach persistence"
            );

            let raw_changed = raw.replace("left * right", "left ** right");
            let same_raw = runner
                .ingest(IngestRequest::new("code", raw_changed))
                .unwrap();
            assert_eq!(same_raw.action, IngestAction::Unchanged);
            assert!(!same_raw.fast_job_enqueued);
            let plain = runner
                .ingest(IngestRequest::new("plain", "caf\u{e9} **notes**"))
                .unwrap();
            assert_eq!(plain.action, IngestAction::New);
            assert_eq!(
                runner
                    .storage
                    .get_document_content("plain")
                    .unwrap()
                    .as_deref(),
                Some("caf\u{e9} notes"),
                "ordinary callers still receive exactly one canonicalization pass"
            );
            let empty = runner
                .ingest_canonical(IngestRequest::new("empty", " \t "))
                .unwrap();
            assert!(matches!(empty.action, IngestAction::Skipped { .. }));
            assert!(runner.storage.get_document("empty").unwrap().is_none());
        });
    }

    #[derive(Debug)]
    struct TestLogWriter {
        buffer: Arc<Mutex<Vec<u8>>>,
    }

    impl Write for TestLogWriter {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.buffer
                .lock()
                .unwrap_or_else(|poisoned| {
                    tracing::warn!(
                        target: "frankensearch.pipeline",
                        "test log buffer lock poisoned; using recovered state"
                    );
                    poisoned.into_inner()
                })
                .extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    fn with_captured_logs<R>(run: impl FnOnce() -> R) -> (R, String) {
        let buffer = Arc::new(Mutex::new(Vec::<u8>::new()));
        let writer_buffer = Arc::clone(&buffer);
        let subscriber = tracing_subscriber::fmt()
            .with_ansi(false)
            .without_time()
            .with_writer(move || TestLogWriter {
                buffer: Arc::clone(&writer_buffer),
            })
            .finish();
        let result = tracing::subscriber::with_default(subscriber, run);
        let logs = {
            let guard = buffer.lock().unwrap_or_else(|poisoned| {
                tracing::warn!(
                    target: "frankensearch.pipeline",
                    "test log buffer lock poisoned; using recovered state"
                );
                poisoned.into_inner()
            });
            String::from_utf8_lossy(&guard).into_owned()
        };
        (result, logs)
    }

    #[test]
    fn ingest_new_document_enqueues_fast_and_quality_jobs() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let sink = Arc::new(InMemoryVectorSink::default());
            let fast = Arc::new(StubEmbedder::new("fast-tier", 4, None, 1.0));
            let quality = Arc::new(StubEmbedder::new("quality-tier", 4, None, 2.0));
            let runner = make_runner(
                JobQueueConfig::default(),
                PipelineConfig::default(),
                fast,
                Some(quality),
                Arc::clone(&sink),
            );

            let ingest = runner
                .ingest(IngestRequest::new(
                    "doc-1",
                    "Rust ownership improves reliability",
                ))
                .expect("ingest should succeed");
            assert_eq!(ingest.action, IngestAction::New);
            assert!(ingest.fast_job_enqueued);
            assert!(ingest.quality_job_enqueued);

            let processed = runner
                .process_batch(&cx, "worker-a")
                .await
                .expect("process_batch should succeed");
            assert_eq!(processed.jobs_claimed, 2);
            assert_eq!(processed.jobs_completed, 2);

            let fast_counts = runner
                .storage
                .count_by_status("fast-tier")
                .expect("status counts should succeed");
            let quality_counts = runner
                .storage
                .count_by_status("quality-tier")
                .expect("status counts should succeed");
            assert_eq!(fast_counts.embedded, 1);
            assert_eq!(quality_counts.embedded, 1);

            let persisted = sink.entries();
            assert_eq!(persisted.len(), 2);
        });
    }

    #[test]
    fn ingest_unchanged_document_skips_reenqueue() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let sink = Arc::new(InMemoryVectorSink::default());
            let fast = Arc::new(StubEmbedder::new("fast-tier", 3, None, 1.0));
            let runner = make_runner(
                JobQueueConfig::default(),
                PipelineConfig::default(),
                fast,
                None,
                sink,
            );

            let _ = runner
                .ingest(IngestRequest::new("doc-stable", "same content"))
                .expect("initial ingest should succeed");
            let _ = runner
                .process_batch(&cx, "worker-a")
                .await
                .expect("initial process should succeed");

            let second = runner
                .ingest(IngestRequest::new("doc-stable", "same content"))
                .expect("second ingest should succeed");
            assert_eq!(second.action, IngestAction::Unchanged);
            assert!(!second.fast_job_enqueued);
            assert!(!second.quality_job_enqueued);

            let depth = runner
                .queue
                .queue_depth()
                .expect("queue depth should succeed");
            assert_eq!(depth.pending, 0);
            assert_eq!(depth.processing, 0);
        });
    }

    #[test]
    fn ingest_unchanged_document_requeues_quality_after_quality_failure() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let sink = Arc::new(InMemoryVectorSink::default());
            let fast = Arc::new(StubEmbedder::new("fast-tier", 3, None, 1.0));
            let quality = Arc::new(StubEmbedder::new(
                "quality-tier",
                3,
                Some("fail-quality"),
                2.0,
            ));
            let runner = make_runner(
                JobQueueConfig {
                    max_retries: 0,
                    ..JobQueueConfig::default()
                },
                PipelineConfig::default(),
                fast,
                Some(quality),
                sink,
            );

            let first = runner
                .ingest(IngestRequest::new("doc-quality-retry", "fail-quality"))
                .expect("initial ingest should succeed");
            assert_eq!(first.action, IngestAction::New);
            assert!(first.fast_job_enqueued);
            assert!(first.quality_job_enqueued);

            let processed = runner
                .process_batch(&cx, "worker-quality-failure")
                .await
                .expect("process_batch should succeed");
            assert_eq!(processed.jobs_claimed, 2);
            assert_eq!(processed.jobs_completed, 1);
            assert_eq!(processed.jobs_failed, 1);

            let second = runner
                .ingest(IngestRequest::new("doc-quality-retry", "fail-quality"))
                .expect("second ingest should succeed");
            assert_eq!(second.action, IngestAction::Unchanged);
            assert!(!second.fast_job_enqueued);
            assert!(
                second.quality_job_enqueued,
                "quality job should requeue when quality tier previously failed"
            );

            let depth = runner
                .queue
                .queue_depth()
                .expect("queue depth should succeed");
            assert_eq!(depth.pending, 1);
        });
    }

    #[test]
    fn ingest_unchanged_document_with_pending_job_is_not_reenqueued() {
        let sink = Arc::new(InMemoryVectorSink::default());
        let fast = Arc::new(StubEmbedder::new("fast-tier", 3, None, 1.0));
        let runner = make_runner(
            JobQueueConfig::default(),
            PipelineConfig::default(),
            fast,
            None,
            sink,
        );

        let first = runner
            .ingest(IngestRequest::new("doc-pending", "same content"))
            .expect("initial ingest should succeed");
        assert_eq!(first.action, IngestAction::New);
        assert!(first.fast_job_enqueued);

        let second = runner
            .ingest(IngestRequest::new("doc-pending", "same content"))
            .expect("second ingest should succeed");
        assert_eq!(second.action, IngestAction::Unchanged);
        assert!(!second.fast_job_enqueued);
        assert!(!second.quality_job_enqueued);

        let depth = runner
            .queue
            .queue_depth()
            .expect("queue depth should succeed");
        assert_eq!(depth.pending, 1, "pending job should be deduplicated");
    }

    #[test]
    fn process_batch_persists_actual_bound_values_for_both_tiers() {
        for quality in [false, true] {
            asupersync::test_utils::run_test_with_cx(|cx| async move {
                let (runner, probe, sink) = make_bound_probe_runner(BoundBehavior::Valid, quality);
                runner
                    .ingest(IngestRequest::new("doc-bound", "producer-bound document"))
                    .expect("ingest should enqueue the selected tier");

                let processed = runner
                    .process_batch(&cx, "worker-bound")
                    .await
                    .expect("valid bound output should complete");
                assert_eq!(processed.jobs_claimed, 1);
                assert_eq!(processed.jobs_completed, 1);
                assert_eq!(processed.jobs_failed, 0);
                assert_eq!(probe.bound_calls.load(Ordering::SeqCst), 1);
                assert_eq!(probe.raw_calls.load(Ordering::SeqCst), 0);
                let entries = sink.entries();
                assert_eq!(entries.len(), 1);
                assert_eq!(entries[0].doc_id, "doc-bound");
                assert_eq!(entries[0].embedder_id, probe.id);
                assert_eq!(entries[0].embedding.values, vec![0.6, 0.8]);
                assert_eq!(entries[0].embedding.identity, *probe.identity().unwrap());

                let counts = runner
                    .storage
                    .count_by_status(probe.id)
                    .expect("status counts");
                assert_eq!(counts.embedded, 1);
                assert_eq!(counts.failed, 0);
                let depth = runner.queue.queue_depth().expect("queue depth");
                assert_eq!(depth.completed, 1);
                assert_eq!(depth.processing, 0);
            });
        }
    }

    #[test]
    fn process_batch_rejects_unverified_bound_outputs_without_persisting() {
        for behavior in [
            BoundBehavior::MissingIdentity,
            BoundBehavior::ForeignIdentity,
            BoundBehavior::WrongDimension,
            BoundBehavior::NonFinite,
            BoundBehavior::Infinite,
            BoundBehavior::ProducerDrift,
        ] {
            for quality in [false, true] {
                asupersync::test_utils::run_test_with_cx(|cx| async move {
                    let (runner, probe, sink) = make_bound_probe_runner(behavior, quality);
                    runner
                        .ingest(IngestRequest::new(
                            "doc-invalid",
                            "unverified producer output",
                        ))
                        .expect("ingest should enqueue the selected tier");

                    let processed = runner
                        .process_batch(&cx, "worker-invalid-bound")
                        .await
                        .expect("invalid output should fail its job without aborting the worker");
                    assert_eq!(processed.jobs_claimed, 1, "{behavior:?}, quality={quality}");
                    assert_eq!(
                        processed.jobs_completed, 0,
                        "{behavior:?}, quality={quality}"
                    );
                    assert_eq!(processed.jobs_failed, 1, "{behavior:?}, quality={quality}");
                    assert_eq!(processed.terminal_failures, 1);
                    assert!(sink.entries().is_empty(), "{behavior:?}, quality={quality}");
                    assert_eq!(probe.raw_calls.load(Ordering::SeqCst), 0);
                    assert_eq!(
                        probe.bound_calls.load(Ordering::SeqCst),
                        usize::from(behavior != BoundBehavior::MissingIdentity),
                        "missing declared identity must be rejected before inference"
                    );

                    let counts = runner
                        .storage
                        .count_by_status(probe.id)
                        .expect("status counts");
                    assert_eq!(counts.embedded, 0);
                    assert_eq!(counts.failed, 1);
                    assert_eq!(counts.pending, 0);
                    let depth = runner.queue.queue_depth().expect("queue depth");
                    assert_eq!(depth.failed, 1);
                    assert_eq!(depth.completed, 0);
                    assert_eq!(depth.processing, 0);
                    assert_eq!(depth.pending, 0);
                });
            }
        }
    }

    #[test]
    fn process_batch_cancellation_during_bound_inference_preserves_claims() {
        for behavior in [
            BoundBehavior::CancelWithSuccess,
            BoundBehavior::CancelWithFailure,
            BoundBehavior::CancelWithTypedFailure,
        ] {
            for quality in [false, true] {
                asupersync::test_utils::run_test_with_cx(|cx| async move {
                    let (runner, probe, sink) = make_bound_probe_runner(behavior, quality);
                    runner
                        .ingest(IngestRequest::new("doc-cancel", "cancel during inference"))
                        .expect("ingest should enqueue the selected tier");

                    let error = runner
                        .process_batch(&cx, "worker-cancel-bound")
                        .await
                        .expect_err("cancellation must dominate successful and failed responses");
                    assert!(
                        matches!(error, SearchError::Cancelled { .. }),
                        "{behavior:?}, quality={quality}: {error}"
                    );
                    assert!(sink.entries().is_empty());
                    assert_eq!(probe.bound_calls.load(Ordering::SeqCst), 1);
                    assert_eq!(probe.raw_calls.load(Ordering::SeqCst), 0);

                    let counts = runner
                        .storage
                        .count_by_status(probe.id)
                        .expect("status counts");
                    assert_eq!(counts.pending, 1);
                    assert_eq!(counts.embedded, 0);
                    assert_eq!(counts.failed, 0);
                    let depth = runner.queue.queue_depth().expect("queue depth");
                    assert_eq!(
                        depth.processing, 1,
                        "claim must remain recoverable by its lease"
                    );
                    assert_eq!(depth.completed, 0);
                    assert_eq!(depth.failed, 0);
                    assert_eq!(depth.pending, 0);
                    assert_eq!(depth.skipped, 0);
                    let metrics = runner.metrics().snapshot();
                    assert_eq!(metrics.total_jobs_claimed, 1);
                    assert_eq!(metrics.total_jobs_completed, 0);
                    assert_eq!(metrics.total_jobs_failed, 0);
                });
            }
        }
    }

    #[test]
    fn process_batch_suppresses_reclaimed_same_worker_success_and_error() {
        for quality in [false, true] {
            for fail_inference in [false, true] {
                asupersync::test_utils::run_test_with_cx(|cx| async move {
                    let sink = Arc::new(InMemoryVectorSink::default());
                    let (runner, probe) =
                        make_claim_probe_runner(quality, fail_inference, sink.clone());
                    runner
                        .ingest(IngestRequest::new("doc-reclaim", "original content"))
                        .unwrap();
                    let successor = Rc::new(RefCell::new(None));
                    let metrics_at_reclaim = Rc::new(RefCell::new(None));
                    let hook_runner = Rc::clone(&runner);
                    let hook_successor = Rc::clone(&successor);
                    let hook_metrics = Rc::clone(&metrics_at_reclaim);
                    let _hook = ScopedClaimHook::install(ClaimHookStage::Inference, move || {
                        expire_processing_document(&hook_runner, "doc-reclaim");
                        let mut claims = hook_runner.queue.claim_batch("same-worker", 1).unwrap();
                        assert_eq!(claims.len(), 1);
                        assert_eq!(claims[0].claim_epoch, 2);
                        *hook_successor.borrow_mut() = claims.pop();
                        *hook_metrics.borrow_mut() = Some(hook_runner.queue.metrics().snapshot());
                    });

                    let result = runner.process_batch(&cx, "same-worker").await.unwrap();
                    assert_only_suppressed(&result, 1);
                    assert!(sink.entries().is_empty());
                    assert_eq!(
                        probe.inputs.lock().unwrap().as_slice(),
                        ["original content"]
                    );
                    assert_catalog_status(&runner, probe.id, EmbeddingStatus::Pending);
                    let depth = runner.queue.queue_depth().unwrap();
                    assert_eq!(depth.processing, 1);
                    assert_eq!(
                        depth.pending + depth.completed + depth.failed + depth.skipped,
                        0
                    );
                    assert_eq!(
                        runner.queue.metrics().snapshot(),
                        metrics_at_reclaim.borrow().unwrap()
                    );
                    let metrics = runner.metrics().snapshot();
                    assert_eq!(metrics.total_jobs_suppressed, 1);
                    assert_eq!(
                        metrics.total_jobs_completed
                            + metrics.total_jobs_failed
                            + metrics.total_jobs_skipped,
                        0
                    );

                    let successor = successor.borrow().clone().unwrap();
                    let hash = successor.content_hash.unwrap();
                    assert!(matches!(
                        runner.queue.check_claim(&successor, Some(&hash)).unwrap(),
                        ClaimOutcome::Applied(_)
                    ));
                    // Its lease can still be recovered, and the next actual
                    // runner attempt persists and completes this document.
                    expire_processing_document(&runner, "doc-reclaim");
                    let resumed = runner.process_batch(&cx, "same-worker").await.unwrap();
                    assert_eq!(resumed.jobs_completed, 1);
                    assert_eq!(resumed.jobs_suppressed, 0);
                    assert_eq!(sink.entries().len(), 1);
                    assert_catalog_status(&runner, probe.id, EmbeddingStatus::Embedded);
                });
            }
        }
    }

    #[test]
    fn process_batch_preserves_replacement_status_after_late_success_and_error() {
        for quality in [false, true] {
            for fail_inference in [false, true] {
                for status in [
                    EmbeddingStatus::Pending,
                    EmbeddingStatus::Embedded,
                    EmbeddingStatus::Failed,
                ] {
                    asupersync::test_utils::run_test_with_cx(|cx| async move {
                        let sink = Arc::new(InMemoryVectorSink::default());
                        let (runner, probe) =
                            make_claim_probe_runner(quality, fail_inference, sink.clone());
                        runner
                            .ingest(IngestRequest::new("doc-replace", "old content"))
                            .unwrap();
                        let hook_runner = Rc::clone(&runner);
                        let id = probe.id;
                        let _hook =
                            ScopedClaimHook::install(ClaimHookStage::Inference, move || {
                                let changed = hook_runner
                                    .ingest(IngestRequest::new(
                                        "doc-replace",
                                        "replacement content",
                                    ))
                                    .unwrap();
                                assert_eq!(changed.action, IngestAction::Updated);
                                match status {
                                    EmbeddingStatus::Embedded => hook_runner
                                        .storage
                                        .mark_embedded("doc-replace", id)
                                        .unwrap(),
                                    EmbeddingStatus::Failed => hook_runner
                                        .storage
                                        .mark_failed("doc-replace", id, "replacement's own failure")
                                        .unwrap(),
                                    EmbeddingStatus::Pending => {}
                                    EmbeddingStatus::Skipped => {
                                        unreachable!("not selected by this test")
                                    }
                                }
                            });

                        let result = runner.process_batch(&cx, "old-worker").await.unwrap();
                        assert_only_suppressed(&result, 1);
                        assert!(sink.entries().is_empty());
                        assert_catalog_status(&runner, probe.id, status);
                        let replacement =
                            runner.storage.get_document("doc-replace").unwrap().unwrap();
                        assert_eq!(replacement.content_preview, "replacement content");
                        assert_eq!(
                            replacement.content_hash,
                            ContentHasher::hash("replacement content")
                        );
                        let depth = runner.queue.queue_depth().unwrap();
                        assert_eq!(depth.pending, 1, "the replacement remains runnable");
                        assert_eq!(
                            depth.processing + depth.completed + depth.failed + depth.skipped,
                            0
                        );
                        let metrics = runner.queue.metrics().snapshot();
                        assert_eq!(
                            metrics.total_completed
                                + metrics.total_failed
                                + metrics.total_skipped
                                + metrics.total_retried,
                            0
                        );

                        let resumed = runner.process_batch(&cx, "new-worker").await.unwrap();
                        assert_eq!(resumed.jobs_completed, 1);
                        assert_eq!(resumed.jobs_suppressed + resumed.jobs_failed, 0);
                        assert_eq!(
                            probe.inputs.lock().unwrap().as_slice(),
                            ["old content", "replacement content"]
                        );
                        assert_eq!(sink.entries().len(), 1);
                        assert_catalog_status(&runner, probe.id, EmbeddingStatus::Embedded);
                    });
                }
            }
        }
    }

    #[test]
    fn process_batch_does_not_infer_later_batch_item_reclaimed_during_first_await() {
        for quality in [false, true] {
            asupersync::test_utils::run_test_with_cx(|cx| async move {
                let sink = Arc::new(InMemoryVectorSink::default());
                let (runner, probe) = make_claim_probe_runner(quality, false, sink.clone());
                runner
                    .ingest(IngestRequest::new("first", "first input"))
                    .unwrap();
                runner
                    .ingest(IngestRequest::new("later", "later input"))
                    .unwrap();
                // Fix ordering independently of clock resolution or row order.
                runner
                    .storage
                    .connection()
                    .execute_sync(
                        "UPDATE embedding_jobs SET priority = 100 WHERE doc_id = 'first';",
                    )
                    .unwrap();
                let successor = Rc::new(RefCell::new(None));
                let hook_runner = Rc::clone(&runner);
                let hook_successor = Rc::clone(&successor);
                let _hook = ScopedClaimHook::install(ClaimHookStage::Inference, move || {
                    expire_processing_document(&hook_runner, "later");
                    let mut claims = hook_runner.queue.claim_batch("next-worker", 1).unwrap();
                    assert_eq!(claims.len(), 1);
                    assert_eq!(claims[0].doc_id, "later");
                    assert_eq!(claims[0].claim_epoch, 2);
                    *hook_successor.borrow_mut() = claims.pop();
                });

                let result = runner.process_batch(&cx, "old-worker").await.unwrap();
                assert_eq!(result.jobs_claimed, 2);
                assert_eq!(result.jobs_completed, 1);
                assert_eq!(result.jobs_suppressed, 1);
                assert_eq!(
                    result.jobs_failed + result.jobs_skipped + result.terminal_failures,
                    0
                );
                assert_eq!(probe.inputs.lock().unwrap().as_slice(), ["first input"]);
                let entries = sink.entries();
                assert_eq!(entries.len(), 1);
                assert_eq!(entries[0].doc_id, "first");
                let successor = successor.borrow().clone().unwrap();
                assert!(matches!(
                    runner
                        .queue
                        .check_claim(&successor, successor.content_hash.as_ref())
                        .unwrap(),
                    ClaimOutcome::Applied(_)
                ));
                let counts = runner.storage.count_by_status(probe.id).unwrap();
                assert_eq!(counts.embedded, 1);
                assert_eq!(counts.pending, 1);
                assert_eq!(counts.failed + counts.skipped, 0);

                expire_processing_document(&runner, "later");
                let resumed = runner.process_batch(&cx, "next-worker").await.unwrap();
                assert_eq!(resumed.jobs_completed, 1);
                assert_eq!(resumed.jobs_suppressed, 0);
                assert_eq!(
                    probe.inputs.lock().unwrap().as_slice(),
                    ["first input", "later input"]
                );
                assert_eq!(sink.entries().len(), 2);
            });
        }
    }

    #[test]
    fn delayed_sink_write_cannot_overwrite_a_published_successor() {
        for quality in [false, true] {
            for replace_document in [false, true] {
                asupersync::test_utils::run_test_with_cx(|cx| async move {
                    let sink = Arc::new(ClaimProbeSink::default());
                    let (runner, probe) = make_claim_probe_runner(quality, false, sink.clone());
                    runner
                        .ingest(IngestRequest::new("doc-delayed", "old content"))
                        .unwrap();
                    let hook_runner = Rc::clone(&runner);
                    let hook_probe = Arc::clone(&probe);
                    let hook_cx = cx.clone();
                    let newer = Rc::new(RefCell::new(None));
                    let hook_newer = Rc::clone(&newer);
                    let _hook = ScopedClaimHook::install(
                        ClaimHookStage::BeforePersistenceLock,
                        move || {
                            // The old worker has finished inference and is
                            // paused immediately before acquiring the sink
                            // writer lock. Run a complete newer attempt first.
                            if replace_document {
                                hook_runner
                                    .ingest(IngestRequest::new(
                                        "doc-delayed",
                                        "replacement content",
                                    ))
                                    .unwrap();
                                assert!(
                                    hook_runner
                                        .queue
                                        .claim_batch("blocked-successor", 1)
                                        .unwrap()
                                        .is_empty(),
                                    "a replacement stays pending while the old lease is processing"
                                );
                            }
                            // Reclamation releases the old processing lease
                            // before either same-input or replacement work can
                            // be claimed. The old in-flight response still exists.
                            expire_processing_document(&hook_runner, "doc-delayed");
                            *hook_probe.values.lock().unwrap() = vec![0.8, -0.6];
                            let future = hook_runner.process_batch(&hook_cx, "same-worker");
                            let mut future = std::pin::pin!(future);
                            let mut context =
                                std::task::Context::from_waker(std::task::Waker::noop());
                            let std::task::Poll::Ready(result) =
                                std::future::Future::poll(future.as_mut(), &mut context)
                            else {
                                panic!("the deterministic test provider must finish in one poll");
                            };
                            *hook_newer.borrow_mut() = Some(result.unwrap());
                        },
                    );

                    let old = runner.process_batch(&cx, "same-worker").await.unwrap();
                    assert_only_suppressed(&old, 1);
                    let newer = newer.borrow();
                    let newer = newer
                        .as_ref()
                        .expect("successor ran before the old lock wait");
                    assert_eq!(newer.jobs_completed, 1);
                    assert_eq!(newer.jobs_failed + newer.jobs_suppressed, 0);
                    let entries = sink.stored.entries();
                    assert_eq!(
                        entries.len(),
                        1,
                        "old worker must not append after the successor"
                    );
                    assert_eq!(entries[0].embedding.values, vec![0.8, -0.6]);
                    assert_catalog_status(&runner, probe.id, EmbeddingStatus::Embedded);
                    let depth = runner.queue.queue_depth().unwrap();
                    assert_eq!(depth.completed, 1);
                    assert_eq!(depth.pending + depth.processing + depth.failed, 0);
                    assert_eq!(runner.queue.metrics().snapshot().total_completed, 1);
                    assert_eq!(runner.metrics().snapshot().total_jobs_suppressed, 1);
                });
            }
        }
    }

    #[test]
    fn sink_lock_wait_cancellation_preserves_claim_without_writing() {
        for quality in [false, true] {
            asupersync::test_utils::run_test_with_cx(|cx| async move {
                let sink = Arc::new(ClaimProbeSink::default());
                let (runner, _) = make_claim_probe_runner(quality, false, sink.clone());
                runner
                    .ingest(IngestRequest::new("doc-cancelled-sink", "retained content"))
                    .unwrap();
                let hook_cx = cx.clone();
                let _hook =
                    ScopedClaimHook::install(ClaimHookStage::BeforePersistenceLock, move || {
                        hook_cx.cancel_with(
                            asupersync::CancelKind::User,
                            Some("cancelled while waiting for the sink"),
                        );
                    });
                assert!(matches!(
                    runner.process_batch(&cx, "cancelled-worker").await,
                    Err(SearchError::Cancelled { .. })
                ));
                assert!(sink.stored.entries().is_empty());
                let depth = runner.queue.queue_depth().unwrap();
                assert_eq!(depth.processing, 1);
                assert_eq!(depth.completed + depth.failed + depth.skipped, 0);
            });
        }
    }

    #[test]
    fn sink_cancellation_after_write_preserves_claim_and_written_bytes() {
        for quality in [false, true] {
            for fail_sink in [false, true] {
                asupersync::test_utils::run_test_with_cx(|cx| async move {
                    let sink = Arc::new(ClaimProbeSink::default());
                    sink.fail_next.store(fail_sink, Ordering::SeqCst);
                    let (runner, probe) = make_claim_probe_runner(quality, false, sink.clone());
                    runner
                        .ingest(IngestRequest::new(
                            "doc-cancel-after-write",
                            "retained content",
                        ))
                        .unwrap();
                    let hook_cx = cx.clone();
                    let _hook = ScopedClaimHook::install(ClaimHookStage::Persistence, move || {
                        hook_cx.cancel_with(
                            asupersync::CancelKind::User,
                            Some("cancelled during the independent sink write"),
                        );
                    });

                    assert!(matches!(
                        runner.process_batch(&cx, "cancelled-worker").await,
                        Err(SearchError::Cancelled { .. })
                    ));
                    // Cancellation fences catalog transitions, not bytes that
                    // the independent sink already accepted. Reclaim can retry.
                    let entries = sink.stored.entries();
                    assert_eq!(entries.len(), 1);
                    assert_eq!(entries[0].doc_id, "doc-cancel-after-write");
                    assert_catalog_status(&runner, probe.id, EmbeddingStatus::Pending);
                    let depth = runner.queue.queue_depth().unwrap();
                    assert_eq!(depth.processing, 1);
                    assert_eq!(
                        depth.pending + depth.completed + depth.failed + depth.skipped,
                        0
                    );
                    let metrics = runner.queue.metrics().snapshot();
                    assert_eq!(
                        metrics.total_completed + metrics.total_failed + metrics.total_skipped,
                        0
                    );
                });
            }
        }
    }

    #[test]
    fn process_batch_sink_interleaving_fences_catalog_without_claiming_vector_rollback() {
        for quality in [false, true] {
            for fail_sink in [false, true] {
                for replace_document in [false, true] {
                    asupersync::test_utils::run_test_with_cx(|cx| async move {
                        let sink = Arc::new(ClaimProbeSink::default());
                        sink.fail_next.store(fail_sink, Ordering::SeqCst);
                        let (runner, probe) = make_claim_probe_runner(quality, false, sink.clone());
                        runner
                            .ingest(IngestRequest::new("doc-sink", "old content"))
                            .unwrap();
                        let successor = Rc::new(RefCell::new(None));
                        let hook_runner = Rc::clone(&runner);
                        let hook_successor = Rc::clone(&successor);
                        let _hook =
                            ScopedClaimHook::install(ClaimHookStage::Persistence, move || {
                                if replace_document {
                                    hook_runner
                                        .ingest(IngestRequest::new(
                                            "doc-sink",
                                            "replacement content",
                                        ))
                                        .unwrap();
                                } else {
                                    expire_processing_document(&hook_runner, "doc-sink");
                                    let mut claims =
                                        hook_runner.queue.claim_batch("same-worker", 1).unwrap();
                                    assert_eq!(claims.len(), 1);
                                    *hook_successor.borrow_mut() = claims.pop();
                                }
                            });

                        let result = runner.process_batch(&cx, "same-worker").await.unwrap();
                        assert_only_suppressed(&result, 1);
                        assert_catalog_status(&runner, probe.id, EmbeddingStatus::Pending);
                        // The independent sink wrote before losing authority:
                        // queue fencing cannot promise to undo those bytes.
                        assert_eq!(sink.stored.entries().len(), 1);
                        let depth = runner.queue.queue_depth().unwrap();
                        assert_eq!(depth.pending, usize::from(replace_document));
                        assert_eq!(depth.processing, usize::from(!replace_document));
                        assert_eq!(depth.completed + depth.failed + depth.skipped, 0);
                        if let Some(claim) = successor.borrow().as_ref() {
                            assert!(matches!(
                                runner
                                    .queue
                                    .check_claim(claim, claim.content_hash.as_ref())
                                    .unwrap(),
                                ClaimOutcome::Applied(_)
                            ));
                        }
                        let doc = runner.storage.get_document("doc-sink").unwrap().unwrap();
                        assert_eq!(
                            doc.content_preview,
                            if replace_document {
                                "replacement content"
                            } else {
                                "old content"
                            }
                        );
                        let metrics = runner.queue.metrics().snapshot();
                        assert_eq!(
                            metrics.total_completed + metrics.total_failed + metrics.total_skipped,
                            0
                        );
                    });
                }
            }
        }
    }

    #[test]
    fn process_batch_accepts_current_hash_after_a_to_b_to_a_replacement() {
        for quality in [false, true] {
            asupersync::test_utils::run_test_with_cx(|cx| async move {
                let sink = Arc::new(InMemoryVectorSink::default());
                let (runner, probe) = make_claim_probe_runner(quality, false, sink.clone());
                runner
                    .ingest(IngestRequest::new("doc-revert", "original content"))
                    .unwrap();
                let hook_runner = Rc::clone(&runner);
                let _hook = ScopedClaimHook::install(ClaimHookStage::Inference, move || {
                    hook_runner
                        .ingest(IngestRequest::new("doc-revert", "temporary content"))
                        .unwrap();
                    hook_runner
                        .ingest(IngestRequest::new("doc-revert", "original content"))
                        .unwrap();
                    assert_eq!(hook_runner.queue.queue_depth().unwrap().pending, 1);
                });

                let result = runner.process_batch(&cx, "worker-revert").await.unwrap();
                assert_eq!(
                    result.jobs_completed, 1,
                    "current content A still matches the response"
                );
                assert_eq!(
                    result.jobs_suppressed + result.jobs_failed + result.jobs_skipped,
                    0
                );
                assert_eq!(sink.entries().len(), 1);
                assert_catalog_status(&runner, probe.id, EmbeddingStatus::Embedded);
                let obsolete = runner.process_batch(&cx, "worker-revert").await.unwrap();
                assert_only_suppressed(&obsolete, 1);
                assert_eq!(
                    probe.inputs.lock().unwrap().as_slice(),
                    ["original content"]
                );
                assert_eq!(sink.entries().len(), 1);
                assert_catalog_status(&runner, probe.id, EmbeddingStatus::Embedded);
            });
        }
    }

    #[test]
    fn process_batch_failure_marks_terminal_failed_with_zero_retries() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let sink = Arc::new(InMemoryVectorSink::default());
            let fast = Arc::new(StubEmbedder::new("fast-tier", 4, Some("fail-me"), 1.0));
            let runner = make_runner(
                JobQueueConfig {
                    max_retries: 0,
                    ..JobQueueConfig::default()
                },
                PipelineConfig::default(),
                fast,
                None,
                sink,
            );

            let _ = runner
                .ingest(IngestRequest::new("doc-fail", "please fail-me now"))
                .expect("ingest should succeed");
            let processed = runner
                .process_batch(&cx, "worker-fail")
                .await
                .expect("process_batch should succeed");

            assert_eq!(processed.jobs_claimed, 1);
            assert_eq!(processed.jobs_completed, 0);
            assert_eq!(processed.jobs_failed, 1);

            let depth = runner
                .queue
                .queue_depth()
                .expect("queue depth should succeed");
            assert_eq!(depth.failed, 1);

            let counts = runner
                .storage
                .count_by_status("fast-tier")
                .expect("status counts should succeed");
            assert_eq!(counts.failed, 1);
        });
    }

    #[test]
    fn process_batch_zero_norm_embedding_fails_job_without_persisting() {
        // bd-tqhc: an embedder that yields an all-zero vector must fail the
        // job at the validate stage; nothing may reach the vector sink.
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let sink = Arc::new(InMemoryVectorSink::default());
            let fast = Arc::new(StubEmbedder::new("fast-tier", 4, None, 0.0));
            let runner = make_runner(
                JobQueueConfig {
                    max_retries: 0,
                    ..JobQueueConfig::default()
                },
                PipelineConfig::default(),
                fast,
                None,
                Arc::clone(&sink),
            );

            let _ = runner
                .ingest(IngestRequest::new("doc-zero", "some perfectly normal text"))
                .expect("ingest should succeed");
            let processed = runner
                .process_batch(&cx, "worker-zero")
                .await
                .expect("process_batch should succeed");

            assert_eq!(processed.jobs_claimed, 1);
            assert_eq!(processed.jobs_completed, 0);
            assert_eq!(processed.jobs_failed, 1);
            assert!(
                sink.entries().is_empty(),
                "an unusable vector must never reach the sink"
            );
        });
    }

    #[test]
    fn process_batch_unknown_embedder_fails_job_without_aborting_batch() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let sink = Arc::new(InMemoryVectorSink::default());
            let fast = Arc::new(StubEmbedder::new("fast-tier", 4, None, 1.0));
            let runner = make_runner(
                JobQueueConfig {
                    max_retries: 0,
                    ..JobQueueConfig::default()
                },
                PipelineConfig::default(),
                fast,
                None,
                sink,
            );

            let _ = runner
                .ingest(IngestRequest::new(
                    "doc-unknown-embedder",
                    "valid content for processing",
                ))
                .expect("ingest should succeed");

            // A claim now carries the document identity it was queued for, and
            // a failure for a revision the catalog no longer holds is
            // suppressed as stale. Queue the unknown tier for the stored
            // revision, so its failure is the unknown embedder's alone.
            let content_hash = runner
                .storage
                .get_document("doc-unknown-embedder")
                .expect("document lookup")
                .expect("ingested document")
                .content_hash;
            let queued_unknown = runner
                .queue
                .enqueue("doc-unknown-embedder", "missing-tier", &content_hash, 0)
                .expect("unknown embedder job enqueue should succeed");
            assert!(queued_unknown, "unknown embedder job should be enqueued");

            let processed = runner
                .process_batch(&cx, "worker-unknown-embedder")
                .await
                .expect("process_batch should not abort on unknown embedder id");

            assert_eq!(processed.jobs_claimed, 2);
            assert_eq!(processed.jobs_completed, 1);
            assert_eq!(processed.jobs_failed, 1);

            let depth = runner
                .queue
                .queue_depth()
                .expect("queue depth should succeed");
            assert_eq!(depth.processing, 0);
            assert_eq!(depth.failed, 1);

            let missing_tier_counts = runner
                .storage
                .count_by_status("missing-tier")
                .expect("missing-tier status counts should succeed");
            assert_eq!(missing_tier_counts.failed, 1);
            assert_eq!(missing_tier_counts.pending, 0);
        });
    }

    #[test]
    fn run_worker_reclaims_stale_jobs_before_processing() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let sink = Arc::new(InMemoryVectorSink::default());
            let fast = Arc::new(StubEmbedder::new("fast-tier", 2, None, 1.0));
            let runner = make_runner(
                JobQueueConfig {
                    visibility_timeout_ms: 5,
                    stale_job_threshold_ms: 5,
                    ..JobQueueConfig::default()
                },
                PipelineConfig {
                    process_batch_size: 1,
                    worker_idle_sleep_ms: 1,
                    worker_max_idle_cycles: Some(1),
                    ..PipelineConfig::default()
                },
                fast,
                None,
                Arc::clone(&sink),
            );

            let _ = runner
                .ingest(IngestRequest::new("doc-stale", "stale queue row"))
                .expect("ingest should succeed");
            let claimed = runner
                .queue
                .claim_batch("worker-pre", 1)
                .expect("claim should succeed");
            assert_eq!(claimed.len(), 1);

            let stale_started = unix_timestamp_ms()
                .expect("timestamp should resolve")
                .saturating_sub(10_000);
            let params = [
                SqliteValue::Integer(stale_started),
                SqliteValue::Integer(claimed[0].job_id),
            ];
            runner
                .storage
                .connection()
                .execute_with_params_sync(
                    "UPDATE embedding_jobs SET started_at = ?1 WHERE job_id = ?2;",
                    &params,
                )
                .expect("stale timestamp update should succeed");

            let shutdown = AtomicBool::new(false);
            let report = runner
                .run_worker(&cx, "worker-main", &shutdown)
                .await
                .expect("run_worker should succeed");
            assert_eq!(report.reclaimed_on_startup, 1);
            assert_eq!(report.jobs_completed, 1);
            assert_eq!(sink.entries().len(), 1);
        });
    }

    #[test]
    fn process_batch_with_multiple_workers_keeps_disjoint_results() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let sink = Arc::new(InMemoryVectorSink::default());
            let fast = Arc::new(StubEmbedder::new("fast-tier", 3, None, 0.5));
            let runner = make_runner(
                JobQueueConfig::default(),
                PipelineConfig {
                    process_batch_size: 1,
                    ..PipelineConfig::default()
                },
                fast,
                None,
                Arc::clone(&sink),
            );

            for idx in 0..3 {
                let request = IngestRequest::new(format!("doc-{idx}"), format!("text-{idx}"));
                let _ = runner.ingest(request).expect("ingest should succeed");
            }

            let _ = runner
                .process_batch(&cx, "worker-a")
                .await
                .expect("worker a should succeed");
            let _ = runner
                .process_batch(&cx, "worker-b")
                .await
                .expect("worker b should succeed");
            let _ = runner
                .process_batch(&cx, "worker-c")
                .await
                .expect("worker c should succeed");

            let persisted = sink.entries();
            let doc_ids: HashSet<_> = persisted.iter().map(|entry| entry.doc_id.clone()).collect();
            assert_eq!(persisted.len(), 3);
            assert_eq!(doc_ids.len(), 3);

            let depth = runner
                .queue
                .queue_depth()
                .expect("queue depth should succeed");
            assert_eq!(depth.pending, 0);
            assert_eq!(depth.processing, 0);
        });
    }

    #[test]
    fn ingest_recovers_from_zombie_pending_state() {
        asupersync::test_utils::run_test_with_cx(|_cx| async move {
            let sink = Arc::new(InMemoryVectorSink::default());
            let fast = Arc::new(StubEmbedder::new("fast-tier", 2, None, 1.0));
            let runner = make_runner(
                JobQueueConfig::default(),
                PipelineConfig::default(),
                fast,
                None,
                sink,
            );

            // 1. Ingest document (creates job + pending status)
            let _ = runner
                .ingest(IngestRequest::new("doc-zombie", "content"))
                .expect("initial ingest should succeed");

            let initial_depth = runner.queue.queue_depth().expect("depth");
            assert_eq!(initial_depth.pending, 1);

            // 2. Manually delete the job to create zombie state
            // (Status remains 'pending' in embedding_status, but job is gone)
            runner
                .storage
                .connection()
                .execute_sync("DELETE FROM embedding_jobs;")
                .expect("manual delete should succeed");

            let zombie_depth = runner.queue.queue_depth().expect("depth");
            assert_eq!(zombie_depth.pending, 0);

            // 3. Ingest same document again
            let repair = runner
                .ingest(IngestRequest::new("doc-zombie", "content"))
                .expect("repair ingest should succeed");

            // 4. Should be treated as New (to trigger re-enqueue)
            assert_eq!(repair.action, IngestAction::New);
            assert!(repair.fast_job_enqueued);

            // 5. Job should be back
            let repaired_depth = runner.queue.queue_depth().expect("depth");
            assert_eq!(repaired_depth.pending, 1);
        });
    }

    #[test]
    fn ingest_stores_correlation_id_in_metadata() {
        let sink = Arc::new(InMemoryVectorSink::default());
        let fast = Arc::new(StubEmbedder::new("fast-tier", 2, None, 1.0));
        let runner = make_runner(
            JobQueueConfig::default(),
            PipelineConfig::default(),
            fast,
            None,
            sink,
        );

        let mut request = IngestRequest::new("doc-corr", "correlated");
        request.correlation_id = Some("corr-123".to_owned());
        let result = runner.ingest(request).expect("ingest should succeed");
        assert_eq!(result.correlation_id, "corr-123");

        let doc = runner
            .storage
            .get_document("doc-corr")
            .expect("fetch should succeed")
            .expect("document should exist");
        let stored =
            extract_correlation_id(doc.metadata.as_ref()).expect("correlation id should exist");
        assert_eq!(stored, "corr-123");
    }

    #[test]
    fn ingest_unchanged_document_updates_metadata_without_reenqueue() {
        let sink = Arc::new(InMemoryVectorSink::default());
        let fast = Arc::new(StubEmbedder::new("fast-tier", 2, None, 1.0));
        let runner = make_runner(
            JobQueueConfig::default(),
            PipelineConfig::default(),
            fast,
            None,
            sink,
        );

        let mut first = IngestRequest::new("doc-metadata-refresh", "stable content");
        first.correlation_id = Some("corr-1".to_owned());
        first.metadata = Some(Value::String("first".to_owned()));
        let first_result = runner.ingest(first).expect("first ingest should succeed");
        assert_eq!(first_result.action, IngestAction::New);
        assert!(first_result.fast_job_enqueued);

        let mut second = IngestRequest::new("doc-metadata-refresh", "stable content");
        second.correlation_id = Some("corr-2".to_owned());
        second.metadata = Some(Value::String("second".to_owned()));
        let second_result = runner.ingest(second).expect("second ingest should succeed");
        assert_eq!(second_result.action, IngestAction::Unchanged);
        assert!(!second_result.fast_job_enqueued);
        assert!(!second_result.quality_job_enqueued);

        let doc = runner
            .storage
            .get_document("doc-metadata-refresh")
            .expect("fetch should succeed")
            .expect("document should exist");
        let correlation_id =
            extract_correlation_id(doc.metadata.as_ref()).expect("correlation id should exist");
        assert_eq!(correlation_id, "corr-2");
        let payload = doc
            .metadata
            .as_ref()
            .and_then(|value| value.get("payload"))
            .and_then(Value::as_str)
            .expect("payload metadata should exist");
        assert_eq!(payload, "second");

        let depth = runner
            .queue
            .queue_depth()
            .expect("queue depth should succeed");
        assert_eq!(depth.pending, 1);
    }

    #[test]
    fn ingest_returns_queue_full_when_backpressured() {
        let sink = Arc::new(InMemoryVectorSink::default());
        let fast = Arc::new(StubEmbedder::new("fast-tier", 2, None, 1.0));
        let runner = make_runner(
            JobQueueConfig {
                backpressure_threshold: 0,
                ..JobQueueConfig::default()
            },
            PipelineConfig::default(),
            fast,
            None,
            sink,
        );

        let _ = runner
            .ingest(IngestRequest::new("doc-first", "first"))
            .expect("first ingest should seed pending queue");
        let error = runner
            .ingest(IngestRequest::new("doc-second", "second"))
            .expect_err("second ingest should trip queue backpressure");

        assert!(
            matches!(error, SearchError::QueueFull { .. }),
            "expected QueueFull error, received {error:?}"
        );
        if let SearchError::QueueFull { pending, capacity } = error {
            assert!(pending >= 1, "expected non-zero pending jobs");
            assert_eq!(capacity, 0);
        }
    }

    #[test]
    fn ingest_allows_new_docs_when_only_delayed_pending_jobs_exist() {
        let sink = Arc::new(InMemoryVectorSink::default());
        let fast = Arc::new(StubEmbedder::new("fast-tier", 2, None, 1.0));
        let runner = make_runner(
            JobQueueConfig {
                backpressure_threshold: 0,
                retry_base_delay_ms: 60_000,
                ..JobQueueConfig::default()
            },
            PipelineConfig::default(),
            fast,
            None,
            sink,
        );

        let _ = runner
            .ingest(IngestRequest::new("doc-delayed", "first"))
            .expect("first ingest should seed queue");
        let claimed = runner
            .queue
            .claim_batch("worker-delayed", 1)
            .expect("claim should succeed");
        assert_eq!(claimed.len(), 1);

        let fail_result = runner
            .queue
            .fail(
                &claimed[0],
                &claimed[0]
                    .content_hash
                    .expect("ingested job has content hash"),
                "transient",
            )
            .expect("fail should schedule retry");
        assert!(
            matches!(
                fail_result,
                ClaimOutcome::Applied(FailResult::Retried { .. })
            ),
            "first failure should schedule a retry, got {fail_result:?}"
        );

        let depth = runner
            .queue
            .queue_depth()
            .expect("queue depth should succeed");
        assert_eq!(depth.pending, 1, "one delayed pending retry should exist");
        assert_eq!(
            depth.ready_pending, 0,
            "delayed pending retry must not count as ready pending"
        );

        let result = runner
            .ingest(IngestRequest::new("doc-fresh", "second"))
            .expect("ingest should not be blocked by delayed-only pending jobs");
        assert_eq!(result.action, IngestAction::New);
        assert!(result.fast_job_enqueued);
    }

    #[test]
    fn ingest_emits_document_ingested_log_with_content_hash() {
        let sink = Arc::new(InMemoryVectorSink::default());
        let fast = Arc::new(StubEmbedder::new("fast-tier", 2, None, 1.0));
        let runner = make_runner(
            JobQueueConfig::default(),
            PipelineConfig::default(),
            fast,
            None,
            sink,
        );

        let text = "observability-ready payload";
        let expected_hash = ContentHasher::hash_hex(text);
        let ((), logs) = with_captured_logs(move || {
            let result = runner
                .ingest(IngestRequest::new("doc-log", text))
                .expect("ingest should succeed");
            assert_eq!(result.action, IngestAction::New);
        });

        assert!(logs.contains("document_ingested"), "logs: {logs}");
        assert!(logs.contains("doc_id=doc-log"), "logs: {logs}");
        assert!(logs.contains("action=new"), "logs: {logs}");
        assert!(logs.contains("content_hash="), "logs: {logs}");
        assert!(logs.contains(expected_hash.as_str()), "logs: {logs}");
    }

    #[test]
    fn process_batch_emits_job_completed_log_with_duration_ms() {
        let ((), logs) = with_captured_logs(|| {
            asupersync::test_utils::run_test_with_cx(|cx| async move {
                let sink = Arc::new(InMemoryVectorSink::default());
                let fast = Arc::new(StubEmbedder::new("fast-tier", 2, None, 1.0));
                let runner = make_runner(
                    JobQueueConfig::default(),
                    PipelineConfig::default(),
                    fast,
                    None,
                    sink,
                );

                let _ = runner
                    .ingest(IngestRequest::new("doc-job-log", "job completion logging"))
                    .expect("ingest should succeed");
                let processed = runner
                    .process_batch(&cx, "worker-log")
                    .await
                    .expect("process_batch should succeed");
                assert_eq!(processed.jobs_completed, 1);
            });
        });

        assert!(logs.contains("job_completed"), "logs: {logs}");
        assert!(logs.contains("embedder_id=fast-tier"), "logs: {logs}");
        assert!(logs.contains("job_id="), "logs: {logs}");
        assert!(logs.contains("duration_ms="), "logs: {logs}");
    }

    #[test]
    fn run_worker_emits_crash_recovery_warn_with_recovered_job_count() {
        let ((), logs) = with_captured_logs(|| {
            asupersync::test_utils::run_test_with_cx(|cx| async move {
                let sink = Arc::new(InMemoryVectorSink::default());
                let fast = Arc::new(StubEmbedder::new("fast-tier", 2, None, 1.0));
                let runner = make_runner(
                    JobQueueConfig {
                        visibility_timeout_ms: 5,
                        stale_job_threshold_ms: 5,
                        ..JobQueueConfig::default()
                    },
                    PipelineConfig {
                        process_batch_size: 1,
                        worker_idle_sleep_ms: 1,
                        worker_max_idle_cycles: Some(1),
                        ..PipelineConfig::default()
                    },
                    fast,
                    None,
                    Arc::clone(&sink),
                );

                let _ = runner
                    .ingest(IngestRequest::new("doc-recover", "recover me"))
                    .expect("ingest should succeed");
                let claimed = runner
                    .queue
                    .claim_batch("worker-pre", 1)
                    .expect("claim should succeed");
                let stale_started = unix_timestamp_ms()
                    .expect("timestamp should resolve")
                    .saturating_sub(10_000);
                let params = [
                    SqliteValue::Integer(stale_started),
                    SqliteValue::Integer(claimed[0].job_id),
                ];
                runner
                    .storage
                    .connection()
                    .execute_with_params_sync(
                        "UPDATE embedding_jobs SET started_at = ?1 WHERE job_id = ?2;",
                        &params,
                    )
                    .expect("stale timestamp update should succeed");

                let shutdown = AtomicBool::new(false);
                let report = runner
                    .run_worker(&cx, "worker-recover", &shutdown)
                    .await
                    .expect("run_worker should succeed");
                assert_eq!(report.reclaimed_on_startup, 1);
            });
        });

        assert!(logs.contains("crash_recovery"), "logs: {logs}");
        assert!(logs.contains("worker-recover"), "logs: {logs}");
        assert!(logs.contains("recovered_job_count=1"), "logs: {logs}");
    }

    #[test]
    fn shutdown_flag_stops_worker_loop() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let sink = Arc::new(InMemoryVectorSink::default());
            let fast = Arc::new(StubEmbedder::new("fast-tier", 2, None, 1.0));
            let runner = make_runner(
                JobQueueConfig::default(),
                PipelineConfig {
                    worker_idle_sleep_ms: 1,
                    worker_max_idle_cycles: None,
                    ..PipelineConfig::default()
                },
                fast,
                None,
                sink,
            );

            let shutdown = AtomicBool::new(true);
            let report = runner
                .run_worker(&cx, "worker-stop", &shutdown)
                .await
                .expect("run_worker should stop cleanly");
            assert_eq!(report.batches_processed, 0);
            assert_eq!(report.jobs_completed, 0);

            // Ensure no work was accidentally executed.
            let depth = runner
                .queue
                .queue_depth()
                .expect("queue depth should succeed");
            assert_eq!(depth.pending, 0);
            assert_eq!(depth.processing, 0);
        });
    }

    #[test]
    fn worker_respects_idle_cycle_limit() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let sink = Arc::new(InMemoryVectorSink::default());
            let fast = Arc::new(StubEmbedder::new("fast-tier", 2, None, 1.0));
            let runner = make_runner(
                JobQueueConfig::default(),
                PipelineConfig {
                    worker_idle_sleep_ms: 1,
                    worker_max_idle_cycles: Some(2),
                    ..PipelineConfig::default()
                },
                fast,
                None,
                sink,
            );

            let shutdown = AtomicBool::new(false);
            let report = runner
                .run_worker(&cx, "worker-idle", &shutdown)
                .await
                .expect("run_worker should stop after idle cycles");
            assert_eq!(report.idle_cycles, 2);
        });
    }

    #[test]
    fn batch_ingest_reports_action_breakdown() {
        let sink = Arc::new(InMemoryVectorSink::default());
        let fast = Arc::new(StubEmbedder::new("fast-tier", 2, None, 1.0));
        let runner = make_runner(
            JobQueueConfig::default(),
            PipelineConfig::default(),
            fast,
            None,
            sink,
        );

        let first = IngestRequest::new("doc-a", "hello");
        let second = IngestRequest::new("doc-b", "");
        let third = IngestRequest::new("doc-a", "hello");
        let summary = runner
            .ingest_batch(&[first, second, third])
            .expect("batch ingest should succeed");

        assert_eq!(summary.requested, 3);
        assert_eq!(summary.inserted, 1);
        assert_eq!(summary.skipped, 1);
        assert_eq!(summary.unchanged, 1);
    }

    #[test]
    fn pipeline_metrics_accumulate_ingest_and_processing_counts() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let sink = Arc::new(InMemoryVectorSink::default());
            let fast = Arc::new(StubEmbedder::new("fast-tier", 2, None, 1.0));
            let metrics = Arc::new(PipelineMetrics::default());
            let runner = make_runner(
                JobQueueConfig::default(),
                PipelineConfig::default(),
                fast,
                None,
                sink,
            )
            .with_metrics(Arc::clone(&metrics));

            let _ = runner
                .ingest(IngestRequest::new("doc-m", "metrics"))
                .expect("ingest should succeed");
            let _ = runner
                .process_batch(&cx, "worker-m")
                .await
                .expect("process should succeed");

            let snapshot = metrics.snapshot();
            assert_eq!(snapshot.total_ingest_calls, 1);
            assert_eq!(snapshot.total_ingest_inserted, 1);
            assert_eq!(snapshot.total_jobs_claimed, 1);
            assert_eq!(snapshot.total_jobs_completed, 1);
            assert_eq!(snapshot.total_jobs_failed, 0);
        });
    }

    #[test]
    fn hash_embedder_jobs_are_skipped_during_processing() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let sink = Arc::new(InMemoryVectorSink::default());
            let fast = Arc::new(StubEmbedder::new("fnv1a-384", 2, None, 1.0));
            let runner = make_runner(
                JobQueueConfig::default(),
                PipelineConfig::default(),
                fast,
                None,
                Arc::clone(&sink),
            );

            let result = runner
                .ingest(IngestRequest::new("doc-hash", "hash tier"))
                .expect("ingest should succeed");
            assert!(!result.fast_job_enqueued, "hash tier should not enqueue");

            // Manually insert a hash-tier queue row to exercise skip path in process_batch.
            let params = [
                SqliteValue::Text("doc-hash".to_owned().into()),
                SqliteValue::Text("fnv1a-384".to_owned().into()),
                SqliteValue::Integer(1),
                SqliteValue::Integer(unix_timestamp_ms().expect("timestamp should resolve")),
                SqliteValue::Blob(ContentHasher::hash("hash tier").to_vec().into()),
            ];
            runner
                .storage
                .connection().execute_with_params_sync("INSERT INTO embedding_jobs (\
                doc_id, embedder_id, priority, submitted_at, status, retry_count, max_retries, content_hash\
             ) VALUES (?1, ?2, ?3, ?4, 'pending', 0, 1, ?5);",
            &params,)
                .expect("manual queue insert should succeed");

            let processed = runner
                .process_batch(&cx, "worker-hash")
                .await
                .expect("process should succeed");
            assert_eq!(processed.jobs_skipped, 1);
            assert!(
                sink.entries().is_empty(),
                "hash tier should not persist vectors"
            );
        });
    }

    #[test]
    fn process_batch_stops_at_checkpoint_when_cancelled() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let sink = Arc::new(InMemoryVectorSink::default());
            let fast = Arc::new(StubEmbedder::new("fast-tier", 2, None, 1.0));
            let runner = make_runner(
                JobQueueConfig::default(),
                PipelineConfig::default(),
                fast,
                None,
                Arc::clone(&sink),
            );

            runner
                .ingest(IngestRequest::new("doc-cancel", "cancel me"))
                .expect("ingest should enqueue a processable job");

            cx.cancel_with(asupersync::CancelKind::User, Some("pipeline cancel probe"));
            let error = runner
                .process_batch(&cx, "worker-cancel")
                .await
                .expect_err("cancelled process_batch must not complete the job");
            assert!(
                matches!(error, SearchError::Cancelled { ref phase, .. } if phase == "storage.pipeline.process_batch"),
                "expected process_batch checkpoint cancel, got {error:?}"
            );
            assert!(
                sink.entries().is_empty(),
                "cancelled process_batch must not persist vectors"
            );
        });
    }

    // ─── Utility function tests (bd-1vp2) ───────────────────────────────

    #[test]
    fn truncate_chars_empty_string() {
        assert_eq!(truncate_chars("", 10), "");
    }

    #[test]
    fn truncate_chars_shorter_than_limit() {
        assert_eq!(truncate_chars("hello", 10), "hello");
    }

    #[test]
    fn truncate_chars_exact_boundary() {
        assert_eq!(truncate_chars("abcde", 5), "abcde");
    }

    #[test]
    fn truncate_chars_one_over_boundary() {
        assert_eq!(truncate_chars("abcdef", 5), "abcde");
    }

    #[test]
    fn truncate_chars_multibyte_unicode() {
        // 3 chars: each 3 bytes in UTF-8
        let input = "\u{1F600}\u{1F601}\u{1F602}";
        let result = truncate_chars(input, 2);
        assert_eq!(result.chars().count(), 2);
    }

    /// BYTE-IDENTITY GATE: the `O(max_chars)` `truncate_chars` must equal the former
    /// `chars().count()`+`take` implementation for every input — within/at/over the limit, ASCII,
    /// multibyte, combining marks, empty, and `max_chars == 0`.
    #[test]
    fn truncate_chars_matches_slow() {
        let ascii = "the quick brown fox jumps over the lazy dog ".repeat(40);
        let multi = "café déjà 日本語 🚀 ".repeat(40);
        let combining = "a\u{0301}e\u{0301}o\u{0301} ".repeat(40);
        let inputs = [
            "",
            "x",
            "hello",
            "abcde",
            "abcdef",
            "\u{1F600}\u{1F601}\u{1F602}",
            ascii.as_str(),
            multi.as_str(),
            combining.as_str(),
        ];
        for input in inputs {
            for max_chars in [0_usize, 1, 2, 5, 10, 400, 100_000] {
                assert_eq!(
                    super::truncate_chars(input, max_chars),
                    super::truncate_chars_slow(input, max_chars),
                    "mismatch max_chars={max_chars} len={}",
                    input.len()
                );
            }
        }
    }

    /// BYTE-IDENTITY GATE: the ASCII-fast `content_char_len` must equal `chars().count()` for ASCII,
    /// pure-multibyte (byte-len ≠ char-count), combining marks, emoji, mixed, and empty text.
    #[test]
    fn content_char_len_matches_slow() {
        let ascii = "the quick brown fox 123 ".repeat(50);
        let multi = "café 日本語 🚀 ".repeat(50);
        let combining = "a\u{0301}e\u{0301} ".repeat(50);
        for input in [
            "",
            "x",
            "hello world",
            "café déjà vu",
            "日本語のテスト",
            "a\u{0301}b\u{1F600}c",
            ascii.as_str(),
            multi.as_str(),
            combining.as_str(),
        ] {
            assert_eq!(
                super::content_char_len(input),
                super::content_char_len_slow(input),
                "mismatch for byte-len {}",
                input.len()
            );
        }
    }

    #[test]
    fn is_hash_embedder_prefix_match() {
        assert!(is_hash_embedder("fnv1a-384"));
        assert!(is_hash_embedder("fnv1a-256"));
        assert!(is_hash_embedder("fnv1a-"));
    }

    #[test]
    fn is_hash_embedder_legacy_id() {
        assert!(is_hash_embedder("hash/fnv1a"));
    }

    #[test]
    fn is_hash_embedder_non_hash() {
        assert!(!is_hash_embedder("fast-tier"));
        assert!(!is_hash_embedder("quality-tier"));
        assert!(!is_hash_embedder(""));
        assert!(!is_hash_embedder("fnv1a"));
    }

    #[test]
    fn ensure_non_empty_rejects_empty() {
        let err = ensure_non_empty("", "doc_id").unwrap_err();
        assert!(err.to_string().contains("doc_id"));
    }

    #[test]
    fn ensure_non_empty_rejects_whitespace_only() {
        let err = ensure_non_empty("   ", "worker_id").unwrap_err();
        assert!(err.to_string().contains("worker_id"));
    }

    #[test]
    fn ensure_non_empty_accepts_valid() {
        assert!(ensure_non_empty("hello", "field").is_ok());
    }

    #[test]
    fn ingest_action_name_all_variants() {
        assert_eq!(ingest_action_name(&IngestAction::New), "new");
        assert_eq!(ingest_action_name(&IngestAction::Updated), "updated");
        assert_eq!(ingest_action_name(&IngestAction::Unchanged), "unchanged");
        assert_eq!(
            ingest_action_name(&IngestAction::Skipped {
                reason: "test".to_owned()
            }),
            "skipped"
        );
    }

    #[test]
    fn resolve_correlation_id_explicit() {
        let result = resolve_correlation_id("doc-1", Some("corr-42".to_owned()));
        assert_eq!(result, "corr-42");
    }

    #[test]
    fn resolve_correlation_id_empty_falls_back() {
        let result = resolve_correlation_id("doc-1", Some(String::new()));
        assert!(result.starts_with("ingest-doc-1-"));
    }

    #[test]
    fn resolve_correlation_id_whitespace_falls_back() {
        let result = resolve_correlation_id("doc-1", Some("   ".to_owned()));
        assert!(result.starts_with("ingest-doc-1-"));
    }

    #[test]
    fn resolve_correlation_id_none_falls_back() {
        let result = resolve_correlation_id("doc-x", None);
        assert!(result.starts_with("ingest-doc-x-"));
    }

    #[test]
    fn with_correlation_metadata_from_none() {
        let result = with_correlation_metadata(None, "corr-1");
        let obj = result.as_object().expect("should be object");
        assert_eq!(
            obj.get("correlation_id").unwrap().as_str().unwrap(),
            "corr-1"
        );
    }

    #[test]
    fn with_correlation_metadata_from_object() {
        let mut map = Map::new();
        map.insert("key".to_owned(), Value::String("value".to_owned()));
        let result = with_correlation_metadata(Some(Value::Object(map)), "corr-2");
        let obj = result.as_object().unwrap();
        assert_eq!(obj.get("key").unwrap().as_str().unwrap(), "value");
        assert_eq!(
            obj.get("correlation_id").unwrap().as_str().unwrap(),
            "corr-2"
        );
    }

    #[test]
    fn with_correlation_metadata_from_non_object_value() {
        let result = with_correlation_metadata(Some(Value::Number(42.into())), "corr-3");
        let obj = result.as_object().unwrap();
        assert_eq!(obj.get("payload").unwrap().as_u64().unwrap(), 42);
        assert_eq!(
            obj.get("correlation_id").unwrap().as_str().unwrap(),
            "corr-3"
        );
    }

    #[test]
    fn extract_correlation_id_present() {
        let mut map = Map::new();
        map.insert(
            "correlation_id".to_owned(),
            Value::String("found".to_owned()),
        );
        let value = Value::Object(map);
        assert_eq!(extract_correlation_id(Some(&value)).unwrap(), "found");
    }

    #[test]
    fn extract_correlation_id_missing_key() {
        let map = Map::new();
        let value = Value::Object(map);
        assert!(extract_correlation_id(Some(&value)).is_none());
    }

    #[test]
    fn extract_correlation_id_non_object() {
        let value = Value::String("not-an-object".to_owned());
        assert!(extract_correlation_id(Some(&value)).is_none());
    }

    #[test]
    fn extract_correlation_id_none_metadata() {
        assert!(extract_correlation_id(None).is_none());
    }

    #[test]
    fn usize_to_u64_normal() {
        assert_eq!(usize_to_u64(42), 42_u64);
        assert_eq!(usize_to_u64(0), 0_u64);
    }

    #[test]
    fn duration_as_u64_normal() {
        assert_eq!(duration_as_u64(100), 100_u64);
        assert_eq!(duration_as_u64(0), 0_u64);
    }

    #[test]
    fn duration_as_u64_overflow() {
        assert_eq!(duration_as_u64(u128::MAX), u64::MAX);
    }

    // ─── Type defaults and serde (bd-1vp2) ──────────────────────────────

    #[test]
    fn ingest_request_new_defaults() {
        let req = IngestRequest::new("d1", "hello");
        assert_eq!(req.doc_id, "d1");
        assert_eq!(req.text, "hello");
        assert!(req.source_path.is_none());
        assert!(req.metadata.is_none());
        assert!(req.correlation_id.is_none());
        assert!(req.enqueue_quality);
    }

    #[test]
    fn pipeline_config_default_values() {
        let cfg = PipelineConfig::default();
        assert_eq!(cfg.fast_priority, 1);
        assert_eq!(cfg.quality_priority, 0);
        assert_eq!(cfg.process_batch_size, 32);
        assert_eq!(cfg.worker_idle_sleep_ms, 25);
        assert_eq!(cfg.worker_max_idle_cycles, Some(1));
    }

    #[test]
    fn batch_ingest_result_default_all_zeros() {
        let r = BatchIngestResult::default();
        assert_eq!(r.requested, 0);
        assert_eq!(r.inserted, 0);
        assert_eq!(r.updated, 0);
        assert_eq!(r.unchanged, 0);
        assert_eq!(r.skipped, 0);
        assert_eq!(r.fast_jobs_enqueued, 0);
        assert_eq!(r.quality_jobs_enqueued, 0);
    }

    #[test]
    fn batch_process_result_default_all_zeros() {
        let r = BatchProcessResult::default();
        assert_eq!(r.jobs_claimed, 0);
        assert_eq!(r.jobs_completed, 0);
        assert_eq!(r.jobs_failed, 0);
        assert_eq!(r.jobs_skipped, 0);
        assert_eq!(r.jobs_suppressed, 0);
        assert_eq!(r.embed_time, Duration::ZERO);
        assert_eq!(r.total_time, Duration::ZERO);
    }

    #[test]
    fn worker_report_default_all_zeros() {
        let r = WorkerReport::default();
        assert_eq!(r.reclaimed_on_startup, 0);
        assert_eq!(r.batches_processed, 0);
        assert_eq!(r.jobs_completed, 0);
        assert_eq!(r.jobs_failed, 0);
        assert_eq!(r.jobs_skipped, 0);
        assert_eq!(r.jobs_suppressed, 0);
        assert_eq!(r.idle_cycles, 0);
    }

    #[test]
    fn pipeline_metrics_snapshot_default() {
        let snap = PipelineMetricsSnapshot::default();
        assert_eq!(snap.total_ingest_calls, 0);
        assert_eq!(snap.total_ingest_inserted, 0);
        assert_eq!(snap.total_ingest_updated, 0);
        assert_eq!(snap.total_ingest_unchanged, 0);
        assert_eq!(snap.total_ingest_skipped, 0);
        assert_eq!(snap.total_jobs_claimed, 0);
        assert_eq!(snap.total_jobs_completed, 0);
        assert_eq!(snap.total_jobs_failed, 0);
        assert_eq!(snap.total_jobs_skipped, 0);
        assert_eq!(snap.total_jobs_suppressed, 0);
        assert_eq!(snap.total_embed_time_us, 0);
        assert_eq!(snap.total_reclaimed, 0);
    }

    #[test]
    fn pipeline_metrics_default_snapshot_is_zero() {
        let metrics = PipelineMetrics::default();
        let snap = metrics.snapshot();
        assert_eq!(snap.total_ingest_calls, 0);
        assert_eq!(snap.total_jobs_completed, 0);
        assert_eq!(snap.total_embed_time_us, 0);
    }

    #[test]
    fn in_memory_vector_sink_default_is_empty() {
        let sink = InMemoryVectorSink::default();
        assert!(sink.entries().is_empty());
    }

    #[test]
    #[allow(clippy::arc_with_non_send_sync)]
    fn in_memory_vector_sink_persist_accumulates() {
        let sink = InMemoryVectorSink::default();
        let cx = Cx::for_testing();
        let storage = Arc::new(Storage::open_in_memory().unwrap());
        let queue = PersistentJobQueue::new(Arc::clone(&storage), JobQueueConfig::default());
        let first = IdentityBoundEmbedding {
            values: vec![1.0, 2.0],
            identity: EmbeddingIdentityBundleV1::explicit_test_model("fast", 2),
        };
        let second = IdentityBoundEmbedding {
            values: vec![3.0, 4.0],
            identity: EmbeddingIdentityBundleV1::explicit_test_model("fast", 2),
        };
        for (doc_id, embedding) in [("doc-1", &first), ("doc-2", &second)] {
            let hash = ContentHasher::hash(doc_id);
            storage
                .upsert_document(&DocumentRecord::new(
                    doc_id,
                    doc_id,
                    hash,
                    doc_id.len(),
                    1,
                    1,
                ))
                .unwrap();
            queue.enqueue(doc_id, "fast", &hash, 0).unwrap();
            let claim = queue.claim_batch("sink-test", 1).unwrap().pop().unwrap();
            assert!(matches!(
                sink.persist(&ClaimedEmbeddingWrite::new(
                    &cx, &queue, &claim, &hash, embedding,
                ))
                .unwrap(),
                ClaimOutcome::Applied(())
            ));
        }
        let entries = sink.entries();
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].doc_id, "doc-1");
        assert_eq!(entries[1].doc_id, "doc-2");
        assert_eq!(entries[0].embedding, first);
        assert_eq!(entries[1].embedding, second);
    }

    #[test]
    fn ingest_request_serde_roundtrip() {
        let req = IngestRequest {
            doc_id: "d1".into(),
            text: "hello".to_owned(),
            source_path: Some("/tmp/f.rs".to_owned()),
            metadata: Some(Value::Bool(true)),
            correlation_id: Some("corr-99".to_owned()),
            enqueue_quality: false,
        };
        let json = serde_json::to_string(&req).unwrap();
        let decoded: IngestRequest = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, req);
    }

    #[test]
    fn ingest_action_serde_roundtrip_all_variants() {
        for action in [
            IngestAction::New,
            IngestAction::Updated,
            IngestAction::Unchanged,
            IngestAction::Skipped {
                reason: "empty".to_owned(),
            },
        ] {
            let json = serde_json::to_string(&action).unwrap();
            let decoded: IngestAction = serde_json::from_str(&json).unwrap();
            assert_eq!(decoded, action);
        }
    }

    #[test]
    fn pipeline_config_serde_roundtrip() {
        let cfg = PipelineConfig {
            fast_priority: 5,
            quality_priority: 3,
            process_batch_size: 64,
            worker_idle_sleep_ms: 50,
            worker_max_idle_cycles: Some(10),
        };
        let json = serde_json::to_string(&cfg).unwrap();
        let decoded: PipelineConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, cfg);
    }

    #[test]
    fn batch_process_result_serde_roundtrip() {
        let r = BatchProcessResult {
            jobs_claimed: 12,
            jobs_completed: 8,
            jobs_failed: 1,
            jobs_skipped: 1,
            jobs_suppressed: 2,
            terminal_failures: 0,
            embed_time: Duration::from_millis(42),
            total_time: Duration::from_millis(100),
        };
        let json = serde_json::to_string(&r).unwrap();
        let decoded: BatchProcessResult = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, r);
    }

    #[test]
    fn worker_report_serde_roundtrip() {
        let r = WorkerReport {
            reclaimed_on_startup: 3,
            batches_processed: 5,
            jobs_completed: 40,
            jobs_failed: 2,
            jobs_skipped: 1,
            jobs_suppressed: 2,
            idle_cycles: 7,
            terminal_failures_encountered: 0,
        };
        let json = serde_json::to_string(&r).unwrap();
        let decoded: WorkerReport = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, r);
    }

    // ─── Edge case tests requiring storage (bd-1vp2) ────────────────────

    #[test]
    fn ingest_empty_doc_id_rejected() {
        let sink = Arc::new(InMemoryVectorSink::default());
        let fast = Arc::new(StubEmbedder::new("fast-tier", 2, None, 1.0));
        let runner = make_runner(
            JobQueueConfig::default(),
            PipelineConfig::default(),
            fast,
            None,
            sink,
        );

        let err = runner
            .ingest(IngestRequest::new("", "content"))
            .expect_err("empty doc_id should fail");
        assert!(err.to_string().contains("doc_id"), "error: {err}");
    }

    #[test]
    fn ingest_whitespace_only_doc_id_rejected() {
        let sink = Arc::new(InMemoryVectorSink::default());
        let fast = Arc::new(StubEmbedder::new("fast-tier", 2, None, 1.0));
        let runner = make_runner(
            JobQueueConfig::default(),
            PipelineConfig::default(),
            fast,
            None,
            sink,
        );

        let err = runner
            .ingest(IngestRequest::new("   ", "content"))
            .expect_err("whitespace doc_id should fail");
        assert!(err.to_string().contains("doc_id"), "error: {err}");
    }

    #[test]
    fn ingest_whitespace_only_text_skipped() {
        let sink = Arc::new(InMemoryVectorSink::default());
        let fast = Arc::new(StubEmbedder::new("fast-tier", 2, None, 1.0));
        let runner = make_runner(
            JobQueueConfig::default(),
            PipelineConfig::default(),
            fast,
            None,
            sink,
        );

        let result = runner
            .ingest(IngestRequest::new("doc-ws", "   \t\n  "))
            .expect("whitespace text should not error");
        assert!(
            matches!(result.action, IngestAction::Skipped { .. }),
            "expected Skipped, got {:?}",
            result.action
        );
        assert!(!result.fast_job_enqueued);
        assert!(!result.quality_job_enqueued);
    }

    #[test]
    fn process_batch_empty_worker_id_rejected() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let sink = Arc::new(InMemoryVectorSink::default());
            let fast = Arc::new(StubEmbedder::new("fast-tier", 2, None, 1.0));
            let runner = make_runner(
                JobQueueConfig::default(),
                PipelineConfig::default(),
                fast,
                None,
                sink,
            );

            let err = runner
                .process_batch(&cx, "")
                .await
                .expect_err("empty worker_id should fail");
            assert!(err.to_string().contains("worker_id"), "error: {err}");
        });
    }

    #[test]
    fn run_worker_empty_worker_id_rejected() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let sink = Arc::new(InMemoryVectorSink::default());
            let fast = Arc::new(StubEmbedder::new("fast-tier", 2, None, 1.0));
            let runner = make_runner(
                JobQueueConfig::default(),
                PipelineConfig::default(),
                fast,
                None,
                sink,
            );

            let shutdown = AtomicBool::new(false);
            let err = runner
                .run_worker(&cx, "", &shutdown)
                .await
                .expect_err("empty worker_id should fail");
            assert!(err.to_string().contains("worker_id"), "error: {err}");
        });
    }

    #[test]
    fn process_batch_no_jobs_returns_zero_claimed() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let sink = Arc::new(InMemoryVectorSink::default());
            let fast = Arc::new(StubEmbedder::new("fast-tier", 2, None, 1.0));
            let runner = make_runner(
                JobQueueConfig::default(),
                PipelineConfig::default(),
                fast,
                None,
                sink,
            );

            let result = runner
                .process_batch(&cx, "idle-worker")
                .await
                .expect("empty batch should succeed");
            assert_eq!(result.jobs_claimed, 0);
            assert_eq!(result.jobs_completed, 0);
            assert_eq!(result.jobs_failed, 0);
            assert_eq!(result.jobs_skipped, 0);
        });
    }

    #[test]
    fn ingest_without_quality_embedder_skips_quality_job() {
        let sink = Arc::new(InMemoryVectorSink::default());
        let fast = Arc::new(StubEmbedder::new("fast-tier", 2, None, 1.0));
        let runner = make_runner(
            JobQueueConfig::default(),
            PipelineConfig::default(),
            fast,
            None, // no quality embedder
            sink,
        );

        let result = runner
            .ingest(IngestRequest::new("doc-nq", "no quality"))
            .expect("ingest should succeed");
        assert!(result.fast_job_enqueued);
        assert!(!result.quality_job_enqueued);
    }

    #[test]
    fn ingest_with_enqueue_quality_false_skips_quality() {
        let sink = Arc::new(InMemoryVectorSink::default());
        let fast = Arc::new(StubEmbedder::new("fast-tier", 2, None, 1.0));
        let quality = Arc::new(StubEmbedder::new("quality-tier", 4, None, 2.0));
        let runner = make_runner(
            JobQueueConfig::default(),
            PipelineConfig::default(),
            fast,
            Some(quality),
            sink,
        );

        let mut req = IngestRequest::new("doc-noq", "skip quality");
        req.enqueue_quality = false;
        let result = runner.ingest(req).expect("ingest should succeed");
        assert!(result.fast_job_enqueued);
        assert!(!result.quality_job_enqueued);
    }

    #[test]
    fn runner_config_accessor_returns_configured_values() {
        let sink = Arc::new(InMemoryVectorSink::default());
        let fast = Arc::new(StubEmbedder::new("fast-tier", 2, None, 1.0));
        let custom_config = PipelineConfig {
            fast_priority: 10,
            quality_priority: 5,
            process_batch_size: 64,
            worker_idle_sleep_ms: 100,
            worker_max_idle_cycles: Some(99),
        };
        let runner = make_runner(JobQueueConfig::default(), custom_config, fast, None, sink);

        let cfg = runner.config();
        assert_eq!(cfg.fast_priority, 10);
        assert_eq!(cfg.quality_priority, 5);
        assert_eq!(cfg.process_batch_size, 64);
        assert_eq!(cfg.worker_idle_sleep_ms, 100);
        assert_eq!(cfg.worker_max_idle_cycles, Some(99));
    }

    #[test]
    fn runner_debug_shows_embedder_ids() {
        let sink = Arc::new(InMemoryVectorSink::default());
        let fast = Arc::new(StubEmbedder::new("fast-tier", 2, None, 1.0));
        let quality = Arc::new(StubEmbedder::new("quality-tier", 4, None, 2.0));
        let runner = make_runner(
            JobQueueConfig::default(),
            PipelineConfig::default(),
            fast,
            Some(quality),
            sink,
        );

        let debug = format!("{runner:?}");
        assert!(debug.contains("fast-tier"), "debug: {debug}");
        assert!(debug.contains("quality-tier"), "debug: {debug}");
    }

    #[test]
    fn fallback_correlation_id_contains_doc_id() {
        let id = fallback_correlation_id("my-doc");
        assert!(id.starts_with("ingest-my-doc-"));
    }

    #[test]
    fn pipeline_error_creates_subsystem_error() {
        let err = pipeline_error("test message");
        assert!(
            matches!(err, SearchError::SubsystemError { .. }),
            "expected SubsystemError, got {err:?}"
        );
        if let SearchError::SubsystemError { subsystem, .. } = err {
            assert_eq!(subsystem, "storage_pipeline");
        }
    }

    #[test]
    fn persisted_embedding_clone_and_eq() {
        let e = PersistedEmbedding {
            doc_id: "d".into(),
            embedder_id: "e".to_owned(),
            embedding: IdentityBoundEmbedding {
                values: vec![1.0, 2.0],
                identity: EmbeddingIdentityBundleV1::explicit_test_model("e", 2),
            },
        };
        let e2 = e.clone();
        assert_eq!(e, e2);
    }

    #[test]
    fn ingest_result_clone_and_serde() {
        let r = IngestResult {
            doc_id: "d".into(),
            action: IngestAction::New,
            fast_job_enqueued: true,
            quality_job_enqueued: false,
            correlation_id: "c".to_owned(),
        };
        let json = serde_json::to_string(&r).unwrap();
        let decoded: IngestResult = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, r);
    }

    #[test]
    fn ingest_same_as_fast_embedder_id_skips_quality() {
        // When quality embedder has the SAME id as fast, quality job should not be enqueued
        let sink = Arc::new(InMemoryVectorSink::default());
        let fast = Arc::new(StubEmbedder::new("shared-tier", 2, None, 1.0));
        let quality = Arc::new(StubEmbedder::new("shared-tier", 4, None, 2.0));
        let runner = make_runner(
            JobQueueConfig::default(),
            PipelineConfig::default(),
            fast,
            Some(quality),
            sink,
        );

        let result = runner
            .ingest(IngestRequest::new("doc-dup-tier", "same tier"))
            .expect("ingest should succeed");
        assert!(result.fast_job_enqueued);
        assert!(
            !result.quality_job_enqueued,
            "quality should be skipped when same as fast"
        );
    }
}

// ─── Integration tests (bd-3w1.17) ─────────────────────────────────────────
//
// These tests verify cross-component interactions within the storage pipeline:
// document ingestion, embedding job processing, staleness detection, crash
// recovery, content change detection, and metrics accumulation.
#[cfg(test)]
mod integration_tests {
    #![allow(clippy::arc_with_non_send_sync)]

    use std::collections::HashSet;
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;

    use frankensearch_core::canonicalize::DefaultCanonicalizer;
    use frankensearch_core::traits::{ModelCategory, SearchFuture};
    use frankensearch_core::{Canonicalizer, Embedder, EmbeddingIdentityBundleV1, SearchError};
    use fsqlite_types::value::SqliteValue;

    use crate::connection::Storage;
    use crate::index_metadata::{BuildTrigger, RecordBuildParams};
    use crate::job_queue::{JobQueueConfig, PersistentJobQueue};
    use crate::schema::SCHEMA_VERSION;
    use crate::staleness::{
        RecommendedAction, StalenessConfig, StalenessLevel, StorageBackedStaleness,
    };

    use super::*;

    // ── Shared test helpers ─────────────────────────────────────────────

    #[derive(Debug)]
    struct StubEmbedder {
        id: &'static str,
        dim: usize,
        identity: EmbeddingIdentityBundleV1,
        fail_on_substring: Option<&'static str>,
        fill: f32,
    }

    impl StubEmbedder {
        fn new(
            id: &'static str,
            dim: usize,
            fail_on_substring: Option<&'static str>,
            fill: f32,
        ) -> Self {
            Self {
                id,
                dim,
                identity: EmbeddingIdentityBundleV1::explicit_test_model(
                    id,
                    u32::try_from(dim).expect("test dimension fits u32"),
                ),
                fail_on_substring,
                fill,
            }
        }
    }

    impl Embedder for StubEmbedder {
        fn identity(&self) -> SearchResult<&EmbeddingIdentityBundleV1> {
            Ok(&self.identity)
        }

        fn embed<'a>(
            &'a self,
            _cx: &'a asupersync::Cx,
            text: &'a str,
        ) -> SearchFuture<'a, Vec<f32>> {
            let should_fail = self
                .fail_on_substring
                .is_some_and(|needle| text.contains(needle));
            let dim = self.dim;
            let fill = self.fill;
            let model_id = self.id.to_owned();
            Box::pin(async move {
                if should_fail {
                    return Err(SearchError::EmbeddingFailed {
                        model: model_id,
                        source: Box::new(std::io::Error::other("stub embedder failure")),
                    });
                }
                Ok(vec![fill; dim])
            })
        }

        fn dimension(&self) -> usize {
            self.dim
        }

        fn id(&self) -> &str {
            self.id
        }

        fn model_name(&self) -> &str {
            self.id
        }

        fn is_semantic(&self) -> bool {
            !is_hash_embedder(self.id)
        }

        fn category(&self) -> ModelCategory {
            if is_hash_embedder(self.id) {
                ModelCategory::HashEmbedder
            } else {
                ModelCategory::StaticEmbedder
            }
        }
    }

    fn make_runner(
        queue_config: JobQueueConfig,
        pipeline_config: PipelineConfig,
        fast_embedder: Arc<dyn Embedder>,
        quality_embedder: Option<Arc<dyn Embedder>>,
        sink: Arc<InMemoryVectorSink>,
    ) -> StorageBackedJobRunner {
        let storage = Arc::new(Storage::open_in_memory().expect("storage should open"));
        let queue = Arc::new(PersistentJobQueue::new(Arc::clone(&storage), queue_config));
        let canonicalizer: Arc<dyn Canonicalizer> = Arc::new(DefaultCanonicalizer::default());
        let mut runner =
            StorageBackedJobRunner::new(storage, queue, canonicalizer, fast_embedder, sink)
                .with_config(pipeline_config);
        if let Some(quality_embedder) = quality_embedder {
            runner = runner.with_quality_embedder(quality_embedder);
        }
        runner
    }

    fn make_runner_with_storage(
        storage: Arc<Storage>,
        queue_config: JobQueueConfig,
        pipeline_config: PipelineConfig,
        fast_embedder: Arc<dyn Embedder>,
        quality_embedder: Option<Arc<dyn Embedder>>,
        sink: Arc<InMemoryVectorSink>,
    ) -> StorageBackedJobRunner {
        let queue = Arc::new(PersistentJobQueue::new(Arc::clone(&storage), queue_config));
        let canonicalizer: Arc<dyn Canonicalizer> = Arc::new(DefaultCanonicalizer::default());
        let mut runner =
            StorageBackedJobRunner::new(storage, queue, canonicalizer, fast_embedder, sink)
                .with_config(pipeline_config);
        if let Some(quality_embedder) = quality_embedder {
            runner = runner.with_quality_embedder(quality_embedder);
        }
        runner
    }

    fn sample_build_params(name: &str, embedder_id: &str, doc_count: i64) -> RecordBuildParams {
        RecordBuildParams {
            index_name: name.to_owned(),
            index_type: "fsvi".to_owned(),
            embedder_id: embedder_id.to_owned(),
            embedder_revision: Some("v1.0".to_owned()),
            dimension: 256,
            record_count: doc_count,
            source_doc_count: doc_count,
            build_duration_ms: 42,
            trigger: BuildTrigger::Initial,
            file_path: None,
            file_size_bytes: None,
            file_hash: None,
            schema_version: Some(SCHEMA_VERSION),
            config_json: None,
            fec_path: None,
            fec_size_bytes: None,
            notes: None,
            mean_norm: None,
            variance: None,
        }
    }

    // ── Test 1: Full pipeline (ingest 100 docs → embed → verify metrics) ──

    #[test]
    fn full_pipeline_ingest_process_and_verify_metrics() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let sink = Arc::new(InMemoryVectorSink::default());
            let fast = Arc::new(StubEmbedder::new("fast-tier", 4, None, 1.0));
            let quality = Arc::new(StubEmbedder::new("quality-tier", 4, None, 2.0));
            let metrics = Arc::new(PipelineMetrics::default());
            let runner = make_runner(
                JobQueueConfig::default(),
                PipelineConfig {
                    process_batch_size: 50,
                    worker_max_idle_cycles: Some(1),
                    worker_idle_sleep_ms: 1,
                    ..PipelineConfig::default()
                },
                fast,
                Some(quality),
                Arc::clone(&sink),
            )
            .with_metrics(Arc::clone(&metrics));

            // Ingest 100 documents.
            for i in 0..100 {
                let request = IngestRequest::new(
                    format!("doc-{i}"),
                    format!("Document number {i} about Rust ownership and borrowing"),
                );
                let result = runner.ingest(request).expect("ingest should succeed");
                assert_eq!(result.action, IngestAction::New);
                assert!(result.fast_job_enqueued);
                assert!(result.quality_job_enqueued);
            }

            // Verify queue depth: 200 jobs (100 fast + 100 quality).
            let depth = runner.queue.queue_depth().expect("queue depth");
            assert_eq!(depth.pending, 200);

            // Process all jobs via worker loop.
            let shutdown = AtomicBool::new(false);
            let report = runner
                .run_worker(&cx, "integration-worker", &shutdown)
                .await
                .expect("worker should succeed");

            assert_eq!(report.jobs_completed, 200);
            assert_eq!(report.jobs_failed, 0);

            // Verify embeddings persisted: 100 fast + 100 quality = 200.
            let entries = sink.entries();
            assert_eq!(entries.len(), 200);

            let fast_entries: Vec<_> = entries
                .iter()
                .filter(|e| e.embedder_id == "fast-tier")
                .collect();
            assert_eq!(fast_entries.len(), 100);
            assert_eq!(
                entries
                    .iter()
                    .filter(|e| e.embedder_id == "quality-tier")
                    .count(),
                100
            );

            // Verify unique doc_ids across fast tier.
            let fast_doc_ids: HashSet<_> = fast_entries.iter().map(|e| e.doc_id.clone()).collect();
            assert_eq!(fast_doc_ids.len(), 100);

            // Verify metrics counters.
            let snap = metrics.snapshot();
            assert_eq!(snap.total_ingest_calls, 100);
            assert_eq!(snap.total_ingest_inserted, 100);
            assert_eq!(snap.total_jobs_claimed, 200);
            assert_eq!(snap.total_jobs_completed, 200);
            assert_eq!(snap.total_jobs_failed, 0);

            // Verify embedding status in storage.
            let fast_counts = runner.storage.count_by_status("fast-tier").expect("counts");
            assert_eq!(fast_counts.embedded, 100);
            assert_eq!(fast_counts.pending, 0);

            let quality_counts = runner
                .storage
                .count_by_status("quality-tier")
                .expect("counts");
            assert_eq!(quality_counts.embedded, 100);

            // Queue should be completely drained.
            let final_depth = runner.queue.queue_depth().expect("final depth");
            assert_eq!(final_depth.pending, 0);
            assert_eq!(final_depth.processing, 0);
            assert_eq!(final_depth.completed, 200);
        });
    }

    // ── Test 2: Incremental update with staleness detection ────────────

    #[test]
    fn incremental_update_detects_new_documents_as_stale() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let storage = Arc::new(Storage::open_in_memory().expect("storage"));
            let sink = Arc::new(InMemoryVectorSink::default());
            let fast = Arc::new(StubEmbedder::new("fast-tier", 4, None, 1.0));
            let runner = make_runner_with_storage(
                Arc::clone(&storage),
                JobQueueConfig::default(),
                PipelineConfig {
                    process_batch_size: 100,
                    worker_max_idle_cycles: Some(1),
                    worker_idle_sleep_ms: 1,
                    ..PipelineConfig::default()
                },
                fast,
                None,
                Arc::clone(&sink),
            );

            // Phase 1: Ingest and process initial 50 documents.
            for i in 0..50 {
                runner
                    .ingest(IngestRequest::new(
                        format!("doc-{i}"),
                        format!("Initial content for document {i}"),
                    ))
                    .expect("ingest");
            }
            let shutdown = AtomicBool::new(false);
            let report = runner
                .run_worker(&cx, "worker-phase1", &shutdown)
                .await
                .expect("phase1 worker");
            assert_eq!(report.jobs_completed, 50);

            // Record an index build so staleness has a baseline.
            storage
                .record_index_build(&sample_build_params("idx-fast", "fast-tier", 50))
                .expect("record build");

            // Staleness should be None right after build (no new docs).
            let detector = StorageBackedStaleness::with_defaults(Arc::clone(&storage));
            let report = detector.check("idx-fast", Some("v1.0")).expect("check");
            assert!(!report.is_stale);
            assert_eq!(report.level, StalenessLevel::None);

            // Phase 2: Ingest 20 more documents.
            for i in 50..70 {
                runner
                    .ingest(IngestRequest::new(
                        format!("doc-{i}"),
                        format!("New content for document {i}"),
                    ))
                    .expect("ingest");
            }

            // Staleness should now detect new documents.
            let report = detector.check("idx-fast", Some("v1.0")).expect("check");
            assert!(report.is_stale);
            assert!(report.stats.docs_changed_since_build >= 20);
            // 20 new docs / 50 baseline = 40% > 30% threshold → FullRebuild.
            assert!(
                matches!(
                    &report.recommended_action,
                    RecommendedAction::FullRebuild { .. }
                        | RecommendedAction::IncrementalUpdate { .. }
                ),
                "expected rebuild or incremental, got {:?}",
                report.recommended_action
            );

            // Process incremental embedding jobs.
            let shutdown2 = AtomicBool::new(false);
            let report = runner
                .run_worker(&cx, "worker-phase2", &shutdown2)
                .await
                .expect("phase2 worker");
            assert_eq!(report.jobs_completed, 20);

            // All 70 documents should now have embeddings.
            assert_eq!(sink.entries().len(), 70);
            let doc_ids: HashSet<_> = sink.entries().iter().map(|e| e.doc_id.clone()).collect();
            assert_eq!(doc_ids.len(), 70);
        });
    }

    // ── Test 3: Content change detection ───────────────────────────────

    #[test]
    fn content_change_detection_re_embeds_updated_documents() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let sink = Arc::new(InMemoryVectorSink::default());
            let fast = Arc::new(StubEmbedder::new("fast-tier", 4, None, 1.0));
            let runner = make_runner(
                JobQueueConfig::default(),
                PipelineConfig {
                    process_batch_size: 100,
                    worker_max_idle_cycles: Some(1),
                    worker_idle_sleep_ms: 1,
                    ..PipelineConfig::default()
                },
                fast,
                None,
                Arc::clone(&sink),
            );

            // Phase 1: Ingest and process 50 documents.
            for i in 0..50 {
                runner
                    .ingest(IngestRequest::new(
                        format!("doc-{i}"),
                        format!("Original content for document {i}"),
                    ))
                    .expect("ingest");
            }
            let shutdown = AtomicBool::new(false);
            let report = runner
                .run_worker(&cx, "worker-phase1", &shutdown)
                .await
                .expect("phase1");
            assert_eq!(report.jobs_completed, 50);

            // Phase 2: Update 10 documents with new content (same doc_ids).
            let mut updated_count = 0;
            for i in 0..10 {
                let result = runner
                    .ingest(IngestRequest::new(
                        format!("doc-{i}"),
                        format!("UPDATED content for document {i} with totally new text"),
                    ))
                    .expect("re-ingest");
                assert_eq!(
                    result.action,
                    IngestAction::Updated,
                    "doc-{i} should be detected as Updated"
                );
                assert!(result.fast_job_enqueued);
                updated_count += 1;
            }
            assert_eq!(updated_count, 10);

            // Re-ingesting same unchanged documents should detect no change.
            for i in 10..20 {
                let result = runner
                    .ingest(IngestRequest::new(
                        format!("doc-{i}"),
                        format!("Original content for document {i}"),
                    ))
                    .expect("unchanged ingest");
                assert_eq!(result.action, IngestAction::Unchanged);
                assert!(!result.fast_job_enqueued);
            }

            // Process the 10 re-embedding jobs.
            let shutdown2 = AtomicBool::new(false);
            let report = runner
                .run_worker(&cx, "worker-phase2", &shutdown2)
                .await
                .expect("phase2");
            assert_eq!(report.jobs_completed, 10);

            // Verify: 60 total embeddings (50 original + 10 re-embeds).
            assert_eq!(sink.entries().len(), 60);

            // Verify the updated docs appear with the latest embedding.
            // Each updated doc should have 2 entries (original + update).
            assert_eq!(
                sink.entries()
                    .iter()
                    .filter(|e| {
                        let idx: usize = e.doc_id.strip_prefix("doc-").unwrap().parse().unwrap();
                        idx < 10
                    })
                    .count(),
                20
            );
        });
    }

    // ── Test 4: Crash recovery (stale job reclamation) ─────────────────

    #[test]
    fn crash_recovery_reclaims_stale_jobs_and_avoids_duplicates() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let storage = Arc::new(Storage::open_in_memory().expect("storage"));
            let sink = Arc::new(InMemoryVectorSink::default());
            let fast = Arc::new(StubEmbedder::new("fast-tier", 4, None, 1.0));

            let queue_config = JobQueueConfig {
                visibility_timeout_ms: 5,
                stale_job_threshold_ms: 5,
                ..JobQueueConfig::default()
            };

            // Phase 1: Ingest 50 documents.
            let runner1 = make_runner_with_storage(
                Arc::clone(&storage),
                queue_config,
                PipelineConfig {
                    process_batch_size: 25,
                    worker_max_idle_cycles: Some(1),
                    worker_idle_sleep_ms: 1,
                    ..PipelineConfig::default()
                },
                Arc::clone(&fast) as Arc<dyn Embedder>,
                None,
                Arc::clone(&sink),
            );

            for i in 0..50 {
                runner1
                    .ingest(IngestRequest::new(
                        format!("doc-{i}"),
                        format!("Document content {i}"),
                    ))
                    .expect("ingest");
            }

            // Claim a batch of 25 jobs (simulating a worker that starts).
            let claimed = runner1
                .queue
                .claim_batch("crashing-worker", 25)
                .expect("claim");
            assert_eq!(claimed.len(), 25);

            // "Crash": Force the claimed jobs to look stale by backdating started_at.
            let stale_ts = unix_timestamp_ms()
                .expect("timestamp")
                .saturating_sub(100_000);
            for job in &claimed {
                let params = [
                    SqliteValue::Integer(stale_ts),
                    SqliteValue::Integer(job.job_id),
                ];
                storage
                    .connection()
                    .execute_with_params_sync(
                        "UPDATE embedding_jobs SET started_at = ?1 WHERE job_id = ?2;",
                        &params,
                    )
                    .expect("backdate");
            }

            // Phase 2: New runner on same storage (simulating restart).
            let sink2 = Arc::new(InMemoryVectorSink::default());
            let runner2 = make_runner_with_storage(
                Arc::clone(&storage),
                queue_config,
                PipelineConfig {
                    process_batch_size: 50,
                    worker_max_idle_cycles: Some(1),
                    worker_idle_sleep_ms: 1,
                    ..PipelineConfig::default()
                },
                fast,
                None,
                Arc::clone(&sink2),
            );

            // run_worker calls reclaim_stale_jobs() on startup.
            let shutdown = AtomicBool::new(false);
            let report = runner2
                .run_worker(&cx, "recovery-worker", &shutdown)
                .await
                .expect("recovery worker");

            // All 25 stale jobs should have been reclaimed.
            assert_eq!(report.reclaimed_on_startup, 25);

            // All 50 jobs should be completed (25 remaining pending + 25 reclaimed).
            assert_eq!(report.jobs_completed, 50);

            // Verify no duplicate embeddings: each doc_id should appear exactly once.
            let entries = sink2.entries();
            assert_eq!(entries.len(), 50);
            let doc_ids: HashSet<_> = entries.iter().map(|e| e.doc_id.clone()).collect();
            assert_eq!(doc_ids.len(), 50);

            // Queue should be fully drained.
            let depth = runner2.queue.queue_depth().expect("depth");
            assert_eq!(depth.pending, 0);
            assert_eq!(depth.processing, 0);
        });
    }

    // ── Test 5: Batch ingest with mixed actions ────────────────────────

    #[test]
    fn batch_ingest_tracks_mixed_new_unchanged_and_skipped() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let sink = Arc::new(InMemoryVectorSink::default());
            let fast = Arc::new(StubEmbedder::new("fast-tier", 4, None, 1.0));
            let runner = make_runner(
                JobQueueConfig::default(),
                PipelineConfig {
                    process_batch_size: 100,
                    worker_max_idle_cycles: Some(1),
                    worker_idle_sleep_ms: 1,
                    ..PipelineConfig::default()
                },
                fast,
                None,
                Arc::clone(&sink),
            );

            // Initial batch: 20 new documents.
            let initial: Vec<_> = (0..20)
                .map(|i| IngestRequest::new(format!("doc-{i}"), format!("Content {i}")))
                .collect();
            let summary = runner.ingest_batch(&initial).expect("batch1");
            assert_eq!(summary.requested, 20);
            assert_eq!(summary.inserted, 20);
            assert_eq!(summary.unchanged, 0);
            assert_eq!(summary.skipped, 0);

            // Process all.
            let shutdown = AtomicBool::new(false);
            runner
                .run_worker(&cx, "batch-worker", &shutdown)
                .await
                .expect("worker");

            // Second batch: 10 unchanged + 5 updated + 5 empty (skipped).
            let second_batch: Vec<_> = (0..10)
                .map(|i| {
                    // These have the same content → Unchanged.
                    IngestRequest::new(format!("doc-{i}"), format!("Content {i}"))
                })
                .chain((10..15).map(|i| {
                    // Different content → Updated.
                    IngestRequest::new(format!("doc-{i}"), format!("UPDATED content {i}"))
                }))
                .chain((100..105).map(|i| {
                    // Empty text → Skipped.
                    IngestRequest::new(format!("empty-{i}"), String::new())
                }))
                .collect();

            let summary2 = runner.ingest_batch(&second_batch).expect("batch2");
            assert_eq!(summary2.requested, 20);
            assert_eq!(summary2.unchanged, 10);
            assert_eq!(summary2.updated, 5);
            assert_eq!(summary2.skipped, 5);
        });
    }

    // ── Test 6: Metrics accumulation across full ingest-process cycle ──

    #[test]
    fn metrics_accumulate_correctly_across_multiple_cycles() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let sink = Arc::new(InMemoryVectorSink::default());
            let fast = Arc::new(StubEmbedder::new("fast-tier", 4, Some("fail-me"), 1.0));
            let metrics = Arc::new(PipelineMetrics::default());
            let runner = make_runner(
                JobQueueConfig {
                    max_retries: 0,
                    ..JobQueueConfig::default()
                },
                PipelineConfig {
                    process_batch_size: 100,
                    worker_max_idle_cycles: Some(1),
                    worker_idle_sleep_ms: 1,
                    ..PipelineConfig::default()
                },
                fast,
                None,
                Arc::clone(&sink),
            )
            .with_metrics(Arc::clone(&metrics));

            // Cycle 1: 8 good documents + 2 that fail embedding.
            for i in 0..8 {
                runner
                    .ingest(IngestRequest::new(
                        format!("good-{i}"),
                        format!("Safe text {i}"),
                    ))
                    .expect("ingest good");
            }
            for i in 0..2 {
                runner
                    .ingest(IngestRequest::new(
                        format!("bad-{i}"),
                        format!("This will fail-me {i}"),
                    ))
                    .expect("ingest bad");
            }
            // Also ingest 3 empty docs (skipped at ingest time).
            for i in 0..3 {
                let result = runner
                    .ingest(IngestRequest::new(format!("empty-{i}"), String::new()))
                    .expect("ingest empty");
                assert!(matches!(result.action, IngestAction::Skipped { .. }));
            }

            let shutdown = AtomicBool::new(false);
            let report = runner
                .run_worker(&cx, "metrics-worker", &shutdown)
                .await
                .expect("worker");
            assert_eq!(report.jobs_completed, 8);
            assert_eq!(report.jobs_failed, 2);

            let snap = metrics.snapshot();
            assert_eq!(snap.total_ingest_calls, 13);
            assert_eq!(snap.total_ingest_inserted, 10);
            assert_eq!(snap.total_ingest_skipped, 3);
            assert_eq!(snap.total_jobs_claimed, 10);
            assert_eq!(snap.total_jobs_completed, 8);
            assert_eq!(snap.total_jobs_failed, 2);

            // Storage metrics.
            let storage_snap = runner.storage.metrics_snapshot();
            assert!(
                storage_snap.tx_commits > 0,
                "should have committed transactions"
            );
        });
    }

    // ── Test 7: Staleness levels and recommended actions ───────────────

    #[test]
    fn staleness_integration_across_lifecycle() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let storage = Arc::new(Storage::open_in_memory().expect("storage"));
            let sink = Arc::new(InMemoryVectorSink::default());
            let fast = Arc::new(StubEmbedder::new("fast-tier", 4, None, 1.0));
            let runner = make_runner_with_storage(
                Arc::clone(&storage),
                JobQueueConfig::default(),
                PipelineConfig {
                    process_batch_size: 200,
                    worker_max_idle_cycles: Some(1),
                    worker_idle_sleep_ms: 1,
                    ..PipelineConfig::default()
                },
                fast,
                None,
                Arc::clone(&sink),
            );

            let detector = StorageBackedStaleness::new(
                Arc::clone(&storage),
                StalenessConfig {
                    min_change_threshold: 5,
                    ..StalenessConfig::default()
                },
            );

            // Before any build: NeverBuilt → Critical.
            let report = detector.check("idx", None).expect("check");
            assert_eq!(report.level, StalenessLevel::Critical);
            assert!(matches!(
                report.recommended_action,
                RecommendedAction::FullRebuild { .. }
            ));

            // Ingest and process 50 documents.
            for i in 0..50 {
                runner
                    .ingest(IngestRequest::new(
                        format!("doc-{i}"),
                        format!("Lifecycle test content {i}"),
                    ))
                    .expect("ingest");
            }
            let shutdown = AtomicBool::new(false);
            runner
                .run_worker(&cx, "lifecycle-worker", &shutdown)
                .await
                .expect("worker");

            // Record build.
            storage
                .record_index_build(&sample_build_params("idx", "fast-tier", 50))
                .expect("build");

            // After build: should be fresh.
            let report = detector.check("idx", Some("v1.0")).expect("check");
            assert!(!report.is_stale);
            assert_eq!(report.level, StalenessLevel::None);

            // Add 3 docs (below threshold of 5) → Minor.
            for i in 50..53 {
                runner
                    .ingest(IngestRequest::new(
                        format!("doc-{i}"),
                        format!("New content {i}"),
                    ))
                    .expect("ingest");
            }
            let report = detector.check("idx", Some("v1.0")).expect("check");
            assert!(report.is_stale);
            assert_eq!(report.level, StalenessLevel::Minor);

            // Add 7 more (total 10 new, above threshold) → Significant.
            for i in 53..60 {
                runner
                    .ingest(IngestRequest::new(
                        format!("doc-{i}"),
                        format!("New content {i}"),
                    ))
                    .expect("ingest");
            }
            let report = detector.check("idx", Some("v1.0")).expect("check");
            assert!(report.is_stale);
            assert_eq!(report.level, StalenessLevel::Significant);
            assert!(matches!(
                report.recommended_action,
                RecommendedAction::IncrementalUpdate { doc_count: 10 }
            ));

            // Change embedder revision → Critical.
            let report = detector.check("idx", Some("v2.0")).expect("check");
            assert_eq!(report.level, StalenessLevel::Critical);
            assert!(matches!(
                report.recommended_action,
                RecommendedAction::FullRebuild { .. }
            ));
        });
    }

    // ── Test 8: Two-tier pipeline with fast + quality embedders ────────

    #[test]
    fn two_tier_pipeline_processes_both_tiers_independently() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let sink = Arc::new(InMemoryVectorSink::default());
            let fast = Arc::new(StubEmbedder::new("fast-tier", 256, None, 0.5));
            let quality = Arc::new(StubEmbedder::new("quality-tier", 384, None, 0.9));
            let metrics = Arc::new(PipelineMetrics::default());
            let runner = make_runner(
                JobQueueConfig::default(),
                PipelineConfig {
                    process_batch_size: 200,
                    worker_max_idle_cycles: Some(1),
                    worker_idle_sleep_ms: 1,
                    ..PipelineConfig::default()
                },
                fast,
                Some(quality),
                Arc::clone(&sink),
            )
            .with_metrics(Arc::clone(&metrics));

            // Ingest 30 documents.
            for i in 0..30 {
                let result = runner
                    .ingest(IngestRequest::new(
                        format!("doc-{i}"),
                        format!("Two-tier test content for document number {i}"),
                    ))
                    .expect("ingest");
                assert!(result.fast_job_enqueued);
                assert!(result.quality_job_enqueued);
            }

            // 60 total jobs (30 fast + 30 quality).
            let depth = runner.queue.queue_depth().expect("depth");
            assert_eq!(depth.pending, 60);

            // Process all.
            let shutdown = AtomicBool::new(false);
            let report = runner
                .run_worker(&cx, "two-tier-worker", &shutdown)
                .await
                .expect("worker");
            assert_eq!(report.jobs_completed, 60);

            // Verify embeddings by tier.
            let entries = sink.entries();
            assert_eq!(entries.len(), 60);

            let fast_entries: Vec<_> = entries
                .iter()
                .filter(|e| e.embedder_id == "fast-tier")
                .collect();
            let quality_entries: Vec<_> = entries
                .iter()
                .filter(|e| e.embedder_id == "quality-tier")
                .collect();
            assert_eq!(fast_entries.len(), 30);
            assert_eq!(quality_entries.len(), 30);

            // Verify dimensionality.
            for e in &fast_entries {
                assert_eq!(e.embedding.values.len(), 256);
                assert!((e.embedding.values[0] - 0.5).abs() < f32::EPSILON);
            }
            for e in &quality_entries {
                assert_eq!(e.embedding.values.len(), 384);
                assert!((e.embedding.values[0] - 0.9).abs() < f32::EPSILON);
            }

            // Verify both tiers show as embedded in storage.
            let fast_counts = runner.storage.count_by_status("fast-tier").expect("counts");
            let quality_counts = runner
                .storage
                .count_by_status("quality-tier")
                .expect("counts");
            assert_eq!(fast_counts.embedded, 30);
            assert_eq!(quality_counts.embedded, 30);
        });
    }

    // ── Test 9: Quick staleness check integration ──────────────────────

    #[test]
    fn quick_staleness_check_tracks_embedding_progress() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let storage = Arc::new(Storage::open_in_memory().expect("storage"));
            let sink = Arc::new(InMemoryVectorSink::default());
            let fast = Arc::new(StubEmbedder::new("fast-tier", 4, None, 1.0));
            let runner = make_runner_with_storage(
                Arc::clone(&storage),
                JobQueueConfig::default(),
                PipelineConfig {
                    process_batch_size: 10,
                    worker_max_idle_cycles: Some(1),
                    worker_idle_sleep_ms: 1,
                    ..PipelineConfig::default()
                },
                fast,
                None,
                Arc::clone(&sink),
            );

            let detector = StorageBackedStaleness::with_defaults(Arc::clone(&storage));

            // Initially no documents: not stale.
            let quick = detector.quick_check("fast-tier").expect("quick");
            assert!(!quick.is_stale);
            assert_eq!(quick.pending_count, 0);

            // Ingest 20 documents. Quick check should detect pending.
            for i in 0..20 {
                runner
                    .ingest(IngestRequest::new(
                        format!("doc-{i}"),
                        format!("Quick check content {i}"),
                    ))
                    .expect("ingest");
            }

            let quick = detector.quick_check("fast-tier").expect("quick");
            assert!(quick.is_stale);
            assert!(quick.pending_count > 0);

            // Process first batch of 10.
            runner
                .process_batch(&cx, "quick-worker")
                .await
                .expect("batch1");

            // Still stale (10 remaining).
            let quick = detector.quick_check("fast-tier").expect("quick");
            assert!(quick.is_stale);

            // Process second batch.
            runner
                .process_batch(&cx, "quick-worker")
                .await
                .expect("batch2");

            // All embedded: not stale.
            let quick = detector.quick_check("fast-tier").expect("quick");
            assert!(!quick.is_stale);
            assert_eq!(quick.pending_count, 0);
        });
    }

    // ── Test 10: Worker partial failure does not block good jobs ────────

    #[test]
    fn partial_failures_do_not_block_successful_jobs() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let sink = Arc::new(InMemoryVectorSink::default());
            // This embedder fails on text containing "poison".
            let fast = Arc::new(StubEmbedder::new("fast-tier", 4, Some("poison"), 1.0));
            let metrics = Arc::new(PipelineMetrics::default());
            let runner = make_runner(
                JobQueueConfig {
                    max_retries: 0,
                    ..JobQueueConfig::default()
                },
                PipelineConfig {
                    process_batch_size: 100,
                    worker_max_idle_cycles: Some(1),
                    worker_idle_sleep_ms: 1,
                    ..PipelineConfig::default()
                },
                fast,
                None,
                Arc::clone(&sink),
            )
            .with_metrics(Arc::clone(&metrics));

            // Ingest a mix of good and bad documents.
            for i in 0..15 {
                runner
                    .ingest(IngestRequest::new(
                        format!("good-{i}"),
                        format!("Perfectly safe content {i}"),
                    ))
                    .expect("ingest good");
            }
            for i in 0..5 {
                runner
                    .ingest(IngestRequest::new(
                        format!("bad-{i}"),
                        format!("This contains poison text {i}"),
                    ))
                    .expect("ingest bad");
            }

            let shutdown = AtomicBool::new(false);
            let report = runner
                .run_worker(&cx, "resilience-worker", &shutdown)
                .await
                .expect("worker");

            // 15 good jobs succeed, 5 fail.
            assert_eq!(report.jobs_completed, 15);
            assert_eq!(report.jobs_failed, 5);

            // Only good embeddings persisted.
            assert_eq!(sink.entries().len(), 15);

            // Failed jobs tracked in queue.
            let depth = runner.queue.queue_depth().expect("depth");
            assert_eq!(depth.failed, 5);
            assert_eq!(depth.completed, 15);

            // Metrics consistent.
            let snap = metrics.snapshot();
            assert_eq!(snap.total_jobs_completed, 15);
            assert_eq!(snap.total_jobs_failed, 5);

            // Storage tracks failed status.
            let counts = runner.storage.count_by_status("fast-tier").expect("counts");
            assert_eq!(counts.embedded, 15);
            assert_eq!(counts.failed, 5);
        });
    }

    #[test]
    fn process_batch_recovers_verified_legacy_source_file() {
        use std::io::Write;
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            // Create a SpyEmbedder that records the text it sees.
            #[derive(Debug)]
            struct SpyEmbedder {
                captured: Arc<Mutex<Option<String>>>,
            }
            impl Embedder for SpyEmbedder {
                fn identity(&self) -> SearchResult<&EmbeddingIdentityBundleV1> {
                    static IDENTITY: std::sync::OnceLock<EmbeddingIdentityBundleV1> =
                        std::sync::OnceLock::new();
                    Ok(IDENTITY
                        .get_or_init(|| EmbeddingIdentityBundleV1::explicit_test_model("spy", 4)))
                }

                fn embed<'a>(&'a self, _cx: &'a Cx, text: &'a str) -> SearchFuture<'a, Vec<f32>> {
                    *self.captured.lock().unwrap() = Some(text.to_owned());
                    Box::pin(async { Ok(vec![0.5; 4]) })
                }
                fn dimension(&self) -> usize {
                    4
                }
                fn id(&self) -> &'static str {
                    "spy"
                }
                fn model_name(&self) -> &'static str {
                    "spy"
                }
                fn is_semantic(&self) -> bool {
                    true
                }
                fn category(&self) -> ModelCategory {
                    ModelCategory::StaticEmbedder
                }
            }
            let sink = Arc::new(InMemoryVectorSink::default());
            let captured = Arc::new(Mutex::new(None));
            let fast = Arc::new(SpyEmbedder {
                captured: Arc::clone(&captured),
            });

            let runner = make_runner(
                JobQueueConfig::default(),
                PipelineConfig::default(),
                fast,
                None,
                Arc::clone(&sink),
            );

            // Create a temp file with content longer than preview limit (400 chars).
            let long_content = "A".repeat(1000);
            let mut temp = tempfile::NamedTempFile::new().expect("tempfile");
            temp.write_all(long_content.as_bytes()).expect("write");
            let path = temp.path().to_string_lossy().into_owned();

            // Ingest with source_path.
            let mut req = IngestRequest::new("doc-file", &long_content);
            req.source_path = Some(path);

            let result = runner.ingest(req).expect("ingest");
            assert_eq!(result.action, IngestAction::New);

            // Check that the preview is truncated in storage.
            let doc = runner
                .storage
                .get_document("doc-file")
                .expect("get")
                .expect("exists");
            assert_eq!(doc.content_preview.len(), 400);

            // Emulate a pre-v9 catalog so this proves file recovery rather
            // than silently exercising the new retained-body fast path.
            runner
                .storage
                .connection()
                .execute_sync("DELETE FROM document_contents WHERE doc_id = 'doc-file';")
                .expect("remove retained body from legacy fixture");

            let processed = runner
                .process_batch(&cx, "worker-spy")
                .await
                .expect("process");
            assert_eq!(processed.jobs_completed, 1);
            assert_eq!(processed.jobs_failed, 0);
            assert_eq!(sink.entries().len(), 1);

            // Verify embedder received full content.
            let captured_text = captured
                .lock()
                .unwrap()
                .take()
                .expect("should have captured text");
            assert_eq!(
                captured_text.len(),
                1000,
                "embedder should see full content"
            );
            assert_eq!(captured_text, long_content);
        });
    }

    #[test]
    fn process_batch_uses_retained_input_when_source_file_is_too_large() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            #[derive(Debug)]
            struct SpyEmbedder {
                captured: Arc<Mutex<Option<String>>>,
            }
            impl Embedder for SpyEmbedder {
                fn identity(&self) -> SearchResult<&EmbeddingIdentityBundleV1> {
                    static IDENTITY: std::sync::OnceLock<EmbeddingIdentityBundleV1> =
                        std::sync::OnceLock::new();
                    Ok(IDENTITY
                        .get_or_init(|| EmbeddingIdentityBundleV1::explicit_test_model("spy", 4)))
                }

                fn embed<'a>(&'a self, _cx: &'a Cx, text: &'a str) -> SearchFuture<'a, Vec<f32>> {
                    *self.captured.lock().unwrap() = Some(text.to_owned());
                    Box::pin(async { Ok(vec![0.5; 4]) })
                }
                fn dimension(&self) -> usize {
                    4
                }
                fn id(&self) -> &'static str {
                    "spy"
                }
                fn model_name(&self) -> &'static str {
                    "spy"
                }
                fn is_semantic(&self) -> bool {
                    true
                }
                fn category(&self) -> ModelCategory {
                    ModelCategory::StaticEmbedder
                }
            }

            let sink = Arc::new(InMemoryVectorSink::default());
            let captured = Arc::new(Mutex::new(None));
            let fast = Arc::new(SpyEmbedder {
                captured: Arc::clone(&captured),
            });
            let runner = make_runner(
                JobQueueConfig::default(),
                PipelineConfig::default(),
                fast,
                None,
                Arc::clone(&sink),
            );

            let mut temp = tempfile::NamedTempFile::new().expect("tempfile");
            temp.as_file_mut()
                .set_len(u64::try_from(MAX_SOURCE_FILE_BYTES + 1).expect("size fits in u64"))
                .expect("set oversized source file length");
            let path = temp.path().to_string_lossy().into_owned();

            let preview_source = "P".repeat(MAX_CONTENT_PREVIEW_CHARS + 120);
            let mut req = IngestRequest::new("doc-file-too-large", &preview_source);
            req.source_path = Some(path);
            let ingest_result = runner.ingest(req).expect("ingest");
            assert_eq!(ingest_result.action, IngestAction::New);

            let processed = runner
                .process_batch(&cx, "worker-spy")
                .await
                .expect("process");
            assert_eq!(processed.jobs_completed, 1);
            assert_eq!(processed.jobs_failed, 0);
            assert_eq!(sink.entries().len(), 1);

            let captured_text = captured
                .lock()
                .unwrap()
                .take()
                .expect("should have captured the complete retained body");
            assert_eq!(captured_text.len(), preview_source.len());
            assert_eq!(captured_text, preview_source);
        });
    }
}
