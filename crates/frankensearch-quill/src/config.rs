//! Explicit Quill configuration.
//!
//! Quill never reads environment variables. Applications may populate this
//! structure from their own configuration layers, but the engine sees only
//! explicit values.

use frankensearch_core::{SearchError, SearchResult};

/// Default Scribe logical accumulation budget (64 MiB).
///
/// Scalar ingest applies this at each completed-document boundary in its
/// active shard. Shared-nothing ingest treats the same value as one
/// width-independent aggregate admission ceiling for the complete generation;
/// a batch that cannot prove it will remain below the ceiling uses the scalar
/// route. Retained container capacity is observed separately and is not this
/// logical byte counter.
pub const DEFAULT_SCRIBE_SHARD_BUDGET_BYTES: usize = 64 * 1024 * 1024;
/// Default searchable delta budget per shard (8 MiB).
pub const DEFAULT_DELTA_BUDGET_BYTES: usize = 8 * 1024 * 1024;
/// Default number of same-tier segments that triggers a merge.
pub const DEFAULT_TIER_FANOUT: usize = 8;
/// Default inclusive upper bound for the small segment tier: one Q1 lease.
pub const DEFAULT_TIER_SMALL_MAX_DOCID_WIDTH: u64 = 1 << 16;
/// Default inclusive upper bound for the medium segment tier: eight Q1 leases.
pub const DEFAULT_TIER_MEDIUM_MAX_DOCID_WIDTH: u64 = 8 << 16;
/// Default number of sealed mini-segments between bulk-build publications.
pub const DEFAULT_BULK_PUBLISH_SEGMENT_CADENCE: usize = 64;
/// Default live-segment tombstone density that triggers compaction.
pub const DEFAULT_COMPACTION_TOMBSTONE_DENSITY: f64 = 0.20;
/// Default maximum hole ratio accepted by the concat-merge policy.
pub const DEFAULT_MERGE_MAX_HOLE_RATIO: f64 = 0.50;
/// Default maximum number of terms produced by one glob expansion.
pub const DEFAULT_GLOB_EXPANSION_LIMIT: usize = 16_384;
/// Default deterministic query-work budget.
///
/// One unit is charged per segment transition, dictionary block, posting
/// block, or phrase candidate whose positions are verified. Ten million keeps
/// ordinary and fixture-corpus queries on the zero-contention fast path while
/// bounding adversarial glob and phrase tails.
pub const DEFAULT_QUERY_FUEL_BUDGET: u64 = 10_000_000;
/// Default cap on independent ingest shards.
pub const DEFAULT_MAX_INGEST_SHARDS: usize = 32;
/// Default publication threshold for pending work at eligible batch boundaries.
pub const DEFAULT_MAX_VISIBILITY_LAG_MS: u64 = 1_000;

/// All engine-level Quill tuning knobs.
///
/// Defaults are deterministic constants, not environment-dependent values.
#[derive(Debug, Clone, PartialEq)]
pub struct QuillConfig {
    /// Logical Scribe accumulation budget.
    ///
    /// Scalar ingest checks the active shard after every complete document.
    /// Shared-nothing ingest uses this as a single aggregate pre-worker bound,
    /// never as `active_shards * budget`. `bytes_reserved`/RSS diagnostics may
    /// exceed it because one document and allocator capacity are indivisible.
    pub scribe_shard_budget_bytes: usize,
    /// Logical byte threshold for explicit visible ingestion to seal its table.
    ///
    /// [`crate::QuillIndex::index_documents_visible`] checks this after privately
    /// building one atomic batch. A crossing seals all visible epochs and the
    /// whole new batch in one durable publication. One caller batch, allocator
    /// capacity and snapshots retained by readers can exceed this threshold;
    /// it is not a hard memory limit. Ordinary staged Scribe ingestion uses
    /// [`Self::scribe_shard_budget_bytes`] instead.
    pub delta_budget_bytes: usize,
    /// Number of segments at one tier that triggers promotion/merge.
    pub tier_fanout: usize,
    /// Inclusive maximum docid-range width classified as a small segment.
    pub tier_small_max_docid_width: u64,
    /// Inclusive maximum docid-range width classified as a medium segment.
    pub tier_medium_max_docid_width: u64,
    /// Suppress ordinary tier merges until [`crate::QuillIndex::finish_bulk_load`].
    pub bulk_load_mode: bool,
    /// Sealed mini-segments between crash-resumable bulk MANIFEST publishes.
    pub bulk_publish_segment_cadence: usize,
    /// Per-segment tombstone density that triggers automatic compaction.
    ///
    /// After content publication, an ordinary commit compacts at most one
    /// source whose density is strictly greater than this threshold and whose
    /// file length is at most [`Self::scribe_shard_budget_bytes`]. That ceiling
    /// bounds selected source bytes, not decoded heap or RSS. Oversized sources
    /// remain eligible for explicit [`crate::QuillIndex::compact`]. Later
    /// commits continue draining eligible sources in document-id order.
    ///
    /// `1.0` disables automatic compaction. Bulk-load commits defer it until
    /// [`crate::QuillIndex::finish_bulk_load`]. Explicit compaction always uses
    /// its caller-supplied [`crate::CompactionPolicy`] independently of this
    /// setting and the automatic source-byte allowance.
    pub compaction_tombstone_density: f64,
    /// Maximum fraction of holes tolerated by concat-merge policy.
    ///
    /// [`crate::plan_tier_merge`] merges a window of same-tier segments only
    /// when its hull is at most this fraction holes, which keeps an ordinary
    /// index from paying for a merge that mostly copies empty address space.
    ///
    /// Holes between segments come from burned lease tails. A writer resumes
    /// exactly at the manifest's document-id high watermark, and the most
    /// recent lease reserves only what it issues, so a session that writes
    /// through one shard leaves no gap: an incremental indexer that publishes
    /// three documents per session moves the watermark by three, and its tiny
    /// segments stay mergeable (#41, bd-k07zw). A session that spreads
    /// batches over several shards burns the unused block tail of every
    /// lease but the last, and an index built from many such sessions can be
    /// mostly holes, so that at the default no window of it is eligible.
    ///
    /// Such a deployment should raise this toward `1.0`. Concat merge
    /// preserves document ids across gaps and the planner keeps merged
    /// intervals pairwise disjoint at any ratio; what a hole-tolerant merge
    /// spends is address space rather than correctness, because it retires
    /// every live shard session so a later append cannot land inside the new
    /// hull.
    pub merge_max_hole_ratio: f64,
    /// Maximum terms a glob may expand into before returning a typed error.
    pub glob_expansion_limit: usize,
    /// Deterministic coarse work-unit ceiling for one query.
    pub query_fuel_budget: u64,
    /// Upper bound on independent ingest shards.
    pub max_ingest_shards: usize,
    /// Force one deterministic shard for replay and conformance runs.
    pub deterministic_ingest: bool,
    /// Monotonic age threshold for publishing pending changes, in milliseconds.
    /// Eligible ingest paths check this at batch boundaries. When due, the
    /// writer seals pending work and publishes a MANIFEST for fresh readers.
    /// A pinned snapshot retains its original view.
    ///
    /// There is no idle timer or deadline for completing publication. Call
    /// [`crate::QuillIndex::commit`] to publish immediately, or poll
    /// [`crate::QuillIndex::commit_if_visibility_due`] from a host-owned timer.
    ///
    /// An embedder that publishes explicitly — one that calls `commit` itself
    /// at points it chooses, and whose own durable checkpoint is written
    /// against those commits — should opt out by setting this to
    /// [`u64::MAX`]. Zero is rejected by [`QuillConfig::validate`] on purpose:
    /// a freshness bound of zero would read as "publish constantly", not as
    /// "no bound", so `u64::MAX` is the sanctioned way to disable the barrier.
    ///
    /// Leaving the barrier on under explicit publication is not merely
    /// wasteful: the automatic MANIFEST can run ahead of the embedder's own
    /// checkpoint, so a resumed ingest re-inserts identities that are already
    /// live and is refused as a duplicate live document id.
    pub max_visibility_lag_ms: u64,
    /// Permit an on-disk writer to quarantine an unrepairable segment and
    /// publish a degraded successor that omits it.
    ///
    /// A durable writer (`create_durable`/`open_durable`) quarantines only what
    /// its repair sidecars cannot restore. A plain writer (`create`/`open`,
    /// which requires the `durability` feature for this flag) verifies every
    /// segment when it opens and quarantines any that fail, without reading or
    /// writing sidecars: the choice for segments that are cheaper to rebuild
    /// from their sources than to protect.
    ///
    /// This is deliberately off for library embedders. Applications that turn
    /// it on must couple the resulting degraded snapshot to a freshness audit
    /// and backfill path.
    pub quarantine_on_unrepairable: bool,
    /// Optional existing owner-private directory for read-only local receipts.
    ///
    /// `None` is strict and remains the default. Only [`crate::QuillSearchIndex`]
    /// open and refresh consult this field. Writers, recovery and maintenance
    /// continue using strict Keeper admission even when this field is set.
    ///
    /// Receipts reuse a prior successful file-prefix check; lazy section checks
    /// remain active. They require supported local Linux storage and immutable
    /// published files. Metadata-preserving faults are outside this policy's
    /// guarantee: reopen with `None` to verify the file bytes again.
    ///
    /// The directory must already exist, be owner-private and be outside the
    /// index. Unusable caches and unsupported storage fall back to full checks.
    /// See [`crate::KeeperSnapshot::open_with_local_receipts`].
    pub read_open_receipt_directory: Option<std::path::PathBuf>,
}

impl Default for QuillConfig {
    fn default() -> Self {
        Self {
            scribe_shard_budget_bytes: DEFAULT_SCRIBE_SHARD_BUDGET_BYTES,
            delta_budget_bytes: DEFAULT_DELTA_BUDGET_BYTES,
            tier_fanout: DEFAULT_TIER_FANOUT,
            tier_small_max_docid_width: DEFAULT_TIER_SMALL_MAX_DOCID_WIDTH,
            tier_medium_max_docid_width: DEFAULT_TIER_MEDIUM_MAX_DOCID_WIDTH,
            bulk_load_mode: false,
            bulk_publish_segment_cadence: DEFAULT_BULK_PUBLISH_SEGMENT_CADENCE,
            compaction_tombstone_density: DEFAULT_COMPACTION_TOMBSTONE_DENSITY,
            merge_max_hole_ratio: DEFAULT_MERGE_MAX_HOLE_RATIO,
            glob_expansion_limit: DEFAULT_GLOB_EXPANSION_LIMIT,
            query_fuel_budget: DEFAULT_QUERY_FUEL_BUDGET,
            max_ingest_shards: DEFAULT_MAX_INGEST_SHARDS,
            deterministic_ingest: false,
            max_visibility_lag_ms: DEFAULT_MAX_VISIBILITY_LAG_MS,
            quarantine_on_unrepairable: false,
            read_open_receipt_directory: None,
        }
    }
}

impl QuillConfig {
    pub(crate) fn visibility_lag_elapsed(&self, age: std::time::Duration) -> bool {
        self.max_visibility_lag_ms != u64::MAX
            && age >= std::time::Duration::from_millis(self.max_visibility_lag_ms)
    }

    /// Validate every knob before the engine allocates resources.
    ///
    /// # Errors
    ///
    /// Returns [`SearchError::InvalidConfig`] for zero budgets/counts or for
    /// non-finite/out-of-range density values.
    pub fn validate(&self) -> SearchResult<()> {
        require_positive("scribe_shard_budget_bytes", self.scribe_shard_budget_bytes)?;
        require_positive("delta_budget_bytes", self.delta_budget_bytes)?;
        if self.tier_fanout < 2 {
            return Err(invalid_config(
                "tier_fanout",
                &self.tier_fanout,
                "must be at least 2",
            ));
        }
        if self.tier_small_max_docid_width == 0 {
            return Err(invalid_config(
                "tier_small_max_docid_width",
                &self.tier_small_max_docid_width,
                "must be greater than zero",
            ));
        }
        if self.tier_medium_max_docid_width <= self.tier_small_max_docid_width {
            return Err(invalid_config(
                "tier_medium_max_docid_width",
                &self.tier_medium_max_docid_width,
                "must be greater than tier_small_max_docid_width",
            ));
        }
        require_positive(
            "bulk_publish_segment_cadence",
            self.bulk_publish_segment_cadence,
        )?;
        require_fraction_open_closed(
            "compaction_tombstone_density",
            self.compaction_tombstone_density,
        )?;
        require_fraction_closed("merge_max_hole_ratio", self.merge_max_hole_ratio)?;
        require_positive("glob_expansion_limit", self.glob_expansion_limit)?;
        if self.query_fuel_budget == 0 {
            return Err(invalid_config(
                "query_fuel_budget",
                &self.query_fuel_budget,
                "must be greater than zero",
            ));
        }
        require_positive("max_ingest_shards", self.max_ingest_shards)?;
        if self.max_visibility_lag_ms == 0 {
            return Err(invalid_config(
                "max_visibility_lag_ms",
                &self.max_visibility_lag_ms,
                "must be positive, use u64::MAX to disable age-triggered publication",
            ));
        }
        Ok(())
    }

    /// Resolve an externally detected parallelism count to Quill's shard count.
    ///
    /// The caller chooses how parallelism is detected. Deterministic mode always
    /// returns one; otherwise the count is clamped to `1..=max_ingest_shards`.
    #[must_use]
    pub fn resolved_ingest_shards(&self, detected_parallelism: usize) -> usize {
        if self.deterministic_ingest {
            1
        } else {
            detected_parallelism
                .max(1)
                .min(self.max_ingest_shards.max(1))
        }
    }
}

fn invalid_config(field: &str, value: &impl ToString, reason: &str) -> SearchError {
    SearchError::InvalidConfig {
        field: field.to_owned(),
        value: value.to_string(),
        reason: reason.to_owned(),
    }
}

fn require_positive(field: &str, value: usize) -> SearchResult<()> {
    if value == 0 {
        Err(invalid_config(field, &value, "must be greater than zero"))
    } else {
        Ok(())
    }
}

fn require_fraction_open_closed(field: &str, value: f64) -> SearchResult<()> {
    if value.is_finite() && value > 0.0 && value <= 1.0 {
        Ok(())
    } else {
        Err(invalid_config(
            field,
            &value,
            "must be finite and in (0, 1]",
        ))
    }
}

fn require_fraction_closed(field: &str, value: f64) -> SearchResult<()> {
    if value.is_finite() && (0.0..=1.0).contains(&value) {
        Ok(())
    } else {
        Err(invalid_config(
            field,
            &value,
            "must be finite and in [0, 1]",
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn visibility_lag_includes_the_exact_threshold_and_respects_opt_out() {
        use std::time::Duration;
        let mut config = QuillConfig {
            max_visibility_lag_ms: 17,
            ..QuillConfig::default()
        };
        assert!(!config.visibility_lag_elapsed(Duration::from_nanos(16_999_999)));
        assert!(config.visibility_lag_elapsed(Duration::from_millis(17)));
        assert!(config.visibility_lag_elapsed(Duration::from_nanos(17_000_001)));
        config.max_visibility_lag_ms = u64::MAX;
        assert!(!config.visibility_lag_elapsed(Duration::MAX));
    }

    #[test]
    fn defaults_are_pinned() {
        assert_eq!(
            QuillConfig::default(),
            QuillConfig {
                scribe_shard_budget_bytes: 64 * 1024 * 1024,
                delta_budget_bytes: 8 * 1024 * 1024,
                tier_fanout: 8,
                tier_small_max_docid_width: 65_536,
                tier_medium_max_docid_width: 524_288,
                bulk_load_mode: false,
                bulk_publish_segment_cadence: 64,
                compaction_tombstone_density: 0.20,
                merge_max_hole_ratio: 0.50,
                glob_expansion_limit: 16_384,
                query_fuel_budget: 10_000_000,
                max_ingest_shards: 32,
                deterministic_ingest: false,
                max_visibility_lag_ms: 1_000,
                quarantine_on_unrepairable: false,
                read_open_receipt_directory: None,
            }
        );
        assert!(QuillConfig::default().validate().is_ok());
    }

    #[test]
    fn shard_resolution_clamps_and_honors_determinism() {
        let mut config = QuillConfig::default();
        assert_eq!(config.resolved_ingest_shards(0), 1);
        assert_eq!(config.resolved_ingest_shards(12), 12);
        assert_eq!(config.resolved_ingest_shards(128), 32);
        config.deterministic_ingest = true;
        assert_eq!(config.resolved_ingest_shards(128), 1);
    }

    #[test]
    fn validation_rejects_boundaries_and_non_finite_values() {
        let mut config = QuillConfig {
            delta_budget_bytes: 0,
            ..QuillConfig::default()
        };
        assert!(matches!(
            config.validate(),
            Err(SearchError::InvalidConfig { field, .. }) if field == "delta_budget_bytes"
        ));

        config = QuillConfig::default();
        config.compaction_tombstone_density = f64::NAN;
        assert!(config.validate().is_err());
        config.compaction_tombstone_density = 0.0;
        assert!(config.validate().is_err());
        config.compaction_tombstone_density = 1.0;
        assert!(config.validate().is_ok());

        config.merge_max_hole_ratio = 0.0;
        assert!(config.validate().is_ok());
        config.merge_max_hole_ratio = 1.01;
        assert!(config.validate().is_err());

        config = QuillConfig::default();
        config.query_fuel_budget = 0;
        assert!(matches!(
            config.validate(),
            Err(SearchError::InvalidConfig { field, .. }) if field == "query_fuel_budget"
        ));

        config = QuillConfig::default();
        config.max_visibility_lag_ms = 0;
        assert!(matches!(
            config.validate(),
            Err(SearchError::InvalidConfig { field, .. }) if field == "max_visibility_lag_ms"
        ));
        config.max_visibility_lag_ms = 1;
        assert!(config.validate().is_ok());

        config.tier_small_max_docid_width = 0;
        assert!(matches!(
            config.validate(),
            Err(SearchError::InvalidConfig { field, .. }) if field == "tier_small_max_docid_width"
        ));
        config = QuillConfig::default();
        config.tier_medium_max_docid_width = config.tier_small_max_docid_width;
        assert!(matches!(
            config.validate(),
            Err(SearchError::InvalidConfig { field, .. }) if field == "tier_medium_max_docid_width"
        ));
        config = QuillConfig::default();
        config.bulk_publish_segment_cadence = 0;
        assert!(matches!(
            config.validate(),
            Err(SearchError::InvalidConfig { field, .. }) if field == "bulk_publish_segment_cadence"
        ));
    }
}
