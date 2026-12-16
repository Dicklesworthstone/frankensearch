//! Stable operational statistics surfaced by Keeper snapshots.

use std::time::Duration;

use frankensearch_core::SearchResult;

/// Point-in-time Quill segment and footprint statistics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SegmentStats {
    /// Schema used by all segments in the snapshot.
    pub schema_id: u64,
    /// Published manifest generation.
    pub published_generation: u64,
    /// Number of immutable FSLX segments.
    pub sealed_segments: usize,
    /// Number of currently visible in-memory delta segments.
    pub delta_segments: usize,
    /// Number of live documents visible to readers.
    pub live_docs: usize,
    /// Number of manifest tombstones not yet folded by compaction.
    pub tombstones: usize,
    /// Bytes occupied by every Quill-managed disk artifact.
    ///
    /// Includes FSLX segments, manifests, repair sidecars, and lifecycle
    /// metadata so callers do not need a separate filesystem walk.
    pub managed_disk_bytes: u64,
    /// Bytes occupied by searchable delta structures.
    pub delta_memory_bytes: u64,
    /// Wall-clock publish time from the current manifest, when available.
    pub last_publish_unix: Option<i64>,
    /// Whether this process currently owns a live writer.
    pub live_writer: bool,
    /// Whether retained quarantined segments require loud degraded surfacing.
    pub degraded: bool,
    /// Number of retained FSLX quarantine artifacts.
    pub quarantined_segments: usize,
    /// Saturating sum of known at-seal rows from quarantined segments.
    pub estimated_missing_docs: u64,
    /// Quarantined segments whose row estimate has aged out of MANIFEST
    /// history.
    pub unknown_missing_doc_segments: usize,
}

impl SegmentStats {
    /// Total sealed and delta segments in the snapshot.
    #[must_use]
    pub const fn total_segments(self) -> usize {
        self.sealed_segments.saturating_add(self.delta_segments)
    }

    /// Fraction of known documents represented by tombstones.
    #[must_use]
    pub fn tombstone_density(self) -> f64 {
        let total = self.live_docs.saturating_add(self.tombstones);
        if total == 0 {
            0.0
        } else {
            self.tombstones as f64 / total as f64
        }
    }

    /// Advisory wall-clock check of time since the last MANIFEST publication.
    ///
    /// Without pending changes this always returns false. A missing stamp
    /// with pending changes returns true. Both timestamps have whole-second
    /// resolution and a backwards clock counts as zero elapsed time.
    /// A long idle period can make this true even for brand-new changes.
    /// [`crate::QuillIndex::commit_if_visibility_due`] checks the actual
    /// pending age on the writer's monotonic clock.
    #[must_use]
    pub fn visibility_barrier_due(
        &self,
        max_visibility_lag: Duration,
        has_unpublished_changes: bool,
        now_unix_s: i64,
    ) -> bool {
        if !has_unpublished_changes {
            return false;
        }
        let Some(last_publish) = self.last_publish_unix else {
            return true;
        };
        Duration::from_secs(now_unix_s.max(last_publish).abs_diff(last_publish))
            >= max_visibility_lag
    }
}

/// Implemented by an index handle once Keeper owns a published snapshot.
pub trait SegmentStatsProvider {
    /// Read lock-free point-in-time segment statistics from a proven readable
    /// publication.
    ///
    /// # Errors
    ///
    /// Returns an error when the provider cannot prove that its statistics
    /// describe a currently readable publication.
    fn segment_stats(&self) -> SearchResult<SegmentStats>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn visibility_barrier_due_preserves_fractional_limits_and_full_timestamp_range() {
        let stats = SegmentStats {
            last_publish_unix: Some(i64::MIN),
            ..SegmentStats::default()
        };
        assert!(!stats.visibility_barrier_due(Duration::from_nanos(1), true, i64::MIN));
        assert!(!stats.visibility_barrier_due(
            Duration::from_micros(1_000_001),
            true,
            i64::MIN + 1
        ));
        assert!(stats.visibility_barrier_due(Duration::from_secs(u64::MAX), true, i64::MAX));
        assert!(!stats.visibility_barrier_due(Duration::MAX, true, i64::MAX));
    }

    #[test]
    fn helpers_cover_empty_and_nonempty_snapshots() {
        assert_eq!(SegmentStats::default().total_segments(), 0);
        assert!(SegmentStats::default().tombstone_density().abs() < f64::EPSILON);

        let stats = SegmentStats {
            sealed_segments: 3,
            delta_segments: 2,
            live_docs: 75,
            tombstones: 25,
            ..SegmentStats::default()
        };
        assert_eq!(stats.total_segments(), 5);
        assert!((stats.tombstone_density() - 0.25).abs() < f64::EPSILON);
    }
}
