//! Bounded reads of receipt-selected original documents.

use std::collections::BTreeSet;

use super::NativeReopenLimits;
use super::snapshot::SelectedSource;
use crate::native_ann::{checkpoint, invalid};
use crate::{Cx, IndexableDocument, SearchResult};
use frankensearch_core::generation::ArtifactGenerationIdentityV1;

/// Immutable source streams selected by their descriptors.
///
/// Each read verifies every stream, its membership and its order across partitions.
/// Exact-ID and page reads retain only matching rows plus bounded scan buffers.
/// They still scan all source bytes, including partitions beyond the last match.
pub struct NativeSourceSelection {
    pub(super) generation: ArtifactGenerationIdentityV1,
    pub(super) documents: usize,
    pub(super) partitions: Vec<SelectedSource>,
    pub(super) limits: NativeReopenLimits,
}

impl NativeSourceSelection {
    pub(super) fn one(source: SelectedSource, limits: NativeReopenLimits) -> Self {
        Self {
            generation: source.generation,
            documents: source.documents,
            partitions: vec![source],
            limits,
        }
    }

    /// Generation authenticated by the selected descriptors.
    #[must_use]
    pub const fn generation(&self) -> ArtifactGenerationIdentityV1 {
        self.generation
    }

    /// Number of source rows declared by the descriptors and checked on every read.
    #[must_use]
    pub const fn document_count(&self) -> usize {
        self.documents
    }

    /// Read all original documents in ID order.
    ///
    /// # Errors
    /// Returns an error on cancellation, I/O or allocation failure, a limit
    /// violation, or a mismatch in content, membership or partition order.
    pub fn read(&self, cx: &Cx) -> SearchResult<Vec<IndexableDocument>> {
        self.collect(cx, |_| true)
    }

    /// Read matching IDs in source order. Missing IDs are omitted.
    ///
    /// # Errors
    /// Propagates the same failures as [`Self::read`], even for a corrupt row
    /// outside the requested set.
    pub fn read_ids(&self, cx: &Cx, ids: &BTreeSet<&str>) -> SearchResult<Vec<IndexableDocument>> {
        self.collect(cx, |id| ids.contains(id))
    }

    /// Read at most `limit` rows strictly after `after_id`, in ID order.
    /// A missing cursor starts at the beginning. The cursor itself need not exist.
    ///
    /// # Errors
    /// Propagates the same failures as [`Self::read`], including errors after
    /// the last row of the requested page.
    pub fn read_page(
        &self,
        cx: &Cx,
        after_id: Option<&str>,
        limit: usize,
    ) -> SearchResult<Vec<IndexableDocument>> {
        let mut remaining = limit;
        self.collect(cx, |id| {
            if remaining == 0 || after_id.is_some_and(|after| id <= after) {
                return false;
            }
            remaining -= 1;
            true
        })
    }

    fn collect(
        &self,
        cx: &Cx,
        mut keep: impl FnMut(&str) -> bool,
    ) -> SearchResult<Vec<IndexableDocument>> {
        let mut documents = Vec::new();
        let mut previous_end: Option<String> = None;
        for source in &self.partitions {
            checkpoint(cx, "native_ann.source_selection.partition")?;
            let bounds = source.scan(cx, self.limits, |doc| {
                if keep(&doc.id) {
                    documents.try_reserve(1).map_err(|_| {
                        invalid(
                            "snapshot.allocation",
                            "rejected",
                            "cannot retain selected source documents",
                        )
                    })?;
                    documents.push(doc);
                }
                Ok(())
            })?;
            if let Some((first, last)) = bounds {
                if previous_end.as_ref().is_some_and(|end| end >= &first) {
                    return Err(invalid(
                        "sharded_builder.source_order",
                        "rejected",
                        "source partitions overlap or are reordered",
                    ));
                }
                previous_end = Some(last);
            }
        }
        checkpoint(cx, "native_ann.source_selection.complete")?;
        Ok(documents)
    }
}
