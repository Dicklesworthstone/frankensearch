//! Resolve main-file flag changes before mutating a batch. The exclusive
//! mapping lock covers resolution, every flush and any compensating rollback.

use std::collections::HashSet;

use super::{
    RECORD_FLAG_TOMBSTONE, SearchError, SearchResult, VectorIndex, VectorIndexData, fnv1a_hash,
    index_corrupted, invalidate_durability_sidecar, is_tombstoned_flags,
};

#[derive(Clone, Copy)]
pub struct FlagUpdate {
    offset: usize,
    original: u16,
}

// Adjacent flags share a synchronous flush. Bound the extent so two sparse
// changes never force a flush through the rest of a large record directory.
const FLUSH_BAND_BYTES: usize = 64 * 1024;

pub fn flag_spans(updates: &[FlagUpdate]) -> impl DoubleEndedIterator<Item = &[FlagUpdate]> {
    updates.chunk_by(|a, b| a.offset / FLUSH_BAND_BYTES == b.offset / FLUSH_BAND_BYTES)
}

impl VectorIndex {
    fn flag_update(&self, row: usize, original: u16) -> SearchResult<FlagUpdate> {
        let offset = self.record_flags_offset(row)?;
        if self.data.get(offset..).is_none_or(|tail| tail.len() < 2) {
            return Err(index_corrupted(
                &self.path,
                "flags offset points beyond mapped data",
            ));
        }
        Ok(FlagUpdate { offset, original })
    }

    pub(super) fn main_flag_updates(&self, ids: &HashSet<&str>) -> SearchResult<Vec<FlagUpdate>> {
        let mut updates = Vec::new();
        let rows = self.record_count();
        if ids.is_empty() || rows == 0 {
            return Ok(updates);
        }

        // The first scan resolves this batch and establishes hash order for
        // the lifetime of the mapping. Flags and WAL writes leave the hashes
        // intact. An old out-of-order directory always needs a scan.
        let binary_depth = rows.ilog2() as usize + 1;
        if self.main_hash_ordered.get() != Some(&true) || ids.len() > rows / binary_depth {
            let hashes: HashSet<_> = ids.iter().map(|id| fnv1a_hash(id.as_bytes())).collect();
            let mut ordered = self.main_hash_ordered.get().copied().unwrap_or(true);
            let mut previous_hash = 0;
            for row in 0..rows {
                let entry = self.record_at(row)?;
                ordered &= previous_hash <= entry.doc_id_hash;
                previous_hash = entry.doc_id_hash;
                if !is_tombstoned_flags(entry.flags)
                    && hashes.contains(&entry.doc_id_hash)
                    && ids.contains(self.doc_id_at(row)?)
                {
                    updates.push(self.flag_update(row, entry.flags)?);
                }
            }
            let _ = self.main_hash_ordered.set(ordered);
        } else {
            for &id in ids {
                let Some((start, end)) = self.hash_range(fnv1a_hash(id.as_bytes()))? else {
                    continue;
                };
                for row in start..end {
                    let entry = self.record_at(row)?;
                    if !is_tombstoned_flags(entry.flags) && self.doc_id_at(row)? == id {
                        updates.push(self.flag_update(row, entry.flags)?);
                    }
                }
            }
            updates.sort_unstable_by_key(|update| update.offset);
        }
        Ok(updates)
    }

    // Called only after the incoming revisions have been logged. Either
    // main-file flag state is recoverable because the WAL owns these IDs.
    pub(super) fn retire_wal_replacements(&mut self, ids: &HashSet<&str>) -> SearchResult<()> {
        let updates = self.main_flag_updates(ids)?;
        if !updates.is_empty() {
            invalidate_durability_sidecar(&self.path)?;
            for span in flag_spans(&updates) {
                if let Err(error) = self.data.write_flag_span(span, RECORD_FLAG_TOMBSTONE) {
                    tracing::warn!(path = %self.path.display(), rows = span.len(), %error,
                        "could not flush superseded main rows; resident WAL takes precedence");
                }
            }
        }
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn set_record_flags(&mut self, row: usize, flags: u16) -> SearchResult<()> {
        let update = self.flag_update(row, flags)?;
        self.data.write_flag_span(&[update], 0)
    }
}

impl VectorIndexData {
    // Offsets were checked against this mapping and sorted before the first
    // mutation. A zero mask restores the exact previous flags, including
    // any non-tombstone bits.
    pub(super) fn write_flag_span(
        &mut self,
        span: &[FlagUpdate],
        set_bits: u16,
    ) -> SearchResult<()> {
        let Some((first, last)) = span.first().zip(span.last()) else {
            return Ok(());
        };
        let mapping = match self {
            Self::Mutable(mapping) => mapping,
            Self::ReadOnly(_) => return Err(SearchError::InvalidConfig {
                field: "fsvi.writer_lock".to_owned(),
                value: "read-only mapping".to_owned(),
                reason: "mutating a published FSVI requires VectorIndex::open_writer and its retained exclusive writer lock".to_owned(),
            }),
            Self::Immutable { .. } => return Err(SearchError::InvalidConfig {
                field: "fsvi_v2.mutation".to_owned(),
                value: "immutable-owned-image".to_owned(),
                reason: "FSVI v2 artifacts are immutable; create a new generation instead".to_owned(),
            }),
        };
        for &FlagUpdate { offset, original } in span {
            mapping[offset..offset + 2].copy_from_slice(&(original | set_bits).to_le_bytes());
        }
        #[cfg(test)]
        super::wal::append_io_checkpoint(super::wal::WalAppendIoStage::FlagFlush)?;
        mapping.flush_range(first.offset, last.offset + 2 - first.offset)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::RECORD_SIZE_BYTES;
    use crate::wal::{WalAppendIoStage, fail_append_after};

    #[test]
    fn sparse_delete_does_not_resurrect_a_replaced_row_in_an_unsorted_legacy_index() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("unsorted.fsvi");
        let mut builder = VectorIndex::create(&path, "test", 2).unwrap();
        for id in ["alpha", "beta", "gamma"] {
            builder.write_record(id, &[1.0, 0.0]).unwrap();
        }
        builder.finish().unwrap();
        let reader = VectorIndex::open_read_only(&path).unwrap();
        let deleted = reader.doc_id_at(0).unwrap().to_owned();
        let directory = reader.records_offset;
        drop(reader);

        // All vectors have the same bytes, so swapping directory entries
        // leaves every document's vector unchanged. The smallest hash now
        // lives at the end, outside the binary search's usual range.
        let mut bytes = std::fs::read(&path).unwrap();
        for byte in 0..RECORD_SIZE_BYTES {
            bytes.swap(directory + byte, directory + 2 * RECORD_SIZE_BYTES + byte);
        }
        std::fs::write(&path, bytes).unwrap();

        let mut writer = VectorIndex::open_writer(&path).unwrap();
        writer.append(&deleted, &[0.0, 1.0]).unwrap();
        assert!(writer.soft_delete(&deleted).unwrap());
        drop(writer);

        let reader = VectorIndex::open_read_only(&path).unwrap();
        let live = reader.live_doc_ids().unwrap();
        assert_eq!(live.len(), 2);
        assert!(!live.contains(&deleted));
        let hits = reader.search_top_k(&[1.0, 0.0], 3, None).unwrap();
        assert_eq!(hits.len(), 2);
        assert!(hits.iter().all(|hit| hit.doc_id != deleted));
    }

    #[test]
    fn bulk_flags_flush_by_directory_band_and_rollback_across_bands() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("bulk.fsvi");
        let ids: Vec<_> = (0..8_300).map(|i| format!("record-{i}")).collect();
        let mut builder = VectorIndex::create(&path, "test", 2).unwrap();
        for id in &ids {
            builder.write_record(id, &[1.0, 0.0]).unwrap();
        }
        builder.finish().unwrap();
        let mut writer = VectorIndex::open_writer(&path).unwrap();
        writer.append("wal-delete", &[0.0, 1.0]).unwrap();
        writer.append("wal-keep", &[0.0, 1.0]).unwrap();
        let mut wanted: Vec<_> = ids.iter().step_by(2).map(String::as_str).collect();
        wanted.push("wal-delete");
        let ids_to_delete = wanted.iter().copied().collect();
        let updates = writer.main_flag_updates(&ids_to_delete).unwrap();
        assert_eq!(updates.len(), 4_150);
        assert_eq!(flag_spans(&updates).count(), 3);

        // Fail the second of three main flushes, then fail WAL publication
        // after every main flush. Both paths must restore the original state.
        let before = writer.data.to_vec();
        for (stage, skip) in [
            (WalAppendIoStage::FlagFlush, 1),
            (WalAppendIoStage::Header, 0),
        ] {
            let fault = fail_append_after(stage, skip, None);
            assert!(writer.soft_delete_batch(&wanted).is_err());
            drop(fault);
            assert_eq!(&writer.data[..], before.as_slice());
            assert_eq!(writer.wal_record_count(), 2);
        }
        assert_eq!(writer.soft_delete_batch(&wanted).unwrap(), 4_151);
        assert_eq!(writer.soft_delete_batch(&wanted).unwrap(), 0);

        // Replacing the surviving main rows exercises the same grouped
        // flushes after a durable WAL batch with distinct vector values.
        let replacements: Vec<_> = ids
            .iter()
            .skip(1)
            .step_by(2)
            .map(|id| (id.clone(), vec![0.0, 1.0]))
            .collect();
        writer.append_batch(&replacements).unwrap();
        drop(writer);
        let reader = VectorIndex::open_read_only(&path).unwrap();
        assert_eq!(reader.tombstone_count(), ids.len());
        assert_eq!(reader.wal_record_count(), replacements.len() + 1);
        let live = reader.live_doc_ids().unwrap();
        assert!(live.contains("wal-keep"));
        assert!(!live.contains("wal-delete"));
        for (row, id) in ids.iter().enumerate() {
            assert_eq!(live.contains(id), row % 2 == 1);
        }
    }
}
