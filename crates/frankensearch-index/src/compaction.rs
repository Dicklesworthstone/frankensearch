//! Merge legacy main-file rows and pending WAL rows for compaction.

use crate::{MergeSource, SearchResult, VectorIndex, is_tombstoned_flags};

/// Sorting ties by physical ordinal preserves last-write order even with an
/// unstable sort. The ID bytes distinguish collisions in the on-disk hash.
type KeyedRow<'a> = ((u64, &'a str), usize);

impl VectorIndex {
    pub(super) fn compaction_sources(&self) -> SearchResult<Vec<MergeSource>> {
        let mut wal_rows: Vec<_> = self
            .wal_entries
            .iter()
            .enumerate()
            .map(|(i, row)| ((row.doc_id_hash, row.doc_id.as_str()), i))
            .collect();
        wal_rows.sort_unstable();

        // Current writers already sort the main directory. Counting live
        // rows here gives the output one allocation. Only hash ties need ID
        // bytes to establish the ordering during this pass.
        let mut previous = None;
        let mut ordered = true;
        let mut live = 0;
        for i in 0..self.record_count() {
            let entry = self.record_at(i)?;
            if is_tombstoned_flags(entry.flags) {
                continue;
            }
            if ordered && let Some((hash, ordinal)) = previous {
                ordered = entry.doc_id_hash > hash
                    || (entry.doc_id_hash == hash
                        && self.doc_id_at(ordinal)? <= self.doc_id_at(i)?);
            }
            previous = Some((entry.doc_id_hash, i));
            live += 1;
        }

        let capacity = live + wal_rows.len();
        if ordered {
            return self.merge_compaction_rows(self.live_compaction_rows(), &wal_rows, capacity);
        }

        // Older images can be out of order. Sort borrowed keys for those
        // files only, then apply exactly the same main/WAL precedence.
        let mut legacy = self
            .live_compaction_rows()
            .collect::<SearchResult<Vec<_>>>()?;
        legacy.sort_unstable();
        self.merge_compaction_rows(legacy.into_iter().map(Ok), &wal_rows, capacity)
    }

    fn live_compaction_rows(&self) -> impl Iterator<Item = SearchResult<KeyedRow<'_>>> {
        (0..self.record_count()).filter_map(|i| match self.record_at(i) {
            Ok(entry) if is_tombstoned_flags(entry.flags) => None,
            Ok(entry) => Some(self.doc_id_at(i).map(|id| ((entry.doc_id_hash, id), i))),
            Err(error) => Some(Err(error)),
        })
    }

    fn merge_compaction_rows<'a>(
        &'a self,
        main: impl Iterator<Item = SearchResult<KeyedRow<'a>>>,
        wal: &[KeyedRow<'a>],
        capacity: usize,
    ) -> SearchResult<Vec<MergeSource>> {
        let mut result = Vec::with_capacity(capacity);
        let mut previous = None;
        let mut emit = |key: (u64, &'a str), source: MergeSource| -> SearchResult<()> {
            if previous == Some(key)
                && let Some(last) = result.last_mut()
            {
                if let (MergeSource::Main(old), MergeSource::Main(new)) = (*last, source)
                    && !self.vector_has_signal(new)?
                    && self.vector_has_signal(old)?
                {
                    return Ok(());
                }
                *last = source;
            } else {
                result.push(source);
                previous = Some(key);
            }
            Ok(())
        };

        let mut pending = wal.iter().copied().peekable();
        for row in main {
            let (key, i) = row?;
            // Equal WAL keys are deliberately emitted after all equal main
            // keys, so the newer WAL value wins even if its signal is zero.
            while let Some((wal_key, wal_index)) = pending.next_if(|(wal_key, _)| *wal_key < key) {
                emit(wal_key, MergeSource::Wal(wal_index))?;
            }
            emit(key, MergeSource::Main(i))?;
        }
        for (key, i) in pending {
            emit(key, MergeSource::Wal(i))?;
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use crate::{Quantization, RECORD_SIZE_BYTES, VectorIndex};
    use std::fs;

    #[test]
    fn compaction_restores_order_in_a_legacy_directory_without_reassigning_vectors() {
        for precision in [Quantization::F16, Quantization::F32] {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("index.fsvi");
            let mut writer =
                VectorIndex::create_with_revision(&path, "model", "", 2, precision).unwrap();
            let docs = [
                ("alpha", [1.0, 2.0]),
                ("beta", [-3.0, 4.0]),
                ("gamma", [5.0, -6.0]),
            ];
            for (id, vector) in &docs {
                writer.write_record(id, vector).unwrap();
            }
            writer.finish().unwrap();
            let reader = VectorIndex::open_read_only(&path).unwrap();
            let directory = reader.records_offset;
            let vectors = reader.vectors_offset;
            drop(reader);

            // Swap two complete physical rows, leaving string offsets intact.
            let mut bytes = fs::read(&path).unwrap();
            for i in 0..RECORD_SIZE_BYTES {
                bytes.swap(directory + i, directory + 2 * RECORD_SIZE_BYTES + i);
            }
            let stride = 2 * precision.bytes_per_element();
            for i in 0..stride {
                bytes.swap(vectors + i, vectors + 2 * stride + i);
            }
            fs::write(&path, bytes).unwrap();

            let mut owner = VectorIndex::open_writer(&path).unwrap();
            owner.append("from-wal", &[7.0, 8.0]).unwrap();
            assert_eq!(owner.compact().unwrap().total_records_after, 4);
            drop(owner);
            let reopened = VectorIndex::open_read_only(&path).unwrap();
            for (id, vector) in docs.into_iter().chain([("from-wal", [7.0, 8.0])]) {
                let row = reopened.find_index_by_doc_id(id).unwrap().unwrap();
                assert_eq!(reopened.vector_at_f32(row).unwrap(), vector);
            }
        }
    }
}
