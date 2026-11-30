#[cfg(test)]
mod tests {
    use crate::test_fixtures::TempFixturePath;
    use crate::{Quantization, VectorIndex};
    use std::fs;

    fn temp_index_path(name: &str) -> TempFixturePath {
        TempFixturePath::new(&format!("repro-{name}"), "index.fsvi")
    }

    fn mixed_index(path: &std::path::Path, keep_wal: bool) -> VectorIndex {
        let mut builder = VectorIndex::create(path, "hash", 2).unwrap();
        for id in ["main", "main-2", "stable"] {
            builder.write_record(id, &[1.0, 0.0]).unwrap();
        }
        builder.finish().unwrap();
        let mut index = VectorIndex::open_writer(path).unwrap();
        index.append("wal", &[0.0, 1.0]).unwrap();
        if keep_wal {
            index.append("wal-keep", &[1.0, 0.0]).unwrap();
        }
        index
    }

    #[test]
    fn soft_delete_restores_attempted_flags_and_keeps_wal_before_publication() {
        use crate::wal::WalAppendIoStage::{FlagFlush, Header};

        for stage in [FlagFlush, Header] {
            let path = temp_index_path("delete-before-publish");
            let mut index = mixed_index(&path, true);
            let before_main = index.data.to_vec();
            let wal = crate::wal::wal_path_for(&path);
            let before_wal = fs::read(&wal).unwrap();
            let before_ids = index.live_doc_ids().unwrap();
            let fault = crate::wal::fail_append_at(stage, None);
            assert!(index.soft_delete_batch(&["main", "main-2", "wal"]).is_err());
            drop(fault);
            assert_eq!(&index.data[..], before_main.as_slice());
            assert_eq!(fs::read(&wal).unwrap(), before_wal);
            assert_eq!(index.live_doc_ids().unwrap(), before_ids);
            assert_eq!(
                index.soft_delete_batch(&["main", "main-2", "wal"]).unwrap(),
                3
            );
            let after_ids = index.live_doc_ids().unwrap();
            drop(index);
            let reopened = VectorIndex::open_read_only(&path).unwrap();
            assert_eq!(reopened.live_doc_ids().unwrap(), after_ids);
        }
    }

    #[cfg(unix)]
    #[test]
    fn soft_delete_keeps_published_rows_and_fences_writer_if_directory_sync_fails() {
        for keep_wal in [false, true] {
            let path = temp_index_path("delete-after-publish");
            let mut index = mixed_index(&path, keep_wal);
            let mut expected = index.live_doc_ids().unwrap();
            expected.remove("main");
            expected.remove("wal");
            let fault =
                crate::wal::fail_append_at(crate::wal::WalAppendIoStage::ReplacementSync, None);
            assert!(index.soft_delete_batch(&["main", "wal"]).is_err());
            drop(fault);
            assert_eq!(index.live_doc_ids().unwrap(), expected);
            assert_eq!(crate::wal::wal_path_for(&path).exists(), keep_wal);
            assert!(matches!(
                index.append("later", &[1.0, 0.0]),
                Err(crate::SearchError::InvalidConfig { field, .. }) if field == "fsvi.delete_recovery"
            ));
            drop(index);
            let mut reopened = VectorIndex::open_writer(&path).unwrap();
            assert_eq!(reopened.live_doc_ids().unwrap(), expected);
            assert_eq!(reopened.soft_delete_batch(&["main", "wal"]).unwrap(), 0);
            reopened.append("later", &[1.0, 0.0]).unwrap();
            expected.insert("later".to_owned());
            drop(reopened);
            let reader = VectorIndex::open_read_only(&path).unwrap();
            assert_eq!(reader.live_doc_ids().unwrap(), expected);
        }
    }

    #[cfg(unix)]
    #[test]
    fn append_keeps_acknowledged_replacement_but_fences_unsynced_wal_binding() {
        let path = temp_index_path("append-after-rewrite");
        let mut index = mixed_index(&path, true);
        let fault =
            crate::wal::fail_append_at(crate::wal::WalAppendIoStage::ReplacementSync, None);
        index.append("wal", &[-1.0, 0.0]).unwrap();
        drop(fault);
        let check = |reader: &VectorIndex| {
            let hits = reader.search_top_k(&[-1.0, 0.0], 10, None).unwrap();
            assert_eq!(hits[0].doc_id, "wal");
            assert_eq!(hits[0].score.to_bits(), 1.0_f32.to_bits());
            assert!(reader.live_doc_ids().unwrap().contains("wal-keep"));
        };
        check(&index);
        assert!(matches!(
            index.append("later", &[1.0, 0.0]),
            Err(crate::SearchError::InvalidConfig { field, .. }) if field == "wal.rewrite_recovery"
        ));
        drop(index);
        let mut recovered = VectorIndex::open_writer(&path).unwrap();
        check(&recovered);
        recovered.append("later", &[1.0, 0.0]).unwrap();
        drop(recovered);
        let reader = VectorIndex::open_read_only(&path).unwrap();
        check(&reader);
        assert!(reader.live_doc_ids().unwrap().contains("later"));
    }

    #[test]
    fn soft_delete_fences_writer_when_flag_rollback_cannot_be_flushed() {
        use crate::wal::WalAppendIoStage::FlagFlush;

        let path = temp_index_path("delete-rollback-sync");
        let mut index = mixed_index(&path, true);
        let fault = crate::wal::fail_append_at(FlagFlush, Some(FlagFlush));
        assert!(matches!(
            index.soft_delete("main"),
            Err(crate::SearchError::SubsystemError {
                subsystem: "fsvi-delete",
                ..
            })
        ));
        drop(fault);
        assert!(matches!(
            index.compact(), Err(crate::SearchError::InvalidConfig { field, .. }) if field == "fsvi.delete_recovery"
        ));
        drop(index);
        let mut reopened = VectorIndex::open_writer(&path).unwrap();
        assert!(reopened.soft_delete("main").unwrap());
        assert!(reopened.live_doc_ids().unwrap().contains("wal"));
    }

    #[test]
    fn soft_delete_rolls_back_main_index_on_wal_failure() {
        // This test simulates a WAL failure by making the WAL file read-only *after* the index is opened but *before* soft_delete is called.
        // Note: This simulation might be OS-dependent. A more robust way would be to inject a fault into the WAL writer, but that requires internal mocking.
        // For now, we'll try a filesystem-level trigger.

        let path = temp_index_path("soft-delete-rollback");
        let mut writer =
            VectorIndex::create_with_revision(&path, "hash", "test", 4, Quantization::F16)
                .expect("writer");
        writer
            .write_record("doc-a", &[1.0, 0.0, 0.0, 0.0])
            .expect("write doc-a");
        writer.finish().expect("finish");

        let mut index = VectorIndex::open(&path).expect("open");

        // Sanity check: doc-a is live
        let idx = index
            .find_index_by_doc_id("doc-a")
            .expect("find")
            .expect("some");
        assert!(!index.is_deleted(idx));

        // Locate the WAL file
        let wal_path = crate::wal::wal_path_for(&path);

        // Create a WAL entry for the same doc so soft_delete must rewrite the WAL sidecar.
        index
            .append("doc-a", &[0.0, 1.0, 0.0, 0.0])
            .expect("append doc-a wal entry");
        assert!(wal_path.exists());

        // Replace the WAL file with a directory to force a deterministic write failure.
        // This avoids platform/user differences around read-only permission semantics.
        fs::remove_file(&wal_path).expect("remove wal file");
        fs::create_dir(&wal_path).expect("create wal path directory");

        // Attempt soft_delete. It should fail due to WAL write error.
        let result = index.soft_delete("doc-a");

        assert!(
            result.is_err(),
            "soft_delete should fail when WAL is unwritable"
        );

        // CRITICAL CHECK: doc-a should still be searchable after failed soft_delete.
        // Note: append() tombstones the main-index entry (best-effort WAL freshness),
        // so we verify via search (which includes WAL) rather than main-index flags.
        let hits = index
            .search_top_k(&[1.0, 0.0, 0.0, 0.0], 10, None)
            .expect("search after failed soft_delete");
        assert!(
            hits.iter().any(|h| h.doc_id == "doc-a"),
            "doc-a should still be searchable (via WAL) after failed soft_delete"
        );
    }
}
