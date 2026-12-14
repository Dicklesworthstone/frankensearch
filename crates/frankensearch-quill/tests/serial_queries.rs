//! A single-test binary keeps the Rayon registry probe isolated from unrelated
//! parallel tests. Exercise both the ingest and read paths without a model.
#![forbid(unsafe_code)]

use std::sync::atomic::{AtomicBool, Ordering};

use asupersync::test_utils::run_test_with_cx;
use frankensearch_core::{IndexableDocument, LexicalRead, LexicalWrite};
use frankensearch_quill::{QuillConfig, QuillIndex, QuillSearchIndex};

#[test]
fn deterministic_durable_writes_and_serial_reads_leave_global_rayon_unused() {
    run_test_with_cx(|cx| async move {
        let directory = tempfile::tempdir().unwrap();
        let writer = QuillIndex::create(
            &cx,
            directory.path(),
            QuillConfig {
                deterministic_ingest: true,
                tier_fanout: 16,
                ..QuillConfig::default()
            },
        )
        .await
        .unwrap();
        // Eight segments cross the normal fan-out threshold even on tiny
        // corpora. Use the same per-document upsert as native hybrid builds.
        for id in 0..8 {
            let document = IndexableDocument::new(format!("doc-{id}"), "shared content");
            LexicalWrite::index_document(&writer, &cx, &document)
                .await
                .unwrap();
            writer.commit(&cx).await.unwrap();
        }
        assert_eq!(writer.snapshot().unwrap().segments().len(), 8);
        let reader = QuillSearchIndex::open(&cx, directory.path(), QuillConfig::default())
            .await
            .unwrap()
            .with_serial_queries();
        let ranked = reader.search_paginated(&cx, "shared", 3, 1, true).unwrap();
        assert_eq!(ranked.total_count, Some(8));
        assert_eq!(ranked.hits.len(), 3);
        assert_eq!(reader.collect_docids(&cx, "shared").unwrap().len(), 8);
        let pin = reader.pin_search(&cx).unwrap();
        let batch = pin.search_candidates(&cx, "shared", 8).await.unwrap();
        assert_eq!(batch.results().len(), 8);
        assert_eq!(pin.collect_docids(&cx, "shared").unwrap().len(), 8);
    });

    // An already initialized registry refuses the builder before calling
    // the spawn handler. Refuse the first spawn so no worker is created.
    static REACHED: AtomicBool = AtomicBool::new(false);
    let probe = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .spawn_handler(|_| {
            REACHED.store(true, Ordering::SeqCst);
            Err(std::io::Error::other("probe only"))
        })
        .build_global();
    assert!(probe.is_err() && REACHED.load(Ordering::SeqCst));
}
