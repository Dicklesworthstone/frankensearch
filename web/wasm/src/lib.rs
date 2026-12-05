//! Feasibility probe: does the workspace's lexical stack run in wasm32?

use std::future::Future;
use std::task::{Context, Poll, Waker};

use frankensearch_core::{IndexableDocument, LexicalRead, LexicalWrite, QueryClass};
use frankensearch_fusion::RrfConfig;
use frankensearch_quill::{QuillConfig, QuillIndex};

/// Polls a future that never waits on I/O to completion.
fn finish<F: Future>(future: F) -> Option<F::Output> {
    let mut future = std::pin::pin!(future);
    let mut cx = Context::from_waker(Waker::noop());
    for _ in 0..1_000_000 {
        if let Poll::Ready(value) = future.as_mut().poll(&mut cx) {
            return Some(value);
        }
    }
    None
}

#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub extern "C" fn probe_run() -> u32 {
    u32::try_from(probe()).unwrap_or(u32::MAX)
}

pub fn probe() -> usize {
    let cx = asupersync::Cx::for_testing();
    let Ok(index) = QuillIndex::in_memory(QuillConfig::default()) else { return 1000 };
    let docs = [
        IndexableDocument::new("a", "alpha beta gamma"),
        IndexableDocument::new("b", "alpha delta"),
        IndexableDocument::new("c", "epsilon"),
    ];
    if !matches!(finish(LexicalWrite::index_documents(&index, &cx, &docs)), Some(Ok(()))) {
        return 1001;
    }
    if !matches!(finish(LexicalWrite::commit(&index, &cx)), Some(Ok(()))) {
        return 1002;
    }
    let hits = match finish(LexicalRead::search(&index, &cx, "alpha", 10)) {
        Some(Ok(hits)) => hits.len(),
        _ => return 1003,
    };
    let _ = (QueryClass::classify("alpha"), RrfConfig::default());
    hits
}
