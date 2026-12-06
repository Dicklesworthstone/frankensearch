//! frankensearch.com's live demos: the workspace's own engine, compiled to `wasm32-wasip1`.
//!
//! Nothing here re-implements search. Each export converts the page's JSON, calls a workspace
//! crate, and hands its answer back:
//! - `frankensearch-quill`: the in-memory BM25 index, its snippets and its score explanations;
//! - `frankensearch-core`: the query classifier and its candidate budgets, and the identity check a
//!   query embedding must pass before it may search an index;
//! - `frankensearch-embed`: the registered `potion-base-8M` Model2Vec embedder, admitted by the
//!   same pinned manifest and golden-vector certificate as a native build, and the registered
//!   models' declared identities;
//! - `frankensearch-index`: the in-memory f16 vector index, its exact top-k search and its int8 and
//!   4-bit two-pass searches;
//! - `frankensearch-fusion`: reciprocal rank fusion.
//!
//! **Calling convention.** Every export takes and returns scalars. Text travels through two
//! module-owned buffers: `fs_input(len)` sizes the input buffer and returns its address, JS writes
//! UTF-8 there, the call reads it; the reply (always JSON) sits at `fs_output_ptr()` for
//! `fs_output_len()` bytes until the next call. A call returns 0, or -1 when it failed, in which
//! case the reply is `{"error": "..."}`.
//!
//! **Runtime.** The demo's work never waits on I/O, so each async call is polled to completion on
//! the calling thread under a capability context whose clock is a timer driver (asupersync's
//! fallback clock on wasm32 would call into JavaScript, which a WASI module cannot).

#![deny(unsafe_code)]

mod engine;
mod figures;

use std::sync::{Mutex, MutexGuard, PoisonError};

static INPUT: Mutex<Vec<u8>> = Mutex::new(Vec::new());
static OUTPUT: Mutex<Vec<u8>> = Mutex::new(Vec::new());

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Runs one call over the input text and stores its JSON reply.
fn call(f: impl FnOnce(&str) -> Result<serde_json::Value, String>) -> i32 {
    let input = std::mem::take(&mut *lock(&INPUT));
    let (status, reply) = match std::str::from_utf8(&input).map_err(|e| e.to_string()).and_then(f) {
        Ok(value) => (0, value),
        Err(message) => (-1, serde_json::json!({ "error": message })),
    };
    *lock(&OUTPUT) = serde_json::to_vec(&reply).unwrap_or_default();
    status
}

/// The named entry points: one-line wrappers, since `#[unsafe(no_mangle)]` counts as unsafe code.
#[allow(unsafe_code)]
mod exports {
    use super::{INPUT, OUTPUT, call, engine, figures, lock};

    #[unsafe(no_mangle)]
    pub extern "C" fn fs_input(len: u32) -> u32 {
        let mut buf = lock(&INPUT);
        buf.clear();
        buf.resize(len as usize, 0);
        buf.as_mut_ptr() as u32
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn fs_output_ptr() -> u32 {
        lock(&OUTPUT).as_ptr() as u32
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn fs_output_len() -> u32 {
        lock(&OUTPUT).len() as u32
    }
    /// `{"docs": [{"id", "text"}]}`: replaces the keyword index with these documents.
    #[unsafe(no_mangle)]
    pub extern "C" fn fs_index(_: u32) -> i32 {
        call(engine::index)
    }
    /// A query: its class and the candidate multipliers that class sets.
    #[unsafe(no_mangle)]
    pub extern "C" fn fs_classify(_: u32) -> i32 {
        call(engine::classify)
    }
    /// A directory in the WASI filesystem holding `tokenizer.json` and `model.safetensors`.
    #[unsafe(no_mangle)]
    pub extern "C" fn fs_load_model(_: u32) -> i32 {
        call(engine::load_model)
    }
    /// Embeds every indexed document with the loaded model and builds the vector index.
    #[unsafe(no_mangle)]
    pub extern "C" fn fs_embed_all(_: u32) -> i32 {
        call(engine::embed_all)
    }
    /// `{"q", "limit", "k"}`: keyword, meaning and fused rankings, with timings.
    #[unsafe(no_mangle)]
    pub extern "C" fn fs_search(_: u32) -> i32 {
        call(engine::search)
    }
    /// `{"q", "id"}`: one document's BM25 score, split by term and field.
    #[unsafe(no_mangle)]
    pub extern "C" fn fs_explain(_: u32) -> i32 {
        call(engine::explain)
    }
    /// `{"lexical", "semantic", "limit", "k"}`: reciprocal rank fusion of two ranked lists.
    #[unsafe(no_mangle)]
    pub extern "C" fn fs_fuse(_: u32) -> i32 {
        call(figures::fuse)
    }
    /// `{"index", "query"}`: two registered models' identities, compared, and the admission verdict.
    #[unsafe(no_mangle)]
    pub extern "C" fn fs_identity(_: u32) -> i32 {
        call(figures::identity)
    }
    /// `{"collection", "q", "limit", "mult"}`: one question's top results from f32, f16, int8 and 4-bit vectors.
    #[unsafe(no_mangle)]
    pub extern "C" fn fs_quantization(_: u32) -> i32 {
        call(figures::quantization)
    }
}
