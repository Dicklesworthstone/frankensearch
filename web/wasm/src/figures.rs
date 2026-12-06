//! The calls behind the page's smaller figures. Like the demo's own calls, each converts the page's
//! JSON, hands it to a workspace crate and returns that crate's answer:
//! - `fuse`: `frankensearch_fusion::rrf_fuse` over two ranked lists the page already holds, so the
//!   fusion figure can move K and merge again without searching again;
//! - `identity`: two registered models' declared identities, compared field by field, and the
//!   admission check (`BoundQueryEmbedding::verify_producer_conformance`) a query embedding must pass
//!   before it may search an index built by another model;
//! - `quantization`: one question against a collection's f16 vector index (exact), its int8 and
//!   4-bit two-pass searches, and an exact f32 ranking over the same vectors as the model wrote them.

use frankensearch_core::generation::QuantizationFormat;
use frankensearch_core::types::BoundQueryEmbedding;
use frankensearch_core::{Embedder, EmbeddingIdentityBundleV1, ScoreSource, ScoredResult, SearchError, VectorHit};
use frankensearch_embed::HashEmbedder;
use frankensearch_embed::model_manifest::ModelArtifactManifestV1;
use frankensearch_fusion::{RrfConfig, rrf_fuse};
use serde::Deserialize;
use serde_json::{Value, json};
use std::time::Instant;

use crate::engine::{engine, missing, ms};

#[derive(Deserialize)]
struct Ranked {
    id: String,
    score: f32,
}
#[derive(Deserialize)]
struct Fuse {
    lexical: Vec<Ranked>,
    semantic: Vec<Ranked>,
    #[serde(default = "ten")]
    limit: usize,
    k: f64,
}
const fn ten() -> usize {
    10
}

/// `{"lexical": [{id, score}], "semantic": [{id, score}], "limit", "k"}`, each list best first:
/// reciprocal rank fusion at this K, exactly as a search fuses its two lists (`fs_search`).
pub fn fuse(input: &str) -> Result<Value, String> {
    let request: Fuse = serde_json::from_str(input).map_err(|e| e.to_string())?;
    let lexical: Vec<ScoredResult> = request
        .lexical
        .iter()
        .map(|h| ScoredResult {
            doc_id: h.id.as_str().into(),
            score: h.score,
            source: ScoreSource::Lexical,
            index: None,
            fast_score: None,
            quality_score: None,
            lexical_score: Some(h.score),
            rerank_score: None,
            explanation: None,
            metadata: None,
        })
        .collect();
    // A list's order is its ranking; `index` (a vector's slot in its index) plays no part in fusion.
    let semantic: Vec<VectorHit> = request
        .semantic
        .iter()
        .enumerate()
        .map(|(i, h)| VectorHit { index: u32::try_from(i).unwrap_or(u32::MAX), score: h.score, doc_id: h.id.as_str().into() })
        .collect();
    let started = Instant::now();
    let config = RrfConfig { k: request.k, ..RrfConfig::default() };
    let fused = rrf_fuse(&lexical, &semantic, request.limit, 0, &config);
    let took = ms(started);
    Ok(json!({
        "hits": fused.iter().map(|h| json!({
            "id": h.doc_id.as_str(),
            "score": h.rrf_score,
            "lexicalRank": h.lexical_rank,
            "semanticRank": h.semantic_rank,
        })).collect::<Vec<_>>(),
        "ms": took,
    }))
}

/// A registered model's identity, as an index it built records it (vectors kept in memory, f32).
fn registered(name: &str) -> Result<EmbeddingIdentityBundleV1, String> {
    let manifest = match name {
        "potion-multilingual-128m" | "other-adapter" => ModelArtifactManifestV1::potion_128m_native(),
        "potion-base-8m" => ModelArtifactManifestV1::potion_base_8m_native(),
        "potion-base-32m" => ModelArtifactManifestV1::potion_base_32m_native(),
        // The FNV hashing control the tests use: an identity of its own, with no model files behind it.
        "hash-256" => return Embedder::identity(&HashEmbedder::default_256()).cloned().map_err(|e| e.to_string()),
        other => return Err(format!("no registered model is called {other}")),
    };
    let mut manifest = manifest.map_err(|e| e.to_string())?;
    if name == "other-adapter" {
        // The same weights and tokenizer; only the outer input adapter differs: it cuts each document
        // into fixed windows before the model sees it.
        manifest.execution.input_contract.chunking = "fixed-2000-char-windows-v1".to_owned();
    }
    manifest.declared_identity_bundle(QuantizationFormat::F32, "in-memory-f32-v1").map_err(|e| e.to_string())
}

#[derive(Deserialize)]
struct Pair {
    /// The model that built the index.
    index: String,
    /// The model that embeds the query.
    query: String,
}

/// `{"index", "query"}`: both models' space identities, the fields where they differ, and whether a
/// query embedded by the one may search an index built by the other.
pub fn identity(input: &str) -> Result<Value, String> {
    let request: Pair = serde_json::from_str(input).map_err(|e| e.to_string())?;
    let started = Instant::now();
    let index = registered(&request.index)?;
    let query = registered(&request.query)?;
    let to_value = |space| serde_json::to_value(space).map_err(|e: serde_json::Error| e.to_string());
    let (a, b) = (to_value(&index.space)?, to_value(&query.space)?);
    // Every field either side records: a hash control records one that a model never does.
    let mut fields: Vec<&str> = a.as_object().into_iter().flat_map(|o| o.keys()).map(String::as_str).collect();
    for key in b.as_object().into_iter().flat_map(|o| o.keys()) {
        if !fields.contains(&key.as_str()) {
            fields.push(key);
        }
    }
    let differs: Vec<&str> = fields.iter().copied().filter(|k| a.get(*k) != b.get(*k)).collect();
    // Admission never reads what the vector means, only whose it is: any vector of the query
    // model's dimension stands in for a real one.
    let dim = usize::try_from(query.space.dimension).map_err(|e| e.to_string())?;
    let mut unit = vec![0.0_f32; dim];
    unit[0] = 1.0;
    let verdict = match BoundQueryEmbedding::new(unit, query.clone()).and_then(|bound| bound.verify_producer_conformance(&index, "fast")) {
        Ok(admission) => json!({ "admitted": true, "basis": admission.code() }),
        Err(SearchError::InvalidConfig { field, reason, .. }) => {
            json!({ "admitted": false, "code": "invalid_config", "field": field, "reason": reason })
        }
        Err(other) => json!({ "admitted": false, "code": other.diagnostic_code(), "reason": other.to_string() }),
    };
    let took = ms(started);
    Ok(json!({
        "fields": fields,
        "differs": differs,
        "dimension": { "index": index.space.dimension, "query": query.space.dimension },
        "space": { "index": index.space.fingerprint(), "query": query.space.fingerprint() },
        "verdict": verdict,
        "ms": took,
    }))
}

#[derive(Deserialize)]
struct Precision {
    #[serde(default)]
    collection: String,
    q: String,
    #[serde(default = "ten")]
    limit: usize,
    /// How many candidates per result the int8 and 4-bit first passes keep for the f16 rescore.
    #[serde(default = "five")]
    mult: usize,
}
const fn five() -> usize {
    5
}

/// `{"collection", "q", "limit", "mult"}`: the question's top results four ways, each list best first:
/// - `f32`: exact dot products over the vectors as the model wrote them (ties broken by position);
/// - `f16`: the in-memory index's exact search over the f16 vectors it stores;
/// - `int8`, `fourBit`: a first pass over one-byte or half-byte copies keeps `limit * mult`
///   candidates, which the f16 vectors then score exactly.
///
/// `bytes` is the collection's vectors at each precision: what each search reads per question.
pub fn quantization(input: &str) -> Result<Value, String> {
    let request: Precision = serde_json::from_str(input).map_err(|e| e.to_string())?;
    let engine = engine();
    let collection = engine.collections.get(&request.collection).ok_or_else(|| missing(&request.collection))?;
    let model = engine.model.as_ref().ok_or("no model is loaded")?;
    let (Some(index), Some(fast)) = (collection.vectors.as_ref(), collection.fast.as_ref()) else {
        return Err("the collection is not embedded yet".to_owned());
    };
    let started = Instant::now();
    let q = model.embed_sync(&request.q).map_err(|e| e.to_string())?;
    let embed_ms = ms(started);
    let ids = |hits: Vec<VectorHit>| hits.into_iter().map(|h| h.doc_id.to_string()).collect::<Vec<_>>();

    let started = Instant::now();
    let mut scored: Vec<(f32, usize)> =
        fast.iter().enumerate().map(|(i, v)| (v.iter().zip(&q).map(|(a, b)| a * b).sum::<f32>(), i)).collect();
    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    let f32_top: Vec<String> = scored.iter().take(request.limit).map(|(_, i)| collection.ids[*i].clone()).collect();
    let f32_ms = ms(started);
    let started = Instant::now();
    let f16 = ids(index.search_top_k(&q, request.limit, None).map_err(|e| e.to_string())?);
    let f16_ms = ms(started);
    let started = Instant::now();
    let int8 = ids(index.search_top_k_int8_two_pass(&q, request.limit, request.mult).map_err(|e| e.to_string())?);
    let int8_ms = ms(started);
    let started = Instant::now();
    let four = ids(index.search_top_k_4bit_two_pass(&q, request.limit, request.mult).map_err(|e| e.to_string())?);
    let four_ms = ms(started);

    let (n, dim) = (fast.len(), fast.first().map_or(0, Vec::len));
    Ok(json!({
        "f32": f32_top, "f16": f16, "int8": int8, "fourBit": four,
        "dimension": dim,
        "bytes": { "f32": n * dim * 4, "f16": n * dim * 2, "int8": n * dim, "fourBit": n * dim.div_ceil(2) },
        "ms": { "embed": embed_ms, "f32": f32_ms, "f16": f16_ms, "int8": int8_ms, "fourBit": four_ms },
    }))
}
