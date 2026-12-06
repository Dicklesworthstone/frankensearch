//! The demo's state and calls. The page keeps several collections (frankensearch's source, the Rust
//! standard library, the reader's own files), each with its own keyword index and, once the one
//! meaning model they share has embedded it, one vector per document beside it.
//!
//! Every call names its collection (`"collection"`; the empty name when absent), so switching
//! between them costs nothing: each stays indexed and embedded until the page replaces it.

use std::collections::{BTreeMap, HashMap};
use std::future::Future;
use std::sync::{Arc, Mutex, PoisonError};
use std::task::{Context, Poll, Waker};
use std::time::Instant;

use asupersync::Cx;
use frankensearch_core::{IndexableDocument, LexicalRead, LexicalWrite, QueryClass, VectorHit};
use frankensearch_embed::{Model2VecEmbedder, RegisteredModel2Vec};
use frankensearch_fusion::{RrfConfig, rrf_fuse};
use frankensearch_index::InMemoryVectorIndex;
use frankensearch_quill::{QuillConfig, QuillIndex};
use frankensearch_quill::snippet::SnippetConfig;
use serde::Deserialize;
use serde_json::{Value, json};

/// One collection: its keyword index, its texts, and its vectors once the model has embedded them.
pub(crate) struct Collection {
    lexical: QuillIndex,
    pub(crate) ids: Vec<String>,
    texts: HashMap<String, String>,
    /// The f16 vector index searches run against.
    pub(crate) vectors: Option<InMemoryVectorIndex>,
    /// The same vectors as the model wrote them (f32), which the index quantizes: the precision
    /// figure ranks against them (figures.rs).
    pub(crate) fast: Option<Vec<Vec<f32>>>,
}

/// The collections by name and the meaning model they share.
pub(crate) struct Engine {
    pub(crate) collections: BTreeMap<String, Collection>,
    pub(crate) model: Option<Model2VecEmbedder>,
}

static ENGINE: Mutex<Engine> = Mutex::new(Engine { collections: BTreeMap::new(), model: None });

/// A capability context whose clock is a timer driver, installed as the current context so that
/// every time read inside the engine reaches it.
fn context() -> Cx {
    use asupersync::time::{TimerDriverHandle, VirtualClock};
    use asupersync::types::{Budget, RegionId, TaskId};
    let timer = TimerDriverHandle::with_virtual_clock(Arc::new(VirtualClock::new()));
    Cx::new_with_drivers(
        RegionId::new_for_test(0, 1),
        TaskId::new_for_test(0, 0),
        Budget::INFINITE,
        None,
        None,
        None,
        Some(timer),
        None,
    )
}

/// Polls a future that never waits on I/O to completion.
fn finish<F: Future>(future: F) -> Result<F::Output, String> {
    let mut future = std::pin::pin!(future);
    let mut cx = Context::from_waker(Waker::noop());
    for _ in 0..1_000_000 {
        if let Poll::Ready(value) = future.as_mut().poll(&mut cx) {
            return Ok(value);
        }
    }
    Err("the engine did not finish".to_owned())
}

pub(crate) fn ms(started: Instant) -> f64 {
    started.elapsed().as_secs_f64() * 1_000.0
}

pub(crate) fn engine() -> std::sync::MutexGuard<'static, Engine> {
    ENGINE.lock().unwrap_or_else(PoisonError::into_inner)
}

pub(crate) fn missing(name: &str) -> String {
    if name.is_empty() { "nothing is indexed yet".to_owned() } else { format!("nothing is indexed in {name}") }
}

#[derive(Deserialize)]
struct Doc {
    id: String,
    text: String,
    #[serde(default)]
    title: Option<String>,
}
#[derive(Deserialize)]
struct Docs {
    #[serde(default)]
    collection: String,
    docs: Vec<Doc>,
}

/// Replaces one collection's documents. A loaded model stays; the collection waits for `embed_all`.
pub fn index(input: &str) -> Result<Value, String> {
    let Docs { collection, docs } = serde_json::from_str(input).map_err(|e| e.to_string())?;
    let cx = context();
    let _current = Cx::set_current(Some(cx.clone()));
    let started = Instant::now();
    let lexical = QuillIndex::in_memory(QuillConfig::default()).map_err(|e| e.to_string())?;
    let batch: Vec<IndexableDocument> = docs
        .iter()
        .map(|d| {
            let doc = IndexableDocument::new(d.id.clone(), d.text.clone());
            match &d.title {
                Some(title) => doc.with_title(title.clone()),
                None => doc,
            }
        })
        .collect();
    finish(LexicalWrite::index_documents(&lexical, &cx, &batch))?.map_err(|e| e.to_string())?;
    finish(LexicalWrite::commit(&lexical, &cx))?.map_err(|e| e.to_string())?;
    let took = ms(started);
    engine().collections.insert(
        collection,
        Collection {
            lexical,
            ids: docs.iter().map(|d| d.id.clone()).collect(),
            texts: docs.into_iter().map(|d| (d.id, d.text)).collect(),
            vectors: None,
            fast: None,
        },
    );
    Ok(json!({ "docs": batch.len(), "ms": took }))
}

fn class_name(class: QueryClass) -> String {
    format!("{class:?}")
}

pub fn classify(query: &str) -> Result<Value, String> {
    let class = QueryClass::classify(query);
    Ok(json!({
        "class": class_name(class),
        "lexical": class.lexical_budget_multiplier(),
        "semantic": class.semantic_budget_multiplier(),
    }))
}

/// Admits the registered model. Vectors from any earlier model go: each collection is embedded again.
pub fn load_model(dir: &str) -> Result<Value, String> {
    let started = Instant::now();
    let registration = RegisteredModel2Vec::potion_base_8m().map_err(|e| e.to_string())?;
    let model = Model2VecEmbedder::load_registered(dir, &registration).map_err(|e| e.to_string())?;
    let took = ms(started);
    let reply = json!({
        "id": registration.id(),
        "dimension": frankensearch_core::Embedder::dimension(&model),
        "ms": took,
    });
    let mut engine = engine();
    engine.model = Some(model);
    for collection in engine.collections.values_mut() {
        collection.vectors = None;
        collection.fast = None;
    }
    Ok(reply)
}

#[derive(Deserialize, Default)]
struct Named {
    #[serde(default)]
    collection: String,
}

/// `{"collection"}`, or nothing for the unnamed one: embeds every document of that collection.
pub fn embed_all(input: &str) -> Result<Value, String> {
    let Named { collection: name } =
        if input.trim().is_empty() { Named::default() } else { serde_json::from_str(input).map_err(|e| e.to_string())? };
    let mut engine = engine();
    let Engine { collections, model } = &mut *engine;
    let model = model.as_ref().ok_or("no model is loaded")?;
    let collection = collections.get_mut(&name).ok_or_else(|| missing(&name))?;
    let started = Instant::now();
    let texts: Vec<&str> = collection.ids.iter().map(|id| collection.texts[id].as_str()).collect();
    let vectors = model.embed_batch_sync(&texts).map_err(|e| e.to_string())?;
    let dim = frankensearch_core::Embedder::dimension(model);
    let index = InMemoryVectorIndex::from_vectors(collection.ids.clone(), vectors.clone(), dim).map_err(|e| e.to_string())?;
    collection.vectors = Some(index);
    collection.fast = Some(vectors);
    Ok(json!({ "docs": collection.ids.len(), "ms": ms(started) }))
}

#[derive(Deserialize)]
struct Query {
    #[serde(default)]
    collection: String,
    q: String,
    #[serde(default = "ten")]
    limit: usize,
    #[serde(default = "sixty")]
    k: f64,
}
const fn ten() -> usize {
    10
}
const fn sixty() -> f64 {
    60.0
}

pub fn search(input: &str) -> Result<Value, String> {
    let query: Query = serde_json::from_str(input).map_err(|e| e.to_string())?;
    let cx = context();
    let _current = Cx::set_current(Some(cx.clone()));
    let engine = engine();
    let collection = engine.collections.get(&query.collection).ok_or_else(|| missing(&query.collection))?;
    let class = QueryClass::classify(&query.q);
    // The keyword side gets the query prepared as LexicalRead asks of every consumer: Quill's parser
    // reads `HashMap::entry` as `field:value` and drops it, so colons that name no field are escaped.
    let lexical_query = LexicalRead::query_text(&collection.lexical, &query.q);
    // Candidate budgets as the two-tier searcher sets them: the limit times the default
    // multiplier of 3, scaled by the query's class.
    let base = query.limit.saturating_mul(3) as f32;
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let budget = |m: f32| if m > 0.0 { (base * m).ceil().max(1.0) as usize } else { 0 };
    let (lexical_budget, semantic_budget) =
        (budget(class.lexical_budget_multiplier()), budget(class.semantic_budget_multiplier()));

    let started = Instant::now();
    let lexical = if lexical_budget > 0 {
        finish(LexicalRead::search(&collection.lexical, &cx, &lexical_query, lexical_budget))?.map_err(|e| e.to_string())?
    } else {
        Vec::new()
    };
    let lexical_ms = ms(started);

    let (semantic, embed_ms, vector_ms) = match (&engine.model, &collection.vectors) {
        (Some(model), Some(vectors)) if semantic_budget > 0 => {
            let started = Instant::now();
            let embedding = model.embed_sync(&query.q).map_err(|e| e.to_string())?;
            let embed_ms = ms(started);
            let started = Instant::now();
            let hits = vectors.search_top_k(&embedding, semantic_budget, None).map_err(|e| e.to_string())?;
            (hits, embed_ms, ms(started))
        }
        _ => (Vec::<VectorHit>::new(), 0.0, 0.0),
    };

    let started = Instant::now();
    let config = RrfConfig { k: query.k, ..RrfConfig::default() };
    let fused = rrf_fuse(&lexical, &semantic, query.limit, 0, &config);
    let fuse_ms = ms(started);

    // Snippets for every document shown in any column, from the same snapshot and query terms.
    let mut shown: Vec<&str> = Vec::new();
    for id in lexical
        .iter()
        .take(query.limit)
        .map(|h| h.doc_id.as_str())
        .chain(semantic.iter().take(query.limit).map(|h| h.doc_id.as_str()))
        .chain(fused.iter().map(|h| h.doc_id.as_str()))
    {
        if !shown.contains(&id) {
            shown.push(id);
        }
    }
    let markers = SnippetConfig {
        max_chars: 180,
        highlight_prefix: "\u{1}".to_owned(),
        highlight_postfix: "\u{2}".to_owned(),
    };
    let snippets = collection
        .lexical
        .snippets_for_documents(&cx, &lexical_query, &shown, &markers, 64 * 1024)
        .unwrap_or_default();
    let snippet_map: serde_json::Map<String, Value> = shown
        .iter()
        .zip(snippets)
        .filter_map(|(id, s)| s.map(|s| ((*id).to_owned(), Value::String(s))))
        .collect();

    Ok(json!({
        "class": class_name(class),
        "budgets": { "lexical": lexical_budget, "semantic": semantic_budget },
        "lexical": lexical.iter().take(query.limit).map(|h| json!({ "id": h.doc_id.as_str(), "score": h.score })).collect::<Vec<_>>(),
        "lexicalTotal": lexical.len(),
        "semantic": semantic.iter().take(query.limit).map(|h| json!({ "id": h.doc_id.as_str(), "score": h.score })).collect::<Vec<_>>(),
        "semanticTotal": semantic.len(),
        "fused": fused.iter().map(|h| json!({
            "id": h.doc_id.as_str(),
            "score": h.rrf_score,
            "lexicalRank": h.lexical_rank,
            "semanticRank": h.semantic_rank,
            "lexicalScore": h.lexical_score,
            "semanticScore": h.semantic_score,
        })).collect::<Vec<_>>(),
        "snippets": snippet_map,
        "ms": { "lexical": lexical_ms, "embed": embed_ms, "vector": vector_ms, "fuse": fuse_ms },
    }))
}

#[derive(Deserialize)]
struct Explain {
    #[serde(default)]
    collection: String,
    q: String,
    id: String,
}

/// `{"collection", "q", "id"}`: one document's BM25 score, split by term and field.
pub fn explain(input: &str) -> Result<Value, String> {
    let request: Explain = serde_json::from_str(input).map_err(|e| e.to_string())?;
    let cx = context();
    let _current = Cx::set_current(Some(cx.clone()));
    let engine = engine();
    let collection = engine.collections.get(&request.collection).ok_or_else(|| missing(&request.collection))?;
    // The same prepared text the search scored, so the parts add up to the score the search reported.
    let lexical_query = LexicalRead::query_text(&collection.lexical, &request.q);
    let explanation =
        collection.lexical.explain_document(&cx, &lexical_query, &request.id).map_err(|e| e.to_string())?;
    Ok(match explanation {
        Some(e) => json!({
            "score": e.score,
            "terms": e.terms.iter().map(|t| json!({
                "term": t.text,
                "field": t.field,
                "score": t.score,
                "docFreq": t.doc_freq,
                "idf": t.idf,
            })).collect::<Vec<_>>(),
        }),
        None => json!({ "score": 0, "terms": [] }),
    })
}
