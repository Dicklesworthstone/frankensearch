//! The demo's state and calls. One index of the page's documents; once a model is loaded, one
//! vector per document beside it.

use std::collections::HashMap;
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

struct Engine {
    lexical: QuillIndex,
    ids: Vec<String>,
    texts: HashMap<String, String>,
    model: Option<Model2VecEmbedder>,
    vectors: Option<InMemoryVectorIndex>,
}

static ENGINE: Mutex<Option<Engine>> = Mutex::new(None);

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

fn ms(started: Instant) -> f64 {
    started.elapsed().as_secs_f64() * 1_000.0
}

fn with_engine<T>(f: impl FnOnce(&mut Engine) -> Result<T, String>) -> Result<T, String> {
    let mut guard = ENGINE.lock().unwrap_or_else(PoisonError::into_inner);
    let engine = guard.as_mut().ok_or("nothing is indexed yet")?;
    f(engine)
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
    docs: Vec<Doc>,
}

pub fn index(input: &str) -> Result<Value, String> {
    let Docs { docs } = serde_json::from_str(input).map_err(|e| e.to_string())?;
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
    let mut guard = ENGINE.lock().unwrap_or_else(PoisonError::into_inner);
    // A model already loaded stays; the vectors belong to the old documents and go.
    let model = guard.take().and_then(|e| e.model);
    *guard = Some(Engine {
        lexical,
        ids: docs.iter().map(|d| d.id.clone()).collect(),
        texts: docs.into_iter().map(|d| (d.id, d.text)).collect(),
        model,
        vectors: None,
    });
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
    let mut guard = ENGINE.lock().unwrap_or_else(PoisonError::into_inner);
    match guard.as_mut() {
        Some(engine) => {
            engine.model = Some(model);
            engine.vectors = None;
        }
        None => return Err("index documents before loading the model".to_owned()),
    }
    Ok(reply)
}

pub fn embed_all(_: &str) -> Result<Value, String> {
    with_engine(|engine| {
        let model = engine.model.as_ref().ok_or("no model is loaded")?;
        let started = Instant::now();
        let texts: Vec<&str> = engine.ids.iter().map(|id| engine.texts[id].as_str()).collect();
        let vectors = model.embed_batch_sync(&texts).map_err(|e| e.to_string())?;
        let dim = frankensearch_core::Embedder::dimension(model);
        let index = InMemoryVectorIndex::from_vectors(engine.ids.clone(), vectors, dim).map_err(|e| e.to_string())?;
        engine.vectors = Some(index);
        Ok(json!({ "docs": engine.ids.len(), "ms": ms(started) }))
    })
}

#[derive(Deserialize)]
struct Query {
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
    with_engine(|engine| {
        let class = QueryClass::classify(&query.q);
        // Candidate budgets as the two-tier searcher sets them: the limit times the default
        // multiplier of 3, scaled by the query's class.
        let base = query.limit.saturating_mul(3) as f32;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let budget = |m: f32| if m > 0.0 { (base * m).ceil().max(1.0) as usize } else { 0 };
        let (lexical_budget, semantic_budget) =
            (budget(class.lexical_budget_multiplier()), budget(class.semantic_budget_multiplier()));

        let started = Instant::now();
        let lexical = if lexical_budget > 0 {
            finish(LexicalRead::search(&engine.lexical, &cx, &query.q, lexical_budget))?.map_err(|e| e.to_string())?
        } else {
            Vec::new()
        };
        let lexical_ms = ms(started);

        let (semantic, embed_ms, vector_ms) = match (&engine.model, &engine.vectors) {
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
        for id in lexical.iter().take(query.limit).map(|h| h.doc_id.as_str())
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
        let snippets = engine
            .lexical
            .snippets_for_documents(&cx, &query.q, &shown, &markers, 64 * 1024)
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
            })).collect::<Vec<_>>(),
            "snippets": snippet_map,
            "ms": { "lexical": lexical_ms, "embed": embed_ms, "vector": vector_ms, "fuse": fuse_ms },
        }))
    })
}

#[derive(Deserialize)]
struct Explain {
    q: String,
    id: String,
}

pub fn explain(input: &str) -> Result<Value, String> {
    let request: Explain = serde_json::from_str(input).map_err(|e| e.to_string())?;
    let cx = context();
    let _current = Cx::set_current(Some(cx.clone()));
    with_engine(|engine| {
        let explanation = engine.lexical.explain_document(&cx, &request.q, &request.id).map_err(|e| e.to_string())?;
        Ok(match explanation {
            Some(e) => json!({
                "score": e.score,
                "terms": e.terms.iter().map(|t| json!({
                    "term": t.text,
                    "field": t.field,
                    "score": t.score,
                    "docFreq": t.doc_freq,
                })).collect::<Vec<_>>(),
            }),
            None => json!({ "score": 0, "terms": [] }),
        })
    })
}
