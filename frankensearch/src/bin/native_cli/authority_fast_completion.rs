//! Add the fast tier to one selected quality-only authority generation.
//!
//! The retained source supplies every new input. The existing quality owner is
//! copied through its admitted storage contract without quality document
//! inference; publication remains fenced by the exact predecessor authority.

use super::{
    Arc, BlockingPoolHandle, Cx, MAX_RECORD_BYTES, Models, NativeBuildPrecision,
    NativeGenerationTopology, Options, PublicationIntent, PublicationOptions, QueryMode, Receipt,
    Result, Write, admit_root, bad, checkpoint, emit_indexed, execution_context,
    load_authority_models, new_generation, new_path, prepare_publication_with_intent,
    retained_rebuild_documents, separate_destinations, stage_prepared_and_publish,
};

pub(super) async fn run(
    cx: &Cx,
    options: &Options,
    output: &mut impl Write,
    pool: Option<BlockingPoolHandle>,
) -> Result<()> {
    let context = execution_context(cx, pool)?;
    Box::pin(with_loader(&context, options, output, || {
        load_authority_models(
            &context,
            options,
            QueryMode::Full,
            context.blocking_pool_handle(),
        )
    }))
    .await
}

async fn with_loader<F>(
    cx: &Cx,
    options: &Options,
    output: &mut impl Write,
    load_models: F,
) -> Result<()>
where
    F: FnOnce() -> Result<Models>,
{
    checkpoint(cx)?;
    let selected = Receipt::read(
        options
            .from_receipt
            .as_deref()
            .ok_or_else(|| bad("missing predecessor receipt"))?,
    )?;
    if selected.topology() != NativeGenerationTopology::QualityOnly {
        return Err(bad(
            "fast completion requires a quality-only authority receipt",
        ));
    }
    let root = admit_root(&selected.root)?;
    let snapshot = selected.open_on_root(cx, &root, options.max_image_bytes)?;
    if snapshot.retained_snapshot().selected_history_of().is_some()
        || snapshot.authority() != selected.authority()?
    {
        return Err(bad(
            "fast completion requires the currently selected predecessor",
        ));
    }
    let work = new_path(
        options
            .work
            .as_deref()
            .ok_or_else(|| bad("missing work directory"))?,
    )?;
    let receipt = new_path(&options.receipt)?;
    separate_destinations(&[&selected.root, &work, &receipt])?;
    snapshot.authority().next_sequence()?;
    let sequence = selected
        .generation
        .sequence
        .checked_add(1)
        .ok_or_else(|| bad("the artifact generation sequence is exhausted"))?;
    // Establish the complete retained input budget before loading either
    // producer. The builder recovers from this same retained snapshot, never
    // from the original corpus path or a separately reopened lexical index.
    drop(retained_rebuild_documents(
        cx,
        &snapshot,
        options.max_source_bytes,
    )?);
    let loaded = load_models();
    checkpoint(cx)?;
    let loaded = loaded?;
    let quality = loaded
        .quality
        .as_ref()
        .ok_or_else(|| bad("fast completion requires the retained quality model"))?;
    let completion = snapshot
        .begin_fast_completion(
            cx,
            &work,
            new_generation(sequence)?,
            Arc::clone(&loaded.fast),
            Arc::clone(quality),
            options.max_source_bytes,
        )?
        .with_batch_size(options.batch_size)?
        .with_max_batch_input_bytes(MAX_RECORD_BYTES)?
        .with_fast_storage(
            NativeBuildPrecision::F32,
            options.retrieval.unwrap_or_default(),
        );
    let built = Box::pin(completion.build(cx, options.max_image_bytes)).await?;
    let prepared = prepare_publication_with_intent(
        &built,
        Some(&snapshot),
        options.max_image_bytes,
        PublicationIntent::CompleteFast,
    )?;
    let published = stage_prepared_and_publish(
        cx,
        &root,
        &selected.root,
        &receipt,
        &built,
        prepared,
        PublicationOptions::unscoped(options.max_image_bytes),
    )?;
    emit_indexed(
        output,
        &published.receipt,
        &receipt,
        built.retrieval_configuration(),
        built.quality_retrieval_configuration(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generation::{Command, is_command};

    fn arguments() -> Vec<String> {
        [
            "authority-complete-fast",
            "--from-receipt",
            "quality.json",
            "--work-dir",
            "new-work",
            "--receipt",
            "full.json",
        ]
        .map(str::to_owned)
        .to_vec()
    }

    #[test]
    fn fast_completion_options_preserve_the_selected_quality_and_source_contract() {
        assert!(is_command("authority-complete-fast"));
        let options = Options::parse(arguments()).unwrap().unwrap();
        assert_eq!(options.command, Command::CompleteFast);
        assert!(options.retrieval.is_none());
        for extra in [
            vec!["--retrieval", "hnsw"],
            vec!["--retrieval", "exact"],
            vec!["--model-dir", "models"],
            vec![
                "--quality-backend",
                "native-f32",
                "--quality-model-dir",
                "quality",
            ],
            vec!["--batch-size", "3", "--max-source-bytes", "4096"],
        ] {
            let mut args = arguments();
            args.extend(extra.into_iter().map(str::to_owned));
            assert!(Options::parse(args).is_ok());
        }
        for extra in [
            vec!["--quality-retrieval", "exact"],
            vec!["--input", "replacement.jsonl"],
            vec!["--source-low", "1", "--source-high", "2"],
            vec!["--tier", "full"],
            vec!["--quality-ids", "[\"one\"]"],
            vec!["--max-new-quality-documents", "1"],
            vec!["--migrate-model"],
            vec!["--retained-source"],
            vec!["--query", "test"],
            vec!["--allow-activation"],
        ] {
            let mut args = arguments();
            args.extend(extra.into_iter().map(str::to_owned));
            assert!(Options::parse(args).is_err());
        }
        for missing in ["--from-receipt", "--work-dir", "--receipt"] {
            let mut args = arguments();
            let position = args.iter().position(|arg| arg == missing).unwrap();
            args.drain(position..position + 2);
            assert!(Options::parse(args).is_err(), "{missing}");
        }
    }

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    mod retained {
        use std::os::unix::fs::DirBuilderExt as _;
        use std::path::PathBuf;
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use std::time::{SystemTime, UNIX_EPOCH};

        use frankensearch::native_ann::builder::{NativeBuildRetrieval, NativeIndexBuilder};
        use frankensearch::{Embedder, IndexableDocument, SearchError, SearchResult};
        use frankensearch_core::generation::{
            CommitRange, EmbedderTierTag, EmbeddingIdentityBundleV1, QuantizationFormat,
        };
        use frankensearch_core::traits::{ModelCategory, SearchFuture};
        use frankensearch_index::native_hnsw::HnswParams;

        use super::*;
        use crate::generation::{DEFAULT_IMAGE_BYTES, create_root, fs, stage_and_publish};

        struct Provider {
            identity: EmbeddingIdentityBundleV1,
            calls: AtomicUsize,
            refuse_inference: AtomicBool,
            cancel_inference: AtomicBool,
        }

        impl Provider {
            fn new(quality: bool) -> Arc<Self> {
                let mut identity = EmbeddingIdentityBundleV1::explicit_test_model(
                    if quality {
                        "retained-quality"
                    } else {
                        "new-fast"
                    },
                    if quality { 3 } else { 2 },
                );
                identity.storage.quantization = QuantizationFormat::F32;
                Arc::new(Self {
                    identity,
                    calls: AtomicUsize::new(0),
                    refuse_inference: AtomicBool::new(false),
                    cancel_inference: AtomicBool::new(false),
                })
            }
        }

        impl Embedder for Provider {
            fn identity(&self) -> SearchResult<&EmbeddingIdentityBundleV1> {
                Ok(&self.identity)
            }
            fn embed<'a>(&'a self, cx: &'a Cx, text: &'a str) -> SearchFuture<'a, Vec<f32>> {
                Box::pin(async move {
                    self.calls.fetch_add(1, Ordering::SeqCst);
                    if self.refuse_inference.load(Ordering::SeqCst) {
                        return Err(SearchError::EmbedderUnavailable {
                            model: self.id().to_owned(),
                            reason: "retained quality document inference is forbidden".to_owned(),
                        });
                    }
                    if self.cancel_inference.load(Ordering::SeqCst) {
                        cx.set_cancel_requested(true);
                        return Err(SearchError::Cancelled {
                            phase: "fast_completion.fixture".to_owned(),
                            reason: "cancel during new fast inference".to_owned(),
                        });
                    }
                    let mut vector = vec![0.0; self.dimension()];
                    vector[usize::from(!text.contains("retry"))] = 1.0;
                    Ok(vector)
                })
            }
            fn dimension(&self) -> usize {
                usize::try_from(self.identity.space.dimension).unwrap()
            }
            fn id(&self) -> &str {
                &self.identity.space.logical_model_id
            }
            fn model_name(&self) -> &str {
                self.id()
            }
            fn is_semantic(&self) -> bool {
                true
            }
            fn category(&self) -> ModelCategory {
                ModelCategory::TransformerEmbedder
            }
        }

        struct Fixture {
            parent: PathBuf,
            quality: Arc<Provider>,
            selected: Receipt,
            snapshot: Arc<frankensearch::native_ann::NativeGenerationSnapshot>,
        }

        async fn fixture(cx: &Cx, ann: bool, tier: EmbedderTierTag) -> Fixture {
            let stamp = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let parent = PathBuf::from(
                std::env::var_os("FRANKENSEARCH_TEST_TMPDIR")
                    .or_else(|| std::env::var_os("HOME"))
                    .unwrap(),
            )
            .join(format!(
                ".frankensearch-fast-completion-{}-{stamp}",
                std::process::id()
            ));
            fs::DirBuilder::new().mode(0o700).create(&parent).unwrap();
            let root = create_root(&parent.join("root")).expect("qualified root required");
            let quality = Provider::new(true);
            let built = NativeIndexBuilder::new(
                parent.join("original-work"),
                new_generation(1).unwrap(),
                quality.clone(),
            )
            .unwrap()
            .with_fast_storage(
                NativeBuildPrecision::F16,
                if ann {
                    NativeBuildRetrieval::Hnsw {
                        params: HnswParams::default(),
                        seed: 29,
                    }
                } else {
                    NativeBuildRetrieval::Exact
                },
            )
            .add_documents([
                IndexableDocument::new("retry", "retry network requests")
                    .with_metadata("revision", "old"),
                IndexableDocument::new("garden", "garden flowers"),
            ])
            .build_exact_generation(
                cx,
                tier,
                CommitRange { low: 4, high: 9 },
                DEFAULT_IMAGE_BYTES,
            )
            .await
            .unwrap();
            let published = stage_and_publish(
                cx,
                &root,
                &parent.join("root"),
                &parent.join("quality.json"),
                &built,
                None,
                PublicationOptions::unscoped(DEFAULT_IMAGE_BYTES),
            )
            .unwrap();
            fs::rename(
                parent.join("original-work"),
                parent.join("unavailable-work"),
            )
            .unwrap();
            quality.refuse_inference.store(true, Ordering::SeqCst);
            Fixture {
                parent,
                quality,
                selected: published.receipt,
                snapshot: published.snapshot,
            }
        }

        fn options(fixture: &Fixture, label: &str) -> Options {
            let mut options = Options::parse(arguments()).unwrap().unwrap();
            options.from_receipt = Some(fixture.parent.join("quality.json"));
            options.work = Some(fixture.parent.join(format!("{label}-work")));
            options.receipt = fixture.parent.join(format!("{label}.json"));
            options
        }

        #[test]
        fn authority_fast_completion_publishes_full_generation_without_quality_inference() {
            asupersync::test_utils::run_test_with_cx(|cx| async move {
                for ann in [false, true] {
                    let fixture = fixture(&cx, ann, EmbedderTierTag::Quality).await;
                    let fast = Provider::new(false);
                    let quality_calls = fixture.quality.calls.load(Ordering::SeqCst);
                    let options = options(&fixture, "completed");
                    let mut output = Vec::new();
                    with_loader(&cx, &options, &mut output, || {
                        Ok(Models {
                            fast: fast.clone(),
                            quality: Some(fixture.quality.clone()),
                        })
                    })
                    .await
                    .unwrap();
                    assert_eq!(fast.calls.load(Ordering::SeqCst), 2);
                    assert_eq!(fixture.quality.calls.load(Ordering::SeqCst), quality_calls);
                    let next = Receipt::read(&options.receipt).unwrap();
                    assert_eq!(next.topology(), NativeGenerationTopology::FullProgressive);
                    assert_eq!(
                        next.quality_identity.as_ref(),
                        Some(&fixture.selected.identity)
                    );
                    assert!(next.generation.sequence > fixture.selected.generation.sequence);
                    let root = admit_root(&fixture.selected.root).unwrap();
                    let reopened = next.open_on_root(&cx, &root, DEFAULT_IMAGE_BYTES).unwrap();
                    assert_eq!(
                        reopened.metadata().commit_range,
                        fixture.snapshot.metadata().commit_range
                    );
                    assert_eq!(
                        serde_json::to_value(
                            reopened.source_documents(&cx, DEFAULT_IMAGE_BYTES).unwrap()
                        )
                        .unwrap(),
                        serde_json::to_value(
                            fixture
                                .snapshot
                                .source_documents(&cx, DEFAULT_IMAGE_BYTES)
                                .unwrap()
                        )
                        .unwrap(),
                    );
                    assert_eq!(
                        reopened.quality_retrieval_configuration(),
                        Some(fixture.snapshot.retrieval_configuration())
                    );
                    assert_eq!(
                        reopened.retrieval_configuration(),
                        NativeBuildRetrieval::Exact
                    );
                    assert!(!output.is_empty());
                    fixture
                        .quality
                        .refuse_inference
                        .store(false, Ordering::SeqCst);
                    let before = fixture
                        .snapshot
                        .search_quality_text(&cx, fixture.quality.as_ref(), "retry", 2)
                        .await
                        .unwrap();
                    let after = reopened
                        .search_quality_text(&cx, fixture.quality.as_ref(), "retry", 2)
                        .await
                        .unwrap();
                    assert_eq!(
                        serde_json::to_value(before).unwrap(),
                        serde_json::to_value(after).unwrap()
                    );
                    assert_eq!(
                        reopened
                            .search_text(&cx, fast.as_ref(), "retry", 1)
                            .await
                            .unwrap()[0]
                            .doc_id,
                        "retry"
                    );
                }
            });
        }

        #[test]
        fn authority_fast_completion_preflight_and_inference_failure_keep_quality_selected() {
            asupersync::test_utils::run_test_with_cx(|cx| async move {
                for wrong_tier in [false, true] {
                    let fixture = fixture(
                        &cx,
                        false,
                        if wrong_tier {
                            EmbedderTierTag::Fast
                        } else {
                            EmbedderTierTag::Quality
                        },
                    )
                    .await;
                    let mut options = options(&fixture, "refused");
                    if !wrong_tier {
                        options.max_source_bytes = 1;
                    }
                    let mut output = Vec::new();
                    assert!(
                        with_loader(&cx, &options, &mut output, || panic!(
                            "preflight must precede model loading"
                        ))
                        .await
                        .is_err()
                    );
                    assert!(!options.work.as_ref().unwrap().exists());
                    assert!(!options.receipt.exists());
                    assert!(output.is_empty());
                    fixture
                        .selected
                        .open_on_root(
                            &cx,
                            &admit_root(&fixture.selected.root).unwrap(),
                            DEFAULT_IMAGE_BYTES,
                        )
                        .unwrap();
                }
                for cancel in [false, true] {
                    let fixture = fixture(&cx, false, EmbedderTierTag::Quality).await;
                    let options = options(&fixture, "inference-failed");
                    let fast = Provider::new(false);
                    fast.refuse_inference.store(!cancel, Ordering::SeqCst);
                    fast.cancel_inference.store(cancel, Ordering::SeqCst);
                    let mut output = Vec::new();
                    assert!(
                        with_loader(&cx, &options, &mut output, || Ok(Models {
                            fast,
                            quality: Some(fixture.quality.clone())
                        }))
                        .await
                        .is_err()
                    );
                    cx.set_cancel_requested(false);
                    assert!(!options.receipt.exists());
                    assert!(output.is_empty());
                    fixture
                        .selected
                        .open_on_root(
                            &cx,
                            &admit_root(&fixture.selected.root).unwrap(),
                            DEFAULT_IMAGE_BYTES,
                        )
                        .unwrap();
                }
            });
        }
    }
}
