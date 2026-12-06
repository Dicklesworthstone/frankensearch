use frankensearch::native_ann::NativeGenerationVectorSource;

use super::super::{Command, PROFILE, is_command};
use super::*;

fn arguments() -> Vec<String> {
    [
        "authority-repair",
        "--from-receipt",
        "damaged.json",
        "--work-dir",
        "new-work",
        "--receipt",
        "repaired.json",
        "--retrieval",
        "exact",
    ]
    .map(str::to_owned)
    .into()
}

#[test]
fn repair_requires_explicit_retrieval_and_excludes_replacement_source() {
    let options = Options::parse(arguments()).unwrap().unwrap();
    assert_eq!(options.command, Command::Repair);
    assert!(is_command("authority-repair"));
    assert_eq!(options.retrieval, Some(NativeBuildRetrieval::Exact));
    let mut missing = arguments();
    missing.truncate(missing.len() - 2);
    assert!(Options::parse(missing).is_err());
    let mut ann = arguments();
    *ann.last_mut().unwrap() = "hnsw".to_owned();
    assert!(Options::parse(ann.clone()).is_err());
    ann.extend(
        [
            "--hnsw-seed",
            "23",
            "--quality-hnsw-seed",
            "31",
            "--model-dir",
            "models",
            "--quality-model-dir",
            "quality",
        ]
        .map(str::to_owned),
    );
    let options = Options::parse(ann).unwrap().unwrap();
    assert!(!options.repair_vectors.reuse_vectors);
    assert_eq!(options.repair_vectors.primary_seed, Some(23));
    assert_eq!(options.repair_vectors.quality_seed, Some(31));
    assert!(matches!(
        options.retrieval,
        Some(NativeBuildRetrieval::Hnsw { .. })
    ));
    for flag in ["--hnsw-seed", "--quality-hnsw-seed"] {
        let mut exact = arguments();
        exact.extend([flag, "23"].map(str::to_owned));
        assert!(Options::parse(exact).is_err());
    }
    for extra in [
        vec!["--input", "replacement.jsonl"],
        vec!["--source-low", "1"],
        vec!["--source-high", "2"],
        vec!["--retained-source"],
        vec!["--tier", "full"],
        vec!["--current-receipt", "other.json"],
        vec!["--target-receipt", "other.json"],
        vec!["--allow-damaged-current"],
        vec!["--query", "retry"],
        vec!["--filter", "{}"],
        vec!["--root", "another-root"],
    ] {
        let mut args = arguments();
        args.extend(extra.into_iter().map(str::to_owned));
        assert!(Options::parse(args).is_err());
    }
    let mut args = arguments();
    args.extend(
        [
            "--model-dir",
            "models",
            "--quality-backend",
            "native-f32",
            "--quality-model-dir",
            "quality",
            "--batch-size",
            "2",
            "--max-source-bytes",
            "8192",
            "--max-image-bytes",
            "65536",
        ]
        .map(str::to_owned),
    );
    let options = Options::parse(args).unwrap().unwrap();
    assert_eq!(options.batch_size, 2);
    assert_eq!(options.max_source_bytes, 8192);
    assert_eq!(options.max_image_bytes, 65536);
}

#[test]
fn source_repair_explicitly_authorizes_quality_completion_and_model_migration() {
    for (complete_quality, migrate_model) in [(true, false), (false, true), (true, true)] {
        let mut args = arguments();
        if complete_quality {
            args.push("--complete-quality".to_owned());
        }
        if migrate_model {
            args.push("--migrate-model".to_owned());
        }
        let options = Options::parse(args.clone()).unwrap().unwrap();
        assert_eq!(options.complete_quality, complete_quality);
        assert_eq!(options.migrate_model, migrate_model);
        args.push("--reuse-vectors".to_owned());
        assert!(Options::parse(args).is_err());
    }
}

#[test]
fn retained_vector_repair_requires_explicit_graph_seeds_and_excludes_models() {
    let mut exact = arguments();
    exact.push("--reuse-vectors".to_owned());
    let options = Options::parse(exact.clone()).unwrap().unwrap();
    assert!(options.repair_vectors.reuse_vectors);
    assert!(options.repair_vectors.primary_seed.is_none());
    let mut graph = arguments();
    *graph.last_mut().unwrap() = "hnsw".to_owned();
    graph.extend(
        [
            "--reuse-vectors",
            "--hnsw-seed",
            "0",
            "--quality-hnsw-seed",
            "18446744073709551615",
        ]
        .map(str::to_owned),
    );
    let options = Options::parse(graph.clone()).unwrap().unwrap();
    assert_eq!(options.repair_vectors.primary_seed, Some(0));
    assert_eq!(options.repair_vectors.quality_seed, Some(u64::MAX));
    for extra in [
        vec!["--model-dir", "models"],
        vec!["--quality-backend", "native-f32"],
        vec!["--quality-model-dir", "quality"],
        vec!["--hnsw-seed", "1"],
        vec!["--quality-hnsw-seed", "1"],
    ] {
        let mut args = exact.clone();
        args.extend(extra.into_iter().map(str::to_owned));
        assert!(Options::parse(args).is_err());
    }
    for seed in [
        None,
        Some("-1"),
        Some("18446744073709551616"),
        Some("not-a-seed"),
    ] {
        let mut args = arguments();
        *args.last_mut().unwrap() = "hnsw".to_owned();
        args.push("--reuse-vectors".to_owned());
        if let Some(seed) = seed {
            args.extend(["--hnsw-seed", seed].map(str::to_owned));
        }
        assert!(Options::parse(args).is_err());
    }
    for flag in ["--hnsw-seed", "--quality-hnsw-seed"] {
        let mut duplicate = graph.clone();
        duplicate.extend([flag, "1"].map(str::to_owned));
        assert!(Options::parse(duplicate).is_err());
        assert!(
            Options::parse(
                ["authority-recover", "--receipt", "existing.json", flag, "1"].map(str::to_owned)
            )
            .is_err()
        );
    }
    assert!(
        Options::parse(
            [
                "authority-recover",
                "--receipt",
                "existing.json",
                "--reuse-vectors"
            ]
            .map(str::to_owned)
        )
        .is_err()
    );
}

#[test]
fn mixed_retrieval_repair_requires_seeds_for_exactly_the_graph_tiers() {
    for (primary, quality, seed_flag) in [
        ("exact", "hnsw", "--quality-hnsw-seed"),
        ("hnsw", "exact", "--hnsw-seed"),
    ] {
        let mut args = arguments();
        *args.last_mut().unwrap() = primary.into();
        args.extend(["--quality-retrieval", quality].map(str::to_owned));
        assert!(Options::parse(args.clone()).is_err());
        args.extend([seed_flag, "77"].map(str::to_owned));
        let options = Options::parse(args.clone()).unwrap().unwrap();
        let (fast_policy, quality_policy) = requested_policies(&options).unwrap();
        for (requested, actual) in [(primary, fast_policy), (quality, quality_policy)] {
            match actual {
                NativeBuildRetrieval::Exact => assert_eq!(requested, "exact"),
                NativeBuildRetrieval::Hnsw { seed, .. } => {
                    assert_eq!(requested, "hnsw");
                    assert_eq!(seed, 77);
                }
            }
        }
        args.extend(
            [
                if primary == "exact" {
                    "--hnsw-seed"
                } else {
                    "--quality-hnsw-seed"
                },
                "88",
            ]
            .map(str::to_owned),
        );
        assert!(Options::parse(args).is_err());
    }
}

#[cfg(target_os = "linux")]
mod lifecycle {
    use super::super::super::{
        CommitRange, DEFAULT_IMAGE_BYTES, HnswParams, IndexableDocument, MAX_INPUT_BYTES,
        NativeBuildPrecision, NativeGenerationSnapshot, NativeGenerationTopology,
        PROGRESSIVE_RECEIPT_SCHEMA, PublicationFailure, SavedAttempt, SearchError, create_root,
        publish_and_admit, recover, save_receipt, stage_and_publish, write_immutable,
    };
    use super::*;
    use frankensearch::{GenerationCandidateV1, GenerationPublisherV1};
    use frankensearch_core::generation::{
        ActivationManifest, CanonicalDocsetV1, EmbeddingArtifactIdentityV1,
        EmbeddingIdentityBundleV1, EmbeddingSpaceKindV1, ExactComponentReceiptV1,
        ExactGenerationComponentsV1, GenerationComponentRole, SourceCheckpointV1,
        compute_manifest_hash,
    };
    use frankensearch_core::{ModelCategory, SearchFuture, SearchResult};
    use frankensearch_index::generation_root::authority_publisher::ExpectedAuthorityPairV1;
    use frankensearch_index::generation_root::generation_reader::{
        activation_manifest_path_v1, component_object_name_v1, component_object_path_v1,
    };
    use frankensearch_index::vector_cohort::ExactVectorCohortV1;
    use std::fs;
    use std::io;
    use std::os::unix::fs::DirBuilderExt as _;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    struct Provider {
        identity: EmbeddingIdentityBundleV1,
        foreign: EmbeddingIdentityBundleV1,
        calls: AtomicUsize,
        fault: AtomicUsize,
        drifted: AtomicBool,
    }

    impl Provider {
        fn new(quality: bool) -> Arc<Self> {
            let mut identity = EmbeddingIdentityBundleV1::explicit_test_model(
                if quality {
                    "repair-quality"
                } else {
                    "repair-fast"
                },
                if quality { 3 } else { 2 },
            );
            // Valid synthetic semantic providers exercise the actual identity,
            // source, builder and authority contracts, not real model quality.
            identity.space.kind = EmbeddingSpaceKindV1::Semantic;
            identity.space.hash_control = None;
            identity.space.artifact_manifest_fingerprint = "a".repeat(64);
            identity.space.artifacts = vec![EmbeddingArtifactIdentityV1 {
                role: "weights".to_owned(),
                sha256: if quality { "c" } else { "b" }.repeat(64),
                size: 1,
            }];
            identity.producer.space_fingerprint = identity.space.fingerprint();
            identity.validate().unwrap();
            let mut foreign = identity.clone();
            foreign
                .producer
                .implementation_revision
                .push_str("-foreign");
            foreign.validate().unwrap();
            Arc::new(Self {
                identity,
                foreign,
                calls: AtomicUsize::new(0),
                fault: AtomicUsize::new(0),
                drifted: AtomicBool::new(false),
            })
        }

        fn replacement(quality: bool, label: &str, changed_input: bool) -> Arc<Self> {
            let mut provider = Self::new(quality);
            let state = Arc::get_mut(&mut provider).unwrap();
            label.clone_into(&mut state.identity.producer.implementation_revision);
            if changed_input {
                state
                    .identity
                    .input
                    .canonicalization
                    .push_str("-replacement");
                state.identity.space.input_contract_fingerprint =
                    state.identity.input.fingerprint();
                state.identity.producer.space_fingerprint = state.identity.space.fingerprint();
            }
            state.identity.validate().unwrap();
            state.foreign = state.identity.clone();
            state
                .foreign
                .producer
                .implementation_revision
                .push_str("-drift");
            state.foreign.validate().unwrap();
            provider
        }
    }

    impl Embedder for Provider {
        fn identity(&self) -> SearchResult<&EmbeddingIdentityBundleV1> {
            Ok(if self.drifted.load(Ordering::SeqCst) {
                &self.foreign
            } else {
                &self.identity
            })
        }

        fn embed<'a>(&'a self, cx: &'a Cx, text: &'a str) -> SearchFuture<'a, Vec<f32>> {
            Box::pin(async move {
                self.calls.fetch_add(1, Ordering::SeqCst);
                match self.fault.load(Ordering::SeqCst) {
                    1 => {
                        return Err(SearchError::InvalidConfig {
                            field: "repair.test".to_owned(),
                            value: "injected".to_owned(),
                            reason: "provider failed".to_owned(),
                        });
                    }
                    2 => cx.set_cancel_requested(true),
                    3 => self.drifted.store(true, Ordering::SeqCst),
                    _ => {}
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
        primary: Arc<Provider>,
        quality: Option<Arc<Provider>>,
        selected: Receipt,
        snapshot: Arc<NativeGenerationSnapshot>,
    }

    impl Fixture {
        fn models(&self) -> Models {
            Models {
                fast: self.primary.clone(),
                quality: self
                    .quality
                    .as_ref()
                    .map(|quality| quality.clone() as Arc<dyn Embedder>),
            }
        }

        fn options(&self, label: &str) -> Options {
            let mut options = Options::parse(arguments()).unwrap().unwrap();
            options.from_receipt = Some(self.parent.join("selected.json"));
            options.work = Some(self.parent.join(format!("{label}-work")));
            options.receipt = self.parent.join(format!("{label}.json"));
            options.batch_size = 1;
            options
        }

        fn vector_options(
            &self,
            label: &str,
            primary: Option<u64>,
            quality: Option<u64>,
        ) -> Options {
            let mut options = self.options(label);
            options.repair_vectors = RetainedVectorOptions {
                reuse_vectors: true,
                primary_seed: primary,
                quality_seed: quality,
            };
            options.retrieval = Some(primary.map_or(NativeBuildRetrieval::Exact, |_| {
                NativeBuildRetrieval::Hnsw {
                    params: HnswParams::default(),
                    // The explicit repair seed must override the generic parser policy.
                    seed: 999,
                }
            }));
            options
        }
    }

    async fn fixture(
        cx: &Cx,
        topology: NativeGenerationTopology,
        ann: bool,
        empty: bool,
    ) -> Fixture {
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
            ".frankensearch-authority-repair-{}-{stamp}",
            std::process::id(),
        ));
        fs::DirBuilder::new().mode(0o700).create(&parent).unwrap();
        let root = create_root(&parent.join("root")).expect("qualified Linux root required");
        let tier = if topology == NativeGenerationTopology::QualityOnly {
            EmbedderTierTag::Quality
        } else {
            EmbedderTierTag::Fast
        };
        let primary = Provider::new(tier == EmbedderTierTag::Quality);
        let partial = matches!(topology, NativeGenerationTopology::PartialQuality { .. });
        let quality = (topology == NativeGenerationTopology::FullProgressive || partial)
            .then(|| Provider::new(true));
        let retrieval = if ann {
            NativeBuildRetrieval::Hnsw {
                params: HnswParams::default(),
                seed: 17,
            }
        } else {
            NativeBuildRetrieval::Exact
        };
        let mut builder = NativeIndexBuilder::new(
            parent.join("original-work"),
            new_generation(1).unwrap(),
            primary.clone(),
        )
        .unwrap()
        .with_fast_storage(
            if tier == EmbedderTierTag::Fast {
                NativeBuildPrecision::F16
            } else {
                NativeBuildPrecision::F32
            },
            retrieval,
        );
        if let Some(quality) = &quality {
            builder = builder
                .with_quality_embedder(quality.clone())
                .unwrap()
                .with_quality_storage(
                    if partial {
                        NativeBuildPrecision::F16
                    } else {
                        NativeBuildPrecision::F32
                    },
                    retrieval,
                )
                .unwrap();
        }
        if !empty {
            builder = builder.add_documents([
                IndexableDocument::new("retry", "retry network requests — keep source text")
                    .with_title("Retries 🦀")
                    .with_metadata("revision", "before")
                    .with_metadata("quoted", "a\"b\nc"),
                IndexableDocument::new("garden", "garden flowers").with_metadata("empty", ""),
            ]);
        }
        let source = CommitRange { low: 4, high: 9 };
        let built = if partial {
            builder
                .build_partial_quality_generation(
                    cx,
                    source,
                    ["retry".to_owned()],
                    DEFAULT_IMAGE_BYTES,
                )
                .await
                .unwrap()
        } else if quality.is_some() {
            builder
                .build_progressive_generation(cx, source, DEFAULT_IMAGE_BYTES)
                .await
                .unwrap()
        } else {
            builder
                .build_exact_generation(cx, tier, source, DEFAULT_IMAGE_BYTES)
                .await
                .unwrap()
        };
        let published = stage_and_publish(
            cx,
            &root,
            &parent.join("root"),
            &parent.join("selected.json"),
            &built,
            None,
            PublicationOptions::unscoped(DEFAULT_IMAGE_BYTES),
        )
        .unwrap();
        // Repair cannot depend on the old work tree or original input files.
        fs::rename(
            parent.join("original-work"),
            parent.join("unavailable-work"),
        )
        .unwrap();
        Fixture {
            parent,
            primary,
            quality,
            selected: published.receipt,
            snapshot: published.snapshot,
        }
    }

    /// Publish a genuine historical partial manifest without the newer source
    /// membership witness. All component bytes, metadata hashes, activation
    /// receipts and the fixed authority are rebuilt consistently; this is not
    /// a corrupted-current surrogate for backward compatibility.
    fn without_source_membership(cx: &Cx, mut fixture: Fixture) -> Fixture {
        let mut metadata = fixture.snapshot.metadata().clone();
        assert!(
            metadata
                .metadata
                .remove("native_quality_document_ids_v1")
                .is_some()
        );
        metadata.manifest_hash = compute_manifest_hash(&metadata).unwrap();
        let metadata_bytes: Arc<[u8]> = serde_json::to_vec(&metadata).unwrap().into();
        let source = fixture
            .snapshot
            .source_documents(cx, MAX_INPUT_BYTES)
            .unwrap();
        let documents = CanonicalDocsetV1::from_ordered_live_documents(
            source.iter().map(|document| document.id.as_str()),
        )
        .unwrap();
        let manifest = fixture.snapshot.retained_snapshot().manifest();
        assert_eq!(documents.digest(), manifest.document_set_sha256());
        let retained_receipt = |role| {
            let bytes = manifest
                .components()
                .iter()
                .find_map(|(candidate, receipt)| (candidate == role).then_some(receipt))
                .unwrap();
            ExactComponentReceiptV1 {
                role,
                bytes,
                docset_digest: documents.digest(),
                live_document_count: metadata.total_documents,
                source_checkpoint: manifest.source_checkpoint_sha256(),
            }
        };
        let components = ExactGenerationComponentsV1::admit(
            retained_receipt(GenerationComponentRole::Vector),
            retained_receipt(GenerationComponentRole::Lexical),
            manifest
                .components()
                .ann
                .map(|_| retained_receipt(GenerationComponentRole::Ann)),
            ExactComponentReceiptV1::for_metadata_manifest(&metadata, &metadata_bytes, &documents)
                .unwrap(),
        )
        .unwrap();
        let candidate = GenerationCandidateV1::new(
            new_generation(1).unwrap().nonce,
            None,
            GenerationAuthorityActionV1::Activate,
            fixture.selected.generation,
            [0x51; 32],
            &components,
        )
        .unwrap();
        let root_path = fixture.parent.join("legacy-root");
        let root = create_root(&root_path).unwrap();
        let root_id = new_generation(1).unwrap().nonce;
        let writer = WriterIdentityV1::for_current_process().unwrap();
        let publisher =
            GenerationPublisherV1::new(&root, root_id, writer.writer_id, PROFILE).unwrap();
        let attempt = publisher
            .prepare_attempt(
                &candidate,
                ExpectedAuthorityPairV1::default(),
                new_generation(1).unwrap().nonce,
                new_generation(1).unwrap().nonce,
            )
            .unwrap();
        for (role, component) in candidate.manifest().components().iter() {
            let bytes = if role == GenerationComponentRole::Metadata {
                Arc::clone(&metadata_bytes)
            } else {
                fixture
                    .snapshot
                    .retained_snapshot()
                    .closure()
                    .bytes(role)
                    .unwrap()
            };
            root.stage_immutable_file(
                &component_object_path_v1(role, component.sha256).unwrap(),
                &bytes,
            )
            .unwrap();
        }
        root.stage_immutable_file(
            &activation_manifest_path_v1(candidate.authority().object_id).unwrap(),
            candidate.manifest_bytes(),
        )
        .unwrap();
        let mut receipt = fixture.selected.clone();
        receipt.root = root_path;
        receipt.root_id = root_id;
        receipt.authority = candidate.authority().canonical_bytes().to_vec();
        receipt.image_bytes = candidate.owned_image_bytes();
        receipt.attempt = Some(SavedAttempt::from_permit(&attempt, false));
        receipt.validate().unwrap();
        fs::rename(
            fixture.parent.join("selected.json"),
            fixture.parent.join("selection-with-membership.json"),
        )
        .unwrap();
        save_receipt(&receipt, &fixture.parent.join("selected.json")).unwrap();
        let snapshot = publish_and_admit(
            cx,
            &root,
            &candidate,
            &attempt,
            &receipt,
            DEFAULT_IMAGE_BYTES,
        )
        .unwrap();
        assert_eq!(snapshot.topology(), partial_topology());
        assert_eq!(
            snapshot.partial_quality_document_ids(cx).unwrap(),
            ["retry"]
        );
        fixture.selected = receipt;
        fixture.snapshot = Arc::new(snapshot);
        fixture
    }

    fn damage(cx: &Cx, fixture: &Fixture, role: GenerationComponentRole, missing: bool) -> PathBuf {
        let receipts = fixture.snapshot.retained_snapshot().manifest().components();
        let receipt = receipts
            .iter()
            .find_map(|(candidate, receipt)| (candidate == role).then_some(receipt))
            .unwrap();
        let path = fixture
            .selected
            .root
            .join(component_object_name_v1(role, receipt.sha256));
        fs::rename(&path, fixture.parent.join(format!("original-{role:?}"))).unwrap();
        if !missing {
            write_immutable(cx, &path, b"damaged-component-evidence").unwrap();
        }
        path
    }

    #[test]
    fn source_export_recovers_reindexable_jsonl_from_damaged_vector_generations() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            for topology in [
                NativeGenerationTopology::FastOnly,
                NativeGenerationTopology::QualityOnly,
                NativeGenerationTopology::FullProgressive,
            ] {
                let fixture = fixture(&cx, topology, true, false).await;
                let expected = fixture
                    .snapshot
                    .source_documents(&cx, MAX_INPUT_BYTES)
                    .unwrap();
                damage(&cx, &fixture, GenerationComponentRole::Vector, true);
                assert!(fixture.selected.open(&cx, DEFAULT_IMAGE_BYTES).is_err());
                let authority = fs::read(fixture.selected.root.join("AUTHORITY")).unwrap();
                let receipt = fixture.parent.join("selected.json");
                let mut options = Options::parse([
                    "authority-export".to_owned(),
                    "--receipt".to_owned(),
                    receipt.to_str().unwrap().to_owned(),
                ])
                .unwrap()
                .unwrap();
                let mut output = Vec::new();
                crate::generation::export(&cx, &options, &mut output).unwrap();
                let recovered = crate::read_documents(&mut std::io::Cursor::new(&output)).unwrap();
                assert_eq!(
                    serde_json::to_value(recovered).unwrap(),
                    serde_json::to_value(expected).unwrap()
                );
                options.max_source_bytes = 1;
                output.clear();
                assert!(crate::generation::export(&cx, &options, &mut output).is_err());
                assert!(output.is_empty());
                assert_eq!(
                    fs::read(fixture.selected.root.join("AUTHORITY")).unwrap(),
                    authority
                );
            }
        });
    }

    #[test]
    fn partial_source_export_recovers_all_fields_without_vectors_or_graphs() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            for (vector_missing, ann_missing) in
                [(false, false), (false, true), (true, false), (true, true)]
            {
                let fixture = fixture(&cx, partial_topology(), true, false).await;
                let expected = fixture
                    .snapshot
                    .source_documents(&cx, MAX_INPUT_BYTES)
                    .unwrap();
                assert_eq!(expected.len(), 2);
                assert_eq!(
                    fixture.snapshot.partial_quality_document_ids(&cx).unwrap(),
                    ["retry"]
                );
                let primary_calls = fixture.primary.calls.load(Ordering::SeqCst);
                let quality = fixture.quality.as_ref().unwrap();
                let quality_calls = quality.calls.load(Ordering::SeqCst);
                let vector = damage(
                    &cx,
                    &fixture,
                    GenerationComponentRole::Vector,
                    vector_missing,
                );
                let ann = damage(&cx, &fixture, GenerationComponentRole::Ann, ann_missing);
                assert!(fixture.selected.open(&cx, DEFAULT_IMAGE_BYTES).is_err());
                let authority = fs::read(fixture.selected.root.join("AUTHORITY")).unwrap();
                let receipt = fixture.parent.join("selected.json");
                let selected_bytes = fs::read(&receipt).unwrap();
                let options = Options::parse([
                    "authority-export".to_owned(),
                    "--receipt".to_owned(),
                    receipt.to_str().unwrap().to_owned(),
                ])
                .unwrap()
                .unwrap();
                let mut output = Vec::new();
                crate::generation::export(&cx, &options, &mut output).unwrap();
                let recovered = crate::read_documents(&mut std::io::Cursor::new(&output)).unwrap();
                // Includes the uncovered garden document, original Unicode
                // content/title, escaped metadata and an empty metadata value.
                assert_eq!(
                    serde_json::to_value(recovered).unwrap(),
                    serde_json::to_value(expected).unwrap()
                );
                assert_eq!(fixture.primary.calls.load(Ordering::SeqCst), primary_calls);
                assert_eq!(quality.calls.load(Ordering::SeqCst), quality_calls);
                assert_eq!(fs::read(&receipt).unwrap(), selected_bytes);
                assert_eq!(
                    fs::read(fixture.selected.root.join("AUTHORITY")).unwrap(),
                    authority
                );
                for (path, missing) in [(vector, vector_missing), (ann, ann_missing)] {
                    if missing {
                        assert!(!path.exists());
                    } else {
                        assert_eq!(fs::read(path).unwrap(), b"damaged-component-evidence");
                    }
                }
            }
        });
    }

    #[test]
    fn partial_source_export_preserves_integrity_refusals_without_vector_fallback() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            for legacy in [false, true] {
                for role in [
                    GenerationComponentRole::Lexical,
                    GenerationComponentRole::Metadata,
                ] {
                    let fixture = fixture(&cx, partial_topology(), true, false).await;
                    let fixture = if legacy {
                        without_source_membership(&cx, fixture)
                    } else {
                        fixture
                    };
                    let corrupted = damage(&cx, &fixture, role, false);
                    let vector = damage(&cx, &fixture, GenerationComponentRole::Vector, true);
                    let authority = fs::read(fixture.selected.root.join("AUTHORITY")).unwrap();
                    let receipt = fixture.parent.join("selected.json");
                    let selected_bytes = fs::read(&receipt).unwrap();
                    let options = Options::parse([
                        "authority-export".to_owned(),
                        "--receipt".to_owned(),
                        receipt.to_str().unwrap().to_owned(),
                    ])
                    .unwrap()
                    .unwrap();
                    let mut output = Vec::new();
                    let error = crate::generation::export(&cx, &options, &mut output).unwrap_err();
                    // A generic fallback would wrap this as a vector-admission
                    // refusal, masking the independently damaged source.
                    assert!(
                        error
                            .to_string()
                            .contains("authority repair source admission refused:"),
                        "legacy={legacy}, role={role:?}: {error}"
                    );
                    assert!(output.is_empty());
                    assert!(!vector.exists());
                    assert_eq!(fs::read(corrupted).unwrap(), b"damaged-component-evidence");
                    assert_eq!(fs::read(&receipt).unwrap(), selected_bytes);
                    assert_eq!(
                        fs::read(fixture.selected.root.join("AUTHORITY")).unwrap(),
                        authority
                    );
                }
            }
        });
    }

    #[test]
    fn partial_source_export_survives_graph_damage_and_refuses_missing_membership_proof() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let fixture =
                without_source_membership(&cx, fixture(&cx, partial_topology(), true, false).await);
            let expected = fixture
                .snapshot
                .source_documents(&cx, MAX_INPUT_BYTES)
                .unwrap();
            let receipt = fixture.parent.join("selected.json");
            let options = Options::parse([
                "authority-export".to_owned(),
                "--receipt".to_owned(),
                receipt.to_str().unwrap().to_owned(),
            ])
            .unwrap()
            .unwrap();
            damage(&cx, &fixture, GenerationComponentRole::Ann, false);
            assert!(fixture.selected.open(&cx, DEFAULT_IMAGE_BYTES).is_err());
            let authority = fs::read(fixture.selected.root.join("AUTHORITY")).unwrap();
            let mut output = Vec::new();
            crate::generation::export(&cx, &options, &mut output).unwrap();
            let recovered = crate::read_documents(&mut std::io::Cursor::new(&output)).unwrap();
            assert_eq!(
                serde_json::to_value(recovered).unwrap(),
                serde_json::to_value(expected).unwrap()
            );
            damage(&cx, &fixture, GenerationComponentRole::Vector, true);
            output.clear();
            assert!(crate::generation::export(&cx, &options, &mut output).is_err());
            assert!(output.is_empty());
            assert_eq!(
                fs::read(fixture.selected.root.join("AUTHORITY")).unwrap(),
                authority
            );
        });
    }

    #[test]
    fn repair_rebuilds_damaged_or_missing_derived_images_for_every_topology_and_empty_source() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            use NativeGenerationTopology::{FastOnly, FullProgressive, QualityOnly};
            for repair_graph in [false, true] {
                for (topology, ann, role, missing, empty) in [
                    (
                        FastOnly,
                        false,
                        GenerationComponentRole::Vector,
                        false,
                        false,
                    ),
                    (
                        QualityOnly,
                        false,
                        GenerationComponentRole::Vector,
                        true,
                        false,
                    ),
                    (
                        FullProgressive,
                        false,
                        GenerationComponentRole::Vector,
                        false,
                        false,
                    ),
                    (FastOnly, true, GenerationComponentRole::Ann, true, false),
                    (
                        QualityOnly,
                        true,
                        GenerationComponentRole::Ann,
                        false,
                        false,
                    ),
                    (
                        FullProgressive,
                        true,
                        GenerationComponentRole::Vector,
                        true,
                        false,
                    ),
                    (
                        FullProgressive,
                        true,
                        GenerationComponentRole::Ann,
                        false,
                        false,
                    ),
                    (FastOnly, false, GenerationComponentRole::Vector, true, true),
                    (
                        FullProgressive,
                        false,
                        GenerationComponentRole::Vector,
                        false,
                        true,
                    ),
                ] {
                    let fixture = fixture(&cx, topology, ann, empty).await;
                    let original_source = serde_json::to_value(
                        fixture
                            .snapshot
                            .source_documents(&cx, MAX_INPUT_BYTES)
                            .unwrap(),
                    )
                    .unwrap();
                    let original_manifest = fixture.snapshot.retained_snapshot().manifest();
                    assert!(
                        original_manifest.predecessor().is_none(),
                        "generation one needs no healthy ancestor"
                    );
                    let path = damage(&cx, &fixture, role, missing);
                    assert!(fixture.selected.open(&cx, DEFAULT_IMAGE_BYTES).is_err());
                    let before_calls = fixture.primary.calls.load(Ordering::SeqCst);
                    let quality_calls = fixture
                        .quality
                        .as_ref()
                        .map(|provider| provider.calls.load(Ordering::SeqCst));
                    let options = if repair_graph {
                        let mut options = fixture.vector_options(
                            "repaired",
                            Some(23),
                            fixture.quality.as_ref().map(|_| 31),
                        );
                        options.repair_vectors.reuse_vectors = false;
                        options
                    } else {
                        fixture.options("repaired")
                    };
                    let (primary_policy, quality_policy) =
                        vector_policies(&options, &fixture.selected).unwrap();
                    let mut output = Vec::new();
                    let mut loads = 0;
                    with_loader(&cx, &options, &mut output, |mode| {
                        loads += 1;
                        assert_eq!(mode, fixture.selected.query_mode(None).unwrap());
                        Ok(fixture.models())
                    })
                    .await
                    .unwrap();
                    assert_eq!(loads, 1);
                    let rows = usize::try_from(fixture.selected.documents).unwrap();
                    assert_eq!(
                        fixture.primary.calls.load(Ordering::SeqCst),
                        before_calls + rows
                    );
                    if let Some(provider) = &fixture.quality {
                        assert_eq!(
                            provider.calls.load(Ordering::SeqCst),
                            quality_calls.unwrap() + rows
                        );
                    }
                    let receipt = Receipt::read(&options.receipt).unwrap();
                    let reopened = receipt.open(&cx, DEFAULT_IMAGE_BYTES).unwrap();
                    assert_eq!(reopened.topology(), topology);
                    assert_eq!(receipt.identity, fixture.selected.identity);
                    assert_eq!(receipt.quality_identity, fixture.selected.quality_identity);
                    assert_eq!(
                        receipt.generation.sequence,
                        fixture.selected.generation.sequence + 1
                    );
                    assert_ne!(receipt.generation.nonce, fixture.selected.generation.nonce);
                    assert_eq!(
                        receipt.authority().unwrap().sequence,
                        fixture.selected.authority().unwrap().sequence + 1
                    );
                    assert_eq!(reopened.retrieval_configuration(), primary_policy);
                    assert_eq!(reopened.quality_retrieval_configuration(), quality_policy);
                    assert_eq!(
                        serde_json::to_value(
                            reopened.source_documents(&cx, MAX_INPUT_BYTES).unwrap()
                        )
                        .unwrap(),
                        original_source
                    );
                    assert_eq!(
                        reopened.metadata().commit_range,
                        fixture.snapshot.metadata().commit_range
                    );
                    let repaired = reopened.retained_snapshot().manifest();
                    assert_eq!(
                        repaired.predecessor(),
                        Some(fixture.selected.authority().unwrap())
                    );
                    assert_eq!(
                        repaired.document_set_sha256(),
                        original_manifest.document_set_sha256()
                    );
                    assert_eq!(
                        repaired.source_checkpoint_sha256(),
                        original_manifest.source_checkpoint_sha256()
                    );
                    assert_eq!(repaired.components().ann.is_some(), repair_graph);
                    if repair_graph {
                        assert_ne!(
                            repaired.components().ann,
                            original_manifest.components().ann
                        );
                    }
                    let action = match repaired {
                        ActivationManifest::V1(manifest) => manifest.action,
                        ActivationManifest::V2(manifest) => manifest.action,
                    };
                    assert_eq!(action, GenerationAuthorityActionV1::Repair);
                    if missing {
                        assert!(!path.exists());
                    } else {
                        assert_eq!(fs::read(&path).unwrap(), b"damaged-component-evidence");
                    }
                    let hits = if let Some(quality) = &fixture.quality {
                        reopened
                            .search_refined_text(
                                &cx,
                                fixture.primary.as_ref(),
                                quality.as_ref(),
                                "retry",
                                2,
                            )
                            .await
                            .unwrap()
                    } else {
                        reopened
                            .search_text(&cx, fixture.primary.as_ref(), "retry", 2)
                            .await
                            .unwrap()
                    };
                    assert_eq!(hits.is_empty(), empty);
                    if !empty {
                        assert!(hits.iter().any(|hit| hit.doc_id == "retry"));
                    }
                    let report: serde_json::Value = serde_json::from_slice(&output).unwrap();
                    assert_eq!(report["event"], "repaired");
                    assert_eq!(report["publication"], "committed");
                    assert_eq!(report["serving"], "activated");
                    assert_eq!(report["model_migrated"], false);
                    assert_eq!(report["source"], "authenticated_retained_source");
                    assert_eq!(report["vectors_reused"], false);
                    assert_eq!(
                        report["retrieval"],
                        if repair_graph { "hnsw" } else { "exact" }
                    );
                }
            }
        });
    }

    #[test]
    fn invalid_source_receipts_and_source_or_image_limits_refuse_before_model_loading() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            for role in [
                GenerationComponentRole::Lexical,
                GenerationComponentRole::Metadata,
            ] {
                let fixture = fixture(&cx, NativeGenerationTopology::FastOnly, true, false).await;
                damage(&cx, &fixture, role, false);
                let before = fs::read(fixture.selected.root.join("AUTHORITY")).unwrap();
                let options = fixture.options("damaged-source");
                let mut loads = 0;
                assert!(
                    with_loader(&cx, &options, &mut Vec::new(), |_| {
                        loads += 1;
                        Ok(fixture.models())
                    })
                    .await
                    .is_err()
                );
                assert_eq!(loads, 0);
                assert!(!options.work.as_ref().unwrap().exists());
                assert!(!options.receipt.exists());
                assert_eq!(
                    fs::read(fixture.selected.root.join("AUTHORITY")).unwrap(),
                    before
                );
            }
            let fixture =
                fixture(&cx, NativeGenerationTopology::FullProgressive, true, false).await;
            damage(&cx, &fixture, GenerationComponentRole::Vector, true);
            let before = fs::read(fixture.selected.root.join("AUTHORITY")).unwrap();
            for case in [
                "source-budget",
                "image-budget",
                "count",
                "generation",
                "primary",
                "quality",
            ] {
                let mut options = fixture.options(case);
                match case {
                    "source-budget" => options.max_source_bytes = 1,
                    "image-budget" => options.max_image_bytes = 1,
                    _ => {
                        let mut receipt = fixture.selected.clone();
                        match case {
                            "count" => receipt.documents += 1,
                            "generation" => receipt.generation = new_generation(1).unwrap(),
                            "primary" => {
                                receipt.identity =
                                    fixture.primary.foreign.clone().freeze().unwrap();
                            }
                            "quality" => {
                                receipt.quality_identity = Some(
                                    fixture
                                        .quality
                                        .as_ref()
                                        .unwrap()
                                        .foreign
                                        .clone()
                                        .freeze()
                                        .unwrap(),
                                );
                            }
                            _ => unreachable!(),
                        }
                        // Keep the receipt's persisted storage contract while
                        // changing only the explicitly tested producer.
                        if case == "primary" {
                            let mut identity = receipt.identity.identity.clone();
                            identity.storage = fixture.selected.identity.identity.storage.clone();
                            receipt.identity = identity.freeze().unwrap();
                        } else if case == "quality" {
                            let mut identity =
                                receipt.quality_identity.as_ref().unwrap().identity.clone();
                            identity.storage = fixture
                                .selected
                                .quality_identity
                                .as_ref()
                                .unwrap()
                                .identity
                                .storage
                                .clone();
                            receipt.quality_identity = Some(identity.freeze().unwrap());
                        }
                        let path = fixture.parent.join(format!("wrong-{case}.json"));
                        save_receipt(&receipt, &path).unwrap();
                        options.from_receipt = Some(path);
                    }
                }
                let mut loads = 0;
                assert!(
                    with_loader(&cx, &options, &mut Vec::new(), |_| {
                        loads += 1;
                        Ok(fixture.models())
                    })
                    .await
                    .is_err(),
                    "case {case}"
                );
                assert_eq!(loads, 0, "case {case}");
                assert!(!options.work.as_ref().unwrap().exists());
                assert!(!options.receipt.exists());
                assert_eq!(
                    fs::read(fixture.selected.root.join("AUTHORITY")).unwrap(),
                    before
                );
            }
        });
    }

    #[test]
    fn model_mismatch_drift_failure_and_cancellation_never_publish_partial_repairs() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            for repair_graph in [false, true] {
                let fixture =
                    fixture(&cx, NativeGenerationTopology::FullProgressive, true, false).await;
                damage(&cx, &fixture, GenerationComponentRole::Ann, false);
                let before = fs::read(fixture.selected.root.join("AUTHORITY")).unwrap();
                for case in [
                    "wrong-primary",
                    "wrong-quality",
                    "missing-quality",
                    "load-cancel",
                    "inference-error",
                    "inference-cancel",
                    "drift",
                ] {
                    let primary = Provider::new(false);
                    let quality = Provider::new(true);
                    match case {
                        "wrong-primary" => primary.drifted.store(true, Ordering::SeqCst),
                        "wrong-quality" => quality.drifted.store(true, Ordering::SeqCst),
                        "inference-error" => quality.fault.store(1, Ordering::SeqCst),
                        "inference-cancel" => quality.fault.store(2, Ordering::SeqCst),
                        "drift" => quality.fault.store(3, Ordering::SeqCst),
                        _ => {}
                    }
                    let options = if repair_graph {
                        let mut options = fixture.vector_options(case, Some(43), Some(47));
                        options.repair_vectors.reuse_vectors = false;
                        options
                    } else {
                        fixture.options(case)
                    };
                    let error = with_loader(&cx, &options, &mut Vec::new(), |_| {
                        if case == "load-cancel" {
                            cx.set_cancel_requested(true);
                            return Err(bad("loader failure must not hide cancellation"));
                        }
                        Ok(Models {
                            fast: primary.clone(),
                            quality: (case != "missing-quality")
                                .then(|| quality.clone() as Arc<dyn Embedder>),
                        })
                    })
                    .await
                    .unwrap_err();
                    if matches!(case, "load-cancel" | "inference-cancel") {
                        assert!(matches!(
                            error.downcast_ref::<SearchError>(),
                            Some(SearchError::Cancelled { .. })
                        ));
                    }
                    cx.set_cancel_requested(false);
                    if matches!(
                        case,
                        "wrong-primary" | "wrong-quality" | "missing-quality" | "load-cancel"
                    ) {
                        assert_eq!(primary.calls.load(Ordering::SeqCst), 0);
                        assert_eq!(quality.calls.load(Ordering::SeqCst), 0);
                        assert!(!options.work.as_ref().unwrap().exists());
                    }
                    assert!(!options.receipt.exists());
                    assert_eq!(
                        fs::read(fixture.selected.root.join("AUTHORITY")).unwrap(),
                        before
                    );
                }
            }
        });
    }

    #[test]
    fn source_hnsw_repair_refuses_old_graph_address_and_invalid_quality_seed() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let fixture = fixture(&cx, NativeGenerationTopology::FastOnly, true, false).await;
            let graph = damage(&cx, &fixture, GenerationComponentRole::Ann, false);
            let before = fs::read(fixture.selected.root.join("AUTHORITY")).unwrap();
            for (case, primary_seed, quality_seed) in
                [("repeated-seed", 17, None), ("quality-seed", 43, Some(47))]
            {
                let mut options = fixture.vector_options(case, Some(primary_seed), quality_seed);
                options.repair_vectors.reuse_vectors = false;
                let calls = fixture.primary.calls.load(Ordering::SeqCst);
                let mut loads = 0;
                let error = with_loader(&cx, &options, &mut Vec::new(), |_| {
                    loads += 1;
                    Ok(fixture.models())
                })
                .await
                .unwrap_err();
                if case == "repeated-seed" {
                    assert!(error.to_string().contains("new ANN object address"));
                    assert_eq!(loads, 1);
                    assert_eq!(fixture.primary.calls.load(Ordering::SeqCst), calls + 2);
                } else {
                    assert!(
                        error
                            .to_string()
                            .contains("--quality-hnsw-seed requires a two-tier selection")
                    );
                    assert_eq!(loads, 0);
                    assert_eq!(fixture.primary.calls.load(Ordering::SeqCst), calls);
                    assert!(!options.work.as_ref().unwrap().exists());
                }
                assert!(!options.receipt.exists());
                assert_eq!(
                    fs::read(fixture.selected.root.join("AUTHORITY")).unwrap(),
                    before
                );
                assert_eq!(fs::read(&graph).unwrap(), b"damaged-component-evidence");
            }
        });
    }

    #[test]
    fn publication_during_model_loading_refuses_original_repair_pair_without_rebasing() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            for repair_graph in [false, true] {
                let fixture = fixture(&cx, NativeGenerationTopology::FastOnly, false, false).await;
                let winner = NativeIndexBuilder::new(
                    fixture.parent.join("winner-work"),
                    new_generation(2).unwrap(),
                    fixture.primary.clone(),
                )
                .unwrap()
                .with_fast_storage(NativeBuildPrecision::F16, NativeBuildRetrieval::Exact)
                .add_documents(
                    fixture
                        .snapshot
                        .source_documents(&cx, MAX_INPUT_BYTES)
                        .unwrap(),
                )
                .build_exact_generation(
                    &cx,
                    EmbedderTierTag::Fast,
                    CommitRange { low: 4, high: 10 },
                    DEFAULT_IMAGE_BYTES,
                )
                .await
                .unwrap();
                damage(&cx, &fixture, GenerationComponentRole::Vector, true);
                let root = admit_root(&fixture.selected.root).unwrap();
                let original_pair = fixture.snapshot.retained_snapshot().authority_pair();
                let options = if repair_graph {
                    let mut options = fixture.vector_options("stale-repair", Some(43), None);
                    options.repair_vectors.reuse_vectors = false;
                    options
                } else {
                    fixture.options("stale-repair")
                };
                let mut winning_receipt = None;
                let error = with_loader(&cx, &options, &mut Vec::new(), |_| {
                    let published = stage_and_publish(
                        &cx,
                        &root,
                        &fixture.selected.root,
                        &fixture.parent.join("winner.json"),
                        &winner,
                        Some(&fixture.snapshot),
                        PublicationOptions::unscoped(DEFAULT_IMAGE_BYTES),
                    )?;
                    winning_receipt = Some(published.receipt);
                    Ok(fixture.models())
                })
                .await
                .unwrap_err();
                let failure = error.downcast_ref::<PublicationFailure>().unwrap();
                assert_eq!(failure.0["publication"], "not_committed");
                let winner = winning_receipt.unwrap();
                let current = winner.open(&cx, DEFAULT_IMAGE_BYTES).unwrap();
                assert_eq!(current.metadata().commit_range.high, 10);
                let attempt = Receipt::read(&options.receipt)
                    .unwrap()
                    .recovery_attempt()
                    .unwrap();
                assert_eq!(attempt.expected, original_pair);
                assert_ne!(attempt.candidate, winner.authority().unwrap());
                assert!(
                    Receipt::read(&options.receipt)
                        .unwrap()
                        .open(&cx, DEFAULT_IMAGE_BYTES)
                        .is_err()
                );
                // A later invocation with the old receipt must refuse before loading.
                let retry = fixture.options("stale-input");
                let mut loads = 0;
                assert!(
                    with_loader(&cx, &retry, &mut Vec::new(), |_| {
                        loads += 1;
                        Ok(fixture.models())
                    })
                    .await
                    .is_err()
                );
                assert_eq!(loads, 0);
                assert!(!retry.receipt.exists());
            }
        });
    }

    #[test]
    fn retained_vector_repair_never_loads_models_and_preserves_exact_source_for_every_topology() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            use NativeGenerationTopology::{FastOnly, FullProgressive, QualityOnly};
            for (topology, empty, primary_seed, quality_seed, missing) in [
                (FastOnly, false, Some(0), None, true),
                (QualityOnly, false, Some(19), None, false),
                (FullProgressive, false, Some(23), Some(31), false),
                (FullProgressive, true, Some(0), None, true),
                (FullProgressive, false, None, None, false),
            ] {
                let fixture = fixture(&cx, topology, true, empty).await;
                let old_manifest = fixture.snapshot.retained_snapshot().manifest();
                let lexical = fixture
                    .snapshot
                    .retained_snapshot()
                    .closure()
                    .bytes(GenerationComponentRole::Lexical)
                    .unwrap();
                let original_source = serde_json::to_value(
                    fixture
                        .snapshot
                        .source_documents(&cx, MAX_INPUT_BYTES)
                        .unwrap(),
                )
                .unwrap();
                let damaged = damage(&cx, &fixture, GenerationComponentRole::Ann, missing);
                assert!(fixture.selected.open(&cx, DEFAULT_IMAGE_BYTES).is_err());
                let primary_calls = fixture.primary.calls.load(Ordering::SeqCst);
                let quality_calls = fixture
                    .quality
                    .as_ref()
                    .map(|quality| quality.calls.load(Ordering::SeqCst));
                let mut options =
                    fixture.vector_options("reused-vectors", primary_seed, quality_seed);
                // No full-corpus extraction is needed on the model-free path.
                options.max_source_bytes = 0;
                let mut loads = 0;
                let mut output = Vec::new();
                with_loader(&cx, &options, &mut output, |_| {
                    loads += 1;
                    Err(bad(
                        "model loading must never run for retained-vector repair",
                    ))
                })
                .await
                .unwrap();
                assert_eq!(loads, 0);
                assert_eq!(fixture.primary.calls.load(Ordering::SeqCst), primary_calls);
                if let Some(quality) = &fixture.quality {
                    assert_eq!(quality.calls.load(Ordering::SeqCst), quality_calls.unwrap());
                }
                let receipt = Receipt::read(&options.receipt).unwrap();
                let reopened = receipt.open(&cx, DEFAULT_IMAGE_BYTES).unwrap();
                assert_eq!(receipt.identity, fixture.selected.identity);
                assert_eq!(receipt.quality_identity, fixture.selected.quality_identity);
                assert_eq!(
                    receipt.generation.sequence,
                    fixture.selected.generation.sequence + 1
                );
                assert_eq!(reopened.topology(), topology);
                let (primary, quality) = vector_policies(&options, &fixture.selected).unwrap();
                assert_eq!(reopened.retrieval_configuration(), primary);
                assert_eq!(reopened.quality_retrieval_configuration(), quality);
                assert_eq!(
                    reopened
                        .retained_snapshot()
                        .closure()
                        .bytes(GenerationComponentRole::Lexical)
                        .unwrap(),
                    lexical
                );
                assert_eq!(
                    serde_json::to_value(reopened.source_documents(&cx, MAX_INPUT_BYTES).unwrap())
                        .unwrap(),
                    original_source
                );
                assert_eq!(
                    reopened.metadata().commit_range,
                    fixture.snapshot.metadata().commit_range
                );
                let manifest = reopened.retained_snapshot().manifest();
                assert_eq!(
                    manifest.predecessor(),
                    Some(fixture.selected.authority().unwrap())
                );
                assert_eq!(
                    manifest.document_set_sha256(),
                    old_manifest.document_set_sha256()
                );
                assert_eq!(
                    manifest.source_checkpoint_sha256(),
                    old_manifest.source_checkpoint_sha256()
                );
                assert_ne!(manifest.components().ann, old_manifest.components().ann);
                assert_eq!(manifest.components().ann.is_some(), primary_seed.is_some());
                if missing {
                    assert!(!damaged.exists());
                } else {
                    assert_eq!(fs::read(&damaged).unwrap(), b"damaged-component-evidence");
                }
                let hits = if let Some(quality) = &fixture.quality {
                    reopened
                        .search_refined_text(
                            &cx,
                            fixture.primary.as_ref(),
                            quality.as_ref(),
                            "retry",
                            2,
                        )
                        .await
                } else {
                    reopened
                        .search_text(&cx, fixture.primary.as_ref(), "retry", 2)
                        .await
                }
                .unwrap();
                assert_eq!(hits.is_empty(), empty);
                if !empty {
                    assert_eq!(hits[0].doc_id, "retry");
                }
                let report: serde_json::Value = serde_json::from_slice(&output).unwrap();
                assert_eq!(report["event"], "repaired");
                assert_eq!(report["source"], "authenticated_retained_vectors");
                assert_eq!(report["vectors_reused"], true);
                assert_eq!(report["model_migrated"], false);
                assert_eq!(
                    report["retrieval"],
                    if primary_seed.is_some() {
                        "hnsw"
                    } else {
                        "exact"
                    }
                );
            }
        });
    }

    #[test]
    fn mixed_retrieval_repair_replaces_damaged_graph_and_reopens_both_arms() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let fixture =
                fixture(&cx, NativeGenerationTopology::FullProgressive, true, false).await;
            damage(&cx, &fixture, GenerationComponentRole::Ann, true);
            assert!(fixture.selected.open(&cx, DEFAULT_IMAGE_BYTES).is_err());
            let mut args = arguments();
            args.extend(
                [
                    "--quality-retrieval",
                    "hnsw",
                    "--quality-hnsw-seed",
                    "871",
                    "--reuse-vectors",
                ]
                .map(str::to_owned),
            );
            let mut options = Options::parse(args).unwrap().unwrap();
            options.from_receipt = Some(fixture.parent.join("selected.json"));
            options.work = Some(fixture.parent.join("mixed-repair-work"));
            options.receipt = fixture.parent.join("mixed-repair.json");
            let mut output = Vec::new();
            with_loader(&cx, &options, &mut output, |_| {
                Err(bad("unexpected model loading"))
            })
            .await
            .unwrap();
            let restored = Receipt::read(&options.receipt)
                .unwrap()
                .open(&cx, DEFAULT_IMAGE_BYTES)
                .unwrap();
            assert_eq!(
                restored.retrieval_configuration(),
                NativeBuildRetrieval::Exact
            );
            assert!(matches!(
                restored.quality_retrieval_configuration(),
                Some(NativeBuildRetrieval::Hnsw { seed: 871, .. })
            ));
            let quality = fixture.quality.as_ref().unwrap();
            let hits = restored
                .search_refined_text(&cx, fixture.primary.as_ref(), quality.as_ref(), "retry", 2)
                .await
                .unwrap();
            assert_eq!(hits[0].doc_id, "retry");
            let report: serde_json::Value = serde_json::from_slice(&output).unwrap();
            assert_eq!(
                report["retrieval_by_tier"],
                serde_json::json!({"fast":"exact", "quality":"hnsw"})
            );
            assert_eq!(report["vectors_reused"], true);
        });
    }

    fn partial_topology() -> NativeGenerationTopology {
        NativeGenerationTopology::PartialQuality {
            quality_documents: 1,
            total_documents: 2,
            coverage_ppm: 500_000,
        }
    }

    fn partial_cohort(
        cx: &Cx,
        receipt: &Receipt,
        snapshot: &NativeGenerationSnapshot,
    ) -> ExactVectorCohortV1 {
        ExactVectorCohortV1::admit_with_coverage(
            cx,
            snapshot
                .retained_snapshot()
                .closure()
                .bytes(GenerationComponentRole::Vector)
                .unwrap(),
            &receipt.binding().unwrap(),
            &receipt.quality_binding().unwrap().unwrap(),
            SourceCheckpointV1::derive(&snapshot.metadata().commit_range),
            VectorCohortCoverage::PartialQuality,
            DEFAULT_IMAGE_BYTES,
        )
        .unwrap()
    }

    fn assert_repair_source_and_selection(
        cx: &Cx,
        fixture: &Fixture,
        receipt: &Receipt,
        snapshot: &NativeGenerationSnapshot,
    ) {
        assert_eq!(
            serde_json::to_value(snapshot.source_documents(cx, MAX_INPUT_BYTES).unwrap()).unwrap(),
            serde_json::to_value(
                fixture
                    .snapshot
                    .source_documents(cx, MAX_INPUT_BYTES)
                    .unwrap()
            )
            .unwrap()
        );
        assert_eq!(
            snapshot.metadata().commit_range,
            fixture.snapshot.metadata().commit_range
        );
        assert_eq!(receipt.documents, fixture.selected.documents);
        assert_eq!(
            receipt.generation.sequence,
            fixture.selected.generation.sequence + 1
        );
        assert_ne!(receipt.generation.nonce, fixture.selected.generation.nonce);
        assert_eq!(
            receipt.authority().unwrap().sequence,
            fixture.selected.authority().unwrap().sequence + 1
        );
        let manifest = snapshot.retained_snapshot().manifest();
        let previous = fixture.snapshot.retained_snapshot().manifest();
        assert_eq!(
            manifest.predecessor(),
            Some(fixture.selected.authority().unwrap())
        );
        assert_eq!(
            manifest.document_set_sha256(),
            previous.document_set_sha256()
        );
        assert_eq!(
            manifest.source_checkpoint_sha256(),
            previous.source_checkpoint_sha256()
        );
        let action = match manifest {
            ActivationManifest::V1(manifest) => manifest.action,
            ActivationManifest::V2(manifest) => manifest.action,
        };
        assert_eq!(action, GenerationAuthorityActionV1::Repair);
    }

    #[test]
    fn partial_source_repair_preserves_authenticated_membership_after_vector_and_graph_loss() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            for (repair_graph, missing) in
                [(false, false), (false, true), (true, false), (true, true)]
            {
                let fixture = fixture(&cx, partial_topology(), true, false).await;
                let vector = damage(&cx, &fixture, GenerationComponentRole::Vector, missing);
                let graph = damage(&cx, &fixture, GenerationComponentRole::Ann, !missing);
                assert!(fixture.selected.open(&cx, DEFAULT_IMAGE_BYTES).is_err());
                let primary_calls = fixture.primary.calls.load(Ordering::SeqCst);
                let quality = fixture.quality.as_ref().unwrap();
                let quality_calls = quality.calls.load(Ordering::SeqCst);
                let options = if repair_graph {
                    let mut options = fixture.vector_options("preserved", Some(71), Some(73));
                    options.repair_vectors.reuse_vectors = false;
                    options
                } else {
                    fixture.options("preserved")
                };
                assert!(!options.complete_quality);
                let mut loads = 0;
                let mut output = Vec::new();
                with_loader(&cx, &options, &mut output, |mode| {
                    loads += 1;
                    assert_eq!(
                        mode,
                        QueryMode::Full,
                        "both retained producers are required"
                    );
                    Ok(fixture.models())
                })
                .await
                .unwrap();
                assert_eq!(loads, 1);
                assert_eq!(
                    fixture.primary.calls.load(Ordering::SeqCst),
                    primary_calls + 2,
                    "every fast document must be rebuilt from its authenticated source"
                );
                assert_eq!(
                    quality.calls.load(Ordering::SeqCst),
                    quality_calls + 1,
                    "repair must not infer or complete the uncovered quality document"
                );
                let receipt = Receipt::read(&options.receipt).unwrap();
                let reopened = receipt.open(&cx, DEFAULT_IMAGE_BYTES).unwrap();
                assert_eq!(reopened.topology(), partial_topology());
                assert_eq!(receipt.schema, fixture.selected.schema);
                assert_eq!(receipt.quality_documents, Some(1));
                assert_eq!(receipt.identity, fixture.selected.identity);
                assert_eq!(receipt.quality_identity, fixture.selected.quality_identity);
                assert_repair_source_and_selection(&cx, &fixture, &receipt, &reopened);
                let (primary_policy, quality_policy) =
                    vector_policies(&options, &fixture.selected).unwrap();
                assert_eq!(reopened.retrieval_configuration(), primary_policy);
                assert_eq!(reopened.quality_retrieval_configuration(), quality_policy);
                assert_eq!(
                    reopened
                        .retained_snapshot()
                        .manifest()
                        .components()
                        .ann
                        .is_some(),
                    repair_graph
                );
                for retained in [fixture.snapshot.as_ref(), &reopened] {
                    assert_eq!(
                        retained.partial_quality_document_ids(&cx).unwrap(),
                        ["retry"]
                    );
                    let hits = retained
                        .search_progressive_with_partial_quality(
                            &cx,
                            fixture.primary.as_ref(),
                            quality.as_ref(),
                            "retry",
                            2,
                        )
                        .unwrap()
                        .collect()
                        .await
                        .unwrap();
                    assert_eq!(hits.len(), 2);
                    assert!(
                        hits.iter()
                            .find(|hit| hit.doc_id == "retry")
                            .unwrap()
                            .quality_score
                            .is_some()
                    );
                    let uncovered = hits.iter().find(|hit| hit.doc_id == "garden").unwrap();
                    assert!(uncovered.fast_score.is_some());
                    assert!(uncovered.quality_score.is_none());
                    assert!(
                        retained
                            .search_progressive_with_quality(
                                &cx,
                                fixture.primary.as_ref(),
                                quality.as_ref(),
                                "garden",
                                2,
                            )
                            .is_err(),
                        "subset-preserving repair cannot claim full progressive coverage"
                    );
                }
                for (path, absent) in [(vector, missing), (graph, !missing)] {
                    if absent {
                        assert!(!path.exists());
                    } else {
                        assert_eq!(fs::read(path).unwrap(), b"damaged-component-evidence");
                    }
                }
                let report: serde_json::Value = serde_json::from_slice(&output).unwrap();
                assert_eq!(report["event"], "repaired");
                assert_eq!(report["publication"], "committed");
                assert_eq!(report["quality_completed"], false);
                assert_eq!(report["model_migrated"], false);
                assert_eq!(report["vectors_reused"], false);
                assert_eq!(report["selection"]["quality_documents"], 1);
            }
        });
    }

    #[test]
    fn partial_source_preservation_failure_never_publishes_or_completes_coverage() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let fixture = fixture(&cx, partial_topology(), true, false).await;
            let vector = damage(&cx, &fixture, GenerationComponentRole::Vector, true);
            let graph = damage(&cx, &fixture, GenerationComponentRole::Ann, false);
            let before = fs::read(fixture.selected.root.join("AUTHORITY")).unwrap();
            for case in [
                "missing-quality",
                "inference-error",
                "inference-cancel",
                "drift",
            ] {
                let primary = Provider::new(false);
                let quality = Provider::new(true);
                match case {
                    "inference-error" => quality.fault.store(1, Ordering::SeqCst),
                    "inference-cancel" => quality.fault.store(2, Ordering::SeqCst),
                    "drift" => quality.fault.store(3, Ordering::SeqCst),
                    _ => {}
                }
                let options = fixture.options(case);
                let mut output = Vec::new();
                let error = with_loader(&cx, &options, &mut output, |mode| {
                    assert_eq!(mode, QueryMode::Full);
                    Ok(Models {
                        fast: primary.clone(),
                        quality: (case != "missing-quality")
                            .then(|| quality.clone() as Arc<dyn Embedder>),
                    })
                })
                .await
                .unwrap_err();
                if case == "inference-cancel" {
                    assert!(matches!(
                        error.downcast_ref::<SearchError>(),
                        Some(SearchError::Cancelled { .. })
                    ));
                }
                cx.set_cancel_requested(false);
                if case == "missing-quality" {
                    assert_eq!(primary.calls.load(Ordering::SeqCst), 0);
                    assert_eq!(quality.calls.load(Ordering::SeqCst), 0);
                    assert!(!options.work.as_ref().unwrap().exists());
                } else {
                    assert_eq!(quality.calls.load(Ordering::SeqCst), 1, "case {case}");
                }
                assert!(output.is_empty(), "case {case}");
                assert!(!options.receipt.exists(), "case {case}");
                assert!(!vector.exists());
                assert_eq!(fs::read(&graph).unwrap(), b"damaged-component-evidence");
                assert_eq!(
                    fs::read(fixture.selected.root.join("AUTHORITY")).unwrap(),
                    before
                );
                assert_eq!(
                    fixture.snapshot.partial_quality_document_ids(&cx).unwrap(),
                    ["retry"]
                );
            }
        });
    }

    #[test]
    fn partial_source_repair_explicitly_completes_quality_after_vector_loss() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            for (repair_graph, missing, legacy) in [
                (false, false, false),
                (true, true, false),
                (false, true, true),
                (true, false, true),
            ] {
                let fixture = fixture(&cx, partial_topology(), true, false).await;
                let fixture = if legacy {
                    without_source_membership(&cx, fixture)
                } else {
                    fixture
                };
                let damaged = damage(&cx, &fixture, GenerationComponentRole::Vector, missing);
                assert!(fixture.selected.open(&cx, DEFAULT_IMAGE_BYTES).is_err());
                let primary_calls = fixture.primary.calls.load(Ordering::SeqCst);
                let quality = fixture.quality.as_ref().unwrap();
                let quality_calls = quality.calls.load(Ordering::SeqCst);
                let mut options = if repair_graph {
                    let mut options = fixture.vector_options("completed", Some(61), Some(67));
                    options.repair_vectors.reuse_vectors = false;
                    options
                } else {
                    fixture.options("completed")
                };
                options.complete_quality = true;
                let mut loads = 0;
                let mut output = Vec::new();
                with_loader(&cx, &options, &mut output, |mode| {
                    loads += 1;
                    assert_eq!(mode, QueryMode::Full, "completion must load both producers");
                    Ok(fixture.models())
                })
                .await
                .unwrap();
                assert_eq!(loads, 1);
                assert_eq!(
                    fixture.primary.calls.load(Ordering::SeqCst),
                    primary_calls + 2
                );
                assert_eq!(quality.calls.load(Ordering::SeqCst), quality_calls + 2);
                let receipt = Receipt::read(&options.receipt).unwrap();
                let reopened = receipt.open(&cx, DEFAULT_IMAGE_BYTES).unwrap();
                assert_eq!(
                    reopened.topology(),
                    NativeGenerationTopology::FullProgressive
                );
                assert_eq!(receipt.schema, PROGRESSIVE_RECEIPT_SCHEMA);
                assert_eq!(receipt.quality_documents, None);
                assert_eq!(receipt.identity, fixture.selected.identity);
                assert_eq!(receipt.quality_identity, fixture.selected.quality_identity);
                assert_repair_source_and_selection(&cx, &fixture, &receipt, &reopened);
                let (primary_policy, quality_policy) =
                    vector_policies(&options, &fixture.selected).unwrap();
                assert_eq!(reopened.retrieval_configuration(), primary_policy);
                assert_eq!(reopened.quality_retrieval_configuration(), quality_policy);
                let hits = reopened
                    .search_progressive_with_quality(
                        &cx,
                        fixture.primary.as_ref(),
                        quality.as_ref(),
                        "garden",
                        2,
                    )
                    .unwrap()
                    .collect()
                    .await
                    .unwrap();
                let newly_covered = hits.iter().find(|hit| hit.doc_id == "garden").unwrap();
                assert!(newly_covered.fast_score.is_some());
                assert!(newly_covered.quality_score.is_some());
                let direct = reopened
                    .search_quality_text(&cx, quality.as_ref(), "garden", 2)
                    .await
                    .unwrap();
                assert_eq!(direct[0].doc_id, "garden");
                // The admitted old reader still owns its original sparse cohort.
                assert_eq!(
                    fixture.snapshot.partial_quality_document_ids(&cx).unwrap(),
                    ["retry"]
                );
                assert!(
                    fixture
                        .snapshot
                        .search_progressive_with_quality(
                            &cx,
                            fixture.primary.as_ref(),
                            quality.as_ref(),
                            "garden",
                            2,
                        )
                        .is_err()
                );
                if missing {
                    assert!(!damaged.exists());
                } else {
                    assert_eq!(fs::read(&damaged).unwrap(), b"damaged-component-evidence");
                }
                let report: serde_json::Value = serde_json::from_slice(&output).unwrap();
                assert_eq!(report["event"], "repaired");
                assert_eq!(report["publication"], "committed");
                assert_eq!(report["quality_completed"], true);
                assert_eq!(report["model_migrated"], false);
                assert_eq!(report["vectors_reused"], false);
            }
        });
    }

    #[test]
    fn partial_source_completion_requires_exact_source_and_explicit_topology_authorization() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            for topology in [
                NativeGenerationTopology::FastOnly,
                NativeGenerationTopology::QualityOnly,
                NativeGenerationTopology::FullProgressive,
            ] {
                let fixture = fixture(&cx, topology, false, false).await;
                let before = fs::read(fixture.selected.root.join("AUTHORITY")).unwrap();
                let mut options = fixture.options("not-partial");
                options.complete_quality = true;
                let mut loads = 0;
                assert!(
                    with_loader(&cx, &options, &mut Vec::new(), |_| {
                        loads += 1;
                        Ok(fixture.models())
                    })
                    .await
                    .is_err()
                );
                assert_eq!(loads, 0);
                assert!(!options.work.as_ref().unwrap().exists());
                assert!(!options.receipt.exists());
                assert_eq!(
                    fs::read(fixture.selected.root.join("AUTHORITY")).unwrap(),
                    before
                );
            }
            let fixture =
                without_source_membership(&cx, fixture(&cx, partial_topology(), true, false).await);
            damage(&cx, &fixture, GenerationComponentRole::Vector, true);
            let before = fs::read(fixture.selected.root.join("AUTHORITY")).unwrap();
            for case in [
                "no-flag",
                "source-budget",
                "image-budget",
                "forged-coverage",
                "cancelled",
                "damaged-source",
            ] {
                let mut options = fixture.options(case);
                options.complete_quality = case != "no-flag";
                match case {
                    "source-budget" => options.max_source_bytes = 1,
                    "image-budget" => options.max_image_bytes = 1,
                    "forged-coverage" => {
                        let mut selected = fixture.selected.clone();
                        selected.documents = 3;
                        selected.quality_documents = Some(2);
                        selected.validate().unwrap();
                        let path = fixture.parent.join("forged-input-coverage.json");
                        save_receipt(&selected, &path).unwrap();
                        options.from_receipt = Some(path);
                    }
                    "cancelled" => cx.set_cancel_requested(true),
                    "damaged-source" => {
                        damage(&cx, &fixture, GenerationComponentRole::Lexical, false);
                    }
                    _ => {}
                }
                let mut loads = 0;
                let error = with_loader(&cx, &options, &mut Vec::new(), |_| {
                    loads += 1;
                    Ok(fixture.models())
                })
                .await
                .unwrap_err();
                if case == "cancelled" {
                    assert!(matches!(
                        error.downcast_ref::<SearchError>(),
                        Some(SearchError::Cancelled { .. })
                    ));
                }
                if case == "forged-coverage" {
                    assert!(
                        error
                            .to_string()
                            .contains("the repair source differs from the selected document count"),
                        "{error}"
                    );
                    // Clearing only the forged receipt must pass source
                    // preflight. Stop at the loader before creating any work.
                    let mut control = fixture.options("valid-coverage-control");
                    control.complete_quality = true;
                    let mut control_loads = 0;
                    let refused = with_loader(&cx, &control, &mut Vec::new(), |_| {
                        control_loads += 1;
                        Err(bad("valid-coverage-control-loader-stop"))
                    })
                    .await
                    .unwrap_err();
                    assert_eq!(control_loads, 1);
                    assert!(
                        refused
                            .to_string()
                            .contains("valid-coverage-control-loader-stop")
                    );
                    assert!(!control.work.as_ref().unwrap().exists());
                    assert!(!control.receipt.exists());
                }
                cx.set_cancel_requested(false);
                assert_eq!(loads, 0, "case {case}");
                assert!(!options.work.as_ref().unwrap().exists(), "case {case}");
                assert!(!options.receipt.exists(), "case {case}");
                assert_eq!(
                    fs::read(fixture.selected.root.join("AUTHORITY")).unwrap(),
                    before
                );
            }
        });
    }

    #[test]
    fn source_repair_migrates_independent_producers_and_can_complete_partial_quality() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            use NativeGenerationTopology::{FastOnly, FullProgressive, QualityOnly};
            for graph in [false, true] {
                for (topology, change_primary, change_quality) in [
                    (FastOnly, true, false),
                    (QualityOnly, true, false),
                    (FullProgressive, false, false),
                    (FullProgressive, true, false),
                    (FullProgressive, false, true),
                    (FullProgressive, true, true),
                    (partial_topology(), true, true),
                ] {
                    let fixture = fixture(&cx, topology, true, false).await;
                    let damaged = damage(&cx, &fixture, GenerationComponentRole::Vector, false);
                    let primary = if change_primary {
                        Provider::replacement(topology == QualityOnly, "replacement-primary", false)
                    } else {
                        Arc::clone(&fixture.primary)
                    };
                    let quality = fixture.quality.as_ref().map(|previous| {
                        if change_quality {
                            Provider::replacement(true, "replacement-quality", false)
                        } else {
                            Arc::clone(previous)
                        }
                    });
                    let primary_calls = primary.calls.load(Ordering::SeqCst);
                    let quality_calls = quality
                        .as_ref()
                        .map(|model| model.calls.load(Ordering::SeqCst));
                    let mut options = if graph {
                        let mut options = fixture.vector_options(
                            "migrated",
                            Some(71),
                            quality.as_ref().map(|_| 73),
                        );
                        options.repair_vectors.reuse_vectors = false;
                        options
                    } else {
                        fixture.options("migrated")
                    };
                    options.migrate_model = true;
                    options.complete_quality =
                        matches!(topology, NativeGenerationTopology::PartialQuality { .. });
                    let mut output = Vec::new();
                    with_loader(&cx, &options, &mut output, |mode| {
                        assert_eq!(
                            mode,
                            if quality.is_some() {
                                QueryMode::Full
                            } else if topology == QualityOnly {
                                QueryMode::Quality
                            } else {
                                QueryMode::Fast
                            }
                        );
                        Ok(Models {
                            fast: primary.clone(),
                            quality: quality
                                .as_ref()
                                .map(|model| model.clone() as Arc<dyn Embedder>),
                        })
                    })
                    .await
                    .unwrap();
                    assert_eq!(primary.calls.load(Ordering::SeqCst), primary_calls + 2);
                    if let Some(quality) = &quality {
                        assert_eq!(
                            quality.calls.load(Ordering::SeqCst),
                            quality_calls.unwrap() + 2
                        );
                    }
                    let receipt = Receipt::read(&options.receipt).unwrap();
                    let reopened = receipt.open(&cx, DEFAULT_IMAGE_BYTES).unwrap();
                    assert_repair_source_and_selection(&cx, &fixture, &receipt, &reopened);
                    assert_eq!(
                        receipt.identity == fixture.selected.identity,
                        !change_primary
                    );
                    assert_eq!(
                        receipt.quality_identity == fixture.selected.quality_identity,
                        !change_quality
                    );
                    assert_eq!(
                        receipt.identity.identity.producer,
                        primary.identity.producer
                    );
                    assert_eq!(receipt.identity.identity.space, primary.identity.space);
                    assert_eq!(
                        receipt.identity.identity.input,
                        fixture.selected.identity.identity.input
                    );
                    assert_eq!(
                        receipt.identity.identity.storage,
                        fixture.selected.identity.identity.storage
                    );
                    if let Some(model) = &quality {
                        let actual = &receipt.quality_identity.as_ref().unwrap().identity;
                        let previous =
                            &fixture.selected.quality_identity.as_ref().unwrap().identity;
                        assert_eq!(actual.producer, model.identity.producer);
                        assert_eq!(actual.space, model.identity.space);
                        assert_eq!(actual.input, previous.input);
                        assert_eq!(actual.storage, previous.storage);
                    }
                    let (primary_policy, quality_policy) =
                        vector_policies(&options, &fixture.selected).unwrap();
                    assert_eq!(reopened.retrieval_configuration(), primary_policy);
                    assert_eq!(reopened.quality_retrieval_configuration(), quality_policy);
                    if let Some(quality) = &quality {
                        assert_eq!(reopened.topology(), FullProgressive);
                        let hits = reopened
                            .search_progressive_with_quality(
                                &cx,
                                primary.as_ref(),
                                quality.as_ref(),
                                "garden",
                                2,
                            )
                            .unwrap()
                            .collect()
                            .await
                            .unwrap();
                        assert!(
                            hits.iter()
                                .find(|hit| hit.doc_id == "garden")
                                .unwrap()
                                .quality_score
                                .is_some()
                        );
                        if change_quality {
                            assert!(
                                reopened
                                    .search_quality_text(
                                        &cx,
                                        fixture.quality.as_ref().unwrap().as_ref(),
                                        "garden",
                                        2
                                    )
                                    .await
                                    .is_err()
                            );
                        }
                    } else {
                        assert_eq!(reopened.topology(), topology);
                        let hits = reopened
                            .search_text(&cx, primary.as_ref(), "garden", 2)
                            .await
                            .unwrap();
                        assert_eq!(hits[0].doc_id, "garden");
                    }
                    if change_primary {
                        assert!(
                            reopened
                                .search_text(&cx, fixture.primary.as_ref(), "garden", 2)
                                .await
                                .is_err()
                        );
                    }
                    assert_eq!(fs::read(&damaged).unwrap(), b"damaged-component-evidence");
                    let report: serde_json::Value = serde_json::from_slice(&output).unwrap();
                    assert_eq!(report["event"], "repaired");
                    assert_eq!(report["model_migrated"], change_primary || change_quality);
                    assert_eq!(report["quality_completed"], options.complete_quality);
                    assert_eq!(report["vectors_reused"], false);
                }
            }
        });
    }

    #[test]
    fn source_completion_and_migration_refuse_wrong_input_drift_failure_and_cancellation() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            for complete_quality in [false, true] {
                let fixture = fixture(
                    &cx,
                    if complete_quality {
                        partial_topology()
                    } else {
                        NativeGenerationTopology::FullProgressive
                    },
                    true,
                    false,
                )
                .await;
                let damaged = damage(&cx, &fixture, GenerationComponentRole::Vector, true);
                let before = fs::read(fixture.selected.root.join("AUTHORITY")).unwrap();
                for case in [
                    "unauthorized-primary",
                    "unauthorized-quality",
                    "changed-primary-input",
                    "changed-quality-input",
                    "missing-quality",
                    "load-cancel",
                    "inference-error",
                    "inference-cancel",
                    "drift",
                ] {
                    let primary = Provider::replacement(
                        false,
                        "repair-new-primary",
                        case == "changed-primary-input",
                    );
                    let quality = Provider::replacement(
                        true,
                        "repair-new-quality",
                        case == "changed-quality-input",
                    );
                    match case {
                        "inference-error" => quality.fault.store(1, Ordering::SeqCst),
                        "inference-cancel" => quality.fault.store(2, Ordering::SeqCst),
                        "drift" => quality.fault.store(3, Ordering::SeqCst),
                        _ => {}
                    }
                    let mut options = fixture.options(case);
                    options.complete_quality = complete_quality;
                    options.migrate_model = !case.starts_with("unauthorized-");
                    let error = with_loader(&cx, &options, &mut Vec::new(), |mode| {
                        assert_eq!(mode, QueryMode::Full);
                        if case == "load-cancel" {
                            cx.set_cancel_requested(true);
                            return Err(bad("loader failure must not hide cancellation"));
                        }
                        Ok(Models {
                            fast: if case == "unauthorized-quality" {
                                fixture.primary.clone()
                            } else {
                                primary.clone()
                            },
                            quality: if case == "missing-quality" {
                                None
                            } else if case == "unauthorized-primary" {
                                Some(fixture.quality.as_ref().unwrap().clone())
                            } else {
                                Some(quality.clone())
                            },
                        })
                    })
                    .await
                    .unwrap_err();
                    if matches!(case, "load-cancel" | "inference-cancel") {
                        assert!(matches!(
                            error.downcast_ref::<SearchError>(),
                            Some(SearchError::Cancelled { .. })
                        ));
                    }
                    cx.set_cancel_requested(false);
                    if matches!(
                        case,
                        "unauthorized-primary"
                            | "unauthorized-quality"
                            | "changed-primary-input"
                            | "changed-quality-input"
                            | "missing-quality"
                            | "load-cancel"
                    ) {
                        assert_eq!(primary.calls.load(Ordering::SeqCst), 0, "case {case}");
                        assert_eq!(quality.calls.load(Ordering::SeqCst), 0, "case {case}");
                        assert!(!options.work.as_ref().unwrap().exists(), "case {case}");
                    }
                    assert!(!options.receipt.exists(), "case {case}");
                    assert!(!damaged.exists());
                    assert_eq!(
                        fs::read(fixture.selected.root.join("AUTHORITY")).unwrap(),
                        before
                    );
                }
            }
        });
    }

    #[test]
    fn partial_source_repairs_cannot_replace_a_concurrent_publication() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            for (complete_quality, migrate_model) in
                [(false, false), (false, true), (true, false), (true, true)]
            {
                let fixture = fixture(&cx, partial_topology(), true, false).await;
                let winner = NativeIndexBuilder::new(
                    fixture.parent.join("completion-winner-work"),
                    new_generation(2).unwrap(),
                    fixture.primary.clone(),
                )
                .unwrap()
                .with_fast_storage(NativeBuildPrecision::F16, NativeBuildRetrieval::Exact)
                .with_quality_embedder(fixture.quality.as_ref().unwrap().clone())
                .unwrap()
                .with_quality_storage(NativeBuildPrecision::F16, NativeBuildRetrieval::Exact)
                .unwrap()
                .add_documents(
                    fixture
                        .snapshot
                        .source_documents(&cx, MAX_INPUT_BYTES)
                        .unwrap(),
                )
                .build_partial_quality_generation(
                    &cx,
                    CommitRange { low: 4, high: 10 },
                    ["retry".to_owned()],
                    DEFAULT_IMAGE_BYTES,
                )
                .await
                .unwrap();
                let damaged = damage(&cx, &fixture, GenerationComponentRole::Vector, true);
                let root = admit_root(&fixture.selected.root).unwrap();
                let original_pair = fixture.snapshot.retained_snapshot().authority_pair();
                let mut options = fixture.options("stale-completion");
                options.complete_quality = complete_quality;
                options.migrate_model = migrate_model;
                let primary = if migrate_model {
                    Provider::replacement(false, "concurrent-primary", false)
                } else {
                    Arc::clone(&fixture.primary)
                };
                let quality = if migrate_model {
                    Provider::replacement(true, "concurrent-quality", false)
                } else {
                    Arc::clone(fixture.quality.as_ref().unwrap())
                };
                let mut winning_receipt = None;
                let error = with_loader(&cx, &options, &mut Vec::new(), |mode| {
                    assert_eq!(mode, QueryMode::Full);
                    let published = stage_and_publish(
                        &cx,
                        &root,
                        &fixture.selected.root,
                        &fixture.parent.join("completion-winner.json"),
                        &winner,
                        Some(&fixture.snapshot),
                        PublicationOptions::unscoped(DEFAULT_IMAGE_BYTES),
                    )?;
                    winning_receipt = Some(published.receipt);
                    Ok(Models {
                        fast: primary.clone(),
                        quality: Some(quality.clone()),
                    })
                })
                .await
                .unwrap_err();
                let failure = error.downcast_ref::<PublicationFailure>().unwrap();
                assert_eq!(failure.0["publication"], "not_committed");
                let winner = winning_receipt.unwrap();
                let reopened = winner.open(&cx, DEFAULT_IMAGE_BYTES).unwrap();
                assert_eq!(reopened.topology(), partial_topology());
                assert_eq!(reopened.metadata().commit_range.high, 10);
                assert_eq!(
                    reopened.partial_quality_document_ids(&cx).unwrap(),
                    ["retry"]
                );
                let losing_receipt = Receipt::read(&options.receipt).unwrap();
                let attempt = losing_receipt.recovery_attempt().unwrap();
                assert_eq!(attempt.expected, original_pair);
                assert_ne!(attempt.candidate, winner.authority().unwrap());
                assert!(losing_receipt.open(&cx, DEFAULT_IMAGE_BYTES).is_err());
                assert!(!damaged.exists());
                let mut retry = fixture.options("stale-completion-retry");
                retry.complete_quality = complete_quality;
                retry.migrate_model = migrate_model;
                let mut loads = 0;
                assert!(
                    with_loader(&cx, &retry, &mut Vec::new(), |_| {
                        loads += 1;
                        Ok(Models {
                            fast: primary.clone(),
                            quality: Some(quality.clone()),
                        })
                    })
                    .await
                    .is_err()
                );
                assert_eq!(loads, 0);
                assert!(!retry.receipt.exists());
            }
        });
    }

    #[test]
    fn partial_vector_repair_preserves_sparse_quality_bits_without_models_or_source_export() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            for (primary_seed, quality_seed, missing, legacy) in [
                (Some(41), Some(43), false, false),
                (None, None, true, false),
                (Some(41), Some(43), true, true),
                (None, None, false, true),
            ] {
                let fixture = fixture(&cx, partial_topology(), true, false).await;
                let fixture = if legacy {
                    without_source_membership(&cx, fixture)
                } else {
                    fixture
                };
                let original = partial_cohort(&cx, &fixture.selected, &fixture.snapshot);
                let lexical = fixture
                    .snapshot
                    .retained_snapshot()
                    .closure()
                    .bytes(GenerationComponentRole::Lexical)
                    .unwrap();
                let source_documents = serde_json::to_value(
                    fixture
                        .snapshot
                        .source_documents(&cx, MAX_INPUT_BYTES)
                        .unwrap(),
                )
                .unwrap();
                let damaged = damage(&cx, &fixture, GenerationComponentRole::Ann, missing);
                assert!(fixture.selected.open(&cx, DEFAULT_IMAGE_BYTES).is_err());
                let root = admit_root(&fixture.selected.root).unwrap();
                let source = fixture
                    .selected
                    .open_recovery_vectors_on_root(&cx, &root, DEFAULT_IMAGE_BYTES)
                    .unwrap();
                assert_eq!(source.source().topology(), partial_topology());
                // Healthy vector membership authorizes this path. Ordinary
                // complete-coverage source and vector admission must still
                // refuse the sparse cohort; partial source admission is explicit.
                assert!(
                    NativeGenerationSource::admit(
                        &cx,
                        Arc::clone(source.retained_vector_source().source()),
                        source.source().binding(),
                        source.source().quality_binding(),
                        EmbedderTierTag::Fast,
                        DEFAULT_IMAGE_BYTES,
                    )
                    .is_err()
                );
                assert!(
                    NativeGenerationVectorSource::admit(
                        &cx,
                        Arc::clone(source.retained_vector_source()),
                        source.source().binding(),
                        source.source().quality_binding(),
                        EmbedderTierTag::Fast,
                        DEFAULT_IMAGE_BYTES,
                    )
                    .is_err()
                );

                let primary_calls = fixture.primary.calls.load(Ordering::SeqCst);
                let quality = fixture.quality.as_ref().unwrap();
                let quality_calls = quality.calls.load(Ordering::SeqCst);
                let mut options =
                    fixture.vector_options("partial-repaired", primary_seed, quality_seed);
                options.max_source_bytes = 0;
                let mut loads = 0;
                let mut output = Vec::new();
                with_loader(&cx, &options, &mut output, |_| {
                    loads += 1;
                    Err(bad("partial vector repair must not load a model"))
                })
                .await
                .unwrap();
                assert_eq!(loads, 0);
                assert_eq!(fixture.primary.calls.load(Ordering::SeqCst), primary_calls);
                assert_eq!(quality.calls.load(Ordering::SeqCst), quality_calls);

                let receipt = Receipt::read(&options.receipt).unwrap();
                let reopened = receipt.open(&cx, DEFAULT_IMAGE_BYTES).unwrap();
                assert_eq!(reopened.topology(), partial_topology());
                assert_eq!(
                    reopened
                        .metadata()
                        .metadata
                        .get("native_quality_document_ids_v1")
                        .map(String::as_str),
                    Some("[\"retry\"]"),
                    "retained-vector repair upgrades legacy source membership proof"
                );
                assert_eq!(receipt.quality_documents, Some(1));
                assert_eq!(receipt.identity, fixture.selected.identity);
                assert_eq!(receipt.quality_identity, fixture.selected.quality_identity);
                assert_eq!(
                    receipt.generation.sequence,
                    fixture.selected.generation.sequence + 1
                );
                let repaired = partial_cohort(&cx, &receipt, &reopened);
                for (old, new) in [
                    (original.fast(), repaired.fast()),
                    (original.quality(), repaired.quality()),
                ] {
                    assert_eq!(
                        old.identity_binding().frozen_identity(),
                        new.identity_binding().frozen_identity()
                    );
                    assert_eq!(old.record_count(), new.record_count());
                    for physical in 0..old.record_count() {
                        let old = old.row(physical).unwrap();
                        let new = new.row(physical).unwrap();
                        assert_eq!(old.doc_id(), new.doc_id());
                        assert_eq!(old.flags(), new.flags());
                        assert_eq!(old.vector_bytes(), new.vector_bytes());
                    }
                }
                assert_eq!(repaired.quality().row(0).unwrap().doc_id(), "retry");
                assert_eq!(repaired.quality_receipt().live_document_count, 1);
                assert_eq!(
                    reopened
                        .retained_snapshot()
                        .closure()
                        .bytes(GenerationComponentRole::Lexical)
                        .unwrap(),
                    lexical
                );
                assert_eq!(
                    serde_json::to_value(reopened.source_documents(&cx, MAX_INPUT_BYTES).unwrap())
                        .unwrap(),
                    source_documents
                );
                assert_eq!(
                    reopened.metadata().commit_range,
                    fixture.snapshot.metadata().commit_range
                );
                let manifest = reopened.retained_snapshot().manifest();
                let previous = fixture.snapshot.retained_snapshot().manifest();
                assert_eq!(
                    manifest.predecessor(),
                    Some(fixture.selected.authority().unwrap())
                );
                assert_eq!(
                    manifest.document_set_sha256(),
                    previous.document_set_sha256()
                );
                assert_eq!(
                    manifest.source_checkpoint_sha256(),
                    previous.source_checkpoint_sha256()
                );
                assert_ne!(manifest.components().ann, previous.components().ann);
                assert_eq!(manifest.components().ann.is_some(), primary_seed.is_some());
                let (primary, quality_policy) =
                    vector_policies(&options, &fixture.selected).unwrap();
                assert_eq!(reopened.retrieval_configuration(), primary);
                assert_eq!(reopened.quality_retrieval_configuration(), quality_policy);
                if missing {
                    assert!(!damaged.exists());
                } else {
                    assert_eq!(fs::read(&damaged).unwrap(), b"damaged-component-evidence");
                }
                for retained in [fixture.snapshot.as_ref(), &reopened] {
                    let hits = retained
                        .search_progressive_with_partial_quality(
                            &cx,
                            fixture.primary.as_ref(),
                            quality.as_ref(),
                            "retry",
                            2,
                        )
                        .unwrap()
                        .collect()
                        .await
                        .unwrap();
                    assert_eq!(hits.len(), 2);
                    assert!(
                        hits.iter()
                            .find(|hit| hit.doc_id == "retry")
                            .unwrap()
                            .quality_score
                            .is_some()
                    );
                    let uncovered = hits.iter().find(|hit| hit.doc_id == "garden").unwrap();
                    assert!(uncovered.fast_score.is_some());
                    assert!(uncovered.quality_score.is_none());
                    assert!(
                        retained
                            .search_progressive_with_quality(
                                &cx,
                                fixture.primary.as_ref(),
                                quality.as_ref(),
                                "retry",
                                2,
                            )
                            .is_err()
                    );
                }
                let report: serde_json::Value = serde_json::from_slice(&output).unwrap();
                assert_eq!(report["source"], "authenticated_retained_vectors");
                assert_eq!(report["vectors_reused"], true);
                assert_eq!(report["selection"]["quality_documents"], 1);
            }
        });
    }

    #[test]
    fn partial_vector_repair_refuses_source_only_forged_coverage_and_unhealthy_vectors() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let fixture =
                without_source_membership(&cx, fixture(&cx, partial_topology(), true, false).await);
            let graph = damage(&cx, &fixture, GenerationComponentRole::Ann, false);
            let before = fs::read(fixture.selected.root.join("AUTHORITY")).unwrap();
            for case in [
                "repeated-seed",
                "source-only",
                "complete-receipt",
                "foreign-quality",
                "budget",
                "cancelled",
                "damaged-vector",
            ] {
                let mut options = fixture.vector_options(case, Some(47), Some(53));
                match case {
                    "repeated-seed" => {
                        options.repair_vectors.primary_seed = Some(17);
                        options.repair_vectors.quality_seed = Some(17);
                    }
                    "source-only" => options.repair_vectors.reuse_vectors = false,
                    "complete-receipt" | "foreign-quality" => {
                        let mut receipt = fixture.selected.clone();
                        if case == "complete-receipt" {
                            receipt.schema = PROGRESSIVE_RECEIPT_SCHEMA.to_owned();
                            receipt.quality_documents = None;
                        } else {
                            let mut identity =
                                receipt.quality_identity.as_ref().unwrap().identity.clone();
                            identity
                                .producer
                                .implementation_revision
                                .push_str("-foreign");
                            receipt.quality_identity = Some(identity.freeze().unwrap());
                        }
                        receipt.validate().unwrap();
                        let path = fixture.parent.join(format!("wrong-{case}.json"));
                        save_receipt(&receipt, &path).unwrap();
                        options.from_receipt = Some(path);
                    }
                    "budget" => options.max_image_bytes = 1,
                    "cancelled" => cx.set_cancel_requested(true),
                    "damaged-vector" => {
                        damage(&cx, &fixture, GenerationComponentRole::Vector, false);
                    }
                    _ => unreachable!(),
                }
                let mut loads = 0;
                let error = with_loader(&cx, &options, &mut Vec::new(), |_| {
                    loads += 1;
                    Err(bad("partial repair must not fall back to models"))
                })
                .await
                .unwrap_err();
                if case == "cancelled" {
                    assert!(matches!(
                        error.downcast_ref::<SearchError>(),
                        Some(SearchError::Cancelled { .. })
                    ));
                }
                cx.set_cancel_requested(false);
                assert_eq!(loads, 0, "case {case}");
                if case != "repeated-seed" {
                    assert!(!options.work.as_ref().unwrap().exists(), "case {case}");
                }
                assert!(!options.receipt.exists(), "case {case}");
                assert_eq!(
                    fs::read(fixture.selected.root.join("AUTHORITY")).unwrap(),
                    before
                );
                assert_eq!(fs::read(&graph).unwrap(), b"damaged-component-evidence");
            }
            let complete =
                self::fixture(&cx, NativeGenerationTopology::FullProgressive, true, false).await;
            let root = admit_root(&complete.selected.root).unwrap();
            let source = complete
                .selected
                .open_recovery_vectors_on_root(&cx, &root, DEFAULT_IMAGE_BYTES)
                .unwrap();
            assert!(
                NativeGenerationVectorSource::admit_partial_quality(
                    &cx,
                    Arc::clone(source.retained_vector_source()),
                    source.source().binding(),
                    source.source().quality_binding().unwrap(),
                    DEFAULT_IMAGE_BYTES,
                )
                .is_err()
            );
        });
    }

    #[test]
    fn retained_vector_failures_never_fallback_to_models_or_publish_partial_repairs() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let fixture = fixture(&cx, NativeGenerationTopology::FastOnly, true, false).await;
            let graph = damage(&cx, &fixture, GenerationComponentRole::Ann, false);
            let before = fs::read(fixture.selected.root.join("AUTHORITY")).unwrap();
            for case in [
                "repeated-seed",
                "quality-seed",
                "budget",
                "cancelled",
                "damaged-vector",
            ] {
                let mut options = fixture.vector_options(
                    case,
                    Some(if case == "repeated-seed" { 17 } else { 41 }),
                    None,
                );
                match case {
                    "quality-seed" => options.repair_vectors.quality_seed = Some(43),
                    "budget" => options.max_image_bytes = 1,
                    "cancelled" => cx.set_cancel_requested(true),
                    "damaged-vector" => {
                        damage(&cx, &fixture, GenerationComponentRole::Vector, false);
                    }
                    _ => {}
                }
                let mut loads = 0;
                let error = with_loader(&cx, &options, &mut Vec::new(), |_| {
                    loads += 1;
                    Err(bad(
                        "retained-vector repair must never fall back to inference",
                    ))
                })
                .await
                .unwrap_err();
                if case == "cancelled" {
                    assert!(matches!(
                        error.downcast_ref::<SearchError>(),
                        Some(SearchError::Cancelled { .. })
                    ));
                }
                cx.set_cancel_requested(false);
                assert_eq!(loads, 0, "case {case}");
                assert!(!options.receipt.exists(), "case {case}");
                if case != "repeated-seed" {
                    assert!(!options.work.as_ref().unwrap().exists(), "case {case}");
                }
                assert_eq!(
                    fs::read(fixture.selected.root.join("AUTHORITY")).unwrap(),
                    before
                );
                assert_eq!(fs::read(&graph).unwrap(), b"damaged-component-evidence");
            }
        });
    }

    #[test]
    fn retained_vector_publication_keeps_its_original_physical_parent_after_another_repair_wins() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            for topology in [NativeGenerationTopology::FastOnly, partial_topology()] {
                let fixture = fixture(&cx, topology, true, false).await;
                damage(&cx, &fixture, GenerationComponentRole::Ann, false);
                let root = admit_root(&fixture.selected.root).unwrap();
                let source = fixture
                    .selected
                    .open_recovery_vectors_on_root(&cx, &root, DEFAULT_IMAGE_BYTES)
                    .unwrap();
                let original_pair = source.source().retained_source().authority_pair();
                let quality_policy = source
                    .source()
                    .quality_binding()
                    .map(|_| NativeBuildRetrieval::Exact);
                let build = |label: &str| {
                    source
                        .rebuild(
                            &cx,
                            fixture.parent.join(label),
                            new_generation(2).unwrap(),
                            NativeBuildRetrieval::Exact,
                            quality_policy,
                            DEFAULT_IMAGE_BYTES,
                        )
                        .unwrap()
                };
                let stale = build("stale-vector-work");
                if matches!(topology, NativeGenerationTopology::PartialQuality { .. }) {
                    // Either authenticated source metadata or retained vector
                    // ownership can prove the exact subset before publication.
                    // The reuse flag does not substitute for that proof.
                    let primary_calls = fixture.primary.calls.load(Ordering::SeqCst);
                    let quality = fixture.quality.as_ref().unwrap();
                    let quality_calls = quality.calls.load(Ordering::SeqCst);
                    prepare_repair(
                        &cx,
                        source.source(),
                        &stale,
                        DEFAULT_IMAGE_BYTES,
                        NativeBuildRetrieval::Exact,
                        quality_policy,
                        false,
                    )
                    .unwrap();
                    assert_eq!(fixture.primary.calls.load(Ordering::SeqCst), primary_calls);
                    assert_eq!(quality.calls.load(Ordering::SeqCst), quality_calls);
                    let substituted = NativeIndexBuilder::new(
                        fixture.parent.join("wrong-subset-work"),
                        new_generation(2).unwrap(),
                        fixture.primary.clone(),
                    )
                    .unwrap()
                    .with_fast_storage(NativeBuildPrecision::F16, NativeBuildRetrieval::Exact)
                    .with_quality_embedder(quality.clone())
                    .unwrap()
                    .with_quality_storage(NativeBuildPrecision::F16, NativeBuildRetrieval::Exact)
                    .unwrap()
                    .add_documents(
                        fixture
                            .snapshot
                            .source_documents(&cx, MAX_INPUT_BYTES)
                            .unwrap(),
                    )
                    .build_partial_quality_generation(
                        &cx,
                        fixture.snapshot.metadata().commit_range.clone(),
                        ["garden".to_owned()],
                        DEFAULT_IMAGE_BYTES,
                    )
                    .await
                    .unwrap();
                    assert_eq!(
                        substituted.metadata().vector_artifacts[1].vector_count,
                        stale.metadata().vector_artifacts[1].vector_count
                    );
                    let result = prepare_repair(
                        &cx,
                        source.source(),
                        &substituted,
                        DEFAULT_IMAGE_BYTES,
                        NativeBuildRetrieval::Exact,
                        quality_policy,
                        false,
                    );
                    assert!(matches!(
                        result,
                        Err(error) if error.to_string().contains("exact authenticated quality subset")
                    ));
                }
                let stale_prepared = prepare_repair(
                    &cx,
                    source.source(),
                    &stale,
                    DEFAULT_IMAGE_BYTES,
                    NativeBuildRetrieval::Exact,
                    quality_policy,
                    true,
                )
                .unwrap();
                let winner = build("winning-vector-work");
                let winning_prepared = prepare_repair(
                    &cx,
                    source.source(),
                    &winner,
                    DEFAULT_IMAGE_BYTES,
                    NativeBuildRetrieval::Exact,
                    quality_policy,
                    true,
                )
                .unwrap();
                let published = stage_prepared_and_publish(
                    &cx,
                    &root,
                    &fixture.selected.root,
                    &fixture.parent.join("winning-vector.json"),
                    &winner,
                    winning_prepared,
                    PublicationOptions::unscoped(DEFAULT_IMAGE_BYTES),
                )
                .unwrap();
                let selected = fs::read(fixture.selected.root.join("AUTHORITY")).unwrap();
                let stale_receipt = fixture.parent.join("stale-vector.json");
                let result = stage_prepared_and_publish(
                    &cx,
                    &root,
                    &fixture.selected.root,
                    &stale_receipt,
                    &stale,
                    stale_prepared,
                    PublicationOptions::unscoped(DEFAULT_IMAGE_BYTES),
                );
                let Err(error) = result else {
                    panic!("stale vector repair must not replace the winning selection");
                };
                assert_eq!(
                    error.downcast_ref::<PublicationFailure>().unwrap().0["publication"],
                    "not_committed"
                );
                assert_eq!(
                    Receipt::read(&stale_receipt)
                        .unwrap()
                        .recovery_attempt()
                        .unwrap()
                        .expected,
                    original_pair
                );
                assert_eq!(
                    fs::read(fixture.selected.root.join("AUTHORITY")).unwrap(),
                    selected
                );
                published.receipt.open(&cx, DEFAULT_IMAGE_BYTES).unwrap();
                let options = fixture.vector_options("stale-vector-retry", None, None);
                let mut loads = 0;
                assert!(
                    with_loader(&cx, &options, &mut Vec::new(), |_| {
                        loads += 1;
                        Err(bad("no loader on a stale vector receipt"))
                    })
                    .await
                    .is_err()
                );
                assert_eq!(loads, 0);
                assert!(!options.work.as_ref().unwrap().exists());
            }
        });
    }

    #[test]
    fn vector_repair_output_failure_preserves_committed_recovery_without_loading_models() {
        struct BrokenOutput;
        impl Write for BrokenOutput {
            fn write(&mut self, _: &[u8]) -> io::Result<usize> {
                Err(io::Error::other("injected vector repair output failure"))
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let fixture = fixture(&cx, NativeGenerationTopology::QualityOnly, true, false).await;
            damage(&cx, &fixture, GenerationComponentRole::Ann, true);
            let options = fixture.vector_options("vector-output-loss", Some(47), None);
            let mut loads = 0;
            let error = with_loader(&cx, &options, &mut BrokenOutput, |_| {
                loads += 1;
                Err(bad("vector repair must not load models"))
            })
            .await
            .unwrap_err();
            assert_eq!(loads, 0);
            let failure = error.downcast_ref::<PublicationFailure>().unwrap();
            assert_eq!(failure.0["publication"], "committed");
            assert_eq!(failure.0["serving"], "activated");
            let receipt = Receipt::read(&options.receipt).unwrap();
            receipt.open(&cx, DEFAULT_IMAGE_BYTES).unwrap();
            let before = fs::read(receipt.root.join("AUTHORITY")).unwrap();
            let calls = fixture.primary.calls.load(Ordering::SeqCst);
            let mut recovery = Options::parse(
                ["authority-recover", "--receipt", "placeholder.json"].map(str::to_owned),
            )
            .unwrap()
            .unwrap();
            recovery.receipt = options.receipt;
            let mut output = Vec::new();
            recover(&cx, &recovery, &mut output).unwrap();
            let report: serde_json::Value = serde_json::from_slice(&output).unwrap();
            assert_eq!(report["publication"], "committed");
            assert_eq!(report["serving"], "activated");
            assert_eq!(fixture.primary.calls.load(Ordering::SeqCst), calls);
            assert_eq!(fs::read(receipt.root.join("AUTHORITY")).unwrap(), before);
        });
    }

    #[test]
    fn lost_success_response_keeps_committed_repair_receipt_recoverable_without_models() {
        struct BrokenOutput;
        impl Write for BrokenOutput {
            fn write(&mut self, _: &[u8]) -> io::Result<usize> {
                Err(io::Error::other("injected output failure"))
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let fixture = fixture(&cx, NativeGenerationTopology::QualityOnly, true, false).await;
            damage(&cx, &fixture, GenerationComponentRole::Ann, true);
            let options = fixture.options("lost-output");
            let error = with_loader(&cx, &options, &mut BrokenOutput, |_| Ok(fixture.models()))
                .await
                .unwrap_err();
            let failure = error.downcast_ref::<PublicationFailure>().unwrap();
            assert_eq!(failure.0["publication"], "committed");
            assert_eq!(failure.0["serving"], "activated");
            let receipt = Receipt::read(&options.receipt).unwrap();
            receipt.open(&cx, DEFAULT_IMAGE_BYTES).unwrap();
            let authority = fs::read(receipt.root.join("AUTHORITY")).unwrap();
            let calls = fixture.primary.calls.load(Ordering::SeqCst);
            let mut recovery = Options::parse(
                ["authority-recover", "--receipt", "placeholder.json"].map(str::to_owned),
            )
            .unwrap()
            .unwrap();
            recovery.receipt = options.receipt;
            let mut output = Vec::new();
            recover(&cx, &recovery, &mut output).unwrap();
            let report: serde_json::Value = serde_json::from_slice(&output).unwrap();
            assert_eq!(report["publication"], "committed");
            assert_eq!(report["serving"], "activated");
            assert_eq!(fixture.primary.calls.load(Ordering::SeqCst), calls);
            assert_eq!(fs::read(receipt.root.join("AUTHORITY")).unwrap(), authority);
        });
    }
}
