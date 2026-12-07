use super::*;
use asupersync::test_utils::run_test_with_cx;
use frankensearch_core::generation::{
    ArtifactGenerationIdentityV1, EmbeddingIdentityBundleV1, QuantizationFormat,
};
use frankensearch_index::{Quantization, VectorIndex};
use std::fs;

use crate::cache::SentinelFileDetector;

fn binding(name: &str, dimension: u32, sequence: u64, nonce: u8) -> FsviV2IdentityBinding {
    let mut identity = EmbeddingIdentityBundleV1::explicit_test_model(name, dimension);
    "fsvi-v2".clone_into(&mut identity.storage.format);
    "little-endian".clone_into(&mut identity.storage.endianness);
    identity.storage.quantization = QuantizationFormat::F32;
    FsviV2IdentityBinding::new(
        ArtifactGenerationIdentityV1::new(sequence, [nonce; 16]).unwrap(),
        identity.freeze().unwrap(),
    )
    .unwrap()
}

fn write(path: &Path, binding: &FsviV2IdentityBinding, ids: &[&str], coordinate: usize) {
    // Replace only this test's own pathname. All previously admitted owners
    // continue serving their independent immutable images.
    let staging = path.with_extension("staging");
    let mut writer = VectorIndex::create_v2(&staging, binding.clone()).unwrap();
    for id in ids {
        let mut values = vec![0.0; binding.dimension()];
        values[coordinate] = 1.0;
        writer.write_record(id, &values).unwrap();
    }
    writer.finish().unwrap();
    fs::rename(staging, path).unwrap();
}

fn cache(
    cx: &Cx,
    directory: &Path,
    fast: &FsviV2IdentityBinding,
    quality: Option<&FsviV2IdentityBinding>,
) -> IndexCache {
    let mut paths = TwoTierIndexPaths::new(directory.join("fast.fsvi"));
    if quality.is_some() {
        paths = paths.with_quality_index(directory.join("quality.fsvi"));
    }
    IndexCache::open_admitted_v2_with_paths(
        cx,
        paths,
        directory,
        TwoTierConfig::default(),
        fast,
        quality,
        Box::new(SentinelFileDetector::new()),
    )
    .unwrap()
}

fn open(
    cache: &IndexCache,
    fast: &FsviV2IdentityBinding,
    quality: Option<&FsviV2IdentityBinding>,
) -> TwoTierIndex {
    open_exact(
        &cache.index_paths().unwrap(),
        cache.config.clone(),
        fast,
        quality,
    )
    .unwrap()
}

#[derive(Clone, Copy, Debug)]
enum LegacyContent {
    Empty,
    Main,
    Tombstoned,
    Wal,
}

fn legacy_cache(directory: &Path, quality: bool, content: LegacyContent) -> IndexCache {
    for (is_quality, filename, name, dimension) in [
        (false, "fast.fsvi", "fast", 2),
        (true, "quality.fsvi", "quality", 3),
    ] {
        let path = directory.join(filename);
        let mut writer = VectorIndex::create_with_revision(
            &path,
            name,
            "legacy-revision",
            dimension,
            Quantization::F32,
        )
        .unwrap();
        let mut vector = vec![0.0; dimension];
        vector[0] = 1.0;
        if is_quality == quality
            && matches!(content, LegacyContent::Main | LegacyContent::Tombstoned)
        {
            writer.write_record("legacy", &vector).unwrap();
        }
        writer.finish().unwrap();
        if is_quality == quality {
            match content {
                LegacyContent::Tombstoned => {
                    let mut index = VectorIndex::open(&path).unwrap();
                    assert!(index.soft_delete("legacy").unwrap());
                    assert_eq!(index.record_count(), 1);
                    assert_eq!(index.live_count(), 0);
                }
                LegacyContent::Wal => {
                    let mut index = VectorIndex::open(&path).unwrap();
                    index.append("legacy", &vector).unwrap();
                    assert_eq!(index.record_count(), 0);
                    assert_eq!(index.wal_record_count(), 1);
                }
                LegacyContent::Empty | LegacyContent::Main => {}
            }
        }
    }
    IndexCache::open_with_paths(
        TwoTierIndexPaths::new(directory.join("fast.fsvi"))
            .with_quality_index(directory.join("quality.fsvi")),
        directory,
        TwoTierConfig::default(),
        Box::new(SentinelFileDetector::new()),
    )
    .unwrap()
}

/// Preserve this fixture's old vector and WAL bytes at distinct names while
/// staging the caller's proposed successor at the cache's retained paths.
fn stage_first_identity(
    directory: &Path,
    fast: &FsviV2IdentityBinding,
    quality: &FsviV2IdentityBinding,
    ids: &[&str],
) -> Vec<(std::path::PathBuf, Vec<u8>)> {
    let mut preserved = Vec::new();
    for (name, binding) in [("fast.fsvi", fast), ("quality.fsvi", quality)] {
        let path = directory.join(name);
        let predecessor = path.with_extension("legacy");
        fs::rename(&path, &predecessor).unwrap();
        preserved.push((predecessor.clone(), fs::read(&predecessor).unwrap()));
        let wal = frankensearch_index::wal::wal_path_for(&path);
        if wal.exists() {
            let predecessor_wal = wal.with_extension("retained-wal");
            fs::rename(&wal, &predecessor_wal).unwrap();
            preserved.push((predecessor_wal.clone(), fs::read(&predecessor_wal).unwrap()));
        }
        write(&path, binding, ids, 1);
        preserved.push((path.clone(), fs::read(&path).unwrap()));
    }
    preserved
}

#[test]
fn initial_identity_cannot_launder_populated_tombstoned_or_wal_legacy_tiers() {
    for quality_populated in [false, true] {
        for content in [
            LegacyContent::Main,
            LegacyContent::Tombstoned,
            LegacyContent::Wal,
        ] {
            for empty_candidate in [false, true] {
                let directory = tempfile::tempdir().unwrap();
                let cache = legacy_cache(directory.path(), quality_populated, content);
                let retained = cache.current();
                assert_eq!(retained.fast_retains_content(), !quality_populated);
                assert_eq!(retained.quality_retains_content(), Some(quality_populated));
                let fast = binding("fast", 2, 5, 7);
                let quality = binding("quality", 3, 5, 7);
                let ids = if empty_candidate {
                    &[][..]
                } else {
                    &["new"][..]
                };
                let preserved = stage_first_identity(directory.path(), &fast, &quality, ids);
                for conditional in [false, true] {
                    let candidate = open(&cache, &fast, Some(&quality));
                    let result = if conditional {
                        cache.replace_if_current(&retained, candidate).map(|_| ())
                    } else {
                        cache.replace(candidate)
                    };
                    let error = result.expect_err("unidentified content cannot gain an identity");
                    let expected_tier = if quality_populated { "quality" } else { "fast" };
                    assert!(
                        matches!(error, SearchError::InvalidConfig { ref field, ref value, ref reason }
                            if field == "index_cache.replace" && value == expected_tier
                                && reason.contains("initial identity declaration")),
                        "{content:?}, {expected_tier}, empty={empty_candidate}: {error:?}"
                    );
                    assert!(Arc::ptr_eq(&retained, &cache.current()));
                }
                for (path, bytes) in preserved {
                    assert_eq!(fs::read(path).unwrap(), bytes);
                }
                // Neither moving the path nor presenting an empty successor can
                // hide content already retained by the installed snapshot.
                assert_eq!(retained.fast_retains_content(), !quality_populated);
                assert_eq!(retained.quality_retains_content(), Some(quality_populated));
                if !matches!(content, LegacyContent::Tombstoned) {
                    let vector = if quality_populated {
                        retained.quality_vector_for_doc_id("legacy").unwrap()
                    } else {
                        retained.fast_vector_for_doc_id("legacy").unwrap()
                    };
                    assert_eq!(vector.unwrap()[0], 1.0);
                }
            }
        }
    }
}

#[test]
fn empty_legacy_bootstrap_preserves_model_identity_and_remains_reloadable() {
    for changed_tier in [None, Some("fast"), Some("quality")] {
        for conditional in [false, true] {
            let directory = tempfile::tempdir().unwrap();
            let cache = legacy_cache(directory.path(), false, LegacyContent::Empty);
            let retained = cache.current();
            assert!(!retained.fast_retains_content());
            assert_eq!(retained.quality_retains_content(), Some(false));
            let fast = binding(
                if changed_tier == Some("fast") {
                    "foreign"
                } else {
                    "fast"
                },
                2,
                5,
                7,
            );
            let quality = binding(
                if changed_tier == Some("quality") {
                    "foreign"
                } else {
                    "quality"
                },
                3,
                5,
                7,
            );
            let preserved = stage_first_identity(directory.path(), &fast, &quality, &["new"]);
            let candidate = open(&cache, &fast, Some(&quality));
            let result = if conditional {
                cache.replace_if_current(&retained, candidate).map(|_| ())
            } else {
                cache.replace(candidate)
            };
            if let Some(tier) = changed_tier {
                let error = result.expect_err("empty seed cannot change its query provider");
                assert!(
                    matches!(error, SearchError::InvalidConfig { ref field, ref value, .. }
                        if field == "index_cache.replace" && value == tier)
                );
                assert!(Arc::ptr_eq(&retained, &cache.current()));
            } else {
                result.expect("matching empty seeds may acquire their first identities");
                assert!(!Arc::ptr_eq(&retained, &cache.current()));
                cache
                    .reload()
                    .expect("retain installed exact bindings on reload");
                let installed = cache.current();
                assert_eq!(installed.fast_admitted_binding(), Some(&fast));
                assert_eq!(installed.quality_admitted_binding(), Some(&quality));
                assert_eq!(
                    installed.fast_vector_for_doc_id("new").unwrap(),
                    Some(vec![0.0, 1.0])
                );
                assert_eq!(
                    installed.quality_vector_for_doc_id("new").unwrap(),
                    Some(vec![0.0, 1.0, 0.0])
                );
                assert!(!retained.fast_retains_content());
                assert_eq!(retained.quality_retains_content(), Some(false));
            }
            for (path, bytes) in preserved {
                assert_eq!(fs::read(path).unwrap(), bytes);
            }
        }
    }
}

#[test]
fn directory_bootstrap_pins_admitted_paths_and_reloads_without_rediscovery() {
    use frankensearch_index::{
        VECTOR_INDEX_FALLBACK_FILENAME, VECTOR_INDEX_FAST_FILENAME, VECTOR_INDEX_QUALITY_FILENAME,
    };

    run_test_with_cx(|cx| async move {
        for with_quality in [false, true] {
            let dir = tempfile::tempdir().unwrap();
            let fast_path = dir.path().join(VECTOR_INDEX_FALLBACK_FILENAME);
            let fast = binding("fast", 2, 5, 7);
            let quality = with_quality.then(|| binding("quality", 3, 5, 7));
            let mut paths = TwoTierIndexPaths::new(&fast_path);
            if with_quality {
                paths = paths.with_quality_index(dir.path().join(VECTOR_INDEX_QUALITY_FILENAME));
            }
            for (name, path, dimension) in std::iter::once(("fast", fast_path.as_path(), 2))
                .chain(paths.quality_index().map(|p| ("quality", p, 3)))
            {
                VectorIndex::create_with_revision(
                    path,
                    name,
                    "legacy",
                    dimension,
                    Quantization::F32,
                )
                .unwrap()
                .finish()
                .unwrap();
            }
            let cache = IndexCache::open(
                dir.path(),
                TwoTierConfig::default(),
                Box::new(SentinelFileDetector::new()),
            )
            .unwrap();
            let seed = cache.current();
            assert!(cache.index_paths().is_none());

            write(&fast_path, &fast, &["new"], 0);
            if let Some(quality) = &quality {
                write(paths.quality_index().unwrap(), quality, &["new"], 1);
            }
            let candidate =
                open_exact(&paths, cache.config.clone(), &fast, quality.as_ref()).unwrap();
            if with_quality {
                assert!(cache.replace_if_current(&seed, candidate).unwrap());
            } else {
                cache.replace(candidate).unwrap();
            }
            assert_eq!(cache.index_paths(), Some(paths.clone()));

            // Directory discovery would now prefer this different artifact.
            write(
                &dir.path().join(VECTOR_INDEX_FAST_FILENAME),
                &fast,
                &["unselected"],
                1,
            );
            cache.reload().unwrap();
            let installed = cache.current();
            assert_eq!(installed.fast_index_path(), fast_path);
            assert_eq!(installed.fast_admitted_binding(), Some(&fast));
            assert_eq!(installed.quality_admitted_binding(), quality.as_ref());
            assert_eq!(
                installed
                    .fast_admitted_owner()
                    .unwrap()
                    .doc_id_at(0)
                    .unwrap(),
                "new"
            );
            assert!(
                cache
                    .reload_admitted_v2_if_current(&cx, &installed, &fast, quality.as_ref())
                    .unwrap()
            );
            assert_eq!(seed.doc_count(), 0);
            assert!(seed.fast_admitted_binding().is_none());
        }
    });
}

#[test]
fn exact_cache_opens_both_tiers_and_reloads_the_retained_bindings() {
    run_test_with_cx(|cx| async move {
        let dir = tempfile::tempdir().unwrap();
        let fast = binding("fast", 2, 5, 7);
        let quality = binding("quality", 3, 5, 7);
        write(&dir.path().join("fast.fsvi"), &fast, &["a", "b"], 0);
        write(&dir.path().join("quality.fsvi"), &quality, &["a", "b"], 1);
        let before_fast = fs::read(dir.path().join("fast.fsvi")).unwrap();
        let before_quality = fs::read(dir.path().join("quality.fsvi")).unwrap();
        let cache = cache(&cx, dir.path(), &fast, Some(&quality));
        let retained = cache.current();
        assert_eq!(retained.fast_admitted_binding(), Some(&fast));
        assert_eq!(retained.quality_admitted_binding(), Some(&quality));
        assert_eq!(retained.doc_count(), 2);
        cache.reload().unwrap();
        let reloaded = cache.current();
        assert!(!Arc::ptr_eq(&retained, &reloaded));
        assert_eq!(
            retained.fast_admitted_owner().unwrap().witness(),
            reloaded.fast_admitted_owner().unwrap().witness()
        );
        assert_eq!(
            retained.quality_admitted_owner().unwrap().witness(),
            reloaded.quality_admitted_owner().unwrap().witness()
        );
        assert_eq!(fs::read(dir.path().join("fast.fsvi")).unwrap(), before_fast);
        assert_eq!(
            fs::read(dir.path().join("quality.fsvi")).unwrap(),
            before_quality
        );
        assert!(!dir.path().join(super::super::SENTINEL_FILENAME).exists());
        assert!(!dir.path().join("vector.fast.idx").exists());
    });
}

#[test]
fn selected_successor_updates_reload_contract_without_retargeting_old_readers() {
    run_test_with_cx(|cx| async move {
        let dir = tempfile::tempdir().unwrap();
        let first = binding("fast", 2, 5, 7);
        let next = binding("fast", 2, 6, 8);
        let path = dir.path().join("fast.fsvi");
        write(&path, &first, &["old"], 0);
        let cache = cache(&cx, dir.path(), &first, None);
        let old = cache.current();
        write(&path, &next, &["new", "second"], 1);
        assert!(
            cache.reload().is_err(),
            "ordinary reload must not discover new bindings"
        );
        assert!(Arc::ptr_eq(&old, &cache.current()));
        assert!(
            cache
                .reload_admitted_v2_if_current(&cx, &old, &next, None)
                .unwrap()
        );
        assert_eq!(cache.current().fast_admitted_binding(), Some(&next));
        cache.reload().unwrap();
        assert_eq!(cache.current().fast_admitted_binding(), Some(&next));
        assert_eq!(cache.current().doc_count(), 2);
        let old_owner = old.fast_admitted_owner().unwrap();
        assert_eq!(old_owner.doc_id_at(0).unwrap(), "old");
        assert_eq!(old_owner.vector_at_f32(0).unwrap(), [1.0, 0.0]);
        assert_eq!(
            cache
                .current()
                .fast_admitted_owner()
                .unwrap()
                .vector_at_f32(0)
                .unwrap(),
            [0.0, 1.0]
        );
    });
}

#[test]
fn every_replace_entry_rejects_same_generation_content_or_coverage_changes() {
    run_test_with_cx(|cx| async move {
        for quality_changed in [false, true] {
            let dir = tempfile::tempdir().unwrap();
            let fast = binding("fast", 2, 5, 7);
            let quality = binding("quality", 3, 5, 7);
            write(&dir.path().join("fast.fsvi"), &fast, &["a", "b"], 0);
            // Partial quality coverage is supported, not invented as full.
            write(&dir.path().join("quality.fsvi"), &quality, &["a"], 1);
            let cache = cache(&cx, dir.path(), &fast, Some(&quality));
            let retained = cache.current();
            if quality_changed {
                write(&dir.path().join("quality.fsvi"), &quality, &["a", "b"], 1);
            } else {
                write(&dir.path().join("fast.fsvi"), &fast, &["a", "b"], 1);
            }
            let bytes = fs::read(dir.path().join("fast.fsvi")).unwrap();
            assert!(cache.replace(open(&cache, &fast, Some(&quality))).is_err());
            assert!(
                cache
                    .replace_if_current(&retained, open(&cache, &fast, Some(&quality)))
                    .is_err()
            );
            assert!(
                cache
                    .replace_admitted_v2_if_current(
                        &cx,
                        &retained,
                        open(&cache, &fast, Some(&quality)),
                    )
                    .is_err()
            );
            assert!(cache.reload().is_err());
            assert!(
                cache
                    .reload_admitted_v2_if_current(&cx, &retained, &fast, Some(&quality))
                    .is_err()
            );
            assert!(
                cache
                    .relocate_admitted_v2_if_current(
                        &cx,
                        &retained,
                        cache.index_paths().unwrap(),
                        &fast,
                        Some(&quality),
                        None,
                    )
                    .is_err()
            );
            assert!(Arc::ptr_eq(&retained, &cache.current()));
            assert_eq!(fs::read(dir.path().join("fast.fsvi")).unwrap(), bytes);
        }
    });
}

#[test]
fn full_contract_drift_and_generation_regression_are_refused() {
    run_test_with_cx(|cx| async move {
        let dir = tempfile::tempdir().unwrap();
        let original = binding("fast", 2, 5, 7);
        let path = dir.path().join("fast.fsvi");
        write(&path, &original, &["a"], 0);
        let cache = cache(&cx, dir.path(), &original, None);
        let expected = cache.current();
        for field in [
            "space",
            "producer",
            "input",
            "storage",
            "older",
            "same-sequence",
        ] {
            let mut identity = original.frozen_identity().identity.clone();
            match field {
                "space" => {
                    // A consistent foreign space: the producer rebinds it, so
                    // the bundle freezes and only the cache can refuse it.
                    identity.space.logical_model_id.push_str("-other");
                    identity.producer.space_fingerprint = identity.space.fingerprint();
                }
                "producer" => identity.producer.implementation_revision.push_str("-other"),
                "input" => {
                    identity.input.doc_id_semantics.push_str("-other");
                    identity.space.input_contract_fingerprint = identity.input.fingerprint();
                    identity.producer.space_fingerprint = identity.space.fingerprint();
                }
                "storage" => identity.storage.quantization = QuantizationFormat::F16,
                _ => {}
            }
            let sequence = match field {
                "older" => 4,
                "same-sequence" => 5,
                _ => 6,
            };
            let candidate_binding = FsviV2IdentityBinding::new(
                ArtifactGenerationIdentityV1::new(sequence, [8; 16]).unwrap(),
                identity.freeze().unwrap(),
            )
            .unwrap();
            write(&path, &candidate_binding, &["a"], 1);
            let before = fs::read(&path).unwrap();
            assert!(
                cache
                    .replace(open(&cache, &candidate_binding, None))
                    .is_err(),
                "{field}"
            );
            assert!(
                cache
                    .reload_admitted_v2_if_current(&cx, &expected, &candidate_binding, None)
                    .is_err(),
                "{field}"
            );
            assert!(Arc::ptr_eq(&expected, &cache.current()));
            assert_eq!(fs::read(&path).unwrap(), before);
        }
    });
}

#[test]
fn required_quality_and_full_width_generation_are_checked_before_open() {
    run_test_with_cx(|cx| async move {
        let dir = tempfile::tempdir().unwrap();
        let paths = TwoTierIndexPaths::new(dir.path().join("not-created-fast.fsvi"))
            .with_quality_index(dir.path().join("not-created-quality.fsvi"));
        let fast = binding("fast", 2, 5, 7);
        let wrong_sequence = binding("quality", 3, 6, 7);
        let wrong_nonce = binding("quality", 3, 5, 8);
        for quality in [None, Some(&wrong_sequence), Some(&wrong_nonce)] {
            let result = IndexCache::open_admitted_v2_with_paths(
                &cx,
                paths.clone(),
                dir.path(),
                TwoTierConfig::default(),
                &fast,
                quality,
                Box::new(SentinelFileDetector::new()),
            );
            assert!(matches!(result, Err(SearchError::InvalidConfig { .. })));
            assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 0);
        }
        write(paths.fast_index(), &fast, &["a"], 0);
        let quality = binding("quality", 3, 5, 7);
        assert!(
            IndexCache::open_admitted_v2_with_paths(
                &cx,
                paths,
                dir.path(),
                TwoTierConfig::default(),
                &fast,
                Some(&quality),
                Box::new(SentinelFileDetector::new()),
            )
            .is_err(),
            "missing required quality must not degrade"
        );
    });
}

#[test]
fn a_v2_cache_cannot_be_downgraded_to_legacy_or_foreign_paths() {
    run_test_with_cx(|cx| async move {
        let dir = tempfile::tempdir().unwrap();
        let original = binding("fast", 2, 5, 7);
        let path = dir.path().join("fast.fsvi");
        write(&path, &original, &["a"], 0);
        let cache = cache(&cx, dir.path(), &original, None);
        let retained = cache.current();
        let staged = dir.path().join("legacy.fsvi");
        let mut writer =
            VectorIndex::create_with_revision(&staged, "fast", "v1", 2, Quantization::F32).unwrap();
        writer.write_record("a", &[1.0, 0.0]).unwrap();
        writer.finish().unwrap();
        fs::rename(staged, &path).unwrap();
        let legacy =
            TwoTierIndex::open_with_paths(&cache.index_paths().unwrap(), TwoTierConfig::default())
                .unwrap();
        assert!(cache.replace(legacy).is_err());
        assert!(cache.reload().is_err());
        assert!(Arc::ptr_eq(&retained, &cache.current()));
        let other = dir.path().join("foreign.fsvi");
        write(&other, &original, &["a"], 0);
        let foreign = TwoTierIndex::open_admitted_v2_with_paths(
            &TwoTierIndexPaths::new(other),
            TwoTierConfig::default(),
            &original,
            None,
        )
        .unwrap();
        assert!(
            cache
                .replace_admitted_v2_if_current(&cx, &retained, foreign)
                .is_err()
        );
        assert!(Arc::ptr_eq(&retained, &cache.current()));
    });
}

#[test]
fn generation_relocation_keeps_immutable_predecessors_and_reloads_new_paths() {
    run_test_with_cx(|cx| async move {
        for quality_ids in [None, Some(&["new"][..]), Some(&["quality-only"][..])] {
            let old_dir = tempfile::tempdir().unwrap();
            let new_dir = tempfile::tempdir().unwrap();
            let first = binding("fast", 2, 5, 7);
            let old_quality = quality_ids.map(|_| binding("quality", 3, 5, 7));
            write(&old_dir.path().join("fast.fsvi"), &first, &["old"], 0);
            if let Some(quality) = &old_quality {
                write(&old_dir.path().join("quality.fsvi"), quality, &["old"], 1);
            }
            let cache = cache(&cx, old_dir.path(), &first, old_quality.as_ref());
            let retained = cache.current();
            let old_paths = cache.index_paths().unwrap();
            let before = fs::read(old_paths.fast_index()).unwrap();
            let next = binding("fast", 2, 6, 8);
            let next_quality = quality_ids.map(|_| binding("quality", 3, 6, 8));
            let mut paths = TwoTierIndexPaths::new(new_dir.path().join("fast.fsvi"));
            write(paths.fast_index(), &next, &["new", "tail"], 1);
            if let (Some(ids), Some(quality)) = (quality_ids, &next_quality) {
                paths = paths.with_quality_index(new_dir.path().join("quality.fsvi"));
                write(paths.quality_index().unwrap(), quality, ids, 0);
            }
            let candidate =
                open_exact(&paths, cache.config.clone(), &next, next_quality.as_ref()).unwrap();
            assert!(
                cache
                    .replace_admitted_v2_if_current(&cx, &retained, candidate)
                    .is_err(),
                "the existing fixed-path API must retain its refusal"
            );
            assert_eq!(cache.index_paths(), Some(old_paths));
            assert!(
                cache
                    .relocate_admitted_v2_if_current(
                        &cx,
                        &retained,
                        paths.clone(),
                        &next,
                        next_quality.as_ref(),
                        None,
                    )
                    .unwrap()
            );
            assert_eq!(cache.index_paths(), Some(paths.clone()));
            assert_eq!(
                cache.dir(),
                old_dir.path(),
                "sentinel directory stays fixed"
            );
            cache
                .reload()
                .expect("reload must follow the successor recipe");
            let current = cache.current();
            assert_eq!(current.fast_index_path(), paths.fast_index());
            assert_eq!(current.fast_admitted_binding(), Some(&next));
            assert_eq!(current.quality_admitted_binding(), next_quality.as_ref());
            assert_eq!(
                current.fast_vector_for_doc_id("new").unwrap(),
                Some(vec![0.0, 1.0])
            );
            if let Some(ids) = quality_ids {
                let owner = current.quality_admitted_owner().unwrap();
                assert_eq!(owner.live_count(), ids.len());
                assert_eq!(owner.doc_id_at(0).unwrap(), ids[0]);
            }
            assert_eq!(
                retained.fast_vector_for_doc_id("old").unwrap(),
                Some(vec![1.0, 0.0])
            );
            assert_eq!(fs::read(old_dir.path().join("fast.fsvi")).unwrap(), before);
            assert!(
                !new_dir
                    .path()
                    .join(super::super::SENTINEL_FILENAME)
                    .exists()
            );
        }
    });
}

#[test]
fn generation_relocation_refuses_identity_topology_and_same_generation_path_drift_before_io() {
    run_test_with_cx(|cx| async move {
        let dir = tempfile::tempdir().unwrap();
        let original = binding("fast", 2, 5, 7);
        write(&dir.path().join("fast.fsvi"), &original, &["old"], 0);
        let cache = cache(&cx, dir.path(), &original, None);
        let retained = cache.current();
        let original_paths = cache.index_paths();
        for field in [
            "space",
            "producer",
            "input",
            "storage",
            "same-generation",
            "older",
            "topology",
        ] {
            let mut identity = original.frozen_identity().identity.clone();
            match field {
                "space" => {
                    identity.space.logical_model_id.push_str("-other");
                    identity.producer.space_fingerprint = identity.space.fingerprint();
                }
                "producer" => identity.producer.implementation_revision.push_str("-other"),
                "input" => {
                    identity.input.doc_id_semantics.push_str("-other");
                    identity.space.input_contract_fingerprint = identity.input.fingerprint();
                    identity.producer.space_fingerprint = identity.space.fingerprint();
                }
                "storage" => identity.storage.quantization = QuantizationFormat::F16,
                _ => {}
            }
            let generation = match field {
                "same-generation" => original.generation(),
                "older" => ArtifactGenerationIdentityV1::new(4, [8; 16]).unwrap(),
                _ => ArtifactGenerationIdentityV1::new(6, [8; 16]).unwrap(),
            };
            let next = FsviV2IdentityBinding::new(generation, identity.freeze().unwrap()).unwrap();
            let mut paths = TwoTierIndexPaths::new(dir.path().join("absent-fast.fsvi"));
            let quality = (field == "topology").then(|| binding("quality", 3, 6, 8));
            if quality.is_some() {
                paths = paths.with_quality_index(dir.path().join("absent-quality.fsvi"));
            }
            let error = cache
                .relocate_admitted_v2_if_current(
                    &cx,
                    &retained,
                    paths,
                    &next,
                    quality.as_ref(),
                    None,
                )
                .unwrap_err();
            assert!(
                matches!(error, SearchError::InvalidConfig { .. }),
                "{field}: {error:?}"
            );
            assert!(Arc::ptr_eq(&retained, &cache.current()));
            assert_eq!(cache.index_paths(), original_paths);
        }
        cache.reload().unwrap();
    });
}

#[test]
fn failed_or_cancelled_generation_relocation_preserves_the_previous_reload_recipe() {
    run_test_with_cx(|cx| async move {
        let old_dir = tempfile::tempdir().unwrap();
        let new_dir = tempfile::tempdir().unwrap();
        let first = binding("fast", 2, 5, 7);
        let quality = binding("quality", 3, 5, 7);
        write(&old_dir.path().join("fast.fsvi"), &first, &["old"], 0);
        write(&old_dir.path().join("quality.fsvi"), &quality, &["old"], 1);
        let cache = cache(&cx, old_dir.path(), &first, Some(&quality));
        let retained = cache.current();
        let old_paths = cache.index_paths();
        let next = binding("fast", 2, 6, 8);
        let next_quality = binding("quality", 3, 6, 8);
        let paths = TwoTierIndexPaths::new(new_dir.path().join("fast.fsvi"))
            .with_quality_index(new_dir.path().join("quality.fsvi"));
        write(paths.fast_index(), &next, &["new"], 1);
        assert!(
            cache
                .relocate_admitted_v2_if_current(
                    &cx,
                    &retained,
                    paths.clone(),
                    &next,
                    Some(&next_quality),
                    None,
                )
                .is_err(),
            "missing required quality cannot install half a recipe"
        );
        assert!(Arc::ptr_eq(&retained, &cache.current()));
        assert_eq!(cache.index_paths(), old_paths);
        write(paths.quality_index().unwrap(), &next_quality, &["new"], 0);
        let error = cache
            .relocate_admitted_v2_with(
                &cx,
                &retained,
                paths,
                &next,
                Some(&next_quality),
                None,
                |paths, _| {
                    let candidate =
                        open_exact(paths, cache.config.clone(), &next, Some(&next_quality))?;
                    cx.set_cancel_requested(true);
                    Ok(candidate)
                },
            )
            .unwrap_err();
        cx.set_cancel_requested(false);
        assert!(matches!(error, SearchError::Cancelled { .. }));
        assert!(Arc::ptr_eq(&retained, &cache.current()));
        assert_eq!(cache.index_paths(), old_paths);
        cache.reload().unwrap();
        assert_eq!(cache.current().fast_admitted_binding(), Some(&first));
    });
}

#[test]
fn a_losing_generation_relocation_cannot_restore_its_obsolete_recipe() {
    run_test_with_cx(|cx| async move {
        let old_dir = tempfile::tempdir().unwrap();
        let slow_dir = tempfile::tempdir().unwrap();
        let winner_dir = tempfile::tempdir().unwrap();
        let first = binding("fast", 2, 5, 7);
        let slow = binding("fast", 2, 6, 8);
        let winner = binding("fast", 2, 7, 9);
        write(&old_dir.path().join("fast.fsvi"), &first, &["old"], 0);
        let slow_paths = TwoTierIndexPaths::new(slow_dir.path().join("fast.fsvi"));
        let winner_paths = TwoTierIndexPaths::new(winner_dir.path().join("fast.fsvi"));
        write(slow_paths.fast_index(), &slow, &["slow"], 1);
        write(winner_paths.fast_index(), &winner, &["winner"], 1);
        let cache = cache(&cx, old_dir.path(), &first, None);
        let retained = cache.current();
        let installed = cache
            .relocate_admitted_v2_with(&cx, &retained, slow_paths, &slow, None, None, |paths, _| {
                let candidate = open_exact(paths, cache.config.clone(), &slow, None)?;
                assert!(cache.relocate_admitted_v2_if_current(
                    &cx,
                    &retained,
                    winner_paths.clone(),
                    &winner,
                    None,
                    None,
                )?);
                Ok(candidate)
            })
            .unwrap();
        assert!(!installed);
        assert_eq!(cache.index_paths(), Some(winner_paths));
        assert!(
            !cache
                .relocate_admitted_v2_if_current(
                    &cx,
                    &retained,
                    TwoTierIndexPaths::new("absent-stale-candidate.fsvi"),
                    &slow,
                    None,
                    None,
                )
                .unwrap(),
            "stale token refuses before opening a nonexistent file"
        );
        cache.reload().unwrap();
        assert_eq!(cache.current().fast_admitted_binding(), Some(&winner));
        assert_eq!(
            cache
                .current()
                .fast_admitted_owner()
                .unwrap()
                .doc_id_at(0)
                .unwrap(),
            "winner"
        );
        assert_eq!(
            retained
                .fast_admitted_owner()
                .unwrap()
                .doc_id_at(0)
                .unwrap(),
            "old"
        );
    });
}
