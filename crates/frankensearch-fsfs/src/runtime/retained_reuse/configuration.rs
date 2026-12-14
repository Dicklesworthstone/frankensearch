//! Fingerprint indexing policy without making query tuning invalidate its work.
//!
//! This is an explicit exclusion list, not a projection onto today's known
//! indexing fields. New configuration fields remain part of the fingerprint
//! until their effect on indexing has been reviewed. Model identity, source
//! hashes, executable identity and artifact admission are checked by the owner.

use frankensearch_core::{DefaultCanonicalizer, SearchError, SearchResult};
use serde::{Deserialize, Serialize};

use crate::config::{FsfsConfig, SearchConfig, UpgradeReusePolicy};
use crate::file_classification::FileClassificationContractDefinition;

use super::content_sha256_hex;

pub(super) const INDEXING_CONTRACT_VERSION_V5: &str = "fsfs.indexing_contract.v5";

/// Explicit, versioned indexing-pipeline contract (`bd-ky0j2`).
/// V5 binds window overlap and the default file classification policy. V4
/// already bound the catalog and both vector formats.
/// A receipt from an earlier contract requires a fresh build.
///
/// Inputs shaping persisted lexical segments, vector rows, window plans, and
/// catalog records are listed below. Changes to algorithms that are not
/// represented by these inputs require an explicit contract version bump.
/// - checkpoint schema version (`INDEXING_CHECKPOINT_SCHEMA_VERSION`)
/// - fsfs catalog schema and both FSVI binary format versions
/// - Quill lexical engine/segment/manifest format versions and canonicalizer limits
/// - embedding canonicalizer limits (`DefaultCanonicalizer::default()`)
/// - file classifier thresholds, encoding and partial-input policies
/// - fast semantic window length, overlap, and maximum windows per file
/// - indexing configuration digest (`digest(config)`)
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct IndexingContractDigestV5 {
    pub contract_version: String,
    pub checkpoint_schema_version: u16,
    pub catalog_schema_version: i64,
    pub fsvi_format_version: u16,
    pub fsvi_v2_format_version: u16,
    pub quill_engine_version: u32,
    pub quill_fslx_format_version: u32,
    pub quill_manifest_format_version: u32,
    pub lexical_canonicalizer_max_length: usize,
    pub lexical_canonicalizer_code_head_lines: usize,
    pub lexical_canonicalizer_code_tail_lines: usize,
    pub embedding_canonicalizer_max_length: usize,
    pub embedding_canonicalizer_code_head_lines: usize,
    pub embedding_canonicalizer_code_tail_lines: usize,
    pub file_classification: FileClassificationContractDefinition,
    pub fast_window_chars: usize,
    pub fast_window_overlap_chars: usize,
    pub fast_window_max_per_file_cap: usize,
    pub configuration_sha256: String,
}

impl IndexingContractDigestV5 {
    pub(super) fn from_config(config: &FsfsConfig) -> SearchResult<Self> {
        let embedding_canonicalizer = DefaultCanonicalizer::default();
        let lexical_canonicalizer = crate::runtime::LEXICAL_CANONICALIZER;
        Ok(Self {
            contract_version: INDEXING_CONTRACT_VERSION_V5.to_owned(),
            checkpoint_schema_version: super::INDEXING_CHECKPOINT_SCHEMA_VERSION,
            catalog_schema_version: crate::catalog::CATALOG_SCHEMA_VERSION,
            fsvi_format_version: frankensearch_index::FSVI_VERSION,
            fsvi_v2_format_version: frankensearch_index::FSVI_V2_VERSION,
            quill_engine_version: frankensearch_quill::CURRENT_ENGINE_VERSION,
            quill_fslx_format_version: frankensearch_quill::FSLX_FORMAT_VERSION,
            quill_manifest_format_version: frankensearch_quill::MANIFEST_FORMAT_VERSION,
            lexical_canonicalizer_max_length: lexical_canonicalizer.max_length,
            lexical_canonicalizer_code_head_lines: lexical_canonicalizer.code_head_lines,
            lexical_canonicalizer_code_tail_lines: lexical_canonicalizer.code_tail_lines,
            embedding_canonicalizer_max_length: embedding_canonicalizer.max_length,
            embedding_canonicalizer_code_head_lines: embedding_canonicalizer.code_head_lines,
            embedding_canonicalizer_code_tail_lines: embedding_canonicalizer.code_tail_lines,
            file_classification: FileClassificationContractDefinition::default(),
            fast_window_chars: crate::runtime::semantic_windows::WINDOW_CHARS,
            fast_window_overlap_chars: crate::runtime::semantic_windows::WINDOW_OVERLAP_CHARS,
            fast_window_max_per_file_cap: crate::runtime::semantic_windows::MAX_WINDOWS_PER_FILE,
            configuration_sha256: digest(config)?,
        })
    }

    pub(super) fn sha256_hex(&self) -> SearchResult<String> {
        let bytes = serde_json::to_vec(self).map_err(|source| SearchError::SubsystemError {
            subsystem: "fsfs.complete_generation.indexing_contract",
            source: Box::new(source),
        })?;
        Ok(content_sha256_hex(&bytes))
    }
}

pub(super) fn contract_digest(config: &FsfsConfig) -> SearchResult<String> {
    IndexingContractDigestV5::from_config(config)?.sha256_hex()
}

pub(super) fn digest(config: &FsfsConfig) -> SearchResult<String> {
    let mut config = config.clone();
    // Keeping the command alive after indexing does not change indexed bytes.
    config.indexing.watch_mode = false;
    // This admission policy chooses which already-proven receipts we may try;
    // it does not change indexed bytes. The default is omitted by serde, so
    // normalizing also preserves the serialization predating this field.
    config.indexing.upgrade_reuse = UpgradeReusePolicy::SameExecutable;
    config.search.ranking_priors = false;
    // Admission caching changes no persisted document, vector or producer.
    // Omitting the default also preserves pre-option configuration bytes.
    config.storage.generation_digest_receipts = false;

    // These controls change query presentation, ranking or deadlines. They do
    // not select indexed documents, producers or indexing coverage.
    // In particular, do NOT replace SearchConfig wholesale: fast_only affects
    // which tiers are indexed, and unknown future fields must stay conservative.
    let defaults = SearchConfig::default();
    config.search.default_limit = defaults.default_limit;
    config.search.explain = defaults.explain;
    config.search.rerank = defaults.rerank;
    config.search.quality_weight = defaults.quality_weight;
    config.search.rrf_k = defaults.rrf_k;
    config.search.quality_timeout_ms = defaults.quality_timeout_ms;
    config.search.rerank_timeout_ms = defaults.rerank_timeout_ms;

    // Serialize typed fields directly, exactly as the pre-option algorithm did.
    // A Value projection widens f32 to f64 (shadow_score_epsilon, for example),
    // changing historical receipt bytes even when every setting is unchanged.
    let bytes = serde_json::to_vec(&config).map_err(|source| SearchError::SubsystemError {
        subsystem: "fsfs.complete_generation.reuse_config",
        source: Box::new(source),
    })?;
    Ok(content_sha256_hex(&bytes))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{DegradationOverrideMode, TextSelectionMode};

    type Change = (&'static str, fn(&mut FsfsConfig));

    /// The previous production algorithm, retained only as a negative control.
    fn previous_digest(config: &FsfsConfig) -> String {
        let mut config = config.clone();
        config.indexing.watch_mode = false;
        // The old configuration type had no ranking-prior key. False is omitted
        // while the original typed serializer retains both field order and f32.
        config.search.ranking_priors = false;
        content_sha256_hex(&serde_json::to_vec(&config).unwrap())
    }

    #[test]
    fn historical_f32_configuration_bytes_do_not_pass_through_a_value_projection() {
        let config = FsfsConfig::default();
        let typed = serde_json::to_vec(&config).unwrap();
        let projected = serde_json::to_vec(&serde_json::to_value(&config).unwrap()).unwrap();
        assert_ne!(typed, projected, "the old Value projection widens f32");
        assert_eq!(digest(&config).unwrap(), content_sha256_hex(&typed));
        assert!(!String::from_utf8(typed).unwrap().contains("ranking_priors"));
        assert_eq!(
            serde_json::to_vec(&config.search.shadow_score_epsilon).unwrap(),
            b"0.00001"
        );
    }

    #[test]
    fn upgrade_admission_switch_does_not_change_persisted_index_contract() {
        let config = FsfsConfig::default();
        let mut opted_in = config.clone();
        opted_in.indexing.upgrade_reuse = UpgradeReusePolicy::CompatibleContract;
        opted_in.search.ranking_priors = true;
        opted_in.storage.generation_digest_receipts = true;
        assert_ne!(
            serde_json::to_value(&config).unwrap(),
            serde_json::to_value(&opted_in).unwrap()
        );
        assert_eq!(digest(&config).unwrap(), digest(&opted_in).unwrap());
        assert_eq!(
            contract_digest(&config).unwrap(),
            contract_digest(&opted_in).unwrap()
        );
        opted_in.indexing.fast_window_max_per_file += 1;
        assert_ne!(
            contract_digest(&config).unwrap(),
            contract_digest(&opted_in).unwrap()
        );
    }

    #[test]
    fn query_ranking_and_deadline_changes_reuse_the_same_indexing_contract() {
        let config = FsfsConfig::default();
        let expected = digest(&config).unwrap();
        let expected_contract = contract_digest(&config).unwrap();
        let changes: &[Change] = &[
            ("default_limit", |c| c.search.default_limit = 1),
            ("explain", |c| c.search.explain = true),
            ("rerank", |c| c.search.rerank = true),
            ("quality_weight", |c| c.search.quality_weight = 0.25),
            ("rrf_k", |c| c.search.rrf_k = 30.0),
            ("quality_timeout_ms", |c| {
                c.search.quality_timeout_ms = 4_000;
            }),
            ("rerank_timeout_ms", |c| {
                c.search.rerank_timeout_ms = 5_000;
            }),
        ];
        for (name, change) in changes {
            let mut tuned = config.clone();
            change(&mut tuned);
            assert_ne!(previous_digest(&tuned), previous_digest(&config), "{name}");
            assert_eq!(digest(&tuned).unwrap(), expected, "{name}");
            assert_eq!(
                contract_digest(&tuned).unwrap(),
                expected_contract,
                "{name}"
            );
            tuned.indexing.watch_mode = true;
            assert_eq!(digest(&tuned).unwrap(), expected, "watch: {name}");
            assert_eq!(
                contract_digest(&tuned).unwrap(),
                expected_contract,
                "watch: {name}"
            );
        }
    }

    #[test]
    fn indexing_contract_digest_changes_when_schema_or_window_or_canonicalizer_contract_drifts() {
        let config = FsfsConfig::default();
        let baseline = IndexingContractDigestV5::from_config(&config).unwrap();
        let expected = baseline.sha256_hex().unwrap();
        assert_eq!(expected.len(), 64);

        let mut changed_version = baseline.clone();
        changed_version.contract_version = "fsfs.indexing_contract.v4".to_owned();
        assert_ne!(changed_version.sha256_hex().unwrap(), expected);

        let mut changed_catalog = baseline.clone();
        changed_catalog.catalog_schema_version += 1;
        assert_ne!(changed_catalog.sha256_hex().unwrap(), expected);

        let mut changed_fsvi = baseline.clone();
        changed_fsvi.fsvi_format_version += 1;
        assert_ne!(changed_fsvi.sha256_hex().unwrap(), expected);

        let mut changed_v2 = baseline.clone();
        changed_v2.fsvi_v2_format_version += 1;
        assert_ne!(changed_v2.sha256_hex().unwrap(), expected);

        let mut changed_quill = baseline.clone();
        changed_quill.quill_fslx_format_version += 1;
        assert_ne!(changed_quill.sha256_hex().unwrap(), expected);

        let mut changed_canonicalizer = baseline.clone();
        changed_canonicalizer.embedding_canonicalizer_max_length += 1;
        assert_ne!(changed_canonicalizer.sha256_hex().unwrap(), expected);

        let mut changed_classifier = baseline.clone();
        changed_classifier
            .file_classification
            .sniff_heuristics
            .max_probe_bytes += 1;
        assert_ne!(changed_classifier.sha256_hex().unwrap(), expected);

        let mut changed_overlap = baseline.clone();
        changed_overlap.fast_window_overlap_chars += 1;
        assert_ne!(changed_overlap.sha256_hex().unwrap(), expected);

        let mut changed_window = baseline;
        changed_window.fast_window_chars += 100;
        assert_ne!(changed_window.sha256_hex().unwrap(), expected);
    }

    #[test]
    fn default_query_controls_preserve_the_existing_fingerprint() {
        let mut config = FsfsConfig::default();
        config.indexing.fast_model = "owner-selected-fast-model".to_owned();
        config.discovery.roots = vec!["project-a".to_owned(), "project-b".to_owned()];
        for watch in [false, true] {
            config.indexing.watch_mode = watch;
            assert_eq!(digest(&config).unwrap(), previous_digest(&config));
        }
    }

    #[test]
    fn upgrade_reuse_policy_preserves_preexisting_indexing_serialization() {
        // Pin the old field order and shape independently of IndexingConfig's
        // new derive. Merely comparing two new fingerprints would miss a new
        // default field that invalidates every existing completion receipt.
        #[derive(Serialize)]
        struct BeforeUpgradeReuse<'a> {
            fast_model: &'a str,
            quality_model: &'a str,
            model_dir: &'a str,
            offline: bool,
            embedding_batch_size: usize,
            fast_window_max_per_file: usize,
            reindex_on_change: bool,
            watch_mode: bool,
        }

        let config = FsfsConfig::default();
        let indexing = &config.indexing;
        let before = BeforeUpgradeReuse {
            fast_model: &indexing.fast_model,
            quality_model: &indexing.quality_model,
            model_dir: &indexing.model_dir,
            offline: indexing.offline,
            embedding_batch_size: indexing.embedding_batch_size,
            fast_window_max_per_file: indexing.fast_window_max_per_file,
            reindex_on_change: indexing.reindex_on_change,
            watch_mode: indexing.watch_mode,
        };
        assert_eq!(
            serde_json::to_vec(indexing).unwrap(),
            serde_json::to_vec(&before).unwrap()
        );
        assert_eq!(digest(&config).unwrap(), previous_digest(&config));
    }

    #[test]
    fn upgrade_reuse_policy_toggles_do_not_change_the_indexing_contract() {
        let config = FsfsConfig::default();
        let expected = digest(&config).unwrap();
        let expected_contract = contract_digest(&config).unwrap();
        let mut enabled = config.clone();
        enabled.indexing.upgrade_reuse = UpgradeReusePolicy::CompatibleContract;
        // Ordinary effective configuration must still expose the opt-in.
        assert_eq!(
            serde_json::to_value(&enabled).unwrap()["indexing"]["upgrade_reuse"],
            "compatible_contract"
        );
        assert_ne!(previous_digest(&enabled), previous_digest(&config));
        let before = enabled.clone();
        assert_eq!(digest(&enabled).unwrap(), expected);
        assert_eq!(contract_digest(&enabled).unwrap(), expected_contract);
        assert_eq!(enabled, before);
        enabled.indexing.upgrade_reuse = UpgradeReusePolicy::SameExecutable;
        assert_eq!(digest(&enabled).unwrap(), expected);
        assert_eq!(contract_digest(&enabled).unwrap(), expected_contract);
    }

    #[test]
    fn fingerprinting_does_not_change_the_callers_query_policy() {
        let mut config = FsfsConfig::default();
        config.indexing.watch_mode = true;
        config.search.default_limit = 1;
        config.search.explain = true;
        config.search.rerank = true;
        config.search.quality_weight = 0.25;
        config.search.rrf_k = 30.0;
        config.search.quality_timeout_ms = 4_000;
        config.search.rerank_timeout_ms = 5_000;
        let before = config.clone();
        let _ = digest(&config).unwrap();
        assert_eq!(config, before);
    }

    #[test]
    fn producer_topology_and_indexing_policy_changes_still_invalidate_reuse() {
        let config = FsfsConfig::default();
        let expected = digest(&config).unwrap();
        let changes: &[Change] = &[
            ("fast_model", |c| {
                c.indexing.fast_model.push_str("-changed");
            }),
            ("quality_model", |c| {
                c.indexing.quality_model.push_str("-changed");
            }),
            ("quality_disabled", |c| c.indexing.quality_model.clear()),
            ("model_dir", |c| c.indexing.model_dir.push_str("/changed")),
            ("offline", |c| c.indexing.offline = !c.indexing.offline),
            ("batch_size", |c| c.indexing.embedding_batch_size += 1),
            ("window_coverage", |c| {
                c.indexing.fast_window_max_per_file = 1;
            }),
            ("reindex_on_change", |c| {
                c.indexing.reindex_on_change = false;
            }),
            ("fast_only", |c| c.search.fast_only = true),
        ];
        for (name, change) in changes {
            let mut mutated = config.clone();
            change(&mut mutated);
            assert_ne!(digest(&mutated).unwrap(), expected, "{name}");
        }
    }

    #[test]
    fn discovery_storage_pressure_and_privacy_remain_in_the_contract() {
        let config = FsfsConfig::default();
        let expected = digest(&config).unwrap();
        let changes: &[Change] = &[
            ("roots", |c| {
                c.discovery.roots.push("other-source".to_owned());
            }),
            ("exclusions", |c| {
                c.discovery.exclude_patterns.push("private".to_owned());
            }),
            ("selection_mode", |c| {
                c.discovery.text_selection_mode = TextSelectionMode::Allowlist;
            }),
            ("binary_policy", |c| {
                c.discovery
                    .binary_blocklist_extensions
                    .push("new-format".to_owned());
            }),
            ("file_size", |c| c.discovery.max_file_size_mb += 1),
            ("symlinks", |c| c.discovery.follow_symlinks = true),
            ("network_mounts", |c| c.discovery.skip_network_mounts = true),
            ("index_dir", |c| c.storage.index_dir.push_str("-other")),
            ("catalog", |c| c.storage.db_path.push_str("-other")),
            ("disk_budget", |c| c.storage.disk_budget_bytes = Some(1_024)),
            ("degradation", |c| {
                c.pressure.degradation_override = DegradationOverrideMode::ForceLexicalOnly;
            }),
            ("quality_circuit", |c| {
                c.pressure.quality_circuit_open = true;
            }),
            ("pause", |c| c.pressure.hard_pause_requested = true),
            ("memory_ceiling", |c| c.pressure.memory_ceiling_mb += 1),
            ("content_privacy", |c| {
                c.privacy.redact_file_contents_in_logs = false;
            }),
            ("path_privacy", |c| {
                c.privacy.redact_paths_in_telemetry = false;
            }),
        ];
        for (name, change) in changes {
            let mut mutated = config.clone();
            change(&mut mutated);
            assert_ne!(digest(&mutated).unwrap(), expected, "{name}");
        }
    }

    #[test]
    fn unreviewed_search_options_are_not_accidentally_erased() {
        let config = FsfsConfig::default();
        let expected = digest(&config).unwrap();
        let changes: &[Change] = &[
            ("shadow", |c| c.search.shadow_mode = true),
            ("shadow_rate", |c| {
                c.search.shadow_sample_rate_basis_points += 1;
            }),
            ("shadow_concurrency", |c| {
                c.search.shadow_max_in_flight += 1;
            }),
            ("shadow_epsilon", |c| c.search.shadow_score_epsilon = 0.01),
        ];
        for (name, change) in changes {
            let mut mutated = config.clone();
            change(&mut mutated);
            assert_ne!(digest(&mutated).unwrap(), expected, "{name}");
        }
    }
}
