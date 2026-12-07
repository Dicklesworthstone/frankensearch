use std::collections::BTreeSet;

use asupersync::Cx;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::GauntletError;

const ORACLE_VERSION_CONTRACT_JSON: &str = include_str!("../oracle-version-contract.json");
const Q1_FIXTURE_CATALOG_JSON: &str = include_str!("../fixtures/q1-obligations.json");
const ORACLE_V2_TANTIVY_VERSION: &str = "0.26.1";
const ORACLE_V2_TANTIVY_SOURCE: &str = "registry+https://github.com/rust-lang/crates.io-index";
const ORACLE_V2_TANTIVY_CHECKSUM_SHA256: &str =
    "edde6a10743fff00a4e1a8c9ef020bf5f3cbad301b7d2d39f2b07f123c4eac07";
const ORACLE_V2_LEXICAL_PACKAGE: &str = "frankensearch-lexical";
const ORACLE_V2_LEXICAL_PACKAGE_VERSION: &str = "0.2.1";
const ORACLE_V2_LEXICAL_CONTRACT_AUDIT_REVISION: &str = "062a5e5b2d41653b1c8b07888eda1a765e421f49";
const ORACLE_V3_TANTIVY_VERSION: &str = "0.27.0";
const ORACLE_V3_TANTIVY_SOURCE: &str = "git+https://github.com/quickwit-oss/tantivy?rev=1f32c1a8af0eb9d68bd3f5576caf20941364b657#1f32c1a8af0eb9d68bd3f5576caf20941364b657";
const ORACLE_V3_TANTIVY_CHECKSUM_SHA256: &str =
    "db62510712cc8d0a776d35af8e5bd18565b0d3bc466299202d775ae75aa11aa1";
const ORACLE_V3_LEXICAL_PACKAGE: &str = "frankensearch-lexical";
const ORACLE_V3_LEXICAL_PACKAGE_VERSION: &str = "0.2.1";
const ORACLE_V3_LEXICAL_CONTRACT_AUDIT_REVISION: &str = "062a5e5b2d41653b1c8b07888eda1a765e421f49";
// v4 (gh#416): crates.io publication forbids git dependencies, so the oracle
// moved from the v3 git 0.27-dev pin back to the same registry 0.26.1 artifact
// the frozen v2 record described (identical checksum), now wrapped by
// frankensearch-lexical 0.2.2. The v3 line is retained decode-only, exactly
// like v2: historical artifacts stay verifiable, but nothing new admits under
// the git dependency.
const ORACLE_V4_TANTIVY_VERSION: &str = "0.26.1";
const ORACLE_V4_TANTIVY_SOURCE: &str = "registry+https://github.com/rust-lang/crates.io-index";
const ORACLE_V4_TANTIVY_CHECKSUM_SHA256: &str =
    "edde6a10743fff00a4e1a8c9ef020bf5f3cbad301b7d2d39f2b07f123c4eac07";
const ORACLE_V4_LEXICAL_PACKAGE: &str = "frankensearch-lexical";
const ORACLE_V4_LEXICAL_PACKAGE_VERSION: &str = "0.2.2";
const ORACLE_V4_LEXICAL_CONTRACT_AUDIT_REVISION: &str = "062a5e5b2d41653b1c8b07888eda1a765e421f49";
// v5: the gh-39 facade release (b31fa58f) bumped the oracle wrapper to
// frankensearch-lexical 0.2.3. Audit of the wrapper between the v4 mint
// (4329dad8) and that revision: Cargo.toml version only, plus assertion-style
// and lint-drift edits in lib.rs (bf4c6f5e, 099faccd) — no contract surface
// change. The registry tantivy artifact is byte-identical to v4 (same
// checksum). v4 joins v2/v3 as a retained decode-only line: historical
// artifacts stay verifiable, but nothing new admits under the 0.2.2 wrapper.
pub const CURRENT_ORACLE_TANTIVY_VERSION: &str = "0.27.0";
const ORACLE_V5_TANTIVY_VERSION: &str = "0.26.1";
const ORACLE_V5_TANTIVY_SOURCE: &str = "registry+https://github.com/rust-lang/crates.io-index";
const ORACLE_V5_TANTIVY_CHECKSUM_SHA256: &str =
    "edde6a10743fff00a4e1a8c9ef020bf5f3cbad301b7d2d39f2b07f123c4eac07";
const ORACLE_V5_LEXICAL_PACKAGE: &str = "frankensearch-lexical";
const ORACLE_V5_LEXICAL_PACKAGE_VERSION: &str = "0.2.3";
const ORACLE_V5_LEXICAL_CONTRACT_AUDIT_REVISION: &str = "b31fa58fec3dafbdd279556d513a5803e2bc2948";
// v6 (bd-pjvl1, e6394bc8): the oracle wrapper's observation surface changed —
// OracleQueryObservation now carries the full expanded_hits prefix and a
// searcher_sha256 over the pinned searcher (tantivy-oracle feature only).
// Package version (0.2.3) and the registry tantivy artifact are unchanged;
// the audit revision moves to the commit that changed the surface. v5 joins
// v2/v3/v4 as a retained decode-only line.
const ORACLE_V6_TANTIVY_VERSION: &str = "0.26.1";
const ORACLE_V6_TANTIVY_SOURCE: &str = "registry+https://github.com/rust-lang/crates.io-index";
const ORACLE_V6_TANTIVY_CHECKSUM_SHA256: &str =
    "edde6a10743fff00a4e1a8c9ef020bf5f3cbad301b7d2d39f2b07f123c4eac07";
const ORACLE_V6_LEXICAL_PACKAGE: &str = "frankensearch-lexical";
const ORACLE_V6_LEXICAL_PACKAGE_VERSION: &str = "0.2.3";
const ORACLE_V6_LEXICAL_CONTRACT_AUDIT_REVISION: &str = "e6394bc808f00313db077aabb1729a7db27b3490";
// v7 (fsfs 1.10.0 / crates 0.5.0): lexical 0.2.5 adds writer-free read-only
// opening, typed write refusal for those handles, and a diagnostic parse-tree
// accessor. The shipping parser, scoring and oracle observation bodies remain
// unchanged from e6394bc8; ordinary/oracle constructors still create writers.
// sha2 is now optional but remains enabled by tantivy-oracle. The exact registry
// Tantivy artifact is unchanged. The audit binds the final wrapper bytes at
// 1b67c0cb; v6 remains exact decode-only evidence and cannot admit new runs.
const ORACLE_V7_TANTIVY_VERSION: &str = "0.26.1";
const ORACLE_V7_TANTIVY_SOURCE: &str = "registry+https://github.com/rust-lang/crates.io-index";
const ORACLE_V7_TANTIVY_CHECKSUM_SHA256: &str =
    "edde6a10743fff00a4e1a8c9ef020bf5f3cbad301b7d2d39f2b07f123c4eac07";
const ORACLE_V7_LEXICAL_PACKAGE: &str = "frankensearch-lexical";
const ORACLE_V7_LEXICAL_PACKAGE_VERSION: &str = "0.2.5";
const ORACLE_V7_LEXICAL_CONTRACT_AUDIT_REVISION: &str = "1b67c0cb5cdeb6edeb8fa945b52da4d877215bef";
// v8 updates the registry oracle to Tantivy 0.26.2. The wrapper observation
// surface is unchanged; the new artifact checksum and domain distinguish new
// runs from every retained 0.26.1 record. v7 remains exact decode-only evidence.
const ORACLE_V8_TANTIVY_VERSION: &str = "0.26.2";
const ORACLE_V8_TANTIVY_SOURCE: &str = "registry+https://github.com/rust-lang/crates.io-index";
const ORACLE_V8_TANTIVY_CHECKSUM_SHA256: &str =
    "861facfabd71044968f364837f9a083b56464ba5a59079f88706ee5c451ca069";
const ORACLE_V8_LEXICAL_PACKAGE: &str = "frankensearch-lexical";
const ORACLE_V8_LEXICAL_PACKAGE_VERSION: &str = "0.2.5";
const ORACLE_V8_LEXICAL_CONTRACT_AUDIT_REVISION: &str = "1b67c0cb5cdeb6edeb8fa945b52da4d877215bef";
// v9 binds the 0.3.0 wrapper used by the Asupersync 0.5 release. Comparing
// 1b67c0cb with 347be73e changes only the wrapper package version; its source
// and observation contract are unchanged. v8 remains exact archival evidence.
const ORACLE_V9_LEXICAL_PACKAGE_VERSION: &str = "0.3.0";
const ORACLE_V9_LEXICAL_CONTRACT_AUDIT_REVISION: &str = "347be73ebad6d0172df99ec78c394e2095ece8a4";
// v10 binds the 0.3.1 release wrapper. The lexical crate diff from 347be73e
// to cf000487 changes only Cargo.toml's package version; its observation
// implementation and Tantivy artifact are unchanged. v9 remains archive-only.
const ORACLE_V10_LEXICAL_PACKAGE_VERSION: &str = "0.3.1";
const ORACLE_V10_LEXICAL_CONTRACT_AUDIT_REVISION: &str = "cf00048774c579a6e182a980ea5ec0f6b4c267a5";
// v11 binds the 0.3.2 wrapper, whose `cass_compat` query builder parses the
// cass#52 grammar (NOT > AND > OR, parentheses group, parity negation; GH #56).
// eb02741e is that audited observation implementation; the lexical crate diff
// from there to the 0.3.2 binding changes only Cargo.toml's package version.
// The Tantivy artifact is unchanged. v10 remains archive-only.
const ORACLE_V11_LEXICAL_PACKAGE_VERSION: &str = "0.3.2";
const ORACLE_V11_LEXICAL_CONTRACT_AUDIT_REVISION: &str = "eb02741e43f2d088227325cb58f9bc4241740a62";
// v12 binds the 0.4.0 wrapper of the 0.4 component release (its core
// dependency's public API broke). The lexical crate diff from eb02741e to this
// binding still changes only Cargo.toml's package version, so the audited
// observation implementation and the Tantivy artifact are v11's. v11 remains
// archive-only.
const ORACLE_V12_LEXICAL_PACKAGE_VERSION: &str = "0.4.0";
const ORACLE_V12_LEXICAL_CONTRACT_AUDIT_REVISION: &str = ORACLE_V11_LEXICAL_CONTRACT_AUDIT_REVISION;
// v13 binds the 0.5.0 wrapper of the 0.5 synchronized library release. Since
// eb02741e the `cass_compat` query builder changed in five fix(cass) commits
// (b94e54c7, c561521e, d224e43f, b103f2ed and 75c07326), and 56141d6b moved
// its content-prefix bound to module scope. 4ee2daab, lockfile-only, moved
// ctutils, rustls, rustls-webpki, webpki-roots, zstd, zstd-safe and zstd-sys
// in lexical's resolved dependencies to clear RUSTSEC advisories. 0ae53a65
// moved the workspace to asupersync 0.6.2 and rustix =1.1.6; lexical
// resolves asupersync 0.6.2 directly and rustix 1.1.6 through its
// dependencies. 6fe468dd added `TantivyIndex::delete_documents`, a batch
// deletion in one commit. dbd9c37c made `TantivyIndex::all_doc_ids` and
// `TantivyIndex::all_documents` return an error for a live document with no
// stored string ID instead of skipping it. 883272b0 made `TantivyIndex`
// rebuild its ordinal-to-ID table from the stored document IDs when it
// opens, keeping the ordinal sidecar only as a reservation hint. 13d9b37e
// imports that table's `SegmentId` from `tantivy::index`, where Tantivy
// 0.26.2 exports it. 29b6abf8 moved the fsqlite family to 0.5.0, which
// moves the libc that lexical resolves through its dependencies to 0.2.191.
// 29b6abf8 is the bound audit revision; the lexical crate diff from there
// to this binding changes only Cargo.toml's package version. The Tantivy
// artifact is unchanged. v12 remains archive-only.
const ORACLE_V13_LEXICAL_PACKAGE_VERSION: &str = "0.5.0";
const ORACLE_V13_LEXICAL_CONTRACT_AUDIT_REVISION: &str = "29b6abf84f9ba81837128223c901e372943c8756";
// v14 moves the oracle to the registry Tantivy 0.27.0 artifact, the first
// release whose lru dependency (^0.18.2) carries the RUSTSEC-2026-0253 fix.
// The wrapper compiles against 0.27.0 without source changes, so the package
// version and audit revision stay v13's; only the Tantivy artifact (version,
// checksum and hash domain) moves. v3 carried the same `0.27.0` label from a
// git pre-release with a different source and checksum, so the two records
// never alias. v13 remains archive-only.
const ORACLE_V14_TANTIVY_SOURCE: &str = "registry+https://github.com/rust-lang/crates.io-index";
const ORACLE_V14_TANTIVY_CHECKSUM_SHA256: &str =
    "ad1ebacf6bc124b741ffbfb088f9835cb55e1e2ff57e182e9219e3efa1377b97";
const LOCKED_TANTIVY_VERSION: &str = env!("QUILL_ORACLE_TANTIVY_VERSION");
const LOCKED_TANTIVY_SOURCE: &str = env!("QUILL_ORACLE_TANTIVY_SOURCE");
const LOCKED_TANTIVY_CHECKSUM_SHA256: &str = env!("QUILL_ORACLE_TANTIVY_CHECKSUM_SHA256");
const ORACLE_V2_DEPENDENCY_CONTRACT_HASH_DOMAIN: &[u8] =
    b"frankensearch/quill/oracle-dependency-contract/v2\0";
const ORACLE_V3_DEPENDENCY_CONTRACT_HASH_DOMAIN: &[u8] =
    b"frankensearch/quill/oracle-dependency-contract/v3\0";
const ORACLE_V4_DEPENDENCY_CONTRACT_HASH_DOMAIN: &[u8] =
    b"frankensearch/quill/oracle-dependency-contract/v4\0";
const ORACLE_V5_DEPENDENCY_CONTRACT_HASH_DOMAIN: &[u8] =
    b"frankensearch/quill/oracle-dependency-contract/v5\0";
const ORACLE_V6_DEPENDENCY_CONTRACT_HASH_DOMAIN: &[u8] =
    b"frankensearch/quill/oracle-dependency-contract/v6\0";
const ORACLE_V7_DEPENDENCY_CONTRACT_HASH_DOMAIN: &[u8] =
    b"frankensearch/quill/oracle-dependency-contract/v7\0";
const ORACLE_V8_DEPENDENCY_CONTRACT_HASH_DOMAIN: &[u8] =
    b"frankensearch/quill/oracle-dependency-contract/v8\0";
const ORACLE_V9_DEPENDENCY_CONTRACT_HASH_DOMAIN: &[u8] =
    b"frankensearch/quill/oracle-dependency-contract/v9\0";
const ORACLE_V10_DEPENDENCY_CONTRACT_HASH_DOMAIN: &[u8] =
    b"frankensearch/quill/oracle-dependency-contract/v10\0";
const ORACLE_V11_DEPENDENCY_CONTRACT_HASH_DOMAIN: &[u8] =
    b"frankensearch/quill/oracle-dependency-contract/v11\0";
const ORACLE_V12_DEPENDENCY_CONTRACT_HASH_DOMAIN: &[u8] =
    b"frankensearch/quill/oracle-dependency-contract/v12\0";
const ORACLE_V13_DEPENDENCY_CONTRACT_HASH_DOMAIN: &[u8] =
    b"frankensearch/quill/oracle-dependency-contract/v13\0";
const ORACLE_V14_DEPENDENCY_CONTRACT_HASH_DOMAIN: &[u8] =
    b"frankensearch/quill/oracle-dependency-contract/v14\0";
/// Exact `frankensearch-lexical` crate version resolved by this build.
pub const FRANKENSEARCH_LEXICAL_CRATE_VERSION: &str = env!("FRANKENSEARCH_LEXICAL_CRATE_VERSION");
const QUIVER_DIFFERENTIAL_FIXTURE_ID: &str = "quiver-postings-bitpack-scalar-wide-v1";
const Q1_FIXTURE_CATALOG_SHA256: [u8; 32] = [
    0x16, 0xd4, 0x4d, 0xf2, 0x13, 0x28, 0x25, 0xa5, 0x06, 0x7e, 0x49, 0x5c, 0xb5, 0x3d, 0x03, 0x38,
    0xe5, 0xca, 0x5a, 0xf1, 0xc8, 0xe7, 0xaa, 0x07, 0x4b, 0x80, 0x94, 0x8c, 0xf3, 0x80, 0x00, 0x9c,
];

/// Committed provenance contract for the shipping Tantivy oracle adapter.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OracleVersionContract {
    pub schema_version: u32,
    pub tantivy_version: String,
    pub tantivy_source: String,
    pub tantivy_checksum_sha256: String,
    pub lexical_package: String,
    pub lexical_package_version: String,
    /// Historical revision where the wrapper contract was independently
    /// audited. This is not the source identity of the executing producer.
    pub lexical_contract_audit_revision: String,
}

impl OracleVersionContract {
    /// Validate the self-contained current (v14) dependency record without
    /// consulting the current checkout, executable, manifest, or lockfile.
    ///
    /// # Errors
    ///
    /// Returns an error when any current package, source, checksum, or
    /// historical audit pin is malformed or changed.
    pub fn validate_stored_structure(&self) -> Result<(), GauntletError> {
        self.validate_structure(false)
    }

    /// Validate an exact historical dependency record while inspecting a
    /// committed, decode-only witness. This admits only the frozen v2 through
    /// v13 records in addition to the current v14 record; it never authorizes
    /// creation or admission under an old dependency.
    pub(crate) fn validate_retained_structure(&self) -> Result<(), GauntletError> {
        self.validate_structure(true)
    }

    #[expect(
        clippy::similar_names,
        reason = "one `matches_v<N>` binding per oracle contract schema version"
    )]
    fn validate_structure(&self, permit_retained_historical: bool) -> Result<(), GauntletError> {
        let matches_v2 = self.schema_version == 2
            && self.tantivy_version == ORACLE_V2_TANTIVY_VERSION
            && self.tantivy_source == ORACLE_V2_TANTIVY_SOURCE
            && self.tantivy_checksum_sha256 == ORACLE_V2_TANTIVY_CHECKSUM_SHA256
            && self.lexical_package == ORACLE_V2_LEXICAL_PACKAGE
            && self.lexical_package_version == ORACLE_V2_LEXICAL_PACKAGE_VERSION
            && self.lexical_contract_audit_revision == ORACLE_V2_LEXICAL_CONTRACT_AUDIT_REVISION;
        let matches_v3 = self.schema_version == 3
            && self.tantivy_version == ORACLE_V3_TANTIVY_VERSION
            && self.tantivy_source == ORACLE_V3_TANTIVY_SOURCE
            && self.tantivy_checksum_sha256 == ORACLE_V3_TANTIVY_CHECKSUM_SHA256
            && self.lexical_package == ORACLE_V3_LEXICAL_PACKAGE
            && self.lexical_package_version == ORACLE_V3_LEXICAL_PACKAGE_VERSION
            && self.lexical_contract_audit_revision == ORACLE_V3_LEXICAL_CONTRACT_AUDIT_REVISION;
        let matches_v4 = self.schema_version == 4
            && self.tantivy_version == ORACLE_V4_TANTIVY_VERSION
            && self.tantivy_source == ORACLE_V4_TANTIVY_SOURCE
            && self.tantivy_checksum_sha256 == ORACLE_V4_TANTIVY_CHECKSUM_SHA256
            && self.lexical_package == ORACLE_V4_LEXICAL_PACKAGE
            && self.lexical_package_version == ORACLE_V4_LEXICAL_PACKAGE_VERSION
            && self.lexical_contract_audit_revision == ORACLE_V4_LEXICAL_CONTRACT_AUDIT_REVISION;
        let matches_v5 = self.schema_version == 5
            && self.tantivy_version == ORACLE_V5_TANTIVY_VERSION
            && self.tantivy_source == ORACLE_V5_TANTIVY_SOURCE
            && self.tantivy_checksum_sha256 == ORACLE_V5_TANTIVY_CHECKSUM_SHA256
            && self.lexical_package == ORACLE_V5_LEXICAL_PACKAGE
            && self.lexical_package_version == ORACLE_V5_LEXICAL_PACKAGE_VERSION
            && self.lexical_contract_audit_revision == ORACLE_V5_LEXICAL_CONTRACT_AUDIT_REVISION;
        let matches_v6 = self.schema_version == 6
            && self.tantivy_version == ORACLE_V6_TANTIVY_VERSION
            && self.tantivy_source == ORACLE_V6_TANTIVY_SOURCE
            && self.tantivy_checksum_sha256 == ORACLE_V6_TANTIVY_CHECKSUM_SHA256
            && self.lexical_package == ORACLE_V6_LEXICAL_PACKAGE
            && self.lexical_package_version == ORACLE_V6_LEXICAL_PACKAGE_VERSION
            && self.lexical_contract_audit_revision == ORACLE_V6_LEXICAL_CONTRACT_AUDIT_REVISION;
        let matches_v7 = self.schema_version == 7
            && self.tantivy_version == ORACLE_V7_TANTIVY_VERSION
            && self.tantivy_source == ORACLE_V7_TANTIVY_SOURCE
            && self.tantivy_checksum_sha256 == ORACLE_V7_TANTIVY_CHECKSUM_SHA256
            && self.lexical_package == ORACLE_V7_LEXICAL_PACKAGE
            && self.lexical_package_version == ORACLE_V7_LEXICAL_PACKAGE_VERSION
            && self.lexical_contract_audit_revision == ORACLE_V7_LEXICAL_CONTRACT_AUDIT_REVISION;
        let matches_v8 = self.schema_version == 8
            && self.tantivy_version == ORACLE_V8_TANTIVY_VERSION
            && self.tantivy_source == ORACLE_V8_TANTIVY_SOURCE
            && self.tantivy_checksum_sha256 == ORACLE_V8_TANTIVY_CHECKSUM_SHA256
            && self.lexical_package == ORACLE_V8_LEXICAL_PACKAGE
            && self.lexical_package_version == ORACLE_V8_LEXICAL_PACKAGE_VERSION
            && self.lexical_contract_audit_revision == ORACLE_V8_LEXICAL_CONTRACT_AUDIT_REVISION;
        let matches_v9 = self.schema_version == 9
            && self.tantivy_version == ORACLE_V8_TANTIVY_VERSION
            && self.tantivy_source == ORACLE_V8_TANTIVY_SOURCE
            && self.tantivy_checksum_sha256 == ORACLE_V8_TANTIVY_CHECKSUM_SHA256
            && self.lexical_package == ORACLE_V8_LEXICAL_PACKAGE
            && self.lexical_package_version == ORACLE_V9_LEXICAL_PACKAGE_VERSION
            && self.lexical_contract_audit_revision == ORACLE_V9_LEXICAL_CONTRACT_AUDIT_REVISION;
        let matches_v10 = self.schema_version == 10
            && self.tantivy_version == ORACLE_V8_TANTIVY_VERSION
            && self.tantivy_source == ORACLE_V8_TANTIVY_SOURCE
            && self.tantivy_checksum_sha256 == ORACLE_V8_TANTIVY_CHECKSUM_SHA256
            && self.lexical_package == ORACLE_V8_LEXICAL_PACKAGE
            && self.lexical_package_version == ORACLE_V10_LEXICAL_PACKAGE_VERSION
            && self.lexical_contract_audit_revision == ORACLE_V10_LEXICAL_CONTRACT_AUDIT_REVISION;
        let matches_v11 = self.schema_version == 11
            && self.tantivy_version == ORACLE_V8_TANTIVY_VERSION
            && self.tantivy_source == ORACLE_V8_TANTIVY_SOURCE
            && self.tantivy_checksum_sha256 == ORACLE_V8_TANTIVY_CHECKSUM_SHA256
            && self.lexical_package == ORACLE_V8_LEXICAL_PACKAGE
            && self.lexical_package_version == ORACLE_V11_LEXICAL_PACKAGE_VERSION
            && self.lexical_contract_audit_revision == ORACLE_V11_LEXICAL_CONTRACT_AUDIT_REVISION;
        let matches_v12 = self.schema_version == 12
            && self.tantivy_version == ORACLE_V8_TANTIVY_VERSION
            && self.tantivy_source == ORACLE_V8_TANTIVY_SOURCE
            && self.tantivy_checksum_sha256 == ORACLE_V8_TANTIVY_CHECKSUM_SHA256
            && self.lexical_package == ORACLE_V8_LEXICAL_PACKAGE
            && self.lexical_package_version == ORACLE_V12_LEXICAL_PACKAGE_VERSION
            && self.lexical_contract_audit_revision == ORACLE_V12_LEXICAL_CONTRACT_AUDIT_REVISION;
        let matches_v13 = self.schema_version == 13
            && self.tantivy_version == ORACLE_V8_TANTIVY_VERSION
            && self.tantivy_source == ORACLE_V8_TANTIVY_SOURCE
            && self.tantivy_checksum_sha256 == ORACLE_V8_TANTIVY_CHECKSUM_SHA256
            && self.lexical_package == ORACLE_V8_LEXICAL_PACKAGE
            && self.lexical_package_version == ORACLE_V13_LEXICAL_PACKAGE_VERSION
            && self.lexical_contract_audit_revision == ORACLE_V13_LEXICAL_CONTRACT_AUDIT_REVISION;
        let matches_v14 = self.schema_version == 14
            && self.tantivy_version == CURRENT_ORACLE_TANTIVY_VERSION
            && self.tantivy_source == ORACLE_V14_TANTIVY_SOURCE
            && self.tantivy_checksum_sha256 == ORACLE_V14_TANTIVY_CHECKSUM_SHA256
            && self.lexical_package == ORACLE_V8_LEXICAL_PACKAGE
            && self.lexical_package_version == ORACLE_V13_LEXICAL_PACKAGE_VERSION
            && self.lexical_contract_audit_revision == ORACLE_V13_LEXICAL_CONTRACT_AUDIT_REVISION;
        if !(matches_v14
            || permit_retained_historical
                && (matches_v2
                    || matches_v3
                    || matches_v4
                    || matches_v5
                    || matches_v6
                    || matches_v7
                    || matches_v8
                    || matches_v9
                    || matches_v10
                    || matches_v11
                    || matches_v12
                    || matches_v13))
            || !is_lower_hex(&self.tantivy_checksum_sha256, 64)
            || !is_lower_hex(&self.lexical_contract_audit_revision, 40)
        {
            return Err(GauntletError::InvalidContract {
                reason: "stored oracle dependency contract is malformed or internally inconsistent"
                    .to_owned(),
            });
        }
        Ok(())
    }

    /// Validate that this v14 record describes the exact dependency resolved by
    /// the current producer build.
    pub(crate) fn validate_current_dependency(&self) -> Result<(), GauntletError> {
        self.validate_stored_structure()?;
        if self.tantivy_version != LOCKED_TANTIVY_VERSION
            || self.tantivy_source != LOCKED_TANTIVY_SOURCE
            || self.tantivy_checksum_sha256 != LOCKED_TANTIVY_CHECKSUM_SHA256
            || self.lexical_package_version != FRANKENSEARCH_LEXICAL_CRATE_VERSION
        {
            return Err(GauntletError::InvalidContract {
                reason: "embedded oracle dependency contract does not match the exact Cargo.lock resolution"
                    .to_owned(),
            });
        }
        #[cfg(feature = "tantivy-oracle")]
        if self.lexical_package_version
            != frankensearch_lexical::FRANKENSEARCH_LEXICAL_CRATE_VERSION
        {
            return Err(GauntletError::InvalidContract {
                reason: "embedded oracle wrapper version does not match the linked frankensearch-lexical crate"
                    .to_owned(),
            });
        }
        Ok(())
    }

    /// Domain-separated identity of the self-contained dependency record.
    pub(crate) fn identity_sha256(&self) -> Result<String, GauntletError> {
        self.validate_retained_structure()?;
        let hash_domain = match self.schema_version {
            2 => ORACLE_V2_DEPENDENCY_CONTRACT_HASH_DOMAIN,
            3 => ORACLE_V3_DEPENDENCY_CONTRACT_HASH_DOMAIN,
            4 => ORACLE_V4_DEPENDENCY_CONTRACT_HASH_DOMAIN,
            5 => ORACLE_V5_DEPENDENCY_CONTRACT_HASH_DOMAIN,
            6 => ORACLE_V6_DEPENDENCY_CONTRACT_HASH_DOMAIN,
            7 => ORACLE_V7_DEPENDENCY_CONTRACT_HASH_DOMAIN,
            8 => ORACLE_V8_DEPENDENCY_CONTRACT_HASH_DOMAIN,
            9 => ORACLE_V9_DEPENDENCY_CONTRACT_HASH_DOMAIN,
            10 => ORACLE_V10_DEPENDENCY_CONTRACT_HASH_DOMAIN,
            11 => ORACLE_V11_DEPENDENCY_CONTRACT_HASH_DOMAIN,
            12 => ORACLE_V12_DEPENDENCY_CONTRACT_HASH_DOMAIN,
            13 => ORACLE_V13_DEPENDENCY_CONTRACT_HASH_DOMAIN,
            14 => ORACLE_V14_DEPENDENCY_CONTRACT_HASH_DOMAIN,
            _ => unreachable!("validated oracle dependency contract has an unknown schema"),
        };
        let mut hasher = Sha256::new();
        hasher.update(hash_domain);
        hasher.update(serde_json::to_vec(self)?);
        Ok(lower_hex(&hasher.finalize()))
    }
}

/// One Q1 obligation with its executable enforcement surface.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Q1Fixture {
    pub id: String,
    pub status: String,
    pub enforcement: String,
    pub assertion: String,
}

/// Committed catalog of executable Q1 obligations and live internal differentials.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Q1FixtureCatalog {
    pub schema_version: u32,
    pub source_contract: String,
    pub fixtures: Vec<Q1Fixture>,
    pub internal_differentials: Vec<InternalDifferentialFixture>,
}

/// One registered same-engine kernel differential.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InternalDifferentialFixture {
    pub id: String,
    pub status: String,
    pub source_contract: String,
    pub enforcement: String,
    pub assertion: String,
}

/// Parse and validate the embedded oracle version contract.
///
/// # Errors
///
/// Returns an error when a pin is absent, malformed, or no longer exact.
pub fn oracle_version_contract() -> Result<OracleVersionContract, GauntletError> {
    let contract: OracleVersionContract = serde_json::from_str(ORACLE_VERSION_CONTRACT_JSON)?;
    contract.validate_current_dependency()?;
    Ok(contract)
}

/// Parse and validate the complete Q1 ownership catalog and live differentials.
///
/// # Errors
///
/// Returns an error when IDs are missing, duplicated, reordered, assigned an
/// unknown status, or when any normative Q1 obligation is not executable.
pub fn q1_fixture_catalog() -> Result<Q1FixtureCatalog, GauntletError> {
    let catalog: Q1FixtureCatalog = serde_json::from_str(Q1_FIXTURE_CATALOG_JSON)?;
    let catalog_hash = Sha256::digest(Q1_FIXTURE_CATALOG_JSON.as_bytes());
    const EXPECTED: [&str; 8] = [
        "Q1-OB1", "Q1-OB2a", "Q1-OB2b", "Q1-OB2c", "Q1-OB3", "Q1-OB4", "Q1-OB5", "Q1-OB6",
    ];
    const EXPECTED_STATUSES: [&str; 8] = [
        "executable",
        "executable",
        "executable",
        "executable",
        "executable",
        "executable",
        "executable",
        "executable",
    ];
    let ids = catalog
        .fixtures
        .iter()
        .map(|fixture| fixture.id.as_str())
        .collect::<Vec<_>>();
    let statuses = catalog
        .fixtures
        .iter()
        .map(|fixture| fixture.status.as_str())
        .collect::<Vec<_>>();
    let unique = ids.iter().copied().collect::<BTreeSet<_>>();
    let internal = catalog.internal_differentials.as_slice();
    // ubs:ignore — this SHA-256 pins public fixture bytes, not a secret or authenticator.
    if catalog_hash.as_slice() != Q1_FIXTURE_CATALOG_SHA256
        || catalog.schema_version != 1
        || catalog.source_contract
            != "docs/contracts/quill-q1-docid-discipline.md#6-obligations-each-becomes-a-gauntlet-fixture"
        || ids != EXPECTED
        || statuses != EXPECTED_STATUSES
        || unique.len() != EXPECTED.len()
        || catalog.fixtures.iter().any(|fixture| {
            !matches!(fixture.status.as_str(), "executable" | "deferred")
                || fixture.enforcement.is_empty()
                || fixture.assertion.is_empty()
        })
        || internal.len() != 1
        || internal[0].id != QUIVER_DIFFERENTIAL_FIXTURE_ID
        || internal[0].status != "executable"
        || internal[0].source_contract != "docs/contracts/fslx-format-registry.md#52-postings"
        || internal[0].enforcement.is_empty()
        || internal[0].assertion.is_empty()
    {
        return Err(GauntletError::InvalidContract {
            reason: "fixture catalog must contain eight ordered executable Q1 rows plus the executable Quiver differential"
                .to_owned(),
        });
    }
    Ok(catalog)
}

/// Execute the bounded Q1 sub-fixtures owned by G1a and E3.5.
///
/// This exercises a real three-segment concat path, rejects a manifest-order
/// violation, binds and verifies the merged successor, and compares live
/// identity and query behavior before and after publication. The exhaustive
/// raw-codec shapes named by the catalog remain inline Quiver fixtures so this
/// runner does not duplicate the 1-through-127 partial-block sweep.
///
/// # Errors
///
/// Returns a contract error if interval validation, merge/reopen equivalence,
/// identity rebuilding, query invariance, lease disjointness, boundary
/// cutting, burn accounting, or watermark monotonicity regresses.
pub async fn run_q1_live_fixtures(cx: &Cx) -> Result<Vec<String>, GauntletError> {
    use frankensearch_quill::scribe::{DOCID_LEASE_BLOCK, DocIdAllocator};
    use frankensearch_quill::{
        CURRENT_ENGINE_VERSION, DEFAULT_SCHEMA, Manifest, ManifestSegment, TombstoneSet,
    };

    let schema_id = DEFAULT_SCHEMA
        .schema_id()
        .map_err(|error| GauntletError::InvalidContract {
            reason: format!("default schema is invalid while running Q1 fixtures: {error}"),
        })?;
    let segment = |segment_id, seal_seq, docid_lo, docid_hi| ManifestSegment {
        segment_id,
        seal_seq,
        file_len: 1,
        file_xxh3: segment_id,
        docid_lo,
        docid_hi,
        doc_count: 1,
        tombstones: TombstoneSet::new(),
    };
    let mut manifest = Manifest {
        generation: 2,
        docid_high_watermark: 2 * DOCID_LEASE_BLOCK,
        schema_id,
        engine_version: CURRENT_ENGINE_VERSION,
        flags: 0,
        last_publish_unix_s: 0,
        segments: vec![
            segment(1, 1, 0, 1),
            segment(2, 2, DOCID_LEASE_BLOCK, DOCID_LEASE_BLOCK + 1),
        ],
        field_stats: Vec::new(),
    };
    manifest
        .validate()
        .map_err(|error| GauntletError::InvalidContract {
            reason: format!("Q1-OB1 valid disjoint intervals failed: {error}"),
        })?;
    manifest.segments[1].docid_lo = 0;
    if manifest.validate().is_ok() {
        return Err(GauntletError::InvalidContract {
            reason: "Q1-OB1 admitted overlapping segment intervals".to_owned(),
        });
    }

    let mut allocator = DocIdAllocator::open(0, 2).map_err(q1_allocator_error)?;
    let first = allocator.alloc_batch(0, 10).map_err(q1_allocator_error)?;
    let second = allocator.alloc_batch(1, 10).map_err(q1_allocator_error)?;
    if first.spans()[0].global_end() > second.spans()[0].global_first() {
        return Err(GauntletError::InvalidContract {
            reason: "Q1-OB5 granted overlapping concurrent leases".to_owned(),
        });
    }
    let lease_batch =
        u32::try_from(DOCID_LEASE_BLOCK).map_err(|_| GauntletError::InvalidContract {
            reason: "Q1 lease block does not fit the batch-allocation contract".to_owned(),
        })?;
    let boundary = allocator
        .alloc_batch(0, lease_batch)
        .map_err(q1_allocator_error)?;
    if !boundary.crossed_lease() {
        return Err(GauntletError::InvalidContract {
            reason: "Q1-OB5 did not cut an allocation at lease exhaustion".to_owned(),
        });
    }
    let burn = allocator.end_session();
    if burn.total_burned == 0 || burn.final_watermark < 2 * DOCID_LEASE_BLOCK {
        return Err(GauntletError::InvalidContract {
            reason: "Q1-OB5 failed burn accounting or watermark monotonicity".to_owned(),
        });
    }
    let mut next = DocIdAllocator::open(burn.final_watermark, 1).map_err(q1_allocator_error)?;
    let next_batch = next.alloc_batch(0, 1).map_err(q1_allocator_error)?;
    if next_batch.spans()[0].global_first() < burn.final_watermark {
        return Err(GauntletError::InvalidContract {
            reason: "Q1-OB5 reused a burned document-id tail".to_owned(),
        });
    }

    let mut completed = vec!["Q1-OB1/manifest-overlap".to_owned()];
    completed.extend(run_q1_concat_merge_fixture(cx).await?);
    completed.push("Q1-OB5/allocator-boundary".to_owned());
    Ok(completed)
}

async fn run_q1_concat_merge_fixture(cx: &Cx) -> Result<Vec<String>, GauntletError> {
    use frankensearch_core::IndexableDocument;
    use frankensearch_quill::{
        ConcatMergeError, KeeperError, QuillConfig, QuillIndex, QuillIndexError, SectionKind,
    };

    let config = QuillConfig {
        deterministic_ingest: true,
        ..QuillConfig::default()
    };
    let mut index = QuillIndex::in_memory(config.clone())
        .map_err(|error| q1_merge_error("create deterministic index", error))?;
    let batches = [
        vec![
            IndexableDocument::new("merge-a1", "shared alpha exact phrase")
                .with_title("Alpha segment")
                .with_metadata("batch", "a"),
            IndexableDocument::new("merge-a2", "shared common anchor")
                .with_title("Common alpha")
                .with_metadata("batch", "a"),
        ],
        vec![
            IndexableDocument::new("merge-b1", "shared beta exact phrase")
                .with_title("Beta segment")
                .with_metadata("batch", "b"),
            IndexableDocument::new("merge-b2", "common beta anchor")
                .with_title("Common beta")
                .with_metadata("batch", "b"),
        ],
        vec![
            IndexableDocument::new("merge-c1", "shared gamma exact phrase")
                .with_title("Gamma segment")
                .with_metadata("batch", "c"),
            IndexableDocument::new("merge-c2", "common gamma anchor")
                .with_title("Common gamma")
                .with_metadata("batch", "c"),
        ],
        vec![
            IndexableDocument::new("merge-d1", "shared delta exact phrase")
                .with_title("Delta segment")
                .with_metadata("batch", "d"),
            IndexableDocument::new("merge-d2", "common delta anchor")
                .with_title("Common delta")
                .with_metadata("batch", "d"),
        ],
    ];
    for (batch_index, documents) in batches.iter().enumerate() {
        index
            .index_documents(cx, documents)
            .await
            .map_err(|error| q1_merge_error("index source batch", error))?;
        index
            .commit(cx)
            .await
            .map_err(|error| q1_merge_error("commit source batch", error))?;
        if batch_index == 1 {
            let first_stage_source_ids = index
                .snapshot()?
                .segments()
                .iter()
                .map(|segment| segment.manifest().segment_id)
                .collect::<Vec<_>>();
            if first_stage_source_ids.len() != 2 {
                return Err(GauntletError::InvalidContract {
                    reason: format!(
                        "Q1 E3.5 expected two first-stage source segments, got {}",
                        first_stage_source_ids.len()
                    ),
                });
            }
            let first_stage_output_segment_id = [
                0xe34f_0000_0000_0001,
                0xe34f_0000_0000_0002,
                0xe34f_0000_0000_0003,
                0xe34f_0000_0000_0004,
            ]
            .into_iter()
            .find(|candidate| !first_stage_source_ids.contains(candidate))
            .ok_or_else(|| GauntletError::InvalidContract {
                reason: "Q1 E3.5 could not choose a first-stage fixture segment id".to_owned(),
            })?;
            // A single writer's merge safely retains its live lease, and a
            // reopened single-shard writer continues at the exact docid
            // frontier (bd-k07zw), so neither leaves a gap. Reopen with two
            // ingest shards instead: batch c fills the frontier lease, and
            // when batch d's shard is granted a lease, c's lease claims the
            // rest of its block. That unused tail is a real burned gap inside
            // the final merge hull.
            index
                .concat_merge(
                    cx,
                    &first_stage_source_ids,
                    first_stage_output_segment_id,
                    1_700_000_034,
                )
                .await
                .map_err(|error| q1_merge_error("publish first-stage concat merge", error))?;
            index = QuillIndex::from_in_memory_snapshot(
                index.snapshot()?.as_ref().clone(),
                QuillConfig {
                    deterministic_ingest: false,
                    max_ingest_shards: 2,
                    ..config.clone()
                },
            )
            .map_err(|error| q1_merge_error("reopen first-stage snapshot", error))?;
        }
    }

    let source_ids = index
        .snapshot()?
        .segments()
        .iter()
        .map(|segment| segment.manifest().segment_id)
        .collect::<Vec<_>>();
    if source_ids.len() != 3 {
        return Err(GauntletError::InvalidContract {
            reason: format!(
                "Q1 E3.5 expected three committed source segments, got {}",
                source_ids.len()
            ),
        });
    }
    for segment in index.snapshot()?.segments() {
        segment
            .verify()
            .map_err(|error| q1_merge_error("verify source segment", error))?;
    }

    let before_snapshot = index.snapshot()?;
    let before_manifest = &before_snapshot.loaded_manifest().manifest;
    let before_generation = before_manifest.generation;
    let before_watermark = before_manifest.docid_high_watermark;
    let before_field_stats = before_manifest.field_stats.clone();
    let before_at_seal_doc_count = index.snapshot()?.at_seal_doc_count();
    let before_live_doc_count = index.snapshot()?.doc_count();
    let first_hole = index
        .snapshot()?
        .segments()
        .windows(2)
        .find_map(|pair| {
            let left_hi = pair[0].manifest().docid_hi;
            let right_lo = pair[1].manifest().docid_lo;
            (left_hi < right_lo).then_some(left_hi)
        })
        .ok_or_else(|| GauntletError::InvalidContract {
            reason: format!(
                "Q1 E3.5 did not construct an interior burned lease tail (needs two ingest \
                 shards; available parallelism {})",
                std::thread::available_parallelism().map_or(1, usize::from)
            ),
        })?;
    let merged_docid_lo = index.snapshot()?.segments()[0].manifest().docid_lo;
    let merged_docid_hi = index.snapshot()?.segments()[2].manifest().docid_hi;

    const DOCUMENT_IDS: [&str; 8] = [
        "merge-a1", "merge-a2", "merge-b1", "merge-b2", "merge-c1", "merge-c2", "merge-d1",
        "merge-d2",
    ];
    let mut identity_rows = Vec::with_capacity(DOCUMENT_IDS.len());
    for document_id in DOCUMENT_IDS {
        let resolved = index
            .snapshot()?
            .resolve_document_id(document_id)
            .map_err(|error| q1_merge_error("resolve source identity", error))?
            .ok_or_else(|| GauntletError::InvalidContract {
                reason: format!("Q1 E3.5 source identity {document_id:?} is missing"),
            })?;
        identity_rows.push((document_id, resolved.global_docid));
    }

    const QUERIES: [&str; 4] = [
        "shared",
        "\"shared alpha\"",
        "shared AND beta",
        "alpha OR gamma",
    ];
    let mut before_queries = Vec::with_capacity(QUERIES.len());
    for query in QUERIES {
        let ranked = index
            .search_paginated(cx, query, 32, 0, true)
            .map_err(|error| q1_merge_error("run source query", error))?;
        let docids = index
            .collect_docids(cx, query)
            .map_err(|error| q1_merge_error("collect source docids", error))?;
        before_queries.push((query, ranked, docids));
    }

    let output_segment_id = [
        0xe350_0000_0000_0001,
        0xe350_0000_0000_0002,
        0xe350_0000_0000_0003,
        0xe350_0000_0000_0004,
    ]
    .into_iter()
    .find(|candidate| !source_ids.contains(candidate))
    .ok_or_else(|| GauntletError::InvalidContract {
        reason: "Q1 E3.5 could not choose a collision-free fixture segment id".to_owned(),
    })?;
    let rejected_order = [source_ids[0], source_ids[2]];
    let Err(rejection) = index
        .concat_merge(cx, &rejected_order, output_segment_id, 1_700_000_035)
        .await
    else {
        return Err(GauntletError::InvalidContract {
            reason: "Q1-OB1 admitted a nonconsecutive manifest source list".to_owned(),
        });
    };
    match &rejection {
        QuillIndexError::Keeper(KeeperError::ConcatMerge {
            source:
                ConcatMergeError::NonConsecutiveSources {
                    position,
                    expected,
                    actual,
                },
        }) if *position == 1 && *expected == source_ids[1] && *actual == source_ids[2] => {}
        _ => {
            return Err(GauntletError::InvalidContract {
                reason: format!(
                    "Q1-OB1 manifest-order violation returned the wrong diagnosis: {rejection}"
                ),
            });
        }
    }
    if index.snapshot()?.loaded_manifest().manifest.generation != before_generation
        || index
            .snapshot()?
            .segments()
            .iter()
            .map(|segment| segment.manifest().segment_id)
            .ne(source_ids.iter().copied())
    {
        return Err(GauntletError::InvalidContract {
            reason: "Q1-OB1 rejected merge mutated the committed snapshot".to_owned(),
        });
    }

    let merged = index
        .concat_merge(cx, &source_ids, output_segment_id, 1_700_000_035)
        .await
        .map_err(|error| q1_merge_error("publish valid concat merge", error))?;
    let expected_generation =
        before_generation
            .checked_add(1)
            .ok_or_else(|| GauntletError::InvalidContract {
                reason: "Q1 E3.5 source generation cannot advance".to_owned(),
            })?;
    let merged_manifest = &merged.loaded_manifest().manifest;
    let Some(merged_segment) = merged.segments().first() else {
        return Err(GauntletError::InvalidContract {
            reason: "Q1 E3.5 merged snapshot contains no segment".to_owned(),
        });
    };
    if merged.segments().len() != 1
        || merged_segment.manifest().segment_id != output_segment_id
        || merged_segment.manifest().docid_lo != merged_docid_lo
        || merged_segment.manifest().docid_hi != merged_docid_hi
        || merged_manifest.generation != expected_generation
        || merged_manifest.docid_high_watermark != before_watermark
        || merged_manifest.field_stats != before_field_stats
        || merged.at_seal_doc_count() != before_at_seal_doc_count
        || merged.doc_count() != before_live_doc_count
    {
        return Err(GauntletError::InvalidContract {
            reason:
                "Q1-OB2a merged successor changed range, generation, statistics, or document counts"
                    .to_owned(),
        });
    }
    merged_segment
        .verify()
        .map_err(|error| q1_merge_error("verify rebound merged segment", error))?;
    for section in [
        SectionKind::POSTINGS,
        SectionKind::POSITIONS,
        SectionKind::BLOCKMAX,
        SectionKind::IDMAP,
        SectionKind::IDHASH,
        SectionKind::STOREDMETA,
        SectionKind::STATS,
    ] {
        if merged_segment
            .section(section)
            .map_err(|error| q1_merge_error("open merged section", error))?
            .is_none()
        {
            return Err(GauntletError::InvalidContract {
                reason: format!("Q1 E3.5 merged segment omitted {section:?}"),
            });
        }
    }

    for (document_id, global_docid) in identity_rows {
        let resolved = index
            .snapshot()?
            .resolve_document_id(document_id)
            .map_err(|error| q1_merge_error("resolve merged identity", error))?
            .ok_or_else(|| GauntletError::InvalidContract {
                reason: format!("Q1-OB2c merged identity {document_id:?} is missing"),
            })?;
        let materialized = index
            .snapshot()?
            .materialize_document_id(global_docid)
            .map(|value| value.to_string());
        if resolved.global_docid != global_docid
            || resolved.segment_id != output_segment_id
            || materialized.as_deref() != Some(document_id)
        {
            return Err(GauntletError::InvalidContract {
                reason: format!(
                    "Q1-OB2c identity {document_id:?} changed representative across merge"
                ),
            });
        }
    }
    let first_hole = u32::try_from(first_hole).map_err(|_| GauntletError::InvalidContract {
        reason: "Q1 E3.5 source hole does not fit the public docid domain".to_owned(),
    })?;
    if index
        .snapshot()?
        .materialize_document_id(first_hole)
        .is_some()
    {
        return Err(GauntletError::InvalidContract {
            reason: "Q1-OB2c merged IDMAP filled a burned lease tail".to_owned(),
        });
    }

    for (query, before_ranked, before_docids) in before_queries {
        let after_ranked = index
            .search_paginated(cx, query, 32, 0, true)
            .map_err(|error| q1_merge_error("run merged query", error))?;
        let after_docids = index
            .collect_docids(cx, query)
            .map_err(|error| q1_merge_error("collect merged docids", error))?;
        if after_ranked != before_ranked || after_docids != before_docids {
            return Err(GauntletError::InvalidContract {
                reason: format!("Q1-OB3 query {query:?} changed across concat merge"),
            });
        }
    }

    Ok(vec![
        "Q1-OB1/merge-bound-consecutive".to_owned(),
        "Q1-OB2a/merge-reopen-equivalence".to_owned(),
        "Q1-OB2b/bounded-live-concat".to_owned(),
        "Q1-OB2c/identity-rebuild-reopen".to_owned(),
        "Q1-OB3/query-invariance".to_owned(),
    ])
}

fn q1_allocator_error(error: impl std::fmt::Display) -> GauntletError {
    GauntletError::InvalidContract {
        reason: format!("Q1 live allocator fixture failed: {error}"),
    }
}

fn q1_merge_error(context: &str, error: impl std::fmt::Display) -> GauntletError {
    GauntletError::InvalidContract {
        reason: format!("Q1 E3.5 {context} failed: {error}"),
    }
}

fn is_lower_hex(value: &str, width: usize) -> bool {
    value.len() == width
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn lower_hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;

    let mut output = String::with_capacity(bytes.len().saturating_mul(2));
    for byte in bytes {
        let _ = write!(output, "{byte:02x}");
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;
    use frankensearch_quill::quiver::differential::{
        BitpackError, FIXTURE_ID, SPEC_SECTION, pack_values, unpack_scalar_into, unpack_wide_into,
    };

    fn bitpack_fixture_values(width: u8, count: usize) -> Vec<u32> {
        let mask = match width {
            0 => 0,
            32 => u32::MAX,
            _ => (1_u32 << width) - 1,
        };
        let mut state = 0x9e37_79b9_u32
            ^ u32::from(width)
            ^ u32::try_from(count).expect("fixture count fits in u32");
        let mut values = Vec::with_capacity(count);
        for _ in 0..count {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            values.push(state & mask);
        }
        if let Some(first) = values.first_mut() {
            *first = 0;
        }
        if let Some(last) = values.last_mut() {
            *last = mask;
        }
        values
    }

    fn matching_decode_error(input: &[u8], width: u8, count: usize) -> BitpackError {
        let untouched = vec![0xa5a5_a5a5; count];
        let mut scalar = untouched.clone();
        let mut wide = untouched.clone();
        let scalar_result = unpack_scalar_into(input, width, &mut scalar);
        let wide_result = unpack_wide_into(input, width, &mut wide);
        assert_eq!(scalar_result, wide_result, "typed error mismatch");
        assert_eq!(scalar, untouched, "scalar mutated output before rejecting");
        assert_eq!(wide, untouched, "wide mutated output before rejecting");
        scalar_result.expect_err("malformed fixture must be rejected")
    }

    #[test]
    fn embedded_oracle_contract_matches_exact_lock_resolution() {
        let contract = oracle_version_contract().expect("valid oracle contract");
        assert_eq!(contract.tantivy_version, LOCKED_TANTIVY_VERSION);
        assert_eq!(contract.tantivy_source, LOCKED_TANTIVY_SOURCE);
        assert_eq!(
            contract.tantivy_checksum_sha256,
            LOCKED_TANTIVY_CHECKSUM_SHA256
        );
        assert_eq!(
            contract.lexical_package_version,
            FRANKENSEARCH_LEXICAL_CRATE_VERSION
        );
        assert_eq!(contract.lexical_contract_audit_revision.len(), 40);
        contract
            .validate_stored_structure()
            .expect("stored v10 contract is self-contained");
        contract
            .validate_current_dependency()
            .expect("stored contract matches current lock resolution");
    }

    #[test]
    fn stored_oracle_contract_rejects_every_mutated_field() {
        let contract = oracle_version_contract().expect("valid oracle contract");
        let mut mutations = Vec::new();

        let mut mutated = contract.clone();
        mutated.schema_version = 2;
        mutations.push(mutated);
        let mut mutated = contract.clone();
        // 0.27.0 is the current version, so a version mutation must move
        // elsewhere — the retired v13 registry label is the realistic
        // substitution.
        mutated.tantivy_version = ORACLE_V8_TANTIVY_VERSION.to_owned();
        mutations.push(mutated);
        let mut mutated = contract.clone();
        mutated.tantivy_source = "git+https://example.invalid/tantivy".to_owned();
        mutations.push(mutated);
        let mut mutated = contract.clone();
        mutated.tantivy_checksum_sha256 = "0".repeat(64);
        mutations.push(mutated);
        let mut mutated = contract.clone();
        mutated.lexical_package = "lookalike-lexical".to_owned();
        mutations.push(mutated);
        let mut mutated = contract.clone();
        mutated.lexical_package_version = "0.2.0".to_owned();
        mutations.push(mutated);
        let mut mutated = contract;
        mutated.lexical_contract_audit_revision = "f".repeat(40);
        mutations.push(mutated);

        for mutation in mutations {
            assert!(
                mutation.validate_stored_structure().is_err(),
                "mutated stored dependency contract was accepted: {mutation:?}"
            );
        }
    }

    #[test]
    fn retained_v2_oracle_contract_is_exact_but_never_current() {
        let retained = OracleVersionContract {
            schema_version: 2,
            tantivy_version: ORACLE_V2_TANTIVY_VERSION.to_owned(),
            tantivy_source: ORACLE_V2_TANTIVY_SOURCE.to_owned(),
            tantivy_checksum_sha256: ORACLE_V2_TANTIVY_CHECKSUM_SHA256.to_owned(),
            lexical_package: ORACLE_V2_LEXICAL_PACKAGE.to_owned(),
            lexical_package_version: ORACLE_V2_LEXICAL_PACKAGE_VERSION.to_owned(),
            lexical_contract_audit_revision: ORACLE_V2_LEXICAL_CONTRACT_AUDIT_REVISION.to_owned(),
        };

        retained
            .validate_retained_structure()
            .expect("the committed v2 dependency record remains decode-only evidence");
        assert!(retained.validate_stored_structure().is_err());
        assert!(retained.validate_current_dependency().is_err());
        assert_eq!(
            retained.identity_sha256().expect("retained v2 identity"),
            "58988c117389e3222fc6c2202d311fc70158ef0e65e069100181be5fd98d3ba3",
            "retained evidence must keep the v2 domain used by committed ledger records",
        );

        let mut substituted = retained;
        substituted.tantivy_checksum_sha256 = "0".repeat(64);
        assert!(substituted.validate_retained_structure().is_err());
        assert!(substituted.identity_sha256().is_err());
    }

    #[test]
    fn retained_v3_oracle_contract_is_exact_but_never_current() {
        let retained = OracleVersionContract {
            schema_version: 3,
            tantivy_version: ORACLE_V3_TANTIVY_VERSION.to_owned(),
            tantivy_source: ORACLE_V3_TANTIVY_SOURCE.to_owned(),
            tantivy_checksum_sha256: ORACLE_V3_TANTIVY_CHECKSUM_SHA256.to_owned(),
            lexical_package: ORACLE_V3_LEXICAL_PACKAGE.to_owned(),
            lexical_package_version: ORACLE_V3_LEXICAL_PACKAGE_VERSION.to_owned(),
            lexical_contract_audit_revision: ORACLE_V3_LEXICAL_CONTRACT_AUDIT_REVISION.to_owned(),
        };

        retained
            .validate_retained_structure()
            .expect("the committed v3 dependency record remains decode-only evidence");
        assert!(retained.validate_stored_structure().is_err());
        assert!(retained.validate_current_dependency().is_err());
        assert_eq!(
            retained.identity_sha256().expect("retained v3 identity"),
            "f85cb172b2e16d98bb80b067add5478294ef2618b6fa36c4a9de5dc7316f6f1f",
            "retained evidence must keep the v3 domain used by committed ledger records",
        );

        let mut substituted = retained;
        substituted.tantivy_source = ORACLE_V4_TANTIVY_SOURCE.to_owned();
        assert!(substituted.validate_retained_structure().is_err());
        assert!(substituted.identity_sha256().is_err());
    }

    #[test]
    fn retained_v4_oracle_contract_is_exact_but_never_current() {
        let retained = OracleVersionContract {
            schema_version: 4,
            tantivy_version: ORACLE_V4_TANTIVY_VERSION.to_owned(),
            tantivy_source: ORACLE_V4_TANTIVY_SOURCE.to_owned(),
            tantivy_checksum_sha256: ORACLE_V4_TANTIVY_CHECKSUM_SHA256.to_owned(),
            lexical_package: ORACLE_V4_LEXICAL_PACKAGE.to_owned(),
            lexical_package_version: ORACLE_V4_LEXICAL_PACKAGE_VERSION.to_owned(),
            lexical_contract_audit_revision: ORACLE_V4_LEXICAL_CONTRACT_AUDIT_REVISION.to_owned(),
        };

        retained
            .validate_retained_structure()
            .expect("the committed v4 dependency record remains decode-only evidence");
        assert!(retained.validate_stored_structure().is_err());
        assert!(retained.validate_current_dependency().is_err());
        assert_eq!(
            retained.identity_sha256().expect("retained v4 identity"),
            "b4f07a5bb537796cd0b201d807df10110d55542cfd6b2a923094bbbeff6db52d",
            "retained evidence must keep the v4 domain used by committed ledger records",
        );

        // The only difference between v4 and v5 is the wrapper line; a v4
        // record relabelled with the v5 wrapper version is neither.
        let mut substituted = retained;
        substituted.lexical_package_version = ORACLE_V5_LEXICAL_PACKAGE_VERSION.to_owned();
        assert!(substituted.validate_retained_structure().is_err());
        assert!(substituted.identity_sha256().is_err());
    }

    #[test]
    fn retained_v5_oracle_contract_is_exact_but_never_current() {
        let retained = OracleVersionContract {
            schema_version: 5,
            tantivy_version: ORACLE_V5_TANTIVY_VERSION.to_owned(),
            tantivy_source: ORACLE_V5_TANTIVY_SOURCE.to_owned(),
            tantivy_checksum_sha256: ORACLE_V5_TANTIVY_CHECKSUM_SHA256.to_owned(),
            lexical_package: ORACLE_V5_LEXICAL_PACKAGE.to_owned(),
            lexical_package_version: ORACLE_V5_LEXICAL_PACKAGE_VERSION.to_owned(),
            lexical_contract_audit_revision: ORACLE_V5_LEXICAL_CONTRACT_AUDIT_REVISION.to_owned(),
        };

        retained
            .validate_retained_structure()
            .expect("the committed v5 dependency record remains decode-only evidence");
        assert!(retained.validate_stored_structure().is_err());
        assert!(retained.validate_current_dependency().is_err());
        assert_eq!(
            retained.identity_sha256().expect("retained v5 identity"),
            "9d8f1b35bc287c7b3670394d9ad4ef5018478b9d2d06c9d26b9a42b53c4c8dc6",
            "retained evidence must keep the v5 domain used by committed ledger records",
        );

        // v5 and v6 differ only in the audited wrapper revision (same package
        // version, same tantivy artifact); a v5 record relabelled with the v6
        // audit revision is neither.
        let mut substituted = retained;
        substituted.lexical_contract_audit_revision =
            ORACLE_V6_LEXICAL_CONTRACT_AUDIT_REVISION.to_owned();
        assert!(substituted.validate_retained_structure().is_err());
        assert!(substituted.identity_sha256().is_err());
    }

    #[test]
    fn retained_v6_oracle_contract_is_exact_but_never_current() {
        let retained = OracleVersionContract {
            schema_version: 6,
            tantivy_version: ORACLE_V6_TANTIVY_VERSION.to_owned(),
            tantivy_source: ORACLE_V6_TANTIVY_SOURCE.to_owned(),
            tantivy_checksum_sha256: ORACLE_V6_TANTIVY_CHECKSUM_SHA256.to_owned(),
            lexical_package: ORACLE_V6_LEXICAL_PACKAGE.to_owned(),
            lexical_package_version: ORACLE_V6_LEXICAL_PACKAGE_VERSION.to_owned(),
            lexical_contract_audit_revision: ORACLE_V6_LEXICAL_CONTRACT_AUDIT_REVISION.to_owned(),
        };
        retained
            .validate_retained_structure()
            .expect("the committed v6 dependency record remains decode-only evidence");
        assert!(retained.validate_stored_structure().is_err());
        assert!(retained.validate_current_dependency().is_err());
        assert_eq!(
            retained.identity_sha256().expect("retained v6 identity"),
            "523d8a96a58584eb254981ca315c05a4d4d99e07733d7306802b6c2835f9a3a1",
            "retained evidence must keep the exact v6 identity",
        );

        let mut encoded = serde_json::to_value(retained).expect("serialize retained v6");
        for (field, value) in [
            ("schema_version", serde_json::json!(7)),
            ("tantivy_version", serde_json::json!("0.27.0")),
            (
                "tantivy_source",
                serde_json::json!("git+https://example.invalid/tantivy"),
            ),
            ("tantivy_checksum_sha256", serde_json::json!("0".repeat(64))),
            ("lexical_package", serde_json::json!("lookalike-lexical")),
            (
                "lexical_package_version",
                serde_json::json!(ORACLE_V7_LEXICAL_PACKAGE_VERSION),
            ),
            (
                "lexical_contract_audit_revision",
                serde_json::json!(ORACLE_V7_LEXICAL_CONTRACT_AUDIT_REVISION),
            ),
        ] {
            let original = encoded[field].clone();
            encoded[field] = value;
            let mutated: OracleVersionContract =
                serde_json::from_value(encoded.clone()).expect("well-typed mutation");
            assert!(
                mutated.validate_retained_structure().is_err(),
                "v6 accepted mutated {field}"
            );
            assert!(
                mutated.identity_sha256().is_err(),
                "v6 hashed mutated {field}"
            );
            assert!(
                mutated.validate_current_dependency().is_err(),
                "v6 admitted mutated {field}"
            );
            encoded[field] = original;
        }
    }

    #[test]
    fn retained_v7_oracle_contract_is_exact_but_never_current() {
        let retained = OracleVersionContract {
            schema_version: 7,
            tantivy_version: ORACLE_V7_TANTIVY_VERSION.to_owned(),
            tantivy_source: ORACLE_V7_TANTIVY_SOURCE.to_owned(),
            tantivy_checksum_sha256: ORACLE_V7_TANTIVY_CHECKSUM_SHA256.to_owned(),
            lexical_package: ORACLE_V7_LEXICAL_PACKAGE.to_owned(),
            lexical_package_version: ORACLE_V7_LEXICAL_PACKAGE_VERSION.to_owned(),
            lexical_contract_audit_revision: ORACLE_V7_LEXICAL_CONTRACT_AUDIT_REVISION.to_owned(),
        };
        retained
            .validate_retained_structure()
            .expect("the committed v7 dependency record remains decode-only evidence");
        assert!(retained.validate_stored_structure().is_err());
        assert!(retained.validate_current_dependency().is_err());
        assert_eq!(
            retained.identity_sha256().expect("retained v7 identity"),
            "5552a08677e98b660e25bc9b178e48bb96a49fd2b13989d39af57230f96c0558",
            "retained evidence must keep the exact v7 identity",
        );

        let encoded = serde_json::to_value(&retained).expect("serialize retained v7");
        for (field, value) in [
            ("schema_version", serde_json::json!(8)),
            (
                "tantivy_version",
                serde_json::json!(CURRENT_ORACLE_TANTIVY_VERSION),
            ),
            (
                "tantivy_source",
                serde_json::json!("git+https://example.invalid/tantivy"),
            ),
            (
                "tantivy_checksum_sha256",
                serde_json::json!(ORACLE_V8_TANTIVY_CHECKSUM_SHA256),
            ),
            ("lexical_package", serde_json::json!("lookalike-lexical")),
            ("lexical_package_version", serde_json::json!("0.2.999")),
            (
                "lexical_contract_audit_revision",
                serde_json::json!("0".repeat(40)),
            ),
        ] {
            let mut mutated = encoded.clone();
            mutated[field] = value;
            let mutated: OracleVersionContract =
                serde_json::from_value(mutated).expect("well-typed mutation");
            assert!(
                mutated.validate_retained_structure().is_err(),
                "v7 accepted mutated {field}"
            );
            assert!(
                mutated.identity_sha256().is_err(),
                "v7 hashed mutated {field}"
            );
        }

        let mut relabeled = retained;
        relabeled.tantivy_version = CURRENT_ORACLE_TANTIVY_VERSION.to_owned();
        relabeled.tantivy_checksum_sha256 = ORACLE_V8_TANTIVY_CHECKSUM_SHA256.to_owned();
        assert!(relabeled.validate_retained_structure().is_err());
    }

    #[test]
    fn retained_v8_oracle_contract_is_exact_but_never_current() {
        let contract = OracleVersionContract {
            schema_version: 8,
            tantivy_version: ORACLE_V8_TANTIVY_VERSION.to_owned(),
            tantivy_source: ORACLE_V8_TANTIVY_SOURCE.to_owned(),
            tantivy_checksum_sha256: ORACLE_V8_TANTIVY_CHECKSUM_SHA256.to_owned(),
            lexical_package: ORACLE_V8_LEXICAL_PACKAGE.to_owned(),
            lexical_package_version: ORACLE_V8_LEXICAL_PACKAGE_VERSION.to_owned(),
            lexical_contract_audit_revision: ORACLE_V8_LEXICAL_CONTRACT_AUDIT_REVISION.to_owned(),
        };
        contract.validate_retained_structure().expect("retained v8");
        assert!(contract.validate_stored_structure().is_err());
        assert!(contract.validate_current_dependency().is_err());
        assert_eq!(
            contract.identity_sha256().expect("retained identity"),
            "6b29d3de2f15784574c605ed63ad35b7f0691f99f961981a3c03d6a69dae152a",
            "v8 must retain the identity of the original 0.2.5 wrapper record",
        );
        let mut relabeled = contract.clone();
        relabeled.lexical_package_version = ORACLE_V9_LEXICAL_PACKAGE_VERSION.to_owned();
        assert!(relabeled.validate_retained_structure().is_err());
        assert!(relabeled.identity_sha256().is_err());
        relabeled = contract;
        relabeled.schema_version = 9;
        assert!(relabeled.validate_retained_structure().is_err());
        assert!(relabeled.validate_current_dependency().is_err());
    }

    #[test]
    fn retained_v9_oracle_contract_is_exact_but_never_current() {
        let contract = OracleVersionContract {
            schema_version: 9,
            tantivy_version: ORACLE_V8_TANTIVY_VERSION.to_owned(),
            tantivy_source: ORACLE_V8_TANTIVY_SOURCE.to_owned(),
            tantivy_checksum_sha256: ORACLE_V8_TANTIVY_CHECKSUM_SHA256.to_owned(),
            lexical_package: ORACLE_V8_LEXICAL_PACKAGE.to_owned(),
            lexical_package_version: ORACLE_V9_LEXICAL_PACKAGE_VERSION.to_owned(),
            lexical_contract_audit_revision: ORACLE_V9_LEXICAL_CONTRACT_AUDIT_REVISION.to_owned(),
        };
        contract.validate_retained_structure().expect("retained v9");
        assert!(contract.validate_stored_structure().is_err());
        assert!(contract.validate_current_dependency().is_err());
        assert_eq!(
            contract.identity_sha256().expect("retained identity"),
            "eb81f46da35c3250da4273c25b68834261311d48b453a8b481410b0e2004104f",
            "v9 retains the original 0.3.0 wrapper identity",
        );
        let encoded = serde_json::to_value(&contract).expect("serialize v9");
        for (field, value) in [
            ("schema_version", serde_json::json!(10)),
            ("tantivy_version", serde_json::json!("0.26.1")),
            (
                "tantivy_source",
                serde_json::json!("git+https://example.invalid/tantivy"),
            ),
            ("tantivy_checksum_sha256", serde_json::json!("0".repeat(64))),
            ("lexical_package", serde_json::json!("lookalike-lexical")),
            (
                "lexical_package_version",
                serde_json::json!(ORACLE_V10_LEXICAL_PACKAGE_VERSION),
            ),
            (
                "lexical_contract_audit_revision",
                serde_json::json!(ORACLE_V10_LEXICAL_CONTRACT_AUDIT_REVISION),
            ),
        ] {
            let mut mutated = encoded.clone();
            mutated[field] = value;
            let mutated: OracleVersionContract = serde_json::from_value(mutated).unwrap();
            assert!(
                mutated.validate_retained_structure().is_err(),
                "v9 accepted {field}"
            );
            assert!(mutated.identity_sha256().is_err(), "v9 hashed {field}");
            assert!(
                mutated.validate_current_dependency().is_err(),
                "v9 admitted {field}"
            );
        }
    }

    #[test]
    fn retained_v10_oracle_contract_is_exact_but_never_current() {
        let contract = OracleVersionContract {
            schema_version: 10,
            tantivy_version: ORACLE_V8_TANTIVY_VERSION.to_owned(),
            tantivy_source: ORACLE_V8_TANTIVY_SOURCE.to_owned(),
            tantivy_checksum_sha256: ORACLE_V8_TANTIVY_CHECKSUM_SHA256.to_owned(),
            lexical_package: ORACLE_V8_LEXICAL_PACKAGE.to_owned(),
            lexical_package_version: ORACLE_V10_LEXICAL_PACKAGE_VERSION.to_owned(),
            lexical_contract_audit_revision: ORACLE_V10_LEXICAL_CONTRACT_AUDIT_REVISION.to_owned(),
        };
        contract
            .validate_retained_structure()
            .expect("retained v10");
        assert!(contract.validate_stored_structure().is_err());
        assert!(contract.validate_current_dependency().is_err());
        assert_eq!(
            contract.identity_sha256().expect("retained identity"),
            "122d5b694c66dd359af3e2c670a06e046e1cd39b4a2488f455413ea15e21b0ed",
            "v10 retains the original 0.3.1 wrapper identity",
        );
        let mut relabeled = contract.clone();
        relabeled.schema_version = 11;
        assert!(relabeled.validate_retained_structure().is_err());
        relabeled = contract;
        relabeled.lexical_package_version = ORACLE_V11_LEXICAL_PACKAGE_VERSION.to_owned();
        assert!(relabeled.validate_retained_structure().is_err());
        assert!(relabeled.identity_sha256().is_err());
    }

    #[test]
    fn retained_v11_oracle_contract_is_exact_but_never_current() {
        let contract = OracleVersionContract {
            schema_version: 11,
            tantivy_version: ORACLE_V8_TANTIVY_VERSION.to_owned(),
            tantivy_source: ORACLE_V8_TANTIVY_SOURCE.to_owned(),
            tantivy_checksum_sha256: ORACLE_V8_TANTIVY_CHECKSUM_SHA256.to_owned(),
            lexical_package: ORACLE_V8_LEXICAL_PACKAGE.to_owned(),
            lexical_package_version: ORACLE_V11_LEXICAL_PACKAGE_VERSION.to_owned(),
            lexical_contract_audit_revision: ORACLE_V11_LEXICAL_CONTRACT_AUDIT_REVISION.to_owned(),
        };
        contract
            .validate_retained_structure()
            .expect("retained v11");
        assert!(contract.validate_stored_structure().is_err());
        assert!(contract.validate_current_dependency().is_err());
        assert_eq!(
            contract.identity_sha256().expect("retained identity"),
            "9f333249758f4b30cfa3a0d139b158573d35560d4c1c8bb26fb95cfc4de59543",
            "v11 retains the original cass#52-grammar 0.3.2 wrapper identity",
        );
        let mut relabeled = contract.clone();
        relabeled.schema_version = 12;
        assert!(relabeled.validate_retained_structure().is_err());
        relabeled = contract;
        relabeled.lexical_package_version = ORACLE_V12_LEXICAL_PACKAGE_VERSION.to_owned();
        assert!(relabeled.validate_retained_structure().is_err());
        assert!(relabeled.identity_sha256().is_err());
    }

    #[test]
    fn retained_v12_oracle_contract_is_exact_but_never_current() {
        let contract = OracleVersionContract {
            schema_version: 12,
            tantivy_version: ORACLE_V8_TANTIVY_VERSION.to_owned(),
            tantivy_source: ORACLE_V8_TANTIVY_SOURCE.to_owned(),
            tantivy_checksum_sha256: ORACLE_V8_TANTIVY_CHECKSUM_SHA256.to_owned(),
            lexical_package: ORACLE_V8_LEXICAL_PACKAGE.to_owned(),
            lexical_package_version: ORACLE_V12_LEXICAL_PACKAGE_VERSION.to_owned(),
            lexical_contract_audit_revision: ORACLE_V12_LEXICAL_CONTRACT_AUDIT_REVISION.to_owned(),
        };
        contract
            .validate_retained_structure()
            .expect("retained v12");
        assert!(contract.validate_stored_structure().is_err());
        assert!(contract.validate_current_dependency().is_err());
        assert_eq!(
            contract.identity_sha256().expect("retained identity"),
            "dc11062941778b4e79ed9bd146c53d53e6e2138a3c7bad81a730a8bc80d5deea",
            "v12 retains the 0.4.0 wrapper identity",
        );
        let mut relabeled = contract.clone();
        relabeled.schema_version = 13;
        assert!(relabeled.validate_retained_structure().is_err());
        // The v12 record still rejects the relabels its current-identity test
        // pinned while v12 was current.
        relabeled = contract.clone();
        relabeled.schema_version = 11;
        assert!(relabeled.validate_retained_structure().is_err());
        relabeled = contract.clone();
        relabeled.lexical_contract_audit_revision =
            ORACLE_V10_LEXICAL_CONTRACT_AUDIT_REVISION.to_owned();
        assert!(relabeled.validate_retained_structure().is_err());
        relabeled = contract.clone();
        relabeled.lexical_package_version = ORACLE_V11_LEXICAL_PACKAGE_VERSION.to_owned();
        assert!(relabeled.validate_current_dependency().is_err());
        relabeled = contract;
        relabeled.lexical_package_version = ORACLE_V13_LEXICAL_PACKAGE_VERSION.to_owned();
        assert!(relabeled.validate_retained_structure().is_err());
        assert!(relabeled.identity_sha256().is_err());
    }

    #[test]
    fn retained_v13_oracle_contract_is_exact_but_never_current() {
        let contract = OracleVersionContract {
            schema_version: 13,
            tantivy_version: ORACLE_V8_TANTIVY_VERSION.to_owned(),
            tantivy_source: ORACLE_V8_TANTIVY_SOURCE.to_owned(),
            tantivy_checksum_sha256: ORACLE_V8_TANTIVY_CHECKSUM_SHA256.to_owned(),
            lexical_package: ORACLE_V8_LEXICAL_PACKAGE.to_owned(),
            lexical_package_version: ORACLE_V13_LEXICAL_PACKAGE_VERSION.to_owned(),
            lexical_contract_audit_revision: ORACLE_V13_LEXICAL_CONTRACT_AUDIT_REVISION.to_owned(),
        };
        contract
            .validate_retained_structure()
            .expect("retained v13");
        assert!(contract.validate_stored_structure().is_err());
        assert!(contract.validate_current_dependency().is_err());
        assert_eq!(
            contract.identity_sha256().expect("retained identity"),
            "70b94927faace0611f0369d5d3ee566e93fdd3ea1b7b3130e917f6647523fa90",
            "v13 retains the Tantivy 0.26.2 / lexical 0.5.0 identity",
        );
        // The v13 record still rejects the relabels its current-identity test
        // pinned while v13 was current.
        let mut relabeled = contract.clone();
        relabeled.schema_version = 12;
        assert!(relabeled.validate_retained_structure().is_err());
        relabeled = contract.clone();
        relabeled.lexical_contract_audit_revision =
            ORACLE_V12_LEXICAL_CONTRACT_AUDIT_REVISION.to_owned();
        assert!(relabeled.validate_retained_structure().is_err());
        // Neither half of the v14 artifact may be grafted onto the v13 record.
        relabeled = contract.clone();
        relabeled.schema_version = 14;
        assert!(relabeled.validate_retained_structure().is_err());
        relabeled = contract.clone();
        relabeled.tantivy_version = CURRENT_ORACLE_TANTIVY_VERSION.to_owned();
        assert!(relabeled.validate_retained_structure().is_err());
        relabeled = contract;
        relabeled.tantivy_checksum_sha256 = ORACLE_V14_TANTIVY_CHECKSUM_SHA256.to_owned();
        assert!(relabeled.validate_retained_structure().is_err());
        assert!(relabeled.identity_sha256().is_err());
    }

    #[test]
    fn current_v14_oracle_contract_identity_is_pinned() {
        let contract = oracle_version_contract().expect("valid oracle contract");
        assert_eq!(contract.schema_version, 14);
        assert_eq!(contract.tantivy_version, "0.27.0");
        // GOLDEN-CHANGE (Tantivy 0.27.0): v14 binds the registry 0.27.0
        // artifact and keeps v13's wrapper version and audit revision.
        // 4f6be136... was recomputed outside the code (domain v14 + compact
        // JSON), the same computation that reproduces the v13 pin above.
        assert_eq!(
            contract.identity_sha256().expect("current identity"),
            "4f6be136bfd33c6fbfaa306d20281e4f780b6feb62be79f6258fe6392ca2c0b3",
            "v14 binds the 0.27.0 artifact without changing any archived identity",
        );
        let mut relabeled = contract.clone();
        relabeled.schema_version = 13;
        assert!(relabeled.validate_retained_structure().is_err());
        // The v3 git pre-release carried the same version label; its source
        // and checksum must not admit under the v14 schema.
        relabeled = contract.clone();
        relabeled.tantivy_source = ORACLE_V3_TANTIVY_SOURCE.to_owned();
        assert!(relabeled.validate_retained_structure().is_err());
        relabeled = contract.clone();
        relabeled.tantivy_checksum_sha256 = ORACLE_V3_TANTIVY_CHECKSUM_SHA256.to_owned();
        assert!(relabeled.validate_retained_structure().is_err());
        relabeled = contract.clone();
        relabeled.tantivy_checksum_sha256 = ORACLE_V8_TANTIVY_CHECKSUM_SHA256.to_owned();
        assert!(relabeled.validate_retained_structure().is_err());
        relabeled = contract;
        relabeled.lexical_package_version = ORACLE_V12_LEXICAL_PACKAGE_VERSION.to_owned();
        assert!(relabeled.validate_current_dependency().is_err());
    }

    #[test]
    fn q1_catalog_marks_every_obligation_executable_and_runs_live_merge_subfixtures() {
        asupersync::test_utils::run_test_with_cx(|cx| async move {
            let catalog = q1_fixture_catalog().expect("valid Q1 catalog");
            assert_eq!(
                Sha256::digest(Q1_FIXTURE_CATALOG_JSON.as_bytes()).as_slice(),
                Q1_FIXTURE_CATALOG_SHA256
            );
            assert_eq!(catalog.fixtures.len(), 8);
            assert_eq!(
                catalog
                    .fixtures
                    .iter()
                    .filter(|fixture| fixture.status == "executable")
                    .map(|fixture| fixture.id.as_str())
                    .collect::<Vec<_>>(),
                [
                    "Q1-OB1", "Q1-OB2a", "Q1-OB2b", "Q1-OB2c", "Q1-OB3", "Q1-OB4", "Q1-OB5",
                    "Q1-OB6",
                ]
            );
            assert_eq!(
                run_q1_live_fixtures(&cx).await.expect("live Q1 fixtures"),
                [
                    "Q1-OB1/manifest-overlap",
                    "Q1-OB1/merge-bound-consecutive",
                    "Q1-OB2a/merge-reopen-equivalence",
                    "Q1-OB2b/bounded-live-concat",
                    "Q1-OB2c/identity-rebuild-reopen",
                    "Q1-OB3/query-invariance",
                    "Q1-OB5/allocator-boundary",
                ]
            );
            assert_eq!(catalog.internal_differentials.len(), 1);
            assert_eq!(catalog.internal_differentials[0].id, FIXTURE_ID);
            assert_eq!(catalog.internal_differentials[0].status, "executable");
        });
    }

    #[test]
    fn quiver_bitpack_scalar_and_wide_fixture_is_executable() -> Result<(), BitpackError> {
        let catalog = q1_fixture_catalog().expect("valid fixture catalog");
        let fixture = &catalog.internal_differentials[0];
        assert_eq!(fixture.id, FIXTURE_ID);
        assert_eq!(fixture.status, "executable");
        assert_eq!(
            fixture.source_contract,
            "docs/contracts/fslx-format-registry.md#52-postings"
        );
        assert_eq!(FIXTURE_ID, "quiver-postings-bitpack-scalar-wide-v1");
        assert_eq!(
            SPEC_SECTION,
            "FSLX v1 section 5.2 LSB-first bitpacked payloads"
        );

        let known_answers: [(&[u8], u8, &[u32]); 3] = [
            (&[0x51, 0x01], 3, &[1, 2, 5]),
            (&[0x39], 2, &[1, 2, 3]),
            (
                &[0x12, 0x34, 0x56, 0x78, 0xef, 0xbe, 0xad, 0xde],
                32,
                &[0x7856_3412, 0xdead_beef],
            ),
        ];
        for (packed, width, expected) in known_answers {
            assert_eq!(pack_values(expected, width)?, packed);
            let mut scalar = vec![u32::MAX; expected.len()];
            let mut wide = scalar.clone();
            unpack_scalar_into(packed, width, &mut scalar)?;
            unpack_wide_into(packed, width, &mut wide)?;
            assert_eq!(scalar, expected, "known scalar answer width={width}");
            assert_eq!(wide, expected, "known wide answer width={width}");
        }

        for (shape, count) in [("doc-delta", 127), ("frequency", 128)] {
            for width in 0..=32 {
                let expected = bitpack_fixture_values(width, count);
                let packed = pack_values(&expected, width)?;
                for offset in 0..32 {
                    let mut storage = vec![0x5a; offset];
                    let payload_start = storage.len();
                    storage.extend_from_slice(&packed);
                    let payload_end = storage.len();
                    storage.extend_from_slice(&[0xa5; 32]);
                    let input = &storage[payload_start..payload_end];
                    let mut scalar = vec![u32::MAX; count];
                    let mut wide = scalar.clone();

                    let scalar_result = unpack_scalar_into(input, width, &mut scalar);
                    let wide_result = unpack_wide_into(input, width, &mut wide);
                    assert_eq!(
                        scalar_result, wide_result,
                        "result mismatch for {shape} width={width} offset={offset}"
                    );
                    scalar_result?;
                    assert_eq!(
                        scalar, expected,
                        "scalar mismatch for {shape} width={width} offset={offset}"
                    );
                    assert_eq!(
                        wide, expected,
                        "wide mismatch for {shape} width={width} offset={offset}"
                    );
                }
            }
        }

        let expected = bitpack_fixture_values(7, 127);
        let packed = pack_values(&expected, 7)?;
        let truncated = &packed[..packed.len() - 1];
        assert_eq!(
            matching_decode_error(truncated, 7, expected.len()),
            BitpackError::LengthMismatch {
                expected: packed.len(),
                actual: truncated.len(),
            }
        );

        let mut overlong = packed.clone();
        overlong.push(0);
        assert_eq!(
            matching_decode_error(&overlong, 7, expected.len()),
            BitpackError::LengthMismatch {
                expected: packed.len(),
                actual: overlong.len(),
            }
        );

        let mut noncanonical = pack_values(&bitpack_fixture_values(3, 127), 3)?;
        let final_byte = noncanonical
            .last_mut()
            .expect("127 three-bit values have a final byte");
        *final_byte |= 0x80;
        let final_byte = *final_byte;
        assert_eq!(
            matching_decode_error(&noncanonical, 3, 127),
            BitpackError::NonCanonicalPadding {
                byte: final_byte,
                used_bits: 5,
            }
        );
        assert_eq!(
            matching_decode_error(&[], 33, 128),
            BitpackError::InvalidWidth { width: 33 }
        );
        assert_eq!(
            matching_decode_error(&[0], 0, 128),
            BitpackError::LengthMismatch {
                expected: 0,
                actual: 1,
            }
        );
        assert_eq!(
            pack_values(&[1], 0),
            Err(BitpackError::ValueOutOfRange {
                index: 0,
                value: 1,
                width: 0,
            })
        );
        assert_eq!(
            pack_values(&[0, 8], 3),
            Err(BitpackError::ValueOutOfRange {
                index: 1,
                value: 8,
                width: 3,
            })
        );

        Ok(())
    }
}
