// Raised for the trait solver: proving Send for the nested async blocks here
// overflows the default limit on newer rustc. Not a defect in the code.
#![recursion_limit = "512"]

//! Vector index storage and loading for frankensearch.
//!
//! This crate implements the FSVI binary format reader/writer plus exact
//! brute-force top-k vector search, with optional HNSW ANN acceleration.
//!
//! # FSVI File Layout
//!
//! All multi-byte integers are little-endian. The vector slab is 64-byte
//! aligned for cache-line / SIMD friendliness.
//!
//! ```text
//! ┌───────────────────────────────────────────┐
//! │ Header (variable length)                  │
//! │   magic: b"FSVI"              (4 bytes)   │
//! │   version: u16                (2 bytes)   │
//! │   embedder_id_len: u16        (2 bytes)   │
//! │   embedder_id: [u8]           (variable)  │
//! │   embedder_revision_len: u16  (2 bytes)   │
//! │   embedder_revision: [u8]     (variable)  │
//! │   dimension: u32              (4 bytes)   │
//! │   quantization: u8            (1 byte)    │
//! │   reserved: [u8; 3]           (3 bytes)   │
//! │   record_count: u64           (8 bytes)   │
//! │   vectors_offset: u64         (8 bytes)   │
//! │   header_crc32: u32           (4 bytes)   │
//! ├───────────────────────────────────────────┤
//! │ Record Table                              │
//! │   record_count × 16 bytes each:           │
//! │     doc_id_hash: u64          (8 bytes)   │
//! │     doc_id_offset: u32        (4 bytes)   │
//! │     doc_id_len: u16           (2 bytes)   │
//! │     flags: u16                (2 bytes)   │
//! ├───────────────────────────────────────────┤
//! │ String Table                              │
//! │   Concatenated UTF-8 doc_id strings       │
//! ├───────────────────────────────────────────┤
//! │ Padding (to 64-byte alignment)            │
//! ├───────────────────────────────────────────┤
//! │ Vector Slab                               │
//! │   record_count × dimension × elem_size    │
//! │   (2 bytes/elem for f16, 4 for f32)       │
//! └───────────────────────────────────────────┘
//! ```

pub mod ann_cohort;
mod compaction;
pub mod exact_component_adapters;
#[cfg(unix)]
pub mod fd_acl;
pub mod file_identity;
pub mod generation_root;
#[cfg(feature = "ann")]
pub mod hnsw;
pub mod in_memory;
pub mod mapped_file;
pub mod mrl;
pub mod native_hnsw;
pub mod quantization;
pub mod recall_certificate;
mod repro_soft_delete_rollback;
mod repro_wal_shadow_bug;
mod repro_wal_truncation;
pub mod search;
pub mod simd;
pub mod two_tier;
pub mod vector_cohort;
pub mod wal;
pub mod warmup;

use std::collections::BTreeSet;
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::ops::{Deref, Range};
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, OnceLock};
#[cfg(test)]
use std::time::UNIX_EPOCH;
use std::time::{Duration, Instant, SystemTime};

use crc32fast::Hasher as Crc32;
use frankensearch_core::config::ZeroSignalState;
use frankensearch_core::generation::{
    ArtifactGenerationIdentityV1, EMBEDDING_SPACE_IDENTITY_SCHEMA_V1, EmbeddingArtifactIdentityV1,
    EmbeddingProjectionV1, EmbeddingSpaceIdentityV1, EmbeddingSpaceKindV1,
    FrozenEmbeddingIdentityBundleV1, HashControlProfileV1, QuantizationFormat,
    VECTOR_STORAGE_IDENTITY_SCHEMA_V1, VectorStorageIdentityV1,
};
use frankensearch_core::{SearchError, SearchResult};
use half::f16;
use memmap2::{Mmap, MmapMut};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tracing::debug;

pub use frankensearch_core::config::{ZERO_SIGNAL_SCHEMA_VERSION, ZeroSignalReason};
#[cfg(feature = "ann")]
pub use hnsw::{
    AnnFallbackReason, AnnSearchStats, HNSW_DEFAULT_EF_CONSTRUCTION, HNSW_DEFAULT_EF_SEARCH,
    HNSW_DEFAULT_M, HNSW_DEFAULT_MAX_LAYER, HnswConfig, HnswIndex, HnswLoadDisposition,
};
pub use in_memory::{InMemoryTwoTierIndex, InMemoryVectorIndex};
pub use mrl::{MrlConfig, MrlSearchStats};
pub use quantization::ScalarQuantizer;
pub use recall_certificate::{
    CertifiedEf, EfCalibration, calibrate_certified_ef, certified_min_ef, certified_min_ef_mean,
    conformal_recall_lower_bound, mean_recall_lower_bound, mean_recall_lower_bound_bernstein,
};
pub use search::{ClassifiedHits, PARALLEL_CHUNK_SIZE, PARALLEL_THRESHOLD, SearchParams};
pub use simd::{
    PreparedQuery4bit, cosine_similarity_f16, dot_4bit_prepared, dot_4bit_prepared_dynamic,
    dot_4bit_prepared_generic, dot_i8_i8, dot_i8_i8_generic, dot_i8_i8_maddubs,
    dot_i8x4_i8_maddubs, dot_packed_4bit, dot_product_f16_bytes_f32, dot_product_f16_bytes_f32_fma,
    dot_product_f16_bytes_f32_generic, dot_product_f16_f32, dot_product_f16_f32_generic,
    dot_product_f32_bytes_f32, dot_product_f32_bytes_f32_generic, dot_product_f32_f32,
    dot_product_f32_f32_generic, encode_f32_to_f16_extend, encode_f32_to_f16_extend_generic,
    maddubs_query_bias, pack_f16_le_bytes_to_4bit, pack_f16_le_bytes_to_4bit_explicit_round,
    pack_f16_le_bytes_to_4bit_generic, pack_f16_le_bytes_to_4bit_scalar_pack,
    pack_f16_slab_to_4bit, pack_f16_slab_to_4bit_generic, prepare_4bit_query,
    quantize_f16_le_bytes_to_i8, quantize_f16_le_bytes_to_i8_generic, quantize_f16_slab_to_i8,
    quantize_f16_slab_to_i8_generic,
};
#[cfg(feature = "ann")]
pub use two_tier::VECTOR_ANN_FAST_FILENAME;
pub use two_tier::{
    TwoTierIndex, TwoTierIndexBuilder, TwoTierIndexPaths, VECTOR_INDEX_FALLBACK_FILENAME,
    VECTOR_INDEX_FAST_FILENAME, VECTOR_INDEX_QUALITY_FILENAME,
};
pub use wal::{
    CompactionStats, StrictWalImage, StrictWalInspection, WalConfig, inspect_wal_strict,
    wal_path_for,
};
pub use warmup::{AdaptiveConfig, HeatMap, WarmUpConfig, WarmUpResult, WarmUpStrategy};

/// Magic bytes at the start of every FSVI file.
pub const FSVI_MAGIC: [u8; 4] = *b"FSVI";

/// Supported FSVI format version.
pub const FSVI_VERSION: u16 = 1;

/// Identity-complete immutable FSVI format version.
pub const FSVI_V2_VERSION: u16 = 2;

/// Schema for the identity-binding envelope inside an FSVI v2 header.
pub const FSVI_V2_IDENTITY_BINDING_SCHEMA: u16 = 1;

const FSVI_V2_FIXED_PREFIX_BYTES: usize = 332;
const FSVI_V2_MIN_HEADER_BYTES: usize = FSVI_V2_FIXED_PREFIX_BYTES + 4;
const FSVI_V2_MAX_CANONICAL_IDENTITY_BYTES: usize = 1024 * 1024;
const FSVI_V2_MAX_HEADER_BYTES: usize =
    3 * FSVI_V2_MAX_CANONICAL_IDENTITY_BYTES + FSVI_V2_MIN_HEADER_BYTES;
const FSVI_V1_MAX_HEADER_BYTES: usize = 4 + 2 + 2 + 65_535 + 2 + 65_535 + 4 + 1 + 3 + 8 + 8 + 4;
const SHA256_BYTES: usize = 32;
#[cfg(test)]
const FSVI_V2_BUNDLE_FINGERPRINT_OFFSET: usize = 76;
#[cfg(test)]
const FSVI_V2_SPACE_FINGERPRINT_OFFSET: usize = 108;
#[cfg(test)]
const FSVI_V2_PRODUCER_FINGERPRINT_OFFSET: usize = 140;
#[cfg(test)]
const FSVI_V2_INPUT_FINGERPRINT_OFFSET: usize = 172;
#[cfg(test)]
const FSVI_V2_STORAGE_FINGERPRINT_OFFSET: usize = 204;
#[cfg(test)]
const FSVI_V2_GENERATION_FINGERPRINT_OFFSET: usize = 236;
#[cfg(test)]
const FSVI_V2_DOCSET_DIGEST_OFFSET: usize = 268;
#[cfg(test)]
const FSVI_V2_VECTOR_DIGEST_OFFSET: usize = 300;
const EMBEDDING_BUNDLE_CANONICAL_DOMAIN: &[u8] = b"frankensearch.embedding-bundle.v1";
const EMBEDDING_SPACE_CANONICAL_DOMAIN: &[u8] = b"frankensearch.embedding-space.v1";
const VECTOR_STORAGE_CANONICAL_DOMAIN: &[u8] = b"frankensearch.vector-storage.v1";
const ORDERED_DOCSET_DIGEST_DOMAIN: &[u8] = b"frankensearch.fsvi-v2.ordered-live-docset.v1";
const VECTOR_CONTENT_DIGEST_DOMAIN: &[u8] = b"frankensearch.fsvi-v2.vector-content.v1";
const FSVI_WITNESS_SCHEMA_V1: u16 = 1;

const RECORD_SIZE_BYTES: usize = 16;
const VECTOR_ALIGN_BYTES: u64 = 64;
const RECORD_FLAG_TOMBSTONE: u16 = 0x0001;
const TOMBSTONE_VACUUM_THRESHOLD: f64 = 0.20;

#[cfg(test)]
std::thread_local! {
    /// Forces the next f16 decode-destination reservation to fail without
    /// exhausting the process allocator.
    static FAIL_NEXT_F16_DESTINATION_RESERVATION: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

#[cfg(test)]
fn fail_next_f16_destination_reservation() {
    FAIL_NEXT_F16_DESTINATION_RESERVATION.with(|failure| failure.set(true));
}

#[cfg(test)]
fn take_f16_destination_reservation_failure() -> bool {
    FAIL_NEXT_F16_DESTINATION_RESERVATION.with(|failure| failure.replace(false))
}

#[cfg(test)]
fn f16_destination_reservation_failure_is_pending() -> bool {
    FAIL_NEXT_F16_DESTINATION_RESERVATION.with(std::cell::Cell::get)
}

/// Vector element quantization stored in the FSVI slab.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[repr(u8)]
pub enum Quantization {
    /// Full-precision float32.
    F32 = 0,
    /// Half-precision float16.
    F16 = 1,
}

/// Valid record-state bits in an identity-complete FSVI v2 record.
///
/// The all-zero value is a live row. Bit 0 is a retained tombstone. Every
/// other bit is reserved and rejected during admission, so callers never need
/// to guess how an unknown flag should affect search or ANN construction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FsviRecordFlags(u16);

impl FsviRecordFlags {
    /// A searchable live row.
    pub const LIVE: Self = Self(0);
    /// A retained, non-searchable tombstone row.
    pub const TOMBSTONE: Self = Self(RECORD_FLAG_TOMBSTONE);

    /// Decode a validated raw FSVI v2 flag word.
    ///
    /// # Errors
    ///
    /// Returns [`SearchError::IndexCorrupted`] if any reserved bit is set.
    pub fn from_bits(bits: u16) -> SearchResult<Self> {
        if bits & !RECORD_FLAG_TOMBSTONE != 0 {
            return Err(index_corrupted(
                Path::new("<owned-fsvi-v2>"),
                format!("unsupported FSVI v2 record flags {bits:#06x}"),
            ));
        }
        Ok(Self(bits))
    }

    /// Exact on-disk bit representation.
    #[must_use]
    pub const fn bits(self) -> u16 {
        self.0
    }

    /// Whether this row is a retained tombstone.
    #[must_use]
    pub const fn is_tombstone(self) -> bool {
        self.0 & RECORD_FLAG_TOMBSTONE != 0
    }

    /// Whether this row participates in exact search and the ordered live
    /// document-set digest.
    #[must_use]
    pub const fn is_live(self) -> bool {
        !self.is_tombstone()
    }
}

impl Quantization {
    pub(crate) fn from_wire(value: u8, path: &Path) -> SearchResult<Self> {
        match value {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            _ => Err(index_corrupted(
                path,
                format!("unsupported quantization byte: {value}"),
            )),
        }
    }

    const fn bytes_per_element(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 => 2,
        }
    }
}

/// Exact caller-owned identity required to write or admit one FSVI v2 artifact.
///
/// Construction validates the complete frozen embedding identity, requires
/// canonical `fsvi-v2` little-endian storage, and binds a full-width immutable
/// generation. Human-readable model names and vector dimensions are never
/// sufficient to construct this value.
#[derive(Clone, PartialEq, Eq)]
pub struct FsviV2IdentityBinding {
    generation: ArtifactGenerationIdentityV1,
    frozen_identity: FrozenEmbeddingIdentityBundleV1,
    space_canonical_bytes: Vec<u8>,
    storage_canonical_bytes: Vec<u8>,
    bundle_fingerprint: [u8; SHA256_BYTES],
    space_fingerprint: [u8; SHA256_BYTES],
    producer_fingerprint: [u8; SHA256_BYTES],
    input_fingerprint: [u8; SHA256_BYTES],
    storage_fingerprint: [u8; SHA256_BYTES],
    generation_fingerprint: [u8; SHA256_BYTES],
    dimension: usize,
    quantization: Quantization,
}

impl fmt::Debug for FsviV2IdentityBinding {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("FsviV2IdentityBinding")
            .field("generation", &self.generation)
            .field("dimension", &self.dimension)
            .field("quantization", &self.quantization)
            .field(
                "bundle_fingerprint",
                &fingerprint_hex(&self.bundle_fingerprint),
            )
            .field(
                "canonical_bundle_bytes",
                &self.frozen_identity.canonical_bytes.len(),
            )
            .field("canonical_space_bytes", &self.space_canonical_bytes.len())
            .field(
                "canonical_storage_bytes",
                &self.storage_canonical_bytes.len(),
            )
            .finish_non_exhaustive()
    }
}

impl FsviV2IdentityBinding {
    /// Validate and freeze an exact FSVI v2 generation/storage binding.
    ///
    /// # Errors
    ///
    /// Returns [`SearchError::InvalidConfig`] when the generation or frozen
    /// identity is invalid, storage is not exactly `fsvi-v2` little-endian,
    /// quantization is not F32/F16, or canonical identity bytes exceed the
    /// bounded header allowance.
    pub fn new(
        generation: ArtifactGenerationIdentityV1,
        frozen_identity: FrozenEmbeddingIdentityBundleV1,
    ) -> SearchResult<Self> {
        generation.validate()?;
        frozen_identity.validate()?;
        let storage = &frozen_identity.identity.storage;
        if storage.format != "fsvi-v2" {
            return Err(fsvi_v2_config_error(
                "storage.format",
                "must be exactly fsvi-v2",
            ));
        }
        if storage.endianness != "little-endian" {
            return Err(fsvi_v2_config_error(
                "storage.endianness",
                "must be exactly little-endian",
            ));
        }
        let quantization = quantization_from_identity(storage.quantization)?;
        let dimension = usize::try_from(storage.dimension)
            .map_err(|_| fsvi_v2_config_error("storage.dimension", "must fit in usize"))?;
        let space_canonical_bytes = frozen_identity.identity.space.canonical_bytes();
        let storage_canonical_bytes = storage.canonical_bytes();
        for (field, bytes) in [
            (
                "identity.canonical_bytes",
                frozen_identity.canonical_bytes.as_slice(),
            ),
            ("space.canonical_bytes", space_canonical_bytes.as_slice()),
            (
                "storage.canonical_bytes",
                storage_canonical_bytes.as_slice(),
            ),
        ] {
            if bytes.is_empty() || bytes.len() > FSVI_V2_MAX_CANONICAL_IDENTITY_BYTES {
                return Err(fsvi_v2_config_error(
                    field,
                    "must be non-empty and no larger than 1 MiB",
                ));
            }
        }

        let bundle_fingerprint =
            decode_sha256_fingerprint("identity.fingerprint", &frozen_identity.fingerprint)?;
        let space_fingerprint = decode_sha256_fingerprint(
            "space.fingerprint",
            &frozen_identity.identity.space.fingerprint(),
        )?;
        let producer_fingerprint = decode_sha256_fingerprint(
            "producer.fingerprint",
            &frozen_identity.identity.producer.fingerprint(),
        )?;
        let input_fingerprint = decode_sha256_fingerprint(
            "input.fingerprint",
            &frozen_identity.identity.input.fingerprint(),
        )?;
        let storage_fingerprint =
            decode_sha256_fingerprint("storage.fingerprint", &storage.fingerprint())?;
        let generation_fingerprint =
            decode_sha256_fingerprint("generation.fingerprint", &generation.fingerprint())?;

        Ok(Self {
            generation,
            frozen_identity,
            space_canonical_bytes,
            storage_canonical_bytes,
            bundle_fingerprint,
            space_fingerprint,
            producer_fingerprint,
            input_fingerprint,
            storage_fingerprint,
            generation_fingerprint,
            dimension,
            quantization,
        })
    }

    /// Immutable artifact generation bound to this writer/reader.
    #[must_use]
    pub const fn generation(&self) -> ArtifactGenerationIdentityV1 {
        self.generation
    }

    /// Complete validated frozen embedding identity.
    #[must_use]
    pub const fn frozen_identity(&self) -> &FrozenEmbeddingIdentityBundleV1 {
        &self.frozen_identity
    }

    /// Stored vector dimension.
    #[must_use]
    pub const fn dimension(&self) -> usize {
        self.dimension
    }

    /// Stored vector quantization.
    #[must_use]
    pub const fn quantization(&self) -> Quantization {
        self.quantization
    }
}

/// Identity and content bindings decoded from an FSVI v2 header.
#[derive(Clone, PartialEq, Eq)]
pub struct FsviV2IdentityMetadata {
    /// Full-width immutable artifact generation.
    pub generation: ArtifactGenerationIdentityV1,
    /// Exact canonical bytes of the complete embedding identity bundle.
    pub identity_bundle_canonical_bytes: Vec<u8>,
    /// Exact canonical bytes of the mathematical embedding-space identity.
    pub space_identity_canonical_bytes: Vec<u8>,
    /// Exact canonical bytes of the physical storage identity.
    pub storage_identity_canonical_bytes: Vec<u8>,
    /// SHA-256 of the complete identity bundle canonical bytes.
    pub identity_bundle_fingerprint: [u8; SHA256_BYTES],
    /// SHA-256 of the mathematical embedding space.
    pub space_fingerprint: [u8; SHA256_BYTES],
    /// SHA-256 of the embedding producer attestation.
    pub producer_fingerprint: [u8; SHA256_BYTES],
    /// SHA-256 of the outer embedding input contract.
    pub input_fingerprint: [u8; SHA256_BYTES],
    /// SHA-256 of the physical vector storage identity.
    pub storage_fingerprint: [u8; SHA256_BYTES],
    /// SHA-256 of the canonical full-width generation identity.
    pub generation_fingerprint: [u8; SHA256_BYTES],
    /// SHA-256 of the ordered live document identifiers.
    pub ordered_live_docset_digest: [u8; SHA256_BYTES],
    /// SHA-256 of the exact persisted vector slab bytes and shape.
    pub vector_content_digest: [u8; SHA256_BYTES],
    /// Exact byte length of the complete v2 header, including CRC.
    pub header_size: usize,
}

impl fmt::Debug for FsviV2IdentityMetadata {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("FsviV2IdentityMetadata")
            .field("generation", &self.generation)
            .field(
                "identity_bundle_fingerprint",
                &fingerprint_hex(&self.identity_bundle_fingerprint),
            )
            .field(
                "space_fingerprint",
                &fingerprint_hex(&self.space_fingerprint),
            )
            .field(
                "storage_fingerprint",
                &fingerprint_hex(&self.storage_fingerprint),
            )
            .field(
                "ordered_live_docset_digest",
                &fingerprint_hex(&self.ordered_live_docset_digest),
            )
            .field(
                "vector_content_digest",
                &fingerprint_hex(&self.vector_content_digest),
            )
            .field("header_size", &self.header_size)
            .finish_non_exhaustive()
    }
}

/// Serializable, redacted proof of one fully validated immutable FSVI v2 byte
/// image.
///
/// The witness contains no document identifiers or pathnames. Its whole-image
/// SHA-256 covers every persisted byte, while the remaining fields make the
/// semantic, storage, generation, membership, and vector-content bindings
/// directly auditable. Equality is exact and is the only supported way to
/// authorize a reopen of an already witnessed generation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FsviV2Witness {
    /// Witness schema version.
    pub schema_version: u16,
    /// FSVI format version covered by this witness.
    pub fsvi_version: u16,
    /// Exact byte length of the owned image.
    pub byte_len: u64,
    /// SHA-256 of every byte in the owned image.
    pub whole_image_sha256: [u8; SHA256_BYTES],
    /// Full-width immutable generation.
    pub generation: ArtifactGenerationIdentityV1,
    /// Complete frozen embedding-bundle fingerprint.
    pub identity_bundle_fingerprint: [u8; SHA256_BYTES],
    /// Mathematical embedding-space fingerprint.
    pub space_fingerprint: [u8; SHA256_BYTES],
    /// Producer-attestation fingerprint.
    pub producer_fingerprint: [u8; SHA256_BYTES],
    /// Outer embedding-input-contract fingerprint.
    pub input_fingerprint: [u8; SHA256_BYTES],
    /// Physical vector-storage fingerprint.
    pub storage_fingerprint: [u8; SHA256_BYTES],
    /// Full-width generation fingerprint.
    pub generation_fingerprint: [u8; SHA256_BYTES],
    /// Ordered live-document-set digest from the validated header.
    pub ordered_live_docset_digest: [u8; SHA256_BYTES],
    /// Exact vector-slab digest from the validated header.
    pub vector_content_digest: [u8; SHA256_BYTES],
    /// Persisted vector dimension.
    pub dimension: u32,
    /// Persisted vector quantization.
    pub quantization: Quantization,
    /// Number of physical rows, including tombstones.
    pub record_count: u64,
    /// Number of searchable live rows.
    pub live_count: u64,
    /// Number of retained tombstone rows.
    pub tombstone_count: u64,
}

/// Machine-matchable reason an immutable pathname snapshot was rejected.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FsviSnapshotRejectionReason {
    /// This target cannot provide a safe no-atime open and therefore cannot
    /// prove literal side-effect freedom.
    NoAtimeUnsupported,
    /// The final index path is a symbolic link.
    SymbolicLink,
    /// The final index path is not a regular file.
    NotRegularFile,
    /// The inode has more than one hard link and can be mutated through an
    /// unobserved alias.
    HardLinked,
    /// The file identity or metadata changed while bytes were being owned.
    PathChangedDuringRead,
    /// The containing directory changed while the publication snapshot was
    /// being owned.
    DirectoryChangedDuringRead,
    /// Any WAL directory entry exists beside a purported published FSVI v2
    /// generation, including an empty or otherwise valid sidecar.
    PublishedWalPresent,
    /// A reopen produced a different complete witness.
    WitnessMismatch,
}

/// Typed pathname/publication rejection without document identifiers or
/// unbounded path-derived diagnostics.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FsviSnapshotRejected {
    /// Stable reason for programmatic recovery routing.
    pub reason: FsviSnapshotRejectionReason,
    /// Bounded redacted diagnostic.
    pub detail: String,
}

/// Typed ANN disposition for one immutable FSVI owner.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "status")]
pub enum FsviAnnAdmission {
    /// [`crate::native_hnsw::ValidatedNativeHnsw`] builds and loads only from
    /// this retained owner and binds the graph receipt to its exact witness.
    Enabled,
}

/// Why a recognized artifact must be rebuilt rather than adopted or relabeled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FsviReindexReason {
    /// FSVI v1 carries no complete embedding/storage/generation identity.
    LegacyUnidentified,
    /// Persisted embedding identity differs from the caller's exact identity.
    IdentityMismatch,
    /// Persisted immutable generation differs from the caller's generation.
    GenerationMismatch,
    /// Persisted physical storage contract differs from the caller's contract.
    StorageMismatch,
}

/// Typed, actionable outcome for a recognized artifact that cannot be admitted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FsviReindexRequired {
    /// Machine-matchable reason.
    pub reason: FsviReindexReason,
    /// Format version found in the artifact.
    pub found_version: u16,
    /// Bounded diagnostic that never suggests relabeling/adoption.
    pub detail: String,
}

/// Typed outcome for an artifact produced by a newer FSVI schema.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FsviUpgradeRequired {
    /// Newer format version found in the artifact.
    pub found_version: u16,
    /// Newest format version this build can inspect and admit.
    pub supported_version: u16,
}

/// Non-mutating format inspection result.
///
/// Structural corruption remains [`SearchError::IndexCorrupted`], so callers
/// cannot confuse damaged bytes with either a source reindex or software
/// upgrade action.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FsviInspection {
    /// Identity-complete v2 header; full content admission still recomputes
    /// docset/vector digests in [`VectorIndex::open_admitted_v2`].
    V2IdentityComplete(Box<VectorMetadata>),
    /// Recognized legacy bytes that must be rebuilt from source.
    ReindexRequired(FsviReindexRequired),
    /// A newer schema that requires newer reader software.
    UpgradeRequired(FsviUpgradeRequired),
}

/// Error returned by exact FSVI v2 admission.
#[derive(Debug)]
pub enum FsviAdmissionError {
    /// Recognized bytes require a source reindex.
    ReindexRequired(FsviReindexRequired),
    /// Newer bytes require newer reader software.
    UpgradeRequired(FsviUpgradeRequired),
    /// The path/publication snapshot could not be proven immutable and
    /// side-effect-free.
    SnapshotRejected(FsviSnapshotRejected),
    /// I/O, not-found, or actual corruption from the index layer.
    Index(SearchError),
}

impl fmt::Display for FsviAdmissionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ReindexRequired(required) => write!(
                formatter,
                "FSVI source reindex required ({:?}): {}",
                required.reason, required.detail
            ),
            Self::UpgradeRequired(required) => write!(
                formatter,
                "FSVI reader upgrade required: found v{}, supported through v{}",
                required.found_version, required.supported_version
            ),
            Self::SnapshotRejected(rejected) => write!(
                formatter,
                "FSVI immutable snapshot rejected ({:?}): {}",
                rejected.reason, rejected.detail
            ),
            Self::Index(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for FsviAdmissionError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Index(error) => Some(error),
            Self::ReindexRequired(_) | Self::UpgradeRequired(_) | Self::SnapshotRejected(_) => None,
        }
    }
}

impl From<SearchError> for FsviAdmissionError {
    fn from(error: SearchError) -> Self {
        Self::Index(error)
    }
}

/// Parsed metadata from an FSVI file header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VectorMetadata {
    /// On-disk FSVI format version.
    pub fsvi_version: u16,
    /// Stable embedder id used to build the index.
    pub embedder_id: String,
    /// Model revision identifier (e.g. pinned commit hash).
    pub embedder_revision: String,
    /// Vector dimensionality.
    pub dimension: usize,
    /// Stored quantization.
    pub quantization: Quantization,
    /// Compaction generation counter (0-255) used for stale WAL detection.
    pub compaction_gen: u8,
    /// Shared publication identity of a multi-tier install (bd-miio8).
    ///
    /// Every tier published by one `TwoTierIndexBuilder::finish` carries the
    /// same non-zero nonce; a mismatch at open time means the pair is a
    /// mixed-generation survivor of a crash between tier installs. Zero is
    /// the legacy value (pre-nonce files and single-tier writers).
    pub publication_nonce: u16,
    /// Number of records in the index.
    pub record_count: usize,
    /// Byte offset to the aligned vector slab.
    pub vectors_offset: u64,
    /// Complete v2 identity/content bindings, absent for legacy v1 bytes.
    pub identity_v2: Option<FsviV2IdentityMetadata>,
}

/// Statistics returned by [`VectorIndex::vacuum`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VacuumStats {
    /// Records in the main index before vacuum.
    pub records_before: usize,
    /// Records in the main index after vacuum.
    pub records_after: usize,
    /// Tombstoned records removed by vacuum.
    pub tombstones_removed: usize,
    /// Approximate number of bytes reclaimed in the main index file.
    pub bytes_reclaimed: usize,
    /// Time taken by the vacuum operation.
    pub duration: Duration,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct RecordEntry {
    pub(crate) doc_id_hash: u64,
    pub(crate) doc_id_offset: u32,
    pub(crate) doc_id_len: u16,
    pub(crate) flags: u16,
}

impl RecordEntry {
    fn for_id(hash: u64, id: &str, offset: u64, flags: u16) -> SearchResult<Self> {
        // The format bounds each starting offset, not the end of the last ID.
        let doc_id_offset = u32::try_from(offset).map_err(|_| SearchError::InvalidConfig {
            field: "doc_id_offset".to_owned(),
            value: offset.to_string(),
            reason: "string table offset exceeds u32".to_owned(),
        })?;
        let doc_id_len = u16::try_from(id.len()).map_err(|_| SearchError::InvalidConfig {
            field: "doc_id_len".to_owned(),
            value: id.len().to_string(),
            reason: "doc_id length exceeds u16".to_owned(),
        })?;
        Ok(Self {
            doc_id_hash: hash,
            doc_id_offset,
            doc_id_len,
            flags,
        })
    }

    fn write_to(self, out: &mut impl Write) -> std::io::Result<()> {
        out.write_all(&self.doc_id_hash.to_le_bytes())?;
        out.write_all(&self.doc_id_offset.to_le_bytes())?;
        out.write_all(&self.doc_id_len.to_le_bytes())?;
        out.write_all(&self.flags.to_le_bytes())
    }
}

#[derive(Debug)]
pub(crate) enum VectorIndexData {
    Mutable(MmapMut),
    ReadOnly(Mmap),
    Immutable {
        bytes: Arc<[u8]>,
        range: Range<usize>,
    },
}

impl VectorIndexData {
    fn write_and_flush(&mut self, offset: usize, bytes: &[u8]) -> SearchResult<()> {
        let end = offset
            .checked_add(bytes.len())
            .ok_or_else(|| index_corrupted(Path::new("<fsvi>"), "write range overflow"))?;
        match self {
            Self::Mutable(mapping) => {
                if end > mapping.len() {
                    return Err(index_corrupted(
                        Path::new("<fsvi>"),
                        "write range extends beyond mapped data",
                    ));
                }
                mapping[offset..end].copy_from_slice(bytes);
                #[cfg(test)]
                wal::append_io_checkpoint(wal::WalAppendIoStage::FlagFlush)?;
                mapping
                    .flush_range(offset, bytes.len())
                    .map_err(SearchError::Io)
            }
            Self::ReadOnly(_) => Err(SearchError::InvalidConfig {
                field: "fsvi.writer_lock".to_owned(),
                value: "read-only mapping".to_owned(),
                reason: "mutating a published FSVI requires VectorIndex::open_writer and its retained exclusive writer lock".to_owned(),
            }),
            Self::Immutable { .. } => Err(SearchError::InvalidConfig {
                field: "fsvi_v2.mutation".to_owned(),
                value: "immutable-owned-image".to_owned(),
                reason: "FSVI v2 artifacts are immutable; create a new generation instead"
                    .to_owned(),
            }),
        }
    }
}

impl Deref for VectorIndexData {
    type Target = [u8];

    fn deref(&self) -> &Self::Target {
        match self {
            Self::Mutable(mapping) => mapping,
            Self::ReadOnly(mapping) => mapping,
            Self::Immutable { bytes, range } => &bytes[range.clone()],
        }
    }
}

/// The OS lock retained for the complete lifetime of an FSVI mapping.
///
/// A shared lock accompanies every read-only mapping; a mutable mapping is
/// created only after acquiring and retaining the exclusive counterpart. The
/// retained descriptor is load-bearing: dropping it while the mapping remains
/// live would reopen the cross-process mutation race that `memmap2` marks
/// unsafe.
///
/// Creator-process drop explicitly unlocks after the mapping is destroyed, so
/// an incidental descriptor inherited across fork/exec cannot prolong this
/// owner's lock. A child-side drop only closes its inherited descriptor. This
/// does not make continued use of an inherited mapping in a fork child safe;
/// it covers creator-owned mappings and children that close or exec.
#[derive(Debug)]
enum FsviMapLock {
    Shared {
        file: File,
        path: PathBuf,
        acquired: Instant,
        creator_pid: u32,
    },
    Exclusive {
        file: File,
        path: PathBuf,
        acquired: Instant,
        creator_pid: u32,
    },
}

#[derive(Debug)]
struct FsviOpenError {
    error: SearchError,
    lock_contended: bool,
}

#[derive(Clone, Copy)]
enum WalOpenRecovery {
    RemoveStale,
    KeepPrefix(u64),
}

impl From<SearchError> for FsviOpenError {
    fn from(error: SearchError) -> Self {
        Self {
            error,
            lock_contended: false,
        }
    }
}

impl FsviOpenError {
    fn map_lock(path: &Path, access: &str, error: &std::fs::TryLockError) -> Self {
        Self {
            error: map_lock_error(path, access, error),
            lock_contended: matches!(error, std::fs::TryLockError::WouldBlock),
        }
    }
}

impl FsviMapLock {
    const fn is_writer(&self) -> bool {
        matches!(self, Self::Exclusive { .. })
    }

    const fn mode(&self) -> &'static str {
        if self.is_writer() {
            "exclusive"
        } else {
            "shared"
        }
    }

    fn file(&self) -> &File {
        match self {
            Self::Shared { file, .. } | Self::Exclusive { file, .. } => file,
        }
    }

    fn path(&self) -> &Path {
        match self {
            Self::Shared { path, .. } | Self::Exclusive { path, .. } => path,
        }
    }

    fn acquired(&self) -> Instant {
        match self {
            Self::Shared { acquired, .. } | Self::Exclusive { acquired, .. } => *acquired,
        }
    }
}

/// Lock lifecycle tracing (`RUST_LOG=frankensearch_index::map_lock=debug`):
/// a refused `fsvi.map_lock` is only diagnosable when the holder that is
/// still alive can be named, so every acquisition and release is logged with
/// its mode, hold time, and thread.
impl Drop for FsviMapLock {
    fn drop(&mut self) {
        let (file, creator_pid) = match self {
            Self::Shared {
                file, creator_pid, ..
            }
            | Self::Exclusive {
                file, creator_pid, ..
            } => (file, *creator_pid),
        };
        if creator_pid != std::process::id() {
            // An inherited descriptor shares the creator's lock. Even an
            // explicit unlock from the child would release the creator's
            // still-live mapping, so child drop only closes its descriptor.
            return;
        }
        if let Err(error) = file.unlock() {
            tracing::warn!(
                target: "frankensearch_index::map_lock",
                path = %self.path().display(),
                mode = self.mode(),
                %error,
                "fsvi map lock explicit unlock failed; closing its descriptor"
            );
            return;
        }
        tracing::debug!(
            target: "frankensearch_index::map_lock",
            path = %self.path().display(),
            mode = self.mode(),
            held_ms = self.acquired().elapsed().as_millis(),
            thread = ?std::thread::current().id(),
            "fsvi map lock released"
        );
    }
}

#[derive(Debug)]
pub struct VectorIndex {
    pub(crate) path: PathBuf,
    // Declaration order is load-bearing: destroy the mapping before the
    // following guard explicitly releases its lock. Do not reorder these.
    pub(crate) data: VectorIndexData,
    map_lock: Option<FsviMapLock>,
    pub(crate) metadata: VectorMetadata,
    pub(crate) records_offset: usize,
    pub(crate) strings_offset: usize,
    pub(crate) vectors_offset: usize,
    /// WAL entries for incremental updates (empty if no WAL exists).
    pub(crate) wal_entries: Vec<wal::WalEntry>,
    /// WAL configuration.
    wal_config: WalConfig,
    /// A mutation with uncertain durability fences this owner until reopen.
    mutation_recovery_field: Option<&'static str>,
    /// Lazily-built int8 quantization of the (contiguous, F16) main vector region,
    /// for the optional int8 two-pass scan (`search_top_k_int8_two_pass`). Built on
    /// first two-pass use, so exact-only callers never pay the quantization cost or
    /// its footprint. One corpus-wide max-abs scale (see `quantize_f16_bytes_to_i8`).
    pub(crate) vectors_i8: OnceLock<Vec<i8>>,
    /// One cold-build owner at a time; contenders remain cancellation-aware.
    pub(crate) vectors_i8_building: AtomicBool,
    /// Lazily-built packed signed-4-bit quantization of the (contiguous, F16) main
    /// vector region — 2 dims/byte, `dim.div_ceil(2)` bytes per vector (half the int8
    /// slab) — for the optional 4-bit two-pass scan (`search_top_k_4bit_two_pass`).
    /// 16 levels stay lossless at mult≈5 on realistic data while halving pass-1
    /// bandwidth vs int8. Built on first 4-bit-two-pass use; other callers never pay.
    pub(crate) vectors_nibbles: OnceLock<Vec<u8>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FsviPublicationState {
    OwnedBytesOnly,
    PublishedWalAbsent,
}

/// Sealed owner of one fully validated immutable FSVI v2 byte image.
///
/// Construction copies pathname input into an owned [`Arc`] and then parses,
/// hashes, validates, searches, and serves rows exclusively from that exact
/// allocation. An image embedded in an admitted vector cohort instead retains
/// its validated range of the cohort's allocation, without copying the payload.
/// No file mapping or writable slice is retained. Replacing,
/// renaming, linking, or mutating the source pathname after construction cannot
/// alter this owner's search results.
///
/// The owner is safe for concurrent shared reads. A [`ValidatedFsviRowSource`]
/// borrows the owner, so Rust's lifetime rules prevent the row source from
/// outliving or becoming detached from the byte image it describes. The owner
/// intentionally exposes no conversion into a mutable/path-opened
/// [`VectorIndex`].
///
/// ```compile_fail
/// use frankensearch_index::ValidatedFsviBytes;
///
/// fn mutate(owner: &mut ValidatedFsviBytes) {
///     owner.append("forbidden", &[1.0, 0.0]);
/// }
/// ```
///
/// An owner is reachable only through admission against a validated
/// [`FsviV2IdentityBinding`]. None of the following shortcuts compile, and
/// each block below is a regression guard: if a later change adds the
/// corresponding public constructor, the block starts compiling and the
/// doctest fails.
///
/// Raw bytes alone cannot become an owner:
///
/// ```compile_fail
/// use frankensearch_index::ValidatedFsviBytes;
///
/// fn from_raw(bytes: &[u8]) -> ValidatedFsviBytes {
///     ValidatedFsviBytes::from_raw_bytes(bytes)
/// }
/// ```
///
/// The private fields cannot be assembled by hand:
///
/// ```compile_fail
/// use std::sync::Arc;
/// use frankensearch_index::ValidatedFsviBytes;
///
/// fn assemble(bytes: Arc<[u8]>) -> ValidatedFsviBytes {
///     ValidatedFsviBytes { bytes, ..unreachable!() }
/// }
/// ```
///
/// A bare fingerprint string is not an identity binding:
///
/// ```compile_fail
/// use std::sync::Arc;
/// use frankensearch_index::ValidatedFsviBytes;
///
/// fn from_fingerprint(bytes: Arc<[u8]>, fingerprint: &str) {
///     let _ = ValidatedFsviBytes::from_arc(bytes, fingerprint);
/// }
/// ```
///
/// Dimension-only metadata is not an identity binding either:
///
/// ```compile_fail
/// use frankensearch_index::FsviV2IdentityBinding;
///
/// fn dimension_only(dimension: usize) -> FsviV2IdentityBinding {
///     FsviV2IdentityBinding::new(dimension).expect("must not type-check")
/// }
/// ```
pub struct ValidatedFsviBytes {
    bytes: Arc<[u8]>,
    byte_range: Range<usize>,
    exported_image: OnceLock<Arc<[u8]>>,
    index: VectorIndex,
    witness: FsviV2Witness,
    identity_binding: FsviV2IdentityBinding,
    publication_state: FsviPublicationState,
}

impl fmt::Debug for ValidatedFsviBytes {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ValidatedFsviBytes")
            .field("witness", &self.witness)
            .field("publication_state", &self.publication_state)
            .finish_non_exhaustive()
    }
}

/// Sealed read-only row source whose lifetime is tied to one
/// [`ValidatedFsviBytes`] owner.
///
/// ```compile_fail
/// use frankensearch_index::{ValidatedFsviBytes, ValidatedFsviRowSource};
///
/// fn detach<'a>(owner: ValidatedFsviBytes) -> ValidatedFsviRowSource<'a> {
///     owner.row_source()
/// }
/// ```
#[derive(Clone, Copy)]
pub struct ValidatedFsviRowSource<'owner> {
    owner: &'owner ValidatedFsviBytes,
}

impl fmt::Debug for ValidatedFsviRowSource<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ValidatedFsviRowSource")
            .field("witness", self.owner.witness())
            .finish_non_exhaustive()
    }
}

/// One immutable physical FSVI row borrowed from its sealed owner.
pub struct ValidatedFsviRow<'owner> {
    physical_index: usize,
    doc_id: &'owner str,
    vector_bytes: &'owner [u8],
    flags: FsviRecordFlags,
}

impl fmt::Debug for ValidatedFsviRow<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ValidatedFsviRow")
            .field("physical_index", &self.physical_index)
            .field("doc_id", &"<redacted>")
            .field("vector_bytes", &self.vector_bytes.len())
            .field("flags", &self.flags)
            .finish()
    }
}

impl ValidatedFsviRow<'_> {
    /// Physical row position in the exact owned image.
    #[must_use]
    pub const fn physical_index(&self) -> usize {
        self.physical_index
    }

    /// Borrow the validated UTF-8 document identifier.
    #[must_use]
    pub const fn doc_id(&self) -> &str {
        self.doc_id
    }

    /// Borrow the exact persisted vector bytes.
    #[must_use]
    pub const fn vector_bytes(&self) -> &[u8] {
        self.vector_bytes
    }

    /// Validated LIVE/TOMBSTONE state.
    #[must_use]
    pub const fn flags(&self) -> FsviRecordFlags {
        self.flags
    }
}

impl ValidatedFsviRowSource<'_> {
    /// Exact witness of the byte owner backing this row source.
    #[must_use]
    pub const fn witness(&self) -> &FsviV2Witness {
        self.owner.witness()
    }

    /// Persisted vector dimension.
    #[must_use]
    pub const fn dimension(&self) -> usize {
        self.owner.dimension()
    }

    /// Persisted storage quantization.
    #[must_use]
    pub const fn quantization(&self) -> Quantization {
        self.owner.quantization()
    }

    /// Number of physical rows, including tombstones.
    #[must_use]
    pub const fn record_count(&self) -> usize {
        self.owner.record_count()
    }

    /// Number of searchable live rows.
    #[must_use]
    pub fn live_count(&self) -> usize {
        self.owner.live_count()
    }

    /// Number of retained tombstone rows.
    #[must_use]
    pub fn tombstone_count(&self) -> usize {
        self.owner.tombstone_count()
    }

    /// Full-width immutable generation.
    #[must_use]
    pub const fn generation(&self) -> ArtifactGenerationIdentityV1 {
        self.owner.witness.generation
    }

    /// Ordered live-document-set digest.
    #[must_use]
    pub const fn ordered_live_docset_digest(&self) -> &[u8; SHA256_BYTES] {
        &self.owner.witness.ordered_live_docset_digest
    }

    /// Exact vector-content digest.
    #[must_use]
    pub const fn vector_content_digest(&self) -> &[u8; SHA256_BYTES] {
        &self.owner.witness.vector_content_digest
    }

    /// Mathematical embedding-space fingerprint.
    #[must_use]
    pub const fn space_fingerprint(&self) -> &[u8; SHA256_BYTES] {
        &self.owner.witness.space_fingerprint
    }

    /// Complete frozen embedding-bundle fingerprint.
    #[must_use]
    pub const fn identity_bundle_fingerprint(&self) -> &[u8; SHA256_BYTES] {
        &self.owner.witness.identity_bundle_fingerprint
    }

    /// Embedding producer-attestation fingerprint.
    #[must_use]
    pub const fn producer_fingerprint(&self) -> &[u8; SHA256_BYTES] {
        &self.owner.witness.producer_fingerprint
    }

    /// Outer embedding-input-contract fingerprint.
    #[must_use]
    pub const fn input_fingerprint(&self) -> &[u8; SHA256_BYTES] {
        &self.owner.witness.input_fingerprint
    }

    /// Physical storage fingerprint.
    #[must_use]
    pub const fn storage_fingerprint(&self) -> &[u8; SHA256_BYTES] {
        &self.owner.witness.storage_fingerprint
    }

    /// Full-width generation fingerprint.
    #[must_use]
    pub const fn generation_fingerprint(&self) -> &[u8; SHA256_BYTES] {
        &self.owner.witness.generation_fingerprint
    }

    /// Borrow one validated physical row.
    ///
    /// # Errors
    ///
    /// Returns [`SearchError::InvalidConfig`] for an out-of-range row.
    pub fn row(&self, index: usize) -> SearchResult<ValidatedFsviRow<'_>> {
        self.owner.row(index)
    }
}

impl ValidatedFsviBytes {
    /// Admit an already owned immutable byte image.
    ///
    /// This constructor validates content and identity but does not claim that
    /// a pathname publication had no WAL sidecar. Use [`Self::open_published`]
    /// for published-generation admission.
    ///
    /// # Errors
    ///
    /// Returns typed legacy/upgrade outcomes, exact identity mismatch outcomes,
    /// or structural corruption.
    pub fn from_arc(
        bytes: Arc<[u8]>,
        expected: &FsviV2IdentityBinding,
    ) -> Result<Self, FsviAdmissionError> {
        Self::from_arc_with_state(bytes, expected, FsviPublicationState::OwnedBytesOnly)
    }

    /// Admit one complete FSVI image within an immutable aggregate allocation.
    /// Every offset and witness remains relative to the selected child image.
    pub(crate) fn from_arc_range(
        bytes: Arc<[u8]>,
        range: Range<usize>,
        expected: &FsviV2IdentityBinding,
    ) -> Result<Self, FsviAdmissionError> {
        Self::from_arc_range_with_state(
            bytes,
            range,
            expected,
            FsviPublicationState::OwnedBytesOnly,
        )
    }

    /// Open a published pathname into one immutable owned image.
    ///
    /// Linux and Android use a nonblocking, no-atime, no-follow open; other
    /// targets fail closed because literal timestamp preservation cannot be
    /// established with the available safe standard-library API. The final
    /// file must be a single-link regular inode. File identity, length, mode,
    /// link count, all timestamps, and containing-directory identity are
    /// compared before and after both the read and full semantic validation.
    ///
    /// # Errors
    ///
    /// Returns a typed snapshot rejection for unsafe path topology, mutation,
    /// unsupported no-atime operation, witness drift, or any adjacent WAL
    /// entry. Identity/version/content errors retain their normal typed forms.
    pub fn open_published(
        path: &Path,
        expected: &FsviV2IdentityBinding,
    ) -> Result<Self, FsviAdmissionError> {
        let snapshot = PublishedFsviPathSnapshot::read(path)?;
        let owner = Self::from_arc_with_state(
            Arc::clone(&snapshot.bytes),
            expected,
            FsviPublicationState::PublishedWalAbsent,
        )?;
        snapshot.verify()?;
        Ok(owner)
    }

    /// Reopen a published generation and require byte-for-byte witness equality.
    ///
    /// # Errors
    ///
    /// Returns [`FsviSnapshotRejectionReason::WitnessMismatch`] if the complete
    /// newly validated witness differs in any field.
    pub fn reopen_exact(
        path: &Path,
        expected: &FsviV2IdentityBinding,
        witness: &FsviV2Witness,
    ) -> Result<Self, FsviAdmissionError> {
        let owner = Self::open_published(path, expected)?;
        if owner.witness != *witness {
            return Err(snapshot_rejected(
                FsviSnapshotRejectionReason::WitnessMismatch,
                "reopened bytes differ from the complete expected witness",
            ));
        }
        Ok(owner)
    }

    /// Publish one completed sibling generation from its exact sealed bytes.
    ///
    /// The completed sibling is admitted before the destination is touched and
    /// remains in place as evidence. Publication copies only the admitted
    /// owner's exact bytes into a fresh same-directory file, syncs that file,
    /// atomically replaces the destination, and syncs the directory. Any stale
    /// destination WAL is removed and directory-synced only after the v2 main
    /// file is durable. Therefore a crash cannot leave the old main file with
    /// its committed WAL silently discarded; the only intermediate state is a
    /// v2 main file beside a WAL, which strict admission rejects fail-closed.
    ///
    /// The returned owner is an exact witness-checked reopen of the published
    /// pathname after WAL removal. No mutable [`VectorIndex`] is created or
    /// exposed for the v2 generation.
    ///
    /// # Errors
    ///
    /// Returns a typed admission error when the completed sibling is not an
    /// exact identity-complete v2 generation, the paths are not distinct
    /// siblings, publication or durability fails, a stale WAL cannot be
    /// removed, or the final bytes differ from the pre-publication witness.
    pub fn publish_completed_sibling(
        destination: &Path,
        completed_sibling: &Path,
        expected: &FsviV2IdentityBinding,
    ) -> Result<Self, FsviAdmissionError> {
        Self::publish_completed_sibling_with_hooks(
            destination,
            completed_sibling,
            expected,
            |_| Ok(()),
            || Ok(()),
            || Ok(()),
            || Ok(()),
        )
    }

    fn publish_completed_sibling_with_hooks<B, P, A, R>(
        destination: &Path,
        completed_sibling: &Path,
        expected: &FsviV2IdentityBinding,
        before_temp_admission: B,
        before_replace: P,
        after_main_sync: A,
        before_final_reopen: R,
    ) -> Result<Self, FsviAdmissionError>
    where
        B: FnOnce(&Path) -> SearchResult<()>,
        P: FnOnce() -> SearchResult<()>,
        A: FnOnce() -> SearchResult<()>,
        R: FnOnce() -> SearchResult<()>,
    {
        let destination_parent = snapshot_parent_or_current(destination);
        let completed_parent = snapshot_parent_or_current(completed_sibling);
        let destination_parent_metadata =
            fs::symlink_metadata(destination_parent).map_err(SearchError::Io)?;
        let completed_parent_metadata =
            fs::symlink_metadata(completed_parent).map_err(SearchError::Io)?;
        if !destination_parent_metadata.file_type().is_dir()
            || !completed_parent_metadata.file_type().is_dir()
        {
            return Err(snapshot_rejected(
                FsviSnapshotRejectionReason::DirectoryChangedDuringRead,
                "FSVI v2 publication requires real source and destination parent directories",
            ));
        }
        #[cfg(unix)]
        let same_parent = {
            let destination_parent_identity = stable_file_identity(&destination_parent_metadata);
            let completed_parent_identity = stable_file_identity(&completed_parent_metadata);
            destination_parent_identity.device == completed_parent_identity.device
                && destination_parent_identity.inode == completed_parent_identity.inode
        };
        #[cfg(not(unix))]
        let same_parent = fs::canonicalize(destination_parent)
            .and_then(|destination| {
                fs::canonicalize(completed_parent).map(|completed| destination == completed)
            })
            .map_err(SearchError::Io)?;
        if !same_parent {
            return Err(SearchError::InvalidConfig {
                field: "fsvi_v2.completed_sibling".to_owned(),
                value: completed_sibling.display().to_string(),
                reason: "completed generation and destination must share one parent directory"
                    .to_owned(),
            }
            .into());
        }
        let destination_identity = match fs::symlink_metadata(destination) {
            Ok(metadata) => Some(validate_single_link_regular_file(&metadata)?),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
            Err(error) => return Err(SearchError::Io(error).into()),
        };

        let completed_metadata_before =
            fs::symlink_metadata(completed_sibling).map_err(SearchError::Io)?;
        let completed_identity_before =
            validate_single_link_regular_file(&completed_metadata_before)?;
        let completed_owner = Self::open_published(completed_sibling, expected)?;
        let completed_metadata_after =
            fs::symlink_metadata(completed_sibling).map_err(SearchError::Io)?;
        let completed_identity_after =
            validate_single_link_regular_file(&completed_metadata_after)?;
        if completed_identity_before != completed_identity_after {
            return Err(snapshot_rejected(
                FsviSnapshotRejectionReason::PathChangedDuringRead,
                "completed sibling identity changed across sealed-byte admission",
            ));
        }
        #[cfg(unix)]
        let aliases_destination = destination_identity.is_some_and(|identity| {
            identity.device == completed_identity_after.device
                && identity.inode == completed_identity_after.inode
        });
        #[cfg(not(unix))]
        let aliases_destination = if destination_identity.is_some() {
            fs::canonicalize(destination)
                .and_then(|destination| {
                    fs::canonicalize(completed_sibling).map(|completed| destination == completed)
                })
                .map_err(SearchError::Io)?
        } else {
            false
        };
        if aliases_destination {
            return Err(SearchError::InvalidConfig {
                field: "fsvi_v2.completed_sibling".to_owned(),
                value: completed_sibling.display().to_string(),
                reason: "completed sibling and destination resolve to the same file".to_owned(),
            }
            .into());
        }

        let wal_path = wal::wal_path_for(destination);
        let aliases_destination_wal = match fs::symlink_metadata(&wal_path) {
            Ok(metadata) => {
                #[cfg(unix)]
                {
                    let identity = stable_file_identity(&metadata);
                    identity.device == completed_identity_after.device
                        && identity.inode == completed_identity_after.inode
                }
                #[cfg(not(unix))]
                {
                    !metadata.file_type().is_symlink()
                        && fs::canonicalize(&wal_path)
                            .and_then(|wal| {
                                fs::canonicalize(completed_sibling)
                                    .map(|completed| wal == completed)
                            })
                            .map_err(SearchError::Io)?
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => false,
            Err(error) => return Err(SearchError::Io(error).into()),
        };
        if aliases_destination_wal {
            return Err(SearchError::InvalidConfig {
                field: "fsvi_v2.completed_sibling".to_owned(),
                value: completed_sibling.display().to_string(),
                reason: "completed sibling resolves to the destination WAL pathname".to_owned(),
            }
            .into());
        }
        let witness = completed_owner.witness.clone();
        let completed_bytes = completed_owner.owned_bytes();

        let mut temporary =
            tempfile::NamedTempFile::new_in(destination_parent).map_err(SearchError::Io)?;
        temporary
            .as_file_mut()
            .write_all(completed_bytes.as_ref())
            .map_err(SearchError::Io)?;
        temporary.as_file().sync_all().map_err(SearchError::Io)?;
        before_temp_admission(temporary.path())?;
        let _validated_temporary = Self::reopen_exact(temporary.path(), expected, &witness)?;
        before_replace()?;
        replace_with_staged(temporary.into_temp_path(), destination, true).map_err(|error| {
            SearchError::Io(std::io::Error::new(
                error.kind(),
                format!(
                    "failed to atomically publish sealed FSVI v2 bytes at '{}': {error}",
                    destination.display(),
                ),
            ))
        })?;
        #[cfg(unix)]
        sync_parent_directory(destination)?;

        after_main_sync()?;

        let completed_metadata_before_wal =
            fs::symlink_metadata(completed_sibling).map_err(SearchError::Io)?;
        let completed_identity_before_wal =
            validate_single_link_regular_file(&completed_metadata_before_wal)?;
        if completed_identity_before_wal != completed_identity_after {
            return Err(snapshot_rejected(
                FsviSnapshotRejectionReason::PathChangedDuringRead,
                "completed sibling identity changed before destination WAL removal",
            ));
        }
        match fs::symlink_metadata(&wal_path) {
            Ok(_) => fs::remove_file(&wal_path).map_err(SearchError::Io)?,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(SearchError::Io(error).into()),
        }
        #[cfg(unix)]
        sync_parent_directory(&wal_path)?;

        before_final_reopen()?;
        Self::reopen_exact(destination, expected, &witness)
    }

    /// Redacted, serializable proof of the exact owned image.
    #[must_use]
    pub const fn witness(&self) -> &FsviV2Witness {
        &self.witness
    }

    /// Exact byte length of the admitted FSVI image.
    #[must_use]
    pub fn owned_byte_len(&self) -> usize {
        self.byte_range.len()
    }

    /// Obtain a shared copy of the exact immutable image admitted by this owner.
    ///
    /// A standalone image shares its original allocation. For a child image
    /// retained inside a cohort, the first call materializes only that child's
    /// bytes; later calls share the cached allocation. Ordinary search and row
    /// access keep using the cohort without materializing this export.
    /// The returned allocation grants neither mutable access to the owner nor a
    /// pathname publication proof. Consumers must retain or recheck its binding.
    #[must_use]
    pub fn owned_bytes(&self) -> Arc<[u8]> {
        if self.byte_range == (0..self.bytes.len()) {
            Arc::clone(&self.bytes)
        } else {
            Arc::clone(
                self.exported_image
                    .get_or_init(|| Arc::from(self.image_bytes())),
            )
        }
    }

    fn image_bytes(&self) -> &[u8] {
        &self.bytes[self.byte_range.clone()]
    }

    /// Bind retained vector bytes to a strictly newer artifact generation.
    ///
    /// Only the canonical v2 header is rebuilt. Every byte after the header
    /// is preserved, including physical row order, flags, tombstones, padding
    /// and the exact F16/F32 vector representation. The complete frozen model
    /// identity, publication nonce and content/docset digests are unchanged.
    /// This makes recovery independent of model inference and avoids a lossy
    /// decode/re-encode pass (including F16 rows rounded to zero).
    ///
    /// The budget bounds the encoded output image, not total process memory.
    /// Copying checks cancellation between bounded chunks; typed admission is
    /// checked before and after its synchronous validation pass. The returned
    /// owner is memory-only and carries no published-path/WAL witness.
    ///
    /// # Errors
    /// Returns cancellation, allocation/budget or invalid-generation errors.
    /// Returns an admission error if the rebuilt image fails its full binding
    /// or changes any retained content witness.
    pub fn rebind_generation(
        &self,
        cx: &frankensearch_core::Cx,
        generation: ArtifactGenerationIdentityV1,
        max_image_bytes: usize,
    ) -> SearchResult<Self> {
        self.rebind_generation_inner(cx, generation, None, max_image_bytes)
    }

    /// Rebind retained vectors while tombstoning selected live document IDs.
    ///
    /// The successor must be strictly newer. Matching live rows become
    /// tombstones; absent IDs and already tombstoned rows are no-ops. Physical
    /// row positions, document strings, padding, publication nonce and every
    /// stored F16/F32 vector byte remain unchanged. In particular, retained F16
    /// rows rounded to zero need no model or lossy decode/re-encode pass.
    /// The canonical header binds the successor to the surviving ordered live
    /// document set and the unchanged complete vector slab.
    ///
    /// This returns a fully admitted memory-only owner and never modifies the
    /// original allocation, opens a path or publishes a generation. It does not
    /// compact the image: the output budget must cover every retained row,
    /// including tombstones. Cancellation is checked during the bounded copy
    /// and each document scan, and before and after full typed admission.
    ///
    /// # Errors
    /// Has the generation, allocation, budget and admission errors of
    /// [`Self::rebind_generation`], and propagates row or cancellation failures.
    pub fn rebind_generation_with_deletions(
        &self,
        cx: &frankensearch_core::Cx,
        generation: ArtifactGenerationIdentityV1,
        deleted: &BTreeSet<String>,
        max_image_bytes: usize,
    ) -> SearchResult<Self> {
        self.rebind_generation_inner(cx, generation, Some(deleted), max_image_bytes)
    }

    /// Create a strictly newer, zero-row image with this owner's frozen identity.
    ///
    /// The successor retains the storage contract and publication nonce. It owns
    /// only a canonical header and alignment padding. The predecessor remains
    /// readable through its existing owner. No files are opened or changed.
    ///
    /// # Errors
    /// Returns cancellation, invalid-generation, budget or image-admission errors.
    pub fn empty_successor(
        &self,
        cx: &frankensearch_core::Cx,
        generation: ArtifactGenerationIdentityV1,
        max_image_bytes: usize,
    ) -> SearchResult<Self> {
        Self::rebind_checkpoint(cx)?;
        self.require_newer_generation(generation)?;
        let binding =
            FsviV2IdentityBinding::new(generation, self.identity_binding.frozen_identity.clone())?;
        let header_len = u64::try_from(fsvi_v2_header_len(&binding)?)
            .map_err(|_| fsvi_v2_config_error("header_size", "must fit in u64"))?;
        let vectors_offset = align_up(header_len, VECTOR_ALIGN_BYTES)?;
        let len = usize::try_from(vectors_offset)
            .ok()
            .filter(|&len| len <= max_image_bytes)
            .ok_or_else(|| {
                fsvi_v2_config_error(
                    "rebind_generation.max_image_bytes",
                    "empty vector image exceeds the encoded output budget",
                )
            })?;
        let mut bytes = build_v2_header(
            &binding,
            self.metadata().publication_nonce,
            0,
            vectors_offset,
            ordered_docset_digest(&[]),
            vector_content_digest_from_bytes(0, binding.dimension, binding.quantization, &[])?,
        )?;
        bytes.resize(len, 0);
        Self::rebind_checkpoint(cx)?;
        let owner = Self::admit_rebound_image(bytes, &binding)?;
        Self::rebind_checkpoint(cx)?;
        Ok(owner)
    }

    fn rebind_checkpoint(cx: &frankensearch_core::Cx) -> SearchResult<()> {
        if cx.checkpoint().is_err() || cx.is_cancel_requested() {
            Err(SearchError::Cancelled {
                phase: "fsvi_v2.rebind_generation".to_owned(),
                reason: "operation cancelled".to_owned(),
            })
        } else {
            Ok(())
        }
    }

    fn require_newer_generation(
        &self,
        generation: ArtifactGenerationIdentityV1,
    ) -> SearchResult<()> {
        if generation.sequence <= self.identity_binding.generation.sequence {
            return Err(fsvi_v2_config_error(
                "rebind_generation.generation",
                "replacement generation sequence must strictly increase",
            ));
        }
        Ok(())
    }

    fn admit_rebound_image(bytes: Vec<u8>, binding: &FsviV2IdentityBinding) -> SearchResult<Self> {
        Self::from_arc(Arc::from(bytes), binding).map_err(|error| match error {
            FsviAdmissionError::Index(error) => error,
            other => fsvi_v2_config_error("rebind_generation.admission", &other.to_string()),
        })
    }

    fn rebind_generation_inner(
        &self,
        cx: &frankensearch_core::Cx,
        generation: ArtifactGenerationIdentityV1,
        deleted: Option<&BTreeSet<String>>,
        max_image_bytes: usize,
    ) -> SearchResult<Self> {
        let checkpoint = || Self::rebind_checkpoint(cx);
        checkpoint()?;
        self.require_newer_generation(generation)?;
        let retained = self.image_bytes();
        if retained.len() > max_image_bytes {
            return Err(fsvi_v2_config_error(
                "rebind_generation.max_image_bytes",
                "retained vector image exceeds the encoded output budget",
            ));
        }
        let binding =
            FsviV2IdentityBinding::new(generation, self.identity_binding.frozen_identity.clone())?;
        let identity = self.identity_v2();
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(retained.len()).map_err(|_| {
            fsvi_v2_config_error(
                "rebind_generation.allocation",
                "could not reserve the bounded replacement image",
            )
        })?;
        for chunk in retained.chunks(64 * 1024) {
            checkpoint()?;
            bytes.extend_from_slice(chunk);
        }
        let (live_count, ordered_docset) =
            if let Some(deleted) = deleted.filter(|ids| !ids.is_empty()) {
                self.tombstone_rebound_rows(&mut bytes, deleted, &checkpoint)?
            } else {
                (self.witness.live_count, identity.ordered_live_docset_digest)
            };
        let header = build_v2_header(
            &binding,
            self.metadata().publication_nonce,
            self.record_count(),
            self.metadata().vectors_offset,
            ordered_docset,
            identity.vector_content_digest,
        )?;
        if header.len() != identity.header_size {
            return Err(fsvi_v2_config_error(
                "rebind_generation.header",
                "generation rebinding must preserve the canonical header length",
            ));
        }
        bytes[..header.len()].copy_from_slice(&header);
        checkpoint()?;
        let rebound = Self::admit_rebound_image(bytes, &binding)?;
        checkpoint()?;
        let mut expected = self.witness.clone();
        expected.generation = generation;
        expected.generation_fingerprint = binding.generation_fingerprint;
        expected.ordered_live_docset_digest = ordered_docset;
        expected.live_count = live_count;
        expected.tombstone_count =
            expected
                .record_count
                .checked_sub(live_count)
                .ok_or_else(|| {
                    fsvi_v2_config_error(
                        "rebind_generation.witness",
                        "surviving live rows cannot exceed the retained physical row count",
                    )
                })?;
        expected.whole_image_sha256 = rebound.witness.whole_image_sha256;
        if rebound.witness != expected {
            return Err(fsvi_v2_config_error(
                "rebind_generation.witness",
                "generation rebinding changed an unselected identity or content witness",
            ));
        }
        Ok(rebound)
    }

    /// Change only flag words in the private copy and derive its live-docset
    /// digest from the admitted source rows in their original physical order.
    fn tombstone_rebound_rows(
        &self,
        bytes: &mut [u8],
        deleted: &BTreeSet<String>,
        checkpoint: &impl Fn() -> SearchResult<()>,
    ) -> SearchResult<(u64, [u8; SHA256_BYTES])> {
        let mut live_count = self.witness.live_count;
        for physical in 0..self.record_count() {
            checkpoint()?;
            let row = self.row(physical)?;
            if !row.flags().is_live() || !deleted.contains(row.doc_id()) {
                continue;
            }
            let flags_start = physical
                .checked_mul(RECORD_SIZE_BYTES)
                .and_then(|offset| offset.checked_add(self.identity_v2().header_size))
                .and_then(|offset| offset.checked_add(14))
                .ok_or_else(|| {
                    fsvi_v2_config_error(
                        "rebind_generation.deletion",
                        "retained row flag offset overflow",
                    )
                })?;
            let flags_end = flags_start.checked_add(2).ok_or_else(|| {
                fsvi_v2_config_error(
                    "rebind_generation.deletion",
                    "retained row flag range overflow",
                )
            })?;
            bytes
                .get_mut(flags_start..flags_end)
                .ok_or_else(|| {
                    fsvi_v2_config_error(
                        "rebind_generation.deletion",
                        "retained row flags exceed the private image",
                    )
                })?
                .copy_from_slice(&FsviRecordFlags::TOMBSTONE.bits().to_le_bytes());
            live_count = live_count.checked_sub(1).ok_or_else(|| {
                fsvi_v2_config_error(
                    "rebind_generation.deletion",
                    "deleted rows exceed the admitted live count",
                )
            })?;
        }
        if live_count == self.witness.live_count {
            return Ok((live_count, self.identity_v2().ordered_live_docset_digest));
        }
        let mut hasher = Sha256::new();
        update_digest_domain(&mut hasher, ORDERED_DOCSET_DIGEST_DOMAIN);
        hasher.update(live_count.to_be_bytes());
        for physical in 0..self.record_count() {
            checkpoint()?;
            let row = self.row(physical)?;
            if !row.flags().is_live() || deleted.contains(row.doc_id()) {
                continue;
            }
            let id = row.doc_id().as_bytes();
            hasher.update(
                u64::try_from(id.len())
                    .map_err(|_| {
                        fsvi_v2_config_error(
                            "rebind_generation.deletion",
                            "retained document ID length does not fit in u64",
                        )
                    })?
                    .to_be_bytes(),
            );
            hasher.update(id);
        }
        Ok((live_count, hasher.finalize().into()))
    }

    /// Whether pathname construction proved WAL absence for this published
    /// generation. An owner created with [`Self::from_arc`] returns `false`.
    #[must_use]
    pub const fn published_wal_absent(&self) -> bool {
        matches!(
            self.publication_state,
            FsviPublicationState::PublishedWalAbsent
        )
    }

    /// Borrow a row source that cannot outlive this owner.
    #[must_use]
    pub const fn row_source(&self) -> ValidatedFsviRowSource<'_> {
        ValidatedFsviRowSource { owner: self }
    }

    /// Owner-bound native HNSW can build or load only against this exact owner.
    #[must_use]
    pub const fn ann_admission(&self) -> FsviAnnAdmission {
        FsviAnnAdmission::Enabled
    }

    /// Exact top-k search over the owned image.
    ///
    /// This delegates to the normal index search implementation while its
    /// backing store is the owner's exact [`Arc`] allocation, preventing search
    /// and witness logic from drifting onto different bytes.
    ///
    /// # Errors
    ///
    /// Returns the normal exact-search errors for a query dimension mismatch,
    /// non-finite query values, or structurally invalid row data.
    pub fn search_top_k(
        &self,
        query: &[f32],
        limit: usize,
        filter: Option<&dyn frankensearch_core::filter::SearchFilter>,
    ) -> SearchResult<Vec<frankensearch_core::VectorHit>> {
        self.index.search_top_k(query, limit, filter)
    }

    /// Exact top-k with typed zero-signal classification.
    ///
    /// # Errors
    ///
    /// Returns the normal classified-search errors for a query dimension
    /// mismatch, non-finite query values, or structurally invalid row data.
    pub fn search_top_k_classified(
        &self,
        query: &[f32],
        limit: usize,
        filter: Option<&dyn frankensearch_core::filter::SearchFilter>,
    ) -> SearchResult<ClassifiedHits> {
        self.index.search_top_k_classified(query, limit, filter)
    }

    /// Full parsed metadata.
    #[must_use]
    pub const fn metadata(&self) -> &VectorMetadata {
        self.index.metadata()
    }

    /// Validated logical model id retained for diagnostics only.
    #[must_use]
    pub fn embedder_id(&self) -> &str {
        self.index.embedder_id()
    }

    /// Validated immutable model revision retained for diagnostics only.
    #[must_use]
    pub fn embedder_revision(&self) -> &str {
        self.index.embedder_revision()
    }

    /// Always true for a successfully constructed sealed owner.
    #[must_use]
    pub const fn is_identity_admitted_v2(&self) -> bool {
        true
    }

    /// Complete v2 identity/content metadata.
    #[must_use]
    pub fn identity_v2(&self) -> &FsviV2IdentityMetadata {
        self.index
            .identity_v2()
            .expect("ValidatedFsviBytes construction requires FSVI v2 identity metadata")
    }

    /// Complete caller-owned binding checked against this immutable image.
    ///
    /// Retaining the admitted binding preserves producer and input contracts
    /// for consumers that materialize these vectors in another representation.
    #[must_use]
    pub const fn identity_binding(&self) -> &FsviV2IdentityBinding {
        &self.identity_binding
    }

    /// Persisted vector dimension.
    #[must_use]
    pub const fn dimension(&self) -> usize {
        self.index.dimension()
    }

    /// Persisted storage quantization.
    #[must_use]
    pub const fn quantization(&self) -> Quantization {
        self.index.quantization()
    }

    /// Number of physical rows, including tombstones.
    #[must_use]
    pub const fn record_count(&self) -> usize {
        self.index.record_count()
    }

    /// Number of searchable live rows.
    #[must_use]
    pub fn live_count(&self) -> usize {
        usize::try_from(self.witness.live_count).unwrap_or(usize::MAX)
    }

    /// Number of retained tombstone rows.
    #[must_use]
    pub fn tombstone_count(&self) -> usize {
        usize::try_from(self.witness.tombstone_count).unwrap_or(usize::MAX)
    }

    /// Resolve a document id from the exact owned image.
    ///
    /// # Errors
    ///
    /// Returns [`SearchError::InvalidConfig`] for an out-of-range row or
    /// [`SearchError::IndexCorrupted`] if its validated string range cannot be
    /// decoded.
    pub fn doc_id_at(&self, index: usize) -> SearchResult<&str> {
        self.index.doc_id_at(index)
    }

    /// Decode a row vector as f32.
    ///
    /// # Errors
    ///
    /// Returns [`SearchError::InvalidConfig`] for an out-of-range row or a
    /// decoding error if its persisted vector bytes are structurally invalid.
    pub fn vector_at_f32(&self, index: usize) -> SearchResult<Vec<f32>> {
        self.index.vector_at_f32(index)
    }

    /// Find the first physical row with the requested document hash.
    #[must_use]
    pub fn find_index_by_doc_hash(&self, doc_id_hash: u64) -> Option<usize> {
        self.index.find_index_by_doc_hash(doc_id_hash)
    }

    /// Resolve one exact live document identifier in the retained image.
    ///
    /// The sorted hash range is only a lookup accelerator: collisions are
    /// checked against the complete identifier, and tombstones never resolve.
    /// The returned row keeps its physical coordinate and borrows this owner.
    /// No vector is decoded or copied, and no pathname is opened.
    ///
    /// # Errors
    /// Returns a structural row or document-range error if the admitted image
    /// cannot satisfy its validated lookup invariants.
    pub fn find_live_row_by_doc_id(
        &self,
        doc_id: &str,
    ) -> SearchResult<Option<ValidatedFsviRow<'_>>> {
        self.index
            .find_index_by_doc_id(doc_id)?
            .map(|physical| self.row(physical))
            .transpose()
    }

    /// Borrow one validated physical row.
    ///
    /// # Errors
    ///
    /// Returns [`SearchError::InvalidConfig`] for an out-of-range row or
    /// [`SearchError::IndexCorrupted`] if its validated document range cannot
    /// be decoded.
    pub fn row(&self, index: usize) -> SearchResult<ValidatedFsviRow<'_>> {
        let entry = self.index.record_at(index)?;
        Ok(ValidatedFsviRow {
            physical_index: index,
            doc_id: self.index.doc_id_at(index)?,
            vector_bytes: self.index.vector_bytes(index)?,
            flags: FsviRecordFlags(entry.flags),
        })
    }

    #[cfg(test)]
    fn owner_and_search_share_allocation(&self) -> bool {
        matches!(
            &self.index.data,
            VectorIndexData::Immutable { bytes, range }
                if Arc::ptr_eq(&self.bytes, bytes) && *range == self.byte_range
        )
    }

    fn from_arc_with_state(
        bytes: Arc<[u8]>,
        expected: &FsviV2IdentityBinding,
        publication_state: FsviPublicationState,
    ) -> Result<Self, FsviAdmissionError> {
        let range = 0..bytes.len();
        Self::from_arc_range_with_state(bytes, range, expected, publication_state)
    }

    fn from_arc_range_with_state(
        bytes: Arc<[u8]>,
        range: Range<usize>,
        expected: &FsviV2IdentityBinding,
        publication_state: FsviPublicationState,
    ) -> Result<Self, FsviAdmissionError> {
        const OWNED_PATH: &str = "<owned-fsvi-v2>";
        let path = Path::new(OWNED_PATH);
        let image = bytes
            .get(range.clone())
            .ok_or_else(|| index_corrupted(path, "retained image range is out of bounds"))?;
        if image.len() < 6 {
            return Err(index_corrupted(path, "magic and version are truncated").into());
        }
        if image[..4] != FSVI_MAGIC {
            return Err(index_corrupted(path, "invalid FSVI magic bytes").into());
        }
        let version = u16::from_le_bytes(
            image[4..6]
                .try_into()
                .expect("owned FSVI version field has fixed width"),
        );
        match version {
            FSVI_VERSION => {
                let _ = parse_header(path, image)?;
                return Err(FsviAdmissionError::ReindexRequired(
                    FsviReindexRequired {
                        reason: FsviReindexReason::LegacyUnidentified,
                        found_version: FSVI_VERSION,
                        detail: "FSVI v1 has no complete embedding-space, storage, content, or full-width generation identity; rebuild from source into a separate v2 generation"
                            .to_owned(),
                    },
                ));
            }
            FSVI_V2_VERSION => {}
            found if found > FSVI_V2_VERSION => {
                return Err(FsviAdmissionError::UpgradeRequired(FsviUpgradeRequired {
                    found_version: found,
                    supported_version: FSVI_V2_VERSION,
                }));
            }
            found => {
                return Err(index_corrupted(
                    path,
                    format!("unsupported historical FSVI schema version {found}"),
                )
                .into());
            }
        }

        let (metadata, header_len) = parse_v2_header(path, image)?;
        validate_expected_v2_binding(path, &metadata, expected)?;
        let (records_offset, strings_offset, vectors_offset) =
            validate_v2_layout_len(path, &metadata, header_len, image.len())?;
        let content = validate_v2_records_and_content(
            path,
            image,
            &metadata,
            records_offset,
            strings_offset,
            vectors_offset,
        )?;
        let identity = metadata
            .identity_v2
            .as_ref()
            .ok_or_else(|| index_corrupted(path, "v2 metadata omitted identity bindings"))?;
        let byte_len = u64::try_from(image.len())
            .map_err(|_| index_corrupted(path, "owned image length does not fit in u64"))?;
        let dimension = u32::try_from(metadata.dimension)
            .map_err(|_| index_corrupted(path, "dimension does not fit in u32"))?;
        let record_count = u64::try_from(metadata.record_count)
            .map_err(|_| index_corrupted(path, "record count does not fit in u64"))?;
        let witness = FsviV2Witness {
            schema_version: FSVI_WITNESS_SCHEMA_V1,
            fsvi_version: FSVI_V2_VERSION,
            byte_len,
            whole_image_sha256: Sha256::digest(image).into(),
            generation: identity.generation,
            identity_bundle_fingerprint: identity.identity_bundle_fingerprint,
            space_fingerprint: identity.space_fingerprint,
            producer_fingerprint: identity.producer_fingerprint,
            input_fingerprint: identity.input_fingerprint,
            storage_fingerprint: identity.storage_fingerprint,
            generation_fingerprint: identity.generation_fingerprint,
            ordered_live_docset_digest: identity.ordered_live_docset_digest,
            vector_content_digest: identity.vector_content_digest,
            dimension,
            quantization: metadata.quantization,
            record_count,
            live_count: content.live_count,
            tombstone_count: content.tombstone_count,
        };

        let warm_up_config = WarmUpConfig::from_env();
        if !matches!(warm_up_config.strategy, WarmUpStrategy::None) {
            let _ = warmup::warm_up_bytes(image, header_len, &warm_up_config, None);
        }

        let index = VectorIndex {
            path: PathBuf::from(OWNED_PATH),
            data: VectorIndexData::Immutable {
                bytes: Arc::clone(&bytes),
                range: range.clone(),
            },
            map_lock: None,
            metadata,
            records_offset,
            strings_offset,
            vectors_offset,
            wal_entries: Vec::new(),
            wal_config: WalConfig::default(),
            mutation_recovery_field: None,
            vectors_i8: OnceLock::new(),
            vectors_i8_building: AtomicBool::new(false),
            vectors_nibbles: OnceLock::new(),
        };
        Ok(Self {
            bytes,
            byte_range: range,
            exported_image: OnceLock::new(),
            index,
            witness,
            identity_binding: expected.clone(),
            publication_state,
        })
    }
}

impl VectorIndex {
    /// Inspect an FSVI header without adopting, relabeling, or mutating it.
    ///
    /// Valid v1 bytes are always reported as
    /// [`FsviInspection::ReindexRequired`] with
    /// [`FsviReindexReason::LegacyUnidentified`]. A future schema is
    /// [`FsviInspection::UpgradeRequired`]. Bad magic, truncation, malformed
    /// identity material, or CRC drift remains actual
    /// [`SearchError::IndexCorrupted`].
    ///
    /// # Errors
    ///
    /// Returns index-not-found/I/O errors or actual structural corruption.
    pub fn inspect(path: &Path) -> SearchResult<FsviInspection> {
        let (version, header) = read_header_for_inspection(path)?;
        match version {
            FSVI_VERSION => {
                let _ = parse_header(path, &header)?;
                Ok(FsviInspection::ReindexRequired(FsviReindexRequired {
                    reason: FsviReindexReason::LegacyUnidentified,
                    found_version: FSVI_VERSION,
                    detail: "FSVI v1 has no complete embedding-space, storage, content, or full-width generation identity; rebuild from source into a separate v2 generation"
                        .to_owned(),
                }))
            }
            FSVI_V2_VERSION => {
                let (metadata, _) = parse_v2_header(path, &header)?;
                Ok(FsviInspection::V2IdentityComplete(Box::new(metadata)))
            }
            found if found > FSVI_V2_VERSION => {
                Ok(FsviInspection::UpgradeRequired(FsviUpgradeRequired {
                    found_version: found,
                    supported_version: FSVI_V2_VERSION,
                }))
            }
            found => Err(index_corrupted(
                path,
                format!("unsupported historical FSVI schema version {found}"),
            )),
        }
    }

    /// Open and fully admit one immutable identity-complete FSVI v2 artifact
    /// into a sealed byte owner.
    ///
    /// The pathname is opened with no-atime and no-follow semantics, copied
    /// once into an [`Arc`], and checked against pre/post inode and directory
    /// identity. Header inspection, complete admission, witness hashing, exact
    /// search, and row access all consume that same allocation. Published
    /// admission rejects every WAL directory entry, including an empty or valid
    /// sidecar.
    ///
    /// # Errors
    ///
    /// Returns typed source-reindex or reader-upgrade outcomes for recognized
    /// incompatible formats. I/O and actual corruption are wrapped in
    /// [`FsviAdmissionError::Index`].
    pub fn open_admitted_v2(
        path: &Path,
        expected: &FsviV2IdentityBinding,
    ) -> Result<ValidatedFsviBytes, FsviAdmissionError> {
        ValidatedFsviBytes::open_published(path, expected)
    }

    /// Open an existing legacy FSVI index through an exclusive writer lock.
    ///
    /// This compatibility entry point retains an exclusive OS lock for as
    /// long as its writable map can expose bytes. Query-only consumers should
    /// use [`Self::open_read_only`] so they can coexist under shared locks.
    ///
    /// # Errors
    ///
    /// Returns `SearchError::IndexNotFound` if the file does not exist and
    /// `SearchError::IndexCorrupted` when header/layout validation fails.
    pub fn open(path: &Path) -> SearchResult<Self> {
        Self::open_writer(path)
    }

    /// Open an existing FSVI index through a shared lock and read-only map.
    ///
    /// This is the normal published-artifact query path. It retains a shared
    /// OS lock for as long as its mapping can expose bytes, preventing a
    /// cooperating writer from creating a writable map until every reader has
    /// dropped its handle.
    ///
    /// # Errors
    ///
    /// Returns `SearchError::IndexNotFound` for a missing artifact,
    /// `SearchError::IndexCorrupted` for invalid bytes, or a typed
    /// `fsvi.map_lock` refusal when a cooperating writer is live.
    pub fn open_read_only(path: &Path) -> SearchResult<Self> {
        Self::open_with_lock(path, false).map_err(|error| error.error)
    }

    /// Open an existing legacy FSVI index for mutation.
    ///
    /// The returned index retains an exclusive OS lock for its complete
    /// lifetime before creating its writable map. If any reader or writer
    /// already holds the artifact lock, this returns a typed configuration
    /// refusal instead of mapping bytes writable.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::open`], plus a typed
    /// `fsvi.map_lock` refusal when the artifact is already mapped by a
    /// cooperating reader or writer.
    pub fn open_writer(path: &Path) -> SearchResult<Self> {
        Self::open_with_lock(path, true).map_err(|error| error.error)
    }

    /// Open a legacy FSVI writer without waiting for active readers or writers.
    ///
    /// Returns `Ok(None)` only when the OS reports lock contention. A successful
    /// open retains the same exclusive lock and validation as [`Self::open_writer`].
    ///
    /// # Errors
    ///
    /// Returns all other lock, I/O, and artifact validation failures unchanged.
    pub fn try_open_writer(path: &Path) -> SearchResult<Option<Self>> {
        Self::try_lock_writer(path)?
            .map(Self::open_locked)
            .transpose()
    }

    /// Open legacy FSVI writers in input order under a shared admission step.
    /// Acquire every lock and validate every main and WAL header before doing
    /// any WAL recovery. Paths must refer to distinct indexes.
    ///
    /// Returns `Ok(None)` on lock contention, releasing acquired locks without
    /// opening any WAL. A malformed WAL header is returned as an error without
    /// quarantining it. Valid prefixes of torn WALs are recovered after admission.
    ///
    /// # Errors
    ///
    /// Returns other lock, I/O, and index validation failures.
    pub fn try_open_writers<'a>(
        paths: impl IntoIterator<Item = &'a Path>,
    ) -> SearchResult<Option<Vec<Self>>> {
        match Self::open_writers_classified(paths) {
            Ok(indexes) => Ok(Some(indexes)),
            Err(FsviOpenError {
                lock_contended: true,
                ..
            }) => Ok(None),
            Err(error) => Err(error.error),
        }
    }

    /// Admit legacy FSVI writers together, returning the affected path on any
    /// lock refusal. Uses the same strict validation as [`Self::try_open_writers`].
    ///
    /// # Errors
    ///
    /// Returns lock refusals, I/O errors, and index validation failures.
    pub fn open_writers<'a>(paths: impl IntoIterator<Item = &'a Path>) -> SearchResult<Vec<Self>> {
        Self::open_writers_classified(paths).map_err(|error| error.error)
    }

    fn open_writers_classified<'a>(
        paths: impl IntoIterator<Item = &'a Path>,
    ) -> Result<Vec<Self>, FsviOpenError> {
        let mut locked = Vec::new();
        let mut base = PathBuf::new();
        for path in paths {
            // Resolve the group's relative roles against a single directory.
            // Absolute-only groups work even if the current directory is gone.
            if path.is_relative() && base.as_os_str().is_empty() {
                base = std::env::current_dir().map_err(SearchError::Io)?;
            }
            locked.push(Self::acquire_map_lock(&base.join(path), true)?);
        }
        let admitted = locked
            .into_iter()
            .map(|lock| Self::prepare_locked(lock, false))
            .collect::<SearchResult<Vec<_>>>()?;
        admitted
            .into_iter()
            .map(|(index, recovery)| {
                index.recover_wal_after_open(recovery)?;
                Ok(index)
            })
            .collect::<SearchResult<Vec<_>>>()
            .map_err(Into::into)
    }

    fn try_lock_writer(path: &Path) -> SearchResult<Option<FsviMapLock>> {
        match Self::acquire_map_lock(path, true) {
            Ok(lock) => Ok(Some(lock)),
            Err(FsviOpenError {
                lock_contended: true,
                ..
            }) => Ok(None),
            Err(error) => Err(error.error),
        }
    }

    fn open_with_lock(path: &Path, writer: bool) -> Result<Self, FsviOpenError> {
        let map_lock = Self::acquire_map_lock(path, writer)?;
        Ok(Self::open_locked(map_lock)?)
    }

    fn publication_incumbent(path: &Path) -> SearchResult<Option<PublicationIncumbent>> {
        let path = std::path::absolute(path)?;
        match fs::symlink_metadata(&path) {
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(error.into()),
            Ok(_) => {}
        }
        // Readers may keep their snapshot. A shared lock excludes ordinary writers
        // and compactors, but only the publication guard excludes another installer.
        let publication = FsviPublicationGuard::acquire(&path)?;
        let main = Self::acquire_map_lock(&path, false).map_err(|error| error.error)?;
        Ok(Some(PublicationIncumbent {
            main,
            _publication: publication,
        }))
    }

    fn acquire_map_lock(path: &Path, writer: bool) -> Result<FsviMapLock, FsviOpenError> {
        // The map, its lock, and all later WAL and compaction operations
        // must refer to the directory selected at admission.
        let absolute = std::path::absolute(path).map_err(SearchError::Io)?;
        let path = absolute.as_path();
        let file = open_fsvi_main_file(path, writer).map_err(|e| fsvi_open_error(path, e))?;
        Self::lock_current_file(path, file, writer)
    }

    fn lock_current_file(path: &Path, file: File, writer: bool) -> Result<FsviMapLock, FsviOpenError> {
        let guard = Self::lock_file(path, file, writer)?;
        // A contender can open the predecessor, pause, then acquire that
        // obsolete inode's lock after a completed rewrite. Check the binding
        // under the lock before opening the pathname's WAL or mapping bytes.
        ensure_selected_fsvi_file(guard.file(), path)?;
        Ok(guard)
    }

    fn lock_file(path: &Path, file: File, writer: bool) -> Result<FsviMapLock, FsviOpenError> {
        let acquired = Instant::now();
        let map_lock = if writer {
            file.try_lock().map_err(|error| {
                tracing::debug!(
                    target: "frankensearch_index::map_lock",
                    path = %path.display(),
                    mode = "exclusive",
                    thread = ?std::thread::current().id(),
                    "fsvi map lock refused: {error}"
                );
                FsviOpenError::map_lock(path, "exclusive writer", &error)
            })?;
            FsviMapLock::Exclusive {
                file,
                path: path.to_path_buf(),
                acquired,
                creator_pid: std::process::id(),
            }
        } else {
            file.try_lock_shared().map_err(|error| {
                tracing::debug!(
                    target: "frankensearch_index::map_lock",
                    path = %path.display(),
                    mode = "shared",
                    thread = ?std::thread::current().id(),
                    "fsvi map lock refused: {error}"
                );
                FsviOpenError::map_lock(path, "shared reader", &error)
            })?;
            FsviMapLock::Shared {
                file,
                path: path.to_path_buf(),
                acquired,
                creator_pid: std::process::id(),
            }
        };
        tracing::debug!(
            target: "frankensearch_index::map_lock",
            path = %path.display(),
            mode = map_lock.mode(),
            thread = ?std::thread::current().id(),
            "fsvi map lock acquired"
        );
        Ok(map_lock)
    }

    fn open_locked(map_lock: FsviMapLock) -> SearchResult<Self> {
        let writer = map_lock.is_writer();
        let (index, recovery) = Self::prepare_locked(map_lock, writer)?;
        if writer {
            index.recover_wal_after_open(recovery)?;
        }
        Ok(index)
    }

    #[allow(unsafe_code)] // memmap constructors require unsafe for memory-mapped I/O.
    fn map_locked_main(map_lock: FsviMapLock) -> SearchResult<Self> {
        let path = map_lock.path();
        let data = match &map_lock {
            FsviMapLock::Exclusive { file, .. } => VectorIndexData::Mutable(unsafe {
                MmapMut::map_mut(file).map_err(SearchError::Io)?
            }),
            FsviMapLock::Shared { file, .. } => {
                VectorIndexData::ReadOnly(unsafe { Mmap::map(file).map_err(SearchError::Io)? })
            }
        };
        let (metadata, header_len) = parse_header(path, &data)?;
        let (records_offset, strings_offset, vectors_offset) =
            validate_v1_layout_len(path, &metadata, header_len, data.len())?;

        let warm_up_config = WarmUpConfig::from_env();
        if !matches!(warm_up_config.strategy, WarmUpStrategy::None) {
            let warm_up = warmup::warm_up_bytes(&data, header_len, &warm_up_config, None);
            debug!(
                target: "frankensearch.warmup",
                path = %path.display(),
                strategy = %warm_up.strategy_name,
                pages_touched = warm_up.pages_touched,
                bytes_touched = warm_up.bytes_touched,
                budget_exhausted = warm_up.budget_exhausted,
                "index warm-up complete"
            );
        }

        Ok(Self {
            path: path.to_path_buf(),
            data,
            map_lock: Some(map_lock),
            metadata,
            records_offset,
            strings_offset,
            vectors_offset,
            wal_entries: Vec::new(),
            wal_config: WalConfig::default(),
            mutation_recovery_field: None,
            vectors_i8: OnceLock::new(),
            vectors_i8_building: AtomicBool::new(false),
            vectors_nibbles: OnceLock::new(),
        })
    }

    fn prepare_locked(
        map_lock: FsviMapLock,
        recover_torn_header: bool,
    ) -> SearchResult<(Self, WalOpenRecovery)> {
        let mut index = Self::map_locked_main(map_lock)?;
        let path = &index.path;
        let metadata = &index.metadata;
        // Load WAL entries if a sidecar file exists.
        let wal_path = wal::wal_path_for(path);
        // Only a single writer open can recover a malformed header here.
        // Group admission and read-only opens leave the input intact.
        let (wal_entries_raw, wal_compaction_gen, valid_len) = wal::read_index_wal(
            &wal_path,
            metadata.dimension,
            metadata.quantization,
            metadata.compaction_gen,
            recover_torn_header,
        )?;

        let mut deduped_wal = Vec::with_capacity(wal_entries_raw.len());
        let mut seen_ids = std::collections::HashSet::new();
        for entry in wal_entries_raw.into_iter().rev() {
            if seen_ids.insert(entry.doc_id.clone()) {
                deduped_wal.push(entry);
            }
        }
        deduped_wal.reverse();
        let mut wal_entries = deduped_wal;

        let is_stale =
            valid_len != 0 && wal::generation_is_stale(metadata.compaction_gen, wal_compaction_gen);

        let recovery = if is_stale {
            tracing::warn!(
                path = %path.display(),
                main_gen = metadata.compaction_gen,
                wal_gen = wal_compaction_gen,
                "discarding stale/mismatched WAL entries"
            );
            wal_entries.clear();
            WalOpenRecovery::RemoveStale
        } else {
            WalOpenRecovery::KeepPrefix(valid_len)
        };

        index.wal_entries = wal_entries;
        Ok((index, recovery))
    }

    fn recover_wal_after_open(&self, recovery: WalOpenRecovery) -> SearchResult<()> {
        let wal_path = wal::wal_path_for(&self.path);
        match recovery {
            WalOpenRecovery::RemoveStale => {
                // Stabilize the observed main binding before retiring a WAL it
                // absorbed. Otherwise a crash could recover the predecessor
                // main after its only copy of recent rows was unlinked.
                #[cfg(unix)]
                sync_parent_directory(&self.path)?;
                wal::remove_wal(&wal_path)?;
            }
            WalOpenRecovery::KeepPrefix(valid_len) if wal_path.try_exists()? => {
                let actual_len = std::fs::metadata(&wal_path)?.len();
                if actual_len > valid_len {
                    tracing::warn!(
                        path = %wal_path.display(),
                        actual_len,
                        valid_len,
                        "truncating corrupted WAL trailer"
                    );
                    let file = open_fsvi_regular_file(&wal_path, File::options().write(true))?;
                    file.set_len(valid_len)?;
                    file.sync_all()?;
                }
            }
            WalOpenRecovery::KeepPrefix(_) => {}
        }
        // A previous writer may have installed (or removed) its WAL and lost
        // the final directory sync. Subsequent appends to an existing WAL only
        // sync the file. Stabilize the observed binding before admitting them.
        #[cfg(unix)]
        sync_parent_directory(&wal_path)?;
        Ok(())
    }

    /// Create a writer that stores vectors as f16 with an empty revision string.
    ///
    /// # Errors
    ///
    /// Returns `SearchError::InvalidConfig` when arguments are invalid
    /// (for example, zero dimension or oversized header fields).
    pub fn create(
        path: &Path,
        embedder_id: &str,
        dimension: usize,
    ) -> SearchResult<VectorIndexWriter> {
        Self::create_with_revision(path, embedder_id, "", dimension, Quantization::F16)
    }

    /// Create an immutable identity-complete FSVI v2 writer.
    ///
    /// Unlike the legacy v1 constructors, this API cannot be called with a
    /// display name, empty revision, or dimension-only compatibility claim.
    /// The exact validated identity and full-width generation are required
    /// before any writer is returned.
    ///
    /// The writer starts at publication nonce 0 (single-tier). Every tier of
    /// one multi-tier v2 publication must be stamped with the same non-zero
    /// nonce via [`VectorIndexWriter::with_publication_nonce`] (bd-miio8), or
    /// the pair reads 0 == 0 and is exempt from the mixed-generation check.
    ///
    /// # Errors
    ///
    /// Returns [`SearchError::InvalidConfig`] if the binding is invalid.
    pub fn create_v2(
        path: &Path,
        binding: FsviV2IdentityBinding,
    ) -> SearchResult<VectorIndexWriter> {
        let embedder_id = binding
            .frozen_identity
            .identity
            .space
            .logical_model_id
            .clone();
        let embedder_revision = binding
            .frozen_identity
            .identity
            .space
            .immutable_revision
            .clone();
        Ok(VectorIndexWriter {
            path: std::path::absolute(path)?,
            embedder_id,
            embedder_revision,
            dimension: binding.dimension,
            quantization: binding.quantization,
            compaction_gen: 0,
            publication_nonce: 0,
            records: Vec::new(),
            identity_v2: Some(binding),
        })
    }

    /// Replace any existing index generation with a durable empty F16 index.
    ///
    /// The empty generation supersedes the destination under the publication
    /// and map locks held by [`Self::install_replacement`]. The old WAL is
    /// retired after the new directory entry becomes durable.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if the stale WAL cannot be removed durably, or the
    /// same validation and corruption errors as [`Self::create`] and
    /// [`Self::open`].
    pub fn replace_with_empty(
        path: &Path,
        embedder_id: &str,
        embedder_revision: &str,
        dimension: usize,
    ) -> SearchResult<Self> {
        let path = std::path::absolute(path)?;
        let replacement_gen = if path.try_exists()? {
            next_generation(Self::peek_compaction_gen(&path)?)
        } else {
            1
        };
        // This helper owns its candidate. Clean it up if a concurrent writer
        // or a newer generation prevents installation after the build.
        let replacement_path =
            tempfile::NamedTempFile::new_in(snapshot_parent_or_current(&path))?.into_temp_path();
        let writer = Self::create_with_revision(
            &replacement_path,
            embedder_id,
            embedder_revision,
            dimension,
            Quantization::F16,
        )?
        .with_generation(replacement_gen);
        writer.finish()?;
        Self::install_replacement(&path, &replacement_path)
    }

    /// Durably install a fully written FSVI generation over `path`.
    ///
    /// Existing read-only mappings keep their previous generation. An active
    /// destination writer or competing publisher prevents replacement. The
    /// returned writer holds the replacement's exclusive lock continuously
    /// from validation through rename and retirement of the superseded WAL.
    ///
    /// # Errors
    ///
    /// Returns an error for an invalid replacement, a live replacement WAL,
    /// an orphan destination WAL, generation or lock conflicts, or I/O failure.
    /// An error syncing or cleaning up after publication can leave the new
    /// generation selected.
    pub fn install_replacement(path: &Path, replacement_path: &Path) -> SearchResult<Self> {
        let base = if path.is_relative() || replacement_path.is_relative() {
            std::env::current_dir()?
        } else {
            PathBuf::new()
        };
        let path = base.join(path);
        let replacement_path = base.join(replacement_path);
        let invalid_replacement = |reason: String| SearchError::InvalidConfig {
            field: "replacement_path".to_owned(),
            value: replacement_path.display().to_string(),
            reason,
        };
        if path == replacement_path {
            return Err(invalid_replacement(
                "replacement path must differ from destination".to_owned(),
            ));
        }
        // Rename moves the directory entry itself. A symlink moved across
        // directories can resolve to bytes other than the file we validated.
        if !fs::symlink_metadata(&replacement_path)?.is_file() {
            return Err(invalid_replacement(
                "replacement must be a regular file".to_owned(),
            ));
        }
        let lock = Self::acquire_map_lock(&replacement_path, true).map_err(|e| e.error)?;
        // Preflight must leave both inputs intact if admission is refused.
        let (mut replacement, _) = Self::prepare_locked(lock, false)?;
        if replacement.wal_record_count() != 0 {
            return Err(invalid_replacement(
                "replacement generation must not have a live WAL".to_owned(),
            ));
        }

        let incumbent = Self::publication_incumbent(&path)?;
        let wal_path = wal::wal_path_for(&path);
        if let Some(incumbent) = &incumbent {
            let mut file = incumbent.file();
            file.seek(SeekFrom::Start(0))?;
            let destination_gen = read_legacy_header(&path, file)?.0.compaction_gen;
            let required = next_generation(destination_gen);
            let replacement_gen = replacement.metadata.compaction_gen;
            if replacement_gen != required {
                return Err(invalid_replacement(format!(
                    "replacement compaction generation {replacement_gen} must be \
                     next_generation(destination {destination_gen}) = {required}; build \
                     the replacement with with_generation(next_generation(\
                     VectorIndex::peek_compaction_gen(destination)?)) so the rename \
                     atomically invalidates any surviving destination WAL"
                )));
            }
            wal::check_replacement_wal(&wal_path, &replacement.metadata)?;
        } else {
            // No predecessor binds this sidecar to a known generation. Never
            // publish a main that might adopt it, or discard someone else's WAL.
            match fs::symlink_metadata(&wal_path) {
                Ok(_) => {
                    return Err(invalid_replacement(format!(
                        "destination has an orphan WAL at {}",
                        wal_path.display()
                    )));
                }
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => return Err(error.into()),
            }
        }

        let Some(FsviMapLock::Exclusive {
            path: lock_path, ..
        }) = &mut replacement.map_lock
        else {
            return Err(index_corrupted(
                &replacement_path,
                "replacement writer lost its map lock",
            ));
        };
        lock_path.clone_from(&path);
        replacement.path.clone_from(&path);
        let staged = tempfile::TempPath::try_from_path(replacement_path)?;
        publish_staged_main(staged, &path, incumbent.as_ref(), false)?;
        #[cfg(test)]
        tests::probe_rewrite_publication(&path);
        sync_replaced_entry(&path)?;
        if incumbent.is_some() {
            // An acknowledged predecessor WAL stays available until the new
            // directory entry is durable. The locked successor cannot acquire
            // additional WAL records from competing writers during cleanup.
            wal::remove_wal(&wal_path)?;
            #[cfg(unix)]
            sync_parent_directory(&wal_path)?;
        }
        Ok(replacement)
    }

    /// Read the on-disk compaction generation of a published FSVI without
    /// opening it — no WAL adoption, trailer truncation, or sidecar cleanup
    /// side effects. Shares [`Self::open`]'s v1 header domain (the mutable
    /// generation surface [`Self::install_replacement`] operates on).
    ///
    /// # Errors
    ///
    /// Returns the same header corruption/version errors as [`Self::open`].
    pub fn peek_compaction_gen(path: &Path) -> SearchResult<u8> {
        Ok(Self::peek_header_metadata(path)?.compaction_gen)
    }

    /// Read the on-disk publication nonce of a published FSVI without opening
    /// it, with the same side-effect-free contract as
    /// [`Self::peek_compaction_gen`].
    ///
    /// # Errors
    ///
    /// Returns the same header corruption/version errors as [`Self::open`].
    pub fn peek_publication_nonce(path: &Path) -> SearchResult<u16> {
        Ok(Self::peek_header_metadata(path)?.publication_nonce)
    }

    /// Read a legacy FSVI header and verify its main-file layout under a
    /// shared lock. Useful for reporting publication metadata before search
    /// admission. The read is bounded to the header prefix and skips the WAL.
    ///
    /// # Errors
    ///
    /// Returns a typed error for a missing, locked, truncated, or malformed
    /// main file, an incompatible version, or an I/O failure.
    pub fn read_legacy_publication_metadata(path: &Path) -> SearchResult<VectorMetadata> {
        let file = open_fsvi_main_file(path, false).map_err(|e| fsvi_open_error(path, e))?;
        file.try_lock_shared()
            .map_err(|error| map_lock_error(path, "shared reader", &error))?;
        let actual_len = usize::try_from(file.metadata().map_err(SearchError::Io)?.len())
            .map_err(|_| index_corrupted(path, "file length does not fit in usize"))?;
        let (metadata, header_len) = read_legacy_header(path, &file)?;
        validate_v1_layout_len(path, &metadata, header_len, actual_len)?;
        Ok(metadata)
    }

    fn peek_header_metadata(path: &Path) -> SearchResult<VectorMetadata> {
        let file = open_fsvi_main_file(path, false)?;
        let (metadata, _) = read_legacy_header(path, &file)?;
        Ok(metadata)
    }

    /// Create a writer with explicit embedder revision and quantization.
    /// Relative output paths are resolved here, before records are buffered.
    ///
    /// # Errors
    ///
    /// Returns `SearchError::InvalidConfig` when arguments are invalid
    /// (for example, zero dimension or oversized header fields).
    pub fn create_with_revision(
        path: &Path,
        embedder_id: &str,
        embedder_revision: &str,
        dimension: usize,
        quantization: Quantization,
    ) -> SearchResult<VectorIndexWriter> {
        if dimension == 0 {
            return Err(SearchError::InvalidConfig {
                field: "dimension".to_owned(),
                value: "0".to_owned(),
                reason: "dimension must be greater than zero".to_owned(),
            });
        }
        validate_header_string(embedder_id, "embedder_id")?;
        validate_header_string(embedder_revision, "embedder_revision")?;
        let _ = u32::try_from(dimension).map_err(|_| SearchError::InvalidConfig {
            field: "dimension".to_owned(),
            value: dimension.to_string(),
            reason: "dimension must fit in u32 for FSVI header encoding".to_owned(),
        })?;

        Ok(VectorIndexWriter {
            path: std::path::absolute(path)?,
            embedder_id: embedder_id.to_owned(),
            embedder_revision: embedder_revision.to_owned(),
            dimension,
            quantization,
            compaction_gen: 1,
            publication_nonce: 0,
            records: Vec::new(),
            identity_v2: None,
        })
    }

    /// Number of vectors in this index.
    #[must_use]
    pub const fn record_count(&self) -> usize {
        self.metadata.record_count
    }

    /// Embedding dimensionality.
    #[must_use]
    pub const fn dimension(&self) -> usize {
        self.metadata.dimension
    }

    /// Path of the main FSVI file this handle is mapped from.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Embedder id stored in the index header.
    #[must_use]
    pub fn embedder_id(&self) -> &str {
        &self.metadata.embedder_id
    }

    /// Embedder revision stored in the index header.
    #[must_use]
    pub fn embedder_revision(&self) -> &str {
        &self.metadata.embedder_revision
    }

    /// Stored quantization.
    #[must_use]
    pub const fn quantization(&self) -> Quantization {
        self.metadata.quantization
    }

    /// Shared publication identity of a multi-tier install; zero on legacy
    /// and single-tier files (bd-miio8).
    #[must_use]
    pub const fn publication_nonce(&self) -> u16 {
        self.metadata.publication_nonce
    }

    /// Full parsed metadata.
    #[must_use]
    pub const fn metadata(&self) -> &VectorMetadata {
        &self.metadata
    }

    /// Complete v2 identity/content metadata, absent for legacy v1 bytes.
    #[must_use]
    pub const fn identity_v2(&self) -> Option<&FsviV2IdentityMetadata> {
        self.metadata.identity_v2.as_ref()
    }

    /// Whether this index was opened through exact FSVI v2 admission.
    #[must_use]
    pub const fn is_identity_admitted_v2(&self) -> bool {
        self.metadata.fsvi_version == FSVI_V2_VERSION && self.metadata.identity_v2.is_some()
    }

    // ─── WAL / Incremental Update API ───────────────────────────────────

    /// Set the WAL configuration for incremental updates.
    pub const fn set_wal_config(&mut self, config: WalConfig) {
        self.wal_config = config;
    }

    /// Number of entries in the write-ahead log (pending compaction).
    #[must_use]
    pub const fn wal_record_count(&self) -> usize {
        self.wal_entries.len()
    }

    /// Return the document ids with live membership in either the compacted
    /// main index or the resident write-ahead log.
    ///
    /// # Errors
    ///
    /// Returns [`SearchError::IndexCorrupted`] if a live main-index document
    /// id cannot be decoded.
    pub fn live_doc_ids(&self) -> SearchResult<std::collections::HashSet<String>> {
        let mut ids = std::collections::HashSet::with_capacity(
            self.record_count().saturating_add(self.wal_record_count()),
        );
        for record_index in 0..self.record_count() {
            if !self.is_deleted(record_index) {
                ids.insert(self.doc_id_at(record_index)?.to_owned());
            }
        }
        ids.extend(self.wal_entries.iter().map(|entry| entry.doc_id.clone()));
        Ok(ids)
    }

    /// Iterate the WAL-resident rows as `(doc_id, embedding)` pairs.
    ///
    /// These are acknowledged appends that have not been compacted into the
    /// main slab yet; any full rebuild that merges "the previous index"
    /// must include them or it silently drops durable writes. The resident
    /// set is already deduplicated (last write wins per doc ID).
    pub fn wal_records(&self) -> impl Iterator<Item = (&str, &[f32])> {
        self.wal_entries
            .iter()
            .map(|entry| (entry.doc_id.as_str(), entry.embedding.as_slice()))
    }

    /// Whether the WAL is large enough that compaction is recommended.
    ///
    /// Returns `true` when the WAL exceeds either the absolute threshold
    /// or the ratio threshold relative to the main index size.
    #[must_use]
    pub fn needs_compaction(&self) -> bool {
        if self.wal_entries.is_empty() {
            return false;
        }
        if self.wal_entries.len() >= self.wal_config.compaction_threshold {
            return true;
        }
        if self.record_count() > 0 {
            #[allow(clippy::cast_precision_loss)]
            let ratio = self.wal_entries.len() as f64 / self.record_count() as f64;
            // NaN compaction_ratio makes >= always false, silently disabling
            // ratio-based compaction. Fall back to the default.
            let threshold = if self.wal_config.compaction_ratio.is_finite() {
                self.wal_config.compaction_ratio
            } else {
                0.10
            };
            if ratio >= threshold {
                return true;
            }
        }
        false
    }

    /// Tombstone (soft-delete) a document by `doc_id`.
    ///
    /// Returns `Ok(true)` when a live record was marked deleted, and `Ok(false)`
    /// when the document does not exist or is already tombstoned.
    ///
    /// # Errors
    ///
    /// Returns `SearchError::Io` for filesystem write/sync failures and
    /// `SearchError::IndexCorrupted` if the on-disk record table is malformed.
    pub fn soft_delete(&mut self, doc_id: &str) -> SearchResult<bool> {
        self.soft_delete_batch(&[doc_id]).map(|count| count > 0)
    }

    /// Tombstone a batch of document ids.
    ///
    /// Returns the number of records that transitioned from live -> deleted.
    ///
    /// # Errors
    ///
    /// Failures before WAL replacement roll back the attempted flag writes.
    /// Failed rollback or a directory-sync failure after replacement requires a
    /// fresh writer before further mutation. The latter leaves the visible
    /// deletion installed, with its durability across power loss unknown.
    pub fn soft_delete_batch(&mut self, doc_ids: &[&str]) -> SearchResult<usize> {
        self.legacy_writer_file("soft_delete_batch")?;
        let to_delete: std::collections::HashSet<&str> = doc_ids.iter().copied().collect();
        let mut main_rows = Vec::new();

        // Resolve every target before issuing the first write.
        for &doc_id in &to_delete {
            let doc_id_hash = fnv1a_hash(doc_id.as_bytes());
            if let Some(mut index) = self.find_first_hash_match(doc_id_hash)? {
                while index > 0 {
                    let prev = self.record_at(index - 1)?;
                    if prev.doc_id_hash != doc_id_hash {
                        break;
                    }
                    index -= 1;
                }

                for candidate in index..self.record_count() {
                    let entry = self.record_at(candidate)?;
                    if entry.doc_id_hash != doc_id_hash {
                        break;
                    }
                    if !is_tombstoned_flags(entry.flags) {
                        let candidate_doc_id = self.doc_id_at(candidate)?;
                        if candidate_doc_id == doc_id {
                            main_rows.push((candidate, entry.flags));
                        }
                    }
                }
            }
        }

        let wal_removed = self
            .wal_entries
            .iter()
            .filter(|entry| to_delete.contains(entry.doc_id.as_str()))
            .count();
        if !main_rows.is_empty() {
            invalidate_durability_sidecar(&self.path)?;
        }
        for (index, &(row, flags)) in main_rows.iter().enumerate() {
            if let Err(error) = self.set_record_flags(row, flags | RECORD_FLAG_TOMBSTONE) {
                // flush_range can fail after the mmap bytes were changed.
                return Err(self.rollback_delete_flags(&main_rows[..=index], error));
            }
        }
        if !main_rows.is_empty()
            && let Err(error) = self.touch_main_file()
        {
            return Err(self.rollback_delete_flags(&main_rows, error));
        }

        if wal_removed > 0 {
            let survivors = self
                .wal_entries
                .iter()
                .filter(|entry| !to_delete.contains(entry.doc_id.as_str()))
                .cloned()
                .collect::<Vec<_>>();
            let wal_path = wal::wal_path_for(&self.path);
            if let Err(error) = self.replace_wal_sidecar(&wal_path, &survivors) {
                return Err(self.rollback_delete_flags(&main_rows, error));
            }
            // The rename/unlink is already visible to the next opener. From
            // this point restoring the old rows would resurrect them in memory.
            self.wal_entries = survivors;
            if let Err(error) = sync_replaced_entry(&wal_path) {
                self.mutation_recovery_field = Some("fsvi.delete_recovery");
                return Err(error);
            }
        }
        Ok(main_rows.len() + wal_removed)
    }

    fn rollback_delete_flags(
        &mut self,
        attempted: &[(usize, u16)],
        cause: SearchError,
    ) -> SearchError {
        let mut failure = None;
        for &(row, flags) in attempted.iter().rev() {
            if let Err(error) = self.set_record_flags(row, flags) {
                failure = Some(error);
            }
        }
        if let Some(error) = failure {
            self.mutation_recovery_field = Some("fsvi.delete_recovery");
            return SearchError::SubsystemError {
                subsystem: "fsvi-delete",
                source: format!(
                    "delete failed ({cause}); flag rollback failed ({error}); reopen the writer"
                )
                .into(),
            };
        }
        cause
    }

    /// Whether the record at `record_index` is tombstoned.
    #[must_use]
    pub fn is_deleted(&self, record_index: usize) -> bool {
        matches!(
            self.record_at(record_index),
            Ok(entry) if is_tombstoned_flags(entry.flags)
        )
    }

    /// Number of tombstoned records in the main index.
    #[must_use]
    pub fn tombstone_count(&self) -> usize {
        (0..self.record_count())
            .filter(|&index| self.is_deleted(index))
            .count()
    }

    /// Number of live (non-tombstoned) records in the main index.
    #[must_use]
    pub fn live_count(&self) -> usize {
        self.record_count().saturating_sub(self.tombstone_count())
    }

    /// Whether the stored vector at `record_index` is usable for similarity
    /// ranking: every component finite and the norm non-zero.
    ///
    /// Undecodable records are reported as unusable rather than erroring —
    /// a vector that cannot be read cannot contribute signal.
    #[must_use]
    pub fn is_vector_usable(&self, record_index: usize) -> bool {
        self.vector_has_signal(record_index).unwrap_or(false)
    }

    fn vector_has_signal(&self, record_index: usize) -> SearchResult<bool> {
        let bytes = self.vector_bytes(record_index)?;
        Ok(match self.quantization() {
            Quantization::F32 => vector_components_usable(
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .copied()
                    .map(f32::from_le_bytes),
            ),
            Quantization::F16 => vector_components_usable(
                bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|chunk| f16::from_le_bytes(*chunk).to_f32()),
            ),
        })
    }

    /// Compute the zero-signal census for this index generation.
    ///
    /// Counts resident WAL rows and excludes the main rows they supersede.
    /// Physical record and tombstone counts describe the main slab.
    ///
    /// O(n·dim): decodes each visible vector once. Search computes the census
    /// lazily for empty results.
    #[must_use]
    pub fn zero_signal_state(&self) -> ZeroSignalState {
        let shadowed: std::collections::HashSet<_> =
            self.wal_records().map(|(doc_id, _)| doc_id).collect();
        let mut state = ZeroSignalState {
            record_count: self.record_count(),
            live_count: self.wal_record_count(),
            tombstone_count: 0,
            wal_count: self.wal_record_count(),
            usable_vector_count: self
                .wal_records()
                .filter(|(_, embedding)| vector_signal_usable(embedding))
                .count(),
        };
        for index in 0..state.record_count {
            if self.is_deleted(index) {
                state.tombstone_count += 1;
                continue;
            }
            let usable = match self.doc_id_at(index) {
                Ok(doc_id) if shadowed.contains(doc_id) => continue,
                Ok(_) => self.is_vector_usable(index),
                Err(_) => false,
            };
            state.live_count += 1;
            state.usable_vector_count += usize::from(usable);
        }
        state
    }

    /// Fraction of records that are tombstoned (`tombstones / record_count`).
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn tombstone_ratio(&self) -> f64 {
        if self.record_count() == 0 {
            return 0.0;
        }
        self.tombstone_count() as f64 / self.record_count() as f64
    }

    /// Whether the tombstone ratio exceeds the default vacuum threshold.
    #[must_use]
    pub fn needs_vacuum(&self) -> bool {
        self.tombstone_ratio() > TOMBSTONE_VACUUM_THRESHOLD
    }

    /// Rewrite the main index file without tombstoned records.
    ///
    /// WAL entries are preserved and reloaded after the rewrite.
    ///
    /// # Errors
    ///
    /// Returns `SearchError::Io` for filesystem failures and
    /// `SearchError::IndexCorrupted` for malformed data.
    pub fn vacuum(&mut self) -> SearchResult<VacuumStats> {
        self.legacy_writer_file("vacuum")?;
        let start = Instant::now();
        let records_before = self.record_count();
        let bytes_before = self.data.len();
        let tombstones_before = self.tombstone_count();

        if records_before == 0 || tombstones_before == 0 {
            return Ok(VacuumStats {
                records_before,
                records_after: records_before,
                tombstones_removed: 0,
                bytes_reclaimed: 0,
                duration: start.elapsed(),
            });
        }

        // Collect live entries from main index.
        let mut sources = Vec::with_capacity(records_before - tombstones_before);
        for index in 0..records_before {
            if !self.is_deleted(index) {
                sources.push(MergeSource::Main(index));
            }
        }

        self.rewrite_index(&sources, self.metadata.compaction_gen)?;

        let records_after = self.record_count();
        let bytes_reclaimed = bytes_before.saturating_sub(self.data.len());
        Ok(VacuumStats {
            records_before,
            records_after,
            tombstones_removed: records_before.saturating_sub(records_after),
            bytes_reclaimed,
            duration: start.elapsed(),
        })
    }

    /// Append a single vector to the index via the WAL.
    ///
    /// The vector is immediately searchable in the WAL's stored precision.
    ///
    /// # Errors
    ///
    /// Returns the same validation and I/O errors as [`Self::append_batch`].
    pub fn append(&mut self, doc_id: &str, vector: &[f32]) -> SearchResult<()> {
        self.append_batch(&[(doc_id.to_owned(), vector.to_vec())])
    }

    /// Append a batch of vectors to the index via the WAL.
    ///
    /// All vectors in the batch are written atomically to a single WAL
    /// batch (one CRC covers the whole batch).
    ///
    /// # Errors
    ///
    /// Returns `SearchError::DimensionMismatch` for wrong embedding lengths,
    /// `SearchError::InvalidConfig` for invalid values or vectors that become
    /// unusable in the index's stored precision, and
    /// `SearchError::Io` for filesystem failures. If a failed append cannot be
    /// rolled back durably, returns `SearchError::SubsystemError` and refuses
    /// further mutations on this handle. Reads remain available; close and
    /// reopen the writer to recover the last complete WAL batches before
    /// retrying. A complete but unacknowledged batch may replay after such an
    /// uncertain failure.
    pub fn append_batch(&mut self, entries: &[(String, Vec<f32>)]) -> SearchResult<()> {
        self.append_batch_impl(entries)
    }

    /// Bench-only alias retained for the wal_append_dedup_ab harness.
    ///
    /// The "skip redundant dedup" candidate arm no longer exists: since the
    /// log-then-supersede reordering, the resident-WAL dedup is load-bearing
    /// (it feeds the sidecar compaction) and can never be skipped, so both
    /// arms measure the same code path.
    ///
    /// # Errors
    ///
    /// Returns the same validation and I/O errors as [`Self::append_batch`].
    #[cfg(feature = "bench-internals")]
    #[doc(hidden)]
    pub fn bench_append_batch_skip_redundant_dedup(
        &mut self,
        entries: &[(String, Vec<f32>)],
    ) -> SearchResult<()> {
        self.append_batch_impl(entries)
    }

    /// Check the shape, stored precision, and identifiers of a proposed append batch.
    ///
    /// This is available on read-only handles so callers can validate multiple
    /// tiers before publishing any of them. Use [`Self::append_batch`] to write.
    ///
    /// # Errors
    ///
    /// Returns `SearchError::DimensionMismatch` for wrong embedding lengths
    /// and `SearchError::InvalidConfig` for an immutable index, invalid
    /// embeddings, or invalid identifiers.
    pub fn validate_append_entries(&self, entries: &[(String, Vec<f32>)]) -> SearchResult<()> {
        self.ensure_mutable_format("append_batch")?;
        let dimension = self.dimension();
        let quantization = self.quantization();
        for (doc_id, vector) in entries {
            if vector.len() != dimension {
                return Err(SearchError::DimensionMismatch {
                    expected: dimension,
                    found: vector.len(),
                });
            }
            validate_stored_embedding(vector, quantization)?;
            validate_record_id(doc_id)?;
        }
        Ok(())
    }

    fn append_batch_impl(&mut self, entries: &[(String, Vec<f32>)]) -> SearchResult<()> {
        self.legacy_writer_file("append_batch")?;
        self.validate_append_entries(entries)?;
        if entries.is_empty() {
            return Ok(());
        }

        let mut wal_entries: Vec<wal::WalEntry> = Vec::with_capacity(entries.len());
        let mut seen = std::collections::HashSet::new();
        for (doc_id, embedding) in entries.iter().rev() {
            if seen.insert(doc_id.as_str()) {
                wal_entries.push(wal::WalEntry {
                    doc_id: doc_id.clone(),
                    doc_id_hash: fnv1a_hash(doc_id.as_bytes()),
                    embedding: embedding.clone(),
                });
            }
        }
        wal_entries.reverse();

        // DURABILITY ORDER IS LOAD-BEARING (fleet-review critical): the
        // replacement entries must be durably logged BEFORE anything
        // destroys the old copies. The previous ordering ran
        // `soft_delete_batch` first, which durably tombstoned the main-index
        // rows and durably rewrote the WAL sidecar without the doc — so an
        // append_wal_batch failure (ENOSPC is the canonical one) or a crash
        // in between destroyed the old vector with the new one never
        // written: an update executed as delete-then-log. Log-then-supersede
        // is safe at every cut point because `open` deduplicates duplicate
        // WAL doc IDs with last-wins semantics.
        let wal_path = wal::wal_path_for(&self.path);
        if let Err(error) = wal::append_index_wal_batch(
            &wal_path,
            &wal_entries,
            self.dimension(),
            self.quantization(),
            self.metadata.compaction_gen,
            self.wal_config.fsync_on_write,
        ) {
            if wal::append_requires_reopen(&error) {
                self.mutation_recovery_field = Some("wal.append_recovery");
            }
            return Err(error);
        }

        // Score newly appended rows at the precision replay will recover.
        if self.quantization() == Quantization::F16 {
            for entry in &mut wal_entries {
                for value in &mut entry.embedding {
                    *value = f16::from_f32(*value).to_f32();
                }
            }
        }

        // Supersede older resident copies in memory, then admit the new
        // entries (immediately searchable). This dedup is load-bearing: it
        // produces the exact resident set the sidecar compaction below
        // persists.
        let resident_before = self.wal_entries.len();
        // One stable pass preserves survivor order even for a batch with many
        // replacements. Reuse the exact IDs already gathered for last-wins dedup.
        self.wal_entries
            .retain(|existing| !seen.contains(existing.doc_id.as_str()));
        let incoming_start = self.wal_entries.len();
        let superseded_resident = incoming_start < resident_before;
        self.wal_entries.extend(wal_entries);

        // BEST-EFFORT: compact superseded duplicates out of the durable
        // sidecar (keeps repeated updates from growing it — the goal the
        // old delete-first ordering pursued unsafely). The atomic
        // tmp+rename rewrite includes the entries appended above, and a
        // failure or crash here merely leaves old+new pairs on disk for
        // `open`'s last-wins dedup — so it must never fail the append.
        if superseded_resident {
            match self.replace_wal_sidecar(&wal_path, &self.wal_entries) {
                Ok(()) => {
                    if let Err(error) = sync_replaced_entry(&wal_path) {
                        // Both the original and rewritten WAL contain the
                        // acknowledged update. A later append to just one
                        // inode is unsafe until the binding becomes durable.
                        self.mutation_recovery_field = Some("wal.rewrite_recovery");
                        tracing::warn!(
                            target: "frankensearch.index",
                            path = %self.path.display(),
                            %error,
                            "WAL replacement is visible but not confirmed durable; reopen before further writes"
                        );
                        return Ok(());
                    }
                }
                Err(error) => {
                    tracing::warn!(
                        target: "frankensearch.index",
                        path = %self.path.display(),
                        %error,
                        "WAL compaction failed before publication; durable duplicates remain"
                    );
                }
            }
        }

        // The durable WAL shadows every older main row with this exact ID.
        // Retire every copy best-effort, so a main-only lookup cannot keep
        // selecting a duplicate. Readers handle the pre-tombstone crash window.
        let mut invalidated_fec = false;
        for slot in incoming_start..self.wal_entries.len() {
            let hash = self.wal_entries[slot].doc_id_hash;
            let Ok(Some((start, end))) = self.hash_range(hash) else {
                continue;
            };
            for candidate in start..end {
                let Ok(record) = self.record_at(candidate) else {
                    break;
                };
                if is_tombstoned_flags(record.flags)
                    || self.doc_id_at(candidate).ok()
                        != Some(self.wal_entries[slot].doc_id.as_str())
                {
                    continue;
                }
                if !invalidated_fec {
                    if let Err(error) = invalidate_durability_sidecar(&self.path) {
                        tracing::warn!(path = %self.path.display(), %error,
                            "keeping the protected main unchanged; the acknowledged WAL shadows it");
                        return Ok(());
                    }
                    invalidated_fec = true;
                }
                if let Err(error) =
                    self.set_record_flags(candidate, record.flags | RECORD_FLAG_TOMBSTONE)
                {
                    tracing::warn!(
                        target: "frankensearch.index",
                        path = %self.path.display(),
                        candidate_index = candidate,
                        doc_id = %self.wal_entries[slot].doc_id,
                        %error,
                        "failed to tombstone superseded main record; resident WAL takes precedence"
                    );
                }
            }
        }

        debug!(
            target: "frankensearch.index",
            path = %self.path.display(),
            batch_size = entries.len(),
            wal_total = self.wal_entries.len(),
            "appended to WAL"
        );
        Ok(())
    }

    /// Compact the WAL into the main index.
    ///
    /// Rewrites the main index file with all main + WAL records merged,
    /// then removes the WAL sidecar. The index is atomically swapped
    /// (write to tmp, rename over original).
    /// Duplicate main records retain the latest usable vector when one is
    /// available. A WAL replacement always supersedes main records, even if
    /// its vector is unusable, so stale content cannot be resurrected.
    ///
    /// # Errors
    ///
    /// Returns `SearchError::Io` for filesystem failures and
    /// `SearchError::InvalidConfig` for encoding issues.
    #[allow(clippy::cast_precision_loss)]
    pub fn compact(&mut self) -> SearchResult<CompactionStats> {
        self.legacy_writer_file("compact")?;
        let start = Instant::now();
        let main_before = self.record_count();
        let wal_count = self.wal_entries.len();

        if wal_count == 0 {
            return Ok(CompactionStats {
                main_records_before: main_before,
                wal_records: 0,
                total_records_after: main_before,
                elapsed_ms: 0.0,
            });
        }

        let deduped_sources = self.compaction_sources()?;

        // Perform the rewrite.
        self.rewrite_index(
            &deduped_sources,
            next_generation(self.metadata.compaction_gen),
        )?;

        // Retire the absorbed WAL only after the replacement main is durable.
        // A failed unlink is recognized as stale on the next writer open.
        let wal_path = wal::wal_path_for(&self.path);
        if let Err(e) = wal::remove_wal(&wal_path) {
            self.mutation_recovery_field = Some("fsvi.rewrite_recovery");
            tracing::warn!("compact committed but WAL cleanup failed; reopen before writing: {e}");
        }

        let elapsed = start.elapsed();
        let stats = CompactionStats {
            main_records_before: main_before,
            wal_records: wal_count,
            total_records_after: self.record_count(),
            elapsed_ms: elapsed.as_secs_f64() * 1000.0,
        };

        debug!(
            target: "frankensearch.index",
            path = %self.path.display(),
            main_before,
            wal_count,
            total_after = stats.total_records_after,
            elapsed_ms = format_args!("{:.1}", stats.elapsed_ms),
            "compaction complete"
        );
        Ok(stats)
    }

    fn resolve_sort_key<'a>(&'a self, source: &MergeSource) -> SearchResult<(u64, &'a str)> {
        match source {
            MergeSource::Main(idx) => {
                let entry = self.record_at(*idx)?;
                let id = self.doc_id_at(*idx)?;
                Ok((entry.doc_id_hash, id))
            }
            MergeSource::Wal(idx) => {
                let entry = &self.wal_entries[*idx];
                Ok((entry.doc_id_hash, &entry.doc_id))
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    fn rewrite_index(&mut self, sources: &[MergeSource], new_gen: u8) -> SearchResult<()> {
        let incumbent = self.legacy_writer_file("rewrite_index")?;
        let record_count = sources.len();
        let records_bytes = record_count.checked_mul(RECORD_SIZE_BYTES).ok_or_else(|| {
            SearchError::InvalidConfig {
                field: "record_count".to_owned(),
                value: record_count.to_string(),
                reason: "record table size overflow".to_owned(),
            }
        })?;
        let records_bytes_u64 =
            u64::try_from(records_bytes).map_err(|_| SearchError::InvalidConfig {
                field: "record_count".to_owned(),
                value: record_count.to_string(),
                reason: "record table size does not fit in u64".to_owned(),
            })?;

        let header = |vectors_offset| {
            build_header_prefix(
                &self.metadata.embedder_id,
                &self.metadata.embedder_revision,
                self.dimension(),
                self.quantization(),
                new_gen,
                self.metadata.publication_nonce,
                record_count,
                vectors_offset,
            )
        };
        let (mut file, staged) =
            tempfile::NamedTempFile::new_in(snapshot_parent_or_current(&self.path))?.into_parts();
        {
            let mut writer = BufWriter::with_capacity(256 * 1024, &mut file);
            // The vector offset is known after the last directory entry. Reserve
            // its fixed-size header, then stream the entries straight to disk.
            let provisional_header = header(0)?;
            writer.write_all(&provisional_header)?;
            writer.write_all(&[0; 4])?; // Header CRC, filled in before publication.
            let mut string_table_len = 0_u64;
            for source in sources {
                let (hash, id) = self.resolve_sort_key(source)?;
                let entry = RecordEntry::for_id(hash, id, string_table_len, 0)?;
                entry.write_to(&mut writer)?;
                string_table_len += u64::from(entry.doc_id_len);
            }
            let header_len = u64::try_from(provisional_header.len() + 4).map_err(|_| {
                SearchError::InvalidConfig {
                    field: "header".to_owned(),
                    value: provisional_header.len().to_string(),
                    reason: "header length does not fit in u64".to_owned(),
                }
            })?;
            let pre_vector = header_len
                .checked_add(records_bytes_u64)
                .and_then(|v| v.checked_add(string_table_len))
                .ok_or_else(|| SearchError::InvalidConfig {
                    field: "layout".to_owned(),
                    value: "overflow".to_owned(),
                    reason: "layout offset overflow".to_owned(),
                })?;
            let vectors_offset = align_up(pre_vector, VECTOR_ALIGN_BYTES)?;
            let padding_len = usize::try_from(vectors_offset - pre_vector).map_err(|_| {
                SearchError::InvalidConfig {
                    field: "padding_len".to_owned(),
                    value: (vectors_offset - pre_vector).to_string(),
                    reason: "padding length exceeds usize".to_owned(),
                }
            })?;

            // Pass 3: Write String Table
            for source in sources {
                let (_, doc_id) = self.resolve_sort_key(source)?;
                writer.write_all(doc_id.as_bytes())?;
            }

            // Padding
            if padding_len > 0 {
                writer.write_all(&vec![0u8; padding_len])?;
            }

            // Pass 4: Write Vectors
            match self.quantization() {
                Quantization::F16 => {
                    for source in sources {
                        match source {
                            MergeSource::Main(idx) => {
                                // Fast path: copy raw bytes
                                let start = self.vector_start(*idx)?;
                                let len = self.dimension() * 2;
                                let bytes = &self.data[start..start + len];
                                writer.write_all(bytes)?;
                            }
                            MergeSource::Wal(idx) => {
                                // Slow path: encode
                                let entry = &self.wal_entries[*idx];
                                for &val in &entry.embedding {
                                    writer.write_all(&f16::from_f32(val).to_le_bytes())?;
                                }
                            }
                        }
                    }
                }
                Quantization::F32 => {
                    for source in sources {
                        match source {
                            MergeSource::Main(idx) => {
                                // Fast path: copy raw bytes
                                let start = self.vector_start(*idx)?;
                                let len = self.dimension() * 4;
                                let bytes = &self.data[start..start + len];
                                writer.write_all(bytes)?;
                            }
                            MergeSource::Wal(idx) => {
                                // Slow path: encode
                                let entry = &self.wal_entries[*idx];
                                for &val in &entry.embedding {
                                    writer.write_all(&val.to_le_bytes())?;
                                }
                            }
                        }
                    }
                }
            }
            writer.rewind()?;
            let final_header = header(vectors_offset)?;
            writer.write_all(&final_header)?;
            writer.write_all(&crc32(&final_header).to_le_bytes())?;
            writer.flush()?;
        }

        file.set_permissions(incumbent.metadata()?.permissions())?;
        file.sync_all()?;
        // Map and validate the exact staged descriptor, with its exclusive
        // lock already held before rename. A contender can observe only a
        // locked predecessor or a locked successor at the published path.
        let lock = Self::lock_file(&self.path, file, true).map_err(|error| error.error)?;
        let mut replacement = Self::map_locked_main(lock)?;
        invalidate_durability_sidecar(&self.path)?;
        replace_with_staged(staged, &self.path, true)?;
        #[cfg(test)]
        tests::probe_rewrite_publication(&self.path);

        if new_gen == self.metadata.compaction_gen {
            // Vacuum dropped tombstones but did not absorb the WAL.
            replacement.wal_entries = std::mem::take(&mut self.wal_entries);
        }
        replacement.wal_config = self.wal_config.clone();
        *self = replacement;
        if let Err(error) = sync_replaced_entry(&self.path) {
            // The new inode is already visible. Keep its lock and mapping,
            // and leave the WAL in place until a fresh writer reconciles the
            // observed generation and stabilizes the directory.
            self.mutation_recovery_field = Some("fsvi.rewrite_recovery");
            return Err(error);
        }
        Ok(())
    }

    /// Resolve the document id at `index`.
    ///
    /// # Errors
    ///
    /// Returns `SearchError::InvalidConfig` for out-of-range indices and
    /// `SearchError::IndexCorrupted` for malformed record/string tables.
    pub fn doc_id_at(&self, index: usize) -> SearchResult<&str> {
        self.ensure_index(index)?;
        let entry = self.record_at(index)?;
        let doc_id_offset = usize::try_from(entry.doc_id_offset).map_err(|_| {
            index_corrupted(
                &self.path,
                format!("doc_id_offset overflow for record at index {index}"),
            )
        })?;
        let doc_id_len = usize::from(entry.doc_id_len);
        let start = self
            .strings_offset
            .checked_add(doc_id_offset)
            .ok_or_else(|| index_corrupted(&self.path, "doc_id start offset overflow"))?;
        let end = start
            .checked_add(doc_id_len)
            .ok_or_else(|| index_corrupted(&self.path, "doc_id end offset overflow"))?;
        if end > self.vectors_offset {
            return Err(index_corrupted(
                &self.path,
                format!(
                    "doc_id range [{start}, {end}) exceeds string table end {}",
                    self.vectors_offset
                ),
            ));
        }
        std::str::from_utf8(&self.data[start..end]).map_err(|error| {
            index_corrupted(
                &self.path,
                format!("invalid UTF-8 in doc_id at index {index}: {error}"),
            )
        })
    }

    /// Decode a vector as f32 values.
    ///
    /// # Errors
    ///
    /// Returns `SearchError::InvalidConfig` for out-of-range indices and
    /// `SearchError::IndexCorrupted` for malformed vector slab data.
    pub fn vector_at_f32(&self, index: usize) -> SearchResult<Vec<f32>> {
        self.ensure_index(index)?;
        let start = self.vector_start(index)?;
        let dim = self.dimension();
        match self.quantization() {
            Quantization::F32 => {
                let byte_len = dim.checked_mul(4).ok_or_else(|| {
                    index_corrupted(&self.path, "f32 vector byte length overflow")
                })?;
                let end = start
                    .checked_add(byte_len)
                    .ok_or_else(|| index_corrupted(&self.path, "f32 vector end overflow"))?;
                if end > self.data.len() {
                    return Err(index_corrupted(
                        &self.path,
                        "f32 vector extends past file end",
                    ));
                }
                let mut out = Vec::with_capacity(dim);
                for chunk in self.data[start..end].as_chunks::<4>().0 {
                    out.push(f32::from_le_bytes(*chunk));
                }
                Ok(out)
            }
            Quantization::F16 => {
                let byte_len = dim.checked_mul(2).ok_or_else(|| {
                    index_corrupted(&self.path, "f16 vector byte length overflow")
                })?;
                let end = start
                    .checked_add(byte_len)
                    .ok_or_else(|| index_corrupted(&self.path, "f16 vector end overflow"))?;
                if end > self.data.len() {
                    return Err(index_corrupted(
                        &self.path,
                        "f16 vector extends past file end",
                    ));
                }
                let mut out = Vec::with_capacity(dim);
                // SIMD-widen 8 little-endian f16 per 16-byte block (`widen8_f16_bytes`,
                // the same magic-factor widen the f16 dot kernels use — bit-identical
                // to the scalar `f16::to_f32`), then a scalar tail for the last < 8.
                let (blocks, remainder) = self.data[start..end].as_chunks::<16>();
                for arr in blocks {
                    out.extend_from_slice(&crate::simd::widen8_f16_bytes(arr).to_array());
                }
                for chunk in remainder.as_chunks::<2>().0 {
                    out.push(f16::from_le_bytes(*chunk).to_f32());
                }
                Ok(out)
            }
        }
    }

    /// Raw stored slab bytes of the vector at `index` (`dim * 2` for f16,
    /// `dim * 4` for f32) — the same window [`Self::vector_at_f32`] decodes, but
    /// borrowed without materializing an f32 `Vec`. Feeds the fused-kernel scorer.
    fn vector_bytes(&self, index: usize) -> SearchResult<&[u8]> {
        self.ensure_index(index)?;
        let start = self.vector_start(index)?;
        let byte_len = self
            .dimension()
            .checked_mul(self.quantization().bytes_per_element())
            .ok_or_else(|| index_corrupted(&self.path, "vector byte length overflow"))?;
        let end = start
            .checked_add(byte_len)
            .ok_or_else(|| index_corrupted(&self.path, "vector byte end overflow"))?;
        if end > self.data.len() {
            return Err(index_corrupted(&self.path, "vector extends past file end"));
        }
        Ok(&self.data[start..end])
    }

    /// Exact dot of the stored vector at `index` against an f32 `query`, using the
    /// fused byte-based SIMD kernel (`dot_product_f16_bytes_f32` / `_f32_bytes_f32`)
    /// the brute-force scan already uses — no per-call f32 `Vec` and a hardware
    /// (`vcvtph2ps`) f16 decode instead of the scalar [`Self::vector_at_f32`] loop.
    ///
    /// For `dim % 32 == 0` (every standard embedding width: 128/256/384/512/768…)
    /// the fused kernel's 4-accumulator grouping and reduction coincide exactly
    /// with `vector_at_f32` + `dot_product_f32_f32` and there is no scalar tail, so
    /// the score is **bit-identical** to the former decode-then-dot path. Other
    /// dims fall back to that path to preserve exact scores.
    ///
    /// # Errors
    ///
    /// Propagates the same index/corruption errors as [`Self::vector_at_f32`], and
    /// `SearchError::DimensionMismatch` when `query.len() != dimension`.
    pub fn dot_query_at(&self, index: usize, query: &[f32]) -> SearchResult<f32> {
        if self.dimension() % 32 != 0 {
            let vector = self.vector_at_f32(index)?;
            return dot_product_f32_f32(&vector, query);
        }
        let bytes = self.vector_bytes(index)?;
        match self.quantization() {
            Quantization::F16 => dot_product_f16_bytes_f32(bytes, query),
            Quantization::F32 => dot_product_f32_bytes_f32(bytes, query),
        }
    }

    /// Decode a vector as f16 values.
    ///
    /// # Errors
    ///
    /// Returns `SearchError::InvalidConfig` for out-of-range indices and
    /// `SearchError::IndexCorrupted` for malformed vector slab data, or
    /// `SearchError::InvalidConfig` when the output allocation fails.
    pub fn vector_at_f16(&self, index: usize) -> SearchResult<Vec<f16>> {
        let mut output = Vec::new();
        self.extend_vector_at_f16(index, &mut output)?;
        Ok(output)
    }

    /// Decode one vector directly into a caller-owned f16 slab.
    ///
    /// This is the allocation-bounded counterpart to [`Self::vector_at_f16`]:
    /// callers that already reserved a destination for many rows avoid one
    /// transient `Vec` allocation per source row. The destination's required
    /// growth is checked before any values are appended.
    ///
    /// # Errors
    ///
    /// Returns the same indexing and corruption errors as
    /// [`Self::vector_at_f16`], or [`SearchError::InvalidConfig`] if the
    /// destination cannot reserve this row.
    pub fn extend_vector_at_f16(
        &self,
        index: usize,
        destination: &mut Vec<f16>,
    ) -> SearchResult<()> {
        self.ensure_index(index)?;
        let start = self.vector_start(index)?;
        let dimension = self.dimension();
        match self.quantization() {
            Quantization::F16 => {
                let byte_len = dimension.checked_mul(2).ok_or_else(|| {
                    index_corrupted(&self.path, "f16 vector byte length overflow")
                })?;
                let end = start
                    .checked_add(byte_len)
                    .ok_or_else(|| index_corrupted(&self.path, "f16 vector end overflow"))?;
                if end > self.data.len() {
                    return Err(index_corrupted(
                        &self.path,
                        "f16 vector extends past file end",
                    ));
                }
                reserve_f16_destination(destination, dimension)?;
                for chunk in self.data[start..end].as_chunks::<2>().0 {
                    destination.push(f16::from_le_bytes(*chunk));
                }
            }
            Quantization::F32 => {
                let byte_len = dimension.checked_mul(4).ok_or_else(|| {
                    index_corrupted(&self.path, "f32 vector byte length overflow")
                })?;
                let end = start
                    .checked_add(byte_len)
                    .ok_or_else(|| index_corrupted(&self.path, "f32 vector end overflow"))?;
                if end > self.data.len() {
                    return Err(index_corrupted(
                        &self.path,
                        "f32 vector extends past file end",
                    ));
                }
                reserve_f16_destination(destination, dimension)?;
                for chunk in self.data[start..end].as_chunks::<4>().0 {
                    destination.push(f16::from_f32(f32::from_le_bytes(*chunk)));
                }
            }
        }
        Ok(())
    }

    /// Binary-search the sorted record table by document hash.
    #[must_use]
    pub fn find_index_by_doc_hash(&self, doc_id_hash: u64) -> Option<usize> {
        let mut low = 0usize;
        let mut high = self.record_count();
        while low < high {
            let mid = low + (high - low) / 2;
            let entry = self.record_at(mid).ok()?;
            match entry.doc_id_hash.cmp(&doc_id_hash) {
                std::cmp::Ordering::Less => low = mid + 1,
                std::cmp::Ordering::Greater => high = mid,
                std::cmp::Ordering::Equal => {
                    let mut first = mid;
                    while first > 0 {
                        let prev = self.record_at(first - 1).ok()?;
                        if prev.doc_id_hash != doc_id_hash {
                            break;
                        }
                        first -= 1;
                    }
                    for index in first..self.record_count() {
                        let entry = self.record_at(index).ok()?;
                        if entry.doc_id_hash != doc_id_hash {
                            break;
                        }
                        if !is_tombstoned_flags(entry.flags) {
                            return Some(index);
                        }
                    }
                    return None;
                }
            }
        }
        None
    }

    /// Fetch embeddings for hashed doc ids (f16 values).
    ///
    /// Missing hashes return `None` entries at the same position.
    #[must_use]
    pub fn get_embeddings(&self, doc_id_hashes: &[u64]) -> Vec<Option<Vec<f16>>> {
        doc_id_hashes
            .iter()
            .map(|&hash| {
                for entry in self.wal_entries.iter().rev() {
                    if entry.doc_id_hash == hash {
                        // WAL embeddings are f32, we need to convert them to f16
                        return Some(
                            entry
                                .embedding
                                .iter()
                                .map(|&v| half::f16::from_f32(v))
                                .collect(),
                        );
                    }
                }
                if let Some(index) = self.find_index_by_doc_hash(hash) {
                    if let Ok(vec) = self.vector_at_f16(index) {
                        return Some(vec);
                    }
                }
                None
            })
            .collect()
    }

    fn ensure_index(&self, index: usize) -> SearchResult<()> {
        if index >= self.record_count() {
            return Err(SearchError::InvalidConfig {
                field: "index".to_owned(),
                value: index.to_string(),
                reason: format!(
                    "index out of range for record_count={}",
                    self.record_count()
                ),
            });
        }
        Ok(())
    }

    pub(crate) fn find_index_by_doc_id(&self, doc_id: &str) -> SearchResult<Option<usize>> {
        let doc_id_hash = fnv1a_hash(doc_id.as_bytes());
        let Some(mut index) = self.find_first_hash_match(doc_id_hash)? else {
            return Ok(None);
        };
        while index > 0 {
            let prev = self.record_at(index - 1)?;
            if prev.doc_id_hash != doc_id_hash {
                break;
            }
            index -= 1;
        }

        for candidate in index..self.record_count() {
            let entry = self.record_at(candidate)?;
            if entry.doc_id_hash != doc_id_hash {
                break;
            }
            if !is_tombstoned_flags(entry.flags) {
                let candidate_doc_id = self.doc_id_at(candidate)?;
                if candidate_doc_id == doc_id {
                    return Ok(Some(candidate));
                }
            }
        }
        Ok(None)
    }

    fn find_first_hash_match(&self, doc_id_hash: u64) -> SearchResult<Option<usize>> {
        let mut low = 0usize;
        let mut high = self.record_count();
        while low < high {
            let mid = low + (high - low) / 2;
            let entry = self.record_at(mid)?;
            match entry.doc_id_hash.cmp(&doc_id_hash) {
                std::cmp::Ordering::Less => low = mid + 1,
                std::cmp::Ordering::Greater => high = mid,
                std::cmp::Ordering::Equal => return Ok(Some(mid)),
            }
        }
        Ok(None)
    }

    fn record_flags_offset(&self, index: usize) -> SearchResult<usize> {
        self.ensure_index(index)?;
        let record_offset = self
            .records_offset
            .checked_add(index.checked_mul(RECORD_SIZE_BYTES).ok_or_else(|| {
                index_corrupted(&self.path, "record offset multiplication overflow")
            })?)
            .ok_or_else(|| index_corrupted(&self.path, "record offset overflow"))?;
        record_offset
            .checked_add(14)
            .ok_or_else(|| index_corrupted(&self.path, "flags offset overflow"))
    }

    fn set_record_flags(&mut self, index: usize, flags: u16) -> SearchResult<()> {
        let flags_offset = self.record_flags_offset(index)?;
        let end = flags_offset
            .checked_add(2)
            .ok_or_else(|| index_corrupted(&self.path, "flags end overflow"))?;
        if end > self.data.len() {
            return Err(index_corrupted(
                &self.path,
                "flags offset points beyond mapped data",
            ));
        }

        self.data
            .write_and_flush(flags_offset, &flags.to_le_bytes())
    }

    /// In-place flag writes go through the shared mapping. On tmpfs a page
    /// that is already dirty never faults again, so the file's mtime/ctime can
    /// stay exactly as they were and every consumer that fingerprints the
    /// generation by metadata (the fsfs search-resource rebind) would keep
    /// serving tombstoned records. Bump the timestamp explicitly after such a
    /// write; ext4 does this on the write fault, tmpfs does not.
    fn touch_main_file(&self) -> SearchResult<()> {
        self.legacy_writer_file("touch_main_file")?
            .set_modified(SystemTime::now())
            .map_err(SearchError::Io)
    }

    /// Publish the complete sidecar image. An error leaves the incumbent in
    /// place. A separate directory barrier follows this visibility boundary.
    fn replace_wal_sidecar(&self, wal_path: &Path, entries: &[wal::WalEntry]) -> SearchResult<()> {
        self.legacy_writer_file("replace_wal_sidecar")?;
        if entries.is_empty() {
            return wal::remove_wal(wal_path);
        }
        let staged =
            tempfile::NamedTempFile::new_in(snapshot_parent_or_current(wal_path))?.into_temp_path();
        wal::append_wal_batch(
            &staged,
            entries,
            self.dimension(),
            self.quantization(),
            next_generation(self.metadata.compaction_gen),
            // Replacing the incumbent also moves previously durable rows.
            true,
        )?;
        replace_with_staged(staged, wal_path, true)?;
        Ok(())
    }

    pub(crate) fn record_at(&self, index: usize) -> SearchResult<RecordEntry> {
        self.ensure_index(index)?;
        let offset = self
            .records_offset
            .checked_add(index.checked_mul(RECORD_SIZE_BYTES).ok_or_else(|| {
                index_corrupted(&self.path, "record offset multiplication overflow")
            })?)
            .ok_or_else(|| index_corrupted(&self.path, "record offset overflow"))?;
        let end = offset
            .checked_add(RECORD_SIZE_BYTES)
            .ok_or_else(|| index_corrupted(&self.path, "record end overflow"))?;
        if end > self.data.len() {
            return Err(index_corrupted(
                &self.path,
                "record table extends beyond file size",
            ));
        }
        let chunk = &self.data[offset..end];
        Ok(RecordEntry {
            doc_id_hash: u64::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]),
            doc_id_offset: u32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]),
            doc_id_len: u16::from_le_bytes([chunk[12], chunk[13]]),
            flags: u16::from_le_bytes([chunk[14], chunk[15]]),
        })
    }

    fn vector_start(&self, index: usize) -> SearchResult<usize> {
        let stride = self
            .dimension()
            .checked_mul(self.quantization().bytes_per_element())
            .ok_or_else(|| index_corrupted(&self.path, "vector stride overflow"))?;
        self.vectors_offset
            .checked_add(
                index
                    .checked_mul(stride)
                    .ok_or_else(|| index_corrupted(&self.path, "vector index overflow"))?,
            )
            .ok_or_else(|| index_corrupted(&self.path, "vector offset overflow"))
    }

    fn ensure_mutable_format(&self, operation: &str) -> SearchResult<()> {
        if self.metadata.fsvi_version == FSVI_V2_VERSION {
            return Err(SearchError::InvalidConfig {
                field: "fsvi_v2.mutation".to_owned(),
                value: operation.to_owned(),
                reason: "identity-complete FSVI v2 artifacts are immutable in this admission slice; rebuild and publish a separate generation rather than mutating content or attaching a legacy WAL"
                    .to_owned(),
            });
        }
        Ok(())
    }

    fn legacy_writer_file(&self, operation: &str) -> SearchResult<&File> {
        self.ensure_mutable_format(operation)?;
        if let Some(field) = self.mutation_recovery_field {
            return Err(SearchError::InvalidConfig {
                field: field.to_owned(),
                value: operation.to_owned(),
                reason: "a previous mutation has uncertain durability; close and reopen the writer for recovery before further mutations"
                    .to_owned(),
            });
        }
        if let Some(FsviMapLock::Exclusive { file, .. }) = &self.map_lock {
            return Ok(file);
        }
        Err(SearchError::InvalidConfig {
            field: "fsvi.writer_lock".to_owned(),
            value: operation.to_owned(),
            reason: "this handle is a shared read-only mapping; reopen with VectorIndex::open_writer before mutating a published FSVI"
                .to_owned(),
        })
    }
}

#[derive(Debug, Clone)]
struct PendingRecord {
    doc_id: String,
    doc_id_hash: u64,
    flags: u16,
    embedding: Vec<f32>,
}

#[derive(Debug, Clone, Copy)]
enum MergeSource {
    Main(usize),
    Wal(usize),
}

#[derive(Debug)]
pub struct VectorIndexWriter {
    path: PathBuf,
    embedder_id: String,
    embedder_revision: String,
    dimension: usize,
    quantization: Quantization,
    compaction_gen: u8,
    publication_nonce: u16,
    records: Vec<PendingRecord>,
    identity_v2: Option<FsviV2IdentityBinding>,
}

impl VectorIndexWriter {
    /// Append a single `(doc_id, embedding)` record.
    ///
    /// # Errors
    ///
    /// Returns `SearchError::DimensionMismatch` for wrong embedding lengths
    /// and `SearchError::InvalidConfig` for invalid values or embeddings that
    /// become unusable in the writer's stored precision.
    pub fn write_record(&mut self, doc_id: &str, embedding: &[f32]) -> SearchResult<()> {
        self.write_record_with_flags(doc_id, embedding, FsviRecordFlags::LIVE)
    }

    /// Append one retained tombstone row to an identity-complete FSVI v2
    /// generation.
    ///
    /// Tombstone rows remain part of the physical vector-content digest but do
    /// not participate in exact search or the ordered live-document-set digest.
    /// Legacy v1 writers reject this operation because their identity contract
    /// cannot attest the resulting membership semantics.
    ///
    /// # Errors
    ///
    /// Returns the same validation errors as [`Self::write_record`] or
    /// [`SearchError::InvalidConfig`] when called on a legacy writer.
    pub fn write_tombstone_record(&mut self, doc_id: &str, embedding: &[f32]) -> SearchResult<()> {
        if self.identity_v2.is_none() {
            return Err(SearchError::InvalidConfig {
                field: "fsvi_v2.record_flags".to_owned(),
                value: "tombstone".to_owned(),
                reason: "retained tombstones require an identity-complete FSVI v2 writer"
                    .to_owned(),
            });
        }
        self.write_record_with_flags(doc_id, embedding, FsviRecordFlags::TOMBSTONE)
    }

    fn write_record_with_flags(
        &mut self,
        doc_id: &str,
        embedding: &[f32],
        flags: FsviRecordFlags,
    ) -> SearchResult<()> {
        if embedding.len() != self.dimension {
            return Err(SearchError::DimensionMismatch {
                expected: self.dimension,
                found: embedding.len(),
            });
        }
        validate_stored_embedding(embedding, self.quantization)?;
        validate_record_id(doc_id)?;
        self.records.push(PendingRecord {
            doc_id: doc_id.into(),
            doc_id_hash: fnv1a_hash(doc_id.as_bytes()),
            flags: flags.bits(),
            embedding: embedding.to_vec(),
        });
        Ok(())
    }

    // Model a row sealed by a writer that admitted pre-quantization signal.
    #[cfg(test)]
    fn write_legacy_f16_zero_fixture(&mut self, doc_id: &str) {
        assert_eq!(self.quantization, Quantization::F16);
        self.records.push(PendingRecord {
            doc_id: doc_id.into(),
            doc_id_hash: fnv1a_hash(doc_id.as_bytes()),
            flags: FsviRecordFlags::LIVE.bits(),
            embedding: vec![0.0; self.dimension],
        });
    }

    /// Bench-only access to the owned record handoff used by `TwoTierIndexBuilder`.
    ///
    /// # Errors
    ///
    /// Returns `SearchError::DimensionMismatch` for wrong embedding lengths
    /// and `SearchError::InvalidConfig` for invalid values.
    #[cfg(feature = "bench-internals")]
    #[doc(hidden)]
    pub fn write_record_owned_for_benchmark(
        &mut self,
        doc_id: String,
        embedding: Vec<f32>,
    ) -> SearchResult<()> {
        if embedding.len() != self.dimension {
            return Err(SearchError::DimensionMismatch {
                expected: self.dimension,
                found: embedding.len(),
            });
        }
        validate_stored_embedding(&embedding, self.quantization)?;
        validate_record_id(&doc_id)?;
        let doc_id_hash = fnv1a_hash(doc_id.as_bytes());
        self.records.push(PendingRecord {
            doc_id,
            doc_id_hash,
            flags: 0,
            embedding,
        });
        Ok(())
    }

    /// Override the compaction generation this writer stamps into the header.
    ///
    /// Required when the finished file will be handed to
    /// [`VectorIndex::install_replacement`] over an existing destination: pass
    /// `next_generation(VectorIndex::peek_compaction_gen(destination)?)` so
    /// the install's rename atomically invalidates any surviving destination
    /// WAL sidecar.
    #[must_use]
    pub const fn with_generation(mut self, generation: u8) -> Self {
        self.compaction_gen = generation;
        self
    }

    /// Stamp the shared publication identity of a multi-tier install
    /// (bd-miio8). Every tier of one publication must carry the same non-zero
    /// nonce so a crash between per-tier installs is detectable at open time.
    #[must_use]
    pub const fn with_publication_nonce(mut self, publication_nonce: u16) -> Self {
        self.publication_nonce = publication_nonce;
        self
    }

    /// Persist the index to disk, including fsync of file and parent directory.
    ///
    /// # Errors
    ///
    /// Returns `SearchError::InvalidConfig` for layout/encoding failures and
    /// `SearchError::Io` for filesystem write/sync failures.
    #[allow(clippy::too_many_lines)]
    pub fn finish(mut self) -> SearchResult<()> {
        // STABLE sort is load-bearing here: `self.records` can contain duplicate
        // `doc_id`s (soft-delete then rewrite), so the comparator is NOT a strict
        // total order, and stable ordering preserves last-write-wins among dupes
        // (verified by `soft_delete_wal_restores_state_on_rewrite_failure`). Do not
        // switch to `sort_unstable_by`.
        self.records.sort_by(|left, right| {
            left.doc_id_hash
                .cmp(&right.doc_id_hash)
                .then(left.doc_id.cmp(&right.doc_id))
        });
        if self.identity_v2.is_some() {
            if self.records.iter().any(|record| record.doc_id.is_empty()) {
                return Err(SearchError::InvalidConfig {
                    field: "doc_id".to_owned(),
                    value: "<empty>".to_owned(),
                    reason: "identity-complete FSVI v2 document ids must not be empty".to_owned(),
                });
            }
            if self
                .records
                .windows(2)
                .any(|pair| pair[0].doc_id == pair[1].doc_id)
            {
                return Err(SearchError::InvalidConfig {
                    field: "doc_id".to_owned(),
                    value: "<duplicate>".to_owned(),
                    reason:
                        "identity-complete FSVI v2 requires one unique physical row per document id"
                            .to_owned(),
                });
            }
        }

        let record_count = self.records.len();
        let records_bytes = record_count.checked_mul(RECORD_SIZE_BYTES).ok_or_else(|| {
            SearchError::InvalidConfig {
                field: "record_count".to_owned(),
                value: record_count.to_string(),
                reason: "record table size overflow".to_owned(),
            }
        })?;
        let records_bytes_u64 =
            u64::try_from(records_bytes).map_err(|_| SearchError::InvalidConfig {
                field: "record_count".to_owned(),
                value: record_count.to_string(),
                reason: "record table size does not fit in u64".to_owned(),
            })?;

        // Preflight the packed directory before opening the staging file.
        // The format bounds each row's starting offset, so the final ID may
        // end beyond u32::MAX. Keep the running length wide in both passes.
        let mut string_table_len_u64 = 0_u64;
        for record in &self.records {
            let entry = RecordEntry::for_id(
                record.doc_id_hash,
                &record.doc_id,
                string_table_len_u64,
                record.flags,
            )?;
            string_table_len_u64 += u64::from(entry.doc_id_len);
        }

        let header_len = if let Some(binding) = &self.identity_v2 {
            fsvi_v2_header_len(binding)?
        } else {
            build_header_prefix(
                &self.embedder_id,
                &self.embedder_revision,
                self.dimension,
                self.quantization,
                self.compaction_gen,
                self.publication_nonce,
                record_count,
                0,
            )?
            .len()
            .checked_add(4)
            .ok_or_else(|| SearchError::InvalidConfig {
                field: "header".to_owned(),
                value: "overflow".to_owned(),
                reason: "header length overflow".to_owned(),
            })?
        };
        let header_len_u64 = u64::try_from(header_len).map_err(|_| SearchError::InvalidConfig {
            field: "header".to_owned(),
            value: header_len.to_string(),
            reason: "header length does not fit in u64".to_owned(),
        })?;
        let pre_vector = header_len_u64
            .checked_add(records_bytes_u64)
            .and_then(|value| value.checked_add(string_table_len_u64))
            .ok_or_else(|| SearchError::InvalidConfig {
                field: "layout".to_owned(),
                value: format!("{header_len_u64}+{records_bytes_u64}+{string_table_len_u64}"),
                reason: "layout offset overflow".to_owned(),
            })?;
        let vectors_offset = align_up(pre_vector, VECTOR_ALIGN_BYTES)?;
        let padding_len_u64 =
            vectors_offset
                .checked_sub(pre_vector)
                .ok_or_else(|| SearchError::InvalidConfig {
                    field: "layout".to_owned(),
                    value: format!("{vectors_offset}-{pre_vector}"),
                    reason: "negative padding detected".to_owned(),
                })?;
        let padding_len =
            usize::try_from(padding_len_u64).map_err(|_| SearchError::InvalidConfig {
                field: "padding".to_owned(),
                value: padding_len_u64.to_string(),
                reason: "padding length does not fit in usize".to_owned(),
            })?;

        let legacy_header = if self.identity_v2.is_none() {
            let mut header = build_header_prefix(
                &self.embedder_id,
                &self.embedder_revision,
                self.dimension,
                self.quantization,
                self.compaction_gen,
                self.publication_nonce,
                record_count,
                vectors_offset,
            )?;
            let header_crc = crc32(&header);
            header.extend_from_slice(&header_crc.to_le_bytes());
            Some(header)
        } else {
            None
        };
        let ordered_docset_digest = self
            .identity_v2
            .as_ref()
            .map(|_| ordered_docset_digest(&self.records));

        {
            // Use the same permissions as a normal newly-created output file,
            // and open a unique sibling without ever truncating another stage.
            let (mut file, staged) = tempfile::Builder::new()
                .make_in(snapshot_parent_or_current(&self.path), |path| {
                    File::options()
                        .create_new(true)
                        .read(true)
                        .write(true)
                        .open(path)
                })?
                .into_parts();
            let vector_content_digest;
            {
                let mut writer = BufWriter::with_capacity(256 * 1024, &mut file);

                if let Some(header) = &legacy_header {
                    writer.write_all(header)?;
                } else {
                    writer.write_all(&vec![0_u8; header_len])?;
                }
                let mut offset = 0_u64;
                for record in &self.records {
                    let entry = RecordEntry::for_id(
                        record.doc_id_hash,
                        &record.doc_id,
                        offset,
                        record.flags,
                    )?;
                    entry.write_to(&mut writer)?;
                    offset += u64::from(entry.doc_id_len);
                }
                for record in &self.records {
                    writer.write_all(record.doc_id.as_bytes())?;
                }
                if padding_len > 0 {
                    writer.write_all(&vec![0_u8; padding_len])?;
                }
                vector_content_digest = if self.identity_v2.is_some() {
                    Some(write_vector_slab_v2(
                        &mut writer,
                        &self.records,
                        self.dimension,
                        self.quantization,
                    )?)
                } else {
                    write_vector_slab(&mut writer, &self.records, self.quantization)?;
                    None
                };
                writer.flush()?;
            }

            if let Some(binding) = &self.identity_v2 {
                let docset_digest = ordered_docset_digest.ok_or_else(|| {
                    fsvi_v2_config_error(
                        "ordered_live_docset_digest",
                        "v2 writer did not compute its docset digest",
                    )
                })?;
                let vector_digest = vector_content_digest.ok_or_else(|| {
                    fsvi_v2_config_error(
                        "vector_content_digest",
                        "v2 writer did not compute its vector digest",
                    )
                })?;
                let header = build_v2_header(
                    binding,
                    self.publication_nonce,
                    record_count,
                    vectors_offset,
                    docset_digest,
                    vector_digest,
                )?;
                if header.len() != header_len {
                    return Err(SearchError::InvalidConfig {
                        field: "fsvi_v2.header_size".to_owned(),
                        value: header.len().to_string(),
                        reason: format!("expected precomputed header size {header_len}"),
                    });
                }
                file.seek(SeekFrom::Start(0))?;
                file.write_all(&header)?;
            }
            file.sync_all()?;
            let _successor =
                VectorIndex::lock_file(&self.path, file, true).map_err(|error| error.error)?;
            let incumbent = VectorIndex::publication_incumbent(&self.path)?;
            // Publication over an existing WAL sidecar is refused for EVERY
            // format version, not just v2. A fresh v1 generation restarts at
            // compaction_gen 1, so next_generation(1) collides with the
            // previous generation's sidecar binding and open() would adopt the
            // stale WAL wholesale: deleted documents resurrect and the WAL
            // shadow suppresses the freshly rebuilt main-slab winners
            // (bd-cnby1). Removing the sidecar here instead is not crash-safe
            // in either order (before the rename it destroys acknowledged
            // writes of the still-live old generation; after, a crash between
            // rename and removal re-opens the adoption window), so the only
            // sound contract is refusal: in-place replacement goes through
            // install_replacement, which carries the destination generation
            // forward and supersedes the sidecar under a real authority.
            {
                let wal_path = wal::wal_path_for(&self.path);
                match fs::symlink_metadata(&wal_path) {
                    Ok(_) => {
                        let (field, reason) = if self.identity_v2.is_some() {
                            (
                                "fsvi_v2.wal_sidecar",
                                "identity-complete v2 publication refuses a target with any existing WAL sidecar",
                            )
                        } else {
                            (
                                "wal_sidecar",
                                "publication refuses a target with an existing WAL sidecar: a fresh generation \
                                 would collide with the sidecar's generation binding and silently adopt stale \
                                 entries (deleted documents resurrect); replace an existing index via \
                                 install_replacement, or remove the sidecar explicitly if discarding its \
                                 pending writes is intended",
                            )
                        };
                        return Err(SearchError::InvalidConfig {
                            field: field.to_owned(),
                            value: wal_path.display().to_string(),
                            reason: reason.to_owned(),
                        });
                    }
                    Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                    Err(error) => return Err(SearchError::Io(error)),
                }
            }
            publish_staged_main(staged, &self.path, incumbent.as_ref(), true)?;
            #[cfg(unix)]
            sync_parent_directory(&self.path)?;
        }

        debug!(
            target: "frankensearch.index",
            path = %self.path.display(),
            record_count,
            dimension = self.dimension,
            quantization = self.quantization as u8,
            vectors_offset,
            "wrote fsvi index"
        );
        Ok(())
    }
}

fn parse_header(path: &Path, data: &[u8]) -> SearchResult<(VectorMetadata, usize)> {
    let mut cursor = 0usize;
    let magic = read_array::<4>(path, data, &mut cursor, "magic")?;
    if magic != FSVI_MAGIC {
        return Err(index_corrupted(
            path,
            format!("bad magic bytes: expected {FSVI_MAGIC:?}, found {magic:?}"),
        ));
    }

    let version = u16::from_le_bytes(read_array::<2>(path, data, &mut cursor, "version")?);
    if version != FSVI_VERSION {
        return Err(SearchError::IndexVersionMismatch {
            expected: FSVI_VERSION,
            found: version,
        });
    }

    let embedder_id_len = usize::from(u16::from_le_bytes(read_array::<2>(
        path,
        data,
        &mut cursor,
        "embedder_id_len",
    )?));
    let embedder_id_bytes = read_slice(path, data, &mut cursor, embedder_id_len, "embedder_id")?;
    let embedder_id = std::str::from_utf8(embedder_id_bytes)
        .map_err(|error| index_corrupted(path, format!("invalid UTF-8 in embedder_id: {error}")))?
        .to_owned();

    let embedder_revision_len = usize::from(u16::from_le_bytes(read_array::<2>(
        path,
        data,
        &mut cursor,
        "embedder_revision_len",
    )?));
    let embedder_revision_bytes = read_slice(
        path,
        data,
        &mut cursor,
        embedder_revision_len,
        "embedder_revision",
    )?;
    let embedder_revision = std::str::from_utf8(embedder_revision_bytes)
        .map_err(|error| {
            index_corrupted(path, format!("invalid UTF-8 in embedder_revision: {error}"))
        })?
        .to_owned();

    let dimension_u32 = u32::from_le_bytes(read_array::<4>(path, data, &mut cursor, "dimension")?);
    let dimension = usize::try_from(dimension_u32)
        .map_err(|_| index_corrupted(path, "dimension does not fit in usize"))?;
    if dimension == 0 {
        return Err(index_corrupted(path, "dimension must be greater than zero"));
    }

    let quantization_byte = read_array::<1>(path, data, &mut cursor, "quantization")?[0];
    let quantization = Quantization::from_wire(quantization_byte, path)?;

    // Reserved bytes: [0] compaction generation, [1..3] publication nonce
    // (little-endian u16; zero on pre-nonce files).
    let reserved = read_array::<3>(path, data, &mut cursor, "reserved")?;
    let compaction_gen = reserved[0];
    let publication_nonce = u16::from_le_bytes([reserved[1], reserved[2]]);

    let record_count_u64 =
        u64::from_le_bytes(read_array::<8>(path, data, &mut cursor, "record_count")?);
    let record_count = usize::try_from(record_count_u64)
        .map_err(|_| index_corrupted(path, "record_count does not fit in usize"))?;
    let vectors_offset =
        u64::from_le_bytes(read_array::<8>(path, data, &mut cursor, "vectors_offset")?);
    let expected_crc =
        u32::from_le_bytes(read_array::<4>(path, data, &mut cursor, "header_crc32")?);
    let actual_crc = crc32(&data[..cursor - 4]);
    if actual_crc != expected_crc {
        return Err(index_corrupted(
            path,
            format!("header CRC mismatch: expected {expected_crc:#010x}, got {actual_crc:#010x}"),
        ));
    }

    Ok((
        VectorMetadata {
            fsvi_version: FSVI_VERSION,
            embedder_id,
            embedder_revision,
            dimension,
            quantization,
            compaction_gen,
            publication_nonce,
            record_count,
            vectors_offset,
            identity_v2: None,
        },
        cursor,
    ))
}

#[cfg(unix)]
fn locked_file_is_selected(file: &File, path: &Path) -> std::io::Result<bool> {
    use std::os::unix::fs::MetadataExt as _;

    let opened = file.metadata()?;
    let selected = fs::metadata(path)?;
    Ok((opened.dev(), opened.ino()) == (selected.dev(), selected.ino()))
}

#[cfg(windows)]
fn locked_file_is_selected(file: &File, path: &Path) -> std::io::Result<bool> {
    // Keep both handles live. ReFS can use all 128 bits of FILE_ID_INFO;
    // a truncated file index, timestamps or matching lengths cannot fence it.
    let selected = open_fsvi_main_file(path, false)?;
    let opened_id = fs_id::FileID::new(file)?;
    Ok(opened_id.internal_file_id() != 0 && opened_id == fs_id::FileID::new(&selected)?)
}

#[cfg(not(any(unix, windows)))]
fn locked_file_is_selected(_file: &File, _path: &Path) -> std::io::Result<bool> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "FSVI map lock admission requires descriptor identity on this target",
    ))
}

/// Reject a stale main-file descriptor after acquiring its mapping lock.
///
/// # Errors
/// Returns an error if the pathname no longer selects the descriptor or its identity cannot be read.
pub fn ensure_selected_fsvi_file(file: &File, path: &Path) -> SearchResult<()> {
    if !locked_file_is_selected(file, path)? {
        return Err(SearchError::InvalidConfig {
            field: "fsvi.map_identity".to_owned(),
            value: path.display().to_string(),
            reason: "FSVI changed during admission; reopen the selected file".to_owned(),
        });
    }
    Ok(())
}

/// Check a prospective repair against a surviving, checksum-valid FSVI header.
/// An intact header can distinguish different generations even when a stale
/// repair trailer and all of its encoded symbols agree with one another.
///
/// # Errors
/// Refuses to overwrite a valid different header or an unsupported future FSVI.
pub fn validate_fsvi_repair_candidate(path: &Path, current: &[u8], recovered: &[u8]) -> SearchResult<()> {
    if !current.starts_with(&FSVI_MAGIC) || current.len() < 6 {
        return Ok(());
    }
    let version = u16::from_le_bytes([current[4], current[5]]);
    let parsed = match version {
        FSVI_VERSION => parse_header(path, current),
        FSVI_V2_VERSION => parse_v2_header(path, current),
        found if found > FSVI_V2_VERSION => return Err(SearchError::IndexVersionMismatch {
            expected: FSVI_V2_VERSION,
            found,
        }),
        _ => return Ok(()),
    };
    let Ok((metadata, len)) = parsed else {
        // Damage to the header is itself repairable.
        return Ok(());
    };
    let conflict = |reason: &str| SearchError::InvalidConfig {
        field: "fsvi.repair_generation".to_owned(),
        value: path.display().to_string(),
        reason: reason.to_owned(),
    };
    if !recovered.starts_with(&current[..len]) {
        return Err(conflict("repair image would replace a different checksum-valid FSVI header"));
    }
    if version == FSVI_VERSION {
        // A legacy in-place delete does not change the header. A matching row
        // with a surviving tombstone may reflect an acknowledged delete; its
        // resurrection cannot be authorized by a historical sidecar.
        let current_rows = current[len..].chunks_exact(RECORD_SIZE_BYTES).take(metadata.record_count);
        let recovered_rows = recovered[len..].chunks_exact(RECORD_SIZE_BYTES);
        for (row, repair) in current_rows.zip(recovered_rows) {
            if row[..14] == repair[..14]
                && is_tombstoned_flags(u16::from_le_bytes([row[14], row[15]]))
                && !is_tombstoned_flags(u16::from_le_bytes([repair[14], repair[15]]))
            {
                return Err(conflict("repair image would resurrect a tombstoned legacy row"));
            }
        }
    }
    Ok(())
}

fn open_fsvi_main_file(path: &Path, writable: bool) -> std::io::Result<File> {
    open_fsvi_regular_file(path, File::options().read(true).write(writable))
}

fn open_fsvi_regular_file(path: &Path, options: &mut OpenOptions) -> std::io::Result<File> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        // A FIFO can block in open itself, before we can check its type.
        options.custom_flags(libc::O_NONBLOCK | libc::O_NOCTTY);
    }
    let file = options.open(path)?;
    if !file.metadata()?.is_file() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "FSVI artifact must be a regular file",
        ));
    }
    Ok(file)
}

fn fsvi_open_error(path: &Path, error: std::io::Error) -> SearchError {
    if error.kind() == std::io::ErrorKind::NotFound {
        SearchError::IndexNotFound {
            path: path.to_path_buf(),
        }
    } else {
        SearchError::Io(error)
    }
}

fn read_legacy_header(path: &Path, file: &File) -> SearchResult<(VectorMetadata, usize)> {
    let mut header = Vec::new();
    file.take(FSVI_V1_MAX_HEADER_BYTES as u64)
        .read_to_end(&mut header)
        .map_err(SearchError::Io)?;
    parse_header(path, &header)
}

fn read_header_for_inspection(path: &Path) -> SearchResult<(u16, Vec<u8>)> {
    let mut file = open_fsvi_main_file(path, false).map_err(|e| fsvi_open_error(path, e))?;
    let file_len = file.metadata().map_err(SearchError::Io)?.len();
    let mut prefix = [0_u8; 6];
    read_exact_index_bytes(path, &mut file, &mut prefix, "magic and version")?;
    if prefix[..4] != FSVI_MAGIC {
        return Err(index_corrupted(
            path,
            format!(
                "bad magic bytes: expected {FSVI_MAGIC:?}, found {:?}",
                &prefix[..4]
            ),
        ));
    }
    let version = u16::from_le_bytes([prefix[4], prefix[5]]);
    match version {
        FSVI_VERSION => {
            let bounded_len = usize::try_from(file_len)
                .unwrap_or(usize::MAX)
                .min(FSVI_V1_MAX_HEADER_BYTES);
            file.seek(SeekFrom::Start(0)).map_err(SearchError::Io)?;
            let mut header = Vec::with_capacity(bounded_len);
            file.take(u64::try_from(bounded_len).unwrap_or(u64::MAX))
                .read_to_end(&mut header)
                .map_err(SearchError::Io)?;
            Ok((version, header))
        }
        FSVI_V2_VERSION => {
            let mut encoded_size = [0_u8; 4];
            read_exact_index_bytes(path, &mut file, &mut encoded_size, "v2 header_size")?;
            let header_size = usize::try_from(u32::from_le_bytes(encoded_size))
                .map_err(|_| index_corrupted(path, "v2 header_size does not fit in usize"))?;
            validate_v2_header_size(path, header_size)?;
            if u64::try_from(header_size).is_ok_and(|size| size > file_len) {
                return Err(index_corrupted(
                    path,
                    format!(
                        "v2 header is truncated: declared {header_size} bytes, file has {file_len}"
                    ),
                ));
            }
            file.seek(SeekFrom::Start(0)).map_err(SearchError::Io)?;
            let mut header = vec![0_u8; header_size];
            read_exact_index_bytes(path, &mut file, &mut header, "v2 header")?;
            Ok((version, header))
        }
        _ => Ok((version, prefix.to_vec())),
    }
}

fn read_exact_index_bytes(
    path: &Path,
    reader: &mut impl Read,
    bytes: &mut [u8],
    field: &str,
) -> SearchResult<()> {
    reader.read_exact(bytes).map_err(|error| {
        if error.kind() == std::io::ErrorKind::UnexpectedEof {
            index_corrupted(path, format!("{field} is truncated"))
        } else {
            SearchError::Io(error)
        }
    })
}

fn validate_v2_header_size(path: &Path, header_size: usize) -> SearchResult<()> {
    if !(FSVI_V2_MIN_HEADER_BYTES..=FSVI_V2_MAX_HEADER_BYTES).contains(&header_size) {
        return Err(index_corrupted(
            path,
            format!(
                "v2 header_size {header_size} is outside [{FSVI_V2_MIN_HEADER_BYTES}, {FSVI_V2_MAX_HEADER_BYTES}]"
            ),
        ));
    }
    Ok(())
}

#[allow(clippy::too_many_lines)]
fn parse_v2_header(path: &Path, data: &[u8]) -> SearchResult<(VectorMetadata, usize)> {
    let mut cursor = 0usize;
    let magic = read_array::<4>(path, data, &mut cursor, "magic")?;
    if magic != FSVI_MAGIC {
        return Err(index_corrupted(
            path,
            format!("bad magic bytes: expected {FSVI_MAGIC:?}, found {magic:?}"),
        ));
    }
    let version = u16::from_le_bytes(read_array::<2>(path, data, &mut cursor, "version")?);
    if version != FSVI_V2_VERSION {
        return Err(SearchError::IndexVersionMismatch {
            expected: FSVI_V2_VERSION,
            found: version,
        });
    }
    let header_size = usize::try_from(u32::from_le_bytes(read_array::<4>(
        path,
        data,
        &mut cursor,
        "header_size",
    )?))
    .map_err(|_| index_corrupted(path, "v2 header_size does not fit in usize"))?;
    validate_v2_header_size(path, header_size)?;
    if header_size > data.len() {
        return Err(index_corrupted(
            path,
            format!(
                "v2 header is truncated: declared {header_size} bytes, have {}",
                data.len()
            ),
        ));
    }
    let header = &data[..header_size];

    let binding_schema = u16::from_le_bytes(read_array::<2>(
        path,
        header,
        &mut cursor,
        "identity_binding_schema",
    )?);
    if binding_schema != FSVI_V2_IDENTITY_BINDING_SCHEMA {
        return Err(index_corrupted(
            path,
            format!(
                "unsupported v2 identity binding schema {binding_schema}; expected {FSVI_V2_IDENTITY_BINDING_SCHEMA}"
            ),
        ));
    }
    let quantization = Quantization::from_wire(
        read_array::<1>(path, header, &mut cursor, "quantization")?[0],
        path,
    )?;
    let flags = read_array::<1>(path, header, &mut cursor, "header_flags")?[0];
    // Formerly a reserved-zero u16; now the cross-tier publication nonce
    // (bd-miio8), zero on single-tier and pre-nonce v2 files.
    let publication_nonce = u16::from_le_bytes(read_array::<2>(
        path,
        header,
        &mut cursor,
        "publication_nonce",
    )?);
    if flags != 0 {
        return Err(index_corrupted(path, "v2 header flags must be zero"));
    }
    let dimension_u32 =
        u32::from_le_bytes(read_array::<4>(path, header, &mut cursor, "dimension")?);
    let dimension = usize::try_from(dimension_u32)
        .map_err(|_| index_corrupted(path, "dimension does not fit in usize"))?;
    if dimension == 0 {
        return Err(index_corrupted(path, "dimension must be greater than zero"));
    }
    let record_count_u64 =
        u64::from_le_bytes(read_array::<8>(path, header, &mut cursor, "record_count")?);
    let record_count = usize::try_from(record_count_u64)
        .map_err(|_| index_corrupted(path, "record_count does not fit in usize"))?;
    let vectors_offset = u64::from_le_bytes(read_array::<8>(
        path,
        header,
        &mut cursor,
        "vectors_offset",
    )?);

    let generation_schema = u16::from_le_bytes(read_array::<2>(
        path,
        header,
        &mut cursor,
        "generation_schema",
    )?);
    let generation_reserved = u16::from_le_bytes(read_array::<2>(
        path,
        header,
        &mut cursor,
        "generation_reserved",
    )?);
    if generation_reserved != 0 {
        return Err(index_corrupted(
            path,
            "v2 generation reserved field must be zero",
        ));
    }
    let generation_sequence = u64::from_le_bytes(read_array::<8>(
        path,
        header,
        &mut cursor,
        "generation_sequence",
    )?);
    let generation_nonce = read_array::<16>(path, header, &mut cursor, "generation_nonce")?;
    let generation = ArtifactGenerationIdentityV1 {
        schema_version: generation_schema,
        sequence: generation_sequence,
        nonce: generation_nonce,
    };
    generation.validate().map_err(|error| {
        index_corrupted(path, format!("v2 artifact generation is invalid: {error}"))
    })?;

    let bundle_len = usize::try_from(u32::from_le_bytes(read_array::<4>(
        path,
        header,
        &mut cursor,
        "identity_bundle_len",
    )?))
    .map_err(|_| index_corrupted(path, "identity_bundle_len does not fit in usize"))?;
    let space_len = usize::try_from(u32::from_le_bytes(read_array::<4>(
        path,
        header,
        &mut cursor,
        "space_identity_len",
    )?))
    .map_err(|_| index_corrupted(path, "space_identity_len does not fit in usize"))?;
    let storage_len = usize::try_from(u32::from_le_bytes(read_array::<4>(
        path,
        header,
        &mut cursor,
        "storage_identity_len",
    )?))
    .map_err(|_| index_corrupted(path, "storage_identity_len does not fit in usize"))?;
    for (field, len) in [
        ("identity_bundle_len", bundle_len),
        ("space_identity_len", space_len),
        ("storage_identity_len", storage_len),
    ] {
        if len == 0 || len > FSVI_V2_MAX_CANONICAL_IDENTITY_BYTES {
            return Err(index_corrupted(
                path,
                format!("{field} must be non-zero and no larger than 1 MiB"),
            ));
        }
    }

    let identity_bundle_fingerprint =
        read_array::<SHA256_BYTES>(path, header, &mut cursor, "identity_bundle_fingerprint")?;
    let space_fingerprint =
        read_array::<SHA256_BYTES>(path, header, &mut cursor, "space_fingerprint")?;
    let producer_fingerprint =
        read_array::<SHA256_BYTES>(path, header, &mut cursor, "producer_fingerprint")?;
    let input_fingerprint =
        read_array::<SHA256_BYTES>(path, header, &mut cursor, "input_fingerprint")?;
    let storage_fingerprint =
        read_array::<SHA256_BYTES>(path, header, &mut cursor, "storage_fingerprint")?;
    let generation_fingerprint =
        read_array::<SHA256_BYTES>(path, header, &mut cursor, "generation_fingerprint")?;
    let ordered_live_docset_digest =
        read_array::<SHA256_BYTES>(path, header, &mut cursor, "ordered_live_docset_digest")?;
    let vector_content_digest =
        read_array::<SHA256_BYTES>(path, header, &mut cursor, "vector_content_digest")?;
    for (field, fingerprint) in [
        ("identity_bundle_fingerprint", identity_bundle_fingerprint),
        ("space_fingerprint", space_fingerprint),
        ("producer_fingerprint", producer_fingerprint),
        ("input_fingerprint", input_fingerprint),
        ("storage_fingerprint", storage_fingerprint),
        ("generation_fingerprint", generation_fingerprint),
        ("ordered_live_docset_digest", ordered_live_docset_digest),
        ("vector_content_digest", vector_content_digest),
    ] {
        if fingerprint == [0; SHA256_BYTES] {
            return Err(index_corrupted(
                path,
                format!("v2 {field} must not be all zero"),
            ));
        }
    }
    if cursor != FSVI_V2_FIXED_PREFIX_BYTES {
        return Err(index_corrupted(
            path,
            "internal v2 fixed header layout disagreement",
        ));
    }

    let identity_bundle_canonical_bytes =
        read_slice(path, header, &mut cursor, bundle_len, "identity_bundle")?.to_vec();
    let space_identity_canonical_bytes =
        read_slice(path, header, &mut cursor, space_len, "space_identity")?.to_vec();
    let storage_identity_canonical_bytes =
        read_slice(path, header, &mut cursor, storage_len, "storage_identity")?.to_vec();
    let crc_offset = header_size
        .checked_sub(4)
        .ok_or_else(|| index_corrupted(path, "v2 CRC offset underflow"))?;
    if cursor != crc_offset {
        return Err(index_corrupted(
            path,
            format!(
                "v2 canonical identity lengths end at byte {cursor}, expected CRC at {crc_offset}"
            ),
        ));
    }
    let expected_crc =
        u32::from_le_bytes(read_array::<4>(path, header, &mut cursor, "header_crc32")?);
    let actual_crc = crc32(&header[..crc_offset]);
    if actual_crc != expected_crc {
        return Err(index_corrupted(
            path,
            format!(
                "v2 header CRC mismatch: expected {expected_crc:#010x}, got {actual_crc:#010x}"
            ),
        ));
    }

    validate_canonical_fingerprint(
        path,
        "identity bundle",
        &identity_bundle_canonical_bytes,
        identity_bundle_fingerprint,
    )?;
    validate_canonical_fingerprint(
        path,
        "embedding space",
        &space_identity_canonical_bytes,
        space_fingerprint,
    )?;
    validate_canonical_fingerprint(
        path,
        "vector storage",
        &storage_identity_canonical_bytes,
        storage_fingerprint,
    )?;
    validate_canonical_fingerprint(
        path,
        "artifact generation",
        &generation.canonical_bytes(),
        generation_fingerprint,
    )?;
    let bundle_components =
        parse_bundle_component_fingerprints(path, &identity_bundle_canonical_bytes)?;
    if bundle_components
        != [
            space_fingerprint,
            producer_fingerprint,
            input_fingerprint,
            storage_fingerprint,
        ]
    {
        return Err(index_corrupted(
            path,
            "v2 complete identity bundle does not bind the stored component fingerprints",
        ));
    }
    let (embedder_id, embedder_revision, space_normalization) = parse_complete_space_identity(
        path,
        &space_identity_canonical_bytes,
        dimension_u32,
        input_fingerprint,
    )?;
    let storage_normalization = validate_storage_identity_bytes(
        path,
        &storage_identity_canonical_bytes,
        dimension_u32,
        quantization,
    )?;
    if storage_normalization != space_normalization {
        return Err(index_corrupted(
            path,
            "v2 storage normalization disagrees with the embedding-space output normalization",
        ));
    }

    Ok((
        VectorMetadata {
            fsvi_version: FSVI_V2_VERSION,
            embedder_id,
            embedder_revision,
            dimension,
            quantization,
            compaction_gen: 0,
            // Cross-tier publication nonce from the v2 header's nonce slot
            // (bd-miio8): binds the fast/quality tiers of one staged v2
            // publication; zero on single-tier and pre-nonce files.
            publication_nonce,
            record_count,
            vectors_offset,
            identity_v2: Some(FsviV2IdentityMetadata {
                generation,
                identity_bundle_canonical_bytes,
                space_identity_canonical_bytes,
                storage_identity_canonical_bytes,
                identity_bundle_fingerprint,
                space_fingerprint,
                producer_fingerprint,
                input_fingerprint,
                storage_fingerprint,
                generation_fingerprint,
                ordered_live_docset_digest,
                vector_content_digest,
                header_size,
            }),
        },
        header_size,
    ))
}

fn validate_canonical_fingerprint(
    path: &Path,
    field: &str,
    canonical_bytes: &[u8],
    expected: [u8; SHA256_BYTES],
) -> SearchResult<()> {
    let actual = sha256_bytes(canonical_bytes);
    if actual != expected {
        return Err(index_corrupted(
            path,
            format!("v2 {field} canonical bytes disagree with their SHA-256 fingerprint"),
        ));
    }
    Ok(())
}

fn parse_bundle_component_fingerprints(
    path: &Path,
    bytes: &[u8],
) -> SearchResult<[[u8; SHA256_BYTES]; 4]> {
    let mut cursor = 0usize;
    let domain = read_canonical_bytes(path, bytes, &mut cursor, "bundle.domain")?;
    if domain != EMBEDDING_BUNDLE_CANONICAL_DOMAIN {
        return Err(index_corrupted(
            path,
            "v2 identity bundle canonical domain is invalid",
        ));
    }
    let mut fingerprints = [[0_u8; SHA256_BYTES]; 4];
    for (index, field) in ["space", "producer", "input", "storage"]
        .into_iter()
        .enumerate()
    {
        let value = read_canonical_text(
            path,
            bytes,
            &mut cursor,
            &format!("bundle.{field}_fingerprint"),
        )?;
        fingerprints[index] = decode_sha256_fingerprint_from_index(path, field, value)?;
    }
    if cursor != bytes.len() {
        return Err(index_corrupted(
            path,
            "v2 identity bundle canonical bytes contain a trailing suffix",
        ));
    }
    Ok(fingerprints)
}

#[allow(clippy::too_many_lines)]
fn parse_complete_space_identity(
    path: &Path,
    bytes: &[u8],
    expected_dimension: u32,
    expected_input_fingerprint: [u8; SHA256_BYTES],
) -> SearchResult<(String, String, String)> {
    let mut cursor = 0usize;
    let domain = read_canonical_bytes(path, bytes, &mut cursor, "space.domain")?;
    if domain != EMBEDDING_SPACE_CANONICAL_DOMAIN {
        return Err(index_corrupted(
            path,
            "v2 embedding-space canonical domain is invalid",
        ));
    }
    let schema = read_canonical_u16(path, bytes, &mut cursor, "space.schema")?;
    if schema != EMBEDDING_SPACE_IDENTITY_SCHEMA_V1 {
        return Err(index_corrupted(
            path,
            format!(
                "v2 embedding-space schema {schema} is unsupported; expected {EMBEDDING_SPACE_IDENTITY_SCHEMA_V1}"
            ),
        ));
    }
    let model_id =
        read_canonical_text(path, bytes, &mut cursor, "space.logical_model_id")?.to_owned();
    let revision =
        read_canonical_text(path, bytes, &mut cursor, "space.immutable_revision")?.to_owned();
    let kind = match read_canonical_u8(path, bytes, &mut cursor, "space.kind")? {
        1 => EmbeddingSpaceKindV1::Semantic,
        2 => EmbeddingSpaceKindV1::HashControl,
        found => {
            return Err(index_corrupted(
                path,
                format!("v2 embedding-space kind tag {found} is invalid"),
            ));
        }
    };
    let artifact_manifest_fingerprint = read_canonical_text(
        path,
        bytes,
        &mut cursor,
        "space.artifact_manifest_fingerprint",
    )?
    .to_owned();
    let artifact_count_u64 = read_canonical_u64(path, bytes, &mut cursor, "space.artifact_count")?;
    let artifact_count = usize::try_from(artifact_count_u64)
        .map_err(|_| index_corrupted(path, "v2 artifact count does not fit in usize"))?;
    let minimum_artifact_bytes = 24usize;
    let maximum_artifact_count = bytes
        .len()
        .saturating_sub(cursor)
        .checked_div(minimum_artifact_bytes)
        .unwrap_or(0);
    if artifact_count > maximum_artifact_count {
        return Err(index_corrupted(
            path,
            format!(
                "v2 artifact count {artifact_count} cannot fit in the remaining canonical bytes"
            ),
        ));
    }
    let mut artifacts = Vec::new();
    for index in 0..artifact_count {
        artifacts.push(EmbeddingArtifactIdentityV1 {
            role: read_canonical_text(
                path,
                bytes,
                &mut cursor,
                &format!("space.artifacts[{index}].role"),
            )?
            .to_owned(),
            sha256: read_canonical_text(
                path,
                bytes,
                &mut cursor,
                &format!("space.artifacts[{index}].sha256"),
            )?
            .to_owned(),
            size: read_canonical_u64(
                path,
                bytes,
                &mut cursor,
                &format!("space.artifacts[{index}].size"),
            )?,
        });
    }

    let tokenizer_fingerprint =
        read_canonical_text(path, bytes, &mut cursor, "space.tokenizer_fingerprint")?.to_owned();
    let vocabulary_fingerprint =
        read_canonical_text(path, bytes, &mut cursor, "space.vocabulary_fingerprint")?.to_owned();
    let model_config_fingerprint =
        read_canonical_text(path, bytes, &mut cursor, "space.model_config_fingerprint")?.to_owned();
    let model_preprocessing =
        read_canonical_text(path, bytes, &mut cursor, "space.model_preprocessing")?.to_owned();
    let sequence_policy =
        read_canonical_text(path, bytes, &mut cursor, "space.sequence_policy")?.to_owned();
    let query_instruction =
        read_canonical_text(path, bytes, &mut cursor, "space.query_instruction")?.to_owned();
    let document_instruction =
        read_canonical_text(path, bytes, &mut cursor, "space.document_instruction")?.to_owned();
    let pooling = read_canonical_text(path, bytes, &mut cursor, "space.pooling")?.to_owned();
    let output_normalization =
        read_canonical_text(path, bytes, &mut cursor, "space.output_normalization")?.to_owned();
    let dimension = read_canonical_u32(path, bytes, &mut cursor, "space.dimension")?;
    let input_contract_fingerprint =
        read_canonical_text(path, bytes, &mut cursor, "space.input_contract_fingerprint")?
            .to_owned();

    let hash_control =
        match read_canonical_u8(path, bytes, &mut cursor, "space.hash_control.option")? {
            0 => None,
            1 => Some(HashControlProfileV1 {
                algorithm: read_canonical_text(
                    path,
                    bytes,
                    &mut cursor,
                    "space.hash_control.algorithm",
                )?
                .to_owned(),
                algorithm_revision: read_canonical_text(
                    path,
                    bytes,
                    &mut cursor,
                    "space.hash_control.algorithm_revision",
                )?
                .to_owned(),
                seed: read_canonical_u64(path, bytes, &mut cursor, "space.hash_control.seed")?,
                feature_rules: read_canonical_text(
                    path,
                    bytes,
                    &mut cursor,
                    "space.hash_control.feature_rules",
                )?
                .to_owned(),
                tokenization_rules: read_canonical_text(
                    path,
                    bytes,
                    &mut cursor,
                    "space.hash_control.tokenization_rules",
                )?
                .to_owned(),
                signing_rules: read_canonical_text(
                    path,
                    bytes,
                    &mut cursor,
                    "space.hash_control.signing_rules",
                )?
                .to_owned(),
                normalization_rules: read_canonical_text(
                    path,
                    bytes,
                    &mut cursor,
                    "space.hash_control.normalization_rules",
                )?
                .to_owned(),
            }),
            found => {
                return Err(index_corrupted(
                    path,
                    format!("v2 hash-control option tag {found} is invalid"),
                ));
            }
        };
    let projection = match read_canonical_u8(path, bytes, &mut cursor, "space.projection.option")? {
        0 => None,
        1 => Some(EmbeddingProjectionV1 {
            parent_space_fingerprint: read_canonical_text(
                path,
                bytes,
                &mut cursor,
                "space.projection.parent_space_fingerprint",
            )?
            .to_owned(),
            source_dimension: read_canonical_u32(
                path,
                bytes,
                &mut cursor,
                "space.projection.source_dimension",
            )?,
            output_dimension: read_canonical_u32(
                path,
                bytes,
                &mut cursor,
                "space.projection.output_dimension",
            )?,
            projection_rule: read_canonical_text(
                path,
                bytes,
                &mut cursor,
                "space.projection.projection_rule",
            )?
            .to_owned(),
            renormalization_rule: read_canonical_text(
                path,
                bytes,
                &mut cursor,
                "space.projection.renormalization_rule",
            )?
            .to_owned(),
        }),
        found => {
            return Err(index_corrupted(
                path,
                format!("v2 projection option tag {found} is invalid"),
            ));
        }
    };
    if cursor != bytes.len() {
        return Err(index_corrupted(
            path,
            "v2 embedding-space canonical bytes contain a trailing suffix",
        ));
    }

    let identity = EmbeddingSpaceIdentityV1 {
        schema_version: schema,
        logical_model_id: model_id,
        immutable_revision: revision,
        kind,
        artifact_manifest_fingerprint,
        artifacts,
        tokenizer_fingerprint,
        vocabulary_fingerprint,
        model_config_fingerprint,
        model_preprocessing,
        sequence_policy,
        query_instruction,
        document_instruction,
        pooling,
        output_normalization,
        dimension,
        input_contract_fingerprint,
        hash_control,
        projection,
    };
    identity.validate().map_err(|error| {
        index_corrupted(
            path,
            format!("v2 embedding-space identity is incomplete or invalid: {error}"),
        )
    })?;
    if identity.dimension != expected_dimension {
        return Err(index_corrupted(
            path,
            "v2 embedding-space dimension disagrees with the fixed header",
        ));
    }
    let persisted_input_fingerprint = decode_sha256_fingerprint_from_index(
        path,
        "space.input_contract",
        &identity.input_contract_fingerprint,
    )?;
    if persisted_input_fingerprint != expected_input_fingerprint {
        return Err(index_corrupted(
            path,
            "v2 embedding-space input contract disagrees with the complete identity bundle",
        ));
    }
    if identity.canonical_bytes() != bytes {
        return Err(index_corrupted(
            path,
            "v2 embedding-space bytes are not the exact canonical encoding",
        ));
    }
    let model_id = identity.logical_model_id;
    let revision = identity.immutable_revision;
    let output_normalization = identity.output_normalization;
    Ok((model_id, revision, output_normalization))
}

fn validate_storage_identity_bytes(
    path: &Path,
    bytes: &[u8],
    expected_dimension: u32,
    expected_quantization: Quantization,
) -> SearchResult<String> {
    let mut cursor = 0usize;
    let domain = read_canonical_bytes(path, bytes, &mut cursor, "storage.domain")?;
    if domain != VECTOR_STORAGE_CANONICAL_DOMAIN {
        return Err(index_corrupted(
            path,
            "v2 vector-storage canonical domain is invalid",
        ));
    }
    let schema = read_canonical_u16(path, bytes, &mut cursor, "storage.schema")?;
    if schema != VECTOR_STORAGE_IDENTITY_SCHEMA_V1 {
        return Err(index_corrupted(
            path,
            format!(
                "v2 vector-storage schema {schema} is unsupported; expected {VECTOR_STORAGE_IDENTITY_SCHEMA_V1}"
            ),
        ));
    }
    let format = read_canonical_text(path, bytes, &mut cursor, "storage.format")?;
    if format != "fsvi-v2" {
        return Err(index_corrupted(
            path,
            "v2 storage identity must name exactly fsvi-v2",
        ));
    }
    let quantization = read_canonical_u8(path, bytes, &mut cursor, "storage.quantization")?;
    let (expected_quantization_wire, quantization_format) = match expected_quantization {
        Quantization::F32 => (1, QuantizationFormat::F32),
        Quantization::F16 => (2, QuantizationFormat::F16),
    };
    if quantization != expected_quantization_wire {
        return Err(index_corrupted(
            path,
            "v2 storage identity quantization disagrees with the fixed header",
        ));
    }
    let endianness = read_canonical_text(path, bytes, &mut cursor, "storage.endianness")?;
    if endianness != "little-endian" {
        return Err(index_corrupted(
            path,
            "v2 storage identity must be canonical little-endian",
        ));
    }
    let normalization =
        read_canonical_text(path, bytes, &mut cursor, "storage.vector_normalization")?;
    let normalization = normalization.to_owned();
    let dimension = read_canonical_u32(path, bytes, &mut cursor, "storage.dimension")?;
    if dimension != expected_dimension {
        return Err(index_corrupted(
            path,
            "v2 storage identity dimension disagrees with the fixed header",
        ));
    }
    if cursor != bytes.len() {
        return Err(index_corrupted(
            path,
            "v2 storage identity canonical bytes contain a trailing suffix",
        ));
    }
    let identity = VectorStorageIdentityV1 {
        schema_version: schema,
        format: format.to_owned(),
        quantization: quantization_format,
        endianness: endianness.to_owned(),
        vector_normalization: normalization,
        dimension,
    };
    identity.validate().map_err(|error| {
        index_corrupted(
            path,
            format!("v2 vector-storage identity is incomplete or invalid: {error}"),
        )
    })?;
    if identity.canonical_bytes() != bytes {
        return Err(index_corrupted(
            path,
            "v2 vector-storage bytes are not the exact canonical encoding",
        ));
    }
    Ok(identity.vector_normalization)
}

fn read_canonical_bytes<'a>(
    path: &Path,
    data: &'a [u8],
    cursor: &mut usize,
    field: &str,
) -> SearchResult<&'a [u8]> {
    let len_u64 = u64::from_be_bytes(read_array::<8>(
        path,
        data,
        cursor,
        &format!("{field}.len"),
    )?);
    let len = usize::try_from(len_u64)
        .map_err(|_| index_corrupted(path, format!("{field} length does not fit in usize")))?;
    read_slice(path, data, cursor, len, field)
}

fn read_canonical_text<'a>(
    path: &Path,
    data: &'a [u8],
    cursor: &mut usize,
    field: &str,
) -> SearchResult<&'a str> {
    let bytes = read_canonical_bytes(path, data, cursor, field)?;
    std::str::from_utf8(bytes)
        .map_err(|error| index_corrupted(path, format!("{field} is not UTF-8: {error}")))
}

fn read_canonical_u8(
    path: &Path,
    data: &[u8],
    cursor: &mut usize,
    field: &str,
) -> SearchResult<u8> {
    Ok(read_array::<1>(path, data, cursor, field)?[0])
}

fn read_canonical_u16(
    path: &Path,
    data: &[u8],
    cursor: &mut usize,
    field: &str,
) -> SearchResult<u16> {
    Ok(u16::from_be_bytes(read_array::<2>(
        path, data, cursor, field,
    )?))
}

fn read_canonical_u32(
    path: &Path,
    data: &[u8],
    cursor: &mut usize,
    field: &str,
) -> SearchResult<u32> {
    Ok(u32::from_be_bytes(read_array::<4>(
        path, data, cursor, field,
    )?))
}

fn read_canonical_u64(
    path: &Path,
    data: &[u8],
    cursor: &mut usize,
    field: &str,
) -> SearchResult<u64> {
    Ok(u64::from_be_bytes(read_array::<8>(
        path, data, cursor, field,
    )?))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct StableFileIdentity {
    device: u64,
    inode: u64,
    mode: u32,
    hard_links: u64,
    uid: u32,
    gid: u32,
    size: u64,
    modified_seconds: i64,
    modified_nanoseconds: i64,
    changed_seconds: i64,
    changed_nanoseconds: i64,
    accessed_seconds: i64,
    accessed_nanoseconds: i64,
}

#[cfg(unix)]
fn stable_file_identity(metadata: &fs::Metadata) -> StableFileIdentity {
    use std::os::unix::fs::MetadataExt;

    StableFileIdentity {
        device: metadata.dev(),
        inode: metadata.ino(),
        mode: metadata.mode(),
        hard_links: metadata.nlink(),
        uid: metadata.uid(),
        gid: metadata.gid(),
        size: metadata.size(),
        modified_seconds: metadata.mtime(),
        modified_nanoseconds: metadata.mtime_nsec(),
        changed_seconds: metadata.ctime(),
        changed_nanoseconds: metadata.ctime_nsec(),
        accessed_seconds: metadata.atime(),
        accessed_nanoseconds: metadata.atime_nsec(),
    }
}

#[cfg(not(unix))]
fn stable_file_identity(metadata: &fs::Metadata) -> StableFileIdentity {
    StableFileIdentity {
        device: 0,
        inode: 0,
        mode: 0,
        hard_links: 1,
        uid: 0,
        gid: 0,
        size: metadata.len(),
        modified_seconds: 0,
        modified_nanoseconds: 0,
        changed_seconds: 0,
        changed_nanoseconds: 0,
        accessed_seconds: 0,
        accessed_nanoseconds: 0,
    }
}

fn snapshot_rejected(
    reason: FsviSnapshotRejectionReason,
    detail: impl Into<String>,
) -> FsviAdmissionError {
    FsviAdmissionError::SnapshotRejected(FsviSnapshotRejected {
        reason,
        detail: detail.into(),
    })
}

fn validate_single_link_regular_file(
    metadata: &fs::Metadata,
) -> Result<StableFileIdentity, FsviAdmissionError> {
    if metadata.file_type().is_symlink() {
        return Err(snapshot_rejected(
            FsviSnapshotRejectionReason::SymbolicLink,
            "the final FSVI path must not be a symbolic link",
        ));
    }
    if !metadata.file_type().is_file() {
        return Err(snapshot_rejected(
            FsviSnapshotRejectionReason::NotRegularFile,
            "the final FSVI path must be a regular file",
        ));
    }
    let identity = stable_file_identity(metadata);
    if identity.hard_links != 1 {
        return Err(snapshot_rejected(
            FsviSnapshotRejectionReason::HardLinked,
            "the FSVI inode must have exactly one hard link",
        ));
    }
    Ok(identity)
}

fn ensure_published_wal_absent(path: &Path) -> Result<(), FsviAdmissionError> {
    match fs::symlink_metadata(path) {
        Ok(_) => Err(snapshot_rejected(
            FsviSnapshotRejectionReason::PublishedWalPresent,
            "published immutable FSVI v2 generations require the WAL path to be absent",
        )),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(SearchError::Io(error).into()),
    }
}

pub(crate) fn snapshot_parent_or_current(path: &Path) -> &Path {
    match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        _ => Path::new("."),
    }
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn open_readonly_noatime_nofollow(path: &Path) -> Result<File, FsviAdmissionError> {
    use std::os::unix::fs::OpenOptionsExt;

    OpenOptions::new()
        .read(true)
        .custom_flags(
            libc::O_NOATIME | libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_NONBLOCK | libc::O_NOCTTY,
        )
        .open(path)
        .map_err(|error| {
            let raw_error = error.raw_os_error();
            if raw_error == Some(libc::EPERM)
                || raw_error == Some(libc::EINVAL)
                || raw_error == Some(libc::EOPNOTSUPP)
            {
                snapshot_rejected(
                    FsviSnapshotRejectionReason::NoAtimeUnsupported,
                    "O_NOATIME was denied or unsupported; admission will not weaken timestamp preservation",
                )
            } else if raw_error == Some(libc::ELOOP) {
                snapshot_rejected(
                    FsviSnapshotRejectionReason::PathChangedDuringRead,
                    "the FSVI path became a symbolic link while it was being opened",
                )
            } else {
                FsviAdmissionError::Index(SearchError::Io(error))
            }
        })
}

#[cfg(not(any(target_os = "linux", target_os = "android")))]
fn open_readonly_noatime_nofollow(_: &Path) -> Result<File, FsviAdmissionError> {
    Err(snapshot_rejected(
        FsviSnapshotRejectionReason::NoAtimeUnsupported,
        "this target has no supported safe O_NOATIME pathname-open implementation",
    ))
}

struct PublishedFsviPathSnapshot {
    path: PathBuf,
    wal_path: PathBuf,
    parent: PathBuf,
    opened_file: File,
    file_identity: StableFileIdentity,
    parent_identity: StableFileIdentity,
    bytes: Arc<[u8]>,
}

impl PublishedFsviPathSnapshot {
    fn read(path: &Path) -> Result<Self, FsviAdmissionError> {
        let path_metadata = match fs::symlink_metadata(path) {
            Ok(metadata) => metadata,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                return Err(SearchError::IndexNotFound {
                    path: path.to_path_buf(),
                }
                .into());
            }
            Err(error) => return Err(SearchError::Io(error).into()),
        };
        let file_identity = validate_single_link_regular_file(&path_metadata)?;
        let parent = snapshot_parent_or_current(path).to_path_buf();
        let parent_metadata = fs::symlink_metadata(&parent).map_err(SearchError::Io)?;
        if !parent_metadata.file_type().is_dir() {
            return Err(snapshot_rejected(
                FsviSnapshotRejectionReason::DirectoryChangedDuringRead,
                "the FSVI parent must be a real directory, not a symlink or special file",
            ));
        }
        let parent_identity = stable_file_identity(&parent_metadata);
        let wal_path = wal::wal_path_for(path);
        ensure_published_wal_absent(&wal_path)?;

        let mut opened_file = open_readonly_noatime_nofollow(path)?;
        let opened_identity =
            validate_single_link_regular_file(&opened_file.metadata().map_err(SearchError::Io)?)?;
        if opened_identity != file_identity {
            return Err(snapshot_rejected(
                FsviSnapshotRejectionReason::PathChangedDuringRead,
                "the FSVI pathname and opened descriptor identify different immutable bytes",
            ));
        }
        let byte_len = usize::try_from(file_identity.size).map_err(|_| {
            index_corrupted(
                path,
                "FSVI byte length does not fit in this process address space",
            )
        })?;
        let mut owned = Vec::new();
        owned
            .try_reserve_exact(byte_len)
            .map_err(|_| SearchError::InvalidConfig {
                field: "fsvi_snapshot.byte_len".to_owned(),
                value: byte_len.to_string(),
                reason: "unable to reserve the exact immutable byte image".to_owned(),
            })?;
        owned.resize(byte_len, 0);
        opened_file.read_exact(&mut owned).map_err(|error| {
            if error.kind() == std::io::ErrorKind::UnexpectedEof {
                snapshot_rejected(
                    FsviSnapshotRejectionReason::PathChangedDuringRead,
                    "the FSVI inode was truncated while its byte image was being owned",
                )
            } else {
                FsviAdmissionError::Index(SearchError::Io(error))
            }
        })?;
        let mut trailing = [0_u8; 1];
        if opened_file.read(&mut trailing).map_err(SearchError::Io)? != 0 {
            return Err(snapshot_rejected(
                FsviSnapshotRejectionReason::PathChangedDuringRead,
                "the FSVI inode grew while its byte image was being owned",
            ));
        }
        let snapshot = Self {
            path: path.to_path_buf(),
            wal_path,
            parent,
            opened_file,
            file_identity,
            parent_identity,
            bytes: Arc::from(owned),
        };
        snapshot.verify()?;
        Ok(snapshot)
    }

    fn verify(&self) -> Result<(), FsviAdmissionError> {
        let descriptor_metadata = self.opened_file.metadata().map_err(SearchError::Io)?;
        let descriptor_identity = validate_single_link_regular_file(&descriptor_metadata)?;
        let path_metadata = fs::symlink_metadata(&self.path).map_err(|error| {
            if error.kind() == std::io::ErrorKind::NotFound {
                snapshot_rejected(
                    FsviSnapshotRejectionReason::PathChangedDuringRead,
                    "the FSVI pathname disappeared while its byte image was being validated",
                )
            } else {
                FsviAdmissionError::Index(SearchError::Io(error))
            }
        })?;
        let path_identity = validate_single_link_regular_file(&path_metadata)?;
        if descriptor_identity != self.file_identity || path_identity != self.file_identity {
            return Err(snapshot_rejected(
                FsviSnapshotRejectionReason::PathChangedDuringRead,
                "the FSVI inode identity, size, mode, links, or timestamps changed during admission",
            ));
        }
        ensure_published_wal_absent(&self.wal_path)?;
        let parent_metadata = fs::symlink_metadata(&self.parent).map_err(SearchError::Io)?;
        if !parent_metadata.file_type().is_dir()
            || stable_file_identity(&parent_metadata) != self.parent_identity
        {
            return Err(snapshot_rejected(
                FsviSnapshotRejectionReason::DirectoryChangedDuringRead,
                "the FSVI containing directory changed during admission",
            ));
        }
        Ok(())
    }
}

fn validate_expected_v2_binding(
    path: &Path,
    metadata: &VectorMetadata,
    expected: &FsviV2IdentityBinding,
) -> Result<(), FsviAdmissionError> {
    let Some(actual) = metadata.identity_v2.as_ref() else {
        return Err(index_corrupted(path, "v2 metadata omitted identity bindings").into());
    };
    if actual.generation != expected.generation
        || actual.generation_fingerprint != expected.generation_fingerprint
    {
        return Err(FsviAdmissionError::ReindexRequired(
            FsviReindexRequired {
                reason: FsviReindexReason::GenerationMismatch,
                found_version: FSVI_V2_VERSION,
                detail: "persisted full-width artifact generation differs from the caller-owned generation; rebuild or select the exact published generation"
                    .to_owned(),
            },
        ));
    }
    let persisted_storage_bytes = &actual.storage_identity_canonical_bytes;
    let expected_storage_bytes = &expected.storage_canonical_bytes;
    let storage_mismatch = metadata.dimension != expected.dimension
        || metadata.quantization != expected.quantization
        || persisted_storage_bytes != expected_storage_bytes
        || actual.storage_fingerprint != expected.storage_fingerprint;
    if storage_mismatch {
        return Err(FsviAdmissionError::ReindexRequired(
            FsviReindexRequired {
                reason: FsviReindexReason::StorageMismatch,
                found_version: FSVI_V2_VERSION,
                detail: "persisted storage, dimension, or quantization differs from the caller-owned storage identity; source reindex is required"
                    .to_owned(),
            },
        ));
    }
    if actual.identity_bundle_canonical_bytes != expected.frozen_identity.canonical_bytes
        || actual.space_identity_canonical_bytes != expected.space_canonical_bytes
        || actual.identity_bundle_fingerprint != expected.bundle_fingerprint
        || actual.space_fingerprint != expected.space_fingerprint
        || actual.producer_fingerprint != expected.producer_fingerprint
        || actual.input_fingerprint != expected.input_fingerprint
    {
        return Err(FsviAdmissionError::ReindexRequired(
            FsviReindexRequired {
                reason: FsviReindexReason::IdentityMismatch,
                found_version: FSVI_V2_VERSION,
                detail: "persisted canonical embedding identity differs from the caller-owned identity; same names or dimensions must never be adopted or relabeled"
                    .to_owned(),
            },
        ));
    }
    Ok(())
}

fn validate_v1_layout_len(
    path: &Path,
    metadata: &VectorMetadata,
    records_offset: usize,
    actual_len: usize,
) -> SearchResult<(usize, usize, usize)> {
    let records_bytes = metadata
        .record_count
        .checked_mul(RECORD_SIZE_BYTES)
        .ok_or_else(|| index_corrupted(path, "record table size overflow"))?;
    let strings_offset = records_offset
        .checked_add(records_bytes)
        .ok_or_else(|| index_corrupted(path, "record table offset overflow"))?;
    let vectors_offset = usize::try_from(metadata.vectors_offset)
        .map_err(|_| index_corrupted(path, "vectors_offset does not fit in usize"))?;
    if vectors_offset < strings_offset {
        return Err(index_corrupted(
            path,
            "vectors_offset points inside the record table/string table region",
        ));
    }
    let vector_bytes = metadata
        .record_count
        .checked_mul(metadata.dimension)
        .and_then(|v| v.checked_mul(metadata.quantization.bytes_per_element()))
        .ok_or_else(|| index_corrupted(path, "vector slab size overflow"))?;
    let required_len = vectors_offset
        .checked_add(vector_bytes)
        .ok_or_else(|| index_corrupted(path, "vector slab end overflow"))?;
    if actual_len < required_len {
        return Err(index_corrupted(
            path,
            format!("truncated file: have {actual_len} bytes, need at least {required_len} bytes"),
        ));
    }
    Ok((records_offset, strings_offset, vectors_offset))
}

fn validate_v2_layout_len(
    path: &Path,
    metadata: &VectorMetadata,
    header_len: usize,
    actual_len: usize,
) -> SearchResult<(usize, usize, usize)> {
    let records_bytes = metadata
        .record_count
        .checked_mul(RECORD_SIZE_BYTES)
        .ok_or_else(|| index_corrupted(path, "record table size overflow"))?;
    let records_offset = header_len;
    let strings_offset = records_offset
        .checked_add(records_bytes)
        .ok_or_else(|| index_corrupted(path, "record table offset overflow"))?;
    let vectors_offset = usize::try_from(metadata.vectors_offset)
        .map_err(|_| index_corrupted(path, "vectors_offset does not fit in usize"))?;
    if metadata.vectors_offset % VECTOR_ALIGN_BYTES != 0 {
        return Err(index_corrupted(
            path,
            format!(
                "v2 vectors_offset must be {VECTOR_ALIGN_BYTES}-byte aligned, found {}",
                metadata.vectors_offset
            ),
        ));
    }
    if vectors_offset < strings_offset {
        return Err(index_corrupted(
            path,
            "vectors_offset points inside the record table/string table region",
        ));
    }
    let vector_bytes = metadata
        .record_count
        .checked_mul(metadata.dimension)
        .and_then(|count| count.checked_mul(metadata.quantization.bytes_per_element()))
        .ok_or_else(|| index_corrupted(path, "vector slab size overflow"))?;
    let required_len = vectors_offset
        .checked_add(vector_bytes)
        .ok_or_else(|| index_corrupted(path, "vector slab end overflow"))?;
    if actual_len != required_len {
        return Err(index_corrupted(
            path,
            format!(
                "v2 file length must exactly match the bound layout: found {actual_len}, expected {required_len}"
            ),
        ));
    }
    Ok((records_offset, strings_offset, vectors_offset))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ValidatedV2ContentStats {
    live_count: u64,
    tombstone_count: u64,
}

fn validate_v2_records_and_content(
    path: &Path,
    data: &[u8],
    metadata: &VectorMetadata,
    records_offset: usize,
    strings_offset: usize,
    vectors_offset: usize,
) -> SearchResult<ValidatedV2ContentStats> {
    let identity = metadata
        .identity_v2
        .as_ref()
        .ok_or_else(|| index_corrupted(path, "v2 metadata omitted identity bindings"))?;
    let mut expected_string_offset = 0usize;
    let mut previous: Option<(u64, &str)> = None;
    let mut live_count = 0_u64;
    let mut tombstone_count = 0_u64;
    for index in 0..metadata.record_count {
        let offset =
            records_offset
                .checked_add(index.checked_mul(RECORD_SIZE_BYTES).ok_or_else(|| {
                    index_corrupted(path, "record offset multiplication overflow")
                })?)
                .ok_or_else(|| index_corrupted(path, "record offset overflow"))?;
        let end = offset
            .checked_add(RECORD_SIZE_BYTES)
            .ok_or_else(|| index_corrupted(path, "record end overflow"))?;
        if end > strings_offset || end > data.len() {
            return Err(index_corrupted(
                path,
                "v2 record table extends beyond its bound region",
            ));
        }
        let record = &data[offset..end];
        let doc_id_hash = u64::from_le_bytes(
            record[..8]
                .try_into()
                .map_err(|_| index_corrupted(path, "v2 record hash is truncated"))?,
        );
        let doc_id_offset = usize::try_from(u32::from_le_bytes(
            record[8..12]
                .try_into()
                .map_err(|_| index_corrupted(path, "v2 doc_id_offset is truncated"))?,
        ))
        .map_err(|_| index_corrupted(path, "v2 doc_id_offset does not fit in usize"))?;
        let doc_id_len = usize::from(u16::from_le_bytes(
            record[12..14]
                .try_into()
                .map_err(|_| index_corrupted(path, "v2 doc_id_len is truncated"))?,
        ));
        let flags = u16::from_le_bytes(
            record[14..16]
                .try_into()
                .map_err(|_| index_corrupted(path, "v2 record flags are truncated"))?,
        );
        if flags & !RECORD_FLAG_TOMBSTONE != 0 {
            return Err(index_corrupted(
                path,
                format!("v2 record {index} uses unsupported flags {flags:#06x}"),
            ));
        }
        if is_tombstoned_flags(flags) {
            tombstone_count = tombstone_count
                .checked_add(1)
                .ok_or_else(|| index_corrupted(path, "tombstone count overflow"))?;
        } else {
            live_count = live_count
                .checked_add(1)
                .ok_or_else(|| index_corrupted(path, "live count overflow"))?;
        }
        if doc_id_offset != expected_string_offset {
            return Err(index_corrupted(
                path,
                "v2 document strings must be contiguous in record order",
            ));
        }
        if doc_id_len == 0 {
            return Err(index_corrupted(path, "v2 document ids must not be empty"));
        }
        let doc_start = strings_offset
            .checked_add(doc_id_offset)
            .ok_or_else(|| index_corrupted(path, "v2 document id start overflow"))?;
        let doc_end = doc_start
            .checked_add(doc_id_len)
            .ok_or_else(|| index_corrupted(path, "v2 document id end overflow"))?;
        if doc_end > vectors_offset || doc_end > data.len() {
            return Err(index_corrupted(
                path,
                "v2 document id extends beyond the bound string table",
            ));
        }
        let doc_id = std::str::from_utf8(&data[doc_start..doc_end]).map_err(|error| {
            index_corrupted(
                path,
                format!("v2 document id at record {index} is not UTF-8: {error}"),
            )
        })?;
        if fnv1a_hash(doc_id.as_bytes()) != doc_id_hash {
            return Err(index_corrupted(
                path,
                format!("v2 document hash mismatch at record {index}"),
            ));
        }
        if previous.is_some_and(|prior| prior >= (doc_id_hash, doc_id)) {
            return Err(index_corrupted(
                path,
                "v2 records must be strictly sorted with unique document ids",
            ));
        }
        previous = Some((doc_id_hash, doc_id));
        expected_string_offset = expected_string_offset
            .checked_add(doc_id_len)
            .ok_or_else(|| index_corrupted(path, "v2 string table length overflow"))?;
    }
    let string_end = strings_offset
        .checked_add(expected_string_offset)
        .ok_or_else(|| index_corrupted(path, "v2 string table end overflow"))?;
    if string_end > vectors_offset {
        return Err(index_corrupted(
            path,
            "v2 string table overlaps the vector slab",
        ));
    }
    if data[string_end..vectors_offset]
        .iter()
        .any(|byte| *byte != 0)
    {
        return Err(index_corrupted(
            path,
            "v2 alignment padding must be all zero",
        ));
    }
    let mut docset_hasher = Sha256::new();
    update_digest_domain(&mut docset_hasher, ORDERED_DOCSET_DIGEST_DOMAIN);
    docset_hasher.update(live_count.to_be_bytes());
    for index in 0..metadata.record_count {
        let record_offset = records_offset
            .checked_add(
                index
                    .checked_mul(RECORD_SIZE_BYTES)
                    .ok_or_else(|| index_corrupted(path, "record offset overflow"))?,
            )
            .ok_or_else(|| index_corrupted(path, "record offset overflow"))?;
        let record_end = record_offset
            .checked_add(RECORD_SIZE_BYTES)
            .ok_or_else(|| index_corrupted(path, "record end overflow"))?;
        let record = &data[record_offset..record_end];
        let flags = u16::from_le_bytes(
            record[14..16]
                .try_into()
                .map_err(|_| index_corrupted(path, "record flags are truncated"))?,
        );
        if is_tombstoned_flags(flags) {
            continue;
        }
        let doc_id_offset = usize::try_from(u32::from_le_bytes(
            record[8..12]
                .try_into()
                .map_err(|_| index_corrupted(path, "doc_id_offset is truncated"))?,
        ))
        .map_err(|_| index_corrupted(path, "doc_id_offset does not fit in usize"))?;
        let doc_id_len = usize::from(u16::from_le_bytes(
            record[12..14]
                .try_into()
                .map_err(|_| index_corrupted(path, "doc_id_len is truncated"))?,
        ));
        let doc_start = strings_offset
            .checked_add(doc_id_offset)
            .ok_or_else(|| index_corrupted(path, "document id start overflow"))?;
        let doc_end = doc_start
            .checked_add(doc_id_len)
            .ok_or_else(|| index_corrupted(path, "document id end overflow"))?;
        docset_hasher.update(
            u64::try_from(doc_id_len)
                .map_err(|_| index_corrupted(path, "v2 doc_id length does not fit in u64"))?
                .to_be_bytes(),
        );
        docset_hasher.update(&data[doc_start..doc_end]);
    }
    let observed_docset_digest: [u8; SHA256_BYTES] = docset_hasher.finalize().into();
    if observed_docset_digest != identity.ordered_live_docset_digest {
        return Err(index_corrupted(
            path,
            "v2 ordered live-docset digest mismatch",
        ));
    }
    let observed_vector_digest = vector_content_digest_from_bytes(
        metadata.record_count,
        metadata.dimension,
        metadata.quantization,
        &data[vectors_offset..],
    )?;
    if observed_vector_digest != identity.vector_content_digest {
        return Err(index_corrupted(path, "v2 vector-content digest mismatch"));
    }
    Ok(ValidatedV2ContentStats {
        live_count,
        tombstone_count,
    })
}

fn fsvi_v2_header_len(binding: &FsviV2IdentityBinding) -> SearchResult<usize> {
    FSVI_V2_FIXED_PREFIX_BYTES
        .checked_add(binding.frozen_identity.canonical_bytes.len())
        .and_then(|length| length.checked_add(binding.space_canonical_bytes.len()))
        .and_then(|length| length.checked_add(binding.storage_canonical_bytes.len()))
        .and_then(|length| length.checked_add(4))
        .filter(|length| *length <= FSVI_V2_MAX_HEADER_BYTES)
        .ok_or_else(|| {
            fsvi_v2_config_error(
                "header_size",
                "canonical identity payloads overflow the bounded v2 header",
            )
        })
}

fn build_v2_header(
    binding: &FsviV2IdentityBinding,
    publication_nonce: u16,
    record_count: usize,
    vectors_offset: u64,
    ordered_docset_digest: [u8; SHA256_BYTES],
    vector_content_digest: [u8; SHA256_BYTES],
) -> SearchResult<Vec<u8>> {
    let header_len = fsvi_v2_header_len(binding)?;
    let header_size_u32 = u32::try_from(header_len)
        .map_err(|_| fsvi_v2_config_error("header_size", "must fit in the v2 u32 header field"))?;
    let dimension_u32 = u32::try_from(binding.dimension)
        .map_err(|_| fsvi_v2_config_error("dimension", "must fit in u32"))?;
    let record_count_u64 = u64::try_from(record_count)
        .map_err(|_| fsvi_v2_config_error("record_count", "must fit in u64"))?;
    let bundle_len = u32::try_from(binding.frozen_identity.canonical_bytes.len())
        .map_err(|_| fsvi_v2_config_error("identity_bundle_len", "must fit in u32"))?;
    let space_len = u32::try_from(binding.space_canonical_bytes.len())
        .map_err(|_| fsvi_v2_config_error("space_identity_len", "must fit in u32"))?;
    let storage_len = u32::try_from(binding.storage_canonical_bytes.len())
        .map_err(|_| fsvi_v2_config_error("storage_identity_len", "must fit in u32"))?;

    let mut header = Vec::with_capacity(header_len);
    header.extend_from_slice(&FSVI_MAGIC);
    header.extend_from_slice(&FSVI_V2_VERSION.to_le_bytes());
    header.extend_from_slice(&header_size_u32.to_le_bytes());
    header.extend_from_slice(&FSVI_V2_IDENTITY_BINDING_SCHEMA.to_le_bytes());
    header.push(binding.quantization as u8);
    header.push(0);
    // Cross-tier publication nonce (bd-miio8), mirroring the v1 reserved
    // bytes: every tier of one multi-tier v2 publication carries the same
    // non-zero value; zero marks a single-tier or pre-nonce file.
    header.extend_from_slice(&publication_nonce.to_le_bytes());
    header.extend_from_slice(&dimension_u32.to_le_bytes());
    header.extend_from_slice(&record_count_u64.to_le_bytes());
    header.extend_from_slice(&vectors_offset.to_le_bytes());
    header.extend_from_slice(&binding.generation.schema_version.to_le_bytes());
    header.extend_from_slice(&0_u16.to_le_bytes());
    header.extend_from_slice(&binding.generation.sequence.to_le_bytes());
    header.extend_from_slice(&binding.generation.nonce);
    header.extend_from_slice(&bundle_len.to_le_bytes());
    header.extend_from_slice(&space_len.to_le_bytes());
    header.extend_from_slice(&storage_len.to_le_bytes());
    header.extend_from_slice(&binding.bundle_fingerprint);
    header.extend_from_slice(&binding.space_fingerprint);
    header.extend_from_slice(&binding.producer_fingerprint);
    header.extend_from_slice(&binding.input_fingerprint);
    header.extend_from_slice(&binding.storage_fingerprint);
    header.extend_from_slice(&binding.generation_fingerprint);
    header.extend_from_slice(&ordered_docset_digest);
    header.extend_from_slice(&vector_content_digest);
    header.extend_from_slice(&binding.frozen_identity.canonical_bytes);
    header.extend_from_slice(&binding.space_canonical_bytes);
    header.extend_from_slice(&binding.storage_canonical_bytes);
    let crc = crc32(&header);
    header.extend_from_slice(&crc.to_le_bytes());
    if header.len() != header_len {
        return Err(fsvi_v2_config_error(
            "header_size",
            "encoded bytes disagree with the precomputed v2 header size",
        ));
    }
    Ok(header)
}

fn read_array<const N: usize>(
    path: &Path,
    data: &[u8],
    cursor: &mut usize,
    field: &str,
) -> SearchResult<[u8; N]> {
    let slice = read_slice(path, data, cursor, N, field)?;
    let mut out = [0_u8; N];
    out.copy_from_slice(slice);
    Ok(out)
}

fn read_slice<'a>(
    path: &Path,
    data: &'a [u8],
    cursor: &mut usize,
    len: usize,
    field: &str,
) -> SearchResult<&'a [u8]> {
    let end = cursor
        .checked_add(len)
        .ok_or_else(|| index_corrupted(path, format!("{field} offset overflow")))?;
    if end > data.len() {
        return Err(index_corrupted(
            path,
            format!("{field} is truncated (wanted {len} bytes)"),
        ));
    }
    let out = &data[*cursor..end];
    *cursor = end;
    Ok(out)
}

fn build_header_prefix(
    embedder_id: &str,
    embedder_revision: &str,
    dimension: usize,
    quantization: Quantization,
    compaction_gen: u8,
    publication_nonce: u16,
    record_count: usize,
    vectors_offset: u64,
) -> SearchResult<Vec<u8>> {
    validate_header_string(embedder_id, "embedder_id")?;
    validate_header_string(embedder_revision, "embedder_revision")?;
    let dimension_u32 = u32::try_from(dimension).map_err(|_| SearchError::InvalidConfig {
        field: "dimension".to_owned(),
        value: dimension.to_string(),
        reason: "dimension must fit in u32".to_owned(),
    })?;
    let record_count_u64 = u64::try_from(record_count).map_err(|_| SearchError::InvalidConfig {
        field: "record_count".to_owned(),
        value: record_count.to_string(),
        reason: "record_count must fit in u64".to_owned(),
    })?;
    let mut out = Vec::with_capacity(
        4 + 2 + 2 + embedder_id.len() + 2 + embedder_revision.len() + 4 + 1 + 3 + 8 + 8,
    );
    out.extend_from_slice(&FSVI_MAGIC);
    out.extend_from_slice(&FSVI_VERSION.to_le_bytes());
    out.extend_from_slice(
        &u16::try_from(embedder_id.len())
            .map_err(|_| SearchError::InvalidConfig {
                field: "embedder_id".to_owned(),
                value: embedder_id.to_owned(),
                reason: "embedder_id byte length must fit in u16".to_owned(),
            })?
            .to_le_bytes(),
    );
    out.extend_from_slice(embedder_id.as_bytes());
    out.extend_from_slice(
        &u16::try_from(embedder_revision.len())
            .map_err(|_| SearchError::InvalidConfig {
                field: "embedder_revision".to_owned(),
                value: embedder_revision.to_owned(),
                reason: "embedder_revision byte length must fit in u16".to_owned(),
            })?
            .to_le_bytes(),
    );
    out.extend_from_slice(embedder_revision.as_bytes());
    out.extend_from_slice(&dimension_u32.to_le_bytes());
    out.push(quantization as u8);
    out.push(compaction_gen);
    out.extend_from_slice(&publication_nonce.to_le_bytes());
    out.extend_from_slice(&record_count_u64.to_le_bytes());
    out.extend_from_slice(&vectors_offset.to_le_bytes());
    Ok(out)
}

fn validate_header_string(value: &str, field: &str) -> SearchResult<()> {
    if value.is_empty() && field == "embedder_id" {
        return Err(SearchError::InvalidConfig {
            field: field.to_owned(),
            value: value.to_owned(),
            reason: "embedder_id cannot be empty".to_owned(),
        });
    }
    let _ = u16::try_from(value.len()).map_err(|_| SearchError::InvalidConfig {
        field: field.to_owned(),
        value: value.to_owned(),
        reason: "value length must fit in u16".to_owned(),
    })?;
    Ok(())
}

fn quantization_from_identity(quantization: QuantizationFormat) -> SearchResult<Quantization> {
    match quantization {
        QuantizationFormat::F32 => Ok(Quantization::F32),
        QuantizationFormat::F16 => Ok(Quantization::F16),
        QuantizationFormat::Int8 | QuantizationFormat::Int4 => Err(fsvi_v2_config_error(
            "storage.quantization",
            "FSVI v2 vector slabs currently support only F32 or F16",
        )),
    }
}

fn fsvi_v2_config_error(field: &str, reason: &str) -> SearchError {
    SearchError::InvalidConfig {
        field: format!("fsvi_v2.{field}"),
        value: "redacted".to_owned(),
        reason: reason.to_owned(),
    }
}

fn sha256_bytes(bytes: &[u8]) -> [u8; SHA256_BYTES] {
    Sha256::digest(bytes).into()
}

fn fingerprint_hex(fingerprint: &[u8; SHA256_BYTES]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut encoded = String::with_capacity(SHA256_BYTES * 2);
    for byte in fingerprint {
        encoded.push(char::from(HEX[usize::from(byte >> 4)]));
        encoded.push(char::from(HEX[usize::from(byte & 0x0f)]));
    }
    encoded
}

fn decode_sha256_fingerprint(field: &str, value: &str) -> SearchResult<[u8; SHA256_BYTES]> {
    if value.len() != SHA256_BYTES * 2 {
        return Err(fsvi_v2_config_error(
            field,
            "must be a lowercase 64-character SHA-256 fingerprint",
        ));
    }
    let mut decoded = [0_u8; SHA256_BYTES];
    for (output, pair) in decoded.iter_mut().zip(value.as_bytes().as_chunks::<2>().0) {
        let high = decode_lower_hex_nibble(pair[0]).ok_or_else(|| {
            fsvi_v2_config_error(
                field,
                "must be a lowercase 64-character SHA-256 fingerprint",
            )
        })?;
        let low = decode_lower_hex_nibble(pair[1]).ok_or_else(|| {
            fsvi_v2_config_error(
                field,
                "must be a lowercase 64-character SHA-256 fingerprint",
            )
        })?;
        *output = (high << 4) | low;
    }
    Ok(decoded)
}

fn decode_sha256_fingerprint_from_index(
    path: &Path,
    field: &str,
    value: &str,
) -> SearchResult<[u8; SHA256_BYTES]> {
    decode_sha256_fingerprint(field, value).map_err(|_| {
        index_corrupted(
            path,
            format!("v2 {field} fingerprint is not lowercase SHA-256"),
        )
    })
}

const fn decode_lower_hex_nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        _ => None,
    }
}

fn update_digest_domain(hasher: &mut Sha256, domain: &[u8]) {
    hasher.update(
        u64::try_from(domain.len())
            .unwrap_or(u64::MAX)
            .to_be_bytes(),
    );
    hasher.update(domain);
}

fn ordered_docset_digest(records: &[PendingRecord]) -> [u8; SHA256_BYTES] {
    let mut hasher = Sha256::new();
    update_digest_domain(&mut hasher, ORDERED_DOCSET_DIGEST_DOMAIN);
    let live_count = records
        .iter()
        .filter(|record| !is_tombstoned_flags(record.flags))
        .count();
    hasher.update(u64::try_from(live_count).unwrap_or(u64::MAX).to_be_bytes());
    for record in records
        .iter()
        .filter(|record| !is_tombstoned_flags(record.flags))
    {
        hasher.update(
            u64::try_from(record.doc_id.len())
                .unwrap_or(u64::MAX)
                .to_be_bytes(),
        );
        hasher.update(record.doc_id.as_bytes());
    }
    hasher.finalize().into()
}

fn vector_content_hasher(
    record_count: usize,
    dimension: usize,
    quantization: Quantization,
) -> SearchResult<Sha256> {
    let mut hasher = Sha256::new();
    update_digest_domain(&mut hasher, VECTOR_CONTENT_DIGEST_DOMAIN);
    hasher.update(
        u64::try_from(record_count)
            .map_err(|_| fsvi_v2_config_error("record_count", "must fit in u64"))?
            .to_be_bytes(),
    );
    hasher.update(
        u64::try_from(dimension)
            .map_err(|_| fsvi_v2_config_error("dimension", "must fit in u64"))?
            .to_be_bytes(),
    );
    hasher.update([quantization as u8]);
    Ok(hasher)
}

fn write_vector_slab_v2<W: Write>(
    writer: &mut W,
    records: &[PendingRecord],
    dimension: usize,
    quantization: Quantization,
) -> SearchResult<[u8; SHA256_BYTES]> {
    let mut hasher = vector_content_hasher(records.len(), dimension, quantization)?;
    let element_bytes = quantization.bytes_per_element();
    let record_bytes = dimension
        .checked_mul(element_bytes)
        .ok_or_else(|| fsvi_v2_config_error("vector_slab", "record byte length overflow"))?;
    let mut encoded = Vec::with_capacity(record_bytes);
    match quantization {
        Quantization::F16 => {
            let mut scratch = Vec::<f16>::with_capacity(dimension);
            for record in records {
                scratch.clear();
                crate::simd::encode_f32_to_f16_extend(&record.embedding, &mut scratch);
                encoded.clear();
                for value in &scratch {
                    encoded.extend_from_slice(&value.to_le_bytes());
                }
                hasher.update(&encoded);
                writer.write_all(&encoded)?;
            }
        }
        Quantization::F32 => {
            for record in records {
                encoded.clear();
                for value in &record.embedding {
                    encoded.extend_from_slice(&value.to_le_bytes());
                }
                hasher.update(&encoded);
                writer.write_all(&encoded)?;
            }
        }
    }
    Ok(hasher.finalize().into())
}

fn vector_content_digest_from_bytes(
    record_count: usize,
    dimension: usize,
    quantization: Quantization,
    vector_bytes: &[u8],
) -> SearchResult<[u8; SHA256_BYTES]> {
    let expected_len = record_count
        .checked_mul(dimension)
        .and_then(|count| count.checked_mul(quantization.bytes_per_element()))
        .ok_or_else(|| fsvi_v2_config_error("vector_slab", "byte length overflow"))?;
    if vector_bytes.len() != expected_len {
        return Err(fsvi_v2_config_error(
            "vector_slab",
            "bytes disagree with the declared shape",
        ));
    }
    let mut hasher = vector_content_hasher(record_count, dimension, quantization)?;
    hasher.update(vector_bytes);
    Ok(hasher.finalize().into())
}

fn write_vector_slab<W: Write>(
    writer: &mut W,
    records: &[PendingRecord],
    quantization: Quantization,
) -> SearchResult<()> {
    match quantization {
        Quantization::F16 => {
            // Encode each record's f32 → f16 via the F16C-dispatched kernel and
            // write the whole record's bytes in one `write_all`, instead of a
            // per-element `from_f32` + 2-byte `write_all` (which was ~38M tiny
            // writes for a 100k×384 index). The on-disk format is LE f16.
            let dim = records.first().map_or(0, |r| r.embedding.len());
            let mut scratch: Vec<f16> = Vec::with_capacity(dim);
            for record in records {
                scratch.clear();
                crate::simd::encode_f32_to_f16_extend(&record.embedding, &mut scratch);
                #[cfg(target_endian = "little")]
                {
                    // SAFETY: `half::f16` is `repr(transparent)` over `u16`; on a
                    // little-endian target the native bytes equal `to_le_bytes`, so
                    // the slab is byte-identical to the per-element path.
                    #[allow(unsafe_code)]
                    let bytes = unsafe {
                        core::slice::from_raw_parts(
                            scratch.as_ptr().cast::<u8>(),
                            scratch.len() * 2,
                        )
                    };
                    writer.write_all(bytes)?;
                }
                #[cfg(not(target_endian = "little"))]
                {
                    for &h in &scratch {
                        writer.write_all(&h.to_le_bytes())?;
                    }
                }
            }
        }
        Quantization::F32 => {
            for record in records {
                for value in &record.embedding {
                    writer.write_all(&value.to_le_bytes())?;
                }
            }
        }
    }
    Ok(())
}

fn align_up(value: u64, alignment: u64) -> SearchResult<u64> {
    if alignment == 0 {
        return Ok(value);
    }
    let add = alignment
        .checked_sub(1)
        .ok_or_else(|| SearchError::InvalidConfig {
            field: "alignment".to_owned(),
            value: alignment.to_string(),
            reason: "alignment underflow".to_owned(),
        })?;
    let padded = value
        .checked_add(add)
        .ok_or_else(|| SearchError::InvalidConfig {
            field: "alignment".to_owned(),
            value: format!("{value}+{add}"),
            reason: "alignment overflow".to_owned(),
        })?;
    Ok((padded / alignment) * alignment)
}

#[cfg(test)]
fn temporary_output_path(path: &Path) -> PathBuf {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let pid = std::process::id();
    let mut os = path.as_os_str().to_os_string();
    os.push(format!(".tmp.{pid}.{now}"));
    PathBuf::from(os)
}

#[cfg(unix)]
pub(crate) fn sync_parent_directory(path: &Path) -> SearchResult<()> {
    // A bare relative filename has an empty parent, not `None`. Its durable
    // directory entry belongs to the current directory just like `./name`.
    let dir = File::open(snapshot_parent_or_current(path))?;
    dir.sync_all()?;
    Ok(())
}

#[cfg(unix)]
fn sync_replaced_entry(path: &Path) -> SearchResult<()> {
    #[cfg(test)]
    wal::append_io_checkpoint(wal::WalAppendIoStage::ReplacementSync)?;
    sync_parent_directory(path)
}

#[cfg(not(unix))]
#[allow(clippy::unnecessary_wraps)]
const fn sync_replaced_entry(_path: &Path) -> SearchResult<()> {
    Ok(())
}

// A regular file at this reserved sibling path is only ours when it contains
// the complete marker. Publish it already initialized and locked so a killed
// process can never strand an ambiguous empty file at the selected name.
const PUBLICATION_LOCK_MARKER: &[u8] = b"FSVI publication lock v1\n";

/// Serializes publication of an FSVI and its repair image at the same destination.
/// Also hold the applicable main-file mapping lock while the operation reads or changes bytes.
#[derive(Debug)]
#[must_use = "retain the guard until publication is complete"]
pub struct FsviPublicationGuard {
    path: PathBuf,
    file: File,
    creator_pid: u32,
}

impl FsviPublicationGuard {
    fn path_for(destination: &Path) -> PathBuf {
        let mut name = destination.as_os_str().to_owned();
        name.push(".publish-lock");
        PathBuf::from(name)
    }

    /// Acquire the per-destination permit without waiting for another publisher.
    ///
    /// # Errors
    /// Returns an error for contention, a foreign marker, or filesystem failure.
    pub fn acquire(destination: &Path) -> SearchResult<Self> {
        Self::try_acquire(destination)?.ok_or_else(|| map_lock_error(destination, "publisher", &fs::TryLockError::WouldBlock))
    }

    /// Acquire the permit or report contention without conflating it with an I/O failure.
    ///
    /// # Errors
    /// Returns an error when the marker cannot be created, identified, or locked.
    pub fn try_acquire(destination: &Path) -> SearchResult<Option<Self>> {
        let path = Self::path_for(&std::path::absolute(destination)?);
        let mut staged = tempfile::NamedTempFile::new_in(snapshot_parent_or_current(&path))?;
        staged.write_all(PUBLICATION_LOCK_MARKER)?;
        staged.as_file().sync_all()?;
        staged
            .as_file()
            .try_lock()
            .map_err(|error| map_lock_error(&path, "publisher", &error))?;
        let file = match staged.persist_noclobber(&path) {
            Ok(file) => file,
            Err(error) if error.error.kind() == std::io::ErrorKind::AlreadyExists => {
                // An earlier publisher may have died. Its kernel lock has
                // expired; validate its marker before ever removing this name.
                let invalid = || {
                    std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        format!("invalid publication lock at {}", path.display()),
                    )
                };
                if !fs::symlink_metadata(&path)?.is_file() {
                    return Err(invalid().into());
                }
                let mut file = open_fsvi_main_file(&path, true)?;
                match file.try_lock() {
                    Ok(()) => {}
                    Err(fs::TryLockError::WouldBlock) => return Ok(None),
                    Err(fs::TryLockError::Error(error)) => return Err(error.into()),
                }
                if !locked_file_is_selected(&file, &path)? {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::WouldBlock,
                        "publication lock changed during admission",
                    )
                    .into());
                }
                let mut marker = [0; PUBLICATION_LOCK_MARKER.len()];
                if file.metadata()?.len() != marker.len() as u64 {
                    return Err(invalid().into());
                }
                file.read_exact(&mut marker)?;
                if marker != PUBLICATION_LOCK_MARKER {
                    return Err(invalid().into());
                }
                file
            }
            Err(error) => return Err(error.error.into()),
        };
        Ok(Some(Self {
            path,
            file,
            creator_pid: std::process::id(),
        }))
    }
}

impl Drop for FsviPublicationGuard {
    fn drop(&mut self) {
        if self.creator_pid == std::process::id() {
            // Unlink while still locked. Anyone who opened this inode before
            // unlink must verify that it is still selected after locking it.
            if matches!(locked_file_is_selected(&self.file, &self.path), Ok(true)) {
                if let Err(error) = fs::remove_file(&self.path) {
                    tracing::warn!(path = %self.path.display(), %error, "publication lock cleanup failed");
                }
            }
            let _ = self.file.unlock();
        }
    }
}

struct PublicationIncumbent {
    main: FsviMapLock,
    _publication: FsviPublicationGuard,
}

impl PublicationIncumbent {
    fn file(&self) -> &File {
        self.main.file()
    }
}

fn publish_staged_main(
    mut staged: tempfile::TempPath,
    destination: &Path,
    incumbent: Option<&PublicationIncumbent>,
    remove_on_failure: bool,
) -> std::io::Result<()> {
    staged.disable_cleanup(!remove_on_failure);
    if let Some(incumbent) = incumbent {
        if !locked_file_is_selected(incumbent.file(), destination)? {
            return Err(std::io::Error::new(
                std::io::ErrorKind::WouldBlock,
                "publication destination changed before installation",
            ));
        }
        invalidate_durability_sidecar(destination).map_err(std::io::Error::other)?;
        replace_with_staged(staged, destination, remove_on_failure)
    } else {
        // A missing main can still have a recoverable FEC. No creator owns
        // that orphan, or the FEC of a racing winner, until no-clobber wins.
        let fec = durability_sidecar_path(destination);
        match fs::symlink_metadata(&fec) {
            Ok(_) => return Err(std::io::Error::new(std::io::ErrorKind::AlreadyExists,
                format!("orphan repair sidecar {}; recover or remove it before creating an index", fec.display()))),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(error),
        }
        #[cfg(unix)]
        sync_parent_directory(destination).map_err(std::io::Error::other)?;
        // A creator that observed an absent destination cannot overwrite a
        // generation that appeared while it was staging or checking sidecars.
        staged
            .persist_noclobber(destination)
            .map_err(|error| error.error)
    }
}

/// Atomically replace `destination` with the fully written file at `staged`.
///
/// This renames with `std::fs::rename`, not tempfile's `persist`. On Windows
/// std renames with POSIX semantics, which replaces a destination that a
/// reader holds open, locked and memory-mapped; that mapping keeps reading
/// the old bytes, as on Unix. `persist` uses `MoveFileExW`, which Windows
/// refuses with "Access is denied" while any handle to the destination is
/// open, so any process holding an index made every install over it fail.
/// `TempPath::keep` first clears the temporary attribute tempfile sets on
/// Windows, as `persist` does. If the rename fails, the staged file is
/// removed when `remove_on_failure` is set (as dropping a tempfile would),
/// and otherwise left for the caller.
pub(crate) fn replace_with_staged(
    staged: tempfile::TempPath,
    destination: &Path,
    remove_on_failure: bool,
) -> std::io::Result<()> {
    let staged = match staged.keep() {
        Ok(staged) => staged,
        Err(tempfile::PathPersistError { error, mut path }) => {
            path.disable_cleanup(!remove_on_failure);
            return Err(error);
        }
    };
    if let Err(error) = fs::rename(&staged, destination) {
        if remove_on_failure {
            let _ = fs::remove_file(&staged);
        }
        return Err(error);
    }
    Ok(())
}

fn durability_sidecar_path(path: &Path) -> PathBuf {
    let mut sidecar = path.as_os_str().to_owned();
    sidecar.push(".fec");
    PathBuf::from(sidecar)
}

/// Invalidate the previous repair image before changing any main bytes.
/// A failed unlink or barrier leaves the selected generation untouched. Also
/// stabilize an observed absence: an earlier failed barrier could otherwise
/// make the old FEC reappear beside the new generation after power loss.
fn invalidate_durability_sidecar(path: &Path) -> SearchResult<()> {
    match fs::remove_file(durability_sidecar_path(path)) {
        Ok(()) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(error.into()),
    }
    #[cfg(unix)]
    sync_parent_directory(path)?;
    Ok(())
}

fn map_lock_error(
    path: &Path,
    requested_access: &str,
    error: &dyn std::fmt::Display,
) -> SearchError {
    SearchError::InvalidConfig {
        field: "fsvi.map_lock".to_owned(),
        value: path.display().to_string(),
        reason: format!(
            "cannot acquire {requested_access} lock before mapping this FSVI: {error}; drop live readers/writers before retrying"
        ),
    }
}

fn f16_destination_allocation_error(dimension: usize) -> SearchError {
    SearchError::InvalidConfig {
        field: "vectors.f16_destination".to_owned(),
        value: dimension.to_string(),
        reason: "destination allocation failed".to_owned(),
    }
}

fn reserve_f16_destination(destination: &mut Vec<f16>, dimension: usize) -> SearchResult<()> {
    #[cfg(test)]
    if take_f16_destination_reservation_failure() {
        return Err(f16_destination_allocation_error(dimension));
    }
    destination
        .try_reserve_exact(dimension)
        .map_err(|_| f16_destination_allocation_error(dimension))
}

fn index_corrupted(path: &Path, detail: impl Into<String>) -> SearchError {
    SearchError::IndexCorrupted {
        path: path.to_path_buf(),
        detail: detail.into(),
    }
}

fn crc32(data: &[u8]) -> u32 {
    let mut hasher = Crc32::new();
    hasher.update(data);
    hasher.finalize()
}

pub(crate) fn fnv1a_hash(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0100_0000_01b3_u64);
    }
    hash
}

/// Whether a vector can contribute retrieval signal: every component is
/// finite and the squared norm is non-zero and finite. An all-zero vector
/// scores 0.0 against everything, so ranking it is arbitrary tie-breaking;
/// a norm that overflows to infinity poisons downstream scores.
pub(crate) fn vector_signal_usable(vector: &[f32]) -> bool {
    vector_components_usable(vector.iter().copied())
}

fn validate_stored_embedding(embedding: &[f32], quantization: Quantization) -> SearchResult<()> {
    if embedding.iter().any(|value| !value.is_finite()) {
        return Err(SearchError::InvalidConfig {
            field: "embedding".to_owned(),
            value: "<contains non-finite values>".to_owned(),
            reason: "all embedding values must be finite".to_owned(),
        });
    }
    if !vector_signal_usable(embedding) {
        return Err(SearchError::InvalidConfig {
            field: "embedding".to_owned(),
            value: "<zero-norm vector>".to_owned(),
            reason: "embedding norm must be non-zero and finite; a zero vector can never match any query".to_owned(),
        });
    }
    if quantization == Quantization::F16
        && !vector_components_usable(embedding.iter().map(|&value| f16::from_f32(value).to_f32()))
    {
        return Err(SearchError::InvalidConfig {
            field: "embedding".to_owned(),
            value: "<unusable after F16 quantization>".to_owned(),
            reason: "F16 encoding must retain finite components and a non-zero norm".to_owned(),
        });
    }
    Ok(())
}

fn validate_record_id(doc_id: &str) -> SearchResult<()> {
    if doc_id.len() > usize::from(u16::MAX) {
        return Err(SearchError::InvalidConfig {
            field: "doc_id".to_owned(),
            value: doc_id.to_owned(),
            reason: "doc_id byte length must fit in u16".to_owned(),
        });
    }
    Ok(())
}

fn vector_components_usable(vector: impl Iterator<Item = f32>) -> bool {
    let mut norm_sq = 0.0f32;
    for value in vector {
        if !value.is_finite() {
            return false;
        }
        norm_sq += value * value;
    }
    norm_sq > 0.0 && norm_sq.is_finite()
}

const fn is_tombstoned_flags(flags: u16) -> bool {
    flags & RECORD_FLAG_TOMBSTONE != 0
}

/// Successor in the wrapping compaction-generation sequence.
///
/// Zero is reserved for legacy/identity-v2 writers, so the wrap skips it. A
/// WAL sidecar binds to main generation `G` iff its own tag equals
/// `next_generation(G)`; a replacement built with
/// `next_generation(destination)` therefore atomically invalidates the
/// destination's sidecar at install time.
#[must_use]
pub const fn next_generation(current: u8) -> u8 {
    if current == 255 { 1 } else { current + 1 }
}

/// Successor in the wrapping publication-nonce sequence (bd-miio8).
///
/// Zero is reserved for legacy/single-tier files, so the wrap skips it.
/// Choosing the successor of the destination pair's current nonce guarantees
/// successive multi-tier publications never share an identity, which is what
/// makes a crash between per-tier installs detectable at open time.
#[must_use]
pub const fn next_publication_nonce(current: u16) -> u16 {
    if current == u16::MAX { 1 } else { current + 1 }
}

/// Self-removing temporary fixture paths for this crate's unit tests
/// (bd-hsffx).
///
/// Every fixture lives in its own private [`tempfile::TempDir`], so the
/// directory and everything a test writes into it (`.wal` siblings, sidecars,
/// staging and replacement files) is removed when the guard drops — including
/// when the test panics.
#[cfg(test)]
mod test_fixtures {
    use std::ops::Deref;
    use std::path::{Path, PathBuf};

    /// A fresh private directory named `frankensearch-index-<name>-XXXXXX`.
    pub fn temp_fixture_dir(name: &str) -> tempfile::TempDir {
        tempfile::Builder::new()
            .prefix(&format!("frankensearch-index-{name}-"))
            .tempdir()
            .expect("create private temporary fixture directory")
    }

    /// A not-yet-existing `file_name` inside its own private temporary
    /// directory. Derefs to [`Path`], so `&fixture` goes wherever a `&Path`
    /// is expected; bind it to a local that outlives every use of the path.
    #[derive(Debug)]
    pub struct TempFixturePath {
        path: PathBuf,
        _directory: tempfile::TempDir,
    }

    impl TempFixturePath {
        pub fn new(name: &str, file_name: &str) -> Self {
            let directory = temp_fixture_dir(name);
            Self {
                path: directory.path().join(file_name),
                _directory: directory,
            }
        }
    }

    impl Deref for TempFixturePath {
        type Target = Path;

        fn deref(&self) -> &Path {
            &self.path
        }
    }

    impl AsRef<Path> for TempFixturePath {
        fn as_ref(&self) -> &Path {
            &self.path
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_index_path(name: &str) -> test_fixtures::TempFixturePath {
        test_fixtures::TempFixturePath::new(name, "index.fsvi")
    }

    #[test]
    fn buffered_index_writers_publish_to_their_original_directory() {
        use frankensearch_core::TwoTierConfig;

        const CHILD: &str = "FRANKENSEARCH_TEST_BUFFERED_WRITER_CWD";
        if std::env::var_os(CHILD).is_none() {
            let root = tempfile::tempdir().expect("temporary root");
            let original = root.path().join("original");
            let other = root.path().join("other");
            std::fs::create_dir(&original).unwrap();
            std::fs::create_dir(&other).unwrap();
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "tests::buffered_index_writers_publish_to_their_original_directory",
                ])
                .env(CHILD, &other)
                .current_dir(&original)
                .status()
                .unwrap();
            assert!(status.success());
            let legacy = VectorIndex::open_read_only(&original.join("legacy.fsvi")).unwrap();
            assert_eq!(legacy.doc_id_at(0).unwrap(), "legacy-doc");
            let binding = fsvi_v2_binding("model", 2, Quantization::F16, 1, 1);
            let admitted = VectorIndex::open_admitted_v2(&original.join("bound.fsvi"), &binding)
                .expect("identity-bound output remains in the original directory");
            assert_eq!(admitted.doc_id_at(0).unwrap(), "bound-doc");
            let tiers =
                TwoTierIndex::open(&original.join("tiers"), TwoTierConfig::default()).unwrap();
            assert_eq!(tiers.doc_count(), 1);
            assert_eq!(tiers.quality_dimension(), Some(2));
            assert!(std::fs::read_dir(other).unwrap().next().is_none());
            return;
        }

        let mut legacy = VectorIndex::create(Path::new("legacy.fsvi"), "model", 2).unwrap();
        let binding = fsvi_v2_binding("model", 2, Quantization::F16, 1, 1);
        let mut bound = VectorIndex::create_v2(Path::new("bound.fsvi"), binding).unwrap();
        let mut tiers = TwoTierIndex::create(Path::new("tiers"), TwoTierConfig::default()).unwrap();
        std::env::set_current_dir(std::env::var_os(CHILD).unwrap()).unwrap();
        legacy.write_record("legacy-doc", &[1.0, 0.0]).unwrap();
        bound.write_record("bound-doc", &[0.0, 1.0]).unwrap();
        tiers.add_fast_record("both", &[1.0, 0.0]).unwrap();
        tiers.add_quality_record("both", &[0.0, 1.0]).unwrap();
        legacy.finish().unwrap();
        bound.finish().unwrap();
        tiers.finish().unwrap();
    }

    #[test]
    fn mapped_writers_keep_wal_and_compaction_in_the_locked_directory() {
        const CHILD: &str = "FRANKENSEARCH_TEST_MAPPED_WRITER_CWD";
        if let Some(other) = std::env::var_os(CHILD) {
            let mut single = VectorIndex::try_open_writer(Path::new("single.fsvi"))
                .unwrap()
                .expect("uncontended writer");
            let mut group =
                VectorIndex::open_writers([Path::new("a.fsvi"), Path::new("b.fsvi")]).unwrap();
            std::env::set_current_dir(other).unwrap();
            single.append("single-append", &[1.0, 0.0]).unwrap();
            for writer in &mut group {
                writer.append("group-append", &[0.0, 1.0]).unwrap();
            }
            group[0].compact().unwrap();
            return;
        }

        let root = tempfile::tempdir().unwrap();
        let original = root.path().join("original");
        let other = root.path().join("other");
        for dir in [&original, &other] {
            std::fs::create_dir(dir).unwrap();
            for name in ["single.fsvi", "a.fsvi", "b.fsvi"] {
                let mut seed = VectorIndex::create(&dir.join(name), "model", 2).unwrap();
                seed.write_record("seed", &[1.0, 0.0]).unwrap();
                seed.finish().unwrap();
            }
        }
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "tests::mapped_writers_keep_wal_and_compaction_in_the_locked_directory",
            ])
            .env(CHILD, &other)
            .current_dir(&original)
            .status()
            .unwrap();
        assert!(status.success());
        for (name, appended) in [
            ("single.fsvi", "single-append"),
            ("a.fsvi", "group-append"),
            ("b.fsvi", "group-append"),
        ] {
            let intended = VectorIndex::open_read_only(&original.join(name)).unwrap();
            assert!(intended.live_doc_ids().unwrap().contains(appended));
            let untouched = VectorIndex::open_read_only(&other.join(name)).unwrap();
            assert_eq!(untouched.live_doc_ids().unwrap().len(), 1);
            assert_eq!(untouched.doc_id_at(0).unwrap(), "seed");
            assert!(!wal_path_for(&other.join(name)).exists());
        }
    }

    fn sample_vector(base: f32, dim: usize) -> Vec<f32> {
        vec![base; dim]
    }

    fn fsvi_v2_binding(
        model_id: &str,
        dimension: u32,
        quantization: Quantization,
        sequence: u64,
        nonce_byte: u8,
    ) -> FsviV2IdentityBinding {
        let mut identity =
            frankensearch_core::generation::EmbeddingIdentityBundleV1::explicit_test_model(
                model_id, dimension,
            );
        identity.storage.format = "fsvi-v2".to_owned();
        identity.storage.quantization = match quantization {
            Quantization::F32 => QuantizationFormat::F32,
            Quantization::F16 => QuantizationFormat::F16,
        };
        identity.storage.endianness = "little-endian".to_owned();
        let generation = ArtifactGenerationIdentityV1::new(sequence, [nonce_byte; 16])
            .expect("valid test generation");
        FsviV2IdentityBinding::new(
            generation,
            identity.freeze().expect("valid frozen test identity"),
        )
        .expect("valid FSVI v2 binding")
    }

    fn semantic_fsvi_v2_binding(
        model_id: &str,
        dimension: u32,
        sequence: u64,
        nonce_byte: u8,
    ) -> FsviV2IdentityBinding {
        let mut identity =
            frankensearch_core::generation::EmbeddingIdentityBundleV1::explicit_test_model(
                model_id, dimension,
            );
        identity.space.kind = EmbeddingSpaceKindV1::Semantic;
        identity.space.hash_control = None;
        identity.space.artifact_manifest_fingerprint = "1".repeat(64);
        identity.space.artifacts = vec![
            EmbeddingArtifactIdentityV1 {
                role: "weights".to_owned(),
                sha256: "2".repeat(64),
                size: 20,
            },
            EmbeddingArtifactIdentityV1 {
                role: "tokenizer".to_owned(),
                sha256: "3".repeat(64),
                size: 10,
            },
        ];
        identity.space.tokenizer_fingerprint = "3".repeat(64);
        identity.space.vocabulary_fingerprint = "4".repeat(64);
        identity.space.model_config_fingerprint = "5".repeat(64);
        identity.producer.space_fingerprint = identity.space.fingerprint();
        identity.storage.format = "fsvi-v2".to_owned();
        identity.storage.quantization = QuantizationFormat::F16;
        identity.storage.endianness = "little-endian".to_owned();
        let generation = ArtifactGenerationIdentityV1::new(sequence, [nonce_byte; 16])
            .expect("valid semantic test generation");
        FsviV2IdentityBinding::new(
            generation,
            identity.freeze().expect("valid semantic test identity"),
        )
        .expect("valid semantic FSVI v2 binding")
    }

    fn fsvi_v2_binding_with_input_variant(
        model_id: &str,
        dimension: u32,
        sequence: u64,
        nonce_byte: u8,
        chunking: &str,
    ) -> FsviV2IdentityBinding {
        let mut identity =
            frankensearch_core::generation::EmbeddingIdentityBundleV1::explicit_test_model(
                model_id, dimension,
            );
        identity.input.chunking = chunking.to_owned();
        identity.space.input_contract_fingerprint = identity.input.fingerprint();
        identity.producer.space_fingerprint = identity.space.fingerprint();
        identity.storage.format = "fsvi-v2".to_owned();
        identity.storage.quantization = QuantizationFormat::F16;
        identity.storage.endianness = "little-endian".to_owned();
        FsviV2IdentityBinding::new(
            ArtifactGenerationIdentityV1::new(sequence, [nonce_byte; 16])
                .expect("valid variant generation"),
            identity.freeze().expect("valid variant frozen identity"),
        )
        .expect("valid variant FSVI v2 binding")
    }

    fn refresh_v2_header_crc(bytes: &mut [u8]) {
        let header_size = usize::try_from(u32::from_le_bytes(
            bytes[6..10].try_into().expect("header-size field"),
        ))
        .expect("header size fits usize");
        let crc_offset = header_size.checked_sub(4).expect("CRC offset");
        let crc = crc32(&bytes[..crc_offset]);
        bytes[crc_offset..header_size].copy_from_slice(&crc.to_le_bytes());
    }

    fn assert_inspection_corrupted(path: &Path) {
        assert!(
            matches!(
                VectorIndex::inspect(path),
                Err(SearchError::IndexCorrupted { .. })
            ),
            "expected typed inspection to reject corrupted bytes at {}",
            path.display()
        );
    }

    fn admit_owned_v2_fixture(
        path: &Path,
        binding: &FsviV2IdentityBinding,
    ) -> Result<ValidatedFsviBytes, FsviAdmissionError> {
        let bytes = fs::read(path).map_err(SearchError::Io)?;
        ValidatedFsviBytes::from_arc(Arc::<[u8]>::from(bytes), binding)
    }

    fn assert_owned_admission_corrupted(path: &Path, binding: &FsviV2IdentityBinding) {
        assert!(
            matches!(
                admit_owned_v2_fixture(path, binding),
                Err(FsviAdmissionError::Index(
                    SearchError::IndexCorrupted { .. }
                ))
            ),
            "expected admitted open to reject corrupted bytes at {}",
            path.display()
        );
    }

    fn assert_snapshot_rejection<T: std::fmt::Debug>(
        result: Result<T, FsviAdmissionError>,
        expected_reason: FsviSnapshotRejectionReason,
    ) {
        match result {
            Err(FsviAdmissionError::SnapshotRejected(rejected)) => {
                assert_eq!(rejected.reason, expected_reason);
                assert!(!rejected.detail.is_empty());
            }
            other => panic!("expected snapshot rejection {expected_reason:?}, observed {other:?}"),
        }
    }

    fn directory_entry_names(path: &Path) -> Vec<std::ffi::OsString> {
        let mut names: Vec<_> = fs::read_dir(path)
            .expect("read private fixture directory")
            .map(|entry| entry.expect("read fixture entry").file_name())
            .collect();
        names.sort_unstable();
        names
    }

    fn write_v2_fixture(
        name: &str,
        binding: FsviV2IdentityBinding,
    ) -> (test_fixtures::TempFixturePath, FsviV2IdentityBinding) {
        let path = temp_index_path(name);
        let expected = binding.clone();
        let mut writer = VectorIndex::create_v2(&path, binding).expect("create v2 writer");
        writer
            .write_record("doc-beta", &[0.0, 1.0, 0.0, 0.0])
            .expect("write beta");
        writer
            .write_record("doc-alpha", &[1.0, 0.0, 0.0, 0.0])
            .expect("write alpha");
        writer.finish().expect("finish v2 fixture");
        (path, expected)
    }

    #[test]
    fn validated_fsvi_bytes_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}

        assert_send_sync::<ValidatedFsviBytes>();
    }

    #[test]
    fn retained_fsvi_ranges_keep_child_witnesses_offsets_and_rebind_bytes() {
        for precision in [Quantization::F16, Quantization::F32] {
            let (path, binding) = write_v2_fixture(
                "retained-range",
                fsvi_v2_binding("retained-range", 4, precision, 51, 0x51),
            );
            let child: Arc<[u8]> = fs::read(&path).unwrap().into();
            let standalone = ValidatedFsviBytes::from_arc(Arc::clone(&child), &binding).unwrap();
            let mut container = vec![0x92; 3];
            container.extend_from_slice(&child);
            container.extend_from_slice(&[0x37; 11]);
            let container: Arc<[u8]> = container.into();
            let range = 3..3 + child.len();
            let owner =
                ValidatedFsviBytes::from_arc_range(Arc::clone(&container), range.clone(), &binding)
                    .unwrap();
            assert_eq!(owner.witness(), standalone.witness());
            assert_eq!(owner.owned_byte_len(), child.len());
            assert_eq!(
                owner.image_bytes().as_ptr(),
                container[range.clone()].as_ptr()
            );
            assert!(owner.owner_and_search_share_allocation());
            assert!(owner.exported_image.get().is_none());
            for physical in 0..owner.record_count() {
                assert_eq!(
                    owner.doc_id_at(physical).unwrap(),
                    standalone.doc_id_at(physical).unwrap()
                );
                assert_eq!(
                    owner.vector_at_f32(physical).unwrap(),
                    standalone.vector_at_f32(physical).unwrap()
                );
            }
            assert_eq!(
                owner.search_top_k(&[1.0, 0.0, 0.0, 0.0], 1, None).unwrap(),
                standalone
                    .search_top_k(&[1.0, 0.0, 0.0, 0.0], 1, None)
                    .unwrap()
            );

            // Rebasing a child must copy its image, never the aggregate framing
            // or another tier. It also must not materialize the export cache.
            let next = ArtifactGenerationIdentityV1::new(52, [0x52; 16]).unwrap();
            let rebound = owner
                .rebind_generation(&frankensearch_core::Cx::for_testing(), next, child.len())
                .unwrap();
            assert_eq!(rebound.owned_byte_len(), child.len());
            assert_eq!(
                &rebound.owned_bytes()[owner.identity_v2().header_size..],
                &child[owner.identity_v2().header_size..]
            );
            assert!(owner.exported_image.get().is_none());

            for invalid in [
                range.end..range.start,
                range.start..usize::MAX,
                range.start..range.end - 1,
                range.start..range.end + 1,
                0..range.end,
            ] {
                assert!(
                    ValidatedFsviBytes::from_arc_range(Arc::clone(&container), invalid, &binding,)
                        .is_err()
                );
            }
            let mut corrupted = container.to_vec();
            corrupted[range.end - 1] ^= 0x80;
            assert!(ValidatedFsviBytes::from_arc_range(corrupted.into(), range, &binding).is_err());
        }
    }

    #[test]
    fn generation_rebind_preserves_exact_rows_precision_and_tombstones() {
        for precision in [Quantization::F16, Quantization::F32] {
            let binding = fsvi_v2_binding("retained-recovery", 4, precision, 51, 0x51);
            let path = temp_index_path("generation-rebind-rows");
            let mut writer = VectorIndex::create_v2(&path, binding.clone())
                .expect("writer")
                .with_publication_nonce(0xabc1);
            writer
                .write_record("live", &[0.125, -0.75, 0.0, 1.0])
                .expect("live row");
            if precision == Quantization::F16 {
                writer.write_legacy_f16_zero_fixture("underflow");
            } else {
                writer
                    .write_record("underflow", &[1.0e-9, 0.0, 0.0, 0.0])
                    .expect("tiny nonzero F32 row");
            }
            writer
                .write_tombstone_record("deleted", &[0.0, 0.5, 0.0, 0.0])
                .expect("retained tombstone");
            writer.finish().expect("finish");
            let source = admit_owned_v2_fixture(&path, &binding).expect("source owner");
            let old_bytes = source.owned_bytes();
            let old_witness = source.witness().clone();
            let generation = ArtifactGenerationIdentityV1::new(1_u64 << 40, [0x52; 16])
                .expect("full-width successor generation");
            let rebound = source
                .rebind_generation(&asupersync::Cx::for_testing(), generation, old_bytes.len())
                .expect("header-only generation rebind");
            let new_bytes = rebound.owned_bytes();
            assert_eq!(rebound.witness().generation, generation);
            assert_eq!(rebound.quantization(), precision);
            assert_eq!(rebound.metadata().publication_nonce, 0xabc1);
            assert_eq!(
                (
                    rebound.record_count(),
                    rebound.live_count(),
                    rebound.tombstone_count()
                ),
                (3, 2, 1)
            );
            assert_eq!(
                rebound.identity_binding().frozen_identity(),
                binding.frozen_identity()
            );
            assert_eq!(
                rebound.identity_v2().header_size,
                source.identity_v2().header_size
            );
            assert_eq!(
                &new_bytes[rebound.identity_v2().header_size..],
                &old_bytes[source.identity_v2().header_size..],
                "physical rows and vectors must be byte-for-byte identical",
            );
            assert_eq!(
                rebound.witness().vector_content_digest,
                old_witness.vector_content_digest
            );
            assert_eq!(
                rebound.witness().ordered_live_docset_digest,
                old_witness.ordered_live_docset_digest
            );
            assert_ne!(
                rebound.witness().whole_image_sha256,
                old_witness.whole_image_sha256
            );
            assert!(!rebound.published_wal_absent());
            assert!(
                rebound
                    .find_live_row_by_doc_id("deleted")
                    .expect("lookup")
                    .is_none()
            );
            let tiny = rebound
                .find_live_row_by_doc_id("underflow")
                .expect("underflow lookup")
                .expect("retained underflow row");
            if precision == Quantization::F16 {
                assert!(tiny.vector_bytes().iter().all(|byte| *byte == 0));
            }
            assert!(ValidatedFsviBytes::from_arc(Arc::clone(&new_bytes), &binding).is_err());
            assert_eq!(source.witness(), &old_witness);
            assert_eq!(
                fs::read(&path).expect("unchanged source file"),
                old_bytes.as_ref()
            );
            assert_eq!(
                source
                    .search_top_k(&[1.0, 0.0, 0.0, 0.0], 3, None)
                    .expect("source search"),
                rebound
                    .search_top_k(&[1.0, 0.0, 0.0, 0.0], 3, None)
                    .expect("rebound search"),
            );
        }
    }

    #[test]
    fn generation_rebind_rejects_stale_budget_and_cancellation_without_changing_source() {
        let (path, binding) = write_v2_fixture(
            "generation-rebind-refusals",
            fsvi_v2_binding("rebind-refusals", 4, Quantization::F32, 60, 0x60),
        );
        let source = admit_owned_v2_fixture(&path, &binding).expect("owner");
        let before = source.owned_bytes();
        let cx = asupersync::Cx::for_testing();
        for sequence in [0, 59, 60] {
            assert!(matches!(
                source.rebind_generation(
                    &cx,
                    ArtifactGenerationIdentityV1::new(sequence, [0x61; 16]).expect("generation"),
                    usize::MAX,
                ),
                Err(SearchError::InvalidConfig { field, .. })
                    if field == "fsvi_v2.rebind_generation.generation"
            ));
        }
        let next = ArtifactGenerationIdentityV1::new(61, [0x61; 16]).expect("next generation");
        assert!(matches!(
            source.rebind_generation(&cx, next, before.len() - 1),
            Err(SearchError::InvalidConfig { field, .. })
                if field == "fsvi_v2.rebind_generation.max_image_bytes"
        ));
        let mut invalid = next;
        invalid.nonce = [0; 16];
        assert!(source.rebind_generation(&cx, invalid, usize::MAX).is_err());
        cx.set_cancel_requested(true);
        assert!(matches!(
            source.rebind_generation(&cx, next, usize::MAX),
            Err(SearchError::Cancelled { .. })
        ));
        assert!(Arc::ptr_eq(&before, &source.owned_bytes()));
        assert_eq!(fs::read(&path).expect("retained source"), before.as_ref());
    }

    #[test]
    fn generation_rebind_supports_empty_images_and_shared_bytes_are_immutable() {
        let path = temp_index_path("generation-rebind-empty");
        let binding = fsvi_v2_binding("rebind-empty", 4, Quantization::F16, 70, 0x70);
        VectorIndex::create_v2(&path, binding.clone())
            .expect("empty writer")
            .finish()
            .expect("empty image");
        let source = admit_owned_v2_fixture(&path, &binding).expect("empty owner");
        let mut shared = source.owned_bytes();
        assert!(Arc::ptr_eq(&shared, &source.owned_bytes()));
        let rebound = source
            .rebind_generation(
                &asupersync::Cx::for_testing(),
                ArtifactGenerationIdentityV1::new(71, [0x71; 16]).expect("new generation"),
                shared.len(),
            )
            .expect("empty rebind");
        assert_eq!(
            (
                rebound.record_count(),
                rebound.live_count(),
                rebound.tombstone_count()
            ),
            (0, 0, 0)
        );
        Arc::make_mut(&mut shared)[0] ^= 0x80;
        assert_ne!(shared[0], source.owned_bytes()[0]);
        assert!(
            source
                .search_top_k(&[1.0, 0.0, 0.0, 0.0], 1, None)
                .expect("source search")
                .is_empty()
        );
        assert!(!rebound.published_wal_absent());
    }

    #[test]
    fn generation_deletions_preserve_exact_vectors_and_physical_rows() {
        for precision in [Quantization::F16, Quantization::F32] {
            let binding = fsvi_v2_binding("retained-deletion", 4, precision, 81, 0x81);
            let path = temp_index_path("generation-deletion-rows");
            let mut writer = VectorIndex::create_v2(&path, binding.clone())
                .expect("writer")
                .with_publication_nonce(0xabc2);
            writer
                .write_record("live", &[0.125, -0.75, 0.0, 1.0])
                .expect("live row");
            writer
                .write_record("remove", &[1.0, 0.0, 0.0, 0.0])
                .expect("deleted winner");
            if precision == Quantization::F16 {
                writer.write_legacy_f16_zero_fixture("underflow");
            } else {
                writer
                    .write_record("underflow", &[1.0e-9, 0.0, 0.0, 0.0])
                    .expect("tiny nonzero F32 row");
            }
            writer
                .write_tombstone_record("already-dead", &[0.0, 0.5, 0.0, 0.0])
                .expect("retained tombstone");
            writer.finish().expect("finish");
            let original = fs::read(&path).expect("source image");
            let mut container = vec![0x92; 3];
            container.extend_from_slice(&original);
            container.extend_from_slice(&[0x37; 11]);
            let container: Arc<[u8]> = container.into();
            let source = ValidatedFsviBytes::from_arc_range(
                Arc::clone(&container),
                3..3 + original.len(),
                &binding,
            )
            .expect("retained child owner");
            let old_witness = source.witness().clone();
            let deleted = BTreeSet::from([
                "remove".to_owned(),
                "already-dead".to_owned(),
                "missing".to_owned(),
            ]);
            let generation = ArtifactGenerationIdentityV1::new(1_u64 << 40, [0x82; 16])
                .expect("full-width successor");
            let rebound = source
                .rebind_generation_with_deletions(
                    &asupersync::Cx::for_testing(),
                    generation,
                    &deleted,
                    original.len(),
                )
                .expect("retained deletion");
            assert_eq!(
                (
                    rebound.record_count(),
                    rebound.live_count(),
                    rebound.tombstone_count()
                ),
                (4, 2, 2)
            );
            assert_eq!(rebound.witness().generation, generation);
            assert_eq!(rebound.metadata().publication_nonce, 0xabc2);
            assert_eq!(rebound.quantization(), precision);
            assert_eq!(
                rebound.identity_binding().frozen_identity(),
                binding.frozen_identity()
            );
            assert_eq!(
                rebound.witness().vector_content_digest,
                old_witness.vector_content_digest
            );
            assert_ne!(
                rebound.witness().ordered_live_docset_digest,
                old_witness.ordered_live_docset_digest
            );
            let header = source.identity_v2().header_size;
            for physical in 0..source.record_count() {
                let old_row = source.row(physical).expect("old row");
                let new_row = rebound.row(physical).expect("new row");
                assert_eq!(new_row.physical_index(), old_row.physical_index());
                assert_eq!(new_row.doc_id(), old_row.doc_id());
                assert_eq!(new_row.vector_bytes(), old_row.vector_bytes());
                assert_eq!(
                    new_row.flags(),
                    if old_row.doc_id() == "remove" {
                        FsviRecordFlags::TOMBSTONE
                    } else {
                        old_row.flags()
                    }
                );
                let record = header + physical * RECORD_SIZE_BYTES;
                assert_eq!(
                    &rebound.image_bytes()[record..record + 14],
                    &original[record..record + 14]
                );
            }
            let strings = header + source.record_count() * RECORD_SIZE_BYTES;
            assert_eq!(
                &rebound.image_bytes()[strings..],
                &original[strings..],
                "strings, alignment padding and the full vector slab stay exact"
            );
            assert!(
                rebound
                    .find_live_row_by_doc_id("remove")
                    .expect("removed lookup")
                    .is_none()
            );
            assert!(
                source
                    .find_live_row_by_doc_id("remove")
                    .expect("old lookup")
                    .is_some()
            );
            let tiny = rebound
                .find_live_row_by_doc_id("underflow")
                .expect("tiny lookup")
                .expect("surviving row");
            if precision == Quantization::F16 {
                assert!(tiny.vector_bytes().iter().all(|byte| *byte == 0));
            }
            let query = [1.0, 0.0, 0.0, 0.0];
            let before = source.search_top_k(&query, 4, None).expect("old search");
            assert_eq!(before[0].doc_id, "remove");
            let after = rebound.search_top_k(&query, 4, None).expect("new search");
            assert_eq!(after[0].doc_id, "live");
            for hit in &after {
                assert!(!deleted.contains(hit.doc_id.as_str()));
                let prior = before.iter().find(|old| old.doc_id == hit.doc_id).unwrap();
                assert_eq!(hit.score.to_bits(), prior.score.to_bits());
            }
            let admitted =
                ValidatedFsviBytes::from_arc(rebound.owned_bytes(), rebound.identity_binding())
                    .expect("typed readmission");
            assert_eq!(admitted.witness(), rebound.witness());
            assert!(!rebound.published_wal_absent());
            assert!(source.exported_image.get().is_none());
            assert_eq!(source.witness(), &old_witness);
            assert_eq!(&container[3..3 + original.len()], original.as_slice());
            assert_eq!(fs::read(&path).expect("source file"), original);
        }
    }

    #[test]
    fn generation_deletions_handle_noops_empty_cohorts_and_repeat_deletions() {
        let (path, binding) = write_v2_fixture(
            "generation-deletion-noops",
            fsvi_v2_binding("deletion-noops", 4, Quantization::F16, 90, 0x90),
        );
        let source = admit_owned_v2_fixture(&path, &binding).expect("owner");
        let cx = asupersync::Cx::for_testing();
        let next = ArtifactGenerationIdentityV1::new(91, [0x91; 16]).unwrap();
        let ordinary = source.rebind_generation(&cx, next, usize::MAX).unwrap();
        for deleted in [BTreeSet::new(), BTreeSet::from(["missing".to_owned()])] {
            let no_op = source
                .rebind_generation_with_deletions(&cx, next, &deleted, usize::MAX)
                .expect("no-op deletion");
            assert_eq!(no_op.owned_bytes(), ordinary.owned_bytes());
        }
        let all = BTreeSet::from(["doc-alpha".to_owned(), "doc-beta".to_owned()]);
        let deleted = source
            .rebind_generation_with_deletions(&cx, next, &all, usize::MAX)
            .expect("all documents deleted");
        assert_eq!((deleted.live_count(), deleted.tombstone_count()), (0, 2));
        assert!(
            deleted
                .search_top_k(&[1.0, 0.0, 0.0, 0.0], 2, None)
                .unwrap()
                .is_empty()
        );
        let repeated = deleted
            .rebind_generation_with_deletions(
                &cx,
                ArtifactGenerationIdentityV1::new(92, [0x92; 16]).unwrap(),
                &all,
                usize::MAX,
            )
            .expect("already-dead IDs remain dead");
        assert_eq!((repeated.live_count(), repeated.tombstone_count()), (0, 2));
        assert_eq!(
            repeated.witness().ordered_live_docset_digest,
            deleted.witness().ordered_live_docset_digest
        );
        assert_eq!(
            &repeated.image_bytes()[repeated.identity_v2().header_size..],
            &deleted.image_bytes()[deleted.identity_v2().header_size..]
        );
        assert_eq!((source.live_count(), source.tombstone_count()), (2, 0));

        let empty_path = temp_index_path("generation-deletion-empty");
        VectorIndex::create_v2(&empty_path, binding.clone())
            .unwrap()
            .finish()
            .unwrap();
        let empty = admit_owned_v2_fixture(&empty_path, &binding).unwrap();
        let rebound = empty
            .rebind_generation_with_deletions(&cx, next, &all, usize::MAX)
            .expect("empty owner");
        assert_eq!((rebound.record_count(), rebound.live_count()), (0, 0));
        assert_eq!(
            rebound.witness().ordered_live_docset_digest,
            deleted.witness().ordered_live_docset_digest,
            "an all-tombstoned image has the canonical empty live-docset digest"
        );
        let budget = rebound.owned_byte_len();
        let successor = source.empty_successor(&cx, next, budget).unwrap();
        assert_eq!(successor.owned_bytes(), rebound.owned_bytes());
        assert!(source.empty_successor(&cx, next, budget - 1).is_err());
        assert_eq!(source.live_count(), 2);
    }

    #[test]
    fn generation_deletions_refuse_stale_budget_and_cancelled_work_without_mutation() {
        let (path, binding) = write_v2_fixture(
            "generation-deletion-refusals",
            fsvi_v2_binding("deletion-refusals", 4, Quantization::F32, 100, 0xa0),
        );
        let source = admit_owned_v2_fixture(&path, &binding).expect("owner");
        let before = source.owned_bytes();
        let witness = source.witness().clone();
        let deleted = BTreeSet::from(["doc-alpha".to_owned()]);
        let cx = asupersync::Cx::for_testing();
        for sequence in [0, 99, 100] {
            assert!(matches!(
                source.rebind_generation_with_deletions(
                    &cx,
                    ArtifactGenerationIdentityV1::new(sequence, [0xa1; 16]).unwrap(),
                    &deleted,
                    usize::MAX,
                ),
                Err(SearchError::InvalidConfig { field, .. })
                    if field == "fsvi_v2.rebind_generation.generation"
            ));
        }
        let next = ArtifactGenerationIdentityV1::new(101, [0xa1; 16]).unwrap();
        assert!(matches!(
            source.rebind_generation_with_deletions(&cx, next, &deleted, before.len() - 1),
            Err(SearchError::InvalidConfig { field, .. })
                if field == "fsvi_v2.rebind_generation.max_image_bytes"
        ));
        let mut invalid = next;
        invalid.nonce = [0; 16];
        assert!(
            source
                .rebind_generation_with_deletions(&cx, invalid, &deleted, usize::MAX)
                .is_err()
        );
        cx.set_cancel_requested(true);
        assert!(matches!(
            source.rebind_generation_with_deletions(&cx, next, &deleted, usize::MAX),
            Err(SearchError::Cancelled { .. })
        ));
        assert_eq!(source.witness(), &witness);
        assert!(Arc::ptr_eq(&before, &source.owned_bytes()));
        assert_eq!(fs::read(&path).expect("unchanged file"), before.as_ref());
    }

    #[test]
    fn snapshot_parent_maps_only_missing_or_empty_parents_to_current_directory() {
        assert_eq!(
            snapshot_parent_or_current(Path::new("index.fsvi")),
            Path::new(".")
        );
        assert_eq!(
            snapshot_parent_or_current(Path::new("./index.fsvi")),
            Path::new(".")
        );
        assert_eq!(
            snapshot_parent_or_current(Path::new("nested/index.fsvi")),
            Path::new("nested")
        );
    }

    #[test]
    fn compact_and_vacuum_rewrite_the_exact_fresh_writer_image() {
        for precision in [Quantization::F16, Quantization::F32] {
            for compact in [false, true] {
                let dir = tempfile::tempdir().unwrap();
                let path = dir.path().join("current.fsvi");
                let reference = dir.path().join("reference.fsvi");
                let create = |path: &Path, generation| {
                    VectorIndex::create_with_revision(path, "test", "r1", 2, precision)
                        .unwrap()
                        .with_generation(generation)
                        .with_publication_nonce(73)
                };
                let mut original = create(&path, 1);
                original.write_record("é", &[1.0, 2.0]).unwrap();
                original.write_record("gone", &[-1.0, 1.0]).unwrap();
                original.finish().unwrap();
                let mut owner = VectorIndex::open_writer(&path).unwrap();
                owner.soft_delete("gone").unwrap();
                owner.append("added", &[1.0, -0.25]).unwrap();
                let mut expected = create(&reference, if compact { 2 } else { 1 });
                expected.write_record("é", &[1.0, 2.0]).unwrap();
                if compact {
                    owner.compact().unwrap();
                    expected.write_record("added", &[1.0, -0.25]).unwrap();
                } else {
                    owner.vacuum().unwrap();
                    assert_eq!(owner.wal_record_count(), 1);
                }
                drop(owner);
                expected.finish().unwrap();
                assert_eq!(fs::read(&path).unwrap(), fs::read(&reference).unwrap());
            }
        }
    }

    #[test]
    fn packed_directory_limits_apply_to_id_starts() {
        let last = RecordEntry::for_id(0, "tail", u64::from(u32::MAX), 0).unwrap();
        assert_eq!(last.doc_id_offset, u32::MAX);
        assert_eq!(last.doc_id_len, 4);
        assert!(RecordEntry::for_id(0, "", u64::from(u32::MAX) + 4, 0).is_err());
    }

    #[test]
    fn writer_streams_exact_record_string_and_vector_layout() {
        for precision in [Quantization::F16, Quantization::F32] {
            for v2 in [false, true] {
                let path = temp_index_path("packed-writer-layout");
                let binding = fsvi_v2_binding("layout", 1, precision, 1, 0x42);
                let mut writer = if v2 {
                    VectorIndex::create_v2(&path, binding.clone()).unwrap()
                } else {
                    VectorIndex::create_with_revision(&path, "layout", "r1", 1, precision).unwrap()
                };
                writer.write_record("z", &[2.0]).unwrap();
                writer.write_record("é", &[3.0]).unwrap();
                // Frozen physical order, independent of the writer's sorting
                // and offset machinery. The repeated v1 ID keeps insert order.
                let rows: &[(&str, u32, u16, f32)] = if v2 {
                    writer.write_tombstone_record("a", &[4.0]).unwrap();
                    &[("é", 0, 0, 3.0), ("a", 2, 1, 4.0), ("z", 3, 0, 2.0)]
                } else {
                    writer.write_record("z", &[4.0]).unwrap();
                    writer.write_record("", &[5.0]).unwrap();
                    &[
                        ("é", 0, 0, 3.0),
                        ("z", 2, 0, 2.0),
                        ("z", 3, 0, 4.0),
                        ("", 4, 0, 5.0),
                    ]
                };
                writer.finish().unwrap();
                let bytes = fs::read(&path).unwrap();
                let header_len = if v2 {
                    let owner = admit_owned_v2_fixture(&path, &binding).unwrap();
                    assert_eq!(owner.live_count(), 2);
                    owner.identity_v2().header_size
                } else {
                    parse_header(&path, &bytes).unwrap().1
                };
                let mut expected = Vec::new();
                for &(id, offset, flags, _) in rows {
                    expected.extend_from_slice(&fnv1a_hash(id.as_bytes()).to_le_bytes());
                    expected.extend_from_slice(&offset.to_le_bytes());
                    expected.extend_from_slice(&u16::try_from(id.len()).unwrap().to_le_bytes());
                    expected.extend_from_slice(&flags.to_le_bytes());
                }
                for &(id, _, _, _) in rows {
                    expected.extend_from_slice(id.as_bytes());
                }
                let aligned = (header_len + expected.len()).next_multiple_of(64);
                expected.resize(aligned - header_len, 0);
                for &(_, _, _, value) in rows {
                    match precision {
                        Quantization::F16 => {
                            expected.extend_from_slice(&f16::from_f32(value).to_le_bytes());
                        }
                        Quantization::F32 => expected.extend_from_slice(&value.to_le_bytes()),
                    }
                }
                assert_eq!(&bytes[header_len..], expected.as_slice());
            }
        }
    }

    #[test]
    fn fsvi_v2_round_trip_inspects_and_admits_exact_identity() {
        let binding = fsvi_v2_binding("v2-round-trip", 4, Quantization::F16, u64::MAX, 0xa5);
        let (path, expected) = write_v2_fixture("v2-round-trip", binding);

        let inspected = VectorIndex::inspect(&path).expect("inspect v2");
        assert!(matches!(&inspected, FsviInspection::V2IdentityComplete(_)));
        let FsviInspection::V2IdentityComplete(metadata) = inspected else {
            return;
        };
        assert_eq!(metadata.fsvi_version, FSVI_V2_VERSION);
        assert_eq!(metadata.dimension, 4);
        assert_eq!(metadata.quantization, Quantization::F16);
        assert_eq!(metadata.record_count, 2);
        assert_eq!(
            metadata
                .identity_v2
                .as_ref()
                .expect("v2 identity metadata")
                .generation,
            expected.generation()
        );
        assert_eq!(expected.generation().sequence, u64::MAX);
        assert_eq!(metadata.vectors_offset % VECTOR_ALIGN_BYTES, 0);

        let mut index =
            admit_owned_v2_fixture(&path, &expected).expect("exact owned admission succeeds");
        assert!(index.is_identity_admitted_v2());
        assert!(!index.published_wal_absent());
        assert!(index.owner_and_search_share_allocation());
        assert_eq!(index.record_count(), 2);
        assert_eq!(index.embedder_id(), "v2-round-trip");
        assert_eq!(index.embedder_revision(), "explicit-test-v1");
        let identity = index.identity_v2();
        assert_ne!(identity.identity_bundle_fingerprint, [0; SHA256_BYTES]);
        assert_ne!(identity.ordered_live_docset_digest, [0; SHA256_BYTES]);
        assert_ne!(identity.vector_content_digest, [0; SHA256_BYTES]);

        let alpha = index
            .find_index_by_doc_hash(fnv1a_hash(b"doc-alpha"))
            .expect("find alpha");
        assert_eq!(index.doc_id_at(alpha).expect("alpha id"), "doc-alpha");
        let exact_alpha = index
            .find_live_row_by_doc_id("doc-alpha")
            .expect("resolve full identifier")
            .expect("alpha is live");
        assert_eq!(exact_alpha.physical_index(), alpha);
        assert_eq!(exact_alpha.doc_id(), "doc-alpha");
        assert!(exact_alpha.flags().is_live());
        assert!(std::ptr::eq(
            exact_alpha.vector_bytes().as_ptr(),
            index
                .row(alpha)
                .expect("same physical row")
                .vector_bytes()
                .as_ptr(),
        ));
        for missing in ["doc-alph", "doc-alpha-extra", "DOC-ALPHA", "", "absent"] {
            assert!(
                index.find_live_row_by_doc_id(missing).unwrap().is_none(),
                "full identifiers must match exactly: {missing:?}",
            );
        }
        let vector = index.vector_at_f32(alpha).expect("alpha vector");
        assert!((vector[0] - 1.0).abs() < 0.002);

        let query = [1.0, 0.0, 0.0, 0.0];
        let owner_hits = index
            .search_top_k(&query, 2, None)
            .expect("owner exact search");
        let normal_hits = index
            .index
            .search_top_k(&query, 2, None)
            .expect("normal exact search over same allocation");
        assert_eq!(owner_hits.len(), normal_hits.len());
        for (owner_hit, normal_hit) in owner_hits.iter().zip(&normal_hits) {
            assert_eq!(owner_hit.index, normal_hit.index);
            assert_eq!(owner_hit.doc_id, normal_hit.doc_id);
            assert_eq!(owner_hit.score.to_bits(), normal_hit.score.to_bits());
        }

        let serialized = serde_json::to_vec(index.witness()).expect("serialize witness");
        let round_trip: FsviV2Witness =
            serde_json::from_slice(&serialized).expect("deserialize witness");
        assert_eq!(&round_trip, index.witness());

        let rows = index.row_source();
        assert_eq!(rows.witness(), index.witness());
        assert_eq!(
            rows.identity_bundle_fingerprint(),
            &identity.identity_bundle_fingerprint
        );
        assert_eq!(rows.space_fingerprint(), &identity.space_fingerprint);
        assert_eq!(rows.producer_fingerprint(), &identity.producer_fingerprint);
        assert_eq!(rows.input_fingerprint(), &identity.input_fingerprint);
        assert_eq!(rows.storage_fingerprint(), &identity.storage_fingerprint);
        assert_eq!(
            rows.generation_fingerprint(),
            &identity.generation_fingerprint
        );
        assert_eq!(
            rows.row(alpha).expect("owner row").vector_bytes(),
            index.index.vector_bytes(alpha).expect("normal row bytes")
        );

        let before_bytes = index.bytes.to_vec();
        let before_witness = index.witness().clone();
        let mutation = index
            .index
            .set_record_flags(alpha, FsviRecordFlags::TOMBSTONE.bits());
        assert!(matches!(
            mutation,
            Err(SearchError::InvalidConfig { field, .. }) if field == "fsvi_v2.mutation"
        ));
        assert_eq!(index.bytes.as_ref(), before_bytes.as_slice());
        assert_eq!(index.witness(), &before_witness);

        assert_eq!(index.ann_admission(), FsviAnnAdmission::Enabled);
        assert!(!wal::wal_path_for(&path).exists());
    }

    #[test]
    fn fsvi_v2_empty_artifact_is_identity_bound_and_admissible() {
        let path = temp_index_path("v2-empty");
        let binding = fsvi_v2_binding("v2-empty", 4, Quantization::F32, 0, 0x11);
        VectorIndex::create_v2(&path, binding.clone())
            .expect("create empty v2")
            .finish()
            .expect("finish empty v2");

        assert!(matches!(
            VectorIndex::open_read_only(&path),
            Err(SearchError::IndexVersionMismatch {
                expected: FSVI_VERSION,
                found: FSVI_V2_VERSION,
            })
        ));
        let index = admit_owned_v2_fixture(&path, &binding).expect("admit empty owned v2 artifact");
        let proposed = [("new-row".into(), vec![1.0, 0.0, 0.0, 0.0])];
        assert!(matches!(
            index.index.validate_append_entries(&proposed),
            Err(SearchError::InvalidConfig { field, value, .. })
                if field == "fsvi_v2.mutation" && value == "append_batch"
        ));

        assert_eq!(index.record_count(), 0);
        let identity = index.identity_v2();
        assert_ne!(identity.ordered_live_docset_digest, [0; SHA256_BYTES]);
        assert_ne!(identity.vector_content_digest, [0; SHA256_BYTES]);
        assert_eq!(
            usize::try_from(index.metadata().vectors_offset).expect("offset fits"),
            usize::try_from(fs::metadata(&path).expect("empty artifact metadata").len())
                .expect("file length fits")
        );
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    #[test]
    fn sealed_owner_survives_path_replacement_and_exact_reopen_rejects_new_bytes() {
        let directory = tempfile::tempdir().expect("private publication directory");
        let path = directory.path().join("current.fsvi");
        let replacement_path = directory.path().join("replacement.fsvi");
        let retained_path = directory.path().join("retained-original.fsvi");
        let binding = fsvi_v2_binding(
            "same-display-and-generation",
            4,
            Quantization::F16,
            21,
            0x81,
        );

        let mut original = VectorIndex::create_v2(&path, binding.clone()).expect("original writer");
        original
            .write_record("doc-alpha", &[1.0, 0.0, 0.0, 0.0])
            .expect("original alpha");
        original
            .write_record("doc-beta", &[0.0, 1.0, 0.0, 0.0])
            .expect("original beta");
        original.finish().expect("finish original");
        let owner =
            ValidatedFsviBytes::open_published(&path, &binding).expect("admit original owner");
        let expected_witness = owner.witness().clone();
        let expected_hits = owner
            .search_top_k(&[1.0, 0.0, 0.0, 0.0], 2, None)
            .expect("search original");
        let expected_rows: Vec<(String, Vec<u8>, FsviRecordFlags)> = (0..owner.record_count())
            .map(|index| {
                let row = owner.row(index).expect("original row");
                (
                    row.doc_id().to_owned(),
                    row.vector_bytes().to_vec(),
                    row.flags(),
                )
            })
            .collect();

        let mut replacement =
            VectorIndex::create_v2(&replacement_path, binding.clone()).expect("replacement writer");
        replacement
            .write_record("doc-alpha", &[0.0, 1.0, 0.0, 0.0])
            .expect("replacement alpha");
        replacement
            .write_record("doc-beta", &[1.0, 0.0, 0.0, 0.0])
            .expect("replacement beta");
        replacement.finish().expect("finish replacement");
        fs::rename(&path, &retained_path).expect("retain original inode");
        fs::rename(&replacement_path, &path).expect("publish replacement inode");

        assert_eq!(owner.witness(), &expected_witness);
        let observed_hits = owner
            .search_top_k(&[1.0, 0.0, 0.0, 0.0], 2, None)
            .expect("search retained owner");
        assert_eq!(observed_hits.len(), expected_hits.len());
        for (observed, expected) in observed_hits.iter().zip(&expected_hits) {
            assert_eq!(observed.index, expected.index);
            assert_eq!(observed.doc_id, expected.doc_id);
            assert_eq!(observed.score.to_bits(), expected.score.to_bits());
        }
        let observed_rows: Vec<(String, Vec<u8>, FsviRecordFlags)> = (0..owner.record_count())
            .map(|index| {
                let row = owner.row(index).expect("retained owner row");
                (
                    row.doc_id().to_owned(),
                    row.vector_bytes().to_vec(),
                    row.flags(),
                )
            })
            .collect();
        assert_eq!(observed_rows, expected_rows);

        assert!(matches!(
            ValidatedFsviBytes::reopen_exact(&path, &binding, &expected_witness),
            Err(FsviAdmissionError::SnapshotRejected(FsviSnapshotRejected {
                reason: FsviSnapshotRejectionReason::WitnessMismatch,
                ..
            }))
        ));
        let replacement_owner =
            ValidatedFsviBytes::open_published(&path, &binding).expect("admit replacement");
        assert_eq!(
            replacement_owner.witness().ordered_live_docset_digest,
            expected_witness.ordered_live_docset_digest
        );
        assert_ne!(
            replacement_owner.witness().vector_content_digest,
            expected_witness.vector_content_digest
        );
        assert_ne!(
            replacement_owner.witness().whole_image_sha256,
            expected_witness.whole_image_sha256
        );
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    #[test]
    fn sealed_owner_survives_in_place_same_size_path_rewrite() {
        let directory = tempfile::tempdir().expect("private publication directory");
        let path = directory.path().join("current.fsvi");
        let replacement_path = directory.path().join("replacement.fsvi");
        let binding = fsvi_v2_binding("same-size-rewrite", 4, Quantization::F16, 22, 0x82);

        let mut original = VectorIndex::create_v2(&path, binding.clone()).expect("original writer");
        original
            .write_record("doc-alpha", &[1.0, 0.0, 0.0, 0.0])
            .expect("original alpha");
        original
            .write_record("doc-beta", &[0.0, 1.0, 0.0, 0.0])
            .expect("original beta");
        original.finish().expect("finish original");
        let owner =
            ValidatedFsviBytes::open_published(&path, &binding).expect("admit original owner");
        let expected_witness = owner.witness().clone();
        let expected_hits = owner
            .search_top_k(&[1.0, 0.0, 0.0, 0.0], 2, None)
            .expect("search original");

        let mut replacement =
            VectorIndex::create_v2(&replacement_path, binding.clone()).expect("replacement writer");
        replacement
            .write_record("doc-alpha", &[0.0, 1.0, 0.0, 0.0])
            .expect("replacement alpha");
        replacement
            .write_record("doc-beta", &[1.0, 0.0, 0.0, 0.0])
            .expect("replacement beta");
        replacement.finish().expect("finish replacement");

        let replacement_bytes = fs::read(&replacement_path).expect("read replacement bytes");
        let original_identity =
            stable_file_identity(&fs::symlink_metadata(&path).expect("original metadata"));
        assert_eq!(
            usize::try_from(original_identity.size).expect("original length fits"),
            replacement_bytes.len(),
            "fixture must exercise an in-place rewrite at the exact old length"
        );
        fs::write(&path, &replacement_bytes).expect("rewrite original pathname in place");
        assert_eq!(
            stable_file_identity(&fs::symlink_metadata(&path).expect("rewritten metadata")).inode,
            original_identity.inode,
            "same-size rewrite must retain the pathname inode rather than rename a replacement"
        );

        assert_eq!(owner.witness(), &expected_witness);
        let observed_hits = owner
            .search_top_k(&[1.0, 0.0, 0.0, 0.0], 2, None)
            .expect("search retained owner");
        assert_eq!(observed_hits.len(), expected_hits.len());
        for (observed, expected) in observed_hits.iter().zip(&expected_hits) {
            assert_eq!(observed.index, expected.index);
            assert_eq!(observed.doc_id, expected.doc_id);
            assert_eq!(observed.score.to_bits(), expected.score.to_bits());
        }

        assert!(matches!(
            ValidatedFsviBytes::reopen_exact(&path, &binding, &expected_witness),
            Err(FsviAdmissionError::SnapshotRejected(FsviSnapshotRejected {
                reason: FsviSnapshotRejectionReason::WitnessMismatch,
                ..
            }))
        ));
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    #[test]
    fn sealed_owner_survives_post_admission_hardlink_and_fresh_open_rejects_alias() {
        let directory = tempfile::tempdir().expect("private publication directory");
        let path = directory.path().join("current.fsvi");
        let hardlink_path = directory.path().join("post-admission-alias.fsvi");
        let binding = fsvi_v2_binding("post-admission-hardlink", 4, Quantization::F16, 24, 0x84);

        let mut writer = VectorIndex::create_v2(&path, binding.clone()).expect("original writer");
        writer
            .write_record("doc-alpha", &[1.0, 0.0, 0.0, 0.0])
            .expect("original alpha");
        writer
            .write_record("doc-beta", &[0.0, 1.0, 0.0, 0.0])
            .expect("original beta");
        writer.finish().expect("finish original");

        let owner =
            ValidatedFsviBytes::open_published(&path, &binding).expect("admit original owner");
        let expected_witness = owner.witness().clone();
        let expected_hits = owner
            .search_top_k(&[1.0, 0.0, 0.0, 0.0], 2, None)
            .expect("search original");
        let expected_rows: Vec<(String, Vec<u8>, FsviRecordFlags)> = (0..owner.record_count())
            .map(|index| {
                let row = owner.row(index).expect("original row");
                (
                    row.doc_id().to_owned(),
                    row.vector_bytes().to_vec(),
                    row.flags(),
                )
            })
            .collect();

        fs::hard_link(&path, &hardlink_path).expect("create post-admission hardlink alias");
        assert_snapshot_rejection(
            ValidatedFsviBytes::open_published(&path, &binding),
            FsviSnapshotRejectionReason::HardLinked,
        );
        assert_snapshot_rejection(
            ValidatedFsviBytes::open_published(&hardlink_path, &binding),
            FsviSnapshotRejectionReason::HardLinked,
        );

        assert_eq!(owner.witness(), &expected_witness);
        assert_eq!(
            owner
                .search_top_k(&[1.0, 0.0, 0.0, 0.0], 2, None)
                .expect("search retained owner after hardlink alias"),
            expected_hits
        );
        let observed_rows: Vec<(String, Vec<u8>, FsviRecordFlags)> = (0..owner.record_count())
            .map(|index| {
                let row = owner.row(index).expect("retained owner row");
                (
                    row.doc_id().to_owned(),
                    row.vector_bytes().to_vec(),
                    row.flags(),
                )
            })
            .collect();
        assert_eq!(observed_rows, expected_rows);
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    #[test]
    fn sealed_owner_survives_post_admission_wal_sidecar_and_fresh_open_rejects_it() {
        let directory = tempfile::tempdir().expect("private publication directory");
        let path = directory.path().join("current.fsvi");
        let binding = fsvi_v2_binding("post-admission-wal", 4, Quantization::F16, 25, 0x85);

        let mut writer = VectorIndex::create_v2(&path, binding.clone()).expect("original writer");
        writer
            .write_record("doc-alpha", &[1.0, 0.0, 0.0, 0.0])
            .expect("original alpha");
        writer
            .write_record("doc-beta", &[0.0, 1.0, 0.0, 0.0])
            .expect("original beta");
        writer.finish().expect("finish original");

        let owner =
            ValidatedFsviBytes::open_published(&path, &binding).expect("admit original owner");
        let expected_witness = owner.witness().clone();
        let expected_hits = owner
            .search_top_k(&[1.0, 0.0, 0.0, 0.0], 2, None)
            .expect("search original");
        let expected_rows: Vec<(String, Vec<u8>, FsviRecordFlags)> = (0..owner.record_count())
            .map(|index| {
                let row = owner.row(index).expect("original row");
                (
                    row.doc_id().to_owned(),
                    row.vector_bytes().to_vec(),
                    row.flags(),
                )
            })
            .collect();

        let wal_path = wal::wal_path_for(&path);
        fs::write(&wal_path, []).expect("introduce post-admission empty WAL sidecar");
        assert_snapshot_rejection(
            ValidatedFsviBytes::open_published(&path, &binding),
            FsviSnapshotRejectionReason::PublishedWalPresent,
        );

        assert_eq!(owner.witness(), &expected_witness);
        assert_eq!(
            owner
                .search_top_k(&[1.0, 0.0, 0.0, 0.0], 2, None)
                .expect("search retained owner after WAL sidecar"),
            expected_hits
        );
        let observed_rows: Vec<(String, Vec<u8>, FsviRecordFlags)> = (0..owner.record_count())
            .map(|index| {
                let row = owner.row(index).expect("retained owner row");
                (
                    row.doc_id().to_owned(),
                    row.vector_bytes().to_vec(),
                    row.flags(),
                )
            })
            .collect();
        assert_eq!(observed_rows, expected_rows);
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    #[test]
    fn sealed_owner_survives_post_admission_symlink_substitution() {
        use std::os::unix::fs::symlink;

        let directory = tempfile::tempdir().expect("private publication directory");
        let path = directory.path().join("current.fsvi");
        let retained_path = directory.path().join("retained-original.fsvi");
        let binding = fsvi_v2_binding("post-admission-symlink", 4, Quantization::F16, 26, 0x86);

        let mut writer = VectorIndex::create_v2(&path, binding.clone()).expect("original writer");
        writer
            .write_record("doc-alpha", &[1.0, 0.0, 0.0, 0.0])
            .expect("original alpha");
        writer
            .write_record("doc-beta", &[0.0, 1.0, 0.0, 0.0])
            .expect("original beta");
        writer.finish().expect("finish original");

        let owner =
            ValidatedFsviBytes::open_published(&path, &binding).expect("admit original owner");
        let expected_witness = owner.witness().clone();
        let expected_hits = owner
            .search_top_k(&[1.0, 0.0, 0.0, 0.0], 2, None)
            .expect("search original");
        let expected_rows: Vec<(String, Vec<u8>, FsviRecordFlags)> = (0..owner.record_count())
            .map(|index| {
                let row = owner.row(index).expect("original row");
                (
                    row.doc_id().to_owned(),
                    row.vector_bytes().to_vec(),
                    row.flags(),
                )
            })
            .collect();

        fs::rename(&path, &retained_path).expect("retain admitted pathname target");
        symlink(&retained_path, &path).expect("substitute admitted pathname with symlink");
        assert_snapshot_rejection(
            ValidatedFsviBytes::open_published(&path, &binding),
            FsviSnapshotRejectionReason::SymbolicLink,
        );

        assert_eq!(owner.witness(), &expected_witness);
        assert_eq!(
            owner
                .search_top_k(&[1.0, 0.0, 0.0, 0.0], 2, None)
                .expect("search retained owner after symlink substitution"),
            expected_hits
        );
        let observed_rows: Vec<(String, Vec<u8>, FsviRecordFlags)> = (0..owner.record_count())
            .map(|index| {
                let row = owner.row(index).expect("retained owner row");
                (
                    row.doc_id().to_owned(),
                    row.vector_bytes().to_vec(),
                    row.flags(),
                )
            })
            .collect();
        assert_eq!(observed_rows, expected_rows);
    }

    #[test]
    fn sealed_owner_survives_path_truncation_and_extension_after_admission() {
        let directory = tempfile::tempdir().expect("private publication directory");
        let path = directory.path().join("current.fsvi");
        let binding = fsvi_v2_binding("length-mutation", 4, Quantization::F16, 23, 0x83);

        let mut writer = VectorIndex::create_v2(&path, binding.clone()).expect("original writer");
        writer
            .write_record("doc-alpha", &[1.0, 0.0, 0.0, 0.0])
            .expect("original alpha");
        writer
            .write_record("doc-beta", &[0.0, 1.0, 0.0, 0.0])
            .expect("original beta");
        writer.finish().expect("finish original");

        let owner =
            ValidatedFsviBytes::open_published(&path, &binding).expect("admit original owner");
        let expected_witness = owner.witness().clone();
        let expected_hits = owner
            .search_top_k(&[1.0, 0.0, 0.0, 0.0], 2, None)
            .expect("search original");
        let expected_rows: Vec<(String, Vec<u8>, FsviRecordFlags)> = (0..owner.record_count())
            .map(|index| {
                let row = owner.row(index).expect("original row");
                (
                    row.doc_id().to_owned(),
                    row.vector_bytes().to_vec(),
                    row.flags(),
                )
            })
            .collect();
        let original_bytes = owner.bytes.to_vec();

        OpenOptions::new()
            .write(true)
            .open(&path)
            .expect("open path for truncation")
            .set_len(0)
            .expect("truncate admitted pathname");
        assert!(
            ValidatedFsviBytes::open_published(&path, &binding).is_err(),
            "a truncated pathname must never be admitted as the retained owner"
        );
        assert_eq!(owner.witness(), &expected_witness);
        assert_eq!(
            owner
                .search_top_k(&[1.0, 0.0, 0.0, 0.0], 2, None)
                .expect("search retained owner after truncation"),
            expected_hits
        );

        fs::write(&path, &original_bytes).expect("restore original pathname bytes");
        let mut extended = OpenOptions::new()
            .append(true)
            .open(&path)
            .expect("open path for extension");
        extended
            .write_all(b"unexpected-trailing-bytes")
            .expect("extend admitted pathname");
        extended.sync_all().expect("sync extension");
        assert!(
            ValidatedFsviBytes::open_published(&path, &binding).is_err(),
            "a length-extended pathname must never be admitted as the retained owner"
        );
        assert_eq!(owner.witness(), &expected_witness);
        let observed_rows: Vec<(String, Vec<u8>, FsviRecordFlags)> = (0..owner.record_count())
            .map(|index| {
                let row = owner.row(index).expect("retained owner row");
                (
                    row.doc_id().to_owned(),
                    row.vector_bytes().to_vec(),
                    row.flags(),
                )
            })
            .collect();
        assert_eq!(observed_rows, expected_rows);
        assert_eq!(
            owner
                .search_top_k(&[1.0, 0.0, 0.0, 0.0], 2, None)
                .expect("search retained owner after extension"),
            expected_hits
        );
    }

    #[test]
    fn same_display_strings_and_dimension_cannot_cross_open_distinct_identity_bundles() {
        let path_a = temp_index_path("v2-same-display-identity-a");
        let path_b = temp_index_path("v2-same-display-identity-b");
        let binding_a = fsvi_v2_binding_with_input_variant("same-display", 4, 22, 0x82, "none-v1");
        let binding_b = fsvi_v2_binding_with_input_variant("same-display", 4, 22, 0x82, "none-v2");
        for (path, binding) in [(&path_a, &binding_a), (&path_b, &binding_b)] {
            let mut writer =
                VectorIndex::create_v2(path, binding.clone()).expect("identity writer");
            writer
                .write_record("same-doc", &[1.0, 0.0, 0.0, 0.0])
                .expect("identity record");
            writer.finish().expect("identity finish");
        }

        let owner_a = admit_owned_v2_fixture(&path_a, &binding_a).expect("owner a");
        let owner_b = admit_owned_v2_fixture(&path_b, &binding_b).expect("owner b");
        assert_eq!(owner_a.embedder_id(), owner_b.embedder_id());
        assert_eq!(owner_a.embedder_revision(), owner_b.embedder_revision());
        assert_eq!(owner_a.dimension(), owner_b.dimension());
        assert_ne!(
            owner_a.witness().identity_bundle_fingerprint,
            owner_b.witness().identity_bundle_fingerprint
        );
        assert_ne!(owner_a.witness(), owner_b.witness());
        assert!(matches!(
            admit_owned_v2_fixture(&path_a, &binding_b),
            Err(FsviAdmissionError::ReindexRequired(FsviReindexRequired {
                reason: FsviReindexReason::IdentityMismatch,
                ..
            }))
        ));
        assert!(matches!(
            admit_owned_v2_fixture(&path_b, &binding_a),
            Err(FsviAdmissionError::ReindexRequired(FsviReindexRequired {
                reason: FsviReindexReason::IdentityMismatch,
                ..
            }))
        ));
    }

    #[test]
    fn tombstones_are_physical_but_absent_from_live_digest_and_exact_search() {
        let path = temp_index_path("v2-tombstone-owner");
        let binding = fsvi_v2_binding("v2-tombstone-owner", 4, Quantization::F32, 23, 0x83);
        let mut writer = VectorIndex::create_v2(&path, binding.clone()).expect("tombstone writer");
        writer
            .write_tombstone_record("best-but-dead", &[1.0, 0.0, 0.0, 0.0])
            .expect("tombstone row");
        writer
            .write_record("live-result", &[0.0, 1.0, 0.0, 0.0])
            .expect("live row");
        writer.finish().expect("finish tombstone fixture");

        let owner = admit_owned_v2_fixture(&path, &binding).expect("tombstone owner");
        assert_eq!(owner.record_count(), 2);
        assert_eq!(owner.live_count(), 1);
        assert_eq!(owner.tombstone_count(), 1);
        let rows = owner.row_source();
        let states: Vec<(String, FsviRecordFlags)> = (0..rows.record_count())
            .map(|index| {
                let row = rows.row(index).expect("validated row");
                (row.doc_id().to_owned(), row.flags())
            })
            .collect();
        assert!(states.contains(&("best-but-dead".to_owned(), FsviRecordFlags::TOMBSTONE)));
        assert!(states.contains(&("live-result".to_owned(), FsviRecordFlags::LIVE)));
        assert!(
            owner
                .find_live_row_by_doc_id("best-but-dead")
                .unwrap()
                .is_none()
        );
        assert!(owner.find_live_row_by_doc_id("missing").unwrap().is_none());
        let live = owner
            .find_live_row_by_doc_id("live-result")
            .unwrap()
            .unwrap();
        assert_eq!(live.doc_id(), "live-result");
        assert!(live.flags().is_live());
        assert_eq!(
            owner.doc_id_at(live.physical_index()).unwrap(),
            "live-result"
        );

        let hits = owner
            .search_top_k(&[1.0, 0.0, 0.0, 0.0], 10, None)
            .expect("exact tombstone search");
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].doc_id, "live-result");

        let mut expected_docset = Sha256::new();
        update_digest_domain(&mut expected_docset, ORDERED_DOCSET_DIGEST_DOMAIN);
        expected_docset.update(1_u64.to_be_bytes());
        expected_docset.update(
            u64::try_from("live-result".len())
                .expect("live id length")
                .to_be_bytes(),
        );
        expected_docset.update(b"live-result");
        let expected_docset: [u8; SHA256_BYTES] = expected_docset.finalize().into();
        assert_eq!(owner.witness().ordered_live_docset_digest, expected_docset);
        assert_eq!(owner.ann_admission(), FsviAnnAdmission::Enabled);
    }

    #[test]
    fn all_live_docset_digest_remains_byte_compatible_with_xomn_formula() {
        let binding = fsvi_v2_binding("v2-all-live-compatible", 4, Quantization::F16, 24, 0x84);
        let (path, expected) = write_v2_fixture("v2-all-live-compatible", binding);
        let owner = admit_owned_v2_fixture(&path, &expected).expect("all-live owner");
        let mut prior_formula = Sha256::new();
        update_digest_domain(&mut prior_formula, ORDERED_DOCSET_DIGEST_DOMAIN);
        prior_formula.update(
            u64::try_from(owner.record_count())
                .expect("record count fits")
                .to_be_bytes(),
        );
        for index in 0..owner.record_count() {
            let doc_id = owner.doc_id_at(index).expect("all-live id");
            prior_formula.update(
                u64::try_from(doc_id.len())
                    .expect("doc id length fits")
                    .to_be_bytes(),
            );
            prior_formula.update(doc_id.as_bytes());
        }
        let prior_formula: [u8; SHA256_BYTES] = prior_formula.finalize().into();
        assert_eq!(owner.witness().ordered_live_docset_digest, prior_formula);
        assert_eq!(owner.live_count(), owner.record_count());
        assert_eq!(owner.tombstone_count(), 0);
    }

    #[test]
    fn v2_owner_accepts_unicode_and_maximum_u16_document_ids() {
        let path = temp_index_path("v2-unicode-boundary-ids");
        let binding = fsvi_v2_binding("v2-unicode-boundary-ids", 4, Quantization::F16, 25, 0x85);
        let boundary_id = "x".repeat(usize::from(u16::MAX));
        let unicode_id = "航海図-🏴‍☠️-café";
        let mut writer = VectorIndex::create_v2(&path, binding.clone()).expect("boundary writer");
        writer
            .write_record(&boundary_id, &[1.0, 0.0, 0.0, 0.0])
            .expect("maximum id");
        writer
            .write_record(unicode_id, &[0.0, 1.0, 0.0, 0.0])
            .expect("unicode id");
        writer.finish().expect("finish boundary fixture");

        let owner = admit_owned_v2_fixture(&path, &binding).expect("boundary owner");
        let ids: std::collections::HashSet<String> = (0..owner.record_count())
            .map(|index| owner.doc_id_at(index).expect("boundary id").to_owned())
            .collect();
        assert!(ids.contains(&boundary_id));
        assert!(ids.contains(unicode_id));
    }

    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    #[test]
    fn published_open_fails_closed_when_noatime_is_unsupported() {
        let binding = fsvi_v2_binding("v2-noatime-unsupported", 4, Quantization::F16, 26, 0x86);
        let (path, expected) = write_v2_fixture("v2-noatime-unsupported", binding);

        assert_snapshot_rejection(
            VectorIndex::open_admitted_v2(&path, &expected),
            FsviSnapshotRejectionReason::NoAtimeUnsupported,
        );
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    #[test]
    fn published_open_preserves_literal_bytes_metadata_directory_and_wal_absence() {
        let directory = tempfile::tempdir().expect("private publication directory");
        let path = directory.path().join("generation.fsvi");
        let binding = fsvi_v2_binding("v2-side-effect-free", 4, Quantization::F16, 26, 0x86);
        let mut writer =
            VectorIndex::create_v2(&path, binding.clone()).expect("side-effect writer");
        writer
            .write_record("doc", &[1.0, 0.0, 0.0, 0.0])
            .expect("side-effect row");
        writer.finish().expect("finish side-effect fixture");

        let expected_bytes = fs::read(&path).expect("read expected image");
        let timestamp = UNIX_EPOCH + Duration::from_secs(1_600_000_123);
        let file = OpenOptions::new()
            .read(true)
            .open(&path)
            .expect("open fixture to freeze timestamps");
        file.set_times(
            std::fs::FileTimes::new()
                .set_accessed(timestamp)
                .set_modified(timestamp),
        )
        .expect("freeze fixture timestamps");
        drop(file);

        let wal_path = wal::wal_path_for(&path);
        assert!(!wal_path.exists());
        let entries_before = directory_entry_names(directory.path());
        let file_before =
            stable_file_identity(&fs::symlink_metadata(&path).expect("metadata before"));
        let parent_before = stable_file_identity(
            &fs::symlink_metadata(directory.path()).expect("parent metadata before"),
        );

        let owner =
            ValidatedFsviBytes::open_published(&path, &binding).expect("side-effect-free open");

        let file_after =
            stable_file_identity(&fs::symlink_metadata(&path).expect("metadata after"));
        let parent_after = stable_file_identity(
            &fs::symlink_metadata(directory.path()).expect("parent metadata after"),
        );
        assert_eq!(file_after, file_before);
        assert_eq!(parent_after, parent_before);
        assert_eq!(directory_entry_names(directory.path()), entries_before);
        assert!(!wal_path.exists());
        assert_eq!(owner.owned_byte_len(), expected_bytes.len());
        assert_eq!(owner.bytes.as_ref(), expected_bytes.as_slice());
        assert!(owner.published_wal_absent());
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    #[test]
    fn published_open_rejects_symlink_hardlink_and_nonregular_paths() {
        use std::os::unix::fs::symlink;

        let directory = tempfile::tempdir().expect("private topology directory");
        let target = directory.path().join("target.fsvi");
        let symlink_path = directory.path().join("symlink.fsvi");
        let hardlink_path = directory.path().join("hardlink.fsvi");
        let nonregular_path = directory.path().join("directory.fsvi");
        let binding = fsvi_v2_binding("v2-path-topology", 4, Quantization::F16, 27, 0x87);
        VectorIndex::create_v2(&target, binding.clone())
            .expect("topology writer")
            .finish()
            .expect("finish topology fixture");

        symlink(&target, &symlink_path).expect("create final-component symlink");
        assert_snapshot_rejection(
            ValidatedFsviBytes::open_published(&symlink_path, &binding),
            FsviSnapshotRejectionReason::SymbolicLink,
        );

        fs::hard_link(&target, &hardlink_path).expect("create hardlink alias");
        assert_snapshot_rejection(
            ValidatedFsviBytes::open_published(&target, &binding),
            FsviSnapshotRejectionReason::HardLinked,
        );
        assert_snapshot_rejection(
            ValidatedFsviBytes::open_published(&hardlink_path, &binding),
            FsviSnapshotRejectionReason::HardLinked,
        );

        fs::create_dir(&nonregular_path).expect("create nonregular final path");
        assert_snapshot_rejection(
            ValidatedFsviBytes::open_published(&nonregular_path, &binding),
            FsviSnapshotRejectionReason::NotRegularFile,
        );
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    #[test]
    fn stable_snapshot_detects_path_and_parent_replacement_after_read() {
        let path_directory = tempfile::tempdir().expect("private path-race directory");
        let current = path_directory.path().join("current.fsvi");
        let replacement = path_directory.path().join("replacement.fsvi");
        let retained = path_directory.path().join("retained.fsvi");
        let binding = fsvi_v2_binding("v2-path-race", 4, Quantization::F16, 28, 0x88);
        for path in [&current, &replacement] {
            VectorIndex::create_v2(path, binding.clone())
                .expect("path-race writer")
                .finish()
                .expect("finish path-race fixture");
        }
        let path_snapshot =
            PublishedFsviPathSnapshot::read(&current).expect("take stable path snapshot");
        fs::rename(&current, &retained).expect("retain read inode");
        fs::rename(&replacement, &current).expect("replace publication pathname");
        assert_snapshot_rejection(
            path_snapshot.verify(),
            FsviSnapshotRejectionReason::PathChangedDuringRead,
        );

        let parent_directory = tempfile::tempdir().expect("private parent-race directory");
        let parent_path = parent_directory.path().join("current.fsvi");
        VectorIndex::create_v2(&parent_path, binding)
            .expect("parent-race writer")
            .finish()
            .expect("finish parent-race fixture");
        let parent_snapshot =
            PublishedFsviPathSnapshot::read(&parent_path).expect("take stable parent snapshot");
        fs::write(
            parent_directory.path().join("publisher-marker"),
            b"published",
        )
        .expect("mutate containing directory");
        assert_snapshot_rejection(
            parent_snapshot.verify(),
            FsviSnapshotRejectionReason::DirectoryChangedDuringRead,
        );
    }

    #[test]
    fn reserved_record_flag_matrix_is_not_constructible_or_admissible() {
        assert_eq!(
            FsviRecordFlags::from_bits(FsviRecordFlags::LIVE.bits()).expect("live flags"),
            FsviRecordFlags::LIVE
        );
        assert_eq!(
            FsviRecordFlags::from_bits(FsviRecordFlags::TOMBSTONE.bits()).expect("tombstone flags"),
            FsviRecordFlags::TOMBSTONE
        );
        for bits in [0x0002_u16, 0x0003, u16::MAX] {
            assert!(matches!(
                FsviRecordFlags::from_bits(bits),
                Err(SearchError::IndexCorrupted { .. })
            ));
        }

        let binding = fsvi_v2_binding("v2-reserved-flags", 4, Quantization::F16, 29, 0x89);
        let (path, expected) = write_v2_fixture("v2-reserved-flags", binding);
        let source = fs::read(path).expect("read flag fixture");
        let header_size = usize::try_from(u32::from_le_bytes(
            source[6..10].try_into().expect("header size"),
        ))
        .expect("header size fits");
        for bits in [0x0002_u16, 0x0003, u16::MAX] {
            let mut mutated = source.clone();
            mutated[header_size + 14..header_size + 16].copy_from_slice(&bits.to_le_bytes());
            assert!(matches!(
                ValidatedFsviBytes::from_arc(Arc::<[u8]>::from(mutated), &expected),
                Err(FsviAdmissionError::Index(
                    SearchError::IndexCorrupted { .. }
                ))
            ));
        }
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    #[test]
    fn published_open_rejects_every_wal_shape_without_mutating_it() {
        for shape in ["empty", "valid", "corrupt", "truncated"] {
            let directory = tempfile::tempdir().expect("private WAL publication directory");
            let path = directory.path().join(format!("{shape}.fsvi"));
            let binding = fsvi_v2_binding(
                &format!("v2-published-wal-{shape}"),
                4,
                Quantization::F16,
                30,
                0x8a,
            );
            VectorIndex::create_v2(&path, binding.clone())
                .expect("WAL publication writer")
                .finish()
                .expect("finish WAL publication fixture");
            let wal_path = wal::wal_path_for(&path);
            match shape {
                "empty" => fs::write(&wal_path, []).expect("write empty sidecar"),
                "valid" => wal::append_wal_batch(
                    &wal_path,
                    &[wal::WalEntry {
                        doc_id: "wal-doc".to_owned(),
                        doc_id_hash: fnv1a_hash(b"wal-doc"),
                        embedding: vec![1.0, 0.0, 0.0, 0.0],
                    }],
                    4,
                    Quantization::F16,
                    0,
                    false,
                )
                .expect("write valid sidecar"),
                "corrupt" => fs::write(&wal_path, b"not-a-wal").expect("write corrupt sidecar"),
                "truncated" => {
                    wal::append_wal_batch(
                        &wal_path,
                        &[wal::WalEntry {
                            doc_id: "wal-doc".to_owned(),
                            doc_id_hash: fnv1a_hash(b"wal-doc"),
                            embedding: vec![1.0, 0.0, 0.0, 0.0],
                        }],
                        4,
                        Quantization::F16,
                        0,
                        false,
                    )
                    .expect("write complete sidecar before truncation");
                    let mut truncated = fs::read(&wal_path).expect("read complete sidecar");
                    truncated.pop();
                    fs::write(&wal_path, truncated).expect("write truncated sidecar");
                }
                other => panic!("unhandled WAL shape {other}"),
            }

            let wal_bytes_before = fs::read(&wal_path).expect("read sidecar before rejection");
            let index_before =
                stable_file_identity(&fs::symlink_metadata(&path).expect("index metadata before"));
            let wal_before = stable_file_identity(
                &fs::symlink_metadata(&wal_path).expect("WAL metadata before"),
            );
            let entries_before = directory_entry_names(directory.path());
            let parent_before = stable_file_identity(
                &fs::symlink_metadata(directory.path()).expect("parent metadata before"),
            );

            assert_snapshot_rejection(
                ValidatedFsviBytes::open_published(&path, &binding),
                FsviSnapshotRejectionReason::PublishedWalPresent,
            );

            assert_eq!(
                stable_file_identity(&fs::symlink_metadata(&path).expect("index metadata after")),
                index_before
            );
            assert_eq!(
                stable_file_identity(&fs::symlink_metadata(&wal_path).expect("WAL metadata after")),
                wal_before
            );
            assert_eq!(
                stable_file_identity(
                    &fs::symlink_metadata(directory.path()).expect("parent metadata after")
                ),
                parent_before
            );
            assert_eq!(directory_entry_names(directory.path()), entries_before);
            assert_eq!(
                fs::read(&wal_path).expect("read sidecar after rejection"),
                wal_bytes_before
            );
        }
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    #[test]
    fn published_open_rejects_aliased_wal_entries_without_mutating_targets() {
        use std::os::unix::fs::symlink;

        for (alias_kind, symbolic_alias) in [("symlink", true), ("hardlink", false)] {
            let directory = tempfile::tempdir().expect("private aliased WAL publication directory");
            let path = directory.path().join(format!("{alias_kind}.fsvi"));
            let backing_path = directory.path().join(format!("{alias_kind}-wal-backing"));
            let binding = fsvi_v2_binding(
                &format!("v2-published-{alias_kind}-wal"),
                4,
                Quantization::F16,
                54,
                0xae,
            );
            VectorIndex::create_v2(&path, binding.clone())
                .expect("aliased WAL publication writer")
                .finish()
                .expect("finish aliased WAL publication fixture");
            fs::write(&backing_path, b"aliased-wal-bytes").expect("write alias backing bytes");
            let wal_path = wal::wal_path_for(&path);
            if symbolic_alias {
                symlink(&backing_path, &wal_path).expect("create WAL symlink");
            } else {
                fs::hard_link(&backing_path, &wal_path).expect("create WAL hardlink");
            }

            let index_before = stable_file_identity(
                &fs::symlink_metadata(&path).expect("index metadata before rejection"),
            );
            let wal_bytes_before = fs::read(&wal_path).expect("read aliased WAL before rejection");
            let backing_bytes_before =
                fs::read(&backing_path).expect("read alias backing before rejection");
            let wal_before = stable_file_identity(
                &fs::symlink_metadata(&wal_path).expect("WAL metadata before rejection"),
            );
            let backing_before = stable_file_identity(
                &fs::symlink_metadata(&backing_path).expect("backing metadata before rejection"),
            );
            let entries_before = directory_entry_names(directory.path());
            let parent_before = stable_file_identity(
                &fs::symlink_metadata(directory.path()).expect("parent metadata before rejection"),
            );

            assert_snapshot_rejection(
                ValidatedFsviBytes::open_published(&path, &binding),
                FsviSnapshotRejectionReason::PublishedWalPresent,
            );

            assert_eq!(
                stable_file_identity(
                    &fs::symlink_metadata(&path).expect("index metadata after rejection"),
                ),
                index_before
            );
            assert_eq!(
                stable_file_identity(
                    &fs::symlink_metadata(&wal_path).expect("WAL metadata after rejection"),
                ),
                wal_before
            );
            assert_eq!(
                stable_file_identity(
                    &fs::symlink_metadata(&backing_path).expect("backing metadata after rejection"),
                ),
                backing_before
            );
            // Inspect metadata before our own read_dir can update directory
            // access time on filesystems that record every directory read.
            assert_eq!(
                stable_file_identity(
                    &fs::symlink_metadata(directory.path())
                        .expect("parent metadata after rejection"),
                ),
                parent_before
            );
            assert_eq!(directory_entry_names(directory.path()), entries_before);
            assert_eq!(
                fs::read(&wal_path).expect("read aliased WAL after rejection"),
                wal_bytes_before
            );
            assert_eq!(
                fs::read(&backing_path).expect("read alias backing after rejection"),
                backing_bytes_before
            );
        }
    }

    #[test]
    fn fsvi_v2_inspection_distinguishes_reindex_upgrade_and_corruption() {
        let legacy_path = temp_index_path("v2-inspect-legacy");
        VectorIndex::create(&legacy_path, "legacy-display-name", 4)
            .expect("legacy writer")
            .finish()
            .expect("legacy finish");
        assert!(matches!(
            VectorIndex::inspect(&legacy_path),
            Ok(FsviInspection::ReindexRequired(FsviReindexRequired {
                reason: FsviReindexReason::LegacyUnidentified,
                found_version: FSVI_VERSION,
                ..
            }))
        ));
        let expected = fsvi_v2_binding("v2-inspect", 4, Quantization::F16, 1, 0x22);
        assert!(matches!(
            admit_owned_v2_fixture(&legacy_path, &expected),
            Err(FsviAdmissionError::ReindexRequired(FsviReindexRequired {
                reason: FsviReindexReason::LegacyUnidentified,
                ..
            }))
        ));

        let future_path = temp_index_path("v2-inspect-future");
        let mut future = Vec::from(FSVI_MAGIC);
        future.extend_from_slice(&(FSVI_V2_VERSION + 1).to_le_bytes());
        fs::write(&future_path, future).expect("write future prefix");
        assert!(matches!(
            VectorIndex::inspect(&future_path),
            Ok(FsviInspection::UpgradeRequired(FsviUpgradeRequired {
                found_version,
                supported_version: FSVI_V2_VERSION,
            })) if found_version == FSVI_V2_VERSION + 1
        ));
        assert!(matches!(
            admit_owned_v2_fixture(&future_path, &expected),
            Err(FsviAdmissionError::UpgradeRequired(FsviUpgradeRequired {
                found_version,
                ..
            })) if found_version == FSVI_V2_VERSION + 1
        ));

        let corrupt_path = temp_index_path("v2-inspect-corrupt");
        fs::write(&corrupt_path, b"FSV").expect("write truncated prefix");
        assert_inspection_corrupted(&corrupt_path);
    }

    #[test]
    fn fsvi_v2_admission_requires_exact_generation_storage_and_identity() {
        let binding = fsvi_v2_binding("v2-exact", 4, Quantization::F16, 7, 0x33);
        let (path, expected) = write_v2_fixture("v2-exact", binding);

        let wrong_generation = fsvi_v2_binding("v2-exact", 4, Quantization::F16, 8, 0x34);
        assert!(matches!(
            admit_owned_v2_fixture(&path, &wrong_generation),
            Err(FsviAdmissionError::ReindexRequired(FsviReindexRequired {
                reason: FsviReindexReason::GenerationMismatch,
                ..
            }))
        ));

        let wrong_storage = fsvi_v2_binding("v2-exact", 4, Quantization::F32, 7, 0x33);
        assert!(matches!(
            admit_owned_v2_fixture(&path, &wrong_storage),
            Err(FsviAdmissionError::ReindexRequired(FsviReindexRequired {
                reason: FsviReindexReason::StorageMismatch,
                ..
            }))
        ));

        let wrong_identity = fsvi_v2_binding(
            "same-dimension-different-space",
            4,
            Quantization::F16,
            7,
            0x33,
        );
        assert!(matches!(
            admit_owned_v2_fixture(&path, &wrong_identity),
            Err(FsviAdmissionError::ReindexRequired(FsviReindexRequired {
                reason: FsviReindexReason::IdentityMismatch,
                ..
            }))
        ));

        admit_owned_v2_fixture(&path, &expected).expect("control admission");
    }

    #[test]
    fn fsvi_v2_header_mutation_matrix_fails_closed() {
        let binding = fsvi_v2_binding("v2-header-matrix", 4, Quantization::F16, 9, 0x44);
        let (source_path, _) = write_v2_fixture("v2-header-matrix-source", binding);
        let source = fs::read(&source_path).expect("read source v2");
        let header_size = usize::try_from(u32::from_le_bytes(
            source[6..10].try_into().expect("header size"),
        ))
        .expect("header size fits");
        assert!(header_size > FSVI_V2_FIXED_PREFIX_BYTES + 4);

        let fixed_mutations = [
            ("binding-schema", 10usize),
            ("quantization", 12),
            ("header-flags", 13),
            ("dimension", 16),
            ("generation-schema", 36),
            ("generation-reserved", 38),
            ("generation-sequence", 40),
            ("generation-nonce", 48),
            ("bundle-fingerprint", FSVI_V2_BUNDLE_FINGERPRINT_OFFSET),
            ("space-fingerprint", FSVI_V2_SPACE_FINGERPRINT_OFFSET),
            ("producer-fingerprint", FSVI_V2_PRODUCER_FINGERPRINT_OFFSET),
            ("input-fingerprint", FSVI_V2_INPUT_FINGERPRINT_OFFSET),
            ("storage-fingerprint", FSVI_V2_STORAGE_FINGERPRINT_OFFSET),
            (
                "generation-fingerprint",
                FSVI_V2_GENERATION_FINGERPRINT_OFFSET,
            ),
        ];
        for (name, offset) in fixed_mutations {
            let path = temp_index_path(&format!("v2-header-{name}"));
            let mut mutated = source.clone();
            mutated[offset] ^= 0x01;
            refresh_v2_header_crc(&mut mutated);
            fs::write(&path, mutated).expect("write header mutation");
            assert_inspection_corrupted(&path);
        }

        let canonical_path = temp_index_path("v2-header-canonical");
        let mut canonical_mutation = source;
        canonical_mutation[FSVI_V2_FIXED_PREFIX_BYTES] ^= 0x01;
        refresh_v2_header_crc(&mut canonical_mutation);
        fs::write(&canonical_path, canonical_mutation).expect("write canonical mutation");
        assert_inspection_corrupted(&canonical_path);
    }

    #[test]
    fn fsvi_v2_magic_version_and_crc_mutations_fail_closed() {
        let binding = fsvi_v2_binding("v2-magic-version-crc", 4, Quantization::F16, 55, 0xaf);
        let (source_path, expected) = write_v2_fixture("v2-magic-version-crc-source", binding);
        let source = fs::read(&source_path).expect("read source v2");
        let header_size = usize::try_from(u32::from_le_bytes(
            source[6..10].try_into().expect("header size"),
        ))
        .expect("header size fits");

        let magic_path = temp_index_path("v2-magic-corruption");
        let mut magic = source.clone();
        magic[0] ^= 0x01;
        fs::write(&magic_path, magic).expect("write magic mutation");
        assert_owned_admission_corrupted(&magic_path, &expected);

        let version_path = temp_index_path("v2-version-upgrade");
        let mut version = source.clone();
        version[4..6].copy_from_slice(&(FSVI_V2_VERSION + 1).to_le_bytes());
        fs::write(&version_path, version).expect("write future-version mutation");
        assert!(matches!(
            admit_owned_v2_fixture(&version_path, &expected),
            Err(FsviAdmissionError::UpgradeRequired(FsviUpgradeRequired {
                found_version,
                supported_version: FSVI_V2_VERSION,
            })) if found_version == FSVI_V2_VERSION + 1
        ));

        let crc_path = temp_index_path("v2-header-crc-corruption");
        let mut crc = source;
        crc[header_size - 1] ^= 0x01;
        fs::write(&crc_path, crc).expect("write header CRC mutation");
        assert_owned_admission_corrupted(&crc_path, &expected);
    }

    #[test]
    fn fsvi_v2_complete_space_parser_rejects_suffix_and_dimension_drift() {
        let binding = fsvi_v2_binding("v2-complete-space", 4, Quantization::F16, 9, 0x45);
        let path = temp_index_path("v2-complete-space");

        let mut suffixed = binding.space_canonical_bytes.clone();
        suffixed.push(0);
        assert!(matches!(
            parse_complete_space_identity(&path, &suffixed, 4, binding.input_fingerprint,),
            Err(SearchError::IndexCorrupted { .. })
        ));

        let mut wrong_dimension = binding.frozen_identity.identity.space.clone();
        wrong_dimension.dimension = 5;
        assert!(matches!(
            parse_complete_space_identity(
                &path,
                &wrong_dimension.canonical_bytes(),
                4,
                binding.input_fingerprint,
            ),
            Err(SearchError::IndexCorrupted { .. })
        ));
    }

    #[test]
    fn fsvi_v2_complete_space_parser_round_trips_semantic_and_projection_branches() {
        let path = temp_index_path("v2-complete-space-semantic");
        let semantic = semantic_fsvi_v2_binding("semantic-space", 8, 9, 0x46);
        let parsed = parse_complete_space_identity(
            &path,
            &semantic.space_canonical_bytes,
            8,
            semantic.input_fingerprint,
        )
        .expect("complete semantic identity parses");
        assert_eq!(parsed.0, "semantic-space");
        assert_eq!(parsed.1, "explicit-test-v1");
        assert_eq!(
            parsed.2,
            semantic.frozen_identity.identity.space.output_normalization
        );

        let projected_identity = semantic
            .frozen_identity
            .identity
            .derive_projection(4, "first-four-components", "l2-after-projection")
            .expect("derive semantic projection");
        let projected = FsviV2IdentityBinding::new(
            ArtifactGenerationIdentityV1::new(10, [0x47; 16]).expect("valid projected generation"),
            projected_identity
                .freeze()
                .expect("freeze projected identity"),
        )
        .expect("valid projected FSVI v2 binding");
        let parsed = parse_complete_space_identity(
            &path,
            &projected.space_canonical_bytes,
            4,
            projected.input_fingerprint,
        )
        .expect("complete projected identity parses");
        assert_eq!(parsed.0, "semantic-space");
        assert_eq!(parsed.2, "l2-after-projection");
    }

    #[test]
    fn fsvi_v2_content_mutation_matrix_fails_admission() {
        let binding = fsvi_v2_binding("v2-content-matrix", 4, Quantization::F16, 10, 0x55);
        let (source_path, expected) = write_v2_fixture("v2-content-matrix-source", binding);
        let source = fs::read(&source_path).expect("read source v2");
        let inspected = VectorIndex::inspect(&source_path).expect("inspect source");
        assert!(matches!(&inspected, FsviInspection::V2IdentityComplete(_)));
        let FsviInspection::V2IdentityComplete(metadata) = inspected else {
            return;
        };
        let identity = metadata.identity_v2.as_ref().expect("v2 metadata");
        let header_size = identity.header_size;
        let vectors_offset =
            usize::try_from(metadata.vectors_offset).expect("vector offset fits usize");
        let strings_offset = header_size + metadata.record_count * RECORD_SIZE_BYTES;
        let string_bytes = "doc-alpha".len() + "doc-beta".len();
        let padding_offset = strings_offset + string_bytes;
        assert!(
            padding_offset < vectors_offset,
            "fixture must include padding"
        );

        let content_mutations = [
            ("record-flags", header_size + 14),
            ("document-id", strings_offset),
            ("alignment-padding", padding_offset),
            ("vector-slab", vectors_offset),
        ];
        for (name, offset) in content_mutations {
            let path = temp_index_path(&format!("v2-content-{name}"));
            let mut mutated = source.clone();
            mutated[offset] ^= 0x01;
            fs::write(&path, mutated).expect("write content mutation");
            assert_owned_admission_corrupted(&path, &expected);
        }

        for (name, offset) in [
            ("docset-digest", FSVI_V2_DOCSET_DIGEST_OFFSET),
            ("vector-digest", FSVI_V2_VECTOR_DIGEST_OFFSET),
        ] {
            let path = temp_index_path(&format!("v2-content-{name}"));
            let mut mutated = source.clone();
            mutated[offset] ^= 0x01;
            refresh_v2_header_crc(&mut mutated);
            fs::write(&path, mutated).expect("write digest mutation");
            assert_owned_admission_corrupted(&path, &expected);
        }

        let trailing_path = temp_index_path("v2-content-trailing");
        let mut trailing = source.clone();
        trailing.push(0);
        fs::write(&trailing_path, trailing).expect("write trailing byte");
        assert_owned_admission_corrupted(&trailing_path, &expected);

        let truncated_path = temp_index_path("v2-content-truncated");
        fs::write(&truncated_path, &source[..source.len() - 1]).expect("write truncated vector");
        assert_owned_admission_corrupted(&truncated_path, &expected);

        let unaligned_path = temp_index_path("v2-content-unaligned-vector-slab");
        let mut unaligned = source.clone();
        let unaligned_vectors_offset = vectors_offset
            .checked_sub(1)
            .expect("fixture vector offset has alignment padding");
        assert!(
            unaligned_vectors_offset >= padding_offset,
            "fixture must retain a valid string table when one padding byte is removed"
        );
        unaligned.remove(unaligned_vectors_offset);
        unaligned[28..36].copy_from_slice(
            &u64::try_from(unaligned_vectors_offset)
                .expect("unaligned vector offset fits u64")
                .to_le_bytes(),
        );
        refresh_v2_header_crc(&mut unaligned);
        fs::write(&unaligned_path, unaligned).expect("write unaligned vector slab");
        assert_owned_admission_corrupted(&unaligned_path, &expected);

        #[cfg(any(target_os = "linux", target_os = "android"))]
        {
            let wal_path = wal::wal_path_for(&source_path);
            fs::write(&wal_path, b"live-sidecar").expect("write live WAL sidecar");
            let sidecar_before = fs::read(&wal_path).expect("read sidecar before rejection");
            assert_snapshot_rejection(
                VectorIndex::open_admitted_v2(&source_path, &expected),
                FsviSnapshotRejectionReason::PublishedWalPresent,
            );
            assert_eq!(
                fs::read(&wal_path).expect("read preserved sidecar"),
                sidecar_before
            );
        }
    }

    #[test]
    fn fsvi_v2_owner_rejects_invalid_utf8_and_resealed_duplicate_document_ids() {
        let binding = fsvi_v2_binding(
            "v2-record-identity-corruption",
            4,
            Quantization::F16,
            11,
            0x66,
        );
        let path = temp_index_path("v2-record-identity-corruption");
        let mut writer = VectorIndex::create_v2(&path, binding.clone()).expect("create v2 fixture");
        writer
            .write_record("aa-owner", &[1.0, 0.0, 0.0, 0.0])
            .expect("write first equal-length id");
        writer
            .write_record("bb-owner", &[0.0, 1.0, 0.0, 0.0])
            .expect("write second equal-length id");
        writer.finish().expect("finish v2 fixture");

        let source = fs::read(&path).expect("read fixture bytes");
        let header_size = usize::try_from(u32::from_le_bytes(
            source[6..10].try_into().expect("header size"),
        ))
        .expect("header size fits");
        let strings_offset = header_size + (2 * RECORD_SIZE_BYTES);
        let first_record = header_size;
        let second_record = first_record + RECORD_SIZE_BYTES;
        let first_id_offset = usize::try_from(u32::from_le_bytes(
            source[first_record + 8..first_record + 12]
                .try_into()
                .expect("first id offset"),
        ))
        .expect("first id offset fits");
        let second_id_offset = usize::try_from(u32::from_le_bytes(
            source[second_record + 8..second_record + 12]
                .try_into()
                .expect("second id offset"),
        ))
        .expect("second id offset fits");
        let first_id_len = usize::from(u16::from_le_bytes(
            source[first_record + 12..first_record + 14]
                .try_into()
                .expect("first id length"),
        ));
        let second_id_len = usize::from(u16::from_le_bytes(
            source[second_record + 12..second_record + 14]
                .try_into()
                .expect("second id length"),
        ));
        assert_eq!(
            first_id_len, second_id_len,
            "fixture must make a duplicate-ID mutation preserve the string layout"
        );

        let mut invalid_utf8 = source.clone();
        invalid_utf8[strings_offset + first_id_offset] = 0xff;
        assert!(matches!(
            ValidatedFsviBytes::from_arc(Arc::<[u8]>::from(invalid_utf8), &binding),
            Err(FsviAdmissionError::Index(
                SearchError::IndexCorrupted { .. }
            ))
        ));

        let mut duplicate = source;
        let first_id = duplicate
            [strings_offset + first_id_offset..strings_offset + first_id_offset + first_id_len]
            .to_vec();
        duplicate
            [strings_offset + second_id_offset..strings_offset + second_id_offset + second_id_len]
            .copy_from_slice(&first_id);
        duplicate[second_record..second_record + 8]
            .copy_from_slice(&fnv1a_hash(&first_id).to_le_bytes());

        let mut docset_hasher = Sha256::new();
        update_digest_domain(&mut docset_hasher, ORDERED_DOCSET_DIGEST_DOMAIN);
        docset_hasher.update(2_u64.to_be_bytes());
        for record_offset in [first_record, second_record] {
            let id_offset = usize::try_from(u32::from_le_bytes(
                duplicate[record_offset + 8..record_offset + 12]
                    .try_into()
                    .expect("duplicate id offset"),
            ))
            .expect("duplicate id offset fits");
            let id_len = usize::from(u16::from_le_bytes(
                duplicate[record_offset + 12..record_offset + 14]
                    .try_into()
                    .expect("duplicate id length"),
            ));
            docset_hasher.update(u64::try_from(id_len).expect("id length fits").to_be_bytes());
            docset_hasher.update(
                &duplicate[strings_offset + id_offset..strings_offset + id_offset + id_len],
            );
        }
        let duplicate_docset_digest: [u8; SHA256_BYTES] = docset_hasher.finalize().into();
        duplicate[FSVI_V2_DOCSET_DIGEST_OFFSET..FSVI_V2_DOCSET_DIGEST_OFFSET + SHA256_BYTES]
            .copy_from_slice(&duplicate_docset_digest);
        refresh_v2_header_crc(&mut duplicate);
        assert_eq!(
            &duplicate[FSVI_V2_DOCSET_DIGEST_OFFSET..FSVI_V2_DOCSET_DIGEST_OFFSET + SHA256_BYTES],
            duplicate_docset_digest.as_slice(),
            "fixture must preserve both the ordered docset digest and header CRC"
        );

        assert!(matches!(
            ValidatedFsviBytes::from_arc(Arc::<[u8]>::from(duplicate), &binding),
            Err(FsviAdmissionError::Index(
                SearchError::IndexCorrupted { .. }
            ))
        ));
    }

    #[test]
    fn fsvi_v2_owner_rejects_resealed_noncanonical_document_id_order() {
        let binding = fsvi_v2_binding("v2-record-order-corruption", 4, Quantization::F16, 12, 0x67);
        let path = temp_index_path("v2-record-order-corruption");
        let mut writer = VectorIndex::create_v2(&path, binding.clone()).expect("create v2 fixture");
        writer
            .write_record("aa-order", &[1.0, 0.0, 0.0, 0.0])
            .expect("write first equal-length id");
        writer
            .write_record("bb-order", &[0.0, 1.0, 0.0, 0.0])
            .expect("write second equal-length id");
        writer.finish().expect("finish v2 fixture");

        let mut bytes = fs::read(&path).expect("read fixture bytes");
        let header_size = usize::try_from(u32::from_le_bytes(
            bytes[6..10].try_into().expect("header size"),
        ))
        .expect("header size fits");
        let records_offset = header_size;
        let strings_offset = header_size + (2 * RECORD_SIZE_BYTES);
        let first_record = records_offset;
        let second_record = first_record + RECORD_SIZE_BYTES;
        let first_id_offset = usize::try_from(u32::from_le_bytes(
            bytes[first_record + 8..first_record + 12]
                .try_into()
                .expect("first id offset"),
        ))
        .expect("first id offset fits");
        let second_id_offset = usize::try_from(u32::from_le_bytes(
            bytes[second_record + 8..second_record + 12]
                .try_into()
                .expect("second id offset"),
        ))
        .expect("second id offset fits");
        let first_id_len = usize::from(u16::from_le_bytes(
            bytes[first_record + 12..first_record + 14]
                .try_into()
                .expect("first id length"),
        ));
        let second_id_len = usize::from(u16::from_le_bytes(
            bytes[second_record + 12..second_record + 14]
                .try_into()
                .expect("second id length"),
        ));
        assert_eq!(
            first_id_len, second_id_len,
            "fixture needs equal-length ids"
        );

        let first_id = bytes
            [strings_offset + first_id_offset..strings_offset + first_id_offset + first_id_len]
            .to_vec();
        let second_id = bytes
            [strings_offset + second_id_offset..strings_offset + second_id_offset + second_id_len]
            .to_vec();
        bytes[strings_offset + first_id_offset..strings_offset + first_id_offset + first_id_len]
            .copy_from_slice(&second_id);
        bytes[strings_offset + second_id_offset..strings_offset + second_id_offset + second_id_len]
            .copy_from_slice(&first_id);
        bytes[first_record..first_record + 8]
            .copy_from_slice(&fnv1a_hash(&second_id).to_le_bytes());
        bytes[second_record..second_record + 8]
            .copy_from_slice(&fnv1a_hash(&first_id).to_le_bytes());

        let mut docset_hasher = Sha256::new();
        update_digest_domain(&mut docset_hasher, ORDERED_DOCSET_DIGEST_DOMAIN);
        docset_hasher.update(2_u64.to_be_bytes());
        for (id_offset, id_len) in [
            (first_id_offset, first_id_len),
            (second_id_offset, second_id_len),
        ] {
            docset_hasher.update(u64::try_from(id_len).expect("id length fits").to_be_bytes());
            docset_hasher
                .update(&bytes[strings_offset + id_offset..strings_offset + id_offset + id_len]);
        }
        let docset_digest: [u8; SHA256_BYTES] = docset_hasher.finalize().into();
        bytes[FSVI_V2_DOCSET_DIGEST_OFFSET..FSVI_V2_DOCSET_DIGEST_OFFSET + SHA256_BYTES]
            .copy_from_slice(&docset_digest);
        refresh_v2_header_crc(&mut bytes);

        assert!(matches!(
            ValidatedFsviBytes::from_arc(Arc::<[u8]>::from(bytes), &binding),
            Err(FsviAdmissionError::Index(
                SearchError::IndexCorrupted { .. }
            ))
        ));
    }

    #[test]
    fn fsvi_v2_writer_refuses_to_publish_beside_an_existing_wal() {
        let path = temp_index_path("v2-writer-existing-wal");
        let binding = fsvi_v2_binding("v2-writer-existing-wal", 4, Quantization::F16, 11, 0x65);
        let mut writer = VectorIndex::create_v2(&path, binding).expect("create v2 writer");
        writer
            .write_record("doc", &[1.0, 0.0, 0.0, 0.0])
            .expect("write record");
        let wal_path = wal::wal_path_for(&path);
        fs::write(&wal_path, b"stale-wal").expect("write stale WAL");

        let error = writer
            .finish()
            .expect_err("v2 publication must refuse every existing WAL sidecar");
        assert!(matches!(
            error,
            SearchError::InvalidConfig { ref field, .. } if field == "fsvi_v2.wal_sidecar"
        ));
        assert!(
            !path.exists(),
            "a rejected v2 generation must not publish its target"
        );
        assert!(
            wal_path.exists(),
            "refusal must preserve the pre-existing WAL for operator recovery"
        );
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    #[test]
    fn completed_sibling_publication_uses_sealed_bytes_and_preserves_evidence() {
        let directory = tempfile::tempdir().expect("private publication directory");
        let destination = directory.path().join("current.fsvi");
        let completed_sibling = directory.path().join("completed.fsvi");
        let binding = fsvi_v2_binding(
            "completed-sibling-publication",
            4,
            Quantization::F16,
            31,
            0x91,
        );

        let mut old_writer =
            VectorIndex::create(&destination, "legacy-space", 4).expect("legacy writer");
        old_writer
            .write_record("old-doc", &[0.0, 0.0, 1.0, 0.0])
            .expect("old record");
        old_writer.finish().expect("finish old generation");
        let destination_wal = wal::wal_path_for(&destination);
        fs::write(&destination_wal, b"stale destination WAL").expect("write stale WAL");

        let mut completed_writer =
            VectorIndex::create_v2(&completed_sibling, binding.clone()).expect("v2 writer");
        completed_writer
            .write_record("doc-alpha", &[1.0, 0.0, 0.0, 0.0])
            .expect("write alpha");
        completed_writer
            .write_record("doc-beta", &[0.0, 1.0, 0.0, 0.0])
            .expect("write beta");
        completed_writer.finish().expect("finish completed sibling");
        let completed_bytes = fs::read(&completed_sibling).expect("read completed evidence");
        let completed_owner = ValidatedFsviBytes::open_published(&completed_sibling, &binding)
            .expect("admit completed evidence");
        let expected_witness = completed_owner.witness().clone();

        let published = ValidatedFsviBytes::publish_completed_sibling(
            &destination,
            &completed_sibling,
            &binding,
        )
        .expect("publish exact completed bytes");

        assert_eq!(published.witness(), &expected_witness);
        assert!(published.published_wal_absent());
        assert_eq!(
            fs::read(&destination).expect("read published generation"),
            completed_bytes
        );
        assert_eq!(
            fs::read(&completed_sibling).expect("completed evidence remains readable"),
            completed_bytes
        );
        assert!(
            !destination_wal.exists(),
            "stale destination WAL must be removed only after main publication"
        );
        let hits = published
            .search_top_k(&[1.0, 0.0, 0.0, 0.0], 1, None)
            .expect("search exact published owner");
        assert_eq!(hits[0].doc_id, "doc-alpha");
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    #[test]
    fn completed_sibling_alias_path_is_rejected_without_touching_evidence() {
        let directory = tempfile::tempdir().expect("private publication directory");
        let completed_sibling = directory.path().join("completed.fsvi");
        let destination_alias = directory.path().join(".").join("completed.fsvi");
        let binding = fsvi_v2_binding("completed-sibling-alias", 4, Quantization::F16, 36, 0x96);

        let mut writer =
            VectorIndex::create_v2(&completed_sibling, binding.clone()).expect("v2 writer");
        writer
            .write_record("doc", &[1.0, 0.0, 0.0, 0.0])
            .expect("write record");
        writer.finish().expect("finish completed sibling");
        let completed_bytes = fs::read(&completed_sibling).expect("snapshot completed evidence");
        let entries_before = directory_entry_names(directory.path());

        let error = ValidatedFsviBytes::publish_completed_sibling(
            &destination_alias,
            &completed_sibling,
            &binding,
        )
        .expect_err("same-inode alias must be rejected");
        assert!(matches!(
            error,
            FsviAdmissionError::Index(SearchError::InvalidConfig {
                ref field,
                ref reason,
                ..
            }) if field == "fsvi_v2.completed_sibling"
                && reason.contains("same file")
        ));
        assert_eq!(
            fs::read(&completed_sibling).expect("completed evidence remains"),
            completed_bytes
        );
        assert_eq!(directory_entry_names(directory.path()), entries_before);
        let reopened = ValidatedFsviBytes::open_published(&completed_sibling, &binding)
            .expect("completed evidence remains admissible");
        let expected_digest: [u8; SHA256_BYTES] = Sha256::digest(&completed_bytes).into();
        assert_eq!(reopened.witness().whole_image_sha256, expected_digest);
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    #[test]
    fn completed_sibling_cannot_alias_destination_wal_path() {
        let directory = tempfile::tempdir().expect("private publication directory");
        let destination = directory.path().join("current.fsvi");
        let completed_sibling = wal::wal_path_for(&destination);
        let binding = fsvi_v2_binding(
            "completed-sibling-wal-alias",
            4,
            Quantization::F16,
            38,
            0x98,
        );

        let mut old_writer =
            VectorIndex::create(&destination, "legacy-space", 4).expect("legacy writer");
        old_writer
            .write_record("old-doc", &[0.0, 0.0, 1.0, 0.0])
            .expect("old record");
        old_writer.finish().expect("finish old generation");

        let mut writer =
            VectorIndex::create_v2(&completed_sibling, binding.clone()).expect("v2 writer");
        writer
            .write_record("new-doc", &[1.0, 0.0, 0.0, 0.0])
            .expect("write record");
        writer.finish().expect("finish completed sibling");
        let old_main_bytes = fs::read(&destination).expect("snapshot old main");
        let completed_bytes = fs::read(&completed_sibling).expect("snapshot completed evidence");
        let entries_before = directory_entry_names(directory.path());

        let error = ValidatedFsviBytes::publish_completed_sibling(
            &destination,
            &completed_sibling,
            &binding,
        )
        .expect_err("completed evidence at the WAL pathname must be rejected");
        assert!(matches!(
            error,
            FsviAdmissionError::Index(SearchError::InvalidConfig {
                ref field,
                ref reason,
                ..
            }) if field == "fsvi_v2.completed_sibling"
                && reason.contains("destination WAL")
        ));
        assert_eq!(
            fs::read(&destination).expect("old main remains"),
            old_main_bytes
        );
        assert_eq!(
            fs::read(&completed_sibling).expect("completed evidence remains"),
            completed_bytes
        );
        assert_eq!(directory_entry_names(directory.path()), entries_before);
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    #[test]
    fn rejected_completed_sibling_leaves_old_main_and_wal_untouched() {
        let directory = tempfile::tempdir().expect("private publication directory");
        let destination = directory.path().join("current.fsvi");
        let completed_sibling = directory.path().join("completed.fsvi");
        let actual_binding =
            fsvi_v2_binding_with_input_variant("same-model", 4, 41, 0xa1, "actual-chunking");
        let expected_binding =
            fsvi_v2_binding_with_input_variant("same-model", 4, 41, 0xa1, "different-chunking");

        let mut old_writer =
            VectorIndex::create(&destination, "legacy-space", 4).expect("legacy writer");
        old_writer
            .write_record("old-doc", &[0.0, 0.0, 1.0, 0.0])
            .expect("old record");
        old_writer.finish().expect("finish old generation");
        let destination_wal = wal::wal_path_for(&destination);
        fs::write(&destination_wal, b"committed old-generation WAL").expect("write old WAL");
        let old_main_bytes = fs::read(&destination).expect("snapshot old main");
        let old_wal_bytes = fs::read(&destination_wal).expect("snapshot old WAL");

        VectorIndex::create_v2(&completed_sibling, actual_binding)
            .expect("v2 writer")
            .finish()
            .expect("finish completed sibling");
        let completed_bytes = fs::read(&completed_sibling).expect("snapshot completed sibling");
        let entries_before = directory_entry_names(directory.path());
        let destination_before = stable_file_identity(
            &fs::symlink_metadata(&destination).expect("destination metadata before rejection"),
        );
        let destination_wal_before = stable_file_identity(
            &fs::symlink_metadata(&destination_wal).expect("WAL metadata before rejection"),
        );
        let completed_before = stable_file_identity(
            &fs::symlink_metadata(&completed_sibling)
                .expect("completed evidence metadata before rejection"),
        );
        let parent_before = stable_file_identity(
            &fs::symlink_metadata(directory.path()).expect("parent metadata before rejection"),
        );

        assert!(matches!(
            ValidatedFsviBytes::publish_completed_sibling(
                &destination,
                &completed_sibling,
                &expected_binding,
            ),
            Err(FsviAdmissionError::ReindexRequired(FsviReindexRequired {
                reason: FsviReindexReason::IdentityMismatch,
                ..
            }))
        ));
        let destination_after = stable_file_identity(
            &fs::symlink_metadata(&destination).expect("destination metadata after rejection"),
        );
        let destination_wal_after = stable_file_identity(
            &fs::symlink_metadata(&destination_wal).expect("WAL metadata after rejection"),
        );
        let completed_after = stable_file_identity(
            &fs::symlink_metadata(&completed_sibling)
                .expect("completed evidence metadata after rejection"),
        );
        let parent_after = stable_file_identity(
            &fs::symlink_metadata(directory.path()).expect("parent metadata after rejection"),
        );
        assert_eq!(destination_after, destination_before);
        assert_eq!(destination_wal_after, destination_wal_before);
        assert_eq!(completed_after, completed_before);
        assert_eq!(parent_after, parent_before);
        assert_eq!(directory_entry_names(directory.path()), entries_before);
        assert_eq!(
            fs::read(&destination).expect("old main remains"),
            old_main_bytes
        );
        assert_eq!(
            fs::read(&destination_wal).expect("old WAL remains"),
            old_wal_bytes
        );
        assert_eq!(
            fs::read(&completed_sibling).expect("completed evidence remains"),
            completed_bytes
        );
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    #[test]
    fn pre_replace_failure_leaves_old_generation_and_completed_evidence_untouched() {
        let directory = tempfile::tempdir().expect("private publication directory");
        let destination = directory.path().join("current.fsvi");
        let completed_sibling = directory.path().join("completed.fsvi");
        let binding = fsvi_v2_binding("pre-replace-failure", 4, Quantization::F16, 44, 0xa4);

        let mut old_writer =
            VectorIndex::create(&destination, "legacy-space", 4).expect("legacy writer");
        old_writer
            .write_record("old-doc", &[0.0, 0.0, 1.0, 0.0])
            .expect("old record");
        old_writer.finish().expect("finish old generation");
        let destination_wal = wal::wal_path_for(&destination);
        fs::write(&destination_wal, b"committed old-generation WAL").expect("write old WAL");
        let old_main_bytes = fs::read(&destination).expect("snapshot old main");
        let old_wal_bytes = fs::read(&destination_wal).expect("snapshot old WAL");

        VectorIndex::create_v2(&completed_sibling, binding.clone())
            .expect("v2 writer")
            .finish()
            .expect("finish completed sibling");
        let completed_bytes = fs::read(&completed_sibling).expect("snapshot completed sibling");

        let error = ValidatedFsviBytes::publish_completed_sibling_with_hooks(
            &destination,
            &completed_sibling,
            &binding,
            |_| Ok(()),
            || {
                Err(SearchError::Cancelled {
                    phase: "before-fsvi-main-replace".to_owned(),
                    reason: "injected publication interruption".to_owned(),
                })
            },
            || Ok(()),
            || Ok(()),
        )
        .expect_err("injected boundary must stop before destination replacement");
        assert!(matches!(
            error,
            FsviAdmissionError::Index(SearchError::Cancelled { ref phase, .. })
                if phase == "before-fsvi-main-replace"
        ));
        assert_eq!(
            fs::read(&destination).expect("old main remains"),
            old_main_bytes
        );
        assert_eq!(
            fs::read(&destination_wal).expect("old WAL remains"),
            old_wal_bytes
        );
        assert_eq!(
            fs::read(&completed_sibling).expect("completed evidence remains"),
            completed_bytes
        );
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    #[test]
    fn corrupt_durable_temp_is_rejected_before_old_generation_is_touched() {
        let directory = tempfile::tempdir().expect("private publication directory");
        let destination = directory.path().join("current.fsvi");
        let completed_sibling = directory.path().join("completed.fsvi");
        let binding = fsvi_v2_binding(
            "pre-publish-temp-validation",
            4,
            Quantization::F16,
            46,
            0xa6,
        );

        let mut old_writer =
            VectorIndex::create(&destination, "legacy-space", 4).expect("legacy writer");
        old_writer
            .write_record("old-doc", &[0.0, 0.0, 1.0, 0.0])
            .expect("old record");
        old_writer.finish().expect("finish old generation");
        let destination_wal = wal::wal_path_for(&destination);
        fs::write(&destination_wal, b"committed old-generation WAL").expect("write old WAL");
        let old_main_bytes = fs::read(&destination).expect("snapshot old main");
        let old_wal_bytes = fs::read(&destination_wal).expect("snapshot old WAL");

        VectorIndex::create_v2(&completed_sibling, binding.clone())
            .expect("v2 writer")
            .finish()
            .expect("finish completed sibling");
        let completed_bytes = fs::read(&completed_sibling).expect("snapshot completed sibling");

        assert!(matches!(
            ValidatedFsviBytes::publish_completed_sibling_with_hooks(
                &destination,
                &completed_sibling,
                &binding,
                |temporary_path| {
                    let mut corrupted = OpenOptions::new()
                        .write(true)
                        .truncate(true)
                        .open(temporary_path)?;
                    corrupted.write_all(&FSVI_MAGIC)?;
                    corrupted.sync_all()?;
                    Ok(())
                },
                || Ok(()),
                || Ok(()),
                || Ok(()),
            ),
            Err(FsviAdmissionError::Index(
                SearchError::IndexCorrupted { .. }
            ))
        ));
        assert_eq!(
            fs::read(&destination).expect("old main remains"),
            old_main_bytes
        );
        assert_eq!(
            fs::read(&destination_wal).expect("old WAL remains"),
            old_wal_bytes
        );
        assert_eq!(
            fs::read(&completed_sibling).expect("completed evidence remains"),
            completed_bytes
        );
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    #[test]
    fn post_main_sync_failure_leaves_v2_plus_wal_fail_closed() {
        let directory = tempfile::tempdir().expect("private publication directory");
        let destination = directory.path().join("current.fsvi");
        let completed_sibling = directory.path().join("completed.fsvi");
        let binding = fsvi_v2_binding("post-main-sync-failure", 4, Quantization::F16, 51, 0xb1);

        let mut old_writer =
            VectorIndex::create(&destination, "legacy-space", 4).expect("legacy writer");
        old_writer
            .write_record("old-doc", &[0.0, 0.0, 1.0, 0.0])
            .expect("old record");
        old_writer.finish().expect("finish old generation");
        let destination_wal = wal::wal_path_for(&destination);
        fs::write(&destination_wal, b"committed old-generation WAL").expect("write old WAL");
        let old_wal_bytes = fs::read(&destination_wal).expect("snapshot old WAL");

        let mut completed_writer =
            VectorIndex::create_v2(&completed_sibling, binding.clone()).expect("v2 writer");
        completed_writer
            .write_record("new-doc", &[1.0, 0.0, 0.0, 0.0])
            .expect("new record");
        completed_writer.finish().expect("finish completed sibling");
        let completed_bytes = fs::read(&completed_sibling).expect("snapshot completed sibling");

        let error = ValidatedFsviBytes::publish_completed_sibling_with_hooks(
            &destination,
            &completed_sibling,
            &binding,
            |_| Ok(()),
            || Ok(()),
            || {
                Err(SearchError::Cancelled {
                    phase: "after-fsvi-main-sync".to_owned(),
                    reason: "injected publication interruption".to_owned(),
                })
            },
            || Ok(()),
        )
        .expect_err("injected boundary must stop before WAL removal");
        assert!(matches!(
            error,
            FsviAdmissionError::Index(SearchError::Cancelled { ref phase, .. })
                if phase == "after-fsvi-main-sync"
        ));
        assert_eq!(
            fs::read(&destination).expect("new v2 main remains durable"),
            completed_bytes
        );
        assert_eq!(
            fs::read(&completed_sibling).expect("completed evidence remains"),
            completed_bytes
        );
        assert_eq!(
            fs::read(&destination_wal).expect("old WAL remains fail-closed"),
            old_wal_bytes
        );
        assert_snapshot_rejection(
            ValidatedFsviBytes::open_published(&destination, &binding),
            FsviSnapshotRejectionReason::PublishedWalPresent,
        );
        assert!(matches!(
            VectorIndex::inspect(&destination),
            Ok(FsviInspection::V2IdentityComplete(_))
        ));
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    #[test]
    fn post_wal_sync_failure_leaves_exact_admissible_v2_generation() {
        let directory = tempfile::tempdir().expect("private publication directory");
        let destination = directory.path().join("current.fsvi");
        let completed_sibling = directory.path().join("completed.fsvi");
        let binding = fsvi_v2_binding("post-wal-sync-failure", 4, Quantization::F16, 56, 0xb6);

        let mut old_writer =
            VectorIndex::create(&destination, "legacy-space", 4).expect("legacy writer");
        old_writer
            .write_record("old-doc", &[0.0, 0.0, 1.0, 0.0])
            .expect("old record");
        old_writer.finish().expect("finish old generation");
        let destination_wal = wal::wal_path_for(&destination);
        fs::write(&destination_wal, b"committed old-generation WAL").expect("write old WAL");

        let mut completed_writer =
            VectorIndex::create_v2(&completed_sibling, binding.clone()).expect("v2 writer");
        completed_writer
            .write_record("new-doc", &[1.0, 0.0, 0.0, 0.0])
            .expect("new record");
        completed_writer.finish().expect("finish completed sibling");
        let completed_bytes = fs::read(&completed_sibling).expect("snapshot completed sibling");
        let completed_owner = ValidatedFsviBytes::open_published(&completed_sibling, &binding)
            .expect("admit completed evidence");
        let completed_witness = completed_owner.witness().clone();

        let error = ValidatedFsviBytes::publish_completed_sibling_with_hooks(
            &destination,
            &completed_sibling,
            &binding,
            |_| Ok(()),
            || Ok(()),
            || Ok(()),
            || {
                Err(SearchError::Cancelled {
                    phase: "before-fsvi-final-reopen".to_owned(),
                    reason: "injected publication interruption".to_owned(),
                })
            },
        )
        .expect_err("injected boundary must stop before final exact reopen");
        assert!(matches!(
            error,
            FsviAdmissionError::Index(SearchError::Cancelled { ref phase, .. })
                if phase == "before-fsvi-final-reopen"
        ));
        assert_eq!(
            fs::read(&destination).expect("new v2 main remains durable"),
            completed_bytes
        );
        assert_eq!(
            fs::read(&completed_sibling).expect("completed evidence remains"),
            completed_bytes
        );
        assert!(
            !destination_wal.exists(),
            "WAL absence must already be durable before the final reopen boundary"
        );
        let reopened = ValidatedFsviBytes::reopen_exact(&destination, &binding, &completed_witness)
            .expect("post-WAL crash state is exact and admissible");
        assert_eq!(reopened.witness(), &completed_witness);
    }

    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    #[test]
    fn completed_sibling_publication_is_typed_and_non_mutating_without_noatime() {
        let directory = tempfile::tempdir().expect("private publication directory");
        let destination = directory.path().join("current.fsvi");
        let completed_sibling = directory.path().join("completed.fsvi");
        let binding = fsvi_v2_binding(
            "unsupported-noatime-publication",
            4,
            Quantization::F16,
            61,
            0xc1,
        );

        let mut old_writer =
            VectorIndex::create(&destination, "legacy-space", 4).expect("legacy writer");
        old_writer
            .write_record("old-doc", &[0.0, 0.0, 1.0, 0.0])
            .expect("old record");
        old_writer.finish().expect("finish old generation");
        let destination_wal = wal::wal_path_for(&destination);
        fs::write(&destination_wal, b"committed old-generation WAL").expect("write old WAL");
        let old_main_bytes = fs::read(&destination).expect("snapshot old main");
        let old_wal_bytes = fs::read(&destination_wal).expect("snapshot old WAL");

        VectorIndex::create_v2(&completed_sibling, binding.clone())
            .expect("v2 writer")
            .finish()
            .expect("finish completed sibling");
        let completed_bytes = fs::read(&completed_sibling).expect("snapshot completed sibling");
        let entries_before = directory_entry_names(directory.path());
        let destination_before = stable_file_identity(
            &fs::symlink_metadata(&destination).expect("destination metadata before rejection"),
        );
        let destination_wal_before = stable_file_identity(
            &fs::symlink_metadata(&destination_wal).expect("WAL metadata before rejection"),
        );
        let completed_before = stable_file_identity(
            &fs::symlink_metadata(&completed_sibling)
                .expect("completed evidence metadata before rejection"),
        );
        let parent_before = stable_file_identity(
            &fs::symlink_metadata(directory.path()).expect("parent metadata before rejection"),
        );

        assert_snapshot_rejection(
            ValidatedFsviBytes::publish_completed_sibling(
                &destination,
                &completed_sibling,
                &binding,
            ),
            FsviSnapshotRejectionReason::NoAtimeUnsupported,
        );
        let destination_after = stable_file_identity(
            &fs::symlink_metadata(&destination).expect("destination metadata after rejection"),
        );
        let destination_wal_after = stable_file_identity(
            &fs::symlink_metadata(&destination_wal).expect("WAL metadata after rejection"),
        );
        let completed_after = stable_file_identity(
            &fs::symlink_metadata(&completed_sibling)
                .expect("completed evidence metadata after rejection"),
        );
        let parent_after = stable_file_identity(
            &fs::symlink_metadata(directory.path()).expect("parent metadata after rejection"),
        );
        assert_eq!(destination_after, destination_before);
        assert_eq!(destination_wal_after, destination_wal_before);
        assert_eq!(completed_after, completed_before);
        assert_eq!(parent_after, parent_before);
        assert_eq!(directory_entry_names(directory.path()), entries_before);
        assert_eq!(
            fs::read(&destination).expect("old main remains"),
            old_main_bytes
        );
        assert_eq!(
            fs::read(&destination_wal).expect("old WAL remains"),
            old_wal_bytes
        );
        assert_eq!(
            fs::read(&completed_sibling).expect("completed evidence remains"),
            completed_bytes
        );
    }

    #[test]
    fn fsvi_v2_writer_rejects_ambiguous_records_and_invalid_bindings() {
        let duplicate_path = temp_index_path("v2-duplicate");
        let binding = fsvi_v2_binding("v2-writer-guard", 4, Quantization::F16, 11, 0x66);
        let mut duplicate =
            VectorIndex::create_v2(&duplicate_path, binding).expect("duplicate writer");
        duplicate
            .write_record("same", &[1.0, 0.0, 0.0, 0.0])
            .expect("first duplicate");
        duplicate
            .write_record("same", &[0.0, 1.0, 0.0, 0.0])
            .expect("second duplicate");
        assert!(matches!(
            duplicate.finish(),
            Err(SearchError::InvalidConfig { field, .. }) if field == "doc_id"
        ));

        let empty_path = temp_index_path("v2-empty-doc-id");
        let binding = fsvi_v2_binding("v2-writer-guard", 4, Quantization::F16, 12, 0x67);
        let mut empty = VectorIndex::create_v2(&empty_path, binding).expect("empty-id writer");
        empty
            .write_record("", &[1.0, 0.0, 0.0, 0.0])
            .expect("record is rejected atomically at finish");
        assert!(matches!(
            empty.finish(),
            Err(SearchError::InvalidConfig { field, .. }) if field == "doc_id"
        ));

        let mut wrong_format =
            frankensearch_core::generation::EmbeddingIdentityBundleV1::explicit_test_model(
                "wrong-format",
                4,
            );
        wrong_format.storage.format = "fsvi-v1".to_owned();
        wrong_format.storage.quantization = QuantizationFormat::F16;
        wrong_format.storage.endianness = "little-endian".to_owned();
        let generation =
            ArtifactGenerationIdentityV1::new(1, [0x70; 16]).expect("valid generation");
        assert!(
            FsviV2IdentityBinding::new(
                generation,
                wrong_format
                    .freeze()
                    .expect("valid non-v2 storage identity")
            )
            .is_err()
        );

        let mut unsupported =
            frankensearch_core::generation::EmbeddingIdentityBundleV1::explicit_test_model(
                "unsupported-quantization",
                4,
            );
        unsupported.storage.format = "fsvi-v2".to_owned();
        unsupported.storage.quantization = QuantizationFormat::Int8;
        unsupported.storage.endianness = "little-endian".to_owned();
        assert!(
            FsviV2IdentityBinding::new(
                generation,
                unsupported
                    .freeze()
                    .expect("valid but unsupported storage identity")
            )
            .is_err()
        );

        let mut frozen =
            frankensearch_core::generation::EmbeddingIdentityBundleV1::explicit_test_model(
                "noncanonical",
                4,
            );
        frozen.storage.format = "fsvi-v2".to_owned();
        frozen.storage.quantization = QuantizationFormat::F16;
        frozen.storage.endianness = "little-endian".to_owned();
        let mut frozen = frozen.freeze().expect("valid frozen identity");
        frozen.canonical_bytes.push(0);
        assert!(FsviV2IdentityBinding::new(generation, frozen).is_err());

        let invalid_generation = ArtifactGenerationIdentityV1 {
            schema_version: 1,
            sequence: 1,
            nonce: [0; 16],
        };
        let valid_binding = fsvi_v2_binding("v2-generation-guard", 4, Quantization::F16, 1, 0x77);
        assert!(
            FsviV2IdentityBinding::new(invalid_generation, valid_binding.frozen_identity().clone())
                .is_err()
        );
    }

    #[test]
    fn round_trip_f16_with_revision_and_lookup() {
        let path = temp_index_path("round-trip");
        let mut writer =
            VectorIndex::create_with_revision(&path, "fnv1a-384", "rev-123", 8, Quantization::F16)
                .expect("writer");
        writer
            .write_record("doc-b", &sample_vector(1.0, 8))
            .expect("write doc-b");
        writer
            .write_record("doc-a", &sample_vector(2.0, 8))
            .expect("write doc-a");
        writer.finish().expect("finish");

        let index = VectorIndex::open(&path).expect("open index");
        assert_eq!(index.record_count(), 2);
        assert_eq!(index.dimension(), 8);
        assert_eq!(index.embedder_id(), "fnv1a-384");
        assert_eq!(index.embedder_revision(), "rev-123");
        assert_eq!(index.quantization(), Quantization::F16);
        assert_eq!(index.metadata().vectors_offset % VECTOR_ALIGN_BYTES, 0);

        let hash_a = fnv1a_hash(b"doc-a");
        let pos_a = index
            .find_index_by_doc_hash(hash_a)
            .expect("hash lookup should find doc-a");
        let doc_id = index.doc_id_at(pos_a).expect("doc id");
        assert_eq!(doc_id, "doc-a");
        let vec_a = index.vector_at_f32(pos_a).expect("vector");
        assert_eq!(vec_a.len(), 8);
        assert!((vec_a[0] - 2.0).abs() < 0.002);
    }

    #[cfg(feature = "bench-internals")]
    #[test]
    fn owned_record_handoff_matches_borrowed_writer_bytes() {
        let borrowed_path = temp_index_path("borrowed-record-handoff");
        let owned_path = temp_index_path("owned-record-handoff");
        let records = vec![
            ("doc-z".to_owned(), vec![0.25, -0.5, 0.75, 1.0]),
            ("doc-a".to_owned(), vec![-1.0, 0.5, 0.0, 0.125]),
            ("doc-m".to_owned(), vec![0.0, 0.25, -0.25, 0.5]),
        ];

        let mut borrowed = VectorIndex::create(&borrowed_path, "parity", 4).expect("borrowed");
        for (doc_id, embedding) in &records {
            borrowed
                .write_record(doc_id, embedding)
                .expect("write borrowed record");
        }
        borrowed.finish().expect("finish borrowed");

        let mut owned = VectorIndex::create(&owned_path, "parity", 4).expect("owned");
        for (doc_id, embedding) in records {
            owned
                .write_record_owned_for_benchmark(doc_id, embedding)
                .expect("write owned record");
        }
        owned.finish().expect("finish owned");

        assert_eq!(
            fs::read(&borrowed_path).expect("read borrowed bytes"),
            fs::read(&owned_path).expect("read owned bytes")
        );
    }

    #[test]
    fn detects_header_crc_corruption() {
        let path = temp_index_path("crc");
        let mut writer = VectorIndex::create(&path, "fnv1a-384", 4).expect("writer");
        writer
            .write_record("doc-1", &sample_vector(0.5, 4))
            .expect("write");
        writer.finish().expect("finish");

        let mut bytes = fs::read(&path).expect("read index");
        // Flip a byte in the header payload before crc.
        bytes[6] ^= 0xAA;
        fs::write(&path, bytes).expect("rewrite corrupt index");

        let error = VectorIndex::open(&path).expect_err("corruption should be detected");
        assert!(matches!(error, SearchError::IndexCorrupted { .. }));
    }

    #[test]
    fn write_record_dimension_mismatch_is_error() {
        let path = temp_index_path("dim-mismatch");
        let mut writer = VectorIndex::create(&path, "fnv1a-384", 3).expect("writer");
        let error = writer
            .write_record("doc-1", &[1.0, 2.0])
            .expect_err("must reject wrong dimension");
        assert!(matches!(
            error,
            SearchError::DimensionMismatch {
                expected: 3,
                found: 2
            }
        ));
    }

    #[test]
    fn empty_index_round_trip() {
        let path = temp_index_path("empty");
        let writer = VectorIndex::create(&path, "fnv1a-384", 16).expect("writer");
        writer.finish().expect("finish");

        let index = VectorIndex::open(&path).expect("open");
        assert_eq!(index.record_count(), 0);
        assert_eq!(index.dimension(), 16);
    }

    #[test]
    fn get_embeddings_returns_none_for_missing_hashes() {
        let path = temp_index_path("get-embeddings");
        let mut writer = VectorIndex::create(&path, "fnv1a-384", 4).expect("writer");
        writer
            .write_record("doc-1", &[0.1, 0.2, 0.3, 0.4])
            .expect("write");
        writer.finish().expect("finish");

        let index = VectorIndex::open(&path).expect("open");
        let existing = fnv1a_hash(b"doc-1");
        let missing = fnv1a_hash(b"missing");
        let embeddings = index.get_embeddings(&[existing, missing]);
        assert!(embeddings[0].is_some());
        assert!(embeddings[1].is_none());
        assert_eq!(embeddings[0].as_ref().expect("existing").len(), 4);
    }

    #[test]
    fn soft_delete_marks_record_and_hides_hash_lookup() {
        let path = temp_index_path("soft-delete-main");
        let mut writer = VectorIndex::create(&path, "fnv1a-384", 4).expect("writer");
        writer
            .write_record("doc-a", &[1.0, 0.0, 0.0, 0.0])
            .expect("write doc-a");
        writer
            .write_record("doc-b", &[0.0, 1.0, 0.0, 0.0])
            .expect("write doc-b");
        writer.finish().expect("finish");

        let mut index = VectorIndex::open(&path).expect("open");
        assert!(index.soft_delete("doc-a").expect("soft delete"));
        assert!(!index.soft_delete("doc-a").expect("idempotent soft delete"));

        let hash_a = fnv1a_hash(b"doc-a");
        let hash_b = fnv1a_hash(b"doc-b");
        assert_eq!(index.find_index_by_doc_hash(hash_a), None);
        assert!(index.find_index_by_doc_hash(hash_b).is_some());
        assert_eq!(index.tombstone_count(), 1);

        let hits = index
            .search_top_k(&[1.0, 0.0, 0.0, 0.0], 10, None)
            .expect("search");
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].doc_id, "doc-b");
    }

    #[test]
    fn soft_delete_missing_returns_false() {
        let path = temp_index_path("soft-delete-missing");
        let mut writer = VectorIndex::create(&path, "fnv1a-384", 4).expect("writer");
        writer
            .write_record("doc-a", &[1.0, 0.0, 0.0, 0.0])
            .expect("write");
        writer.finish().expect("finish");

        let mut index = VectorIndex::open(&path).expect("open");
        assert!(
            !index
                .soft_delete("missing-doc")
                .expect("missing soft delete")
        );
        assert_eq!(index.tombstone_count(), 0);
    }

    #[test]
    fn soft_delete_batch_counts_only_new_tombstones() {
        let path = temp_index_path("soft-delete-batch");
        let mut writer = VectorIndex::create(&path, "fnv1a-384", 4).expect("writer");
        writer
            .write_record("doc-a", &[1.0, 0.0, 0.0, 0.0])
            .expect("write a");
        writer
            .write_record("doc-b", &[0.0, 1.0, 0.0, 0.0])
            .expect("write b");
        writer
            .write_record("doc-c", &[0.0, 0.0, 1.0, 0.0])
            .expect("write c");
        writer.finish().expect("finish");

        let mut index = VectorIndex::open(&path).expect("open");
        let deleted = index
            .soft_delete_batch(&["doc-a", "doc-b", "missing", "doc-a"])
            .expect("batch delete");
        assert_eq!(deleted, 2);
        assert_eq!(index.tombstone_count(), 2);
    }

    #[test]
    fn tombstone_ratio_and_needs_vacuum_threshold() {
        let path = temp_index_path("soft-delete-ratio");
        let mut writer = VectorIndex::create(&path, "fnv1a-384", 4).expect("writer");
        for i in 0..10 {
            writer
                .write_record(&format!("doc-{i}"), &sample_vector(0.1, 4))
                .expect("write");
        }
        writer.finish().expect("finish");

        let mut index = VectorIndex::open(&path).expect("open");
        assert!(index.tombstone_ratio().abs() < f64::EPSILON);
        assert!(!index.needs_vacuum());

        index.soft_delete("doc-0").expect("delete 0");
        index.soft_delete("doc-1").expect("delete 1");
        assert_eq!(index.tombstone_count(), 2);
        assert!((index.tombstone_ratio() - 0.2).abs() < f64::EPSILON);
        assert!(!index.needs_vacuum(), "threshold is strict greater-than");

        index.soft_delete("doc-2").expect("delete 2");
        assert_eq!(index.tombstone_count(), 3);
        assert!(index.needs_vacuum());
    }

    #[test]
    fn vacuum_removes_tombstones_and_preserves_live_results() {
        let path = temp_index_path("soft-delete-vacuum");
        let mut writer = VectorIndex::create(&path, "fnv1a-384", 4).expect("writer");
        writer
            .write_record("doc-a", &[1.0, 0.0, 0.0, 0.0])
            .expect("write a");
        writer
            .write_record("doc-b", &[0.0, 1.0, 0.0, 0.0])
            .expect("write b");
        writer
            .write_record("doc-c", &[0.0, 0.0, 1.0, 0.0])
            .expect("write c");
        writer.finish().expect("finish");

        let mut index = VectorIndex::open(&path).expect("open");
        index.soft_delete("doc-b").expect("delete b");

        let pre_hits = index
            .search_top_k(&[0.0, 1.0, 0.0, 0.0], 10, None)
            .expect("pre-vacuum search");
        assert_eq!(pre_hits.len(), 2);
        assert!(pre_hits.iter().all(|hit| hit.doc_id != "doc-b"));

        let stats = index.vacuum().expect("vacuum");
        assert_eq!(stats.records_before, 3);
        assert_eq!(stats.records_after, 2);
        assert_eq!(stats.tombstones_removed, 1);
        assert!(stats.bytes_reclaimed > 0);
        assert!(stats.duration >= Duration::ZERO);

        assert_eq!(index.record_count(), 2);
        assert_eq!(index.tombstone_count(), 0);
        assert_eq!(index.find_index_by_doc_hash(fnv1a_hash(b"doc-b")), None);

        let post_hits = index
            .search_top_k(&[0.0, 1.0, 0.0, 0.0], 10, None)
            .expect("post-vacuum search");
        assert_eq!(post_hits.len(), 2);
        assert!(post_hits.iter().all(|hit| hit.doc_id != "doc-b"));
    }

    /// The lazy int8/4-bit slabs quantize the main-vector region at first
    /// two-pass search. `vacuum()`/`compact()` swap that region via
    /// `rewrite_index`; a slab surviving the swap scores pass-1 candidates
    /// from rows that no longer exist (bd-0ho5p). One-hot vectors on unique
    /// axes make the misalignment loud: pass-1 over a stale slab can never
    /// surface the probe target after rows shift.
    #[test]
    fn vacuum_and_compact_invalidate_lazy_quantization_slabs() {
        let dim = 16;
        let path = temp_index_path("quant-slab-invalidate");
        let mut writer = VectorIndex::create(&path, "fnv1a-384", dim).expect("writer");
        for i in 0..12 {
            let mut vector = vec![0.0f32; dim];
            vector[i] = 1.0;
            writer
                .write_record(&format!("doc-{i:02}"), &vector)
                .expect("write");
        }
        writer.finish().expect("finish");

        let mut index = VectorIndex::open(&path).expect("open");
        let first = index.doc_id_at(0).expect("row 0").to_string();
        let target = index.doc_id_at(11).expect("row 11").to_string();
        let target_axis: usize = target
            .strip_prefix("doc-")
            .expect("doc prefix")
            .parse()
            .expect("axis");
        let mut probe = vec![0.0f32; dim];
        probe[target_axis] = 1.0;

        let pre_i8 = index
            .search_top_k_int8_two_pass(&probe, 1, 1)
            .expect("pre-vacuum int8");
        assert_eq!(pre_i8[0].doc_id, target);
        let pre_4bit = index
            .search_top_k_4bit_two_pass(&probe, 1, 1)
            .expect("pre-vacuum 4bit");
        assert_eq!(pre_4bit[0].doc_id, target);

        index.soft_delete(&first).expect("delete row 0");
        index.vacuum().expect("vacuum");

        let post_i8 = index
            .search_top_k_int8_two_pass(&probe, 1, 1)
            .expect("post-vacuum int8");
        assert_eq!(
            post_i8[0].doc_id, target,
            "int8 slab served stale pre-vacuum rows"
        );
        assert!(post_i8[0].score > 0.9);
        let post_4bit = index
            .search_top_k_4bit_two_pass(&probe, 1, 1)
            .expect("post-vacuum 4bit");
        assert_eq!(
            post_4bit[0].doc_id, target,
            "4-bit slab served stale pre-vacuum rows"
        );
        assert!(post_4bit[0].score > 0.9);

        // Same class through compact(): grow the index by one WAL resident so
        // the rewritten region is larger than the cached slabs.
        let mut extra = vec![0.0f32; dim];
        extra[12] = 1.0;
        index.append("doc-zz", &extra).expect("append doc-zz");
        index.compact().expect("compact");

        let target_after = index
            .search_top_k_int8_two_pass(&probe, 1, 1)
            .expect("post-compact int8");
        assert_eq!(
            target_after[0].doc_id, target,
            "int8 slab survived compact()"
        );
        assert!(target_after[0].score > 0.9);
        let mut zz_probe = vec![0.0f32; dim];
        zz_probe[12] = 1.0;
        let zz_hits = index
            .search_top_k_4bit_two_pass(&zz_probe, 1, 1)
            .expect("post-compact 4bit");
        assert_eq!(
            zz_hits[0].doc_id, "doc-zz",
            "4-bit slab survived compact() and cannot see the merged WAL resident"
        );
        assert!(zz_hits[0].score > 0.9);
    }

    #[test]
    fn soft_delete_and_search_interleaving_has_no_corruption() {
        use std::collections::HashSet;
        use std::sync::{Arc, Mutex};

        let path = temp_index_path("soft-delete-concurrent");
        let dim = 4;

        let mut writer = VectorIndex::create(&path, "fnv1a-384", dim).expect("writer");
        for i in 0..128 {
            writer
                .write_record(&format!("doc-{i:03}"), &[1.0, 0.0, 0.0, 0.0])
                .expect("write");
        }
        writer.finish().expect("finish");

        let shared = Arc::new(Mutex::new(VectorIndex::open(&path).expect("open")));
        let deleter = {
            let index = Arc::clone(&shared);
            std::thread::spawn(move || {
                for i in 0..32 {
                    let mut guard = index.lock().expect("lock for delete");
                    let doc_id = format!("doc-{i:03}");
                    let _ = guard.soft_delete(&doc_id).expect("soft delete");
                }
            })
        };

        let query = [1.0, 0.0, 0.0, 0.0];
        let searchers: Vec<_> = (0..4)
            .map(|_| {
                let index = Arc::clone(&shared);
                std::thread::spawn(move || {
                    for _ in 0..32 {
                        let hits = index
                            .lock()
                            .expect("lock for search")
                            .search_top_k(&query, 10, None)
                            .expect("search");
                        assert!(!hits.is_empty());
                    }
                })
            })
            .collect();

        deleter.join().expect("join deleter");
        for handle in searchers {
            handle.join().expect("join searcher");
        }

        let hits = shared
            .lock()
            .expect("lock final")
            .search_top_k(&query, 64, None)
            .expect("final search");
        let deleted_ids: HashSet<String> = (0..32).map(|i| format!("doc-{i:03}")).collect();
        assert!(
            hits.iter()
                .all(|hit| !deleted_ids.contains(hit.doc_id.as_str()))
        );
    }

    #[test]
    fn soft_delete_preserves_existing_non_tombstone_flags() {
        let path = temp_index_path("soft-delete-flags");
        let mut writer = VectorIndex::create(&path, "fnv1a-384", 4).expect("writer");
        writer
            .write_record("doc-a", &[1.0, 0.0, 0.0, 0.0])
            .expect("write doc-a");
        writer.finish().expect("finish");

        let mut index = VectorIndex::open(&path).expect("open");
        let hash_a = fnv1a_hash(b"doc-a");
        let record_index = index
            .find_index_by_doc_hash(hash_a)
            .expect("record index for doc-a");

        let custom_flag: u16 = 0x0004;
        index
            .set_record_flags(record_index, custom_flag)
            .expect("seed custom flag");
        assert_eq!(
            index.record_at(record_index).expect("read flags").flags,
            custom_flag
        );

        assert!(index.soft_delete("doc-a").expect("soft delete doc-a"));
        let flags_after = index.record_at(record_index).expect("read flags").flags;
        assert_eq!(
            flags_after & RECORD_FLAG_TOMBSTONE,
            RECORD_FLAG_TOMBSTONE,
            "tombstone bit must be set",
        );
        assert_eq!(
            flags_after & custom_flag,
            custom_flag,
            "non-tombstone bits must remain untouched",
        );
    }

    #[test]
    fn tombstone_flag_persists_after_reopen() {
        let path = temp_index_path("soft-delete-persist");
        let mut writer = VectorIndex::create(&path, "fnv1a-384", 4).expect("writer");
        writer
            .write_record("doc-a", &[1.0, 0.0, 0.0, 0.0])
            .expect("write a");
        writer
            .write_record("doc-b", &[0.0, 1.0, 0.0, 0.0])
            .expect("write b");
        writer.finish().expect("finish");

        {
            let mut index = VectorIndex::open(&path).expect("open for delete");
            assert!(index.soft_delete("doc-a").expect("delete doc-a"));
            assert_eq!(index.tombstone_count(), 1);
        }

        let reopened = VectorIndex::open(&path).expect("reopen");
        assert_eq!(reopened.tombstone_count(), 1);
        assert_eq!(reopened.find_index_by_doc_hash(fnv1a_hash(b"doc-a")), None);
        let hits = reopened
            .search_top_k(&[1.0, 0.0, 0.0, 0.0], 10, None)
            .expect("search after reopen");
        assert!(hits.iter().all(|hit| hit.doc_id != "doc-a"));
    }

    #[test]
    fn delete_vacuum_append_cycle_keeps_expected_live_set() {
        use std::collections::HashSet;

        let path = temp_index_path("soft-delete-reindex-cycle");
        let dim = 4;

        let mut writer = VectorIndex::create(&path, "fnv1a-384", dim).expect("writer");
        for i in 0..100 {
            writer
                .write_record(&format!("doc-{i:03}"), &[1.0, 0.0, 0.0, 0.0])
                .expect("write initial doc");
        }
        writer.finish().expect("finish");

        let mut index = VectorIndex::open(&path).expect("open");
        let delete_ids: Vec<String> = (0..50).map(|i| format!("doc-{i:03}")).collect();
        let delete_refs: Vec<&str> = delete_ids.iter().map(String::as_str).collect();
        let deleted = index.soft_delete_batch(&delete_refs).expect("batch delete");
        assert_eq!(deleted, 50);
        assert_eq!(index.tombstone_count(), 50);

        let vacuum_stats = index.vacuum().expect("vacuum");
        assert_eq!(vacuum_stats.records_before, 100);
        assert_eq!(vacuum_stats.records_after, 50);
        assert_eq!(index.tombstone_count(), 0);
        assert_eq!(index.record_count(), 50);

        let append_entries: Vec<(String, Vec<f32>)> = (100..150)
            .map(|i| (format!("doc-{i:03}"), vec![1.0, 0.0, 0.0, 0.0]))
            .collect();
        index.append_batch(&append_entries).expect("append batch");
        assert_eq!(index.wal_record_count(), 50);

        let compact_stats = index.compact().expect("compact");
        assert_eq!(compact_stats.total_records_after, 100);
        assert_eq!(index.record_count(), 100);
        assert_eq!(index.wal_record_count(), 0);

        let hits = index
            .search_top_k(&[1.0, 0.0, 0.0, 0.0], 150, None)
            .expect("search");
        assert_eq!(hits.len(), 100);
        let ids: HashSet<String> = hits.iter().map(|hit| hit.doc_id.to_string()).collect();

        for i in 0..50 {
            assert!(
                !ids.contains(&format!("doc-{i:03}")),
                "deleted id must not be present",
            );
        }
        for i in 50..150 {
            assert!(
                ids.contains(&format!("doc-{i:03}")),
                "live id must be present",
            );
        }
    }

    #[test]
    fn tombstones_remain_excluded_with_wal_and_after_compaction() {
        let path = temp_index_path("soft-delete-wal-integration");
        let dim = 4;

        let mut writer = VectorIndex::create(&path, "fnv1a-384", dim).expect("writer");
        writer
            .write_record("doc-a", &[1.0, 0.0, 0.0, 0.0])
            .expect("write a");
        writer
            .write_record("doc-b", &[1.0, 0.0, 0.0, 0.0])
            .expect("write b");
        writer.finish().expect("finish");

        let mut index = VectorIndex::open(&path).expect("open");
        assert!(index.soft_delete("doc-a").expect("delete a"));
        index
            .append("doc-c", &[1.0, 0.0, 0.0, 0.0])
            .expect("append c");
        assert_eq!(index.wal_record_count(), 1);

        let pre_compact = index
            .search_top_k(&[1.0, 0.0, 0.0, 0.0], 10, None)
            .expect("pre-compact search");
        assert_eq!(pre_compact.len(), 2);
        assert!(pre_compact.iter().all(|hit| hit.doc_id != "doc-a"));
        assert!(pre_compact.iter().any(|hit| hit.doc_id == "doc-b"));
        assert!(pre_compact.iter().any(|hit| hit.doc_id == "doc-c"));

        index.compact().expect("compact");
        let post_compact = index
            .search_top_k(&[1.0, 0.0, 0.0, 0.0], 10, None)
            .expect("post-compact search");
        assert_eq!(post_compact.len(), 2);
        assert!(post_compact.iter().all(|hit| hit.doc_id != "doc-a"));
        assert!(post_compact.iter().any(|hit| hit.doc_id == "doc-b"));
        assert!(post_compact.iter().any(|hit| hit.doc_id == "doc-c"));
    }

    #[test]
    fn vacuum_noop_when_no_tombstones() {
        let path = temp_index_path("soft-delete-vacuum-noop");
        let mut writer = VectorIndex::create(&path, "fnv1a-384", 4).expect("writer");
        writer
            .write_record("doc-a", &[1.0, 0.0, 0.0, 0.0])
            .expect("write a");
        writer
            .write_record("doc-b", &[0.0, 1.0, 0.0, 0.0])
            .expect("write b");
        writer.finish().expect("finish");

        let mut index = VectorIndex::open(&path).expect("open");
        assert_eq!(index.tombstone_count(), 0);

        let stats = index.vacuum().expect("vacuum with no tombstones");
        assert_eq!(stats.records_before, 2);
        assert_eq!(stats.records_after, 2);
        assert_eq!(stats.tombstones_removed, 0);
        assert_eq!(index.record_count(), 2);
    }

    #[test]
    fn soft_delete_all_records_yields_empty_search() {
        let path = temp_index_path("soft-delete-all");
        let mut writer = VectorIndex::create(&path, "fnv1a-384", 4).expect("writer");
        for i in 0..5 {
            writer
                .write_record(&format!("doc-{i}"), &sample_vector(0.1, 4))
                .expect("write");
        }
        writer.finish().expect("finish");

        let mut index = VectorIndex::open(&path).expect("open");
        for i in 0..5 {
            assert!(index.soft_delete(&format!("doc-{i}")).expect("delete"));
        }
        assert_eq!(index.tombstone_count(), 5);
        assert!((index.tombstone_ratio() - 1.0).abs() < f64::EPSILON);
        assert!(index.needs_vacuum());

        let hits = index
            .search_top_k(&sample_vector(0.1, 4), 10, None)
            .expect("search");
        assert!(
            hits.is_empty(),
            "search with all deleted should return nothing"
        );
    }

    #[test]
    fn vacuum_after_deleting_all_records_yields_empty_index() {
        let path = temp_index_path("soft-delete-vacuum-all");
        let mut writer = VectorIndex::create(&path, "fnv1a-384", 4).expect("writer");
        for i in 0..3 {
            writer
                .write_record(&format!("doc-{i}"), &[1.0, 0.0, 0.0, 0.0])
                .expect("write");
        }
        writer.finish().expect("finish");

        let mut index = VectorIndex::open(&path).expect("open");
        for i in 0..3 {
            index.soft_delete(&format!("doc-{i}")).expect("delete");
        }

        let stats = index.vacuum().expect("vacuum all deleted");
        assert_eq!(stats.records_before, 3);
        assert_eq!(stats.records_after, 0);
        assert_eq!(stats.tombstones_removed, 3);
        assert_eq!(index.record_count(), 0);
        assert_eq!(index.tombstone_count(), 0);
        assert!(index.tombstone_ratio().abs() < f64::EPSILON);
        assert!(!index.needs_vacuum());

        let hits = index
            .search_top_k(&[1.0, 0.0, 0.0, 0.0], 10, None)
            .expect("search");
        assert!(hits.is_empty());
    }

    // ─── WAL integration tests ─────────────────────────────────────────

    /// Fleet-review critical regression pin: an update whose WAL append
    /// FAILS must leave the old vector fully alive. The pre-fix ordering
    /// ran the durably-destructive soft-delete before logging the
    /// replacement, so a failed/interrupted WAL write destroyed the old
    /// vector with the new one never written anywhere.
    #[cfg(unix)]
    #[test]
    fn failed_wal_append_leaves_the_old_vector_alive() {
        use std::os::unix::fs::PermissionsExt;

        let path = temp_index_path("wal-append-atomic-update");
        let dim = 4;
        let mut writer = VectorIndex::create(&path, "test", dim).expect("writer");
        writer
            .write_record("doc-x", &[1.0, 0.0, 0.0, 0.0])
            .expect("write");
        writer.finish().expect("finish");

        let mut index = VectorIndex::open(&path).expect("open");

        // Make WAL-sidecar creation impossible: the parent directory is
        // read-only, so append_wal_batch's create fails with EACCES.
        let dir = path.parent().expect("fixture dir").to_path_buf();
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o555)).expect("seal fixture dir");
        let result = index.append("doc-x", &[0.0, 1.0, 0.0, 0.0]);
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o755)).expect("restore fixture dir");
        if result.is_ok() {
            // Root ignores directory permission bits; the scenario cannot
            // be forced, so the ordering property is unobservable here.
            eprintln!("skipping: running as a principal that bypasses directory permissions");
            return;
        }

        // The failed update must not have destroyed the old vector in the
        // live handle or in a later read-only map. The writer map is dropped
        // before opening that reader: the retained exclusive lock forbids
        // concurrent published readers while a mutation handle is live.
        let hits = index
            .search_top_k(&[1.0, 0.0, 0.0, 0.0], 10, None)
            .expect("live search");
        assert_eq!(
            hits.len(),
            1,
            "live handle: old vector must survive a failed update"
        );
        assert_eq!(hits[0].doc_id, "doc-x", "live handle");
        assert!(
            !index.is_deleted(0),
            "live handle: the main-slab record must not be tombstoned by a failed update"
        );
        drop(index);

        let reader = VectorIndex::open_read_only(&path).expect("reopen");
        let hits = reader
            .search_top_k(&[1.0, 0.0, 0.0, 0.0], 10, None)
            .expect("reader search");
        assert_eq!(
            hits.len(),
            1,
            "fresh reader: old vector must survive a failed update"
        );
        assert_eq!(hits[0].doc_id, "doc-x", "fresh reader");
        assert!(
            !reader.is_deleted(0),
            "fresh reader: the main-slab record must not be tombstoned by a failed update"
        );
    }

    #[test]
    fn failed_wal_append_is_retryable_without_losing_acknowledged_updates() {
        use wal::WalAppendIoStage::{Batch, FileSync, Header};

        for quantization in [Quantization::F16, Quantization::F32] {
            for (established, stage) in [
                (false, Header),
                (false, Batch),
                (true, Batch),
                (true, FileSync),
            ] {
                let path = temp_index_path("wal-live-owner-retry");
                let mut writer =
                    VectorIndex::create_with_revision(&path, "test", "r1", 2, quantization)
                        .expect("writer");
                writer
                    .write_record("stable", &[1.0, 0.0])
                    .expect("main record");
                writer.finish().expect("publish main");
                let mut index = VectorIndex::open_writer(&path).expect("open writer");
                if established {
                    index
                        .append("accepted", &[0.0, 1.0])
                        .expect("initial append");
                }
                let wal_path = wal::wal_path_for(&path);
                let original_main = fs::read(&path).expect("main bytes");
                let original_wal = if established {
                    fs::read(&wal_path).expect("WAL bytes")
                } else {
                    assert!(!wal_path.exists());
                    Vec::new()
                };
                let mut expected_ids = index.live_doc_ids().expect("initial ids");

                let fault = wal::fail_append_at(stage, None);
                let error = index
                    .append("stable", &[0.0, 1.0])
                    .expect_err("a failed replacement cannot be acknowledged");
                drop(fault);
                assert!(!wal::append_requires_reopen(&error));
                assert_eq!(fs::read(&path).unwrap(), original_main);
                assert_eq!(fs::read(&wal_path).unwrap(), original_wal);
                assert_eq!(index.live_doc_ids().unwrap(), expected_ids);
                let hits = index.search_top_k(&[1.0, 0.0], 10, None).unwrap();
                assert_eq!(hits[0].doc_id, "stable");
                assert_eq!(hits[0].score.to_bits(), 1.0_f32.to_bits());

                index
                    .append("retry", &[-1.0, 0.0])
                    .expect("same-owner retry");
                expected_ids.insert("retry".to_owned());
                drop(index);
                let reopened = VectorIndex::open_read_only(&path).expect("reopen accepted updates");
                assert_eq!(reopened.live_doc_ids().unwrap(), expected_ids);
                let hits = reopened.search_top_k(&[1.0, 0.0], 10, None).unwrap();
                assert_eq!(hits[0].doc_id, "stable");
                assert_eq!(hits[0].score.to_bits(), 1.0_f32.to_bits());
            }
        }
    }

    #[test]
    fn failed_wal_rollback_requires_reopen_but_keeps_retained_reads() {
        use wal::WalAppendIoStage::{Batch, FileSync, Header, Rollback, RollbackSync};

        for quantization in [Quantization::F16, Quantization::F32] {
            for primary in [Header, Batch, FileSync] {
                for rollback in [Rollback, RollbackSync] {
                    let path = temp_index_path("wal-live-owner-poison");
                    let mut writer =
                        VectorIndex::create_with_revision(&path, "test", "r1", 2, quantization)
                            .expect("writer");
                    writer
                        .write_record("stable", &[1.0, 0.0])
                        .expect("main record");
                    writer.finish().expect("publish main");
                    let mut index = VectorIndex::open_writer(&path).expect("open writer");
                    if primary != Header {
                        index
                            .append("accepted", &[0.0, 1.0])
                            .expect("accepted append");
                    }
                    let mut expected_ids = index.live_doc_ids().unwrap();
                    let fault = wal::fail_append_at(primary, Some(rollback));
                    let error = index
                        .append("failed", &[0.0, 1.0])
                        .expect_err("uncertain append");
                    drop(fault);
                    assert!(wal::append_requires_reopen(&error));
                    assert_eq!(index.live_doc_ids().unwrap(), expected_ids);
                    let hits = index.search_top_k(&[1.0, 0.0], 10, None).unwrap();
                    assert_eq!(hits[0].doc_id, "stable");
                    assert_eq!(hits[0].score.to_bits(), 1.0_f32.to_bits());

                    let wal_path = wal::wal_path_for(&path);
                    let before_refusals = fs::read(&wal_path).unwrap();
                    for mutation in [
                        index.append("later", &[1.0, 0.0]),
                        index.soft_delete("stable").map(|_| ()),
                        index.compact().map(|_| ()),
                    ] {
                        assert!(matches!(
                            mutation,
                            Err(SearchError::InvalidConfig { field, .. })
                                if field == "wal.append_recovery"
                        ));
                    }
                    assert_eq!(fs::read(&wal_path).unwrap(), before_refusals);
                    drop(index);

                    // A failed barrier followed by failed truncation leaves a
                    // complete, unacknowledged batch. Recovery may admit it;
                    // only the poisoned old owner must retain its old view.
                    if primary == FileSync && rollback == Rollback {
                        expected_ids.insert("failed".to_owned());
                    }
                    let mut recovered =
                        VectorIndex::open_writer(&path).expect("recover torn suffix");
                    assert_eq!(recovered.live_doc_ids().unwrap(), expected_ids);
                    recovered
                        .append("after-reopen", &[-1.0, 0.0])
                        .expect("fresh writer is usable");
                    expected_ids.insert("after-reopen".to_owned());
                    drop(recovered);
                    let reopened =
                        VectorIndex::open_read_only(&path).expect("reopen recovered data");
                    assert_eq!(reopened.live_doc_ids().unwrap(), expected_ids);
                }
            }
        }
    }

    #[test]
    fn failed_optional_wal_rewrite_does_not_poison_acknowledged_append() {
        use wal::WalAppendIoStage::{Header, Rollback};

        for quantization in [Quantization::F16, Quantization::F32] {
            for rollback in [None, Some(Rollback)] {
                let path = temp_index_path("wal-optional-rewrite-failure");
                let mut writer =
                    VectorIndex::create_with_revision(&path, "test", "r1", 2, quantization)
                        .expect("writer");
                writer
                    .write_record("stable", &[1.0, 0.0])
                    .expect("main record");
                writer.finish().expect("publish main");
                let mut index = VectorIndex::open_writer(&path).expect("open writer");
                index
                    .append("pending", &[1.0, 0.0])
                    .expect("initial append");

                // The canonical WAL already has a header. Only the optional
                // deduplicating rewrite to its separate temp file hits this.
                let fault = wal::fail_append_at(Header, rollback);
                index
                    .append("pending", &[0.0, 1.0])
                    .expect("canonical update is durable");
                drop(fault);
                let (logged, _, _) =
                    wal::read_wal(&wal::wal_path_for(&path), 2, quantization).unwrap();
                assert_eq!(
                    logged.len(),
                    2,
                    "failed rewrite leaves durable old/new pairs"
                );
                index
                    .append("later", &[-1.0, 0.0])
                    .expect("live writer remains usable");
                drop(index);

                let reopened =
                    VectorIndex::open_read_only(&path).expect("reopen acknowledged updates");
                assert_eq!(
                    reopened.live_doc_ids().unwrap(),
                    std::collections::HashSet::from([
                        "stable".to_owned(),
                        "pending".to_owned(),
                        "later".to_owned()
                    ])
                );
                let hits = reopened.search_top_k(&[1.0, 0.0], 10, None).unwrap();
                let pending = hits.iter().find(|hit| hit.doc_id == "pending").unwrap();
                assert_eq!(
                    pending.score.to_bits(),
                    0.0_f32.to_bits(),
                    "the acknowledged replacement survives replay"
                );
            }
        }
    }

    #[test]
    fn append_single_vector_is_searchable() {
        let path = temp_index_path("wal-append-single");
        let dim = 4;

        // Build initial index.
        let mut writer = VectorIndex::create(&path, "test", dim).expect("writer");
        writer
            .write_record("main-0", &[1.0, 0.0, 0.0, 0.0])
            .expect("write");
        writer.finish().expect("finish");

        // Append via WAL.
        let mut index = VectorIndex::open(&path).expect("open");
        assert_eq!(index.wal_record_count(), 0);
        index
            .append("wal-0", &[0.0, 1.0, 0.0, 0.0])
            .expect("append");
        assert_eq!(index.wal_record_count(), 1);
        assert_eq!(
            index.live_doc_ids().expect("live document ids"),
            std::collections::HashSet::from(["main-0".to_owned(), "wal-0".to_owned()])
        );

        // Search should find both main and WAL entries.
        let hits = index
            .search_top_k(&[0.0, 1.0, 0.0, 0.0], 10, None)
            .expect("search");
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].doc_id, "wal-0", "WAL entry should rank first");
    }

    #[test]
    fn rebuild_preserves_a_live_writer_and_allows_a_read_only_snapshot() {
        let path = temp_index_path("rebuild-live-writer");
        let mut initial = VectorIndex::create(&path, "test", 2).unwrap();
        initial.write_record("original", &[1.0, 0.0]).unwrap();
        initial.finish().unwrap();

        let mut owner = VectorIndex::open_writer(&path).unwrap();
        assert!(!wal::wal_path_for(&path).exists());
        let rebuild = VectorIndex::create(&path, "replacement", 2).unwrap();
        assert!(matches!(rebuild.finish(),
            Err(SearchError::InvalidConfig { field, .. }) if field == "fsvi.map_lock"));
        owner.append("acknowledged", &[0.0, 1.0]).unwrap();
        drop(owner);
        {
            let mut reopened = VectorIndex::open_writer(&path).unwrap();
            assert_eq!(reopened.wal_record_count(), 1);
            reopened.compact().unwrap();
        }
        let snapshot = VectorIndex::open_read_only(&path).unwrap();
        VectorIndex::create(&path, "replacement", 2)
            .unwrap()
            .finish()
            .unwrap();
        assert!(snapshot.live_doc_ids().unwrap().contains("acknowledged"));
        assert_eq!(
            VectorIndex::open_read_only(&path).unwrap().record_count(),
            0
        );
        assert!(!FsviPublicationGuard::path_for(&path).exists());
    }

    #[test]
    fn publishers_serialize_and_recover_only_their_own_abandoned_marker() {
        let path = temp_index_path("rebuild-publisher-gate");
        VectorIndex::create(&path, "original", 2)
            .unwrap()
            .finish()
            .unwrap();
        let marker_path = FsviPublicationGuard::path_for(&path);
        fs::write(&marker_path, b"unrelated user file").unwrap();
        assert!(VectorIndex::publication_incumbent(&path).is_err());
        assert_eq!(fs::read(&marker_path).unwrap(), b"unrelated user file");
        fs::remove_file(&marker_path).unwrap();

        // A killed publisher leaves a fully initialized marker with no kernel lock.
        fs::write(&marker_path, PUBLICATION_LOCK_MARKER).unwrap();
        let admission = VectorIndex::publication_incumbent(&path).unwrap().unwrap();
        assert!(matches!(VectorIndex::publication_incumbent(&path),
            Err(SearchError::InvalidConfig { field, .. }) if field == "fsvi.map_lock"));
        assert!(VectorIndex::open_read_only(&path).is_ok());
        assert!(VectorIndex::try_open_writer(&path).unwrap().is_none());
        drop(admission);
        assert!(!marker_path.exists());
        VectorIndex::create(&path, "next", 2)
            .unwrap()
            .finish()
            .unwrap();
    }

    #[test]
    fn two_creators_cannot_clobber_a_newly_selected_generation() {
        let dir = tempfile::tempdir().unwrap();
        let destination = dir.path().join("index");
        let incumbent = VectorIndex::publication_incumbent(&destination).unwrap();
        assert!(incumbent.is_none());
        let mut losing = tempfile::NamedTempFile::new_in(dir.path()).unwrap();
        losing.write_all(b"loser").unwrap();
        let losing_name = losing.path().to_owned();
        VectorIndex::create(&destination, "winner", 2)
            .unwrap()
            .finish()
            .unwrap();
        let selected = fs::read(&destination).unwrap();
        let error = publish_staged_main(
            losing.into_temp_path(),
            &destination,
            incumbent.as_ref(),
            false,
        )
        .unwrap_err();
        assert_eq!(error.kind(), std::io::ErrorKind::AlreadyExists);
        assert_eq!(fs::read(&losing_name).unwrap(), b"loser");
        assert_eq!(fs::read(&destination).unwrap(), selected);
    }

    /// bd-cnby1: a v1 rebuild via bare create+finish over an existing index
    /// must be REFUSED while that index's WAL sidecar is present. Before the
    /// fix, `finish()` published the fresh generation beside the old sidecar;
    /// the fresh `compaction_gen` restarts at 1, `next_generation(1)` matches
    /// the old sidecar's binding, and the next `open()` adopted every stale WAL
    /// entry: deleted documents resurrected and the WAL shadow suppressed the
    /// freshly rebuilt main-slab vectors.
    #[test]
    fn v1_rebuild_over_existing_wal_sidecar_is_refused_not_adopted() {
        let path = temp_index_path("v1-rebuild-wal-adoption");
        let mut writer = VectorIndex::create(&path, "old", 4).expect("writer");
        writer
            .write_record("kept-doc", &[1.0, 0.0, 0.0, 0.0])
            .expect("write old main");
        writer.finish().expect("finish old main");
        let mut old = VectorIndex::open(&path).expect("open old generation");
        old.append("deleted-doc", &[0.0, 1.0, 0.0, 0.0])
            .expect("append WAL record that the rebuild intends to drop");
        drop(old);

        // Operator intent: rebuild the corpus WITHOUT "deleted-doc".
        let mut rebuild = VectorIndex::create(&path, "old", 4).expect("rebuild writer");
        rebuild
            .write_record("kept-doc", &[0.9, 0.1, 0.0, 0.0])
            .expect("write rebuilt record");
        let refusal = rebuild.finish();
        let Err(SearchError::InvalidConfig { field, reason, .. }) = refusal else {
            panic!(
                "v1 finish() over an existing WAL sidecar must refuse publication, \
                 got {refusal:?}"
            );
        };
        assert_eq!(field, "wal_sidecar");
        assert!(
            reason.contains("install_replacement"),
            "refusal must route the caller to the safe replacement path: {reason}"
        );

        // The refused publication must leave the old generation fully intact —
        // main slab AND its acknowledged WAL record.
        let survivor = VectorIndex::open(&path).expect("old generation survives refusal");
        assert_eq!(survivor.record_count(), 1);
        assert_eq!(
            survivor.wal_record_count(),
            1,
            "acknowledged WAL record must survive a refused rebuild"
        );
        drop(survivor);

        // The safe route succeeds and does NOT resurrect the dropped doc.
        let replacement_path = path.with_extension("replacement");
        let destination_gen =
            VectorIndex::peek_compaction_gen(&path).expect("peek destination generation");
        let mut replacement_writer = VectorIndex::create(&replacement_path, "old", 4)
            .expect("replacement writer")
            .with_generation(next_generation(destination_gen));
        replacement_writer
            .write_record("kept-doc", &[0.9, 0.1, 0.0, 0.0])
            .expect("write rebuilt record via safe route");
        replacement_writer
            .finish()
            .expect("replacement path has no sidecar, publication proceeds");
        let installed = VectorIndex::install_replacement(&path, &replacement_path)
            .expect("carried-generation install");
        assert_eq!(installed.record_count(), 1);
        assert_eq!(
            installed.wal_record_count(),
            0,
            "the dropped document's WAL entry must not be adopted by the rebuild"
        );
        let live = installed.live_doc_ids().expect("live ids");
        assert!(live.contains("kept-doc"));
        assert!(
            !live.contains("deleted-doc"),
            "bd-cnby1: the deliberately dropped document must stay dropped"
        );
        drop(installed);
    }

    #[test]
    fn install_replacement_preserves_live_writer_and_pins_the_new_owner_through_cleanup() {
        let path = temp_index_path("install-locked-writer");
        let staged = path.with_extension("replacement");
        VectorIndex::create(&path, "old", 2)
            .unwrap()
            .finish()
            .unwrap();
        let main_before = fs::read(&path).unwrap();
        let mut old = VectorIndex::open_writer(&path).unwrap();
        old.append("acknowledged", &[1.0, 0.0]).unwrap();
        let mut builder = VectorIndex::create(&staged, "new", 2)
            .unwrap()
            .with_generation(next_generation(old.metadata.compaction_gen));
        builder.write_record("replacement", &[0.0, 1.0]).unwrap();
        builder.finish().unwrap();
        let wal_path = wal::wal_path_for(&path);
        let wal_before = fs::read(&wal_path).unwrap();
        let staged_before = fs::read(&staged).unwrap();

        let before = fs::read_dir(path.parent().unwrap()).unwrap().count();
        assert!(VectorIndex::replace_with_empty(&path, "empty", "", 2).is_err());
        assert_eq!(fs::read_dir(path.parent().unwrap()).unwrap().count(), before);
        assert!(VectorIndex::install_replacement(&path, &staged).is_err());
        assert_eq!(fs::read(&wal_path).unwrap(), wal_before);
        assert_eq!(fs::read(&staged).unwrap(), staged_before);
        old.append("still-owner", &[1.0, 0.0]).unwrap();
        drop(old);
        assert_eq!(fs::read(&path).unwrap(), main_before);

        PROBE_REWRITE_PUBLICATION.with(|armed| armed.set(true));
        let mut installed = VectorIndex::install_replacement(&path, &staged).unwrap();
        assert!(!PROBE_REWRITE_PUBLICATION.with(std::cell::Cell::get));
        assert!(!staged.exists());
        assert!(!wal_path.exists());
        assert_eq!(installed.path.as_path(), path.as_ref());
        assert_eq!(installed.map_lock.as_ref().unwrap().path(), path.as_ref());
        installed.append("after-install", &[1.0, 0.0]).unwrap();
        assert!(wal_path.exists());
        assert!(!wal::wal_path_for(&staged).exists());
        drop(installed);
        let reader = VectorIndex::open_read_only(&path).unwrap();
        assert_eq!(
            reader.live_doc_ids().unwrap(),
            ["replacement", "after-install"]
                .map(str::to_owned)
                .into_iter()
                .collect()
        );
    }

    #[test]
    fn install_replacement_preserves_orphan_wal_and_staged_input() {
        let path = temp_index_path("install-orphan-wal");
        let staged = path.with_extension("replacement");
        VectorIndex::create(&staged, "candidate", 2)
            .unwrap()
            .finish()
            .unwrap();
        let candidate = fs::read(&staged).unwrap();
        let wal_path = wal::wal_path_for(&path);
        fs::write(&wal_path, b"orphan data").unwrap();

        assert!(matches!(
            VectorIndex::install_replacement(&path, &staged),
            Err(SearchError::InvalidConfig { reason, .. }) if reason.contains("orphan WAL")
        ));
        assert!(!path.exists());
        assert_eq!(fs::read(&wal_path).unwrap(), b"orphan data");
        assert_eq!(fs::read(&staged).unwrap(), candidate);
        fs::remove_file(&wal_path).unwrap();
        let installed = VectorIndex::install_replacement(&path, &staged).unwrap();
        assert_eq!(installed.path.as_path(), path.as_ref());
        drop(installed);
        assert_eq!(fs::read(&path).unwrap(), candidate);
        assert!(!staged.exists());
    }

    #[cfg(unix)]
    #[test]
    fn install_replacement_recovers_the_retired_wal_after_a_layout_change() {
        for (dimension, quantization) in [(3, Quantization::F16), (2, Quantization::F32)] {
            let path = temp_index_path("install-layout-crash");
            let staged = path.with_extension("replacement");
            VectorIndex::create(&path, "old", 2)
                .unwrap()
                .finish()
                .unwrap();
            let mut old = VectorIndex::open_writer(&path).unwrap();
            old.append("old-version", &[1.0, 0.0]).unwrap();
            let generation = next_generation(old.metadata.compaction_gen);
            drop(old);
            let wal_path = wal::wal_path_for(&path);
            let wal_before = fs::read(&wal_path).unwrap();
            let mut builder =
                VectorIndex::create_with_revision(&staged, "new", "", dimension, quantization)
                    .unwrap()
                    .with_generation(generation);
            builder
                .write_record("new-version", &vec![1.0; dimension])
                .unwrap();
            builder.finish().unwrap();
            let fault = wal::fail_append_at(wal::WalAppendIoStage::ReplacementSync, None);
            assert!(VectorIndex::install_replacement(&path, &staged).is_err());
            drop(fault);
            assert!(!staged.exists());
            assert_eq!(fs::read(&wal_path).unwrap(), wal_before);

            let reader = VectorIndex::open_read_only(&path).unwrap();
            assert_eq!(reader.metadata.compaction_gen, generation);
            assert_eq!(reader.wal_record_count(), 0);
            assert_eq!(
                reader.live_doc_ids().unwrap(),
                ["new-version".to_owned()].into_iter().collect()
            );
            assert_eq!(fs::read(&wal_path).unwrap(), wal_before);
            drop(reader);
            let mut owner = VectorIndex::open_writer(&path).unwrap();
            assert!(!wal_path.exists());
            owner
                .append("after-recovery", &vec![0.5; dimension])
                .unwrap();
            drop(owner);
            assert_eq!(
                VectorIndex::open_read_only(&path)
                    .unwrap()
                    .wal_record_count(),
                1
            );
        }
    }

    /// A replacement whose compaction generation collides with the
    /// destination's must be refused outright: installing it would require
    /// destroying the destination's acknowledged WAL BEFORE the rename, and a
    /// crash in that window loses acknowledged records of the SURVIVING
    /// generation (bd-zhjv8 finding 2).
    #[test]
    fn install_replacement_refuses_generation_collision_and_preserves_destination_wal() {
        let path = temp_index_path("install-gen-collision");
        let mut writer = VectorIndex::create(&path, "old", 4).expect("writer");
        writer
            .write_record("main-old", &[1.0, 0.0, 0.0, 0.0])
            .expect("write old main");
        writer.finish().expect("finish old main");
        let mut old = VectorIndex::open(&path).expect("open old generation");
        old.append("wal-acknowledged", &[0.0, 1.0, 0.0, 0.0])
            .expect("append acknowledged WAL record");
        drop(old);

        let replacement_path = path.with_extension("replacement");
        let replacement_writer =
            VectorIndex::create(&replacement_path, "new", 4).expect("replacement writer");
        replacement_writer.finish().expect("finish replacement");

        assert!(
            VectorIndex::install_replacement(&path, &replacement_path).is_err(),
            "a generation-colliding replacement must be refused, never installed by \
             destroying the destination's acknowledged WAL first"
        );
        let survivor = VectorIndex::open(&path).expect("destination must survive intact");
        assert_eq!(survivor.record_count(), 1);
        assert_eq!(
            survivor.wal_record_count(),
            1,
            "acknowledged WAL record must survive a refused install"
        );
        drop(survivor);
    }

    /// The correct-by-construction path: a replacement built with the
    /// carried-forward generation installs cleanly, and the destination's
    /// surviving sidecar is superseded — never adopted — because its records
    /// bind to the replaced generation.
    #[test]
    fn install_replacement_with_carried_generation_supersedes_stale_wal() {
        let path = temp_index_path("install-gen-carried");
        let mut writer = VectorIndex::create(&path, "old", 4).expect("writer");
        writer
            .write_record("main-old", &[1.0, 0.0, 0.0, 0.0])
            .expect("write old main");
        writer.finish().expect("finish old main");
        let mut old = VectorIndex::open(&path).expect("open old generation");
        old.append("wal-old", &[0.0, 1.0, 0.0, 0.0])
            .expect("append old WAL");
        drop(old);

        let replacement_path = path.with_extension("replacement");
        let destination_gen =
            VectorIndex::peek_compaction_gen(&path).expect("peek destination generation");
        let mut replacement_writer = VectorIndex::create(&replacement_path, "new", 4)
            .expect("replacement writer")
            .with_generation(next_generation(destination_gen));
        replacement_writer
            .write_record("main-new", &[0.0, 0.0, 1.0, 0.0])
            .expect("write replacement record");
        replacement_writer.finish().expect("finish replacement");

        let installed = VectorIndex::install_replacement(&path, &replacement_path)
            .expect("carried-generation replacement installs");
        assert_eq!(installed.record_count(), 1);
        assert_eq!(
            installed.wal_record_count(),
            0,
            "the superseded sidecar must never be adopted"
        );
        assert!(
            installed
                .live_doc_ids()
                .expect("live ids")
                .contains("main-new")
        );
        drop(installed);
        assert!(
            !wal::wal_path_for(&path).exists(),
            "a healthy install leaves no sidecar residue"
        );
    }

    /// A reader that maps the destination must not block installing a new
    /// generation over it, and keeps the generation it mapped. On Windows,
    /// tempfile's `persist` (`MoveFileExW`) refused this with "Access is
    /// denied" while any handle was open, so a search process holding the
    /// index failed every install over it.
    #[test]
    fn install_replacement_succeeds_while_a_reader_maps_the_destination() {
        let path = temp_index_path("install-under-reader");
        let mut writer = VectorIndex::create(&path, "old", 4).expect("writer");
        writer
            .write_record("main-old", &[1.0, 0.0, 0.0, 0.0])
            .expect("write old main");
        writer.finish().expect("finish old main");
        let reader = VectorIndex::open_read_only(&path).expect("reader maps the destination");

        let replacement_path = path.with_extension("replacement");
        let destination_gen =
            VectorIndex::peek_compaction_gen(&path).expect("peek destination generation");
        let mut replacement_writer = VectorIndex::create(&replacement_path, "new", 4)
            .expect("replacement writer")
            .with_generation(next_generation(destination_gen));
        replacement_writer
            .write_record("main-new", &[0.0, 0.0, 1.0, 0.0])
            .expect("write replacement record");
        replacement_writer.finish().expect("finish replacement");

        let installed = VectorIndex::install_replacement(&path, &replacement_path)
            .expect("installs while a reader maps the destination");
        let installed_ids = installed.live_doc_ids().expect("installed ids");
        assert!(installed_ids.contains("main-new") && !installed_ids.contains("main-old"));
        assert!(
            !replacement_path.exists(),
            "the replacement is moved into place, not copied"
        );
        let reader_ids = reader.live_doc_ids().expect("reader ids");
        assert!(
            reader_ids.contains("main-old") && !reader_ids.contains("main-new"),
            "the open reader keeps the generation it mapped"
        );
        drop(installed);
        drop(reader);
    }

    #[test]
    fn replace_with_empty_cannot_resurrect_previous_wal_entries() {
        let path = temp_index_path("wal-replace-empty");
        let mut writer = VectorIndex::create(&path, "old", 4).expect("writer");
        writer
            .write_record("main-old", &[1.0, 0.0, 0.0, 0.0])
            .expect("write old main");
        writer.finish().expect("finish old main");

        let mut old = VectorIndex::open(&path).expect("open old generation");
        old.append("wal-old", &[0.0, 1.0, 0.0, 0.0])
            .expect("append old WAL");
        assert!(wal::wal_path_for(&path).exists());
        drop(old);

        assert!(
            VectorIndex::replace_with_empty(&path, "invalid", "", 0).is_err(),
            "replacement validation must fail before touching the old generation"
        );
        let intact = VectorIndex::open(&path).expect("reopen generation after rejected replace");
        assert_eq!(intact.record_count(), 1);
        assert_eq!(intact.wal_record_count(), 1);
        drop(intact);

        let replacement = VectorIndex::replace_with_empty(&path, "new", "rev-next", 4)
            .expect("replace generation");
        assert_eq!(replacement.embedder_id(), "new");
        assert_eq!(replacement.embedder_revision(), "rev-next");
        assert_eq!(replacement.record_count(), 0);
        assert_eq!(replacement.wal_record_count(), 0);
        assert!(!wal::wal_path_for(&path).exists());
        drop(replacement);

        let reopened = VectorIndex::open(&path).expect("reopen replacement");
        let hits = reopened
            .search_top_k(&[1.0, 1.0, 0.0, 0.0], 10, None)
            .expect("search replacement");
        assert!(hits.is_empty(), "old WAL entries must not be resurrected");
    }

    #[test]
    fn append_batch_preserves_survivor_and_last_occurrence_order_after_retry() {
        fn entries(rows: &[(&str, f32)]) -> Vec<(String, Vec<f32>)> {
            rows.iter()
                .map(|&(id, value)| (id.to_owned(), vec![value]))
                .collect()
        }
        fn observed(index: &VectorIndex) -> Vec<(&str, u32)> {
            index
                .wal_records()
                .map(|(id, values)| (id, values[0].to_bits()))
                .collect()
        }

        let path = temp_index_path("wal-stable-batch-order");
        let mut writer = VectorIndex::create(&path, "test", 1).unwrap();
        writer.write_record("main", &[1.0]).unwrap();
        writer.finish().unwrap();

        let mut index = VectorIndex::open_writer(&path).unwrap();
        let resident = [("a", 1.0), ("b", 2.0), ("c", 3.0), ("d", 4.0)];
        index.append_batch(&entries(&resident)).unwrap();
        let batch = entries(&[
            ("d", 5.0),
            ("e", 6.0),
            ("b", 7.0),
            ("d", 8.0),
            ("main", 9.0),
        ]);
        let wal_path = wal::wal_path_for(&path);
        let before = fs::read(&wal_path).unwrap();
        let fault = wal::fail_append_at(wal::WalAppendIoStage::Batch, None);
        assert!(index.append_batch(&batch).is_err());
        drop(fault);
        assert_eq!(observed(&index), resident.map(|(id, v)| (id, v.to_bits())));
        assert_eq!(fs::read(&wal_path).unwrap(), before);
        assert!(!index.is_deleted(0));

        index.append_batch(&batch).unwrap();
        let expected = [
            ("a", 1_f32),
            ("c", 3.0),
            ("e", 6.0),
            ("b", 7.0),
            ("d", 8.0),
            ("main", 9.0),
        ]
        .map(|(id, v)| (id, v.to_bits()));
        assert!(index.is_deleted(0));
        assert_eq!(observed(&index), expected);
        drop(index);
        let reader = VectorIndex::open_read_only(&path).unwrap();
        assert_eq!(observed(&reader), expected);
    }

    #[test]
    fn append_batch_all_searchable() {
        let path = temp_index_path("wal-append-batch");
        let dim = 4;

        let mut writer = VectorIndex::create(&path, "test", dim).expect("writer");
        writer
            .write_record("main-0", &[1.0, 0.0, 0.0, 0.0])
            .expect("write");
        writer.finish().expect("finish");

        let mut index = VectorIndex::open(&path).expect("open");
        index
            .append_batch(&[
                ("wal-0".to_owned(), vec![0.0, 1.0, 0.0, 0.0]),
                ("wal-1".to_owned(), vec![0.0, 0.0, 1.0, 0.0]),
                ("wal-2".to_owned(), vec![0.0, 0.0, 0.0, 1.0]),
            ])
            .expect("append batch");
        assert_eq!(index.wal_record_count(), 3);

        let hits = index
            .search_top_k(&[1.0, 1.0, 1.0, 1.0], 10, None)
            .expect("search");
        assert_eq!(hits.len(), 4, "all 4 vectors should be returned");
    }

    #[test]
    fn compaction_merges_wal_into_main() {
        let path = temp_index_path("wal-compact");
        let dim = 4;

        let mut writer = VectorIndex::create(&path, "test", dim).expect("writer");
        writer
            .write_record("main-0", &[1.0, 0.0, 0.0, 0.0])
            .expect("write");
        writer.finish().expect("finish");

        let mut index = VectorIndex::open(&path).expect("open");
        index
            .append("wal-0", &[0.0, 1.0, 0.0, 0.0])
            .expect("append");
        index
            .append("wal-1", &[0.0, 0.0, 1.0, 0.0])
            .expect("append");

        assert_eq!(index.record_count(), 1);
        assert_eq!(index.wal_record_count(), 2);

        let stats = index.compact().expect("compact");
        assert_eq!(stats.main_records_before, 1);
        assert_eq!(stats.wal_records, 2);
        assert_eq!(stats.total_records_after, 3);
        assert_eq!(index.record_count(), 3);
        assert_eq!(index.wal_record_count(), 0);
        assert!(!wal::wal_path_for(&path).exists(), "WAL should be deleted");

        // All records should still be searchable from main index.
        let hits = index
            .search_top_k(&[1.0, 1.0, 1.0, 1.0], 10, None)
            .expect("search");
        assert_eq!(hits.len(), 3);
    }

    #[test]
    fn compaction_preserves_usable_main_duplicates_across_restart() {
        for precision in [Quantization::F16, Quantization::F32] {
            for damaged in [0.0_f32, f32::NAN, f32::INFINITY, f32::MAX] {
                let path = temp_index_path("compact-usable-duplicate");
                let mut writer =
                    VectorIndex::create_with_revision(&path, "signal", "", 2, precision).unwrap();
                writer.write_record("recoverable", &[1.0, 0.0]).unwrap();
                writer.write_record("recoverable", &[0.0, 1.0]).unwrap();
                writer.finish().unwrap();

                // Damage the later physical copy only after the writer has
                // admitted valid inputs. The earlier copy remains searchable.
                let reader = VectorIndex::open_read_only(&path).unwrap();
                assert_eq!(reader.record_count(), 2);
                let offset = reader.vector_start(1).unwrap();
                let mut bytes = fs::read(&path).unwrap();
                let encoded = match precision {
                    Quantization::F16 => f16::from_f32(damaged).to_le_bytes().to_vec(),
                    Quantization::F32 => damaged.to_le_bytes().to_vec(),
                };
                let width = encoded.len();
                bytes[offset..offset + width].copy_from_slice(&encoded);
                bytes[offset + width..offset + 2 * width].fill(0);
                drop(reader);
                fs::write(&path, bytes).unwrap();

                let verify = |index: &VectorIndex| {
                    let found = index
                        .search_top_k_classified(&[1.0, 0.0], 10, None)
                        .unwrap();
                    assert_eq!(found.zero_signal, None);
                    assert_eq!(found.hits.len(), 2);
                    assert_eq!(found.hits[0].doc_id, "recoverable");
                    assert_eq!(found.hits[0].score, 1.0);
                    assert_eq!(found.hits[1].doc_id, "unrelated-update");
                };
                let mut index = VectorIndex::open(&path).unwrap();
                // An unrelated WAL update causes compaction to deduplicate
                // the main rows too; it must not erase their only usable copy.
                index.append("unrelated-update", &[-1.0, 0.0]).unwrap();
                verify(&index);
                assert_eq!(index.compact().unwrap().total_records_after, 2);
                verify(&index);
                drop(index);
                verify(&VectorIndex::open_read_only(&path).unwrap());
            }
        }
    }

    #[test]
    fn compaction_duplicate_recovery_preserves_latest_healthy_rows_and_wal_authority() {
        for precision in [Quantization::F16, Quantization::F32] {
            let path = temp_index_path("compact-duplicate-authority");
            let mut writer =
                VectorIndex::create_with_revision(&path, "signal", "", 2, precision).unwrap();
            for id in ["healthy", "wal-replaced", "wal-unusable"] {
                writer.write_record(id, &[1.0, 0.0]).unwrap();
                writer.write_record(id, &[0.0, 1.0]).unwrap();
            }
            writer.finish().unwrap();
            // Legacy WAL data can contain an unusable replacement. It is
            // still newer source content, so never resurrect a main vector.
            let entries = [
                ("wal-replaced", vec![-1.0, 0.0]),
                ("wal-unusable", vec![0.0, 0.0]),
            ]
            .map(|(id, embedding)| wal::WalEntry {
                doc_id: id.to_owned(),
                doc_id_hash: fnv1a_hash(id.as_bytes()),
                embedding,
            });
            wal::append_wal_batch(
                &wal::wal_path_for(&path),
                &entries,
                2,
                precision,
                next_generation(VectorIndex::peek_compaction_gen(&path).unwrap()),
                true,
            )
            .unwrap();
            let verify = |index: &VectorIndex| {
                let found = index
                    .search_top_k_classified(&[0.0, 1.0], 10, None)
                    .unwrap();
                assert_eq!(found.zero_signal, None);
                assert_eq!(found.hits.len(), 2);
                assert_eq!(found.hits[0].doc_id, "healthy");
                assert_eq!(found.hits[0].score, 1.0);
                assert_eq!(found.hits[1].doc_id, "wal-replaced");
                assert_eq!(found.hits[1].score, 0.0);
            };
            let mut index = VectorIndex::open(&path).unwrap();
            verify(&index);
            assert_eq!(index.compact().unwrap().total_records_after, 3);
            verify(&index);
            let healthy = index.find_index_by_doc_id("healthy").unwrap().unwrap();
            assert_eq!(index.vector_at_f32(healthy).unwrap(), [0.0, 1.0]);
            let replaced = index.find_index_by_doc_id("wal-replaced").unwrap().unwrap();
            assert_eq!(index.vector_at_f32(replaced).unwrap(), [-1.0, 0.0]);
            drop(index);
            verify(&VectorIndex::open_read_only(&path).unwrap());
        }
    }

    #[test]
    fn needs_compaction_threshold() {
        let path = temp_index_path("wal-threshold");
        let dim = 4;

        let mut writer = VectorIndex::create(&path, "test", dim).expect("writer");
        for i in 0..10 {
            writer
                .write_record(&format!("main-{i}"), &sample_vector(0.1, dim))
                .expect("write");
        }
        writer.finish().expect("finish");

        let mut index = VectorIndex::open(&path).expect("open");
        index.set_wal_config(WalConfig {
            compaction_threshold: 5,
            compaction_ratio: 0.10,
            fsync_on_write: false,
        });

        assert!(!index.needs_compaction());

        // Add 1 entry: ratio = 1/10 = 0.10, hits the ratio threshold.
        index
            .append("wal-0", &sample_vector(0.2, dim))
            .expect("append");
        assert!(index.needs_compaction());
    }

    #[test]
    fn wal_survives_reopen() {
        let path = temp_index_path("wal-reopen");
        let dim = 4;

        let mut writer = VectorIndex::create(&path, "test", dim).expect("writer");
        writer
            .write_record("main-0", &[1.0, 0.0, 0.0, 0.0])
            .expect("write");
        writer.finish().expect("finish");

        // Append and drop.
        {
            let mut index = VectorIndex::open(&path).expect("open");
            index
                .append("wal-0", &[0.0, 1.0, 0.0, 0.0])
                .expect("append");
        }

        // Reopen — WAL should be loaded automatically.
        let index = VectorIndex::open(&path).expect("reopen");
        assert_eq!(index.wal_record_count(), 1);

        let hits = index
            .search_top_k(&[0.0, 1.0, 0.0, 0.0], 10, None)
            .expect("search");
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].doc_id, "wal-0");
    }

    #[test]
    fn append_dimension_mismatch_rejected() {
        let path = temp_index_path("wal-dim-mismatch");
        let dim = 4;

        let mut writer = VectorIndex::create(&path, "test", dim).expect("writer");
        writer
            .write_record("main-0", &sample_vector(1.0, dim))
            .expect("write");
        writer.finish().expect("finish");

        let mut index = VectorIndex::open(&path).expect("open");
        let err = index
            .append("bad", &[1.0, 2.0])
            .expect_err("should reject wrong dimension");
        assert!(matches!(err, SearchError::DimensionMismatch { .. }));
        assert_eq!(
            index.wal_record_count(),
            0,
            "failed append should not persist"
        );
    }

    #[test]
    fn compact_empty_wal_is_noop() {
        let path = temp_index_path("wal-compact-empty");
        let dim = 4;

        let mut writer = VectorIndex::create(&path, "test", dim).expect("writer");
        writer
            .write_record("main-0", &sample_vector(1.0, dim))
            .expect("write");
        writer.finish().expect("finish");

        let mut index = VectorIndex::open(&path).expect("open");
        let stats = index.compact().expect("compact empty WAL");
        assert_eq!(stats.wal_records, 0);
        assert_eq!(stats.total_records_after, 1);
    }

    #[test]
    fn wal_entries_rank_correctly_against_main() {
        let path = temp_index_path("wal-ranking");
        let dim = 4;

        // Main index has a mediocre match.
        let mut writer = VectorIndex::create(&path, "test", dim).expect("writer");
        writer
            .write_record("main-mediocre", &[0.5, 0.5, 0.0, 0.0])
            .expect("write");
        writer.finish().expect("finish");

        // WAL has a perfect match.
        let mut index = VectorIndex::open(&path).expect("open");
        index
            .append("wal-perfect", &[1.0, 0.0, 0.0, 0.0])
            .expect("append");

        let hits = index
            .search_top_k(&[1.0, 0.0, 0.0, 0.0], 2, None)
            .expect("search");
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].doc_id, "wal-perfect");
        assert!(hits[0].score > hits[1].score);
    }

    #[test]
    fn append_duplicate_doc_id_both_searchable() {
        let path = temp_index_path("wal-dup-docid");
        let dim = 4;

        let mut writer = VectorIndex::create(&path, "test", dim).expect("writer");
        writer
            .write_record("doc-a", &[1.0, 0.0, 0.0, 0.0])
            .expect("write");
        writer.finish().expect("finish");

        let mut index = VectorIndex::open(&path).expect("open");
        // Append a second entry with the same doc_id but different vector.
        index
            .append("doc-a", &[0.0, 0.0, 0.0, 1.0])
            .expect("append duplicate");
        assert_eq!(index.wal_record_count(), 1);

        // WAL entry shadows the main-index entry (WAL is newer).
        let hits = index
            .search_top_k(&[1.0, 0.0, 0.0, 0.0], 10, None)
            .expect("search");
        assert_eq!(
            hits.len(),
            1,
            "WAL shadows main — only WAL entry should appear"
        );
        assert_eq!(hits[0].doc_id, "doc-a");
    }

    #[test]
    fn append_retires_all_older_main_rows_for_the_same_document() {
        for precision in [Quantization::F16, Quantization::F32] {
            let path = temp_index_path("wal-all-main-duplicates");
            let mut writer =
                VectorIndex::create_with_revision(&path, "test", "r1", 2, precision).unwrap();
            writer.write_record("updated", &[1.0, 0.0]).unwrap();
            writer.write_record("updated", &[0.75, 0.0]).unwrap();
            writer.write_record("survivor", &[0.5, 0.0]).unwrap();
            writer.finish().unwrap();
            let mut index = VectorIndex::open_writer(&path).unwrap();
            index.append("updated", &[0.0, 1.0]).unwrap();
            let check = |index: &VectorIndex| {
                assert!(index.find_index_by_doc_id("updated").unwrap().is_none());
                assert_eq!(index.tombstone_count(), 2);
                let best = index.search_top_k(&[1.0, 0.0], 1, None).unwrap();
                assert_eq!(best[0].doc_id, "survivor");
                let all = index.search_top_k(&[1.0, 0.0], 4, None).unwrap();
                assert_eq!(all.len(), 2);
                assert_eq!(all[1].doc_id, "updated");
                assert_eq!(all[1].score.to_bits(), 0.0_f32.to_bits());
                assert_eq!(all[1].index, 3, "winner retains its public WAL row");
            };
            check(&index);
            drop(index);
            check(&VectorIndex::open_read_only(&path).unwrap());
        }
    }

    #[test]
    fn append_large_batch_100_vectors() {
        let path = temp_index_path("wal-large-batch");
        let dim = 8;

        let mut writer = VectorIndex::create(&path, "test", dim).expect("writer");
        writer
            .write_record("main-0", &sample_vector(1.0, dim))
            .expect("write");
        writer.finish().expect("finish");

        let mut index = VectorIndex::open(&path).expect("open");
        let batch: Vec<(String, Vec<f32>)> = (0..100)
            .map(|i| {
                #[allow(clippy::cast_precision_loss)]
                // Offset keeps wal-000 above the zero-norm writer gate while
                // staying below main-0's base of 1.0 for the ranking assert.
                let base = (i as f32).mul_add(0.01, 0.005);
                (format!("wal-{i:03}"), sample_vector(base, dim))
            })
            .collect();
        index.append_batch(&batch).expect("large batch");
        assert_eq!(index.wal_record_count(), 100);

        let hits = index
            .search_top_k(&sample_vector(1.0, dim), 5, None)
            .expect("search");
        assert_eq!(hits.len(), 5);
        // The main-0 (base=1.0) should rank near the top with query [1.0, ...].
        assert!(hits.iter().any(|h| h.doc_id == "main-0"));
    }

    #[test]
    fn concurrent_append_and_search() {
        use std::sync::Arc;

        let path = temp_index_path("wal-concurrent");
        let dim = 4;

        let mut writer = VectorIndex::create(&path, "test", dim).expect("writer");
        for i in 0..10 {
            writer
                .write_record(&format!("main-{i}"), &sample_vector(0.1, dim))
                .expect("write");
        }
        writer.finish().expect("finish");

        // Append sequentially (VectorIndex is not Send+Sync for shared mutation),
        // then search from multiple threads using a snapshot.
        let mut index = VectorIndex::open(&path).expect("open");
        for i in 0..20 {
            index
                .append(&format!("wal-{i}"), &sample_vector(0.5, dim))
                .expect("append");
        }

        let index = Arc::new(index);
        let query = sample_vector(1.0, dim);

        let handles: Vec<_> = (0..4)
            .map(|_| {
                let idx = Arc::clone(&index);
                let q = query.clone();
                std::thread::spawn(move || idx.search_top_k(&q, 10, None).expect("search"))
            })
            .collect();

        for handle in handles {
            let hits = handle.join().expect("thread join");
            assert_eq!(hits.len(), 10);
            // All scores should be positive (dot product of positive vectors).
            assert!(hits.iter().all(|h| h.score > 0.0));
        }
    }

    #[test]
    fn wal_record_count_across_append_compact_cycles() {
        let path = temp_index_path("wal-count-cycle");
        let dim = 4;

        let mut writer = VectorIndex::create(&path, "test", dim).expect("writer");
        writer
            .write_record("main-0", &sample_vector(1.0, dim))
            .expect("write");
        writer.finish().expect("finish");

        let mut index = VectorIndex::open(&path).expect("open");
        assert_eq!(index.wal_record_count(), 0);
        assert_eq!(index.record_count(), 1);

        // Append 3 entries.
        index.append("w1", &sample_vector(0.1, dim)).expect("a1");
        index.append("w2", &sample_vector(0.2, dim)).expect("a2");
        index.append("w3", &sample_vector(0.3, dim)).expect("a3");
        assert_eq!(index.wal_record_count(), 3);
        assert_eq!(index.record_count(), 1);

        // Compact.
        index.compact().expect("compact");
        assert_eq!(index.wal_record_count(), 0);
        assert_eq!(index.record_count(), 4);

        // Append 2 more.
        index.append("w4", &sample_vector(0.4, dim)).expect("a4");
        index.append("w5", &sample_vector(0.5, dim)).expect("a5");
        assert_eq!(index.wal_record_count(), 2);
        assert_eq!(index.record_count(), 4);

        // Total searchable = 4 + 2 = 6.
        let hits = index
            .search_top_k(&sample_vector(1.0, dim), 100, None)
            .expect("search");
        assert_eq!(hits.len(), 6);
    }

    /// Minimal `tracing` subscriber that records every WARN-or-worse event
    /// message. The crate has no subscriber dev-dependency, and the
    /// regression below is invisible to every other observable: compaction
    /// used to reload through `open` while the just-merged WAL sidecar was
    /// still on disk, so the reload classified it as stale and warned about
    /// discarding entries it had already absorbed.
    #[derive(Default)]
    pub struct WarnRecorder {
        messages: std::sync::Mutex<Vec<String>>,
    }

    impl WarnRecorder {
        #[must_use]
        pub fn messages(&self) -> Vec<String> {
            self.messages.lock().expect("recorded warnings").clone()
        }
    }

    impl tracing::Subscriber for WarnRecorder {
        fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
            *metadata.level() <= tracing::Level::WARN
        }

        fn new_span(&self, _span: &tracing::span::Attributes<'_>) -> tracing::span::Id {
            tracing::span::Id::from_u64(1)
        }

        fn record(&self, _span: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}

        fn record_follows_from(&self, _span: &tracing::span::Id, _follows: &tracing::span::Id) {}

        fn event(&self, event: &tracing::Event<'_>) {
            struct MessageVisitor(String);
            impl tracing::field::Visit for MessageVisitor {
                fn record_debug(
                    &mut self,
                    field: &tracing::field::Field,
                    value: &dyn std::fmt::Debug,
                ) {
                    if field.name() == "message" {
                        self.0 = format!("{value:?}");
                    }
                }
            }
            let mut visitor = MessageVisitor(String::new());
            event.record(&mut visitor);
            self.messages.lock().unwrap().push(visitor.0);
        }

        fn enter(&self, _span: &tracing::span::Id) {}

        fn exit(&self, _span: &tracing::span::Id) {}
    }

    #[test]
    fn compaction_reload_does_not_warn_about_the_wal_it_just_merged() {
        let path = temp_index_path("wal-compact-reload-quiet");
        let dim = 4;

        let mut writer = VectorIndex::create(&path, "test", dim).expect("writer");
        writer
            .write_record("main-0", &sample_vector(1.0, dim))
            .expect("write");
        writer.finish().expect("finish");

        let mut index = VectorIndex::open(&path).expect("open");
        index.append("w1", &sample_vector(0.1, dim)).expect("a1");
        index.append("w2", &sample_vector(0.2, dim)).expect("a2");
        assert!(
            wal::wal_path_for(&path).exists(),
            "append must create the sidecar"
        );

        let recorder = std::sync::Arc::new(WarnRecorder::default());
        let stats = tracing::subscriber::with_default(std::sync::Arc::clone(&recorder), || {
            index.compact().expect("compact")
        });
        assert_eq!(stats.wal_records, 2);
        assert_eq!(stats.total_records_after, 3);

        let warnings = recorder.messages();
        assert!(
            warnings.is_empty(),
            "compacting a live WAL must not warn about discarding it: {warnings:?}"
        );
        assert!(
            !wal::wal_path_for(&path).exists(),
            "the merged sidecar must be gone after compaction"
        );

        // The merged entries are durable and a later append still lands in a
        // fresh, valid sidecar for the new generation.
        index.append("w3", &sample_vector(0.3, dim)).expect("a3");
        drop(index);
        let reopened = VectorIndex::open(&path).expect("reopen");
        assert_eq!(reopened.record_count(), 3);
        assert_eq!(reopened.wal_record_count(), 1);
    }

    /// A main-generation tombstone is an in-place write through the shared
    /// mapping; consumers fingerprint the generation by file metadata, so the
    /// write must be visible as a timestamp change on every filesystem
    /// (tmpfs does not bump mtime for a write to an already-dirty page).
    #[test]
    fn soft_delete_of_a_main_record_bumps_the_file_timestamp() {
        let path = temp_index_path("soft-delete-touches-main");
        let dim = 4;
        let mut writer = VectorIndex::create(&path, "test", dim).expect("writer");
        writer
            .write_record("main-0", &sample_vector(1.0, dim))
            .expect("write");
        writer.finish().expect("finish");

        let before = std::fs::metadata(&path)
            .expect("metadata before")
            .modified()
            .expect("mtime before");
        // Coarse-clock filesystems stamp at jiffy resolution; step past it.
        std::thread::sleep(Duration::from_millis(20));

        let mut index = VectorIndex::open(&path).expect("open");
        assert!(index.soft_delete("main-0").expect("tombstone main record"));
        drop(index);

        let after = std::fs::metadata(&path)
            .expect("metadata after")
            .modified()
            .expect("mtime after");
        assert!(
            after > before,
            "an in-place tombstone must advance the file's mtime: before={before:?} after={after:?}"
        );
    }

    /// A `RaptorQ` sidecar encodes exact bytes; every write that changes the
    /// main file must drop it, or a later repair restores stale contents.
    #[test]
    fn blocked_fec_retirement_preserves_main_bytes_and_acknowledged_wal() {
        let path = temp_index_path("blocked-fec");
        let mut builder = VectorIndex::create(&path, "old", 2).unwrap();
        builder.write_record("live", &[1.0, 0.0]).unwrap();
        builder.finish().unwrap();
        let original = fs::read(&path).unwrap();
        let fec = durability_sidecar_path(&path);
        fs::create_dir(&fec).unwrap();
        assert!(VectorIndex::create(&path, "new", 2).unwrap().finish().is_err());
        let mut owner = VectorIndex::open_writer(&path).unwrap();
        assert!(owner.soft_delete("live").is_err());
        owner.append("live", &[0.0, 1.0]).unwrap();
        assert_eq!(owner.wal_record_count(), 1);
        assert_eq!(owner.tombstone_count(), 0);
        assert!(owner.compact().is_err());
        drop(owner);
        assert_eq!(fs::read(&path).unwrap(), original);
        assert_eq!(VectorIndex::open_read_only(&path).unwrap().wal_record_count(), 1);
    }

    #[test]
    fn fresh_creation_preserves_an_orphan_repair_image() {
        let path = temp_index_path("orphan-protected");
        let fec = durability_sidecar_path(&path);
        fs::write(&fec, b"last remaining recovery data").unwrap();
        assert!(VectorIndex::create(&path, "new", 2).unwrap().finish().is_err());
        assert!(!path.exists());
        assert_eq!(fs::read(&fec).unwrap(), b"last remaining recovery data");
    }

    #[test]
    fn main_file_writes_remove_the_durability_sidecar() {
        let path = temp_index_path("sidecar-invalidated-by-writes");
        let dim = 4;
        let sidecar = PathBuf::from(format!("{}.fec", path.display()));

        let mut writer = VectorIndex::create(&path, "test", dim).expect("writer");
        writer
            .write_record("main-0", &sample_vector(1.0, dim))
            .expect("write");
        writer
            .write_record("main-1", &sample_vector(0.5, dim))
            .expect("write");
        VectorIndex::create(&path, "predecessor", dim).unwrap().finish().unwrap();
        std::fs::write(&sidecar, b"stale sidecar from before finish").expect("plant sidecar");
        writer.finish().expect("finish");
        assert!(
            !sidecar.exists(),
            "finish must drop a sidecar built for older bytes"
        );

        // Compaction rewrites the main file.
        std::fs::write(&sidecar, b"stale sidecar from before compaction").expect("plant sidecar");
        let mut index = VectorIndex::open(&path).expect("open");
        index
            .append("w1", &sample_vector(0.1, dim))
            .expect("append");
        index.compact().expect("compact");
        assert!(!sidecar.exists(), "compaction must drop the sidecar");

        // An in-place tombstone changes the main file too.
        std::fs::write(&sidecar, b"stale sidecar from before tombstone").expect("plant sidecar");
        assert!(index.soft_delete("main-0").expect("tombstone"));
        assert!(
            !sidecar.exists(),
            "an in-place tombstone must drop the sidecar"
        );

        // A WAL-only tombstone leaves the main file untouched and the sidecar alive.
        std::fs::write(&sidecar, b"sidecar for the current bytes").expect("plant sidecar");
        index
            .append("w2", &sample_vector(0.2, dim))
            .expect("append");
        assert!(index.soft_delete("w2").expect("wal-only tombstone"));
        assert!(
            sidecar.exists(),
            "a WAL-only tombstone does not change the main file"
        );

        drop(index);
    }

    #[test]
    fn soft_delete_removes_wal_only_record_and_persists() {
        let path = temp_index_path("wal-soft-delete-only");
        let dim = 4;

        let mut writer = VectorIndex::create(&path, "test", dim).expect("writer");
        writer
            .write_record("main-0", &sample_vector(1.0, dim))
            .expect("write");
        writer.finish().expect("finish");

        let mut index = VectorIndex::open(&path).expect("open");
        index
            .append("wal-only", &[0.0, 1.0, 0.0, 0.0])
            .expect("append wal-only");
        assert_eq!(index.wal_record_count(), 1);

        assert!(index.soft_delete("wal-only").expect("soft delete wal-only"));
        assert_eq!(index.wal_record_count(), 0);
        let hits = index
            .search_top_k(&[0.0, 1.0, 0.0, 0.0], 10, None)
            .expect("search");
        assert!(hits.iter().all(|hit| hit.doc_id != "wal-only"));

        drop(index);
        let reopened = VectorIndex::open(&path).expect("reopen");
        assert_eq!(reopened.wal_record_count(), 0);
        let reopened_hits = reopened
            .search_top_k(&[0.0, 1.0, 0.0, 0.0], 10, None)
            .expect("search after reopen");
        assert!(reopened_hits.iter().all(|hit| hit.doc_id != "wal-only"));
    }

    #[test]
    fn soft_delete_clears_pending_wal_updates_for_same_doc_id() {
        let path = temp_index_path("wal-soft-delete-main-and-wal");
        let dim = 4;

        let mut writer = VectorIndex::create(&path, "test", dim).expect("writer");
        writer
            .write_record("doc-a", &[1.0, 0.0, 0.0, 0.0])
            .expect("write doc-a");
        writer.finish().expect("finish");

        let mut index = VectorIndex::open(&path).expect("open");
        index
            .append("doc-a", &[0.0, 1.0, 0.0, 0.0])
            .expect("append doc-a update");
        index
            .append("doc-b", &[0.0, 0.0, 1.0, 0.0])
            .expect("append doc-b");
        assert_eq!(index.wal_record_count(), 2);

        assert!(index.soft_delete("doc-a").expect("soft delete doc-a"));
        assert_eq!(
            index.wal_record_count(),
            1,
            "doc-a WAL entries should be purged"
        );

        let hits = index
            .search_top_k(&[0.0, 1.0, 0.0, 0.0], 10, None)
            .expect("search");
        assert!(
            hits.iter().all(|hit| hit.doc_id != "doc-a"),
            "doc-a should not be searchable from main or WAL"
        );
        assert!(hits.iter().any(|hit| hit.doc_id == "doc-b"));
    }

    #[test]
    fn empty_index_append_only() {
        let path = temp_index_path("wal-empty-append");
        let dim = 4;

        // Create an empty main index.
        let writer = VectorIndex::create(&path, "test", dim).expect("writer");
        writer.finish().expect("finish");

        let mut index = VectorIndex::open(&path).expect("open");
        assert_eq!(index.record_count(), 0);

        // Append to empty index via WAL.
        index
            .append("first", &[1.0, 0.0, 0.0, 0.0])
            .expect("append");
        assert_eq!(index.wal_record_count(), 1);

        // Should still be searchable.
        let hits = index
            .search_top_k(&[1.0, 0.0, 0.0, 0.0], 10, None)
            .expect("search");
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].doc_id, "first");

        // Compact from empty main + WAL.
        let stats = index.compact().expect("compact");
        assert_eq!(stats.main_records_before, 0);
        assert_eq!(stats.wal_records, 1);
        assert_eq!(stats.total_records_after, 1);
        assert_eq!(index.record_count(), 1);
    }

    // ─── Quantization edge cases ────────────────────────────────────────

    #[test]
    fn quantization_bytes_per_element() {
        assert_eq!(Quantization::F32.bytes_per_element(), 4);
        assert_eq!(Quantization::F16.bytes_per_element(), 2);
    }

    #[test]
    fn quantization_from_wire_valid() {
        let path = Path::new("test.fsvi");
        assert_eq!(Quantization::from_wire(0, path).unwrap(), Quantization::F32);
        assert_eq!(Quantization::from_wire(1, path).unwrap(), Quantization::F16);
    }

    #[test]
    fn quantization_from_wire_invalid() {
        let path = Path::new("test.fsvi");
        assert!(Quantization::from_wire(2, path).is_err());
        assert!(Quantization::from_wire(255, path).is_err());
    }

    // ─── align_up edge cases ────────────────────────────────────────────

    #[test]
    fn align_up_zero_alignment() {
        assert_eq!(align_up(42, 0).unwrap(), 42);
    }

    #[test]
    fn align_up_already_aligned() {
        assert_eq!(align_up(128, 64).unwrap(), 128);
    }

    #[test]
    fn align_up_zero_value() {
        assert_eq!(align_up(0, 64).unwrap(), 0);
    }

    #[test]
    fn align_up_one_over() {
        assert_eq!(align_up(65, 64).unwrap(), 128);
    }

    // ─── fnv1a_hash edge cases ──────────────────────────────────────────

    #[test]
    fn fnv1a_hash_empty_input() {
        let hash = fnv1a_hash(b"");
        assert_eq!(hash, 0xcbf2_9ce4_8422_2325);
    }

    #[test]
    fn fnv1a_hash_deterministic() {
        let h1 = fnv1a_hash(b"hello");
        let h2 = fnv1a_hash(b"hello");
        assert_eq!(h1, h2);
    }

    #[test]
    fn fnv1a_hash_different_inputs_differ() {
        let h1 = fnv1a_hash(b"doc-a");
        let h2 = fnv1a_hash(b"doc-b");
        assert_ne!(h1, h2);
    }

    // ─── is_tombstoned_flags ────────────────────────────────────────────

    #[test]
    fn tombstone_flag_logic() {
        assert!(!is_tombstoned_flags(0x0000));
        assert!(is_tombstoned_flags(RECORD_FLAG_TOMBSTONE));
        assert!(is_tombstoned_flags(0x0003)); // tombstone + custom
        assert!(!is_tombstoned_flags(0x0002)); // only custom
    }

    // ─── validate_header_string ─────────────────────────────────────────

    #[test]
    fn validate_header_string_empty_embedder_id_rejected() {
        let result = validate_header_string("", "embedder_id");
        assert!(result.is_err());
    }

    #[test]
    fn validate_header_string_empty_embedder_revision_ok() {
        let result = validate_header_string("", "embedder_revision");
        assert!(result.is_ok());
    }

    #[test]
    fn validate_header_string_normal_ok() {
        let result = validate_header_string("potion-128M", "embedder_id");
        assert!(result.is_ok());
    }

    // ─── VectorMetadata clone/eq ────────────────────────────────────────

    #[test]
    fn vector_metadata_clone_eq() {
        let meta = VectorMetadata {
            fsvi_version: FSVI_VERSION,
            embedder_id: "test".to_owned(),
            embedder_revision: "v1".to_owned(),
            dimension: 256,
            quantization: Quantization::F16,
            compaction_gen: 0,
            publication_nonce: 0,
            record_count: 100,
            vectors_offset: 1024,
            identity_v2: None,
        };
        let cloned = meta.clone();
        assert_eq!(meta, cloned);
    }

    // ─── VectorIndex::create validation ─────────────────────────────────

    #[test]
    fn create_zero_dimension_rejected() {
        let path = temp_index_path("zero-dim");
        let result = VectorIndex::create(&path, "test", 0);
        assert!(result.is_err());
        assert!(matches!(
            result.unwrap_err(),
            SearchError::InvalidConfig { .. }
        ));
    }

    #[test]
    fn create_empty_embedder_id_rejected() {
        let path = temp_index_path("empty-embedder");
        let result = VectorIndex::create(&path, "", 4);
        assert!(result.is_err());
    }

    #[test]
    fn create_with_revision_empty_revision_ok() {
        let path = temp_index_path("empty-rev");
        let writer =
            VectorIndex::create_with_revision(&path, "test", "", 4, Quantization::F16).unwrap();
        writer.finish().unwrap();
        let index = VectorIndex::open(&path).unwrap();
        assert_eq!(index.embedder_revision(), "");
    }

    // ─── VectorIndexWriter rejection cases ──────────────────────────────

    #[test]
    fn write_record_nan_embedding_rejected() {
        let path = temp_index_path("nan-embed");
        let mut writer = VectorIndex::create(&path, "test", 3).unwrap();
        let result = writer.write_record("doc", &[1.0, f32::NAN, 0.0]);
        assert!(result.is_err());
        let err = format!("{}", result.unwrap_err());
        assert!(
            err.contains("non-finite"),
            "expected non-finite error, got: {err}"
        );
    }

    #[test]
    fn write_record_inf_embedding_rejected() {
        let path = temp_index_path("inf-embed");
        let mut writer = VectorIndex::create(&path, "test", 3).unwrap();
        let result = writer.write_record("doc", &[1.0, f32::INFINITY, 0.0]);
        assert!(result.is_err());
    }

    #[test]
    fn write_record_zero_norm_embedding_rejected() {
        // bd-tqhc: an all-zero vector can never match any query, so writers
        // reject it instead of planting a permanently unusable record.
        let path = temp_index_path("zero-norm-embed");
        let mut writer = VectorIndex::create(&path, "test", 3).unwrap();
        let result = writer.write_record("doc", &[0.0, 0.0, 0.0]);
        assert!(result.is_err());
        let err = format!("{}", result.unwrap_err());
        assert!(
            err.contains("non-zero"),
            "expected zero-norm rejection, got: {err}"
        );
    }

    #[test]
    fn writers_validate_the_precision_of_persisted_embeddings() {
        let below_f16 = [1.0e-9, 0.0];
        let above_f16 = [70_000.0, 1.0];
        let f16_min = [f16::from_bits(1).to_f32(), 0.0];
        let f16_max = [0.0, f16::from_bits(0x7bff).to_f32()];
        let mixed_rounding = [1.0e-9, 1.0];
        let query = [1.0, 1.0];
        for precision in [Quantization::F16, Quantization::F32] {
            for identity_complete in [false, true] {
                let path = temp_index_path("writer-encoded-signal");
                let binding = fsvi_v2_binding("signal", 2, precision, 62, 0x62);
                let mut writer = if identity_complete {
                    VectorIndex::create_v2(&path, binding.clone()).unwrap()
                } else {
                    VectorIndex::create_with_revision(&path, "signal", "", 2, precision).unwrap()
                };
                for (doc_id, vector) in [("tiny", below_f16), ("large", above_f16)] {
                    let result = writer.write_record(doc_id, &vector);
                    if precision == Quantization::F16 {
                        assert!(
                            matches!(result, Err(SearchError::InvalidConfig { field, reason, .. })
                                if field == "embedding" && reason.contains("F16 encoding"))
                        );
                    } else {
                        result.unwrap();
                    }
                }
                writer.write_record("f16-min", &f16_min).unwrap();
                writer.write_record("f16-max", &f16_max).unwrap();
                writer
                    .write_record("mixed-rounding", &mixed_rounding)
                    .unwrap();
                writer.finish().unwrap();

                let classified = if identity_complete {
                    admit_owned_v2_fixture(&path, &binding)
                        .unwrap()
                        .search_top_k_classified(&query, 10, None)
                        .unwrap()
                } else {
                    VectorIndex::open(&path)
                        .unwrap()
                        .search_top_k_classified(&query, 10, None)
                        .unwrap()
                };
                assert_eq!(classified.zero_signal, None);
                let ids: Vec<_> = classified
                    .hits
                    .iter()
                    .map(|hit| hit.doc_id.as_str())
                    .collect();
                let expected = if precision == Quantization::F16 {
                    &["f16-max", "mixed-rounding", "f16-min"][..]
                } else {
                    &["large", "f16-max", "mixed-rounding", "f16-min", "tiny"][..]
                };
                assert_eq!(ids, expected);
            }
        }
    }

    #[test]
    fn f16_wal_rejection_preserves_main_and_wal_rows_across_restart() {
        let path = temp_index_path("f16-rejection-restart");
        let wal_path = wal::wal_path_for(&path);
        let query = [1.0, 0.0];
        VectorIndex::create(&path, "signal", 2)
            .unwrap()
            .finish()
            .unwrap();
        let mut index = VectorIndex::open(&path).unwrap();
        assert_eq!(
            index
                .search_top_k_classified(&query, 10, None)
                .unwrap()
                .zero_signal,
            Some(ZeroSignalReason::NewlyCreatedEmpty)
        );
        index.append("main", &[1.0, 0.0]).unwrap();
        assert_eq!(index.compact().unwrap().wal_records, 1);
        index.append("wal", &[0.5, 0.0]).unwrap();
        let main_before = fs::read(&path).unwrap();
        let wal_before = fs::read(&wal_path).unwrap();

        for (doc_id, invalid) in [("main", [1.0e-9, 0.0]), ("wal", [70_000.0, 1.0])] {
            let refused = index.append_batch(&[
                ("partial-write".into(), vec![2.0, 0.0]),
                (doc_id.into(), invalid.to_vec()),
            ]);
            assert!(
                matches!(refused, Err(SearchError::InvalidConfig { field, reason, .. })
                    if field == "embedding" && reason.contains("F16 encoding"))
            );
            assert_eq!(fs::read(&path).unwrap(), main_before);
            assert_eq!(fs::read(&wal_path).unwrap(), wal_before);
        }
        let check_original_rows = |index: &VectorIndex| {
            let classified = index.search_top_k_classified(&query, 10, None).unwrap();
            assert_eq!(classified.zero_signal, None);
            let ids: Vec<_> = classified
                .hits
                .iter()
                .map(|hit| hit.doc_id.as_str())
                .collect();
            assert_eq!(ids, ["main", "wal"]);
        };
        check_original_rows(&index);
        drop(index);
        let mut reopened = VectorIndex::open(&path).unwrap();
        check_original_rows(&reopened);
        assert_eq!(reopened.compact().unwrap().wal_records, 1);
        assert_eq!(reopened.wal_record_count(), 0);
        check_original_rows(&reopened);
        assert_eq!(reopened.soft_delete_batch(&["main", "wal"]).unwrap(), 2);
        drop(reopened);
        let tombstoned = VectorIndex::open(&path).unwrap();
        let classified = tombstoned
            .search_top_k_classified(&query, 10, None)
            .unwrap();
        assert!(classified.hits.is_empty());
        assert_eq!(
            classified.zero_signal,
            Some(ZeroSignalReason::AllTombstoned)
        );
    }

    #[test]
    fn wal_search_ranks_at_stored_precision_before_reopen_and_compaction() {
        let query = [1.0, 1.0];
        let input = [
            ("near-first".to_owned(), vec![1.000_4, 0.0]),
            ("near-second".to_owned(), vec![1.0, 1.0 / 4096.0]),
        ];
        // Binary16 rounds the first row to 1.0 and preserves both components
        // of the second, making the order depend on the storage precision.
        let f16_expected = [("near-second", 1.0_f32 + 1.0 / 4096.0), ("near-first", 1.0)];
        let f32_expected = [
            ("near-first", 1.000_4_f32),
            ("near-second", 1.0 + 1.0 / 4096.0),
        ];
        for (precision, expected) in [
            (Quantization::F16, f16_expected),
            (Quantization::F32, f32_expected),
        ] {
            let path = temp_index_path("wal-stored-precision");
            VectorIndex::create_with_revision(&path, "signal", "", 2, precision)
                .unwrap()
                .finish()
                .unwrap();
            let check = |index: &VectorIndex| {
                let result = index.search_top_k_classified(&query, 2, None).unwrap();
                assert_eq!(result.zero_signal, None);
                let hits: Vec<_> = result
                    .hits
                    .iter()
                    .map(|hit| (hit.doc_id.as_str(), hit.score.to_bits()))
                    .collect();
                assert_eq!(
                    hits,
                    expected.map(|(doc_id, score)| (doc_id, score.to_bits()))
                );
            };
            let mut writer = VectorIndex::open(&path).unwrap();
            writer.append_batch(&input).unwrap();
            check(&writer);
            drop(writer);

            let mut reopened = VectorIndex::open(&path).unwrap();
            check(&reopened);
            assert_eq!(reopened.compact().unwrap().wal_records, 2);
            drop(reopened);
            check(&VectorIndex::open_read_only(&path).unwrap());
        }
    }

    #[test]
    fn append_zero_norm_embedding_rejected() {
        let path = temp_index_path("zero-norm-append");
        let mut writer = VectorIndex::create(&path, "test", 3).unwrap();
        writer.write_record("doc-live", &[1.0, 0.0, 0.0]).unwrap();
        writer.finish().unwrap();

        let mut index = VectorIndex::open(&path).unwrap();
        let result = index.append("doc-zero", &[0.0, 0.0, 0.0]);
        assert!(result.is_err());
        // The rejection must not have disturbed the live record.
        assert_eq!(index.record_count(), 1);
        assert_eq!(index.wal_record_count(), 0);
    }

    #[test]
    fn zero_signal_census_counts_are_consistent() {
        let path = temp_index_path("zero-signal-census");
        let mut writer = VectorIndex::create(&path, "test", 3).unwrap();
        writer.write_record("doc-a", &[1.0, 0.0, 0.0]).unwrap();
        writer.write_record("doc-b", &[0.0, 1.0, 0.0]).unwrap();
        writer.write_record("doc-c", &[0.0, 0.0, 1.0]).unwrap();
        writer.finish().unwrap();

        let mut index = VectorIndex::open(&path).unwrap();
        let healthy = index.zero_signal_state();
        assert_eq!(healthy.record_count, 3);
        assert_eq!(healthy.live_count, 3);
        assert_eq!(healthy.tombstone_count, 0);
        assert_eq!(healthy.wal_count, 0);
        assert_eq!(healthy.usable_vector_count, 3);
        assert_eq!(healthy.state_reason(), None);

        index.soft_delete("doc-b").unwrap();
        let after_delete = index.zero_signal_state();
        assert_eq!(after_delete.live_count, 2);
        assert_eq!(after_delete.tombstone_count, 1);
        assert_eq!(after_delete.usable_vector_count, 2);
        assert_eq!(index.live_count(), 2);
    }

    #[test]
    fn zero_signal_census_excludes_vectors_with_unreadable_document_ids() {
        let path = temp_index_path("zero-signal-census-unreadable-id");
        let mut writer = VectorIndex::create(&path, "signal", 2).unwrap();
        writer.write_record("unreadable", &[1.0, 0.0]).unwrap();
        writer.finish().unwrap();

        let mut bytes = fs::read(&path).unwrap();
        let (_, header_len) = parse_header(&path, &bytes).unwrap();
        bytes[header_len + RECORD_SIZE_BYTES] = 0xff;
        fs::write(&path, bytes).unwrap();

        let reader = VectorIndex::open_read_only(&path).unwrap();
        assert!(reader.is_vector_usable(0));
        assert!(matches!(
            reader.search_top_k_classified(&[1.0, 0.0], 1, None),
            Err(SearchError::IndexCorrupted { .. })
        ));

        let state = reader.zero_signal_state();
        assert_eq!((state.record_count, state.live_count), (1, 1));
        assert_eq!((state.wal_count, state.usable_vector_count), (0, 0));
        assert_eq!(
            state.state_reason(),
            Some(ZeroSignalReason::NoUsableVectors)
        );
    }

    #[test]
    fn zero_signal_census_uses_visible_wal_rows_after_reopen() {
        let path = temp_index_path("zero-signal-census-wal");
        let mut writer = VectorIndex::create(&path, "signal", 2).unwrap();
        writer.write_record("replaced", &[1.0, 0.0]).unwrap();
        writer.write_legacy_f16_zero_fixture("legacy-zero");
        writer.finish().unwrap();

        // A durable legacy replacement can arrive before the main-row
        // tombstone. Its older usable vector must no longer count.
        let entries = [
            ("replaced", vec![0.0, 0.0]),
            ("wal-healthy", vec![0.0, 1.0]),
        ]
        .map(|(doc_id, embedding)| wal::WalEntry {
            doc_id: doc_id.to_owned(),
            doc_id_hash: fnv1a_hash(doc_id.as_bytes()),
            embedding,
        });
        wal::append_wal_batch(
            &wal::wal_path_for(&path),
            &entries,
            2,
            Quantization::F16,
            next_generation(VectorIndex::peek_compaction_gen(&path).unwrap()),
            true,
        )
        .unwrap();

        let query = [0.0, 1.0];
        let mut index = VectorIndex::open(&path).unwrap();
        let state = index.zero_signal_state();
        assert_eq!(
            state,
            ZeroSignalState {
                record_count: 2,
                live_count: 3,
                tombstone_count: 0,
                wal_count: 2,
                usable_vector_count: 1,
            }
        );
        assert_eq!(state.state_reason(), None);
        assert!(!state.is_wal_only());
        let classified = index.search_top_k_classified(&query, 3, None).unwrap();
        assert_eq!(classified.hits.len(), 1);
        assert_eq!(classified.hits[0].doc_id, "wal-healthy");
        assert_eq!(classified.zero_signal, None);

        assert!(index.soft_delete("wal-healthy").unwrap());
        assert!(index.soft_delete("legacy-zero").unwrap());
        drop(index);
        let reopened = VectorIndex::open_read_only(&path).unwrap();
        let state = reopened.zero_signal_state();
        assert_eq!((state.live_count, state.usable_vector_count), (1, 0));
        assert_eq!(state.tombstone_count, 1);
        assert!(state.is_wal_only());
        assert_eq!(
            state.state_reason(),
            Some(ZeroSignalReason::NoUsableVectors)
        );
        let classified = reopened.search_top_k_classified(&query, 3, None).unwrap();
        assert!(classified.hits.is_empty());
        assert_eq!(classified.zero_signal, state.state_reason());
    }

    // ─── VectorIndex::open edge cases ───────────────────────────────────

    #[test]
    fn open_nonexistent_file_returns_index_not_found() {
        let path = temp_index_path("nonexistent-open");
        let result = VectorIndex::open(&path);
        assert!(result.is_err());
        assert!(matches!(
            result.unwrap_err(),
            SearchError::IndexNotFound { .. }
        ));
    }

    #[test]
    fn open_truncated_file_detected() {
        let path = temp_index_path("truncated-open");
        let mut writer = VectorIndex::create(&path, "test", 4).unwrap();
        writer.write_record("doc-0", &[1.0, 0.0, 0.0, 0.0]).unwrap();
        writer.finish().unwrap();

        let data = std::fs::read(&path).unwrap();
        std::fs::write(&path, &data[..data.len() - 4]).unwrap();

        let result = VectorIndex::open(&path);
        assert!(result.is_err());
        let err = format!("{}", result.unwrap_err());
        assert!(
            err.contains("truncated") || err.contains("too small") || err.contains("extends"),
            "expected truncation error, got: {err}"
        );
    }

    // ─── FSVI constants ─────────────────────────────────────────────────

    #[test]
    fn fsvi_magic_is_four_bytes() {
        assert_eq!(FSVI_MAGIC.len(), 4);
        assert_eq!(&FSVI_MAGIC, b"FSVI");
    }

    #[test]
    fn fsvi_version_is_one() {
        assert_eq!(FSVI_VERSION, 1);
    }

    #[test]
    fn record_size_is_sixteen() {
        assert_eq!(RECORD_SIZE_BYTES, 16);
    }

    // ─── vector_at_f16 on f16 index ─────────────────────────────────────

    fn assert_f16_destination_allocation_error(error: SearchError, dimension: usize) {
        assert!(matches!(
            error,
            SearchError::InvalidConfig {
                field,
                value,
                reason,
            } if field == "vectors.f16_destination"
                && value == dimension.to_string()
                && reason == "destination allocation failed"
        ));
    }

    #[test]
    fn f16_destination_reservation_rejects_maximum_shape_without_oom() {
        let mut destination = Vec::new();
        let error = reserve_f16_destination(&mut destination, usize::MAX)
            .expect_err("a maximum f16 vector shape must fail before allocation");

        assert_f16_destination_allocation_error(error, usize::MAX);
        assert!(
            destination.is_empty(),
            "a failed reservation must not append"
        );
    }

    #[test]
    fn vector_at_f16_roundtrip() {
        let path = temp_index_path("f16-at-roundtrip");
        let mut writer =
            VectorIndex::create_with_revision(&path, "test", "r1", 3, Quantization::F16).unwrap();
        writer.write_record("doc", &[0.5, -0.5, 1.0]).unwrap();
        writer.finish().unwrap();

        let index = VectorIndex::open(&path).unwrap();
        fail_next_f16_destination_reservation();
        let allocation_error = index
            .vector_at_f16(0)
            .expect_err("f16 decode allocation failure must be typed");
        assert_f16_destination_allocation_error(allocation_error, 3);
        assert!(
            !f16_destination_reservation_failure_is_pending(),
            "the f16 decode branch must consume the reservation failure"
        );
        let f16_vec = index.vector_at_f16(0).unwrap();
        assert_eq!(f16_vec.len(), 3);
        assert!((f16_vec[0].to_f32() - 0.5).abs() < 0.01);
        assert!((f16_vec[1].to_f32() - (-0.5)).abs() < 0.01);
        assert!((f16_vec[2].to_f32() - 1.0).abs() < 0.01);

        let mut direct = Vec::new();
        index.extend_vector_at_f16(0, &mut direct).unwrap();
        assert_eq!(direct, f16_vec);
    }

    // ─── vector_at_f16 on f32 index (converts) ─────────────────────────

    #[test]
    fn vector_at_f16_from_f32_index() {
        let path = temp_index_path("f16-from-f32");
        let mut writer =
            VectorIndex::create_with_revision(&path, "test", "r1", 3, Quantization::F32).unwrap();
        writer.write_record("doc", &[0.25, -0.75, 1.0]).unwrap();
        writer.finish().unwrap();

        let index = VectorIndex::open(&path).unwrap();
        fail_next_f16_destination_reservation();
        let allocation_error = index
            .vector_at_f16(0)
            .expect_err("f32 decode allocation failure must be typed");
        assert_f16_destination_allocation_error(allocation_error, 3);
        assert!(
            !f16_destination_reservation_failure_is_pending(),
            "the f32 decode branch must consume the reservation failure"
        );
        let f16_vec = index.vector_at_f16(0).unwrap();
        assert_eq!(f16_vec.len(), 3);
        assert!((f16_vec[0].to_f32() - 0.25).abs() < 0.01);

        let mut direct = Vec::new();
        index.extend_vector_at_f16(0, &mut direct).unwrap();
        assert_eq!(direct, f16_vec);
    }

    // ─── metadata accessor ──────────────────────────────────────────────

    #[test]
    fn metadata_accessor_returns_consistent_data() {
        let path = temp_index_path("metadata-accessor");
        let mut writer =
            VectorIndex::create_with_revision(&path, "emb-1", "rev-9", 16, Quantization::F32)
                .unwrap();
        writer.write_record("d", &[0.5; 16]).unwrap();
        writer.finish().unwrap();

        let index = VectorIndex::open(&path).unwrap();
        let meta = index.metadata();
        assert_eq!(meta.embedder_id, "emb-1");
        assert_eq!(meta.embedder_revision, "rev-9");
        assert_eq!(meta.dimension, 16);
        assert_eq!(meta.quantization, Quantization::F32);
        assert_eq!(meta.record_count, 1);
        assert_eq!(meta.vectors_offset % 64, 0);
    }

    #[test]
    fn publication_metadata_checks_legacy_layout_and_writer_lock_without_replaying_wal() {
        let path = temp_index_path("legacy-publication-metadata");
        let mut writer = VectorIndex::create(&path, "published", 2).unwrap();
        writer.write_record("doc", &[1.0, 0.0]).unwrap();
        writer.finish().unwrap();
        let writer = VectorIndex::open_writer(&path).unwrap();
        assert!(matches!(
            VectorIndex::read_legacy_publication_metadata(&path),
            Err(SearchError::InvalidConfig { field, .. }) if field == "fsvi.map_lock"
        ));
        let expected = writer.metadata().clone();
        drop(writer);

        let wal_path = wal::wal_path_for(&path);
        let bad_wal = [0; 64];
        fs::write(&wal_path, bad_wal).unwrap();
        assert!(matches!(
            VectorIndex::open_read_only(&path),
            Err(SearchError::IndexCorrupted { .. })
        ));
        assert_eq!(
            VectorIndex::read_legacy_publication_metadata(&path).unwrap(),
            expected
        );
        assert_eq!(fs::read(&wal_path).unwrap(), bad_wal);

        let bytes = fs::read(&path).unwrap();
        fs::write(&path, &bytes[..bytes.len() - 1]).unwrap();
        assert!(matches!(
            VectorIndex::read_legacy_publication_metadata(&path),
            Err(SearchError::IndexCorrupted { .. })
        ));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn fsvi_main_descriptors_are_nonblocking_before_validation() {
        use rustix::fs::{OFlags, fcntl_getfl};

        let main = tempfile::NamedTempFile::new().unwrap();
        for file in [
            open_fsvi_main_file(main.path(), false).unwrap(),
            open_fsvi_main_file(main.path(), true).unwrap(),
            open_readonly_noatime_nofollow(main.path()).unwrap(),
        ] {
            assert!(fcntl_getfl(&file).unwrap().contains(OFlags::NONBLOCK));
        }
    }

    #[cfg(unix)]
    #[test]
    fn fsvi_main_file_probes_accept_regular_symlinks_and_refuse_special_files() {
        let dir = tempfile::tempdir().unwrap();
        let main = dir.path().join("main.fsvi");
        let link = dir.path().join("linked.fsvi");
        VectorIndex::create(&main, "published", 2)
            .unwrap()
            .finish()
            .unwrap();
        std::os::unix::fs::symlink(&main, &link).unwrap();
        let meta = VectorIndex::read_legacy_publication_metadata(&link).unwrap();
        assert_eq!(meta.embedder_id, "published");
        assert_eq!(
            VectorIndex::open_read_only(&link).unwrap().metadata(),
            &meta
        );

        let special = Path::new("/dev/null");
        for error in [
            VectorIndex::read_legacy_publication_metadata(special).unwrap_err(),
            VectorIndex::inspect(special).unwrap_err(),
            VectorIndex::open_read_only(special).unwrap_err(),
            VectorIndex::peek_publication_nonce(special).unwrap_err(),
        ] {
            assert!(
                matches!(error, SearchError::Io(ref source)
                if source.kind() == std::io::ErrorKind::InvalidInput),
                "{error}"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn timestamp_update_follows_the_mapped_file_after_a_rename() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("index.fsvi");
        let moved = directory.path().join("previous.fsvi");
        VectorIndex::create(&path, "test", 2)
            .unwrap()
            .finish()
            .unwrap();
        let index = VectorIndex::open_writer(&path).unwrap();
        fs::rename(&path, &moved).unwrap();
        let replacement = File::create_new(&path).unwrap();
        let old_time = SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(86_400);
        replacement.set_modified(old_time).unwrap();
        File::open(&moved).unwrap().set_modified(old_time).unwrap();

        index.touch_main_file().unwrap();
        assert!(fs::metadata(&moved).unwrap().modified().unwrap() > old_time);
        assert_eq!(
            replacement.metadata().unwrap().modified().unwrap(),
            old_time
        );
    }

    // ─── is_deleted accessor ────────────────────────────────────────────

    #[test]
    fn is_deleted_false_for_live_record() {
        let path = temp_index_path("is-deleted-live");
        let mut writer = VectorIndex::create(&path, "test", 4).unwrap();
        writer.write_record("doc", &[1.0, 0.0, 0.0, 0.0]).unwrap();
        writer.finish().unwrap();

        let index = VectorIndex::open(&path).unwrap();
        assert!(!index.is_deleted(0));
    }

    // ─── tombstone_ratio empty index ────────────────────────────────────

    #[test]
    fn tombstone_ratio_empty_index_is_zero() {
        let path = temp_index_path("tomb-ratio-empty");
        let writer = VectorIndex::create(&path, "test", 4).unwrap();
        writer.finish().unwrap();

        let index = VectorIndex::open(&path).unwrap();
        assert!(index.tombstone_ratio().abs() < f64::EPSILON);
        assert!(!index.needs_vacuum());
    }

    // ─── WalConfig default ──────────────────────────────────────────────

    #[test]
    fn wal_config_default_values() {
        let cfg = WalConfig::default();
        assert!(cfg.compaction_threshold > 0);
        assert!(cfg.compaction_ratio > 0.0);
    }

    // ─── F32 roundtrip with explicit revision ───────────────────────────

    #[test]
    fn f32_roundtrip_with_revision() {
        let path = temp_index_path("f32-rev-roundtrip");
        let original = vec![std::f32::consts::PI, std::f32::consts::E, 0.0, -1.0];
        let mut writer =
            VectorIndex::create_with_revision(&path, "f32-emb", "rev-42", 4, Quantization::F32)
                .unwrap();
        writer.write_record("doc", &original).unwrap();
        writer.finish().unwrap();

        let index = VectorIndex::open(&path).unwrap();
        let recovered = index.vector_at_f32(0).unwrap();
        assert_eq!(recovered, original, "f32 must roundtrip exactly");
        assert_eq!(index.embedder_revision(), "rev-42");
    }

    // ─── Header CRC corruption by flipping data byte ────────────────────

    #[test]
    fn header_crc_detects_embedder_id_corruption() {
        let path = temp_index_path("crc-embedder-corrupt");
        let mut writer = VectorIndex::create(&path, "test-embedder-long", 4).unwrap();
        writer.write_record("doc", &[1.0, 0.0, 0.0, 0.0]).unwrap();
        writer.finish().unwrap();

        let mut data = std::fs::read(&path).unwrap();
        // Flip a byte in the embedder_id region (after magic+version+id_len = 8 bytes)
        data[10] ^= 0xFF;
        std::fs::write(&path, &data).unwrap();

        let result = VectorIndex::open(&path);
        assert!(result.is_err());
        let err = format!("{}", result.unwrap_err());
        assert!(
            err.contains("CRC") || err.contains("crc"),
            "expected CRC error, got: {err}"
        );
    }

    // ─── bd-1fh4 tests begin ──────────────────────────────────────────

    #[test]
    fn vacuum_stats_debug_clone_partial_eq() {
        let stats = VacuumStats {
            records_before: 10,
            records_after: 8,
            tombstones_removed: 2,
            bytes_reclaimed: 1024,
            duration: Duration::from_millis(5),
        };
        let debug = format!("{stats:?}");
        assert!(debug.contains("VacuumStats"));
        assert!(debug.contains("records_before: 10"));

        let cloned = stats.clone();
        assert_eq!(stats, cloned);
    }

    #[test]
    fn quantization_debug_clone_copy_eq() {
        let f16 = Quantization::F16;
        let f32q = Quantization::F32;

        let debug_f16 = format!("{f16:?}");
        assert!(debug_f16.contains("F16"));
        let debug_f32 = format!("{f32q:?}");
        assert!(debug_f32.contains("F32"));

        let f16_copy = f16;
        assert_eq!(f16, f16_copy);
        let f32_copy = f32q;
        assert_eq!(f32q, f32_copy);
        assert_ne!(f16, f32q);
    }

    #[test]
    fn vector_index_debug_includes_path() {
        let path = temp_index_path("debug-fmt");
        let writer = VectorIndex::create(&path, "test", 4).unwrap();
        writer.finish().unwrap();

        let index = VectorIndex::open(&path).unwrap();
        let debug = format!("{index:?}");
        assert!(debug.contains("VectorIndex"));
    }

    #[test]
    fn set_wal_config_overrides_defaults() {
        let path = temp_index_path("wal-cfg-override");
        let dim = 4;
        let mut writer = VectorIndex::create(&path, "test", dim).unwrap();
        for i in 0..100 {
            writer
                .write_record(&format!("d{i}"), &sample_vector(0.1, dim))
                .unwrap();
        }
        writer.finish().unwrap();

        let mut index = VectorIndex::open(&path).unwrap();
        // With 100 main records and default config, 1 WAL entry should not trigger.
        index.append("wal-1", &sample_vector(0.5, dim)).unwrap();
        assert!(!index.needs_compaction());

        // Set a low threshold to trigger compaction.
        index.set_wal_config(WalConfig {
            compaction_threshold: 1,
            compaction_ratio: 0.001,
            fsync_on_write: false,
        });
        assert!(index.needs_compaction());
    }

    #[test]
    fn find_index_by_doc_hash_empty_index_none() {
        let path = temp_index_path("hash-empty");
        let writer = VectorIndex::create(&path, "test", 4).unwrap();
        writer.finish().unwrap();

        let index = VectorIndex::open(&path).unwrap();
        assert!(index.find_index_by_doc_hash(0xDEAD_BEEF).is_none());
        assert!(index.find_index_by_doc_hash(0).is_none());
    }

    #[test]
    fn get_embeddings_mixed_hit_miss() {
        let path = temp_index_path("emb-mixed");
        let mut writer =
            VectorIndex::create_with_revision(&path, "test", "r1", 3, Quantization::F16).unwrap();
        writer.write_record("alpha", &[1.0, 0.0, 0.0]).unwrap();
        writer.write_record("beta", &[0.0, 1.0, 0.0]).unwrap();
        writer.finish().unwrap();

        let index = VectorIndex::open(&path).unwrap();
        let alpha_hash = fnv1a_hash(b"alpha");
        let beta_hash = fnv1a_hash(b"beta");
        let missing_hash = fnv1a_hash(b"gamma");

        let results = index.get_embeddings(&[alpha_hash, missing_hash, beta_hash]);
        assert_eq!(results.len(), 3);
        assert!(results[0].is_some(), "alpha should be found");
        assert!(results[1].is_none(), "gamma should be missing");
        assert!(results[2].is_some(), "beta should be found");
    }

    #[test]
    fn append_batch_empty_is_noop() {
        let path = temp_index_path("append-empty-batch");
        let writer = VectorIndex::create(&path, "test", 4).unwrap();
        writer.finish().unwrap();

        let mut index = VectorIndex::open(&path).unwrap();
        index.append_batch(&[]).unwrap();
        assert_eq!(index.wal_record_count(), 0);
    }

    #[test]
    fn append_nan_embedding_rejected() {
        let path = temp_index_path("append-nan");
        let writer = VectorIndex::create(&path, "test", 4).unwrap();
        writer.finish().unwrap();

        let mut index = VectorIndex::open(&path).unwrap();
        let result = index.append("doc", &[1.0, f32::NAN, 0.0, 0.0]);
        assert!(result.is_err());
        let err = format!("{}", result.unwrap_err());
        assert!(err.contains("finite"), "expected finite error, got: {err}");
    }

    #[test]
    fn append_inf_embedding_rejected() {
        let path = temp_index_path("append-inf");
        let writer = VectorIndex::create(&path, "test", 4).unwrap();
        writer.finish().unwrap();

        let mut index = VectorIndex::open(&path).unwrap();
        let result = index.append("doc", &[1.0, 0.0, f32::INFINITY, 0.0]);
        assert!(result.is_err());
        let err = format!("{}", result.unwrap_err());
        assert!(err.contains("finite"), "expected finite error, got: {err}");
    }

    #[test]
    fn soft_delete_already_deleted_returns_false() {
        let path = temp_index_path("double-delete");
        let mut writer = VectorIndex::create(&path, "test", 4).unwrap();
        writer.write_record("doc", &[1.0, 0.0, 0.0, 0.0]).unwrap();
        writer.finish().unwrap();

        let mut index = VectorIndex::open(&path).unwrap();
        assert!(index.soft_delete("doc").unwrap(), "first delete");
        assert!(!index.soft_delete("doc").unwrap(), "second delete");
        assert!(!index.soft_delete("doc").unwrap(), "third delete");
    }

    #[test]
    fn published_mapping_refuses_mutation_without_the_writer_lock() {
        let path = temp_index_path("reader-refuses-published-mutation");
        let mut writer = VectorIndex::create(&path, "test", 4).expect("create fixture");
        writer
            .write_record("doc", &[1.0, 0.0, 0.0, 0.0])
            .expect("write fixture row");
        writer.finish().expect("publish fixture");

        let mut reader = VectorIndex::open_read_only(&path).expect("shared reader opens");
        let error = reader
            .soft_delete("doc")
            .expect_err("shared mapping must never mutate a published FSVI");
        assert!(matches!(
            error,
            SearchError::InvalidConfig { field, value, .. }
                if field == "fsvi.writer_lock" && value == "soft_delete_batch"
        ));
        assert!(
            !reader.is_deleted(0),
            "the rejected mutation must leave the reader's mapped bytes unchanged"
        );

        let contended = VectorIndex::open_writer(&path)
            .expect_err("a live shared mapping must prevent a writable map");
        assert!(matches!(
            contended,
            SearchError::InvalidConfig { field, .. } if field == "fsvi.map_lock"
        ));

        drop(reader);
        let mut locked_writer =
            VectorIndex::open(&path).expect("writer opens after shared reader drops");
        assert!(
            locked_writer
                .soft_delete("doc")
                .expect("writer lock permits mutation"),
            "exclusive writer mutates only after acquiring the artifact lock"
        );
    }

    #[test]
    fn try_open_writer_defers_only_actual_lock_contention() {
        let path = temp_index_path("nonblocking-writer-contention");
        let mut writer = VectorIndex::create(&path, "test", 4).unwrap();
        writer.write_record("kept", &[1.0, 0.0, 0.0, 0.0]).unwrap();
        writer.finish().unwrap();

        let reader = VectorIndex::open_read_only(&path).unwrap();
        assert!(VectorIndex::try_open_writer(&path).unwrap().is_none());
        assert!(reader.live_doc_ids().unwrap().contains("kept"));
        drop(reader);
        let writer = VectorIndex::try_open_writer(&path).unwrap().unwrap();
        assert!(VectorIndex::try_open_writer(&path).unwrap().is_none());
        drop(writer);
        assert!(VectorIndex::try_open_writer(&path).unwrap().is_some());

        let absent = path.with_extension("absent");
        assert!(matches!(
            VectorIndex::try_open_writer(&absent),
            Err(SearchError::IndexNotFound { .. })
        ));
        let corrupt = path.with_extension("corrupt");
        std::fs::write(&corrupt, [0; 128]).unwrap();
        assert!(matches!(
            VectorIndex::try_open_writer(&corrupt),
            Err(SearchError::IndexCorrupted { .. })
        ));
        let denied = FsviOpenError::map_lock(
            &path,
            "exclusive writer",
            &std::fs::TryLockError::Error(std::io::Error::from(
                std::io::ErrorKind::PermissionDenied,
            )),
        );
        assert!(!denied.lock_contended);
        assert!(
            matches!(denied.error, SearchError::InvalidConfig { field, .. } if field == "fsvi.map_lock")
        );
    }

    /// Real duplicated descriptors exercise open-description lock lifetime;
    /// this does not claim to execute fork or use a mapping in a child.
    #[cfg(any(target_os = "linux", target_os = "android"))]
    #[test]
    fn map_lock_shared_release_with_duplicate_still_excludes_a_live_reader() {
        let path = temp_index_path("map-lock-shared-retained-duplicate");
        let mut writer = VectorIndex::create(&path, "test", 4).unwrap();
        writer.write_record("kept", &[1.0, 0.0, 0.0, 0.0]).unwrap();
        writer.finish().unwrap();

        let first = VectorIndex::open_read_only(&path).unwrap();
        let second = VectorIndex::open_read_only(&path).unwrap();
        let retained = match first.map_lock.as_ref().unwrap() {
            FsviMapLock::Shared { file, .. } => file.try_clone().unwrap(),
            FsviMapLock::Exclusive { .. } => panic!("reader acquired a writer lock"),
        };
        let refused = VectorIndex::open_writer(&path).unwrap_err();
        assert!(matches!(
            refused,
            SearchError::InvalidConfig { field, .. } if field == "fsvi.map_lock"
        ));
        drop(first);
        let refused = VectorIndex::open_writer(&path).unwrap_err();
        assert!(matches!(
            refused,
            SearchError::InvalidConfig { field, .. } if field == "fsvi.map_lock"
        ));
        let hits = second
            .search_top_k(&[1.0, 0.0, 0.0, 0.0], 10, None)
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].doc_id, "kept");

        drop(second);
        let mut writer = VectorIndex::open_writer(&path)
            .expect("last real reader releases despite the first reader's retained descriptor");
        assert!(retained.metadata().unwrap().len() > 0);
        writer.append("added", &[0.0, 1.0, 0.0, 0.0]).unwrap();
        drop(writer);
        let reader = VectorIndex::open_read_only(&path).unwrap();
        let mut ids = reader
            .search_top_k(&[1.0, 1.0, 0.0, 0.0], 10, None)
            .unwrap()
            .into_iter()
            .map(|hit| hit.doc_id)
            .collect::<Vec<_>>();
        ids.sort();
        assert_eq!(ids, vec!["added", "kept"]);
        assert!(retained.metadata().unwrap().len() > 0);
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    #[test]
    fn map_lock_writer_release_with_duplicate_preserves_tombstone_and_wal() {
        let path = temp_index_path("map-lock-writer-retained-duplicate");
        let mut writer = VectorIndex::create(&path, "test", 4).unwrap();
        writer
            .write_record("deleted", &[1.0, 0.0, 0.0, 0.0])
            .unwrap();
        writer.write_record("kept", &[0.0, 1.0, 0.0, 0.0]).unwrap();
        writer.finish().unwrap();

        let mut writer = VectorIndex::open_writer(&path).unwrap();
        let retained = match writer.map_lock.as_ref().unwrap() {
            FsviMapLock::Exclusive { file, .. } => file.try_clone().unwrap(),
            FsviMapLock::Shared { .. } => panic!("writer acquired a reader lock"),
        };
        let refused = VectorIndex::open_read_only(&path).unwrap_err();
        assert!(matches!(
            refused,
            SearchError::InvalidConfig { field, .. } if field == "fsvi.map_lock"
        ));
        let refused = VectorIndex::open_writer(&path).unwrap_err();
        assert!(matches!(
            refused,
            SearchError::InvalidConfig { field, .. } if field == "fsvi.map_lock"
        ));
        writer.append("added", &[0.0, 0.0, 1.0, 0.0]).unwrap();
        assert!(writer.soft_delete("deleted").unwrap());
        drop(writer);

        let reader = VectorIndex::open_read_only(&path)
            .expect("completed writer releases while its descriptor duplicate remains open");
        assert_eq!(reader.tombstone_count(), 1);
        assert_eq!(reader.wal_record_count(), 1);
        let mut ids = reader
            .search_top_k(&[1.0, 1.0, 1.0, 0.0], 10, None)
            .unwrap()
            .into_iter()
            .map(|hit| hit.doc_id)
            .collect::<Vec<_>>();
        ids.sort();
        assert_eq!(ids, vec!["added", "kept"]);
        assert_eq!(
            retained.metadata().unwrap().len(),
            fs::metadata(&path).unwrap().len()
        );
    }

    /// Simulate the noncreator PID branch with a genuine retained descriptor.
    /// The creator's live lock must survive either inherited guard variant.
    #[cfg(any(target_os = "linux", target_os = "android"))]
    #[test]
    fn map_lock_noncreator_drop_never_unlocks_the_creators_description() {
        for exclusive in [false, true] {
            let path = temp_index_path(if exclusive {
                "map-lock-noncreator-writer"
            } else {
                "map-lock-noncreator-reader"
            });
            let mut writer = VectorIndex::create(&path, "test", 4).unwrap();
            writer.write_record("kept", &[1.0, 0.0, 0.0, 0.0]).unwrap();
            writer.finish().unwrap();
            let mut child_copy = VectorIndex::open_with_lock(&path, exclusive).unwrap();
            let (file, creator_pid) = match child_copy.map_lock.as_mut().unwrap() {
                FsviMapLock::Shared {
                    file, creator_pid, ..
                }
                | FsviMapLock::Exclusive {
                    file, creator_pid, ..
                } => (file, creator_pid),
            };
            let creator = file.try_clone().unwrap();
            *creator_pid = std::process::id().wrapping_add(1);
            drop(child_copy);

            let refused = VectorIndex::open_writer(&path).unwrap_err();
            assert!(matches!(
                refused,
                SearchError::InvalidConfig { field, .. } if field == "fsvi.map_lock"
            ));
            if exclusive {
                let refused = VectorIndex::open_read_only(&path).unwrap_err();
                assert!(matches!(
                    refused,
                    SearchError::InvalidConfig { field, .. } if field == "fsvi.map_lock"
                ));
            }
            creator
                .unlock()
                .expect("only creator releases its retained lock");
            let writer = VectorIndex::open_writer(&path).unwrap();
            let hits = writer
                .search_top_k(&[1.0, 0.0, 0.0, 0.0], 10, None)
                .unwrap();
            assert_eq!(hits.len(), 1);
            assert_eq!(hits[0].doc_id, "kept");
        }
    }

    std::thread_local! {
        static PROBE_REWRITE_PUBLICATION: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    const REWRITE_PROBE_PATH: &str = "FRANKENSEARCH_TEST_REWRITE_PUBLISHED_PATH";
    const REWRITE_PROBE_RECEIPT: &str = "both published-map opens contended";

    pub(super) fn probe_rewrite_publication(path: &Path) {
        if PROBE_REWRITE_PUBLICATION.with(|armed| armed.replace(false)) {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "tests::map_lock_rewrite_refuses_both_new_and_delayed_predecessor_handles",
                    "--nocapture",
                ])
                .env(REWRITE_PROBE_PATH, path)
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "contender failed: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            assert!(String::from_utf8_lossy(&output.stdout).contains(REWRITE_PROBE_RECEIPT));
        }
    }

    fn rewrite_fixture(path: &Path) -> VectorIndex {
        let mut builder = VectorIndex::create(path, "test", 2).unwrap();
        builder.write_record("deleted", &[1.0, 0.0]).unwrap();
        builder.write_record("live", &[0.0, 1.0]).unwrap();
        builder.finish().unwrap();
        let mut owner = VectorIndex::open_writer(path).unwrap();
        owner.soft_delete("deleted").unwrap();
        owner.append("pending", &[1.0, 0.0]).unwrap();
        owner
    }

    #[test]
    fn map_lock_rewrite_refuses_both_new_and_delayed_predecessor_handles() {
        if let Some(path) = std::env::var_os(REWRITE_PROBE_PATH) {
            let path = Path::new(&path);
            assert!(VectorIndex::try_open_writer(path).unwrap().is_none());
            assert!(matches!(
                VectorIndex::open_read_only(path),
                Err(SearchError::InvalidConfig { field, .. }) if field == "fsvi.map_lock"
            ));
            println!("{REWRITE_PROBE_RECEIPT}");
            return;
        }
        for compact in [false, true] {
            let path = temp_index_path("rewrite-publication-contenders");
            let mut owner = rewrite_fixture(&path);
            // These opens have resolved the old inode but have not locked
            // it. Resume the contenders after the old owner releases it.
            let old_reader = open_fsvi_main_file(&path, false).unwrap();
            let old_writer = open_fsvi_main_file(&path, true).unwrap();
            PROBE_REWRITE_PUBLICATION.with(|armed| armed.set(true));
            if compact {
                owner.compact().unwrap();
            } else {
                owner.vacuum().unwrap();
            }
            assert!(!PROBE_REWRITE_PUBLICATION.with(std::cell::Cell::get));
            for (delayed, writable) in [(old_reader, false), (old_writer, true)] {
                let error = VectorIndex::lock_current_file(&path, delayed, writable).unwrap_err();
                assert!(!error.lock_contended);
                assert!(matches!(
                    error.error, SearchError::InvalidConfig { field, .. } if field == "fsvi.map_identity"
                ));
            }
            assert_eq!(owner.wal_record_count(), usize::from(!compact));
            owner.append("next", &[-1.0, 0.0]).unwrap();
            drop(owner);
            let reader = VectorIndex::open_read_only(&path).unwrap();
            assert_eq!(
                reader.live_doc_ids().unwrap(),
                ["live", "pending", "next"].map(str::to_owned).into_iter().collect()
            );
        }
    }

    #[test]
    fn committed_compaction_fences_writes_if_the_absorbed_wal_cannot_be_unlinked() {
        let path = temp_index_path("rewrite-wal-unlink-failure");
        let mut owner = rewrite_fixture(&path);
        let expected = owner.live_doc_ids().unwrap();
        let wal_path = wal::wal_path_for(&path);
        let saved = wal_path.with_extension("saved");
        fs::rename(&wal_path, &saved).unwrap();
        fs::create_dir(&wal_path).unwrap();
        owner.compact().unwrap();
        assert_eq!(owner.live_doc_ids().unwrap(), expected);
        assert!(matches!(
            owner.append("late", &[1.0, 0.0]),
            Err(SearchError::InvalidConfig { field, .. }) if field == "fsvi.rewrite_recovery"
        ));
        drop(owner);
        fs::rename(&wal_path, wal_path.with_extension("obstacle")).unwrap();
        fs::rename(saved, &wal_path).unwrap();
        let mut recovered = VectorIndex::open_writer(&path).unwrap();
        assert!(!wal_path.exists());
        assert_eq!(recovered.live_doc_ids().unwrap(), expected);
        recovered.append("late", &[1.0, 0.0]).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn rewrite_sync_failure_retains_new_locked_image_and_recovery_wal() {
        for compact in [false, true] {
            let path = temp_index_path("rewrite-durability-failure");
            let mut owner = rewrite_fixture(&path);
            let expected = owner.live_doc_ids().unwrap();
            let wal_path = wal::wal_path_for(&path);
            let old_wal = fs::read(&wal_path).unwrap();
            let fault = wal::fail_append_at(wal::WalAppendIoStage::ReplacementSync, None);
            if compact {
                assert!(owner.compact().is_err());
            } else {
                assert!(owner.vacuum().is_err());
            }
            drop(fault);
            assert_eq!(owner.tombstone_count(), 0);
            assert_eq!(owner.wal_record_count(), usize::from(!compact));
            assert_eq!(owner.live_doc_ids().unwrap(), expected);
            assert_eq!(fs::read(&wal_path).unwrap(), old_wal);
            assert!(VectorIndex::try_open_writer(&path).unwrap().is_none());
            assert!(matches!(
                owner.append("late", &[1.0, 0.0]),
                Err(SearchError::InvalidConfig { field, .. }) if field == "fsvi.rewrite_recovery"
            ));
            drop(owner);
            let mut recovered = VectorIndex::open_writer(&path).unwrap();
            assert_eq!(recovered.live_doc_ids().unwrap(), expected);
            assert_eq!(wal_path.exists(), !compact);
            recovered.append("late", &[1.0, 0.0]).unwrap();
        }
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    #[test]
    fn map_lock_rewrite_keeps_the_published_inode_exclusive_until_owner_drop() {
        use std::os::unix::fs::MetadataExt as _;

        for compact in [false, true] {
            let path = temp_index_path(if compact {
                "map-lock-reload-compaction"
            } else {
                "map-lock-reload-vacuum"
            });
            let mut writer = VectorIndex::create(&path, "test", 4).unwrap();
            writer
                .write_record("deleted", &[1.0, 0.0, 0.0, 0.0])
                .unwrap();
            writer.write_record("kept", &[0.0, 1.0, 0.0, 0.0]).unwrap();
            writer.finish().unwrap();
            let mut writer = VectorIndex::open_writer(&path).unwrap();
            let old_inode = match writer.map_lock.as_ref().unwrap() {
                FsviMapLock::Exclusive { file, .. } => file.try_clone().unwrap(),
                FsviMapLock::Shared { .. } => panic!("writer acquired a reader lock"),
            };
            writer.append("added", &[0.0, 0.0, 1.0, 0.0]).unwrap();
            assert!(writer.soft_delete("deleted").unwrap());
            if compact {
                writer.compact().unwrap();
                assert_eq!(writer.record_count(), 2);
                assert_eq!(writer.wal_record_count(), 0);
            } else {
                writer.vacuum().unwrap();
                assert_eq!(writer.record_count(), 1);
                assert_eq!(writer.wal_record_count(), 1);
            }
            assert_eq!(writer.tombstone_count(), 0);
            let new_inode = match writer.map_lock.as_ref().unwrap() {
                FsviMapLock::Exclusive { file, .. } => file.try_clone().unwrap(),
                FsviMapLock::Shared { .. } => panic!("reload lost its writer lock"),
            };
            let old_metadata = old_inode.metadata().unwrap();
            let new_metadata = new_inode.metadata().unwrap();
            let published_metadata = fs::metadata(&path).unwrap();
            assert_ne!(
                (old_metadata.dev(), old_metadata.ino()),
                (new_metadata.dev(), new_metadata.ino()),
                "rewrite must replace the old inode"
            );
            assert_eq!(
                (new_metadata.dev(), new_metadata.ino()),
                (published_metadata.dev(), published_metadata.ino()),
                "the retained lock must belong to the mapped published inode"
            );
            let refused = VectorIndex::open_read_only(&path).unwrap_err();
            assert!(matches!(
                refused,
                SearchError::InvalidConfig { field, .. } if field == "fsvi.map_lock"
            ));
            let refused = VectorIndex::open_writer(&path).unwrap_err();
            assert!(matches!(
                refused,
                SearchError::InvalidConfig { field, .. } if field == "fsvi.map_lock"
            ));

            drop(writer);
            let reader = VectorIndex::open_read_only(&path)
                .expect("reloaded owner releases despite retained old and new descriptors");
            let mut ids = reader
                .search_top_k(&[1.0, 1.0, 1.0, 0.0], 10, None)
                .unwrap()
                .into_iter()
                .map(|hit| hit.doc_id)
                .collect::<Vec<_>>();
            ids.sort();
            assert_eq!(ids, vec!["added", "kept"]);
            assert!(old_inode.metadata().unwrap().len() > 0);
            assert!(new_inode.metadata().unwrap().len() > 0);
        }
    }

    #[test]
    fn compact_preserves_wal_config() {
        let path = temp_index_path("compact-cfg");
        let dim = 4;
        let mut writer = VectorIndex::create(&path, "test", dim).unwrap();
        for i in 0..20 {
            writer
                .write_record(&format!("d{i}"), &sample_vector(0.1, dim))
                .unwrap();
        }
        writer.finish().unwrap();

        let mut index = VectorIndex::open(&path).unwrap();
        let custom = WalConfig {
            compaction_threshold: 99,
            compaction_ratio: 0.90,
            fsync_on_write: false,
        };
        index.set_wal_config(custom);
        index.append("wal-1", &sample_vector(0.5, dim)).unwrap();
        index.compact().unwrap();

        // After compaction, the custom config should be preserved.
        assert_eq!(index.wal_record_count(), 0);
        // Verify config persists: threshold=99 and ratio=0.90,
        // with 21 main records, 1 WAL entry → ratio ~0.048 < 0.90.
        index.append("wal-2", &sample_vector(0.3, dim)).unwrap();
        assert!(!index.needs_compaction());
    }

    #[test]
    fn soft_delete_wal_restores_state_on_rewrite_failure() {
        let path = temp_index_path("wal-delete-restore");
        let dim = 4;

        let mut writer = VectorIndex::create(&path, "test", dim).unwrap();
        writer
            .write_record("main-0", &sample_vector(1.0, dim))
            .unwrap();
        writer.finish().unwrap();

        let mut index = VectorIndex::open(&path).unwrap();
        index.append("wal-a", &[0.0, 1.0, 0.0, 0.0]).unwrap();
        index.append("wal-b", &[0.0, 0.0, 1.0, 0.0]).unwrap();
        assert_eq!(index.wal_record_count(), 2);

        // Make the WAL parent directory read-only to force a rewrite failure.
        let wal_file = wal::wal_path_for(&path);
        let wal_dir = wal_file.parent().unwrap();
        let original_perms = fs::metadata(wal_dir).unwrap().permissions();
        let mut readonly = original_perms.clone();
        readonly.set_readonly(true);
        if fs::set_permissions(wal_dir, readonly).is_err() {
            // Sandboxed environments may not allow permission changes; skip.
            return;
        }

        let result = index.soft_delete("wal-a");

        // Restore directory permissions before any assertions so cleanup works.
        fs::set_permissions(wal_dir, original_perms).unwrap();

        // Precondition check: a read-only directory only blocks writes for an
        // unprivileged process. On root / `CAP_DAC_OVERRIDE` environments (some CI
        // and rch remote workers run as root), the rewrite is NOT blocked and
        // `soft_delete` succeeds — the forced-failure scenario this test exercises
        // cannot occur there. Skip gracefully instead of asserting a failure that
        // is physically impossible on that worker (the source of intermittent,
        // worker-dependent flakiness in this test).
        if result.is_ok() {
            return;
        }

        // The delete should have failed.
        assert!(result.is_err(), "expected error from read-only directory");

        // In-memory WAL entries must be fully restored.
        assert_eq!(
            index.wal_record_count(),
            2,
            "WAL entries should be restored after rewrite failure"
        );

        // Both entries should still be searchable.
        let hits = index.search_top_k(&[0.0, 1.0, 0.0, 0.0], 10, None).unwrap();
        assert!(hits.iter().any(|h| h.doc_id == "wal-a"));
        assert!(hits.iter().any(|h| h.doc_id == "wal-b"));
    }

    // ─── Regression: Duplicate entries on compaction crash ──────────────

    #[test]
    fn repro_duplicate_entries_on_compaction_crash() {
        let path = temp_index_path("compaction-crash");
        let dim = 4;

        // 1. Create initial index with 1 document
        let mut writer =
            VectorIndex::create_with_revision(&path, "test", "v1", dim, Quantization::F16).unwrap();
        writer.write_record("doc-A", &[1.0, 0.0, 0.0, 0.0]).unwrap();
        writer.finish().unwrap();

        let mut index = VectorIndex::open(&path).unwrap();

        // 2. Append a document to WAL
        index.append("doc-B", &[0.0, 1.0, 0.0, 0.0]).unwrap();

        // Check state before "compaction"
        let hits = index.search_top_k(&[1.0, 1.0, 0.0, 0.0], 10, None).unwrap();
        assert_eq!(hits.len(), 2);

        // 3. Simulate compaction crash:
        // We want to create a state where "doc-B" is in Main Index AND in WAL.
        // We can do this by running `compact` but preventing the WAL deletion.
        // Since we can't easily interrupt `compact`, we'll simulate the filesystem state.

        // Close index to flush everything
        drop(index);

        // Manually create the "post-compaction" main index that includes both
        // A and B. It is built at a side path and renamed over `path` exactly
        // the way compact() publishes — writer::finish() itself now refuses to
        // publish beside a live WAL sidecar (the bd-cnby1 guard), so the
        // crash state must be constructed at the filesystem level, which is
        // also where the real crash window lives (between compact()'s rename
        // and its WAL removal).
        let staged_path = path.with_extension("compacted");
        let mut compact_writer =
            VectorIndex::create_with_revision(&staged_path, "test", "v1", dim, Quantization::F16)
                .unwrap()
                .with_generation(2); // Simulate correct compaction increment
        compact_writer
            .write_record("doc-A", &[1.0, 0.0, 0.0, 0.0])
            .unwrap();
        compact_writer
            .write_record("doc-B", &[0.0, 1.0, 0.0, 0.0])
            .unwrap();
        compact_writer.finish().unwrap();
        fs::rename(&staged_path, &path).unwrap(); // Publish over `path`; the old WAL survives untouched.

        // Restore the WAL file (because `finish` doesn't touch it, but we need to ensure it exists and has doc-B)
        // Actually, `finish` overwrites `path`. The WAL file is at `path.wal`.
        // We didn't delete `path.wal`. So `path.wal` still contains "doc-B".

        // 4. Re-open index. It should load Main (A, B) and WAL (B).
        let index_reopened = VectorIndex::open(&path).unwrap();

        // 5. Search. If bug exists, we'll see "doc-B" twice.
        let hits = index_reopened
            .search_top_k(&[1.0, 1.0, 0.0, 0.0], 10, None)
            .unwrap();

        // Debug output
        for hit in &hits {
            println!("Hit: {} score={}", hit.doc_id, hit.score);
        }

        // Assert failure
        let hit_count = hits.len();
        assert_eq!(
            hit_count, 2,
            "Should have exactly 2 hits (A and B), found {hit_count}"
        );
        let b_count = hits.iter().filter(|h| h.doc_id == "doc-B").count();
        assert_eq!(b_count, 1, "Should have exactly 1 'doc-B', found {b_count}");
    }

    // ─── bd-1fh4 tests end ────────────────────────────────────────────
}
