//! Write-ahead log for incremental FSVI index updates.
//!
//! New vectors are appended to a `.fsvi.wal` sidecar file in batches.
//! Each batch is CRC32-protected so partial writes from crashes are
//! detected and discarded on reload.
//!
//! # File Layout
//!
//! ```text
//! ┌─────────────────────────────────────┐
//! │ WAL Header (20 bytes)               │
//! │   magic: b"FWAL" (4)               │
//! │   version: u16 LE                  │
//! │   dimension: u32 LE                │
//! │   quantization: u8                 │
//! │   reserved: [u8; 5]               │
//! │   header_crc32: u32 LE             │
//! ├─────────────────────────────────────┤
//! │ Batch 0                             │
//! │   batch_magic: b"FWB1" (4)         │
//! │   entry_count: u32 LE              │
//! │   entries...                        │
//! │   batch_crc32: u32 LE              │
//! ├─────────────────────────────────────┤
//! │ Batch 1 ...                         │
//! └─────────────────────────────────────┘
//! ```

use std::fs::{self, OpenOptions};
use std::io::{Read, Seek, Write};
use std::path::{Path, PathBuf};

use crc32fast::Hasher as Crc32Hasher;
use frankensearch_core::{
    SearchError, SearchResult,
    generation::{
        ArtifactGenerationIdentityV1, FrozenEmbeddingIdentityBundleV1, QuantizationFormat,
    },
};
use half::f16;
use sha2::{Digest, Sha256};
use tracing::{debug, warn};

use crate::{
    FsviAdmissionError, FsviSnapshotRejectionReason, Quantization, open_fsvi_regular_file,
    open_readonly_noatime_nofollow, snapshot_parent_or_current, snapshot_rejected,
    stable_file_identity, validate_single_link_regular_file,
};

// ─── Constants ──────────────────────────────────────────────────────────────

const WAL_MAGIC: [u8; 4] = *b"FWAL";
const WAL_VERSION: u16 = 1;
const BATCH_MAGIC: [u8; 4] = *b"FWB1";
/// Minimum WAL file size (header only).
const WAL_HEADER_SIZE: usize = 20;

/// Version of the WAL header that binds an exact FSVI v2 generation and
/// embedding identity.
pub const IDENTITY_BOUND_WAL_VERSION: u16 = 2;
/// Fixed byte length of an identity-bound WAL v2 header.
pub const IDENTITY_BOUND_WAL_HEADER_SIZE: usize = 208;

const IDENTITY_BOUND_WAL_HEADER_SIZE_U16: u16 = 208;
const SHA256_FINGERPRINT_BYTES: usize = 32;
const IDENTITY_BUNDLE_FINGERPRINT_OFFSET: usize = 44;
const SPACE_FINGERPRINT_OFFSET: usize =
    IDENTITY_BUNDLE_FINGERPRINT_OFFSET + SHA256_FINGERPRINT_BYTES;
const PRODUCER_FINGERPRINT_OFFSET: usize = SPACE_FINGERPRINT_OFFSET + SHA256_FINGERPRINT_BYTES;
const INPUT_FINGERPRINT_OFFSET: usize = PRODUCER_FINGERPRINT_OFFSET + SHA256_FINGERPRINT_BYTES;
const STORAGE_FINGERPRINT_OFFSET: usize = INPUT_FINGERPRINT_OFFSET + SHA256_FINGERPRINT_BYTES;
const IDENTITY_BOUND_WAL_CRC_OFFSET: usize = STORAGE_FINGERPRINT_OFFSET + SHA256_FINGERPRINT_BYTES;

// ─── Configuration ──────────────────────────────────────────────────────────

/// Configuration for WAL-based incremental updates.
#[derive(Debug, Clone)]
pub struct WalConfig {
    /// Maximum WAL entries before compaction is recommended.
    pub compaction_threshold: usize,
    /// Compaction threshold as fraction of main index size.
    pub compaction_ratio: f64,
    /// Whether to fsync after each batch write.
    pub fsync_on_write: bool,
}

impl Default for WalConfig {
    fn default() -> Self {
        Self {
            compaction_threshold: 1000,
            compaction_ratio: 0.10,
            fsync_on_write: true,
        }
    }
}

// ─── Types ──────────────────────────────────────────────────────────────────

/// A single WAL entry (in-memory representation).
#[derive(Debug, Clone)]
pub(crate) struct WalEntry {
    pub doc_id: String,
    /// Stored for future dedup/lookup optimizations during compaction.
    #[allow(dead_code)]
    pub doc_id_hash: u64,
    pub embedding: Vec<f32>,
}

/// Statistics from a compaction operation.
#[derive(Debug, Clone)]
pub struct CompactionStats {
    /// Records in the main index before compaction.
    pub main_records_before: usize,
    /// Records from the WAL merged in.
    pub wal_records: usize,
    /// Total records in the compacted index.
    pub total_records_after: usize,
    /// Time taken in milliseconds.
    pub elapsed_ms: f64,
}

/// Strict, side-effect-free classification of a WAL pathname.
///
/// Unlike crash-recovery loading, this diagnostic never truncates, removes,
/// repairs, or silently discards a corrupt suffix. Every present byte must form
/// one complete valid header/batch sequence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StrictWalInspection {
    /// No directory entry existed for the WAL path during the stable snapshot.
    Absent,
    /// A zero-length regular file existed. This is staging state only and is
    /// still forbidden beside a published FSVI v2 generation.
    Empty {
        /// SHA-256 of the empty byte image.
        whole_image_sha256: [u8; 32],
    },
    /// A complete legacy WAL v1 byte image.
    LegacyV1(StrictWalImage),
    /// A complete identity-bound WAL v2 byte image.
    IdentityBoundV2 {
        /// Exact validated identity header.
        header: WalIdentityHeaderV2,
        /// Redacted byte/batch witness.
        image: StrictWalImage,
    },
}

/// Redacted strict WAL byte/batch witness.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StrictWalImage {
    /// Exact byte length.
    pub byte_len: u64,
    /// SHA-256 of every WAL byte.
    pub whole_image_sha256: [u8; 32],
    /// Stored vector dimension.
    pub dimension: u32,
    /// Stored quantization.
    pub quantization: Quantization,
    /// Number of complete batches.
    pub batch_count: u64,
    /// Total entries across complete batches.
    pub entry_count: u64,
}

/// Parsed, validated identity header for a version-2 WAL.
///
/// The header duplicates the storage dimension and quantization so a reader
/// can reject incompatible payload bytes before parsing batches. Component
/// fingerprints are retained separately from the complete bundle fingerprint
/// to make an exact mismatch diagnosable without trusting display labels.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WalIdentityHeaderV2 {
    generation: ArtifactGenerationIdentityV1,
    dimension: u32,
    quantization: Quantization,
    identity_bundle_fingerprint: [u8; SHA256_FINGERPRINT_BYTES],
    space_fingerprint: [u8; SHA256_FINGERPRINT_BYTES],
    producer_fingerprint: [u8; SHA256_FINGERPRINT_BYTES],
    input_fingerprint: [u8; SHA256_FINGERPRINT_BYTES],
    storage_fingerprint: [u8; SHA256_FINGERPRINT_BYTES],
}

impl WalIdentityHeaderV2 {
    /// Decode and structurally validate the fixed header prefix.
    ///
    /// Additional WAL batch bytes after the fixed header are intentionally
    /// ignored. Exact compatibility with an expected artifact is established
    /// by [`WalIdentityBindingV2::validate_header`].
    ///
    /// # Errors
    ///
    /// Returns [`SearchError::IndexCorrupted`] for a truncated header, unknown
    /// version, non-zero reserved byte, invalid generation, unsupported
    /// quantization, zero fingerprint, or CRC mismatch.
    pub fn decode(data: &[u8], path: &Path) -> SearchResult<Self> {
        if data.len() < IDENTITY_BOUND_WAL_HEADER_SIZE {
            return Err(wal_corrupted(
                path,
                format!(
                    "identity-bound WAL header truncated: expected at least \
                     {IDENTITY_BOUND_WAL_HEADER_SIZE} bytes, got {}",
                    data.len()
                ),
            ));
        }
        if data[..4] != WAL_MAGIC {
            return Err(wal_corrupted(
                path,
                "identity-bound WAL has bad magic bytes",
            ));
        }

        let version = u16::from_le_bytes([data[4], data[5]]);
        if version != IDENTITY_BOUND_WAL_VERSION {
            return Err(wal_corrupted(
                path,
                format!(
                    "identity-bound WAL version mismatch: expected \
                     {IDENTITY_BOUND_WAL_VERSION}, got {version}"
                ),
            ));
        }
        let header_size = u16::from_le_bytes([data[6], data[7]]);
        if header_size != IDENTITY_BOUND_WAL_HEADER_SIZE_U16 {
            return Err(wal_corrupted(
                path,
                format!(
                    "identity-bound WAL header size mismatch: expected \
                     {IDENTITY_BOUND_WAL_HEADER_SIZE_U16}, got {header_size}"
                ),
            ));
        }
        if data[13..16] != [0; 3] || data[18..20] != [0; 2] {
            return Err(wal_corrupted(
                path,
                "identity-bound WAL reserved bytes must be zero",
            ));
        }

        let stored_crc = u32::from_le_bytes([
            data[IDENTITY_BOUND_WAL_CRC_OFFSET],
            data[IDENTITY_BOUND_WAL_CRC_OFFSET + 1],
            data[IDENTITY_BOUND_WAL_CRC_OFFSET + 2],
            data[IDENTITY_BOUND_WAL_CRC_OFFSET + 3],
        ]);
        let computed_crc = crc32_of(&data[..IDENTITY_BOUND_WAL_CRC_OFFSET]);
        if stored_crc != computed_crc {
            return Err(wal_corrupted(
                path,
                "identity-bound WAL header CRC mismatch",
            ));
        }

        let dimension = u32::from_le_bytes([data[8], data[9], data[10], data[11]]);
        if dimension == 0 {
            return Err(wal_corrupted(
                path,
                "identity-bound WAL dimension must be greater than zero",
            ));
        }
        let quantization = Quantization::from_wire(data[12], path)?;
        let generation = ArtifactGenerationIdentityV1 {
            schema_version: u16::from_le_bytes([data[16], data[17]]),
            sequence: u64::from_le_bytes([
                data[20], data[21], data[22], data[23], data[24], data[25], data[26], data[27],
            ]),
            nonce: copy_array::<16>(&data[28..44], path, "artifact generation nonce")?,
        };
        if let Err(error) = generation.validate() {
            return Err(wal_corrupted(
                path,
                format!("identity-bound WAL artifact generation is invalid: {error}"),
            ));
        }

        let header = Self {
            generation,
            dimension,
            quantization,
            identity_bundle_fingerprint: copy_array(
                &data[IDENTITY_BUNDLE_FINGERPRINT_OFFSET..SPACE_FINGERPRINT_OFFSET],
                path,
                "embedding identity bundle fingerprint",
            )?,
            space_fingerprint: copy_array(
                &data[SPACE_FINGERPRINT_OFFSET..PRODUCER_FINGERPRINT_OFFSET],
                path,
                "embedding space fingerprint",
            )?,
            producer_fingerprint: copy_array(
                &data[PRODUCER_FINGERPRINT_OFFSET..INPUT_FINGERPRINT_OFFSET],
                path,
                "embedding producer fingerprint",
            )?,
            input_fingerprint: copy_array(
                &data[INPUT_FINGERPRINT_OFFSET..STORAGE_FINGERPRINT_OFFSET],
                path,
                "embedding input fingerprint",
            )?,
            storage_fingerprint: copy_array(
                &data[STORAGE_FINGERPRINT_OFFSET..IDENTITY_BOUND_WAL_CRC_OFFSET],
                path,
                "vector storage fingerprint",
            )?,
        };
        header.validate_fingerprints(path)?;
        Ok(header)
    }

    /// Encode this validated header to its fixed-width representation.
    #[must_use]
    pub fn encode(&self) -> [u8; IDENTITY_BOUND_WAL_HEADER_SIZE] {
        let mut bytes = [0; IDENTITY_BOUND_WAL_HEADER_SIZE];
        bytes[..4].copy_from_slice(&WAL_MAGIC);
        bytes[4..6].copy_from_slice(&IDENTITY_BOUND_WAL_VERSION.to_le_bytes());
        bytes[6..8].copy_from_slice(&IDENTITY_BOUND_WAL_HEADER_SIZE_U16.to_le_bytes());
        bytes[8..12].copy_from_slice(&self.dimension.to_le_bytes());
        bytes[12] = quantization_to_wire(self.quantization);
        bytes[16..18].copy_from_slice(&self.generation.schema_version.to_le_bytes());
        bytes[20..28].copy_from_slice(&self.generation.sequence.to_le_bytes());
        bytes[28..44].copy_from_slice(&self.generation.nonce);
        bytes[IDENTITY_BUNDLE_FINGERPRINT_OFFSET..SPACE_FINGERPRINT_OFFSET]
            .copy_from_slice(&self.identity_bundle_fingerprint);
        bytes[SPACE_FINGERPRINT_OFFSET..PRODUCER_FINGERPRINT_OFFSET]
            .copy_from_slice(&self.space_fingerprint);
        bytes[PRODUCER_FINGERPRINT_OFFSET..INPUT_FINGERPRINT_OFFSET]
            .copy_from_slice(&self.producer_fingerprint);
        bytes[INPUT_FINGERPRINT_OFFSET..STORAGE_FINGERPRINT_OFFSET]
            .copy_from_slice(&self.input_fingerprint);
        bytes[STORAGE_FINGERPRINT_OFFSET..IDENTITY_BOUND_WAL_CRC_OFFSET]
            .copy_from_slice(&self.storage_fingerprint);
        let crc = crc32_of(&bytes[..IDENTITY_BOUND_WAL_CRC_OFFSET]);
        bytes[IDENTITY_BOUND_WAL_CRC_OFFSET..].copy_from_slice(&crc.to_le_bytes());
        bytes
    }

    /// Exact immutable generation bound to this WAL.
    #[must_use]
    pub const fn generation(&self) -> ArtifactGenerationIdentityV1 {
        self.generation
    }

    /// Stored vector dimension.
    #[must_use]
    pub const fn dimension(&self) -> u32 {
        self.dimension
    }

    /// Stored vector quantization.
    #[must_use]
    pub const fn quantization(&self) -> Quantization {
        self.quantization
    }

    /// SHA-256 of the complete frozen embedding identity bundle.
    #[must_use]
    pub const fn identity_bundle_fingerprint(&self) -> &[u8; SHA256_FINGERPRINT_BYTES] {
        &self.identity_bundle_fingerprint
    }

    /// SHA-256 of the mathematical embedding-space identity.
    #[must_use]
    pub const fn space_fingerprint(&self) -> &[u8; SHA256_FINGERPRINT_BYTES] {
        &self.space_fingerprint
    }

    /// SHA-256 of the embedding-producer attestation.
    #[must_use]
    pub const fn producer_fingerprint(&self) -> &[u8; SHA256_FINGERPRINT_BYTES] {
        &self.producer_fingerprint
    }

    /// SHA-256 of the outer embedding-input contract.
    #[must_use]
    pub const fn input_fingerprint(&self) -> &[u8; SHA256_FINGERPRINT_BYTES] {
        &self.input_fingerprint
    }

    /// SHA-256 of the physical vector-storage identity.
    #[must_use]
    pub const fn storage_fingerprint(&self) -> &[u8; SHA256_FINGERPRINT_BYTES] {
        &self.storage_fingerprint
    }

    fn validate_fingerprints(&self, path: &Path) -> SearchResult<()> {
        for (field, fingerprint) in [
            (
                "embedding identity bundle fingerprint",
                &self.identity_bundle_fingerprint,
            ),
            ("embedding space fingerprint", &self.space_fingerprint),
            ("embedding producer fingerprint", &self.producer_fingerprint),
            ("embedding input fingerprint", &self.input_fingerprint),
            ("vector storage fingerprint", &self.storage_fingerprint),
        ] {
            if *fingerprint == [0; SHA256_FINGERPRINT_BYTES] {
                return Err(wal_corrupted(
                    path,
                    format!("identity-bound WAL {field} must not be all zero"),
                ));
            }
        }
        Ok(())
    }
}

/// Exact generation and embedding-identity contract expected by an FSVI v2
/// WAL reader or writer.
///
/// Construction validates the full frozen identity bundle and requires the
/// physical storage contract to name `fsvi-v2`. A binding can emit the
/// canonical fixed header and reject any persisted component drift.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WalIdentityBindingV2 {
    expected: WalIdentityHeaderV2,
}

impl WalIdentityBindingV2 {
    /// Build an exact identity binding for one FSVI v2 artifact generation.
    ///
    /// # Errors
    ///
    /// Returns [`SearchError::InvalidConfig`] when the generation or frozen
    /// identity is invalid, the storage format is not exactly `fsvi-v2`, or
    /// the quantization cannot be represented by the FSVI slab format.
    pub fn new(
        generation: ArtifactGenerationIdentityV1,
        identity: &FrozenEmbeddingIdentityBundleV1,
    ) -> SearchResult<Self> {
        generation.validate()?;
        identity.validate()?;
        if identity.identity.storage.format != "fsvi-v2" {
            return Err(wal_identity_config_error(
                "storage.format",
                "must be exactly fsvi-v2 for an identity-bound WAL",
            ));
        }
        let quantization = match identity.identity.storage.quantization {
            QuantizationFormat::F32 => Quantization::F32,
            QuantizationFormat::F16 => Quantization::F16,
            QuantizationFormat::Int8 | QuantizationFormat::Int4 => {
                return Err(wal_identity_config_error(
                    "storage.quantization",
                    "is not supported by the FSVI v2 slab",
                ));
            }
        };
        let expected = WalIdentityHeaderV2 {
            generation,
            dimension: identity.identity.storage.dimension,
            quantization,
            identity_bundle_fingerprint: decode_sha256_fingerprint(
                "frozen_bundle.fingerprint",
                &identity.fingerprint,
            )?,
            space_fingerprint: decode_sha256_fingerprint(
                "space.fingerprint",
                &identity.identity.space.fingerprint(),
            )?,
            producer_fingerprint: decode_sha256_fingerprint(
                "producer.fingerprint",
                &identity.identity.producer.fingerprint(),
            )?,
            input_fingerprint: decode_sha256_fingerprint(
                "input.fingerprint",
                &identity.identity.input.fingerprint(),
            )?,
            storage_fingerprint: decode_sha256_fingerprint(
                "storage.fingerprint",
                &identity.identity.storage.fingerprint(),
            )?,
        };
        Ok(Self { expected })
    }

    /// Expected parsed header.
    #[must_use]
    pub const fn expected_header(&self) -> &WalIdentityHeaderV2 {
        &self.expected
    }

    /// Canonical fixed-width WAL header for this exact binding.
    #[must_use]
    pub fn encode_header(&self) -> [u8; IDENTITY_BOUND_WAL_HEADER_SIZE] {
        self.expected.encode()
    }

    /// Validate a persisted WAL header against every expected identity field.
    ///
    /// # Errors
    ///
    /// Returns [`SearchError::IndexCorrupted`] when the header itself is
    /// malformed or any generation, dimension, quantization, or component
    /// fingerprint differs.
    pub fn validate_header(&self, data: &[u8], path: &Path) -> SearchResult<()> {
        let actual = WalIdentityHeaderV2::decode(data, path)?;
        if actual.generation != self.expected.generation {
            return Err(wal_corrupted(
                path,
                "identity-bound WAL artifact generation mismatch",
            ));
        }
        if actual.dimension != self.expected.dimension {
            return Err(wal_corrupted(
                path,
                "identity-bound WAL storage dimension mismatch",
            ));
        }
        if actual.quantization != self.expected.quantization {
            return Err(wal_corrupted(
                path,
                "identity-bound WAL storage quantization mismatch",
            ));
        }
        for (field, actual, expected) in [
            (
                "embedding identity bundle fingerprint",
                actual.identity_bundle_fingerprint,
                self.expected.identity_bundle_fingerprint,
            ),
            (
                "embedding space fingerprint",
                actual.space_fingerprint,
                self.expected.space_fingerprint,
            ),
            (
                "embedding producer fingerprint",
                actual.producer_fingerprint,
                self.expected.producer_fingerprint,
            ),
            (
                "embedding input fingerprint",
                actual.input_fingerprint,
                self.expected.input_fingerprint,
            ),
            (
                "vector storage fingerprint",
                actual.storage_fingerprint,
                self.expected.storage_fingerprint,
            ),
        ] {
            if actual != expected {
                return Err(wal_corrupted(
                    path,
                    format!("identity-bound WAL {field} mismatch"),
                ));
            }
        }
        Ok(())
    }
}

// ─── Index tagging ──────────────────────────────────────────────────────────

/// Sentinel bit marking WAL-sourced entries in the search heap.
/// Uses the MSB of usize so main index positions (always < 2^63) are unaffected.
pub(crate) const WAL_INDEX_BIT: usize = 1_usize << (usize::BITS - 1);

pub(crate) const fn is_wal_index(index: usize) -> bool {
    index & WAL_INDEX_BIT != 0
}

pub(crate) const fn to_wal_index(wal_pos: usize) -> usize {
    wal_pos | WAL_INDEX_BIT
}

pub(crate) const fn from_wal_index(tagged: usize) -> usize {
    tagged & !WAL_INDEX_BIT
}

// ─── Path helpers ───────────────────────────────────────────────────────────

/// Derive the WAL sidecar path from the main FSVI index path.
#[must_use]
pub fn wal_path_for(fsvi_path: &Path) -> PathBuf {
    let mut p = fsvi_path.as_os_str().to_os_string();
    p.push(".wal");
    PathBuf::from(p)
}

/// Strictly inspect one WAL pathname without mutating bytes, timestamps, or
/// directory entries.
///
/// The present-file path uses the same no-atime/no-follow, single-link,
/// pre/post inode and containing-directory checks as immutable FSVI admission.
/// Crash-recovery tolerance is deliberately not applied: a truncated or corrupt
/// final batch is an error rather than an implicitly discarded suffix.
///
/// # Errors
///
/// Returns typed snapshot rejection for unsafe path topology or concurrent
/// mutation and [`SearchError::IndexCorrupted`] for every malformed WAL field.
pub fn inspect_wal_strict(path: &Path) -> Result<StrictWalInspection, FsviAdmissionError> {
    let parent = snapshot_parent_or_current(path);
    let parent_metadata = fs::symlink_metadata(parent).map_err(SearchError::Io)?;
    if !parent_metadata.file_type().is_dir() {
        return Err(snapshot_rejected(
            FsviSnapshotRejectionReason::DirectoryChangedDuringRead,
            "the WAL parent must be a real directory, not a symlink or special file",
        ));
    }
    let parent_identity = stable_file_identity(&parent_metadata);
    let path_metadata = match fs::symlink_metadata(path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            let after = fs::symlink_metadata(parent).map_err(SearchError::Io)?;
            if !after.file_type().is_dir() || stable_file_identity(&after) != parent_identity {
                return Err(snapshot_rejected(
                    FsviSnapshotRejectionReason::DirectoryChangedDuringRead,
                    "the WAL parent changed while absence was being inspected",
                ));
            }
            return Ok(StrictWalInspection::Absent);
        }
        Err(error) => return Err(SearchError::Io(error).into()),
    };
    let path_identity = validate_single_link_regular_file(&path_metadata)?;
    let mut file = open_readonly_noatime_nofollow(path)?;
    let opened_identity =
        validate_single_link_regular_file(&file.metadata().map_err(SearchError::Io)?)?;
    if opened_identity != path_identity {
        return Err(snapshot_rejected(
            FsviSnapshotRejectionReason::PathChangedDuringRead,
            "the WAL pathname and opened descriptor identify different bytes",
        ));
    }
    let byte_len = usize::try_from(path_identity.size)
        .map_err(|_| wal_corrupted(path, "WAL byte length does not fit in usize"))?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(byte_len)
        .map_err(|_| SearchError::InvalidConfig {
            field: "wal_snapshot.byte_len".to_owned(),
            value: byte_len.to_string(),
            reason: "unable to reserve the exact immutable WAL byte image".to_owned(),
        })?;
    bytes.resize(byte_len, 0);
    file.read_exact(&mut bytes).map_err(|error| {
        if error.kind() == std::io::ErrorKind::UnexpectedEof {
            snapshot_rejected(
                FsviSnapshotRejectionReason::PathChangedDuringRead,
                "the WAL inode was truncated while being inspected",
            )
        } else {
            FsviAdmissionError::Index(SearchError::Io(error))
        }
    })?;
    let mut trailing = [0_u8; 1];
    if file.read(&mut trailing).map_err(SearchError::Io)? != 0 {
        return Err(snapshot_rejected(
            FsviSnapshotRejectionReason::PathChangedDuringRead,
            "the WAL inode grew while being inspected",
        ));
    }
    let descriptor_identity =
        validate_single_link_regular_file(&file.metadata().map_err(SearchError::Io)?)?;
    let final_path_metadata = fs::symlink_metadata(path).map_err(|error| {
        if error.kind() == std::io::ErrorKind::NotFound {
            snapshot_rejected(
                FsviSnapshotRejectionReason::PathChangedDuringRead,
                "the WAL pathname disappeared while being inspected",
            )
        } else {
            FsviAdmissionError::Index(SearchError::Io(error))
        }
    })?;
    let final_path_identity = validate_single_link_regular_file(&final_path_metadata)?;
    if descriptor_identity != path_identity || final_path_identity != path_identity {
        return Err(snapshot_rejected(
            FsviSnapshotRejectionReason::PathChangedDuringRead,
            "the WAL inode identity, size, mode, links, or timestamps changed during inspection",
        ));
    }
    let final_parent = fs::symlink_metadata(parent).map_err(SearchError::Io)?;
    if !final_parent.file_type().is_dir() || stable_file_identity(&final_parent) != parent_identity
    {
        return Err(snapshot_rejected(
            FsviSnapshotRejectionReason::DirectoryChangedDuringRead,
            "the WAL containing directory changed during inspection",
        ));
    }
    parse_strict_wal_bytes(path, &bytes).map_err(FsviAdmissionError::Index)
}

fn parse_strict_wal_bytes(path: &Path, data: &[u8]) -> SearchResult<StrictWalInspection> {
    if data.is_empty() {
        return Ok(StrictWalInspection::Empty {
            whole_image_sha256: Sha256::digest(data).into(),
        });
    }
    if data.len() < 6 {
        return Err(wal_corrupted(path, "WAL magic/version prefix is truncated"));
    }
    if data[..4] != WAL_MAGIC {
        return Err(wal_corrupted(path, "bad magic bytes"));
    }
    let version = u16::from_le_bytes([data[4], data[5]]);
    let (cursor, dimension, quantization, format) = match version {
        WAL_VERSION => {
            if data.len() < WAL_HEADER_SIZE {
                return Err(wal_corrupted(path, "legacy WAL header is truncated"));
            }
            let dimension = u32::from_le_bytes([data[6], data[7], data[8], data[9]]);
            if dimension == 0 {
                return Err(wal_corrupted(
                    path,
                    "legacy WAL dimension must be greater than zero",
                ));
            }
            let quantization = Quantization::from_wire(data[10], path)?;
            if data[12..16] != [0; 4] {
                return Err(wal_corrupted(
                    path,
                    "legacy WAL reserved bytes must be zero",
                ));
            }
            let stored_crc = u32::from_le_bytes([data[16], data[17], data[18], data[19]]);
            if stored_crc != crc32_of(&data[..16]) {
                return Err(wal_corrupted(path, "legacy WAL header CRC mismatch"));
            }
            (
                WAL_HEADER_SIZE,
                dimension,
                quantization,
                StrictWalFormat::Legacy,
            )
        }
        IDENTITY_BOUND_WAL_VERSION => {
            let header = WalIdentityHeaderV2::decode(data, path)?;
            let dimension = header.dimension();
            let quantization = header.quantization();
            (
                IDENTITY_BOUND_WAL_HEADER_SIZE,
                dimension,
                quantization,
                StrictWalFormat::IdentityBound(header),
            )
        }
        found => {
            return Err(wal_corrupted(
                path,
                format!("unsupported WAL version {found}"),
            ));
        }
    };
    let dimension_usize = usize::try_from(dimension)
        .map_err(|_| wal_corrupted(path, "WAL dimension does not fit in usize"))?;
    let vector_bytes = dimension_usize
        .checked_mul(quantization.bytes_per_element())
        .ok_or_else(|| wal_corrupted(path, "WAL vector byte length overflow"))?;
    let (batch_count, entry_count) = inspect_complete_batches(path, &data[cursor..], vector_bytes)?;
    let image = StrictWalImage {
        byte_len: u64::try_from(data.len())
            .map_err(|_| wal_corrupted(path, "WAL byte length does not fit in u64"))?,
        whole_image_sha256: Sha256::digest(data).into(),
        dimension,
        quantization,
        batch_count,
        entry_count,
    };
    Ok(match format {
        StrictWalFormat::Legacy => StrictWalInspection::LegacyV1(image),
        StrictWalFormat::IdentityBound(header) => {
            StrictWalInspection::IdentityBoundV2 { header, image }
        }
    })
}

enum StrictWalFormat {
    Legacy,
    IdentityBound(WalIdentityHeaderV2),
}

fn inspect_complete_batches(
    path: &Path,
    data: &[u8],
    vector_bytes: usize,
) -> SearchResult<(u64, u64)> {
    let mut cursor = 0usize;
    let mut batch_count = 0_u64;
    let mut total_entries = 0_u64;
    while cursor < data.len() {
        let remaining = &data[cursor..];
        if remaining.len() < 8 {
            return Err(wal_corrupted(path, "WAL batch header is truncated"));
        }
        if remaining[..4] != BATCH_MAGIC {
            return Err(wal_corrupted(path, "WAL batch magic mismatch"));
        }
        let entry_count =
            u32::from_le_bytes([remaining[4], remaining[5], remaining[6], remaining[7]]);
        let mut batch_cursor = 8usize;
        for _ in 0..entry_count {
            let len_end = batch_cursor
                .checked_add(2)
                .ok_or_else(|| wal_corrupted(path, "WAL entry length offset overflow"))?;
            if len_end > remaining.len() {
                return Err(wal_corrupted(path, "WAL entry length is truncated"));
            }
            let doc_id_len = usize::from(u16::from_le_bytes([
                remaining[batch_cursor],
                remaining[batch_cursor + 1],
            ]));
            batch_cursor = len_end;
            let doc_end = batch_cursor
                .checked_add(doc_id_len)
                .ok_or_else(|| wal_corrupted(path, "WAL document id offset overflow"))?;
            let vector_end = doc_end
                .checked_add(vector_bytes)
                .ok_or_else(|| wal_corrupted(path, "WAL vector offset overflow"))?;
            if vector_end > remaining.len() {
                return Err(wal_corrupted(path, "WAL entry payload is truncated"));
            }
            std::str::from_utf8(&remaining[batch_cursor..doc_end]).map_err(|error| {
                wal_corrupted(path, format!("WAL document id is not UTF-8: {error}"))
            })?;
            batch_cursor = vector_end;
        }
        let crc_end = batch_cursor
            .checked_add(4)
            .ok_or_else(|| wal_corrupted(path, "WAL batch CRC offset overflow"))?;
        if crc_end > remaining.len() {
            return Err(wal_corrupted(path, "WAL batch CRC is truncated"));
        }
        let stored_crc = u32::from_le_bytes(
            remaining[batch_cursor..crc_end]
                .try_into()
                .map_err(|_| wal_corrupted(path, "WAL batch CRC is truncated"))?,
        );
        if stored_crc != crc32_of(&remaining[..batch_cursor]) {
            return Err(wal_corrupted(path, "WAL batch CRC mismatch"));
        }
        cursor = cursor
            .checked_add(crc_end)
            .ok_or_else(|| wal_corrupted(path, "WAL batch cursor overflow"))?;
        batch_count = batch_count
            .checked_add(1)
            .ok_or_else(|| wal_corrupted(path, "WAL batch count overflow"))?;
        total_entries = total_entries
            .checked_add(u64::from(entry_count))
            .ok_or_else(|| wal_corrupted(path, "WAL entry count overflow"))?;
    }
    Ok((batch_count, total_entries))
}

// ─── WAL reading ────────────────────────────────────────────────────────────

/// Raw replay for fixtures that inspect a WAL independently of a selected main.
#[cfg(test)]
pub(crate) fn read_wal(
    path: &Path,
    expected_dimension: usize,
    quantization: Quantization,
) -> SearchResult<(Vec<WalEntry>, u8, u64)> {
    read_wal_contents(path, expected_dimension, quantization, None)
}

struct LegacyWalHeader {
    dimension: usize,
    quantization: Quantization,
    generation: u8,
    reserved_zero: bool,
}

impl LegacyWalHeader {
    fn retired_by(&self, main: u8) -> bool {
        self.generation != 0 && self.generation == main && self.dimension != 0 && self.reserved_zero
    }

    fn check_layout(
        &self,
        path: &Path,
        dimension: usize,
        quantization: Quantization,
    ) -> SearchResult<()> {
        if self.dimension != dimension {
            return Err(wal_corrupted(
                path,
                format!(
                    "dimension mismatch: expected {dimension}, got {}",
                    self.dimension
                ),
            ));
        }
        if self.quantization != quantization {
            return Err(wal_corrupted(path, "quantization mismatch"));
        }
        Ok(())
    }
}

/// Open a legacy WAL and validate its header without reading any batches.
/// The returned descriptor is positioned at the first batch.
fn open_legacy_wal(path: &Path) -> SearchResult<Option<(fs::File, LegacyWalHeader)>> {
    let mut file = match open_fsvi_regular_file(path, OpenOptions::new().read(true)) {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    Ok(read_legacy_wal_header(path, &mut file)?.map(|header| (file, header)))
}

fn read_legacy_wal_header(
    path: &Path,
    file: &mut fs::File,
) -> SearchResult<Option<LegacyWalHeader>> {
    let mut prefix = Vec::with_capacity(WAL_HEADER_SIZE);
    Read::by_ref(file)
        .take(WAL_HEADER_SIZE as u64)
        .read_to_end(&mut prefix)?;
    if let Some(version) = other_wal_version(&prefix) {
        return Err(wal_corrupted(
            path,
            format!("version mismatch: expected {WAL_VERSION}, got {version}"),
        ));
    }
    let Some(header) = prefix.first_chunk::<WAL_HEADER_SIZE>() else {
        warn!(path = %path.display(), len = prefix.len(), "WAL file too small, ignoring");
        return Ok(None);
    };
    if header[..4] != WAL_MAGIC {
        return Err(wal_corrupted(path, "bad magic bytes"));
    }
    if !legacy_header_crc_matches(header) {
        return Err(wal_corrupted(path, "header CRC mismatch"));
    }
    let dimension = u32::from_le_bytes([header[6], header[7], header[8], header[9]]) as usize;
    let parsed = LegacyWalHeader {
        dimension,
        quantization: Quantization::from_wire(header[10], path)?,
        generation: header[11],
        reserved_zero: header[12..16] == [0; 4],
    };
    Ok(Some(parsed))
}

/// A stale WAL beside an empty seed can have exactly the generation that
/// the successor would adopt. Preserve it before publishing, while holding
/// the incumbent publication and map locks. Never move a live seed WAL.
pub(crate) fn quarantine_seed_collision(
    path: &Path,
    seed: &crate::VectorMetadata,
    successor: &crate::VectorMetadata,
) -> SearchResult<()> {
    // An empty rebuild or a change of vector space is not a bootstrap.
    // The caller still checks every surviving WAL before installation.
    if seed.record_count != 0
        || successor.record_count == 0
        || successor.dimension != seed.dimension
        || successor.quantization != seed.quantization
        || successor.embedder_id != seed.embedder_id
        || (!seed.embedder_revision.is_empty()
            && successor.embedder_revision != seed.embedder_revision)
    {
        return Ok(());
    }
    let Some((file, header)) = open_legacy_wal(path)? else {
        return Ok(());
    };
    if !header.reserved_zero
        || !generation_is_stale(seed.compaction_gen, header.generation)
        || generation_is_stale(successor.compaction_gen, header.generation)
    {
        return Ok(());
    }
    header.check_layout(path, seed.dimension, seed.quantization)?;
    let mut live = acquire_wal_writer_lock(path, file)?;
    // Re-read through the locked descriptor. A second handle can select
    // another file, or be unable to read through an exclusive lock.
    live.file.rewind()?;
    let Some(confirmed) = read_legacy_wal_header(path, &mut live.file)? else {
        return Err(wal_corrupted(path, "seed WAL truncated before quarantine"));
    };
    if confirmed.generation != header.generation || !confirmed.reserved_zero {
        return Err(wal_corrupted(path, "seed WAL changed before quarantine"));
    }
    confirmed.check_layout(path, seed.dimension, seed.quantization)?;
    // A symlink would preserve only the link. On Unix also reject hard
    // links so another name cannot mutate the quarantined bytes.
    let selected = fs::symlink_metadata(path)?;
    if !selected.is_file()
        || stable_file_identity(&selected).hard_links != 1
        || !crate::locked_file_is_selected(&live.file, path)?
    {
        return Err(wal_corrupted(
            path,
            "seed WAL is aliased or no longer selected",
        ));
    }
    // Make the seed durable first. After the second sync even a crash before
    // the main rename leaves the foreign WAL out of the live namespace.
    #[cfg(unix)]
    crate::sync_parent_directory(path)?;
    let quarantine = stage_quarantine_path(path, "stale")?;
    fs::rename(path, &quarantine)?;
    #[cfg(unix)]
    crate::sync_parent_directory(path)?;
    warn!(path = %path.display(), quarantine = %quarantine.display(), "preserved stale seed WAL");
    Ok(())
}

/// Check the exact header that would survive a crash between the main rename
/// and WAL cleanup. Hold the incumbent's publication and map locks throughout.
pub(crate) fn check_replacement_wal(
    path: &Path,
    successor: &crate::VectorMetadata,
) -> SearchResult<()> {
    let Some((_file, header)) = open_legacy_wal(path)? else {
        return Ok(());
    };
    if !generation_is_stale(successor.compaction_gen, header.generation) {
        return Err(SearchError::InvalidConfig {
            field: "replacement_path".to_owned(),
            value: path.display().to_string(),
            reason: "the existing WAL would become active in the replacement generation".to_owned(),
        });
    }
    if !header.retired_by(successor.compaction_gen) {
        header.check_layout(path, successor.dimension, successor.quantization)?;
    }
    Ok(())
}

fn other_wal_version(bytes: &[u8]) -> Option<u16> {
    let prefix = bytes.first_chunk::<6>()?;
    let version = u16::from_le_bytes([prefix[4], prefix[5]]);
    (prefix.starts_with(&WAL_MAGIC) && version != WAL_VERSION).then_some(version)
}

fn legacy_header_crc_matches(header: &[u8; WAL_HEADER_SIZE]) -> bool {
    header[16..] == crc32_of(&header[..16]).to_le_bytes()
}

/// Observe the WAL of a selected legacy main. Single-writer admission can
/// quarantine a torn v1 header; read-only and group admission preserve it.
///
/// The corrupt bytes are never destroyed. They are moved, whole, to a
/// no-clobber `<sidecar>.corrupt.<n>` sibling: stage the successor name with
/// `create_new`, move authority to it with one atomic rename, and only then
/// is the live pathname retired. A crash at any point leaves either the
/// original sidecar or the quarantine copy — never neither, and never a
/// truncated remnant. This is why the recovery cannot be a `set_len` or a
/// `remove_file`: a green recovery test that discarded the evidence would be
/// blessing the loss of every append the sidecar still held.
///
/// The quarantine runs only while holding the exclusive writer lock, so it
/// cannot race a live appender. If another writer holds the sidecar, the
/// original corruption error is returned unchanged rather than fighting it.
///
/// # Errors
///
/// Returns the underlying corruption error when the sidecar cannot be
/// quarantined, and I/O errors from the quarantine itself.
pub(crate) fn read_index_wal(
    path: &Path,
    expected_dimension: usize,
    quantization: Quantization,
    main_generation: u8,
    recover_torn_header: bool,
) -> SearchResult<(Vec<WalEntry>, u8, u64)> {
    match read_wal_contents(
        path,
        expected_dimension,
        quantization,
        Some(main_generation),
    ) {
        Ok(loaded) => Ok(loaded),
        Err(error @ SearchError::IndexCorrupted { .. }) if recover_torn_header => {
            quarantine_torn_wal_header(path, error)?;
            Ok((Vec::new(), 0, 0))
        }
        Err(error) => Err(error),
    }
}

/// Move a sidecar with an unusable header aside, preserving every byte.
fn quarantine_torn_wal_header(path: &Path, cause: SearchError) -> SearchResult<()> {
    let live = match open_fsvi_regular_file(path, OpenOptions::new().read(true).write(true)) {
        Ok(file) => file,
        // The sidecar vanished under us; there is nothing left to quarantine
        // and nothing was lost that a fresh append cannot recreate.
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error.into()),
    };
    // Proving no appender is live is what makes moving the pathname safe.
    // Without it this recovery would race a writer mid-batch.
    let mut live = match acquire_wal_writer_lock(path, live) {
        Ok(guard) => guard,
        Err(lock_error) => {
            warn!(
                path = %path.display(),
                %lock_error,
                "torn WAL header cannot be quarantined while another writer holds the sidecar"
            );
            return Err(cause);
        }
    };

    // Recheck the descriptor under the mutation lock. A valid header with
    // a different dimension or quantization is evidence of a mismatch, and
    // later versions use their own checksums. Neither is a torn v1 header.
    let mut header = [0; WAL_HEADER_SIZE];
    match live.file.read_exact(&mut header) {
        Ok(()) => (),
        Err(error) if error.kind() == std::io::ErrorKind::UnexpectedEof => return Err(cause),
        Err(error) => return Err(error.into()),
    }
    if other_wal_version(&header).is_some() || legacy_header_crc_matches(&header) {
        return Err(cause);
    }
    let quarantine = stage_quarantine_path(path, "corrupt")?;
    fs::rename(path, &quarantine)?;
    drop(live);
    #[cfg(unix)]
    crate::sync_parent_directory(path)?;
    warn!(
        path = %path.display(),
        quarantine = %quarantine.display(),
        cause = %cause,
        "WAL header is unusable; sidecar quarantined and the open continues without it"
    );
    Ok(())
}

/// Reserve the first free `<sidecar>.<reason>.<n>` sibling.
///
/// `create_new` is what makes this no-clobber: an earlier quarantine copy is
/// never overwritten, so repeated recoveries accumulate evidence instead of
/// destroying it.
fn stage_quarantine_path(path: &Path, reason: &str) -> SearchResult<PathBuf> {
    let file_name = path
        .file_name()
        .ok_or_else(|| SearchError::InvalidConfig {
            field: "wal.quarantine".to_owned(),
            value: path.display().to_string(),
            reason: "WAL sidecar path has no file name component".to_owned(),
        })?
        .to_owned();
    let directory = snapshot_parent_or_current(path).to_path_buf();
    for attempt in 0..u16::MAX {
        let mut candidate_name = file_name.clone();
        candidate_name.push(format!(".{reason}.{attempt}"));
        let candidate = directory.join(candidate_name);
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(_) => return Ok(candidate),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => (),
            Err(error) => return Err(error.into()),
        }
    }
    Err(SearchError::InvalidConfig {
        field: "wal.quarantine".to_owned(),
        value: path.display().to_string(),
        reason: "every quarantine name for this sidecar is already taken".to_owned(),
    })
}

fn read_wal_contents(
    path: &Path,
    expected_dimension: usize,
    quantization: Quantization,
    main_generation: Option<u8>,
) -> SearchResult<(Vec<WalEntry>, u8, u64)> {
    let Some((mut file, header)) = open_legacy_wal(path)? else {
        return Ok((Vec::new(), 0, 0));
    };
    let compaction_gen = header.generation;
    // The predecessor's nonzero bound WAL carries the successor's main
    // generation. Retire it even when the successor changes vector layout.
    // An unbound legacy WAL cannot establish ownership this way.
    if main_generation.is_some_and(|main| header.retired_by(main)) {
        return Ok((Vec::new(), compaction_gen, WAL_HEADER_SIZE as u64));
    }
    header.check_layout(path, expected_dimension, quantization)?;
    let dimension = header.dimension;
    let mut data = Vec::new();
    file.read_to_end(&mut data)?;
    let mut entries = Vec::new();
    let mut cursor = 0;
    let vector_bytes = dimension * quantization.bytes_per_element();

    while cursor + 8 <= data.len() {
        if let Ok((batch_entries, batch_len)) =
            parse_batch(&data[cursor..], dimension, vector_bytes, quantization)
        {
            entries.extend(batch_entries);
            cursor += batch_len;
        } else {
            warn!(
                path = %path.display(),
                offset = WAL_HEADER_SIZE + cursor,
                entries_recovered = entries.len(),
                "WAL batch corrupt or truncated, discarding remainder"
            );
            break;
        }
    }

    debug!(path = %path.display(), entries = entries.len(), "loaded WAL entries");
    Ok((entries, compaction_gen, (WAL_HEADER_SIZE + cursor) as u64))
}

fn parse_batch(
    data: &[u8],
    dimension: usize,
    vector_bytes: usize,
    quantization: Quantization,
) -> Result<(Vec<WalEntry>, usize), ()> {
    if data.len() < 8 {
        return Err(());
    }
    if data[..4] != BATCH_MAGIC {
        return Err(());
    }
    let entry_count = u32::from_le_bytes([data[4], data[5], data[6], data[7]]) as usize;

    // Bound capacity to what the data can actually hold (minimum 2 bytes header
    // + vector_bytes per entry) to prevent OOM from malicious entry_count values.
    let min_entry_bytes = 2_usize.saturating_add(vector_bytes).max(1);
    let max_possible = data.len().saturating_sub(8) / min_entry_bytes;
    let mut cursor: usize = 8;
    let mut entries = Vec::with_capacity(entry_count.min(max_possible));

    for _ in 0..entry_count {
        if cursor.checked_add(2).is_none_or(|end| end > data.len()) {
            return Err(());
        }
        let doc_id_len = u16::from_le_bytes([data[cursor], data[cursor + 1]]) as usize;
        cursor += 2;

        let needed = doc_id_len.checked_add(vector_bytes).ok_or(())?;
        if cursor
            .checked_add(needed)
            .is_none_or(|end| end > data.len())
        {
            return Err(());
        }
        let doc_id = std::str::from_utf8(&data[cursor..cursor + doc_id_len])
            .map_err(|_| ())?
            .to_owned();
        cursor += doc_id_len;

        let embedding = decode_vector(
            &data[cursor..cursor + vector_bytes],
            dimension,
            quantization,
        );
        cursor += vector_bytes;

        entries.push(WalEntry {
            doc_id_hash: crate::fnv1a_hash(doc_id.as_bytes()),
            doc_id,
            embedding,
        });
    }

    // Verify batch CRC.
    if cursor + 4 > data.len() {
        return Err(());
    }
    let stored_crc = u32::from_le_bytes([
        data[cursor],
        data[cursor + 1],
        data[cursor + 2],
        data[cursor + 3],
    ]);
    let computed_crc = crc32_of(&data[..cursor]);
    if stored_crc != computed_crc {
        return Err(());
    }
    cursor += 4;

    Ok((entries, cursor))
}

fn decode_vector(bytes: &[u8], dimension: usize, quantization: Quantization) -> Vec<f32> {
    let vec = match quantization {
        Quantization::F16 => {
            // SIMD-widen 8 little-endian f16 per 16-byte block
            // (`widen8_f16_bytes`, the same magic-factor widen the f16 dot
            // kernels use — bit-identical to the scalar `f16::to_f32`), then a
            // scalar tail for the last < 8. The last remaining scalar consumer
            // of the vector_at_f32 SIMD-widen route-next (bd-y3hf).
            let f16_bytes = dimension * 2;
            let source = &bytes[..f16_bytes.min(bytes.len())];
            let mut out = Vec::with_capacity(dimension);
            let (blocks, remainder) = source.as_chunks::<16>();
            for arr in blocks {
                out.extend_from_slice(&crate::simd::widen8_f16_bytes(arr).to_array());
            }
            for chunk in remainder.as_chunks::<2>().0 {
                out.push(f16::from_le_bytes(*chunk).to_f32());
            }
            out.truncate(dimension);
            out
        }
        Quantization::F32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .take(dimension)
            .map(|chunk| f32::from_le_bytes(*chunk))
            .collect(),
    };
    debug_assert_eq!(
        Vec::<f32>::len(&vec),
        dimension,
        "decode_vector produced {actual} elements, expected {dimension}",
        actual = Vec::<f32>::len(&vec),
    );
    vec
}

// ─── WAL writing ────────────────────────────────────────────────────────────

fn wal_entry_count(entries_len: usize) -> SearchResult<u32> {
    u32::try_from(entries_len).map_err(|_| SearchError::InvalidConfig {
        field: "wal_batch_entries".to_owned(),
        value: entries_len.to_string(),
        reason: "WAL batch entry count exceeds u32 maximum".to_owned(),
    })
}

fn wal_doc_id_len(doc_bytes_len: usize) -> SearchResult<u16> {
    u16::try_from(doc_bytes_len).map_err(|_| SearchError::InvalidConfig {
        field: "doc_id_length".to_owned(),
        value: doc_bytes_len.to_string(),
        reason: format!("document ID length {doc_bytes_len} exceeds WAL u16 limit (65535 bytes)"),
    })
}

fn wal_dimension(dimension: usize) -> SearchResult<u32> {
    u32::try_from(dimension).map_err(|_| SearchError::InvalidConfig {
        field: "dimension".to_owned(),
        value: dimension.to_string(),
        reason: "vector dimension exceeds u32 maximum for WAL header".to_owned(),
    })
}

#[derive(Clone, Copy)]
enum WalAppendGeneration {
    Exact(u8),
    AfterMain(u8),
}

pub(crate) const fn generation_is_stale(main: u8, wal: u8) -> bool {
    !WalAppendGeneration::AfterMain(main).accepts(wal)
}

impl WalAppendGeneration {
    const fn fresh(self) -> u8 {
        match self {
            Self::Exact(generation) => generation,
            Self::AfterMain(generation) => crate::next_generation(generation),
        }
    }

    const fn accepts(self, generation: u8) -> bool {
        generation == self.fresh() || matches!(self, Self::AfterMain(0)) && generation == 0
    }
}

/// An uncertain append must not be followed by another acknowledged mutation
/// on the same index handle. Retain both failures, rather than disguising an
/// unsuccessful rollback as the original, safely retryable I/O error.
#[derive(Debug)]
struct WalAppendRollbackFailed {
    append: SearchError,
    rollback: std::io::Error,
}

impl std::fmt::Display for WalAppendRollbackFailed {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "WAL append failed ({}), and rollback failed ({}); close and reopen the writer before further mutations",
            self.append, self.rollback
        )
    }
}

impl std::error::Error for WalAppendRollbackFailed {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.append)
    }
}

pub(crate) fn append_requires_reopen(error: &SearchError) -> bool {
    matches!(error, SearchError::SubsystemError { source, .. }
        if source.is::<WalAppendRollbackFailed>())
}

/// Append against the generation of the writer's retained main index.
/// Historical WAL generation zero is accepted only for main generation zero,
/// exactly as it is by write-capable open. A wrapped generation-255 main must
/// not accidentally admit that historical sentinel merely because its next
/// generation is one too.
pub(crate) fn append_index_wal_batch(
    wal_path: &Path,
    entries: &[WalEntry],
    dimension: usize,
    quantization: Quantization,
    main_generation: u8,
    fsync: bool,
) -> SearchResult<()> {
    append_wal_batch_for_generation(
        wal_path,
        entries,
        dimension,
        quantization,
        WalAppendGeneration::AfterMain(main_generation),
        fsync,
    )
}

/// Append a batch of entries to the WAL file.
///
/// If the WAL file does not exist, a header is written first.
/// The batch is validated and encoded before any filesystem mutation. Its
/// header is checked under the same descriptor lock used for the append.
/// Failed writes or requested durability barriers roll back to the original
/// file length before releasing that lock. A failed rollback is a typed
/// error, for which the live index writer must refuse subsequent mutations.
///
/// This does not replay the existing batches on each append. A fresh writer
/// must first use the existing open/recovery path to repair a torn tail; a
/// live writer relies on its exclusive ownership and the rollback discipline.
pub(crate) fn append_wal_batch(
    wal_path: &Path,
    entries: &[WalEntry],
    dimension: usize,
    quantization: Quantization,
    compaction_gen: u8,
    fsync: bool,
) -> SearchResult<()> {
    append_wal_batch_for_generation(
        wal_path,
        entries,
        dimension,
        quantization,
        WalAppendGeneration::Exact(compaction_gen),
        fsync,
    )
}

fn append_wal_batch_for_generation(
    wal_path: &Path,
    entries: &[WalEntry],
    dimension: usize,
    quantization: Quantization,
    generation: WalAppendGeneration,
    fsync: bool,
) -> SearchResult<()> {
    // Refuse an invalid batch before creating, repairing, or extending a WAL.
    let mut header = Vec::with_capacity(WAL_HEADER_SIZE);
    write_wal_header(&mut header, dimension, quantization, generation.fresh())?;
    let mut batch = Vec::new();
    batch.extend_from_slice(&BATCH_MAGIC);
    let entry_count = wal_entry_count(entries.len())?;
    batch.extend_from_slice(&entry_count.to_le_bytes());
    for entry in entries {
        if entry.embedding.len() != dimension {
            return Err(SearchError::DimensionMismatch {
                expected: dimension,
                found: entry.embedding.len(),
            });
        }
        let doc_bytes = entry.doc_id.as_bytes();
        let doc_id_len = wal_doc_id_len(doc_bytes.len())?;
        batch.extend_from_slice(&doc_id_len.to_le_bytes());
        batch.extend_from_slice(doc_bytes);
        encode_vector(&mut batch, &entry.embedding, quantization);
    }
    let crc = crc32_of(&batch);
    batch.extend_from_slice(&crc.to_le_bytes());

    // Try to create a new WAL file atomically. If successful, we are the creator
    // and responsible for writing the header.
    let created = OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(wal_path);

    let mut created_fresh = false;
    let mut writer = match created {
        Ok(file) => {
            created_fresh = true;
            acquire_wal_writer_lock(wal_path, file)?
        }
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
            // File exists — open in write mode (not append) so we can
            // seek and truncate in-place without releasing the handle.
            //
            // We use .create(true) here to handle the TOCTOU race where the file
            // is deleted by another process (e.g. compaction) between our
            // create_new check above and this open. If that happens, we create
            // a new empty file, which `existing_len` check below will catch
            // and initialize with a header.
            let file = open_fsvi_regular_file(
                wal_path,
                OpenOptions::new()
                    .read(true)
                    .write(true)
                    .create(true)
                    .truncate(false),
            )?;
            // Before any length is observed or offset resolved: a second
            // appender that reads the end offset concurrently would clobber
            // this batch, and the refusal must happen before a single byte
            // of this one is written.
            acquire_wal_writer_lock(wal_path, file)?
        }
        Err(error) => return Err(error.into()),
    };

    let original_len = writer.file.metadata()?.len();
    let prefix_len = usize::try_from(original_len.min(WAL_HEADER_SIZE as u64))
        .expect("bounded WAL header length fits usize");
    let mut original_prefix = vec![0; prefix_len];
    writer.file.read_exact(&mut original_prefix)?;
    // Recognizable foreign formats remain evidence even if their headers are
    // short. Never turn an incomplete v2/future header into a fresh legacy WAL.
    if let Some(version) = other_wal_version(&original_prefix) {
        return Err(wal_corrupted(
            wal_path,
            format!("version mismatch: expected {WAL_VERSION}, got {version}"),
        ));
    }
    let initialize_header = original_len < WAL_HEADER_SIZE as u64;
    if !initialize_header {
        validate_append_header(wal_path, &original_prefix, &header, generation)?;
    } else {
        // A short original header is backed up as well as its length. Merely
        // truncating on failure could preserve overwritten bytes instead of
        // restoring the pre-attempt image.
        created_fresh = true;
    }

    let write_result = (|| -> SearchResult<()> {
        if initialize_header {
            writer.file.set_len(0)?;
            writer.file.seek(std::io::SeekFrom::Start(0))?;
            write_append_bytes(&mut writer.file, &header, WalAppendIoStage::Header)?;
        } else {
            writer.file.seek(std::io::SeekFrom::Start(original_len))?;
        }
        write_append_bytes(&mut writer.file, &batch, WalAppendIoStage::Batch)?;
        if fsync {
            #[cfg(test)]
            append_io_checkpoint(WalAppendIoStage::FileSync)?;
            writer.file.sync_all()?;
            if created_fresh {
                // The new directory entry is part of a durable first append.
                #[cfg(unix)]
                {
                    #[cfg(test)]
                    append_io_checkpoint(WalAppendIoStage::DirectorySync)?;
                    crate::sync_parent_directory(wal_path)?;
                }
            }
        }
        Ok(())
    })();
    if let Err(append) = write_result {
        let rollback = rollback_append(
            &mut writer.file,
            original_len,
            initialize_header.then_some(original_prefix.as_slice()),
        );
        return match rollback {
            Ok(()) => Err(append),
            Err(rollback) => Err(SearchError::SubsystemError {
                subsystem: "wal-append",
                source: Box::new(WalAppendRollbackFailed { append, rollback }),
            }),
        };
    }

    debug!(
        path = %wal_path.display(),
        batch_entries = entries.len(),
        batch_bytes = batch.len(),
        "appended WAL batch"
    );
    Ok(())
}

fn validate_append_header(
    path: &Path,
    actual: &[u8],
    expected: &[u8],
    generation: WalAppendGeneration,
) -> SearchResult<()> {
    if actual[..4] != WAL_MAGIC {
        return Err(wal_corrupted(path, "bad magic bytes"));
    }
    if actual[4..11] != expected[4..11] {
        return Err(wal_corrupted(
            path,
            "WAL version, dimension or quantization mismatch",
        ));
    }
    if !generation.accepts(actual[11]) {
        return Err(wal_corrupted(path, "WAL generation mismatch"));
    }
    if actual[12..16] != [0; 4] {
        return Err(wal_corrupted(path, "WAL reserved bytes must be zero"));
    }
    if actual[16..] != crc32_of(&actual[..16]).to_le_bytes() {
        return Err(wal_corrupted(path, "WAL header CRC mismatch"));
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WalAppendIoStage {
    Header,
    Batch,
    #[cfg(test)]
    FileSync,
    #[cfg(all(test, unix))]
    DirectorySync,
    #[cfg(all(test, unix))]
    ReplacementSync,
    #[cfg(test)]
    FlagFlush,
    #[cfg(test)]
    Rollback,
    #[cfg(test)]
    RollbackSync,
}

fn write_append_bytes(
    file: &mut fs::File,
    bytes: &[u8],
    stage: WalAppendIoStage,
) -> std::io::Result<()> {
    #[cfg(test)]
    if take_append_fault(stage) {
        file.write_all(&bytes[..bytes.len() / 2])?;
        return Err(std::io::Error::other("injected partial WAL write"));
    }
    let _ = stage;
    file.write_all(bytes)
}

#[cfg(test)]
pub(crate) fn append_io_checkpoint(stage: WalAppendIoStage) -> std::io::Result<()> {
    if take_append_fault(stage) {
        return Err(std::io::Error::other("injected WAL durability failure"));
    }
    Ok(())
}

fn rollback_append(
    file: &mut fs::File,
    original_len: u64,
    original_header: Option<&[u8]>,
) -> std::io::Result<()> {
    #[cfg(test)]
    append_io_checkpoint(WalAppendIoStage::Rollback)?;
    if let Some(header) = original_header {
        file.seek(std::io::SeekFrom::Start(0))?;
        file.write_all(header)?;
    }
    file.set_len(original_len)?;
    #[cfg(test)]
    append_io_checkpoint(WalAppendIoStage::RollbackSync)?;
    file.sync_all()
}

#[cfg(test)]
#[derive(Clone, Copy)]
struct WalAppendFault {
    skip_primary: usize,
    primary: Option<WalAppendIoStage>,
    rollback: Option<WalAppendIoStage>,
}

#[cfg(test)]
thread_local! {
    static APPEND_FAULT: std::cell::Cell<Option<WalAppendFault>> = const {
        std::cell::Cell::new(None)
    };
}

#[cfg(test)]
fn take_append_fault(stage: WalAppendIoStage) -> bool {
    APPEND_FAULT.with(|slot| {
        let Some(mut fault) = slot.get() else {
            return false;
        };
        let should_fail = if fault.primary == Some(stage) && fault.skip_primary > 0 {
            fault.skip_primary -= 1;
            false
        } else if fault.primary == Some(stage) {
            fault.primary = None;
            true
        } else if fault.rollback == Some(stage) {
            fault.rollback = None;
            true
        } else {
            false
        };
        slot.set(Some(fault));
        should_fail
    })
}

#[cfg(test)]
pub(crate) struct WalAppendFaultGuard(Option<WalAppendFault>);

#[cfg(test)]
impl Drop for WalAppendFaultGuard {
    fn drop(&mut self) {
        APPEND_FAULT.with(|slot| slot.set(self.0));
    }
}

/// Inject a single real-file write/barrier failure, optionally followed by a
/// rollback failure. Scope and thread confinement keep other tests unaffected.
#[cfg(test)]
pub(crate) fn fail_append_at(
    primary: WalAppendIoStage,
    rollback: Option<WalAppendIoStage>,
) -> WalAppendFaultGuard {
    fail_append_after(primary, 0, rollback)
}

/// Allow the first matching checkpoints to complete before failing this stage.
#[cfg(test)]
pub(crate) fn fail_append_after(
    primary: WalAppendIoStage,
    skip_primary: usize,
    rollback: Option<WalAppendIoStage>,
) -> WalAppendFaultGuard {
    WalAppendFaultGuard(APPEND_FAULT.with(|slot| {
        slot.replace(Some(WalAppendFault {
            skip_primary,
            primary: Some(primary),
            rollback,
        }))
    }))
}

fn write_wal_header(
    writer: &mut impl Write,
    dimension: usize,
    quantization: Quantization,
    compaction_gen: u8,
) -> SearchResult<()> {
    let mut header = Vec::with_capacity(WAL_HEADER_SIZE);
    header.extend_from_slice(&WAL_MAGIC);
    header.extend_from_slice(&WAL_VERSION.to_le_bytes());
    let dim_u32 = wal_dimension(dimension)?;
    header.extend_from_slice(&dim_u32.to_le_bytes());
    #[allow(clippy::cast_possible_truncation)]
    header.push(quantization as u8);
    header.push(compaction_gen);
    header.extend_from_slice(&[0u8; 4]); // reserved
    let crc = crc32_of(&header);
    header.extend_from_slice(&crc.to_le_bytes());
    writer.write_all(&header)?;
    Ok(())
}

fn encode_vector(buf: &mut Vec<u8>, embedding: &[f32], quantization: Quantization) {
    match quantization {
        Quantization::F16 => {
            for &val in embedding {
                buf.extend_from_slice(&f16::from_f32(val).to_le_bytes());
            }
        }
        Quantization::F32 => {
            for &val in embedding {
                buf.extend_from_slice(&val.to_le_bytes());
            }
        }
    }
}

/// Remove the WAL sidecar file.
pub(crate) fn remove_wal(path: &Path) -> SearchResult<()> {
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error.into()),
    }
}

// ─── Helpers ────────────────────────────────────────────────────────────────

fn crc32_of(data: &[u8]) -> u32 {
    let mut hasher = Crc32Hasher::new();
    hasher.update(data);
    hasher.finalize()
}

const fn quantization_to_wire(quantization: Quantization) -> u8 {
    match quantization {
        Quantization::F32 => 0,
        Quantization::F16 => 1,
    }
}

fn copy_array<const N: usize>(bytes: &[u8], path: &Path, field: &str) -> SearchResult<[u8; N]> {
    bytes
        .try_into()
        .map_err(|_| wal_corrupted(path, format!("identity-bound WAL {field} is truncated")))
}

fn decode_sha256_fingerprint(field: &str, fingerprint: &str) -> SearchResult<[u8; 32]> {
    if fingerprint.len() != 64 {
        return Err(wal_identity_config_error(
            field,
            "must be a 64-character lowercase SHA-256 fingerprint",
        ));
    }
    let mut decoded = [0; 32];
    for (output, pair) in decoded
        .iter_mut()
        .zip(fingerprint.as_bytes().as_chunks::<2>().0)
    {
        let high = decode_lower_hex_nibble(pair[0]).ok_or_else(|| {
            wal_identity_config_error(
                field,
                "must be a 64-character lowercase SHA-256 fingerprint",
            )
        })?;
        let low = decode_lower_hex_nibble(pair[1]).ok_or_else(|| {
            wal_identity_config_error(
                field,
                "must be a 64-character lowercase SHA-256 fingerprint",
            )
        })?;
        *output = (high << 4) | low;
    }
    Ok(decoded)
}

const fn decode_lower_hex_nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        _ => None,
    }
}

fn wal_identity_config_error(field: &str, reason: &str) -> SearchError {
    SearchError::InvalidConfig {
        field: format!("wal_identity_v2.{field}"),
        value: "redacted".to_owned(),
        reason: reason.to_owned(),
    }
}

fn wal_corrupted(path: &Path, detail: impl Into<String>) -> SearchError {
    SearchError::IndexCorrupted {
        path: path.to_path_buf(),
        detail: detail.into(),
    }
}

fn wal_writer_lock_error(path: &Path, error: &dyn std::fmt::Display) -> SearchError {
    SearchError::InvalidConfig {
        field: "wal.writer_lock".to_owned(),
        value: path.display().to_string(),
        reason: format!(
            "cannot acquire the exclusive WAL writer lock: {error}; this sidecar is \
             single-writer, so the appender that holds it must finish or exit first"
        ),
    }
}

/// Take the sidecar's exclusive advisory lock for the duration of a mutation.
///
/// The lock must be held BEFORE the append offset is resolved. Two appenders
/// that each resolve `SeekFrom::End(0)` independently derive the same offset
/// and the second `write_all` lands on top of the first batch, so an
/// acknowledged append disappears. Serializing after the seek would not help:
/// the lost update is decided by when the offset is read, not by when the
/// bytes are written.
///
/// This is the same retained-descriptor idiom the FSVI main file uses
/// (`fsvi.map_lock`, bd-x06p5); it arbitrates cooperating writers and makes
/// no claim about a process that ignores the lock entirely.
fn acquire_wal_writer_lock(path: &Path, file: fs::File) -> SearchResult<WalWriterLock> {
    file.try_lock()
        .map_err(|error| wal_writer_lock_error(path, &error))?;
    Ok(WalWriterLock {
        file,
        creator_pid: std::process::id(),
    })
}

/// Own the locked file through every mutation and error exit. Closing a file
/// alone does not release its open-description lock while an inherited or
/// duplicated descriptor remains alive. A child must only close its copy;
/// explicitly unlocking there would also release the creator's lock.
struct WalWriterLock {
    file: fs::File,
    creator_pid: u32,
}

impl Drop for WalWriterLock {
    fn drop(&mut self) {
        if self.creator_pid == std::process::id()
            && let Err(error) = self.file.unlock()
        {
            warn!(%error, "WAL writer explicit unlock failed; closing its descriptor");
        }
    }
}

// ─── Tests ──────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_fixtures::TempFixturePath;
    use frankensearch_core::generation::EmbeddingIdentityBundleV1;

    fn temp_wal_path(name: &str) -> TempFixturePath {
        TempFixturePath::new(&format!("wal-{name}"), "index.fsvi.wal")
    }

    fn make_entry(doc_id: &str, base: f32, dim: usize) -> WalEntry {
        WalEntry {
            doc_id: doc_id.into(),
            doc_id_hash: crate::fnv1a_hash(doc_id.as_bytes()),
            embedding: vec![base; dim],
        }
    }

    fn identity_binding_v2(
        dimension: u32,
        quantization: QuantizationFormat,
    ) -> WalIdentityBindingV2 {
        let mut identity =
            EmbeddingIdentityBundleV1::explicit_test_model("wal-identity-v2", dimension);
        identity.storage.format = "fsvi-v2".to_owned();
        identity.storage.quantization = quantization;
        identity.storage.endianness = "little-endian".to_owned();
        let frozen = identity.freeze().expect("valid FSVI v2 identity");
        let generation =
            ArtifactGenerationIdentityV1::new(u64::MAX, [0xa5; 16]).expect("valid generation");
        WalIdentityBindingV2::new(generation, &frozen).expect("valid WAL identity binding")
    }

    fn refresh_identity_header_crc(bytes: &mut [u8; IDENTITY_BOUND_WAL_HEADER_SIZE]) {
        let crc = crc32_of(&bytes[..IDENTITY_BOUND_WAL_CRC_OFFSET]);
        bytes[IDENTITY_BOUND_WAL_CRC_OFFSET..].copy_from_slice(&crc.to_le_bytes());
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    fn encoded_test_batch(entries: &[WalEntry], quantization: Quantization) -> Vec<u8> {
        let mut batch = Vec::new();
        batch.extend_from_slice(&BATCH_MAGIC);
        batch.extend_from_slice(
            &u32::try_from(entries.len())
                .expect("test batch entry count fits")
                .to_le_bytes(),
        );
        for entry in entries {
            let doc_id = entry.doc_id.as_bytes();
            batch.extend_from_slice(
                &u16::try_from(doc_id.len())
                    .expect("test document id fits")
                    .to_le_bytes(),
            );
            batch.extend_from_slice(doc_id);
            encode_vector(&mut batch, &entry.embedding, quantization);
        }
        let crc = crc32_of(&batch);
        batch.extend_from_slice(&crc.to_le_bytes());
        batch
    }

    fn directory_entry_names(path: &Path) -> Vec<std::ffi::OsString> {
        let mut names: Vec<_> = fs::read_dir(path)
            .expect("read private WAL fixture directory")
            .map(|entry| entry.expect("read WAL fixture entry").file_name())
            .collect();
        names.sort_unstable();
        names
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    fn read_noatime(path: &Path) -> Vec<u8> {
        let mut file = open_readonly_noatime_nofollow(path).expect("open test WAL without atime");
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes)
            .expect("read test WAL without atime");
        bytes
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    fn freeze_test_timestamps(path: &Path) {
        let timestamp = std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_600_000_321);
        let file = OpenOptions::new()
            .read(true)
            .open(path)
            .expect("open WAL to freeze timestamps");
        file.set_times(
            std::fs::FileTimes::new()
                .set_accessed(timestamp)
                .set_modified(timestamp),
        )
        .expect("freeze WAL timestamps");
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    fn assert_strict_inspection_preserved_snapshot(
        directory: &Path,
        path: &Path,
        expected_bytes: &[u8],
        file_before: crate::StableFileIdentity,
        parent_before: crate::StableFileIdentity,
        entries_before: &[std::ffi::OsString],
    ) {
        assert_eq!(
            stable_file_identity(&fs::symlink_metadata(path).expect("WAL metadata after")),
            file_before
        );
        assert_eq!(
            stable_file_identity(
                &fs::symlink_metadata(directory).expect("WAL parent metadata after")
            ),
            parent_before
        );
        assert_eq!(directory_entry_names(directory), entries_before);
        assert_eq!(read_noatime(path), expected_bytes);
        assert_eq!(
            stable_file_identity(&fs::symlink_metadata(path).expect("WAL metadata after reread")),
            file_before
        );
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    #[test]
    fn strict_inspection_classifies_absent_empty_legacy_and_identity_bound_images() {
        let directory = tempfile::tempdir().expect("private strict WAL directory");

        let absent = directory.path().join("absent.fsvi.wal");
        let absent_entries = directory_entry_names(directory.path());
        let absent_parent = stable_file_identity(
            &fs::symlink_metadata(directory.path()).expect("absent parent before"),
        );
        assert_eq!(
            inspect_wal_strict(&absent).expect("inspect absent WAL"),
            StrictWalInspection::Absent
        );
        assert_eq!(
            stable_file_identity(
                &fs::symlink_metadata(directory.path()).expect("absent parent after")
            ),
            absent_parent
        );
        assert_eq!(directory_entry_names(directory.path()), absent_entries);
        assert!(!absent.exists());

        let empty = directory.path().join("empty.fsvi.wal");
        fs::write(&empty, []).expect("write empty WAL");
        freeze_test_timestamps(&empty);
        let empty_bytes = Vec::new();
        let empty_entries = directory_entry_names(directory.path());
        let empty_file =
            stable_file_identity(&fs::symlink_metadata(&empty).expect("empty metadata before"));
        let empty_parent = stable_file_identity(
            &fs::symlink_metadata(directory.path()).expect("empty parent before"),
        );
        assert_eq!(
            inspect_wal_strict(&empty).expect("inspect empty WAL"),
            StrictWalInspection::Empty {
                whole_image_sha256: Sha256::digest([]).into(),
            }
        );
        assert_strict_inspection_preserved_snapshot(
            directory.path(),
            &empty,
            &empty_bytes,
            empty_file,
            empty_parent,
            &empty_entries,
        );

        let header_only = directory.path().join("header-only.fsvi.wal");
        let mut header_bytes = Vec::new();
        write_wal_header(&mut header_bytes, 4, Quantization::F32, 7).expect("encode legacy header");
        fs::write(&header_only, &header_bytes).expect("write header-only WAL");
        freeze_test_timestamps(&header_only);
        let header_entries = directory_entry_names(directory.path());
        let header_file = stable_file_identity(
            &fs::symlink_metadata(&header_only).expect("header metadata before"),
        );
        let header_parent = stable_file_identity(
            &fs::symlink_metadata(directory.path()).expect("header parent before"),
        );
        let StrictWalInspection::LegacyV1(header_image) =
            inspect_wal_strict(&header_only).expect("inspect header-only WAL")
        else {
            panic!("header-only WAL was not classified as legacy v1");
        };
        assert_eq!(header_image.byte_len, WAL_HEADER_SIZE as u64);
        let expected_header_sha256: [u8; 32] = Sha256::digest(&header_bytes).into();
        assert_eq!(header_image.whole_image_sha256, expected_header_sha256);
        assert_eq!(header_image.dimension, 4);
        assert_eq!(header_image.quantization, Quantization::F32);
        assert_eq!(header_image.batch_count, 0);
        assert_eq!(header_image.entry_count, 0);
        assert_strict_inspection_preserved_snapshot(
            directory.path(),
            &header_only,
            &header_bytes,
            header_file,
            header_parent,
            &header_entries,
        );

        let multi_batch = directory.path().join("multi-batch.fsvi.wal");
        append_wal_batch(
            &multi_batch,
            &[make_entry("first", 1.0, 4)],
            4,
            Quantization::F16,
            0,
            false,
        )
        .expect("write first strict batch");
        append_wal_batch(
            &multi_batch,
            &[make_entry("second", 2.0, 4), make_entry("third", 3.0, 4)],
            4,
            Quantization::F16,
            0,
            false,
        )
        .expect("write second strict batch");
        let multi_bytes = fs::read(&multi_batch).expect("read multi-batch bytes");
        freeze_test_timestamps(&multi_batch);
        let multi_entries = directory_entry_names(directory.path());
        let multi_file = stable_file_identity(
            &fs::symlink_metadata(&multi_batch).expect("multi metadata before"),
        );
        let multi_parent = stable_file_identity(
            &fs::symlink_metadata(directory.path()).expect("multi parent before"),
        );
        let StrictWalInspection::LegacyV1(multi_image) =
            inspect_wal_strict(&multi_batch).expect("inspect multi-batch WAL")
        else {
            panic!("multi-batch WAL was not classified as legacy v1");
        };
        assert_eq!(
            multi_image.byte_len,
            u64::try_from(multi_bytes.len()).expect("multi byte length fits")
        );
        let expected_multi_sha256: [u8; 32] = Sha256::digest(&multi_bytes).into();
        assert_eq!(multi_image.whole_image_sha256, expected_multi_sha256);
        assert_eq!(multi_image.dimension, 4);
        assert_eq!(multi_image.quantization, Quantization::F16);
        assert_eq!(multi_image.batch_count, 2);
        assert_eq!(multi_image.entry_count, 3);
        assert_strict_inspection_preserved_snapshot(
            directory.path(),
            &multi_batch,
            &multi_bytes,
            multi_file,
            multi_parent,
            &multi_entries,
        );

        let identity_bound = directory.path().join("identity-bound.fsvi.wal");
        let identity_binding = identity_binding_v2(4, QuantizationFormat::F16);
        let identity_header = identity_binding.encode_header();
        let identity_entries = [make_entry("identity-doc", 4.0, 4)];
        let mut identity_bytes = identity_header.to_vec();
        identity_bytes.extend_from_slice(&encoded_test_batch(&identity_entries, Quantization::F16));
        fs::write(&identity_bound, &identity_bytes).expect("write identity-bound WAL");
        freeze_test_timestamps(&identity_bound);
        let bound_entries = directory_entry_names(directory.path());
        let bound_file = stable_file_identity(
            &fs::symlink_metadata(&identity_bound).expect("identity metadata before"),
        );
        let bound_parent = stable_file_identity(
            &fs::symlink_metadata(directory.path()).expect("identity parent before"),
        );
        let StrictWalInspection::IdentityBoundV2 { header, image } =
            inspect_wal_strict(&identity_bound).expect("inspect identity-bound WAL")
        else {
            panic!("identity-bound WAL was not classified as v2");
        };
        identity_binding
            .validate_header(&header.encode(), &identity_bound)
            .expect("strict inspector retained exact identity header");
        assert_eq!(
            image.byte_len,
            u64::try_from(identity_bytes.len()).expect("identity byte length fits")
        );
        let expected_identity_sha256: [u8; 32] = Sha256::digest(&identity_bytes).into();
        assert_eq!(image.whole_image_sha256, expected_identity_sha256);
        assert_eq!(image.dimension, 4);
        assert_eq!(image.quantization, Quantization::F16);
        assert_eq!(image.batch_count, 1);
        assert_eq!(image.entry_count, 1);
        assert_strict_inspection_preserved_snapshot(
            directory.path(),
            &identity_bound,
            &identity_bytes,
            bound_file,
            bound_parent,
            &bound_entries,
        );
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    #[test]
    fn strict_inspection_rejects_corrupt_or_truncated_suffix_without_recovery_mutation() {
        let directory = tempfile::tempdir().expect("private corrupt WAL directory");
        let source = directory.path().join("source.fsvi.wal");
        append_wal_batch(
            &source,
            &[make_entry("complete", 1.0, 4)],
            4,
            Quantization::F16,
            0,
            false,
        )
        .expect("write complete source WAL");
        let complete = fs::read(&source).expect("read complete source WAL");

        let mut bad_crc = complete.clone();
        *bad_crc.last_mut().expect("batch CRC byte") ^= 1;
        let mut truncated = complete.clone();
        truncated.pop();
        let mut corrupt_suffix = complete;
        corrupt_suffix.extend_from_slice(b"FWB");
        for (name, bytes) in [
            ("bad-crc", bad_crc),
            ("truncated", truncated),
            ("corrupt-suffix", corrupt_suffix),
        ] {
            let path = directory.path().join(format!("{name}.fsvi.wal"));
            fs::write(&path, &bytes).expect("write malformed strict WAL");
            freeze_test_timestamps(&path);
            let entries_before = directory_entry_names(directory.path());
            let file_before = stable_file_identity(
                &fs::symlink_metadata(&path).expect("malformed metadata before"),
            );
            let parent_before = stable_file_identity(
                &fs::symlink_metadata(directory.path()).expect("malformed parent before"),
            );

            assert!(matches!(
                inspect_wal_strict(&path),
                Err(FsviAdmissionError::Index(
                    SearchError::IndexCorrupted { .. }
                ))
            ));
            assert_strict_inspection_preserved_snapshot(
                directory.path(),
                &path,
                &bytes,
                file_before,
                parent_before,
                &entries_before,
            );
        }
    }

    #[test]
    fn identity_bound_header_round_trips_full_width_generation() {
        let path = Path::new("/test/identity-bound.fsvi.wal");
        let binding = identity_binding_v2(37, QuantizationFormat::F16);
        let encoded = binding.encode_header();
        let decoded = WalIdentityHeaderV2::decode(&encoded, path).expect("decode v2 header");

        binding
            .validate_header(&encoded, path)
            .expect("exact identity binding");
        assert_eq!(decoded.generation().sequence, u64::MAX);
        assert_eq!(decoded.generation().nonce, [0xa5; 16]);
        assert_eq!(decoded.dimension(), 37);
        assert_eq!(decoded.quantization(), Quantization::F16);
        assert_ne!(
            *decoded.identity_bundle_fingerprint(),
            [0; SHA256_FINGERPRINT_BYTES]
        );
        assert_ne!(*decoded.space_fingerprint(), [0; SHA256_FINGERPRINT_BYTES]);
        assert_ne!(
            *decoded.producer_fingerprint(),
            [0; SHA256_FINGERPRINT_BYTES]
        );
        assert_ne!(*decoded.input_fingerprint(), [0; SHA256_FINGERPRINT_BYTES]);
        assert_ne!(
            *decoded.storage_fingerprint(),
            [0; SHA256_FINGERPRINT_BYTES]
        );
        assert_eq!(decoded.encode(), encoded);
    }

    #[test]
    fn identity_bound_header_rejects_every_component_fingerprint_drift() {
        let path = Path::new("/test/identity-bound-fingerprint.fsvi.wal");
        let binding = identity_binding_v2(8, QuantizationFormat::F16);
        let original = binding.encode_header();

        for (field, offset) in [
            (
                "embedding identity bundle fingerprint",
                IDENTITY_BUNDLE_FINGERPRINT_OFFSET,
            ),
            ("embedding space fingerprint", SPACE_FINGERPRINT_OFFSET),
            (
                "embedding producer fingerprint",
                PRODUCER_FINGERPRINT_OFFSET,
            ),
            ("embedding input fingerprint", INPUT_FINGERPRINT_OFFSET),
            ("vector storage fingerprint", STORAGE_FINGERPRINT_OFFSET),
        ] {
            let mut drifted = original;
            drifted[offset] ^= 1;
            refresh_identity_header_crc(&mut drifted);
            let error = binding
                .validate_header(&drifted, path)
                .expect_err("fingerprint drift must fail closed");
            assert!(
                error.to_string().contains(field),
                "expected {field} diagnostic, got {error}"
            );
        }
    }

    #[test]
    fn identity_bound_header_rejects_generation_dimension_and_quantization_drift() {
        let path = Path::new("/test/identity-bound-storage.fsvi.wal");
        let binding = identity_binding_v2(8, QuantizationFormat::F16);
        let original = binding.encode_header();

        let mut sequence_drift = original;
        sequence_drift[20] ^= 1;
        refresh_identity_header_crc(&mut sequence_drift);
        assert!(
            binding
                .validate_header(&sequence_drift, path)
                .expect_err("generation sequence drift")
                .to_string()
                .contains("artifact generation mismatch")
        );

        let mut nonce_drift = original;
        nonce_drift[28] ^= 1;
        refresh_identity_header_crc(&mut nonce_drift);
        assert!(
            binding
                .validate_header(&nonce_drift, path)
                .expect_err("generation nonce drift")
                .to_string()
                .contains("artifact generation mismatch")
        );

        let mut schema_drift = original;
        schema_drift[16..18].copy_from_slice(&2_u16.to_le_bytes());
        refresh_identity_header_crc(&mut schema_drift);
        assert!(
            binding
                .validate_header(&schema_drift, path)
                .expect_err("generation schema drift")
                .to_string()
                .contains("artifact generation is invalid")
        );

        let mut dimension_drift = original;
        dimension_drift[8..12].copy_from_slice(&9_u32.to_le_bytes());
        refresh_identity_header_crc(&mut dimension_drift);
        assert!(
            binding
                .validate_header(&dimension_drift, path)
                .expect_err("dimension drift")
                .to_string()
                .contains("storage dimension mismatch")
        );

        let mut quantization_drift = original;
        quantization_drift[12] = quantization_to_wire(Quantization::F32);
        refresh_identity_header_crc(&mut quantization_drift);
        assert!(
            binding
                .validate_header(&quantization_drift, path)
                .expect_err("quantization drift")
                .to_string()
                .contains("storage quantization mismatch")
        );
    }

    #[test]
    fn identity_bound_header_rejects_structural_corruption() {
        let path = Path::new("/test/identity-bound-corrupt.fsvi.wal");
        let binding = identity_binding_v2(8, QuantizationFormat::F16);
        let original = binding.encode_header();

        let mut bad_version = original;
        bad_version[4..6].copy_from_slice(&99_u16.to_le_bytes());
        assert!(WalIdentityHeaderV2::decode(&bad_version, path).is_err());

        let mut bad_size = original;
        bad_size[6..8].copy_from_slice(&207_u16.to_le_bytes());
        assert!(WalIdentityHeaderV2::decode(&bad_size, path).is_err());

        let mut reserved = original;
        reserved[13] = 1;
        refresh_identity_header_crc(&mut reserved);
        assert!(
            WalIdentityHeaderV2::decode(&reserved, path)
                .expect_err("reserved bytes")
                .to_string()
                .contains("reserved")
        );

        let mut bad_crc = original;
        bad_crc[IDENTITY_BOUND_WAL_CRC_OFFSET] ^= 1;
        assert!(
            WalIdentityHeaderV2::decode(&bad_crc, path)
                .expect_err("CRC drift")
                .to_string()
                .contains("CRC")
        );

        let mut zero_fingerprint = original;
        zero_fingerprint[IDENTITY_BUNDLE_FINGERPRINT_OFFSET..SPACE_FINGERPRINT_OFFSET].fill(0);
        refresh_identity_header_crc(&mut zero_fingerprint);
        assert!(
            WalIdentityHeaderV2::decode(&zero_fingerprint, path)
                .expect_err("zero fingerprint")
                .to_string()
                .contains("must not be all zero")
        );

        assert!(
            WalIdentityHeaderV2::decode(&original[..IDENTITY_BOUND_WAL_HEADER_SIZE - 1], path)
                .is_err()
        );
    }

    #[test]
    fn identity_binding_requires_exact_supported_fsvi_v2_storage() {
        let generation = ArtifactGenerationIdentityV1::new(1, [1; 16]).expect("valid generation");
        let mut legacy = EmbeddingIdentityBundleV1::explicit_test_model("wal-legacy", 8);
        legacy.storage.format = "fsvi-v1".to_owned();
        legacy.storage.quantization = QuantizationFormat::F16;
        legacy.storage.endianness = "little-endian".to_owned();
        let legacy = legacy.freeze().expect("valid legacy identity");
        assert!(
            WalIdentityBindingV2::new(generation, &legacy)
                .expect_err("legacy storage must not bind")
                .to_string()
                .contains("storage.format")
        );

        let mut unsupported = EmbeddingIdentityBundleV1::explicit_test_model("wal-unsupported", 8);
        unsupported.storage.format = "fsvi-v2".to_owned();
        unsupported.storage.quantization = QuantizationFormat::Int8;
        unsupported.storage.endianness = "little-endian".to_owned();
        let unsupported = unsupported.freeze().expect("valid unsupported identity");
        assert!(
            WalIdentityBindingV2::new(generation, &unsupported)
                .expect_err("unsupported quantization must not bind")
                .to_string()
                .contains("storage.quantization")
        );
    }

    #[test]
    fn decode_vector_f16_simd_matches_scalar_bit_exact() {
        // Exercise both the SIMD 16-byte block path and the scalar tail: dim
        // 13 = one 8-lane block + a 5-element remainder. Values span normal,
        // subnormal, signed, and non-finite f16 encodings so any magic-factor
        // widen mismatch surfaces as a bit difference (bd-y3hf).
        let f16_values: [f16; 13] = [
            f16::from_f32(0.0),
            f16::from_f32(-0.0),
            f16::from_f32(1.5),
            f16::from_f32(-2.25),
            f16::from_f32(65504.0),
            f16::from_f32(-65504.0),
            f16::from_bits(0x0001),
            f16::from_bits(0x8001),
            f16::INFINITY,
            f16::NEG_INFINITY,
            f16::NAN,
            f16::from_f32(0.333_251),
            f16::from_f32(-123.4),
        ];
        let mut bytes = Vec::with_capacity(f16_values.len() * 2);
        for value in f16_values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }

        let simd = decode_vector(&bytes, f16_values.len(), Quantization::F16);
        let scalar: Vec<f32> = bytes
            .as_chunks::<2>()
            .0
            .iter()
            .take(f16_values.len())
            .map(|chunk| f16::from_le_bytes(*chunk).to_f32())
            .collect();

        assert_eq!(simd.len(), f16_values.len());
        assert_eq!(scalar.len(), f16_values.len());
        for (index, (lhs, rhs)) in simd.iter().zip(scalar.iter()).enumerate() {
            assert_eq!(
                lhs.to_bits(),
                rhs.to_bits(),
                "SIMD-widen f16 decode diverged from scalar at lane {index}",
            );
        }
    }

    #[test]
    fn roundtrip_single_batch() {
        let path = temp_wal_path("roundtrip-single");
        let dim = 4;
        let entries = vec![make_entry("doc-0", 1.0, dim), make_entry("doc-1", 2.0, dim)];

        append_wal_batch(&path, &entries, dim, Quantization::F16, 0, false).unwrap();

        let (loaded, generation, _) = read_wal(&path, dim, Quantization::F16).unwrap();
        assert_eq!(generation, 0);
        assert_eq!(loaded.len(), 2);
        assert_eq!(loaded[0].doc_id, "doc-0");
        assert_eq!(loaded[1].doc_id, "doc-1");
        assert!((loaded[0].embedding[0] - 1.0).abs() < 0.01);
        assert!((loaded[1].embedding[0] - 2.0).abs() < 0.01);
    }

    #[test]
    fn roundtrip_multiple_batches() {
        let path = temp_wal_path("roundtrip-multi");
        let dim = 4;

        append_wal_batch(
            &path,
            &[make_entry("doc-0", 1.0, dim)],
            dim,
            Quantization::F16,
            0,
            false,
        )
        .unwrap();
        append_wal_batch(
            &path,
            &[make_entry("doc-1", 2.0, dim), make_entry("doc-2", 3.0, dim)],
            dim,
            Quantization::F16,
            0,
            false,
        )
        .unwrap();

        let (loaded, generation, _) = read_wal(&path, dim, Quantization::F16).unwrap();
        assert_eq!(generation, 0);
        assert_eq!(loaded.len(), 3);
        assert_eq!(loaded[0].doc_id, "doc-0");
        assert_eq!(loaded[1].doc_id, "doc-1");
        assert_eq!(loaded[2].doc_id, "doc-2");
    }

    #[test]
    fn truncated_batch_is_discarded() {
        let path = temp_wal_path("truncated");
        let dim = 4;

        append_wal_batch(
            &path,
            &[make_entry("doc-good", 1.0, dim)],
            dim,
            Quantization::F16,
            0,
            false,
        )
        .unwrap();

        // Append garbage to simulate a partial batch write.
        let mut data = std::fs::read(&path).unwrap();
        data.extend_from_slice(&BATCH_MAGIC);
        data.extend_from_slice(&1_u32.to_le_bytes()); // claims 1 entry
        data.extend_from_slice(&[0xFF; 3]); // truncated entry
        std::fs::write(&path, &data).unwrap();

        let (loaded, _, _) = read_wal(&path, dim, Quantization::F16).unwrap();
        assert_eq!(loaded.len(), 1, "only the good batch should survive");
        assert_eq!(loaded[0].doc_id, "doc-good");
    }

    #[test]
    fn crc_corrupted_batch_is_discarded() {
        let path = temp_wal_path("crc-corrupt");
        let dim = 4;

        append_wal_batch(
            &path,
            &[make_entry("doc-good", 1.0, dim)],
            dim,
            Quantization::F16,
            0,
            false,
        )
        .unwrap();
        append_wal_batch(
            &path,
            &[make_entry("doc-bad", 2.0, dim)],
            dim,
            Quantization::F16,
            0,
            false,
        )
        .unwrap();

        // Corrupt the CRC of the second batch.
        let mut data = std::fs::read(&path).unwrap();
        let last_byte = data.len() - 1;
        data[last_byte] ^= 0xFF;
        std::fs::write(&path, &data).unwrap();

        let (loaded, _, _) = read_wal(&path, dim, Quantization::F16).unwrap();
        assert_eq!(
            loaded.len(),
            1,
            "corrupted second batch should be discarded"
        );
        assert_eq!(loaded[0].doc_id, "doc-good");
    }

    #[test]
    fn nonexistent_wal_returns_empty() {
        let path = temp_wal_path("nonexistent");
        let (loaded, _, _) = read_wal(&path, 4, Quantization::F16).unwrap();
        assert!(loaded.is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn legacy_wal_replay_and_retirement_preserve_lookup_errors() {
        let ordinary_file = tempfile::NamedTempFile::new().unwrap();
        let invalid_path = ordinary_file.path().join("index.fsvi.wal");
        for result in [
            read_wal(&invalid_path, 4, Quantization::F16),
            read_index_wal(&invalid_path, 4, Quantization::F16, 0, true),
        ] {
            assert!(matches!(result, Err(SearchError::Io(error))
                if error.kind() == std::io::ErrorKind::NotADirectory));
        }
        assert!(
            matches!(remove_wal(&invalid_path), Err(SearchError::Io(error))
            if error.kind() == std::io::ErrorKind::NotADirectory)
        );
    }

    #[test]
    fn legacy_wal_replay_requires_a_regular_file() {
        let directory = tempfile::tempdir().unwrap();
        assert!(matches!(
            read_wal(directory.path(), 4, Quantization::F16),
            Err(SearchError::Io(_))
        ));
    }

    #[test]
    fn dimension_mismatch_is_error() {
        let path = temp_wal_path("dim-mismatch");
        append_wal_batch(
            &path,
            &[make_entry("doc-0", 1.0, 4)],
            4,
            Quantization::F16,
            0,
            false,
        )
        .unwrap();

        let result = read_wal(&path, 8, Quantization::F16);
        assert!(result.is_err());
    }

    #[test]
    fn writer_preserves_an_intact_wal_for_a_different_vector_layout() {
        for (dimension, quantization) in [(8, Quantization::F16), (4, Quantization::F32)] {
            let directory = tempfile::tempdir().unwrap();
            let main = directory.path().join("index.fsvi");
            crate::VectorIndex::create(&main, "test", 4)
                .unwrap()
                .finish()
                .unwrap();
            let path = wal_path_for(&main);
            append_wal_batch(
                &path,
                &[make_entry("retained-row", 1.0, dimension)],
                dimension,
                quantization,
                0,
                false,
            )
            .unwrap();
            let before = fs::read(&path).unwrap();
            let names = directory_entry_names(directory.path());
            for result in [
                crate::VectorIndex::open_read_only(&main),
                crate::VectorIndex::open_writer(&main),
            ] {
                assert!(matches!(result, Err(SearchError::IndexCorrupted { .. })));
            }
            assert_eq!(fs::read(&path).unwrap(), before);
            let (entries, _, _) = read_wal(&path, dimension, quantization).unwrap();
            assert_eq!(entries.len(), 1);
            assert_eq!(entries[0].doc_id.as_str(), "retained-row");
            assert_eq!(directory_entry_names(directory.path()), names);
        }
    }

    #[test]
    fn selected_wal_layout_and_generation_require_an_intact_matching_header() {
        let path = temp_wal_path("selected-wal-header");
        let (main_gen, active_gen) = (7, 8);
        for generation in [0, active_gen, 19] {
            let mut header = Vec::new();
            write_wal_header(&mut header, 2, Quantization::F16, generation).unwrap();
            fs::write(&path, &header).unwrap();
            for recover in [false, true] {
                assert!(matches!(
                    read_index_wal(&path, 4, Quantization::F32, main_gen, recover),
                    Err(SearchError::IndexCorrupted { .. })
                ));
            }
            assert_eq!(fs::read(&path).unwrap(), header);
        }
        let mut header = Vec::new();
        write_wal_header(&mut header, 2, Quantization::F16, active_gen).unwrap();
        header[11] = main_gen; // Simulate damage that makes an active WAL look retired.
        fs::write(&path, &header).unwrap();
        assert!(matches!(
            read_index_wal(&path, 4, Quantization::F32, main_gen, false),
            Err(SearchError::IndexCorrupted { .. })
        ));
        assert_eq!(fs::read(&path).unwrap(), header);
    }

    #[test]
    fn tier_bootstrap_preserves_a_busy_seed_log_until_the_writer_releases_it() {
        let dir = tempfile::tempdir().unwrap();
        let main = dir.path().join(crate::VECTOR_INDEX_FAST_FILENAME);
        let wal = wal_path_for(&main);
        write_colliding_seed(&main, &wal);
        let before = [fs::read(&main).unwrap(), fs::read(&wal).unwrap()];
        let writer = acquire_wal_writer_lock(&wal, fs::File::open(&wal).unwrap()).unwrap();
        assert!(publish_seed_replacement(dir.path()).is_err());
        // Windows may deny reads through another handle until the writer unlocks.
        drop(writer);
        assert_eq!([fs::read(&main).unwrap(), fs::read(&wal).unwrap()], before);
        let quarantine = wal.with_extension("wal.stale.0");
        assert!(!quarantine.exists());
        publish_seed_replacement(dir.path()).unwrap();
        assert_eq!(fs::read(&quarantine).unwrap(), before[1]);
        let reopened = crate::VectorIndex::open_read_only(&main).unwrap();
        assert_eq!(reopened.record_count(), 1);
        assert_eq!(reopened.wal_record_count(), 0);
    }

    #[cfg(unix)]
    #[test]
    fn tier_bootstrap_refuses_aliases_instead_of_quarantining_a_link() {
        for symlink in [false, true] {
            let dir = tempfile::tempdir().unwrap();
            let main = dir.path().join(crate::VECTOR_INDEX_FAST_FILENAME);
            let wal = wal_path_for(&main);
            let donor = dir.path().join("donor");
            write_colliding_seed(&main, &donor);
            if symlink {
                std::os::unix::fs::symlink(&donor, &wal).unwrap();
            } else {
                fs::hard_link(&donor, &wal).unwrap();
            }
            let before = [fs::read(&main).unwrap(), fs::read(&donor).unwrap()];
            let error = publish_seed_replacement(dir.path()).unwrap_err();
            assert!(error.to_string().contains("aliased"), "{error}");
            assert_eq!([fs::read(&main).unwrap(), fs::read(&wal).unwrap()], before);
            assert_eq!(fs::read(&donor).unwrap(), before[1]);
            assert_eq!(wal.is_symlink(), symlink);
            assert!(!wal.with_extension("wal.stale.0").exists());
        }
    }

    fn write_colliding_seed(main: &Path, wal: &Path) {
        crate::VectorIndex::create(main, "fast-tier", 2)
            .unwrap()
            .with_generation(1)
            .finish()
            .unwrap();
        append_wal_batch(
            wal,
            &[make_entry("foreign", 1.0, 2)],
            2,
            Quantization::F16,
            3,
            false,
        )
        .unwrap();
    }

    fn publish_seed_replacement(dir: &Path) -> SearchResult<()> {
        let mut builder =
            crate::TwoTierIndex::create(dir, frankensearch_core::TwoTierConfig::default())?;
        builder.add_fast_record("new", &[1.0, 0.0])?;
        builder.finish().map(drop)
    }

    #[test]
    fn standalone_installation_cannot_claim_tier_bootstrap_by_stamping_a_nonce() {
        let directory = tempfile::tempdir().unwrap();
        let main = directory.path().join("index.fsvi");
        let staged = directory.path().join("new.fsvi");
        crate::VectorIndex::create(&main, "model", 2)
            .unwrap()
            .with_generation(1)
            .finish()
            .unwrap();
        let mut candidate = crate::VectorIndex::create(&staged, "model", 2)
            .unwrap()
            .with_generation(2)
            .with_publication_nonce(1);
        candidate.write_record("new", &[1.0, 0.0]).unwrap();
        candidate.finish().unwrap();
        let wal = wal_path_for(&main);
        append_wal_batch(
            &wal,
            &[make_entry("preserve", 1.0, 2)],
            2,
            Quantization::F16,
            3,
            false,
        )
        .unwrap();
        let snapshot = || [&main, &staged, &wal].map(|path| fs::read(path).unwrap());
        let before = snapshot();
        let error = crate::VectorIndex::install_replacement(&main, &staged).unwrap_err();
        assert!(error.to_string().contains("would become active"));
        assert_eq!(snapshot(), before);
    }

    #[test]
    fn installation_preserves_wals_that_the_successor_cannot_retire() {
        for wal_generation in [0, 3] {
            let directory = tempfile::tempdir().unwrap();
            let main = directory.path().join("index.fsvi");
            let staged = directory.path().join("new.fsvi");
            let index = crate::VectorIndex::create(&main, "old", 2)
                .unwrap()
                .with_generation(1);
            index.finish().unwrap();
            crate::VectorIndex::create(&staged, "new", 3)
                .unwrap()
                .with_generation(2)
                .finish()
                .unwrap();
            let wal = wal_path_for(&main);
            append_wal_batch(
                &wal,
                &[make_entry("preserve", 1.0, 2)],
                2,
                Quantization::F16,
                wal_generation,
                false,
            )
            .unwrap();
            let before = [
                fs::read(&main).unwrap(),
                fs::read(&staged).unwrap(),
                fs::read(&wal).unwrap(),
            ];
            assert!(crate::VectorIndex::install_replacement(&main, &staged).is_err());
            assert_eq!(
                before,
                [
                    fs::read(&main).unwrap(),
                    fs::read(&staged).unwrap(),
                    fs::read(&wal).unwrap()
                ]
            );
        }
    }

    #[test]
    fn legacy_writer_preserves_recognizable_v2_wal_headers() {
        let header = identity_binding_v2(4, QuantizationFormat::F16).encode_header();
        for bytes in [&header[..], &header[..6]] {
            let directory = tempfile::tempdir().unwrap();
            let main = directory.path().join("legacy.fsvi");
            crate::VectorIndex::create(&main, "test", 4)
                .unwrap()
                .finish()
                .unwrap();
            let path = wal_path_for(&main);
            fs::write(&path, bytes).unwrap();
            let names = directory_entry_names(directory.path());
            assert!(matches!(
                crate::VectorIndex::open_writer(&main),
                Err(SearchError::IndexCorrupted { .. })
            ));
            assert_eq!(fs::read(&path).unwrap(), bytes);
            assert_eq!(directory_entry_names(directory.path()), names);
        }
    }

    #[test]
    fn f32_quantization_roundtrip() {
        let path = temp_wal_path("f32-quant");
        let dim = 4;
        let entries = vec![make_entry("doc-0", 0.123_456, dim)];

        append_wal_batch(&path, &entries, dim, Quantization::F32, 0, false).unwrap();

        let (loaded, _, _) = read_wal(&path, dim, Quantization::F32).unwrap();
        assert_eq!(loaded.len(), 1);
        assert!(
            (loaded[0].embedding[0] - 0.123_456).abs() < f32::EPSILON,
            "f32 should round-trip exactly"
        );
    }

    #[test]
    fn wal_path_derivation() {
        let fsvi = Path::new("/data/index.fsvi");
        let wal = wal_path_for(fsvi);
        assert_eq!(wal.to_str().unwrap(), "/data/index.fsvi.wal");
    }

    #[test]
    fn remove_wal_is_idempotent() {
        let path = temp_wal_path("remove-idem");
        remove_wal(&path).unwrap(); // doesn't exist — ok
        std::fs::write(&path, b"dummy").unwrap();
        remove_wal(&path).unwrap(); // exists — removed
        assert!(!path.exists());
        remove_wal(&path).unwrap(); // gone again — ok
    }

    #[test]
    fn index_tagging_roundtrip() {
        let pos = 42;
        let tagged = to_wal_index(pos);
        assert!(is_wal_index(tagged));
        assert!(!is_wal_index(pos));
        assert_eq!(from_wal_index(tagged), pos);
    }

    // ─── bd-vbzm tests begin ───

    #[test]
    fn wal_config_default_values() {
        let config = WalConfig::default();
        assert_eq!(config.compaction_threshold, 1000);
        assert!((config.compaction_ratio - 0.10).abs() < f64::EPSILON);
        assert!(config.fsync_on_write);
    }

    #[test]
    fn wal_config_debug_clone() {
        let config = WalConfig::default();
        let cloned = config.clone();
        assert_eq!(cloned.compaction_threshold, config.compaction_threshold);
        let debug = format!("{config:?}");
        assert!(debug.contains("WalConfig"));
    }

    #[test]
    fn compaction_stats_debug_clone() {
        let stats = CompactionStats {
            main_records_before: 100,
            wal_records: 10,
            total_records_after: 110,
            elapsed_ms: 42.5,
        };
        let cloned = stats.clone();
        assert_eq!(cloned.main_records_before, 100);
        assert_eq!(cloned.wal_records, 10);
        assert_eq!(cloned.total_records_after, 110);
        assert!((cloned.elapsed_ms - 42.5).abs() < f64::EPSILON);
        let debug = format!("{stats:?}");
        assert!(debug.contains("CompactionStats"));
    }

    #[test]
    fn wal_too_small_returns_empty() {
        let path = temp_wal_path("too-small");
        std::fs::write(&path, [0u8; 10]).unwrap();
        let (loaded, _, _) = read_wal(&path, 4, Quantization::F16).unwrap();
        assert!(loaded.is_empty());
    }

    #[test]
    fn bad_magic_bytes_is_error() {
        let path = temp_wal_path("bad-magic");
        let mut header = vec![0xDE, 0xAD, 0xBE, 0xEF]; // wrong magic
        header.extend_from_slice(&WAL_VERSION.to_le_bytes());
        header.extend_from_slice(&4_u32.to_le_bytes());
        header.push(Quantization::F16 as u8);
        header.push(0); // compaction_gen
        header.extend_from_slice(&[0u8; 4]);
        let crc = crc32_of(&header);
        header.extend_from_slice(&crc.to_le_bytes());
        std::fs::write(&path, &header).unwrap();

        let result = read_wal(&path, 4, Quantization::F16);
        assert!(result.is_err());
        let err = format!("{}", result.unwrap_err());
        assert!(err.contains("magic"));
    }

    #[test]
    fn version_mismatch_is_error() {
        let path = temp_wal_path("version-mismatch");
        let mut header = Vec::new();
        header.extend_from_slice(&WAL_MAGIC);
        header.extend_from_slice(&99_u16.to_le_bytes()); // wrong version
        header.extend_from_slice(&4_u32.to_le_bytes());
        header.push(Quantization::F16 as u8);
        header.push(0); // compaction_gen
        header.extend_from_slice(&[0u8; 4]);
        let crc = crc32_of(&header);
        header.extend_from_slice(&crc.to_le_bytes());
        std::fs::write(&path, &header).unwrap();

        let result = read_wal(&path, 4, Quantization::F16);
        assert!(result.is_err());
        let err = format!("{}", result.unwrap_err());
        assert!(err.contains("version"));
    }

    #[test]
    fn quantization_mismatch_is_error() {
        let path = temp_wal_path("quant-mismatch");
        append_wal_batch(
            &path,
            &[make_entry("doc-0", 1.0, 4)],
            4,
            Quantization::F16,
            0,
            false,
        )
        .unwrap();

        let result = read_wal(&path, 4, Quantization::F32);
        assert!(result.is_err());
        let err = format!("{}", result.unwrap_err());
        assert!(err.contains("quantization"));
    }

    #[test]
    fn header_crc_mismatch_is_error() {
        let path = temp_wal_path("header-crc");
        append_wal_batch(
            &path,
            &[make_entry("doc-0", 1.0, 4)],
            4,
            Quantization::F16,
            0,
            false,
        )
        .unwrap();

        let mut data = std::fs::read(&path).unwrap();
        // Corrupt header CRC (bytes 16-19)
        data[16] ^= 0xFF;
        std::fs::write(&path, &data).unwrap();

        let result = read_wal(&path, 4, Quantization::F16);
        assert!(result.is_err());
        let err = format!("{}", result.unwrap_err());
        assert!(err.contains("CRC"));
    }

    #[test]
    fn empty_batch_roundtrip() {
        let path = temp_wal_path("empty-batch");
        let dim = 4;
        append_wal_batch(&path, &[], dim, Quantization::F16, 0, false).unwrap();
        let (loaded, _, _) = read_wal(&path, dim, Quantization::F16).unwrap();
        assert!(loaded.is_empty());
    }

    #[test]
    fn wal_entry_doc_id_hash_matches_fnv1a() {
        let entry = make_entry("hello", 1.0, 4);
        assert_eq!(entry.doc_id_hash, crate::fnv1a_hash(b"hello"));
    }

    #[test]
    fn wal_entry_clone() {
        let entry = make_entry("test-doc", 0.5, 8);
        #[allow(clippy::redundant_clone)]
        let cloned = entry.clone();
        assert_eq!(cloned.doc_id, "test-doc");
        assert_eq!(cloned.embedding.len(), 8);
        assert!((cloned.embedding[0] - 0.5).abs() < f32::EPSILON);
    }

    #[test]
    fn index_tagging_zero() {
        let tagged = to_wal_index(0);
        assert!(is_wal_index(tagged));
        assert_eq!(from_wal_index(tagged), 0);
    }

    #[test]
    fn index_tagging_large_value() {
        let pos = (1_usize << (usize::BITS - 2)) - 1;
        let tagged = to_wal_index(pos);
        assert!(is_wal_index(tagged));
        assert_eq!(from_wal_index(tagged), pos);
    }

    #[test]
    fn is_wal_index_false_for_normal_values() {
        assert!(!is_wal_index(0));
        assert!(!is_wal_index(1));
        assert!(!is_wal_index(usize::MAX >> 1));
    }

    #[test]
    fn crc32_of_empty() {
        let crc = crc32_of(&[]);
        assert_eq!(crc, 0); // CRC32 of empty is 0
    }

    #[test]
    fn crc32_of_known_data() {
        // Fixed IEEE CRC-32 values, independently checked with zlib, detect
        // polynomial/initialization drift that repeat-call equality cannot.
        assert_eq!(crc32_of(b""), 0);
        assert_eq!(crc32_of(b"hello"), 0x3610_a686);
        assert_eq!(crc32_of(b"123456789"), 0xcbf4_3926);
        let all_bytes: Vec<u8> = (u8::MIN..=u8::MAX).collect();
        assert_eq!(crc32_of(&all_bytes), 0x2905_8c73);
    }

    #[test]
    fn oversized_doc_id_returns_error() {
        let path = temp_wal_path("oversized-docid");
        let dim = 4;
        // Create a doc_id that exceeds u16::MAX (65535) bytes.
        let big_id = "x".repeat(70_000);
        let entries = vec![WalEntry {
            doc_id: big_id,
            doc_id_hash: 0,
            embedding: vec![1.0; dim],
        }];
        let result = append_wal_batch(&path, &entries, dim, Quantization::F16, 0, false);
        assert!(result.is_err(), "should reject doc_id exceeding u16 length");
        let err = result.unwrap_err();
        assert!(
            err.to_string().contains("doc_id_length"),
            "error should mention doc_id_length: {err}"
        );
    }

    #[test]
    fn oversized_batch_entry_count_returns_error() {
        let result = wal_entry_count(usize::MAX);
        assert!(result.is_err(), "should reject entry count exceeding u32");
        let err = result.unwrap_err();
        assert!(
            err.to_string().contains("wal_batch_entries"),
            "error should mention wal_batch_entries: {err}"
        );
    }

    #[test]
    fn oversized_dimension_returns_error() {
        let path = temp_wal_path("oversized-dimension");
        let result = append_wal_batch(&path, &[], usize::MAX, Quantization::F16, 0, false);
        assert!(result.is_err(), "should reject dimension exceeding u32");
        let err = result.unwrap_err();
        assert!(
            err.to_string().contains("dimension"),
            "error should mention dimension: {err}"
        );
    }

    #[test]
    fn wal_corrupted_produces_index_corrupted_error() {
        let err = wal_corrupted(Path::new("/test/path.fsvi.wal"), "test detail");
        match err {
            SearchError::IndexCorrupted { path, detail } => {
                assert_eq!(path, Path::new("/test/path.fsvi.wal"));
                assert_eq!(detail, "test detail");
            }
            other => panic!("expected IndexCorrupted, got {other:?}"),
        }
    }

    #[test]
    fn wal_path_for_various_inputs() {
        let wal = wal_path_for(Path::new("index.fsvi"));
        assert_eq!(wal, PathBuf::from("index.fsvi.wal"));

        let wal = wal_path_for(Path::new("/abs/path/data.fsvi"));
        assert_eq!(wal, PathBuf::from("/abs/path/data.fsvi.wal"));
    }

    #[test]
    fn append_with_fsync_succeeds() {
        let path = temp_wal_path("fsync-test");
        let dim = 4;
        append_wal_batch(
            &path,
            &[make_entry("doc-sync", 1.0, dim)],
            dim,
            Quantization::F16,
            0,
            true,
        )
        .unwrap();

        let (loaded, _, _) = read_wal(&path, dim, Quantization::F16).unwrap();
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].doc_id, "doc-sync");
    }

    #[test]
    fn append_preserves_existing_header() {
        let path = temp_wal_path("preserve-header");
        let dim = 4;
        append_wal_batch(
            &path,
            &[make_entry("doc-0", 1.0, dim)],
            dim,
            Quantization::F16,
            0,
            false,
        )
        .unwrap();

        let data_after_first = std::fs::read(&path).unwrap();
        let header_bytes = &data_after_first[..WAL_HEADER_SIZE];

        append_wal_batch(
            &path,
            &[make_entry("doc-1", 2.0, dim)],
            dim,
            Quantization::F16,
            0,
            false,
        )
        .unwrap();

        let data_after_second = std::fs::read(&path).unwrap();
        // Header should be unchanged
        assert_eq!(&data_after_second[..WAL_HEADER_SIZE], header_bytes);
        // File should be larger
        assert!(data_after_second.len() > data_after_first.len());

        let (loaded, _, _) = read_wal(&path, dim, Quantization::F16).unwrap();
        assert_eq!(loaded.len(), 2);
    }

    #[test]
    fn bad_batch_magic_discards_batch() {
        let path = temp_wal_path("bad-batch-magic");
        let dim = 4;
        append_wal_batch(
            &path,
            &[make_entry("doc-good", 1.0, dim)],
            dim,
            Quantization::F16,
            0,
            false,
        )
        .unwrap();

        let mut data = std::fs::read(&path).unwrap();
        // Append a batch with wrong magic
        data.extend_from_slice(&[0xFF, 0xFF, 0xFF, 0xFF]); // bad batch magic
        data.extend_from_slice(&1_u32.to_le_bytes());
        std::fs::write(&path, &data).unwrap();

        let (loaded, _, _) = read_wal(&path, dim, Quantization::F16).unwrap();
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].doc_id, "doc-good");
    }

    #[test]
    fn f16_quantization_has_limited_precision() {
        let path = temp_wal_path("f16-precision");
        let dim = 2;
        let entries = vec![WalEntry {
            doc_id: "precise".into(),
            doc_id_hash: crate::fnv1a_hash(b"precise"),
            embedding: vec![0.123_456, -0.987_654],
        }];

        append_wal_batch(&path, &entries, dim, Quantization::F16, 0, false).unwrap();
        let (loaded, _, _) = read_wal(&path, dim, Quantization::F16).unwrap();
        assert_eq!(loaded.len(), 1);
        // F16 has ~3 decimal digits of precision
        assert!((loaded[0].embedding[0] - 0.123_456).abs() < 0.001);
        assert!((loaded[0].embedding[1] + 0.987_654).abs() < 0.001);
    }

    #[test]
    fn f32_quantization_exact_roundtrip() {
        let path = temp_wal_path("f32-exact");
        let dim = 3;
        let val = std::f32::consts::PI;
        let entries = vec![WalEntry {
            doc_id: "pi-doc".into(),
            doc_id_hash: crate::fnv1a_hash(b"pi-doc"),
            embedding: vec![val, -val, 0.0],
        }];

        append_wal_batch(&path, &entries, dim, Quantization::F32, 0, false).unwrap();
        let (loaded, _, _) = read_wal(&path, dim, Quantization::F32).unwrap();
        assert!((loaded[0].embedding[0] - val).abs() < f32::EPSILON);
        assert!((loaded[0].embedding[1] + val).abs() < f32::EPSILON);
        assert!(loaded[0].embedding[2].abs() < f32::EPSILON);
    }

    #[test]
    fn append_to_preexisting_empty_file_writes_header() {
        let path = temp_wal_path("pre-empty");
        let dim = 3;

        // Create an empty file before calling append_wal_batch.
        // This simulates the race window the TOCTOU fix addresses:
        // another process might create the file between our existence
        // check and our open call.
        std::fs::File::create(&path).unwrap();
        assert_eq!(std::fs::metadata(&path).unwrap().len(), 0);

        let entries = vec![WalEntry {
            doc_id: "doc-0".into(),
            doc_id_hash: crate::fnv1a_hash(b"doc-0"),
            embedding: vec![1.0, 2.0, 3.0],
        }];
        append_wal_batch(&path, &entries, dim, Quantization::F16, 0, false).unwrap();

        let (loaded, _, _) = read_wal(&path, dim, Quantization::F16).unwrap();
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].doc_id, "doc-0");
    }

    #[test]
    fn append_refuses_foreign_and_mismatched_headers_without_mutation() {
        for quantization in [Quantization::F16, Quantization::F32] {
            let path = temp_wal_path("append-header-admission");
            append_wal_batch(
                &path,
                &[make_entry("accepted", 1.0, 4)],
                4,
                quantization,
                7,
                true,
            )
            .unwrap();
            let accepted = fs::read(&path).unwrap();
            for mismatch in ["dimension", "quantization", "generation", "crc", "reserved"] {
                let mut original = accepted.clone();
                let mut dimension = 4;
                let mut requested_quantization = quantization;
                let mut generation = 7;
                match mismatch {
                    "dimension" => dimension = 3,
                    "quantization" => {
                        requested_quantization = match quantization {
                            Quantization::F16 => Quantization::F32,
                            Quantization::F32 => Quantization::F16,
                        };
                    }
                    "generation" => generation = 8,
                    "crc" => original[16] ^= 1,
                    "reserved" => {
                        original[12] = 1;
                        let crc = crc32_of(&original[..16]);
                        original[16..20].copy_from_slice(&crc.to_le_bytes());
                    }
                    _ => unreachable!(),
                }
                fs::write(&path, &original).unwrap();
                let rejected = append_wal_batch(
                    &path,
                    &[make_entry("refused", 2.0, dimension)],
                    dimension,
                    requested_quantization,
                    generation,
                    true,
                );
                assert!(rejected.is_err(), "must refuse {mismatch} before append");
                assert_eq!(fs::read(&path).unwrap(), original, "{mismatch}");
            }
            for version in [IDENTITY_BOUND_WAL_VERSION, 99] {
                for length in [6, WAL_HEADER_SIZE - 1, WAL_HEADER_SIZE + 1] {
                    let mut original = vec![0; length];
                    original[..4].copy_from_slice(&WAL_MAGIC);
                    original[4..6].copy_from_slice(&version.to_le_bytes());
                    fs::write(&path, &original).unwrap();
                    let rejected = append_wal_batch(
                        &path,
                        &[make_entry("refused", 2.0, 4)],
                        4,
                        quantization,
                        7,
                        true,
                    );
                    assert!(rejected.is_err(), "foreign version {version}, len {length}");
                    assert_eq!(fs::read(&path).unwrap(), original);
                }
            }
        }
    }

    #[test]
    fn failed_append_restores_the_exact_file_before_a_same_writer_retry() {
        for quantization in [Quantization::F16, Quantization::F32] {
            for original_kind in ["empty", "short-header", "accepted-batch"] {
                let stages: &[WalAppendIoStage] = if original_kind == "accepted-batch" {
                    &[WalAppendIoStage::Batch, WalAppendIoStage::FileSync]
                } else {
                    &[
                        WalAppendIoStage::Header,
                        WalAppendIoStage::Batch,
                        WalAppendIoStage::FileSync,
                        #[cfg(unix)]
                        WalAppendIoStage::DirectorySync,
                    ]
                };
                for &stage in stages {
                    let path = temp_wal_path("append-rollback-retry");
                    let mut original = Vec::new();
                    if original_kind == "accepted-batch" {
                        append_wal_batch(
                            &path,
                            &[make_entry("accepted", 1.0, 4)],
                            4,
                            quantization,
                            7,
                            true,
                        )
                        .unwrap();
                        original = fs::read(&path).unwrap();
                    } else if original_kind == "short-header" {
                        write_wal_header(&mut original, 4, quantization, 7).unwrap();
                        original.truncate(13);
                        fs::write(&path, &original).unwrap();
                    }
                    let fault = fail_append_at(stage, None);
                    let error = append_wal_batch(
                        &path,
                        &[make_entry("failed", 2.0, 4)],
                        4,
                        quantization,
                        7,
                        true,
                    )
                    .expect_err("injected write or durability failure");
                    drop(fault);
                    assert!(!append_requires_reopen(&error));
                    assert_eq!(
                        fs::read(&path).unwrap(),
                        original,
                        "{original_kind}, {stage:?} must restore the exact pre-attempt image"
                    );

                    append_wal_batch(
                        &path,
                        &[make_entry("retry", 3.0, 4)],
                        4,
                        quantization,
                        7,
                        true,
                    )
                    .expect("a rolled-back append permits retry without a recovery reopen");
                    let (entries, generation, valid_len) =
                        read_wal(&path, 4, quantization).unwrap();
                    let ids: Vec<_> = entries.iter().map(|entry| entry.doc_id.as_str()).collect();
                    let expected = if original_kind == "accepted-batch" {
                        vec!["accepted", "retry"]
                    } else {
                        vec!["retry"]
                    };
                    assert_eq!(ids, expected);
                    assert_eq!(generation, 7);
                    assert_eq!(valid_len, fs::metadata(&path).unwrap().len());
                    assert!(matches!(
                        inspect_wal_strict(&path).unwrap(),
                        StrictWalInspection::LegacyV1(_)
                    ));
                }
            }
        }
    }

    #[test]
    fn index_append_accepts_legacy_zero_only_for_main_generation_zero() {
        let path = temp_wal_path("append-legacy-generation-zero");
        append_wal_batch(
            &path,
            &[make_entry("legacy", 1.0, 4)],
            4,
            Quantization::F16,
            0,
            true,
        )
        .unwrap();
        let original = fs::read(&path).unwrap();
        for main_generation in [1, u8::MAX] {
            assert!(
                append_index_wal_batch(
                    &path,
                    &[make_entry("refused", 2.0, 4)],
                    4,
                    Quantization::F16,
                    main_generation,
                    true,
                )
                .is_err()
            );
            assert_eq!(fs::read(&path).unwrap(), original);
        }
        append_index_wal_batch(
            &path,
            &[make_entry("accepted", 2.0, 4)],
            4,
            Quantization::F16,
            0,
            true,
        )
        .expect("the same historical generation accepted at open remains writable");
        let (entries, generation, _) = read_wal(&path, 4, Quantization::F16).unwrap();
        assert_eq!(generation, 0);
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].doc_id, "legacy");
        assert_eq!(entries[1].doc_id, "accepted");
    }

    #[test]
    fn invalid_append_batch_has_no_filesystem_effect() {
        for existing in [false, true] {
            let path = temp_wal_path("invalid-append-before-mutation");
            if existing {
                append_wal_batch(
                    &path,
                    &[make_entry("accepted", 1.0, 4)],
                    4,
                    Quantization::F16,
                    7,
                    true,
                )
                .unwrap();
            }
            let before = if existing {
                fs::read(&path).unwrap()
            } else {
                Vec::new()
            };
            for invalid in [
                make_entry("wrong-dimension", 1.0, 3),
                make_entry(&"x".repeat(usize::from(u16::MAX) + 1), 1.0, 4),
            ] {
                assert!(
                    append_wal_batch(&path, &[invalid], 4, Quantization::F16, 7, true).is_err()
                );
                assert_eq!(path.exists(), existing);
                if existing {
                    assert_eq!(fs::read(&path).unwrap(), before);
                }
            }
        }
    }

    // ─── bd-vbzm tests end ───

    // ─── bd-xx286: WAL torn-header policy and single-writer arbitration ───

    /// A second appender must be refused, not allowed to resolve its own
    /// append offset behind the first one's back.
    ///
    /// The planted negative is the exact interleaving the unarbitrated path
    /// permits: a foreign writer holds the sidecar while this call resolves
    /// `SeekFrom::End(0)`. Without an arbiter both writers derive the same
    /// end offset and the second `write_all` lands on top of the first
    /// batch, so an acknowledged append is silently lost.
    #[cfg(any(target_os = "linux", target_os = "android"))]
    #[test]
    fn a_second_wal_appender_is_refused_while_a_foreign_writer_holds_the_sidecar() {
        let path = temp_wal_path("single-writer-arbitration");
        let dimension = 4;
        let quantization = Quantization::F16;

        append_wal_batch(
            &path,
            &[make_entry("doc-first", 1.0, dimension)],
            dimension,
            quantization,
            0,
            false,
        )
        .expect("first append establishes the sidecar");
        let committed_len = fs::metadata(&path)
            .expect("sidecar metadata after the first append")
            .len();

        // A foreign writer — another process under the single-writer
        // invariant — holds the sidecar for the duration of its own append.
        let foreign = OpenOptions::new()
            .write(true)
            .open(&path)
            .expect("foreign writer opens the sidecar");
        foreign
            .try_lock()
            .expect("foreign writer takes the sidecar writer lock");

        let refused = append_wal_batch(
            &path,
            &[make_entry("doc-second", 2.0, dimension)],
            dimension,
            quantization,
            0,
            false,
        );
        assert!(
            matches!(
                &refused,
                Err(SearchError::InvalidConfig { field, .. }) if field == "wal.writer_lock"
            ),
            "a second appender must be refused while another writer holds the sidecar, observed {refused:?}"
        );
        assert_eq!(
            fs::metadata(&path)
                .expect("sidecar metadata after the refusal")
                .len(),
            committed_len,
            "a refused append must not have written any bytes"
        );

        // Once the foreign writer is done, the same append succeeds and the
        // already-committed batch is still there.
        foreign
            .unlock()
            .expect("foreign writer explicitly releases its completed mutation");
        drop(foreign);
        append_wal_batch(
            &path,
            &[make_entry("doc-second", 2.0, dimension)],
            dimension,
            quantization,
            0,
            false,
        )
        .expect("append succeeds once the sidecar is free");

        let (entries, _, _) =
            read_wal(&path, dimension, quantization).expect("read the arbitrated sidecar");
        let ids: Vec<&str> = entries.iter().map(|entry| entry.doc_id.as_str()).collect();
        assert_eq!(
            ids,
            vec!["doc-first", "doc-second"],
            "both acknowledged batches must survive arbitration"
        );
    }

    /// Exercise the kernel's real duplicated-open-description behavior, the
    /// same lifetime issue an inherited descriptor can cause across fork/exec.
    /// This is descriptor-level evidence, not a claim to have executed fork.
    #[cfg(any(target_os = "linux", target_os = "android"))]
    #[test]
    fn wal_writer_release_survives_a_retained_duplicate_without_losing_batches() {
        let path = temp_wal_path("writer-retained-duplicate");
        let dimension = 4;
        let quantization = Quantization::F16;
        append_wal_batch(
            &path,
            &[make_entry("doc-first", 1.0, dimension)],
            dimension,
            quantization,
            0,
            false,
        )
        .expect("first committed batch");
        let committed = fs::read(&path).expect("original WAL bytes");
        let owner =
            acquire_wal_writer_lock(&path, OpenOptions::new().write(true).open(&path).unwrap())
                .expect("take writer ownership");
        let retained = owner.file.try_clone().expect("retain the same description");

        let refused = append_wal_batch(
            &path,
            &[make_entry("doc-second", 2.0, dimension)],
            dimension,
            quantization,
            0,
            false,
        );
        assert!(matches!(
            refused,
            Err(SearchError::InvalidConfig { field, .. }) if field == "wal.writer_lock"
        ));
        assert_eq!(fs::read(&path).unwrap(), committed);

        drop(owner);
        append_wal_batch(
            &path,
            &[make_entry("doc-second", 2.0, dimension)],
            dimension,
            quantization,
            0,
            false,
        )
        .expect("owner release frees the lock while its duplicate stays open");
        let after = fs::read(&path).unwrap();
        assert!(
            after.starts_with(&committed),
            "original batch bytes survive"
        );
        assert_eq!(
            retained.metadata().unwrap().len(),
            fs::metadata(&path).unwrap().len(),
            "the duplicate remains open through the successful append"
        );
        let (entries, _, _) = read_wal(&path, dimension, quantization).unwrap();
        let ids = entries
            .iter()
            .map(|entry| entry.doc_id.as_str())
            .collect::<Vec<_>>();
        assert_eq!(ids, vec!["doc-first", "doc-second"]);
    }

    /// Simulate the PID guard's child-side branch while retaining a real
    /// duplicate for the creator. No unsafe fork is needed for this boundary.
    #[cfg(any(target_os = "linux", target_os = "android"))]
    #[test]
    fn wal_writer_noncreator_drop_cannot_unlock_the_creators_description() {
        let path = temp_wal_path("writer-noncreator-drop");
        let dimension = 4;
        let quantization = Quantization::F16;
        append_wal_batch(
            &path,
            &[make_entry("doc-first", 1.0, dimension)],
            dimension,
            quantization,
            0,
            false,
        )
        .unwrap();
        let committed = fs::read(&path).unwrap();
        let mut child_copy =
            acquire_wal_writer_lock(&path, OpenOptions::new().write(true).open(&path).unwrap())
                .unwrap();
        let creator = child_copy.file.try_clone().unwrap();
        child_copy.creator_pid = std::process::id().wrapping_add(1);
        drop(child_copy);

        let refused = append_wal_batch(
            &path,
            &[make_entry("doc-second", 2.0, dimension)],
            dimension,
            quantization,
            0,
            false,
        );
        assert!(matches!(
            refused,
            Err(SearchError::InvalidConfig { field, .. }) if field == "wal.writer_lock"
        ));
        assert_eq!(fs::read(&path).unwrap(), committed);
        creator
            .unlock()
            .expect("only the creator releases its lock");
        append_wal_batch(
            &path,
            &[make_entry("doc-second", 2.0, dimension)],
            dimension,
            quantization,
            0,
            false,
        )
        .expect("append succeeds after creator release");
        let (entries, _, _) = read_wal(&path, dimension, quantization).unwrap();
        let ids = entries
            .iter()
            .map(|entry| entry.doc_id.as_str())
            .collect::<Vec<_>>();
        assert_eq!(ids, vec!["doc-first", "doc-second"]);
    }

    /// A torn header at or above `WAL_HEADER_SIZE` must be quarantined, not
    /// left to brick every future open of the index.
    ///
    /// The planted negative is the asymmetry the bead names: a sidecar
    /// shorter than the header is already ignored, and a torn batch TAIL is
    /// already tolerated, but a torn header of exactly this length is a hard
    /// error forever. The corrupt bytes must survive the recovery — a
    /// quarantine that deletes or truncates the evidence would make this
    /// test pass while destroying the only copy of the lost appends.
    #[cfg(any(target_os = "linux", target_os = "android"))]
    #[test]
    fn a_torn_wal_header_is_quarantined_instead_of_bricking_every_read() {
        let path = temp_wal_path("torn-header-quarantine");
        let dimension = 4;
        let quantization = Quantization::F16;

        append_wal_batch(
            &path,
            &[make_entry("doc-live", 1.0, dimension)],
            dimension,
            quantization,
            0,
            false,
        )
        .expect("establish a valid sidecar");
        let valid = fs::read(&path).expect("read the valid sidecar");
        assert!(valid.len() > WAL_HEADER_SIZE);

        // A torn write that landed a full-length header with the wrong magic.
        // Shorter than this is already ignored; a torn batch tail is already
        // tolerated; only this window is fatal today.
        let mut torn = valid.clone();
        torn[0] ^= 0xff;
        fs::write(&path, &torn).expect("write the torn header");

        // The pure reader must still fail, and must still leave the bytes
        // alone: `observe_tier` documents that classification is
        // side-effect-free and shares this exact function.
        assert!(
            matches!(
                read_wal(&path, dimension, quantization),
                Err(SearchError::IndexCorrupted { .. })
            ),
            "the side-effect-free reader must keep reporting the corruption"
        );
        assert_eq!(
            fs::read(&path).expect("sidecar after the pure read"),
            torn,
            "the side-effect-free reader must not touch the sidecar"
        );

        let recovered = read_index_wal(&path, dimension, quantization, 0, true)
            .expect("a torn header must not brick a write-capable open");
        assert!(
            recovered.0.is_empty(),
            "a quarantined sidecar must yield no entries, observed {:?}",
            recovered.0
        );
        assert!(
            !path.exists(),
            "the torn sidecar must be moved out of the live pathname"
        );

        let directory = snapshot_parent_or_current(&path);
        let quarantined: Vec<_> = fs::read_dir(directory)
            .expect("read the sidecar directory")
            .filter_map(|entry| {
                let entry = entry.expect("read a directory entry");
                let name = entry.file_name();
                name.to_string_lossy()
                    .starts_with(&format!(
                        "{}.corrupt",
                        path.file_name()
                            .expect("sidecar file name")
                            .to_string_lossy()
                    ))
                    .then(|| entry.path())
            })
            .collect();
        assert_eq!(
            quarantined.len(),
            1,
            "exactly one quarantine copy must exist, observed {quarantined:?}"
        );
        assert_eq!(
            fs::read(&quarantined[0]).expect("read the quarantined bytes"),
            torn,
            "the quarantine must preserve the corrupt bytes verbatim"
        );
    }
}
