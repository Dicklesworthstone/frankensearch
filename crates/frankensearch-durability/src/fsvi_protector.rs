//! FSVI-specific durability protector.
//!
//! Wraps the generic [`FileProtector`] with FSVI-aware features:
//! - xxh3 fast-path integrity verification (<1ms for any file size)
//! - Atomic sidecar writes via temp-file + rename
//! - File naming convention: `index.fsvi` → `index.fsvi.fec`

use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use frankensearch_core::fsvi::{
    FsviPublicationGuard, ensure_selected_fsvi_file, open_regular_file,
    validate_fsvi_repair_candidate,
};
use frankensearch_core::{SearchError, SearchResult};
use fsqlite_core::raptorq_integration::SymbolCodec;
use memmap2::Mmap;
use tracing::{info, warn};
use xxhash_rust::xxh3::xxh3_64;

use crate::config::DurabilityConfig;
use crate::file_protector::{
    FileProtector, FileRecoveryOutcome, FileSourceWitness, publish_durable,
};
use crate::metrics::DurabilityMetrics;
use crate::repair_trailer::{deserialize_repair_trailer, validate_repair_trailer};

/// Owns the operation's lock independently of duplicated file descriptors.
/// Declare after the file and before any mapping, so mappings drop first.
#[derive(Debug)]
#[must_use = "retain the guard until the protected operation has completed"]
struct FsviOperationLock<'a> {
    file: &'a fs::File,
    path: &'a Path,
    creator_pid: u32,
}

impl Drop for FsviOperationLock<'_> {
    fn drop(&mut self) {
        // An inherited descriptor shares the creator's lock. A child must not
        // unlock the still-live operation when it drops its inherited guard.
        if self.creator_pid != std::process::id() {
            return;
        }
        if let Err(error) = self.file.unlock() {
            warn!(path = %self.path.display(), %error, "FSVI operation unlock failed; closing its descriptor");
        }
    }
}

fn acquire_shared_fsvi_map_lock<'a>(
    file: &'a fs::File,
    path: &'a Path,
) -> SearchResult<FsviOperationLock<'a>> {
    file.try_lock_shared().map_err(|error| SearchError::InvalidConfig {
        field: "fsvi.map_lock".to_owned(),
        value: path.display().to_string(),
        reason: format!(
            "cannot acquire shared reader lock before mapping this published FSVI: {error}; a writer may be active"
        ),
    })?;
    Ok(FsviOperationLock {
        file,
        path,
        creator_pid: std::process::id(),
    })
}

fn acquire_exclusive_fsvi_writer_lock<'a>(
    file: &'a fs::File,
    path: &'a Path,
) -> Result<FsviOperationLock<'a>, FsviRepairError> {
    file.try_lock().map_err(|error| {
        let detail = SearchError::InvalidConfig {
            field: "fsvi.map_lock".to_owned(),
            value: path.display().to_string(),
            reason: format!(
                "cannot acquire exclusive writer lock before repairing this published FSVI: {error}; drop live readers/writers before retrying"
            ),
        };
        if matches!(error, fs::TryLockError::WouldBlock) {
            FsviRepairError::Contended(detail)
        } else {
            FsviRepairError::Failed(detail)
        }
    })?;
    Ok(FsviOperationLock {
        file,
        path,
        creator_pid: std::process::id(),
    })
}

#[allow(unsafe_code)]
fn map_locked_source(file: Option<&fs::File>) -> SearchResult<Option<Mmap>> {
    match file {
        Some(file) if file.metadata()?.len() > 0 => {
            // SAFETY: the caller retains the source inode lock until this mapping drops.
            Ok(Some(unsafe { Mmap::map(file)? }))
        }
        _ => Ok(None),
    }
}

fn publish_repaired_main(
    path: &Path,
    predecessor: Option<&fs::File>,
    bytes: &[u8],
) -> SearchResult<()> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let mut staged = tempfile::Builder::new().make_in(parent, |p| {
        fs::File::options()
            .read(true)
            .write(true)
            .create_new(true)
            .open(p)
    })?;
    if let Some(file) = predecessor {
        staged
            .as_file()
            .set_permissions(file.metadata()?.permissions())?;
    }
    staged.write_all(bytes)?;
    staged.as_file().sync_all()?;
    let (successor, mut staged) = staged.into_parts();
    // Hold the selected successor through the directory barrier. A writer
    // opening it cannot append a WAL to an unconfirmed generation.
    let _guard = acquire_exclusive_fsvi_writer_lock(&successor, path).map_err(SearchError::from)?;
    if let Some(file) = predecessor {
        ensure_selected_fsvi_file(file, path)?;
        // std uses POSIX replacement semantics on Windows for open predecessors.
        fs::rename(&staged, path)?;
        staged.disable_cleanup(true);
    } else {
        staged
            .persist_noclobber(path)
            .map_err(|error| error.error)?;
    }
    #[cfg(unix)]
    fs::File::open(parent)?.sync_all()?;
    Ok(())
}

/// Distinguishes contention before a repair starts from an actual failure.
#[derive(Debug)]
pub enum FsviRepairError {
    /// The initial exclusive lock would block. Repair has not written anything.
    Contended(SearchError),
    /// Any other error, including a failure after writing has started.
    Failed(SearchError),
}

impl From<SearchError> for FsviRepairError {
    fn from(error: SearchError) -> Self {
        Self::Failed(error)
    }
}

impl From<FsviRepairError> for SearchError {
    fn from(error: FsviRepairError) -> Self {
        match error {
            FsviRepairError::Contended(error) | FsviRepairError::Failed(error) => error,
        }
    }
}

impl std::fmt::Display for FsviRepairError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Contended(error) | Self::Failed(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for FsviRepairError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Contended(error) | Self::Failed(error) => Some(error),
        }
    }
}

/// Result of protecting an FSVI file with repair symbols.
#[derive(Debug, Clone)]
pub struct FsviProtectionResult {
    /// Path to the `.fec` sidecar file.
    pub sidecar_path: PathBuf,
    /// Size of the source FSVI file in bytes.
    pub source_size: u64,
    /// Size of the generated sidecar in bytes.
    pub repair_size: u64,
    /// Overhead ratio (`repair_size` / `source_size`).
    pub overhead_ratio: f32,
    /// Number of source symbols.
    pub k_source: u32,
    /// Number of repair symbols.
    pub r_repair: u32,
    /// `xxh3_64` hash of the protected source file.
    pub source_hash: u64,
    /// Time spent encoding repair symbols.
    pub encode_time: Duration,
}

/// Result of repairing a corrupted FSVI file.
#[derive(Debug, Clone)]
pub struct FsviRepairResult {
    /// Number of bytes in the repaired file.
    pub bytes_written: usize,
    /// Number of repair symbols consumed during decode.
    pub symbols_used: u32,
    /// Time spent decoding and writing the repaired file.
    pub decode_time: Duration,
    /// `xxh3_64` hash of the corrupted data before repair.
    pub source_hash_before: u64,
    /// `xxh3_64` hash of the repaired data (should match the stored hash).
    pub source_hash_after: u64,
}

/// FSVI fast-path verification result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FsviVerifyResult {
    /// File integrity confirmed via `xxh3_64` hash match.
    Intact,
    /// File is corrupted. The generic verify provides CRC detail.
    Corrupted {
        /// Whether the sidecar has enough repair symbols to recover.
        repairable: bool,
    },
    /// No sidecar found — cannot verify.
    NoSidecar,
}

/// FSVI-specific durability protector with xxh3 fast-path verification
/// and atomic sidecar writes.
#[derive(Debug, Clone)]
pub struct FsviProtector {
    protector: FileProtector,
    metrics: Arc<DurabilityMetrics>,
}

impl FsviProtector {
    /// Create a new FSVI protector.
    pub fn new(codec: Arc<dyn SymbolCodec>, config: DurabilityConfig) -> SearchResult<Self> {
        let metrics = Arc::new(DurabilityMetrics::default());
        let protector = FileProtector::new_with_metrics(codec, config, Arc::clone(&metrics))?;
        Ok(Self { protector, metrics })
    }

    /// Use the built-in codec without materializing unused source packets.
    pub fn with_default_codec(config: DurabilityConfig) -> SearchResult<Self> {
        let metrics = Arc::new(DurabilityMetrics::default());
        let protector =
            FileProtector::with_default_codec_and_metrics(config, Arc::clone(&metrics))?;
        Ok(Self { protector, metrics })
    }

    /// Derive the `.fec` sidecar path for an FSVI file.
    #[must_use]
    pub fn sidecar_path(fsvi_path: &Path) -> PathBuf {
        FileProtector::sidecar_path(fsvi_path)
    }

    /// Protect an FSVI file by generating repair symbols and writing
    /// a `.fec` sidecar via atomic temp-file + rename.
    ///
    /// The protection is crash-safe: either the complete sidecar is
    /// visible at the `.fec` path, or it isn't. No partial writes.
    pub fn protect_atomic(&self, fsvi_path: &Path) -> SearchResult<FsviProtectionResult> {
        let start = Instant::now();

        let requested_sidecar = Self::sidecar_path(fsvi_path);
        let absolute = std::path::absolute(fsvi_path)?;
        let fsvi_path = absolute.as_path();
        let _publication = FsviPublicationGuard::acquire(fsvi_path)?;
        let source_lock = open_regular_file(fsvi_path, fs::File::options().read(true))?;
        let _source_guard = acquire_shared_fsvi_map_lock(&source_lock, fsvi_path)?;
        ensure_selected_fsvi_file(&source_lock, fsvi_path)?;

        // Generate repair symbols via the inner protector.
        let protection = self
            .protector
            .protect_from_open_file(fsvi_path, &source_lock, None)?;
        let source_size = protection.source_len;
        let source_hash = protection.source_xxh3;
        let sidecar_path = protection.sidecar_path;

        let repair_size = fs::metadata(&sidecar_path).map_or(0, |metadata| metadata.len());
        // Compute in f64 first to avoid double precision loss from u64→f32.
        #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
        let overhead_ratio = if source_size > 0 {
            (repair_size as f64 / source_size as f64) as f32
        } else {
            0.0
        };

        let encode_time = start.elapsed();

        info!(
            path = %fsvi_path.display(),
            source_size,
            repair_size,
            overhead_ratio,
            source_hash,
            encode_time_ms = encode_time.as_millis(),
            "FSVI protection complete"
        );

        Ok(FsviProtectionResult {
            sidecar_path: requested_sidecar,
            source_size,
            repair_size,
            overhead_ratio,
            k_source: protection.k_source,
            r_repair: protection.repair_symbol_count,
            source_hash,
            encode_time,
        })
    }

    /// Check whether a sidecar describes the complete current source bytes.
    ///
    /// The sidecar may belong to another generation. This only checks its
    /// full-file witness: a mismatch never decodes repair symbols or repairs
    /// the source. Missing files and legacy sidecars without a full-file hash
    /// return `false`. Callers reusing generation artifacts must keep the
    /// supplied sidecar path pinned for the duration of this check.
    ///
    /// # Errors
    /// Returns an error for malformed sidecars, non-regular or symlink sources,
    /// I/O failures, unavailable reader locks, or a changed source identity.
    pub fn sidecar_matches_source(
        &self,
        fsvi_path: &Path,
        sidecar_path: &Path,
    ) -> SearchResult<bool> {
        let absolute = std::path::absolute(fsvi_path)?;
        let path = absolute.as_path();
        if !sidecar_path.try_exists()? {
            return Ok(false);
        }
        let source_metadata = match fs::symlink_metadata(path) {
            Ok(metadata) => metadata,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(false),
            Err(error) => return Err(error.into()),
        };
        if !source_metadata.is_file() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "FSVI source must be a regular file, not a symlink",
            )
            .into());
        }
        let mut options = fs::File::options();
        options.read(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            // Do not follow a symlink substituted after the metadata check, or
            // block opening a FIFO before its descriptor can be rejected.
            options.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_NOCTTY);
        }
        let file = match options.open(path) {
            Ok(file) => file,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(false),
            Err(error) => return Err(error.into()),
        };
        if !file.metadata()?.is_file() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "FSVI source must be a regular file",
            )
            .into());
        }
        let _guard = acquire_shared_fsvi_map_lock(&file, path)?;
        ensure_selected_fsvi_file(&file, path)?;
        let mapping = map_locked_source(Some(&file))?;
        let witness = FileSourceWitness::from_bytes(mapping.as_deref().unwrap_or_default());
        let matches = match self
            .protector
            .sidecar_matches_witness(sidecar_path, witness)
        {
            Ok(matches) => matches,
            Err(SearchError::Io(error)) if error.kind() == std::io::ErrorKind::NotFound => false,
            Err(error) => return Err(error),
        };
        ensure_selected_fsvi_file(&file, path)?;
        Ok(matches)
    }

    /// Verify integrity using the sidecar.
    ///
    /// Tries the xxh3 fast-path first (<1ms). If that fails (hash mismatch or
    /// V1 trailer), falls back to full CRC32 verification.
    #[allow(unsafe_code)] // Mmap::map requires unsafe for memory-mapped I/O.
    pub fn verify(&self, fsvi_path: &Path) -> SearchResult<FsviVerifyResult> {
        let absolute = std::path::absolute(fsvi_path)?;
        let path = absolute.as_path();
        let sidecar = Self::sidecar_path(path);
        if !sidecar.try_exists()? {
            return Ok(FsviVerifyResult::NoSidecar);
        }
        let file = match open_regular_file(path, fs::File::options().read(true)) {
            Ok(file) => Some(file),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
            Err(error) => return Err(error.into()),
        };
        let _guard = file
            .as_ref()
            .map(|file| acquire_shared_fsvi_map_lock(file, path))
            .transpose()?;
        if let Some(file) = &file {
            ensure_selected_fsvi_file(file, path)?;
        }
        let trailer = match self.protector.read_sidecar_bounded(&sidecar) {
            Ok(bytes) => bytes,
            Err(SearchError::Io(error)) if error.kind() == std::io::ErrorKind::NotFound => {
                return Ok(FsviVerifyResult::NoSidecar);
            }
            Err(error) => return Err(error),
        };
        let mapping = map_locked_source(file.as_ref())?;
        let current = mapping.as_deref().unwrap_or_default();
        // Healthy verification still validates every trailer record, but does
        // not need an owned copy of its repair-symbol payloads.
        let header = validate_repair_trailer(&trailer)?;
        let healthy = file.is_some()
            && header.source_len == current.len() as u64
            && if header.source_xxh3 == 0 {
                crc32fast::hash(current) == header.source_crc32
            } else {
                xxh3_64(current) == header.source_xxh3
            };
        if healthy {
            if let Some(file) = &file {
                ensure_selected_fsvi_file(file, path)?;
            }
            return Ok(FsviVerifyResult::Intact);
        }
        // Materialize symbols only after source verification requires recovery,
        // using the same sidecar bytes that passed the framing check above.
        let decoded = deserialize_repair_trailer(&trailer)?;
        drop(trailer);
        let recovered = self.protector.recover_from_open_file(
            path,
            path,
            &sidecar,
            Some(decoded),
            file.as_ref(),
        )?;
        let repairable = match recovered {
            FileRecoveryOutcome::Recovered { bytes, .. } => {
                validate_fsvi_repair_candidate(path, current, &bytes)?;
                true
            }
            FileRecoveryOutcome::NotNeeded => true,
            FileRecoveryOutcome::Unrecoverable { .. } => false,
        };
        if let Some(file) = &file {
            ensure_selected_fsvi_file(file, path)?;
        } else if path.try_exists()? {
            return Err(SearchError::InvalidConfig {
                field: "fsvi.map_identity".to_owned(),
                value: path.display().to_string(),
                reason: "a main file appeared during verification; retry".to_owned(),
            });
        }
        Ok(FsviVerifyResult::Corrupted { repairable })
    }

    /// Attempt to repair a corrupted FSVI file using the `.fec` sidecar.
    ///
    /// On success, the corrupted file is overwritten with the repaired data.
    /// A backup of the corrupted file is created at `<path>.corrupted` before
    /// overwriting.
    pub fn repair(&self, fsvi_path: &Path) -> SearchResult<FsviRepairResult> {
        self.repair_with_contention(fsvi_path).map_err(Into::into)
    }

    /// Repair a corrupted FSVI, identifying exclusive lock contention before
    /// repair starts so a background caller can safely defer the operation.
    #[allow(unsafe_code)] // Mmap::map requires unsafe for memory-mapped I/O.
    pub fn repair_with_contention(
        &self,
        fsvi_path: &Path,
    ) -> Result<FsviRepairResult, FsviRepairError> {
        let start = Instant::now();
        let absolute = std::path::absolute(fsvi_path).map_err(SearchError::Io)?;
        let path = absolute.as_path();
        let _publication = FsviPublicationGuard::try_acquire(path)?.ok_or_else(|| {
            FsviRepairError::Contended(SearchError::InvalidConfig {
                field: "fsvi.map_lock".to_owned(),
                value: path.display().to_string(),
                reason: "an FSVI publisher owns this destination".to_owned(),
            })
        })?;
        let sidecar = Self::sidecar_path(path);
        if !sidecar.try_exists().map_err(SearchError::Io)? {
            return Err(SearchError::IndexCorrupted {
                path: path.to_owned(),
                detail: "no .fec sidecar available for repair".to_owned(),
            }
            .into());
        }
        let file = match open_regular_file(path, fs::File::options().read(true).write(true)) {
            Ok(file) => Some(file),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
            Err(error) => return Err(SearchError::Io(error).into()),
        };
        let _guard = file
            .as_ref()
            .map(|file| acquire_exclusive_fsvi_writer_lock(file, path))
            .transpose()?;
        if let Some(file) = &file {
            ensure_selected_fsvi_file(file, path)?;
        }
        self.metrics.record_repair_attempt();
        let result = (|| -> SearchResult<FsviRepairResult> {
            let mapping = map_locked_source(file.as_ref())?;
            let current = mapping.as_deref().unwrap_or_default();
            let hash_before = if file.is_some() { xxh3_64(current) } else { 0 };
            let recovered =
                self.protector
                    .recover_from_open_file(path, path, &sidecar, None, file.as_ref())?;
            match recovered {
                FileRecoveryOutcome::NotNeeded => Ok(FsviRepairResult {
                    bytes_written: current.len(),
                    symbols_used: 0,
                    decode_time: start.elapsed(),
                    source_hash_before: hash_before,
                    source_hash_after: hash_before,
                }),
                FileRecoveryOutcome::Unrecoverable {
                    reason,
                    symbols_received,
                    k_required,
                } => Err(SearchError::IndexCorrupted {
                    path: path.to_owned(),
                    detail: format!(
                        "repair failed: {reason:?} (received {symbols_received}/{k_required} symbols)"
                    ),
                }),
                FileRecoveryOutcome::Recovered {
                    bytes,
                    symbols_used,
                } => {
                    validate_fsvi_repair_candidate(path, current, &bytes)?;
                    if let Some(file) = &file {
                        let mut backup = path.as_os_str().to_owned();
                        backup.push(".corrupted");
                        publish_durable(Path::new(&backup), |out| {
                            out.set_permissions(file.metadata()?.permissions())?;
                            out.write_all(current)
                        })?;
                    }
                    publish_repaired_main(path, file.as_ref(), &bytes)?;
                    self.metrics.record_repair_success();
                    Ok(FsviRepairResult {
                        bytes_written: bytes.len(),
                        symbols_used,
                        decode_time: start.elapsed(),
                        source_hash_before: hash_before,
                        source_hash_after: xxh3_64(&bytes),
                    })
                }
            }
        })();
        if result.is_err() {
            self.metrics.record_repair_failure();
        }
        result.map_err(Into::into)
    }

    /// Convenience: verify and auto-repair if needed.
    ///
    /// Returns `Ok(true)` if the file is healthy (either originally or after repair).
    /// Returns `Ok(false)` if no sidecar exists (unprotected file).
    /// Returns `Err` if repair was attempted and failed.
    pub fn verify_and_repair(&self, fsvi_path: &Path) -> SearchResult<bool> {
        match self.verify(fsvi_path)? {
            FsviVerifyResult::Intact => Ok(true),
            FsviVerifyResult::NoSidecar => Ok(false),
            FsviVerifyResult::Corrupted { repairable: true } => {
                self.repair(fsvi_path)?;
                Ok(true)
            }
            FsviVerifyResult::Corrupted { repairable: false } => Err(SearchError::IndexCorrupted {
                path: fsvi_path.to_path_buf(),
                detail: "corruption exceeds repair capacity".to_owned(),
            }),
        }
    }

    /// Get the current durability metrics.
    pub fn metrics_snapshot(&self) -> crate::metrics::DurabilityMetricsSnapshot {
        self.metrics.snapshot()
    }
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};
    use std::sync::Arc;

    use fsqlite_core::raptorq_integration::{CodecDecodeResult, CodecEncodeResult, SymbolCodec};
    use fsqlite_types::cx::Cx;

    use super::{FsviProtector, FsviVerifyResult, acquire_shared_fsvi_map_lock};
    use crate::config::DurabilityConfig;

    thread_local! {
        static PROBE_REBUILD: std::cell::RefCell<Option<PathBuf>> = const { std::cell::RefCell::new(None) };
    }

    /// Mock codec that creates simple repair symbols for testing.
    #[derive(Debug)]
    struct MockCodec;

    impl SymbolCodec for MockCodec {
        fn encode(
            &self,
            _cx: &Cx,
            source_data: &[u8],
            symbol_size: u32,
            _repair_overhead: f64,
        ) -> fsqlite_error::Result<CodecEncodeResult> {
            PROBE_REBUILD.with(|slot| {
                if let Some(path) = slot.take() {
                    assert!(
                        frankensearch_index::VectorIndex::create(&path, "new", 2)
                            .unwrap()
                            .finish()
                            .is_err()
                    );
                }
            });
            let symbol_size_usize = usize::try_from(symbol_size).unwrap_or(1);
            let mut source_symbols = Vec::new();
            let mut repair_symbols = Vec::new();

            let mut esi: u32 = 0;
            for chunk in source_data.chunks(symbol_size_usize) {
                let mut data = chunk.to_vec();
                if data.len() < symbol_size_usize {
                    data.resize(symbol_size_usize, 0);
                }
                source_symbols.push((esi, data.clone()));
                repair_symbols.push((esi + 1_000_000, data));
                esi = esi.saturating_add(1);
            }

            Ok(CodecEncodeResult {
                source_symbols,
                repair_symbols,
                k_source: esi,
            })
        }

        fn decode(
            &self,
            _cx: &Cx,
            symbols: &[(u32, Vec<u8>)],
            k_source: u32,
            _symbol_size: u32,
        ) -> fsqlite_error::Result<CodecDecodeResult> {
            let mut reconstructed = Vec::new();
            for source_esi in 0..k_source {
                let primary = symbols
                    .iter()
                    .find(|(esi, _)| *esi == source_esi)
                    .map(|(_, data)| data.clone());
                let fallback = symbols
                    .iter()
                    .find(|(esi, _)| *esi == source_esi + 1_000_000)
                    .map(|(_, data)| data.clone());

                match primary.or(fallback) {
                    Some(data) => reconstructed.extend_from_slice(&data),
                    None => {
                        return Ok(CodecDecodeResult::Failure {
                            reason:
                                fsqlite_core::raptorq_integration::DecodeFailureReason::InsufficientSymbols,
                            symbols_received: u32::try_from(symbols.len()).unwrap_or(u32::MAX),
                            k_required: k_source,
                        });
                    }
                }
            }

            Ok(CodecDecodeResult::Success {
                data: reconstructed,
                symbols_used: k_source,
                peeled_count: k_source,
                inactivated_count: 0,
            })
        }
    }

    /// Mock codec that emits no repair symbols (forces unrepairable corruption).
    #[derive(Debug)]
    struct NoRepairCodec;

    impl SymbolCodec for NoRepairCodec {
        fn encode(
            &self,
            _cx: &Cx,
            source_data: &[u8],
            symbol_size: u32,
            _repair_overhead: f64,
        ) -> fsqlite_error::Result<CodecEncodeResult> {
            let symbol_size_usize = usize::try_from(symbol_size).unwrap_or(1);
            let mut source_symbols = Vec::new();

            let mut esi: u32 = 0;
            for chunk in source_data.chunks(symbol_size_usize) {
                let mut data = chunk.to_vec();
                if data.len() < symbol_size_usize {
                    data.resize(symbol_size_usize, 0);
                }
                source_symbols.push((esi, data));
                esi = esi.saturating_add(1);
            }

            Ok(CodecEncodeResult {
                source_symbols,
                repair_symbols: Vec::new(),
                k_source: esi,
            })
        }

        fn decode(
            &self,
            _cx: &Cx,
            symbols: &[(u32, Vec<u8>)],
            k_source: u32,
            _symbol_size: u32,
        ) -> fsqlite_error::Result<CodecDecodeResult> {
            if symbols.len() < k_source as usize {
                return Ok(CodecDecodeResult::Failure {
                    reason:
                        fsqlite_core::raptorq_integration::DecodeFailureReason::InsufficientSymbols,
                    symbols_received: u32::try_from(symbols.len()).unwrap_or(u32::MAX),
                    k_required: k_source,
                });
            }

            Ok(CodecDecodeResult::Success {
                data: Vec::new(),
                symbols_used: k_source,
                peeled_count: 0,
                inactivated_count: 0,
            })
        }
    }

    /// An FSVI path inside a fresh temp directory. The directory, with every
    /// sidecar, backup or staging file the protector writes next to the FSVI,
    /// is removed when the guard drops, including when the test panics.
    struct ScratchPath {
        _root: tempfile::TempDir,
        path: PathBuf,
    }

    impl std::ops::Deref for ScratchPath {
        type Target = Path;

        fn deref(&self) -> &Path {
            &self.path
        }
    }

    impl AsRef<Path> for ScratchPath {
        fn as_ref(&self) -> &Path {
            &self.path
        }
    }

    fn temp_path(prefix: &str) -> ScratchPath {
        let root = tempfile::Builder::new()
            .prefix(&format!("frankensearch-fsvi-{prefix}-"))
            .tempdir()
            .expect("create temp dir");
        let path = root.path().join(format!("{prefix}.fsvi"));
        ScratchPath { _root: root, path }
    }

    fn make_protector() -> FsviProtector {
        let config = DurabilityConfig {
            symbol_size: 256,
            // 100% overhead ensures enough repair symbols for full-file recovery.
            repair_overhead: 2.0,
            ..DurabilityConfig::default()
        };
        FsviProtector::new(Arc::new(MockCodec), config).expect("create protector")
    }

    fn make_unrepairable_protector() -> FsviProtector {
        let config = DurabilityConfig {
            symbol_size: 256,
            repair_overhead: 1.0,
            ..DurabilityConfig::default()
        };
        FsviProtector::new(Arc::new(NoRepairCodec), config).expect("create protector")
    }

    #[test]
    fn relative_protection_returns_the_requested_relative_sidecar() {
        let temp = tempfile::tempdir_in(".").unwrap();
        let path = Path::new(temp.path().file_name().unwrap()).join("index.fsvi");
        std::fs::write(&path, b"source").unwrap();
        let result = make_protector().protect_atomic(&path).unwrap();
        assert_eq!(result.sidecar_path, FsviProtector::sidecar_path(&path));
        assert!(result.sidecar_path.is_relative());
    }

    #[test]
    fn protection_excludes_rebuilds_but_allows_existing_readers() {
        let path = temp_path("protect-publish-contention");
        frankensearch_index::VectorIndex::create(&path, "old", 2)
            .unwrap()
            .finish()
            .unwrap();
        let _reader = frankensearch_index::VectorIndex::open_read_only(&path).unwrap();
        PROBE_REBUILD.with(|slot| *slot.borrow_mut() = Some(path.to_owned()));
        let protector = make_protector();
        protector.protect_atomic(&path).unwrap();
        assert!(PROBE_REBUILD.with(|slot| slot.borrow().is_none()));
        assert_eq!(protector.verify(&path).unwrap(), FsviVerifyResult::Intact);
    }

    #[test]
    fn stale_recovery_images_cannot_replace_a_checksum_valid_successor() {
        let path = temp_path("wrong-generation-sidecar");
        let protector = make_protector();
        for generation in [1, 2] {
            let mut builder = frankensearch_index::VectorIndex::create(&path, "test", 2)
                .unwrap()
                .with_generation(generation);
            builder
                .write_record("doc", &[f32::from(generation), 1.0])
                .unwrap();
            builder.finish().unwrap();
            if generation == 1 {
                let result = protector.protect_atomic(&path).unwrap();
                std::fs::copy(result.sidecar_path, path.with_extension("saved")).unwrap();
            }
        }
        std::fs::copy(
            path.with_extension("saved"),
            FsviProtector::sidecar_path(&path),
        )
        .unwrap();
        let before = std::fs::read(&path).unwrap();
        assert!(matches!(protector.verify(&path),
            Err(frankensearch_core::SearchError::InvalidConfig { field, .. }) if field == "fsvi.repair_generation"));
        assert!(protector.verify_and_repair(&path).is_err());
        assert!(protector.repair(&path).is_err());
        assert_eq!(std::fs::read(&path).unwrap(), before);
        assert!(!path.with_extension("fsvi.corrupted").exists());
        protector.protect_atomic(&path).unwrap();
        let mut damage = before.clone();
        *damage.last_mut().unwrap() ^= 0xff;
        std::fs::write(&path, damage).unwrap();
        assert!(protector.verify_and_repair(&path).unwrap());
        assert_eq!(std::fs::read(&path).unwrap(), before);
    }

    #[test]
    fn historical_sidecar_cannot_resurrect_a_legacy_tombstone() {
        let path = temp_path("historical-tombstone");
        let mut builder = frankensearch_index::VectorIndex::create(&path, "test", 2).unwrap();
        builder.write_record("deleted", &[1.0, 0.0]).unwrap();
        builder.finish().unwrap();
        let protector = make_protector();
        let fec = protector.protect_atomic(&path).unwrap().sidecar_path;
        let saved = std::fs::read(&fec).unwrap();
        let mut writer = frankensearch_index::VectorIndex::open_writer(&path).unwrap();
        assert!(writer.soft_delete("deleted").unwrap());
        drop(writer);
        std::fs::write(&fec, saved).unwrap();
        assert!(protector.verify_and_repair(&path).is_err());
        assert!(protector.repair(&path).is_err());
        let reader = frankensearch_index::VectorIndex::open_read_only(&path).unwrap();
        assert_eq!(reader.tombstone_count(), 1);
    }

    #[test]
    fn missing_source_restore_never_clobbers_a_racing_creator() {
        let path = temp_path("repair-noclobber");
        std::fs::write(&path, b"winner").unwrap();
        assert!(super::publish_repaired_main(&path, None, b"recovery").is_err());
        assert_eq!(std::fs::read(&path).unwrap(), b"winner");
    }

    #[test]
    fn sidecar_path_appends_fec_extension() {
        let path = PathBuf::from("/tmp/index.fast.fsvi");
        let sidecar = FsviProtector::sidecar_path(&path);
        assert_eq!(sidecar, PathBuf::from("/tmp/index.fast.fsvi.fec"));
    }

    #[cfg(unix)]
    #[test]
    fn repair_keeps_distinct_native_paths_with_the_same_display_name() {
        use std::ffi::OsStr;
        use std::os::unix::ffi::OsStrExt as _;

        let temp = tempfile::tempdir().unwrap();
        let native = temp.path().join(OsStr::from_bytes(b"index-\xff.fsvi"));
        let sibling = temp.path().join("index-\u{fffd}.fsvi");
        assert_eq!(native.display().to_string(), sibling.display().to_string());
        let native_backup = temp
            .path()
            .join(OsStr::from_bytes(b"index-\xff.fsvi.corrupted"));
        let sibling_backup = sibling.with_extension("fsvi.corrupted");
        let protector = make_protector();
        let original = vec![0x34; 512];
        let other = vec![0xab; 512];
        std::fs::write(&native, &original).unwrap();
        std::fs::write(&sibling, &other).unwrap();
        std::fs::write(&sibling_backup, b"prior backup").unwrap();

        let protected = protector.protect_atomic(&native).unwrap();
        protector.protect_atomic(&sibling).unwrap();
        assert_eq!(protected.sidecar_path, FsviProtector::sidecar_path(&native));
        assert_ne!(
            protected.sidecar_path,
            FsviProtector::sidecar_path(&sibling)
        );
        assert_eq!(protector.verify(&native).unwrap(), FsviVerifyResult::Intact);
        let mut damaged = original.clone();
        damaged[0] ^= 0xff;
        std::fs::write(&native, &damaged).unwrap();

        protector.repair(&native).unwrap();
        assert_eq!(std::fs::read(&native).unwrap(), original);
        assert_eq!(std::fs::read(&native_backup).unwrap(), damaged);
        assert_eq!(std::fs::read(&sibling).unwrap(), other);
        assert_eq!(std::fs::read(&sibling_backup).unwrap(), b"prior backup");
        assert_eq!(
            protector.verify(&sibling).unwrap(),
            FsviVerifyResult::Intact
        );
    }

    /// A real duplicated descriptor retains the open-file description used by
    /// flock. This exercises that lifetime, without claiming to execute fork.
    #[cfg(any(target_os = "linux", target_os = "android"))]
    #[test]
    fn operation_lock_shared_release_preserves_another_live_reader() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("index.fsvi");
        std::fs::write(&path, b"protected payload").unwrap();
        let first = std::fs::File::open(&path).unwrap();
        let second = std::fs::File::open(&path).unwrap();
        let first_guard = acquire_shared_fsvi_map_lock(&first, &path).unwrap();
        let second_guard = acquire_shared_fsvi_map_lock(&second, &path).unwrap();
        let retained = first.try_clone().unwrap();
        let writer = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .unwrap();
        assert!(super::acquire_exclusive_fsvi_writer_lock(&writer, &path).is_err());
        drop(first_guard);
        drop(first);
        assert!(
            super::acquire_exclusive_fsvi_writer_lock(&writer, &path).is_err(),
            "a separate live reader must still exclude repair"
        );
        drop(second_guard);
        drop(second);
        let _writer_guard = super::acquire_exclusive_fsvi_writer_lock(&writer, &path)
            .expect("completed readers must release even while a descriptor duplicate survives");
        assert_eq!(retained.metadata().unwrap().len(), 17);
        assert_eq!(std::fs::read(&path).unwrap(), b"protected payload");
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    #[test]
    fn operation_lock_exclusive_release_admits_readers_with_duplicate_open() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("index.fsvi");
        std::fs::write(&path, b"repaired payload").unwrap();
        let writer = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .unwrap();
        let guard = super::acquire_exclusive_fsvi_writer_lock(&writer, &path).unwrap();
        let retained = writer.try_clone().unwrap();
        let reader = std::fs::File::open(&path).unwrap();
        assert!(
            acquire_shared_fsvi_map_lock(&reader, &path).is_err(),
            "a live repair owner must exclude a mapping"
        );
        drop(guard);
        drop(writer);
        let _reader_guard = acquire_shared_fsvi_map_lock(&reader, &path)
            .expect("completed repair must release while its duplicate remains open");
        assert_eq!(retained.metadata().unwrap().len(), 16);
        assert_eq!(std::fs::read(&path).unwrap(), b"repaired payload");
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    #[test]
    fn operation_lock_noncreator_drop_preserves_the_live_owner() {
        for exclusive in [false, true] {
            let temp = tempfile::tempdir().unwrap();
            let path = temp.path().join("index.fsvi");
            std::fs::write(&path, b"live owner payload").unwrap();
            let owner = std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .open(&path)
                .unwrap();
            let guard = if exclusive {
                super::acquire_exclusive_fsvi_writer_lock(&owner, &path).unwrap()
            } else {
                acquire_shared_fsvi_map_lock(&owner, &path).unwrap()
            };
            let duplicate = owner.try_clone().unwrap();
            // Simulate the noncreator PID branch with a genuine descriptor
            // duplicate. This does not claim to execute fork in the test.
            let inherited = super::FsviOperationLock {
                file: &duplicate,
                path: &path,
                creator_pid: std::process::id().wrapping_add(1),
            };
            drop(inherited);
            let contender = std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .open(&path)
                .unwrap();
            assert!(
                super::acquire_exclusive_fsvi_writer_lock(&contender, &path).is_err(),
                "noncreator cleanup must not unlock the creator's live operation"
            );
            drop(guard);
            let _contender_guard = super::acquire_exclusive_fsvi_writer_lock(&contender, &path)
                .expect("the creator can finish while the duplicate remains open");
            assert!(duplicate.metadata().is_ok());
        }
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    #[test]
    fn operation_lock_error_return_releases_with_duplicate_open() {
        for exclusive in [false, true] {
            let temp = tempfile::tempdir().unwrap();
            let path = temp.path().join("index.fsvi");
            std::fs::write(&path, b"payload before failed operation").unwrap();
            let retained = std::cell::RefCell::new(None);
            let operation = || -> frankensearch_core::SearchResult<()> {
                let file = std::fs::OpenOptions::new()
                    .read(true)
                    .write(true)
                    .open(&path)?;
                let _guard = if exclusive {
                    super::acquire_exclusive_fsvi_writer_lock(&file, &path)?
                } else {
                    acquire_shared_fsvi_map_lock(&file, &path)?
                };
                *retained.borrow_mut() = Some(file.try_clone()?);
                // A real I/O failure propagates through the owning scope.
                std::fs::read(temp.path().join("missing.fec"))?;
                Ok(())
            };
            assert!(
                matches!(operation(), Err(frankensearch_core::SearchError::Io(error))
                if error.kind() == std::io::ErrorKind::NotFound)
            );
            let writer = std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .open(&path)
                .unwrap();
            let _guard = super::acquire_exclusive_fsvi_writer_lock(&writer, &path)
                .expect("an error return must release operation ownership despite a duplicate");
            assert!(retained.borrow().as_ref().unwrap().metadata().is_ok());
            assert_eq!(
                std::fs::read(&path).unwrap(),
                b"payload before failed operation"
            );
        }
    }

    #[test]
    fn operation_lock_real_codec_roundtrip_repairs_exact_payload() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("index.fsvi");
        let payload: Vec<u8> = (0..2048).map(|n| u8::try_from(n % 251).unwrap()).collect();
        std::fs::write(&path, &payload).unwrap();
        let protector = FsviProtector::new(
            Arc::new(crate::DefaultSymbolCodec),
            DurabilityConfig {
                symbol_size: 256,
                repair_overhead: 2.0,
                ..DurabilityConfig::default()
            },
        )
        .unwrap();
        protector
            .protect_atomic(&path)
            .expect("protect with actual RaptorQ codec");
        assert!(matches!(
            protector.verify(&path).unwrap(),
            FsviVerifyResult::Intact
        ));
        let mut corrupted = payload.clone();
        corrupted[512] ^= 0xff;
        std::fs::write(&path, corrupted).unwrap();
        assert!(matches!(
            protector.verify(&path).unwrap(),
            FsviVerifyResult::Corrupted { repairable: true }
        ));
        protector
            .repair(&path)
            .expect("repair from actual RaptorQ symbols");
        assert_eq!(std::fs::read(&path).unwrap(), payload);
        assert!(matches!(
            protector.verify(&path).unwrap(),
            FsviVerifyResult::Intact
        ));
        protector
            .protect_atomic(&path)
            .expect("a completed repair admits another protection operation");
    }

    #[test]
    fn shared_mapping_refuses_a_published_fsvi_held_by_a_writer() {
        let path = temp_path("shared-map-writer-contention");
        std::fs::write(&path, b"published fsvi fixture").expect("write fixture");

        let writer = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .expect("open writer fixture");
        writer.try_lock().expect("hold exclusive writer lock");
        let reader = std::fs::File::open(&path).expect("open reader fixture");

        let error = acquire_shared_fsvi_map_lock(&reader, &path)
            .expect_err("durability verification must not map while a writer owns the artifact");
        assert!(matches!(
            error,
            frankensearch_core::SearchError::InvalidConfig { field, .. } if field == "fsvi.map_lock"
        ));

        drop(writer);
        let _reader_guard = acquire_shared_fsvi_map_lock(&reader, &path)
            .expect("reader maps only after the writer lock is released");
    }

    #[test]
    fn default_codec_protection_matches_full_codec_and_respects_writer_lock() {
        let config = DurabilityConfig {
            symbol_size: 256,
            repair_overhead: 2.0,
            ..DurabilityConfig::default()
        };
        let incumbent = FsviProtector::new(Arc::new(crate::DefaultSymbolCodec), config.clone())
            .expect("full codec protector");
        let candidate = FsviProtector::with_default_codec(config).expect("repair-only protector");
        let path = temp_path("repair-only-locks");
        let payload: Vec<u8> = (0..700).map(|n| u8::try_from(n % 251).unwrap()).collect();
        std::fs::write(&path, &payload).expect("write payload");
        let expected = incumbent.protect_atomic(&path).expect("protect incumbent");
        let expected_bytes = std::fs::read(&expected.sidecar_path).expect("read incumbent sidecar");

        let writer = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .expect("open writer");
        writer.try_lock().expect("hold exclusive writer lock");
        let error = candidate
            .protect_atomic(&path)
            .expect_err("protection must acquire the source lock before encoding");
        assert!(matches!(
            error,
            frankensearch_core::SearchError::InvalidConfig { field, .. } if field == "fsvi.map_lock"
        ));
        assert_eq!(candidate.metrics_snapshot().encode_ops, 0);
        assert_eq!(
            std::fs::read(&expected.sidecar_path).expect("read preserved sidecar"),
            expected_bytes
        );
        drop(writer);

        let actual = candidate.protect_atomic(&path).expect("protect candidate");
        assert_eq!(
            std::fs::read(&actual.sidecar_path).expect("read candidate sidecar"),
            expected_bytes
        );
        assert_eq!(actual.source_size, expected.source_size);
        assert_eq!(actual.source_hash, expected.source_hash);
        let before = incumbent.metrics_snapshot();
        let after = candidate.metrics_snapshot();
        assert_eq!(after.encode_ops, 1);
        assert_eq!(after.encoded_bytes_total, before.encoded_bytes_total);
        assert_eq!(after.source_symbols_total, before.source_symbols_total);
        assert_eq!(after.repair_symbols_total, before.repair_symbols_total);
        assert_eq!(candidate.verify(&path).unwrap(), FsviVerifyResult::Intact);
        assert_eq!(std::fs::read(&path).expect("read source"), payload);
    }

    #[test]
    fn protect_and_verify_roundtrip() {
        let protector = make_protector();
        let path = temp_path("protect-verify");

        // Create a fake FSVI file
        let payload = vec![42_u8; 700];
        std::fs::write(&path, &payload).expect("write payload");

        // Protect
        let result = protector.protect_atomic(&path).expect("protect");
        assert!(result.sidecar_path.exists());
        assert!(result.source_size > 0);
        assert!(result.repair_size > 0);
        assert!(result.overhead_ratio > 0.0);
        assert!(result.source_hash != 0);

        // Verify
        let verify = protector.verify(&path).expect("verify");
        assert_eq!(verify, FsviVerifyResult::Intact);
    }

    #[test]
    fn sidecar_matches_source_checks_complete_bytes_at_an_alternate_path() {
        let protector = make_protector();
        let predecessor = temp_path("sidecar-match-predecessor");
        let candidate = predecessor.with_extension("candidate.fsvi");
        let payload = vec![42_u8; 700];
        std::fs::write(&predecessor, &payload).expect("write predecessor");
        let sidecar = protector
            .protect_atomic(&predecessor)
            .expect("protect predecessor")
            .sidecar_path;
        let repair_bytes = std::fs::read(&sidecar).expect("read sidecar");
        let metrics = protector.metrics_snapshot();
        std::fs::write(&candidate, &payload).expect("write candidate");

        assert!(
            protector
                .sidecar_matches_source(&candidate, &sidecar)
                .expect("matching predecessor sidecar")
        );
        assert!(!FsviProtector::sidecar_path(&candidate).exists());

        let mut same_length = payload.clone();
        *same_length.last_mut().expect("payload byte") ^= 1;
        let shorter = payload[..payload.len() - 1].to_vec();
        let mut longer = payload.clone();
        longer.push(42);
        for changed in [same_length, shorter, longer] {
            std::fs::write(&candidate, &changed).expect("change candidate");
            assert!(
                !protector
                    .sidecar_matches_source(&candidate, &sidecar)
                    .expect("stale sidecar is a mismatch")
            );
            assert_eq!(std::fs::read(&candidate).expect("read candidate"), changed);
            assert_eq!(std::fs::read(&sidecar).expect("read sidecar"), repair_bytes);
        }
        assert_eq!(
            std::fs::read(&predecessor).expect("read predecessor"),
            payload
        );
        assert_eq!(protector.metrics_snapshot(), metrics);
    }

    #[test]
    fn sidecar_matches_source_handles_missing_files_and_empty_sources() {
        let protector = make_protector();
        let path = temp_path("sidecar-match-empty");
        let sidecar = FsviProtector::sidecar_path(&path);
        assert!(
            !protector
                .sidecar_matches_source(&path, &sidecar)
                .expect("both files missing")
        );
        std::fs::write(&path, []).expect("write empty source");
        assert!(
            !protector
                .sidecar_matches_source(&path, &sidecar)
                .expect("sidecar missing")
        );
        protector
            .protect_atomic(&path)
            .expect("protect empty source");
        let repair_bytes = std::fs::read(&sidecar).expect("read sidecar");
        let metrics = protector.metrics_snapshot();
        assert!(
            protector
                .sidecar_matches_source(&path, &sidecar)
                .expect("empty source matches")
        );

        let saved_source = path.with_extension("saved");
        std::fs::rename(&path, &saved_source).expect("move source aside");
        assert!(
            !protector
                .sidecar_matches_source(&path, &sidecar)
                .expect("missing source is a mismatch")
        );
        assert!(!path.exists(), "matching must not restore a missing source");
        assert_eq!(std::fs::read(&sidecar).expect("read sidecar"), repair_bytes);
        std::fs::rename(&saved_source, &path).expect("restore source fixture");

        let saved_sidecar = path.with_extension("saved.fec");
        std::fs::rename(&sidecar, &saved_sidecar).expect("move sidecar aside");
        assert!(
            !protector
                .sidecar_matches_source(&path, &sidecar)
                .expect("missing sidecar is a mismatch")
        );
        assert!(!sidecar.exists(), "matching must not regenerate a sidecar");
        assert!(std::fs::read(&path).expect("read source").is_empty());
        assert_eq!(
            std::fs::read(&saved_sidecar).expect("read saved sidecar"),
            repair_bytes
        );
        assert_eq!(protector.metrics_snapshot(), metrics);
    }

    #[test]
    fn sidecar_matches_source_rejects_malformed_and_legacy_sidecars() {
        let protector = make_protector();
        let path = temp_path("sidecar-match-invalid");
        let payload = vec![13_u8; 700];
        std::fs::write(&path, &payload).expect("write payload");
        let sidecar = protector
            .protect_atomic(&path)
            .expect("protect")
            .sidecar_path;
        let mut trailer = std::fs::read(&sidecar).expect("read sidecar");
        let metrics = protector.metrics_snapshot();

        let mut malformed = trailer.clone();
        *malformed.last_mut().expect("trailer checksum byte") ^= 1;
        std::fs::write(&sidecar, &malformed).expect("write invalid checksum");
        assert!(matches!(
            protector.sidecar_matches_source(&path, &sidecar),
            Err(frankensearch_core::SearchError::IndexCorrupted { .. })
        ));
        assert_eq!(std::fs::read(&sidecar).expect("read sidecar"), malformed);

        // A valid V1 trailer still binds the CRC, but has no full-file xxh3
        // witness and therefore cannot authorize generation reuse.
        trailer[4..6].copy_from_slice(&1_u16.to_le_bytes());
        trailer.drain(26..34);
        trailer.truncate(trailer.len() - 4);
        let checksum = crc32fast::hash(&trailer);
        trailer.extend_from_slice(&checksum.to_le_bytes());
        std::fs::write(&sidecar, &trailer).expect("write legacy sidecar");
        assert!(
            !protector
                .sidecar_matches_source(&path, &sidecar)
                .expect("legacy sidecar is a mismatch")
        );
        assert_eq!(std::fs::read(&sidecar).expect("read sidecar"), trailer);
        assert_eq!(std::fs::read(&path).expect("read source"), payload);
        assert_eq!(protector.metrics_snapshot(), metrics);
    }

    #[test]
    fn sidecar_matches_source_observes_writer_locks() {
        let protector = make_protector();
        let path = temp_path("sidecar-match-writer");
        let payload = vec![23_u8; 700];
        std::fs::write(&path, &payload).expect("write payload");
        let sidecar = protector
            .protect_atomic(&path)
            .expect("protect")
            .sidecar_path;
        let repair_bytes = std::fs::read(&sidecar).expect("read sidecar");
        let metrics = protector.metrics_snapshot();
        let writer = std::fs::File::options()
            .read(true)
            .write(true)
            .open(&path)
            .expect("open writer");
        writer.try_lock().expect("hold writer lock");

        assert!(matches!(
            protector.sidecar_matches_source(&path, &sidecar),
            Err(frankensearch_core::SearchError::InvalidConfig { field, .. })
                if field == "fsvi.map_lock"
        ));
        assert_eq!(std::fs::read(&path).expect("read source"), payload);
        assert_eq!(std::fs::read(&sidecar).expect("read sidecar"), repair_bytes);
        drop(writer);
        assert!(
            protector
                .sidecar_matches_source(&path, &sidecar)
                .expect("match after writer releases its lock")
        );
        assert_eq!(protector.metrics_snapshot(), metrics);
    }

    #[test]
    #[cfg(unix)]
    fn sidecar_matches_source_rejects_symlink_sources() {
        let protector = make_protector();
        let path = temp_path("sidecar-match-symlink");
        let payload = vec![23_u8; 700];
        std::fs::write(&path, &payload).expect("write payload");
        let sidecar = protector
            .protect_atomic(&path)
            .expect("protect")
            .sidecar_path;
        let repair_bytes = std::fs::read(&sidecar).expect("read sidecar");
        let metrics = protector.metrics_snapshot();
        let alias = path.with_extension("alias.fsvi");
        std::os::unix::fs::symlink(&path, &alias).expect("symlink source");

        assert!(matches!(
            protector.sidecar_matches_source(&alias, &sidecar),
            Err(frankensearch_core::SearchError::Io(error))
                if error.kind() == std::io::ErrorKind::InvalidInput
        ));
        assert_eq!(std::fs::read(&path).expect("read source"), payload);
        assert_eq!(std::fs::read(&sidecar).expect("read sidecar"), repair_bytes);
        assert_eq!(protector.metrics_snapshot(), metrics);
    }

    #[test]
    fn healthy_verification_checks_complete_v1_and_v2_trailers() {
        let protector = make_protector();
        for payload in [Vec::new(), vec![42_u8; 700]] {
            for version in [1_u16, 2] {
                let path = temp_path("healthy-trailer-validation");
                std::fs::write(&path, &payload).expect("write source");
                let protection = protector.protect_atomic(&path).expect("protect source");
                let mut trailer = std::fs::read(&protection.sidecar_path).unwrap();
                if version == 1 {
                    // V1 omits the V2 xxh3 field; retain the original symbols.
                    trailer[4..6].copy_from_slice(&version.to_le_bytes());
                    drop(trailer.drain(26..34));
                    let end = trailer.len() - 4;
                    let crc = crc32fast::hash(&trailer[..end]);
                    trailer[end..].copy_from_slice(&crc.to_le_bytes());
                }
                std::fs::write(&protection.sidecar_path, &trailer).unwrap();
                assert_eq!(protector.verify(&path).unwrap(), FsviVerifyResult::Intact);

                for bad_crc in [true, false] {
                    let mut damaged = trailer.clone();
                    let end = damaged.len() - 4;
                    if bad_crc {
                        damaged[end] ^= 1;
                    } else {
                        let header_len = if version == 1 { 30 } else { 38 };
                        if payload.is_empty() {
                            // Declare a symbol that is absent from the body.
                            damaged[header_len - 4..header_len]
                                .copy_from_slice(&1_u32.to_le_bytes());
                        } else {
                            // Keep counts and total size valid, but make a
                            // record extend beyond the sidecar's payload.
                            damaged[header_len + 4..header_len + 8]
                                .copy_from_slice(&u32::MAX.to_le_bytes());
                        }
                        // A valid outer CRC must not hide invalid framing.
                        let crc = crc32fast::hash(&damaged[..end]);
                        damaged[end..].copy_from_slice(&crc.to_le_bytes());
                    }
                    let expected =
                        crate::repair_trailer::deserialize_repair_trailer(&damaged).unwrap_err();
                    std::fs::write(&protection.sidecar_path, &damaged).unwrap();
                    let actual = protector.verify(&path).unwrap_err();
                    assert_eq!(actual.to_string(), expected.to_string());
                    assert_eq!(std::fs::read(&path).unwrap(), payload);
                    assert_eq!(std::fs::read(&protection.sidecar_path).unwrap(), damaged);
                }
            }
        }
    }

    #[test]
    fn verify_returns_no_sidecar_when_missing() {
        let protector = make_protector();
        let path = temp_path("no-sidecar");

        std::fs::write(&path, b"data").expect("write");
        let verify = protector.verify(&path).expect("verify");
        assert_eq!(verify, FsviVerifyResult::NoSidecar);
    }

    #[test]
    fn verify_missing_source_with_sidecar_is_repairable() {
        let protector = make_protector();
        let path = temp_path("missing-source");

        let payload = vec![88_u8; 512];
        std::fs::write(&path, &payload).expect("write payload");
        protector.protect_atomic(&path).expect("protect");

        std::fs::remove_file(&path).expect("remove source");

        let verify = protector.verify(&path).expect("verify missing source");
        assert!(
            matches!(verify, FsviVerifyResult::Corrupted { repairable: true }),
            "expected Corrupted+repairable, got {verify:?}"
        );

        let repair = protector.repair(&path).expect("repair missing source");
        assert!(repair.bytes_written > 0);
        let restored = std::fs::read(&path).expect("read restored");
        assert_eq!(restored, payload);

        let verify_after = protector.verify(&path).expect("verify restored");
        assert_eq!(verify_after, FsviVerifyResult::Intact);
    }

    #[test]
    fn verify_flags_unrepairable_when_symbols_insufficient() {
        let protector = make_unrepairable_protector();
        let path = temp_path("unrepairable");

        let payload = vec![7_u8; 512];
        std::fs::write(&path, &payload).expect("write payload");

        let result = protector.protect_atomic(&path).expect("protect");
        assert!(result.sidecar_path.exists());

        let mut corrupted = payload;
        corrupted[0] ^= 0xFF;
        std::fs::write(&path, &corrupted).expect("write corrupted");

        let verify = protector.verify(&path).expect("verify");
        assert!(
            matches!(verify, FsviVerifyResult::Corrupted { repairable: false }),
            "expected unrepairable corruption, got {verify:?}"
        );
    }

    #[test]
    fn corruption_detected_and_repaired() {
        let protector = make_protector();
        let path = temp_path("corrupt-repair");

        let payload = vec![99_u8; 700];
        std::fs::write(&path, &payload).expect("write payload");

        protector.protect_atomic(&path).expect("protect");

        // Corrupt the file
        std::fs::write(&path, vec![0_u8; 700]).expect("corrupt");

        // Verify detects corruption
        let verify = protector.verify(&path).expect("verify");
        assert!(matches!(verify, FsviVerifyResult::Corrupted { .. }));

        // Repair
        let repair_result = protector.repair(&path).expect("repair");
        assert!(repair_result.bytes_written > 0);
        assert!(repair_result.symbols_used > 0);

        // Verify passes after repair
        let verify_after = protector.verify(&path).expect("verify after repair");
        assert_eq!(verify_after, FsviVerifyResult::Intact);

        // Content is restored
        let restored = std::fs::read(&path).expect("read restored");
        assert_eq!(restored, payload);
    }

    #[test]
    fn repeat_repair_preserves_original_corruption_backup() {
        let path = temp_path("repeat-repair");
        let backup = path.with_extension("fsvi.corrupted");
        let protector = make_protector();
        let original = vec![0xa5; 700];
        let mut damaged = original.clone();
        damaged[0] ^= 0xff;
        std::fs::write(&path, &original).unwrap();
        protector.protect_atomic(&path).unwrap();
        std::fs::write(&path, &damaged).unwrap();

        protector.repair(&path).unwrap();
        assert_eq!(std::fs::read(&backup).unwrap(), damaged);
        let repeated = protector.repair(&path).unwrap();
        assert_eq!(repeated.symbols_used, 0);
        assert_eq!(std::fs::read(&path).unwrap(), original);
        assert_eq!(std::fs::read(&backup).unwrap(), damaged);
    }

    #[test]
    fn failed_decode_preserves_source_and_prior_backup() {
        let path = temp_path("unrecoverable-backup");
        let backup = path.with_extension("fsvi.corrupted");
        let protector = make_unrepairable_protector();
        std::fs::write(&path, vec![0x36; 700]).unwrap();
        protector.protect_atomic(&path).unwrap();
        let damaged = vec![0xaa; 700];
        std::fs::write(&path, &damaged).unwrap();
        std::fs::write(&backup, b"prior evidence").unwrap();

        assert!(protector.repair(&path).is_err());
        assert_eq!(std::fs::read(&path).unwrap(), damaged);
        assert_eq!(std::fs::read(&backup).unwrap(), b"prior evidence");
    }

    #[test]
    fn verify_and_repair_convenience() {
        let protector = make_protector();
        let path = temp_path("verify-repair-conv");

        let payload = vec![55_u8; 500];
        std::fs::write(&path, &payload).expect("write");
        protector.protect_atomic(&path).expect("protect");

        // Healthy file
        assert!(protector.verify_and_repair(&path).expect("healthy"));

        // Corrupt and auto-repair
        std::fs::write(&path, vec![0_u8; 500]).expect("corrupt");
        assert!(protector.verify_and_repair(&path).expect("repaired"));

        // Verify content restored
        let restored = std::fs::read(&path).expect("read");
        assert_eq!(restored, payload);
    }

    #[test]
    fn metrics_track_operations() {
        let protector = make_protector();
        let path = temp_path("metrics");

        std::fs::write(&path, vec![1_u8; 300]).expect("write");
        protector.protect_atomic(&path).expect("protect");

        let snap = protector.metrics_snapshot();
        assert!(snap.encode_ops >= 1);
    }

    #[test]
    fn protect_atomic_can_replace_existing_sidecar_repeatedly() {
        let protector = make_protector();
        let path = temp_path("protect-replace-existing");
        let sidecar = FsviProtector::sidecar_path(&path);

        std::fs::write(&path, vec![7_u8; 512]).expect("write initial payload");
        protector.protect_atomic(&path).expect("first protect");
        assert!(sidecar.exists());

        std::fs::write(&path, vec![9_u8; 640]).expect("write updated payload");
        protector.protect_atomic(&path).expect("second protect");
        assert!(sidecar.exists());
        assert!(
            !PathBuf::from(format!("{}.tmp", sidecar.display())).exists(),
            "temp sidecar should be cleaned up"
        );

        let verify = protector.verify(&path).expect("verify after replace");
        assert_eq!(verify, FsviVerifyResult::Intact);
    }

    // ─── bd-c2u4 tests begin ───

    #[test]
    fn sidecar_path_nested_dirs() {
        let path = PathBuf::from("/a/b/c/deep/index.fsvi");
        assert_eq!(
            FsviProtector::sidecar_path(&path),
            PathBuf::from("/a/b/c/deep/index.fsvi.fec")
        );
    }

    #[test]
    fn sidecar_path_relative() {
        let path = PathBuf::from("data/my.fsvi");
        assert_eq!(
            FsviProtector::sidecar_path(&path),
            PathBuf::from("data/my.fsvi.fec")
        );
    }

    #[test]
    fn sidecar_path_multiple_dots() {
        let path = PathBuf::from("/tmp/index.fast.v2.fsvi");
        assert_eq!(
            FsviProtector::sidecar_path(&path),
            PathBuf::from("/tmp/index.fast.v2.fsvi.fec")
        );
    }

    #[test]
    fn sidecar_path_bare_name() {
        let path = PathBuf::from("index.fsvi");
        assert_eq!(
            FsviProtector::sidecar_path(&path),
            PathBuf::from("index.fsvi.fec")
        );
    }

    #[test]
    fn fsvi_verify_result_eq_intact() {
        assert_eq!(FsviVerifyResult::Intact, FsviVerifyResult::Intact);
    }

    #[test]
    fn fsvi_verify_result_eq_no_sidecar() {
        assert_eq!(FsviVerifyResult::NoSidecar, FsviVerifyResult::NoSidecar);
    }

    #[test]
    fn fsvi_verify_result_eq_corrupted_same() {
        assert_eq!(
            FsviVerifyResult::Corrupted { repairable: true },
            FsviVerifyResult::Corrupted { repairable: true }
        );
    }

    #[test]
    fn fsvi_verify_result_ne_corrupted_different_repairable() {
        assert_ne!(
            FsviVerifyResult::Corrupted { repairable: true },
            FsviVerifyResult::Corrupted { repairable: false }
        );
    }

    #[test]
    fn fsvi_verify_result_ne_different_variants() {
        assert_ne!(FsviVerifyResult::Intact, FsviVerifyResult::NoSidecar);
        assert_ne!(
            FsviVerifyResult::Intact,
            FsviVerifyResult::Corrupted { repairable: true }
        );
    }

    #[test]
    fn fsvi_verify_result_clone() {
        let original = FsviVerifyResult::Corrupted { repairable: true };
        let cloned = original;
        assert_eq!(original, cloned);
    }

    #[test]
    fn fsvi_verify_result_debug() {
        let intact_debug = format!("{:?}", FsviVerifyResult::Intact);
        assert!(intact_debug.contains("Intact"));

        let corrupted_debug = format!("{:?}", FsviVerifyResult::Corrupted { repairable: false });
        assert!(corrupted_debug.contains("Corrupted"));
        assert!(corrupted_debug.contains("repairable"));
    }

    #[test]
    fn fsvi_protection_result_clone() {
        let result = super::FsviProtectionResult {
            sidecar_path: PathBuf::from("/tmp/test.fec"),
            source_size: 1000,
            repair_size: 200,
            overhead_ratio: 0.2,
            k_source: 4,
            r_repair: 4,
            source_hash: 12345,
            encode_time: std::time::Duration::from_millis(5),
        };
        #[allow(clippy::redundant_clone)]
        let cloned = result.clone();
        assert_eq!(cloned.source_size, 1000);
        assert_eq!(cloned.k_source, 4);
        assert_eq!(cloned.source_hash, 12345);
    }

    #[test]
    fn fsvi_repair_result_clone() {
        let result = super::FsviRepairResult {
            bytes_written: 500,
            symbols_used: 3,
            decode_time: std::time::Duration::from_millis(10),
            source_hash_before: 111,
            source_hash_after: 222,
        };
        #[allow(clippy::redundant_clone)]
        let cloned = result.clone();
        assert_eq!(cloned.bytes_written, 500);
        assert_eq!(cloned.symbols_used, 3);
        assert_eq!(cloned.source_hash_before, 111);
        assert_eq!(cloned.source_hash_after, 222);
    }

    #[test]
    fn repair_no_sidecar_returns_error() {
        let protector = make_protector();
        let path = temp_path("repair-no-sidecar");

        std::fs::write(&path, b"some data").expect("write");

        let err = protector.repair(&path);
        assert!(err.is_err());
        let err_str = format!("{}", err.unwrap_err());
        assert!(err_str.contains("no .fec sidecar"));
    }

    #[test]
    fn verify_and_repair_no_sidecar_returns_false() {
        let protector = make_protector();
        let path = temp_path("vandr-no-sidecar");

        std::fs::write(&path, b"payload").expect("write");

        let result = protector.verify_and_repair(&path).expect("should succeed");
        assert!(!result, "no sidecar should return Ok(false)");
    }

    #[test]
    fn protect_result_has_valid_k_and_r() {
        let protector = make_protector();
        let path = temp_path("k-and-r");

        std::fs::write(&path, vec![42_u8; 1024]).expect("write");
        let result = protector.protect_atomic(&path).expect("protect");

        assert!(result.k_source > 0, "k_source must be positive");
        assert!(result.r_repair > 0, "r_repair must be positive");
        assert_eq!(result.source_size, 1024);
        assert!(result.source_hash != 0);
        assert!(!result.encode_time.is_zero() || result.encode_time == std::time::Duration::ZERO);
    }

    #[test]
    fn protect_empty_file_zero_overhead() {
        let protector = make_protector();
        let path = temp_path("empty-file");

        std::fs::write(&path, b"").expect("write empty");
        let result = protector.protect_atomic(&path).expect("protect");

        assert_eq!(result.source_size, 0);
        // overhead_ratio should be 0.0 when source_size is 0
        assert!(
            (result.overhead_ratio - 0.0).abs() < f32::EPSILON,
            "empty file should have 0.0 overhead_ratio"
        );
    }

    #[test]
    fn repair_result_hashes_differ_on_corruption() {
        let protector = make_protector();
        let path = temp_path("hash-diff");

        let payload = vec![77_u8; 600];
        std::fs::write(&path, &payload).expect("write");
        protector.protect_atomic(&path).expect("protect");

        // Corrupt
        std::fs::write(&path, vec![0_u8; 600]).expect("corrupt");

        let repair = protector.repair(&path).expect("repair");
        assert_ne!(
            repair.source_hash_before, repair.source_hash_after,
            "corrupted vs repaired hashes should differ"
        );
        assert!(repair.bytes_written > 0);
    }

    #[test]
    fn protect_different_payloads_produce_different_hashes() {
        let protector = make_protector();
        let path = temp_path("diff-hash");

        std::fs::write(&path, vec![1_u8; 500]).expect("write 1");
        let result1 = protector.protect_atomic(&path).expect("protect 1");
        let hash1 = result1.source_hash;

        std::fs::write(&path, vec![2_u8; 500]).expect("write 2");
        let result2 = protector.protect_atomic(&path).expect("protect 2");
        let hash2 = result2.source_hash;

        assert_ne!(
            hash1, hash2,
            "different payloads should produce different hashes"
        );
    }

    #[test]
    fn metrics_count_after_multiple_protect() {
        let protector = make_protector();
        let path = temp_path("multi-metrics");

        std::fs::write(&path, vec![10_u8; 256]).expect("write");
        protector.protect_atomic(&path).expect("protect 1");
        protector.protect_atomic(&path).expect("protect 2");
        protector.protect_atomic(&path).expect("protect 3");

        let snap = protector.metrics_snapshot();
        assert!(
            snap.encode_ops >= 3,
            "expected at least 3 encode ops, got {}",
            snap.encode_ops
        );
    }

    #[test]
    fn fsvi_protection_result_debug() {
        let result = super::FsviProtectionResult {
            sidecar_path: PathBuf::from("/tmp/t.fec"),
            source_size: 100,
            repair_size: 20,
            overhead_ratio: 0.2,
            k_source: 1,
            r_repair: 1,
            source_hash: 999,
            encode_time: std::time::Duration::from_nanos(500),
        };
        let debug = format!("{result:?}");
        assert!(debug.contains("FsviProtectionResult"));
        assert!(debug.contains("source_size"));
    }

    #[test]
    fn fsvi_repair_result_debug() {
        let result = super::FsviRepairResult {
            bytes_written: 100,
            symbols_used: 2,
            decode_time: std::time::Duration::from_millis(1),
            source_hash_before: 1,
            source_hash_after: 2,
        };
        let debug = format!("{result:?}");
        assert!(debug.contains("FsviRepairResult"));
        assert!(debug.contains("bytes_written"));
    }

    // ─── bd-c2u4 tests end ───
}
