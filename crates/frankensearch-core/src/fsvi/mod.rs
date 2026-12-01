//! Filesystem coordination shared by FSVI writers and repair operations.

use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use crate::{SearchError, SearchResult};

mod repair;
pub use repair::validate_fsvi_repair_candidate;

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
    /// Return the sibling marker name without losing native path bytes.
    #[must_use]
    pub fn path_for(destination: &Path) -> PathBuf {
        let mut name = destination.as_os_str().to_owned();
        name.push(".publish-lock");
        PathBuf::from(name)
    }

    /// Acquire the per-destination permit without waiting for another publisher.
    ///
    /// # Errors
    /// Returns an error for contention, a foreign marker, or filesystem failure.
    pub fn acquire(destination: &Path) -> SearchResult<Self> {
        Self::try_acquire(destination)?
            .ok_or_else(|| map_lock_error(destination, "publisher", &fs::TryLockError::WouldBlock))
    }

    /// Acquire the permit or report contention without conflating it with an I/O failure.
    ///
    /// # Errors
    /// Returns an error when the marker cannot be created, identified, or locked.
    pub fn try_acquire(destination: &Path) -> SearchResult<Option<Self>> {
        let path = Self::path_for(&std::path::absolute(destination)?);
        let mut staged =
            tempfile::NamedTempFile::new_in(path.parent().unwrap_or_else(|| Path::new(".")))?;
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
                let mut file = open_regular_file(&path, File::options().read(true).write(true))?;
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

/// Compare the locked file description with the file currently selected by the name.
///
/// # Errors
/// Returns an I/O error when identity cannot be established on the active filesystem.
pub fn locked_file_is_selected(file: &File, path: &Path) -> std::io::Result<bool> {
    selected_identity(file, path)
}

#[cfg(unix)]
fn selected_identity(file: &File, path: &Path) -> std::io::Result<bool> {
    use std::os::unix::fs::MetadataExt as _;

    let opened = file.metadata()?;
    let selected = fs::metadata(path)?;
    Ok((opened.dev(), opened.ino()) == (selected.dev(), selected.ino()))
}

#[cfg(windows)]
fn selected_identity(file: &File, path: &Path) -> std::io::Result<bool> {
    // Keep both handles live. ReFS can use all 128 bits of FILE_ID_INFO;
    // a truncated file index, timestamps or matching lengths cannot fence it.
    let selected = open_regular_file(path, File::options().read(true))?;
    let opened_id = fs_id::FileID::new(file)?;
    Ok(opened_id.internal_file_id() != 0 && opened_id == fs_id::FileID::new(&selected)?)
}

#[cfg(not(any(unix, windows)))]
fn selected_identity(_file: &File, _path: &Path) -> std::io::Result<bool> {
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

/// Open a regular FSVI artifact without blocking on Unix FIFOs.
///
/// # Errors
/// Returns an error when the open fails or the descriptor is not a regular file.
pub fn open_regular_file(path: &Path, options: &mut OpenOptions) -> std::io::Result<File> {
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

/// Describe an unsuccessful FSVI mapping or publication lock acquisition.
pub fn map_lock_error(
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
